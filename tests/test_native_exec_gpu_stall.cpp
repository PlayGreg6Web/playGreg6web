// GPU stall watch end to end (gpu_stall_model.h, native_executor.cpp stall_*): a real Dawn D3D12 device on the
// WARP software adapter (never the real GPU), one compute dispatch whose loop runs for several seconds on the CPU, and
// `gpu_stall_ms` set low. The stall watcher must fire while the dispatch runs, name the stuck submit and its
// compute pipeline, and
//   stop:    end the run cleanly (fault kind "gpu_stall", no deadlock behind the blocked command allocator wait);
//   recover: remove the device so the executor's device-loss recovery rebuilds it and the work continues.
// The dispatch is bounded, so the run ends by itself even when the watch fails. Takes 30+ s, so it is skipped (exit 77)
// unless PG6_RUN_GPU_STALL_E2E=1; CI leaves it off. Run it locally with
//   PG6_RUN_GPU_STALL_E2E=1 ctest --test-dir <build> -C Release -R native_exec_gpu_stall --output-on-failure
// Built with -DPLAYGTA6_NATIVE_EXECUTOR=ON, Windows only (the stall watch is a D3D12 feature).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/native_exec/native_executor.h"
#include "gpu/state_bridge.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_exec_gpu_stall.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu::native_exec;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kW = 64, kH = 32;
constexpr uint32_t kBuf = 7000, kShader = 7001, kBgl = 7002, kPl = 7003, kPipe = 7004, kBg = 7005;
constexpr int kStallMs = 2000;
constexpr double kWorkSeconds = 6.0;  // the stuck dispatch's length on the CPU adapter
constexpr uint32_t kHashSeed = 12345u;

// d[0] = iterations, d[1] = seed; the loop is a dependent hash chain the compiler cannot fold; d[2] = result,
// d[3] counts the dispatches that ran to the end.
const char* kLongLoop = R"(
@group(0) @binding(0) var<storage, read_write> d: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  var x = d[1];
  let n = d[0];
  for (var i = 0u; i < n; i = i + 1u) { x = x * 1664525u + 1013904223u + (x >> 7u); }
  d[2] = x;
  d[3] = d[3] + 1u;
}
)";

uint32_t hash_chain(uint32_t n) {
    uint32_t x = kHashSeed;
    for (uint32_t i = 0; i < n; ++i) x = x * 1664525u + 1013904223u + (x >> 7u);
    return x;
}

template <class T>
void append(std::vector<uint8_t>& v, const T& x) {
    const auto* b = reinterpret_cast<const uint8_t*>(&x);
    v.insert(v.end(), b, b + sizeof x);
}
template <class T>
std::vector<uint8_t> bytes_of(const T& x) {
    std::vector<uint8_t> v;
    append(v, x);
    return v;
}
void emit(gpu::CommandEncoder& enc, GpuOpcode op, const std::vector<uint8_t>& payload) {
    enc.emit_packet(op, payload.data(), static_cast<uint32_t>(payload.size()));
}

// Buffer + shader + layout + pipeline + bind group of the loop kernel; d = {iterations, seed, 0, 0}.
void emit_setup(gpu::CommandEncoder& enc) {
    enc.create_buffer(kBuf, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst, 16);
    enc.create_shader_module(kShader, GpuShaderStage::Compute, kLongLoop);
    GpuBindGroupLayoutEntry e;
    std::memset(&e, 0, sizeof e);
    e.binding = 0;
    e.visibility = GpuShaderStageBits::Compute;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    e.binding_type = 1;  // storage (read-write)
    std::vector<uint8_t> bgl;
    append(bgl, GpuCreateBindGroupLayoutPayload{kBgl, 1, 0, 0, 0});
    append(bgl, e);
    emit(enc, GpuOpcode::CreateBindGroupLayout, bgl);
    std::vector<uint8_t> pl;
    append(pl, GpuCreatePipelineLayoutPayload{kPl, 1, 0, 0, 0});
    append(pl, kBgl);
    emit(enc, GpuOpcode::CreatePipelineLayout, pl);
    GpuCreateComputePipeline2Payload cp;
    std::memset(&cp, 0, sizeof cp);
    cp.id = kPipe;
    cp.cs_module_id = kShader;
    cp.pipeline_layout_id = kPl;
    emit(enc, GpuOpcode::CreateComputePipeline2, bytes_of(cp));
    GpuBindGroupEntry2 be;
    std::memset(&be, 0, sizeof be);
    be.binding = 0;
    be.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    be.resource_id = kBuf;
    std::vector<uint8_t> bg;
    append(bg, GpuCreateBindGroup2Payload{kBg, kBgl, 1, 0});
    append(bg, be);
    emit(enc, GpuOpcode::CreateBindGroup2, bg);
}

// One frame: write {iterations, seed, 0, 0}, dispatch the loop once, present.
void emit_frame(gpu::CommandEncoder& enc, uint32_t iterations) {
    const uint32_t d[4] = {iterations, kHashSeed, 0, 0};
    enc.begin_frame();
    enc.write_buffer(kBuf, 0, d, 16);
    enc.set_compute_pipeline(kPipe);
    emit(enc, GpuOpcode::SetBindGroup2, bytes_of(GpuSetBindGroup2Payload{0, kBg, 0, 0}));
    enc.dispatch_compute(1, 1, 1);
    enc.present();
}

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Runs `body` on its own thread; false when it does not finish within `limit_s` (a deadlock: the test then
// aborts, since a stuck executor thread cannot be joined).
template <class F>
bool finishes_within(double limit_s, F&& body) {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::thread t([&] {
        body();
        std::lock_guard<std::mutex> lock(mu);
        done = true;
        cv.notify_all();
    });
    std::unique_lock<std::mutex> lock(mu);
    const bool ok = cv.wait_for(lock, std::chrono::duration<double>(limit_s), [&] { return done; });
    lock.unlock();
    if (ok) {
        t.join();
        return true;
    }
    t.detach();
    return false;
}

ExecutorOptions warp_options(GpuStallAction action) {
    ExecutorOptions o;
    o.width = kW;
    o.height = kH;
    o.force_fallback_adapter = true;  // WARP only: nothing here may touch the real GPU
    o.gpu_stall_ms = kStallMs;
    o.gpu_stall_action = action;
    return o;
}

std::unique_ptr<NativeExecutor> create_warp(const ExecutorOptions& o, int* skip) {
    NativeExecutor::CreateStatus status;
    std::string error;
    auto ex = NativeExecutor::create(o, &status, &error);
    if (!ex) {
        if (status == NativeExecutor::CreateStatus::NoAdapter) {
            std::printf("test_native_exec_gpu_stall: skipped (%s)\n", error.c_str());
            *skip = 1;
        } else {
            std::fprintf(stderr, "FAIL: NativeExecutor::create (WARP): %s\n", error.c_str());
            ++g_failures;
        }
    }
    return ex;
}

// Iterations of the loop kernel that take about `seconds` on this machine's WARP: grown until a dispatch takes
// >= 0.3 s (the first dispatch also pays WARP's shader compile, so it is run twice), then scaled.
uint32_t calibrate(NativeExecutor& ex, double seconds) {
    uint32_t n = 1u << 20;
    double took = 0;
    for (int round = 0; round < 12; ++round) {
        gpu::CommandEncoder f;
        emit_frame(f, n);
        const auto t0 = Clock::now();
        ex.execute(f.data(), f.size());
        ex.wait_idle();
        took = seconds_since(t0);
        if (round >= 1 && took >= 0.3) break;
        if (took < 0.3) n *= 2;
    }
    const double per_iter = took / n;
    const double want = seconds / per_iter;
    return want > 4.0e9 ? 4000000000u : static_cast<uint32_t>(want);
}

std::string stall_json_field(const std::string& json, const char* key) {
    const std::string k = std::string("\"") + key + "\": ";
    const size_t p = json.find(k);
    if (p == std::string::npos) return {};
    const size_t s = p + k.size();
    return json.substr(s, json.find_first_of(",}", s) - s);
}

// ---- stop: the stall ends the run; no thread stays blocked behind the stuck submit ----
void test_stop(uint32_t long_iters) {
    std::printf("-- stop (the default action)\n");
    std::mutex cb_mu;
    std::string cb_record;
    ExecutorOptions o = warp_options(GpuStallAction::Stop);
    o.on_gpu_stall = [&](const std::string& r) {
        std::lock_guard<std::mutex> lock(cb_mu);
        cb_record = r;
    };
    int skip = 0;
    auto ex = create_warp(o, &skip);
    if (!ex) return;
    CHECK(ex->adapter().backend == "d3d12");
    gpu::CommandEncoder setup;
    emit_setup(setup);
    ex->execute(setup.data(), setup.size());

    // The stuck dispatch, then a stream of small frames like the title's: each is a submit of its own, so the
    // executor thread ends up in Dawn waiting for a free command allocator behind the stuck one.
    gpu::CommandEncoder big;
    emit_frame(big, long_iters);
    gpu::CommandEncoder small;
    emit_frame(small, 1000);
    const auto t0 = Clock::now();
    const bool returned = finishes_within(kWorkSeconds + 40.0, [&] {
        ex->execute(big.data(), big.size());
        for (int i = 0; i < 200 && !ex->gpu_stall_stopped(); ++i) ex->execute(small.data(), small.size());
        ex->wait_idle();
        ex->poll();
    });
    const double elapsed = seconds_since(t0);
    if (!returned) {
        std::fprintf(stderr, "FAIL: stop: the executor thread is still blocked after %.0f s (deadlock)\n", elapsed);
        std::fflush(stderr);
        std::_Exit(1);
    }
    std::printf("stop: executor thread free after %.1f s (work ~%.0f s, stall threshold %d ms)\n", elapsed, kWorkSeconds,
                kStallMs);
    CHECK(elapsed < kWorkSeconds * 0.8);  // ended by the watcher, not by the dispatch finishing
    CHECK(ex->gpu_stall_stopped());
    CHECK(ex->faulted());
    const std::string rec = ex->gpu_stall_record();
    std::printf("stall record: %s\n", rec.c_str());
    CHECK(stall_json_field(rec, "kind") == "\"gpu_stall\"");
    CHECK(stall_json_field(rec, "action") == "\"stop\"");
    CHECK(std::strtoull(stall_json_field(rec, "stalled_ms").c_str(), nullptr, 10) >= kStallMs);
    CHECK(stall_json_field(rec, "threshold_ms") == std::to_string(kStallMs));
    // The record names the oldest unfinished submit with its dispatch and its compute pipeline.
    CHECK(rec.find("\"oldest_submit\": {") != std::string::npos);
    CHECK(rec.find("\"oldest_incomplete\": true") != std::string::npos);
    CHECK(rec.find("\"dispatches\": 1") != std::string::npos);
    CHECK(rec.find("\"compute_shaders\": [") != std::string::npos && rec.find("\"compute_shaders\": []") == std::string::npos);
    {
        std::lock_guard<std::mutex> lock(cb_mu);
        CHECK(cb_record == rec);  // the host callback got the same record
    }
    const std::string sj = ex->stats_json();
    CHECK(sj.find("\"gpu_stall_events\": 1") != std::string::npos);
    CHECK(sj.find("\"gpu_stall_stops\": 1") != std::string::npos);
    CHECK(sj.find("\"gpu_stall_action\": \"stop\"") != std::string::npos);
    CHECK(sj.find("\"fault_record\": {\"kind\": \"gpu_stall\"") != std::string::npos);
    CHECK(!ex->poll());  // the run is over
    // Teardown with the dispatch still running on the CPU adapter must not hang either.
    const bool freed = finishes_within(kWorkSeconds + 40.0, [&] { ex.reset(); });
    if (!freed) {
        std::fprintf(stderr, "FAIL: stop: destroying the executor hangs\n");
        std::fflush(stderr);
        std::_Exit(1);
    }
}

// ---- recover: the device is removed, the executor rebuilds it and keeps working ----
void test_recover(uint32_t long_iters) {
    std::printf("-- recover\n");
    ExecutorOptions o = warp_options(GpuStallAction::Recover);
    int skip = 0;
    auto ex = create_warp(o, &skip);
    if (!ex) return;
    gpu::CommandEncoder setup;
    emit_setup(setup);
    ex->execute(setup.data(), setup.size());

    gpu::CommandEncoder big;
    emit_frame(big, long_iters);
    gpu::CommandEncoder small;
    emit_frame(small, 1000);
    const auto t0 = Clock::now();
    const bool returned = finishes_within(kWorkSeconds + 40.0, [&] {
        ex->execute(big.data(), big.size());
        // Keep submitting until the recovery has run (or give up after the work would have finished anyway).
        for (int i = 0; i < 400 && ex->stats().recoveries == 0 && !ex->faulted(); ++i) ex->execute(small.data(), small.size());
        ex->wait_idle();
        ex->poll();
    });
    const double elapsed = seconds_since(t0);
    if (!returned) {
        std::fprintf(stderr, "FAIL: recover: the executor thread is still blocked after %.0f s (deadlock)\n", elapsed);
        std::fflush(stderr);
        std::_Exit(1);
    }
    // Releasing the removed WARP device waits for the CPU still running the dispatch, so unlike a real GPU the
    // recovery only returns once the work is over; the stall itself is caught long before (stalled_ms below).
    std::printf("recover: back after %.1f s (work ~%.0f s)\n", elapsed, kWorkSeconds);
    CHECK(!ex->gpu_stall_stopped());
    CHECK(!ex->faulted());
    if (ex->faulted()) std::fprintf(stderr, "fault: %s\n", ex->stats().fault_record.c_str());
    CHECK(ex->stats().recoveries >= 1);
    CHECK(ex->stats().recovery_failures == 0);
    const std::string sj = ex->stats_json();
    CHECK(sj.find("\"gpu_stall_events\": 1") != std::string::npos);
    CHECK(sj.find("\"gpu_stall_removals\": 1") != std::string::npos);
    CHECK(sj.find("\"gpu_stall_stops\": 0") != std::string::npos);
    CHECK(sj.find("\"gpu_stall_action\": \"recover\"") != std::string::npos);
    CHECK(sj.find("\"gpu_stall_last\": {\"kind\": \"gpu_stall\", \"action\": \"recover\"") != std::string::npos);
    CHECK(sj.find("fault_record") == std::string::npos);
    CHECK(std::strtoull(stall_json_field(sj.substr(sj.find("\"gpu_stall_last\"")), "stalled_ms").c_str(), nullptr, 10) <
          kStallMs + 3000);  // caught while the dispatch ran, not after it

    // The work continues on the rebuilt device: a fresh dispatch computes the right value and presents.
    const uint32_t n = 50000;
    gpu::CommandEncoder again;
    emit_frame(again, n);
    CHECK(ex->execute(again.data(), again.size()) == 1);
    ex->wait_idle();
    std::vector<uint8_t> out;
    std::string err;
    CHECK(ex->read_buffer(kBuf, 0, 16, &out, &err));
    uint32_t d[4] = {0, 0, 0, 0};
    if (out.size() == 16) std::memcpy(d, out.data(), 16);
    CHECK(d[2] == hash_chain(n));
    CHECK(d[3] >= 1);
    CHECK(ex->stats().device_errors == 0 || ex->stats().device_lost_events >= 1);
    CHECK(!ex->faulted());
    // The watch was re-armed on the new device: no further stall from the small frames after it.
    CHECK(ex->stats_json().find("\"gpu_stall_events\": 1") != std::string::npos);
}
}  // namespace

int main() {
#ifndef _WIN32
    std::printf("test_native_exec_gpu_stall: skipped (the stall watch is D3D12 only)\n");
    return 77;
#else
    const char* run = std::getenv("PG6_RUN_GPU_STALL_E2E");
    if (!run || run[0] != '1') {
        std::printf("test_native_exec_gpu_stall: skipped (~30 s on WARP; set PG6_RUN_GPU_STALL_E2E=1 to run)\n");
        return 77;
    }
    int skip = 0;
    uint32_t iters = 0;
    {
        ExecutorOptions o = warp_options(GpuStallAction::Report);
        o.gpu_stall_ms = 0;  // no watch while calibrating
        auto ex = create_warp(o, &skip);
        if (!ex) return skip ? 77 : 1;
        std::printf("adapter: %s (%s)\n", ex->adapter().description.c_str(), ex->adapter().backend.c_str());
        if (ex->adapter().backend != "d3d12") {
            std::printf("test_native_exec_gpu_stall: skipped (WARP is not a D3D12 adapter here)\n");
            return 77;
        }
        gpu::CommandEncoder setup;
        emit_setup(setup);
        ex->execute(setup.data(), setup.size());
        iters = calibrate(*ex, kWorkSeconds);
        std::printf("calibrated: %u loop iterations ~ %.0f s of WARP time\n", iters, kWorkSeconds);
    }
    test_stop(iters);
    test_recover(iters);
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_native_exec_gpu_stall: ok\n");
    return 0;
#endif
}

// Host-side thread budget under --browser-profile, on Dawn's software (WARP) adapter, no game (#2419, #663, #2633).
//
// The browser-parity guard (guest/browser_parity_limit.h) hard-stops a boot at 64 Chrome em-pthread workers, counted as
//   1 main guest + live guest-spawned + live runtime helpers (os::ScopedRuntimeWasmThread) + untracked allowance.
// The title's own threads share that ceiling, so the host side (executor, compile / replay workers, DirectStorage pool,
// XTaskQueue pool, timers, input sampler) gets what is left: kHostThreadBudget below. This test starts those subsystems
// without a title, drives each to the maximum the browser profile lets it reach, and fails when the guard's own thread
// count (os::exact_wasm_equivalent_threads, the same function the live stop samples) goes over the budget at any sample.
//
// What runs:
//   - a LivePump (the pump thread owns the executor) on WARP with async pipelines, the compile cap at the browser budget,
//     the shader workers and the replay builders at their --browser-profile values, and the GPU stall watcher;
//     kPipelines distinct compute pipelines are created in one burst (a compile burst through Dawn's own worker pool),
//     recorded by a first executor and replayed (joined with the live creations) by a second one,
//   - the DirectStorage worker pool at its profile cap, driven through the scheduler (dstorage_parallel_for_tests),
//   - the shared XTaskQueue pool and the delay timer, driven by a burst of callbacks over many queues,
//   - the GameInput press sampler.
// Not started: the XMA worker and the mmdevice pacer need a guest APU / audio stream (a title); both hold
// ScopedRuntimeWasmThread and are inside the guard's count when a title runs them.
//
// A sampler thread records every thread of the process (SetThreadDescription / GetThreadDescription name) every few
// ms. The per-owner table (peak count per description, unnamed = Dawn / the D3D12 driver / the CRT) is printed on
// failure and always at the end. Windows only (the table needs the thread snapshot API); skips (77) elsewhere and
// without an adapter. ~10 s on a CI runner.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/native_exec/compile_cap_model.h"
#include "gpu/native_exec/live_pump.h"
#include "gpu/native_exec/native_executor.h"
#include "gpu/native_exec/shader_workers.h"
#include "guest/browser_parity_limit.h"
#include "guest/browser_profile.h"
#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"
#include "os/threading.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"
#include "test_scratch.h"

// After the project headers: they declare their own HRESULT in a namespace.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_exec_thread_budget.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu::native_exec;
namespace bp = playgta6::guest::browser_profile;

// ---- the budget: the one place to tighten it ----
// Threads of the title itself (guest-spawned: the main loop's workers, job system, audio / streaming threads) that the
// host side must leave free under the guard's ceiling. Half of it for now; the boot report's `wasm_threads.guest_peak`
// is the number to replace it with once it is measured on a full boot. A lower host budget needs no other change.
constexpr uint32_t kGuestThreadReserve = 32;
constexpr uint32_t kThreadCeiling = static_cast<uint32_t>(guest::BrowserParityLimits::kMaxThreads);
constexpr uint32_t kHostThreadBudget = kThreadCeiling - kGuestThreadReserve;
// The test's own workload size.
constexpr uint32_t kPipelines = 96;     // distinct compute pipelines in the compile burst
constexpr uint32_t kQueues = 16;        // XTaskQueue queues of the callback burst
constexpr uint32_t kDStorageJobs = 32;  // parallel jobs of the DirectStorage burst

// ---- the per-owner thread table ----
struct Sample {
    uint32_t exact = 0;  // os::exact_wasm_equivalent_threads(0): what the guard's live stop compares with the ceiling
    uint32_t total = 0;  // every OS thread of the process but the sampler (Dawn / driver threads included)
    uint32_t pg6 = 0;    // threads whose description starts with pg6- / pg6_
    std::map<std::string, uint32_t> owners;  // description (or <unnamed>) -> threads
};

#ifdef _WIN32
Sample take_sample(DWORD skip_tid) {
    Sample s;
    s.exact = os::exact_wasm_equivalent_threads(0);
    using GetThreadDescFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const GetThreadDescFn get_desc = reinterpret_cast<GetThreadDescFn>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32"), "GetThreadDescription")));
    const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return s;
    const DWORD pid = GetCurrentProcessId();
    THREADENTRY32 te{};
    te.dwSize = sizeof te;
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid || te.th32ThreadID == skip_tid) continue;
        ++s.total;
        std::string name;
        if (HANDLE th = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID)) {
            PWSTR w = nullptr;
            if (get_desc && SUCCEEDED(get_desc(th, &w)) && w != nullptr) {
                for (const wchar_t* p = w; *p != L'\0' && name.size() < 48; ++p) name.push_back(*p < 0x7f && *p >= 0x20 ? static_cast<char>(*p) : '?');
                LocalFree(w);
            }
            CloseHandle(th);
        }
        if (name.empty()) name = "<unnamed>";
        else if (name.rfind("pg6-", 0) == 0 || name.rfind("pg6_", 0) == 0) ++s.pg6;
        ++s.owners[name];
    }
    CloseHandle(snap);
    return s;
}
#else
Sample take_sample(unsigned long) { return Sample{}; }
#endif

// Runs take_sample every few ms and keeps the highest of each measure, the per-owner maxima, and the sample of the
// highest guard count (the table to print when the budget is broken).
class PeakSampler {
public:
    void start() {
        thread_ = std::thread([this] {
            os::name_this_thread(L"pg6-native-thread-budget-sampler");
#ifdef _WIN32
            const DWORD self = GetCurrentThreadId();
#else
            const unsigned long self = 0;
#endif
            while (!stop_.load(std::memory_order_acquire)) {
                observe(take_sample(self));
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        });
    }
    void stop() {
        stop_.store(true, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
    }
    // The sampled peak or the counter's own high-water mark (exact, no sampling gap), whichever is higher.
    uint32_t peak_exact() const {
        return std::max(peak_exact_, os::exact_wasm_equivalent_threads(0) - os::live_runtime_wasm_thread_count() + os::peak_runtime_wasm_thread_count());
    }
    uint32_t peak_total() const { return peak_total_; }
    uint32_t peak_pg6() const { return peak_pg6_; }
    uint32_t samples() const { return samples_; }
    uint32_t owner_peak(const char* name) const {
        const auto it = owner_peak_.find(name);
        return it == owner_peak_.end() ? 0u : it->second;
    }
    void print_table(const char* why) const {
        std::fprintf(stderr, "[thread budget] %s: %u samples; peak guard count %u (budget %u = %u ceiling - %u guest reserve), "
                             "peak OS threads %u, peak pg6-named %u\n",
                     why, samples_, peak_exact_, kHostThreadBudget, kThreadCeiling, kGuestThreadReserve,
                     peak_total_, peak_pg6_);
        std::fprintf(stderr, "[thread budget]   owner (thread description)         peak   at the guard-count peak\n");
        std::vector<std::pair<std::string, uint32_t>> rows(owner_peak_.begin(), owner_peak_.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
        for (const auto& r : rows) {
            const auto at = at_peak_.owners.find(r.first);
            std::fprintf(stderr, "[thread budget]   %-36s %4u   %4u\n", r.first.c_str(), r.second,
                         at == at_peak_.owners.end() ? 0u : at->second);
        }
        std::fprintf(stderr, "[thread budget]   guard count at its peak = 1 main + %u live runtime helpers (ScopedRuntimeWasmThread) + %u allowance\n",
                     at_peak_runtime_, os::kUntrackedRuntimeWasmThreadAllowance);
    }

private:
    void observe(const Sample& s) {
        ++samples_;
        if (s.exact > peak_exact_ || samples_ == 1) {
            peak_exact_ = s.exact;
            at_peak_ = s;
            at_peak_runtime_ = s.exact >= 1 + os::kUntrackedRuntimeWasmThreadAllowance ? s.exact - 1 - os::kUntrackedRuntimeWasmThreadAllowance : 0;
        }
        if (s.total > peak_total_) peak_total_ = s.total;
        if (s.pg6 > peak_pg6_) peak_pg6_ = s.pg6;
        for (const auto& o : s.owners) {
            uint32_t& p = owner_peak_[o.first];
            if (o.second > p) p = o.second;
        }
    }

    std::thread thread_;
    std::atomic<bool> stop_{false};
    uint32_t peak_exact_ = 0, peak_total_ = 0, peak_pg6_ = 0, samples_ = 0, at_peak_runtime_ = 0;
    std::map<std::string, uint32_t> owner_peak_;
    Sample at_peak_;
};

// ---- --browser-profile: every pool at the most a user could ask for, then the profile's table applied ----
// Native maxima: DirectStorage 16 workers, PG6_SHADER_WORKERS 16 (shader_workers.h), replay threads: whatever is asked
// (the compile cap clamps it). The profile rows cap them; a row someone adds to kKnobs for another pool shows up in
// the failure text, not here (the executor reads its env / options itself).
int64_t profile_value(const char* key, int64_t asked) {
    for (const bp::Knob& k : bp::kKnobs)
        if (std::strcmp(k.key, key) == 0) return bp::resolve(k, asked, false).effective;
    std::fprintf(stderr, "FAIL: browser_profile::kKnobs has no row '%s'\n", key);
    ++g_failures;
    return asked;
}

struct Profile {
    uint32_t dstorage_workers = 0;
    uint32_t shader_workers = 0;
    uint32_t replay_threads = 0;
    uint32_t submit_max_passes = 0, submit_max_indirect = 0;
};

Profile apply_browser_profile() {
    Profile p;
    p.dstorage_workers = static_cast<uint32_t>(profile_value("dstorage_workers", 16));
    p.shader_workers = static_cast<uint32_t>(profile_value("shader_workers", 16));
    p.replay_threads = static_cast<uint32_t>(profile_value("pipeline_replay_threads", 16));
    p.submit_max_passes = static_cast<uint32_t>(profile_value("submit_max_passes", 0));
    p.submit_max_indirect = static_cast<uint32_t>(profile_value("submit_max_indirect", 0));
    os::scarlett::guest_api::set_dstorage_worker_threads(p.dstorage_workers);
#ifdef _WIN32
    _putenv_s("PG6_SHADER_WORKERS", std::to_string(p.shader_workers).c_str());
#else
    setenv("PG6_SHADER_WORKERS", std::to_string(p.shader_workers).c_str(), 1);
#endif
    return p;
}

// ---- the synthetic stream: kPipelines distinct compute pipelines, each dispatched once ----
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

constexpr uint64_t kHashBase = 0x00b0d9e700000000ull;
constexpr uint32_t kBufA = 100, kBufB = 101, kBgl = 120, kPl = 121, kBg = 140, kCsBase = 1000, kPipeBase = 2000;
constexpr uint32_t kWords = 64;

std::string hash_text(uint64_t h) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%016llx", static_cast<unsigned long long>(h));
    return b;
}

// Tens of ALU rounds, so DXC and the driver have something to chew on; the constants make every one distinct.
std::string shader_source(uint32_t i) {
    char b[768];
    std::snprintf(b, sizeof b,
                  "@group(0) @binding(0) var<storage, read> src: array<u32>;\n"
                  "@group(0) @binding(1) var<storage, read_write> dst: array<u32>;\n"
                  "@compute @workgroup_size(32) fn cs_main(@builtin(global_invocation_id) g: vec3u) {\n"
                  "  var x = src[g.x] + %uu;\n"
                  "  for (var r = 0u; r < 96u; r = r + 1u) { x = x * %uu + (x >> 7u) + src[(g.x + r) & 63u]; }\n"
                  "  dst[g.x] = x ^ %uu;\n"
                  "}\n",
                  i * 2654435761u + 1u, 1664525u + i * 2u, 0x9e3779b9u + i);
    return b;
}

bool write_pack(const std::string& path) {
    std::vector<std::string> sources;
    for (uint32_t i = 0; i < kPipelines; ++i) sources.push_back(shader_source(i));
    std::vector<uint8_t> pack = {'W', 'G', 'P', 'K', 1, 0, 0, 0};
    append(pack, static_cast<uint32_t>(kPipelines));
    append(pack, uint32_t{0});
    uint32_t offset = 16 + 20 * kPipelines;
    for (uint32_t i = 0; i < kPipelines; ++i) {
        append(pack, kHashBase + i);
        pack.push_back(3);  // compute
        pack.insert(pack.end(), 3, 0);
        append(pack, offset);
        const uint32_t len = static_cast<uint32_t>(sources[i].size());
        append(pack, len);
        offset += len;
    }
    for (const std::string& s : sources) pack.insert(pack.end(), s.begin(), s.end());
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(pack.data(), 1, pack.size(), f) == pack.size();
    std::fclose(f);
    return ok;
}

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, uint8_t buffer_type) {
    GpuBindGroupLayoutEntry e;
    std::memset(&e, 0, sizeof e);
    e.binding = binding;
    e.visibility = GpuShaderStageBits::Compute;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    e.binding_type = buffer_type;  // 1 storage, 2 read-only storage
    return e;
}

// Resources, then every pipeline created back to back (the burst), then one frame dispatching each of them.
std::vector<uint8_t> setup_stream() {
    gpu::CommandEncoder s;
    uint32_t a[kWords];
    for (uint32_t i = 0; i < kWords; ++i) a[i] = i * 2654435761u ^ 0x9e3779b9u;
    const uint32_t usage = GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst;
    s.create_buffer(kBufA, usage, kWords * 4);
    s.create_buffer(kBufB, usage, kWords * 4);
    s.write_buffer(kBufA, 0, a, sizeof a);
    std::vector<uint8_t> bgl;
    append(bgl, GpuCreateBindGroupLayoutPayload{kBgl, 2, 0, 0, 0});
    append(bgl, layout_entry(0, 2));
    append(bgl, layout_entry(1, 1));
    emit(s, GpuOpcode::CreateBindGroupLayout, bgl);
    std::vector<uint8_t> pl;
    append(pl, GpuCreatePipelineLayoutPayload{kPl, 1, 0, 0, 0});
    append(pl, kBgl);
    emit(s, GpuOpcode::CreatePipelineLayout, pl);
    std::vector<uint8_t> bg;
    append(bg, GpuCreateBindGroup2Payload{kBg, kBgl, 2, 0});
    const uint32_t buffers[2] = {kBufA, kBufB};
    for (uint32_t b = 0; b < 2; ++b) {
        GpuBindGroupEntry2 e;
        std::memset(&e, 0, sizeof e);
        e.binding = b;
        e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e.resource_id = buffers[b];
        append(bg, e);
    }
    emit(s, GpuOpcode::CreateBindGroup2, bg);
    for (uint32_t i = 0; i < kPipelines; ++i)
        s.create_shader_module(kCsBase + i, GpuShaderStage::Compute, hash_text(kHashBase + i).c_str());
    for (uint32_t i = 0; i < kPipelines; ++i) {
        GpuCreateComputePipeline2Payload cp;
        std::memset(&cp, 0, sizeof cp);
        cp.id = kPipeBase + i;
        cp.cs_module_id = kCsBase + i;
        cp.pipeline_layout_id = kPl;
        emit(s, GpuOpcode::CreateComputePipeline2, bytes_of(cp));
    }
    return std::vector<uint8_t>(s.data(), s.data() + s.size());
}

std::vector<uint8_t> frame_stream() {
    gpu::CommandEncoder s;
    s.begin_frame();
    for (uint32_t i = 0; i < kPipelines; ++i) {
        s.set_compute_pipeline(kPipeBase + i);
        emit(s, GpuOpcode::SetBindGroup2, bytes_of(GpuSetBindGroup2Payload{0, kBg, 0, 0}));
        s.dispatch_compute(1, 1, 1);
    }
    s.present();
    return std::vector<uint8_t>(s.data(), s.data() + s.size());
}

uint64_t json_field(const std::string& j, const char* block, const char* key) {
    const size_t at = j.find(std::string("\"") + block + "\": ");
    if (at == std::string::npos) return UINT64_MAX;
    const size_t k = j.find(std::string("\"") + key + "\": ", at);
    if (k == std::string::npos) return UINT64_MAX;
    return std::strtoull(j.c_str() + k + std::strlen(key) + 4, nullptr, 10);
}

const std::string kPackStr = pg6_test::scratch_path("test_native_exec_thread_budget.wgsl.pack");
const char* kPack = kPackStr.c_str();
const std::string kReplayFileStr = pg6_test::scratch_path("test_native_exec_thread_budget.pg6r");
const char* kReplayFile = kReplayFileStr.c_str();

struct PhaseResult {
    bool no_adapter = false;
    bool started = false;
    std::string stats_json;
    ExecutorStats stats;
    bool faulted = false;
};

// One executor on a LivePump (its thread owns the device) running the stream. `during` runs on this thread once the
// batches are queued, so the executor's compile burst overlaps with the other subsystems' bursts.
PhaseResult run_phase(const Profile& prof, bool replaying, const std::function<void()>& during) {
    PhaseResult r;
    LivePump<NativeExecutor> pump;
    pump.set_finish_hook([&r](NativeExecutor& ex) {
        r.stats_json = ex.stats_json();
        r.stats = ex.stats();
        r.faulted = ex.faulted();
    });
    NativeExecutor::CreateStatus status = NativeExecutor::CreateStatus::Ok;
    std::string error;
    auto factory = [&](std::string* err) -> std::unique_ptr<NativeExecutor> {
        ExecutorOptions o;
        o.width = 64;
        o.height = 32;
        o.force_fallback_adapter = true;  // WARP only: nothing here may touch the real GPU
        o.async_pipelines = true;
        o.pipeline_replay = kReplayFile;
        o.pipeline_replay_threads = replaying ? prof.replay_threads : 0;
        o.compile_concurrency = static_cast<int32_t>(kBrowserCompileBudget);  // the most any host gets
        o.submit_max_passes = prof.submit_max_passes;
        o.submit_max_indirect = prof.submit_max_indirect;
        o.pipeline_wait_frame_ns = o.pipeline_wait_fullscreen_ns = 120ull * 1000000000ull;  // a slow compile must not drop a dispatch
        auto ex = NativeExecutor::create(o, &status, &error);
        if (!ex) {
            *err = error;
            return nullptr;
        }
        std::string e2;
        if (!ex->load_wgsl_pack(kPack, &e2)) {
            *err = "load_wgsl_pack: " + e2;
            return nullptr;
        }
        return ex;
    };
    std::string start_error;
    if (!pump.start(factory, nullptr, nullptr, &start_error)) {
        if (status == NativeExecutor::CreateStatus::NoAdapter) {
            r.no_adapter = true;
            std::printf("test_native_exec_thread_budget: skipped (%s)\n", start_error.c_str());
        } else {
            std::fprintf(stderr, "FAIL: executor did not start: %s\n", start_error.c_str());
            ++g_failures;
        }
        return r;
    }
    r.started = true;
    const std::vector<uint8_t> setup = setup_stream();
    pump.submit(setup.data(), setup.size());
    const std::vector<uint8_t> frame = frame_stream();
    pump.submit(frame.data(), frame.size());
    if (during) during();
    pump.flush();
    pump.stop();  // the replay file of a recording run is saved when the executor goes away
    return r;
}

// ---- the other subsystems, each driven to its maximum ----
std::atomic<uint32_t> g_ds_jobs_done{0};
void dstorage_job(size_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));  // long enough that every helper worker joins in
    g_ds_jobs_done.fetch_add(1, std::memory_order_relaxed);
}

struct PoolsResult {
    uint32_t dstorage_workers = 0;
    size_t shared_pool_workers = 0;
    bool timer_running = false;
    uint32_t callbacks = 0, timers = 0;
};

PoolsResult drive_pools() {
    PoolsResult res;
    // GameInput press sampler: one thread while enabled.
    os::scarlett::set_game_input_press_sampler(true);
    // Delay timer: one process-wide thread, lazily started by the first delayed item.
    std::atomic<uint32_t> fired{0};
    for (int i = 0; i < 8; ++i)
        os::DelayTimer::instance().schedule(0xB0D9E7ull, static_cast<uint64_t>(i + 1), 20, [&](bool canceled) {
            if (!canceled) fired.fetch_add(1, std::memory_order_relaxed);
        });
    res.timer_running = os::DelayTimer::instance().thread_running();
    // XTaskQueue: kQueues thread-pool queues sharing one bounded pool; a burst of slow-ish callbacks on work + completion ports.
    std::vector<std::unique_ptr<os::XTaskQueue>> queues;
    for (uint32_t i = 0; i < kQueues; ++i)
        queues.push_back(std::make_unique<os::XTaskQueue>(os::XTaskQueue::DispatchMode::ThreadPool,
                                                          os::XTaskQueue::DispatchMode::ThreadPool, 1u, (i % 2) == 1, (i % 3) == 1));
    std::atomic<uint32_t> ran{0};
    for (auto& q : queues)
        for (int k = 0; k < 8; ++k) {
            q->submit_work([&] { std::this_thread::sleep_for(std::chrono::milliseconds(3)); ran.fetch_add(1, std::memory_order_relaxed); });
            q->submit_completion([&] { ran.fetch_add(1, std::memory_order_relaxed); });
        }
    // DirectStorage: a multi-span batch fans out across the pool (lazy growth up to the configured cap).
    g_ds_jobs_done.store(0);
    os::scarlett::guest_api::dstorage_parallel_for_tests(kDStorageJobs, &dstorage_job);
    res.dstorage_workers = os::scarlett::guest_api::dstorage_active_worker_count();
    res.shared_pool_workers = os::XTaskQueue::shared_pool_worker_count();
    for (auto& q : queues) q->terminate(true, false);
    queues.clear();
    res.callbacks = ran.load();
    for (int i = 0; i < 200 && fired.load() < 8; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    res.timers = fired.load();
    os::scarlett::set_game_input_press_sampler(false);
    return res;
}
}  // namespace

int main() {
#ifndef _WIN32
    std::printf("test_native_exec_thread_budget: skipped (Windows thread descriptions only)\n");
    return 77;
#else
    const auto t0 = std::chrono::steady_clock::now();
    if (!write_pack(kPack)) {
        std::fprintf(stderr, "FAIL: cannot write %s\n", kPack);
        return 1;
    }
    std::error_code ec;
    std::filesystem::remove(kReplayFile, ec);
    const Profile prof = apply_browser_profile();
    std::printf("browser profile: dstorage workers %u, shader workers %u, replay threads %u, compile cap %u; host thread budget %u\n",
                prof.dstorage_workers, prof.shader_workers, prof.replay_threads, kBrowserCompileBudget, kHostThreadBudget);
    CHECK(prof.dstorage_workers >= 1 && prof.dstorage_workers <= 4);  // the browser clamp
    CHECK(prof.shader_workers >= 1 && prof.shader_workers <= 2);

    os::reset_runtime_wasm_thread_peak();
    PeakSampler sampler;
    sampler.start();

    // 1. A recording run: the burst of compiles, saved as the replay file.
    const PhaseResult rec = run_phase(prof, false, {});
    int skip = rec.no_adapter ? 1 : 0;
    PhaseResult rep;
    PoolsResult pools;
    if (!skip && rec.started) {
        CHECK(!rec.faulted && rec.stats.device_errors == 0);
        CHECK(rec.stats.async_pipelines >= kPipelines);
        CHECK(std::filesystem::exists(kReplayFile));
        // 2. The replay run: replay builders + the live creations of the same pipelines (joined) + the other pools, together.
        rep = run_phase(prof, true, [&] { pools = drive_pools(); });
        skip = rep.no_adapter ? 1 : 0;
    }
    sampler.stop();
    std::filesystem::remove(kPack, ec);
    std::filesystem::remove(kReplayFile, ec);
    if (skip) return 77;
    if (!rec.started || !rep.started) {
        std::fprintf(stderr, "FAIL: a phase did not run\n");
        return 1;
    }

    // The workload really reached the pools' maxima (otherwise a pass says nothing).
    CHECK(!rep.faulted && rep.stats.device_errors == 0);
    CHECK(rep.stats.async_pipelines >= kPipelines);
    CHECK(json_field(rep.stats_json, "pipeline_replay", "loaded") >= kPipelines);  // the replay builders had work
    CHECK(pools.dstorage_workers >= 2 && pools.dstorage_workers <= prof.dstorage_workers);
    CHECK(g_ds_jobs_done.load() == kDStorageJobs);
    CHECK(pools.shared_pool_workers >= 2 && pools.shared_pool_workers <= os::XTaskQueue::kMaxSharedPoolWorkers);
    CHECK(pools.timer_running && pools.timers == 8);
    CHECK(pools.callbacks == kQueues * 8 * 2);
    // Per-pool bounds (the profile's caps and each pool's own constant), by thread description.
    CHECK(sampler.owner_peak("pg6-dstorage") <= prof.dstorage_workers);
    CHECK(sampler.owner_peak("pg6-shader-worker") <= prof.shader_workers);
    CHECK(sampler.owner_peak("pg6-pipe-replay") <= prof.replay_threads);
    CHECK(sampler.owner_peak("pg6-xtask-pool") <= os::XTaskQueue::kMaxSharedPoolWorkers);
    CHECK(sampler.owner_peak("pg6-delay-timer") <= 1);
    CHECK(sampler.owner_peak("pg6-gameinput") <= 1);
    CHECK(sampler.owner_peak("pg6-shader-worker") >= 1 && sampler.owner_peak("pg6-pipe-replay") >= 1);  // both compile-side pools were seen
    CHECK(sampler.owner_peak("pg6-native-live-pump") >= 1 && sampler.owner_peak("pg6-gpu-stall") >= 1);  // the sampler sees the names

    // The budget: the guard's own count, and every pg6-named thread (native-only ones included) against the same number.
    const bool over = sampler.peak_exact() > kHostThreadBudget || sampler.peak_pg6() > kHostThreadBudget;
    if (sampler.peak_exact() > kHostThreadBudget)
        std::fprintf(stderr, "FAIL: guard thread count peaked at %u, host budget is %u (%u ceiling - %u reserved for the title)\n",
                     sampler.peak_exact(), kHostThreadBudget, kThreadCeiling, kGuestThreadReserve);
    if (sampler.peak_pg6() > kHostThreadBudget)
        std::fprintf(stderr, "FAIL: %u pg6-named host threads at once, host budget is %u\n", sampler.peak_pg6(), kHostThreadBudget);
    CHECK(!over);
    sampler.print_table(over ? "OVER BUDGET" : "ok");
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_native_exec_thread_budget: %s (%.1f s, %u samples, guard count peak %u / %u)\n", g_failures ? "FAILED" : "ok", secs,
                sampler.samples(), sampler.peak_exact(), kHostThreadBudget);
    return g_failures ? 1 : 0;
#endif
}

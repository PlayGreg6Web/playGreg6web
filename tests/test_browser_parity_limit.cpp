// Always-on live Chrome Wasm64 browser-parity ceiling checks (guest/browser_parity_limit.h) and
// `browser_parity_limit` fault-record emission in `guest/boot.cpp` (#2419, #663).

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "guest/boot.h"
#include "guest/browser_parity_limit.h"
#include "guest/browser_parity_peaks.h"
#include "guest/guest_runtime.h"
#include "os/host_memory_attribution.h"
#include "os/image_loader.h"
#include "os/runtime_thread_counter.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_scarlett.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_browser_parity_limit.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(cond) check_impl(static_cast<bool>(cond), #cond, __LINE__)

using namespace playgta6;
using namespace playgta6::guest;
using namespace playgta6::os;

constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kMiB = uint64_t{1} << 20;

void test_fixed_limits() {
    static_assert(BrowserParityLimits::kMaxThreads == 64ULL);
    static_assert(BrowserParityLimits::kMaxHostPrivateBytes == 12ULL * kGiB);
    static_assert(BrowserParityLimits::kMaxGpuLocalBytes == 3ULL * kGiB);
    static_assert(BrowserParityLimits::kMaxDStorageBusyMs == 30000ULL);
    CHECK(BrowserParityLimits::kMaxThreads == 64ULL);
    CHECK(BrowserParityLimits::kMaxHostPrivateBytes == 12ULL * kGiB);
    CHECK(BrowserParityLimits::kMaxGpuLocalBytes == 3ULL * kGiB);
    CHECK(BrowserParityLimits::kMaxDStorageBusyMs == 30000ULL);
}

void test_within_limits_and_zero_samples() {
    // All-zero (missing / unavailable platform telemetry) must never false-trigger.
    const BrowserParityBreach zero = check_browser_parity_limits(BrowserParityLiveSample{});
    CHECK(!zero.exceeded);
    CHECK(std::strcmp(zero.metric, "") == 0);
    CHECK(zero.value == 0);
    CHECK(zero.limit == 0);
    CHECK(zero.message.empty());

    // Exact-at-ceiling values are allowed (strictly `>` triggers the hard stop).
    BrowserParityLiveSample at_limit;
    at_limit.thread_count = BrowserParityLimits::kMaxThreads;
    at_limit.host_private_bytes = BrowserParityLimits::kMaxHostPrivateBytes;
    at_limit.gpu_local_bytes = BrowserParityLimits::kMaxGpuLocalBytes;
    at_limit.dstorage_busy_ms = BrowserParityLimits::kMaxDStorageBusyMs;
    const BrowserParityBreach ok = check_browser_parity_limits(at_limit);
    CHECK(!ok.exceeded);
    CHECK(ok.message.empty());

    // Typical synthetic unit-test footprint.
    BrowserParityLiveSample synthetic;
    synthetic.thread_count = 6;
    synthetic.host_private_bytes = 128ULL * kMiB;
    synthetic.gpu_local_bytes = 0;
    synthetic.dstorage_busy_ms = 0;
    CHECK(!check_browser_parity_limits(synthetic).exceeded);
}

void test_individual_breaches_and_exact_messages() {
    // 1. thread_count boundary (+1) and realistic Chrome pthread wall (67).
    {
        BrowserParityLiveSample s;
        s.thread_count = 65;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(std::strcmp(b.metric, "thread_count") == 0);
        CHECK(b.value == 65);
        CHECK(b.limit == 64);
        CHECK(b.message ==
              "[browser-parity] HARD STOP: thread_count (65) exceeded Chrome Wasm64 limit (64). "
              "Fix this browser limit first before continuing native-only work (always-on, no opt-out; see #2419).");
    }
    {
        BrowserParityLiveSample s;
        s.thread_count = 67;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(b.message ==
              "[browser-parity] HARD STOP: thread_count (67) exceeded Chrome Wasm64 limit (64). "
              "Fix this browser limit first before continuing native-only work (always-on, no opt-out; see #2419).");
    }

    // 2. host_private_bytes boundary (+1) and realistic 12.50 GiB.
    {
        BrowserParityLiveSample s;
        s.host_private_bytes = BrowserParityLimits::kMaxHostPrivateBytes + 1;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(std::strcmp(b.metric, "host_private_bytes") == 0);
        CHECK(b.value == BrowserParityLimits::kMaxHostPrivateBytes + 1);
        CHECK(b.limit == BrowserParityLimits::kMaxHostPrivateBytes);
    }
    {
        BrowserParityLiveSample s;
        s.host_private_bytes = 12ULL * kGiB + 512ULL * kMiB;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(std::strcmp(b.metric, "host_private_bytes") == 0);
        CHECK(b.message ==
              "[browser-parity] HARD STOP: host_private_bytes (12.50 GiB) exceeded Chrome Wasm64 limit (12.00 GiB). "
              "Fix this browser limit first before continuing native-only work (always-on, no opt-out; see #2419).");
    }

    // 3. gpu_local_bytes boundary (+1) and realistic 3.50 GiB.
    {
        BrowserParityLiveSample s;
        s.gpu_local_bytes = BrowserParityLimits::kMaxGpuLocalBytes + 1;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(std::strcmp(b.metric, "gpu_local_bytes") == 0);
        CHECK(b.value == BrowserParityLimits::kMaxGpuLocalBytes + 1);
        CHECK(b.limit == BrowserParityLimits::kMaxGpuLocalBytes);
    }
    {
        BrowserParityLiveSample s;
        s.gpu_local_bytes = 3ULL * kGiB + 512ULL * kMiB;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(std::strcmp(b.metric, "gpu_local_bytes") == 0);
        CHECK(b.message ==
              "[browser-parity] HARD STOP: gpu_local_bytes (3.50 GiB) exceeded Chrome Wasm64 limit (3.00 GiB). "
              "Fix this browser limit first before continuing native-only work (always-on, no opt-out; see #2419).");
    }

    // 4. dstorage_busy_ms boundary (+1) and realistic 35000 ms.
    {
        BrowserParityLiveSample s;
        s.dstorage_busy_ms = 30001;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(std::strcmp(b.metric, "dstorage_busy_ms") == 0);
        CHECK(b.value == 30001);
        CHECK(b.limit == 30000);
        CHECK(b.message ==
              "[browser-parity] HARD STOP: dstorage_busy_ms (30001 ms) exceeded Chrome Wasm64 limit (30000 ms). "
              "Fix this browser limit first before continuing native-only work (always-on, no opt-out; see #2419).");
    }
}

void test_first_breach_precedence() {
    // All four exceeded -> thread_count reported first.
    BrowserParityLiveSample s;
    s.thread_count = 95;
    s.host_private_bytes = 22ULL * kGiB;
    s.gpu_local_bytes = 8ULL * kGiB;
    s.dstorage_busy_ms = 45000;
    CHECK(std::strcmp(check_browser_parity_limits(s).metric, "thread_count") == 0);

    // Threads within limit -> host_private_bytes reported first.
    s.thread_count = 64;
    CHECK(std::strcmp(check_browser_parity_limits(s).metric, "host_private_bytes") == 0);

    // Host private within limit -> gpu_local_bytes reported first.
    s.host_private_bytes = 12ULL * kGiB;
    CHECK(std::strcmp(check_browser_parity_limits(s).metric, "gpu_local_bytes") == 0);

    // GPU local within limit -> dstorage_busy_ms reported.
    s.gpu_local_bytes = 3ULL * kGiB;
    CHECK(std::strcmp(check_browser_parity_limits(s).metric, "dstorage_busy_ms") == 0);
}

void test_parse_dstorage_busy_ms() {
    CHECK(parse_dstorage_busy_ms("") == 0);
    CHECK(parse_dstorage_busy_ms("worker idle after 0 batches") == 0);
    CHECK(parse_dstorage_busy_ms("worker idle after 142 batches; queue 0x10") == 0);
    CHECK(parse_dstorage_busy_ms("worker busy 0 ms after 1 batches") == 0);
    CHECK(parse_dstorage_busy_ms("worker busy 1234 ms after 17 batches") == 1234);
    CHECK(parse_dstorage_busy_ms("worker busy 30001 ms after 5 batches; queue 0x1234 pending 4") == 30001);
    CHECK(parse_dstorage_busy_ms("worker busy 45000 ms") == 45000);
    CHECK(parse_dstorage_busy_ms("worker busy 45000 ms; registry busy") == 45000);
    CHECK(parse_dstorage_busy_ms("worker busy -5 ms after 2 batches") == 0);
    CHECK(parse_dstorage_busy_ms("worker busy abc ms after 2 batches") == 0);
    CHECK(parse_dstorage_busy_ms("worker busy 12345") == 0);
    CHECK(parse_dstorage_busy_ms("worker busy 12345 msx after 1 batches") == 0);
    CHECK(parse_dstorage_busy_ms("worker busy 999999999999999999999999999999 ms") ==
          std::numeric_limits<uint64_t>::max());
}

void test_unavailable_platform_fields_guarded() {
    // Even if stale/garbage numbers sit in the struct, `valid == false` / `have_gpu == false` must zero them.
    HostMemorySample mem;
    mem.private_bytes = 0;
    mem.stacks.valid = false;
    mem.stacks.threads = 250;
    mem.have_gpu = false;
    mem.gpu_local_usage = 10ULL * kGiB;

    const BrowserParityLiveSample sample = make_browser_parity_sample(mem, "worker idle after 10 batches");
    CHECK(sample.thread_count == 0);
    CHECK(sample.host_private_bytes == 0);
    CHECK(sample.gpu_local_bytes == 0);
    CHECK(sample.dstorage_busy_ms == 0);
    CHECK(!check_browser_parity_limits(sample).exceeded);

    // When valid flags are true, values flow through and breach cleanly.
    mem.stacks.valid = true;
    mem.stacks.threads = 95;
    mem.private_bytes = 21ULL * kGiB;
    mem.have_gpu = true;
    mem.gpu_local_usage = 7ULL * kGiB;
    const BrowserParityLiveSample valid_sample =
        make_browser_parity_sample(mem, "worker busy 32000 ms after 8 batches");
    CHECK(valid_sample.thread_count == 95);
    CHECK(valid_sample.host_private_bytes == 21ULL * kGiB);
    CHECK(valid_sample.gpu_local_bytes == 7ULL * kGiB);
    CHECK(valid_sample.dstorage_busy_ms == 32000);
    const BrowserParityBreach breach = check_browser_parity_limits(valid_sample);
    CHECK(breach.exceeded);
    CHECK(std::strcmp(breach.metric, "thread_count") == 0);
}

void test_wasm_equivalent_thread_attribution_enforces_chrome_limit() {
    // Realistic native boot (iter2-threads-vram-f5f89913): 51 spawned guest + 1 main + 2 runtime
    // + 3 native-only + 33 external NVIDIA/D3D12/Windows DLL threads = 90 OS threads total,
    // but only 54 Chrome Wasm64 em-pthread-equivalent threads (<= 64). Must NOT false-trigger.
    HostMemorySample mem;
    mem.stacks.valid = true;
    mem.stacks.threads = 90;
    mem.stacks.guest_threads = 52;
    mem.stacks.exe_threads = 57;
    mem.stacks.native_only_threads = 3;
    mem.stacks.external_dll_threads = 33;
    mem.stacks.wasm_equivalent_threads = 54;
    const BrowserParityLiveSample clean = make_browser_parity_sample(mem, "worker idle");
    CHECK(clean.thread_count == 54);
    CHECK(!check_browser_parity_limits(clean).exceeded);

    // True Wasm-equivalent overflow (65 > 64) ALWAYS triggers the hard stop (no opt-out).
    mem.stacks.threads = 98;
    mem.stacks.guest_threads = 64;
    mem.stacks.exe_threads = 68;
    mem.stacks.native_only_threads = 3;
    mem.stacks.external_dll_threads = 30;
    mem.stacks.wasm_equivalent_threads = 65;
    const BrowserParityLiveSample overflow = make_browser_parity_sample(mem, "worker idle");
    CHECK(overflow.thread_count == 65);
    const BrowserParityBreach breach = check_browser_parity_limits(overflow);
    CHECK(breach.exceeded);
    CHECK(std::strcmp(breach.metric, "thread_count") == 0);
    CHECK(breach.value == 65);
    CHECK(breach.limit == 64);

    // Floor at guest_threads even if wasm_equivalent_threads was not precomputed.
    HostMemorySample floor_mem;
    floor_mem.stacks.valid = true;
    floor_mem.stacks.threads = 90;
    floor_mem.stacks.exe_threads = 60;
    floor_mem.stacks.native_only_threads = 5;
    floor_mem.stacks.guest_threads = 66;
    const BrowserParityLiveSample floored = make_browser_parity_sample(floor_mem, "");
    CHECK(floored.thread_count == 66);
    CHECK(check_browser_parity_limits(floored).exceeded);

    // Invalid stacks flag still zeros wasm_equivalent_threads so unsupported platforms never false-trigger.
    floor_mem.stacks.valid = false;
    floor_mem.stacks.wasm_equivalent_threads = 99;
    CHECK(make_browser_parity_sample(floor_mem, "").thread_count == 0);
}

void test_exact_wasm_thread_counter_overrides_dawn_os_threads() {
    static_assert(kUntrackedRuntimeWasmThreadAllowance == 0u);

    // Live boot iter3-parity-f87773b5 shape: Dawn's statically-linked 16-thread WorkerTaskPool
    // inflates OS `wasm_equivalent_threads` to 78 (exe=79, native_only=1, total=90), while the
    // exact lock-free counter measures 50 guest + 8 runtime + 0 allowance = 58 Wasm64 pthreads.
    HostMemorySample mem;
    mem.stacks.valid = true;
    mem.stacks.threads = 90;
    mem.stacks.guest_threads = 50;
    mem.stacks.exe_threads = 79;
    mem.stacks.native_only_threads = 1;
    mem.stacks.external_dll_threads = 11;
    mem.stacks.wasm_equivalent_threads = 78;

    const BrowserParityLiveSample exact_ok = make_browser_parity_sample(mem, "worker idle", 58);
    CHECK(exact_ok.thread_count == 58);
    CHECK(!check_browser_parity_limits(exact_ok).exceeded);

    // Passing 0 preserves 100% backward compatibility with the 2-arg fallback.
    const BrowserParityLiveSample fallback = make_browser_parity_sample(mem, "worker idle", 0);
    CHECK(fallback.thread_count == 78);
    CHECK(check_browser_parity_limits(fallback).exceeded);

    // Exact overflow (> 64) ALWAYS triggers the hard stop even when OS stack telemetry is unavailable.
    HostMemorySample no_stacks;
    no_stacks.stacks.valid = false;
    const BrowserParityLiveSample exact_over = make_browser_parity_sample(no_stacks, "", 65);
    CHECK(exact_over.thread_count == 65);
    const BrowserParityBreach breach = check_browser_parity_limits(exact_over);
    CHECK(breach.exceeded);
    CHECK(std::strcmp(breach.metric, "thread_count") == 0);
    CHECK(breach.value == 65);
    CHECK(breach.limit == 64);

    // Verify helper formula with ScopedRuntimeWasmThread (allowance is 0 now that all runtime helpers
    // are directly instrumented).
    const uint32_t base_live = live_runtime_wasm_thread_count();
    {
        ScopedRuntimeWasmThread s1;
        ScopedRuntimeWasmThread s2;
        CHECK(live_runtime_wasm_thread_count() == base_live + 2u);
        const uint32_t exact = exact_wasm_equivalent_threads(49u);
        CHECK(exact == 1u + 49u + (base_live + 2u));
        CHECK(exact == 1u + 49u + (base_live + 2u) + kUntrackedRuntimeWasmThreadAllowance);
    }
    CHECK(live_runtime_wasm_thread_count() == base_live);
}

void test_game_input_sampler_wasm_thread_counter() {
    // Ensure clean baseline before starting the sampler thread.
    os::scarlett::set_game_input_press_sampler(false);
    struct SamplerCleanup {
        ~SamplerCleanup() { os::scarlett::set_game_input_press_sampler(false); }
    } cleanup;

    const uint32_t before = live_runtime_wasm_thread_count();
    reset_runtime_wasm_thread_peak();

    os::scarlett::set_game_input_press_sampler(true);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (live_runtime_wasm_thread_count() < before + 1u &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(live_runtime_wasm_thread_count() == before + 1u);
    CHECK(peak_runtime_wasm_thread_count() >= before + 1u);

    // Re-enabling while active must not spawn a second sampler thread.
    os::scarlett::set_game_input_press_sampler(true);
    CHECK(live_runtime_wasm_thread_count() == before + 1u);

    // Disabling joins the sampler thread synchronously, so the counter returns to baseline immediately.
    os::scarlett::set_game_input_press_sampler(false);
    CHECK(live_runtime_wasm_thread_count() == before);
}

// ---------------------------------------------------------------------------
// Minimal synthetic boot to verify `browser_parity_limit` fault_record JSON
// ---------------------------------------------------------------------------

constexpr uint64_t kTestBase = 0x140000000ULL;
constexpr uint32_t kTestEntryRva = 0x1000;
constexpr uint64_t kTestEntry = kTestBase + kTestEntryRva;
constexpr uint64_t kTestCallee = kTestBase + 0x1080;

void put32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

std::vector<uint8_t> build_minimal_pgim() {
    std::vector<uint8_t> text(0x200, 0x90);
    const uint64_t data_off = 4096;
    std::vector<uint8_t> out = {'P', 'G', 'I', 'M'};
    put32(out, 1);                      // version
    put32(out, 64);                     // header_size
    put32(out, 64);                     // section_entry_size
    put32(out, 0);                      // flags
    put32(out, 4096);                   // page_size
    put64(out, kTestBase);              // preferred_base
    put32(out, 0x2000);                 // size_of_image
    put32(out, 0x1000);                 // size_of_headers
    put32(out, kTestEntryRva);          // entry_point_rva
    put32(out, 1);                      // section_count
    put32(out, 0);                      // reserved0
    put32(out, 0);                      // reserved1
    put64(out, data_off + text.size()); // file_size
    // One .text section entry (64 bytes).
    std::string name = ".text";
    name.resize(16, '\0');
    out.insert(out.end(), name.begin(), name.end());
    put32(out, kTestEntryRva);
    put32(out, 0x1000);
    put32(out, os::pgim::kProtRead | os::pgim::kProtExecute);
    put32(out, 0);
    put64(out, data_off);
    put64(out, text.size());
    put64(out, os::pgim::fnv1a_64(text.data(), text.size()));
    put32(out, 0);
    put32(out, 0);
    out.resize(static_cast<size_t>(data_off), 0);
    out.insert(out.end(), text.begin(), text.end());
    return out;
}

std::string g_expected_parity_message;

void guest_callee(GuestState* state) {
    // Should never be reached once browser_parity_limit stop fault fires on dispatch.
    state->gpr[GuestReg::Rax] = 0;
}

void guest_entry_trigger_parity_stop(GuestState* state) {
    // Outlive one monitor interval so the guard samples (and records peaks) before the stop.
    std::this_thread::sleep_for(std::chrono::milliseconds(kBrowserParitySampleIntervalMs + 300));
    request_boot_stop_fault("browser_parity_limit", g_expected_parity_message);
    // Any indirect dispatch checks `g_stop_requested` -> `g_stop_fault_kind` and halts as Fault.
    __playgta6_indirect_call(state, kTestCallee);
}

void test_boot_fault_record_emission() {
    BrowserParityLiveSample over;
    over.thread_count = 67;
    const BrowserParityBreach breach = check_browser_parity_limits(over);
    CHECK(breach.exceeded);
    g_expected_parity_message = breach.message;

    const std::vector<uint8_t> image_bytes = build_minimal_pgim();
    os::pgim::MemoryImageReader reader(image_bytes.data(), image_bytes.size());

    static const LiftedFunctionEntry kTable[] = {
        {kTestEntry, &guest_entry_trigger_parity_stop},
        {kTestCallee, &guest_callee},
    };

    VirtualMemoryArena arena;
    os::win32::set_vmem_arena(&arena);

    BootModule mod;
    mod.image = &reader;
    mod.name = "parity_test.exe";
    mod.lifted_tables.push_back(kTable);

    BootConfig cfg;
    cfg.modules.push_back(std::move(mod));
    cfg.arena = &arena;
    cfg.run_tls_callbacks = false;
    cfg.log_progress = false;
    cfg.fault_record = true;

    const BootResult result = run_boot(cfg);
    CHECK(result.status == BootStatus::Fault);
    CHECK(result.report_json.find("\"status\": \"fault\"") != std::string::npos);
    CHECK(result.report_json.find("\"kind\": \"browser_parity_limit\"") != std::string::npos);
    const size_t fr_pos = result.report_json.find("\"fault_record\":");
    CHECK(fr_pos != std::string::npos);
    if (fr_pos != std::string::npos) {
        const std::string_view fr_tail = std::string_view(result.report_json).substr(fr_pos);
        CHECK(fr_tail.find("\"kind\": \"browser_parity_limit\"") != std::string_view::npos);
        CHECK(fr_tail.find("\"message\": \"" + breach.message + "\"") != std::string_view::npos);
        CHECK(fr_tail.find("\"browser_parity_peaks\": {\"sample_interval_ms\": 1000") != std::string_view::npos);
    }
    CHECK(result.report_json.find("\"browser_parity\": {\"peaks\": {\"sample_interval_ms\": 1000") != std::string::npos);
    CHECK(result.report_json.find("\"wasm_threads\": {\"peak\": ") != std::string::npos);
    CHECK(result.report_json.find("\"allowance\": 0, \"limit\": 64}") != std::string::npos);
    reset_boot();
}

void test_peaks_track_running_maximum() {
    BrowserParityPeaks peaks;
    CHECK(browser_parity_peaks_json(peaks) == "null");  // no sample yet: no peaks claimed

    BrowserParityLiveSample s;
    s.thread_count = 40;
    s.host_private_bytes = 4 * kGiB;
    s.dstorage_busy_ms = 1280;
    observe_browser_parity_peaks(peaks, s, 1000, "dll_main");
    s.thread_count = 99;  // a new peak, over the ceiling
    s.host_private_bytes = 2 * kGiB;  // lower: keeps the earlier peak
    s.dstorage_busy_ms = 0;
    observe_browser_parity_peaks(peaks, s, 3600, "entry");
    s.thread_count = 99;  // a tie keeps the first time and phase
    observe_browser_parity_peaks(peaks, s, 4600, "title");

    CHECK(peaks.samples == 3);
    CHECK(peaks.metrics[0].value == 99 && peaks.metrics[0].at_ms == 3600 && peaks.metrics[0].phase == "entry");
    CHECK(peaks.metrics[1].value == 4 * kGiB && peaks.metrics[1].at_ms == 1000 && peaks.metrics[1].phase == "dll_main");
    CHECK(peaks.metrics[2].value == 0);
    CHECK(peaks.metrics[3].value == 1280 && peaks.metrics[3].at_ms == 1000);
    CHECK(browser_parity_percent(99, BrowserParityLimits::kMaxThreads) > 154.6);
    CHECK(browser_parity_percent(99, BrowserParityLimits::kMaxThreads) < 154.8);
    CHECK(browser_parity_percent(5, 0) == 0.0);  // never divides by a zero limit

    const std::string json = browser_parity_peaks_json(peaks);
    CHECK(json.find("{\"sample_interval_ms\": 1000, \"samples\": 3, ") == 0);
    CHECK(json.find("\"thread_count\": {\"peak\": 99, \"limit\": 64, \"percent\": 154.7, \"at_ms\": 3600, \"phase\": \"entry\"}") != std::string::npos);
    CHECK(json.find("\"host_private_bytes\": {\"peak\": 4294967296, \"limit\": 12884901888, \"percent\": 33.3, ") != std::string::npos);
    CHECK(json.find("\"gpu_local_bytes\": {\"peak\": 0, \"limit\": 3221225472, \"percent\": 0.0, \"at_ms\": null, \"phase\": null}") != std::string::npos);
    CHECK(json.find("\"dstorage_busy_ms\": {\"peak\": 1280, \"limit\": 30000, \"percent\": 4.3, ") != std::string::npos);

    // The peaks never decide a stop: observing an over-ceiling sample leaves the guard's verdict to it.
    BrowserParityLiveSample over;
    over.thread_count = 99;
    CHECK(check_browser_parity_limits(over).exceeded);
}

void test_peak_tracker_reset_and_phase_escaping() {
    BrowserParityPeakTracker tracker;
    BrowserParityLiveSample s;
    s.thread_count = 7;
    tracker.observe(s, 250, "a\"b");
    CHECK(tracker.snapshot().samples == 1);
    CHECK(tracker.json().find("\"phase\": \"a\\\"b\"") != std::string::npos);
    tracker.reset();
    CHECK(tracker.snapshot().samples == 0);
    CHECK(tracker.json() == "null");
}

}  // namespace

int main() {
    test_fixed_limits();
    test_within_limits_and_zero_samples();
    test_individual_breaches_and_exact_messages();
    test_first_breach_precedence();
    test_parse_dstorage_busy_ms();
    test_unavailable_platform_fields_guarded();
    test_wasm_equivalent_thread_attribution_enforces_chrome_limit();
    test_exact_wasm_thread_counter_overrides_dawn_os_threads();
    test_game_input_sampler_wasm_thread_counter();
    test_peaks_track_running_maximum();
    test_peak_tracker_reset_and_phase_escaping();
    test_boot_fault_record_emission();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_browser_parity_limit: ok");
    return 0;
}

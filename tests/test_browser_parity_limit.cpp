// Always-on live Chrome Wasm64 browser-parity ceiling checks (guest/browser_parity_limit.h) and
// `browser_parity_limit` fault-record emission in `guest/boot.cpp` (#2419, #663).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "gpu/d3d12_guest_resources.h"
#include "guest/boot.h"
#include "guest/browser_parity_limit.h"
#include "guest/browser_parity_peaks.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/acp_hal_guest.h"
#include "os/game_input.h"
#include "os/host_memory_attribution.h"
#include "os/image_loader.h"
#include "os/runtime_thread_counter.h"
#include "os/vmem.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"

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
              "Fix this browser limit first before continuing native-only work (--browser-profile; see #2419).");
    }
    {
        BrowserParityLiveSample s;
        s.thread_count = 67;
        const BrowserParityBreach b = check_browser_parity_limits(s);
        CHECK(b.exceeded);
        CHECK(b.message ==
              "[browser-parity] HARD STOP: thread_count (67) exceeded Chrome Wasm64 limit (64). "
              "Fix this browser limit first before continuing native-only work (--browser-profile; see #2419).");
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
              "Fix this browser limit first before continuing native-only work (--browser-profile; see #2419).");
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
              "Fix this browser limit first before continuing native-only work (--browser-profile; see #2419).");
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
              "Fix this browser limit first before continuing native-only work (--browser-profile; see #2419).");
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
    // Dedicated `pg6-gameinput` thread is eliminated (#2419, #663): toggling the legacy sampler API
    // must spawn 0 runtime Wasm threads, and press-edge latching works via sample_game_input_presses()
    // + IGameInput::GetCurrentReading with 0 extra threads.
    alignas(16) playgta6::InputState sab{};
    os::scarlett::set_game_input_state(&sab, os::SeqlockMode::MonotonicSeq);
    struct InputCleanup {
        ~InputCleanup() {
            os::scarlett::set_game_input_press_sampler(false);
            os::scarlett::set_game_input_state(nullptr);
        }
    } cleanup;

    const uint32_t before = live_runtime_wasm_thread_count();
    reset_runtime_wasm_thread_peak();

    os::scarlett::set_game_input_press_sampler(true);
    CHECK(live_runtime_wasm_thread_count() == before);
    CHECK(peak_runtime_wasm_thread_count() == before);

    os::scarlett::set_game_input_press_sampler(true);
    CHECK(live_runtime_wasm_thread_count() == before);
    CHECK(peak_runtime_wasm_thread_count() == before);

    Pg6IGameInput* gi = nullptr;
    CHECK(pg6_xbox_GameInputCreate(&gi) == 0 && gi != nullptr);
    auto read_buttons = [&]() {
        Pg6IGameInputReading* r = nullptr;
        CHECK(gi->GetCurrentReading(os::scarlett::kGameInputKindGamepad, nullptr, &r) == 0 && r != nullptr);
        Pg6GameInputGamepadState gp{};
        CHECK(r->GetGamepadState(&gp));
        r->Release();
        return gp.buttons;
    };

    CHECK(read_buttons() == os::scarlett::gamepad_button::kNone);

    // Tap down, sample on write (as HostInputSource / InputScriptPlayer do), then release before poll.
    playgta6::InputState st{};
    st.buttons = os::input_button::kGamepadA;
    os::GameInputReader::write_monotonic(sab, st, false);
    os::scarlett::sample_game_input_presses();
    st.buttons = 0;
    os::GameInputReader::write_monotonic(sab, st, false);

    CHECK(read_buttons() == os::scarlett::gamepad_button::kA);
    CHECK(read_buttons() == os::scarlett::gamepad_button::kNone);
    CHECK(live_runtime_wasm_thread_count() == before);
    CHECK(peak_runtime_wasm_thread_count() == before);

    gi->Release();
    os::scarlett::set_game_input_press_sampler(false);
    CHECK(live_runtime_wasm_thread_count() == before);
    CHECK(peak_runtime_wasm_thread_count() == before);
}

void test_compare_pool_not_counted_as_wasm_thread() {
    // ComparePool is `#if !defined(__EMSCRIPTEN__)` native-only and does not exist in Chrome Wasm64,
    // so exercising it must NOT increment `live_runtime_wasm_thread_count()` or its peak (#2419, #663).
    const uint32_t before = live_runtime_wasm_thread_count();
    reset_runtime_wasm_thread_peak();

    constexpr size_t kPages = 512;
    constexpr uint64_t kBytes = uint64_t{kPages} * 4096u;  // 2 MiB >= kParallelMinBytes (1 MiB)
    std::vector<uint8_t> changed;
    gpu::d3d12_guest::compare_pages(
        kPages, kBytes, [](size_t idx) { return (idx % 17u) != 0u; }, &changed);

    CHECK(changed.size() == kPages);
    for (size_t i = 0; i < kPages; ++i) {
        CHECK(changed[i] == ((i % 17u) == 0u ? 1u : 0u));
    }
    CHECK(live_runtime_wasm_thread_count() == before);
    CHECK(peak_runtime_wasm_thread_count() == before);
}

// Exercises:
//  1. Standalone XMA fallback `pg6-xma` thread decodes voices and idle-retires back to 0 when
//     `enabled_now` drops to 0.
//  2. Handoff from standalone XMA fallback to `pg6-mmdevice` joins the fallback thread BEFORE
//     launching `pg6-mmdevice` (peak strictly +1, NEVER +2) and continues decoding under mmdevice.
//  3. Active XMA + running `pg6-mmdevice` + GameInput press-edge latching all run on the single
//     `pg6-mmdevice` service thread (live == base + 1, peak == base + 1).
void test_xma_folded_into_mmdevice_and_fallback_idle_retire() {
    namespace com = playgta6::guest::com;
    namespace ga = playgta6::os::scarlett::guest_api;

    ga::reset_audio_endpoint();
    ga::reset_xma_commands();
    ga::set_xma_worker_allowed_for_tests(true);

    VirtualMemoryArena arena;
    GuestThread gthread{};
    reset_guest_runtime();
    win32::set_vmem_arena(&arena);
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    CHECK(create_guest_thread(arena, 512 * 1024, gthread));
    ga::register_xbox_scarlett_guest_exports();

    auto invoke = [&](uint64_t target, const std::vector<uint64_t>& all) -> uint64_t {
        GuestState& state = gthread.state;
        const uint64_t saved_rsp = state.gpr[GuestReg::Rsp];
        // Match Win64 call ABI: 16-byte aligned before call, then 8-byte return address pushed
        // so stack arg 5+ starts at [rsp + 0x28].
        const uint64_t sp = ((saved_rsp - 0x200) & ~uint64_t{0xF}) - 8u;
        const uint64_t ret_addr = 0;
        CHECK(arena.write(sp, &ret_addr, sizeof(ret_addr)));
        for (size_t i = 4; i < all.size(); ++i) {
            CHECK(arena.write(sp + 0x28 + 8 * (i - 4), &all[i], sizeof(uint64_t)));
        }
        state.gpr[GuestReg::Rcx] = all.size() > 0 ? all[0] : 0;
        state.gpr[GuestReg::Rdx] = all.size() > 1 ? all[1] : 0;
        state.gpr[GuestReg::R8] = all.size() > 2 ? all[2] : 0;
        state.gpr[GuestReg::R9] = all.size() > 3 ? all[3] : 0;
        state.gpr[GuestReg::Rsp] = sp;
        __playgta6_indirect_call(&state, target);
        state.gpr[GuestReg::Rsp] = saved_rsp;
        return state.gpr[GuestReg::Rax];
    };
    auto dcall = [&](const char* dll, const char* name, std::initializer_list<uint64_t> args) -> uint64_t {
        const uint64_t proc = pg6_loader_resolve_import(dll, name);
        CHECK(proc != 0);
        const uint64_t addr = guest_callable_for_proc(proc);
        CHECK(addr != 0);
        return invoke(addr, std::vector<uint64_t>(args));
    };
    auto vcall = [&](uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) -> uint64_t {
        uint64_t vtbl = 0, fn = 0;
        CHECK(com::read_guest(obj, vtbl) && com::read_guest(vtbl + uint64_t{slot} * 8, fn));
        std::vector<uint64_t> all;
        all.reserve(1 + args.size());
        all.push_back(obj);
        all.insert(all.end(), args.begin(), args.end());
        return invoke(fn, all);
    };
    auto as_hr = [](uint64_t v) { return static_cast<int32_t>(static_cast<uint32_t>(v)); };
    auto load64 = [&](uint64_t va) {
        uint64_t v = 0;
        CHECK(com::read_guest(va, v));
        return v;
    };
    auto alloc_guid = [&](const com::Guid& g) {
        const uint64_t va = com::guest_alloc(16);
        CHECK(com::write_guest(va, g));
        return va;
    };

    // Build a valid 1-packet, 2-frame XMA2 input stream (8 x 256-byte output blocks total).
    std::vector<uint8_t> input(2048, 0xFF);
    const uint32_t header = (2u << 26) | (0u << 11);
    input[0] = static_cast<uint8_t>(header >> 24);
    input[1] = static_cast<uint8_t>(header >> 16);
    input[2] = static_cast<uint8_t>(header >> 8);
    input[3] = static_cast<uint8_t>(header);
    auto put_length = [&](uint32_t bit, uint32_t len) {
        for (uint32_t j = 0; j < 15; ++j) {
            const uint32_t a = bit + j;
            const uint8_t m = static_cast<uint8_t>(0x80u >> (a % 8));
            input[a / 8] = ((len >> (14 - j)) & 1u) != 0 ? (input[a / 8] | m) : (input[a / 8] & ~m);
        }
    };
    put_length(32, 3000);
    put_length(32 + 3000, 3000);
    std::vector<uint8_t> output(4 * 256, 0x77);

    const uint64_t contexts = com::guest_alloc(2 * 64);
    CHECK(contexts != 0);
    ga::set_xma_contexts_for_tests(contexts, 2);
    ga::set_xma_apu_map_for_tests([&](uint32_t apu, size_t bytes) -> uint8_t* {
        if (apu >= 0x1000 && apu + bytes <= 0x1000 + input.size()) {
            return input.data() + (apu - 0x1000);
        }
        if (apu >= 0x9000 && apu + bytes <= 0x9000 + output.size()) {
            return output.data() + (apu - 0x9000);
        }
        return nullptr;
    });

    auto reset_voice_ctx = [&]() {
        std::fill(output.begin(), output.end(), 0x77);
        uint32_t words[16] = {};
        words[0] = 1u | (1u << 20) | (4u << 22);  // 1 packet, input 0 valid, ring of 4 blocks
        words[1] = (3u << 27) | (1u << 31);       // 48 kHz mono, output writable
        words[5] = 0x1000;
        words[7] = 0x9000;
        CHECK(com::write_guest(contexts + 64, words, sizeof(words)));
    };

    const uint64_t out = com::guest_alloc(8);
    const uint64_t payload = com::guest_alloc(16);
    CHECK(as_hr(dcall("AcpHal.dll", "AcpHalCreate", {out})) == 0);
    const uint64_t hal = load64(out);
    CHECK(as_hr(vcall(hal, 0, {0x1000, 0x1000})) == 0);  // Connect
    auto submit_xma = [&](uint32_t cmd, uint32_t w0, uint32_t w1) {
        const uint32_t p[2] = {w0, w1};
        CHECK(com::write_guest(payload, p, sizeof(p)));
        CHECK(as_hr(vcall(hal, 2, {cmd, 0xF6F6F6F6u, 0xFFFFFFFFu, payload, 0})) == 0);
    };

    auto wait_until = [](auto pred, int timeout_ms = 2000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (!pred() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return pred();
    };

    const uint32_t base = live_runtime_wasm_thread_count();
    reset_runtime_wasm_thread_peak();

    // --- Phase 1: Standalone XMA fallback thread spawns on enable and idle-retires on disable ---
    reset_voice_ctx();
    submit_xma(5, 1, 0);  // enable voice 1 without mmdevice running
    CHECK(wait_until([&] { return ga::xma_command_stats().blocks_written >= 4 && ga::xma_command_stats().frames >= 1; }));
    CHECK(live_runtime_wasm_thread_count() == base + 1u);
    CHECK(peak_runtime_wasm_thread_count() == base + 1u);

    submit_xma(7, 1, 0);  // disable voice 1 -> fallback pg6-xma must idle-retire immediately
    CHECK(wait_until([&] { return live_runtime_wasm_thread_count() == base; }));
    CHECK(live_runtime_wasm_thread_count() == base);

    // --- Phase 2: Handoff from standalone fallback pg6-xma -> pg6-mmdevice (peak strictly +1) ---
    reset_runtime_wasm_thread_peak();
    reset_voice_ctx();
    submit_xma(5, 1, 0);
    CHECK(wait_until([&] { return ga::xma_command_stats().blocks_written >= 8 && ga::xma_command_stats().frames >= 2; }));
    CHECK(live_runtime_wasm_thread_count() == base + 1u);

    // Create + Initialize + Start an mmdevice IAudioClient stream (switches XMA driver to pg6-mmdevice).
    const uint64_t clsid_enum = alloc_guid(com::make_guid("bcde0395-e52f-467c-8e3d-c4579291692e"));
    const uint64_t iid_enum = alloc_guid(com::make_guid("a95664d2-9614-4f35-a746-de8db63617e6"));
    const uint64_t iid_ac = alloc_guid(com::make_guid("1cb9ad4c-dbfa-4c32-b178-c2f568a703b2"));
    CHECK(as_hr(dcall("combase.dll", "CoCreateInstance", {clsid_enum, 0, 0x17, iid_enum, out})) == 0);
    const uint64_t en = load64(out);
    CHECK(as_hr(vcall(en, 4, {0, 0, out})) == 0);  // GetDefaultAudioEndpoint
    const uint64_t dev = load64(out);
    CHECK(as_hr(vcall(dev, 3, {iid_ac, 1, 0, out})) == 0);  // Activate IAudioClient
    const uint64_t client = load64(out);
    CHECK(as_hr(vcall(client, 8, {out})) == 0);  // GetMixFormat
    const uint64_t fmt = load64(out);
    CHECK(as_hr(vcall(client, 3, {0, 0x00040000u, 0, 0, fmt, 0})) == 0);  // Initialize
    pg6_win32_co_task_mem_free(fmt);
    const win32::Handle audio_ev = win32::CreateEventW(nullptr, false, false, nullptr);
    CHECK(as_hr(vcall(client, 13, {static_cast<uint64_t>(audio_ev)})) == 0);  // SetEventHandle

    // Start() joins fallback pg6-xma BEFORE launching pg6-mmdevice -> peak stays strictly base + 1!
    CHECK(as_hr(vcall(client, 10)) == 0);  // IAudioClient::Start
    CHECK(wait_until([&] { return live_runtime_wasm_thread_count() == base + 1u; }));
    CHECK(live_runtime_wasm_thread_count() == base + 1u);
    CHECK(peak_runtime_wasm_thread_count() == base + 1u);

    // Advance read offset so pg6-mmdevice finishes decoding frame 2 of the already-enabled voice.
    submit_xma(18, 1, 4);
    CHECK(wait_until([&] { return ga::xma_command_stats().blocks_written >= 12 && ga::xma_command_stats().frames >= 3; }));
    CHECK(live_runtime_wasm_thread_count() == base + 1u);
    CHECK(peak_runtime_wasm_thread_count() == base + 1u);
    submit_xma(7, 1, 0);

    // --- Phase 3: Fresh XMA enable + GameInput press latch while pg6-mmdevice is active (+1 total) ---
    reset_runtime_wasm_thread_peak();
    const uint64_t blocks_before = ga::xma_command_stats().blocks_written;
    const uint64_t frames_before = ga::xma_command_stats().frames;
    reset_voice_ctx();
    submit_xma(5, 1, 0);  // wakes pg6-mmdevice immediately; must NOT spawn pg6-xma
    CHECK(wait_until([&] { return ga::xma_command_stats().blocks_written >= blocks_before + 4; }));
    submit_xma(18, 1, 3);
    CHECK(wait_until([&] { return ga::xma_command_stats().blocks_written >= blocks_before + 7; }));
    submit_xma(18, 1, 4);
    CHECK(wait_until([&] {
        const auto s = ga::xma_command_stats();
        return s.blocks_written >= blocks_before + 8 && s.frames >= frames_before + 2;
    }));
    CHECK(live_runtime_wasm_thread_count() == base + 1u);
    CHECK(peak_runtime_wasm_thread_count() == base + 1u);

    // Verify pg6-mmdevice also latches GameInput taps without a dedicated pg6-gameinput thread.
    alignas(16) playgta6::InputState sab{};
    os::scarlett::set_game_input_state(&sab, os::SeqlockMode::MonotonicSeq);
    Pg6IGameInput* gi = nullptr;
    CHECK(pg6_xbox_GameInputCreate(&gi) == 0 && gi != nullptr);
    playgta6::InputState st{};
    st.buttons = os::input_button::kGamepadB;
    os::GameInputReader::write_monotonic(sab, st, false);
    // Hold for 25 ms (> 10 ms audio quantum, >> 2 ms active-XMA quantum) so pg6-mmdevice observes it,
    // then release BEFORE GameInput::GetCurrentReading() is called.
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    st.buttons = 0;
    os::GameInputReader::write_monotonic(sab, st, false);
    Pg6IGameInputReading* r = nullptr;
    CHECK(gi->GetCurrentReading(os::scarlett::kGameInputKindGamepad, nullptr, &r) == 0 && r != nullptr);
    Pg6GameInputGamepadState gp{};
    CHECK(r->GetGamepadState(&gp));
    CHECK(gp.buttons == os::scarlett::gamepad_button::kB);
    r->Release();
    gi->Release();
    os::scarlett::set_game_input_state(nullptr);

    CHECK(live_runtime_wasm_thread_count() == base + 1u);
    CHECK(peak_runtime_wasm_thread_count() == base + 1u);

    // Clean teardown.
    submit_xma(7, 1, 0);
    CHECK(as_hr(vcall(hal, 1)) == 0);
    CHECK(vcall(hal, 5) == 0);
    vcall(client, 2);
    vcall(dev, 2);
    vcall(en, 2);
    win32::CloseHandle(audio_ev);
    ga::reset_audio_endpoint();
    ga::set_xma_apu_map_for_tests(nullptr);
    ga::set_xma_contexts_for_tests(0, 0);
    ga::reset_xma_commands();
    com::reset_com_bridge();
    destroy_guest_thread(arena, gthread);
    com::set_guest_memory(nullptr);
    reset_guest_runtime();
    win32::set_vmem_arena(nullptr);
    CHECK(live_runtime_wasm_thread_count() == base);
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
    if (result.report_json.find("\"kind\": \"browser_parity_limit\"") == std::string::npos) {
        // A different fault won the race: show which one, so a CI flake is diagnosable from the log.
        std::fprintf(stderr, "parity fault record missing; summary: %s\nreport: %.4000s\n",
                     result.summary.c_str(), result.report_json.c_str());
    }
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
    CHECK(result.report_json.find("\"browser_parity\": {\"hard_stop\": false, \"peaks\": {\"sample_interval_ms\": 1000") != std::string::npos);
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
    CHECK(json.find("\"thread_count\": {\"peak\": 99, \"limit\": 64, \"percent\": 154.7, \"at_ms\": 3600, \"phase\": \"entry\", \"first_over_ms\": 3600}") != std::string::npos);
    CHECK(json.find("\"host_private_bytes\": {\"peak\": 4294967296, \"limit\": 12884901888, \"percent\": 33.3, ") != std::string::npos);
    CHECK(json.find("\"gpu_local_bytes\": {\"peak\": 0, \"limit\": 3221225472, \"percent\": 0.0, \"at_ms\": null, \"phase\": null, \"first_over_ms\": null}") != std::string::npos);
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

void test_report_only_message_and_first_over() {
    // Native default (#2633): same verdict, report-only wording; --browser-profile keeps the hard stop.
    BrowserParityLiveSample over;
    over.thread_count = 65;
    const BrowserParityBreach report = check_browser_parity_limits(over, false);
    CHECK(report.exceeded);
    CHECK(std::strcmp(report.metric, "thread_count") == 0);
    CHECK(report.message ==
          "[browser-parity] over limit (report only): thread_count (65) exceeded Chrome Wasm64 limit (64). "
          "The native boot continues; --browser-profile makes this a hard stop (see #2633).");
    CHECK(check_browser_parity_limits(over, true).message.find("HARD STOP") != std::string::npos);
    CHECK(check_browser_parity_limits(BrowserParityLiveSample{}, false).message.empty());

    // first_over_ms: the first sample above the limit, kept when a later sample peaks higher.
    BrowserParityPeaks peaks;
    BrowserParityLiveSample s;
    s.thread_count = 64;  // at the limit: not over
    observe_browser_parity_peaks(peaks, s, 1000, "entry");
    CHECK(!peaks.metrics[0].over);
    s.thread_count = 65;
    observe_browser_parity_peaks(peaks, s, 52000, "title");
    s.thread_count = 70;
    observe_browser_parity_peaks(peaks, s, 60000, "world");
    CHECK(peaks.metrics[0].over && peaks.metrics[0].first_over_ms == 52000);
    CHECK(peaks.metrics[0].value == 70 && peaks.metrics[0].at_ms == 60000);
    CHECK(!peaks.metrics[1].over);
    const std::string json = browser_parity_peaks_json(peaks);
    CHECK(json.find("\"thread_count\": {\"peak\": 70, \"limit\": 64, \"percent\": 109.4, \"at_ms\": 60000, "
                    "\"phase\": \"world\", \"first_over_ms\": 52000}") != std::string::npos);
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
    test_compare_pool_not_counted_as_wasm_thread();
    test_xma_folded_into_mmdevice_and_fallback_idle_retire();
    test_peaks_track_running_maximum();
    test_peak_tracker_reset_and_phase_escaping();
    test_report_only_message_and_first_over();
    test_boot_fault_record_emission();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_browser_parity_limit: ok");
    return 0;
}

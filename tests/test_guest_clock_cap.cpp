// #2419: per-present guest clock cap (os/win32_kernel.h SetGuestClockPresentCap).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "guest/boot.h"
#include "os/host_alloc_purge.h"
#include "os/host_sleep.h"
#include "os/image_loader.h"
#include "os/vmem.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "CHECK failed at line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os::win32;
constexpr int64_t ms = 1'000'000LL;

int64_t at(int64_t raw_ms) {
    return GuestClockNsAtForTesting(raw_ms * ms) / ms;
}

// Guest ms at every 10 ms of host time in [from, to] never decreases.
bool monotonic(int64_t from_ms, int64_t to_ms) {
    int64_t last = at(from_ms);
    for (int64_t t = from_ms; t <= to_ms; t += 10) {
        const int64_t v = at(t);
        if (v < last) {
            return false;
        }
        last = v;
    }
    return true;
}

// The clock holds once a frame used its budget and runs again at the next present.
void test_hold_and_release() {
    ResetHostStallForTesting();
    SetHostGpuWaitCompensation(100 * ms, 10'000 * ms);
    SetGuestClockPresentCap(100 * ms, 1000 * ms, 1000 * ms);
    CHECK(at(1000) == 1000);
    CHECK(at(1050) == 1050);
    CHECK(at(1100) == 1100);
    CHECK(at(1500) == 1100);
    CHECK(monotonic(1000, 1500));
    NoteGuestPresentAtForTesting(1500 * ms);
    CHECK(at(1500) == 1100);
    CHECK(at(1550) == 1150);
    CHECK(at(1600) == 1200);
    CHECK(at(1700) == 1200);
    GuestClockCapStats s = GuestClockPresentCapStats();
    CHECK(s.budget_ns == 100 * ms);
    CHECK(s.held_ns == 400 * ms);
    CHECK(s.holds == 1);
    CHECK(s.presents == 1);
    // A present inside the budget releases nothing and starts a fresh budget.
    NoteGuestPresentAtForTesting(1700 * ms);  // held 100 ms
    NoteGuestPresentAtForTesting(1750 * ms);  // 50 ms used
    CHECK(at(1750) == 1250);
    CHECK(at(1850) == 1350);
    CHECK(at(1900) == 1350);
    s = GuestClockPresentCapStats();
    CHECK(s.held_ns == 500 * ms);
    CHECK(s.holds == 2);
    CHECK(s.presents == 3);
    // No present at all: the hold ends after max_hold, continuously.
    CHECK(at(2850) == 1350);
    CHECK(at(2900) == 1400);
    CHECK(monotonic(1500, 3000));
    NoteGuestPresentAtForTesting(3000 * ms);
    CHECK(at(3000) == 1500);
    CHECK(GuestClockPresentCapStats().held_ns == 1500 * ms);
    // Off: the clock runs on from where it is.
    SetGuestClockPresentCap(0, kGuestClockCapMaxHoldNs, 3000 * ms);
    CHECK(at(3000) == 1500);
    CHECK(at(5000) == 3500);
    ResetHostStallForTesting();
}

// The cap sits on top of the GPU-wait hold: a GPU freeze does not use up the frame's budget, the
// two holds split overlapping time without counting it twice, and the clock stays continuous.
void test_with_gpu_wait_hold() {
    ResetHostStallForTesting();
    SetHostGpuWaitCompensation(100 * ms, 10'000 * ms);
    SetGuestClockPresentCap(300 * ms, 10'000 * ms, 1000 * ms);
    const int64_t w = BeginHostGpuWaitAtForTesting(1000 * ms);
    CHECK(at(1100) == 1100);
    CHECK(at(2000) == 1100);  // GPU hold
    EndHostGpuWaitAtForTesting(w, 3000 * ms);
    CHECK(at(3000) == 1100);
    CHECK(at(3150) == 1250);
    CHECK(at(3200) == 1300);  // the budget is used: cap hold
    CHECK(at(4000) == 1300);
    // A GPU wait that starts while the cap holds hides nothing the cap already holds back.
    const int64_t w2 = BeginHostGpuWaitAtForTesting(4000 * ms);
    EndHostGpuWaitAtForTesting(w2, 5000 * ms);
    CHECK(at(5000) == 1300);
    CHECK(monotonic(1000, 5000));
    NoteGuestPresentAtForTesting(5000 * ms);
    CHECK(at(5000) == 1300);
    CHECK(GuestClockPresentCapStats().held_ns == 900 * ms);  // GPU hold took the other 900 ms
    CHECK(at(5200) == 1500);
    CHECK(monotonic(5000, 6000));
    CHECK(at(6000) == 1600);
    CHECK(TotalHostGpuWaitNs() == 2800 * ms);
    SetGuestClockPresentCap(0, kGuestClockCapMaxHoldNs, 6000 * ms);
    SetHostGpuWaitCompensation(kHostGpuWaitThresholdNs, kHostGpuWaitMaxFreezeNs);
    ResetHostStallForTesting();
}

// Live: a guest Sleep(100) follows the held clock, a short Sleep stays in host time, and
// QueryPerformanceCounter stays monotonic across holds and presents.
void test_sleep_follows_cap() {
    ResetHostStallForTesting();
    SetGuestClockPresentCap(1 * ms);
    int64_t q0 = 0;
    QueryPerformanceCounter(&q0);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));  // the budget is used: clock held
    std::atomic<bool> slept{false};
    std::thread sleeper([&] {
        pg6_win32_sleep(100);
        slept.store(true);
    });
    const auto t0 = std::chrono::steady_clock::now();
    pg6_win32_sleep(10);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(300));
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    CHECK(!slept.load());
    int64_t q1 = 0;
    QueryPerformanceCounter(&q1);
    CHECK(q1 >= q0);
    NoteGuestPresent();
    int64_t q2 = 0;
    QueryPerformanceCounter(&q2);
    CHECK(q2 >= q1);
    const auto released = std::chrono::steady_clock::now();
    SetGuestClockPresentCap(0);
    sleeper.join();
    CHECK(slept.load());
    CHECK(std::chrono::steady_clock::now() - released >= std::chrono::milliseconds(80));
    CHECK(GuestClockPresentCapStats().holds >= 1);
    ResetHostStallForTesting();
}

void dummy_lifted_entry(Pg6GuestState* s) {
    s->gpr[playgta6::GuestReg::Rax] = 0;
    s->gpr[playgta6::GuestReg::Rsp] += 8;
}

void dummy_native_helper() {}

size_t mock_capture_host_stack(void** frames, size_t max_frames) {
    // Emit 30 native frames (exceeding the 24-frame native cap) plus 1 lifted frame at the end.
    size_t n = 0;
    void* native_fn = reinterpret_cast<void*>(&dummy_native_helper);
    for (size_t i = 0; i < 30 && n < max_frames; ++i) {
        frames[n++] = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(native_fn));
    }
    if (n < max_frames) {
        frames[n++] = reinterpret_cast<void*>(&dummy_lifted_entry);
    }
    return n;
}

std::vector<uint8_t> make_minimal_pgim(uint64_t base, uint32_t entry_rva) {
    auto put32 = [](std::vector<uint8_t>& out, uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    auto put64 = [](std::vector<uint8_t>& out, uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    std::vector<uint8_t> text(4096, 0x90);
    std::vector<uint8_t> out = {'P', 'G', 'I', 'M'};
    put32(out, 1);         // version
    put32(out, 64);        // header bytes
    put32(out, 64);        // section entry bytes
    put32(out, 0);         // flags
    put32(out, 4096);      // page size
    put64(out, base);      // preferred base
    put32(out, 0x2000);    // size of image
    put32(out, 0x1000);    // size of headers
    put32(out, entry_rva); // entry rva
    put32(out, 1);         // section count
    put32(out, 0);         // reloc count
    put32(out, 0);         // reserved
    put64(out, 4096 + text.size());
    std::string name = ".text";
    name.resize(16, '\0');
    out.insert(out.end(), name.begin(), name.end());
    put32(out, 0x1000);    // rva
    put32(out, 0x1000);    // vsize
    put32(out, playgta6::os::pgim::kProtRead | playgta6::os::pgim::kProtExecute);
    put32(out, 0);         // flags
    put64(out, 4096);      // file offset
    put64(out, text.size());
    put64(out, playgta6::os::pgim::fnv1a_64(text.data(), text.size()));
    put32(out, 0);
    put32(out, 0);
    out.resize(4096, 0);
    out.insert(out.end(), text.begin(), text.end());
    return out;
}

// Fix #1: capture_host_frames preserves native C++ frames (capped at 24) alongside lifted frames.
void test_native_host_frames_preserved_on_fault() {
    using namespace playgta6::guest;
    constexpr uint64_t kTestBase = 0x140000000ULL;
    constexpr uint32_t kTestEntryRva = 0x1000u;
    constexpr uint64_t kTestEntry = kTestBase + kTestEntryRva;
    const std::vector<uint8_t> pgim = make_minimal_pgim(kTestBase, kTestEntryRva);
    playgta6::os::pgim::MemoryImageReader reader(pgim);
    playgta6::os::VirtualMemoryArena arena;
    playgta6::os::win32::set_vmem_arena(&arena);
    static const LiftedFunctionEntry kTable[] = {{kTestEntry, &dummy_lifted_entry}};
    BootModule exe;
    exe.image = &reader;
    exe.name = "fault_test.exe";
    exe.lifted_tables.push_back(std::span<const LiftedFunctionEntry>(kTable));
    BootConfig cfg;
    cfg.modules.push_back(std::move(exe));
    cfg.arena = &arena;
    cfg.run_tls_callbacks = false;
    cfg.call_entry = true;
    cfg.log_progress = false;
    cfg.capture_host_stack = &mock_capture_host_stack;
    cfg.host_function_start = [](uint64_t pc) -> uint64_t {
        const uint64_t lifted = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dummy_lifted_entry));
        return pc == lifted ? lifted : 0;
    };
    const BootResult res = run_boot(cfg);
    CHECK(res.status == BootStatus::Exited);

    const uint64_t native_pc = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dummy_native_helper));
    CHECK(report_host_fault("host_invalid_parameter", 0, native_pc));
    const std::string report = last_report_json();
    CHECK(report.find("\"kind\": \"host_invalid_parameter\"") != std::string::npos);
    CHECK(report.find("\"host_frames\": [") != std::string::npos);
    // Both native frames ("function": "0x0") and the lifted frame ("function": "0x140001000") are preserved.
    size_t native_count = 0;
    size_t pos = 0;
    while ((pos = report.find("\"function\": \"0x0\"", pos)) != std::string::npos) {
        ++native_count;
        pos += 17;
    }
    CHECK(native_count == 24);
    CHECK(report.find("\"function\": \"0x140001000\"") != std::string::npos);
    const std::string summary = last_summary();
    CHECK(summary.find("[native]") != std::string::npos);
#ifdef _WIN32
    CHECK(report.find("\"symbol\": \"") != std::string::npos);
#endif
    reset_boot();
    playgta6::os::win32::set_vmem_arena(nullptr);
}

// Fix #2: host_sleep power_state_json / stats JSON never underflow snprintf buffer sizes.
void test_host_sleep_power_state_json() {
    using namespace playgta6::os::host_sleep;
    const std::string p = power_state_json();
    CHECK(!p.empty() && p.front() == '{' && p.back() == '}');
    CHECK(p.find("\"execution_speed_optout\"") != std::string::npos);
    CHECK(p.find("\"error\"") != std::string::npos);
    const std::string s = guest_sleep_stats_json();
    CHECK(!s.empty() && s.front() == '{' && s.back() == '}');
    CHECK(s.find("\"power\": {") != std::string::npos);
    const std::string tw = guest_timed_wait_stats_json();
    CHECK(!tw.empty() && tw.front() == '{' && tw.back() == '}');
}

// Fix #5: PG6_MI_PURGE defaults to gentle burst purge while honoring explicit off/0/always overrides.
void test_purge_mode_defaults() {
    using namespace playgta6::os;
    CHECK(parse_purge_mode(nullptr) == PurgeMode::kBurst);
    CHECK(parse_purge_mode("") == PurgeMode::kBurst);
    CHECK(parse_purge_mode("1") == PurgeMode::kBurst);
    CHECK(parse_purge_mode("burst") == PurgeMode::kBurst);
    CHECK(parse_purge_mode("off") == PurgeMode::kOff);
    CHECK(parse_purge_mode("0") == PurgeMode::kOff);
    CHECK(parse_purge_mode("always") == PurgeMode::kAlways);
}

}  // namespace

int main() {
    test_hold_and_release();
    test_with_gpu_wait_hold();
    test_sleep_follows_cap();
    test_host_sleep_power_state_json();
    test_purge_mode_defaults();
    test_native_host_frames_preserved_on_fault();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_guest_clock_cap failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All test_guest_clock_cap tests passed.\n");
    return 0;
}

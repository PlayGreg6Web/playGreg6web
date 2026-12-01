#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <emmintrin.h>

#include "guest/hw_watch.h"
#include "test_scratch.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace {
int g_failures = 0;
#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL [test_hw_watch.cpp:%d]: %s\n", __LINE__, #expr); \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

using namespace playgta6::guest;

bool host_read(uint64_t va, void* dst, size_t len) {
#if defined(_WIN32)
    SIZE_T got = 0;
    return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(va), dst, len, &got) != 0 && got == len;
#else
    std::memcpy(dst, reinterpret_cast<const void*>(va), len);
    return true;
#endif
}

void test_parse() {
    HwWatchSpec s;
    std::string err;
    CHECK(parse_hw_watch_spec("0x1000", &s, &err) && s.chain.size() == 1 && s.chain[0] == 0x1000 && s.len == 8 &&
          s.name.empty());
    CHECK(parse_hw_watch_spec("pos=0x1499FECE8,0x910,0x50:4", &s, &err) && s.name == "pos" && s.chain.size() == 3 &&
          s.chain[0] == 0x1499FECE8ull && s.chain[1] == 0x910 && s.chain[2] == 0x50 && s.len == 4);
    CHECK(parse_hw_watch_spec("a=10,0:1", &s, &err) && s.chain.size() == 2 && s.chain[1] == 0 && s.len == 1);
    CHECK(!parse_hw_watch_spec("", &s, &err));
    CHECK(!parse_hw_watch_spec("0", &s, &err));
    CHECK(!parse_hw_watch_spec("0x1000:16", &s, &err));
    CHECK(!parse_hw_watch_spec("0x1000:3", &s, &err));
    CHECK(!parse_hw_watch_spec("0x1000,", &s, &err));
    CHECK(!parse_hw_watch_spec("=0x1000", &s, &err));
    CHECK(!parse_hw_watch_spec("0x10zz", &s, &err));
    CHECK(!parse_hw_watch_spec("1,2,3,4,5,6,7,8,9", &s, &err));
}

void test_resolve() {
    alignas(16) static uint8_t object[0x100] = {};
    static uint64_t global = 0;
    HwWatchSpec s;
    s.chain = {reinterpret_cast<uint64_t>(&global), 0x50};
    s.len = 8;
    CHECK(resolve_hw_watch(s, host_read) == 0);  // null pointer: nothing to watch
    global = reinterpret_cast<uint64_t>(object);
    CHECK(resolve_hw_watch(s, host_read) == global + 0x50);
    s.chain[1] = 0x5c;  // rounded down to the 8-byte slot
    CHECK(resolve_hw_watch(s, host_read) == global + 0x58);
    s.len = 4;
    CHECK(resolve_hw_watch(s, host_read) == global + 0x5c);
    s.chain = {0x1234};
    s.len = 1;
    CHECK(resolve_hw_watch(s, host_read) == 0x1234);
    s.chain = {reinterpret_cast<uint64_t>(&global), 0};
    CHECK(resolve_hw_watch(s, [](uint64_t, void*, size_t) { return false; }) == 0);
}

void test_dr7() {
    CHECK(hw_watch_dr7(0, 0, 8) == ((1ull << 0) | (0x9ull << 16)));   // L0, RW0 = 01, LEN0 = 10
    CHECK(hw_watch_dr7(0, 1, 4) == ((1ull << 2) | (0xDull << 20)));   // L1, LEN1 = 11
    CHECK(hw_watch_dr7(0, 2, 1) == ((1ull << 4) | (0x1ull << 24)));   // L2, LEN2 = 00
    CHECK(hw_watch_dr7(0, 3, 2) == ((1ull << 6) | (0x5ull << 28)));   // L3, LEN3 = 01
    CHECK(hw_watch_dr7(hw_watch_dr7(0, 0, 8), 0, 1) == ((1ull << 0) | (0x1ull << 16)));
    CHECK(hw_watch_dr7(7, 4, 8) == 7);
}

void test_bounds_and_inactive_fast_path() {
    // Global watch starts inactive: single relaxed atomic load fast-path.
    CHECK(!hw_watch_active());
    CHECK(!hw_watch_may_overlap(0x1000, 8));
    CHECK(!hw_watch_may_overlap(0, 0));

    // Direct cross-platform tests for HwWatchBounds (inactive, active bounding-box reject, moves, overflow).
    HwWatchBounds bounds;
    CHECK(!bounds.is_active());
    CHECK(!bounds.may_overlap(0x1000, 8));

    // Active with no resolved slots (all zero): still fast-rejects.
    bounds.set_active(true);
    CHECK(bounds.is_active());
    CHECK(!bounds.may_overlap(0x1000, 8));

    // Single slot [0x2000, 0x2008).
    const uint64_t a1[1] = {0x2000};
    const uint8_t l1[1] = {8};
    bounds.update(a1, l1, 1);
    CHECK(!bounds.may_overlap(0x1ff0, 16));  // ends exactly at 0x2000
    CHECK(bounds.may_overlap(0x1ff8, 9));    // ends at 0x2001 (overlaps)
    CHECK(bounds.may_overlap(0x2000, 1));
    CHECK(bounds.may_overlap(0x2007, 1));
    CHECK(!bounds.may_overlap(0x2008, 8));   // starts at exclusive upper bound
    CHECK(!bounds.may_overlap(0x2000, 0));   // zero-length range

    // Multiple slots [0x1000, 0x1004) and [0x4000, 0x4008) -> bounding box [0x1000, 0x4008).
    const uint64_t a2[3] = {0x4000, 0, 0x1000};
    const uint8_t l2[3] = {8, 8, 4};
    bounds.update(a2, l2, 3);
    CHECK(!bounds.may_overlap(0x0ff0, 16));
    CHECK(bounds.may_overlap(0x1000, 4));
    CHECK(bounds.may_overlap(0x2500, 8));    // inside bounding box (conservative)
    CHECK(bounds.may_overlap(0x4000, 8));
    CHECK(!bounds.may_overlap(0x4008, 8));

    // Move upward and downward without losing containment; overflow near UINT64_MAX.
    const uint64_t a3[1] = {0x9000};
    bounds.update(a3, l1, 1);
    CHECK(!bounds.may_overlap(0x1000, 8));
    CHECK(bounds.may_overlap(0x9000, 8));
    CHECK(!bounds.may_overlap(0x9008, 8));

    const uint64_t a4[1] = {UINT64_MAX - 4};
    const uint8_t l4[1] = {8};
    bounds.update(a4, l4, 1);
    CHECK(bounds.may_overlap(UINT64_MAX - 4, 4));
    CHECK(!bounds.may_overlap(0x1000, 8));

    // Concurrent monotone update check: a slot that stays fixed at 0x5000 while another moves
    // between 0x1000 and 0x9000 must never suffer a false negative on 0x5000.
    const uint64_t init_pair[2] = {0x5000, 0x1000};
    const uint8_t pair_lens[2] = {8, 8};
    bounds.update(init_pair, pair_lens, 2);
    std::atomic<bool> done{false};
    std::atomic<int> false_negatives{0};
    std::thread reader([&] {
        while (!done.load(std::memory_order_relaxed)) {
            if (!bounds.may_overlap(0x5000, 8)) {
                false_negatives.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    for (int i = 0; i < 10000; ++i) {
        const uint64_t pair[2] = {0x5000, (i & 1) ? uint64_t{0x9000} : uint64_t{0x1000}};
        bounds.update(pair, pair_lens, 2);
    }
    done.store(true, std::memory_order_relaxed);
    reader.join();
    CHECK(false_negatives.load() == 0);

    // Reset returns to inactive fast-path.
    bounds.reset();
    CHECK(!bounds.is_active());
    CHECK(!bounds.may_overlap(0x5000, 8));
}

#if defined(_WIN32)
// What the watch has armed on each thread (from HwWatchTestHooks::on_armed), so a test waits for
// "this thread is watching that address" instead of sleeping and hoping a loaded runner kept up.
struct ArmTracker {
    std::mutex m;
    std::map<uint32_t, std::array<uint64_t, kHwWatchSlots>> last;  // tid -> slot addresses armed last

    void reset() {
        std::lock_guard<std::mutex> lock(m);
        last.clear();
    }
    std::function<void(uint32_t, const uint64_t*)> hook() {
        return [this](uint32_t tid, const uint64_t* addr) {
            std::lock_guard<std::mutex> lock(m);
            std::copy(addr, addr + kHwWatchSlots, last[tid].begin());
        };
    }
    // True once `tid` holds `slot0` (and `slot1` when non-zero) in DR0 (DR1); false after the timeout.
    bool wait_armed(uint32_t tid, uint64_t slot0, uint64_t slot1 = 0, int timeout_ms = 10000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            {
                std::lock_guard<std::mutex> lock(m);
                auto it = last.find(tid);
                if (it != last.end() && it->second[0] == slot0 && (slot1 == 0 || it->second[1] == slot1)) {
                    return true;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
};
ArmTracker g_armed;

// A thread that is already running its own code before the watch starts and waits for release()
// before it runs `fn`. The watch arms a thread by setting its debug registers from outside; on a
// thread that is still starting up (before its entry point ran) they do not stick even though the
// arm job reports success, so the test threads are started first, armed while they wait, and
// let go only once the watch reports them armed.
class ParkedThread {
public:
    explicit ParkedThread(std::function<void()> fn)
        : thread_([this, fn = std::move(fn)] {
              state_ = 1;
              while (state_.load() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
              fn();
          }) {
        while (state_.load() < 1) std::this_thread::yield();
    }
    void release() { state_ = 2; }
    void join() { thread_.join(); }

private:
    std::atomic<int> state_{0};  // 1 = running, 2 = released
    std::thread thread_;
};

uint64_t addr_of(volatile uint8_t* p) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

// A 16-byte SSE store over two watched 8-byte slots is ONE trap with both slot bits; two 8-byte
// stores are two traps. This is what tells a single wide guest store from a split one.
void test_traps() {
    alignas(16) static volatile uint8_t buf[64] = {};
    const std::string path = pg6_test::scratch_path("test_hw_watch.jsonl");
    HwWatchSpec lo, hi;
    std::string err;
    char spec[64];
    std::snprintf(spec, sizeof(spec), "lo=%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(buf + 16)));
    CHECK(parse_hw_watch_spec(spec, &lo, &err));
    std::snprintf(spec, sizeof(spec), "hi=%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(buf + 24)));
    CHECK(parse_hw_watch_spec(spec, &hi, &err));
    g_armed.reset();
    HwWatchTestHooks hooks;
    hooks.on_armed = g_armed.hook();
    ParkedThread writer([] {
        CHECK(g_armed.wait_armed(GetCurrentThreadId(), addr_of(buf + 16), addr_of(buf + 24)));
        const __m128i v = _mm_set_epi32(8, 7, 6, 5);
        _mm_store_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(buf + 16)), v);  // one store, two slots
        *reinterpret_cast<volatile uint64_t*>(buf + 16) = 9;  // two stores, one slot each
        *reinterpret_cast<volatile uint64_t*>(buf + 24) = 10;
        *reinterpret_cast<volatile uint64_t*>(buf + 32) = 11;  // not watched
    });
    CHECK(start_hw_watch({lo, hi}, path, host_read, [] { return uint64_t{0}; }, 200000, hooks));
    CHECK(hw_watch_active());
    writer.release();
    writer.join();
    CHECK(hw_watch_may_overlap(addr_of(buf + 16), 8));
    CHECK(hw_watch_may_overlap(addr_of(buf + 24), 8));
    CHECK(!hw_watch_may_overlap(addr_of(buf), 16));
    CHECK(!hw_watch_may_overlap(addr_of(buf + 32), 16));
    stop_hw_watch();
    CHECK(!hw_watch_active());
    CHECK(!hw_watch_may_overlap(addr_of(buf + 16), 8));
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string log = ss.str();
    CHECK(log.find("\"src\":\"arm\"") != std::string::npos);
    CHECK(log.find("\"slots\":\"lo,hi\"") != std::string::npos);  // the 16-byte store
    CHECK(log.find("\"slots\":\"lo\"") != std::string::npos);
    CHECK(log.find("\"slots\":\"hi\"") != std::string::npos);
    CHECK(log.find("\"line16\":\"05000000060000000700000008000000\"") != std::string::npos);
    CHECK(log.find("\"src\":\"summary\"") != std::string::npos);
    if (g_failures != 0) {
        std::fprintf(stderr, "%s\n", log.c_str());
    }
    std::remove(path.c_str());
}

// A chained slot follows its pointer: garbage (non-canonical) first, then a real object, then a
// second object; stores into the current object trap, stores into the old one do not.
void test_chain_moves() {
    alignas(16) static volatile uint8_t obj_a[64] = {};
    alignas(16) static volatile uint8_t obj_b[64] = {};
    static volatile uint64_t global = 0xffffffff00020000ull;
    const std::string path = pg6_test::scratch_path("test_hw_watch_chain.jsonl");
    HwWatchSpec w;
    std::string err;
    char spec[64];
    std::snprintf(spec, sizeof(spec), "pos=%llx,10", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(&global)));
    CHECK(parse_hw_watch_spec(spec, &w, &err));
    g_armed.reset();
    HwWatchTestHooks hooks;
    hooks.on_armed = g_armed.hook();
    ParkedThread worker([] {
        for (int i = 0; i < 3; ++i) {
            global = reinterpret_cast<uint64_t>(i == 0 ? obj_a : obj_b);
            // The store only traps once the watch has re-armed this thread onto the new object.
            CHECK(g_armed.wait_armed(GetCurrentThreadId(), addr_of((i == 0 ? obj_a : obj_b) + 16)));
            *reinterpret_cast<volatile uint64_t*>((i == 0 ? obj_a : obj_b) + 16) = 0x100 + i;
            *reinterpret_cast<volatile uint64_t*>((i == 0 ? obj_b : obj_a) + 16) = 0x200 + i;  // not current
        }
    });
    CHECK(start_hw_watch({w}, path, host_read, [] { return uint64_t{0}; }, 200000, hooks));
    worker.release();
    worker.join();
    stop_hw_watch();
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string log = ss.str();
    char want[64];
    std::snprintf(want, sizeof(want), "\"pos\":\"0x%llx\"", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(obj_b + 16)));
    CHECK(log.find(want) != std::string::npos);
    CHECK(log.find("\"line16\":\"0001000000000000") != std::string::npos);  // obj_a while current
    CHECK(log.find("\"line16\":\"0201000000000000") != std::string::npos);  // obj_b while current
    CHECK(log.find("\"line16\":\"0102000000000000") == std::string::npos);  // obj_a after the move
    if (g_failures != 0) {
        std::fprintf(stderr, "%s\n", log.c_str());
    }
    std::remove(path.c_str());
}

// Three levels as for a camera frame: global -> manager, manager+0x910 -> frame (garbage first),
// frame+0x50 watched.
void test_chain_three_levels() {
    alignas(16) static volatile uint8_t manager[0x1000] = {};
    alignas(16) static volatile uint8_t frame[0x100] = {};
    static volatile uint64_t global = 0;
    *reinterpret_cast<volatile uint64_t*>(manager + 0x910) = 0x41821baac49ffab0ull;
    const std::string path = pg6_test::scratch_path("test_hw_watch_three.jsonl");
    HwWatchSpec w;
    std::string err;
    char spec[80];
    std::snprintf(spec, sizeof(spec), "xy=%llx,910,50", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(&global)));
    CHECK(parse_hw_watch_spec(spec, &w, &err));
    g_armed.reset();
    HwWatchTestHooks hooks;
    hooks.on_armed = g_armed.hook();
    ParkedThread worker([] {
        global = reinterpret_cast<uint64_t>(manager);
        // manager + 0x910 still holds garbage: the slot sits on garbage + 0x50 until the frame is linked.
        CHECK(g_armed.wait_armed(GetCurrentThreadId(), (0x41821baac49ffab0ull + 0x50) & ~uint64_t{7}));
        *reinterpret_cast<volatile uint64_t*>(manager + 0x910) = reinterpret_cast<uint64_t>(frame);
        CHECK(g_armed.wait_armed(GetCurrentThreadId(), addr_of(frame + 0x50)));
        *reinterpret_cast<volatile uint64_t*>(frame + 0x50) = 0x77;
    });
    CHECK(start_hw_watch({w}, path, host_read, [] { return uint64_t{0}; }, 200000, hooks));
    worker.release();
    worker.join();
    stop_hw_watch();
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string log = ss.str();
    CHECK(log.find("\"line16\":\"7700000000000000") != std::string::npos);
    if (g_failures != 0) {
        std::fprintf(stderr, "%s\n", log.c_str());
    }
    std::remove(path.c_str());
}

// A thread whose arm job is slow to land (here: the helper stalls before suspending it) is logged
// `arm_slow`, does not hold up the other threads, gets no second job while the first is in flight,
// and is watched once the job lands (`arm_late`). It is never left suspended.
void test_slow_arm() {
    alignas(16) static volatile uint8_t buf[64] = {};
    static std::atomic<uint32_t> slow_tid{0};
    static std::atomic<int> slow_jobs{0};
    static std::atomic<int> phase{0};
    const std::string path = pg6_test::scratch_path("test_hw_watch_slow.jsonl");
    HwWatchSpec w;
    std::string err;
    char spec[64];
    std::snprintf(spec, sizeof(spec), "s=%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(buf + 8)));
    CHECK(parse_hw_watch_spec(spec, &w, &err));
    std::thread slow([] {
        slow_tid = GetCurrentThreadId();
        while (phase.load() < 1) std::this_thread::yield();
        *reinterpret_cast<volatile uint64_t*>(buf + 8) = 0x51;  // armed late: traps
        phase = 2;
    });
    while (slow_tid.load() == 0) std::this_thread::yield();
    HwWatchTestHooks hooks;
    hooks.arm_wait_ms = 20;
    hooks.before_suspend = [](uint32_t tid) {
        if (tid == slow_tid.load()) {
            ++slow_jobs;
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
    };
    g_armed.reset();
    hooks.on_armed = g_armed.hook();
    ParkedThread fast([] {
        CHECK(g_armed.wait_armed(GetCurrentThreadId(), addr_of(buf + 8)));
        *reinterpret_cast<volatile uint64_t*>(buf + 8) = 0x52;
    });
    CHECK(start_hw_watch({w}, path, host_read, [] { return uint64_t{0}; }, 200000, hooks));
    // The slow job is in flight once the helper reached it; the fast thread must still get armed.
    for (int i = 0; i < 10000 && slow_jobs.load() == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(slow_jobs.load() == 1);
    fast.release();
    fast.join();
    CHECK(g_armed.wait_armed(slow_tid.load(), addr_of(buf + 8)));  // the slow job landed
    phase = 1;
    while (phase.load() < 2) std::this_thread::yield();  // would hang if left suspended
    slow.join();
    stop_hw_watch();
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string log = ss.str();
    CHECK(log.find("\"src\":\"arm_slow\"") != std::string::npos);
    CHECK(log.find("\"src\":\"arm_late\"") != std::string::npos);
    CHECK(log.find("\"line16\":\"00000000000000005200000000000000\"") != std::string::npos);  // fast thread
    CHECK(log.find("\"line16\":\"00000000000000005100000000000000\"") != std::string::npos);  // slow, late
    CHECK(slow_jobs.load() == 1);  // one job only, never a second one while it was in flight (gone by the disarm)
    if (g_failures != 0) {
        std::fprintf(stderr, "%s\n", log.c_str());
    }
    std::remove(path.c_str());
}

// Debug registers of `tid` as the CPU would run it: suspend, read, resume.
bool read_debug_registers(std::thread& t, uint64_t* dr0, uint64_t* dr7) {
    HANDLE h = t.native_handle();
    if (SuspendThread(h) == static_cast<DWORD>(-1)) {
        return false;
    }
    alignas(16) CONTEXT c{};
    c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    const bool ok = GetThreadContext(h, &c) != 0;
    ResumeThread(h);
    *dr0 = c.Dr0;
    *dr7 = c.Dr7;
    return ok;
}

// Threads created while the watch scans are still starting up when it reaches them, and the debug
// registers set on such a thread can be lost before it runs its entry point. A thread must only be
// reported armed (on_armed) once its registers really hold the watch, and must then trap its store.
void test_threads_started_during_arming() {
    alignas(16) static volatile uint8_t buf[64] = {};
    const std::string path = pg6_test::scratch_path("test_hw_watch_start.jsonl");
    HwWatchSpec w;
    std::string err;
    char spec[64];
    std::snprintf(spec, sizeof(spec), "c=%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(buf + 8)));
    CHECK(parse_hw_watch_spec(spec, &w, &err));
    g_armed.reset();
    HwWatchTestHooks hooks;
    hooks.on_armed = g_armed.hook();
    CHECK(start_hw_watch({w}, path, host_read, [] { return uint64_t{0}; }, 200000, hooks));
    constexpr int kRounds = 40;
    constexpr int kThreads = 6;
    int total = 0;
    for (int round = 0; round < kRounds; ++round) {
        g_armed.reset();
        std::atomic<bool> go{false};
        std::array<std::atomic<uint32_t>, kThreads> tids{};
        std::vector<std::thread> threads;
        for (int i = 0; i < kThreads; ++i) {
            threads.emplace_back([&go, &tids, i] {
                tids[i] = GetCurrentThreadId();
                while (!go.load()) std::this_thread::yield();
                *reinterpret_cast<volatile uint64_t*>(buf + 8) = 0x60;
            });
            if (round % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(300));  // spread over the scan
        }
        for (int i = 0; i < kThreads; ++i) {
            while (tids[i].load() == 0) std::this_thread::yield();
            CHECK(g_armed.wait_armed(tids[i].load(), addr_of(buf + 8)));
            uint64_t dr0 = 0, dr7 = 0;
            CHECK(read_debug_registers(threads[i], &dr0, &dr7));
            CHECK(dr0 == addr_of(buf + 8) && (dr7 & 1) != 0);
            ++total;
        }
        go = true;
        for (auto& t : threads) t.join();
    }
    stop_hw_watch();
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string log = ss.str();
    int stores = 0;
    for (size_t at = log.find("\"src\":\"store\""); at != std::string::npos; at = log.find("\"src\":\"store\"", at + 1)) {
        ++stores;
    }
    CHECK(stores == total);  // every thread's store trapped
    if (g_failures != 0) {
        std::fprintf(stderr, "stores %d of %d\n", stores, total);
    }
    std::remove(path.c_str());
}
#endif

}  // namespace

int main() {
    test_parse();
    test_resolve();
    test_dr7();
    test_bounds_and_inactive_fast_path();
#if defined(_WIN32)
    test_traps();
    test_chain_moves();
    test_chain_three_levels();
    test_slow_arm();
    test_threads_started_during_arming();
#endif
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_hw_watch: ok\n");
    return 0;
}

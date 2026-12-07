// Wave 5 / R19 Part 3.1 (#2419): blocking waits and I/O in HttpfsFairMutex, HttpfsMailboxClient,
// DStorageQueue, and DStorage Scheduler must enter reader_epochs::OfflineScope so blocked threads
// never pin reader_epochs::horizon().

#include "abi/playgta6_abi.h"
#include "guest/com_bridge.h"
#include "guest/guest_callbacks.h"
#include "guest/guest_runtime.h"
#include "os/httpfs_mailbox.h"
#include "os/reader_epochs.h"
#include "os/vmem.h"
#include "os/win32_loader.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <thread>
#include <vector>

namespace re = playgta6::os::reader_epochs;
namespace com = playgta6::guest::com;
namespace ga = playgta6::os::scarlett::guest_api;
using namespace playgta6;
using namespace playgta6::guest;
using namespace playgta6::os;

namespace {

std::atomic<int> g_failures{0};
void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_offline_scope_io.cpp:%d]: %s\n", line, expr);
        g_failures.fetch_add(1, std::memory_order_relaxed);
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool open = false, entered = false;
    void mark_entered_and_wait() {
        std::unique_lock<std::mutex> lk(mu);
        entered = true; cv.notify_all(); cv.wait(lk, [&] { return open; });
    }
    bool wait_entered(int ms = 5000) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return entered; });
    }
    void release() { std::lock_guard<std::mutex> lk(mu); open = true; cv.notify_all(); }
    void reset() { std::lock_guard<std::mutex> lk(mu); open = entered = false; }
};

// A fresh advance() is immediately safe iff every other thread is offline (horizon == UINT64_MAX).
bool wait_all_others_offline(int timeout_ms = 5000) {
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < dl) {
        if (re::safe(re::horizon(), re::advance())) return true;
        std::this_thread::yield();
    }
    return false;
}

void test_httpfs_fair_mutex_lock_slow_offline() {
    HttpfsFairMutex mtx;
    mtx.lock();
    Gate go_lock, hold_after;
    std::atomic<bool> acquired{false};
    std::thread waiter([&] {
        const re::GuestCodeScope online;
        go_lock.mark_entered_and_wait();
        mtx.lock();
        acquired.store(true, std::memory_order_release);
        hold_after.mark_entered_and_wait();
        mtx.unlock();
    });
    CHECK(go_lock.wait_entered());
    CHECK(!re::safe(re::horizon(), re::advance()));
    go_lock.release();
    CHECK(wait_all_others_offline());
    CHECK(!acquired.load(std::memory_order_acquire));
    mtx.unlock();
    CHECK(hold_after.wait_entered());
    CHECK(!re::safe(re::horizon(), re::advance()));  // back online once lock_slow() returns
    hold_after.release();
    waiter.join();
    CHECK(re::safe(re::horizon(), re::advance()));
}

void test_httpfs_mailbox_and_direct_io_offline() {
    // 1. Mailbox futex_wait_value in execute_roundtrip_locked().
    auto mailbox = std::make_unique<HttpfsMailbox>();
    HttpfsMailboxClient::init_mailbox(*mailbox);
    HttpfsMailboxClient mb_client(mailbox.get());
    std::atomic<bool> mb_done{false};
    std::thread mb_thread([&] {
        const re::GuestCodeScope online;
        CHECK(mb_client.open("synthetic.rpf") == 7);
        mb_done.store(true, std::memory_order_release);
    });
    CHECK(HttpfsMailboxClient::wait_for_request(*mailbox));
    CHECK(wait_all_others_offline());
    CHECK(!mb_done.load(std::memory_order_acquire));
    HttpfsMailboxClient::complete_response(*mailbox, 7);
    mb_thread.join();

    // 2. Concurrent direct backend (open/stat/read/readv) + retry sleep.
    Gate io_gate, sleep_gate;
    std::atomic<bool> fail_once{false};
    HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.open = [&](std::string_view) -> int32_t { io_gate.mark_entered_and_wait(); return 1; };
    backend.stat = [&](std::string_view) -> int64_t { io_gate.mark_entered_and_wait(); return 4096; };
    backend.close = [](int32_t) -> bool { return true; };
    backend.read = [&](int32_t, uint64_t, void* dst, size_t len) -> int64_t {
        if (fail_once.exchange(false, std::memory_order_acq_rel)) return -5;
        io_gate.mark_entered_and_wait();
        std::memset(dst, 0x5A, len);
        return static_cast<int64_t>(len);
    };
    backend.readv = [&](HttpfsReadvItem* items, size_t n) -> bool {
        io_gate.mark_entered_and_wait();
        for (size_t i = 0; i < n; ++i) {
            std::memset(items[i].dst, 0xA5, items[i].len);
            items[i].result = static_cast<int64_t>(items[i].len);
        }
        return true;
    };
    HttpfsMailboxClient direct(backend);
    direct.configure_block_cache(HttpfsBlockCacheConfig{false});
    direct.set_retry_policy({1, 5, [&](uint32_t) { sleep_gate.mark_entered_and_wait(); }});

    auto check_gated = [&](Gate& g, auto op) {
        g.reset();
        std::atomic<bool> done{false};
        std::thread t([&] { const re::GuestCodeScope online; op(); done.store(true, std::memory_order_release); });
        CHECK(g.wait_entered());
        CHECK(re::safe(re::horizon(), re::advance()));
        CHECK(!done.load(std::memory_order_acquire));
        g.release();
        t.join();
    };
    uint8_t b0[32]{}, b1[32]{};
    check_gated(io_gate, [&] { CHECK(direct.open("a.bin") == 1); });
    check_gated(io_gate, [&] { CHECK(direct.stat("a.bin") == 4096); });
    check_gated(io_gate, [&] { CHECK(direct.read(1, 0, b0, sizeof(b0)) == 32); });
    check_gated(io_gate, [&] {
        HttpfsReadvItem items[2] = {{1, 0, b0, sizeof(b0), -1}, {1, 32, b1, sizeof(b1), -1}};
        direct.readv(items, 2);
        CHECK(items[0].result == 32 && items[1].result == 32);
    });
    fail_once.store(true, std::memory_order_release);
    io_gate.release();
    check_gated(sleep_gate, [&] { CHECK(direct.read(1, 0, b0, sizeof(b0)) == 32); });
}

constexpr uint64_t kVCall = 0x1'0000'1000ull;
struct VCallSpec { uint64_t target = 0; uint32_t slot = 0; std::vector<uint64_t> args; };
thread_local VCallSpec t_spec;
VirtualMemoryArena* g_arena = nullptr;
uint64_t load64(uint64_t va) { uint64_t v = 0; CHECK(g_arena->read(va, &v, 8)); return v; }
void store64(uint64_t va, uint64_t v) { CHECK(g_arena->write(va, &v, 8)); }

void sub_vcall(GuestState* s) {
    static constexpr uint32_t kRegs[4] = {GuestReg::Rcx, GuestReg::Rdx, GuestReg::R8, GuestReg::R9};
    constexpr uint64_t kFrame = 0x28;
    s->gpr[GuestReg::Rsp] -= kFrame;
    for (size_t i = 0; i < t_spec.args.size() && i < 4; ++i) s->gpr[kRegs[i]] = t_spec.args[i];
    const uint64_t target =
        t_spec.target != 0 ? t_spec.target : load64(load64(s->gpr[GuestReg::Rcx]) + 8ull * t_spec.slot);
    s->gpr[GuestReg::Rsp] -= 8;
    store64(s->gpr[GuestReg::Rsp], kVCall + 0x40);
    __playgta6_indirect_call(s, target);
    s->gpr[GuestReg::Rsp] += kFrame + 8;
}
const LiftedFunctionEntry kFunctions[] = {{kVCall, sub_vcall}};

void test_dstorage_enqueue_close_and_parallel_offline() {
    VirtualMemoryArena arena;
    GuestThread main_gt{}, worker_gt{};
    reset_guest_runtime(); com::reset_com_bridge(); guest::callbacks::reset_callbacks();
    com::set_guest_memory(&arena); g_arena = &arena;
    CHECK(register_lifted_functions(kFunctions));
    CHECK(create_guest_thread(arena, 256 * 1024, main_gt));
    CHECK(create_guest_thread(arena, 256 * 1024, worker_gt));
    scarlett::reset_dstorage_for_testing();
    ga::register_xbox_scarlett_guest_exports();

    auto dcall = [&](GuestThread& gt, uint64_t target, std::initializer_list<uint64_t> args) {
        t_spec = VCallSpec{target, 0, args}; return call_guest(arena, gt.state, kVCall);
    };
    auto vcall = [&](GuestThread& gt, uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = VCallSpec{0, slot, {obj}}; t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return call_guest(arena, gt.state, kVCall);
    };
    auto put_guid = [&](const com::Guid& g) {
        const uint64_t va = com::guest_alloc(16); CHECK(com::write_guest(va, g)); return va;
    };

    Gate read_gate;
    scarlett::set_dstorage_host_callbacks(
        [](std::string_view) -> int64_t { return 4096; },
        [&](std::string_view, uint64_t, void* dst, size_t len) -> int64_t {
            read_gate.mark_entered_and_wait(); std::memset(dst, 0x33, len); return static_cast<int64_t>(len);
        });

    const uint64_t get_fn = guest_callable_for_proc(pg6_loader_resolve_import("XCRDAPI.dll", "DStorageGetFactory"));
    const uint64_t out_va = com::guest_alloc(8);
    CHECK(static_cast<int32_t>(dcall(main_gt, get_fn, {put_guid(ga::kIidDStorageFactory), out_va})) == 0);
    const uint64_t factory = load64(out_va);
    const char16_t path[] = u"test.bin";
    const uint64_t path_va = com::guest_alloc(sizeof(path));
    CHECK(com::write_guest(path_va, path, sizeof(path)));
    CHECK(static_cast<int32_t>(vcall(main_gt, factory, 4, {path_va, put_guid(ga::kIidDStorageFile), out_va})) == 0);
    const uint64_t file = load64(out_va);
    ga::DStorageQueueDesc desc{}; desc.capacity = 1; desc.device = 1;
    const uint64_t desc_va = com::guest_alloc(sizeof(desc)); CHECK(com::write_guest(desc_va, desc));
    CHECK(static_cast<int32_t>(vcall(main_gt, factory, 10, {desc_va, put_guid(ga::kIidDStorageQueue), out_va})) == 0);
    const uint64_t queue = load64(out_va);
    ga::DStorageRequest req{}; req.destination = com::guest_alloc(64); req.destination_size = 64;
    req.source = file; req.source_size = 64;
    const uint64_t req_va = com::guest_alloc(sizeof(req)); CHECK(com::write_guest(req_va, req));

    // Part A: DStorageQueue::enqueue() blocking on full queue (capacity = 1) goes offline.
    vcall(main_gt, queue, 3, {req_va}); vcall(main_gt, queue, 6); CHECK(read_gate.wait_entered());
    auto run_guest_blocking_wait = [&](auto fn) {
        Gate start; std::atomic<bool> done{false};
        std::thread t([&] {
            const re::GuestCodeScope online; start.mark_entered_and_wait(); fn();
            done.store(true, std::memory_order_release);
        });
        CHECK(start.wait_entered()); CHECK(!re::safe(re::horizon(), re::advance()));
        start.release(); CHECK(wait_all_others_offline()); CHECK(!done.load(std::memory_order_acquire));
        read_gate.release(); t.join();
    };
    run_guest_blocking_wait([&] { vcall(worker_gt, queue, 3, {req_va}); });

    // Part B: DStorageQueue::Close() blocking on in-flight work goes offline.
    read_gate.reset(); vcall(main_gt, queue, 6); CHECK(read_gate.wait_entered());
    run_guest_blocking_wait([&] { vcall(worker_gt, queue, 8); });

    // Part C: Scheduler::run_parallel_impl() waiting on helper in done_cv_.wait goes offline.
    ga::set_dstorage_worker_threads(2);
    static Gate* s_par_gate = nullptr;
    static std::atomic<bool> s_helper_claimed{false};
    static std::thread::id s_caller_tid{};
    Gate par_gate; s_par_gate = &par_gate; s_helper_claimed.store(false, std::memory_order_relaxed);
    std::atomic<bool> par_done{false};
    std::thread par_thread([&] {
        s_caller_tid = std::this_thread::get_id();
        const re::GuestCodeScope online;
        ga::dstorage_parallel_for_tests(2, [](size_t) {
            if (std::this_thread::get_id() == s_caller_tid) {
                const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (!s_helper_claimed.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < dl)
                    std::this_thread::yield();
            } else {
                s_helper_claimed.store(true, std::memory_order_release);
                s_par_gate->mark_entered_and_wait();
            }
        });
        par_done.store(true, std::memory_order_release);
    });
    CHECK(par_gate.wait_entered()); CHECK(wait_all_others_offline()); CHECK(!par_done.load(std::memory_order_acquire));
    par_gate.release(); par_thread.join();

    ga::reset_xbox_scarlett_guest(); com::reset_com_bridge(); guest::callbacks::reset_callbacks();
    destroy_guest_thread(arena, worker_gt); destroy_guest_thread(arena, main_gt);
    com::set_guest_memory(nullptr); reset_guest_runtime(); scarlett::reset_dstorage_for_testing(); g_arena = nullptr;
}

}  // namespace

int main() {
    std::printf("test_offline_scope_io\n");
    test_httpfs_fair_mutex_lock_slow_offline();
    test_httpfs_mailbox_and_direct_io_offline();
    test_dstorage_enqueue_close_and_parallel_offline();
    if (g_failures.load() != 0) {
        std::fprintf(stderr, "test_offline_scope_io: %d failure(s)\n", g_failures.load());
        return 1;
    }
    std::printf("test_offline_scope_io: all tests passed\n");
    return 0;
}

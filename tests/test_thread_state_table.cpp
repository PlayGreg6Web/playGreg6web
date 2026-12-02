// Thread state table for the page's stall poller (os/thread_state_table.h, #2419): the byte layout the
// poller reads, nested wait scopes, Win32 waits and Sleep feeding it, sliced futex waits keeping their
// start and stack, and slots released at thread exit.

#include "os/thread_state_table.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

namespace ts = playgta6::os::thread_state;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

template <typename T>
static T read_at(size_t offset) {
    T v{};
    std::memcpy(&v, ts::table() + offset, sizeof(T));
    return v;
}

struct Row {
    uint32_t tid, state, guest_tid, flags;
    uint64_t object, caller;
    double since_ms, progress_ms;
    uint64_t futex_addr;
    double futex_since_ms;
    uint32_t futex_waits;
    std::string kind, name, stack;
};

static Row row(int i) {
    const size_t b = ts::kHeaderBytes + static_cast<size_t>(i) * ts::kSlotBytes;
    Row r{};
    r.tid = read_at<uint32_t>(b);
    r.state = read_at<uint32_t>(b + 4);
    r.guest_tid = read_at<uint32_t>(b + 8);
    r.flags = read_at<uint32_t>(b + 12);
    r.object = read_at<uint64_t>(b + 16);
    r.caller = read_at<uint64_t>(b + 24);
    r.since_ms = read_at<double>(b + 32);
    r.progress_ms = read_at<double>(b + 40);
    r.futex_addr = read_at<uint64_t>(b + 48);
    r.futex_since_ms = read_at<double>(b + 56);
    r.futex_waits = read_at<uint32_t>(b + 76);
    r.kind = reinterpret_cast<const char*>(ts::table() + b + 80);
    r.name = reinterpret_cast<const char*>(ts::table() + b + 96);
    r.stack = reinterpret_cast<const char*>(ts::table() + b + 128);
    return r;
}

// Row of the thread named `name` (set_name), -1 if none.
static int find(const char* name) {
    const uint32_t used = read_at<uint32_t>(20);
    for (uint32_t i = 0; i < used; ++i) {
        const Row r = row(static_cast<int>(i));
        if (r.tid != 0 && r.name == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int main() {
    check(read_at<uint32_t>(0) == ts::kMagic, "header magic");
    check(read_at<uint32_t>(4) == ts::kVersion, "header version");
    check(read_at<uint32_t>(8) == ts::kSlotCount, "header slot_count");
    check(read_at<uint32_t>(12) == ts::kSlotBytes, "header slot_bytes");
    check(read_at<uint32_t>(16) == ts::kStackBytes, "header stack_bytes");
    check(ts::table_bytes() == ts::kHeaderBytes + size_t{ts::kSlotCount} * ts::kSlotBytes, "table size");

    ts::set_name("main-test");
    const int me = find("main-test");
    check(me >= 0, "set_name claims a row");
    check(row(me).state == static_cast<uint32_t>(ts::State::Running), "a claimed row is running");

    {
        const ts::Scope outer(ts::State::GpuSubmit, "wgpu_submit", 4096);
        check(row(me).state == static_cast<uint32_t>(ts::State::GpuSubmit) && row(me).object == 4096 &&
                  row(me).kind == "wgpu_submit",
              "scope sets state, object and kind");
        {
            const ts::Scope inner(ts::State::Wait, "event", 0x40, 0x140001000ull);
            const Row r = row(me);
            check(r.state == static_cast<uint32_t>(ts::State::Wait) && r.kind == "event" && r.object == 0x40 &&
                      r.caller == 0x140001000ull,
                  "nested scope overrides");
        }
        check(row(me).state == static_cast<uint32_t>(ts::State::GpuSubmit) && row(me).object == 4096 &&
                  row(me).kind == "wgpu_submit" && row(me).caller == 0,
              "nested scope restores the outer state");
    }
    check(row(me).state == static_cast<uint32_t>(ts::State::Running) && row(me).kind.empty(),
          "scope end restores running");

    // HostGpuWaitScope and Sleep go through the table.
    {
        const playgta6::os::win32::HostGpuWaitScope gpu;
        check(row(me).state == static_cast<uint32_t>(ts::State::GpuWait), "HostGpuWaitScope marks gpu_wait");
    }
    std::atomic<bool> sleeper_named{false};
    std::thread sleeper([&] {
        ts::set_name("sleeper");
        sleeper_named.store(true);
        pg6_win32_sleep(300);
    });
    while (!sleeper_named.load()) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const int sl = find("sleeper");
    check(sl >= 0 && row(sl).state == static_cast<uint32_t>(ts::State::Wait) && row(sl).kind == "sleep" &&
              row(sl).object == 300,
          "Sleep shows as a wait of kind sleep with its duration");
    sleeper.join();
    check(find("sleeper") < 0, "thread exit frees its row");

    // Futex waits: a sliced wait keeps its start time and stack for the caller's next wait.
    const uintptr_t addr = 0x1000;
    check(!ts::futex_continues(addr), "first wait does not continue");
    ts::futex_begin(addr, false);
    const double started = row(me).futex_since_ms;
    check(row(me).futex_addr == addr && row(me).futex_waits == 1, "futex wait recorded");
    char* buf = ts::stack_buffer();
    check(buf != nullptr, "stack buffer available once per wait");
    std::strcpy(buf, "at sub_test (wasm)");
    ts::mark_stack_valid();
    check(ts::stack_buffer() == nullptr, "stack captured only once per wait");
    ts::futex_end(true);
    check(row(me).futex_addr == 0, "a sliced wait shows no wait in between");
    check(ts::futex_continues(addr) && !ts::futex_continues(addr + 4), "sliced wait continues on the same address");
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ts::futex_begin(addr, true);
    check(row(me).futex_since_ms == started && row(me).futex_waits == 1 && row(me).stack == "at sub_test (wasm)" &&
              (row(me).flags & ts::kFlagStackValid) != 0,
          "continuing wait keeps start, count and stack");
    const double progress_before = row(me).progress_ms;
    ts::futex_end(false);
    check(!ts::futex_continues(addr), "a woken wait does not continue");
    check(row(me).progress_ms >= progress_before, "a woken wait is progress");
    ts::futex_begin(addr, ts::futex_continues(addr));
    check(row(me).futex_waits == 2 && (row(me).flags & ts::kFlagStackValid) == 0 && ts::stack_buffer() != nullptr,
          "a new wait starts a new episode");
    ts::futex_end(false);

    int dummy = 0;
    ts::note_readback_issued(28, &dummy);
    check(read_at<uint64_t>(56) == 28 && read_at<uint64_t>(64) == reinterpret_cast<uintptr_t>(&dummy),
          "read-back counters in the header");

    if (g_failures == 0) {
        std::printf("thread_state_table: all checks passed\n");
    }
    return g_failures == 0 ? 0 : 1;
}

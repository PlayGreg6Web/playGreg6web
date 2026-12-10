#pragma once
// Hardware write watchpoints on guest memory (`playgta6_boot --hw-watch SPEC`, Windows only).
// --watch-guest-va cannot see the stores of lifted guest code (they go straight to memory); this
// arms the CPU's debug registers (DR0..DR3, write-only) on every thread of the process, so each
// store into a watched slot traps right after it ran. The trap logs the storing host instruction
// (module + offset; tools/minidump_stack.py's dbghelp wrapper names the lifted function), the
// thread and the 16 aligned bytes around the slot afterwards. One trap with two slot bits set is
// one instruction writing both slots (a single wide store); two traps are two instructions.
//
// A slot can follow a pointer chain ("0x1499FECE8,0x910,0x50": *(*0x1499FECE8 + 0x910) + 0x50),
// re-resolved every millisecond and re-armed when it moves, so a heap object reached through a
// global stays watched across swaps. Stores made by the kernel (ReadFile into a buffer, ...) do not
// trap. Addresses come from the command line; no game data here.

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace playgta6::guest {

struct HwWatchSpec {
    std::string name;             // label in the log (default "w<slot>")
    std::vector<uint64_t> chain;  // chain[0] = address; each further entry: addr = *(u64*)addr + entry
    uint8_t len = 8;              // 1, 2, 4 or 8 (the debug register's length)
};

constexpr size_t kHwWatchSlots = 4;

// Lock-free active flag + monotone bounding box [min_addr, max_addr) for watched slots.
// Inactive check is a single relaxed atomic load; active range reject is lock-free and never
// produces a false negative while slots move (expands before shrinking).
struct HwWatchBounds {
    std::atomic<bool> active{false};
    std::atomic<uint64_t> min_addr{UINT64_MAX};
    std::atomic<uint64_t> max_addr{0};

    bool is_active() const noexcept { return active.load(std::memory_order_relaxed); }

    bool may_overlap(uint64_t addr, size_t len) const noexcept {
        if (!active.load(std::memory_order_relaxed) || len == 0) {
            return false;
        }
        const uint64_t hi = max_addr.load(std::memory_order_acquire);
        if (hi == 0 || addr >= hi) {
            return false;
        }
        const uint64_t lo = min_addr.load(std::memory_order_acquire);
        if (addr < lo && static_cast<uint64_t>(len) <= lo - addr) {
            return false;
        }
        return true;
    }

    void set_active(bool on) noexcept { active.store(on, std::memory_order_release); }

    void reset() noexcept {
        active.store(false, std::memory_order_release);
        max_addr.store(0, std::memory_order_release);
        min_addr.store(UINT64_MAX, std::memory_order_release);
    }

    void update(const uint64_t* addrs, const uint8_t* lens, size_t count) noexcept {
        uint64_t new_min = UINT64_MAX;
        uint64_t new_max = 0;
        const size_t n = count < kHwWatchSlots ? count : kHwWatchSlots;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t a = addrs[i];
            if (a == 0) {
                continue;
            }
            const uint64_t l = lens[i] == 0 ? uint64_t{1} : static_cast<uint64_t>(lens[i]);
            const uint64_t end = (UINT64_MAX - a < l) ? UINT64_MAX : (a + l);
            if (a < new_min) {
                new_min = a;
            }
            if (end > new_max) {
                new_max = end;
            }
        }
        if (new_max == 0) {
            max_addr.store(0, std::memory_order_release);
            min_addr.store(UINT64_MAX, std::memory_order_release);
            return;
        }
        const uint64_t old_min = min_addr.load(std::memory_order_relaxed);
        const uint64_t old_max = max_addr.load(std::memory_order_relaxed);
        if (new_min < old_min) {
            min_addr.store(new_min, std::memory_order_release);
        }
        if (new_max > old_max) {
            max_addr.store(new_max, std::memory_order_release);
        }
        if (new_min > old_min) {
            min_addr.store(new_min, std::memory_order_release);
        }
        if (new_max < old_max) {
            max_addr.store(new_max, std::memory_order_release);
        }
    }
};

// Fast lock-free execution-path checks: single relaxed atomic load when inactive; bounding-box
// range fast-reject when active.
bool hw_watch_active() noexcept;
bool hw_watch_may_overlap(uint64_t addr, size_t len) noexcept;

// Parses "[name=]ADDR[,OFF...][:LEN]": hexadecimal ADDR/OFF (optional 0x), LEN decimal 1/2/4/8
// (default 8). At most 8 chain entries. False on malformed text or a zero address.
bool parse_hw_watch_spec(std::string_view text, HwWatchSpec* out, std::string* error);

// Follows the chain with `read` (guest memory, never faults); 0 when a pointer read fails or is
// null. The result is rounded down to the slot length (debug registers need aligned slots).
uint64_t resolve_hw_watch(const HwWatchSpec& spec, const std::function<bool(uint64_t va, void* dst, size_t len)>& read);

// DR7 value enabling `slot` (0..3) as a write-only watch of `len` bytes, combined with `dr7`.
uint64_t hw_watch_dr7(uint64_t dr7, unsigned slot, uint8_t len);

// Test seams: how long the re-arm thread waits for one thread's arm job before it logs `arm_slow`
// and moves on (0 = 50 ms), a callback run on the helper right before it suspends a target, and a
// callback run on the re-arm thread once a target is armed (`addr` = the kHwWatchSlots slot addresses
// its debug registers now hold), so a test can wait for the watch instead of sleeping.
struct HwWatchTestHooks {
    uint32_t arm_wait_ms = 0;
    std::function<void(uint32_t tid)> before_suspend;
    std::function<void(uint32_t tid, const uint64_t* addr)> on_armed;
};

// Starts the watch (installs the trap handler, the re-arm thread and its arm helpers); `out_path`
// gets one JSON line per trap or re-arm, timed by `elapsed_ms` (the boot report's clock). Threads
// are armed by suspending them briefly on a pool of helper threads; a target whose suspension does
// not land quickly (`arm_slow`) keeps its job in flight and is armed when it does (`arm_late`), and
// is never handed a second job meanwhile. A thread still starting up (before its start routine ran) is left
// alone and retried each scan: its debug registers would be lost, so it is reported armed only once
// they read back. No-op (false) without specs or off Windows.
bool start_hw_watch(std::vector<HwWatchSpec> specs,
                    const std::string& out_path,
                    std::function<bool(uint64_t va, void* dst, size_t len)> read,
                    std::function<uint64_t()> elapsed_ms,
                    uint64_t line_budget = 200000,
                    HwWatchTestHooks test_hooks = {});
// #3404 debug: points slot `slot` at `addr` from now on (0 = back to its spec's chain); the re-arm
// thread picks it up within a millisecond. Lets runtime code aim a started watch at live memory.
void hw_watch_retarget(size_t slot, uint64_t addr) noexcept;
// #3404 debug: committed readable non-image memory in [lo, hi) holding the 8-byte-aligned qword
// `value`; writes up to `max` addresses to `out` and returns how many (0 off Windows).
size_t hw_watch_find_qword(uint64_t value, uint64_t lo, uint64_t hi, uint64_t* out, size_t max);
// Disarms every thread, flushes and closes the log. Safe to call when not started.
void stop_hw_watch();

}  // namespace playgta6::guest

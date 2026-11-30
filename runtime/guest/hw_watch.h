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
// Disarms every thread, flushes and closes the log. Safe to call when not started.
void stop_hw_watch();

}  // namespace playgta6::guest

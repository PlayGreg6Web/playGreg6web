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

// Starts the watch (installs the trap handler and the re-arm thread); `out_path` gets one JSON
// line per trap or re-arm, timed by `elapsed_ms` (the boot report's clock). No-op (false) without specs or off Windows.
bool start_hw_watch(std::vector<HwWatchSpec> specs,
                    const std::string& out_path,
                    std::function<bool(uint64_t va, void* dst, size_t len)> read,
                    std::function<uint64_t()> elapsed_ms,
                    uint64_t line_budget = 200000);
// Disarms every thread, flushes and closes the log. Safe to call when not started.
void stop_hw_watch();

}  // namespace playgta6::guest

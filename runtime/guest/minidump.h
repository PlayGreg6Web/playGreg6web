#pragma once
// Fault minidumps for the native harness (host faults, and guest faults with --dump-on-fault).
// The dump goes next to the boot report (the run directory, outside git), holds thread info and
// indirectly referenced memory only (never full memory; guest pages come only via the bounded plan below), and its
// path is recorded in the report's fault_record ("minidump"). The writer loads dbghelp at run
// time and does nothing when it is missing. tools/minidump_stack.py prints the host stack.
// Guest stacks and register-referenced guest memory are added in bounded pieces (see below).

#include <algorithm>
#include <cstdint>
#include <string>

namespace playgta6::guest::minidump {

// Guest memory in the dump. The guest's stacks and heap objects live in the arena, not in any host
// thread stack, so without help a dump shows host frames only. The harness hands the writer, per
// guest thread, the committed stack part [rsp, stack_top) (capped) and a window around every
// register that points into the arena (--no-dump-guest-memory turns both off). The ranges are
// planned here (plain integers, no heap: it runs in a fault path); the helper process clips them
// to committed host pages.
struct GuestThreadRegs {
    uint64_t rsp = 0;
    uint64_t stack_limit = 0;  // lowest usable stack address
    uint64_t stack_top = 0;    // one past the highest stack byte
    uint64_t gpr[16] = {};     // saved registers (guest VAs when they point into the arena)
};

struct GuestMemoryLimits {
    uint64_t stack_cap = 1ull << 20;        // per thread, taken from rsp upwards
    uint64_t register_window = 64ull << 10;  // each side of a register value
    uint64_t total_cap = 256ull << 20;       // stacks first, then register windows
    bool register_windows = true;
};

struct VaRange {
    uint64_t base = 0;
    uint64_t size = 0;
};

namespace detail {
constexpr uint64_t kPage = 4096;

// Appends the page-aligned [base, end) clipped to the remaining byte budget; drops it when `out` is full.
inline void add_range(VaRange* out, size_t max_out, size_t& n, uint64_t base, uint64_t end, uint64_t& budget) {
    base &= ~(kPage - 1);
    end = (end + kPage - 1) & ~(kPage - 1);
    if (end <= base || budget == 0 || n >= max_out) return;
    end = std::min(end, base + budget);
    budget -= end - base;
    out[n++] = {base, end - base};
}
}  // namespace detail

// Plans guest VA ranges (page aligned, sorted, merged) for `threads` into out[0, max_out) and
// returns their count. Only addresses inside [space_base, space_base + space_size) are considered.
// `out` doubles as the working area; when it fills up, later (register window) ranges are dropped.
inline size_t plan_guest_memory(const GuestThreadRegs* threads, size_t count, uint64_t space_base,
                                uint64_t space_size, const GuestMemoryLimits& limits, VaRange* out,
                                size_t max_out) {
    size_t n = 0;
    uint64_t budget = limits.total_cap;
    const auto in_space = [&](uint64_t va) { return va - space_base < space_size; };
    for (size_t i = 0; i < count; ++i) {
        const GuestThreadRegs& t = threads[i];
        if (t.stack_top <= t.stack_limit) continue;
        // rsp outside the thread's stack (a guest-switched stack): take the top of it instead.
        uint64_t from = t.rsp >= t.stack_limit && t.rsp < t.stack_top ? t.rsp : t.stack_top - 1;
        from = std::max(from, t.stack_limit);
        const uint64_t end = std::min(t.stack_top, from + limits.stack_cap);
        if (in_space(from)) detail::add_range(out, max_out, n, from, end, budget);
    }
    if (limits.register_windows) {
        for (size_t i = 0; i < count; ++i) {
            for (const uint64_t v : threads[i].gpr) {
                if (!in_space(v)) continue;
                const uint64_t lo = v >= space_base + limits.register_window ? v - limits.register_window : space_base;
                const uint64_t hi = std::min(v + limits.register_window, space_base + space_size);
                detail::add_range(out, max_out, n, lo, hi, budget);
            }
        }
    }
    std::sort(out, out + n, [](const VaRange& a, const VaRange& b) { return a.base < b.base; });
    size_t merged = 0;
    for (size_t i = 0; i < n; ++i) {
        if (merged != 0 && out[i].base <= out[merged - 1].base + out[merged - 1].size) {
            const uint64_t end = std::max(out[merged - 1].base + out[merged - 1].size, out[i].base + out[i].size);
            out[merged - 1].size = end - out[merged - 1].base;
        } else {
            out[merged++] = out[i];
        }
    }
    return merged;
}

// "<report dir>/<scope>-fault-<kind>-<pid>.dmp"; kind is reduced to [A-Za-z0-9_-].
inline std::string select_path(const std::string& report_path, const char* scope, const char* kind,
                               uint32_t pid) {
    std::string dir;
    const size_t slash = report_path.find_last_of("/\\");
    if (slash != std::string::npos) dir = report_path.substr(0, slash + 1);
    std::string k;
    for (const char* p = kind != nullptr ? kind : ""; *p != 0; ++p) {
        const char c = *p;
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        k += ok ? c : '_';
    }
    if (k.empty()) k = "unknown";
    return dir + (scope != nullptr ? scope : "host") + "-fault-" + k + "-" + std::to_string(pid) + ".dmp";
}

// Adds "minidump": "<path>" as the first member of the report's fault_record object. Returns the
// report unchanged when it has no fault_record object.
inline std::string annotate_report(const std::string& report, const std::string& path) {
    static const char kKey[] = "\"fault_record\": {";
    const size_t at = report.find(kKey);
    if (at == std::string::npos || path.empty()) return report;
    std::string esc;
    for (char c : path) {
        if (c == '\\' || c == '"') esc += '\\';
        esc += c;
    }
    const size_t after = at + sizeof(kKey) - 1;
    return report.substr(0, after) + "\"minidump\": \"" + esc + "\", " + report.substr(after);
}

}  // namespace playgta6::guest::minidump

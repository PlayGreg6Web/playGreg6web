#pragma once

// Where a native boot's host memory goes, outside the guest arena (#663). A boot holds ~21 GiB of
// private memory, ~10 GiB of it the guest arena; the rest was unattributed in the boot report.
// This module composes one sample (process, commit map, mimalloc, thread stacks, DXGI video memory) into
// a breakdown with a "remaining unattributed" line, keeps the sample at the highest private commit, and
// tracks the private-memory footprint of pipeline compile bursts. Pure bookkeeping, no platform calls
// (os/process_memory.h gathers the numbers), so the report fields are unit-tested with fake numbers.
//
// Accounting (bytes), outside the arena = process private - arena private:
//   mimalloc_committed   everything the harness's operator new allocated: Dawn's and the runtime's
//                        containers, the recovery journal, host shadows, shader pack / reflection tables
//                        (those four are reported "of which" and are NOT subtracted twice)
//   thread_stacks        committed stack of every thread of the process (reserve is shown apart)
//   remaining            outside the arena - mimalloc - stacks: driver / DXC / D3D12 runtime private
//                        allocations, CRT heap, VirtualAlloc'd staging and decode buffers
// `gpu_nonlocal_usage` (DXGI) is shown next to it as the reference for what the D3D12 runtime holds in
// system memory; whether the OS counts it as process private commit is exactly what the numbers decide.

#include <algorithm>
#include <cstdint>
#include <string>

namespace playgta6::os {

// What mimalloc reports. Parsed from mi_stats_print_out: mi_process_info's commit on Windows is the
// process-wide private commit (not the heap's), so it cannot attribute anything.
struct HostAllocStats {
    bool valid = false;
    uint64_t committed = 0, peak_committed = 0;  // current / peak committed bytes of mimalloc's arenas
    uint64_t reserved = 0, peak_reserved = 0;
    char reserved_line[160] = {};   // the raw "reserved:" line ("" when not captured)
    char committed_line[160] = {};  // the raw "committed:" line
};

// One mimalloc stat line, "committed:   9.3 GiB   136.7 GiB   9.1 GiB   ..." -> peak, total, current in
// bytes (the first three "<number> [unit]" columns). False when the line has fewer than three columns.
inline bool parse_mi_stat_line(const char* line, uint64_t* peak, uint64_t* total, uint64_t* current) {
    const char* p = line;
    while (*p != '\0' && *p != ':') ++p;
    if (*p != ':') return false;
    ++p;
    uint64_t col[3] = {};
    for (int i = 0; i < 3; ++i) {
        while (*p == ' ' || *p == '	') ++p;
        if (*p < '0' || *p > '9') return false;
        double v = 0;
        while (*p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
        if (*p == '.') {
            ++p;
            double scale = 0.1;
            while (*p >= '0' && *p <= '9') {
                v += (*p++ - '0') * scale;
                scale /= 10;
            }
        }
        while (*p == ' ') ++p;
        double mul = 1;
        if (p[0] == 'K' && p[1] == 'i' && p[2] == 'B') mul = 1024.0, p += 3;
        else if (p[0] == 'M' && p[1] == 'i' && p[2] == 'B') mul = 1048576.0, p += 3;
        else if (p[0] == 'G' && p[1] == 'i' && p[2] == 'B') mul = 1073741824.0, p += 3;
        else if (p[0] == 'T' && p[1] == 'i' && p[2] == 'B') mul = 1099511627776.0, p += 3;
        else if (p[0] == 'B' && (p[1] == ' ' || p[1] == '\0')) p += 1;
        col[i] = static_cast<uint64_t>(v * mul + 0.5);
    }
    *peak = col[0];
    *total = col[1];
    *current = col[2];
    return true;
}

// Threads of the process and their stacks (Windows: TEB StackBase / StackLimit / DeallocationStack).
struct ThreadStackSummary {
    bool valid = false;
    uint32_t threads = 0;
    uint64_t reserved = 0;   // sum of the stack reservations
    uint64_t committed = 0;  // sum of the committed stack bytes (incl. the guard page)
    uint64_t largest_reserved = 0;
};

struct HostMemorySample {
    uint64_t t_ms = 0;
    // GetProcessMemoryInfo
    uint64_t private_bytes = 0, working_set = 0, peak_private = 0;
    // VirtualQuery walk (have_commit_map: the arena range was known)
    bool have_commit_map = false;
    uint64_t arena_private = 0, arena_mapped = 0, other_private = 0, other_mapped = 0, image = 0;
    uint64_t other_private_resident = 0;
    HostAllocStats mi;
    ThreadStackSummary stacks;
    // DXGI QueryVideoMemoryInfo of the executor's adapter
    bool have_gpu = false;
    uint64_t gpu_local_usage = 0, gpu_local_budget = 0, gpu_nonlocal_usage = 0, gpu_nonlocal_budget = 0;
    // Named holders that live in the mimalloc heap
    uint64_t journal_bytes = 0, shadow_resident = 0, shader_pack_index = 0, stage_reflection = 0;
};

struct HostMemoryBreakdown {
    uint64_t private_bytes = 0;
    uint64_t arena = 0;           // private commit inside the arena
    uint64_t outside_arena = 0;   // private commit elsewhere
    uint64_t mimalloc = 0;        // mimalloc committed, clamped to what is left outside the arena
    uint64_t named_in_mimalloc = 0;  // journal + shadows + pack index + reflection (clamped to mimalloc)
    uint64_t mimalloc_other = 0;  // mimalloc minus the named holders
    uint64_t stacks = 0;
    uint64_t remaining = 0;       // outside the arena, in neither mimalloc nor the stacks
};

inline HostMemoryBreakdown host_memory_breakdown(const HostMemorySample& s) {
    HostMemoryBreakdown b;
    b.private_bytes = s.private_bytes;
    if (s.have_commit_map) {
        b.arena = s.arena_private;
        b.outside_arena = s.other_private;
    } else {
        b.arena = 0;
        b.outside_arena = s.private_bytes;  // no arena range yet: nothing is carved out
    }
    uint64_t left = b.outside_arena;
    b.mimalloc = s.mi.valid ? std::min(s.mi.committed, left) : 0;
    left -= b.mimalloc;
    b.stacks = s.stacks.valid ? std::min(s.stacks.committed, left) : 0;
    left -= b.stacks;
    b.remaining = left;
    const uint64_t named = s.journal_bytes + s.shadow_resident + s.shader_pack_index + s.stage_reflection;
    b.named_in_mimalloc = std::min(named, b.mimalloc);
    b.mimalloc_other = b.mimalloc - b.named_in_mimalloc;
    return b;
}

// One JSON object (no trailing newline), keys in a fixed order.
inline std::string host_memory_sample_json(const HostMemorySample& s) {
    const HostMemoryBreakdown b = host_memory_breakdown(s);
    auto n = [](uint64_t v) { return std::to_string(v); };
    auto esc = [](const char* t) {
        std::string o;
        for (; *t != '\0'; ++t) {
            const char c = *t;
            if (c == '"' || c == '\\') o += '\\';
            if (static_cast<unsigned char>(c) >= 0x20) o += c;
        }
        return o;
    };
    std::string o = "{\"t_ms\": " + n(s.t_ms) + ", \"process\": {\"private\": " + n(s.private_bytes) +
                    ", \"working_set\": " + n(s.working_set) + ", \"peak_private\": " + n(s.peak_private) +
                    "}, \"breakdown\": {\"guest_arena\": " + n(b.arena) + ", \"outside_arena\": " + n(b.outside_arena) +
                    ", \"mimalloc\": " + n(b.mimalloc) + ", \"mimalloc_journal\": " + n(s.journal_bytes) +
                    ", \"mimalloc_host_shadow\": " + n(s.shadow_resident) +
                    ", \"mimalloc_shader_pack_index\": " + n(s.shader_pack_index) +
                    ", \"mimalloc_stage_reflection\": " + n(s.stage_reflection) +
                    ", \"mimalloc_other\": " + n(b.mimalloc_other) + ", \"thread_stacks\": " + n(b.stacks) +
                    ", \"remaining_unattributed\": " + n(b.remaining) + "}, \"commit_map\": ";
    if (s.have_commit_map) {
        o += "{\"arena_private\": " + n(s.arena_private) + ", \"arena_mapped\": " + n(s.arena_mapped) +
             ", \"other_private\": " + n(s.other_private) + ", \"other_mapped\": " + n(s.other_mapped) +
             ", \"image\": " + n(s.image) + ", \"other_private_resident\": " + n(s.other_private_resident) + "}";
    } else {
        o += "null";
    }
    o += ", \"mimalloc\": ";
    if (s.mi.valid) {
        o += "{\"committed\": " + n(s.mi.committed) + ", \"peak_committed\": " + n(s.mi.peak_committed) +
             ", \"reserved\": " + n(s.mi.reserved) + ", \"peak_reserved\": " + n(s.mi.peak_reserved) +
             ", \"reserved_line\": \"" +
             esc(s.mi.reserved_line) + "\", \"committed_line\": \"" + esc(s.mi.committed_line) + "\"}";
    } else {
        o += "null";
    }
    o += ", \"threads\": ";
    if (s.stacks.valid) {
        o += "{\"count\": " + n(s.stacks.threads) + ", \"stack_reserved\": " + n(s.stacks.reserved) +
             ", \"stack_committed\": " + n(s.stacks.committed) +
             ", \"largest_stack_reserved\": " + n(s.stacks.largest_reserved) + "}";
    } else {
        o += "null";
    }
    o += ", \"gpu\": ";
    if (s.have_gpu) {
        o += "{\"local_usage\": " + n(s.gpu_local_usage) + ", \"local_budget\": " + n(s.gpu_local_budget) +
             ", \"nonlocal_usage\": " + n(s.gpu_nonlocal_usage) + ", \"nonlocal_budget\": " + n(s.gpu_nonlocal_budget) +
             "}";
    } else {
        o += "null";
    }
    o += "}";
    return o;
}

// The sample with the highest private commit seen so far.
class HostMemoryPeak {
public:
    void note(const HostMemorySample& s) {
        if (!have_ || s.private_bytes > peak_.private_bytes) {
            peak_ = s;
            have_ = true;
        }
    }
    bool have() const { return have_; }
    const HostMemorySample& peak() const { return peak_; }

private:
    HostMemorySample peak_;
    bool have_ = false;
};

// Private-memory footprint of pipeline compile bursts. A burst opens when a compile (sync or async) is in
// flight and closes when none is. `peak_delta` is the highest private commit seen during the burst minus
// the commit when it opened (the transient Dawn / DXC / driver cost); `retained_delta` is the commit when
// it closed minus the commit when it opened (what stayed).
class CompileFootprint {
public:
    // `active`: compiles in flight now; `private_bytes`: current process private commit.
    void observe(uint64_t active, uint64_t private_bytes, uint64_t t_ms) {
        if (!open_) {
            if (active == 0) return;
            open_ = true;
            base_ = private_bytes;
            peak_ = private_bytes;
            start_ms_ = t_ms;
            burst_max_active_ = active;
            return;
        }
        peak_ = std::max(peak_, private_bytes);
        burst_max_active_ = std::max(burst_max_active_, active);
        if (active != 0) return;
        open_ = false;
        ++bursts_;
        const uint64_t peak_delta = peak_ > base_ ? peak_ - base_ : 0;
        const uint64_t retained = private_bytes > base_ ? private_bytes - base_ : 0;
        sum_peak_delta_ += peak_delta;
        sum_retained_delta_ += retained;
        total_ms_ += t_ms - start_ms_;
        max_active_ = std::max(max_active_, burst_max_active_);
        if (peak_delta >= max_peak_delta_) {
            max_peak_delta_ = peak_delta;
            max_burst_ms_ = t_ms - start_ms_;
            max_burst_base_ = base_;
        }
        max_retained_delta_ = std::max(max_retained_delta_, retained);
        last_peak_delta_ = peak_delta;
        last_retained_delta_ = retained;
    }
    bool is_open() const { return open_; }
    uint64_t bursts() const { return bursts_; }
    uint64_t max_peak_delta() const { return max_peak_delta_; }
    uint64_t sum_retained_delta() const { return sum_retained_delta_; }

    std::string json() const {
        auto n = [](uint64_t v) { return std::to_string(v); };
        return "{\"bursts\": " + n(bursts_) + ", \"open\": " + (open_ ? "true" : "false") +
               ", \"total_ms\": " + n(total_ms_) + ", \"max_in_flight\": " + n(max_active_) +
               ", \"max_peak_delta\": " + n(max_peak_delta_) + ", \"max_burst_ms\": " + n(max_burst_ms_) +
               ", \"max_burst_base_private\": " + n(max_burst_base_) + ", \"sum_peak_delta\": " + n(sum_peak_delta_) +
               ", \"max_retained_delta\": " + n(max_retained_delta_) +
               ", \"sum_retained_delta\": " + n(sum_retained_delta_) + ", \"last_peak_delta\": " + n(last_peak_delta_) +
               ", \"last_retained_delta\": " + n(last_retained_delta_) + "}";
    }

private:
    bool open_ = false;
    uint64_t base_ = 0, peak_ = 0, start_ms_ = 0, burst_max_active_ = 0;
    uint64_t bursts_ = 0, total_ms_ = 0, max_active_ = 0;
    uint64_t max_peak_delta_ = 0, max_burst_ms_ = 0, max_burst_base_ = 0, sum_peak_delta_ = 0;
    uint64_t max_retained_delta_ = 0, sum_retained_delta_ = 0, last_peak_delta_ = 0, last_retained_delta_ = 0;
};

// The "host_memory" object of the boot report: the sample at the highest private commit, the sample at the
// end, and the compile footprint.
inline std::string host_memory_report_json(const HostMemoryPeak& peak, const HostMemorySample& end,
                                           const CompileFootprint& compile) {
    return "{\"peak\": " + (peak.have() ? host_memory_sample_json(peak.peak()) : std::string("null")) +
           ", \"end\": " + host_memory_sample_json(end) + ", \"compile\": " + compile.json() + "}";
}

}  // namespace playgta6::os

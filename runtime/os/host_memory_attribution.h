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
#include <cstring>
#include <string>
#include <string_view>

#include "os/process_memory.h"

namespace playgta6::os {

// What mimalloc reports. Parsed from mi_stats_print_out: mi_process_info's commit on Windows is the
// process-wide private commit (not the heap's), so it cannot attribute anything.
struct HostAllocStats {
    bool valid = false;
    uint64_t committed = 0, peak_committed = 0;  // current / peak committed bytes of mimalloc's arenas
    uint64_t reserved = 0, peak_reserved = 0;
    uint64_t live_estimate = 0;      // the tag tracker's sampled live bytes (0: tracking off)
    const char* purge_mode = "off";  // PG6_MI_PURGE (os/host_alloc_purge.h)
    uint64_t purge_transitions = 0;  // times the purge delay was switched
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

// Per-module OS thread count (zero-alloc fixed entry for ThreadStackSummary).
struct ThreadModuleCount {
    char name[48] = {};
    uint32_t count = 0;
};

inline constexpr size_t kMaxThreadModules = 8;

// Threads of the process and their stacks (Windows: TEB StackBase / StackLimit / DeallocationStack),
// plus per-owner & per-module thread attribution (#2419, #663).
struct ThreadStackSummary {
    bool valid = false;
    uint32_t threads = 0;
    uint64_t reserved = 0;   // sum of the stack reservations
    uint64_t committed = 0;  // sum of the committed stack bytes (incl. the guard page)
    uint64_t largest_reserved = 0;
    uint32_t guest_threads = 0;            // 1 main guest thread + win32::live_guest_thread_count() (0 outside guest boot)
    uint32_t exe_threads = 0;              // OS threads starting inside the main executable (or CRT std::thread trampoline)
    uint32_t native_only_threads = 0;      // exe threads tagged as native-only harness / prewarm / executor threads
    uint32_t external_dll_threads = 0;     // OS threads starting inside an external Windows/GPU driver DLL
    uint32_t wasm_equivalent_threads = 0;  // exe_threads - native_only_threads, floored at guest_threads (fallback: threads)
    uint32_t top_module_count = 0;
    ThreadModuleCount top_modules[kMaxThreadModules] = {};
};

namespace detail {

inline char ascii_tolower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool starts_with_ascii_ci(std::string_view text, std::string_view prefix) noexcept {
    if (text.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (ascii_tolower(text[i]) != ascii_tolower(prefix[i])) return false;
    }
    return true;
}

inline bool equals_ascii_ci(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_tolower(a[i]) != ascii_tolower(b[i])) return false;
    }
    return true;
}

}  // namespace detail

// True if a Windows thread description carries a playgta6 (`pg6-` / `pg6_`) tag.
inline bool is_pg6_thread_name(std::string_view name) noexcept {
    return detail::starts_with_ascii_ci(name, "pg6-") || detail::starts_with_ascii_ci(name, "pg6_");
}

// True for MSVC dynamic CRT/STL thread-start trampoline DLLs used by std::thread / _beginthreadex
// under /MD (these threads are owned by the executable, not by an external OS/GPU driver).
inline bool is_crt_thread_trampoline_module(std::string_view basename) noexcept {
    return detail::equals_ascii_ci(basename, "ucrtbase.dll") ||
           detail::equals_ascii_ci(basename, "ucrtbased.dll") ||
           detail::equals_ascii_ci(basename, "msvcp140.dll") ||
           detail::equals_ascii_ci(basename, "msvcp140d.dll") ||
           detail::equals_ascii_ci(basename, "vcruntime140.dll") ||
           detail::equals_ascii_ci(basename, "vcruntime140d.dll");
}

// True for explicitly tagged native-only harness / prewarm / Dawn threads that do NOT exist in
// Chrome's Wasm64 em-pthread Web Worker pool. Unnamed threads and all guest / runtime/os /
// runtime/gpu threads always return false so they are counted toward the 64-thread parity ceiling.
inline bool is_native_only_thread_name(std::string_view name) noexcept {
    if (name.empty()) return false;
    return detail::starts_with_ascii_ci(name, "pg6-native-") ||
           detail::starts_with_ascii_ci(name, "pg6-prewarm") ||
           detail::starts_with_ascii_ci(name, "pg6-shader-worker") ||
           detail::starts_with_ascii_ci(name, "pg6-live-pump") ||
           detail::starts_with_ascii_ci(name, "pg6-host-input") ||
           detail::starts_with_ascii_ci(name, "pg6-input-script") ||
           detail::starts_with_ascii_ci(name, "pg6-audio-out") ||
           detail::starts_with_ascii_ci(name, "pg6_browser_parity") ||
           detail::starts_with_ascii_ci(name, "dawn");
}

// Chrome Wasm64 em-pthread-equivalent thread count:
//   - When exe attribution is available (exe_threads > 0): (exe_threads - native_only_threads)
//     floored at guest_threads, so every guest + runtime/os + runtime/gpu thread is counted and
//     only external Windows/GPU driver DLL threads + explicitly tagged native-only threads are excluded.
//   - When exe attribution is unavailable (exe_threads == 0, e.g. non-Windows or synthetic test):
//     falls back to total_threads (floored at guest_threads).
inline uint32_t compute_wasm_equivalent_threads(uint32_t total_threads,
                                                uint32_t exe_threads,
                                                uint32_t native_only_threads,
                                                uint32_t guest_threads) noexcept {
    if (exe_threads == 0) {
        return std::max(total_threads, guest_threads);
    }
    const uint32_t non_native_exe =
        exe_threads > native_only_threads ? (exe_threads - native_only_threads) : 0u;
    return std::max(non_native_exe, guest_threads);
}

inline uint32_t effective_wasm_equivalent_threads(const ThreadStackSummary& stacks) noexcept {
    if (!stacks.valid) return 0u;
    if (stacks.wasm_equivalent_threads != 0) return stacks.wasm_equivalent_threads;
    return compute_wasm_equivalent_threads(stacks.threads, stacks.exe_threads,
                                           stacks.native_only_threads, stacks.guest_threads);
}

// Zero-alloc accumulator for per-module thread counts during a thread snapshot walk.
inline void record_thread_module(ThreadModuleCount* entries,
                                 uint32_t& count,
                                 uint32_t capacity,
                                 std::string_view raw_name) noexcept {
    if (entries == nullptr || capacity == 0) return;
    char norm[sizeof(ThreadModuleCount::name)] = {};
    const std::string_view src = raw_name.empty() ? std::string_view("<unknown>") : raw_name;
    const size_t n = std::min(src.size(), sizeof(norm) - 1);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char ch = static_cast<unsigned char>(src[i]);
        norm[i] = (ch >= 0x20u && ch < 0x7Fu) ? detail::ascii_tolower(static_cast<char>(ch)) : '?';
    }
    norm[n] = '\0';
    for (uint32_t i = 0; i < count; ++i) {
        if (std::strcmp(entries[i].name, norm) == 0) {
            ++entries[i].count;
            return;
        }
    }
    if (count < capacity) {
        std::memcpy(entries[count].name, norm, n + 1);
        entries[count].count = 1;
        ++count;
        return;
    }
    // Table full: fold overflow into "<other>" in the final slot.
    static constexpr char kOther[] = "<other>";
    for (uint32_t i = 0; i < count; ++i) {
        if (std::strcmp(entries[i].name, kOther) == 0) {
            ++entries[i].count;
            return;
        }
    }
    std::memcpy(entries[capacity - 1].name, kOther, sizeof(kOther));
    ++entries[capacity - 1].count;
}

// Sorts accumulated module entries descending by count (lexicographic tie-break) and stores top 8.
inline void finalize_top_thread_modules(ThreadModuleCount* entries,
                                        uint32_t count,
                                        ThreadStackSummary& out) noexcept {
    out.top_module_count = 0;
    if (entries == nullptr || count == 0) return;
    std::sort(entries, entries + count, [](const ThreadModuleCount& a, const ThreadModuleCount& b) {
        if (a.count != b.count) return a.count > b.count;
        return std::strcmp(a.name, b.name) < 0;
    });
    const uint32_t keep = std::min<uint32_t>(count, static_cast<uint32_t>(kMaxThreadModules));
    for (uint32_t i = 0; i < keep; ++i) {
        out.top_modules[i] = entries[i];
    }
    out.top_module_count = keep;
}
// Host-heap owners with a byte counter of their own (#2419): what the mimalloc_other / remaining lines
// hold. Not subtracted from the breakdown: some live in mimalloc (operator new), the command encoders in
// the CRT heap (malloc), so they are reported apart, as bytes held (capacity, not size).
enum class HostOwner : uint32_t {
    kShaderWgsl,         // executor shader modules' WGSL text kept after creation (ShaderEntry::code)
    kDeferredPipelines,  // pipeline creates waiting for their shaders (DeferredPipe::payload)
    kReplayText,         // pipeline replay: module text of the recorder and of a running replay
    kLiveQueue,          // live packet batches queued for the executor (LivePump)
    kCmdEncoders,        // guest command list / submit encoders (CommandEncoder capacity, malloc)
    kDescriptorMirrors,  // CPU mirrors of the guest's descriptor heaps (views / samplers / generations)
    kStageReflection,    // parsed StageReflectionIndex tables + compact stage vectors
    kShaderPackIndex,    // parsed WGPK ShaderPackIndex TOC lookup map
    kHttpfsBlockCache,   // Wasm-side L0 HTTPFS sharded block cache resident buffers
    kVmemMetadata,       // VirtualMemoryArena reservation & sparse page metadata overhead
    kXmemMetadata,       // XMem allocator bookkeeping / page tracking overhead
    kCount
};
inline constexpr const char* kHostOwnerNames[] = {
    "shader_wgsl",        "deferred_pipelines", "replay_text",       "live_queue",
    "cmd_encoders",       "descriptor_mirrors", "stage_reflection",  "shader_pack_index",
    "httpfs_block_cache", "vmem_metadata",      "xmem_metadata"};
static_assert(sizeof(kHostOwnerNames) / sizeof(kHostOwnerNames[0]) == static_cast<size_t>(HostOwner::kCount));

// Object counts of the executor that the private-commit time series is read against (#2419: does the memory
// outside mimalloc scale with the shaders / pipelines seen?). Set by the executor before each periodic sample.
enum class HostCounter : uint32_t { kShaderModules, kRenderPipelines, kComputePipelines, kDawnAllocated, kCount };
inline constexpr const char* kHostCounterNames[] = {"shader_modules", "render_pipelines", "compute_pipelines",
                                                    "dawn_allocated_bytes"};
static_assert(sizeof(kHostCounterNames) / sizeof(kHostCounterNames[0]) == static_cast<size_t>(HostCounter::kCount));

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
    uint64_t owners[static_cast<size_t>(HostOwner::kCount)] = {};
    uint64_t counters[static_cast<size_t>(HostCounter::kCount)] = {};
    // Private allocations outside the arena by reservation size / backing file, and the Win32 heaps (the
    // commit map's detail; `heaps.count == 0`: not queried).
    ProcessCommitMap map;
    ProcessHeaps heaps;
    uint64_t cost_us = 0;  // what taking this sample cost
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
                    ", \"remaining_unattributed\": " + n(b.remaining) + "}, \"owners\": {";
    for (size_t i = 0; i < static_cast<size_t>(HostOwner::kCount); ++i) {
        o += std::string(i ? ", \"" : "\"") + kHostOwnerNames[i] + "\": " + n(s.owners[i]);
    }
    o += "}, \"commit_map\": ";
    if (s.have_commit_map) {
        o += "{\"arena_private\": " + n(s.arena_private) + ", \"arena_mapped\": " + n(s.arena_mapped) +
             ", \"other_private\": " + n(s.other_private) + ", \"other_mapped\": " + n(s.other_mapped) +
             ", \"image\": " + n(s.image) + ", \"other_private_resident\": " + n(s.other_private_resident) +
             ", \"private_by_reservation\": {";
        for (int i = 0; i < ProcessCommitMap::kSpanClasses; ++i) {
            const ProcessCommitMap::SpanClass& c = s.map.span_class[i];
            o += std::string(i ? ", \"" : "\"") + span_class_name(i) + "\": {\"allocs\": " + n(c.allocs) +
                 ", \"committed\": " + n(c.committed) + ", \"resident\": " + n(c.resident) + "}";
        }
        o += "}, \"top_private\": [";
        for (int i = 0; i < ProcessCommitMap::kTop && s.map.top_bytes[i] != 0; ++i) {
            o += std::string(i ? ", " : "") + "{\"base\": " + n(s.map.top_base[i]) + ", \"committed\": " +
                 n(s.map.top_bytes[i]) + ", \"reserved_span\": " + n(s.map.top_span[i]) + ", \"resident\": " +
                 n(s.map.top_resident[i]) + "}";
        }
        o += "], \"mapped_files\": " + n(s.map.mapped_files) + ", \"mapped_top\": [";
        for (int i = 0; i < ProcessCommitMap::kMapped && s.map.mapped_bytes[i] != 0; ++i) {
            o += std::string(i ? ", " : "") + "{\"file\": \"" + esc(s.map.mapped_name[i]) + "\", \"bytes\": " +
                 n(s.map.mapped_bytes[i]) + ", \"views\": " + n(s.map.mapped_views[i]) + "}";
        }
        o += "]}";
    } else {
        o += "null";
    }
    o += ", \"mimalloc\": ";
    if (s.mi.valid) {
        o += "{\"committed\": " + n(s.mi.committed) + ", \"peak_committed\": " + n(s.mi.peak_committed) +
             ", \"reserved\": " + n(s.mi.reserved) + ", \"peak_reserved\": " + n(s.mi.peak_reserved) +
             ", \"live_estimate\": " + n(s.mi.live_estimate) + ", \"purge_mode\": \"" + esc(s.mi.purge_mode) +
             "\", \"purge_transitions\": " + n(s.mi.purge_transitions) + ", \"reserved_line\": \"" +
             esc(s.mi.reserved_line) + "\", \"committed_line\": \"" + esc(s.mi.committed_line) + "\"}";
    } else {
        o += "null";
    }
    o += ", \"threads\": ";
    if (s.stacks.valid) {
        const uint32_t wasm_eq = effective_wasm_equivalent_threads(s.stacks);
        o += "{\"count\": " + n(s.stacks.threads) + ", \"wasm_equivalent\": " + n(wasm_eq) +
             ", \"guest\": " + n(s.stacks.guest_threads) + ", \"exe\": " + n(s.stacks.exe_threads) +
             ", \"native_only\": " + n(s.stacks.native_only_threads) +
             ", \"external_dll\": " + n(s.stacks.external_dll_threads) +
             ", \"stack_reserved\": " + n(s.stacks.reserved) +
             ", \"stack_committed\": " + n(s.stacks.committed) +
             ", \"largest_stack_reserved\": " + n(s.stacks.largest_reserved) + ", \"by_module\": {";
        const uint32_t mod_count =
            std::min<uint32_t>(s.stacks.top_module_count, static_cast<uint32_t>(kMaxThreadModules));
        for (uint32_t i = 0; i < mod_count; ++i) {
            if (i > 0) o += ", ";
            o += "\"" + esc(s.stacks.top_modules[i].name) + "\": " + n(s.stacks.top_modules[i].count);
        }
        o += "}}";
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
    o += ", \"heaps\": ";
    if (s.heaps.count != 0) {
        o += "{\"count\": " + n(s.heaps.count) + ", \"committed\": " + n(s.heaps.committed) +
             ", \"allocated\": " + n(s.heaps.allocated) + ", \"top\": [";
        for (int i = 0; i < ProcessHeaps::kTop && s.heaps.top_committed[i] != 0; ++i) {
            o += std::string(i ? ", " : "") + "{\"handle\": " + n(s.heaps.top_handle[i]) + ", \"committed\": " +
                 n(s.heaps.top_committed[i]) + ", \"allocated\": " + n(s.heaps.top_allocated[i]) + "}";
        }
        o += "]}";
    } else {
        o += "null";
    }
    o += ", \"counters\": {";
    for (size_t i = 0; i < static_cast<size_t>(HostCounter::kCount); ++i) {
        o += std::string(i ? ", \"" : "\"") + kHostCounterNames[i] + "\": " + n(s.counters[i]);
    }
    o += "}, \"sample_us\": " + n(s.cost_us) + "}";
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

// Thresholds for automatic mimalloc arena reclamation (`mi_collect(true)`) after a pipeline compile
// burst closes (#663 / #2622). A burst triggers reclamation when it compiled >= 2 pipelines concurrently
// or retained >= 32 MiB of private commit, rate-limited to at most once every 2000 ms so single small
// compiles never thrash the allocator.
inline constexpr uint64_t kCompileBurstCollectMinInFlight = 2;
inline constexpr uint64_t kCompileBurstCollectMinRetainedBytes = uint64_t{32} << 20;  // 32 MiB
inline constexpr uint64_t kCompileBurstCollectCooldownMs = 2000;

// Periodic high-water pressure reclamation threshold & cooldown (host_memory_sample_periodic).
inline constexpr uint64_t kPeriodicCollectPrivateThresholdBytes = uint64_t{6} << 30;  // 6 GiB
inline constexpr uint64_t kPeriodicCollectCooldownMs = 15000;

inline bool should_collect_after_compile_burst(uint64_t burst_max_active,
                                               uint64_t burst_retained_bytes,
                                               uint64_t now_ms,
                                               uint64_t last_collect_ms,
                                               bool have_last_collect,
                                               uint64_t cooldown_ms = kCompileBurstCollectCooldownMs) {
    const bool significant =
        burst_max_active >= kCompileBurstCollectMinInFlight ||
        burst_retained_bytes >= kCompileBurstCollectMinRetainedBytes;
    if (!significant) return false;
    if (have_last_collect && (now_ms < last_collect_ms || (now_ms - last_collect_ms) < cooldown_ms)) {
        return false;
    }
    return true;
}

inline bool should_collect_on_periodic_pressure(uint64_t private_bytes,
                                                uint64_t now_ms,
                                                uint64_t last_collect_ms,
                                                bool have_last_collect,
                                                uint64_t threshold_bytes = kPeriodicCollectPrivateThresholdBytes,
                                                uint64_t cooldown_ms = kPeriodicCollectCooldownMs) {
    if (private_bytes < threshold_bytes) return false;
    if (have_last_collect && (now_ms < last_collect_ms || (now_ms - last_collect_ms) < cooldown_ms)) {
        return false;
    }
    return true;
}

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
        prev_max_retained_delta_ = max_retained_delta_;
        last_burst_base_ = base_;
        last_burst_max_active_ = burst_max_active_;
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
    // Records an automatic allocator reclamation triggered when burst `burst_id` closed. When `have_post_priv`
    // is true, updates `collect_reclaimed_bytes` and refreshes the closed burst's retained delta from the
    // post-collect private commit (if no newer burst has closed in the meantime).
    void note_collect(uint64_t burst_id, bool have_post_priv, uint64_t pre_collect_private,
                      uint64_t post_collect_private) {
        ++collect_count_;
        if (!have_post_priv) return;
        const uint64_t reclaimed =
            pre_collect_private > post_collect_private ? pre_collect_private - post_collect_private : 0;
        collect_reclaimed_bytes_ += reclaimed;
        if (bursts_ != burst_id) return;
        const uint64_t post_retained =
            post_collect_private > last_burst_base_ ? post_collect_private - last_burst_base_ : 0;
        if (sum_retained_delta_ >= last_retained_delta_) {
            sum_retained_delta_ -= last_retained_delta_;
        } else {
            sum_retained_delta_ = 0;
        }
        sum_retained_delta_ += post_retained;
        last_retained_delta_ = post_retained;
        max_retained_delta_ = std::max(prev_max_retained_delta_, post_retained);
    }
    bool is_open() const { return open_; }
    uint64_t bursts() const { return bursts_; }
    uint64_t max_peak_delta() const { return max_peak_delta_; }
    uint64_t max_retained_delta() const { return max_retained_delta_; }
    uint64_t sum_retained_delta() const { return sum_retained_delta_; }
    uint64_t last_retained_delta() const { return last_retained_delta_; }
    uint64_t last_burst_max_active() const { return last_burst_max_active_; }
    uint64_t collect_count() const { return collect_count_; }
    uint64_t collect_reclaimed_bytes() const { return collect_reclaimed_bytes_; }

    std::string json() const {
        auto n = [](uint64_t v) { return std::to_string(v); };
        return "{\"bursts\": " + n(bursts_) + ", \"open\": " + (open_ ? "true" : "false") +
               ", \"total_ms\": " + n(total_ms_) + ", \"max_in_flight\": " + n(max_active_) +
               ", \"max_peak_delta\": " + n(max_peak_delta_) + ", \"max_burst_ms\": " + n(max_burst_ms_) +
               ", \"max_burst_base_private\": " + n(max_burst_base_) + ", \"sum_peak_delta\": " + n(sum_peak_delta_) +
               ", \"max_retained_delta\": " + n(max_retained_delta_) +
               ", \"sum_retained_delta\": " + n(sum_retained_delta_) + ", \"last_peak_delta\": " + n(last_peak_delta_) +
               ", \"last_retained_delta\": " + n(last_retained_delta_) +
               ", \"collect_count\": " + n(collect_count_) +
               ", \"collect_reclaimed_bytes\": " + n(collect_reclaimed_bytes_) + "}";
    }

private:
    bool open_ = false;
    uint64_t base_ = 0, peak_ = 0, start_ms_ = 0, burst_max_active_ = 0;
    uint64_t bursts_ = 0, total_ms_ = 0, max_active_ = 0;
    uint64_t max_peak_delta_ = 0, max_burst_ms_ = 0, max_burst_base_ = 0, sum_peak_delta_ = 0;
    uint64_t max_retained_delta_ = 0, sum_retained_delta_ = 0, last_peak_delta_ = 0, last_retained_delta_ = 0;
    uint64_t last_burst_base_ = 0, last_burst_max_active_ = 0, prev_max_retained_delta_ = 0;
    uint64_t collect_count_ = 0, collect_reclaimed_bytes_ = 0;
};

// The "host_memory" object of the boot report: the sample at the highest private commit, the sample at the
// end, and the compile footprint.
inline std::string host_memory_report_json(const HostMemoryPeak& peak, const HostMemorySample& end,
                                           const CompileFootprint& compile) {
    return "{\"peak\": " + (peak.have() ? host_memory_sample_json(peak.peak()) : std::string("null")) +
           ", \"end\": " + host_memory_sample_json(end) + ", \"compile\": " + compile.json() + "}";
}

}  // namespace playgta6::os

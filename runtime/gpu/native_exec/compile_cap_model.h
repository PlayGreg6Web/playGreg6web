// Native executor: how many compiles may run at once (#663, #2419). Every pack shader a worker materializes and every
// async pipeline (DXC + the D3D12 driver on Dawn's worker threads) is a "compile"; the title creates hundreds ahead of use
// and a cold-cache boot measured ~+9 GiB private over a warm one, 866 compiles in flight at the peak. The browser budget
// is `kBrowserCompileBudget` (the parity guard's burst limit), so the default cap is at most that on every host, lower on
// small RAM, and `--compile-concurrency` / PG6_COMPILE_CONCURRENCY change it (0 = not bounded, for native-only experiments).
// One counter covers the running shader jobs, the title's async pipelines, the replay / prewarm builders and the
// synchronous creations; a creation that would start past the cap is deferred (not dropped) and built as slots free up.
// A compile a draw needs now is the one exception, so the bound is the cap plus what one frame's wait budget forces.
// Pure logic, no GPU.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace playgta6::gpu::native_exec {

constexpr uint64_t kCompileCapGiB = uint64_t{1} << 30;
constexpr uint32_t kCompileCapMax = 64;

// Where the cap came from (boot report).
enum class CompileCapSource : uint32_t { Ram, Env, Flag, Unknown };  // 32-bit: CompileCap has no padding bytes to copy

inline const char* compile_cap_source_name(CompileCapSource s) noexcept {
    switch (s) {
        case CompileCapSource::Ram: return "ram";
        case CompileCapSource::Env: return "env";
        case CompileCapSource::Flag: return "flag";
        case CompileCapSource::Unknown: return "unknown_ram";
    }
    return "?";
}

// Concurrent compiles the browser takes (tools/browser_parity_guard.py: more than 8 in flight is a warning).
constexpr uint32_t kBrowserCompileBudget = 8;

// Default cap for `total_ram_bytes` of physical memory: <= 16 GiB -> 4, <= 32 GiB -> 6, more -> the browser budget (8).
// Unknown RAM (0) -> 4. Never above the browser budget.
inline uint32_t compile_cap_for_ram(uint64_t total_ram_bytes) noexcept {
    if (total_ram_bytes == 0) return 4;
    if (total_ram_bytes <= 16 * kCompileCapGiB) return 4;
    if (total_ram_bytes <= 32 * kCompileCapGiB) return 6;
    return kBrowserCompileBudget;
}

// "N" -> N (0 = not bounded, clamped to kCompileCapMax). False (out untouched) on anything else.
inline bool parse_compile_cap(const char* s, uint32_t* out) noexcept {
    if (!s || !*s || s[0] == '-') return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') return false;
    *out = v > kCompileCapMax ? kCompileCapMax : static_cast<uint32_t>(v);
    return true;
}

struct CompileCap {
    uint32_t cap = 0;  // 0 = not bounded
    CompileCapSource source = CompileCapSource::Ram;
};

// `flag` (--compile-concurrency; -1 = not given) wins over `env` (PG6_COMPILE_CONCURRENCY; ignored when it
// does not parse), which wins over the RAM default.
inline CompileCap resolve_compile_cap(int64_t flag, const char* env, uint64_t total_ram_bytes) noexcept {
    CompileCap c;
    if (flag >= 0) {
        c.cap = flag > kCompileCapMax ? kCompileCapMax : static_cast<uint32_t>(flag);
        c.source = CompileCapSource::Flag;
        return c;
    }
    uint32_t v = 0;
    if (parse_compile_cap(env, &v)) {
        c.cap = v;
        c.source = CompileCapSource::Env;
        return c;
    }
    c.cap = compile_cap_for_ram(total_ram_bytes);
    c.source = total_ram_bytes ? CompileCapSource::Ram : CompileCapSource::Unknown;
    return c;
}

// Builder threads for a requested count under `cap` (0 = not bounded).
inline uint32_t clamp_to_compile_cap(uint32_t requested, uint32_t cap) noexcept {
    return cap && requested > cap ? cap : requested;
}

// ---- Memory budget (#2708) ----
// The count cap does not bound memory: Tint (inside Dawn) peaks at ~200x the WGSL it is handed, so eight 3 MB modules
// at once are ~3 GiB while eight small ones are nothing. A shader-module compile reserves its estimated peak
// (`tint_peak_estimate`) from a bytes budget before it starts and gives it back when Dawn returns; one that does not fit
// waits for the running ones. Measured with tests/bench_tint_module_memory.cpp on pack modules (prebuilt Dawn, D3D12,
// WGSL after strip_wgsl_indent, one module per process): peak private commit over the process 205 +- 8 x the WGSL bytes
// from 0.5 MB to 5.4 MB (3.1 MB pack text = 1.45 MB handed to Dawn: +282 MB; 9.8 MB = 5.4 MB: +927 MB), the same per
// module with 2 / 4 / 8 compiling at once; a third of the peak stays resident (the module's Tint program).
constexpr uint64_t kTintPeakBytesPerWgslByte = 220;  // measured 212 at the most, a little margin

// The most one module's Tint run is expected to add to private commit; `wgsl_bytes` is the text handed to Dawn.
inline uint64_t tint_peak_estimate(uint64_t wgsl_bytes) noexcept {
    return wgsl_bytes > ~uint64_t{0} / kTintPeakBytesPerWgslByte ? ~uint64_t{0} : wgsl_bytes * kTintPeakBytesPerWgslByte;
}

// Compile-time memory the budget allows: what is left under the browser's private-RAM ceiling
// (BrowserParityLimits::kMaxHostPrivateBytes, 12 GiB), kept within [min, max]. The floor keeps a loaded host moving (a
// module is admitted alone whatever it costs, see CompileBudget), the ceiling stops an idle host from compiling a whole
// pack's worth at once.
constexpr uint64_t kBrowserPrivateBytes = uint64_t{12} << 30;
constexpr uint64_t kCompileBudgetMinBytes = uint64_t{512} << 20;
constexpr uint64_t kCompileBudgetMaxBytes = uint64_t{2} << 30;
constexpr uint64_t kCompileBudgetUnbounded = ~uint64_t{0};

// PG6_COMPILE_BUDGET_MB: N = a fixed budget of N MiB, 0 = not bounded; unset or unparsable = the headroom rule.
struct CompileBudgetPolicy {
    bool fixed = false;
    uint64_t fixed_bytes = 0;  // kCompileBudgetUnbounded when 0 MiB was given
};

inline CompileBudgetPolicy resolve_compile_budget(const char* env_mb) noexcept {
    CompileBudgetPolicy p;
    if (!env_mb || !*env_mb || env_mb[0] == '-') return p;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(env_mb, &end, 10);
    if (end == env_mb || *end != '\0') return p;
    p.fixed = true;
    p.fixed_bytes = v == 0 || v > (kCompileBudgetUnbounded >> 20) ? kCompileBudgetUnbounded : static_cast<uint64_t>(v) << 20;
    return p;
}

// The budget now, given the process's private commit.
inline uint64_t compile_budget_bytes(const CompileBudgetPolicy& p, uint64_t host_private_bytes) noexcept {
    if (p.fixed) return p.fixed_bytes;
    const uint64_t headroom = host_private_bytes >= kBrowserPrivateBytes ? 0 : kBrowserPrivateBytes - host_private_bytes;
    return headroom < kCompileBudgetMinBytes ? kCompileBudgetMinBytes
                                             : headroom > kCompileBudgetMaxBytes ? kCompileBudgetMaxBytes : headroom;
}

// Estimated Tint memory of the module compiles running now. A compile that does not fit waits, except that one always
// starts when nothing is reserved (a module larger than the whole budget still runs, alone), so the budget bounds the
// burst and never deadlocks. Like the CompileGate it is process-wide: a late release must find it alive.
class CompileBudget {
public:
    // A background compile (a shader worker): admitted only while `bytes` fits `budget`, or alone.
    bool try_reserve(uint64_t bytes, uint64_t budget) noexcept {
        uint64_t cur = reserved_.load(std::memory_order_relaxed);
        do {
            if (cur != 0 && (bytes > budget || cur > budget - bytes)) return false;
        } while (!reserved_.compare_exchange_weak(cur, cur + bytes, std::memory_order_relaxed));
        note_peak(cur + bytes);
        return true;
    }
    // A compile that is needed now (the executor thread's) starts regardless; it still counts for the others.
    void reserve_forced(uint64_t bytes) noexcept { note_peak(reserved_.fetch_add(bytes, std::memory_order_relaxed) + bytes); }
    void release(uint64_t bytes) noexcept { reserved_.fetch_sub(bytes, std::memory_order_relaxed); }
    // A new executor: the high-water mark starts over (late releases of a torn-down one still balance the count).
    void clear_peak() noexcept { peak_.store(reserved_.load(std::memory_order_relaxed), std::memory_order_relaxed); }
    uint64_t reserved() const noexcept { return reserved_.load(std::memory_order_relaxed); }
    uint64_t peak() const noexcept { return peak_.load(std::memory_order_relaxed); }

private:
    void note_peak(uint64_t n) noexcept {
        uint64_t m = peak_.load(std::memory_order_relaxed);
        while (n > m && !peak_.compare_exchange_weak(m, n, std::memory_order_relaxed)) {
        }
    }

    std::atomic<uint64_t> reserved_{0};
    std::atomic<uint64_t> peak_{0};
};

// Compiles running against the cap. `full()` is what the creation path asks before it starts another background
// compile; a compile that is needed now (a draw waits on it) starts regardless.
class CompileGate {
public:
    void configure(uint32_t cap) noexcept { cap_.store(cap, std::memory_order_relaxed); }
    uint32_t cap() const noexcept { return cap_.load(std::memory_order_relaxed); }
    bool full() const noexcept {
        const uint32_t c = cap();
        return c && inflight_.load(std::memory_order_relaxed) >= static_cast<int64_t>(c);
    }
    // A compile starts regardless of the cap (the title needs it now, or the builder holds a slot of its own).
    void begin() noexcept { note_max(inflight_.fetch_add(1, std::memory_order_relaxed) + 1); }
    // A background compile starts only while a slot is free (several builders race for the last one).
    bool try_begin() noexcept {
        const uint32_t c = cap();
        int64_t n = inflight_.load(std::memory_order_relaxed);
        do {
            if (c && n >= static_cast<int64_t>(c)) return false;
        } while (!inflight_.compare_exchange_weak(n, n + 1, std::memory_order_relaxed));
        note_max(n + 1);
        return true;
    }
    void end() noexcept {
        inflight_.fetch_sub(1, std::memory_order_relaxed);
        ended_.fetch_add(1, std::memory_order_relaxed);
    }
    // The device the compiles belonged to is gone: their completions never arrive (one that does lands as a
    // harmless negative count).
    void reset() noexcept { inflight_.store(0, std::memory_order_relaxed); }
    // A new executor: counts and the high-water mark start over (the cap stays).
    void clear() noexcept {
        inflight_.store(0, std::memory_order_relaxed);
        max_.store(0, std::memory_order_relaxed);
        ended_.store(0, std::memory_order_relaxed);
    }
    int64_t inflight() const noexcept { return inflight_.load(std::memory_order_relaxed); }
    // Compiles finished so far: a cheap "a slot may have opened" check.
    uint64_t ended() const noexcept { return ended_.load(std::memory_order_relaxed); }
    int64_t max_inflight() const noexcept { return max_.load(std::memory_order_relaxed); }

private:
    void note_max(int64_t n) noexcept {
        int64_t m = max_.load(std::memory_order_relaxed);
        while (n > m && !max_.compare_exchange_weak(m, n, std::memory_order_relaxed)) {
        }
    }

    std::atomic<uint32_t> cap_{0};
    std::atomic<int64_t> inflight_{0};
    std::atomic<int64_t> max_{0};
    std::atomic<uint64_t> ended_{0};
};

// Dawn's default AsyncWorkerThreadPool has 2 worker threads:
//   - >= 512 KiB ("giant") DXC compiles are capped at 1 in flight (`kMaxGiantCompilesInflight`)
//     while any hot < 512 KiB pipeline is waiting, so Dawn's 2nd worker thread stays free for
//     hot sub-giant shaders and fast/blob-cached pipelines (#3380).
//   - When zero hot < 512 KiB pipelines are waiting, let Dawn's 2nd worker thread help drain
//     queued >= 512 KiB deferred-lighting shaders (`kMaxGiantCompilesWhenIdle`) instead of
//     sitting idle (#3380).
constexpr uint32_t kMaxHugeCompilesInflight = 2u;
constexpr uint32_t kMaxGiantCompilesInflight = 1u;
constexpr uint32_t kMaxGiantCompilesWhenIdle = 2u;
constexpr uint32_t kMaxScaledHeavyCompiles = 4u;
inline constexpr uint32_t effective_giant_compile_cap(bool has_hot_sub_giant) noexcept {
    return has_hot_sub_giant ? kMaxGiantCompilesInflight : kMaxGiantCompilesWhenIdle;
}

// Scales hot giant (>= 512 KiB) DXC concurrency with `gate_cap` (compile_cap) when no hot
// sub-giant pipelines are waiting, reserving at least 2 gate slots for shader-module workers and
// newly arriving small shaders so demanded lighting/volumetric compute shaders drain rapidly
// without causing compile_slot_timeouts or exceeding host RAM (#3380).
inline constexpr uint32_t effective_giant_compile_cap_for_gate(bool has_hot_sub_giant, uint32_t gate_cap) noexcept {
    if (has_hot_sub_giant) return kMaxGiantCompilesInflight;
    if (gate_cap == 0u || gate_cap <= 4u) return kMaxGiantCompilesWhenIdle;
    const uint32_t scaled = gate_cap - 2u;
    return scaled > kMaxScaledHeavyCompiles
               ? kMaxScaledHeavyCompiles
               : (scaled < kMaxGiantCompilesWhenIdle ? kMaxGiantCompilesWhenIdle : scaled);
}

// Scales hot huge (>= 128 KiB) DXC concurrency with `gate_cap` when no hot small (< 128 KiB)
// pipelines are waiting; cold huge pipelines remain capped at 1.
inline constexpr uint32_t effective_huge_compile_cap_for_gate(bool want_hot, bool has_hot_small,
                                                              uint32_t gate_cap) noexcept {
    if (!want_hot) return 1u;
    if (has_hot_small || gate_cap == 0u || gate_cap <= 4u) return kMaxHugeCompilesInflight;
    const uint32_t scaled = gate_cap - 2u;
    return scaled > kMaxScaledHeavyCompiles
               ? kMaxScaledHeavyCompiles
               : (scaled < kMaxHugeCompilesInflight ? kMaxHugeCompilesInflight : scaled);
}

}  // namespace playgta6::gpu::native_exec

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
//     while any hot < 512 KiB pipeline is deferred (ready, queued, or pending), so Dawn's 2nd
//     worker thread stays free for hot sub-giant shaders and fast/blob-cached pipelines (#3380).
//   - When zero hot < 512 KiB pipelines are waiting, let Dawn's 2nd worker thread help drain
//     queued >= 512 KiB deferred-lighting shaders (`kMaxGiantCompilesWhenIdle` = 2) instead of
//     sitting idle, NEVER > 2 because queueing 3-4 giants into a 2-thread FIFO adds 0 parallelism
//     while causing FIFO head-of-line starvation and 40 GiB DXC host-RAM spikes (#3380).
constexpr uint32_t kMaxHugeCompilesInflight = 2u;
constexpr uint32_t kMaxGiantCompilesInflight = 1u;
constexpr uint32_t kMaxGiantCompilesWhenIdle = 2u;
constexpr uint32_t kMaxHotAsyncPipelinesInflight = 4u;
constexpr uint32_t kMaxColdAsyncPipelinesInflight = 2u;
constexpr uint32_t kMaxWarmColdAsyncPipelinesInflight = 3u;
inline constexpr uint32_t effective_giant_compile_cap(bool has_hot_sub_giant) noexcept {
    return has_hot_sub_giant ? kMaxGiantCompilesInflight : kMaxGiantCompilesWhenIdle;
}

// Bounds concurrent hot giant (>= 512 KiB) DXC compiles to Dawn's 2-thread AsyncWorkerThreadPool:
// 1 while any hot < 512 KiB pipeline is waiting (or on tiny gate_cap <= 2), at most 2 when idle.
inline constexpr uint32_t effective_giant_compile_cap_for_gate(bool has_hot_sub_giant, uint32_t gate_cap) noexcept {
    if (has_hot_sub_giant) return kMaxGiantCompilesInflight;
    if (gate_cap > 0u && gate_cap <= 2u) return kMaxGiantCompilesInflight;
    return kMaxGiantCompilesWhenIdle;
}

// Bounds concurrent huge (>= 128 KiB) DXC compiles to Dawn's 2-thread AsyncWorkerThreadPool:
// cold huge pipelines stay at 1; hot huge pipelines stay at 1 while any hot < 128 KiB pipeline
// is waiting (keeping Dawn's 2nd worker thread open for fast G-buffer/mesh/compute shaders), and
// expand to 2 when no hot < 128 KiB pipeline is waiting (unless gate_cap <= 2).
inline constexpr uint32_t effective_huge_compile_cap_for_gate(bool want_hot, bool has_hot_small,
                                                              uint32_t gate_cap) noexcept {
    if (!want_hot) return 1u;
    if (has_hot_small) return 1u;
    if (gate_cap > 0u && gate_cap <= 2u) return 1u;
    return kMaxHugeCompilesInflight;
}

// Maximum concurrent async pipelines submitted into Dawn's 2-thread pool for a given `gate_cap`
// and `shader_worker_threads`. Reserves `min(shader_worker_threads, gate_cap / 2)` slots inside
// `CompileGate` for Tint shader-module workers so they never stall on `compile_slot_timeouts`,
// and caps cold pipeline depth at 2 so Dawn's FIFO stays shallow and never starves newly-hot
// shaders (#3380). Returns 0 when `gate_cap == 0` (unbounded).
inline constexpr uint32_t effective_async_pipeline_cap(uint32_t gate_cap, uint32_t shader_worker_threads,
                                                       bool want_hot) noexcept {
    if (gate_cap == 0u) return 0u;
    const uint32_t half_gate = gate_cap / 2u;
    const uint32_t shader_reserve = shader_worker_threads < half_gate ? shader_worker_threads : half_gate;
    const uint32_t avail = gate_cap > shader_reserve ? (gate_cap - shader_reserve) : 1u;
    const uint32_t limit = want_hot ? kMaxHotAsyncPipelinesInflight : kMaxColdAsyncPipelinesInflight;
    return avail < limit ? avail : limit;
}

// Warm-cache variant: when Dawn's blob cache is warm (>= 85% hits), cold prewarm may keep up to
// `kMaxWarmColdAsyncPipelinesInflight` (3) pipelines in flight (clamped to `avail`, preserving
// shader-worker headroom inside `CompileGate`) so Dawn's 2 worker threads never sit idle between
// fast blob-cache loads while draining reached heavy/giant shaders during loading.
inline constexpr uint32_t effective_async_pipeline_cap_for_cache(uint32_t gate_cap, uint32_t shader_worker_threads,
                                                                 bool want_hot, bool warm_cache) noexcept {
    if (want_hot || !warm_cache) return effective_async_pipeline_cap(gate_cap, shader_worker_threads, want_hot);
    if (gate_cap == 0u) return 0u;
    const uint32_t half_gate = gate_cap / 2u;
    const uint32_t shader_reserve = shader_worker_threads < half_gate ? shader_worker_threads : half_gate;
    const uint32_t avail = gate_cap > shader_reserve ? (gate_cap - shader_reserve) : 1u;
    return avail < kMaxWarmColdAsyncPipelinesInflight ? avail : kMaxWarmColdAsyncPipelinesInflight;
}

// Three-tier priority ordering for hot deferred pipelines / shader-worker kicks:
//   Tier 0 (< huge_bytes, < 128 KiB): shortest-job-first (fast shaders clear in milliseconds).
//   Tier 1 (huge_bytes..giant_bytes, 128..512 KiB G-buffer/mesh): highest hot_hits first, then shortest.
//   Tier 2 (>= giant_bytes, >= 512 KiB lighting/volumetrics): highest hot_hits first, then shortest.
inline constexpr int deferred_size_tier(uint64_t bytes, uint64_t huge_bytes, uint64_t giant_bytes) noexcept {
    if (bytes < huge_bytes) return 0;
    if (bytes < giant_bytes) return 1;
    return 2;
}

inline constexpr bool deferred_hot_precedes(uint64_t a_bytes, uint32_t a_hits, uint64_t b_bytes, uint32_t b_hits,
                                            uint64_t huge_bytes, uint64_t giant_bytes) noexcept {
    const int ta = deferred_size_tier(a_bytes, huge_bytes, giant_bytes);
    const int tb = deferred_size_tier(b_bytes, huge_bytes, giant_bytes);
    if (ta != tb) return ta < tb;
    if (ta > 0 && a_hits != b_hits) return a_hits > b_hits;
    return a_bytes < b_bytes;
}

// Cold >= 256 KiB prewarmed pipelines may drain strictly 1-at-a-time when zero hot deferred
// pipelines are waiting, keeping Dawn's 2nd worker thread open and bounding DXC/Tint RAM.
constexpr uint32_t kMaxColdHeavyShadersPrepared = 1u;

inline constexpr bool cold_heavy_pipeline_allowed(bool hot_fast_remaining, bool hot_heavy_remaining) noexcept {
    return !hot_fast_remaining && !hot_heavy_remaining;
}

// Cold prewarm priority: largest >= cold_defer_huge_bytes first (at most 1 admitted by giant/huge
// caps, so giant RT/lighting compute shaders start compiling first during loading without blocking
// Dawn's 2nd thread), followed by < cold_defer_huge_bytes shortest-first.
inline constexpr bool deferred_cold_precedes(uint64_t a_bytes, uint64_t b_bytes,
                                             uint64_t cold_defer_huge_bytes) noexcept {
    const bool a_heavy = a_bytes >= cold_defer_huge_bytes;
    const bool b_heavy = b_bytes >= cold_defer_huge_bytes;
    if (a_heavy != b_heavy) return a_heavy;
    if (a_heavy) return a_bytes > b_bytes;
    return a_bytes < b_bytes;
}

// Fast-sync threshold when a huge (>= 128 KiB) DXC compile occupies Dawn's async worker pool:
// - Tiny (<= 16 KiB) shaders (startup/UI/blit) and synthetic helpers always bypass Dawn's FIFO so
//   startup never stalls 45s behind cold giant prewarm compiles.
// - Hot <= 64 KiB shaders bypass Dawn's FIFO up to the caller's 500 ms/frame `pipe_budget` cap.
// - Cold > 16 KiB and any > 64 KiB shaders stay strictly async so Frame 1 never trips the 30s watchdog.
inline constexpr uint64_t kFastSyncColdTinyBytes = 24u * 1024u;
inline constexpr uint64_t kFastSyncWhenHugeBytes = 64u * 1024u;

inline constexpr bool should_fast_sync_for_state(bool synthetic, bool hot, uint64_t total_bytes,
                                                 uint64_t huge_bytes, uint32_t huge_inflight,
                                                 int64_t gate_inflight, uint32_t gate_cap) noexcept {
    if (synthetic) {
        const int64_t half_cap = static_cast<int64_t>(gate_cap) / 2;
        const int64_t thresh = half_cap > 2 ? half_cap : 2;
        return huge_inflight > 0u || gate_inflight >= thresh;
    }
    if (huge_inflight == 0u || total_bytes >= huge_bytes) return false;
    if (total_bytes <= kFastSyncColdTinyBytes) return true;
    return hot && total_bytes <= kFastSyncWhenHugeBytes;
}

// True when background pipeline prewarm may submit another pipeline without oversubscribing the
// compile gate (replaces strict `compile_pending == 0` which starved prewarm for 415 s whenever a
// single giant shader was compiling).
inline constexpr bool prewarm_has_compile_headroom(int64_t gate_inflight, uint32_t gate_cap,
                                                   int64_t compile_pending) noexcept {
    const int64_t limit = gate_cap > 0u ? static_cast<int64_t>(gate_cap) : static_cast<int64_t>(kBrowserCompileBudget);
    return gate_inflight < limit && compile_pending < limit;
}

// Backlog-aware prewarm headroom: queued shader-worker jobs (counted in `compile_pending` but not
// occupying a `CompileGate` slot) must not stall prewarm whenever `cold_pipe_cap + shader_backlog`
// equals `gate_cap`; prewarm still yields immediately once active compiles (`gate_inflight`) reach
// the compile cap.
inline constexpr bool prewarm_has_compile_headroom_with_backlog(int64_t gate_inflight, uint32_t gate_cap,
                                                                int64_t compile_pending,
                                                                int64_t allowed_shader_backlog) noexcept {
    const int64_t limit = gate_cap > 0u ? static_cast<int64_t>(gate_cap) : static_cast<int64_t>(kBrowserCompileBudget);
    const int64_t pending_limit = limit + (allowed_shader_backlog > 0 ? allowed_shader_backlog : 0);
    return gate_inflight < limit && compile_pending < pending_limit;
}

// Per-pipeline WaitAny slice in await_pipe(): first wait allows up to 150 ms (or full allowance
// for fullscreen / lone compiles) so blob-cache hits and fast compiles finish with zero skips;
// once a compiling pipeline has already timed out a wait (proving a multi-second cold DXC compile),
// subsequent draws/dispatches poll non-blockingly (0 ns normal, <= 5 ms fullscreen) instead of
// re-burning 150 ms every frame while it compiles in the background.
inline constexpr uint64_t kAsyncPipeFirstWaitMaxNs = 150ull * 1000000ull;
inline constexpr uint64_t kAsyncPipeBackoffFullscreenNs = 5ull * 1000000ull;

inline constexpr uint64_t effective_async_pipe_wait_ns(uint64_t allowance_ns, bool fullscreen, bool others_waiting,
                                                       uint32_t prior_timeouts) noexcept {
    if (allowance_ns == 0u || allowance_ns == ~uint64_t{0}) return allowance_ns;
    if (prior_timeouts > 0u) {
        if (!fullscreen) return 0u;
        return allowance_ns < kAsyncPipeBackoffFullscreenNs ? allowance_ns : kAsyncPipeBackoffFullscreenNs;
    }
    if (fullscreen || !others_waiting) return allowance_ns;
    return allowance_ns < kAsyncPipeFirstWaitMaxNs ? allowance_ns : kAsyncPipeFirstWaitMaxNs;
}

// ---- Wave 12: Decoupled Warm/Small Fast-Lane vs. Cold-Giant DXC Lane ----
// Cold >500 KiB DXC misses (and unverified >=256 KiB heavy compiles) MUST NEVER starve warm-cache
// hits or small (<256 KiB) pipelines. Dawn's AsyncWorkerThreadPool has 2 worker threads:
//   - Cold/unverified heavy/giant lane: capped at 1 in-flight (`kMaxColdHeavyLaneInflight = 1`)
//     so Dawn's 2nd worker thread ALWAYS stays free for warm/small async pipelines, and gated
//     below `cold_giant_gate_ceiling(gate_cap)` so reserved fast-lane slots stay open.
//   - Warm/small fast-lane pool: reserved slots (`effective_fast_lane_cap_for_gate`) that cold
//     giants can NEVER occupy, allowing <256 KiB pipelines and verified-warm pipelines of any
//     size to drain even when cold giants + shader workers have filled the main `CompileGate`.
inline constexpr uint64_t kFastLaneSmallBytes = 256u * 1024u;
inline constexpr uint64_t kFastLanePrioritySmallBytes = 64u * 1024u;
inline constexpr uint64_t kFastLaneGiantBytes = 512u * 1024u;
inline constexpr uint32_t kMaxColdHeavyLaneInflight = 1u;
inline constexpr uint32_t kFastLaneReservedSlots = 2u;
inline constexpr uint32_t kFastLaneMaxInflight = 4u;

// Strict hard total cap across all concurrent compiles (`g_gate.inflight()`):
// `gate_cap + kFastLaneReservedSlots` (e.g. 6 + 2 = 8 = browser guard limit on 32 GiB RAM).
// Returns 0 when `gate_cap == 0` (explicitly unbounded).
inline constexpr uint32_t hard_compile_gate_limit(uint32_t gate_cap) noexcept {
    return gate_cap == 0u ? 0u : (gate_cap + kFastLaneReservedSlots);
}

inline constexpr bool compile_gate_hard_allows_launch(int64_t gate_inflight, uint32_t gate_cap) noexcept {
    const uint32_t hard_cap = hard_compile_gate_limit(gate_cap);
    return hard_cap == 0u || gate_inflight < static_cast<int64_t>(hard_cap);
}

inline constexpr bool is_fast_lane_pipeline(uint64_t total_bytes, bool warm_cache, bool verified_warm) noexcept {
    if (total_bytes < kFastLaneSmallBytes) return true;
    // >= 512 KiB giants always serialize via the cold-heavy lane, never fast-lane.
    if (total_bytes >= kFastLaneGiantBytes) return false;
    return warm_cache && verified_warm;
}

inline constexpr bool is_cold_heavy_pipeline(uint64_t total_bytes, bool warm_cache, bool verified_warm,
                                             uint64_t cold_defer_huge_bytes, uint64_t giant_bytes) noexcept {
    // Blob-cache-warm verified shaders (including >= 512 KiB RTGI compute shaders) load from
    // Dawn's blob cache instead of invoking cold DXC, so do not throttle them on the 1-slot
    // cold-heavy lane; cold/unverified >= threshold DXC compiles remain strictly serialized.
    if (warm_cache && verified_warm) return false;
    const uint64_t threshold = cold_defer_huge_bytes < giant_bytes ? cold_defer_huge_bytes : giant_bytes;
    return total_bytes >= threshold;
}

inline constexpr uint32_t effective_fast_lane_cap(uint32_t gate_cap) noexcept {
    if (gate_cap == 0u) return 0u;
    if (gate_cap <= 2u) return 2u;
    if (gate_cap <= 4u) return 3u;
    return kFastLaneMaxInflight;
}

inline constexpr uint32_t effective_fast_lane_cap_for_gate(int64_t gate_inflight, uint32_t gate_cap) noexcept {
    if (gate_cap == 0u) return 0u;
    const uint32_t base = effective_fast_lane_cap(gate_cap);
    if (gate_inflight >= static_cast<int64_t>(gate_cap)) {
        return kFastLaneReservedSlots < base ? kFastLaneReservedSlots : base;
    }
    return base;
}

inline constexpr uint32_t cold_giant_gate_ceiling(uint32_t gate_cap) noexcept {
    if (gate_cap == 0u) return 0u;
    const uint32_t reserve = gate_cap < 4u ? 1u : kFastLaneReservedSlots;
    return gate_cap > reserve ? (gate_cap - reserve) : 1u;
}

inline constexpr bool prewarm_has_compile_headroom_decoupled(int64_t gate_inflight, uint32_t gate_cap,
                                                             int64_t compile_pending,
                                                             int64_t allowed_shader_backlog,
                                                             uint32_t cold_heavy_inflight) noexcept {
    const int64_t base_limit =
        gate_cap > 0u ? static_cast<int64_t>(gate_cap) : static_cast<int64_t>(kBrowserCompileBudget);
    const int64_t ceiling = gate_cap > 0u ? static_cast<int64_t>(cold_giant_gate_ceiling(gate_cap))
                                          : static_cast<int64_t>(kBrowserCompileBudget);
    if (cold_heavy_inflight >= kMaxColdHeavyLaneInflight && gate_inflight >= ceiling) return false;
    const int64_t pending_limit = base_limit + (allowed_shader_backlog > 0 ? allowed_shader_backlog : 0);
    return gate_inflight < base_limit && compile_pending < pending_limit;
}

inline constexpr bool compile_slots_busy_decoupled(uint64_t bytes, bool warm_cache, bool verified_warm,
                                                   int64_t gate_inflight, uint32_t gate_cap,
                                                   uint32_t fast_lane_inflight, uint32_t cold_heavy_inflight,
                                                   uint32_t async_pipe_cap, uint32_t async_inflight,
                                                   uint32_t giant_inflight, uint32_t giant_cap,
                                                   uint32_t huge_inflight, uint32_t huge_cap,
                                                   uint64_t huge_bytes, uint64_t cold_defer_huge_bytes,
                                                   uint64_t giant_bytes) noexcept {
    // Hard total in-flight guard (`gate_cap + kFastLaneReservedSlots`, e.g. 8 for cap=6):
    // NEVER admit another async pipeline once total in-flight reaches the guard limit.
    if (!compile_gate_hard_allows_launch(gate_inflight, gate_cap)) return true;
    if (is_cold_heavy_pipeline(bytes, warm_cache, verified_warm, cold_defer_huge_bytes, giant_bytes)) {
        if (cold_heavy_inflight >= kMaxColdHeavyLaneInflight) return true;
        const uint32_t ceiling = cold_giant_gate_ceiling(gate_cap);
        if (ceiling != 0u && gate_inflight >= static_cast<int64_t>(ceiling)) return true;
        if (gate_cap != 0u && gate_inflight >= static_cast<int64_t>(gate_cap)) return true;
        if (async_pipe_cap != 0u && async_inflight >= async_pipe_cap) return true;
        if (bytes >= giant_bytes && giant_inflight >= giant_cap) return true;
        if (bytes >= huge_bytes && huge_inflight >= huge_cap) return true;
        return false;
    }
    if (is_fast_lane_pipeline(bytes, warm_cache, verified_warm)) {
        const uint32_t fl_cap = effective_fast_lane_cap_for_gate(gate_inflight, gate_cap);
        return fl_cap != 0u && fast_lane_inflight >= fl_cap;
    }
    if (gate_cap != 0u && gate_inflight >= static_cast<int64_t>(gate_cap)) return true;
    if (async_pipe_cap != 0u && async_inflight >= async_pipe_cap) return true;
    if (bytes >= giant_bytes && giant_inflight >= giant_cap) return true;
    if (bytes >= huge_bytes && huge_inflight >= huge_cap) return true;
    return false;
}

}  // namespace playgta6::gpu::native_exec

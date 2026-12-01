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

}  // namespace playgta6::gpu::native_exec

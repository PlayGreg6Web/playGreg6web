// Per-thread state table for a stall poller that must not depend on any runtime thread (#2419).
//
// A fixed block in linear memory: the page (web/telemetry/thread_state_poller.js) reads it straight
// from the shared wasm memory every ~2 s, so it still reports while every runtime thread, the
// coordinator included, is blocked. Writers only touch their own slot, on park/unpark transitions,
// with relaxed stores (no locks, no allocation); readers tolerate torn rows.
//
// Layout (little-endian, offsets in bytes; read by web/telemetry/thread_state_poller.js):
//   header (128): u32 magic 'PG6T', u32 version, u32 slot_count, u32 slot_bytes, u32 stack_bytes,
//     u32 slots_high_water, u32 overflow, u32 0, f64 coordinator_heartbeat_ms @32 (written by the
//     coordinator JS), u32 coordinator_activity @40, f64 coordinator_activity_since_ms @48,
//     u64 readback_issued @56, u64 readback_done_counter_addr @64 (u32 the GPU consumer bumps),
//     f64 created_ms @72, u64 fault_context_table @80 (guest/fault_context.h).
//   slot (kSlotBytes) at 128 + i * kSlotBytes: u32 tid (0: free), u32 state, u32 guest_tid, u32 flags,
//     u64 object, u64 caller, f64 state_since_ms, f64 progress_ms, u64 futex_addr, f64 futex_since_ms,
//     u64 guest_entry, u32 transitions, u32 futex_waits, char kind[16], char name[32],
//     char stack[kStackBytes] (JS stack of a futex wait that lasted kFutexSliceMs, NUL-terminated).
// Times are wall-clock epoch milliseconds (Date.now() on the page).

#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace playgta6::os::thread_state {

inline constexpr uint32_t kMagic = 0x54364750u;  // 'PG6T'
inline constexpr uint32_t kVersion = 1;
inline constexpr uint32_t kSlotCount = 192;
inline constexpr uint32_t kHeaderBytes = 128;
inline constexpr uint32_t kStackBytes = 1024;
inline constexpr uint32_t kSlotBytes = 128 + kStackBytes;
inline constexpr uint32_t kKindBytes = 16;
inline constexpr uint32_t kNameBytes = 32;
inline constexpr double kFutexSliceMs = 2000.0;
// Finite futex waits that time out after at least this duration refresh the cached wall clock
// so hang durations stay accurate even when the coordinator heartbeat is paused.
inline constexpr double kClockRefreshTimeoutMs = 250.0;

// Lock-free monotonic wall-clock cache used on __EMSCRIPTEN__ to eliminate Wasm->JS Date.now()
// crossings on hot futex/scope paths (#2419). Advances from Header::coordinator_heartbeat_ms
// (written every ~500 ms by web/loader.js) or via explicit refresh_clock_ms() on cold paths
// (init, thread creation, sliced/long futex timeouts, and a per-thread stride fallback when no
// heartbeat is ticking). Pure logic; testable on both native and Emscripten builds.
class CachedWallClock {
public:
    static constexpr uint32_t kFallbackRefreshStride = 4096u;
    // Reject implausible forward jumps (e.g. a torn non-atomic JS DataView float64 write) while
    // accepting real coordinator heartbeats and browser tab throttling up to 60 s.
    static constexpr double kMaxHeartbeatJumpMs = 60000.0;

    double publish(double sample_ms) noexcept {
        if (!std::isfinite(sample_ms) || sample_ms <= 0.0) {
            return load();
        }
        const uint64_t next_bits = double_to_bits(sample_ms);
        uint64_t cur_bits = cached_bits_.load(std::memory_order_relaxed);
        for (;;) {
            const double cur = bits_to_double(cur_bits);
            if (sample_ms <= cur) {
                return cur;
            }
            if (cached_bits_.compare_exchange_weak(cur_bits, next_bits, std::memory_order_relaxed)) {
                return sample_ms;
            }
        }
    }

    double load() const noexcept {
        return bits_to_double(cached_bits_.load(std::memory_order_relaxed));
    }

    void reset_for_testing() noexcept {
        cached_bits_.store(0, std::memory_order_relaxed);
    }

    template <typename SampleFn>
    double read(double heartbeat_ms, uint32_t& thread_ops, double& thread_last_hb,
                SampleFn&& fallback_sample) noexcept {
        const double cur = load();
        if (cur == 0.0) {
            thread_ops = 0;
            if (std::isfinite(heartbeat_ms) && heartbeat_ms > 0.0) {
                thread_last_hb = heartbeat_ms;
            }
            return publish(fallback_sample());
        }
        if (std::isfinite(heartbeat_ms) && heartbeat_ms > 0.0 && heartbeat_ms != thread_last_hb) {
            thread_last_hb = heartbeat_ms;
            thread_ops = 0;
            if (heartbeat_ms > cur) {
                if ((heartbeat_ms - cur) <= kMaxHeartbeatJumpMs) {
                    return publish(heartbeat_ms);
                }
                // Suspect jump (torn write or >60 s OS sleep/resume): verify with a real sample.
                return publish(fallback_sample());
            }
        }
        if (++thread_ops >= kFallbackRefreshStride) {
            thread_ops = 0;
            return publish(fallback_sample());
        }
        return cur;
    }

private:
    static uint64_t double_to_bits(double v) noexcept {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }

    static double bits_to_double(uint64_t bits) noexcept {
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    std::atomic<uint64_t> cached_bits_{0};
};

enum class State : uint32_t {
    Free = 0,
    Running = 1,
    Wait = 2,       // parked in a Win32 wait (kind: "event", "cs", "srw_excl", "sleep", ...)
    GpuWait = 3,    // host GPU wait (HostGpuWaitScope: read-back, fence)
    GpuSubmit = 4,  // os::wgpu_submit: packet ring lock / backpressure
    HostIo = 5,     // httpfs read/stat through the IO worker mailbox
};

inline constexpr uint32_t kFlagMainRuntimeThread = 1u;
inline constexpr uint32_t kFlagStackValid = 2u;

// Marks the calling thread as being in `state` for the scope, then restores what it was before.
// `kind` must be a static string (copied, at most kKindBytes - 1 chars).
class Scope {
public:
    Scope(State state, const char* kind, uint64_t object, uint64_t caller = 0) noexcept;
    ~Scope() noexcept;
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    int slot_;
    uint32_t prev_state_;
    uint64_t prev_object_;
    uint64_t prev_caller_;
    double prev_since_;
    char prev_kind_[kKindBytes];
};

// Win32 thread identity of the calling thread (guest thread id, guest start routine; 0: unknown).
void set_identity(uint32_t guest_tid, uint64_t guest_entry) noexcept;
void set_name(const char* name) noexcept;

// emscripten_futex_wait wrapper (os/thread_state_futex_wrap.cpp). futex_continues: the previous wait
// of this thread on `addr` returned only because its slice ended (the caller waits again), so the
// wait keeps its start time and captured stack when futex_begin gets `continuing`.
bool futex_continues(uintptr_t addr) noexcept;
void futex_begin(uintptr_t addr, bool continuing) noexcept;
void futex_end(bool sliced) noexcept;
// Buffer for the calling thread's stack text (kStackBytes) or nullptr; mark_stack_valid() after writing.
char* stack_buffer() noexcept;
void mark_stack_valid() noexcept;

// GPU read-back gate (gpu/d3d12_readback.cpp): issued count and the consumer's completion counter.
void note_readback_issued(uint64_t issued, const void* done_counter) noexcept;

// The calling thread's slot index (claimed on first use; -1 when the table is full).
int current_slot() noexcept;
// Publishes the fault context table's address in the header (guest/fault_context.h).
void set_fault_context_table(const void* table) noexcept;

// The table (kHeaderBytes + kSlotCount * kSlotBytes bytes).
const uint8_t* table() noexcept;
size_t table_bytes() noexcept;
double now_ms() noexcept;
// Samples the real wall clock and advances the cached monotonic clock (cold paths only on Emscripten).
double refresh_clock_ms() noexcept;

}  // namespace playgta6::os::thread_state

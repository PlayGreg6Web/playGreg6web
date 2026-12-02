#pragma once

// Opt-in heap guard for compute-texture read-back scratch buffers (#2419, debug only, off by default).
//
// A compute-texture read-back (compute_texture_readback.h) sends the consumer the address of a
// scratch buffer in the runtime heap. The read-back gate (d3d12_readback.h) frees it when the
// consumer's u32 completion COUNTER reaches the read-back's sequence number. If the consumer counts
// read-backs out of issue order (a later one completes or fails first), the gate frees a scratch
// whose GPU copy is still pending, and the late copy writes into a freed heap chunk: dlmalloc then
// faults much later on an unrelated allocation.
//
// With the guard on, every scratch is allocated with canaries on both sides and a generation id;
// when it is released (completion, gate eviction or reset) its payload is poisoned and the buffer
// stays quarantined for `quarantine_ms` instead of going back to the heap. Quarantined buffers are
// checked periodically (canaries plus the payload's first and last bytes: a delivery always writes
// the first row) and in full when they leave quarantine and again when reused. Every anomaly is
// logged with the read-back's seq / generation, its issue and completion order and how long after
// the release the write landed:
//   OUT-OF-ORDER    a live scratch holds its data while the completion counter is still below its seq
//   UNDELIVERED     the gate completed a read-back whose scratch never received data (failed, or
//                   counted for another read-back: if a WRITE-AFTER-FREE follows, it was the latter)
//   WRITE-AFTER-FREE a quarantined (released) scratch was written
//   CANARY          bytes before / after a scratch payload were overwritten
//   DROPPED         the scratch was released without its completion running (gate eviction / reset)
// Pure C++20 with an injectable clock and log sink, so the unit test runs on every host.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace playgta6::gpu::readback_guard {

constexpr size_t kCanaryBytes = 64;
constexpr uint8_t kPoisonByte = 0xDB;
constexpr uint64_t kDefaultMaxQuarantineBytes = 256ull << 20;
constexpr uint64_t kDefaultMaxPoolBytes = 64ull << 20;

struct Options {
    uint32_t quarantine_ms = 0;  // 0 = guard off
    uint32_t sweep_interval_ms = 20;
    uint32_t summary_interval_ms = 10000;
    uint64_t max_quarantine_bytes = kDefaultMaxQuarantineBytes;
    uint64_t max_pool_bytes = kDefaultMaxPoolBytes;
    uint32_t log_limit_per_kind = 32;  // full lines per anomaly kind; then every 100th
};

struct Stats {
    uint64_t allocated = 0;
    uint64_t released = 0;
    uint64_t live = 0;
    uint64_t quarantined = 0;
    uint64_t quarantined_bytes = 0;
    uint64_t pool_reuses = 0;
    uint64_t delivered_in_order = 0;
    uint64_t out_of_order = 0;
    uint64_t undelivered = 0;
    uint64_t write_after_free = 0;
    uint64_t canary_smashes = 0;
    uint64_t dropped = 0;
};

class Guard {
public:
    using Clock = std::function<uint64_t()>;  // milliseconds, monotonic
    using Sink = std::function<void(const std::string&)>;

    explicit Guard(Options options = {}, Clock clock = {}, Sink sink = {});
    ~Guard();
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;

    void configure(Options options, Sink sink = {});
    bool enabled() const { return enabled_.load(std::memory_order_acquire); }

    // A guarded scratch of `bytes` (payload only). `done` is the read-back gate's u32 completion
    // counter (out-of-order detection; may be null). The payload comes pre-filled with the read-back
    // sentinel (all 0xFF). The pointer's deleter quarantines the buffer. Null when the guard is off.
    std::shared_ptr<uint8_t> allocate(size_t bytes, const std::atomic<uint32_t>* done, uint64_t* gen_out);
    // The gate's seq of the read-back that writes the scratch (known only after issue).
    void set_seq(uint64_t gen, uint32_t seq);
    // The gate ran the read-back's completion (call before the scratch is released).
    void note_completed(uint64_t gen);
    // Periodic checks (rate limited to sweep_interval_ms unless `force`).
    void sweep(bool force = false);

    Stats stats() const;

private:
    struct Block;
    struct Event {
        char what;  // 'I' issue, 'D' delivered, 'C' completed, 'F' freed
        uint64_t gen;
        uint32_t seq;
        uint32_t done;
        uint64_t at_ms;
    };
    void release(Block* b);
    void sweep_locked(uint64_t now, std::vector<std::string>& out);
    void expire_locked(uint64_t now, std::vector<std::string>& out);
    bool verify_full_locked(Block* b, const char* when, uint64_t now, std::vector<std::string>& out);
    bool verify_quick_locked(Block* b, uint64_t now, std::vector<std::string>& out);
    void report_locked(int kind, std::string line, std::vector<std::string>& out, bool dump_history);
    void event_locked(char what, const Block* b, uint32_t done, uint64_t now);
    std::string history_locked() const;
    void emit(std::vector<std::string>& lines);
    uint64_t now_ms() const;

    std::atomic<bool> enabled_{false};
    Clock clock_;
    mutable std::mutex mutex_;
    Options options_;
    Sink sink_;
    uint64_t next_gen_ = 0;
    uint64_t last_sweep_ms_ = 0;
    uint64_t last_summary_ms_ = 0;
    uint32_t last_completed_seq_ = 0;
    std::map<uint64_t, Block*> live_;     // by generation (= issue order)
    std::deque<Block*> quarantine_;       // by release time
    std::multimap<size_t, Block*> pool_;  // verified, reusable, by payload size
    uint64_t pool_bytes_ = 0;
    Stats stats_{};
    std::array<uint64_t, 6> kind_counts_{};
    std::deque<Event> history_;
};

// Process-wide guard used by the command lists (configured at boot: boot option readback_guard_ms,
// env PG6_READBACK_GUARD_MS for the native harness).
Guard& global();

}  // namespace playgta6::gpu::readback_guard

#pragma once

// Storage relocation home cache counters (Device::relocate_storage_buffer, #2419). A bind either
// hits a live home or misses; a miss places a new home and uploads its bytes in full. Misses are
// split by why the range had no home:
//   - cold:    the (va, size, dedicated) key was never placed, or was dropped from the evicted-key
//              filter (a bounded 4-way table of key fingerprints);
//   - resized: cold, but a live home exists at the same va with another size;
//   - evicted: the key's home was evicted by the soft / hard bounds (capacity). Unlike
//              reloc_policy::RelocPolicyStats' 512-VA ring, the filter keys on (va, size) and holds
//              up to kFilterSlots evicted keys, enough for thousands of evictions per present;
//   - idle:    the key's home was evicted by the cold dedicated sweep (VRAM budget).
// A content change never drops a home: the flush re-uploads its changed 256 B blocks in place
// (gpu/storage_block_diff.h). Those uploads are counted as "dirty".
//
// Device::present() logs one `[reloc_homes]` line per 10 s window with the window's deltas.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <string>

#include "gpu/reloc_eviction_policy.h"

namespace playgta6::gpu::reloc_home_stats {

enum class Miss : uint8_t { Cold, Resized, Evicted, Idle, Count };
// Evictions are counted by reloc_policy::EvictReason (ColdReclaim: the idle sweep).
using reloc_policy::EvictReason;
inline constexpr size_t kEvictReasons = static_cast<size_t>(EvictReason::ColdReclaim) + 1;

struct Totals {
    uint64_t hits = 0;
    std::array<uint64_t, static_cast<size_t>(Miss::Count)> misses{};
    uint64_t miss_upload_bytes = 0;
    std::array<uint64_t, kEvictReasons> evictions{};
    uint64_t dirty_uploads = 0;
    uint64_t dirty_upload_bytes = 0;
    uint64_t miss_total() const noexcept;
};

// True when a neighbour of `it` in an ordered map keyed by `.va` first has the same va.
template <typename Map>
bool same_va_live(const Map& map, typename Map::const_iterator it) {
    return (it != map.begin() && std::prev(it)->first.va == it->first.va) ||
           (std::next(it) != map.end() && std::next(it)->first.va == it->first.va);
}

class Stats {
public:
    // Evicted-key filter: 4-way buckets, the oldest key of a full bucket is forgotten (its next miss
    // then counts as cold, so "evicted" is a lower bound).
    static constexpr size_t kFilterSlots = 65536;  // Device::kStorageRelocationHardEntries
    static constexpr size_t kFilterWays = 4;

    // Always true (`return note_hit();` at a hit).
    bool note_hit() noexcept {
        hits_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    // Classifies and counts a miss that placed a home and uploaded `upload_bytes`, then records the
    // live homes with it in place. `same_va_live`: another live home has this va (another size).
    Miss note_miss(uint64_t va, uint64_t size, bool dedicated, bool same_va_live, uint64_t upload_bytes,
                   uint64_t live_entries, uint64_t live_bytes);
    // The same for the home just placed at `it` in `map` (ordered by va, size, dedicated; live = map.size()).
    template <typename Map>
    Miss note_miss(const Map& map, typename Map::const_iterator it, uint64_t upload_bytes, uint64_t live_bytes) {
        return note_miss(it->first.va, it->first.size, it->first.dedicated, same_va_live(map, it), upload_bytes,
                         map.size(), live_bytes);
    }
    void note_evict(uint64_t va, uint64_t size, bool dedicated, EvictReason why);
    void note_dirty_upload(uint64_t bytes) noexcept;
    // Live homes after the last change (entries, bytes of their slots).
    void set_live(uint64_t entries, uint64_t bytes) noexcept;
    Totals totals() const noexcept;
    uint64_t live_entries() const noexcept { return live_entries_.load(std::memory_order_relaxed); }
    uint64_t live_bytes() const noexcept { return live_bytes_.load(std::memory_order_relaxed); }
    void reset() noexcept;

private:
    std::atomic<uint64_t> hits_{0};
    std::array<std::atomic<uint64_t>, static_cast<size_t>(Miss::Count)> misses_{};
    std::atomic<uint64_t> miss_upload_bytes_{0};
    std::array<std::atomic<uint64_t>, kEvictReasons> evictions_{};
    std::atomic<uint64_t> dirty_uploads_{0};
    std::atomic<uint64_t> dirty_upload_bytes_{0};
    std::atomic<uint64_t> live_entries_{0};
    std::atomic<uint64_t> live_bytes_{0};
    std::mutex filter_mutex_;
    std::array<uint64_t, kFilterSlots> evicted_fp_{};  // 0: empty
    std::array<uint8_t, kFilterSlots> evicted_why_{};
};

// The device's stats (one device per process).
Stats& global();

// Builds the per-window line from cumulative totals (not thread-safe; under the submit lock).
class WindowReporter {
public:
    explicit WindowReporter(uint64_t window_ms = 10000) : window_ms_(window_ms) {}
    // Returns a `[reloc_homes]` line when `now_ms` closed a window (the first call only arms it).
    std::string on_present(uint64_t presents, uint64_t now_ms, const Stats& stats, uint64_t cap_bytes,
                           uint64_t cap_entries);

private:
    uint64_t window_ms_;
    bool armed_ = false;
    uint64_t start_ms_ = 0;
    uint64_t start_presents_ = 0;
    Totals prev_{};
};

// global()'s window line with the effective soft bounds (gpu/reloc_eviction_policy.h), from one
// process-wide reporter (Device::present(), under its submit lock).
std::string window_line(uint64_t presents, uint64_t now_ms);

const char* miss_name(Miss m) noexcept;
const char* evict_name(EvictReason e) noexcept;

}  // namespace playgta6::gpu::reloc_home_stats

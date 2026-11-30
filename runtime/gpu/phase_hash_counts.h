// Per-phase, per-shader-hash counters shared by the drop table (drop_table.h) and the binding
// fallback table (binding_fallbacks.h). The phase is the draws/frame regime (the same split as the
// boot report's frame_times): the present path publishes the regime of the frame that just ended with
// set_current_gpu_phase(), and records made during the next frame are attributed to it (so a record
// lands in the regime of the PREVIOUS frame; at phase boundaries this is off by one frame, which does
// not matter for "which stage of the boot"). Bounded: at most kMaxHashes distinct hashes per phase,
// kept as a top-K (BoundedHashCounts); the rest accumulate in that phase's "other".
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace playgta6::gpu::d3d12_guest {

inline constexpr size_t kGpuPhases = 5;
inline const char* gpu_phase_name(size_t p) {
    static const char* const n[kGpuPhases] = {"draws_0", "draws_1_9", "draws_10_99", "draws_100_999",
                                              "draws_1000_plus"};
    return p < kGpuPhases ? n[p] : "?";
}
inline size_t gpu_phase_for_draws(uint64_t draws) {
    return draws == 0 ? 0 : draws < 10 ? 1 : draws < 100 ? 2 : draws < 1000 ? 3 : 4;
}
inline std::atomic<uint32_t>& gpu_phase_slot() {
    static std::atomic<uint32_t> s{0};
    return s;
}
inline size_t current_gpu_phase() { return gpu_phase_slot().load(std::memory_order_relaxed); }
inline void set_current_gpu_phase(size_t p) {
    gpu_phase_slot().store(static_cast<uint32_t>(p < kGpuPhases ? p : kGpuPhases - 1), std::memory_order_relaxed);
}

template <size_t N>
struct HashCounts {
    uint64_t draws[N] = {};
    uint64_t dispatches[N] = {};
    uint64_t total() const { return sum_draws() + sum_dispatches(); }
    uint64_t sum_draws() const {
        uint64_t t = 0;
        for (size_t i = 0; i < N; ++i) t += draws[i];
        return t;
    }
    uint64_t sum_dispatches() const {
        uint64_t t = 0;
        for (size_t i = 0; i < N; ++i) t += dispatches[i];
        return t;
    }
};

// Bounded per-hash counters that keep the heaviest hashes (space-saving). Up to kMaxHashes hashes are
// tracked; when a new hash arrives with the table full, the entry with the lowest priority is evicted
// and its counts move to `other` (so entries + other always add up to everything recorded), and the
// newcomer takes over its slot with that priority as a floor. The floor only ranks the eviction (a
// newcomer is not the next victim just because it starts at 1, so a heavy hitter that first appears
// after the table filled still climbs into the top); the counts reported per entry are exact since it
// entered, `floor` is the most it can be missing. The priorities are mirrored in a flat array (prio_), so
// finding the victim scans contiguous memory instead of every map node and its counters: the executor's
// per-draw tables evict on almost every new hash once >512 shaders are live. Not thread safe: the owner
// holds its own mutex.
template <size_t N>
class BoundedHashCounts {
public:
    static constexpr size_t kMaxHashes = 512;
    static constexpr uint64_t kNoTick = ~uint64_t{0};
    using Counts = HashCounts<N>;
    struct Entry {
        Counts counts;
        uint64_t floor = 0;  // priority inherited from the evicted entry; upper bound of the undercount
        uint64_t first_tick = kNoTick, last_tick = kNoTick;  // optional add() tick (e.g. present index) since tracked
        uint32_t slot = 0;  // index in prio_
        uint64_t priority() const { return counts.total() + floor; }
    };

    // `tick` (optional): a monotonic stamp of the record (the present index); the entry keeps its first / last.
    void add(uint64_t hash, size_t reason, bool dispatch, uint64_t n, uint64_t tick = kNoTick) {
        auto it = map_.find(hash);
        if (it == map_.end()) {
            if (map_.size() < kMaxHashes) {
                it = insert(hash, Entry{});
            } else {
                it = replace_lowest(hash);
            }
        }
        Entry& e = it->second;
        (dispatch ? e.counts.dispatches : e.counts.draws)[reason] += n;
        prio_[e.slot].first += n;
        if (tick != kNoTick) {
            e.first_tick = e.first_tick == kNoTick ? tick : std::min(e.first_tick, tick);
            e.last_tick = e.last_tick == kNoTick ? tick : std::max(e.last_tick, tick);
        }
    }
    void clear() {
        map_.clear();
        prio_.clear();
        other_ = {};
        evictions_ = 0;
    }
    // Removes `hash` and hands over its entry (false: not tracked). Not counted as an eviction.
    bool take(uint64_t hash, Entry* out) {
        const auto it = map_.find(hash);
        if (it == map_.end()) return false;
        *out = it->second;
        erase(it);
        return true;
    }
    size_t tracked() const { return map_.size(); }
    uint64_t evictions() const { return evictions_; }
    const Counts& other() const { return other_; }
    const std::unordered_map<uint64_t, Entry>& entries() const { return map_; }

    // The tracked entries, heaviest first (ties by hash).
    std::vector<std::pair<uint64_t, Entry>> sorted() const {
        std::vector<std::pair<uint64_t, Entry>> v(map_.begin(), map_.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            const uint64_t ta = a.second.counts.total(), tb = b.second.counts.total();
            return ta != tb ? ta > tb : a.first < b.first;
        });
        return v;
    }

private:
    using Iter = typename std::unordered_map<uint64_t, Entry>::iterator;

    Iter insert(uint64_t hash, Entry e) {
        e.slot = static_cast<uint32_t>(prio_.size());
        prio_.emplace_back(e.priority(), hash);
        return map_.emplace(hash, e).first;
    }
    // Swap-removes the entry's prio_ slot (the moved entry gets its new slot) and drops it from the map.
    void erase(Iter it) {
        const uint32_t slot = it->second.slot;
        if (slot + 1 != prio_.size()) {
            prio_[slot] = prio_.back();
            map_.find(prio_[slot].second)->second.slot = slot;
        }
        prio_.pop_back();
        map_.erase(it);
    }
    Iter replace_lowest(uint64_t hash) {
        size_t v = 0;  // lowest priority, ties by lowest hash (as std::pair orders them)
        for (size_t i = 1; i < prio_.size(); ++i) {
            if (prio_[i] < prio_[v]) v = i;
        }
        const auto victim = map_.find(prio_[v].second);
        const uint64_t floor = victim->second.priority();
        for (size_t i = 0; i < N; ++i) {
            other_.draws[i] += victim->second.counts.draws[i];
            other_.dispatches[i] += victim->second.counts.dispatches[i];
        }
        erase(victim);
        ++evictions_;
        Entry e;
        e.floor = floor;
        return insert(hash, e);
    }

    std::unordered_map<uint64_t, Entry> map_;
    std::vector<std::pair<uint64_t, uint64_t>> prio_;  // {priority, hash} of every tracked entry
    Counts other_;
    uint64_t evictions_ = 0;
};

// Not thread safe: the owner holds its own mutex.
template <size_t N>
class PhaseHashMaps {
public:
    static constexpr size_t kMaxHashes = BoundedHashCounts<N>::kMaxHashes;
    static constexpr size_t kTopPerPhase = 32;
    using Counts = HashCounts<N>;

    void add(size_t phase, uint64_t hash, size_t reason, bool dispatch, uint64_t n) {
        if (phase >= kGpuPhases) phase = kGpuPhases - 1;
        maps_[phase].add(hash, reason, dispatch, n);
    }
    void clear() {
        for (auto& m : maps_) m.clear();
    }
    size_t tracked(size_t phase) const { return maps_[phase].tracked(); }

    // [{"name","tracked","draws","dispatches","other":{draws,dispatches},"entries":[top N by total]}, ...]
    // for the non-empty phases. `reason_name(i)` names reason i.
    template <class NameFn>
    std::string json(NameFn reason_name) const {
        std::string o = "[";
        bool firstp = true;
        for (size_t p = 0; p < kGpuPhases; ++p) {
            const Counts& other = maps_[p].other();
            if (maps_[p].tracked() == 0 && other.total() == 0) continue;
            const auto v = maps_[p].sorted();
            uint64_t draws = other.sum_draws(), disp = other.sum_dispatches();
            for (const auto& e : v) {
                draws += e.second.counts.sum_draws();
                disp += e.second.counts.sum_dispatches();
            }
            o += std::string(firstp ? "" : ",") + "\n    {\"name\": \"" + gpu_phase_name(p) +
                 "\", \"tracked\": " + std::to_string(maps_[p].tracked()) + ", \"draws\": " + std::to_string(draws) +
                 ", \"dispatches\": " + std::to_string(disp) + ", \"evicted\": " +
                 std::to_string(maps_[p].evictions()) + ", \"other\": {\"draws\": " +
                 std::to_string(other.sum_draws()) + ", \"dispatches\": " + std::to_string(other.sum_dispatches()) +
                 "}, \"entries\": [";
            firstp = false;
            bool first = true;
            for (size_t i = 0; i < v.size() && i < kTopPerPhase; ++i) {
                char h[24];
                std::snprintf(h, sizeof h, "0x%016" PRIx64, v[i].first);
                o += std::string(first ? "" : ", ") + "{\"hash\": \"" + h + "\", \"draws\": " +
                     std::to_string(v[i].second.counts.sum_draws()) + ", \"dispatches\": " +
                     std::to_string(v[i].second.counts.sum_dispatches()) + ", \"reasons\": {";
                first = false;
                bool fr = true;
                for (size_t r = 0; r < N; ++r) {
                    const uint64_t c = v[i].second.counts.draws[r] + v[i].second.counts.dispatches[r];
                    if (c == 0) continue;
                    o += std::string(fr ? "" : ",") + "\"" + reason_name(r) + "\":" + std::to_string(c);
                    fr = false;
                }
                o += "}}";
            }
            o += "]}";
        }
        return o + (firstp ? "]" : "\n  ]");
    }

private:
    std::array<BoundedHashCounts<N>, kGpuPhases> maps_{};
};

}  // namespace playgta6::gpu::d3d12_guest

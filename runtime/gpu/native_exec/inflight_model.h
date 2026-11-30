// Native executor: the in-flight submit record of a device loss. The record keeps the submits the GPU has
// not finished (completions arrive in order and prune it) so a loss can name what was running. A hang
// (DXGI_ERROR_DEVICE_HUNG) is almost always the OLDEST incomplete submit, so when more than `capacity` are
// in flight the record keeps the oldest ones and drops the NEWER ones, counting them (a run that dropped the
// oldest first lost exactly the submit that hung). Pure logic, no GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec {

constexpr size_t kInflightRecordCapacity = 64;
// Dropped submits remembered (to prune them on completion); further ones are only counted.
constexpr size_t kInflightDroppedTracked = 4096;

// T: seq (uint64_t, rising), frame, draws, dispatches (uint64_t).
template <typename T>
class InflightRecord {
public:
    struct Dropped {
        uint64_t seq = 0, frame = 0, draws = 0, dispatches = 0;
    };
    // The dropped submits that are still incomplete.
    struct DroppedSummary {
        uint64_t count = 0, first_seq = 0, last_seq = 0, first_frame = 0, last_frame = 0, draws = 0, dispatches = 0;
    };

    explicit InflightRecord(size_t capacity = kInflightRecordCapacity) : capacity_(capacity ? capacity : 1) {}

    // A new submit. Full: the new one is dropped (summarised), the older incomplete ones stay.
    void track(const T& f) {
        if (kept_.size() < capacity_) {
            kept_.push_back(f);
            return;
        }
        ++dropped_total_;
        if (dropped_.size() < kInflightDroppedTracked)
            dropped_.push_back({f.seq, f.frame, f.draws, f.dispatches});
        else
            ++dropped_untracked_;
    }

    // Submit `seq` finished: it and everything older is complete (completions arrive in order).
    void complete(uint64_t seq) {
        while (!kept_.empty() && kept_.front().seq <= seq) kept_.pop_front();
        while (!dropped_.empty() && dropped_.front().seq <= seq) dropped_.pop_front();
        if (kept_.empty() && dropped_.empty()) dropped_untracked_ = 0;
    }

    void clear() {
        kept_.clear();
        dropped_.clear();
        dropped_untracked_ = 0;
        dropped_total_ = 0;
    }

    bool empty() const { return kept_.empty() && dropped_.empty() && dropped_untracked_ == 0; }
    // Oldest incomplete first; the front is the oldest incomplete submit.
    const std::deque<T>& kept() const { return kept_; }
    const T* oldest() const { return kept_.empty() ? nullptr : &kept_.front(); }
    uint64_t dropped_total() const { return dropped_total_; }

    DroppedSummary dropped_summary() const {
        DroppedSummary s;
        for (const Dropped& d : dropped_) {
            if (!s.count) {
                s.first_seq = d.seq;
                s.first_frame = d.frame;
            }
            ++s.count;
            s.last_seq = d.seq;
            s.last_frame = d.frame;
            s.draws += d.draws;
            s.dispatches += d.dispatches;
        }
        s.count += dropped_untracked_;
        return s;
    }

private:
    size_t capacity_;
    std::deque<T> kept_;
    std::deque<Dropped> dropped_;
    uint64_t dropped_untracked_ = 0, dropped_total_ = 0;
};

// A compute shader's label in the in-flight record: its pack hash, or 0 for an inline WGSL module (one the
// runtime generates: copy / clear / conversion / indirect-clamp helpers), which has no pack hash. Those carry
// the FNV-1a 64 of their text instead, so each helper is its own entry, not one lump under hash 0.
struct SubPipeKey {
    uint64_t hash = 0, inline_hash = 0;
    bool operator<(const SubPipeKey& o) const { return hash != o.hash ? hash < o.hash : inline_hash < o.inline_hash; }
};

inline std::string inflight_hash_hex(uint64_t h) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%016llx", static_cast<unsigned long long>(h));
    return b;
}

// Per compute shader of the submit being built: its dispatches (direct / indirect) and largest direct
// dispatch. A pass's timing key is only its first pipeline; a hang record names every shader instead.
class SubPipeTally {
public:
    struct Pipe {
        uint64_t dispatches = 0, indirect = 0, max_groups = 0, groups = 0;
    };
    // At most this many listed (and how many more, with their dispatches).
    static constexpr size_t kMaxListed = 256;  // a frame's big submit holds ~120 shaders

    void note(const SubPipeKey& key, uint64_t groups, bool indirect) {
        Pipe& p = pipes_[key];
        ++p.dispatches;
        if (indirect) ++p.indirect;
        p.max_groups = std::max(p.max_groups, groups);
        p.groups += groups;
    }
    void clear() { pipes_.clear(); }

    // Every compute shader of the submit: the ones with indirect dispatches first, then by dispatch count.
    // An inline module's entry has "cs": 0 plus "inline": the hash of its WGSL text.
    std::string json() const {
        std::vector<std::pair<SubPipeKey, Pipe>> v(pipes_.begin(), pipes_.end());
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            if ((a.second.indirect != 0) != (b.second.indirect != 0)) return a.second.indirect != 0;
            return a.second.dispatches > b.second.dispatches;
        });
        std::string o = "[";
        for (size_t i = 0; i < v.size() && i < kMaxListed; ++i) {
            if (i) o += ", ";
            o += "{\"cs\": \"" + inflight_hash_hex(v[i].first.hash) + "\"";
            if (!v[i].first.hash && v[i].first.inline_hash)
                o += ", \"inline\": \"" + inflight_hash_hex(v[i].first.inline_hash) + "\"";
            o += ", \"dispatches\": " + std::to_string(v[i].second.dispatches) +
                 ", \"indirect\": " + std::to_string(v[i].second.indirect) + ", \"direct_groups\": " +
                 std::to_string(v[i].second.groups) + ", \"max_groups\": " + std::to_string(v[i].second.max_groups) + "}";
        }
        if (v.size() > kMaxListed) {
            uint64_t rest = 0;
            for (size_t i = kMaxListed; i < v.size(); ++i) rest += v[i].second.dispatches;
            o += ", {\"more\": " + std::to_string(v.size() - kMaxListed) + ", \"more_dispatches\": " +
                 std::to_string(rest) + "}";
        }
        return o + "]";
    }

private:
    std::map<SubPipeKey, Pipe> pipes_;  // ordered: equal counts list by hash, then inline hash
};

}  // namespace playgta6::gpu::native_exec

// Per shader-hash table of the draws / dispatches skipped as pipeline_pending (the pipeline was still
// compiling past the frame's wait budget), with the first / last present they happened in. The drop
// table tracks the first 512 hashes that ever dropped anything (mostly failed pipelines), so a long
// tail of pending hashes lands in its "other" bucket; this table is only about pending, tracks up to
// kMaxHashes distinct hashes and reports the heaviest with how the warm list / prewarm handled them.
#pragma once

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace playgta6::gpu {

class PipelinePendingTable {
public:
    static constexpr size_t kMaxHashes = 4096;
    struct Entry {
        uint64_t draws = 0;
        uint64_t dispatches = 0;
        uint64_t first_present = 0;
        uint64_t last_present = 0;
        uint64_t total() const { return draws + dispatches; }
    };

    void record(uint64_t hash, bool dispatch, uint64_t present) {
        std::lock_guard<std::mutex> lock(mu_);
        ++total_;
        auto it = map_.find(hash);
        if (it == map_.end()) {
            if (map_.size() >= kMaxHashes) {
                ++other_;
                return;
            }
            it = map_.emplace(hash, Entry{0, 0, present, present}).first;
        }
        Entry& e = it->second;
        ++(dispatch ? e.dispatches : e.draws);
        e.last_present = std::max(e.last_present, present);
    }

    // Heaviest hashes first (count descending, hash ascending on ties).
    std::vector<std::pair<uint64_t, Entry>> top(size_t n) const {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<std::pair<uint64_t, Entry>> v(map_.begin(), map_.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            return a.second.total() != b.second.total() ? a.second.total() > b.second.total() : a.first < b.first;
        });
        if (v.size() > n) v.resize(n);
        return v;
    }

    uint64_t total() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_;
    }
    size_t tracked() const {
        std::lock_guard<std::mutex> lock(mu_);
        return map_.size();
    }

    // {"total","tracked","other","top":[{hash,draws,dispatches,first_present,last_present,prewarm}],
    //  "by_prewarm":{provenance:count}}. `provenance(hash)` names how the warm list handled the hash;
    // by_prewarm weighs every tracked hash, top lists the heaviest `n`.
    template <class Provenance>
    std::string json(size_t n, Provenance provenance) const {
        const auto all = top(kMaxHashes);
        std::vector<std::pair<std::string, uint64_t>> by;
        std::string rows;
        size_t i = 0;
        for (const auto& [hash, e] : all) {
            const std::string p = provenance(hash);
            auto it = std::find_if(by.begin(), by.end(), [&](const auto& x) { return x.first == p; });
            if (it == by.end()) by.emplace_back(p, e.total()); else it->second += e.total();
            if (i++ >= n) continue;
            char b[256];
            std::snprintf(b, sizeof b,
                          "%s{\"hash\": \"0x%016" PRIx64 "\", \"draws\": %" PRIu64 ", \"dispatches\": %" PRIu64
                          ", \"first_present\": %" PRIu64 ", \"last_present\": %" PRIu64 ", \"prewarm\": \"%s\"}",
                          rows.empty() ? "" : ", ", hash, e.draws, e.dispatches, e.first_present, e.last_present,
                          p.c_str());
            rows += b;
        }
        std::string by_json;
        for (const auto& [name, count] : by) {
            by_json += (by_json.empty() ? "\"" : ", \"") + name + "\": " + std::to_string(count);
        }
        std::lock_guard<std::mutex> lock(mu_);
        return "{\"total\": " + std::to_string(total_) + ", \"tracked\": " + std::to_string(map_.size()) +
               ", \"other\": " + std::to_string(other_) + ", \"top\": [" + rows + "], \"by_prewarm\": {" + by_json +
               "}}";
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        map_.clear();
        total_ = other_ = 0;
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Entry> map_;
    uint64_t total_ = 0;
    uint64_t other_ = 0;
};

inline PipelinePendingTable& pipeline_pending_table() {
    static PipelinePendingTable t;
    return t;
}

}  // namespace playgta6::gpu

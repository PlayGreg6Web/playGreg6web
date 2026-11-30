// Per shader-hash table of what became of the draws / dispatches the native executor was handed: executed,
// or skipped by reason (pipeline failed / still pending / quarantined / invalid bind group), with the
// first / last present index they happened in. A draw is recorded against each of its stage hashes
// (vertex and fragment; a dispatch against its compute hash), so one hash answers "does anything using this
// shader draw?" and the totals of different hashes overlap. Lets an agent check whether a pipeline really
// draws without inferring it from the failure lists.
// Bounded: the kMaxHashes heaviest hashes are tracked (BoundedHashCounts, space-saving), evicted ones
// accumulate in "other". Hashes named with --watch-pipeline are held outside that table, so they are
// always tracked (and always listed, zeros included), and the first executed draw of each is reported
// to the caller of record() once.
#pragma once

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/phase_hash_counts.h"

namespace playgta6::gpu {

class PipelineDrawTable {
public:
    enum class Outcome : uint8_t { Executed, PipelineFailed, PipelinePending, Quarantined, InvalidBindGroup, Count };
    static constexpr size_t kOutcomes = static_cast<size_t>(Outcome::Count);
    using Table = d3d12_guest::BoundedHashCounts<kOutcomes>;
    using Counts = d3d12_guest::HashCounts<kOutcomes>;
    static constexpr size_t kMaxHashes = Table::kMaxHashes;
    static constexpr size_t kReportEntries = 64;  // top entries listed in the boot report

    static const char* outcome_name(size_t o) {
        switch (static_cast<Outcome>(o)) {
        case Outcome::Executed: return "executed";
        case Outcome::PipelineFailed: return "pipeline_failed";
        case Outcome::PipelinePending: return "pipeline_pending";
        case Outcome::Quarantined: return "quarantined";
        case Outcome::InvalidBindGroup: return "invalid_bind_group";
        case Outcome::Count: break;
        }
        return "?";
    }

    // Parses one `--watch-pipeline` value: a hash (`0x...` or bare hex), or several separated by commas.
    static bool parse_hashes(const std::string& text, std::vector<uint64_t>* out, std::string* err) {
        size_t pos = 0;
        while (pos <= text.size()) {
            size_t end = text.find(',', pos);
            if (end == std::string::npos) end = text.size();
            const std::string item = text.substr(pos, end - pos);
            pos = end + 1;
            if (item.empty()) continue;
            const char* s = item.c_str();
            if (item.size() > 2 && item[0] == '0' && (item[1] == 'x' || item[1] == 'X')) s += 2;
            char* stop = nullptr;
            const uint64_t v = std::strtoull(s, &stop, 16);
            if (*s == '\0' || *s == '-' || *s == '+' || *stop != '\0' || v == 0) {
                if (err) *err = "--watch-pipeline: not a shader hash: '" + item + "'";
                return false;
            }
            out->push_back(v);
        }
        if (out->empty()) {
            if (err) *err = "--watch-pipeline: no hash given";
            return false;
        }
        return true;
    }

    // Always tracks `hash` from now on (idempotent).
    void watch(uint64_t hash) {
        std::lock_guard<std::mutex> lock(mu_);
        watched_.try_emplace(hash);
    }
    bool has_watch() const {
        std::lock_guard<std::mutex> lock(mu_);
        return !watched_.empty();
    }

    // Records one draw (or dispatch) against one stage hash. `present` is the present index. Returns true
    // exactly once per watched hash: on its first executed draw / dispatch (the caller logs it).
    bool record(uint64_t hash, Outcome outcome, bool dispatch, uint64_t present) {
        if (hash == 0) return false;
        std::lock_guard<std::mutex> lock(mu_);
        const size_t o = static_cast<size_t>(outcome);
        if (!watched_.empty()) {
            auto it = watched_.find(hash);
            if (it != watched_.end()) {
                Watched& w = it->second;
                ++(dispatch ? w.counts.dispatches : w.counts.draws)[o];
                w.first = w.first == Table::kNoTick ? present : std::min(w.first, present);
                w.last = w.last == Table::kNoTick ? present : std::max(w.last, present);
                if (outcome == Outcome::Executed && !w.announced) {
                    w.announced = true;
                    return true;
                }
                return false;
            }
        }
        table_.add(hash, o, dispatch, 1, present);
        return false;
    }

    // Forgets the counts; the watch list stays.
    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        table_.clear();
        for (auto& w : watched_) w.second = Watched{};
    }

    size_t tracked() const {
        std::lock_guard<std::mutex> lock(mu_);
        return table_.tracked();
    }

    // One tracked hash's counters as the report prints them (also the unit-test view).
    struct Row {
        uint64_t hash = 0;
        Counts counts;
        uint64_t first_present = Table::kNoTick, last_present = Table::kNoTick;
        uint64_t floor = 0;
        bool watched = false;
        uint64_t executed_draws() const { return counts.draws[0]; }
        uint64_t executed_dispatches() const { return counts.dispatches[0]; }
        uint64_t skipped(size_t o) const { return counts.draws[o] + counts.dispatches[o]; }
    };
    // The row of a hash (watched or tracked); false = not tracked.
    bool find(uint64_t hash, Row* out) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (auto w = watched_.find(hash); w != watched_.end()) {
            *out = Row{hash, w->second.counts, w->second.first, w->second.last, 0, true};
            return true;
        }
        const auto& m = table_.entries();
        if (auto it = m.find(hash); it != m.end()) {
            *out = Row{hash, it->second.counts, it->second.first_tick, it->second.last_tick, it->second.floor, false};
            return true;
        }
        return false;
    }
    uint64_t evictions() const {
        std::lock_guard<std::mutex> lock(mu_);
        return table_.evictions();
    }

    // {"tracked","max_hashes","evicted","other":{draws,dispatches},
    //  "watched":[row...] (every --watch-pipeline hash, zeros included),
    //  "entries":[row...] (top kReportEntries by total)}; row = {hash,draws,dispatches (executed),
    //  skipped:{reason:count},first_present,last_present,undercount_max?}.
    std::string json() const {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<Row> watched;
        for (const auto& w : watched_) watched.push_back({w.first, w.second.counts, w.second.first, w.second.last, 0, true});
        std::sort(watched.begin(), watched.end(), [](const Row& a, const Row& b) { return a.hash < b.hash; });
        std::string o = "{\"tracked\": " + std::to_string(table_.tracked()) + ", \"max_hashes\": " +
                        std::to_string(kMaxHashes) + ", \"evicted\": " + std::to_string(table_.evictions()) +
                        ", \"other\": {\"draws\": " + std::to_string(table_.other().sum_draws()) +
                        ", \"dispatches\": " + std::to_string(table_.other().sum_dispatches()) + "}, \"watched\": [";
        for (size_t i = 0; i < watched.size(); ++i) o += (i ? ", " : "") + row_json(watched[i]);
        o += "], \"entries\": [";
        const auto v = table_.sorted();
        for (size_t i = 0; i < v.size() && i < kReportEntries; ++i) {
            o += (i ? ", " : "") +
                 row_json({v[i].first, v[i].second.counts, v[i].second.first_tick, v[i].second.last_tick,
                           v[i].second.floor, false});
        }
        return o + "]}";
    }

private:
    struct Watched {
        Counts counts;
        uint64_t first = Table::kNoTick, last = Table::kNoTick;
        bool announced = false;
    };

    static std::string row_json(const Row& r) {
        char b[160];
        std::snprintf(b, sizeof b, "{\"hash\": \"0x%016" PRIx64 "\", \"draws\": %" PRIu64 ", \"dispatches\": %" PRIu64,
                      r.hash, r.executed_draws(), r.executed_dispatches());
        std::string o = b;
        o += ", \"skipped\": {";
        bool first = true;
        for (size_t i = 1; i < kOutcomes; ++i) {
            if (r.skipped(i) == 0) continue;
            o += std::string(first ? "" : ", ") + "\"" + outcome_name(i) + "\": " + std::to_string(r.skipped(i));
            first = false;
        }
        o += "}, \"first_present\": " +
             (r.first_present == Table::kNoTick ? std::string("null") : std::to_string(r.first_present)) +
             ", \"last_present\": " +
             (r.last_present == Table::kNoTick ? std::string("null") : std::to_string(r.last_present));
        if (r.floor) o += ", \"undercount_max\": " + std::to_string(r.floor);
        return o + "}";
    }

    mutable std::mutex mu_;
    Table table_;
    std::unordered_map<uint64_t, Watched> watched_;
};

inline PipelineDrawTable& pipeline_draw_table() {
    static PipelineDrawTable t;
    return t;
}

}  // namespace playgta6::gpu

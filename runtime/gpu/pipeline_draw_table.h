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
// A shader has two identities: the pack / native key the executor sees (what record() is keyed by) and the
// DXIL id the sidecar / pack tables and #663 lists use. note_alias() (called when the guest resolves a DXIL
// stage to its pack key) links them, so a watch given as either one follows the same pipeline, and every
// row of the report lists the DXIL ids that resolve to its hash.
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

    // Always tracks `hash` from now on (idempotent): a pack / native key or a DXIL id. A DXIL id not yet
    // linked by note_alias() is held under its own value and joins its pack key once linked.
    void watch(uint64_t hash) {
        if (hash == 0) return;
        std::lock_guard<std::mutex> lock(mu_);
        Watched& w = watched_entry_locked(canonical_locked(hash));
        if (std::find(w.requested.begin(), w.requested.end(), hash) == w.requested.end()) w.requested.push_back(hash);
    }

    // Links a DXIL id to the pack / native key its stage resolved to (idempotent; no-op when they are the
    // same value). A watch held under the DXIL id moves to the key, with its counts.
    void note_alias(uint64_t dxil, uint64_t key) {
        if (dxil == 0 || key == 0 || dxil == key) return;
        std::lock_guard<std::mutex> lock(mu_);
        auto [it, fresh] = dxil_to_key_.try_emplace(dxil, key);
        if (!fresh) {
            if (it->second == key) return;
            auto& old = key_to_dxil_[it->second];
            old.erase(std::remove(old.begin(), old.end(), dxil), old.end());
            it->second = key;
        }
        key_to_dxil_[key].push_back(dxil);
        auto moved = watched_.find(dxil);
        if (moved == watched_.end()) return;
        Watched src = std::move(moved->second);
        watched_.erase(moved);
        Watched& dst = watched_entry_locked(key);
        for (size_t o = 0; o < kOutcomes; ++o) {
            dst.counts.draws[o] += src.counts.draws[o];
            dst.counts.dispatches[o] += src.counts.dispatches[o];
        }
        if (src.first != Table::kNoTick) dst.first = dst.first == Table::kNoTick ? src.first : std::min(dst.first, src.first);
        if (src.last != Table::kNoTick) dst.last = dst.last == Table::kNoTick ? src.last : std::max(dst.last, src.last);
        dst.announced = dst.announced || src.announced;
        for (uint64_t r : src.requested) {
            if (std::find(dst.requested.begin(), dst.requested.end(), r) == dst.requested.end()) dst.requested.push_back(r);
        }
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
            if (it == watched_.end()) {
                // A DXIL id with a known pack key counts against that key's watch.
                if (auto a = dxil_to_key_.find(hash); a != dxil_to_key_.end()) it = watched_.find(a->second);
            }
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
        for (auto& w : watched_) {
            Watched fresh;
            fresh.requested = std::move(w.second.requested);
            w.second = std::move(fresh);
        }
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
        std::vector<uint64_t> dxil_ids;   // the DXIL ids that resolve to `hash` (note_alias)
        std::vector<uint64_t> watch_ids;  // the --watch-pipeline values that landed on this row, when not just `hash`
        uint64_t executed_draws() const { return counts.draws[0]; }
        uint64_t executed_dispatches() const { return counts.dispatches[0]; }
        uint64_t skipped(size_t o) const { return counts.draws[o] + counts.dispatches[o]; }
    };
    // The row of a hash or DXIL id (watched or tracked); false = not tracked.
    bool find(uint64_t hash, Row* out) const {
        std::lock_guard<std::mutex> lock(mu_);
        const uint64_t key = canonical_locked(hash);
        if (auto w = watched_.find(key); w != watched_.end()) {
            *out = watched_row_locked(key, w->second);
            return true;
        }
        const auto& m = table_.entries();
        if (auto it = m.find(key); it != m.end()) {
            *out = tracked_row_locked(key, it->second);
            return true;
        }
        return false;
    }
    uint64_t evictions() const {
        std::lock_guard<std::mutex> lock(mu_);
        return table_.evictions();
    }
    // The pack / native key a DXIL id resolved to (note_alias); any other hash comes back unchanged.
    uint64_t pack_key_of(uint64_t hash) const {
        std::lock_guard<std::mutex> lock(mu_);
        return canonical_locked(hash);
    }

    // {"tracked","max_hashes","evicted","other":{draws,dispatches},
    //  "watched":[row...] (every --watch-pipeline hash, zeros included),
    //  "entries":[row...] (top kReportEntries by total)}; row = {hash,draws,dispatches (executed),
    //  skipped:{reason:count},first_present,last_present,dxil_ids:[the DXIL ids resolving to hash],
    //  watch?:[the --watch-pipeline values that landed here, when not just hash],undercount_max?}.
    std::string json() const {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<Row> watched;
        for (const auto& w : watched_) watched.push_back(watched_row_locked(w.first, w.second));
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
                 row_json(tracked_row_locked(v[i].first, v[i].second));
        }
        return o + "]}";
    }

private:
    struct Watched {
        Counts counts;
        uint64_t first = Table::kNoTick, last = Table::kNoTick;
        bool announced = false;
        std::vector<uint64_t> requested;  // the --watch-pipeline values that resolve to this entry
    };

    // `hash` as the executor keys it: a DXIL id with a known pack key maps to that key.
    uint64_t canonical_locked(uint64_t hash) const {
        const auto it = dxil_to_key_.find(hash);
        return it != dxil_to_key_.end() ? it->second : hash;
    }
    // The watch entry of `key`, created on first use; counts the table already holds for it move in.
    Watched& watched_entry_locked(uint64_t key) {
        auto [it, fresh] = watched_.try_emplace(key);
        if (fresh) {
            Table::Entry e;
            if (table_.take(key, &e)) {
                it->second.counts = e.counts;
                it->second.first = e.first_tick;
                it->second.last = e.last_tick;
            }
        }
        return it->second;
    }
    std::vector<uint64_t> dxil_ids_locked(uint64_t key) const {
        const auto it = key_to_dxil_.find(key);
        return it != key_to_dxil_.end() ? it->second : std::vector<uint64_t>{};
    }
    Row watched_row_locked(uint64_t key, const Watched& w) const {
        Row r{key, w.counts, w.first, w.last, 0, true};
        r.dxil_ids = dxil_ids_locked(key);
        for (uint64_t id : w.requested) {
            if (id != key) r.watch_ids.push_back(id);
        }
        return r;
    }
    Row tracked_row_locked(uint64_t key, const Table::Entry& e) const {
        Row r{key, e.counts, e.first_tick, e.last_tick, e.floor, false};
        r.dxil_ids = dxil_ids_locked(key);
        return r;
    }
    static void ids_json(std::string& o, const std::vector<uint64_t>& ids) {
        o += "[";
        for (size_t i = 0; i < ids.size(); ++i) {
            char b[32];
            std::snprintf(b, sizeof b, "%s\"0x%016" PRIx64 "\"", i ? ", " : "", ids[i]);
            o += b;
        }
        o += "]";
    }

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
        o += ", \"dxil_ids\": ";
        ids_json(o, r.dxil_ids);
        if (!r.watch_ids.empty()) {
            o += ", \"watch\": ";
            ids_json(o, r.watch_ids);
        }
        if (r.floor) o += ", \"undercount_max\": " + std::to_string(r.floor);
        return o + "}";
    }

    mutable std::mutex mu_;
    Table table_;
    std::unordered_map<uint64_t, Watched> watched_;  // by pack / native key (an unlinked DXIL id: by itself)
    std::unordered_map<uint64_t, uint64_t> dxil_to_key_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> key_to_dxil_;
};

inline PipelineDrawTable& pipeline_draw_table() {
    static PipelineDrawTable t;
    return t;
}

}  // namespace playgta6::gpu

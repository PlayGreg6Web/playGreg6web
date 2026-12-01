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
    // The inline modules (text hashes) the submit dispatched.
    std::vector<uint64_t> inline_hashes() const {
        std::vector<uint64_t> v;
        for (const auto& [k, p] : pipes_)
            if (!k.hash && k.inline_hash) v.push_back(k.inline_hash);
        return v;
    }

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

// A runtime helper's WGSL (an inline module) in one line, so a loss record's "inline" text hash can be told
// apart without the text: its declarations (@group / const / struct lines), the @compute line and the first
// statement of the entry point, joined by " | " and cut to max_chars.
inline std::string inline_wgsl_signature(const std::string& text, size_t max_chars = 360) {
    std::string o;
    bool in_entry = false;
    size_t at = 0;
    while (at < text.size() && o.size() < max_chars) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        size_t b = at, e = nl;
        while (b < e && (text[b] == ' ' || text[b] == '\t')) ++b;
        while (e > b && (text[e - 1] == ' ' || text[e - 1] == '\t' || text[e - 1] == '\r')) --e;
        const std::string line = text.substr(b, e - b);
        at = nl + 1;
        if (line.empty()) continue;
        bool keep = false;
        if (in_entry) {
            keep = true;  // the entry point's first statement
            in_entry = false;
        } else if (line.rfind("@group", 0) == 0 || line.rfind("const ", 0) == 0 || line.rfind("struct ", 0) == 0 ||
                   line.rfind("@compute", 0) == 0) {
            keep = true;
            in_entry = line.rfind("@compute", 0) == 0 && line.find("fn ") != std::string::npos;
        } else if (line.rfind("fn cs_main(", 0) == 0 || line.rfind("fn main(", 0) == 0) {
            keep = true;
            in_entry = true;
        }
        if (!keep) continue;
        if (!o.empty()) o += " | ";
        o += line;
    }
    if (o.size() > max_chars) o.resize(max_chars);
    return o;
}

// The GPU-busy time of each completed submit and their distribution. Submits run in order, so submit i keeps
// the GPU busy from max(its submit time, the previous completion) to its completion; time spent waiting behind
// an earlier submit is not its own. (Measured on the CPU from OnSubmittedWorkDone: an upper bound that also
// holds the callback's latency.) Pure logic.
class SubmitGpuTimes {
public:
    // Bucket upper edges (ms); the last bucket is ">= the last edge".
    static constexpr uint64_t kEdgesMs[] = {1, 4, 16, 50, 100, 250, 500, 1000, 2000};
    static constexpr size_t kBuckets = sizeof(kEdgesMs) / sizeof(kEdgesMs[0]) + 1;

    // Submit made at submit_ns finished at done_ns; returns its busy time.
    uint64_t note(uint64_t submit_ns, uint64_t done_ns) {
        const uint64_t from = std::max(submit_ns, last_done_ns_);
        const uint64_t busy = done_ns > from ? done_ns - from : 0;
        last_done_ns_ = std::max(last_done_ns_, done_ns);
        size_t b = 0;
        while (b + 1 < kBuckets && busy >= kEdgesMs[b] * 1000000ull) ++b;
        ++counts_[b];
        ++total_;
        busy_ns_ += busy;
        max_ns_ = std::max(max_ns_, busy);
        if (busy >= kSlowMs * 1000000ull) ++slow_;
        return busy;
    }
    // A lost device / recovery: the next completion starts a new timeline.
    void reset_timeline() { last_done_ns_ = 0; }
    uint64_t max_ns() const { return max_ns_; }
    // Submits that kept the GPU busy for >= kSlowMs (half a TDR: the ones worth splitting).
    static constexpr uint64_t kSlowMs = 1000;
    uint64_t slow() const { return slow_; }
    uint64_t count(size_t bucket) const { return bucket < kBuckets ? counts_[bucket] : 0; }
    uint64_t total() const { return total_; }

    // {"submits": n, "busy_ms": t, "max_ms": m, "buckets": {"<1ms": a, "<4ms": b, ..., ">=2000ms": z}}
    std::string json() const {
        std::string o = "{\"submits\": " + std::to_string(total_) + ", \"busy_ms\": " + std::to_string(busy_ns_ / 1000000ull) +
                        ", \"max_ms\": " + std::to_string(max_ns_ / 1000000ull) + ", \"buckets\": {";
        for (size_t b = 0; b < kBuckets; ++b) {
            if (b) o += ", ";
            o += b + 1 < kBuckets ? "\"<" + std::to_string(kEdgesMs[b]) + "ms\": "
                                  : "\">=" + std::to_string(kEdgesMs[kBuckets - 2]) + "ms\": ";
            o += std::to_string(counts_[b]);
        }
        return o + "}}";
    }

private:
    uint64_t counts_[kBuckets] = {};
    uint64_t total_ = 0, busy_ns_ = 0, max_ns_ = 0, last_done_ns_ = 0, slow_ = 0;
};

// Why the passes encoded so far should be submitted now (at a pass boundary), or None. The estimate is a sum
// over the open submit's passes of a per-timing-key GPU time: the average (avg_budget_ns, the throughput
// budget) and the recent worst case (worst_budget_ns: a submit whose passes all hit their bad case together
// must still stay well under the ~2 s TDR, even when the average says it is cheap). The count triggers need no
// measurement: a submit of max_passes passes or max_indirect indirect dispatches / draws is cut whatever the
// estimate says (a pack9 submit of ~3,250 passes was estimated at 15 ms and ran over 2 s). 0 disables a
// trigger; the first that fires wins, in this order: average, worst case, passes, indirect, direct dispatches
// (max_dispatches counts the direct compute dispatches; a pack9 submit of 171-258 passes ran 2.4-3.4 s although
// its passes averaged ~1 ms: the cost is data-dependent, so fewer dispatches per submit bounds the unlucky one).
enum class SubmitSplit : uint8_t { None, AvgBudget, WorstCase, CountPasses, CountIndirect, CountDispatches };
inline SubmitSplit submit_split_trigger(uint64_t avg_budget_ns, uint64_t avg_est_ns, uint64_t worst_budget_ns, uint64_t worst_est_ns,
                                        uint64_t max_passes = 0, uint64_t passes = 0, uint64_t max_indirect = 0,
                                        uint64_t indirect = 0, uint64_t max_dispatches = 0, uint64_t dispatches = 0) {
    if (avg_budget_ns && avg_est_ns >= avg_budget_ns) return SubmitSplit::AvgBudget;
    if (worst_budget_ns && worst_est_ns >= worst_budget_ns) return SubmitSplit::WorstCase;
    if (max_passes && passes >= max_passes) return SubmitSplit::CountPasses;
    if (max_indirect && indirect >= max_indirect) return SubmitSplit::CountIndirect;
    if (max_dispatches && dispatches >= max_dispatches) return SubmitSplit::CountDispatches;
    return SubmitSplit::None;
}

// A compute pass that already holds `max_dispatches` dispatches ends before the next one (0 = never): the pass
// boundary is where the submit budgets can cut inside what the title recorded as one pass.
inline bool compute_pass_split_wanted(uint32_t max_dispatches, uint32_t dispatches_in_pass) {
    return max_dispatches != 0 && dispatches_in_pass >= max_dispatches;
}

// ---- breadcrumbs: which pass of a lost submit was running ----
//
// With breadcrumbs on, every pass is submitted on its own, so the oldest incomplete submit of a loss is the first
// unfinished pass (a GPU-written finished-pass marker would be cheaper, but a lost device fails the map that reads
// it back). This log keeps each submit's pass table to name it: per pass its kind, timing key and the compute
// dispatches in it, in order.
struct BreadcrumbPass {
    bool compute = false;
    uint64_t key = 0;  // the pass's timing key (its first pipeline)
    uint32_t first_dispatch = 0;  // into BreadcrumbSubmit::dispatches
    uint32_t dispatches = 0, indirect = 0, draws = 0;
};
struct BreadcrumbDispatch {
    SubPipeKey key;
    bool indirect = false;
};
struct BreadcrumbSubmit {
    uint64_t seq = 0;
    std::vector<BreadcrumbPass> passes;
    std::vector<BreadcrumbDispatch> dispatches;
    bool truncated = false;  // more dispatches than kMaxDispatches: the later ones are only counted per pass
};

class BreadcrumbLog {
public:
    static constexpr size_t kMaxDispatches = size_t{1} << 16;  // listed per submit
    static constexpr size_t kMaxSubmits = 64;                  // kept (the in-flight record's capacity)

    // A dispatch in the open pass of the submit being built.
    void note_dispatch(const SubPipeKey& key, bool indirect) {
        ++open_dispatches_;
        if (indirect) ++open_indirect_;
        if (cur_.dispatches.size() < kMaxDispatches) cur_.dispatches.push_back({key, indirect});
        else cur_.truncated = true;
    }
    // The open pass ended.
    void end_pass(bool compute, uint64_t key, uint32_t draws) {
        BreadcrumbPass p;
        p.compute = compute;
        p.key = key;
        p.first_dispatch = static_cast<uint32_t>(cur_.dispatches.size() - std::min<size_t>(open_dispatches_, cur_.dispatches.size()));
        p.dispatches = open_dispatches_;
        p.indirect = open_indirect_;
        p.draws = draws;
        open_dispatches_ = open_indirect_ = 0;
        cur_.passes.push_back(p);
    }
    // The submit being built was submitted as `seq`.
    void seal(uint64_t seq) {
        cur_.seq = seq;
        submits_.push_back(std::move(cur_));
        cur_ = BreadcrumbSubmit{};
        open_dispatches_ = open_indirect_ = 0;
        while (submits_.size() > kMaxSubmits) submits_.pop_front();
    }
    // Submit `seq` finished: it and everything older is complete.
    void complete(uint64_t seq) {
        while (!submits_.empty() && submits_.front().seq <= seq) submits_.pop_front();
    }
    void clear() {
        submits_.clear();
        cur_ = BreadcrumbSubmit{};
        open_dispatches_ = open_indirect_ = 0;
    }
    size_t open_passes() const { return cur_.passes.size(); }
    const std::deque<BreadcrumbSubmit>& submits() const { return submits_; }
    const BreadcrumbSubmit* find(uint64_t seq) const {
        for (const BreadcrumbSubmit& s : submits_)
            if (s.seq == seq) return &s;
        return nullptr;
    }

    // One pass as JSON: kind, key, counts, and with `list` its dispatches in order (at most 256).
    static std::string pass_json(const BreadcrumbSubmit& sub, size_t index, bool list) {
        const BreadcrumbPass& p = sub.passes[index];
        std::string o = "{\"index\": " + std::to_string(index) + ", \"kind\": \"" + (p.compute ? "compute" : "render") +
                        "\", \"key\": \"" + inflight_hash_hex(p.key) + "\", \"dispatches\": " + std::to_string(p.dispatches) +
                        ", \"indirect\": " + std::to_string(p.indirect) + ", \"draws\": " + std::to_string(p.draws);
        if (list && p.dispatches) {
            constexpr size_t kMaxListed = 256;
            o += ", \"dispatch_list\": [";
            const size_t end = std::min<size_t>(sub.dispatches.size(), size_t{p.first_dispatch} + p.dispatches);
            size_t n = 0;
            for (size_t i = p.first_dispatch; i < end && n < kMaxListed; ++i, ++n) {
                if (n) o += ", ";
                const BreadcrumbDispatch& d = sub.dispatches[i];
                o += "{\"cs\": \"" + inflight_hash_hex(d.key.hash) + "\"";
                if (!d.key.hash && d.key.inline_hash) o += ", \"inline\": \"" + inflight_hash_hex(d.key.inline_hash) + "\"";
                if (d.indirect) o += ", \"indirect\": true";
                o += "}";
            }
            o += "]";
        }
        return o + "}";
    }

    // The loss record of one submit: its passes (the first is the one in flight when it is the oldest incomplete
    // submit), the first 8 with their dispatches listed.
    static std::string json(const BreadcrumbSubmit& sub) {
        constexpr size_t kMaxPasses = 8;
        std::string o = "{\"seq\": " + std::to_string(sub.seq) + ", \"passes\": " + std::to_string(sub.passes.size()) +
                        (sub.truncated ? ", \"dispatches_truncated\": true" : "") + ", \"pass_list\": [";
        for (size_t i = 0; i < sub.passes.size() && i < kMaxPasses; ++i) {
            if (i) o += ", ";
            o += pass_json(sub, i, true);
        }
        return o + "]}";
    }

private:
    BreadcrumbSubmit cur_;
    uint32_t open_dispatches_ = 0, open_indirect_ = 0;
    std::deque<BreadcrumbSubmit> submits_;
};

}  // namespace playgta6::gpu::native_exec

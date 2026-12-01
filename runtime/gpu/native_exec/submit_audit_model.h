// Native executor: the per-submit estimate audit. cut() splits a submit on an ESTIMATE of its GPU time (summed
// per-pass timings, gpu_time); the audit puts each submit's estimates next to what it really took, measured two
// ways: the GPU timestamps of its timed passes (summed, and first begin -> last end) and the CPU-side
// submit -> OnSubmittedWorkDone time. The CPU time only lands when the executor next processes events, so it
// also keeps a lower bound: the time up to the poll BEFORE the one that saw the completion (the GPU was not done
// by then). An estimate that under-predicts shows as timestamps >> estimate; a callback that came late shows as
// busy >> busy_min. Pure logic, no GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace playgta6::gpu::native_exec {

struct SubmitAuditRow {
    uint64_t seq = 0, frame = 0;
    uint64_t passes = 0, cold = 0, draws = 0, dispatches = 0, indirect = 0;  // cold: passes with no timing of their key
    uint64_t est_ns = 0, est_worst_ns = 0;                                    // cut()'s average / recent-worst sums
    uint64_t timed = 0, ts_sum_ns = 0, ts_first_ns = 0, ts_last_ns = 0;       // GPU timestamps of its timed passes
    uint64_t busy_ns = 0, busy_min_ns = 0;                                    // CPU-side: up to the callback / the poll before
    bool done = false, live = false;
    uint64_t ts_span_ns() const { return ts_last_ns > ts_first_ns ? ts_last_ns - ts_first_ns : 0; }
};

class SubmitAudit {
public:
    static constexpr size_t kRing = 4096;  // submits waiting for their timestamps (a frame's slot resolves later)
    static constexpr size_t kTop = 12;
    static constexpr uint64_t kSlowNs = 1000ull * 1000000ull;

    SubmitAudit() : ring_(kRing) {}

    // track_submit: the submit's estimates and work counts (seq rising by one).
    void submitted(const SubmitAuditRow& r) {
        SubmitAuditRow& slot = ring_[r.seq % kRing];
        if (slot.live) finish(slot);
        slot = r;
        slot.timed = slot.ts_sum_ns = slot.ts_first_ns = slot.ts_last_ns = slot.busy_ns = slot.busy_min_ns = 0;
        slot.done = false;
        slot.live = true;
    }
    // A timed pass of submit `seq` ran from begin_ns to end_ns (GPU clock).
    void timed_pass(uint64_t seq, uint64_t begin_ns, uint64_t end_ns) {
        SubmitAuditRow* r = find(seq);
        if (!r || end_ns <= begin_ns) return;
        r->ts_first_ns = r->timed ? std::min(r->ts_first_ns, begin_ns) : begin_ns;
        r->ts_last_ns = std::max(r->ts_last_ns, end_ns);
        r->ts_sum_ns += end_ns - begin_ns;
        ++r->timed;
    }
    // submit_done: its CPU-side busy time and the lower bound.
    void completed(uint64_t seq, uint64_t busy_ns, uint64_t busy_min_ns) {
        SubmitAuditRow* r = find(seq);
        if (!r) return;
        r->busy_ns = busy_ns;
        r->busy_min_ns = std::min(busy_min_ns, busy_ns);
        r->done = true;
    }
    // Every open row is counted as it stands (a lost device: they get no more data; the report).
    void flush() {
        for (SubmitAuditRow& r : ring_)
            if (r.live) {
                finish(r);
                r = SubmitAuditRow{};
            }
    }

    uint64_t slow_busy() const { return slow_busy_; }
    uint64_t slow_busy_min() const { return slow_busy_min_; }
    uint64_t slow_span() const { return slow_span_; }
    const std::vector<SubmitAuditRow>& top_busy() const { return top_busy_; }
    const std::vector<SubmitAuditRow>& top_span() const { return top_span_; }

    // {"submits", "slow_busy", "slow_busy_min", "slow_span", "fully_timed": {submits, est_ms, est_worst_ms, ts_sum_ms,
    //  ts_span_ms, busy_ms}, "under_estimated": n, "top_busy": [row...], "top_span": [row...]}. Flushes the open rows.
    std::string json() {
        flush();
        auto ms = [](uint64_t ns) { return std::to_string(ns / 1000000ull); };
        auto rows = [&](const std::vector<SubmitAuditRow>& v) {
            std::string o = "[";
            for (const SubmitAuditRow& r : v) {
                if (o.size() > 1) o += ", ";
                o += "{\"seq\": " + std::to_string(r.seq) + ", \"frame\": " + std::to_string(r.frame) +
                     ", \"passes\": " + std::to_string(r.passes) + ", \"cold\": " + std::to_string(r.cold) +
                     ", \"timed\": " + std::to_string(r.timed) + ", \"draws\": " + std::to_string(r.draws) +
                     ", \"dispatches\": " + std::to_string(r.dispatches) + ", \"indirect\": " + std::to_string(r.indirect) +
                     ", \"est_ms\": " + ms(r.est_ns) + ", \"est_worst_ms\": " + ms(r.est_worst_ns) +
                     ", \"ts_sum_ms\": " + ms(r.ts_sum_ns) + ", \"ts_span_ms\": " + ms(r.ts_span_ns()) +
                     ", \"busy_ms\": " + ms(r.busy_ns) + ", \"busy_min_ms\": " + ms(r.busy_min_ns) + "}";
            }
            return o + "]";
        };
        return "{\"submits\": " + std::to_string(submits_) + ", \"slow_busy\": " + std::to_string(slow_busy_) +
               ", \"slow_busy_min\": " + std::to_string(slow_busy_min_) + ", \"slow_span\": " + std::to_string(slow_span_) +
               ", \"fully_timed\": {\"submits\": " + std::to_string(full_) + ", \"est_ms\": " + ms(full_est_) +
               ", \"est_worst_ms\": " + ms(full_worst_) + ", \"ts_sum_ms\": " + ms(full_sum_) +
               ", \"ts_span_ms\": " + ms(full_span_) + ", \"busy_ms\": " + ms(full_busy_) +
               "}, \"under_estimated\": " + std::to_string(under_) + ", \"top_busy\": " + rows(top_busy_) +
               ", \"top_span\": " + rows(top_span_) + "}";
    }

private:
    SubmitAuditRow* find(uint64_t seq) {
        SubmitAuditRow& r = ring_[seq % kRing];
        return r.live && r.seq == seq ? &r : nullptr;
    }
    static void offer(std::vector<SubmitAuditRow>& top, const SubmitAuditRow& r, uint64_t (*key)(const SubmitAuditRow&)) {
        if (top.size() == kTop && key(top.back()) >= key(r)) return;
        auto at = std::find_if(top.begin(), top.end(), [&](const SubmitAuditRow& t) { return key(t) < key(r); });
        top.insert(at, r);
        if (top.size() > kTop) top.pop_back();
    }
    void finish(const SubmitAuditRow& r) {
        ++submits_;
        if (r.busy_ns >= kSlowNs) ++slow_busy_;
        if (r.busy_min_ns >= kSlowNs) ++slow_busy_min_;
        if (r.ts_span_ns() >= kSlowNs) ++slow_span_;
        if (r.passes && r.timed == r.passes) {
            ++full_;
            full_est_ += r.est_ns;
            full_worst_ += r.est_worst_ns;
            full_sum_ += r.ts_sum_ns;
            full_span_ += r.ts_span_ns();
            full_busy_ += r.busy_ns;
            if (r.ts_sum_ns > r.est_worst_ns) ++under_;  // even the worst case was below what its passes took
        }
        offer(top_busy_, r, [](const SubmitAuditRow& x) { return x.busy_ns; });
        offer(top_span_, r, [](const SubmitAuditRow& x) { return x.ts_span_ns(); });
    }

    std::vector<SubmitAuditRow> ring_;
    std::vector<SubmitAuditRow> top_busy_, top_span_;
    uint64_t submits_ = 0, slow_busy_ = 0, slow_busy_min_ = 0, slow_span_ = 0, under_ = 0;
    uint64_t full_ = 0, full_est_ = 0, full_worst_ = 0, full_sum_ = 0, full_span_ = 0, full_busy_ = 0;
};

}  // namespace playgta6::gpu::native_exec

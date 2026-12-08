#pragma once

// Time series of the GPU memory budget for the boot report (#2419): once a second the monitor thread
// of guest/boot.cpp records the texture budget's use against its cap, the pinned / non-evictable /
// evictable split, the executor's buffer bytes, Dawn's allocator heaps, the OS-reported GPU local
// usage the browser-parity guard checks, and how many LRU evictions happened since the previous row.
// Reporting only: it reads the same counters the budget and the guard keep and never changes them.
//
// Pure logic (no platform calls), unit-tested in tests/test_budget_series.cpp.

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace playgta6::guest {

struct BudgetSeriesSample {
    uint64_t t_ms = 0;
    uint64_t tex_used = 0, tex_budget = 0, tex_pending = 0;
    uint64_t pinned = 0, non_evictable = 0, evictable = 0;
    uint64_t buffers = 0;
    uint64_t dawn_allocated = 0, dawn_used = 0;
    uint64_t gpu_local = 0;
    uint64_t lru_evictions = 0;  // running total; the series reports the change since the previous row
    uint64_t lru_rematerialized = 0;  // running total, reported the same way
};

// Rows past this many are dropped (a 10 minute boot is 600).
constexpr size_t kBudgetSeriesMaxRows = 3600;

class BudgetSeries {
public:
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        rows_.clear();
        prev_evictions_ = 0;
        prev_rematerialized_ = 0;
        dropped_ = 0;
    }
    void observe(const BudgetSeriesSample& s) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (rows_.size() >= kBudgetSeriesMaxRows) {
            ++dropped_;
            return;
        }
        Row r;
        r.s = s;
        r.evictions = s.lru_evictions >= prev_evictions_ ? s.lru_evictions - prev_evictions_ : 0;
        prev_evictions_ = s.lru_evictions;
        r.rematerialized =
            s.lru_rematerialized >= prev_rematerialized_ ? s.lru_rematerialized - prev_rematerialized_ : 0;
        prev_rematerialized_ = s.lru_rematerialized;
        rows_.push_back(r);
    }
    // `{"columns": [...], "rows": [[...], ...], "dropped": N}`; `null` when nothing was sampled.
    std::string json() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (rows_.empty()) {
            return "null";
        }
        std::string o =
            "{\"columns\": [\"t_ms\", \"tex_used\", \"tex_budget\", \"tex_pending\", \"pinned\", \"non_evictable\", "
            "\"evictable\", \"buffers\", \"dawn_allocated\", \"dawn_used\", \"gpu_local\", \"evictions\", "
            "\"rematerialized\"], \"rows\": [";
        bool first = true;
        for (const Row& r : rows_) {
            const BudgetSeriesSample& s = r.s;
            const uint64_t v[] = {s.t_ms,         s.tex_used,       s.tex_budget, s.tex_pending,
                                  s.pinned,       s.non_evictable,  s.evictable,  s.buffers,
                                  s.dawn_allocated, s.dawn_used,    s.gpu_local,  r.evictions, r.rematerialized};
            o += first ? "[" : ", [";
            first = false;
            for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); ++i) {
                o += (i == 0 ? "" : ", ") + std::to_string(v[i]);
            }
            o += "]";
        }
        return o + "], \"dropped\": " + std::to_string(dropped_) + "}";
    }
    size_t rows() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return rows_.size();
    }

private:
    struct Row {
        BudgetSeriesSample s;
        uint64_t evictions = 0;
        uint64_t rematerialized = 0;
    };
    mutable std::mutex mutex_;
    std::vector<Row> rows_;
    uint64_t prev_evictions_ = 0;
    uint64_t prev_rematerialized_ = 0;
    uint64_t dropped_ = 0;
};

}  // namespace playgta6::guest

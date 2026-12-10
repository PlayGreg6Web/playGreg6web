#pragma once

// Per-second I/O and wait timeline for the browser boot report (#2419): once a second one row with what the
// guest's load phase waited on in that second - file reads (count, bytes, summed latency, peak reads in
// flight), DirectStorage requests (submitted / completed / failed, bytes delivered) and guest Sleep / finite
// timed waits (count, requested vs actual ms, timed-out waits). Without it a boot report only has whole-run
// totals and cannot say whether a slow phase was I/O-bound, timer-bound or CPU-bound.
//
// Reporting only: the counters are the ones the I/O and wait paths already keep (plus two relaxed atomics
// per file read), nothing here changes what a read or a wait does. Rows come from maybe_sample(), which any
// of those paths may call: it is one relaxed load and a compare until a second has passed, then one thread
// wins the interval and takes the row. The series is bounded (kMaxRows).
//
// This header is pure logic with no platform calls and no link dependency (the sampler is a registered hook),
// so host_sleep.cpp and the unit test (tests/test_io_timeline.cpp) use it as is. The glue that gathers the
// totals from the runtime is os/io_timeline.cpp.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace playgta6::os::io_timeline {

// Running totals since process start, in microseconds where time is involved.
struct Totals {
    uint64_t file_reads = 0, file_read_bytes = 0, file_read_latency_us = 0, file_read_errors = 0;
    uint64_t ds_submitted = 0, ds_completed = 0, ds_failed = 0, ds_bytes = 0;
    uint64_t sleep_calls = 0, sleep_req_us = 0, sleep_act_us = 0;
    uint64_t wait_calls = 0, wait_req_us = 0, wait_act_us = 0, wait_timed_out = 0;
    uint64_t file_inflight_peak = 0;  // peak reads in flight since the previous sample (not a running total)
};

// Rows past this many are dropped (a 20 minute boot is 1200; the early rows are the ones a load analysis needs).
constexpr size_t kMaxRows = 1200;
constexpr int64_t kIntervalMs = 1000;

class Series {
public:
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        rows_.clear();
        prev_ = Totals{};
        prev_t_ms_ = 0;
        dropped_ = 0;
    }
    // Adds the row for the interval ending at `t_ms` (boot clock) from the change in `now` since the previous call.
    void observe(uint64_t t_ms, const Totals& now) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (rows_.size() >= kMaxRows) {
            ++dropped_;
            return;
        }
        Row r;
        r.t_ms = t_ms;
        r.dt_ms = t_ms >= prev_t_ms_ ? t_ms - prev_t_ms_ : 0;
        r.rd_n = delta(now.file_reads, prev_.file_reads);
        r.rd_bytes = delta(now.file_read_bytes, prev_.file_read_bytes);
        r.rd_lat_ms = ms(delta(now.file_read_latency_us, prev_.file_read_latency_us));
        r.rd_max_inflight = now.file_inflight_peak;
        r.rd_err = delta(now.file_read_errors, prev_.file_read_errors);
        r.ds_sub = delta(now.ds_submitted, prev_.ds_submitted);
        r.ds_done = delta(now.ds_completed, prev_.ds_completed);
        r.ds_fail = delta(now.ds_failed, prev_.ds_failed);
        r.ds_bytes = delta(now.ds_bytes, prev_.ds_bytes);
        r.sl_n = delta(now.sleep_calls, prev_.sleep_calls);
        r.sl_req_ms = ms(delta(now.sleep_req_us, prev_.sleep_req_us));
        r.sl_act_ms = ms(delta(now.sleep_act_us, prev_.sleep_act_us));
        r.tw_n = delta(now.wait_calls, prev_.wait_calls);
        r.tw_req_ms = ms(delta(now.wait_req_us, prev_.wait_req_us));
        r.tw_act_ms = ms(delta(now.wait_act_us, prev_.wait_act_us));
        r.tw_timeout = delta(now.wait_timed_out, prev_.wait_timed_out);
        prev_ = now;
        prev_t_ms_ = t_ms;
        rows_.push_back(r);
    }
    // `{"interval_ms": 1000, "columns": [...], "rows": [[...], ...], "dropped": N}`; `null` when nothing was sampled.
    std::string json() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (rows_.empty()) {
            return "null";
        }
        std::string o = "{\"interval_ms\": " + std::to_string(kIntervalMs) +
                        ", \"columns\": [\"t_ms\", \"dt_ms\", \"rd_n\", \"rd_bytes\", \"rd_lat_ms\", \"rd_max_inflight\", "
                        "\"rd_err\", \"ds_sub\", \"ds_done\", \"ds_fail\", \"ds_bytes\", \"sl_n\", \"sl_req_ms\", "
                        "\"sl_act_ms\", \"tw_n\", \"tw_req_ms\", \"tw_act_ms\", \"tw_timeout\"], \"rows\": [";
        o.reserve(o.size() + rows_.size() * 96);
        bool first = true;
        for (const Row& r : rows_) {
            const uint64_t v[] = {r.t_ms,   r.dt_ms,  r.rd_n,     r.rd_bytes, r.rd_lat_ms,  r.rd_max_inflight,
                                  r.rd_err, r.ds_sub, r.ds_done,  r.ds_fail,  r.ds_bytes,   r.sl_n,
                                  r.sl_req_ms, r.sl_act_ms, r.tw_n, r.tw_req_ms, r.tw_act_ms, r.tw_timeout};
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
        uint64_t t_ms = 0, dt_ms = 0;
        uint64_t rd_n = 0, rd_bytes = 0, rd_lat_ms = 0, rd_max_inflight = 0, rd_err = 0;
        uint64_t ds_sub = 0, ds_done = 0, ds_fail = 0, ds_bytes = 0;
        uint64_t sl_n = 0, sl_req_ms = 0, sl_act_ms = 0;
        uint64_t tw_n = 0, tw_req_ms = 0, tw_act_ms = 0, tw_timeout = 0;
    };
    // A counter that went backwards (a reset between runs) is 0 for that row, never a wrapped delta.
    static uint64_t delta(uint64_t now, uint64_t before) { return now >= before ? now - before : 0; }
    static uint64_t ms(uint64_t us) { return (us + 500) / 1000; }

    mutable std::mutex mutex_;
    std::vector<Row> rows_;
    Totals prev_;
    uint64_t prev_t_ms_ = 0;
    uint64_t dropped_ = 0;
};

// File reads through the HTTPFS client (every guest file read and DirectStorage's file layer end up there).
struct FileReadCounters {
    std::atomic<uint64_t> reads{0}, bytes{0}, latency_us{0}, errors{0};
    std::atomic<uint32_t> inflight{0};
    std::atomic<uint32_t> inflight_peak{0};  // since the last sample (the sampler resets it to the current value)
};

inline FileReadCounters& file_read_counters() {
    static FileReadCounters c;
    return c;
}

using SamplerFn = void (*)();
inline std::atomic<SamplerFn>& sampler_hook() {
    static std::atomic<SamplerFn> hook{nullptr};
    return hook;
}
inline std::atomic<int64_t>& next_sample_ns() {
    static std::atomic<int64_t> next{0};
    return next;
}

// Calls the registered sampler at most once per kIntervalMs, from whichever thread gets here first.
inline void maybe_sample() {
    const int64_t now =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t next = next_sample_ns().load(std::memory_order_relaxed);
    if (now < next) {
        return;
    }
    if (!next_sample_ns().compare_exchange_strong(next, now + kIntervalMs * 1000000, std::memory_order_relaxed)) {
        return;  // another thread took this interval
    }
    if (SamplerFn fn = sampler_hook().load(std::memory_order_acquire)) {
        fn();
    }
}

// One logical file read (all its chunks): counts it, tracks reads in flight and its latency. Construct before the
// read, call done(bytes or a negative error) once, or let the destructor count it as an error.
class FileReadScope {
public:
    FileReadScope() : t0_(std::chrono::steady_clock::now()) {
        FileReadCounters& c = file_read_counters();
        const uint32_t n = c.inflight.fetch_add(1, std::memory_order_relaxed) + 1;
        uint32_t peak = c.inflight_peak.load(std::memory_order_relaxed);
        while (n > peak && !c.inflight_peak.compare_exchange_weak(peak, n, std::memory_order_relaxed)) {
        }
    }
    ~FileReadScope() {
        if (!done_) {
            done(-1);
        }
    }
    FileReadScope(const FileReadScope&) = delete;
    FileReadScope& operator=(const FileReadScope&) = delete;

    void done(int64_t result) {
        if (done_) {
            return;
        }
        done_ = true;
        FileReadCounters& c = file_read_counters();
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0_).count();
        c.reads.fetch_add(1, std::memory_order_relaxed);
        c.latency_us.fetch_add(us > 0 ? static_cast<uint64_t>(us) : 0, std::memory_order_relaxed);
        if (result < 0) {
            c.errors.fetch_add(1, std::memory_order_relaxed);
        } else {
            c.bytes.fetch_add(static_cast<uint64_t>(result), std::memory_order_relaxed);
        }
        c.inflight.fetch_sub(1, std::memory_order_relaxed);
        maybe_sample();
    }

private:
    std::chrono::steady_clock::time_point t0_;
    bool done_ = false;
};

// The runtime's series (os/io_timeline.cpp): `null` until the first row; sample_now() takes a row unconditionally.
std::string json();
void sample_now();
void reset();

}  // namespace playgta6::os::io_timeline

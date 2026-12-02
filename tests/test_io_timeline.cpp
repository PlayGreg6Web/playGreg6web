// Per-second I/O and wait timeline of the boot report (os/io_timeline.h, #2419).

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "os/host_sleep.h"
#include "os/io_timeline.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_io_timeline.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

using namespace playgta6::os;
using io_timeline::Series;
using io_timeline::Totals;

bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

}  // namespace

int main() {
    // Rows are the change since the previous row; the in-flight peak is the interval's own value.
    {
        Series series;
        CHECK(series.json() == "null");
        Totals t;
        t.file_reads = 10;
        t.file_read_bytes = 4096;
        t.file_read_latency_us = 25000;  // 25 ms
        t.file_inflight_peak = 3;
        t.ds_submitted = 5;
        t.ds_completed = 4;
        t.ds_failed = 1;
        t.ds_bytes = 8192;
        t.sleep_calls = 7;
        t.sleep_req_us = 7000;
        t.sleep_act_us = 16000;
        t.wait_calls = 2;
        t.wait_req_us = 2000;
        t.wait_act_us = 2500;
        t.wait_timed_out = 1;
        series.observe(1000, t);
        t.file_reads = 15;
        t.file_read_bytes = 5096;
        t.file_read_latency_us = 25400;
        t.file_inflight_peak = 1;
        t.sleep_calls = 7;  // no sleeps this second
        series.observe(2000, t);
        const std::string j = series.json();
        CHECK(has(j, "\"columns\": [\"t_ms\", \"dt_ms\", \"rd_n\", \"rd_bytes\", \"rd_lat_ms\", \"rd_max_inflight\""));
        CHECK(has(j, "[1000, 1000, 10, 4096, 25, 3, 0, 5, 4, 1, 8192, 7, 7, 16, 2, 2, 3, 1]"));
        CHECK(has(j, "[2000, 1000, 5, 1000, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"));
        CHECK(has(j, "\"dropped\": 0"));
        CHECK(series.rows() == 2);
    }
    // A counter that went backwards (a reset) is 0 for that row; a late sample has its real dt_ms.
    {
        Series series;
        Totals t;
        t.file_reads = 9;
        series.observe(1000, t);
        t.file_reads = 2;
        series.observe(3500, t);
        const std::string j = series.json();
        CHECK(has(j, "[3500, 2500, 0, 0, 0, 0, 0,"));
    }
    // The series is bounded; later rows are counted, not stored.
    {
        Series series;
        Totals t;
        for (uint64_t i = 1; i <= io_timeline::kMaxRows + 5; ++i) {
            t.file_reads = i;
            series.observe(i * 1000, t);
        }
        CHECK(series.rows() == io_timeline::kMaxRows);
        CHECK(has(series.json(), "\"dropped\": 5"));
        series.reset();
        CHECK(series.json() == "null");
    }
    // File read scope: counts reads, bytes, errors and the peak number in flight.
    {
        io_timeline::FileReadCounters& c = io_timeline::file_read_counters();
        const uint64_t reads0 = c.reads.load(), bytes0 = c.bytes.load(), err0 = c.errors.load();
        c.inflight_peak.store(0);
        {
            io_timeline::FileReadScope a;
            io_timeline::FileReadScope b;
            CHECK(c.inflight.load() == 2);
            a.done(100);
            b.done(-5);
            b.done(7);  // a second done() is ignored
        }
        { io_timeline::FileReadScope dropped; }  // leaving without done() counts as an error
        CHECK(c.inflight.load() == 0);
        CHECK(c.inflight_peak.load() == 2);
        CHECK(c.reads.load() == reads0 + 3);
        CHECK(c.bytes.load() == bytes0 + 100);
        CHECK(c.errors.load() == err0 + 2);
    }
    // maybe_sample runs the hook at most once per interval, from exactly one of many racing threads.
    {
        static std::atomic<int> calls{0};
        calls = 0;
        io_timeline::next_sample_ns().store(0);
        io_timeline::sampler_hook().store([] { calls.fetch_add(1); });
        std::vector<std::thread> threads;
        for (int i = 0; i < 8; ++i) {
            threads.emplace_back([] {
                for (int k = 0; k < 1000; ++k) io_timeline::maybe_sample();
            });
        }
        for (auto& t : threads) t.join();
        CHECK(calls.load() == 1);  // (the loops finish well inside one interval)
        io_timeline::sampler_hook().store(nullptr);
    }
    // The wait totals the timeline differences: sleeps, and signalled + timed-out waits together.
    {
        using namespace std::chrono;
        host_sleep::reset_guest_sleep_stats();
        host_sleep::reset_guest_timed_wait_stats();
        host_sleep::record_guest_sleep(milliseconds(1), milliseconds(3));
        host_sleep::record_guest_timed_wait(10, milliseconds(10), true);
        host_sleep::record_guest_timed_wait(20, milliseconds(4), false);
        const host_sleep::GuestWaitTotals w = host_sleep::guest_wait_totals();
        CHECK(w.sleep_calls == 1 && w.sleep_req_us == 1000 && w.sleep_act_us == 3000);
        CHECK(w.wait_calls == 2 && w.wait_req_us == 30000 && w.wait_act_us == 14000 && w.wait_timed_out == 1);
    }
    if (g_failures == 0) {
        std::puts("test_io_timeline: OK");
    }
    return g_failures == 0 ? 0 : 1;
}

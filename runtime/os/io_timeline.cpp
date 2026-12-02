// Per-second I/O and wait timeline: gathers the running totals for the series in os/io_timeline.h.

#include "os/io_timeline.h"

#include "guest/boot.h"
#include "os/host_sleep.h"
#include "os/xbox_scarlett_guest.h"

namespace playgta6::os::io_timeline {

namespace {

Series& series() {
    static Series s;
    return s;
}

const bool g_registered = [] {
    sampler_hook().store(&sample_now, std::memory_order_release);
    return true;
}();

}  // namespace

void sample_now() {
    (void)g_registered;
    FileReadCounters& f = file_read_counters();
    Totals t;
    t.file_reads = f.reads.load(std::memory_order_relaxed);
    t.file_read_bytes = f.bytes.load(std::memory_order_relaxed);
    t.file_read_latency_us = f.latency_us.load(std::memory_order_relaxed);
    t.file_read_errors = f.errors.load(std::memory_order_relaxed);
    // The next interval's peak starts at what is in flight now.
    t.file_inflight_peak = f.inflight_peak.exchange(f.inflight.load(std::memory_order_relaxed), std::memory_order_relaxed);
    const scarlett::guest_api::DStorageStats ds = scarlett::guest_api::dstorage_stats();
    t.ds_submitted = ds.requests_submitted;
    t.ds_completed = ds.requests_completed;
    t.ds_failed = ds.requests_failed;
    t.ds_bytes = ds.bytes_delivered;
    const host_sleep::GuestWaitTotals w = host_sleep::guest_wait_totals();
    t.sleep_calls = w.sleep_calls;
    t.sleep_req_us = w.sleep_req_us;
    t.sleep_act_us = w.sleep_act_us;
    t.wait_calls = w.wait_calls;
    t.wait_req_us = w.wait_req_us;
    t.wait_act_us = w.wait_act_us;
    t.wait_timed_out = w.wait_timed_out;
    series().observe(guest::boot_elapsed_ms(), t);
}

std::string json() {
    std::string o = series().json();
    if (o.size() < 2 || o.back() != '}') {
        return o;  // "null": nothing sampled yet
    }
    o.pop_back();
    return o + ", \"milestones\": " + guest::boot_milestones_json() + "}";
}

void reset() { series().reset(); }

}  // namespace playgta6::os::io_timeline

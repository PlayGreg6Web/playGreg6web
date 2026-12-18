// LivePump (gpu/native_exec/live_pump.h): the bounded queue between the submit thread and the
// executor thread, backpressure, window close and focus forwarding, with a fake executor.
// No GPU, no Dawn.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gpu/native_exec/compile_cap_model.h"
#include "gpu/native_exec/inflight_model.h"
#include "gpu/native_exec/journal_queue_model.h"
#include "gpu/native_exec/live_pump.h"
#include "gpu/native_exec/native_executor.h"
#include "gpu/native_exec/pipeline_compile_policy.h"
#include "gpu/native_exec/pipeline_replay_model.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/pipeline_prewarm_host.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_live_pump.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu::native_exec;
using namespace std::chrono_literals;

// Waits until `cond` holds (10 s at most). The tests used fixed sleeps for "the other thread got
// there by now", which fails on an oversubscribed CI runner where a thread can wait longer than
// that for its first time slice.
template <class F>
bool wait_until(F cond) {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!cond()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

// State shared with the test body (the executor itself lives on the pump thread).
struct Shared {
    std::mutex m;
    std::vector<uint8_t> first_bytes;  // first byte of every executed batch, in order
    std::thread::id exec_thread, create_thread, destroy_thread;
    std::atomic<bool> gate{true};      // false = execute() blocks (a slow executor)
    std::atomic<bool> close{false};    // poll() returns false
    std::atomic<bool> focus{false};
    std::atomic<int> waits{0};
    std::atomic<int> entered_execute{0};
    std::atomic<bool> destroyed{false};
};

struct FakeExecutor {
    explicit FakeExecutor(Shared* s) : sh(s) { sh->create_thread = std::this_thread::get_id(); }
    ~FakeExecutor() {
        sh->destroy_thread = std::this_thread::get_id();
        sh->destroyed = true;
    }
    uint32_t execute(const uint8_t* data, size_t len) {
        ++sh->entered_execute;
        while (!sh->gate.load()) std::this_thread::sleep_for(1ms);
        std::lock_guard<std::mutex> lock(sh->m);
        sh->exec_thread = std::this_thread::get_id();
        sh->first_bytes.push_back(data[0]);
        return len > 1 ? 1u : 0u;  // pretend multi-byte batches carry a Present
    }
    bool poll() { return !sh->close.load(); }
    bool window_focused() const { return sh->focus.load(); }
    void wait_idle() { ++sh->waits; }
    Shared* sh;
};

using Pump = LivePump<FakeExecutor>;

bool start(Pump& pump, Shared& sh, std::function<void()> on_close = {}, std::function<void(bool)> on_focus = {}) {
    std::string error;
    return pump.start([&sh](std::string*) { return std::make_unique<FakeExecutor>(&sh); }, std::move(on_close),
                      std::move(on_focus), &error);
}

template <class P>
void submit_byte(P& p, uint8_t b, size_t len = 2) {
    std::vector<uint8_t> v(len, b);
    p.submit(v.data(), v.size());
}

void test_order_and_threads() {
    Shared sh;
    Pump pump;
    CHECK(start(pump, sh));
    for (uint8_t i = 0; i < 50; ++i) submit_byte(pump, i);
    pump.flush();
    const LivePumpStats s = pump.stats();
    CHECK(s.submitted == 50 && s.executed == 50 && s.presents == 50);
    CHECK(s.blocked_submits == 0);
    pump.stop();
    CHECK(sh.first_bytes.size() == 50);
    for (size_t i = 0; i < sh.first_bytes.size(); ++i) CHECK(sh.first_bytes[i] == i);
    // The executor is created, used and destroyed on the pump thread, never on the caller's.
    CHECK(sh.create_thread != std::this_thread::get_id());
    CHECK(sh.create_thread == sh.exec_thread && sh.exec_thread == sh.destroy_thread);
    CHECK(sh.destroyed.load() && sh.waits.load() == 1);
    CHECK(!pump.window_closed());
}

void test_backpressure_blocks_and_counts() {
    Shared sh;
    sh.gate = false;
    LivePumpOptions opt;
    opt.max_queued_batches = 4;
    Pump pump(opt);
    CHECK(start(pump, sh));
    std::atomic<int> accepted{0};
    std::thread producer([&] {
        for (uint8_t i = 0; i < 20; ++i) {
            submit_byte(pump, i);
            ++accepted;
        }
    });
    // One batch is inside the stuck execute(), 4 are queued: the producer must be stopped there.
    CHECK(wait_until([&] { return accepted.load() == 5 && pump.stats().blocked_now == 1; }));
    std::this_thread::sleep_for(120ms);  // (still stopped, and the in-flight times below grow past 100 ms)
    CHECK(accepted.load() == 5);
    CHECK(pump.stats().max_queue_depth == 4);
    // The in-flight snapshot shows the never-ending wait and batch (the totals do not yet).
    const LivePumpStats stuck = pump.stats();
    CHECK(stuck.blocked_now == 1 && stuck.blocked_now_ns >= 100'000'000ull);
    CHECK(stuck.queued_now == 4 && stuck.executing_ns >= 100'000'000ull);
    CHECK(pump.stats_json().find("\"executing_ms\": ") != std::string::npos);
    sh.gate = true;
    producer.join();
    pump.flush();
    const LivePumpStats s = pump.stats();
    CHECK(s.blocked_now == 0 && s.blocked_now_ns == 0 && s.queued_now == 0 && s.executing_ns == 0);
    CHECK(s.executed == 20 && s.dropped_after_close == 0);  // nothing is dropped, only delayed
    CHECK(s.blocked_submits >= 1 && s.blocked_ns > 0);
    CHECK(s.max_queue_depth <= 4);
    pump.stop();
    for (size_t i = 0; i < sh.first_bytes.size(); ++i) CHECK(sh.first_bytes[i] == i);
}

// idle(): false while a batch executes or waits in the queue, true again once the executor is between
// batches (the pipeline prewarm builds only then, so it never queues ahead of the guest).
void test_idle_tracks_queue_and_execution() {
    Shared sh;
    Pump pump;
    CHECK(start(pump, sh));
    CHECK(pump.idle());
    sh.gate = false;
    submit_byte(pump, 1);
    submit_byte(pump, 2);
    CHECK(!pump.idle());  // one queued or executing, the other queued
    CHECK(wait_until([&] { return sh.entered_execute.load() >= 1; }));
    CHECK(!pump.idle());  // stuck inside execute()
    sh.gate = true;
    pump.flush();
    CHECK(wait_until([&] { return pump.idle(); }));
    pump.stop();
    CHECK(pump.idle());
}

void test_byte_bound_and_oversized_batch() {
    Shared sh;
    sh.gate = false;
    LivePumpOptions opt;
    opt.max_queued_batches = 100;
    opt.max_queued_bytes = 1000;
    Pump pump(opt);
    CHECK(start(pump, sh));
    submit_byte(pump, 0, 10);  // taken by the stuck executor
    CHECK(wait_until([&] { return pump.stats().queued_now == 0; }));
    submit_byte(pump, 1, 5000);  // oversized: admitted into an empty queue, never deadlocks
    std::atomic<bool> done{false};
    std::thread producer([&] {
        submit_byte(pump, 2, 10);  // 5000 queued already: waits
        done = true;
    });
    CHECK(wait_until([&] { return pump.stats().blocked_now == 1; }));
    CHECK(!done.load());
    sh.gate = true;
    producer.join();
    pump.flush();
    CHECK(pump.stats().executed == 3 && pump.stats().blocked_submits == 1);
    pump.stop();
}

void test_close_unblocks_and_requests_shutdown() {
    Shared sh;
    LivePumpOptions opt;
    opt.max_queued_batches = 2;
    opt.idle_poll_ms = 2;
    Pump pump(opt);
    std::atomic<int> closes{0};
    std::thread::id close_thread;
    CHECK(start(pump, sh, [&] {
        ++closes;
        close_thread = std::this_thread::get_id();
    }));
    sh.gate = false;  // executor stuck, producer fills the queue and blocks
    std::atomic<int> accepted{0};
    std::thread producer([&] {
        for (uint8_t i = 0; i < 100; ++i) {
            submit_byte(pump, i);
            ++accepted;
        }
    });
    CHECK(wait_until([&] { return sh.entered_execute.load() >= 1 && pump.stats().blocked_now == 1; }));
    CHECK(accepted.load() < 100);
    sh.close = true;  // the user closes the window
    sh.gate = true;
    producer.join();  // must not hang: the dead consumer releases the blocked submitter
    CHECK(pump.window_closed());
    pump.stop();
    CHECK(closes.load() == 1 && close_thread != std::this_thread::get_id());
    const LivePumpStats s = pump.stats();
    CHECK(s.window_closed && s.dropped_after_close + s.executed + s.discarded_on_close == 100);
    submit_byte(pump, 1);  // after close: returns at once, counted
    CHECK(pump.stats().dropped_after_close == s.dropped_after_close + 1);
    CHECK(sh.destroyed.load());
}

void test_focus_forwarding() {
    Shared sh;
    LivePumpOptions opt;
    opt.idle_poll_ms = 2;
    Pump pump(opt);
    std::mutex m;
    std::vector<bool> changes;
    CHECK(start(pump, sh, {}, [&](bool f) {
        std::lock_guard<std::mutex> l(m);
        changes.push_back(f);
    }));
    auto changes_size = [&] {
        std::lock_guard<std::mutex> l(m);
        return changes.size();
    };
    CHECK(wait_until([&] { return changes_size() >= 1; }));
    sh.focus = true;  // picked up by the idle poll, no batches needed
    CHECK(wait_until([&] { return changes_size() >= 2; }));
    sh.focus = false;
    CHECK(wait_until([&] { return changes_size() >= 3; }));
    pump.stop();
    std::lock_guard<std::mutex> l(m);
    CHECK(changes.size() == 3);  // initial state, gained, lost: reported only on change
    if (changes.size() == 3) CHECK(!changes[0] && changes[1] && !changes[2]);
}

void test_create_failure() {
    Pump pump;
    std::string error;
    CHECK(!pump.start(
        [](std::string* e) -> std::unique_ptr<FakeExecutor> {
            *e = "no adapter";
            return nullptr;
        },
        {}, {}, &error));
    CHECK(error == "no adapter");
    pump.stop();  // harmless on a pump that never ran
}

void test_stop_drains_and_stats_json() {
    Shared sh;
    sh.gate = false;
    Pump pump;
    CHECK(start(pump, sh));
    for (uint8_t i = 0; i < 6; ++i) submit_byte(pump, i);
    std::thread releaser([&] {
        std::this_thread::sleep_for(50ms);
        sh.gate = true;
    });
    pump.stop();  // everything accepted before stop is executed
    releaser.join();
    CHECK(sh.first_bytes.size() == 6);
    const std::string json = pump.stats_json();
    CHECK(json.find("\"submitted\": 6") != std::string::npos);
    CHECK(json.find("\"window_closed\": false") != std::string::npos);
}

void test_tick_hook_runs_on_pump_thread() {
    Shared sh;
    Pump pump;
    std::atomic<int> ticks{0};
    std::thread::id tick_thread;
    std::mutex m;
    pump.set_tick_hook(
        [&](FakeExecutor&) {
            std::lock_guard<std::mutex> lock(m);
            tick_thread = std::this_thread::get_id();
            ++ticks;
        },
        5);
    CHECK(start(pump, sh));
    CHECK(wait_until([&] { return ticks.load() >= 2; }));
    pump.stop();
    CHECK(ticks.load() >= 2);
    CHECK(tick_thread == sh.create_thread);
}

// A guest blocked behind a stuck executor (backpressure) must be released by abort(): the --max-ms
// deadline of a live run cannot wait for the executor.
void test_abort_releases_blocked_submit() {
    Shared sh;
    sh.gate = false;
    LivePumpOptions opt;
    opt.max_queued_batches = 2;
    Pump pump(opt);
    CHECK(start(pump, sh));
    std::atomic<int> returned{0};
    std::thread producer([&] {
        for (uint8_t i = 0; i < 10; ++i) {
            submit_byte(pump, i);
            ++returned;
        }
    });
    // Wait until batch 0 is inside the stuck execute(), batches 1..2 are queued (returned == 3),
    // and batch 3 is parked on backpressure before calling abort().
    CHECK(wait_until([&] {
        const LivePumpStats st = pump.stats();
        return sh.entered_execute.load() == 1 && returned.load() == 3 && st.queued_now == 2 && st.blocked_now == 1;
    }));
    CHECK(returned.load() == 3);  // 1 inside execute(), 2 queued, the 4th is blocked
    pump.abort();
    producer.join();              // would hang without abort()
    CHECK(returned.load() == 10);
    const LivePumpStats s = pump.stats();
    CHECK(s.discarded_on_close == 2);
    CHECK(s.dropped_after_close >= 1);
    sh.gate = true;               // the batch inside execute() finishes, then the pump exits
    pump.stop();
    CHECK(sh.destroyed.load());
    CHECK(sh.first_bytes.size() == 1);  // nothing queued ran after the abort
}

// --live-executor: the executor has no window (no window_focused(), poll() never reports a close).
// The pump must run the same path: order, presents counted, no close, on_focus never called, clean stop.
struct HeadlessExecutor {
    explicit HeadlessExecutor(Shared* s) : sh(s) {}
    uint32_t execute(const uint8_t* data, size_t len) {
        std::lock_guard<std::mutex> lock(sh->m);
        sh->first_bytes.push_back(data[0]);
        return len > 1 ? 1u : 0u;
    }
    bool poll() { return true; }
    void wait_idle() { ++sh->waits; }
    Shared* sh;
};

void test_headless_live_executor() {
    Shared sh;
    LivePump<HeadlessExecutor> pump;
    std::atomic<int> closes{0}, focus_calls{0};
    std::string error;
    CHECK(pump.start([&sh](std::string*) { return std::make_unique<HeadlessExecutor>(&sh); }, [&] { ++closes; },
                     [&](bool) { ++focus_calls; }, &error));
    for (uint8_t i = 0; i < 20; ++i) submit_byte(pump, i, (i % 4 == 0) ? 1 : 2);  // 15 of the 20 carry a Present
    pump.flush();
    std::this_thread::sleep_for(50ms);
    CHECK(!pump.window_closed());
    CHECK(closes.load() == 0);
    CHECK(focus_calls.load() == 0);
    pump.stop();
    const LivePumpStats s = pump.stats();
    CHECK(s.executed == 20);
    CHECK(s.presents == 15);
    CHECK(!s.window_closed);
    CHECK(s.discarded_on_close == 0 && s.dropped_after_close == 0);
    CHECK(sh.first_bytes.size() == 20);
    for (size_t i = 0; i < sh.first_bytes.size(); ++i) CHECK(sh.first_bytes[i] == i);
}
}  // namespace

// An executor with execute_retained: the pump hands the batch over instead of lending its bytes, so the
// executor can keep it past the call (the off-thread journal) and still read the right bytes later.
struct RetainingExecutor {
    explicit RetainingExecutor(std::vector<std::shared_ptr<const std::vector<uint8_t>>>* k) : kept(k) {}
    uint32_t execute(const uint8_t*, size_t) {
        ++plain;
        return 0;
    }
    uint32_t execute_retained(std::shared_ptr<const std::vector<uint8_t>> batch) {
        kept->push_back(std::move(batch));
        return 1;
    }
    bool poll() { return true; }
    void wait_idle() {}
    std::vector<std::shared_ptr<const std::vector<uint8_t>>>* kept;
    int plain = 0;
};

void test_retained_batches_handed_over() {
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> kept;
    LivePump<RetainingExecutor> pump;
    std::string error;
    CHECK(pump.start([&](std::string*) { return std::make_unique<RetainingExecutor>(&kept); }, {}, {}, &error));
    for (uint8_t i = 1; i <= 20; ++i) submit_byte(pump, i, 100 + i);
    pump.flush();
    CHECK(pump.stats().presents == 20);
    pump.stop();
    CHECK(kept.size() == 20);
    for (size_t i = 0; i < kept.size(); ++i)
        CHECK(kept[i] && kept[i]->size() == 101 + i && kept[i]->front() == i + 1 && kept[i]->back() == i + 1);
}

// The off-thread journal's queue (journal_queue_model.h): items are applied in post order by one consumer
// at a time, and wait_idle (the fence a recovery takes) returns only after everything posted before it was
// applied, including a take() still being applied.
void test_journal_queue_fence() {
    JournalQueue<int> q;
    CHECK(q.idle() && !q.ready() && q.wait_idle() == 0);
    std::vector<int> applied;  // consumer-owned until the fence
    std::atomic<bool> stop{false};
    std::thread consumer([&] {
        std::vector<int> items;
        while (!stop.load()) {
            if (!q.ready()) {
                std::this_thread::sleep_for(1ms);
                continue;
            }
            items.clear();
            if (!q.take(items)) continue;
            std::this_thread::sleep_for(20ms);  // a slow copy
            for (int v : items) applied.push_back(v);
            q.finish();
        }
    });
    for (int round = 0; round < 5; ++round) {
        for (int i = 0; i < 10; ++i) q.post(round * 10 + i);
        const uint64_t waited = q.wait_idle();
        CHECK(waited > 0);  // the consumer was still copying
        CHECK(q.idle() && q.queued() == 0);
        CHECK(applied.size() == static_cast<size_t>((round + 1) * 10));
    }
    for (size_t i = 0; i < applied.size(); ++i) CHECK(applied[i] == static_cast<int>(i));
    stop = true;
    consumer.join();
    // Without a consumer: the owner drains it itself (the executor after the watcher stopped).
    CHECK(q.post(7) == 1 && q.post(8) == 2 && q.ready());
    std::vector<int> rest;
    CHECK(q.take(rest) && rest == std::vector<int>({7, 8}) && !q.idle());
    q.finish();
    CHECK(q.idle() && !q.take(rest));
}

void test_low_backlog_and_prewarm_compile_policies() {
    // LivePump::low_backlog tracks queued batches cleanly while busy.
    Shared sh;
    sh.gate = false;
    Pump pump;
    CHECK(start(pump, sh));
    CHECK(pump.low_backlog(2));
    submit_byte(pump, 1);  // picked up by execute() and blocked on sh.gate
    CHECK(wait_until([&] { return sh.entered_execute.load() == 1; }));
    CHECK(!pump.idle());
    CHECK(pump.low_backlog(2));  // 0 queued while 1 executing
    submit_byte(pump, 2);
    submit_byte(pump, 3);
    CHECK(pump.low_backlog(2));  // 2 queued <= 2
    submit_byte(pump, 4);
    CHECK(!pump.low_backlog(2));  // 3 queued > 2
    sh.gate = true;
    pump.stop();

    // should_fast_sync_for_state: synthetic helpers, tiny <=16 KiB, and hot <=64 KiB shaders bypass
    // Dawn's FIFO when huge compiles run; cold >16 KiB and >64 KiB shaders always stay async.
    constexpr uint64_t kHuge = 128u * 1024u;
    CHECK(!should_fast_sync_for_state(false, false, 40u * 1024u, kHuge, 0u, 1, 6u));
    CHECK(!should_fast_sync_for_state(false, true, 40u * 1024u, kHuge, 0u, 1, 6u));
    CHECK(should_fast_sync_for_state(false, false, 16u * 1024u, kHuge, 1u, 1, 6u));
    CHECK(!should_fast_sync_for_state(false, false, 40u * 1024u, kHuge, 1u, 1, 6u));
    CHECK(should_fast_sync_for_state(false, true, 40u * 1024u, kHuge, 1u, 1, 6u));
    CHECK(should_fast_sync_for_state(false, true, 64u * 1024u, kHuge, 1u, 1, 6u));
    CHECK(!should_fast_sync_for_state(false, true, 96u * 1024u, kHuge, 1u, 1, 6u));
    CHECK(should_fast_sync_for_state(false, false, 16u * 1024u, kHuge, 2u, 2, 6u));
    CHECK(!should_fast_sync_for_state(false, true, 150u * 1024u, kHuge, 2u, 2, 6u));
    CHECK(should_fast_sync_for_state(true, false, 1024u, kHuge, 0u, 3, 6u));

    // prewarm_has_compile_headroom: stays true when 1 compile is active under cap=6, false at cap.
    CHECK(prewarm_has_compile_headroom(1, 6u, 1));
    CHECK(prewarm_has_compile_headroom(5, 6u, 5));
    CHECK(!prewarm_has_compile_headroom(6, 6u, 5));
    CHECK(!prewarm_has_compile_headroom(5, 6u, 6));
    CHECK(prewarm_has_compile_headroom(2, 0u, 2));
    CHECK(!prewarm_has_compile_headroom(2, 0u, static_cast<int64_t>(kBrowserCompileBudget)));

    // Backlog-aware prewarm headroom & warm-cache cold async pipeline cap.
    CHECK(prewarm_has_compile_headroom_with_backlog(4, 6u, 6, 4));   // 2 pipes + 4 queued cold shaders
    CHECK(!prewarm_has_compile_headroom_with_backlog(6, 6u, 6, 4));  // active compiles at cap -> yield
    CHECK(!prewarm_has_compile_headroom_with_backlog(4, 6u, 10, 4)); // pending reached cap + backlog -> yield
    CHECK(effective_async_pipeline_cap_for_cache(6u, 2u, false, false) == 2u);
    CHECK(effective_async_pipeline_cap_for_cache(6u, 2u, false, true) == 3u);
    CHECK(effective_async_pipeline_cap_for_cache(4u, 2u, false, true) == 2u);
    CHECK(effective_async_pipeline_cap_for_cache(6u, 2u, true, true) == 4u);

    // effective_async_pipe_wait_ns: first wait gets 150 ms cap when others wait; after timeout,
    // non-fullscreen polls at 0 ns and fullscreen caps at 5 ms; unlimited stays unlimited.
    constexpr uint64_t k500ms = 500ull * 1000000ull;
    CHECK(effective_async_pipe_wait_ns(k500ms, false, true, 0u) == kAsyncPipeFirstWaitMaxNs);
    CHECK(effective_async_pipe_wait_ns(k500ms, false, false, 0u) == k500ms);
    CHECK(effective_async_pipe_wait_ns(k500ms, true, true, 0u) == k500ms);
    CHECK(effective_async_pipe_wait_ns(k500ms, false, true, 1u) == 0u);
    CHECK(effective_async_pipe_wait_ns(k500ms, true, true, 1u) == kAsyncPipeBackoffFullscreenNs);
    CHECK(effective_async_pipe_wait_ns(~uint64_t{0}, false, true, 5u) == ~uint64_t{0});
    CHECK(effective_async_pipe_wait_ns(0u, true, false, 0u) == 0u);
}

void test_replay_cross_pack_fallback_and_filter() {
    namespace fs = std::filesystem;
    ReplayFile src;
    src.pack_id = 0x1111222233334444ull;
    ReplayModule m_keep{replay_pack_module_key(0xaaa1ull, 0), kReplayModulePack, 0xaaa1ull, 0, {}};
    ReplayModule m_drop{replay_pack_module_key(0xbbb2ull, 0), kReplayModulePack, 0xbbb2ull, 0, {}};
    src.modules = {m_keep, m_drop};
    ReplayPipeline p_keep;
    p_keep.kind = kReplayCompute;
    p_keep.stage = {m_keep.key, 0, "main"};
    ReplayPipeline p_drop;
    p_drop.kind = kReplayCompute;
    p_drop.stage = {m_drop.key, 0, "main"};
    src.records = {encode_replay_pipeline(p_keep), encode_replay_pipeline(p_drop)};
    const std::vector<uint8_t> encoded = encode_replay_file(src);

    // Exact decode rejects another pack_id; fallback decode accepts it and filters by pack hash.
    ReplayFile out;
    std::string err;
    CHECK(!decode_replay_file(encoded.data(), encoded.size(), 0x9999ull, &out, &err, true));
    CHECK(decode_replay_file(encoded.data(), encoded.size(), 0x9999ull, &out, &err, false));
    CHECK(out.records.size() == 2);
    const size_t kept = filter_replay_file_for_pack(&out, [](uint64_t h) { return h == 0xaaa1ull; });
    CHECK(kept == 1 && out.records.size() == 1 && out.modules.size() == 1 && out.modules[0].pack_hash == 0xaaa1ull);

    // find_fallback_replay_file locates sibling replay file in temp dir and ignores .tmp / exact.
    const fs::path dir = fs::temp_directory_path() / "pg6_test_replay_fallback";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const std::string prev = (dir / "pipeline-replay-1111222233334444.pg6r").string();
    const std::string cur = (dir / "pipeline-replay-9999888877776666.pg6r").string();
    const std::string tmp = (dir / "pipeline-replay-ffffffffffffffff.pg6r.tmp").string();
    CHECK(write_replay_file(prev, encoded));
    CHECK(write_replay_file(tmp, encoded));
    CHECK(find_fallback_replay_file(cur) == prev);
    fs::remove_all(dir, ec);
}

void test_wave12_zero_skip_warm_pipeline_scheduling() {
    constexpr uint64_t kH = 128u * 1024u, kC = 256u * 1024u, kG = 512u * 1024u;

    // (a) Full cold-giant slots + main gate at cap=6 MUST NEVER starve warm/small (<256 KiB) or
    // 256..512 KiB verified-warm pipelines (2 reserved fast-lane slots up to hard guard limit 8).
    // Cold/unverified >=512 KiB giants ALWAYS serialize in the cold-heavy lane, while blob-cache-warm
    // verified >=512 KiB RTGI shaders bypass the 1-slot cold-heavy throttle (capped by giant_cap=2).
    CHECK(is_fast_lane_pipeline(10u * 1024u, false, false));
    CHECK(is_fast_lane_pipeline(180u * 1024u, true, false));
    CHECK(is_fast_lane_pipeline(320u * 1024u, true, true));
    CHECK(!is_fast_lane_pipeline(600u * 1024u, true, true));
    CHECK(!is_fast_lane_pipeline(600u * 1024u, true, false));
    CHECK(is_cold_heavy_pipeline(600u * 1024u, true, false, kC, kG));
    CHECK(!is_cold_heavy_pipeline(600u * 1024u, true, true, kC, kG));
    CHECK(is_cold_heavy_pipeline(600u * 1024u, false, true, kC, kG));
    CHECK(is_cold_heavy_pipeline(300u * 1024u, true, false, kC, kG));
    CHECK(!is_cold_heavy_pipeline(300u * 1024u, true, true, kC, kG));
    CHECK(!is_cold_heavy_pipeline(28u * 1024u, false, false, kC, kG));

    // At g_gate=6..7 (cap=6, hard guard limit=8), reserved fast-lane slots admit up to
    // kFastLaneReservedSlots (2); once total in-flight reaches 8, ALL launches are strictly blocked.
    CHECK(!compile_slots_busy_decoupled(15u * 1024u, true, false, 6, 6u, 0u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(!compile_slots_busy_decoupled(15u * 1024u, true, false, 7, 6u, 1u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(compile_slots_busy_decoupled(15u * 1024u, true, false, 7, 6u, 2u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(compile_slots_busy_decoupled(15u * 1024u, true, false, 8, 6u, 0u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    // Under normal gate occupancy (< cap=6), fast-lane expands up to kFastLaneMaxInflight (4).
    CHECK(!compile_slots_busy_decoupled(180u * 1024u, true, true, 3, 6u, 3u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(compile_slots_busy_decoupled(180u * 1024u, true, true, 3, 6u, 4u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    // Cold/unverified giants (>=512 KiB) are blocked when 1 cold heavy is in flight OR gate >= ceiling (4 of 6);
    // warm verified giants bypass cold_heavy throttling up to giant_cap=2 & gate_cap=6.
    CHECK(compile_slots_busy_decoupled(600u * 1024u, true, false, 1, 6u, 0u, 1u, 4u, 1u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(!compile_slots_busy_decoupled(600u * 1024u, true, true, 1, 6u, 0u, 1u, 4u, 1u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(compile_slots_busy_decoupled(600u * 1024u, true, false, 4, 6u, 0u, 0u, 4u, 1u, 0u, 2u, 0u, 2u, kH, kC, kG));
    CHECK(!compile_slots_busy_decoupled(600u * 1024u, true, true, 4, 6u, 0u, 0u, 4u, 1u, 0u, 2u, 0u, 2u, kH, kC, kG));
    CHECK(!compile_slots_busy_decoupled(600u * 1024u, true, false, 3, 6u, 0u, 0u, 4u, 1u, 0u, 2u, 0u, 2u, kH, kC, kG));

    // (b) Strictly per-pipeline-key is_recent_settle_fail() isolation:
    // a cold giant failing settle NEVER suppresses unrelated warm pipelines, and two independent keys
    // do not overwrite each other's settle-fail records.
    PipeStarvationTracker tr;
    const uint64_t giant_key = deferred_slot_track_key(true, 1001u);
    const uint64_t mesh_key = deferred_slot_track_key(true, 2002u);
    const uint64_t lighting_key = deferred_slot_track_key(false, 3003u);
    tr.begin_frame(42u);
    tr.note_settle_fail(giant_key, 42u, 10u, 20u);
    CHECK(tr.is_recent_settle_fail(giant_key, 42u, 10u, 20u));
    CHECK(!tr.is_recent_settle_fail(mesh_key, 42u, 10u, 20u));
    CHECK(!tr.is_recent_settle_fail(lighting_key, 42u, 10u, 20u));
    tr.note_settle_fail(lighting_key, 42u, 10u, 20u);
    CHECK(tr.is_recent_settle_fail(giant_key, 42u, 10u, 20u));  // not clobbered by lighting_key
    CHECK(tr.is_recent_settle_fail(lighting_key, 42u, 10u, 20u));
    CHECK(!tr.is_recent_settle_fail(mesh_key, 42u, 10u, 20u));
    tr.clear_settle_fail(lighting_key);
    CHECK(tr.is_recent_settle_fail(giant_key, 42u, 10u, 20u));
    CHECK(!tr.is_recent_settle_fail(lighting_key, 42u, 10u, 20u));
    CHECK(!tr.is_recent_settle_fail(giant_key, 42u, 11u, 20u));  // gate completion invalidates
    CHECK(!tr.is_recent_settle_fail(giant_key, 43u, 10u, 20u));  // next present invalidates

    // (c) Capture-frame warm drain separated from cold-giant wait cap:
    // 2 stuck cold giants burning 100% of kCaptureColdGiantFrameWaitMaxNs (3s) MUST NOT touch
    // warm_spent_ns, so 1,000+ warm 2ms pipelines still get full CaptureSync drain without skips!
    struct FakeBudget {
        uint64_t normal = 0, prio = 0;
        void charge(bool p, uint64_t ns) noexcept { (p ? prio : normal) += ns; }
    } fb;
    tr.begin_frame(70u);
    for (int i = 0; i < 2; ++i) {
        const auto d_cold = decide_pipe_wait_classified(
            /*dump=*/true, false, /*is_cold_giant=*/true, tr.capture_budgets(), false, 0u, 500000000ull, true, 0u, 0u, 0u);
        CHECK(d_cold.mode == PipeWaitMode::CaptureSync && !d_cold.sync_required);
        CHECK(d_cold.wait_ns == kCaptureColdGiantPipeWaitMaxNs);
        CHECK(d_cold.slot_wait_ns == kCaptureColdGiantSlotWaitMaxNs);
        charge_wait_decision_classified(d_cold.mode, fb, tr, false, /*is_cold_giant=*/true, d_cold.wait_ns);
    }
    CHECK(tr.capture_cold_giant_spent_ns() == kCaptureColdGiantFrameWaitMaxNs);
    CHECK(tr.capture_warm_spent_ns() == 0u);
    // 3rd stuck cold giant fails fast (0 ns wait) instead of stalling capture frame.
    const auto d_cold3 = decide_pipe_wait_classified(true, false, true, tr.capture_budgets(), false, 0u, 500000000ull, true, 0u, 0u, 0u);
    CHECK(d_cold3.mode == PipeWaitMode::Normal && d_cold3.wait_ns == 0u && !d_cold3.sync_required);
    // Meanwhile 1,000 warm 2ms pipelines ALL get full CaptureSync drain (2s total < 12s budget)!
    for (int i = 0; i < 1000; ++i) {
        const auto d_warm = decide_pipe_wait_classified(true, false, /*is_cold_giant=*/false, tr.capture_budgets(), true, 0u, 500000000ull, true, 0u, 0u, 0u);
        CHECK(d_warm.mode == PipeWaitMode::CaptureSync && d_warm.sync_required && d_warm.wait_ns > 0u);
        charge_wait_decision_classified(d_warm.mode, fb, tr, true, /*is_cold_giant=*/false, 2ull * 1000000ull);
    }
    CHECK(tr.capture_warm_spent_ns() == 2000ull * 1000000ull);
    CHECK(tr.capture_warm_spent_ns() < kCaptureWarmFrameWaitMaxNs);

    // (d) TDR-safe fast-sync: tiny hot mesh shaders (<=64 KiB) and verified-warm >96 KiB lighting/fog
    // shaders fast-sync even after cold arrivals burn 100% of cold fast-sync budget; unverified cold
    // giants (>=256 KiB / >=512 KiB) NEVER fast-sync; slow-miss backoff drops >64 KiB back to async.
    CHECK(should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 15u * 1024u, /*warm=*/true, false, true,
                                     false, 1u, 1u, 8, 6u, /*cold_spent=*/kWarmColdFastSyncFrameBudgetNs, 0u, 0u,
                                     kFastSyncFrameBudgetNs, kH));
    CHECK(should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 80u * 1024u, /*warm=*/true, /*vw=*/true,
                                     true, false, 1u, 1u, 8, 6u, kWarmColdFastSyncFrameBudgetNs, 0u, 0u,
                                     kFastSyncFrameBudgetNs, kH));
    // >96 KiB heavy/giant shaders NEVER fast-sync even when verified_warm (a pack update makes them a 30s DXC miss).
    CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 580u * 1024u, /*warm=*/true, /*vw=*/true,
                                      /*shaders_ready=*/true, false, 1u, 1u, 8, 6u, 0u, 0u, 0u, 0u, kH));
    // Unverified >=256 KiB / >=512 KiB cold giant NEVER fast-syncs (even on capture frame!).
    CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, /*capture=*/true, 580u * 1024u, true,
                                      /*vw=*/false, true, false, 0u, 0u, 0, 6u, 0u, 0u, 0u, 0u, kH));
    CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, /*capture=*/true, 300u * 1024u, true,
                                      /*vw=*/false, true, false, 0u, 0u, 0, 6u, 0u, 0u, 0u, 0u, kH));
    // Slow-miss backoff disables >64 KiB sync while keeping tiny <=64 KiB mesh compute fast-sync alive.
    CHECK(!should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 80u * 1024u, true, true, true,
                                      /*slow_miss_backoff=*/true, 1u, 1u, 6, 6u, 0u, 0u, 0u, 0u, kH));
    CHECK(should_fast_sync_decoupled(true, false, false, /*hot=*/true, false, 28u * 1024u, true, false, true,
                                     /*slow_miss_backoff=*/true, 1u, 1u, 6, 6u, 0u, 0u, 0u, 0u, kH));

    // (e) Priority ordering: small mesh compute (<=64 KiB) & warm deferred lighting/tonemap sort ahead
    // of 140 unverified cold giants in BOTH hot and cold deferred queues.
    std::vector<DeferredCand> hot_q;
    for (uint32_t i = 1; i <= 140; ++i) hot_q.push_back({600u * 1024u, 50u, true, i, 0u, false, false, false});
    hot_q.push_back({15u * 1024u, 1u, true, 500u, 0u, /*mesh=*/true, false, false});       // tiny mesh compute
    hot_q.push_back({40u * 1024u, 1u, false, 501u, 0u, false, /*fullscreen=*/true, true}); // tonemap fullscreen
    hot_q.push_back({320u * 1024u, 20u, false, 502u, 0u, false, true, /*vw=*/true});       // warm deferred lighting
    sort_deferred_candidates_v2(hot_q, /*want_hot=*/true, /*warm_cache=*/true, kH);
    CHECK(hot_q[0].id == 500u);  // tiny mesh compute FIRST
    CHECK(hot_q[1].id == 501u);  // fullscreen tonemap SECOND
    CHECK(hot_q[2].id == 502u);  // warm deferred lighting THIRD (ahead of all 140 cold giants!)
    CHECK(hot_q[3].id <= 140u);

    std::vector<DeferredCand> cold_q;
    for (uint32_t i = 1; i <= 140; ++i) cold_q.push_back({600u * 1024u, 0u, true, i, 0u, false, false, false});
    cold_q.push_back({28u * 1024u, 0u, true, 600u, 0u, true, false, false});
    cold_q.push_back({180u * 1024u, 0u, false, 601u, 0u, false, true, true});
    sort_deferred_candidates_v2(cold_q, /*want_hot=*/false, /*warm_cache=*/true, kH);
    CHECK(cold_q[0].id == 600u);  // small mesh compute beats all 140 cold giants
    CHECK(cold_q[1].id == 601u);  // medium warm lighting beats all 140 cold giants

    // (f) ExecLaneCounters resets cleanly on device recovery without touching old shared_ptrs.
    ExecLaneCounters lanes;
    int dev1 = 1, dev2 = 2;
    CHECK(lanes.ensure(&dev1, 0u));
    auto old_fl = lanes.fast_lane;
    old_fl->fetch_add(2u);
    CHECK(lanes.fast_lane_count() == 2u);
    CHECK(lanes.ensure(&dev2, 1u));
    CHECK(lanes.fast_lane_count() == 0u);
    old_fl->fetch_sub(2u);  // late callback from lost dev1 does not corrupt dev2
    CHECK(lanes.fast_lane_count() == 0u);
}

void test_wave13_hard_compile_gate_and_prewarm() {
    constexpr uint64_t kH = 128u * 1024u, kC = 256u * 1024u, kG = 512u * 1024u;
    constexpr uint32_t kCap = 6u;
    constexpr uint32_t kGuardLimit = hard_compile_gate_limit(kCap);
    CHECK(kGuardLimit == kCap + kFastLaneReservedSlots && kGuardLimit == 8u);
    CHECK(hard_compile_gate_limit(0u) == 0u);
    CHECK(compile_gate_hard_allows_launch(7, kCap));
    CHECK(!compile_gate_hard_allows_launch(8, kCap));

    // (1) Flood of 200 fast-lane pipelines NEVER exceeds `gate_cap + kFastLaneReservedSlots` (8)
    // across every initial occupancy (0, 4, 6, 7, 8 background compiles), and >=512 KiB giants
    // stay strictly capped at 1 in-flight and below `cold_giant_gate_ceiling(6) == 4`.
    for (int bg : {0, 4, 6, 7, 8}) {
        CompileGate gate;
        gate.configure(kCap);
        for (int i = 0; i < bg; ++i) gate.begin();
        uint32_t fl_inflight = 0u, ch_inflight = 0u, async_inflight = 0u;
        uint32_t giant_inflight = 0u, huge_inflight = 0u;
        for (int i = 0; i < 200; ++i) {
            const uint64_t sz = (i % 2 == 0) ? (32u * 1024u) : (320u * 1024u);  // small & verified-warm medium
            if (!compile_slots_busy_decoupled(sz, /*warm=*/true, /*vw=*/true, gate.inflight(), gate.cap(),
                                              fl_inflight, ch_inflight, 4u, async_inflight, giant_inflight, 2u,
                                              huge_inflight, 2u, kH, kC, kG)) {
                gate.begin();
                ++fl_inflight;
                ++async_inflight;
            }
            // Interleave cold/unverified >=512 KiB giants.
            if ((i % 4 == 0) &&
                !compile_slots_busy_decoupled(600u * 1024u, /*warm=*/true, /*vw=*/false, gate.inflight(),
                                              gate.cap(), fl_inflight, ch_inflight, 4u, async_inflight,
                                              giant_inflight, 2u, huge_inflight, 2u, kH, kC, kG)) {
                gate.begin();
                ++ch_inflight;
                ++async_inflight;
                ++giant_inflight;
                ++huge_inflight;
            }
            CHECK(gate.inflight() <= static_cast<int64_t>(kGuardLimit));
            CHECK(ch_inflight <= kMaxColdHeavyLaneInflight);
        }
        CHECK(gate.max_inflight() <= static_cast<int64_t>(kGuardLimit));
        if (bg == 6) CHECK(fl_inflight == kFastLaneReservedSlots && gate.max_inflight() == 8);
        if (bg == 7) CHECK(fl_inflight == 1u && gate.max_inflight() == 8);
        if (bg == 8) CHECK(fl_inflight == 0u && gate.max_inflight() == 8);
        if (bg >= 4) CHECK(ch_inflight == 0u);  // giants respect cold_giant_gate_ceiling(6) == 4
    }

    // (2) wait_for_hard_compile_slot pumps callbacks until inflight < 8 and exits cleanly when stopped.
    {
        CompileGate gate;
        gate.configure(kCap);
        for (int i = 0; i < 8; ++i) gate.begin();
        int pumps = 0;
        uint64_t now = 0;
        const bool ok = wait_for_hard_compile_slot(
            gate, 100ull * 1000000ull,
            [&] {
                if (++pumps == 3) gate.end();  // 3rd ProcessEvents frees slot 8 -> 7
            },
            [] { return false; }, [&] { now += 1000000ull; }, [&] { return now; });
        CHECK(ok && pumps == 3 && gate.inflight() == 7);

        // Wedged at 8: bounded wait returns false instead of deadlocking.
        gate.begin();
        CHECK(gate.inflight() == 8);
        now = 0;
        const bool timed_out = wait_for_hard_compile_slot(
            gate, 5ull * 1000000ull, [] {}, [] { return false; }, [&] { now += 1000000ull; }, [&] { return now; });
        CHECK(!timed_out && gate.inflight() == 8);
    }

    // (3) Device recovery reclaims leaked compile_pending without double-subtracting late callbacks.
    {
        ExecLaneCounters lanes;
        std::atomic<int64_t> pending{0};
        int d1 = 1, d2 = 2;
        CHECK(lanes.ensure(&d1, 0u, &pending));
        auto old_async = lanes.live_async;
        old_async->fetch_add(3);
        pending.fetch_add(3);
        release_device_async_pending(old_async, pending);  // 1 completes normally -> 2 leaked
        CHECK(pending.load() == 2 && old_async->load() == 2);
        CHECK(lanes.ensure(&d2, 1u, &pending));  // recovery reclaims the 2 leaked entries
        CHECK(pending.load() == 0 && old_async->load() == 0);
        release_device_async_pending(old_async, pending);  // late callback from lost d1 is a no-op
        CHECK(pending.load() == 0);
    }

    // (4) prewarm_host_start + prewarm_has_compile_headroom_decoupled builds pipelines when the gate
    // has headroom (including gate_inflight = 4..5 with cold_heavy = 0 and queued title shaders),
    // pauses when the gate is full or cold_heavy >= 1 at ceiling 4, and drains to completion.
    {
        using namespace playgta6::gpu;
        PipelinePrewarm src;
        for (uint8_t i = 1; i <= 12; ++i) {
            std::vector<uint8_t> det(24, i);
            src.note_title_pipeline_full(kPrewarmKindCompute, 1000ull + i, 0, det);
        }
        const std::vector<uint8_t> warm_bytes = src.save_warm_list();
        pipeline_prewarm().reset();
        CHECK(pipeline_prewarm().load_warm_list(warm_bytes.data(), warm_bytes.size(), nullptr));

        CompileGate gate;
        gate.configure(kCap);
        for (int i = 0; i < 6; ++i) gate.begin();  // start full at cap=6
        std::atomic<int64_t> compile_pending{14};  // 6 active + 8 queued shader worker jobs
        std::atomic<uint32_t> cold_heavy{0};
        std::atomic<bool> pump_idle{false};
        std::atomic<uint32_t> built{0};
        std::atomic<int> headroom_polls{0};

        PrewarmBuilder b;
        b.ready = [] { return true; };
        b.build = [](uint32_t, uint64_t, uint64_t) { return true; };
        b.build_pipeline = [&](uint32_t, uint32_t, uint64_t, uint64_t, const std::vector<uint8_t>&) {
            // Confirm prewarm never oversubscribes the compile gate.
            CHECK(gate.inflight() < static_cast<int64_t>(kCap));
            built.fetch_add(1u);
            return PrewarmBuild::Built;
        };
        b.may_build = [&] { return pump_idle.load(); };
        b.may_build_busy = [&] {
            headroom_polls.fetch_add(1);
            return prewarm_has_compile_headroom_decoupled(
                gate.inflight(), gate.cap(), compile_pending.load(), /*allowed_shader_backlog=*/16, cold_heavy.load());
        };
        b.busy_interval_ms = 5;

        prewarm_host_start(b);
        CHECK(wait_until([&] { return headroom_polls.load() > 2; }));
        CHECK(built.load() == 0u);  // gate full at 6: yields without oversubscribing

        // Drop gate to 4 (cold_heavy == 0, compile_pending == 14 < 6 + 16): prewarm MUST build (no 0-built stall)!
        gate.end();
        gate.end();
        CHECK(gate.inflight() == 4);
        CHECK(wait_until([&] { return built.load() >= 4u; }));

        // Cold heavy active at ceiling=4 -> prewarm pauses to preserve reserved fast-lane slots.
        cold_heavy.store(1u);
        const uint32_t paused_at = built.load();
        std::this_thread::sleep_for(25ms);
        CHECK(built.load() <= paused_at + 1u);

        // Drop gate to 3 and pump idle -> prewarm drains all 12 pipelines cleanly.
        gate.end();
        pump_idle.store(true);
        prewarm_host_wait();
        CHECK(built.load() == 12u);
        CHECK(pipeline_prewarm().use_stats().pipelines_prewarmed == 12u);
        pipeline_prewarm().reset();
    }
}

void test_wave16_prewarm_unstarve_replay_and_tdr_split() {
    // (1) Unstarved prewarm under active LivePump backlog (8..32 queued batches):
    // old low_backlog(2) stalled at 0 built; low_backlog(32) + busy_burst=2 drains smoothly while
    // leaving 32/64 slots for the guest, pauses immediately above 32 queued, and refunds Lost skips
    // without burning busy_interval_ms or g_busy_builds.
    {
        using namespace playgta6::gpu;
        Shared sh;
        sh.gate = false;
        LivePumpOptions opt;
        opt.max_queued_batches = 64;
        Pump pump(opt);
        CHECK(start(pump, sh));
        // 1 batch stuck in execute() + 12 queued batches: !idle(), !low_backlog(2), low_backlog(32).
        for (uint8_t i = 0; i < 13; ++i) submit_byte(pump, i);
        CHECK(wait_until([&] { return sh.entered_execute.load() == 1 && pump.stats().queued_now == 12; }));
        CHECK(!pump.idle());
        CHECK(!pump.low_backlog(2));
        CHECK(pump.low_backlog(32));

        PipelinePrewarm src;
        for (uint8_t i = 1; i <= 16; ++i) {
            std::vector<uint8_t> det(24, i);
            src.note_title_pipeline_full(kPrewarmKindCompute, 2000ull + i, 0, det);
        }
        const std::vector<uint8_t> warm = src.save_warm_list();
        pipeline_prewarm().reset();
        CHECK(pipeline_prewarm().load_warm_list(warm.data(), warm.size(), nullptr));

        std::atomic<uint32_t> built{0};
        std::atomic<uint32_t> lost{0};
        PrewarmBuilder b;
        b.ready = [] { return true; };
        b.build = [](uint32_t, uint64_t, uint64_t) { return true; };
        b.build_pipeline = [&](uint32_t, uint32_t, uint64_t k0, uint64_t, const std::vector<uint8_t>&) {
            // First 8 entries simulate title_first Lost skips; last 8 are real builds.
            if (k0 <= 2008ull) {
                lost.fetch_add(1u);
                return PrewarmBuild::Lost;
            }
            built.fetch_add(1u);
            return PrewarmBuild::Built;
        };
        b.may_build = [&] { return pump.idle(); };
        b.may_build_busy = [&] { return pump.low_backlog(32); };
        b.busy_interval_ms = 20;
        b.busy_burst = 0;  // auto -> 2 when build_pipeline is set

        const auto t0 = std::chrono::steady_clock::now();
        prewarm_host_start(b);
        prewarm_host_wait();
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(lost.load() == 8u);
        CHECK(built.load() == 8u);
        // 8 Lost skips refunded (0 intervals) + 8 Built at burst=2 (3 intervals = ~60 ms).
        CHECK(elapsed_ms < 450);
        // Only actual Built tasks count in busy_builds, not Lost skips.
        CHECK(prewarm_host_report_json().find("\"busy_builds\": 8,") != std::string::npos);

        // Backlog > 32 pauses prewarm immediately so guest submit thread never hits backpressure.
        for (uint8_t i = 0; i < 22; ++i) submit_byte(pump, static_cast<uint8_t>(20 + i));
        CHECK(pump.stats().queued_now == 34);
        CHECK(!pump.low_backlog(32));
        pipeline_prewarm().reset();
        CHECK(pipeline_prewarm().load_warm_list(warm.data(), warm.size(), nullptr));
        std::atomic<uint32_t> built_high{0};
        std::atomic<int> busy_polls{0};
        b.build_pipeline = [&](uint32_t, uint32_t, uint64_t, uint64_t, const std::vector<uint8_t>&) {
            built_high.fetch_add(1u);
            return PrewarmBuild::Built;
        };
        b.may_build_busy = [&] {
            busy_polls.fetch_add(1);
            return pump.low_backlog(32);
        };
        prewarm_host_start(b);
        CHECK(wait_until([&] { return busy_polls.load() >= 3; }));
        CHECK(built_high.load() == 0u);  // strictly paused above 32 queued
        sh.gate = true;
        pump.flush();
        prewarm_host_wait();
        CHECK(built_high.load() == 16u);  // drains cleanly once backlog clears
        pump.stop();
        pipeline_prewarm().reset();
    }

    // (2) Replay lighting-compute interleaving + 1-worker giant pacing:
    // First 256 chronological entries stay untouched (menu/skinning/early world), then >= 128 KiB
    // compute lighting shaders (P2187/P2359) interleave 1-in-4 ahead of trailing graphics materials,
    // and 1-thread replay paces 1 giant (>= 512 KiB) per 8 real non-giants without monopolizing.
    {
        constexpr uint64_t kHuge = 128u * 1024u;
        constexpr size_t kTotal = 320u;
        std::vector<size_t> base(kTotal);
        std::vector<uint64_t> bytes(kTotal, 40u * 1024u);
        std::vector<uint8_t> is_cs(kTotal, 0u);
        for (size_t i = 0; i < kTotal; ++i) base[i] = i;
        // Put 8 heavy compute lighting shaders at the very end (312..319).
        for (size_t i = 312; i < 320; ++i) {
            bytes[i] = 220u * 1024u;
            is_cs[i] = 1u;
        }
        const std::vector<size_t> order = interleave_replay_lighting_compute(base, bytes, is_cs, kHuge);
        CHECK(order.size() == kTotal);
        // Chronological prefix [0..255] is preserved verbatim.
        for (size_t i = 0; i < kReplayChronoPrefix; ++i) CHECK(order[i] == i);
        // Right after prefix: 3 other (256,257,258), then 1st lighting compute (312), then 259,260,261, then 313.
        CHECK(order[256] == 256u && order[257] == 257u && order[258] == 258u && order[259] == 312u);
        CHECK(order[260] == 259u && order[261] == 260u && order[262] == 261u && order[263] == 313u);

        // Giant turn gating: locked before 256, open at 256 when cooldown==0 & huge_inflight==0,
        // blocked during cooldown or active huge compile, and open once non-giants finish.
        CHECK(!replay_giant_turn_ready(100u, 1000u, 0u, 20u, 0u, 0u));
        CHECK(replay_giant_turn_ready(256u, 1000u, 0u, 20u, 0u, 0u));
        CHECK(!replay_giant_turn_ready(256u, 1000u, 0u, 20u, 8u, 0u));  // cooldown protects non-giants on 1 worker
        CHECK(!replay_giant_turn_ready(256u, 1000u, 0u, 20u, 0u, 1u));  // active huge/giant compile blocks stacking
        CHECK(replay_giant_turn_ready(1000u, 1000u, 5u, 20u, 8u, 0u));  // non-giants done -> drain remaining giants
        CHECK(!replay_giant_turn_ready(1000u, 1000u, 20u, 20u, 0u, 0u));
    }

    // (3) Safe non-zero submit_max_dispatches default (192) + inline copy/group-count TDR weight:
    {
        const ExecutorOptions defaults;
        CHECK(defaults.submit_max_dispatches == ExecutorOptions::kDefaultSubmitMaxDispatches);
        CHECK(defaults.submit_max_dispatches == 192u);
        constexpr uint64_t ms = 1000000ull;

        // Explicit 0 disables dispatch splitting completely.
        CHECK(effective_submit_dispatch_weight(0u, 5000u, 500u, 512ull << 20, 4000000u) == 0u);
        CHECK(submit_split_trigger(250 * ms, 0, 1000 * ms, 0, 512, 0, 256, 0, 0u,
                                   effective_submit_dispatch_weight(0u, 5000u, 500u, 512ull << 20, 4000000u)) ==
              SubmitSplit::None);

        // Small (1,1,1) dispatches with zero inline copies match exact direct dispatch count (preserves opt=3 tests).
        CHECK(effective_submit_dispatch_weight(3u, 2u, 0u, 0u, 1u) == 2u);
        CHECK(effective_submit_dispatch_weight(3u, 3u, 0u, 0u, 1u) == 3u);

        // 2,358-dispatch frame (live-94 TDR case) splits into 12 bounded submits of <= 192 dispatches.
        uint64_t sub_direct = 0, splits = 0, max_in_sub = 0;
        for (uint32_t d = 0; d < 2358u; ++d) {
            ++sub_direct;
            const uint64_t w = effective_submit_dispatch_weight(defaults.submit_max_dispatches, sub_direct, 0u, 0u, 64u);
            if (submit_split_trigger(250 * ms, 0, 1000 * ms, 0, 512, 0, 256, 0, defaults.submit_max_dispatches, w) ==
                SubmitSplit::CountDispatches) {
                max_in_sub = std::max(max_in_sub, sub_direct);
                ++splits;
                sub_direct = 0;
            }
        }
        CHECK(splits == 12u && max_in_sub == 192u && sub_direct == 2358u - 12u * 192u);

        // Large inline alias/twin copy volume (48 MiB across 8 copies) triggers CountDispatches even at 10 title dispatches.
        const uint64_t w_copy =
            effective_submit_dispatch_weight(defaults.submit_max_dispatches, 10u, 8u, 48ull << 20, 64u);
        CHECK(w_copy >= defaults.submit_max_dispatches);
        CHECK(submit_split_trigger(250 * ms, 0, 1000 * ms, 0, 512, 0, 256, 0, defaults.submit_max_dispatches, w_copy) ==
              SubmitSplit::CountDispatches);

        // Single massive workgroup dispatch (1,048,576 groups = 4x quantum -> +256 weight) splits promptly at pass boundary.
        const uint64_t w_groups =
            effective_submit_dispatch_weight(defaults.submit_max_dispatches, 1u, 0u, 0u, 1048576u);
        CHECK(w_groups >= defaults.submit_max_dispatches);
        CHECK(submit_split_trigger(250 * ms, 0, 1000 * ms, 0, 512, 0, 256, 0, defaults.submit_max_dispatches, w_groups) ==
              SubmitSplit::CountDispatches);
    }
}

int main() {
    test_order_and_threads();
    test_backpressure_blocks_and_counts();
    test_idle_tracks_queue_and_execution();
    test_byte_bound_and_oversized_batch();
    test_close_unblocks_and_requests_shutdown();
    test_focus_forwarding();
    test_create_failure();
    test_stop_drains_and_stats_json();
    test_tick_hook_runs_on_pump_thread();
    test_abort_releases_blocked_submit();
    test_headless_live_executor();
    test_retained_batches_handed_over();
    test_journal_queue_fence();
    test_low_backlog_and_prewarm_compile_policies();
    test_replay_cross_pack_fallback_and_filter();
    test_wave12_zero_skip_warm_pipeline_scheduling();
    test_wave13_hard_compile_gate_and_prewarm();
    test_wave16_prewarm_unstarve_replay_and_tdr_split();
    if (g_failures == 0) std::printf("test_live_pump: ok\n");
    return g_failures == 0 ? 0 : 1;
}

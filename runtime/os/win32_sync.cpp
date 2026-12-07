#include "os/win32_sync.h"
#include "os/blocked_sync_diag.h"
#include "os/guest_window.h"
#include "os/host_sleep.h"
#include "os/thread_name.h"
#include "os/thread_wait_stats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#include "os/thread_spans.h"
#include "os/threading.h"

static_assert(sizeof(Pg6CriticalSection) <= 40, "CRITICAL_SECTION is 40 bytes on x64");

// ---------------------------------------------------------------------------
// Thread pool objects (global namespace, matching the opaque declarations in the header)
// ---------------------------------------------------------------------------

struct Pg6TpCallbackInstance {
    uint8_t reserved = 0;
};

struct Pg6TpWork {
    Pg6TpWorkCallback callback = nullptr;
    void* context = nullptr;

    std::mutex mutex;
    std::condition_variable idle_cv;
    uint64_t epoch = 0;    // bumped by WaitForThreadpoolWorkCallbacks(cancel = TRUE)
    uint32_t queued = 0;   // submitted in the current epoch but not started yet
    uint32_t running = 0;  // callbacks currently executing

    // The guest's reference. CloseThreadpoolWork drops it; queued callbacks keep their own
    // references, so the object outlives Close until every outstanding callback has finished.
    std::shared_ptr<Pg6TpWork> self;
};

namespace playgta6::os::win32 {

namespace {

using Clock = std::chrono::steady_clock;

// PG6_WAIT_PROFILE=1 (see wait_profile_* below); read on the first wait. wait_profile_keep_windows
// switches it on without the environment (the browser boot).
std::atomic<bool> g_wait_profile_kept{false};

bool wait_profile_on() {
    static const bool env_on = [] {
        const char* value = std::getenv("PG6_WAIT_PROFILE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return env_on || g_wait_profile_kept.load(std::memory_order_relaxed);
}

std::atomic<uint64_t (*)()> g_event_trace_caller{nullptr};

uint64_t current_guest_caller() {
    const auto caller_fn = g_event_trace_caller.load(std::memory_order_relaxed);
    return caller_fn != nullptr ? caller_fn() : 0;
}

std::atomic<std::string (*)(uint64_t)> g_wait_symbolizer{nullptr};
std::atomic<uint64_t (*)()> g_wait_clock{nullptr};

// JSON string literal of a diagnostic label (object name, symbol): printable ASCII kept, quotes and
// backslashes escaped, anything else becomes '?', at most 96 characters.
std::string json_string(std::string_view text) {
    std::string out = "\"";
    for (size_t i = 0; i < text.size() && i < 96; ++i) {
        const char c = text[i];
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else {
            out += (c >= 0x20 && c < 0x7f) ? c : '?';
        }
    }
    out += '"';
    return out;
}

// Locking model: every dispatcher object has its own lock guarding its state and waiter list.
// A wait-all locks all of its objects in address order; nothing else ever holds two object locks.
// A WaitBlock's mutex is innermost: it is taken under an object lock (to wake the waiter) and is
// never held while acquiring an object lock.

// One per WaitFor* call; registered on every object it waits for.
//
// Wait-any blocks are satisfied by direct handoff: a signaler that finds the object signaled for
// a registered waiter claims the block (CAS Waiting -> Claimed), applies the acquire side effect
// on the waiter's behalf (consumes the auto-reset event / semaphore unit, takes the mutex) and
// publishes the result. Waiters are queued FIFO per object, so auto-reset events and semaphores
// are handed out in arrival order. A timed-out waiter must win CAS Waiting -> TimedOut, so a
// wait never both times out and consumes a signal.
//
// Wait-all blocks are only notified (wake_seq bump); the waiter re-checks with all its objects
// locked and acquires them atomically or not at all.
struct WaitBlock {
    enum : uint32_t { kWaiting, kClaimed, kSatisfied, kTimedOut };

    WaitBlock() = default;
    WaitBlock(uint32_t waiter_thread, bool all) : thread_id(waiter_thread), wait_all(all) {}

    void reset(uint32_t waiter_thread, bool all) {
        thread_id = waiter_thread;
        wait_all = all;
        state.store(kWaiting, std::memory_order_relaxed);
        wake_seq.store(0, std::memory_order_relaxed);
        index = 0;
        abandoned = false;
        newly_owned = false;
        signaled_at = {};
        signaler = 0;
    }

    // Called with the object lock held; the block outlives that lock because the waiter must take
    // it to deregister before returning.
    void publish_satisfied(uint32_t object_index, bool was_abandoned, bool took_mutex) {
        index = object_index;
        abandoned = was_abandoned;
        newly_owned = took_mutex;
        note_signaler();
        std::lock_guard<std::mutex> guard(mutex);
        state.store(kSatisfied, std::memory_order_release);
        cv.notify_one();
    }

    void notify_wait_all() {
        note_signaler();
        std::lock_guard<std::mutex> guard(mutex);
        wake_seq.fetch_add(1, std::memory_order_release);
        cv.notify_one();
    }

    // PG6_WAIT_PROFILE: when and from which guest call site the waiter was released.
    void note_signaler() {
        if (wait_profile_on()) {
            signaled_at = Clock::now();
            signaler = current_guest_caller();
        }
    }

    uint32_t thread_id = 0;
    bool wait_all = false;
    Clock::time_point signaled_at{};
    uint64_t signaler = 0;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<uint32_t> state{kWaiting};
    std::atomic<uint32_t> wake_seq{0};
    // Written by the claimer before state becomes kSatisfied.
    uint32_t index = 0;
    bool abandoned = false;
    bool newly_owned = false;
};

struct ReusableWaitBlockSlot {
    WaitBlock block;
    bool in_use = false;
};

thread_local ReusableWaitBlockSlot t_wait_block;

// Acquires the calling thread's reusable WaitBlock (avoiding per-wait mutex/cv init & destroy),
// falling back to a stack-allocated WaitBlock if a wait is ever re-entered on the same thread.
class ScopedWaitBlock {
public:
    ScopedWaitBlock(uint32_t thread_id, bool wait_all) {
        if (!t_wait_block.in_use) {
            t_wait_block.in_use = true;
            block_ = &t_wait_block.block;
            owns_tls_ = true;
        } else {
            fallback_.emplace();
            block_ = &*fallback_;
            owns_tls_ = false;
        }
        block_->reset(thread_id, wait_all);
    }

    ~ScopedWaitBlock() {
        if (owns_tls_) {
            t_wait_block.in_use = false;
        }
    }

    ScopedWaitBlock(const ScopedWaitBlock&) = delete;
    ScopedWaitBlock& operator=(const ScopedWaitBlock&) = delete;

    WaitBlock& get() { return *block_; }

private:
    WaitBlock* block_ = nullptr;
    std::optional<WaitBlock> fallback_;
    bool owns_tls_ = false;
};

inline void cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    __asm__ __volatile__("yield");
#endif
#else
    // No-op on Wasm and other targets.
#endif
}

struct WaiterLink {
    WaitBlock* block;
    uint32_t index;  // position of the object in the waiter's handle array
};

// Result of a satisfied wait on one object.
struct AcquireOutcome {
    bool abandoned = false;    // an abandoned mutex was acquired
    bool newly_owned = false;  // a mutex changed owner to the waiter (track it for abandonment)
};

struct ThreadInfo {
    ThreadInfo(uint32_t thread_id, uint64_t affinity)
        : id(thread_id),
          affinity_mask(affinity),
          created_ns(std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count()) {}

    const uint32_t id;
    std::atomic<uint64_t> affinity_mask;
    // Thread inventory (boot report `threads[]`): written by the creator / the thread itself, read by the report.
    const int64_t created_ns;
    std::atomic<uint32_t> creator_thread_id{0};
    std::atomic<uint64_t> creator_caller{0};  // guest return address of the CreateThread call
    std::atomic<uint64_t> entry{0};           // guest start routine (set by the guest layer)
    std::atomic<int32_t> priority{0};
    std::atomic<int32_t> ideal_processor{-1};
    std::atomic<bool> exited{false};
    std::atomic<uintptr_t> cpu_probe{0};  // see os::open_this_thread_cpu_probe
    std::atomic<uint64_t> cpu_final_ns{0};
    ThreadWaitStats wait;
};

std::atomic<uint32_t> g_next_thread_index{1};
std::atomic<uint32_t> g_live_guest_threads{0};
std::atomic<uint32_t> g_park_probe_min_timeout_ms{0};
std::atomic<uint32_t> g_parkable_guest_threads{0};
// Set by thread_trampoline: the calling thread was started by CreateThread.
thread_local bool t_created_thread = false;
std::atomic<uint64_t> g_process_affinity_mask{kDefaultProcessAffinityMask};

uint32_t allocate_thread_id() {
    // Win32 thread ids are non-zero multiples of 4.
    return g_next_thread_index.fetch_add(1, std::memory_order_relaxed) * 4u;
}

class MutexObject;
struct BlockedWaitRecord;

// Per-OS-thread state. owned_mutexes is only touched by its own thread.
struct ThreadState {
    std::shared_ptr<ThreadInfo> info;
    std::vector<std::shared_ptr<MutexObject>> owned_mutexes;
    std::shared_ptr<BlockedWaitRecord> blocked_wait;

    ThreadState() = default;
    ThreadState(const ThreadState&) = delete;
    ThreadState& operator=(const ThreadState&) = delete;
    ~ThreadState();
};

thread_local ThreadState t_thread;
// Trivially-destructible fast-path cache of the calling thread's Win32 thread ID (avoids dynamic
// TLS guard + shared_ptr deref on GetCurrentThreadId / EnterCriticalSection / WaitFor*).
thread_local uint32_t t_thread_id = 0;

// Every ThreadInfo ever created, in creation order (exited threads stay: the report lists them too).
struct ThreadRegistry {
    std::mutex mutex;
    std::vector<std::shared_ptr<ThreadInfo>> all;
};

ThreadRegistry& thread_registry() {
    static auto* registry = new ThreadRegistry();  // never destroyed: threads may register at exit
    return *registry;
}

constexpr size_t kMaxRegisteredThreads = 4096;

void register_thread_info(const std::shared_ptr<ThreadInfo>& info) {
    ThreadRegistry& registry = thread_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    if (registry.all.size() < kMaxRegisteredThreads) {
        registry.all.push_back(info);
    }
}

// Called on the thread that owns `info`: wait tracking and a CPU-time probe other threads can read.
void bind_thread_info(ThreadInfo& info) {
    t_wait_stats = &info.wait;
    thread_state::set_identity(info.id, info.entry.load(std::memory_order_relaxed));
    if (info.cpu_probe.load(std::memory_order_relaxed) == 0) {
        info.cpu_probe.store(open_this_thread_cpu_probe(), std::memory_order_relaxed);
    }
}

// Called on the owning thread as it ends: freezes its CPU time and releases the probe.
void finish_thread_info(ThreadInfo& info) {
    const uintptr_t probe = info.cpu_probe.exchange(0, std::memory_order_relaxed);
    info.cpu_final_ns.store(thread_cpu_ns_from_probe(probe), std::memory_order_relaxed);
    close_thread_cpu_probe(probe);
    info.exited.store(true, std::memory_order_release);
    t_wait_stats = nullptr;
}

ThreadInfo& current_thread_info() {
    if (!t_thread.info) {
        t_thread.info = std::make_shared<ThreadInfo>(
            allocate_thread_id(), g_process_affinity_mask.load(std::memory_order_relaxed));
        t_thread_id = t_thread.info->id;
        register_thread_info(t_thread.info);
        bind_thread_info(*t_thread.info);
    }
    return *t_thread.info;
}

inline uint32_t fast_current_thread_id() {
    if (t_thread_id != 0) [[likely]] {
        return t_thread_id;
    }
    return current_thread_info().id;
}

// PG6_EVENT_TRACE=1: SetEvent / ResetEvent / ReleaseSemaphore / waits on chosen handles, with thread, guest caller
// and time, to find who signals an event a thread is blocked on and how late.
// PG6_EVENT_TRACE_HANDLES=0x15f,0x160 picks the handles (default 0x15f). Timed-out polls are
// counted, not logged: the satisfied wait reports how many polls and how long it took.
struct EventTrace {
    bool enabled = false;
    std::vector<Handle> handles;
    Clock::time_point start = Clock::now();
};

const EventTrace& event_trace_config() {
    static const EventTrace config = [] {
        EventTrace t;
        const char* on = std::getenv("PG6_EVENT_TRACE");
        t.enabled = on != nullptr && on[0] != '\0' && on[0] != '0';
        if (!t.enabled) {
            return t;
        }
        const char* list = std::getenv("PG6_EVENT_TRACE_HANDLES");
        std::string text = list != nullptr ? list : "0x15f";
        size_t pos = 0;
        while (pos < text.size()) {
            size_t end = text.find(',', pos);
            if (end == std::string::npos) {
                end = text.size();
            }
            const std::string item = text.substr(pos, end - pos);
            if (!item.empty()) {
                t.handles.push_back(static_cast<Handle>(std::strtoull(item.c_str(), nullptr, 0)));
            }
            pos = end + 1;
        }
        return t;
    }();
    return config;
}

bool event_traced(Handle handle) {
    const EventTrace& t = event_trace_config();
    return t.enabled && std::find(t.handles.begin(), t.handles.end(), handle) != t.handles.end();
}

// Timed-out polls of a traced handle by this thread since its last satisfied wait.
struct PollRun {
    Handle handle = 0;
    uint32_t polls = 0;
    Clock::time_point first{};
};
thread_local PollRun t_poll_run;

void event_trace_line(const char* op, Handle handle, const char* detail) {
    const uint64_t caller = current_guest_caller();
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - event_trace_config().start).count();
    std::fprintf(stderr, "[event-trace] %10.3f ms tid=%u %-6s h=0x%" PRIx64 " caller=0x%" PRIx64 "%s%s\n",
                 ms, current_thread_info().id, op, static_cast<uint64_t>(handle), caller,
                 detail[0] != '\0' ? " " : "", detail);
}

void event_trace_wait(Handle handle, uint32_t timeout_ms, uint32_t result) {
    if (!event_traced(handle)) {
        return;
    }
    PollRun& run = t_poll_run;
    if (run.handle != handle) {
        run = PollRun{handle, 0, Clock::now()};
    }
    if (result == WAIT_TIMEOUT && timeout_ms == 0) {
        if (run.polls++ == 0) {
            run.first = Clock::now();
        }
        return;
    }
    char detail[128];
    const double waited =
        run.polls != 0 ? std::chrono::duration<double, std::milli>(Clock::now() - run.first).count() : 0.0;
    std::snprintf(detail, sizeof(detail), "timeout=%d result=0x%x after %u polls / %.3f ms",
                  static_cast<int32_t>(timeout_ms), result, run.polls, waited);
    event_trace_line("wait", handle, detail);
    run.polls = 0;
}

}  // namespace

void set_event_trace_caller(uint64_t (*caller)()) {
    g_event_trace_caller.store(caller, std::memory_order_relaxed);
}

void set_wait_diag_hooks(std::string (*symbolize)(uint64_t va), uint64_t (*now_ms)()) {
    g_wait_symbolizer.store(symbolize, std::memory_order_relaxed);
    g_wait_clock.store(now_ms, std::memory_order_relaxed);
}

uint64_t guest_wait_caller() {
    return current_guest_caller();
}

uint64_t guest_wait_clock_ms() {
    const auto clock = g_wait_clock.load(std::memory_order_relaxed);
    return clock != nullptr ? clock() : ~uint64_t{0};
}

std::string guest_wait_symbol(uint64_t va) {
    const auto symbolize = g_wait_symbolizer.load(std::memory_order_relaxed);
    return va != 0 && symbolize != nullptr ? symbolize(va) : std::string{};
}

bool event_trace_enabled(Handle handle) {
    return event_traced(handle);
}

bool event_trace_any() {
    return event_trace_config().enabled;
}

void event_trace_note(const char* op, Handle handle, const char* detail) {
    if (event_traced(handle)) {
        event_trace_line(op, handle, detail != nullptr ? detail : "");
    }
}

// ---------------------------------------------------------------------------
// Wait profile (PG6_WAIT_PROFILE=1)
// ---------------------------------------------------------------------------

namespace {

enum class WaitKind : uint8_t { Sleep, Wait, WaitMultiple, CondVar };

struct WaitSiteKey {
    WaitKind kind;
    uint64_t site;      // guest return address of the Sleep / WaitFor* call
    uint64_t signaler;  // guest call site that released a parked wait (0: none / host thread)
    bool operator==(const WaitSiteKey&) const = default;
};

struct WaitSiteKeyHash {
    size_t operator()(const WaitSiteKey& k) const {
        return std::hash<uint64_t>()(k.site * 31 + k.signaler) ^ static_cast<size_t>(k.kind);
    }
};

struct WaitSiteStats {
    uint64_t calls = 0;
    uint64_t timeouts = 0;
    uint64_t parked = 0;  // satisfied after parking on the WaitBlock condition variable
    double total_ms = 0;
    double requested_ms = 0;  // Sleep only
    double overshoot_max_ms = 0;
    double wake_ms = 0;  // signal -> waiter running again, summed over `parked`
    double wake_max_ms = 0;
};

// A finished window kept for wait_profile_windows_json (boot ms; its busiest sites).
struct KeptWaitWindow {
    uint64_t from_ms = 0;
    uint64_t to_ms = 0;
    size_t site_count = 0;
    std::vector<std::pair<WaitSiteKey, WaitSiteStats>> rows;
};

constexpr size_t kKeptWaitWindows = 64;
constexpr size_t kKeptWaitRows = 12;

struct WaitProfile {
    std::mutex mutex;
    std::unordered_map<WaitSiteKey, WaitSiteStats, WaitSiteKeyHash> sites;
    Clock::time_point start = Clock::now();
    Clock::time_point window_start = start;
    std::once_flag reporter;
    // wait_profile_keep_windows: a window closes on the first wait recorded after it is
    // keep_interval_ms old (no reporter thread) into this ring of the last kKeptWaitWindows.
    uint32_t keep_interval_ms = 0;
    uint64_t keep_window_from_ms = 0;
    std::deque<KeptWaitWindow> kept;
};

WaitProfile& wait_profile() {
    static auto* profile = new WaitProfile();  // the reporter thread outlives static destruction
    return *profile;
}

// Set by a wait that parked and was handed the object; read by the WaitFor* wrapper.
struct LastWake {
    bool valid = false;
    Clock::time_point signaled_at{};
    uint64_t signaler = 0;
};
thread_local LastWake t_last_wake;

void note_parked_wake(const WaitBlock& block) {
    if (wait_profile_on() && block.signaled_at != Clock::time_point{}) {
        t_last_wake = {true, block.signaled_at, block.signaler};
    }
}

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

template <typename... Args>
void append_format(std::string& out, const char* format, Args... args) {
    char line[256];
    const int n = std::snprintf(line, sizeof(line), format, args...);
    if (n > 0) {
        out.append(line, std::min(static_cast<size_t>(n), sizeof(line) - 1));
    }
}

std::string wait_profile_take_window() {
    WaitProfile& p = wait_profile();
    std::vector<std::pair<WaitSiteKey, WaitSiteStats>> rows;
    Clock::time_point from;
    const Clock::time_point to = Clock::now();
    {
        std::lock_guard<std::mutex> lock(p.mutex);
        rows.assign(p.sites.begin(), p.sites.end());
        p.sites.clear();
        from = p.window_start;
        p.window_start = to;
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second.total_ms > b.second.total_ms; });
    std::string out;
    append_format(out, "[wait-profile] window %.1f-%.1f s, %zu sites\n", ms_between(p.start, from) / 1000,
                  ms_between(p.start, to) / 1000, rows.size());
    static constexpr const char* kKind[] = {"sleep", "wait", "waitm", "cv"};
    for (size_t i = 0; i < rows.size() && i < 20; ++i) {
        const WaitSiteKey& k = rows[i].first;
        const WaitSiteStats& s = rows[i].second;
        const double calls = static_cast<double>(s.calls);
        append_format(out,
                      "[wait-profile]   %-5s site=0x%" PRIx64 " signaler=0x%" PRIx64
                      " calls=%" PRIu64 " total=%.1f ms avg=%.3f ms timeouts=%" PRIu64,
                      kKind[static_cast<int>(k.kind)], k.site, k.signaler, s.calls, s.total_ms,
                      s.total_ms / calls, s.timeouts);
        if (k.kind == WaitKind::Sleep) {
            append_format(out, " requested_avg=%.3f ms overshoot_avg=%.3f max=%.3f ms",
                          s.requested_ms / calls, (s.total_ms - s.requested_ms) / calls, s.overshoot_max_ms);
        }
        if (s.parked != 0) {
            append_format(out, " parked=%" PRIu64 " wake_avg=%.3f max=%.3f ms", s.parked,
                          s.wake_ms / static_cast<double>(s.parked), s.wake_max_ms);
        }
        out += '\n';
    }
    return out;
}

uint32_t wait_profile_interval_ms() {
    const char* text = std::getenv("PG6_WAIT_PROFILE_MS");
    const unsigned long ms = text != nullptr ? std::strtoul(text, nullptr, 0) : 0;
    return ms != 0 ? static_cast<uint32_t>(ms) : 10000;
}

bool wait_row_busier(const std::pair<WaitSiteKey, WaitSiteStats>& a,
                     const std::pair<WaitSiteKey, WaitSiteStats>& b) {
    return a.second.calls != b.second.calls ? a.second.calls > b.second.calls
                                            : a.second.total_ms > b.second.total_ms;
}

// Boot ms from the installed wait clock, else ms since the profile started.
uint64_t wait_profile_now_ms(const WaitProfile& p, Clock::time_point now) {
    const auto clock = g_wait_clock.load(std::memory_order_relaxed);
    return clock != nullptr ? clock() : static_cast<uint64_t>(ms_between(p.start, now));
}

// Caller holds p.mutex: moves the current window into the kept ring once it is the interval old.
void wait_profile_roll_kept(WaitProfile& p, uint64_t now_ms) {
    if (now_ms < p.keep_window_from_ms + p.keep_interval_ms) {
        return;
    }
    KeptWaitWindow w;
    w.from_ms = p.keep_window_from_ms;
    w.to_ms = now_ms;
    w.site_count = p.sites.size();
    w.rows.assign(p.sites.begin(), p.sites.end());
    const size_t keep = std::min(w.rows.size(), kKeptWaitRows);
    std::partial_sort(w.rows.begin(), w.rows.begin() + static_cast<std::ptrdiff_t>(keep), w.rows.end(),
                      wait_row_busier);
    w.rows.resize(keep);
    p.sites.clear();
    p.keep_window_from_ms = now_ms;
    if (p.kept.size() == kKeptWaitWindows) {
        p.kept.pop_front();
    }
    p.kept.push_back(std::move(w));
}

void wait_profile_record(WaitKind kind, Clock::time_point start, uint32_t result, double requested_ms) {
    const Clock::time_point end = Clock::now();
    WaitProfile& p = wait_profile();
    const bool keep = g_wait_profile_kept.load(std::memory_order_relaxed);
    if (!keep) {
        std::call_once(p.reporter, [] {
            std::thread([] {
                const auto interval = std::chrono::milliseconds(wait_profile_interval_ms());
                for (;;) {
                    std::this_thread::sleep_for(interval);
                    std::fputs(wait_profile_take_window().c_str(), stderr);
                }
            }).detach();
        });
    }
    const LastWake wake = std::exchange(t_last_wake, LastWake{});
    const WaitSiteKey key{kind, current_guest_caller(), wake.valid ? wake.signaler : 0};
    const double took = ms_between(start, end);
    const uint64_t now_ms = keep ? wait_profile_now_ms(p, end) : 0;
    std::lock_guard<std::mutex> lock(p.mutex);
    if (keep) {
        wait_profile_roll_kept(p, now_ms);
    }
    WaitSiteStats& s = p.sites[key];
    ++s.calls;
    s.total_ms += took;
    s.timeouts += result == WAIT_TIMEOUT ? 1 : 0;
    if (kind == WaitKind::Sleep) {
        s.requested_ms += requested_ms;
        s.overshoot_max_ms = std::max(s.overshoot_max_ms, took - requested_ms);
    }
    if (wake.valid) {
        const double latency = ms_between(wake.signaled_at, end);
        ++s.parked;
        s.wake_ms += latency;
        s.wake_max_ms = std::max(s.wake_max_ms, latency);
    }
}

}  // namespace

bool wait_profile_enabled() {
    return wait_profile_on();
}

std::string wait_profile_take_report() {
    return wait_profile_take_window();
}

void wait_profile_sleep(uint32_t requested_ms, std::chrono::steady_clock::time_point start) {
    if (wait_profile_on()) {
        wait_profile_record(WaitKind::Sleep, start, 0, requested_ms);
    }
}

void wait_profile_condvar(bool timed_out, std::chrono::steady_clock::time_point start) {
    if (wait_profile_on()) {
        wait_profile_record(WaitKind::CondVar, start, timed_out ? WAIT_TIMEOUT : 0, 0);
    }
}

void wait_profile_keep_windows(uint32_t interval_ms) {
    WaitProfile& p = wait_profile();
    {
        std::lock_guard<std::mutex> lock(p.mutex);
        p.keep_interval_ms = interval_ms != 0 ? interval_ms : 1000;
        p.keep_window_from_ms = wait_profile_now_ms(p, Clock::now());
        p.sites.clear();
    }
    g_wait_profile_kept.store(true, std::memory_order_relaxed);
}

std::string wait_profile_windows_json() {
    if (!g_wait_profile_kept.load(std::memory_order_relaxed)) {
        return {};
    }
    std::vector<KeptWaitWindow> windows;
    uint32_t interval_ms = 0;
    {
        WaitProfile& p = wait_profile();
        std::lock_guard<std::mutex> lock(p.mutex);
        windows.assign(p.kept.begin(), p.kept.end());
        interval_ms = p.keep_interval_ms;
    }
    static constexpr const char* kKind[] = {"sleep", "wait", "waitm", "cv"};
    std::unordered_map<uint64_t, std::string> symbols;
    auto site_text = [&symbols](uint64_t va) -> const std::string& {
        auto it = symbols.find(va);
        if (it == symbols.end()) {
            std::string text = guest_wait_symbol(va);
            if (text.empty()) {
                char hex[24];
                std::snprintf(hex, sizeof(hex), "0x%" PRIx64, va);
                text = hex;
            }
            it = symbols.emplace(va, json_string(text)).first;
        }
        return it->second;
    };
    std::string out;
    append_format(out, "{\"interval_ms\":%u,\"windows\":[", interval_ms);
    for (size_t i = 0; i < windows.size(); ++i) {
        const KeptWaitWindow& w = windows[i];
        append_format(out, "%s{\"from_ms\":%" PRIu64 ",\"to_ms\":%" PRIu64 ",\"sites\":%zu,\"top\":[",
                      i != 0 ? "," : "", w.from_ms, w.to_ms, w.site_count);
        for (size_t r = 0; r < w.rows.size(); ++r) {
            const WaitSiteKey& k = w.rows[r].first;
            const WaitSiteStats& s = w.rows[r].second;
            append_format(out, "%s{\"kind\":\"%s\",\"site\":", r != 0 ? "," : "",
                          kKind[static_cast<int>(k.kind)]);
            out += site_text(k.site);
            if (k.signaler != 0) {
                out += ",\"signaler\":";
                out += site_text(k.signaler);
            }
            append_format(out, ",\"calls\":%" PRIu64 ",\"timeouts\":%" PRIu64 ",\"total_ms\":%.1f",
                          s.calls, s.timeouts, s.total_ms);
            if (k.kind == WaitKind::Sleep) {
                append_format(out, ",\"requested_ms\":%.1f", s.requested_ms);
            }
            if (s.parked != 0) {
                append_format(out, ",\"parked\":%" PRIu64 ",\"wake_avg_ms\":%.3f", s.parked,
                              s.wake_ms / static_cast<double>(s.parked));
            }
            out += '}';
        }
        out += "]}";
    }
    out += "]}";
    return out;
}

// ---------------------------------------------------------------------------
// Dispatcher objects
// ---------------------------------------------------------------------------

class DispatcherObject {
public:
    enum class Type : uint8_t {
        Event,
        Semaphore,
        Mutex,
        Thread,
    };

    explicit DispatcherObject(Type object_type) : type(object_type) {}
    virtual ~DispatcherObject() = default;

    DispatcherObject(const DispatcherObject&) = delete;
    DispatcherObject& operator=(const DispatcherObject&) = delete;

    // Both are called with this object's lock held (by the waiter or by a signaler handing off).
    virtual bool is_signaled_for(uint32_t thread_id) const = 0;
    // Applies the side effect of a satisfied wait for `thread_id`.
    virtual AcquireOutcome acquire(uint32_t thread_id) = 0;

    // Called with `lock` held after the state may have become signaled: hands the object to
    // queued wait-any waiters in FIFO order while it stays signaled and wakes wait-all waiters.
    void wake_waiters_locked() {
        // Lets a spinning waiter (see wait_for_objects) notice a state change without the lock.
        signal_seq.fetch_add(1, std::memory_order_release);
        const bool had_waiters = !waiters.empty();
        note_signal(had_waiters);
        if (!had_waiters) {
            return;
        }
        if (spin_credit.load(std::memory_order_relaxed) == 0u) {
            spin_credit.store(1u, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < waiters.size();) {
            WaitBlock* block = waiters[i].block;
            if (!is_signaled_for(block->thread_id)) {
                break;  // nothing left to hand out (a mutex is signaled for every non-owner alike)
            }
            if (block->wait_all) {
                block->notify_wait_all();
                ++i;
                continue;
            }
            uint32_t expected = WaitBlock::kWaiting;
            if (!block->state.compare_exchange_strong(expected, WaitBlock::kClaimed,
                                                      std::memory_order_acq_rel)) {
                ++i;  // satisfied through another object, or timing out
                continue;
            }
            const uint32_t index = waiters[i].index;
            waiters.erase(waiters.begin() + static_cast<std::ptrdiff_t>(i));
            const AcquireOutcome outcome = acquire(block->thread_id);
            block->publish_satisfied(index, outcome.abandoned, outcome.newly_owned);
        }
        sync_waiters_flag();
    }

    void add_waiter_locked(WaiterLink link) {
        waiters.push_back(link);
        has_waiters.store(true, std::memory_order_release);
    }

    void erase_waiter_locked(const WaitBlock* block) {
        std::erase_if(waiters, [block](const WaiterLink& link) { return link.block == block; });
        sync_waiters_flag();
    }

    void sync_waiters_flag() noexcept {
        has_waiters.store(!waiters.empty(), std::memory_order_release);
    }

    // Who signaled last and when (blocked_waits_json): set by every wake_waiters_locked().
    void note_signal(bool had_waiters);

    const Type type;
    std::string name;  // CreateEvent/Semaphore/Mutex name ("" unnamed); set before the object is shared
    std::mutex lock;
    std::vector<WaiterLink> waiters;  // FIFO
    std::atomic<bool> has_waiters{false};
    std::atomic<uint32_t> signal_seq{0};
    // Adaptive pre-park spin credit [0, 8]: raised on spin hits / contended wakes, decayed on misses.
    std::atomic<uint8_t> spin_credit{0};
    std::atomic<int64_t> last_signal_ns{0};  // steady clock, 0 = never
    std::atomic<uint32_t> last_signal_tid{0};
    std::atomic<uint64_t> last_signal_caller{0};
    // Fence waits registered on this event (ID3D12Fence::SetEventOnCompletion, #2419): a guest
    // thread blocked on it waits for host GPU work (HostGpuWaitScope).
    std::atomic<int32_t> gpu_fence_arms{0};
};

namespace {

using ObjectType = DispatcherObject::Type;

class EventObject final : public DispatcherObject {
public:
    EventObject(bool manual, bool initial)
        : DispatcherObject(ObjectType::Event),
          manual_reset(manual),
          signaled(initial),
          signaled_atomic(initial) {}

    bool is_signaled_for(uint32_t) const override { return signaled; }
    AcquireOutcome acquire(uint32_t) override {
        if (!manual_reset) {
            set_signaled_locked(false);
        }
        return {};
    }

    void set_signaled_locked(bool value) noexcept {
        signaled = value;
        signaled_atomic.store(value, std::memory_order_release);
    }

    const bool manual_reset;
    bool signaled;
    std::atomic<bool> signaled_atomic;
};

class SemaphoreObject final : public DispatcherObject {
public:
    SemaphoreObject(int32_t initial, int32_t maximum_count)
        : DispatcherObject(ObjectType::Semaphore),
          count(initial),
          count_atomic(initial),
          maximum(maximum_count) {}

    bool is_signaled_for(uint32_t) const override { return count > 0; }
    AcquireOutcome acquire(uint32_t) override {
        --count;
        count_atomic.store(count, std::memory_order_release);
        return {};
    }

    int32_t count;
    std::atomic<int32_t> count_atomic;
    const int32_t maximum;
};

class MutexObject final : public DispatcherObject,
                          public std::enable_shared_from_this<MutexObject> {
public:
    MutexObject() : DispatcherObject(ObjectType::Mutex) {}

    bool is_signaled_for(uint32_t thread_id) const override {
        return owner == 0 || owner == thread_id;
    }

    // May run on a signaler thread (handoff); the waiter records ownership in its own
    // t_thread.owned_mutexes when it sees newly_owned. It cannot exit before doing so.
    AcquireOutcome acquire(uint32_t thread_id) override {
        if (owner == thread_id) {
            ++recursion;
            return {};
        }
        owner = thread_id;
        recursion = 1;
        const bool was_abandoned = abandoned;
        abandoned = false;
        return {was_abandoned, true};
    }

    uint32_t owner = 0;  // owning thread id, 0 when free
    uint32_t recursion = 0;
    bool abandoned = false;
};

class ThreadObject final : public DispatcherObject {
public:
    ThreadObject(std::shared_ptr<ThreadInfo> thread_info,
                 Pg6ThreadStartRoutine start_routine,
                 void* start_parameter,
                 bool suspended)
        : DispatcherObject(ObjectType::Thread),
          info(std::move(thread_info)),
          start(start_routine),
          parameter(start_parameter),
          suspend_count(suspended ? 1u : 0u) {}

    bool is_signaled_for(uint32_t) const override { return exited; }
    AcquireOutcome acquire(uint32_t) override { return {}; }

    const std::shared_ptr<ThreadInfo> info;
    const Pg6ThreadStartRoutine start;
    void* const parameter;
    bool exited = false;
    std::atomic<bool> exited_atomic{false};
    bool host_started = false;
    uint32_t exit_code = STILL_ACTIVE;
    uint32_t suspend_count;
    std::condition_variable resume_cv;  // waited on with this object's lock
};

void abandon_owned_mutexes(ThreadState& state) {
    for (auto& mutex : state.owned_mutexes) {
        std::lock_guard<std::mutex> guard(mutex->lock);
        mutex->owner = 0;
        mutex->recursion = 0;
        mutex->abandoned = true;
        mutex->wake_waiters_locked();
    }
    state.owned_mutexes.clear();
}

// Threads not created through CreateThread (host threads, pool workers) abandon their mutexes here.
ThreadState::~ThreadState() {
    abandon_owned_mutexes(*this);
}

// Records a mutex the current thread just took ownership of, so its exit abandons it.
void note_acquired(DispatcherObject& object, const AcquireOutcome& outcome) {
    if (outcome.newly_owned) {
        t_thread.owned_mutexes.push_back(static_cast<MutexObject&>(object).shared_from_this());
    }
}

template <typename T>
std::shared_ptr<T> lookup_as(Handle handle, ObjectType type) {
    auto object = lookup_dispatcher_object(handle);
    if (!object || object->type != type) {
        return nullptr;
    }
    return std::static_pointer_cast<T>(std::move(object));
}

// ---------------------------------------------------------------------------
// Named objects (one namespace shared by events, semaphores and mutexes)
// ---------------------------------------------------------------------------

struct NamedObjects {
    std::mutex mutex;
    std::unordered_map<std::string, std::weak_ptr<DispatcherObject>> objects;
};

NamedObjects& named_objects() {
    static auto* names = new NamedObjects();
    return *names;
}

// Lock order: named-object mutex -> handle table mutex / object lock. Never the reverse.
template <typename Factory>
Handle create_dispatcher_handle(std::string_view name, ObjectType type, Factory make_object) {
    if (name.empty()) {
        const Handle handle = insert_dispatcher_object(make_object());
        SetLastError(ERROR_SUCCESS);
        return handle;
    }

    auto& names = named_objects();
    std::lock_guard<std::mutex> lock(names.mutex);
    const std::string key(name);
    auto it = names.objects.find(key);
    if (it != names.objects.end()) {
        if (auto existing = it->second.lock()) {
            if (existing->type != type) {
                SetLastError(ERROR_INVALID_HANDLE);
                return kNullHandle;
            }
            const Handle handle = insert_dispatcher_object(std::move(existing));
            SetLastError(ERROR_ALREADY_EXISTS);
            return handle;
        }
        names.objects.erase(it);
    }

    std::shared_ptr<DispatcherObject> object = make_object();
    object->name = key;
    names.objects.emplace(key, object);
    const Handle handle = insert_dispatcher_object(std::move(object));
    SetLastError(ERROR_SUCCESS);
    return handle;
}

std::string narrow_name(const char* name) {
    return name != nullptr ? std::string(name) : std::string{};
}

std::string widen_name(const char16_t* name) {
    return name != nullptr ? utf16_to_utf8(name) : std::string{};
}

Handle create_event(bool manual_reset, bool initial_state, std::string_view name) {
    return create_dispatcher_handle(name, ObjectType::Event, [&]() {
        return std::make_shared<EventObject>(manual_reset, initial_state);
    });
}

Handle create_semaphore(int32_t initial_count, int32_t maximum_count, std::string_view name) {
    if (maximum_count <= 0 || initial_count < 0 || initial_count > maximum_count) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return kNullHandle;
    }
    return create_dispatcher_handle(name, ObjectType::Semaphore, [&]() {
        return std::make_shared<SemaphoreObject>(initial_count, maximum_count);
    });
}

Handle create_mutex(bool initial_owner, std::string_view name) {
    // initial_owner is ignored when opening an existing named mutex (factory is not invoked).
    return create_dispatcher_handle(name, ObjectType::Mutex, [&]() {
        auto mutex = std::make_shared<MutexObject>();
        if (initial_owner) {
            const uint32_t thread_id = fast_current_thread_id();
            std::lock_guard<std::mutex> lock(mutex->lock);
            note_acquired(*mutex, mutex->acquire(thread_id));
        }
        return mutex;
    });
}

// ---------------------------------------------------------------------------
// Blocked-wait census: every thread parked in a WaitFor* call, with the state of the objects it
// waits on (boot report "blocked_waits"). A waiter still parked on an object that is signaled for
// it is a lost wakeup in this file; an object never signaled during the wait is the title's.
// ---------------------------------------------------------------------------

int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

}  // namespace

void note_gpu_fence_event(Handle handle, bool armed) {
    if (auto object = lookup_dispatcher_object(handle)) {
        object->gpu_fence_arms.fetch_add(armed ? 1 : -1, std::memory_order_relaxed);
    }
}

void DispatcherObject::note_signal(bool had_waiters) {
    if (had_waiters || wait_profile_on()) {
        last_signal_ns.store(steady_ns(), std::memory_order_relaxed);
    }
    last_signal_tid.store(fast_current_thread_id(), std::memory_order_relaxed);
    last_signal_caller.store(current_guest_caller(), std::memory_order_relaxed);
}

namespace {

constexpr uint32_t kCensusObjects = 4;  // objects described per wait (a wait-any/all may have 64)

struct BlockedWait {
    const WaitBlock* block = nullptr;
    uint32_t count = 0;
    bool wait_all = false;
    uint32_t timeout_ms = 0;
    int64_t since_ns = 0;
    uint64_t caller = 0;    // guest return address of the wait import (0: host thread / no hook)
    uint64_t since_ms = 0;  // boot ms at park (~0: no clock)
    std::array<Handle, kCensusObjects> handles{};
    std::array<std::shared_ptr<DispatcherObject>, kCensusObjects> objects{};
    std::array<uint32_t, kCensusObjects> seq_at_park{};
};

// One per thread that has ever parked in a WaitFor* call (registered once per thread lifetime,
// pruned lazily when the thread exits). Eliminates global mutex contention and per-wait map
// allocations across 52+ threads.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
struct alignas(64) BlockedWaitRecord {
    BlockedWaitRecord(uint32_t tid, bool created) : thread_id(tid), created_thread(created) {}

    uint32_t thread_id = 0;
    const bool created_thread;  // started by CreateThread
    std::mutex mutex;
    std::atomic<bool> active{false};
    BlockedWait wait;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

const char* object_type_name(ObjectType type) {
    switch (type) {
        case ObjectType::Event: return "event";
        case ObjectType::Semaphore: return "semaphore";
        case ObjectType::Mutex: return "mutex";
        case ObjectType::Thread: return "thread";
    }
    return "unknown";
}

struct BlockedWaits {
    std::mutex mutex;
    std::vector<std::weak_ptr<BlockedWaitRecord>> records;
};

BlockedWaits& blocked_waits() {
    static BlockedWaits* census = new BlockedWaits();  // never destroyed: threads may park at exit
    return *census;
}

BlockedWaitRecord& current_thread_blocked_wait(uint32_t thread_id) {
    if (!t_thread.blocked_wait) [[unlikely]] {
        auto rec = std::make_shared<BlockedWaitRecord>(thread_id, t_created_thread);
        BlockedWaits& census = blocked_waits();
        {
            std::lock_guard<std::mutex> guard(census.mutex);
            if (census.records.size() > 64) {
                std::erase_if(census.records, [](const std::weak_ptr<BlockedWaitRecord>& w) {
                    return w.expired();
                });
            }
            census.records.push_back(rec);
        }
        t_thread.blocked_wait = std::move(rec);
    } else if (t_thread.blocked_wait->thread_id != thread_id) [[unlikely]] {
        std::lock_guard<std::mutex> guard(t_thread.blocked_wait->mutex);
        t_thread.blocked_wait->thread_id = thread_id;
    }
    return *t_thread.blocked_wait;
}

// Registered right before a waiter parks, cleared when it returns; locks only this thread's own
// BlockedWaitRecord (zero cross-thread contention, zero heap allocations).
class ScopedBlockedWait {
public:
    ScopedBlockedWait(uint32_t thread_id, const WaitBlock& block, const Handle* handles,
                      const std::shared_ptr<DispatcherObject>* objects, uint32_t count, bool wait_all,
                      uint32_t timeout_ms)
        : caller_(current_guest_caller()),
          thread_wait_(count != 0 ? object_type_name(objects[0]->type) : nullptr, count != 0 ? handles[0] : 0,
                       caller_),
          record_(current_thread_blocked_wait(thread_id)),
          parkable_(timeout_ms) {
        std::lock_guard<std::mutex> guard(record_.mutex);
        BlockedWait& w = record_.wait;
        w.block = &block;
        w.count = count;
        w.wait_all = wait_all;
        w.timeout_ms = timeout_ms;
        w.since_ns = steady_ns();
        w.caller = caller_;
        w.since_ms = guest_wait_clock_ms();
        for (uint32_t i = 0; i < count && i < kCensusObjects; ++i) {
            w.handles[i] = handles[i];
            w.objects[i] = objects[i];
            w.seq_at_park[i] = objects[i]->signal_seq.load(std::memory_order_acquire);
        }
        for (uint32_t i = count; i < kCensusObjects; ++i) {
            w.handles[i] = 0;
            w.objects[i].reset();
            w.seq_at_park[i] = 0;
        }
        record_.active.store(true, std::memory_order_release);
    }
    ~ScopedBlockedWait() {
        std::lock_guard<std::mutex> guard(record_.mutex);
        record_.active.store(false, std::memory_order_release);
        for (auto& obj : record_.wait.objects) {
            obj.reset();
        }
        record_.wait.block = nullptr;
        record_.wait.count = 0;
    }
    ScopedBlockedWait(const ScopedBlockedWait&) = delete;
    ScopedBlockedWait& operator=(const ScopedBlockedWait&) = delete;

private:
    const uint64_t caller_;
    ScopedThreadWait thread_wait_;  // thread inventory: the kind of the first object waited on
    BlockedWaitRecord& record_;
    const ScopedParkableWait parkable_;
};

// ---------------------------------------------------------------------------
// Waiting
// ---------------------------------------------------------------------------

using ObjectArray = std::array<std::shared_ptr<DispatcherObject>, MAXIMUM_WAIT_OBJECTS>;

// Upper bound of the spin phase before a blocking wait parks the thread (multi-object / cold waits).
constexpr auto kWaitSpinWindow = std::chrono::microseconds(host_sleep::AdaptiveWaitSpinPolicy::kNativeColdUs);
host_sleep::ConcurrentSpinGate g_wait_spin_gate;

void update_spin_credit(DispatcherObject& object, bool hit) noexcept {
    const uint8_t cur = object.spin_credit.load(std::memory_order_relaxed);
    const uint8_t next = host_sleep::AdaptiveWaitSpinPolicy::next_credit(cur, hit);
    if (next != cur) {
        object.spin_credit.store(next, std::memory_order_relaxed);
    }
}

// Adaptive bounded pre-park spin (host_sleep::AdaptiveWaitSpinPolicy): catches fast signals within
// ~25-40 us BEFORE constructing ScopedBlockedWait and parking on condition_variable::wait_until.
// Idle/long-waiting Emscripten threads exit after a 64-iter zero-JS atomic poll; short timeouts
// (<= 2 ms) or recently contended objects spin with coarse clock checks under g_wait_spin_gate.
void spin_for_single_signal(DispatcherObject& object,
                            uint32_t seen,
                            uint32_t timeout_ms,
                            bool infinite,
                            Clock::time_point now,
                            Clock::time_point deadline) {
    if (object.signal_seq.load(std::memory_order_acquire) != seen) {
        update_spin_credit(object, true);
        return;
    }
    const uint8_t credit = object.spin_credit.load(std::memory_order_relaxed);
#ifdef __EMSCRIPTEN__
    for (uint32_t iter = 0; iter < 64u; ++iter) {
        if (object.signal_seq.load(std::memory_order_acquire) != seen) {
            update_spin_credit(object, true);
            return;
        }
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    const int64_t budget_us =
        host_sleep::AdaptiveWaitSpinPolicy::budget_us(timeout_ms, infinite, credit, /*emscripten=*/true);
    if (budget_us <= 0) {
        return;
    }
    const host_sleep::ConcurrentSpinGate::Lease lease(g_wait_spin_gate);
    if (!lease.acquired()) {
        return;
    }
    const Clock::time_point spin_start = (!infinite && now != Clock::time_point{}) ? now : Clock::now();
    if (!infinite && spin_start >= deadline) {
        update_spin_credit(object, false);
        return;
    }
    const Clock::time_point window_end = spin_start + std::chrono::microseconds(budget_us);
    const Clock::time_point spin_end = (!infinite && deadline < window_end) ? deadline : window_end;
    uint32_t backoff = 1u;
    for (uint32_t batch = 0; batch < 16u; ++batch) {
        for (uint32_t poll = 0; poll < 64u; ++poll) {
            if (object.signal_seq.load(std::memory_order_acquire) != seen) {
                update_spin_credit(object, true);
                return;
            }
            for (uint32_t p = 0; p < backoff; ++p) {
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
        }
        if (Clock::now() >= spin_end) {
            break;
        }
        if (backoff < 32u) {
            backoff <<= 1;
        }
    }
    update_spin_credit(object, false);
#else
    if (infinite) {
        now = Clock::now();
    } else if (now >= deadline) {
        return;
    }
    const int64_t budget_us =
        host_sleep::AdaptiveWaitSpinPolicy::budget_us(timeout_ms, infinite, credit, /*emscripten=*/false);
    const Clock::time_point window_end = now + std::chrono::microseconds(budget_us);
    const Clock::time_point spin_end = (!infinite && deadline < window_end) ? deadline : window_end;
    uint32_t backoff = 1u;
    for (uint32_t iter = 1;; ++iter) {
        if (object.signal_seq.load(std::memory_order_acquire) != seen) {
            update_spin_credit(object, true);
            return;
        }
        for (uint32_t p = 0; p < backoff; ++p) {
            cpu_pause();
        }
        if ((iter & 63u) == 0) {
            if (Clock::now() >= spin_end) {
                update_spin_credit(object, false);
                return;
            }
            if (backoff < 8u) {
                backoff <<= 1;
            }
        }
        if ((iter & 31u) == 0) {
            std::this_thread::yield();
        }
    }
#endif
}

void spin_for_signal(const ObjectArray& objects,
                     uint32_t count,
                     bool infinite,
                     Clock::time_point now,
                     Clock::time_point deadline) {
    std::array<uint32_t, MAXIMUM_WAIT_OBJECTS> seen{};
    for (uint32_t i = 0; i < count; ++i) {
        seen[i] = objects[i]->signal_seq.load(std::memory_order_acquire);
    }
#ifdef __EMSCRIPTEN__
    (void)infinite;
    (void)now;
    (void)deadline;
    for (uint32_t iter = 0; iter < 32u; ++iter) {
        for (uint32_t i = 0; i < count; ++i) {
            if (objects[i]->signal_seq.load(std::memory_order_acquire) != seen[i]) {
                return;
            }
        }
    }
#else
    if (infinite) {
        now = Clock::now();
    } else if (now >= deadline) {
        return;
    }
    const Clock::time_point window_end = now + kWaitSpinWindow;
    const Clock::time_point spin_end =
        (!infinite && deadline < window_end) ? deadline : window_end;
    for (uint32_t iter = 1;; ++iter) {
        for (uint32_t i = 0; i < count; ++i) {
            if (objects[i]->signal_seq.load(std::memory_order_acquire) != seen[i]) {
                return;
            }
        }
        cpu_pause();
        if ((iter & 63u) == 0 && Clock::now() >= spin_end) {
            return;
        }
        if ((iter & 31u) == 0) {
            std::this_thread::yield();
        }
    }
#endif
}

// Wait-any, one object lock at a time in index order (so the lowest signaled index wins among
// those seen). With `enqueue`, the block is queued on every object found unsignaled, atomically
// with that check, so a later signal hands the object off instead of being lost. Returns true
// once the block is claimed (by this call or, while enqueuing, by a concurrent handoff).
bool try_wait_any(const ObjectArray& objects, uint32_t count, WaitBlock& block, bool enqueue,
                  uint32_t& registered) {
    for (uint32_t i = 0; i < count; ++i) {
        DispatcherObject& object = *objects[i];
        std::lock_guard<std::mutex> guard(object.lock);
        if (object.is_signaled_for(block.thread_id)) {
            uint32_t expected = WaitBlock::kWaiting;
            if (block.state.compare_exchange_strong(expected, WaitBlock::kClaimed,
                                                    std::memory_order_acq_rel)) {
                const AcquireOutcome outcome = object.acquire(block.thread_id);
                block.index = i;
                block.abandoned = outcome.abandoned;
                block.newly_owned = outcome.newly_owned;
                block.state.store(WaitBlock::kSatisfied, std::memory_order_release);
            }
            return true;
        }
        if (enqueue) {
            if (block.state.load(std::memory_order_acquire) != WaitBlock::kWaiting) {
                return true;  // handed off through an object queued earlier in this pass
            }
            object.add_waiter_locked({&block, i});
            registered = i + 1;
        }
    }
    return false;
}

void unregister_wait_block(const ObjectArray& objects, uint32_t registered, WaitBlock& block) {
    for (uint32_t i = 0; i < registered; ++i) {
        DispatcherObject& object = *objects[i];
        std::lock_guard<std::mutex> guard(object.lock);
        object.erase_waiter_locked(&block);
    }
}

// Wait-all: all object locks taken in address order, then everything or nothing is acquired.
// With `enqueue`, the block is queued on every object while they are all still locked.
bool try_wait_all(const ObjectArray& objects,
                  const std::array<uint32_t, MAXIMUM_WAIT_OBJECTS>& lock_order,
                  uint32_t count,
                  WaitBlock& block,
                  bool enqueue,
                  uint32_t& result) {
    for (uint32_t k = 0; k < count; ++k) {
        objects[lock_order[k]]->lock.lock();
    }
    bool satisfied = true;
    for (uint32_t i = 0; i < count && satisfied; ++i) {
        satisfied = objects[i]->is_signaled_for(block.thread_id);
    }
    if (satisfied) {
        uint32_t first_abandoned = count;
        for (uint32_t i = 0; i < count; ++i) {
            const AcquireOutcome outcome = objects[i]->acquire(block.thread_id);
            note_acquired(*objects[i], outcome);
            if (outcome.abandoned && first_abandoned == count) {
                first_abandoned = i;
            }
        }
        result = first_abandoned < count ? WAIT_ABANDONED_0 + first_abandoned : WAIT_OBJECT_0;
    } else if (enqueue) {
        for (uint32_t i = 0; i < count; ++i) {
            objects[i]->add_waiter_locked({&block, i});
        }
    }
    for (uint32_t k = count; k-- > 0;) {
        objects[lock_order[k]]->lock.unlock();
    }
    return satisfied;
}

// Dedicated single-object wait fast path: avoids constructing the 64-element ObjectArray, avoids
// Clock::now() and WaitBlock setup on immediate satisfaction or zero-timeout polls, and reuses the
// thread-local WaitBlock when blocking.
uint32_t wait_for_single_object(Handle handle, uint32_t timeout_ms) {
    auto object = lookup_dispatcher_object(handle);
    if (!object) {
        SetLastError(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    }

    // Lock-free fast paths for sticky signaled states (manual-reset event, exited thread) and
    // zero-timeout polls on unsignaled events, semaphores, and running threads.
    switch (object->type) {
        case ObjectType::Event: {
            const auto& ev = static_cast<const EventObject&>(*object);
            const bool sig = ev.signaled_atomic.load(std::memory_order_acquire);
            if (ev.manual_reset && sig) {
                return WAIT_OBJECT_0;
            }
            if (timeout_ms == 0 && !sig) {
                return WAIT_TIMEOUT;
            }
            break;
        }
        case ObjectType::Semaphore: {
            if (timeout_ms == 0 &&
                static_cast<const SemaphoreObject&>(*object).count_atomic.load(std::memory_order_acquire) <= 0) {
                return WAIT_TIMEOUT;
            }
            break;
        }
        case ObjectType::Thread: {
            const bool exited =
                static_cast<const ThreadObject&>(*object).exited_atomic.load(std::memory_order_acquire);
            if (exited) {
                return WAIT_OBJECT_0;
            }
            if (timeout_ms == 0) {
                return WAIT_TIMEOUT;
            }
            break;
        }
        case ObjectType::Mutex:
            break;
    }

    const uint32_t thread_id = fast_current_thread_id();

    uint32_t initial_seq = 0;
    {
        AcquireOutcome outcome{};
        bool acquired = false;
        {
            std::lock_guard<std::mutex> guard(object->lock);
            if (object->is_signaled_for(thread_id)) {
                outcome = object->acquire(thread_id);
                acquired = true;
            } else if (timeout_ms == 0) {
                return WAIT_TIMEOUT;
            } else {
                initial_seq = object->signal_seq.load(std::memory_order_relaxed);
            }
        }
        if (acquired) {
            note_acquired(*object, outcome);
            return outcome.abandoned ? WAIT_ABANDONED_0 : WAIT_OBJECT_0;
        }
    }

    const bool infinite = timeout_ms == INFINITE_TIMEOUT;
    const Clock::time_point now = infinite ? Clock::time_point{} : Clock::now();
    const Clock::time_point deadline =
        infinite ? Clock::time_point::max() : now + std::chrono::milliseconds(timeout_ms);

    std::optional<HostGpuWaitScope> gpu_wait;
    if (object->gpu_fence_arms.load(std::memory_order_relaxed) > 0) {
        gpu_wait.emplace();
    }

    spin_for_single_signal(*object, initial_seq, timeout_ms, infinite, now, deadline);

    ScopedWaitBlock scoped_block(thread_id, false);
    WaitBlock& block = scoped_block.get();
    bool enqueued = false;
    {
        AcquireOutcome outcome{};
        bool acquired = false;
        {
            std::lock_guard<std::mutex> guard(object->lock);
            if (object->is_signaled_for(thread_id)) {
                outcome = object->acquire(thread_id);
                acquired = true;
            } else if (infinite || Clock::now() < deadline) {
                object->add_waiter_locked({&block, 0});
                enqueued = true;
            }
        }
        if (acquired) {
            note_acquired(*object, outcome);
            return outcome.abandoned ? WAIT_ABANDONED_0 : WAIT_OBJECT_0;
        }
    }

    if (!enqueued) {
        return WAIT_TIMEOUT;
    }

    {
        const std::shared_ptr<DispatcherObject> census_object = object;
        const ScopedBlockedWait census(thread_id, block, &handle, &census_object, 1, false, timeout_ms);
        const guest_window::ScopedSuspendWritePins suspend_pins;
        std::unique_lock<std::mutex> guard(block.mutex);
        const auto done = [&]() {
            return block.state.load(std::memory_order_acquire) == WaitBlock::kSatisfied;
        };
        if (infinite) {
            block.cv.wait(guard, done);
        } else if (!block.cv.wait_until(guard, deadline, done)) {
            uint32_t expected = WaitBlock::kWaiting;
            if (!block.state.compare_exchange_strong(expected, WaitBlock::kTimedOut,
                                                     std::memory_order_acq_rel)) {
                block.cv.wait(guard, done);  // a handoff won the race; it completes shortly
            }
        }
    }

    if (block.state.load(std::memory_order_acquire) != WaitBlock::kSatisfied) {
        std::lock_guard<std::mutex> guard(object->lock);
        object->erase_waiter_locked(&block);
        return WAIT_TIMEOUT;
    }
    note_parked_wake(block);
    note_acquired(*object, {block.abandoned, block.newly_owned});
    return block.abandoned ? WAIT_ABANDONED_0 : WAIT_OBJECT_0;
}

uint32_t wait_any(const ObjectArray& objects, const Handle* handles, uint32_t count, uint32_t thread_id,
                  uint32_t timeout_ms, bool infinite, Clock::time_point now, Clock::time_point deadline) {
    ScopedWaitBlock scoped_block(thread_id, false);
    WaitBlock& block = scoped_block.get();
    uint32_t registered = 0;
    bool claimed = try_wait_any(objects, count, block, false, registered);
    if (claimed) {
        note_acquired(*objects[block.index], {block.abandoned, block.newly_owned});
        return (block.abandoned ? WAIT_ABANDONED_0 : WAIT_OBJECT_0) + block.index;
    }
    if (timeout_ms == 0) {
        return WAIT_TIMEOUT;
    }

    spin_for_signal(objects, count, infinite, now, deadline);
    claimed = try_wait_any(objects, count, block, false, registered);
    if (claimed) {
        note_acquired(*objects[block.index], {block.abandoned, block.newly_owned});
        return (block.abandoned ? WAIT_ABANDONED_0 : WAIT_OBJECT_0) + block.index;
    }
    if (!infinite && Clock::now() >= deadline) {
        return WAIT_TIMEOUT;
    }

    claimed = try_wait_any(objects, count, block, true, registered);
    if (claimed && registered == 0) {
        note_acquired(*objects[block.index], {block.abandoned, block.newly_owned});
        return (block.abandoned ? WAIT_ABANDONED_0 : WAIT_OBJECT_0) + block.index;
    }

    if (claimed || registered != 0) {
        const ScopedBlockedWait census(thread_id, block, handles, objects.data(), count, false, timeout_ms);
        const guest_window::ScopedSuspendWritePins suspend_pins;
        std::unique_lock<std::mutex> guard(block.mutex);
        const auto done = [&]() {
            return block.state.load(std::memory_order_acquire) == WaitBlock::kSatisfied;
        };
        if (infinite) {
            block.cv.wait(guard, done);
        } else if (!block.cv.wait_until(guard, deadline, done)) {
            uint32_t expected = WaitBlock::kWaiting;
            if (!block.state.compare_exchange_strong(expected, WaitBlock::kTimedOut,
                                                     std::memory_order_acq_rel)) {
                block.cv.wait(guard, done);  // a handoff won the race; it completes shortly
            }
        }
    }
    unregister_wait_block(objects, registered, block);

    if (block.state.load(std::memory_order_acquire) != WaitBlock::kSatisfied) {
        return WAIT_TIMEOUT;
    }
    note_parked_wake(block);
    note_acquired(*objects[block.index], {block.abandoned, block.newly_owned});
    return (block.abandoned ? WAIT_ABANDONED_0 : WAIT_OBJECT_0) + block.index;
}

uint32_t wait_all(const ObjectArray& objects, const Handle* handles, uint32_t count, uint32_t thread_id,
                  uint32_t timeout_ms, bool infinite, Clock::time_point now, Clock::time_point deadline) {
    std::array<uint32_t, MAXIMUM_WAIT_OBJECTS> lock_order{};
    for (uint32_t i = 0; i < count; ++i) {
        lock_order[i] = i;
    }
    std::sort(lock_order.begin(), lock_order.begin() + count, [&](uint32_t a, uint32_t b) {
        return std::less<const DispatcherObject*>()(objects[a].get(), objects[b].get());
    });

    ScopedWaitBlock scoped_block(thread_id, true);
    WaitBlock& block = scoped_block.get();
    bool registered = false;
    bool spun = timeout_ms == 0;  // a poll never spins
    uint32_t result = WAIT_TIMEOUT;
    for (;;) {
        const uint32_t seen = block.wake_seq.load(std::memory_order_acquire);
        const bool enqueue = spun && !registered && timeout_ms != 0;
        if (try_wait_all(objects, lock_order, count, block, enqueue, result)) {
            break;
        }
        if (timeout_ms == 0) {
            result = WAIT_TIMEOUT;
            break;
        }
        registered = registered || enqueue;
        if (!infinite && Clock::now() >= deadline) {
            result = WAIT_TIMEOUT;
            break;
        }
        if (!spun) {
            spun = true;
            spin_for_signal(objects, count, infinite, now, deadline);
            continue;
        }
        const ScopedBlockedWait census(thread_id, block, handles, objects.data(), count, true, timeout_ms);
        const guest_window::ScopedSuspendWritePins suspend_pins;
        std::unique_lock<std::mutex> guard(block.mutex);
        const auto woken = [&]() { return block.wake_seq.load(std::memory_order_acquire) != seen; };
        if (infinite) {
            block.cv.wait(guard, woken);
        } else {
            block.cv.wait_until(guard, deadline, woken);
        }
    }
    if (registered) {
        unregister_wait_block(objects, count, block);
    }
    return result;
}

uint32_t wait_for_objects(uint32_t count,
                          const Handle* handles,
                          bool wait_all_objects,
                          uint32_t timeout_ms) {
    if (count == 0 || count > MAXIMUM_WAIT_OBJECTS || handles == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    if (count == 1) {
        return wait_for_single_object(handles[0], timeout_ms);
    }

    // Handle lookups take the handle-table lock, so resolve them before any object lock.
    ObjectArray objects;
    for (uint32_t i = 0; i < count; ++i) {
        objects[i] = lookup_dispatcher_object(handles[i]);
        if (!objects[i]) {
            SetLastError(ERROR_INVALID_HANDLE);
            return WAIT_FAILED;
        }
    }
    if (wait_all_objects) {
        // Win32 rejects the same object appearing twice in a wait-all set.
        for (uint32_t i = 0; i < count; ++i) {
            for (uint32_t j = i + 1; j < count; ++j) {
                if (objects[i] == objects[j]) {
                    SetLastError(ERROR_INVALID_PARAMETER);
                    return WAIT_FAILED;
                }
            }
        }
    }

    std::optional<HostGpuWaitScope> gpu_wait;
    if (timeout_ms != 0) {
        for (uint32_t i = 0; i < count; ++i) {
            if (objects[i]->gpu_fence_arms.load(std::memory_order_relaxed) > 0) {
                gpu_wait.emplace();
                break;
            }
        }
    }

    const uint32_t thread_id = fast_current_thread_id();
    const bool infinite = timeout_ms == INFINITE_TIMEOUT;
    const Clock::time_point now = (infinite || timeout_ms == 0) ? Clock::time_point{} : Clock::now();
    const Clock::time_point deadline =
        (infinite || timeout_ms == 0) ? Clock::time_point::min()
                                      : now + std::chrono::milliseconds(timeout_ms);
    return wait_all_objects
               ? wait_all(objects, handles, count, thread_id, timeout_ms, infinite, now, deadline)
               : wait_any(objects, handles, count, thread_id, timeout_ms, infinite, now, deadline);
}

// ---------------------------------------------------------------------------
// Condition variables: waiters parked in a process-wide table keyed by the guest address
// ---------------------------------------------------------------------------

struct CvWaiter {
    uint64_t key = 0;
    std::condition_variable cv;
    bool signaled = false;
    CvWaiter* prev = nullptr;
    CvWaiter* next = nullptr;

    void reset(uint64_t wait_key) {
        key = wait_key;
        signaled = false;
        prev = nullptr;
        next = nullptr;
    }
};

struct ReusableCvWaiterSlot {
    CvWaiter waiter;
    bool in_use = false;
};

thread_local ReusableCvWaiterSlot t_cv_waiter;

class ScopedCvWaiter {
public:
    explicit ScopedCvWaiter(uint64_t key) {
        if (!t_cv_waiter.in_use) {
            t_cv_waiter.in_use = true;
            waiter_ = &t_cv_waiter.waiter;
            owns_tls_ = true;
        } else {
            fallback_.emplace();
            waiter_ = &*fallback_;
            owns_tls_ = false;
        }
        waiter_->reset(key);
    }

    ~ScopedCvWaiter() {
        if (owns_tls_) {
            t_cv_waiter.in_use = false;
        }
    }

    ScopedCvWaiter(const ScopedCvWaiter&) = delete;
    ScopedCvWaiter& operator=(const ScopedCvWaiter&) = delete;

    CvWaiter& get() { return *waiter_; }

private:
    CvWaiter* waiter_ = nullptr;
    std::optional<CvWaiter> fallback_;
    bool owns_tls_ = false;
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
struct alignas(64) CvBucket {
    std::mutex mutex;
    std::atomic<uint32_t> waiter_count{0};
    CvWaiter* head = nullptr;
    CvWaiter* tail = nullptr;

    void push_back(CvWaiter* waiter) {
        waiter->prev = tail;
        waiter->next = nullptr;
        if (tail != nullptr) {
            tail->next = waiter;
        } else {
            head = waiter;
        }
        tail = waiter;
        waiter_count.fetch_add(1, std::memory_order_seq_cst);
    }

    void unlink(CvWaiter* waiter) {
        if (waiter->prev != nullptr) {
            waiter->prev->next = waiter->next;
        } else {
            head = waiter->next;
        }
        if (waiter->next != nullptr) {
            waiter->next->prev = waiter->prev;
        } else {
            tail = waiter->prev;
        }
        waiter->prev = nullptr;
        waiter->next = nullptr;
        waiter_count.fetch_sub(1, std::memory_order_release);
    }
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

constexpr size_t kCvBucketCount = 64;

CvBucket& cv_bucket(uint64_t key) {
    static auto* buckets = new std::array<CvBucket, kCvBucketCount>();
    uint64_t h = key;
    h ^= h >> 17;
    h *= 0x9E3779B97F4A7C15ull;
    return (*buckets)[static_cast<size_t>(h >> 58) % kCvBucketCount];
}

// The waiter is queued before the caller's lock is released, so a wake issued by a thread that
// acquired that lock afterwards always finds it (no lost wakeups).
template <typename Release, typename Reacquire>
bool sleep_on_condition_variable(uint64_t key,
                                 const char* diag_kind,
                                 uint32_t timeout_ms,
                                 Release release_lock,
                                 Reacquire reacquire_lock) {
    const bool infinite = timeout_ms == INFINITE_TIMEOUT;
    const Clock::time_point deadline =
        (infinite || timeout_ms == 0) ? Clock::time_point::min()
                                      : Clock::now() + std::chrono::milliseconds(timeout_ms);

    CvBucket& bucket = cv_bucket(key);
    ScopedCvWaiter scoped_waiter(key);
    CvWaiter& waiter = scoped_waiter.get();
    {
        std::lock_guard<std::mutex> lock(bucket.mutex);
        bucket.push_back(&waiter);
    }

    release_lock();

    bool signaled = false;
    {
        // Blocking: suspend this thread's guest_window WritePins (e.g. the thunk's pins on the CV
        // and its lock) so window run relocations never deadlock on a sleeping waiter.
        std::optional<guest_window::ScopedSuspendWritePins> suspend_pins;
        if (infinite || timeout_ms != 0) {
            suspend_pins.emplace();
        }
        std::unique_lock<std::mutex> lock(bucket.mutex);
        if (!waiter.signaled && (infinite || timeout_ms != 0)) {
            const ScopedBlockedSync diag(fast_current_thread_id(), diag_kind, key);
            const ScopedParkableWait parkable(timeout_ms);
            if (infinite) {
                waiter.cv.wait(lock, [&]() { return waiter.signaled; });
            } else {
                waiter.cv.wait_until(lock, deadline, [&]() { return waiter.signaled; });
            }
        }
        signaled = waiter.signaled;
        if (!signaled) {
            bucket.unlink(&waiter);
        }
    }

    reacquire_lock();
    if (!signaled) {
        SetLastError(ERROR_TIMEOUT);
    }
    return signaled;
}

void wake_condition_variable(uint64_t key, bool wake_all) {
    CvBucket& bucket = cv_bucket(key);
    // Pairs with push_back's seq_cst increment so a wake issued immediately after updating the
    // predicate and releasing the user lock never misses a waiter queued before lock release.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (bucket.waiter_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(bucket.mutex);
    CvWaiter* waiter = bucket.head;
    while (waiter != nullptr) {
        CvWaiter* next = waiter->next;
        if (waiter->key == key) {
            bucket.unlink(waiter);
            waiter->signaled = true;
            // Notify under the bucket lock: the waiter owns this node and may return once unlocked.
            waiter->cv.notify_one();
            if (!wake_all) {
                break;
            }
        }
        waiter = next;
    }
}

// ---------------------------------------------------------------------------
// WaitOnAddress / WakeByAddressSingle / WakeByAddressAll
// ---------------------------------------------------------------------------
// 64 cache-line-aligned wait buckets sharded by canonical address key, with a lock-free atomic
// comparison fast path and thread-local intrusive waiter nodes (zero per-wait heap allocations).

struct AddrWaiter {
    uint64_t key = 0;
    std::condition_variable cv;
    bool woken = false;
    AddrWaiter* prev = nullptr;
    AddrWaiter* next = nullptr;

    void reset(uint64_t wait_key) {
        key = wait_key;
        woken = false;
        prev = nullptr;
        next = nullptr;
    }
};

struct ReusableAddrWaiterSlot {
    AddrWaiter waiter;
    bool in_use = false;
};

thread_local ReusableAddrWaiterSlot t_addr_waiter;

class ScopedAddrWaiter {
public:
    explicit ScopedAddrWaiter(uint64_t key) {
        if (!t_addr_waiter.in_use) {
            t_addr_waiter.in_use = true;
            waiter_ = &t_addr_waiter.waiter;
            owns_tls_ = true;
        } else {
            fallback_.emplace();
            waiter_ = &*fallback_;
            owns_tls_ = false;
        }
        waiter_->reset(key);
    }

    ~ScopedAddrWaiter() {
        if (owns_tls_) {
            t_addr_waiter.in_use = false;
        }
    }

    ScopedAddrWaiter(const ScopedAddrWaiter&) = delete;
    ScopedAddrWaiter& operator=(const ScopedAddrWaiter&) = delete;

    AddrWaiter& get() { return *waiter_; }

private:
    AddrWaiter* waiter_ = nullptr;
    std::optional<AddrWaiter> fallback_;
    bool owns_tls_ = false;
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
struct alignas(64) AddrWaitBucket {
    std::mutex mutex;
    std::atomic<uint32_t> waiter_count{0};
    AddrWaiter* head = nullptr;
    AddrWaiter* tail = nullptr;

    void push_back(AddrWaiter* waiter) {
        waiter->prev = tail;
        waiter->next = nullptr;
        if (tail != nullptr) {
            tail->next = waiter;
        } else {
            head = waiter;
        }
        tail = waiter;
        waiter_count.fetch_add(1, std::memory_order_seq_cst);
    }

    void unlink(AddrWaiter* waiter) {
        if (waiter->prev != nullptr) {
            waiter->prev->next = waiter->next;
        } else {
            head = waiter->next;
        }
        if (waiter->next != nullptr) {
            waiter->next->prev = waiter->prev;
        } else {
            tail = waiter->prev;
        }
        waiter->prev = nullptr;
        waiter->next = nullptr;
        waiter_count.fetch_sub(1, std::memory_order_release);
    }
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

constexpr size_t kAddrWaitBucketCount = 64;

AddrWaitBucket& addr_wait_bucket(uint64_t key) {
    static auto* buckets = new std::array<AddrWaitBucket, kAddrWaitBucketCount>();
    const size_t idx = static_cast<size_t>(((key >> 6) ^ (key >> 12)) & (kAddrWaitBucketCount - 1));
    return (*buckets)[idx];
}

uint64_t load_compare_value(const void* compare_address, size_t size) {
    uint64_t val = 0;
    std::memcpy(&val, compare_address, size);
    return val;
}

uint64_t load_address_atomic(const volatile void* address, size_t size) {
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(address);
    auto* non_vol = const_cast<void*>(static_cast<const volatile void*>(address));
    switch (size) {
        case 1:
            return std::atomic_ref<uint8_t>(*static_cast<uint8_t*>(non_vol))
                .load(std::memory_order_acquire);
        case 2:
            if ((ptr & 1u) == 0u) [[likely]] {
                return std::atomic_ref<uint16_t>(*static_cast<uint16_t*>(non_vol))
                    .load(std::memory_order_acquire);
            }
            break;
        case 4:
            if ((ptr & 3u) == 0u) [[likely]] {
                return std::atomic_ref<uint32_t>(*static_cast<uint32_t*>(non_vol))
                    .load(std::memory_order_acquire);
            }
            break;
        case 8:
            if ((ptr & 7u) == 0u) [[likely]] {
                return std::atomic_ref<uint64_t>(*static_cast<uint64_t*>(non_vol))
                    .load(std::memory_order_acquire);
            }
            break;
        default:
            return 0;
    }
    // Unaligned fallback: byte-wise atomic acquire loads to stay race-free.
    uint64_t out = 0;
    auto* bytes = static_cast<uint8_t*>(non_vol);
    for (size_t i = 0; i < size; ++i) {
        const uint8_t b = std::atomic_ref<uint8_t>(bytes[i]).load(std::memory_order_acquire);
        out |= static_cast<uint64_t>(b) << (i * 8);
    }
    return out;
}

// Reads the live target bytes for WaitOnAddress. When `window_va != 0`, always re-translates the
// window VA so slot relocations and bounce copies still observe concurrent guest stores.
uint64_t load_wait_address(const volatile void* address, uint64_t window_va, size_t size) {
    if (window_va == 0) [[likely]] {
        return load_address_atomic(address, size);
    }
    if (void* live = guest_window::contiguous(window_va, size)) [[likely]] {
        return load_address_atomic(live, size);
    }
    uint64_t out = 0;
    for (size_t i = 0; i < size; ++i) {
        auto* byte_ptr = static_cast<uint8_t*>(guest_window::translate(window_va + i));
        if (byte_ptr == nullptr) {
            return load_address_atomic(address, size);
        }
        const uint8_t b = std::atomic_ref<uint8_t>(*byte_ptr).load(std::memory_order_acquire);
        out |= static_cast<uint64_t>(b) << (i * 8);
    }
    return out;
}

void wake_by_address(void* address, bool wake_all) {
    if (address == nullptr) {
        return;
    }
    const uint64_t key = guest_window::canonical_sync_key(address);
    AddrWaitBucket& bucket = addr_wait_bucket(key);
    // Pairs with push_back's seq_cst increment + waiter's subsequent atomic re-read of *address.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (bucket.waiter_count.load(std::memory_order_acquire) == 0) [[likely]] {
        return;
    }
    std::lock_guard<std::mutex> lock(bucket.mutex);
    AddrWaiter* waiter = bucket.head;
    while (waiter != nullptr) {
        AddrWaiter* next = waiter->next;
        if (waiter->key == key) {
            bucket.unlink(waiter);
            waiter->woken = true;
            waiter->cv.notify_one();
            if (!wake_all) {
                break;
            }
        }
        waiter = next;
    }
}

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

struct LiveGuestThreadGuard {
    bool active = true;
    void release() noexcept {
        if (active) {
            active = false;
            g_live_guest_threads.fetch_sub(1, std::memory_order_release);
        }
    }
    ~LiveGuestThreadGuard() { release(); }
};

void thread_trampoline(std::shared_ptr<ThreadObject> self) {
    LiveGuestThreadGuard live_guard;
    playgta6::os::name_this_thread(L"pg6-guest-thread");
    t_thread.info = self->info;
    t_thread_id = self->info->id;
    t_created_thread = true;
    bind_thread_info(*self->info);
    {
        std::unique_lock<std::mutex> lock(self->lock);
        self->resume_cv.wait(lock, [&]() { return self->suspend_count == 0; });
    }

    const uint32_t exit_code = self->start(self->parameter);
    finish_thread_info(*self->info);

    // Abandon owned mutexes before the thread handle becomes signaled, so a thread that waited
    // on the handle observes WAIT_ABANDONED on those mutexes.
    abandon_owned_mutexes(t_thread);
    // Decrement live guest count before waking waiters on the thread handle so WaitForSingleObject
    // callers immediately observe the exited count.
    live_guard.release();
    std::lock_guard<std::mutex> lock(self->lock);
    self->exit_code = exit_code;
    self->exited = true;
    self->exited_atomic.store(true, std::memory_order_release);
    self->wake_waiters_locked();
}

// ---------------------------------------------------------------------------
// Thread pool: one bounded process pool on top of the O3 XTaskQueue worker port
// ---------------------------------------------------------------------------

struct ThreadPool {
    std::mutex mutex;
    std::unique_ptr<XTaskQueue> queue;
    uint32_t max_threads = kDefaultThreadPoolThreads;
};

ThreadPool& thread_pool() {
    static ThreadPool pool;
    return pool;
}

std::atomic<uint32_t> g_forced_submit_failures{0};

bool submit_to_pool(std::function<void()> callback) {
    for (uint32_t forced = g_forced_submit_failures.load(std::memory_order_relaxed); forced != 0;) {
        if (g_forced_submit_failures.compare_exchange_weak(forced, forced - 1, std::memory_order_relaxed)) {
            return false;  // test seam: stands in for a pool that refuses the work
        }
    }
    auto& pool = thread_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    if (!pool.queue) {
        pool.queue = XTaskQueue::create_dedicated_pool(pool.max_threads);
    }
    return pool.queue->submit_work(std::move(callback));
}

void run_work_callback(const std::shared_ptr<Pg6TpWork>& work, uint64_t epoch) {
    {
        std::lock_guard<std::mutex> lock(work->mutex);
        if (epoch != work->epoch) {
            return;  // canceled by WaitForThreadpoolWorkCallbacks(cancel = TRUE)
        }
        --work->queued;
        ++work->running;
    }

    Pg6TpCallbackInstance instance;
    work->callback(&instance, work->context, work.get());

    {
        std::lock_guard<std::mutex> lock(work->mutex);
        --work->running;
    }
    work->idle_cv.notify_all();
}

}  // namespace

// ---------------------------------------------------------------------------
// Runtime configuration
// ---------------------------------------------------------------------------

bool set_process_affinity_mask(uint64_t mask) {
    if (mask == 0) {
        return false;
    }
    g_process_affinity_mask.store(mask, std::memory_order_relaxed);
    return true;
}

uint64_t get_process_affinity_mask() {
    return g_process_affinity_mask.load(std::memory_order_relaxed);
}

bool set_thread_pool_max_threads(uint32_t count) {
    if (count == 0 || count > kMaxThreadPoolThreads) {
        return false;
    }
    auto& pool = thread_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    pool.max_threads = count;
    return true;
}

uint32_t thread_pool_max_threads() {
    auto& pool = thread_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    return pool.max_threads;
}

void shutdown_thread_pool() {
    std::unique_ptr<XTaskQueue> queue;
    {
        auto& pool = thread_pool();
        std::lock_guard<std::mutex> lock(pool.mutex);
        queue = std::move(pool.queue);
    }
    if (queue) {
        // Workers drain the remaining queue before exiting; terminate joins them.
        queue->terminate(/*wait=*/true, /*cancel_pending=*/false);
    }
}

// ---------------------------------------------------------------------------
// Events (declared in os/win32_kernel.h)
// ---------------------------------------------------------------------------

Handle CreateEventA(void* security_attributes,
                    bool manual_reset,
                    bool initial_state,
                    const char* name) {
    (void)security_attributes;
    return create_event(manual_reset, initial_state, narrow_name(name));
}

Handle CreateEventW(void* security_attributes,
                    bool manual_reset,
                    bool initial_state,
                    const char16_t* name) {
    (void)security_attributes;
    return create_event(manual_reset, initial_state, widen_name(name));
}

std::string blocked_waits_json(uint32_t min_blocked_ms) {
    struct Entry {
        uint32_t thread_id;
        BlockedWait wait;
    };
    std::vector<std::shared_ptr<BlockedWaitRecord>> live_records;
    {
        BlockedWaits& census = blocked_waits();
        std::lock_guard<std::mutex> guard(census.mutex);
        std::erase_if(census.records, [&](const std::weak_ptr<BlockedWaitRecord>& wp) {
            if (auto sp = wp.lock()) {
                live_records.push_back(std::move(sp));
                return false;
            }
            return true;
        });
    }
    std::vector<Entry> entries;
    entries.reserve(live_records.size());
    for (const auto& rec : live_records) {
        if (!rec->active.load(std::memory_order_acquire)) {
            continue;
        }
        std::lock_guard<std::mutex> guard(rec->mutex);
        if (rec->active.load(std::memory_order_relaxed)) {
            entries.push_back({rec->thread_id, rec->wait});
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.thread_id < b.thread_id; });
    const int64_t now = steady_ns();
    std::string o = "[";
    bool first = true;
    char buf[512];
    for (const Entry& e : entries) {
        const BlockedWait& w = e.wait;
        const double blocked_ms = static_cast<double>(now - w.since_ns) / 1e6;
        if (blocked_ms < static_cast<double>(min_blocked_ms)) {
            continue;
        }
        std::snprintf(buf, sizeof(buf),
                      "%s\n    {\"thread_id\": %u, \"blocked_ms\": %.1f, \"timeout_ms\": %d, \"wait_all\": %s, "
                      "\"handle_count\": %u, \"caller\": \"0x%" PRIx64 "\", ",
                      first ? "" : ",", e.thread_id, blocked_ms, static_cast<int32_t>(w.timeout_ms),
                      w.wait_all ? "true" : "false", w.count, w.caller);
        o += buf;
        o += "\"caller_fn\": " + json_string(guest_wait_symbol(w.caller)) + ", ";
        if (w.since_ms != ~uint64_t{0}) {
            o += "\"since_ms\": " + std::to_string(w.since_ms) + ", ";
        }
        o += "\"objects\": [";
        first = false;
        for (uint32_t i = 0; i < w.count && i < kCensusObjects; ++i) {
            DispatcherObject& object = *w.objects[i];
            bool signaled_for_waiter = false;
            bool queued = false;
            size_t queue = 0;
            int64_t state = 0;  // event: signaled, semaphore: count, mutex: owner, thread: exited
            {
                std::lock_guard<std::mutex> guard(object.lock);
                signaled_for_waiter = object.is_signaled_for(e.thread_id);
                queue = object.waiters.size();
                queued = std::any_of(object.waiters.begin(), object.waiters.end(),
                                     [&](const WaiterLink& link) { return link.block == w.block; });
                switch (object.type) {
                    case ObjectType::Event: state = static_cast<EventObject&>(object).signaled ? 1 : 0; break;
                    case ObjectType::Semaphore: state = static_cast<SemaphoreObject&>(object).count; break;
                    case ObjectType::Mutex: state = static_cast<MutexObject&>(object).owner; break;
                    case ObjectType::Thread: state = static_cast<ThreadObject&>(object).exited ? 1 : 0; break;
                }
            }
            const uint32_t signals = object.signal_seq.load(std::memory_order_acquire) - w.seq_at_park[i];
            const int64_t last_ns = object.last_signal_ns.load(std::memory_order_relaxed);
            const double last_ago_ms = last_ns != 0 ? static_cast<double>(now - last_ns) / 1e6 : -1.0;
            std::snprintf(buf, sizeof(buf),
                          "%s{\"handle\": \"0x%" PRIx64 "\", \"type\": \"%s\", \"state\": %" PRId64
                          ", \"signaled_for_waiter\": %s, \"queued\": %s, \"queue\": %zu, "
                          "\"signals_during_wait\": %u, \"last_signal_ms_ago\": %.1f, \"last_signal_tid\": %u, "
                          "\"last_signal_caller\": \"0x%" PRIx64 "\"}",
                          i == 0 ? "" : ", ", static_cast<uint64_t>(w.handles[i]), object_type_name(object.type),
                          state, signaled_for_waiter ? "true" : "false", queued ? "true" : "false", queue, signals,
                          last_ago_ms, object.last_signal_tid.load(std::memory_order_relaxed),
                          object.last_signal_caller.load(std::memory_order_relaxed));
            o += buf;
            if (!object.name.empty()) {
                o.pop_back();  // the closing brace
                o += ", \"name\": " + json_string(object.name) + "}";
            }
        }
        o += "]}";
    }
    o += first ? "]" : "\n  ]";
    return o;
}

bool SetEvent(Handle event_handle) {
    auto event = lookup_as<EventObject>(event_handle, ObjectType::Event);
    if (!event) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    if (event_traced(event_handle)) {
        event_trace_line("set", event_handle, "");
    }
    if (event->manual_reset &&
        event->signaled_atomic.load(std::memory_order_acquire) &&
        !event->has_waiters.load(std::memory_order_acquire)) {
        return true;
    }
    std::lock_guard<std::mutex> lock(event->lock);
    event->set_signaled_locked(true);
    event->wake_waiters_locked();
    return true;
}

bool ResetEvent(Handle event_handle) {
    auto event = lookup_as<EventObject>(event_handle, ObjectType::Event);
    if (!event) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    if (event_traced(event_handle)) {
        event_trace_line("reset", event_handle, "");
    }
    if (!event->signaled_atomic.load(std::memory_order_acquire)) {
        return true;
    }
    std::lock_guard<std::mutex> lock(event->lock);
    event->set_signaled_locked(false);
    return true;
}

// ---------------------------------------------------------------------------
// Semaphores & mutexes
// ---------------------------------------------------------------------------

Handle CreateSemaphoreA(void* security_attributes,
                        int32_t initial_count,
                        int32_t maximum_count,
                        const char* name) {
    (void)security_attributes;
    return create_semaphore(initial_count, maximum_count, narrow_name(name));
}

Handle CreateSemaphoreW(void* security_attributes,
                        int32_t initial_count,
                        int32_t maximum_count,
                        const char16_t* name) {
    (void)security_attributes;
    return create_semaphore(initial_count, maximum_count, widen_name(name));
}

bool ReleaseSemaphore(Handle semaphore, int32_t release_count, int32_t* previous_count) {
    auto sem = lookup_as<SemaphoreObject>(semaphore, ObjectType::Semaphore);
    if (!sem) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    if (release_count <= 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    std::lock_guard<std::mutex> lock(sem->lock);
    if (release_count > sem->maximum - sem->count) {
        SetLastError(ERROR_TOO_MANY_POSTS);
        return false;
    }
    if (previous_count != nullptr) {
        *previous_count = sem->count;
    }
    sem->count += release_count;
    sem->count_atomic.store(sem->count, std::memory_order_release);
    sem->wake_waiters_locked();
    if (event_traced(semaphore)) {
        char detail[48];
        std::snprintf(detail, sizeof(detail), "+%d -> %d", release_count, sem->count);
        event_trace_line("release", semaphore, detail);
    }
    return true;
}

Handle CreateMutexA(void* security_attributes, bool initial_owner, const char* name) {
    (void)security_attributes;
    return create_mutex(initial_owner, narrow_name(name));
}

Handle CreateMutexW(void* security_attributes, bool initial_owner, const char16_t* name) {
    (void)security_attributes;
    return create_mutex(initial_owner, widen_name(name));
}

bool ReleaseMutex(Handle mutex) {
    auto object = lookup_as<MutexObject>(mutex, ObjectType::Mutex);
    if (!object) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    const uint32_t thread_id = fast_current_thread_id();
    std::lock_guard<std::mutex> lock(object->lock);
    if (object->owner != thread_id) {
        SetLastError(ERROR_NOT_OWNER);
        return false;
    }
    if (--object->recursion == 0) {
        object->owner = 0;
        std::erase(t_thread.owned_mutexes, object);
        object->wake_waiters_locked();
    }
    return true;
}

// ---------------------------------------------------------------------------
// Waiting
// ---------------------------------------------------------------------------

uint32_t WaitForSingleObject(Handle handle, uint32_t timeout_ms) {
    const Clock::time_point start = wait_profile_on() ? Clock::now() : Clock::time_point{};
    const uint32_t result = wait_for_single_object(handle, timeout_ms);
    if (wait_profile_on()) {
        wait_profile_record(WaitKind::Wait, start, result, 0);
    }
    event_trace_wait(handle, timeout_ms, result);
    return result;
}

uint32_t WaitForSingleObjectEx(Handle handle, uint32_t timeout_ms, bool alertable) {
    (void)alertable;
    return WaitForSingleObject(handle, timeout_ms);
}

uint32_t WaitForMultipleObjects(uint32_t count,
                                const Handle* handles,
                                bool wait_all,
                                uint32_t timeout_ms) {
    const Clock::time_point start = wait_profile_on() ? Clock::now() : Clock::time_point{};
    const uint32_t result = wait_for_objects(count, handles, wait_all, timeout_ms);
    if (wait_profile_on()) {
        wait_profile_record(count == 1 ? WaitKind::Wait : WaitKind::WaitMultiple, start, result, 0);
    }
    return result;
}

uint32_t WaitForMultipleObjectsEx(uint32_t count,
                                  const Handle* handles,
                                  bool wait_all,
                                  uint32_t timeout_ms,
                                  bool alertable) {
    (void)alertable;
    return WaitForMultipleObjects(count, handles, wait_all, timeout_ms);
}

// ---------------------------------------------------------------------------
// Condition variables
// ---------------------------------------------------------------------------

namespace {

// guest_window::canonical_sync_key() for a CONDITION_VARIABLE, additionally disarming the writeback
// of a split-page bounce copy: Sleep/Wake never mutate the guest bytes, so copying the stale bounce
// back after the call could only race with other threads' (re)initialization.
uint64_t cv_sync_key(const ConditionVariable* condition_variable) {
    if (guest_window::enabled()) [[unlikely]] {
        bool is_bounce = false;
        if (const uint64_t va = guest_window::resolve_window_va(condition_variable, &is_bounce); va != 0) {
            if (is_bounce) [[unlikely]] {
                guest_window::disarm_bounce_writeback(condition_variable, sizeof(ConditionVariable));
            }
            return va | guest_window::kSyncKeyWindowTag;
        }
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(condition_variable));
}

}  // namespace

void InitializeConditionVariable(ConditionVariable* condition_variable) {
    if (condition_variable != nullptr) {
        condition_variable->reserved = 0;
    }
}

bool SleepConditionVariableSRW(ConditionVariable* condition_variable,
                               SrwLock* srw_lock,
                               uint32_t timeout_ms,
                               uint32_t flags) {
    if (condition_variable == nullptr || srw_lock == nullptr ||
        (flags & ~CONDITION_VARIABLE_LOCKMODE_SHARED) != 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    const uint64_t cv_key = cv_sync_key(condition_variable);
    bool srw_is_bounce = false;
    const uint64_t srw_va = guest_window::enabled()
                                ? guest_window::resolve_window_va(srw_lock, &srw_is_bounce)
                                : 0;
    // The slot may have been relocated while this thread's WritePins were suspended: re-translate
    // the lock's window VA and keep it pinned until the acquire has resolved its identity.
    auto reacquire = [&](bool shared) {
        SrwLock* target = srw_lock;
        guest_window::WritePin pin;
        if (srw_va != 0 && !srw_is_bounce) {
            pin = guest_window::WritePin(srw_va, sizeof(SrwLock));
            if (void* p = guest_window::translate(srw_va)) {
                target = static_cast<SrwLock*>(p);
            }
        }
        if (shared) {
            AcquireSRWLockShared(target);
        } else {
            AcquireSRWLockExclusive(target);
        }
    };
    if ((flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0) {
        return sleep_on_condition_variable(
            cv_key, "cv_srw", timeout_ms,
            [&]() { ReleaseSRWLockShared(srw_lock); },
            [&]() { reacquire(true); });
    }
    return sleep_on_condition_variable(
        cv_key, "cv_srw", timeout_ms,
        [&]() { ReleaseSRWLockExclusive(srw_lock); },
        [&]() { reacquire(false); });
}

bool SleepConditionVariableCS(ConditionVariable* condition_variable,
                              CriticalSection* critical_section,
                              uint32_t timeout_ms) {
    // The caller must own the section (Windows: undefined otherwise; here an error).
    const int32_t saved_recursion = critical_section_owned_recursion(critical_section);
    if (condition_variable == nullptr || critical_section == nullptr || saved_recursion <= 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    const uint64_t cv_key = cv_sync_key(condition_variable);
    bool cs_is_bounce = false;
    const uint64_t cs_va = guest_window::enabled()
                               ? guest_window::resolve_window_va(critical_section, &cs_is_bounce)
                               : 0;
    return sleep_on_condition_variable(
        cv_key, "cv_cs", timeout_ms,
        [&]() {
            for (int32_t i = 0; i < saved_recursion; ++i) {
                LeaveCriticalSection(critical_section);
            }
        },
        [&]() {
            // Re-translate after the (pin-suspended) sleep and keep the slot pinned while entering.
            CriticalSection* target = critical_section;
            guest_window::WritePin pin;
            if (cs_va != 0 && !cs_is_bounce) {
                pin = guest_window::WritePin(cs_va, sizeof(CriticalSection));
                if (void* p = guest_window::translate(cs_va)) {
                    target = static_cast<CriticalSection*>(p);
                }
            }
            for (int32_t i = 0; i < saved_recursion; ++i) {
                EnterCriticalSection(target);
            }
        });
}

void WakeConditionVariable(ConditionVariable* condition_variable) {
    if (condition_variable != nullptr) {
        wake_condition_variable(cv_sync_key(condition_variable), false);
    }
}

void WakeAllConditionVariable(ConditionVariable* condition_variable) {
    if (condition_variable != nullptr) {
        wake_condition_variable(cv_sync_key(condition_variable), true);
    }
}

// ---------------------------------------------------------------------------
// Address-based waiting (WaitOnAddress / WakeByAddressSingle / WakeByAddressAll)
// ---------------------------------------------------------------------------

bool WaitOnAddress(volatile void* address,
                   void* compare_address,
                   size_t address_size,
                   uint32_t timeout_ms) {
    if (address == nullptr || compare_address == nullptr ||
        (address_size != 1 && address_size != 2 && address_size != 4 && address_size != 8)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }

    const void* raw_addr = const_cast<const void*>(address);
    const uint64_t window_va =
        guest_window::enabled() ? guest_window::resolve_window_va(raw_addr) : 0;
    const uint64_t expected = load_compare_value(compare_address, address_size);
    // Lock-free uncontended fast path: return immediately if the value already differs.
    if (load_wait_address(address, window_va, address_size) != expected) {
        return true;
    }
    if (timeout_ms == 0) {
        SetLastError(ERROR_TIMEOUT);
        return false;
    }

    const bool infinite = timeout_ms == INFINITE_TIMEOUT;
    const Clock::time_point deadline =
        infinite ? Clock::time_point::max() : Clock::now() + std::chrono::milliseconds(timeout_ms);

    const uint64_t key = window_va != 0
                             ? (window_va | guest_window::kSyncKeyWindowTag)
                             : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(raw_addr));
    AddrWaitBucket& bucket = addr_wait_bucket(key);
    ScopedAddrWaiter scoped_waiter(key);
    AddrWaiter& waiter = scoped_waiter.get();

    bool woken = false;
    {
        // Blocking: suspend this thread's guest_window WritePins (see ScopedSuspendWritePins).
        const guest_window::ScopedSuspendWritePins suspend_pins;
        std::unique_lock<std::mutex> lock(bucket.mutex);
        if (load_wait_address(address, window_va, address_size) != expected) {
            return true;
        }
        const ScopedThreadWait thread_wait("addr");
        bucket.push_back(&waiter);
        // Re-check after seq_cst increment of waiter_count (pairs with WakeByAddress*'s seq_cst fence).
        if (load_wait_address(address, window_va, address_size) != expected) {
            bucket.unlink(&waiter);
            return true;
        }
        const ScopedParkableWait parkable(timeout_ms);
        if (infinite) {
            waiter.cv.wait(lock, [&]() { return waiter.woken; });
        } else {
            waiter.cv.wait_until(lock, deadline, [&]() { return waiter.woken; });
        }
        woken = waiter.woken;
        if (!woken) {
            bucket.unlink(&waiter);
        }
    }

    if (!woken) {
        SetLastError(ERROR_TIMEOUT);
    }
    return woken;
}

void WakeByAddressSingle(void* address) {
    wake_by_address(address, false);
}

void WakeByAddressAll(void* address) {
    wake_by_address(address, true);
}

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

// Live thread registry for OpenThread(thread_id) across threads.
struct LiveThreads {
    std::mutex mutex;
    std::unordered_map<uint32_t, std::weak_ptr<ThreadObject>> by_id;
};

LiveThreads& live_threads() {
    static auto* table = new LiveThreads();
    return *table;
}

Handle CreateThread(void* security_attributes,
                    uint64_t stack_size,
                    Pg6ThreadStartRoutine start_address,
                    void* parameter,
                    uint32_t creation_flags,
                    uint32_t* thread_id) {
    (void)security_attributes;
    (void)stack_size;
    if (start_address == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return kNullHandle;
    }

    auto info = std::make_shared<ThreadInfo>(
        allocate_thread_id(), g_process_affinity_mask.load(std::memory_order_relaxed));
    info->creator_thread_id.store(fast_current_thread_id(), std::memory_order_relaxed);
    info->creator_caller.store(current_guest_caller(), std::memory_order_relaxed);
    register_thread_info(info);
    auto thread = std::make_shared<ThreadObject>(
        info, start_address, parameter, (creation_flags & CREATE_SUSPENDED) != 0);
    {
        auto& lt = live_threads();
        std::lock_guard<std::mutex> lock(lt.mutex);
        if (lt.by_id.size() > 64) {
            for (auto it = lt.by_id.begin(); it != lt.by_id.end();) {
                if (it->second.expired()) {
                    it = lt.by_id.erase(it);
                } else {
                    ++it;
                }
            }
        }
        lt.by_id[info->id] = thread;
    }
    const Handle handle = insert_dispatcher_object(thread);

    // Published before the thread starts, so the new thread may read it immediately.
    if (thread_id != nullptr) {
        *thread_id = info->id;
    }

    // Defer spawning the host OS/pthread until ResumeThread brings suspend_count to 0 so
    // CREATE_SUSPENDED threads do not consume a Chrome Wasm64 pthread slot while suspended or if
    // closed without ever being resumed.
    if ((creation_flags & CREATE_SUSPENDED) == 0) {
        thread->host_started = true;
        g_live_guest_threads.fetch_add(1, std::memory_order_relaxed);
        try {
            std::thread(thread_trampoline, std::move(thread)).detach();
        } catch (...) {
            g_live_guest_threads.fetch_sub(1, std::memory_order_release);
            {
                auto& lt = live_threads();
                std::lock_guard<std::mutex> lock(lt.mutex);
                lt.by_id.erase(info->id);
            }
            CloseHandle(handle);
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            return kNullHandle;
        }
    }
    return handle;
}

uint32_t ResumeThread(Handle thread) {
    auto object = lookup_as<ThreadObject>(thread, ObjectType::Thread);
    if (!object) {
        SetLastError(ERROR_INVALID_HANDLE);
        return RESUME_THREAD_FAILED;
    }
    bool need_spawn = false;
    uint32_t previous = 0;
    {
        std::lock_guard<std::mutex> lock(object->lock);
        previous = object->suspend_count;
        if (previous > 0 && --object->suspend_count == 0) {
            if (!object->host_started) {
                object->host_started = true;
                need_spawn = true;
            } else {
                object->resume_cv.notify_all();
            }
        }
    }
    if (need_spawn) {
        g_live_guest_threads.fetch_add(1, std::memory_order_relaxed);
        try {
            std::thread(thread_trampoline, std::move(object)).detach();
        } catch (...) {
            g_live_guest_threads.fetch_sub(1, std::memory_order_release);
            std::lock_guard<std::mutex> lock(object->lock);
            object->host_started = false;
            object->suspend_count = 1;
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            return RESUME_THREAD_FAILED;
        }
    }
    return previous;
}

bool GetExitCodeThread(Handle thread, uint32_t* exit_code) {
    auto object = lookup_as<ThreadObject>(thread, ObjectType::Thread);
    if (!object) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    if (exit_code == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    std::lock_guard<std::mutex> lock(object->lock);
    *exit_code = object->exited ? object->exit_code : STILL_ACTIVE;
    return true;
}

Handle GetCurrentThread() {
    return kCurrentThreadPseudoHandle;
}

uint32_t GetCurrentThreadId() {
    return fast_current_thread_id();
}

Handle OpenThreadById(uint32_t thread_id) {
    if (thread_id == 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return kNullHandle;
    }
    std::shared_ptr<ThreadObject> found;
    {
        auto& lt = live_threads();
        std::lock_guard<std::mutex> lock(lt.mutex);
        auto it = lt.by_id.find(thread_id);
        if (it != lt.by_id.end()) {
            found = it->second.lock();
            if (!found) {
                lt.by_id.erase(it);
            }
        }
    }
    if (!found) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return kNullHandle;
    }
    SetLastError(ERROR_SUCCESS);
    return insert_dispatcher_object(std::move(found));
}

uint64_t SetThreadAffinityMask(Handle thread, uint64_t affinity_mask) {
    ThreadInfo* info = nullptr;
    std::shared_ptr<ThreadObject> object;
    if (thread == kCurrentThreadPseudoHandle) {
        info = &current_thread_info();
    } else {
        object = lookup_as<ThreadObject>(thread, ObjectType::Thread);
        if (!object) {
            SetLastError(ERROR_INVALID_HANDLE);
            return 0;
        }
        info = object->info.get();
    }
    if (affinity_mask == 0 || (affinity_mask & ~get_process_affinity_mask()) != 0) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    }
    return info->affinity_mask.exchange(affinity_mask, std::memory_order_relaxed);
}

bool GetThreadAffinityMask(Handle thread, uint64_t* out_mask) {
    if (out_mask == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    uint64_t mask = 0;
    if (thread == kCurrentThreadPseudoHandle) {
        mask = current_thread_info().affinity_mask.load(std::memory_order_relaxed);
    } else {
        auto object = lookup_as<ThreadObject>(thread, ObjectType::Thread);
        if (!object) {
            SetLastError(ERROR_INVALID_HANDLE);
            return false;
        }
        mask = object->info->affinity_mask.load(std::memory_order_relaxed);
    }
    const uint64_t proc = get_process_affinity_mask();
    *out_mask = (mask & proc) != 0 ? (mask & proc) : proc;
    return true;
}

uint32_t live_guest_thread_count() {
    return g_live_guest_threads.load(std::memory_order_acquire);
}

void set_park_probe_min_timeout_ms(uint32_t min_timeout_ms) {
    g_park_probe_min_timeout_ms.store(min_timeout_ms, std::memory_order_relaxed);
}

uint32_t park_probe_min_timeout_ms() {
    return g_park_probe_min_timeout_ms.load(std::memory_order_relaxed);
}

uint32_t parkable_guest_thread_count() {
    return g_parkable_guest_threads.load(std::memory_order_acquire);
}

uint32_t long_blocked_guest_thread_count(uint32_t min_blocked_ms) {
    std::vector<std::shared_ptr<BlockedWaitRecord>> live_records;
    {
        BlockedWaits& census = blocked_waits();
        std::lock_guard<std::mutex> guard(census.mutex);
        for (const auto& wp : census.records) {
            if (auto sp = wp.lock(); sp && sp->created_thread) {
                live_records.push_back(std::move(sp));
            }
        }
    }
    const int64_t min_since_ns = steady_ns() - int64_t{min_blocked_ms} * 1'000'000;
    uint32_t count = 0;
    for (const auto& rec : live_records) {
        std::lock_guard<std::mutex> guard(rec->mutex);
        if (rec->active.load(std::memory_order_relaxed) && rec->wait.since_ns <= min_since_ns) {
            ++count;
        }
    }
    return count;
}

ScopedParkableWait::ScopedParkableWait(uint32_t timeout_ms) noexcept {
    const uint32_t min_timeout_ms = g_park_probe_min_timeout_ms.load(std::memory_order_relaxed);
    counted_ = t_created_thread && min_timeout_ms != 0 && timeout_ms >= min_timeout_ms;
    if (counted_) {
        g_parkable_guest_threads.fetch_add(1, std::memory_order_relaxed);
    }
}

ScopedParkableWait::~ScopedParkableWait() {
    if (counted_) {
        g_parkable_guest_threads.fetch_sub(1, std::memory_order_release);
    }
}

// ---------------------------------------------------------------------------
// Thread inventory (boot report `threads[]`)
// ---------------------------------------------------------------------------

namespace {

std::shared_ptr<ThreadInfo> find_thread_info(uint32_t thread_id) {
    ThreadRegistry& registry = thread_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (const auto& info : registry.all) {
        if (info->id == thread_id) {
            return info;
        }
    }
    return nullptr;
}

ThreadInfo* thread_info_for_handle(Handle thread, std::shared_ptr<ThreadObject>& keep_alive) {
    if (thread == kCurrentThreadPseudoHandle) {
        return &current_thread_info();
    }
    keep_alive = lookup_as<ThreadObject>(thread, ObjectType::Thread);
    return keep_alive ? keep_alive->info.get() : nullptr;
}

}  // namespace

void set_thread_entry(uint32_t thread_id, uint64_t entry) {
    if (const auto info = find_thread_info(thread_id)) {
        info->entry.store(entry, std::memory_order_relaxed);
    }
}

void note_thread_priority(Handle thread, int32_t priority) {
    std::shared_ptr<ThreadObject> keep_alive;
    if (ThreadInfo* info = thread_info_for_handle(thread, keep_alive)) {
        info->priority.store(priority, std::memory_order_relaxed);
    }
}

void note_thread_ideal_processor(Handle thread, uint32_t processor) {
    std::shared_ptr<ThreadObject> keep_alive;
    if (ThreadInfo* info = thread_info_for_handle(thread, keep_alive)) {
        info->ideal_processor.store(static_cast<int32_t>(processor), std::memory_order_relaxed);
    }
}

std::vector<ThreadInventoryEntry> thread_inventory() {
    std::vector<std::shared_ptr<ThreadInfo>> infos;
    {
        ThreadRegistry& registry = thread_registry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        infos = registry.all;
    }
    const int64_t now = steady_ns();
    std::vector<ThreadInventoryEntry> out;
    out.reserve(infos.size());
    for (const auto& info : infos) {
        ThreadInventoryEntry e;
        e.thread_id = info->id;
        e.created_ns = info->created_ns;
        e.now_ns = now;
        e.creator_thread_id = info->creator_thread_id.load(std::memory_order_relaxed);
        e.creator_caller = info->creator_caller.load(std::memory_order_relaxed);
        e.entry = info->entry.load(std::memory_order_relaxed);
        e.affinity_mask = info->affinity_mask.load(std::memory_order_relaxed);
        e.priority = info->priority.load(std::memory_order_relaxed);
        e.ideal_processor = info->ideal_processor.load(std::memory_order_relaxed);
        e.exited = info->exited.load(std::memory_order_acquire);
        e.cpu_ns = e.exited ? info->cpu_final_ns.load(std::memory_order_relaxed)
                            : thread_cpu_ns_from_probe(info->cpu_probe.load(std::memory_order_relaxed));
        e.longest_wait_ns = info->wait.longest_ns.load(std::memory_order_relaxed);
        e.longest_wait_kind = info->wait.longest_kind.load(std::memory_order_relaxed);
        if (!e.exited) {
            e.wait_kind = info->wait.kind.load(std::memory_order_acquire);
            if (e.wait_kind != nullptr) {
                const int64_t since = info->wait.since_ns.load(std::memory_order_relaxed);
                e.wait_ns = now > since ? static_cast<uint64_t>(now - since) : 0;
                if (e.wait_ns > e.longest_wait_ns || e.longest_wait_kind == nullptr) {  // a park still in progress counts
                    e.longest_wait_ns = e.wait_ns;
                    e.longest_wait_kind = e.wait_kind;
                }
            }
        }
        out.push_back(e);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Thread pool
// ---------------------------------------------------------------------------

Pg6TpWork* CreateThreadpoolWork(Pg6TpWorkCallback callback, void* context, void* callback_environ) {
    (void)callback_environ;
    if (callback == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    auto work = std::make_shared<Pg6TpWork>();
    work->callback = callback;
    work->context = context;
    work->self = work;
    return work.get();
}

bool SubmitThreadpoolWork(Pg6TpWork* work) {
    if (work == nullptr) {
        return false;
    }
    std::shared_ptr<Pg6TpWork> keep;
    uint64_t epoch = 0;
    {
        std::lock_guard<std::mutex> lock(work->mutex);
        keep = work->self;
        if (!keep) {
            return false;  // already closed
        }
        ++work->queued;
        epoch = work->epoch;
    }

    if (!submit_to_pool([keep, epoch]() { run_work_callback(keep, epoch); })) {
        {
            std::lock_guard<std::mutex> lock(work->mutex);
            if (epoch == work->epoch) {
                --work->queued;
            }
        }
        work->idle_cv.notify_all();
        return false;
    }
    return true;
}

void fail_next_thread_pool_submissions_for_testing(uint32_t count) {
    g_forced_submit_failures.store(count, std::memory_order_relaxed);
}

void WaitForThreadpoolWorkCallbacks(Pg6TpWork* work, bool cancel_pending_callbacks) {
    if (work == nullptr) {
        return;
    }
    const guest_window::ScopedSuspendWritePins suspend_pins;
    std::unique_lock<std::mutex> lock(work->mutex);
    const ScopedThreadWait thread_wait("pool_work");
    if (cancel_pending_callbacks) {
        ++work->epoch;  // queued callbacks from older epochs become no-ops
        work->queued = 0;
    }
    work->idle_cv.wait(lock, [&]() { return work->queued == 0 && work->running == 0; });
}

void CloseThreadpoolWork(Pg6TpWork* work) {
    if (work == nullptr) {
        return;
    }
    std::shared_ptr<Pg6TpWork> released;
    {
        std::lock_guard<std::mutex> lock(work->mutex);
        released = std::move(work->self);
    }
    // `released` may be the last reference; it is dropped here, outside the work mutex.
}

bool TrySubmitThreadpoolCallback(Pg6TpSimpleCallback callback,
                                 void* context,
                                 void* callback_environ) {
    (void)callback_environ;
    if (callback == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    const bool submitted = submit_to_pool([callback, context]() {
        Pg6TpCallbackInstance instance;
        callback(&instance, context);
    });
    if (!submitted) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    }
    return submitted;
}

}  // namespace playgta6::os::win32

// ---------------------------------------------------------------------------
// Prefixed C-ABI entrypoints
// ---------------------------------------------------------------------------

extern "C" {

Pg6Handle pg6_win32_create_semaphore_a(void* security_attributes,
                                       int32_t initial_count,
                                       int32_t maximum_count,
                                       const char* name) {
    return playgta6::os::win32::CreateSemaphoreA(
        security_attributes, initial_count, maximum_count, name);
}

Pg6Handle pg6_win32_create_semaphore_w(void* security_attributes,
                                       int32_t initial_count,
                                       int32_t maximum_count,
                                       const char16_t* name) {
    return playgta6::os::win32::CreateSemaphoreW(
        security_attributes, initial_count, maximum_count, name);
}

int32_t pg6_win32_release_semaphore(Pg6Handle semaphore,
                                    int32_t release_count,
                                    int32_t* previous_count) {
    return playgta6::os::win32::ReleaseSemaphore(semaphore, release_count, previous_count) ? 1
                                                                                         : 0;
}

Pg6Handle pg6_win32_create_mutex_a(void* security_attributes,
                                   int32_t initial_owner,
                                   const char* name) {
    return playgta6::os::win32::CreateMutexA(security_attributes, initial_owner != 0, name);
}

Pg6Handle pg6_win32_create_mutex_w(void* security_attributes,
                                   int32_t initial_owner,
                                   const char16_t* name) {
    return playgta6::os::win32::CreateMutexW(security_attributes, initial_owner != 0, name);
}

int32_t pg6_win32_release_mutex(Pg6Handle mutex) {
    return playgta6::os::win32::ReleaseMutex(mutex) ? 1 : 0;
}

uint32_t pg6_win32_wait_for_single_object_ex(Pg6Handle handle,
                                             uint32_t timeout_ms,
                                             int32_t alertable) {
    const playgta6::os::ThreadSpan frame_span(timeout_ms != 0 ? playgta6::os::SpanKind::Wait : playgta6::os::SpanKind::Count);
    const playgta6::os::host_sleep::GuestTimedWait tw(timeout_ms);
    const uint32_t r = playgta6::os::win32::WaitForSingleObjectEx(handle, timeout_ms, alertable != 0);
    tw.done(r == playgta6::os::win32::WAIT_TIMEOUT);
    return r;
}

uint32_t pg6_win32_wait_for_multiple_objects(uint32_t count,
                                             const Pg6Handle* handles,
                                             int32_t wait_all,
                                             uint32_t timeout_ms) {
    const playgta6::os::ThreadSpan frame_span(timeout_ms != 0 ? playgta6::os::SpanKind::Wait : playgta6::os::SpanKind::Count);
    const playgta6::os::host_sleep::GuestTimedWait tw(timeout_ms);
    const uint32_t r = playgta6::os::win32::WaitForMultipleObjects(count, handles, wait_all != 0, timeout_ms);
    tw.done(r == playgta6::os::win32::WAIT_TIMEOUT);
    return r;
}

uint32_t pg6_win32_wait_for_multiple_objects_ex(uint32_t count,
                                                const Pg6Handle* handles,
                                                int32_t wait_all,
                                                uint32_t timeout_ms,
                                                int32_t alertable) {
    const playgta6::os::ThreadSpan frame_span(timeout_ms != 0 ? playgta6::os::SpanKind::Wait : playgta6::os::SpanKind::Count);
    const playgta6::os::host_sleep::GuestTimedWait tw(timeout_ms);
    const uint32_t r = playgta6::os::win32::WaitForMultipleObjectsEx(
        count, handles, wait_all != 0, timeout_ms, alertable != 0);
    tw.done(r == playgta6::os::win32::WAIT_TIMEOUT);
    return r;
}

void pg6_win32_initialize_condition_variable(Pg6ConditionVariable* condition_variable) {
    playgta6::os::win32::InitializeConditionVariable(condition_variable);
}

int32_t pg6_win32_sleep_condition_variable_srw(Pg6ConditionVariable* condition_variable,
                                               Pg6SrwLock* srw_lock,
                                               uint32_t timeout_ms,
                                               uint32_t flags) {
    const playgta6::os::ThreadSpan frame_span(playgta6::os::SpanKind::CondVar);
    const playgta6::os::host_sleep::GuestTimedWait tw(timeout_ms);
    const auto start = playgta6::os::win32::wait_profile_enabled() ? std::chrono::steady_clock::now()
                                                                    : std::chrono::steady_clock::time_point{};
    const bool ok = playgta6::os::win32::SleepConditionVariableSRW(
        condition_variable, srw_lock, timeout_ms, flags);
    tw.done(!ok);  // a failed timed condvar wait is the timeout
    playgta6::os::win32::wait_profile_condvar(!ok, start);
    return ok ? 1 : 0;
}

int32_t pg6_win32_sleep_condition_variable_cs(Pg6ConditionVariable* condition_variable,
                                              Pg6CriticalSection* critical_section,
                                              uint32_t timeout_ms) {
    const playgta6::os::ThreadSpan frame_span(playgta6::os::SpanKind::CondVar);
    const playgta6::os::host_sleep::GuestTimedWait tw(timeout_ms);
    const auto start = playgta6::os::win32::wait_profile_enabled() ? std::chrono::steady_clock::now()
                                                                    : std::chrono::steady_clock::time_point{};
    const bool ok = playgta6::os::win32::SleepConditionVariableCS(
        condition_variable, critical_section, timeout_ms);
    tw.done(!ok);  // a failed timed condvar wait is the timeout
    playgta6::os::win32::wait_profile_condvar(!ok, start);
    return ok ? 1 : 0;
}

void pg6_win32_wake_condition_variable(Pg6ConditionVariable* condition_variable) {
    playgta6::os::win32::WakeConditionVariable(condition_variable);
}

void pg6_win32_wake_all_condition_variable(Pg6ConditionVariable* condition_variable) {
    playgta6::os::win32::WakeAllConditionVariable(condition_variable);
}

Pg6Handle pg6_win32_create_thread(void* security_attributes,
                                  uint64_t stack_size,
                                  Pg6ThreadStartRoutine start_address,
                                  void* parameter,
                                  uint32_t creation_flags,
                                  uint32_t* thread_id) {
    return playgta6::os::win32::CreateThread(
        security_attributes, stack_size, start_address, parameter, creation_flags, thread_id);
}

uint32_t pg6_win32_resume_thread(Pg6Handle thread) {
    return playgta6::os::win32::ResumeThread(thread);
}

int32_t pg6_win32_get_exit_code_thread(Pg6Handle thread, uint32_t* exit_code) {
    return playgta6::os::win32::GetExitCodeThread(thread, exit_code) ? 1 : 0;
}

Pg6Handle pg6_win32_get_current_thread(void) {
    return playgta6::os::win32::GetCurrentThread();
}

uint32_t pg6_win32_get_current_thread_id(void) {
    return playgta6::os::win32::GetCurrentThreadId();
}

uint64_t pg6_win32_set_thread_affinity_mask(Pg6Handle thread, uint64_t affinity_mask) {
    return playgta6::os::win32::SetThreadAffinityMask(thread, affinity_mask);
}

Pg6TpWork* pg6_win32_create_threadpool_work(Pg6TpWorkCallback callback,
                                            void* context,
                                            void* callback_environ) {
    return playgta6::os::win32::CreateThreadpoolWork(callback, context, callback_environ);
}

void pg6_win32_submit_threadpool_work(Pg6TpWork* work) {
    playgta6::os::win32::SubmitThreadpoolWork(work);
}

void pg6_win32_wait_for_threadpool_work_callbacks(Pg6TpWork* work,
                                                  int32_t cancel_pending_callbacks) {
    playgta6::os::win32::WaitForThreadpoolWorkCallbacks(work, cancel_pending_callbacks != 0);
}

void pg6_win32_close_threadpool_work(Pg6TpWork* work) {
    playgta6::os::win32::CloseThreadpoolWork(work);
}

int32_t pg6_win32_try_submit_threadpool_callback(Pg6TpSimpleCallback callback,
                                                 void* context,
                                                 void* callback_environ) {
    return playgta6::os::win32::TrySubmitThreadpoolCallback(callback, context, callback_environ)
               ? 1
               : 0;
}

}  // extern "C"

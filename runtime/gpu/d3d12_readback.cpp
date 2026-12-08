#include "gpu/d3d12_readback.h"
#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"
#include "os/thread_state_table.h"

#include <climits>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__EMSCRIPTEN_PTHREADS__)
#include <cerrno>
#include <emscripten/threading.h>
#endif

#include "gpu/d3d12_guest_objects.h"
#include "os/guest_window.h"
#include "os/os_shim.h"

namespace playgta6::gpu::d3d12_guest {

namespace {

size_t clamp_ring_capacity(size_t requested) {
    if (requested == 0) {
        return ReadbackGate::kDefaultRingCapacity;
    }
    return std::clamp(requested, ReadbackGate::kMinRingCapacity, ReadbackGate::kMaxRingCapacity);
}

size_t kind_index(ReadbackKind kind) {
    const size_t idx = static_cast<size_t>(kind);
    return idx < ReadbackGate::kKindCount ? idx : 0u;
}

bool timeout_elapsed(std::chrono::steady_clock::time_point now,
                     std::chrono::steady_clock::time_point at,
                     std::chrono::milliseconds timeout) {
    if (now < at) {
        return timeout.count() <= 0;
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - at);
    return elapsed_ms >= timeout;
}

uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return b > kMax - a ? kMax : (a + b);
}

size_t safe_mark_written_span(uint64_t va, uint64_t bytes, bool* clamped_out) noexcept {
    const uint64_t max_va_span = std::numeric_limits<uint64_t>::max() - va;
    const uint64_t max_size_t = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    const uint64_t limit = std::min(max_va_span, max_size_t);
    if (bytes > limit) {
        if (clamped_out != nullptr) {
            *clamped_out = true;
        }
        return static_cast<size_t>(limit);
    }
    if (clamped_out != nullptr) {
        *clamped_out = false;
    }
    return static_cast<size_t>(bytes);
}

}  // namespace

static_assert(sizeof(ReadbackGate::DoneBlock) == 16 + 4 * ReadbackGate::kDoneSeqSlots,
              "ReadbackGate::DoneBlock is shared with the consumer: count, magic, slot_count, flag, slots");
static_assert((ReadbackGate::kDoneSeqSlots & (ReadbackGate::kDoneSeqSlots - 1)) == 0,
              "kDoneSeqSlots must be a power of two (u32 seq wrap)");
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t),
              "DoneBlock::count must be a plain 32-bit futex word");

void ReadbackGate::wake_poller(State& st) noexcept {
    st.cv_.notify_all();
#if defined(__EMSCRIPTEN_PTHREADS__)
    emscripten_futex_wake(reinterpret_cast<volatile void*>(&st.done_.count), INT_MAX);
#endif
}

ReadbackGate::ReadbackGate(bool hold, std::chrono::milliseconds timeout, size_t ring_capacity)
    : hold_(hold),
      state_(std::make_shared<State>(
          hold,
          timeout.count() < 0 ? std::chrono::milliseconds(0) : timeout,
          clamp_ring_capacity(ring_capacity))) {}

ReadbackGate::~ReadbackGate() {
    // Move parked callbacks and pending ranges out before unlocking so any destructor invoked by
    // dropping a closure cannot deadlock if it re-enters stats() / poll() / issue(). If destruction
    // occurs on the poller thread itself (e.g. a parked callback dropped the last reference to the
    // gate's owner), detach rather than self-joining (which would call std::terminate); the poller
    // holds a shared_ptr<State> so it safely observes stop_ and exits without UAF.
    std::deque<Parked> dropped;
    std::deque<PendingRange> dropped_ranges;
    std::deque<PendingRange> dropped_evicted;
    std::deque<PendingRange> dropped_nb_ranges;
    std::deque<PendingRange> dropped_nb_evicted;
    std::thread poller_to_finish;
    {
        std::lock_guard<std::mutex> lock(state_->mutex_);
        state_->stop_ = true;
        dropped.swap(state_->parked_);
        dropped_ranges.swap(state_->ranges_);
        dropped_evicted.swap(state_->evicted_live_);
        dropped_nb_ranges.swap(state_->nb_ranges_);
        dropped_nb_evicted.swap(state_->nb_evicted_live_);
        state_->pending_bytes_ = 0;
        state_->nb_pending_bytes_ = 0;
        state_->fast_nb_in_flight_.store(0u, std::memory_order_release);
        sync_parked_atomic_locked(*state_);
        if (poller_.joinable()) {
            poller_to_finish = std::move(poller_);
        }
    }
    wake_poller(*state_);
    if (poller_to_finish.joinable()) {
        if (poller_to_finish.get_id() == std::this_thread::get_id()) {
            poller_to_finish.detach();
        } else {
            poller_to_finish.join();
        }
    }
    dropped.clear();
    dropped_ranges.clear();
    dropped_evicted.clear();
    dropped_nb_ranges.clear();
    dropped_nb_evicted.clear();
}

ReadbackSlot ReadbackGate::issue_slot_impl(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                           std::function<void()> on_complete) {
    State& st = *state_;
    std::vector<PendingRange> evicted_ranges;
    ReadbackSlot out_slot{};
    {
        std::lock_guard<std::mutex> lock(st.mutex_);
        // Advance completion tracking first so already-completed ring slots are not miscounted as
        // overflows when reusing the ring.
        const uint64_t done = completed_locked(st);
        const uint64_t seq = ++st.issued_;
        st.fast_issued_.store(seq, std::memory_order_release);
        playgta6::os::thread_state::note_readback_issued(seq, &st.done_.count);
        st.bytes_ = saturating_add_u64(st.bytes_, bytes);
        const size_t kidx = kind_index(kind);
        ++st.issued_by_kind_[kidx];
        st.bytes_by_kind_[kidx] = saturating_add_u64(st.bytes_by_kind_[kidx], bytes);

        const uint64_t in_flight = seq > done ? (seq - done) : 0u;
        if (in_flight > st.pending_high_water_) {
            st.pending_high_water_ = in_flight;
        }

        const uint32_t ridx = static_cast<uint32_t>(seq % st.ring_capacity_);
        ReadbackSlot& slot = st.ring_[ridx];
        if (slot.seq != 0 && !slot.completed && slot.seq > done) {
            ++st.ring_overflows_;
        }
        slot.seq = seq;
        slot.guest_va = guest_va;
        slot.bytes = bytes;
        slot.kind = kind;
        slot.tag = tag;
        slot.ring_index = ridx;
        slot.completed = (done >= seq);

        // Enforce bounded pending range count and byte memory cap in both hold=false and hold=true
        // modes so a stalled/lost consumer can never leak unbounded PendingRange closures or
        // scratch buffers. Evicted entries are destroyed after releasing st.mutex_.
        const size_t range_cap = st.hold_ ? st.max_pending_ranges_
                                          : std::min(st.max_pending_ranges_, st.ring_capacity_ * 2u);
        while (!st.ranges_.empty() &&
               (st.ranges_.size() >= range_cap ||
                (st.max_pending_bytes_ > 0 &&
                 saturating_add_u64(st.pending_bytes_, bytes) > st.max_pending_bytes_))) {
            PendingRange old = std::move(st.ranges_.front());
            st.ranges_.pop_front();
            st.pending_bytes_ = old.bytes >= st.pending_bytes_ ? 0u : (st.pending_bytes_ - old.bytes);
            ++st.ranges_evicted_;
            if (st.per_seq_ && old.on_complete && old.seq > done) {
                // #2419: the consumer may still write this read-back's scratch (owned by the
                // completion): keep it alive, never run, until its seq is reported done.
                ++st.evicted_held_;
                st.evicted_live_.push_back(std::move(old));
                continue;
            }
            evicted_ranges.push_back(std::move(old));
        }

        st.ranges_.push_back(PendingRange{seq, guest_va, bytes, kind, tag, std::move(on_complete)});
        st.pending_bytes_ = saturating_add_u64(st.pending_bytes_, bytes);
        if (st.pending_bytes_ > st.pending_bytes_high_water_) {
            st.pending_bytes_high_water_ = st.pending_bytes_;
        }
        count_work(Work::ReadbacksIssued);
        if (bytes != 0) {
            count_work(Work::ReadbackBytes, bytes);
        }
        // If consumer already ran ahead of seq (rare synthetic case), reconcile immediately.
        if (done >= seq) {
            completed_locked(st);
        }
        out_slot = slot;
    }
    // Destroy evicted PendingRange closures outside st.mutex_.
    evicted_ranges.clear();
    return out_slot;
}

uint32_t ReadbackGate::issue(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag) {
    return static_cast<uint32_t>(issue_slot_impl(guest_va, bytes, kind, tag).seq);
}

uint32_t ReadbackGate::issue_with_completion(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                             std::function<void()> on_complete, bool fence_blocking) {
    if (!fence_blocking) {
        return static_cast<uint32_t>(issue_nonblocking_impl(guest_va, bytes, kind, tag, std::move(on_complete)));
    }
    return static_cast<uint32_t>(issue_slot_impl(guest_va, bytes, kind, tag, std::move(on_complete)).seq);
}

uint32_t ReadbackGate::issue_nonblocking_with_completion(uint64_t guest_va, uint64_t bytes, ReadbackKind kind,
                                                         uint32_t tag, std::function<void()> on_complete) {
    return static_cast<uint32_t>(issue_nonblocking_impl(guest_va, bytes, kind, tag, std::move(on_complete)));
}

uint32_t ReadbackGate::issue_nonblocking_with_completion(std::function<void()> on_complete, ReadbackKind kind,
                                                         uint32_t tag) {
    return static_cast<uint32_t>(issue_nonblocking_impl(0, 0, kind, tag, std::move(on_complete)));
}

uint64_t ReadbackGate::issue_nonblocking64_with_completion(uint64_t guest_va, uint64_t bytes, ReadbackKind kind,
                                                           uint32_t tag, std::function<void()> on_complete) {
    return issue_nonblocking_impl(guest_va, bytes, kind, tag, std::move(on_complete));
}

uint64_t ReadbackGate::issue_nonblocking_impl(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag,
                                              std::function<void()> on_complete) {
    State& st = *state_;
    std::vector<ReadyNonBlocking> ready;
    std::vector<PendingRange> evicted_ranges;
    std::vector<PendingRange> expired_evicted;
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lock(st.mutex_);
        collect_completed_nonblocking_locked(st, ready, expired_evicted);
        seq = ++st.nb_issued_;
        const size_t kidx = kind_index(kind);
        ++st.issued_by_kind_[kidx];
        st.bytes_by_kind_[kidx] = saturating_add_u64(st.bytes_by_kind_[kidx], bytes);

        // Enforce bounded pending count and byte cap so a stalled consumer never leaks scratch
        // buffers. Also stay strictly below kDoneSeqSlots so no two live entries collide on slot.
        const size_t base_cap =
            st.hold_ ? st.max_pending_ranges_ : std::min(st.max_pending_ranges_, st.ring_capacity_ * 2u);
        const size_t range_cap = std::max<size_t>(1u, std::min<size_t>(base_cap, kDoneSeqSlots - 1u));
        while (!st.nb_ranges_.empty() &&
               (st.nb_ranges_.size() >= range_cap ||
                (st.max_pending_bytes_ > 0 &&
                 saturating_add_u64(st.nb_pending_bytes_, bytes) > st.max_pending_bytes_))) {
            PendingRange old = std::move(st.nb_ranges_.front());
            st.nb_ranges_.pop_front();
            st.nb_pending_bytes_ = old.bytes >= st.nb_pending_bytes_ ? 0u : (st.nb_pending_bytes_ - old.bytes);
            ++st.nb_evicted_;
            if (st.nb_per_seq_ && old.on_complete) {
                // Keep evicted scratch alive until its seq is reported so a late copy never hits freed memory.
                if (st.nb_evicted_live_.size() >= static_cast<size_t>(kDoneSeqSlots - 1u)) {
                    evicted_ranges.push_back(std::move(st.nb_evicted_live_.front()));
                    st.nb_evicted_live_.pop_front();
                }
                st.nb_evicted_live_.push_back(std::move(old));
                continue;
            }
            evicted_ranges.push_back(std::move(old));
        }

        st.nb_ranges_.push_back(PendingRange{seq, guest_va, bytes, kind, tag, std::move(on_complete)});
        st.nb_pending_bytes_ = saturating_add_u64(st.nb_pending_bytes_, bytes);
        const uint64_t in_flight = static_cast<uint64_t>(st.nb_ranges_.size() + st.nb_evicted_live_.size());
        if (in_flight > st.nb_in_flight_high_water_) {
            st.nb_in_flight_high_water_ = in_flight;
        }
        st.fast_nb_in_flight_.store(in_flight, std::memory_order_release);

        // If consumer already ran ahead of seq (rare synthetic case), reconcile immediately.
        const bool already_done =
            st.nb_per_seq_
                ? (st.nb_done_.slots[seq & (kDoneSeqSlots - 1)].load(std::memory_order_acquire) ==
                   static_cast<uint32_t>(seq))
                : (st.nb_reported_seen_ >= seq);
        if (already_done) {
            collect_completed_nonblocking_locked(st, ready, expired_evicted);
        }
    }
    evicted_ranges.clear();
    expired_evicted.clear();
    run_nonblocking_completions(ready);
    return seq;
}

uint64_t ReadbackGate::issue64(uint64_t guest_va, uint64_t bytes, ReadbackKind kind, uint32_t tag) {
    return issue_slot_impl(guest_va, bytes, kind, tag).seq;
}

ReadbackSlot ReadbackGate::issue_occlusion_query(uint64_t guest_va, uint64_t bytes, uint32_t query_index) {
    return issue_slot_impl(guest_va, bytes, ReadbackKind::OcclusionQuery, query_index);
}

ReadbackSlot ReadbackGate::issue_timestamp_query(uint64_t guest_va, uint64_t bytes, uint32_t pass_id) {
    return issue_slot_impl(guest_va, bytes, ReadbackKind::TimestampQuery, pass_id);
}

ReadbackSlot ReadbackGate::issue_compute_readback(uint64_t guest_va, uint64_t bytes, uint32_t tag) {
    return issue_slot_impl(guest_va, bytes, ReadbackKind::ComputeReadback, tag);
}

bool ReadbackGate::is_seq_reported_locked(const State& st, uint64_t seq) {
    if (seq == 0) {
        return true;
    }
    if (seq > st.issued_) {
        return false;
    }
    if (seq <= st.reported_seen_) {
        return true;
    }
    const uint32_t v = st.done_.count.load(std::memory_order_acquire);
    if (st.per_seq_ || st.done_.consumer_reports_seq.load(std::memory_order_acquire) != 0) {
        return st.done_.slots[seq & (kDoneSeqSlots - 1)].load(std::memory_order_acquire) ==
               static_cast<uint32_t>(seq);
    }
    const uint64_t wraps = st.done_wraps_ + (v < st.done_last_ ? 1ull : 0ull);
    const uint64_t raw = std::max((wraps << 32) | static_cast<uint64_t>(v), st.reported_seen_);
    return raw >= seq;
}

uint64_t ReadbackGate::seq_prefix_locked(const State& st, uint64_t from) {
    uint64_t p = from;
    while (p < st.issued_) {
        const uint64_t next = p + 1;
        if (st.done_.slots[next & (kDoneSeqSlots - 1)].load(std::memory_order_acquire) != static_cast<uint32_t>(next)) {
            break;
        }
        p = next;
    }
    return p;
}

void ReadbackGate::reset_seq_slots_locked(DoneBlock& block, uint64_t base_seq) {
    // A slot never holds a seq it waits for next: base_seq differs from base_seq + 1 .. + kDoneSeqSlots.
    for (auto& slot : block.slots) {
        slot.store(static_cast<uint32_t>(base_seq), std::memory_order_relaxed);
    }
}

uint64_t ReadbackGate::peek_completed_locked(const State& st) {
    const uint32_t v = st.done_.count.load(std::memory_order_acquire);
    // The flag is stored before the count it precedes, so it is read after the count.
    if (st.per_seq_ || st.done_.consumer_reports_seq.load(std::memory_order_acquire) != 0) {
        return seq_prefix_locked(st, st.reported_seen_);
    }
    const uint64_t wraps = st.done_wraps_ + (v < st.done_last_ ? 1ull : 0ull);
    const uint64_t raw = (wraps << 32) | static_cast<uint64_t>(v);
    return std::max(raw, st.reported_seen_);
}

uint64_t ReadbackGate::completed_locked(State& st) {
    const uint32_t v = st.done_.count.load(std::memory_order_acquire);
    if (v < st.done_last_) {
        ++st.done_wraps_;
    }
    st.done_last_ = v;
    st.fast_done_last_.store(v, std::memory_order_release);
    if (!st.per_seq_ && st.done_.consumer_reports_seq.load(std::memory_order_acquire) != 0) {
        st.per_seq_ = true;
    }
    // Per-seq: done up to the first read-back not reported yet, however many later ones were counted.
    const uint64_t reported = st.per_seq_ ? seq_prefix_locked(st, st.reported_seen_)
                                          : std::max((st.done_wraps_ << 32) | static_cast<uint64_t>(v), st.reported_seen_);
    if (reported > st.reported_seen_) {
        count_work(Work::ReadbacksCompleted, reported - st.reported_seen_);
        st.reported_seen_ = reported;
    }
    const uint64_t done = reported;
    // The consumer wrote these ranges: lifted code tracking window writes must see them (O37).
    while (!st.ranges_.empty() && st.ranges_.front().seq <= done) {
        PendingRange r = std::move(st.ranges_.front());
        st.ranges_.pop_front();
        st.pending_bytes_ = r.bytes >= st.pending_bytes_ ? 0u : (st.pending_bytes_ - r.bytes);
        if (r.on_complete) {
            r.on_complete();
        }
        if (r.va != 0 && r.bytes != 0) {
            bool clamped_va = false;
            const size_t clamped = safe_mark_written_span(r.va, r.bytes, &clamped_va);
            if (clamped_va) {
                ++st.clamped_ranges_;
            }
            if (clamped != 0) {
                os::guest_window::mark_written(r.va, clamped);
            }
        }
        ++st.completed_by_kind_[kind_index(r.kind)];
        const uint32_t ridx = static_cast<uint32_t>(r.seq % st.ring_capacity_);
        ReadbackSlot& slot = st.ring_[ridx];
        if (slot.seq == r.seq) {
            slot.completed = true;
        }
        ReadbackSlot finished{};
        finished.seq = r.seq;
        finished.guest_va = r.va;
        finished.bytes = r.bytes;
        finished.kind = r.kind;
        finished.tag = r.tag;
        finished.ring_index = ridx;
        finished.completed = true;
        if (st.completed_count_ >= st.ring_capacity_) {
            st.completed_head_ = (st.completed_head_ + 1) % st.ring_capacity_;
            --st.completed_count_;
        }
        const size_t tail = (st.completed_head_ + st.completed_count_) % st.ring_capacity_;
        st.completed_ring_[tail] = finished;
        ++st.completed_count_;
        st.seen_ = std::max(st.seen_, r.seq);
    }
    while (!st.evicted_live_.empty() && st.evicted_live_.front().seq <= done) {
        st.evicted_live_.pop_front();  // its copy can no longer write: release the scratch (not run)
    }
    st.seen_ = std::max(st.seen_, done);
    const uint64_t reconciled =
        st.ranges_.empty() ? st.seen_ : (st.ranges_.front().seq > 0 ? st.ranges_.front().seq - 1 : 0);
    st.fast_reconciled_.store(reconciled, std::memory_order_release);
    return done;
}

void ReadbackGate::collect_completed_nonblocking_locked(State& st,
                                                        std::vector<ReadyNonBlocking>& ready,
                                                        std::vector<PendingRange>& expired_evicted) {
    const uint32_t v = st.nb_done_.count.load(std::memory_order_acquire);
    if (v < st.nb_done_last_) {
        ++st.nb_done_wraps_;
    }
    st.nb_done_last_ = v;
    st.fast_nb_done_last_.store(v, std::memory_order_release);
    if (!st.nb_per_seq_ && st.nb_done_.consumer_reports_seq.load(std::memory_order_acquire) != 0) {
        st.nb_per_seq_ = true;
    }
    auto finish_range = [&](PendingRange&& r) {
        st.nb_pending_bytes_ = r.bytes >= st.nb_pending_bytes_ ? 0u : (st.nb_pending_bytes_ - r.bytes);
        size_t clamped = 0;
        if (r.va != 0 && r.bytes != 0) {
            bool clamped_va = false;
            clamped = safe_mark_written_span(r.va, r.bytes, &clamped_va);
            if (clamped_va) {
                ++st.clamped_ranges_;
            }
        }
        ++st.nb_completed_;
        ++st.completed_by_kind_[kind_index(r.kind)];
        ready.push_back(ReadyNonBlocking{r.va, clamped, std::move(r.on_complete)});
    };
    if (st.nb_per_seq_) {
        auto is_seq_done = [&st](uint64_t seq) {
            return st.nb_done_.slots[seq & (kDoneSeqSlots - 1)].load(std::memory_order_acquire) ==
                   static_cast<uint32_t>(seq);
        };
        size_t write_idx = 0;
        for (size_t i = 0; i < st.nb_ranges_.size(); ++i) {
            if (is_seq_done(st.nb_ranges_[i].seq)) {
                finish_range(std::move(st.nb_ranges_[i]));
            } else {
                if (write_idx != i) {
                    st.nb_ranges_[write_idx] = std::move(st.nb_ranges_[i]);
                }
                ++write_idx;
            }
        }
        st.nb_ranges_.resize(write_idx);

        size_t ev_write = 0;
        for (size_t i = 0; i < st.nb_evicted_live_.size(); ++i) {
            if (is_seq_done(st.nb_evicted_live_[i].seq)) {
                expired_evicted.push_back(std::move(st.nb_evicted_live_[i]));
            } else {
                if (ev_write != i) {
                    st.nb_evicted_live_[ev_write] = std::move(st.nb_evicted_live_[i]);
                }
                ++ev_write;
            }
        }
        st.nb_evicted_live_.resize(ev_write);

        while (st.nb_completed_prefix_ < st.nb_issued_) {
            const uint64_t next = st.nb_completed_prefix_ + 1;
            if (!is_seq_done(next)) {
                break;
            }
            st.nb_completed_prefix_ = next;
        }
        st.nb_reported_seen_ = std::max(st.nb_reported_seen_, st.nb_completed_prefix_);
    } else {
        const uint64_t reported =
            std::max((st.nb_done_wraps_ << 32) | static_cast<uint64_t>(v), st.nb_reported_seen_);
        st.nb_reported_seen_ = reported;
        st.nb_completed_prefix_ = std::max(st.nb_completed_prefix_, std::min(reported, st.nb_issued_));
        while (!st.nb_ranges_.empty() && st.nb_ranges_.front().seq <= reported) {
            PendingRange r = std::move(st.nb_ranges_.front());
            st.nb_ranges_.pop_front();
            finish_range(std::move(r));
        }
        while (!st.nb_evicted_live_.empty() && st.nb_evicted_live_.front().seq <= reported) {
            expired_evicted.push_back(std::move(st.nb_evicted_live_.front()));
            st.nb_evicted_live_.pop_front();
        }
    }
    st.fast_nb_in_flight_.store(static_cast<uint64_t>(st.nb_ranges_.size() + st.nb_evicted_live_.size()),
                                std::memory_order_release);
}

void ReadbackGate::run_nonblocking_completions(std::vector<ReadyNonBlocking>& ready) {
    for (auto& item : ready) {
        if (item.on_complete) {
            item.on_complete();
        }
        if (item.va != 0 && item.clamped_bytes != 0) {
            os::guest_window::mark_written(item.va, item.clamped_bytes);
        }
    }
    ready.clear();
}

size_t ReadbackGate::poll_nonblocking_state(State& st) {
    std::vector<ReadyNonBlocking> ready;
    std::vector<PendingRange> expired_evicted;
    {
        std::lock_guard<std::mutex> lock(st.mutex_);
        collect_completed_nonblocking_locked(st, ready, expired_evicted);
    }
    const size_t completed_now = ready.size();
    expired_evicted.clear();
    run_nonblocking_completions(ready);
    return completed_now;
}

bool ReadbackGate::is_nonblocking_complete(uint64_t seq) const {
    if (seq == 0) {
        return true;
    }
    const State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    if (seq > st.nb_issued_) {
        return false;
    }
    if (seq <= st.nb_completed_prefix_) {
        return true;
    }
    const uint32_t v = st.nb_done_.count.load(std::memory_order_acquire);
    if (st.nb_per_seq_ || st.nb_done_.consumer_reports_seq.load(std::memory_order_acquire) != 0) {
        return st.nb_done_.slots[seq & (kDoneSeqSlots - 1)].load(std::memory_order_acquire) ==
               static_cast<uint32_t>(seq);
    }
    const uint64_t wraps = st.nb_done_wraps_ + (v < st.nb_done_last_ ? 1ull : 0ull);
    const uint64_t raw = std::max((wraps << 32) | static_cast<uint64_t>(v), st.nb_reported_seen_);
    return raw >= seq;
}

bool ReadbackGate::try_poll_nonblocking(uint64_t seq) {
    if (seq == 0) {
        return true;
    }
    State& st = *state_;
    std::vector<ReadyNonBlocking> ready;
    std::vector<PendingRange> expired_evicted;
    bool complete = false;
    {
        std::lock_guard<std::mutex> lock(st.mutex_);
        collect_completed_nonblocking_locked(st, ready, expired_evicted);
        if (seq <= st.nb_issued_) {
            if (seq <= st.nb_completed_prefix_) {
                complete = true;
            } else if (st.nb_per_seq_) {
                complete = st.nb_done_.slots[seq & (kDoneSeqSlots - 1)].load(std::memory_order_acquire) ==
                           static_cast<uint32_t>(seq);
            } else {
                complete = st.nb_reported_seen_ >= seq;
            }
        }
    }
    expired_evicted.clear();
    run_nonblocking_completions(ready);
    return complete;
}

size_t ReadbackGate::poll_nonblocking() {
    State& st = *state_;
    if (st.fast_nb_in_flight_.load(std::memory_order_acquire) == 0 ||
        st.nb_done_.count.load(std::memory_order_acquire) ==
            st.fast_nb_done_last_.load(std::memory_order_acquire)) {
        return 0;
    }
    return poll_nonblocking_state(st);
}

uint64_t ReadbackGate::effective_done_locked(State& st, uint64_t done) {
    // A watermark, not a count: with per-seq completion `done` can jump over several late seqs at
    // once, which must not push the release decision past what was actually written off.
    return std::max(done, st.abandoned_to_);
}

bool ReadbackGate::is_complete(uint64_t seq) const {
    if (seq == 0) {
        return true;
    }
    const State& st = *state_;
    if (seq <= st.fast_reconciled_.load(std::memory_order_acquire) &&
        seq <= st.fast_issued_.load(std::memory_order_acquire)) {
        return true;
    }
    std::lock_guard<std::mutex> lock(st.mutex_);
    return seq <= st.issued_ && peek_completed_locked(st) >= seq;
}

bool ReadbackGate::try_poll_slot(uint64_t seq, ReadbackSlot* out) {
    if (seq == 0) {
        if (out != nullptr) {
            *out = ReadbackSlot{};
            out->completed = true;
        }
        return true;
    }
    State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    const uint64_t done = completed_locked(st);
    const bool ready = (seq <= st.issued_) && (done >= seq);
    if (out != nullptr) {
        const uint32_t ridx = static_cast<uint32_t>(seq % st.ring_capacity_);
        const ReadbackSlot& slot = st.ring_[ridx];
        if (slot.seq == seq) {
            *out = slot;
            out->completed = ready;
        } else {
            ReadbackSlot summary{};
            summary.seq = seq;
            summary.ring_index = ridx;
            summary.completed = ready;
            *out = summary;
        }
    }
    return ready;
}

bool ReadbackGate::wait_for_slot(uint64_t seq, std::chrono::milliseconds max_wait, ReadbackSlot* out) {
    if (seq == 0 || max_wait.count() <= 0) {
        return try_poll_slot(seq, out);
    }
    if (try_poll_slot(seq, out)) {
        return true;
    }
    State& st = *state_;
    const auto deadline = std::chrono::steady_clock::now() + max_wait;
    std::unique_lock<std::mutex> lock(st.mutex_);
    auto fill_out = [&](bool ready) {
        if (out == nullptr) {
            return;
        }
        const uint32_t ridx = static_cast<uint32_t>(seq % st.ring_capacity_);
        const ReadbackSlot& slot = st.ring_[ridx];
        if (slot.seq == seq) {
            *out = slot;
            out->completed = ready;
        } else {
            ReadbackSlot summary{};
            summary.seq = seq;
            summary.ring_index = ridx;
            summary.completed = ready;
            *out = summary;
        }
    };
    for (;;) {
        const uint64_t done = completed_locked(st);
        if (seq <= st.issued_ && done >= seq) {
            fill_out(true);
            return true;
        }
        if (st.stop_ || seq > st.issued_) {
            fill_out(false);
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            fill_out(false);
            return false;
        }
        const auto remaining = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now);
        const auto slice = std::min(remaining, std::chrono::microseconds(1000));
        const uint64_t gen = st.wake_gen_;
        const uint64_t rgen = st.reset_gen_;
        if (slice.count() > 0) {
#if defined(__EMSCRIPTEN_PTHREADS__)
            const uint32_t expected_count = st.done_.count.load(std::memory_order_acquire);
            if (expected_count == st.done_last_) {
                const double wait_ms = static_cast<double>(slice.count()) / 1000.0;
                lock.unlock();
                const int rc = emscripten_futex_wait(
                    reinterpret_cast<volatile void*>(&st.done_.count), expected_count, wait_ms);
                lock.lock();
                if (rc == -EPERM) {
                    st.cv_.wait_for(lock, slice, [&st, gen, rgen] {
                        return st.stop_ || st.wake_gen_ != gen || st.reset_gen_ != rgen;
                    });
                }
            }
#else
            st.cv_.wait_for(lock, slice, [&st, gen, rgen] {
                return st.stop_ || st.wake_gen_ != gen || st.reset_gen_ != rgen;
            });
#endif
        }
    }
}

void ReadbackGate::set_release_on_timeout(bool enabled, std::chrono::milliseconds after) {
    State& st = *state_;
    {
        std::lock_guard<std::mutex> lock(st.mutex_);
        st.release_on_timeout_ = enabled;
        st.release_after_ = after.count() > 0 ? after : std::chrono::milliseconds(0);
        ++st.wake_gen_;
    }
    wake_poller(st);
}

bool ReadbackGate::release_on_timeout() const {
    std::lock_guard<std::mutex> lock(state_->mutex_);
    return state_->release_on_timeout_;
}

void ReadbackGate::set_limits(size_t max_pending_ranges, uint64_t max_pending_bytes, size_t max_parked_signals) {
    State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    st.max_pending_ranges_ =
        max_pending_ranges > 0 ? max_pending_ranges : std::max(st.ring_capacity_ * 4u, kMinMaxPendingRanges);
    st.max_pending_bytes_ = max_pending_bytes > 0 ? max_pending_bytes : kDefaultMaxPendingBytes;
    st.max_parked_signals_ = max_parked_signals > 0 ? max_parked_signals : kDefaultMaxParkedSignals;
}

size_t ReadbackGate::reset(bool release_parked) {
    State& st = *state_;
    std::deque<Parked> cleared_parked;
    std::deque<PendingRange> cleared_ranges;
    std::deque<PendingRange> cleared_evicted;
    std::deque<PendingRange> cleared_nb_ranges;
    std::deque<PendingRange> cleared_nb_evicted;
    {
        std::lock_guard<std::mutex> lock(st.mutex_);
        cleared_parked.swap(st.parked_);
        cleared_ranges.swap(st.ranges_);
        cleared_evicted.swap(st.evicted_live_);
        cleared_nb_ranges.swap(st.nb_ranges_);
        cleared_nb_evicted.swap(st.nb_evicted_live_);
        reset_seq_slots_locked(st.done_, 0);
        reset_seq_slots_locked(st.nb_done_, 0);
        st.done_.count.store(0u, std::memory_order_release);
        st.nb_done_.count.store(0u, std::memory_order_release);
        st.nb_done_.consumer_reports_seq.store(0u, std::memory_order_release);
        st.done_last_ = 0;
        st.done_wraps_ = 0;
        st.issued_ = 0;
        st.seen_ = 0;
        st.reported_seen_ = 0;
        st.pending_bytes_ = 0;
        st.abandoned_to_ = 0;
        st.nb_per_seq_ = false;
        st.nb_issued_ = 0;
        st.nb_completed_ = 0;
        st.nb_reported_seen_ = 0;
        st.nb_completed_prefix_ = 0;
        st.nb_done_wraps_ = 0;
        st.nb_done_last_ = 0;
        st.nb_pending_bytes_ = 0;
        st.fast_done_last_.store(0u, std::memory_order_release);
        st.fast_issued_.store(0u, std::memory_order_release);
        st.fast_reconciled_.store(0u, std::memory_order_release);
        st.fast_nb_done_last_.store(0u, std::memory_order_release);
        st.fast_nb_in_flight_.store(0u, std::memory_order_release);
        st.completed_head_ = 0;
        st.completed_count_ = 0;
        for (ReadbackSlot& slot : st.ring_) {
            slot = ReadbackSlot{};
        }
        for (ReadbackSlot& slot : st.completed_ring_) {
            slot = ReadbackSlot{};
        }
        ++st.reset_gen_;
        ++st.wake_gen_;
        sync_parked_atomic_locked(st);
    }
    wake_poller(st);
    const size_t cleared_count = cleared_parked.size();
    if (release_parked) {
        for (auto& p : cleared_parked) {
            if (p.release) {
                p.release();
            }
        }
    }
    cleared_parked.clear();
    cleared_ranges.clear();
    cleared_evicted.clear();
    cleared_nb_ranges.clear();
    cleared_nb_evicted.clear();
    st.compute_dedup_.reset();
    return cleared_count;
}

size_t ReadbackGate::drain_completed_slots(std::vector<ReadbackSlot>* out, size_t max_slots) {
    State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    completed_locked(st);
    const size_t available = st.completed_count_;
    const size_t take = (max_slots == 0 || max_slots > available) ? available : max_slots;
    if (out != nullptr && take != 0) {
        out->reserve(out->size() + take);
        size_t idx = st.completed_head_;
        for (size_t i = 0; i < take; ++i) {
            out->push_back(st.completed_ring_[idx]);
            if (++idx == st.ring_capacity_) {
                idx = 0;
            }
        }
        st.completed_head_ = idx;
        st.completed_count_ -= take;
    } else if (take != 0) {
        st.completed_head_ = (st.completed_head_ + take) % st.ring_capacity_;
        st.completed_count_ -= take;
    }
    return take;
}

uint64_t ReadbackGate::pending_count() const {
    const State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    const uint64_t done = peek_completed_locked(st);
    return st.issued_ > done ? (st.issued_ - done) : 0u;
}

uint64_t ReadbackGate::completed_count() const {
    const State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    return peek_completed_locked(st);
}

bool ReadbackGate::has_pending_up_to(uint64_t seq) const {
    if (seq == 0) {
        return false;
    }
    const State& st = *state_;
    const uint64_t reconciled = st.fast_reconciled_.load(std::memory_order_acquire);
    if (reconciled >= seq && st.fast_issued_.load(std::memory_order_acquire) >= seq) {
        return false;
    }
    std::lock_guard<std::mutex> lock(st.mutex_);
    const uint64_t target = std::min(seq, st.issued_);
    if (target == 0) {
        return false;
    }
    const uint64_t done = std::max(peek_completed_locked(st), st.abandoned_to_);
    return done < target;
}

bool ReadbackGate::is_seq_reported(uint64_t seq) const {
    if (seq == 0) {
        return true;
    }
    const State& st = *state_;
    if (seq <= st.fast_reconciled_.load(std::memory_order_acquire) &&
        seq <= st.fast_issued_.load(std::memory_order_acquire)) {
        return true;
    }
    std::lock_guard<std::mutex> lock(st.mutex_);
    return is_seq_reported_locked(st, seq);
}

void ReadbackGate::notify() {
    State& st = *state_;
    {
        std::lock_guard<std::mutex> lock(st.mutex_);
        ++st.wake_gen_;
    }
    wake_poller(st);
}

bool ReadbackGate::park(std::function<void()> release) {
    State& st = *state_;
    // Opportunistically drain any completed non-blocking readbacks without ever blocking or
    // parking the guest fence. Lock-free fast check: zero mutex cost when nothing finished.
    if (st.fast_nb_in_flight_.load(std::memory_order_acquire) != 0 &&
        st.nb_done_.count.load(std::memory_order_acquire) !=
            st.fast_nb_done_last_.load(std::memory_order_acquire)) {
        poll_nonblocking_state(st);
    }
    if (!hold_) {
        return false;
    }
    // Lock-free fast path when no signals are parked/releasing and every issued readback has
    // already been reconciled (99%+ of CommandQueue::Signal calls when no readback is in flight).
    if (st.fast_parked_or_releasing_.load(std::memory_order_acquire) == 0) {
        const uint64_t issued = st.fast_issued_.load(std::memory_order_acquire);
        const uint64_t reconciled = st.fast_reconciled_.load(std::memory_order_acquire);
        if (reconciled >= issued &&
            st.fast_parked_or_releasing_.load(std::memory_order_acquire) == 0 &&
            st.fast_issued_.load(std::memory_order_acquire) == issued) {
            return false;
        }
    }
    if (st.fast_parked_or_releasing_.load(std::memory_order_acquire) != 0) {
        poll_state(st);  // signals already due go first (keeps the order)
    }
    std::function<void()> overflow_release;
    std::thread retired_poller;
    {
        std::unique_lock<std::mutex> lock(st.mutex_);
        if (st.stop_) {
            return false;
        }
        if (!st.releasing_ && !st.parked_.empty()) {
            lock.unlock();
            poll_state(st);
            lock.lock();
            if (st.stop_) {
                return false;
            }
        }
        // Preserve strict global FIFO signal order: if another thread (or an outer frame) is still
        // invoking earlier released callbacks, park behind it so the active drainer runs this signal
        // strictly after the earlier callbacks complete.
        if (!st.releasing_ && st.parked_.empty() && effective_done_locked(st, completed_locked(st)) >= st.issued_) {
            return false;
        }
        // Bound parked signal queue memory under extreme stalls by releasing the oldest parked
        // signal outside the lock when max_parked_signals_ is reached.
        if (st.parked_.size() >= st.max_parked_signals_ && !st.parked_.empty()) {
            overflow_release = std::move(st.parked_.front().release);
            st.parked_.pop_front();
            ++st.parked_overflows_;
        }
        st.parked_.push_back(
            Parked{st.issued_, std::chrono::steady_clock::now(), std::move(release), false, false});
        sync_parked_atomic_locked(st);
        ++st.signals_held_;
        ++st.wake_gen_;
        count_work(Work::ReadbackSignalsHeld);
        retired_poller = start_poller_locked();
    }
    wake_poller(st);
    if (overflow_release) {
        overflow_release();
    }
    if (retired_poller.joinable()) {
        if (retired_poller.get_id() == std::this_thread::get_id()) {
            retired_poller.detach();
        } else {
            retired_poller.join();
        }
    }
    return true;
}

bool ReadbackGate::park_for_seq(std::function<void()> release, uint64_t required_seq) {
    State& st = *state_;
    if (st.fast_nb_in_flight_.load(std::memory_order_acquire) != 0 &&
        st.nb_done_.count.load(std::memory_order_acquire) !=
            st.fast_nb_done_last_.load(std::memory_order_acquire)) {
        poll_nonblocking_state(st);
    }
    if (!hold_ || required_seq == 0) {
        return false;
    }
    if (st.fast_parked_or_releasing_.load(std::memory_order_acquire) == 0) {
        const uint64_t issued = st.fast_issued_.load(std::memory_order_acquire);
        const uint64_t target = std::min(required_seq, issued);
        const uint64_t reconciled = st.fast_reconciled_.load(std::memory_order_acquire);
        if ((target == 0 || reconciled >= target) &&
            st.fast_parked_or_releasing_.load(std::memory_order_acquire) == 0 &&
            st.fast_issued_.load(std::memory_order_acquire) == issued) {
            return false;
        }
    }
    std::function<void()> overflow_release;
    std::thread retired_poller;
    {
        std::unique_lock<std::mutex> lock(st.mutex_);
        if (st.stop_) {
            return false;
        }
        auto has_earlier_for_target = [&st](uint64_t target) {
            for (const Parked& p : st.parked_) {
                if (p.needed <= target) {
                    return true;
                }
            }
            return false;
        };
        const uint64_t initial_target = std::min(required_seq, st.issued_);
        if (initial_target == 0) {
            return false;
        }
        if (!st.releasing_ && has_earlier_for_target(initial_target)) {
            lock.unlock();
            poll_state(st);
            lock.lock();
            if (st.stop_) {
                return false;
            }
        }
        const uint64_t target = std::min(required_seq, st.issued_);
        if (target == 0) {
            return false;
        }
        if (!st.releasing_ && effective_done_locked(st, completed_locked(st)) >= target &&
            !has_earlier_for_target(target)) {
            return false;
        }
        if (st.parked_.size() >= st.max_parked_signals_ && !st.parked_.empty()) {
            overflow_release = std::move(st.parked_.front().release);
            st.parked_.pop_front();
            ++st.parked_overflows_;
        }
        st.parked_.push_back(
            Parked{target, std::chrono::steady_clock::now(), std::move(release), false, true});
        sync_parked_atomic_locked(st);
        ++st.signals_held_;
        ++st.wake_gen_;
        count_work(Work::ReadbackSignalsHeld);
        retired_poller = start_poller_locked();
    }
    wake_poller(st);
    if (overflow_release) {
        overflow_release();
    }
    if (retired_poller.joinable()) {
        if (retired_poller.get_id() == std::this_thread::get_id()) {
            retired_poller.detach();
        } else {
            retired_poller.join();
        }
    }
    return true;
}

size_t ReadbackGate::poll_state(State& st) {
    std::unique_lock<std::mutex> lock(st.mutex_);
    if (st.releasing_) {
        // Another thread is actively draining parked callbacks (or this is a re-entrant call from
        // inside a callback); advance completion tracking only so FIFO order and deadlock freedom
        // are both preserved.
        completed_locked(st);
        return 0;
    }
    if (st.parked_.empty()) {
        // Common idle path: advance completion tracking without touching releasing_ or steady_clock.
        completed_locked(st);
        return 0;
    }
    std::vector<std::function<void()>> ready;
    size_t total_released = 0;
    const uint64_t start_reset_gen = st.reset_gen_;
    st.releasing_ = true;
    st.releasing_thread_ = std::this_thread::get_id();
    sync_parked_atomic_locked(st);
    for (;;) {
        ready.clear();
        bool log_timeout = false;
        bool released_on_timeout = false;
        uint64_t written_off = 0;
        const uint64_t consumer_done = completed_locked(st);
        uint64_t done = effective_done_locked(st, consumer_done);
        const auto release_after = st.release_after_.count() > 0 ? st.release_after_ : st.timeout_;
        if (!st.parked_.empty()) {
            const auto now = std::chrono::steady_clock::now();
            bool untargeted_blocked = false;
            size_t write_idx = 0;
            for (size_t i = 0; i < st.parked_.size(); ++i) {
                Parked& p = st.parked_[i];
                if (!p.targeted && untargeted_blocked) {
                    if (write_idx != i) {
                        st.parked_[write_idx] = std::move(p);
                    }
                    ++write_idx;
                    continue;
                }
                if (done < p.needed) {
                    const bool timed_out = timeout_elapsed(now, p.at, st.timeout_);
                    if (!p.warned && timed_out) {
                        p.warned = true;
                        ++st.timeouts_;
                        count_work(Work::ReadbackTimeouts);
                        log_timeout = true;
                    }
                    if (st.release_on_timeout_ && timeout_elapsed(now, p.at, release_after)) {
                        // Write off the read-backs this signal waits for: the signals queued behind
                        // the same read-backs follow at once instead of each waiting the timeout.
                        written_off += p.needed - done;
                        st.abandoned_to_ = std::max(st.abandoned_to_, p.needed);
                        st.abandoned_ += p.needed - done;
                        done = p.needed;
                        ready.push_back(std::move(p.release));
                        ++st.timed_out_releases_;
                        count_work(Work::ReadbackTimeoutsReleased);
                        released_on_timeout = true;
                        continue;
                    }
                    if (!p.targeted) {
                        untargeted_blocked = true;
                    }
                    if (write_idx != i) {
                        st.parked_[write_idx] = std::move(p);
                    }
                    ++write_idx;
                    continue;
                }
                ready.push_back(std::move(p.release));
            }
            st.parked_.resize(write_idx);
            if (!ready.empty()) {
                sync_parked_atomic_locked(st);
            }
        }
        if (ready.empty() && !log_timeout) {
            st.releasing_ = false;
            st.releasing_thread_ = {};
            sync_parked_atomic_locked(st);
            break;
        }
        const int64_t timeout_ms = st.timeout_.count();
        const int64_t release_ms = release_after.count();
        const bool release_armed = st.release_on_timeout_;
        const uint64_t issued_now = st.issued_;
        const uint64_t ring_capacity = st.ring_capacity_;
        const uint64_t abandoned_total = st.abandoned_;
        const uint64_t released_total = st.timed_out_releases_;
        lock.unlock();
        if (log_timeout && !released_on_timeout) {
            os::log("d3d12_xs: WARNING GPU read-back not completed after " + std::to_string(timeout_ms) + " ms; " +
                    (release_armed ? "the guarding fence is released after " + std::to_string(release_ms) +
                                         " ms if it stays missing"
                                   : std::string("the guarding fence stays unsignalled (consumer stalled or present-bound?)")) +
                    " (issued " + std::to_string(issued_now) + ", consumer completed " +
                    std::to_string(consumer_done) + ")");
        }
        if (released_on_timeout) {
            os::log("d3d12_xs: WARNING GPU read-back not completed after " + std::to_string(release_ms) +
                    " ms; released the guarding fence with the bytes present so far (" + std::to_string(written_off) +
                    " read-backs written off; issued " + std::to_string(issued_now) + ", consumer completed " +
                    std::to_string(consumer_done) + ", ring slot " + std::to_string(issued_now % ring_capacity) + "/" +
                    std::to_string(ring_capacity) + ", readback_timeouts_released " + std::to_string(released_total) +
                    ", abandoned " + std::to_string(abandoned_total) + ")");
        }
        for (auto& r : ready) {
            if (r) {
                r();
            }
        }
        total_released += ready.size();
        lock.lock();
        if (st.stop_ || st.reset_gen_ != start_reset_gen) {
            st.releasing_ = false;
            st.releasing_thread_ = {};
            sync_parked_atomic_locked(st);
            break;
        }
        // If no callbacks ran (only a timeout warning was logged), avoid re-checking immediately.
        if (ready.empty()) {
            st.releasing_ = false;
            st.releasing_thread_ = {};
            sync_parked_atomic_locked(st);
            break;
        }
    }
    return total_released;
}

size_t ReadbackGate::poll() {
    State& st = *state_;
    if (st.fast_nb_in_flight_.load(std::memory_order_acquire) != 0 &&
        st.nb_done_.count.load(std::memory_order_acquire) !=
            st.fast_nb_done_last_.load(std::memory_order_acquire)) {
        poll_nonblocking_state(st);
    }
    if (st.fast_parked_or_releasing_.load(std::memory_order_acquire) == 0) {
        const uint64_t issued = st.fast_issued_.load(std::memory_order_acquire);
        const uint64_t reconciled = st.fast_reconciled_.load(std::memory_order_acquire);
        const uint32_t done_now = st.done_.count.load(std::memory_order_acquire);
        if (reconciled >= issued && done_now == st.fast_done_last_.load(std::memory_order_acquire) &&
            st.fast_parked_or_releasing_.load(std::memory_order_acquire) == 0 &&
            st.fast_issued_.load(std::memory_order_acquire) == issued) {
            return 0;
        }
    }
    return poll_state(st);
}

std::thread ReadbackGate::start_poller_locked() {
    if (state_->poller_running_) {
        return {};
    }
    std::thread previous;
    if (poller_.joinable()) {
        previous = std::move(poller_);
    }
    state_->poller_running_ = true;
    // Titles poll the fence's completed-value word directly, so releases cannot wait for an API call.
    // Use adaptive backoff so active completions wake quickly (~250 us) while idle or stalled
    // readbacks never busy-spin or waste CPU. Once parked_ stays empty for the idle-retirement
    // timeout (default 1000 ms), retire cleanly so the Wasm64 thread budget returns to 0.
    std::shared_ptr<State> st = state_;
    poller_ = std::thread([st = std::move(st)] {
        playgta6::os::ScopedRuntimeWasmThread wasm_thread_scope;
        playgta6::os::name_this_thread(L"pg6-readback-poller");
        constexpr int64_t kMinPollUs = 250;
        constexpr int64_t kMaxPollUs = 8000;
        constexpr int64_t kMaxTimeoutMsForUs = std::numeric_limits<int64_t>::max() / 1000;
        int64_t poll_us = kMinPollUs;
        uint64_t last_gen = 0;
        uint64_t last_done = 0;
        std::unique_lock<std::mutex> lock(st->mutex_);
        while (!st->stop_) {
            if (st->parked_.empty()) {
                poll_us = kMinPollUs;
                const uint64_t tgen = st->poller_timeout_gen_;
                const auto idle_timeout = st->poller_idle_retire_timeout_;
                const bool woken = st->cv_.wait_for(lock, idle_timeout, [&st, tgen] {
                    return st->stop_ || !st->parked_.empty() || st->poller_timeout_gen_ != tgen;
                });
                if (st->stop_) {
                    break;
                }
                if (!woken && st->parked_.empty()) {
                    break;
                }
                if (st->parked_.empty()) {
                    continue;
                }
            }
            // If notify() or park() bumped wake_gen_, poll immediately before sleeping so consumer
            // hints wake with minimum latency instead of eating a forced 250 us delay.
            if (st->wake_gen_ == last_gen) {
#if defined(__EMSCRIPTEN_PTHREADS__)
                constexpr int64_t kMaxEmscriptenFutexSliceUs = 2000;
                auto wait_dur = std::chrono::microseconds(kMaxEmscriptenFutexSliceUs);
#else
                auto wait_dur = std::chrono::microseconds(poll_us);
#endif
                const auto release_after = st->release_after_.count() > 0 ? st->release_after_ : st->timeout_;
                bool saw_untargeted = false;
                bool have_now = false;
                std::chrono::steady_clock::time_point now{};
                auto clamp_deadline = [&](std::chrono::steady_clock::time_point at,
                                          std::chrono::milliseconds limit_ms) {
                    if (limit_ms.count() > kMaxTimeoutMsForUs) {
                        return;
                    }
                    if (!have_now) {
                        now = std::chrono::steady_clock::now();
                        have_now = true;
                    }
                    const auto elapsed_us =
                        now >= at ? std::chrono::duration_cast<std::chrono::microseconds>(now - at)
                                  : std::chrono::microseconds(0);
                    const auto limit_us = std::chrono::microseconds(limit_ms.count() * 1000);
                    if (elapsed_us >= limit_us) {
                        wait_dur = std::chrono::microseconds(0);
                    } else {
                        const auto rem = std::max(limit_us - elapsed_us, std::chrono::microseconds(1));
                        if (rem < wait_dur) {
                            wait_dur = rem;
                        }
                    }
                };
                for (const Parked& entry : st->parked_) {
                    if (!entry.targeted) {
                        if (saw_untargeted) {
                            continue;
                        }
                        saw_untargeted = true;
                    }
                    if (!entry.warned) {
                        clamp_deadline(entry.at, st->timeout_);
                    }
                    if (st->release_on_timeout_) {
                        clamp_deadline(entry.at, release_after);
                    }
                    if (wait_dur.count() == 0) {
                        break;
                    }
                }
                if (wait_dur.count() > 0) {
#if defined(__EMSCRIPTEN_PTHREADS__)
                    // Load done_.count BEFORE unlocking so any Atomics.add + Atomics.notify from JS
                    // deliverReadback either mismatches immediately or wakes emscripten_futex_wait
                    // instantaneously instead of sleeping out a polling backoff interval (#2419).
                    const uint32_t expected_count = st->done_.count.load(std::memory_order_acquire);
                    if (expected_count == st->done_last_) {
                        const double wait_ms = static_cast<double>(wait_dur.count()) / 1000.0;
                        lock.unlock();
                        const int rc = emscripten_futex_wait(
                            reinterpret_cast<volatile void*>(&st->done_.count), expected_count, wait_ms);
                        lock.lock();
                        if (rc == -EPERM && !st->stop_ && st->wake_gen_ == last_gen) {
                            st->cv_.wait_for(lock, wait_dur,
                                             [&st, last_gen] { return st->stop_ || st->wake_gen_ != last_gen; });
                        }
                    }
#else
                    st->cv_.wait_for(lock, wait_dur, [&st, last_gen] { return st->stop_ || st->wake_gen_ != last_gen; });
#endif
                }
                if (st->stop_) {
                    break;
                }
            } else {
                poll_us = kMinPollUs;
            }
            last_gen = st->wake_gen_;
            const uint64_t prev_done = last_done;
            lock.unlock();
            const size_t released = poll_state(*st);
            if (st->fast_nb_in_flight_.load(std::memory_order_acquire) != 0 &&
                st->nb_done_.count.load(std::memory_order_acquire) !=
                    st->fast_nb_done_last_.load(std::memory_order_acquire)) {
                poll_nonblocking_state(*st);
            }
            lock.lock();
            const uint64_t cur_done = st->reported_seen_;
            last_done = cur_done;
            if (released > 0 || cur_done > prev_done || st->wake_gen_ != last_gen) {
                poll_us = kMinPollUs;
            } else {
                poll_us = std::min<int64_t>(poll_us * 2, kMaxPollUs);
            }
        }
        st->poller_running_ = false;
    });
    return previous;
}

ReadbackGate::Stats ReadbackGate::stats() const {
    const State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    const uint64_t done = peek_completed_locked(st);
    Stats s;
    s.issued = st.issued_;
    s.bytes = st.bytes_;
    s.completed = done;
    s.timeouts = st.timeouts_;
    s.signals_held = st.signals_held_;
    s.signals_pending = st.parked_.size();
    s.holding = st.hold_;
    s.pending = st.issued_ > done ? (st.issued_ - done) : 0u;
    s.pending_high_water = st.pending_high_water_;
    s.ring_capacity = st.ring_capacity_;
    s.ring_overflows = st.ring_overflows_;
    s.pending_bytes = st.pending_bytes_;
    s.pending_bytes_high_water = st.pending_bytes_high_water_;
    s.ranges_evicted = st.ranges_evicted_;
    s.parked_overflows = st.parked_overflows_;
    s.timed_out_releases = st.timed_out_releases_;
    s.abandoned = st.abandoned_;
    s.abandoned_outstanding = st.abandoned_to_ > done ? (st.abandoned_to_ - done) : 0u;
    s.release_after_ms =
        st.release_on_timeout_
            ? static_cast<uint64_t>((st.release_after_.count() > 0 ? st.release_after_ : st.timeout_).count())
            : 0u;
    s.clamped_ranges = st.clamped_ranges_;
    s.per_seq = st.per_seq_;
    const uint64_t counted =
        (st.done_wraps_ << 32) | static_cast<uint64_t>(st.done_.count.load(std::memory_order_acquire));
    s.reported_ahead = s.per_seq && counted > done ? counted - done : 0u;
    s.evicted_held = st.evicted_held_;
    s.issued_by_kind = st.issued_by_kind_;
    s.completed_by_kind = st.completed_by_kind_;
    s.bytes_by_kind = st.bytes_by_kind_;
    s.nonblocking_issued = st.nb_issued_;
    s.nonblocking_completed = st.nb_completed_;
    s.nonblocking_in_flight = static_cast<uint64_t>(st.nb_ranges_.size() + st.nb_evicted_live_.size());
    s.nonblocking_in_flight_high_water = st.nb_in_flight_high_water_;
    s.nonblocking_evicted = st.nb_evicted_;
    const ComputeReadbackDedup::Stats cd = st.compute_dedup_.stats();
    s.compute_acquired = cd.acquired;
    s.compute_acquired_bytes = cd.acquired_bytes;
    s.compute_skipped_same_present = cd.skipped_same_present;
    s.compute_skipped_in_flight = cd.skipped_in_flight;
    s.compute_skipped_interval = cd.skipped_interval;
    s.compute_skipped_budget = cd.skipped_budget;
    return s;
}

std::string readback_stats_json(const ReadbackGate::Stats& s) {
    std::string out;
    out.reserve(640);
    auto field = [&out](const char* name, uint64_t v) {
        if (out.size() > 1) {
            out.push_back(',');
        }
        out.push_back('"');
        out.append(name);
        out.append("\":");
        out.append(std::to_string(v));
    };
    out.push_back('{');
    field("issued", s.issued);
    field("completed", s.completed);
    field("pending", s.pending);
    field("pending_high_water", s.pending_high_water);
    field("bytes", s.bytes);
    field("signals_held", s.signals_held);
    field("signals_pending", s.signals_pending);
    field("timeouts", s.timeouts);
    field("readback_timeouts_released", s.timed_out_releases);
    field("abandoned", s.abandoned);
    field("abandoned_outstanding", s.abandoned_outstanding);
    field("release_after_ms", s.release_after_ms);
    field("ring_capacity", s.ring_capacity);
    field("ring_issue_slot", s.ring_capacity != 0 ? s.issued % s.ring_capacity : 0u);
    field("ring_done_slot", s.ring_capacity != 0 ? s.completed % s.ring_capacity : 0u);
    field("ring_overflows", s.ring_overflows);
    field("ranges_evicted", s.ranges_evicted);
    field("parked_overflows", s.parked_overflows);
    field("nonblocking_issued", s.nonblocking_issued);
    field("nonblocking_completed", s.nonblocking_completed);
    field("nonblocking_in_flight", s.nonblocking_in_flight);
    field("nonblocking_in_flight_high_water", s.nonblocking_in_flight_high_water);
    field("nonblocking_evicted", s.nonblocking_evicted);
    field("compute_acquired", s.compute_acquired);
    field("compute_acquired_bytes", s.compute_acquired_bytes);
    field("compute_skipped_same_present", s.compute_skipped_same_present);
    field("compute_skipped_in_flight", s.compute_skipped_in_flight);
    field("compute_skipped_interval", s.compute_skipped_interval);
    field("compute_skipped_budget", s.compute_skipped_budget);
    out.append(",\"holding\":");
    out.append(s.holding ? "true" : "false");
    out.push_back('}');
    return out;
}

bool ReadbackGate::seed_sequence_for_testing(uint64_t base_seq) {
    State& st = *state_;
    std::lock_guard<std::mutex> lock(st.mutex_);
    if (!st.parked_.empty() || !st.ranges_.empty() || !st.evicted_live_.empty()) {
        return false;
    }
    const uint32_t low = static_cast<uint32_t>(base_seq & 0xFFFFFFFFull);
    reset_seq_slots_locked(st.done_, base_seq);
    st.done_.count.store(low, std::memory_order_release);
    st.done_last_ = low;
    st.done_wraps_ = base_seq >> 32;
    st.issued_ = base_seq;
    st.seen_ = base_seq;
    st.reported_seen_ = base_seq;
    st.pending_bytes_ = 0;
    st.fast_done_last_.store(low, std::memory_order_release);
    st.fast_issued_.store(base_seq, std::memory_order_release);
    st.fast_reconciled_.store(base_seq, std::memory_order_release);
    sync_parked_atomic_locked(st);
    st.completed_head_ = 0;
    st.completed_count_ = 0;
    for (ReadbackSlot& slot : st.ring_) {
        slot = ReadbackSlot{};
    }
    return true;
}

bool ReadbackGate::poller_running_for_tests() const {
    std::lock_guard<std::mutex> lock(state_->mutex_);
    return state_->poller_running_;
}

void ReadbackGate::set_poller_idle_retire_timeout_for_tests(std::chrono::milliseconds timeout) {
    {
        std::lock_guard<std::mutex> lock(state_->mutex_);
        state_->poller_idle_retire_timeout_ =
            timeout.count() > 0 ? timeout : kDefaultPollerIdleRetireTimeout;
        ++state_->poller_timeout_gen_;
    }
    wake_poller(*state_);
}

}  // namespace playgta6::gpu::d3d12_guest

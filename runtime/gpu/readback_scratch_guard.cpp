#include "gpu/readback_scratch_guard.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace playgta6::gpu::readback_guard {

namespace {

enum Kind : int { kOutOfOrder = 0, kUndelivered, kWriteAfterFree, kCanary, kDropped, kKinds };
const char* const kKindNames[] = {"OUT-OF-ORDER", "UNDELIVERED", "WRITE-AFTER-FREE", "CANARY", "DROPPED"};
constexpr size_t kHistory = 128;
constexpr size_t kQuickBytes = 64;

uint8_t canary_byte(uint64_t gen, size_t i) {
    return static_cast<uint8_t>(0xC5u ^ static_cast<uint8_t>(gen * 31u + i * 7u));
}

// The scratch pre-fill (compute_readback::kSentinelWord) is all 0xFF: anything else was delivered.
bool any_not(const uint8_t* p, size_t n, uint8_t v) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != v) {
            return true;
        }
    }
    return false;
}

std::string u64s(uint64_t v) { return std::to_string(v); }

}  // namespace

struct Guard::Block {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    uint64_t gen = 0;
    uint32_t seq = 0;
    bool seq_set = false;
    const std::atomic<uint32_t>* done = nullptr;
    uint64_t issued_ms = 0;
    uint64_t delivered_ms = 0;
    uint64_t completed_ms = 0;
    uint64_t released_ms = 0;
    uint64_t ooo_seen_ms = 0;  // first sweep that saw it delivered but uncounted
    uint32_t done_at_completion = 0;
    bool delivered = false;
    bool completed = false;
    bool ooo_reported = false;
    bool dirty_reported = false;
    uint8_t* payload() { return base + kCanaryBytes; }
    uint32_t done_now() const { return done != nullptr ? done->load(std::memory_order_acquire) : 0u; }
    bool counted() const { return done == nullptr || !seq_set || static_cast<int32_t>(done_now() - seq) >= 0; }
    std::string id() const {
        return "seq=" + (seq_set ? u64s(seq) : std::string("?")) + " gen=" + u64s(gen) + " bytes=" + u64s(bytes);
    }
};

Guard::Guard(Options options, Clock clock, Sink sink) : clock_(std::move(clock)) {
    configure(options, std::move(sink));
}

Guard::~Guard() {
    std::lock_guard<std::mutex> lock(mutex_);
    // Live blocks are owned by outstanding shared_ptrs whose deleters still point here: only a
    // process-lifetime guard is ever destroyed with live blocks, at exit, so leave them.
    for (Block* b : quarantine_) {
        delete[] b->base;
        delete b;
    }
    for (auto& [size, b] : pool_) {
        delete[] b->base;
        delete b;
    }
}

uint64_t Guard::now_ms() const {
    if (clock_) {
        return clock_();
    }
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

void Guard::configure(Options options, Sink sink) {
    std::vector<std::string> out;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        options_ = options;
        if (sink) {
            sink_ = std::move(sink);
        }
        enabled_.store(options.quarantine_ms != 0, std::memory_order_release);
        if (options.quarantine_ms != 0) {
            out.push_back("[readback-guard] on: compute read-back scratch buffers get canaries, are poisoned on release "
                          "and stay quarantined " + u64s(options.quarantine_ms) + " ms (cap " +
                          u64s(options.max_quarantine_bytes >> 20) + " MiB)");
        }
    }
    emit(out);
}

void Guard::emit(std::vector<std::string>& lines) {
    if (lines.empty()) {
        return;
    }
    Sink sink;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        sink = sink_;
    }
    for (const std::string& l : lines) {
        if (sink) {
            sink(l);
        } else {
            std::fprintf(stderr, "%s\n", l.c_str());
        }
    }
    lines.clear();
}

void Guard::event_locked(char what, const Block* b, uint32_t done, uint64_t now) {
    if (history_.size() >= kHistory) {
        history_.pop_front();
    }
    history_.push_back(Event{what, b->gen, b->seq_set ? b->seq : 0u, done, now});
}

std::string Guard::history_locked() const {
    // Oldest first: I = issued, D = data landed in the scratch, C = gate completion, F = released.
    std::string s = "[readback-guard]   history (what:seq/gen@ms done=counter):";
    const uint64_t base = history_.empty() ? 0 : history_.front().at_ms;
    for (const Event& e : history_) {
        s += " ";
        s += e.what;
        s += ":" + u64s(e.seq) + "/" + u64s(e.gen) + "@+" + u64s(e.at_ms - base) + " done=" + u64s(e.done);
    }
    return s;
}

void Guard::report_locked(int kind, std::string line, std::vector<std::string>& out, bool dump_history) {
    const uint64_t n = ++kind_counts_[static_cast<size_t>(kind)];
    if (n <= options_.log_limit_per_kind || n % 100 == 0) {
        out.push_back("[readback-guard] " + std::string(kKindNames[kind]) + " #" + u64s(n) + " " + line);
        if (dump_history && n <= 4) {
            out.push_back(history_locked());
        }
    }
}

std::shared_ptr<uint8_t> Guard::allocate(size_t bytes, const std::atomic<uint32_t>* done, uint64_t* gen_out) {
    if (!enabled()) {
        return {};
    }
    std::vector<std::string> out;
    Block* b = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const uint64_t now = now_ms();
        auto it = pool_.find(bytes);
        if (it != pool_.end()) {
            Block* reused = it->second;
            pool_.erase(it);
            pool_bytes_ -= reused->bytes;
            // Verified on entry to the pool; a write since then is a write long after release.
            if (verify_full_locked(reused, "reuse", now, out)) {
                ++stats_.pool_reuses;
            }
            b = reused;
            *b = Block{b->base, b->bytes};
        } else {
            b = new Block;
            b->base = new uint8_t[bytes + 2 * kCanaryBytes];
            b->bytes = bytes;
        }
        b->gen = ++next_gen_;
        b->done = done;
        b->issued_ms = now;
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            b->base[i] = canary_byte(b->gen, i);
            b->base[kCanaryBytes + bytes + i] = canary_byte(b->gen, kCanaryBytes + i);
        }
        std::memset(b->payload(), 0xFF, bytes);  // the read-back sentinel (compute_readback::fill_sentinel)
        live_[b->gen] = b;
        ++stats_.allocated;
        if (gen_out != nullptr) {
            *gen_out = b->gen;
        }
        sweep_locked(now, out);
    }
    emit(out);
    return std::shared_ptr<uint8_t>(b->payload(), [this, b](uint8_t*) { release(b); });
}

void Guard::set_seq(uint64_t gen, uint32_t seq) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = live_.find(gen);
    if (it == live_.end()) {
        return;
    }
    it->second->seq = seq;
    it->second->seq_set = true;
    event_locked('I', it->second, it->second->done_now(), now_ms());
}

void Guard::note_completed(uint64_t gen) {
    std::vector<std::string> out;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = live_.find(gen);
        if (it == live_.end()) {
            return;
        }
        Block* b = it->second;
        const uint64_t now = now_ms();
        b->completed = true;
        b->completed_ms = now;
        b->done_at_completion = b->done_now();
        if (b->seq_set && last_completed_seq_ != 0 && static_cast<int32_t>(b->seq - last_completed_seq_) <= 0) {
            report_locked(kOutOfOrder,
                          "gate completed " + b->id() + " after seq " + u64s(last_completed_seq_) +
                              " (completion order differs from issue order)",
                          out, true);
        }
        if (b->seq_set) {
            last_completed_seq_ = b->seq;
        }
        if (!b->delivered && any_not(b->payload(), b->bytes, 0xFF)) {
            b->delivered = true;
            b->delivered_ms = now;
        }
        event_locked('C', b, b->done_at_completion, now);
        if (b->delivered) {
            if (!b->ooo_reported) {
                ++stats_.delivered_in_order;
            }
        } else {
            ++stats_.undelivered;
            report_locked(kUndelivered,
                          b->id() + " completed with no data after " + u64s(now - b->issued_ms) +
                              " ms (counter=" + u64s(b->done_at_completion) +
                              "); its scratch is released now: a later write to it means the counter was advanced "
                              "by another read-back",
                          out, false);
        }
        sweep_locked(now, out);
    }
    emit(out);
}

void Guard::release(Block* b) {
    std::vector<std::string> out;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const uint64_t now = now_ms();
        live_.erase(b->gen);
        ++stats_.released;
        if (!b->completed) {
            ++stats_.dropped;
            report_locked(kDropped,
                          b->id() + " released " + u64s(now - b->issued_ms) +
                              " ms after issue without its completion (gate range eviction / reset); counter=" +
                              u64s(b->done_now()),
                          out, false);
        }
        bool front_ok = true;
        bool back_ok = true;
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            front_ok = front_ok && b->base[i] == canary_byte(b->gen, i);
            back_ok = back_ok && b->payload()[b->bytes + i] == canary_byte(b->gen, kCanaryBytes + i);
        }
        if (!front_ok || !back_ok) {
            ++stats_.canary_smashes;
            report_locked(kCanary,
                          b->id() + std::string(front_ok ? "" : " front") + (back_ok ? "" : " back") +
                              " canary overwritten while live (a write outside the read-back's own bytes)",
                          out, true);
            for (size_t i = 0; i < kCanaryBytes; ++i) {  // re-armed: quarantine checks see new writes only
                b->base[i] = canary_byte(b->gen, i);
                b->payload()[b->bytes + i] = canary_byte(b->gen, kCanaryBytes + i);
            }
        }
        std::memset(b->payload(), kPoisonByte, b->bytes);
        b->released_ms = now;
        event_locked('F', b, b->done_now(), now);
        quarantine_.push_back(b);
        stats_.quarantined_bytes += b->bytes;
        sweep_locked(now, out);
    }
    emit(out);
}

bool Guard::verify_quick_locked(Block* b, uint64_t now, std::vector<std::string>& out) {
    if (b->dirty_reported) {
        return false;
    }
    const size_t q = std::min(kQuickBytes, b->bytes);
    bool dirty = any_not(b->payload(), q, kPoisonByte) || any_not(b->payload() + b->bytes - q, q, kPoisonByte);
    for (size_t i = 0; i < kCanaryBytes && !dirty; ++i) {
        dirty = b->base[i] != canary_byte(b->gen, i) ||
                b->payload()[b->bytes + i] != canary_byte(b->gen, kCanaryBytes + i);
    }
    if (!dirty) {
        return true;
    }
    return verify_full_locked(b, "quarantine", now, out);
}

bool Guard::verify_full_locked(Block* b, const char* when, uint64_t now, std::vector<std::string>& out) {
    if (b->dirty_reported) {
        return false;
    }
    size_t first = SIZE_MAX;
    size_t count = 0;
    for (size_t i = 0; i < b->bytes; ++i) {
        if (b->payload()[i] != kPoisonByte) {
            first = std::min(first, i);
            ++count;
        }
    }
    bool canary = false;
    for (size_t i = 0; i < kCanaryBytes; ++i) {
        canary = canary || b->base[i] != canary_byte(b->gen, i) ||
                 b->payload()[b->bytes + i] != canary_byte(b->gen, kCanaryBytes + i);
    }
    if (count == 0 && !canary) {
        return true;
    }
    b->dirty_reported = true;
    if (count != 0) {
        ++stats_.write_after_free;
        report_locked(kWriteAfterFree,
                      b->id() + " written " + u64s(now - b->released_ms) + " ms (or less) after release, seen at " +
                          when + ": " + u64s(count) + " of " + u64s(b->bytes) + " bytes, first at +" + u64s(first) +
                          "; issued " + u64s(b->released_ms - b->issued_ms) + " ms before release, " +
                          (b->completed ? "completed by the gate at counter=" + u64s(b->done_at_completion)
                                        : std::string("never completed (dropped)")) +
                          ", data " + (b->delivered ? "already delivered before release (a second write)"
                                                    : "never delivered before release (the gate freed it early)") +
                          ", counter now=" + u64s(b->done_now()),
                      out, true);
    }
    if (canary) {
        ++stats_.canary_smashes;
        report_locked(kCanary, b->id() + " canary overwritten after release, seen at " + std::string(when), out, true);
    }
    return false;
}

void Guard::expire_locked(uint64_t now, std::vector<std::string>& out) {
    while (!quarantine_.empty()) {
        Block* b = quarantine_.front();
        const bool aged = now - b->released_ms >= options_.quarantine_ms;
        const bool over = stats_.quarantined_bytes > options_.max_quarantine_bytes;
        if (!aged && !over) {
            break;
        }
        quarantine_.pop_front();
        stats_.quarantined_bytes -= b->bytes;
        const bool clean = verify_full_locked(b, "expiry", now, out);
        if (clean && pool_bytes_ + b->bytes <= options_.max_pool_bytes) {
            pool_.emplace(b->bytes, b);
            pool_bytes_ += b->bytes;
        } else {
            delete[] b->base;
            delete b;
        }
    }
}

void Guard::sweep_locked(uint64_t now, std::vector<std::string>& out) {
    if (now - last_sweep_ms_ < options_.sweep_interval_ms && last_sweep_ms_ != 0) {
        expire_locked(now, out);
        return;
    }
    last_sweep_ms_ = now;
    for (auto& [gen, b] : live_) {
        if (!b->seq_set) {
            continue;  // not issued yet
        }
        if (!b->delivered) {
            if (!any_not(b->payload(), std::min(kQuickBytes, b->bytes), 0xFF) &&
                !any_not(b->payload(), b->bytes, 0xFF)) {
                continue;
            }
            b->delivered = true;
            b->delivered_ms = now;
            event_locked('D', b, b->done_now(), now);
        }
        if (b->completed || b->ooo_reported || b->counted()) {
            b->ooo_seen_ms = 0;
            continue;
        }
        // The consumer writes the bytes, then bumps the counter: one sweep may fall in between.
        if (b->ooo_seen_ms == 0) {
            b->ooo_seen_ms = std::max<uint64_t>(now, 1);
            continue;
        }
        if (now - b->ooo_seen_ms < 5) {
            continue;
        }
        b->ooo_reported = true;
        ++stats_.out_of_order;
        uint64_t earlier = 0;
        for (auto& [g2, other] : live_) {
            if (g2 < gen && !other->completed) {
                ++earlier;
            }
        }
        report_locked(kOutOfOrder,
                      b->id() + " delivered " + u64s(now - b->delivered_ms) + "+ ms ago, " +
                          u64s(b->delivered_ms - b->issued_ms) + " ms after issue, but the completion counter is " +
                          u64s(b->done_now()) + " < seq: an earlier-issued read-back has not completed (" +
                          u64s(earlier) + " earlier compute read-backs still live)",
                      out, true);
    }
    for (Block* b : quarantine_) {
        verify_quick_locked(b, now, out);
    }
    expire_locked(now, out);
    if (options_.summary_interval_ms != 0 && now - last_summary_ms_ >= options_.summary_interval_ms) {
        last_summary_ms_ = now;
        out.push_back("[readback-guard] summary allocated=" + u64s(stats_.allocated) + " live=" + u64s(live_.size()) +
                      " quarantined=" + u64s(quarantine_.size()) + " (" + u64s(stats_.quarantined_bytes >> 10) +
                      " KiB) reused=" + u64s(stats_.pool_reuses) + " in_order=" + u64s(stats_.delivered_in_order) +
                      " out_of_order=" + u64s(stats_.out_of_order) + " undelivered=" + u64s(stats_.undelivered) +
                      " write_after_free=" + u64s(stats_.write_after_free) +
                      " canary=" + u64s(stats_.canary_smashes) + " dropped=" + u64s(stats_.dropped));
    }
}

void Guard::sweep(bool force) {
    if (!enabled()) {
        return;
    }
    std::vector<std::string> out;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (force) {
            last_sweep_ms_ = 0;
        }
        sweep_locked(now_ms(), out);
    }
    emit(out);
}

Stats Guard::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Stats s = stats_;
    s.live = live_.size();
    s.quarantined = quarantine_.size();
    return s;
}

Guard& global() {
    static Guard* g = new Guard();  // never destroyed: deleters of late-released scratches point here
    return *g;
}

}  // namespace playgta6::gpu::readback_guard

#include "gpu/reloc_home_stats.h"

#include <cstdio>

namespace playgta6::gpu::reloc_home_stats {

namespace {

uint64_t fingerprint(uint64_t va, uint64_t size, bool dedicated) noexcept {
    uint64_t h = va * 0x9E3779B97F4A7C15ull ^ (size + (dedicated ? 0x5bd1e995ull : 0)) * 0xBF58476D1CE4E5B9ull;
    h ^= h >> 31;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 29;
    return h | 1u;  // never 0 (the empty slot)
}

// First slot of the fingerprint's bucket of Stats::kFilterWays slots.
size_t bucket_of(uint64_t fp) noexcept {
    return static_cast<size_t>((fp >> 16) % (Stats::kFilterSlots / Stats::kFilterWays)) * Stats::kFilterWays;
}

double mb(uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

}  // namespace

uint64_t Totals::miss_total() const noexcept {
    uint64_t n = 0;
    for (const uint64_t m : misses) {
        n += m;
    }
    return n;
}

Miss Stats::note_miss(uint64_t va, uint64_t size, bool dedicated, bool same_va_live, uint64_t upload_bytes,
                      uint64_t live_entries, uint64_t live_bytes) {
    const uint64_t fp = fingerprint(va, size, dedicated);
    const size_t slot = bucket_of(fp);
    Miss why = same_va_live ? Miss::Resized : Miss::Cold;
    {
        std::lock_guard<std::mutex> lock(filter_mutex_);
        for (size_t i = slot; i < slot + kFilterWays; ++i) {
            if (evicted_fp_[i] == fp) {
                why = evicted_why_[i] == static_cast<uint8_t>(EvictReason::ColdReclaim) ? Miss::Idle : Miss::Evicted;
                evicted_fp_[i] = 0;
                break;
            }
        }
    }
    misses_[static_cast<size_t>(why)].fetch_add(1, std::memory_order_relaxed);
    miss_upload_bytes_.fetch_add(upload_bytes, std::memory_order_relaxed);
    set_live(live_entries, live_bytes);
    return why;
}

void Stats::note_evict(uint64_t va, uint64_t size, bool dedicated, EvictReason why) {
    const uint64_t fp = fingerprint(va, size, dedicated);
    const size_t slot = bucket_of(fp);
    {
        std::lock_guard<std::mutex> lock(filter_mutex_);
        // A free (or the same) way of the bucket, else the oldest way: the ways are kept newest first.
        size_t at = slot + kFilterWays - 1;
        for (size_t i = slot; i < slot + kFilterWays; ++i) {
            if (evicted_fp_[i] == 0 || evicted_fp_[i] == fp) {
                at = i;
                break;
            }
        }
        for (; at > slot; --at) {
            evicted_fp_[at] = evicted_fp_[at - 1];
            evicted_why_[at] = evicted_why_[at - 1];
        }
        evicted_fp_[slot] = fp;
        evicted_why_[slot] = static_cast<uint8_t>(why);
    }
    evictions_[static_cast<size_t>(why)].fetch_add(1, std::memory_order_relaxed);
}

void Stats::note_dirty_upload(uint64_t bytes) noexcept {
    dirty_uploads_.fetch_add(1, std::memory_order_relaxed);
    dirty_upload_bytes_.fetch_add(bytes, std::memory_order_relaxed);
}

void Stats::set_live(uint64_t entries, uint64_t bytes) noexcept {
    live_entries_.store(entries, std::memory_order_relaxed);
    live_bytes_.store(bytes, std::memory_order_relaxed);
}

Totals Stats::totals() const noexcept {
    Totals t;
    t.hits = hits_.load(std::memory_order_relaxed);
    for (size_t i = 0; i < t.misses.size(); ++i) {
        t.misses[i] = misses_[i].load(std::memory_order_relaxed);
    }
    t.miss_upload_bytes = miss_upload_bytes_.load(std::memory_order_relaxed);
    for (size_t i = 0; i < t.evictions.size(); ++i) {
        t.evictions[i] = evictions_[i].load(std::memory_order_relaxed);
    }
    t.dirty_uploads = dirty_uploads_.load(std::memory_order_relaxed);
    t.dirty_upload_bytes = dirty_upload_bytes_.load(std::memory_order_relaxed);
    return t;
}

void Stats::reset() noexcept {
    hits_.store(0, std::memory_order_relaxed);
    for (auto& m : misses_) {
        m.store(0, std::memory_order_relaxed);
    }
    miss_upload_bytes_.store(0, std::memory_order_relaxed);
    for (auto& e : evictions_) {
        e.store(0, std::memory_order_relaxed);
    }
    dirty_uploads_.store(0, std::memory_order_relaxed);
    dirty_upload_bytes_.store(0, std::memory_order_relaxed);
    set_live(0, 0);
    std::lock_guard<std::mutex> lock(filter_mutex_);
    evicted_fp_.fill(0);
}

Stats& global() {
    static Stats stats;
    return stats;
}

std::string window_line(uint64_t presents, uint64_t now_ms) {
    static WindowReporter reporter;
    return reporter.on_present(presents, now_ms, global(), reloc_policy::soft_max_bytes(),
                               reloc_policy::soft_max_entries());
}

const char* miss_name(Miss m) noexcept {
    switch (m) {
    case Miss::Cold: return "cold";
    case Miss::Resized: return "resized";
    case Miss::Evicted: return "evicted";
    case Miss::Idle: return "idle";
    default: return "?";
    }
}

const char* evict_name(EvictReason e) noexcept {
    switch (e) {
    case EvictReason::SoftEntry: return "soft_entries";
    case EvictReason::SoftBytes: return "soft_bytes";
    case EvictReason::Hard: return "hard";
    case EvictReason::ColdReclaim: return "idle";
    default: return "?";
    }
}

std::string WindowReporter::on_present(uint64_t presents, uint64_t now_ms, const Stats& stats, uint64_t cap_bytes,
                                       uint64_t cap_entries) {
    const Totals cur = stats.totals();
    if (!armed_) {
        armed_ = true;
        start_ms_ = now_ms;
        start_presents_ = presents;
        prev_ = cur;
        return {};
    }
    if (now_ms - start_ms_ < window_ms_) {
        return {};
    }
    const uint64_t n_presents = presents - start_presents_;
    const double per = n_presents != 0 ? 1.0 / static_cast<double>(n_presents) : 0.0;
    const uint64_t hits = cur.hits - prev_.hits;
    const uint64_t misses = cur.miss_total() - prev_.miss_total();
    const uint64_t miss_bytes = cur.miss_upload_bytes - prev_.miss_upload_bytes;
    const uint64_t dirty = cur.dirty_uploads - prev_.dirty_uploads;
    const uint64_t dirty_bytes = cur.dirty_upload_bytes - prev_.dirty_upload_bytes;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "[reloc_homes] presents %llu-%llu (%llu) %.1fs: hits %llu, misses %llu (%.0f/present), miss uploads "
                  "%.1f MB (%.2f MB/present), dirty uploads %llu / %.1f MB (%.2f MB/present); misses by reason:",
                  static_cast<unsigned long long>(start_presents_), static_cast<unsigned long long>(presents),
                  static_cast<unsigned long long>(n_presents), static_cast<double>(now_ms - start_ms_) / 1000.0,
                  static_cast<unsigned long long>(hits), static_cast<unsigned long long>(misses),
                  static_cast<double>(misses) * per, mb(miss_bytes), mb(miss_bytes) * per,
                  static_cast<unsigned long long>(dirty), mb(dirty_bytes), mb(dirty_bytes) * per);
    std::string line = buf;
    for (size_t i = 0; i < cur.misses.size(); ++i) {
        std::snprintf(buf, sizeof(buf), " %s %llu", miss_name(static_cast<Miss>(i)),
                      static_cast<unsigned long long>(cur.misses[i] - prev_.misses[i]));
        line += buf;
    }
    line += "; evictions:";
    for (size_t i = 0; i < cur.evictions.size(); ++i) {
        std::snprintf(buf, sizeof(buf), " %s %llu", evict_name(static_cast<EvictReason>(i)),
                      static_cast<unsigned long long>(cur.evictions[i] - prev_.evictions[i]));
        line += buf;
    }
    std::snprintf(buf, sizeof(buf), "; live %llu / %llu homes, %.1f / %.1f MiB",
                  static_cast<unsigned long long>(stats.live_entries()), static_cast<unsigned long long>(cap_entries),
                  mb(stats.live_bytes()), mb(cap_bytes));
    line += buf;
    start_ms_ = now_ms;
    start_presents_ = presents;
    prev_ = cur;
    return line;
}

}  // namespace playgta6::gpu::reloc_home_stats

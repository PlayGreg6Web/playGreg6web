#include "gpu/ro_pack_reuse.h"

#include <algorithm>
#include <cstdio>

namespace playgta6::gpu::ro_pack {

namespace {

std::atomic<bool> g_reuse_enabled{true};

uint64_t mix(uint64_t h) noexcept {
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33;
    return h;
}

}  // namespace

void set_reuse_enabled(bool enabled) noexcept { g_reuse_enabled.store(enabled, std::memory_order_relaxed); }

bool reuse_enabled() noexcept { return g_reuse_enabled.load(std::memory_order_relaxed); }

uint64_t hash_words(std::span<const uint32_t> words) noexcept {
    uint64_t h = mix(words.size());
    for (const uint32_t w : words) {
        h = mix(h ^ w);
    }
    return h;
}

size_t size_bucket(uint64_t bytes) noexcept {
    if (bytes <= 256u) return 0;
    if (bytes <= (4u << 10)) return 1;
    if (bytes <= (64u << 10)) return 2;
    if (bytes <= (1u << 20)) return 3;
    if (bytes < kDefaultMaxEntryBytes) return 4;
    return 5;
}

bool SetCache::find(std::span<const EntryKey> keys, uint64_t pool_generation, Slice* out) noexcept {
    if (suspended_ || live_ == 0) {
        return false;
    }
    for (Way& w : ways_) {
        if (!w.valid) {
            continue;
        }
        if (w.generation != pool_generation) {
            w.valid = false;
            --live_;
            continue;
        }
        if (w.keys.size() == keys.size() && std::equal(keys.begin(), keys.end(), w.keys.begin())) {
            w.tick = ++tick_;
            *out = w.slice;
            return true;
        }
    }
    return false;
}

void SetCache::remember(std::span<const EntryKey> keys, uint64_t pool_generation, const Slice& slice) {
    if (suspended_ || !slice.valid()) {
        return;
    }
    Way* victim = &ways_[0];
    for (Way& w : ways_) {
        if (!w.valid) {
            victim = &w;
            break;
        }
        if (w.tick < victim->tick) {
            victim = &w;
        }
    }
    if (!victim->valid) {
        ++live_;
    }
    victim->keys.assign(keys.begin(), keys.end());
    victim->slice = slice;
    victim->generation = pool_generation;
    victim->tick = ++tick_;
    victim->valid = true;
}

void SetCache::invalidate() noexcept {
    if (live_ != 0) {
        for (Way& w : ways_) {
            w.valid = false;
        }
        live_ = 0;
        counters().invalidations.fetch_add(1, std::memory_order_relaxed);
    }
}

void SetCache::note_write(uint32_t buffer_id) noexcept {
    if (live_ == 0 || buffer_id == 0) {
        return;
    }
    for (Way& w : ways_) {
        if (!w.valid) {
            continue;
        }
        for (const EntryKey& k : w.keys) {
            if (k.buffer_id == buffer_id && (k.flags & kKeyRootConstants) == 0) {
                w.valid = false;
                --live_;
                counters().invalidations.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
    }
}

void SetCache::set_suspended(bool suspended) noexcept {
    if (suspended) {
        invalidate();
    }
    suspended_ = suspended;
}

bool SetCache::held(const EntryKey& key) const noexcept {
    for (const Way& w : ways_) {
        if (w.valid && std::find(w.keys.begin(), w.keys.end(), key) != w.keys.end()) {
            return true;
        }
    }
    return false;
}

Counters& counters() noexcept {
    static Counters c;
    return c;
}

std::string report_window(uint64_t presents) {
    struct Snapshot {
        uint64_t presents = 0;
        uint64_t v[14] = {};
        uint64_t be[kSizeBuckets] = {};
        uint64_t bb[kSizeBuckets] = {};
    };
    static bool armed = false;
    static Snapshot prev;
    const Counters& c = counters();
    Snapshot now;
    now.presents = presents;
    const std::atomic<uint64_t>* fields[14] = {&c.prepares,     &c.reused,        &c.reusable,   &c.render_splits,
                                               &c.entries,      &c.copies,        &c.bytes,      &c.dup_entries,
                                               &c.recopies,     &c.recopy_bytes,  &c.unsized,    &c.unsized_bytes,
                                               &c.root_constant_entries, &c.invalidations};
    for (size_t i = 0; i < 14; ++i) {
        now.v[i] = fields[i]->load(std::memory_order_relaxed);
    }
    for (size_t i = 0; i < kSizeBuckets; ++i) {
        now.be[i] = c.bucket_entries[i].load(std::memory_order_relaxed);
        now.bb[i] = c.bucket_bytes[i].load(std::memory_order_relaxed);
    }
    if (!armed || presents <= prev.presents) {
        armed = true;
        prev = now;
        return {};
    }
    const double n = static_cast<double>(presents - prev.presents);
    auto per = [&](size_t i) { return static_cast<double>(now.v[i] - prev.v[i]) / n; };
    auto mb = [&](uint64_t a, uint64_t b) { return static_cast<double>(a - b) / n / (1024.0 * 1024.0); };
    char buf[768];
    int len = std::snprintf(
        buf, sizeof(buf),
        "[ro_pack] presents=%llu reuse=%s per_present: sets=%.0f reused=%.0f reusable=%.0f render_splits=%.0f "
        "entries=%.0f copies=%.0f copy_mb=%.1f dup_entries=%.0f recopies=%.0f recopy_mb=%.1f unsized=%.0f "
        "unsized_mb=%.1f root_constants=%.0f invalidations=%.0f buckets(n/mb <=256,<=4k,<=64k,<=1m,<4m,cap):",
        static_cast<unsigned long long>(presents - prev.presents), reuse_enabled() ? "on" : "off", per(0), per(1),
        per(2), per(3), per(4), per(5), mb(now.v[6], prev.v[6]), per(7), per(8), mb(now.v[9], prev.v[9]), per(10),
        mb(now.v[11], prev.v[11]), per(12), per(13));
    for (size_t i = 0; i < kSizeBuckets && len > 0 && static_cast<size_t>(len) < sizeof(buf); ++i) {
        len += std::snprintf(buf + len, sizeof(buf) - static_cast<size_t>(len), " %.0f/%.1f",
                             static_cast<double>(now.be[i] - prev.be[i]) / n, mb(now.bb[i], prev.bb[i]));
    }
    prev = now;
    return std::string(buf);
}

}  // namespace playgta6::gpu::ro_pack

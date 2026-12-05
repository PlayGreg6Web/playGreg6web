#include "gpu/upload_class_stats.h"

#include <atomic>
#include <cstdio>

namespace playgta6::gpu::upload_class {
namespace {

constexpr size_t kReasons = static_cast<size_t>(TexReason::kCount);

struct Counters {
    std::array<std::atomic<uint64_t>, kReasons> tex_passes{};
    std::array<std::atomic<uint64_t>, kReasons> tex_bytes{};
    std::array<std::atomic<uint64_t>, kSizeBuckets> tex_size_passes{};
    std::array<std::atomic<uint64_t>, kSizeBuckets> tex_size_bytes{};
    std::atomic<uint64_t> evict_same_bytes{0};
    std::array<std::atomic<uint64_t>, kAgeBuckets> evict_age_passes{};
    std::atomic<uint64_t> reloc_new{0}, reloc_new_bytes{0};
    std::atomic<uint64_t> reloc_evicted{0}, reloc_evicted_bytes{0};
    std::atomic<uint64_t> reloc_same_bytes{0};
    std::array<std::atomic<uint64_t>, kAgeBuckets> reloc_age{};
    std::atomic<uint64_t> addr_evict_cap{0}, addr_evict_vram{0}, addr_kept{0};
    std::array<std::atomic<uint64_t>, kAgeBuckets> addr_recreate_age{};
};

Counters& counters() {
    static Counters c;
    return c;
}

void add(std::atomic<uint64_t>& a, uint64_t v) { a.fetch_add(v, std::memory_order_relaxed); }

double mb(uint64_t bytes) { return static_cast<double>(bytes) / 1e6; }

}  // namespace

size_t size_bucket(uint64_t bytes) noexcept {
    size_t b = 0;
    for (uint64_t limit = 16u << 10; b + 1 < kSizeBuckets && bytes >= limit; limit <<= 2) {
        ++b;
    }
    return b;
}

size_t age_bucket(uint64_t presents) noexcept {
    constexpr uint64_t kLimits[kAgeBuckets - 1] = {2, 8, 32, 128};
    size_t b = 0;
    while (b < kAgeBuckets - 1 && presents > kLimits[b]) {
        ++b;
    }
    return b;
}

void note_texture(TexReason reason, uint64_t bytes, bool same_content, uint64_t age) noexcept {
    Counters& c = counters();
    const size_t r = static_cast<size_t>(reason) < kReasons ? static_cast<size_t>(reason) : 0u;
    add(c.tex_passes[r], 1);
    add(c.tex_bytes[r], bytes);
    const size_t sb = size_bucket(bytes);
    add(c.tex_size_passes[sb], 1);
    add(c.tex_size_bytes[sb], bytes);
    if (reason == TexReason::AfterEvict) {
        if (same_content) {
            add(c.evict_same_bytes, bytes);
        }
        add(c.evict_age_passes[age_bucket(age)], 1);
    }
}

void note_relocation_miss(uint64_t bytes, bool evicted, bool same_content, uint64_t age) noexcept {
    Counters& c = counters();
    if (!evicted) {
        add(c.reloc_new, 1);
        add(c.reloc_new_bytes, bytes);
        return;
    }
    add(c.reloc_evicted, 1);
    add(c.reloc_evicted_bytes, bytes);
    if (same_content) {
        add(c.reloc_same_bytes, bytes);
    }
    add(c.reloc_age[age_bucket(age)], 1);
}

void note_address_evictions(bool count_cap, uint64_t n) noexcept {
    add(count_cap ? counters().addr_evict_cap : counters().addr_evict_vram, n);
}

void note_address_kept(uint64_t n) noexcept { add(counters().addr_kept, n); }

void note_address_recreate(uint64_t age) noexcept { add(counters().addr_recreate_age[age_bucket(age)], 1); }

Totals snapshot() noexcept {
    const Counters& c = counters();
    Totals t;
    const auto ld = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); };
    for (size_t i = 0; i < kReasons; ++i) {
        t.tex_passes[i] = ld(c.tex_passes[i]);
        t.tex_bytes[i] = ld(c.tex_bytes[i]);
    }
    for (size_t i = 0; i < kSizeBuckets; ++i) {
        t.tex_size_passes[i] = ld(c.tex_size_passes[i]);
        t.tex_size_bytes[i] = ld(c.tex_size_bytes[i]);
    }
    t.evict_same_bytes = ld(c.evict_same_bytes);
    for (size_t i = 0; i < kAgeBuckets; ++i) {
        t.evict_age_passes[i] = ld(c.evict_age_passes[i]);
        t.reloc_age[i] = ld(c.reloc_age[i]);
        t.addr_recreate_age[i] = ld(c.addr_recreate_age[i]);
    }
    t.addr_evict_cap = ld(c.addr_evict_cap);
    t.addr_evict_vram = ld(c.addr_evict_vram);
    t.addr_kept = ld(c.addr_kept);
    t.reloc_new = ld(c.reloc_new);
    t.reloc_new_bytes = ld(c.reloc_new_bytes);
    t.reloc_evicted = ld(c.reloc_evicted);
    t.reloc_evicted_bytes = ld(c.reloc_evicted_bytes);
    t.reloc_same_bytes = ld(c.reloc_same_bytes);
    return t;
}

void reset_for_test() noexcept {
    Counters& c = counters();
    const auto z = [](auto& arr) {
        for (auto& a : arr) {
            a.store(0, std::memory_order_relaxed);
        }
    };
    z(c.tex_passes);
    z(c.tex_bytes);
    z(c.tex_size_passes);
    z(c.tex_size_bytes);
    z(c.evict_age_passes);
    z(c.reloc_age);
    z(c.addr_recreate_age);
    for (auto* a : {&c.evict_same_bytes, &c.reloc_new, &c.reloc_new_bytes, &c.reloc_evicted,
                    &c.reloc_evicted_bytes, &c.reloc_same_bytes, &c.addr_evict_cap, &c.addr_evict_vram,
                    &c.addr_kept}) {
        a->store(0, std::memory_order_relaxed);
    }
}

void EvictedKeyMemo::note_evicted(uint64_t key, uint64_t content_hash, uint64_t present) {
    if (keys_.size() >= kMaxKeys && keys_.find(key) == keys_.end()) {
        keys_.clear();
    }
    keys_[key] = Entry{content_hash, present};
}

bool EvictedKeyMemo::take(uint64_t key, Entry* out) {
    const auto it = keys_.find(key);
    if (it == keys_.end()) {
        return false;
    }
    if (out != nullptr) {
        *out = it->second;
    }
    keys_.erase(it);
    return true;
}

std::string window_line(const Totals& now, const Totals& prev, uint64_t presents) {
    uint64_t tex = 0;
    for (size_t i = 0; i < kReasons; ++i) {
        tex += now.tex_bytes[i] - prev.tex_bytes[i];
    }
    const uint64_t reloc_new = now.reloc_new_bytes - prev.reloc_new_bytes;
    const uint64_t reloc_ev = now.reloc_evicted_bytes - prev.reloc_evicted_bytes;
    if (tex == 0 && reloc_new == 0 && reloc_ev == 0) {
        return {};
    }
    static constexpr const char* kNames[kReasons] = {"initial", "after_evict", "changed", "recreate", "streaming"};
    const double per = presents != 0 ? 1.0 / static_cast<double>(presents) : 0.0;
    std::string out;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "[upload_class] presents=%llu tex_mb_per_present=%.2f",
                  static_cast<unsigned long long>(presents), mb(tex) * per);
    out += buf;
    for (size_t i = 0; i < kReasons; ++i) {
        std::snprintf(buf, sizeof(buf), " %s=%llu/%.1fMB", kNames[i],
                      static_cast<unsigned long long>(now.tex_passes[i] - prev.tex_passes[i]),
                      mb(now.tex_bytes[i] - prev.tex_bytes[i]));
        out += buf;
    }
    std::snprintf(buf, sizeof(buf), " evict_same=%.1fMB evict_age=", mb(now.evict_same_bytes - prev.evict_same_bytes));
    out += buf;
    for (size_t i = 0; i < kAgeBuckets; ++i) {
        std::snprintf(buf, sizeof(buf), "%s%llu", i ? "/" : "",
                      static_cast<unsigned long long>(now.evict_age_passes[i] - prev.evict_age_passes[i]));
        out += buf;
    }
    out += " size=";
    for (size_t i = 0; i < kSizeBuckets; ++i) {
        std::snprintf(buf, sizeof(buf), "%s%llu:%.1fMB", i ? "/" : "",
                      static_cast<unsigned long long>(now.tex_size_passes[i] - prev.tex_size_passes[i]),
                      mb(now.tex_size_bytes[i] - prev.tex_size_bytes[i]));
        out += buf;
    }
    std::snprintf(buf, sizeof(buf), " reloc_miss new=%llu/%.1fMB evicted=%llu/%.1fMB same=%.1fMB age=",
                  static_cast<unsigned long long>(now.reloc_new - prev.reloc_new), mb(reloc_new),
                  static_cast<unsigned long long>(now.reloc_evicted - prev.reloc_evicted), mb(reloc_ev),
                  mb(now.reloc_same_bytes - prev.reloc_same_bytes));
    out += buf;
    for (size_t i = 0; i < kAgeBuckets; ++i) {
        std::snprintf(buf, sizeof(buf), "%s%llu", i ? "/" : "",
                      static_cast<unsigned long long>(now.reloc_age[i] - prev.reloc_age[i]));
        out += buf;
    }
    std::snprintf(buf, sizeof(buf), " addr_evict cap=%llu vram=%llu kept=%llu recreate_age=",
                  static_cast<unsigned long long>(now.addr_evict_cap - prev.addr_evict_cap),
                  static_cast<unsigned long long>(now.addr_evict_vram - prev.addr_evict_vram),
                  static_cast<unsigned long long>(now.addr_kept - prev.addr_kept));
    out += buf;
    for (size_t i = 0; i < kAgeBuckets; ++i) {
        std::snprintf(buf, sizeof(buf), "%s%llu", i ? "/" : "",
                      static_cast<unsigned long long>(now.addr_recreate_age[i] - prev.addr_recreate_age[i]));
        out += buf;
    }
    return out;
}

}  // namespace playgta6::gpu::upload_class

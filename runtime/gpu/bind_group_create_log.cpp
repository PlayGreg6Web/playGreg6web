#include "gpu/bind_group_create_log.h"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::bind_group_create_log {

namespace detail {
std::atomic<bool> g_enabled{false};
}

namespace {

// Content hashes remembered; the set restarts when full (a re-create older than that is missed).
constexpr size_t kMaxContentHashes = size_t{1} << 18;

struct State {
    std::mutex mutex;
    LogFn log;
    uint32_t window_ms = 10000;
    std::chrono::steady_clock::time_point start{};
    std::chrono::steady_clock::time_point last_line{};
    std::unordered_set<uint64_t> content;
    std::unordered_set<uint64_t> offsetless;
    std::unordered_set<uint64_t> rangeless;
    std::unordered_set<uint64_t> aligned;
    Stats stats;
    Stats at_last_line;
    std::vector<std::pair<std::string, uint64_t>> totals_at_last_line;
};

State& state() {
    static State s;
    return s;
}

}  // namespace

const char* diff_name(uint32_t bit_index) noexcept {
    static constexpr const char* kNames[kDiffBits] = {
        "first", "same", "count", "buffer_offset", "buffer_id", "texture", "view",
        "sampler", "null_toggle", "src_root", "src_table", "src_heap", "src_other",
        "buffer_size", "buffers_only", "buffers_only_relocated",
    };
    return bit_index < kDiffBits ? kNames[bit_index] : "?";
}

uint32_t diff_entries(bool first, std::span<const GpuBindGroupEntry2> prev, std::span<const GpuBindGroupEntry2> cur,
                      std::span<const Source> sources) {
    if (first) {
        return kFirst;
    }
    if (prev.size() != cur.size()) {
        return kCount;
    }
    uint32_t diff = 0;
    bool all_relocated = true;
    for (size_t i = 0; i < cur.size(); ++i) {
        const GpuBindGroupEntry2& p = prev[i];
        const GpuBindGroupEntry2& c = cur[i];
        uint32_t d = 0;
        if (p.binding != c.binding || p.resource_type != c.resource_type || p.array_index != c.array_index) {
            d = kCount;
        } else if ((p.resource_id == 0) != (c.resource_id == 0)) {
            d = kNullToggle;
        } else if (c.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer)) {
            d = (p.resource_id != c.resource_id ? kBufferId : p.size != c.size ? kBufferSize : 0u) |
                (p.offset != c.offset ? kBufferOffset : 0u);
        } else if (c.resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView)) {
            d = p.resource_id != c.resource_id ? kTexture
                : std::memcmp(&p.view, &c.view, sizeof(p.view)) != 0 ? kView
                                                                      : 0u;
        } else if (p.resource_id != c.resource_id) {
            d = kSampler;
        }
        if (d == 0) {
            continue;
        }
        const uint8_t raw = i < sources.size() ? static_cast<uint8_t>(sources[i]) : 0u;
        const auto src = static_cast<Source>(raw & 0x7fu);
        all_relocated = all_relocated && (raw & static_cast<uint8_t>(Source::kRelocated)) != 0;
        d |= src == Source::Root ? kSrcRoot : src == Source::Table ? kSrcTable : src == Source::Heap ? kSrcHeap : kSrcOther;
        diff |= d;
    }
    if (diff == 0) {
        return kSame;
    }
    if ((diff & (kCount | kTexture | kView | kSampler | kNullToggle)) == 0) {
        diff |= kBuffersOnly | (all_relocated ? kBuffersOnlyRelocated : 0u);
    }
    return diff;
}

const char* refresh_class_name(uint32_t index) noexcept {
    static constexpr const char* kNames[kRefreshClasses] = {"first", "same", "cbv_only", "tex_sampler", "storage",
                                                            "mixed"};
    return index < kRefreshClasses ? kNames[index] : "?";
}

RefreshClass classify_refresh(bool first, std::span<const GpuBindGroupEntry2> prev,
                              std::span<const GpuBindGroupEntry2> cur,
                              std::span<const GpuBindGroupLayoutEntry> layout) noexcept {
    if (first) {
        return RefreshClass::First;
    }
    if (prev.size() != cur.size()) {
        return RefreshClass::Mixed;
    }
    bool cbv = false, tex = false, storage = false;
    for (size_t i = 0; i < cur.size(); ++i) {
        const GpuBindGroupEntry2& p = prev[i];
        const GpuBindGroupEntry2& c = cur[i];
        if (p.binding != c.binding || p.resource_type != c.resource_type || p.array_index != c.array_index) {
            return RefreshClass::Mixed;
        }
        if (c.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer)) {
            if (p.resource_id == c.resource_id && p.offset == c.offset && p.size == c.size) {
                continue;
            }
            const bool uniform =
                i < layout.size() && layout[i].binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform);
            (uniform ? cbv : storage) = true;
        } else if (p.resource_id != c.resource_id ||
                   (c.resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView) &&
                    std::memcmp(&p.view, &c.view, sizeof(p.view)) != 0)) {
            tex = true;
        }
    }
    const uint32_t kinds = (cbv ? 1u : 0u) + (tex ? 1u : 0u) + (storage ? 1u : 0u);
    if (kinds == 0) {
        return RefreshClass::Same;
    }
    if (kinds > 1) {
        return RefreshClass::Mixed;
    }
    return cbv ? RefreshClass::CbvOnly : tex ? RefreshClass::TexSampler : RefreshClass::Storage;
}

void note_refresh(RefreshClass c, bool created) {
    if (!enabled()) {
        return;
    }
    State& s = state();
    std::lock_guard lock(s.mutex);
    const auto i = static_cast<size_t>(c);
    ++s.stats.refreshes[i];
    s.stats.refresh_creates[i] += created ? 1u : 0u;
}

void note_layout(uint32_t cbvs, uint32_t root_constants) {
    if (!enabled()) {
        return;
    }
    State& s = state();
    std::lock_guard lock(s.mutex);
    const uint32_t need = cbvs + root_constants;
    ++s.stats.layouts;
    s.stats.layouts_le8 += need <= kMaxDynamicUniformBuffers ? 1u : 0u;
    ++s.stats.layout_buckets[need == 0 ? 0 : need <= 4 ? 1 : need <= 8 ? 2 : need <= 12 ? 3 : 4];
    s.stats.layout_max = need > s.stats.layout_max ? need : s.stats.layout_max;
}

void enable(LogFn log, uint32_t window_ms) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    s.log = std::move(log);
    s.window_ms = window_ms == 0 ? 1 : window_ms;
    s.start = s.last_line = std::chrono::steady_clock::now();
    s.content.clear();
    s.offsetless.clear();
    s.rangeless.clear();
    s.aligned.clear();
    s.stats = {};
    s.at_last_line = {};
    s.totals_at_last_line.clear();
    detail::g_enabled.store(true, std::memory_order_relaxed);
}

void disable() {
    detail::g_enabled.store(false, std::memory_order_relaxed);
    State& s = state();
    std::lock_guard lock(s.mutex);
    s.log = nullptr;
    s.content.clear();
    s.offsetless.clear();
    s.rangeless.clear();
    s.aligned.clear();
}

namespace {

// True when `hash` was inserted before (the set restarts when full).
bool seen_before(std::unordered_set<uint64_t>& set, uint64_t hash) {
    if (set.size() >= kMaxContentHashes) {
        set.clear();
    }
    return !set.insert(hash).second;
}

}  // namespace

uint64_t aligned_offsetless_hash(std::span<const GpuBindGroupEntry2> entries, uint64_t seed) noexcept {
    uint64_t h = 0xcbf29ce484222325ull ^ seed ^ entries.size();
    uint32_t dynamic = 0;
    for (GpuBindGroupEntry2 z : entries) {
        if (z.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer) &&
            z.offset % kDynamicOffsetAlignment == 0 && dynamic < kMaxDynamicBufferEntries) {
            z.offset = 0;
            ++dynamic;
        }
        const auto* bytes = reinterpret_cast<const unsigned char*>(&z);
        for (size_t i = 0; i < sizeof(z); ++i) {
            h = (h ^ bytes[i]) * 0x100000001b3ull;
        }
    }
    return h | 1u;
}

void note_create(uint32_t diff, uint64_t content_hash, uint64_t offsetless_hash, uint64_t rangeless_hash,
                 uint64_t aligned_hash) {
    if (!enabled()) {
        return;
    }
    State& s = state();
    std::lock_guard lock(s.mutex);
    ++s.stats.creates;
    for (uint32_t b = 0; b < kDiffBits; ++b) {
        s.stats.by_bit[b] += (diff >> b) & 1u;
    }
    s.stats.content_seen_before += seen_before(s.content, content_hash) ? 1u : 0u;
    if (offsetless_hash != 0) {
        s.stats.offsetless_seen_before += seen_before(s.offsetless, offsetless_hash) ? 1u : 0u;
    }
    if (rangeless_hash != 0) {
        s.stats.rangeless_seen_before += seen_before(s.rangeless, rangeless_hash) ? 1u : 0u;
    }
    if (aligned_hash != 0) {
        s.stats.aligned_offsetless_seen_before += seen_before(s.aligned, aligned_hash) ? 1u : 0u;
    }
}

bool maybe_log(std::span<const std::pair<const char*, uint64_t>> totals, bool force) {
    if (!enabled()) {
        return false;
    }
    State& s = state();
    std::lock_guard lock(s.mutex);
    const auto now = std::chrono::steady_clock::now();
    if (!force && now - s.last_line < std::chrono::milliseconds(s.window_ms)) {
        return false;
    }
    const Stats& a = s.at_last_line;
    const Stats& b = s.stats;
    char num[48];
    std::string line = "[bg_create] {\"t_s\": ";
    std::snprintf(num, sizeof(num), "%.1f", std::chrono::duration<double>(now - s.start).count());
    line += num;
    std::snprintf(num, sizeof(num), ", \"window_s\": %.1f",
                  std::chrono::duration<double>(now - s.last_line).count());
    line += num;
    std::snprintf(num, sizeof(num), ", \"creates\": %" PRIu64, b.creates - a.creates);
    line += num;
    std::snprintf(num, sizeof(num), ", \"content_seen_before\": %" PRIu64,
                  b.content_seen_before - a.content_seen_before);
    line += num;
    std::snprintf(num, sizeof(num), ", \"offsetless_seen_before\": %" PRIu64,
                  b.offsetless_seen_before - a.offsetless_seen_before);
    line += num;
    std::snprintf(num, sizeof(num), ", \"rangeless_seen_before\": %" PRIu64,
                  b.rangeless_seen_before - a.rangeless_seen_before);
    line += num;
    std::snprintf(num, sizeof(num), ", \"aligned_offsetless_seen_before\": %" PRIu64,
                  b.aligned_offsetless_seen_before - a.aligned_offsetless_seen_before);
    line += num;
    line += ", \"diff\": {";
    for (uint32_t i = 0; i < kDiffBits; ++i) {
        std::snprintf(num, sizeof(num), "%s\"%s\": %" PRIu64, i == 0 ? "" : ", ", diff_name(i),
                      b.by_bit[i] - a.by_bit[i]);
        line += num;
    }
    line += "}, \"totals\": {";
    for (size_t i = 0; i < totals.size(); ++i) {
        uint64_t prev = 0;
        for (const auto& [name, value] : s.totals_at_last_line) {
            if (name == totals[i].first) {
                prev = value;
                break;
            }
        }
        line += i == 0 ? "\"" : ", \"";
        line += totals[i].first;
        std::snprintf(num, sizeof(num), "\": %" PRIu64, totals[i].second - prev);
        line += num;
    }
    line += "}}";
    s.totals_at_last_line.clear();
    for (const auto& [name, value] : totals) {
        s.totals_at_last_line.emplace_back(name, value);
    }
    // The refresh classes of the window (what a dynamic-offset CBV group would absorb), and the layouts'
    // dynamic uniform needs seen so far (cumulative: a layout is counted once).
    std::string cls = "[bg_refresh_class] {\"t_s\": ";
    std::snprintf(num, sizeof(num), "%.1f", std::chrono::duration<double>(now - s.start).count());
    cls += num;
    uint64_t refreshes = 0, created = 0;
    for (uint32_t i = 0; i < kRefreshClasses; ++i) {
        refreshes += b.refreshes[i] - a.refreshes[i];
        created += b.refresh_creates[i] - a.refresh_creates[i];
    }
    std::snprintf(num, sizeof(num), ", \"refreshes\": %" PRIu64 ", \"created\": %" PRIu64, refreshes, created);
    cls += num;
    const std::pair<const char*, const uint64_t(Stats::*)[kRefreshClasses]> groups[] = {
        {"class", &Stats::refreshes}, {"class_created", &Stats::refresh_creates}};
    for (const auto& [key, src] : groups) {
        cls += ", \"";
        cls += key;
        cls += "\": {";
        for (uint32_t i = 0; i < kRefreshClasses; ++i) {
            std::snprintf(num, sizeof(num), "%s\"%s\": %" PRIu64, i == 0 ? "" : ", ", refresh_class_name(i),
                          (b.*src)[i] - (a.*src)[i]);
            cls += num;
        }
        cls += "}";
    }
    char layouts_num[160];
    std::snprintf(layouts_num, sizeof(layouts_num),
                  ", \"layouts\": %" PRIu64 ", \"layouts_le8\": %" PRIu64 ", \"layouts_gt8\": %" PRIu64
                  ", \"layout_need_max\": %u, \"layout_need\": {",
                  b.layouts, b.layouts_le8, b.layouts - b.layouts_le8, b.layout_max);
    cls += layouts_num;
    static constexpr const char* kBuckets[5] = {"0", "1-4", "5-8", "9-12", "13+"};
    for (uint32_t i = 0; i < 5; ++i) {
        std::snprintf(num, sizeof(num), "%s\"%s\": %" PRIu64, i == 0 ? "" : ", ", kBuckets[i], b.layout_buckets[i]);
        cls += num;
    }
    cls += "}}";
    s.at_last_line = s.stats;
    s.last_line = now;
    ++s.stats.lines;
    if (s.log) {
        s.log(line);
        s.log(cls);
    }
    return true;
}

Stats stats() {
    State& s = state();
    std::lock_guard lock(s.mutex);
    return s.stats;
}

}  // namespace playgta6::gpu::bind_group_create_log

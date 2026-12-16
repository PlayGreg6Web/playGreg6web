#include "gpu/indirect_dispatch_split.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace playgta6::gpu::indirect_split {

namespace {

std::atomic<int> g_override{-1};
std::atomic<uint32_t> g_published[kStatsWords] = {};
std::atomic<uint64_t> g_readbacks{0};
std::atomic<uint64_t> g_split_executions{0};
std::atomic<uint64_t> g_split_dispatches{0};
std::atomic<bool> g_has_oversize_shaders{false};
std::atomic<uint64_t> g_discovery_epoch{0};

struct ShaderRegistry {
    std::mutex mu;
    std::unordered_map<uint64_t, uint32_t> hash_to_tag;
    std::vector<uint64_t> tag_to_hash{0ull};  // 1-based tags
    std::unordered_map<uint64_t, uint32_t> oversize_max_x;
};

ShaderRegistry& shader_registry() {
    static ShaderRegistry reg;
    return reg;
}

bool env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("PG6_INDIRECT_SPLIT");
        if (v == nullptr || v[0] == '\0') return true;  // selective per-shader splitting on by default
        return std::strcmp(v, "0") != 0;
    }();
    return on;
}

bool env_force_all() {
    static const bool all = [] {
        const char* v = std::getenv("PG6_INDIRECT_SPLIT");
        return v != nullptr && (std::strcmp(v, "all") == 0 || std::strcmp(v, "2") == 0);
    }();
    return all;
}

}  // namespace

uint32_t register_shader(uint64_t shader_hash) {
    if (shader_hash == 0) return 0u;
    ShaderRegistry& reg = shader_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const auto it = reg.hash_to_tag.find(shader_hash);
    if (it != reg.hash_to_tag.end()) return it->second;
    if (reg.tag_to_hash.size() >= 0xFFFFFFu) return 0u;
    const uint32_t tag = static_cast<uint32_t>(reg.tag_to_hash.size());
    reg.tag_to_hash.push_back(shader_hash);
    reg.hash_to_tag.emplace(shader_hash, tag);
    g_discovery_epoch.fetch_add(1, std::memory_order_release);
    return tag;
}

void note_observed_oversize(uint64_t shader_hash, uint32_t max_x) {
    if (shader_hash == 0u || max_x <= kMaxDim || max_x > kMaxBogusDim) return;
    register_shader(shader_hash);
    ShaderRegistry& reg = shader_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    uint32_t& prev = reg.oversize_max_x[shader_hash];
    if (max_x > prev) prev = max_x;
    g_has_oversize_shaders.store(true, std::memory_order_release);
}

uint32_t pack_dispatch_index_limit(uint64_t shader_hash, uint32_t split_slots) {
    const uint32_t tag = register_shader(shader_hash);
    return (tag << 8u) | (split_slots & 0xFFu);
}

uint32_t shader_observed_max_x(uint64_t shader_hash) {
    if (shader_hash == 0 || !g_has_oversize_shaders.load(std::memory_order_acquire)) return 0u;
    ShaderRegistry& reg = shader_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const auto it = reg.oversize_max_x.find(shader_hash);
    return it != reg.oversize_max_x.end() ? it->second : 0u;
}

bool shader_seen_oversize(uint64_t shader_hash) {
    return shader_observed_max_x(shader_hash) > 0u;
}

bool enabled() {
    const int o = g_override.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env_enabled();
}

bool force_all() {
    const int o = g_override.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env_force_all();
}

void set_enabled_for_testing(int value) { g_override.store(value, std::memory_order_relaxed); }

uint32_t slots_for_shader(uint64_t shader_hash, uint32_t count, uint32_t window_bytes) {
    if (!enabled()) return 0u;
    const uint32_t fit = slots_for(count, window_bytes);
    if (fit == 0u) return 0u;
    if (force_all()) return fit;
    const uint32_t max_x = shader_observed_max_x(shader_hash);
    if (max_x <= kMaxDim || max_x > kMaxBogusDim) return 0u;
    const uint32_t clamped_x = std::min(max_x, kMaxSplitGroups);
    const uint32_t needed = (clamped_x + kMaxDim - 1u) / kMaxDim;
    const uint32_t with_headroom = std::max<uint32_t>(needed * 2u, 4u);
    return std::min(fit, std::max<uint32_t>(with_headroom, 2u));
}

Plan plan(uint32_t rx, uint32_t ry, uint32_t rz, uint32_t slots, Slot* out) {
    // Mirrors split_dispatch / note_dispatch in state_bridge indirect_clamp_wgsl.
    slots = std::max(slots, 1u);
    Plan p;
    const bool bogus = rx > kMaxBogusDim || ry > kMaxBogusDim || rz > kMaxBogusDim;
    const uint32_t y = std::min(ry, kMaxDim);
    const uint32_t z = std::min(rz, kMaxDim);
    uint32_t x = bogus ? std::min(rx, kMaxDim) : std::min(rx, slots * kMaxDim);
    if (y != 0 && z != 0 && x > kMaxSplitGroups / (y * z)) {
        x = std::max(kMaxSplitGroups / (y * z), 1u);
    }
    p.grid_x = x;
    p.grid_y = y;
    p.grid_z = z;
    p.oversize = rx > kMaxDim || ry > kMaxDim || rz > kMaxDim;
    p.dropped = rx != 0 && ry != 0 && rz != 0 && (x < rx || y < ry || z < rz);
    p.split = x > kMaxDim && y != 0 && z != 0;
    for (uint32_t k = 0; k < slots; ++k) {
        const uint32_t b = k * kMaxDim;
        Slot& s = out[k];
        s.x = b < x ? std::min(x - b, kMaxDim) : 0u;
        s.y = y;
        s.z = z;
        s.base_x = b;
        s.grid_x = x;
        s.grid_y = y;
        s.grid_z = z;
    }
    return p;
}

bool OversizeReadback::poll_and_ready() {
    if (issued_ != consumed_) {
        if (done_.load(std::memory_order_acquire) < issued_) {
            return false;  // one in flight: never queue a second
        }
        consumed_ = issued_;
        for (uint32_t i = 0; i < kStatsWords; ++i) {
            g_published[i].store(words_[i], std::memory_order_relaxed);
        }
        {
            ShaderRegistry& reg = shader_registry();
            std::lock_guard<std::mutex> lock(reg.mu);
            bool any_new = false;
            for (uint32_t s = 0; s < kMaxTrackedShaders; ++s) {
                const uint32_t tag = words_[4u + s * 2u];
                const uint32_t max_x = words_[4u + s * 2u + 1u];
                if (tag == 0u || tag >= reg.tag_to_hash.size()) continue;
                const uint64_t hash = reg.tag_to_hash[tag];
                uint32_t& prev = reg.oversize_max_x[hash];
                if (max_x > prev) prev = max_x;
                any_new = true;
            }
            if (any_new) {
                g_has_oversize_shaders.store(true, std::memory_order_release);
            }
        }
        if (adaptive_) {
            const uint32_t cur_oversize = words_[0];
            const uint32_t cur_dropped = words_[2];
            discovery_active_ = cur_dropped > last_dropped_seen_ || cur_oversize > last_oversize_seen_;
            last_oversize_seen_ = cur_oversize;
            last_dropped_seen_ = cur_dropped;
            settled_discovery_epoch_ = issued_discovery_epoch_;
        }
        g_readbacks.fetch_add(1, std::memory_order_relaxed);
    }
    const bool fast_discovery =
        adaptive_ && (discovery_active_ || g_discovery_epoch.load(std::memory_order_acquire) != settled_discovery_epoch_);
    const uint32_t eff_interval = fast_discovery ? std::min(interval_, kDiscoveryReadbackInterval) : interval_;
    return ++since_ >= eff_interval || issued_ == 0;
}

uint32_t OversizeReadback::issue(uint64_t* dst_addr, uint64_t* done_addr) {
    since_ = 0;
    if (adaptive_) {
        issued_discovery_epoch_ = g_discovery_epoch.load(std::memory_order_acquire);
    }
    *dst_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(words_.get()));
    *done_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&done_));
    return ++issued_;
}

void OversizeReadback::reset_for_testing() noexcept {
    std::memset(words_.get(), 0, kStatsWords * sizeof(uint32_t));
    done_.store(0, std::memory_order_relaxed);
    issued_ = 0;
    consumed_ = 0;
    since_ = 0;
    discovery_active_ = false;
    issued_discovery_epoch_ = 0;
    settled_discovery_epoch_ = 0;
    last_oversize_seen_ = 0;
    last_dropped_seen_ = 0;
}

OversizeReadback& readback() {
    static OversizeReadback r(kDefaultReadbackInterval, /*adaptive=*/true);
    return r;
}

void note_split_execution(uint32_t dispatches) {
    g_split_executions.fetch_add(1, std::memory_order_relaxed);
    g_split_dispatches.fetch_add(dispatches, std::memory_order_relaxed);
}

std::string report_json() {
    char b[384];
    const int n = std::snprintf(
        b, sizeof b,
        "{\"oversize_commands\":%u,\"max_x\":%u,\"dropped_commands\":%u,\"split_commands\":%u,"
        "\"readbacks\":%" PRIu64 ",\"split_enabled\":%s,\"split_executions\":%" PRIu64
        ",\"split_dispatches\":%" PRIu64 ",\"oversize_shaders\":[",
        g_published[0].load(std::memory_order_relaxed), g_published[1].load(std::memory_order_relaxed),
        g_published[2].load(std::memory_order_relaxed), g_published[3].load(std::memory_order_relaxed),
        g_readbacks.load(std::memory_order_relaxed), enabled() ? "true" : "false",
        g_split_executions.load(std::memory_order_relaxed), g_split_dispatches.load(std::memory_order_relaxed));
    if (n <= 0) return std::string("{}");
    std::string out(b, static_cast<size_t>(std::min<int>(n, sizeof b - 1)));
    std::vector<std::pair<uint64_t, uint32_t>> entries;
    {
        ShaderRegistry& reg = shader_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        entries.assign(reg.oversize_max_x.begin(), reg.oversize_max_x.end());
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& c) {
        return a.second != c.second ? a.second > c.second : a.first < c.first;
    });
    for (size_t i = 0; i < entries.size(); ++i) {
        char e[96];
        const int en = std::snprintf(e, sizeof e, "%s{\"hash\":\"0x%016" PRIx64 "\",\"max_x\":%u}",
                                     i == 0 ? "" : ",", entries[i].first, entries[i].second);
        if (en > 0) out.append(e, static_cast<size_t>(std::min<int>(en, sizeof e - 1)));
    }
    out.append("]}");
    return out;
}

void reset_for_testing() {
    for (auto& w : g_published) w.store(0, std::memory_order_relaxed);
    g_readbacks.store(0, std::memory_order_relaxed);
    g_split_executions.store(0, std::memory_order_relaxed);
    g_split_dispatches.store(0, std::memory_order_relaxed);
    g_has_oversize_shaders.store(false, std::memory_order_release);
    g_discovery_epoch.store(0, std::memory_order_release);
    readback().reset_for_testing();
    ShaderRegistry& reg = shader_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    reg.hash_to_tag.clear();
    reg.tag_to_hash.assign(1u, 0ull);
    reg.oversize_max_x.clear();
}

}  // namespace playgta6::gpu::indirect_split

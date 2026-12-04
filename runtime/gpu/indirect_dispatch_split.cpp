#include "gpu/indirect_dispatch_split.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace playgta6::gpu::indirect_split {

namespace {

std::atomic<int> g_override{-1};
std::atomic<uint32_t> g_published[kStatsWords] = {};
std::atomic<uint64_t> g_readbacks{0};
std::atomic<uint64_t> g_split_executions{0};
std::atomic<uint64_t> g_split_dispatches{0};
// A readback ends the open pass on the browser path: issue one per this many dispatch executions.
constexpr uint32_t kReadbackInterval = 256;

bool env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("PG6_INDIRECT_SPLIT");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}

}  // namespace

bool enabled() {
    const int o = g_override.load(std::memory_order_relaxed);
    return o >= 0 ? o != 0 : env_enabled();
}

void set_enabled_for_testing(int value) { g_override.store(value, std::memory_order_relaxed); }

Plan plan(uint32_t rx, uint32_t ry, uint32_t rz, uint32_t slots, Slot* out) {
    // Mirrors split_dispatch / note_dispatch in state_bridge indirect_clamp_wgsl.
    slots = std::max(slots, 1u);
    Plan p;
    const uint32_t y = std::min(ry, kMaxDim);
    const uint32_t z = std::min(rz, kMaxDim);
    uint32_t x = std::min(rx, slots * kMaxDim);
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
        g_readbacks.fetch_add(1, std::memory_order_relaxed);
    }
    return ++since_ >= kReadbackInterval || issued_ == 0;
}

uint32_t OversizeReadback::issue(uint64_t* dst_addr, uint64_t* done_addr) {
    since_ = 0;
    *dst_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(words_.get()));
    *done_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&done_));
    return ++issued_;
}

OversizeReadback& readback() {
    static OversizeReadback r;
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
        ",\"split_dispatches\":%" PRIu64 "}",
        g_published[0].load(std::memory_order_relaxed), g_published[1].load(std::memory_order_relaxed),
        g_published[2].load(std::memory_order_relaxed), g_published[3].load(std::memory_order_relaxed),
        g_readbacks.load(std::memory_order_relaxed), enabled() ? "true" : "false",
        g_split_executions.load(std::memory_order_relaxed), g_split_dispatches.load(std::memory_order_relaxed));
    return n > 0 ? std::string(b, static_cast<size_t>(std::min<int>(n, sizeof b - 1))) : std::string("{}");
}

void reset_for_testing() {
    for (auto& w : g_published) w.store(0, std::memory_order_relaxed);
    g_readbacks.store(0, std::memory_order_relaxed);
    g_split_executions.store(0, std::memory_order_relaxed);
    g_split_dispatches.store(0, std::memory_order_relaxed);
}

}  // namespace playgta6::gpu::indirect_split

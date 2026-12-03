#pragma once

// Cached dummy render target for D3D12 UAV-only draws (0 RTV, 0 DSV).
//
// WebGPU requires every GPURenderPassEncoder to have at least one color or depth attachment.
// D3D12 allows graphics draws with OMSetRenderTargets(0, nullptr, false, nullptr) where the
// pipeline writes exclusively through UAV storage buffers/textures (e.g. 3D box/volume culling
// or voxelization passes). pso_cache.cpp already sets color target write_mask = 0 and
// blend_enabled = 0 when the PSO declares no written color targets (t.num_render_targets == 0).
//
// This module caches lightweight R8Unorm (1 byte/pixel, core WebGPU ColorRenderable|Blendable|
// Multisample, zero feature requirements) dummy textures + interned view IDs keyed by
// (width, height) in a bounded LRU so UAV-only draws execute with LoadOp::Clear / StoreOp::Discard
// and zero per-draw texture allocation or WebGPU validation errors.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/pso_cache.h"

namespace playgta6::gpu::uav_draw_target {

// Exact format pair shared by the dummy texture, view, RenderTargetViewInfo, and PSO variant:
// DxgiFormat::R8_UNORM maps via pso::map_texture_format(..., RenderTarget) -> WgpuTextureFormat::R8Unorm.
inline constexpr pso::DxgiFormat kDummyDxgiFormat = pso::DxgiFormat::R8_UNORM;
inline constexpr pso::WgpuTextureFormat kDummyWgpuFormat = pso::WgpuTextureFormat::R8Unorm;
inline constexpr uint32_t kDefaultDummyWidth = 1280u;
inline constexpr uint32_t kDefaultDummyHeight = 720u;
inline constexpr uint32_t kMaxDummyDimension = 4096u;
inline constexpr size_t kDefaultMaxCachedTargets = 16u;

struct Extent {
    uint32_t width = kDefaultDummyWidth;
    uint32_t height = kDefaultDummyHeight;
    bool operator==(const Extent&) const = default;
};

struct Target {
    uint32_t texture_id = 0;
    uint32_t view_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t epoch = 0;  // Cache epoch at acquisition; bumps on eviction or reset.
};

struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t resets = 0;
    size_t live = 0;
};

// Computes dummy attachment dimensions from the active viewport so x+width <= W and y+height <= H
// strictly hold in WebGPU (clamped to [1, min(4096, max_texture_dimension_2d)]). Falls back to
// 1280x720 (clamped) when no valid positive viewport is set.
inline Extent compute_extent(const pso::D3D12Viewport* viewport,
                             uint32_t max_texture_dimension_2d = kMaxDummyDimension) noexcept {
    const uint32_t cap = std::clamp(max_texture_dimension_2d, 1u, kMaxDummyDimension);
    if (viewport == nullptr || !std::isfinite(viewport->Width) || !std::isfinite(viewport->Height) ||
        viewport->Width <= 0.0f || viewport->Height <= 0.0f) {
        return Extent{std::min(kDefaultDummyWidth, cap), std::min(kDefaultDummyHeight, cap)};
    }
    const float ox = std::isfinite(viewport->TopLeftX) ? std::max(0.0f, viewport->TopLeftX) : 0.0f;
    const float oy = std::isfinite(viewport->TopLeftY) ? std::max(0.0f, viewport->TopLeftY) : 0.0f;
    const float cap_f = static_cast<float>(cap);
    const float wf = std::clamp(std::ceil(ox + viewport->Width), 1.0f, cap_f);
    const float hf = std::clamp(std::ceil(oy + viewport->Height), 1.0f, cap_f);
    return Extent{static_cast<uint32_t>(wf), static_cast<uint32_t>(hf)};
}

// True when the PSO declares at least one non-UNKNOWN RTV slot written by the pixel shader.
// When false (NumRenderTargets == 0, all RTVFormats UNKNOWN, null PS, or ps_output_mask == 0),
// pso_cache.cpp guarantees color_targets[0].write_mask = 0 and blend_enabled = 0.
inline bool pso_needs_color_target(const pso::GraphicsPsoTranslation& t) noexcept {
    const uint32_t n = std::min(t.num_render_targets, pso::kMaxColorTargets);
    for (uint32_t i = 0; i < n; ++i) {
        if (t.rtv_formats[i] != pso::DxgiFormat::UNKNOWN && (t.ps_output_mask & (1u << i)) != 0) {
            return true;
        }
    }
    return false;
}

inline GpuCreateTexture2Payload make_create_texture_payload(uint32_t texture_id,
                                                            uint32_t width,
                                                            uint32_t height) noexcept {
    GpuCreateTexture2Payload p{};
    p.id = texture_id;
    p.width = std::max(width, 1u);
    p.height = std::max(height, 1u);
    p.depth_or_layers = 1u;
    p.mip_levels = 1u;
    p.sample_count = 1u;
    p.usage_flags = GpuTextureUsage::RenderAttachment;
    p.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
    p.format = static_cast<uint8_t>(kDummyWgpuFormat);
    return p;
}

inline GpuTextureViewDesc make_view_desc() noexcept {
    GpuTextureViewDesc v{};
    v.format = static_cast<uint8_t>(kDummyWgpuFormat);
    v.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    v.base_mip_level = 0u;
    v.mip_level_count = 1u;
    v.base_array_layer = 0u;
    v.array_layer_count = 1u;
    v.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
    return v;
}

inline pso::RenderTargetViewInfo make_rtv_info(uint32_t view_id,
                                               uint32_t width,
                                               uint32_t height) noexcept {
    pso::RenderTargetViewInfo info{};
    info.view_id = view_id;
    info.format = kDummyDxgiFormat;
    info.width = width;
    info.height = height;
    info.sample_count = 1u;
    return info;
}

// Thread-safe bounded LRU cache of dummy (texture_id, view_id) pairs keyed by (width, height).
// Read-mostly hit path takes only a shared_lock and performs zero heap allocations.
class Cache {
public:
    explicit Cache(size_t max_entries = kDefaultMaxCachedTargets)
        : capacity_(std::max<size_t>(max_entries, 1u)),
          slots_(std::make_unique<Slot[]>(capacity_)) {}

    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    size_t capacity() const noexcept { return capacity_; }
    uint64_t epoch() const noexcept { return epoch_.load(std::memory_order_acquire); }

    // Finds or creates a dummy target for (width, height).
    // `create_fn(uint32_t w, uint32_t h)` returns {texture_id, view_id}; {0, 0} aborts insert.
    // `evict_fn(uint32_t evicted_texture_id)` is invoked OUTSIDE the internal lock on LRU eviction.
    template <typename CreateFn, typename EvictFn>
    Target acquire(uint32_t width, uint32_t height, CreateFn&& create_fn, EvictFn&& evict_fn) {
        const uint32_t w = std::clamp(width, 1u, kMaxDummyDimension);
        const uint32_t h = std::clamp(height, 1u, kMaxDummyDimension);
        {
            std::shared_lock read_lock(mutex_);
            for (size_t i = 0; i < capacity_; ++i) {
                const Slot& s = slots_[i];
                if (s.occupied && s.width == w && s.height == h) {
                    const uint64_t now = tick_.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    s.last_used.store(now, std::memory_order_relaxed);
                    hits_.fetch_add(1u, std::memory_order_relaxed);
                    return Target{s.texture_id, s.view_id, s.width, s.height,
                                  epoch_.load(std::memory_order_acquire)};
                }
            }
        }

        uint32_t evicted_texture_id = 0;
        Target result{};
        {
            std::unique_lock write_lock(mutex_);
            // Double-check after upgrading to exclusive lock.
            for (size_t i = 0; i < capacity_; ++i) {
                Slot& s = slots_[i];
                if (s.occupied && s.width == w && s.height == h) {
                    const uint64_t now = tick_.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    s.last_used.store(now, std::memory_order_relaxed);
                    hits_.fetch_add(1u, std::memory_order_relaxed);
                    return Target{s.texture_id, s.view_id, s.width, s.height,
                                  epoch_.load(std::memory_order_acquire)};
                }
            }

            const auto [tex_id, view_id] = create_fn(w, h);
            if (tex_id == 0 || view_id == 0) {
                return Target{};
            }

            size_t slot_idx = capacity_;
            for (size_t i = 0; i < capacity_; ++i) {
                if (!slots_[i].occupied) {
                    slot_idx = i;
                    break;
                }
            }
            if (slot_idx == capacity_) {
                uint64_t oldest = std::numeric_limits<uint64_t>::max();
                slot_idx = 0;
                for (size_t i = 0; i < capacity_; ++i) {
                    const uint64_t used = slots_[i].last_used.load(std::memory_order_relaxed);
                    if (used < oldest) {
                        oldest = used;
                        slot_idx = i;
                    }
                }
                evicted_texture_id = slots_[slot_idx].texture_id;
                evictions_.fetch_add(1u, std::memory_order_relaxed);
                epoch_.fetch_add(1u, std::memory_order_acq_rel);
            } else {
                live_.fetch_add(1u, std::memory_order_relaxed);
            }

            const uint64_t now = tick_.fetch_add(1u, std::memory_order_relaxed) + 1u;
            Slot& dst = slots_[slot_idx];
            dst.texture_id = tex_id;
            dst.view_id = view_id;
            dst.width = w;
            dst.height = h;
            dst.last_used.store(now, std::memory_order_relaxed);
            dst.occupied = true;
            misses_.fetch_add(1u, std::memory_order_relaxed);
            result = Target{tex_id, view_id, w, h, epoch_.load(std::memory_order_acquire)};
        }

        if (evicted_texture_id != 0) {
            evict_fn(evicted_texture_id);
        }
        return result;
    }

    // Clears all cached entries (e.g. device reset / teardown) and invokes `evict_fn` outside the lock.
    template <typename EvictFn>
    void reset(EvictFn&& evict_fn) {
        std::vector<uint32_t> cleared;
        {
            std::unique_lock write_lock(mutex_);
            cleared.reserve(capacity_);
            for (size_t i = 0; i < capacity_; ++i) {
                if (slots_[i].occupied) {
                    if (slots_[i].texture_id != 0) {
                        cleared.push_back(slots_[i].texture_id);
                    }
                    slots_[i].texture_id = 0;
                    slots_[i].view_id = 0;
                    slots_[i].width = 0;
                    slots_[i].height = 0;
                    slots_[i].last_used.store(0u, std::memory_order_relaxed);
                    slots_[i].occupied = false;
                }
            }
            live_.store(0u, std::memory_order_relaxed);
            resets_.fetch_add(1u, std::memory_order_relaxed);
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        for (const uint32_t tex_id : cleared) {
            evict_fn(tex_id);
        }
    }

    CacheStats stats() const noexcept {
        return CacheStats{
            hits_.load(std::memory_order_relaxed),
            misses_.load(std::memory_order_relaxed),
            evictions_.load(std::memory_order_relaxed),
            resets_.load(std::memory_order_relaxed),
            live_.load(std::memory_order_relaxed),
        };
    }

private:
    struct Slot {
        uint32_t texture_id = 0;
        uint32_t view_id = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        mutable std::atomic<uint64_t> last_used{0};
        bool occupied = false;
    };

    size_t capacity_ = kDefaultMaxCachedTargets;
    std::unique_ptr<Slot[]> slots_;
    mutable std::shared_mutex mutex_;
    std::atomic<uint64_t> tick_{0};
    std::atomic<uint64_t> epoch_{1};
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> resets_{0};
    std::atomic<size_t> live_{0};
};

}  // namespace playgta6::gpu::uav_draw_target

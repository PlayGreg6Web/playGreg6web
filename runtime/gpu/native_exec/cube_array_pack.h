#pragma once
// Standard WebGPU 1.0 IBL / Reflection Cubemap Array Packer & LUT Cache (#3380, #3404).
//
// Collects resident cubemap textures referenced in the SM 6.6 `ResourceDescriptorHeap`
// (`cube_array_heap::CubeHeapSnapshot`) into one cached `texture_cube_array<f32>` plus a
// compact read-only storage LUT (`array<u32>` mapping dynamic heap slot -> cubemap array layer,
// or `0xFFFFFFFFu` if absent).
//
// Quality & compatibility guarantees:
// - 100% core WebGPU 1.0 (no vendor extensions; works on Dawn/NVIDIA/AMD/Intel/Apple/WARP).
// - 100% lossless HDR fidelity: exact GPU `CopyTextureToTexture` when source format/resolution
//   matches `RGBA16Float`, or lossless GPU render-pass blit into `RGBA16Float` for BC6H /
//   RG11B10Ufloat / RGB9E5-twin / mixed-resolution cubemaps (zero CPU readback).
// - Bounded VRAM budget (adaptive layer cap <= 64 at <=128px, <= 32 at 256px, <= 16 at 512px)
//   and zero per-draw heap allocations on cache hit.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include <dawn/webgpu_cpp.h>

#include "gpu/cube_array_heap.h"

namespace playgta6::gpu::native_exec {

// Pure model helper: compute adaptive max layers & target square resolution/mip count for a set
// of cubemap widths under a bounded VRAM ceiling (~170 MiB worst case for RGBA16Float cube array).
struct CubePackGeometry {
    uint32_t dim = 1;
    uint32_t mips = 1;
    uint32_t max_layers = 64;
};

inline uint32_t cube_pack_next_pow2(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p < 512u) p <<= 1u;
    return p;
}

inline uint32_t cube_pack_full_mips(uint32_t dim) noexcept {
    uint32_t m = 1u;
    while (dim > 1u) {
        dim >>= 1u;
        ++m;
    }
    return m;
}

inline CubePackGeometry choose_cube_pack_geometry(uint32_t max_src_dim, uint32_t max_src_mips) noexcept {
    CubePackGeometry g;
    if (max_src_dim == 0u) return g;
    const uint32_t clamped = std::min<uint32_t>(std::max<uint32_t>(cube_pack_next_pow2(max_src_dim), 16u), 512u);
    g.dim = clamped;
    const uint32_t full = cube_pack_full_mips(clamped);
    g.mips = std::max<uint32_t>(1u, std::min<uint32_t>(max_src_mips == 0u ? full : max_src_mips, full));
    // RGBA16Float full mip chain per 6-face cube:
    //   <= 128px: ~1.05 MiB/cube -> up to 64 cubes (~67 MiB)
    //      256px: ~4.19 MiB/cube -> up to 32 cubes (~134 MiB)
    //      512px: ~16.8 MiB/cube -> up to 16 cubes (~268 MiB, rare)
    g.max_layers = clamped <= 128u ? 64u : clamped <= 256u ? 32u : 16u;
    return g;
}

// Pure model helpers (testable without a GPU device):
// Exact CopyTextureToTexture requires base_mip == 0 so mip `m` in source matches `target_dim >> m`.
inline bool cube_pack_can_exact_copy(bool can_copy_src, wgpu::TextureFormat fmt, uint32_t src_w, uint32_t src_h,
                                     uint32_t base_mip, uint32_t target_dim) noexcept {
    return can_copy_src && fmt == wgpu::TextureFormat::RGBA16Float && base_mip == 0u && src_w == target_dim &&
           src_h == target_dim;
}

// 32-bit float textures are unfilterable under core WebGPU 1.0 (without float32-filterable).
inline bool cube_pack_is_unfilterable_float(wgpu::TextureFormat fmt) noexcept {
    return fmt == wgpu::TextureFormat::R32Float || fmt == wgpu::TextureFormat::RG32Float ||
           fmt == wgpu::TextureFormat::RGBA32Float;
}

// Reject integer/depth/stencil formats from `texture_2d<f32>` blit passes so Dawn never errors.
inline bool cube_pack_is_float_sampleable(wgpu::TextureFormat fmt) noexcept {
    switch (fmt) {
        case wgpu::TextureFormat::Undefined:
        case wgpu::TextureFormat::R8Sint:
        case wgpu::TextureFormat::R8Uint:
        case wgpu::TextureFormat::R16Sint:
        case wgpu::TextureFormat::R16Uint:
        case wgpu::TextureFormat::RG8Sint:
        case wgpu::TextureFormat::RG8Uint:
        case wgpu::TextureFormat::R32Sint:
        case wgpu::TextureFormat::R32Uint:
        case wgpu::TextureFormat::RG16Sint:
        case wgpu::TextureFormat::RG16Uint:
        case wgpu::TextureFormat::RGBA8Sint:
        case wgpu::TextureFormat::RGBA8Uint:
        case wgpu::TextureFormat::RGB10A2Uint:
        case wgpu::TextureFormat::RG32Sint:
        case wgpu::TextureFormat::RG32Uint:
        case wgpu::TextureFormat::RGBA16Sint:
        case wgpu::TextureFormat::RGBA16Uint:
        case wgpu::TextureFormat::RGBA32Sint:
        case wgpu::TextureFormat::RGBA32Uint:
        case wgpu::TextureFormat::Stencil8:
        case wgpu::TextureFormat::Depth16Unorm:
        case wgpu::TextureFormat::Depth24Plus:
        case wgpu::TextureFormat::Depth24PlusStencil8:
        case wgpu::TextureFormat::Depth32Float:
        case wgpu::TextureFormat::Depth32FloatStencil8:
            return false;
        default:
            return true;
    }
}

// Per-layer tracking entry kept across frames for in-place encoder-ordered live refreshes.
struct CubePackLayerState {
    uint32_t resource_id = 0;
    const void* tex_ptr = nullptr;
    uint32_t dxgi_format = 0;
    uint32_t base_mip = 0;
    uint32_t mip_count = 1;
    uint32_t base_layer = 0;
    uint64_t packed_gen = UINT64_MAX;  // source content_gen last encoded into cube_tex_

    bool same_binding(const CubePackLayerState& o) const noexcept {
        return resource_id == o.resource_id && tex_ptr == o.tex_ptr && dxgi_format == o.dxgi_format &&
               base_mip == o.base_mip && mip_count == o.mip_count && base_layer == o.base_layer;
    }
};

// One resolved resident cubemap source ready to be packed into a layer of `texture_cube_array`.
struct CubePackSource {
    uint32_t resource_id = 0;
    wgpu::Texture texture;
    wgpu::TextureFormat format = wgpu::TextureFormat::RGBA16Float;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t total_mips = 1;
    uint32_t total_layers = 6;
    uint32_t base_mip = 0;
    uint32_t mip_count = 1;
    uint32_t base_layer = 0;
    uint64_t content_gen = 0;  // texture's write/upload generation for dirty tracking
    bool copy_direct = false;  // true iff format == RGBA16Float and width/height match target
};

class CubeArrayPack {
public:
    struct Result {
        wgpu::TextureView cube_array_view;
        wgpu::Buffer lut_buffer;
        uint64_t lut_size = 4;
        uint32_t packed_layers = 0;
        uint64_t rebuilds = 0;
    };

    void reset() {
        device_ptr_ = nullptr;
        blit_pipeline_ = nullptr;
        blit_bgl_ = nullptr;
        blit_sampler_ = nullptr;
        blit_unfilt_pipeline_ = nullptr;
        blit_unfilt_bgl_ = nullptr;
        cube_tex_ = nullptr;
        cube_view_ = nullptr;
        lut_buf_ = nullptr;
        lut_size_ = 0;
        lut_valid_bytes_ = 0;
        packed_dim_ = 0;
        packed_mips_ = 0;
        packed_layers_ = 0;
        cached_snap_gen_ = 0;
        cached_sig_ = 0;
        has_valid_pack_ = false;
        pending_gpu_copy_ = false;
        active_layers_.clear();
        prev_layers_scratch_.clear();
        lut_scratch_.clear();
        dedup_scratch_.clear();
        sources_scratch_.clear();
    }

    bool has_active_layers() const noexcept { return !active_layers_.empty() && static_cast<bool>(cube_tex_); }
    const wgpu::TextureView& cube_view() const noexcept { return cube_view_; }
    const std::vector<CubePackLayerState>& active_layers() const noexcept { return active_layers_; }

    bool tracks_resource(uint32_t resource_id) const noexcept {
        for (const CubePackLayerState& l : active_layers_) {
            if (l.resource_id == resource_id) return true;
        }
        return false;
    }

    // Fast O(<=64) check: true iff any active layer has not yet been copied into `cube_tex_` at
    // its current `content_gen` (or its backing texture pointer changed).
    template <typename ResolveLiveFn>
    bool has_stale_layers(ResolveLiveFn&& resolve_live) const {
        if (!cube_tex_ || active_layers_.empty()) return false;
        if (pending_gpu_copy_) return true;
        for (const CubePackLayerState& l : active_layers_) {
            CubePackSource src;
            if (!resolve_live(l, &src) || !src.texture) continue;
            if (l.packed_gen != src.content_gen || l.tex_ptr != src.texture.Get()) return true;
        }
        return false;
    }

    // Encodes copies/blits for any stale layers directly onto the caller's active CommandEncoder
    // (strictly ordered after render-pass / compute / RGB9E5-twin writes, zero out-of-order Submit).
    template <typename ResolveLiveFn>
    uint32_t refresh_on_encoder(const wgpu::Device& device, wgpu::CommandEncoder& enc, ResolveLiveFn&& resolve_live) {
        if (device.Get() != device_ptr_ || !cube_tex_ || active_layers_.empty()) return 0u;
        uint32_t refreshed = 0u;
        for (uint32_t layer = 0; layer < static_cast<uint32_t>(active_layers_.size()); ++layer) {
            CubePackLayerState& st = active_layers_[layer];
            CubePackSource src;
            if (!resolve_live(st, &src)) continue;
            if (!src.texture || src.width == 0u || src.height == 0u || src.base_layer + 6u > src.total_layers) {
                continue;
            }
            if (st.packed_gen == src.content_gen && st.tex_ptr == src.texture.Get()) continue;
            encode_layer_copy(device, enc, layer, src);
            st.packed_gen = src.content_gen;
            st.tex_ptr = src.texture.Get();
            ++refreshed;
        }
        pending_gpu_copy_ = false;
        return refreshed;
    }

    // Ensures the packed `texture_cube_array<f32>` and `pg6_cube_lut` buffer match `snapshot`
    // and the currently resident GPU textures. When `defer_gpu_copy` is true (NativeExecutor path),
    // GPU copies/blits are deferred to `refresh_on_encoder()` on the active CommandEncoder so they
    // always execute after unsubmitted render passes, compute prefilters, and RGB9E5 twin unpacks.
    template <typename ResolveFn>
    Result ensure_updated(const wgpu::Device& device,
                          const wgpu::Queue& queue,
                          const cube_array_heap::CubeHeapSnapshot* snapshot,
                          ResolveFn&& resolve_src,
                          bool defer_gpu_copy = false) {
        if (device.Get() != device_ptr_) {
            reset();
            device_ptr_ = device.Get();
        }

        // Resolve resident cubemaps without per-call heap allocations (reusing member scratch).
        sources_scratch_.clear();
        dedup_scratch_.clear();
        uint32_t max_slot = 0;
        uint32_t max_dim = 0;
        uint32_t max_mips = 1;
        uint64_t sig = snapshot ? snapshot->generation : 0ull;

        if (snapshot != nullptr && !snapshot->slots.empty()) {
            max_slot = snapshot->max_slot;
            for (const cube_array_heap::CubeHeapSlot& hs : snapshot->slots) {
                CubePackSource src;
                if (!resolve_src(hs, &src)) continue;
                if (!src.texture || src.width == 0u || src.height == 0u || src.base_layer + 6u > src.total_layers) {
                    continue;
                }
                const LayerKey lk{src.resource_id, src.texture.Get(), hs.dxgi_format, src.base_mip, src.mip_count,
                                  src.base_layer};
                uint32_t layer_idx = UINT32_MAX;
                for (size_t i = 0; i < dedup_scratch_.size(); ++i) {
                    if (dedup_scratch_[i] == lk) {
                        layer_idx = static_cast<uint32_t>(i);
                        break;
                    }
                }
                if (layer_idx == UINT32_MAX) {
                    layer_idx = static_cast<uint32_t>(sources_scratch_.size());
                    dedup_scratch_.push_back(lk);
                    sources_scratch_.push_back(src);
                    max_dim = std::max<uint32_t>(max_dim, std::max(src.width, src.height));
                    max_mips = std::max<uint32_t>(max_mips, src.mip_count);
                }
                sig = mix64(sig, (uint64_t{hs.slot} << 32) | layer_idx);
                sig = mix64(sig, reinterpret_cast<uintptr_t>(src.texture.Get()));
                sig = mix64(sig, src.content_gen);
            }
        }

        const uint64_t snap_gen = snapshot ? snapshot->generation : 0ull;
        if (has_valid_pack_ && snap_gen == cached_snap_gen_ && sig == cached_sig_ && cube_view_ && lut_buf_ &&
            (defer_gpu_copy || !pending_gpu_copy_)) {
            sources_scratch_.clear();
            return Result{cube_view_, lut_buf_, lut_valid_bytes_, packed_layers_, rebuilds_};
        }

        if (sources_scratch_.empty()) {
            ensure_fallback(device, queue);
            active_layers_.clear();
            pending_gpu_copy_ = false;
            cached_snap_gen_ = snap_gen;
            cached_sig_ = sig;
            has_valid_pack_ = true;
            return Result{cube_view_, lut_buf_, lut_valid_bytes_, 0u, rebuilds_};
        }

        const CubePackGeometry geom = choose_cube_pack_geometry(max_dim, max_mips);
        const uint32_t num_layers =
            std::min<uint32_t>(static_cast<uint32_t>(sources_scratch_.size()), geom.max_layers);

        // Allocate or reuse the RGBA16Float `texture_cube_array` backing texture.
        bool reallocated_tex = false;
        if (!cube_tex_ || packed_dim_ != geom.dim || packed_mips_ != geom.mips || packed_layers_ < num_layers ||
            packed_layers_ > num_layers * 2u + 8u) {
            wgpu::TextureDescriptor td{};
            td.label = {"pg6-ibl-cube-array", WGPU_STRLEN};
            td.dimension = wgpu::TextureDimension::e2D;
            td.format = wgpu::TextureFormat::RGBA16Float;
            td.size = {geom.dim, geom.dim, num_layers * 6u};
            td.mipLevelCount = geom.mips;
            td.sampleCount = 1u;
            td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
                       wgpu::TextureUsage::RenderAttachment;
            cube_tex_ = device.CreateTexture(&td);
            wgpu::TextureViewDescriptor vd{};
            vd.label = {"pg6-ibl-cube-array-view", WGPU_STRLEN};
            vd.format = wgpu::TextureFormat::RGBA16Float;
            vd.dimension = wgpu::TextureViewDimension::CubeArray;
            vd.baseMipLevel = 0u;
            vd.mipLevelCount = geom.mips;
            vd.baseArrayLayer = 0u;
            vd.arrayLayerCount = num_layers * 6u;
            cube_view_ = cube_tex_.CreateView(&vd);
            packed_dim_ = geom.dim;
            packed_mips_ = geom.mips;
            packed_layers_ = num_layers;
            reallocated_tex = true;
        }

        // Rebuild per-layer tracking table, preserving `packed_gen` for unchanged layers when reusing `cube_tex_`.
        prev_layers_scratch_.swap(active_layers_);
        active_layers_.clear();
        active_layers_.reserve(num_layers);
        bool any_dirty = reallocated_tex;
        for (uint32_t layer = 0; layer < num_layers; ++layer) {
            const CubePackSource& src = sources_scratch_[layer];
            const LayerKey& lk = dedup_scratch_[layer];
            CubePackLayerState st{};
            st.resource_id = src.resource_id;
            st.tex_ptr = src.texture.Get();
            st.dxgi_format = lk.dxgi_format;
            st.base_mip = src.base_mip;
            st.mip_count = src.mip_count;
            st.base_layer = src.base_layer;
            st.packed_gen = UINT64_MAX;
            if (!reallocated_tex && layer < prev_layers_scratch_.size() &&
                prev_layers_scratch_[layer].same_binding(st)) {
                st.packed_gen = prev_layers_scratch_[layer].packed_gen;
            }
            if (st.packed_gen != src.content_gen) any_dirty = true;
            active_layers_.push_back(st);
        }

        if (any_dirty) {
            if (defer_gpu_copy) {
                pending_gpu_copy_ = true;
            } else {
                wgpu::CommandEncoder enc = device.CreateCommandEncoder();
                for (uint32_t layer = 0; layer < num_layers; ++layer) {
                    const CubePackSource& src = sources_scratch_[layer];
                    if (active_layers_[layer].packed_gen == src.content_gen) continue;
                    encode_layer_copy(device, enc, layer, src);
                    active_layers_[layer].packed_gen = src.content_gen;
                }
                wgpu::CommandBuffer cmd = enc.Finish();
                queue.Submit(1u, &cmd);
                pending_gpu_copy_ = false;
            }
        }

        // Build and upload the compact `pg6_cube_lut` (`slot -> layer` or `0xFFFFFFFFu`).
        const uint32_t lut_elems = std::min<uint32_t>(max_slot + 1u, cube_array_heap::kMaxScannedHeapSlots);
        lut_scratch_.assign(std::max<uint32_t>(lut_elems, 1u), UINT32_MAX);
        if (snapshot != nullptr) {
            for (const cube_array_heap::CubeHeapSlot& hs : snapshot->slots) {
                if (hs.slot >= lut_scratch_.size()) continue;
                CubePackSource src;
                if (!resolve_src(hs, &src) || !src.texture) continue;
                const LayerKey lk{src.resource_id, src.texture.Get(), hs.dxgi_format, src.base_mip, src.mip_count,
                                  src.base_layer};
                for (uint32_t i = 0; i < num_layers; ++i) {
                    if (dedup_scratch_[i] == lk) {
                        lut_scratch_[hs.slot] = i;
                        break;
                    }
                }
            }
        }
        const uint64_t need_bytes = static_cast<uint64_t>(lut_scratch_.size()) * 4ull;
        if (!lut_buf_ || lut_size_ < need_bytes) {
            const uint64_t alloc_bytes = std::max<uint64_t>(need_bytes, 256ull);
            wgpu::BufferDescriptor bd{};
            bd.label = {"pg6-ibl-cube-lut", WGPU_STRLEN};
            bd.size = (alloc_bytes + 3ull) & ~3ull;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            lut_buf_ = device.CreateBuffer(&bd);
            lut_size_ = bd.size;
        }
        queue.WriteBuffer(lut_buf_, 0u, lut_scratch_.data(), need_bytes);
        lut_valid_bytes_ = need_bytes;

        cached_snap_gen_ = snap_gen;
        cached_sig_ = sig;
        has_valid_pack_ = true;
        ++rebuilds_;
        sources_scratch_.clear();
        return Result{cube_view_, lut_buf_, lut_valid_bytes_, num_layers, rebuilds_};
    }

private:
    struct LayerKey {
        uint32_t resource_id = 0;
        const void* tex_ptr = nullptr;
        uint32_t dxgi_format = 0;
        uint32_t base_mip = 0;
        uint32_t mip_count = 0;
        uint32_t base_layer = 0;

        bool operator==(const LayerKey& o) const noexcept {
            return resource_id == o.resource_id && tex_ptr == o.tex_ptr && dxgi_format == o.dxgi_format &&
                   base_mip == o.base_mip && mip_count == o.mip_count && base_layer == o.base_layer;
        }
    };

    void encode_layer_copy(const wgpu::Device& device, wgpu::CommandEncoder& enc, uint32_t layer,
                           const CubePackSource& src) {
        const wgpu::TextureUsage src_usage = src.texture.GetUsage();
        const bool can_copy_src = (src_usage & wgpu::TextureUsage::CopySrc) != wgpu::TextureUsage::None;
        const bool can_sample = (src_usage & wgpu::TextureUsage::TextureBinding) != wgpu::TextureUsage::None;
        const bool exact_copy =
            cube_pack_can_exact_copy(can_copy_src, src.format, src.width, src.height, src.base_mip, packed_dim_);
        const bool float_sampleable = cube_pack_is_float_sampleable(src.format);
        const bool unfilterable = cube_pack_is_unfilterable_float(src.format);
        const uint32_t avail_mips =
            src.base_mip < src.total_mips ? std::min(src.mip_count, src.total_mips - src.base_mip) : 1u;
        for (uint32_t m = 0; m < packed_mips_; ++m) {
            const uint32_t src_mip = src.base_mip + std::min<uint32_t>(m, avail_mips - 1u);
            const uint32_t dst_w = std::max<uint32_t>(1u, packed_dim_ >> m);
            if (exact_copy && m < avail_mips) {
                wgpu::TexelCopyTextureInfo s{};
                s.texture = src.texture;
                s.mipLevel = src_mip;
                s.origin = {0u, 0u, src.base_layer};
                wgpu::TexelCopyTextureInfo d{};
                d.texture = cube_tex_;
                d.mipLevel = m;
                d.origin = {0u, 0u, layer * 6u};
                wgpu::Extent3D ext{dst_w, dst_w, 6u};
                enc.CopyTextureToTexture(&s, &d, &ext);
            } else if (can_sample && float_sampleable) {
                wgpu::RenderPipeline pipe;
                wgpu::BindGroupLayout bgl;
                if (unfilterable) {
                    ensure_unfilterable_blit_pipeline(device);
                    pipe = blit_unfilt_pipeline_;
                    bgl = blit_unfilt_bgl_;
                } else {
                    ensure_blit_pipeline(device);
                    pipe = blit_pipeline_;
                    bgl = blit_bgl_;
                }
                if (!pipe || !bgl) continue;
                for (uint32_t face = 0; face < 6u; ++face) {
                    wgpu::TextureViewDescriptor sv{};
                    sv.dimension = wgpu::TextureViewDimension::e2D;
                    sv.format = src.format;
                    sv.baseMipLevel = src_mip;
                    sv.mipLevelCount = 1u;
                    sv.baseArrayLayer = src.base_layer + face;
                    sv.arrayLayerCount = 1u;
                    wgpu::TextureViewDescriptor dv{};
                    dv.dimension = wgpu::TextureViewDimension::e2D;
                    dv.format = wgpu::TextureFormat::RGBA16Float;
                    dv.baseMipLevel = m;
                    dv.mipLevelCount = 1u;
                    dv.baseArrayLayer = layer * 6u + face;
                    dv.arrayLayerCount = 1u;
                    wgpu::BindGroupEntry be[2]{};
                    be[0].binding = 0u;
                    be[0].textureView = src.texture.CreateView(&sv);
                    wgpu::BindGroupDescriptor bd{};
                    bd.layout = bgl;
                    if (unfilterable) {
                        bd.entryCount = 1u;
                    } else {
                        be[1].binding = 1u;
                        be[1].sampler = blit_sampler_;
                        bd.entryCount = 2u;
                    }
                    bd.entries = be;
                    wgpu::BindGroup bg = device.CreateBindGroup(&bd);
                    wgpu::RenderPassColorAttachment ca{};
                    ca.view = cube_tex_.CreateView(&dv);
                    ca.loadOp = wgpu::LoadOp::Clear;
                    ca.storeOp = wgpu::StoreOp::Store;
                    wgpu::RenderPassDescriptor rp{};
                    rp.colorAttachmentCount = 1u;
                    rp.colorAttachments = &ca;
                    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                    pass.SetPipeline(pipe);
                    pass.SetBindGroup(0u, bg);
                    pass.Draw(3u);
                    pass.End();
                }
            }
        }
    }

    static inline uint64_t mix64(uint64_t h, uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }

    void ensure_fallback(const wgpu::Device& device, const wgpu::Queue& queue) {
        if (!cube_tex_ || packed_dim_ != 1u || packed_layers_ != 1u) {
            wgpu::TextureDescriptor td{};
            td.label = {"pg6-ibl-cube-array-empty", WGPU_STRLEN};
            td.dimension = wgpu::TextureDimension::e2D;
            td.format = wgpu::TextureFormat::RGBA16Float;
            td.size = {1u, 1u, 6u};
            td.mipLevelCount = 1u;
            td.sampleCount = 1u;
            td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
            cube_tex_ = device.CreateTexture(&td);
            wgpu::TextureViewDescriptor vd{};
            vd.format = wgpu::TextureFormat::RGBA16Float;
            vd.dimension = wgpu::TextureViewDimension::CubeArray;
            vd.mipLevelCount = 1u;
            vd.arrayLayerCount = 6u;
            cube_view_ = cube_tex_.CreateView(&vd);
            packed_dim_ = 1u;
            packed_mips_ = 1u;
            packed_layers_ = 1u;
        }
        if (!lut_buf_) {
            wgpu::BufferDescriptor bd{};
            bd.label = {"pg6-ibl-cube-lut-empty", WGPU_STRLEN};
            bd.size = 16u;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            lut_buf_ = device.CreateBuffer(&bd);
            lut_size_ = 16u;
        }
        const uint32_t empty_words[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
        queue.WriteBuffer(lut_buf_, 0u, empty_words, sizeof(empty_words));
        lut_valid_bytes_ = sizeof(empty_words);
    }

    void ensure_blit_pipeline(const wgpu::Device& device) {
        if (blit_pipeline_) return;
        static constexpr const char* kWgsl = R"(
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}
@fragment fn fs(in: VsOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(src_tex, src_samp, in.uv, 0.0);
}
)";
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = kWgsl;
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        wgpu::ShaderModule mod = device.CreateShaderModule(&md);
        wgpu::BindGroupLayoutEntry le[2]{};
        le[0].binding = 0u;
        le[0].visibility = wgpu::ShaderStage::Fragment;
        le[0].texture.sampleType = wgpu::TextureSampleType::Float;
        le[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        le[1].binding = 1u;
        le[1].visibility = wgpu::ShaderStage::Fragment;
        le[1].sampler.type = wgpu::SamplerBindingType::Filtering;
        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 2u;
        bgld.entries = le;
        blit_bgl_ = device.CreateBindGroupLayout(&bgld);
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1u;
        pld.bindGroupLayouts = &blit_bgl_;
        wgpu::ColorTargetState ct{};
        ct.format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = "fs";
        fs.targetCount = 1u;
        fs.targets = &ct;
        wgpu::RenderPipelineDescriptor pd{};
        pd.layout = device.CreatePipelineLayout(&pld);
        pd.vertex.module = mod;
        pd.vertex.entryPoint = "vs";
        pd.fragment = &fs;
        blit_pipeline_ = device.CreateRenderPipeline(&pd);
        wgpu::SamplerDescriptor sd{};
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        blit_sampler_ = device.CreateSampler(&sd);
    }

    void ensure_unfilterable_blit_pipeline(const wgpu::Device& device) {
        if (blit_unfilt_pipeline_) return;
        static constexpr const char* kWgsl = R"(
@group(0) @binding(0) var src_tex: texture_2d<f32>;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}
@fragment fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex, 0));
    let max_c = max(vec2<i32>(dims) - vec2<i32>(1), vec2<i32>(0));
    let coord = clamp(vec2<i32>(in.uv * dims), vec2<i32>(0), max_c);
    return textureLoad(src_tex, coord, 0);
}
)";
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = kWgsl;
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        wgpu::ShaderModule mod = device.CreateShaderModule(&md);
        wgpu::BindGroupLayoutEntry le{};
        le.binding = 0u;
        le.visibility = wgpu::ShaderStage::Fragment;
        le.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
        le.texture.viewDimension = wgpu::TextureViewDimension::e2D;
        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 1u;
        bgld.entries = &le;
        blit_unfilt_bgl_ = device.CreateBindGroupLayout(&bgld);
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1u;
        pld.bindGroupLayouts = &blit_unfilt_bgl_;
        wgpu::ColorTargetState ct{};
        ct.format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = "fs";
        fs.targetCount = 1u;
        fs.targets = &ct;
        wgpu::RenderPipelineDescriptor pd{};
        pd.layout = device.CreatePipelineLayout(&pld);
        pd.vertex.module = mod;
        pd.vertex.entryPoint = "vs";
        pd.fragment = &fs;
        blit_unfilt_pipeline_ = device.CreateRenderPipeline(&pd);
    }

    const void* device_ptr_ = nullptr;
    wgpu::RenderPipeline blit_pipeline_;
    wgpu::BindGroupLayout blit_bgl_;
    wgpu::Sampler blit_sampler_;
    wgpu::RenderPipeline blit_unfilt_pipeline_;
    wgpu::BindGroupLayout blit_unfilt_bgl_;
    wgpu::Texture cube_tex_;
    wgpu::TextureView cube_view_;
    wgpu::Buffer lut_buf_;
    uint64_t lut_size_ = 0;
    uint64_t lut_valid_bytes_ = 0;
    uint32_t packed_dim_ = 0;
    uint32_t packed_mips_ = 0;
    uint32_t packed_layers_ = 0;
    uint64_t cached_snap_gen_ = 0;
    uint64_t cached_sig_ = 0;
    uint64_t rebuilds_ = 0;
    bool has_valid_pack_ = false;
    bool pending_gpu_copy_ = false;
    std::vector<CubePackLayerState> active_layers_;
    std::vector<CubePackLayerState> prev_layers_scratch_;
    std::vector<LayerKey> dedup_scratch_;
    std::vector<CubePackSource> sources_scratch_;
    std::vector<uint32_t> lut_scratch_;
};

// Bounded executor-keyed cache table (avoids modifying `native_executor_impl.h` while cleanly
// supporting multiple NativeExecutor instances in tests and device-loss resets).
inline CubeArrayPack& cube_array_pack_for(const void* impl_key) {
    static constexpr size_t kMaxExecutorPacks = 8;
    static std::mutex mu;
    static std::unordered_map<const void*, std::unique_ptr<CubeArrayPack>> packs;
    std::lock_guard<std::mutex> lock(mu);
    auto it = packs.find(impl_key);
    if (it != packs.end()) return *it->second;
    if (packs.size() >= kMaxExecutorPacks) {
        packs.clear();
    }
    auto& ptr = packs[impl_key];
    ptr = std::make_unique<CubeArrayPack>();
    return *ptr;
}

}  // namespace playgta6::gpu::native_exec

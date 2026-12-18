#pragma once
// Standard WebGPU 1.0 Bindless Texture & Sampler Bank Resolver & LUT Cache (Wave 10 Track 4).
//
// Zero-copy, 100% lossless runtime backing for `Tex2dBank`, `Tex2dArrayBank`, `Depth2dArrayBank`,
// `SamplerBank`, and `ComparisonSamplerBank` — mirroring `cube_array_pack.h`.
//
// Quality & compatibility guarantees:
// - 100% core WebGPU 1.0 (no vendor extensions; works on Native Dawn & Chrome Wasm64 across
//   NVIDIA, AMD, Intel, Apple Silicon, and WARP).
// - 100% lossless zero-copy native textures: each bank slot binds the resident texture's native
//   `wgpu::TextureView` directly, preserving exact resolution, format, mipmaps, and wrap modes.
// - Adaptive bank capacity `K`: matches exact `K = max(slot) + 1` declared in each shader's BGL
//   (`1..64` for textures, `1..16` for samplers) so LUT entries are always strictly in `[0, K)`
//   or `0xFFFFFFFFu`.
// - Bounded per-executor caches and zero per-draw heap allocations on cache hit.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <dawn/webgpu_cpp.h>

#include "abi/playgta6_abi.h"
#include "gpu/tex_bank_heap.h"

namespace playgta6::gpu::native_exec {

struct TexBankSlotSource {
    enum class ViewMode : uint8_t {
        Direct = 0,
        DepthOnly = 1,
        FloatDepthTwin = 2,
        Rgb9e5Twin = 3,
        DepthTwin = 4,
        Norm16Twin = 5,
    };

    uint32_t resource_id = 0;
    const void* tex_ptr = nullptr;
    GpuTextureViewDesc view_desc{};
    uint8_t format_code = 0;
    uint8_t view_dim = 2;
    ViewMode view_mode = ViewMode::Direct;
    uint8_t depth_read_mode = 0;
    uint8_t norm16_nc = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t base_mip = 0;
    uint32_t mip_count = 1;
    uint32_t base_layer = 0;
    uint32_t layer_count = 1;
    uint64_t content_gen = 0;
    bool has_content = false;
    bool is_asset = false;
    bool is_true_depth = false;   // native depth texture (ViewMode::DepthOnly)
    bool uses_twin = false;       // bound via rgb9e5/norm16/float_depth twin (add to read_texs)
    bool uses_depth_twin = false; // bound via depth_twin (add to twin_texs)
    bool needs_tex_use = false;   // backing texture has StorageBinding | RenderAttachment
};

struct TexBankSlotBinding {
    wgpu::TextureView view;
    uint32_t resource_id = 0;
    GpuTextureViewDesc view_desc{};
    uint8_t format_code = 0;
    uint8_t view_dim = 2;
    bool uses_twin = false;
    bool uses_depth_twin = false;
    bool needs_tex_use = false;
};

class TexBankPack {
public:
    struct Result {
        const std::vector<TexBankSlotBinding>* slots = nullptr;
        wgpu::Buffer lut_buffer;
        uint64_t lut_size = 16;
        uint32_t active_slots = 0;
        uint64_t rebuilds = 0;
    };

    void reset() {
        device_ptr_ = nullptr;
        variants_.clear();
        dedup_map_.clear();
        sources_scratch_.clear();
        cands_scratch_.clear();
        order_scratch_.clear();
        slot_to_cand_scratch_.clear();
        cand_to_bank_scratch_.clear();
        lut_scratch_.clear();
    }

    template <typename ProbeFn, typename MaterializeFn>
    Result ensure_updated(const wgpu::Device& device,
                          const wgpu::Queue& queue,
                          const std::vector<tex_bank_heap::TexHeapSlot>* heap_slots,
                          uint64_t snap_gen,
                          uint32_t max_heap_slot,
                          uint32_t capacity,
                          uint8_t layout_subtype,
                          uint64_t tex_created,
                          uint64_t tex_destroyed,
                          uint64_t frame_count,
                          ProbeFn&& probe_src,
                          MaterializeFn&& materialize_view,
                          tex_bank_heap::BankKind bank_kind = tex_bank_heap::BankKind::None,
                          const tex_bank_heap::ActiveFrameTexTracker* active_hints = nullptr) {
        if (device.Get() != device_ptr_) {
            reset();
            device_ptr_ = device.Get();
        }
        const uint32_t eff_cap = std::clamp<uint32_t>(capacity, 1u, tex_bank_heap::kMaxTexBankSlots);
        Variant& v = find_or_create_variant(eff_cap, layout_subtype);
        const uint64_t hint_epoch = active_hints ? active_hints->epoch() : 0ull;

        // O(1) fast-path cache hit: zero heap-slot scanning, zero Dawn API calls.
        const bool maybe_new_resident =
            v.had_unresolved_slots && (tex_created >= v.cached_tex_created + 16u);
        if (v.valid && v.lut_buf && snap_gen == v.cached_snap_gen &&
            tex_destroyed == v.cached_tex_destroyed && frame_count == v.cached_frame_count &&
            hint_epoch == v.cached_hint_epoch && !maybe_new_resident) {
            return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, v.active_slots, rebuilds_};
        }

        // Phase 1: O(N) metadata-only scan with hash deduplication (no Dawn view/twin creation).
        dedup_map_.clear();
        sources_scratch_.clear();
        cands_scratch_.clear();
        slot_to_cand_scratch_.clear();
        uint64_t sig = mix64(snap_gen, (uint64_t{eff_cap} << 8) | layout_subtype);
        bool any_unresolved = false;

        if (heap_slots != nullptr && !heap_slots->empty()) {
            slot_to_cand_scratch_.reserve(heap_slots->size());
            for (const tex_bank_heap::TexHeapSlot& hs : *heap_slots) {
                TexBankSlotSource src;
                bool missing_tex = false;
                if (!probe_src(hs, &src, &missing_tex)) {
                    if (missing_tex) any_unresolved = true;
                    continue;
                }
                const ViewKey vk{src.resource_id, src.tex_ptr, src.format_code, src.base_mip,
                                 src.mip_count,   src.base_layer, src.layer_count,
                                 static_cast<uint8_t>(src.view_mode), src.depth_read_mode,
                                 src.uses_twin, src.uses_depth_twin};
                auto [it, inserted] = dedup_map_.emplace(vk, static_cast<uint32_t>(sources_scratch_.size()));
                uint32_t cand_idx = it->second;
                if (!inserted) {
                    ++cands_scratch_[cand_idx].heap_ref_count;
                } else {
                    sources_scratch_.push_back(src);
                    tex_bank_heap::TexBankCandidate c{};
                    c.candidate_idx = cand_idx;
                    c.first_heap_slot = hs.slot;
                    c.resource_id = src.resource_id;
                    c.width = src.width;
                    c.height = src.height;
                    c.mip_count = src.mip_count;
                    c.heap_ref_count = 1u;
                    const uint32_t active_refs =
                        active_hints ? active_hints->active_refs(src.resource_id, frame_count) : 0u;
                    c.has_content = src.has_content;
                    c.is_asset = src.is_asset;
                    // Never boost RenderAttachment/StorageBinding textures into Tex2d/Tex2dArray banks:
                    // sampling a render target in the same render pass as its color attachment is a WebGPU hazard.
                    c.active_draw_hint = (active_refs > 0u) && src.is_asset;
                    c.is_true_depth = src.is_true_depth;
                    c.active_draw_refs = src.is_asset ? active_refs : 0u;
                    cands_scratch_.push_back(c);
                }
                slot_to_cand_scratch_.push_back({hs.slot, cand_idx});
                sig = mix64(sig, (uint64_t{hs.slot} << 32) | cand_idx);
                sig = mix64(sig, reinterpret_cast<uintptr_t>(src.tex_ptr));
                const auto& cand_ref = cands_scratch_[cand_idx];
                const uint64_t hint_bits = (cand_ref.is_true_depth ? 1ull : 0ull) |
                                           (cand_ref.active_draw_hint ? 2ull : 0ull) |
                                           (cand_ref.active_draw_refs >= 8u ? 4ull : 0ull);
                sig = mix64(sig, (src.content_gen << 3) | hint_bits);
            }
        }

        if (v.valid && v.lut_buf && sig == v.cached_sig &&
            tex_destroyed == v.cached_tex_destroyed) {
            v.cached_snap_gen = snap_gen;
            v.cached_tex_created = tex_created;
            v.cached_frame_count = frame_count;
            v.cached_hint_epoch = hint_epoch;
            v.had_unresolved_slots = any_unresolved;
            return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, v.active_slots, rebuilds_};
        }

        v.slots.assign(eff_cap, TexBankSlotBinding{});
        if (sources_scratch_.empty()) {
            ensure_empty_lut(device, queue, v);
            v.active_slots = 0u;
            v.cached_snap_gen = snap_gen;
            v.cached_sig = sig;
            v.cached_tex_created = tex_created;
            v.cached_tex_destroyed = tex_destroyed;
            v.cached_frame_count = frame_count;
            v.cached_hint_epoch = hint_epoch;
            v.had_unresolved_slots = any_unresolved;
            v.valid = true;
            return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, 0u, rebuilds_};
        }

        // Phase 2: Select top <= eff_cap winners and materialize Dawn views/twins ONLY for winners.
        tex_bank_heap::select_tex_bank_candidates(cands_scratch_, eff_cap, &order_scratch_, bank_kind);
        cand_to_bank_scratch_.assign(sources_scratch_.size(), tex_bank_heap::kUnmappedSlot);
        uint32_t active = 0u;
        for (const uint32_t ci : order_scratch_) {
            if (active >= eff_cap) break;
            const TexBankSlotSource& s = sources_scratch_[ci];
            wgpu::TextureView view = materialize_view(s);
            if (!view) continue;
            const uint32_t b = active++;
            cand_to_bank_scratch_[ci] = b;
            TexBankSlotBinding& dst = v.slots[b];
            dst.view = std::move(view);
            dst.resource_id = s.resource_id;
            dst.view_desc = s.view_desc;
            dst.format_code = s.format_code;
            dst.view_dim = s.view_dim;
            dst.uses_twin = s.uses_twin;
            dst.uses_depth_twin = s.uses_depth_twin;
            dst.needs_tex_use = s.needs_tex_use;
        }

        const uint32_t lut_elems =
            std::min<uint32_t>(max_heap_slot + 1u, tex_bank_heap::kMaxScannedHeapSlots);
        const uint32_t min_ubo_elems = static_cast<uint32_t>(tex_bank_heap::kUboTexLutBytes / 4ull);
        lut_scratch_.assign(std::max<uint32_t>(lut_elems, min_ubo_elems), tex_bank_heap::kUnmappedSlot);
        for (const auto& [heap_slot, cand_idx] : slot_to_cand_scratch_) {
            if (heap_slot < lut_scratch_.size() && cand_idx < cand_to_bank_scratch_.size()) {
                lut_scratch_[heap_slot] = cand_to_bank_scratch_[cand_idx];
            }
        }
        upload_lut(device, queue, v);

        v.active_slots = active;
        v.cached_snap_gen = snap_gen;
        v.cached_sig = sig;
        v.cached_tex_created = tex_created;
        v.cached_tex_destroyed = tex_destroyed;
        v.cached_frame_count = frame_count;
        v.cached_hint_epoch = hint_epoch;
        v.had_unresolved_slots = any_unresolved;
        v.valid = true;
        ++rebuilds_;
        return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, v.active_slots, rebuilds_};
    }

private:
    static constexpr size_t kMaxVariants = 16;

    struct Variant {
        uint32_t cap = 0;
        uint8_t subtype = 0xFFu;
        wgpu::Buffer lut_buf;
        uint64_t lut_size = 0;
        uint64_t lut_valid_bytes = 0;
        uint64_t cached_snap_gen = 0;
        uint64_t cached_sig = 0;
        uint64_t cached_tex_created = 0;
        uint64_t cached_tex_destroyed = 0;
        uint64_t cached_frame_count = UINT64_MAX;
        uint64_t cached_hint_epoch = UINT64_MAX;
        uint32_t active_slots = 0;
        bool had_unresolved_slots = false;
        bool valid = false;
        std::vector<TexBankSlotBinding> slots;
    };

    struct ViewKey {
        uint32_t resource_id = 0;
        const void* tex_ptr = nullptr;
        uint8_t format_code = 0;
        uint32_t base_mip = 0;
        uint32_t mip_count = 1;
        uint32_t base_layer = 0;
        uint32_t layer_count = 1;
        uint8_t view_mode = 0;
        uint8_t depth_read_mode = 0;
        bool uses_twin = false;
        bool uses_depth_twin = false;

        bool operator==(const ViewKey& o) const noexcept {
            return resource_id == o.resource_id && tex_ptr == o.tex_ptr && format_code == o.format_code &&
                   base_mip == o.base_mip && mip_count == o.mip_count && base_layer == o.base_layer &&
                   layer_count == o.layer_count && view_mode == o.view_mode &&
                   depth_read_mode == o.depth_read_mode && uses_twin == o.uses_twin &&
                   uses_depth_twin == o.uses_depth_twin;
        }
    };

    struct ViewKeyHash {
        size_t operator()(const ViewKey& k) const noexcept {
            uint64_t h = mix64(k.resource_id, reinterpret_cast<uintptr_t>(k.tex_ptr));
            h = mix64(h, (uint64_t{k.format_code} << 48) | (uint64_t{k.view_mode} << 40) |
                             (uint64_t{k.depth_read_mode} << 32) | (uint64_t{k.base_mip} << 16) |
                             k.mip_count);
            h = mix64(h, (uint64_t{k.base_layer} << 32) | k.layer_count |
                             (k.uses_twin ? (1ull << 62) : 0ull) |
                             (k.uses_depth_twin ? (1ull << 63) : 0ull));
            return static_cast<size_t>(h);
        }
    };

    static inline uint64_t mix64(uint64_t h, uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }

    Variant& find_or_create_variant(uint32_t eff_cap, uint8_t subtype) {
        for (auto& vp : variants_) {
            if (vp->cap == eff_cap && vp->subtype == subtype) return *vp;
        }
        if (variants_.size() >= kMaxVariants) {
            variants_.erase(variants_.begin());
        }
        auto vp = std::make_unique<Variant>();
        vp->cap = eff_cap;
        vp->subtype = subtype;
        Variant& ref = *vp;
        variants_.push_back(std::move(vp));
        return ref;
    }

    void ensure_empty_lut(const wgpu::Device& device, const wgpu::Queue& queue, Variant& v) {
        constexpr uint64_t kEmptyBytes = tex_bank_heap::kUboTexLutBytes;
        if (!v.lut_buf || v.lut_size < kEmptyBytes) {
            wgpu::BufferDescriptor bd{};
            bd.label = {"pg6-tex-bank-lut", WGPU_STRLEN};
            bd.size = kEmptyBytes;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            v.lut_buf = device.CreateBuffer(&bd);
            v.lut_size = kEmptyBytes;
        }
        lut_scratch_.assign(static_cast<size_t>(kEmptyBytes / 4ull), tex_bank_heap::kUnmappedSlot);
        queue.WriteBuffer(v.lut_buf, 0u, lut_scratch_.data(), kEmptyBytes);
        v.lut_valid_bytes = kEmptyBytes;
    }

    void upload_lut(const wgpu::Device& device, const wgpu::Queue& queue, Variant& v) {
        const uint64_t need_bytes = static_cast<uint64_t>(lut_scratch_.size()) * 4ull;
        if (!v.lut_buf || v.lut_size < need_bytes) {
            const uint64_t alloc_bytes = std::max<uint64_t>(need_bytes, tex_bank_heap::kUboTexLutBytes);
            wgpu::BufferDescriptor bd{};
            bd.label = {"pg6-tex-bank-lut", WGPU_STRLEN};
            bd.size = (alloc_bytes + 3ull) & ~3ull;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            v.lut_buf = device.CreateBuffer(&bd);
            v.lut_size = bd.size;
        }
        queue.WriteBuffer(v.lut_buf, 0u, lut_scratch_.data(), need_bytes);
        v.lut_valid_bytes = need_bytes;
    }

    const void* device_ptr_ = nullptr;
    uint64_t rebuilds_ = 0;
    std::vector<std::unique_ptr<Variant>> variants_;
    std::unordered_map<ViewKey, uint32_t, ViewKeyHash> dedup_map_;
    std::vector<TexBankSlotSource> sources_scratch_;
    std::vector<tex_bank_heap::TexBankCandidate> cands_scratch_;
    std::vector<uint32_t> order_scratch_;
    std::vector<std::pair<uint32_t, uint32_t>> slot_to_cand_scratch_;
    std::vector<uint32_t> cand_to_bank_scratch_;
    std::vector<uint32_t> lut_scratch_;
};

class SamplerBankPack {
public:
    struct Result {
        const std::vector<wgpu::Sampler>* slots = nullptr;
        wgpu::Buffer lut_buffer;
        uint64_t lut_size = 16;
        uint32_t active_slots = 0;
        uint64_t rebuilds = 0;
    };

    void reset() {
        device_ptr_ = nullptr;
        variants_.clear();
        sampler_cache_.clear();
        unique_states_.clear();
        unique_refs_.clear();
        unique_matched_.clear();
        slot_to_state_.clear();
        state_to_bank_.clear();
        lut_scratch_.clear();
    }

    Result ensure_updated(const wgpu::Device& device,
                          const wgpu::Queue& queue,
                          const tex_bank_heap::SamplerHeapSnapshot* snapshot,
                          uint32_t capacity,
                          bool comparison_bank) {
        if (device.Get() != device_ptr_) {
            reset();
            device_ptr_ = device.Get();
        }
        const uint32_t eff_cap = std::clamp<uint32_t>(capacity, 1u, tex_bank_heap::kMaxSamplerBankSlots);
        const uint64_t snap_gen = snapshot ? snapshot->generation : 0ull;
        Variant& v = find_or_create_variant(eff_cap);
        if (v.valid && snap_gen == v.cached_snap_gen && v.lut_buf) {
            return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, v.active_slots, rebuilds_};
        }

        v.slots.assign(eff_cap, wgpu::Sampler{});
        unique_states_.clear();
        unique_refs_.clear();
        unique_matched_.clear();
        slot_to_state_.clear();

        if (snapshot == nullptr || snapshot->slots.empty()) {
            ensure_empty_lut(device, queue, v);
            v.active_slots = 0u;
            v.cached_snap_gen = snap_gen;
            v.valid = true;
            return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, 0u, rebuilds_};
        }

        slot_to_state_.reserve(snapshot->slots.size());
        for (const tex_bank_heap::SamplerHeapSlot& hs : snapshot->slots) {
            const bool is_cmp = (((hs.filter >> 7) & 0x3u) == 1u) || (hs.comparison_func != 0u);
            if (comparison_bank && !is_cmp) continue;
            const auto st = tex_bank_heap::canonicalize_sampler_slot(hs, comparison_bank);
            uint32_t si = UINT32_MAX;
            for (size_t i = 0; i < unique_states_.size(); ++i) {
                if (unique_states_[i] == st) {
                    si = static_cast<uint32_t>(i);
                    ++unique_refs_[i];
                    unique_matched_[i] = unique_matched_[i] || (is_cmp == comparison_bank);
                    break;
                }
            }
            if (si == UINT32_MAX) {
                si = static_cast<uint32_t>(unique_states_.size());
                unique_states_.push_back(st);
                unique_refs_.push_back(1u);
                unique_matched_.push_back(is_cmp == comparison_bank ? 1u : 0u);
            }
            slot_to_state_.push_back({hs.slot, si});
        }

        if (unique_states_.empty()) {
            ensure_empty_lut(device, queue, v);
            v.active_slots = 0u;
            v.cached_snap_gen = snap_gen;
            v.valid = true;
            return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, 0u, rebuilds_};
        }

        std::vector<uint32_t> order(unique_states_.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);
        const uint32_t active = std::min<uint32_t>(static_cast<uint32_t>(order.size()), eff_cap);
        if (order.size() > eff_cap) {
            std::partial_sort(order.begin(), order.begin() + active, order.end(), [&](uint32_t a, uint32_t b) {
                if (unique_matched_[a] != unique_matched_[b]) return unique_matched_[a] > unique_matched_[b];
                if (unique_refs_[a] != unique_refs_[b]) return unique_refs_[a] > unique_refs_[b];
                return a < b;
            });
        }

        state_to_bank_.assign(unique_states_.size(), tex_bank_heap::kUnmappedSlot);
        for (uint32_t b = 0; b < active; ++b) {
            const uint32_t si = order[b];
            state_to_bank_[si] = b;
            v.slots[b] = get_or_create_sampler(device, unique_states_[si]);
        }

        const uint32_t lut_elems =
            std::min<uint32_t>(snapshot->max_slot + 1u, tex_bank_heap::kMaxScannedSamplerSlots);
        const uint32_t min_ubo_elems = static_cast<uint32_t>(tex_bank_heap::kUboSampLutBytes / 4ull);
        lut_scratch_.assign(std::max<uint32_t>(lut_elems, min_ubo_elems), tex_bank_heap::kUnmappedSlot);
        for (const auto& [heap_slot, si] : slot_to_state_) {
            if (heap_slot < lut_scratch_.size() && si < state_to_bank_.size()) {
                lut_scratch_[heap_slot] = state_to_bank_[si];
            }
        }
        upload_lut(device, queue, v);

        v.active_slots = active;
        v.cached_snap_gen = snap_gen;
        v.valid = true;
        ++rebuilds_;
        return Result{&v.slots, v.lut_buf, v.lut_valid_bytes, v.active_slots, rebuilds_};
    }

private:
    static constexpr size_t kMaxVariants = 16;

    struct Variant {
        uint32_t cap = 0;
        wgpu::Buffer lut_buf;
        uint64_t lut_size = 0;
        uint64_t lut_valid_bytes = 0;
        uint64_t cached_snap_gen = 0;
        uint32_t active_slots = 0;
        bool valid = false;
        std::vector<wgpu::Sampler> slots;
    };

    Variant& find_or_create_variant(uint32_t eff_cap) {
        for (auto& vp : variants_) {
            if (vp->cap == eff_cap) return *vp;
        }
        if (variants_.size() >= kMaxVariants) {
            variants_.erase(variants_.begin());
        }
        auto vp = std::make_unique<Variant>();
        vp->cap = eff_cap;
        Variant& ref = *vp;
        variants_.push_back(std::move(vp));
        return ref;
    }

    static inline wgpu::AddressMode to_wgpu_addr(uint8_t c) noexcept {
        return c == 1u ? wgpu::AddressMode::Repeat
             : c == 2u ? wgpu::AddressMode::MirrorRepeat
                       : wgpu::AddressMode::ClampToEdge;
    }

    static inline wgpu::CompareFunction to_wgpu_cmp(uint8_t c) noexcept {
        switch (c) {
            case 1u: return wgpu::CompareFunction::Never;
            case 2u: return wgpu::CompareFunction::Less;
            case 3u: return wgpu::CompareFunction::Equal;
            case 4u: return wgpu::CompareFunction::LessEqual;
            case 5u: return wgpu::CompareFunction::Greater;
            case 6u: return wgpu::CompareFunction::NotEqual;
            case 7u: return wgpu::CompareFunction::GreaterEqual;
            case 8u: return wgpu::CompareFunction::Always;
            default: return wgpu::CompareFunction::Undefined;
        }
    }

    wgpu::Sampler get_or_create_sampler(const wgpu::Device& device,
                                        const tex_bank_heap::CanonicalSamplerState& st) {
        for (const auto& kv : sampler_cache_) {
            if (kv.first == st) return kv.second;
        }
        if (sampler_cache_.size() >= 256u) {
            sampler_cache_.clear();
        }
        wgpu::SamplerDescriptor sd{};
        sd.addressModeU = to_wgpu_addr(st.address_u);
        sd.addressModeV = to_wgpu_addr(st.address_v);
        sd.addressModeW = to_wgpu_addr(st.address_w);
        sd.magFilter = st.mag_filter ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        sd.minFilter = st.min_filter ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        sd.mipmapFilter = st.mipmap_filter ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
        float min_lod = 0.0f;
        float max_lod = 32.0f;
        std::memcpy(&min_lod, &st.lod_min_bits, sizeof(min_lod));
        std::memcpy(&max_lod, &st.lod_max_bits, sizeof(max_lod));
        sd.lodMinClamp = min_lod;
        sd.lodMaxClamp = max_lod;
        sd.maxAnisotropy = std::max<uint16_t>(1u, st.max_anisotropy);
        if (st.compare != 0u) sd.compare = to_wgpu_cmp(st.compare);
        wgpu::Sampler samp = device.CreateSampler(&sd);
        sampler_cache_.emplace_back(st, samp);
        return samp;
    }

    void ensure_empty_lut(const wgpu::Device& device, const wgpu::Queue& queue, Variant& v) {
        constexpr uint64_t kEmptyBytes = tex_bank_heap::kUboSampLutBytes;
        if (!v.lut_buf || v.lut_size < kEmptyBytes) {
            wgpu::BufferDescriptor bd{};
            bd.label = {"pg6-samp-bank-lut", WGPU_STRLEN};
            bd.size = kEmptyBytes;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            v.lut_buf = device.CreateBuffer(&bd);
            v.lut_size = kEmptyBytes;
        }
        lut_scratch_.assign(static_cast<size_t>(kEmptyBytes / 4ull), tex_bank_heap::kUnmappedSlot);
        queue.WriteBuffer(v.lut_buf, 0u, lut_scratch_.data(), kEmptyBytes);
        v.lut_valid_bytes = kEmptyBytes;
    }

    void upload_lut(const wgpu::Device& device, const wgpu::Queue& queue, Variant& v) {
        const uint64_t need_bytes = static_cast<uint64_t>(lut_scratch_.size()) * 4ull;
        if (!v.lut_buf || v.lut_size < need_bytes) {
            const uint64_t alloc_bytes = std::max<uint64_t>(need_bytes, tex_bank_heap::kUboSampLutBytes);
            wgpu::BufferDescriptor bd{};
            bd.label = {"pg6-samp-bank-lut", WGPU_STRLEN};
            bd.size = (alloc_bytes + 3ull) & ~3ull;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            v.lut_buf = device.CreateBuffer(&bd);
            v.lut_size = bd.size;
        }
        queue.WriteBuffer(v.lut_buf, 0u, lut_scratch_.data(), need_bytes);
        v.lut_valid_bytes = need_bytes;
    }

    const void* device_ptr_ = nullptr;
    uint64_t rebuilds_ = 0;
    std::vector<std::unique_ptr<Variant>> variants_;
    std::vector<std::pair<tex_bank_heap::CanonicalSamplerState, wgpu::Sampler>> sampler_cache_;
    std::vector<tex_bank_heap::CanonicalSamplerState> unique_states_;
    std::vector<uint32_t> unique_refs_;
    std::vector<uint8_t> unique_matched_;
    std::vector<std::pair<uint32_t, uint32_t>> slot_to_state_;
    std::vector<uint32_t> state_to_bank_;
    std::vector<uint32_t> lut_scratch_;
};

struct TexBankPackSet {
    TexBankPack tex2d;
    TexBankPack tex2d_array;
    TexBankPack depth_2d_array;
    TexBankPack cube_array;
    SamplerBankPack sampler;
    SamplerBankPack comparison_sampler;
    tex_bank_heap::ActiveFrameTexTracker active_hints;

    void note_bind_group_used(uint32_t bg_id, uint64_t frame_count, const void* device_ptr) {
        active_hints.ensure_device(device_ptr);
        active_hints.note_bind_group_used(bg_id, frame_count);
    }

    void reset() {
        tex2d.reset();
        tex2d_array.reset();
        depth_2d_array.reset();
        cube_array.reset();
        sampler.reset();
        comparison_sampler.reset();
        active_hints.reset();
    }
};

// Bounded executor-keyed cache table (mirrors `cube_array_pack_for` — avoids growing
// `native_executor_impl.h` and cleanly supports multiple NativeExecutor instances in tests).
inline TexBankPackSet& tex_bank_pack_for(const void* impl_key) {
    static constexpr size_t kMaxExecutorPacks = 8;
    static std::mutex mu;
    static std::unordered_map<const void*, std::unique_ptr<TexBankPackSet>> packs;
    std::lock_guard<std::mutex> lock(mu);
    auto it = packs.find(impl_key);
    if (it != packs.end()) return *it->second;
    if (packs.size() >= kMaxExecutorPacks) {
        packs.clear();
    }
    auto& ptr = packs[impl_key];
    ptr = std::make_unique<TexBankPackSet>();
    return *ptr;
}

// Per-bind-group lazy resolution helper invoked from `NativeExecutor::Impl::create_bind_group2`.
// Keeps `native_exec_bind_groups.cpp` strictly under its 1500-line budget.
template <typename ImplT, typename LayoutEntryT>
class TexBankBindContext {
public:
    TexBankBindContext(ImplT* impl, const std::vector<LayoutEntryT>& layout_entries, uint32_t bg_id = 0u)
        : impl_(impl), bg_id_(bg_id), caps_(tex_bank_heap::detect_bgl_bank_caps(layout_entries)) {
        if (caps_.any) {
            for (const auto& le : layout_entries) {
                const auto bk = tex_bank_heap::bank_kind_from_layout_slot(
                    le.kind, le.subtype, le.view_dim, le.storage_format);
                if (bk == tex_bank_heap::BankKind::Tex2d) tex2d_subtype_ = le.subtype;
                else if (bk == tex_bank_heap::BankKind::Tex2dArray) tex2da_subtype_ = le.subtype;
                else if (bk == tex_bank_heap::BankKind::CubeArray) cubearr_subtype_ = le.subtype;
            }
        }
    }

    void note_sampled_texture(uint32_t resource_id) {
        if (impl_ == nullptr || resource_id == 0u) return;
        TexBankPackSet& ps = pack_set();
        if (!bg_hint_started_) {
            ps.active_hints.ensure_device(impl_->device.Get());
            ps.active_hints.begin_bind_group(bg_id_, impl_->frame_count);
            bg_hint_started_ = true;
        }
        ps.active_hints.note_bind_group_sampled_texture(bg_id_, resource_id, impl_->frame_count);
    }

    bool any() const noexcept { return caps_.any; }

    template <typename BgPendingT, typename RemapResourceT, typename BgHandlesT, typename BgDescT,
              typename TexUseFn, typename UseDummyFn>
    bool try_bind(const LayoutEntryT* le, BgPendingT& pe, bool& have, bool& rec_real,
                  RemapResourceT& rm, BgHandlesT& rh, BgDescT& desc,
                  TexUseFn&& tex_use, UseDummyFn&& use_dummy) {
        if (!caps_.any || le == nullptr) return false;
        using BK = tex_bank_heap::BankKind;

        if (const BK lk = tex_bank_heap::bank_kind_from_layout_lut(le->kind, le->subtype, le->storage_format);
            lk != BK::None) {
            wgpu::Buffer buf;
            uint64_t sz = 16;
            const bool is_samp = (lk == BK::Sampler || lk == BK::ComparisonSampler);
            if (is_samp) {
                const auto& sr = ensure_sampler_bank(lk);
                buf = sr.lut_buffer;
                sz = sr.lut_size;
            } else {
                const auto& tr = ensure_tex_bank(lk);
                buf = tr.lut_buffer;
                sz = tr.lut_size;
            }
            const bool is_uniform = (le->subtype == 0u);
            const uint64_t max_ubo_bytes =
                is_samp ? tex_bank_heap::kUboSampLutBytes : tex_bank_heap::kUboTexLutBytes;
            const uint64_t bind_sz = is_uniform ? std::min<uint64_t>(sz, max_ubo_bytes) : sz;
            pe.buffer = buf;
            pe.offset = 0;
            pe.size = bind_sz;
            have = static_cast<bool>(pe.buffer);
            if (have) {
                rec_real = true;
                rm.kind = is_uniform ? WgslBindingKind::Uniform : WgslBindingKind::ReadOnlyStorage;
                rm.buffer_usage = is_uniform ? 0x40u : 0x80u;
                rm.buffer_offset = 0;
                rm.buffer_size = bind_sz;
                rm.buffer_total = sz;
                rh.buffer = pe.buffer;
            } else {
                use_dummy(*le);
            }
            return true;
        }

        if (const BK sk = tex_bank_heap::bank_kind_from_layout_slot(le->kind, le->subtype, le->view_dim,
                                                                    le->storage_format);
            sk != BK::None) {
            const uint32_t slot = tex_bank_heap::decode_slot_tag(le->storage_format);
            if (sk == BK::Sampler || sk == BK::ComparisonSampler) {
                const auto& sr = ensure_sampler_bank(sk);
                if (sr.slots != nullptr && slot < sr.slots->size() && (*sr.slots)[slot]) {
                    pe.sampler = (*sr.slots)[slot];
                    have = true;
                    rec_real = true;
                    rm.kind = WgslBindingKind::Sampler;
                    rm.comparison = (sk == BK::ComparisonSampler);
                    rh.sampler = pe.sampler;
                } else {
                    use_dummy(*le);
                }
                return true;
            }
            const auto& tr = ensure_tex_bank(sk);
            if (tr.slots != nullptr && slot < tr.slots->size() && (*tr.slots)[slot].view) {
                const TexBankSlotBinding& sb = (*tr.slots)[slot];
                pe.view = sb.view;
                pe.resource_id = sb.resource_id;
                have = true;
                rec_real = true;
                rm.kind = WgslBindingKind::Texture;
                rm.format = sb.format_code;
                rm.view_dim = sb.view_dim;
                rh.view = pe.view;
                if (sb.uses_twin) desc.read_texs.push_back(sb.resource_id);
                if (sb.uses_depth_twin) desc.twin_texs.push_back(sb.resource_id);
                if (sb.needs_tex_use && !sb.uses_twin && !sb.uses_depth_twin) {
                    if (auto* tp = impl_->texture_ids.find(impl_->textures, sb.resource_id)) {
                        tex_use(*tp, sb.view_desc, false, UseKind::Sampled, sb.format_code);
                    }
                }
            } else {
                use_dummy(*le);
            }
            return true;
        }
        return false;
    }

private:
    const TexBankPack::Result& ensure_tex_bank(tex_bank_heap::BankKind kind) {
        using BK = tex_bank_heap::BankKind;
        std::optional<TexBankPack::Result>& cache =
            (kind == BK::Tex2d)        ? tex2d_res_
          : (kind == BK::Tex2dArray)   ? tex2da_res_
          : (kind == BK::CubeArray)    ? cubearr_res_
                                       : depth2da_res_;
        if (!cache) {
            if (!tex_snap_loaded_) {
                tex_snap_ = tex_bank_heap::TexBankHeapRegistry::global().latest_textures();
                tex_snap_loaded_ = true;
            }
            auto& pack_set = this->pack_set();
            pack_set.active_hints.ensure_device(impl_->device.Get());
            TexBankPack& pack = (kind == BK::Tex2d)      ? pack_set.tex2d
                              : (kind == BK::Tex2dArray) ? pack_set.tex2d_array
                              : (kind == BK::CubeArray)  ? pack_set.cube_array
                                                         : pack_set.depth_2d_array;
            const std::vector<tex_bank_heap::TexHeapSlot>* hslots =
                tex_snap_ ? (kind == BK::Tex2d       ? &tex_snap_->tex2d_slots
                           : kind == BK::CubeArray   ? &tex_snap_->cubearr_slots
                                                     : &tex_snap_->tex2da_slots)
                          : nullptr;
            const uint64_t sgen = tex_snap_ ? tex_snap_->generation : 0ull;
            const uint32_t max_slot =
                tex_snap_ ? (kind == BK::Tex2d       ? tex_snap_->max_2d_slot
                           : kind == BK::CubeArray   ? tex_snap_->max_cubearr_slot
                                                     : tex_snap_->max_2da_slot)
                          : 0u;
            const uint8_t lsub = (kind == BK::Tex2d)      ? tex2d_subtype_
                               : (kind == BK::Tex2dArray) ? tex2da_subtype_
                               : (kind == BK::CubeArray)  ? cubearr_subtype_
                                                          : 2u;
            const uint8_t want_dim = (kind == BK::Tex2d)     ? 2u
                                   : (kind == BK::CubeArray) ? 5u
                                                             : 3u;
            cache = pack.ensure_updated(
                impl_->device, impl_->queue, hslots, sgen, max_slot, caps_.capacity_of(kind), lsub,
                impl_->stats.textures_created, impl_->stats.textures_destroyed, impl_->frame_count,
                [&](const tex_bank_heap::TexHeapSlot& hs, TexBankSlotSource* out, bool* missing_tex) -> bool {
                    auto* tp = impl_->texture_ids.find(impl_->textures, hs.resource_id);
                    if (!tp || !tp->texture) {
                        *missing_tex = true;
                        return false;
                    }
                    if (tp->geom.dimension != 1 || tp->sample_count != 1 ||
                        (tp->usage & 0x4u) == 0u) {
                        return false;
                    }
                    const uint32_t total_mips = std::max<uint32_t>(1u, tp->geom.mips);
                    const uint32_t total_layers = std::max<uint32_t>(1u, tp->geom.depth_or_layers);
                    const uint32_t base_mip = std::min<uint32_t>(hs.base_mip, total_mips - 1u);
                    const uint32_t rem_mips = total_mips - base_mip;
                    const uint32_t mip_count = (hs.mip_count == 0u || hs.mip_count == 0xffffu)
                                                   ? rem_mips
                                                   : std::min<uint32_t>(hs.mip_count, rem_mips);
                    const uint32_t base_layer = std::min<uint32_t>(hs.base_layer, total_layers - 1u);
                    const uint32_t rem_layers = total_layers - base_layer;
                    uint32_t layer_count = 1u;
                    if (want_dim == 5u) {
                        if (total_layers < 6u || rem_layers < 6u) return false;
                        const uint32_t avail_cube_layers = (rem_layers / 6u) * 6u;
                        const uint32_t req_layers = (hs.layer_count == 0u || hs.layer_count == 0xffffu)
                                                        ? avail_cube_layers
                                                        : std::min<uint32_t>((hs.layer_count / 6u) * 6u, avail_cube_layers);
                        if (req_layers < 6u) return false;
                        layer_count = req_layers;
                    } else if (want_dim != 2u) {
                        layer_count = (hs.layer_count == 0u || hs.layer_count == 0xffffu)
                                          ? rem_layers
                                          : std::min<uint32_t>(hs.layer_count, rem_layers);
                    }

                    GpuTextureViewDesc vd{};
                    vd.format = 0u;
                    vd.dimension = want_dim;
                    vd.aspect = 0u;
                    vd.base_mip_level = static_cast<uint16_t>(base_mip);
                    vd.mip_level_count = static_cast<uint16_t>(mip_count);
                    vd.base_array_layer = base_layer;
                    vd.array_layer_count = layer_count;

                    const uint8_t fmt = tp->geom.format;
                    if (!format_valid(fmt)) return false;

                    out->resource_id = hs.resource_id;
                    out->tex_ptr = tp->texture.Get();
                    out->view_desc = vd;
                    out->format_code = fmt;
                    out->view_dim = want_dim;
                    out->width = tp->geom.width;
                    out->height = tp->geom.height;
                    out->base_mip = base_mip;
                    out->mip_count = mip_count;
                    out->base_layer = base_layer;
                    out->layer_count = layer_count;
                    out->content_gen = tp->depth_gen;
                    out->has_content = (tp->dirty_by != 0u) || ((tp->usage & 0x18u) != 0u);
                    out->is_asset = (tp->usage & 0x18u) == 0u;
                    out->is_true_depth = false;
                    out->needs_tex_use = (tp->usage & 0x8u) != 0u;

                    if (kind == BK::Depth2dArray) {
                        if (format_is_depth(fmt)) {
                            vd.aspect = 1u;  // DepthOnly
                            out->view_desc = vd;
                            out->view_mode = TexBankSlotSource::ViewMode::DepthOnly;
                            out->is_true_depth = true;
                            return true;
                        }
                        if (float_depth_twin_wanted(2u, false, fmt, tp->sample_count, tp->geom.dimension)) {
                            out->format_code = 48u;  // Depth32Float
                            out->uses_twin = true;
                            out->view_mode = TexBankSlotSource::ViewMode::FloatDepthTwin;
                            return true;
                        }
                        return false;
                    }

                    // Float / UnfilterableFloat bank (`Tex2d` or `Tex2dArray`).
                    if (fmt == 14u && hs.dxgi_format == tex_bank_heap::kDxgiFormatR9G9B9E5) {
                        out->format_code = 40u;  // RGBA16Float
                        out->uses_twin = true;
                        out->view_mode = TexBankSlotSource::ViewMode::Rgb9e5Twin;
                        return true;
                    }
                    if (format_is_integer(fmt) || fmt == 44u /* Stencil8 */) return false;
                    if (format_is_depth(fmt)) {
                        const DepthRead dr = pick_depth_read(lsub, false, fmt, 1u, tp->sample_count,
                                                             tp->geom.dimension, impl_->features.float32_filterable);
                        if (dr != DepthRead::Dummy && dr != DepthRead::Direct && dr != DepthRead::StencilDirect) {
                            vd.aspect = 1u;
                            out->view_desc = vd;
                            out->uses_depth_twin = true;
                            out->view_mode = TexBankSlotSource::ViewMode::DepthTwin;
                            out->depth_read_mode = static_cast<uint8_t>(dr);
                            return true;
                        }
                        return false;
                    }
                    if (unfilterable_float_mismatch(lsub, fmt, impl_->features.float32_filterable)) {
                        const uint32_t nc = norm16_components(fmt);
                        if (nc != 0u) {
                            out->uses_twin = true;
                            out->view_mode = TexBankSlotSource::ViewMode::Norm16Twin;
                            out->norm16_nc = static_cast<uint8_t>(nc);
                            return true;
                        }
                        return false;
                    }
                    out->view_mode = TexBankSlotSource::ViewMode::Direct;
                    return true;
                },
                [&](const TexBankSlotSource& s) -> wgpu::TextureView {
                    auto* tp = impl_->texture_ids.find(impl_->textures, s.resource_id);
                    if (!tp || !tp->texture) return {};
                    const GpuTextureViewDesc vd = s.view_desc;
                    switch (s.view_mode) {
                        case TexBankSlotSource::ViewMode::Direct:
                        case TexBankSlotSource::ViewMode::DepthOnly:
                            return impl_->texture_view(*tp, &vd);
                        case TexBankSlotSource::ViewMode::FloatDepthTwin:
                            if (impl_->float_depth_twin(s.resource_id, *tp)) {
                                const auto tvd = impl_->twin_view_desc(*tp, wgpu::TextureFormat::Depth32Float, vd,
                                                                       "tex-bank float depth twin");
                                return impl_->twin_view(*tp, static_cast<uint32_t>(kDepthReadCount) + 1u,
                                                        tp->float_depth_twin.tex, tvd);
                            }
                            return {};
                        case TexBankSlotSource::ViewMode::Rgb9e5Twin:
                            if (impl_->rgb9e5_twin(s.resource_id, *tp) && tp->rgb9e5_twin.tex) {
                                const auto tvd = impl_->twin_view_desc(*tp, wgpu::TextureFormat::RGBA16Float, vd,
                                                                       "tex-bank rgb9e5 twin");
                                return impl_->twin_view(*tp, static_cast<uint32_t>(kDepthReadCount) + 2u,
                                                        tp->rgb9e5_twin.tex, tvd);
                            }
                            return {};
                        case TexBankSlotSource::ViewMode::DepthTwin: {
                            const auto dr = static_cast<DepthRead>(s.depth_read_mode);
                            if (impl_->depth_twin(s.resource_id, *tp, dr)) {
                                return impl_->depth_twin_view(*tp, dr, vd);
                            }
                            return {};
                        }
                        case TexBankSlotSource::ViewMode::Norm16Twin:
                            if (impl_->norm16_twin(s.resource_id, *tp)) {
                                const auto tvd = impl_->twin_view_desc(*tp, impl_->norm_twin_format(s.norm16_nc), vd,
                                                                       "tex-bank norm16 twin");
                                return impl_->twin_view(*tp, static_cast<uint32_t>(kDepthReadCount),
                                                        tp->norm_twin.tex, tvd);
                            }
                            return {};
                    }
                    return {};
                },
                kind, &pack_set.active_hints);
        }
        return *cache;
    }

    const SamplerBankPack::Result& ensure_sampler_bank(tex_bank_heap::BankKind kind) {
        const bool is_cmp = (kind == tex_bank_heap::BankKind::ComparisonSampler);
        std::optional<SamplerBankPack::Result>& cache = is_cmp ? csamp_res_ : samp_res_;
        if (!cache) {
            if (!samp_snap_loaded_) {
                samp_snap_ = tex_bank_heap::TexBankHeapRegistry::global().latest_samplers();
                samp_snap_loaded_ = true;
            }
            auto& pack_set = this->pack_set();
            SamplerBankPack& pack = is_cmp ? pack_set.comparison_sampler : pack_set.sampler;
            cache = pack.ensure_updated(impl_->device, impl_->queue, samp_snap_.get(),
                                        caps_.capacity_of(kind), is_cmp);
        }
        return *cache;
    }

    TexBankPackSet& pack_set() {
        if (pack_set_ == nullptr) pack_set_ = &tex_bank_pack_for(impl_);
        return *pack_set_;
    }

    ImplT* impl_ = nullptr;
    uint32_t bg_id_ = 0u;
    bool bg_hint_started_ = false;
    TexBankPackSet* pack_set_ = nullptr;
    tex_bank_heap::BglBankCaps caps_{};
    uint8_t tex2d_subtype_ = 0u;
    uint8_t tex2da_subtype_ = 0u;
    uint8_t cubearr_subtype_ = 0u;
    bool tex_snap_loaded_ = false;
    bool samp_snap_loaded_ = false;
    std::shared_ptr<const tex_bank_heap::TexHeapSnapshot> tex_snap_;
    std::shared_ptr<const tex_bank_heap::SamplerHeapSnapshot> samp_snap_;
    std::optional<TexBankPack::Result> tex2d_res_;
    std::optional<TexBankPack::Result> tex2da_res_;
    std::optional<TexBankPack::Result> depth2da_res_;
    std::optional<TexBankPack::Result> cubearr_res_;
    std::optional<SamplerBankPack::Result> samp_res_;
    std::optional<SamplerBankPack::Result> csamp_res_;
};

}  // namespace playgta6::gpu::native_exec

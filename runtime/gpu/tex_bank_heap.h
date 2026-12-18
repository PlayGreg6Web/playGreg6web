#pragma once
// Standard WebGPU 1.0 Bindless Texture & Sampler Bank Heap Directory (Wave 10 Track 4).
//
// Bridges SM 6.6 `ResourceDescriptorHeap` (2D / 2D-Array / Depth-2D-Array SRVs) and
// `SamplerDescriptorHeap` (filtering / comparison samplers) from `descriptor_heap.cpp` to
// `native_exec_bind_groups.cpp` using 100% core WebGPU 1.0 (zero vendor extensions, zero ABI
// changes, 100% lossless zero-copy native textures/mips/formats).
//
// Layout tagging contract (standard WebGPU 1.0 — Dawn's `to_wgpu_layout_entry` ignores
// `LayoutEntry::storage_format` for Buffer, Sampler, and Sampled Texture entries):
// - Companion LUT read-only storage entry (`kind == 0`, `subtype == 2`):
//   `GpuBindGroupLayoutEntry::storage_format` carries `kLutTag*` (1..5), leaving
//   `cube_array_heap::kCubeArrayLutViewDimTag` (5 on `view_dimension`, `storage_format == 0`)
//   completely untouched.
// - Bank slot entries (`kind == 2` Sampled Texture or `kind == 1` Sampler):
//   `GpuBindGroupLayoutEntry::storage_format` carries `kSlotTagBase | slot` (`0x80..0xBF` for
//   slots `0..63`), leaving `cube_array_heap::kCubeArrayHeapStorageFormatTag` (`1u`) untouched.
//   The bank kind is uniquely identified by `(kind, subtype, view_dim)`.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace playgta6::gpu::tex_bank_heap {

enum class BankKind : uint8_t {
    None = 0,
    Tex2d = 1,
    Tex2dArray = 2,
    Sampler = 3,
    ComparisonSampler = 4,
    Depth2dArray = 5,
    CubeArray = 6,
};

// Maximum bank capacities supported by the runtime (shader BGL chooses exact K <= max).
inline constexpr uint32_t kMaxTexBankSlots = 64u;
inline constexpr uint32_t kMaxSamplerBankSlots = 16u;

// Recommended default bank sizes (matching the shader/runtime contract).
inline constexpr uint32_t kDefaultTex2dBankSlots = 32u;
inline constexpr uint32_t kDefaultTex2dArrayBankSlots = 16u;
inline constexpr uint32_t kDefaultCubeArrayBankSlots = 4u;
inline constexpr uint32_t kDefaultSamplerBankSlots = 8u;

// UBO-backed LUT binding byte sizes (16-byte stride `array<vec4<u32>, N>` within WebGPU 64 KiB cap).
inline constexpr uint64_t kUboTexLutBytes = 65536ull;   // 4096 vec4<u32> = 16,384 heap slots
inline constexpr uint64_t kUboSampLutBytes = 8192ull;   //  512 vec4<u32> =  2,048 sampler slots

// `GpuBindGroupLayoutEntry::storage_format` tags for ReadOnlyStorage / Uniform LUT bindings.
inline constexpr uint8_t kLutTagTex2d = 1u;
inline constexpr uint8_t kLutTagTex2dArray = 2u;
inline constexpr uint8_t kLutTagSampler = 3u;
inline constexpr uint8_t kLutTagComparisonSampler = 4u;
inline constexpr uint8_t kLutTagDepth2dArray = 5u;
inline constexpr uint8_t kLutTagCubeArray = 6u;

// `GpuBindGroupLayoutEntry::storage_format` tag base for individual bank slot bindings.
// Slots 0..63 map to 0x80..0xBF (disjoint from 0 and kCubeArrayHeapStorageFormatTag == 1).
inline constexpr uint8_t kSlotTagBase = 0x80u;

// Sentinel written into LUT buffers for unmapped/out-of-bank descriptor heap slots.
inline constexpr uint32_t kUnmappedSlot = 0xFFFFFFFFu;

// Maximum heap slots scanned when building directory snapshots.
inline constexpr uint32_t kMaxScannedHeapSlots = 131072u;
inline constexpr uint32_t kMaxScannedSamplerSlots = 2048u;

// GFX10 T# `SQ_RSRC_IMG_*` type codes (`(dword3 >> 28)`, gfx10_descriptors.h).
inline constexpr uint32_t kGfx10ImageType2D = 9u;
inline constexpr uint32_t kGfx10ImageTypeCube = 11u;
inline constexpr uint32_t kGfx10ImageType2DArray = 13u;

// DXGI_FORMAT_R9G9B9E5_SHAREDEXP (for lossless RGB9E5 twin selection on R32_UINT textures).
inline constexpr uint32_t kDxgiFormatR9G9B9E5 = 67u;

inline constexpr BankKind parse_bank_kind(std::string_view s) noexcept {
    if (s == "2d") return BankKind::Tex2d;
    if (s == "2d-array") return BankKind::Tex2dArray;
    if (s == "sampler") return BankKind::Sampler;
    if (s == "comparison-sampler") return BankKind::ComparisonSampler;
    if (s == "depth-2d-array") return BankKind::Depth2dArray;
    if (s == "cube-array") return BankKind::CubeArray;
    return BankKind::None;
}

inline constexpr const char* bank_kind_name(BankKind k) noexcept {
    switch (k) {
        case BankKind::Tex2d: return "2d";
        case BankKind::Tex2dArray: return "2d-array";
        case BankKind::Sampler: return "sampler";
        case BankKind::ComparisonSampler: return "comparison-sampler";
        case BankKind::Depth2dArray: return "depth-2d-array";
        case BankKind::CubeArray: return "cube-array";
        case BankKind::None: break;
    }
    return "none";
}

inline constexpr uint32_t max_slots_for_kind(BankKind k) noexcept {
    switch (k) {
        case BankKind::Tex2d:
        case BankKind::Tex2dArray:
        case BankKind::Depth2dArray:
        case BankKind::CubeArray:
            return kMaxTexBankSlots;
        case BankKind::Sampler:
        case BankKind::ComparisonSampler:
            return kMaxSamplerBankSlots;
        case BankKind::None:
            break;
    }
    return 0u;
}

inline constexpr uint8_t lut_tag_for_kind(BankKind k) noexcept {
    switch (k) {
        case BankKind::Tex2d: return kLutTagTex2d;
        case BankKind::Tex2dArray: return kLutTagTex2dArray;
        case BankKind::Sampler: return kLutTagSampler;
        case BankKind::ComparisonSampler: return kLutTagComparisonSampler;
        case BankKind::Depth2dArray: return kLutTagDepth2dArray;
        case BankKind::CubeArray: return kLutTagCubeArray;
        case BankKind::None: break;
    }
    return 0u;
}

inline constexpr BankKind bank_kind_from_lut_tag(uint8_t tag) noexcept {
    switch (tag) {
        case kLutTagTex2d: return BankKind::Tex2d;
        case kLutTagTex2dArray: return BankKind::Tex2dArray;
        case kLutTagSampler: return BankKind::Sampler;
        case kLutTagComparisonSampler: return BankKind::ComparisonSampler;
        case kLutTagDepth2dArray: return BankKind::Depth2dArray;
        case kLutTagCubeArray: return BankKind::CubeArray;
        default: return BankKind::None;
    }
}

inline constexpr uint8_t encode_slot_tag(uint32_t slot) noexcept {
    return slot < kMaxTexBankSlots ? static_cast<uint8_t>(kSlotTagBase | slot) : 0u;
}

inline constexpr bool is_slot_tag(uint8_t sf) noexcept {
    return sf >= kSlotTagBase && sf < static_cast<uint8_t>(kSlotTagBase + kMaxTexBankSlots);
}

inline constexpr uint32_t decode_slot_tag(uint8_t sf) noexcept {
    return is_slot_tag(sf) ? static_cast<uint32_t>(sf - kSlotTagBase) : kUnmappedSlot;
}

// Identifies a LUT entry in `LayoutEntry` (`kind == 0`, `subtype == 2` ReadOnlyStorage or `0` Uniform).
inline constexpr BankKind bank_kind_from_layout_lut(uint8_t kind, uint8_t subtype, uint8_t storage_format) noexcept {
    if (kind != 0u || (subtype != 2u && subtype != 0u)) return BankKind::None;
    return bank_kind_from_lut_tag(storage_format);
}

// Identifies a bank slot entry in `LayoutEntry` (`kind == 1` Sampler or `kind == 2` Texture).
inline constexpr BankKind bank_kind_from_layout_slot(uint8_t kind, uint8_t subtype, uint8_t view_dim,
                                                     uint8_t storage_format) noexcept {
    if (!is_slot_tag(storage_format)) return BankKind::None;
    const uint32_t slot = decode_slot_tag(storage_format);
    if (kind == 2u) {
        if (view_dim == 2u && subtype <= 1u) return BankKind::Tex2d;
        if (view_dim == 3u && subtype <= 1u) return BankKind::Tex2dArray;
        if (view_dim == 3u && subtype == 2u) return BankKind::Depth2dArray;
        if (view_dim == 5u && subtype <= 1u) return BankKind::CubeArray;
    } else if (kind == 1u && slot < kMaxSamplerBankSlots) {
        return subtype == 2u ? BankKind::ComparisonSampler : BankKind::Sampler;
    }
    return BankKind::None;
}

// Validates that a reflected binding's kind/view_dimension/sample_type match `tex_bank_slot`.
// `binding_kind`: 3 = Texture, 5 = Sampler, 6 = ComparisonSampler (ReflectedBindingKind values).
// `view_dim`: GpuTextureViewDimension (2 = Dim2D, 3 = Dim2DArray, 5 = CubeArray).
// `sample_type`: GpuTextureSampleType (0 = Float, 1 = UnfilterableFloat, 2 = Depth).
inline constexpr bool validate_slot_binding_shape(BankKind k, uint32_t slot, uint8_t binding_kind,
                                                  uint8_t view_dim, uint8_t sample_type) noexcept {
    if (k == BankKind::None || slot >= max_slots_for_kind(k)) return false;
    switch (k) {
        case BankKind::Tex2d:
            return binding_kind == 3u && view_dim == 2u && sample_type <= 1u;
        case BankKind::Tex2dArray:
            return binding_kind == 3u && view_dim == 3u && sample_type <= 1u;
        case BankKind::Depth2dArray:
            return binding_kind == 3u && view_dim == 3u && sample_type == 2u;
        case BankKind::CubeArray:
            return binding_kind == 3u && view_dim == 5u && sample_type <= 1u;
        case BankKind::Sampler:
            return binding_kind == 5u;
        case BankKind::ComparisonSampler:
            return binding_kind == 6u;
        case BankKind::None:
            break;
    }
    return false;
}

inline uint32_t float_bits_canon(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    if (b == 0x80000000u) b = 0u;  // canonicalize -0.0f
    return b;
}

struct TexHeapSlot {
    uint32_t slot = 0;         // ResourceDescriptorHeap slot index
    uint32_t resource_id = 0;  // GPU texture resource id
    uint32_t dxgi_format = 0;  // DXGI_FORMAT (0 = texture's native format)
    uint16_t base_mip = 0;
    uint16_t mip_count = 0;    // 0 or 0xffff = all remaining mips
    uint32_t base_layer = 0;   // first array slice
    uint32_t layer_count = 0;  // 0 or 0xffff = all remaining layers
    bool is_array = false;

    bool operator==(const TexHeapSlot& o) const noexcept {
        return slot == o.slot && resource_id == o.resource_id && dxgi_format == o.dxgi_format &&
               base_mip == o.base_mip && mip_count == o.mip_count && base_layer == o.base_layer &&
               layer_count == o.layer_count && is_array == o.is_array;
    }
};

struct SamplerHeapSlot {
    uint32_t slot = 0;          // SamplerDescriptorHeap slot index
    uint32_t filter = 0x15u;    // D3D12_FILTER
    uint32_t address_u = 1u;    // D3D12_TEXTURE_ADDRESS_MODE
    uint32_t address_v = 1u;
    uint32_t address_w = 1u;
    uint32_t max_anisotropy = 1u;
    uint32_t comparison_func = 0u;
    uint32_t min_lod_bits = 0u;
    uint32_t max_lod_bits = 0x7f7fffffu;  // FLT_MAX

    bool same_state(const SamplerHeapSlot& o) const noexcept {
        return filter == o.filter && address_u == o.address_u && address_v == o.address_v &&
               address_w == o.address_w && max_anisotropy == o.max_anisotropy &&
               comparison_func == o.comparison_func && min_lod_bits == o.min_lod_bits &&
               max_lod_bits == o.max_lod_bits;
    }

    bool operator==(const SamplerHeapSlot& o) const noexcept {
        return slot == o.slot && same_state(o);
    }
};

struct TexHeapSnapshot {
    uint64_t generation = 0;
    uint32_t heap_serial = 0;
    uint32_t max_2d_slot = 0;
    uint32_t max_2da_slot = 0;
    uint32_t max_cubearr_slot = 0;
    std::vector<TexHeapSlot> tex2d_slots;
    std::vector<TexHeapSlot> tex2da_slots;
    std::vector<TexHeapSlot> cubearr_slots;
};

struct SamplerHeapSnapshot {
    uint64_t generation = 0;
    uint32_t heap_serial = 0;
    uint32_t max_slot = 0;
    std::vector<SamplerHeapSlot> slots;
};

class TexBankHeapRegistry {
public:
    static TexBankHeapRegistry& global() noexcept {
        static TexBankHeapRegistry instance;
        return instance;
    }

    uint64_t publish_textures(uint32_t heap_serial, std::vector<TexHeapSlot> tex2d,
                              std::vector<TexHeapSlot> tex2da, std::vector<TexHeapSlot> cubearr = {}) {
        uint32_t max_2d = 0;
        for (const TexHeapSlot& s : tex2d) {
            if (s.slot > max_2d) max_2d = s.slot;
        }
        uint32_t max_2da = 0;
        for (const TexHeapSlot& s : tex2da) {
            if (s.slot > max_2da) max_2da = s.slot;
        }
        uint32_t max_ca = 0;
        for (const TexHeapSlot& s : cubearr) {
            if (s.slot > max_ca) max_ca = s.slot;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (current_tex_ && current_tex_->heap_serial == heap_serial &&
            current_tex_->tex2d_slots == tex2d && current_tex_->tex2da_slots == tex2da &&
            current_tex_->cubearr_slots == cubearr) {
            return current_tex_->generation;
        }
        auto next = std::make_shared<TexHeapSnapshot>();
        next->generation = ++tex_generation_;
        next->heap_serial = heap_serial;
        next->max_2d_slot = max_2d;
        next->max_2da_slot = max_2da;
        next->max_cubearr_slot = max_ca;
        next->tex2d_slots = std::move(tex2d);
        next->tex2da_slots = std::move(tex2da);
        next->cubearr_slots = std::move(cubearr);
        current_tex_ = std::move(next);
        return tex_generation_;
    }

    uint64_t publish_samplers(uint32_t heap_serial, std::vector<SamplerHeapSlot> samplers) {
        uint32_t max_slot = 0;
        for (const SamplerHeapSlot& s : samplers) {
            if (s.slot > max_slot) max_slot = s.slot;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (current_samp_ && current_samp_->heap_serial == heap_serial && current_samp_->slots == samplers) {
            return current_samp_->generation;
        }
        auto next = std::make_shared<SamplerHeapSnapshot>();
        next->generation = ++samp_generation_;
        next->heap_serial = heap_serial;
        next->max_slot = max_slot;
        next->slots = std::move(samplers);
        current_samp_ = std::move(next);
        return samp_generation_;
    }

    std::shared_ptr<const TexHeapSnapshot> latest_textures() const {
        std::lock_guard<std::mutex> lock(mu_);
        return current_tex_;
    }

    std::shared_ptr<const SamplerHeapSnapshot> latest_samplers() const {
        std::lock_guard<std::mutex> lock(mu_);
        return current_samp_;
    }

    uint64_t combined_generation() const {
        std::lock_guard<std::mutex> lock(mu_);
        const uint64_t tg = current_tex_ ? current_tex_->generation : 0ull;
        const uint64_t sg = current_samp_ ? current_samp_->generation : 0ull;
        return tg ^ (sg * 0x9e3779b97f4a7c15ull);
    }

    bool tex_non_placed_up_to_date(uint32_t heap_serial, uint64_t heap_gen) const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_tex_np_serial_ == heap_serial && last_tex_np_gen_ == heap_gen && current_tex_ != nullptr;
    }

    void mark_tex_non_placed_scanned(uint32_t heap_serial, uint64_t heap_gen) {
        std::lock_guard<std::mutex> lock(mu_);
        last_tex_np_serial_ = heap_serial;
        last_tex_np_gen_ = heap_gen;
    }

    bool tex_placed_hash_matches(uint32_t heap_serial, uint64_t words_hash) const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_tex_pl_serial_ == heap_serial && last_tex_pl_hash_ == words_hash && current_tex_ != nullptr;
    }

    void mark_tex_placed_scanned(uint32_t heap_serial, uint64_t words_hash) {
        std::lock_guard<std::mutex> lock(mu_);
        last_tex_pl_serial_ = heap_serial;
        last_tex_pl_hash_ = words_hash;
    }

    bool samp_non_placed_up_to_date(uint32_t heap_serial, uint64_t heap_gen) const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_samp_np_serial_ == heap_serial && last_samp_np_gen_ == heap_gen && current_samp_ != nullptr;
    }

    void mark_samp_non_placed_scanned(uint32_t heap_serial, uint64_t heap_gen) {
        std::lock_guard<std::mutex> lock(mu_);
        last_samp_np_serial_ = heap_serial;
        last_samp_np_gen_ = heap_gen;
    }

    bool samp_placed_hash_matches(uint32_t heap_serial, uint64_t words_hash) const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_samp_pl_serial_ == heap_serial && last_samp_pl_hash_ == words_hash && current_samp_ != nullptr;
    }

    void mark_samp_placed_scanned(uint32_t heap_serial, uint64_t words_hash) {
        std::lock_guard<std::mutex> lock(mu_);
        last_samp_pl_serial_ = heap_serial;
        last_samp_pl_hash_ = words_hash;
    }

    // Invalidates the placed-heap T# hash cache without discarding `current_tex_`, so newly
    // created or retired 2D / 2D-array textures re-resolve even if guest T# bytes did not change.
    void invalidate_placed_scan() {
        std::lock_guard<std::mutex> lock(mu_);
        last_tex_pl_serial_ = 0;
        last_tex_pl_hash_ = 0;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        current_tex_.reset();
        current_samp_.reset();
        last_tex_np_serial_ = 0;
        last_tex_np_gen_ = UINT64_MAX;
        last_tex_pl_serial_ = 0;
        last_tex_pl_hash_ = 0;
        last_samp_np_serial_ = 0;
        last_samp_np_gen_ = UINT64_MAX;
        last_samp_pl_serial_ = 0;
        last_samp_pl_hash_ = 0;
    }

private:
    mutable std::mutex mu_;
    uint64_t tex_generation_ = 0;
    uint64_t samp_generation_ = 0;
    std::shared_ptr<const TexHeapSnapshot> current_tex_;
    std::shared_ptr<const SamplerHeapSnapshot> current_samp_;
    uint32_t last_tex_np_serial_ = 0;
    uint64_t last_tex_np_gen_ = UINT64_MAX;
    uint32_t last_tex_pl_serial_ = 0;
    uint64_t last_tex_pl_hash_ = 0;
    uint32_t last_samp_np_serial_ = 0;
    uint64_t last_samp_np_gen_ = UINT64_MAX;
    uint32_t last_samp_pl_serial_ = 0;
    uint64_t last_samp_pl_hash_ = 0;
};

// Fast FNV-1a mix for raw GFX10 2D, 2D-Array & Cube/Cube-Array T# words in placed heaps (zero allocations).
inline uint64_t hash_tex_tsharp_words(const uint8_t* bytes, uint32_t slot_count, uint32_t stride_bytes,
                                      std::vector<uint32_t>* cand_2d, std::vector<uint32_t>* cand_2da,
                                      std::vector<uint32_t>* cand_cubearr = nullptr) {
    cand_2d->clear();
    cand_2da->clear();
    if (cand_cubearr != nullptr) cand_cubearr->clear();
    if (bytes == nullptr || stride_bytes < 32u) return 0;
    uint64_t h = 14695981039346656037ull;
    for (uint32_t slot = 0; slot < slot_count; ++slot) {
        const uint8_t* p = bytes + static_cast<size_t>(slot) * stride_bytes;
        uint32_t w3 = 0;
        std::memcpy(&w3, p + 12, 4);
        const uint32_t img_type = w3 >> 28;
        const bool is_cube = (cand_cubearr != nullptr && img_type == kGfx10ImageTypeCube);
        if (img_type != kGfx10ImageType2D && img_type != kGfx10ImageType2DArray && !is_cube) continue;
        uint32_t w2 = 0;
        std::memcpy(&w2, p + 8, 4);
        if ((w2 >> 30) != 2u) continue;  // GFX10 plausible_image check
        if (img_type == kGfx10ImageType2D) cand_2d->push_back(slot);
        else if (img_type == kGfx10ImageType2DArray) cand_2da->push_back(slot);
        else cand_cubearr->push_back(slot);
        h = (h ^ slot) * 1099511628211ull;
        for (uint32_t dw = 0; dw < 8u; ++dw) {
            uint32_t w = 0;
            std::memcpy(&w, p + dw * 4u, 4);
            h = (h ^ w) * 1099511628211ull;
        }
    }
    return h;
}

// Fast FNV-1a mix for raw GFX10 S# words in placed sampler heaps (zero allocations).
inline uint64_t hash_sampler_ssharp_words(const uint8_t* bytes, uint32_t slot_count, uint32_t stride_bytes,
                                          std::vector<uint32_t>* cand_samp) {
    cand_samp->clear();
    if (bytes == nullptr || stride_bytes < 16u) return 0;
    uint64_t h = 14695981039346656037ull;
    for (uint32_t slot = 0; slot < slot_count; ++slot) {
        const uint8_t* p = bytes + static_cast<size_t>(slot) * stride_bytes;
        uint32_t w[4] = {};
        std::memcpy(w, p, 16);
        if ((w[0] | w[1] | w[2] | w[3]) == 0u) continue;
        // Exact match to gfx10::plausible_sampler: unused w3[29:12] == 0 and valid enum ranges.
        if ((w[3] & 0x3ffff000u) != 0u || ((w[0] >> 9) & 7u) > 4u || ((w[0] >> 29) & 3u) > 2u ||
            ((w[2] >> 24) & 3u) > 2u) {
            continue;
        }
        cand_samp->push_back(slot);
        h = (h ^ slot) * 1099511628211ull;
        for (uint32_t dw = 0; dw < 4u; ++dw) {
            h = (h ^ w[dw]) * 1099511628211ull;
        }
    }
    return h;
}

// Helper for `descriptor_heap.cpp`: scans the bound CBV/SRV/UAV and Sampler heaps into
// `TexBankHeapRegistry::global()` (fast-path skipped when placed hash or non-placed generation
// matches) and appends the combined snapshot generation to `scratch_key`.
template <typename StateT, typename SlotSourceT, typename HeapTypeEnum, typename RangeTypeEnum,
          typename DescKindEnum, typename ViewDimNs>
inline void scan_bound_heaps_impl(const StateT& state, const SlotSourceT* slot_source,
                                  HeapTypeEnum cbv_srv_uav_type, HeapTypeEnum sampler_type,
                                  RangeTypeEnum srv_range, DescKindEnum srv_kind, DescKindEnum sampler_kind,
                                  uint32_t dim_2d, uint32_t dim_2da, std::vector<uint64_t>* scratch_key,
                                  uint32_t dim_cube = 9u, uint32_t dim_cube_arr = 10u) {
    auto& reg = TexBankHeapRegistry::global();
    const auto now_ns = []() -> int64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const auto cube_arr_slices = [](uint32_t num_cubes) noexcept -> uint32_t {
        return (num_cubes == 0u || num_cubes == 0xffffu || num_cubes > 0xffffu / 6u) ? 0u : (num_cubes * 6u);
    };
    if (auto* tex_heap = state.bound_heap(cbv_srv_uav_type); tex_heap != nullptr) {
        const uint32_t cap = std::min<uint32_t>(tex_heap->capacity(), kMaxScannedHeapSlots);
        if (slot_source != nullptr && slot_source->reads(*tex_heap)) {
            static thread_local uint32_t last_tex_serial = 0u;
            static thread_local int64_t last_tex_scan_ns = 0;
            constexpr int64_t kLargeHeapMinScanIntervalNs = 100ll * 1000000ll;  // 100 ms throttle for >1024-slot placed heaps
            const int64_t t_now = cap > 1024u ? now_ns() : 0;
            const bool throttled = cap > 1024u && last_tex_serial == tex_heap->serial() &&
                                   last_tex_scan_ns != 0 && (t_now - last_tex_scan_ns) < kLargeHeapMinScanIntervalNs;
            thread_local std::vector<uint8_t> raw_snap;
            thread_local std::vector<uint32_t> cand_2d;
            thread_local std::vector<uint32_t> cand_2da;
            thread_local std::vector<uint32_t> cand_ca;
            if (!throttled && slot_source->snapshot(*tex_heap, 0u, cap, &raw_snap) && tex_heap->increment() >= 32u) {
                if (cap > 1024u) {
                    last_tex_serial = tex_heap->serial();
                    last_tex_scan_ns = t_now;
                }
                const uint64_t th = hash_tex_tsharp_words(raw_snap.data(), cap, tex_heap->increment(),
                                                          &cand_2d, &cand_2da, &cand_ca);
                if (!reg.tex_placed_hash_matches(tex_heap->serial(), th)) {
                    std::vector<TexHeapSlot> s2d;
                    std::vector<TexHeapSlot> s2da;
                    std::vector<TexHeapSlot> sca;
                    s2d.reserve(cand_2d.size());
                    s2da.reserve(cand_2da.size());
                    sca.reserve(cand_ca.size());
                    for (uint32_t idx : cand_2d) {
                        const auto v = slot_source->view_existing(*tex_heap, idx, srv_range);
                        if (v.kind == srv_kind && v.resource_id != 0 && v.dimension == dim_2d) {
                            s2d.push_back({idx, v.resource_id, v.format, v.first_mip, v.mip_levels,
                                           v.first_array_slice, v.array_size, false});
                        }
                    }
                    for (uint32_t idx : cand_2da) {
                        const auto v = slot_source->view_existing(*tex_heap, idx, srv_range);
                        if (v.kind == srv_kind && v.resource_id != 0 && v.dimension == dim_2da) {
                            s2da.push_back({idx, v.resource_id, v.format, v.first_mip, v.mip_levels,
                                            v.first_array_slice, v.array_size, true});
                        }
                    }
                    for (uint32_t idx : cand_ca) {
                        const auto v = slot_source->view_existing(*tex_heap, idx, srv_range);
                        if (v.kind == srv_kind && v.resource_id != 0 &&
                            (v.dimension == dim_cube || v.dimension == dim_cube_arr)) {
                            const uint32_t slices = (v.dimension == dim_cube) ? 6u : cube_arr_slices(v.array_size);
                            sca.push_back({idx, v.resource_id, v.format, v.first_mip, v.mip_levels,
                                           v.first_array_slice, slices, true});
                        }
                    }
                    reg.publish_textures(tex_heap->serial(), std::move(s2d), std::move(s2da), std::move(sca));
                    reg.mark_tex_placed_scanned(tex_heap->serial(), th);
                }
            }
        } else if (!reg.tex_non_placed_up_to_date(tex_heap->serial(), tex_heap->generation())) {
            std::vector<TexHeapSlot> s2d;
            std::vector<TexHeapSlot> s2da;
            std::vector<TexHeapSlot> sca;
            for (uint32_t idx = 0; idx < cap; ++idx) {
                const auto* v = tex_heap->view(idx);
                if (v == nullptr || v->kind != srv_kind || v->resource_id == 0) continue;
                if (v->dimension == dim_2d) {
                    s2d.push_back({idx, v->resource_id, v->format, v->first_mip, v->mip_levels,
                                   v->first_array_slice, v->array_size, false});
                } else if (v->dimension == dim_2da) {
                    s2da.push_back({idx, v->resource_id, v->format, v->first_mip, v->mip_levels,
                                    v->first_array_slice, v->array_size, true});
                } else if (v->dimension == dim_cube || v->dimension == dim_cube_arr) {
                    const uint32_t slices = (v->dimension == dim_cube) ? 6u : cube_arr_slices(v->array_size);
                    sca.push_back({idx, v->resource_id, v->format, v->first_mip, v->mip_levels,
                                   v->first_array_slice, slices, true});
                }
            }
            reg.publish_textures(tex_heap->serial(), std::move(s2d), std::move(s2da), std::move(sca));
            reg.mark_tex_non_placed_scanned(tex_heap->serial(), tex_heap->generation());
        }
    }
    if (auto* samp_heap = state.bound_heap(sampler_type); samp_heap != nullptr) {
        const uint32_t cap = std::min<uint32_t>(samp_heap->capacity(), kMaxScannedSamplerSlots);
        if (slot_source != nullptr && slot_source->reads(*samp_heap)) {
            static thread_local uint32_t last_samp_serial = 0u;
            static thread_local int64_t last_samp_scan_ns = 0;
            constexpr int64_t kLargeSampMinScanIntervalNs = 100ll * 1000000ll;
            const int64_t t_now_s = cap > 256u ? now_ns() : 0;
            const bool samp_throttled = cap > 256u && last_samp_serial == samp_heap->serial() &&
                                        last_samp_scan_ns != 0 && (t_now_s - last_samp_scan_ns) < kLargeSampMinScanIntervalNs;
            thread_local std::vector<uint8_t> raw_samp;
            thread_local std::vector<uint32_t> cand_samp;
            if (!samp_throttled && slot_source->snapshot(*samp_heap, 0u, cap, &raw_samp) && samp_heap->increment() >= 16u) {
                if (cap > 256u) {
                    last_samp_serial = samp_heap->serial();
                    last_samp_scan_ns = t_now_s;
                }
                const uint64_t sh =
                    hash_sampler_ssharp_words(raw_samp.data(), cap, samp_heap->increment(), &cand_samp);
                if (!reg.samp_placed_hash_matches(samp_heap->serial(), sh)) {
                    std::vector<SamplerHeapSlot> samps;
                    samps.reserve(cand_samp.size());
                    for (uint32_t idx : cand_samp) {
                        ViewDimNs sd{};
                        if (slot_source->sampler(*samp_heap, idx, &sd)) {
                            samps.push_back({idx, sd.filter, sd.address_u, sd.address_v, sd.address_w,
                                             sd.max_anisotropy, sd.comparison_func,
                                             float_bits_canon(sd.min_lod), float_bits_canon(sd.max_lod)});
                        }
                    }
                    reg.publish_samplers(samp_heap->serial(), std::move(samps));
                    reg.mark_samp_placed_scanned(samp_heap->serial(), sh);
                }
            }
        } else if (!reg.samp_non_placed_up_to_date(samp_heap->serial(), samp_heap->generation())) {
            std::vector<SamplerHeapSlot> samps;
            for (uint32_t idx = 0; idx < cap; ++idx) {
                const auto* s = samp_heap->sampler(idx);
                if (s == nullptr || s->kind != sampler_kind) continue;
                const auto& sd = s->desc;
                samps.push_back({idx, sd.filter, sd.address_u, sd.address_v, sd.address_w, sd.max_anisotropy,
                                 sd.comparison_func, float_bits_canon(sd.min_lod), float_bits_canon(sd.max_lod)});
            }
            reg.publish_samplers(samp_heap->serial(), std::move(samps));
            reg.mark_samp_non_placed_scanned(samp_heap->serial(), samp_heap->generation());
        }
    }
    if (scratch_key != nullptr) {
        scratch_key->push_back(reg.combined_generation());
    }
}

// ---------------------------------------------------------------------------
// Pure, GPU-free bank selection, prioritization, and sampler canonicalization
// (used by `native_exec/tex_bank_pack.h` and unit-tested directly without Dawn).
// ---------------------------------------------------------------------------

struct TexBankCandidate {
    uint32_t candidate_idx = 0;    // index into caller's deduplicated candidate array
    uint32_t first_heap_slot = 0;  // lowest heap slot referencing this view
    uint32_t resource_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_count = 1;
    uint32_t heap_ref_count = 1;
    bool has_content = false;      // uploaded / copied / GPU-writable (not an empty placeholder)
    bool is_asset = false;         // sampled asset (non-RT/storage)
    bool active_draw_hint = false; // also referenced by this draw / active-frame bind group
    bool is_true_depth = false;    // native depth texture (ViewMode::DepthOnly), not FloatDepthTwin color array
    uint32_t active_draw_refs = 0; // current/previous-frame draw bind count (tie-breaks among active textures)
};

// Bounded 2-frame rolling tracker of textures directly bound as sampled textures by draws
// (both newly created bind groups and cached bind groups reused across frames).
// Pure C++ (zero Dawn dependency) so `tex_bank_pack.h` and GPU-free unit tests share exact logic.
class ActiveFrameTexTracker {
public:
    static constexpr size_t kMaxTrackedBindGroups = 4096u;
    static constexpr size_t kMaxFrameTextures = 4096u;
    static constexpr size_t kMaxTexturesPerBindGroup = 48u;

    void reset() {
        device_ptr_ = nullptr;
        cur_frame_ = UINT64_MAX;
        prev_frame_ = UINT64_MAX;
        hint_epoch_ = 0u;
        cur_tex_refs_.clear();
        prev_tex_refs_.clear();
        bg_texs_.clear();
    }

    void ensure_device(const void* device_ptr) {
        if (device_ptr != device_ptr_) {
            reset();
            device_ptr_ = device_ptr;
        }
    }

    void advance_frame(uint64_t frame_count) {
        if (frame_count == cur_frame_) return;
        if (cur_frame_ != UINT64_MAX && frame_count == cur_frame_ + 1u) {
            prev_tex_refs_.swap(cur_tex_refs_);
            cur_tex_refs_.clear();
            prev_frame_ = cur_frame_;
        } else {
            prev_tex_refs_.clear();
            cur_tex_refs_.clear();
            prev_frame_ = UINT64_MAX;
        }
        cur_frame_ = frame_count;
        ++hint_epoch_;
    }

    void note_sampled_texture(uint32_t resource_id, uint64_t frame_count) {
        if (resource_id == 0u) return;
        advance_frame(frame_count);
        if (auto it = cur_tex_refs_.find(resource_id); it != cur_tex_refs_.end()) {
            ++it->second;
            return;
        }
        if (cur_tex_refs_.size() >= kMaxFrameTextures) return;
        cur_tex_refs_.emplace(resource_id, 1u);
        if (prev_tex_refs_.find(resource_id) == prev_tex_refs_.end()) {
            ++hint_epoch_;
        }
    }

    void begin_bind_group(uint32_t bg_id, uint64_t frame_count) {
        advance_frame(frame_count);
        if (bg_id == 0u) return;
        if (auto it = bg_texs_.find(bg_id); it != bg_texs_.end()) {
            it->second.clear();
        }
    }

    void note_bind_group_sampled_texture(uint32_t bg_id, uint32_t resource_id, uint64_t frame_count) {
        if (resource_id == 0u) return;
        note_sampled_texture(resource_id, frame_count);
        if (bg_id == 0u) return;
        auto it = bg_texs_.find(bg_id);
        if (it == bg_texs_.end()) {
            if (bg_texs_.size() >= kMaxTrackedBindGroups) bg_texs_.clear();
            it = bg_texs_.emplace(bg_id, std::vector<uint32_t>{}).first;
        }
        auto& vec = it->second;
        if (vec.size() >= kMaxTexturesPerBindGroup) return;
        if (std::find(vec.begin(), vec.end(), resource_id) == vec.end()) {
            vec.push_back(resource_id);
        }
    }

    void note_bind_group_used(uint32_t bg_id, uint64_t frame_count) {
        advance_frame(frame_count);
        if (bg_id == 0u) return;
        auto it = bg_texs_.find(bg_id);
        if (it == bg_texs_.end()) return;
        for (uint32_t rid : it->second) {
            note_sampled_texture(rid, frame_count);
        }
    }

    uint32_t active_refs(uint32_t resource_id, uint64_t frame_count) const noexcept {
        if (resource_id == 0u) return 0u;
        uint32_t refs = 0u;
        if (frame_count == cur_frame_) {
            if (auto it = cur_tex_refs_.find(resource_id); it != cur_tex_refs_.end()) refs += it->second;
            if (prev_frame_ != UINT64_MAX && frame_count == prev_frame_ + 1u) {
                if (auto it = prev_tex_refs_.find(resource_id); it != prev_tex_refs_.end()) refs += it->second;
            }
        } else if (cur_frame_ != UINT64_MAX && frame_count == cur_frame_ + 1u) {
            if (auto it = cur_tex_refs_.find(resource_id); it != cur_tex_refs_.end()) refs += it->second;
        }
        return refs;
    }

    uint64_t epoch() const noexcept { return hint_epoch_; }

private:
    const void* device_ptr_ = nullptr;
    uint64_t cur_frame_ = UINT64_MAX;
    uint64_t prev_frame_ = UINT64_MAX;
    uint64_t hint_epoch_ = 0u;
    std::unordered_map<uint32_t, uint32_t> cur_tex_refs_;
    std::unordered_map<uint32_t, uint32_t> prev_tex_refs_;
    std::unordered_map<uint32_t, std::vector<uint32_t>> bg_texs_;
};

// Deterministic priority score for selecting up to K textures when a placed heap holds > K
// unique textures. Higher score wins.
// - In `Depth2dArray` (and default `BankKind::None` when `is_true_depth` is set), true depth
//   shadow maps unconditionally outrank `FloatDepthTwin` color arrays (+2000), and streamed
//   color arrays do not receive `is_asset`/`mip_count > 1` bonuses in depth banks.
// - In color banks (`Tex2d`/`Tex2dArray`/`CubeArray`), populated 1D/LUT textures (`height == 1`
//   with `width >= 16`, or `width == 1` with `height >= 16`, e.g. RTGI `pg6_tb_2d_ld(..., vec2(x,0), 0)`)
//   are never penalized for `height < 16` or `mip_count == 1`, outranking idle background assets
//   while still yielding to `active_draw_hint` textures.
inline uint32_t compute_tex_bank_priority(const TexBankCandidate& c,
                                          BankKind bank_kind = BankKind::None) noexcept {
    uint32_t score = 0u;
    if (bank_kind == BankKind::Depth2dArray) {
        if (c.is_true_depth) score += 2000u;
        if (c.active_draw_hint) score += 800u;
        if (c.has_content) score += 400u;
        if (c.width >= 64u || c.height >= 64u) score += 100u;
        return score;
    }
    if (bank_kind == BankKind::None && c.is_true_depth) score += 2000u;
    if (c.active_draw_hint) score += 800u;
    if (c.has_content) score += 400u;
    const bool is_1d_lut =
        (c.height == 1u && c.width >= 16u) || (c.width == 1u && c.height >= 16u);
    if (is_1d_lut && c.has_content) {
        score += 400u;
    } else {
        if (c.is_asset && c.width >= 16u && c.height >= 16u) score += 200u;
        if (c.mip_count > 1u) score += 50u;
    }
    if (c.width >= 64u || c.height >= 64u) score += 100u;
    return score;
}

// Orders candidate indices for packing into `capacity` bank slots.
// When `candidates.size() <= capacity`, preserves stable discovery order (all fit, 0 evictions).
// When `candidates.size() > capacity`, selects the top `capacity` by priority, active draw refs,
// heap ref count, recency (`resource_id` desc), and lowest `first_heap_slot` (deterministic tie-break).
inline void select_tex_bank_candidates(const std::vector<TexBankCandidate>& candidates, uint32_t capacity,
                                       std::vector<uint32_t>* out_order,
                                       BankKind bank_kind = BankKind::None) {
    out_order->clear();
    if (capacity == 0u || candidates.empty()) return;
    const size_t n = candidates.size();
    out_order->reserve(std::min<size_t>(n, capacity));
    if (n <= capacity) {
        for (size_t i = 0; i < n; ++i) out_order->push_back(candidates[i].candidate_idx);
        return;
    }
    std::vector<size_t> idxs(n);
    for (size_t i = 0; i < n; ++i) idxs[i] = i;
    auto cmp = [&](size_t a, size_t b) noexcept {
        const TexBankCandidate& ca = candidates[a];
        const TexBankCandidate& cb = candidates[b];
        const uint32_t sa = compute_tex_bank_priority(ca, bank_kind);
        const uint32_t sb = compute_tex_bank_priority(cb, bank_kind);
        if (sa != sb) return sa > sb;
        if (ca.active_draw_refs != cb.active_draw_refs) return ca.active_draw_refs > cb.active_draw_refs;
        if (ca.heap_ref_count != cb.heap_ref_count) return ca.heap_ref_count > cb.heap_ref_count;
        if (ca.resource_id != cb.resource_id) return ca.resource_id > cb.resource_id;
        return ca.first_heap_slot < cb.first_heap_slot;
    };
    std::partial_sort(idxs.begin(), idxs.begin() + capacity, idxs.end(), cmp);
    for (uint32_t i = 0; i < capacity; ++i) {
        out_order->push_back(candidates[idxs[i]].candidate_idx);
    }
}

// Canonicalized WebGPU 1.0 sampler state key (matching `state_bridge_format_helpers.cpp`).
struct CanonicalSamplerState {
    uint8_t address_u = 1;  // 0=ClampToEdge, 1=Repeat, 2=MirrorRepeat
    uint8_t address_v = 1;
    uint8_t address_w = 1;
    uint8_t mag_filter = 1;     // 0=Nearest, 1=Linear
    uint8_t min_filter = 1;
    uint8_t mipmap_filter = 1;
    uint8_t compare = 0;        // 0=None, 1..8 = WgpuCompareFunction (Never..Always)
    uint16_t max_anisotropy = 1;
    uint32_t lod_min_bits = 0;
    uint32_t lod_max_bits = 0x42000000u;  // 32.0f

    bool operator==(const CanonicalSamplerState& o) const noexcept {
        return address_u == o.address_u && address_v == o.address_v && address_w == o.address_w &&
               mag_filter == o.mag_filter && min_filter == o.min_filter && mipmap_filter == o.mipmap_filter &&
               compare == o.compare && max_anisotropy == o.max_anisotropy && lod_min_bits == o.lod_min_bits &&
               lod_max_bits == o.lod_max_bits;
    }
};

inline uint8_t d3d12_address_to_wgpu_code(uint32_t mode) noexcept {
    switch (mode) {
        case 1u: return 1u;  // D3D12_TEXTURE_ADDRESS_MODE_WRAP -> Repeat
        case 2u: return 2u;  // D3D12_TEXTURE_ADDRESS_MODE_MIRROR -> MirrorRepeat
        default: return 0u;  // Clamp / Border / MirrorOnce -> ClampToEdge
    }
}

inline CanonicalSamplerState canonicalize_sampler_slot(const SamplerHeapSlot& s, bool comparison_bank) noexcept {
    CanonicalSamplerState out{};
    out.address_u = d3d12_address_to_wgpu_code(s.address_u);
    out.address_v = d3d12_address_to_wgpu_code(s.address_v);
    out.address_w = d3d12_address_to_wgpu_code(s.address_w);
    const uint32_t f = s.filter;
    const bool anisotropic = (f & 0x40u) != 0u;
    out.mipmap_filter = static_cast<uint8_t>(anisotropic ? 1u : (f & 0x1u));
    out.mag_filter = static_cast<uint8_t>(anisotropic ? 1u : ((f >> 2) & 0x1u));
    out.min_filter = static_cast<uint8_t>(anisotropic ? 1u : ((f >> 4) & 0x1u));
    out.max_anisotropy = static_cast<uint16_t>(anisotropic ? std::clamp<uint32_t>(s.max_anisotropy, 1u, 16u) : 1u);
    if (comparison_bank) {
        // D3D12_COMPARISON_FUNC 1..8 matches WgpuCompareFunction Never..Always.
        out.compare = (s.comparison_func >= 1u && s.comparison_func <= 8u)
                          ? static_cast<uint8_t>(s.comparison_func)
                          : 4u;  // LessEqual default for comparison bank
    } else {
        out.compare = 0u;
    }
    float min_lod = 0.0f;
    float max_lod = 32.0f;
    std::memcpy(&min_lod, &s.min_lod_bits, sizeof(min_lod));
    std::memcpy(&max_lod, &s.max_lod_bits, sizeof(max_lod));
    const float cmin = std::isfinite(min_lod) ? std::clamp(min_lod, 0.0f, 32.0f) : 0.0f;
    const float cmax = std::isfinite(max_lod) ? std::clamp(max_lod, cmin, 32.0f) : 32.0f;
    out.lod_min_bits = float_bits_canon(cmin);
    out.lod_max_bits = float_bits_canon(std::max(cmin, cmax));
    return out;
}

// Per-BGL detected bank capacities (0 = bank not declared in this bind group layout).
struct BglBankCaps {
    std::array<uint32_t, 7> cap{};  // indexed by static_cast<uint8_t>(BankKind)
    bool any = false;

    uint32_t capacity_of(BankKind k) const noexcept {
        const size_t idx = static_cast<size_t>(k);
        return idx < cap.size() ? cap[idx] : 0u;
    }
};

// Scans a BGL's entries (`LayoutEntry` shape: `.kind`, `.subtype`, `.view_dim`, `.storage_format`)
// to detect the exact bank capacity `K = max(slot) + 1` per `BankKind`.
template <typename EntryVecT>
inline BglBankCaps detect_bgl_bank_caps(const EntryVecT& entries) noexcept {
    BglBankCaps out{};
    std::array<bool, 7> has_lut{};
    for (const auto& le : entries) {
        if (const BankKind sk = bank_kind_from_layout_slot(le.kind, le.subtype, le.view_dim, le.storage_format);
            sk != BankKind::None) {
            const uint32_t slot = decode_slot_tag(le.storage_format);
            const size_t idx = static_cast<size_t>(sk);
            if (slot + 1u > out.cap[idx]) out.cap[idx] = slot + 1u;
            out.any = true;
        } else if (const BankKind lk = bank_kind_from_layout_lut(le.kind, le.subtype, le.storage_format);
                   lk != BankKind::None) {
            has_lut[static_cast<size_t>(lk)] = true;
            out.any = true;
        }
    }
    for (size_t idx = 1; idx < out.cap.size(); ++idx) {
        if (has_lut[idx] && out.cap[idx] == 0u) {
            const BankKind lk = static_cast<BankKind>(idx);
            out.cap[idx] = (lk == BankKind::Tex2d)        ? kDefaultTex2dBankSlots
                         : (lk == BankKind::Tex2dArray || lk == BankKind::Depth2dArray)
                             ? kDefaultTex2dArrayBankSlots
                         : (lk == BankKind::CubeArray)    ? kDefaultCubeArrayBankSlots
                                                          : kDefaultSamplerBankSlots;
        }
    }
    return out;
}

// StreamReader helpers for `stage_reflection.cpp` (keeps `stage_reflection.cpp` within its line budget).
template <typename ReaderT, typename ParsedSrcT>
inline bool try_parse_source_key(ReaderT& rd, int depth, std::string_view key, uint32_t& seen,
                                 std::string* scratch, ParsedSrcT& src, bool* syn) {
    if (key == "tex_bank_lut" && (seen & (1u << 19)) == 0) {
        seen |= (1u << 19);
        src.has_tex_bank_lut = true;
        std::string_view kind_sv;
        if (!rd.read_string_field(depth + 1, &kind_sv, scratch)) {
            *syn = true;
            return true;
        }
        src.tex_bank_lut_kind = static_cast<uint8_t>(parse_bank_kind(kind_sv));
        return true;
    }
    if (key == "tex_bank_slot" && (seen & (1u << 20)) == 0) {
        seen |= (1u << 20);
        src.has_tex_bank_slot = true;
        rd.skip_ws();
        if (rd.peek() != '{') {
            if (!rd.skip_value(depth + 1)) *syn = true;
            return true;
        }
        uint32_t sub_seen = 0;
        bool slot_ok = false;
        uint32_t slot_val = 0;
        uint8_t kind_val = 0;
        if (!rd.for_each_object_member(
                depth + 1,
                [&](std::string_view skey, bool* s2) -> bool {
                    if (skey == "kind" && (sub_seen & 1u) == 0) {
                        sub_seen |= 1u;
                        std::string_view ksv;
                        if (!rd.read_string_field(depth + 2, &ksv, scratch)) {
                            *s2 = true;
                            return false;
                        }
                        kind_val = static_cast<uint8_t>(parse_bank_kind(ksv));
                        return true;
                    }
                    if (skey == "slot" && (sub_seen & 2u) == 0) {
                        sub_seen |= 2u;
                        if (!rd.read_u32_field(depth + 2, &slot_val, &slot_ok)) {
                            *s2 = true;
                            return false;
                        }
                        return true;
                    }
                    if (!rd.skip_value(depth + 2)) {
                        *s2 = true;
                        return false;
                    }
                    return true;
                },
                syn)) {
            return true;
        }
        if (kind_val != 0u && slot_ok && slot_val < max_slots_for_kind(static_cast<BankKind>(kind_val))) {
            src.tex_bank_slot_ok = true;
            src.tex_bank_slot_kind = kind_val;
            src.tex_bank_slot_index = static_cast<uint8_t>(slot_val);
        }
        return true;
    }
    return false;
}

// Applies parsed `tex_bank_lut` / `tex_bank_slot` onto `ReflectedBinding`.
// Returns: 0 = not a tex_bank source, 1 = applied successfully, -1 = validation error (`*err` set).
template <typename ParsedSrcT, typename BindingT, typename SourceEnumT, typename KindEnumT>
inline int try_apply_parsed_source(const ParsedSrcT& psrc, BindingT* r, std::string* err,
                                   SourceEnumT lut_src, SourceEnumT slot_src, KindEnumT ro_storage_kind,
                                   KindEnumT uniform_kind = KindEnumT{}) {
    if (psrc.has_tex_bank_lut) {
        if (psrc.member_count != 1u || psrc.tex_bank_lut_kind == 0u ||
            (r->kind != ro_storage_kind && r->kind != uniform_kind)) {
            *err = "tex_bank_lut must stand alone on read_only_storage or uniform with a valid bank kind";
            return -1;
        }
        r->source = lut_src;
        r->set_tex_bank_lut(psrc.tex_bank_lut_kind);
        return 1;
    }
    if (psrc.has_tex_bank_slot) {
        if (psrc.member_count != 1u || !psrc.tex_bank_slot_ok ||
            !validate_slot_binding_shape(static_cast<BankKind>(psrc.tex_bank_slot_kind),
                                         psrc.tex_bank_slot_index, static_cast<uint8_t>(r->kind),
                                         static_cast<uint8_t>(r->view_dimension),
                                         static_cast<uint8_t>(r->sample_type))) {
            *err = "tex_bank_slot must stand alone with matching binding kind, view_dimension, sample_type, and slot";
            return -1;
        }
        r->source = slot_src;
        r->set_tex_bank_slot(psrc.tex_bank_slot_kind, psrc.tex_bank_slot_index);
        return 1;
    }
    return 0;
}

}  // namespace playgta6::gpu::tex_bank_heap

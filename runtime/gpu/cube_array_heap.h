#pragma once
// Standard WebGPU 1.0 IBL / Reflection Cubemap Array Heap Directory (#3380, #3404).
//
// Bridges SM 6.6 `ResourceDescriptorHeap` cubemap SRVs from `descriptor_heap.cpp` to
// `native_exec_bind_groups.cpp` without vendor binding-array extensions or ABI changes.
//
// Layout tagging contract (standard WebGPU 1.0 — Dawn ignores both unused fields):
// - Sampled `texture_cube_array<f32>` entry (`kind == 2`, `view_dim == 5`):
//   `GpuBindGroupLayoutEntry::storage_format == kCubeArrayHeapStorageFormatTag` (1).
// - Companion `pg6_cube_lut` read-only storage entry (`kind == 0`, `subtype == 2`):
//   `GpuBindGroupLayoutEntry::view_dimension == kCubeArrayLutViewDimTag` (5 = CubeArray).

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace playgta6::gpu::cube_array_heap {

// Unused metadata tags carried verbatim through `GpuBindGroupLayoutEntry` -> `LayoutEntry`
// and ignored by Dawn's `to_wgpu_layout_entry`.
inline constexpr uint8_t kCubeArrayHeapStorageFormatTag = 1u;
inline constexpr uint8_t kCubeArrayLutViewDimTag = 5u;  // GpuTextureViewDimension::CubeArray

// GFX10 T# `SQ_RSRC_IMG_CUBE` type code (`(dword3 >> 28) == 11`, gfx10_descriptors.h).
inline constexpr uint32_t kGfx10ImageTypeCube = 11u;

// DXGI_FORMAT_R9G9B9E5_SHAREDEXP (for lossless RGB9E5 twin selection on R32_UINT cubemaps).
inline constexpr uint32_t kDxgiFormatR9G9B9E5 = 67u;

// Maximum heap slots scanned when building the cubemap directory snapshot.
inline constexpr uint32_t kMaxScannedHeapSlots = 131072u;

struct CubeHeapSlot {
    uint32_t slot = 0;         // ResourceDescriptorHeap slot index
    uint32_t resource_id = 0;  // GPU texture resource id
    uint32_t dxgi_format = 0;  // DXGI_FORMAT (0 = texture's native format; 67 = R9G9B9E5_SHAREDEXP)
    uint16_t base_mip = 0;
    uint16_t mip_count = 0;    // 0 or 0xffff = all remaining mips
    uint32_t base_layer = 0;   // first array layer (multiple of 6 for cubemap)

    bool operator==(const CubeHeapSlot& o) const noexcept {
        return slot == o.slot && resource_id == o.resource_id && dxgi_format == o.dxgi_format &&
               base_mip == o.base_mip && mip_count == o.mip_count && base_layer == o.base_layer;
    }
};

struct CubeHeapSnapshot {
    uint64_t generation = 0;
    uint32_t heap_serial = 0;
    uint32_t max_slot = 0;
    std::vector<CubeHeapSlot> slots;
};

class CubeHeapRegistry {
public:
    static CubeHeapRegistry& global() noexcept {
        static CubeHeapRegistry instance;
        return instance;
    }

    // Publishes a new snapshot iff its `(heap_serial, slots)` differ from the currently published
    // one (or forces a bump when `force_bump` is true). Returns the active generation.
    uint64_t publish(uint32_t heap_serial, std::vector<CubeHeapSlot> slots) {
        uint32_t max_slot = 0;
        for (const CubeHeapSlot& s : slots) {
            if (s.slot > max_slot) max_slot = s.slot;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (current_ && current_->heap_serial == heap_serial && current_->slots == slots) {
            return current_->generation;
        }
        auto next = std::make_shared<CubeHeapSnapshot>();
        next->generation = ++generation_;
        next->heap_serial = heap_serial;
        next->max_slot = max_slot;
        next->slots = std::move(slots);
        current_ = std::move(next);
        return generation_;
    }

    std::shared_ptr<const CubeHeapSnapshot> latest() const {
        std::lock_guard<std::mutex> lock(mu_);
        return current_;
    }

    uint64_t current_generation() const {
        std::lock_guard<std::mutex> lock(mu_);
        return current_ ? current_->generation : 0ull;
    }

    // Fast-path check for non-placed heaps keyed by `(heap_serial, heap_gen)`.
    bool non_placed_up_to_date(uint32_t heap_serial, uint64_t heap_gen) const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_non_placed_serial_ == heap_serial && last_non_placed_gen_ == heap_gen &&
               current_ != nullptr;
    }

    void mark_non_placed_scanned(uint32_t heap_serial, uint64_t heap_gen) {
        std::lock_guard<std::mutex> lock(mu_);
        last_non_placed_serial_ = heap_serial;
        last_non_placed_gen_ = heap_gen;
    }

    // Fast-path check for placed heaps keyed by `(heap_serial, cube_words_hash)`.
    bool placed_hash_matches(uint32_t heap_serial, uint64_t cube_words_hash) const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_placed_serial_ == heap_serial && last_placed_hash_ == cube_words_hash &&
               current_ != nullptr;
    }

    void mark_placed_scanned(uint32_t heap_serial, uint64_t cube_words_hash) {
        std::lock_guard<std::mutex> lock(mu_);
        last_placed_serial_ = heap_serial;
        last_placed_hash_ = cube_words_hash;
    }

    // Invalidates the placed-heap T# hash cache without discarding `current_`, so newly created
    // or retired cubemap textures trigger re-resolution even when guest T# bytes did not change.
    void invalidate_placed_scan() {
        std::lock_guard<std::mutex> lock(mu_);
        last_placed_serial_ = 0;
        last_placed_hash_ = 0;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        current_.reset();
        last_non_placed_serial_ = 0;
        last_non_placed_gen_ = UINT64_MAX;
        last_placed_serial_ = 0;
        last_placed_hash_ = 0;
    }

private:
    mutable std::mutex mu_;
    uint64_t generation_ = 0;
    std::shared_ptr<const CubeHeapSnapshot> current_;
    uint32_t last_non_placed_serial_ = 0;
    uint64_t last_non_placed_gen_ = UINT64_MAX;
    uint32_t last_placed_serial_ = 0;
    uint64_t last_placed_hash_ = 0;
};

// Fast FNV-1a mix for raw GFX10 cubemap T# words in placed heaps (zero allocations).
inline uint64_t hash_cube_tsharp_words(const uint8_t* bytes, uint32_t slot_count, uint32_t stride_bytes,
                                       std::vector<uint32_t>* candidate_slots) {
    candidate_slots->clear();
    if (bytes == nullptr || stride_bytes < 32u) return 0;
    uint64_t h = 14695981039346656037ull;
    for (uint32_t slot = 0; slot < slot_count; ++slot) {
        const uint8_t* p = bytes + static_cast<size_t>(slot) * stride_bytes;
        uint32_t w3 = 0;
        std::memcpy(&w3, p + 12, 4);
        if ((w3 >> 28) != kGfx10ImageTypeCube) continue;
        uint32_t w2 = 0;
        std::memcpy(&w2, p + 8, 4);
        if ((w2 >> 30) != 2u) continue;  // GFX10 plausible_image check
        candidate_slots->push_back(slot);
        h = (h ^ slot) * 1099511628211ull;
        for (uint32_t dw = 0; dw < 8u; ++dw) {
            uint32_t w = 0;
            std::memcpy(&w, p + dw * 4u, 4);
            h = (h ^ w) * 1099511628211ull;
        }
    }
    return h;
}

}  // namespace playgta6::gpu::cube_array_heap

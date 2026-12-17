#pragma once

// Dynamic buffer offsets (hasDynamicOffset: true) for per-frame CBVs & bounded ReadOnlyStorage (#2419).
//
// Phase 1 promotes eligible Uniform (CBV) bindings in pipeline layouts up to standard WebGPU's
// maxDynamicUniformBuffersPerPipelineLayout (8 across all groups). Phase 2 promotes eligible
// bounded ReadOnlyStorage bindings up to maxDynamicStorageBuffersPerPipelineLayout (4 across all
// groups, prioritizing table/heap SRVs ahead of direct/root SRVs and strictly excluding writable
// Storage). Lifts 256B-aligned offsets into SetBindGroup2 dynamic offsets (zeroing entry.offset so
// immutable GPUBindGroups are shared across draws and frames), and patches dynamic offsets in-place
// during refresh_memory_bind_groups without re-creating bind groups.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::dynamic_cbv {

inline constexpr uint32_t kMaxDynamicUniformBuffers = 8u;
inline constexpr uint32_t kMaxDynamicStorageBuffers = 4u;
inline constexpr uint64_t kUniformOffsetAlignment = 256ull;
inline constexpr uint64_t kStorageOffsetAlignment = 256ull;
inline constexpr uint64_t kMaxDynamicOffset32 = 0xFFFFFF00ull;
inline constexpr size_t kSetBindGroup2DynOffsetDelta =
    sizeof(GpuSetBindGroup2Payload) - offsetof(GpuSetBindGroup2Payload, bind_group_id);
static_assert(kSetBindGroup2DynOffsetDelta == 12u,
              "SetBindGroup2 dynamic offsets must immediately follow the 16-byte payload");

struct PendingState {
    std::vector<uint32_t> offsets;
    uint32_t root_const_mask = 0u;
    bool has_static_relocation = false;
};

struct MemoryDynamicState {
    uint32_t root_const_dyn_mask = 0u;
    std::vector<GpuBindGroupEntry2> static_entries;

    bool static_entries_equal(std::span<const GpuBindGroupEntry2> cur) const noexcept {
        if (static_entries.size() != cur.size()) {
            return false;
        }
        if (cur.empty()) {
            return true;
        }
        return std::memcmp(static_entries.data(), cur.data(), cur.size() * sizeof(GpuBindGroupEntry2)) == 0;
    }
};

// Sorts each group's bindings by ascending @binding, marks root-constants buffers with
// HasDynamicOffset, promotes eligible Uniform CBVs up to kMaxDynamicUniformBuffers (8 total,
// direct/root first then table/heap), and (when enable_ro_storage_promotion is true) promotes
// eligible ReadOnlyStorage bindings up to kMaxDynamicStorageBuffers (4 total, table/heap first then
// direct/root; writable Storage is strictly excluded, though pre-existing dynamic Storage still
// counts toward the 4-slot cap). Idempotent across prewarm serialize/deserialize round-trips.
template <typename GroupVec>
inline void promote_layout_dynamic_buffers(GroupVec& groups,
                                           bool enable_cbv_promotion,
                                           bool enable_ro_storage_promotion,
                                           std::vector<uint8_t>* group_modified) {
    group_modified->assign(groups.size(), uint8_t{0});
    uint32_t used_uniform_dyn = 0u;
    uint32_t used_storage_dyn = 0u;

    // Pass 1: Sort bindings, mark mandatory root constants, and count all pre-existing dynamic buffers.
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        auto& bindings = groups[gi].bindings;
        std::stable_sort(bindings.begin(), bindings.end(), [](const auto& a, const auto& b) {
            return a.entry.binding < b.entry.binding;
        });
        for (auto& b : bindings) {
            if (b.join.root_constants && b.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                (b.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u) {
                b.entry.flags |= GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
                (*group_modified)[gi] = 1u;
            }
            if (b.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                (b.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u) {
                if (b.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform)) {
                    ++used_uniform_dyn;
                } else if (b.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage) ||
                           b.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage)) {
                    ++used_storage_dyn;
                }
            }
        }
    }

    // Pass 2: Promote eligible Uniform CBVs (direct/root first, descriptor-table / heap-indexed next).
    if (enable_cbv_promotion && used_uniform_dyn < kMaxDynamicUniformBuffers) {
        auto is_eligible_cbv = [](const auto& b) noexcept -> bool {
            return b.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                   b.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform) &&
                   b.entry.binding_array_size == 0u &&
                   (b.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u &&
                   !b.join.root_constants && !b.join.sbuf_stride_table && !b.join.cube_array_lut;
        };

        auto promote_cbv_pass = [&](bool direct_only) {
            for (size_t gi = 0; gi < groups.size() && used_uniform_dyn < kMaxDynamicUniformBuffers; ++gi) {
                for (auto& b : groups[gi].bindings) {
                    if (used_uniform_dyn >= kMaxDynamicUniformBuffers) {
                        return;
                    }
                    if (!is_eligible_cbv(b)) {
                        continue;
                    }
                    const bool is_direct =
                        b.join.table_parameter == d3d12_state::kNoIndex &&
                        b.join.heap == d3d12_state::HeapAccess::None;
                    if (direct_only && !is_direct) {
                        continue;
                    }
                    b.entry.flags |= GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
                    (*group_modified)[gi] = 1u;
                    ++used_uniform_dyn;
                }
            }
        };

        promote_cbv_pass(true);
        promote_cbv_pass(false);
    }

    // Pass 3: Promote eligible ReadOnlyStorage (table/heap first because they carry bounded views,
    // then direct/root with any remaining slots up to kMaxDynamicStorageBuffers = 4).
    if (enable_ro_storage_promotion && used_storage_dyn < kMaxDynamicStorageBuffers) {
        auto is_eligible_ro_storage = [](const auto& b) noexcept -> bool {
            return b.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
                   b.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage) &&
                   b.entry.binding_array_size == 0u &&
                   (b.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u &&
                   !b.join.root_constants && !b.join.sbuf_stride_table && !b.join.cube_array_lut;
        };

        auto promote_storage_pass = [&](bool table_or_heap_only) {
            for (size_t gi = 0; gi < groups.size() && used_storage_dyn < kMaxDynamicStorageBuffers; ++gi) {
                for (auto& b : groups[gi].bindings) {
                    if (used_storage_dyn >= kMaxDynamicStorageBuffers) {
                        return;
                    }
                    if (!is_eligible_ro_storage(b)) {
                        continue;
                    }
                    const bool is_table_or_heap =
                        b.join.table_parameter != d3d12_state::kNoIndex ||
                        b.join.heap != d3d12_state::HeapAccess::None;
                    if (table_or_heap_only && !is_table_or_heap) {
                        continue;
                    }
                    b.entry.flags |= GpuBindGroupLayoutEntryFlags::HasDynamicOffset;
                    (*group_modified)[gi] = 1u;
                    ++used_storage_dyn;
                }
            }
        };

        promote_storage_pass(true);
        promote_storage_pass(false);
    }
}

// Backwards-compatible wrapper promoting Uniform CBVs only (enable_ro_storage_promotion = false).
template <typename GroupVec>
inline void promote_layout_dynamic_uniforms(GroupVec& groups,
                                            bool enable_cbv_promotion,
                                            std::vector<uint8_t>* group_modified) {
    promote_layout_dynamic_buffers(groups, enable_cbv_promotion, false, group_modified);
}

// Lifts eligible 256B-aligned Uniform / bounded ReadOnlyStorage offsets out of
// GpuBindGroupEntry2::offset into out->offsets (in layout ascending @binding order), zeroing
// entries[i].offset so identical buffer/size tuples share a single immutable GPUBindGroup across
// draws and frames.
template <typename AllocSizeFn>
inline void lift_dynamic_buffer_offsets(
    std::span<const GpuBindGroupLayoutEntry> layout_entries,
    std::span<const d3d12_state::BindGroupEntry> cached_entries,
    std::span<GpuBindGroupEntry2> entries,
    std::span<const d3d12_state::CachedBindGroup::Relocation> relocations,
    AllocSizeFn&& buffer_allocated_size,
    PendingState* out) {
    out->offsets.clear();
    out->root_const_mask = 0u;
    out->has_static_relocation = false;

    uint64_t lifted_mask[4] = {};
    const size_t n = std::min({layout_entries.size(), cached_entries.size(), entries.size()});
    for (size_t i = 0; i < n; ++i) {
        const GpuBindGroupLayoutEntry& le = layout_entries[i];
        if ((le.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u) {
            continue;
        }
        const size_t dyn_slot = out->offsets.size();
        if (cached_entries[i].kind == d3d12_state::BindResourceKind::RootConstants) {
            if (dyn_slot < 32u) {
                out->root_const_mask |= (uint32_t{1} << dyn_slot);
            }
            out->offsets.push_back(0u);
            continue;
        }
        GpuBindGroupEntry2& entry = entries[i];
        const uint64_t off = entry.offset;
        const uint64_t sz = entry.size;
        const bool is_storage =
            le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage) ||
            le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage);
        const uint64_t align = is_storage ? kStorageOffsetAlignment : kUniformOffsetAlignment;
        bool can_lift = entry.resource_id != 0u &&
                        entry.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer) &&
                        sz != 0u &&
                        sz >= le.min_binding_size &&
                        (!is_storage || (sz & 3u) == 0u) &&
                        (off % align) == 0u &&
                        off <= kMaxDynamicOffset32;
        if (can_lift) {
            const uint64_t allocated = buffer_allocated_size(entry.resource_id);
            if (allocated != 0u && (sz > allocated || off > allocated - sz)) {
                can_lift = false;
            }
        }
        if (can_lift) {
            out->offsets.push_back(static_cast<uint32_t>(off));
            entry.offset = 0u;
            if (i < 256u) {
                lifted_mask[i >> 6] |= (uint64_t{1} << (i & 63u));
            }
        } else {
            out->offsets.push_back(0u);
        }
    }

    for (const d3d12_state::CachedBindGroup::Relocation& r : relocations) {
        const bool is_lifted =
            (!r.storage || r.va != 0ull) && r.entry < 256u &&
            ((lifted_mask[r.entry >> 6] >> (r.entry & 63u)) & 1u) != 0u;
        if (!is_lifted) {
            out->has_static_relocation = true;
            break;
        }
    }
}

// Patches non-root-constant dynamic offset words inside already-encoded SetBindGroup2 packets
// referenced by `set_offsets` (each entry is the encoder byte offset of bind_group_id).
inline void patch_set_bind_group_offsets(CommandEncoder& enc,
                                         std::span<const size_t> set_offsets,
                                         std::span<const uint32_t> dyn_offsets,
                                         uint32_t root_const_mask) noexcept {
    if (set_offsets.empty() || dyn_offsets.empty()) {
        return;
    }
    for (const size_t bg_id_off : set_offsets) {
        const size_t dyn_base = bg_id_off + kSetBindGroup2DynOffsetDelta;
        for (size_t d = 0; d < dyn_offsets.size(); ++d) {
            if (d < 32u && (root_const_mask & (uint32_t{1} << d)) != 0u) {
                continue;
            }
            const uint32_t val = dyn_offsets[d];
            enc.patch(dyn_base + d * sizeof(uint32_t), &val, sizeof(val));
        }
    }
}

}  // namespace playgta6::gpu::dynamic_cbv

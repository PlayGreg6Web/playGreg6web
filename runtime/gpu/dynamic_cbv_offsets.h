#pragma once

// Dynamic uniform buffer offsets (hasDynamicOffset: true) for per-frame CBVs (#2419).
//
// Promotes eligible Uniform (CBV) bindings in pipeline layouts up to standard WebGPU's
// maxDynamicUniformBuffersPerPipelineLayout (8 across all groups), lifts 256B-aligned CBV
// byte offsets into SetBindGroup2 dynamic offsets (zeroing entry.offset so immutable
// GPUBindGroups are shared across draws and frames), and patches CBV dynamic offsets in-place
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
inline constexpr uint64_t kUniformOffsetAlignment = 256ull;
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
// HasDynamicOffset, and (when enable_cbv_promotion is true) promotes eligible Uniform CBVs up to
// kMaxDynamicUniformBuffers (8) total across all groups. Direct/root CBVs are prioritized ahead of
// descriptor-table / heap-indexed CBVs, in deterministic (group_index, ascending binding) order.
// Idempotent across prewarm serialize/deserialize round-trips.
template <typename GroupVec>
inline void promote_layout_dynamic_uniforms(GroupVec& groups,
                                            bool enable_cbv_promotion,
                                            std::vector<uint8_t>* group_modified) {
    group_modified->assign(groups.size(), uint8_t{0});
    uint32_t used_uniform_dyn = 0u;

    // Pass 1: Sort bindings, mark mandatory root constants, and count all pre-existing dynamic uniforms.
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
                b.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform) &&
                (b.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u) {
                ++used_uniform_dyn;
            }
        }
    }

    if (!enable_cbv_promotion || used_uniform_dyn >= kMaxDynamicUniformBuffers) {
        return;
    }

    auto is_eligible_cbv = [](const auto& b) noexcept -> bool {
        return b.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
               b.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform) &&
               b.entry.binding_array_size == 0u &&
               (b.entry.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u &&
               !b.join.root_constants;
    };

    auto promote_pass = [&](bool direct_only) {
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

    // Pass 2a: direct/root CBVs first; Pass 2b: descriptor-table / heap-indexed CBVs next.
    promote_pass(true);
    promote_pass(false);
}

// Lifts eligible 256B-aligned CBV offsets out of GpuBindGroupEntry2::offset into out->offsets
// (in layout ascending @binding order), zeroing entries[i].offset so identical buffer/size tuples
// share a single immutable GPUBindGroup across draws and frames.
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
        if ((layout_entries[i].flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) == 0u) {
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
        bool can_lift = entry.resource_id != 0u &&
                        entry.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer) &&
                        sz != 0u &&
                        (off % kUniformOffsetAlignment) == 0u &&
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
            !r.storage && r.entry < 256u && ((lifted_mask[r.entry >> 6] >> (r.entry & 63u)) & 1u) != 0u;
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

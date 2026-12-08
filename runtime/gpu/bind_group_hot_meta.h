#pragma once

// Hot-path metadata and lock-storm elimination helpers for CommandListBridge::apply_bind_groups(),
// note_bind_group_used_locked(), note_recorded_resources(), and apply_input_assembler() (#2419).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge_prune.h"

namespace playgta6::gpu::bind_group_hot_meta {

// Compact precomputed summary of a GroupLayoutRecord's entries (built once at layout intern time).
struct LayoutHotMeta {
    static constexpr size_t kInlineDynSlots = 12u;
    static constexpr uint8_t kHasSrvTextures = 1u << 0, kHasRwStorageBuffers = 1u << 1,
                             kHasRoStorageBuffers = 1u << 2, kHasWritableStorageTextures = 1u << 3,
                             kDynOverflow = 1u << 4;

    uint8_t flags = 0u;
    uint8_t dyn_count = 0u;
    std::array<uint16_t, kInlineDynSlots> dyn_indices{};

    bool has_dynamic_offsets() const noexcept { return dyn_count != 0u || (flags & kDynOverflow) != 0u; }
    bool dyn_overflow() const noexcept { return (flags & kDynOverflow) != 0u; }
    bool has_srv_textures() const noexcept { return (flags & kHasSrvTextures) != 0u; }
    bool has_rw_storage_buffers() const noexcept { return (flags & kHasRwStorageBuffers) != 0u; }
    bool has_ro_storage_buffers() const noexcept { return (flags & kHasRoStorageBuffers) != 0u; }
    bool has_storage_buffers() const noexcept { return (flags & (kHasRwStorageBuffers | kHasRoStorageBuffers)) != 0u; }
    bool has_writable_storage_textures() const noexcept { return (flags & kHasWritableStorageTextures) != 0u; }

    static LayoutHotMeta build(std::span<const GpuBindGroupLayoutEntry> entries,
                               std::span<const d3d12_state::ShaderBinding> joins) noexcept {
        LayoutHotMeta meta{};
        for (size_t i = 0; i < entries.size(); ++i) {
            const GpuBindGroupLayoutEntry& le = entries[i];
            if ((le.flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u) {
                if ((meta.flags & kDynOverflow) == 0u && meta.dyn_count < kInlineDynSlots && i <= 0xFFFFu) {
                    meta.dyn_indices[meta.dyn_count++] = static_cast<uint16_t>(i);
                } else {
                    meta.flags |= kDynOverflow;
                }
            }
            const auto ltype = static_cast<GpuBindingLayoutType>(le.type);
            if (ltype == GpuBindingLayoutType::Texture) {
                meta.flags |= kHasSrvTextures;
            } else if (ltype == GpuBindingLayoutType::StorageTexture) {
                if (le.binding_type == static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly) ||
                    (i < joins.size() && joins[i].register_class == d3d12_state::DescriptorRangeType::Srv)) {
                    meta.flags |= kHasSrvTextures;
                }
                if (le.binding_type != static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly)) {
                    meta.flags |= kHasWritableStorageTextures;
                }
            } else if (ltype == GpuBindingLayoutType::Buffer) {
                if (le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage)) {
                    meta.flags |= kHasRwStorageBuffers;
                } else if (le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage)) {
                    meta.flags |= kHasRoStorageBuffers;
                }
            }
        }
        return meta;
    }
};

// Bitmask capturing the active scan mode that populated a BoundGroup's metadata vectors.
inline constexpr uint8_t kScanValid = 1u << 0, kScanTraceWrites = 1u << 1, kScanWantCompute = 1u << 2,
                         kScanHasExtHome = 1u << 3, kScanHasPoolHome = 1u << 4, kScanComputeStage = 1u << 5;

inline uint8_t make_bound_meta_flags(bool trace_writes, bool want_compute_scan, bool has_ext_home,
                                     bool has_pool_home, bool is_compute_stage) noexcept {
    return static_cast<uint8_t>(kScanValid | (trace_writes ? kScanTraceWrites : 0u) |
                                (want_compute_scan ? kScanWantCompute : 0u) | (has_ext_home ? kScanHasExtHome : 0u) |
                                (has_pool_home ? kScanHasPoolHome : 0u) | (is_compute_stage ? kScanComputeStage : 0u));
}

// Gathers dynamic offsets via precomputed LayoutHotMeta indices (linear fallback on overflow).
template <size_t StackCap, typename UploadRootConstFn>
inline bool collect_dynamic_offsets(const LayoutHotMeta& meta, std::span<const GpuBindGroupLayoutEntry> layout_entries,
                                    const d3d12_state::CachedBindGroup& cached, UploadRootConstFn&& upload_root_const,
                                    std::array<uint32_t, StackCap>* stack_offsets, uint32_t* offset_count,
                                    std::vector<uint32_t>* heap_offsets) {
    if (!meta.has_dynamic_offsets()) return false;
    auto resolve_slot = [&](size_t entry_idx, size_t dyn_slot) {
        const d3d12_state::BindGroupEntry& e = cached.entries[entry_idx];
        const uint32_t dyn_off =
            e.kind == d3d12_state::BindResourceKind::RootConstants
                ? upload_root_const(e.root_parameter_index, e.root_constants_dword_offset)
                : (dyn_slot < cached.dynamic_offsets.size() ? cached.dynamic_offsets[dyn_slot] : 0u);
        if (heap_offsets->empty() && *offset_count < StackCap) {
            (*stack_offsets)[(*offset_count)++] = dyn_off;
        } else {
            if (heap_offsets->empty()) {
                heap_offsets->assign(stack_offsets->begin(), stack_offsets->begin() + *offset_count);
            }
            heap_offsets->push_back(dyn_off);
            ++(*offset_count);
        }
    };
    if (!meta.dyn_overflow()) {
        for (uint8_t d = 0; d < meta.dyn_count; ++d) resolve_slot(meta.dyn_indices[d], d);
    } else {
        for (size_t i = 0, dyn_slot = 0; i < layout_entries.size(); ++i) {
            if ((layout_entries[i].flags & GpuBindGroupLayoutEntryFlags::HasDynamicOffset) != 0u) {
                resolve_slot(i, dyn_slot++);
            }
        }
    }
    return true;
}

// Populates BoundGroup tracking vectors, skipping work on unchanged same-pass cache hits and
// eliding per-entry loops via LayoutHotMeta flags.
template <typename BoundGroupT, typename WrittenTextureT, typename AllocSizeFn, typename IsExtHomeFn,
          typename IsPoolHomeFn>
inline void populate_bound_group_meta(BoundGroupT& b, uint32_t bind_group_id, uint64_t member, bool was_emitted,
                                      const LayoutHotMeta& meta, std::span<const GpuBindGroupLayoutEntry> layout_entries,
                                      const d3d12_state::CachedBindGroup* cached, bool trace_writes,
                                      bool want_compute_scan, bool has_ext_home, bool has_pool_home,
                                      bool is_compute_stage, AllocSizeFn&& buffer_allocated_size,
                                      IsExtHomeFn&& is_ext_home, IsPoolHomeFn&& is_pool_home) {
    const uint8_t scan_flags =
        make_bound_meta_flags(trace_writes, want_compute_scan, has_ext_home, has_pool_home, is_compute_stage);
    if (!was_emitted && cached != nullptr && bind_group_id != 0u && b.bind_group_id == bind_group_id &&
        b.member == member && b.meta_flags == scan_flags) {
        return;
    }
    b.null_write_entries = cached != nullptr ? cached->null_write_entries : 0u;
    b.written.clear();
    b.written_buffers.clear();
    b.home_writes.clear();
    b.home_reads.clear();
    b.writable_storage.clear();
    b.meta_flags = cached != nullptr ? scan_flags : 0u;
    if (cached == nullptr) return;

    const bool need_storage_scan = (has_ext_home && meta.has_storage_buffers()) ||
                                   ((want_compute_scan || has_pool_home) && meta.has_rw_storage_buffers());
    if (need_storage_scan) {
        if ((is_compute_stage && meta.has_rw_storage_buffers()) || (has_ext_home && meta.has_storage_buffers())) {
            const size_t n = std::min(layout_entries.size(), cached->entries.size());
            for (size_t i = 0; i < n; ++i) {
                const GpuBindGroupLayoutEntry& le = layout_entries[i];
                const d3d12_state::BindGroupEntry& ce = cached->entries[i];
                if (le.type != static_cast<uint8_t>(GpuBindingLayoutType::Buffer) ||
                    ce.kind != d3d12_state::BindResourceKind::Buffer || ce.resource_id == 0u) continue;
                if (le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage)) {
                    if (is_compute_stage) {
                        b.writable_storage.push(ce.resource_id);
                        if (trace_writes) {
                            uint64_t bytes = ce.size;
                            if (bytes == 0u) {
                                const uint64_t allocated = buffer_allocated_size(ce.resource_id);
                                bytes = allocated > ce.offset ? allocated - ce.offset : 0u;
                            }
                            b.written_buffers.push_back({ce.resource_id, ce.offset, bytes});
                        }
                    }
                    if (has_ext_home && is_ext_home(ce.resource_id)) {
                        b.home_writes.push_back({ce.resource_id, ce.offset, ce.size});
                    }
                } else if (le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage) &&
                           has_ext_home && is_ext_home(ce.resource_id)) {
                    b.home_reads.push_back({ce.resource_id, ce.offset, ce.size});
                }
            }
        }
        for (const d3d12_state::CachedBindGroup::Relocation& r : cached->relocations) {
            if (!r.storage || r.entry >= layout_entries.size()) continue;
            const GpuBindGroupLayoutEntry& le = layout_entries[r.entry];
            if (le.type != static_cast<uint8_t>(GpuBindingLayoutType::Buffer)) continue;
            if (le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage)) {
                if ((has_pool_home && r.va == 0ull && is_pool_home(r.buffer_id)) ||
                    (has_ext_home && is_ext_home(r.buffer_id))) {
                    b.home_writes.push_back({r.buffer_id, r.offset, r.size});
                    if (is_compute_stage) b.writable_storage.push(r.buffer_id);
                }
            } else if (le.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage) &&
                       has_ext_home && is_ext_home(r.buffer_id)) {
                b.home_reads.push_back({r.buffer_id, r.offset, r.size});
            }
        }
    }
    if (is_compute_stage && meta.has_writable_storage_textures()) {
        const size_t n = std::min(layout_entries.size(), cached->entries.size());
        for (size_t i = 0; i < n; ++i) {
            const GpuBindGroupLayoutEntry& le = layout_entries[i];
            const d3d12_state::BindGroupEntry& ce = cached->entries[i];
            if (le.type == static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture) &&
                le.binding_type != static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly) &&
                ce.kind == d3d12_state::BindResourceKind::TextureView && ce.resource_id != 0u) {
                const WrittenTextureT w{ce.resource_id, d3d12_state::view_subresource_range(ce.view).first_mip};
                if (std::find(b.written.begin(), b.written.end(), w) == b.written.end()) b.written.push_back(w);
            }
        }
    }
}

// Per-CommandListBridge hot-path dedup state for recorded-resource and bind-group tracking.
struct ClHotState {
    static constexpr size_t kMaxRecordedBgDedup = 4096u;
    static constexpr size_t kMaxIaIds = pso::kMaxVertexBuffers + 1u;

    // Protected by CommandListBridge::recorded_mutex_.
    uint64_t recorded_flush_epoch = ~uint64_t{0};
    bool recorded_matches_epoch = true;

    // Recording-thread only.
    uint64_t bg_note_epoch = ~uint64_t{0}, bg_note_redirects_gen = 0u, redirects_gen = 0u;
    uint32_t last_noted_bg_id = 0u;
    uint64_t last_noted_bg_key = 0u;
    std::unordered_map<uint32_t, uint64_t> recorded_bgs;
    uint64_t ia_note_epoch = ~uint64_t{0};
    uint8_t last_ia_count = 0u;
    std::array<uint32_t, kMaxIaIds> last_ia_ids{};

    bool sync_batch_forward_all(uint64_t cur_epoch, bool was_empty_before) noexcept {
        if (recorded_flush_epoch != cur_epoch) {
            recorded_flush_epoch = cur_epoch;
            recorded_matches_epoch = was_empty_before;
        }
        return !recorded_matches_epoch;
    }
    bool sync_and_should_note_single(uint64_t cur_epoch, bool was_empty_before, bool inserted) noexcept {
        return sync_batch_forward_all(cur_epoch, was_empty_before) || inserted;
    }
    void on_clear_recorded() noexcept { recorded_flush_epoch = ~uint64_t{0}; recorded_matches_epoch = true; }

    void sync_bg_epoch(uint64_t cur_epoch) noexcept {
        if (bg_note_epoch != cur_epoch || bg_note_redirects_gen != redirects_gen) {
            bg_note_epoch = cur_epoch;
            bg_note_redirects_gen = redirects_gen;
            last_noted_bg_id = 0u;
            recorded_bgs.clear();
        }
    }
    bool is_bg_noted(uint32_t bg_id, uint64_t bg_key, uint64_t cur_epoch) noexcept {
        if (bg_id == 0u) return false;
        sync_bg_epoch(cur_epoch);
        if (last_noted_bg_id == bg_id && last_noted_bg_key == bg_key) return true;
        if (const auto it = recorded_bgs.find(bg_id); it != recorded_bgs.end() && it->second == bg_key) {
            last_noted_bg_id = bg_id;
            last_noted_bg_key = bg_key;
            return true;
        }
        return false;
    }
    void mark_bg_noted(uint32_t bg_id, uint64_t bg_key, uint64_t cur_epoch) {
        if (bg_id == 0u) return;
        sync_bg_epoch(cur_epoch);
        last_noted_bg_id = bg_id;
        last_noted_bg_key = bg_key;
        if (const auto it = recorded_bgs.find(bg_id); it != recorded_bgs.end()) {
            it->second = bg_key;
        } else if (recorded_bgs.size() < kMaxRecordedBgDedup) {
            recorded_bgs.emplace(bg_id, bg_key);
        }
    }
    void forget_bg(uint32_t bg_id) noexcept {
        if (bg_id == 0u) return;
        if (last_noted_bg_id == bg_id) last_noted_bg_id = 0u;
        if (!recorded_bgs.empty()) recorded_bgs.erase(bg_id);
    }
    void note_redirects_changed() noexcept { ++redirects_gen; }

    bool check_and_mark_ia(std::span<const uint32_t> ia_ids, uint64_t cur_epoch) noexcept {
        const size_t n = ia_ids.size();
        if (n == 0u || n > kMaxIaIds) { last_ia_count = 0u; return false; }
        if (ia_note_epoch == cur_epoch && last_ia_count == n &&
            std::equal(ia_ids.begin(), ia_ids.end(), last_ia_ids.begin())) {
            return true;
        }
        ia_note_epoch = cur_epoch;
        last_ia_count = static_cast<uint8_t>(n);
        std::copy_n(ia_ids.data(), n, last_ia_ids.data());
        return false;
    }
    void reset_recording() {
        bg_note_epoch = ~uint64_t{0}; bg_note_redirects_gen = 0u;
        last_noted_bg_id = 0u; last_noted_bg_key = 0u;
        if (!recorded_bgs.empty()) {
            bridge::prune::clear_and_trim_hash_container(recorded_bgs, bridge::prune::kCmdListHashBucketFloor);
        }
        ia_note_epoch = ~uint64_t{0}; last_ia_count = 0u;
    }
};

}  // namespace playgta6::gpu::bind_group_hot_meta

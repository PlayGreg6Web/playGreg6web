#pragma once

// Direct alternates for `ro_pack` slots (@group(3) @binding(40 + j), #2419).
//
// The translator (shaders/src/binding_pack_ro_direct.rs) gives a compute stage that packs read-only
// buffers into `pg6_ro_pack` up to 15 spare bindings `pg6_ro_direct_j: array<u32>` and lists them in
// the stage's sidecar table (`"ro_pack": {..., "direct": [40, 41, ...]}`). Per dispatch the runtime
// groups eligible views by `buffer_id` into <= `max_binding_bytes` windows so multiple views into
// the same large buffer share ONE direct binding in place (no copy) and packs only the rest. Header
// contract per slot k (a packed slot never sets bit 31, so the packed layout is unchanged):
//   packed: header[2k] = word_offset,                     header[2k + 1] = word_len
//   direct: header[2k] = (j << 28) | rel_word_offset,     header[2k + 1] = kFlag | word_len
// where j in [0..14] selects `pg6_ro_direct_j` bound at the group's minimum offset rounded down to
// 256 bytes (WebGPU minStorageBufferOffsetAlignment) and `rel_word_offset` (28 bits, up to 1 GiB
// window) is slot k's word offset relative to that binding's start. Alternates the dispatch does
// not use are bound to the pack slice itself (a valid read-only binding nobody reads through them).
//
// A view is cut only when it is larger than one storage binding (kMaxBindingBytes); such views are
// counted as truncated in the plan, like packed views cut by the ro_pack caps.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/ro_pack_bridge.h"

namespace playgta6::gpu::ro_pack_direct {

inline constexpr uint32_t kBindBase = 40;
inline constexpr uint32_t kMaxDirect = 15;  // 16 storage buffers per stage minus pg6_ro_pack (j = 0..14)
inline constexpr uint32_t kFlag = 0x80000000u;
inline constexpr uint32_t kSlotShift = 28u;
inline constexpr uint32_t kRelWordMask = 0x0fffffffu;  // 28-bit relative u32 word offset (up to 1 GiB)
inline constexpr uint64_t kOffsetAlign = ro_pack::kSliceAlignBytes;
// Largest direct binding: the maxStorageBufferBindingSize the worker requests when the adapter
// offers it (wgpu_device_recovery.js caps it at 512 MiB). The WebGPU baseline 128 MiB cut the
// largest views (up to ~174 MiB in game) on every dispatch; on an adapter below this the worker
// clamps the binding to the device limit, as it does for every other storage binding.
inline constexpr uint64_t kMaxBindingBytes = 512ull << 20;

struct Binding {
    uint32_t buffer_id = 0;
    uint32_t slot = 0;  // lowest ro_pack slot it serves (diagnostics only, not part of the binding)
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
};

// The `count` alternates of one dispatch (count = the layout's direct count, all filled after
// fill_unused). Compared and hashed by binding only.
struct Bindings {
    std::array<Binding, kMaxDirect> b{};
    uint32_t count = 0;

    bool operator==(const Bindings& o) const noexcept;
    uint64_t hash() const noexcept;
};

// Plans one ro_pack set with `direct_count` alternates: eligible views are clustered per
// `buffer_id` into <= `max_binding_bytes` windows so multiple views of the same buffer share one
// alternate; up to `direct_count` of the largest windows (by unique covered bytes, ties by lowest
// slot) go to alternates j = 0.. in that order, every other view is packed by
// ro_pack::build_pack_plan(`max_entry_bytes`, `max_total_bytes`). Fills `plan` (header words for
// both kinds, packed copies only, size counters for both) and `out` (count = number of direct
// bindings used; call fill_unused once the slice is known). `scratch` keeps the vectors warm.
struct Scratch {
    struct Group {
        uint32_t buffer_id = 0;
        uint32_t min_slot = 0;
        uint32_t first = 0;
        uint32_t count = 0;
        uint64_t byte_offset = 0;
        uint64_t byte_size = 0;
        uint64_t covered_end = 0;
        uint64_t unique_view_bytes = 0;
    };
    std::vector<ro_pack::ResolvedEntry> packed;
    std::vector<uint32_t> order;
    std::vector<Group> groups;
    std::vector<uint32_t> group_order;
};
void build_plan(std::span<const ro_pack::ResolvedEntry> entries,
                uint32_t direct_count,
                uint32_t max_entry_bytes,
                uint64_t max_total_bytes,
                Scratch* scratch,
                ro_pack::PackPlan* plan,
                Bindings* out,
                uint64_t max_binding_bytes = kMaxBindingBytes);

// Binds alternates `out->count .. direct_count - 1` to `slice` and sets out->count = direct_count.
void fill_unused(Bindings* out, uint32_t direct_count, const ro_pack::Slice& slice) noexcept;

// Layout entry of alternate j (read-only storage buffer at kBindBase + j).
GpuBindGroupLayoutEntry layout_entry(uint32_t j, uint32_t visibility) noexcept;

// Writes the bind group entries of `bindings` to `out` (room for bindings.count) and returns the count.
uint32_t write_bind_entries(const Bindings& bindings, GpuBindGroupEntry2* out) noexcept;

}  // namespace playgta6::gpu::ro_pack_direct

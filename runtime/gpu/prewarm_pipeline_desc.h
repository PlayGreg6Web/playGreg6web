#pragma once

// Full pipeline description for the native pipeline warm list (pipeline_prewarm.h, list version 2).
//
// Everything the host needs to create a title pipeline identically ahead of the title's first use:
//   * the pipeline state key (pso::GraphicsPipelineKey / pso::ComputePipelineKey: stage identities, render
//     target formats, blend / depth / stencil / raster / multisample state, vertex buffer + attribute
//     layout), byte for byte what the creation packet carries;
//   * the shader pack keys of its stages (the module ids are the deterministic PackModuleTable ids);
//   * its pipeline layout: the bind group layouts (entries + register joins) the layout interns from.
// No game bytes: only keys, state and layout shapes.
//
// Blob layout (little endian): u32 version (1 or 2), u32 kind, u64 pack_key0, u64 pack_key1,
// u32 key_bytes + the key bytes, u32 has_layout, [layout: u64 content_id, u32 group_count, per group
// {u64 content_id, u32 binding_count, per binding {GpuBindGroupLayoutEntry (24 bytes), ShaderBinding fields}}].
// Version 2 (written only when the layout has a runtime-owned group; version 1 otherwise, so older lists and
// builds stay readable) appends to the layout: u32 flags (1 = rt_arena, 2 = mesh), [mesh: u32 output group
// visibility, u32 binding type], [rt_arena: u32 count, per address source {u32 kind, u32 index, u32 dword,
// u64 extent, u8 bvh_root}]. The runtime-owned group itself is not stored: the replay interns it again.

// Version 3 (written only when a binding carries a CB root-constant index_offset; version 1/2
// otherwise, so older lists and builds stay readable) appends {u32 cb_index_parameter, u32
// cb_index_dword, u32 cb_index_stride} to each binding and always writes the trailing runtime-group
// flags word (0 when neither rt_arena nor mesh is present).
//
// Version 4 (written when the layout uses ro_pack, st_spill, or dyn_heap, or when any binding
// carries v4 ShaderBinding fields such as root_constants_dword_offset, allow_any_readonly_buffer,
// cb_outer_*, unresolved_reason, index_chain, or root_len_phase) extends each binding with
// {u8 ext_flags, u8 unresolved_reason, [root_constants_dword_offset], [cb_outer_*], [index_chain]}
// and extends the trailing layout flags word with 4 = ro_pack, 8 = st_spill, 16 = dyn_heap:
//   [ro_pack: u32 visibility, u32 direct, u32 entry_count, per entry <v4 binding>]
//   [st_spill: u32 visibility, u32 entry_count, per entry <v4 binding>]
//   [dyn_heap: u8 extra_arenas]
// Version 5 (written when the graphics pipeline uses a runtime-generated mesh-draw vertex stage)
// appends `{u32 max_vertices, u32 max_primitives, u32 vertex_words, u8 has_remap, [u8 count,
// u8 slot[15]]}` after the layout section; `pack_key0` carries the fragment shader's pack key
// (`pack_key1 == 0`) so the warm list remains resolvable against the shader pack.
// Older v1/v2/v3/v4 lists remain readable and unchanged.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/pipeline_prewarm.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu {

inline constexpr uint32_t kPrewarmDescVersion = 1;
inline constexpr uint32_t kPrewarmDescVersionRuntimeGroups = 2;
inline constexpr uint32_t kPrewarmDescVersionCbIndexOffset = 3;
inline constexpr uint32_t kPrewarmDescVersionFullGroup3 = 4;
inline constexpr uint32_t kPrewarmDescVersionMeshDraw = 5;

struct PrewarmPipelineDesc {
    uint32_t kind = kPrewarmKindGraphics;
    uint64_t pack_key0 = 0;  // graphics: vertex pack key (or fragment pack key when has_mesh_vs); compute: compute pack key
    uint64_t pack_key1 = 0;  // graphics: fragment pack key (0 = none, or when has_mesh_vs)
    pso::GraphicsPipelineKey graphics{};
    pso::ComputePipelineKey compute{};
    bool has_layout = false;  // false = layout "auto" (pipeline_layout_id 0)
    bridge::PipelineLayoutDesc layout;
    bool has_mesh_vs = false;  // runtime-generated mesh-draw vertex stage (mesh_draw_vertex_wgsl)
    bridge::MeshOutputLayout mesh_vs_output{};
    bool mesh_vs_has_remap = false;
    bridge::MeshInterstageRemap mesh_vs_remap{};
};

std::vector<uint8_t> encode_prewarm_pipeline_desc(const PrewarmPipelineDesc& desc);
// False when the blob is truncated, from another version or malformed.
bool decode_prewarm_pipeline_desc(const uint8_t* data, size_t size, PrewarmPipelineDesc* out);

}  // namespace playgta6::gpu

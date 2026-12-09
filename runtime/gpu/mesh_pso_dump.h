#pragma once

// Guest shader-bytecode reader and mesh/amplification PSO pipeline-dump capture (#2419).
//
// Extracted from d3d12_guest_resources.cpp so Device::create_mesh_pso can record MS+PS and
// AS+MS+PS pipelines (including full rtv_formats / dsv_format and embedded native stages) into
// pg6_dump/manifest.json before amplification / shader-pack early returns, with zero overhead
// when pipeline dumping is off.

#include <cstdint>

#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/shader_pack_index.h"
#include "gpu/xbox_embedded_native.h"

namespace playgta6::gpu::d3d12_guest {

inline constexpr uint64_t kMaxGuestShaderBytes = 64u << 20;

// Reads a shader's bytecode from guest memory, computes its FNV-1a 64 identity and optional DXBC
// HASH digest / embedded console-native stage, and records both into the active pipeline dump.
// Returns true with *identity == 0 when the bytecode span is empty; false on unreadable input.
bool read_guest_shader(Device& dev, const GuestShaderBytecode& code, const char* stage, uint64_t* identity,
                       Device::DxilDigest* digest = nullptr, Device::NativeStageRecord* embedded = nullptr,
                       xbox::EmbeddedStage want = xbox::EmbeddedStage::Vs);

// Populates a pipeline-cache graphics description from a guest graphics desc for mesh pipelines.
void fill_mesh_graphics_desc(const GuestGraphicsPipelineStateDesc& g, uint64_t draw_vs, uint64_t ps_id,
                             uint32_t root_signature_id, pso::D3D12GraphicsPsoDesc* out);

struct MeshPsoDumpCapture {
    bool captured = false;
    bool ms_read_ok = true;
    bool as_read_ok = true;
    bool ps_read_ok = true;
    uint64_t ms_id = 0;
    uint64_t as_id = 0;
    uint64_t ps_id = 0;
    Device::DxilDigest ms_digest{};
    Device::DxilDigest as_digest{};
    Device::DxilDigest ps_digest{};
    Device::NativeStageRecord embedded_ms{};
    Device::NativeStageRecord embedded_as{};
    Device::NativeStageRecord embedded_ps{};
    uint32_t dump_index = PipelineState::kNoDumpIndex;
};

// When `dev.pipeline_dump()` is active, reads MS, optional AS, and optional PS bytecodes, dumps
// their DXIL containers and embedded native stages, joins against slot-57 native stages, and
// records the pipeline entry in manifest.json. Returns an uncaptured no-op struct when dumping
// is inactive so non-dump paths retain their fast early-return gates.
MeshPsoDumpCapture capture_mesh_pso_for_dump(Device& dev, const GuestGraphicsPipelineStateDesc& g,
                                             const GuestShaderBytecode& ms, const GuestShaderBytecode& as,
                                             bool amplification, const RootSignature* rs);

// Resolves a mesh or paired pixel stage's shader-pack key: joined slot-57 native code identity
// first, then container-embedded native code identity, then DXIL identity (salted by `salt`).
// One DXIL mesh shader can resolve to different keys over time (the joined native stage is indexed
// later), and each key has its own translation and mesh_output record layout. A mesh PSO therefore
// registers its compute stage under the key it resolved, not under mesh_compute_pack_key(DXIL
// identity): under that shared identity two such PSOs got one compute pipeline, and the second PSO's
// draw read records of the other layout (stretched triangles, #3380).
uint64_t find_mesh_stage_pack_key(const Device& dev, const ShaderPackIndex& pack, const Device::DxilDigest& digest,
                                  uint64_t dxil, uint64_t salt, PackStage stage,
                                  const Device::NativeStageRecord& embedded);

}  // namespace playgta6::gpu::d3d12_guest

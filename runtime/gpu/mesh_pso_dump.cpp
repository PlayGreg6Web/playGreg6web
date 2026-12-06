#include "gpu/mesh_pso_dump.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/d3d12_xs_dump.h"
#include "guest/com_bridge.h"

namespace playgta6::gpu::d3d12_guest {

namespace {

std::string hex_u64(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof(b), "0x%" PRIx64, v);
    return b;
}

// The shader kind a DXIL container declares (DXIL part, program header: kind = version >> 16:
// 0 pixel, 1 vertex, 2 geometry, 3 hull, 4 domain, 5 compute, 13 mesh, 14 amplification, ...),
// or -1 when the bytes are not a DXBC container with a DXIL part.
int dxil_shader_kind(const uint8_t* p, size_t n) {
    auto u32 = [&](size_t at) {
        uint32_t v = 0;
        std::memcpy(&v, p + at, 4);
        return v;
    };
    if (n < 32 || u32(0) != 0x43425844u) {  // "DXBC"
        return -1;
    }
    const uint32_t parts = u32(28);
    if (parts > 64 || 32 + uint64_t{parts} * 4 > n) {
        return -1;
    }
    for (uint32_t i = 0; i < parts; ++i) {
        const uint32_t off = u32(32 + i * 4);
        if (uint64_t{off} + 12 > n) {
            return -1;
        }
        if (u32(off) == 0x4C495844u) {  // "DXIL"
            return static_cast<int>(u32(off + 8) >> 16);
        }
    }
    return -1;
}

// The 16-byte digest of a DXBC container's HASH part (after its u32 flags); false without one.
bool dxil_hash_digest(const uint8_t* p, size_t n, Device::DxilDigest* out) {
    auto u32 = [&](size_t at) {
        uint32_t v = 0;
        std::memcpy(&v, p + at, 4);
        return v;
    };
    if (n < 32 || u32(0) != 0x43425844u) {  // "DXBC"
        return false;
    }
    const uint32_t parts = u32(28);
    if (parts > 64 || 32 + uint64_t{parts} * 4 > n) {
        return false;
    }
    for (uint32_t i = 0; i < parts; ++i) {
        const uint32_t off = u32(32 + i * 4);
        if (uint64_t{off} + 8 > n) {
            return false;
        }
        if (u32(off) == 0x48534148u && u32(off + 4) >= 20 && uint64_t{off} + 8 + 20 <= n) {  // "HASH"
            std::memcpy(out->data(), p + off + 12, 16);
            return true;
        }
    }
    return false;
}

// The console-native program of `want` the container carries in its DXIL part
// (xbox_embedded_native.h), as a native stage record; written to the pipeline dump like a slot-57
// stage (metadata: the unpacked FSSM blob). Stays empty without one.
void embedded_native_stage(Device& dev, const std::vector<uint8_t>& bytes, xbox::EmbeddedStage want,
                           Device::NativeStageRecord* out) {
    *out = Device::NativeStageRecord{};
    xbox::EmbeddedNative native;
    std::string error;
    if (!xbox::extract_embedded_native(bytes.data(), bytes.size(), &native, &error)) {
        return;
    }
    const xbox::EmbeddedProgram* p = xbox::find_embedded(native, want);
    if (p == nullptr) {
        return;
    }
    out->code_identity = shader_identity(p->code.data(), p->code.size());
    out->identity = native_stage_identity(p->code.data(), p->code.size(), native.fssm.data(), native.fssm.size());
    out->code_bytes = static_cast<uint32_t>(p->code.size());
    out->metadata_bytes = static_cast<uint32_t>(native.fssm.size());
    uint32_t parsed_cnt = 0;
    if (xbox::parse_fssm_stage_params(native.fssm.data(), native.fssm.size(), want, out->stage_params.data(), 32,
                                      &parsed_cnt)) {
        out->stage_param_count = static_cast<uint8_t>(parsed_cnt);
    }
    if (PipelineDump* dump = dev.pipeline_dump()) {
        const auto kind = want == xbox::EmbeddedStage::Ps   ? PipelineDump::NativeStageKind::Pixel
                          : want == xbox::EmbeddedStage::Cs ? PipelineDump::NativeStageKind::Compute
                          : want == xbox::EmbeddedStage::Ms ? PipelineDump::NativeStageKind::Mesh
                          : want == xbox::EmbeddedStage::As ? PipelineDump::NativeStageKind::Amplification
                                                            : PipelineDump::NativeStageKind::Vertex;
        dump->native_stage(out->code_identity, out->identity, kind, /*layout_b=*/false, p->code.data(), p->code.size(),
                           native.fssm.data(), native.fssm.size());
    }
}

PipelineDump::DumpStageRef resolve_dump_stage_ref(const Device& dev, uint64_t dxil_id,
                                                  const Device::DxilDigest& digest,
                                                  const Device::NativeStageRecord& embedded) {
    PipelineDump::DumpStageRef ref{};
    if (dxil_id == 0) {
        return ref;
    }
    ref.dxil_identity = dxil_id;
    ref.hash_digest = digest;
    Device::NativeStageRecord native{};
    static const Device::DxilDigest kZero{};
    if (dev.native_index_size() != 0 && digest != kZero) {
        dev.find_native_stage(digest, &native);
    }
    if (native.identity == 0 && embedded.identity != 0) {
        native = embedded;
    }
    ref.native_code_identity = native.code_identity;
    ref.native_identity = native.identity;
    return ref;
}

}  // namespace

bool read_guest_shader(Device& dev, const GuestShaderBytecode& code, const char* stage, uint64_t* identity,
                       Device::DxilDigest* digest, Device::NativeStageRecord* embedded, xbox::EmbeddedStage want) {
    *identity = 0;
    if (digest != nullptr) {
        digest->fill(0);
    }
    if (embedded != nullptr) {
        *embedded = Device::NativeStageRecord{};
    }
    if (code.pShaderBytecode == 0 || code.BytecodeLength == 0) {
        return true;
    }
    if (code.BytecodeLength > kMaxGuestShaderBytes) {
        dev.note_bad_argument(std::string("PSO: ") + stage + " bytecode too large");
        return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(code.BytecodeLength));
    if (!com::read_guest(code.pShaderBytecode, bytes.data(), bytes.size())) {
        dev.note_bad_argument(std::string("PSO: unreadable ") + stage + " bytecode at " +
                              hex_u64(code.pShaderBytecode));
        return false;
    }
    *identity = shader_identity(bytes.data(), bytes.size());
    const int kind = dxil_shader_kind(bytes.data(), bytes.size());
    dev.note_shader_size(*identity, bytes.size(), kind);
    Device::DxilDigest d{};
    const bool has_digest = dxil_hash_digest(bytes.data(), bytes.size(), &d);
    if (digest != nullptr) {
        *digest = has_digest ? d : Device::DxilDigest{};
    }
    if (PipelineDump* dump = dev.pipeline_dump()) {
        dump->dxil(*identity, has_digest ? &d : nullptr, kind, bytes.data(), bytes.size());
    }
    if (embedded != nullptr) {
        const uint8_t stage_key = static_cast<uint8_t>(want);
        if (dev.pipeline_dump() == nullptr && dev.find_cached_embedded_native(*identity, stage_key, embedded)) {
            return true;
        }
        embedded_native_stage(dev, bytes, want, embedded);
        dev.cache_embedded_native(*identity, stage_key, *embedded);
    }
    return true;
}

void fill_mesh_graphics_desc(const GuestGraphicsPipelineStateDesc& g, uint64_t draw_vs, uint64_t ps_id,
                             uint32_t root_signature_id, pso::D3D12GraphicsPsoDesc* out) {
    pso::D3D12GraphicsPsoDesc& d = *out;
    d = pso::D3D12GraphicsPsoDesc{};
    d.vs = draw_vs;
    d.ps = ps_id;
    d.root_signature_id = root_signature_id;
    convert_blend_desc(g.BlendState, &d.BlendState);
    d.SampleMask = g.SampleMask;
    convert_rasterizer_desc(g.RasterizerState, &d.RasterizerState);
    convert_depth_stencil_desc(g.DepthStencilState, &d.DepthStencilState);
    d.PrimitiveTopologyType = pso::D3D12PrimitiveTopologyType::Triangle;
    d.NumRenderTargets = std::min<uint32_t>(g.NumRenderTargets, pso::kD3D12SimultaneousRenderTargetCount);
    for (int i = 0; i < 8; ++i) {
        d.RTVFormats[i] = static_cast<pso::DxgiFormat>(g.RTVFormats[i]);
    }
    d.DSVFormat = static_cast<pso::DxgiFormat>(g.DSVFormat);
    d.SampleDesc.Count = g.SampleCount;
    d.SampleDesc.Quality = g.SampleQuality;
}

MeshPsoDumpCapture capture_mesh_pso_for_dump(Device& dev, const GuestGraphicsPipelineStateDesc& g,
                                             const GuestShaderBytecode& ms, const GuestShaderBytecode& as,
                                             bool amplification, const RootSignature* rs) {
    MeshPsoDumpCapture out{};
    PipelineDump* dump = dev.pipeline_dump();
    if (dump == nullptr) {
        return out;
    }
    out.captured = true;
    out.ms_read_ok = read_guest_shader(dev, ms, "MS", &out.ms_id, &out.ms_digest, &out.embedded_ms,
                                       xbox::EmbeddedStage::Ms);
    if (amplification || (as.pShaderBytecode != 0 && as.BytecodeLength != 0)) {
        out.as_read_ok = read_guest_shader(dev, as, "AS", &out.as_id, &out.as_digest, &out.embedded_as,
                                           xbox::EmbeddedStage::As);
    }
    out.ps_read_ok = read_guest_shader(dev, g.PS, "PS", &out.ps_id, &out.ps_digest, &out.embedded_ps,
                                       xbox::EmbeddedStage::Ps);
    if (out.ms_id != 0 || out.as_id != 0 || out.ps_id != 0) {
        const PipelineDump::DumpStageRef ms_ref =
            resolve_dump_stage_ref(dev, out.ms_id, out.ms_digest, out.embedded_ms);
        const PipelineDump::DumpStageRef as_ref =
            resolve_dump_stage_ref(dev, out.as_id, out.as_digest, out.embedded_as);
        const PipelineDump::DumpStageRef ps_ref =
            resolve_dump_stage_ref(dev, out.ps_id, out.ps_digest, out.embedded_ps);
        pso::D3D12GraphicsPsoDesc desc{};
        const uint32_t rs_id = rs != nullptr ? static_cast<uint32_t>(rs->signature().hash()) : 0u;
        fill_mesh_graphics_desc(g, /*draw_vs=*/0, out.ps_id, rs_id, &desc);
        out.dump_index =
            dump->mesh_pipeline(ms_ref, as_ref, ps_ref, desc, rs, rs != nullptr ? &rs->signature().desc() : nullptr);
    }
    return out;
}

uint64_t find_mesh_stage_pack_key(const Device& dev, const ShaderPackIndex& pack, const Device::DxilDigest& digest,
                                  uint64_t dxil, uint64_t salt, PackStage stage,
                                  const Device::NativeStageRecord& embedded) {
    static const Device::DxilDigest kZero{};
    Device::NativeStageRecord native{};
    if (dev.native_index_size() != 0 && digest != kZero) {
        dev.find_native_stage(digest, &native);
    }
    // The joined slot-57 stage first, then the container's own native stage, then the DXIL identity.
    for (uint64_t k : {native.identity != 0 ? native.code_identity : uint64_t{0},
                       embedded.identity != 0 ? embedded.code_identity : uint64_t{0}, dxil}) {
        auto it = k != 0 ? pack.find(k ^ salt) : pack.end();
        if (it != pack.end() && it->second == stage) {
            return k ^ salt;
        }
    }
    return 0;
}

}  // namespace playgta6::gpu::d3d12_guest

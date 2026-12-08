// Targeted tests for Wave 2 / R8 3D descriptor & binding join fixes (#2419):
//   1. Multi-Constants32Bit root parameter matching & root_constants_dword_offset (`into`) slice upload.
//   2. Typed buffer SRV/UAV element byte size (`dxgi_typed_buffer_element_bytes`) & outside-RS
//      ReadOnlyStorage allowing SRV, UAV buffer, and CBV descriptors.
//   3. ComparisonSampler promotion (`depth_compare_func == 0` -> NEVER), InlineSampler comparison
//      hinting, and StaticSampler visibility + comparison filter class selection.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/buffer_view_format.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/pso_cache.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_binding_join_rc_typed_samplers.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu;
namespace d3d = playgta6::gpu::d3d12_state;
namespace bridge = playgta6::gpu::bridge;
namespace pso = playgta6::gpu::pso;
namespace hw = playgta6::gpu::gfx10;

struct Packet {
    GpuOpcode opcode{};
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode_packets(const CommandEncoder& enc, size_t from = 0) {
    std::vector<Packet> out;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        off += sizeof(h);
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(enc.data() + off, enc.data() + off + h.payload_bytes);
        off += h.payload_bytes;
        out.push_back(std::move(p));
    }
    CHECK(off == enc.size());
    return out;
}

template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    T v{};
    CHECK(p.payload.size() >= offset + sizeof(T));
    if (p.payload.size() >= offset + sizeof(T)) {
        std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    }
    return v;
}

bridge::BridgeOptions make_bridge_options(uint32_t first_id = 100) {
    bridge::BridgeOptions o;
    auto next = std::make_shared<std::atomic<uint32_t>>(first_id);
    o.id_allocator = [next] { return next->fetch_add(1); };
    o.root_constant_ring_bytes = 1u << 16;
    return o;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg, d3d::DescriptorHeapType type, uint32_t n) {
    d3d::DescriptorHeapDesc desc{};
    desc.type = type;
    desc.num_descriptors = n;
    desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok);
    return heap;
}

struct VaMap {
    uint64_t va = 0;
    uint32_t resource_id = 0;
    uint64_t size = 0;
};

bool resolve_va_single(void* user, uint64_t gpu_address, d3d::GpuVaResolution* out) {
    const auto* m = static_cast<const VaMap*>(user);
    if (gpu_address < m->va || gpu_address >= m->va + m->size) {
        return false;
    }
    out->resource_id = m->resource_id;
    out->offset = gpu_address - m->va;
    out->resource_size = m->size;
    return true;
}

// ---------------------------------------------------------------------------
// 1. Multi-Constants32Bit root parameter matching & `into > 0` slice upload
// ---------------------------------------------------------------------------

void test_multi_root_constants_and_dword_offset() {
    // Compute RS with two Constants32Bit root parameters:
    //   param 0: b0 space0, 8 dwords (user SGPRs s4..s11)
    //   param 1: b1 space0, 4 dwords (user SGPRs s12..s15)
    d3d::RootSignatureDesc rs_desc{};
    d3d::RootParameterDesc rc0{};
    rc0.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc0.shader_register = 0;
    rc0.register_space = 0;
    rc0.num_32bit_values = 8;
    d3d::RootParameterDesc rc1{};
    rc1.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc1.shader_register = 1;
    rc1.register_space = 0;
    rc1.num_32bit_values = 4;
    rs_desc.parameters = {rc0, rc1};

    StageReflection cs{};
    cs.stage = ReflectedStage::Compute;
    auto add_rc = [&](uint16_t binding, uint32_t sgpr) {
        ReflectedBinding b{};
        b.group = 0;
        b.binding = binding;
        b.kind = ReflectedBindingKind::Uniform;
        b.source = ReflectedSource::RootConstants;
        b.set_user_sgpr(sgpr);
        b.min_binding_size = 16;
        cs.bindings.push_back(b);
    };
    add_rc(0, 4);   // param 0, into = 0
    add_rc(1, 8);   // param 0, into = 4
    add_rc(2, 12);  // param 1, into = 0
    add_rc(3, 14);  // param 1, into = 2

    bridge::PipelineLayoutDesc pl{};
    std::string report;
    CHECK(join_pipeline_layout(rs_desc, /*compute=*/true, {{GpuShaderStageBits::Compute, &cs}}, &pl, &report));
    CHECK(report.empty());
    CHECK(pl.groups.size() == 1 && pl.groups[0].bindings.size() == 4);

    // Reflection join preserves exact (shader_register, register_space) and `into` dword offset.
    CHECK(pl.groups[0].bindings[0].join.root_constants);
    CHECK(pl.groups[0].bindings[0].join.shader_register == 0 &&
          pl.groups[0].bindings[0].join.root_constants_dword_offset == 0);
    CHECK(pl.groups[0].bindings[1].join.root_constants);
    CHECK(pl.groups[0].bindings[1].join.shader_register == 0 &&
          pl.groups[0].bindings[1].join.root_constants_dword_offset == 4);
    CHECK(pl.groups[0].bindings[2].join.root_constants);
    CHECK(pl.groups[0].bindings[2].join.shader_register == 1 &&
          pl.groups[0].bindings[2].join.root_constants_dword_offset == 0);
    CHECK(pl.groups[0].bindings[3].join.root_constants);
    CHECK(pl.groups[0].bindings[3].join.shader_register == 1 &&
          pl.groups[0].bindings[3].join.root_constants_dword_offset == 2);

    // BindGroupPlan resolves each binding to the exact parameter index + dword offset.
    d3d::RootSignature rs{};
    CHECK(d3d::RootSignature::build(rs_desc, &rs).ok());
    std::vector<d3d::ShaderBinding> joins;
    for (const auto& lb : pl.groups[0].bindings) {
        joins.push_back(lb.join);
    }
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, joins, d3d::WebGpuStage::Compute);
    CHECK(plan.unresolved_count() == 0);
    CHECK(plan.entries().size() == 4);
    CHECK(plan.entries()[0].source == d3d::PlanSource::RootConstants &&
          plan.entries()[0].root_parameter_index == 0 && plan.entries()[0].root_constants_dword_offset == 0);
    CHECK(plan.entries()[1].source == d3d::PlanSource::RootConstants &&
          plan.entries()[1].root_parameter_index == 0 && plan.entries()[1].root_constants_dword_offset == 4);
    CHECK(plan.entries()[2].source == d3d::PlanSource::RootConstants &&
          plan.entries()[2].root_parameter_index == 1 && plan.entries()[2].root_constants_dword_offset == 0);
    CHECK(plan.entries()[3].source == d3d::PlanSource::RootConstants &&
          plan.entries()[3].root_parameter_index == 1 && plan.entries()[3].root_constants_dword_offset == 2);

    // Changing root_constants_dword_offset changes BindGroupPlan::hash() and fails same_join().
    std::vector<d3d::ShaderBinding> shifted_joins = joins;
    shifted_joins[1].root_constants_dword_offset = 5;
    CHECK(!d3d::same_join(joins[1], shifted_joins[1]));
    const d3d::BindGroupPlan shifted_plan = d3d::BindGroupPlan::build(rs, shifted_joins, d3d::WebGpuStage::Compute);
    CHECK(shifted_plan.hash() != plan.hash());

    // Legacy fallback: root_constants=true with kNoIndex or unmatched register still binds first matching param.
    d3d::RootSignatureDesc single_b5_desc{};
    d3d::RootParameterDesc rc5{};
    rc5.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc5.shader_register = 5;
    rc5.num_32bit_values = 4;
    single_b5_desc.parameters = {rc5};
    d3d::RootSignature single_b5{};
    CHECK(d3d::RootSignature::build(single_b5_desc, &single_b5).ok());
    d3d::ShaderBinding legacy_default{};
    legacy_default.binding = 0;
    legacy_default.root_constants = true;  // default shader_register == 0 != 5
    d3d::ShaderBinding legacy_no_idx{};
    legacy_no_idx.binding = 1;
    legacy_no_idx.root_constants = true;
    legacy_no_idx.shader_register = d3d::kNoIndex;
    const d3d::ShaderBinding legacy_list[] = {legacy_default, legacy_no_idx};
    const d3d::BindGroupPlan legacy_plan = d3d::BindGroupPlan::build(single_b5, legacy_list, d3d::WebGpuStage::Compute);
    CHECK(legacy_plan.unresolved_count() == 0);
    CHECK(legacy_plan.entries()[0].root_parameter_index == 0 && legacy_plan.entries()[1].root_parameter_index == 0);

    // End-to-end CommandListBridge dispatch: verify exact ring slice uploads + zero-thrash cache reuse.
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_bridge_options(100), &states);

    constexpr uint64_t kCs = 0x12345678ull;
    dev.register_shader_module(kCs, 3);
    dev.register_pipeline_layout(kCs, 0, pl);
    pso::D3D12ComputePsoDesc cpd{};
    cpd.cs = kCs;
    cpd.root_signature_id = 1;
    auto cs_pso = dev.create_compute_pipeline_state(cpd, &rs);
    CHECK(cs_pso != nullptr);

    CommandEncoder enc;
    bridge::CommandListBridge cl(dev, enc);
    cl.Reset();
    CHECK(cl.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    cl.SetComputePipelineState(cs_pso.get());
    const uint32_t v0[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    const uint32_t v1[4] = {20, 21, 22, 23};
    CHECK(cl.SetComputeRoot32BitConstants(0, 8, v0, 0) == d3d::Status::Ok);
    CHECK(cl.SetComputeRoot32BitConstants(1, 4, v1, 0) == d3d::Status::Ok);
    cl.Dispatch(1, 1, 1);

    const uint64_t uploads_after_first = cl.stats().root_constant_uploads;
    CHECK(uploads_after_first == 4);

    // Second dispatch with identical values must hit all 4 (bp, param, dword_offset) cache slots.
    cl.Dispatch(1, 1, 1);
    CHECK(cl.stats().root_constant_uploads == 4);

    // Decode ring WriteBuffer packets and SetBindGroup2 dynamic offsets from first dispatch.
    const std::vector<Packet> pkts = decode_packets(enc);
    std::vector<uint32_t> dyn_offsets;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::SetBindGroup2) {
            const auto hdr = pod<GpuSetBindGroup2Payload>(p);
            if (hdr.group_index == 0) {
                CHECK(hdr.dynamic_offset_count == 4);
                dyn_offsets.resize(hdr.dynamic_offset_count);
                std::memcpy(dyn_offsets.data(), p.payload.data() + sizeof(GpuSetBindGroup2Payload),
                            hdr.dynamic_offset_count * sizeof(uint32_t));
                break;
            }
        }
    }
    CHECK(dyn_offsets.size() == 4);
    // All 4 dynamic offsets must be distinct and 256-byte aligned.
    for (size_t i = 0; i < dyn_offsets.size(); ++i) {
        CHECK(dyn_offsets[i] % 256u == 0u);
        for (size_t j = i + 1; j < dyn_offsets.size(); ++j) {
            CHECK(dyn_offsets[i] != dyn_offsets[j]);
        }
    }

    // Mutate only dword 5 of param 0 (15 -> 99): param 0 (offset 0 and offset 4) re-upload,
    // while param 1 (offset 0 and offset 2) remain cached.
    const size_t mark = enc.size();
    const uint32_t updated = 99;
    CHECK(cl.SetComputeRoot32BitConstants(0, 1, &updated, 5) == d3d::Status::Ok);
    cl.Dispatch(1, 1, 1);
    CHECK(cl.stats().root_constant_uploads == 6);
    const std::vector<Packet> pkts2 = decode_packets(enc, mark);
    std::vector<uint32_t> dyn_offsets2;
    for (const Packet& p : pkts2) {
        if (p.opcode == GpuOpcode::SetBindGroup2) {
            const auto hdr = pod<GpuSetBindGroup2Payload>(p);
            if (hdr.group_index == 0) {
                dyn_offsets2.resize(hdr.dynamic_offset_count);
                std::memcpy(dyn_offsets2.data(), p.payload.data() + sizeof(GpuSetBindGroup2Payload),
                            hdr.dynamic_offset_count * sizeof(uint32_t));
            }
        }
    }
    CHECK(dyn_offsets2.size() == 4);
    CHECK(dyn_offsets2[0] != dyn_offsets[0]);
    CHECK(dyn_offsets2[1] != dyn_offsets[1]);
    CHECK(dyn_offsets2[2] == dyn_offsets[2]);
    CHECK(dyn_offsets2[3] == dyn_offsets[3]);
    cl.Close();

    // Deferred ring_coalescer_ writes flush on Close(); verify all uploaded slices bit-exactly.
    const std::vector<Packet> closed_pkts = decode_packets(enc);
    auto read_ring_words = [&](uint32_t ring_offset) -> std::array<uint32_t, 8> {
        std::array<uint32_t, 8> out{};
        bool found = false;
        for (const Packet& p : closed_pkts) {
            if (p.opcode == GpuOpcode::WriteBuffer) {
                const auto hdr = pod<GpuWriteBufferPayload>(p);
                if (ring_offset >= hdr.dst_offset && ring_offset + 256u <= hdr.dst_offset + hdr.data_len) {
                    const size_t rel = static_cast<size_t>(ring_offset - hdr.dst_offset);
                    std::memcpy(out.data(), p.payload.data() + sizeof(GpuWriteBufferPayload) + rel, sizeof(out));
                    found = true;
                }
            }
        }
        CHECK(found);
        return out;
    };

    const auto w0 = read_ring_words(dyn_offsets[0]);
    CHECK(w0[0] == 10 && w0[3] == 13 && w0[4] == 14 && w0[7] == 17);
    const auto w1 = read_ring_words(dyn_offsets[1]);
    CHECK(w1[0] == 14 && w1[1] == 15 && w1[2] == 16 && w1[3] == 17 && w1[4] == 0 && w1[7] == 0);
    const auto w2 = read_ring_words(dyn_offsets[2]);
    CHECK(w2[0] == 20 && w2[1] == 21 && w2[2] == 22 && w2[3] == 23 && w2[4] == 0);
    const auto w3 = read_ring_words(dyn_offsets[3]);
    CHECK(w3[0] == 22 && w3[1] == 23 && w3[2] == 0 && w3[3] == 0);
}

// ---------------------------------------------------------------------------
// 2. Typed buffer SRV/UAV element size & outside-RS ReadOnlyStorage
// ---------------------------------------------------------------------------

void test_typed_buffer_element_size_and_outside_rs_ro_storage() {
    // Direct unit checks on dxgi_typed_buffer_element_bytes.
    CHECK(d3d::dxgi_typed_buffer_element_bytes(0) == 0u);
    CHECK(d3d::dxgi_typed_buffer_element_bytes(2) == 16u);   // R32G32B32A32_FLOAT
    CHECK(d3d::dxgi_typed_buffer_element_bytes(6) == 12u);   // R32G32B32_FLOAT
    CHECK(d3d::dxgi_typed_buffer_element_bytes(10) == 8u);   // R16G16B16A16_FLOAT
    CHECK(d3d::dxgi_typed_buffer_element_bytes(16) == 8u);   // R32G32_FLOAT
    CHECK(d3d::dxgi_typed_buffer_element_bytes(24) == 4u);   // R10G10B10A2_UNORM
    CHECK(d3d::dxgi_typed_buffer_element_bytes(26) == 4u);   // R11G11B10_FLOAT
    CHECK(d3d::dxgi_typed_buffer_element_bytes(28) == 4u);   // R8G8B8A8_UNORM
    CHECK(d3d::dxgi_typed_buffer_element_bytes(41) == 4u);   // R32_FLOAT
    CHECK(d3d::dxgi_typed_buffer_element_bytes(49) == 2u);   // R8G8_UNORM
    CHECK(d3d::dxgi_typed_buffer_element_bytes(54) == 2u);   // R16_FLOAT
    CHECK(d3d::dxgi_typed_buffer_element_bytes(61) == 1u);   // R8_UNORM
    CHECK(d3d::dxgi_typed_buffer_element_bytes(71) == 0u);   // BC1_UNORM (block-compressed)

    // Descriptor table RS declaring only 1 SRV (t0) and 1 UAV (u0) -> slots 0 and 1.
    d3d::RootSignatureDesc rs_desc{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc r_srv{};
    r_srv.range_type = d3d::DescriptorRangeType::Srv;
    r_srv.num_descriptors = 1;
    r_srv.base_shader_register = 0;
    d3d::DescriptorRangeDesc r_uav{};
    r_uav.range_type = d3d::DescriptorRangeType::Uav;
    r_uav.num_descriptors = 1;
    r_uav.base_shader_register = 0;
    tbl.ranges = {r_srv, r_uav};
    rs_desc.parameters = {tbl};

    d3d::RootSignature rs{};
    CHECK(d3d::RootSignature::build(rs_desc, &rs).ok());

    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeap* heap = make_heap(reg, d3d::DescriptorHeapType::CbvSrvUav, 8);

    // Slot 0: Typed R32G32B32A32_FLOAT SRV with FirstElement=5, NumElements=12 -> offset=80, size=192.
    d3d::ViewDesc typed_srv{};
    typed_srv.format = 2;  // DXGI_FORMAT_R32G32B32A32_FLOAT
    typed_srv.dimension = d3d::ViewDimension::Buffer;
    typed_srv.first_element = 5;
    typed_srv.num_elements = 12;
    CHECK(reg.create_shader_resource_view(501, &typed_srv, heap->cpu_handle(0)) == d3d::Status::Ok);

    // Slot 1: Typed R11G11B10_FLOAT UAV with FirstElement=3, NumElements=10 -> offset=12, size=40.
    d3d::ViewDesc typed_uav{};
    typed_uav.format = 26;  // DXGI_FORMAT_R11G11B10_FLOAT
    typed_uav.dimension = d3d::ViewDimension::Buffer;
    typed_uav.first_element = 3;
    typed_uav.num_elements = 10;
    CHECK(reg.create_unordered_access_view(502, 0, &typed_uav, heap->cpu_handle(1)) == d3d::Status::Ok);

    // Slot 2 (outside RS): Structured UAV buffer (stride 16, first=2, count=4 -> offset=32, size=64).
    d3d::ViewDesc uav_buf{};
    uav_buf.dimension = d3d::ViewDimension::Buffer;
    uav_buf.first_element = 2;
    uav_buf.num_elements = 4;
    uav_buf.structure_byte_stride = 16;
    CHECK(reg.create_unordered_access_view(503, 0, &uav_buf, heap->cpu_handle(2)) == d3d::Status::Ok);

    // Slot 3 (outside RS): CBV at GPU VA 0x10000 + 256, size 512.
    d3d::ConstantBufferViewDesc cbv{};
    cbv.buffer_location = 0x10100ull;
    cbv.size_in_bytes = 512;
    CHECK(reg.create_constant_buffer_view(&cbv, heap->cpu_handle(3)) == d3d::Status::Ok);

    // Slot 4 (outside RS): UAV 2D texture (must NOT match allow_any_readonly_buffer!).
    d3d::ViewDesc uav_tex{};
    uav_tex.format = 28;
    uav_tex.dimension = d3d::ViewDimension::Texture2D;
    CHECK(reg.create_unordered_access_view(504, 0, &uav_tex, heap->cpu_handle(4)) == d3d::Status::Ok);

    // Slot 5 (outside RS): Buffer SRV with format==0, stride==0, flags==0 (preserves offset=0, size=0).
    d3d::ViewDesc untyped_srv{};
    untyped_srv.format = 0;
    untyped_srv.dimension = d3d::ViewDimension::Buffer;
    untyped_srv.first_element = 7;
    untyped_srv.num_elements = 9;
    CHECK(reg.create_shader_resource_view(505, &untyped_srv, heap->cpu_handle(5)) == d3d::Status::Ok);

    // Stage reflection referencing slots 0..5 through user SGPR s4 (compute base = 4).
    StageReflection cs{};
    cs.stage = ReflectedStage::Compute;
    auto add_tbl = [&](uint16_t binding, ReflectedBindingKind kind, uint32_t slot) {
        ReflectedBinding b{};
        b.group = 0;
        b.binding = binding;
        b.kind = kind;
        b.source = ReflectedSource::Table;
        b.set_user_sgpr(4);
        b.set_table_byte_offset(slot * kTableSlotBytes);
        cs.bindings.push_back(b);
    };
    add_tbl(0, ReflectedBindingKind::ReadOnlyStorage, 0);  // declared SRV (typed R32G32B32A32_FLOAT)
    add_tbl(1, ReflectedBindingKind::Storage, 1);          // declared UAV (typed R11G11B10_FLOAT)
    add_tbl(2, ReflectedBindingKind::ReadOnlyStorage, 2);  // outside-RS ReadOnlyStorage -> UAV buffer
    add_tbl(3, ReflectedBindingKind::ReadOnlyStorage, 3);  // outside-RS ReadOnlyStorage -> CBV
    add_tbl(4, ReflectedBindingKind::ReadOnlyStorage, 4);  // outside-RS ReadOnlyStorage -> UAV texture (rejected)
    add_tbl(5, ReflectedBindingKind::ReadOnlyStorage, 5);  // outside-RS ReadOnlyStorage -> format==0 SRV

    bridge::PipelineLayoutDesc pl{};
    std::string report;
    CHECK(join_pipeline_layout(rs_desc, /*compute=*/true, {{GpuShaderStageBits::Compute, &cs}}, &pl, &report));
    CHECK(report.empty());
    CHECK(pl.groups.size() == 1 && pl.groups[0].bindings.size() == 6);
    CHECK(!pl.groups[0].bindings[0].join.allow_any_readonly_buffer);
    CHECK(!pl.groups[0].bindings[1].join.allow_any_readonly_buffer);
    CHECK(pl.groups[0].bindings[2].join.allow_any_readonly_buffer);
    CHECK(pl.groups[0].bindings[3].join.allow_any_readonly_buffer);
    CHECK(pl.groups[0].bindings[4].join.allow_any_readonly_buffer);
    CHECK(pl.groups[0].bindings[5].join.allow_any_readonly_buffer);

    std::vector<d3d::ShaderBinding> joins;
    for (const auto& lb : pl.groups[0].bindings) {
        joins.push_back(lb.join);
    }
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, joins, d3d::WebGpuStage::Compute);
    CHECK(plan.unresolved_count() == 0);

    d3d::RootArgumentState state;
    d3d::DescriptorHeap* bound_heaps[] = {heap};
    CHECK(state.set_descriptor_heaps(1, bound_heaps) == d3d::Status::Ok);
    CHECK(state.set_root_signature(d3d::BindPoint::Compute, &rs) == d3d::Status::Ok);
    CHECK(state.set_descriptor_table(d3d::BindPoint::Compute, 0, heap->gpu_start()) == d3d::Status::Ok);

    VaMap va_map{0x10000ull, 600u, 4096ull};
    d3d::BindGroupCache cache;
    const d3d::BindGroupLookup res =
        cache.get_or_build(state, d3d::BindPoint::Compute, plan, 1, &resolve_va_single, &va_map);
    CHECK(res.status == d3d::Status::Ok && res.bind_group != nullptr);
    const auto& entries = res.bind_group->entries;
    CHECK(entries.size() == 6);

    // Slot 0: Typed R32G32B32A32_FLOAT SRV -> offset = 5*16 = 80, size = 12*16 = 192.
    CHECK(entries[0].kind == d3d::BindResourceKind::Buffer && entries[0].resource_id == 501);
    CHECK(entries[0].offset == 80u && entries[0].size == 192u);

    // Slot 1: Typed R11G11B10_FLOAT UAV -> offset = 3*4 = 12, size = 10*4 = 40.
    CHECK(entries[1].kind == d3d::BindResourceKind::Buffer && entries[1].resource_id == 502);
    CHECK(entries[1].offset == 12u && entries[1].size == 40u);

    // Slot 2: Outside-RS ReadOnlyStorage reading UAV buffer -> Buffer, offset=32, size=64.
    CHECK(entries[2].kind == d3d::BindResourceKind::Buffer && entries[2].resource_id == 503);
    CHECK(entries[2].offset == 32u && entries[2].size == 64u);

    // Slot 3: Outside-RS ReadOnlyStorage reading CBV -> Buffer, resource=600, offset=256, size=512.
    CHECK(entries[3].kind == d3d::BindResourceKind::Buffer && entries[3].resource_id == 600);
    CHECK(entries[3].offset == 256u && entries[3].size == 512u);

    // Slot 4: Outside-RS ReadOnlyStorage over UAV 2D texture -> Null (only buffer UAVs allowed).
    CHECK(entries[4].kind == d3d::BindResourceKind::Null);

    // Slot 5: Format==0, stride==0, flags==0 -> existing behavior preserved (offset=0, size=0).
    CHECK(entries[5].kind == d3d::BindResourceKind::Buffer && entries[5].resource_id == 505);
    CHECK(entries[5].offset == 0u && entries[5].size == 0u);

    // Without allow_any_readonly_buffer, a direct-table SRV reading a UAV buffer slot stays Null.
    d3d::ShaderBinding strict_srv{};
    strict_srv.binding = 0;
    strict_srv.register_class = d3d::DescriptorRangeType::Srv;
    strict_srv.table_parameter = 0;
    strict_srv.table_slot = 2;  // holds UAV buffer
    strict_srv.allow_any_readonly_buffer = false;
    const d3d::ShaderBinding strict_list[] = {strict_srv};
    const d3d::BindGroupPlan strict_plan = d3d::BindGroupPlan::build(rs, strict_list, d3d::WebGpuStage::Compute);
    const d3d::BindGroupLookup strict_res =
        cache.get_or_build(state, d3d::BindPoint::Compute, strict_plan, 2, &resolve_va_single, &va_map);
    CHECK(strict_res.status == d3d::Status::Ok && strict_res.bind_group != nullptr);
    CHECK(strict_res.bind_group->entries[0].kind == d3d::BindResourceKind::Null);
}

// ---------------------------------------------------------------------------
// 3. ComparisonSampler promotion (`depth_compare_func == 0`) & StaticSampler visibility
// ---------------------------------------------------------------------------

void test_comparison_sampler_promotion_and_static_sampler_visibility() {
    // 3A: sampler_for_binding promotes non-comparison sampler to comparison when layout requires it.
    d3d::SamplerDesc plain{};
    plain.filter = 0x15;  // MIN_MAG_MIP_LINEAR, reduction=0
    plain.comparison_func = 0;
    bool changed = false;
    const d3d::SamplerDesc promoted =
        bridge::sampler_for_binding(plain, static_cast<uint8_t>(GpuSamplerBindingType::Comparison), &changed);
    CHECK(changed);
    CHECK(((promoted.filter >> 7) & 0x3u) == 1u);
    CHECK(promoted.comparison_func == 1u);  // D3D12_COMPARISON_FUNC_NEVER (GFX10 depth_compare_func == 0)
    bool exact = false;
    const GpuCreateSampler2Payload payload = bridge::to_sampler_payload(promoted, &exact);
    CHECK(exact);
    CHECK(payload.compare == static_cast<uint8_t>(pso::WgpuCompareFunction::Never));

    // Promotion preserves non-zero comparison_func if already present.
    d3d::SamplerDesc plain_with_func = plain;
    plain_with_func.comparison_func = 4u;  // LESS_EQUAL
    const d3d::SamplerDesc promoted_le =
        bridge::sampler_for_binding(plain_with_func, static_cast<uint8_t>(GpuSamplerBindingType::Comparison), &changed);
    CHECK(changed);
    CHECK(((promoted_le.filter >> 7) & 0x3u) == 1u && promoted_le.comparison_func == 4u);

    // Already-comparison sampler stays unchanged for Comparison, stripped for Filtering.
    const d3d::SamplerDesc unchanged =
        bridge::sampler_for_binding(promoted, static_cast<uint8_t>(GpuSamplerBindingType::Comparison), &changed);
    CHECK(!changed && unchanged.filter == promoted.filter && unchanged.comparison_func == 1u);
    const d3d::SamplerDesc stripped =
        bridge::sampler_for_binding(promoted, static_cast<uint8_t>(GpuSamplerBindingType::Filtering), &changed);
    CHECK(changed && ((stripped.filter >> 7) & 0x3u) == 0u);

    // 3B: InlineSampler with GFX10 depth_compare_func == 0 decoded using comparison hint.
    hw::SamplerState s_zero{};
    s_zero.clamp_x = 0;
    s_zero.clamp_y = 0;
    s_zero.clamp_z = 0;
    s_zero.xy_mag_filter = 1;  // linear
    s_zero.xy_min_filter = 1;  // linear
    s_zero.mip_filter = 2;     // linear
    s_zero.depth_compare_func = 0;  // NEVER
    s_zero.filter_mode = 0;
    uint32_t sw[4] = {};
    hw::encode(s_zero, sw);

    d3d::RootSignatureDesc empty_rs{};
    StageReflection ps_inline{};
    ps_inline.stage = ReflectedStage::Fragment;
    ReflectedBinding b_cmp{};
    b_cmp.group = 0;
    b_cmp.binding = 0;
    b_cmp.kind = ReflectedBindingKind::ComparisonSampler;
    b_cmp.source = ReflectedSource::InlineSampler;
    b_cmp.set_sampler_words(sw);
    ReflectedBinding b_plain{};
    b_plain.group = 0;
    b_plain.binding = 1;
    b_plain.kind = ReflectedBindingKind::Sampler;
    b_plain.source = ReflectedSource::InlineSampler;
    b_plain.set_sampler_words(sw);
    ps_inline.bindings = {b_cmp, b_plain};

    bridge::PipelineLayoutDesc inline_pl{};
    std::string report;
    CHECK(join_pipeline_layout(empty_rs, /*compute=*/false, {{GpuShaderStageBits::Fragment, &ps_inline}}, &inline_pl,
                               &report));
    CHECK(report.empty());
    CHECK(inline_pl.groups.size() == 1 && inline_pl.groups[0].bindings.size() == 2);
    const d3d::SamplerDesc& cmp_inline_desc = inline_pl.groups[0].bindings[0].join.sampler;
    const d3d::SamplerDesc& plain_inline_desc = inline_pl.groups[0].bindings[1].join.sampler;
    CHECK(((cmp_inline_desc.filter >> 7) & 0x3u) == 1u && cmp_inline_desc.comparison_func == 1u);
    CHECK(((plain_inline_desc.filter >> 7) & 0x3u) == 0u && plain_inline_desc.comparison_func == 0u);

    // 3C: StaticSampler visibility filtering + comparison filter class tie-breaking.
    d3d::RootSignatureDesc rs_ss{};
    d3d::StaticSamplerDesc ss_vs{};
    ss_vs.shader_visibility = d3d::ShaderVisibility::Vertex;
    ss_vs.shader_register = 10;
    ss_vs.register_space = 0;
    ss_vs.filter = 0x15;  // plain
    d3d::StaticSamplerDesc ss_ps_plain{};
    ss_ps_plain.shader_visibility = d3d::ShaderVisibility::Pixel;
    ss_ps_plain.shader_register = 11;
    ss_ps_plain.register_space = 0;
    ss_ps_plain.filter = 0x15;  // plain
    d3d::StaticSamplerDesc ss_ps_cmp{};
    ss_ps_cmp.shader_visibility = d3d::ShaderVisibility::Pixel;
    ss_ps_cmp.shader_register = 12;
    ss_ps_cmp.register_space = 1;
    ss_ps_cmp.filter = 0x94;  // comparison
    ss_ps_cmp.comparison_func = 4;
    rs_ss.static_samplers = {ss_vs, ss_ps_plain, ss_ps_cmp};

    StageReflection vs_ss{};
    vs_ss.stage = ReflectedStage::Vertex;
    ReflectedBinding vs_s0{};
    vs_s0.group = 0;
    vs_s0.binding = 0;
    vs_s0.kind = ReflectedBindingKind::Sampler;
    vs_s0.source = ReflectedSource::StaticSampler;
    vs_s0.set_static_sampler(0);
    vs_ss.bindings = {vs_s0};

    StageReflection ps_ss{};
    ps_ss.stage = ReflectedStage::Fragment;
    ReflectedBinding ps_plain0{};
    ps_plain0.group = 0;
    ps_plain0.binding = 1;
    ps_plain0.kind = ReflectedBindingKind::Sampler;
    ps_plain0.source = ReflectedSource::StaticSampler;
    ps_plain0.set_static_sampler(0);  // 0th Pixel plain sampler -> s11 (skips Vertex s10)
    ReflectedBinding ps_cmp0{};
    ps_cmp0.group = 0;
    ps_cmp0.binding = 2;
    ps_cmp0.kind = ReflectedBindingKind::ComparisonSampler;
    ps_cmp0.source = ReflectedSource::StaticSampler;
    ps_cmp0.set_static_sampler(0);  // 0th Pixel comparison sampler -> s12 space1
    ReflectedBinding ps_cmp_raw{};
    ps_cmp_raw.group = 0;
    ps_cmp_raw.binding = 3;
    ps_cmp_raw.kind = ReflectedBindingKind::ComparisonSampler;
    ps_cmp_raw.source = ReflectedSource::StaticSampler;
    ps_cmp_raw.set_static_sampler(2);  // raw index 2 -> s12 space1
    ReflectedBinding ps_oob{};
    ps_oob.group = 0;
    ps_oob.binding = 4;
    ps_oob.kind = ReflectedBindingKind::Sampler;
    ps_oob.source = ReflectedSource::StaticSampler;
    ps_oob.set_static_sampler(9);  // out of range -> kNoIndex (default sampler)
    ps_ss.bindings = {ps_plain0, ps_cmp0, ps_cmp_raw, ps_oob};

    bridge::PipelineLayoutDesc ss_pl{};
    report.clear();
    CHECK(join_pipeline_layout(rs_ss, /*compute=*/false,
                               {{GpuShaderStageBits::Vertex, &vs_ss}, {GpuShaderStageBits::Fragment, &ps_ss}}, &ss_pl,
                               &report));
    CHECK(report.empty());
    CHECK(ss_pl.groups.size() == 1 && ss_pl.groups[0].bindings.size() == 5);
    CHECK(ss_pl.groups[0].bindings[0].join.shader_register == 10 &&
          ss_pl.groups[0].bindings[0].join.register_space == 0);
    CHECK(ss_pl.groups[0].bindings[1].join.shader_register == 11 &&
          ss_pl.groups[0].bindings[1].join.register_space == 0);
    CHECK(ss_pl.groups[0].bindings[2].join.shader_register == 12 &&
          ss_pl.groups[0].bindings[2].join.register_space == 1);
    CHECK(ss_pl.groups[0].bindings[3].join.shader_register == 12 &&
          ss_pl.groups[0].bindings[3].join.register_space == 1);
    CHECK(ss_pl.groups[0].bindings[4].join.shader_register == d3d::kNoIndex &&
          ss_pl.groups[0].bindings[4].join.register_space == d3d::kNoIndex);

    // End-to-end BindGroupPlan + BindGroupCache compiles each static sampler to its exact descriptor.
    d3d::RootSignature rs_built{};
    CHECK(d3d::RootSignature::build(rs_ss, &rs_built).ok());
    const d3d::ShaderBinding ps_joins[] = {
        ss_pl.groups[0].bindings[1].join,
        ss_pl.groups[0].bindings[2].join,
    };
    const d3d::BindGroupPlan ps_plan = d3d::BindGroupPlan::build(rs_built, ps_joins, d3d::WebGpuStage::Fragment);
    CHECK(ps_plan.unresolved_count() == 0);
    d3d::RootArgumentState rs_state;
    CHECK(rs_state.set_root_signature(d3d::BindPoint::Graphics, &rs_built) == d3d::Status::Ok);
    d3d::BindGroupCache cache;
    const d3d::BindGroupLookup bg =
        cache.get_or_build(rs_state, d3d::BindPoint::Graphics, ps_plan, 7, nullptr, nullptr);
    CHECK(bg.status == d3d::Status::Ok && bg.bind_group != nullptr);
    CHECK(bg.bind_group->entries[0].kind == d3d::BindResourceKind::Sampler &&
          bg.bind_group->entries[0].sampler.filter == 0x15u);
    CHECK(bg.bind_group->entries[1].kind == d3d::BindResourceKind::Sampler &&
          bg.bind_group->entries[1].sampler.filter == 0x94u &&
          bg.bind_group->entries[1].sampler.comparison_func == 4u);
}

}  // namespace

int main() {
    test_multi_root_constants_and_dword_offset();
    test_typed_buffer_element_size_and_outside_rs_ro_storage();
    test_comparison_sampler_promotion_and_static_sampler_visibility();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_binding_join_rc_typed_samplers\n");
    return 0;
}

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/browser_diag_json.h"
#include "gpu/cmd_encoder.h"
#include "gpu/depth_twin_helpers.h"
#include "gpu/descriptor_heap.h"
#include "gpu/native_exec/blob_cache.h"
#include "gpu/pso_cache.h"
#include "gpu/st_spill_bridge.h"
#include "gpu/state_bridge.h"
#include "gpu/storage_texture_census.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_d16s8_depth_twin_and_st_spill.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;
namespace sp = playgta6::gpu::st_spill;

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode_packets(const gpu::CommandEncoder& enc) {
    std::vector<Packet> out;
    const uint8_t* p = enc.data();
    size_t off = 0;
    const size_t n = enc.size();
    while (off + sizeof(GpuPacketHeader) <= n) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, p + off, sizeof(hdr));
        off += sizeof(hdr);
        if (off + hdr.payload_bytes > n) {
            break;
        }
        Packet pk;
        pk.opcode = static_cast<GpuOpcode>(hdr.opcode);
        pk.payload.assign(p + off, p + off + hdr.payload_bytes);
        out.push_back(std::move(pk));
        off += hdr.payload_bytes;
    }
    return out;
}

template <typename T>
T pod(const Packet& pk) {
    T v{};
    if (pk.payload.size() >= sizeof(T)) {
        std::memcpy(&v, pk.payload.data(), sizeof(T));
    }
    return v;
}

std::string shader_module_wgsl(const Packet& pk) {
    if (pk.opcode != GpuOpcode::CreateShaderModule || pk.payload.size() < sizeof(GpuCreateShaderModulePayload)) {
        return {};
    }
    const auto hdr = pod<GpuCreateShaderModulePayload>(pk);
    if (sizeof(GpuCreateShaderModulePayload) + hdr.code_len > pk.payload.size()) {
        return {};
    }
    return std::string(reinterpret_cast<const char*>(pk.payload.data() + sizeof(GpuCreateShaderModulePayload)),
                       hdr.code_len);
}

bridge::BridgeOptions make_options(uint32_t start_id = 1000, uint32_t features = 0) {
    bridge::BridgeOptions opts;
    auto next = std::make_shared<std::atomic<uint32_t>>(start_id);
    opts.id_allocator = [next]() { return next->fetch_add(1u); };
    opts.features = features;
    return opts;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& heaps, d3d::DescriptorHeapType type, uint32_t cap,
                               bool shader_visible) {
    d3d::DescriptorHeapDesc desc{};
    desc.type = type;
    desc.num_descriptors = cap;
    desc.flags = shader_visible ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None;
    d3d::DescriptorHeap* h = nullptr;
    CHECK(heaps.create_heap(desc, &h) == d3d::Status::Ok && h != nullptr);
    return h;
}

GpuBindGroupLayoutEntry make_storage_entry(uint32_t binding, uint8_t storage_format,
                                           GpuStorageTextureAccess access = GpuStorageTextureAccess::WriteOnly) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = GpuShaderStageBits::Compute;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    e.binding_type = static_cast<uint8_t>(access);
    e.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    e.storage_format = storage_format;
    return e;
}

d3d::ShaderBinding make_join(uint32_t binding, d3d::DescriptorRangeType cls, uint32_t reg) {
    d3d::ShaderBinding s{};
    s.binding = binding;
    s.register_class = cls;
    s.shader_register = reg;
    s.register_space = 0;
    return s;
}

d3d::RootSignature make_single_uav_table_rs() {
    d3d::RootSignatureDesc rs{};
    d3d::RootParameterDesc table{};
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());
    return root;
}

// 1. Direct unit tests of depth_twin_in_wgsl / depth_twin_out_wgsl / twin_storage_format_ok for
//    D16_UNORM_S8_UINT (118) promoted to Depth24PlusStencil8 vs D32_FLOAT vs R32Float twins.
void test_d16s8_wgsl_encode_decode() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    const uint8_t d24s8 = static_cast<uint8_t>(F::Depth24PlusStencil8);
    const uint8_t d16 = static_cast<uint8_t>(F::Depth16Unorm);
    const uint8_t d32f = static_cast<uint8_t>(F::Depth32Float);
    const uint8_t d32fs8 = static_cast<uint8_t>(F::Depth32FloatStencil8);
    const uint8_t r32u = static_cast<uint8_t>(F::R32Uint);
    const uint8_t r32f = static_cast<uint8_t>(F::R32Float);
    const uint8_t r16u = static_cast<uint8_t>(F::R16Uint);

    // D16_UNORM_S8_UINT (118) promoted to Depth24PlusStencil8 with r32uint twin -> 16-bit unorm!
    CHECK(bridge::is_unorm16_depth_format(D::D16_UNORM_S8_UINT, d24s8));
    CHECK(bridge::is_unorm16_depth_format(D::R16_UNORM_X8_TYPELESS, d24s8));
    CHECK(bridge::is_unorm16_depth_format(D::D16_UNORM, d16));
    CHECK(bridge::is_unorm16_depth_format(D::R16_TYPELESS, d16));
    CHECK(bridge::is_unorm16_depth_format(D::R16_UNORM, d24s8));
    CHECK(!bridge::is_unorm16_depth_format(D::D32_FLOAT, d32f));
    CHECK(!bridge::is_unorm16_depth_format(D::D32_FLOAT_S8X24_UINT, d32fs8));
    CHECK(!bridge::is_unorm16_depth_format(D::D24_UNORM_S8_UINT, d24s8));

    const std::string in_d16s8 = bridge::depth_twin_in_wgsl(d24s8, r32u, D::D16_UNORM_S8_UINT);
    const std::string out_d16s8 = bridge::depth_twin_out_wgsl(d24s8, r32u, D::D16_UNORM_S8_UINT);
    CHECK(in_d16s8.find("texture_storage_2d<r32uint, write>") != std::string::npos);
    CHECK(in_d16s8.find("u32(round(clamp(d, 0.0, 1.0) * 65535.0))") != std::string::npos);
    CHECK(in_d16s8.find("bitcast<u32>(d)") == std::string::npos);
    CHECK(out_d16s8.find("texture_2d<u32>") != std::string::npos);
    CHECK(out_d16s8.find("f32(v.x & 0xFFFFu) * bitcast<f32>(0x37800080u)") != std::string::npos);
    CHECK(out_d16s8.find("bitcast<f32>(v.x)") == std::string::npos);

    // D16_UNORM_S8_UINT with r32float twin -> direct lossless float copy in & out.
    const std::string in_d16s8_f32 = bridge::depth_twin_in_wgsl(d24s8, r32f, D::D16_UNORM_S8_UINT);
    const std::string out_d16s8_f32 = bridge::depth_twin_out_wgsl(d24s8, r32f, D::D16_UNORM_S8_UINT);
    CHECK(in_d16s8_f32.find("texture_storage_2d<r32float, write>") != std::string::npos);
    CHECK(in_d16s8_f32.find("vec4<f32>(d, 0, 0, 0)") != std::string::npos);
    CHECK(out_d16s8_f32.find("texture_2d<f32>") != std::string::npos);
    CHECK(out_d16s8_f32.find("clamp(v.x, 0.0, 1.0)") != std::string::npos);

    // D32_FLOAT / D32_FLOAT_S8X24_UINT with r32uint twin -> keeps bitcast<u32> / bitcast<f32>.
    const std::string in_d32f = bridge::depth_twin_in_wgsl(d32f, r32u, D::D32_FLOAT);
    const std::string out_d32f = bridge::depth_twin_out_wgsl(d32f, r32u, D::D32_FLOAT);
    CHECK(in_d32f.find("bitcast<u32>(d)") != std::string::npos);
    CHECK(out_d32f.find("bitcast<f32>(v.x)") != std::string::npos);
    const std::string out_d32fs8 = bridge::depth_twin_out_wgsl(d32fs8, r32u, D::D32_FLOAT_S8X24_UINT);
    CHECK(out_d32fs8.find("bitcast<f32>(v.x)") != std::string::npos);

    // twin_storage_format_ok checks: R32Float and R32Uint always accepted; R16Uint/R8Uint require tier1.
    CHECK(bridge::twin_storage_format_ok(r32f, 0u, false));
    CHECK(bridge::twin_storage_format_ok(r32u, 0u, false));
    CHECK(!bridge::twin_storage_format_ok(r16u, 0u, false));
    CHECK(bridge::twin_storage_format_ok(r16u, pso::WgpuFeature::TextureFormatsTier1, false));
    CHECK(!bridge::twin_storage_format_ok(static_cast<uint8_t>(F::Rgba8Unorm),
                                          pso::WgpuFeature::TextureFormatsTier1, false));
    CHECK(bridge::twin_storage_format_ok(r32u, 0u, true));
    CHECK(!bridge::twin_storage_format_ok(r32f, 0u, true));
    CHECK(!bridge::twin_storage_format_ok(static_cast<uint8_t>(F::R8Uint), 0u, true));
    CHECK(bridge::twin_storage_format_ok(static_cast<uint8_t>(F::R8Uint), pso::WgpuFeature::TextureFormatsTier1, true));
}

// 2. End-to-end depth_twin_redirect for D16_UNORM_S8_UINT (Depth24PlusStencil8) with R32Uint and
//    R32Float storage bindings, verifying copy-out runs before a render pass testing depth, AND
//    verifying D24_UNORM_S8_UINT does not collide in depth_twin_pipelines_.
void test_d16s8_depth_twin_redirect_and_render_pass() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    for (const F twin_fmt : {F::R32Uint, F::R32Float}) {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::BridgeOptions opts = make_options(2000);
        bridge::StateBridgeDevice device(heaps, opts, &states);

        constexpr uint32_t kDepthTex = 400;
        constexpr uint32_t kColorTex = 401;
        constexpr uint32_t kD24Tex = 402;
        constexpr uint64_t kCs = 0xD1658001ull;
        constexpr uint64_t kVs = 0xD1658002ull;
        constexpr uint64_t kPs = 0xD1658003ull;

        bridge::TextureInfo depth_info{D::D16_UNORM_S8_UINT, 1280, 720, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        depth_info.depth_stencil = true;
        depth_info.storage = false;
        depth_info.created_format = F::Depth24PlusStencil8;
        device.register_texture(kDepthTex, depth_info);

        bridge::TextureInfo color_info{D::R16G16B16A16_FLOAT, 1280, 720, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        color_info.render_target = true;
        color_info.created_format = F::Rgba16Float;
        device.register_texture(kColorTex, color_info);

        bridge::TextureInfo d24_info{D::D24_UNORM_S8_UINT, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        d24_info.depth_stencil = true;
        d24_info.created_format = F::Depth24PlusStencil8;
        device.register_texture(kD24Tex, d24_info);

        device.register_shader_module(kCs, 10);
        device.register_shader_module(kVs, 11);
        device.register_shader_module(kPs, 12);

        d3d::DescriptorHeap* view_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
        d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 2, false);
        d3d::DescriptorHeap* dsv_heap = make_heap(heaps, d3d::DescriptorHeapType::Dsv, 2, false);

        d3d::ViewDesc uav_d16s8{};
        uav_d16s8.format = static_cast<uint32_t>(D::R16_UNORM_X8_TYPELESS);
        uav_d16s8.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kDepthTex, 0, &uav_d16s8, view_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::ViewDesc uav_d24s8{};
        uav_d24s8.format = static_cast<uint32_t>(D::R24_UNORM_X8_TYPELESS);
        uav_d24s8.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kD24Tex, 0, &uav_d24s8, view_heap->cpu_handle(1)) == d3d::Status::Ok);

        d3d::ViewDesc rtv_desc{};
        rtv_desc.format = static_cast<uint32_t>(D::R16G16B16A16_FLOAT);
        rtv_desc.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_render_target_view(kColorTex, &rtv_desc, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::ViewDesc dsv_desc{};
        dsv_desc.format = static_cast<uint32_t>(D::D16_UNORM_S8_UINT);
        dsv_desc.dimension = d3d::DsvDimension::Texture2D;
        dsv_desc.flags = d3d::DsvFlags::ReadOnlyDepth;
        CHECK(heaps.create_depth_stencil_view(kDepthTex, &dsv_desc, dsv_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::RootSignature root = make_single_uav_table_rs();
        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc group{};
        group.content_id = 0xD1658100ull + static_cast<uint64_t>(twin_fmt);
        group.bindings.push_back(
            {make_storage_entry(0, static_cast<uint8_t>(twin_fmt)), make_join(0, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(group);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc cdesc{};
        cdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(cdesc, &root);
        CHECK(cpso != nullptr);

        // Graphics PSO testing depthCompare == Equal against the D16_UNORM_S8_UINT depth attachment.
        d3d::RootSignature empty_rs;
        CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, &empty_rs).ok());
        pso::D3D12GraphicsPsoDesc gdesc{};
        gdesc.vs = kVs;
        gdesc.ps = kPs;
        gdesc.NumRenderTargets = 1;
        gdesc.RTVFormats[0] = D::R16G16B16A16_FLOAT;
        gdesc.DSVFormat = D::D16_UNORM_S8_UINT;
        gdesc.DepthStencilState.DepthEnable = true;
        gdesc.DepthStencilState.DepthWriteMask = pso::D3D12DepthWriteMask::Zero;
        gdesc.DepthStencilState.DepthFunc = pso::D3D12ComparisonFunc::Equal;
        auto gpso = device.create_graphics_pipeline_state(gdesc, &empty_rs);
        CHECK(gpso != nullptr);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {view_heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, view_heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(160, 90, 1);

        // Subsequent render pass reads the D16_UNORM_S8_UINT depth attachment with depthCompare = Equal.
        d3d::CpuDescriptorHandle rtv_h = rtv_heap->cpu_handle(0);
        d3d::CpuDescriptorHandle dsv_h = dsv_heap->cpu_handle(0);
        list.OMSetRenderTargets(1, &rtv_h, false, &dsv_h);
        list.SetGraphicsRootSignature(&empty_rs);
        list.SetPipelineState(gpso.get());
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        list.DrawInstanced(3, 1, 0, 0);

        // On the same device, dispatch on D24_UNORM_S8_UINT (also Depth24PlusStencil8) to verify
        // depth_twin_pipelines_ does NOT alias D16_UNORM_S8_UINT with D24_UNORM_S8_UINT.
        if (twin_fmt == F::R32Uint) {
            CHECK(list.SetComputeRootDescriptorTable(0, view_heap->gpu_handle(1)) == d3d::Status::Ok);
            list.Dispatch(8, 8, 1);
        }
        list.Close();

        const bridge::BridgeStats& st = list.stats();
        const uint64_t expected_twins = twin_fmt == F::R32Uint ? 2u : 1u;
        CHECK(st.storage_views_depth_untwinned == 0u);
        CHECK(st.depth_twin_bindings == expected_twins);
        CHECK(st.depth_twin_copies_in == expected_twins);
        CHECK(st.depth_twin_copies_out == expected_twins);
        CHECK(st.draws == 1u);

        bool saw_d16s8_in_wgsl = false;
        bool saw_d16s8_out_wgsl = false;
        bool saw_d24s8_out_bitcast = false;
        int copy_out_pass_idx = -1;
        int hdr_draw_pass_idx = -1;
        const auto packets = decode_packets(enc);
        for (size_t i = 0; i < packets.size(); ++i) {
            const Packet& pk = packets[i];
            if (pk.opcode == GpuOpcode::CreateShaderModule) {
                const std::string wgsl = shader_module_wgsl(pk);
                if (twin_fmt == F::R32Uint) {
                    if (wgsl.find("u32(round(clamp(d, 0.0, 1.0) * 65535.0))") != std::string::npos) {
                        saw_d16s8_in_wgsl = true;
                    }
                    if (wgsl.find("f32(v.x & 0xFFFFu) * bitcast<f32>(0x37800080u)") != std::string::npos) {
                        saw_d16s8_out_wgsl = true;
                    }
                    if (wgsl.find("f32(v.x & 0xFFFFFFu) / 16777215.0") != std::string::npos) {
                        saw_d24s8_out_bitcast = true;
                    }
                } else {
                    if (wgsl.find("texture_storage_2d<r32float, write>") != std::string::npos &&
                        wgsl.find("vec4<f32>(d, 0, 0, 0)") != std::string::npos) {
                        saw_d16s8_in_wgsl = true;
                    }
                    if (wgsl.find("texture_2d<f32>") != std::string::npos &&
                        wgsl.find("clamp(v.x, 0.0, 1.0)") != std::string::npos) {
                        saw_d16s8_out_wgsl = true;
                    }
                }
            } else if (pk.opcode == GpuOpcode::BeginRenderPass) {
                const auto rp = pod<GpuBeginRenderPassPayload>(pk);
                if (rp.color_count == 0 && rp.depth_stencil.texture_id == kDepthTex &&
                    rp.depth_stencil.stencil_read_only == 1 && copy_out_pass_idx < 0) {
                    copy_out_pass_idx = static_cast<int>(i);
                } else if (rp.color_count == 1 && rp.color[0].texture_id == kColorTex &&
                           rp.depth_stencil.texture_id == kDepthTex && hdr_draw_pass_idx < 0) {
                    hdr_draw_pass_idx = static_cast<int>(i);
                }
            }
        }
        CHECK(saw_d16s8_in_wgsl);
        CHECK(saw_d16s8_out_wgsl);
        if (twin_fmt == F::R32Uint) {
            CHECK(saw_d24s8_out_bitcast);
        }
        CHECK(copy_out_pass_idx >= 0 && hdr_draw_pass_idx > copy_out_pass_idx);
    }
}

// 3. st_spill redirects a depth-texture UAV (D16_UNORM_S8_UINT + R32Uint, and D32_FLOAT + R32Float)
//    through the depth twin and triggers copy-in -> scatter -> copy-out instead of dropping to `{}`.
void test_st_spill_depth_twin_redirect() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    for (const bool d16s8_case : {true, false}) {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::BridgeOptions opts = make_options(3000);
        bridge::StateBridgeDevice device(heaps, opts, &states);

        constexpr uint32_t kDepthTex = 500;
        constexpr uint64_t kCs = 0x575B1101ull;
        const D guest_fmt = d16s8_case ? D::D16_UNORM_S8_UINT : D::D32_FLOAT;
        const F created_fmt = d16s8_case ? F::Depth24PlusStencil8 : F::Depth32Float;
        const F twin_fmt = d16s8_case ? F::R32Uint : F::R32Float;

        bridge::TextureInfo tex{guest_fmt, 64, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        tex.depth_stencil = true;
        tex.storage = false;
        tex.created_format = created_fmt;
        device.register_texture(kDepthTex, tex);
        device.register_shader_module(kCs, 20);

        d3d::DescriptorHeap* view_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(d16s8_case ? D::R16_UNORM_X8_TYPELESS : D::R32_FLOAT);
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kDepthTex, 0, &vd, view_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::RootSignature root = make_single_uav_table_rs();
        bridge::PipelineLayoutDesc layout{};
        layout.st_spill = true;
        layout.st_spill_visibility = GpuShaderStageBits::Compute;
        bridge::LayoutBinding spilled{};
        spilled.entry = make_storage_entry(0, static_cast<uint8_t>(twin_fmt));
        spilled.join = make_join(0, d3d::DescriptorRangeType::Uav, 0);
        layout.st_spill_entries.push_back(spilled);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc cdesc{};
        cdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(cdesc, &root);
        CHECK(cpso != nullptr);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {view_heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, view_heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(8, 4, 1);
        list.Close();

        const bridge::BridgeStats& st = list.stats();
        CHECK(st.st_spill_dispatches == 1u);
        CHECK(st.st_spill_zero_entries == 0u);  // did NOT drop to `{}`!
        CHECK(st.st_spill_scatters == 1u);
        CHECK(st.st_spill_render_outs == 1u);
        CHECK(st.depth_twin_bindings == 1u);
        CHECK(st.depth_twin_copies_in == 1u);
        CHECK(st.depth_twin_copies_out == 1u);
        CHECK(st.storage_views_depth_untwinned == 0u);
        CHECK(st.storage_views_without_usage == 0u);

        bool saw_out_wgsl = false;
        bool saw_copy_out_rp = false;
        for (const Packet& pk : decode_packets(enc)) {
            if (pk.opcode == GpuOpcode::CreateShaderModule) {
                const std::string wgsl = shader_module_wgsl(pk);
                if (d16s8_case && wgsl.find("f32(v.x & 0xFFFFu) * bitcast<f32>(0x37800080u)") != std::string::npos) {
                    saw_out_wgsl = true;
                } else if (!d16s8_case && wgsl.find("clamp(v.x, 0.0, 1.0)") != std::string::npos &&
                           wgsl.find("frag_depth") != std::string::npos) {
                    saw_out_wgsl = true;
                }
            } else if (pk.opcode == GpuOpcode::BeginRenderPass) {
                const auto rp = pod<GpuBeginRenderPassPayload>(pk);
                if (rp.color_count == 0 && rp.depth_stencil.texture_id == kDepthTex) {
                    saw_copy_out_rp = true;
                }
            }
        }
        CHECK(saw_out_wgsl);
        CHECK(saw_copy_out_rp);
    }
}

// 4. Storage-format mismatch and untwinned-depth census captures exact
//    (shader_hash, stage, group, binding, guest_dxgi, wgpu_format, declared_storage_format) hints
//    and exports them in storage_format_hints_json(), storage_census_peak_json(), and
//    browser_gpu_diagnostics_json().
void test_storage_format_hints_census() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    gpu::reset_storage_format_hints();
    CHECK(gpu::storage_format_hints_json().empty());

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts = make_options(4000);
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kDepthTex = 600;
    constexpr uint32_t kUintTex = 601;
    constexpr uint64_t kCsDepth = 0xABCD1234ull;
    constexpr uint64_t kCsMismatch = 0xCAFE5678ull;

    bridge::TextureInfo dtex{D::D16_UNORM_S8_UINT, 1280, 720, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    dtex.depth_stencil = true;
    dtex.created_format = F::Depth24PlusStencil8;
    device.register_texture(kDepthTex, dtex);

    // Integer storage texture (R32_UINT) bound to a shader declaring Rgba8Uint (non-convertible
    // integer mismatch -> triggers storage_views_format_mismatch).
    bridge::TextureInfo utex{D::R32_UINT, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    utex.storage = true;
    utex.created_format = F::R32Uint;
    device.register_texture(kUintTex, utex);

    device.register_shader_module(kCsDepth, 30);
    device.register_shader_module(kCsMismatch, 31);

    d3d::DescriptorHeap* view_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    d3d::ViewDesc vd0{};
    vd0.format = static_cast<uint32_t>(D::R16_UNORM_X8_TYPELESS);
    vd0.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kDepthTex, 0, &vd0, view_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::ViewDesc vd1{};
    vd1.format = static_cast<uint32_t>(D::R32_UINT);
    vd1.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kUintTex, 0, &vd1, view_heap->cpu_handle(1)) == d3d::Status::Ok);

    d3d::RootSignature root = make_single_uav_table_rs();

    // Shader 1: depth UAV declared as Rgba8Unorm at group 1, binding 2 -> depth_untwinned.
    {
        bridge::PipelineLayoutDesc layout{};
        layout.groups.push_back(bridge::GroupLayoutDesc{});  // group 0 empty
        bridge::GroupLayoutDesc g1{};
        g1.content_id = 0x7001;
        g1.bindings.push_back({make_storage_entry(2, static_cast<uint8_t>(F::Rgba8Unorm)),
                               make_join(2, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(g1);
        device.register_pipeline_layout(kCsDepth, 0, layout);
    }

    // Shader 2: R32Uint texture declared as Rgba8Uint at group 0, binding 5 -> format_mismatch.
    {
        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc g0{};
        g0.content_id = 0x7002;
        g0.bindings.push_back({make_storage_entry(5, static_cast<uint8_t>(F::Rgba8Uint)),
                               make_join(5, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(g0);
        device.register_pipeline_layout(kCsMismatch, 0, layout);
    }

    pso::D3D12ComputePsoDesc cd1{};
    cd1.cs = kCsDepth;
    auto cpso1 = device.create_compute_pipeline_state(cd1, &root);
    pso::D3D12ComputePsoDesc cd2{};
    cd2.cs = kCsMismatch;
    auto cpso2 = device.create_compute_pipeline_state(cd2, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {view_heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);

    list.SetComputePipelineState(cpso1.get());
    CHECK(list.SetComputeRootDescriptorTable(0, view_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);

    list.SetComputePipelineState(cpso2.get());
    CHECK(list.SetComputeRootDescriptorTable(0, view_heap->gpu_handle(1)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    CHECK(list.stats().storage_views_depth_untwinned == 1u);
    CHECK(list.stats().storage_views_format_mismatch == 1u);

    const auto hints = gpu::snapshot_storage_format_hints();
    CHECK(hints.size() == 2u);
    bool found_depth = false;
    bool found_mismatch = false;
    for (const gpu::StorageFormatHint& h : hints) {
        if (h.shader_hash == kCsDepth) {
            found_depth = true;
            CHECK(h.kind == gpu::StorageFormatHintKind::DepthUntwinned);
            CHECK(h.stage == GpuShaderStageBits::Compute);
            CHECK(h.group == 1u);
            CHECK(h.binding == 2u);
            CHECK(h.guest_dxgi == static_cast<uint32_t>(D::D16_UNORM_S8_UINT));
            CHECK(h.wgpu_format == static_cast<uint8_t>(F::Depth24PlusStencil8));
            CHECK(h.declared_storage_format == static_cast<uint8_t>(F::Rgba8Unorm));
            CHECK(h.recommended_storage_format == static_cast<uint8_t>(F::R32Float));
            CHECK(h.hits == 1u);
        } else if (h.shader_hash == kCsMismatch) {
            found_mismatch = true;
            CHECK(h.kind == gpu::StorageFormatHintKind::FormatMismatch);
            CHECK(h.stage == GpuShaderStageBits::Compute);
            CHECK(h.group == 0u);
            CHECK(h.binding == 5u);
            CHECK(h.guest_dxgi == static_cast<uint32_t>(D::R32_UINT));
            CHECK(h.wgpu_format == static_cast<uint8_t>(F::R32Uint));
            CHECK(h.declared_storage_format == static_cast<uint8_t>(F::Rgba8Uint));
            CHECK(h.recommended_storage_format == static_cast<uint8_t>(F::R32Uint));
            CHECK(h.hits == 1u);
        }
    }
    CHECK(found_depth && found_mismatch);

    const std::string hj = gpu::storage_format_hints_json();
    CHECK(hj.find("\"shader_hash\": \"0xabcd1234\"") != std::string::npos);
    CHECK(hj.find("\"guest_dxgi\": 118") != std::string::npos);
    CHECK(hj.find("\"wgpu_format\": \"depth24plus-stencil8\"") != std::string::npos);
    CHECK(hj.find("\"declared_storage_format\": \"rgba8unorm\"") != std::string::npos);
    CHECK(hj.find("\"recommended_storage_format\": \"r32float\"") != std::string::npos);
    CHECK(hj.find("\"recommended_storage_format\": \"r32uint\"") != std::string::npos);
    CHECK(hj.find("\"shader_hash\": \"0xcafe5678\"") != std::string::npos);
    CHECK(hj.find("\"wgpu_format\": \"r32uint\"") != std::string::npos);
    CHECK(hj.find("\"declared_storage_format\": \"rgba8uint\"") != std::string::npos);

    const std::string peak_j = gpu::storage_census_peak_json();
    CHECK(peak_j.find("\"storage_format_hints\"") != std::string::npos);
    const std::string browser_j = gpu::browser_gpu_diagnostics_json();
    CHECK(browser_j.find("\"storage_format_hints\":") != std::string::npos);

    gpu::reset_storage_format_hints();
}

// 5. DXGI_FORMAT_R16_TYPELESS (53, Depth16Unorm) 3-layer array bound to a Dim2DArray r32float UAV
// with an over-declared array_size (6 > 3) must clamp layer_count to 3 and use the depth twin
// instead of falling through to depth_untwinned; base_layer >= layers must still be rejected.
void test_d16_r16_typeless_overdeclared_array_layers_depth_twin() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    gpu::reset_storage_format_hints();

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, make_options(5000), &states);

    constexpr uint32_t kD16ArrayTex = 701;
    constexpr uint64_t kCs = 0x51657afabc91a55full;
    constexpr uint32_t kCsMod = 88;

    bridge::TextureInfo d16{};
    d16.format = D::R16_TYPELESS;
    d16.width = 768;
    d16.height = 768;
    d16.depth_or_array_size = 3;
    d16.mip_levels = 1;
    d16.sample_count = 1;
    d16.dimension = GpuTextureDimension::Dim2D;
    d16.depth_stencil = true;
    d16.created_format = F::Depth16Unorm;
    device.register_texture(kD16ArrayTex, d16);
    device.register_shader_module(kCs, kCsMod);

    d3d::DescriptorHeap* view_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);

    // Slot 0: base_array_layer=0, array_size=6 on a 3-layer Depth16Unorm texture -> clamps to 3.
    d3d::ViewDesc vd_over{};
    vd_over.format = static_cast<uint32_t>(D::R16_UNORM);
    vd_over.dimension = d3d::ViewDimension::Texture2DArray;
    vd_over.first_array_slice = 0;
    vd_over.array_size = 6;
    CHECK(heaps.create_unordered_access_view(kD16ArrayTex, 0, &vd_over, view_heap->cpu_handle(0)) == d3d::Status::Ok);

    // Slot 1: base_array_layer=3 (>= 3 layers) -> genuinely out of range, stays untwinned.
    d3d::ViewDesc vd_oob{};
    vd_oob.format = static_cast<uint32_t>(D::R16_UNORM);
    vd_oob.dimension = d3d::ViewDimension::Texture2DArray;
    vd_oob.first_array_slice = 3;
    vd_oob.array_size = 1;
    CHECK(heaps.create_unordered_access_view(kD16ArrayTex, 0, &vd_oob, view_heap->cpu_handle(1)) == d3d::Status::Ok);

    d3d::RootSignature root = make_single_uav_table_rs();
    bridge::PipelineLayoutDesc layout{};
    bridge::GroupLayoutDesc g0{};
    g0.content_id = 0x51650001;
    GpuBindGroupLayoutEntry e = make_storage_entry(3, static_cast<uint8_t>(F::R32Float));
    e.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray);
    g0.bindings.push_back({e, make_join(3, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(g0);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &root);
    CHECK(cpso != nullptr);

    // Dispatch 1: over-declared 6-slice view on 3-layer Depth16Unorm -> clamped to 3 slices, twinned.
    {
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {view_heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, view_heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Close();

        CHECK(list.stats().storage_views_depth_untwinned == 0u);
        CHECK(list.stats().depth_twin_bindings == 1u);
        CHECK(list.stats().depth_twin_copies_in == 3u);
        CHECK(list.stats().depth_twin_copies_out == 3u);
        CHECK(gpu::snapshot_storage_format_hints().empty());

        bool found_bg_entry = false;
        for (const Packet& pk : decode_packets(enc)) {
            if (pk.opcode != GpuOpcode::CreateBindGroup2 || pk.payload.size() < sizeof(GpuCreateBindGroup2Payload)) {
                continue;
            }
            const auto hdr = pod<GpuCreateBindGroup2Payload>(pk);
            const size_t need = sizeof(GpuCreateBindGroup2Payload) + hdr.entry_count * sizeof(GpuBindGroupEntry2);
            if (pk.payload.size() < need) {
                continue;
            }
            for (uint32_t i = 0; i < hdr.entry_count; ++i) {
                GpuBindGroupEntry2 be{};
                std::memcpy(&be, pk.payload.data() + sizeof(GpuCreateBindGroup2Payload) + i * sizeof(GpuBindGroupEntry2),
                            sizeof(be));
                if (be.binding == 3u) {
                    found_bg_entry = true;
                    CHECK(be.resource_id != 0u);
                    CHECK(be.resource_id != kD16ArrayTex);
                    CHECK(be.view.format == static_cast<uint8_t>(F::R32Float));
                    CHECK(be.view.dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray));
                    CHECK(be.view.base_array_layer == 0u);
                    CHECK(be.view.array_layer_count == 3u);
                }
            }
        }
        CHECK(found_bg_entry);
    }

    // Dispatch 2: base_array_layer >= layers -> still untwinned and recorded as DepthUntwinned.
    {
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {view_heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, view_heap->gpu_handle(1)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Close();

        CHECK(list.stats().storage_views_depth_untwinned == 1u);
        CHECK(list.stats().depth_twin_bindings == 0u);
        const auto hints = gpu::snapshot_storage_format_hints();
        CHECK(hints.size() == 1u);
        if (!hints.empty()) {
            CHECK(hints[0].kind == gpu::StorageFormatHintKind::DepthUntwinned);
            CHECK(hints[0].shader_hash == kCs);
            CHECK(hints[0].guest_dxgi == static_cast<uint32_t>(D::R16_TYPELESS));
        }
    }

    gpu::reset_storage_format_hints();
}

// 6. pg6_native_exec Dawn blob cache root resolution across --trace / --prewarm-only / --adapter warp|gpu.
void test_native_exec_blob_cache_cli_resolution() {
    using playgta6::gpu::native_exec::resolve_native_exec_blob_cache_root;
    const std::string def = "/default/dawn-cache";

    // --trace on GPU defaults to BlobCache::default_root().
    CHECK(resolve_native_exec_blob_cache_root("", false, false, false, def) == def);
    // --trace on GPU honors explicit --dawn-cache <dir>.
    CHECK(resolve_native_exec_blob_cache_root("/custom/cache", false, false, false, def) == "/custom/cache");
    // --trace on GPU honors --no-dawn-cache and --dawn-cache off.
    CHECK(resolve_native_exec_blob_cache_root("", true, false, false, def).empty());
    CHECK(resolve_native_exec_blob_cache_root("off", false, false, false, def).empty());
    CHECK(resolve_native_exec_blob_cache_root("/custom/cache", true, false, false, def).empty());

    // --trace on WARP keeps cache disabled by default (CI smoke tests never touch %LOCALAPPDATA%).
    CHECK(resolve_native_exec_blob_cache_root("", false, false, true, def).empty());
    // --trace on WARP honors explicit --dawn-cache <dir>.
    CHECK(resolve_native_exec_blob_cache_root("/warp/cache", false, false, true, def) == "/warp/cache");

    // --prewarm-only defaults to default_root on both GPU and WARP, and honors explicit overrides.
    CHECK(resolve_native_exec_blob_cache_root("", false, true, false, def) == def);
    CHECK(resolve_native_exec_blob_cache_root("", false, true, true, def) == def);
    CHECK(resolve_native_exec_blob_cache_root("/prewarm/cache", false, true, false, def) == "/prewarm/cache");
    CHECK(resolve_native_exec_blob_cache_root("", true, true, false, def).empty());
    CHECK(resolve_native_exec_blob_cache_root("off", false, true, false, def).empty());
}

// 7. Switching to a different depth twin intermediate ID forces a copy-in, and stencil hints stay R32Uint.
void test_depth_twin_format_switch_and_stencil_hint() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    // Depth plane recommends R32Float for D16_UNORM_S8_UINT / R16_UNORM_X8_TYPELESS; stencil stays R32Uint.
    CHECK(bridge::recommended_storage_hint_format(D::D16_UNORM_S8_UINT,
                                                  static_cast<uint8_t>(F::Depth24PlusStencil8), true, false) ==
          static_cast<uint8_t>(F::R32Float));
    CHECK(bridge::recommended_storage_hint_format(D::D16_UNORM_S8_UINT,
                                                  static_cast<uint8_t>(F::Depth24PlusStencil8), true, true) ==
          static_cast<uint8_t>(F::R32Uint));
    CHECK(bridge::resolve_depth_twin_storage_format(0u, false, true) == static_cast<uint8_t>(F::R32Float));
    CHECK(bridge::resolve_depth_twin_storage_format(0u, true, true) == static_cast<uint8_t>(F::R32Uint));

    // DepthTwinTracker must trigger copy-in when a subsequent dispatch switches to a different twin ID.
    bridge::DepthTwinTracker tracker;
    constexpr uint32_t kDepth = 700;
    constexpr uint32_t kTwinFloat = 701;
    constexpr uint32_t kTwinUint = 702;
    CHECK(tracker.needs_copy_in(kDepth, 0, 0, kTwinFloat));
    tracker.note_copied_in(kDepth, 0, 0, kTwinFloat);
    CHECK(!tracker.needs_copy_in(kDepth, 0, 0, kTwinFloat));
    tracker.note_twin_written(kDepth, 0, 0);
    tracker.note_copied_out(kDepth, 0, 0, kTwinFloat);
    CHECK(!tracker.needs_copy_in(kDepth, 0, 0, kTwinFloat));
    // A second dispatch targeting a different twin format/texture must copy-in from depth first.
    CHECK(tracker.needs_copy_in(kDepth, 0, 0, kTwinUint));
    tracker.note_copied_in(kDepth, 0, 0, kTwinUint);
    CHECK(!tracker.needs_copy_in(kDepth, 0, 0, kTwinUint));
    CHECK(tracker.needs_copy_in(kDepth, 0, 0, kTwinFloat));
}

}  // namespace

int main() {
    test_d16s8_wgsl_encode_decode();
    test_d16s8_depth_twin_redirect_and_render_pass();
    test_st_spill_depth_twin_redirect();
    test_storage_format_hints_census();
    test_d16_r16_typeless_overdeclared_array_layers_depth_twin();
    test_native_exec_blob_cache_cli_resolution();
    test_depth_twin_format_switch_and_stencil_hint();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_d16s8_depth_twin_and_st_spill: ok");
    return 0;
}

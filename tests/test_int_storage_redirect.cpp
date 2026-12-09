#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/depth_twin_helpers.h"
#include "gpu/descriptor_heap.h"
#include "gpu/int_storage_redirect.h"
#include "gpu/pso_cache.h"
#include "gpu/st_spill_bridge.h"
#include "gpu/state_bridge.h"
#include "gpu/storage_texture_census.h"
#include "guest/com_bridge.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_int_storage_redirect.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace guest = playgta6::gpu::d3d12_guest;
namespace pso = playgta6::gpu::pso;

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode_packets(const uint8_t* p, size_t n) {
    std::vector<Packet> out;
    size_t off = 0;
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

std::vector<Packet> decode_packets(const gpu::CommandEncoder& enc) {
    return decode_packets(enc.data(), enc.size());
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

std::vector<GpuBindGroupLayoutEntry> bgl_entries(const Packet& pk) {
    std::vector<GpuBindGroupLayoutEntry> out;
    if (pk.opcode != GpuOpcode::CreateBindGroupLayout || pk.payload.size() < sizeof(GpuCreateBindGroupLayoutPayload)) {
        return out;
    }
    const auto hdr = pod<GpuCreateBindGroupLayoutPayload>(pk);
    const size_t need = sizeof(GpuCreateBindGroupLayoutPayload) + hdr.entry_count * sizeof(GpuBindGroupLayoutEntry);
    if (pk.payload.size() < need) {
        return out;
    }
    out.resize(hdr.entry_count);
    std::memcpy(out.data(), pk.payload.data() + sizeof(GpuCreateBindGroupLayoutPayload),
                hdr.entry_count * sizeof(GpuBindGroupLayoutEntry));
    return out;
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
                                           GpuStorageTextureAccess access = GpuStorageTextureAccess::WriteOnly,
                                           GpuTextureViewDimension dim = GpuTextureViewDimension::Dim2D) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = GpuShaderStageBits::Compute;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    e.binding_type = static_cast<uint8_t>(access);
    e.view_dimension = static_cast<uint8_t>(dim);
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

d3d::RootSignature make_uav_table_rs(uint32_t num_uavs = 1) {
    d3d::RootSignatureDesc rs{};
    d3d::RootParameterDesc table{};
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = num_uavs;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());
    return root;
}

// 1. Format classification, twin target mapping, lossless compatibility, and hint recommendations.
void test_int_format_classification_and_compatibility() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    const auto u8 = [](F f) { return static_cast<uint8_t>(f); };
    constexpr uint32_t kCore = 0u;
    constexpr uint32_t kTier1 = pso::WgpuFeature::TextureFormatsTier1;

    // Preferred core twin mappings.
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::R8Uint)) == u8(F::R32Uint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::R16Uint)) == u8(F::R32Uint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::Rg8Uint)) == u8(F::Rg32Uint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::Rg16Uint)) == u8(F::Rg32Uint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::Rgb10a2Uint)) == u8(F::Rgba32Uint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::R8Sint)) == u8(F::R32Sint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::R16Sint)) == u8(F::R32Sint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::Rg8Sint)) == u8(F::Rg32Sint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::Rg16Sint)) == u8(F::Rg32Sint));
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::Rgba8Unorm)) == 0u);
    CHECK(bridge::preferred_int_storage_intermediate_format(u8(F::Depth24PlusStencil8)) == 0u);

    // Non-core vs core storage classification.
    CHECK(bridge::is_renderable_uav_int_format(F::R8Uint));
    CHECK(bridge::is_renderable_uav_int_format(F::R16Uint));
    CHECK(bridge::is_renderable_uav_int_format(F::Rg16Uint));
    CHECK(bridge::is_renderable_uav_int_format(F::R8Sint));
    CHECK(bridge::is_renderable_uav_int_format(F::R16Sint));
    CHECK(bridge::is_renderable_uav_int_format(F::Rg16Sint));
    CHECK(!bridge::is_renderable_uav_int_format(F::R32Uint));
    CHECK(!bridge::is_renderable_uav_int_format(F::Rg32Uint));
    CHECK(!bridge::is_renderable_uav_int_format(F::Rgba8Unorm));

    // Lossless core-WebGPU redirect pairs (render copy-out, NO tier1).
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R8Uint), u8(F::R32Uint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R16Uint), u8(F::R32Uint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::Rg16Uint), u8(F::Rg32Uint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R8Sint), u8(F::R32Sint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R16Sint), u8(F::R32Sint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::Rg16Sint), u8(F::Rg32Sint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R8Uint), u8(F::Rg32Uint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R16Uint), u8(F::Rgba32Uint), kCore, true));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::Rgb10a2Uint), u8(F::Rgba32Uint), kCore, true));

    // Tier1 compute-storage copy-out path.
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R8Uint), u8(F::R32Uint), kTier1, false));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::R16Uint), u8(F::R32Uint), kTier1, false));
    CHECK(bridge::storage_redirect_formats_compatible(u8(F::Rg16Uint), u8(F::Rg32Uint), kTier1, false));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::R8Uint), u8(F::R32Uint), kCore, false));

    // Negative cases: channel loss, bit truncation, sign mismatch, float/int cross-kind, non-core inter.
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::Rg16Uint), u8(F::R32Uint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::R16Uint), u8(F::Rgba8Uint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::R8Uint), u8(F::R32Sint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::R16Sint), u8(F::R32Uint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::Rg16Uint), u8(F::Rg32Sint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::R8Uint), u8(F::Rgba8Unorm), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::Rgba8Unorm), u8(F::R32Uint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::R8Uint), u8(F::R16Uint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::Depth24PlusStencil8), u8(F::R32Uint), kCore, true));
    CHECK(!bridge::storage_redirect_formats_compatible(u8(F::Bc7RgbaUnorm), u8(F::Rgba8Unorm), kCore, true));

    // Sample type classification.
    CHECK(bridge::storage_sample_type_for_format(u8(F::R32Uint)) == GpuTextureSampleType::Uint);
    CHECK(bridge::storage_sample_type_for_format(u8(F::Rg16Uint)) == GpuTextureSampleType::Uint);
    CHECK(bridge::storage_sample_type_for_format(u8(F::R32Sint)) == GpuTextureSampleType::Sint);
    CHECK(bridge::storage_sample_type_for_format(u8(F::Rg16Sint)) == GpuTextureSampleType::Sint);
    CHECK(bridge::storage_sample_type_for_format(u8(F::Rgba16Float)) == GpuTextureSampleType::UnfilterableFloat);

    // Recommended offline storage_format_hints target formats.
    CHECK(bridge::recommended_storage_hint_format(D::R8_UINT, u8(F::R8Uint), false, false) == u8(F::R32Uint));
    CHECK(bridge::recommended_storage_hint_format(D::R16_UINT, u8(F::R16Uint), false, false) == u8(F::R32Uint));
    CHECK(bridge::recommended_storage_hint_format(D::R16G16_UINT, u8(F::Rg16Uint), false, false) == u8(F::Rg32Uint));
    CHECK(bridge::recommended_storage_hint_format(D::R8_SINT, u8(F::R8Sint), false, false) == u8(F::R32Sint));
    CHECK(bridge::recommended_storage_hint_format(D::R16_SINT, u8(F::R16Sint), false, false) == u8(F::R32Sint));
    CHECK(bridge::recommended_storage_hint_format(D::R16G16_SINT, u8(F::Rg16Sint), false, false) == u8(F::Rg32Sint));

    // Lossless HDR / wide-float / signed storage-redirect classification and hint recommendations.
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::Rgba16Float), u8(F::Rgba8Unorm)));
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::Rg11b10Ufloat), u8(F::Rgba8Unorm)));
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::R16Float), u8(F::Rgba8Unorm)));
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::Rg16Float), u8(F::Rgba8Unorm)));
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::Rgb10a2Unorm), u8(F::Rgba8Unorm)));
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::R32Float), u8(F::Rgba8Unorm)));
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::Rgba32Float), u8(F::Rgba16Float)));
    CHECK(bridge::is_lossy_float_storage_redirect(u8(F::Rgba8Snorm), u8(F::Rgba8Unorm)));
    CHECK(!bridge::is_lossy_float_storage_redirect(u8(F::Rgba16Float), u8(F::Rgba16Float)));
    CHECK(!bridge::is_lossy_float_storage_redirect(u8(F::Rg11b10Ufloat), u8(F::Rgba16Float)));
    CHECK(!bridge::is_lossy_float_storage_redirect(u8(F::R32Float), u8(F::R32Float)));
    CHECK(!bridge::is_lossy_float_storage_redirect(u8(F::Rgba8Unorm), u8(F::Rgba8Unorm)));
    CHECK(bridge::preferred_storage_intermediate_format(u8(F::Rg11b10Ufloat)) == u8(F::Rgba16Float));
    CHECK(bridge::preferred_storage_intermediate_format(u8(F::R16Float)) == u8(F::Rgba16Float));
    CHECK(bridge::preferred_storage_intermediate_format(u8(F::Rgb10a2Unorm)) == u8(F::Rgba16Float));
    CHECK(bridge::preferred_storage_intermediate_format(u8(F::Rgba32Float)) == u8(F::Rgba32Float));
    CHECK(bridge::recommended_storage_hint_format(D::R11G11B10_FLOAT, u8(F::Rg11b10Ufloat), false, false) ==
          u8(F::Rgba16Float));
    CHECK(bridge::recommended_storage_hint_format(D::R16_FLOAT, u8(F::R16Float), false, false) == u8(F::Rgba16Float));
    CHECK(bridge::recommended_storage_hint_format(D::R16G16_FLOAT, u8(F::Rg16Float), false, false) ==
          u8(F::Rgba16Float));
    CHECK(bridge::recommended_storage_hint_format(D::R10G10B10A2_UNORM, u8(F::Rgb10a2Unorm), false, false) ==
          u8(F::Rgba16Float));
}

// 2. WGSL generation for 2D / 2DArray / 3D copy-in and 1ch / 2ch / 4ch uint / sint / float render-out.
void test_int_storage_wgsl_generation() {
    using F = pso::WgpuTextureFormat;
    const auto u8 = [](F f) { return static_cast<uint8_t>(f); };
    const uint8_t d2d = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    const uint8_t d2da = static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray);
    const uint8_t d3d = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);

    const std::string in_r32u_2d = bridge::storage_conversion_wgsl(u8(F::R32Uint), d2d);
    CHECK(in_r32u_2d.find("var src: texture_2d<u32>;") != std::string::npos);
    CHECK(in_r32u_2d.find("var dst: texture_storage_2d<r32uint, write>;") != std::string::npos);
    CHECK(in_r32u_2d.find("textureLoad(src, id.xy, 0)") != std::string::npos);

    const std::string in_rg32u_arr = bridge::storage_conversion_wgsl(u8(F::Rg32Uint), d2da);
    CHECK(in_rg32u_arr.find("var src: texture_2d_array<u32>;") != std::string::npos);
    CHECK(in_rg32u_arr.find("var dst: texture_storage_2d_array<rg32uint, write>;") != std::string::npos);
    CHECK(in_rg32u_arr.find("textureNumLayers(dst)") != std::string::npos);
    CHECK(in_rg32u_arr.find("textureLoad(src, id.xy, id.z, 0)") != std::string::npos);

    const std::string in_r32s_2d = bridge::storage_conversion_wgsl(u8(F::R32Sint), d2d);
    CHECK(in_r32s_2d.find("var src: texture_2d<i32>;") != std::string::npos);
    CHECK(in_r32s_2d.find("var dst: texture_storage_2d<r32sint, write>;") != std::string::npos);

    const std::string in_rg32s_arr = bridge::storage_conversion_wgsl(u8(F::Rg32Sint), d2da);
    CHECK(in_rg32s_arr.find("var src: texture_2d_array<i32>;") != std::string::npos);
    CHECK(in_rg32s_arr.find("var dst: texture_storage_2d_array<rg32sint, write>;") != std::string::npos);

    const std::string in_r32u_3d = bridge::storage_conversion_wgsl(u8(F::R32Uint), d3d);
    CHECK(in_r32u_3d.find("var src: texture_3d<u32>;") != std::string::npos);
    CHECK(in_r32u_3d.find("var dst: texture_storage_3d<r32uint, write>;") != std::string::npos);

    const std::string out_r8u = bridge::storage_render_out_wgsl(u8(F::R8Uint));
    CHECK(out_r8u.find("var src: texture_2d<u32>;") != std::string::npos);
    CHECK(out_r8u.find("-> @location(0) vec4<u32>") != std::string::npos);
    CHECK(out_r8u.find("return vec4<u32>(v.x, 0u, 0u, 0u);") != std::string::npos);

    const std::string out_r16u = bridge::storage_render_out_wgsl(u8(F::R16Uint));
    CHECK(out_r16u.find("return vec4<u32>(v.x, 0u, 0u, 0u);") != std::string::npos);

    const std::string out_rg16u = bridge::storage_render_out_wgsl(u8(F::Rg16Uint));
    CHECK(out_rg16u.find("var src: texture_2d<u32>;") != std::string::npos);
    CHECK(out_rg16u.find("return vec4<u32>(v.x, v.y, 0u, 0u);") != std::string::npos);

    const std::string out_rgb10a2u = bridge::storage_render_out_wgsl(u8(F::Rgb10a2Uint));
    CHECK(out_rgb10a2u.find("return v;") != std::string::npos);

    const std::string out_r16s = bridge::storage_render_out_wgsl(u8(F::R16Sint));
    CHECK(out_r16s.find("var src: texture_2d<i32>;") != std::string::npos);
    CHECK(out_r16s.find("-> @location(0) vec4<i32>") != std::string::npos);
    CHECK(out_r16s.find("return vec4<i32>(v.x, 0i, 0i, 0i);") != std::string::npos);

    const std::string out_rg16s = bridge::storage_render_out_wgsl(u8(F::Rg16Sint));
    CHECK(out_rg16s.find("var src: texture_2d<i32>;") != std::string::npos);
    CHECK(out_rg16s.find("return vec4<i32>(v.x, v.y, 0i, 0i);") != std::string::npos);

    const std::string out_float = bridge::storage_render_out_wgsl(u8(F::Rg11b10Ufloat));
    CHECK(out_float.find("var src: texture_2d<f32>;") != std::string::npos);
    CHECK(out_float.find("-> @location(0) vec4<f32>") != std::string::npos);
}

// 3. End-to-end StateBridge core-WebGPU redirect for R8Uint, R16Uint, Rg16Uint, R8Sint, R16Sint, Rg16Sint,
//    plus 2DArray + mip fidelity, ReadOnly no-copy-out, 3D safe rejection, tier1 compute copy-out, and teardown.
void test_state_bridge_int_uav_core_redirect() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    struct Case {
        D dxgi;
        F real_fmt;
        F twin_fmt;
        GpuTextureSampleType sample_type;
    };
    const Case cases[] = {
        {D::R8_UINT, F::R8Uint, F::R32Uint, GpuTextureSampleType::Uint},
        {D::R16_UINT, F::R16Uint, F::R32Uint, GpuTextureSampleType::Uint},
        {D::R16G16_UINT, F::Rg16Uint, F::Rg32Uint, GpuTextureSampleType::Uint},
        {D::R8_SINT, F::R8Sint, F::R32Sint, GpuTextureSampleType::Sint},
        {D::R16_SINT, F::R16Sint, F::R32Sint, GpuTextureSampleType::Sint},
        {D::R16G16_SINT, F::Rg16Sint, F::Rg32Sint, GpuTextureSampleType::Sint},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& c = cases[ci];
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::BridgeOptions opts = make_options(2000 + static_cast<uint32_t>(ci) * 200u, /*features=*/0u);
        bridge::StateBridgeDevice device(heaps, opts, &states);

        constexpr uint32_t kTex = 500;
        const uint64_t kCs = 0x1B5466F200000001ull + ci;

        bridge::TextureInfo tex{c.dxgi, 64, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        tex.storage = false;
        tex.render_target = true;
        tex.created_format = c.real_fmt;
        device.register_texture(kTex, tex);
        device.register_shader_module(kCs, 10);

        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(c.dxgi);
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::RootSignature root = make_uav_table_rs(1);
        bridge::PipelineLayoutDesc layout{};
        layout.content_id = 0x7000 + ci;
        bridge::GroupLayoutDesc grp{};
        grp.content_id = 0x8000 + ci;
        grp.bindings.push_back(
            {make_storage_entry(0, static_cast<uint8_t>(c.twin_fmt), GpuStorageTextureAccess::WriteOnly),
             make_join(0, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(grp);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc pdesc{};
        pdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(pdesc, &root);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(8, 4, 1);
        list.Close();

        CHECK(list.stats().dispatches == 1);
        CHECK(list.stats().dispatches_dropped_null_storage == 0);
        CHECK(list.stats().storage_views_without_usage == 0);
        CHECK(list.stats().storage_views_format_mismatch == 0);
        CHECK(list.stats().storage_views_converted == 1);
        CHECK(list.stats().storage_conversions == 2);  // copy-in compute + fullscreen render copy-out

        uint32_t twin_id = 0;
        int dispatch_count = 0;
        int render_out_pos = -1;
        int guest_dispatch_pos = -1;
        bool saw_typed_conv_bgl = false;
        bool saw_typed_render_bgl = false;
        bool saw_render_pipeline = false;
        const auto pkts = decode_packets(enc);
        for (size_t i = 0; i < pkts.size(); ++i) {
            const Packet& pk = pkts[i];
            if (pk.opcode == GpuOpcode::CreateTexture2) {
                const auto ct = pod<GpuCreateTexture2Payload>(pk);
                if (ct.format == static_cast<uint8_t>(c.twin_fmt)) {
                    twin_id = ct.id;
                    CHECK((ct.usage_flags & GpuTextureUsage::StorageBinding) != 0);
                    CHECK((ct.usage_flags & GpuTextureUsage::TextureBinding) != 0);
                }
            } else if (pk.opcode == GpuOpcode::CreateBindGroupLayout) {
                const auto es = bgl_entries(pk);
                if (es.size() == 2 && es[0].type == static_cast<uint8_t>(GpuBindingLayoutType::Texture) &&
                    es[1].type == static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture) &&
                    es[1].storage_format == static_cast<uint8_t>(c.twin_fmt)) {
                    CHECK(es[0].binding_type == static_cast<uint8_t>(c.sample_type));
                    saw_typed_conv_bgl = true;
                } else if (es.size() == 1 && es[0].type == static_cast<uint8_t>(GpuBindingLayoutType::Texture) &&
                           (es[0].visibility & GpuShaderStageBits::Fragment) != 0) {
                    CHECK(es[0].binding_type == static_cast<uint8_t>(c.sample_type));
                    saw_typed_render_bgl = true;
                }
            } else if (pk.opcode == GpuOpcode::CreateRenderPipeline2) {
                const auto rp = pod<GpuCreateRenderPipeline2Payload>(pk);
                if (rp.key.color_target_count == 1 &&
                    rp.key.color_targets[0].format == static_cast<uint8_t>(c.real_fmt)) {
                    CHECK(rp.key.color_targets[0].blend_enabled == 0);
                    saw_render_pipeline = true;
                }
            } else if (pk.opcode == GpuOpcode::DispatchCompute) {
                ++dispatch_count;
                if (dispatch_count == 2) {
                    guest_dispatch_pos = static_cast<int>(i);
                }
            } else if (pk.opcode == GpuOpcode::BeginRenderPass) {
                const auto rp = pod<GpuBeginRenderPassPayload>(pk);
                if (rp.color_count == 1 && rp.color[0].texture_id == kTex &&
                    rp.color[0].view.format == static_cast<uint8_t>(c.real_fmt)) {
                    render_out_pos = static_cast<int>(i);
                }
            }
        }
        CHECK(twin_id != 0);
        CHECK(saw_typed_conv_bgl);
        CHECK(saw_typed_render_bgl);
        CHECK(saw_render_pipeline);
        CHECK(dispatch_count == 2);  // copy-in + guest dispatch
        CHECK(guest_dispatch_pos >= 0 && render_out_pos > guest_dispatch_pos);

        // Teardown: destroying the real texture retires its twin and invalidates cached redirects.
        device.unregister_resource(kTex);
        gpu::CommandEncoder flush_enc;
        device.flush_deferred_destroys(flush_enc);
        bool destroyed_twin = false;
        for (const Packet& pk : decode_packets(flush_enc)) {
            if (pk.opcode == GpuOpcode::DestroyResource && pod<GpuDestroyResourcePayload>(pk).id == twin_id) {
                destroyed_twin = true;
            }
        }
        CHECK(destroyed_twin);
    }

    // 2DArray + mip level fidelity: mip=1, base_array_layer=2, array_layer_count=3 on Rg16Uint -> Rg32Uint.
    {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::StateBridgeDevice device(heaps, make_options(5000, 0u), &states);
        constexpr uint32_t kArrTex = 610;
        constexpr uint64_t kCs = 0xA99A0001ull;
        bridge::TextureInfo tex{D::R16G16_UINT, 64, 64, 6, 4, 1, GpuTextureDimension::Dim2D, false};
        tex.storage = false;
        tex.render_target = true;
        tex.created_format = F::Rg16Uint;
        device.register_texture(kArrTex, tex);
        device.register_shader_module(kCs, 20);

        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(D::R16G16_UINT);
        vd.dimension = d3d::ViewDimension::Texture2DArray;
        vd.first_mip = 1;
        vd.first_array_slice = 2;
        vd.array_size = 3;
        CHECK(heaps.create_unordered_access_view(kArrTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::RootSignature root = make_uav_table_rs(1);
        bridge::PipelineLayoutDesc layout{};
        layout.content_id = 0xA991;
        bridge::GroupLayoutDesc grp{};
        grp.content_id = 0xA992;
        grp.bindings.push_back(
            {make_storage_entry(0, static_cast<uint8_t>(F::Rg32Uint), GpuStorageTextureAccess::ReadWrite,
                                GpuTextureViewDimension::Dim2DArray),
             make_join(0, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(grp);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc pdesc{};
        pdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(pdesc, &root);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(4, 4, 3);
        list.Close();

        CHECK(list.stats().storage_views_converted == 1);
        CHECK(list.stats().storage_conversions == 4);  // 1 array copy-in + 3 per-layer render copy-outs
        std::vector<uint32_t> rendered_layers;
        bool saw_array_in_wgsl = false;
        for (const Packet& pk : decode_packets(enc)) {
            if (pk.opcode == GpuOpcode::CreateShaderModule) {
                const std::string wgsl = shader_module_wgsl(pk);
                if (wgsl.find("texture_2d_array<u32>") != std::string::npos &&
                    wgsl.find("texture_storage_2d_array<rg32uint, write>") != std::string::npos) {
                    saw_array_in_wgsl = true;
                }
            } else if (pk.opcode == GpuOpcode::BeginRenderPass) {
                const auto rp = pod<GpuBeginRenderPassPayload>(pk);
                if (rp.color_count == 1 && rp.color[0].texture_id == kArrTex) {
                    CHECK(rp.color[0].view.base_mip_level == 1);
                    CHECK(rp.color[0].view.format == static_cast<uint8_t>(F::Rg16Uint));
                    rendered_layers.push_back(rp.color[0].view.base_array_layer);
                }
            }
        }
        CHECK(saw_array_in_wgsl);
        CHECK(rendered_layers.size() == 3 && rendered_layers[0] == 2 && rendered_layers[1] == 3 &&
              rendered_layers[2] == 4);
    }

    // ReadOnly access: copy-in runs, NO render copy-out pass.
    {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::StateBridgeDevice device(heaps, make_options(6000, 0u), &states);
        constexpr uint32_t kTex = 620;
        constexpr uint64_t kCs = 0xA99A0002ull;
        bridge::TextureInfo tex{D::R16_UINT, 16, 16, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        tex.storage = false;
        tex.render_target = true;
        tex.created_format = F::R16Uint;
        device.register_texture(kTex, tex);
        device.register_shader_module(kCs, 21);
        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(D::R16_UINT);
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);
        d3d::RootSignature root = make_uav_table_rs(1);
        bridge::PipelineLayoutDesc layout{};
        layout.content_id = 0xA993;
        bridge::GroupLayoutDesc grp{};
        grp.content_id = 0xA994;
        grp.bindings.push_back(
            {make_storage_entry(0, static_cast<uint8_t>(F::R32Uint), GpuStorageTextureAccess::ReadOnly),
             make_join(0, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(grp);
        device.register_pipeline_layout(kCs, 0, layout);
        pso::D3D12ComputePsoDesc pdesc{};
        pdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(pdesc, &root);
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(2, 2, 1);
        list.Close();
        CHECK(list.stats().storage_conversions == 1);
        CHECK(list.stats().render_passes == 0);
    }

    // Tier1 GPU (`info.storage == true, info.render_target == false`): compute copy-in + compute copy-out (no render pass).
    {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::StateBridgeDevice device(heaps, make_options(7000, pso::WgpuFeature::TextureFormatsTier1), &states);
        constexpr uint32_t kTex = 630;
        constexpr uint64_t kCs = 0xA99A0003ull;
        bridge::TextureInfo tex{D::R16_UINT, 16, 16, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        tex.storage = true;
        tex.render_target = false;
        tex.created_format = F::R16Uint;
        device.register_texture(kTex, tex);
        device.register_shader_module(kCs, 22);
        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(D::R16_UINT);
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);
        d3d::RootSignature root = make_uav_table_rs(1);
        bridge::PipelineLayoutDesc layout{};
        layout.content_id = 0xA995;
        bridge::GroupLayoutDesc grp{};
        grp.content_id = 0xA996;
        grp.bindings.push_back(
            {make_storage_entry(0, static_cast<uint8_t>(F::R32Uint), GpuStorageTextureAccess::WriteOnly),
             make_join(0, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(grp);
        device.register_pipeline_layout(kCs, 0, layout);
        pso::D3D12ComputePsoDesc pdesc{};
        pdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(pdesc, &root);
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(2, 2, 1);
        list.Close();
        CHECK(list.stats().dispatches == 1);
        CHECK(list.stats().storage_views_converted == 1);
        CHECK(list.stats().storage_conversions == 2);  // compute in + compute out
        CHECK(list.stats().render_passes == 0);
        bool saw_r16u_out_wgsl = false;
        for (const Packet& pk : decode_packets(enc)) {
            if (pk.opcode == GpuOpcode::CreateShaderModule &&
                shader_module_wgsl(pk).find("texture_storage_2d<r16uint, write>") != std::string::npos) {
                saw_r16u_out_wgsl = true;
            }
        }
        CHECK(saw_r16u_out_wgsl);
    }

    // 3D R8Uint without tier1: cleanly rejected without render pass or crash.
    {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        bridge::StateBridgeDevice device(heaps, make_options(7500, 0u), &states);
        constexpr uint32_t kTex = 640;
        constexpr uint64_t kCs = 0xA99A0004ull;
        bridge::TextureInfo tex{D::R8_UINT, 8, 8, 4, 1, 1, GpuTextureDimension::Dim3D, false};
        tex.storage = false;
        tex.render_target = false;
        tex.created_format = F::R8Uint;
        device.register_texture(kTex, tex);
        device.register_shader_module(kCs, 23);
        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(D::R8_UINT);
        vd.dimension = d3d::ViewDimension::Texture3D;
        CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);
        d3d::RootSignature root = make_uav_table_rs(1);
        bridge::PipelineLayoutDesc layout{};
        layout.content_id = 0xA997;
        bridge::GroupLayoutDesc grp{};
        grp.content_id = 0xA998;
        grp.bindings.push_back(
            {make_storage_entry(0, static_cast<uint8_t>(F::R32Uint), GpuStorageTextureAccess::WriteOnly,
                                GpuTextureViewDimension::Dim3D),
             make_join(0, d3d::DescriptorRangeType::Uav, 0)});
        layout.groups.push_back(grp);
        device.register_pipeline_layout(kCs, 0, layout);
        pso::D3D12ComputePsoDesc pdesc{};
        pdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(pdesc, &root);
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Close();
        CHECK(list.stats().render_passes == 0);
        CHECK(list.stats().storage_views_without_usage == 1);
    }
}

// 4. st_spill UAV path routes R8Uint, R16Uint, and Rg16Uint through core R32Uint / Rg32Uint twins
//    with compute copy-in + scatter + fullscreen render-out (even when layout slot was unhinted rgba8unorm).
void test_st_spill_int_uav_core_redirect() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, make_options(8000, /*features=*/0u), &states);

    constexpr uint32_t kR8Tex = 701;
    constexpr uint32_t kR16Tex = 702;
    constexpr uint32_t kRg16Tex = 703;
    constexpr uint64_t kCs = 0x5750110000000001ull;

    auto reg = [&](uint32_t id, D dxgi, F fmt) {
        bridge::TextureInfo ti{dxgi, 16, 16, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        ti.storage = false;
        ti.render_target = true;
        ti.created_format = fmt;
        device.register_texture(id, ti);
    };
    reg(kR8Tex, D::R8_UINT, F::R8Uint);
    reg(kR16Tex, D::R16_UINT, F::R16Uint);
    reg(kRg16Tex, D::R16G16_UINT, F::Rg16Uint);
    device.register_shader_module(kCs, 30);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    auto make_uav = [&](uint32_t tex, D dxgi, uint32_t slot) {
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(dxgi);
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(tex, 0, &vd, heap->cpu_handle(slot)) == d3d::Status::Ok);
    };
    make_uav(kR8Tex, D::R8_UINT, 0);
    make_uav(kR16Tex, D::R16_UINT, 1);
    make_uav(kRg16Tex, D::R16G16_UINT, 2);

    d3d::RootSignature root = make_uav_table_rs(3);
    bridge::PipelineLayoutDesc layout{};
    layout.st_spill = true;
    layout.st_spill_visibility = GpuShaderStageBits::Compute;

    // Slot 0: unhinted Rgba8Unorm metadata (st_spill must promote to R32Uint for R8Uint!).
    // Slot 1: explicit R32Uint for R16Uint.
    // Slot 2: explicit Rg32Uint for Rg16Uint.
    layout.st_spill_entries.push_back(
        {make_storage_entry(0, static_cast<uint8_t>(F::Rgba8Unorm)), make_join(0, d3d::DescriptorRangeType::Uav, 0)});
    layout.st_spill_entries.push_back(
        {make_storage_entry(1, static_cast<uint8_t>(F::R32Uint)), make_join(1, d3d::DescriptorRangeType::Uav, 1)});
    layout.st_spill_entries.push_back(
        {make_storage_entry(2, static_cast<uint8_t>(F::Rg32Uint)), make_join(2, d3d::DescriptorRangeType::Uav, 2)});
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc pdesc{};
    pdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(pdesc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(2, 2, 1);
    list.Close();

    CHECK(list.stats().dispatches == 1);
    CHECK(list.stats().st_spill_dispatches == 1);
    CHECK(list.stats().st_spill_scatters == 3);
    CHECK(list.stats().st_spill_render_outs == 3);
    CHECK(list.stats().st_spill_zero_entries == 0);
    CHECK(list.stats().storage_views_without_usage == 0);

    bool saw_r8_rp = false;
    bool saw_r16_rp = false;
    bool saw_rg16_rp = false;
    bool saw_scatter_r32u = false;
    bool saw_scatter_rg32u = false;
    for (const Packet& pk : decode_packets(enc)) {
        if (pk.opcode == GpuOpcode::BeginRenderPass) {
            const auto rp = pod<GpuBeginRenderPassPayload>(pk);
            if (rp.color_count == 1) {
                if (rp.color[0].texture_id == kR8Tex && rp.color[0].view.format == static_cast<uint8_t>(F::R8Uint)) {
                    saw_r8_rp = true;
                }
                if (rp.color[0].texture_id == kR16Tex && rp.color[0].view.format == static_cast<uint8_t>(F::R16Uint)) {
                    saw_r16_rp = true;
                }
                if (rp.color[0].texture_id == kRg16Tex &&
                    rp.color[0].view.format == static_cast<uint8_t>(F::Rg16Uint)) {
                    saw_rg16_rp = true;
                }
            }
        } else if (pk.opcode == GpuOpcode::CreateShaderModule) {
            const std::string wgsl = shader_module_wgsl(pk);
            if (wgsl.find("dst_uav: texture_storage_2d<r32uint, write>") != std::string::npos) {
                saw_scatter_r32u = true;
            }
            if (wgsl.find("dst_uav: texture_storage_2d<rg32uint, write>") != std::string::npos) {
                saw_scatter_rg32u = true;
            }
        }
    }
    CHECK(saw_r8_rp && saw_r16_rp && saw_rg16_rp);
    CHECK(saw_scatter_r32u && saw_scatter_rg32u);
}

// 5. Unhinted rgba8unorm shader binding R8Uint / R16Uint / Rg16Uint on core-only GPU logs
//    storage_format_hints recommending r32uint / r32uint / rg32uint.
void test_int_uav_unhinted_logs_core_hint() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    gpu::reset_storage_format_hints();

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, make_options(9000, /*features=*/0u), &states);

    constexpr uint32_t kR8Tex = 801;
    constexpr uint32_t kR16Tex = 802;
    constexpr uint32_t kRg16Tex = 803;
    constexpr uint64_t kCs = 0x1b5466f261a70cdeull;

    auto reg = [&](uint32_t id, D dxgi, F fmt) {
        bridge::TextureInfo ti{dxgi, 16, 16, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        ti.storage = false;
        ti.render_target = true;
        ti.created_format = fmt;
        device.register_texture(id, ti);
    };
    reg(kR8Tex, D::R8_UINT, F::R8Uint);
    reg(kR16Tex, D::R16_UINT, F::R16Uint);
    reg(kRg16Tex, D::R16G16_UINT, F::Rg16Uint);
    device.register_shader_module(kCs, 40);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    auto make_uav = [&](uint32_t tex, D dxgi, uint32_t slot) {
        d3d::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(dxgi);
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(tex, 0, &vd, heap->cpu_handle(slot)) == d3d::Status::Ok);
    };
    make_uav(kR8Tex, D::R8_UINT, 0);
    make_uav(kR16Tex, D::R16_UINT, 1);
    make_uav(kRg16Tex, D::R16G16_UINT, 2);

    d3d::RootSignature root = make_uav_table_rs(3);
    bridge::PipelineLayoutDesc layout{};
    layout.content_id = 0x9101;
    bridge::GroupLayoutDesc grp{};
    grp.content_id = 0x9102;
    grp.bindings.push_back(
        {make_storage_entry(26, static_cast<uint8_t>(F::Rgba8Unorm)), make_join(26, d3d::DescriptorRangeType::Uav, 0)});
    grp.bindings.push_back(
        {make_storage_entry(27, static_cast<uint8_t>(F::Rgba8Unorm)), make_join(27, d3d::DescriptorRangeType::Uav, 1)});
    grp.bindings.push_back(
        {make_storage_entry(28, static_cast<uint8_t>(F::Rgba8Unorm)), make_join(28, d3d::DescriptorRangeType::Uav, 2)});
    layout.groups.push_back(grp);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc pdesc{};
    pdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(pdesc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    const auto hints = gpu::snapshot_storage_format_hints();
    CHECK(hints.size() == 3);
    bool saw_r8 = false;
    bool saw_r16 = false;
    bool saw_rg16 = false;
    for (const auto& h : hints) {
        if (h.shader_hash == kCs && h.binding == 26) {
            CHECK(h.wgpu_format == static_cast<uint8_t>(F::R8Uint));
            CHECK(h.recommended_storage_format == static_cast<uint8_t>(F::R32Uint));
            saw_r8 = true;
        } else if (h.shader_hash == kCs && h.binding == 27) {
            CHECK(h.wgpu_format == static_cast<uint8_t>(F::R16Uint));
            CHECK(h.recommended_storage_format == static_cast<uint8_t>(F::R32Uint));
            saw_r16 = true;
        } else if (h.shader_hash == kCs && h.binding == 28) {
            CHECK(h.wgpu_format == static_cast<uint8_t>(F::Rg16Uint));
            CHECK(h.recommended_storage_format == static_cast<uint8_t>(F::Rg32Uint));
            saw_rg16 = true;
        }
    }
    CHECK(saw_r8 && saw_r16 && saw_rg16);
    gpu::reset_storage_format_hints();
}

// 6. Guest CreateCommittedResource usage flags for non-core integer UAV textures on core WebGPU:
//    2D/2DArray get RenderAttachment | TextureBinding | CopySrc | CopyDst and NEVER StorageBinding;
//    3D gets neither StorageBinding nor RenderAttachment.
void test_guest_create_texture_int_uav_usage_flags() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    namespace com = playgta6::guest::com;

    playgta6::os::VirtualMemoryArena mem;
    com::reset_com_bridge();
    com::set_guest_memory(&mem);
    {
        std::vector<uint8_t> stream;
        guest::DeviceOptions opts{};
        opts.bridge.features = 0u;  // core WebGPU only (no texture-formats-tier1)
        opts.defer_gpu_objects = false;
        opts.sink = [&stream](const uint8_t* data, size_t size) {
            stream.insert(stream.end(), data, data + size);
        };
        auto device = com::create_object<guest::Device>(com::implements(guest::kID3D12Device), opts);
        CHECK(static_cast<bool>(device));

        struct TexCase {
            D dxgi;
            F expected_fmt;
            uint32_t dim;
            uint16_t depth_or_layers;
            uint32_t extra_flags;
            bool expect_render_uav;
        };
        const TexCase cases[] = {
            {D::R8_UINT, F::R8Uint, guest::ResourceDimension::Texture2D, 1, 0u, true},
            {D::R16_UINT, F::R16Uint, guest::ResourceDimension::Texture2D, 1, guest::ResourceFlags::DenyShaderResource,
             true},
            {D::R16G16_UINT, F::Rg16Uint, guest::ResourceDimension::Texture2D, 4, 0u, true},
            {D::R8_SINT, F::R8Sint, guest::ResourceDimension::Texture2D, 1, 0u, true},
            {D::R16_SINT, F::R16Sint, guest::ResourceDimension::Texture2D, 1, 0u, true},
            {D::R16G16_SINT, F::Rg16Sint, guest::ResourceDimension::Texture2D, 2, 0u, true},
            {D::R8_UINT, F::R8Uint, guest::ResourceDimension::Texture3D, 4, 0u, false},
        };

        for (const TexCase& c : cases) {
            stream.clear();
            guest::GuestResourceDesc desc{};
            desc.Dimension = c.dim;
            desc.Width = 32;
            desc.Height = 32;
            desc.DepthOrArraySize = c.depth_or_layers;
            desc.MipLevels = 1;
            desc.Format = static_cast<uint32_t>(c.dxgi);
            desc.SampleCount = 1;
            desc.Flags = guest::ResourceFlags::AllowUnorderedAccess | c.extra_flags;
            guest::Resource::Placement pl{};
            auto res = com::create_object<guest::Resource>(com::implements(guest::kID3D12Resource),
                                                           guest::device_ref(device.get()), desc, pl, 0u);
            CHECK(res && res->initialize());
            if (res) {
                const auto pkts = decode_packets(stream.data(), stream.size());
                bool found_create = false;
                for (const Packet& pk : pkts) {
                    if (pk.opcode == GpuOpcode::CreateTexture2) {
                        const auto ct = pod<GpuCreateTexture2Payload>(pk);
                        if (ct.id == res->id()) {
                            found_create = true;
                            CHECK(ct.format == static_cast<uint8_t>(c.expected_fmt));
                            CHECK((ct.usage_flags & GpuTextureUsage::StorageBinding) == 0);
                            CHECK((ct.usage_flags & GpuTextureUsage::CopySrc) != 0);
                            CHECK((ct.usage_flags & GpuTextureUsage::CopyDst) != 0);
                            if (c.expect_render_uav) {
                                CHECK((ct.usage_flags & GpuTextureUsage::RenderAttachment) != 0);
                                CHECK((ct.usage_flags & GpuTextureUsage::TextureBinding) != 0);
                            } else {
                                CHECK((ct.usage_flags & GpuTextureUsage::RenderAttachment) == 0);
                            }
                        }
                    }
                }
                CHECK(found_create);

                bridge::TextureInfo ti{};
                CHECK(device->state_bridge().texture_info(res->id(), &ti));
                CHECK(!ti.storage);
                CHECK(ti.render_target == c.expect_render_uav);
            }
        }
    }
    com::set_guest_memory(nullptr);
    com::reset_com_bridge();
}

// 7. Fragment-stage integer UAV redirect on core WebGPU: copies in before render pass and
//    copies out via fullscreen render pass after EndRenderPass (and skips aliasing attachment).
void test_fragment_int_uav_core_redirect() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, make_options(9500, /*features=*/0u), &states);

    constexpr uint32_t kRtvTex = 901;
    constexpr uint32_t kIntUavTex = 902;
    constexpr uint64_t kVs = 0xF9A60001ull;
    constexpr uint64_t kPs = 0xF9A60002ull;

    bridge::TextureInfo rtv_info{D::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    rtv_info.render_target = true;
    rtv_info.created_format = F::Rgba8Unorm;
    device.register_texture(kRtvTex, rtv_info);

    bridge::TextureInfo uav_info{D::R16_UINT, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
    uav_info.storage = false;
    uav_info.render_target = true;
    uav_info.created_format = F::R16Uint;
    device.register_texture(kIntUavTex, uav_info);

    device.register_shader_module(kVs, 50);
    device.register_shader_module(kPs, 51);

    d3d::DescriptorHeap* view_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
    d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 2, false);

    d3d::ViewDesc rtv_vd{};
    rtv_vd.format = static_cast<uint32_t>(D::R8G8B8A8_UNORM);
    rtv_vd.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_render_target_view(kRtvTex, &rtv_vd, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::ViewDesc uav_vd{};
    uav_vd.format = static_cast<uint32_t>(D::R16_UINT);
    uav_vd.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kIntUavTex, 0, &uav_vd, view_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignature root = make_uav_table_rs(1);
    bridge::PipelineLayoutDesc layout{};
    layout.content_id = 0xF9A610;
    bridge::GroupLayoutDesc grp{};
    grp.content_id = 0xF9A611;
    GpuBindGroupLayoutEntry entry = make_storage_entry(0, static_cast<uint8_t>(F::R32Uint),
                                                       GpuStorageTextureAccess::WriteOnly);
    entry.visibility = GpuShaderStageBits::Fragment;
    grp.bindings.push_back({entry, make_join(0, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(grp);
    device.register_pipeline_layout(kVs, kPs, layout);

    pso::D3D12GraphicsPsoDesc gdesc{};
    gdesc.vs = kVs;
    gdesc.ps = kPs;
    gdesc.NumRenderTargets = 1;
    gdesc.RTVFormats[0] = D::R8G8B8A8_UNORM;
    auto gpso = device.create_graphics_pipeline_state(gdesc, &root);
    CHECK(gpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {view_heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootSignature(&root) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    const d3d::CpuDescriptorHandle rtv_handles[] = {rtv_heap->cpu_handle(0)};
    list.OMSetRenderTargets(1, rtv_handles, false, nullptr);
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    CHECK(list.SetGraphicsRootDescriptorTable(0, view_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.DrawInstanced(3, 1, 0, 0);
    list.Close();

    CHECK(list.stats().draws == 1);
    CHECK(list.stats().storage_views_converted == 1);
    CHECK(list.stats().storage_conversions == 2);  // copy-in compute before pass + render copy-out after EndRenderPass
    int copy_in_dispatch = -1;
    int guest_draw_pos = -1;
    int main_rp_end = -1;
    int copy_out_rp_begin = -1;
    const auto pkts = decode_packets(enc);
    for (size_t i = 0; i < pkts.size(); ++i) {
        if (pkts[i].opcode == GpuOpcode::DispatchCompute && copy_in_dispatch < 0) {
            copy_in_dispatch = static_cast<int>(i);
        } else if (pkts[i].opcode == GpuOpcode::Draw && copy_in_dispatch >= 0 && guest_draw_pos < 0) {
            guest_draw_pos = static_cast<int>(i);
        } else if (pkts[i].opcode == GpuOpcode::EndRenderPass && guest_draw_pos >= 0 && main_rp_end < 0) {
            main_rp_end = static_cast<int>(i);
        } else if (pkts[i].opcode == GpuOpcode::BeginRenderPass && main_rp_end >= 0) {
            const auto rp = pod<GpuBeginRenderPassPayload>(pkts[i]);
            if (rp.color_count == 1 && rp.color[0].texture_id == kIntUavTex &&
                rp.color[0].view.format == static_cast<uint8_t>(F::R16Uint)) {
                copy_out_rp_begin = static_cast<int>(i);
            }
        }
    }
    CHECK(copy_in_dispatch >= 0);
    CHECK(guest_draw_pos > copy_in_dispatch);
    CHECK(main_rp_end > guest_draw_pos);
    CHECK(copy_out_rp_begin > main_rp_end);
}

// 8. Over-declared 2D-array UAV slice count on a smaller narrow-int texture clamps to available layers.
void test_int_storage_redirect_clamps_overdeclared_array_layers() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    gpu::reset_storage_format_hints();

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, make_options(7000, /*features=*/0u), &states);

    constexpr uint32_t kTex = 610;
    constexpr uint64_t kCs = 0x520a0001ull;
    bridge::TextureInfo ti{};
    ti.format = D::R8_UINT;
    ti.width = 64;
    ti.height = 64;
    ti.depth_or_array_size = 3;
    ti.mip_levels = 1;
    ti.sample_count = 1;
    ti.dimension = GpuTextureDimension::Dim2D;
    ti.storage = false;
    ti.render_target = true;
    ti.created_format = F::R8Uint;
    device.register_texture(kTex, ti);
    device.register_shader_module(kCs, 71);

    d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 2, true);
    d3d::ViewDesc vd{};
    vd.format = static_cast<uint32_t>(D::R8_UINT);
    vd.dimension = d3d::ViewDimension::Texture2DArray;
    vd.first_array_slice = 0;
    vd.array_size = 6;  // exceeds 3 layers -> must clamp to 3
    CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignature root = make_uav_table_rs(1);
    bridge::PipelineLayoutDesc layout{};
    bridge::GroupLayoutDesc grp{};
    grp.content_id = 0x520a10;
    GpuBindGroupLayoutEntry e = make_storage_entry(7, static_cast<uint8_t>(F::R32Uint));
    e.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray);
    grp.bindings.push_back({e, make_join(7, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(grp);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &root);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    CHECK(list.stats().storage_views_converted == 1u);
    CHECK(list.stats().storage_views_format_mismatch == 0u);
    CHECK(gpu::snapshot_storage_format_hints().empty());

    bool found = false;
    for (const Packet& pk : decode_packets(enc)) {
        if (pk.opcode != GpuOpcode::CreateBindGroup2 || pk.payload.size() < sizeof(GpuCreateBindGroup2Payload)) {
            continue;
        }
        const auto hdr = pod<GpuCreateBindGroup2Payload>(pk);
        if (hdr.entry_count != 1u ||
            pk.payload.size() < sizeof(GpuCreateBindGroup2Payload) + sizeof(GpuBindGroupEntry2)) {
            continue;
        }
        GpuBindGroupEntry2 be{};
        std::memcpy(&be, pk.payload.data() + sizeof(GpuCreateBindGroup2Payload), sizeof(be));
        if (be.binding == 7u && be.resource_id != 0u && be.resource_id != kTex) {
            found = true;
            CHECK(be.view.dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray));
            CHECK(be.view.base_array_layer == 0u);
            CHECK(be.view.array_layer_count == 3u);
        }
    }
    CHECK(found);
    gpu::reset_storage_format_hints();
}

// 9. refresh_memory_bind_groups preserves recorded int/depth redirects when an unrelated resource in
// the same bind group is retired, and suppresses false-positive FormatMismatch hints when an
// unrecorded late-bound redirect already declares the recommended storage format.
void test_memory_bind_group_refresh_redirects_and_hints() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    gpu::reset_storage_format_hints();

    struct MemorySlotSource final : d3d::DescriptorSlotSource {
        const d3d::DescriptorHeap* target = nullptr;
        std::vector<d3d::ViewDescriptor> views;
        std::vector<uint32_t> versions;

        bool reads(const d3d::DescriptorHeap& heap) const override { return &heap == target; }
        bool snapshot(const d3d::DescriptorHeap& heap, uint32_t first, uint32_t count,
                      std::vector<uint8_t>* out) const override {
            if (&heap != target || out == nullptr) return false;
            out->assign(size_t{count} * sizeof(uint32_t), 0);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t v = (first + i < versions.size()) ? versions[first + i] : 0u;
                std::memcpy(out->data() + size_t{i} * sizeof(uint32_t), &v, sizeof(v));
            }
            return true;
        }
        d3d::ViewDescriptor view(const d3d::DescriptorHeap& heap, uint32_t index,
                                 d3d::DescriptorRangeType) const override {
            if (&heap != target || index >= views.size()) return {};
            return views[index];
        }
        bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }

        void set(uint32_t index, const d3d::ViewDescriptor& v) {
            if (index >= views.size()) {
                views.resize(index + 1);
                versions.resize(index + 1, 0u);
            }
            views[index] = v;
            ++versions[index];
        }
    };

    // Part A: unrelated SRV retirement invalidates the memory bind group and erases redirects_[bg_id],
    // yet refresh_memory_bind_groups must keep the already-recorded r8uint + D16S8 redirects intact.
    {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        MemorySlotSource source;
        bridge::BridgeOptions opts = make_options(7200, /*features=*/0u);
        opts.slot_source = &source;
        bridge::StateBridgeDevice device(heaps, opts, &states);

        constexpr uint32_t kSrv1 = 710, kSrv2 = 711, kR8Uint = 712, kD16S8 = 713;
        constexpr uint64_t kCs = 0x520a7d5cb893a9f7ull;

        bridge::TextureInfo srv_info{D::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        device.register_texture(kSrv1, srv_info);
        device.register_texture(kSrv2, srv_info);

        bridge::TextureInfo r8_info{D::R8_UINT, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        r8_info.render_target = true;
        r8_info.created_format = F::R8Uint;
        device.register_texture(kR8Uint, r8_info);

        bridge::TextureInfo d16_info{D::D16_UNORM_S8_UINT, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        d16_info.depth_stencil = true;
        d16_info.created_format = F::Depth24PlusStencil8;
        device.register_texture(kD16S8, d16_info);

        device.register_shader_module(kCs, 72);

        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
        source.target = heap;

        d3d::ViewDescriptor v_srv{};
        v_srv.kind = d3d::DescriptorKind::Srv;
        v_srv.resource_id = kSrv1;
        v_srv.dimension = d3d::ViewDimension::Texture2D;
        v_srv.format = static_cast<uint32_t>(D::R8G8B8A8_UNORM);
        v_srv.mip_levels = 1;
        source.set(0, v_srv);

        d3d::ViewDescriptor v_r8{};
        v_r8.kind = d3d::DescriptorKind::Uav;
        v_r8.resource_id = kR8Uint;
        v_r8.dimension = d3d::ViewDimension::Texture2D;
        v_r8.format = static_cast<uint32_t>(D::R8_UINT);
        v_r8.mip_levels = 1;
        source.set(1, v_r8);

        d3d::ViewDescriptor v_d16{};
        v_d16.kind = d3d::DescriptorKind::Uav;
        v_d16.resource_id = kD16S8;
        v_d16.dimension = d3d::ViewDimension::Texture2D;
        v_d16.format = static_cast<uint32_t>(D::R16_UNORM_X8_TYPELESS);
        v_d16.mip_levels = 1;
        source.set(2, v_d16);

        d3d::RootSignatureDesc rs_desc{};
        d3d::RootParameterDesc table{};
        table.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r_srv{};
        r_srv.range_type = d3d::DescriptorRangeType::Srv;
        r_srv.num_descriptors = 1;
        r_srv.offset_in_descriptors_from_table_start = 0;
        table.ranges.push_back(r_srv);
        d3d::DescriptorRangeDesc r_uav{};
        r_uav.range_type = d3d::DescriptorRangeType::Uav;
        r_uav.num_descriptors = 2;
        r_uav.offset_in_descriptors_from_table_start = 1;
        table.ranges.push_back(r_uav);
        rs_desc.parameters.push_back(table);
        d3d::RootSignature root;
        CHECK(d3d::RootSignature::build(rs_desc, &root).ok());

        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc grp{};
        grp.content_id = 0x520a20;
        GpuBindGroupLayoutEntry e_srv{};
        e_srv.binding = 0;
        e_srv.visibility = GpuShaderStageBits::Compute;
        e_srv.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        e_srv.binding_type = static_cast<uint8_t>(GpuTextureSampleType::UnfilterableFloat);
        e_srv.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        grp.bindings.push_back({e_srv, make_join(0, d3d::DescriptorRangeType::Srv, 0)});
        grp.bindings.push_back({make_storage_entry(29, static_cast<uint8_t>(F::R32Uint)),
                                make_join(29, d3d::DescriptorRangeType::Uav, 0)});
        grp.bindings.push_back({make_storage_entry(34, static_cast<uint8_t>(F::R32Uint)),
                                make_join(34, d3d::DescriptorRangeType::Uav, 1)});
        layout.groups.push_back(grp);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc cdesc{};
        cdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(cdesc, &root);
        CHECK(cpso != nullptr);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Close();

        CHECK(list.stats().storage_views_converted == 2u);
        CHECK(list.stats().depth_twin_bindings == 1u);
        CHECK(list.stats().storage_views_format_mismatch == 0u);

        // Retire unrelated SRV kSrv1 and replace slot 0 with kSrv2 while kR8Uint and kD16S8 stay alive.
        device.unregister_resource(kSrv1);
        v_srv.resource_id = kSrv2;
        source.set(0, v_srv);

        gpu::CommandEncoder prelude;
        CHECK(list.refresh_memory_bind_groups(prelude) == 1u);
        CHECK(list.stats().storage_views_format_mismatch == 0u);
        CHECK(gpu::snapshot_storage_format_hints().empty());

        // Inspect the refreshed bind group entries in `enc` (patched in place) or `prelude`.
        bool saw_entries = false;
        auto scan_bg = [&](const gpu::CommandEncoder& stream) {
            for (const Packet& pk : decode_packets(stream)) {
                if (pk.opcode != GpuOpcode::CreateBindGroup2 ||
                    pk.payload.size() < sizeof(GpuCreateBindGroup2Payload)) {
                    continue;
                }
                const auto hdr = pod<GpuCreateBindGroup2Payload>(pk);
                if (hdr.entry_count != 3u ||
                    pk.payload.size() < sizeof(GpuCreateBindGroup2Payload) + 3u * sizeof(GpuBindGroupEntry2)) {
                    continue;
                }
                GpuBindGroupEntry2 e0{}, e1{}, e2{};
                const uint8_t* base = pk.payload.data() + sizeof(GpuCreateBindGroup2Payload);
                std::memcpy(&e0, base, sizeof(e0));
                std::memcpy(&e1, base + sizeof(e0), sizeof(e1));
                std::memcpy(&e2, base + 2u * sizeof(e0), sizeof(e2));
                if (e0.binding == 0u && e1.binding == 29u && e2.binding == 34u) {
                    saw_entries = true;
                    CHECK(e0.resource_id == kSrv2);
                    CHECK(e1.resource_id != 0u);
                    CHECK(e1.resource_id != kR8Uint);
                    CHECK(e2.resource_id != 0u);
                    CHECK(e2.resource_id != kD16S8);
                }
            }
        };
        scan_bg(enc);
        scan_bg(prelude);
        CHECK(saw_entries);
    }

    // Part B: genuinely late-bound unrecorded redirect (NULL at record time, R8Uint at refresh time)
    // is still nulled safely, but must NOT emit a false-positive FormatMismatch hint when declared
    // format already equals recommended format (r32uint).
    {
        gpu::reset_storage_format_hints();
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        MemorySlotSource source;
        bridge::BridgeOptions opts = make_options(7400, /*features=*/0u);
        opts.slot_source = &source;
        bridge::StateBridgeDevice device(heaps, opts, &states);

        constexpr uint32_t kR8Uint = 720, kBgra8 = 721;
        constexpr uint64_t kCs = 0x1b5466f261a70cdeull;

        bridge::TextureInfo r8_info{D::R8_UINT, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        r8_info.render_target = true;
        r8_info.created_format = F::R8Uint;
        device.register_texture(kR8Uint, r8_info);

        bridge::TextureInfo bgra_info{D::B8G8R8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        bgra_info.render_target = true;
        bgra_info.created_format = F::Bgra8Unorm;
        device.register_texture(kBgra8, bgra_info);

        device.register_shader_module(kCs, 73);

        d3d::DescriptorHeap* heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
        source.target = heap;
        // Both slots empty (NULL) at record time.
        source.set(0, d3d::ViewDescriptor{});
        source.set(1, d3d::ViewDescriptor{});

        d3d::RootSignature root = make_uav_table_rs(2);
        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc grp{};
        grp.content_id = 0x1b5420;
        // Binding 28: declared=r32uint (matches recommended r32uint for r8uint) -> no bogus hint.
        grp.bindings.push_back({make_storage_entry(28, static_cast<uint8_t>(F::R32Uint)),
                                make_join(28, d3d::DescriptorRangeType::Uav, 0)});
        // Binding 31: declared=rgba8unorm (differs from recommended bgra8unorm) -> actionable hint kept.
        grp.bindings.push_back({make_storage_entry(31, static_cast<uint8_t>(F::Rgba8Unorm)),
                                make_join(31, d3d::DescriptorRangeType::Uav, 1)});
        layout.groups.push_back(grp);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc cdesc{};
        cdesc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(cdesc, &root);
        CHECK(cpso != nullptr);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Close();

        d3d::ViewDescriptor v_r8{};
        v_r8.kind = d3d::DescriptorKind::Uav;
        v_r8.resource_id = kR8Uint;
        v_r8.dimension = d3d::ViewDimension::Texture2D;
        v_r8.format = static_cast<uint32_t>(D::R8_UINT);
        v_r8.mip_levels = 1;
        source.set(0, v_r8);

        d3d::ViewDescriptor v_bgra{};
        v_bgra.kind = d3d::DescriptorKind::Uav;
        v_bgra.resource_id = kBgra8;
        v_bgra.dimension = d3d::ViewDimension::Texture2D;
        v_bgra.format = static_cast<uint32_t>(D::B8G8R8A8_UNORM);
        v_bgra.mip_levels = 1;
        source.set(1, v_bgra);

        gpu::CommandEncoder prelude;
        CHECK(list.refresh_memory_bind_groups(prelude) == 1u);
        CHECK(list.stats().storage_views_format_mismatch == 2u);

        const auto hints = gpu::snapshot_storage_format_hints();
        CHECK(hints.size() == 1u);
        if (!hints.empty()) {
            CHECK(hints[0].shader_hash == kCs);
            CHECK(hints[0].binding == 31u);
            CHECK(hints[0].declared_storage_format == static_cast<uint8_t>(F::Rgba8Unorm));
            CHECK(hints[0].recommended_storage_format == static_cast<uint8_t>(F::Bgra8Unorm));
        }
        gpu::reset_storage_format_hints();
    }
}

}  // namespace

int main() {
    test_int_format_classification_and_compatibility();
    test_int_storage_wgsl_generation();
    test_state_bridge_int_uav_core_redirect();
    test_st_spill_int_uav_core_redirect();
    test_int_uav_unhinted_logs_core_hint();
    test_guest_create_texture_int_uav_usage_flags();
    test_fragment_int_uav_core_redirect();
    test_int_storage_redirect_clamps_overdeclared_array_layers();
    test_memory_bind_group_refresh_redirects_and_hints();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_int_storage_redirect: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_int_storage_redirect: all checks passed\n");
    return 0;
}

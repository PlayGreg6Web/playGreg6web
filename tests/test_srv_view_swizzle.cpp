// SRV channel order (Shader4ComponentMapping) carried in GpuBindGroupEntry2::swizzle (#2419).
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_srv_view_swizzle.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;

constexpr uint32_t mapping(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return r | (g << 3) | (b << 6) | (a << 9) | (1u << 12);
}

void test_gpu_view_swizzle_encoding() {
    CHECK(d3d::gpu_view_swizzle(d3d::kDefaultShader4ComponentMapping) == 0u);
    CHECK(d3d::gpu_view_swizzle(0u) == 0u);  // zero-initialized desc = default
    CHECK(d3d::gpu_view_swizzle(mapping(0, 1, 2, 3) & 0xFFFu) == 0u);  // identity without bit 12
    const uint32_t bgra = mapping(2, 1, 0, 3);
    CHECK(d3d::gpu_view_swizzle(bgra) == (GpuViewSwizzle::Present | (bgra & GpuViewSwizzle::SelectorMask)));
    const uint32_t rrr1 = mapping(0, 0, 0, GpuViewSwizzle::One);
    CHECK(d3d::gpu_view_swizzle(rrr1) == (0x8000u | (rrr1 & 0xFFFu)));
    const uint32_t zzza = mapping(GpuViewSwizzle::Zero, GpuViewSwizzle::Zero, GpuViewSwizzle::Zero, 0);
    CHECK((d3d::gpu_view_swizzle(zzza) & 7u) == GpuViewSwizzle::Zero);
    CHECK(d3d::gpu_view_swizzle(mapping(6, 1, 2, 3)) == 0u);  // invalid selector: identity
    CHECK(d3d::gpu_view_swizzle(mapping(0, 1, 2, 7)) == 0u);

    // #3379: A8_UNORM is widened to RGBA8 (0,0,0,a) on WebGPU; when viewed as R8_UNORM (a,0,0,1),
    // remap selector R(0)->A(3), G(1)/B(2)->Zero(4), A(3)->One(5).
    const uint32_t a8_def = d3d::remap_a8_as_r8_component_mapping(d3d::kDefaultShader4ComponentMapping);
    CHECK(a8_def == mapping(3, GpuViewSwizzle::Zero, GpuViewSwizzle::Zero, GpuViewSwizzle::One));
    const uint32_t a8_zero = d3d::remap_a8_as_r8_component_mapping(0u);
    CHECK(a8_zero == mapping(3, GpuViewSwizzle::Zero, GpuViewSwizzle::Zero, GpuViewSwizzle::One));
    const uint32_t a8_rrrr = d3d::remap_a8_as_r8_component_mapping(mapping(0, 0, 0, 0));
    CHECK(a8_rrrr == mapping(3, 3, 3, 3));
    const uint32_t a8_111r = d3d::remap_a8_as_r8_component_mapping(
        mapping(GpuViewSwizzle::One, GpuViewSwizzle::One, GpuViewSwizzle::One, 0));
    CHECK(a8_111r == mapping(GpuViewSwizzle::One, GpuViewSwizzle::One, GpuViewSwizzle::One, 3));
}

bridge::BridgeOptions make_options(uint32_t start_id) {
    bridge::BridgeOptions opts;
    auto next = std::make_shared<std::atomic<uint32_t>>(start_id);
    opts.id_allocator = [next]() { return next->fetch_add(1u); };
    return opts;
}

std::vector<GpuBindGroupEntry2> bind_group_entries(const gpu::CommandEncoder& enc) {
    std::vector<GpuBindGroupEntry2> out;
    const uint8_t* p = enc.data();
    const size_t n = enc.size();
    size_t off = 0;
    while (off + sizeof(GpuPacketHeader) <= n) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, p + off, sizeof(hdr));
        off += sizeof(hdr);
        if (off + hdr.payload_bytes > n) break;
        if (static_cast<GpuOpcode>(hdr.opcode) == GpuOpcode::CreateBindGroup2 &&
            hdr.payload_bytes >= sizeof(GpuCreateBindGroup2Payload)) {
            GpuCreateBindGroup2Payload bg{};
            std::memcpy(&bg, p + off, sizeof(bg));
            for (uint32_t i = 0; i < bg.entry_count; ++i) {
                const size_t eo = sizeof(bg) + size_t{i} * sizeof(GpuBindGroupEntry2);
                if (eo + sizeof(GpuBindGroupEntry2) > hdr.payload_bytes) break;
                GpuBindGroupEntry2 e{};
                std::memcpy(&e, p + off + eo, sizeof(e));
                out.push_back(e);
            }
        }
        off += hdr.payload_bytes;
    }
    return out;
}

// Sampled SRVs in a table: swizzled known, default known, swizzled unknown, swizzled null.
void test_bridge_emits_srv_swizzle() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, make_options(9000), &states);

    constexpr uint32_t kTex = 810;
    constexpr uint32_t kUnknownTex = 811;
    constexpr uint64_t kCs = 0x5a1e0001ull;
    bridge::TextureInfo ti{};
    ti.format = D::R8G8B8A8_UNORM;
    ti.width = 16;
    ti.height = 16;
    ti.depth_or_array_size = 1;
    ti.mip_levels = 1;
    ti.sample_count = 1;
    ti.dimension = GpuTextureDimension::Dim2D;
    ti.created_format = F::Rgba8Unorm;
    device.register_texture(kTex, ti);
    device.register_shader_module(kCs, 81);

    d3d::DescriptorHeapDesc hd{};
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 4;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(heaps.create_heap(hd, &heap) == d3d::Status::Ok && heap != nullptr);
    if (heap == nullptr) return;

    const uint32_t bgra = mapping(2, 1, 0, 3);
    d3d::ViewDesc swz{};
    swz.format = static_cast<uint32_t>(D::R8G8B8A8_UNORM);
    swz.dimension = d3d::ViewDimension::Texture2D;
    swz.component_mapping = bgra;
    CHECK(heaps.create_shader_resource_view(kTex, &swz, heap->cpu_handle(0)) == d3d::Status::Ok);
    d3d::ViewDesc plain = swz;
    plain.component_mapping = d3d::kDefaultShader4ComponentMapping;
    CHECK(heaps.create_shader_resource_view(kTex, &plain, heap->cpu_handle(1)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kUnknownTex, &swz, heap->cpu_handle(2)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(0, &swz, heap->cpu_handle(3)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs{};
    d3d::RootParameterDesc table{};
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 4;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout{};
    bridge::GroupLayoutDesc grp{};
    grp.content_id = 0x5a1e10;
    for (uint32_t i = 0; i < 4; ++i) {
        GpuBindGroupLayoutEntry e{};
        e.binding = i;
        e.visibility = GpuShaderStageBits::Compute;
        e.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        e.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
        e.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        d3d::ShaderBinding join{};
        join.binding = i;
        join.register_class = d3d::DescriptorRangeType::Srv;
        join.shader_register = i;
        grp.bindings.push_back({e, join});
    }
    layout.groups.push_back(grp);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &root);
    CHECK(cpso != nullptr);
    if (!cpso) return;

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    bool saw_swizzled = false;
    bool saw_plain = false;
    bool saw_unknown = false;
    bool saw_null = false;
    for (const GpuBindGroupEntry2& e : bind_group_entries(enc)) {
        if (e.resource_type != static_cast<uint32_t>(GpuBindResourceType::TextureView)) continue;
        if (e.binding == 0) {
            saw_swizzled = true;
            CHECK(e.resource_id == kTex);
            CHECK(e.swizzle == d3d::gpu_view_swizzle(bgra));
            CHECK((e.swizzle & GpuViewSwizzle::Present) != 0);
        } else if (e.binding == 1) {
            saw_plain = true;
            CHECK(e.resource_id == kTex);
            CHECK(e.swizzle == 0u);
        } else if (e.binding == 2) {
            saw_unknown = true;
            CHECK(e.resource_id == 0u);
            CHECK(e.swizzle == 0u);
        } else if (e.binding == 3) {
            saw_null = true;
            CHECK(e.resource_id == 0u);
            CHECK(e.swizzle == 0u);
        }
    }
    CHECK(saw_swizzled);
    CHECK(saw_plain);
    CHECK(saw_unknown);
    CHECK(saw_null);
}

}  // namespace

int main() {
    test_gpu_view_swizzle_encoding();
    test_bridge_emits_srv_swizzle();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_srv_view_swizzle: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_srv_view_swizzle: OK\n");
    return 0;
}

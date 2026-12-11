// Unit tests for standard WebGPU 1.0 `MIMG image_atomic_*` shadow-buffer redirect
// (`runtime/gpu/atomic_image_redirect.{h,cpp}` + `stage_reflection` view_dimension propagation).
#include "gpu/atomic_image_redirect.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

using namespace playgta6;
using namespace playgta6::gpu;
namespace air = playgta6::gpu::atomic_image_redirect;
namespace pso = playgta6::gpu::pso;
namespace refl = playgta6::gpu;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_atomic_image_redirect.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

bool balanced(std::string_view src) {
    int b = 0, p = 0, k = 0;
    for (char c : src) {
        if (c == '{') ++b;
        else if (c == '}') { if (--b < 0) return false; }
        else if (c == '(') ++p;
        else if (c == ')') { if (--p < 0) return false; }
        else if (c == '[') ++k;
        else if (c == ']') { if (--k < 0) return false; }
    }
    return b == 0 && p == 0 && k == 0;
}

std::vector<GpuOpcode> decode_opcodes(const playgta6::gpu::CommandEncoder& enc) {
    std::vector<GpuOpcode> ops;
    const uint8_t* ptr = enc.data();
    const size_t total = enc.size();
    size_t off = 0;
    while (off + sizeof(GpuPacketHeader) <= total) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, ptr + off, sizeof(hdr));
        ops.push_back(static_cast<GpuOpcode>(hdr.opcode));
        const size_t step = sizeof(GpuPacketHeader) + static_cast<size_t>(hdr.payload_bytes);
        if (off + step > total) {
            break;
        }
        off += step;
    }
    return ops;
}

void test_plan_redirect_cases() {
    GpuBindGroupLayoutEntry layout{};
    layout.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    layout.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
    layout.visibility = GpuShaderStageBits::Compute;
    layout.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);

    GpuTextureViewDesc view{};
    // 1. Standard R32Uint 2D with STORAGE_BINDING -> compute copy-out.
    {
        const auto p = air::plan_redirect(layout, static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint),
                                          640u, 360u, 1u, 1u, 1u, GpuTextureDimension::Dim2D,
                                          /*has_storage=*/true, /*has_render_target=*/true, view);
        CHECK(p.supported);
        CHECK(!p.render_copy_out);
        CHECK(p.extent[0] == 640u && p.extent[1] == 360u && p.extent[2] == 1u);
        CHECK(p.buffer_bytes == 16ull + 640ull * 360ull * 4ull);
    }

    // 2. Renderable R8Uint 2D without STORAGE_BINDING (clustered light grid 40x23) -> render copy-out.
    {
        GpuBindGroupLayoutEntry frag_layout = layout;
        frag_layout.visibility = GpuShaderStageBits::Fragment;
        const auto p = air::plan_redirect(frag_layout, static_cast<uint8_t>(pso::WgpuTextureFormat::R8Uint),
                                          40u, 23u, 1u, 1u, 1u, GpuTextureDimension::Dim2D,
                                          /*has_storage=*/false, /*has_render_target=*/true, view);
        CHECK(p.supported);
        CHECK(p.render_copy_out);
        CHECK(p.extent[0] == 40u && p.extent[1] == 23u && p.extent[2] == 1u);
        CHECK(p.buffer_bytes == 16ull + 40ull * 23ull * 4ull);
    }

    // 3. 3D R32Sint mip 1 with STORAGE_BINDING -> compute copy-out, mip-halved extent.
    {
        GpuBindGroupLayoutEntry l3 = layout;
        l3.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
        GpuTextureViewDesc v3{};
        v3.base_mip_level = 1;
        const auto p = air::plan_redirect(l3, static_cast<uint8_t>(pso::WgpuTextureFormat::R32Sint),
                                          32u, 16u, 8u, 3u, 1u, GpuTextureDimension::Dim3D,
                                          /*has_storage=*/true, /*has_render_target=*/false, v3);
        CHECK(p.supported);
        CHECK(!p.render_copy_out);
        CHECK(p.extent[0] == 16u && p.extent[1] == 8u && p.extent[2] == 4u);
        CHECK(p.buffer_bytes == 16ull + 16ull * 8ull * 4ull * 4ull);
    }

    // 4. Rejects normal storage buffer (view_dimension == 0), MSAA, unsupported format, or no storage/RT.
    {
        GpuBindGroupLayoutEntry plain_buf = layout;
        plain_buf.view_dimension = 0;
        CHECK(!air::plan_redirect(plain_buf, static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint),
                                  64u, 64u, 1u, 1u, 1u, GpuTextureDimension::Dim2D, true, true, view).supported);
        CHECK(!air::plan_redirect(layout, static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint),
                                  64u, 64u, 1u, 1u, 4u, GpuTextureDimension::Dim2D, true, true, view).supported);
        CHECK(!air::plan_redirect(layout, static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm),
                                  64u, 64u, 1u, 1u, 1u, GpuTextureDimension::Dim2D, true, true, view).supported);
        CHECK(!air::plan_redirect(layout, static_cast<uint8_t>(pso::WgpuTextureFormat::R8Uint),
                                  64u, 64u, 1u, 1u, 1u, GpuTextureDimension::Dim2D, false, false, view).supported);
    }
}

void test_wgsl_generation() {
    for (uint8_t dim : {static_cast<uint8_t>(GpuTextureViewDimension::Dim2D),
                        static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray),
                        static_cast<uint8_t>(GpuTextureViewDimension::Dim3D)}) {
        for (uint8_t fmt : {static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint),
                            static_cast<uint8_t>(pso::WgpuTextureFormat::R32Sint),
                            static_cast<uint8_t>(pso::WgpuTextureFormat::R32Float)}) {
            const std::string in_src = air::copy_in_wgsl(fmt, dim);
            const std::string out_src = air::copy_out_wgsl(fmt, dim);
            CHECK(balanced(in_src) && in_src.find("enable ") == std::string::npos);
            CHECK(in_src.find("dst_buf[0u] = w;") != std::string::npos);
            CHECK(in_src.find("4u + (gid.z * h + gid.y) * w + gid.x") != std::string::npos);
            CHECK(balanced(out_src) && out_src.find("enable ") == std::string::npos);
            CHECK(out_src.find("textureStore(dst_tex,") != std::string::npos);
        }
    }
    for (uint8_t fmt : {static_cast<uint8_t>(pso::WgpuTextureFormat::R8Uint),
                        static_cast<uint8_t>(pso::WgpuTextureFormat::R16Sint),
                        static_cast<uint8_t>(pso::WgpuTextureFormat::R16Float)}) {
        const std::string r_src = air::render_out_wgsl(fmt);
        CHECK(balanced(r_src) && r_src.find("enable ") == std::string::npos);
        CHECK(r_src.find("@vertex fn vs_main") != std::string::npos);
        CHECK(r_src.find("@fragment fn fs_main") != std::string::npos);
    }
}

void test_cache_lifecycle_and_packets() {
    air::Cache cache;
    uint32_t next_id = 100u;
    playgta6::gpu::CommandEncoder enc;
    auto alloc = [&]() { return next_id++; };
    auto emit_obj = [&](uint32_t, const std::function<void(playgta6::gpu::CommandEncoder&)>& fn) { fn(enc); };

    std::vector<uint32_t> evicted;
    const uint32_t b1 = cache.acquire_buffer(77u, 0u, 0u, 1u, 4096ull, alloc, emit_obj, &evicted);
    const uint32_t b2 = cache.acquire_buffer(77u, 0u, 0u, 1u, 4096ull, alloc, emit_obj, &evicted);
    CHECK(b1 != 0 && b1 == b2 && evicted.empty());

    // Compute copy-in + compute copy-out packets.
    const uint32_t ext[3] = {40u, 23u, 1u};
    uint32_t rp_added = 0;
    bool did_render = cache.emit_conversion(
        enc, 77u, b1, static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint),
        static_cast<uint8_t>(GpuTextureViewDimension::Dim2D), 0u, 0u, 1u, ext,
        /*render_copy_out=*/false, /*into_buffer=*/true, 0u, alloc, emit_obj, nullptr, &evicted, &rp_added);
    CHECK(!did_render && rp_added == 0);

    did_render = cache.emit_conversion(
        enc, 77u, b1, static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint),
        static_cast<uint8_t>(GpuTextureViewDimension::Dim2D), 0u, 0u, 1u, ext,
        /*render_copy_out=*/false, /*into_buffer=*/false, 0u, alloc, emit_obj, nullptr, &evicted, &rp_added);
    CHECK(!did_render && rp_added == 0);

    // Fullscreen render-pass copy-out for R8Uint 2DArray (2 layers -> 2 render passes).
    const uint32_t ext2[3] = {40u, 23u, 2u};
    did_render = cache.emit_conversion(
        enc, 77u, b1, static_cast<uint8_t>(pso::WgpuTextureFormat::R8Uint),
        static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray), 0u, 0u, 2u, ext2,
        /*render_copy_out=*/true, /*into_buffer=*/false, 0u, alloc, emit_obj, nullptr, &evicted, &rp_added);
    CHECK(did_render && rp_added == 2u);

    const auto ops = decode_opcodes(enc);
    size_t dispatch_count = 0, begin_rp_count = 0, draw_count = 0, end_rp_count = 0;
    for (GpuOpcode op : ops) {
        if (op == GpuOpcode::DispatchCompute) ++dispatch_count;
        if (op == GpuOpcode::BeginRenderPass) ++begin_rp_count;
        if (op == GpuOpcode::Draw) ++draw_count;
        if (op == GpuOpcode::EndRenderPass) ++end_rp_count;
    }
    CHECK(dispatch_count == 2u);
    CHECK(begin_rp_count == 2u && draw_count == 2u && end_rp_count == 2u);

    // Retiring guest texture 77u must retire shadow buffer b1 AND all conversion bind groups.
    std::vector<uint32_t> retired_bufs, to_defer;
    cache.retire_textures(std::unordered_set<uint32_t>{77u}, &retired_bufs, &to_defer);
    CHECK(retired_bufs.size() == 1u && retired_bufs[0] == b1);
    CHECK(to_defer.size() >= 4u);  // buffer + 3 conversion bind groups
}

void test_stage_reflection_preserves_storage_view_dimension() {
    const std::string json = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x1122334455667788": {
          "stage": "compute",
          "bindings": [
            {
              "group": 0,
              "binding": 0,
              "kind": "storage",
              "view_dimension": "2d",
              "source": { "user_sgpr": 5, "table_byte_offset": 64 }
            },
            {
              "group": 0,
              "binding": 1,
              "kind": "storage",
              "source": { "user_sgpr": 5, "table_byte_offset": 96 }
            }
          ]
        }
      }
    })";
    refl::StageReflectionIndex manifest;
    std::string err;
    CHECK(refl::parse_stage_reflection_json(json, &manifest, &err));
    const auto it = manifest.find(0x1122334455667788ull);
    const refl::StageReflection* st = it != manifest.end() ? &it->second : nullptr;
    CHECK(st != nullptr && st->bindings.size() == 2u);
    if (st != nullptr && st->bindings.size() == 2u) {
        CHECK(st->bindings[0].kind == refl::ReflectedBindingKind::Storage);
        CHECK(st->bindings[0].has_view_dimension);
        CHECK(st->bindings[0].view_dimension == GpuTextureViewDimension::Dim2D);
        CHECK(st->bindings[1].kind == refl::ReflectedBindingKind::Storage);
        CHECK(!st->bindings[1].has_view_dimension);
    }
}

void test_state_bridge_compute_atomic_image_redirect() {
    for (bool r8_render_out : {false, true}) {
        d3d12_state::DescriptorHeapRegistry heaps;
        d3d12_state::ResourceStateRegistry states;
        bridge::BridgeOptions opts{};
        uint32_t next_id = 7000u;
        opts.id_allocator = [&]() { return next_id++; };
        bridge::StateBridgeDevice device(heaps, opts, &states);
        constexpr uint32_t kTex = 302u;
        constexpr uint64_t kCs = 0xA101ull;
        bridge::TextureInfo tex{r8_render_out ? pso::DxgiFormat::R8_UINT : pso::DxgiFormat::R32_UINT,
                                40u, 23u, 1u, 1u, 1u, GpuTextureDimension::Dim2D, false};
        tex.storage = !r8_render_out;
        tex.render_target = r8_render_out;
        device.register_texture(kTex, tex);
        device.register_shader_module(kCs, 3u);

        d3d12_state::DescriptorHeapDesc hd{};
        hd.type = d3d12_state::DescriptorHeapType::CbvSrvUav;
        hd.num_descriptors = 4u;
        hd.flags = d3d12_state::DescriptorHeapFlags::ShaderVisible;
        d3d12_state::DescriptorHeap* heap = nullptr;
        CHECK(heaps.create_heap(hd, &heap) == d3d12_state::Status::Ok && heap != nullptr);
        d3d12_state::ViewDesc vd{};
        vd.format = static_cast<uint32_t>(tex.format);
        vd.dimension = d3d12_state::ViewDimension::Texture2D;
        CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d12_state::Status::Ok);

        d3d12_state::RootSignatureDesc rs{};
        d3d12_state::RootParameterDesc table{};
        table.parameter_type = d3d12_state::RootParameterType::DescriptorTable;
        d3d12_state::DescriptorRangeDesc range{};
        range.range_type = d3d12_state::DescriptorRangeType::Uav;
        range.num_descriptors = 1;
        table.ranges.push_back(range);
        rs.parameters.push_back(table);
        d3d12_state::RootSignature root;
        CHECK(d3d12_state::RootSignature::build(rs, &root).ok());

        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc group{};
        GpuBindGroupLayoutEntry entry{};
        entry.binding = 0;
        entry.visibility = GpuShaderStageBits::Compute;
        entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
        entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        d3d12_state::ShaderBinding sb{};
        sb.binding = 0;
        sb.register_class = d3d12_state::DescriptorRangeType::Uav;
        sb.shader_register = 0;
        group.bindings.push_back({entry, sb});
        layout.groups.push_back(group);
        device.register_pipeline_layout(kCs, 0, layout);

        pso::D3D12ComputePsoDesc desc{};
        desc.cs = kCs;
        auto cpso = device.create_compute_pipeline_state(desc, &root);
        CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d12_state::DescriptorHeap* visible[] = {heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d12_state::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d12_state::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d12_state::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Close();

        CHECK(list.stats().dispatches == 1u);
        CHECK(list.stats().storage_views_converted == 1u);
        CHECK(list.stats().storage_conversions == 2u);
        const auto ops = decode_opcodes(enc);
        size_t dispatches = 0, begin_rp = 0, draws = 0, create_bufs = 0;
        for (GpuOpcode op : ops) {
            if (op == GpuOpcode::DispatchCompute) ++dispatches;
            if (op == GpuOpcode::BeginRenderPass) ++begin_rp;
            if (op == GpuOpcode::Draw) ++draws;
            if (op == GpuOpcode::CreateBuffer) ++create_bufs;
        }
        CHECK(create_bufs >= 1u);
        if (r8_render_out) {
            CHECK(dispatches == 2u);  // copy-in + game dispatch
            CHECK(begin_rp == 1u && draws == 1u);  // fullscreen render-out
        } else {
            CHECK(dispatches == 3u);  // copy-in + game dispatch + compute copy-out
            CHECK(begin_rp == 0u);
        }
    }
}

}  // namespace

int main() {
    test_plan_redirect_cases();
    test_wgsl_generation();
    test_cache_lifecycle_and_packets();
    test_stage_reflection_preserves_storage_view_dimension();
    test_state_bridge_compute_atomic_image_redirect();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_atomic_image_redirect: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_atomic_image_redirect: all tests passed\n");
    return 0;
}

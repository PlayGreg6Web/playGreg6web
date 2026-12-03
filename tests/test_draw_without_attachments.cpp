#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"
#include "gpu/uav_draw_target.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_draw_without_attachments.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace pso = playgta6::gpu::pso;
namespace d3d = playgta6::gpu::d3d12_state;
namespace uav = playgta6::gpu::uav_draw_target;

struct Packet {
    GpuOpcode opcode{};
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t from = 0) {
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

std::vector<Packet> find_all(const std::vector<Packet>& packets, GpuOpcode op) {
    std::vector<Packet> out;
    for (const Packet& p : packets) {
        if (p.opcode == op) {
            out.push_back(p);
        }
    }
    return out;
}

bridge::BridgeOptions make_options(uint32_t first_id, size_t max_uav_targets = uav::kDefaultMaxCachedTargets) {
    bridge::BridgeOptions o;
    auto next = std::make_shared<std::atomic<uint32_t>>(first_id);
    o.id_allocator = [next] { return next->fetch_add(1u, std::memory_order_relaxed); };
    o.max_uav_dummy_targets = max_uav_targets;
    return o;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg,
                               d3d::DescriptorHeapType type,
                               uint32_t count,
                               bool shader_visible) {
    d3d::DescriptorHeapDesc desc;
    desc.type = type;
    desc.num_descriptors = count;
    desc.flags = shader_visible ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok);
    return heap;
}

struct UavDrawScene {
    static constexpr uint32_t kRealRtv = 100;
    static constexpr uint32_t kRealDsv = 101;
    static constexpr uint32_t kUavBuffer = 200;
    static constexpr uint32_t kVertexBuffer = 201;
    static constexpr uint32_t kIndexBuffer = 202;
    static constexpr uint32_t kVsModule = 10;
    static constexpr uint32_t kUavFsModule = 11;
    static constexpr uint32_t kColorFsModule = 12;
    static constexpr uint64_t kVsId = 0x1001;
    static constexpr uint64_t kUavPsId = 0x2001;
    static constexpr uint64_t kColorPsId = 0x2002;
    static constexpr uint64_t kUavBufferVa = 0x10000000ull;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::DescriptorHeap* dsv_heap = nullptr;
    d3d::DescriptorHeap* uav_heap = nullptr;
    d3d::RootSignature root_signature;
    std::unique_ptr<bridge::GraphicsPipelineState> uav_pso;
    std::unique_ptr<bridge::GraphicsPipelineState> null_ps_uav_pso;
    std::unique_ptr<bridge::GraphicsPipelineState> color_pso;

    explicit UavDrawScene(size_t max_uav_targets = uav::kDefaultMaxCachedTargets)
        : device(heaps, make_options(1000, max_uav_targets), &states) {
        rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 2, false);
        dsv_heap = make_heap(heaps, d3d::DescriptorHeapType::Dsv, 2, false);
        uav_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);

        device.register_texture(kRealRtv, {pso::DxgiFormat::B8G8R8A8_UNORM, 1280, 720, 1, 1, 1,
                                           GpuTextureDimension::Dim2D, false});
        device.register_texture(kRealDsv, {pso::DxgiFormat::D32_FLOAT, 1280, 720, 1, 1, 1,
                                           GpuTextureDimension::Dim2D, false});
        device.register_buffer(kUavBuffer, kUavBufferVa, 65536);

        device.register_shader_module(kVsId, kVsModule);
        device.register_shader_module(kUavPsId, kUavFsModule);
        device.register_shader_module(kColorPsId, kColorFsModule);

        d3d::ViewDesc rtv_desc;
        rtv_desc.format = static_cast<uint32_t>(pso::DxgiFormat::B8G8R8A8_UNORM);
        rtv_desc.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_render_target_view(kRealRtv, &rtv_desc, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::ViewDesc dsv_desc;
        dsv_desc.format = static_cast<uint32_t>(pso::DxgiFormat::D32_FLOAT);
        dsv_desc.dimension = d3d::DsvDimension::Texture2D;
        CHECK(heaps.create_depth_stencil_view(kRealDsv, &dsv_desc, dsv_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::ViewDesc uav_desc;
        uav_desc.dimension = d3d::ViewDimension::Buffer;
        uav_desc.first_element = 0;
        uav_desc.num_elements = 1024;
        uav_desc.structure_byte_stride = 16;
        CHECK(heaps.create_unordered_access_view(kUavBuffer, 0, &uav_desc, uav_heap->cpu_handle(0)) ==
              d3d::Status::Ok);

        // Root signature: parameter 0 = descriptor table with 1 UAV (u0).
        d3d::RootSignatureDesc rs;
        d3d::RootParameterDesc param;
        param.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc range;
        range.range_type = d3d::DescriptorRangeType::Uav;
        range.num_descriptors = 1;
        param.ranges.push_back(range);
        rs.parameters.push_back(param);
        CHECK(d3d::RootSignature::build(rs, &root_signature).ok());

        // Layout with 1 storage buffer binding in group 0.
        bridge::PipelineLayoutDesc layout;
        layout.content_id = 0xAA01;
        bridge::GroupLayoutDesc g0;
        g0.content_id = 0xBB01;
        bridge::LayoutBinding b{};
        b.entry.binding = 0;
        b.entry.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
        b.join.binding = 0;
        b.join.register_class = d3d::DescriptorRangeType::Uav;
        b.join.shader_register = 0;
        g0.bindings.push_back(b);
        layout.groups.push_back(g0);

        device.register_pipeline_layout(kVsId, kUavPsId, layout);
        device.register_pipeline_layout(kVsId, 0, layout);
        device.register_pipeline_layout(kVsId, kColorPsId, layout);

        static const pso::D3D12InputElementDesc kElements[] = {
            {"POSITION", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 0, pso::D3D12InputClassification::PerVertexData, 0},
        };

        pso::D3D12GraphicsPsoDesc uav_desc_pso{};
        uav_desc_pso.root_signature_id = 1;
        uav_desc_pso.vs = kVsId;
        uav_desc_pso.ps = kUavPsId;
        uav_desc_pso.pInputElementDescs = kElements;
        uav_desc_pso.NumInputElements = 1;
        uav_desc_pso.NumRenderTargets = 0;
        uav_desc_pso.DSVFormat = pso::DxgiFormat::UNKNOWN;
        uav_pso = device.create_graphics_pipeline_state(uav_desc_pso, &root_signature);
        CHECK(uav_pso != nullptr && uav_pso->diagnostics() == 0);

        pso::D3D12GraphicsPsoDesc null_ps_desc = uav_desc_pso;
        null_ps_desc.ps = 0;
        null_ps_uav_pso = device.create_graphics_pipeline_state(null_ps_desc, &root_signature);
        CHECK(null_ps_uav_pso != nullptr && null_ps_uav_pso->diagnostics() == 0);

        pso::D3D12GraphicsPsoDesc color_desc = uav_desc_pso;
        color_desc.ps = kColorPsId;
        color_desc.NumRenderTargets = 1;
        color_desc.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
        color_desc.DSVFormat = pso::DxgiFormat::D32_FLOAT;
        color_pso = device.create_graphics_pipeline_state(color_desc, &root_signature);
        CHECK(color_pso != nullptr && color_pso->diagnostics() == 0);
    }

    void bind_common(bridge::CommandListBridge& list, bridge::GraphicsPipelineState* pso_state) {
        d3d::DescriptorHeap* visible[] = {uav_heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetGraphicsRootSignature(&root_signature) == d3d::Status::Ok);
        list.SetPipelineState(pso_state);
        CHECK(list.SetGraphicsRootDescriptorTable(0, uav_heap->gpu_handle(0)) == d3d::Status::Ok);
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        const gpu::d3d12_xs::D3D12VertexBufferView vb{kVertexBuffer, 0, 144, 12};
        list.IASetVertexBuffers(0, 1, &vb);
        const gpu::d3d12_xs::D3D12IndexBufferView ib{kIndexBuffer, 0, 144, GpuIndexFormat::Uint16};
        list.IASetIndexBuffer(&ib);
    }
};

// 1. UAV-only draw (0 RTV, 0 DSV) with viewport (0,0,1280,720) succeeds, emits CreateTexture2 +
//    matching PSO color target (R8Unorm, write_mask=0, blend_enabled=0) + BeginRenderPass
//    (LoadOp::Clear, StoreOp::Discard) + DrawIndexed instead of dropping.
void test_uav_only_draw_emits_dummy_target_and_matches_pso() {
    UavDrawScene scene;
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.bind_common(list, scene.uav_pso.get());
    list.OMSetRenderTargets(0, nullptr, false, nullptr);
    const pso::D3D12Viewport vp{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
    list.RSSetViewports(1, &vp);
    list.DrawIndexedInstanced(36, 8, 0, 0, 0);
    list.Close();

    CHECK(list.stats().draws == 1);
    CHECK(list.stats().draws_skipped == 0);
    CHECK((list.state_diagnostics() & pso::StateDiag::DrawWithoutAttachments) == 0);
    CHECK((list.diagnostics() & bridge::BridgeDiag::DrawSkipped) == 0);

    const std::vector<Packet> packets = decode(enc);
    const auto textures = find_all(packets, GpuOpcode::CreateTexture2);
    const auto passes = find_all(packets, GpuOpcode::BeginRenderPass);
    const auto pipelines = find_all(packets, GpuOpcode::CreateRenderPipeline2);
    const auto draws = find_all(packets, GpuOpcode::DrawIndexed);

    CHECK(textures.size() == 1);
    CHECK(passes.size() == 1);
    CHECK(pipelines.size() == 1);
    CHECK(draws.size() == 1);

    if (!textures.empty() && !passes.empty() && !pipelines.empty() && !draws.empty()) {
        const auto tex = pod<GpuCreateTexture2Payload>(textures[0]);
        CHECK(tex.width == 1280);
        CHECK(tex.height == 720);
        CHECK(tex.depth_or_layers == 1);
        CHECK(tex.mip_levels == 1);
        CHECK(tex.sample_count == 1);
        CHECK(tex.usage_flags == GpuTextureUsage::RenderAttachment);
        CHECK(tex.dimension == static_cast<uint8_t>(GpuTextureDimension::Dim2D));
        CHECK(tex.format == static_cast<uint8_t>(uav::kDummyWgpuFormat));

        const auto rp = pod<GpuBeginRenderPassPayload>(passes[0]);
        CHECK(rp.color_count == 1);
        CHECK(rp.color[0].texture_id == tex.id);
        CHECK(rp.color[0].load_op == static_cast<uint8_t>(GpuLoadOp::Clear));
        CHECK(rp.color[0].store_op == static_cast<uint8_t>(GpuStoreOp::Discard));
        CHECK(rp.color[0].view.format == tex.format);
        CHECK(rp.color[0].view.dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
        CHECK(rp.color[0].view.base_mip_level == 0);
        CHECK(rp.color[0].view.mip_level_count == 1);
        CHECK(rp.color[0].view.base_array_layer == 0);
        CHECK(rp.color[0].view.array_layer_count == 1);
        CHECK(rp.depth_stencil.texture_id == 0);

        const auto pipe = pod<GpuCreateRenderPipeline2Payload>(pipelines[0]);
        CHECK(pipe.key.color_target_count == 1);
        CHECK(pipe.key.color_targets[0].format == tex.format);
        CHECK(pipe.key.color_targets[0].write_mask == 0);
        CHECK(pipe.key.color_targets[0].blend_enabled == 0);
        CHECK(pipe.key.depth_stencil.format == static_cast<uint8_t>(pso::WgpuTextureFormat::Undefined));

        const auto draw = pod<GpuDrawIndexedPayload>(draws[0]);
        CHECK(draw.index_count == 36);
        CHECK(draw.instance_count == 8);
    }
}

// 2. Non-zero viewport origin (x=100, y=50, w=200, h=150) creates dummy attachment >= 300x200
//    so viewport bounds strictly fit in WebGPU; also checks compute_extent edge cases.
void test_nonzero_viewport_origin_and_clamping() {
    UavDrawScene scene;
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.bind_common(list, scene.uav_pso.get());
    list.OMSetRenderTargets(0, nullptr, false, nullptr);
    const pso::D3D12Viewport vp{100.0f, 50.0f, 200.0f, 150.0f, 0.0f, 1.0f};
    list.RSSetViewports(1, &vp);
    list.DrawIndexedInstanced(36, 1, 0, 0, 0);
    list.Close();

    CHECK(list.stats().draws == 1);
    const std::vector<Packet> packets = decode(enc);
    const auto textures = find_all(packets, GpuOpcode::CreateTexture2);
    const auto viewports = find_all(packets, GpuOpcode::SetViewport);
    CHECK(textures.size() == 1);
    CHECK(!viewports.empty());
    if (!textures.empty() && !viewports.empty()) {
        const auto tex = pod<GpuCreateTexture2Payload>(textures[0]);
        const auto emitted_vp = pod<GpuSetViewportPayload>(viewports[0]);
        CHECK(tex.width == 300);
        CHECK(tex.height == 200);
        CHECK(emitted_vp.x == 100.0f && emitted_vp.y == 50.0f);
        CHECK(emitted_vp.width == 200.0f && emitted_vp.height == 150.0f);
        CHECK(emitted_vp.x + emitted_vp.width <= static_cast<float>(tex.width));
        CHECK(emitted_vp.y + emitted_vp.height <= static_cast<float>(tex.height));
    }

    // Pure extent computation edge cases.
    CHECK(uav::compute_extent(nullptr) == (uav::Extent{1280u, 720u}));
    const pso::D3D12Viewport zero_vp{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    CHECK(uav::compute_extent(&zero_vp) == (uav::Extent{1280u, 720u}));
    const pso::D3D12Viewport nan_vp{0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), 100.0f, 0.0f, 1.0f};
    CHECK(uav::compute_extent(&nan_vp) == (uav::Extent{1280u, 720u}));
    const pso::D3D12Viewport frac_vp{0.5f, 0.25f, 100.1f, 50.1f, 0.0f, 1.0f};
    CHECK(uav::compute_extent(&frac_vp) == (uav::Extent{101u, 51u}));
    const pso::D3D12Viewport neg_origin{-10.0f, -20.0f, 200.0f, 150.0f, 0.0f, 1.0f};
    CHECK(uav::compute_extent(&neg_origin) == (uav::Extent{200u, 150u}));
    const pso::D3D12Viewport huge_vp{0.0f, 0.0f, 8192.0f, 16384.0f, 0.0f, 1.0f};
    CHECK(uav::compute_extent(&huge_vp, 8192u) == (uav::Extent{4096u, 4096u}));
    CHECK(uav::compute_extent(&huge_vp, 2048u) == (uav::Extent{2048u, 2048u}));
}

// 3. Subsequent UAV-only draws with the same dimensions reuse cached dummy texture/view IDs
//    with zero per-draw texture allocation, both within a pass and across command lists.
void test_cached_dummy_target_reuse_zero_per_draw_alloc() {
    UavDrawScene scene;
    gpu::CommandEncoder enc1;
    bridge::CommandListBridge list1(scene.device, enc1);
    scene.bind_common(list1, scene.uav_pso.get());
    list1.OMSetRenderTargets(0, nullptr, false, nullptr);
    const pso::D3D12Viewport vp{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
    list1.RSSetViewports(1, &vp);

    // Three back-to-back 3D box/volume UAV draws: single pass, single texture.
    list1.DrawIndexedInstanced(36, 8, 0, 0, 0);
    list1.DrawIndexedInstanced(36, 1, 0, 0, 0);
    list1.DrawIndexedInstanced(42, 3, 0, 0, 0);
    // Re-calling OMSetRenderTargets(0, ...) and drawing again hits the cache without creating a texture.
    list1.OMSetRenderTargets(0, nullptr, false, nullptr);
    list1.DrawIndexedInstanced(36, 2, 0, 0, 0);
    list1.Close();

    CHECK(list1.stats().draws == 4);
    CHECK(list1.stats().draws_skipped == 0);
    const std::vector<Packet> p1 = decode(enc1);
    const auto tex1 = find_all(p1, GpuOpcode::CreateTexture2);
    const auto passes1 = find_all(p1, GpuOpcode::BeginRenderPass);
    const auto draws1 = find_all(p1, GpuOpcode::DrawIndexed);
    CHECK(tex1.size() == 1);
    CHECK(passes1.size() == 1);
    CHECK(draws1.size() == 4);
    const uint32_t cached_tex_id = tex1.empty() ? 0u : pod<GpuCreateTexture2Payload>(tex1[0]).id;

    // A second command list with the same viewport reuses the exact same cached dummy texture ID.
    gpu::CommandEncoder enc2;
    bridge::CommandListBridge list2(scene.device, enc2);
    scene.bind_common(list2, scene.uav_pso.get());
    list2.OMSetRenderTargets(0, nullptr, false, nullptr);
    list2.RSSetViewports(1, &vp);
    list2.DrawIndexedInstanced(36, 1, 0, 0, 0);
    list2.Close();

    CHECK(list2.stats().draws == 1);
    const std::vector<Packet> p2 = decode(enc2);
    CHECK(find_all(p2, GpuOpcode::CreateTexture2).empty());
    const auto passes2 = find_all(p2, GpuOpcode::BeginRenderPass);
    CHECK(passes2.size() == 1);
    if (!passes2.empty()) {
        const auto rp2 = pod<GpuBeginRenderPassPayload>(passes2[0]);
        CHECK(rp2.color_count == 1);
        CHECK(rp2.color[0].texture_id == cached_tex_id);
        CHECK(rp2.color[0].load_op == static_cast<uint8_t>(GpuLoadOp::Clear));
        CHECK(rp2.color[0].store_op == static_cast<uint8_t>(GpuStoreOp::Discard));
    }

    const uav::CacheStats st = scene.device.uav_dummy_target_stats();
    CHECK(st.misses == 1);
    CHECK(st.hits >= 2);
    CHECK(st.live == 1);
}

// 4. Binding real RTV/DSV afterward uses the real targets and never leaks the dummy attachment;
//    switching to a color-writing PSO without real RTVs does not silently reuse the dummy target.
void test_transition_to_real_rtv_dsv_no_leak() {
    UavDrawScene scene;
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.bind_common(list, scene.uav_pso.get());
    const pso::D3D12Viewport vp{0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f};
    list.RSSetViewports(1, &vp);

    // Draw 1: UAV-only draw (0 RTV, 0 DSV).
    list.OMSetRenderTargets(0, nullptr, false, nullptr);
    list.DrawIndexedInstanced(36, 8, 0, 0, 0);

    // Draw 2: Switch to real RTV + DSV and color PSO.
    const d3d::CpuDescriptorHandle real_rtv = scene.rtv_heap->cpu_handle(0);
    const d3d::CpuDescriptorHandle real_dsv = scene.dsv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &real_rtv, false, &real_dsv);
    list.SetPipelineState(scene.color_pso.get());
    list.DrawIndexedInstanced(3, 1, 0, 0, 0);

    // Draw 3: Unbind targets again and draw UAV-only; must reuse cached dummy texture.
    list.OMSetRenderTargets(0, nullptr, false, nullptr);
    list.SetPipelineState(scene.uav_pso.get());
    list.DrawIndexedInstanced(36, 1, 0, 0, 0);

    // Draw 4: Switch to color PSO without binding RTVs -> must drop with DrawWithoutAttachments.
    list.SetPipelineState(scene.color_pso.get());
    list.DrawIndexedInstanced(3, 1, 0, 0, 0);
    list.Close();

    CHECK(list.stats().draws == 3);
    CHECK(list.stats().draws_skipped == 1);
    CHECK((list.state_diagnostics() & pso::StateDiag::DrawWithoutAttachments) != 0);

    const std::vector<Packet> packets = decode(enc);
    const auto textures = find_all(packets, GpuOpcode::CreateTexture2);
    const auto passes = find_all(packets, GpuOpcode::BeginRenderPass);
    CHECK(textures.size() == 1);
    CHECK(passes.size() == 3);
    if (textures.size() == 1 && passes.size() == 3) {
        const uint32_t dummy_id = pod<GpuCreateTexture2Payload>(textures[0]).id;

        const auto rp0 = pod<GpuBeginRenderPassPayload>(passes[0]);
        CHECK(rp0.color_count == 1 && rp0.color[0].texture_id == dummy_id);
        CHECK(rp0.color[0].load_op == static_cast<uint8_t>(GpuLoadOp::Clear));
        CHECK(rp0.color[0].store_op == static_cast<uint8_t>(GpuStoreOp::Discard));

        const auto rp1 = pod<GpuBeginRenderPassPayload>(passes[1]);
        CHECK(rp1.color_count == 1 && rp1.color[0].texture_id == UavDrawScene::kRealRtv);
        CHECK(rp1.color[0].texture_id != dummy_id);
        CHECK(rp1.color[0].load_op == static_cast<uint8_t>(GpuLoadOp::Load));
        CHECK(rp1.color[0].store_op == static_cast<uint8_t>(GpuStoreOp::Store));
        CHECK(rp1.depth_stencil.texture_id == UavDrawScene::kRealDsv);

        const auto rp2 = pod<GpuBeginRenderPassPayload>(passes[2]);
        CHECK(rp2.color_count == 1 && rp2.color[0].texture_id == dummy_id);
        CHECK(rp2.depth_stencil.texture_id == 0);
    }
}

// 5. Bounded LRU eviction & reset cleanly retire views, defer DestroyResource, and reallocate fresh IDs.
void test_bounded_lru_eviction_and_reset() {
    UavDrawScene scene(/*max_uav_targets=*/2);
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.bind_common(list, scene.uav_pso.get());
    list.OMSetRenderTargets(0, nullptr, false, nullptr);

    const pso::D3D12Viewport vp_a{0.0f, 0.0f, 100.0f, 100.0f, 0.0f, 1.0f};
    const pso::D3D12Viewport vp_b{0.0f, 0.0f, 200.0f, 200.0f, 0.0f, 1.0f};
    const pso::D3D12Viewport vp_c{0.0f, 0.0f, 300.0f, 300.0f, 0.0f, 1.0f};

    list.RSSetViewports(1, &vp_a);
    list.DrawIndexedInstanced(36, 1, 0, 0, 0);  // creates A
    list.RSSetViewports(1, &vp_b);
    list.DrawIndexedInstanced(36, 1, 0, 0, 0);  // creates B
    list.RSSetViewports(1, &vp_a);
    list.DrawIndexedInstanced(36, 1, 0, 0, 0);  // hits A -> B is now LRU
    list.RSSetViewports(1, &vp_c);
    list.DrawIndexedInstanced(36, 1, 0, 0, 0);  // creates C, evicts B
    list.Close();

    const uav::CacheStats st_evict = scene.device.uav_dummy_target_stats();
    CHECK(st_evict.live == 2);
    CHECK(st_evict.misses == 3);
    CHECK(st_evict.hits == 1);
    CHECK(st_evict.evictions == 1);

    const std::vector<Packet> p_before = decode(enc);
    const auto created = find_all(p_before, GpuOpcode::CreateTexture2);
    CHECK(created.size() == 3);
    const uint32_t id_a = created.size() > 0 ? pod<GpuCreateTexture2Payload>(created[0]).id : 0u;
    const uint32_t id_b = created.size() > 1 ? pod<GpuCreateTexture2Payload>(created[1]).id : 0u;
    const uint32_t id_c = created.size() > 2 ? pod<GpuCreateTexture2Payload>(created[2]).id : 0u;
    CHECK(id_a != 0 && id_b != 0 && id_c != 0);

    // Evicted B should be queued for deferred destroy and emitted on flush_deferred_destroys.
    gpu::CommandEncoder flush_enc;
    const size_t flushed1 = scene.device.flush_deferred_destroys(flush_enc);
    CHECK(flushed1 >= 1);
    const auto destroys1 = find_all(decode(flush_enc), GpuOpcode::DestroyResource);
    bool destroyed_b = false;
    for (const Packet& pk : destroys1) {
        if (pod<GpuDestroyResourcePayload>(pk).id == id_b) {
            destroyed_b = true;
        }
    }
    CHECK(destroyed_b);

    // Reset clears remaining entries (A and C) and bumps cache epoch.
    const uint64_t epoch_before = scene.device.uav_dummy_target_epoch();
    scene.device.reset_uav_dummy_targets();
    CHECK(scene.device.uav_dummy_target_epoch() > epoch_before);
    const uav::CacheStats st_reset = scene.device.uav_dummy_target_stats();
    CHECK(st_reset.live == 0);
    CHECK(st_reset.resets == 1);

    gpu::CommandEncoder flush_enc2;
    scene.device.flush_deferred_destroys(flush_enc2);
    bool destroyed_a = false;
    bool destroyed_c = false;
    for (const Packet& pk : find_all(decode(flush_enc2), GpuOpcode::DestroyResource)) {
        const uint32_t id = pod<GpuDestroyResourcePayload>(pk).id;
        if (id == id_a) destroyed_a = true;
        if (id == id_c) destroyed_c = true;
    }
    CHECK(destroyed_a && destroyed_c);

    // Next draw with vp_a allocates a fresh texture ID (never reuses destroyed id_a).
    gpu::CommandEncoder enc_after;
    bridge::CommandListBridge list_after(scene.device, enc_after);
    scene.bind_common(list_after, scene.uav_pso.get());
    list_after.OMSetRenderTargets(0, nullptr, false, nullptr);
    list_after.RSSetViewports(1, &vp_a);
    list_after.DrawIndexedInstanced(36, 1, 0, 0, 0);
    list_after.Close();

    CHECK(list_after.stats().draws == 1);
    const auto created_after = find_all(decode(enc_after), GpuOpcode::CreateTexture2);
    CHECK(created_after.size() == 1);
    if (!created_after.empty()) {
        const uint32_t id_a2 = pod<GpuCreateTexture2Payload>(created_after[0]).id;
        CHECK(id_a2 != id_a && id_a2 != id_b && id_a2 != id_c);
    }
}

// 6. Null pixel shader UAV-only draw (ps == 0, NumRenderTargets == 0) succeeds with R8Unorm write_mask=0.
void test_null_pixel_shader_uav_draw() {
    UavDrawScene scene;
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.bind_common(list, scene.null_ps_uav_pso.get());
    list.OMSetRenderTargets(0, nullptr, false, nullptr);
    const pso::D3D12Viewport vp{0.0f, 0.0f, 640.0f, 360.0f, 0.0f, 1.0f};
    list.RSSetViewports(1, &vp);
    list.DrawIndexedInstanced(36, 1, 0, 0, 0);
    list.Close();

    CHECK(list.stats().draws == 1);
    CHECK(list.stats().draws_skipped == 0);
    const std::vector<Packet> packets = decode(enc);
    const auto pipelines = find_all(packets, GpuOpcode::CreateRenderPipeline2);
    CHECK(pipelines.size() == 1);
    if (!pipelines.empty()) {
        const auto pipe = pod<GpuCreateRenderPipeline2Payload>(pipelines[0]);
        CHECK(pipe.fs_module_id == 0);
        CHECK(pipe.key.color_target_count == 1);
        CHECK(pipe.key.color_targets[0].format == static_cast<uint8_t>(uav::kDummyWgpuFormat));
        CHECK(pipe.key.color_targets[0].write_mask == 0);
        CHECK(pipe.key.color_targets[0].blend_enabled == 0);
    }
}

}  // namespace

int main() {
    test_uav_only_draw_emits_dummy_target_and_matches_pso();
    test_nonzero_viewport_origin_and_clamping();
    test_cached_dummy_target_reuse_zero_per_draw_alloc();
    test_transition_to_real_rtv_dsv_no_leak();
    test_bounded_lru_eviction_and_reset();
    test_null_pixel_shader_uav_draw();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s) in test_draw_without_attachments\n", g_failures);
        return 1;
    }
    std::printf("test_draw_without_attachments: all checks passed\n");
    return 0;
}

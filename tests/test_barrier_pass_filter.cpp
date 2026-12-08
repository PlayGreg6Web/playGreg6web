// Unit tests for Track B1 (#2419): attachment/pass-resource-aware ResourceBarrier filtering
// (`gpu/barrier_pass_filter.h`) and coalesced `CommandListStateTracker::flush_pending_clears`.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/barrier_pass_filter.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6;
namespace bf = playgta6::gpu::barrier_filter;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;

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
        if (off + h.payload_bytes > enc.size()) {
            break;
        }
        out.push_back({static_cast<GpuOpcode>(h.opcode), {enc.data() + off, enc.data() + off + h.payload_bytes}});
        off += h.payload_bytes;
    }
    return out;
}

uint32_t count_op(const std::vector<Packet>& pkts, GpuOpcode op) {
    uint32_t n = 0;
    for (const Packet& p : pkts) {
        if (p.opcode == op) {
            ++n;
        }
    }
    return n;
}

template <typename T>
T pod(const Packet& p) {
    T v{};
    if (p.payload.size() >= sizeof(T)) {
        std::memcpy(&v, p.payload.data(), sizeof(T));
    }
    return v;
}

pso::RenderTargetViewInfo make_rtv(uint32_t view_id,
                                   uint32_t w = 256,
                                   uint32_t h = 256,
                                   pso::DxgiFormat fmt = pso::DxgiFormat::R8G8B8A8_UNORM,
                                   uint32_t samples = 1,
                                   uint32_t resource_id = 0) {
    pso::RenderTargetViewInfo r{};
    r.view_id = view_id;
    r.format = fmt;
    r.width = w;
    r.height = h;
    r.sample_count = samples;
    r.resource_id = resource_id;
    return r;
}

pso::DepthStencilViewInfo make_dsv(uint32_t view_id,
                                   uint32_t w = 256,
                                   uint32_t h = 256,
                                   pso::DxgiFormat fmt = pso::DxgiFormat::D32_FLOAT,
                                   uint32_t samples = 1,
                                   uint32_t resource_id = 0) {
    pso::DepthStencilViewInfo d{};
    d.view_id = view_id;
    d.format = fmt;
    d.width = w;
    d.height = h;
    d.sample_count = samples;
    d.flags = 0;
    d.resource_id = resource_id;
    return d;
}

void test_analyze_barriers_matrix() {
    bf::ActivePassResources active;
    active.add_attachment(10);
    active.add_attachment(11);
    active.add_bound_texture_or_uav(20);
    active.add_bound_ro_buffer(30);

    // Explicit flush (0, nullptr) always flushes all clears and ends an open pass.
    {
        const bf::BarrierAction a = bf::analyze_barriers(0, nullptr, /*pass_open=*/true, active);
        CHECK(a.flush_all_clears && a.end_render_pass);
        const bf::BarrierAction b = bf::analyze_barriers(0, nullptr, /*pass_open=*/false, active);
        CHECK(b.flush_all_clears && !b.end_render_pass);
    }

    // BEGIN_ONLY split barrier on an active attachment is NOT a sync point yet.
    {
        const d3d::ResourceBarrier b = d3d::ResourceBarrier::transition(
            10, d3d::ResourceStates::RenderTarget, d3d::ResourceStates::PixelShaderResource,
            d3d::kAllSubresources, d3d::ResourceBarrierFlags::BeginOnly);
        const bf::BarrierAction a = bf::analyze_barriers(1, &b, /*pass_open=*/true, active);
        CHECK(!a.flush_all_clears && !a.end_render_pass && !a.has_specific_clear_ids());
    }

    // END_ONLY split barrier on an active attachment ends the pass and records its clear id.
    {
        const d3d::ResourceBarrier b = d3d::ResourceBarrier::transition(
            10, d3d::ResourceStates::RenderTarget, d3d::ResourceStates::PixelShaderResource,
            d3d::kAllSubresources, d3d::ResourceBarrierFlags::EndOnly);
        const bf::BarrierAction a = bf::analyze_barriers(1, &b, /*pass_open=*/true, active);
        CHECK(!a.flush_all_clears && a.end_render_pass && a.matches_clear_id(10));
    }

    // Global UAV barrier (resource_id == 0) -> full flush + end pass.
    {
        const d3d::ResourceBarrier b = d3d::ResourceBarrier::uav(0);
        const bf::BarrierAction a = bf::analyze_barriers(1, &b, /*pass_open=*/true, active);
        CHECK(a.flush_all_clears && a.end_render_pass);
    }

    // Wildcard Aliasing barrier (before == 0 or after == 0) -> full flush + end pass.
    {
        const d3d::ResourceBarrier b0 = d3d::ResourceBarrier::aliasing(0, 0);
        const d3d::ResourceBarrier b1 = d3d::ResourceBarrier::aliasing(0, 99);
        const d3d::ResourceBarrier b2 = d3d::ResourceBarrier::aliasing(99, 0);
        CHECK(bf::analyze_barriers(1, &b0, true, active).flush_all_clears);
        CHECK(bf::analyze_barriers(1, &b1, true, active).end_render_pass);
        CHECK(bf::analyze_barriers(1, &b2, true, active).flush_all_clears);
    }

    // Scoped Aliasing on unrelated resources -> does NOT end open pass, records both clear ids.
    {
        const d3d::ResourceBarrier b = d3d::ResourceBarrier::aliasing(70, 71);
        const bf::BarrierAction a = bf::analyze_barriers(1, &b, /*pass_open=*/true, active);
        CHECK(!a.flush_all_clears && !a.end_render_pass && a.matches_clear_id(70) && a.matches_clear_id(71));
    }

    // Unrelated buffer/texture transition -> does NOT end open pass, only checks pending clears for that id.
    {
        const d3d::ResourceBarrier b = d3d::ResourceBarrier::transition(
            99, d3d::ResourceStates::CopyDest, d3d::ResourceStates::NonPixelShaderResource);
        const bf::BarrierAction a = bf::analyze_barriers(1, &b, /*pass_open=*/true, active);
        CHECK(!a.flush_all_clears && !a.end_render_pass && a.matches_clear_id(99) && !a.matches_clear_id(10));
    }

    // Bound SRV texture / UAV buffer transition -> ends open pass.
    {
        const d3d::ResourceBarrier b = d3d::ResourceBarrier::transition(
            20, d3d::ResourceStates::PixelShaderResource, d3d::ResourceStates::UnorderedAccess);
        const bf::BarrierAction a = bf::analyze_barriers(1, &b, /*pass_open=*/true, active);
        CHECK(!a.flush_all_clears && a.end_render_pass && a.matches_clear_id(20));
    }

    // Bound RO buffer (VB/IB/CBV/SRV): read->read stays in pass; read->write ends pass.
    {
        const d3d::ResourceBarrier ro_to_ro = d3d::ResourceBarrier::transition(
            30, d3d::ResourceStates::VertexAndConstantBuffer, d3d::ResourceStates::NonPixelShaderResource);
        CHECK(!bf::analyze_barriers(1, &ro_to_ro, true, active).end_render_pass);

        const d3d::ResourceBarrier ro_to_uav = d3d::ResourceBarrier::transition(
            30, d3d::ResourceStates::VertexAndConstantBuffer, d3d::ResourceStates::UnorderedAccess);
        CHECK(bf::analyze_barriers(1, &ro_to_uav, true, active).end_render_pass);
    }

    // Dynamic descriptor heap active -> conservatively ends open pass on any non-BeginOnly barrier.
    {
        bf::ActivePassResources dyn = active;
        dyn.note_dyn_heap();
        const d3d::ResourceBarrier b = d3d::ResourceBarrier::transition(
            99, d3d::ResourceStates::CopyDest, d3d::ResourceStates::PixelShaderResource);
        CHECK(bf::analyze_barriers(1, &b, true, dyn).end_render_pass);
    }

    // Overflow (>32 inline entries) still tracks and matches accurately.
    {
        bf::ActivePassResources big;
        std::vector<d3d::ResourceBarrier> bs;
        for (uint32_t i = 1; i <= 40; ++i) {
            big.add_bound_texture_or_uav(1000u + i);
            bs.push_back(d3d::ResourceBarrier::transition(
                2000u + i, d3d::ResourceStates::CopyDest, d3d::ResourceStates::PixelShaderResource));
        }
        const bf::BarrierAction a = bf::analyze_barriers(static_cast<uint32_t>(bs.size()), bs.data(), true, big);
        CHECK(!a.end_render_pass && a.matches_clear_id(2001u) && a.matches_clear_id(2040u));

        const d3d::ResourceBarrier hit = d3d::ResourceBarrier::transition(
            1040u, d3d::ResourceStates::PixelShaderResource, d3d::ResourceStates::RenderTarget);
        CHECK(bf::analyze_barriers(1, &hit, true, big).end_render_pass);
    }
}

void test_coalesced_flush_pending_clears() {
    const float c0[4] = {0.1f, 0.2f, 0.3f, 1.0f};
    const float c1[4] = {0.4f, 0.5f, 0.6f, 1.0f};

    // 1. Four compatible 256x256 RGBA8 RTVs + one 256x256 D32F DSV coalesce into ONE clear-only pass.
    {
        pso::CommandListStateTracker t;
        for (uint32_t i = 1; i <= 4; ++i) {
            t.ClearRenderTargetView(make_rtv(i, 256, 256, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 100 + i), c0);
        }
        t.ClearDepthStencilView(make_dsv(5, 256, 256, pso::DxgiFormat::D32_FLOAT, 1, 105),
                                pso::D3D12ClearFlags::Depth, 0.5f, 0);
        t.flush_pending_clears();
        CHECK(t.stats().clear_only_passes == 1);
        CHECK(t.stats().clears_folded == 5);
        CHECK(t.passes().size() == 1);
        if (!t.passes().empty()) {
            CHECK(t.passes()[0].color_count == 4);
            CHECK(t.passes()[0].has_depth_stencil && t.passes()[0].depth_stencil.view_id == 5);
        }
    }

    // 2. maxColorAttachmentBytesPerSample (32B core limit): 3x RGBA32F (16B each) -> 2 passes (2 + 1).
    {
        pso::CommandListStateTracker t;
        for (uint32_t i = 1; i <= 3; ++i) {
            t.ClearRenderTargetView(make_rtv(i, 128, 128, pso::DxgiFormat::R32G32B32A32_FLOAT, 1, 200 + i), c1);
        }
        t.flush_pending_clears();
        CHECK(t.stats().clear_only_passes == 2);
        CHECK(t.passes().size() == 2);
        if (t.passes().size() == 2) {
            CHECK(t.passes()[0].color_count == 2);
            CHECK(t.passes()[1].color_count == 1);
        }
    }

    // 3. Distinct underlying textures required: two views of the SAME resource_id never coalesce.
    {
        pso::CommandListStateTracker t;
        t.ClearRenderTargetView(make_rtv(10, 128, 128, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 500), c0);
        t.ClearRenderTargetView(make_rtv(11, 128, 128, pso::DxgiFormat::R8G8B8A8_UNORM_SRGB, 1, 500), c1);
        t.flush_pending_clears();
        CHECK(t.stats().clear_only_passes == 2);
    }

    // 4. Size / sample count mismatch splits passes; matching ones still coalesce.
    {
        pso::CommandListStateTracker t;
        t.ClearRenderTargetView(make_rtv(1, 256, 256, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 1), c0);
        t.ClearRenderTargetView(make_rtv(2, 128, 128, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 2), c0);
        t.ClearRenderTargetView(make_rtv(3, 256, 256, pso::DxgiFormat::R8G8B8A8_UNORM, 4, 3), c0);
        t.ClearRenderTargetView(make_rtv(4, 256, 256, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 4), c1);
        t.flush_pending_clears();
        CHECK(t.stats().clear_only_passes == 3);
        CHECK(t.passes().size() == 3 && t.passes()[0].color_count == 2);
    }

    // 5. Selective flush_pending_clears_matching flushes only matching clears without ending an open pass on miss.
    {
        pso::CommandListStateTracker t;
        const pso::RenderTargetViewInfo rt_open = make_rtv(1, 128, 128, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 10);
        const pso::RenderTargetViewInfo rt_p1 = make_rtv(2, 128, 128, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 20);
        const pso::RenderTargetViewInfo rt_p2 = make_rtv(3, 128, 128, pso::DxgiFormat::R8G8B8A8_UNORM, 1, 30);
        t.set_render_targets(std::span<const pso::RenderTargetViewInfo>(&rt_open, 1), nullptr);
        const pso::D3D12Viewport vp{0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
        const pso::D3D12Rect sc{0, 0, 128, 128};
        t.RSSetViewports(1, &vp);
        t.RSSetScissorRects(1, &sc);
        CHECK(t.prepare_draw(nullptr));
        t.ClearRenderTargetView(rt_p1, c0);
        t.ClearRenderTargetView(rt_p2, c1);
        CHECK(t.in_render_pass());

        // Non-matching predicate: leaves open pass untouched and both clears pending.
        uint32_t want = 99;
        t.flush_pending_clears_matching(
            [](uint32_t, uint32_t res_id, void* ctx) { return res_id == *static_cast<uint32_t*>(ctx); }, &want);
        CHECK(t.in_render_pass() && t.stats().clear_only_passes == 0);

        // Matching rt_p1 (resource 20): flushes ONLY rt_p1; rt_p2 remains pending and folds into next draw!
        want = 20;
        t.flush_pending_clears_matching(
            [](uint32_t, uint32_t res_id, void* ctx) { return res_id == *static_cast<uint32_t*>(ctx); }, &want);
        CHECK(!t.in_render_pass() && t.stats().clear_only_passes == 1);
        t.set_render_targets(std::span<const pso::RenderTargetViewInfo>(&rt_p2, 1), nullptr);
        CHECK(t.prepare_draw(nullptr));
        CHECK(t.passes().back().color[0].view_id == 3 &&
              t.passes().back().color[0].load_op == pso::WgpuLoadOp::Clear);
    }
}

void test_bridge_resource_barrier_integration() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 1000;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&next_id]() { return next_id++; };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::DescriptorHeap* srv_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::Rtv, 4, d3d::DescriptorHeapFlags::None}, &rtv_heap) ==
          d3d::Status::Ok);
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 4, d3d::DescriptorHeapFlags::ShaderVisible},
                            &srv_heap) == d3d::Status::Ok);

    constexpr uint32_t kRt0 = 100, kRt1 = 101, kRt2 = 102, kSrvTex = 103, kOtherBuf = 200;
    bridge::TextureInfo rt_info{};
    rt_info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
    rt_info.width = 64;
    rt_info.height = 64;
    rt_info.render_target = true;
    for (uint32_t id : {kRt0, kRt1, kRt2}) {
        device.register_texture(id, rt_info);
    }
    bridge::TextureInfo srv_info{};
    srv_info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
    srv_info.width = 64;
    srv_info.height = 64;
    device.register_texture(kSrvTex, srv_info);
    device.register_buffer(kOtherBuf, 0x100000ull, 4096u);

    d3d::ViewDesc rtv_d{};
    rtv_d.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
    rtv_d.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_render_target_view(kRt0, &rtv_d, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kRt1, &rtv_d, rtv_heap->cpu_handle(1)) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kRt2, &rtv_d, rtv_heap->cpu_handle(2)) == d3d::Status::Ok);

    d3d::ViewDesc srv_d{};
    srv_d.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
    srv_d.dimension = d3d::ViewDimension::Texture2D;
    srv_d.mip_levels = 1;
    CHECK(heaps.create_shader_resource_view(kSrvTex, &srv_d, srv_heap->cpu_handle(0)) == d3d::Status::Ok);

    constexpr uint64_t kVs = 0x101, kPs = 0x102;
    device.register_shader_module(kVs, 1);
    device.register_shader_module(kPs, 2);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 1;
    tbl.ranges.push_back(range);
    rsd.parameters.push_back(tbl);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc layout{};
    bridge::GroupLayoutDesc grp{};
    GpuBindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = GpuShaderStageBits::Fragment;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
    le.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
    le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    d3d::ShaderBinding join{};
    join.binding = 0;
    join.register_class = d3d::DescriptorRangeType::Srv;
    join.shader_register = 0;
    grp.bindings.push_back({le, join});
    layout.groups.push_back(grp);
    device.register_pipeline_layout(kVs, kPs, layout);

    pso::D3D12GraphicsPsoDesc pso_d{};
    pso_d.vs = kVs;
    pso_d.ps = kPs;
    pso_d.NumRenderTargets = 1;
    pso_d.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    auto gfx_pso = device.create_graphics_pipeline_state(pso_d, &rs);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* vis[] = {srv_heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.SetPipelineState(gfx_pso.get());
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const pso::D3D12Viewport vp{0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
    const pso::D3D12Rect sc{0, 0, 64, 64};
    list.RSSetViewports(1, &vp);
    list.RSSetScissorRects(1, &sc);

    const d3d::CpuDescriptorHandle h0 = rtv_heap->cpu_handle(0);
    const d3d::CpuDescriptorHandle h1 = rtv_heap->cpu_handle(1);
    const d3d::CpuDescriptorHandle h2 = rtv_heap->cpu_handle(2);
    const float col[4] = {0.2f, 0.4f, 0.6f, 1.0f};

    // Draw 1 on kRt0 (sampling kSrvTex), queue pending clears on kRt1 & kRt2.
    list.OMSetRenderTargets(1, &h0, false, nullptr);
    list.DrawInstanced(3, 1, 0, 0);
    list.ClearRenderTargetView(h1, col);
    list.ClearRenderTargetView(h2, col);

    // Unrelated buffer transition + BeginOnly on kRt0 must NOT split the open pass or flush kRt1/kRt2.
    const d3d::ResourceBarrier unrelated_and_begin[2] = {
        d3d::ResourceBarrier::transition(kOtherBuf, d3d::ResourceStates::CopyDest,
                                         d3d::ResourceStates::NonPixelShaderResource),
        d3d::ResourceBarrier::transition(kRt0, d3d::ResourceStates::RenderTarget,
                                         d3d::ResourceStates::PixelShaderResource, d3d::kAllSubresources,
                                         d3d::ResourceBarrierFlags::BeginOnly),
    };
    list.ResourceBarrier(2, unrelated_and_begin);
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(count_op(decode(enc), GpuOpcode::BeginRenderPass) == 1);

    // Transition on active SRV texture kSrvTex MUST end the open render pass (WebGPU usage scope).
    const d3d::ResourceBarrier srv_b = d3d::ResourceBarrier::transition(
        kSrvTex, d3d::ResourceStates::PixelShaderResource, d3d::ResourceStates::RenderTarget);
    list.ResourceBarrier(1, &srv_b);
    CHECK(count_op(decode(enc), GpuOpcode::EndRenderPass) == 1);

    // Barrier on kRt1 flushes ONLY kRt1's pending clear; kRt2 stays pending and folds into its draw!
    const d3d::ResourceBarrier rt1_b = d3d::ResourceBarrier::transition(
        kRt1, d3d::ResourceStates::RenderTarget, d3d::ResourceStates::PixelShaderResource);
    list.ResourceBarrier(1, &rt1_b);
    CHECK(list.tracker_stats().clear_only_passes == 1);

    const size_t before_rt2 = enc.size();
    list.OMSetRenderTargets(1, &h2, false, nullptr);
    list.DrawInstanced(3, 1, 0, 0);
    list.Close();
    const std::vector<Packet> rt2_pkts = decode(enc, before_rt2);
    CHECK(!rt2_pkts.empty() && rt2_pkts[0].opcode == GpuOpcode::BeginRenderPass);
    if (!rt2_pkts.empty()) {
        const auto bp = pod<GpuBeginRenderPassPayload>(rt2_pkts[0]);
        CHECK(bp.color[0].texture_id == kRt2 && bp.color[0].load_op == static_cast<uint8_t>(GpuLoadOp::Clear));
    }
    CHECK(list.tracker_stats().clear_only_passes == 1);
}

}  // namespace

int main() {
    test_analyze_barriers_matrix();
    test_coalesced_flush_pending_clears();
    test_bridge_resource_barrier_integration();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_barrier_pass_filter: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_barrier_pass_filter: OK\n");
    return 0;
}

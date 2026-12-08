#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/pso_cache.h"
#include "gpu/small_texture_pool.h"
#include "gpu/state_bridge.h"
#include "gpu/storage_texture_census.h"
#include "gpu/texture_budget.h"
#include "guest/com_bridge.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_bridge_object_lifetime.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace pso = playgta6::gpu::pso;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode_stream(const uint8_t* data, size_t n) {
    std::vector<Packet> out;
    size_t off = 0;
    while (off + sizeof(GpuPacketHeader) <= n) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, data + off, sizeof(hdr));
        off += sizeof(hdr);
        if (off + hdr.payload_bytes > n) {
            break;
        }
        Packet pk;
        pk.opcode = static_cast<GpuOpcode>(hdr.opcode);
        pk.payload.assign(data + off, data + off + hdr.payload_bytes);
        out.push_back(std::move(pk));
        off += hdr.payload_bytes;
    }
    return out;
}

std::vector<Packet> decode_encoder(const gpu::CommandEncoder& enc) {
    return decode_stream(enc.data(), enc.size());
}

template <typename T>
T pod(const Packet& pk) {
    T v{};
    if (pk.payload.size() >= sizeof(T)) {
        std::memcpy(&v, pk.payload.data(), sizeof(T));
    }
    return v;
}

d3d::RootSignature make_cbv_root_signature() {
    d3d::RootSignatureDesc desc;
    d3d::RootParameterDesc p{};
    p.parameter_type = d3d::RootParameterType::Cbv;
    p.shader_visibility = d3d::ShaderVisibility::All;
    p.shader_register = 0;
    p.register_space = 0;
    desc.parameters.push_back(p);
    d3d::RootSignature sig;
    CHECK(d3d::RootSignature::build(desc, &sig).ok());
    return sig;
}

bridge::PipelineLayoutDesc make_cbv_layout_desc(uint64_t group_content_id, uint64_t layout_content_id) {
    bridge::PipelineLayoutDesc layout{};
    layout.content_id = layout_content_id;
    bridge::GroupLayoutDesc g{};
    g.content_id = group_content_id;
    bridge::LayoutBinding b{};
    b.entry.binding = 0;
    b.entry.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
    b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    b.join.register_class = d3d::DescriptorRangeType::Cbv;
    b.join.shader_register = 0;
    b.join.register_space = 0;
    g.bindings.push_back(b);
    layout.groups.push_back(std::move(g));
    return layout;
}

// =================================================================================================
// Test 1: Prewarm BGL/PL emitted via emit_device_object so a title thread emitting CreateBindGroup2
//         ahead of prewarm's submit(enc) still materializes CreateBindGroupLayout first, with zero
//         duplicate CreateBindGroupLayout when prewarm later submits CreateRenderPipeline2.
// =================================================================================================
void test_prewarm_bgl_materializes_before_title_bind_group() {
    gpu::pipeline_prewarm().reset();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.sink = [&stream](const uint8_t* data, size_t size) { stream.insert(stream.end(), data, data + size); };
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);

        bridge::StateBridgeDevice& sb = device->state_bridge();
        sb.set_prewarm_sync(true);

        constexpr uint64_t kVsHash = 0xAA01ull;
        constexpr uint64_t kFsHash = 0xAA02ull;
        constexpr uint32_t kVsMod = 7001u;
        constexpr uint32_t kFsMod = 7002u;
        constexpr uint32_t kRtId = 7100u;
        constexpr uint32_t kCbId = 7200u;
        constexpr uint64_t kCbVa = 0x400000ull;

        sb.register_shader_module(kVsHash, kVsMod);
        sb.register_shader_module(kFsHash, kFsMod);
        sb.register_buffer(kCbId, kCbVa, 256u);
        bridge::TextureInfo rt_info{};
        rt_info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
        rt_info.width = 64;
        rt_info.height = 64;
        rt_info.render_target = true;
        sb.register_texture(kRtId, rt_info);

        d3d::DescriptorHeapDesc rtv_heap_desc{};
        rtv_heap_desc.type = d3d::DescriptorHeapType::Rtv;
        rtv_heap_desc.num_descriptors = 4;
        d3d::DescriptorHeap* rtv_heap = nullptr;
        CHECK(device->heaps().create_heap(rtv_heap_desc, &rtv_heap) == d3d::Status::Ok && rtv_heap != nullptr);
        const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
        CHECK(device->heaps().create_render_target_view(kRtId, nullptr, rtv0) == d3d::Status::Ok);

        // Build a prewarm pipeline descriptor that uses group_content_id=0x1111, layout_content_id=0x2222.
        gpu::PrewarmPipelineDesc desc{};
        desc.kind = gpu::kPrewarmKindGraphics;
        desc.pack_key0 = 0x9001ull;
        desc.pack_key1 = 0x9002ull;
        desc.has_layout = true;
        desc.layout = make_cbv_layout_desc(0x1111ull, 0x2222ull);
        desc.graphics.vs_shader = kVsHash;
        desc.graphics.ps_shader = kFsHash;
        desc.graphics.color_target_count = 1;
        desc.graphics.color_targets[0].format = pso::WgpuTextureFormat::Rgba8Unorm;

        // Capture prewarm's encoder WITHOUT submitting it to `device` yet, simulating prewarm being
        // preempted right after ensure_layout_emitted_impl() and before submit(enc)!
        std::vector<uint8_t> held_prewarm_bytes;
        const auto res = sb.prewarm_pipeline(desc, kVsMod, kFsMod, 1u, [&](gpu::CommandEncoder& enc) {
            held_prewarm_bytes.assign(enc.data(), enc.data() + enc.size());
        });
        CHECK(res == bridge::PrewarmPipelineResult::Built);
        CHECK(!held_prewarm_bytes.empty());

        // Prewarm's local encoder must contain CreateRenderPipeline2, while CreateBindGroupLayout &
        // CreatePipelineLayout were routed into Device::deferred_device_objects_ via emit_device_object!
        const std::vector<Packet> prewarm_raw = decode_stream(held_prewarm_bytes.data(), held_prewarm_bytes.size());
        uint32_t prewarm_pl_id = 0;
        uint32_t prewarm_pso_id = 0;
        size_t raw_bgl_count = 0;
        size_t raw_pl_count = 0;
        for (const Packet& pk : prewarm_raw) {
            if (pk.opcode == GpuOpcode::CreateBindGroupLayout) ++raw_bgl_count;
            if (pk.opcode == GpuOpcode::CreatePipelineLayout) ++raw_pl_count;
            if (pk.opcode == GpuOpcode::CreateRenderPipeline2) {
                const auto p = pod<GpuCreateRenderPipeline2Payload>(pk);
                prewarm_pso_id = p.id;
                prewarm_pl_id = p.pipeline_layout_id;
            }
        }
        CHECK(raw_bgl_count == 0u);
        CHECK(raw_pl_count == 0u);
        CHECK(prewarm_pso_id != 0u && prewarm_pl_id != 0u);

        // Now a title thread creates a DIFFERENT PSO (same group layout content 0x1111 -> shared
        // GroupLayoutRecord with emitted == true!), records a draw (which emits CreateBindGroup2
        // referencing that shared BGL ID), and submits its command list BEFORE prewarm submits!
        const d3d::RootSignature sig = make_cbv_root_signature();
        sb.register_pipeline_layout(kVsHash, kFsHash, make_cbv_layout_desc(0x1111ull, 0x3333ull));
        pso::D3D12GraphicsPsoDesc title_pso_desc{};
        title_pso_desc.vs = kVsHash;
        title_pso_desc.ps = kFsHash;
        title_pso_desc.NumRenderTargets = 1;
        title_pso_desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
        title_pso_desc.RasterizerState.CullMode = pso::D3D12CullMode::Front;  // distinct pipeline key from prewarm
        auto title_pso = sb.create_graphics_pipeline_state(title_pso_desc, &sig);
        CHECK(title_pso != nullptr);

        gpu::CommandEncoder title_enc;
        bridge::CommandListBridge cl(sb, title_enc);
        CHECK(cl.SetGraphicsRootSignature(&sig) == d3d::Status::Ok);
        cl.SetPipelineState(title_pso.get());
        cl.OMSetRenderTargets(1, &rtv0, false, nullptr);
        CHECK(cl.SetGraphicsRootConstantBufferView(0, kCbVa) == d3d::Status::Ok);
        cl.DrawInstanced(3, 1, 0, 0);
        cl.Close();

        // Title submits FIRST (before prewarm's held bytes)!
        const size_t mark_title = stream.size();
        device->submit(title_enc);
        const std::vector<Packet> title_out = decode_stream(stream.data() + mark_title, stream.size() - mark_title);

        size_t first_bgl_idx = title_out.size();
        size_t first_bg_idx = title_out.size();
        uint32_t emitted_bgl_id = 0;
        uint32_t bg_layout_id = 0;
        for (size_t i = 0; i < title_out.size(); ++i) {
            if (title_out[i].opcode == GpuOpcode::CreateBindGroupLayout) {
                if (first_bgl_idx == title_out.size()) {
                    first_bgl_idx = i;
                    emitted_bgl_id = pod<GpuCreateBindGroupLayoutPayload>(title_out[i]).id;
                }
            } else if (title_out[i].opcode == GpuOpcode::CreateBindGroup2) {
                if (first_bg_idx == title_out.size()) {
                    first_bg_idx = i;
                    bg_layout_id = pod<GpuCreateBindGroup2Payload>(title_out[i]).layout_id;
                }
            }
        }
        CHECK(emitted_bgl_id != 0u);
        CHECK(bg_layout_id == emitted_bgl_id);
        CHECK(first_bgl_idx < first_bg_idx);

        // Now prewarm's held CreateRenderPipeline2 finally reaches submit()!
        const size_t mark_prewarm = stream.size();
        device->submit(held_prewarm_bytes.data(), held_prewarm_bytes.size());
        const std::vector<Packet> prewarm_out =
            decode_stream(stream.data() + mark_prewarm, stream.size() - mark_prewarm);

        size_t dup_bgl_count = 0;
        size_t pl_idx = prewarm_out.size();
        size_t pso_idx = prewarm_out.size();
        for (size_t i = 0; i < prewarm_out.size(); ++i) {
            if (prewarm_out[i].opcode == GpuOpcode::CreateBindGroupLayout &&
                pod<GpuCreateBindGroupLayoutPayload>(prewarm_out[i]).id == emitted_bgl_id) {
                ++dup_bgl_count;
            } else if (prewarm_out[i].opcode == GpuOpcode::CreatePipelineLayout &&
                       pod<GpuCreatePipelineLayoutPayload>(prewarm_out[i]).id == prewarm_pl_id) {
                pl_idx = i;
            } else if (prewarm_out[i].opcode == GpuOpcode::CreateRenderPipeline2 &&
                       pod<GpuCreateRenderPipeline2Payload>(prewarm_out[i]).id == prewarm_pso_id) {
                pso_idx = i;
            }
        }
        CHECK(dup_bgl_count == 0u);  // no duplicate BGL emission!
        CHECK(pl_idx < pso_idx && pso_idx < prewarm_out.size());  // PL materialized right before PSO!

        // Reverse ordering check: fresh prewarm submits first -> BGL then PL then CreateRenderPipeline2.
        gpu::PrewarmPipelineDesc desc2 = desc;
        desc2.layout = make_cbv_layout_desc(0x4444ull, 0x5555ull);
        desc2.layout.groups[0].bindings[0].entry.binding = 1; // distinct BGL signature from desc's promoted dynamic CBV BGL
        desc2.graphics.primitive.cull_mode = pso::WgpuCullMode::Back;
        const size_t mark_rev = stream.size();
        const auto res2 = sb.prewarm_pipeline(desc2, kVsMod, kFsMod, 2u,
                                              [&](gpu::CommandEncoder& enc) { device->submit(enc); });
        CHECK(res2 == bridge::PrewarmPipelineResult::Built);
        const std::vector<Packet> rev_out = decode_stream(stream.data() + mark_rev, stream.size() - mark_rev);
        size_t r_bgl = rev_out.size(), r_pl = rev_out.size(), r_pso = rev_out.size();
        for (size_t i = 0; i < rev_out.size(); ++i) {
            if (rev_out[i].opcode == GpuOpcode::CreateBindGroupLayout && r_bgl == rev_out.size()) r_bgl = i;
            if (rev_out[i].opcode == GpuOpcode::CreatePipelineLayout && r_pl == rev_out.size()) r_pl = i;
            if (rev_out[i].opcode == GpuOpcode::CreateRenderPipeline2 && r_pso == rev_out.size()) r_pso = i;
        }
        CHECK(r_bgl < r_pl && r_pl < r_pso && r_pso < rev_out.size());
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
    gpu::pipeline_prewarm().reset();
}

// =================================================================================================
// Test 2: Releasing a GraphicsPipelineState while recorded in an unexecuted command list or used in
//         the current frame defers DestroyResource instead of destroying before SetPipeline, and
//         SetComputePipeline also records its pipeline_id.
// =================================================================================================
void test_pipeline_release_defers_while_recorded_or_in_frame() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts{};
    opts.pipeline_cache_eviction = pso::EvictionPolicy::EvictUnreferenced;
    auto next_id = std::make_shared<std::atomic<uint32_t>>(5000u);
    opts.id_allocator = [next_id]() { return next_id->fetch_add(1u); };
    bridge::StateBridgeDevice dev(heaps, opts, &states);

    constexpr uint64_t kVsHash = 0xBB01ull;
    constexpr uint64_t kFsHash = 0xBB02ull;
    constexpr uint64_t kCsHash = 0xBB03ull;
    dev.register_shader_module(kVsHash, 101u);
    dev.register_shader_module(kFsHash, 102u);
    dev.register_shader_module(kCsHash, 103u);

    constexpr uint32_t kRtId = 110u;
    bridge::TextureInfo rt_info{};
    rt_info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
    rt_info.width = 32;
    rt_info.height = 32;
    rt_info.render_target = true;
    dev.register_texture(kRtId, rt_info);

    d3d::DescriptorHeapDesc rtv_desc{};
    rtv_desc.type = d3d::DescriptorHeapType::Rtv;
    rtv_desc.num_descriptors = 2;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(heaps.create_heap(rtv_desc, &rtv_heap) == d3d::Status::Ok && rtv_heap != nullptr);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    CHECK(heaps.create_render_target_view(kRtId, nullptr, rtv0) == d3d::Status::Ok);

    d3d::RootSignature empty_sig;
    CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, &empty_sig).ok());

    pso::D3D12GraphicsPsoDesc gp_desc{};
    gp_desc.vs = kVsHash;
    gp_desc.ps = kFsHash;
    gp_desc.NumRenderTargets = 1;
    gp_desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    auto gp = dev.create_graphics_pipeline_state(gp_desc, &empty_sig);
    CHECK(gp != nullptr);

    gpu::CommandEncoder cl_enc;
    bridge::CommandListBridge cl(dev, cl_enc);
    CHECK(cl.SetGraphicsRootSignature(&empty_sig) == d3d::Status::Ok);
    cl.SetPipelineState(gp.get());
    cl.OMSetRenderTargets(1, &rtv0, false, nullptr);
    cl.DrawInstanced(3, 1, 0, 0);
    cl.Close();

    uint32_t gfx_pipe_id = 0;
    for (const Packet& pk : decode_encoder(cl_enc)) {
        if (pk.opcode == GpuOpcode::SetPipeline) {
            gfx_pipe_id = pod<GpuSetPipelinePayload>(pk).pipeline_id;
        }
    }
    CHECK(gfx_pipe_id != 0u);
    CHECK(dev.is_resource_recorded(gfx_pipe_id));
    CHECK(dev.is_resource_used_in_frame(gfx_pipe_id));

    // Release PSO while the command list is STILL unexecuted: must NOT emit immediate DestroyResource!
    gpu::CommandEncoder release_enc;
    dev.release_pipeline_state(std::move(gp), release_enc);
    CHECK(decode_encoder(release_enc).empty());
    CHECK(dev.deferred_destroy_count() >= 1u);

    // Even after advance_present_frame while unexecuted, the pipeline stays pinned (not destroyed yet)!
    gpu::CommandEncoder present1_enc;
    CHECK(dev.advance_present_frame(1u, present1_enc));
    bool destroyed_early = false;
    for (const Packet& pk : decode_encoder(present1_enc)) {
        if (pk.opcode == GpuOpcode::DestroyResource && pod<GpuDestroyResourcePayload>(pk).id == gfx_pipe_id) {
            destroyed_early = true;
        }
    }
    CHECK(!destroyed_early);

    // Once the command list is submitted and the next present advances, DestroyResource IS emitted!
    cl.mark_submitted();
    gpu::CommandEncoder present2_enc;
    CHECK(dev.advance_present_frame(2u, present2_enc));
    bool destroyed_after = false;
    for (const Packet& pk : decode_encoder(present2_enc)) {
        if (pk.opcode == GpuOpcode::DestroyResource && pod<GpuDestroyResourcePayload>(pk).id == gfx_pipe_id) {
            destroyed_after = true;
        }
    }
    CHECK(destroyed_after);

    // Also verify SetComputePipeline records its pipeline_id!
    pso::D3D12ComputePsoDesc cp_desc{};
    cp_desc.cs = kCsHash;
    auto cp = dev.create_compute_pipeline_state(cp_desc, &empty_sig);
    CHECK(cp != nullptr);

    gpu::CommandEncoder cs_enc;
    bridge::CommandListBridge cs_cl(dev, cs_enc);
    CHECK(cs_cl.SetComputeRootSignature(&empty_sig) == d3d::Status::Ok);
    cs_cl.SetComputePipelineState(cp.get());
    cs_cl.Dispatch(1, 1, 1);
    cs_cl.Close();

    uint32_t cs_pipe_id = 0;
    for (const Packet& pk : decode_encoder(cs_enc)) {
        if (pk.opcode == GpuOpcode::SetComputePipeline) {
            cs_pipe_id = pod<GpuSetComputePipelinePayload>(pk).pipeline_id;
        }
    }
    CHECK(cs_pipe_id != 0u);
    CHECK(dev.is_resource_recorded(cs_pipe_id));
    CHECK(dev.is_resource_used_in_frame(cs_pipe_id));
}

// =================================================================================================
// Test 3(a) & 3(b):
//   - can_render_uav committed texture is pinned in texture_budget().
//   - Device::CreateRenderTargetView / CreateDepthStencilView pins a texture in texture_budget().
//   - address_textures_ LRU reclamation skips render_target / depth_stencil / storage address
//     textures while still evicting cold sampled-only address textures.
// =================================================================================================
void test_rt_dsv_uav_pinning_and_address_texture_eviction_guard() {
    gpu::TextureBudget& budget = gpu::texture_budget();
    budget.reset();
    gpu::small_texture_pool().reset();
    gpu::large_texture_pool().reset();

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.sink = [&stream](const uint8_t* data, size_t size) { stream.insert(stream.end(), data, data + size); };
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);

        // Tight 6 MiB budget so creating additional 2 MiB textures triggers Critical LRU reclamation.
        constexpr uint64_t kBudget = 6ull << 20;
        constexpr uint32_t kW2M = 1024u, kH2M = 512u;          // 2 MiB for 4 B/texel
        constexpr uint32_t kFmtRgba8 = 28u;                    // DXGI_FORMAT_R8G8B8A8_UNORM (storage-capable)
        constexpr uint32_t kFmtRgba8Srgb = 29u;                // DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        constexpr uint32_t kFmtR10G10B10A2 = 24u;              // DXGI_FORMAT_R10G10B10A2_UNORM (can_render_uav!)
        constexpr uint32_t kFmtD32 = 40u;                      // DXGI_FORMAT_D32_FLOAT
        budget.set_budget_bytes(kBudget);
        budget.set_base_cap(0);
        budget.set_pressure_mip_cap_enabled(false);

        auto make_tex_desc = [](uint32_t w, uint32_t h, uint32_t fmt, uint32_t flags) {
            dg::GuestResourceDesc d{};
            d.Dimension = dg::ResourceDimension::Texture2D;
            d.Width = w;
            d.Height = h;
            d.DepthOrArraySize = 1;
            d.MipLevels = 1;
            d.Format = fmt;
            d.SampleCount = 1;
            d.Layout = 0;
            d.Flags = flags;
            return d;
        };

        // 1. Committed texture with AllowUnorderedAccess + R10G10B10A2_UNORM (triggers can_render_uav
        //    -> info.render_target = true). Verify it is registered as pinned!
        dg::Resource::Placement p_uav{};
        p_uav.heap.Type = dg::HeapType::Default;
        auto uav_rt = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(kW2M, kH2M, kFmtR10G10B10A2, dg::ResourceFlags::AllowUnorderedAccess), p_uav, 0u);
        CHECK(uav_rt && uav_rt->initialize());
        bridge::TextureInfo uav_rt_info{};
        CHECK(device->state_bridge().texture_info(uav_rt->id(), &uav_rt_info));
        CHECK(uav_rt_info.render_target);
        const uint64_t pinned_after_uav_rt = budget.stats().lru_pinned_textures;
        CHECK(pinned_after_uav_rt >= 1u);

        // 2. Non-RT, non-DS uploaded texture initially unpinned -> becomes pinned once
        //    Device::CreateRenderTargetView is called on it!
        dg::Resource::Placement p_plain1{};
        p_plain1.heap.Type = dg::HeapType::Upload;
        auto plain_for_rtv = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(kW2M, kH2M, kFmtRgba8, 0u), p_plain1, 0u);
        CHECK(plain_for_rtv && plain_for_rtv->initialize());
        CHECK(budget.stats().lru_pinned_textures == pinned_after_uav_rt);

        d3d::DescriptorHeapDesc rtv_hd{};
        rtv_hd.type = d3d::DescriptorHeapType::Rtv;
        rtv_hd.num_descriptors = 4;
        d3d::DescriptorHeap* rtv_heap = nullptr;
        CHECK(device->heaps().create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok && rtv_heap != nullptr);
        const auto rtv_arg = com::InterfaceArg<dg::IResourceHost>::resolve(
            plain_for_rtv->interface_pointer(dg::kID3D12Resource));
        CHECK(rtv_arg);
        device->CreateRenderTargetView(rtv_arg, 0u, rtv_heap->cpu_handle(0).ptr);
        CHECK(budget.stats().lru_pinned_textures == pinned_after_uav_rt + 1u);

        // 3. Another non-RT, non-DS uploaded texture -> becomes pinned once
        //    Device::CreateDepthStencilView is called on it!
        dg::Resource::Placement p_plain2{};
        p_plain2.heap.Type = dg::HeapType::Upload;
        auto plain_for_dsv = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(kW2M, kH2M, kFmtRgba8Srgb, 0u), p_plain2, 0u);
        CHECK(plain_for_dsv && plain_for_dsv->initialize());
        CHECK(budget.stats().lru_pinned_textures == pinned_after_uav_rt + 1u);

        d3d::DescriptorHeapDesc dsv_hd{};
        dsv_hd.type = d3d::DescriptorHeapType::Dsv;
        dsv_hd.num_descriptors = 4;
        d3d::DescriptorHeap* dsv_heap = nullptr;
        CHECK(device->heaps().create_heap(dsv_hd, &dsv_heap) == d3d::Status::Ok && dsv_heap != nullptr);
        const auto dsv_arg = com::InterfaceArg<dg::IResourceHost>::resolve(
            plain_for_dsv->interface_pointer(dg::kID3D12Resource));
        CHECK(dsv_arg);
        device->CreateDepthStencilView(dsv_arg, 0u, dsv_heap->cpu_handle(0).ptr);
        CHECK(budget.stats().lru_pinned_textures == pinned_after_uav_rt + 2u);

        // 4. Address texture LRU eviction guard:
        //    Create a cold UAV storage address texture, a cold can_render_uav address texture, and a
        //    cold sampled-only address texture, advance past the frame protection window, then push
        //    budget usage past Critical to force LRU reclamation.
        const uint64_t va_base = dg::Device::kFakeGpuVaBase + 0x20000000ull;
        const uint32_t addr_storage = device->ensure_address_texture(
            va_base + 0x000000ull, kFmtRgba8, kW2M, kH2M, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, /*uav=*/true, /*defer_if_enabled=*/false);
        const uint32_t addr_render_uav = device->ensure_address_texture(
            va_base + 0x100000ull, kFmtR10G10B10A2, kW2M, kH2M, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, /*uav=*/true, /*defer_if_enabled=*/false);
        const uint32_t addr_sampled = device->ensure_address_texture(
            va_base + 0x200000ull, kFmtRgba8, kW2M, kH2M, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, /*uav=*/false, /*defer_if_enabled=*/false);
        CHECK(addr_storage != 0u && addr_render_uav != 0u && addr_sampled != 0u);

        // Also force an address texture to appear evictable in texture_budget() while its TextureInfo
        // says storage / render_target to directly exercise the reclaim_texture_budget_locked() guard!
        budget.set_texture_pinned(addr_render_uav, false);
        budget.set_texture_evictable(addr_render_uav, true);
        budget.set_texture_evictable(addr_storage, true);

        for (int f = 0; f < 4; ++f) {
            device->present();
            device->on_frame_presented();
        }

        // Trigger reclamation by creating & materializing a 2 MiB texture.
        const uint32_t trigger_id = device->ensure_address_texture(
            va_base + 0x400000ull, kFmtRgba8, kW2M, kH2M, 1u, 1u, 0u,
            GpuTextureDimension::Dim2D, /*uav=*/false, /*defer_if_enabled=*/true);
        CHECK(trigger_id != 0u);
        gpu::CommandEncoder mat_enc;
        GpuClearTexturePayload clr{};
        clr.texture_id = trigger_id;
        mat_enc.emit_packet(kGpuOpcodeClearTexture, &clr, sizeof(clr));
        device->submit(mat_enc);

        // Cold sampled-only address texture WAS evicted; storage and render_target address textures
        // MUST remain alive and registered!
        bridge::TextureInfo check_info{};
        CHECK(device->state_bridge().texture_info(addr_storage, &check_info));
        CHECK(device->state_bridge().texture_info(addr_render_uav, &check_info));
        CHECK(!device->state_bridge().texture_info(addr_sampled, &check_info));
        CHECK(!device->state_bridge().retired(addr_storage));
        CHECK(!device->state_bridge().retired(addr_render_uav));

        // 5. Verify BeginRenderPass deferred-create materialization via Device::submit (color + depth).
        //    (Note: GpuRenderPassColorAttachment is a 40-byte ABI struct with texture_id only; there is
        //    no resolve_target_id field in playgta6_abi.h.)
        dg::Resource::Placement p_def{};
        p_def.heap.Type = dg::HeapType::Default;
        auto def_rt = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(64u, 64u, kFmtRgba8, dg::ResourceFlags::AllowRenderTarget), p_def, 0u);
        auto def_ds = com::create_object<dg::Resource>(
            com::implements(dg::kID3D12Resource), device,
            make_tex_desc(64u, 64u, kFmtD32, dg::ResourceFlags::AllowDepthStencil), p_def, 0u);
        CHECK(def_rt && def_rt->initialize());
        CHECK(def_ds && def_ds->initialize());
        CHECK(device->gpu_object_pending(def_rt->id()));
        CHECK(device->gpu_object_pending(def_ds->id()));

        const size_t rp_mark = stream.size();
        gpu::CommandEncoder rp_enc;
        GpuBeginRenderPassPayload rp{};
        rp.color_count = 1;
        rp.color[0].texture_id = def_rt->id();
        rp.color[0].load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        rp.color[0].store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        rp.depth_stencil.texture_id = def_ds->id();
        rp.depth_stencil.depth_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        rp.depth_stencil.depth_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        rp_enc.emit_pod(GpuOpcode::BeginRenderPass, rp);
        rp_enc.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);
        device->submit(rp_enc);

        const std::vector<Packet> rp_out = decode_stream(stream.data() + rp_mark, stream.size() - rp_mark);
        size_t rt_create_idx = rp_out.size(), ds_create_idx = rp_out.size(), begin_rp_idx = rp_out.size();
        for (size_t i = 0; i < rp_out.size(); ++i) {
            if (rp_out[i].opcode == GpuOpcode::CreateTexture2) {
                const uint32_t tid = pod<GpuCreateTexture2Payload>(rp_out[i]).id;
                if (tid == def_rt->id()) rt_create_idx = i;
                if (tid == def_ds->id()) ds_create_idx = i;
            } else if (rp_out[i].opcode == GpuOpcode::BeginRenderPass) {
                begin_rp_idx = i;
            }
        }
        CHECK(rt_create_idx < begin_rp_idx);
        CHECK(ds_create_idx < begin_rp_idx);
        CHECK(begin_rp_idx < rp_out.size());
    }

    budget.reset();
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// =================================================================================================
// Test 3(c): OMSetRenderTargets calls note_recorded_resource immediately for bound RTVs/DSV, AND
//            emit_begin_render_pass guards against retired color/depth textures instead of emitting
//            dead texture IDs.
// =================================================================================================
void test_om_set_render_targets_pins_and_begin_render_pass_skips_retired() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts{};
    auto next_id = std::make_shared<std::atomic<uint32_t>>(8000u);
    opts.id_allocator = [next_id]() { return next_id->fetch_add(1u); };
    bridge::StateBridgeDevice dev(heaps, opts, &states);

    constexpr uint64_t kVsHash = 0xCC01ull;
    constexpr uint64_t kFsHash = 0xCC02ull;
    dev.register_shader_module(kVsHash, 201u);
    dev.register_shader_module(kFsHash, 202u);

    constexpr uint32_t kRtLive = 301u;
    constexpr uint32_t kRtDead = 302u;
    constexpr uint32_t kDsDead = 303u;
    bridge::TextureInfo rt_info{};
    rt_info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
    rt_info.width = 64;
    rt_info.height = 64;
    rt_info.render_target = true;
    dev.register_texture(kRtLive, rt_info);
    dev.register_texture(kRtDead, rt_info);

    bridge::TextureInfo ds_info{};
    ds_info.format = pso::DxgiFormat::D32_FLOAT;
    ds_info.width = 64;
    ds_info.height = 64;
    ds_info.depth_stencil = true;
    dev.register_texture(kDsDead, ds_info);

    d3d::DescriptorHeapDesc rtv_hd{};
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 4;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(heaps.create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok && rtv_heap != nullptr);
    const d3d::CpuDescriptorHandle rtv_live = rtv_heap->cpu_handle(0);
    const d3d::CpuDescriptorHandle rtv_dead = rtv_heap->cpu_handle(1);
    CHECK(heaps.create_render_target_view(kRtLive, nullptr, rtv_live) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kRtDead, nullptr, rtv_dead) == d3d::Status::Ok);

    d3d::DescriptorHeapDesc dsv_hd{};
    dsv_hd.type = d3d::DescriptorHeapType::Dsv;
    dsv_hd.num_descriptors = 2;
    d3d::DescriptorHeap* dsv_heap = nullptr;
    CHECK(heaps.create_heap(dsv_hd, &dsv_heap) == d3d::Status::Ok && dsv_heap != nullptr);
    const d3d::CpuDescriptorHandle dsv_dead = dsv_heap->cpu_handle(0);
    CHECK(heaps.create_depth_stencil_view(kDsDead, nullptr, dsv_dead) == d3d::Status::Ok);

    d3d::RootSignature empty_sig;
    CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, &empty_sig).ok());
    pso::D3D12GraphicsPsoDesc gp_desc{};
    gp_desc.vs = kVsHash;
    gp_desc.ps = kFsHash;
    gp_desc.NumRenderTargets = 2;
    gp_desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    gp_desc.RTVFormats[1] = pso::DxgiFormat::R8G8B8A8_UNORM;
    gp_desc.DSVFormat = pso::DxgiFormat::D32_FLOAT;
    auto gp = dev.create_graphics_pipeline_state(gp_desc, &empty_sig);
    CHECK(gp != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge cl(dev, enc);
    CHECK(cl.SetGraphicsRootSignature(&empty_sig) == d3d::Status::Ok);
    cl.SetPipelineState(gp.get());

    const d3d::CpuDescriptorHandle rtvs[2] = {rtv_live, rtv_dead};
    cl.OMSetRenderTargets(2, rtvs, false, &dsv_dead);

    // Immediately after OMSetRenderTargets (before any Draw / BeginRenderPass), all bound RTs and
    // the DSV must ALREADY be pinned as recorded + used in frame!
    CHECK(dev.is_resource_recorded(kRtLive));
    CHECK(dev.is_resource_recorded(kRtDead));
    CHECK(dev.is_resource_recorded(kDsDead));
    CHECK(dev.is_resource_used_in_frame(kRtLive));
    CHECK(dev.is_resource_used_in_frame(kRtDead));
    CHECK(dev.is_resource_used_in_frame(kDsDead));

    // Retire kRtDead and kDsDead before Draw triggers emit_begin_render_pass.
    dev.unregister_resource(kRtDead);
    dev.unregister_resource(kDsDead);
    CHECK(dev.retired(kRtDead));
    CHECK(dev.retired(kDsDead));

    cl.DrawInstanced(3, 1, 0, 0);
    cl.Close();

    bool saw_begin_rp = false;
    for (const Packet& pk : decode_encoder(enc)) {
        if (pk.opcode == GpuOpcode::BeginRenderPass) {
            saw_begin_rp = true;
            const auto rp = pod<GpuBeginRenderPassPayload>(pk);
            CHECK(rp.color_count == 2u);
            CHECK(rp.color[0].texture_id == kRtLive);
            CHECK(rp.color[1].texture_id == 0u);          // dead RT omitted!
            CHECK(rp.depth_stencil.texture_id == 0u);     // dead DSV omitted!
        }
    }
    CHECK(saw_begin_rp);
    CHECK((cl.diagnostics() & bridge::BridgeDiag::UnknownTexture) != 0u);
}

// =================================================================================================
// Test 4: kMaxStorageFormatHints == 4096 bounded cap (no truncation on large scenes, bounded cap).
// =================================================================================================
void test_storage_format_hints_cap_4096() {
    CHECK(gpu::kMaxStorageFormatHints == 4096u);
    gpu::reset_storage_format_hints();

    constexpr size_t kExtra = 25u;
    for (size_t i = 0; i < gpu::kMaxStorageFormatHints + kExtra; ++i) {
        gpu::StorageFormatHint h{};
        h.shader_hash = 0x100000ull + i;
        h.stage = GpuShaderStageBits::Compute;
        h.group = 0;
        h.binding = 1;
        h.guest_dxgi = 28;
        h.wgpu_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
        h.declared_storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint);
        h.recommended_storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
        h.hits = 1;
        gpu::note_storage_format_hint(h);
    }

    const auto snap = gpu::snapshot_storage_format_hints();
    CHECK(snap.size() == 4096u);
    const std::string json = gpu::storage_format_hints_json();
    CHECK(json.find("\"tracked\": 4096") != std::string::npos);
    CHECK(json.find("\"dropped\": 25") != std::string::npos);
    CHECK(json.find("\"total\": 4121") != std::string::npos);

    gpu::reset_storage_format_hints();
}

}  // namespace

int main() {
    test_prewarm_bgl_materializes_before_title_bind_group();
    test_pipeline_release_defers_while_recorded_or_in_frame();
    test_rt_dsv_uav_pinning_and_address_texture_eviction_guard();
    test_om_set_render_targets_pins_and_begin_render_pass_skips_retired();
    test_storage_format_hints_cap_4096();
    if (g_failures == 0) {
        std::printf("test_bridge_object_lifetime: all passed\n");
    }
    return g_failures == 0 ? 0 : 1;
}

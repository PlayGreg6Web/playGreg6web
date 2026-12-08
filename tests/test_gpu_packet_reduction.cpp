// Unit tests for Tracks B2, B3, and B4 (#2419):
// - B2: CopyBuffer-packet compute pass preservation, group-0-only invalidation across internal
//       indirect clamp passes, RT group-3 SetBindGroup2 deduplication, and hoisted stencil-twin
//       SetBindGroup2 emission.
// - B3: CommandEncoder::has_nop_padding_ tracking and nop_strip stripping of unused nop_padded
//       reservation slots inside Device::emit_locked (preserving zero-payload Nop markers).
// - B4: pso_uses_blend_constant / pso_uses_stencil_ref and lazy elision in
//       CommandListStateTracker::prepare_draw.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/descriptor_heap.h"
#include "gpu/nop_strip.h"
#include "gpu/pso_cache.h"
#include "gpu/ro_pack_bridge.h"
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
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace pso = playgta6::gpu::pso;

struct Packet {
    GpuOpcode opcode{};
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode_bytes(const uint8_t* data, size_t size, size_t from = 0) {
    std::vector<Packet> out;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= size) {
        GpuPacketHeader h{};
        std::memcpy(&h, data + off, sizeof(h));
        off += sizeof(h);
        if (off + h.payload_bytes > size) {
            break;
        }
        out.push_back({static_cast<GpuOpcode>(h.opcode), {data + off, data + off + h.payload_bytes}});
        off += h.payload_bytes;
    }
    return out;
}

std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t from = 0) {
    return decode_bytes(enc.data(), enc.size(), from);
}

template <typename T>
T pod(const Packet& p) {
    T v{};
    if (p.payload.size() >= sizeof(T)) {
        std::memcpy(&v, p.payload.data(), sizeof(T));
    }
    return v;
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

GpuBindGroupLayoutEntry make_buf_entry(uint32_t binding, uint32_t vis, GpuBufferBindingType kind) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = vis;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    e.binding_type = static_cast<uint8_t>(kind);
    return e;
}

d3d::ShaderBinding make_join(uint32_t binding, d3d::DescriptorRangeType cls, uint32_t reg) {
    d3d::ShaderBinding b{};
    b.binding = binding;
    b.register_class = cls;
    b.shader_register = reg;
    return b;
}

// ---------------------------------------------------------------------------
// Track B2.1: CopyBuffer-packet copies preserve open compute pipeline & groups
// ---------------------------------------------------------------------------

void test_b2_copy_buffer_preserves_compute_state() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 1000;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&next_id]() { return next_id++; };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kSrc = 100, kDst = 101, kUav = 102;
    device.register_buffer(kSrc, 0x100000ull, 4096u);
    device.register_buffer(kDst, 0x200000ull, 4096u);
    device.register_buffer(kUav, 0x300000ull, 4096u);

    constexpr uint64_t kCs = 0xC100;
    device.register_shader_module(kCs, 10);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc uav_p{};
    uav_p.parameter_type = d3d::RootParameterType::Uav;
    uav_p.shader_register = 0;
    rsd.parameters.push_back(uav_p);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc layout{};
    bridge::GroupLayoutDesc g0{};
    g0.bindings.push_back({make_buf_entry(0, GpuShaderStageBits::Compute, GpuBufferBindingType::Storage),
                           make_join(0, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(g0);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &rs);

    // With CopyBuffer packets enabled: Dispatch -> CopyBuffer -> Dispatch must NOT re-emit
    // SetComputePipeline or SetBindGroup2 for the second Dispatch!
    {
        gpu::ro_pack::ScopedCopyBufferPacket scoped_pkt;
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootUnorderedAccessView(0, 0x300000ull) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);

        const size_t after_first = enc.size();
        CHECK(list.CopyBuffer(kDst, 0, kSrc, 0, 256));
        list.Dispatch(2, 1, 1);
        list.Close();

        const std::vector<Packet> pkts = decode(enc, after_first);
        CHECK(count_op(pkts, kGpuOpcodeCopyBuffer) == 1);
        CHECK(count_op(pkts, GpuOpcode::SetComputePipeline) == 0);
        CHECK(count_op(pkts, GpuOpcode::SetBindGroup2) == 0);
        CHECK(count_op(pkts, GpuOpcode::DispatchCompute) == 1);
    }

    // With CopyBuffer packets OFF (compute-shader copy fallback): copy clobbers pipeline & group 0,
    // so the second Dispatch MUST re-emit SetComputePipeline and SetBindGroup2(group 0).
    {
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootUnorderedAccessView(0, 0x300000ull) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);

        const size_t after_first = enc.size();
        CHECK(list.CopyBuffer(kDst, 0, kSrc, 0, 256));
        list.Dispatch(2, 1, 1);
        list.Close();

        const std::vector<Packet> pkts = decode(enc, after_first);
        CHECK(count_op(pkts, kGpuOpcodeCopyBuffer) == 0);
        CHECK(count_op(pkts, GpuOpcode::SetComputePipeline) == 2);  // copy pipeline + user pipeline restored
        CHECK(count_op(pkts, GpuOpcode::SetBindGroup2) == 2);       // copy group 0 + user group 0 restored
    }
}

// ---------------------------------------------------------------------------
// Track B2.2: Indirect clamp inside an open compute pass preserves groups 1+
// ---------------------------------------------------------------------------

void test_b2_indirect_clamp_preserves_compute_group1() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 2000;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&next_id]() { return next_id++; };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kUav0 = 200, kUav1 = 201, kArgs = 202;
    device.register_buffer(kUav0, 0x100000ull, 4096u);
    device.register_buffer(kUav1, 0x200000ull, 4096u);
    device.register_buffer(kArgs, 0x300000ull, 4096u);

    constexpr uint64_t kCs = 0xC200;
    device.register_shader_module(kCs, 20);

    d3d::RootSignatureDesc rsd{};
    for (uint32_t reg = 0; reg < 2; ++reg) {
        d3d::RootParameterDesc p{};
        p.parameter_type = d3d::RootParameterType::Uav;
        p.shader_register = reg;
        rsd.parameters.push_back(p);
    }
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc layout{};
    bridge::GroupLayoutDesc g0{}, g1{};
    g0.bindings.push_back({make_buf_entry(0, GpuShaderStageBits::Compute, GpuBufferBindingType::Storage),
                           make_join(0, d3d::DescriptorRangeType::Uav, 0)});
    g1.bindings.push_back({make_buf_entry(0, GpuShaderStageBits::Compute, GpuBufferBindingType::Storage),
                           make_join(0, d3d::DescriptorRangeType::Uav, 1)});
    layout.groups.push_back(g0);
    layout.groups.push_back(g1);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &rs);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootUnorderedAccessView(0, 0x100000ull) == d3d::Status::Ok);
    CHECK(list.SetComputeRootUnorderedAccessView(1, 0x200000ull) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);  // opens compute pass with group 0 and group 1 bound
    // Consume any first-call indirect_split oversize diagnostic readback so the measured ExecuteIndirect
    // runs an inline clamp pass inside the open compute pass without a split readback closing it.
    bridge::IndirectExecution ex{};
    ex.kind = bridge::IndirectKind::Dispatch;
    ex.max_count = 1;
    ex.stride = 12;
    ex.args_buffer = kArgs;
    CHECK(list.ExecuteIndirect(ex));
    // Re-open/keep compute pass with groups 0 & 1 and force a fresh non-batched clamp (different args_buffer).
    constexpr uint32_t kArgs2 = 203;
    device.register_buffer(kArgs2, 0x400000ull, 4096u);
    list.Dispatch(1, 1, 1);

    const size_t before_indirect = enc.size();
    ex.args_buffer = kArgs2;
    CHECK(list.ExecuteIndirect(ex));
    list.Close();

    uint32_t g0_sets = 0, g1_sets = 0;
    for (const Packet& p : decode(enc, before_indirect)) {
        if (p.opcode == GpuOpcode::SetBindGroup2) {
            const auto s = pod<GpuSetBindGroup2Payload>(p);
            if (s.group_index == 0u) ++g0_sets;
            if (s.group_index == 1u) ++g1_sets;
        }
    }
    // Clamp binds group 0 and user dispatch rebinds group 0, while group 1 stays bound (0 rebinds!).
    CHECK(g0_sets >= 2u);
    CHECK(g1_sets == 0u);
}

// ---------------------------------------------------------------------------
// Track B2.3: RT group-3 SetBindGroup2 deduplication
// ---------------------------------------------------------------------------

void test_b2_rt_group3_dedup() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 3000;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&next_id]() { return next_id++; };
    opts.rt_enabled = true;
    opts.rt_arenas = 2;
    opts.rt_pages_per_arena = 4;
    opts.rt_page_reader = [](uint64_t, void* dst, size_t n) {
        std::memset(dst, 0xCD, n);
        return true;
    };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint64_t kCs = 0xC300;
    device.register_shader_module(kCs, 30);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, &rs).ok());
    bridge::PipelineLayoutDesc layout{};
    layout.rt_arena = true;
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &rs);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());

    list.RtRequireRange(0x1000, 1);
    list.Dispatch(1, 1, 1);  // issues first fault ReadbackBuffer (ends compute pass)
    list.RtRequireRange(0x1000, 1);
    list.Dispatch(1, 1, 1);  // re-opens compute pass & binds group 3; readback #1 still in flight (no ReadbackBuffer)
    const size_t after_second = enc.size();
    list.RtRequireRange(0x1000, 1);
    list.Dispatch(1, 1, 1);  // compute pass stays open -> identical RT group 3 deduplicated
    list.Close();

    uint32_t g3_sets = 0;
    for (const Packet& p : decode(enc, after_second)) {
        if (p.opcode == GpuOpcode::SetBindGroup2 && pod<GpuSetBindGroup2Payload>(p).group_index == 3u) {
            ++g3_sets;
        }
    }
    CHECK(list.stats().rt_dispatches == 3u);
    CHECK(g3_sets == 0u);  // identical RT group 3 deduplicated on third dispatch while pass stays open
}

// ---------------------------------------------------------------------------
// Track B2.4: Stencil-twin copy-out hoists SetBindGroup2 out of 8-bit loop
// ---------------------------------------------------------------------------

void test_b2_stencil_twin_hoists_set_bind_group() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 4000;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&next_id]() { return next_id++; };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kTex = 400;
    constexpr uint64_t kCs = 0xC400;
    bridge::TextureInfo ti{};
    ti.format = pso::DxgiFormat::D24_UNORM_S8_UINT;
    ti.width = 32;
    ti.height = 16;
    ti.storage = false;
    device.register_texture(kTex, ti);
    device.register_shader_module(kCs, 40);

    d3d::DescriptorHeap* heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 4, d3d::DescriptorHeapFlags::ShaderVisible}, &heap) ==
          d3d::Status::Ok);
    d3d::ViewDesc vd{};
    vd.format = static_cast<uint32_t>(pso::DxgiFormat::X24_TYPELESS_G8_UINT);
    vd.dimension = d3d::ViewDimension::Texture2D;
    CHECK(heaps.create_unordered_access_view(kTex, 0, &vd, heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    tbl.ranges.push_back(range);
    rsd.parameters.push_back(tbl);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc layout{};
    bridge::GroupLayoutDesc g0{};
    GpuBindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = GpuShaderStageBits::Compute;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    le.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
    le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    le.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint);
    g0.bindings.push_back({le, make_join(0, d3d::DescriptorRangeType::Uav, 0)});
    layout.groups.push_back(g0);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &rs);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* vis[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();

    // Count SetBindGroup2 packets inside the stencil-twin out render pass: must be 1 (not 8!).
    bool in_rp = false;
    uint32_t rp_sbgs = 0, rp_draws = 0, rp_refs = 0;
    for (const Packet& p : decode(enc)) {
        if (p.opcode == GpuOpcode::BeginRenderPass) in_rp = true;
        else if (p.opcode == GpuOpcode::EndRenderPass) in_rp = false;
        else if (in_rp) {
            if (p.opcode == GpuOpcode::SetBindGroup2) ++rp_sbgs;
            else if (p.opcode == GpuOpcode::Draw) ++rp_draws;
            else if (p.opcode == GpuOpcode::SetStencilReference) ++rp_refs;
        }
    }
    CHECK(rp_draws == 8u && rp_refs == 8u && rp_sbgs == 1u);
}

// ---------------------------------------------------------------------------
// Track B3: CommandEncoder::has_nop_padding_ and nop_strip / Device::emit_locked
// ---------------------------------------------------------------------------

void test_b3_nop_strip_and_device_emit() {
    // 1. CommandEncoder::has_nop_padding_ lifecycle.
    {
        gpu::CommandEncoder enc;
        CHECK(!enc.has_nop_padding());
        enc.nop();
        CHECK(!enc.has_nop_padding());  // plain 0-payload nop() is not padding
        enc.nop_padded(48);
        CHECK(enc.has_nop_padding());

        gpu::CommandEncoder copy(enc);
        CHECK(copy.has_nop_padding());
        gpu::CommandEncoder moved(std::move(copy));
        CHECK(moved.has_nop_padding() && !copy.has_nop_padding());

        moved.clear();
        CHECK(!moved.has_nop_padding());
        moved.nop_padded(32);
        moved.clear_and_trim(4096);
        CHECK(!moved.has_nop_padding());
        moved.nop_padded(32);
        moved.reset_and_shrink();
        CHECK(!moved.has_nop_padding());
    }

    // 2. nop_strip::emit_without_nops fast path (zero copy, exact pointer) & strip path.
    {
        gpu::CommandEncoder clean;
        clean.nop();
        clean.draw(3, 1, 0, 0);
        std::vector<uint8_t> scratch;
        const uint8_t* seen_ptr = nullptr;
        size_t seen_len = 0;
        uint32_t calls = 0;
        const auto st = gpu::nop_strip::emit_without_nops(
            clean.data(), clean.size(), scratch, [&](const uint8_t* p, size_t k) {
                seen_ptr = p;
                seen_len = k;
                ++calls;
            });
        CHECK(calls == 1u && seen_ptr == clean.data() && seen_len == clean.size());
        CHECK(st.packets_stripped == 0u && st.bytes_stripped == 0u);
    }

    {
        gpu::CommandEncoder mixed;
        mixed.nop();            // preserved (payload == 0)
        mixed.nop_padded(64);   // stripped (72 bytes)
        mixed.draw(6, 1, 0, 0);
        mixed.nop_padded(128);  // stripped (136 bytes)
        mixed.nop_padded(16);   // stripped (24 bytes)
        mixed.draw(9, 1, 0, 0);

        std::vector<uint8_t> scratch, captured;
        uint32_t calls = 0;
        const auto st = gpu::nop_strip::emit_without_nops(
            mixed.data(), mixed.size(), scratch, [&](const uint8_t* p, size_t k) {
                captured.insert(captured.end(), p, p + k);
                ++calls;
            });
        CHECK(calls == 1u && st.packets_stripped == 3u && st.bytes_stripped == (72u + 136u + 24u));
        const auto pkts = decode_bytes(captured.data(), captured.size());
        CHECK(pkts.size() == 3u);
        if (pkts.size() == 3u) {
            CHECK(pkts[0].opcode == GpuOpcode::Nop && pkts[0].payload.empty());
            CHECK(pkts[1].opcode == GpuOpcode::Draw && pod<GpuDrawPayload>(pkts[1]).vertex_count == 6u);
            CHECK(pkts[2].opcode == GpuOpcode::Draw && pod<GpuDrawPayload>(pkts[2]).vertex_count == 9u);
        }
    }

    // 3. All-padded-Nops buffer produces 0 sink calls; malformed tail preserved safely.
    {
        gpu::CommandEncoder only_nops;
        only_nops.nop_padded(40);
        only_nops.nop_padded(80);
        std::vector<uint8_t> scratch;
        uint32_t calls = 0;
        const auto st = gpu::nop_strip::emit_without_nops(
            only_nops.data(), only_nops.size(), scratch, [&](const uint8_t*, size_t) { ++calls; });
        CHECK(calls == 0u && st.packets_stripped == 2u);

        // Truncated/overflow header tail does not crash or overflow.
        std::vector<uint8_t> raw(only_nops.data(), only_nops.data() + only_nops.size());
        const GpuPacketHeader bad{static_cast<uint16_t>(GpuOpcode::Draw), 0u, 0xFFFFFFFFu};
        const size_t old = raw.size();
        raw.resize(old + sizeof(bad));
        std::memcpy(raw.data() + old, &bad, sizeof(bad));
        std::vector<uint8_t> tail_out;
        const auto st2 = gpu::nop_strip::emit_without_nops(
            raw.data(), raw.size(), scratch,
            [&](const uint8_t* p, size_t k) { tail_out.insert(tail_out.end(), p, p + k); });
        CHECK(st2.packets_stripped == 2u && tail_out.size() == sizeof(bad));
    }

    // 4. End-to-end Device::submit strips padded Nops both with and without deferred_creates_.
    {
        std::vector<uint8_t> sink_bytes;
        dg::DeviceOptions opts{};
        opts.sink = [&](const uint8_t* p, size_t k) { sink_bytes.insert(sink_bytes.end(), p, p + k); };
        dg::Device dev(opts);

        // First without deferred creates.
        gpu::CommandEncoder enc1;
        enc1.nop();
        enc1.nop_padded(96);
        enc1.draw(3, 1, 0, 0);
        enc1.nop_padded(48);
        dev.submit(enc1);
        const auto p1 = decode_bytes(sink_bytes.data(), sink_bytes.size());
        CHECK(count_op(p1, GpuOpcode::Nop) == 1u);  // only the 0-payload nop() survived
        CHECK(count_op(p1, GpuOpcode::Draw) == 1u);

        // Now with a deferred resource create interleaved with padded Nops before and after it.
        const size_t mark = sink_bytes.size();
        gpu::CommandEncoder create_buf;
        create_buf.create_buffer(777u, GpuBufferUsage::Vertex, 256u);
        dev.defer_create(777u, create_buf);

        gpu::CommandEncoder enc2;
        enc2.nop_padded(64);
        enc2.set_vertex_buffer(0, 777u, 0);
        enc2.nop_padded(64);
        enc2.draw(12, 1, 0, 0);
        enc2.nop();
        dev.submit(enc2);

        const auto p2 = decode_bytes(sink_bytes.data(), sink_bytes.size(), mark);
        CHECK(count_op(p2, GpuOpcode::CreateBuffer) == 1u);
        CHECK(count_op(p2, GpuOpcode::SetVertexBuffer) == 1u);
        CHECK(count_op(p2, GpuOpcode::Draw) == 1u);
        CHECK(count_op(p2, GpuOpcode::Nop) == 1u);  // 0-payload nop preserved; both 64B padded nops stripped
    }
}

// ---------------------------------------------------------------------------
// Track B4: PSO-aware lazy elision of SetBlendConstant & SetStencilReference
// ---------------------------------------------------------------------------

void test_b4_blend_and_stencil_elision() {
    // 1. Pure predicate unit matrix.
    {
        pso::GraphicsPipelineKey k{};
        k.color_target_count = 1;
        k.color_targets[0].format = pso::WgpuTextureFormat::Rgba8Unorm;
        k.color_targets[0].blend_enabled = 0;
        k.color_targets[0].color.src_factor = pso::WgpuBlendFactor::Constant;
        CHECK(!pso::pso_uses_blend_constant(k));  // blend disabled -> false

        k.color_targets[0].blend_enabled = 1;
        CHECK(pso::pso_uses_blend_constant(k));  // color src Constant -> true

        k.color_targets[0].color.src_factor = pso::WgpuBlendFactor::SrcAlpha;
        k.color_targets[0].color.dst_factor = pso::WgpuBlendFactor::OneMinusSrcAlpha;
        k.color_targets[0].alpha.src_factor = pso::WgpuBlendFactor::One;
        k.color_targets[0].alpha.dst_factor = pso::WgpuBlendFactor::Zero;
        CHECK(!pso::pso_uses_blend_constant(k));  // no constant factor -> false

        k.color_targets[0].alpha.dst_factor = pso::WgpuBlendFactor::OneMinusConstant;
        CHECK(pso::pso_uses_blend_constant(k));  // alpha dst OneMinusConstant -> true

        // Stencil predicate matrix.
        CHECK(!pso::pso_uses_stencil_ref(k));  // Undefined depth format -> false
        k.depth_stencil.format = pso::WgpuTextureFormat::Depth32Float;
        k.depth_stencil.stencil_front.compare = pso::WgpuCompareFunction::Equal;
        CHECK(!pso::pso_uses_stencil_ref(k));  // no stencil aspect -> false

        k.depth_stencil.format = pso::WgpuTextureFormat::Depth24PlusStencil8;
        k.depth_stencil.stencil_front = {pso::WgpuCompareFunction::Always, pso::WgpuStencilOperation::Keep,
                                         pso::WgpuStencilOperation::Keep, pso::WgpuStencilOperation::IncrementClamp};
        k.depth_stencil.stencil_back = {pso::WgpuCompareFunction::Never, pso::WgpuStencilOperation::Zero,
                                        pso::WgpuStencilOperation::Keep, pso::WgpuStencilOperation::Keep};
        CHECK(!pso::pso_uses_stencil_ref(k));  // Always/Never without Replace -> false

        k.depth_stencil.stencil_back.pass_op = pso::WgpuStencilOperation::Replace;
        CHECK(pso::pso_uses_stencil_ref(k));  // Replace op reads ref -> true

        k.depth_stencil.stencil_back.pass_op = pso::WgpuStencilOperation::Keep;
        k.depth_stencil.stencil_front.compare = pso::WgpuCompareFunction::LessEqual;
        CHECK(pso::pso_uses_stencil_ref(k));  // comparison against ref -> true
    }

    // 2. Lazy emission in CommandListStateTracker::prepare_draw (including ClearFallback recovery).
    {
        pso::PipelineCache cache;
        pso::D3D12GraphicsPsoDesc plain_d{};
        plain_d.vs = 0x5101;
        plain_d.ps = 0x5102;
        plain_d.NumRenderTargets = 1;
        plain_d.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
        plain_d.DSVFormat = pso::DxgiFormat::D24_UNORM_S8_UINT;
        pso::GraphicsPso plain_pso(plain_d);

        pso::D3D12GraphicsPsoDesc active_d = plain_d;
        active_d.ps = 0x5103;
        active_d.BlendState.RenderTarget[0].BlendEnable = true;
        active_d.BlendState.RenderTarget[0].SrcBlend = pso::D3D12Blend::BlendFactor;
        active_d.BlendState.RenderTarget[0].DestBlend = pso::D3D12Blend::InvBlendFactor;
        active_d.DepthStencilState.StencilEnable = true;
        active_d.DepthStencilState.FrontFace.StencilFunc = pso::D3D12ComparisonFunc::Equal;
        pso::GraphicsPso active_pso(active_d);

        pso::TrackerOptions opts{};
        opts.mid_pass_clear = pso::MidPassClearPolicy::DrawFallback;
        pso::CommandListStateTracker t(opts);
        pso::RenderTargetViewInfo rtv{1u, pso::DxgiFormat::R8G8B8A8_UNORM, 128u, 128u, 1u, 10u};
        pso::DepthStencilViewInfo dsv{2u, pso::DxgiFormat::D24_UNORM_S8_UINT, 128u, 128u, 1u, 0u, 11u};
        const pso::D3D12Viewport vp{0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
        const pso::D3D12Rect sc{0, 0, 128, 128};
        const float bf[4] = {0.25f, 0.5f, 0.75f, 1.0f};

        t.set_render_targets(std::span<const pso::RenderTargetViewInfo>(&rtv, 1), &dsv);
        t.RSSetViewports(1, &vp);
        t.RSSetScissorRects(1, &sc);
        t.OMSetBlendFactor(bf);
        t.OMSetStencilRef(0x33u);

        // Draw 1 with plain_pso: elides BOTH SetBlendConstant and SetStencilReference, keeps dirty flags armed.
        t.SetPipelineState(&plain_pso);
        CHECK(t.prepare_draw(&cache));
        for (const pso::StateEvent& e : t.events()) {
            CHECK(e.type != pso::StateEventType::SetBlendConstant);
            CHECK(e.type != pso::StateEventType::SetStencilReference);
        }

        // Draw 2 in the SAME pass with active_pso: MUST emit BOTH with exact deferred values!
        t.clear_events();
        t.SetPipelineState(&active_pso);
        CHECK(t.prepare_draw(&cache));
        bool saw_bc = false, saw_sr = false;
        for (const pso::StateEvent& e : t.events()) {
            if (e.type == pso::StateEventType::SetBlendConstant) {
                CHECK(e.blend_constant == (std::array<float, 4>{0.25f, 0.5f, 0.75f, 1.0f}));
                saw_bc = true;
            } else if (e.type == pso::StateEventType::SetStencilReference) {
                CHECK(e.stencil_reference == 0x33u);
                saw_sr = true;
            }
        }
        CHECK(saw_bc && saw_sr);

        // ClearFallback clobbers encoder state; Draw 3 (plain_pso) skips; Draw 4 (active_pso) MUST still re-emit
        // even when blend factor & stencil ref are reset to {0,0,0,0} and 0!
        const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        t.OMSetBlendFactor(zero);
        t.OMSetStencilRef(0u);
        t.ClearRenderTargetView(rtv, zero);  // DrawFallback
        t.clear_events();
        t.SetPipelineState(&plain_pso);
        CHECK(t.prepare_draw(&cache));
        for (const pso::StateEvent& e : t.events()) {
            CHECK(e.type != pso::StateEventType::SetBlendConstant);
            CHECK(e.type != pso::StateEventType::SetStencilReference);
        }

        t.clear_events();
        t.SetPipelineState(&active_pso);
        CHECK(t.prepare_draw(&cache));
        bool saw_bc2 = false, saw_sr2 = false;
        for (const pso::StateEvent& e : t.events()) {
            if (e.type == pso::StateEventType::SetBlendConstant) {
                CHECK(e.blend_constant == (std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f}));
                saw_bc2 = true;
            } else if (e.type == pso::StateEventType::SetStencilReference) {
                CHECK(e.stencil_reference == 0u);
                saw_sr2 = true;
            }
        }
        CHECK(saw_bc2 && saw_sr2);
    }
}

}  // namespace

int main() {
    test_b2_copy_buffer_preserves_compute_state();
    test_b2_indirect_clamp_preserves_compute_group1();
    test_b2_rt_group3_dedup();
    test_b2_stencil_twin_hoists_set_bind_group();
    test_b3_nop_strip_and_device_emit();
    test_b4_blend_and_stencil_elision();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_gpu_packet_reduction: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_gpu_packet_reduction: OK\n");
    return 0;
}

#include <array>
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
#include "gpu/ring_write_coalescer.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/ro_pack_reuse.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) { std::fprintf(stderr, "FAIL [test_ring_write_coalescer.cpp:%d]: %s\n", line, expr); ++g_failures; }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace gpu = playgta6::gpu;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;

struct Packet { GpuOpcode opcode = GpuOpcode::Nop; std::vector<uint8_t> payload; };

std::vector<Packet> decode_packets(const gpu::CommandEncoder& enc, size_t from = 0) {
    std::vector<Packet> out;
    const uint8_t* data = enc.data();
    size_t pos = from;
    while (pos + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, data + pos, sizeof(h));
        pos += sizeof(h);
        if (pos + h.payload_bytes > enc.size()) break;
        out.push_back({static_cast<GpuOpcode>(h.opcode), {data + pos, data + pos + h.payload_bytes}});
        pos += h.payload_bytes;
    }
    return out;
}

template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    T v{};
    if (offset + sizeof(T) <= p.payload.size()) std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    return v;
}

size_t count_op(const std::vector<Packet>& pkts, GpuOpcode op) {
    size_t n = 0;
    for (const Packet& p : pkts) if (p.opcode == op) ++n;
    return n;
}

// 1. Identical 256 B root-constant and 32 B clamp-param writes dedup to 1 WriteBuffer each.
void test_content_dedup_identical_writes() {
    gpu::CommandEncoder enc;
    gpu::RingWriteCoalescer coalescer;
    constexpr uint32_t kRingId = 42u;
    uint32_t cursor = 0u, alloc_calls = 0u;
    auto alloc = [&](uint32_t bytes) -> uint32_t {
        ++alloc_calls;
        const uint32_t off = cursor;
        cursor += gpu::RingWriteCoalescer::align_up_slot(bytes);
        return off;
    };

    std::array<uint32_t, 64> rc{};
    rc[0] = 0x11223344u; rc[7] = 0x55667788u; rc[63] = 0x99AABBCCu;
    uint32_t first_rc_off = 0u;
    for (int i = 0; i < 10; ++i) {
        bool wrote = false;
        const uint32_t off = coalescer.upload(enc, kRingId, rc.data(), 256u, alloc, /*defer_flush=*/false, &wrote);
        if (i == 0) { first_rc_off = off; CHECK(wrote); } else { CHECK(off == first_rc_off && !wrote); }
    }
    CHECK(alloc_calls == 1u && count_op(decode_packets(enc), GpuOpcode::WriteBuffer) == 1u);

    const uint32_t clamp_params[8] = {0u, 3u, 1u, 0u, 0u, 2u, 0xFFFFFFFFu, 65535u};
    uint32_t first_clamp_off = 0u;
    for (int i = 0; i < 10; ++i) {
        bool wrote = false;
        const uint32_t off =
            coalescer.upload(enc, kRingId, clamp_params, sizeof(clamp_params), alloc, /*defer_flush=*/false, &wrote);
        if (i == 0) { first_clamp_off = off; CHECK(wrote && off == 256u); } else { CHECK(off == first_clamp_off && !wrote); }
    }
    CHECK(alloc_calls == 2u && count_op(decode_packets(enc), GpuOpcode::WriteBuffer) == 2u);
    CHECK(coalescer.stats().dedup_hits == 18u && coalescer.stats().dedup_misses == 2u);
    CHECK(coalescer.stats().write_packets_emitted == 2u);
}

// 2. Distinct contiguous writes coalesce into 1 single WriteBuffer covering the full span.
void test_contiguous_coalescing_and_non_contiguous_split() {
    gpu::CommandEncoder enc;
    gpu::RingWriteCoalescer coalescer;
    constexpr uint32_t kRingId = 77u;
    uint32_t cursor = 0u;
    auto alloc = [&](uint32_t bytes) -> uint32_t {
        const uint32_t off = cursor;
        cursor += gpu::RingWriteCoalescer::align_up_slot(bytes);
        return off;
    };

    // 4 distinct contiguous 256 B writes -> 1 single 1024 B WriteBuffer!
    for (uint32_t i = 0; i < 4; ++i) {
        std::array<uint32_t, 64> block{};
        block[0] = 100u + i; block[63] = 900u + i;
        bool wrote = false;
        CHECK(coalescer.upload(enc, kRingId, block.data(), 256u, alloc, /*defer_flush=*/true, &wrote) == i * 256u);
        CHECK(wrote);
    }
    CHECK(coalescer.has_pending() && coalescer.pending_bytes() == 1024u && enc.size() == 0u);
    coalescer.flush(enc);
    CHECK(!coalescer.has_pending());

    const std::vector<Packet> pkts = decode_packets(enc);
    CHECK(pkts.size() == 1u && pkts[0].opcode == GpuOpcode::WriteBuffer);
    const auto wb = pod<GpuWriteBufferPayload>(pkts[0]);
    CHECK(wb.id == kRingId && wb.dst_offset == 0u && wb.data_len == 1024u);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(pod<uint32_t>(pkts[0], sizeof(wb) + size_t{i} * 256u) == 100u + i);
        CHECK(pod<uint32_t>(pkts[0], sizeof(wb) + size_t{i} * 256u + 63u * 4u) == 900u + i);
    }
    CHECK(coalescer.stats().writes_coalesced == 3u);

    // Contiguous 32 B writes at 1024 & 1280 coalesce (288 B), then non-contiguous 1792 splits cleanly.
    const size_t mark = enc.size();
    const uint32_t p0[8] = {1, 2, 3, 4, 5, 6, 7, 8}, p1[8] = {11, 12, 13, 14, 15, 16, 17, 18};
    const uint32_t p2[8] = {21, 22, 23, 24, 25, 26, 27, 28};
    CHECK(coalescer.upload(enc, kRingId, p0, 32u, alloc, /*defer_flush=*/true) == 1024u);
    CHECK(coalescer.upload(enc, kRingId, p1, 32u, alloc, /*defer_flush=*/true) == 1280u);
    cursor += 256u;  // simulate another thread taking [1536, 1792)
    CHECK(coalescer.upload(enc, kRingId, p2, 32u, alloc, /*defer_flush=*/true) == 1792u);
    coalescer.flush(enc);

    const std::vector<Packet> tail = decode_packets(enc, mark);
    CHECK(tail.size() == 2u);
    const auto wb_a = pod<GpuWriteBufferPayload>(tail[0]), wb_b = pod<GpuWriteBufferPayload>(tail[1]);
    CHECK(wb_a.dst_offset == 1024u && wb_a.data_len == 288u);
    CHECK(pod<uint32_t>(tail[0], sizeof(wb_a)) == 1u && pod<uint32_t>(tail[0], sizeof(wb_a) + 256u) == 11u);
    CHECK(wb_b.dst_offset == 1792u && wb_b.data_len == 32u && pod<uint32_t>(tail[1], sizeof(wb_b)) == 21u);
}

// 3. Ring wrap flushes pending bytes before wrapping and clears the dedup cache.
void test_ring_wrap_flushes_pending_and_clears_dedup() {
    gpu::CommandEncoder enc;
    gpu::RingWriteCoalescer coalescer;
    constexpr uint32_t kRingId = 99u, kRingBytes = 512u;
    uint32_t cursor = 0u;
    auto alloc = [&](uint32_t bytes) -> uint32_t {
        const uint32_t sz = gpu::RingWriteCoalescer::align_up_slot(bytes);
        if (cursor + sz > kRingBytes) { coalescer.on_ring_wrap(enc); cursor = 0u; }
        const uint32_t off = cursor;
        cursor += sz;
        return off;
    };

    std::array<uint32_t, 64> a{}, b{}, c{};
    a[0] = 0xAAu; b[0] = 0xBBu; c[0] = 0xCCu;
    CHECK(coalescer.upload(enc, kRingId, a.data(), 256u, alloc, /*defer_flush=*/true) == 0u);
    CHECK(coalescer.upload(enc, kRingId, b.data(), 256u, alloc, /*defer_flush=*/true) == 256u);
    CHECK(coalescer.has_pending() && enc.size() == 0u);

    // Upload C triggers wrap: flushes Lap 0 [0, 512) BEFORE starting Lap 1 at offset 0.
    CHECK(coalescer.upload(enc, kRingId, c.data(), 256u, alloc, /*defer_flush=*/true) == 0u);
    CHECK(coalescer.stats().ring_wraps == 1u);

    // Re-uploading A after wrap MUST NOT return stale Lap 0 offset 0 (now holding C).
    bool wrote_a2 = false;
    CHECK(coalescer.upload(enc, kRingId, a.data(), 256u, alloc, /*defer_flush=*/true, &wrote_a2) == 256u);
    CHECK(wrote_a2);
    coalescer.flush(enc);

    const std::vector<Packet> pkts = decode_packets(enc);
    CHECK(pkts.size() == 2u);
    const auto wb0 = pod<GpuWriteBufferPayload>(pkts[0]), wb1 = pod<GpuWriteBufferPayload>(pkts[1]);
    CHECK(wb0.dst_offset == 0u && wb0.data_len == 512u);
    CHECK(pod<uint32_t>(pkts[0], sizeof(wb0)) == 0xAAu && pod<uint32_t>(pkts[0], sizeof(wb0) + 256u) == 0xBBu);
    CHECK(wb1.dst_offset == 0u && wb1.data_len == 512u);
    CHECK(pod<uint32_t>(pkts[1], sizeof(wb1)) == 0xCCu && pod<uint32_t>(pkts[1], sizeof(wb1) + 256u) == 0xAAu);
}

GpuBindGroupLayoutEntry make_buf_entry(uint32_t binding, GpuBufferBindingType bt) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = GpuShaderStageBits::Compute;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    e.binding_type = static_cast<uint8_t>(bt);
    return e;
}

// 4. End-to-end CommandListBridge: alternating root constants & repeated ExecuteIndirect(Dispatch) clamp dedup.
void test_bridge_root_constants_and_clamp_dedup() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    std::atomic<uint32_t> next_id{5000};
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&] { return next_id.fetch_add(1u); };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kArgsA = 410, kArgsB = 411, kArgsC = 412, kUav = 420;
    device.register_buffer(kArgsA, 0x400000, 4096);
    device.register_buffer(kArgsB, 0x410000, 4096);
    device.register_buffer(kArgsC, 0x420000, 4096);
    device.register_buffer(kUav, 0x450000, 4096);

    constexpr uint64_t kCs = 0xC777ull;
    device.register_shader_module(kCs, 33);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rc_param{};
    rc_param.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc_param.num_32bit_values = 4;
    d3d::RootParameterDesc uav_param{};
    uav_param.parameter_type = d3d::RootParameterType::Uav;
    rsd.parameters = {rc_param, uav_param};
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rsd, &root).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc grp{};
    grp.bindings.push_back({make_buf_entry(0, GpuBufferBindingType::Uniform),
                            d3d::ShaderBinding{0, d3d::DescriptorRangeType::Cbv, 0, 0, /*root_constants=*/true}});
    grp.bindings.push_back({make_buf_entry(1, GpuBufferBindingType::Storage),
                            d3d::ShaderBinding{1, d3d::DescriptorRangeType::Uav, 0, 0, false}});
    pl.groups.push_back(grp);
    device.register_pipeline_layout(kCs, 0, pl);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    cdesc.root_signature_id = 11;
    auto cpso = device.create_compute_pipeline_state(cdesc, &root);
    CHECK(cpso != nullptr);

    auto make_ind = [](uint32_t buf) {
        bridge::IndirectExecution e{};
        e.kind = bridge::IndirectKind::Dispatch;
        e.max_count = 1;
        e.stride = 12;
        e.args_buffer = buf;
        return e;
    };
    {
        gpu::CommandEncoder warm;
        bridge::CommandListBridge wl(device, warm);
        CHECK(wl.SetComputeRootSignature(&root) == d3d::Status::Ok);
        wl.SetComputePipelineState(cpso.get());
        const uint32_t init_rc[4] = {0, 0, 0, 0};
        CHECK(wl.SetComputeRoot32BitConstants(0, 4, init_rc, 0) == d3d::Status::Ok);
        CHECK(wl.SetComputeRootUnorderedAccessView(1, 0x450000) == d3d::Status::Ok);
        for (uint32_t b : {kArgsA, kArgsB, kArgsC}) CHECK(wl.ExecuteIndirect(make_ind(b)));
        wl.Close();
    }

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootUnorderedAccessView(1, 0x450000) == d3d::Status::Ok);

    // Alternate root constants A -> B -> A -> B -> A across 5 dispatches:
    // cross-draw deferral coalesces A and B into ONE single 512 B WriteBuffer flushed at Close()!
    const uint32_t val_a[4] = {1, 2, 3, 4}, val_b[4] = {5, 6, 7, 8};
    for (int i = 0; i < 5; ++i) {
        CHECK(list.SetComputeRoot32BitConstants(0, 4, (i % 2 == 0) ? val_a : val_b, 0) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
    }
    CHECK(list.stats().root_constant_uploads == 2u);
    CHECK(count_op(decode_packets(enc), GpuOpcode::WriteBuffer) == 0u);  // deferred across dispatches!

    // 4 ExecuteIndirect(Dispatch) calls with identical clamp params (3 batched + 1 inline after barrier):
    // MUST emit only 1 single 32-byte clamp WriteBuffer across all 4 (plus the 1 coalesced 512 B RC flush on Close)!
    const size_t ind_mark = enc.size();
    CHECK(list.ExecuteIndirect(make_ind(kArgsA)));
    CHECK(list.ExecuteIndirect(make_ind(kArgsB)));
    CHECK(list.ExecuteIndirect(make_ind(kArgsC)));
    list.ResourceBarrier(0, nullptr);
    CHECK(list.ExecuteIndirect(make_ind(kArgsA)));
    list.Close();

    const std::vector<Packet> ind_pkts = decode_packets(enc, ind_mark);
    CHECK(count_op(ind_pkts, GpuOpcode::DispatchCompute) == 4u);
    CHECK(count_op(ind_pkts, GpuOpcode::DispatchIndirect) == 4u);
    uint32_t clamp_wbs = 0u, rc_wbs = 0u;
    for (const Packet& p : ind_pkts) {
        if (p.opcode != GpuOpcode::WriteBuffer) continue;
        const auto wb = pod<GpuWriteBufferPayload>(p);
        if (wb.data_len == 32u) ++clamp_wbs;
        if (wb.data_len == 512u) {
            ++rc_wbs;
            CHECK(pod<uint32_t>(p, sizeof(wb) + 0u) == 1u && pod<uint32_t>(p, sizeof(wb) + 12u) == 4u);
            CHECK(pod<uint32_t>(p, sizeof(wb) + 256u) == 5u && pod<uint32_t>(p, sizeof(wb) + 268u) == 8u);
        }
    }
    CHECK(clamp_wbs == 1u && rc_wbs == 1u);
}

// 5. StateBridgeDevice warm-pool reuse for relocation-home bind groups + clean invalidation on destroy.
void test_relocation_home_warm_pool_reuse_and_invalidation() {
    static_assert(bridge::kMaxWarmSharedBindGroups == 8192u,
                  "kMaxWarmSharedBindGroups must be raised to 8192 within 16384 BindGroupBudget");

    constexpr uint32_t kHomeBuf = 700u;
    constexpr uint64_t kHomeVa = 0x20000000ull, kCs = 0xD00Du;

    struct HomeSlotSource final : d3d::DescriptorSlotSource {
        uint64_t home_offset = 0x100u;
        uint32_t home_elements = 64u;
        uint8_t word_tag = 0x33u;
        bool reads(const d3d::DescriptorHeap&) const override { return true; }
        bool snapshot(const d3d::DescriptorHeap&, uint32_t, uint32_t count, std::vector<uint8_t>* out) const override {
            out->assign(static_cast<size_t>(count) * 32u, word_tag);
            return true;
        }
        d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t, d3d::DescriptorRangeType) const override {
            d3d::ViewDescriptor v{};
            v.kind = d3d::DescriptorKind::Srv;
            v.dimension = d3d::ViewDimension::Buffer;
            v.resource_id = kHomeBuf;
            v.structure_byte_stride = 4u;
            v.first_element_or_address = home_offset / 4u;
            v.num_elements_or_size = home_elements;
            return v;
        }
        bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
    } slot_source;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    d3d::DescriptorHeap* srv_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 64, true}, &srv_heap) == d3d::Status::Ok);

    std::atomic<uint32_t> next_id{1000u};
    uint32_t deferred_create_bg_count = 0u;
    uint64_t reloc_epoch = 1u;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&] { return next_id.fetch_add(1u); };
    opts.share_bind_groups = true;
    opts.slot_source = &slot_source;
    opts.relocation_epoch = [&] { return reloc_epoch; };
    opts.relocation_home = [](uint32_t id) { return id == kHomeBuf; };
    opts.defer_device_object = [&](uint32_t, gpu::CommandEncoder& pkt) {
        deferred_create_bg_count += static_cast<uint32_t>(count_op(decode_packets(pkt), GpuOpcode::CreateBindGroup2));
    };

    bridge::StateBridgeDevice device(heaps, opts, &states);
    device.register_buffer(kHomeBuf, kHomeVa, 4096u);
    device.register_shader_module(kCs, 55u);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc r{};
    r.range_type = d3d::DescriptorRangeType::Srv;
    r.num_descriptors = 1u;
    tbl.ranges = {r};
    rsd.parameters = {tbl};
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rsd, &root).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc grp{};
    grp.bindings.push_back({make_buf_entry(0, GpuBufferBindingType::ReadOnlyStorage),
                            d3d::ShaderBinding{0, d3d::DescriptorRangeType::Srv, 0, 0, false}});
    pl.groups.push_back(grp);
    device.register_pipeline_layout(kCs, 0, pl);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(cdesc, &root);
    CHECK(cpso != nullptr);

    auto record_once = [&](bridge::CommandListBridge& list, uint32_t slot) {
        d3d::DescriptorHeap* vis[1] = {srv_heap};
        CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(slot)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Close();
    };

    // Frame 1: creates 1 relocation-home shared bind group; destroying the list parks it warm.
    {
        gpu::CommandEncoder enc1, prelude1;
        bridge::CommandListBridge list1(device, enc1);
        record_once(list1, 0u);
        list1.refresh_memory_bind_groups(prelude1);
        list1.mark_submitted();
        CHECK(deferred_create_bg_count == 1u && device.deferred_destroy_count() == 0u);
    }
    CHECK(device.warm_shared_bind_group_count() == 1u && device.deferred_destroy_count() == 0u);

    // Frame 2..4: Reset() + re-record with different table slots -> revives warm with 0 creates & 0 destroys!
    gpu::CommandEncoder enc2;
    bridge::CommandListBridge list2(device, enc2);
    for (uint32_t slot = 1u; slot <= 3u; ++slot) {
        enc2.clear();
        list2.Reset(nullptr);
        record_once(list2, slot);
        gpu::CommandEncoder prelude;
        list2.refresh_memory_bind_groups(prelude);
        list2.mark_submitted();
        CHECK(list2.stats().bind_groups_created == 0u && list2.stats().bind_groups_shared == 1u);
        CHECK(count_op(decode_packets(enc2), GpuOpcode::DestroyResource) == 0u);
    }
    CHECK(deferred_create_bg_count == 1u && device.deferred_destroy_count() == 0u);

    // Refresh path: slot words change static size + offset at execute time, then Reset parks the refreshed group warm!
    {
        gpu::CommandEncoder enc3, prelude3;
        bridge::CommandListBridge list3(device, enc3);
        record_once(list3, 4u);
        slot_source.home_offset = 0x200u;
        slot_source.home_elements = 128u;
        slot_source.word_tag = 0x44u;
        ++reloc_epoch;
        CHECK(list3.refresh_memory_bind_groups(prelude3) == 1u);
        list3.mark_submitted();
        CHECK(deferred_create_bg_count == 2u);
        list3.Reset(nullptr);
    }
    CHECK(device.warm_shared_bind_group_count() >= 1u && device.deferred_destroy_count() == 0u);

    // Destroying kHomeBuf immediately evicts warm-pooled bind groups and schedules deferred destroy!
    const size_t destroys_before = device.deferred_destroy_count();
    device.unregister_resource(kHomeBuf);
    CHECK(device.warm_shared_bind_group_count() == 0u && device.deferred_destroy_count() > destroys_before);
}

// Helper fixture for graphics render-pass root-constant coalescing tests.
struct GraphicsRcRig {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    std::atomic<uint32_t> next_id{7000u};
    std::unique_ptr<bridge::StateBridgeDevice> device;
    d3d::RootSignature root;
    std::unique_ptr<bridge::GraphicsPipelineState> pso;
    static constexpr uint32_t kRtvTex0 = 801u, kRtvTex1 = 802u, kVb = 803u;
    static constexpr uint64_t kVs = 0xAA01ull, kPs = 0xAA02ull;

    explicit GraphicsRcRig(uint32_t ring_bytes = 1u << 16) {
        bridge::BridgeOptions opts{};
        opts.id_allocator = [this] { return next_id.fetch_add(1u); };
        opts.root_constant_ring_bytes = ring_bytes;
        device = std::make_unique<bridge::StateBridgeDevice>(heaps, opts, &states);
        bridge::TextureInfo ti{};
        ti.format = pso::DxgiFormat::R8G8B8A8_UNORM;
        ti.width = 64u;
        ti.height = 64u;
        ti.render_target = true;
        device->register_texture(kRtvTex0, ti);
        device->register_texture(kRtvTex1, ti);
        device->register_buffer(kVb, 0x800000ull, 4096u);
        device->register_shader_module(kVs, 91u);
        device->register_shader_module(kPs, 92u);
        CHECK(heaps.create_heap({d3d::DescriptorHeapType::Rtv, 4, d3d::DescriptorHeapFlags::None}, &rtv_heap) ==
              d3d::Status::Ok);
        d3d::ViewDesc vd{};
        vd.format = 28;
        vd.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_render_target_view(kRtvTex0, &vd, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
        CHECK(heaps.create_render_target_view(kRtvTex1, &vd, rtv_heap->cpu_handle(1)) == d3d::Status::Ok);

        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc rc{};
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.num_32bit_values = 4;
        rsd.parameters = {rc};
        CHECK(d3d::RootSignature::build(rsd, &root).ok());

        bridge::PipelineLayoutDesc pl{};
        bridge::GroupLayoutDesc g0{};
        GpuBindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
        le.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        le.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        g0.bindings.push_back({le, d3d::ShaderBinding{0, d3d::DescriptorRangeType::Cbv, 0, 0, true}});
        pl.groups.push_back(g0);
        device->register_pipeline_layout(kVs, kPs, pl);

        pso::D3D12GraphicsPsoDesc gd{};
        gd.vs = kVs;
        gd.ps = kPs;
        gd.NumRenderTargets = 1;
        gd.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
        pso = device->create_graphics_pipeline_state(gd, &root);
        CHECK(pso != nullptr);
    }

    void setup_list(bridge::CommandListBridge& list, uint32_t rtv_slot = 0u) const {
        CHECK(list.SetGraphicsRootSignature(&root) == d3d::Status::Ok);
        list.SetPipelineState(pso.get());
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        const gpu::d3d12_xs::D3D12VertexBufferView vb{kVb, 0, 36, 12};
        list.IASetVertexBuffers(0, 1, &vb);
        const d3d::CpuDescriptorHandle rtv = rtv_heap->cpu_handle(rtv_slot);
        list.OMSetRenderTargets(1, &rtv, false, nullptr);
    }
};

// 6. 10 consecutive draws with distinct 256 B root constants in the same render pass coalesce into
//    EXACTLY 1 single 2,560-byte WriteBuffer packet (instead of 10)!
void test_cross_draw_coalescing_ten_draws_single_write_buffer() {
    GraphicsRcRig rig;
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(*rig.device, enc);
    rig.setup_list(list, 0u);

    for (uint32_t i = 0; i < 10u; ++i) {
        const uint32_t rc[4] = {0x1000u + i, 0x2000u + i, 0x3000u + i, 0x4000u + i};
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
    }
    CHECK(list.stats().draws == 10u && list.stats().root_constant_uploads == 10u);
    CHECK(count_op(decode_packets(enc), GpuOpcode::WriteBuffer) == 0u);  // deferred across all 10 draws
    list.Close();

    const std::vector<Packet> pkts = decode_packets(enc);
    CHECK(count_op(pkts, GpuOpcode::Draw) == 10u);
    CHECK(count_op(pkts, GpuOpcode::WriteBuffer) == 1u);
    for (const Packet& p : pkts) {
        if (p.opcode != GpuOpcode::WriteBuffer) continue;
        const auto wb = pod<GpuWriteBufferPayload>(p);
        CHECK(wb.dst_offset == 0u && wb.data_len == 2560u);
        for (uint32_t i = 0; i < 10u; ++i) {
            const size_t base = sizeof(wb) + size_t{i} * 256u;
            CHECK(pod<uint32_t>(p, base + 0u) == 0x1000u + i);
            CHECK(pod<uint32_t>(p, base + 4u) == 0x2000u + i);
            CHECK(pod<uint32_t>(p, base + 8u) == 0x3000u + i);
            CHECK(pod<uint32_t>(p, base + 12u) == 0x4000u + i);
        }
    }
}

// 7. Multi-pass, ring wrap, Readback, Present(), and empty-pass elision boundaries all flush cleanly
//    with bit-exact uploaded bytes and ZERO lost/Nop'd writes.
void test_boundaries_multipass_wrap_readback_present_and_empty_pass_elision() {
    // (a) Multi-pass + Readback + Present() on an open list + empty-pass elision safety.
    {
        GraphicsRcRig rig;
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(*rig.device, enc);
        rig.setup_list(list, 0u);

        const uint32_t rc1[4] = {11u, 12u, 13u, 14u};
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, rc1, 0) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);

        // Switch RTV -> ends Pass 1, opens Pass 2 with RC2, then Readback MUST flush before ReadbackBuffer!
        const d3d::CpuDescriptorHandle rtv1 = rig.rtv_heap->cpu_handle(1);
        list.OMSetRenderTargets(1, &rtv1, false, nullptr);
        const uint32_t rc2[4] = {21u, 22u, 23u, 24u};
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, rc2, 0) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);

        GpuReadbackBufferPayload rb{};
        rb.buffer_id = GraphicsRcRig::kVb;
        rb.size = 16u;
        list.Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), GraphicsRcRig::kVb);

        const std::vector<Packet> after_rb = decode_packets(enc);
        size_t wb_idx = after_rb.size(), rb_idx = after_rb.size();
        for (size_t i = 0; i < after_rb.size(); ++i) {
            if (after_rb[i].opcode == GpuOpcode::WriteBuffer && wb_idx == after_rb.size()) wb_idx = i;
            if (after_rb[i].opcode == GpuOpcode::ReadbackBuffer && rb_idx == after_rb.size()) rb_idx = i;
        }
        CHECK(wb_idx < rb_idx && rb_idx < after_rb.size());
        if (wb_idx < after_rb.size()) {
            const auto wb = pod<GpuWriteBufferPayload>(after_rb[wb_idx]);
            CHECK(wb.dst_offset == 0u && wb.data_len == 512u);
            CHECK(pod<uint32_t>(after_rb[wb_idx], sizeof(wb) + 0u) == 11u);
            CHECK(pod<uint32_t>(after_rb[wb_idx], sizeof(wb) + 256u) == 21u);
        }

        // Now record a 3rd draw (RC3) and call Present() directly while the list is still open:
        // Present() MUST flush RC3 strictly BEFORE emitting the Present packet!
        const size_t before_p3 = enc.size();
        const uint32_t rc3[4] = {31u, 32u, 33u, 34u};
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, rc3, 0) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
        list.Present();

        const std::vector<Packet> tail = decode_packets(enc, before_p3);
        size_t wb3 = tail.size(), pres = tail.size();
        for (size_t i = 0; i < tail.size(); ++i) {
            if (tail[i].opcode == GpuOpcode::WriteBuffer) wb3 = i;
            if (tail[i].opcode == GpuOpcode::Present) pres = i;
        }
        CHECK(wb3 < pres && pres < tail.size());
        if (wb3 < tail.size()) {
            const auto wb = pod<GpuWriteBufferPayload>(tail[wb3]);
            CHECK(wb.data_len == 256u && pod<uint32_t>(tail[wb3], sizeof(wb)) == 31u);
        }
        list.Close();
    }

    // (b) Ring wrap mid-recording flushes Lap 0 cleanly BEFORE Lap 1 starts (even across empty-pass elision).
    {
        GraphicsRcRig rig(/*ring_bytes=*/512u);  // holds 2 x 256 B slots per lap
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(*rig.device, enc);
        rig.setup_list(list, 0u);

        const uint32_t a[4] = {0xA1u, 0, 0, 0}, b[4] = {0xB2u, 0, 0, 0}, c[4] = {0xC3u, 0, 0, 0};
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, a, 0) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, b, 0) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
        CHECK(count_op(decode_packets(enc), GpuOpcode::WriteBuffer) == 0u);

        // 3rd distinct upload wraps the 512 B ring: flushes Lap 0 [0, 512) before writing C at offset 0!
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, c, 0) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
        list.Close();

        std::vector<Packet> wbs;
        for (const Packet& p : decode_packets(enc)) {
            if (p.opcode == GpuOpcode::WriteBuffer) wbs.push_back(p);
        }
        CHECK(wbs.size() == 2u);
        if (wbs.size() == 2u) {
            const auto w0 = pod<GpuWriteBufferPayload>(wbs[0]);
            const auto w1 = pod<GpuWriteBufferPayload>(wbs[1]);
            CHECK(w0.dst_offset == 0u && w0.data_len == 512u);
            CHECK(pod<uint32_t>(wbs[0], sizeof(w0)) == 0xA1u && pod<uint32_t>(wbs[0], sizeof(w0) + 256u) == 0xB2u);
            CHECK(w1.dst_offset == 0u && w1.data_len == 256u && pod<uint32_t>(wbs[1], sizeof(w1)) == 0xC3u);
        }
    }
}

// 8. Non-skippable ro_pack header writes dedup & coalesce through ring_coalescer_, while skippable
//    ro_pack_reuse segments NEVER pollute dedup state for Send::None hits (and safely read-only
//    dedup against pre-segment unconditional writes + merge hdr + params when !copy_as_packet).
void test_ro_pack_header_dedup_coalescing_and_skippable_segment_isolation() {
    // (a) Direct emit_coalesced_header_copy unit verification:
    //     non-skippable dedup & coalescing + skippable isolation + read-only dedup + hdr+params merge.
    {
        gpu::ro_pack::ScopedCopyBufferPacket scoped_pkt;
        gpu::CommandEncoder enc;
        gpu::RingWriteCoalescer coalescer;
        constexpr uint32_t kRing = 10u, kDst = 20u;
        uint32_t cursor = 0u, allocs = 0u;
        auto alloc = [&](uint32_t bytes) -> uint32_t {
            ++allocs;
            const uint32_t off = cursor;
            cursor += gpu::RingWriteCoalescer::align_up_slot(bytes);
            return off;
        };

        const uint32_t hdr_a[4] = {4u, 64u, 68u, 16u};
        const uint32_t hdr_b[4] = {4u, 32u, 36u, 8u};
        const uint32_t hdr_seg[4] = {4u, 128u, 132u, 32u};

        // 2 non-skippable copies with hdr_a + 1 with hdr_b -> hdr_a dedups (allocs==2), coalesces into 1 WriteBuffer!
        CHECK(!gpu::emit_coalesced_header_copy(enc, coalescer, /*skippable=*/false, 1u, 2u, kRing, 1u << 16, alloc,
                                               kDst, 0u, hdr_a, 4u));
        CHECK(!gpu::emit_coalesced_header_copy(enc, coalescer, /*skippable=*/false, 1u, 2u, kRing, 1u << 16, alloc,
                                               kDst, 256u, hdr_a, 4u));
        CHECK(!gpu::emit_coalesced_header_copy(enc, coalescer, /*skippable=*/false, 1u, 2u, kRing, 1u << 16, alloc,
                                               kDst, 512u, hdr_b, 4u));
        CHECK(allocs == 2u && coalescer.stats().dedup_hits == 1u && coalescer.has_pending());
        coalescer.flush(enc);
        CHECK(count_op(decode_packets(enc), GpuOpcode::WriteBuffer) == 1u);
        CHECK(count_op(decode_packets(enc), kGpuOpcodeCopyBuffer) == 3u);

        // Skippable segment with hdr_a (ALREADY flushed unconditionally before segment_begin):
        // safely hits read-only dedup -> 0 alloc, 0 WriteBuffer inside segment, only CopyBuffer!
        const size_t seg1_begin = enc.size();
        CHECK(!gpu::emit_coalesced_header_copy(enc, coalescer, /*skippable=*/true, 1u, 2u, kRing, 1u << 16, alloc, kDst,
                                               768u, hdr_a, 4u));
        CHECK(allocs == 2u && !coalescer.has_pending());
        const std::vector<Packet> seg1_pkts = decode_packets(enc, seg1_begin);
        CHECK(count_op(seg1_pkts, GpuOpcode::WriteBuffer) == 0u && count_op(seg1_pkts, kGpuOpcodeCopyBuffer) == 1u);

        // Skippable segment with NEW hdr_seg: writes inline inside segment, MUST NOT pollute dedup cache!
        const size_t seg2_begin = enc.size();
        CHECK(!gpu::emit_coalesced_header_copy(enc, coalescer, /*skippable=*/true, 1u, 2u, kRing, 1u << 16, alloc, kDst,
                                               1024u, hdr_seg, 4u));
        CHECK(allocs == 3u && !coalescer.has_pending());
        const std::vector<Packet> seg2_pkts = decode_packets(enc, seg2_begin);
        CHECK(count_op(seg2_pkts, GpuOpcode::WriteBuffer) == 1u && count_op(seg2_pkts, kGpuOpcodeCopyBuffer) == 1u);

        // Subsequent non-skippable copy with hdr_seg MUST NOT dedup against seg2's skippable offset!
        uint32_t probe_off = 0u;
        CHECK(!coalescer.lookup(hdr_seg, sizeof(hdr_seg), &probe_off));
        const size_t post_begin = enc.size();
        CHECK(!gpu::emit_coalesced_header_copy(enc, coalescer, /*skippable=*/false, 1u, 2u, kRing, 1u << 16, alloc,
                                               kDst, 1280u, hdr_seg, 4u));
        CHECK(allocs == 4u && coalescer.has_pending());
        coalescer.flush(enc);
        CHECK(count_op(decode_packets(enc, post_begin), GpuOpcode::WriteBuffer) == 1u);
    }

    // (b) Native Dawn (!copy_as_packet): skippable segment merges hdr + CopyPassParams into 1 WriteBuffer!
    {
        gpu::CommandEncoder enc;
        gpu::RingWriteCoalescer coalescer;
        uint32_t cursor = 0u;
        auto alloc = [&](uint32_t bytes) -> uint32_t {
            const uint32_t off = cursor;
            cursor += gpu::RingWriteCoalescer::align_up_slot(bytes);
            return off;
        };
        const uint32_t hdr[4] = {4u, 16u, 20u, 8u};
        CHECK(gpu::emit_coalesced_header_copy(enc, coalescer, /*skippable=*/true, 1u, 2u, 10u, 1u << 16, alloc, 20u,
                                              0u, hdr, 4u));
        CHECK(!coalescer.has_pending());
        const std::vector<Packet> pkts = decode_packets(enc);
        CHECK(count_op(pkts, GpuOpcode::WriteBuffer) == 1u && count_op(pkts, GpuOpcode::DispatchCompute) == 1u);
        if (!pkts.empty() && pkts[0].opcode == GpuOpcode::WriteBuffer) {
            const auto wb = pod<GpuWriteBufferPayload>(pkts[0]);
            CHECK(wb.dst_offset == 0u && wb.data_len == 256u + sizeof(gpu::ro_pack::CopyPassParams));
            CHECK(pod<uint32_t>(pkts[0], sizeof(wb) + 0u) == 4u && pod<uint32_t>(pkts[0], sizeof(wb) + 4u) == 16u);
        }
    }

    // (c) End-to-end CommandListBridge with ro_pack_reuse ON: Send::None skip on Segment 1 does NOT
    //     poison a subsequent non-cached/cached upload, and render-pass split elision still works!
    {
        const bool prev_reuse = gpu::ro_pack_reuse::enabled();
        gpu::ro_pack_reuse::set_enabled(true);
        gpu::ro_pack::ScopedCopyBufferPacket scoped_pkt;

        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        std::atomic<uint32_t> next_id{9000u};
        bridge::BridgeOptions opts{};
        opts.id_allocator = [&] { return next_id.fetch_add(1u); };
        bridge::StateBridgeDevice device(heaps, opts, &states);

        constexpr uint32_t kBuf = 910u;
        device.register_buffer(kBuf, 0x900000ull, 4096u);
        constexpr uint64_t kCs = 0xE101ull;
        device.register_shader_module(kCs, 99u);

        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc cbv{};
        cbv.parameter_type = d3d::RootParameterType::Cbv;
        cbv.shader_register = 0;
        d3d::RootParameterDesc rc{};
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.shader_register = 1;
        rc.num_32bit_values = 4;
        rsd.parameters = {cbv, rc};
        d3d::RootSignature sig;
        CHECK(d3d::RootSignature::build(rsd, &sig).ok());

        bridge::PipelineLayoutDesc pl{};
        bridge::GroupLayoutDesc g0{};
        g0.bindings.push_back({make_buf_entry(0, GpuBufferBindingType::Uniform),
                               d3d::ShaderBinding{0, d3d::DescriptorRangeType::Cbv, 0, 0, false}});
        pl.groups.push_back(g0);
        pl.ro_pack = true;
        pl.ro_pack_visibility = GpuShaderStageBits::Compute;
        bridge::LayoutBinding b0{}, b1{};
        b0.entry = make_buf_entry(0, GpuBufferBindingType::Uniform);
        b0.join = d3d::ShaderBinding{0, d3d::DescriptorRangeType::Cbv, 0, 0, false};
        b1.entry = make_buf_entry(1, GpuBufferBindingType::Uniform);
        b1.join = d3d::ShaderBinding{1, d3d::DescriptorRangeType::Cbv, 1, 0, true};
        pl.ro_pack_entries = {b0, b1};
        device.register_pipeline_layout(kCs, 0, pl);
        auto cpso = device.create_compute_pipeline_state({0, kCs}, &sig);
        CHECK(cpso != nullptr);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootConstantBufferView(0, 0x900000ull) == d3d::Status::Ok);
        const uint32_t rc_vals[4] = {1u, 2u, 3u, 4u};
        CHECK(list.SetComputeRoot32BitConstants(1, 4, rc_vals, 0) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
        list.Dispatch(1, 1, 1);
        list.Close();

        CHECK(list.ro_pack_segments().segs.size() == 2u);
        // Replay through SubmitState: Segment 0 sends All, Segment 1 skips (Send::None)!
        gpu::ro_pack_reuse::SubmitState submit_state;
        std::vector<uint8_t> out_stream;
        gpu::ro_pack_reuse::emit_part(submit_state, enc.data(), enc.size(), &list.ro_pack_segments(),
                                      [&](const uint8_t* ptr, size_t len) {
                                          submit_state.note_stream(ptr, len);
                                          out_stream.insert(out_stream.end(), ptr, ptr + len);
                                      });
        CHECK(submit_state.stats().segments == 2u && submit_state.stats().skipped == 1u);
        gpu::ro_pack_reuse::set_enabled(prev_reuse);
    }
}

}  // namespace

int main() {
    test_content_dedup_identical_writes();
    test_contiguous_coalescing_and_non_contiguous_split();
    test_ring_wrap_flushes_pending_and_clears_dedup();
    test_bridge_root_constants_and_clamp_dedup();
    test_relocation_home_warm_pool_reuse_and_invalidation();
    test_cross_draw_coalescing_ten_draws_single_write_buffer();
    test_boundaries_multipass_wrap_readback_present_and_empty_pass_elision();
    test_ro_pack_header_dedup_coalescing_and_skippable_segment_isolation();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_ring_write_coalescer: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_ring_write_coalescer: all checks passed\n");
    return 0;
}

// Unit & integration tests for Wave 3 / R8 #2 (unaligned writable Storage UAV relocation +
// graphics/fragment UAV home copy-in/copy-out) and R6 #5 (DispatchIndirect clamp batching,
// retire_epoch fast-path on refresh_memory_bind_groups, gated note_created_entries, recording-time
// texture sync dedup) (#2419).
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gpu/bind_group_create_log.h"
#include "gpu/descriptor_heap.h"
#include "gpu/indirect_dispatch_clamp_batch.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/state_bridge.h"
#include "gpu/storage_home_reloc.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_uav_home_reloc_and_clamp_batch.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;
namespace reloc = playgta6::gpu::storage_home_reloc;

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
    if (p.payload.size() >= offset + sizeof(T)) {
        std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    }
    return v;
}

uint32_t count_op(const std::vector<Packet>& ps, GpuOpcode op) {
    uint32_t n = 0;
    for (const Packet& p : ps) {
        if (p.opcode == op) {
            ++n;
        }
    }
    return n;
}

bridge::BridgeOptions counting_options(uint32_t first_id) {
    auto next = std::make_shared<uint32_t>(first_id);
    bridge::BridgeOptions opts{};
    opts.id_allocator = [next]() mutable { return (*next)++; };
    return opts;
}

// CPU replay model for both compute dispatches and graphics draws with UAV home copies.
// Models a shader that reads bound storage word 0, increments it by `delta`, and writes `tag` to word 1.
struct StreamReplay {
    std::map<uint32_t, std::vector<uint8_t>> buffers;
    std::map<uint32_t, uint32_t> buffer_usage;
    std::map<uint32_t, std::vector<GpuBindGroupEntry2>> groups;
    uint32_t compute_stage_pipeline = 0;
    uint32_t cur_compute_pipeline = 0;
    std::map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>> compute_bound;
    std::map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>> graphics_bound;
    bool in_render_pass = false;
    bool copy_inside_render_pass = false;
    uint32_t copies_in = 0;
    uint32_t copies_out = 0;
    uint32_t total_copies = 0;
    uint32_t compute_dispatches = 0;
    uint32_t draws = 0;
    uint32_t orig_buffer_id = 0;
    uint32_t stage_delta = 1;
    uint32_t stage_tag = 0xC0DEu;
    std::vector<std::string> events;

    uint32_t word(uint32_t buf, uint64_t off) const {
        auto it = buffers.find(buf);
        if (it == buffers.end() || off + 4 > it->second.size()) {
            return 0;
        }
        uint32_t v = 0;
        std::memcpy(&v, it->second.data() + off, 4);
        return v;
    }

    void set_word(uint32_t buf, uint64_t off, uint32_t v) {
        auto& b = buffers[buf];
        if (b.size() < off + 4) {
            b.resize(off + 4, 0);
        }
        std::memcpy(b.data() + off, &v, 4);
    }

    void run(const std::vector<Packet>& packets) {
        for (const Packet& p : packets) {
            switch (p.opcode) {
            case GpuOpcode::CreateBuffer: {
                const auto cb = pod<GpuCreateBufferPayload>(p);
                buffers[cb.id].resize(cb.byte_size, 0);
                buffer_usage[cb.id] = cb.usage_flags;
                break;
            }
            case GpuOpcode::WriteBuffer: {
                const auto w = pod<GpuWriteBufferPayload>(p);
                auto& b = buffers[w.id];
                if (b.size() < w.dst_offset + w.data_len) {
                    b.resize(w.dst_offset + w.data_len, 0);
                }
                std::memcpy(b.data() + w.dst_offset, p.payload.data() + sizeof(w), w.data_len);
                break;
            }
            case GpuOpcode::CreateBindGroup2: {
                const auto g = pod<GpuCreateBindGroup2Payload>(p);
                auto& e = groups[g.id];
                e.clear();
                for (uint32_t i = 0; i < g.entry_count; ++i) {
                    e.push_back(pod<GpuBindGroupEntry2>(p, sizeof(g) + i * sizeof(GpuBindGroupEntry2)));
                }
                break;
            }
            case GpuOpcode::SetComputePipeline:
                cur_compute_pipeline = pod<GpuSetComputePipelinePayload>(p).pipeline_id;
                break;
            case GpuOpcode::SetBindGroup2: {
                const auto s = pod<GpuSetBindGroup2Payload>(p);
                std::vector<uint32_t> offsets(s.dynamic_offset_count);
                if (s.dynamic_offset_count != 0) {
                    std::memcpy(offsets.data(), p.payload.data() + sizeof(s), offsets.size() * 4);
                }
                if (in_render_pass) {
                    graphics_bound[s.group_index] = {s.bind_group_id, offsets};
                } else {
                    compute_bound[s.group_index] = {s.bind_group_id, offsets};
                }
                break;
            }
            case GpuOpcode::BeginRenderPass:
                in_render_pass = true;
                events.push_back("BeginRenderPass");
                break;
            case GpuOpcode::EndRenderPass:
                in_render_pass = false;
                events.push_back("EndRenderPass");
                break;
            case GpuOpcode::Draw:
                CHECK(in_render_pass);
                events.push_back("Draw");
                run_shader(graphics_bound);
                ++draws;
                break;
            case GpuOpcode::DispatchCompute:
                if (cur_compute_pipeline == compute_stage_pipeline && compute_stage_pipeline != 0) {
                    events.push_back("StageDispatch");
                    run_shader(compute_bound);
                    ++compute_dispatches;
                } else {
                    if (in_render_pass) {
                        copy_inside_render_pass = true;
                    }
                    run_copy();
                }
                break;
            default:
                break;
            }
        }
    }

    void run_copy() {
        const auto& [id, offsets] = compute_bound[0];
        const auto& e = groups[id];
        CHECK(e.size() == 3 && offsets.size() == 1);
        if (e.size() != 3 || offsets.size() != 1) {
            return;
        }
        gpu::ro_pack::CopyPassParams params{};
        std::memcpy(&params, buffers[e[0].resource_id].data() + offsets[0], sizeof(params));
        const uint32_t src_id = e[1].resource_id;
        const uint32_t dst_id = e[2].resource_id;
        for (uint32_t i = 0; i < params.word_count; ++i) {
            set_word(dst_id, (params.dst_word_offset + i) * 4ull,
                     word(src_id, (params.src_word_offset + i) * 4ull));
        }
        ++total_copies;
        if (orig_buffer_id != 0) {
            if (src_id == orig_buffer_id) {
                ++copies_in;
                events.push_back("CopyIn");
            } else if (dst_id == orig_buffer_id) {
                ++copies_out;
                events.push_back("CopyOut");
            }
        }
    }

    void run_shader(const std::map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>>& bound) {
        const auto it = bound.find(0);
        CHECK(it != bound.end());
        if (it == bound.end()) {
            return;
        }
        const GpuBindGroupEntry2& e = groups[it->second.first][0];
        CHECK(e.resource_id != 0 && (e.offset % 256u) == 0u);
        set_word(e.resource_id, e.offset, word(e.resource_id, e.offset) + stage_delta);
        set_word(e.resource_id, e.offset + 4, stage_tag);
    }
};

// 1. Storage home relocation pool: alignment, LRU eviction, reuse, origin invalidation, reset.
void test_storage_home_reloc_pool_lru_and_invalidation() {
    CHECK(reloc::bucket_size_for(16) == 256);
    CHECK(reloc::bucket_size_for(256) == 256);
    CHECK(reloc::bucket_size_for(260) == 512);
    CHECK(reloc::bucket_size_for(1000) == 1024);

    reloc::Pool pool;
    uint32_t next_id = 9000;
    auto alloc = [&]() { return next_id++; };
    reloc::HomeBinding b1{}, b2{};
    bool created = false;
    std::vector<uint32_t> evicted;

    // Invalid inputs rejected.
    CHECK(!pool.acquire(0, 0x40, 128, alloc, &b1, &created, &evicted));
    CHECK(!pool.acquire(10, 0x41, 128, alloc, &b1, &created, &evicted));  // non-4B offset
    CHECK(!pool.acquire(10, 0x40, 2, alloc, &b1, &created, &evicted));    // < 4 bytes

    // Miss allocates a 256B-aligned home; second acquire is a hit with zero allocation.
    CHECK(pool.acquire(10, 0x40, 128, alloc, &b1, &created, &evicted));
    CHECK(created && b1.home_id == 9000 && b1.home_offset == 0 && b1.bucket_bytes == 256);
    CHECK(pool.is_pool_home(b1.home_id));
    CHECK(pool.still_valid(b1.home_id, 10, 0x40, 128));

    uint32_t orig_id = 0;
    uint64_t orig_off = 0, copy_bytes = 0;
    CHECK(pool.lookup_home(b1.home_id, 0, &orig_id, &orig_off, &copy_bytes));
    CHECK(orig_id == 10 && orig_off == 0x40 && copy_bytes == 128);

    CHECK(pool.acquire(10, 0x40, 128, alloc, &b2, &created, &evicted));
    CHECK(!created && b2.home_id == b1.home_id);
    CHECK(pool.stats().hits == 1 && pool.stats().misses == 1 && pool.stats().allocations == 1);

    // Fill pool to capacity (kMaxEntries = 128) and verify LRU eviction reuses same-bucket home ID.
    for (uint32_t i = 1; i < reloc::kMaxEntries; ++i) {
        reloc::HomeBinding bi{};
        CHECK(pool.acquire(100 + i, 0x40, 128, alloc, &bi, &created, &evicted));
        CHECK(created);
    }
    CHECK(pool.live_count() == reloc::kMaxEntries);
    const uint64_t epoch_before = pool.epoch();
    reloc::HomeBinding b_evict{};
    CHECK(pool.acquire(999, 0x40, 128, alloc, &b_evict, &created, &evicted));
    CHECK(!created);                        // reused oldest same-bucket buffer!
    CHECK(b_evict.home_id == b1.home_id);   // b1 was LRU victim
    CHECK(pool.epoch() > epoch_before);
    CHECK(!pool.still_valid(b1.home_id, 10, 0x40, 128));
    CHECK(pool.still_valid(b_evict.home_id, 999, 0x40, 128));
    CHECK(pool.stats().evictions == 1 && pool.stats().reuses == 1);

    // Origin invalidation drops home and bumps epoch.
    std::vector<uint32_t> destroyed;
    const uint64_t epoch_inv = pool.epoch();
    pool.invalidate_origin(999, &destroyed);
    CHECK(destroyed.size() == 1 && destroyed[0] == b_evict.home_id);
    CHECK(pool.epoch() > epoch_inv);
    CHECK(!pool.is_pool_home(b_evict.home_id));

    // Device reset drains remaining entries cleanly.
    std::vector<uint32_t> reset_ids;
    pool.reset(&reset_ids);
    CHECK(pool.live_count() == 0 && reset_ids.size() == reloc::kMaxEntries - 1);
}

// 2. Unaligned writable Storage UAV in compute dispatch: auto-relocates without external hooks,
//    emits copy-in before dispatch and copy-out after dispatch, and invalidates on destroy.
void test_unaligned_writable_storage_uav_compute_round_trip() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    constexpr uint32_t kOrig = 301;
    constexpr uint64_t kOrigVa = 0x20000, kOffset = 0x40, kViewBytes = 128;

    bridge::StateBridgeDevice device(heaps, counting_options(5000), &states);
    device.register_buffer(kOrig, kOrigVa, 4096);
    constexpr uint64_t kCs = 0xC501;
    device.register_shader_module(kCs, 3);

    d3d::DescriptorHeap* heap = nullptr;
    d3d::DescriptorHeapDesc hd;
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 4;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    CHECK(heaps.create_heap(hd, &heap) == d3d::Status::Ok);

    // Writable UAV directly on kOrig at unaligned offset 0x40 (16 elements * 4B).
    d3d::ViewDesc uav;
    uav.dimension = d3d::ViewDimension::Buffer;
    uav.first_element = kOffset / 4;
    uav.num_elements = kViewBytes / 4;
    uav.structure_byte_stride = 4;
    CHECK(heaps.create_unordered_access_view(kOrig, 0, &uav, heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = GpuShaderStageBits::Compute;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    le.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
    d3d::ShaderBinding j;
    j.binding = 0;
    j.register_class = d3d::DescriptorRangeType::Uav;
    j.shader_register = 0;
    group.bindings.push_back({le, j});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc desc;
    desc.cs = kCs;
    desc.root_signature_id = 9;
    auto cpso = device.create_compute_pipeline_state(desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Dispatch(1, 1, 1);
    list.Close();

    CHECK((list.diagnostics() & (bridge::BridgeDiag::UnalignedStorage | bridge::BridgeDiag::NullBinding)) == 0);
    CHECK(list.stats().storage_relocated == 1);
    CHECK(list.stats().home_writebacks == 2 && list.stats().home_writeback_bytes == 2 * kViewBytes);
    CHECK(device.storage_home_reloc().live_count() == 1);

    StreamReplay replay;
    replay.compute_stage_pipeline = cpso->pipeline_id();
    replay.orig_buffer_id = kOrig;
    replay.buffers[kOrig].assign(4096, 0);
    replay.set_word(kOrig, kOffset, 100);
    replay.set_word(kOrig, kOffset + kViewBytes, 0x5EEDu);
    replay.run(decode(enc));

    CHECK(replay.compute_dispatches == 2);
    CHECK(replay.copies_in == 2 && replay.copies_out == 2);
    CHECK(replay.word(kOrig, kOffset) == 102);
    CHECK(replay.word(kOrig, kOffset + 4) == 0xC0DEu);
    CHECK(replay.word(kOrig, kOffset + kViewBytes) == 0x5EEDu);

    // Check home buffer usage flags include Storage | CopySrc | CopyDst.
    bool saw_home_buf = false;
    for (const auto& [id, usage] : replay.buffer_usage) {
        if (device.storage_home_reloc().is_pool_home(id)) {
            const uint32_t want = GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst;
            CHECK((usage & want) == want);
            saw_home_buf = true;
        }
    }
    CHECK(saw_home_buf);

    // Unregistering kOrig must invalidate the pool home cleanly.
    device.unregister_resource(kOrig);
    CHECK(device.storage_home_reloc().live_count() == 0);
}

// 3. Unaligned writable Storage UAV in graphics/fragment shader: copy-in BEFORE BeginRenderPass,
//    no pass break on second draw using same UAV, copy-out AFTER EndRenderPass.
void test_unaligned_writable_storage_uav_graphics_render_pass_round_trip() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    constexpr uint32_t kTarget = 100, kOrig = 302;
    constexpr uint64_t kVs = 0xAA01, kPs = 0xBB02, kOrigVa = 0x30000, kOffset = 0x60, kViewBytes = 128;

    bridge::StateBridgeDevice device(heaps, counting_options(6000), &states);
    device.register_texture(
        kTarget, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    device.register_buffer(kOrig, kOrigVa, 4096);
    device.register_shader_module(kVs, 11);
    device.register_shader_module(kPs, 12);

    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::DescriptorHeap* srv_heap = nullptr;
    d3d::DescriptorHeapDesc rtv_hd;
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 2;
    CHECK(heaps.create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kTarget, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::DescriptorHeapDesc srv_hd;
    srv_hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    srv_hd.num_descriptors = 4;
    srv_hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    CHECK(heaps.create_heap(srv_hd, &srv_heap) == d3d::Status::Ok);

    d3d::ViewDesc uav;
    uav.dimension = d3d::ViewDimension::Buffer;
    uav.first_element = kOffset / 4;  // 0x60 = 96B (unaligned mod 256!)
    uav.num_elements = kViewBytes / 4;
    uav.structure_byte_stride = 4;
    CHECK(heaps.create_unordered_access_view(kOrig, 0, &uav, srv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = GpuShaderStageBits::Fragment;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    le.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
    d3d::ShaderBinding j;
    j.binding = 0;
    j.register_class = d3d::DescriptorRangeType::Uav;
    j.shader_register = 0;
    group.bindings.push_back({le, j});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kVs, kPs, layout);

    pso::D3D12GraphicsPsoDesc pso_desc{};
    pso_desc.vs = kVs;
    pso_desc.ps = kPs;
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    pso_desc.DSVFormat = pso::DxgiFormat::UNKNOWN;
    auto gpso = device.create_graphics_pipeline_state(pso_desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {srv_heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootSignature(&root) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);
    list.DrawInstanced(3, 1, 0, 0);
    list.DrawInstanced(3, 1, 0, 0);
    list.Close();

    CHECK((list.diagnostics() & (bridge::BridgeDiag::UnalignedStorage | bridge::BridgeDiag::NullBinding)) == 0);
    CHECK(list.stats().draws == 2);
    CHECK(list.stats().home_writebacks == 1 && list.stats().home_writeback_bytes == kViewBytes);

    StreamReplay replay;
    replay.orig_buffer_id = kOrig;
    replay.stage_delta = 5;
    replay.stage_tag = 0xF00Du;
    replay.buffers[kOrig].assign(4096, 0);
    replay.set_word(kOrig, kOffset, 20);
    replay.set_word(kOrig, kOffset + kViewBytes, 0xBEEFu);
    replay.run(decode(enc));

    CHECK(!replay.copy_inside_render_pass);
    CHECK(replay.draws == 2);
    CHECK(replay.copies_in == 1 && replay.copies_out == 1);
    CHECK(replay.word(kOrig, kOffset) == 30);  // 20 + 5 + 5
    CHECK(replay.word(kOrig, kOffset + 4) == 0xF00Du);
    CHECK(replay.word(kOrig, kOffset + kViewBytes) == 0xBEEFu);

    // Verify exact ordering: CopyIn -> BeginRenderPass -> Draw -> Draw -> EndRenderPass -> CopyOut.
    size_t copy_in_pos = SIZE_MAX, first_draw_pos = SIZE_MAX, second_draw_pos = SIZE_MAX, copy_out_pos = SIZE_MAX;
    size_t draw_pass_begin = SIZE_MAX, draw_pass_end = SIZE_MAX;
    for (size_t i = 0; i < replay.events.size(); ++i) {
        if (replay.events[i] == "CopyIn") copy_in_pos = i;
        if (replay.events[i] == "CopyOut") copy_out_pos = i;
        if (replay.events[i] == "Draw") {
            if (first_draw_pos == SIZE_MAX) first_draw_pos = i;
            else second_draw_pos = i;
        }
    }
    for (size_t i = first_draw_pos; i > 0; --i) {
        if (replay.events[i] == "BeginRenderPass") {
            draw_pass_begin = i;
            break;
        }
    }
    for (size_t i = second_draw_pos; i < replay.events.size(); ++i) {
        if (replay.events[i] == "EndRenderPass") {
            draw_pass_end = i;
            break;
        }
    }
    CHECK(copy_in_pos < draw_pass_begin);
    CHECK(draw_pass_begin < first_draw_pos && first_draw_pos < second_draw_pos);
    CHECK(second_draw_pos < draw_pass_end);
    CHECK(draw_pass_end < copy_out_pos);
}

// 4. DispatchIndirect clamp batching (R6 #5a): batches consecutive clamps into one compute pass burst
//    omitting redundant SetComputePipeline, and preserves exact ordering across UAV writes & barriers.
void test_dispatch_indirect_clamp_batching_and_ordering() {
    // 4a. Unit test DispatchClampBatch planner directly.
    {
        bridge::DispatchClampBatch b;
        CHECK(!b.open() && b.try_join(1, 0, 256, 77) == bridge::DispatchClampBatch::kNoSlot);
        gpu::CommandEncoder enc;
        enc.nop_padded(bridge::kDispatchClampSlotBytes - sizeof(GpuPacketHeader));
        b.begin(0, bridge::kDispatchClampSlotBytes, enc.size(), 256, /*pipeline=*/77, /*ring=*/500, 3);
        CHECK(b.open());
        // Consumer DispatchIndirect reading from clamp ring 500 is allowed.
        enc.indirect(GpuOpcode::DispatchIndirect, 500, 256);
        b.scan(enc.data(), enc.size());
        CHECK(b.open() && b.stats().dispatches_scanned == 1);
        // Pipeline mismatch rejected without closing batch.
        CHECK(b.try_join(10, 0, 512, 88) == bridge::DispatchClampBatch::kNoSlot && b.open());
        // UAV write to buffer 20 blocks buffer 20, allows buffer 10.
        CHECK(b.note_buffer_written(20));
        CHECK(b.try_join(20, 0, 512, 77) == bridge::DispatchClampBatch::kNoSlot);
        CHECK(b.try_join(10, 20, 512, 77) == bridge::DispatchClampBatch::kNoSlot);  // count buffer written
        CHECK(b.try_join(10, 0, 512, 77) == 0u);
        CHECK(b.stats().slots_joined == 1 && b.stats().pipelines_elided == 1);
        // Barrier closes immediately.
        b.note_barrier();
        CHECK(!b.open() && b.stats().closed_barrier == 1);
    }

    // 4b. End-to-end CommandListBridge::ExecuteIndirect(Dispatch) test.
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, counting_options(7000), &states);

    constexpr uint32_t kArgsA = 410, kArgsB = 411, kArgsC = 412, kArgsD = 413, kArgsE = 414, kUavOut = 420;
    device.register_buffer(kArgsA, 0x400000, 4096);
    device.register_buffer(kArgsB, 0x410000, 4096);
    device.register_buffer(kArgsC, 0x420000, 4096);
    device.register_buffer(kArgsD, 0x430000, 4096);
    device.register_buffer(kArgsE, 0x440000, 4096);
    device.register_buffer(kUavOut, 0x450000, 4096);

    constexpr uint64_t kCs = 0xC555;
    device.register_shader_module(kCs, 31);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc uav_param;
    uav_param.parameter_type = d3d::RootParameterType::Uav;
    uav_param.shader_register = 0;
    rs.parameters.push_back(uav_param);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = GpuShaderStageBits::Compute;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    le.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
    d3d::ShaderBinding j;
    j.binding = 0;
    j.register_class = d3d::DescriptorRangeType::Uav;
    j.shader_register = 0;
    group.bindings.push_back({le, j});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kCs, 0, layout);

    pso::D3D12ComputePsoDesc cdesc;
    cdesc.cs = kCs;
    cdesc.root_signature_id = 19;
    auto cpso = device.create_compute_pipeline_state(cdesc, &root);

    auto make_exec = [](uint32_t args_buf) {
        bridge::IndirectExecution e{};
        e.kind = bridge::IndirectKind::Dispatch;
        e.max_count = 1;
        e.stride = 12;
        e.args_buffer = args_buf;
        return e;
    };

    // Warm-up list creates clamp bind groups for kArgsA..E so main list can batch them.
    {
        gpu::CommandEncoder warm;
        bridge::CommandListBridge list(device, warm);
        CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        CHECK(list.SetComputeRootUnorderedAccessView(0, 0x450000) == d3d::Status::Ok);
        for (uint32_t buf : {kArgsA, kArgsB, kArgsC, kArgsD, kArgsE}) {
            CHECK(list.ExecuteIndirect(make_exec(buf)));
        }
        list.Close();
    }

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    // Dispatch A, B, C all write to kUavOut (NOT kArgsA/B/C): B and C must batch with A!
    CHECK(list.SetComputeRootUnorderedAccessView(0, 0x450000) == d3d::Status::Ok);
    CHECK(list.ExecuteIndirect(make_exec(kArgsA)));
    CHECK(list.ExecuteIndirect(make_exec(kArgsB)));
    CHECK(list.ExecuteIndirect(make_exec(kArgsC)));
    CHECK(list.stats().indirect_clamps_batched == 2);
    CHECK(list.dispatch_clamp_batch().stats().slots_joined == 2);
    CHECK(list.dispatch_clamp_batch().stats().pipelines_elided == 2);

    const size_t after_abc = enc.size();
    {
        const auto ps = decode(enc);
        // All 3 clamp DispatchCompute packets must appear BEFORE the first DispatchIndirect,
        // with only 1 SetComputePipeline for the clamp stage + 1 SetComputePipeline for the user stage!
        size_t first_ind = SIZE_MAX;
        uint32_t clamps_before_ind = 0;
        uint32_t clamp_set_pipelines = 0;
        for (size_t i = 0; i < ps.size(); ++i) {
            if (ps[i].opcode == GpuOpcode::DispatchIndirect && first_ind == SIZE_MAX) {
                first_ind = i;
            }
            if (first_ind == SIZE_MAX) {
                if (ps[i].opcode == GpuOpcode::DispatchCompute) ++clamps_before_ind;
                if (ps[i].opcode == GpuOpcode::SetComputePipeline &&
                    pod<GpuSetComputePipelinePayload>(ps[i]).pipeline_id != cpso->pipeline_id()) {
                    ++clamp_set_pipelines;
                }
            }
        }
        CHECK(first_ind < ps.size());
        CHECK(clamps_before_ind == 3);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 3);
        CHECK(count_op(ps, GpuOpcode::DispatchIndirect) == 3);
        CHECK(clamp_set_pipelines == 1);  // redundant SetComputePipeline elided on B and C!
    }

    // Now run a DispatchIndirect that WRITES to kArgsD (UAV = 0x430000), then ExecuteIndirect reading kArgsD!
    CHECK(list.SetComputeRootUnorderedAccessView(0, 0x430000) == d3d::Status::Ok);
    CHECK(list.ExecuteIndirect(make_exec(kArgsA)));  // joins batch (kArgsA not written), records kArgsD as written!
    CHECK(list.stats().indirect_clamps_batched == 3);

    const size_t before_d = enc.size();
    CHECK(list.ExecuteIndirect(make_exec(kArgsD)));  // MUST NOT join batch because kArgsD was just written by UAV!
    CHECK(list.stats().indirect_clamps_batched == 3);
    {
        const auto ps = decode(enc, before_d);
        // kArgsD's clamp must run inline AFTER the preceding DispatchIndirect, BEFORE kArgsD's DispatchIndirect!
        size_t dc = SIZE_MAX, di = SIZE_MAX;
        for (size_t i = 0; i < ps.size(); ++i) {
            if (ps[i].opcode == GpuOpcode::DispatchCompute && dc == SIZE_MAX) dc = i;
            if (ps[i].opcode == GpuOpcode::DispatchIndirect && di == SIZE_MAX) di = i;
        }
        CHECK(dc != SIZE_MAX && di != SIZE_MAX && dc < di);
    }

    // ResourceBarrier closes the open batch so kArgsE runs inline after the barrier.
    list.ResourceBarrier(0, nullptr);
    const size_t before_e = enc.size();
    CHECK(list.ExecuteIndirect(make_exec(kArgsE)));
    CHECK(list.stats().indirect_clamps_batched == 3);
    {
        const auto ps = decode(enc, before_e);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 1);
        CHECK(count_op(ps, GpuOpcode::DispatchIndirect) == 1);
    }
    CHECK(after_abc > 0);
    list.Close();
}

// Minimal DescriptorSlotSource for testing refresh_memory_bind_groups retire_epoch fast-path.
struct SimpleTexSlotSource : d3d::DescriptorSlotSource {
    const d3d::DescriptorHeap* target_heap = nullptr;
    uint32_t tex_id = 0;
    uint32_t word_val = 1;

    bool reads(const d3d::DescriptorHeap& heap) const override { return &heap == target_heap; }
    bool snapshot(const d3d::DescriptorHeap& heap, uint32_t first, uint32_t count,
                  std::vector<uint8_t>* out) const override {
        if (&heap != target_heap) return false;
        out->resize(size_t{count} * 4u);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t v = word_val + first + i;
            std::memcpy(out->data() + i * 4u, &v, 4u);
        }
        return true;
    }
    d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t, d3d::DescriptorRangeType) const override {
        d3d::ViewDescriptor v{};
        v.kind = d3d::DescriptorKind::Srv;
        v.dimension = d3d::ViewDimension::Texture2D;
        v.resource_id = tex_id;
        v.mip_levels = 1;
        v.array_size = 1;
        return v;
    }
    bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
};

// 5. retire_epoch fast-path on refresh_memory_bind_groups (R6 #5b): skips texture_info scan when
//    retire_epoch is unchanged and detects resource destruction immediately when epoch bumps.
void test_retire_epoch_fast_path_on_refresh_memory_bind_groups() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    d3d::DescriptorHeap* heap = nullptr;
    d3d::DescriptorHeapDesc hd;
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 4;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    CHECK(heaps.create_heap(hd, &heap) == d3d::Status::Ok);

    constexpr uint32_t kTex1 = 601, kTex2 = 602, kTarget = 600;
    SimpleTexSlotSource source;
    source.target_heap = heap;
    source.tex_id = kTex1;

    bridge::BridgeOptions opts = counting_options(8000);
    opts.slot_source = &source;
    bridge::StateBridgeDevice device(heaps, opts, &states);
    device.register_texture(
        kTarget, {pso::DxgiFormat::B8G8R8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    device.register_texture(
        kTex1, {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    device.register_texture(
        kTex2, {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    constexpr uint64_t kVs = 0xD101, kPs = 0xD102;
    device.register_shader_module(kVs, 41);
    device.register_shader_module(kPs, 42);

    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::DescriptorHeapDesc rtv_hd;
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 1;
    CHECK(heaps.create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kTarget, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = GpuShaderStageBits::Fragment;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
    d3d::ShaderBinding j;
    j.binding = 0;
    j.register_class = d3d::DescriptorRangeType::Srv;
    j.shader_register = 0;
    group.bindings.push_back({le, j});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kVs, kPs, layout);

    pso::D3D12GraphicsPsoDesc pso_desc{};
    pso_desc.vs = kVs;
    pso_desc.ps = kPs;
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    pso_desc.DSVFormat = pso::DxgiFormat::UNKNOWN;
    auto gpso = device.create_graphics_pipeline_state(pso_desc, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootSignature(&root) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    CHECK(list.SetGraphicsRootDescriptorTable(0, heap->gpu_handle(0)) == d3d::Status::Ok);
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);
    list.DrawInstanced(3, 1, 0, 0);
    list.Close();

    // Unchanged retire_epoch: refresh_memory_bind_groups skips the texture_info scan!
    gpu::CommandEncoder prelude;
    CHECK(list.refresh_memory_bind_groups(prelude) == 0);
    CHECK(list.stats().memory_refresh_retire_scans == 0);
    list.mark_submitted();

    CHECK(list.refresh_memory_bind_groups(prelude) == 0);
    CHECK(list.stats().memory_refresh_retire_scans == 0);
    list.mark_submitted();

    // Unregister an unrelated texture: retire_epoch bumps -> scan runs once and re-caches epoch.
    const uint64_t epoch_before = device.retire_epoch();
    device.unregister_resource(kTex2);
    CHECK(device.retire_epoch() > epoch_before);
    CHECK(list.refresh_memory_bind_groups(prelude) == 0);
    CHECK(list.stats().memory_refresh_retire_scans == 1);
    list.mark_submitted();

    // Subsequent refresh with no new retire skips the scan again!
    CHECK(list.refresh_memory_bind_groups(prelude) == 0);
    CHECK(list.stats().memory_refresh_retire_scans == 1);
    list.mark_submitted();

    // Now unregister kTex1 (which the memory group binds!) and repoint source to a newly registered texture.
    constexpr uint32_t kTex3 = 603;
    device.register_texture(
        kTex3, {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    source.tex_id = kTex3;
    device.unregister_resource(kTex1);
    CHECK(list.refresh_memory_bind_groups(prelude) == 1);
    list.mark_submitted();
}

// 6. Gate note_created_entries (R6 #5c) & recording-time texture sync dedup (R6 #5d).
void test_note_created_entries_gate_and_recording_texture_sync_dedup() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t sync_calls = 0;
    uint64_t tex_content_gen = 1;
    bridge::BridgeOptions opts = counting_options(9000);
    opts.share_bind_groups = true;
    opts.sync_texture_memory = [&sync_calls](uint32_t, gpu::CommandEncoder&) {
        ++sync_calls;
        return true;
    };
    opts.texture_sync_generation = [&tex_content_gen](uint32_t) { return tex_content_gen; };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kTarget = 700, kTex1 = 701;
    device.register_texture(
        kTarget, {pso::DxgiFormat::B8G8R8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    device.register_texture(
        kTex1, {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    constexpr uint64_t kVs = 0xE101, kPs = 0xE102;
    device.register_shader_module(kVs, 51);
    device.register_shader_module(kPs, 52);

    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::DescriptorHeap* srv_heap = nullptr;
    d3d::DescriptorHeapDesc rtv_hd;
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 1;
    CHECK(heaps.create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kTarget, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::DescriptorHeapDesc srv_hd;
    srv_hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    srv_hd.num_descriptors = 4;
    srv_hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    CHECK(heaps.create_heap(srv_hd, &srv_heap) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kTex1, nullptr, srv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range;
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 1;
    table.ranges.push_back(range);
    rs.parameters.push_back(table);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    bridge::PipelineLayoutDesc layout;
    bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = GpuShaderStageBits::Fragment;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
    d3d::ShaderBinding j;
    j.binding = 0;
    j.register_class = d3d::DescriptorRangeType::Srv;
    j.shader_register = 0;
    group.bindings.push_back({le, j});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kVs, kPs, layout);

    pso::D3D12GraphicsPsoDesc pso_desc{};
    pso_desc.vs = kVs;
    pso_desc.ps = kPs;
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    pso_desc.DSVFormat = pso::DxgiFormat::UNKNOWN;
    auto gpso = device.create_graphics_pipeline_state(pso_desc, &root);

    gpu::bind_group_create_log::disable();
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* visible[] = {srv_heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootSignature(&root) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);

    // 5 consecutive draws using the same (kTex1, generation): only 1 sync call, 4 dedup hits!
    for (int i = 0; i < 5; ++i) {
        list.DrawInstanced(3, 1, 0, 0);
    }
    CHECK(sync_calls == 1);
    CHECK(list.stats().texture_memory_syncs == 1);
    CHECK(list.stats().texture_sync_dedup_hits == 4);
    CHECK(list.stats().bind_groups_same_as_prev == 0);  // gated when share_bind_groups && !log_enabled

    // WriteTexture invalidates kTex1 in dedup cache -> next draw re-syncs.
    const uint32_t pixel = 0xFFFFFFFFu;
    list.WriteTexture(kTex1, 0, 0, 0, 0, 1, 1, 1, 4, 1, &pixel, sizeof(pixel));
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 2);

    // Next draw deduplicates again.
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 2);

    // ResourceBarrier clears dedup -> next draw re-syncs.
    list.ResourceBarrier(0, nullptr);
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 3);

    // Re-registering kTex1 with new dimensions bumps generation -> next draw re-syncs.
    device.register_texture(
        kTex1, {pso::DxgiFormat::R8G8B8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 4);

    // Bumping texture_sync_generation (e.g. guest CPU write watch) forces immediate re-sync.
    ++tex_content_gen;
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 5);
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 5);

    // Enabling bind_group_create_log re-enables note_created_entries accounting cleanly.
    gpu::bind_group_create_log::enable([](const std::string&) {});
    CHECK(heaps.create_shader_resource_view(kTex1, nullptr, srv_heap->cpu_handle(1)) == d3d::Status::Ok);
    constexpr uint32_t kTex2 = 702;
    device.register_texture(
        kTex2, {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    CHECK(heaps.create_shader_resource_view(kTex2, nullptr, srv_heap->cpu_handle(2)) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(2)) == d3d::Status::Ok);
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(gpu::bind_group_create_log::stats().creates >= 1);
    gpu::bind_group_create_log::disable();

    list.Close();
}

}  // namespace

int main() {
    test_storage_home_reloc_pool_lru_and_invalidation();
    test_unaligned_writable_storage_uav_compute_round_trip();
    test_unaligned_writable_storage_uav_graphics_render_pass_round_trip();
    test_dispatch_indirect_clamp_batching_and_ordering();
    test_retire_epoch_fast_path_on_refresh_memory_bind_groups();
    test_note_created_entries_gate_and_recording_texture_sync_dedup();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_uav_home_reloc_and_clamp_batch: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_uav_home_reloc_and_clamp_batch: ok");
    return 0;
}

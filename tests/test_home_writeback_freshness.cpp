// Unit & integration tests for Wave 6A / R20 Part 1: command-list relocation-home FreshnessCache,
// render-pass preservation, CopyBuffer/UAV/Reset invalidation, and zero-alloc emit_home_copies (#2419).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/state_bridge.h"
#include "gpu/storage_home_reloc.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_home_writeback_freshness.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;
namespace reloc = playgta6::gpu::storage_home_reloc;

struct Packet { GpuOpcode opcode{}; std::vector<uint8_t> payload; };
std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t from = 0) {
    std::vector<Packet> out;
    for (size_t off = from; off + sizeof(GpuPacketHeader) <= enc.size();) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        off += sizeof(h);
        if (off + h.payload_bytes > enc.size()) break;
        out.push_back({static_cast<GpuOpcode>(h.opcode), {enc.data() + off, enc.data() + off + h.payload_bytes}});
        off += h.payload_bytes;
    }
    return out;
}
template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    T v{};
    if (p.payload.size() >= offset + sizeof(T)) std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    return v;
}

struct CopyReplay {
    std::map<uint32_t, std::vector<uint8_t>> buffers;
    std::map<uint32_t, std::vector<GpuBindGroupEntry2>> groups;
    uint32_t cur_compute = 0, write_pso = 0, read_pso = 0;
    std::map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>> comp_bound, gfx_bound;
    bool in_rp = false;
    uint32_t render_passes = 0, draws = 0, last_read_word = 0;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> copy_edges;

    uint32_t word(uint32_t buf, uint64_t off) const {
        auto it = buffers.find(buf);
        if (it == buffers.end() || off + 4 > it->second.size()) return 0;
        uint32_t v = 0; std::memcpy(&v, it->second.data() + off, 4); return v;
    }
    void set_word(uint32_t buf, uint64_t off, uint32_t v) {
        auto& b = buffers[buf];
        if (b.size() < off + 4) b.resize(off + 4, 0);
        std::memcpy(b.data() + off, &v, 4);
    }
    uint32_t copies(uint32_t src, uint32_t dst) const {
        auto it = copy_edges.find({src, dst});
        return it == copy_edges.end() ? 0u : it->second;
    }
    void reset_counters() { render_passes = 0; draws = 0; copy_edges.clear(); }
    void run(const std::vector<Packet>& packets) {
        for (const Packet& p : packets) {
            if (p.opcode == GpuOpcode::WriteBuffer) {
                const auto w = pod<GpuWriteBufferPayload>(p);
                auto& b = buffers[w.id];
                if (b.size() < w.dst_offset + w.data_len) b.resize(w.dst_offset + w.data_len, 0);
                std::memcpy(b.data() + w.dst_offset, p.payload.data() + sizeof(w), w.data_len);
            } else if (p.opcode == GpuOpcode::CreateBindGroup2) {
                const auto g = pod<GpuCreateBindGroup2Payload>(p);
                auto& e = groups[g.id]; e.clear();
                for (uint32_t i = 0; i < g.entry_count; ++i)
                    e.push_back(pod<GpuBindGroupEntry2>(p, sizeof(g) + i * sizeof(GpuBindGroupEntry2)));
            } else if (p.opcode == GpuOpcode::SetComputePipeline) {
                cur_compute = pod<GpuSetComputePipelinePayload>(p).pipeline_id;
            } else if (p.opcode == GpuOpcode::SetBindGroup2) {
                const auto s = pod<GpuSetBindGroup2Payload>(p);
                std::vector<uint32_t> offs(s.dynamic_offset_count);
                if (!offs.empty()) std::memcpy(offs.data(), p.payload.data() + sizeof(s), offs.size() * 4);
                (in_rp ? gfx_bound : comp_bound)[s.group_index] = {s.bind_group_id, offs};
            } else if (p.opcode == GpuOpcode::BeginRenderPass) {
                in_rp = true; ++render_passes;
            } else if (p.opcode == GpuOpcode::EndRenderPass) {
                in_rp = false;
            } else if (p.opcode == GpuOpcode::Draw) {
                ++draws;
                const auto& [bg_id, offs] = gfx_bound[0];
                const auto& e = groups[bg_id][0];
                last_read_word = word(e.resource_id, e.offset + (offs.empty() ? 0ull : offs[0]));
            } else if (p.opcode == GpuOpcode::DispatchCompute) {
                if (cur_compute == write_pso && write_pso != 0) {
                    const auto& e = groups[comp_bound[0].first][0];
                    set_word(e.resource_id, e.offset, word(e.resource_id, e.offset) + 7u);
                } else if (cur_compute == read_pso && read_pso != 0) {
                    const auto& [bg_id, offs] = comp_bound[0];
                    const auto& e = groups[bg_id][0];
                    last_read_word = word(e.resource_id, e.offset + (offs.empty() ? 0ull : offs[0]));
                } else {
                    const auto& [bg_id, offs] = comp_bound[0];
                    const auto& e = groups[bg_id];
                    CHECK(e.size() == 3 && offs.size() == 1);
                    if (e.size() == 3 && offs.size() == 1) {
                        gpu::ro_pack::CopyPassParams params{};
                        std::memcpy(&params, buffers[e[0].resource_id].data() + offs[0], sizeof(params));
                        const uint32_t src = e[1].resource_id, dst = e[2].resource_id;
                        for (uint32_t i = 0; i < params.word_count; ++i)
                            set_word(dst, (params.dst_word_offset + i) * 4ull,
                                     word(src, (params.src_word_offset + i) * 4ull));
                        ++copy_edges[{src, dst}];
                    }
                }
            }
        }
    }
};

d3d::ViewDesc make_buf_view(uint64_t byte_off, uint32_t byte_size) {
    d3d::ViewDesc v{};
    v.dimension = d3d::ViewDimension::Buffer; v.first_element = byte_off / 4u;
    v.num_elements = byte_size / 4u; v.structure_byte_stride = 4u;
    return v;
}
d3d::RootSignature make_single_table_root(d3d::DescriptorRangeType rt) {
    d3d::RootSignatureDesc rs{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    tbl.ranges.push_back({rt, 1, 0, 0, 0});
    rs.parameters.push_back(tbl);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());
    return root;
}
void register_single_buf_layout(bridge::StateBridgeDevice& dev, uint64_t s0, uint64_t s1, uint32_t vis,
                                GpuBufferBindingType bt, d3d::DescriptorRangeType rt) {
    bridge::PipelineLayoutDesc pl{}; bridge::GroupLayoutDesc g{};
    GpuBindGroupLayoutEntry le{};
    le.binding = 0; le.visibility = vis;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    le.binding_type = static_cast<uint8_t>(bt);
    g.bindings.push_back({le, d3d::ShaderBinding{0, rt, 0, 0, false}});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(s0, s1, pl);
}

// 1. Direct FreshnessCache & PassTracker unit test (counters, clear_pass_only vs clear, LRU, epoch).
void test_freshness_cache_and_pass_tracker_unit() {
    reloc::PassTracker tracker;
    auto& fc = tracker.freshness();
    CHECK(fc.empty() && fc.count() == 0);
    fc.mark_fresh(100, 0, 500, 0x40, 256); fc.note_copy_in();
    fc.mark_fresh(101, 256, 500, 0x40, 256); fc.note_copy_in();
    CHECK(fc.count() == 2 && fc.copies_emitted_in() == 2);
    CHECK(fc.is_fresh(100, 0, 500, 0x40, 256) && fc.is_fresh(100, 64, 500, 0x80, 128));
    CHECK(!fc.is_fresh(100, 0, 500, 0x40, 512));
    for (int i = 0; i < 10; ++i) {
        CHECK(tracker.note_copied_in({100, 0, 256, false}, false));
        tracker.clear_pass_only();
        CHECK(tracker.empty() && fc.is_fresh(100, 0, 500, 0x40, 256));
        fc.note_fresh_skip_in();
    }
    CHECK(fc.fresh_skips_in() == 10);
    fc.invalidate_real_except(500, 100, 0, 0x40, 256);
    fc.mark_fresh(100, 0, 500, 0x40, 256); fc.note_copy_out();
    CHECK(fc.is_fresh(100, 0, 500, 0x40, 256) && !fc.is_fresh(101, 256, 500, 0x40, 256));
    CHECK(fc.copies_emitted_out() == 1 && fc.invalidations() == 1);
    fc.invalidate_real(500);
    CHECK(fc.empty() && fc.invalidations() == 2);
    fc.sync_epoch(1);
    for (uint32_t i = 0; i < reloc::FreshnessCache::kCapacity + 4; ++i) fc.mark_fresh(200 + i, 0, 600 + i, 0, 64);
    CHECK(fc.count() == reloc::FreshnessCache::kCapacity && !fc.is_fresh(200, 0, 600, 0, 64));
    CHECK(fc.is_fresh(235, 0, 635, 0, 64));
    fc.sync_epoch(2);
    CHECK(fc.empty());
    fc.mark_fresh(300, 0, 700, 0, 64);
    tracker.clear();
    CHECK(tracker.empty() && fc.empty());
}

// 2. 11 read-only draws across EndRenderPass (1 copy-in, 0 extra splits) + CopyBuffer + Reset() clear.
void test_graphics_readonly_freshness_copybuffer_and_reset() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    constexpr uint32_t kTarget = 100, kReal = 301, kSrc = 302, kHome = 888;
    constexpr uint64_t kRealVa = 0x20000, kSrcVa = 0x30000, kHomeOff = 1024, kView = 128, kVs = 0xAA01, kPs = 0xBB02;
    auto next_id = std::make_shared<uint32_t>(5000);
    bridge::BridgeOptions opts{};
    opts.id_allocator = [next_id]() mutable { return (*next_id)++; };
    opts.relocation_home = [](uint32_t id) { return id == kHome; };
    opts.storage_home_range = [](uint32_t id, uint64_t off, uint64_t* va, uint64_t* size) {
        if (id != kHome || off != kHomeOff) return false;
        *va = kRealVa + 0x40; *size = kView; return true;
    };
    bridge::StateBridgeDevice device(heaps, opts, &states);
    device.register_texture(kTarget, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    device.register_buffer(kReal, kRealVa, 4096); device.register_buffer(kSrc, kSrcVa, 4096);
    device.register_buffer(kHome, 0, 4096);
    device.register_shader_module(kVs, 11); device.register_shader_module(kPs, 12);

    d3d::DescriptorHeap *rtv_heap = nullptr, *srv_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::Rtv, 2, false}, &rtv_heap) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kTarget, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 4, true}, &srv_heap) == d3d::Status::Ok);
    const d3d::ViewDesc srv = make_buf_view(kHomeOff, kView);
    CHECK(heaps.create_shader_resource_view(kHome, &srv, srv_heap->cpu_handle(0)) == d3d::Status::Ok);
    d3d::RootSignature root = make_single_table_root(d3d::DescriptorRangeType::Srv);
    register_single_buf_layout(device, kVs, kPs, GpuShaderStageBits::Fragment,
                               GpuBufferBindingType::ReadOnlyStorage, d3d::DescriptorRangeType::Srv);
    pso::D3D12GraphicsPsoDesc pd{};
    pd.vs = kVs; pd.ps = kPs; pd.NumRenderTargets = 1; pd.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    auto gpso = device.create_graphics_pipeline_state(pd, &root);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    auto bind_draw = [&]() {
        d3d::DescriptorHeap* vis[] = {srv_heap};
        CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
        CHECK(list.SetGraphicsRootSignature(&root) == d3d::Status::Ok);
        list.SetPipelineState(gpso.get());
        CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
        list.OMSetRenderTargets(1, &rtv0, false, nullptr);
    };

    bind_draw();
    for (int i = 0; i < 11; ++i) {
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(0, nullptr);  // forces EndRenderPass between every draw
    }
    CopyReplay rep;
    rep.buffers[kReal].assign(4096, 0); rep.buffers[kSrc].assign(4096, 0); rep.buffers[kHome].assign(4096, 0);
    rep.set_word(kReal, 0x40, 0x12345678u); rep.set_word(kSrc, 0, 0xCAFEBABEu);
    const size_t after_11 = enc.size();
    rep.run(decode(enc));
    CHECK(rep.draws == 11 && rep.copies(kReal, kHome) == 1 && rep.render_passes <= 12);
    CHECK(rep.last_read_word == 0x12345678u);

    // CopyBuffer into kReal must invalidate kHome so Draw 12 re-copies and sees 0xCAFEBABE!
    CHECK(list.CopyBuffer(kReal, 0x40, kSrc, 0, kView));
    list.DrawInstanced(3, 1, 0, 0); list.Close();
    rep.run(decode(enc, after_11));
    CHECK(rep.draws == 12 && rep.copies(kReal, kHome) == 2 && rep.copies(kSrc, kReal) == 1);
    CHECK(rep.last_read_word == 0xCAFEBABEu);

    // Reset() must clear FreshnessCache so Frame 2 emits a fresh copy-in and sees 0xFEEDFACE!
    enc.clear(); list.Reset(nullptr); bind_draw();
    list.DrawInstanced(3, 1, 0, 0); list.Close();
    rep.reset_counters(); rep.set_word(kReal, 0x40, 0xFEEDFACEu);
    rep.run(decode(enc));
    CHECK(rep.draws == 1 && rep.copies(kReal, kHome) == 1 && rep.last_read_word == 0xFEEDFACEu);
}

// 3. Compute UAV writeback marks written home fresh & invalidates sibling; direct UAV write invalidates too.
void test_compute_uav_writeback_fresh_and_sibling_invalidation() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    constexpr uint32_t kReal = 401, kHomeA = 901, kHomeB = 902;
    constexpr uint64_t kRealVa = 0x50000, kOffA = 256, kOffB = 512, kView = 128, kCsRead = 0xC101, kCsWrite = 0xC102;
    auto next_id = std::make_shared<uint32_t>(6000);
    bridge::BridgeOptions opts{};
    opts.id_allocator = [next_id]() mutable { return (*next_id)++; };
    opts.relocation_home = [](uint32_t id) { return id == kHomeA || id == kHomeB; };
    opts.storage_home_range = [](uint32_t id, uint64_t off, uint64_t* va, uint64_t* size) {
        if ((id == kHomeA && off == kOffA) || (id == kHomeB && off == kOffB)) {
            *va = kRealVa + 0x40; *size = kView; return true;
        }
        return false;
    };
    bridge::StateBridgeDevice device(heaps, opts, &states);
    device.register_buffer(kReal, kRealVa, 4096); device.register_buffer(kHomeA, 0, 4096);
    device.register_buffer(kHomeB, 0, 4096);
    device.register_shader_module(kCsRead, 21); device.register_shader_module(kCsWrite, 22);

    d3d::DescriptorHeap* heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 6, true}, &heap) == d3d::Status::Ok);
    const d3d::ViewDesc va = make_buf_view(kOffA, kView), vb = make_buf_view(kOffB, kView), vr = make_buf_view(0, 256);
    CHECK(heaps.create_shader_resource_view(kHomeA, &va, heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kHomeB, &vb, heap->cpu_handle(1)) == d3d::Status::Ok);
    CHECK(heaps.create_unordered_access_view(kHomeA, 0, &va, heap->cpu_handle(2)) == d3d::Status::Ok);
    CHECK(heaps.create_unordered_access_view(kReal, 0, &vr, heap->cpu_handle(3)) == d3d::Status::Ok);

    d3d::RootSignature rs_read = make_single_table_root(d3d::DescriptorRangeType::Srv);
    d3d::RootSignature rs_write = make_single_table_root(d3d::DescriptorRangeType::Uav);
    register_single_buf_layout(device, kCsRead, 0, GpuShaderStageBits::Compute,
                               GpuBufferBindingType::ReadOnlyStorage, d3d::DescriptorRangeType::Srv);
    register_single_buf_layout(device, kCsWrite, 0, GpuShaderStageBits::Compute,
                               GpuBufferBindingType::Storage, d3d::DescriptorRangeType::Uav);
    pso::D3D12ComputePsoDesc dr{}, dw{};
    dr.cs = kCsRead; dw.cs = kCsWrite;
    auto pso_read = device.create_compute_pipeline_state(dr, &rs_read);
    auto pso_write = device.create_compute_pipeline_state(dw, &rs_write);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* vis[] = {heap};
    CHECK(list.SetDescriptorHeaps(1, vis) == d3d::Status::Ok);
    auto run_stage = [&](d3d::RootSignature& rs, bridge::ComputePipelineState* p, uint32_t slot) {
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(p);
        CHECK(list.SetComputeRootDescriptorTable(0, heap->gpu_handle(slot)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
    };
    run_stage(rs_read, pso_read.get(), 0); run_stage(rs_read, pso_read.get(), 0);
    run_stage(rs_read, pso_read.get(), 1); run_stage(rs_read, pso_read.get(), 1);
    run_stage(rs_write, pso_write.get(), 2);  // writeback marks A fresh & invalidates sibling B
    const size_t before_post = enc.size();
    run_stage(rs_read, pso_read.get(), 0);    // 0 copy-in (A fresh)
    run_stage(rs_read, pso_read.get(), 1);    // 1 copy-in (sibling B invalidated)
    run_stage(rs_write, pso_write.get(), 3);  // direct aligned UAV write to kReal invalidates A & B
    run_stage(rs_read, pso_read.get(), 0);    // 1 copy-in (A invalidated)
    list.Close();

    CopyReplay rep;
    rep.write_pso = pso_write->pipeline_id(); rep.read_pso = pso_read->pipeline_id();
    rep.buffers[kReal].assign(4096, 0); rep.buffers[kHomeA].assign(4096, 0); rep.buffers[kHomeB].assign(4096, 0);
    rep.set_word(kReal, 0x40, 100u);
    rep.run(decode(enc));
    CHECK(rep.copies(kReal, kHomeA) == 3 && rep.copies(kHomeA, kReal) == 1 && rep.copies(kReal, kHomeB) == 2);
    CHECK(rep.word(kReal, 0x40) == 107u && rep.word(kReal, 0) == 7u && rep.word(kHomeB, kOffB) == 107u);
    CHECK(device.storage_home_reloc().live_count() == 0);
    CopyReplay post;
    post.buffers = rep.buffers; post.groups = rep.groups;
    post.write_pso = pso_write->pipeline_id(); post.read_pso = pso_read->pipeline_id();
    post.run(decode(enc, before_post));
    CHECK(post.copies(kReal, kHomeA) == 1 && post.copies(kReal, kHomeB) == 1);
}
}  // namespace

int main() {
    test_freshness_cache_and_pass_tracker_unit();
    test_graphics_readonly_freshness_copybuffer_and_reset();
    test_compute_uav_writeback_fresh_and_sibling_invalidation();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_home_writeback_freshness: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_home_writeback_freshness: ok");
    return 0;
}

// Writable storage views bound through a relocation home (#2419, gpu/storage_home_writeback.h): the
// copy planner, and a compute dispatch through a writable unaligned view whose recorded packets are
// replayed on a small CPU model of the buffers: the real range is copied into the home before the
// dispatch and the home back after it, so a later reader of the real buffer sees what the stage wrote.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/state_bridge.h"
#include "gpu/storage_home_writeback.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_storage_home_writeback.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace pso = playgta6::gpu::pso;
namespace d3d = playgta6::gpu::d3d12_state;
namespace hw = playgta6::gpu::home_writeback;

void test_plan() {
    hw::Range r;
    r.home_id = 7;
    r.home_offset = 1024;
    r.size = 128;
    r.real_id = 9;
    r.real_offset = 0x40;
    hw::Copy c;
    // The whole view: every byte, word for word.
    CHECK(hw::plan(r, 1024, 128, &c) == hw::Outcome::Copied);
    CHECK(c.home_id == 7 && c.home_offset == 1024 && c.real_id == 9 && c.real_offset == 0x40 && c.bytes == 128 &&
          c.dropped == 0);
    // Size 0: through the end of the range; a view past the range is cut at it.
    CHECK(hw::plan(r, 1024, 0, &c) == hw::Outcome::Copied && c.bytes == 128);
    CHECK(hw::plan(r, 1056, 4096, &c) == hw::Outcome::Copied && c.home_offset == 1056 && c.real_offset == 0x60 &&
          c.bytes == 96);
    // A 126-byte range: the partial last word stays behind (it would carry home bytes over the real ones).
    r.size = 126;
    CHECK(hw::plan(r, 1024, 0, &c) == hw::Outcome::Copied && c.bytes == 124 && c.dropped == 2);
    // A range starting 2 bytes into a word on both sides: the head is dropped, the words copied.
    r.home_offset = 1026;
    r.real_offset = 0x42;
    r.size = 128;
    CHECK(hw::plan(r, 1026, 128, &c) == hw::Outcome::Copied && c.home_offset == 1028 && c.real_offset == 0x44 &&
          c.bytes == 124 && c.dropped == 4);
    // Home and real bytes in different word lanes: no u32 copy pairs them.
    r.home_offset = 1024;
    r.real_offset = 0x41;
    CHECK(hw::plan(r, 1024, 128, &c) == hw::Outcome::Misaligned);
    // No overlap, no whole word, no real buffer.
    r.real_offset = 0x40;
    CHECK(hw::plan(r, 2048, 16, &c) == hw::Outcome::Empty);
    r.size = 3;
    CHECK(hw::plan(r, 1024, 0, &c) == hw::Outcome::Empty);
    r.size = 128;
    r.real_id = 0;
    CHECK(hw::plan(r, 1024, 0, &c) == hw::Outcome::Empty);
}

struct Packet {
    GpuOpcode opcode{};
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode(const gpu::CommandEncoder& enc) {
    std::vector<Packet> out;
    size_t off = 0;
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

// A CPU model of the stream: buffers as bytes, bind groups by id, and DispatchCompute either the
// runtime's copy pass (ro_pack::copy_shader_wgsl semantics) or the title's stage, modelled as
// "word 0 of the bound storage view += 1, word 1 = 0xC0DE".
struct Replay {
    std::map<uint32_t, std::vector<uint8_t>> buffers;
    std::map<uint32_t, std::vector<GpuBindGroupEntry2>> groups;
    uint32_t stage_pipeline = 0;
    uint32_t pipeline = 0;
    std::map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>> bound;  // group index -> (id, offsets)
    uint32_t copies = 0;
    uint32_t stage_dispatches = 0;

    uint32_t word(uint32_t buffer, uint64_t offset) {
        uint32_t v = 0;
        std::memcpy(&v, buffers[buffer].data() + offset, 4);
        return v;
    }
    void set_word(uint32_t buffer, uint64_t offset, uint32_t v) { std::memcpy(buffers[buffer].data() + offset, &v, 4); }

    void run(const std::vector<Packet>& packets) {
        for (const Packet& p : packets) {
            switch (p.opcode) {
            case GpuOpcode::WriteBuffer: {
                const auto w = pod<GpuWriteBufferPayload>(p);
                std::vector<uint8_t>& b = buffers[w.id];
                if (b.size() < w.dst_offset + w.data_len) {
                    b.resize(w.dst_offset + w.data_len);
                }
                std::memcpy(b.data() + w.dst_offset, p.payload.data() + sizeof(w), w.data_len);
                break;
            }
            case GpuOpcode::CreateBindGroup2: {
                const auto g = pod<GpuCreateBindGroup2Payload>(p);
                std::vector<GpuBindGroupEntry2>& e = groups[g.id];
                for (uint32_t i = 0; i < g.entry_count; ++i) {
                    e.push_back(pod<GpuBindGroupEntry2>(p, sizeof(g) + i * sizeof(GpuBindGroupEntry2)));
                }
                break;
            }
            case GpuOpcode::SetComputePipeline:
                pipeline = pod<GpuSetComputePipelinePayload>(p).pipeline_id;
                break;
            case GpuOpcode::SetBindGroup2: {
                const auto s = pod<GpuSetBindGroup2Payload>(p);
                std::vector<uint32_t> offsets(s.dynamic_offset_count);
                std::memcpy(offsets.data(), p.payload.data() + sizeof(s), offsets.size() * 4);
                bound[s.group_index] = {s.bind_group_id, offsets};
                break;
            }
            case GpuOpcode::DispatchCompute:
                if (pipeline == stage_pipeline) {
                    stage();
                } else {
                    copy();
                }
                break;
            default:
                break;
            }
        }
    }
    void copy() {
        const auto& [id, offsets] = bound[0];
        const std::vector<GpuBindGroupEntry2>& e = groups[id];
        CHECK(e.size() == 3 && offsets.size() == 1);
        if (e.size() != 3 || offsets.size() != 1) {
            return;
        }
        gpu::ro_pack::CopyPassParams params{};
        std::memcpy(&params, buffers[e[0].resource_id].data() + offsets[0], sizeof(params));
        for (uint32_t i = 0; i < params.word_count; ++i) {
            set_word(e[2].resource_id, (params.dst_word_offset + i) * 4ull,
                     word(e[1].resource_id, (params.src_word_offset + i) * 4ull));
        }
        ++copies;
    }
    void stage() {
        const GpuBindGroupEntry2& e = groups[bound[0].first][0];
        set_word(e.resource_id, e.offset, word(e.resource_id, e.offset) + 1);
        set_word(e.resource_id, e.offset + 4, 0xC0DEu);
        ++stage_dispatches;
    }
};

void test_writable_unaligned_view_round_trip() {
    for (const bool with_hook : {true, false}) {
        d3d::DescriptorHeapRegistry heaps;
        d3d::ResourceStateRegistry states;
        constexpr uint32_t kReal = 301, kHome = 888;
        constexpr uint64_t kRealVa = 0x20000, kHomeVa = 0x900000, kHomeOffset = 1024, kView = 128;
        bridge::BridgeOptions options;
        uint32_t next_id = 5000;
        options.id_allocator = [&next_id] { return next_id++; };
        options.relocation_home = [](uint32_t id) { return id == kHome; };
        if (with_hook) {
            options.storage_home_range = [](uint32_t id, uint64_t offset, uint64_t* va, uint64_t* size) {
                if (id != kHome || offset != kHomeOffset) {
                    return false;
                }
                *va = kRealVa + 0x40;  // the UAV's address: 64 bytes into the real buffer
                *size = kView;
                return true;
            };
        }
        bridge::StateBridgeDevice device(heaps, options, &states);
        device.register_buffer(kReal, kRealVa, 4096);
        device.register_buffer(kHome, kHomeVa, 4096);
        constexpr uint64_t kCs = 0xC5;
        device.register_shader_module(kCs, 3);
        d3d::DescriptorHeap* heap = nullptr;
        d3d::DescriptorHeapDesc hd;
        hd.type = d3d::DescriptorHeapType::CbvSrvUav;
        hd.num_descriptors = 4;
        hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
        CHECK(heaps.create_heap(hd, &heap) == d3d::Status::Ok);
        // As Device::view_at_address writes it: the home at its aligned offset, in 4-byte elements.
        d3d::ViewDesc uav;
        uav.dimension = d3d::ViewDimension::Buffer;
        uav.first_element = kHomeOffset / 4;
        uav.num_elements = kView / 4;
        uav.structure_byte_stride = 4;
        CHECK(heaps.create_unordered_access_view(kHome, 0, &uav, heap->cpu_handle(0)) == d3d::Status::Ok);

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

        // GPU state before the stream: an earlier GPU writer left 41 in the real record's word 0; the
        // home still holds the CPU's bytes (zero).
        Replay replay;
        replay.stage_pipeline = cpso->pipeline_id();
        replay.buffers[kReal].assign(4096, 0);
        replay.buffers[kHome].assign(4096, 0);
        replay.set_word(kReal, 0x40, 41);
        replay.set_word(kReal, 0x40 + kView, 0x5EED);  // past the view: never touched
        replay.run(decode(enc));
        CHECK(replay.stage_dispatches == 2);
        if (with_hook) {
            // in + out around each dispatch; the later reader of the real buffer sees the stage's words.
            CHECK(replay.copies == 4);
            CHECK(replay.word(kReal, 0x40) == 43);
            CHECK(replay.word(kReal, 0x44) == 0xC0DEu);
            CHECK(list.stats().home_writebacks == 2 && list.stats().home_writeback_bytes == 2 * kView);
            CHECK(list.stats().home_writeback_skipped == 0);
        } else {
            // Without the range hook (the earlier behaviour): the result stays in the home.
            CHECK(replay.copies == 0);
            CHECK(replay.word(kReal, 0x40) == 41 && replay.word(kReal, 0x44) == 0);
            CHECK(replay.word(kHome, kHomeOffset) == 2);
        }
        CHECK(replay.word(kReal, 0x40 + kView) == 0x5EED);
    }
}

}  // namespace

int main() {
    test_plan();
    test_writable_unaligned_view_round_trip();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_storage_home_writeback: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_storage_home_writeback: ok");
    return 0;
}

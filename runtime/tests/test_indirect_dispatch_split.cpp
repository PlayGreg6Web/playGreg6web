// Oversize indirect dispatch split (#3119, gpu/indirect_dispatch_split.h): the planner covers exactly
// the record's workgroups with the right base ids, and the bridge emits the split clamp (kind 5) and
// one DispatchIndirect per 256-byte slot when PG6_INDIRECT_SPLIT is on.
#include "gpu/indirect_dispatch_split.h"
#include "gpu/state_bridge.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;
namespace gpu = playgta6::gpu;
namespace split = playgta6::gpu::indirect_split;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_indirect_dispatch_split.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// Every workgroup id in [0, grid_x) is covered exactly once: slot k covers [base_x, base_x + x).
void check_covers(uint32_t x, uint32_t y, uint32_t z, uint32_t slots, uint32_t want_x) {
    std::vector<split::Slot> s(slots);
    const split::Plan p = split::plan(x, y, z, slots, s.data());
    CHECK(p.grid_x == want_x);
    uint64_t next = 0;
    uint64_t groups = 0;
    for (uint32_t k = 0; k < slots; ++k) {
        CHECK(s[k].x <= split::kMaxDim && s[k].y <= split::kMaxDim && s[k].z <= split::kMaxDim);
        CHECK(s[k].base_x == k * split::kMaxDim);
        CHECK(s[k].grid_x == p.grid_x && s[k].grid_y == p.grid_y && s[k].grid_z == p.grid_z);
        if (s[k].x != 0) {
            CHECK(s[k].base_x == next);  // contiguous, no gap or overlap
            next = uint64_t{s[k].base_x} + s[k].x;
        }
        groups += uint64_t{s[k].x} * s[k].y * s[k].z;
    }
    CHECK(next == want_x);
    CHECK(groups == uint64_t{want_x} * p.grid_y * p.grid_z);
}

void test_plan_covers_exactly() {
    // The #3119 record: 1,843,200 x 1 x 1 = 28 full slots + 8,220.
    check_covers(1843200, 1, 1, 32, 1843200);
    {
        split::Slot s[32];
        const split::Plan p = split::plan(1843200, 1, 1, 32, s);
        CHECK(p.oversize && p.split && !p.dropped);
        CHECK(s[27].x == 65535 && s[28].x == 1843200 - 28u * 65535u && s[28].base_x == 28u * 65535u);
        CHECK(s[29].x == 0 && s[31].x == 0);
    }
    check_covers(65535, 4, 1, 32, 65535);   // fits: one slot
    check_covers(65536, 1, 1, 32, 65536);   // one past: 65535 + 1
    check_covers(131070, 3, 2, 2, 131070);  // exactly two slots
    check_covers(1, 1, 1, 2, 1);
    check_covers(0, 1, 1, 4, 0);  // no work: every slot empty
    {
        split::Slot s[4];
        const split::Plan p = split::plan(0, 1, 1, 4, s);
        CHECK(!p.oversize && !p.split && !p.dropped && s[0].x == 0);
    }
    // More than the slots hold: cut to slots * 65535 and counted as dropped.
    check_covers(1000000, 1, 1, 4, 4 * 65535);
    {
        split::Slot s[4];
        CHECK(split::plan(1000000, 1, 1, 4, s).dropped);
    }
    // x * y * z capped at 2^22 (the TDR guard): 1,843,200 x 4 -> x = 2^22 / 4.
    check_covers(1843200, 4, 1, 32, split::kMaxSplitGroups / 4);
    // y and z clamped per dimension; x covers what the cap leaves.
    {
        split::Slot s[2];
        const split::Plan p = split::plan(10, 70000, 1, 2, s);
        CHECK(p.grid_y == 65535 && p.oversize && p.dropped && !p.split);
    }
    // Garbage record: bounded.
    check_covers(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 32, 1);
}

void test_slots_for() {
    CHECK(split::slots_for(0, bridge::kIndirectWindowBytes) == 0);
    CHECK(split::slots_for(1, bridge::kIndirectWindowBytes) == split::kMaxSlots);
    CHECK(split::slots_for(2, bridge::kIndirectWindowBytes) == split::kMaxSlots / 2);
    CHECK(split::slots_for(16, bridge::kIndirectWindowBytes) == 2);
    CHECK(split::slots_for(17, bridge::kIndirectWindowBytes) == 0);  // falls back to the plain clamp
    CHECK(bridge::kIndirectWindowBytes >= split::kWindowBytes);
    CHECK(bridge::kIndirectWindowBytes >= bridge::kMaxIndirectCommands * 28u);
}

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t offset = 0) {
    std::vector<Packet> out;
    while (offset + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + offset, sizeof(h));
        if (offset + sizeof(h) + h.payload_bytes > enc.size()) break;
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(enc.data() + offset + sizeof(h), enc.data() + offset + sizeof(h) + h.payload_bytes);
        out.push_back(std::move(p));
        offset += sizeof(h) + h.payload_bytes;
    }
    return out;
}

template <typename T>
T pod(const Packet& p, size_t offset = 0) {
    T v{};
    if (offset + sizeof(T) <= p.payload.size()) std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    return v;
}

size_t count_op(const std::vector<Packet>& p, GpuOpcode op) {
    size_t n = 0;
    for (const Packet& x : p) n += x.opcode == op ? 1 : 0;
    return n;
}

// The clamp's params as uploaded right before its pipeline is set (WriteBuffer payload: header, then 8 words).
bool clamp_params(const std::vector<Packet>& p, uint32_t (&out)[8]) {
    for (size_t i = 0; i + 1 < p.size(); ++i) {
        if (p[i].opcode == GpuOpcode::WriteBuffer && p[i + 1].opcode == GpuOpcode::SetComputePipeline &&
            p[i].payload.size() >= 32) {
            std::memcpy(out, p[i].payload.data() + p[i].payload.size() - 32, 32);
            return true;
        }
    }
    return false;
}

std::vector<Packet> run_dispatch(bool enabled, uint32_t commands, uint32_t* ring_id) {
    split::set_enabled_for_testing(enabled ? 1 : 0);
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    auto next = std::make_shared<std::atomic<uint32_t>>(5000);
    bridge::BridgeOptions o;
    o.id_allocator = [next]() { return next->fetch_add(1, std::memory_order_relaxed); };
    bridge::StateBridgeDevice device(heaps, o, &states);
    constexpr uint32_t kArgs = 401;
    constexpr uint64_t kCs = 0x9301ull;
    device.register_buffer(kArgs, 0x20000, 256);
    device.register_shader_module(kCs, 10);
    d3d::RootSignatureDesc rs;
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());
    device.register_pipeline_layout(kCs, 0, bridge::PipelineLayoutDesc{});
    pso::D3D12ComputePsoDesc desc;
    desc.cs = kCs;
    auto cpso = device.create_compute_pipeline_state(desc, &root);
    CHECK(cpso != nullptr && cpso->pipeline_id() != 0);
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    bridge::IndirectExecution ie{};
    ie.kind = bridge::IndirectKind::Dispatch;
    ie.max_count = commands;
    ie.stride = 12;
    ie.args_buffer = kArgs;
    CHECK(list.ExecuteIndirect(ie));
    CHECK(list.stats().indirect_commands == commands);
    list.Close();
    split::set_enabled_for_testing(-1);
    std::vector<Packet> p = decode(enc);
    *ring_id = 0;
    for (const Packet& x : p) {
        if (x.opcode == GpuOpcode::DispatchIndirect) {
            *ring_id = pod<GpuIndirectPayload>(x).buffer_id;
            break;
        }
    }
    return p;
}

void test_bridge_split_packets() {
    split::reset_for_testing();
    uint32_t ring = 0;
    {  // Off: the plain clamp (kind 2), one DispatchIndirect per command, 12 bytes apart.
        const std::vector<Packet> p = run_dispatch(false, 2, &ring);
        uint32_t params[8] = {};
        CHECK(clamp_params(p, params) && params[5] == 2u);
        CHECK(count_op(p, GpuOpcode::DispatchIndirect) == 2);
        std::vector<uint64_t> offsets;
        for (const Packet& x : p) {
            if (x.opcode == GpuOpcode::DispatchIndirect) offsets.push_back(pod<GpuIndirectPayload>(x).offset);
        }
        CHECK(offsets.size() == 2 && offsets[1] - offsets[0] == 12);
        // The clamp bind group carries the counters (binding 4); one counter readback is issued.
        bool five = false;
        for (const Packet& x : p) {
            if (x.opcode == GpuOpcode::CreateBindGroupLayout && pod<GpuCreateBindGroupLayoutPayload>(x).entry_count == 5) {
                five = true;
            }
        }
        CHECK(five);
        CHECK(count_op(p, GpuOpcode::ReadbackBuffer) <= 1);
    }
    {  // On, 2 commands: 16 slots each, kind 5 with params[6] carrying (tag << 8) | 16, 32 DispatchIndirect 256 bytes apart.
        const std::vector<Packet> p = run_dispatch(true, 2, &ring);
        uint32_t params[8] = {};
        CHECK(clamp_params(p, params) && params[5] == split::kClampKind && (params[6] & 0xFFu) == 16u &&
              (params[6] >> 8u) != 0u);
        CHECK(count_op(p, GpuOpcode::DispatchIndirect) == 32);
        std::vector<uint64_t> offsets;
        for (const Packet& x : p) {
            if (x.opcode == GpuOpcode::DispatchIndirect) {
                CHECK(pod<GpuIndirectPayload>(x).buffer_id == ring);
                offsets.push_back(pod<GpuIndirectPayload>(x).offset);
            }
        }
        for (size_t k = 1; k < offsets.size(); ++k) {
            CHECK(offsets[k] - offsets[k - 1] == split::kSlotBytes);
        }
        CHECK(!offsets.empty() && offsets[0] % split::kSlotBytes == 0);
    }
    {  // On, 17 commands: no two slots fit each, so the plain clamp runs.
        const std::vector<Packet> p = run_dispatch(true, 17, &ring);
        uint32_t params[8] = {};
        CHECK(clamp_params(p, params) && params[5] == 2u);
        CHECK(count_op(p, GpuOpcode::DispatchIndirect) == 17);
    }
    const std::string js = split::report_json();
    CHECK(js.find("\"oversize_commands\":") != std::string::npos);
    CHECK(js.find("\"split_executions\":1,") != std::string::npos);
    CHECK(js.find("\"split_dispatches\":32") != std::string::npos);
    CHECK(gpu::indirect_skip_table().json().find("\"oversize_dispatch\":{") != std::string::npos);
}

// The clamp shader carries the split kind and the counters binding.
void test_clamp_wgsl() {
    const std::string w = bridge::indirect_clamp_wgsl();
    CHECK(w.find("@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;") != std::string::npos);
    CHECK(w.find("fn split_dispatch(") != std::string::npos);
    CHECK(w.find("const MAX_SPLIT_GROUPS: u32 = 4194304u;") != std::string::npos);
    CHECK(split::kMaxSplitGroups == 4194304u);
    CHECK(w.find("let slots = clamp(p.index_limit & 0xFFu, 1u, 32u);") != std::string::npos);
    CHECK(w.find("let shader_tag = p.index_limit >> 8u;") != std::string::npos);
    CHECK(split::kMaxSlots == 32u);
    CHECK(bridge::indirect_clamp_wgsl_for_kind(split::kClampKind).find("const EXPECT_KIND: u32 = 5u;") !=
          std::string::npos);
}

void test_oversize_readback_throttling() {
    split::reset_for_testing();
    CHECK(split::kDefaultReadbackInterval == 4096u);
    split::OversizeReadback rb;
    CHECK(rb.interval() == split::kDefaultReadbackInterval);

    // First call is immediately ready (issued_ == 0).
    CHECK(rb.poll_and_ready());
    uint64_t dst_addr = 0;
    uint64_t done_addr = 0;
    CHECK(rb.issue(&dst_addr, &done_addr) == 1u);
    CHECK(dst_addr != 0u && done_addr != 0u);

    // While in flight, never becomes ready regardless of dispatch count.
    for (uint32_t i = 0; i < split::kDefaultReadbackInterval + 64u; ++i) {
        CHECK(!rb.poll_and_ready());
    }

    // Complete readback #1: consumes and publishes counters + per-shader oversize table.
    const uint64_t kHash = 0x1122334455667788ull;
    const uint32_t tag = split::register_shader(kHash);
    CHECK(tag != 0u);
    CHECK(!split::shader_seen_oversize(kHash));
    auto* words = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_addr));
    words[0] = 3u;
    words[1] = 131072u;
    words[2] = 1u;
    words[3] = 2u;
    words[4] = tag;
    words[5] = 131072u;
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uintptr_t>(done_addr));
    done->store(1u, std::memory_order_release);

    for (uint32_t i = 1; i < split::kDefaultReadbackInterval; ++i) {
        CHECK(!rb.poll_and_ready());
    }
    CHECK(rb.poll_and_ready());
    CHECK(split::shader_seen_oversize(kHash));
    const std::string js = split::report_json();
    CHECK(js.find("\"oversize_commands\":3,") != std::string::npos);
    CHECK(js.find("\"readbacks\":1,") != std::string::npos);
    CHECK(js.find("\"hash\":\"0x1122334455667788\",\"max_x\":131072") != std::string::npos);

    // Custom interval works and 0 clamps safely to 1.
    rb.set_interval(0u);
    CHECK(rb.interval() == 1u);
    rb.set_interval(4u);
    CHECK(rb.interval() == 4u);
    CHECK(rb.issue(&dst_addr, &done_addr) == 2u);
    done->store(2u, std::memory_order_release);
    CHECK(!rb.poll_and_ready());
    CHECK(!rb.poll_and_ready());
    CHECK(!rb.poll_and_ready());
    CHECK(rb.poll_and_ready());
}

void test_adaptive_discovery_and_headroom() {
    split::reset_for_testing();
    const uint64_t kHash = 0x8fb86b3fabf5f9a2ull;
    CHECK(split::slots_for_shader(kHash, 1u, split::kWindowBytes) == 0u);

    // CPU-visible pre-observation immediately enables splitting with 2x headroom (min 4 slots).
    split::note_observed_oversize(kHash, 182774u);  // needed = ceil(182774 / 65535) = 3 -> headroom = 6
    CHECK(split::shader_seen_oversize(kHash));
    CHECK(split::slots_for_shader(kHash, 1u, split::kWindowBytes) == 6u);
    CHECK(split::slots_for_shader(kHash, 8u, split::kWindowBytes) == 4u);  // clamped to 32 / 8 = 4

    // Singleton readback uses adaptive discovery cadence (64) when a new shader is registered,
    // and relaxes back to kDefaultReadbackInterval (4096) once steady.
    split::reset_for_testing();
    split::OversizeReadback& global_rb = split::readback();
    CHECK(global_rb.poll_and_ready());
    uint64_t dst_addr = 0, done_addr = 0;
    CHECK(global_rb.issue(&dst_addr, &done_addr) == 1u);
    auto* done = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uintptr_t>(done_addr));
    auto* words = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_addr));
    std::memset(words, 0, split::kStatsWords * sizeof(uint32_t));
    done->store(1u, std::memory_order_release);

    // Register a new shader -> discovery cadence kicks in (64 dispatches instead of 4096).
    CHECK(split::register_shader(0x90e62a51572b3b05ull) != 0u);
    for (uint32_t i = 1; i < split::kDiscoveryReadbackInterval; ++i) {
        CHECK(!global_rb.poll_and_ready());
    }
    CHECK(global_rb.poll_and_ready());

    // Issue readback #2 with no new shaders and no new drops -> relaxes to kDefaultReadbackInterval.
    CHECK(global_rb.issue(&dst_addr, &done_addr) == 2u);
    done->store(2u, std::memory_order_release);
    for (uint32_t i = 1; i < split::kDiscoveryReadbackInterval + 10u; ++i) {
        CHECK(!global_rb.poll_and_ready());
    }
    for (uint32_t i = split::kDiscoveryReadbackInterval + 10u; i < split::kDefaultReadbackInterval; ++i) {
        CHECK(!global_rb.poll_and_ready());
    }
    CHECK(global_rb.poll_and_ready());
}

}  // namespace

int main() {
    test_plan_covers_exactly();
    test_slots_for();
    test_clamp_wgsl();
    test_bridge_split_packets();
    test_oversize_readback_throttling();
    test_adaptive_discovery_and_headroom();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_indirect_dispatch_split: ok\n");
    return 0;
}

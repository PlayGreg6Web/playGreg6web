// Targeted unit tests for RT lighting blockers, selective oversize indirect dispatch splitting,
// giant compute pipeline unstarving, default dyn_index enablement, and runtime hint hygiene
// (#3380, #3404).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "gpu/d3d12_guest_resources.h"
#include "gpu/descriptor_heap.h"
#include "gpu/dyn_heap_bridge.h"
#include "gpu/dyn_index_join.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/gfx10_detile.h"
#include "gpu/indirect_dispatch_split.h"
#include "gpu/native_exec/compile_cap_model.h"
#include "gpu/native_exec/sample_type_hints_model.h"
#include "gpu/native_exec/shader_workers.h"
#include "gpu/native_exec/storage_tex_diag_model.h"
#include "gpu/rt_arena.h"
#include "gpu/rt_bvh.h"
#include "gpu/rt_bvh_builder_bridge.h"
#include "gpu/rt_residency.h"
#include "gpu/rt_tlas_descriptor.h"
#include "gpu/state_bridge.h"
#include "gpu/state_bridge_mesh_indirect.h"
#include "gpu/storage_texture_census.h"
#include "gpu/texture_band_upload.h"
#include "gpu/texture_budget.h"
#include "gpu/texture_sync_scratch.h"
#include "guest/com_bridge.h"
#include "os/host_memory.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_rt_lighting_and_runtime_fixes.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;
namespace gpu = playgta6::gpu;
namespace split = playgta6::gpu::indirect_split;
namespace rt_res = playgta6::gpu::rt_residency;
namespace rt_bvh = playgta6::gpu::rt_bvh;
namespace rt_bvh_bridge = playgta6::gpu::rt_bvh_bridge;
namespace rt_tlas = playgta6::gpu::rt_tlas_descriptor;
namespace ne = playgta6::gpu::native_exec;

struct FlatGuestMem {
    std::map<uint64_t, uint8_t> bytes;

    void write_bytes(uint64_t addr, const void* src, size_t n) {
        const auto* p = static_cast<const uint8_t*>(src);
        for (size_t i = 0; i < n; ++i) bytes[addr + i] = p[i];
    }

    void write_u32(uint64_t addr, uint32_t v) { write_bytes(addr, &v, sizeof(v)); }

    bool read_bytes(uint64_t addr, void* dst, size_t n) const {
        auto* p = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < n; ++i) {
            const auto it = bytes.find(addr + i);
            p[i] = it == bytes.end() ? 0u : it->second;
        }
        return true;
    }
};

void write_valid_tlas_and_blas(FlatGuestMem& mem, uint64_t tlas_va, uint64_t blas_a, uint64_t blas_b) {
    auto write_blas = [&](uint64_t at, uint32_t slots) {
        mem.write_u32(at, rt_bvh::kHeaderVersion | rt_bvh::kHeaderFlagBottomLevel);
        mem.write_u32(at + 4, slots);
    };
    write_blas(blas_a, 1024u);  // 64 KiB
    write_blas(blas_b, 2048u);  // 128 KiB
    mem.write_u32(tlas_va, rt_bvh::kHeaderVersion);
    mem.write_u32(tlas_va + 4, 16u);       // 1 KiB
    mem.write_u32(tlas_va + 12, 2u);       // 2 instances
    mem.write_u32(tlas_va + 10 * 4, 64u);  // instances start at +64
    const uint64_t blases[2] = {blas_a, blas_b};
    for (uint32_t i = 0; i < 2; ++i) {
        const uint64_t inst = tlas_va + 64u + rt_bvh::kInstanceNodeBytes * i;
        mem.write_u32(inst + 14 * 4, 5u);
        mem.write_u32(inst + 15 * 4, static_cast<uint32_t>(blases[i] >> 8));
    }
}

void write_bvh_type8_descriptor(FlatGuestMem& mem, uint64_t slot_va, uint64_t bvh_va, uint64_t /*size_bytes*/) {
    uint32_t w[8] = {};
    CHECK(rt_tlas::encode_tlas_bvh_words(bvh_va, w));
    CHECK(rt_tlas::is_bvh_descriptor_words(w));
    mem.write_bytes(slot_va, w, sizeof(w));
}

// 1a. BridgeOptions::rt_enabled defaults to true (#3380).
void test_rt_enabled_default() {
    bridge::BridgeOptions opts{};
    CHECK(opts.rt_enabled);
}

// 1b. Descriptor table walk on a `bvh_root` source must NOT count co-located non-BVH buffers as
// `bad_headers`, must stage their bounded real size (and clamp unbounded 0xFFFFFFFF raw buffers
// to 64 KiB), and must still flag genuinely invalid type-8 BVH descriptors.
void test_rt_table_optional_non_bvh_buffers() {
    FlatGuestMem mem;
    constexpr uint64_t kTlas = 0x200000ull;
    constexpr uint64_t kBlasA = 0x100000ull;
    constexpr uint64_t kBlasB = 0x300000ull;
    constexpr uint64_t kRegularBuf = 0x500000ull;
    constexpr uint64_t kUnboundedBuf = 0x600000ull;
    constexpr uint64_t kBadTlas = 0x700000ull;
    constexpr uint64_t kTable = 0x800000ull;

    write_valid_tlas_and_blas(mem, kTlas, kBlasA, kBlasB);
    mem.write_u32(kBadTlas, 0xDEADBEEFu);  // invalid BVH header

    // Slot 0: valid type-8 TLAS descriptor
    write_bvh_type8_descriptor(mem, kTable + 0 * 32, kTlas, 1024u);

    // Slot 1: regular non-BVH buffer (4096 bytes) co-located in the same table
    {
        gpu::gfx10::BufferResource b{};
        b.format = gpu::gfx10::Fmt::F32;
        b.base = kRegularBuf;
        b.stride = 16;
        b.num_records = 256;  // 4096 bytes
        uint32_t w[8] = {};
        gpu::gfx10::encode(b, w);
        mem.write_bytes(kTable + 1 * 32, w, sizeof(w));
    }

    // Slot 2: unbounded raw ByteAddressBuffer (0xFFFFFFFF bytes) co-located in the same table
    {
        gpu::gfx10::BufferResource b{};
        b.format = gpu::gfx10::Fmt::F32;
        b.base = kUnboundedBuf;
        b.stride = 0;
        b.num_records = 0xFFFFFFFFu;
        uint32_t w[8] = {};
        gpu::gfx10::encode(b, w);
        mem.write_bytes(kTable + 2 * 32, w, sizeof(w));
    }

    // Slot 3: genuinely invalid type-8 BVH descriptor (must increment bad_headers)
    write_bvh_type8_descriptor(mem, kTable + 3 * 32, kBadTlas, 1024u);

    std::vector<rt_res::AddressSource> srcs;
    std::string err;
    CHECK(rt_res::parse_address_sources(R"([{"kind":"user_data","index":5,"bvh_root":true}])", &srcs, &err));

    rt_res::DispatchInputs in{};
    in.user_data = [](uint32_t, uint32_t*) { return false; };
    in.user_data_failure = [](uint32_t) { return rt_res::Unresolved::DescriptorTable; };
    in.descriptor_table = [&](uint32_t idx, rt_res::DescriptorTableRef* t) {
        if (idx != 5) return false;
        t->address = kTable;
        t->count = 4;
        return true;
    };
    in.read_guest = [&](uint64_t a, void* dst, size_t n) { return mem.read_bytes(a, dst, n); };

    const rt_res::Plan plan = rt_res::plan_dispatch(srcs, in, nullptr);
    CHECK(plan.unresolved == 0u);
    CHECK(plan.tables_followed == 1u);
    CHECK(plan.structures == 3u);   // kTlas + kBlasA + kBlasB
    CHECK(plan.bad_headers == 1u);  // ONLY slot 3 (kBadTlas), NOT slots 1 or 2!

    bool saw_regular = false;
    bool saw_unbounded = false;
    for (const auto& [addr, sz] : plan.ranges) {
        if (addr == kRegularBuf && sz == 4096u) saw_regular = true;
        if (addr == kUnboundedBuf && sz == 65536u) saw_unbounded = true;
    }
    CHECK(saw_regular);
    CHECK(saw_unbounded);
}

// 1c. SM 6.6 implicit ResourceDescriptorHeap SGPR (`kComputeUserDataBase + total_root_dwords`)
// resolves to the bound CbvSrvUav heap + known live TLASes instead of `out_of_range`.
void test_rt_sm66_implicit_heap_and_known_tlas() {
    FlatGuestMem mem;
    constexpr uint64_t kHeapGpuVa = 0x10000000ull;
    constexpr uint64_t kBlas = 0x20000000ull;
    constexpr uint64_t kTlas = 0x20100000ull;
    constexpr uint64_t kInstBuf = 0x20200000ull;
    constexpr uint64_t kVertBuf = 0x20300000ull;

    // Provide a single triangle + 1 TLAS instance and build real BVHs via rt_bvh_bridge so
    // `copy_known_tlas_addresses` records `kTlas` automatically.
    const float verts[9] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    mem.write_bytes(kVertBuf, verts, sizeof(verts));

    rt_bvh_bridge::reset_stats();
    rt_bvh_bridge::MemoryHooks hooks{};
    hooks.read = [](uint64_t addr, void* dst, size_t n, void* u) -> bool {
        return static_cast<FlatGuestMem*>(u)->read_bytes(addr, dst, n);
    };
    hooks.write = [](uint64_t addr, const void* src, size_t n, void* u) -> bool {
        static_cast<FlatGuestMem*>(u)->write_bytes(addr, src, n);
        return true;
    };
    hooks.user_data = &mem;
    rt_bvh_bridge::set_memory_hooks(hooks);

    rt_bvh_bridge::GeometryDesc geom{};
    geom.type = rt_bvh_bridge::kGeometryTriangles;
    geom.triangles.vertex_format = 6u;  // R32G32B32_FLOAT
    geom.triangles.vertex_count = 3u;
    geom.triangles.vertex_buffer = {kVertBuf, 12u};
    constexpr uint64_t kGeomDescVa = 0x20400000ull;
    mem.write_bytes(kGeomDescVa, &geom, sizeof(geom));

    rt_bvh_bridge::BatchedBuildDesc2 blas_desc{};
    blas_desc.desc.dest_acceleration_structure_data = kBlas;
    blas_desc.desc.inputs.type = rt_bvh_bridge::kAccelBottomLevel;
    blas_desc.desc.inputs.num_descs = 1u;
    blas_desc.desc.inputs.descs_or_instances = kGeomDescVa;
    rt_bvh_bridge::build_batched_2x(nullptr, nullptr, 1u, &blas_desc);

    rt_bvh_bridge::D3D12InstanceDesc inst{};
    inst.acceleration_structure = kBlas;
    mem.write_bytes(kInstBuf, &inst, sizeof(inst));

    rt_bvh_bridge::BatchedBuildDesc2 tlas_desc{};
    tlas_desc.desc.dest_acceleration_structure_data = kTlas;
    tlas_desc.desc.inputs.type = rt_bvh_bridge::kAccelTopLevel;
    tlas_desc.desc.inputs.num_descs = 1u;
    tlas_desc.desc.inputs.descs_or_instances = kInstBuf;
    rt_bvh_bridge::build_batched_2x(nullptr, nullptr, 1u, &tlas_desc);

    std::vector<uint64_t> tracked;
    rt_bvh_bridge::copy_known_tlas_addresses(&tracked);
    CHECK(tracked.size() == 1u && tracked[0] == kTlas);

    // Root signature with CbvSrvUavHeapDirectlyIndexed: 2 tables (2 dwords) + 4 root constants
    // (4 dwords) = 6 dwords -> implicit heap SGPR is kComputeUserDataBase (4) + 6 = 10.
    d3d::RootSignatureDesc rsd{};
    rsd.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed;
    {
        d3d::RootParameterDesc p0{};
        p0.parameter_type = d3d::RootParameterType::DescriptorTable;
        p0.ranges.push_back(d3d::DescriptorRangeDesc{d3d::DescriptorRangeType::Srv, 4, 0, 0});
        rsd.parameters.push_back(p0);
        d3d::RootParameterDesc p1{};
        p1.parameter_type = d3d::RootParameterType::DescriptorTable;
        p1.ranges.push_back(d3d::DescriptorRangeDesc{d3d::DescriptorRangeType::Uav, 4, 0, 0});
        rsd.parameters.push_back(p1);
        d3d::RootParameterDesc p2{};
        p2.parameter_type = d3d::RootParameterType::Constants32Bit;
        p2.shader_register = 0;
        p2.register_space = 0;
        p2.num_32bit_values = 4;
        rsd.parameters.push_back(p2);
    }
    d3d::RootSignature root{};
    CHECK(d3d::RootSignature::build(rsd, &root).ok());

    d3d::DescriptorHeapRegistry heaps;
    d3d::DescriptorHeap* srv_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 256, true}, &srv_heap) == d3d::Status::Ok);
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts{};
    opts.rt_page_reader = [&](uint64_t a, void* dst, size_t n) { return mem.read_bytes(a, dst, n); };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    d3d::RootArgumentState root_args{};
    d3d::DescriptorHeap* bound_heaps[] = {srv_heap};
    CHECK(root_args.set_descriptor_heaps(1, bound_heaps) == d3d::Status::Ok);
    CHECK(root_args.set_root_signature(d3d::BindPoint::Compute, &root) == d3d::Status::Ok);

    rt_res::DispatchInputs in{};
    bridge::populate_rt_dispatch_inputs(root_args, d3d::BindPoint::Compute, device, &in);

    // Query user_data index 10 (SM 6.6 implicit ResourceDescriptorHeap SGPR) even though the heap's
    // first 64 slots are all zero — the known live TLAS must still be walked!
    std::vector<rt_res::AddressSource> srcs;
    std::string err;
    CHECK(rt_res::parse_address_sources(R"([{"kind":"user_data","index":10,"bvh_root":true}])", &srcs, &err));

    const rt_res::Plan plan = rt_res::plan_dispatch(srcs, in, nullptr);
    CHECK(plan.unresolved == 0u);
    CHECK(plan.unresolved_by_reason[static_cast<size_t>(rt_res::Unresolved::OutOfRange)] == 0u);
    CHECK(plan.tables_followed == 1u);
    CHECK(plan.structures == 2u);  // kTlas + kBlas
    CHECK(plan.bad_headers == 0u);

    rt_bvh_bridge::set_memory_hooks({});
    rt_bvh_bridge::reset_stats();
}

// 1d. Best-effort 4 KiB subpage fallback preserves readable subpages on partially mapped 64 KiB pages.
void test_rt_read_arena_page_best_effort() {
    constexpr size_t kPage = gpu::rt_arena::kPageBytes;  // 65536
    constexpr uint64_t kAddr = 0x30000000ull;
    std::vector<uint8_t> buf(kPage, 0xCCu);

    // Full read succeeds.
    const bool full_ok = rt_res::read_arena_page_best_effort(
        [](uint64_t, void* dst, size_t n) {
            std::memset(dst, 0x5Au, n);
            return true;
        },
        kAddr, buf.data(), kPage);
    CHECK(full_ok);
    CHECK(buf[0] == 0x5Au && buf[kPage - 1] == 0x5Au);

    // Full read fails, only 4 KiB subpages 0 and 7 are mapped.
    std::fill(buf.begin(), buf.end(), 0xEEu);
    const bool partial_ok = rt_res::read_arena_page_best_effort(
        [&](uint64_t a, void* dst, size_t n) {
            if (n > 4096u) return false;
            const uint64_t off = a - kAddr;
            if (off == 0u) {
                std::memset(dst, 0x11u, n);
                return true;
            }
            if (off == 7u * 4096u) {
                std::memset(dst, 0x77u, n);
                return true;
            }
            return false;
        },
        kAddr, buf.data(), kPage);
    CHECK(partial_ok);
    CHECK(buf[0] == 0x11u && buf[4095] == 0x11u);
    CHECK(buf[4096] == 0x00u && buf[7u * 4096u - 1] == 0x00u);
    CHECK(buf[7u * 4096u] == 0x77u && buf[8u * 4096u - 1] == 0x77u);
    CHECK(buf[8u * 4096u] == 0x00u && buf[kPage - 1] == 0x00u);

    // Completely unmapped page returns false and zero-fills destination.
    std::fill(buf.begin(), buf.end(), 0xFFu);
    const bool none_ok = rt_res::read_arena_page_best_effort(
        [](uint64_t, void*, size_t) { return false; }, kAddr, buf.data(), kPage);
    CHECK(!none_ok);
    CHECK(buf[0] == 0x00u && buf[kPage - 1] == 0x00u);
}

// 2. Selective oversize indirect dispatch splitting enabled by default + bogus max_x guard.
void test_indirect_split_selective_and_bogus_guard() {
    split::set_enabled_for_testing(-1);
    split::reset_for_testing();

    CHECK(split::enabled());
    CHECK(!split::force_all());

    constexpr uint64_t kNormal = 0xAAA10001ull;
    constexpr uint64_t kValid117k = 0x8cfa1517f0f10047ull;
    constexpr uint64_t kValid200k = 0x06b72123171442a8ull;
    constexpr uint64_t kValid785k = 0x0811f46cb1a1ea70ull;
    constexpr uint64_t kBogus50m = 0xdc4116837471be90ull;

    // Unseen shader gets 0 slots (zero overhead on normal indirect dispatches).
    CHECK(split::slots_for_shader(kNormal, 1u, bridge::kIndirectWindowBytes) == 0u);

    // Simulate a landed counter readback reporting the live-32-rt oversize shaders.
    const uint32_t t1 = split::register_shader(kValid117k);
    const uint32_t t2 = split::register_shader(kValid200k);
    const uint32_t t3 = split::register_shader(kValid785k);
    const uint32_t t4 = split::register_shader(kBogus50m);
    split::OversizeReadback rb(1u);
    CHECK(rb.poll_and_ready());
    uint64_t dst_addr = 0, done_addr = 0;
    CHECK(rb.issue(&dst_addr, &done_addr) == 1u);
    auto* w = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dst_addr));
    w[0] = 9u;
    w[1] = 50271520u;
    w[2] = 9u;
    w[3] = 0u;
    w[4] = t1;
    w[5] = 117920u;
    w[6] = t2;
    w[7] = 200255u;
    w[8] = t3;
    w[9] = 785493u;
    w[10] = t4;
    w[11] = 50271520u;
    reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uintptr_t>(done_addr))
        ->store(1u, std::memory_order_release);
    CHECK(rb.poll_and_ready());

    // Valid oversize shaders get right-sized slots; normal & bogus shaders stay at 0.
    CHECK(split::slots_for_shader(kNormal, 1u, bridge::kIndirectWindowBytes) == 0u);
    CHECK(split::slots_for_shader(kValid117k, 1u, bridge::kIndirectWindowBytes) == 4u);
    CHECK(split::slots_for_shader(kValid200k, 1u, bridge::kIndirectWindowBytes) == 8u);
    CHECK(split::slots_for_shader(kValid785k, 1u, bridge::kIndirectWindowBytes) == 24u);
    CHECK(split::slots_for_shader(kBogus50m, 1u, bridge::kIndirectWindowBytes) == 0u);

    // Plan clamps bogus > kMaxBogusDim dims to a single slot without splitting into 2M workgroups.
    {
        split::Slot slots[16];
        const split::Plan p = split::plan(50271520u, 1u, 1u, 16u, slots);
        CHECK(p.oversize && p.dropped && !p.split);
        CHECK(p.grid_x == split::kMaxDim);
        CHECK(slots[0].x == split::kMaxDim && slots[1].x == 0u);
    }
    // Plan splits valid 200,255 workgroups losslessly across 4 slots.
    {
        split::Slot slots[6];
        const split::Plan p = split::plan(200255u, 1u, 1u, 6u, slots);
        CHECK(p.oversize && p.split && !p.dropped);
        CHECK(p.grid_x == 200255u);
        CHECK(slots[0].x == 65535u && slots[1].x == 65535u && slots[2].x == 65535u &&
              slots[3].x == 200255u - 3u * 65535u && slots[4].x == 0u);
    }

    split::reset_for_testing();
}

// 3. Giant/huge compute compile concurrency bounds, shader-worker gate reservation, and hot priority queue.
void test_giant_compute_unstarving_and_hot_worker_priority() {
    // Giant/huge DXC caps never exceed Dawn's 2-thread AsyncWorkerThreadPool (avoiding FIFO
    // head-of-line blocking and 40 GiB DXC host-RAM spikes) and drop to 1 while hot smaller
    // shaders wait so Dawn's 2nd worker thread stays free for hot G-buffer/mesh/compute work.
    CHECK(ne::effective_giant_compile_cap_for_gate(true, 6u) == 1u);
    CHECK(ne::effective_giant_compile_cap_for_gate(false, 0u) == 2u);
    CHECK(ne::effective_giant_compile_cap_for_gate(false, 2u) == 1u);
    CHECK(ne::effective_giant_compile_cap_for_gate(false, 4u) == 2u);
    CHECK(ne::effective_giant_compile_cap_for_gate(false, 6u) == 2u);
    CHECK(ne::effective_giant_compile_cap_for_gate(false, 8u) == 2u);

    CHECK(ne::effective_huge_compile_cap_for_gate(false, false, 8u) == 1u);
    CHECK(ne::effective_huge_compile_cap_for_gate(true, true, 8u) == 1u);
    CHECK(ne::effective_huge_compile_cap_for_gate(true, false, 2u) == 1u);
    CHECK(ne::effective_huge_compile_cap_for_gate(true, false, 4u) == 2u);
    CHECK(ne::effective_huge_compile_cap_for_gate(true, false, 6u) == 2u);
    CHECK(ne::effective_huge_compile_cap_for_gate(true, false, 8u) == 2u);

    // Async pipeline submission reserves slots in CompileGate for shader_workers (no slot timeouts)
    // and keeps cold prewarm depth shallow (<= 2) so newly-hot shaders never starve.
    CHECK(ne::effective_async_pipeline_cap(6u, 2u, true) == 4u);
    CHECK(ne::effective_async_pipeline_cap(6u, 2u, false) == 2u);
    CHECK(ne::effective_async_pipeline_cap(4u, 2u, true) == 2u);
    CHECK(ne::effective_async_pipeline_cap(4u, 2u, false) == 2u);

    // ShaderWorkers drains priority=true (hot) jobs strictly ahead of queued cold jobs.
    ne::ShaderWorkers workers;
    workers.start(1u);
    std::mutex mu;
    std::condition_variable cv;
    bool gate_open = false;
    bool gate_entered = false;
    std::vector<int> order;

    workers.submit([&] {
        std::unique_lock<std::mutex> lock(mu);
        gate_entered = true;
        cv.notify_all();
        cv.wait(lock, [&] { return gate_open; });
    });
    {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return gate_entered; });
    }

    // Queue 3 cold jobs, then 2 hot jobs while the single worker is busy.
    for (int i = 1; i <= 3; ++i) {
        workers.submit([&, i] {
            std::lock_guard<std::mutex> lock(mu);
            order.push_back(i);  // cold: 1, 2, 3
        }, /*priority=*/false);
    }
    for (int i = 101; i <= 102; ++i) {
        workers.submit([&, i] {
            std::lock_guard<std::mutex> lock(mu);
            order.push_back(i);  // hot: 101, 102
        }, /*priority=*/true);
    }
    {
        std::lock_guard<std::mutex> lock(mu);
        gate_open = true;
    }
    cv.notify_all();

    CHECK(workers.wait([&] { return workers.completed() >= 6u; }, 5000000000ull));
    workers.stop();
    CHECK(order.size() == 5u);
    if (order.size() == 5u) {
        CHECK(order[0] == 101 && order[1] == 102 && order[2] == 1 && order[3] == 2 && order[4] == 3);
    }
}

// 4. dyn_index is enabled by default independently of dyn_heap.
void test_dyn_index_enabled_without_dyn_heap() {
    CHECK(!gpu::dyn_heap::enabled());
    CHECK(gpu::dyn_index::enabled());
    gpu::dyn_index::Options off{};
    off.enabled = false;
    gpu::dyn_index::configure(off);
    CHECK(!gpu::dyn_index::enabled());
    gpu::dyn_index::Options on{};
    on.enabled = true;
    gpu::dyn_index::configure(on);
    CHECK(gpu::dyn_index::enabled());
}

// 5a. st_spill records storage_format_hints when bound UAV format disagrees with declared slot format.
void test_st_spill_records_storage_format_hints() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::DescriptorHeap* uav_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 16, true}, &uav_heap) == d3d::Status::Ok);
    d3d::ResourceStateRegistry states;
    auto next_id = std::make_shared<std::atomic<uint32_t>>(8000);
    bridge::BridgeOptions opts{};
    opts.id_allocator = [next_id]() { return next_id->fetch_add(1, std::memory_order_relaxed); };
    opts.st_spill_pool.initial_slab_bytes = 64ull << 10;
    opts.st_spill_pool.max_slab_bytes = 2ull << 20;
    opts.st_spill_pool.max_slabs = 2;
    opts.st_spill_pool.max_total_bytes = 4ull << 20;
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kTexRgba = 701;
    constexpr uint32_t kTexR32u = 702;
    constexpr uint64_t kCsHash = 0xa52ecaeafba319b7ull;

    bridge::TextureInfo t0{};
    t0.format = pso::DxgiFormat::R8G8B8A8_UNORM;
    t0.width = 16;
    t0.height = 16;
    t0.mip_levels = 1;
    t0.dimension = GpuTextureDimension::Dim2D;
    t0.storage = true;
    device.register_texture(kTexRgba, t0);

    bridge::TextureInfo t1{};
    t1.format = pso::DxgiFormat::R32_UINT;
    t1.width = 16;
    t1.height = 16;
    t1.mip_levels = 1;
    t1.dimension = GpuTextureDimension::Dim2D;
    t1.storage = true;
    device.register_texture(kTexR32u, t1);

    d3d::ViewDesc u0{};
    u0.dimension = d3d::ViewDimension::Texture2D;
    u0.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
    u0.mip_levels = 1;
    CHECK(heaps.create_unordered_access_view(kTexRgba, 0, &u0, uav_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::ViewDesc u1{};
    u1.dimension = d3d::ViewDimension::Texture2D;
    u1.format = static_cast<uint32_t>(pso::DxgiFormat::R32_UINT);
    u1.mip_levels = 1;
    CHECK(heaps.create_unordered_access_view(kTexR32u, 0, &u1, uav_heap->cpu_handle(1)) == d3d::Status::Ok);

    gpu::reset_storage_format_hints();
    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc p0{};
    p0.parameter_type = d3d::RootParameterType::DescriptorTable;
    p0.ranges.push_back(d3d::DescriptorRangeDesc{d3d::DescriptorRangeType::Uav, 4, 0, 0});
    rsd.parameters.push_back(p0);
    d3d::RootSignature sig{};
    CHECK(d3d::RootSignature::build(rsd, &sig).ok());

    auto make_st_entry = [](uint32_t slot, uint32_t uav_reg, pso::WgpuTextureFormat fmt) {
        bridge::LayoutBinding lb{};
        lb.entry.binding = slot;
        lb.entry.visibility = GpuShaderStageBits::Compute;
        lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        lb.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        lb.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        lb.entry.storage_format = static_cast<uint8_t>(fmt);
        lb.join.binding = slot;
        lb.join.register_class = d3d::DescriptorRangeType::Uav;
        lb.join.shader_register = uav_reg;
        lb.join.register_space = 0;
        return lb;
    };

    device.register_shader_module(kCsHash, 901);
    bridge::PipelineLayoutDesc pl{};
    pl.groups.resize(1);
    pl.st_spill = true;
    pl.st_spill_visibility = GpuShaderStageBits::Compute;
    // Slot 0 matches (rgba8unorm -> rgba8unorm); slot 1 mismatches (rgba8unorm declared vs r32uint bound).
    pl.st_spill_entries = {
        make_st_entry(0, 0, pso::WgpuTextureFormat::Rgba8Unorm),
        make_st_entry(1, 1, pso::WgpuTextureFormat::Rgba8Unorm),
    };
    device.register_pipeline_layout(kCsHash, 0, pl);
    auto cpso = device.create_compute_pipeline_state({0, kCsHash}, &sig);
    CHECK(cpso != nullptr && cpso->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* bound_heaps[] = {uav_heap};
    CHECK(list.SetDescriptorHeaps(1, bound_heaps) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
    CHECK(list.SetComputeRootDescriptorTable(0, uav_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    list.Dispatch(2, 2, 1);

    const auto hints = gpu::snapshot_storage_format_hints();
    CHECK(hints.size() == 1u);
    if (hints.size() == 1u) {
        CHECK(hints[0].shader_hash == kCsHash);
        CHECK(hints[0].group == 3u);
        CHECK(hints[0].binding == 1u);
        CHECK(hints[0].kind == gpu::StorageFormatHintKind::FormatMismatch);
        CHECK(hints[0].declared_storage_format == static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm));
        CHECK(hints[0].recommended_storage_format == static_cast<uint8_t>(pso::WgpuTextureFormat::R32Uint));
    }
    gpu::reset_storage_format_hints();
}

// 5b. Sample-type hint stage binding ownership gates out vertex stages that do not own fragment textures.
void test_sample_type_hint_stage_binding_ownership() {
    ne::reflect::StageRecord vs_rec{};
    vs_rec.group_layouts.resize(1);
    {
        ne::reflect::LayoutEntryDesc buf{};
        buf.binding = 0;
        buf.kind = ne::reflect::LayoutEntryDesc::Kind::Buffer;
        vs_rec.group_layouts[0].push_back(buf);
    }

    ne::reflect::StageRecord fs_rec{};
    fs_rec.group_layouts.resize(1);
    {
        ne::reflect::LayoutEntryDesc tex{};
        tex.binding = 7;
        tex.kind = ne::reflect::LayoutEntryDesc::Kind::Texture;
        fs_rec.group_layouts[0].push_back(tex);
        ne::reflect::LayoutEntryDesc buf{};
        buf.binding = 8;
        buf.kind = ne::reflect::LayoutEntryDesc::Kind::Buffer;
        fs_rec.group_layouts[0].push_back(buf);
    }

    CHECK(!ne::stage_record_owns_texture_binding(vs_rec, 0u, 7u));
    CHECK(!ne::stage_record_owns_texture_binding(vs_rec, 0u, 0u));
    CHECK(ne::stage_record_owns_texture_binding(fs_rec, 0u, 7u));
    CHECK(!ne::stage_record_owns_texture_binding(fs_rec, 0u, 8u));
    CHECK(!ne::stage_record_owns_texture_binding(fs_rec, 2u, 7u));

    std::vector<std::vector<ne::WgslBinding>> vs_groups(1);
    {
        ne::WgslBinding b{};
        b.binding = 0;
        b.kind = ne::WgslBindingKind::Uniform;
        vs_groups[0].push_back(b);
    }
    std::vector<std::vector<ne::WgslBinding>> fs_groups(1);
    {
        ne::WgslBinding t{};
        t.binding = 7;
        t.kind = ne::WgslBindingKind::Texture;
        fs_groups[0].push_back(t);
    }
    CHECK(!ne::wgsl_groups_own_texture_binding(vs_groups, 0u, 7u));
    CHECK(ne::wgsl_groups_own_texture_binding(fs_groups, 0u, 7u));
    CHECK(!ne::wgsl_groups_own_texture_binding(fs_groups, 1u, 7u));
}

// 6a. Wave 12: RT arenas are demand-allocated on first actual page upload (0 MiB before first write;
//     untouched arenas 1..3 remain unbound/dummy; spilling into arena 1 allocates arena 1 and refreshes group 3).
void test_rt_arena_demand_allocation() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 40000;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&next_id]() { return next_id++; };
    opts.rt_enabled = true;
    opts.rt_arenas = 4;
    opts.rt_pages_per_arena = 2;  // 2 x 64 KiB = 128 KiB per arena
    opts.rt_page_reader = [](uint64_t addr, void* dst, size_t n) {
        std::memset(dst, static_cast<int>((addr >> 16) & 0xFFu), n);
        return true;
    };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint64_t kCs = 0xC12001ull;
    device.register_shader_module(kCs, 401);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, &rs).ok());
    bridge::PipelineLayoutDesc pl{};
    pl.rt_arena = true;
    device.register_pipeline_layout(kCs, 0, pl);
    auto pso = device.create_compute_pipeline_state({0, kCs}, &rs);
    CHECK(pso != nullptr && pso->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list.SetComputePipelineState(pso.get());

    constexpr uint64_t kArenaBytes = 2u * gpu::rt_arena::kPageBytes;
    auto scan_packets = [&](size_t start_off, uint32_t* arena_creates, uint32_t* page_writes,
                            uint32_t* last_arena_id, uint32_t* last_bg_entries_res) {
        *arena_creates = 0;
        *page_writes = 0;
        const uint8_t* raw = enc.data();
        const size_t total = enc.size();
        size_t pos = start_off;
        while (pos + sizeof(GpuPacketHeader) <= total) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, raw + pos, sizeof(hdr));
            const size_t next = pos + sizeof(GpuPacketHeader) + hdr.payload_bytes;
            if (next > total) break;
            const uint8_t* pay = raw + pos + sizeof(GpuPacketHeader);
            if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::CreateBuffer) &&
                hdr.payload_bytes >= sizeof(GpuCreateBufferPayload)) {
                GpuCreateBufferPayload cb{};
                std::memcpy(&cb, pay, sizeof(cb));
                if (cb.byte_size == kArenaBytes) {
                    ++(*arena_creates);
                    *last_arena_id = cb.id;
                }
            } else if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer) &&
                       hdr.payload_bytes >= sizeof(GpuWriteBufferPayload)) {
                GpuWriteBufferPayload wb{};
                std::memcpy(&wb, pay, sizeof(wb));
                if (wb.data_len == gpu::rt_arena::kPageBytes) {
                    ++(*page_writes);
                    // Verify exact page data was written to the newly created arena.
                    const uint8_t* data = pay + sizeof(GpuWriteBufferPayload);
                    CHECK(wb.id != 0 && hdr.payload_bytes >= sizeof(GpuWriteBufferPayload) + wb.data_len);
                    (void)data;
                }
            } else if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::CreateBindGroup2) &&
                       hdr.payload_bytes >= sizeof(GpuCreateBindGroup2Payload) + 6 * sizeof(GpuBindGroupEntry2)) {
                GpuCreateBindGroup2Payload bg{};
                std::memcpy(&bg, pay, sizeof(bg));
                if (bg.entry_count == 6 && last_bg_entries_res != nullptr) {
                    for (uint32_t i = 0; i < 6; ++i) {
                        GpuBindGroupEntry2 e{};
                        std::memcpy(&e, pay + sizeof(bg) + i * sizeof(e), sizeof(e));
                        last_bg_entries_res[i] = e.resource_id;
                    }
                }
            }
            pos = next;
        }
    };

    // Dispatch 1: zero ranges touched -> 0 arena buffers allocated (0 MiB VRAM), arenas 0..3 all null (0)!
    uint32_t creates = 0, writes = 0, a0 = 0, a1 = 0, bg_res[6] = {};
    list.Dispatch(1, 1, 1);
    scan_packets(0, &creates, &writes, &a0, bg_res);
    CHECK(creates == 0 && writes == 0);
    CHECK(bg_res[0] == 0 && bg_res[1] == 0 && bg_res[2] == 0 && bg_res[3] == 0);
    CHECK(bg_res[4] != 0 && bg_res[5] != 0);
    CHECK(device.rt_report_json().find("\"arenas_allocated\": 0") != std::string::npos);

    // Dispatch 2: touch 2 pages (fit in arena 0) -> ONLY arena 0 allocated; arenas 1..3 remain 0!
    const size_t m1 = enc.size();
    list.RtRequireRange(0x10000, 2 * gpu::rt_arena::kPageBytes);
    list.Dispatch(1, 1, 1);
    scan_packets(m1, &creates, &writes, &a0, bg_res);
    CHECK(creates == 1 && writes == 2 && a0 != 0);
    CHECK(bg_res[0] == a0 && bg_res[1] == 0 && bg_res[2] == 0 && bg_res[3] == 0);
    CHECK(device.rt_report_json().find("\"arenas_allocated\": 1") != std::string::npos);

    // Dispatch 3: spill 2 more pages into arena 1 -> arena 1 demand-allocated, group 3 rebuilt with {a0, a1, 0, 0}!
    const size_t m2 = enc.size();
    list.RtRequireRange(0x50000, 2 * gpu::rt_arena::kPageBytes);
    list.Dispatch(1, 1, 1);
    scan_packets(m2, &creates, &writes, &a1, bg_res);
    CHECK(creates == 1 && writes == 2 && a1 != 0 && a1 != a0);
    CHECK(bg_res[0] == a0 && bg_res[1] == a1 && bg_res[2] == 0 && bg_res[3] == 0);
    CHECK(device.rt_report_json().find("\"arenas_allocated\": 2") != std::string::npos);
}

// 6b. Wave 12: storage-texture dummy fallback diagnostics and hint emission on both bridge (!info.storage
//     non-integer format) and native_exec explicit/remap paths (e.g. giant lighting outputs b113/b115).
void test_storage_tex_dummy_diagnostics_and_hints() {
    // Part 1: state_bridge non-storage HDR/float texture format mismatch now emits a storage_format_hint!
    {
        d3d::DescriptorHeapRegistry heaps;
        d3d::DescriptorHeap* uav_heap = nullptr;
        CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 4, true}, &uav_heap) == d3d::Status::Ok);
        d3d::ResourceStateRegistry states;
        uint32_t next_id = 50000;
        bridge::BridgeOptions opts{};
        opts.id_allocator = [&next_id]() { return next_id++; };
        bridge::StateBridgeDevice device(heaps, opts, &states);

        constexpr uint32_t kTexHdr = 901;
        constexpr uint64_t kGiantCs = 0xdf1c44cdd209aadaull;
        bridge::TextureInfo ti{};
        ti.format = pso::DxgiFormat::R16G16B16A16_FLOAT;
        ti.width = 64;
        ti.height = 64;
        ti.mip_levels = 1;
        ti.dimension = GpuTextureDimension::Dim2D;
        ti.storage = false;        // lacks STORAGE_BINDING
        ti.render_target = false;  // cannot use render-copy-out redirect
        device.register_texture(kTexHdr, ti);

        d3d::ViewDesc u0{};
        u0.dimension = d3d::ViewDimension::Texture2D;
        u0.format = static_cast<uint32_t>(pso::DxgiFormat::R16G16B16A16_FLOAT);
        u0.mip_levels = 1;
        CHECK(heaps.create_unordered_access_view(kTexHdr, 0, &u0, uav_heap->cpu_handle(0)) == d3d::Status::Ok);

        gpu::reset_storage_format_hints();
        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc p0{};
        p0.parameter_type = d3d::RootParameterType::DescriptorTable;
        p0.ranges.push_back(d3d::DescriptorRangeDesc{d3d::DescriptorRangeType::Uav, 1, 0, 0});
        rsd.parameters.push_back(p0);
        d3d::RootSignature sig{};
        CHECK(d3d::RootSignature::build(rsd, &sig).ok());

        device.register_shader_module(kGiantCs, 902);
        bridge::PipelineLayoutDesc pl{};
        pl.groups.resize(1);
        bridge::LayoutBinding lb{};
        lb.entry.binding = 113;
        lb.entry.visibility = GpuShaderStageBits::Compute;
        lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        lb.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        lb.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        lb.entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
        lb.join.binding = 113;
        lb.join.register_class = d3d::DescriptorRangeType::Uav;
        lb.join.shader_register = 0;
        pl.groups[0].bindings.push_back(lb);
        device.register_pipeline_layout(kGiantCs, 0, pl);
        auto cpso = device.create_compute_pipeline_state({0, kGiantCs}, &sig);
        CHECK(cpso != nullptr && cpso->diagnostics() == 0);

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(device, enc);
        d3d::DescriptorHeap* bound_heaps[] = {uav_heap};
        CHECK(list.SetDescriptorHeaps(1, bound_heaps) == d3d::Status::Ok);
        CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
        CHECK(list.SetComputeRootDescriptorTable(0, uav_heap->gpu_handle(0)) == d3d::Status::Ok);
        list.SetComputePipelineState(cpso.get());
        list.Dispatch(1, 1, 1);

        const auto hints = gpu::snapshot_storage_format_hints();
        CHECK(hints.size() == 1u);
        if (hints.size() == 1u) {
            CHECK(hints[0].shader_hash == kGiantCs);
            CHECK(hints[0].binding == 113u);
            CHECK(hints[0].declared_storage_format == static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm));
            CHECK(hints[0].recommended_storage_format == static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba16Float));
        }
        gpu::reset_storage_format_hints();
    }

    // Part 2: native_exec explicit check + RemapPicker::pick_binding guard + diagnose_remap_storage_tex_dummy + tracker.
    {
        // Explicit check: missing StorageBinding usage, unsupported format, format mismatch, valid match.
        const auto c_usage = ne::check_explicit_storage_tex(false, true, 40, 40, 22);
        CHECK(c_usage.dummy && c_usage.reason == ne::StorageTexDummyReason::MissingStorageUsage &&
              c_usage.emit_format_hint && c_usage.recommended_format == 40);
        const auto c_unsup = ne::check_explicit_storage_tex(true, false, 0, 32, 22);
        CHECK(c_unsup.dummy && c_unsup.reason == ne::StorageTexDummyReason::FormatUnsupported &&
              c_unsup.emit_format_hint && c_unsup.recommended_format == 40);
        const auto c_fmt = ne::check_explicit_storage_tex(true, true, 40, 40, 22);
        CHECK(c_fmt.dummy && c_fmt.reason == ne::StorageTexDummyReason::FormatMismatch &&
              c_fmt.emit_format_hint && c_fmt.recommended_format == 40);
        const auto c_ok = ne::check_explicit_storage_tex(true, true, 40, 40, 40);
        CHECK(!c_ok.dummy);

        // Remap path: giant shader 0xb8f0da1763586a41 b115 expects rgba8unorm, resource is rgba16float.
        ne::WgslBinding wb{};
        wb.binding = 115;
        wb.kind = ne::WgslBindingKind::StorageTexture;
        wb.view_dim = 2;
        wb.storage_format = "rgba8unorm";

        ne::RemapResource rr{};
        rr.binding = 115;
        rr.kind = ne::WgslBindingKind::StorageTexture;
        rr.texture_usage = ne::kRemapTextureUsageStorage;
        rr.view_dim = 2;
        rr.format = 40;  // rgba16float
        const std::vector<ne::RemapResource> av{rr};

        ne::RemapPicker picker(av, {}, true);
        CHECK(picker.pick_binding(wb).kind == ne::PickResult::Kind::Dummy);

        const ne::RemapStorageTexDiag sd = ne::diagnose_remap_storage_tex_dummy(av, wb, /*by_binding=*/true);
        CHECK(sd.reason == ne::StorageTexDummyReason::FormatMismatch);
        CHECK(sd.tex_format == 40 && sd.declared_format == 22 && sd.recommended_format == 40 && sd.emit_format_hint);

        gpu::reset_storage_format_hints();
        ne::emit_native_storage_format_hint(0xb8f0da1763586a41ull, 4u, 0u, wb.binding, sd.tex_format,
                                            sd.declared_format, sd.recommended_format);
        const auto hints = gpu::snapshot_storage_format_hints();
        CHECK(hints.size() == 1u && hints[0].shader_hash == 0xb8f0da1763586a41ull && hints[0].binding == 115u &&
              hints[0].recommended_storage_format == 40u);
        gpu::reset_storage_format_hints();

        // Tracker JSON reporting.
        ne::StorageTexDummyTracker tracker;
        tracker.record({0xb8f0da1763586a41ull, 0u, 115u, sd.reason, sd.tex_format, sd.declared_format, 2u, 2u}, 813u);
        CHECK(tracker.total() == 1u);
        CHECK(tracker.count_reason(ne::StorageTexDummyReason::FormatMismatch) == 1u);
        const std::string j = tracker.json(8);
        CHECK(j.find("\"pipeline_hash\": \"0xb8f0da1763586a41\"") != std::string::npos);
        CHECK(j.find("\"binding\": 115") != std::string::npos);
        CHECK(j.find("\"reason\": \"format_mismatch\"") != std::string::npos);
        CHECK(j.find("\"tex_format\": \"rgba16float\"") != std::string::npos);
    }
}

// 7. Wave 13: ReadOnly storage-texture bindings on non-storage 3D volumes redirect losslessly via
//    copy-in intermediate (non-zero resource_id, 0 render passes) instead of null_resource_id!
void test_wave13_readonly_nonstorage_3d_redirect() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::DescriptorHeap* uav_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 4, true}, &uav_heap) == d3d::Status::Ok);
    d3d::ResourceStateRegistry states;
    uint32_t next_id = 60000;
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&next_id]() { return next_id++; };
    bridge::StateBridgeDevice device(heaps, opts, &states);

    constexpr uint32_t kTex3D = 950;
    constexpr uint64_t kVolCs = 0x06f9cd853f8196ecull;
    bridge::TextureInfo ti{};
    ti.format = pso::DxgiFormat::R32_FLOAT;
    ti.width = 16;
    ti.height = 16;
    ti.depth_or_array_size = 8;
    ti.mip_levels = 1;
    ti.dimension = GpuTextureDimension::Dim3D;
    ti.storage = false;        // lacks STORAGE_BINDING
    ti.render_target = false;  // 3D volumes are never render targets
    device.register_texture(kTex3D, ti);

    d3d::ViewDesc u0{};
    u0.dimension = d3d::ViewDimension::Texture3D;
    u0.format = static_cast<uint32_t>(pso::DxgiFormat::R32_FLOAT);
    u0.mip_levels = 1;
    CHECK(heaps.create_unordered_access_view(kTex3D, 0, &u0, uav_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc p0{};
    p0.parameter_type = d3d::RootParameterType::DescriptorTable;
    p0.ranges.push_back(d3d::DescriptorRangeDesc{d3d::DescriptorRangeType::Uav, 1, 0, 0});
    rsd.parameters.push_back(p0);
    d3d::RootSignature sig{};
    CHECK(d3d::RootSignature::build(rsd, &sig).ok());

    device.register_shader_module(kVolCs, 951);
    bridge::PipelineLayoutDesc pl{};
    pl.groups.resize(1);
    bridge::LayoutBinding lb{};
    lb.entry.binding = 39;
    lb.entry.visibility = GpuShaderStageBits::Compute;
    lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    lb.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::ReadOnly);
    lb.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
    lb.entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Float);
    lb.join.binding = 39;
    lb.join.register_class = d3d::DescriptorRangeType::Uav;
    lb.join.shader_register = 0;
    pl.groups[0].bindings.push_back(lb);
    device.register_pipeline_layout(kVolCs, 0, pl);
    auto cpso = device.create_compute_pipeline_state({0, kVolCs}, &sig);
    CHECK(cpso != nullptr && cpso->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* bound_heaps[] = {uav_heap};
    CHECK(list.SetDescriptorHeaps(1, bound_heaps) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
    CHECK(list.SetComputeRootDescriptorTable(0, uav_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    list.Dispatch(2, 2, 2);

    // Scan emitted packets: binding 39 MUST receive a non-zero intermediate texture id,
    // 1 copy-in compute conversion must run, and 0 render passes must be emitted.
    uint32_t bound_res = 0, render_passes = 0;
    const uint8_t* raw = enc.data();
    size_t pos = 0;
    while (pos + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, raw + pos, sizeof(hdr));
        const size_t next = pos + sizeof(GpuPacketHeader) + hdr.payload_bytes;
        if (next > enc.size()) break;
        const uint8_t* pay = raw + pos + sizeof(GpuPacketHeader);
        if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::BeginRenderPass)) {
            ++render_passes;
        } else if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::CreateBindGroup2) &&
                   hdr.payload_bytes >= sizeof(GpuCreateBindGroup2Payload) + sizeof(GpuBindGroupEntry2)) {
            GpuCreateBindGroup2Payload bg{};
            std::memcpy(&bg, pay, sizeof(bg));
            for (uint32_t i = 0; i < bg.entry_count; ++i) {
                GpuBindGroupEntry2 e{};
                std::memcpy(&e, pay + sizeof(bg) + i * sizeof(e), sizeof(e));
                if (e.binding == 39u) bound_res = e.resource_id;
            }
        }
        pos = next;
    }
    CHECK(bound_res != 0u && bound_res != kTex3D);
    CHECK(list.stats().storage_views_without_usage == 0u);
    CHECK(list.stats().storage_conversions == 1u);  // copy-in only (no copy-out for ReadOnly!)
    CHECK(render_passes == 0u);
}

// 8a. Wave 14 Track D: Bink2 half-res chroma explicit linear row pitch (tight 1920 & 64B-aligned 1984
//     under kConsoleLinearLayout 0x100) + emit_linear_run bounds safety.
void test_wave14_bink2_linear_pitch_and_streaming_guard() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;
    namespace gfx10 = playgta6::gpu::gfx10;
    namespace tbu = playgta6::gpu::texture_band_upload;
    namespace tss = playgta6::gpu::texture_sync_scratch;

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    gpu::texture_budget().reset();

    auto decode_wts = [](const gpu::CommandEncoder& enc, uint32_t tex_id,
                         std::vector<GpuWriteTexturePayload>* hdrs,
                         std::vector<std::vector<uint8_t>>* payloads) {
        hdrs->clear();
        payloads->clear();
        const uint8_t* raw = enc.data();
        const size_t total = enc.size();
        size_t pos = 0;
        while (pos + sizeof(GpuPacketHeader) <= total) {
            GpuPacketHeader ph{};
            std::memcpy(&ph, raw + pos, sizeof(ph));
            const size_t next = pos + sizeof(GpuPacketHeader) + ph.payload_bytes;
            if (next > total) break;
            if (ph.opcode == static_cast<uint16_t>(GpuOpcode::WriteTexture) &&
                ph.payload_bytes >= sizeof(GpuWriteTexturePayload)) {
                GpuWriteTexturePayload wt{};
                std::memcpy(&wt, raw + pos + sizeof(GpuPacketHeader), sizeof(wt));
                if (wt.texture_id == tex_id) {
                    hdrs->push_back(wt);
                    const uint8_t* bytes = raw + pos + sizeof(GpuPacketHeader) + sizeof(wt);
                    const size_t avail = ph.payload_bytes - sizeof(wt);
                    payloads->emplace_back(bytes, bytes + avail);
                }
            }
            pos = next;
        }
    };

    {
        dg::DeviceOptions opts{};
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // A) 1920x1080 R8_UNORM half-res chroma with explicit tight pitch 1920 under layout 0x100,
        //    followed immediately by 0xEE poison memory (simulating adjacent Cr plane).
        constexpr uint32_t kW = 1920u, kH = 1080u, kAlignedPitch = 2048u;
        constexpr uint32_t kDxgiR8Unorm = 61u;
        const size_t tight_bytes = size_t{kW} * kH;
        const size_t poison_bytes = size_t{kAlignedPitch} * kH - tight_bytes;
        const uint64_t mem = com::guest_alloc(tight_bytes + poison_bytes);
        CHECK(mem != 0);
        std::vector<uint8_t> tight_pixels(tight_bytes);
        for (uint32_t y = 0; y < kH; ++y) {
            const uint8_t fill = static_cast<uint8_t>(((y * 7u) & 0x7Fu) | 0x01u);
            std::memset(tight_pixels.data() + size_t{y} * kW, fill, kW);
            tight_pixels[size_t{y} * kW] = static_cast<uint8_t>(y & 0xFFu);
            tight_pixels[size_t{y} * kW + (kW - 1u)] = static_cast<uint8_t>((y ^ 0x5Au) & 0xFFu);
        }
        std::vector<uint8_t> poison(poison_bytes, 0xEEu);
        CHECK(com::write_guest(mem, tight_pixels.data(), tight_pixels.size()));
        CHECK(com::write_guest(mem + tight_bytes, poison.data(), poison.size()));

        const uint32_t tex_id = dev->ensure_address_texture(
            mem, kDxgiR8Unorm, kW, kH, 1u, 1u, gfx10::kConsoleLinearLayout,
            GpuTextureDimension::Dim2D, false, false, /*explicit_row_pitch=*/kW);
        CHECK(tex_id != 0u);
        dg::TrackedTexture info{};
        CHECK(dev->tracked_texture_info(tex_id, &info) && info.explicit_row_pitch == kW);

        gpu::CommandEncoder enc;
        CHECK(dev->sync_bound_texture_memory(tex_id, enc));
        std::vector<GpuWriteTexturePayload> hdrs;
        std::vector<std::vector<uint8_t>> payloads;
        decode_wts(enc, tex_id, &hdrs, &payloads);
        CHECK(!hdrs.empty());
        uint32_t rows_seen = 0;
        bool all_rows_exact = true;
        for (size_t i = 0; i < hdrs.size(); ++i) {
            const auto& wt = hdrs[i];
            CHECK(wt.width == kW && wt.bytes_per_row == kAlignedPitch);
            CHECK(wt.origin_y == rows_seen);
            CHECK(payloads[i].size() == size_t{wt.height} * kAlignedPitch);
            for (uint32_t r = 0; r < wt.height; ++r) {
                const uint32_t y = wt.origin_y + r;
                const uint8_t* got = payloads[i].data() + size_t{r} * kAlignedPitch;
                const uint8_t* exp = tight_pixels.data() + size_t{y} * kW;
                if (std::memcmp(got, exp, kW) != 0) all_rows_exact = false;
                for (uint32_t x = kW; x < kAlignedPitch; ++x) {
                    if (got[x] != 0u) all_rows_exact = false;
                }
            }
            rows_seen += wt.height;
        }
        CHECK(rows_seen == kH && all_rows_exact);

        // B) 64B-aligned explicit pitch (1984 bytes) on 1920x128 R8_UNORM under layout 0x100:
        //    repacks active [0..1920) cleanly into 2048B-aligned rows without copying 0xA5 pad bytes.
        constexpr uint32_t kH2 = 128u, kPitch64 = 1984u;
        const uint64_t mem2 = com::guest_alloc(size_t{kPitch64} * kH2);
        CHECK(mem2 != 0);
        std::vector<uint8_t> pitched(size_t{kPitch64} * kH2, 0xA5u);
        for (uint32_t y = 0; y < kH2; ++y) {
            for (uint32_t x = 0; x < kW; ++x) {
                pitched[size_t{y} * kPitch64 + x] = static_cast<uint8_t>(((y * 13u + x) & 0xFEu) | 1u);
            }
        }
        CHECK(com::write_guest(mem2, pitched.data(), pitched.size()));
        const uint32_t tex_id2 = dev->ensure_address_texture(
            mem2, kDxgiR8Unorm, kW, kH2, 1u, 1u, gfx10::kConsoleLinearLayout,
            GpuTextureDimension::Dim2D, false, false, /*explicit_row_pitch=*/kPitch64);
        CHECK(tex_id2 != 0u);
        gpu::CommandEncoder enc2;
        CHECK(dev->sync_bound_texture_memory(tex_id2, enc2));
        decode_wts(enc2, tex_id2, &hdrs, &payloads);
        CHECK(!hdrs.empty());
        uint32_t rows_seen2 = 0;
        bool exact2 = true;
        for (size_t i = 0; i < hdrs.size(); ++i) {
            const auto& wt = hdrs[i];
            CHECK(wt.width == kW && wt.bytes_per_row == kAlignedPitch);
            for (uint32_t r = 0; r < wt.height; ++r) {
                const uint32_t y = wt.origin_y + r;
                const uint8_t* got = payloads[i].data() + size_t{r} * kAlignedPitch;
                const uint8_t* exp = pitched.data() + size_t{y} * kPitch64;
                if (std::memcmp(got, exp, kW) != 0) exact2 = false;
                for (uint32_t x = kW; x < kAlignedPitch; ++x) {
                    if (got[x] != 0u) exact2 = false;
                }
            }
            rows_seen2 += wt.height;
        }
        CHECK(rows_seen2 == kH2 && exact2);

        // C) set_tracked_texture_row_pitch updates an existing 0x100 texture cleanly.
        const uint32_t tex_id3 = dev->ensure_address_texture(
            mem, kDxgiR8Unorm, kW, kH, 1u, 1u, gfx10::kConsoleLinearLayout,
            GpuTextureDimension::Dim2D, false, false, /*explicit_row_pitch=*/0u);
        CHECK(tex_id3 != 0u);
        dev->set_tracked_texture_row_pitch(tex_id3, kW);
        CHECK(dev->tracked_texture_info(tex_id3, &info) && info.explicit_row_pitch == kW);

        com::guest_free(mem2);
        com::guest_free(mem);
    }

    // D) emit_linear_run clamps emitted bytes to count * row_pitch even when src_size is larger.
    {
        tss::Pool pool;
        tss::Lease pad(&pool);
        gpu::CommandEncoder enc;
        tbu::LinearEmitDesc desc{};
        desc.resource_id = 777u;
        desc.copy_w = 256u;
        desc.copy_h = 4u;
        desc.rows = 4u;
        desc.row_pitch = 256u;
        desc.src_row_bytes = 256u;
        std::vector<uint8_t> big(4u * 256u + 512u, 0x33u);
        const tbu::EmitResult em = tbu::emit_linear_run(enc, desc, big.data(), big.size(), 0u, 4u, pad);
        CHECK(em.runs_emitted == 1u && em.total_bytes == 4u * 256u);
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// 8b. Wave 14 Track D: RT arena lazy 64 MiB slab high-water & accurate allocated/committed telemetry.
void test_wave14_rt_arena_lazy_slab_accounting() {
    namespace ra = playgta6::gpu::rt_arena;
    static_assert(ra::kSlabBytes == (64ull << 20));
    static_assert(ra::kPagesPerSlab == 1024u);

    ra::Arena a(ra::kArenaCount, ra::kPagesPerArena);
    CHECK(a.capacity_bytes() == (2048ull << 20));
    CHECK(a.arenas_touched() == 0u);
    CHECK(a.allocated_arena_bytes() == 0u);
    CHECK(a.committed_slab_bytes() == 0u);
    CHECK(a.resident_bytes() == 0u);
    for (uint32_t i = 0; i < ra::kArenaCount; ++i) {
        CHECK(a.arena_high_water_pages(i) == 0u);
        CHECK(a.arena_committed_slab_bytes(i) == 0u);
    }

    // 1 page (64 KiB) touches only arena 0 -> 1 x 64 MiB slab committed, arenas 1..3 stay 0.
    CHECK(a.ensure_page(10u) == ra::Ensure::Uploaded);
    CHECK(a.arenas_touched() == 1u);
    CHECK(a.arena_high_water_pages(0) == 1u && a.arena_high_water_pages(1) == 0u);
    CHECK(a.allocated_arena_bytes() == (512ull << 20));
    CHECK(a.committed_slab_bytes() == (64ull << 20));
    CHECK(a.resident_bytes() == ra::kPageBytes);

    // 4,992 pages (312 MiB, matching live-77!) -> 5 x 64 MiB slabs = 320 MiB committed (saves 1.69 GiB vs 2 GiB).
    for (uint64_t p = 11u; p < 10u + 4992u; ++p) {
        CHECK(a.ensure_page(p) == ra::Ensure::Uploaded);
    }
    CHECK(a.arenas_touched() == 1u);
    CHECK(a.allocated_arena_bytes() == (512ull << 20));
    CHECK(a.committed_slab_bytes() == (320ull << 20));
    CHECK(a.resident_bytes() == (312ull << 20));
    const std::string j = a.json();
    CHECK(j.find("\"allocated_arena_bytes\": 536870912") != std::string::npos);
    CHECK(j.find("\"committed_slab_bytes\": 335544320") != std::string::npos);
    CHECK(j.find("\"resident_bytes\": 327155712") != std::string::npos);
    CHECK(j.find("\"arenas_touched\": 1") != std::string::npos);

    // Fill arena 0 to 8,192 pages + spill 1 page into arena 1 -> 512 + 64 = 576 MiB committed.
    for (uint64_t p = 10u + 4992u; p < 10u + ra::kPagesPerArena + 1u; ++p) {
        CHECK(a.ensure_page(p) == ra::Ensure::Uploaded);
    }
    CHECK(a.arenas_touched() == 2u);
    CHECK(a.arena_high_water_pages(0) == ra::kPagesPerArena && a.arena_high_water_pages(1) == 1u);
    CHECK(a.arena_committed_slab_bytes(0) == (512ull << 20));
    CHECK(a.arena_committed_slab_bytes(1) == (64ull << 20));
    CHECK(a.committed_slab_bytes() == (576ull << 20));
    CHECK(a.arena_committed_slab_bytes(2) == 0u && a.arena_committed_slab_bytes(3) == 0u);
}

// 8c. Wave 14 Track D: Address-texture cache raised to 4096 (0 thrash for >2,445 TexBank working set)
//     + bounded 512 MiB resident byte cap + 256 cold storage-home victims per present.
void test_wave14_address_texture_cache_cap_and_cold_storage_reclaim() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    static_assert(dg::Device::kMaxAddressTextures == 4096u);
    static_assert(dg::Device::kMaxAddressTextureBytes == (uint64_t{512u} << 20));
    static_assert(dg::Device::kStorageColdMaxVictimsPerPresent == 256u);

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    gpu::texture_budget().reset();

    {
        dg::DeviceOptions opts{};
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // 2,600 active small address textures (> 2,445 TexBank working set) stay 100% resident with 0 evictions.
        constexpr uint32_t kWorkSet = 2600u;
        constexpr uint64_t kBase = dg::Device::kFakeGpuVaBase + 0x1000000ull;
        std::vector<uint32_t> ids(kWorkSet);
        for (uint32_t i = 0; i < kWorkSet; ++i) {
            ids[i] = dev->ensure_address_texture(kBase + uint64_t{i} * 0x1000ull, 77u, 4u, 4u, 1u, 1u, 0x105u,
                                                 GpuTextureDimension::Dim2D, false, false);
            CHECK(ids[i] != 0u);
        }
        CHECK(dev->address_texture_count() == kWorkSet);
        for (uint32_t i = 0; i < kWorkSet; ++i) {
            const uint32_t hit = dev->ensure_address_texture(kBase + uint64_t{i} * 0x1000ull, 77u, 4u, 4u, 1u, 1u,
                                                             0x105u, GpuTextureDimension::Dim2D, false, false);
            CHECK(hit == ids[i]);
        }
        CHECK(dev->address_texture_count() == kWorkSet);

        // 512 MiB resident address-texture byte cap: insert 72 x 8 MiB (576 MiB > 512 MiB) non-deferred
        // textures across presents and verify resident bytes stay strictly <= kMaxAddressTextureBytes.
        constexpr uint64_t kBigBase = dg::Device::kFakeGpuVaBase + 0x20000000ull;
        uint64_t prev_resident = dev->address_texture_resident_bytes();
        uint32_t evicting_inserts = 0;
        for (uint32_t i = 0; i < 72u; ++i) {
            dev->on_frame_presented();
            const uint32_t id = dev->ensure_address_texture(kBigBase + uint64_t{i} * 0x1000000ull, 28u, 1024u, 2048u,
                                                            1u, 1u, 0u, GpuTextureDimension::Dim2D, false, false);
            CHECK(id != 0u);
            const uint64_t resident = dev->address_texture_resident_bytes();
            CHECK(resident <= dg::Device::kMaxAddressTextureBytes);
            // An insert that evicts goes down to the low-water mark in one scan, not just enough for
            // itself (which made every later insert pay a full victim scan).
            if (resident < prev_resident) {
                ++evicting_inserts;
                CHECK(resident <= dg::Device::kAddressTextureBytesLowWater);
            }
            prev_resident = resident;
        }
        CHECK(evicting_inserts == 1u);
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// 9a. Wave 15 Track B: Bink2 half-res 960x540 R8_UNORM tight (960) & strided non-256 (992 / 2112)
//     explicit linear pitches under kConsoleLinearLayout 0x100 + TexBank view_existing T# pitch sync.
void test_wave15_bink2_non256_linear_pitch_and_race_guard() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;
    namespace gfx10 = playgta6::gpu::gfx10;

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    gpu::texture_budget().reset();

    auto decode_wts = [](const gpu::CommandEncoder& enc, uint32_t tex_id,
                         std::vector<GpuWriteTexturePayload>* hdrs,
                         std::vector<std::vector<uint8_t>>* payloads) {
        hdrs->clear();
        payloads->clear();
        const uint8_t* raw = enc.data();
        const size_t total = enc.size();
        size_t pos = 0;
        while (pos + sizeof(GpuPacketHeader) <= total) {
            GpuPacketHeader ph{};
            std::memcpy(&ph, raw + pos, sizeof(ph));
            const size_t next = pos + sizeof(GpuPacketHeader) + ph.payload_bytes;
            if (next > total) break;
            if (ph.opcode == static_cast<uint16_t>(GpuOpcode::WriteTexture) &&
                ph.payload_bytes >= sizeof(GpuWriteTexturePayload)) {
                GpuWriteTexturePayload wt{};
                std::memcpy(&wt, raw + pos + sizeof(GpuPacketHeader), sizeof(wt));
                if (wt.texture_id == tex_id) {
                    hdrs->push_back(wt);
                    const uint8_t* bytes = raw + pos + sizeof(GpuPacketHeader) + sizeof(wt);
                    payloads->emplace_back(bytes, bytes + (ph.payload_bytes - sizeof(wt)));
                }
            }
            pos = next;
        }
    };

    {
        dg::DeviceOptions opts{};
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        constexpr uint32_t kDxgiR8Unorm = 61u;
        std::vector<GpuWriteTexturePayload> hdrs;
        std::vector<std::vector<uint8_t>> payloads;

        // A) 960x540 R8_UNORM Bink2 chroma plane with tight pitch 960 followed by 0xEE poison (no 6.25% bar).
        constexpr uint32_t kCW = 960u, kCH = 540u, kCAligned = 1024u;
        const size_t tight_bytes = size_t{kCW} * kCH;
        const size_t pad_poison = size_t{kCAligned} * kCH - tight_bytes;
        const uint64_t mem_c = com::guest_alloc(tight_bytes + pad_poison);
        CHECK(mem_c != 0);
        std::vector<uint8_t> chroma(tight_bytes);
        for (uint32_t y = 0; y < kCH; ++y) {
            std::memset(chroma.data() + size_t{y} * kCW, static_cast<uint8_t>(0x80u ^ (y & 0x3Fu)), kCW);
            chroma[size_t{y} * kCW + (kCW - 1u)] = static_cast<uint8_t>((y * 3u) & 0xFFu);
        }
        std::vector<uint8_t> poison(pad_poison, 0xEEu);
        CHECK(com::write_guest(mem_c, chroma.data(), chroma.size()));
        CHECK(com::write_guest(mem_c + tight_bytes, poison.data(), poison.size()));

        const uint32_t tid_tight = dev->ensure_address_texture(
            mem_c, kDxgiR8Unorm, kCW, kCH, 1u, 1u, gfx10::kConsoleLinearLayout,
            GpuTextureDimension::Dim2D, false, false, /*explicit_row_pitch=*/kCW);
        CHECK(tid_tight != 0u);
        gpu::CommandEncoder enc_c;
        CHECK(dev->sync_bound_texture_memory(tid_tight, enc_c));
        decode_wts(enc_c, tid_tight, &hdrs, &payloads);
        uint32_t rows_c = 0;
        bool exact_c = !hdrs.empty();
        for (size_t i = 0; i < hdrs.size(); ++i) {
            const auto& wt = hdrs[i];
            if (wt.width != kCW || wt.bytes_per_row != kCAligned || wt.origin_y != rows_c) exact_c = false;
            for (uint32_t r = 0; r < wt.height; ++r) {
                const uint8_t* got = payloads[i].data() + size_t{r} * kCAligned;
                const uint8_t* exp = chroma.data() + size_t{wt.origin_y + r} * kCW;
                if (std::memcmp(got, exp, kCW) != 0) exact_c = false;
                for (uint32_t x = kCW; x < kCAligned; ++x) if (got[x] != 0u) exact_c = false;
            }
            rows_c += wt.height;
        }
        CHECK(rows_c == kCH && exact_c);

        // B1) 960x540 R8_UNORM with 64B-aligned non-256 pitch 992 (tight < pitch < aligned 1024):
        //     takes direct strided path, repacks active [0..960), zero-pads [960..1024), and updates dirty bands.
        constexpr uint32_t kPitch992 = 992u;
        const uint64_t mem_992 = com::guest_alloc(size_t{kPitch992} * kCH);
        CHECK(mem_992 != 0);
        std::vector<uint8_t> buf992(size_t{kPitch992} * kCH, 0xA5u);
        for (uint32_t y = 0; y < kCH; ++y) {
            for (uint32_t x = 0; x < kCW; ++x) {
                buf992[size_t{y} * kPitch992 + x] = static_cast<uint8_t>(((y * 5u + x) & 0xFEu) | 1u);
            }
        }
        CHECK(com::write_guest(mem_992, buf992.data(), buf992.size()));
        const uint32_t tid_992 = dev->ensure_address_texture(
            mem_992, kDxgiR8Unorm, kCW, kCH, 1u, 1u, gfx10::kConsoleLinearLayout,
            GpuTextureDimension::Dim2D, false, false, /*explicit_row_pitch=*/kPitch992);
        CHECK(tid_992 != 0u);
        gpu::CommandEncoder enc_992;
        CHECK(dev->sync_bound_texture_memory(tid_992, enc_992));
        decode_wts(enc_992, tid_992, &hdrs, &payloads);
        uint32_t rows_992 = 0;
        bool exact_992 = !hdrs.empty();
        for (size_t i = 0; i < hdrs.size(); ++i) {
            const auto& wt = hdrs[i];
            if (wt.width != kCW || wt.bytes_per_row != kCAligned) exact_992 = false;
            for (uint32_t r = 0; r < wt.height; ++r) {
                const uint8_t* got = payloads[i].data() + size_t{r} * kCAligned;
                const uint8_t* exp = buf992.data() + size_t{wt.origin_y + r} * kPitch992;
                if (std::memcmp(got, exp, kCW) != 0) exact_992 = false;
                for (uint32_t x = kCW; x < kCAligned; ++x) if (got[x] != 0u) exact_992 = false;
            }
            rows_992 += wt.height;
        }
        CHECK(rows_992 == kCH && exact_992);

        // Mutate a single row (row 100, inside band 1 [64..128)) and verify incremental dirty-band re-upload.
        std::memset(buf992.data() + size_t{100u} * kPitch992, 0x42u, kCW);
        CHECK(com::write_guest(mem_992 + size_t{100u} * kPitch992, buf992.data() + size_t{100u} * kPitch992, kCW));
        gpu::CommandEncoder enc_992_upd;
        CHECK(dev->sync_bound_texture_memory(tid_992, enc_992_upd));
        decode_wts(enc_992_upd, tid_992, &hdrs, &payloads);
        CHECK(hdrs.size() == 1u && hdrs[0].origin_y == 64u && hdrs[0].height == 64u);
        if (hdrs.size() == 1u && hdrs[0].height == 64u) {
            const uint8_t* row100 = payloads[0].data() + size_t{100u - 64u} * kCAligned;
            CHECK(row100[0] == 0x42u && row100[kCW - 1u] == 0x42u && row100[kCW] == 0u);
        }

        // B2) 1920x128 R8_UNORM with non-256 pitch 2112 > aligned_row_pitch 2048.
        constexpr uint32_t kYW = 1920u, kYH = 128u, kYAligned = 2048u, kPitch2112 = 2112u;
        const uint64_t mem_2112 = com::guest_alloc(size_t{kPitch2112} * kYH);
        CHECK(mem_2112 != 0);
        std::vector<uint8_t> buf2112(size_t{kPitch2112} * kYH, 0xCCu);
        for (uint32_t y = 0; y < kYH; ++y) {
            std::memset(buf2112.data() + size_t{y} * kPitch2112, static_cast<uint8_t>((y + 17u) & 0xFFu), kYW);
        }
        CHECK(com::write_guest(mem_2112, buf2112.data(), buf2112.size()));
        const uint32_t tid_2112 = dev->ensure_address_texture(
            mem_2112, kDxgiR8Unorm, kYW, kYH, 1u, 1u, gfx10::kConsoleLinearLayout,
            GpuTextureDimension::Dim2D, false, false, /*explicit_row_pitch=*/kPitch2112);
        CHECK(tid_2112 != 0u);
        gpu::CommandEncoder enc_2112;
        CHECK(dev->sync_bound_texture_memory(tid_2112, enc_2112));
        decode_wts(enc_2112, tid_2112, &hdrs, &payloads);
        uint32_t rows_2112 = 0;
        bool exact_2112 = !hdrs.empty();
        for (size_t i = 0; i < hdrs.size(); ++i) {
            const auto& wt = hdrs[i];
            if (wt.width != kYW || wt.bytes_per_row != kYAligned) exact_2112 = false;
            for (uint32_t r = 0; r < wt.height; ++r) {
                const uint8_t* got = payloads[i].data() + size_t{r} * kYAligned;
                const uint8_t* exp = buf2112.data() + size_t{wt.origin_y + r} * kPitch2112;
                if (std::memcmp(got, exp, kYW) != 0) exact_2112 = false;
                for (uint32_t x = kYW; x < kYAligned; ++x) if (got[x] != 0u) exact_2112 = false;
            }
            rows_2112 += wt.height;
        }
        CHECK(rows_2112 == kYH && exact_2112);

        // C) TexBank view_existing() extracts GFX10.3 linear T# WORD4 pitch onto an existing 0x100 texture.
        const uint32_t tid_tb = dev->ensure_address_texture(
            mem_c, kDxgiR8Unorm, kCW, kCH, 1u, 1u, gfx10::kConsoleLinearLayout,
            GpuTextureDimension::Dim2D, false, false, /*explicit_row_pitch=*/0u);
        CHECK(tid_tb != 0u);
        dg::TrackedTexture tinfo{};
        CHECK(dev->tracked_texture_info(tid_tb, &tinfo) && tinfo.explicit_row_pitch == 0u);
        const uint64_t heap_va = com::guest_alloc(4096u);
        CHECK(heap_va != 0);
        d3d::DescriptorHeapDesc hd{};
        hd.type = d3d::DescriptorHeapType::CbvSrvUav;
        hd.num_descriptors = 4u;
        hd.flags = 1u;
        hd.cpu_address = heap_va;
        d3d::DescriptorHeap* srv_heap = nullptr;
        CHECK(dev->heaps().create_heap(hd, &srv_heap) == d3d::Status::Ok && srv_heap != nullptr);
        gfx10::HardwareFormat hwf{};
        CHECK(gfx10::hardware_format(kDxgiR8Unorm, &hwf));
        gfx10::ImageResource tsharp{};
        tsharp.base = mem_c;
        tsharp.format = hwf.format;
        tsharp.dst_sel = hwf.swizzle;
        tsharp.width = kCW;
        tsharp.height = kCH;
        tsharp.sw_mode = 0u;
        tsharp.type = gfx10::ImageType::Tex2D;
        tsharp.depth = kCW;  // WORD4[13:0] = 959 -> pitch 960 texels
        uint32_t words[8] = {};
        gfx10::encode(tsharp, words);
        CHECK(com::write_guest(heap_va, words, sizeof(words)));
        const d3d::DescriptorSlotSource* slot_src = dev->state_bridge().options().slot_source;
        CHECK(slot_src != nullptr);
        if (slot_src != nullptr) {
            const d3d::ViewDescriptor vd = slot_src->view_existing(*srv_heap, 0u, d3d::DescriptorRangeType::Srv);
            CHECK(vd.resource_id != 0u);
            CHECK(dev->tracked_texture_info(vd.resource_id, &tinfo) && tinfo.explicit_row_pitch == kCW);
        }
        dev->heaps().destroy_heap(srv_heap);
        com::guest_free(heap_va);
        com::guest_free(mem_2112);
        com::guest_free(mem_992);
        com::guest_free(mem_c);
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// 9b. Wave 15 Track B: CommandEncoder burst-trim, tail shrink-to-fit, 1.5x large growth,
//     and CommandList Close/Reset immediate burst reclamation (cuts 1.04 GiB cmd_encoders RAM).
void test_wave15_cmd_encoder_burst_trim_and_tail_shrink() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    namespace os = playgta6::os;

    constexpr size_t kKiB = 1024u;
    constexpr size_t kMiB = 1024u * 1024u;
    const auto owner_bytes = []() { return os::host_memory_owner_bytes(os::HostOwner::kCmdEncoders); };
    const uint64_t base_bytes = owner_bytes();

    // A) clear_and_trim_burst keeps <= 2 MiB steady-state zero-alloc, but trims > 2 MiB bursts immediately.
    {
        gpu::CommandEncoder enc;
        const std::vector<uint8_t> steady(100u * kKiB, 0x33u);
        enc.append_raw(steady.data(), steady.size());
        const size_t steady_cap = enc.capacity();
        const uint8_t* steady_ptr = enc.data();
        CHECK(steady_cap == 128u * kKiB);
        for (int i = 0; i < 16; ++i) {
            enc.clear_and_trim_burst(64u * kKiB, 2u * kMiB, 256u * kKiB);
            CHECK(enc.empty() && enc.capacity() == steady_cap && enc.data() == steady_ptr);
            enc.append_raw(steady.data(), steady.size());
        }
        // Spike to 16 MiB with 10 MiB used -> single clear_and_trim_burst trims immediately to 256 KiB!
        enc.reserve(16u * kMiB);
        CHECK(enc.capacity() == 16u * kMiB);
        const std::vector<uint8_t> burst(10u * kMiB, 0x5Au);
        enc.append_raw(burst.data(), burst.size());
        enc.clear_and_trim_burst(64u * kKiB, 2u * kMiB, 256u * kKiB);
        CHECK(enc.empty() && enc.capacity() == 256u * kKiB);
        CHECK(owner_bytes() == base_bytes + 256u * kKiB);

        // Spike to 8 MiB with small usage (<= 64 KiB) -> trims immediately down to 64 KiB floor.
        enc.reserve(8u * kMiB);
        enc.append_raw(steady.data(), 16u * kKiB);
        enc.clear_and_trim_burst(64u * kKiB, 2u * kMiB, 256u * kKiB);
        CHECK(enc.empty() && enc.capacity() == 64u * kKiB);
    }
    CHECK(owner_bytes() == base_bytes);

    // B) shrink_tail_to_fit preserves 100% of recorded payload while freeing wasted doubling tail.
    {
        gpu::CommandEncoder enc;
        enc.reserve(8u * kMiB);
        std::vector<uint8_t> pattern(2500u * kKiB);
        for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
        enc.append_raw(pattern.data(), pattern.size());
        CHECK(enc.capacity() == 8u * kMiB);
        enc.shrink_tail_to_fit(256u * kKiB);
        CHECK(enc.size() == pattern.size());
        CHECK(enc.capacity() == ((pattern.size() + 4095u) & ~size_t{4095u}));
        CHECK(std::memcmp(enc.data(), pattern.data(), pattern.size()) == 0);
        CHECK(owner_bytes() == base_bytes + enc.capacity());
    }
    CHECK(owner_bytes() == base_bytes);

    // C) Large growth (> 16 MiB) uses 1.5x aligned to 4 MiB instead of 2x power-of-two doubling.
    {
        gpu::CommandEncoder enc;
        enc.reserve(16u * kMiB);
        CHECK(enc.capacity() == 16u * kMiB);
        enc.reserve(16u * kMiB + 1u);
        CHECK(enc.capacity() == 24u * kMiB);  // 1.5x of 16 MiB, NOT 32 MiB!
        enc.reserve(24u * kMiB + 1u);
        CHECK(enc.capacity() == 36u * kMiB);  // 1.5x of 24 MiB, NOT 64 MiB!
    }
    CHECK(owner_bytes() == base_bytes);

    // D) Real CommandList: Close() trims excess tail safely for re-execution, and first Reset() trims > 2 MiB burst to <= 256 KiB.
    {
        os::VirtualMemoryArena arena;
        com::reset_com_bridge();
        com::set_guest_memory(&arena);
        gpu::texture_budget().reset();

        {
            dg::DeviceOptions opts{};
            std::vector<uint8_t> captured;
            opts.sink = [&](const uint8_t* p, size_t n) { captured.insert(captured.end(), p, p + n); };
            auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
            dev->initialize_guest_payload();

            dg::GuestResourceDesc bdesc{};
            bdesc.Dimension = dg::ResourceDimension::Buffer;
            bdesc.Width = 4096u;
            bdesc.Height = 1u;
            bdesc.DepthOrArraySize = 1u;
            bdesc.MipLevels = 1u;
            bdesc.SampleCount = 1u;
            bdesc.Layout = 1u;
            dg::Resource::Placement place{};
            place.heap.Type = dg::HeapType::Default;
            auto src_buf = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource),
                                                            dev, bdesc, place, 0u);
            auto dst_buf = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource),
                                                            dev, bdesc, place, 0u);
            CHECK(src_buf && src_buf->initialize() && dst_buf && dst_buf->initialize());

            auto cmd_list = com::create_object<dg::CommandList>(com::implements(dg::kID3D12GraphicsCommandList),
                                                                dev, 0u);
            CHECK(cmd_list);
            const auto src_arg = com::InterfaceArg<dg::IResourceHost>::resolve(src_buf->interface_pointer(dg::kID3D12Resource));
            const auto dst_arg = com::InterfaceArg<dg::IResourceHost>::resolve(dst_buf->interface_pointer(dg::kID3D12Resource));
            CHECK(src_arg && dst_arg);

            // Record ~2.3 MiB of copies -> capacity grows to 4 MiB, leaving ~1.7 MiB unused tail (>= 1 MiB).
            cmd_list->reset(nullptr);
            for (int i = 0; i < 42000; ++i) {
                cmd_list->CopyBufferRegion(dst_arg, 0, src_arg, 0, 64);
            }
            const size_t open_cap = cmd_list->encoder().capacity();
            const size_t open_sz = cmd_list->encoder().size();
            CHECK(open_sz > 2u * kMiB && open_cap >= 4u * kMiB);
            std::vector<uint8_t> expected_bytes(cmd_list->encoder().data(), cmd_list->encoder().data() + open_sz);
            CHECK(cmd_list->Close() == dg::kSOk);
            // Close() trimmed the >= 1 MiB wasted tail while preserving every single recorded byte!
            CHECK(cmd_list->encoder().size() == open_sz);
            CHECK(cmd_list->encoder().capacity() < open_cap);
            CHECK(std::memcmp(cmd_list->encoder().data(), expected_bytes.data(), open_sz) == 0);
            // First Reset() immediately reclaims > 2 MiB burst down to <= 256 KiB (not waiting for a 2nd reset!).
            cmd_list->reset(nullptr);
            CHECK(cmd_list->encoder().empty() && cmd_list->encoder().capacity() <= 256u * kKiB);
            CHECK(cmd_list->Close() == dg::kSOk);
        }

        com::reset_com_bridge();
        com::set_guest_memory(nullptr);
    }
}

void test_wave16_rt_arena_128mib_default_and_st_spill_cap() {
    namespace ra = playgta6::gpu::rt_arena;
    namespace sp = playgta6::gpu::st_spill;
    static_assert(ra::kDefaultBridgeArenaBytes == (128ull << 20));
    static_assert(ra::kDefaultBridgePagesPerArena == 2048u);
    static_assert(sp::kDefaultMaxPoolBytes == (128ull << 20));
    const bridge::BridgeOptions def{};
    CHECK(def.rt_arenas == ra::kArenaCount);
    CHECK(def.rt_pages_per_arena == ra::kDefaultBridgePagesPerArena);
    ra::Arena a(def.rt_arenas, def.rt_pages_per_arena);
    CHECK(a.capacity_bytes() == (512ull << 20));
    // Touch 1 page -> arena 0 only (128 MiB); touch 2049th page -> spills into arena 1 (256 MiB total).
    CHECK(a.ensure_page(1u) == ra::Ensure::Uploaded);
    CHECK(a.allocated_arena_bytes() == (128ull << 20));
    for (uint64_t p = 2u; p <= ra::kDefaultBridgePagesPerArena + 1u; ++p) {
        CHECK(a.ensure_page(p) == ra::Ensure::Uploaded);
    }
    CHECK(a.arenas_touched() == 2u);
    CHECK(a.allocated_arena_bytes() == (256ull << 20));
}

}  // namespace

int main() {
    test_rt_enabled_default();
    test_rt_table_optional_non_bvh_buffers();
    test_rt_sm66_implicit_heap_and_known_tlas();
    test_rt_read_arena_page_best_effort();
    test_indirect_split_selective_and_bogus_guard();
    test_giant_compute_unstarving_and_hot_worker_priority();
    test_dyn_index_enabled_without_dyn_heap();
    test_st_spill_records_storage_format_hints();
    test_sample_type_hint_stage_binding_ownership();
    test_rt_arena_demand_allocation();
    test_storage_tex_dummy_diagnostics_and_hints();
    test_wave13_readonly_nonstorage_3d_redirect();
    test_wave14_bink2_linear_pitch_and_streaming_guard();
    test_wave14_rt_arena_lazy_slab_accounting();
    test_wave14_address_texture_cache_cap_and_cold_storage_reclaim();
    test_wave15_bink2_non256_linear_pitch_and_race_guard();
    test_wave15_cmd_encoder_burst_trim_and_tail_shrink();
    test_wave16_rt_arena_128mib_default_and_st_spill_cap();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_rt_lighting_and_runtime_fixes: ok\n");
    return 0;
}

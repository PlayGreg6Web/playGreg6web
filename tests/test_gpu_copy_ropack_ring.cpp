#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/descriptor_heap.h"
#include "gpu/descriptor_words.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/state_bridge.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_gpu_copy_ropack_ring.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace com = playgta6::guest::com;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace dx = playgta6::gpu::d3d12_xs_exports;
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
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(data + off, data + off + h.payload_bytes);
        off += h.payload_bytes;
        out.push_back(std::move(p));
    }
    CHECK(off == size);
    return out;
}

std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t from = 0) {
    return decode_bytes(enc.data(), enc.size(), from);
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

uint32_t count_op(const std::vector<Packet>& ps, GpuOpcode op) {
    uint32_t n = 0;
    for (const Packet& p : ps) {
        if (p.opcode == op) {
            ++n;
        }
    }
    return n;
}

bool has_copy_bind_group(const std::vector<Packet>& ps, uint32_t src_id, uint32_t dst_id) {
    for (const Packet& p : ps) {
        if (p.opcode != GpuOpcode::CreateBindGroup2) {
            continue;
        }
        const auto head = pod<GpuCreateBindGroup2Payload>(p);
        bool saw_src = false;
        bool saw_dst = false;
        for (uint32_t i = 0; i < head.entry_count; ++i) {
            const auto e = pod<GpuBindGroupEntry2>(p, sizeof(head) + i * sizeof(GpuBindGroupEntry2));
            if (e.binding == 1 && e.resource_id == src_id) {
                saw_src = true;
            }
            if (e.binding == 2 && e.resource_id == dst_id) {
                saw_dst = true;
            }
        }
        if (saw_src && saw_dst) {
            return true;
        }
    }
    return false;
}

bridge::BridgeOptions counting_options(uint32_t first_id) {
    auto next = std::make_shared<uint32_t>(first_id);
    bridge::BridgeOptions opts{};
    opts.id_allocator = [next]() mutable { return (*next)++; };
    return opts;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& heaps, uint32_t count) {
    d3d::DescriptorHeapDesc desc{};
    desc.type = d3d::DescriptorHeapType::CbvSrvUav;
    desc.num_descriptors = count;
    desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(heaps.create_heap(desc, &heap) == d3d::Status::Ok);
    CHECK(heap != nullptr);
    return heap;
}

// 1. Default ring sizes prevent mid-submit wraparound (#2419).
void test_default_ring_sizes() {
    bridge::BridgeOptions opts{};
    CHECK(opts.root_constant_ring_bytes == (16u << 20));
    CHECK(bridge::kIndirectRingBytes == (2u << 20));
}

// 2. CommandListBridge::CopyBuffer validates inputs and chunks >16 MB copies cleanly.
void test_bridge_copy_buffer_and_chunking() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, counting_options(1000), &states);
    device.register_buffer(10, 0x10000000ull, 20000000ull);
    device.register_buffer(11, 0x20000000ull, 20000000ull);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);

    // Invalid alignment / zero / out-of-bounds must reject cleanly without emitting packets.
    CHECK(!list.CopyBuffer(11, 0, 10, 0, 0));
    CHECK(!list.CopyBuffer(11, 2, 10, 0, 16));
    CHECK(!list.CopyBuffer(11, 0, 10, 2, 16));
    CHECK(!list.CopyBuffer(11, 0, 10, 0, 6));
    CHECK(!list.CopyBuffer(11, 19999996, 10, 0, 16));
    CHECK(enc.size() == 0);

    // 20,000,000-byte copy must split into 2 compute dispatches (<= 16,000,000 bytes each).
    const size_t mark = enc.size();
    CHECK(list.CopyBuffer(11, 0, 10, 0, 20000000ull));
    const auto ps = decode(enc, mark);
    CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 2);
    CHECK(has_copy_bind_group(ps, 10, 11));
}

// 3. ReadOnlyStorage home_reads pull real -> home before dispatch (and no writeback after),
//    while prepare_ro_pack unwraps storage_home entries directly to live GPU real_id.
void test_home_reads_and_ro_pack_unwrap() {
    constexpr uint32_t kRealBuf = 50;
    constexpr uint32_t kHomeBuf = 51;
    constexpr uint64_t kRealVa = 0x40000000ull;
    constexpr uint64_t kRealOff = 128;
    constexpr uint64_t kHomeOff = 256;
    constexpr uint64_t kViewBytes = 1024;
    constexpr uint64_t kCsReadHome = 0x1111222233334444ull;
    constexpr uint64_t kCsRoPack = 0x5555666677778888ull;

    struct HomeSlotSource final : d3d::DescriptorSlotSource {
        bool reads(const d3d::DescriptorHeap&) const override { return true; }
        bool snapshot(const d3d::DescriptorHeap&, uint32_t, uint32_t count, std::vector<uint8_t>* out) const override {
            out->assign(static_cast<size_t>(count) * 32u, 0x55);
            return true;
        }
        d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t, d3d::DescriptorRangeType) const override {
            d3d::ViewDescriptor v{};
            v.kind = d3d::DescriptorKind::Srv;
            v.dimension = d3d::ViewDimension::Buffer;
            v.resource_id = kHomeBuf;
            v.structure_byte_stride = 4;
            v.first_element_or_address = kHomeOff / 4;
            v.num_elements_or_size = kViewBytes / 4;
            return v;
        }
        bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
    } slot_source;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts = counting_options(2000);
    opts.slot_source = &slot_source;
    opts.relocation_home = [](uint32_t id) { return id == kHomeBuf; };
    opts.storage_home_range = [](uint32_t id, uint64_t off, uint64_t* va, uint64_t* size) {
        if (id == kHomeBuf && off == kHomeOff) {
            *va = kRealVa + kRealOff;
            *size = kViewBytes;
            return true;
        }
        return false;
    };
    opts.ro_pack_pool.initial_slab_bytes = 4096;
    opts.ro_pack_pool.max_slab_bytes = 8192;
    opts.ro_pack_pool.max_slabs = 2;
    opts.ro_pack_pool.max_total_bytes = 16384;

    bridge::StateBridgeDevice device(heaps, opts, &states);
    device.register_buffer(kRealBuf, kRealVa, 4096);
    device.register_buffer(kHomeBuf, 0, 4096);
    device.register_shader_module(kCsReadHome, 701);
    device.register_shader_module(kCsRoPack, 702);

    d3d::DescriptorHeap* srv_heap = make_heap(heaps, 4);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc r_srv{};
    r_srv.range_type = d3d::DescriptorRangeType::Srv;
    r_srv.base_shader_register = 0;
    tbl.ranges = {r_srv};
    rsd.parameters = {tbl};
    d3d::RootSignature sig;
    CHECK(d3d::RootSignature::build(rsd, &sig).ok());

    bridge::LayoutBinding lb{};
    lb.entry.binding = 0;
    lb.entry.visibility = GpuShaderStageBits::Compute;
    lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
    lb.join.binding = 0;
    lb.join.register_class = d3d::DescriptorRangeType::Srv;
    lb.join.shader_register = 0;
    lb.join.register_space = 0;

    // Pipeline A: ReadOnlyStorage bound directly at group 0 binding 0 -> triggers home_reads pull-in.
    bridge::PipelineLayoutDesc pl_read{};
    pl_read.groups.resize(1);
    pl_read.groups[0].bindings.push_back(lb);
    device.register_pipeline_layout(kCsReadHome, 0, pl_read);

    // Pipeline B: Same SRV packed via ro_pack -> must unwrap kHomeBuf directly to kRealBuf.
    bridge::PipelineLayoutDesc pl_pack{};
    pl_pack.groups.resize(1);
    pl_pack.ro_pack = true;
    pl_pack.ro_pack_visibility = GpuShaderStageBits::Compute;
    pl_pack.ro_pack_entries.push_back(lb);
    device.register_pipeline_layout(kCsRoPack, 0, pl_pack);

    pso::D3D12ComputePsoDesc cdesc_a{};
    cdesc_a.cs = kCsReadHome;
    auto pso_a = device.create_compute_pipeline_state(cdesc_a, &sig);
    CHECK(pso_a != nullptr && pso_a->diagnostics() == 0);

    pso::D3D12ComputePsoDesc cdesc_b{};
    cdesc_b.cs = kCsRoPack;
    auto pso_b = device.create_compute_pipeline_state(cdesc_b, &sig);
    CHECK(pso_b != nullptr && pso_b->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* bound_heaps[] = {srv_heap};
    CHECK(list.SetDescriptorHeaps(1, bound_heaps) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
    CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);

    // Dispatch A: home_reads must pull kRealBuf -> kHomeBuf before the stage dispatch, with 0 writebacks.
    list.SetComputePipelineState(pso_a.get());
    const size_t mark_a = enc.size();
    list.Dispatch(1, 1, 1);
    const auto ps_a = decode(enc, mark_a);
    CHECK(has_copy_bind_group(ps_a, kRealBuf, kHomeBuf));
    CHECK(!has_copy_bind_group(ps_a, kHomeBuf, kRealBuf));
    CHECK(list.stats().home_writebacks == 0);
    CHECK(count_op(ps_a, GpuOpcode::DispatchCompute) == 2);

    // Dispatch B: prepare_ro_pack must unwrap kHomeBuf and copy directly from kRealBuf (never kHomeBuf).
    list.SetComputePipelineState(pso_b.get());
    const size_t mark_b = enc.size();
    list.Dispatch(1, 1, 1);
    const auto ps_b = decode(enc, mark_b);
    bool ro_saw_real_src = false;
    bool ro_saw_home_src = false;
    for (const Packet& p : ps_b) {
        if (p.opcode != GpuOpcode::CreateBindGroup2) {
            continue;
        }
        const auto head = pod<GpuCreateBindGroup2Payload>(p);
        for (uint32_t i = 0; i < head.entry_count; ++i) {
            const auto e = pod<GpuBindGroupEntry2>(p, sizeof(head) + i * sizeof(GpuBindGroupEntry2));
            if (e.binding == 1 && e.resource_id == kRealBuf) {
                ro_saw_real_src = true;
            }
            if (e.binding == 1 && e.resource_id == kHomeBuf) {
                ro_saw_home_src = true;
            }
        }
    }
    CHECK(ro_saw_real_src);
    CHECK(!ro_saw_home_src);
}

// 4. RT-class compute pipeline without static rt_address_sources still defers RT buffers/bind groups
//    via emit_device_object and emits ReadbackBuffer for rt_stats_buffer after Dispatch.
void test_rt_arena_without_static_address_sources() {
    constexpr uint64_t kCsRt = 0x9999aaaabbbbccccull;
    std::vector<uint32_t> deferred_ids;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts = counting_options(3000);
    opts.rt_enabled = true;
    opts.rt_arenas = 1;
    opts.rt_pages_per_arena = 2;
    opts.rt_page_reader = [](uint64_t, void* dst, size_t bytes) {
        std::memset(dst, 0xAB, bytes);
        return true;
    };
    opts.defer_device_object = [&](uint32_t id, gpu::CommandEncoder&) {
        deferred_ids.push_back(id);
    };

    bridge::StateBridgeDevice device(heaps, opts, &states);
    device.register_shader_module(kCsRt, 801);

    bridge::PipelineLayoutDesc pl{};
    pl.rt_arena = true;
    // Intentionally leave pl.rt_address_sources empty (fault-driven RT residency).
    device.register_pipeline_layout(kCsRt, 0, pl);

    d3d::RootSignatureDesc rsd{};
    d3d::RootSignature sig;
    CHECK(d3d::RootSignature::build(rsd, &sig).ok());

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCsRt;
    auto rt_pso = device.create_compute_pipeline_state(cdesc, &sig);
    CHECK(rt_pso != nullptr && rt_pso->diagnostics() == 0);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
    list.SetComputePipelineState(rt_pso.get());

    const size_t mark = enc.size();
    list.Dispatch(1, 1, 1);
    const auto ps = decode(enc, mark);
    CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 1);
    CHECK(count_op(ps, GpuOpcode::ReadbackBuffer) == 1);
    // RT arena buffer(s) + dir buffer + stats buffer + RT bind group all went through defer_device_object.
    CHECK(deferred_ids.size() >= 4);
}

constexpr uint64_t kVCall = 0x140010000ull;

struct VCallSpec {
    uint64_t target = 0;
    uint32_t slot = 0;
    std::vector<uint64_t> args;
};

thread_local VCallSpec t_spec;

template <typename T>
T* object_of(uint64_t ptr) {
    com::detail::Resolved r;
    if (!com::detail::lookup_interface(ptr, &r)) {
        return nullptr;
    }
    return static_cast<T*>(r.object.get());
}

void sub_vcall(GuestState* s) {
    static constexpr uint32_t kRegs[4] = {GuestReg::Rcx, GuestReg::Rdx, GuestReg::R8, GuestReg::R9};
    const size_t n = t_spec.args.size();
    const uint64_t extra = n > 4 ? (n - 4) * 8u : 0u;
    const uint64_t frame = ((0x20u + extra + 15u) & ~uint64_t{15u}) + 8u;
    s->gpr[GuestReg::Rsp] -= frame;
    const uint64_t rsp = s->gpr[GuestReg::Rsp];
    for (size_t i = 0; i < n; ++i) {
        if (i < 4) {
            s->gpr[kRegs[i]] = t_spec.args[i];
        } else {
            CHECK(com::write_guest(rsp + 0x20u + 8u * (i - 4u), t_spec.args[i]));
        }
    }
    uint64_t target = t_spec.target;
    if (target == 0) {
        uint64_t vtable = 0;
        CHECK(com::read_guest(s->gpr[GuestReg::Rcx], vtable));
        CHECK(com::read_guest(vtable + 8ull * t_spec.slot, target));
    }
    s->gpr[GuestReg::Rsp] -= 8u;
    CHECK(com::write_guest(s->gpr[GuestReg::Rsp], kVCall + 0x40u));
    __playgta6_indirect_call(s, target);
    CHECK(s->gpr[GuestReg::Rsp] == rsp);
    s->gpr[GuestReg::Rsp] += frame + 8u;
}

const guest::LiftedFunctionEntry kVCallFuncs[] = {{kVCall, sub_vcall}};

struct GuestHarness {
    os::VirtualMemoryArena arena;
    guest::GuestThread thread{};
    uint64_t scratch_cursor = 0;
    std::vector<uint8_t> captured;

    GuestHarness()
        : arena(os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere) {
        guest::reset_guest_runtime();
        com::reset_com_bridge();
        dx::reset_for_tests();
        com::set_guest_memory(&arena);
        CHECK(guest::register_lifted_functions(kVCallFuncs));
        CHECK(guest::create_guest_thread(arena, 512 * 1024, thread));
        CHECK(dx::register_d3d12_xs_exports() == 3);
        scratch_cursor = arena.virtual_alloc(0, 256u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        CHECK(scratch_cursor != 0);
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.sink = [this](const uint8_t* bytes, size_t size) {
            captured.insert(captured.end(), bytes, bytes + size);
        };
        dx::set_device_options(opts);
    }

    ~GuestHarness() {
        com::reset_com_bridge();
        dx::reset_for_tests();
        guest::destroy_guest_thread(arena, thread);
        com::set_guest_memory(nullptr);
        guest::reset_guest_runtime();
    }

    uint64_t alloc_scratch(size_t bytes, size_t align = 16) {
        scratch_cursor = (scratch_cursor + align - 1u) & ~(align - 1u);
        const uint64_t va = scratch_cursor;
        scratch_cursor += bytes;
        return va;
    }

    template <typename T>
    uint64_t put(const T& v) {
        const uint64_t va = alloc_scratch(sizeof(T), alignof(T));
        CHECK(com::write_guest(va, v));
        return va;
    }

    uint64_t put_bytes(const void* data, size_t bytes) {
        const uint64_t va = alloc_scratch(bytes, 16);
        CHECK(com::write_guest(va, data, bytes));
        return va;
    }

    uint64_t dcall(uint64_t target, std::initializer_list<uint64_t> args) {
        t_spec = VCallSpec{};
        t_spec.target = target;
        t_spec.args.assign(args.begin(), args.end());
        return guest::call_guest(arena, thread.state, kVCall);
    }

    uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = VCallSpec{};
        t_spec.slot = slot;
        t_spec.args.push_back(obj);
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return guest::call_guest(arena, thread.state, kVCall);
    }
};

// 5. Guest CopyBufferRegion / CopyResource GPU-to-GPU routing, upload-heap DeferredWrite preservation,
//    self-copy no-op, unaligned fallback, and inline non-V# CBV descriptor-table relocation.
void test_guest_copy_buffer_and_inline_cbv_fallback() {
    GuestHarness h;
    uint8_t params[0x50] = {};
    const uint32_t version = 4;
    std::memcpy(params, &version, 4);
    const uint64_t dev_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(
              h.dcall(dx::export_address("D3D12XboxCreateDevice"),
                      {0, h.put_bytes(params, sizeof(params)), h.put(dg::IID_ID3D12Device11), dev_out})) == 0);
    uint64_t dev_va = 0;
    CHECK(com::read_guest(dev_out, dev_va));
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    dg::GuestCommandQueueDesc qd{};
    const uint64_t q_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 8, {h.put(qd), h.put(dg::IID_ID3D12CommandQueue), q_out})) == 0);
    uint64_t queue_va = 0;
    CHECK(com::read_guest(q_out, queue_va));

    const uint64_t alloc_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 9, {0, h.put(dg::IID_ID3D12CommandAllocator), alloc_out})) == 0);
    uint64_t alloc_va = 0;
    CHECK(com::read_guest(alloc_out, alloc_va));

    const uint64_t list_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList), list_out})) == 0);
    uint64_t list_va = 0;
    CHECK(com::read_guest(list_out, list_va));

    auto make_buf = [&](uint32_t heap_type, uint64_t width) -> uint64_t {
        dg::GuestHeapProperties hp{};
        hp.Type = heap_type;
        dg::GuestResourceDesc rd{};
        rd.Dimension = 1;  // BUFFER
        rd.Width = width;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleCount = 1;
        rd.Layout = 1;  // ROW_MAJOR
        const uint64_t out = h.put<uint64_t>(0);
        CHECK(static_cast<int32_t>(
                  h.vcall(dev_va, 27, {h.put(hp), 0, h.put(rd), 0x400, 0, h.put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t r = 0;
        CHECK(com::read_guest(out, r));
        return r;
    };

    const uint64_t gpu_src = make_buf(1 /* DEFAULT */, 256);
    const uint64_t gpu_dst = make_buf(1 /* DEFAULT */, 256);
    const uint64_t upload = make_buf(2 /* UPLOAD */, 256);
    auto* src_res = object_of<dg::Resource>(gpu_src);
    auto* dst_res = object_of<dg::Resource>(gpu_dst);
    auto* up_res = object_of<dg::Resource>(upload);
    CHECK(src_res != nullptr && dst_res != nullptr && up_res != nullptr);
    CHECK(!src_res->is_upload_heap() && up_res->is_upload_heap());
    CHECK(!dst_res->gpu_written());

    // 1) Aligned GPU-only CopyBufferRegion -> GPU compute copy, marks dst gpu_written, 0 unsupported.
    h.vcall(list_va, 15 /* CopyBufferRegion */, {gpu_dst, 0, gpu_src, 0, 64});
    CHECK(dst_res->gpu_written());
    CHECK(dev->stats().unsupported_copies == 0);

    // 2) GPU-only CopyResource -> delegates to GPU compute copy, 0 unsupported.
    h.vcall(list_va, 17 /* CopyResource */, {gpu_dst, gpu_src});
    CHECK(dev->stats().unsupported_copies == 0);

    // 3) Identical self-copy on GPU-only buffer -> safe no-op, 0 unsupported.
    h.vcall(list_va, 15 /* CopyBufferRegion */, {gpu_src, 0, gpu_src, 0, 64});
    CHECK(dev->stats().unsupported_copies == 0);

    // 4) Upload-heap source stays on DeferredWrite (WriteBuffer), not GPU compute copy.
    const uint8_t pattern[64] = {0x11, 0x22, 0x33, 0x44};
    CHECK(com::write_guest(up_res->cpu_address(), pattern, sizeof(pattern)));
    h.vcall(list_va, 15 /* CopyBufferRegion */, {gpu_dst, 64, upload, 0, 64});
    CHECK(dev->stats().unsupported_copies == 0);

    // 5) Unaligned GPU-only CopyBufferRegion -> diagnosed as unsupported.
    h.vcall(list_va, 15 /* CopyBufferRegion */, {gpu_dst, 0, gpu_src, 4, 6});
    CHECK(dev->stats().unsupported_copies == 1);

    CHECK(static_cast<int32_t>(h.vcall(list_va, 9 /* Close */)) == 0);
    const size_t mark = h.captured.size();
    const uint64_t lists_arr = h.put<uint64_t>(list_va);
    h.vcall(queue_va, 35 /* ExecuteCommandLists */, {1, lists_arr});
    const auto ps = decode_bytes(h.captured.data(), h.captured.size(), mark);
    CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 2);
    CHECK(has_copy_bind_group(ps, src_res->id(), dst_res->id()));
    bool saw_upload_write = false;
    for (const Packet& p : ps) {
        if (p.opcode == GpuOpcode::WriteBuffer) {
            const auto wb = pod<GpuWriteBufferPayload>(p);
            if (wb.id == dst_res->id() && wb.dst_offset == 64 && wb.data_len == 64) {
                saw_upload_write = true;
            }
        }
    }
    CHECK(saw_upload_write);

    // 6) Inline non-V# CBV descriptor-table words relocate the raw 32-byte slot instead of binding null.
    const uint64_t heap_mem = h.alloc_scratch(128, 64);
    const uint32_t inline_words[8] = {0x12345678u, 0x00000010u, 0u, 0u, 0u, 0u, 0u, 0u};
    CHECK(com::write_guest(heap_mem, inline_words, sizeof(inline_words)));
    d3d::DescriptorHeapDesc hd{};
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 4;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    hd.cpu_address = heap_mem;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(dev->heaps().create_heap(hd, &heap) == d3d::Status::Ok);
    CHECK(heap != nullptr);
    const d3d::DescriptorSlotSource* slot_src = dev->state_bridge().options().slot_source;
    CHECK(slot_src != nullptr);
    const d3d::ViewDescriptor v = slot_src->view(*heap, 0, d3d::DescriptorRangeType::Cbv);
    CHECK(v.kind == d3d::DescriptorKind::Cbv);
    CHECK(v.resource_id != 0);
    CHECK(v.num_elements_or_size == bridge::kViewSlotBytes);
}

}  // namespace

int main() {
    test_default_ring_sizes();
    test_bridge_copy_buffer_and_chunking();
    test_home_reads_and_ro_pack_unwrap();
    test_rt_arena_without_static_address_sources();
    test_guest_copy_buffer_and_inline_cbv_fallback();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_gpu_copy_ropack_ring: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_gpu_copy_ropack_ring: OK\n");
    return 0;
}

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
#include "gpu/state_bridge.h"
#include "gpu/uav_clear_bridge.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_uav_clear_and_indirect_mesh.cpp:%d]: %s\n", line, expr);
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
namespace uav_clear = playgta6::gpu::uav_clear;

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

bridge::BridgeOptions counting_options(uint32_t first_id) {
    auto next = std::make_shared<uint32_t>(first_id);
    bridge::BridgeOptions opts{};
    opts.id_allocator = [next]() mutable { return (*next)++; };
    return opts;
}

// 1. CommandListBridge::ClearBuffer validates bounds/alignment, chunks >16 MB clears, and emits ClearBufferParams.
void test_bridge_clear_buffer_and_chunking() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, counting_options(1000), &states);
    device.register_buffer(20, 0x10000000ull, 20000000ull);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    const uint32_t vals[4] = {0x11223344u, 0x55667788u, 0x99aabbcdu, 0xdeadbeefu};

    // Invalid inputs must reject without emitting packets.
    CHECK(!list.ClearBuffer(0, 0, 64, vals, 1));
    CHECK(!list.ClearBuffer(20, 0, 0, vals, 1));
    CHECK(!list.ClearBuffer(20, 2, 64, vals, 1));
    CHECK(!list.ClearBuffer(20, 0, 6, vals, 1));
    CHECK(!list.ClearBuffer(20, 19999996, 16, vals, 1));
    CHECK(enc.size() == 0);

    // 20,000,000-byte clear must chunk into 2 compute dispatches (<= 16,000,000 bytes each).
    const size_t mark = enc.size();
    CHECK(list.ClearBuffer(20, 0, 20000000ull, vals, 4));
    const auto ps = decode_bytes(enc.data(), enc.size(), mark);
    CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 2);

    // Verify ClearBufferParams written for chunk 0 and chunk 1.
    std::vector<uav_clear::ClearBufferParams> seen_params;
    for (const Packet& p : ps) {
        if (p.opcode == GpuOpcode::WriteBuffer) {
            const auto wb = pod<GpuWriteBufferPayload>(p);
            if (wb.data_len == sizeof(uav_clear::ClearBufferParams)) {
                seen_params.push_back(pod<uav_clear::ClearBufferParams>(p, sizeof(wb)));
            }
        }
    }
    CHECK(seen_params.size() == 2);
    if (seen_params.size() == 2) {
        CHECK(seen_params[0].dst_word_offset == 0u);
        CHECK(seen_params[0].word_count == 4000000u);
        CHECK(seen_params[0].stride_words == 4u);
        CHECK(seen_params[0].v0 == vals[0] && seen_params[0].v3 == vals[3]);
        CHECK(seen_params[1].dst_word_offset == 4000000u);
        CHECK(seen_params[1].word_count == 1000000u);
        CHECK(seen_params[1].stride_words == 4u);
    }

    // Retire buffer 20 -> cached UAV clear bind group must retire cleanly.
    device.unregister_resource(20);
    CHECK(!list.ClearBuffer(20, 0, 64, vals, 1));
}

// 2. ExecuteIndirect(DispatchMesh) with root constants emits indirect_constants pass + per-command root overrides.
void test_indirect_dispatch_mesh_with_root_constants() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device(heaps, counting_options(2000), &states);

    constexpr uint32_t kArgsBuf = 300;
    constexpr uint32_t kRtvTex = 301;
    constexpr uint64_t kMs = 0xaaaa1111ull;
    constexpr uint64_t kPs = 0xbbbb2222ull;
    const uint64_t stage_identity = bridge::mesh_compute_pack_key(kMs);
    const bridge::MeshOutputLayout mesh_out{64, 64, 8};
    const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(mesh_out);

    device.register_buffer(kArgsBuf, 0x30000000ull, 4096);
    device.register_texture(kRtvTex, {pso::DxgiFormat::R8G8B8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, true});
    device.register_shader_module(stage_identity, 501);
    device.register_shader_module(kPs, 502);
    device.register_shader_module(draw_vs, 503);

    // Root signature: param 0 = 4 root constants at b0.
    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rc{};
    rc.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc.shader_register = 0;
    rc.num_32bit_values = 4;
    rsd.parameters = {rc};
    d3d::RootSignature sig;
    CHECK(d3d::RootSignature::build(rsd, &sig).ok());

    bridge::LayoutBinding rc_bind{};
    rc_bind.entry.binding = 0;
    rc_bind.entry.visibility = GpuShaderStageBits::Compute;
    rc_bind.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    rc_bind.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    rc_bind.join.binding = 0;
    rc_bind.join.register_class = d3d::DescriptorRangeType::Cbv;
    rc_bind.join.shader_register = 0;
    rc_bind.join.root_constants = true;

    // Mesh compute stage layout (group 0: root constants).
    bridge::PipelineLayoutDesc ms_pl{};
    ms_pl.groups.resize(1);
    ms_pl.groups[0].bindings.push_back(rc_bind);
    device.register_pipeline_layout(stage_identity, 0, ms_pl);

    // Draw stage layout (group 0: root constants).
    bridge::PipelineLayoutDesc draw_pl{};
    draw_pl.groups.resize(1);
    rc_bind.entry.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
    draw_pl.groups[0].bindings.push_back(rc_bind);
    device.register_pipeline_layout(draw_vs, kPs, draw_pl);

    pso::D3D12GraphicsPsoDesc gdesc{};
    gdesc.vs = draw_vs;
    gdesc.ps = kPs;
    gdesc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    gdesc.NumRenderTargets = 1;
    auto mesh_pso = device.create_mesh_pipeline_state(gdesc, stage_identity, mesh_out, &sig);
    CHECK(mesh_pso != nullptr && mesh_pso->diagnostics() == 0);
    if (mesh_pso == nullptr || mesh_pso->diagnostics() != 0) {
        return;
    }

    d3d::DescriptorHeapDesc rtv_hd{};
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 2;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(heaps.create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok);
    CHECK(heaps.create_render_target_view(kRtvTex, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);
    CHECK(list.SetGraphicsRootSignature(&sig) == d3d::Status::Ok);
    const uint32_t init_rc[4] = {1u, 2u, 3u, 4u};
    CHECK(list.SetGraphicsRoot32BitConstants(0, 4, init_rc, 0) == d3d::Status::Ok);
    list.SetMeshPipelineState(mesh_pso.get());

    bridge::IndirectExecution ie{};
    ie.kind = bridge::IndirectKind::DispatchMesh;
    ie.args_buffer = kArgsBuf;
    ie.args_offset = 0;
    ie.stride = 28;  // 4 root constant words (16B) + 3 DispatchMesh words (12B)
    ie.max_count = 3;
    ie.work_word = 4;
    ie.constant_count = 1;
    ie.constants[0] = {0, 0, 4, 0};

    const size_t mark = enc.size();
    CHECK(list.ExecuteIndirect(ie));
    const auto ps = decode_bytes(enc.data(), enc.size(), mark);
    CHECK(count_op(ps, GpuOpcode::DispatchIndirect) == 3);
    CHECK(count_op(ps, GpuOpcode::DrawIndirect) == 3);
    CHECK(list.stats().mesh_dispatches == 3);
    CHECK(list.stats().indirect_constant_executions == 1);
    CHECK(list.stats().indirect_constant_commands == 3);
    CHECK(list.stats().indirect_skipped == 0);
}

constexpr uint64_t kVCall = 0x140020000ull;
struct VCallSpec { uint64_t target = 0; uint32_t slot = 0; std::vector<uint64_t> args; };
thread_local VCallSpec t_spec;

template <typename T>
T* object_of(uint64_t ptr) {
    com::detail::Resolved r;
    return com::detail::lookup_interface(ptr, &r) ? static_cast<T*>(r.object.get()) : nullptr;
}

void sub_vcall(GuestState* s) {
    static constexpr uint32_t kRegs[4] = {GuestReg::Rcx, GuestReg::Rdx, GuestReg::R8, GuestReg::R9};
    const size_t n = t_spec.args.size();
    const uint64_t extra = n > 4 ? (n - 4) * 8u : 0u;
    const uint64_t frame = ((0x20u + extra + 15u) & ~uint64_t{15u}) + 8u;
    s->gpr[GuestReg::Rsp] -= frame;
    const uint64_t rsp = s->gpr[GuestReg::Rsp];
    for (size_t i = 0; i < n; ++i) {
        if (i < 4) s->gpr[kRegs[i]] = t_spec.args[i];
        else CHECK(com::write_guest(rsp + 0x20u + 8u * (i - 4u), t_spec.args[i]));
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

const guest::LiftedFunctionEntry kFuncs[] = {{kVCall, sub_vcall}};

// 3. Guest CommandList::ClearUnorderedAccessViewUint clears a UAV buffer on the GPU with 0 unsupported_copies.
void test_guest_clear_uav_uint() {
    os::VirtualMemoryArena arena(os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere);
    guest::GuestThread thread{};
    guest::reset_guest_runtime();
    com::reset_com_bridge();
    dx::reset_for_tests();
    com::set_guest_memory(&arena);
    CHECK(guest::register_lifted_functions(kFuncs));
    CHECK(guest::create_guest_thread(arena, 512 * 1024, thread));
    CHECK(dx::register_d3d12_xs_exports() == 3);
    uint64_t cursor = arena.virtual_alloc(0, 128u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
    std::vector<uint8_t> captured;
    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = true;
    opts.sink = [&](const uint8_t* bytes, size_t size) { captured.insert(captured.end(), bytes, bytes + size); };
    dx::set_device_options(opts);

    auto put_bytes = [&](const void* data, size_t n) {
        cursor = (cursor + 15u) & ~15ull;
        const uint64_t va = cursor;
        cursor += n;
        CHECK(com::write_guest(va, data, n));
        return va;
    };
    auto put_u64 = [&](uint64_t v) { return put_bytes(&v, sizeof(v)); };
    auto dcall = [&](uint64_t target, std::initializer_list<uint64_t> args) {
        t_spec = {target, 0, args};
        return guest::call_guest(arena, thread.state, kVCall);
    };
    auto vcall = [&](uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = {0, slot, {obj}};
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return guest::call_guest(arena, thread.state, kVCall);
    };

    uint8_t params[0x50] = {};
    const uint32_t ver = 4;
    std::memcpy(params, &ver, 4);
    const uint64_t dev_out = put_u64(0);
    CHECK(static_cast<int32_t>(dcall(dx::export_address("D3D12XboxCreateDevice"),
                                     {0, put_bytes(params, sizeof(params)), put_bytes(&dg::IID_ID3D12Device11, 16), dev_out})) == 0);
    uint64_t dev_va = 0;
    CHECK(com::read_guest(dev_out, dev_va));
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    dg::GuestCommandQueueDesc qd{};
    const uint64_t q_out = put_u64(0);
    CHECK(static_cast<int32_t>(vcall(dev_va, 8, {put_bytes(&qd, sizeof(qd)), put_bytes(&dg::IID_ID3D12CommandQueue, 16), q_out})) == 0);
    uint64_t queue_va = 0;
    CHECK(com::read_guest(q_out, queue_va));

    const uint64_t alloc_out = put_u64(0);
    CHECK(static_cast<int32_t>(vcall(dev_va, 9, {0, put_bytes(&dg::IID_ID3D12CommandAllocator, 16), alloc_out})) == 0);
    uint64_t alloc_va = 0;
    CHECK(com::read_guest(alloc_out, alloc_va));

    const uint64_t list_out = put_u64(0);
    CHECK(static_cast<int32_t>(vcall(dev_va, 12, {0, 0, alloc_va, 0, put_bytes(&dg::IID_ID3D12GraphicsCommandList, 16), list_out})) == 0);
    uint64_t list_va = 0;
    CHECK(com::read_guest(list_out, list_va));

    dg::GuestHeapProperties hp{};
    hp.Type = 1;  // DEFAULT
    dg::GuestResourceDesc rd{};
    rd.Dimension = 1;  // BUFFER
    rd.Width = 512;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleCount = 1;
    rd.Layout = 1;
    rd.Flags = dg::ResourceFlags::AllowUnorderedAccess;
    const uint64_t buf_out = put_u64(0);
    CHECK(static_cast<int32_t>(vcall(dev_va, 27, {put_bytes(&hp, sizeof(hp)), 0, put_bytes(&rd, sizeof(rd)), 0x8, 0,
                                                  put_bytes(&dg::IID_ID3D12Resource, 16), buf_out})) == 0);
    uint64_t buf_va = 0;
    CHECK(com::read_guest(buf_out, buf_va));
    auto* buf_res = object_of<dg::Resource>(buf_va);
    CHECK(buf_res != nullptr && !buf_res->gpu_written());

    const uint32_t clear_vals[4] = {0x0u, 0x0u, 0x0u, 0x0u};
    const uint64_t vals_va = put_bytes(clear_vals, sizeof(clear_vals));
    vcall(list_va, 53 /* ClearUnorderedAccessViewUint */, {0, 0, buf_va, vals_va, 0, 0});
    CHECK(buf_res->gpu_written());
    CHECK(dev->stats().unsupported_copies == 0);

    CHECK(static_cast<int32_t>(vcall(list_va, 9 /* Close */)) == 0);
    const size_t mark = captured.size();
    vcall(queue_va, 35 /* ExecuteCommandLists */, {1, put_u64(list_va)});
    const auto ps = decode_bytes(captured.data(), captured.size(), mark);
    CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 1);

    com::reset_com_bridge();
    dx::reset_for_tests();
    guest::destroy_guest_thread(arena, thread);
    com::set_guest_memory(nullptr);
    guest::reset_guest_runtime();
}

}  // namespace

int main() {
    test_bridge_clear_buffer_and_chunking();
    test_indirect_dispatch_mesh_with_root_constants();
    test_guest_clear_uav_uint();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_uav_clear_and_indirect_mesh: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_uav_clear_and_indirect_mesh: OK\n");
    return 0;
}

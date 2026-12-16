#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/d3d12_xs_xbox.h"
#include "gpu/descriptor_heap.h"
#include "gpu/descriptor_words.h"
#include "gpu/indirect_view_args.h"
#include "gpu/rect_list_expand.h"
#include "gpu/rt_bvh.h"
#include "gpu/rt_tlas_descriptor.h"
#include "gpu/shader_pack_index.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"
#include "gpu/wide_storage_coalesce.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_xbox105_and_indirect_view_args.cpp:%d]: %s\n", line, expr);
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
namespace iva = playgta6::gpu::indirect_view_args;
namespace os = playgta6::os;
namespace pso = playgta6::gpu::pso;
namespace rt_bvh = playgta6::gpu::rt_bvh;
namespace rt_tlas = playgta6::gpu::rt_tlas_descriptor;
namespace xb = playgta6::gpu::d3d12_guest::xbox;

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

constexpr uint64_t kVCall = 0x140030000ull;
struct CallArg {
    uint64_t bits = 0;
    bool is_float = false;
};
struct VCallSpec {
    uint64_t target = 0;
    uint32_t slot = 0;
    std::vector<CallArg> args;
};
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
        if (i < 4) {
            if (t_spec.args[i].is_float) {
                s->xmm[i][0] = t_spec.args[i].bits;
            } else {
                s->gpr[kRegs[i]] = t_spec.args[i].bits;
            }
        } else {
            CHECK(com::write_guest(rsp + 0x20u + 8u * (i - 4u), t_spec.args[i].bits));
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

const guest::LiftedFunctionEntry kFuncs[] = {{kVCall, sub_vcall}};

struct GuestHarness {
    os::VirtualMemoryArena arena{os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere};
    guest::GuestThread thread{};
    uint64_t cursor = 0;
    std::vector<uint8_t> captured;

    GuestHarness() {
        guest::reset_guest_runtime();
        com::reset_com_bridge();
        dx::reset_for_tests();
        com::set_guest_memory(&arena);
        CHECK(guest::register_lifted_functions(kFuncs));
        CHECK(guest::create_guest_thread(arena, 512 * 1024, thread));
        CHECK(dx::register_d3d12_xs_exports() == 3);
        cursor = arena.virtual_alloc(0, 256u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        CHECK(cursor != 0);
    }

    ~GuestHarness() {
        com::reset_com_bridge();
        dx::reset_for_tests();
        guest::destroy_guest_thread(arena, thread);
        com::set_guest_memory(nullptr);
        guest::reset_guest_runtime();
    }

    uint64_t put_bytes(const void* data, size_t n) {
        cursor = (cursor + 15u) & ~15ull;
        const uint64_t va = cursor;
        cursor += n;
        CHECK(com::write_guest(va, data, n));
        return va;
    }

    template <typename T>
    uint64_t put(const T& v) {
        return put_bytes(&v, sizeof(T));
    }

    uint64_t put_u64(uint64_t v) { return put(v); }

    uint64_t dcall(uint64_t target, std::initializer_list<uint64_t> args) {
        t_spec = {target, 0, {}};
        for (uint64_t a : args) {
            t_spec.args.push_back({a, false});
        }
        return guest::call_guest(arena, thread.state, kVCall);
    }

    uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = {0, slot, {{obj, false}}};
        for (uint64_t a : args) {
            t_spec.args.push_back({a, false});
        }
        return guest::call_guest(arena, thread.state, kVCall);
    }

    uint64_t vcall_f32(uint64_t obj, uint32_t slot, float a, float b) {
        uint32_t ua = 0;
        uint32_t ub = 0;
        std::memcpy(&ua, &a, sizeof(ua));
        std::memcpy(&ub, &b, sizeof(ub));
        t_spec = {0, slot, {{obj, false}, {ua, true}, {ub, true}}};
        return guest::call_guest(arena, thread.state, kVCall);
    }

    uint64_t create_device(dg::DeviceOptions opts) {
        opts.sink = [this](const uint8_t* bytes, size_t size) {
            captured.insert(captured.end(), bytes, bytes + size);
        };
        dx::set_device_options(std::move(opts));
        uint8_t params[0x50] = {};
        const uint32_t ver = 4;
        std::memcpy(params, &ver, sizeof(ver));
        const uint64_t out = put_u64(0);
        CHECK(static_cast<int32_t>(dcall(dx::export_address("D3D12XboxCreateDevice"),
                                         {0, put_bytes(params, sizeof(params)), put(dg::IID_ID3D12Device11), out})) == 0);
        uint64_t dev = 0;
        CHECK(com::read_guest(out, dev) && dev != 0);
        return dev;
    }

    uint64_t create_buffer(uint64_t dev, uint32_t heap_type, uint64_t size, uint32_t flags = 0) {
        dg::GuestHeapProperties hp{};
        hp.Type = heap_type;
        dg::GuestResourceDesc rd{};
        rd.Dimension = dg::ResourceDimension::Buffer;
        rd.Width = size;
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.SampleCount = 1;
        rd.Layout = 1;
        rd.Flags = flags;
        const uint64_t out = put_u64(0);
        CHECK(static_cast<int32_t>(vcall(dev, 27 /* CreateCommittedResource */,
                                         {put(hp), 0, put(rd), 0x800, 0, put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t buf = 0;
        CHECK(com::read_guest(out, buf) && buf != 0);
        return buf;
    }

    uint64_t create_rt(uint64_t dev, uint32_t width, uint32_t height) {
        dg::GuestHeapProperties hp{};
        hp.Type = dg::HeapType::Default;
        dg::GuestResourceDesc rd{};
        rd.Dimension = dg::ResourceDimension::Texture2D;
        rd.Width = width;
        rd.Height = height;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = 28;  // R8G8B8A8_UNORM
        rd.SampleCount = 1;
        rd.Flags = dg::ResourceFlags::AllowRenderTarget;
        const uint64_t out = put_u64(0);
        CHECK(static_cast<int32_t>(vcall(dev, 27 /* CreateCommittedResource */,
                                         {put(hp), 0, put(rd), 4, 0, put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t tex = 0;
        CHECK(com::read_guest(out, tex) && tex != 0);
        return tex;
    }
};

// 1. R2 Task 3b: Xbox-105 ExecuteIndirect routing follows last_pso_was_compute_ when switching
//    between Mesh PSO and Compute PSO (including rebind of same PSO and Reset(initial_state)).
void test_xbox105_last_pso_was_compute_routing() {
    GuestHarness h;

    const std::array<uint8_t, 16> ms_bytes = {'M', 'S', 0x10, 0x20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> ps_bytes = {'P', 'S', 0x10, 0x20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> cs_bytes = {'C', 'S', 0x30, 0x40, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> bad_cs_bytes = {'U', 'N', 0x99, 0x88, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    const uint64_t ms_va = h.put_bytes(ms_bytes.data(), ms_bytes.size());
    const uint64_t ps_va = h.put_bytes(ps_bytes.data(), ps_bytes.size());
    const uint64_t cs_va = h.put_bytes(cs_bytes.data(), cs_bytes.size());
    const uint64_t bad_cs_va = h.put_bytes(bad_cs_bytes.data(), bad_cs_bytes.size());

    const uint64_t ms_id = dg::shader_identity(ms_bytes.data(), ms_bytes.size());
    const uint64_t ps_id = dg::shader_identity(ps_bytes.data(), ps_bytes.size());
    const uint64_t cs_id = dg::shader_identity(cs_bytes.data(), cs_bytes.size());
    const uint64_t ms_key = bridge::mesh_compute_pack_key(ms_id);

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(ms_key, gpu::PackStage::Compute);
    pack->emplace(ps_id, gpu::PackStage::Fragment);
    pack->emplace(cs_id, gpu::PackStage::Compute);
    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    gpu::StageReflection mr{};
    mr.has_mesh_output = true;
    mr.mesh_output = bridge::MeshOutputLayout{64, 64, 8};
    refl->emplace(ms_key, mr);
    refl->emplace(ps_id, gpu::StageReflection{});
    refl->emplace(cs_id, gpu::StageReflection{});

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    const uint64_t dev_va = h.create_device(opts);
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    // Root signature (empty, valid for both mesh and compute).
    auto rs_obj = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, rs_obj.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature), dg::device_ref(dev),
                                                    std::move(rs_obj));
    CHECK(rs);

    // Resolved Mesh PSO.
    dg::GuestGraphicsPipelineStateDesc gdesc{};
    gdesc.pRootSignature = rs->identity();
    gdesc.NumRenderTargets = 1;
    gdesc.RTVFormats[0] = 28;
    gdesc.SampleMask = 0xFFFFFFFFu;
    gdesc.SampleCount = 1;
    gdesc.PS = {ps_va, ps_bytes.size()};
    const dg::GuestShaderBytecode ms_bc{ms_va, ms_bytes.size()};
    const uint64_t mesh_pso_out = h.put_u64(0);
    CHECK(dev->create_mesh_pso(gdesc, ms_bc, false, dg::IID_ID3D12PipelineState, com::OutPtr{mesh_pso_out}) ==
          dg::kSOk);
    uint64_t mesh_pso_va = 0;
    CHECK(com::read_guest(mesh_pso_out, mesh_pso_va) && mesh_pso_va != 0);
    auto* mesh_pso = object_of<dg::PipelineState>(mesh_pso_va);
    CHECK(mesh_pso != nullptr && mesh_pso->mesh() != nullptr && mesh_pso->resolved());

    // Resolved Compute PSO (via Xbox slot 62).
    dg::GuestComputePipelineStateDesc cdesc{};
    cdesc.pRootSignature = rs->identity();
    cdesc.CS = {cs_va, cs_bytes.size()};
    const uint64_t cs_pso_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 62 /* CreateComputePipelineStateX */,
                                       {h.put(cdesc), 0, 0, h.put(dg::IID_ID3D12PipelineState), cs_pso_out})) == 0);
    uint64_t cs_pso_va = 0;
    CHECK(com::read_guest(cs_pso_out, cs_pso_va) && cs_pso_va != 0);
    auto* cs_pso = object_of<dg::PipelineState>(cs_pso_va);
    CHECK(cs_pso != nullptr && cs_pso->is_compute() && cs_pso->resolved());

    // Unresolved Compute PSO (shader not in pack).
    dg::GuestComputePipelineStateDesc bad_cdesc{};
    bad_cdesc.pRootSignature = rs->identity();
    bad_cdesc.CS = {bad_cs_va, bad_cs_bytes.size()};
    const uint64_t bad_cs_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 62,
                                       {h.put(bad_cdesc), 0, 0, h.put(dg::IID_ID3D12PipelineState), bad_cs_out})) == 0);
    uint64_t bad_cs_va_obj = 0;
    CHECK(com::read_guest(bad_cs_out, bad_cs_va_obj) && bad_cs_va_obj != 0);
    auto* bad_cs_pso = object_of<dg::PipelineState>(bad_cs_va_obj);
    CHECK(bad_cs_pso != nullptr && bad_cs_pso->is_compute() && !bad_cs_pso->resolved());

    // Allocator, CommandList, RTV, indirect args buffer, Xbox-105 CommandSignature.
    const uint64_t alloc_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 9, {0, h.put(dg::IID_ID3D12CommandAllocator), alloc_out})) == 0);
    uint64_t alloc_va = 0;
    CHECK(com::read_guest(alloc_out, alloc_va));

    const uint64_t list_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList), list_out})) == 0);
    uint64_t list_va = 0;
    CHECK(com::read_guest(list_out, list_va));
    auto* cl = object_of<dg::CommandList>(list_va);
    CHECK(cl != nullptr);

    // Bind a render target so mesh dispatches succeed.
    const uint64_t rt_va = h.create_rt(dev_va, 64, 64);
    d3d::DescriptorHeapDesc rtv_hd{};
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 1;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(dev->heaps().create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok);
    CHECK(dev->heaps().create_render_target_view(object_of<dg::Resource>(rt_va)->id(), nullptr, rtv_heap->cpu_handle(0)) ==
          d3d::Status::Ok);
    const uint64_t rtv0 = rtv_heap->cpu_handle(0).ptr;
    h.vcall(list_va, 50 /* OMSetRenderTargets */, {1, h.put_u64(rtv0), 0, 0});
    h.vcall(list_va, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list_va, 33 /* SetComputeRootSignature */, {rs->identity()});

    const uint64_t args_buf = h.create_buffer(dev_va, dg::HeapType::Upload, 256);
    const uint32_t x105_arg[4] = {dg::CommandSignature::kIndirectArgXbox105, 0, 0, 0};
    dg::GuestCommandSignatureDesc csig_desc{12, 1, h.put_bytes(x105_arg, sizeof(x105_arg)), 0};
    const uint64_t sig_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 41 /* CreateCommandSignature */,
                      {h.put(csig_desc), 0, h.put(dg::IID_ID3D12CommandSignature), sig_out})) == 0);
    uint64_t x105_sig = 0;
    CHECK(com::read_guest(sig_out, x105_sig) && x105_sig != 0);

    // Step 1: Bind Mesh PSO -> Xbox-105 routes to DispatchMesh.
    h.vcall(list_va, 25 /* SetPipelineState */, {mesh_pso_va});
    CHECK(!cl->last_pso_was_compute());
    size_t enc_mark = cl->encoder().size();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {x105_sig, 1, args_buf, 0, 0, 0});
    CHECK(cl->bridge_state().stats().mesh_dispatches == 1);
    auto ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
    CHECK(count_op(ps, GpuOpcode::DrawIndirect) == 1);
    CHECK(count_op(ps, GpuOpcode::DispatchIndirect) == 1);

    // Step 2: Bind Compute PSO (graphics_pso_ STILL holds mesh_pso!) -> Xbox-105 MUST route to Compute Dispatch!
    h.vcall(list_va, 25 /* SetPipelineState */, {cs_pso_va});
    CHECK(cl->last_pso_was_compute());
    enc_mark = cl->encoder().size();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {x105_sig, 1, args_buf, 0, 0, 0});
    CHECK(cl->bridge_state().stats().mesh_dispatches == 1);  // unchanged!
    ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
    CHECK(count_op(ps, GpuOpcode::DrawIndirect) == 0);
    CHECK(count_op(ps, GpuOpcode::DispatchIndirect) == 1);

    // Step 3: Re-bind the SAME Mesh PSO (tests same-PSO rebind) -> Xbox-105 routes back to DispatchMesh!
    h.vcall(list_va, 25 /* SetPipelineState */, {mesh_pso_va});
    CHECK(!cl->last_pso_was_compute());
    enc_mark = cl->encoder().size();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {x105_sig, 1, args_buf, 0, 0, 0});
    CHECK(cl->bridge_state().stats().mesh_dispatches == 2);
    ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
    CHECK(count_op(ps, GpuOpcode::DrawIndirect) == 1);

    // Step 4: Re-bind the SAME Compute PSO -> Xbox-105 routes back to Compute Dispatch!
    h.vcall(list_va, 25 /* SetPipelineState */, {cs_pso_va});
    CHECK(cl->last_pso_was_compute());
    enc_mark = cl->encoder().size();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {x105_sig, 1, args_buf, 0, 0, 0});
    CHECK(cl->bridge_state().stats().mesh_dispatches == 2);
    ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
    CHECK(count_op(ps, GpuOpcode::DrawIndirect) == 0);
    CHECK(count_op(ps, GpuOpcode::DispatchIndirect) == 1);

    // Step 5: Bind unresolved Compute PSO while resolved Mesh PSO is still in graphics_pso_ ->
    // MUST skip as IndirectType105Skipped, NOT silently fall back to the stale Mesh PSO!
    const uint64_t t105_skip_before = dev->counter(xb::Counter::IndirectType105Skipped);
    h.vcall(list_va, 25 /* SetPipelineState */, {bad_cs_va_obj});
    CHECK(cl->last_pso_was_compute());
    h.vcall(list_va, 61 /* ExecuteIndirect */, {x105_sig, 1, args_buf, 0, 0, 0});
    CHECK(dev->counter(xb::Counter::IndirectType105Skipped) == t105_skip_before + 1);
    CHECK(cl->bridge_state().stats().mesh_dispatches == 2);

    // Step 6: Close & Reset(alloc, mesh_pso_va) after last_pso_was_compute_ == true ->
    // compute_pso_ is cleared to null by Reset, so Xbox-105 routes cleanly to DispatchMesh!
    CHECK(static_cast<int32_t>(h.vcall(list_va, 9 /* Close */)) == 0);
    CHECK(static_cast<int32_t>(h.vcall(list_va, 10 /* Reset */, {alloc_va, mesh_pso_va})) == 0);
    h.vcall(list_va, 50 /* OMSetRenderTargets */, {1, h.put_u64(rtv0), 0, 0});
    h.vcall(list_va, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    enc_mark = cl->encoder().size();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {x105_sig, 1, args_buf, 0, 0, 0});
    CHECK(cl->bridge_state().stats().mesh_dispatches == 1);
    ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
    CHECK(count_op(ps, GpuOpcode::DrawIndirect) == 1);
}

// 2. R1 Slot-70: ViewDimension == 11 (RaytracingAccelerationStructure) preserves GPU VA in
//    first_element_or_address, encodes GFX10.3 BVH4 descriptor words, and accepts pResource == nullptr.
void test_slot70_raytracing_acceleration_structure() {
    GuestHarness h;
    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    const uint64_t dev_va = h.create_device(opts);
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    // Placed CBV/SRV/UAV descriptor heap backed by guest memory so store_descriptor_words writes live words.
    const uint64_t heap_mem =
        h.arena.virtual_alloc(0, 64u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
    CHECK(heap_mem != 0);
    d3d::DescriptorHeapDesc hd{};
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 8;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    hd.cpu_address = heap_mem;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(dev->heaps().create_heap(hd, &heap) == d3d::Status::Ok);
    CHECK(heap != nullptr);

    // 2a) Location in SRV desc union (standard D3D12 layout), resource_desc == 0, trailing +0x28 == 0.
    constexpr uint64_t kTlasVa1 = 0x0000'0012'3456'0000ull;
    struct Slot70Desc {
        dg::GuestShaderResourceViewDesc srv{};
        uint64_t trailing_va = 0;
    };
    static_assert(offsetof(Slot70Desc, trailing_va) == xb::kViewAtAddressOffset);

    Slot70Desc d0{};
    d0.srv.ViewDimension = rt_tlas::kViewDimensionRaytracingAccelerationStructure;
    d0.srv.Shader4ComponentMapping = d3d::kDefaultShader4ComponentMapping;
    std::memcpy(&d0.srv.u[0], &kTlasVa1, sizeof(kTlasVa1));
    d0.trailing_va = 0;

    const uint64_t bad_before = dev->stats().bad_arguments;
    const uint64_t views_before = dev->counter(xb::Counter::ViewsAtAddress);
    const uint64_t tex_views_before = dev->counter(xb::Counter::TextureViewsAtAddress);

    h.vcall(dev_va, 70 /* CreateShaderResourceViewAtAddress */, {0 /* pResource/desc == null */, h.put(d0), heap->cpu_handle(0).ptr});

    CHECK(dev->stats().bad_arguments == bad_before);
    CHECK(dev->counter(xb::Counter::ViewsAtAddress) == views_before + 1);
    CHECK(dev->counter(xb::Counter::TextureViewsAtAddress) == tex_views_before);

    const d3d::ViewDescriptor* v0 = heap->view(0);
    CHECK(v0 != nullptr);
    if (v0 != nullptr) {
        CHECK(v0->kind == d3d::DescriptorKind::Srv);
        CHECK(v0->dimension == rt_tlas::kViewDimensionRaytracingAccelerationStructure);
        CHECK(v0->resource_id == 0u);
        CHECK(v0->first_element_or_address == kTlasVa1);
    }

    uint32_t words0[8] = {};
    CHECK(com::read_guest(heap_mem + 0u * bridge::kViewSlotBytes, words0, sizeof(words0)));
    uint32_t expected0[8] = {};
    CHECK(rt_tlas::encode_tlas_bvh_words(kTlasVa1, expected0));
    CHECK(rt_tlas::is_bvh_descriptor_words(words0));
    CHECK(std::memcmp(words0, expected0, sizeof(words0)) == 0);

    // 2b) Location == 0 in union, GPU VA supplied in trailing +0x28 Xbox slot-70 word, resource_desc == 0.
    constexpr uint64_t kTlasVa2 = 0x0000'0024'8000'0400ull;
    Slot70Desc d1{};
    d1.srv.ViewDimension = rt_tlas::kViewDimensionRaytracingAccelerationStructure;
    d1.srv.Shader4ComponentMapping = d3d::kDefaultShader4ComponentMapping;
    d1.trailing_va = kTlasVa2;
    h.vcall(dev_va, 70, {0, h.put(d1), heap->cpu_handle(1).ptr});
    CHECK(dev->stats().bad_arguments == bad_before);

    const d3d::ViewDescriptor* v1 = heap->view(1);
    CHECK(v1 != nullptr);
    if (v1 != nullptr) {
        CHECK(v1->kind == d3d::DescriptorKind::Srv);
        CHECK(v1->dimension == rt_tlas::kViewDimensionRaytracingAccelerationStructure);
        CHECK(v1->resource_id == 0u);
        CHECK(v1->first_element_or_address == kTlasVa2);
    }

    uint32_t words1[8] = {};
    CHECK(com::read_guest(heap_mem + 1u * bridge::kViewSlotBytes, words1, sizeof(words1)));
    uint32_t expected1[8] = {};
    CHECK(rt_tlas::encode_tlas_bvh_words(kTlasVa2, expected1));
    CHECK(std::memcmp(words1, expected1, sizeof(words1)) == 0);

    // 2c) Null TLAS (Location == 0, trailing_va == 0, resource_desc == 0): succeeds with zeroed words.
    Slot70Desc d2{};
    d2.srv.ViewDimension = rt_tlas::kViewDimensionRaytracingAccelerationStructure;
    h.vcall(dev_va, 70, {0, h.put(d2), heap->cpu_handle(2).ptr});
    CHECK(dev->stats().bad_arguments == bad_before);
    const d3d::ViewDescriptor* v2 = heap->view(2);
    CHECK(v2 != nullptr);
    if (v2 != nullptr) {
        CHECK(v2->kind == d3d::DescriptorKind::Srv);
        CHECK(v2->dimension == rt_tlas::kViewDimensionRaytracingAccelerationStructure);
        CHECK(v2->first_element_or_address == 0u);
    }
    uint32_t words2[8] = {};
    CHECK(com::read_guest(heap_mem + 2u * bridge::kViewSlotBytes, words2, sizeof(words2)));
    for (uint32_t w : words2) {
        CHECK(w == 0u);
    }
}

// 3. R3 Path B (unit): indirect_view_args::classify_signature & parse_and_apply directly over
//    VB + IB + inline root constants + root CBV/SRV/UAV + DrawIndexed, with count buffer & degenerate skip.
void test_indirect_view_args_parser_unit() {
    using Sig = dg::CommandSignature;
    const std::vector<Sig::Arg> sig_args = {
        {Sig::kIndirectArgVertexBufferView, 2u, 0u, 0u},  // VB slot 2 (16B)
        {Sig::kIndirectArgIndexBufferView, 0u, 0u, 0u},   // IB (16B)
        {Sig::kIndirectArgConstant, 0u, 1u, 2u},          // param 0, dest 1, 2 dwords (8B)
        {Sig::kIndirectArgCbv, 1u, 0u, 0u},               // root CBV param 1 (8B)
        {Sig::kIndirectArgSrv, 2u, 0u, 0u},               // root SRV param 2 (8B)
        {Sig::kIndirectArgUav, 3u, 0u, 0u},               // root UAV param 3 (8B)
        {Sig::kIndirectArgDrawIndexed, 0u, 0u, 0u},       // DrawIndexed (20B)
    };
    const auto cls = iva::classify_signature(sig_args, bridge::IndirectKind::DrawIndexed);
    CHECK(cls.valid);
    CHECK(cls.has_vertex_or_index_view);
    CHECK(cls.has_root_view);
    CHECK(cls.has_constants);
    CHECK(!cls.has_unsupported_arg);
    CHECK(cls.needs_cpu_view_expansion());
    CHECK(cls.pre_work_bytes == 64u);
    CHECK(cls.work_bytes == 20u);
    CHECK(cls.min_stride() == 84u);

    // Pack 3 commands at stride 96 (12 bytes trailing padding per record).
    constexpr uint32_t kStride = 96u;
    std::vector<uint8_t> arg_mem(kStride * 3u, 0u);
    auto write_cmd = [&](uint32_t idx, uint64_t vb_va, uint32_t vb_sz, uint32_t vb_stride, uint64_t ib_va,
                         uint32_t ib_sz, uint32_t ib_fmt, uint32_t c0, uint32_t c1, uint64_t cbv_va, uint64_t srv_va,
                         uint64_t uav_va, uint32_t indices, uint32_t instances, uint32_t start_idx, int32_t base_vtx,
                         uint32_t start_inst) {
        uint8_t* p = arg_mem.data() + idx * kStride;
        dg::GuestVertexBufferView vb{vb_va, vb_sz, vb_stride};
        dg::GuestIndexBufferView ib{ib_va, ib_sz, ib_fmt};
        const uint32_t cs[2] = {c0, c1};
        std::memcpy(p + 0, &vb, sizeof(vb));
        std::memcpy(p + 16, &ib, sizeof(ib));
        std::memcpy(p + 32, cs, sizeof(cs));
        std::memcpy(p + 40, &cbv_va, sizeof(cbv_va));
        std::memcpy(p + 48, &srv_va, sizeof(srv_va));
        std::memcpy(p + 56, &uav_va, sizeof(uav_va));
        const uint32_t w[5] = {indices, instances, start_idx, static_cast<uint32_t>(base_vtx), start_inst};
        std::memcpy(p + 64, w, sizeof(w));
    };

    write_cmd(0, 0x10000, 1024, 32, 0x20000, 512, 57, 0xAAAA1111u, 0xBBBB2222u, 0x30000, 0x40000, 0x50000, 36, 2, 0, -4,
              1);
    // Command 1 is degenerate (instances == 0): must be skipped without invoking callbacks.
    write_cmd(1, 0x11000, 1024, 32, 0x21000, 512, 42, 0u, 0u, 0x31000, 0x41000, 0x51000, 12, 0, 0, 0, 0);
    write_cmd(2, 0x12000, 2048, 16, 0x22000, 256, 42, 0xCCCC3333u, 0xDDDD4444u, 0x32000, 0x42000, 0x52000, 18, 1, 6, 10,
              0);

    uint32_t count_mem = 3u;
    constexpr uint64_t kArgBase = 0x10000000ull;
    constexpr uint64_t kCountBase = 0x20000000ull;

    std::vector<iva::VertexBufferArg> seen_vbs;
    std::vector<iva::IndexBufferArg> seen_ibs;
    std::vector<std::array<uint32_t, 5>> seen_consts;
    std::vector<std::pair<uint32_t, uint64_t>> seen_cbvs, seen_srvs, seen_uavs;
    std::vector<iva::DrawIndexedArgs> seen_draws;

    iva::ApplyCallbacks cb{};
    cb.read_guest = [&](uint64_t va, void* dst, size_t n) -> bool {
        if (va >= kArgBase && va + n <= kArgBase + arg_mem.size()) {
            std::memcpy(dst, arg_mem.data() + (va - kArgBase), n);
            return true;
        }
        if (va == kCountBase && n == sizeof(count_mem)) {
            std::memcpy(dst, &count_mem, n);
            return true;
        }
        return false;
    };
    cb.set_vertex_buffer = [&](const iva::VertexBufferArg& v) { seen_vbs.push_back(v); };
    cb.set_index_buffer = [&](const iva::IndexBufferArg& ib) { seen_ibs.push_back(ib); };
    cb.set_constants = [&](const iva::ConstantArg& c) {
        CHECK(c.num_words == 2u && c.words != nullptr);
        seen_consts.push_back({c.root_parameter, c.dest_word, c.num_words, c.words[0], c.words[1]});
    };
    cb.set_root_cbv = [&](uint32_t p, uint64_t va) { seen_cbvs.emplace_back(p, va); };
    cb.set_root_srv = [&](uint32_t p, uint64_t va) { seen_srvs.emplace_back(p, va); };
    cb.set_root_uav = [&](uint32_t p, uint64_t va) { seen_uavs.emplace_back(p, va); };
    cb.draw_indexed = [&](const iva::DrawIndexedArgs& d) { seen_draws.push_back(d); };

    iva::ParseRequest req{};
    req.args = sig_args;
    req.work_kind = bridge::IndirectKind::DrawIndexed;
    req.byte_stride = kStride;
    req.max_count = 10u;  // clamped to count_mem (3)
    req.args_cpu_va = kArgBase;
    req.args_buffer_size = arg_mem.size();
    req.args_offset = 0u;
    req.has_count_buffer = true;
    req.count_cpu_va = kCountBase;
    req.count_buffer_size = sizeof(count_mem);
    req.count_offset = 0u;

    const iva::ParseResult res = iva::parse_and_apply(req, cb);
    CHECK(res.ok);
    CHECK(res.commands_read == 3u);
    CHECK(res.commands_issued == 2u);
    CHECK(res.commands_truncated == 0u);
    CHECK(seen_vbs.size() == 2u && seen_ibs.size() == 2u && seen_consts.size() == 2u);
    CHECK(seen_cbvs.size() == 2u && seen_srvs.size() == 2u && seen_uavs.size() == 2u && seen_draws.size() == 2u);

    if (seen_draws.size() == 2u) {
        CHECK(seen_vbs[0].slot == 2u && seen_vbs[0].buffer_location == 0x10000 && seen_vbs[0].stride_in_bytes == 32u);
        CHECK(seen_vbs[1].slot == 2u && seen_vbs[1].buffer_location == 0x12000 && seen_vbs[1].stride_in_bytes == 16u);
        CHECK(seen_ibs[0].buffer_location == 0x20000 && seen_ibs[0].format == 57u);
        CHECK(seen_ibs[1].buffer_location == 0x22000 && seen_ibs[1].format == 42u);
        CHECK(seen_consts[0][0] == 0u && seen_consts[0][1] == 1u && seen_consts[0][3] == 0xAAAA1111u &&
              seen_consts[0][4] == 0xBBBB2222u);
        CHECK(seen_consts[1][3] == 0xCCCC3333u && seen_consts[1][4] == 0xDDDD4444u);
        CHECK(seen_cbvs[0] == std::make_pair(1u, 0x30000ull) && seen_cbvs[1] == std::make_pair(1u, 0x32000ull));
        CHECK(seen_srvs[0] == std::make_pair(2u, 0x40000ull) && seen_srvs[1] == std::make_pair(2u, 0x42000ull));
        CHECK(seen_uavs[0] == std::make_pair(3u, 0x50000ull) && seen_uavs[1] == std::make_pair(3u, 0x52000ull));
        CHECK(seen_draws[0].index_count_per_instance == 36u && seen_draws[0].instance_count == 2u &&
              seen_draws[0].base_vertex_location == -4 && seen_draws[0].start_instance_location == 1u);
        CHECK(seen_draws[1].index_count_per_instance == 18u && seen_draws[1].instance_count == 1u &&
              seen_draws[1].start_index_location == 6u && seen_draws[1].base_vertex_location == 10);
    }

    // Buffer truncation: request 3 commands from a buffer that only fits 1.
    req.has_count_buffer = false;
    req.max_count = 3u;
    req.args_buffer_size = kStride;
    seen_draws.clear();
    const iva::ParseResult trunc_res = iva::parse_and_apply(req, cb);
    CHECK(trunc_res.ok && trunc_res.commands_read == 1u && trunc_res.commands_issued == 1u &&
          trunc_res.commands_truncated == 2u && seen_draws.size() == 1u);
}

// 4. R3 Path B (end-to-end CommandList::ExecuteIndirect): CPU-visible argument buffer with
//    VB + IB + Root CBV + Root SRV + Root Constants + DrawIndexed executes both commands, while
//    GPU-written and DEFAULT-heap argument buffers preserve the existing skip path.
void test_execute_indirect_cpu_view_args_e2e() {
    GuestHarness h;

    const std::array<uint8_t, 16> vs_bytes = {'V', 'S', 0x01, 0x02, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> ps_bytes = {'P', 'S', 0x03, 0x04, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const uint64_t vs_va = h.put_bytes(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_va = h.put_bytes(ps_bytes.data(), ps_bytes.size());
    const uint64_t vs_id = dg::shader_identity(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_id = dg::shader_identity(ps_bytes.data(), ps_bytes.size());

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(vs_id, gpu::PackStage::Vertex);
    pack->emplace(ps_id, gpu::PackStage::Fragment);

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    opts.shader_pack = pack;
    const uint64_t dev_va = h.create_device(opts);
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    // Root signature: param 0 = 2 root constants (b0), param 1 = root CBV (b1), param 2 = root SRV (t0).
    d3d::RootSignatureDesc rsd{};
    {
        d3d::RootParameterDesc p0{};
        p0.parameter_type = d3d::RootParameterType::Constants32Bit;
        p0.shader_register = 0;
        p0.num_32bit_values = 2;
        d3d::RootParameterDesc p1{};
        p1.parameter_type = d3d::RootParameterType::Cbv;
        p1.shader_register = 1;
        d3d::RootParameterDesc p2{};
        p2.parameter_type = d3d::RootParameterType::Srv;
        p2.shader_register = 0;
        rsd.parameters = {p0, p1, p2};
    }
    auto rs_obj = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(rsd, rs_obj.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature), dg::device_ref(dev),
                                                    std::move(rs_obj));
    CHECK(rs);

    // Register matching layout for {vs_id, ps_id} with buffer bindings (b0 root constants, b1 root CBV, t0 root SRV).
    bridge::PipelineLayoutDesc pl{};
    pl.groups.resize(1);
    auto add_buf_binding = [&](uint32_t binding, d3d::DescriptorRangeType rc, uint32_t reg, bool root_const,
                               GpuBufferBindingType btype) {
        bridge::LayoutBinding b{};
        b.entry.binding = binding;
        b.entry.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(btype);
        b.join.binding = binding;
        b.join.register_class = rc;
        b.join.shader_register = reg;
        b.join.root_constants = root_const;
        pl.groups[0].bindings.push_back(b);
    };
    add_buf_binding(0, d3d::DescriptorRangeType::Cbv, 0, true, GpuBufferBindingType::Uniform);
    add_buf_binding(1, d3d::DescriptorRangeType::Cbv, 1, false, GpuBufferBindingType::Uniform);
    add_buf_binding(2, d3d::DescriptorRangeType::Srv, 0, false, GpuBufferBindingType::ReadOnlyStorage);
    dev->state_bridge().register_pipeline_layout(vs_id, ps_id, pl);

    // Create resolved Graphics PSO (slot 10: CreateGraphicsPipelineState).
    dg::GuestGraphicsPipelineStateDesc gdesc{};
    gdesc.pRootSignature = rs->identity();
    gdesc.VS = {vs_va, vs_bytes.size()};
    gdesc.PS = {ps_va, ps_bytes.size()};
    gdesc.SampleMask = 0xFFFFFFFFu;
    gdesc.PrimitiveTopologyType = 3;  // Triangle
    gdesc.NumRenderTargets = 1;
    gdesc.RTVFormats[0] = 28;
    gdesc.SampleCount = 1;
    const uint64_t pso_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 10 /* CreateGraphicsPipelineState */,
                      {h.put(gdesc), h.put(dg::IID_ID3D12PipelineState), pso_out})) == 0);
    uint64_t gfx_pso_va = 0;
    CHECK(com::read_guest(pso_out, gfx_pso_va) && gfx_pso_va != 0);
    CHECK(object_of<dg::PipelineState>(gfx_pso_va)->resolved());

    const uint64_t alloc_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 9, {0, h.put(dg::IID_ID3D12CommandAllocator), alloc_out})) == 0);
    uint64_t alloc_va = 0;
    CHECK(com::read_guest(alloc_out, alloc_va));

    const uint64_t list_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList), list_out})) == 0);
    uint64_t list_va = 0;
    CHECK(com::read_guest(list_out, list_va));
    auto* cl = object_of<dg::CommandList>(list_va);

    // RTV + VB + IB + CBV + SRV buffers.
    const uint64_t rt_va = h.create_rt(dev_va, 64, 64);
    d3d::DescriptorHeapDesc rtv_hd{};
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 1;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(dev->heaps().create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok);
    CHECK(dev->heaps().create_render_target_view(object_of<dg::Resource>(rt_va)->id(), nullptr, rtv_heap->cpu_handle(0)) ==
          d3d::Status::Ok);
    const uint64_t rtv0 = rtv_heap->cpu_handle(0).ptr;

    const uint64_t vb_buf = h.create_buffer(dev_va, dg::HeapType::Upload, 1024);
    const uint64_t ib_buf = h.create_buffer(dev_va, dg::HeapType::Upload, 512);
    const uint64_t cbv_buf = h.create_buffer(dev_va, dg::HeapType::Upload, 1024);
    const uint64_t srv_buf = h.create_buffer(dev_va, dg::HeapType::Upload, 1024);
    const uint64_t args_upload = h.create_buffer(dev_va, dg::HeapType::Upload, 512);
    const uint64_t args_default = h.create_buffer(dev_va, dg::HeapType::Default, 512);

    auto* vb_res = object_of<dg::Resource>(vb_buf);
    auto* ib_res = object_of<dg::Resource>(ib_buf);
    auto* cbv_res = object_of<dg::Resource>(cbv_buf);
    auto* srv_res = object_of<dg::Resource>(srv_buf);
    auto* upload_res = object_of<dg::Resource>(args_upload);

    // Build CommandSignature: VB(0) + IB + Constant(param 0, dest 0, 2 words) + CBV(1) + SRV(2) + DrawIndexed.
    const uint32_t sig_words[6 * 4] = {
        dg::CommandSignature::kIndirectArgVertexBufferView, 0, 0, 0,
        dg::CommandSignature::kIndirectArgIndexBufferView,  0, 0, 0,
        dg::CommandSignature::kIndirectArgConstant,         0, 0, 2,
        dg::CommandSignature::kIndirectArgCbv,              1, 0, 0,
        dg::CommandSignature::kIndirectArgSrv,              2, 0, 0,
        dg::CommandSignature::kIndirectArgDrawIndexed,      0, 0, 0,
    };
    constexpr uint32_t kStride = 80u;  // 16 + 16 + 8 + 8 + 8 + 20 = 76 -> aligned 80
    dg::GuestCommandSignatureDesc csdesc{kStride, 6, h.put_bytes(sig_words, sizeof(sig_words)), 0};
    const uint64_t sig_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 41 /* CreateCommandSignature */,
                      {h.put(csdesc), rs->identity(), h.put(dg::IID_ID3D12CommandSignature), sig_out})) == 0);
    uint64_t sig_va = 0;
    CHECK(com::read_guest(sig_out, sig_va) && sig_va != 0);

    // Populate 2 commands in the CPU-visible upload args buffer.
    auto write_upload_cmd = [&](uint32_t idx, uint64_t vb_off, uint64_t ib_off, uint32_t c0, uint32_t c1,
                                uint64_t cbv_off, uint64_t srv_off, uint32_t index_count) {
        uint8_t rec[kStride] = {};
        dg::GuestVertexBufferView vb{vb_res->gpu_va() + vb_off, 256, 16};
        dg::GuestIndexBufferView ib{ib_res->gpu_va() + ib_off, 128, 57 /* R16_UINT */};
        const uint32_t rc[2] = {c0, c1};
        const uint64_t cbv_va = cbv_res->gpu_va() + cbv_off;
        const uint64_t srv_va = srv_res->gpu_va() + srv_off;
        const uint32_t di[5] = {index_count, 1u, 0u, 0u, 0u};
        std::memcpy(rec + 0, &vb, sizeof(vb));
        std::memcpy(rec + 16, &ib, sizeof(ib));
        std::memcpy(rec + 32, rc, sizeof(rc));
        std::memcpy(rec + 40, &cbv_va, sizeof(cbv_va));
        std::memcpy(rec + 48, &srv_va, sizeof(srv_va));
        std::memcpy(rec + 56, di, sizeof(di));
        CHECK(com::write_guest(upload_res->cpu_address() + uint64_t{idx} * kStride, rec, sizeof(rec)));
    };
    write_upload_cmd(0, 0, 0, 11u, 22u, 0, 0, 6u);
    write_upload_cmd(1, 256, 128, 33u, 44u, 256, 256, 12u);

    h.vcall(list_va, 50 /* OMSetRenderTargets */, {1, h.put_u64(rtv0), 0, 0});
    h.vcall(list_va, 20 /* IASetPrimitiveTopology */, {4 /* TriangleList */});
    h.vcall(list_va, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list_va, 25 /* SetPipelineState */, {gfx_pso_va});

    // Execute with CPU-visible upload buffer -> expands & emits 2 DrawIndexed packets!
    const size_t mark = cl->encoder().size();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {sig_va, 2, args_upload, 0, 0, 0});
    const auto ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), mark);
    CHECK(count_op(ps, GpuOpcode::DrawIndexed) == 2);
    CHECK(count_op(ps, GpuOpcode::SetVertexBuffer) >= 2);
    CHECK(count_op(ps, GpuOpcode::SetIndexBuffer) >= 2);
    CHECK(dev->counter(xb::Counter::IndirectExecuted) == 1);
    CHECK(dev->counter(xb::Counter::IndirectConstantExecuted) == 1);
    CHECK(dev->counter(xb::Counter::IndirectVertexIndexArgsSkipped) == 0);
    CHECK(dev->counter(xb::Counter::IndirectRootViewArgsSkipped) == 0);

    // Verify exact index counts in the 2 emitted DrawIndexed packets.
    std::vector<uint32_t> emitted_indices;
    for (const Packet& p : ps) {
        if (p.opcode == GpuOpcode::DrawIndexed) {
            emitted_indices.push_back(pod<GpuDrawIndexedPayload>(p).index_count);
        }
    }
    CHECK(emitted_indices.size() == 2 && emitted_indices[0] == 6u && emitted_indices[1] == 12u);

    // Same signature with DEFAULT heap (non-CPU-visible) -> preserves existing skip path!
    h.vcall(list_va, 61 /* ExecuteIndirect */, {sig_va, 2, args_default, 0, 0, 0});
    CHECK(dev->counter(xb::Counter::IndirectVertexIndexArgsSkipped) == 1);

    // Same signature with upload buffer marked gpu_written() -> preserves existing skip path!
    upload_res->mark_gpu_written();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {sig_va, 2, args_upload, 0, 0, 0});
    CHECK(dev->counter(xb::Counter::IndirectVertexIndexArgsSkipped) == 2);
}

// 5. R9 Task 8b: Per-CommandList depth-bounds / shading-rate state without global mutex/map.
void test_per_command_list_depth_bounds_and_vrs() {
    GuestHarness h;
    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    const uint64_t dev_va = h.create_device(opts);

    const uint64_t alloc_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 9, {0, h.put(dg::IID_ID3D12CommandAllocator), alloc_out})) == 0);
    uint64_t alloc_va = 0;
    CHECK(com::read_guest(alloc_out, alloc_va));

    auto make_list = [&]() {
        const uint64_t out = h.put_u64(0);
        CHECK(static_cast<int32_t>(
                  h.vcall(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList), out})) == 0);
        uint64_t va = 0;
        CHECK(com::read_guest(out, va) && va != 0);
        return va;
    };
    const uint64_t list_a = make_list();
    const uint64_t list_b = make_list();
    const uint64_t rt = h.create_rt(dev_va, 16, 16);

    xb::clear_command_list_xbox_state();
    h.vcall_f32(list_a, 70 /* OMSetDepthBounds */, 0.1f, 0.9f);
    h.vcall_f32(list_b, 70 /* OMSetDepthBounds */, 0.25f, 0.75f);
    const uint32_t comb[2] = {1u, 2u};
    h.vcall(list_a, 126 /* RSSetShadingRate */, {0x5u, h.put_bytes(comb, sizeof(comb))});
    h.vcall(list_b, 127 /* RSSetShadingRateImage */, {rt});

    xb::DepthBoundsState db_a{}, db_b{};
    CHECK(xb::lookup_command_list_depth_bounds(list_a, &db_a) && db_a.set && db_a.min_depth == 0.1f &&
          db_a.max_depth == 0.9f);
    CHECK(xb::lookup_command_list_depth_bounds(list_b, &db_b) && db_b.set && db_b.min_depth == 0.25f &&
          db_b.max_depth == 0.75f);

    xb::ShadingRateState vrs_a{}, vrs_b{};
    CHECK(xb::lookup_command_list_shading_rate(list_a, &vrs_a) && vrs_a.rate_set && !vrs_a.image_set &&
          vrs_a.base_rate == 0x5u && vrs_a.combiners[0] == 1u && vrs_a.combiners[1] == 2u);
    CHECK(xb::lookup_command_list_shading_rate(list_b, &vrs_b) && !vrs_b.rate_set && vrs_b.image_set &&
          vrs_b.image_va == rt);

    // Epoch clear invalidates both lists in O(1); subsequent write on list_a starts clean.
    xb::clear_command_list_xbox_state();
    CHECK(!xb::lookup_command_list_depth_bounds(list_a, &db_a));
    CHECK(!xb::lookup_command_list_depth_bounds(list_b, &db_b));
    CHECK(!xb::lookup_command_list_shading_rate(list_a, &vrs_a));
    CHECK(!xb::lookup_command_list_shading_rate(list_b, &vrs_b));

    h.vcall(list_a, 127 /* RSSetShadingRateImage */, {rt});
    vrs_a = {};
    CHECK(xb::lookup_command_list_shading_rate(list_a, &vrs_a) && !vrs_a.rate_set && vrs_a.image_set &&
          vrs_a.image_va == rt);
}

// 6. Wave 8 Track 3: Lossless indexed RectList expansion (unit math + direct DrawIndexedInstanced +
//    GPU-indirect ExecuteIndirect(DrawIndexed) with per-vertex input layout).
void test_indexed_rect_list_expansion_unit_and_e2e() {
    // 6a. Unit test: rect_list::expand_indexed_rects (uint16 + base_vertex + implied corner v3 = v0 + v2 - v1).
    struct Vert { float x, y, z, u, v; };
    const Vert src_verts[4] = {
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f},  // idx 0 (unused due to base_vertex = 1)
        {1.0f, 2.0f, 0.5f, 0.0f, 0.0f},  // v0 = idx 1
        {5.0f, 2.0f, 0.5f, 1.0f, 0.0f},  // v1 = idx 2
        {5.0f, 6.0f, 0.5f, 1.0f, 1.0f},  // v2 = idx 3 -> implied v3 = (1, 6, 0.5, 0, 1)
    };
    const uint16_t indices[3] = {0u, 1u, 2u};  // + base_vertex 1 => verts 1, 2, 3
    const std::vector<std::pair<uint32_t, uint32_t>> elems = {{0u, 6u /* R32G32B32_FLOAT */}, {12u, 16u /* R32G32_FLOAT */}};
    std::vector<uint8_t> out_bytes, v3_heap;
    gpu::rect_list::expand_indexed_rects(
        reinterpret_cast<const uint8_t*>(indices), 2u,
        reinterpret_cast<const uint8_t*>(src_verts), sizeof(src_verts), /*base_vertex=*/1,
        /*rects=*/1u, sizeof(Vert), elems, &out_bytes, &v3_heap);
    CHECK(out_bytes.size() == 6u * sizeof(Vert));
    Vert expanded[6]{};
    std::memcpy(expanded, out_bytes.data(), sizeof(expanded));
    // Expected triangles: (v0, v1, v2) and (v2, v3, v0).
    CHECK(expanded[0].x == 1.0f && expanded[0].y == 2.0f);
    CHECK(expanded[1].x == 5.0f && expanded[1].y == 2.0f);
    CHECK(expanded[2].x == 5.0f && expanded[2].y == 6.0f);
    CHECK(expanded[3].x == 5.0f && expanded[3].y == 6.0f);
    CHECK(expanded[4].x == 1.0f && expanded[4].y == 6.0f && expanded[4].u == 0.0f && expanded[4].v == 1.0f);
    CHECK(expanded[5].x == 1.0f && expanded[5].y == 2.0f);

    // 6b. End-to-end: ExecuteIndirect(DrawIndexed) & DrawIndexedInstanced on kTopologyRectList (17)
    //     with per-vertex input layout -> expands cleanly instead of skipping RectListPerVertex.
    GuestHarness h;
    const std::array<uint8_t, 16> vs_bytes = {'R', 'L', 'V', 'S', 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> ps_bytes = {'R', 'L', 'P', 'S', 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const uint64_t vs_va = h.put_bytes(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_va = h.put_bytes(ps_bytes.data(), ps_bytes.size());
    const uint64_t vs_id = dg::shader_identity(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_id = dg::shader_identity(ps_bytes.data(), ps_bytes.size());

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(vs_id, gpu::PackStage::Vertex);
    pack->emplace(ps_id, gpu::PackStage::Fragment);

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    opts.shader_pack = pack;
    const uint64_t dev_va = h.create_device(opts);
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    d3d::RootSignatureDesc rsd{};
    auto rs_obj = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(rsd, rs_obj.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature), dg::device_ref(dev),
                                                    std::move(rs_obj));
    bridge::PipelineLayoutDesc pl{};
    dev->state_bridge().register_pipeline_layout(vs_id, ps_id, pl);

    const uint64_t pos_str = h.put_bytes("POSITION\0", 9);
    const uint64_t uv_str = h.put_bytes("TEXCOORD\0", 9);
    const dg::GuestInputElementDesc iels[2] = {
        {pos_str, 0, 6 /* R32G32B32_FLOAT */, 0, 0, 0 /* PerVertex */, 0},
        {uv_str, 0, 16 /* R32G32_FLOAT */, 0, 12, 0 /* PerVertex */, 0},
    };
    dg::GuestGraphicsPipelineStateDesc gdesc{};
    gdesc.pRootSignature = rs->identity();
    gdesc.VS = {vs_va, vs_bytes.size()};
    gdesc.PS = {ps_va, ps_bytes.size()};
    gdesc.SampleMask = 0xFFFFFFFFu;
    gdesc.InputLayout.pInputElementDescs = h.put_bytes(iels, sizeof(iels));
    gdesc.InputLayout.NumElements = 2;
    gdesc.PrimitiveTopologyType = 3;  // Triangle
    gdesc.NumRenderTargets = 1;
    gdesc.RTVFormats[0] = 28;
    gdesc.SampleCount = 1;
    const uint64_t pso_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 10, {h.put(gdesc), h.put(dg::IID_ID3D12PipelineState), pso_out})) == 0);
    uint64_t pso_va = 0;
    CHECK(com::read_guest(pso_out, pso_va) && pso_va != 0 && object_of<dg::PipelineState>(pso_va)->resolved());

    const uint64_t alloc_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 9, {0, h.put(dg::IID_ID3D12CommandAllocator), alloc_out})) == 0);
    uint64_t alloc_va = 0;
    CHECK(com::read_guest(alloc_out, alloc_va));
    const uint64_t list_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList), list_out})) == 0);
    uint64_t list_va = 0;
    CHECK(com::read_guest(list_out, list_va));
    auto* cl = object_of<dg::CommandList>(list_va);

    const uint64_t rt_va = h.create_rt(dev_va, 64, 64);
    d3d::DescriptorHeapDesc rtv_hd{};
    rtv_hd.type = d3d::DescriptorHeapType::Rtv;
    rtv_hd.num_descriptors = 1;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(dev->heaps().create_heap(rtv_hd, &rtv_heap) == d3d::Status::Ok);
    CHECK(dev->heaps().create_render_target_view(object_of<dg::Resource>(rt_va)->id(), nullptr, rtv_heap->cpu_handle(0)) ==
          d3d::Status::Ok);

    const uint64_t vb_va = h.create_buffer(dev_va, dg::HeapType::Upload, sizeof(src_verts));
    const uint64_t ib_va = h.create_buffer(dev_va, dg::HeapType::Upload, sizeof(indices));
    const uint64_t args_va = h.create_buffer(dev_va, dg::HeapType::Default, 64);
    auto* vb_res = object_of<dg::Resource>(vb_va);
    auto* ib_res = object_of<dg::Resource>(ib_va);
    const uint16_t raw_ib[3] = {1u, 2u, 3u};
    CHECK(com::write_guest(vb_res->cpu_address(), src_verts, sizeof(src_verts)));
    CHECK(com::write_guest(ib_res->cpu_address(), raw_ib, sizeof(raw_ib)));

    const uint32_t sig_words[4] = {dg::CommandSignature::kIndirectArgDrawIndexed, 0, 0, 0};
    dg::GuestCommandSignatureDesc csdesc{20u, 1u, h.put_bytes(sig_words, sizeof(sig_words)), 0};
    const uint64_t sig_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(
              h.vcall(dev_va, 41, {h.put(csdesc), 0, h.put(dg::IID_ID3D12CommandSignature), sig_out})) == 0);
    uint64_t sig_va = 0;
    CHECK(com::read_guest(sig_out, sig_va));

    const dg::GuestVertexBufferView vbv{vb_res->gpu_va(), sizeof(src_verts), sizeof(Vert)};
    const dg::GuestIndexBufferView ibv{ib_res->gpu_va(), sizeof(raw_ib), 57u /* R16_UINT */};
    h.vcall(list_va, 50 /* OMSetRenderTargets */, {1, h.put_u64(rtv_heap->cpu_handle(0).ptr), 0, 0});
    h.vcall(list_va, 20 /* IASetPrimitiveTopology */, {xb::kTopologyRectList});
    h.vcall(list_va, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list_va, 25 /* SetPipelineState */, {pso_va});
    h.vcall(list_va, 48 /* IASetVertexBuffers */, {0, 1, h.put(vbv)});
    h.vcall(list_va, 47 /* IASetIndexBuffer */, {h.put(ibv)});

    // Direct DrawIndexedInstanced on RectList expands to 6-vertex Draw (TriangleList).
    const size_t mark1 = cl->encoder().size();
    h.vcall(list_va, 13 /* DrawIndexedInstanced */, {3, 2, 0, 0, 0});
    const auto p1 = decode_bytes(cl->encoder().data(), cl->encoder().size(), mark1);
    CHECK(count_op(p1, GpuOpcode::Draw) == 1);
    CHECK(dev->counter(xb::Counter::RectListDrawsExpanded) == 1);
    CHECK(dev->counter(xb::Counter::RectListDrawsSkipped) == 0);

    // GPU-written ExecuteIndirect(DrawIndexed) on RectList emits clamp kind 6 + DrawIndirect (0 skips).
    const size_t mark2 = cl->encoder().size();
    h.vcall(list_va, 61 /* ExecuteIndirect */, {sig_va, 1, args_va, 0, 0, 0});
    const auto p2 = decode_bytes(cl->encoder().data(), cl->encoder().size(), mark2);
    CHECK(count_op(p2, GpuOpcode::DrawIndirect) == 1);
    CHECK(count_op(p2, GpuOpcode::DrawIndexedIndirect) == 0);
    CHECK(dev->counter(xb::Counter::RectListDrawsExpanded) == 2);
    CHECK(dev->counter(xb::Counter::IndirectExecuted) == 1);
    CHECK(dev->counter(xb::Counter::IndirectSkipped) == 0);

    // Close + append_submission uploads the expanded 6-vertex buffer containing implied corner v3.
    CHECK(static_cast<int32_t>(h.vcall(list_va, 9 /* Close */, {})) == 0);
    gpu::CommandEncoder sub;
    cl->append_submission(sub, nullptr);
    const auto sub_pkts = decode_bytes(sub.data(), sub.size(), 0);
    bool saw_expanded_v3 = false;
    for (const Packet& pkt : sub_pkts) {
        if (pkt.opcode == GpuOpcode::WriteBuffer &&
            pkt.payload.size() == sizeof(GpuWriteBufferPayload) + 6u * sizeof(Vert)) {
            Vert uploaded[6]{};
            std::memcpy(uploaded, pkt.payload.data() + sizeof(GpuWriteBufferPayload), sizeof(uploaded));
            if (uploaded[4].x == 1.0f && uploaded[4].y == 6.0f && uploaded[4].u == 0.0f && uploaded[4].v == 1.0f) {
                saw_expanded_v3 = true;
            }
        }
    }
    CHECK(saw_expanded_v3);
}

// 7. Wave 8 Track 3: Wide storage adaptive 8 MiB->10 MiB dense coalescing & multi-tier eviction.
void test_wide_storage_coalescing_and_eviction() {
    struct FakeKey {
        uint64_t va = 0, size = 0;
        bool dedicated = true;
        bool operator<(const FakeKey& o) const noexcept {
            if (va != o.va) return va < o.va;
            if (size != o.size) return size < o.size;
            return dedicated < o.dedicated;
        }
    };
    struct FakeNode { uint64_t last_used_present = 0; };
    struct FakeEntry {
        uint64_t va = 0, size = 0, slot_capacity = 0;
        FakeNode lru_node{};
    };
    namespace ws = gpu::wide_storage;
    std::map<FakeKey, FakeEntry> map;
    std::vector<FakeKey> keys;
    constexpr uint64_t k2M = uint64_t{2u} << 20;
    constexpr uint64_t k4M = uint64_t{4u} << 20;
    constexpr uint64_t k8M = uint64_t{8u} << 20;
    constexpr uint64_t k10M = uint64_t{10u} << 20;

    auto add = [&](uint64_t va, uint64_t sz, uint64_t used_present) {
        FakeKey k{va, sz, true};
        map[k] = FakeEntry{va, sz, sz, FakeNode{used_present}};
        keys.push_back(k);
    };

    // Sparse first hit in [0x10000000, +8 MiB) stays 4 MiB.
    const uint64_t base = 0x10000000ull;
    const auto t0 = ws::choose_wide_target(map, keys, base + k2M, k4M);
    CHECK(!t0.coalesced && t0.va == base + k2M && t0.size == k4M);
    add(base + k2M, k4M, 10u);

    // Second hit in the same 8 MiB block promotes to 10 MiB [base, base + 10 MiB).
    const auto t1 = ws::choose_wide_target(map, keys, base + 2u * k2M, k4M);
    CHECK(t1.coalesced && t1.va == base && t1.size == k10M);
    const auto ev_retire = ws::plan_wide_eviction(map, keys, t1.va, t1.size, k10M, 10u, 3u, uint64_t{64u} << 20);
    CHECK(ev_retire.allowed && ev_retire.retire_subhomes.size() == 1u && ev_retire.evict_victims.empty());

    // Budget full of prior-frame homes (used = present - 1 < present, NOT >= 3 presents old):
    // Tier 3 defer-destroys oldest prior-frame homes instead of refusing!
    map.clear();
    keys.clear();
    add(base + 0u * k8M, k10M, 9u);   // prior frame (present=10, age=1)
    add(base + 1u * k8M, k10M, 10u);  // current frame (protected!)
    const auto ev_t3 = ws::plan_wide_eviction(map, keys, base + 2u * k8M, k4M, k4M, 10u, 3u, 2u * k10M);
    CHECK(ev_t3.allowed && ev_t3.reuse_victim == map.end() && ev_t3.evict_victims.size() == 1u &&
          ev_t3.evict_victims[0]->first.va == base);

    // Budget full of ONLY current-frame homes -> still refuses safely (no same-frame thrash).
    map[FakeKey{base, k10M, true}].lru_node.last_used_present = 10u;
    const auto ev_refuse = ws::plan_wide_eviction(map, keys, base + 2u * k8M, k4M, k4M, 10u, 3u, 2u * k10M);
    CHECK(!ev_refuse.allowed);

    // End-to-end Device::relocate_storage_buffer: two adjacent 2 MiB-aligned 4 MiB windows coalesce
    // into one 10 MiB home, returning exact sub-offsets 0 and 2 MiB on the same buffer id!
    GuestHarness h;
    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    const uint64_t dev_va = h.create_device(opts);
    auto* dev = object_of<dg::Device>(dev_va);
    const uint64_t arena = com::guest_memory().virtual_alloc(0, uint64_t{24u} << 20, os::kMemReserve | os::kMemCommit,
                                                             os::PageProtect::ReadWrite);
    CHECK(arena != 0);
    const uint64_t blk = (arena + k8M - 1u) & ~(k8M - 1u);
    CHECK(blk + k10M <= arena + (uint64_t{24u} << 20));
    uint32_t b0 = 0, b1 = 0, b2 = 0;
    uint64_t o0 = 0, o1 = 0, o2 = 0;
    CHECK(dev->relocate_storage_buffer(blk, k4M, &b0, &o0, false));
    CHECK(b0 != 0 && o0 == 0u);
    CHECK(dev->relocate_storage_buffer(blk + k2M, k4M, &b1, &o1, false));
    CHECK(b1 != 0 && b1 != b0 && o1 == k2M);  // promoted to coalesced 10 MiB home at sub-offset 2 MiB
    // Third slot [blk + 4 MiB, blk + 8 MiB) hits the coalesced 10 MiB home directly!
    CHECK(dev->relocate_storage_buffer(blk + 2u * k2M, k4M, &b2, &o2, false));
    CHECK(b2 == b1 && o2 == 2u * k2M);
    // Re-querying slot 0 also hits the coalesced 10 MiB home at offset 0!
    CHECK(dev->relocate_storage_buffer(blk, k4M, &b0, &o0, false));
    CHECK(b0 == b1 && o0 == 0u);
    com::guest_memory().release(arena);
}

}  // namespace

int main() {
    test_xbox105_last_pso_was_compute_routing();
    test_slot70_raytracing_acceleration_structure();
    test_indirect_view_args_parser_unit();
    test_execute_indirect_cpu_view_args_e2e();
    test_per_command_list_depth_bounds_and_vrs();
    test_indexed_rect_list_expansion_unit_and_e2e();
    test_wide_storage_coalescing_and_eviction();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_xbox105_and_indirect_view_args: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xbox105_and_indirect_view_args: OK\n");
    return 0;
}

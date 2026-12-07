#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
#include "gpu/mesh_interstage_remap.h"
#include "gpu/shader_pack_index.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_mesh_remap_and_slot129.cpp:%d]: %s\n", line, expr);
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
namespace os = playgta6::os;
namespace xb = playgta6::gpu::d3d12_guest::xbox;

// =====================================================================================================
// Part 1: R21 P2 #9 — build_mesh_interstage_remap missing-semantic & ms_count==0 padding tests
// =====================================================================================================

void test_remap_missing_semantic_below_attr_count() {
    // MS exports sem=1 at loc=0 and sem=2 at loc=1 (attr_count=2).
    // PS reads sem=1 at loc=0 and sem=99 (NOT exported by MS) at loc=1.
    // Previously, loc=1 stayed identity (slot[1] = 1), silently feeding MS sem=2 into PS sem=99!
    const xb::FssmStageParam ms_p[2] = {{1, 0}, {2, 1}};
    const xb::FssmStageParam ps_p[2] = {{1, 0}, {99, 1}};

    bridge::MeshInterstageRemap remap{};
    const bool remapped = bridge::build_mesh_interstage_remap(ms_p, 2, ps_p, 2, 2u, &remap);
    CHECK(remapped);
    CHECK(remap.count == 2);
    CHECK(remap.slot[0] == 0);
    CHECK(remap.slot[1] == bridge::MeshInterstageRemap::kMissing);

    const bridge::MeshOutputLayout layout{64, 64, 12};  // pos + 2 attributes
    CHECK(bridge::mesh_draw_vertex_identity(layout, &remap) != bridge::mesh_draw_vertex_identity(layout, nullptr));

    const std::string wgsl = bridge::mesh_draw_vertex_wgsl(layout, &remap);
    CHECK(wgsl.find("o.a0 = load4(v + 4u);") != std::string::npos);
    CHECK(wgsl.find("o.a1 = vec4<f32>(0.0, 0.0, 0.0, 1.0);") != std::string::npos);
    CHECK(wgsl.find("o.a1 = load4(") == std::string::npos);
}

void test_remap_all_ps_semantics_missing() {
    const xb::FssmStageParam ms_p[2] = {{10, 0}, {20, 1}};
    const xb::FssmStageParam ps_p[2] = {{30, 0}, {40, 1}};

    bridge::MeshInterstageRemap remap{};
    const bool remapped = bridge::build_mesh_interstage_remap(ms_p, 2, ps_p, 2, 2u, &remap);
    CHECK(remapped);
    CHECK(remap.count == 2);
    CHECK(remap.slot[0] == bridge::MeshInterstageRemap::kMissing);
    CHECK(remap.slot[1] == bridge::MeshInterstageRemap::kMissing);

    const std::string wgsl = bridge::mesh_draw_vertex_wgsl(bridge::MeshOutputLayout{64, 64, 12}, &remap);
    CHECK(wgsl.find("o.a0 = vec4<f32>(0.0, 0.0, 0.0, 1.0);") != std::string::npos);
    CHECK(wgsl.find("o.a1 = vec4<f32>(0.0, 0.0, 0.0, 1.0);") != std::string::npos);
}

void test_remap_ms_location_oob_attr_count() {
    // MS metadata claims sem=2 is at location 5, but layout only has attr_count=2.
    // PS requests sem=2 at loc=0 and sem=1 at loc=1.
    // loc=0 must become kMissing (NOT identity 0!), and loc=1 remaps to 0.
    const xb::FssmStageParam ms_p[2] = {{1, 0}, {2, 5}};
    const xb::FssmStageParam ps_p[2] = {{2, 0}, {1, 1}};

    bridge::MeshInterstageRemap remap{};
    const bool remapped = bridge::build_mesh_interstage_remap(ms_p, 2, ps_p, 2, 2u, &remap);
    CHECK(remapped);
    CHECK(remap.count == 2);
    CHECK(remap.slot[0] == bridge::MeshInterstageRemap::kMissing);
    CHECK(remap.slot[1] == 0);
}

void test_remap_ms_count_zero_padding() {
    // Position-only MS (ms_count == 0, attr_count == 0), PS expects locations 0 and 2.
    const xb::FssmStageParam ps_p[2] = {{3, 0}, {7, 2}};

    bridge::MeshInterstageRemap remap{};
    CHECK(bridge::build_mesh_interstage_remap(nullptr, 0, ps_p, 2, 0u, &remap));
    CHECK(remap.count == 3);
    CHECK(remap.slot[0] == bridge::MeshInterstageRemap::kMissing);
    CHECK(remap.slot[1] == bridge::MeshInterstageRemap::kMissing);
    CHECK(remap.slot[2] == bridge::MeshInterstageRemap::kMissing);

    const bridge::MeshOutputLayout pos_only{64, 64, 4};
    const std::string wgsl = bridge::mesh_draw_vertex_wgsl(pos_only, &remap);
    CHECK(wgsl.find("@location(0) a0: vec4<f32>,") != std::string::npos);
    CHECK(wgsl.find("@location(1) a1: vec4<f32>,") != std::string::npos);
    CHECK(wgsl.find("@location(2) a2: vec4<f32>,") != std::string::npos);
    CHECK(wgsl.find("o.a0 = vec4<f32>(0.0, 0.0, 0.0, 1.0);") != std::string::npos);
    CHECK(wgsl.find("o.a2 = vec4<f32>(0.0, 0.0, 0.0, 1.0);") != std::string::npos);

    // Also works with non-null ms_params pointer and ms_count == 0.
    const xb::FssmStageParam dummy_ms[1] = {{0, 0}};
    bridge::MeshInterstageRemap remap2{};
    CHECK(bridge::build_mesh_interstage_remap(dummy_ms, 0, ps_p, 2, 0u, &remap2));
    CHECK(remap2.count == 3);
    CHECK(remap2.slot[0] == bridge::MeshInterstageRemap::kMissing);
    CHECK(remap2.slot[2] == bridge::MeshInterstageRemap::kMissing);

    // ms_count == 0 with attr_count == 2 and PS requiring loc 3: pads [2..3] while preserving [0..1] identity.
    const xb::FssmStageParam ps_pad[2] = {{3, 0}, {7, 3}};
    bridge::MeshInterstageRemap remap_pad{};
    CHECK(bridge::build_mesh_interstage_remap(nullptr, 0, ps_pad, 2, 2u, &remap_pad));
    CHECK(remap_pad.count == 4);
    CHECK(remap_pad.slot[0] == 0);
    CHECK(remap_pad.slot[1] == 1);
    CHECK(remap_pad.slot[2] == bridge::MeshInterstageRemap::kMissing);
    CHECK(remap_pad.slot[3] == bridge::MeshInterstageRemap::kMissing);

    // ms_count == 0 with attr_count == 2 and PS max loc < attr_count: no padding needed.
    const xb::FssmStageParam ps_fit[2] = {{3, 0}, {7, 1}};
    bridge::MeshInterstageRemap remap_fit{};
    CHECK(!bridge::build_mesh_interstage_remap(nullptr, 0, ps_fit, 2, 2u, &remap_fit));
}

void test_remap_identity_and_guards() {
    const xb::FssmStageParam ms_p[2] = {{1, 0}, {2, 1}};
    const xb::FssmStageParam ps_id[2] = {{1, 0}, {2, 1}};
    bridge::MeshInterstageRemap remap{};

    // Exact identity returns false.
    CHECK(!bridge::build_mesh_interstage_remap(ms_p, 2, ps_id, 2, 2u, &remap));

    // Null / empty guards.
    CHECK(!bridge::build_mesh_interstage_remap(ms_p, 2, ps_id, 2, 2u, nullptr));
    CHECK(!bridge::build_mesh_interstage_remap(ms_p, 2, nullptr, 2, 2u, &remap));
    CHECK(!bridge::build_mesh_interstage_remap(ms_p, 2, ps_id, 0, 2u, &remap));
    CHECK(!bridge::build_mesh_interstage_remap(nullptr, 2, ps_id, 2, 2u, &remap));

    // PS locations >= kMaxMeshAttributes are safely ignored.
    const xb::FssmStageParam ps_oob[1] = {{5, 20}};
    CHECK(!bridge::build_mesh_interstage_remap(nullptr, 0, ps_oob, 1, 0u, &remap));

    // Boundary location kMaxMeshAttributes - 1 (14) pads cleanly to 15.
    const xb::FssmStageParam ps_edge[2] = {{5, 14}, {6, 20}};
    CHECK(bridge::build_mesh_interstage_remap(nullptr, 0, ps_edge, 2, 0u, &remap));
    CHECK(remap.count == bridge::kMaxMeshAttributes);
    CHECK(remap.slot[14] == bridge::MeshInterstageRemap::kMissing);
}

// =====================================================================================================
// Part 2: R21 P1 #8 — Direct ID3D12GraphicsCommandList6::DispatchMesh (Xbox Slot 129)
// =====================================================================================================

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

constexpr uint64_t kVCall = 0x140040000ull;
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

void test_slot129_direct_dispatch_mesh() {
    constexpr uint32_t kSlotDispatchMesh = 129;
    constexpr uint32_t kMaxPrimitives = 64;

    GuestHarness h;

    const std::array<uint8_t, 16> ms_bytes = {'M', 'S', 0x51, 0x29, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> vs_bytes = {'V', 'S', 0x51, 0x29, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> ps_bytes = {'P', 'S', 0x51, 0x29, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> bad_ms_bytes = {'B', 'M', 0x99, 0x88, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    const uint64_t ms_va = h.put_bytes(ms_bytes.data(), ms_bytes.size());
    const uint64_t vs_va = h.put_bytes(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_va = h.put_bytes(ps_bytes.data(), ps_bytes.size());
    const uint64_t bad_ms_va = h.put_bytes(bad_ms_bytes.data(), bad_ms_bytes.size());

    const uint64_t ms_id = dg::shader_identity(ms_bytes.data(), ms_bytes.size());
    const uint64_t vs_id = dg::shader_identity(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_id = dg::shader_identity(ps_bytes.data(), ps_bytes.size());
    const uint64_t ms_key = bridge::mesh_compute_pack_key(ms_id);

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(ms_key, gpu::PackStage::Compute);
    pack->emplace(vs_id, gpu::PackStage::Vertex);
    pack->emplace(ps_id, gpu::PackStage::Fragment);
    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    gpu::StageReflection mr{};
    mr.has_mesh_output = true;
    mr.mesh_output = bridge::MeshOutputLayout{64, kMaxPrimitives, 8};
    refl->emplace(ms_key, mr);
    refl->emplace(vs_id, gpu::StageReflection{});
    refl->emplace(ps_id, gpu::StageReflection{});

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    const uint64_t dev_va = h.create_device(opts);
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    // Root signature.
    auto rs_obj = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, rs_obj.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature), dg::device_ref(dev),
                                                    std::move(rs_obj));
    CHECK(rs);

    // 1) Resolved Mesh PSO.
    dg::GuestGraphicsPipelineStateDesc gdesc{};
    gdesc.pRootSignature = rs->identity();
    gdesc.NumRenderTargets = 1;
    gdesc.RTVFormats[0] = 28;
    gdesc.SampleMask = 0xFFFFFFFFu;
    gdesc.SampleCount = 1;
    gdesc.PrimitiveTopologyType = 3;  // Triangle
    gdesc.PS = {ps_va, ps_bytes.size()};
    const dg::GuestShaderBytecode ms_bc{ms_va, ms_bytes.size()};
    const uint64_t mesh_pso_out = h.put_u64(0);
    CHECK(dev->create_mesh_pso(gdesc, ms_bc, false, dg::IID_ID3D12PipelineState, com::OutPtr{mesh_pso_out}) ==
          dg::kSOk);
    uint64_t mesh_pso_va = 0;
    CHECK(com::read_guest(mesh_pso_out, mesh_pso_va) && mesh_pso_va != 0);
    auto* mesh_pso = object_of<dg::PipelineState>(mesh_pso_va);
    CHECK(mesh_pso != nullptr && mesh_pso->mesh() != nullptr && mesh_pso->resolved());

    // 2) Unresolved placeholder Mesh PSO (MS not in pack).
    const dg::GuestShaderBytecode bad_ms_bc{bad_ms_va, bad_ms_bytes.size()};
    const uint64_t bad_mesh_out = h.put_u64(0);
    CHECK(dev->create_mesh_pso(gdesc, bad_ms_bc, false, dg::IID_ID3D12PipelineState, com::OutPtr{bad_mesh_out}) ==
          dg::kSOk);
    uint64_t bad_mesh_va = 0;
    CHECK(com::read_guest(bad_mesh_out, bad_mesh_va) && bad_mesh_va != 0);
    auto* bad_mesh_pso = object_of<dg::PipelineState>(bad_mesh_va);
    CHECK(bad_mesh_pso != nullptr && !bad_mesh_pso->resolved());

    // 3) Resolved non-mesh VS+PS Graphics PSO.
    dg::GuestGraphicsPipelineStateDesc vs_gdesc = gdesc;
    vs_gdesc.VS = {vs_va, vs_bytes.size()};
    const uint64_t vs_pso_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 10 /* CreateGraphicsPipelineState */,
                                       {h.put(vs_gdesc), h.put(dg::IID_ID3D12PipelineState), vs_pso_out})) == 0);
    uint64_t vs_pso_va = 0;
    CHECK(com::read_guest(vs_pso_out, vs_pso_va) && vs_pso_va != 0);
    auto* vs_pso = object_of<dg::PipelineState>(vs_pso_va);
    CHECK(vs_pso != nullptr && vs_pso->mesh() == nullptr && vs_pso->resolved());

    // Allocator + CommandList + RTV.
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

    // QueryInterface for ID3D12GraphicsCommandList6 succeeds and points to the same command list vtable.
    const com::Guid iid_cl6 = com::make_guid("c3827890-e548-4cfa-96cf-5689a9370f80");
    const uint64_t list6_out = h.put_u64(0);
    CHECK(static_cast<int32_t>(h.vcall(list_va, 0 /* QueryInterface */, {h.put(iid_cl6), list6_out})) == 0);
    uint64_t list6_va = 0;
    CHECK(com::read_guest(list6_out, list6_va) && list6_va != 0);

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

    const uint64_t noops_start = dev->counter(xb::Counter::XboxNoOps);

    // Case A: No PSO bound -> skipped draw, 0 packets emitted, NOT logged as XboxNoOps!
    {
        const uint64_t skipped_before = dev->stats().skipped_draws;
        const uint64_t work_mesh_before = dg::work_total(dg::Work::DrawsMeshPipeline);
        const size_t enc_mark = cl->encoder().size();
        h.vcall(list_va, kSlotDispatchMesh, {2, 1, 1});
        CHECK(dev->stats().skipped_draws == skipped_before + 1);
        CHECK(dg::work_total(dg::Work::DrawsMeshPipeline) == work_mesh_before + 1);
        CHECK(cl->bridge_state().stats().mesh_dispatches == 0);
        const auto ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 0);
        CHECK(count_op(ps, GpuOpcode::Draw) == 0);
    }

    // Case B: Non-mesh resolved VS+PS PSO bound -> skipped draw, 0 packets emitted.
    {
        h.vcall(list_va, 25 /* SetPipelineState */, {vs_pso_va});
        const uint64_t skipped_before = dev->stats().skipped_draws;
        const uint64_t work_mesh_before = dg::work_total(dg::Work::DrawsMeshPipeline);
        const size_t enc_mark = cl->encoder().size();
        h.vcall(list_va, kSlotDispatchMesh, {2, 1, 1});
        CHECK(dev->stats().skipped_draws == skipped_before + 1);
        CHECK(dg::work_total(dg::Work::DrawsMeshPipeline) == work_mesh_before + 1);
        CHECK(cl->bridge_state().stats().mesh_dispatches == 0);
        const auto ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 0);
        CHECK(count_op(ps, GpuOpcode::Draw) == 0);
    }

    // Case C: Unresolved placeholder Mesh PSO bound -> skipped draw, 0 packets emitted.
    {
        h.vcall(list_va, 25 /* SetPipelineState */, {bad_mesh_va});
        const uint64_t skipped_before = dev->stats().skipped_draws;
        const uint64_t work_mesh_before = dg::work_total(dg::Work::DrawsMeshPipeline);
        const size_t enc_mark = cl->encoder().size();
        h.vcall(list_va, kSlotDispatchMesh, {4, 1, 1});
        CHECK(dev->stats().skipped_draws == skipped_before + 1);
        CHECK(dg::work_total(dg::Work::DrawsMeshPipeline) == work_mesh_before + 1);
        CHECK(cl->bridge_state().stats().mesh_dispatches == 0);
        const auto ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 0);
        CHECK(count_op(ps, GpuOpcode::Draw) == 0);
    }

    // Case D: Resolved Mesh PSO bound -> direct slot 129 dispatches compute + draw packets!
    {
        h.vcall(list_va, 25 /* SetPipelineState */, {mesh_pso_va});
        const uint64_t issued_before = dg::work_total(dg::Work::DrawsIssued);
        const uint64_t emitted_before = dg::work_total(dg::Work::DrawsEmitted);
        const uint64_t skipped_before = dev->stats().skipped_draws;
        const size_t enc_mark = cl->encoder().size();

        // Invoke through ID3D12GraphicsCommandList6 pointer with (3, 2, 1) groups.
        h.vcall(list6_va, kSlotDispatchMesh, {3, 2, 1});

        CHECK(dev->stats().skipped_draws == skipped_before);
        CHECK(dg::work_total(dg::Work::DrawsIssued) == issued_before + 1);
        CHECK(dg::work_total(dg::Work::DrawsEmitted) == emitted_before + 1);
        CHECK(cl->bridge_state().stats().mesh_dispatches == 1);
        CHECK(cl->bridge_state().stats().dispatches == 1);
        CHECK(cl->bridge_state().stats().draws == 1);

        const auto ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 1);
        CHECK(count_op(ps, GpuOpcode::Draw) == 1);
        for (const Packet& p : ps) {
            if (p.opcode == GpuOpcode::DispatchCompute) {
                const auto d = pod<GpuDispatchComputePayload>(p);
                CHECK(d.workgroup_x == 3 && d.workgroup_y == 2 && d.workgroup_z == 1);
            } else if (p.opcode == GpuOpcode::Draw) {
                const auto d = pod<GpuDrawPayload>(p);
                CHECK(d.vertex_count == 3u * 2u * 1u * kMaxPrimitives * 3u);
                CHECK(d.instance_count == 1u);
                CHECK(d.first_vertex == 0u && d.first_instance == 0u);
            }
        }
    }

    // Case E: Valid zero-group DispatchMesh -> clean no-op (no packets, no skips).
    {
        const uint64_t skipped_before = dev->stats().skipped_draws;
        const uint64_t mesh_skipped_before = cl->bridge_state().stats().mesh_skipped;
        const size_t enc_mark = cl->encoder().size();
        h.vcall(list_va, kSlotDispatchMesh, {0, 2, 1});
        h.vcall(list_va, kSlotDispatchMesh, {3, 0, 1});
        h.vcall(list_va, kSlotDispatchMesh, {3, 2, 0});
        CHECK(dev->stats().skipped_draws == skipped_before);
        CHECK(cl->bridge_state().stats().mesh_skipped == mesh_skipped_before);
        CHECK(cl->bridge_state().stats().mesh_dispatches == 1);
        CHECK(cl->encoder().size() == enc_mark);
    }

    // Case F: Out-of-bounds group dimensions (> kMaxIndirectWorkgroups) -> bridge skip + skipped draw report.
    {
        const uint64_t skipped_before = dev->stats().skipped_draws;
        const uint64_t mesh_skipped_before = cl->bridge_state().stats().mesh_skipped;
        const uint64_t bridge_drop_before = dg::work_total(dg::Work::DrawsDroppedByBridge);
        const size_t enc_mark = cl->encoder().size();
        h.vcall(list_va, kSlotDispatchMesh, {70000, 1, 1});
        h.vcall(list_va, kSlotDispatchMesh, {0, 70000, 1});
        CHECK(dev->stats().skipped_draws == skipped_before + 2);
        CHECK(cl->bridge_state().stats().mesh_skipped == mesh_skipped_before + 2);
        CHECK(dg::work_total(dg::Work::DrawsDroppedByBridge) == bridge_drop_before + 2);
        const auto ps = decode_bytes(cl->encoder().data(), cl->encoder().size(), enc_mark);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 0);
        CHECK(count_op(ps, GpuOpcode::Draw) == 0);
    }

    // Verify slot 129 was NEVER recorded as an Xbox no-op stub!
    CHECK(dev->counter(xb::Counter::XboxNoOps) == noops_start);
    for (const auto& [slot, cnt] : cl->xbox_slot_calls()) {
        CHECK(slot != kSlotDispatchMesh);
    }

    // Case G: Closed command list -> ignored safely.
    CHECK(static_cast<int32_t>(h.vcall(list_va, 9 /* Close */)) == 0);
    {
        const size_t enc_mark = cl->encoder().size();
        const uint64_t mesh_before = cl->bridge_state().stats().mesh_dispatches;
        h.vcall(list_va, kSlotDispatchMesh, {2, 1, 1});
        CHECK(cl->encoder().size() == enc_mark);
        CHECK(cl->bridge_state().stats().mesh_dispatches == mesh_before);
    }

    // Release the extra QueryInterface reference.
    h.vcall(list6_va, 2 /* Release */);
}

}  // namespace

int main() {
    test_remap_missing_semantic_below_attr_count();
    test_remap_all_ps_semantics_missing();
    test_remap_ms_location_oob_attr_count();
    test_remap_ms_count_zero_padding();
    test_remap_identity_and_guards();
    test_slot129_direct_dispatch_mesh();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_mesh_remap_and_slot129: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_mesh_remap_and_slot129: PASS\n");
    return 0;
}

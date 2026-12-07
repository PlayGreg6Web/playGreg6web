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
#include "gpu/descriptor_heap.h"
#include "gpu/drop_table.h"
#include "gpu/indirect_skip_table.h"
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
        std::fprintf(stderr, "FAIL [test_indirect_mesh_telemetry.cpp:%d]: %s\n", line, expr);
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

uint32_t count_opcode_since(const gpu::CommandEncoder& enc, size_t from, GpuOpcode target) {
    uint32_t count = 0;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        off += sizeof(h);
        if (off + h.payload_bytes > enc.size()) break;
        if (static_cast<GpuOpcode>(h.opcode) == target) ++count;
        off += h.payload_bytes;
    }
    CHECK(off == enc.size());
    return count;
}

constexpr uint64_t kVCall = 0x140040000ull;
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
    const uint64_t frame = ((0x20u + (n > 4 ? (n - 4) * 8u : 0u) + 15u) & ~uint64_t{15u}) + 8u;
    s->gpr[GuestReg::Rsp] -= frame;
    const uint64_t rsp = s->gpr[GuestReg::Rsp];
    for (size_t i = 0; i < n; ++i) {
        if (i < 4) s->gpr[kRegs[i]] = t_spec.args[i];
        else CHECK(com::write_guest(rsp + 0x20u + 8u * (i - 4u), t_spec.args[i]));
    }
    uint64_t target = t_spec.target;
    if (target == 0) {
        uint64_t vtable = 0;
        CHECK(com::read_guest(s->gpr[GuestReg::Rcx], vtable) && com::read_guest(vtable + 8ull * t_spec.slot, target));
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

    GuestHarness() {
        guest::reset_guest_runtime();
        com::reset_com_bridge();
        dx::reset_for_tests();
        com::set_guest_memory(&arena);
        CHECK(guest::register_lifted_functions(kFuncs) && guest::create_guest_thread(arena, 512 * 1024, thread));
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
    uint64_t put(const T& v) { return put_bytes(&v, sizeof(T)); }
    uint64_t dcall(uint64_t target, std::initializer_list<uint64_t> args) {
        t_spec = {target, 0, {args.begin(), args.end()}};
        return guest::call_guest(arena, thread.state, kVCall);
    }
    uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = {0, slot, {obj}};
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return guest::call_guest(arena, thread.state, kVCall);
    }
    uint64_t read_ptr(uint64_t out_va) {
        uint64_t p = 0;
        CHECK(com::read_guest(out_va, p) && p != 0);
        return p;
    }
    uint64_t create_device(dg::DeviceOptions opts) {
        opts.defer_gpu_objects = false;
        dx::set_device_options(std::move(opts));
        uint8_t params[0x50] = {};
        const uint32_t ver = 4;
        std::memcpy(params, &ver, sizeof(ver));
        const uint64_t out = put(uint64_t{0});
        CHECK(static_cast<int32_t>(dcall(dx::export_address("D3D12XboxCreateDevice"),
                                         {0, put_bytes(params, sizeof(params)), put(dg::IID_ID3D12Device11), out})) == 0);
        return read_ptr(out);
    }
    com::Ref<dg::RootSignature> create_empty_rs(dg::Device* dev) {
        auto rs_obj = std::make_unique<d3d::RootSignature>();
        CHECK(d3d::RootSignature::build(d3d::RootSignatureDesc{}, rs_obj.get()).ok());
        auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature), dg::device_ref(dev),
                                                        std::move(rs_obj));
        CHECK(rs);
        return rs;
    }
    uint64_t create_committed(uint64_t dev, uint32_t heap_type, const dg::GuestResourceDesc& rd, uint32_t state) {
        dg::GuestHeapProperties hp{};
        hp.Type = heap_type;
        const uint64_t out = put(uint64_t{0});
        CHECK(static_cast<int32_t>(vcall(dev, 27, {put(hp), 0, put(rd), state, 0, put(dg::IID_ID3D12Resource), out})) == 0);
        return read_ptr(out);
    }
    uint64_t create_buffer(uint64_t dev, uint64_t size) {
        dg::GuestResourceDesc rd{};
        rd.Dimension = dg::ResourceDimension::Buffer;
        rd.Width = size;
        rd.Height = rd.DepthOrArraySize = rd.MipLevels = rd.SampleCount = rd.Layout = 1;
        return create_committed(dev, dg::HeapType::Upload, rd, 0x800);
    }
    uint64_t create_rt(uint64_t dev, uint32_t w, uint32_t h) {
        dg::GuestResourceDesc rd{};
        rd.Dimension = dg::ResourceDimension::Texture2D;
        rd.Width = w;
        rd.Height = h;
        rd.DepthOrArraySize = rd.MipLevels = rd.SampleCount = 1;
        rd.Format = 28;
        rd.Flags = dg::ResourceFlags::AllowRenderTarget;
        return create_committed(dev, dg::HeapType::Default, rd, 4);
    }
    uint64_t create_sig(uint64_t dev, uint32_t arg_type, uint32_t stride) {
        const uint32_t arg[4] = {arg_type, 0, 0, 0};
        dg::GuestCommandSignatureDesc desc{stride, 1, put_bytes(arg, sizeof(arg)), 0};
        const uint64_t out = put(uint64_t{0});
        CHECK(static_cast<int32_t>(vcall(dev, 41, {put(desc), 0, put(dg::IID_ID3D12CommandSignature), out})) == 0);
        return read_ptr(out);
    }
    uint64_t create_compute_pso(uint64_t dev, uint64_t rs_va, const void* cs, size_t cs_len) {
        dg::GuestComputePipelineStateDesc desc{};
        desc.pRootSignature = rs_va;
        desc.CS = {put_bytes(cs, cs_len), cs_len};
        const uint64_t out = put(uint64_t{0});
        CHECK(static_cast<int32_t>(vcall(dev, 62, {put(desc), 0, 0, put(dg::IID_ID3D12PipelineState), out})) == 0);
        return read_ptr(out);
    }
    uint64_t create_list(uint64_t dev, uint64_t& alloc_va) {
        const uint64_t aout = put(uint64_t{0}), lout = put(uint64_t{0});
        CHECK(static_cast<int32_t>(vcall(dev, 9, {0, put(dg::IID_ID3D12CommandAllocator), aout})) == 0);
        alloc_va = read_ptr(aout);
        CHECK(static_cast<int32_t>(vcall(dev, 12, {0, 0, alloc_va, 0, put(dg::IID_ID3D12GraphicsCommandList), lout})) == 0);
        return read_ptr(lout);
    }
};

dg::GuestGraphicsPipelineStateDesc base_gfx_desc(uint64_t rs_va) {
    dg::GuestGraphicsPipelineStateDesc d{};
    d.pRootSignature = rs_va;
    d.NumRenderTargets = d.SampleCount = 1;
    d.RTVFormats[0] = 28;
    d.SampleMask = 0xFFFFFFFFu;
    return d;
}

// 1. ExecuteIndirect DispatchMesh / Xbox-105 skip telemetry + WriteValue64 (7, 0)/(7, 1) diagnostics.
void test_indirect_mesh_skip_telemetry_and_write_value_64() {
    GuestHarness h;
    const uint64_t dev_va = h.create_device({});
    auto* dev = object_of<dg::Device>(dev_va);
    auto rs = h.create_empty_rs(dev);
    const std::array<uint8_t, 16> vs_b = {'V', 'S', 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> ps_b = {'P', 'S', 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> cs_b = {'C', 'S', 5, 6, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const uint64_t vs_id = dg::shader_identity(vs_b.data(), vs_b.size());
    const uint64_t cs_id = dg::shader_identity(cs_b.data(), cs_b.size());
    dg::GuestGraphicsPipelineStateDesc gdesc = base_gfx_desc(rs->identity());
    gdesc.VS = {h.put_bytes(vs_b.data(), vs_b.size()), vs_b.size()};
    gdesc.PS = {h.put_bytes(ps_b.data(), ps_b.size()), ps_b.size()};
    const uint64_t gout = h.put(uint64_t{0});
    CHECK(static_cast<int32_t>(h.vcall(dev_va, 10, {h.put(gdesc), h.put(dg::IID_ID3D12PipelineState), gout})) == 0);
    const uint64_t gfx_pso_va = h.read_ptr(gout);
    const uint64_t cs_pso_va = h.create_compute_pso(dev_va, rs->identity(), cs_b.data(), cs_b.size());
    uint64_t alloc_va = 0;
    const uint64_t list_va = h.create_list(dev_va, alloc_va);
    const uint64_t args_buf = h.create_buffer(dev_va, 256);
    const uint64_t count_buf = h.create_buffer(dev_va, 64);
    const uint32_t args_id = object_of<dg::Resource>(args_buf)->id();
    const uint32_t count_id = object_of<dg::Resource>(count_buf)->id();
    CHECK(args_id != 0 && count_id != 0);
    const uint64_t mesh_sig = h.create_sig(dev_va, dg::CommandSignature::kIndirectArgDispatchMesh, 12);
    const uint64_t x105_sig = h.create_sig(dev_va, dg::CommandSignature::kIndirectArgXbox105, 12);
    auto& skips = gpu::indirect_skip_table();
    auto& drops = dg::drop_table();
    skips.reset();
    drops.reset();

    // Null PSO + DispatchMesh -> kind=DispatchMesh, real args/count handles, pipeline_hash=0.
    h.vcall(list_va, 61, {mesh_sig, 2, args_buf, 16, count_buf, 4});
    // Non-mesh graphics PSO + DispatchMesh -> kind=DispatchMesh, real args handle, pipeline_hash=vs_id.
    h.vcall(list_va, 25, {gfx_pso_va});
    h.vcall(list_va, 61, {mesh_sig, 3, args_buf, 32, 0, 0});
    // Unresolved compute PSO + Xbox-105 -> kind=Dispatch, real args/count handles, pipeline_hash=cs_id.
    h.vcall(list_va, 25, {cs_pso_va});
    h.vcall(list_va, 61, {x105_sig, 1, args_buf, 48, count_buf, 8});

    const auto samples = skips.samples();
    CHECK(samples.size() == 3);
    if (samples.size() == 3) {
        CHECK(samples[0].reason == gpu::IndirectSkipReason::MeshNoPipeline &&
              samples[0].kind == gpu::IndirectSkipKind::DispatchMesh &&
              samples[0].args_buffer == args_id && samples[0].count_buffer == count_id &&
              samples[0].args_offset == 16 && samples[0].count_offset == 4 && samples[0].pipeline_hash == 0);
        CHECK(samples[1].reason == gpu::IndirectSkipReason::MeshNoPipeline &&
              samples[1].kind == gpu::IndirectSkipKind::DispatchMesh &&
              samples[1].args_buffer == args_id && samples[1].count_buffer == 0 && samples[1].pipeline_hash == vs_id);
        CHECK(samples[2].reason == gpu::IndirectSkipReason::Type105NoPipeline &&
              samples[2].kind == gpu::IndirectSkipKind::Dispatch &&
              samples[2].args_buffer == args_id && samples[2].count_buffer == count_id && samples[2].pipeline_hash == cs_id);
    }

    char hex_vs[24], hex_cs[24];
    std::snprintf(hex_vs, sizeof(hex_vs), "0x%016llx", static_cast<unsigned long long>(vs_id));
    std::snprintf(hex_cs, sizeof(hex_cs), "0x%016llx", static_cast<unsigned long long>(cs_id));
    const std::string drop_json = drops.by_program_json();
    CHECK(drop_json.find(hex_vs) != std::string::npos && drop_json.find(hex_cs) != std::string::npos);

    // WriteValue64 (Xbox slot 74): (7, 0) and (7, 1) emit zero diagnostics; (7, 2) and (6, 1) still warn.
    const uint64_t cpu_win = com::guest_alloc(4096), gpu_win = 0x00007C1000000000ull;
    dev->register_gpu_alias(gpu_win, cpu_win, 4096);
    auto* cl = object_of<dg::CommandList>(list_va);
    const uint64_t diag0 = cl->diagnostics_count();
    h.vcall(list_va, 74, {gpu_win + 0x00, 7, 0x1111222233334444ull, 0});
    h.vcall(list_va, 74, {gpu_win + 0x08, 7, 0x5555666677778888ull, 1});
    CHECK(cl->diagnostics_count() == diag0 && cl->immediate_write_count() == 2);
    h.vcall(list_va, 74, {gpu_win + 0x10, 7, 0x9999AAAABBBBCCCCull, 2});
    CHECK(cl->diagnostics_count() == diag0 + 1);
    h.vcall(list_va, 74, {gpu_win + 0x18, 6, 0xDDDDEEEEFFFF0000ull, 1});
    CHECK(cl->diagnostics_count() == diag0 + 2 && cl->immediate_write_count() == 4);
    cl->apply_immediate_writes();
    uint64_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    CHECK(com::read_guest(cpu_win + 0x00, v0) && v0 == 0x1111222233334444ull &&
          com::read_guest(cpu_win + 0x08, v1) && v1 == 0x5555666677778888ull &&
          com::read_guest(cpu_win + 0x10, v2) && v2 == 0x9999AAAABBBBCCCCull &&
          com::read_guest(cpu_win + 0x18, v3) && v3 == 0xDDDDEEEEFFFF0000ull);
    skips.reset();
    drops.reset();
}

// 2. SetPipelineState, ClearState, and Reset keep last_pso_was_compute_ synchronized for Xbox-105.
void test_last_pso_was_compute_sync_across_lifecycle() {
    GuestHarness h;
    const std::array<uint8_t, 16> ms_b = {'M', 'S', 0x21, 0x22, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> ps_b = {'P', 'S', 0x23, 0x24, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> cs_b = {'C', 'S', 0x25, 0x26, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const uint64_t ms_key = bridge::mesh_compute_pack_key(dg::shader_identity(ms_b.data(), ms_b.size()));
    const uint64_t ps_id = dg::shader_identity(ps_b.data(), ps_b.size());
    const uint64_t cs_id = dg::shader_identity(cs_b.data(), cs_b.size());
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
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    const uint64_t dev_va = h.create_device(opts);
    auto* dev = object_of<dg::Device>(dev_va);
    auto rs = h.create_empty_rs(dev);
    dg::GuestGraphicsPipelineStateDesc gdesc = base_gfx_desc(rs->identity());
    gdesc.PS = {h.put_bytes(ps_b.data(), ps_b.size()), ps_b.size()};
    const uint64_t mout = h.put(uint64_t{0});
    CHECK(dev->create_mesh_pso(gdesc, {h.put_bytes(ms_b.data(), ms_b.size()), ms_b.size()}, false,
                               dg::IID_ID3D12PipelineState, com::OutPtr{mout}) == dg::kSOk);
    const uint64_t mesh_pso_va = h.read_ptr(mout);
    const uint64_t cs_pso_va = h.create_compute_pso(dev_va, rs->identity(), cs_b.data(), cs_b.size());
    uint64_t alloc_va = 0;
    const uint64_t list_va = h.create_list(dev_va, alloc_va);
    auto* cl = object_of<dg::CommandList>(list_va);
    const uint64_t rt_va = h.create_rt(dev_va, 64, 64);
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(dev->heaps().create_heap({d3d::DescriptorHeapType::Rtv, 1, false}, &rtv_heap) == d3d::Status::Ok &&
          dev->heaps().create_render_target_view(object_of<dg::Resource>(rt_va)->id(), nullptr, rtv_heap->cpu_handle(0)) ==
              d3d::Status::Ok);
    const uint64_t rtv0 = rtv_heap->cpu_handle(0).ptr;
    const uint64_t args_buf = h.create_buffer(dev_va, 256);
    const uint64_t x105_sig = h.create_sig(dev_va, dg::CommandSignature::kIndirectArgXbox105, 12);
    auto check_x105_routes = [&](bool expect_mesh) {
        const size_t mark = cl->encoder().size();
        h.vcall(list_va, 61, {x105_sig, 1, args_buf, 0, 0, 0});
        CHECK(count_opcode_since(cl->encoder(), mark, GpuOpcode::DrawIndirect) == (expect_mesh ? 1u : 0u) &&
              count_opcode_since(cl->encoder(), mark, GpuOpcode::DispatchIndirect) == 1u);
    };

    // Reset(alloc, cs_pso_va) sets last_pso_was_compute_ = true and routes Xbox-105 to compute.
    CHECK(static_cast<int32_t>(h.vcall(list_va, 9)) == 0 &&
          static_cast<int32_t>(h.vcall(list_va, 10, {alloc_va, cs_pso_va})) == 0 && cl->last_pso_was_compute());
    h.vcall(list_va, 33, {rs->identity()});
    check_x105_routes(false);

    // ClearState(nullptr) clears last_pso_was_compute_; ClearState(cs_pso_va) sets it true.
    h.vcall(list_va, 11, {0});
    CHECK(!cl->last_pso_was_compute());
    h.vcall(list_va, 11, {cs_pso_va});
    CHECK(cl->last_pso_was_compute());

    // Direct CommandList::SetPipelineState updates last_pso_was_compute_ on switch and same-PSO rebind.
    h.vcall(list_va, 50, {1, h.put(rtv0), 0, 0});
    h.vcall(list_va, 34, {rs->identity()});
    h.vcall(list_va, 33, {rs->identity()});
    cl->SetPipelineState(dg::InterfaceArg<dg::IPipelineStateHost>::resolve(mesh_pso_va));
    CHECK(!cl->last_pso_was_compute());
    check_x105_routes(true);
    cl->SetPipelineState(dg::InterfaceArg<dg::IPipelineStateHost>::resolve(cs_pso_va));
    CHECK(cl->last_pso_was_compute());
    check_x105_routes(false);
    cl->SetPipelineState(dg::InterfaceArg<dg::IPipelineStateHost>::resolve(mesh_pso_va));
    CHECK(!cl->last_pso_was_compute());
    check_x105_routes(true);

    // Reset(alloc, nullptr) after compute bind clears last_pso_was_compute_ to false.
    cl->SetPipelineState(dg::InterfaceArg<dg::IPipelineStateHost>::resolve(cs_pso_va));
    CHECK(cl->last_pso_was_compute() && static_cast<int32_t>(h.vcall(list_va, 9)) == 0 &&
          static_cast<int32_t>(h.vcall(list_va, 10, {alloc_va, 0})) == 0 && !cl->last_pso_was_compute());
}

}  // namespace

int main() {
    test_indirect_mesh_skip_telemetry_and_write_value_64();
    test_last_pso_was_compute_sync_across_lifecycle();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test_indirect_mesh_telemetry: all checks passed\n");
    return 0;
}

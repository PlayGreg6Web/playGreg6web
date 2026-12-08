// Integration tests for W5-A2 (#2419): CommandList::emit_compute_texture_readbacks() and
// CommandList::issue_readbacks() wired to non-blocking ReadbackGate + ComputeReadbackDedup.
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/compute_texture_readback.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_readback.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/descriptor_heap.h"
#include "gpu/gfx10_detile.h"
#include "gpu/indirect_dispatch_split.h"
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
        std::fprintf(stderr, "FAIL [test_wire_nonblocking_compute_readbacks.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace com = playgta6::guest::com;
namespace cr = playgta6::gpu::compute_readback;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace dx = playgta6::gpu::d3d12_xs_exports;
namespace os = playgta6::os;
namespace pso = playgta6::gpu::pso;

struct Packet { GpuOpcode opcode{}; uint16_t flags = 0; std::vector<uint8_t> payload; };

std::vector<Packet> decode_bytes(const uint8_t* data, size_t size, size_t from) {
    std::vector<Packet> out;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= size) {
        GpuPacketHeader h{};
        std::memcpy(&h, data + off, sizeof(h));
        off += sizeof(h);
        if (off + h.payload_bytes > size) break;
        out.push_back(Packet{static_cast<GpuOpcode>(h.opcode), h.flags,
                             {data + off, data + off + h.payload_bytes}});
        off += h.payload_bytes;
    }
    CHECK(off == size);
    return out;
}

template <typename T>
T pod(const Packet& p) {
    T v{};
    CHECK(p.payload.size() >= sizeof(T));
    if (p.payload.size() >= sizeof(T)) std::memcpy(&v, p.payload.data(), sizeof(T));
    return v;
}

template <typename T>
T* object_of(uint64_t ptr) {
    com::detail::Resolved r;
    return com::detail::lookup_interface(ptr, &r) ? static_cast<T*>(r.object.get()) : nullptr;
}

constexpr uint64_t kVCall = 0x140030000ull;
struct VCallSpec { uint64_t target = 0; uint32_t slot = 0; std::vector<uint64_t> args; };
thread_local VCallSpec t_spec;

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
        cursor = arena.virtual_alloc(0, 1u << 20, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        CHECK(cursor != 0);
    }
    ~GuestHarness() {
        com::reset_com_bridge();
        dx::reset_for_tests();
        guest::destroy_guest_thread(arena, thread);
        com::set_guest_memory(nullptr);
        guest::reset_guest_runtime();
    }
    uint64_t put_bytes(const void* data, size_t n, uint64_t align = 16u) {
        cursor = (cursor + align - 1u) & ~(align - 1u);
        const uint64_t va = cursor;
        cursor += n;
        CHECK(com::write_guest(va, data, n));
        return va;
    }
    template <typename T>
    uint64_t put(const T& v) { return put_bytes(&v, sizeof(T)); }
    uint64_t dcall(uint64_t target, std::initializer_list<uint64_t> args) {
        t_spec = {target, 0, args};
        return guest::call_guest(arena, thread.state, kVCall);
    }
    uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = {0, slot, {obj}};
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return guest::call_guest(arena, thread.state, kVCall);
    }
    uint64_t create_obj(uint64_t dev_va, uint32_t slot, std::initializer_list<uint64_t> args) {
        const uint64_t out = put<uint64_t>(0);
        t_spec = {0, slot, {dev_va}};
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        t_spec.args.push_back(out);
        CHECK(static_cast<int32_t>(guest::call_guest(arena, thread.state, kVCall)) == 0);
        uint64_t obj = 0;
        CHECK(com::read_guest(out, obj) && obj != 0);
        return obj;
    }
};

void report_done_seq(uint64_t done_addr, uint64_t seq) {
    auto* block = reinterpret_cast<dg::ReadbackGate::DoneBlock*>(static_cast<uintptr_t>(done_addr));
    block->consumer_reports_seq.store(1u, std::memory_order_release);
    block->slots[seq & (dg::ReadbackGate::kDoneSeqSlots - 1u)].store(static_cast<uint32_t>(seq), std::memory_order_release);
    block->count.fetch_add(1u, std::memory_order_acq_rel);
}

void test_wire_nonblocking_compute_readbacks_and_dedup() {
    GuestHarness h;
    const std::array<uint8_t, 16> cs_bytes = {'C', 'S', 'R', 'B', 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const uint64_t cs_va = h.put_bytes(cs_bytes.data(), cs_bytes.size());
    const uint64_t cs_id = dg::shader_identity(cs_bytes.data(), cs_bytes.size());

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(cs_id, gpu::PackStage::Compute);
    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    gpu::StageReflection cs_refl{};
    cs_refl.stage = gpu::ReflectedStage::Compute;
    gpu::ReflectedBinding uav_b{};
    uav_b.group = 0;
    uav_b.binding = 0;
    uav_b.kind = gpu::ReflectedBindingKind::StorageTexture;
    uav_b.view_dimension = GpuTextureViewDimension::Dim2D;
    uav_b.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Float);
    uav_b.source = gpu::ReflectedSource::Table;
    uav_b.set_user_sgpr(4);
    uav_b.set_table_byte_offset(0);
    cs_refl.bindings.push_back(uav_b);
    refl->emplace(cs_id, cs_refl);

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    opts.fence_publish_lag = false;
    opts.gpu_readback_hold = true;
    opts.gpu_readback_timeout_ms = 60000;
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    opts.sink = [&h](const uint8_t* bytes, size_t size) { h.captured.insert(h.captured.end(), bytes, bytes + size); };
    dx::set_device_options(std::move(opts));

    uint8_t params[0x50] = {};
    const uint32_t ver = 4;
    std::memcpy(params, &ver, sizeof(ver));
    const uint64_t dev_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.dcall(dx::export_address("D3D12XboxCreateDevice"),
                                       {0, h.put_bytes(params, sizeof(params)), h.put(dg::IID_ID3D12Device11), dev_out})) == 0);
    uint64_t dev_va = 0;
    CHECK(com::read_guest(dev_out, dev_va) && dev_va != 0);
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    const uint64_t queue_va = h.create_obj(dev_va, 8, {h.put(dg::GuestCommandQueueDesc{0, 0, 0, 0}), h.put(dg::IID_ID3D12CommandQueue)});
    const uint64_t fence_va = h.create_obj(dev_va, 36, {0, 0, h.put(dg::IID_ID3D12Fence)});
    const uint64_t alloc_va = h.create_obj(dev_va, 9, {0, h.put(dg::IID_ID3D12CommandAllocator)});

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rp{d3d::RootParameterType::DescriptorTable, d3d::ShaderVisibility::All,
                              {d3d::DescriptorRangeDesc{d3d::DescriptorRangeType::Uav, 1u, 0u, 0u, 0u, 0u}}};
    rsd.parameters.push_back(rp);
    auto rs_obj = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(rsd, rs_obj.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature), dg::device_ref(dev), std::move(rs_obj));
    CHECK(rs);

    dg::GuestComputePipelineStateDesc cd{};
    cd.pRootSignature = rs->identity();
    cd.CS = {cs_va, cs_bytes.size()};
    const uint64_t cpso_va = h.create_obj(dev_va, 11, {h.put(cd), h.put(dg::IID_ID3D12PipelineState)});
    CHECK(object_of<dg::PipelineState>(cpso_va)->resolved());

    const uint64_t heap_va = h.create_obj(dev_va, 14, {h.put(dg::GuestDescriptorHeapDesc{0, 16, 1, 0}), h.put(dg::IID_ID3D12DescriptorHeap)});
    auto* host_heap = object_of<dg::DescriptorHeap>(heap_va)->heap();

    const cr::Plan plan = cr::plan_readback(cr::Target{41u, 64u, 64u, 1u, 1u, 0x100u | 9u, true}, 0u);
    CHECK(plan.ok);
    const std::vector<uint8_t> init_surface(static_cast<size_t>(plan.surface_bytes), 0x33u);
    const uint64_t tex_va = h.put_bytes(init_surface.data(), init_surface.size(), 65536u);
    dg::GuestResourceDesc td{};
    td.Dimension = dg::ResourceDimension::Texture2D;
    td.Width = 64u; td.Height = 64u; td.DepthOrArraySize = 1u; td.MipLevels = 1u;
    td.Format = 41u; td.SampleCount = 1u; td.Layout = 0x100u | 9u;
    td.Flags = dg::ResourceFlags::AllowUnorderedAccess;
    const uint64_t tex_obj = h.create_obj(dev_va, 133, {tex_va, h.put(td), 0x8, 0, h.put(dg::IID_ID3D12Resource)});
    const uint32_t tex_id = object_of<dg::Resource>(tex_obj)->id();
    h.vcall(dev_va, 19, {tex_obj, 0, 0, host_heap->cpu_handle(0).ptr});  // CreateUnorderedAccessView

    const uint64_t heaps_arr = h.put<uint64_t>(heap_va);
    auto make_and_record = [&]() -> uint64_t {
        const uint64_t cl = h.create_obj(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList)});
        h.vcall(cl, 32, {1, heaps_arr});
        h.vcall(cl, 33, {rs->identity()});
        h.vcall(cl, 25, {cpso_va});
        h.vcall(cl, 35, {0, host_heap->gpu_handle(0).ptr});
        h.vcall(cl, 14, {1, 1, 1});
        CHECK(static_cast<int32_t>(h.vcall(cl, 9)) == 0);
        return cl;
    };

    // 1 & 2: CL1 acquires dedup lease and emits 1 readback; CL2 in same present is skipped_in_flight.
    const uint64_t cl1 = make_and_record();
    CHECK(object_of<dg::CommandList>(cl1)->readback_count() == 1u && dev->readbacks().compute_dedup().is_in_flight(tex_id, 0u));
    const uint64_t cl2 = make_and_record();
    CHECK(object_of<dg::CommandList>(cl2)->readback_count() == 0u && dev->readbacks().compute_dedup().stats().skipped_in_flight == 1u);

    // 3: ExecuteCommandLists + QueueSignal must NOT park the fence (pending == 0, nonblocking_issued == 1).
    const size_t cap_mark = h.captured.size();
    const uint64_t list_arr[2] = {cl1, cl2};
    h.vcall(queue_va, 35, {2, h.put_bytes(list_arr, sizeof(list_arr)), 0, 3});
    CHECK(static_cast<int32_t>(h.vcall(queue_va, 16, {fence_va, 1})) == 0 && h.vcall(fence_va, 8) == 1u);
    const auto st = dev->readbacks().stats();
    CHECK(st.issued == 0u && st.pending == 0u && st.signals_held == 0u && st.signals_pending == 0u);
    CHECK(st.nonblocking_issued == 1u && st.nonblocking_in_flight == 1u && st.nonblocking_completed == 0u);
    CHECK(st.issued_by_kind[static_cast<size_t>(dg::ReadbackKind::SpeculativeComputeTexture)] == 1u);

    // 4: Inspect ReadbackTexture packet and simulate GPU completion -> 100% lossless retile.
    std::vector<GpuReadbackTexturePayload> rbt_pkts;
    std::vector<uint16_t> rbt_flags;
    for (const Packet& p : decode_bytes(h.captured.data(), h.captured.size(), cap_mark)) {
        if (p.opcode == GpuOpcode::ReadbackTexture) {
            rbt_pkts.push_back(pod<GpuReadbackTexturePayload>(p));
            rbt_flags.push_back(p.flags);
        }
    }
    CHECK(rbt_pkts.size() == 1u);
    CHECK(rbt_flags.size() == 1u && (rbt_flags[0] & kGpuPacketFlagNonBlockingReadback) != 0u);
    if (rbt_pkts.size() == 1u) {
        const auto& rbt = rbt_pkts[0];
        CHECK(rbt.seq == 1u && rbt.texture_id == tex_id && rbt.mip_level == 0u);
        CHECK(rbt.done_addr == dev->readbacks().nonblocking_done_address() && rbt.done_addr != dev->readbacks().done_address());
        CHECK(rbt.dst_addr != 0u && rbt.dst_size == plan.linear_bytes);

        std::vector<uint8_t> gpu_linear(static_cast<size_t>(plan.linear_bytes));
        for (size_t i = 0; i < gpu_linear.size(); ++i) gpu_linear[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x7Fu);
        std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(rbt.dst_addr)), gpu_linear.data(), gpu_linear.size());
        const uint64_t retiled0 = dg::work_total(dg::Work::ComputeTextureRetiled);
        report_done_seq(rbt.done_addr, rbt.seq);

        CHECK(static_cast<int32_t>(h.vcall(queue_va, 16, {fence_va, 2})) == 0 && h.vcall(fence_va, 8) == 2u);
        CHECK(dev->readbacks().stats().nonblocking_completed == 1u && dev->readbacks().stats().nonblocking_in_flight == 0u);
        CHECK(!dev->readbacks().compute_dedup().is_in_flight(tex_id, 0u) && dev->readbacks().compute_dedup().stats().released == 1u);
        CHECK(dg::work_total(dg::Work::ComputeTextureRetiled) == retiled0 + 1u);

        std::vector<uint8_t> guest_surface(static_cast<size_t>(plan.surface_bytes)), detiled;
        CHECK(com::read_guest(tex_va, guest_surface.data(), guest_surface.size()));
        const auto dr = gpu::gfx10::detile_surface_subresource(plan.desc, 0u, 0u, guest_surface.data(), guest_surface.size(), detiled);
        CHECK(dr.ok && detiled == gpu_linear);
    }

    // 5: Same present epoch after completion -> skipped_same_present.
    const uint64_t cl3 = make_and_record();
    CHECK(object_of<dg::CommandList>(cl3)->readback_count() == 0u && dev->readbacks().compute_dedup().stats().skipped_same_present == 1u);

    // 6: Next present epoch allows re-acquire; Reset() without Execute releases lease via RAII.
    (void)dev->present({});
    const uint64_t cl4 = make_and_record();
    CHECK(object_of<dg::CommandList>(cl4)->readback_count() == 1u && dev->readbacks().compute_dedup().is_in_flight(tex_id, 0u));
    CHECK(static_cast<int32_t>(h.vcall(cl4, 10, {alloc_va, 0})) == 0);
    CHECK(!dev->readbacks().compute_dedup().is_in_flight(tex_id, 0u) && dev->readbacks().compute_dedup().stats().released == 2u);

    // 7: ReadbackGate::reset() clears ComputeReadbackDedup entries cleanly.
    CHECK(dev->readbacks().reset() == 0u);
    CHECK(dev->readbacks().compute_dedup().stats().active_entries == 0u && dev->readbacks().compute_dedup().stats().in_flight_entries == 0u);

    // 8: Adjacent CopyBufferRegion readbacks coalesce into a single ReadbackBuffer packet while
    // non-adjacent offsets, different source buffers, intervening GPU commands, and Reset() split.
    auto create_buf = [&](uint32_t heap_type, uint64_t width) -> uint64_t {
        dg::GuestHeapProperties hp{};
        hp.Type = heap_type;
        dg::GuestResourceDesc bd{};
        bd.Dimension = dg::ResourceDimension::Buffer;
        bd.Width = width;
        bd.Height = 1u;
        bd.DepthOrArraySize = 1u;
        bd.MipLevels = 1u;
        bd.SampleCount = 1u;
        bd.Layout = 1u;
        const uint64_t out = h.put<uint64_t>(0);
        CHECK(static_cast<int32_t>(h.vcall(dev_va, 27 /* CreateCommittedResource */,
                                           {h.put(hp), 0, h.put(bd), 0x400, 0,
                                            h.put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t obj = 0;
        CHECK(com::read_guest(out, obj) && obj != 0);
        return obj;
    };
    const uint64_t gpu_buf1 = create_buf(dg::HeapType::Default, 512u);
    const uint64_t gpu_buf2 = create_buf(dg::HeapType::Default, 512u);
    const uint64_t rb_buf = create_buf(dg::HeapType::Readback, 512u);
    auto* gpu_res1 = object_of<dg::Resource>(gpu_buf1);
    auto* gpu_res2 = object_of<dg::Resource>(gpu_buf2);
    auto* rb_res = object_of<dg::Resource>(rb_buf);
    CHECK(gpu_res1 != nullptr && gpu_res1->cpu_address() == 0u);
    CHECK(gpu_res2 != nullptr && gpu_res2->cpu_address() == 0u);
    CHECK(rb_res != nullptr && rb_res->cpu_address() != 0u);

    const uint64_t cl_coal = h.create_obj(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList)});
    // Three adjacent CopyBufferRegion calls -> coalesced into 1 ReadbackBuffer (offset 64, size 96).
    h.vcall(cl_coal, 15 /* CopyBufferRegion */, {rb_buf, 0, gpu_buf1, 64, 32});
    h.vcall(cl_coal, 15 /* CopyBufferRegion */, {rb_buf, 32, gpu_buf1, 96, 48});
    h.vcall(cl_coal, 15 /* CopyBufferRegion */, {rb_buf, 80, gpu_buf1, 144, 16});
    CHECK(object_of<dg::CommandList>(cl_coal)->readback_count() == 1u);
    // Gap in offset -> separate ReadbackBuffer #2 (offset 200, size 32).
    h.vcall(cl_coal, 15 /* CopyBufferRegion */, {rb_buf, 128, gpu_buf1, 200, 32});
    CHECK(object_of<dg::CommandList>(cl_coal)->readback_count() == 2u);
    // Different source buffer -> separate ReadbackBuffer #3 (gpu_buf2, offset 0, size 16).
    h.vcall(cl_coal, 15 /* CopyBufferRegion */, {rb_buf, 160, gpu_buf2, 0, 16});
    CHECK(object_of<dg::CommandList>(cl_coal)->readback_count() == 3u);
    // Intervening Dispatch packet breaks coalescing even when next copy is contiguous!
    h.vcall(cl_coal, 32, {1, heaps_arr});
    h.vcall(cl_coal, 33, {rs->identity()});
    h.vcall(cl_coal, 25, {cpso_va});
    h.vcall(cl_coal, 35, {0, host_heap->gpu_handle(0).ptr});
    h.vcall(cl_coal, 14, {1, 1, 1});
    h.vcall(cl_coal, 15 /* CopyBufferRegion */, {rb_buf, 176, gpu_buf2, 16, 16});
    CHECK(object_of<dg::CommandList>(cl_coal)->readback_count() == 4u);
    CHECK(static_cast<int32_t>(h.vcall(cl_coal, 9 /* Close */)) == 0);

    const size_t coal_mark = h.captured.size();
    const uint64_t coal_arr[1] = {cl_coal};
    h.vcall(queue_va, 35, {1, h.put_bytes(coal_arr, sizeof(coal_arr)), 0, 3});
    std::vector<GpuReadbackBufferPayload> rbb_pkts;
    std::vector<uint16_t> rbb_flags;
    for (const Packet& p : decode_bytes(h.captured.data(), h.captured.size(), coal_mark)) {
        if (p.opcode == GpuOpcode::ReadbackBuffer) {
            rbb_pkts.push_back(pod<GpuReadbackBufferPayload>(p));
            rbb_flags.push_back(p.flags);
        }
    }
    CHECK(rbb_pkts.size() == 4u);
    if (rbb_pkts.size() == 4u) {
        CHECK(rbb_flags[0] == 0u && rbb_flags[1] == 0u && rbb_flags[2] == 0u && rbb_flags[3] == 0u);
        CHECK(rbb_pkts[0].buffer_id == gpu_res1->id() && rbb_pkts[0].src_offset == 64u && rbb_pkts[0].size == 96u);
        CHECK(rbb_pkts[1].buffer_id == gpu_res1->id() && rbb_pkts[1].src_offset == 200u && rbb_pkts[1].size == 32u);
        CHECK(rbb_pkts[2].buffer_id == gpu_res2->id() && rbb_pkts[2].src_offset == 0u && rbb_pkts[2].size == 16u);
        CHECK(rbb_pkts[3].buffer_id == gpu_res2->id() && rbb_pkts[3].src_offset == 16u && rbb_pkts[3].size == 16u);
        CHECK(rbb_pkts[0].seq == 1u && rbb_pkts[1].seq == 2u && rbb_pkts[2].seq == 3u && rbb_pkts[3].seq == 4u);
    }
    // Reset() clears coalescing state so a subsequent recording starts fresh.
    CHECK(static_cast<int32_t>(h.vcall(cl_coal, 10 /* Reset */, {alloc_va, 0})) == 0);
    h.vcall(cl_coal, 15 /* CopyBufferRegion */, {rb_buf, 192, gpu_buf2, 32, 16});
    CHECK(object_of<dg::CommandList>(cl_coal)->readback_count() == 1u);
    CHECK(dev->readbacks().reset() == 0u);
}

void test_fence_readback_watermarks_overflow() {
    dg::FenceReadbackWatermarks wm;
    CHECK(wm.max_seq() == 0u && wm.seq_for_locked(10u) == 0u);
    wm.note_locked(1u, 0u);  // zero seq is ignored
    CHECK(wm.max_seq() == 0u && wm.seq_for_locked(1u) == 0u);

    // Distinct fence values track exact per-value watermarks (lower values do not over-wait).
    wm.note_locked(1u, 10u);
    wm.note_locked(1u, 12u);  // duplicate fence value coalesces to max seq
    wm.note_locked(2u, 25u);
    CHECK(wm.max_seq() == 25u);
    CHECK(wm.seq_for_locked(0u) == 0u);
    CHECK(wm.seq_for_locked(1u) == 12u);
    CHECK(wm.seq_for_locked(2u) == 25u);
    CHECK(wm.seq_for_locked(99u) == 25u);

    // Overflow past kCapacity (64) preserves evicted max watermark cleanly.
    dg::FenceReadbackWatermarks big;
    for (uint64_t i = 1u; i <= dg::FenceReadbackWatermarks::kCapacity + 16u; ++i) {
        big.note_locked(i, i * 10u);
    }
    CHECK(big.max_seq() == (dg::FenceReadbackWatermarks::kCapacity + 16u) * 10u);
    // Evicted entries 1..16 had max seq 160; querying value 16 or 1 preserves at least 160.
    CHECK(big.seq_for_locked(16u) == 160u);
    CHECK(big.seq_for_locked(17u) == 170u);
    CHECK(big.seq_for_locked(dg::FenceReadbackWatermarks::kCapacity + 16u) ==
          (dg::FenceReadbackWatermarks::kCapacity + 16u) * 10u);
}

void test_per_queue_readback_dependency_and_cross_queue_wait() {
    GuestHarness h;
    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    opts.fence_publish_lag = false;
    opts.gpu_readback_hold = true;
    opts.gpu_readback_timeout_ms = 60000;
    opts.sink = [&h](const uint8_t* bytes, size_t size) { h.captured.insert(h.captured.end(), bytes, bytes + size); };
    dx::set_device_options(std::move(opts));

    uint8_t params[0x50] = {};
    const uint32_t ver = 4;
    std::memcpy(params, &ver, sizeof(ver));
    const uint64_t dev_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.dcall(dx::export_address("D3D12XboxCreateDevice"),
                                       {0, h.put_bytes(params, sizeof(params)), h.put(dg::IID_ID3D12Device11), dev_out})) == 0);
    uint64_t dev_va = 0;
    CHECK(com::read_guest(dev_out, dev_va) && dev_va != 0);
    auto* dev = object_of<dg::Device>(dev_va);
    CHECK(dev != nullptr);

    const uint64_t queue_a = h.create_obj(dev_va, 8, {h.put(dg::GuestCommandQueueDesc{0, 0, 0, 0}), h.put(dg::IID_ID3D12CommandQueue)});
    const uint64_t queue_b = h.create_obj(dev_va, 8, {h.put(dg::GuestCommandQueueDesc{0, 0, 0, 0}), h.put(dg::IID_ID3D12CommandQueue)});
    const uint64_t fence_a = h.create_obj(dev_va, 36, {0, 0, h.put(dg::IID_ID3D12Fence)});
    const uint64_t fence_b = h.create_obj(dev_va, 36, {0, 0, h.put(dg::IID_ID3D12Fence)});
    const uint64_t alloc_va = h.create_obj(dev_va, 9, {0, h.put(dg::IID_ID3D12CommandAllocator)});

    auto create_buf = [&](uint32_t heap_type, uint64_t width) -> uint64_t {
        dg::GuestHeapProperties hp{};
        hp.Type = heap_type;
        dg::GuestResourceDesc bd{};
        bd.Dimension = dg::ResourceDimension::Buffer;
        bd.Width = width;
        bd.Height = 1u;
        bd.DepthOrArraySize = 1u;
        bd.MipLevels = 1u;
        bd.SampleCount = 1u;
        bd.Layout = 1u;
        const uint64_t out = h.put<uint64_t>(0);
        CHECK(static_cast<int32_t>(h.vcall(dev_va, 27 /* CreateCommittedResource */,
                                           {h.put(hp), 0, h.put(bd), 0x400, 0,
                                            h.put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t obj = 0;
        CHECK(com::read_guest(out, obj) && obj != 0);
        return obj;
    };
    const uint64_t gpu_buf = create_buf(dg::HeapType::Default, 256u);
    const uint64_t rb_buf = create_buf(dg::HeapType::Readback, 256u);

    auto make_rb_cl = [&](uint64_t dst_off, uint64_t src_off) -> uint64_t {
        const uint64_t cl = h.create_obj(dev_va, 12, {0, 0, alloc_va, 0, h.put(dg::IID_ID3D12GraphicsCommandList)});
        h.vcall(cl, 15 /* CopyBufferRegion */, {rb_buf, dst_off, gpu_buf, src_off, 32u});
        CHECK(static_cast<int32_t>(h.vcall(cl, 9 /* Close */)) == 0);
        return cl;
    };

    // 1. Queue A submits blocking readback #1 (seq=1) and signals fence_a=1 -> parked!
    const size_t cap1 = h.captured.size();
    const uint64_t cl_a1 = make_rb_cl(0u, 0u);
    const uint64_t arr_a1[1] = {cl_a1};
    h.vcall(queue_a, 35, {1, h.put_bytes(arr_a1, sizeof(arr_a1)), 0, 3});
    CHECK(static_cast<int32_t>(h.vcall(queue_a, 16 /* Signal */, {fence_a, 1u})) == 0);
    CHECK(h.vcall(fence_a, 8 /* GetCompletedValue */) == 0u);
    CHECK(dev->readbacks().stats().signals_pending == 1u);

    uint64_t rb_done_addr = 0u;
    for (const Packet& p : decode_bytes(h.captured.data(), h.captured.size(), cap1)) {
        if (p.opcode == GpuOpcode::ReadbackBuffer) {
            const auto rb = pod<GpuReadbackBufferPayload>(p);
            CHECK(p.flags == 0u && rb.seq == 1u);
            rb_done_addr = rb.done_addr;
        }
    }
    CHECK(rb_done_addr == dev->readbacks().done_address());

    // 2. Queue B has NO readbacks -> Signal(fence_b, 1) completes IMMEDIATELY without parking!
    CHECK(static_cast<int32_t>(h.vcall(queue_b, 16 /* Signal */, {fence_b, 1u})) == 0);
    CHECK(h.vcall(fence_b, 8 /* GetCompletedValue */) == 1u);
    CHECK(dev->readbacks().stats().signals_pending == 1u);

    // 3. Queue A submits blocking readback #2 (seq=2) and signals fence_a=2 -> parked behind seq=2.
    const uint64_t cl_a2 = make_rb_cl(64u, 64u);
    const uint64_t arr_a2[1] = {cl_a2};
    h.vcall(queue_a, 35, {1, h.put_bytes(arr_a2, sizeof(arr_a2)), 0, 3});
    CHECK(static_cast<int32_t>(h.vcall(queue_a, 16 /* Signal */, {fence_a, 2u})) == 0);
    CHECK(h.vcall(fence_a, 8 /* GetCompletedValue */) == 0u);
    CHECK(dev->readbacks().stats().signals_pending == 2u);

    // 4. Queue B calls Wait(fence_a, 1) then Signal(fence_b, 2). Even if QueueWaitGate drains early
    //    (e.g. Present / timeout), Queue B MUST park fence_b=2 behind Queue A's seq=1 (NOT seq=2!).
    CHECK(static_cast<int32_t>(h.vcall(queue_b, 17 /* Wait */, {fence_a, 1u})) == 0);
    CHECK(static_cast<int32_t>(h.vcall(queue_b, 16 /* Signal */, {fence_b, 2u})) == 0);
    CHECK(h.vcall(fence_b, 8 /* GetCompletedValue */) == 1u);
    if (auto* qw = dev->queue_waits()) {
        qw->drain();
    }
    CHECK(h.vcall(fence_b, 8 /* GetCompletedValue */) == 1u);
    CHECK(dev->readbacks().stats().signals_pending == 3u);

    // 5. Complete ONLY seq=1: fence_a reaches 1 AND fence_b reaches 2 (independent of seq=2 still pending!).
    report_done_seq(rb_done_addr, 1u);
    for (int i = 0; i < 200 && (h.vcall(fence_a, 8) < 1u || h.vcall(fence_b, 8) < 2u); ++i) {
        dev->readbacks().poll();
        if (h.vcall(fence_a, 8) < 1u || h.vcall(fence_b, 8) < 2u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    CHECK(h.vcall(fence_a, 8 /* GetCompletedValue */) == 1u);
    CHECK(h.vcall(fence_b, 8 /* GetCompletedValue */) == 2u);
    CHECK(dev->readbacks().stats().signals_pending == 1u);

    // 6. Complete seq=2: fence_a advances to 2 and all parked signals drain cleanly.
    report_done_seq(rb_done_addr, 2u);
    for (int i = 0; i < 200 && h.vcall(fence_a, 8) < 2u; ++i) {
        dev->readbacks().poll();
        if (h.vcall(fence_a, 8) < 2u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    CHECK(h.vcall(fence_a, 8 /* GetCompletedValue */) == 2u);
    CHECK(dev->readbacks().stats().signals_pending == 0u);
    CHECK(dev->readbacks().reset() == 0u);
}

void test_indirect_split_oversize_readback_nonblocking_flag() {
    gpu::indirect_split::reset_for_testing();
    gpu::indirect_split::readback().set_interval(1u);

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    auto next_id = std::make_shared<uint32_t>(7000u);
    gpu::bridge::BridgeOptions bopts{};
    bopts.id_allocator = [next_id]() mutable { return (*next_id)++; };
    gpu::bridge::StateBridgeDevice device(heaps, bopts, &states);

    constexpr uint32_t kArgsBuf = 410u;
    constexpr uint32_t kUavOut = 420u;
    device.register_buffer(kArgsBuf, 0x400000u, 4096u);
    device.register_buffer(kUavOut, 0x450000u, 4096u);

    constexpr uint64_t kCs = 0xC555ull;
    device.register_shader_module(kCs, 31u);

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc uav_param;
    uav_param.parameter_type = d3d::RootParameterType::Uav;
    uav_param.shader_register = 0u;
    rs.parameters.push_back(uav_param);
    d3d::RootSignature root;
    CHECK(d3d::RootSignature::build(rs, &root).ok());

    gpu::bridge::PipelineLayoutDesc layout;
    gpu::bridge::GroupLayoutDesc group;
    GpuBindGroupLayoutEntry le{};
    le.binding = 0u;
    le.visibility = GpuShaderStageBits::Compute;
    le.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    le.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
    d3d::ShaderBinding j;
    j.binding = 0u;
    j.register_class = d3d::DescriptorRangeType::Uav;
    j.shader_register = 0u;
    group.bindings.push_back({le, j});
    layout.groups.push_back(group);
    device.register_pipeline_layout(kCs, 0u, layout);

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCs;
    cdesc.root_signature_id = 19u;
    auto cpso = device.create_compute_pipeline_state(cdesc, &root);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    gpu::bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&root) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootUnorderedAccessView(0u, 0x450000u) == d3d::Status::Ok);

    gpu::bridge::IndirectExecution exec{};
    exec.kind = gpu::bridge::IndirectKind::Dispatch;
    exec.max_count = 1u;
    exec.stride = 12u;
    exec.args_buffer = kArgsBuf;
    CHECK(list.ExecuteIndirect(exec));
    list.Close();

    uint32_t oversize_rb_count = 0u;
    for (const Packet& p : decode_bytes(enc.data(), enc.size(), 0u)) {
        if (p.opcode == GpuOpcode::ReadbackBuffer) {
            const auto rb = pod<GpuReadbackBufferPayload>(p);
            if (rb.size == gpu::indirect_split::kStatsWords * 4u) {
                ++oversize_rb_count;
                CHECK((p.flags & kGpuPacketFlagNonBlockingReadback) != 0u);
                CHECK(rb.dst_addr != 0u && rb.done_addr != 0u && rb.seq != 0u);
            }
        }
    }
    CHECK(oversize_rb_count == 1u);
    gpu::indirect_split::readback().set_interval(gpu::indirect_split::kDefaultReadbackInterval);
}
}  // namespace

int main() {
    test_wire_nonblocking_compute_readbacks_and_dedup();
    test_fence_readback_watermarks_overflow();
    test_per_queue_readback_dependency_and_cross_queue_wait();
    test_indirect_split_oversize_readback_nonblocking_flag();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_wire_nonblocking_compute_readbacks: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_wire_nonblocking_compute_readbacks: OK");
    return 0;
}

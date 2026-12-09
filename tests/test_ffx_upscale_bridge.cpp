// Regression tests for the AMD FidelityFX GPU upscale bridge (ffx_upscale_bridge.cpp).
// Verifies:
//  - ffxCreateContext + ffxDispatch routes Upscale passes to a standard WebGPU fullscreen pass
//  - Direct render-target path (R16G16B16A16_FLOAT -> R9G9B9E5_SHAREDEXP promoted to rgba16float)
//    marks output GPU-written & copy-destination so CPU uploads never clobber upscaled texels
//  - Non-RT (UAV-only) output and in-place (src == dst) cleanly use cached scratch RT + CopyTexture
//  - Source bind groups are cached across dispatches (zero per-frame CreateBindGroup churn)
//  - Chained p_next descriptors in ffxCreateContext and ffxDispatch are handled cleanly

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/ffx_upscale_bridge.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"
#include "os/xbox_middleware.h"

namespace {

using namespace playgta6;
using namespace playgta6::guest;
namespace com = playgta6::guest::com;
namespace dg = playgta6::gpu::d3d12_guest;
namespace dx = playgta6::gpu::d3d12_xs_exports;
namespace ffx = playgta6::gpu::ffx_upscale;
namespace mw = playgta6::os::middleware;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_ffx_upscale_bridge.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> parse_packets(const std::vector<uint8_t>& buf, size_t from = 0) {
    std::vector<Packet> out;
    size_t pos = from;
    while (pos + sizeof(GpuPacketHeader) <= buf.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, buf.data() + pos, sizeof(h));
        pos += sizeof(h);
        if (pos + h.payload_bytes > buf.size()) break;
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(buf.data() + pos, buf.data() + pos + h.payload_bytes);
        out.push_back(std::move(p));
        pos += h.payload_bytes;
    }
    return out;
}

constexpr uint64_t kVCall = 0x140020000ull;

struct VCallSpec {
    uint64_t target = 0;
    uint32_t slot = 0;
    std::vector<uint64_t> args;
};

thread_local VCallSpec t_spec;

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

const LiftedFunctionEntry kFunctions[] = {{kVCall, sub_vcall}};

struct Harness {
    os::VirtualMemoryArena arena;
    GuestThread thread{};
    uint64_t scratch_base = 0;
    uint64_t scratch_cursor = 0;
    std::vector<uint8_t> captured;

    Harness() : arena(os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere) {
        reset_guest_runtime();
        com::reset_com_bridge();
        dx::reset_for_tests();
        ffx::reset_stats();
        com::set_guest_memory(&arena);
        CHECK(register_lifted_functions(kFunctions));
        CHECK(create_guest_thread(arena, 512 * 1024, thread));
        CHECK(dx::register_d3d12_xs_exports() == 3);
        scratch_base =
            arena.virtual_alloc(0, 256u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        scratch_cursor = scratch_base;
        CHECK(scratch_base != 0);
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = false;
        opts.sink = [this](const uint8_t* bytes, size_t size) {
            captured.insert(captured.end(), bytes, bytes + size);
        };
        dx::set_device_options(opts);
    }

    ~Harness() {
        com::reset_com_bridge();
        dx::reset_for_tests();
        destroy_guest_thread(arena, thread);
        com::set_guest_memory(nullptr);
        reset_guest_runtime();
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
        return call_guest(arena, thread.state, kVCall);
    }

    uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args = {}) {
        t_spec = VCallSpec{};
        t_spec.slot = slot;
        t_spec.args.push_back(obj);
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return call_guest(arena, thread.state, kVCall);
    }

    uint64_t create_device() {
        uint8_t params[0x50] = {};
        const uint32_t version = 4;
        std::memcpy(params, &version, 4);
        const uint64_t out = put<uint64_t>(0);
        const uint64_t target = dx::export_address("D3D12XboxCreateDevice");
        CHECK(static_cast<int32_t>(
                  dcall(target, {0, put_bytes(params, sizeof(params)), put(dg::IID_ID3D12Device11), out})) == 0);
        uint64_t dev = 0;
        CHECK(com::read_guest(out, dev));
        return dev;
    }

    uint64_t create_queue(uint64_t dev) {
        dg::GuestCommandQueueDesc qd{};
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(vcall(dev, 8, {put(qd), put(dg::IID_ID3D12CommandQueue), out})) == 0);
        uint64_t q = 0;
        CHECK(com::read_guest(out, q));
        return q;
    }

    uint64_t create_allocator(uint64_t dev) {
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(vcall(dev, 9, {0, put(dg::IID_ID3D12CommandAllocator), out})) == 0);
        uint64_t a = 0;
        CHECK(com::read_guest(out, a));
        return a;
    }

    uint64_t create_open_list(uint64_t dev, uint64_t alloc) {
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(
                  vcall(dev, 12, {0, 0, alloc, 0, put(dg::IID_ID3D12GraphicsCommandList), out})) == 0);
        uint64_t l = 0;
        CHECK(com::read_guest(out, l));
        return l;
    }

    uint64_t create_tex2d(uint64_t dev, uint32_t w, uint32_t h, uint32_t dxgi_fmt, uint32_t flags) {
        dg::GuestResourceDesc d{};
        d.Dimension = dg::ResourceDimension::Texture2D;
        d.Width = w;
        d.Height = h;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = dxgi_fmt;
        d.SampleCount = 1;
        d.Flags = flags;
        dg::GuestHeapProperties hp{};
        hp.Type = 1;
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(
                  vcall(dev, 27, {put(hp), 0, put(d), 0x400, 0, put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t r = 0;
        CHECK(com::read_guest(out, r));
        return r;
    }

    void execute(uint64_t queue, std::initializer_list<uint64_t> lists) {
        std::vector<uint64_t> arr(lists.begin(), lists.end());
        const uint64_t va = put_bytes(arr.data(), arr.size() * 8u);
        vcall(queue, 35 /* ExecuteCommandListsX */, {arr.size(), va, 0, 0});
    }
};

void test_direct_and_scratch_upscale() {
    Harness h;
    const uint64_t dev = h.create_device();
    const uint64_t queue = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_open_list(dev, alloc);

    // 1280x720 R16G16B16A16_FLOAT HDR input -> 1920x1080 R9G9B9E5_SHAREDEXP RT output (matches live game).
    const uint64_t src_color = h.create_tex2d(dev, 1280, 720, 10 /* R16G16B16A16_FLOAT */,
                                              dg::ResourceFlags::AllowRenderTarget | dg::ResourceFlags::AllowUnorderedAccess);
    const uint64_t dst_rt = h.create_tex2d(dev, 1920, 1080, 67 /* R9G9B9E5_SHAREDEXP */,
                                           dg::ResourceFlags::AllowRenderTarget);
    const uint64_t dst_uav = h.create_tex2d(dev, 1920, 1080, 10 /* R16G16B16A16_FLOAT */,
                                            dg::ResourceFlags::AllowUnorderedAccess);

    // Chain backend header -> upscale create desc to verify p_next traversal.
    ffx::FfxCreateContextDescUpscale create_up{};
    create_up.header.type = ffx::kCreateContextDescTypeUpscale;
    create_up.flags = 1u;
    create_up.max_render_size = {1280u, 720u};
    create_up.max_upscale_size = {1920u, 1080u};
    Pg6FfxApiHeader backend_hdr{};
    backend_hdr.type = 0x00000002ULL;
    backend_hdr.p_next = reinterpret_cast<Pg6FfxApiHeader*>(&create_up.header);

    Pg6FfxContext ctx = nullptr;
    CHECK(pg6_mw_ffx_create_context(&ctx, &backend_hdr, nullptr) == mw::kFfxReturnOk);
    CHECK(ctx != nullptr);

    const size_t before_first = h.captured.size();
    ffx::FfxDispatchDescUpscale disp{};
    disp.header.type = ffx::kDispatchDescTypeUpscale;
    disp.command_list = reinterpret_cast<void*>(static_cast<uintptr_t>(list));
    disp.color.resource = reinterpret_cast<void*>(static_cast<uintptr_t>(src_color));
    disp.output.resource = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_rt));
    disp.render_size = {1280u, 720u};
    disp.jitter_offset = {0.25f, -0.125f};
    disp.enable_sharpening = true;
    disp.sharpness = 0.5f;

    CHECK(pg6_mw_ffx_dispatch(&ctx, reinterpret_cast<const Pg6FfxApiHeader*>(&disp.header)) == mw::kFfxReturnOk);
    CHECK(ffx::stats().dispatches_emitted == 1u);
    CHECK(ffx::stats().scratch_copies == 0u);

    // Verify dst_rt is marked GPU-written so sync_bound_textures never clobbers it.
    auto dst_arg = com::InterfaceArg<dg::IResourceHost>::resolve(dst_rt);
    CHECK(dst_arg);
    CHECK(static_cast<dg::Resource*>(dst_arg.get())->gpu_written());

    // Second dispatch with same src -> bind group must be reused (no extra CreateBindGroup2).
    const size_t before_second = h.captured.size();
    CHECK(pg6_mw_ffx_dispatch(&ctx, reinterpret_cast<const Pg6FfxApiHeader*>(&disp.header)) == mw::kFfxReturnOk);
    CHECK(ffx::stats().dispatches_emitted == 2u);
    const auto second_setup = parse_packets(h.captured, before_second);
    size_t second_bg_creates = 0;
    for (const auto& p : second_setup) {
        if (p.opcode == GpuOpcode::CreateBindGroup2) ++second_bg_creates;
    }
    CHECK(second_bg_creates == 0u);

    // Third dispatch to UAV-only destination -> must emit scratch RT + CopyTexture.
    disp.output.resource = reinterpret_cast<void*>(static_cast<uintptr_t>(dst_uav));
    CHECK(pg6_mw_ffx_dispatch(&ctx, reinterpret_cast<const Pg6FfxApiHeader*>(&disp.header)) == mw::kFfxReturnOk);
    CHECK(ffx::stats().dispatches_emitted == 3u);
    CHECK(ffx::stats().scratch_copies == 1u);

    // Fourth dispatch in-place (src == dst) -> must safely use scratch copy.
    disp.output.resource = disp.color.resource;
    CHECK(pg6_mw_ffx_dispatch(&ctx, reinterpret_cast<const Pg6FfxApiHeader*>(&disp.header)) == mw::kFfxReturnOk);
    CHECK(ffx::stats().dispatches_emitted == 4u);
    CHECK(ffx::stats().scratch_copies == 2u);

    // Close and execute list, verify BeginRenderPass + Draw + EndRenderPass + CopyTexture landed.
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(queue, {list});

    const auto pkts = parse_packets(h.captured, before_first);
    size_t rp_begin = 0, rp_end = 0, draws = 0, copies = 0, pipelines = 0, write_bufs = 0;
    for (const auto& p : pkts) {
        if (p.opcode == GpuOpcode::BeginRenderPass) ++rp_begin;
        if (p.opcode == GpuOpcode::EndRenderPass) ++rp_end;
        if (p.opcode == GpuOpcode::Draw) ++draws;
        if (p.opcode == static_cast<GpuOpcode>(kGpuOpcodeCopyTexture)) ++copies;
        if (p.opcode == GpuOpcode::CreateRenderPipeline2) ++pipelines;
        if (p.opcode == GpuOpcode::WriteBuffer) ++write_bufs;
    }
    CHECK(rp_begin == 4u);
    CHECK(rp_end == 4u);
    CHECK(draws == 4u);
    CHECK(copies == 2u);
    CHECK(pipelines == 1u);
    CHECK(write_bufs >= 4u);

    CHECK(pg6_mw_ffx_destroy_context(&ctx, nullptr) == mw::kFfxReturnOk);
}

void test_query_helpers() {
    CHECK(std::fabs(ffx::upscale_ratio_for_quality_mode(0u) - 1.0f) < 1e-5f);
    CHECK(std::fabs(ffx::upscale_ratio_for_quality_mode(1u) - 1.5f) < 1e-5f);
    CHECK(std::fabs(ffx::upscale_ratio_for_quality_mode(2u) - 1.7f) < 1e-5f);
    CHECK(std::fabs(ffx::upscale_ratio_for_quality_mode(3u) - 2.0f) < 1e-5f);
    CHECK(std::fabs(ffx::upscale_ratio_for_quality_mode(4u) - 3.0f) < 1e-5f);
    CHECK(ffx::upscale_ratio_for_quality_mode(99u) == 0.0f);

    // Halton(1, 2) = 0.5, Halton(2, 2) = 0.25, Halton(1, 3) = 1/3.
    CHECK(std::fabs(ffx::halton_value(1, 2) - 0.5f) < 1e-5f);
    CHECK(std::fabs(ffx::halton_value(2, 2) - 0.25f) < 1e-5f);
    CHECK(std::fabs(ffx::halton_value(1, 3) - (1.0f / 3.0f)) < 1e-5f);
}

}  // namespace

int main() {
    test_query_helpers();
    test_direct_and_scratch_upscale();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_ffx_upscale_bridge: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_ffx_upscale_bridge: OK\n");
    return 0;
}

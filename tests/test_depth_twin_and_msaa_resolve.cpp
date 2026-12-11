// Dedicated regression tests for Wave 3 / R5 Bugs 1 & 3 (#2419):
//  - R5 Bug 1a: DenyShaderResource on depth/stencil & MSAA textures preserves WgpuTextureUsage::TextureBinding
//  - R5 Bug 1b: depth_twin_redirect / plan_depth_twin_redirect with storage_format == 0 defaults cleanly
//  - R5 Bug 1c: Depth24PlusStencil8 fallback for D32_FLOAT_S8X24_UINT keeps float32 bitcast encoding
//  - R5 Bug 1d: CopyResource / CopyTextureRegion / ResolveSubresource / ClearDepthStencilView propagate
//               depth writes into CommandListBridge::depth_twin_ (eliminating aux vs bridge split-brain)
//  - R5 Bug 3a: MSAA depth resolve sets valid stencil_front/back.compare = Always (never Undefined/0)
//  - R5 Bug 3b: Integer MSAA resolves (*_UINT / *_SINT) via texture_multisampled_2d<u32/i32>
//  - R5 Bug 3c: Non-RT CopyDst MSAA resolve destinations via bounded LRU scratch RT + CopyTexture

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/depth_twin.h"
#include "gpu/depth_twin_helpers.h"
#include "gpu/descriptor_heap.h"
#include "gpu/msaa_resolve_helpers.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

using namespace playgta6;
using namespace playgta6::guest;
namespace bridge = playgta6::gpu::bridge;
namespace com = playgta6::guest::com;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace dx = playgta6::gpu::d3d12_xs_exports;
namespace pso = playgta6::gpu::pso;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_depth_twin_and_msaa_resolve.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

template <typename T>
T payload_as(const Packet& p) {
    T v{};
    if (p.payload.size() >= sizeof(T)) {
        std::memcpy(&v, p.payload.data(), sizeof(T));
    }
    return v;
}

std::vector<Packet> parse_packets(const std::vector<uint8_t>& buf, size_t from = 0) {
    std::vector<Packet> out;
    size_t pos = from;
    while (pos + sizeof(GpuPacketHeader) <= buf.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, buf.data() + pos, sizeof(h));
        pos += sizeof(h);
        if (pos + h.payload_bytes > buf.size()) {
            break;
        }
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(buf.data() + pos, buf.data() + pos + h.payload_bytes);
        out.push_back(std::move(p));
        pos += h.payload_bytes;
    }
    return out;
}

std::string shader_wgsl(const Packet& p) {
    if (p.opcode != GpuOpcode::CreateShaderModule || p.payload.size() < sizeof(GpuCreateShaderModulePayload)) {
        return {};
    }
    const auto hdr = payload_as<GpuCreateShaderModulePayload>(p);
    if (sizeof(GpuCreateShaderModulePayload) + hdr.code_len > p.payload.size()) {
        return {};
    }
    return std::string(reinterpret_cast<const char*>(p.payload.data() + sizeof(GpuCreateShaderModulePayload)),
                       hdr.code_len);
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

    explicit Harness(bool defer_gpu_objects = false, uint32_t features = 0u)
        : arena(os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere) {
        reset_guest_runtime();
        com::reset_com_bridge();
        dx::reset_for_tests();
        dg::reset_sret_stats();
        com::set_guest_memory(&arena);
        CHECK(register_lifted_functions(kFunctions));
        CHECK(create_guest_thread(arena, 512 * 1024, thread));
        CHECK(dx::register_d3d12_xs_exports() == 3);
        scratch_base =
            arena.virtual_alloc(0, 256u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        scratch_cursor = scratch_base;
        CHECK(scratch_base != 0);
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = defer_gpu_objects;
        opts.bridge.features = features;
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
        CHECK(target != 0);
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

    uint64_t create_list(uint64_t dev, uint64_t alloc) {
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(
                  vcall(dev, 12, {0, 0, alloc, 0, put(dg::IID_ID3D12GraphicsCommandList), out})) == 0);
        uint64_t l = 0;
        CHECK(com::read_guest(out, l));
        CHECK(static_cast<int32_t>(vcall(l, 9)) == 0);
        return l;
    }

    uint64_t create_committed(uint64_t dev, const dg::GuestResourceDesc& desc, uint32_t initial_state = 0x400) {
        dg::GuestHeapProperties hp{};
        hp.Type = 1;  // DEFAULT
        const uint64_t out = put<uint64_t>(0);
        CHECK(static_cast<int32_t>(
                  vcall(dev, 27, {put(hp), 0, put(desc), initial_state, 0, put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t r = 0;
        CHECK(com::read_guest(out, r));
        return r;
    }

    void execute(uint64_t queue, std::initializer_list<uint64_t> lists) {
        std::vector<uint64_t> arr(lists.begin(), lists.end());
        const uint64_t va = put_bytes(arr.data(), arr.size() * 8u);
        vcall(queue, 35 /* ExecuteCommandListsX */, {arr.size(), va, 0, 0});
    }

    void release(uint64_t obj) {
        if (obj != 0) {
            vcall(obj, 2);
        }
    }
};

template <typename T>
T* host_of(uint64_t guest_ptr) {
    com::detail::Resolved r;
    if (!com::detail::lookup_interface(guest_ptr, &r)) {
        return nullptr;
    }
    return static_cast<T*>(r.object.get());
}

dg::GuestResourceDesc tex2d_desc(uint32_t w, uint32_t h, pso::DxgiFormat fmt, uint32_t flags,
                                 uint32_t samples = 1, uint16_t mips = 1, uint16_t layers = 1) {
    dg::GuestResourceDesc d{};
    d.Dimension = dg::ResourceDimension::Texture2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = layers;
    d.MipLevels = mips;
    d.Format = static_cast<uint32_t>(fmt);
    d.SampleCount = samples;
    d.Flags = flags;
    return d;
}

// -------------------------------------------------------------------------------------------------
// R5 Bug 1a: DenyShaderResource on depth+UAV, depth+stencil, and MSAA textures must NOT strip
// GpuTextureUsage::TextureBinding needed by internal depth-twin copy-in / MSAA resolve shaders.
// -------------------------------------------------------------------------------------------------
void test_bug1a_deny_shader_resource_preserves_texture_binding() {
    using D = pso::DxgiFormat;
    namespace RF = dg::ResourceFlags;

    for (const bool defer : {false, true}) {
        Harness h(/*defer_gpu_objects=*/defer);
        const uint64_t dev = h.create_device();
        const uint64_t q = h.create_queue(dev);
        const uint64_t alloc = h.create_allocator(dev);
        const uint64_t list = h.create_list(dev, alloc);

        const uint64_t depth_uav = h.create_committed(
            dev, tex2d_desc(64, 64, D::D32_FLOAT,
                            RF::AllowDepthStencil | RF::AllowUnorderedAccess | RF::DenyShaderResource));
        const uint64_t depth_s8 = h.create_committed(
            dev, tex2d_desc(64, 64, D::D32_FLOAT_S8X24_UINT, RF::AllowDepthStencil | RF::DenyShaderResource));
        const uint64_t msaa_depth = h.create_committed(
            dev, tex2d_desc(32, 32, D::D32_FLOAT, RF::AllowDepthStencil | RF::DenyShaderResource, 4));
        const uint64_t dst_depth = h.create_committed(
            dev, tex2d_desc(32, 32, D::D32_FLOAT, RF::AllowDepthStencil));
        const uint64_t msaa_color = h.create_committed(
            dev, tex2d_desc(32, 32, D::R8G8B8A8_UNORM, RF::AllowRenderTarget | RF::DenyShaderResource, 4));
        const uint64_t dst_color = h.create_committed(
            dev, tex2d_desc(32, 32, D::R8G8B8A8_UNORM, RF::AllowRenderTarget));

        // Use all of them in a command list so deferred CreateTexture2 packets materialize.
        CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
        h.vcall(list, 19 /* ResolveSubresource */,
                {dst_depth, 0, msaa_depth, 0, static_cast<uint32_t>(D::D32_FLOAT)});
        h.vcall(list, 19 /* ResolveSubresource */,
                {dst_color, 0, msaa_color, 0, static_cast<uint32_t>(D::R8G8B8A8_UNORM)});
        h.vcall(list, 17 /* CopyResource */, {depth_s8, depth_s8});  // no-op self copy
        // Copy depth_uav -> a matching depth destination so depth_uav materializes.
        const uint64_t depth_copy_dst = h.create_committed(
            dev, tex2d_desc(64, 64, D::D32_FLOAT, RF::AllowDepthStencil));
        const uint64_t depth_s8_dst = h.create_committed(
            dev, tex2d_desc(64, 64, D::D32_FLOAT_S8X24_UINT, RF::AllowDepthStencil));
        h.vcall(list, 17 /* CopyResource */, {depth_copy_dst, depth_uav});
        h.vcall(list, 17 /* CopyResource */, {depth_s8_dst, depth_s8});
        CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);

        const auto snap = dg::inspect_command_list_state(host_of<dg::CommandList>(list));
        CHECK(snap.resolves_emitted == 2u);
        CHECK(snap.resolves_fallback == 0u);

        h.execute(q, {list});

        const uint32_t want_ids[] = {
            host_of<dg::Resource>(depth_uav)->id(),
            host_of<dg::Resource>(depth_s8)->id(),
            host_of<dg::Resource>(msaa_depth)->id(),
            host_of<dg::Resource>(msaa_color)->id(),
        };
        const auto pkts = parse_packets(h.captured);
        for (const uint32_t want : want_ids) {
            bool found = false;
            for (const Packet& pk : pkts) {
                if (pk.opcode == GpuOpcode::CreateTexture2) {
                    const auto ct = payload_as<GpuCreateTexture2Payload>(pk);
                    if (ct.id == want) {
                        found = true;
                        CHECK((ct.usage_flags & GpuTextureUsage::TextureBinding) != 0u);
                    }
                }
            }
            CHECK(found);
        }

        h.release(depth_s8_dst);
        h.release(depth_copy_dst);
        h.release(dst_color);
        h.release(msaa_color);
        h.release(dst_depth);
        h.release(msaa_depth);
        h.release(depth_s8);
        h.release(depth_uav);
        h.release(list);
        h.release(alloc);
        h.release(q);
        h.release(dev);
    }
}

// -------------------------------------------------------------------------------------------------
// R5 Bug 1b & 1c: storage_format == 0 defaults cleanly (never rejected/dropped) AND
// Depth24PlusStencil8 fallback for D32_FLOAT_S8X24_UINT preserves float32 bitcast encoding.
// -------------------------------------------------------------------------------------------------
void test_bug1b_1c_depth_twin_storage_format_zero_and_d32s8_fallback() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    const uint8_t d24s8 = static_cast<uint8_t>(F::Depth24PlusStencil8);
    const uint8_t d32fs8 = static_cast<uint8_t>(F::Depth32FloatStencil8);
    const uint8_t r32u = static_cast<uint8_t>(F::R32Uint);
    const uint8_t r32f = static_cast<uint8_t>(F::R32Float);

    // 1b: resolve_depth_twin_storage_format defaults 0 cleanly: R32Float for depth planes
    // (including 16-bit UNORM depth UAVs, which carry floating-point [0,1] data) and R32Uint for stencil.
    CHECK(bridge::resolve_depth_twin_storage_format(0u, false, false) == r32f);
    CHECK(bridge::resolve_depth_twin_storage_format(0u, false, true) == r32f);
    CHECK(bridge::resolve_depth_twin_storage_format(0u, true, false) == r32u);
    CHECK(bridge::resolve_depth_twin_storage_format(r32u, false, false) == r32u);

    // 1b: plan_depth_twin_redirect with layout.storage_format == 0 succeeds for depth & stencil.
    GpuBindGroupLayoutEntry layout{};
    layout.binding = 0;
    layout.visibility = GpuShaderStageBits::Compute;
    layout.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    layout.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
    layout.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    layout.storage_format = 0u;  // unset!

    GpuTextureViewDesc depth_view{};
    depth_view.aspect = static_cast<uint8_t>(GpuTextureAspect::DepthOnly);
    depth_view.base_mip_level = 0;
    depth_view.mip_level_count = 1;
    depth_view.base_array_layer = 0;
    depth_view.array_layer_count = 1;

    // D32_FLOAT with storage_format == 0 -> R32Float + Float32 encoding.
    const auto p_d32 = bridge::plan_depth_twin_redirect(
        layout, D::D32_FLOAT, F::Depth32Float, 128, 64, 1, 1, 1, GpuTextureDimension::Dim2D, depth_view, 0u);
    CHECK(p_d32.supported);
    CHECK(!p_d32.stencil);
    CHECK(p_d32.storage_format == r32f);
    CHECK(p_d32.encoding == bridge::DepthTwinEncoding::Float32);

    // D32_FLOAT_S8X24_UINT without Depth32FloatStencil8 feature (fallback Depth24PlusStencil8) + storage_format == 0.
    const auto p_d32s8_fallback = bridge::plan_depth_twin_redirect(
        layout, D::D32_FLOAT_S8X24_UINT, F::Depth24PlusStencil8, 128, 64, 1, 1, 1, GpuTextureDimension::Dim2D,
        depth_view, /*features=*/0u);
    CHECK(p_d32s8_fallback.supported);
    CHECK(p_d32s8_fallback.depth_format == d24s8);
    CHECK(p_d32s8_fallback.storage_format == r32f);
    CHECK(p_d32s8_fallback.encoding == bridge::DepthTwinEncoding::Float32);

    // Stencil plane with storage_format == 0 -> R32Uint.
    GpuTextureViewDesc stencil_view = depth_view;
    stencil_view.aspect = static_cast<uint8_t>(GpuTextureAspect::StencilOnly);
    const auto p_stencil = bridge::plan_depth_twin_redirect(
        layout, D::D32_FLOAT_S8X24_UINT, F::Depth24PlusStencil8, 128, 64, 1, 1, 1, GpuTextureDimension::Dim2D,
        stencil_view, /*features=*/0u);
    CHECK(p_stencil.supported);
    CHECK(p_stencil.stencil);
    CHECK(p_stencil.storage_format == r32u);

    // D16_UNORM_S8_UINT with storage_format == 0 -> R32Float (UNORM depth UAV is float) + Unorm16 encoding.
    const auto p_d16s8 = bridge::plan_depth_twin_redirect(
        layout, D::D16_UNORM_S8_UINT, F::Depth24PlusStencil8, 128, 64, 1, 1, 1, GpuTextureDimension::Dim2D,
        depth_view, /*features=*/0u);
    CHECK(p_d16s8.supported);
    CHECK(p_d16s8.depth_unorm16);
    CHECK(p_d16s8.storage_format == r32f);
    CHECK(p_d16s8.encoding == bridge::DepthTwinEncoding::Unorm16);

    // Explicit unsupported format (Rgba8Unorm) must still be rejected.
    GpuBindGroupLayoutEntry bad_layout = layout;
    bad_layout.storage_format = static_cast<uint8_t>(F::Rgba8Unorm);
    const auto p_bad = bridge::plan_depth_twin_redirect(
        bad_layout, D::D32_FLOAT, F::Depth32Float, 128, 64, 1, 1, 1, GpuTextureDimension::Dim2D, depth_view, 0u);
    CHECK(!p_bad.supported);

    // 1c: D32_FLOAT_S8X24_UINT (and typeless family) on Depth24PlusStencil8 fallback must encode/decode
    // as IEEE float32 bitcast, NOT 24-bit unorm (16777215.0)!
    CHECK(bridge::classify_depth_twin_encoding(D::D32_FLOAT_S8X24_UINT, d24s8) == bridge::DepthTwinEncoding::Float32);
    CHECK(bridge::classify_depth_twin_encoding(D::R32G8X24_TYPELESS, d24s8) == bridge::DepthTwinEncoding::Float32);
    CHECK(bridge::classify_depth_twin_encoding(D::R32_FLOAT_X8X24_TYPELESS, d24s8) ==
          bridge::DepthTwinEncoding::Float32);
    CHECK(bridge::classify_depth_twin_encoding(D::D32_FLOAT_S8X24_UINT, d32fs8) == bridge::DepthTwinEncoding::Float32);
    CHECK(bridge::classify_depth_twin_encoding(D::D24_UNORM_S8_UINT, d24s8) == bridge::DepthTwinEncoding::Unorm24);
    CHECK(bridge::classify_depth_twin_encoding(D::D16_UNORM_S8_UINT, d24s8) == bridge::DepthTwinEncoding::Unorm16);

    const std::string in_d32s8_fb = bridge::depth_twin_in_wgsl(d24s8, r32u, D::D32_FLOAT_S8X24_UINT);
    const std::string out_d32s8_fb = bridge::depth_twin_out_wgsl(d24s8, r32u, D::D32_FLOAT_S8X24_UINT);
    CHECK(in_d32s8_fb.find("bitcast<u32>(d)") != std::string::npos);
    CHECK(in_d32s8_fb.find("16777215.0") == std::string::npos);
    CHECK(out_d32s8_fb.find("bitcast<f32>(v.x)") != std::string::npos);
    CHECK(out_d32s8_fb.find("clamp(bitcast<f32>(v.x), 0.0, 1.0)") != std::string::npos);
    CHECK(out_d32s8_fb.find("16777215.0") == std::string::npos);

    // D24_UNORM_S8_UINT on Depth24PlusStencil8 still uses 24-bit unorm.
    const std::string in_d24 = bridge::depth_twin_in_wgsl(d24s8, r32u, D::D24_UNORM_S8_UINT);
    const std::string out_d24 = bridge::depth_twin_out_wgsl(d24s8, r32u, D::D24_UNORM_S8_UINT);
    CHECK(in_d24.find("16777215.0") != std::string::npos);
    CHECK(out_d24.find("16777215.0") != std::string::npos);

    // Stencil plane masks to 8 bits and iterates bits 0..7 accurately.
    const std::string st_in = bridge::stencil_twin_in_wgsl(r32u);
    CHECK(st_in.find("& 0xFFu") != std::string::npos);
    for (uint32_t bit = 0; bit < 8; ++bit) {
        const std::string st_out = bridge::stencil_twin_out_wgsl(bit);
        CHECK(st_out.find(std::to_string(1u << bit) + "u") != std::string::npos);
    }

    // plan_st_spill_depth_twin with declared_storage_format == 0 and D32_FLOAT_S8X24_UINT fallback.
    const auto sp_plan = bridge::plan_st_spill_depth_twin(
        D::D32_FLOAT_S8X24_UINT, F::Depth24PlusStencil8, static_cast<uint8_t>(GpuTextureAspect::DepthOnly), 0u, false,
        0u);
    CHECK(sp_plan.supported);
    CHECK(sp_plan.twin_format == r32f);
    CHECK(sp_plan.encoding == bridge::DepthTwinEncoding::Float32);
}

// -------------------------------------------------------------------------------------------------
// R5 Bug 1d: CopyResource, CopyTextureRegion, ResolveSubresource, and ClearDepthStencilView must
// propagate depth writes into `bridge_.depth_twin_` (not just `aux.depth_twin`).
// -------------------------------------------------------------------------------------------------
void test_bug1d_copy_and_resolve_propagate_to_bridge_depth_twin() {
    using D = pso::DxgiFormat;
    namespace RF = dg::ResourceFlags;

    Harness h(/*defer_gpu_objects=*/true);
    const uint64_t dev_ptr = h.create_device();
    const uint64_t q = h.create_queue(dev_ptr);
    const uint64_t alloc = h.create_allocator(dev_ptr);
    const uint64_t list_ptr = h.create_list(dev_ptr, alloc);
    auto* dev = host_of<dg::Device>(dev_ptr);
    auto* list = host_of<dg::CommandList>(list_ptr);

    // Register a compute shader + layout binding u0 as a depth storage twin (R32Float, Dim2DArray).
    constexpr uint64_t kCsHash = 0xD3977101ull;
    dev->state_bridge().register_shader_module(kCsHash, 777);

    d3d::RootSignatureDesc rs_desc{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Uav;
    range.num_descriptors = 1;
    rp.ranges.push_back(range);
    rs_desc.parameters.push_back(rp);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rs_desc, &rs).ok());

    bridge::PipelineLayoutDesc pl_desc{};
    bridge::GroupLayoutDesc grp{};
    bridge::LayoutBinding lb{};
    lb.entry.binding = 0;
    lb.entry.visibility = GpuShaderStageBits::Compute;
    lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    lb.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
    lb.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray);
    lb.entry.storage_format = static_cast<uint8_t>(pso::WgpuTextureFormat::R32Float);
    lb.join.binding = 0;
    lb.join.register_class = d3d::DescriptorRangeType::Uav;
    lb.join.shader_register = 0;
    lb.join.register_space = 0;
    grp.bindings.push_back(lb);
    pl_desc.groups.push_back(grp);
    dev->state_bridge().register_pipeline_layout(kCsHash, 0, pl_desc);

    pso::D3D12ComputePsoDesc cs_desc{};
    cs_desc.cs = kCsHash;
    auto cs_pso = dev->state_bridge().create_compute_pipeline_state(cs_desc, &rs);
    CHECK(static_cast<bool>(cs_pso));

    // Create 2-layer 32x32 D32_FLOAT target, a 2-layer 32x32 D32_FLOAT copy source, and a 4x MSAA D32_FLOAT source.
    const uint64_t depth_dst = h.create_committed(
        dev_ptr, tex2d_desc(32, 32, D::D32_FLOAT, RF::AllowDepthStencil | RF::AllowUnorderedAccess, 1, 1, 2));
    const uint64_t depth_src = h.create_committed(
        dev_ptr, tex2d_desc(32, 32, D::D32_FLOAT, RF::AllowDepthStencil, 1, 1, 2));
    const uint64_t depth_msaa = h.create_committed(
        dev_ptr, tex2d_desc(32, 32, D::D32_FLOAT, RF::AllowDepthStencil, 4, 1, 2));
    const uint32_t dst_id = host_of<dg::Resource>(depth_dst)->id();

    // Create a shader-visible UAV heap with a 2D-array UAV of depth_dst (covering layers 0 & 1).
    d3d::DescriptorHeapDesc heap_desc{};
    heap_desc.type = d3d::DescriptorHeapType::CbvSrvUav;
    heap_desc.num_descriptors = 2;
    heap_desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* uav_heap = nullptr;
    CHECK(dev->heaps().create_heap(heap_desc, &uav_heap) == d3d::Status::Ok && uav_heap != nullptr);

    d3d::ViewDesc uav_desc{};
    uav_desc.format = static_cast<uint32_t>(D::R32_FLOAT);
    uav_desc.dimension = d3d::ViewDimension::Texture2DArray;
    uav_desc.first_mip = 0;
    uav_desc.first_array_slice = 0;
    uav_desc.array_size = 2;
    CHECK(dev->heaps().create_unordered_access_view(dst_id, 0, &uav_desc, uav_heap->cpu_handle(0)) == d3d::Status::Ok);

    // Open command list and dispatch compute shader -> copies in both layers 0 and 1, leaving bridge_.depth_twin_ Synced!
    CHECK(static_cast<int32_t>(h.vcall(list_ptr, 10 /* Reset */, {alloc, 0})) == 0);
    auto& br = const_cast<bridge::CommandListBridge&>(list->bridge_state());
    d3d::DescriptorHeap* heaps_arr[1] = {uav_heap};
    CHECK(br.SetDescriptorHeaps(1, heaps_arr) == d3d::Status::Ok);
    CHECK(br.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    br.SetComputePipelineState(cs_pso.get());
    CHECK(br.SetComputeRootDescriptorTable(0, uav_heap->gpu_handle(0)) == d3d::Status::Ok);
    br.Dispatch(4, 4, 1);

    const bridge::DepthTwinTracker* bridge_dt = dg::inspect_command_list_bridge_depth_twin(list);
    CHECK(bridge_dt != nullptr);
    const uint64_t copies_in_1 = br.stats().depth_twin_copies_in;
    CHECK(copies_in_1 == 2u);
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 0));
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 1));

    // 1) CopyResource targeting depth_dst -> must stale BOTH layers in bridge_.depth_twin_!
    h.vcall(list_ptr, 17 /* CopyResource */, {depth_dst, depth_src});
    CHECK(bridge_dt->needs_copy_in(dst_id, 0, 0));
    CHECK(bridge_dt->needs_copy_in(dst_id, 0, 1));

    // Subsequent compute dispatch must re-emit depth->twin copy-in for both layers!
    br.Dispatch(4, 4, 1);
    CHECK(br.stats().depth_twin_copies_in == copies_in_1 + 2u);
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 0));
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 1));

    // 2) CopyTextureRegion targeting ONLY slice 1 -> stales slice 1 in bridge_.depth_twin_, keeps slice 0 Synced!
    dg::GuestTextureCopyLocation dst_loc{};
    dst_loc.pResource = depth_dst;
    dst_loc.Type = 0;  // subresource index
    dst_loc.PlacedFootprint.Offset = 1;  // mip 0, layer 1
    dg::GuestTextureCopyLocation src_loc{};
    src_loc.pResource = depth_src;
    src_loc.Type = 0;
    src_loc.PlacedFootprint.Offset = 1;
    h.vcall(list_ptr, 16 /* CopyTextureRegion */, {h.put(dst_loc), 0, 0, 0, h.put(src_loc), 0});
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 0));
    CHECK(bridge_dt->needs_copy_in(dst_id, 0, 1));

    // Re-sync slice 1 via dispatch (only 1 copy-in should happen!).
    const uint64_t copies_in_2 = br.stats().depth_twin_copies_in;
    br.Dispatch(4, 4, 1);
    CHECK(br.stats().depth_twin_copies_in == copies_in_2 + 1u);
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 0));
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 1));

    // 3) ResolveSubresource targeting ONLY slice 0 -> stales slice 0 in bridge_.depth_twin_, keeps slice 1 Synced!
    h.vcall(list_ptr, 19 /* ResolveSubresource */,
            {depth_dst, 0, depth_msaa, 0, static_cast<uint32_t>(D::D32_FLOAT)});
    CHECK(bridge_dt->needs_copy_in(dst_id, 0, 0));
    CHECK(!bridge_dt->needs_copy_in(dst_id, 0, 1));

    CHECK(static_cast<int32_t>(h.vcall(list_ptr, 9 /* Close */)) == 0);
    h.execute(q, {list_ptr});

    h.release(depth_msaa);
    h.release(depth_src);
    h.release(depth_dst);
    h.release(list_ptr);
    h.release(alloc);
    h.release(q);
    h.release(dev_ptr);
}

// -------------------------------------------------------------------------------------------------
// R5 Bug 3a, 3b, 3c:
//  - 3a: Depth MSAA resolve sets valid stencil_front.compare = Always and stencil_back.compare = Always
//  - 3b: Integer MSAA resolves (R32Uint, Rgba8Uint, Rg16Sint, Rgba8Sint) emit u32/i32 shaders + layouts
//  - 3c: Non-RT CopyDst destinations resolve via bounded LRU scratch RT + CopyTexture
// -------------------------------------------------------------------------------------------------
void test_bug3_msaa_resolve_depth_stencil_int_and_scratch_copy() {
    using D = pso::DxgiFormat;
    using F = pso::WgpuTextureFormat;
    namespace RF = dg::ResourceFlags;

    // Without Depth32FloatStencil8 feature so D32_FLOAT_S8X24_UINT exercises the Depth24PlusStencil8 fallback!
    Harness h(/*defer_gpu_objects=*/false, /*features=*/0u);
    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);

    // 3a: Depth MSAA sources & destinations (D32_FLOAT and D32_FLOAT_S8X24_UINT).
    const uint64_t msaa_d32 = h.create_committed(dev, tex2d_desc(32, 32, D::D32_FLOAT, RF::AllowDepthStencil, 4));
    const uint64_t dst_d32 = h.create_committed(dev, tex2d_desc(32, 32, D::D32_FLOAT, RF::AllowDepthStencil));
    const uint64_t msaa_d32s8 =
        h.create_committed(dev, tex2d_desc(32, 32, D::D32_FLOAT_S8X24_UINT, RF::AllowDepthStencil, 4));
    const uint64_t dst_d32s8 =
        h.create_committed(dev, tex2d_desc(32, 32, D::D32_FLOAT_S8X24_UINT, RF::AllowDepthStencil));

    // 3b: Integer MSAA sources & destinations (R32_UINT, R8G8B8A8_UINT, R16G16_SINT, R8G8B8A8_SINT).
    const uint64_t msaa_r32u = h.create_committed(dev, tex2d_desc(32, 32, D::R32_UINT, RF::AllowRenderTarget, 4));
    const uint64_t dst_r32u = h.create_committed(dev, tex2d_desc(32, 32, D::R32_UINT, RF::AllowRenderTarget));
    const uint64_t msaa_rgba8u =
        h.create_committed(dev, tex2d_desc(32, 32, D::R8G8B8A8_UINT, RF::AllowRenderTarget, 4));
    const uint64_t dst_rgba8u =
        h.create_committed(dev, tex2d_desc(32, 32, D::R8G8B8A8_UINT, RF::AllowRenderTarget));
    const uint64_t msaa_rg16s = h.create_committed(dev, tex2d_desc(32, 32, D::R16G16_SINT, RF::AllowRenderTarget, 4));
    const uint64_t dst_rg16s = h.create_committed(dev, tex2d_desc(32, 32, D::R16G16_SINT, RF::AllowRenderTarget));
    const uint64_t msaa_rgba8s =
        h.create_committed(dev, tex2d_desc(32, 32, D::R8G8B8A8_SINT, RF::AllowRenderTarget, 4));
    const uint64_t dst_rgba8s =
        h.create_committed(dev, tex2d_desc(32, 32, D::R8G8B8A8_SINT, RF::AllowRenderTarget));

    // 3c: Non-RT CopyDst destinations (Flags = 0) for color float, color uint, and depth!
    const uint64_t msaa_rgba8 =
        h.create_committed(dev, tex2d_desc(32, 32, D::R8G8B8A8_UNORM, RF::AllowRenderTarget, 4));
    const uint64_t non_rt_rgba8 = h.create_committed(dev, tex2d_desc(64, 64, D::R8G8B8A8_UNORM, 0u, 1, 2, 2));
    const uint64_t non_rt_rgba8u = h.create_committed(dev, tex2d_desc(32, 32, D::R8G8B8A8_UINT, 0u));
    const uint64_t non_ds_d32 = h.create_committed(dev, tex2d_desc(32, 32, D::D32_FLOAT, 0u));

    const size_t before_resolve = h.captured.size();
    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);

    // 3a resolves (2)
    h.vcall(list, 19, {dst_d32, 0, msaa_d32, 0, static_cast<uint32_t>(D::D32_FLOAT)});
    h.vcall(list, 19, {dst_d32s8, 0, msaa_d32s8, 0, static_cast<uint32_t>(D::D32_FLOAT_S8X24_UINT)});
    // 3b integer resolves (4)
    h.vcall(list, 19, {dst_r32u, 0, msaa_r32u, 0, static_cast<uint32_t>(D::R32_UINT)});
    h.vcall(list, 19, {dst_rgba8u, 0, msaa_rgba8u, 0, static_cast<uint32_t>(D::R8G8B8A8_UINT)});
    h.vcall(list, 19, {dst_rg16s, 0, msaa_rg16s, 0, static_cast<uint32_t>(D::R16G16_SINT)});
    h.vcall(list, 19, {dst_rgba8s, 0, msaa_rgba8s, 0, static_cast<uint32_t>(D::R8G8B8A8_SINT)});
    // 3c non-RT CopyDst resolves (4, including a second RGBA8_UNORM 32x32 to verify scratch RT reuse!)
    // subresource 3 on 64x64 2-mip 2-layer -> mip 1 (32x32), layer 1!
    h.vcall(list, 19, {non_rt_rgba8, 3, msaa_rgba8, 0, static_cast<uint32_t>(D::R8G8B8A8_UNORM)});
    h.vcall(list, 19, {non_rt_rgba8, 1, msaa_rgba8, 0, static_cast<uint32_t>(D::R8G8B8A8_UNORM)});
    h.vcall(list, 19, {non_rt_rgba8u, 0, msaa_rgba8u, 0, static_cast<uint32_t>(D::R8G8B8A8_UINT)});
    h.vcall(list, 19, {non_ds_d32, 0, msaa_d32, 0, static_cast<uint32_t>(D::D32_FLOAT)});

    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    const auto snap = dg::inspect_command_list_state(host_of<dg::CommandList>(list));
    CHECK(snap.resolves_emitted == 10u);
    CHECK(snap.resolves_fallback == 0u);

    h.execute(q, {list});
    const auto pkts = parse_packets(h.captured, before_resolve);

    const uint8_t kAlways = static_cast<uint8_t>(pso::WgpuCompareFunction::Always);
    bool saw_depth_d32_pipe = false;
    bool saw_depth_d24s8_pipe = false;
    bool saw_r32u_pipe = false;
    bool saw_rgba8u_pipe = false;
    bool saw_rg16s_pipe = false;
    bool saw_rgba8s_pipe = false;
    bool saw_uint_fs = false;
    bool saw_sint_fs = false;
    bool saw_uint_bgl = false;
    bool saw_sint_bgl = false;
    uint32_t scratch_rgba8_creates = 0;
    uint32_t scratch_rgba8_id = 0;
    uint32_t scratch_rgba8u_id = 0;
    uint32_t scratch_d32_id = 0;

    const uint32_t non_rt_rgba8_id = host_of<dg::Resource>(non_rt_rgba8)->id();
    const uint32_t non_rt_rgba8u_id = host_of<dg::Resource>(non_rt_rgba8u)->id();
    const uint32_t non_ds_d32_id = host_of<dg::Resource>(non_ds_d32)->id();

    for (const Packet& pk : pkts) {
        if (pk.opcode == GpuOpcode::CreateShaderModule) {
            const std::string wgsl = shader_wgsl(pk);
            if (wgsl.find("texture_multisampled_2d<u32>") != std::string::npos &&
                wgsl.find("textureLoad(src, vec2<i32>(pos.xy), 0)") != std::string::npos) {
                saw_uint_fs = true;
            }
            if (wgsl.find("texture_multisampled_2d<i32>") != std::string::npos &&
                wgsl.find("textureLoad(src, vec2<i32>(pos.xy), 0)") != std::string::npos) {
                saw_sint_fs = true;
            }
        } else if (pk.opcode == GpuOpcode::CreateBindGroupLayout &&
                   pk.payload.size() >= sizeof(GpuCreateBindGroupLayoutPayload) + sizeof(GpuBindGroupLayoutEntry)) {
            GpuBindGroupLayoutEntry e{};
            std::memcpy(&e, pk.payload.data() + sizeof(GpuCreateBindGroupLayoutPayload), sizeof(e));
            if (e.type == static_cast<uint8_t>(GpuBindingLayoutType::Texture) &&
                (e.flags & GpuBindGroupLayoutEntryFlags::Multisampled) != 0u) {
                if (e.binding_type == static_cast<uint8_t>(GpuTextureSampleType::Uint)) {
                    saw_uint_bgl = true;
                } else if (e.binding_type == static_cast<uint8_t>(GpuTextureSampleType::Sint)) {
                    saw_sint_bgl = true;
                }
            }
        } else if (pk.opcode == GpuOpcode::CreateRenderPipeline2) {
            const auto rp = payload_as<GpuCreateRenderPipeline2Payload>(pk);
            if (rp.key.color_target_count == 0) {
                // 3a: EVERY depth resolve pipeline must have valid stencil compare = Always (8)!
                CHECK(rp.key.depth_stencil.depth_compare == kAlways);
                CHECK(rp.key.depth_stencil.depth_write_enabled == 1u);
                CHECK(rp.key.depth_stencil.stencil_front.compare == kAlways);
                CHECK(rp.key.depth_stencil.stencil_back.compare == kAlways);
                if (rp.key.depth_stencil.format == static_cast<uint8_t>(F::Depth32Float)) {
                    saw_depth_d32_pipe = true;
                } else if (rp.key.depth_stencil.format == static_cast<uint8_t>(F::Depth24PlusStencil8)) {
                    saw_depth_d24s8_pipe = true;
                }
            } else if (rp.key.color_target_count == 1) {
                const uint8_t cf = rp.key.color_targets[0].format;
                if (cf == static_cast<uint8_t>(F::R32Uint)) {
                    saw_r32u_pipe = true;
                    CHECK(rp.key.color_targets[0].blend_enabled == 0u);
                } else if (cf == static_cast<uint8_t>(F::Rgba8Uint)) {
                    saw_rgba8u_pipe = true;
                    CHECK(rp.key.color_targets[0].blend_enabled == 0u);
                } else if (cf == static_cast<uint8_t>(F::Rg16Sint)) {
                    saw_rg16s_pipe = true;
                    CHECK(rp.key.color_targets[0].blend_enabled == 0u);
                } else if (cf == static_cast<uint8_t>(F::Rgba8Sint)) {
                    saw_rgba8s_pipe = true;
                    CHECK(rp.key.color_targets[0].blend_enabled == 0u);
                }
            }
        } else if (pk.opcode == GpuOpcode::CreateTexture2) {
            const auto ct = payload_as<GpuCreateTexture2Payload>(pk);
            if (ct.usage_flags == (GpuTextureUsage::RenderAttachment | GpuTextureUsage::CopySrc) &&
                ct.width == 32 && ct.height == 32 && ct.sample_count == 1) {
                if (ct.format == static_cast<uint8_t>(F::Rgba8Unorm)) {
                    ++scratch_rgba8_creates;
                    scratch_rgba8_id = ct.id;
                } else if (ct.format == static_cast<uint8_t>(F::Rgba8Uint)) {
                    scratch_rgba8u_id = ct.id;
                } else if (ct.format == static_cast<uint8_t>(F::Depth32Float)) {
                    scratch_d32_id = ct.id;
                }
            }
        }
    }

    CHECK(saw_depth_d32_pipe && saw_depth_d24s8_pipe);
    CHECK(saw_uint_fs && saw_sint_fs && saw_uint_bgl && saw_sint_bgl);
    CHECK(saw_r32u_pipe && saw_rgba8u_pipe && saw_rg16s_pipe && saw_rgba8s_pipe);
    // Scratch RT reuse: two RGBA8_UNORM 32x32 resolves created only ONE scratch RT!
    CHECK(scratch_rgba8_creates == 1u);
    CHECK(scratch_rgba8_id != 0u && scratch_rgba8u_id != 0u && scratch_d32_id != 0u);

    // Verify BeginRenderPass never targeted the non-RT dsts directly, and CopyTexture copied scratch -> dst!
    uint32_t copy_rgba8_count = 0;
    bool copy_rgba8_mip1_layer1 = false;
    bool copy_rgba8u_seen = false;
    bool copy_d32_seen = false;
    for (const Packet& pk : pkts) {
        if (pk.opcode == GpuOpcode::BeginRenderPass) {
            const auto rp = payload_as<GpuBeginRenderPassPayload>(pk);
            if (rp.color_count == 1) {
                CHECK(rp.color[0].texture_id != non_rt_rgba8_id);
                CHECK(rp.color[0].texture_id != non_rt_rgba8u_id);
            } else {
                CHECK(rp.depth_stencil.texture_id != non_ds_d32_id);
            }
        } else if (pk.opcode == static_cast<GpuOpcode>(kGpuOpcodeCopyTexture)) {
            const auto cp = payload_as<GpuCopyTexturePayload>(pk);
            if (cp.src_id == scratch_rgba8_id && cp.dst_id == non_rt_rgba8_id && cp.width == 32 && cp.height == 32) {
                ++copy_rgba8_count;
                if (cp.dst_mip == 1u && cp.dst_z == 1u) {
                    copy_rgba8_mip1_layer1 = true;
                }
            } else if (cp.src_id == scratch_rgba8u_id && cp.dst_id == non_rt_rgba8u_id && cp.width == 32 &&
                       cp.height == 32) {
                copy_rgba8u_seen = true;
            } else if (cp.src_id == scratch_d32_id && cp.dst_id == non_ds_d32_id && cp.width == 32 &&
                       cp.height == 32) {
                copy_d32_seen = true;
            }
        }
    }
    CHECK(copy_rgba8_count == 2u);
    CHECK(copy_rgba8_mip1_layer1 && copy_rgba8u_seen && copy_d32_seen);

    h.release(non_ds_d32);
    h.release(non_rt_rgba8u);
    h.release(non_rt_rgba8);
    h.release(msaa_rgba8);
    h.release(dst_rgba8s);
    h.release(msaa_rgba8s);
    h.release(dst_rg16s);
    h.release(msaa_rg16s);
    h.release(dst_rgba8u);
    h.release(msaa_rgba8u);
    h.release(dst_r32u);
    h.release(msaa_r32u);
    h.release(dst_d32s8);
    h.release(msaa_d32s8);
    h.release(dst_d32);
    h.release(msaa_d32);
    h.release(list);
    h.release(alloc);
    h.release(q);
    h.release(dev);
}

// -------------------------------------------------------------------------------------------------
// Bounded LRU scratch cache test: verify MsaaResolveCache stays bounded at kMaxScratchTextures (16).
// -------------------------------------------------------------------------------------------------
void test_bug3c_scratch_cache_bounded_lru() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts{};
    auto next_id = std::make_shared<std::atomic<uint32_t>>(5000u);
    opts.id_allocator = [next_id]() { return next_id->fetch_add(1u); };
    bridge::StateBridgeDevice dev_bridge(heaps, opts, &states);

    dg::MsaaResolveCache cache{};
    std::mutex mu;
    dg::MsaaResolveCallbacks cb{
        [next_id]() { return next_id->fetch_add(1u); },
        [](const gpu::CommandEncoder&) {},
    };

    gpu::CommandEncoder enc;
    for (uint32_t i = 0; i < 20; ++i) {
        const uint32_t w = 16u + i * 4u;
        const uint32_t src_id = 100u + i * 2u;
        const uint32_t dst_id = 101u + i * 2u;
        bridge::TextureInfo src_ti{pso::DxgiFormat::R8G8B8A8_UNORM, w, 16, 1, 1, 4, GpuTextureDimension::Dim2D, false};
        src_ti.render_target = true;
        src_ti.created_format = pso::WgpuTextureFormat::Rgba8Unorm;
        bridge::TextureInfo dst_ti{pso::DxgiFormat::R8G8B8A8_UNORM, w, 16, 1, 1, 1, GpuTextureDimension::Dim2D, false};
        dst_ti.created_format = pso::WgpuTextureFormat::Rgba8Unorm;
        dev_bridge.register_texture(src_id, src_ti);
        dev_bridge.register_texture(dst_id, dst_ti);

        CHECK(dg::emit_msaa_resolve_impl(cache, mu, dev_bridge, cb, dst_id, 0, 0, src_id, 0,
                                         static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM),
                                         /*dst_attachable=*/false, enc));
        CHECK(cache.scratch_textures.size() <= dg::MsaaResolveCache::kMaxScratchTextures);
    }
    CHECK(cache.scratch_textures.size() == dg::MsaaResolveCache::kMaxScratchTextures);
}

}  // namespace

int main() {
    test_bug1a_deny_shader_resource_preserves_texture_binding();
    test_bug1b_1c_depth_twin_storage_format_zero_and_d32s8_fallback();
    test_bug1d_copy_and_resolve_propagate_to_bridge_depth_twin();
    test_bug3_msaa_resolve_depth_stencil_int_and_scratch_copy();
    test_bug3c_scratch_cache_bounded_lru();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_depth_twin_and_msaa_resolve: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_depth_twin_and_msaa_resolve: OK\n");
    return 0;
}

// Regression tests for GPU-to-GPU texture copies (CopyResource, CopyTextureRegion, and Xbox slot 85
// CopyTextureRegionX) in runtime/gpu/d3d12_guest_command_list.cpp.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <set>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/binding_fallbacks.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/small_texture_pool.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/vmem.h"

namespace {

using namespace playgta6;
using namespace playgta6::guest;
namespace com = playgta6::guest::com;
namespace dg = playgta6::gpu::d3d12_guest;
namespace dx = playgta6::gpu::d3d12_xs_exports;
namespace pso = playgta6::gpu::pso;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_d3d12_guest_command_list_copy.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct Packet {
    GpuOpcode opcode{};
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

size_t count_op(const std::vector<Packet>& ps, GpuOpcode op) {
    size_t n = 0;
    for (const Packet& p : ps) {
        if (p.opcode == op) {
            ++n;
        }
    }
    return n;
}

constexpr uint64_t kVCall = 0x140010000ull;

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

    Harness()
        : arena(os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere) {
        reset_guest_runtime();
        com::reset_com_bridge();
        dx::reset_for_tests();
        dg::reset_sret_stats();
        com::set_guest_memory(&arena);
        CHECK(register_lifted_functions(kFunctions));
        CHECK(create_guest_thread(arena, 512 * 1024, thread));
        CHECK(dx::register_d3d12_xs_exports() == 3);
        scratch_base = arena.virtual_alloc(0, 256u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        scratch_cursor = scratch_base;
        CHECK(scratch_base != 0);
        dg::DeviceOptions opts{};
        opts.defer_gpu_objects = true;
        opts.bridge.features = pso::WgpuFeature::TextureCompressionBc | pso::WgpuFeature::Bgra8UnormStorage;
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
        const int32_t hr = static_cast<int32_t>(
            dcall(target, {0, put_bytes(params, sizeof(params)), put(dg::IID_ID3D12Device11), out}));
        CHECK(hr == 0);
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
        CHECK(static_cast<int32_t>(vcall(dev, 12, {0, 0, alloc, 0, put(dg::IID_ID3D12GraphicsCommandList), out})) == 0);
        uint64_t l = 0;
        CHECK(com::read_guest(out, l));
        CHECK(static_cast<int32_t>(vcall(l, 9)) == 0);  // Close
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

    void release(std::initializer_list<uint64_t> objs) {
        for (uint64_t o : objs) {
            if (o != 0) {
                vcall(o, 2 /* Release */);
            }
        }
    }
};

dg::Resource* host_resource(uint64_t va) {
    auto r = com::InterfaceArg<dg::IResourceHost>::resolve(va);
    return r ? static_cast<dg::Resource*>(r.get()) : nullptr;
}

dg::GuestResourceDesc tex2d_desc(uint32_t w, uint32_t h, uint32_t format, uint32_t flags, uint16_t mips = 1,
                                 uint16_t layers = 1) {
    dg::GuestResourceDesc d{};
    d.Dimension = dg::ResourceDimension::Texture2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = layers;
    d.MipLevels = mips;
    d.Format = format;
    d.SampleCount = 1;
    d.Flags = flags;
    return d;
}

dg::GuestResourceDesc tex3d_desc(uint32_t w, uint32_t h, uint32_t depth, uint32_t format, uint32_t flags,
                                 uint16_t mips = 1) {
    dg::GuestResourceDesc d{};
    d.Dimension = dg::ResourceDimension::Texture3D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = static_cast<uint16_t>(depth);
    d.MipLevels = mips;
    d.Format = format;
    d.SampleCount = 1;
    d.Flags = flags;
    return d;
}

void test_copy_resource_color_srgb_depth_int() {
    Harness h;
    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    // 1. Multi-mip, 2-slice 2D-Array RGBA8_UNORM RT -> RT CopyResource.
    const uint64_t src_rt = h.create_committed(dev, tex2d_desc(64, 64, 28, dg::ResourceFlags::AllowRenderTarget, 2, 2));
    const uint64_t dst_rt = h.create_committed(dev, tex2d_desc(64, 64, 28, dg::ResourceFlags::AllowRenderTarget, 2, 2));
    const uint32_t src_rt_id = host_resource(src_rt)->id();
    const uint32_t dst_rt_id = host_resource(dst_rt)->id();

    // 2. sRGB -> sRGB CopyResource: must use linear Rgba8Unorm view format for bit-exact copy.
    const uint64_t src_srgb = h.create_committed(dev, tex2d_desc(32, 32, 29, dg::ResourceFlags::AllowRenderTarget));
    const uint64_t dst_srgb = h.create_committed(dev, tex2d_desc(32, 32, 29, dg::ResourceFlags::AllowRenderTarget));
    const uint32_t src_srgb_id = host_resource(src_srgb)->id();
    const uint32_t dst_srgb_id = host_resource(dst_srgb)->id();

    // 3. Depth -> Depth (D32_FLOAT) AND Depth -> R32_FLOAT RT CopyResource.
    const uint64_t src_depth = h.create_committed(dev, tex2d_desc(32, 32, 40, dg::ResourceFlags::AllowDepthStencil));
    const uint64_t dst_depth = h.create_committed(dev, tex2d_desc(32, 32, 40, dg::ResourceFlags::AllowDepthStencil));
    const uint64_t dst_r32f = h.create_committed(dev, tex2d_desc(32, 32, 41, dg::ResourceFlags::AllowRenderTarget));
    const uint32_t src_depth_id = host_resource(src_depth)->id();
    const uint32_t dst_depth_id = host_resource(dst_depth)->id();
    const uint32_t dst_r32f_id = host_resource(dst_r32f)->id();

    // 4. Integer RT -> Integer RT (R32_UINT and R16G16_SINT).
    const uint64_t src_u32 = h.create_committed(dev, tex2d_desc(16, 16, 42, dg::ResourceFlags::AllowRenderTarget));
    const uint64_t dst_u32 = h.create_committed(dev, tex2d_desc(16, 16, 42, dg::ResourceFlags::AllowRenderTarget));
    const uint64_t src_i16 = h.create_committed(dev, tex2d_desc(16, 16, 38, dg::ResourceFlags::AllowRenderTarget));
    const uint64_t dst_i16 = h.create_committed(dev, tex2d_desc(16, 16, 38, dg::ResourceFlags::AllowRenderTarget));

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    const size_t mark = h.captured.size();
    h.vcall(list, 17 /* CopyResource */, {dst_rt, src_rt});
    h.vcall(list, 17 /* CopyResource */, {dst_srgb, src_srgb});
    h.vcall(list, 17 /* CopyResource */, {dst_depth, src_depth});
    h.vcall(list, 17 /* CopyResource */, {dst_r32f, src_depth});
    h.vcall(list, 17 /* CopyResource */, {dst_u32, src_u32});
    h.vcall(list, 17 /* CopyResource */, {dst_i16, src_i16});
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});

    CHECK(hdev->stats().unsupported_copies == 0);
    const auto ps = parse_packets(h.captured, mark);

    // 4 subresources (dst_rt) + 1 (srgb) + 1 (depth) + 1 (depth->r32f) + 1 (u32) + 1 (i16) = 9 passes.
    CHECK(count_op(ps, GpuOpcode::BeginRenderPass) == 9);
    CHECK(count_op(ps, GpuOpcode::Draw) == 9);
    CHECK(count_op(ps, GpuOpcode::EndRenderPass) == 9);

    std::set<uint32_t> created_textures;
    std::set<std::pair<uint32_t, uint32_t>> rt_subresources;
    bool saw_srgb_linear_rt = false;
    bool saw_srgb_linear_srv = false;
    bool saw_depth_copy_pass = false;
    bool saw_depth_to_r32f_pass = false;
    bool saw_depth_only_srv = false;

    for (const Packet& p : ps) {
        if (p.opcode == GpuOpcode::CreateTexture2) {
            created_textures.insert(payload_as<GpuCreateTexture2Payload>(p).id);
        } else if (p.opcode == GpuOpcode::BeginRenderPass) {
            const auto rp = payload_as<GpuBeginRenderPassPayload>(p);
            if (rp.color_count == 1 && rp.color[0].texture_id == dst_rt_id) {
                CHECK(rp.color[0].load_op == static_cast<uint8_t>(GpuLoadOp::Clear));
                CHECK(rp.color[0].store_op == static_cast<uint8_t>(GpuStoreOp::Store));
                rt_subresources.emplace(rp.color[0].view.base_mip_level, rp.color[0].view.base_array_layer);
            } else if (rp.color_count == 1 && rp.color[0].texture_id == dst_srgb_id) {
                saw_srgb_linear_rt = (rp.color[0].view.format == static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm));
            } else if (rp.color_count == 0 && rp.depth_stencil.texture_id == dst_depth_id) {
                saw_depth_copy_pass = (rp.depth_stencil.depth_store_op == static_cast<uint8_t>(GpuStoreOp::Store));
            } else if (rp.color_count == 1 && rp.color[0].texture_id == dst_r32f_id) {
                saw_depth_to_r32f_pass = (rp.color[0].view.format == static_cast<uint8_t>(pso::WgpuTextureFormat::R32Float));
            }
        } else if (p.opcode == GpuOpcode::CreateBindGroup2) {
            const auto bg = payload_as<GpuCreateBindGroup2Payload>(p);
            if (bg.entry_count >= 1 && p.payload.size() >= sizeof(bg) + sizeof(GpuBindGroupEntry2)) {
                GpuBindGroupEntry2 e{};
                std::memcpy(&e, p.payload.data() + sizeof(bg), sizeof(e));
                if (e.resource_id == src_srgb_id &&
                    e.view.format == static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm)) {
                    saw_srgb_linear_srv = true;
                }
                if (e.resource_id == src_depth_id && e.view.aspect == static_cast<uint8_t>(GpuTextureAspect::DepthOnly)) {
                    saw_depth_only_srv = true;
                }
            }
        }
    }

    CHECK(created_textures.count(src_rt_id) == 1 && created_textures.count(dst_rt_id) == 1);
    CHECK(rt_subresources.size() == 4);
    CHECK(rt_subresources.count({0, 0}) == 1 && rt_subresources.count({0, 1}) == 1 &&
          rt_subresources.count({1, 0}) == 1 && rt_subresources.count({1, 1}) == 1);
    CHECK(saw_srgb_linear_rt && saw_srgb_linear_srv);
    CHECK(saw_depth_copy_pass && saw_depth_to_r32f_pass && saw_depth_only_srv);

    h.release({list, alloc, q, src_rt, dst_rt, src_srgb, dst_srgb, src_depth, dst_depth, dst_r32f, src_u32, dst_u32,
               src_i16, dst_i16, dev});
}

void test_copy_texture_region_subbox_and_xbox_slot85() {
    Harness h;
    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    // src: 64x64, 2 mips, 2 layers (mip 1 is 32x32, subresource index for mip 1 layer 1 = 1 + 1*2 = 3).
    // dst: 64x64, 1 mip, 1 layer.
    const uint64_t src = h.create_committed(dev, tex2d_desc(64, 64, 28, dg::ResourceFlags::AllowRenderTarget, 2, 2));
    const uint64_t dst = h.create_committed(dev, tex2d_desc(64, 64, 28, dg::ResourceFlags::AllowRenderTarget, 1, 1));
    const uint32_t src_id = host_resource(src)->id();
    const uint32_t dst_id = host_resource(dst)->id();

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    const size_t mark = h.captured.size();

    dg::GuestTextureCopyLocation dst_loc{};
    dst_loc.pResource = dst;
    dst_loc.Type = 0;
    dst_loc.PlacedFootprint.Offset = 0;

    dg::GuestTextureCopyLocation src_loc{};
    src_loc.pResource = src;
    src_loc.Type = 0;
    src_loc.PlacedFootprint.Offset = 3;  // mip 1, layer 1

    // Copy 16x12 box from src (8, 4) -> dst (20, 10). Delta = (-12, -6).
    dg::GuestBox box{8, 4, 0, 24, 16, 1};
    h.vcall(list, 16 /* CopyTextureRegion */, {h.put(dst_loc), 20, 10, 0, h.put(src_loc), h.put(box)});

    // Also test Xbox slot 85 CopyTextureRegionX forwarding with flags = 0.
    dg::GuestBox box2{0, 0, 0, 32, 32, 1};
    h.vcall(list, 85 /* CopyTextureRegionX */, {h.put(dst_loc), 4, 8, 0, h.put(src_loc), h.put(box2), 0});

    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});

    CHECK(hdev->stats().unsupported_copies == 0);
    const auto ps = parse_packets(h.captured, mark);
    CHECK(count_op(ps, GpuOpcode::BeginRenderPass) == 2);
    CHECK(count_op(ps, GpuOpcode::SetViewport) == 2);
    CHECK(count_op(ps, GpuOpcode::SetScissorRect) == 2);
    CHECK(count_op(ps, GpuOpcode::Draw) == 2);
    CHECK(count_op(ps, GpuOpcode::EndRenderPass) == 2);

    bool saw_first_load_op = false;
    bool saw_first_vp = false;
    bool saw_first_sc = false;
    bool saw_first_delta = false;
    bool saw_src_sub3 = false;
    const uint32_t expected_packed_delta =
        static_cast<uint32_t>(static_cast<uint16_t>(-12)) | (static_cast<uint32_t>(static_cast<uint16_t>(-6)) << 16u);

    for (const Packet& p : ps) {
        if (p.opcode == GpuOpcode::BeginRenderPass) {
            const auto rp = payload_as<GpuBeginRenderPassPayload>(p);
            if (rp.color_count == 1 && rp.color[0].texture_id == dst_id &&
                rp.color[0].load_op == static_cast<uint8_t>(GpuLoadOp::Load)) {
                saw_first_load_op = true;
            }
        } else if (p.opcode == GpuOpcode::SetViewport) {
            const auto vp = payload_as<GpuSetViewportPayload>(p);
            if (vp.x == 20.0f && vp.y == 10.0f && vp.width == 16.0f && vp.height == 12.0f) {
                saw_first_vp = true;
            }
        } else if (p.opcode == GpuOpcode::SetScissorRect) {
            const auto sc = payload_as<GpuSetScissorRectPayload>(p);
            if (sc.x == 20 && sc.y == 10 && sc.width == 16 && sc.height == 12) {
                saw_first_sc = true;
            }
        } else if (p.opcode == GpuOpcode::Draw) {
            const auto dr = payload_as<GpuDrawPayload>(p);
            if (dr.vertex_count == 3 && dr.instance_count == 1 && dr.first_instance == expected_packed_delta) {
                saw_first_delta = true;
            }
        } else if (p.opcode == GpuOpcode::CreateBindGroup2) {
            const auto bg = payload_as<GpuCreateBindGroup2Payload>(p);
            if (bg.entry_count == 1 && p.payload.size() >= sizeof(bg) + sizeof(GpuBindGroupEntry2)) {
                GpuBindGroupEntry2 e{};
                std::memcpy(&e, p.payload.data() + sizeof(bg), sizeof(e));
                if (e.resource_id == src_id && e.view.base_mip_level == 1 && e.view.base_array_layer == 1) {
                    saw_src_sub3 = true;
                }
            }
        }
    }
    CHECK(saw_first_load_op && saw_first_vp && saw_first_sc && saw_first_delta && saw_src_sub3);

    h.release({list, alloc, q, src, dst, dev});
}

void test_compute_storage_2d_and_3d_texture_copies() {
    Harness h;
    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    // 1. 2D UAV-only destination (no AllowRenderTarget) -> compute-pass copy.
    const uint64_t src2d = h.create_committed(dev, tex2d_desc(32, 32, 28, 0));
    const uint64_t dst2d = h.create_committed(dev, tex2d_desc(32, 32, 28, dg::ResourceFlags::AllowUnorderedAccess));

    // 2. 3D LUT / volume texture (16x16x8 RGBA16_FLOAT, AllowUnorderedAccess) full CopyResource + shifted sub-box.
    const uint64_t src3d = h.create_committed(dev, tex3d_desc(16, 16, 8, 10, 0));
    const uint64_t dst3d = h.create_committed(dev, tex3d_desc(16, 16, 8, 10, dg::ResourceFlags::AllowUnorderedAccess));
    const uint32_t dst3d_id = host_resource(dst3d)->id();

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    const size_t mark = h.captured.size();
    h.vcall(list, 17 /* CopyResource */, {dst2d, src2d});
    h.vcall(list, 17 /* CopyResource */, {dst3d, src3d});

    dg::GuestTextureCopyLocation dst_loc{};
    dst_loc.pResource = dst3d;
    dst_loc.Type = 0;
    dst_loc.PlacedFootprint.Offset = 0;
    dg::GuestTextureCopyLocation src_loc{};
    src_loc.pResource = src3d;
    src_loc.Type = 0;
    src_loc.PlacedFootprint.Offset = 0;
    dg::GuestBox box3d{2, 4, 1, 10, 12, 5};  // 8x8x4 box -> workgroups (2, 2, 1)
    h.vcall(list, 16 /* CopyTextureRegion */, {h.put(dst_loc), 6, 2, 3, h.put(src_loc), h.put(box3d)});

    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});

    CHECK(hdev->stats().unsupported_copies == 0);
    const auto ps = parse_packets(h.captured, mark);
    CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 3);
    CHECK(count_op(ps, GpuOpcode::CreateComputePipeline2) == 3);

    bool saw_2d_dispatch = false;
    bool saw_3d_full_dispatch = false;
    bool saw_3d_sub_dispatch = false;
    bool saw_3d_view_and_params = false;
    for (const Packet& p : ps) {
        if (p.opcode == GpuOpcode::DispatchCompute) {
            const auto d = payload_as<GpuDispatchComputePayload>(p);
            if (d.workgroup_x == 4 && d.workgroup_y == 4 && d.workgroup_z == 1) saw_2d_dispatch = true;
            if (d.workgroup_x == 4 && d.workgroup_y == 4 && d.workgroup_z == 2) saw_3d_full_dispatch = true;
            if (d.workgroup_x == 2 && d.workgroup_y == 2 && d.workgroup_z == 1) saw_3d_sub_dispatch = true;
        } else if (p.opcode == GpuOpcode::CreateBindGroup2) {
            const auto bg = payload_as<GpuCreateBindGroup2Payload>(p);
            if (bg.entry_count == 3 && p.payload.size() >= sizeof(bg) + 3 * sizeof(GpuBindGroupEntry2)) {
                GpuBindGroupEntry2 e1{};
                std::memcpy(&e1, p.payload.data() + sizeof(bg) + sizeof(GpuBindGroupEntry2), sizeof(e1));
                if (e1.resource_id == dst3d_id &&
                    e1.view.dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D)) {
                    saw_3d_view_and_params = true;
                }
            }
        }
    }
    CHECK(saw_2d_dispatch && saw_3d_full_dispatch && saw_3d_sub_dispatch && saw_3d_view_and_params);

    h.release({list, alloc, q, src2d, dst2d, src3d, dst3d, dev});
}

void test_copy_edge_cases_fallbacks_and_device_lifecycle() {
    // Part A: edge cases & safe fallbacks.
    {
        Harness h;
        const uint64_t dev = h.create_device();
        const uint64_t q = h.create_queue(dev);
        const uint64_t alloc = h.create_allocator(dev);
        const uint64_t list = h.create_list(dev, alloc);
        com::Ref<dg::Device> hdev = dx::current_device();

        const uint64_t rt = h.create_committed(dev, tex2d_desc(32, 32, 28, dg::ResourceFlags::AllowRenderTarget));
        const uint64_t rt_other_size =
            h.create_committed(dev, tex2d_desc(64, 64, 28, dg::ResourceFlags::AllowRenderTarget));
        const uint64_t srv_only_src = h.create_committed(dev, tex2d_desc(32, 32, 28, 0));
        const uint64_t srv_only_dst = h.create_committed(dev, tex2d_desc(32, 32, 28, 0));

        CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
        const size_t mark = h.captured.size();

        // 1. Self-copy CopyResource -> clean no-op.
        h.vcall(list, 17 /* CopyResource */, {rt, rt});
        CHECK(hdev->stats().unsupported_copies == 0 && hdev->stats().bad_arguments == 0);

        // 2. Empty D3D12_BOX -> clean no-op.
        dg::GuestTextureCopyLocation loc{};
        loc.pResource = rt;
        dg::GuestBox empty_box{10, 10, 0, 10, 20, 1};
        h.vcall(list, 16 /* CopyTextureRegion */, {h.put(loc), 0, 0, 0, h.put(loc), h.put(empty_box)});
        CHECK(hdev->stats().unsupported_copies == 0 && hdev->stats().bad_arguments == 0);

        // 3. Same-subresource shifted overlap -> safe unsupported fallback, zero invalid WebGPU pass.
        dg::GuestBox box{0, 0, 0, 16, 16, 1};
        h.vcall(list, 16 /* CopyTextureRegion */, {h.put(loc), 4, 4, 0, h.put(loc), h.put(box)});
        CHECK(hdev->stats().unsupported_copies == 1);

        // 4. Non-RT, non-UAV SRV-only dst -> safe unsupported fallback, zero invalid pass.
        h.vcall(list, 17 /* CopyResource */, {srv_only_dst, srv_only_src});
        CHECK(hdev->stats().unsupported_copies == 2);

        // 5. Dimension mismatch -> bad_argument diagnostic, zero invalid pass.
        const uint64_t bad_before = hdev->stats().bad_arguments;
        h.vcall(list, 17 /* CopyResource */, {rt_other_size, rt});
        CHECK(hdev->stats().bad_arguments == bad_before + 1);

        CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
        h.execute(q, {list});
        const auto ps = parse_packets(h.captured, mark);
        CHECK(count_op(ps, GpuOpcode::BeginRenderPass) == 0);
        CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 0);

        h.release({list, alloc, q, rt, rt_other_size, srv_only_src, srv_only_dst, dev});
    }

    // Part B: Second independent Device lifecycle must re-emit setup pipelines cleanly (no stale pointer-reuse cache).
    {
        Harness h;
        const uint64_t dev = h.create_device();
        const uint64_t q = h.create_queue(dev);
        const uint64_t alloc = h.create_allocator(dev);
        const uint64_t list = h.create_list(dev, alloc);
        const uint64_t src = h.create_committed(dev, tex2d_desc(16, 16, 28, dg::ResourceFlags::AllowRenderTarget));
        const uint64_t dst = h.create_committed(dev, tex2d_desc(16, 16, 28, dg::ResourceFlags::AllowRenderTarget));

        CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
        const size_t mark = h.captured.size();
        h.vcall(list, 17 /* CopyResource */, {dst, src});
        CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
        h.execute(q, {list});

        const auto ps = parse_packets(h.captured, mark);
        CHECK(count_op(ps, GpuOpcode::CreateShaderModule) >= 2);
        CHECK(count_op(ps, GpuOpcode::CreateRenderPipeline2) == 1);
        CHECK(count_op(ps, GpuOpcode::BeginRenderPass) == 1);
        CHECK(count_op(ps, GpuOpcode::Draw) == 1);

        h.release({list, alloc, q, src, dst, dev});
    }
}

// With the consumer's CopyTexture packet (gpu_texture_copy), a copy into a destination that is neither a
// render target nor a UAV becomes a plain texture-to-texture copy instead of being skipped.
void test_native_copy_for_plain_destination() {
    gpu::set_gpu_texture_copy(true);
    Harness h;
    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    const uint64_t src = h.create_committed(dev, tex2d_desc(32, 32, 28, 0));
    const uint64_t dst = h.create_committed(dev, tex2d_desc(32, 32, 28, 0));
    const uint64_t other_fmt = h.create_committed(dev, tex2d_desc(32, 32, 10 /* RGBA16F */, 0));

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    const size_t mark = h.captured.size();

    // CopyResource: whole texture.
    h.vcall(list, 17 /* CopyResource */, {dst, src});
    // CopyTextureRegion: a sub box (4..12 x 8..16) to (2, 6).
    dg::GuestTextureCopyLocation dloc{}, sloc{};
    dloc.pResource = dst;
    sloc.pResource = src;
    dg::GuestBox box{4, 8, 0, 12, 16, 1};
    h.vcall(list, 16 /* CopyTextureRegion */, {h.put(dloc), 2, 6, 0, h.put(sloc), h.put(box)});
    // Formats that are not copy-compatible stay skipped (counted).
    h.vcall(list, 17 /* CopyResource */, {other_fmt, src});
    CHECK(hdev->stats().unsupported_copies == 1);
    CHECK(dg::work_total(dg::Work::CopySkipFormat) >= 1);  // counted by reason
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});

    const auto ps = parse_packets(h.captured, mark);
    CHECK(count_op(ps, GpuOpcode::BeginRenderPass) == 0);
    CHECK(count_op(ps, GpuOpcode::DispatchCompute) == 0);
    std::vector<GpuCopyTexturePayload> copies;
    for (const Packet& p : ps) {
        if (p.opcode == kGpuOpcodeCopyTexture) {
            copies.push_back(payload_as<GpuCopyTexturePayload>(p));
        }
    }
    CHECK(copies.size() == 2);
    // Deferred (create-on-use) textures: each one's CreateTexture2 precedes the first copy naming it (#2201).
    if (!copies.empty()) {
        bool dst_made = false, src_made = false;
        for (const Packet& p : ps) {
            if (p.opcode == kGpuOpcodeCopyTexture) {
                break;
            }
            if (p.opcode == GpuOpcode::CreateTexture2) {
                const uint32_t id = payload_as<GpuCreateTexture2Payload>(p).id;
                dst_made = dst_made || id == copies[0].dst_id;
                src_made = src_made || id == copies[0].src_id;
            }
        }
        CHECK(dst_made && src_made);
    }
    if (copies.size() == 2) {
        CHECK(copies[0].dst_id != copies[0].src_id);
        CHECK(copies[0].width == 32 && copies[0].height == 32 && copies[0].depth_or_layers == 1);
        CHECK(copies[0].dst_x == 0 && copies[0].src_x == 0);
        CHECK(copies[1].src_x == 4 && copies[1].src_y == 8 && copies[1].dst_x == 2 && copies[1].dst_y == 6);
        CHECK(copies[1].width == 8 && copies[1].height == 8);
        CHECK(copies[1].dst_id == copies[0].dst_id && copies[1].src_id == copies[0].src_id);
    }
    h.release({list, alloc, q, src, dst, other_fmt, dev});
    gpu::set_gpu_texture_copy(false);
}

// A BC1 texture and an RGBA32-UINT-style texture of the same bytes per block (R32G32_UINT, 8 bytes): the
// copy is emitted as a CopyTexture packet in block-reinterpretation mode instead of being skipped.
void test_transcode_copy_bc_uint() {
    gpu::set_gpu_texture_copy(true);
    gpu::set_gpu_texture_copy_transcode(true);
    Harness h;
    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    const uint64_t bc = h.create_committed(dev, tex2d_desc(32, 32, 71 /* BC1_UNORM */, 0));
    const uint64_t blocks = h.create_committed(dev, tex2d_desc(8, 8, 17 /* R32G32_UINT */, 0));
    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
    const size_t mark = h.captured.size();
    dg::GuestTextureCopyLocation dloc{}, sloc{};
    dloc.pResource = bc;
    sloc.pResource = blocks;
    dg::GuestBox box{2, 0, 0, 6, 4, 1};
    h.vcall(list, 16 /* CopyTextureRegion */, {h.put(dloc), 8, 4, 0, h.put(sloc), h.put(box)});
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);
    h.execute(q, {list});
    const auto ps = parse_packets(h.captured, mark);
    size_t n = 0;
    for (const Packet& p : ps) {
        if (p.opcode == kGpuOpcodeCopyTexture) {
            const GpuCopyTexturePayload c = payload_as<GpuCopyTexturePayload>(p);
            CHECK(c.reserved == kCopyTextureTranscode);
            CHECK(c.src_x == 2 && c.src_y == 0 && c.dst_x == 8 && c.dst_y == 4);
            CHECK(c.width == 4 && c.height == 4);  // 4 x 4 source blocks
            ++n;
        }
    }
    CHECK(n == 1);
    h.release({list, alloc, q, bc, blocks, dev});
    gpu::set_gpu_texture_copy_transcode(false);
    gpu::set_gpu_texture_copy(false);
}

void test_hotpath_state_dedup_and_aux_lifecycle() {
    namespace d3d = playgta6::gpu::d3d12_state;
    Harness h;

    // Build an in-memory shader pack (VS + PS) so draws through the guest ID3D12GraphicsCommandList
    // vtable resolve to real pipelines and emit full WebGPU render-pass packets.
    const std::array<uint8_t, 16> vs_bytes = {'V', 'S', 'H', 'P', 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::array<uint8_t, 16> ps_bytes = {'P', 'S', 'H', 'P', 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
    const uint64_t vs_va = h.put_bytes(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_va = h.put_bytes(ps_bytes.data(), ps_bytes.size());
    const uint64_t vs_id = dg::shader_identity(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_id = dg::shader_identity(ps_bytes.data(), ps_bytes.size());

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(vs_id, gpu::PackStage::Vertex);
    pack->emplace(ps_id, gpu::PackStage::Fragment);
    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    gpu::StageReflection empty_refl{};
    refl->emplace(vs_id, empty_refl);
    refl->emplace(ps_id, empty_refl);

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = true;
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    opts.bridge.features = pso::WgpuFeature::TextureCompressionBc | pso::WgpuFeature::Bgra8UnormStorage;
    opts.sink = [&h](const uint8_t* bytes, size_t size) {
        h.captured.insert(h.captured.end(), bytes, bytes + size);
    };
    dx::set_device_options(opts);

    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    // Create two RTV textures (different sizes to test OMSetRenderTargets RT-size re-clamping) + matching D24S8 DSVs.
    const uint64_t rt_a = h.create_committed(dev, tex2d_desc(128, 64, 28, dg::ResourceFlags::AllowRenderTarget));
    const uint64_t rt_b = h.create_committed(dev, tex2d_desc(64, 32, 28, dg::ResourceFlags::AllowRenderTarget));
    const uint64_t ds_a = h.create_committed(dev, tex2d_desc(128, 64, 45, dg::ResourceFlags::AllowDepthStencil));
    const uint64_t ds_b = h.create_committed(dev, tex2d_desc(64, 32, 45, dg::ResourceFlags::AllowDepthStencil));
    // Create an RTV descriptor heap (type 2 = RTV, 2 descriptors) + DSV heap (type 3 = DSV, 2 descriptors).
    dg::GuestDescriptorHeapDesc rtv_hd{};
    rtv_hd.Type = 2;
    rtv_hd.NumDescriptors = 2;
    const uint64_t rtv_heap_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev, 14, {h.put(rtv_hd), h.put(dg::IID_ID3D12DescriptorHeap), rtv_heap_out})) == 0);
    uint64_t rtv_heap = 0;
    CHECK(com::read_guest(rtv_heap_out, rtv_heap));
    com::detail::Resolved rtv_heap_res{};
    CHECK(com::detail::lookup_interface(rtv_heap, &rtv_heap_res));
    auto* rtv_hobj = static_cast<dg::DescriptorHeap*>(rtv_heap_res.object.get());
    const uint64_t rtv_a_cpu = rtv_hobj->heap()->cpu_handle(0).ptr;
    const uint64_t rtv_b_cpu = rtv_hobj->heap()->cpu_handle(1).ptr;
    h.vcall(dev, 20 /* CreateRenderTargetView */, {rt_a, 0, rtv_a_cpu});
    h.vcall(dev, 20 /* CreateRenderTargetView */, {rt_b, 0, rtv_b_cpu});

    dg::GuestDescriptorHeapDesc dsv_hd{};
    dsv_hd.Type = 3;
    dsv_hd.NumDescriptors = 2;
    const uint64_t dsv_heap_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev, 14, {h.put(dsv_hd), h.put(dg::IID_ID3D12DescriptorHeap), dsv_heap_out})) == 0);
    uint64_t dsv_heap = 0;
    CHECK(com::read_guest(dsv_heap_out, dsv_heap));
    com::detail::Resolved dsv_heap_res{};
    CHECK(com::detail::lookup_interface(dsv_heap, &dsv_heap_res));
    auto* dsv_hobj = static_cast<dg::DescriptorHeap*>(dsv_heap_res.object.get());
    const uint64_t dsv_a_cpu = dsv_hobj->heap()->cpu_handle(0).ptr;
    const uint64_t dsv_b_cpu = dsv_hobj->heap()->cpu_handle(1).ptr;
    h.vcall(dev, 21 /* CreateDepthStencilView */, {ds_a, 0, dsv_a_cpu});
    h.vcall(dev, 21 /* CreateDepthStencilView */, {ds_b, 0, dsv_b_cpu});

    // Empty root signature + resolved graphics PSO.
    d3d::RootSignatureDesc rsd{};
    auto rs_impl = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(rsd, rs_impl.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature),
                                                    dg::device_ref(hdev.get()), std::move(rs_impl));
    CHECK(rs.get() != nullptr);

    dg::GuestGraphicsPipelineStateDesc g{};
    g.pRootSignature = rs->identity();
    g.VS = {vs_va, vs_bytes.size()};
    g.PS = {ps_va, ps_bytes.size()};
    g.NumRenderTargets = 1;
    g.RTVFormats[0] = 28;
    g.SampleMask = 0xFFFFFFFFu;
    g.SampleCount = 1;
    g.BlendState.RenderTarget[0].BlendEnable = 1;
    g.BlendState.RenderTarget[0].SrcBlend = 14;  // BlendFactor
    g.BlendState.RenderTarget[0].DestBlend = 15;  // InvBlendFactor
    g.BlendState.RenderTarget[0].BlendOp = 1;
    g.BlendState.RenderTarget[0].SrcBlendAlpha = 2;
    g.BlendState.RenderTarget[0].DestBlendAlpha = 1;
    g.BlendState.RenderTarget[0].BlendOpAlpha = 1;
    g.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xF;
    g.RasterizerState.FillMode = 3;
    g.RasterizerState.CullMode = 1;
    g.RasterizerState.DepthClipEnable = 1;
    g.DepthStencilState.DepthFunc = 2;
    g.DepthStencilState.StencilEnable = 1;
    g.DepthStencilState.StencilReadMask = 0xFF;
    g.DepthStencilState.StencilWriteMask = 0xFF;
    g.DepthStencilState.FrontFace = {3, 1, 1, 3};  // Replace / Equal
    g.DepthStencilState.BackFace = {1, 1, 1, 8};
    g.DSVFormat = 45;  // D24_UNORM_S8_UINT
    g.PrimitiveTopologyType = 3;  // Triangle
    const uint64_t pso_out = h.put<uint64_t>(0);
    CHECK(hdev->create_graphics_pso(g, dg::IID_ID3D12PipelineState, com::OutPtr{pso_out}) == dg::kSOk);
    uint64_t pso_ptr = 0;
    CHECK(com::read_guest(pso_out, pso_ptr) && pso_ptr != 0);

    // Record 1: redundant RSSetViewports / RSSetScissorRects / OMSetBlendFactor / OMSetStencilRef /
    // SetPipelineState across 2 draws in one pass must emit each state packet only once.
    const pso::D3D12Viewport vp{0.0f, 0.0f, 128.0f, 64.0f, 0.0f, 1.0f};
    const pso::D3D12Rect sc{4, 4, 120, 60};
    const float bf[4] = {0.2f, 0.3f, 0.4f, 0.9f};
    const uint64_t vp_va = h.put(vp);
    const uint64_t sc_va = h.put(sc);
    const uint64_t bf_va = h.put_bytes(bf, sizeof(bf));
    const uint64_t rtv_a_va = h.put(rtv_a_cpu);
    const uint64_t rtv_b_va = h.put(rtv_b_cpu);
    const uint64_t dsv_a_va = h.put(dsv_a_cpu);
    const uint64_t dsv_b_va = h.put(dsv_b_cpu);

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, pso_ptr})) == 0);
    h.vcall(list, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv_a_va, 0, dsv_a_va});
    h.vcall(list, 20 /* IASetPrimitiveTopology */, {4 /* TriangleList */});
    h.vcall(list, 21 /* RSSetViewports */, {1, vp_va});
    h.vcall(list, 22 /* RSSetScissorRects */, {1, sc_va});
    h.vcall(list, 23 /* OMSetBlendFactor */, {bf_va});
    h.vcall(list, 24 /* OMSetStencilRef */, {11});
    h.vcall(list, 12 /* DrawInstanced */, {3, 1, 0, 0});

    // Re-set identical state + pipeline and draw again in the same pass.
    h.vcall(list, 25 /* SetPipelineState */, {pso_ptr});
    h.vcall(list, 21 /* RSSetViewports */, {1, vp_va});
    h.vcall(list, 22 /* RSSetScissorRects */, {1, sc_va});
    h.vcall(list, 23 /* OMSetBlendFactor */, {bf_va});
    h.vcall(list, 24 /* OMSetStencilRef */, {11});
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv_a_va, 0, dsv_a_va});  // same RT size -> no redundant clamp
    h.vcall(list, 12 /* DrawInstanced */, {3, 1, 0, 0});

    // Exercise ResourceBarrier scratch overflow (> 32 barriers) without crashing or corrupting state.
    std::vector<dg::GuestResourceBarrier> many_barriers(40);
    for (auto& b : many_barriers) {
        b.Type = 0;  // Transition
        b.pResource = rt_a;
        b.u0 = 0xFFFFFFFFu;
        b.u1 = 0x4;  // RenderTarget
        b.StateAfter = 0x4;
    }
    const uint64_t bar_va = h.put_bytes(many_barriers.data(), many_barriers.size() * sizeof(dg::GuestResourceBarrier));
    h.vcall(list, 26 /* ResourceBarrier */, {static_cast<uint64_t>(many_barriers.size()), bar_va});

    // Switch to smaller RT (64x32): must re-clamp viewport/scissor and re-emit all pass state cleanly!
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv_b_va, 0, dsv_b_va});
    h.vcall(list, 12 /* DrawInstanced */, {3, 1, 0, 0});

    // ClearState must reset CommandListAux deduplication flags:
    //   Draw 4 draws with the ClearState defaults (blend={1,1,1,1}, stencil=0) inside Pass 2.
    //   Then re-setting the EXACT same bf / stencil=11 as before ClearState + Draw 5 MUST forward
    //   and emit SetBlendConstant(bf) and SetStencilReference(11) cleanly!
    h.vcall(list, 11 /* ClearState */, {pso_ptr});
    h.vcall(list, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv_b_va, 0, dsv_b_va});
    h.vcall(list, 20 /* IASetPrimitiveTopology */, {4});
    h.vcall(list, 21 /* RSSetViewports */, {1, vp_va});
    h.vcall(list, 22 /* RSSetScissorRects */, {1, sc_va});
    h.vcall(list, 12 /* DrawInstanced */, {3, 1, 0, 0});  // Draw 4: ClearState defaults (blend={1,1,1,1}, stencil=0)
    h.vcall(list, 23 /* OMSetBlendFactor */, {bf_va});
    h.vcall(list, 24 /* OMSetStencilRef */, {11});
    h.vcall(list, 12 /* DrawInstanced */, {3, 1, 0, 0});  // Draw 5: re-applied bf + stencil=11
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);

    const size_t mark0 = h.captured.size();
    h.execute(q, {list});
    {
        const std::vector<Packet> pkts = parse_packets(h.captured, mark0);
        // 5 draws total across 2 passes:
        //   pass 1 (rt_a): draw 1 + draw 2 (redundant state deduplicated -> 1x pipeline/blend/stencil)
        //   pass 2 (rt_b): draw 3 (after ResourceBarrier + RT switch -> clamped to 64x32),
        //                  draw 4 (after ClearState -> default blend={1,1,1,1} + stencil=0),
        //                  draw 5 (re-applied bf + stencil=11 -> must NOT be falsely deduplicated!)
        CHECK(count_op(pkts, GpuOpcode::Draw) == 5);
        CHECK(count_op(pkts, GpuOpcode::BeginRenderPass) == 2);
        // SetPipeline emitted once per pass (2 total, NOT 5).
        CHECK(count_op(pkts, GpuOpcode::SetPipeline) == 2);
        // Blend constant: pass 1 (bf), pass 2 draw 3 (bf), draw 4 ({1,1,1,1}), draw 5 (bf) = 4 total.
        CHECK(count_op(pkts, GpuOpcode::SetBlendConstant) == 4);
        // Stencil ref: pass 1 (11), pass 2 draw 3 (11), draw 4 (0), draw 5 (11) = 4 total.
        CHECK(count_op(pkts, GpuOpcode::SetStencilReference) == 4);
        // Verify rt_b pass clamped scissor right/bottom to 64x32.
        bool saw_clamped_scissor = false;
        for (const Packet& p : pkts) {
            if (p.opcode == GpuOpcode::SetScissorRect) {
                const auto sr = payload_as<GpuSetScissorRectPayload>(p);
                if (sr.x == 4 && sr.y == 4 && sr.width == 60 && sr.height == 28) {
                    saw_clamped_scissor = true;
                }
            }
        }
        CHECK(saw_clamped_scissor);
    }

    // Verify aux_of thread-local cache ABA safety across repeated create/record/release cycles.
    for (int i = 0; i < 6; ++i) {
        const uint64_t tmp = h.create_list(dev, alloc);
        CHECK(static_cast<int32_t>(h.vcall(tmp, 10 /* Reset */, {alloc, pso_ptr})) == 0);
        h.vcall(tmp, 34 /* SetGraphicsRootSignature */, {rs->identity()});
        h.vcall(tmp, 50 /* OMSetRenderTargets */, {1, rtv_a_va, 0, dsv_a_va});
        h.vcall(tmp, 20 /* IASetPrimitiveTopology */, {4});
        h.vcall(tmp, 21 /* RSSetViewports */, {1, vp_va});
        h.vcall(tmp, 22 /* RSSetScissorRects */, {1, sc_va});
        h.vcall(tmp, 23 /* OMSetBlendFactor */, {bf_va});
        h.vcall(tmp, 24 /* OMSetStencilRef */, {static_cast<uint64_t>(20 + i)});
        h.vcall(tmp, 12 /* DrawInstanced */, {3, 1, 0, 0});
        CHECK(static_cast<int32_t>(h.vcall(tmp, 9 /* Close */)) == 0);
        const size_t m = h.captured.size();
        h.execute(q, {tmp});
        const std::vector<Packet> pkts = parse_packets(h.captured, m);
        CHECK(count_op(pkts, GpuOpcode::Draw) == 1);
        CHECK(count_op(pkts, GpuOpcode::SetStencilReference) == 1);
        h.release({tmp});
    }

    h.release({pso_ptr, dsv_heap, ds_b, ds_a, rtv_heap, rt_b, rt_a, list, alloc, q, dev});
}

void test_unresolved_binding_fallback_reason_recording() {
    namespace d3d = playgta6::gpu::d3d12_state;
    using URK = playgta6::gpu::UnresolvedReasonKind;
    Harness h;

    dg::binding_fallback_table().reset();
    dg::set_current_gpu_phase(0);

    // Build distinct synthetic shader bytecodes for:
    //  1) graphics PSO A: VS has unresolved "shader_call_clobber", PS empty
    //  2) graphics PSO B: VS has unresolved "unwritten_sgpr" + PS has unresolved
    //     "descriptor_loaded_from_cbv_or_buffer" (multi-reason merge -> highest-ranked canonical reason)
    //  3) compute PSO C: CS has unresolved "cfg_join_conflict"
    //  4) compute PSO D: CS has legacy unresolved: true -> "unspecified"
    //  5) compute PSO E: CS has a resolved descriptor-table SRV pointing at an empty descriptor slot
    //     -> EmptySlot fallback (must NOT increment unresolved_reasons)
    const auto make_shader = [&](const char tag[4], uint8_t seed, uint64_t* va_out, uint64_t* id_out) {
        std::array<uint8_t, 16> bytes{};
        for (size_t i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>(tag[i]);
        for (size_t i = 4; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(seed + i);
        *va_out = h.put_bytes(bytes.data(), bytes.size());
        *id_out = dg::shader_identity(bytes.data(), bytes.size());
    };
    const auto hex_key = [](uint64_t id) {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(id));
        return std::string(buf);
    };

    uint64_t vs_a_va = 0, vs_a_id = 0, ps_a_va = 0, ps_a_id = 0;
    uint64_t vs_b_va = 0, vs_b_id = 0, ps_b_va = 0, ps_b_id = 0;
    uint64_t cs_c_va = 0, cs_c_id = 0;
    uint64_t cs_d_va = 0, cs_d_id = 0;
    uint64_t cs_e_va = 0, cs_e_id = 0;
    make_shader("VSA1", 1, &vs_a_va, &vs_a_id);
    make_shader("PSA1", 17, &ps_a_va, &ps_a_id);
    make_shader("VSB2", 33, &vs_b_va, &vs_b_id);
    make_shader("PSB2", 49, &ps_b_va, &ps_b_id);
    make_shader("CSC3", 65, &cs_c_va, &cs_c_id);
    make_shader("CSD4", 81, &cs_d_va, &cs_d_id);
    make_shader("CSE5", 97, &cs_e_va, &cs_e_id);

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(vs_a_id, gpu::PackStage::Vertex);
    pack->emplace(ps_a_id, gpu::PackStage::Fragment);
    pack->emplace(vs_b_id, gpu::PackStage::Vertex);
    pack->emplace(ps_b_id, gpu::PackStage::Fragment);
    pack->emplace(cs_c_id, gpu::PackStage::Compute);
    pack->emplace(cs_d_id, gpu::PackStage::Compute);
    pack->emplace(cs_e_id, gpu::PackStage::Compute);

    std::string json = R"({"schema":"playgta6-stage-reflection","version":3,"stages":{)";
    json += "\"" + hex_key(vs_a_id) +
            R"(":{"stage":"vertex","bindings":[{"group":0,"binding":0,"kind":"uniform","source":{"unresolved":"shader_call_clobber"}}]},)";
    json += "\"" + hex_key(ps_a_id) + R"(":{"stage":"fragment","bindings":[]},)";
    json += "\"" + hex_key(vs_b_id) +
            R"(":{"stage":"vertex","bindings":[{"group":0,"binding":0,"kind":"uniform","source":{"unresolved":"unwritten_sgpr"}}]},)";
    json += "\"" + hex_key(ps_b_id) +
            R"(":{"stage":"fragment","bindings":[{"group":0,"binding":1,"kind":"texture","source":{"unresolved":"descriptor_loaded_from_cbv_or_buffer"}}]},)";
    json += "\"" + hex_key(cs_c_id) +
            R"(":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":"cfg_join_conflict"}}]},)";
    json += "\"" + hex_key(cs_d_id) +
            R"(":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":true}}]},)";
    json += "\"" + hex_key(cs_e_id) +
            R"(":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"user_sgpr":4,"table_byte_offset":0}}]})";
    json += "}}";

    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    std::string parse_err;
    CHECK(gpu::parse_stage_reflection_json(json, refl.get(), &parse_err));
    CHECK(parse_err.empty());

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = true;
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    opts.bridge.features = pso::WgpuFeature::TextureCompressionBc | pso::WgpuFeature::Bgra8UnormStorage;
    opts.sink = [&h](const uint8_t* bytes, size_t size) {
        h.captured.insert(h.captured.end(), bytes, bytes + size);
    };
    dx::set_device_options(opts);

    const uint64_t dev = h.create_device();
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    // Root signature with 1 CBV/SRV/UAV descriptor table at root parameter 0 (user SGPR 0).
    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::DescriptorTable;
    rp.shader_visibility = d3d::ShaderVisibility::All;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 1;
    range.base_shader_register = 0;
    range.register_space = 0;
    range.offset_in_descriptors_from_table_start = 0;
    rp.ranges.push_back(range);
    rsd.parameters.push_back(rp);
    auto rs_impl = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(rsd, rs_impl.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature),
                                                    dg::device_ref(hdev.get()), std::move(rs_impl));
    CHECK(rs.get() != nullptr);

    // RTV texture + RTV heap for graphics draws.
    const uint64_t rt = h.create_committed(dev, tex2d_desc(64, 64, 28, dg::ResourceFlags::AllowRenderTarget));
    dg::GuestDescriptorHeapDesc rtv_hd{};
    rtv_hd.Type = 2;
    rtv_hd.NumDescriptors = 1;
    const uint64_t rtv_heap_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev, 14, {h.put(rtv_hd), h.put(dg::IID_ID3D12DescriptorHeap), rtv_heap_out})) == 0);
    uint64_t rtv_heap = 0;
    CHECK(com::read_guest(rtv_heap_out, rtv_heap));
    com::detail::Resolved rtv_res{};
    CHECK(com::detail::lookup_interface(rtv_heap, &rtv_res));
    const uint64_t rtv_cpu = static_cast<dg::DescriptorHeap*>(rtv_res.object.get())->heap()->cpu_handle(0).ptr;
    h.vcall(dev, 20 /* CreateRenderTargetView */, {rt, 0, rtv_cpu});
    const uint64_t rtv_va = h.put(rtv_cpu);

    // Shader-visible CBV/SRV/UAV heap with slot 0 left empty (for EmptySlot test).
    dg::GuestDescriptorHeapDesc srv_hd{};
    srv_hd.Type = 0;
    srv_hd.NumDescriptors = 4;
    srv_hd.Flags = 1;  // SHADER_VISIBLE
    const uint64_t srv_heap_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev, 14, {h.put(srv_hd), h.put(dg::IID_ID3D12DescriptorHeap), srv_heap_out})) == 0);
    uint64_t srv_heap = 0;
    CHECK(com::read_guest(srv_heap_out, srv_heap));
    com::detail::Resolved srv_res{};
    CHECK(com::detail::lookup_interface(srv_heap, &srv_res));
    const uint64_t srv_gpu = static_cast<dg::DescriptorHeap*>(srv_res.object.get())->heap()->gpu_handle(0).ptr;

    const auto make_gfx_pso = [&](uint64_t vs_va, uint64_t ps_va) -> uint64_t {
        dg::GuestGraphicsPipelineStateDesc g{};
        g.pRootSignature = rs->identity();
        g.VS = {vs_va, 16};
        g.PS = {ps_va, 16};
        g.NumRenderTargets = 1;
        g.RTVFormats[0] = 28;
        g.SampleMask = 0xFFFFFFFFu;
        g.SampleCount = 1;
        g.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xF;
        g.RasterizerState.FillMode = 3;
        g.RasterizerState.CullMode = 1;
        g.RasterizerState.DepthClipEnable = 1;
        g.PrimitiveTopologyType = 3;  // Triangle
        const uint64_t out = h.put<uint64_t>(0);
        CHECK(hdev->create_graphics_pso(g, dg::IID_ID3D12PipelineState, com::OutPtr{out}) == dg::kSOk);
        uint64_t ptr = 0;
        CHECK(com::read_guest(out, ptr) && ptr != 0);
        return ptr;
    };
    const auto make_cs_pso = [&](uint64_t cs_va) -> uint64_t {
        dg::GuestComputePipelineStateDesc c{};
        c.pRootSignature = rs->identity();
        c.CS = {cs_va, 16};
        const uint64_t out = h.put<uint64_t>(0);
        CHECK(hdev->create_compute_pso(c, dg::IID_ID3D12PipelineState, com::OutPtr{out}) == dg::kSOk);
        uint64_t ptr = 0;
        CHECK(com::read_guest(out, ptr) && ptr != 0);
        return ptr;
    };

    const uint64_t pso_a = make_gfx_pso(vs_a_va, ps_a_va);
    const uint64_t pso_b = make_gfx_pso(vs_b_va, ps_b_va);
    const uint64_t pso_c = make_cs_pso(cs_c_va);
    const uint64_t pso_d = make_cs_pso(cs_d_va);
    const uint64_t pso_e = make_cs_pso(cs_e_va);

    // Index buffer for DrawIndexedInstanced.
    dg::GuestResourceDesc ib_desc{};
    ib_desc.Dimension = dg::ResourceDimension::Buffer;
    ib_desc.Width = 64;
    ib_desc.Height = 1;
    ib_desc.DepthOrArraySize = 1;
    ib_desc.MipLevels = 1;
    ib_desc.SampleCount = 1;
    ib_desc.Layout = 1;  // ROW_MAJOR
    const uint64_t ib_res = h.create_committed(dev, ib_desc, 2 /* UPLOAD */);
    com::detail::Resolved ib_resolved{};
    CHECK(com::detail::lookup_interface(ib_res, &ib_resolved));
    struct GuestIbv { uint64_t BufferLocation; uint32_t SizeInBytes; uint32_t Format; };
    const GuestIbv ibv{static_cast<dg::Resource*>(ib_resolved.object.get())->gpu_va(), 64, 57 /* R16_UINT */};
    const uint64_t ibv_va = h.put(ibv);

    const pso::D3D12Viewport vp{0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
    const pso::D3D12Rect sc{0, 0, 64, 64};
    const uint64_t vp_va = h.put(vp);
    const uint64_t sc_va = h.put(sc);
    const uint64_t heap_arr_va = h.put(srv_heap);

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, pso_a})) == 0);
    h.vcall(list, 32 /* SetDescriptorHeaps */, {1, heap_arr_va});
    h.vcall(list, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv_va, 0, 0});
    h.vcall(list, 20 /* IASetPrimitiveTopology */, {4 /* TriangleList */});
    h.vcall(list, 21 /* RSSetViewports */, {1, vp_va});
    h.vcall(list, 22 /* RSSetScissorRects */, {1, sc_va});
    // 1) DrawInstanced with PSO A (2 stage identities -> 2 ShaderCallClobber draw fallbacks).
    h.vcall(list, 12 /* DrawInstanced */, {3, 1, 0, 0});

    // 2) DrawIndexedInstanced with PSO B (2 stage identities -> 2 DescriptorLoadedFromCbvOrBuffer draw fallbacks).
    h.vcall(list, 25 /* SetPipelineState */, {pso_b});
    h.vcall(list, 47 /* IASetIndexBuffer */, {ibv_va});
    h.vcall(list, 13 /* DrawIndexedInstanced */, {3, 1, 0, 0, 0});

    // 3) Dispatch with PSO C (1 stage identity -> 1 CfgJoinConflict dispatch fallback).
    h.vcall(list, 33 /* SetComputeRootSignature */, {rs->identity()});
    h.vcall(list, 25 /* SetPipelineState */, {pso_c});
    h.vcall(list, 14 /* Dispatch */, {1, 1, 1});

    // 4) Dispatch with PSO D (1 stage identity -> 1 Unspecified dispatch fallback from legacy unresolved: true).
    h.vcall(list, 25 /* SetPipelineState */, {pso_d});
    h.vcall(list, 14 /* Dispatch */, {1, 1, 1});

    // 5) Dispatch with PSO E (resolved table slot 0 is empty -> EmptySlot fallback, NOT unresolved_reasons).
    h.vcall(list, 25 /* SetPipelineState */, {pso_e});
    h.vcall(list, 35 /* SetComputeRootDescriptorTable */, {0, srv_gpu});
    h.vcall(list, 14 /* Dispatch */, {1, 1, 1});

    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);

    const auto urc = dg::binding_fallback_table().unresolved_reason_counts();
    CHECK(urc.draws[static_cast<size_t>(URK::ShaderCallClobber)] == 2);
    CHECK(urc.draws[static_cast<size_t>(URK::DescriptorLoadedFromCbvOrBuffer)] == 2);
    CHECK(urc.draws[static_cast<size_t>(URK::UnwrittenSgpr)] == 0);
    CHECK(urc.draws[static_cast<size_t>(URK::Unspecified)] == 0);
    CHECK(urc.dispatches[static_cast<size_t>(URK::CfgJoinConflict)] == 1);
    CHECK(urc.dispatches[static_cast<size_t>(URK::Unspecified)] == 1);
    CHECK(urc.total() == 6);

    const std::string detail = dg::binding_fallback_table().detail_json();
    CHECK(detail.find("\"shader_call_clobber\":2") != std::string::npos);
    CHECK(detail.find("\"descriptor_loaded_from_cbv_or_buffer\":2") != std::string::npos);
    CHECK(detail.find("\"cfg_join_conflict\":1") != std::string::npos);
    CHECK(detail.find("\"unspecified\":1") != std::string::npos);
    CHECK(detail.find("\"empty_slot\":1") != std::string::npos);

    dg::binding_fallback_table().reset();
    h.release({ib_res, pso_e, pso_d, pso_c, pso_b, pso_a, srv_heap, rtv_heap, rt, list, alloc, dev});
}

void test_ia_root_om_dedup_clearstate_and_rectlist_expansion() {
    namespace d3d = playgta6::gpu::d3d12_state;
    Harness h;

    const std::array<uint8_t, 16> vs_bytes = {'V', 'S', 'D', 'D', 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    const std::array<uint8_t, 16> ps_bytes = {'P', 'S', 'D', 'D', 120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10};
    const uint64_t vs_va = h.put_bytes(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_va = h.put_bytes(ps_bytes.data(), ps_bytes.size());
    const uint64_t vs_id = dg::shader_identity(vs_bytes.data(), vs_bytes.size());
    const uint64_t ps_id = dg::shader_identity(ps_bytes.data(), ps_bytes.size());

    auto pack = std::make_shared<gpu::ShaderPackIndex>();
    pack->emplace(vs_id, gpu::PackStage::Vertex);
    pack->emplace(ps_id, gpu::PackStage::Fragment);
    auto refl = std::make_shared<gpu::StageReflectionIndex>();
    gpu::StageReflection empty_refl{};
    refl->emplace(vs_id, empty_refl);
    refl->emplace(ps_id, empty_refl);

    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = true;
    opts.shader_pack = pack;
    opts.stage_reflection = refl;
    opts.bridge.features = pso::WgpuFeature::TextureCompressionBc | pso::WgpuFeature::Bgra8UnormStorage;
    opts.sink = [&h](const uint8_t* bytes, size_t size) {
        h.captured.insert(h.captured.end(), bytes, bytes + size);
    };
    dx::set_device_options(opts);

    const uint64_t dev = h.create_device();
    const uint64_t q = h.create_queue(dev);
    const uint64_t alloc = h.create_allocator(dev);
    const uint64_t list = h.create_list(dev, alloc);
    com::Ref<dg::Device> hdev = dx::current_device();

    // Two RTV textures + RTV heap (slot 0 will be overwritten later to verify heap-generation invalidation).
    const uint64_t rt_a = h.create_committed(dev, tex2d_desc(128, 64, 28, dg::ResourceFlags::AllowRenderTarget));
    const uint64_t rt_b = h.create_committed(dev, tex2d_desc(64, 32, 28, dg::ResourceFlags::AllowRenderTarget));
    dg::GuestDescriptorHeapDesc rtv_hd{};
    rtv_hd.Type = 2;
    rtv_hd.NumDescriptors = 2;
    const uint64_t rtv_heap_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev, 14, {h.put(rtv_hd), h.put(dg::IID_ID3D12DescriptorHeap), rtv_heap_out})) == 0);
    uint64_t rtv_heap = 0;
    CHECK(com::read_guest(rtv_heap_out, rtv_heap));
    com::detail::Resolved rtv_res{};
    CHECK(com::detail::lookup_interface(rtv_heap, &rtv_res));
    auto* rtv_hobj = static_cast<dg::DescriptorHeap*>(rtv_res.object.get());
    const uint64_t rtv0_cpu = rtv_hobj->heap()->cpu_handle(0).ptr;
    h.vcall(dev, 20 /* CreateRenderTargetView */, {rt_a, 0, rtv0_cpu});
    const uint64_t rtv0_va = h.put(rtv0_cpu);

    // Shader-visible CBV/SRV/UAV heap + root signature with 1 table + 1 root CBV.
    dg::GuestDescriptorHeapDesc srv_hd{};
    srv_hd.Type = 0;
    srv_hd.NumDescriptors = 4;
    srv_hd.Flags = 1;
    const uint64_t srv_heap_out = h.put<uint64_t>(0);
    CHECK(static_cast<int32_t>(h.vcall(dev, 14, {h.put(srv_hd), h.put(dg::IID_ID3D12DescriptorHeap), srv_heap_out})) == 0);
    uint64_t srv_heap = 0;
    CHECK(com::read_guest(srv_heap_out, srv_heap));
    com::detail::Resolved srv_res{};
    CHECK(com::detail::lookup_interface(srv_heap, &srv_res));
    const uint64_t srv_gpu0 = static_cast<dg::DescriptorHeap*>(srv_res.object.get())->heap()->gpu_handle(0).ptr;
    const uint64_t srv_heap_arr = h.put(srv_heap);

    d3d::RootSignatureDesc rsd{};
    {
        d3d::RootParameterDesc rp0{};
        rp0.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc range{};
        range.range_type = d3d::DescriptorRangeType::Srv;
        range.num_descriptors = 1;
        rp0.ranges.push_back(range);
        rsd.parameters.push_back(rp0);

        d3d::RootParameterDesc rp1{};
        rp1.parameter_type = d3d::RootParameterType::Cbv;
        rsd.parameters.push_back(rp1);
    }
    auto rs_impl = std::make_unique<d3d::RootSignature>();
    CHECK(d3d::RootSignature::build(rsd, rs_impl.get()).ok());
    auto rs = com::create_object<dg::RootSignature>(com::implements(dg::kID3D12RootSignature),
                                                    dg::device_ref(hdev.get()), std::move(rs_impl));

    // Upload buffers for VB, IB, and CBV.
    dg::GuestResourceDesc buf_desc{};
    buf_desc.Dimension = dg::ResourceDimension::Buffer;
    buf_desc.Width = 256;
    buf_desc.Height = 1;
    buf_desc.DepthOrArraySize = 1;
    buf_desc.MipLevels = 1;
    buf_desc.SampleCount = 1;
    buf_desc.Layout = 1;
    auto create_upload_buf = [&]() -> uint64_t {
        dg::GuestHeapProperties hp{};
        hp.Type = 2;  // UPLOAD
        const uint64_t out = h.put<uint64_t>(0);
        CHECK(static_cast<int32_t>(
                  h.vcall(dev, 27, {h.put(hp), 0, h.put(buf_desc), 0x1, 0, h.put(dg::IID_ID3D12Resource), out})) == 0);
        uint64_t r = 0;
        CHECK(com::read_guest(out, r));
        return r;
    };
    const uint64_t vb_res = create_upload_buf();
    const uint64_t ib_res = create_upload_buf();
    const uint64_t cb_res = create_upload_buf();
    dg::Resource* vb_host = host_resource(vb_res);
    dg::Resource* ib_host = host_resource(ib_res);
    dg::Resource* cb_host = host_resource(cb_res);
    CHECK(vb_host != nullptr && ib_host != nullptr && cb_host != nullptr);

    // Populate 3 vertices of a rectangle (v0=(0,0), v1=(1,0), v2=(1,1)) -> implied corner v3 = v0+v2-v1 = (0,1).
    const float rect_verts[6] = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    CHECK(com::write_guest(vb_host->cpu_address(), rect_verts, sizeof(rect_verts)));

    // Graphics PSO with 1 per-vertex FLOAT2 input element at slot 0.
    const char sem[] = "POSITION";
    const uint64_t sem_va = h.put_bytes(sem, sizeof(sem));
    dg::GuestInputElementDesc ied{};
    ied.SemanticName = sem_va;
    ied.SemanticIndex = 0;
    ied.Format = 16;  // R32G32_FLOAT
    ied.InputSlot = 0;
    ied.AlignedByteOffset = 0;
    ied.InputSlotClass = 0;  // PerVertexData
    const uint64_t ied_va = h.put(ied);

    dg::GuestGraphicsPipelineStateDesc g{};
    g.pRootSignature = rs->identity();
    g.VS = {vs_va, vs_bytes.size()};
    g.PS = {ps_va, ps_bytes.size()};
    g.InputLayout = {ied_va, 1};
    g.NumRenderTargets = 1;
    g.RTVFormats[0] = 28;
    g.SampleMask = 0xFFFFFFFFu;
    g.SampleCount = 1;
    g.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xF;
    g.RasterizerState.FillMode = 3;
    g.RasterizerState.CullMode = 1;
    g.RasterizerState.DepthClipEnable = 1;
    g.PrimitiveTopologyType = 3;  // Triangle
    const uint64_t pso_out = h.put<uint64_t>(0);
    CHECK(hdev->create_graphics_pso(g, dg::IID_ID3D12PipelineState, com::OutPtr{pso_out}) == dg::kSOk);
    uint64_t pso_ptr = 0;
    CHECK(com::read_guest(pso_out, pso_ptr) && pso_ptr != 0);

    const dg::GuestVertexBufferView vbv{vb_host->gpu_va(), 256, 8};
    const dg::GuestIndexBufferView ibv{ib_host->gpu_va(), 64, 57 /* R16_UINT */};
    const uint64_t vbv_va = h.put(vbv);
    const uint64_t ibv_va = h.put(ibv);
    const pso::D3D12Viewport vp{4.0f, 4.0f, 120.0f, 60.0f, 0.0f, 1.0f};
    const pso::D3D12Rect sc{4, 4, 124, 64};
    const uint64_t vp_va = h.put(vp);
    const uint64_t sc_va = h.put(sc);

    CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, pso_ptr})) == 0);
    h.vcall(list, 32 /* SetDescriptorHeaps */, {1, srv_heap_arr});
    h.vcall(list, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list, 36 /* SetGraphicsRootDescriptorTable */, {0, srv_gpu0});
    h.vcall(list, 42 /* SetGraphicsRootConstantBufferView */, {1, cb_host->gpu_va()});
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv0_va, 0, 0});
    h.vcall(list, 20 /* IASetPrimitiveTopology */, {4 /* TriangleList */});
    h.vcall(list, 48 /* IASetVertexBuffers */, {0, 1, vbv_va});
    h.vcall(list, 47 /* IASetIndexBuffer */, {ibv_va});
    h.vcall(list, 21 /* RSSetViewports */, {1, vp_va});
    h.vcall(list, 22 /* RSSetScissorRects */, {1, sc_va});
    h.vcall(list, 13 /* DrawIndexedInstanced */, {3, 1, 0, 0, 0});

    // Repeat every state call identically 8 times: must emit ZERO redundant SetPipeline /
    // SetVertexBuffer / SetIndexBuffer / SetViewport / SetScissorRect packets inside the pass.
    for (int rep = 0; rep < 8; ++rep) {
        h.vcall(list, 25 /* SetPipelineState */, {pso_ptr});
        h.vcall(list, 32 /* SetDescriptorHeaps */, {1, srv_heap_arr});
        h.vcall(list, 34 /* SetGraphicsRootSignature */, {rs->identity()});
        h.vcall(list, 36 /* SetGraphicsRootDescriptorTable */, {0, srv_gpu0});
        h.vcall(list, 42 /* SetGraphicsRootConstantBufferView */, {1, cb_host->gpu_va()});
        h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv0_va, 0, 0});
        h.vcall(list, 20 /* IASetPrimitiveTopology */, {4});
        h.vcall(list, 48 /* IASetVertexBuffers */, {0, 1, vbv_va});
        h.vcall(list, 47 /* IASetIndexBuffer */, {ibv_va});
        h.vcall(list, 21 /* RSSetViewports */, {1, vp_va});
        h.vcall(list, 22 /* RSSetScissorRects */, {1, sc_va});
    }
    h.vcall(list, 13 /* DrawIndexedInstanced */, {3, 1, 0, 0, 0});

    // Overwrite RTV descriptor slot 0 to point at smaller rt_b (64x32): heap generation bumps, so
    // OMSetRenderTargets with the SAME CPU handle rtv0_va MUST NOT be falsely deduplicated!
    h.vcall(dev, 20 /* CreateRenderTargetView */, {rt_b, 0, rtv0_cpu});
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv0_va, 0, 0});
    h.vcall(list, 13 /* DrawIndexedInstanced */, {3, 1, 0, 0, 0});

    // ClearState resets dynamic IA/root/OM state; re-binding identical VB/IB/topology/RT + rect-list
    // expansion must re-emit cleanly without stale dedup state.
    h.vcall(list, 11 /* ClearState */, {pso_ptr});
    h.vcall(list, 32 /* SetDescriptorHeaps */, {1, srv_heap_arr});
    h.vcall(list, 34 /* SetGraphicsRootSignature */, {rs->identity()});
    h.vcall(list, 50 /* OMSetRenderTargets */, {1, rtv0_va, 0, 0});
    h.vcall(list, 48 /* IASetVertexBuffers */, {0, 1, vbv_va});
    h.vcall(list, 21 /* RSSetViewports */, {1, vp_va});
    h.vcall(list, 22 /* RSSetScissorRects */, {1, sc_va});
    h.vcall(list, 20 /* IASetPrimitiveTopology */, {17 /* kTopologyRectList */});
    h.vcall(list, 12 /* DrawInstanced */, {3, 1, 0, 0});
    CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);

    const size_t mark = h.captured.size();
    h.execute(q, {list});
    const std::vector<Packet> pkts = parse_packets(h.captured, mark);

    // 2 render passes: pass 1 (rt_a: 2 indexed draws), pass 2 (rt_b: 1 indexed draw + 1 expanded rect-list draw).
    CHECK(count_op(pkts, GpuOpcode::BeginRenderPass) == 2);
    CHECK(count_op(pkts, GpuOpcode::DrawIndexed) == 3);
    CHECK(count_op(pkts, GpuOpcode::Draw) == 1);
    // SetPipeline / SetIndexBuffer / SetViewport / SetScissorRect emitted once per pass (2 total).
    CHECK(count_op(pkts, GpuOpcode::SetPipeline) == 2);
    CHECK(count_op(pkts, GpuOpcode::SetIndexBuffer) == 2);
    CHECK(count_op(pkts, GpuOpcode::SetViewport) == 2);
    CHECK(count_op(pkts, GpuOpcode::SetScissorRect) == 2);
    // Verify rt_b pass re-clamped viewport (4,4,120,60) -> (4,4,60,28) after RTV descriptor overwrite.
    bool saw_clamped_vp = false;
    bool saw_clamped_sc = false;
    // Verify rect-list draw expanded 3 vertices -> 6 vertices and uploaded implied corner (0.0, 1.0).
    bool saw_rect_draw6 = false;
    bool saw_rect_corner_v3 = false;
    for (const Packet& p : pkts) {
        if (p.opcode == GpuOpcode::SetViewport) {
            const auto v = payload_as<GpuSetViewportPayload>(p);
            if (v.x == 4.0f && v.y == 4.0f && v.width == 60.0f && v.height == 28.0f) {
                saw_clamped_vp = true;
            }
        } else if (p.opcode == GpuOpcode::SetScissorRect) {
            const auto sr = payload_as<GpuSetScissorRectPayload>(p);
            if (sr.x == 4 && sr.y == 4 && sr.width == 60 && sr.height == 28) {
                saw_clamped_sc = true;
            }
        } else if (p.opcode == GpuOpcode::Draw) {
            const auto d = payload_as<GpuDrawPayload>(p);
            if (d.vertex_count == 6 && d.instance_count == 1) {
                saw_rect_draw6 = true;
            }
        } else if (p.opcode == GpuOpcode::WriteBuffer) {
            const auto wb = payload_as<GpuWriteBufferPayload>(p);
            if (wb.data_len == 48u && p.payload.size() >= sizeof(wb) + 48u) {
                float verts[12] = {};
                std::memcpy(verts, p.payload.data() + sizeof(wb), sizeof(verts));
                // Expanded vertices: v0, v1, v2, v2, v3, v0 -> v3 is at index [8..9] = (0.0f, 1.0f).
                if (verts[8] == 0.0f && verts[9] == 1.0f && verts[4] == 1.0f && verts[5] == 1.0f) {
                    saw_rect_corner_v3 = true;
                }
            }
        }
    }
    CHECK(saw_clamped_vp);
    CHECK(saw_clamped_sc);
    CHECK(saw_rect_draw6);
    CHECK(saw_rect_corner_v3);

    h.release({pso_ptr, cb_res, ib_res, vb_res, srv_heap, rtv_heap, rt_b, rt_a, list, alloc, q, dev});
}

// Lossless DXGI 67 (R9G9B9E5_SHAREDEXP) -> RGBA16F CPU texture upload widen on sync_bound_texture_memory.
void test_r9g9b9e5_sharedexp_widen_to_rgba16f() {
    Harness h;
    const uint64_t dev_va = h.create_device();
    auto dev_ref = com::InterfaceArg<dg::IDeviceHost>::resolve(dev_va);
    CHECK(static_cast<bool>(dev_ref));
    auto* dev = static_cast<dg::Device*>(dev_ref.get());

    const auto pack_r9e5 = [](uint32_t r9, uint32_t g9, uint32_t b9, uint32_t exp5) -> uint32_t {
        return (r9 & 0x1FFu) | ((g9 & 0x1FFu) << 9) | ((b9 & 0x1FFu) << 18) | ((exp5 & 0x1Fu) << 27);
    };

    // 6 test texels covering:
    //   0: zero with exp=0 (0, 0, 0) and zero with max exp=31 handled next
    //   1: subnormals: exp=0, r=1 (2^-24=0x0001), g=511 (511*2^-24=0x01FF), b=0 (0x0000)
    //   2: largest subnormal: exp=1, r=511 (1022*2^-24=0x03FE), g=1 (2^-23=0x0002), b=0
    //   3: subnormal/normal boundary: exp=2, r=256 (2^-14=0x0400), g=255 (1020*2^-24=0x03FC), b=511 (2044*2^-24=0x07FC)
    //   4: normal & HDR > 1.0: exp=20, r=320 (20.0=0x4D00), g=511 (31.9375=0x4FFC), b=16 (1.0=0x3C00)
    //   5: max exponent 31: r=511 (65408.0=0x7BFC), g=256 (32768.0=0x7800), b=1 (128.0=0x5800)
    const uint32_t src_px[6] = {
        pack_r9e5(0u, 0u, 0u, 31u),
        pack_r9e5(1u, 511u, 0u, 0u),
        pack_r9e5(511u, 1u, 0u, 1u),
        pack_r9e5(256u, 255u, 511u, 2u),
        pack_r9e5(320u, 511u, 16u, 20u),
        pack_r9e5(511u, 256u, 1u, 31u),
    };
    const uint16_t expected[6][4] = {
        {0x0000u, 0x0000u, 0x0000u, 0x3C00u},
        {0x0001u, 0x01FFu, 0x0000u, 0x3C00u},
        {0x03FEu, 0x0002u, 0x0000u, 0x3C00u},
        {0x0400u, 0x03FCu, 0x07FCu, 0x3C00u},
        {0x4D00u, 0x4FFCu, 0x3C00u, 0x3C00u},
        {0x7BFCu, 0x7800u, 0x5800u, 0x3C00u},
    };

    const uint64_t tex_va = h.arena.virtual_alloc(0, 4096u, os::kMemReserve | os::kMemCommit,
                                                  os::PageProtect::ReadWrite);
    CHECK(tex_va != 0);
    CHECK(com::write_guest(tex_va, src_px, sizeof(src_px)));

    // AllowRenderTarget promotes DXGI_FORMAT_R9G9B9E5_SHAREDEXP (67) -> WgpuTextureFormat::Rgba16Float.
    const dg::GuestResourceDesc td =
        tex2d_desc(6, 1, static_cast<uint32_t>(pso::DxgiFormat::R9G9B9E5_SHAREDEXP),
                   dg::ResourceFlags::AllowRenderTarget);
    dg::Resource::Placement pl{};
    pl.address = tex_va;
    auto res = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource),
                                                dg::device_ref(dev), td, pl, 0u);
    CHECK(res && res->initialize());

    gpu::CommandEncoder enc;
    CHECK(dev->sync_bound_texture_memory(res->id(), enc));
    const std::vector<uint8_t> enc_bytes(enc.data(), enc.data() + enc.size());
    const std::vector<Packet> pkts = parse_packets(enc_bytes);
    bool found_write = false;
    for (const Packet& p : pkts) {
        if (p.opcode != GpuOpcode::WriteTexture) {
            continue;
        }
        const auto wt = payload_as<GpuWriteTexturePayload>(p);
        if (wt.texture_id != res->id()) {
            continue;
        }
        CHECK(wt.width == 6u && wt.height == 1u);
        CHECK(wt.bytes_per_row == 256u);  // align_up(6 * 8, 256)
        CHECK(p.payload.size() >= sizeof(wt) + 6u * 8u);
        uint16_t got[6][4] = {};
        std::memcpy(got, p.payload.data() + sizeof(wt), sizeof(got));
        for (int i = 0; i < 6; ++i) {
            for (int c = 0; c < 4; ++c) {
                CHECK(got[i][c] == expected[i][c]);
            }
        }
        found_write = true;
    }
    CHECK(found_write);

    h.release({dev_va});
}

// Conservative visible `1` fallback in ResolveQueryData when occlusion queries are unresolvable
// (heap > 4096 WebGPU limit, count > 4096, or gpu_queries off), with buffer-bound capping.
void test_unresolvable_occlusion_query_writes_conservative_ones() {
    playgta6::gpu::set_gpu_queries(true);
    {
        Harness h;
        const uint64_t dev = h.create_device();
        const uint64_t q = h.create_queue(dev);
        const uint64_t alloc = h.create_allocator(dev);
        const uint64_t list = h.create_list(dev, alloc);

        // 1) Oversized occlusion heap (5000 > WebGPU's 4096-entry query set limit -> query_set_id == 0).
        const uint64_t big_heap_out = h.put<uint64_t>(0);
        const dg::GuestQueryHeapDesc big_desc{0u /* OCCLUSION */, 5000u, 0u};
        CHECK(static_cast<int32_t>(
                  h.vcall(dev, 39 /* CreateQueryHeap */,
                          {h.put(big_desc), h.put(dg::IID_ID3D12QueryHeap), big_heap_out})) == 0);
        uint64_t big_heap = 0;
        CHECK(com::read_guest(big_heap_out, big_heap));
        CHECK(big_heap != 0);

        // Readback buffer (CPU-visible, 128 bytes = 16 uint64 entries, zeroed).
        dg::GuestHeapProperties rb_hp{};
        rb_hp.Type = dg::HeapType::Readback;
        dg::GuestResourceDesc rb_desc{};
        rb_desc.Dimension = dg::ResourceDimension::Buffer;
        rb_desc.Width = 128u;
        rb_desc.Height = 1u;
        rb_desc.DepthOrArraySize = 1u;
        rb_desc.MipLevels = 1u;
        rb_desc.SampleCount = 1u;
        rb_desc.Layout = 1u;
        const uint64_t rb_out = h.put<uint64_t>(0);
        CHECK(static_cast<int32_t>(h.vcall(dev, 27 /* CreateCommittedResource */,
                                           {h.put(rb_hp), 0, h.put(rb_desc), 0x400, 0,
                                            h.put(dg::IID_ID3D12Resource), rb_out})) == 0);
        uint64_t rb_buf = 0;
        CHECK(com::read_guest(rb_out, rb_buf));
        dg::Resource* rb_res = host_resource(rb_buf);
        CHECK(rb_res != nullptr && rb_res->cpu_address() != 0);
        const std::vector<uint64_t> zeros(16, 0ull);
        CHECK(com::write_guest(rb_res->cpu_address(), zeros.data(), zeros.size() * sizeof(uint64_t)));

        // Large DEFAULT buffer (5000 * 8 = 40000 bytes) for count > 4096 resolve test.
        dg::GuestResourceDesc def_desc = rb_desc;
        def_desc.Width = 5000u * sizeof(uint64_t);
        const uint64_t def_buf = h.create_committed(dev, def_desc, 0x400);
        dg::Resource* def_res = host_resource(def_buf);
        CHECK(def_res != nullptr);

        // Small READBACK buffer (64 bytes = 8 uint64 entries) for buffer-bounds capping test.
        dg::GuestResourceDesc cap_desc = rb_desc;
        cap_desc.Width = 64u;
        const uint64_t cap_out = h.put<uint64_t>(0);
        CHECK(static_cast<int32_t>(h.vcall(dev, 27, {h.put(rb_hp), 0, h.put(cap_desc), 0x400, 0,
                                                     h.put(dg::IID_ID3D12Resource), cap_out})) == 0);
        uint64_t cap_buf = 0;
        CHECK(com::read_guest(cap_out, cap_buf));
        dg::Resource* cap_res = host_resource(cap_buf);
        CHECK(cap_res != nullptr && cap_res->cpu_address() != 0);
        CHECK(com::write_guest(cap_res->cpu_address(), zeros.data(), 64u));

        const uint64_t written_before = dg::work_total(dg::Work::QueryResultsWritten);
        const uint64_t unwritten_before = dg::work_total(dg::Work::QueryResultsUnwritten);

        CHECK(static_cast<int32_t>(h.vcall(list, 10 /* Reset */, {alloc, 0})) == 0);
        // A: OCCLUSION (type 0), 4 queries at offset 16 into readback buffer.
        h.vcall(list, 30 /* ResolveQueryData */, {big_heap, 0u, 0u, 4u, rb_buf, 16u});
        // B: BINARY_OCCLUSION (type 1), 5000 queries (> 4096) into DEFAULT GPU buffer.
        h.vcall(list, 30 /* ResolveQueryData */, {big_heap, 1u, 0u, 5000u, def_buf, 0u});
        // C: BINARY_OCCLUSION (type 1), count=16 at offset=32 into 64B buffer -> safely capped to 4 entries.
        h.vcall(list, 30 /* ResolveQueryData */, {big_heap, 1u, 0u, 16u, cap_buf, 32u});
        // D: TIMESTAMP (type 2) on unresolvable heap -> must NOT invent 1s (stays unwritten).
        h.vcall(list, 30 /* ResolveQueryData */, {big_heap, 2u, 0u, 3u, rb_buf, 64u});
        CHECK(static_cast<int32_t>(h.vcall(list, 9 /* Close */)) == 0);

        CHECK(dg::work_total(dg::Work::QueryResultsWritten) == written_before + 4u + 5000u + 4u);
        CHECK(dg::work_total(dg::Work::QueryResultsUnwritten) == unwritten_before + 3u);

        // Check CPU guest memory of rb_buf: [2..5] == 1, all other slots (including timestamp slots [8..10]) == 0.
        uint64_t rb_words[16] = {};
        CHECK(com::read_guest(rb_res->cpu_address(), rb_words, sizeof(rb_words)));
        for (int i = 0; i < 16; ++i) {
            const uint64_t want = (i >= 2 && i < 6) ? 1ull : 0ull;
            CHECK(rb_words[i] == want);
        }

        // Check CPU guest memory of cap_buf: [0..3] == 0, [4..7] == 1 (capped to buffer end).
        uint64_t cap_words[8] = {};
        CHECK(com::read_guest(cap_res->cpu_address(), cap_words, sizeof(cap_words)));
        for (int i = 0; i < 8; ++i) {
            CHECK(cap_words[i] == (i >= 4 ? 1ull : 0ull));
        }

        // Execute and verify GPU WriteBuffer packets carry the conservative 1s for all three buffers.
        const size_t mark = h.captured.size();
        h.execute(q, {list});
        const std::vector<Packet> pkts = parse_packets(h.captured, mark);
        bool saw_rb_wb = false;
        bool saw_def_wb = false;
        bool saw_cap_wb = false;
        for (const Packet& p : pkts) {
            if (p.opcode != GpuOpcode::WriteBuffer) {
                continue;
            }
            const auto wb = payload_as<GpuWriteBufferPayload>(p);
            if (wb.id == rb_res->id() && wb.dst_offset == 16u && wb.data_len == 32u) {
                uint64_t vals[4] = {};
                std::memcpy(vals, p.payload.data() + sizeof(wb), sizeof(vals));
                CHECK(vals[0] == 1ull && vals[1] == 1ull && vals[2] == 1ull && vals[3] == 1ull);
                saw_rb_wb = true;
            } else if (wb.id == def_res->id() && wb.dst_offset == 0u && wb.data_len == 5000u * 8u) {
                uint64_t first_val = 0, last_val = 0;
                std::memcpy(&first_val, p.payload.data() + sizeof(wb), 8);
                std::memcpy(&last_val, p.payload.data() + sizeof(wb) + 4999u * 8u, 8);
                CHECK(first_val == 1ull && last_val == 1ull);
                saw_def_wb = true;
            } else if (wb.id == cap_res->id() && wb.dst_offset == 32u && wb.data_len == 32u) {
                uint64_t vals[4] = {};
                std::memcpy(vals, p.payload.data() + sizeof(wb), sizeof(vals));
                CHECK(vals[0] == 1ull && vals[1] == 1ull && vals[2] == 1ull && vals[3] == 1ull);
                saw_cap_wb = true;
            }
        }
        CHECK(saw_rb_wb);
        CHECK(saw_def_wb);
        CHECK(saw_cap_wb);

        h.release({cap_buf, def_buf, rb_buf, big_heap, list, alloc, q, dev});
    }
    playgta6::gpu::set_gpu_queries(false);
}

}  // namespace

int main() {
    test_copy_resource_color_srgb_depth_int();
    test_copy_texture_region_subbox_and_xbox_slot85();
    test_compute_storage_2d_and_3d_texture_copies();
    test_copy_edge_cases_fallbacks_and_device_lifecycle();
    test_native_copy_for_plain_destination();
    test_transcode_copy_bc_uint();
    test_hotpath_state_dedup_and_aux_lifecycle();
    test_unresolved_binding_fallback_reason_recording();
    test_ia_root_om_dedup_clearstate_and_rectlist_expansion();
    test_r9g9b9e5_sharedexp_widen_to_rgba16f();
    test_unresolvable_occlusion_query_writes_conservative_ones();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d test failure(s) in test_d3d12_guest_command_list_copy\n", g_failures);
        return 1;
    }
    std::printf("test_d3d12_guest_command_list_copy: all checks passed\n");
    return 0;
}

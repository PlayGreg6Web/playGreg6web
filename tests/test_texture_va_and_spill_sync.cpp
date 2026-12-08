#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <shared_mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/descriptor_heap.h"
#include "gpu/descriptor_words.h"
#include "gpu/pso_cache.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/st_spill_bridge.h"
#include "gpu/state_bridge.h"
#include "gpu/texture_va_lookup.h"
#include "gpu/tracked_texture_index.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_texture_va_and_spill_sync.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;
namespace ro = playgta6::gpu::ro_pack;
namespace sp = playgta6::gpu::st_spill;

struct Packet {
    GpuOpcode opcode{};
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode(const gpu::CommandEncoder& enc, size_t from = 0) {
    std::vector<Packet> out;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        off += sizeof(h);
        Packet p;
        p.opcode = static_cast<GpuOpcode>(h.opcode);
        p.payload.assign(enc.data() + off, enc.data() + off + h.payload_bytes);
        off += h.payload_bytes;
        out.push_back(std::move(p));
    }
    CHECK(off == enc.size());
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

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, uint32_t vis, GpuBindingLayoutType type,
                                     uint8_t binding_type, uint8_t view_dim = 0) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = vis;
    e.type = static_cast<uint8_t>(type);
    e.binding_type = binding_type;
    e.view_dimension = view_dim;
    return e;
}

d3d::ShaderBinding join(uint32_t binding, d3d::DescriptorRangeType range, uint32_t reg, bool root_consts = false) {
    d3d::ShaderBinding s{};
    s.binding = binding;
    s.register_class = range;
    s.shader_register = reg;
    s.register_space = 0;
    s.root_constants = root_consts;
    return s;
}

// =================================================================================================
// 1. Multi-owner textures_by_va_ format-family & dimension ranking tests
// =================================================================================================

void test_dxgi_format_family_and_ranking_unit() {
    using D = pso::DxgiFormat;

    // Exact match beats compatible typeless/depth-plane/sRGB beats same-family beats unrelated.
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::R32_UINT),
                                         static_cast<uint32_t>(D::R32_UINT)) == 3u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::R32_TYPELESS),
                                         static_cast<uint32_t>(D::R32_UINT)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::D32_FLOAT),
                                         static_cast<uint32_t>(D::R32_FLOAT)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::D16_UNORM),
                                         static_cast<uint32_t>(D::R16_UNORM)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::D24_UNORM_S8_UINT),
                                         static_cast<uint32_t>(D::R24_UNORM_X8_TYPELESS)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::D32_FLOAT_S8X24_UINT),
                                         static_cast<uint32_t>(D::X32_TYPELESS_G8X24_UINT)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::D16_UNORM_S8_UINT),
                                         static_cast<uint32_t>(D::R16_UNORM_X8_TYPELESS)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::R8G8B8A8_UNORM),
                                         static_cast<uint32_t>(D::R8G8B8A8_UNORM_SRGB)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::BC7_TYPELESS),
                                         static_cast<uint32_t>(D::BC7_UNORM_SRGB)) == 2u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::R32_UINT),
                                         static_cast<uint32_t>(D::R32_FLOAT)) == 1u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::R8_TYPELESS),
                                         static_cast<uint32_t>(D::A8_UNORM)) == 1u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::R16G16B16A16_FLOAT),
                                         static_cast<uint32_t>(D::R8G8B8A8_UNORM)) == 0u);
    CHECK(bridge::texture_va_format_rank(static_cast<uint32_t>(D::R11G11B10_FLOAT),
                                         static_cast<uint32_t>(D::R9G9B9E5_SHAREDEXP)) == 0u);

    // Dimension + MSAA ranking.
    CHECK(bridge::texture_va_dimension_rank(GpuTextureDimension::Dim2D, 1u,
                                            d3d::ViewDimension::Texture2D) == 2u);
    CHECK(bridge::texture_va_dimension_rank(GpuTextureDimension::Dim2D, 4u,
                                            d3d::ViewDimension::Texture2DMs) == 2u);
    CHECK(bridge::texture_va_dimension_rank(GpuTextureDimension::Dim2D, 4u,
                                            d3d::ViewDimension::Texture2D) == 1u);
    CHECK(bridge::texture_va_dimension_rank(GpuTextureDimension::Dim3D, 1u,
                                            d3d::ViewDimension::Texture2D) == 0u);
    CHECK(bridge::texture_va_dimension_rank(GpuTextureDimension::Dim3D, 1u,
                                            d3d::ViewDimension::Texture3D) == 2u);
    CHECK(bridge::texture_va_dimension_rank(GpuTextureDimension::Dim1D, 1u,
                                            d3d::ViewDimension::Texture1DArray) == 2u);
}

void test_placed_heap_aliased_textures_and_decode_view_words() {
    using D = pso::DxgiFormat;

    d3d::DescriptorHeapRegistry heaps;
    bridge::BridgeOptions opts{};
    bridge::StateBridgeDevice device(heaps, opts);

    constexpr uint64_t kAliasedVa = 0x0000000140000000ull;
    constexpr uint32_t kVisBuf = 101u;  // R32_UINT visbuffer
    constexpr uint32_t kHdr = 102u;     // R16G16B16A16_FLOAT HDR color
    constexpr uint32_t kDepth = 103u;   // D32_FLOAT depth
    constexpr uint32_t kGBuf = 104u;    // R8G8B8A8_UNORM G-buffer (registered last = most recent)

    auto make_tex = [&](D fmt, GpuTextureDimension dim = GpuTextureDimension::Dim2D, uint32_t samples = 1u) {
        bridge::TextureInfo ti{};
        ti.format = fmt;
        ti.width = 1920u;
        ti.height = 1080u;
        ti.depth_or_array_size = dim == GpuTextureDimension::Dim3D ? 16u : 1u;
        ti.mip_levels = 1u;
        ti.sample_count = samples;
        ti.dimension = dim;
        ti.gpu_va = kAliasedVa;
        ti.storage = (fmt != D::D32_FLOAT);
        ti.render_target = (fmt != D::D32_FLOAT);
        ti.depth_stencil = (fmt == D::D32_FLOAT);
        return ti;
    };

    device.register_texture(kVisBuf, make_tex(D::R32_UINT));
    device.register_texture(kHdr, make_tex(D::R16G16B16A16_FLOAT));
    device.register_texture(kDepth, make_tex(D::D32_FLOAT));
    device.register_texture(kGBuf, make_tex(D::R8G8B8A8_UNORM));

    // 1-arg lookup keeps O(1) recency semantics (most recently registered live owner).
    CHECK(device.texture_at(kAliasedVa) == kGBuf);

    // Format-aware lookups pick each exact aliased owner cleanly.
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R32_UINT),
                            d3d::ViewDimension::Texture2D) == kVisBuf);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R16G16B16A16_FLOAT),
                            d3d::ViewDimension::Texture2D) == kHdr);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::D32_FLOAT),
                            d3d::ViewDimension::Texture2D) == kDepth);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R8G8B8A8_UNORM),
                            d3d::ViewDimension::Texture2D) == kGBuf);

    // Compatible view-family lookups:
    // - R32_FLOAT SRV sampling depth prefers D32_FLOAT (rank 2) over concrete R32_UINT (rank 1)!
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R32_FLOAT),
                            d3d::ViewDimension::Texture2D) == kDepth);
    // - R8G8B8A8_UNORM_SRGB SRV prefers R8G8B8A8_UNORM (rank 2) over unrelated formats!
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R8G8B8A8_UNORM_SRGB),
                            d3d::ViewDimension::Texture2D) == kGBuf);

    // End-to-end GFX10 image descriptor decode via bridge::decode_view_words:
    auto encode_and_decode = [&](D view_fmt, d3d::DescriptorRangeType range, d3d::ViewDescriptor* out) {
        bridge::AddressTexture shape{};
        shape.dimension = 3u;  // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        shape.width = 1920u;
        shape.height = 1080u;
        shape.depth_or_array_size = 1u;
        shape.mip_levels = 1u;
        shape.sample_count = 1u;
        shape.format = static_cast<uint32_t>(view_fmt);
        d3d::ViewDescriptor src{};
        src.kind = range == d3d::DescriptorRangeType::Uav ? d3d::DescriptorKind::Uav : d3d::DescriptorKind::Srv;
        src.dimension = static_cast<uint8_t>(d3d::ViewDimension::Texture2D);
        src.format = static_cast<uint32_t>(view_fmt);
        src.mip_levels = 1u;
        src.array_size = 1u;
        uint32_t words[8] = {};
        CHECK(bridge::image_words_at_address(kAliasedVa, shape, src, words) == bridge::WordsStatus::Ok);
        return bridge::decode_view_words(device, words, range, out);
    };

    d3d::ViewDescriptor v{};
    CHECK(encode_and_decode(D::R32_UINT, d3d::DescriptorRangeType::Uav, &v) == bridge::DecodeStatus::Ok);
    CHECK(v.resource_id == kVisBuf && v.format == static_cast<uint32_t>(D::R32_UINT));

    CHECK(encode_and_decode(D::R16G16B16A16_FLOAT, d3d::DescriptorRangeType::Srv, &v) == bridge::DecodeStatus::Ok);
    CHECK(v.resource_id == kHdr && v.format == static_cast<uint32_t>(D::R16G16B16A16_FLOAT));

    CHECK(encode_and_decode(D::R32_FLOAT, d3d::DescriptorRangeType::Srv, &v) == bridge::DecodeStatus::Ok);
    CHECK(v.resource_id == kDepth && v.format == static_cast<uint32_t>(D::D32_FLOAT));

    CHECK(encode_and_decode(D::R8G8B8A8_UNORM_SRGB, d3d::DescriptorRangeType::Srv, &v) == bridge::DecodeStatus::Ok);
    CHECK(v.resource_id == kGBuf && v.format == static_cast<uint32_t>(D::R8G8B8A8_UNORM_SRGB));

    // Exact format match still beats a newer typeless owner in the same family.
    constexpr uint32_t kR32Typeless = 105u;
    device.register_texture(kR32Typeless, make_tex(D::R32_TYPELESS));
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R32_UINT),
                            d3d::ViewDimension::Texture2D) == kVisBuf);
    // For R32_SINT (no exact owner), the typeless R32_TYPELESS (rank 2) beats concrete R32_UINT (rank 1)!
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R32_SINT),
                            d3d::ViewDimension::Texture2D) == kR32Typeless);

    // Dimension & MSAA tie-breaking when formats match.
    constexpr uint32_t kHdr3d = 106u;
    constexpr uint32_t kHdrMsaa = 107u;
    device.register_texture(kHdr3d, make_tex(D::R16G16B16A16_FLOAT, GpuTextureDimension::Dim3D, 1u));
    device.register_texture(kHdrMsaa, make_tex(D::R16G16B16A16_FLOAT, GpuTextureDimension::Dim2D, 4u));
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R16G16B16A16_FLOAT),
                            d3d::ViewDimension::Texture3D) == kHdr3d);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R16G16B16A16_FLOAT),
                            d3d::ViewDimension::Texture2DMs) == kHdrMsaa);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R16G16B16A16_FLOAT),
                            d3d::ViewDimension::Texture2D) == kHdr);

    // Unregistering the newest owners must preserve all older aliased textures!
    device.unregister_resource(kHdrMsaa);
    device.unregister_resource(kHdr3d);
    device.unregister_resource(kR32Typeless);
    device.unregister_resource(kGBuf);
    CHECK(device.texture_at(kAliasedVa) == kDepth);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R32_UINT),
                            d3d::ViewDimension::Texture2D) == kVisBuf);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R16G16B16A16_FLOAT),
                            d3d::ViewDimension::Texture2D) == kHdr);

    // Re-registering kVisBuf at a new VA moves it without disturbing kHdr/kDepth at kAliasedVa.
    constexpr uint64_t kOtherVa = 0x0000000150000000ull;
    bridge::TextureInfo moved = make_tex(D::R32_UINT);
    moved.gpu_va = kOtherVa;
    device.register_texture(kVisBuf, moved);
    CHECK(device.texture_at(kOtherVa) == kVisBuf);
    CHECK(device.texture_at(kAliasedVa, static_cast<uint32_t>(D::R32_UINT),
                            d3d::ViewDimension::Texture2D) == kDepth);

    // Unregistering the remaining owners empties the VA cleanly.
    device.unregister_resource(kDepth);
    device.unregister_resource(kHdr);
    CHECK(device.texture_at(kAliasedVa) == 0u);
    CHECK(device.texture_at(kOtherVa) == kVisBuf);
}

// =================================================================================================
// 2. ro_pack & st_spill GPU-ordered headers + unconditional GPU dirty-mask clearing tests
// =================================================================================================

void test_ro_pack_gpu_ordered_headers_wrap_and_empty_graphics_pass_split() {
    using O = GpuOpcode;

    d3d::DescriptorHeapRegistry heaps;
    d3d::DescriptorHeap* srv_heap = nullptr;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 16, true}, &srv_heap) == d3d::Status::Ok);
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::Rtv, 4, false}, &rtv_heap) == d3d::Status::Ok);

    // Tiny ro_pack pool (1 slab of 512 bytes) to force intra-frame wrap on the 2nd dispatch!
    bridge::BridgeOptions opts{};
    opts.ro_pack_pool.initial_slab_bytes = 512u;
    opts.ro_pack_pool.max_slab_bytes = 512u;
    opts.ro_pack_pool.max_slabs = 1u;
    opts.ro_pack_pool.max_total_bytes = 512u;
    bridge::StateBridgeDevice device(heaps, opts);

    constexpr uint32_t kBufA = 301u;
    constexpr uint32_t kBufB = 302u;
    constexpr uint32_t kRtvTex = 303u;
    device.register_buffer(kBufA, 0x100000ull, 256u);
    device.register_buffer(kBufB, 0x200000ull, 128u);
    bridge::TextureInfo rtv_ti{};
    rtv_ti.format = pso::DxgiFormat::B8G8R8A8_UNORM;
    rtv_ti.width = 64u;
    rtv_ti.height = 64u;
    rtv_ti.mip_levels = 1u;
    rtv_ti.dimension = GpuTextureDimension::Dim2D;
    rtv_ti.render_target = true;
    device.register_texture(kRtvTex, rtv_ti);

    d3d::ViewDesc rtv_desc{};
    rtv_desc.dimension = d3d::ViewDimension::Texture2D;
    rtv_desc.format = static_cast<uint32_t>(pso::DxgiFormat::B8G8R8A8_UNORM);
    CHECK(heaps.create_render_target_view(kRtvTex, &rtv_desc, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rcbv{};
    rcbv.parameter_type = d3d::RootParameterType::Cbv;
    rcbv.shader_register = 0;
    rsd.parameters = {rcbv};
    d3d::RootSignature sig;
    CHECK(d3d::RootSignature::build(rsd, &sig).ok());

    // Compute pipeline with 1 ro_pack entry (b0).
    constexpr uint64_t kCsKey = 0x7101ull;
    device.register_shader_module(kCsKey, 701u);
    bridge::PipelineLayoutDesc pl_cs{};
    pl_cs.groups.resize(1);
    pl_cs.ro_pack = true;
    pl_cs.ro_pack_visibility = GpuShaderStageBits::Compute;
    bridge::LayoutBinding ro0{};
    ro0.entry = layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::Buffer,
                             static_cast<uint8_t>(GpuBufferBindingType::Uniform));
    ro0.entry.min_binding_size = 256u;
    ro0.join = join(0, d3d::DescriptorRangeType::Cbv, 0);
    pl_cs.ro_pack_entries = {ro0};
    device.register_pipeline_layout(kCsKey, 0, pl_cs);
    auto cs_pso = device.create_compute_pipeline_state({0, kCsKey}, &sig);
    CHECK(cs_pso != nullptr && cs_pso->diagnostics() == 0);

    // Dispatch 1 (256B -> total ~272B -> 512B stride) fills the 512B slab;
    // Dispatch 2 (128B -> total ~144B -> 256B stride) WRAPS to offset 0 of the SAME slab!
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
    list.SetComputePipelineState(cs_pso.get());
    CHECK(list.SetComputeRootConstantBufferView(0, 0x100000ull) == d3d::Status::Ok);
    list.Dispatch(2, 1, 1);
    CHECK(list.SetComputeRootConstantBufferView(0, 0x200000ull) == d3d::Status::Ok);
    list.Dispatch(3, 1, 1);
    CHECK(list.stats().ro_pack_dispatches == 2u);
    CHECK(list.stats().ro_pack_pool_wraps == 1u);

    {
        const std::vector<Packet> pkts = decode(enc);
        // Collect created storage-only ro_pack slab IDs (Storage | CopyDst without Uniform).
        std::unordered_set<uint32_t> slab_ids;
        uint32_t params_ring_id = 0u;
        for (const Packet& pkt : pkts) {
            if (pkt.opcode == O::CreateBuffer) {
                const auto cb = pod<GpuCreateBufferPayload>(pkt);
                if (cb.usage_flags == (GpuBufferUsage::Storage | GpuBufferUsage::CopyDst)) {
                    slab_ids.insert(cb.id);
                } else if ((cb.usage_flags & GpuBufferUsage::Uniform) != 0u &&
                           (cb.usage_flags & GpuBufferUsage::Storage) != 0u) {
                    params_ring_id = cb.id;
                }
            }
        }
        CHECK(slab_ids.size() == 1u);
        CHECK(params_ring_id != 0u);

        // CRITICAL invariant (2a): ZERO WriteBuffer packets ever target the ro_pack slab directly!
        std::vector<uint32_t> hdr_stage_offsets;
        std::vector<std::array<uint32_t, 2>> hdr_values;
        uint32_t copy_dispatches_before_d1 = 0u;
        uint32_t copy_dispatches_between_d1_d2 = 0u;
        bool saw_d1 = false;
        bool saw_d2 = false;
        for (const Packet& pkt : pkts) {
            if (pkt.opcode == O::WriteBuffer) {
                const auto w = pod<GpuWriteBufferPayload>(pkt);
                CHECK(slab_ids.count(w.id) == 0u);
                if (w.id == params_ring_id && w.data_len == 8u) {
                    hdr_stage_offsets.push_back(w.dst_offset);
                    std::array<uint32_t, 2> hw{};
                    std::memcpy(hw.data(), pkt.payload.data() + sizeof(w), sizeof(hw));
                    hdr_values.push_back(hw);
                }
            } else if (pkt.opcode == O::DispatchCompute) {
                const auto d = pod<GpuDispatchComputePayload>(pkt);
                if (d.workgroup_x == 2u && d.workgroup_y == 1u && d.workgroup_z == 1u) {
                    saw_d1 = true;
                } else if (d.workgroup_x == 3u && d.workgroup_y == 1u && d.workgroup_z == 1u) {
                    saw_d2 = true;
                } else if (!saw_d1) {
                    ++copy_dispatches_before_d1;
                } else if (!saw_d2) {
                    ++copy_dispatches_between_d1_d2;
                }
            }
        }
        CHECK(saw_d1 && saw_d2);
        // Each dispatch emits 1 GPU header copy + 1 entry copy = 2 compute dispatches before consumer.
        CHECK(copy_dispatches_before_d1 == 2u);
        CHECK(copy_dispatches_between_d1_d2 == 2u);
        // Both headers staged at DISTINCT params_ring offsets with distinct word lengths (64 vs 32)!
        CHECK(hdr_stage_offsets.size() == 2u);
        if (hdr_stage_offsets.size() == 2u) {
            CHECK(hdr_stage_offsets[0] != hdr_stage_offsets[1]);
            CHECK(hdr_values[0][0] == 4u && hdr_values[0][1] == 64u);
            CHECK(hdr_values[1][0] == 4u && hdr_values[1][1] == 32u);
        }
    }

    // Graphics ro_pack PSO with 0 live entries (all unbound) inside an open render pass MUST STILL
    // close the render pass before emitting its GPU-ordered zero-header copy compute dispatch!
    constexpr uint64_t kVsPlain = 0x7201ull;
    constexpr uint64_t kPsPlain = 0x7202ull;
    constexpr uint64_t kVsRoEmpty = 0x7203ull;
    constexpr uint64_t kPsRoEmpty = 0x7204ull;
    device.register_shader_module(kVsPlain, 711u);
    device.register_shader_module(kPsPlain, 712u);
    device.register_shader_module(kVsRoEmpty, 713u);
    device.register_shader_module(kPsRoEmpty, 714u);

    bridge::PipelineLayoutDesc pl_plain{};
    pl_plain.groups.resize(1);
    device.register_pipeline_layout(kVsPlain, kPsPlain, pl_plain);

    bridge::PipelineLayoutDesc pl_ro_empty{};
    pl_ro_empty.groups.resize(1);
    pl_ro_empty.ro_pack = true;
    pl_ro_empty.ro_pack_visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
    bridge::LayoutBinding unbound{};
    unbound.entry = layout_entry(0, pl_ro_empty.ro_pack_visibility, GpuBindingLayoutType::Buffer,
                                 static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
    unbound.join = join(0, d3d::DescriptorRangeType::Srv, d3d::kNoIndex);
    unbound.join.register_space = d3d::kNoIndex;
    pl_ro_empty.ro_pack_entries = {unbound};
    device.register_pipeline_layout(kVsRoEmpty, kPsRoEmpty, pl_ro_empty);

    pso::D3D12GraphicsPsoDesc gd{};
    gd.vs = kVsPlain;
    gd.ps = kPsPlain;
    gd.NumRenderTargets = 1;
    gd.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    auto plain_pso = device.create_graphics_pipeline_state(gd, &sig);
    gd.vs = kVsRoEmpty;
    gd.ps = kPsRoEmpty;
    auto empty_ro_pso = device.create_graphics_pipeline_state(gd, &sig);
    CHECK(plain_pso != nullptr && empty_ro_pso != nullptr);

    const size_t mark_gfx = enc.size();
    const d3d::CpuDescriptorHandle rtv = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv, false, nullptr);
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    list.SetGraphicsRootSignature(&sig);
    list.SetPipelineState(plain_pso.get());
    list.DrawInstanced(3, 1, 0, 0);
    // Render pass is now open; switch to 0-copy ro_pack PSO and draw.
    list.SetPipelineState(empty_ro_pso.get());
    list.DrawInstanced(3, 1, 0, 0);
    list.Close();

    {
        const std::vector<Packet> pkts = decode(enc, mark_gfx);
        bool in_rp = false;
        uint32_t compute_dispatches = 0u;
        uint32_t render_passes = 0u;
        for (const Packet& pkt : pkts) {
            if (pkt.opcode == O::BeginRenderPass) {
                CHECK(!in_rp);
                in_rp = true;
                ++render_passes;
            } else if (pkt.opcode == O::EndRenderPass) {
                CHECK(in_rp);
                in_rp = false;
            } else if (pkt.opcode == O::SetComputePipeline || pkt.opcode == O::DispatchCompute) {
                CHECK(!in_rp);
                if (pkt.opcode == O::DispatchCompute) {
                    ++compute_dispatches;
                }
            }
        }
        CHECK(!in_rp);
        CHECK(render_passes == 2u);
        CHECK(compute_dispatches == 1u);  // GPU zero-header copy ran strictly between the 2 render passes!
    }
}

void test_st_spill_gpu_ordered_header_and_unconditional_gpu_dirty_clear() {
    using O = GpuOpcode;
    using F = pso::WgpuTextureFormat;

    d3d::DescriptorHeapRegistry heaps;
    d3d::DescriptorHeap* uav_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 8, true}, &uav_heap) == d3d::Status::Ok);

    // Small st_spill pool (1 slab of 4096 bytes initial, max 8192 bytes) to exercise:
    //  1) small non-wrapped dirty mask (<= 4096 bytes),
    //  2) intra-frame wrap to offset 0 (wrapped == true),
    //  3) post-wrap subsequent dispatch on the SAME already-wrapped slab (wrapped == false!),
    //  4) slab growth & retirement cleanup of ro_pack_copy_groups_.
    bridge::BridgeOptions opts{};
    opts.st_spill_pool.initial_slab_bytes = 4096u;
    opts.st_spill_pool.max_slab_bytes = 16384u;
    opts.st_spill_pool.max_slabs = 1u;
    opts.st_spill_pool.max_total_bytes = 16384u;
    bridge::StateBridgeDevice device(heaps, opts);

    constexpr uint32_t kTexSmall = 401u;   // 8x8 -> 64 texels: dirty = 2w (aligned 4w = 16B), data = 256w (1024B)
    constexpr uint32_t kTexMedium = 402u;  // 32x16 -> 512 texels: dirty = 16w (64B), data = 2048w (8192B -> grows slab!)
    bridge::TextureInfo ts{};
    ts.format = pso::DxgiFormat::R8G8B8A8_UNORM;
    ts.width = 8u;
    ts.height = 8u;
    ts.mip_levels = 1u;
    ts.dimension = GpuTextureDimension::Dim2D;
    ts.storage = true;
    device.register_texture(kTexSmall, ts);

    bridge::TextureInfo tm = ts;
    tm.width = 32u;
    tm.height = 16u;
    device.register_texture(kTexMedium, tm);

    d3d::ViewDesc vd{};
    vd.dimension = d3d::ViewDimension::Texture2D;
    vd.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
    vd.mip_levels = 1u;
    CHECK(heaps.create_unordered_access_view(kTexSmall, 0, &vd, uav_heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_unordered_access_view(kTexMedium, 0, &vd, uav_heap->cpu_handle(1)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    tbl.ranges = {{d3d::DescriptorRangeType::Uav, 2, 0, 0, 0}};
    rsd.parameters = {tbl};
    d3d::RootSignature sig;
    CHECK(d3d::RootSignature::build(rsd, &sig).ok());

    auto make_spill_pso = [&](uint64_t key, uint32_t mod_id, uint32_t uav_reg) {
        device.register_shader_module(key, mod_id);
        bridge::PipelineLayoutDesc pl{};
        pl.groups.resize(1);
        pl.st_spill = true;
        pl.st_spill_visibility = GpuShaderStageBits::Compute;
        bridge::LayoutBinding lb{};
        lb.entry = layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                                static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly),
                                static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
        lb.entry.storage_format = static_cast<uint8_t>(F::Rgba8Unorm);
        lb.join = join(0, d3d::DescriptorRangeType::Uav, uav_reg);
        pl.st_spill_entries = {lb};
        device.register_pipeline_layout(key, 0, pl);
        return device.create_compute_pipeline_state({0, key}, &sig);
    };

    auto cs_small = make_spill_pso(0x7301ull, 731u, 0u);
    auto cs_med = make_spill_pso(0x7302ull, 732u, 1u);
    CHECK(cs_small != nullptr && cs_med != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(device, enc);
    d3d::DescriptorHeap* bound[] = {uav_heap};
    CHECK(list.SetDescriptorHeaps(1, bound) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
    CHECK(list.SetComputeRootDescriptorTable(0, uav_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.SetComputePipelineState(cs_small.get());

    // 8x8 slice = 8w hdr + 4w dirty + 256w data = 1072B -> 1280B stride.
    // Slab = 4096B holds 3 slices (0, 1280, 2560).
    // Dispatch 1..3: !wrapped (small dirty = 16B <= 4096B!).
    // Dispatch 4: WRAPS slab back to 0 (wrapped == true).
    // Dispatch 5: offset 1280 on ALREADY-WRAPPED slab (wrapped == false!).
    const std::array<uint32_t, 5> markers = {11u, 12u, 13u, 14u, 15u};
    for (const uint32_t m : markers) {
        list.Dispatch(m, 1, 1);
    }
    CHECK(list.stats().st_spill_dispatches == 5u);
    CHECK(list.stats().st_spill_pool_wraps == 1u);

    {
        const std::vector<Packet> pkts = decode(enc);
        std::unordered_set<uint32_t> spill_slab_ids;
        uint32_t params_ring_id = 0u;
        for (const Packet& pkt : pkts) {
            if (pkt.opcode == O::CreateBuffer) {
                const auto cb = pod<GpuCreateBufferPayload>(pkt);
                if (cb.usage_flags == (GpuBufferUsage::Storage | GpuBufferUsage::CopyDst)) {
                    spill_slab_ids.insert(cb.id);
                } else if ((cb.usage_flags & GpuBufferUsage::Uniform) != 0u &&
                           (cb.usage_flags & GpuBufferUsage::Storage) != 0u) {
                    params_ring_id = cb.id;
                }
            }
        }
        CHECK(spill_slab_ids.size() == 1u);
        CHECK(params_ring_id != 0u);

        // CRITICAL invariants (2a + 2b):
        //  - ZERO WriteBuffer packets directly target the st_spill slab (no direct header write
        //    AND no inline CPU dirty-mask clear)!
        //  - Every one of the 5 dispatches (including small non-wrapped #1..#3, wrapped #4, AND
        //    post-wrap !wrapped #5) emits:
        //      GPU header copy (1,1,1) -> GPU dirty clear (1,1,1) -> consumer (m,1,1) -> scatter (1,1,1)!
        std::vector<GpuDispatchComputePayload> dispatches;
        std::vector<sp::ClearPassParams> clear_params;
        for (const Packet& pkt : pkts) {
            if (pkt.opcode == O::WriteBuffer) {
                const auto w = pod<GpuWriteBufferPayload>(pkt);
                CHECK(spill_slab_ids.count(w.id) == 0u);
                if (w.id == params_ring_id && w.data_len == sizeof(sp::ClearPassParams)) {
                    // Distinguish ClearPassParams (reserved == 0, word_count == 4, stride == 64)
                    // from CopyPassParams (word_count == 8, stride == 64).
                    const auto cp = pod<sp::ClearPassParams>(pkt, sizeof(w));
                    if (cp.word_count == 4u && cp.stride == 64u && cp.reserved == 0u) {
                        clear_params.push_back(cp);
                    }
                }
            } else if (pkt.opcode == O::DispatchCompute) {
                dispatches.push_back(pod<GpuDispatchComputePayload>(pkt));
            }
        }
        CHECK(dispatches.size() == 20u);  // 5 * (header copy + dirty clear + consumer + scatter)
        if (dispatches.size() == 20u) {
            for (size_t k = 0; k < 5u; ++k) {
                CHECK(dispatches[k * 4u + 0u].workgroup_x == 1u);
                CHECK(dispatches[k * 4u + 1u].workgroup_x == 1u);
                CHECK(dispatches[k * 4u + 2u].workgroup_x == markers[k]);
                CHECK(dispatches[k * 4u + 3u].workgroup_x == 1u);
            }
        }
        // Verify each dispatch's GPU clear targeted the exact slice dirty word offset:
        // slice 0 -> 0 + 8 = 8; slice 1 -> 1280/4 + 8 = 328; slice 2 -> 2560/4 + 8 = 648;
        // wrapped slice 3 -> 0 + 8 = 8; post-wrap slice 4 -> 1280/4 + 8 = 328!
        CHECK(clear_params.size() == 5u);
        if (clear_params.size() == 5u) {
            CHECK(clear_params[0].dst_word_offset == 8u);
            CHECK(clear_params[1].dst_word_offset == 328u);
            CHECK(clear_params[2].dst_word_offset == 648u);
            CHECK(clear_params[3].dst_word_offset == 8u);
            CHECK(clear_params[4].dst_word_offset == 328u);
        }
    }

    // Dispatch 6 with medium 32x16 texture (> 4096B slab) retires the 4096B slab and creates a larger
    // one; after list.Reset() drops the recorded pin, advance_present_frame must emit deferred
    // DestroyResource for the retired slab + its cached copy/clear/scatter/group-3 BGs!
    list.SetComputePipelineState(cs_med.get());
    list.Dispatch(2, 2, 1);
    list.Close();
    list.Reset();
    const size_t mark_retire = enc.size();
    device.advance_present_frame(1u, enc);
    device.advance_present_frame(2u, enc);
    device.advance_present_frame(3u, enc);
    device.advance_present_frame(4u, enc);
    {
        const std::vector<Packet> pkts = decode(enc, mark_retire);
        uint32_t destroyed = 0u;
        for (const Packet& pkt : pkts) {
            if (pkt.opcode == O::DestroyResource) {
                ++destroyed;
            }
        }
        // Must destroy at least the retired slab + its ro_pack_copy_group + st_spill_clear_group +
        // st_spill_scatter_group (>= 4 resources)!
        CHECK(destroyed >= 4u);
    }
}

// =================================================================================================
// 4. TrackedTexturePresenceIndex & Device::texture_sync_generation_for lock-free + shared_mutex tests
// =================================================================================================

void test_tracked_texture_presence_index_unit_and_stress() {
    auto idx = std::make_unique<gpu::TrackedTexturePresenceIndex>();
    constexpr uint32_t kLimit = gpu::TrackedTexturePresenceIndex::kDirectLimit;  // 65536

    // Empty state: direct, boundary, and overflow IDs are all absent.
    CHECK(!idx->maybe_any(0u));
    CHECK(!idx->maybe_any(1u));
    CHECK(!idx->maybe_any(kLimit - 1u));
    CHECK(!idx->maybe_any(kLimit));
    CHECK(!idx->maybe_any(100000u));
    CHECK(idx->overflow_count() == 0u);

    // Direct IDs including 0, 63, 64, and 65535 (boundary).
    const std::array<uint32_t, 5> direct_ids = {0u, 1u, 63u, 64u, kLimit - 1u};
    for (const uint32_t id : direct_ids) {
        idx->insert_tracked(id);
        CHECK(idx->maybe_any(id));
        CHECK(idx->maybe_tracked_locked(id));
        CHECK(!idx->maybe_copy_dest_locked(id));
        CHECK(!idx->maybe_readback_owned_locked(id));
    }
    CHECK(!idx->maybe_any(2u));
    CHECK(!idx->maybe_any(kLimit - 2u));
    CHECK(!idx->maybe_any(kLimit));
    CHECK(idx->overflow_count() == 0u);

    // Multi-map membership on a direct ID: erasing from one map keeps union bit set until all clear.
    constexpr uint32_t kDirectMulti = 42u;
    idx->insert_tracked(kDirectMulti);
    idx->insert_copy_dest(kDirectMulti);
    idx->insert_readback_owned(kDirectMulti);
    // Idempotent duplicate insert.
    idx->insert_tracked(kDirectMulti);
    CHECK(idx->maybe_any(kDirectMulti));
    CHECK(idx->maybe_tracked_locked(kDirectMulti));
    CHECK(idx->maybe_copy_dest_locked(kDirectMulti));
    CHECK(idx->maybe_readback_owned_locked(kDirectMulti));

    idx->erase_tracked(kDirectMulti);
    CHECK(idx->maybe_any(kDirectMulti));  // still in copy_dest & readback_owned
    CHECK(!idx->maybe_tracked_locked(kDirectMulti));
    CHECK(idx->maybe_copy_dest_locked(kDirectMulti));
    CHECK(idx->maybe_readback_owned_locked(kDirectMulti));

    idx->erase_copy_dest(kDirectMulti);
    CHECK(idx->maybe_any(kDirectMulti));  // still in readback_owned
    CHECK(!idx->maybe_copy_dest_locked(kDirectMulti));
    CHECK(idx->maybe_readback_owned_locked(kDirectMulti));

    idx->erase_readback_owned(kDirectMulti);
    CHECK(!idx->maybe_any(kDirectMulti));
    CHECK(!idx->maybe_readback_owned_locked(kDirectMulti));
    // Idempotent duplicate erase.
    idx->erase_readback_owned(kDirectMulti);
    CHECK(!idx->maybe_any(kDirectMulti));

    // Boundary 65536 and high overflow IDs: multi-map membership must not double-count or underflow.
    constexpr uint32_t kOverA = kLimit;
    constexpr uint32_t kOverB = 0x00123456u;
    idx->insert_tracked(kOverA);
    CHECK(idx->overflow_count() == 1u);
    CHECK(idx->maybe_any(kOverA));
    CHECK(idx->maybe_tracked_locked(kOverA));
    CHECK(!idx->maybe_copy_dest_locked(kOverA));

    idx->insert_copy_dest(kOverA);
    idx->insert_copy_dest(kOverA);  // duplicate
    CHECK(idx->overflow_count() == 1u);
    CHECK(idx->maybe_copy_dest_locked(kOverA));

    idx->insert_readback_owned(kOverB);
    CHECK(idx->overflow_count() == 2u);
    CHECK(idx->maybe_readback_owned_locked(kOverB));

    idx->erase_tracked(kOverA);
    CHECK(idx->overflow_count() == 2u);  // kOverA still in copy_dest
    CHECK(idx->maybe_any(kOverA));
    idx->erase_tracked(kOverA);  // duplicate erase must not underflow
    CHECK(idx->overflow_count() == 2u);

    idx->erase_copy_dest(kOverA);
    CHECK(idx->overflow_count() == 1u);  // only kOverB remains

    // erase_all removes across all 3 maps at once (direct & overflow).
    idx->insert_tracked(123u);
    idx->insert_copy_dest(123u);
    idx->insert_readback_owned(123u);
    idx->erase_all(123u);
    CHECK(!idx->maybe_any(123u));
    CHECK(!idx->maybe_tracked_locked(123u));
    CHECK(!idx->maybe_copy_dest_locked(123u));
    CHECK(!idx->maybe_readback_owned_locked(123u));

    idx->insert_tracked(kOverB);
    idx->erase_all(kOverB);
    CHECK(idx->overflow_count() == 0u);
    CHECK(!idx->maybe_any(kOverB));
    CHECK(!idx->maybe_any(kOverA));

    // clear() resets all direct and overflow state.
    idx->insert_tracked(5u);
    idx->insert_copy_dest(kLimit + 7u);
    CHECK(idx->maybe_any(5u));
    CHECK(idx->overflow_count() == 1u);
    idx->clear();
    CHECK(!idx->maybe_any(5u));
    CHECK(!idx->maybe_any(kLimit - 1u));
    CHECK(!idx->maybe_any(kLimit + 7u));
    CHECK(idx->overflow_count() == 0u);

    // Multi-thread concurrent reader/writer stress test: zero false negatives after publish.
    std::shared_mutex rw_mtx;
    std::unordered_set<uint32_t> tracked_set;
    std::unordered_set<uint32_t> copy_set;
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> readers_ready{0u};
    std::atomic<uint32_t> published_id{0u};
    std::atomic<uint32_t> false_negatives{0u};
    std::atomic<uint64_t> reads_done{0u};

    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&, r]() {
            readers_ready.fetch_add(1u, std::memory_order_release);
            uint32_t probe = static_cast<uint32_t>(r * 17u + 1u);
            uint32_t local_iters = 0u;
            while (!stop.load(std::memory_order_acquire) || local_iters < 256u) {
                const uint32_t pub = published_id.load(std::memory_order_acquire);
                if (pub != 0u) {
                    if (!idx->maybe_any(pub)) {
                        // Could only miss if writer just removed it; confirm under shared_lock.
                        std::shared_lock<std::shared_mutex> lk(rw_mtx);
                        if (tracked_set.count(pub) != 0u || copy_set.count(pub) != 0u) {
                            false_negatives.fetch_add(1u, std::memory_order_relaxed);
                        }
                    } else {
                        std::shared_lock<std::shared_mutex> lk(rw_mtx);
                        const bool has_t = tracked_set.count(pub) != 0u;
                        const bool has_c = copy_set.count(pub) != 0u;
                        if (has_t && !idx->maybe_tracked_locked(pub)) {
                            false_negatives.fetch_add(1u, std::memory_order_relaxed);
                        }
                        if (has_c && !idx->maybe_copy_dest_locked(pub)) {
                            false_negatives.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                }
                const uint32_t id = (probe & 1u) ? (probe % 1024u) : (kLimit + (probe % 128u));
                if (idx->maybe_any(id)) {
                    std::shared_lock<std::shared_mutex> lk(rw_mtx);
                    (void)idx->maybe_tracked_locked(id);
                    (void)idx->maybe_copy_dest_locked(id);
                }
                probe += 13u;
                ++local_iters;
                reads_done.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    while (readers_ready.load(std::memory_order_acquire) < 4u) {
        std::this_thread::yield();
    }

    for (uint32_t iter = 1u; iter <= 400u; ++iter) {
        const uint32_t id = (iter % 3u == 0u) ? (kLimit + (iter % 64u)) : ((iter * 31u) % 512u + 1u);
        {
            std::unique_lock<std::shared_mutex> lk(rw_mtx);
            tracked_set.insert(id);
            idx->insert_tracked(id);
            if ((iter & 1u) != 0u) {
                copy_set.insert(id);
                idx->insert_copy_dest(id);
            }
        }
        published_id.store(id, std::memory_order_release);
        // Verify synchronized reader on this thread never gets a false negative.
        CHECK(idx->maybe_any(id));
        if ((iter & 3u) == 0u) {
            std::unique_lock<std::shared_mutex> lk(rw_mtx);
            tracked_set.erase(id);
            idx->erase_tracked(id);
            copy_set.erase(id);
            idx->erase_copy_dest(id);
        }
    }
    stop.store(true, std::memory_order_release);
    for (auto& t : readers) {
        t.join();
    }
    CHECK(false_negatives.load() == 0u);
    CHECK(reads_done.load() > 0u);
}

void test_device_texture_sync_generation_parity_and_concurrency() {
    namespace dg = playgta6::gpu::d3d12_guest;
    namespace com = playgta6::guest::com;
    constexpr uint64_t kMissBit = uint64_t{1} << 63;

    dg::DeviceOptions opts{};
    auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
    CHECK(dev.get() != nullptr);

    // 1. Untracked textures (0, direct IDs, boundary 65535, overflow 70000): lock-free stable gen.
    const uint64_t base_gen = dev->texture_sync_generation();
    CHECK((base_gen & kMissBit) == 0u);
    CHECK(dev->texture_sync_generation_for(0u) == base_gen);
    CHECK(dev->texture_sync_generation_for(17u) == base_gen);
    CHECK(dev->texture_sync_generation_for(65535u) == base_gen);
    CHECK(dev->texture_sync_generation_for(70000u) == base_gen);
    CHECK(!dev->tracked_texture_info(17u, nullptr));
    CHECK(!dev->tracked_texture_info(70000u, nullptr));

    // 2. Tracked texture (not window_checked): returns unique high-bit miss nonce.
    dg::TrackedTexture t1{};
    t1.resource_id = 200u;
    t1.gpu_va = 0x0000000020000000ull;
    t1.width = 64u;
    t1.height = 64u;
    dev->track_guest_texture(t1);
    dg::TrackedTexture info{};
    CHECK(dev->tracked_texture_info(200u, &info));
    CHECK(info.resource_id == 200u);
    const uint64_t miss1 = dev->texture_sync_generation_for(200u);
    const uint64_t miss2 = dev->texture_sync_generation_for(200u);
    CHECK((miss1 & kMissBit) != 0u);
    CHECK((miss2 & kMissBit) != 0u);
    CHECK(miss1 != miss2);
    // Untracked neighbor still takes the lock-free fast path and returns stable gen.
    CHECK(dev->texture_sync_generation_for(201u) == dev->texture_sync_generation());

    // 3. Copy destination overrides tracked_textures_: becomes dedup-safe (stable gen).
    dev->note_texture_copy_destination(200u);
    CHECK(dev->texture_sync_generation_for(200u) == dev->texture_sync_generation());
    CHECK(dev->tracked_texture_info(200u, nullptr));

    // 4. Dedup-safe window-checked tracked texture -> readback_owned forces miss nonce -> untrack restores fast path.
    dg::TrackedTexture t2{};
    t2.resource_id = 202u;
    t2.gpu_va = 0x0000000020100000ull;
    t2.width = 64u;
    t2.height = 64u;
    t2.window_indexed = true;
    t2.window_checked = true;
    t2.window_indexed_va = 0u;
    t2.window_indexed_size = 0u;
    t2.dirty_slots.clear();
    dev->track_guest_texture(t2);
    CHECK(dev->texture_sync_generation_for(202u) == dev->texture_sync_generation());

    dev->note_texture_readback_pending(202u);
    CHECK((dev->texture_sync_generation_for(202u) & kMissBit) != 0u);

    dev->untrack_guest_texture(202u);
    CHECK(!dev->tracked_texture_info(202u, nullptr));
    CHECK(dev->texture_sync_generation_for(202u) == dev->texture_sync_generation());

    // 5. Overflow ID (>= 65536) full lifecycle parity.
    constexpr uint32_t kOverId = 70001u;
    dg::TrackedTexture t_over{};
    t_over.resource_id = kOverId;
    t_over.gpu_va = 0x0000000020200000ull;
    t_over.width = 32u;
    t_over.height = 32u;
    dev->track_guest_texture(t_over);
    CHECK(dev->tracked_texture_info(kOverId, nullptr));
    CHECK((dev->texture_sync_generation_for(kOverId) & kMissBit) != 0u);
    dev->note_texture_copy_destination(kOverId);
    CHECK(dev->texture_sync_generation_for(kOverId) == dev->texture_sync_generation());
    dev->untrack_guest_texture(kOverId);
    CHECK(!dev->tracked_texture_info(kOverId, nullptr));
    CHECK(dev->texture_sync_generation_for(kOverId) == dev->texture_sync_generation());

    // 6. Concurrent parallel recording-thread reads across untracked/tracked/copy-dest/readback-owned IDs.
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> ready{0u};
    std::atomic<uint64_t> parallel_queries{0u};
    std::vector<std::thread> threads;
    for (int r = 0; r < 4; ++r) {
        threads.emplace_back([&, r]() {
            ready.fetch_add(1u, std::memory_order_release);
            uint32_t step = static_cast<uint32_t>(r * 11u);
            uint32_t iters = 0u;
            while (!stop.load(std::memory_order_acquire) || iters < 256u) {
                (void)dev->texture_sync_generation_for(200u);        // copy_dest
                (void)dev->texture_sync_generation_for(500u + (step & 63u));  // untracked direct
                (void)dev->texture_sync_generation_for(300u + (step & 15u));  // churned tracked
                (void)dev->texture_sync_generation_for(70100u + (step & 7u)); // churned overflow
                ++step;
                ++iters;
                parallel_queries.fetch_add(4u, std::memory_order_relaxed);
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < 4u) {
        std::this_thread::yield();
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        dg::TrackedTexture tc{};
        tc.resource_id = (i & 1u) ? (300u + (i & 15u)) : (70100u + (i & 7u));
        tc.gpu_va = 0x0000000021000000ull + uint64_t{i} * 0x10000ull;
        tc.width = 32u;
        tc.height = 32u;
        dev->track_guest_texture(tc);
        if ((i & 3u) == 1u) {
            dev->note_texture_readback_pending(tc.resource_id);
        } else if ((i & 3u) == 2u) {
            dev->note_texture_copy_destination(tc.resource_id);
        }
        if ((i & 7u) == 0u) {
            dev->untrack_guest_texture(tc.resource_id);
        }
    }
    stop.store(true, std::memory_order_release);
    for (auto& t : threads) {
        t.join();
    }
    CHECK(parallel_queries.load() > 0u);
    dev->untrack_guest_texture(200u);
}

}  // namespace

int main() {
    test_dxgi_format_family_and_ranking_unit();
    test_placed_heap_aliased_textures_and_decode_view_words();
    test_ro_pack_gpu_ordered_headers_wrap_and_empty_graphics_pass_split();
    test_st_spill_gpu_ordered_header_and_unconditional_gpu_dirty_clear();
    test_tracked_texture_presence_index_unit_and_stress();
    test_device_texture_sync_generation_parity_and_concurrency();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_texture_va_and_spill_sync: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_texture_va_and_spill_sync: all checks passed\n");
    return 0;
}

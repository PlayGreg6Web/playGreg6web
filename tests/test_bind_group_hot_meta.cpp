#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <thread>
#include <unordered_set>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/bind_group_hot_meta.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"
#include "gpu/state_bridge_lockfree_hot.h"

namespace {

std::atomic<int> g_failures{0};

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_bind_group_hot_meta.cpp:%d]: %s\n", line, expr);
        g_failures.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace hot = playgta6::gpu::bind_group_hot_meta;
namespace pso = playgta6::gpu::pso;
namespace d3d = playgta6::gpu::d3d12_state;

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

bridge::BridgeOptions make_options(uint32_t first_id) {
    bridge::BridgeOptions o;
    auto next = std::make_shared<std::atomic<uint32_t>>(first_id);
    o.id_allocator = [next] { return next->fetch_add(1u); };
    o.share_bind_groups = true;
    o.dynamic_uniform_offsets = true;
    o.root_constant_ring_bytes = 1u << 20;
    return o;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg, d3d::DescriptorHeapType type, uint32_t n,
                               bool visible) {
    d3d::DescriptorHeapDesc desc{};
    desc.type = type;
    desc.num_descriptors = n;
    desc.flags = visible ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok);
    return heap;
}

GpuBindGroupLayoutEntry make_layout_entry(uint32_t binding, uint32_t vis, GpuBindingLayoutType type,
                                          uint8_t binding_type, uint8_t flags = 0, uint64_t min_size = 0) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = vis;
    e.type = static_cast<uint8_t>(type);
    e.binding_type = binding_type;
    e.flags = flags;
    e.min_binding_size = min_size;
    return e;
}

d3d::ShaderBinding make_join(uint32_t binding, d3d::DescriptorRangeType cls, uint32_t reg,
                             bool root_constants = false) {
    d3d::ShaderBinding b{};
    b.binding = binding;
    b.register_class = cls;
    b.shader_register = reg;
    b.root_constants = root_constants;
    return b;
}

pso::D3D12GraphicsPsoDesc make_gfx_pso_desc(uint64_t vs, uint64_t ps) {
    static const pso::D3D12InputElementDesc kElems[] = {
        {"POSITION", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 0, pso::D3D12InputClassification::PerVertexData, 0},
    };
    pso::D3D12GraphicsPsoDesc d{};
    d.root_signature_id = 1;
    d.vs = vs;
    d.ps = ps;
    d.pInputElementDescs = kElems;
    d.NumInputElements = 1;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
    d.DSVFormat = pso::DxgiFormat::UNKNOWN;
    return d;
}

// ------------------------------------------------------------------------------------------------
// Test 1: LayoutHotMeta precomputation (0 dyn, mixed CBV+RC, >12 overflow fallback, binding flags).
// ------------------------------------------------------------------------------------------------
void test_layout_hot_meta_classification_and_overflow() {
    constexpr uint32_t kVis = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment | GpuShaderStageBits::Compute;
    constexpr uint8_t kUniform = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
    constexpr uint8_t kRoBuf = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
    constexpr uint8_t kRwBuf = static_cast<uint8_t>(GpuBufferBindingType::Storage);
    constexpr uint8_t kDyn = GpuBindGroupLayoutEntryFlags::HasDynamicOffset;

    // Empty layout.
    {
        const hot::LayoutHotMeta m = hot::LayoutHotMeta::build({}, {});
        CHECK(!m.has_dynamic_offsets() && !m.dyn_overflow());
        CHECK(!m.has_srv_textures() && !m.has_storage_buffers() && !m.has_writable_storage_textures());
    }

    // Pure sampler + static uniform group: all hot-path flags false.
    {
        const std::array<GpuBindGroupLayoutEntry, 2> entries = {
            make_layout_entry(0, kVis, GpuBindingLayoutType::Buffer, kUniform),
            make_layout_entry(1, kVis, GpuBindingLayoutType::Sampler, 0),
        };
        const std::array<d3d::ShaderBinding, 2> joins = {
            make_join(0, d3d::DescriptorRangeType::Cbv, 0),
            make_join(1, d3d::DescriptorRangeType::Sampler, 0),
        };
        const hot::LayoutHotMeta m = hot::LayoutHotMeta::build(entries, joins);
        CHECK(!m.has_dynamic_offsets());
        CHECK(!m.has_srv_textures());
        CHECK(!m.has_storage_buffers() && !m.has_rw_storage_buffers() && !m.has_ro_storage_buffers());
        CHECK(!m.has_writable_storage_textures());
    }

    // Mixed layout with RC + dynamic CBV + SRV texture + RO/RW storage buffers + writable storage texture.
    {
        const std::array<GpuBindGroupLayoutEntry, 6> entries = {
            make_layout_entry(0, kVis, GpuBindingLayoutType::Texture, 0),
            make_layout_entry(1, kVis, GpuBindingLayoutType::Buffer, kUniform, kDyn),
            make_layout_entry(2, kVis, GpuBindingLayoutType::Buffer, kRoBuf),
            make_layout_entry(3, kVis, GpuBindingLayoutType::Buffer, kUniform, kDyn),
            make_layout_entry(4, kVis, GpuBindingLayoutType::Buffer, kRwBuf),
            make_layout_entry(5, kVis, GpuBindingLayoutType::StorageTexture,
                              static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly)),
        };
        const std::array<d3d::ShaderBinding, 6> joins = {
            make_join(0, d3d::DescriptorRangeType::Srv, 0),
            make_join(1, d3d::DescriptorRangeType::Cbv, 0, true),
            make_join(2, d3d::DescriptorRangeType::Srv, 1),
            make_join(3, d3d::DescriptorRangeType::Cbv, 1),
            make_join(4, d3d::DescriptorRangeType::Uav, 0),
            make_join(5, d3d::DescriptorRangeType::Uav, 1),
        };
        const hot::LayoutHotMeta m = hot::LayoutHotMeta::build(entries, joins);
        CHECK(m.has_dynamic_offsets() && !m.dyn_overflow());
        CHECK(m.dyn_count == 2u && m.dyn_indices[0] == 1u && m.dyn_indices[1] == 3u);
        CHECK(m.has_srv_textures());
        CHECK(m.has_storage_buffers() && m.has_rw_storage_buffers() && m.has_ro_storage_buffers());
        CHECK(m.has_writable_storage_textures());

        // Verify collect_dynamic_offsets gathers RC + CBV in exact layout order.
        d3d::CachedBindGroup cached{};
        cached.entries.resize(6);
        cached.entries[1].kind = d3d::BindResourceKind::RootConstants;
        cached.entries[1].root_parameter_index = 2u;
        cached.entries[1].root_constants_dword_offset = 4u;
        cached.entries[3].kind = d3d::BindResourceKind::Buffer;
        cached.dynamic_offsets = {0u, 768u};
        std::array<uint32_t, 8> stack_off{};
        uint32_t off_count = 0;
        std::vector<uint32_t> heap_off;
        const bool any = hot::collect_dynamic_offsets(
            m, entries, cached,
            [](uint32_t param, uint32_t dword_off) { return param * 1024u + dword_off * 64u; },
            &stack_off, &off_count, &heap_off);
        CHECK(any && off_count == 2u && heap_off.empty());
        CHECK(stack_off[0] == 2u * 1024u + 4u * 64u);
        CHECK(stack_off[1] == 768u);
    }

    // Overflow fallback: 15 dynamic entries (> kInlineDynSlots == 12) interleaved with static entries.
    {
        std::vector<GpuBindGroupLayoutEntry> entries;
        std::vector<d3d::ShaderBinding> joins;
        d3d::CachedBindGroup cached{};
        uint32_t dyn_idx = 0;
        for (uint32_t i = 0; i < 30; ++i) {
            const bool is_dyn = (i % 2u) == 0u;
            entries.push_back(make_layout_entry(i, kVis, GpuBindingLayoutType::Buffer, kUniform, is_dyn ? kDyn : 0u));
            joins.push_back(make_join(i, d3d::DescriptorRangeType::Cbv, i, is_dyn && (dyn_idx % 3u == 0u)));
            d3d::BindGroupEntry ce{};
            if (is_dyn && (dyn_idx % 3u == 0u)) {
                ce.kind = d3d::BindResourceKind::RootConstants;
                ce.root_parameter_index = dyn_idx;
                cached.dynamic_offsets.push_back(0u);
            } else {
                ce.kind = d3d::BindResourceKind::Buffer;
                if (is_dyn) cached.dynamic_offsets.push_back(256u * (dyn_idx + 1u));
            }
            cached.entries.push_back(ce);
            if (is_dyn) ++dyn_idx;
        }
        const hot::LayoutHotMeta m = hot::LayoutHotMeta::build(entries, joins);
        CHECK(m.has_dynamic_offsets() && m.dyn_overflow() && m.dyn_count == hot::LayoutHotMeta::kInlineDynSlots);

        std::array<uint32_t, 8> stack_off{};
        uint32_t off_count = 0;
        std::vector<uint32_t> heap_off;
        const bool any = hot::collect_dynamic_offsets(
            m, entries, cached,
            [](uint32_t param, uint32_t) { return 512u + param * 256u; },
            &stack_off, &off_count, &heap_off);
        CHECK(any && off_count == 15u && heap_off.size() == 15u);
        for (uint32_t d = 0; d < 15u; ++d) {
            const uint32_t expected = (d % 3u == 0u) ? (512u + d * 256u) : (256u * (d + 1u));
            CHECK(heap_off[d] == expected);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Test 2: ClHotState epoch tracking, bg dedup, redirects_gen, IA dedup, and bounded cap.
// ------------------------------------------------------------------------------------------------
void test_cl_hot_state_invariants() {
    hot::ClHotState hs{};

    // Recorded-resource epoch sync.
    CHECK(hs.sync_and_should_note_single(0u, /*was_empty=*/true, /*inserted=*/true));
    CHECK(!hs.sync_and_should_note_single(0u, /*was_empty=*/false, /*inserted=*/false));
    CHECK(hs.sync_and_should_note_single(0u, /*was_empty=*/false, /*inserted=*/true));
    // Epoch advances while recorded_resources_ is non-empty -> must forward even non-inserted IDs.
    CHECK(hs.sync_and_should_note_single(1u, /*was_empty=*/false, /*inserted=*/false));
    CHECK(hs.sync_batch_forward_all(1u, /*was_empty=*/false));
    // After Reset / clear_recorded_resources, clean fast path resumes.
    hs.on_clear_recorded();
    CHECK(!hs.sync_batch_forward_all(1u, /*was_empty=*/true));
    CHECK(!hs.sync_and_should_note_single(1u, /*was_empty=*/false, /*inserted=*/false));

    // BG dedup: hit, alternating hit, key mismatch, forget, redirects_gen, epoch advance.
    CHECK(!hs.is_bg_noted(10u, 0u, 1u));
    hs.mark_bg_noted(10u, 0u, 1u);
    CHECK(hs.is_bg_noted(10u, 0u, 1u));
    hs.mark_bg_noted(20u, 0xABCDu, 1u);
    CHECK(hs.is_bg_noted(20u, 0xABCDu, 1u));
    CHECK(!hs.is_bg_noted(20u, 0x9999u, 1u));
    CHECK(hs.is_bg_noted(10u, 0u, 1u));  // alternating lookup hits map
    hs.forget_bg(10u);
    CHECK(!hs.is_bg_noted(10u, 0u, 1u));
    CHECK(hs.is_bg_noted(20u, 0xABCDu, 1u));
    hs.note_redirects_changed();
    CHECK(!hs.is_bg_noted(20u, 0xABCDu, 1u));
    hs.mark_bg_noted(20u, 0xABCDu, 1u);
    CHECK(hs.is_bg_noted(20u, 0xABCDu, 1u));
    CHECK(!hs.is_bg_noted(20u, 0xABCDu, 2u));  // flush epoch advanced

    // Bounded size cap.
    for (uint32_t id = 1; id <= hot::ClHotState::kMaxRecordedBgDedup + 50u; ++id) {
        hs.mark_bg_noted(id, 0u, 2u);
    }
    CHECK(hs.recorded_bgs.size() == hot::ClHotState::kMaxRecordedBgDedup);

    // IA dedup.
    const std::array<uint32_t, 2> ia_a = {101u, 202u};
    const std::array<uint32_t, 2> ia_b = {101u, 203u};
    CHECK(!hs.check_and_mark_ia(ia_a, 2u));
    CHECK(hs.check_and_mark_ia(ia_a, 2u));
    CHECK(!hs.check_and_mark_ia(ia_b, 2u));
    CHECK(hs.check_and_mark_ia(ia_b, 2u));
    CHECK(!hs.check_and_mark_ia(ia_b, 3u));  // flush epoch advanced
    hs.reset_recording();
    CHECK(hs.recorded_bgs.empty());
    CHECK(!hs.check_and_mark_ia(ia_b, 3u));
}

// ------------------------------------------------------------------------------------------------
// Test 3: Repeated draws with same bind_group_id + changing dynamic CBV offsets skip redundant
//         global retire_mutex_ updates within a frame, and re-register after flush_deferred_destroys.
// ------------------------------------------------------------------------------------------------
void test_repeated_draws_lock_skip_and_present_epoch_reregistration() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice dev(heaps, make_options(2000), &states);

    constexpr uint32_t kRt = 100, kVb = 200, kIb = 201, kCb = 300;
    constexpr uint64_t kVs = 0xA101ull, kPs = 0xA102ull, kCbVa = 0x500000ull;
    dev.register_texture(kRt, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_buffer(kCb, kCbVa, 131072);
    dev.register_buffer(kVb, 0x600000ull, 4096);
    dev.register_buffer(kIb, 0x610000ull, 4096);
    dev.register_shader_module(kVs, 1);
    dev.register_shader_module(kPs, 2);

    d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 1, false);
    CHECK(heaps.create_render_target_view(kRt, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::Cbv;
    rsd.parameters.push_back(rp);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pl{};
    bridge::GroupLayoutDesc g{};
    g.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Vertex, GpuBindingLayoutType::Buffer,
                                            static_cast<uint8_t>(GpuBufferBindingType::Uniform), 0, 256),
                          make_join(0, d3d::DescriptorRangeType::Cbv, 0)});
    pl.groups.push_back(g);
    dev.register_pipeline_layout(kVs, kPs, pl);
    auto gpso = dev.create_graphics_pipeline_state(make_gfx_pso_desc(kVs, kPs), &rs);
    CHECK(gpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    CHECK(list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const gpu::d3d12_xs::D3D12VertexBufferView vb{kVb, 0, 36, 12};
    const gpu::d3d12_xs::D3D12IndexBufferView ib{kIb, 0, 64, GpuIndexFormat::Uint16};
    list.IASetVertexBuffers(0, 1, &vb);
    list.IASetIndexBuffer(&ib);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);

    // Draw 0: creates bind group and notes kCb, kVb, kIb, bg_id.
    CHECK(list.SetGraphicsRootConstantBufferView(0, kCbVa) == d3d::Status::Ok);
    list.DrawIndexedInstanced(3, 1, 0, 0, 0);

    uint32_t bg_id = 0;
    for (const Packet& pk : decode(enc)) {
        if (pk.opcode == GpuOpcode::CreateBindGroup2) bg_id = pod<GpuCreateBindGroup2Payload>(pk).id;
    }
    CHECK(bg_id != 0u);
    CHECK(dev.is_resource_used_in_frame(bg_id));
    CHECK(dev.is_resource_used_in_frame(kCb));
    CHECK(dev.is_resource_used_in_frame(kVb));
    CHECK(dev.is_resource_used_in_frame(kIb));

    // Record ticks after Draw 0; 25 more draws advancing dynamic CBV offset must NOT touch retire_mutex_ again!
    const uint64_t cb_tick_0 = dev.resource_last_use_tick(kCb);
    const uint64_t vb_tick_0 = dev.resource_last_use_tick(kVb);
    const uint64_t ib_tick_0 = dev.resource_last_use_tick(kIb);
    const uint64_t bg_tick_0 = dev.resource_last_use_tick(bg_id);
    for (uint32_t i = 1; i <= 25; ++i) {
        CHECK(list.SetGraphicsRootConstantBufferView(0, kCbVa + uint64_t{i} * 256u) == d3d::Status::Ok);
        list.DrawIndexedInstanced(3, 1, 0, 0, 0);
    }
    CHECK(dev.resource_last_use_tick(kCb) == cb_tick_0);
    CHECK(dev.resource_last_use_tick(kVb) == vb_tick_0);
    CHECK(dev.resource_last_use_tick(kIb) == ib_tick_0);
    CHECK(dev.resource_last_use_tick(bg_id) == bg_tick_0);
    CHECK(list.stats().bind_groups_created == 1u);
    CHECK(list.stats().bind_groups_shared == 25u);

    // Flush clears frame_used_resources_ and advances frame_flush_epoch().
    const uint64_t epoch_before = dev.frame_flush_epoch();
    gpu::CommandEncoder flush_enc;
    dev.flush_deferred_destroys(flush_enc);
    CHECK(dev.frame_flush_epoch() == epoch_before + 1u);
    CHECK(!dev.is_resource_used_in_frame(bg_id));
    CHECK(!dev.is_resource_used_in_frame(kCb));
    CHECK(!dev.is_resource_used_in_frame(kVb));
    CHECK(!dev.is_resource_used_in_frame(kIb));

    // Draw again on the SAME open list hitting the cached bind group and same VB/IB:
    // MUST re-register all resources into the new frame window!
    list.DrawIndexedInstanced(3, 1, 0, 0, 0);
    CHECK(dev.is_resource_used_in_frame(bg_id));
    CHECK(dev.is_resource_used_in_frame(kCb));
    CHECK(dev.is_resource_used_in_frame(kVb));
    CHECK(dev.is_resource_used_in_frame(kIb));
    CHECK(dev.resource_last_use_tick(kCb) > cb_tick_0);
    CHECK(dev.resource_last_use_tick(kVb) > vb_tick_0);
    CHECK(dev.resource_last_use_tick(bg_id) > bg_tick_0);

    // Next draw in the SAME new epoch re-uses the bg_id cache hit and skips retire_mutex_ again.
    const uint64_t cb_tick_1 = dev.resource_last_use_tick(kCb);
    const uint64_t vb_tick_1 = dev.resource_last_use_tick(kVb);
    list.DrawIndexedInstanced(3, 1, 0, 0, 0);
    CHECK(dev.resource_last_use_tick(kCb) == cb_tick_1);
    CHECK(dev.resource_last_use_tick(kVb) == vb_tick_1);

    // Frame 2 after Reset(): all 26 draws hit BindGroupCache (0 new CreateBindGroup2), exact dynamic offsets!
    list.Close();
    list.mark_submitted();
    enc.clear();
    list.Reset(gpso.get());
    CHECK(list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    list.IASetVertexBuffers(0, 1, &vb);
    list.IASetIndexBuffer(&ib);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);
    const uint64_t created_before_f2 = list.stats().bind_groups_created;
    for (uint32_t i = 0; i <= 25; ++i) {
        CHECK(list.SetGraphicsRootConstantBufferView(0, kCbVa + uint64_t{i} * 256u) == d3d::Status::Ok);
        list.DrawIndexedInstanced(3, 1, 0, 0, 0);
    }
    list.Close();
    CHECK(list.stats().bind_groups_created == created_before_f2);
    uint32_t set_count = 0;
    for (const Packet& pk : decode(enc)) {
        if (pk.opcode == GpuOpcode::SetBindGroup2) {
            const auto hdr = pod<GpuSetBindGroup2Payload>(pk);
            CHECK(hdr.bind_group_id == bg_id && hdr.dynamic_offset_count == 1u);
            CHECK(pod<uint32_t>(pk, sizeof(hdr)) == set_count * 256u);
            ++set_count;
        }
    }
    CHECK(set_count == 26u);
}

// ------------------------------------------------------------------------------------------------
// Test 4: Relocation home writebacks, SRV texture sync generation changes, and compute written
//         storage textures are all preserved across unchanged bind-group fast paths.
// ------------------------------------------------------------------------------------------------
void test_home_writebacks_texture_sync_and_written_textures_preserved() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    constexpr uint32_t kRt = 100, kHomeBuf = 301, kRealBuf = 302, kSrvTex = 401, kUavTex = 402;
    constexpr uint64_t kVs = 0xC101ull, kPs = 0xC102ull, kCs = 0xC201ull;
    constexpr uint64_t kHomeVa = 0x800000ull, kRealVa = 0x900000ull;

    uint32_t sync_calls = 0;
    uint64_t tex_gen = 1;
    bridge::BridgeOptions opts = make_options(5000);
    opts.relocation_home = [](uint32_t id) { return id == kHomeBuf; };
    opts.storage_home_range = [](uint32_t id, uint64_t, uint64_t* va, uint64_t* size) {
        if (id != kHomeBuf) return false;
        *va = kRealVa;
        *size = 256u;
        return true;
    };
    opts.sync_texture_memory = [&sync_calls](uint32_t, gpu::CommandEncoder&) {
        ++sync_calls;
        return true;
    };
    opts.texture_sync_generation = [&tex_gen](uint32_t) { return tex_gen; };

    bridge::StateBridgeDevice dev(heaps, opts, &states);
    dev.register_texture(kRt, {pso::DxgiFormat::B8G8R8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_texture(kSrvTex, {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_texture(kUavTex, {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_buffer(kHomeBuf, kHomeVa, 256u);
    dev.register_buffer(kRealBuf, kRealVa, 256u);
    dev.register_shader_module(kVs, 11);
    dev.register_shader_module(kPs, 12);
    dev.register_shader_module(kCs, 13);

    d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 1, false);
    d3d::DescriptorHeap* srv_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 4, true);
    CHECK(heaps.create_render_target_view(kRt, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_shader_resource_view(kSrvTex, nullptr, srv_heap->cpu_handle(0)) == d3d::Status::Ok);
    CHECK(heaps.create_unordered_access_view(kUavTex, 0u, nullptr, srv_heap->cpu_handle(1)) == d3d::Status::Ok);

    // Graphics RS + PSO: root UAV (home buffer) + SRV texture table.
    d3d::RootSignatureDesc gfx_rsd{};
    {
        d3d::RootParameterDesc uav{};
        uav.parameter_type = d3d::RootParameterType::Uav;
        uav.shader_register = 0;
        gfx_rsd.parameters.push_back(uav);
        d3d::RootParameterDesc tbl{};
        tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc rng{};
        rng.range_type = d3d::DescriptorRangeType::Srv;
        rng.num_descriptors = 1;
        tbl.ranges.push_back(rng);
        gfx_rsd.parameters.push_back(tbl);
    }
    d3d::RootSignature gfx_rs;
    CHECK(d3d::RootSignature::build(gfx_rsd, &gfx_rs).ok());

    bridge::PipelineLayoutDesc gfx_pl{};
    bridge::GroupLayoutDesc g0{};
    g0.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Buffer,
                                             static_cast<uint8_t>(GpuBufferBindingType::Storage)),
                           make_join(0, d3d::DescriptorRangeType::Uav, 0)});
    g0.bindings.push_back({make_layout_entry(1, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Texture, 0),
                           make_join(1, d3d::DescriptorRangeType::Srv, 0)});
    gfx_pl.groups.push_back(g0);
    dev.register_pipeline_layout(kVs, kPs, gfx_pl);
    auto gpso = dev.create_graphics_pipeline_state(make_gfx_pso_desc(kVs, kPs), &gfx_rs);
    CHECK(gpso != nullptr);

    // Compute RS + PSO: UAV storage texture (no SRV textures!).
    d3d::RootSignatureDesc cs_rsd{};
    {
        d3d::RootParameterDesc tbl{};
        tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc rng{};
        rng.range_type = d3d::DescriptorRangeType::Uav;
        rng.num_descriptors = 1;
        tbl.ranges.push_back(rng);
        cs_rsd.parameters.push_back(tbl);
    }
    d3d::RootSignature cs_rs;
    CHECK(d3d::RootSignature::build(cs_rsd, &cs_rs).ok());

    bridge::PipelineLayoutDesc cs_pl{};
    bridge::GroupLayoutDesc cg{};
    cg.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Compute, GpuBindingLayoutType::StorageTexture,
                                             static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly)),
                           make_join(0, d3d::DescriptorRangeType::Uav, 0)});
    cs_pl.groups.push_back(cg);
    dev.register_pipeline_layout(kCs, 0, cs_pl);
    auto cpso = dev.create_compute_pipeline_state({1, kCs}, &cs_rs);
    CHECK(cpso != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    d3d::DescriptorHeap* vis_heaps[] = {srv_heap};
    CHECK(list.SetDescriptorHeaps(1, vis_heaps) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootSignature(&gfx_rs) == d3d::Status::Ok);
    list.SetPipelineState(gpso.get());
    list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    list.OMSetRenderTargets(1, &rtv0, false, nullptr);
    CHECK(list.SetGraphicsRootUnorderedAccessView(0, kHomeVa) == d3d::Status::Ok);
    CHECK(list.SetGraphicsRootDescriptorTable(1, srv_heap->gpu_handle(0)) == d3d::Status::Ok);

    // Draw 1: copies home in, syncs SRV texture (sync_calls == 1).
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 1u);
    // Draw 2 (same bg_id in same pass, same tex_gen): deduped sync, home writeback preserved.
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 1u);
    // Bump texture generation -> Draw 3 MUST re-sync even though bg_id is unchanged!
    ++tex_gen;
    list.DrawInstanced(3, 1, 0, 0);
    CHECK(sync_calls == 2u);

    // Switching to compute ends render pass and MUST flush the graphics relocation home writeback!
    CHECK(list.SetComputeRootSignature(&cs_rs) == d3d::Status::Ok);
    list.SetComputePipelineState(cpso.get());
    CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(1)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    CHECK(list.stats().home_writebacks >= 1u);
    CHECK(sync_calls == 2u);  // compute layout has no SRV textures -> sync_bound_textures skipped!
    std::vector<bridge::CommandListBridge::WrittenTexture> w1;
    list.take_written_textures(&w1);
    CHECK(w1.size() == 1u && w1[0].resource_id == kUavTex);

    // Second compute dispatch with the EXACT SAME bg_id (same_meta hit): b.written MUST remain intact!
    list.Dispatch(1, 1, 1);
    std::vector<bridge::CommandListBridge::WrittenTexture> w2;
    list.take_written_textures(&w2);
    CHECK(w2.size() == 1u && w2[0].resource_id == kUavTex);
    list.Close();
}

void test_atomic_ring_cursor_multithreaded() {
    // 1. Single-threaded exact wrap & reset semantics.
    bridge::AtomicRingCursor cursor;
    CHECK(cursor.cursor() == 0u && cursor.lap() == 0u);
    const auto a0 = cursor.allocate(256u, 1024u);
    CHECK(a0.offset == 0u && a0.lap == 0u && !a0.wrapped);
    const auto a1 = cursor.allocate(512u, 1024u);
    CHECK(a1.offset == 256u && a1.lap == 0u && !a1.wrapped);
    const auto a2 = cursor.allocate(256u, 1024u);
    CHECK(a2.offset == 768u && a2.lap == 0u && !a2.wrapped);
    const auto a3 = cursor.allocate(256u, 1024u);
    CHECK(a3.offset == 0u && a3.lap == 1u && a3.wrapped);
    cursor.reset();
    CHECK(cursor.cursor() == 0u && cursor.lap() == 0u);

    // 2. 4-thread concurrent stress: 16,000 allocations across a 4096-byte ring (16 slots/lap = 1000 laps).
    constexpr int kThreads = 4;
    constexpr int kPerThread = 4000;
    constexpr uint32_t kStride = 256u;
    constexpr uint32_t kRingBytes = 4096u;
    std::vector<std::vector<bridge::AtomicRingCursor::Allocation>> results(kThreads);
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        results[t].reserve(kPerThread);
        workers.emplace_back([&, t]() {
            for (int i = 0; i < kPerThread; ++i) {
                results[t].push_back(cursor.allocate(kStride, kRingBytes));
            }
        });
    }
    for (auto& w : workers) w.join();

    std::unordered_set<uint64_t> seen;
    seen.reserve(static_cast<size_t>(kThreads) * kPerThread);
    uint64_t wrapped_count = 0;
    uint64_t max_lap = 0;
    for (int t = 0; t < kThreads; ++t) {
        for (const auto& a : results[t]) {
            CHECK((a.offset % kStride) == 0u);
            CHECK(a.offset + kStride <= kRingBytes);
            const bool expected_wrap = (a.offset == 0u && a.lap > 0u);
            CHECK(a.wrapped == expected_wrap);
            if (a.wrapped) ++wrapped_count;
            if (a.lap > max_lap) max_lap = a.lap;
            const uint64_t key = (a.lap << 32) | a.offset;
            CHECK(seen.insert(key).second);
        }
    }
    const size_t total = static_cast<size_t>(kThreads) * kPerThread;
    CHECK(seen.size() == total);
    CHECK(max_lap == (total / (kRingBytes / kStride)) - 1u);
    CHECK(wrapped_count == max_lap);
}

void test_runtime_group3_cache_and_mru_multithreaded() {
    // 1. Single-threaded hit/miss, publish race, LRU eviction epoch bump, erase_if & clear invalidation.
    bridge::RuntimeGroup3Cache cache(/*max_entries=*/2u);
    bridge::RuntimeGroup3MruSlot mru;
    auto make_key = [](uint32_t layout, uint32_t ro_buf, uint64_t off) {
        bridge::RuntimeGroup3BindGroupKey k{};
        k.layout_id = layout;
        k.ro_buffer_id = ro_buf;
        k.ro_byte_offset = off;
        k.ro_byte_size = 256u;
        return k;
    };
    const auto k1 = make_key(10, 100, 0);
    const auto k2 = make_key(10, 100, 256);
    const auto k3 = make_key(10, 200, 0);

    CHECK(cache.find_and_touch(k1).id == 0u);
    std::vector<uint32_t> evicted;
    const auto p1 = cache.publish_or_get(k1, 501u, &evicted);
    CHECK(p1.inserted && p1.id == 501u && evicted.empty());
    mru.store(k1, p1.id, p1.epoch);
    CHECK(mru.lookup(cache.epoch(), k1) == 501u);

    // Concurrent publish race on k1 returns winning id 501 with inserted=false.
    const auto p1_dup = cache.publish_or_get(k1, 999u, &evicted);
    CHECK(!p1_dup.inserted && p1_dup.id == 501u && evicted.empty());

    // Insert k2 (no eviction yet -> epoch unchanged, k1 MRU still valid).
    const uint64_t ep_before = cache.epoch();
    const auto p2 = cache.publish_or_get(k2, 502u, &evicted);
    CHECK(p2.inserted && p2.id == 502u && evicted.empty());
    CHECK(cache.epoch() == ep_before);
    CHECK(mru.lookup(cache.epoch(), k1) == 501u);

    // Insert k3 -> evicts LRU victim k1, bumps epoch -> k1 MRU automatically invalidates!
    const auto p3 = cache.publish_or_get(k3, 503u, &evicted);
    CHECK(p3.inserted && p3.id == 503u && evicted.size() == 1u && evicted[0] == 501u);
    CHECK(cache.epoch() == ep_before + 1u);
    CHECK(mru.lookup(cache.epoch(), k1) == 0u);
    mru.store(k3, p3.id, p3.epoch);
    CHECK(mru.lookup(cache.epoch(), k3) == 503u);

    // erase_if removes k3 (ro_buffer_id == 200) and bumps epoch -> MRU invalidates!
    std::vector<uint32_t> stale;
    const size_t removed = cache.erase_if(
        [](const bridge::RuntimeGroup3BindGroupKey& k) { return k.ro_buffer_id == 200u; }, &stale);
    CHECK(removed == 1u && stale.size() == 1u && stale[0] == 503u);
    CHECK(mru.lookup(cache.epoch(), k3) == 0u);

    // clear() bumps epoch and drains remaining entry k2.
    stale.clear();
    mru.store(k2, 502u, cache.epoch());
    CHECK(mru.lookup(cache.epoch(), k2) == 502u);
    cache.clear(&stale);
    CHECK(stale.size() == 1u && stale[0] == 502u && cache.size() == 0u);
    CHECK(mru.lookup(cache.epoch(), k2) == 0u);

    // 2. 4-thread concurrent stress with MRU + concurrent publish + periodic erase_if.
    bridge::RuntimeGroup3Cache mt_cache(/*max_entries=*/32u);
    std::atomic<uint32_t> next_id{1000u};
    std::atomic<bool> stop_retirer{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            bridge::RuntimeGroup3MruSlot local_mru;
            for (int iter = 0; iter < 1500; ++iter) {
                const uint32_t slot = static_cast<uint32_t>((iter / 4 + t) % 24);
                const auto key = make_key(1u, 100u + (slot % 4u), uint64_t{slot} * 256u);
                uint32_t id = local_mru.lookup(mt_cache.epoch(), key);
                if (id == 0u) {
                    if (const auto hit = mt_cache.find_and_touch(key); hit.id != 0u) {
                        id = hit.id;
                        local_mru.store(key, hit.id, hit.epoch);
                    } else {
                        std::vector<uint32_t> ev;
                        const uint32_t cand = next_id.fetch_add(1u, std::memory_order_relaxed);
                        const auto pub = mt_cache.publish_or_get(key, cand, &ev);
                        id = pub.id;
                        local_mru.store(key, pub.id, pub.epoch);
                    }
                }
                CHECK(id >= 1000u);
            }
        });
    }
    std::thread retirer([&]() {
        uint32_t round = 0;
        while (!stop_retirer.load(std::memory_order_acquire)) {
            const uint32_t victim_buf = 100u + (round++ % 4u);
            std::vector<uint32_t> dropped;
            mt_cache.erase_if(
                [victim_buf](const bridge::RuntimeGroup3BindGroupKey& k) { return k.ro_buffer_id == victim_buf; },
                &dropped);
            std::this_thread::yield();
        }
    });
    for (auto& th : threads) th.join();
    stop_retirer.store(true, std::memory_order_release);
    retirer.join();
    CHECK(mt_cache.size() <= 32u);
}

void test_device_multithread_root_constants_recording() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    d3d::DescriptorHeap* rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 4, false);
    constexpr uint32_t kRtv = 100, kVb = 200;
    constexpr uint32_t kVsMod = 1, kPsMod = 2;
    constexpr uint64_t kVsId = 0x7001, kPsId = 0x7002;

    std::mutex defer_mu;
    std::atomic<uint32_t> deferred_objects{0};
    bridge::BridgeOptions opts = make_options(500);
    opts.root_constant_ring_bytes = 2048u;  // small ring to force frequent wraps across threads
    opts.defer_device_object = [&](uint32_t, const gpu::CommandEncoder&) {
        std::lock_guard lock(defer_mu);
        deferred_objects.fetch_add(1u, std::memory_order_relaxed);
    };
    bridge::StateBridgeDevice dev(heaps, opts, &states);
    dev.register_texture(kRtv, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
    dev.register_buffer(kVb, 0x600000ull, 4096);
    dev.register_shader_module(kVsId, kVsMod);
    dev.register_shader_module(kPsId, kPsMod);
    CHECK(heaps.create_render_target_view(kRtv, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::Constants32Bit;
    rp.shader_register = 0;
    rp.num_32bit_values = 4;
    rsd.parameters.push_back(rp);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pld{};
    bridge::GroupLayoutDesc g{};
    g.bindings.push_back({make_layout_entry(0, GpuShaderStageBits::Vertex, GpuBindingLayoutType::Buffer,
                                            static_cast<uint8_t>(GpuBufferBindingType::Uniform),
                                            GpuBindGroupLayoutEntryFlags::HasDynamicOffset, 16),
                          make_join(0, d3d::DescriptorRangeType::Cbv, 0, true)});
    pld.groups.push_back(g);
    dev.register_pipeline_layout(kVsId, kPsId, pld);
    auto gpso = dev.create_graphics_pipeline_state(make_gfx_pso_desc(kVsId, kPsId), &rs);
    CHECK(gpso != nullptr);

    const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
    const gpu::d3d12_xs::D3D12VertexBufferView vb{kVb, 0, 36, 12};

    constexpr int kThreads = 4;
    constexpr int kDrawsPerThread = 64;
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            gpu::CommandEncoder enc;
            bridge::CommandListBridge list(dev, enc);
            list.Reset(gpso.get());
            CHECK(list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
            list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
            list.IASetVertexBuffers(0, 1, &vb);
            list.OMSetRenderTargets(1, &rtv0, false, nullptr);
            for (int d = 0; d < kDrawsPerThread; ++d) {
                const uint32_t vals[4] = {static_cast<uint32_t>(t), static_cast<uint32_t>(d), 0x1234u, 0x5678u};
                CHECK(list.SetGraphicsRoot32BitConstants(0, 4, vals, 0) == d3d::Status::Ok);
                list.DrawInstanced(3, 1, 0, 0);
            }
            list.Close();
            CHECK(list.stats().draws == static_cast<uint64_t>(kDrawsPerThread));
            CHECK(!list.ring_laps().empty());
            CHECK(list.ring_laps().hi >= list.ring_laps().lo);
            list.mark_submitted();
        });
    }
    for (auto& w : workers) w.join();
    CHECK(deferred_objects.load(std::memory_order_relaxed) >= 1u);
}

}  // namespace

int main() {
    test_layout_hot_meta_classification_and_overflow();
    test_cl_hot_state_invariants();
    test_repeated_draws_lock_skip_and_present_epoch_reregistration();
    test_home_writebacks_texture_sync_and_written_textures_preserved();
    test_atomic_ring_cursor_multithreaded();
    test_runtime_group3_cache_and_mru_multithreaded();
    test_device_multithread_root_constants_recording();
    const int failures = g_failures.load(std::memory_order_relaxed);
    if (failures != 0) {
        std::fprintf(stderr, "test_bind_group_hot_meta: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_bind_group_hot_meta: all checks passed\n");
    return 0;
}

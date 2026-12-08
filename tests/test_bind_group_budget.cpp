#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <unordered_set>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/bind_group_budget.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"
#include "guest/com_bridge.h"
#include "os/vmem.h"

namespace {

std::atomic<int> g_failures{0};

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_bind_group_budget.cpp:%d]: %s\n", line, expr);
        g_failures.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace pso = playgta6::gpu::pso;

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
    if (p.payload.size() >= offset + sizeof(T)) {
        std::memcpy(&v, p.payload.data() + offset, sizeof(T));
    }
    return v;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg, d3d::DescriptorHeapType type, uint32_t n,
                               bool visible) {
    d3d::DescriptorHeapDesc desc;
    desc.type = type;
    desc.num_descriptors = n;
    desc.flags = visible ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok);
    return heap;
}

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, uint32_t visibility, GpuBindingLayoutType type,
                                     uint8_t binding_type, uint8_t view_dimension = 0, uint8_t flags = 0) {
    GpuBindGroupLayoutEntry e{};
    e.binding = binding;
    e.visibility = visibility;
    e.type = static_cast<uint8_t>(type);
    e.binding_type = binding_type;
    e.view_dimension = view_dimension;
    e.flags = flags;
    return e;
}

d3d::ShaderBinding join(uint32_t binding, d3d::DescriptorRangeType cls, uint32_t reg, bool root_constants = false) {
    d3d::ShaderBinding b;
    b.binding = binding;
    b.register_class = cls;
    b.shader_register = reg;
    b.root_constants = root_constants;
    return b;
}

// Reusable multi-list fixture with many distinct textures in a shader-visible SRV heap so each
// descriptor-table slot yields a distinct GPU bind group.
struct BudgetScene {
    static constexpr uint32_t kSwapchain = 100;
    static constexpr uint32_t kVertexBuffer = 200;
    static constexpr uint32_t kTexBase = 500;
    static constexpr uint32_t kVsModule = 1;
    static constexpr uint32_t kFsModule = 2;
    static constexpr uint64_t kVs = 0xA101;
    static constexpr uint64_t kPs = 0xB202;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    std::atomic<uint32_t> deferred_creates{0};
    std::function<void(const gpu::CommandEncoder&)> on_defer;  // device-shared mode: runs in defer_device_object
    bridge::StateBridgeDevice device;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::DescriptorHeap* srv_heap = nullptr;
    d3d::RootSignature root_signature;
    std::unique_ptr<bridge::GraphicsPipelineState> pso;
    uint32_t num_textures = 0;

    static bridge::BridgeOptions make_options(size_t budget_limit, bool device_shared, BudgetScene* scene) {
        bridge::BridgeOptions o;
        auto next = std::make_shared<std::atomic<uint32_t>>(10000u);
        o.id_allocator = [next] { return next->fetch_add(1u, std::memory_order_relaxed); };
        o.share_bind_groups = true;
        o.max_live_bind_groups = budget_limit;
        if (device_shared) {
            o.defer_device_object = [scene](uint32_t, gpu::CommandEncoder& create) {
                scene->deferred_creates.fetch_add(1u, std::memory_order_relaxed);
                if (scene->on_defer) {
                    scene->on_defer(create);
                }
            };
        }
        return o;
    }

    BudgetScene(size_t budget_limit, uint32_t texture_count, bool device_shared)
        : device(heaps, make_options(budget_limit, device_shared, this), &states),
          num_textures(texture_count) {
        rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 2, false);
        srv_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, std::max(texture_count, 8u), true);

        device.register_texture(kSwapchain, {pso::DxgiFormat::B8G8R8A8_UNORM, 640, 360, 1, 1, 1,
                                             GpuTextureDimension::Dim2D, true});
        CHECK(heaps.create_render_target_view(kSwapchain, nullptr, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);

        for (uint32_t i = 0; i < texture_count; ++i) {
            const uint32_t tex_id = kTexBase + i;
            device.register_texture(tex_id, {pso::DxgiFormat::R8G8B8A8_UNORM, 64, 64, 1, 1, 1,
                                             GpuTextureDimension::Dim2D, false});
            d3d::ViewDesc srv;
            srv.format = 28;  // R8G8B8A8_UNORM
            srv.dimension = d3d::ViewDimension::Texture2D;
            srv.first_mip = 0;
            srv.mip_levels = 1;
            CHECK(heaps.create_shader_resource_view(tex_id, &srv, srv_heap->cpu_handle(i)) == d3d::Status::Ok);
        }

        device.register_shader_module(kVs, kVsModule);
        device.register_shader_module(kPs, kFsModule);

        d3d::RootSignatureDesc rs;
        d3d::RootParameterDesc table;
        table.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc srv_range;
        srv_range.range_type = d3d::DescriptorRangeType::Srv;
        srv_range.num_descriptors = 1;
        table.ranges.push_back(srv_range);
        rs.parameters.push_back(table);
        rs.static_samplers.push_back(d3d::StaticSamplerDesc{});
        CHECK(d3d::RootSignature::build(rs, &root_signature).ok());

        bridge::PipelineLayoutDesc layout;
        layout.content_id = 0x1122334455667788ull;
        bridge::GroupLayoutDesc group;
        group.content_id = 0x472f25790659490full;
        group.bindings.push_back({layout_entry(0, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Texture,
                                               static_cast<uint8_t>(GpuTextureSampleType::Float),
                                               static_cast<uint8_t>(GpuTextureViewDimension::Dim2D)),
                                  join(0, d3d::DescriptorRangeType::Srv, 0)});
        group.bindings.push_back({layout_entry(1, GpuShaderStageBits::Fragment, GpuBindingLayoutType::Sampler,
                                               static_cast<uint8_t>(GpuSamplerBindingType::Filtering)),
                                  join(1, d3d::DescriptorRangeType::Sampler, 0)});
        layout.groups.push_back(group);
        device.register_pipeline_layout(kVs, kPs, layout);

        static const pso::D3D12InputElementDesc elements[] = {
            {"POSITION", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 0, pso::D3D12InputClassification::PerVertexData, 0},
        };
        pso::D3D12GraphicsPsoDesc desc{};
        desc.root_signature_id = 7;
        desc.vs = kVs;
        desc.ps = kPs;
        desc.pInputElementDescs = elements;
        desc.NumInputElements = 1;
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
        pso = device.create_graphics_pipeline_state(desc, &root_signature);
        CHECK(pso->diagnostics() == 0);
    }

    void begin_list(bridge::CommandListBridge& list) {
        d3d::DescriptorHeap* visible[] = {srv_heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetGraphicsRootSignature(&root_signature) == d3d::Status::Ok);
        list.SetPipelineState(pso.get());
        const d3d::CpuDescriptorHandle rtv0 = rtv_heap->cpu_handle(0);
        list.OMSetRenderTargets(1, &rtv0, false, nullptr);
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        const gpu::d3d12_xs::D3D12VertexBufferView vb{kVertexBuffer, 0, 36, 12};
        list.IASetVertexBuffers(0, 1, &vb);
    }

    void draw_slot(bridge::CommandListBridge& list, uint32_t slot) {
        CHECK(list.SetGraphicsRootDescriptorTable(0, srv_heap->gpu_handle(slot)) == d3d::Status::Ok);
        list.DrawInstanced(3, 1, 0, 0);
    }
};

void test_env_value_parsing() {
    using namespace playgta6::gpu;
    CHECK(parse_bind_group_budget_value(nullptr, 16384) == 16384);
    CHECK(parse_bind_group_budget_value("", 16384) == 16384);
    CHECK(parse_bind_group_budget_value("0", 16384) == 0);
    CHECK(parse_bind_group_budget_value("4096", 16384) == 4096);
    CHECK(parse_bind_group_budget_value("-1", 16384) == 16384);
    CHECK(parse_bind_group_budget_value(" 128", 16384) == 16384);
    CHECK(parse_bind_group_budget_value("128abc", 16384) == 16384);
    CHECK(parse_bind_group_budget_value("not_a_number", 16384) == 16384);
    CHECK(parse_bind_group_budget_value("999999999999999999999999999999", 16384) == 16384);
}

void test_lru_and_pin_semantics() {
    using namespace playgta6::gpu;
    BindGroupBudget budget(4);
    CHECK(budget.limit() == 4);
    CHECK(budget.live() == 0);
    CHECK(!budget.over_limit());

    // Zero id is safely ignored.
    CHECK(!budget.track(0, 1));
    CHECK(!budget.pin(0));
    CHECK(!budget.unpin(0));
    CHECK(!budget.untrack(0));

    // Insert 1..6 (exceeds limit=4).
    for (uint32_t id = 1; id <= 6; ++id) {
        CHECK(budget.track(id, id));
    }
    CHECK(budget.live() == 6);
    CHECK(budget.over_limit());
    // Touch 1 (oldest) so 2 becomes oldest.
    CHECK(budget.touch(1));

    // Pin 2 twice (refcounted pin): 2 must be skipped during eviction!
    CHECK(budget.pin(2));
    CHECK(budget.pin(2));
    CHECK(budget.is_pinned(2));
    CHECK(budget.stats().pinned == 1);

    std::vector<BindGroupEvictCandidate> victims;
    CHECK(budget.collect_eviction_candidates(&victims) == 2);
    CHECK(victims.size() == 2);
    // Oldest unpinned are 3 then 4 (1 was touched to MRU, 2 is pinned).
    CHECK(victims[0].id == 3 && victims[0].owner_id == 3);
    CHECK(victims[1].id == 4 && victims[1].owner_id == 4);

    // Pop and untrack via evict_to_target.
    CHECK(budget.evict_to_target(&victims) == 2);
    CHECK(victims.size() == 2 && victims[0].id == 3 && victims[1].id == 4);
    CHECK(!budget.contains(3) && !budget.contains(4));
    CHECK(budget.live() == 4);
    CHECK(!budget.over_limit());
    CHECK(budget.stats().evicted == 2);
    CHECK(budget.stats().peak_live == 6);

    // First unpin on 2 keeps it pinned; second unpin moves it to MRU head of unpinned LRU.
    CHECK(budget.unpin(2));
    CHECK(budget.is_pinned(2));
    const uint32_t batch_ids[] = {2, 99999u, 0u};
    budget.unpin_batch(batch_ids);
    CHECK(!budget.is_pinned(2));
    CHECK(budget.stats().pinned == 0);

    // Pin every remaining live entry (1, 2, 5, 6), shrink limit to 1: zero victims selectable.
    for (uint32_t id : {1u, 2u, 5u, 6u}) {
        CHECK(budget.pin(id));
    }
    budget.set_limit(1);
    CHECK(budget.over_limit());
    CHECK(budget.collect_eviction_candidates(&victims) == 0);
    CHECK(budget.evict_to_target(&victims) == 0);
    CHECK(budget.live() == 4);

    // Copy telemetry counters + clear() preserves monotonic telemetry and limit.
    budget.record_copy_reused(7);
    budget.record_copy_destroyed(11);
    budget.clear();
    const BindGroupBudgetStats cleared = budget.stats();
    CHECK(cleared.live == 0 && cleared.pinned == 0);
    CHECK(cleared.limit == 1);
    CHECK(cleared.peak_live == 6 && cleared.evicted == 2);
    CHECK(cleared.copy_reused == 7 && cleared.copy_destroyed == 11);

    // High-churn tombstone / free-list reuse test (12,000 insert+evict cycles at cap 64).
    budget.set_limit(64);
    for (uint32_t id = 100; id < 12100; ++id) {
        CHECK(budget.track(id, 1));
        if (budget.over_limit()) {
            budget.evict_to_target(&victims);
        }
    }
    CHECK(budget.live() == 64);
    CHECK(budget.stats().evicted >= 11900);

    // Burst-then-shrink table compaction test + lock-free fast-path & pin-clamped candidate test.
    budget.clear();
    budget.set_limit(0);  // unlimited
    for (uint32_t id = 1; id <= 2048; ++id) {
        CHECK(budget.track(id, 1));
    }
    // Unlimited budget: collect_eviction_candidates / evict_to_target must return 0 and clear `out`.
    victims.push_back({999u, 1u});
    CHECK(budget.collect_eviction_candidates(&victims) == 0);
    CHECK(victims.empty());
    victims.push_back({999u, 1u});
    CHECK(budget.evict_to_target(&victims) == 0);
    CHECK(victims.empty());

    // Shrink cap from 2048 down to 16, leaving 16 live; then churn 2000 ids to exercise shrink-rehash.
    budget.set_limit(16);
    CHECK(budget.evict_to_target(&victims) == 2032);
    CHECK(victims.size() == 2032);
    CHECK(budget.live() == 16);
    for (uint32_t id = 3000; id < 5000; ++id) {
        CHECK(budget.track(id, 2));
        if (budget.over_limit()) {
            CHECK(budget.evict_to_target(&victims) == 1);
            CHECK(victims.size() == 1);
        }
    }
    CHECK(budget.live() == 16);

    // Pin 14 of 16 live entries and lower cap to 4: only 2 unpinned candidates may be collected/evicted.
    budget.clear();
    budget.set_limit(16);
    for (uint32_t id = 1; id <= 16; ++id) {
        CHECK(budget.track(id, 1));
        if (id > 2) {
            CHECK(budget.pin(id));
        }
    }
    budget.set_limit(4);
    CHECK(budget.collect_eviction_candidates(&victims) == 2);
    CHECK(victims.size() == 2 && victims[0].id == 1 && victims[1].id == 2);
    CHECK(budget.evict_to_target(&victims) == 2);
    CHECK(budget.live() == 14 && budget.stats().pinned == 14);
}

void run_multi_list_cap_test(bool device_shared) {
    constexpr size_t kCap = 128;
    constexpr size_t kNumLists = 16;
    constexpr uint32_t kDrawsPerList = 60;  // 16 * 60 = 960 distinct bind groups >> 128
    constexpr uint32_t kTotalTextures = static_cast<uint32_t>(kNumLists * kDrawsPerList);

    BudgetScene scene(kCap, kTotalTextures, device_shared);
    std::vector<gpu::CommandEncoder> encoders(kNumLists);
    std::vector<std::unique_ptr<bridge::CommandListBridge>> lists;
    lists.reserve(kNumLists);
    for (size_t i = 0; i < kNumLists; ++i) {
        lists.push_back(std::make_unique<bridge::CommandListBridge>(scene.device, encoders[i]));
    }

    // Record distinct bind groups on all 16 command lists. Each list executes once and then sits
    // IDLE (never calls Reset again!), mirroring the #1077 many-idle-lists blowup.
    uint64_t present_frame = 0;
    std::unordered_set<uint32_t> destroyed_ids;
    for (size_t i = 0; i < kNumLists; ++i) {
        scene.begin_list(*lists[i]);
        const uint32_t base = static_cast<uint32_t>(i * kDrawsPerList);
        for (uint32_t j = 0; j < kDrawsPerList; ++j) {
            scene.draw_slot(*lists[i], base + j);
        }
        lists[i]->Close();
        gpu::CommandEncoder prelude;
        lists[i]->refresh_memory_bind_groups(prelude);
        lists[i]->mark_submitted();

        // Advance frame: executed idle lists unpin and global eviction reclaims older lists' groups.
        gpu::CommandEncoder flush_enc;
        scene.device.advance_present_frame(++present_frame, flush_enc);
        for (const Packet& pk : decode(flush_enc)) {
            if (pk.opcode == GpuOpcode::DestroyResource) {
                destroyed_ids.insert(pod<GpuDestroyResourcePayload>(pk).id);
            }
        }
        // Global live count must stay strictly within budget after frame advance!
        CHECK(scene.device.bind_group_budget_stats().live <= kCap);
    }

    const gpu::BindGroupBudgetStats mid = scene.device.bind_group_budget_stats();
    CHECK(mid.live <= kCap);
    CHECK(mid.evicted >= kTotalTextures - kCap);
    CHECK(!destroyed_ids.empty());
    // Older idle list 0 must have had its cached bind groups evicted across lists without Reset().
    CHECK(lists[0]->cached_bind_group_count() < kDrawsPerList);

    // Subsequent draw on list 0 after Reset must cleanly recreate the evicted bind group and bind
    // a fresh (non-destroyed) id!
    const size_t enc0_before = encoders[0].size();
    lists[0]->Reset();
    scene.begin_list(*lists[0]);
    scene.draw_slot(*lists[0], 0);
    lists[0]->Close();

    uint32_t rebound_id = 0;
    std::unordered_set<uint32_t> created_after_reset;
    for (const Packet& pk : decode(encoders[0], enc0_before)) {
        if (pk.opcode == GpuOpcode::CreateBindGroup2) {
            created_after_reset.insert(pod<GpuCreateBindGroup2Payload>(pk).id);
        }
        if (pk.opcode == GpuOpcode::SetBindGroup2) {
            rebound_id = pod<GpuSetBindGroup2Payload>(pk).bind_group_id;
        }
    }
    CHECK(rebound_id != 0);
    CHECK(destroyed_ids.count(rebound_id) == 0);
    if (!device_shared) {
        CHECK(created_after_reset.count(rebound_id) == 1);
    } else {
        CHECK(scene.deferred_creates.load(std::memory_order_relaxed) > 0);
    }

    // Destroy all lists and flush deferred destroys: zero live bind groups remain in per-list mode,
    // and warm pool stays bounded in device-shared mode.
    lists.clear();
    gpu::CommandEncoder final_flush;
    scene.device.flush_deferred_destroys(final_flush);
    if (!device_shared) {
        CHECK(scene.device.bind_group_budget_stats().live == 0);
    } else {
        CHECK(scene.device.bind_group_budget_stats().live <= kCap);
    }
    CHECK(scene.device.bind_group_budget_stats().pinned == 0);
}

void test_global_cap_across_many_command_lists() {
    run_multi_list_cap_test(/*device_shared=*/false);
    run_multi_list_cap_test(/*device_shared=*/true);
}

void test_inflight_pinned_bind_groups_never_evicted() {
    constexpr size_t kCap = 24;
    constexpr uint32_t kProtectedCount = 20;
    constexpr uint32_t kOtherDraws = 120;

    BudgetScene scene(kCap, kProtectedCount + kOtherDraws, /*device_shared=*/false);
    gpu::CommandEncoder enc_a, enc_b;
    bridge::CommandListBridge list_a(scene.device, enc_a);
    bridge::CommandListBridge list_b(scene.device, enc_b);

    // List A records 20 bind groups and stays OPEN / UNSUBMITTED!
    scene.begin_list(list_a);
    for (uint32_t i = 0; i < kProtectedCount; ++i) {
        scene.draw_slot(list_a, i);
    }
    std::unordered_set<uint32_t> protected_ids;
    for (const Packet& pk : decode(enc_a)) {
        if (pk.opcode == GpuOpcode::CreateBindGroup2) {
            protected_ids.insert(pod<GpuCreateBindGroup2Payload>(pk).id);
        }
    }
    CHECK(protected_ids.size() == kProtectedCount);
    for (const uint32_t id : protected_ids) {
        CHECK(scene.device.bind_group_budget().is_pinned(id));
    }

    // List B churns 120 bind groups across multiple Resets & Present advances, heavily exceeding kCap.
    std::unordered_set<uint32_t> destroyed_during_inflight;
    uint64_t frame = 0;
    for (uint32_t batch = 0; batch < 6; ++batch) {
        const size_t enc_b_mark = enc_b.size();
        list_b.Reset();
        scene.begin_list(list_b);
        for (uint32_t j = 0; j < 20; ++j) {
            scene.draw_slot(list_b, kProtectedCount + batch * 20u + j);
        }
        list_b.Close();
        gpu::CommandEncoder prelude;
        list_b.refresh_memory_bind_groups(prelude);
        list_b.mark_submitted();

        gpu::CommandEncoder flush_enc;
        scene.device.advance_present_frame(++frame, flush_enc);
        for (const Packet& pk : decode(enc_b, enc_b_mark)) {
            if (pk.opcode == GpuOpcode::DestroyResource) {
                destroyed_during_inflight.insert(pod<GpuDestroyResourcePayload>(pk).id);
            }
        }
        for (const Packet& pk : decode(flush_enc)) {
            if (pk.opcode == GpuOpcode::DestroyResource) {
                destroyed_during_inflight.insert(pod<GpuDestroyResourcePayload>(pk).id);
            }
        }
    }

    // NONE of list A's in-flight bind groups may have been evicted or destroyed!
    for (const uint32_t id : protected_ids) {
        CHECK(destroyed_during_inflight.count(id) == 0);
        CHECK(scene.device.bind_group_budget().contains(id));
        CHECK(scene.device.bind_group_budget().is_pinned(id));
    }
    CHECK(list_a.cached_bind_group_count() == kProtectedCount);

    // Now close, execute, and advance frame on list A: its pins release and eviction can reclaim them.
    list_a.Close();
    gpu::CommandEncoder prelude_a;
    list_a.refresh_memory_bind_groups(prelude_a);
    list_a.mark_submitted();
    gpu::CommandEncoder flush_after_a;
    scene.device.advance_present_frame(++frame, flush_after_a);
    CHECK(scene.device.bind_group_budget_stats().pinned == 0);

    // One more batch on list B pushes list A's now-unpinned bind groups out under the cap.
    list_b.Reset();
    scene.begin_list(list_b);
    for (uint32_t j = 0; j < 24; ++j) {
        scene.draw_slot(list_b, kProtectedCount + j);
    }
    list_b.Close();
    gpu::CommandEncoder flush_final;
    scene.device.advance_present_frame(++frame, flush_final);
    CHECK(scene.device.bind_group_budget_stats().live <= kCap);
    CHECK(list_a.cached_bind_group_count() < kProtectedCount);
}

void test_copy_path_cleanup_and_reuse() {
    namespace com = playgta6::guest::com;
    namespace dg = playgta6::gpu::d3d12_guest;

    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        CHECK(device);
        device->initialize_guest_payload();

        bridge::StateBridgeDevice& sb = device->state_bridge();
        constexpr uint32_t kMsaaSrc = 70001u;
        constexpr uint32_t kMsaaDst = 70002u;
        sb.register_texture(kMsaaSrc,
                            {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 4, GpuTextureDimension::Dim2D, false});
        sb.register_texture(kMsaaDst,
                            {pso::DxgiFormat::R8G8B8A8_UNORM, 32, 32, 1, 1, 1, GpuTextureDimension::Dim2D, false});

        // 200 MSAA resolve copy operations across frames: every transient bind group must be
        // destroyed and counted in copy_destroyed with zero leaked live groups.
        std::unordered_set<uint32_t> created_copy_bgs;
        std::unordered_set<uint32_t> destroyed_copy_bgs;
        for (uint32_t i = 0; i < 200; ++i) {
            gpu::CommandEncoder enc;
            CHECK(device->emit_msaa_resolve(kMsaaDst, 0, 0, kMsaaSrc, 0, 28, enc));
            for (const Packet& pk : decode(enc)) {
                if (pk.opcode == GpuOpcode::CreateBindGroup2) {
                    created_copy_bgs.insert(pod<GpuCreateBindGroup2Payload>(pk).id);
                }
            }
            gpu::CommandEncoder flush_enc;
            CHECK(sb.advance_present_frame(i + 1u, flush_enc));
            for (const Packet& pk : decode(flush_enc)) {
                if (pk.opcode == GpuOpcode::DestroyResource) {
                    destroyed_copy_bgs.insert(pod<GpuDestroyResourcePayload>(pk).id);
                }
            }
        }
        CHECK(created_copy_bgs.size() == 200);
        for (const uint32_t id : created_copy_bgs) {
            CHECK(destroyed_copy_bgs.count(id) == 1);
        }
        CHECK(sb.bind_group_budget_stats().copy_destroyed >= 200);
        CHECK(sb.bind_group_budget_stats().live == 0);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

void test_resource_destroy_reset_and_shutdown_cleanup() {
    BudgetScene scene(/*budget_limit=*/64, /*texture_count=*/40, /*device_shared=*/false);
    {
        gpu::CommandEncoder enc1, enc2;
        bridge::CommandListBridge list1(scene.device, enc1);
        bridge::CommandListBridge list2(scene.device, enc2);

        scene.begin_list(list1);
        for (uint32_t i = 0; i < 20; ++i) {
            scene.draw_slot(list1, i);
        }
        scene.begin_list(list2);
        for (uint32_t i = 20; i < 40; ++i) {
            scene.draw_slot(list2, i);
        }
        CHECK(scene.device.bind_group_budget_stats().live == 40);
        CHECK(scene.device.bind_group_budget_stats().pinned == 40);

        // Unregistering backing textures invalidates and untracks their bind groups.
        for (uint32_t i = 0; i < 10; ++i) {
            scene.device.unregister_resource(BudgetScene::kTexBase + i);
        }
        list1.flush_invalidations();
        CHECK(scene.device.bind_group_budget_stats().live == 30);

        // Reset unpins list1 and list2 cleanly.
        list1.Reset();
        list2.Reset();
        CHECK(scene.device.bind_group_budget_stats().pinned == 0);
    }
    // Destroying both lists untracks all remaining bind groups cleanly.
    CHECK(scene.device.bind_group_budget_stats().live == 0);
    CHECK(scene.device.bind_group_budget_stats().pinned == 0);
}

// One round races 4 recording lists against each other's budget enforcement and a presenter. A
// foreign thread's eviction used to scrub the owner's scoped_bind_groups_ (an unordered_set the
// recording thread clears at every pass boundary without cache_mutex_): a ~6% per-run segfault.
// Repeating the round makes that window hit nearly every run if it ever comes back.
void run_multithreaded_recording_round() {
    constexpr size_t kCap = 64;
    constexpr uint32_t kThreads = 4;
    constexpr uint32_t kSlotsPerThread = 40;
    constexpr uint32_t kTotalTextures = kThreads * kSlotsPerThread;

    BudgetScene scene(kCap, kTotalTextures, /*device_shared=*/true);
    std::atomic<bool> stop_presenter{false};
    std::thread presenter([&] {
        uint64_t frame = 0;
        while (!stop_presenter.load(std::memory_order_acquire)) {
            gpu::CommandEncoder flush_enc;
            scene.device.advance_present_frame(++frame, flush_enc);
            scene.device.enforce_bind_group_budget(nullptr);
            std::this_thread::yield();
        }
    });

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            gpu::CommandEncoder enc;
            bridge::CommandListBridge list(scene.device, enc);
            const uint32_t base = t * kSlotsPerThread;
            for (uint32_t iter = 0; iter < 15; ++iter) {
                enc.clear();
                list.Reset();
                scene.begin_list(list);
                for (uint32_t j = 0; j < 12; ++j) {
                    scene.draw_slot(list, base + ((iter * 7u + j) % kSlotsPerThread));
                }
                list.Close();
                gpu::CommandEncoder prelude;
                list.refresh_memory_bind_groups(prelude);
                list.mark_submitted();
            }
        });
    }
    for (std::thread& w : workers) {
        w.join();
    }
    stop_presenter.store(true, std::memory_order_release);
    presenter.join();

    gpu::CommandEncoder final_flush;
    scene.device.advance_present_frame(1000000u, final_flush);
    scene.device.enforce_bind_group_budget(nullptr);
    const gpu::BindGroupBudgetStats s = scene.device.bind_group_budget_stats();
    CHECK(s.pinned == 0);
    CHECK(s.live <= kCap);
    CHECK(s.tracked_total > 0);
}

void test_multithreaded_recording_safety() {
    for (int round = 0; round < 24; ++round) {
        run_multithreaded_recording_round();
    }
}

// #2419: over the cap with nothing evictable (every group pinned by an open list), each new bind group
// used to start another full pass over every bridge. A pass that makes no progress now backs off until
// `headroom` (cap / 4) more groups are live; a forced pass at a present boundary still runs.
void test_enforce_backs_off_after_no_progress() {
    constexpr size_t kCap = 64;
    constexpr uint32_t kDraws = 160;
    constexpr size_t kHeadroom = kCap / 4u;
    BudgetScene scene(kCap, kDraws, /*device_shared=*/false);
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.begin_list(list);
    for (uint32_t i = 0; i < kDraws; ++i) {
        scene.draw_slot(list, i);
    }
    CHECK(scene.device.bind_group_budget_stats().live == kDraws);
    CHECK(scene.device.bind_group_budget_stats().pinned == kDraws);

    const auto s = scene.device.bind_group_enforce_stats();
    const uint64_t over_cap_creates = kDraws - kCap;
    CHECK(s.passes >= 1);
    CHECK(s.passes <= over_cap_creates / kHeadroom + 1);  // was one pass per create over the cap
    CHECK(s.no_progress == s.passes);
    CHECK(s.passes + s.skipped_backoff == over_cap_creates);
    CHECK(s.skipped_busy == 0);

    // Not forced and still backed off: no pass.
    CHECK(scene.device.enforce_bind_group_budget(nullptr) == 0);
    CHECK(scene.device.bind_group_enforce_stats().passes == s.passes);

    // A forced pass (present / Reset boundary) runs despite the back-off.
    CHECK(scene.device.enforce_bind_group_budget(nullptr, /*force=*/true) == 0);
    CHECK(scene.device.bind_group_enforce_stats().passes == s.passes + 1);

    // Reset unpins the list (and forces its own pass): back under the cap.
    list.Reset();
    CHECK(scene.device.bind_group_budget_stats().pinned == 0);
    CHECK(scene.device.bind_group_budget_stats().live <= kCap);
}

// #2419: defer_device_object takes the guest Device's submit_mutex_, which is held while waiting for
// the texture LRU lock, whose holder waits for bridges_mutex_, whose holder (enforce_bind_group_budget)
// waits for shared_bg_mutex_. Creating a device-shared bind group must therefore not hold
// shared_bg_mutex_ while it defers the create: another thread must get that lock meanwhile.
void test_shared_bind_group_create_defers_without_shared_lock() {
    BudgetScene scene(/*budget_limit=*/64, /*texture_count=*/4, /*device_shared=*/true);
    std::vector<std::thread> probes;
    std::atomic<uint32_t> bind_group_defers{0};
    std::atomic<uint32_t> blocked_defers{0};
    scene.on_defer = [&](const gpu::CommandEncoder& create) {
        const std::vector<Packet> packets = decode(create);
        if (packets.empty() || packets.front().opcode != GpuOpcode::CreateBindGroup2) {
            return;
        }
        bind_group_defers.fetch_add(1u, std::memory_order_relaxed);
        auto done = std::make_shared<std::atomic<bool>>(false);
        probes.emplace_back([&scene, done] {
            (void)scene.device.device_shared_bind_group_count();  // takes shared_bg_mutex_
            done->store(true, std::memory_order_release);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!done->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!done->load(std::memory_order_acquire)) {
            blocked_defers.fetch_add(1u, std::memory_order_relaxed);  // the probe finishes once the lock drops
        }
    };
    {
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(scene.device, enc);
        scene.begin_list(list);
        for (uint32_t slot = 0; slot < 4; ++slot) {
            scene.draw_slot(list, slot);
        }
        list.Close();
    }
    for (std::thread& t : probes) {
        t.join();
    }
    CHECK(bind_group_defers.load() == 4);
    CHECK(blocked_defers.load() == 0);
}

}  // namespace

// #2419: ExecuteCommandLists refreshes a list (append_submission) before it takes the submit lock.
// A deferred DestroyResource of one of its bind groups that another thread's advance_present_frame
// flushes in between reaches the stream ahead of the list's SetBindGroup2 ("unknown bind group").
// The list holds its groups back from those flushes until mark_submitted(), also when re-executed.
void test_refreshed_list_pins_groups_until_submitted() {
    for (const bool device_shared : {false, true}) {
        BudgetScene scene(/*cap=*/0, /*slots=*/4, device_shared);
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(scene.device, enc);
        scene.begin_list(list);
        scene.draw_slot(list, 0);
        list.Close();
        uint32_t bg = 0;
        for (const Packet& pk : decode(enc)) {
            if (pk.opcode == GpuOpcode::SetBindGroup2) {
                bg = pod<GpuSetBindGroup2Payload>(pk).bind_group_id;
            }
        }
        CHECK(bg != 0);
        const auto destroys = [](const gpu::CommandEncoder& e, uint32_t id) {
            size_t n = 0;
            for (const Packet& pk : decode(e)) {
                n += pk.opcode == GpuOpcode::DestroyResource && pod<GpuDestroyResourcePayload>(pk).id == id;
            }
            return n;
        };
        uint64_t frame = 0;
        // The second execution runs the closed list again without a Reset.
        for (int execution = 0; execution < 2; ++execution) {
            gpu::CommandEncoder prelude;
            list.refresh_memory_bind_groups(prelude);  // in flight: refreshed, not yet submitted
            if (execution == 0) {
                scene.device.defer_destroy_resource(bg);
            }
            gpu::CommandEncoder racing_flush;
            scene.device.advance_present_frame(++frame, racing_flush);
            CHECK(destroys(racing_flush, bg) == 0);
            CHECK(scene.device.deferred_destroy_count() >= 1);
            list.mark_submitted();
        }
        gpu::CommandEncoder last;
        scene.device.advance_present_frame(++frame, last);
        CHECK(destroys(last, bg) == 1);
    }
}

void test_track_pinned_and_touch_if_unpinned() {
    gpu::BindGroupBudget budget(2);

    // track_pinned inserts directly into the pinned list in a single lock acquisition.
    CHECK(budget.track_pinned(10, 1));
    CHECK(budget.live() == 1);
    CHECK(budget.is_pinned(10));
    CHECK(budget.stats().pinned == 1);

    // touch_if_unpinned is a safe lock-free no-op when unpinned_count == 0.
    budget.touch_if_unpinned(10);
    budget.touch_if_unpinned(999);
    CHECK(budget.is_pinned(10));

    // Track two unpinned entries: LRU order is [30 (MRU), 20 (LRU)].
    CHECK(budget.track(20, 1));
    CHECK(budget.track(30, 1));
    CHECK(budget.live() == 3);
    // Touching already-MRU head (30) is a fast no-op; touching LRU tail (20) promotes it to MRU.
    budget.touch_if_unpinned(30);
    budget.touch_if_unpinned(20);

    // Evicting down to 2 must evict 30 (now LRU) while preserving pinned 10 and recently touched 20!
    std::vector<gpu::BindGroupEvictCandidate> victims;
    CHECK(budget.evict_to_target(&victims, 2) == 1);
    CHECK(victims.size() == 1 && victims[0].id == 30);
    CHECK(budget.contains(10) && budget.is_pinned(10));
    CHECK(budget.contains(20) && !budget.is_pinned(20));
    CHECK(!budget.contains(30));

    // Calling track_pinned on an already-tracked unpinned id promotes it to pinned.
    CHECK(!budget.track_pinned(20, 2));
    CHECK(budget.is_pinned(20));
    CHECK(budget.stats().pinned == 2);

    // Unpinning 10 moves it to unpinned MRU; unpinning 20 moves 20 ahead of 10 -> 10 evicts first.
    CHECK(budget.unpin(10));
    CHECK(budget.unpin(20));
    CHECK(budget.evict_to_target(&victims, 1) == 1);
    CHECK(victims.size() == 1 && victims[0].id == 10);
    CHECK(budget.contains(20));
}

void test_device_shared_hit_preserves_budget_lru() {
    // Device-shared mode: verify that shared hits (with skip_budget_touch=true + immediate pin)
    // and newly created groups (via track_pinned) maintain exact pin/live/LRU eviction behavior.
    BudgetScene scene(/*max_live_bind_groups=*/4, /*num_textures=*/8, /*device_shared=*/true);
    gpu::CommandEncoder enc1, enc2;
    bridge::CommandListBridge list1(scene.device, enc1);
    bridge::CommandListBridge list2(scene.device, enc2);

    // list1 records draws over slots 0, 1, 2 (3 newly created shared bind groups, all pinned).
    scene.begin_list(list1);
    scene.draw_slot(list1, 0);
    scene.draw_slot(list1, 1);
    scene.draw_slot(list1, 2);
    list1.Close();
    CHECK(scene.device.bind_group_budget().live() == 3);
    CHECK(scene.device.bind_group_budget_stats().pinned == 3);

    // list2 hits slot 0 (shared hit while pinned) and creates slot 3.
    scene.begin_list(list2);
    scene.draw_slot(list2, 0);
    scene.draw_slot(list2, 0);  // repeat hit already pinned by list2 (0 budget locks!)
    scene.draw_slot(list2, 3);
    list2.Close();
    CHECK(list2.stats().bind_groups_shared >= 1);
    CHECK(scene.device.bind_group_budget().live() == 4);
    CHECK(scene.device.bind_group_budget_stats().pinned == 4);

    // Capture slot 0's shared bind-group id to verify it survives LRU eviction ahead of slots 1 & 2.
    uint32_t slot0_bg = 0;
    for (const Packet& pk : decode(enc2)) {
        if (pk.opcode == GpuOpcode::SetBindGroup2) {
            slot0_bg = pod<GpuSetBindGroup2Payload>(pk).bind_group_id;
            break;
        }
    }
    CHECK(slot0_bg != 0);

    // Submit + Reset list1 first: slots 1 & 2 unpin while slot 0 remains pinned by list2!
    list1.mark_submitted();
    enc1.clear();
    list1.Reset();
    CHECK(scene.device.bind_group_budget_stats().pinned == 2);  // slot 0 + slot 3 still pinned by list2!

    // Submit + Reset list2: slot 0 & slot 3 unpin AFTER slots 1 & 2, so slots 0 & 3 sit at MRU head.
    list2.mark_submitted();
    enc2.clear();
    list2.Reset();
    CHECK(scene.device.bind_group_budget_stats().pinned == 0);

    // Record slot 4 + 5 on list1 (pushing live from 4 -> 6 > cap 4), then enforce budget:
    // oldest unpinned entries (slots 1, 2) must be evicted while pinned 4, 5 and MRU slot 0 survive!
    scene.begin_list(list1);
    scene.draw_slot(list1, 4);
    scene.draw_slot(list1, 5);
    list1.Close();
    scene.device.enforce_bind_group_budget(nullptr, /*force=*/true);
    CHECK(scene.device.bind_group_budget().live() <= 4);
    CHECK(scene.device.bind_group_budget_stats().pinned == 2);
    CHECK(scene.device.bind_group_budget().contains(slot0_bg));
    list1.mark_submitted();
}

void test_bind_group_gpu_id_index_and_cache_eviction() {
    // 1. Direct BindGroupGpuIdIndex tests: inline + overflow (>4 keys/id), remove/promote,
    //    should_skip predicate, and clear().
    d3d::BindGroupGpuIdIndex idx;
    CHECK(!idx.seeded() && idx.empty() && idx.size() == 0);
    idx.set_seeded(true);
    CHECK(idx.seeded());

    // 7 distinct key hashes sharing a single gpu_id (4 inline + 3 overflow).
    for (uint64_t h = 100; h < 107; ++h) {
        idx.add(500u, h);
    }
    idx.add(500u, 100u);  // duplicate key hash is deduplicated
    idx.add(501u, 200u);
    idx.add(502u, 300u);
    CHECK(idx.size() == 3u && idx.contains(500u) && idx.contains(501u) && idx.contains(502u));

    // Remove 1 inline hash and 1 overflow hash from 500u -> 5 hashes remain.
    idx.remove(500u, 100u);
    idx.remove(500u, 105u);
    CHECK(idx.contains(500u));

    // Pinned predicate skips 501u while taking 500u (all 5 remaining hashes).
    std::unordered_set<uint32_t> pinned = {501u};
    auto skip_fn = [](uint32_t id, void* u) -> bool {
        return static_cast<const std::unordered_set<uint32_t>*>(u)->count(id) != 0;
    };
    std::vector<uint64_t> taken;
    CHECK(!idx.take_if(501u, skip_fn, &pinned, &taken));
    CHECK(taken.empty() && idx.contains(501u));
    CHECK(idx.take_if(500u, skip_fn, &pinned, &taken));
    std::sort(taken.begin(), taken.end());
    CHECK(taken == (std::vector<uint64_t>{101u, 102u, 103u, 104u, 106u}));
    CHECK(!idx.contains(500u) && idx.size() == 2u);

    // Removing the last hash of 502u drops the slot cleanly; clear() preserves seeded().
    idx.remove(502u, 300u);
    CHECK(!idx.contains(502u) && idx.size() == 1u);
    idx.clear();
    CHECK(idx.empty() && idx.seeded() && !idx.contains(501u));

    // 2. BindGroupCache O(k) evict_gpu_ids: multiple keys sharing 1 gpu_id, pinned preservation,
    //    should_skip only queried on index hits, and stale-id update via set_gpu_id().
    d3d::DescriptorHeapRegistry heaps;
    d3d::DescriptorHeap* srv_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 32, true);
    for (uint32_t i = 0; i < 16; ++i) {
        d3d::ViewDesc srv{};
        srv.format = 28;
        srv.dimension = d3d::ViewDimension::Texture2D;
        srv.mip_levels = 1;
        CHECK(heaps.create_shader_resource_view(1000u + i, &srv, srv_heap->cpu_handle(i)) == d3d::Status::Ok);
    }
    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc tbl{};
    tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc rng{};
    rng.range_type = d3d::DescriptorRangeType::Srv;
    rng.num_descriptors = 1;
    tbl.ranges.push_back(rng);
    rsd.parameters.push_back(tbl);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    const d3d::ShaderBinding binding = join(0, d3d::DescriptorRangeType::Srv, 0);
    const d3d::BindGroupPlan plan =
        d3d::BindGroupPlan::build(rs, std::span<const d3d::ShaderBinding>(&binding, 1), d3d::WebGpuStage::Fragment);
    CHECK(!plan.entries().empty());

    d3d::RootArgumentState state;
    d3d::DescriptorHeap* vis[] = {srv_heap};
    CHECK(state.set_descriptor_heaps(1, vis) == d3d::Status::Ok);
    CHECK(state.set_root_signature(d3d::BindPoint::Graphics, &rs) == d3d::Status::Ok);

    d3d::BindGroupCache cache;
    std::vector<d3d::CachedBindGroup*> entries;
    auto build_entry = [&](uint32_t slot, uint32_t gpu_id) {
        CHECK(state.set_descriptor_table(d3d::BindPoint::Graphics, 0, srv_heap->gpu_handle(slot)) == d3d::Status::Ok);
        const d3d::BindGroupLookup lk = cache.get_or_build(state, d3d::BindPoint::Graphics, plan, 77u, nullptr, nullptr);
        CHECK(lk.status == d3d::Status::Ok && lk.bind_group != nullptr);
        cache.set_gpu_id(*lk.bind_group, gpu_id);
        entries.push_back(lk.bind_group);
    };
    // 6 distinct descriptor-table keys sharing gpu_id 8000 (tests overflow), 1 pinned at 8001,
    // and 1 updated from 8002 -> 8003 via set_gpu_id.
    for (uint32_t i = 0; i < 6; ++i) build_entry(i, 8000u);
    build_entry(6, 8001u);
    build_entry(7, 8002u);

    // Seed index with an absent probe, then reassign entry[7] from 8002 -> 8003.
    const std::array<uint32_t, 2> absent = {9991u, 9992u};
    CHECK(cache.evict_gpu_ids(absent) == 0u);
    cache.set_gpu_id(*entries[7], 8003u);

    // Evicting old id 8002 must NOT evict entry[7]!
    const std::array<uint32_t, 1> stale_id = {8002u};
    CHECK(cache.evict_gpu_ids(stale_id) == 0u);
    CHECK(cache.size() == 8u);

    // Probe 200 absent ids + 8000 (shared x6) + 8001 (pinned) + 8003 (reassigned):
    // predicate must ONLY be called for actual hits (8000, 8001, 8003 = 3 calls, NOT 203!).
    struct SkipCtx {
        uint32_t pinned_id = 8001u;
        uint32_t calls = 0;
    } skip_ctx;
    auto count_skip = [](uint32_t id, void* u) -> bool {
        auto* c = static_cast<SkipCtx*>(u);
        ++c->calls;
        return id == c->pinned_id;
    };
    std::vector<uint32_t> candidates;
    for (uint32_t id = 10000u; id < 10200u; ++id) candidates.push_back(id);
    candidates.push_back(8000u);
    candidates.push_back(8001u);
    candidates.push_back(8003u);
    std::vector<uint32_t> retired;
    const size_t dropped = cache.evict_gpu_ids(candidates, &retired, nullptr, count_skip, &skip_ctx);
    CHECK(dropped == 7u);  // 6 keys sharing 8000 + 1 key at 8003
    CHECK(skip_ctx.calls == 3u);  // queried ONLY on the 3 index hits!
    CHECK(cache.size() == 1u);    // pinned 8001 survived
    CHECK(std::count(retired.begin(), retired.end(), 8000u) == 6);
    CHECK(std::count(retired.begin(), retired.end(), 8003u) == 1);
    CHECK(std::count(retired.begin(), retired.end(), 8001u) == 0);

    // Unpinned now: evicting 8001 empties cache cleanly.
    const std::array<uint32_t, 1> last = {8001u};
    retired.clear();
    CHECK(cache.evict_gpu_ids(last, &retired) == 1u && retired == std::vector<uint32_t>{8001u});
    CHECK(cache.size() == 0u);
}

void test_untrack_batch_and_capped_queue_merge() {
    using namespace playgta6::gpu;
    BindGroupBudget b_single(64);
    BindGroupBudget b_batch(64);
    for (uint32_t id = 1; id <= 20; ++id) {
        CHECK(b_single.track(id, 1));
        CHECK(b_batch.track(id, 1));
        if (id % 3 == 0) {
            CHECK(b_single.pin(id));
            CHECK(b_batch.pin(id));
        }
    }
    // Mix of unpinned, pinned, duplicate, zero, and unknown ids.
    const std::vector<uint32_t> remove_evicted = {0u, 2u, 3u, 2u, 6u, 999u, 10u, 15u, 20u};
    size_t single_removed = 0;
    for (const uint32_t id : remove_evicted) {
        if (b_single.untrack(id, /*was_evicted=*/true)) ++single_removed;
    }
    const size_t batch_removed = b_batch.untrack_batch(remove_evicted, /*was_evicted=*/true);
    CHECK(batch_removed == single_removed && batch_removed == 6u);
    const BindGroupBudgetStats s1 = b_single.stats();
    const BindGroupBudgetStats s2 = b_batch.stats();
    CHECK(s1.live == s2.live && s1.pinned == s2.pinned && s1.evicted == s2.evicted);
    for (uint32_t id = 1; id <= 20; ++id) {
        CHECK(b_single.contains(id) == b_batch.contains(id));
        CHECK(b_single.is_pinned(id) == b_batch.is_pinned(id));
    }

    // Non-evicted untrack_batch preserves evicted count and updates unpinned head atomics.
    const std::array<uint32_t, 3> remove_normal = {1u, 19u, 18u};
    CHECK(b_batch.untrack_batch(remove_normal, /*was_evicted=*/false) == 3u);
    CHECK(b_batch.stats().evicted == s2.evicted);
    CHECK(b_batch.live() == s2.live - 3u);

    // merge_capped_unique_budget_ids deduplicates repeated passes, drops zeros, and enforces cap.
    std::vector<uint32_t> queued;
    const std::array<uint32_t, 5> p1 = {10u, 20u, 0u, 30u, 40u};
    const std::array<uint32_t, 5> p2 = {20u, 30u, 50u, 10u, 60u};
    const std::array<uint32_t, 4> p3 = {70u, 80u, 90u, 100u};
    merge_capped_unique_budget_ids(queued, p1, 6u);
    CHECK(queued == (std::vector<uint32_t>{10u, 20u, 30u, 40u}));
    merge_capped_unique_budget_ids(queued, p2, 6u);
    CHECK(queued == (std::vector<uint32_t>{10u, 20u, 30u, 40u, 50u, 60u}));
    merge_capped_unique_budget_ids(queued, p3, 6u);  // already at cap 6
    CHECK(queued.size() == 6u);
}

void test_deferred_budget_drain_on_close_and_reset() {
    for (const bool device_shared : {false, true}) {
        constexpr size_t kCap = 32;
        BudgetScene scene(kCap, /*texture_count=*/128, device_shared);
        {
            gpu::CommandEncoder enc1, enc2;
            bridge::CommandListBridge list1(scene.device, enc1);
            bridge::CommandListBridge list2(scene.device, enc2);

            // List 1 builds 30 bind groups, closes, submits, and advances frame so they unpin.
            scene.begin_list(list1);
            for (uint32_t i = 0; i < 30; ++i) scene.draw_slot(list1, i);
            list1.Close();
            list1.mark_submitted();
            gpu::CommandEncoder f1;
            scene.device.advance_present_frame(1, f1);
            CHECK(scene.device.bind_group_budget_stats().pinned == 0);

            // List 1 opens again (old 30 cached groups are unpinned!) and draws 2 new slots while
            // list 2 records 30 new slots pushing total live past kCap = 32 (headroom = 8 -> target 24).
            list1.Reset();
            scene.begin_list(list1);
            scene.draw_slot(list1, 30);
            scene.draw_slot(list1, 31);

            scene.begin_list(list2);
            for (uint32_t i = 32; i < 62; ++i) scene.draw_slot(list2, i);
            list2.Close();
            list2.mark_submitted();

            // Close + Reset list1 drains any queued budget evictions cleanly without leaking ids.
            list1.Close();
            list1.mark_submitted();
            gpu::CommandEncoder f2;
            scene.device.advance_present_frame(2, f2);
            CHECK(scene.device.bind_group_budget_stats().live <= kCap);
            CHECK(scene.device.bind_group_budget_stats().pinned == 0);
            list1.Reset();
            list2.Reset();
        }
        gpu::CommandEncoder final_flush;
        scene.device.flush_deferred_destroys(final_flush);
        CHECK(scene.device.bind_group_budget_stats().pinned == 0);
        if (!device_shared) {
            CHECK(scene.device.bind_group_budget_stats().live == 0);
        } else {
            CHECK(scene.device.bind_group_budget_stats().live <= kCap);
        }
    }
}

int main() {
    test_env_value_parsing();
    test_lru_and_pin_semantics();
    test_global_cap_across_many_command_lists();
    test_inflight_pinned_bind_groups_never_evicted();
    test_copy_path_cleanup_and_reuse();
    test_resource_destroy_reset_and_shutdown_cleanup();
    test_multithreaded_recording_safety();
    test_shared_bind_group_create_defers_without_shared_lock();
    test_enforce_backs_off_after_no_progress();
    test_refreshed_list_pins_groups_until_submitted();
    test_track_pinned_and_touch_if_unpinned();
    test_device_shared_hit_preserves_budget_lru();
    test_bind_group_gpu_id_index_and_cache_eviction();
    test_untrack_batch_and_capped_queue_merge();
    test_deferred_budget_drain_on_close_and_reset();

    const int failures = g_failures.load(std::memory_order_relaxed);
    if (failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS: test_bind_group_budget\n");
    return 0;
}

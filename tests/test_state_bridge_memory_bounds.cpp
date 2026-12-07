#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"
#include "gpu/state_bridge_prune.h"
#include "guest/com_bridge.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_state_bridge_memory_bounds.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace prune = playgta6::gpu::bridge::prune;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace pso = playgta6::gpu::pso;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;

bridge::TextureInfo make_tex_info(uint64_t gpu_va = 0) {
    bridge::TextureInfo info{};
    info.format = pso::DxgiFormat::R8G8B8A8_UNORM;
    info.width = 64;
    info.height = 64;
    info.depth_or_array_size = 1;
    info.mip_levels = 1;
    info.sample_count = 1;
    info.dimension = GpuTextureDimension::Dim2D;
    info.gpu_va = gpu_va;
    return info;
}

d3d::RootSignature make_table_root_signature() {
    d3d::RootSignatureDesc desc{};
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 2;
    range.base_shader_register = 0;
    range.register_space = 0;
    d3d::RootParameterDesc param{};
    param.parameter_type = d3d::RootParameterType::DescriptorTable;
    param.shader_visibility = d3d::ShaderVisibility::All;
    param.ranges.push_back(range);
    desc.parameters.push_back(param);
    d3d::RootSignature sig;
    CHECK(d3d::RootSignature::build(desc, &sig).ok());
    return sig;
}

bridge::PipelineLayoutDesc make_srv2_compute_layout(uint64_t group_id, uint64_t layout_id) {
    bridge::PipelineLayoutDesc layout{};
    layout.content_id = layout_id;
    bridge::GroupLayoutDesc g{};
    g.content_id = group_id;
    for (uint32_t b = 0; b < 2; ++b) {
        bridge::LayoutBinding lb{};
        lb.entry.binding = b;
        lb.entry.visibility = static_cast<uint32_t>(GpuShaderStageBits::Compute);
        lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        lb.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        lb.join.binding = b;
        lb.join.register_class = d3d::DescriptorRangeType::Srv;
        lb.join.shader_register = b;
        lb.join.register_space = 0;
        g.bindings.push_back(lb);
    }
    layout.groups.push_back(std::move(g));
    return layout;
}

// 1. Direct verification of clear_and_trim_vector / clear_and_trim_hash_container / compact_hash_buckets.
void test_trim_helpers() {
    // Vector steady-state below floor -> zero reallocs; spike -> trims to floor -> zero reallocs.
    {
        std::vector<uint64_t> v;
        v.reserve(8192);
        for (uint64_t i = 0; i < 8192; ++i) {
            v.push_back(i);
        }
        // Immediately after spike: used == 8192, cap >= 8192 -> cap/4 <= used -> kept for 1 turn.
        const size_t spike_cap = v.capacity();
        prune::clear_and_trim_vector(v, prune::kCmdListEntryFloor);
        CHECK(v.empty());
        CHECK(v.capacity() == spike_cap);

        // Steady-state small recording (64 entries): cap > 512 && cap/4 > 64 -> trims to floor (512).
        for (uint64_t i = 0; i < 64; ++i) {
            v.push_back(i);
        }
        prune::clear_and_trim_vector(v, prune::kCmdListEntryFloor);
        CHECK(v.empty());
        CHECK(v.capacity() == prune::kCmdListEntryFloor);

        // Next 20 steady-state recordings of 64 entries must be 100% zero-alloc (exact same pointer).
        const uint64_t* steady_ptr = v.data();
        for (int round = 0; round < 20; ++round) {
            for (uint64_t i = 0; i < 64; ++i) {
                v.push_back(i);
            }
            CHECK(v.data() == steady_ptr);
            prune::clear_and_trim_vector(v, prune::kCmdListEntryFloor);
            CHECK(v.data() == steady_ptr);
            CHECK(v.capacity() == prune::kCmdListEntryFloor);
        }

        // Spike to 16384 then medium steady recording of 1000 (> floor 512) -> trims to 2000, then zero-alloc.
        v.reserve(16384);
        for (uint64_t i = 0; i < 1000; ++i) {
            v.push_back(i);
        }
        prune::clear_and_trim_vector(v, prune::kCmdListEntryFloor);
        CHECK(v.capacity() == 2000u);
        const uint64_t* med_ptr = v.data();
        for (int round = 0; round < 20; ++round) {
            for (uint64_t i = 0; i < 1000; ++i) {
                v.push_back(i);
            }
            CHECK(v.data() == med_ptr);
            prune::clear_and_trim_vector(v, prune::kCmdListEntryFloor);
            CHECK(v.data() == med_ptr);
            CHECK(v.capacity() == 2000u);
        }
    }

    // Hash container trim & live bucket compaction.
    {
        std::unordered_map<uint64_t, size_t> m;
        for (uint64_t i = 1; i <= 8192; ++i) {
            m.emplace(i, static_cast<size_t>(i));
        }
        const size_t peak_buckets = m.bucket_count();
        CHECK(peak_buckets >= 8192u);
        prune::clear_and_trim_hash_container(m, prune::kCmdListHashBucketFloor);
        CHECK(m.empty());
        CHECK(m.bucket_count() == peak_buckets);

        for (uint64_t i = 1; i <= 32; ++i) {
            m.emplace(i, static_cast<size_t>(i));
        }
        prune::clear_and_trim_hash_container(m, prune::kCmdListHashBucketFloor);
        CHECK(m.empty());
        CHECK(m.bucket_count() < peak_buckets / 2u);
        const size_t steady_buckets = m.bucket_count();
        for (int round = 0; round < 10; ++round) {
            for (uint64_t i = 1; i <= 32; ++i) {
                m.emplace(i, static_cast<size_t>(i));
            }
            CHECK(m.bucket_count() == steady_buckets);
            prune::clear_and_trim_hash_container(m, prune::kCmdListHashBucketFloor);
            CHECK(m.bucket_count() == steady_buckets);
        }

        // Empty live map with huge buckets compacts back down.
        std::unordered_set<uint32_t> s;
        for (uint32_t i = 1; i <= 4096; ++i) {
            s.insert(i);
        }
        s.clear();
        CHECK(s.bucket_count() >= 4096u);
        CHECK(prune::compact_hash_buckets(s, prune::kHashBucketTrimFloor));
        CHECK(s.bucket_count() <= prune::kHashBucketTrimFloor);
    }
}

// 2. retired_resources_ pruning respects the 120-present window, pinned/deferred safety,
//    re-register/re-retire races, and strict retire_epoch monotonicity.
void test_retired_resources_window_and_monotonic_epoch() {
    d3d::DescriptorHeapRegistry heaps;
    std::atomic<uint32_t> next_id{1};
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&] { return next_id.fetch_add(1); };
    bridge::StateBridgeDevice dev(heaps, opts);
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);
    list.Reset(nullptr);

    // Register 10 long-lived textures, 1 pinned-retired texture, 1 re-retired texture, and 2,500 churn textures.
    constexpr uint32_t kLiveBase = 100;
    constexpr uint32_t kLiveCount = 10;
    for (uint32_t i = 0; i < kLiveCount; ++i) {
        dev.register_texture(kLiveBase + i, make_tex_info(0x100000ull + i * 0x10000ull));
    }
    constexpr uint32_t kPinnedRetired = 500;
    dev.register_texture(kPinnedRetired, make_tex_info(0x200000ull));
    // Pin kPinnedRetired in the unexecuted command list so it stays protected past the first window.
    dev.note_encoder_resource_used(enc, kPinnedRetired);
    CHECK(dev.is_resource_recorded(kPinnedRetired));

    constexpr uint32_t kReRetired = 501;
    dev.register_texture(kReRetired, make_tex_info(0x210000ull));

    constexpr uint32_t kChurnBase = 10000;
    constexpr uint32_t kChurnCount = 2500;
    std::vector<uint32_t> churn_ids;
    churn_ids.reserve(kChurnCount);
    for (uint32_t i = 0; i < kChurnCount; ++i) {
        const uint32_t id = kChurnBase + i;
        dev.register_texture(id, make_tex_info(0x1000000ull + uint64_t{i} * 0x10000ull));
        churn_ids.push_back(id);
    }

    // Retire kPinnedRetired, kReRetired, and all 2,500 churn IDs at present 0.
    dev.unregister_resource(kPinnedRetired);
    dev.unregister_resource(kReRetired);
    dev.unregister_resources(churn_ids);
    const uint64_t epoch_after_retire = dev.retire_epoch();
    CHECK(epoch_after_retire >= kChurnCount + 2u);
    CHECK(dev.retired(kPinnedRetired));
    CHECK(dev.retired(kReRetired));
    CHECK(dev.retired(kChurnBase));
    CHECK(dev.retired(kChurnBase + kChurnCount - 1u));

    // Advance 50 presents: still well inside the 120-present window -> nothing pruned yet.
    for (uint64_t p = 1; p <= 50; ++p) {
        dev.advance_present_frame(p, enc);
    }
    CHECK(dev.retired(kChurnBase));
    CHECK(dev.retired(kChurnBase + kChurnCount - 1u));
    CHECK(dev.retired(kPinnedRetired));
    CHECK(dev.retired(kReRetired));

    // Re-register kReRetired at present 50, then re-retire it at present 100.
    dev.register_texture(kReRetired, make_tex_info(0x210000ull));
    CHECK(!dev.retired(kReRetired));
    for (uint64_t p = 51; p <= 100; ++p) {
        dev.advance_present_frame(p, enc);
    }
    dev.unregister_resource(kReRetired);
    CHECK(dev.retired(kReRetired));
    const uint64_t epoch_after_reretire = dev.retire_epoch();
    CHECK(epoch_after_reretire > epoch_after_retire);

    // Advance to present 119: still inside window for present-0 retirements.
    for (uint64_t p = 101; p <= 119; ++p) {
        dev.advance_present_frame(p, enc);
    }
    CHECK(dev.retired(kChurnBase));
    CHECK(dev.retired(kReRetired));

    // Advance to present 120: periodic prune runs!
    // * All 2,500 churn IDs (retired at 0) are pruned.
    // * kPinnedRetired is STILL pinned by `list`, so it MUST remain retired.
    // * kReRetired was re-retired at 100 (window expires at 220), so it MUST remain retired.
    dev.advance_present_frame(120, enc);
    CHECK(dev.retire_epoch() == epoch_after_reretire);  // strictly monotonic
    CHECK(!dev.retired(kChurnBase));
    CHECK(!dev.retired(kChurnBase + kChurnCount - 1u));
    CHECK(dev.retired(kPinnedRetired));
    CHECK(dev.retired(kReRetired));

    const prune::MemoryFootprint fp120 = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp120.retired_resources == 2u);
    CHECK(fp120.retired_buckets <= prune::kHashBucketTrimFloor);
    const prune::PruneStats st120 = prune::StateBridgePruner::stats(dev);
    CHECK(st120.retired_pruned == kChurnCount);

    // Unpin kPinnedRetired by submitting `list`, then advance past present 240.
    list.mark_submitted();
    CHECK(!dev.is_resource_recorded(kPinnedRetired));
    for (uint64_t p = 121; p <= 240; ++p) {
        dev.advance_present_frame(p, enc);
    }
    CHECK(dev.retire_epoch() == epoch_after_reretire);
    CHECK(!dev.retired(kPinnedRetired));
    CHECK(!dev.retired(kReRetired));
    const prune::MemoryFootprint fp240 = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp240.retired_resources == 0u);
    CHECK(fp240.retired_queue == 0u);
    CHECK(fp240.retired_buckets <= prune::kHashBucketTrimFloor);

    // Verify all 10 live textures survived completely intact.
    for (uint32_t i = 0; i < kLiveCount; ++i) {
        bridge::TextureInfo info{};
        CHECK(dev.texture_info(kLiveBase + i, &info));
        CHECK(!dev.retired(kLiveBase + i));
    }
}

// 3. resource_last_use_ immediate cleanup on destroy + periodic pruning of orphaned IDs
//    while preserving 100% of live registered textures and buffers.
void test_resource_last_use_bounds_and_live_preservation() {
    d3d::DescriptorHeapRegistry heaps;
    std::atomic<uint32_t> next_id{1};
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&] { return next_id.fetch_add(1); };
    bridge::StateBridgeDevice dev(heaps, opts);
    gpu::CommandEncoder enc;

    // Live registered textures & buffers.
    constexpr uint32_t kLiveTexBase = 100;
    constexpr uint32_t kLiveBufBase = 200;
    constexpr uint32_t kLiveCount = 20;
    std::vector<uint64_t> expected_tex_ticks(kLiveCount);
    std::vector<uint64_t> expected_buf_ticks(kLiveCount);
    for (uint32_t i = 0; i < kLiveCount; ++i) {
        dev.register_texture(kLiveTexBase + i, make_tex_info(0x100000ull + i * 0x10000ull));
        dev.register_buffer(kLiveBufBase + i, 0x2000000ull + i * 0x10000ull, 4096);
        dev.note_resource_used(kLiveTexBase + i);
        expected_tex_ticks[i] = dev.resource_last_use_tick(kLiveTexBase + i);
        dev.note_resource_used(kLiveBufBase + i);
        expected_buf_ticks[i] = dev.resource_last_use_tick(kLiveBufBase + i);
        CHECK(expected_tex_ticks[i] != 0u);
        CHECK(expected_buf_ticks[i] != 0u);
    }

    // 2,000 bind groups / transient IDs destroyed via deferred destroy -> immediately erased on flush.
    for (uint32_t id = 50000; id < 52000; ++id) {
        dev.note_resource_used(id);
        dev.defer_destroy_resource(id);
    }
    dev.advance_present_frame(1, enc);
    CHECK(dev.resource_last_use_tick(50000) == 0u);
    CHECK(dev.resource_last_use_tick(51999) == 0u);

    // 6,000 orphaned unregistered IDs touched without explicit destroy -> pruned after periodic window.
    for (uint32_t id = 60000; id < 66000; ++id) {
        dev.note_resource_used(id);
    }
    const prune::MemoryFootprint fp_peak = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp_peak.resource_last_use >= 6000u + kLiveCount * 2u);

    // Advance across 300 presents (past 2 periodic windows + backlog drain frames).
    for (uint64_t p = 2; p <= 300; ++p) {
        dev.advance_present_frame(p, enc);
    }

    const prune::MemoryFootprint fp_after = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp_after.resource_last_use == kLiveCount * 2u);
    CHECK(fp_after.resource_last_use_buckets <= prune::kHashBucketTrimFloor);
    CHECK(prune::StateBridgePruner::stats(dev).last_use_pruned >= 6000u);

    // Every single live registered texture & buffer kept its exact original tick!
    for (uint32_t i = 0; i < kLiveCount; ++i) {
        CHECK(dev.resource_last_use_tick(kLiveTexBase + i) == expected_tex_ticks[i]);
        CHECK(dev.resource_last_use_tick(kLiveBufBase + i) == expected_buf_ticks[i]);
    }
}

// 4. device_shared_by_resource_ compacts dead links, trims bloated per-resource vectors,
//    and preserves active shared bind groups.
void test_device_shared_by_resource_compaction() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::DescriptorHeap* srv_heap = nullptr;
    CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 4096, true}, &srv_heap) == d3d::Status::Ok);

    std::atomic<uint32_t> next_id{1};
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&] { return next_id.fetch_add(1); };
    opts.share_bind_groups = true;
    opts.defer_device_object = [](uint32_t, gpu::CommandEncoder&) {};
    bridge::StateBridgeDevice dev(heaps, opts);

    constexpr uint64_t kCsShader = 0xC001ull;
    dev.register_shader_module(kCsShader, dev.allocate_id());
    dev.register_pipeline_layout(kCsShader, 0, make_srv2_compute_layout(0xA1ull, 0xB1ull));
    const d3d::RootSignature sig = make_table_root_signature();
    pso::D3D12ComputePsoDesc cs_desc{};
    cs_desc.cs = kCsShader;
    auto cs_pso = dev.create_compute_pipeline_state(cs_desc, &sig);
    CHECK(cs_pso != nullptr);

    // Long-lived texture at slot 0 + 1,500 churn textures at slot 1 (driving > 32 shared groups
    // onto kPersistentTex so stale_shared_resource_links_ accumulates and vector capacity bloats).
    const uint32_t kPersistentTex = dev.allocate_id();
    const uint32_t kLivePartnerTex = dev.allocate_id();
    dev.register_texture(kPersistentTex, make_tex_info(0x300000ull));
    dev.register_texture(kLivePartnerTex, make_tex_info(0x310000ull));

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(dev, enc);

    auto write_srv = [&](uint32_t slot, uint32_t tex_id) {
        d3d::ViewDescriptor vd{};
        vd.kind = d3d::DescriptorKind::Srv;
        vd.resource_id = tex_id;
        vd.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
        vd.dimension = d3d::ViewDimension::Texture2D;
        vd.mip_levels = 1;
        CHECK(srv_heap->write_view(slot, vd));
    };

    // Keep one live shared bind group over (kPersistentTex, kLivePartnerTex).
    write_srv(0, kPersistentTex);
    write_srv(1, kLivePartnerTex);

    std::vector<uint32_t> churn_texs;
    churn_texs.reserve(1500);
    list.Reset(nullptr);
    d3d::DescriptorHeap* heap_arr[] = {srv_heap};
    CHECK(list.SetDescriptorHeaps(1, heap_arr) == d3d::Status::Ok);
    list.SetComputePipelineState(cs_pso.get());
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);

    // Record live pair at table offset 0.
    CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);

    // Record 1,500 distinct shared bind groups sharing kPersistentTex at slot 0.
    for (uint32_t i = 0; i < 1500; ++i) {
        const uint32_t tid = dev.allocate_id();
        dev.register_texture(tid, make_tex_info(0x4000000ull + uint64_t{i} * 0x10000ull));
        churn_texs.push_back(tid);
        const uint32_t base = 2u + i * 2u;
        write_srv(base, kPersistentTex);
        write_srv(base + 1u, tid);
        CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(base)) == d3d::Status::Ok);
        list.Dispatch(1, 1, 1);
    }
    list.Close();
    list.mark_submitted();

    const prune::MemoryFootprint fp_peak = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp_peak.shared_by_resource >= 1500u);
    CHECK(fp_peak.shared_by_resource_vec_cap >= 1500u);

    // Unregister all 1,500 churn textures, reset list (releasing refs), and advance past prune cadence.
    dev.unregister_resources(churn_texs);
    list.Reset(nullptr);
    // Re-bind ONLY the live pair so kPersistentTex + kLivePartnerTex remain active.
    CHECK(list.SetDescriptorHeaps(1, heap_arr) == d3d::Status::Ok);
    list.SetComputePipelineState(cs_pso.get());
    CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
    CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Close();
    list.mark_submitted();

    for (uint64_t p = 1; p <= 120; ++p) {
        dev.advance_present_frame(p, enc);
    }

    const prune::MemoryFootprint fp_after = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp_after.shared_by_resource == 2u);  // kPersistentTex + kLivePartnerTex only!
    CHECK(fp_after.shared_by_resource_vec_cap <= prune::kSharedVecCapTrimFloor * 2u);
    CHECK(fp_after.shared_by_resource_buckets <= prune::kHashBucketTrimFloor);
    CHECK(dev.device_shared_bind_group_count() >= 1u);
}

// 5. views_ / view_live_ tail-trimming, lowest-ID-first reuse, swapchain alias cleanup,
//    and const ViewRecord* pointer stability.
void test_views_tail_trim_and_pointer_stability() {
    d3d::DescriptorHeapRegistry heaps;
    std::atomic<uint32_t> next_id{1};
    bridge::BridgeOptions opts{};
    opts.id_allocator = [&] { return next_id.fetch_add(1); };
    bridge::StateBridgeDevice dev(heaps, opts);
    gpu::CommandEncoder enc;

    auto make_view = [](uint32_t tex_id, uint32_t res_id) {
        bridge::ViewRecord r{};
        r.texture_id = tex_id;
        r.resource_id = res_id;
        r.view.format = static_cast<uint8_t>(pso::WgpuTextureFormat::Rgba8Unorm);
        r.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        r.view.aspect = static_cast<uint8_t>(pso::WgpuTextureAspect::All);
        r.view.mip_level_count = 1;
        r.view.array_layer_count = 1;
        return r;
    };

    // Intern 5 long-lived views at low IDs and record their exact pointers.
    std::vector<uint32_t> live_view_ids;
    std::vector<const bridge::ViewRecord*> live_ptrs;
    for (uint32_t i = 0; i < 5; ++i) {
        const uint32_t tex_id = 100u + i;
        dev.register_texture(tex_id, make_tex_info(0x100000ull + i * 0x10000ull));
        const uint32_t vid = dev.test_intern_view(make_view(tex_id, tex_id));
        CHECK(vid == i + 1u);
        live_view_ids.push_back(vid);
        live_ptrs.push_back(dev.view(vid));
        CHECK(live_ptrs.back() != nullptr);
    }

    // Intern 2,000 transient swapchain-aliased views (texture_id = kGpuSwapchainTextureId, resource_id = transient).
    std::vector<uint32_t> transient_texs;
    transient_texs.reserve(2000);
    for (uint32_t i = 0; i < 2000; ++i) {
        const uint32_t tid = 10000u + i;
        dev.register_texture(tid, make_tex_info(0x5000000ull + uint64_t{i} * 0x10000ull));
        transient_texs.push_back(tid);
        const uint32_t vid = dev.test_intern_view(make_view(kGpuSwapchainTextureId, tid));
        CHECK(vid > 5u);
    }
    const prune::MemoryFootprint fp_peak = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp_peak.views_size == 2005u);
    CHECK(fp_peak.view_live_size == 2005u);

    // Unregister all 2,000 transient textures: watermark pruning fires right in unregister_resources!
    dev.unregister_resources(transient_texs);
    const prune::MemoryFootprint fp_trimmed = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp_trimmed.live_views == 5u);
    CHECK(fp_trimmed.views_size == 5u);
    CHECK(fp_trimmed.view_live_size == 5u);
    CHECK(fp_trimmed.free_views_size == 0u);
    CHECK(fp_trimmed.views_by_texture == 5u);  // dead kGpuSwapchainTextureId alias links pruned too!
    CHECK(fp_trimmed.views_by_texture_buckets <= prune::kHashBucketTrimFloor);

    // Every live view preserved its EXACT ViewRecord* pointer and contents!
    for (uint32_t i = 0; i < 5; ++i) {
        const bridge::ViewRecord* p = dev.view(live_view_ids[i]);
        CHECK(p == live_ptrs[i]);
        CHECK(p != nullptr && p->texture_id == 100u + i);
    }

    // Lowest-ID-first compaction test: allocate 1,200 views, free the middle 1..1199 leaving #1200 live,
    // prune (sorts free_views_ descending), allocate 10 views (must take lowest IDs 6..15), then retire #1200.
    std::vector<uint32_t> batch;
    batch.reserve(1200);
    for (uint32_t i = 0; i < 1200; ++i) {
        const uint32_t tid = 30000u + i;
        dev.register_texture(tid, make_tex_info(0x8000000ull + uint64_t{i} * 0x10000ull));
        batch.push_back(tid);
        CHECK(dev.test_intern_view(make_view(tid, tid)) > 5u);
    }
    const uint32_t tail_tex = batch.back();
    batch.pop_back();
    dev.unregister_resources(batch);  // watermark (>1024 free views) sorts free_views_ descending
    for (uint32_t i = 0; i < 10; ++i) {
        const uint32_t tid = 40000u + i;
        dev.register_texture(tid, make_tex_info(0x9000000ull + uint64_t{i} * 0x10000ull));
        const uint32_t reused_id = dev.test_intern_view(make_view(tid, tid));
        CHECK(reused_id == 6u + i);  // lowest free slots reused first!
    }
    // Now retiring the single tail texture allows the entire 1,190-slot tail to collapse!
    dev.unregister_resource(tail_tex);
    prune::StateBridgePruner::prune_now(dev, /*force=*/true);
    const prune::MemoryFootprint fp_collapsed = prune::StateBridgePruner::inspect_footprint(dev);
    CHECK(fp_collapsed.live_views == 15u);
    CHECK(fp_collapsed.views_size == 15u);
    CHECK(fp_collapsed.view_live_size == 15u);
    CHECK(fp_collapsed.free_views_size == 0u);
    for (uint32_t i = 0; i < 5; ++i) {
        CHECK(dev.view(live_view_ids[i]) == live_ptrs[i]);
    }
}

// 6. High-water trimming on CommandListBridge::Reset() and CommandList::reset() with
//    zero-alloc steady-state verification.
struct MemoryTableSlotSource final : public d3d::DescriptorSlotSource {
    std::vector<uint32_t> slot_tex_ids;

    bool reads(const d3d::DescriptorHeap&) const override { return true; }
    bool snapshot(const d3d::DescriptorHeap&, uint32_t first, uint32_t count,
                  std::vector<uint8_t>* out) const override {
        out->resize(size_t{count} * sizeof(uint32_t), 0u);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t idx = first + i;
            const uint32_t v = idx < slot_tex_ids.size() ? slot_tex_ids[idx] : 0u;
            std::memcpy(out->data() + size_t{i} * sizeof(uint32_t), &v, sizeof(v));
        }
        return true;
    }
    d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t index,
                             d3d::DescriptorRangeType range) const override {
        d3d::ViewDescriptor vd{};
        if (range != d3d::DescriptorRangeType::Srv || index >= slot_tex_ids.size() || slot_tex_ids[index] == 0u) {
            return vd;
        }
        vd.kind = d3d::DescriptorKind::Srv;
        vd.resource_id = slot_tex_ids[index];
        vd.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
        vd.dimension = d3d::ViewDimension::Texture2D;
        vd.mip_levels = 1;
        return vd;
    }
    bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
};

void test_command_list_bridge_and_guest_cmdlist_trim() {
    // Part A: CommandListBridge memory_groups_ / memory_group_index_ / recorded_resources_ / pinned_budget_bgs_.
    {
        d3d::DescriptorHeapRegistry heaps;
        d3d::DescriptorHeap* srv_heap = nullptr;
        CHECK(heaps.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 6000, true}, &srv_heap) == d3d::Status::Ok);

        MemoryTableSlotSource slot_src;
        slot_src.slot_tex_ids.resize(6000, 0u);

        std::atomic<uint32_t> next_id{1};
        bridge::BridgeOptions opts{};
        opts.id_allocator = [&] { return next_id.fetch_add(1); };
        opts.slot_source = &slot_src;
        bridge::StateBridgeDevice dev(heaps, opts);

        constexpr uint64_t kCsShader = 0xC002ull;
        dev.register_shader_module(kCsShader, dev.allocate_id());
        dev.register_pipeline_layout(kCsShader, 0, make_srv2_compute_layout(0xA2ull, 0xB2ull));
        const d3d::RootSignature sig = make_table_root_signature();
        pso::D3D12ComputePsoDesc cs_desc{};
        cs_desc.cs = kCsShader;
        auto cs_pso = dev.create_compute_pipeline_state(cs_desc, &sig);
        CHECK(cs_pso != nullptr);

        for (uint32_t i = 0; i < 2400; ++i) {
            const uint32_t tid = dev.allocate_id();
            dev.register_texture(tid, make_tex_info(0x10000000ull + uint64_t{i} * 0x10000ull));
            slot_src.slot_tex_ids[i * 2u] = tid;
            slot_src.slot_tex_ids[i * 2u + 1u] = tid;
        }

        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(dev, enc);
        d3d::DescriptorHeap* heap_arr[] = {srv_heap};

        auto record_n = [&](uint32_t count) {
            enc.clear_and_trim(prune::kListEncoderByteFloor);
            list.Reset(nullptr);
            CHECK(list.SetDescriptorHeaps(1, heap_arr) == d3d::Status::Ok);
            list.SetComputePipelineState(cs_pso.get());
            CHECK(list.SetComputeRootSignature(&sig) == d3d::Status::Ok);
            for (uint32_t i = 0; i < count; ++i) {
                CHECK(list.SetComputeRootDescriptorTable(0, srv_heap->gpu_handle(i * 2u)) == d3d::Status::Ok);
                list.Dispatch(1, 1, 1);
            }
            list.Close();
            list.mark_submitted();
        };

        // Spike recording: 2,200 distinct memory-backed bind groups.
        record_n(2200);
        const prune::CommandListBridgeCapacities peak = prune::StateBridgePruner::inspect_bridge_capacities(list);
        CHECK(peak.memory_groups_cap >= 2200u);
        CHECK(peak.pinned_budget_cap >= 2200u);
        CHECK(peak.memory_group_index_buckets >= 2200u);

        // First steady recording (32 groups): Reset #1 clears the 2200 spike (keeps peak for 1 turn),
        // records 32 groups, then Reset #2 trims excess down to floor!
        record_n(32);
        list.Reset(nullptr);
        const prune::CommandListBridgeCapacities trimmed = prune::StateBridgePruner::inspect_bridge_capacities(list);
        CHECK(trimmed.memory_groups_cap == prune::kCmdListEntryFloor);
        CHECK(trimmed.pinned_budget_cap == prune::kCmdListEntryFloor);
        CHECK(trimmed.memory_group_index_buckets < peak.memory_group_index_buckets);
        CHECK(trimmed.recorded_resources_buckets < peak.recorded_resources_buckets);

        // 10 consecutive steady-state recordings of 32 groups must be 100% zero-alloc!
        const void* steady_mg_ptr = trimmed.memory_groups_data;
        const size_t steady_mg_cap = trimmed.memory_groups_cap;
        const void* steady_pin_ptr = trimmed.pinned_budget_data;
        const size_t steady_pin_cap = trimmed.pinned_budget_cap;
        list.Close();
        for (int frame = 0; frame < 10; ++frame) {
            record_n(32);
            const prune::CommandListBridgeCapacities cur = prune::StateBridgePruner::inspect_bridge_capacities(list);
            CHECK(cur.memory_groups_data == steady_mg_ptr);
            CHECK(cur.memory_groups_cap == steady_mg_cap);
            CHECK(cur.pinned_budget_data == steady_pin_ptr);
            CHECK(cur.pinned_budget_cap == steady_pin_cap);
        }
    }

    // Part B: d3d12_guest::CommandList::reset() trims encoder_ (and pinned_/deferred_) after a multi-MiB spike
    // and keeps steady-state recording 100% zero-alloc.
    {
        os::VirtualMemoryArena arena;
        com::reset_com_bridge();
        com::set_guest_memory(&arena);

        {
            dg::DeviceOptions dev_opts{};
            auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), dev_opts);
            CHECK(device);

            dg::GuestResourceDesc buf_desc{};
            buf_desc.Dimension = dg::ResourceDimension::Buffer;
            buf_desc.Width = 4096;
            buf_desc.Height = 1;
            buf_desc.DepthOrArraySize = 1;
            buf_desc.MipLevels = 1;
            buf_desc.SampleCount = 1;
            buf_desc.Layout = 1;  // row-major

            auto make_buf = [&](uint32_t heap_type) {
                dg::Resource::Placement p{};
                p.heap.Type = heap_type;
                auto res = com::create_object<dg::Resource>(
                    com::implements(dg::kID3D12Resource), device, buf_desc, p, 0u);
                CHECK(res && res->initialize());
                return res;
            };
            auto src_buf = make_buf(dg::HeapType::Upload);
            auto dst_buf = make_buf(dg::HeapType::Default);
            auto dst_buf2 = make_buf(dg::HeapType::Default);
            auto cmd_list = com::create_object<dg::CommandList>(
                com::implements(dg::kID3D12GraphicsCommandList), device, 0u);
            CHECK(cmd_list);

            const auto src_arg = com::InterfaceArg<dg::IResourceHost>::resolve(
                src_buf->interface_pointer(dg::kID3D12Resource));
            const auto dst_arg = com::InterfaceArg<dg::IResourceHost>::resolve(
                dst_buf->interface_pointer(dg::kID3D12Resource));
            const auto dst2_arg = com::InterfaceArg<dg::IResourceHost>::resolve(
                dst_buf2->interface_pointer(dg::kID3D12Resource));
            CHECK(src_arg && dst_arg && dst2_arg);

            // Spike #1: 4,000 CPU-sourced deferred CopyBufferRegion calls (grows deferred_ & deferred_meta).
            cmd_list->reset(nullptr);
            for (int i = 0; i < 4000; ++i) {
                cmd_list->CopyBufferRegion(dst_arg, 0, src_arg, 0, 256);
            }
            CHECK(cmd_list->Close() == dg::kSOk);

            // Spike #2: 45,000 GPU-to-GPU CopyBufferRegion calls (grows encoder_ past 2 MiB).
            cmd_list->reset(nullptr);
            for (int i = 0; i < 45000; ++i) {
                cmd_list->CopyBufferRegion(dst2_arg, 0, dst_arg, 0, 64);
            }
            CHECK(cmd_list->Close() == dg::kSOk);
            const size_t peak_enc_cap = cmd_list->encoder().capacity();
            CHECK(peak_enc_cap >= (size_t{2} << 20));

            // Reset #1 clears the spike; record a small steady-state frame (10 copies); Reset #2 trims to 256 KiB floor!
            cmd_list->reset(nullptr);
            for (int i = 0; i < 10; ++i) {
                cmd_list->CopyBufferRegion(dst2_arg, 0, dst_arg, 0, 64);
            }
            CHECK(cmd_list->Close() == dg::kSOk);
            cmd_list->reset(nullptr);
            CHECK(cmd_list->encoder().capacity() == prune::kListEncoderByteFloor);
            const uint8_t* steady_enc_ptr = cmd_list->encoder().data();
            CHECK(cmd_list->Close() == dg::kSOk);

            // 10 steady-state frames must stay 100% zero-alloc on encoder_ (exact same data pointer).
            for (int frame = 0; frame < 10; ++frame) {
                cmd_list->reset(nullptr);
                for (int i = 0; i < 10; ++i) {
                    cmd_list->CopyBufferRegion(dst2_arg, 0, dst_arg, 0, 64);
                }
                CHECK(cmd_list->encoder().data() == steady_enc_ptr);
                CHECK(cmd_list->encoder().capacity() == prune::kListEncoderByteFloor);
                CHECK(cmd_list->Close() == dg::kSOk);
            }
        }
        com::reset_com_bridge();
    }
}

}  // namespace

int main() {
    test_trim_helpers();
    test_retired_resources_window_and_monotonic_epoch();
    test_resource_last_use_bounds_and_live_preservation();
    test_device_shared_by_resource_compaction();
    test_views_tail_trim_and_pointer_stability();
    test_command_list_bridge_and_guest_cmdlist_trim();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_state_bridge_memory_bounds: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_state_bridge_memory_bounds: all checks passed\n");
    return 0;
}

// Unit tests for Phase 1 RT TLAS zero-pointer fix (#2419):
//  - GFX10.3 BVH descriptor encoding in descriptor_words::view_words for ViewDimension 11
//  - rt_tlas_descriptor::is_bvh_descriptor_words positive & negative cases
//  - rt_residency::FaultTracker::consume skipping page 0 while staging page >= 1
//  - rt_bvh::prelude_wgsl() guarding page == 0u and zero-base BVH descriptors
//  - d3d12_guest::Device::MemorySlotSource::view relocating BVH descriptor words on an Srv slot

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/descriptor_heap.h"
#include "gpu/descriptor_words.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/rt_arena.h"
#include "gpu/rt_bvh.h"
#include "gpu/rt_residency.h"
#include "gpu/rt_tlas_descriptor.h"
#include "gpu/state_bridge.h"
#include "guest/com_bridge.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_rt_tlas_descriptors.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace bridge = playgta6::gpu::bridge;
namespace com = playgta6::guest::com;
namespace d3d = playgta6::gpu::d3d12_state;
namespace dg = playgta6::gpu::d3d12_guest;
namespace hw = playgta6::gpu::gfx10;
namespace os = playgta6::os;
namespace rt_arena = playgta6::gpu::rt_arena;
namespace rt_bvh = playgta6::gpu::rt_bvh;
namespace rt_residency = playgta6::gpu::rt_residency;
namespace rt_tlas = playgta6::gpu::rt_tlas_descriptor;

bool all_zero(const uint32_t w[8]) {
    for (int i = 0; i < 8; ++i) {
        if (w[i] != 0u) return false;
    }
    return true;
}

void test_view_words_raytracing_acceleration_structure() {
    d3d::DescriptorHeapRegistry heaps;
    bridge::StateBridgeDevice device(heaps);

    // 1) Non-zero 40-bit VA (above 4 GiB, 256-byte aligned) encodes valid GFX10.3 BVH4 words.
    constexpr uint64_t kTlasVa = 0x0000'0012'3456'0000ull;
    d3d::ViewDescriptor v{};
    v.kind = d3d::DescriptorKind::Srv;
    v.dimension = static_cast<uint8_t>(rt_tlas::kViewDimensionRaytracingAccelerationStructure);
    v.resource_id = 0u;  // D3D12 acceleration structure SRVs have pResource == nullptr
    v.first_element_or_address = kTlasVa;

    uint32_t w[8] = {};
    CHECK(bridge::view_words(device, v, w) == bridge::WordsStatus::Ok);
    CHECK(w[0] == static_cast<uint32_t>((kTlasVa & rt_bvh::kAddressMask) >> 8));
    CHECK((w[1] & 0xffu) == 0u);
    CHECK((w[1] >> 31) == 1u);  // sort_boxes enabled
    CHECK(w[2] == rt_tlas::kBvhMaxSizeWord2);
    CHECK((w[3] >> 28) == rt_tlas::kBvhDescriptorType);
    CHECK((w[3] & (1u << 24)) != 0u);  // return_barycentrics
    CHECK(w[4] == 0u && w[5] == 0u && w[6] == 0u && w[7] == 0u);
    CHECK(rt_tlas::is_bvh_descriptor_words(w));

    // Classified as non-V#/non-T# by gfx10::classify_slot so decode_view_words returns NotDescriptor.
    CHECK(hw::classify_slot(w) == hw::SlotContent::Unknown);
    d3d::ViewDescriptor decoded{};
    CHECK(bridge::decode_view_words(device, w, d3d::DescriptorRangeType::Srv, &decoded) ==
          bridge::DecodeStatus::NotDescriptor);

    // 2) High 40-bit VA near top of 40-bit space.
    constexpr uint64_t kHighVa = 0x0000'00ff'8000'1200ull;
    v.first_element_or_address = kHighVa;
    CHECK(bridge::view_words(device, v, w) == bridge::WordsStatus::Ok);
    CHECK(w[0] == 0xff800012u);
    CHECK((w[1] >> 31) == 1u);
    CHECK(w[2] == 0x03ffffffu);
    CHECK((w[3] >> 28) == 8u);
    CHECK(rt_tlas::is_bvh_descriptor_words(w));

    // 3) Zero VA -> Null status and all-zero words.
    v.first_element_or_address = 0ull;
    w[0] = 0xdeadbeefu;
    CHECK(bridge::view_words(device, v, w) == bridge::WordsStatus::Null);
    CHECK(all_zero(w));

    // 4) Sub-256-byte VA (base256 == 0) -> Null status and all-zero words.
    v.first_element_or_address = 0x40ull;
    CHECK(bridge::view_words(device, v, w) == bridge::WordsStatus::Null);
    CHECK(all_zero(w));

    // 5) UAV with dimension 11 does not encode BVH words.
    v.kind = d3d::DescriptorKind::Uav;
    v.first_element_or_address = kTlasVa;
    CHECK(bridge::view_words(device, v, w) == bridge::WordsStatus::Null);
    CHECK(all_zero(w));
}

void test_is_bvh_descriptor_words() {
    uint32_t w[8] = {};

    // Positive: encode_tlas_bvh_words output.
    CHECK(rt_tlas::encode_tlas_bvh_words(0x0010'0000ull, w));
    CHECK(rt_tlas::is_bvh_descriptor_words(w));

    // Positive: rt_bvh::make_bvh_desc output (both sort_boxes = false and true).
    std::memset(w, 0, sizeof(w));
    rt_bvh::make_bvh_desc(0x0002'0000ull, false, w);
    CHECK(rt_tlas::is_bvh_descriptor_words(w));

    std::memset(w, 0, sizeof(w));
    rt_bvh::make_bvh_desc(0x0002'0000ull, true, w);
    CHECK(rt_tlas::is_bvh_descriptor_words(w));

    // Positive: base bits only in w[1][7:0] (w[0] == 0).
    const uint32_t hi_base[8] = {0u, 0x00000001u, 0u, 0x80000000u, 0u, 0u, 0u, 0u};
    CHECK(rt_tlas::is_bvh_descriptor_words(hi_base));

    // Negative: nullptr and all-zero.
    CHECK(!rt_tlas::is_bvh_descriptor_words(nullptr));
    const uint32_t zeros[8] = {};
    CHECK(!rt_tlas::is_bvh_descriptor_words(zeros));

    // Negative: type 8 with zero base address (even when sort bit 31 and size word are set).
    const uint32_t zero_base_bvh[8] = {0u, 0x80000000u, 0x03ffffffu, 0x81000000u, 0u, 0u, 0u, 0u};
    CHECK(!rt_tlas::is_bvh_descriptor_words(zero_base_bvh));

    // Negative: non-type-8 words (V# buffer type 0, Tex2D type 9, Tex3D type 10, MSAA array type 15).
    const uint32_t buf_vsharp[8] = {0x00100000u, 0x00100000u, 256u, 0x0002403cu, 0u, 0u, 0u, 0u};
    CHECK(!rt_tlas::is_bvh_descriptor_words(buf_vsharp));

    const uint32_t tex2d_tsharp[8] = {0x00100000u, 0x00100000u, 0x80000000u, 0x90000000u, 0u, 0u, 0u, 0u};
    CHECK(!rt_tlas::is_bvh_descriptor_words(tex2d_tsharp));

    const uint32_t tex3d_tsharp[8] = {0x00100000u, 0u, 0x80000000u, 0xa0000000u, 0u, 0u, 0u, 0u};
    CHECK(!rt_tlas::is_bvh_descriptor_words(tex3d_tsharp));

    const uint32_t msaa_tsharp[8] = {0x00100000u, 0u, 0x80000000u, 0xf0000000u, 0u, 0u, 0u, 0u};
    CHECK(!rt_tlas::is_bvh_descriptor_words(msaa_tsharp));
}

void test_fault_tracker_skips_null_page_zero() {
    rt_arena::Arena arena(1, 16);
    rt_residency::FaultTracker tracker;
    uint32_t w[rt_residency::kStatsWords] = {};

    // 1) Page 0 only (v == 1u -> page == 0): must NOT call arena.ensure_page(0), but still return true
    //    so the caller clears words[1..31].
    w[0] = 3u;
    w[1] = 2u;
    w[2] = 1u;  // page 0
    w[3] = 0u;  // reserved slot not yet written
    CHECK(tracker.consume(w, rt_residency::kStatsWords, arena));
    CHECK(!arena.is_resident(0u));
    CHECK(arena.take_uploads().empty());
    CHECK(tracker.stats().faults == 3u);
    CHECK(tracker.stats().pages_serviced == 0u);
    CHECK(tracker.stats().pages_already_resident == 0u);
    CHECK(tracker.stats().pages_unserviceable == 0u);

    // 2) Mixed batch: skips page 0 (v == 1u) while staging page >= 1 (v == 2u, v == 42u).
    std::memset(w, 0, sizeof(w));
    w[0] = 8u;
    w[1] = 5u;
    w[2] = 1u;   // page 0 -> skip
    w[3] = 2u;   // page 1 -> stage
    w[4] = 1u;   // duplicate page 0 -> skip
    w[5] = 42u;  // page 41 -> stage
    w[6] = 0u;   // reserved slot -> skip
    CHECK(tracker.consume(w, rt_residency::kStatsWords, arena));
    CHECK(!arena.is_resident(0u));
    CHECK(arena.is_resident(1u));
    CHECK(arena.is_resident(41u));
    CHECK(tracker.stats().faults == 8u);
    CHECK(tracker.stats().pages_serviced == 2u);
    CHECK(tracker.stats().pages_unserviceable == 0u);
    CHECK(arena.take_uploads().size() == 2u);
}

void test_prelude_wgsl_null_page_and_zero_desc_guards() {
    const std::string wgsl = rt_bvh::prelude_wgsl();

    // 1) pg6_resolve guards page == 0u and returns 0u before pg6_fault.
    const size_t resolve_pos = wgsl.find("fn pg6_resolve(addr: vec2<u32>) -> u32");
    CHECK(resolve_pos != std::string::npos);
    const size_t resolve_end = wgsl.find("fn pg6_read_resolved(", resolve_pos);
    CHECK(resolve_end != std::string::npos);
    const std::string resolve_body = wgsl.substr(resolve_pos, resolve_end - resolve_pos);
    const size_t page0_guard = resolve_body.find("if (page == 0u)");
    const size_t first_fault = resolve_body.find("pg6_fault(page)");
    CHECK(page0_guard != std::string::npos);
    CHECK(first_fault != std::string::npos);
    CHECK(page0_guard < first_fault);

    // 2) pg6_bvh_intersect guards zero-base BVH descriptor before pg6_resolve while preserving BVH64.
    const size_t isect_pos = wgsl.find("fn pg6_bvh_intersect(");
    CHECK(isect_pos != std::string::npos);
    const std::string isect_body = wgsl.substr(isect_pos);
    const size_t desc_guard = isect_body.find("(desc.x | (desc.y & 0xffu)) == 0u");
    const size_t first_resolve = isect_body.find("pg6_resolve(addr)");
    CHECK(desc_guard != std::string::npos);
    CHECK(first_resolve != std::string::npos);
    CHECK(desc_guard < first_resolve);
    CHECK(isect_body.find("((desc.w >> 28u) != 8u || node.y == 0u)") != std::string::npos);
}

void test_memory_slot_source_relocates_srv_bvh_words() {
    os::VirtualMemoryArena arena(os::kDefaultArenaBase, os::kDefaultGuestSpaceSize, os::ArenaPlacement::Anywhere);
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    const uint64_t heap_mem =
        arena.virtual_alloc(0, 64u << 10, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
    CHECK(heap_mem != 0);

    std::vector<uint8_t> captured;
    dg::DeviceOptions opts{};
    opts.defer_gpu_objects = false;
    opts.sink = [&captured](const uint8_t* bytes, size_t size) {
        captured.insert(captured.end(), bytes, bytes + size);
    };

    {
        dg::Device dev(std::move(opts));

        // Slot 0: real TLAS BVH descriptor produced by view_words for dimension 11.
        d3d::ViewDescriptor tlas_vd{};
        tlas_vd.kind = d3d::DescriptorKind::Srv;
        tlas_vd.dimension = static_cast<uint8_t>(rt_tlas::kViewDimensionRaytracingAccelerationStructure);
        tlas_vd.first_element_or_address = 0x0000'0024'6800'0000ull;

        uint32_t bvh_words[8] = {};
        CHECK(bridge::view_words(dev.state_bridge(), tlas_vd, bvh_words) == bridge::WordsStatus::Ok);
        CHECK(rt_tlas::is_bvh_descriptor_words(bvh_words));

        const uint32_t zero_words[8] = {};
        const uint32_t zero_base_bvh[8] = {0u, 0x80000000u, 0x03ffffffu, 0x81000000u, 0u, 0u, 0u, 0u};
        const uint32_t garbage_words[8] = {0x11223344u, 0x55667788u, 0x99aabbcdu, 0x12345678u, 0u, 0u, 0u, 0u};

        CHECK(com::write_guest(heap_mem + 0u * bridge::kViewSlotBytes, bvh_words, bridge::kViewSlotBytes));
        CHECK(com::write_guest(heap_mem + 1u * bridge::kViewSlotBytes, zero_words, bridge::kViewSlotBytes));
        CHECK(com::write_guest(heap_mem + 2u * bridge::kViewSlotBytes, zero_base_bvh, bridge::kViewSlotBytes));
        CHECK(com::write_guest(heap_mem + 3u * bridge::kViewSlotBytes, garbage_words, bridge::kViewSlotBytes));

        d3d::DescriptorHeapDesc hd{};
        hd.type = d3d::DescriptorHeapType::CbvSrvUav;
        hd.num_descriptors = 4;
        hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
        hd.cpu_address = heap_mem;
        d3d::DescriptorHeap* heap = nullptr;
        CHECK(dev.heaps().create_heap(hd, &heap) == d3d::Status::Ok);
        CHECK(heap != nullptr);

        const d3d::DescriptorSlotSource* slot_src = dev.state_bridge().options().slot_source;
        CHECK(slot_src != nullptr);
        CHECK(slot_src->reads(*heap));

        // Slot 0 (valid BVH words on Srv): relocated to a non-null Srv buffer view.
        const size_t mark = captured.size();
        const d3d::ViewDescriptor v0 = slot_src->view(*heap, 0, d3d::DescriptorRangeType::Srv);
        CHECK(v0.kind == d3d::DescriptorKind::Srv);
        CHECK(v0.dimension == d3d::ViewDimension::Buffer);
        CHECK(v0.resource_id != 0u);
        CHECK(v0.structure_byte_stride == 1u);
        CHECK((v0.first_element_or_address % bridge::kUniformOffsetAlignment) == 0u);
        CHECK(v0.num_elements_or_size == bridge::kViewSlotBytes);

        // Flush next_submission_ packets queued by relocate_storage_buffer into the device sink.
        playgta6::gpu::CommandEncoder flush_enc;
        dev.submit(flush_enc);

        // Verify a WriteBuffer packet uploaded the exact 32-byte BVH descriptor words to the home.
        bool saw_bvh_upload = false;
        size_t pos = mark;
        while (pos + sizeof(playgta6::GpuPacketHeader) <= captured.size()) {
            playgta6::GpuPacketHeader hdr{};
            std::memcpy(&hdr, captured.data() + pos, sizeof(hdr));
            const size_t pkt_bytes = sizeof(playgta6::GpuPacketHeader) + hdr.payload_bytes;
            if (pos + pkt_bytes > captured.size()) break;
            if (hdr.opcode == static_cast<uint16_t>(playgta6::GpuOpcode::WriteBuffer) &&
                hdr.payload_bytes >= sizeof(playgta6::GpuWriteBufferPayload) + bridge::kViewSlotBytes) {
                playgta6::GpuWriteBufferPayload wb{};
                std::memcpy(&wb, captured.data() + pos + sizeof(playgta6::GpuPacketHeader), sizeof(wb));
                if (wb.id == v0.resource_id && wb.dst_offset == v0.first_element_or_address &&
                    wb.data_len == bridge::kViewSlotBytes) {
                    const uint8_t* payload =
                        captured.data() + pos + sizeof(playgta6::GpuPacketHeader) + sizeof(wb);
                    if (std::memcmp(payload, bvh_words, bridge::kViewSlotBytes) == 0) {
                        saw_bvh_upload = true;
                    }
                }
            }
            pos += pkt_bytes;
        }
        CHECK(saw_bvh_upload);

        // Verify BindGroupCache::get_or_build (translate_view) accepts the relocated Srv view as non-null Buffer.
        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc rp{};
        rp.parameter_type = d3d::RootParameterType::DescriptorTable;
        rp.shader_visibility = d3d::ShaderVisibility::All;
        d3d::DescriptorRangeDesc range{};
        range.range_type = d3d::DescriptorRangeType::Srv;
        range.num_descriptors = 4;
        range.base_shader_register = 0;
        range.register_space = 0;
        range.offset_in_descriptors_from_table_start = 0;
        rp.ranges.push_back(range);
        rsd.parameters.push_back(rp);
        d3d::RootSignature rs;
        CHECK(d3d::RootSignature::build(rsd, &rs).ok());

        d3d::ShaderBinding sb{};
        sb.binding = 0;
        sb.register_class = d3d::DescriptorRangeType::Srv;
        sb.shader_register = 0;
        sb.register_space = 0;
        const d3d::ShaderBinding bindings[1] = {sb};

        const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, bindings, d3d::WebGpuStage::Compute);
        CHECK(plan.unresolved_count() == 0u);

        d3d::RootArgumentState args;
        CHECK(args.set_root_signature(d3d::BindPoint::Compute, &rs) == d3d::Status::Ok);
        d3d::DescriptorHeap* bound_heaps[1] = {heap};
        CHECK(args.set_descriptor_heaps(1, bound_heaps) == d3d::Status::Ok);
        CHECK(args.set_descriptor_table(d3d::BindPoint::Compute, 0, heap->gpu_handle(0)) == d3d::Status::Ok);

        d3d::BindGroupCache cache;
        cache.set_slot_source(slot_src);
        const d3d::BindGroupLookup lookup =
            cache.get_or_build(args, d3d::BindPoint::Compute, plan, 1u, nullptr, nullptr);
        CHECK(lookup.status == d3d::Status::Ok);
        CHECK(lookup.bind_group != nullptr);
        CHECK(lookup.bind_group->entries.size() == 1u);
        CHECK(lookup.bind_group->entries[0].kind == d3d::BindResourceKind::Buffer);
        CHECK(lookup.bind_group->entries[0].resource_id == v0.resource_id);
        CHECK(lookup.bind_group->entries[0].offset == v0.first_element_or_address);
        CHECK(lookup.bind_group->entries[0].size == bridge::kViewSlotBytes);

        // Negative slots (all-zero, zero-base type-8, non-BVH garbage) stay null on Srv.
        const d3d::ViewDescriptor v1 = slot_src->view(*heap, 1, d3d::DescriptorRangeType::Srv);
        CHECK(v1.resource_id == 0u);
        const d3d::ViewDescriptor v2 = slot_src->view(*heap, 2, d3d::DescriptorRangeType::Srv);
        CHECK(v2.resource_id == 0u);
        const d3d::ViewDescriptor v3 = slot_src->view(*heap, 3, d3d::DescriptorRangeType::Srv);
        CHECK(v3.resource_id == 0u);
    }

    com::set_guest_memory(nullptr);
    com::reset_com_bridge();
}

}  // namespace

int main() {
    test_view_words_raytracing_acceleration_structure();
    test_is_bvh_descriptor_words();
    test_fault_tracker_skips_null_page_zero();
    test_prelude_wgsl_null_page_and_zero_desc_guards();
    test_memory_slot_source_relocates_srv_bvh_words();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d test failure(s) in test_rt_tlas_descriptors\n", g_failures);
        return 1;
    }
    std::printf("test_rt_tlas_descriptors: OK\n");
    return 0;
}

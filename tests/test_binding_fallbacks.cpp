// Synthetic tests for the binding fallback table and the per-phase tables (gpu/binding_fallbacks.h,
// gpu/drop_table.h, gpu/phase_hash_counts.h).
#include <cstdio>
#include <string>

#include "gpu/binding_fallbacks.h"
#include "gpu/descriptor_heap.h"
#include "gpu/drop_table.h"
#include "gpu/dyn_index_join.h"
#include "gpu/native_exec/target_dump_model.h"
#include "gpu/stage_reflection.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_binding_fallbacks.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
using namespace playgta6::gpu::d3d12_guest;
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    CHECK(gpu_phase_for_draws(0) == 0 && gpu_phase_for_draws(9) == 1 && gpu_phase_for_draws(99) == 2 &&
          gpu_phase_for_draws(999) == 3 && gpu_phase_for_draws(5000) == 4);
    set_current_gpu_phase(0);
    BindingFallbackTable t;
    t.record(0xabc, BindingFallbackTable::Reason::Unresolved, false, 3);
    set_current_gpu_phase(3);
    t.record(0xabc, BindingFallbackTable::Reason::EmptySlot, false);
    t.record(0xdef, BindingFallbackTable::Reason::EmptySlot, true, 2);
    CHECK(t.tracked() == 2);
    const std::string d = t.detail_json();
    CHECK(has(d, "\"hash\": \"0x0000000000000abc\", \"draws\": 4, \"dispatches\": 0"));
    CHECK(has(d, "\"unresolved_entry\":3"));
    CHECK(has(d, "\"empty_slot\":1"));
    CHECK(has(d, "\"phases\": ["));
    CHECK(has(d, "{\"name\": \"draws_0\", \"tracked\": 1, \"draws\": 3, \"dispatches\": 0"));
    CHECK(has(d, "{\"name\": \"draws_100_999\", \"tracked\": 2, \"draws\": 1, \"dispatches\": 2"));
    CHECK(!has(d, "draws_1_9"));  // empty phases are omitted

    // Bounded per phase and overall: hashes past the cap land in "other".
    BindingFallbackTable b;
    set_current_gpu_phase(1);
    for (uint64_t i = 1; i <= BindingFallbackTable::kMaxHashes + 10; ++i) {
        b.record(i, BindingFallbackTable::Reason::EmptySlot, false);
    }
    CHECK(b.tracked() == BindingFallbackTable::kMaxHashes);
    const std::string bd = b.detail_json();
    CHECK(has(bd, "\"other\": {\"draws\": 10, \"dispatches\": 0"));
    CHECK(has(bd, "{\"name\": \"draws_1_9\", \"tracked\": 512, \"draws\": 522, \"dispatches\": 0, \"evicted\": 10"));

    // A hash that shows up after the phase table filled still makes the phase's top entries.
    for (uint64_t i = 0; i < 300; ++i) {
        b.record(0xfeed, BindingFallbackTable::Reason::Unresolved, true);
        b.record(0x20000 + i, BindingFallbackTable::Reason::EmptySlot, false);
    }
    CHECK(has(b.detail_json(), "\"entries\": [{\"hash\": \"0x000000000000feed\", \"draws\": 0, \"dispatches\": 300"));
    b.reset();
    CHECK(b.tracked() == 0 && has(b.detail_json(), "\"phases\": []"));

    // The drop table carries the same phase split.
    DropTable dt;
    set_current_gpu_phase(2);
    dt.record(0x1, DropTable::Reason::RectList, false, 4);
    set_current_gpu_phase(4);
    dt.record(0x1, DropTable::Reason::Bridge, true);
    const std::string dd = dt.detail_json();
    CHECK(has(dd, "{\"name\": \"draws_10_99\", \"tracked\": 1, \"draws\": 4, \"dispatches\": 0"));
    CHECK(has(dd, "{\"name\": \"draws_1000_plus\", \"tracked\": 1, \"draws\": 0, \"dispatches\": 1"));
    CHECK(has(dd, "\"rect_list\":4"));
    dt.reset();
    CHECK(has(dt.detail_json(), "\"phases\": []"));

    // Per-reason unresolved tracking (PR #2565 / #663 / #482): legacy Reason::Unresolved maps to
    // "unspecified", while record_unresolved() preserves canonical PR #2565 and custom tags.
    BindingFallbackTable ur;
    set_current_gpu_phase(2);
    ur.record(0x111, BindingFallbackTable::Reason::Unresolved, false, 4);
    ur.record(0x111, BindingFallbackTable::Reason::EmptySlot, false, 5);  // does not touch unresolved_reasons
    ur.record_unresolved(0x222, playgta6::gpu::UnresolvedReasonKind::ShaderCallClobber, false, 3);
    ur.record_unresolved(0x333, "descriptor_loaded_from_cbv_or_buffer", true, 2);
    ur.record_unresolved(0x444, "cb_dynamic_offset", false, 1);
    ur.record_unresolved(0x555, "", true, 2);  // empty reason -> unspecified
    const auto urc = ur.unresolved_reason_counts();
    using URK = playgta6::gpu::UnresolvedReasonKind;
    CHECK(urc.draws[static_cast<size_t>(URK::Unspecified)] == 4);
    CHECK(urc.dispatches[static_cast<size_t>(URK::Unspecified)] == 2);
    CHECK(urc.draws[static_cast<size_t>(URK::ShaderCallClobber)] == 3);
    CHECK(urc.dispatches[static_cast<size_t>(URK::DescriptorLoadedFromCbvOrBuffer)] == 2);
    CHECK(urc.draws[static_cast<size_t>(URK::Other)] == 1);
    CHECK(urc.total() == 12);
    const std::string urj = ur.detail_json();
    CHECK(has(urj, "\"unresolved_reasons\": {"));
    CHECK(has(urj, "\"unspecified\":6"));
    CHECK(has(urj, "\"shader_call_clobber\":3"));
    CHECK(has(urj, "\"descriptor_loaded_from_cbv_or_buffer\":2"));
    CHECK(has(urj, "\"other\":1"));
    CHECK(!has(urj, "\"cfg_join_conflict\""));  // zero-count reasons omitted
    // Eviction past kMaxHashes preserves exact aggregate unresolved_reasons counts.
    for (uint64_t i = 1; i <= BindingFallbackTable::kMaxHashes + 15; ++i) {
        ur.record_unresolved(0x10000 + i, URK::CfgJoinConflict, false, 1);
    }
    CHECK(ur.tracked() == BindingFallbackTable::kMaxHashes);
    CHECK(ur.unresolved_reason_counts().draws[static_cast<size_t>(URK::CfgJoinConflict)] ==
          BindingFallbackTable::kMaxHashes + 15);
    CHECK(has(ur.detail_json(),
              ("\"cfg_join_conflict\":" + std::to_string(BindingFallbackTable::kMaxHashes + 15)).c_str()));
    ur.reset();
    CHECK(ur.tracked() == 0 && ur.unresolved_reason_counts().total() == 0 &&
          has(ur.detail_json(), "\"unresolved_reasons\": {}"));

    // Mask-to-primary unresolved reason reduction (stage_reflection.h, #663):
    // empty/bit0 -> Unspecified, single bit -> exact reason, multi-bit -> highest-ranked canonical reason.
    using playgta6::gpu::primary_unresolved_reason_from_mask;
    CHECK(primary_unresolved_reason_from_mask(0u) == URK::Unspecified);
    CHECK(primary_unresolved_reason_from_mask(1u << static_cast<uint32_t>(URK::Unspecified)) == URK::Unspecified);
    CHECK(primary_unresolved_reason_from_mask(1u << static_cast<uint32_t>(URK::ShaderCallClobber)) ==
          URK::ShaderCallClobber);
    CHECK(primary_unresolved_reason_from_mask((1u << static_cast<uint32_t>(URK::Unspecified)) |
                                              (1u << static_cast<uint32_t>(URK::UnwrittenSgpr))) ==
          URK::UnwrittenSgpr);
    CHECK(primary_unresolved_reason_from_mask((1u << static_cast<uint32_t>(URK::UnwrittenSgpr)) |
                                              (1u << static_cast<uint32_t>(URK::Other))) == URK::Other);
    CHECK(primary_unresolved_reason_from_mask((1u << static_cast<uint32_t>(URK::Other)) |
                                              (1u << static_cast<uint32_t>(URK::ShaderCallClobber))) ==
          URK::ShaderCallClobber);
    CHECK(primary_unresolved_reason_from_mask((1u << static_cast<uint32_t>(URK::ShaderCallClobber)) |
                                              (1u << static_cast<uint32_t>(URK::DescriptorLoadedFromCbvOrBuffer))) ==
          URK::DescriptorLoadedFromCbvOrBuffer);
    CHECK(primary_unresolved_reason_from_mask(1u << 25u) == URK::Other);

    // Wave 16: per-hash unresolved_reasons list in BindingFallbackTable::detail_json() (bounded to kMaxHashes).
    {
        BindingFallbackTable ph;
        ph.record_unresolved(0x9001, URK::DynamicOffsetUnbounded, true, 4);
        ph.record_unresolved(0x9001, URK::CfgJoinConflict, true, 2);
        ph.record(0x9002, BindingFallbackTable::Reason::EmptySlot, false, 3);
        ph.record(0x9003, BindingFallbackTable::Reason::Unresolved, false, 1);  // legacy Unspecified -> omitted
        CHECK(ph.unresolved_reason_mask_for(0x9001) ==
              ((uint32_t{1} << static_cast<uint32_t>(URK::DynamicOffsetUnbounded)) |
               (uint32_t{1} << static_cast<uint32_t>(URK::CfgJoinConflict))));
        CHECK(ph.unresolved_reason_mask_for(0x9002) == 0u);
        CHECK(ph.unresolved_reason_mask_for(0x9003) == 0u);
        const std::string j = ph.detail_json();
        CHECK(has(j, "\"hash\": \"0x0000000000009001\", \"draws\": 0, \"dispatches\": 6, \"reasons\": {\"unresolved_entry\":6}, \"unresolved_reasons\": [\"dynamic_offset_unbounded\",\"cfg_join_conflict\"]"));
        CHECK(has(j, "\"hash\": \"0x0000000000009002\", \"draws\": 3, \"dispatches\": 0, \"reasons\": {\"empty_slot\":3}}"));
        CHECK(has(j, "\"hash\": \"0x0000000000009003\", \"draws\": 1, \"dispatches\": 0, \"reasons\": {\"unresolved_entry\":1}}"));
    }

    // Wave 16: Uniform bindings on heap-indexed and outside-RS table slots set allow_any_readonly_buffer
    // so SRV/UAV buffer descriptors do not bind Null (empty_slot), while RootDescriptor Uniform keeps false.
    {
        using namespace playgta6;
        using namespace playgta6::gpu;
        namespace d3d = playgta6::gpu::d3d12_state;
        namespace bridge = playgta6::gpu::bridge;

        d3d::RootSignatureDesc rsd{};
        rsd.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed;
        d3d::RootParameterDesc p_tbl{};
        p_tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r_cbv{};
        r_cbv.range_type = d3d::DescriptorRangeType::Cbv;
        r_cbv.num_descriptors = 1;
        r_cbv.base_shader_register = 0;
        r_cbv.register_space = 0;
        r_cbv.offset_in_descriptors_from_table_start = 0;
        p_tbl.ranges.push_back(r_cbv);  // slot 0 = b0
        rsd.parameters.push_back(p_tbl);  // s4
        d3d::RootParameterDesc p_rc{};
        p_rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        p_rc.shader_register = 1;
        p_rc.num_32bit_values = 2;
        rsd.parameters.push_back(p_rc);  // s5..s6
        d3d::RootParameterDesc p_cbv{};
        p_cbv.parameter_type = d3d::RootParameterType::Cbv;
        p_cbv.shader_register = 2;
        rsd.parameters.push_back(p_cbv);  // s7..s8; implicit resource heap = s9

        const char* sidecar_json = R"({
          "schema": "playgta6-stage-reflection",
          "version": 3,
          "stages": {
            "0x0000000000001601": {
              "stage": "compute",
              "bindings": [
                {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 4, "table_byte_offset": 0}},
                {"group": 0, "binding": 1, "kind": "uniform", "source": {"user_sgpr": 4, "table_byte_offset": 64}},
                {"group": 0, "binding": 2, "kind": "uniform", "source": {"resource_heap": {"base_user_sgpr": 9, "stride": 32, "index": {"user_sgpr": 5, "shift": 5}}}},
                {"group": 0, "binding": 3, "kind": "uniform", "source": {"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 4, "table_byte_offset": 0}, "byte_offset": 0, "shift": 5, "stride": 32}}},
                {"group": 0, "binding": 4, "kind": "uniform", "source": {"lane_indexed_resource_heap": {"max_count": 4, "shift": 5, "stride": 32}}},
                {"group": 0, "binding": 5, "kind": "uniform", "source": {"user_sgpr": 9, "table_byte_offset": 96}},
                {"group": 0, "binding": 6, "kind": "uniform", "source": {"user_sgpr": 7, "root_descriptor": true}}
              ]
            }
          }
        })";
        StageReflectionIndex idx;
        std::string err;
        CHECK(parse_stage_reflection_json(sidecar_json, &idx, &err));
        bridge::PipelineLayoutDesc layout{};
        std::string report;
        JoinStats stats{};
        CHECK(join_pipeline_layout(rsd, /*compute=*/true, {{GpuShaderStageBits::Compute, &idx.at(0x1601)}}, &layout,
                                   &report, &stats));
        CHECK(report.empty() && layout.groups.size() == 1 && layout.groups[0].bindings.size() == 7);
        if (layout.groups.size() == 1 && layout.groups[0].bindings.size() == 7) {
            CHECK(!layout.groups[0].bindings[0].join.allow_any_readonly_buffer);  // declared Table CBV
            CHECK(layout.groups[0].bindings[1].join.allow_any_readonly_buffer);   // outside-RS Table Uniform
            CHECK(layout.groups[0].bindings[2].join.allow_any_readonly_buffer);   // ResourceHeap Uniform
            CHECK(layout.groups[0].bindings[3].join.allow_any_readonly_buffer);   // CbvIndexedResourceHeap Uniform
            CHECK(layout.groups[0].bindings[4].join.allow_any_readonly_buffer);   // LaneIndexedResourceHeap Uniform
            CHECK(layout.groups[0].bindings[5].join.allow_any_readonly_buffer);   // Implicit ResourceHeap Uniform
            CHECK(!layout.groups[0].bindings[6].join.allow_any_readonly_buffer);  // RootDescriptor Uniform keeps 64 KiB cap

            // Verify end-to-end: outside-RS Uniform (b1) and implicit-heap Uniform (b5) bind real SRV/UAV buffers.
            d3d::RootSignature rs;
            CHECK(d3d::RootSignature::build(rsd, &rs).ok());
            d3d::DescriptorHeapRegistry reg;
            d3d::DescriptorHeap* heap = nullptr;
            d3d::DescriptorHeapDesc hd{};
            hd.type = d3d::DescriptorHeapType::CbvSrvUav;
            hd.num_descriptors = 8;
            hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
            CHECK(reg.create_heap(hd, &heap) == d3d::Status::Ok);
            d3d::ViewDesc srv_buf{};
            srv_buf.dimension = d3d::ViewDimension::Buffer;
            srv_buf.structure_byte_stride = 16;
            srv_buf.num_elements = 4;
            CHECK(reg.create_shader_resource_view(701, &srv_buf, heap->cpu_handle(2)) == d3d::Status::Ok);
            d3d::ViewDesc uav_buf{};
            uav_buf.dimension = d3d::ViewDimension::Buffer;
            uav_buf.structure_byte_stride = 16;
            uav_buf.num_elements = 8;
            CHECK(reg.create_unordered_access_view(702, 0, &uav_buf, heap->cpu_handle(3)) == d3d::Status::Ok);

            std::vector<d3d::ShaderBinding> joins = {layout.groups[0].bindings[1].join,
                                                     layout.groups[0].bindings[5].join};
            const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, joins, d3d::WebGpuStage::Compute);
            CHECK(plan.unresolved_count() == 0);
            d3d::RootArgumentState state;
            d3d::DescriptorHeap* heaps[] = {heap};
            CHECK(state.set_descriptor_heaps(1, heaps) == d3d::Status::Ok);
            CHECK(state.set_root_signature(d3d::BindPoint::Compute, &rs) == d3d::Status::Ok);
            CHECK(state.set_descriptor_table(d3d::BindPoint::Compute, 0, heap->gpu_start()) == d3d::Status::Ok);
            d3d::BindGroupCache cache;
            const d3d::BindGroupLookup res =
                cache.get_or_build(state, d3d::BindPoint::Compute, plan, 1, nullptr, nullptr);
            CHECK(res.status == d3d::Status::Ok && res.bind_group != nullptr);
            if (res.bind_group != nullptr) {
                CHECK(res.bind_group->entries.size() == 2);
                CHECK(res.bind_group->entries[0].kind == d3d::BindResourceKind::Buffer &&
                      res.bind_group->entries[0].resource_id == 701);
                CHECK(res.bind_group->entries[1].kind == d3d::BindResourceKind::Buffer &&
                      res.bind_group->entries[1].resource_id == 702);
            }
        }
    }

    // Wave 16: shifted graphics stage (s16 NGG/merged VS) with an index_chain binding resolves via shifted base
    // without spuriously incrementing dyn_index join_failed during the speculative s8 probe.
    {
        using namespace playgta6;
        using namespace playgta6::gpu;
        namespace d3d = playgta6::gpu::d3d12_state;
        namespace bridge = playgta6::gpu::bridge;

        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc p_rc{};
        p_rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        p_rc.num_32bit_values = 2;
        rsd.parameters.push_back(p_rc);  // s8..s9 at default base, s16..s17 at shifted base 16

        const char* shifted_json = R"({
          "schema": "playgta6-stage-reflection",
          "version": 3,
          "stages": {
            "0x0000000000001602": {
              "stage": "vertex",
              "bindings": [
                {"group": 0, "binding": 0, "kind": "texture", "view_dimension": "2d",
                 "source": {"index_chain": {"version": 1, "heap": "resource", "ops": [["sgpr", 16], ["const", 5], "shl"]}}}
              ]
            }
          }
        })";
        StageReflectionIndex idx;
        std::string err;
        CHECK(parse_stage_reflection_json(shifted_json, &idx, &err));
        dyn_index::reset_counters();
        bridge::PipelineLayoutDesc layout{};
        std::string report;
        JoinStats stats{};
        CHECK(join_pipeline_layout(rsd, /*compute=*/false, {{GpuShaderStageBits::Vertex, &idx.at(0x1602)}}, &layout,
                                   &report, &stats));
        CHECK(report.empty() && stats.shifted_user_data_base_stages == 1 && stats.unresolved_bindings == 0);
        CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 1 &&
              layout.groups[0].bindings[0].join.index_chain != 0);
        const dyn_index::Counters dc = dyn_index::counters();
        CHECK(dc.joined == 1 && dc.join_failed == 0);
    }

    // Wave 16: target_dump_model.h blend state formatting + pending-skip line helper.
    {
        using namespace playgta6;
        using namespace playgta6::gpu::native_exec;
        GpuRenderPipelineKey k{};
        k.color_target_count = 2;
        k.color_targets[0].format = 18;
        k.color_targets[0].write_mask = 0xf;
        k.color_targets[1].format = 18;
        k.color_targets[1].write_mask = 0xf;
        CHECK(has(draw_state_text(k, 0, nullptr, nullptr), "| blend off"));

        k.color_targets[0].blend_enabled = 1;
        k.color_targets[0].color = {0, 4, 5, 0};  // add srcA, 1-srcA
        k.color_targets[0].alpha = {0, 1, 5, 0};  // add 1, 1-srcA
        k.color_targets[1].blend_enabled = 1;
        k.color_targets[1].color = {0, 1, 1, 0};  // add 1, 1 (same color & alpha)
        k.color_targets[1].alpha = {0, 1, 1, 0};
        const std::string bs = draw_state_text(k, 0, nullptr, nullptr);
        CHECK(has(bs, "| blend c0(add srcA,1-srcA/add 1,1-srcA) c1(add 1,1)"));
        CHECK(pending_skip_work_text(0x251bda377c08972eull, true) == "pending-skip dispatch 0x251bda377c08972e");
        CHECK(pending_skip_work_text(0x94557e09c27ddb35ull, false) == "pending-skip draw 0x94557e09c27ddb35");
    }

    set_current_gpu_phase(0);
    if (g_failures == 0) {
        std::printf("test_binding_fallbacks: ok\n");
    }
    return g_failures == 0 ? 0 : 1;
}

// Synthetic tests for the binding fallback table and the per-phase tables (gpu/binding_fallbacks.h,
// gpu/drop_table.h, gpu/phase_hash_counts.h).
#include <cstdio>
#include <string>

#include "gpu/binding_fallbacks.h"
#include "gpu/drop_table.h"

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

    set_current_gpu_phase(0);
    if (g_failures == 0) {
        std::printf("test_binding_fallbacks: ok\n");
    }
    return g_failures == 0 ? 0 : 1;
}

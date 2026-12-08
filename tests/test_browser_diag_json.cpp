// Unit tests for Browser Wasm64 native-grade GPU diagnostics JSON exporter
// (`runtime/gpu/browser_diag_json.{h,cpp}`, #2419, #663).
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>

#include "gpu/binding_fallbacks.h"
#include "gpu/browser_diag_json.h"
#include "gpu/drop_table.h"
#include "gpu/phase_hash_counts.h"
#include "gpu/stage_reflection.h"
#include "gpu/texture_budget.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_browser_diag_json.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

bool has(std::string_view s, std::string_view needle) {
    return s.find(needle) != std::string_view::npos;
}

// Strict RFC 8259 JSON syntax validator (no unescaped control chars, no trailing commas/garbage).
class JsonValidator {
public:
    explicit JsonValidator(std::string_view src) noexcept : src_(src) {}

    bool validate() noexcept {
        skip_ws();
        if (!parse_value(0)) {
            return false;
        }
        skip_ws();
        return pos_ == src_.size();
    }

private:
    static constexpr int kMaxDepth = 32;

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consume(char expected) noexcept {
        if (pos_ < src_.size() && src_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    static bool is_hex(char c) noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    bool parse_string() noexcept {
        if (!consume('"')) return false;
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) return false;  // unescaped control char
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                const char e = src_[pos_++];
                switch (e) {
                    case '"':
                    case '\\':
                    case '/':
                    case 'b':
                    case 'f':
                    case 'n':
                    case 'r':
                    case 't':
                        break;
                    case 'u':
                        if (pos_ + 4 > src_.size()) return false;
                        for (int i = 0; i < 4; ++i) {
                            if (!is_hex(src_[pos_++])) return false;
                        }
                        break;
                    default:
                        return false;
                }
            }
        }
        return false;
    }

    bool parse_number() noexcept {
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return false;
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        return true;
    }

    bool parse_value(int depth) noexcept {
        if (depth > kMaxDepth) return false;
        skip_ws();
        if (pos_ >= src_.size()) return false;
        const char c = src_[pos_];
        if (c == '"') return parse_string();
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (consume('}')) return true;
            for (;;) {
                skip_ws();
                if (!parse_string()) return false;
                skip_ws();
                if (!consume(':')) return false;
                if (!parse_value(depth + 1)) return false;
                skip_ws();
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (consume(']')) return true;
            for (;;) {
                if (!parse_value(depth + 1)) return false;
                skip_ws();
                if (consume(',')) continue;
                return consume(']');
            }
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return true;
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return true;
        }
        if (src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return true;
        }
        return false;
    }

    std::string_view src_;
    size_t pos_ = 0;
};

bool is_valid_json(std::string_view s) {
    JsonValidator v(s);
    return v.validate();
}

void test_empty_snapshot() {
    using namespace playgta6::gpu;
    const BrowserGpuDiagSnapshot empty{};
    const std::string json = browser_gpu_diagnostics_json(empty);
    CHECK(is_valid_json(json));

    // Exact PR #2767 / native boot.cpp texture_budget keys.
    CHECK(has(json, "\"texture_budget\":{"));
    CHECK(has(json, "\"budget_mb\":0"));
    CHECK(has(json, "\"used_mb\":0"));
    CHECK(has(json, "\"peak_used_mb\":0"));
    CHECK(has(json, "\"pending_mb\":0"));
    CHECK(has(json, "\"pending_textures\":0"));
    CHECK(has(json, "\"lru_evictions\":0"));
    CHECK(has(json, "\"lru_bytes_reclaimed_mb\":0"));
    CHECK(has(json, "\"evictable_mb\":0"));
    CHECK(has(json, "\"pinned_mb\":0"));
    CHECK(has(json, "\"non_evictable_unpinned_mb\":0"));
    CHECK(has(json, "\"evictable_count\":0"));
    CHECK(has(json, "\"pinned_count\":0"));
    CHECK(has(json, "\"non_evictable_unpinned_count\":0"));
    CHECK(has(json, "\"base_cap\":0"));
    CHECK(has(json, "\"current_cap\":0"));
    CHECK(has(json, "\"cap_changes\":0"));
    CHECK(has(json, "\"textures_capped\":0"));
    CHECK(has(json, "\"mips_dropped\":0"));
    CHECK(has(json, "\"mb_not_uploaded\":0"));
    CHECK(has(json, "\"textures_restored\":0"));
    CHECK(has(json, "\"pressure_tier\":0"));
    CHECK(has(json, "\"reclaim_active\":false"));
    CHECK(has(json,
              "\"bind_group_slots\":{\"budget\":0,\"peak_per_epoch\":0,"
              "\"budget_overflows\":0,\"draws_dropped\":0}"));

    // Exact binding_fallbacks, gpu_drop_table, and bridge_stats empty defaults.
    CHECK(has(json,
              "\"binding_fallbacks\":{\"total\":0,\"tracked\":0,\"max_hashes\":512,"
              "\"evicted\":0,\"other\":{\"draws\":0,\"dispatches\":0,\"reasons\":{}},"
              "\"entries\":[],\"phases\":[],\"unresolved_reasons\":{}}"));
    CHECK(has(json,
              "\"gpu_drop_table\":{\"tracked\":0,\"max_hashes\":512,\"evicted\":0,"
              "\"other\":{\"draws\":0,\"dispatches\":0,\"reasons\":{}},"
              "\"entries\":[],\"phases\":[]}"));
    CHECK(has(json, "\"bridge_stats\":{\"device_active\":false,"));
    CHECK(has(json,
              "\"ro_pack\":{\"buffers_created\":0,\"buffers_retired\":0,"
              "\"slices_allocated\":0,\"pool_wraps\":0,\"frame_resets\":0,"
              "\"live_slabs\":0,\"live_bytes\":0}"));
    CHECK(has(json,
              "\"st_spill\":{\"buffers_created\":0,\"buffers_retired\":0,"
              "\"slices_allocated\":0,\"pool_wraps\":0,\"frame_resets\":0,"
              "\"live_slabs\":0,\"live_bytes\":0}"));
    CHECK(has(json,
              "\"rect_list_expanded\":{\"pipeline_states\":0,\"draws_expanded\":0,"
              "\"draws_skipped\":0,\"draws_dropped\":0}"));
}

void test_populated_pure_snapshot() {
    using namespace playgta6::gpu;
    constexpr uint64_t kMiB = 1ull << 20;

    BrowserGpuDiagSnapshot snap{};
    snap.texture_budget.budget_bytes = 2048ull * kMiB;
    snap.texture_budget.used_bytes = 1536ull * kMiB;
    snap.texture_budget.peak_used_bytes = 1792ull * kMiB;
    snap.texture_budget.pending_bytes = 128ull * kMiB;
    snap.texture_budget.pending_textures = 42;
    snap.texture_budget.lru_evictions = 19;
    snap.texture_budget.lru_bytes_reclaimed = 384ull * kMiB;
    snap.texture_budget.lru_rematerialized = 17;
    snap.texture_budget.lru_rematerialized_bytes = 320ull * kMiB;
    snap.texture_budget.evictable_bytes = 900ull * kMiB;
    snap.texture_budget.pinned_bytes = 400ull * kMiB;
    snap.texture_budget.non_evictable_unpinned_bytes = 236ull * kMiB;
    snap.texture_budget.evictable_count = 310;
    snap.texture_budget.pinned_count = 14;
    snap.texture_budget.non_evictable_unpinned_count = 88;
    snap.texture_budget.base_cap = 1024;
    snap.texture_budget.current_cap = 512;
    snap.texture_budget.cap_changes = 3;
    snap.texture_budget.textures_capped = 7;
    snap.texture_budget.mips_dropped = 15;
    snap.texture_budget.bytes_not_uploaded = 64ull * kMiB;
    snap.texture_budget.textures_restored = 2;
    snap.texture_budget.pressure_tier = static_cast<uint8_t>(BudgetPressureTier::Reclaim);
    snap.texture_budget.reclaim_active = true;

    snap.descriptor_counts.bind_group_slot_budget = 16384;
    snap.descriptor_counts.peak_bind_groups_per_epoch = 1200;
    snap.descriptor_counts.bind_group_budget_overflows = 1;
    snap.descriptor_counts.draws_dropped_no_slot = 0;

    snap.binding_fallbacks.total = 77;
    snap.binding_fallbacks.tracked = 2;
    snap.binding_fallbacks.evicted = 4;
    snap.binding_fallbacks.other.draws = 5;
    snap.binding_fallbacks.other.dispatches = 1;
    snap.binding_fallbacks.other.reasons.push_back({"empty_slot", 6});
    snap.binding_fallbacks.entries.push_back(ShaderTableEntry{
        0x0000000000000111ull, 10, 2, 0, {{"unresolved_entry", 9}, {"empty_slot", 3}}});
    snap.binding_fallbacks.entries.push_back(ShaderTableEntry{
        0xdeadbeefcafebabeull, 20, 30, 7, {{"unresolved_entry", 50}}});
    snap.binding_fallbacks.unresolved_reasons.draws[static_cast<size_t>(
        UnresolvedReasonKind::ShaderCallClobber)] = 11;
    snap.binding_fallbacks.unresolved_reasons.dispatches[static_cast<size_t>(
        UnresolvedReasonKind::ShaderCallClobber)] = 4;
    snap.binding_fallbacks.unresolved_reasons.dispatches[static_cast<size_t>(
        UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer)] = 8;

    snap.gpu_drop_table.tracked = 1;
    snap.gpu_drop_table.evicted = 2;
    snap.gpu_drop_table.other.draws = 3;
    snap.gpu_drop_table.other.dispatches = 4;
    snap.gpu_drop_table.other.reasons.push_back({"no_shader_module", 7});
    snap.gpu_drop_table.entries.push_back(ShaderTableEntry{
        0x123456789abcdef0ull, 40, 5, 3, {{"rect_list", 40}, {"dropped_by_bridge", 5}}});

    snap.bridge_stats.device_active = true;
    snap.bridge_stats.ro_pack = {3, 1, 250, 2, 12, 2, 524288};
    snap.bridge_stats.st_spill = {2, 0, 90, 1, 12, 2, 8388608};
    snap.bridge_stats.rect_list_expanded = {6, 120, 4, 2};

    const std::string json = browser_gpu_diagnostics_json(snap);
    CHECK(is_valid_json(json));

    CHECK(has(json, "\"budget_mb\":2048"));
    CHECK(has(json, "\"used_mb\":1536"));
    CHECK(has(json, "\"peak_used_mb\":1792"));
    CHECK(has(json, "\"pending_mb\":128"));
    CHECK(has(json, "\"pending_textures\":42"));
    CHECK(has(json, "\"lru_evictions\":19"));
    CHECK(has(json, "\"lru_bytes_reclaimed_mb\":384"));
    CHECK(has(json, "\"lru_rematerialized\":17"));
    CHECK(has(json, "\"lru_rematerialized_mb\":320"));
    CHECK(has(json, "\"evictable_mb\":900"));
    CHECK(has(json, "\"pinned_mb\":400"));
    CHECK(has(json, "\"non_evictable_unpinned_mb\":236"));
    CHECK(has(json, "\"evictable_count\":310"));
    CHECK(has(json, "\"pinned_count\":14"));
    CHECK(has(json, "\"non_evictable_unpinned_count\":88"));
    CHECK(has(json, "\"base_cap\":1024"));
    CHECK(has(json, "\"current_cap\":512"));
    CHECK(has(json, "\"cap_changes\":3"));
    CHECK(has(json, "\"textures_capped\":7"));
    CHECK(has(json, "\"mips_dropped\":15"));
    CHECK(has(json, "\"mb_not_uploaded\":64"));
    CHECK(has(json, "\"textures_restored\":2"));
    CHECK(has(json, "\"pressure_tier\":2"));
    CHECK(has(json, "\"reclaim_active\":true"));
    CHECK(has(json,
              "\"bind_group_slots\":{\"budget\":16384,\"peak_per_epoch\":1200,"
              "\"budget_overflows\":1,\"draws_dropped\":0}"));

    // Entries sorted heaviest-first (0xdeadbeefcafebabe total=50 before 0x111 total=12).
    const size_t pos_heavy = json.find("0xdeadbeefcafebabe");
    const size_t pos_light = json.find("0x0000000000000111");
    CHECK(pos_heavy != std::string::npos && pos_light != std::string::npos && pos_heavy < pos_light);
    CHECK(has(json, "\"total\":77"));
    CHECK(has(json, "\"undercount_max\":7"));
    CHECK(has(json, "\"shader_call_clobber\":15"));
    CHECK(has(json, "\"descriptor_loaded_from_cbv_or_buffer\":8"));
    CHECK(!has(json, "\"cfg_join_conflict\""));  // zero-count canonical reasons omitted

    // gpu_drop_table fields.
    CHECK(has(json, "\"hash\":\"0x123456789abcdef0\",\"draws\":40,\"dispatches\":5"));
    CHECK(has(json, "\"rect_list\":40"));
    CHECK(has(json, "\"dropped_by_bridge\":5"));
    CHECK(has(json, "\"undercount_max\":3"));

    // bridge_stats fields.
    CHECK(has(json, "\"device_active\":true"));
    CHECK(has(json,
              "\"ro_pack\":{\"buffers_created\":3,\"buffers_retired\":1,"
              "\"slices_allocated\":250,\"pool_wraps\":2,\"frame_resets\":12,"
              "\"live_slabs\":2,\"live_bytes\":524288}"));
    CHECK(has(json,
              "\"st_spill\":{\"buffers_created\":2,\"buffers_retired\":0,"
              "\"slices_allocated\":90,\"pool_wraps\":1,\"frame_resets\":12,"
              "\"live_slabs\":2,\"live_bytes\":8388608}"));
    CHECK(has(json,
              "\"rect_list_expanded\":{\"pipeline_states\":6,\"draws_expanded\":120,"
              "\"draws_skipped\":4,\"draws_dropped\":2}"));
}

void test_bounding_sorting_and_escaping() {
    using namespace playgta6::gpu;

    BrowserGpuDiagSnapshot snap{};
    snap.gpu_drop_table.tracked = 5;
    // Unsorted with tie on total=100 (0x0002 < 0x0005) and uint64 saturation case.
    snap.gpu_drop_table.entries.push_back({0x0005ull, 50, 50, 0, {{"no_shader_module", 100}}});
    snap.gpu_drop_table.entries.push_back({0x0001ull, 10, 0, 0, {{"bridge", 10}}});
    snap.gpu_drop_table.entries.push_back({0x0002ull, 100, 0, 0, {{"rect_list", 100}}});
    snap.gpu_drop_table.entries.push_back({0x0009ull, std::numeric_limits<uint64_t>::max(), 5, 0,
                                           {{"indirect_skipped", 1}}});
    snap.gpu_drop_table.entries.push_back({0x0003ull, 1, 0, 0, {{"ignored_zero", 0}, {"", 99}}});

    // Test JSON escaping of special & control characters in reason tags and phase names.
    ShaderTablePhase phase{};
    phase.name = "phase\"quote\\slash\n\t\r\b\f\x01\x1f\x7f";
    phase.tracked = 2;
    phase.draws = 20;
    phase.entries.push_back({0x10ull, 20, 0, 0, {{"bad\"tag\\x\n", 20}, {"zero_tag", 0}}});
    phase.entries.push_back({0x20ull, 5, 0, 0, {{"tail", 5}}});
    snap.gpu_drop_table.phases.push_back(phase);

    snap.binding_fallbacks.extra_unresolved_reasons.push_back({"custom\"reason\\ctrl\x07", 4});
    snap.binding_fallbacks.extra_unresolved_reasons.push_back({"zero_custom", 0});
    snap.binding_fallbacks.extra_unresolved_reasons.push_back({"", 9});

    // Cap to top 2 entries: expect 0x0009 (saturated UINT64_MAX) and 0x0002 (tie broken by hash < 0x0005).
    const std::string capped = browser_gpu_diagnostics_json(snap, 2);
    CHECK(is_valid_json(capped));
    CHECK(has(capped, "0x0000000000000009"));
    CHECK(has(capped, "0x0000000000000002"));
    CHECK(!has(capped, "0x0000000000000005"));
    CHECK(!has(capped, "0x0000000000000001"));
    CHECK(!has(capped, "0x0000000000000003"));
    CHECK(has(capped, "\"tracked\":5"));  // tracked remains full count

    // Escaped strings present and zero/empty reasons omitted.
    CHECK(has(capped, "\"phase\\\"quote\\\\slash\\n\\t\\r\\b\\f\\u0001\\u001f\\u007f\""));
    CHECK(has(capped, "\"bad\\\"tag\\\\x\\n\":20"));
    CHECK(has(capped, "\"custom\\\"reason\\\\ctrl\\u0007\":4"));
    CHECK(!has(capped, "zero_tag"));
    CHECK(!has(capped, "zero_custom"));

    // Unbounded (max_table_entries == 0) emits all 5 entries in order.
    const std::string unbounded = browser_gpu_diagnostics_json(snap, 0);
    CHECK(is_valid_json(unbounded));
    const size_t p9 = unbounded.find("0x0000000000000009");
    const size_t p2 = unbounded.find("0x0000000000000002");
    const size_t p5 = unbounded.find("0x0000000000000005");
    const size_t p1 = unbounded.find("0x0000000000000001");
    const size_t p3 = unbounded.find("0x0000000000000003");
    CHECK(p9 < p2 && p2 < p5 && p5 < p1 && p1 < p3);
}

void test_capture_from_real_tables() {
    using namespace playgta6::gpu;
    using namespace playgta6::gpu::d3d12_guest;

    // Populate a local BindingFallbackTable past kMaxHashes to verify eviction, phases, and PR #2754 reasons.
    BindingFallbackTable bf;
    set_current_gpu_phase(1);
    for (uint64_t i = 1; i <= BindingFallbackTable::kMaxHashes + 12; ++i) {
        bf.record(i, BindingFallbackTable::Reason::EmptySlot, false);
    }
    set_current_gpu_phase(3);
    bf.record_unresolved(0xfeedface00000001ull, UnresolvedReasonKind::ShaderCallClobber, false, 45);
    bf.record_unresolved(0xfeedface00000001ull, UnresolvedReasonKind::CfgJoinConflict, true, 15);
    bf.record_unresolved(0xfeedface00000002ull, "descriptor_loaded_from_cbv_or_buffer", true, 30);

    const BindingFallbacksSnapshot bf_snap = capture_binding_fallbacks_snapshot(bf, 4);
    CHECK(bf_snap.total == BindingFallbackTable::kMaxHashes + 12 + 90);
    CHECK(bf_snap.tracked == BindingFallbackTable::kMaxHashes);
    CHECK(bf_snap.evicted >= 14);
    CHECK(bf_snap.other.draws >= 14);
    CHECK(bf_snap.entries.size() == 4);
    CHECK(bf_snap.entries[0].hash == 0xfeedface00000001ull);
    CHECK(bf_snap.entries[0].draws == 45);
    CHECK(bf_snap.entries[0].dispatches == 15);
    CHECK(bf_snap.entries[0].undercount_max > 0);
    CHECK(bf_snap.entries[1].hash == 0xfeedface00000002ull);
    CHECK(bf_snap.entries[1].dispatches == 30);
    CHECK(bf_snap.phases.size() == 2);

    // Populate a local DropTable past kMaxHashes to verify eviction + top-K bounding.
    DropTable dt;
    set_current_gpu_phase(2);
    for (uint64_t i = 1; i <= DropTable::kMaxHashes + 8; ++i) {
        dt.record(i, DropTable::Reason::NoModule, false);
    }
    set_current_gpu_phase(4);
    dt.record(0xbad0000000000001ull, DropTable::Reason::RectList, false, 80);
    dt.record(0xbad0000000000001ull, DropTable::Reason::Bridge, true, 20);
    dt.record(0xbad0000000000002ull, DropTable::Reason::IndirectSkipped, true, 50);

    const GpuDropTableSnapshot dt_snap = capture_gpu_drop_table_snapshot(dt, 3);
    CHECK(dt_snap.tracked == DropTable::kMaxHashes);
    CHECK(dt_snap.evicted >= 10);
    CHECK(dt_snap.other.draws >= 10);
    CHECK(dt_snap.entries.size() == 3);
    CHECK(dt_snap.entries[0].hash == 0xbad0000000000001ull);
    CHECK(dt_snap.entries[0].draws == 80);
    CHECK(dt_snap.entries[0].dispatches == 20);
    CHECK(dt_snap.entries[1].hash == 0xbad0000000000002ull);
    CHECK(dt_snap.entries[1].dispatches == 50);
    CHECK(dt_snap.phases.size() == 2);

    BrowserGpuDiagSnapshot combined{};
    combined.binding_fallbacks = bf_snap;
    combined.gpu_drop_table = dt_snap;
    const std::string json = browser_gpu_diagnostics_json(combined, 4);
    CHECK(is_valid_json(json));
    CHECK(has(json, "\"shader_call_clobber\":45"));
    CHECK(has(json, "\"cfg_join_conflict\":15"));
    CHECK(has(json, "\"descriptor_loaded_from_cbv_or_buffer\":30"));
    CHECK(has(json, "\"rect_list\":80"));
    CHECK(has(json, "\"dropped_by_bridge\":20"));
    CHECK(has(json, "\"indirect_skipped\":50"));
    CHECK(has(json, "\"name\":\"draws_100_999\""));
    CHECK(has(json, "\"name\":\"draws_1000_plus\""));

    set_current_gpu_phase(0);
}

void test_live_capture_and_embed_pattern() {
    using namespace playgta6::gpu;
    constexpr uint64_t kMiB = 1ull << 20;

    texture_budget().reset();
    texture_budget().set_budget_bytes(1024ull * kMiB);
    texture_budget().register_texture(101, 64ull * kMiB, 1, /*pinned=*/false, /*evictable=*/true,
                                      /*resident=*/true);
    texture_budget().note_created(64ull * kMiB);
    texture_budget().register_texture(102, 32ull * kMiB, 1, /*pinned=*/true, /*evictable=*/false,
                                      /*resident=*/true);
    texture_budget().note_created(32ull * kMiB);
    texture_budget().register_texture(103, 16ull * kMiB, 1, /*pinned=*/false, /*evictable=*/false,
                                      /*resident=*/true);
    texture_budget().note_created(16ull * kMiB);
    texture_budget().note_capped(2, 8ull * kMiB);

    const std::string live = browser_gpu_diagnostics_json();
    CHECK(is_valid_json(live));
    CHECK(has(live, "\"budget_mb\":1024"));
    CHECK(has(live, "\"used_mb\":112"));
    CHECK(has(live, "\"evictable_mb\":64"));
    CHECK(has(live, "\"pinned_mb\":32"));
    CHECK(has(live, "\"non_evictable_unpinned_mb\":16"));
    CHECK(has(live, "\"evictable_count\":1"));
    CHECK(has(live, "\"pinned_count\":1"));
    CHECK(has(live, "\"non_evictable_unpinned_count\":1"));
    CHECK(has(live, "\"textures_capped\":1"));
    CHECK(has(live, "\"mips_dropped\":2"));
    CHECK(has(live, "\"mb_not_uploaded\":8"));

    // Verify exact embedding pattern used by runtime/wasm_boot.cpp (`playgta6_runtime_diagnostics_json`).
    std::string embedded = "{\"dstorage\":{\"submits\":1},";
    append_browser_gpu_diagnostics_json(embedded);
    embedded.push_back('}');
    CHECK(is_valid_json(embedded));

    const std::string fields = format_browser_gpu_diagnostics_fields();
    CHECK(fields.size() + 2u == live.size());
    CHECK(is_valid_json("{" + fields + "}"));

    texture_budget().reset();
}

}  // namespace

int main() {
    test_empty_snapshot();
    test_populated_pure_snapshot();
    test_bounding_sorting_and_escaping();
    test_capture_from_real_tables();
    test_live_capture_and_embed_pattern();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_browser_diag_json: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_browser_diag_json: all checks passed\n");
    return 0;
}

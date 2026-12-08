#include "gpu/browser_diag_json.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/d3d12_xs_xbox.h"
#include "gpu/dyn_heap_bridge.h"
#include "gpu/dyn_index_join.h"
#include "gpu/indirect_skip_table.h"
#include "gpu/ring_oversize.h"
#include "gpu/storage_texture_census.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu {
namespace {

constexpr char kHexDigits[] = "0123456789abcdef";

inline uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
    return (std::numeric_limits<uint64_t>::max() - a < b)
               ? std::numeric_limits<uint64_t>::max()
               : (a + b);
}

void append_u64(std::string& out, uint64_t value) {
    char buf[24];
    char* end = buf + sizeof(buf);
    char* cur = end;
    do {
        *--cur = static_cast<char>('0' + (value % 10u));
        value /= 10u;
    } while (value != 0u);
    out.append(cur, static_cast<size_t>(end - cur));
}

void append_hex64(std::string& out, uint64_t value) {
    char buf[18];
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 16; ++i) {
        const unsigned shift = static_cast<unsigned>((15 - i) * 4);
        buf[2 + i] = kHexDigits[(value >> shift) & 0xfu];
    }
    out.append(buf, sizeof(buf));
}

void append_json_string(std::string& out, std::string_view text) {
    out.push_back('"');
    for (const unsigned char c : text) {
        switch (c) {
            case '"':
                out.append("\\\"", 2);
                break;
            case '\\':
                out.append("\\\\", 2);
                break;
            case '\b':
                out.append("\\b", 2);
                break;
            case '\f':
                out.append("\\f", 2);
                break;
            case '\n':
                out.append("\\n", 2);
                break;
            case '\r':
                out.append("\\r", 2);
                break;
            case '\t':
                out.append("\\t", 2);
                break;
            default:
                if (c < 0x20u || c == 0x7fu) {
                    char esc[6] = {'\\', 'u', '0', '0', kHexDigits[(c >> 4u) & 0xfu],
                                   kHexDigits[c & 0xfu]};
                    out.append(esc, sizeof(esc));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_key_u64(std::string& out, std::string_view key, uint64_t value, bool comma = true) {
    if (comma) {
        out.push_back(',');
    }
    out.push_back('"');
    out.append(key);
    out.append("\":", 2);
    append_u64(out, value);
}

void append_key_bool(std::string& out, std::string_view key, bool value, bool comma = true) {
    if (comma) {
        out.push_back(',');
    }
    out.push_back('"');
    out.append(key);
    out.append(value ? "\":true" : "\":false");
}

void append_reasons_object(std::string& out, const std::vector<ReasonCount>& reasons) {
    out.push_back('{');
    bool first = true;
    for (const ReasonCount& rc : reasons) {
        if (rc.count == 0 || rc.reason.empty()) {
            continue;
        }
        if (!first) {
            out.push_back(',');
        }
        append_json_string(out, rc.reason);
        out.push_back(':');
        append_u64(out, rc.count);
        first = false;
    }
    out.push_back('}');
}

void append_entries_array(std::string& out,
                          const std::vector<ShaderTableEntry>& entries,
                          size_t max_entries,
                          bool include_undercount_max) {
    out.push_back('[');
    if (entries.empty()) {
        out.push_back(']');
        return;
    }

    std::vector<size_t> order(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        order[i] = i;
    }
    auto cmp = [&entries](size_t a, size_t b) noexcept {
        const uint64_t ta = saturating_add(entries[a].draws, entries[a].dispatches);
        const uint64_t tb = saturating_add(entries[b].draws, entries[b].dispatches);
        return ta != tb ? ta > tb : entries[a].hash < entries[b].hash;
    };
    const size_t limit =
        (max_entries > 0 && entries.size() > max_entries) ? max_entries : entries.size();
    if (limit < order.size()) {
        std::partial_sort(order.begin(),
                          order.begin() + static_cast<std::ptrdiff_t>(limit),
                          order.end(),
                          cmp);
        order.resize(limit);
    } else {
        std::sort(order.begin(), order.end(), cmp);
    }

    for (size_t i = 0; i < order.size(); ++i) {
        const ShaderTableEntry& e = entries[order[i]];
        if (i != 0) {
            out.push_back(',');
        }
        out.append("{\"hash\":\"", 9);
        append_hex64(out, e.hash);
        out.push_back('"');
        append_key_u64(out, "draws", e.draws);
        append_key_u64(out, "dispatches", e.dispatches);
        out.append(",\"reasons\":", 11);
        append_reasons_object(out, e.reasons);
        if (include_undercount_max && e.undercount_max != 0) {
            append_key_u64(out, "undercount_max", e.undercount_max);
        }
        out.push_back('}');
    }
    out.push_back(']');
}

void append_phases_array(std::string& out,
                         const std::vector<ShaderTablePhase>& phases,
                         size_t max_entries) {
    out.push_back('[');
    bool first = true;
    for (const ShaderTablePhase& p : phases) {
        if (!first) {
            out.push_back(',');
        }
        out.append("{\"name\":", 8);
        append_json_string(out, p.name);
        append_key_u64(out, "tracked", p.tracked);
        append_key_u64(out, "draws", p.draws);
        append_key_u64(out, "dispatches", p.dispatches);
        append_key_u64(out, "evicted", p.evicted);
        out.append(",\"other\":{", 10);
        append_key_u64(out, "draws", p.other_draws, false);
        append_key_u64(out, "dispatches", p.other_dispatches);
        out.append("},\"entries\":", 12);
        append_entries_array(out, p.entries, max_entries, false);
        out.push_back('}');
        first = false;
    }
    out.push_back(']');
}

void append_texture_budget(std::string& out,
                           const TextureBudgetStats& tb,
                           const d3d12_state::DescriptorLiveCounts& dc) {
    out.append("\"texture_budget\":{", 18);
    append_key_u64(out, "budget_mb", tb.budget_bytes >> 20u, false);
    append_key_u64(out, "used_mb", tb.used_bytes >> 20u);
    append_key_u64(out, "peak_used_mb", tb.peak_used_bytes >> 20u);
    append_key_u64(out, "pending_mb", tb.pending_bytes >> 20u);
    append_key_u64(out, "pending_textures", tb.pending_textures);
    append_key_u64(out, "lru_evictions", tb.lru_evictions);
    append_key_u64(out, "lru_bytes_reclaimed_mb", tb.lru_bytes_reclaimed >> 20u);
    append_key_u64(out, "lru_rematerialized", tb.lru_rematerialized);
    append_key_u64(out, "lru_rematerialized_mb", tb.lru_rematerialized_bytes >> 20u);
    append_key_u64(out, "sync_copied_mb", tb.sync_copied_bytes >> 20u);
    append_key_u64(out, "sync_unchanged_mb", tb.sync_unchanged_bytes >> 20u);
    append_key_u64(out, "sync_unchanged_in_window_mb", tb.sync_unchanged_in_window_bytes >> 20u);
    append_key_u64(out, "sync_unchanged_non_window_mb", tb.sync_unchanged_non_window_bytes >> 20u);
    append_key_u64(out, "evictable_mb", tb.evictable_bytes >> 20u);
    append_key_u64(out, "pinned_mb", tb.pinned_bytes >> 20u);
    append_key_u64(out, "non_evictable_unpinned_mb", tb.non_evictable_unpinned_bytes >> 20u);
    append_key_u64(out, "evictable_count", tb.evictable_count);
    append_key_u64(out, "pinned_count", tb.pinned_count);
    append_key_u64(out, "non_evictable_unpinned_count", tb.non_evictable_unpinned_count);
    append_key_u64(out, "base_cap", tb.base_cap);
    append_key_u64(out, "current_cap", tb.current_cap);
    append_key_u64(out, "cap_changes", tb.cap_changes);
    append_key_u64(out, "textures_capped", tb.textures_capped);
    append_key_u64(out, "mips_dropped", tb.mips_dropped);
    append_key_u64(out, "mb_not_uploaded", tb.bytes_not_uploaded >> 20u);
    append_key_u64(out, "textures_restored", tb.textures_restored);
    append_key_u64(out, "pressure_tier", tb.pressure_tier);
    append_key_bool(out, "reclaim_active", tb.reclaim_active);
    out.append(",\"bind_group_slots\":{", 21);
    append_key_u64(out, "budget", dc.bind_group_slot_budget, false);
    append_key_u64(out, "peak_per_epoch", dc.peak_bind_groups_per_epoch);
    append_key_u64(out, "budget_overflows", dc.bind_group_budget_overflows);
    append_key_u64(out, "draws_dropped", dc.draws_dropped_no_slot);
    out.append("}}", 2);
}

void append_binding_fallbacks(std::string& out,
                              const BindingFallbacksSnapshot& bf,
                              size_t max_entries) {
    out.append("\"binding_fallbacks\":{", 21);
    append_key_u64(out, "total", bf.total, false);
    append_key_u64(out, "tracked", bf.tracked);
    append_key_u64(out, "max_hashes", bf.max_hashes);
    append_key_u64(out, "evicted", bf.evicted);
    out.append(",\"other\":{", 10);
    append_key_u64(out, "draws", bf.other.draws, false);
    append_key_u64(out, "dispatches", bf.other.dispatches);
    out.append(",\"reasons\":", 11);
    append_reasons_object(out, bf.other.reasons);
    out.append("},\"entries\":", 12);
    append_entries_array(out, bf.entries, max_entries, true);
    out.append(",\"phases\":", 10);
    append_phases_array(out, bf.phases, max_entries);
    out.append(",\"unresolved_reasons\":{", 23);
    bool first = true;
    for (size_t i = 0; i < kUnresolvedReasonKindCount; ++i) {
        const uint64_t n =
            saturating_add(bf.unresolved_reasons.draws[i], bf.unresolved_reasons.dispatches[i]);
        if (n == 0) {
            continue;
        }
        if (!first) {
            out.push_back(',');
        }
        append_json_string(out, unresolved_reason_kind_name(static_cast<UnresolvedReasonKind>(i)));
        out.push_back(':');
        append_u64(out, n);
        first = false;
    }
    for (const ReasonCount& rc : bf.extra_unresolved_reasons) {
        if (rc.count == 0 || rc.reason.empty()) {
            continue;
        }
        if (!first) {
            out.push_back(',');
        }
        append_json_string(out, rc.reason);
        out.push_back(':');
        append_u64(out, rc.count);
        first = false;
    }
    out.append("}}", 2);
}

void append_gpu_drop_table(std::string& out,
                           const GpuDropTableSnapshot& dt,
                           size_t max_entries) {
    out.append("\"gpu_drop_table\":{", 18);
    append_key_u64(out, "tracked", dt.tracked, false);
    append_key_u64(out, "max_hashes", dt.max_hashes);
    append_key_u64(out, "evicted", dt.evicted);
    out.append(",\"other\":{", 10);
    append_key_u64(out, "draws", dt.other.draws, false);
    append_key_u64(out, "dispatches", dt.other.dispatches);
    out.append(",\"reasons\":", 11);
    append_reasons_object(out, dt.other.reasons);
    out.append("},\"entries\":", 12);
    append_entries_array(out, dt.entries, max_entries, true);
    out.append(",\"phases\":", 10);
    append_phases_array(out, dt.phases, max_entries);
    out.push_back('}');
}

template <typename PoolStatsT>
void append_pool_stats(std::string& out, std::string_view key, const PoolStatsT& ps) {
    out.push_back(',');
    out.push_back('"');
    out.append(key);
    out.append("\":{", 3);
    append_key_u64(out, "buffers_created", ps.buffers_created, false);
    append_key_u64(out, "buffers_retired", ps.buffers_retired);
    append_key_u64(out, "slices_allocated", ps.slices_allocated);
    append_key_u64(out, "pool_wraps", ps.pool_wraps);
    append_key_u64(out, "frame_resets", ps.frame_resets);
    append_key_u64(out, "live_slabs", ps.live_slabs);
    append_key_u64(out, "live_bytes", ps.live_bytes);
    out.push_back('}');
}

void append_bridge_stats(std::string& out, const BrowserBridgeDiagSnapshot& bs) {
    out.append("\"bridge_stats\":{", 16);
    append_key_bool(out, "device_active", bs.device_active, false);
    append_pool_stats(out, "ro_pack", bs.ro_pack);
    append_pool_stats(out, "st_spill", bs.st_spill);
    out.append(",\"rect_list_expanded\":{", 23);
    append_key_u64(out, "pipeline_states", bs.rect_list_expanded.pipeline_states, false);
    append_key_u64(out, "draws_expanded", bs.rect_list_expanded.draws_expanded);
    append_key_u64(out, "draws_skipped", bs.rect_list_expanded.draws_skipped);
    append_key_u64(out, "draws_dropped", bs.rect_list_expanded.draws_dropped);
    out.append("}}", 2);
}

// Minimal recursive-descent reader for `BindingFallbackTable::detail_json()` and
// `DropTable::detail_json()`, keeping live-table capture strictly decoupled from their internals.
class DetailJsonReader {
public:
    explicit DetailJsonReader(std::string_view src) noexcept : src_(src) {}

    bool parse_table(uint64_t& tracked,
                     uint64_t& max_hashes,
                     uint64_t& evicted,
                     ShaderTableOther& other,
                     std::vector<ShaderTableEntry>& entries,
                     std::vector<ShaderTablePhase>& phases,
                     size_t max_entries) {
        skip_ws();
        if (!consume('{')) {
            return false;
        }
        skip_ws();
        if (consume('}')) {
            return true;
        }
        for (;;) {
            std::string key;
            if (!read_string(key)) {
                return false;
            }
            skip_ws();
            if (!consume(':')) {
                return false;
            }
            skip_ws();
            if (key == "tracked") {
                if (!read_u64(tracked)) return false;
            } else if (key == "max_hashes") {
                if (!read_u64(max_hashes)) return false;
            } else if (key == "evicted") {
                if (!read_u64(evicted)) return false;
            } else if (key == "other") {
                if (!read_other(other)) return false;
            } else if (key == "entries") {
                if (!read_entries(entries, max_entries)) return false;
            } else if (key == "phases") {
                if (!read_phases(phases, max_entries)) return false;
            } else {
                if (!skip_value(0)) return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            return consume('}');
        }
    }

private:
    static constexpr int kMaxSkipDepth = 16;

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

    static int hex_val(char c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    bool read_string(std::string& out) {
        skip_ws();
        if (!consume('"')) {
            return false;
        }
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    return false;
                }
                const char e = src_[pos_++];
                switch (e) {
                    case '"':
                    case '\\':
                    case '/':
                        out.push_back(e);
                        break;
                    case 'b':
                        out.push_back('\b');
                        break;
                    case 'f':
                        out.push_back('\f');
                        break;
                    case 'n':
                        out.push_back('\n');
                        break;
                    case 'r':
                        out.push_back('\r');
                        break;
                    case 't':
                        out.push_back('\t');
                        break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) {
                            return false;
                        }
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const int hv = hex_val(src_[pos_++]);
                            if (hv < 0) return false;
                            cp = (cp << 4u) | static_cast<unsigned>(hv);
                        }
                        if (cp <= 0x7fu) {
                            out.push_back(static_cast<char>(cp));
                        } else {
                            out.push_back('?');
                        }
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool read_u64(uint64_t& out) noexcept {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            return false;
        }
        uint64_t val = 0;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const uint64_t digit = static_cast<uint64_t>(src_[pos_++] - '0');
            if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
                val = std::numeric_limits<uint64_t>::max();
            } else {
                val = val * 10u + digit;
            }
        }
        out = val;
        return true;
    }

    static bool parse_hex64(std::string_view text, uint64_t& out) noexcept {
        if (text.size() >= 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
            text.remove_prefix(2);
        }
        if (text.empty() || text.size() > 16) {
            return false;
        }
        uint64_t val = 0;
        for (const char c : text) {
            const int hv = hex_val(c);
            if (hv < 0) {
                return false;
            }
            val = (val << 4u) | static_cast<uint64_t>(hv);
        }
        out = val;
        return true;
    }

    bool read_reasons(std::vector<ReasonCount>& out) {
        skip_ws();
        if (!consume('{')) {
            return false;
        }
        out.clear();
        skip_ws();
        if (consume('}')) {
            return true;
        }
        for (;;) {
            ReasonCount rc;
            if (!read_string(rc.reason)) return false;
            skip_ws();
            if (!consume(':')) return false;
            if (!read_u64(rc.count)) return false;
            if (rc.count != 0 && !rc.reason.empty()) {
                out.push_back(std::move(rc));
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            return consume('}');
        }
    }

    bool read_other(ShaderTableOther& out) {
        skip_ws();
        if (!consume('{')) {
            return false;
        }
        out = {};
        skip_ws();
        if (consume('}')) {
            return true;
        }
        for (;;) {
            std::string key;
            if (!read_string(key)) return false;
            skip_ws();
            if (!consume(':')) return false;
            skip_ws();
            if (key == "draws") {
                if (!read_u64(out.draws)) return false;
            } else if (key == "dispatches") {
                if (!read_u64(out.dispatches)) return false;
            } else if (key == "reasons") {
                if (!read_reasons(out.reasons)) return false;
            } else {
                if (!skip_value(0)) return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            return consume('}');
        }
    }

    bool read_entry(ShaderTableEntry& out) {
        skip_ws();
        if (!consume('{')) {
            return false;
        }
        out = {};
        skip_ws();
        if (consume('}')) {
            return true;
        }
        for (;;) {
            std::string key;
            if (!read_string(key)) return false;
            skip_ws();
            if (!consume(':')) return false;
            skip_ws();
            if (key == "hash") {
                std::string hex;
                if (!read_string(hex) || !parse_hex64(hex, out.hash)) return false;
            } else if (key == "draws") {
                if (!read_u64(out.draws)) return false;
            } else if (key == "dispatches") {
                if (!read_u64(out.dispatches)) return false;
            } else if (key == "undercount_max") {
                if (!read_u64(out.undercount_max)) return false;
            } else if (key == "reasons") {
                if (!read_reasons(out.reasons)) return false;
            } else {
                if (!skip_value(0)) return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            return consume('}');
        }
    }

    bool read_entries(std::vector<ShaderTableEntry>& out, size_t max_entries) {
        skip_ws();
        if (!consume('[')) {
            return false;
        }
        out.clear();
        skip_ws();
        if (consume(']')) {
            return true;
        }
        for (;;) {
            if (max_entries == 0 || out.size() < max_entries) {
                ShaderTableEntry e;
                if (!read_entry(e)) return false;
                out.push_back(std::move(e));
            } else {
                if (!skip_value(0)) return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            return consume(']');
        }
    }

    bool read_phase(ShaderTablePhase& out, size_t max_entries) {
        skip_ws();
        if (!consume('{')) {
            return false;
        }
        out = {};
        skip_ws();
        if (consume('}')) {
            return true;
        }
        for (;;) {
            std::string key;
            if (!read_string(key)) return false;
            skip_ws();
            if (!consume(':')) return false;
            skip_ws();
            if (key == "name") {
                if (!read_string(out.name)) return false;
            } else if (key == "tracked") {
                if (!read_u64(out.tracked)) return false;
            } else if (key == "draws") {
                if (!read_u64(out.draws)) return false;
            } else if (key == "dispatches") {
                if (!read_u64(out.dispatches)) return false;
            } else if (key == "evicted") {
                if (!read_u64(out.evicted)) return false;
            } else if (key == "other") {
                ShaderTableOther o;
                if (!read_other(o)) return false;
                out.other_draws = o.draws;
                out.other_dispatches = o.dispatches;
            } else if (key == "entries") {
                if (!read_entries(out.entries, max_entries)) return false;
            } else {
                if (!skip_value(0)) return false;
            }
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            return consume('}');
        }
    }

    bool read_phases(std::vector<ShaderTablePhase>& out, size_t max_entries) {
        skip_ws();
        if (!consume('[')) {
            return false;
        }
        out.clear();
        skip_ws();
        if (consume(']')) {
            return true;
        }
        for (;;) {
            ShaderTablePhase p;
            if (!read_phase(p, max_entries)) return false;
            out.push_back(std::move(p));
            skip_ws();
            if (consume(',')) {
                skip_ws();
                continue;
            }
            return consume(']');
        }
    }

    bool skip_value(int depth) {
        if (depth > kMaxSkipDepth) {
            return false;
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return false;
        }
        const char c = src_[pos_];
        if (c == '"') {
            std::string ignored;
            return read_string(ignored);
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!read_string(k)) return false;
                skip_ws();
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (consume(',')) {
                    skip_ws();
                    continue;
                }
                return consume('}');
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (consume(',')) {
                    skip_ws();
                    continue;
                }
                return consume(']');
            }
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            ++pos_;
            while (pos_ < src_.size()) {
                const char n = src_[pos_];
                if ((n >= '0' && n <= '9') || n == '.' || n == 'e' || n == 'E' || n == '+' ||
                    n == '-') {
                    ++pos_;
                } else {
                    break;
                }
            }
            return true;
        }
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

}  // namespace

BindingFallbacksSnapshot capture_binding_fallbacks_snapshot(
    const d3d12_guest::BindingFallbackTable& table,
    size_t max_entries) {
    BindingFallbacksSnapshot out;
    out.total = table.total();
    out.unresolved_reasons = table.unresolved_reason_counts();
    const std::string detail = table.detail_json();
    DetailJsonReader reader(detail);
    if (!reader.parse_table(out.tracked,
                            out.max_hashes,
                            out.evicted,
                            out.other,
                            out.entries,
                            out.phases,
                            max_entries)) {
        out.tracked = table.tracked();
        out.max_hashes = d3d12_guest::BindingFallbackTable::kMaxHashes;
        out.entries.clear();
        out.phases.clear();
    }
    return out;
}

GpuDropTableSnapshot capture_gpu_drop_table_snapshot(
    const d3d12_guest::DropTable& table,
    size_t max_entries) {
    GpuDropTableSnapshot out;
    const std::string detail = table.detail_json();
    DetailJsonReader reader(detail);
    if (!reader.parse_table(out.tracked,
                            out.max_hashes,
                            out.evicted,
                            out.other,
                            out.entries,
                            out.phases,
                            max_entries)) {
        out.tracked = table.tracked();
        out.max_hashes = d3d12_guest::DropTable::kMaxHashes;
        out.entries.clear();
        out.phases.clear();
    }
    return out;
}

BrowserGpuDiagSnapshot capture_browser_gpu_diagnostics_snapshot(size_t max_table_entries) {
    BrowserGpuDiagSnapshot snap;
    snap.texture_budget = texture_budget().stats();
    snap.descriptor_counts = d3d12_state::descriptor_live_counts();
    snap.binding_fallbacks =
        capture_binding_fallbacks_snapshot(d3d12_guest::binding_fallback_table(), max_table_entries);
    snap.gpu_drop_table =
        capture_gpu_drop_table_snapshot(d3d12_guest::drop_table(), max_table_entries);
    snap.bridge_stats.rect_list_expanded.draws_dropped =
        d3d12_guest::work_total(d3d12_guest::Work::DrawsRectList);
    snap.indirect_skips_json = indirect_skip_table().json();
    snap.storage_format_hints_json = storage_format_hints_json();
    snap.ring_oversize_json = ring_oversize::json();
    if (dyn_heap::enabled() || dyn_index::enabled()) {
        snap.dyn_heap_json = dyn_heap::report_json();
    }
    if (const auto device = d3d12_xs_exports::current_device()) {
        snap.bridge_stats.device_active = true;
        snap.bridge_stats.ro_pack = device->state_bridge().ro_pack_pool_stats();
        snap.bridge_stats.st_spill = device->state_bridge().st_spill_pool_stats();
        snap.bridge_stats.rect_list_expanded.pipeline_states =
            device->counter(d3d12_guest::xbox::Counter::RectListPipelineStates);
        snap.bridge_stats.rect_list_expanded.draws_expanded =
            device->counter(d3d12_guest::xbox::Counter::RectListDrawsExpanded);
        snap.bridge_stats.rect_list_expanded.draws_skipped =
            device->counter(d3d12_guest::xbox::Counter::RectListDrawsSkipped);
    }
    return snap;
}

void append_browser_gpu_diagnostics_json(std::string& out,
                                         const BrowserGpuDiagSnapshot& snapshot,
                                         size_t max_table_entries) {
    const size_t est_entries =
        snapshot.binding_fallbacks.entries.size() + snapshot.gpu_drop_table.entries.size();
    const size_t capped_est =
        (max_table_entries > 0) ? std::min(est_entries, max_table_entries * 2u) : est_entries;
    out.reserve(out.size() + 1024u + capped_est * 128u);

    append_texture_budget(out, snapshot.texture_budget, snapshot.descriptor_counts);
    out.push_back(',');
    append_binding_fallbacks(out, snapshot.binding_fallbacks, max_table_entries);
    out.push_back(',');
    append_gpu_drop_table(out, snapshot.gpu_drop_table, max_table_entries);
    out.push_back(',');
    append_bridge_stats(out, snapshot.bridge_stats);
    if (!snapshot.indirect_skips_json.empty()) {
        out.append(",\"indirect_skips\":", 18);
        out.append(snapshot.indirect_skips_json);
    }
    if (!snapshot.storage_format_hints_json.empty()) {
        out.append(",\"storage_format_hints\":", 24);
        out.append(snapshot.storage_format_hints_json);
    }
    if (!snapshot.dyn_heap_json.empty()) {
        out.append(",\"dyn_heap\":", 12);
        out.append(snapshot.dyn_heap_json);
    }
    if (!snapshot.ring_oversize_json.empty()) {
        out.append(",\"ring_oversize\":");
        out.append(snapshot.ring_oversize_json);
    }
}

std::string format_browser_gpu_diagnostics_fields(const BrowserGpuDiagSnapshot& snapshot,
                                                  size_t max_table_entries) {
    std::string out;
    append_browser_gpu_diagnostics_json(out, snapshot, max_table_entries);
    return out;
}

std::string browser_gpu_diagnostics_json(const BrowserGpuDiagSnapshot& snapshot,
                                         size_t max_table_entries) {
    std::string out;
    out.push_back('{');
    append_browser_gpu_diagnostics_json(out, snapshot, max_table_entries);
    out.push_back('}');
    return out;
}

void append_browser_gpu_diagnostics_json(std::string& out, size_t max_table_entries) {
    const BrowserGpuDiagSnapshot snap = capture_browser_gpu_diagnostics_snapshot(max_table_entries);
    append_browser_gpu_diagnostics_json(out, snap, max_table_entries);
}

std::string format_browser_gpu_diagnostics_fields(size_t max_table_entries) {
    const BrowserGpuDiagSnapshot snap = capture_browser_gpu_diagnostics_snapshot(max_table_entries);
    return format_browser_gpu_diagnostics_fields(snap, max_table_entries);
}

std::string browser_gpu_diagnostics_json(size_t max_table_entries) {
    const BrowserGpuDiagSnapshot snap = capture_browser_gpu_diagnostics_snapshot(max_table_entries);
    return browser_gpu_diagnostics_json(snap, max_table_entries);
}

}  // namespace playgta6::gpu

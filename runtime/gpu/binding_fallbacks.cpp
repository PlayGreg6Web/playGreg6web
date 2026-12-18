#include "gpu/binding_fallbacks.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>

namespace playgta6::gpu::d3d12_guest {

BindingFallbackTable& binding_fallback_table() {
    static BindingFallbackTable t;
    return t;
}

namespace {
std::string reasons_json(const BindingFallbackTable::Counts& c) {
    std::string o = "{";
    bool first = true;
    for (size_t i = 0; i < BindingFallbackTable::kReasons; ++i) {
        const uint64_t n = c.draws[i] + c.dispatches[i];
        if (n == 0) continue;
        o += std::string(first ? "" : ",") + "\"" + BindingFallbackTable::reason_name(i) + "\":" + std::to_string(n);
        first = false;
    }
    return o + "}";
}
std::string unresolved_reasons_json(const BindingFallbackTable::UnresolvedReasonCounts& c) {
    std::string o = "{";
    bool first = true;
    for (size_t i = 0; i < BindingFallbackTable::kUnresolvedReasonKinds; ++i) {
        const uint64_t n = c.draws[i] + c.dispatches[i];
        if (n == 0) continue;
        o += std::string(first ? "" : ",") + "\"" +
             unresolved_reason_kind_name(static_cast<UnresolvedReasonKind>(i)) + "\":" + std::to_string(n);
        first = false;
    }
    return o + "}";
}
std::string unresolved_reason_mask_json(uint32_t mask) {
    std::string o = "[";
    bool first = true;
    for (size_t i = 1; i < BindingFallbackTable::kUnresolvedReasonKinds && i < 32; ++i) {
        if ((mask & (uint32_t{1} << i)) == 0) continue;
        o += std::string(first ? "" : ",") + "\"" +
             unresolved_reason_kind_name(static_cast<UnresolvedReasonKind>(i)) + "\"";
        first = false;
    }
    return o + "]";
}
}  // namespace

std::string BindingFallbackTable::detail_json() const {
    std::vector<std::pair<uint64_t, BoundedHashCounts<kReasons>::Entry>> v;
    std::vector<uint32_t> v_masks;
    Counts other;
    UnresolvedReasonCounts unresolved_reasons;
    uint64_t evicted = 0;
    std::string phases;
    {
        std::lock_guard<std::mutex> lock(mu_);
        v = map_.sorted();
        v_masks.reserve(v.size());
        for (const auto& e : v) {
            auto it = per_hash_unresolved_masks_.find(e.first);
            v_masks.push_back(it != per_hash_unresolved_masks_.end() ? it->second : 0u);
        }
        other = map_.other();
        unresolved_reasons = unresolved_reasons_;
        evicted = map_.evictions();
        phases = phases_.json(&BindingFallbackTable::reason_name);
    }
    std::string o = "{\"tracked\": " + std::to_string(v.size()) + ", \"max_hashes\": " + std::to_string(kMaxHashes) +
                    ", \"evicted\": " + std::to_string(evicted) + ", \"other\": {\"draws\": " + std::to_string(other.sum_draws()) +
                    ", \"dispatches\": " + std::to_string(other.sum_dispatches()) +
                    ", \"reasons\": " + reasons_json(other) + "}, \"entries\": [";
    bool first = true;
    for (size_t idx = 0; idx < v.size(); ++idx) {
        const auto& e = v[idx];
        const uint32_t mask = v_masks[idx] & ~1u;
        char h[24];
        std::snprintf(h, sizeof h, "0x%016" PRIx64, e.first);
        o += std::string(first ? "" : ", ") + "{\"hash\": \"" + h + "\", \"draws\": " +
             std::to_string(e.second.counts.sum_draws()) + ", \"dispatches\": " +
             std::to_string(e.second.counts.sum_dispatches()) + ", \"reasons\": " + reasons_json(e.second.counts) +
             (mask != 0 ? ", \"unresolved_reasons\": " + unresolved_reason_mask_json(mask) : std::string()) +
             (e.second.floor ? ", \"undercount_max\": " + std::to_string(e.second.floor) : std::string()) + "}";
        first = false;
    }
    return o + "], \"phases\": " + phases + ", \"unresolved_reasons\": " + unresolved_reasons_json(unresolved_reasons) +
           "}";
}

}  // namespace playgta6::gpu::d3d12_guest

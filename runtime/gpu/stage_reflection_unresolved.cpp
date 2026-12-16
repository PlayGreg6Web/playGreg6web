#include "gpu/stage_reflection.h"

// Split out of stage_reflection.cpp (line budget): per-reason counts of unresolved bindings.

namespace playgta6::gpu {

UnresolvedReasonSummary summarize_unresolved_reasons(const StageReflectionIndex& index) noexcept {
    UnresolvedReasonSummary summary;
    for (const auto& [hash, stage] : index) {
        (void)hash;
        bool stage_had_unresolved = false;
        for (const ReflectedBinding& b : stage.bindings) {
            if (b.source != ReflectedSource::Unresolved) {
                continue;
            }
            stage_had_unresolved = true;
            ++summary.total_unresolved_bindings;
            const size_t ridx = static_cast<size_t>(b.unresolved_reason_kind);
            if (ridx < summary.by_reason.size()) {
                ++summary.by_reason[ridx];
            }
        }
        if (stage_had_unresolved) {
            ++summary.stages_with_unresolved;
        }
    }
    return summary;
}

bool match_input_semantic_name(const char* elem_name, std::string_view want_name) noexcept {
    if (elem_name == nullptr) {
        return false;
    }
    for (size_t i = 0; i < want_name.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(elem_name[i]);
        if (ca == 0u) {
            return false;
        }
        const unsigned char cb = static_cast<unsigned char>(want_name[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32u) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32u) : cb;
        if (la != lb) {
            return false;
        }
    }
    return elem_name[want_name.size()] == '\0';
}

}  // namespace playgta6::gpu

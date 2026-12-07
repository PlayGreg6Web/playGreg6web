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

}  // namespace playgta6::gpu

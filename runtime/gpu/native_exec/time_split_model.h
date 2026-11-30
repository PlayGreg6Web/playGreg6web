// Native executor: --gpu-time-per-dispatch. The adapter has no timestamp-query-inside-passes, so a pass can only
// be timed as a whole and its time lands on one shader hash. This mode ends the open pass before an operation
// that would be attributed to a different shader (a compute pass: before every dispatch; a render pass: before
// the first draw of a different pipeline) and begins the next pass with its own timestamp pair. Only the pass
// boundaries change: every command is still encoded, in order, with the same state (the split reuses
// Encoder::end_segment / resume_*, which carry bind groups, pipeline and dynamic state across). A debug aid,
// slow by design. This file holds the decision, pure logic.
#pragma once

#include <cstdint>

namespace playgta6::gpu::native_exec {

// The open pass of the kind the next operation belongs to.
struct TimeSplitPass {
    bool open = false;        // a pass of that kind is open
    bool timed = false;       // it carries a timestamp pair
    uint64_t key = 0;         // the timing key it is attributed to (shader hash, inline text hash, 0 = unknown)
    uint32_t ops = 0;         // dispatches / draws encoded into it so far
    bool discards = false;    // render: an attachment is stored as Discard (a split would reload undefined data)
};

// True: end the open pass and begin a new timed one before the operation keyed `op_key`.
//  - can_time false (no free query slot or the frame's query set is full): never split, the pass stays as it is.
//  - compute: one pass per dispatch, so split whenever the pass already ran one (or is not timed / keyed
//    differently).
//  - render: one pass per run of draws of the same pipeline, so split only when the key changes (or the pass
//    is not timed), and never across a discarded attachment: the split must not change what is drawn.
inline bool time_split_wanted(bool enabled, bool can_time, const TimeSplitPass& p, bool compute_op, uint64_t op_key) {
    if (!enabled || !can_time || !p.open) return false;
    if (compute_op) return !p.timed || p.ops > 0 || p.key != op_key;
    if (p.discards) return false;
    return !p.timed || p.key != op_key;
}

}  // namespace playgta6::gpu::native_exec

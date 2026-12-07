#include "os/xmem_slab_reclaim.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>

namespace playgta6::os::xmem_slab_reclaim {

void SlabReclaimPlan::clear_results() noexcept {
    triggered = false;
    total_slab_bytes = 0;
    soft_limit_bytes = 0;
    target_bytes = 0;
    reclaimable_bytes = 0;
    projected_slab_bytes = 0;
    max_va_before = 0;
    max_va_after = 0;
    total_slabs = 0;
    empty_slabs_releasable = 0;
    evacuated_slabs_releasable = 0;
    frames_to_move = 0;
    skipped_dense_slabs = 0;
    skipped_no_target_slabs = 0;
    skipped_budget_slabs = 0;
    moves.clear();
    releasable_slabs.clear();
}

void SlabReclaimPlan::reserve_for(size_t max_slabs, size_t max_moves) {
    moves.reserve(max_moves);
    releasable_slabs.reserve(max_slabs);
    scratch_order_.reserve(max_slabs);
    scratch_avail_free_.reserve(max_slabs);
    scratch_dst_used_.reserve(max_slabs);
    scratch_released_.reserve(max_slabs);
    scratch_pending_.reserve(max_slabs);
}

void plan_downward_evacuation(const SlabDescriptor* slabs,
                              size_t slab_count,
                              const SlabReclaimConfig& config,
                              SlabReclaimPlan& out) {
    out.clear_results();
    out.soft_limit_bytes = config.soft_limit_bytes;
    const uint64_t effective_target =
        (config.target_bytes == 0 || config.target_bytes > config.soft_limit_bytes)
            ? config.soft_limit_bytes
            : config.target_bytes;
    out.target_bytes = effective_target;

    if (slabs == nullptr || slab_count == 0) {
        return;
    }

    const uint64_t frame_size =
        config.frame_size_bytes != 0 ? config.frame_size_bytes : kFrameSizeBytes;

    uint64_t total_bytes = 0;
    uint64_t max_va_before = 0;
    bool already_sorted = true;
    for (size_t i = 0; i < slab_count; ++i) {
        total_bytes += slabs[i].size_bytes;
        const uint64_t end_va = slabs[i].base_va + slabs[i].size_bytes;
        if (end_va > max_va_before) {
            max_va_before = end_va;
        }
        if (i > 0) {
            const bool less = (slabs[i].base_va < slabs[i - 1].base_va) ||
                              (slabs[i].base_va == slabs[i - 1].base_va &&
                               slabs[i].slab_index < slabs[i - 1].slab_index);
            if (less) {
                already_sorted = false;
            }
        }
    }

    out.total_slabs = static_cast<uint32_t>(slab_count);
    out.total_slab_bytes = total_bytes;
    out.projected_slab_bytes = total_bytes;
    out.max_va_before = max_va_before;
    out.max_va_after = max_va_before;

    if (total_bytes <= config.soft_limit_bytes) {
        return;
    }
    out.triggered = true;

    if (slab_count <= config.min_retained_slabs) {
        return;
    }

    // Build sorted view (ascending by base_va) using reusable scratch buffers.
    auto& order = out.scratch_order_;
    order.resize(slab_count);
    for (size_t i = 0; i < slab_count; ++i) {
        order[i] = static_cast<uint32_t>(i);
    }
    if (!already_sorted) {
        std::sort(order.begin(), order.end(), [slabs](uint32_t a, uint32_t b) noexcept {
            if (slabs[a].base_va != slabs[b].base_va) {
                return slabs[a].base_va < slabs[b].base_va;
            }
            return slabs[a].slab_index < slabs[b].slab_index;
        });
    }

    auto& avail_free = out.scratch_avail_free_;
    auto& dst_used = out.scratch_dst_used_;
    auto& released = out.scratch_released_;
    auto& pending = out.scratch_pending_;
    avail_free.resize(slab_count);
    dst_used.assign(slab_count, 0u);
    released.assign(slab_count, 0u);

    uint64_t prefix_free = 0;
    for (size_t k = 0; k < slab_count; ++k) {
        const SlabDescriptor& s = slabs[order[k]];
        const uint64_t total_frames = s.size_bytes / frame_size;
        const uint64_t used_frames = uint64_t{s.mapped_frames} + uint64_t{s.retired_frames} +
                                     uint64_t{s.unmapped_homed_frames};
        const uint64_t cap_free = total_frames > used_frames ? (total_frames - used_frames) : 0;
        const uint32_t clamped_free =
            static_cast<uint32_t>(std::min<uint64_t>(s.free_frames, cap_free));
        const uint32_t avail = clamped_free > config.min_dst_free_reserve_frames
                                   ? (clamped_free - config.min_dst_free_reserve_frames)
                                   : 0u;
        avail_free[k] = avail;
        prefix_free += avail;
    }

    size_t dst_cursor = 0;
    uint64_t projected = total_bytes;
    uint32_t remaining_slabs = static_cast<uint32_t>(slab_count);

    // Single highest-VA-descending sweep:
    //   - Drains high-VA tail first, maximally lowering max_va.
    //   - Lets lower-VA slabs (even currently empty ones) serve as downward compaction receivers
    //     for multiple sparse high-VA donors before ever being released themselves.
    //   - Guarantees dst.base_va < src.base_va and zero chained dst -> src moves.
    for (size_t hi_iter = slab_count; hi_iter > 0; --hi_iter) {
        const size_t hi = hi_iter - 1;
        prefix_free -= avail_free[hi];

        if (projected <= effective_target || remaining_slabs <= config.min_retained_slabs) {
            break;
        }
        if (dst_used[hi] != 0) {
            continue;
        }

        const SlabDescriptor& donor = slabs[order[hi]];
        if (donor.mapped_frames != 0 || donor.retired_frames != 0) {
            continue;
        }

        if (donor.unmapped_homed_frames == 0) {
            released[hi] = 1u;
            out.releasable_slabs.push_back(donor.slab_index);
            ++out.empty_slabs_releasable;
            out.reclaimable_bytes += donor.size_bytes;
            projected -= donor.size_bytes;
            --remaining_slabs;
            continue;
        }

        const uint64_t total_frames = donor.size_bytes / frame_size;
        if (total_frames == 0) {
            continue;
        }
        if (config.max_donor_unmapped_frames != 0 &&
            donor.unmapped_homed_frames > config.max_donor_unmapped_frames) {
            ++out.skipped_dense_slabs;
            continue;
        }
        if (config.max_donor_fill_pct < 100u &&
            static_cast<uint64_t>(donor.unmapped_homed_frames) * 100ULL >
                total_frames * static_cast<uint64_t>(config.max_donor_fill_pct)) {
            ++out.skipped_dense_slabs;
            continue;
        }

        if (config.max_frames_per_pass != 0 &&
            static_cast<uint64_t>(out.frames_to_move) + donor.unmapped_homed_frames >
                config.max_frames_per_pass) {
            ++out.skipped_budget_slabs;
            continue;
        }

        if (donor.unmapped_homed_frames > prefix_free) {
            ++out.skipped_no_target_slabs;
            continue;
        }

        while (dst_cursor < hi && avail_free[dst_cursor] == 0) {
            ++dst_cursor;
        }

        pending.clear();
        uint32_t need = donor.unmapped_homed_frames;
        bool hit_move_budget = false;
        for (size_t j = dst_cursor; j < hi && need > 0; ++j) {
            if (avail_free[j] == 0) {
                continue;
            }
            const SlabDescriptor& dst = slabs[order[j]];
            if (dst.base_va >= donor.base_va) {
                break;
            }
            if (config.max_moves_per_pass != 0 &&
                out.moves.size() + pending.size() >= config.max_moves_per_pass) {
                hit_move_budget = true;
                break;
            }
            const uint32_t take = std::min(need, avail_free[j]);
            pending.push_back(SlabReclaimPlan::PendingSlice{static_cast<uint32_t>(j), take});
            need -= take;
        }

        if (need != 0) {
            if (hit_move_budget) {
                ++out.skipped_budget_slabs;
            } else {
                ++out.skipped_no_target_slabs;
            }
            continue;
        }

        // All-or-nothing commit: donor becomes 100% empty and releasable.
        for (const auto& slice : pending) {
            const SlabDescriptor& dst = slabs[order[slice.sorted_pos]];
            out.moves.push_back(EvacuationMove{donor.slab_index, dst.slab_index, slice.frame_count});
            avail_free[slice.sorted_pos] -= slice.frame_count;
            dst_used[slice.sorted_pos] += slice.frame_count;
        }
        prefix_free -= donor.unmapped_homed_frames;
        while (dst_cursor < hi && avail_free[dst_cursor] == 0) {
            ++dst_cursor;
        }

        released[hi] = 1u;
        out.releasable_slabs.push_back(donor.slab_index);
        ++out.evacuated_slabs_releasable;
        out.frames_to_move += donor.unmapped_homed_frames;
        out.reclaimable_bytes += donor.size_bytes;
        projected -= donor.size_bytes;
        --remaining_slabs;
    }

    out.projected_slab_bytes = projected;
    uint64_t max_va_after = 0;
    for (size_t k = 0; k < slab_count; ++k) {
        if (released[k] == 0) {
            const SlabDescriptor& s = slabs[order[k]];
            const uint64_t end_va = s.base_va + s.size_bytes;
            if (end_va > max_va_after) {
                max_va_after = end_va;
            }
        }
    }
    out.max_va_after = max_va_after;
}

SlabReclaimPlan plan_downward_evacuation(const SlabDescriptor* slabs,
                                         size_t slab_count,
                                         const SlabReclaimConfig& config) {
    SlabReclaimPlan plan;
    plan_downward_evacuation(slabs, slab_count, config, plan);
    return plan;
}

void record_plan(SlabReclaimTelemetry& telemetry, const SlabReclaimPlan& plan) noexcept {
    ++telemetry.plan_calls;
    if (plan.total_slab_bytes > telemetry.peak_slab_bytes_seen) {
        telemetry.peak_slab_bytes_seen = plan.total_slab_bytes;
    }
    if (!plan.triggered) {
        return;
    }
    ++telemetry.triggered_plans;
    if (!plan.releasable_slabs.empty()) {
        ++telemetry.plans_with_reclaim;
    }
    telemetry.total_moves_planned += plan.moves.size();
    telemetry.total_frames_planned += plan.frames_to_move;
    telemetry.total_empty_slabs_planned += plan.empty_slabs_releasable;
    telemetry.total_evacuated_slabs_planned += plan.evacuated_slabs_releasable;
    telemetry.total_bytes_planned += plan.reclaimable_bytes;
    if (plan.reclaimable_bytes > telemetry.peak_reclaim_pass_bytes) {
        telemetry.peak_reclaim_pass_bytes = plan.reclaimable_bytes;
    }
}

void record_execution(SlabReclaimTelemetry& telemetry,
                      uint32_t moves_executed,
                      uint32_t frames_executed,
                      uint32_t slabs_released,
                      uint64_t bytes_reclaimed) noexcept {
    telemetry.total_moves_executed += moves_executed;
    telemetry.total_frames_executed += frames_executed;
    telemetry.total_slabs_released += slabs_released;
    telemetry.total_bytes_reclaimed += bytes_reclaimed;
}

size_t format_telemetry_summary(const SlabReclaimTelemetry& t,
                                char* buf,
                                size_t cap) noexcept {
    if (buf == nullptr || cap == 0) {
        return 0;
    }
    const int n = std::snprintf(
        buf, cap,
        "plans=%llu triggered=%llu reclaim_passes=%llu moves=%llu/%llu frames=%llu/%llu "
        "slabs_rel=%llu empty_plan=%llu evac_plan=%llu reclaimed_mib=%llu peak_slab_mib=%llu",
        static_cast<unsigned long long>(t.plan_calls),
        static_cast<unsigned long long>(t.triggered_plans),
        static_cast<unsigned long long>(t.plans_with_reclaim),
        static_cast<unsigned long long>(t.total_moves_executed),
        static_cast<unsigned long long>(t.total_moves_planned),
        static_cast<unsigned long long>(t.total_frames_executed),
        static_cast<unsigned long long>(t.total_frames_planned),
        static_cast<unsigned long long>(t.total_slabs_released),
        static_cast<unsigned long long>(t.total_empty_slabs_planned),
        static_cast<unsigned long long>(t.total_evacuated_slabs_planned),
        static_cast<unsigned long long>(t.total_bytes_reclaimed >> 20),
        static_cast<unsigned long long>(t.peak_slab_bytes_seen >> 20));
    if (n <= 0) {
        buf[0] = '\0';
        return 0;
    }
    return static_cast<size_t>(n) >= cap ? (cap - 1) : static_cast<size_t>(n);
}

bool verify_plan_invariants(const SlabDescriptor* slabs,
                            size_t slab_count,
                            const SlabReclaimPlan& plan,
                            uint64_t frame_size_bytes) {
    if (slabs == nullptr && slab_count != 0) {
        return false;
    }
    const uint64_t frame_size = frame_size_bytes != 0 ? frame_size_bytes : kFrameSizeBytes;
    std::unordered_map<uint32_t, const SlabDescriptor*> by_id;
    by_id.reserve(slab_count);
    uint64_t sum_bytes = 0;
    for (size_t i = 0; i < slab_count; ++i) {
        if (!by_id.emplace(slabs[i].slab_index, &slabs[i]).second) {
            return false;  // duplicate slab_index in input
        }
        sum_bytes += slabs[i].size_bytes;
    }
    if (plan.total_slab_bytes != sum_bytes || plan.total_slabs != slab_count) {
        return false;
    }

    std::unordered_map<uint32_t, uint64_t> outgoing;
    std::unordered_map<uint32_t, uint64_t> incoming;
    uint64_t total_moved = 0;
    for (const auto& mv : plan.moves) {
        if (mv.frame_count == 0 || mv.src_slab == mv.dst_slab) {
            return false;
        }
        const auto src_it = by_id.find(mv.src_slab);
        const auto dst_it = by_id.find(mv.dst_slab);
        if (src_it == by_id.end() || dst_it == by_id.end()) {
            return false;
        }
        const SlabDescriptor* src = src_it->second;
        const SlabDescriptor* dst = dst_it->second;
        if (dst->base_va >= src->base_va) {
            return false;  // must be strictly downward
        }
        if (src->mapped_frames != 0 || src->retired_frames != 0) {
            return false;
        }
        outgoing[mv.src_slab] += mv.frame_count;
        incoming[mv.dst_slab] += mv.frame_count;
        total_moved += mv.frame_count;
    }
    if (total_moved != plan.frames_to_move) {
        return false;
    }

    // No chained moves (no slab is both src and dst) and no receiver overflow.
    for (const auto& [dst_id, in_frames] : incoming) {
        if (outgoing.count(dst_id) != 0) {
            return false;
        }
        const SlabDescriptor* dst = by_id[dst_id];
        const uint64_t total_frames = dst->size_bytes / frame_size;
        const uint64_t used_frames = uint64_t{dst->mapped_frames} + uint64_t{dst->retired_frames} +
                                     uint64_t{dst->unmapped_homed_frames};
        const uint64_t cap_free = total_frames > used_frames ? (total_frames - used_frames) : 0;
        if (in_frames > std::min<uint64_t>(dst->free_frames, cap_free)) {
            return false;
        }
    }

    // Every releasable slab must be unique, never a receiver, 0-mapped, 0-retired, and 100% drained.
    std::unordered_set<uint32_t> releasable_set;
    releasable_set.reserve(plan.releasable_slabs.size());
    uint64_t sum_reclaimable = 0;
    uint32_t empty_count = 0;
    uint32_t evac_count = 0;
    for (const uint32_t id : plan.releasable_slabs) {
        if (!releasable_set.insert(id).second) {
            return false;
        }
        const auto it = by_id.find(id);
        if (it == by_id.end() || incoming.count(id) != 0) {
            return false;
        }
        const SlabDescriptor* s = it->second;
        if (s->mapped_frames != 0 || s->retired_frames != 0) {
            return false;
        }
        const uint64_t out_frames = outgoing.count(id) != 0 ? outgoing[id] : 0;
        if (out_frames != s->unmapped_homed_frames) {
            return false;
        }
        if (s->unmapped_homed_frames == 0) {
            ++empty_count;
        } else {
            ++evac_count;
        }
        sum_reclaimable += s->size_bytes;
    }

    // Every donor with outgoing moves must be completely drained and listed in releasable_slabs.
    for (const auto& [src_id, out_frames] : outgoing) {
        if (releasable_set.count(src_id) == 0) {
            return false;
        }
        if (out_frames != by_id[src_id]->unmapped_homed_frames) {
            return false;
        }
    }

    if (empty_count != plan.empty_slabs_releasable ||
        evac_count != plan.evacuated_slabs_releasable) {
        return false;
    }
    if (sum_reclaimable != plan.reclaimable_bytes ||
        plan.projected_slab_bytes != sum_bytes - sum_reclaimable) {
        return false;
    }
    return true;
}

}  // namespace playgta6::os::xmem_slab_reclaim

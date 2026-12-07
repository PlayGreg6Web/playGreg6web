#include "gpu/state_bridge_prune.h"

#include <algorithm>
#include <functional>
#include <mutex>
#include <shared_mutex>

#include "gpu/state_bridge.h"

namespace playgta6::gpu::bridge::prune {

namespace {

struct RetiredCandidate {
    uint32_t resource_id = 0;
    uint64_t retired_present = 0;
    bool keep = false;
};

struct LastUseCandidate {
    uint32_t resource_id = 0;
    uint64_t tick = 0;
};

bool retired_window_elapsed(uint64_t retired_present, uint64_t current_present) noexcept {
    return current_present >= kRetiredRetentionPresents &&
           retired_present <= current_present - kRetiredRetentionPresents;
}

void add_stat(std::atomic<uint64_t>& counter, size_t delta) noexcept {
    if (delta != 0u) {
        counter.fetch_add(delta, std::memory_order_relaxed);
    }
}

void sync_retired_queue_hints(DevicePruneState& st) {
    st.oldest_retired_present.store(
        st.retired_queue.empty() ? UINT64_MAX : st.retired_queue.front().retired_present,
        std::memory_order_release);
    st.retired_queue_size.store(st.retired_queue.size(), std::memory_order_release);
    if (st.retired_queue.empty()) {
        std::deque<RetiredStamp>().swap(st.retired_queue);
    }
}

template <typename HashContainer>
void compact_and_count(HashContainer& map, size_t* compacted) {
    if (compact_hash_buckets(map)) {
        ++(*compacted);
    }
}

}  // namespace

void StateBridgePruner::record_retired_locked(StateBridgeDevice& dev, uint32_t resource_id) {
    const uint64_t present = dev.prune_state_.synced_present.load(std::memory_order_acquire);
    dev.retired_resources_[resource_id] = present;
    if (dev.prune_state_.retired_queue.empty()) {
        dev.prune_state_.oldest_retired_present.store(present, std::memory_order_release);
    }
    dev.prune_state_.retired_queue.push_back(RetiredStamp{resource_id, present});
    dev.prune_state_.retired_queue_size.store(dev.prune_state_.retired_queue.size(), std::memory_order_release);
}

void StateBridgePruner::on_unregister_batch(StateBridgeDevice& dev) {
    const uint64_t present = dev.prune_state_.synced_present.load(std::memory_order_acquire);
    const size_t rq = dev.prune_state_.retired_queue_size.load(std::memory_order_relaxed);
    const uint64_t oldest = dev.prune_state_.oldest_retired_present.load(std::memory_order_relaxed);
    const bool retired_due = rq >= kDeadEntryWatermark && retired_window_elapsed(oldest, present);
    const bool views_due = dev.prune_state_.free_view_count.load(std::memory_order_relaxed) >= kDeadEntryWatermark;
    const bool shared_due = dev.prune_state_.stale_shared_links.load(std::memory_order_relaxed) >= kDeadEntryWatermark;
    if (!retired_due && !views_due && !shared_due) {
        return;
    }
    if (retired_due) prune_retired_resources(dev, present);
    if (shared_due) prune_device_shared_links(dev);
    if (views_due) prune_views(dev);
    dev.prune_state_.prune_passes.fetch_add(1u, std::memory_order_relaxed);
}

void StateBridgePruner::on_present_frame(StateBridgeDevice& dev, uint64_t present_count) {
    dev.prune_state_.synced_present.store(present_count, std::memory_order_release);

    uint64_t last_prune = dev.prune_state_.last_prune_present.load(std::memory_order_relaxed);
    if (present_count >= last_prune && present_count - last_prune >= kPrunePresentInterval) {
        if (dev.prune_state_.last_prune_present.compare_exchange_strong(
                last_prune, present_count, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            prune_retired_resources(dev, present_count);
            prune_resource_last_use(dev, /*advance_window=*/true);
            prune_device_shared_links(dev);
            prune_views(dev);
            dev.prune_state_.prune_passes.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
    }

    // Outside periodic cadence: drain any table that exceeded its dead-entry watermark.
    if (dev.prune_state_.last_use_backlog.load(std::memory_order_relaxed)) {
        prune_resource_last_use(dev, /*advance_window=*/false);
    }
    on_unregister_batch(dev);
}

size_t StateBridgePruner::prune_now(StateBridgeDevice& dev, bool force) {
    const uint64_t present = dev.prune_state_.synced_present.load(std::memory_order_acquire);
    if (!force) {
        on_unregister_batch(dev);
        return 0u;
    }
    dev.prune_state_.last_prune_present.store(present, std::memory_order_release);
    size_t total = prune_retired_resources(dev, present);
    total += prune_resource_last_use(dev, /*advance_window=*/true);
    total += prune_device_shared_links(dev);
    total += prune_views(dev);
    dev.prune_state_.prune_passes.fetch_add(1u, std::memory_order_relaxed);
    return total;
}

size_t StateBridgePruner::prune_retired_resources(StateBridgeDevice& dev, uint64_t current_present) {
    std::vector<RetiredCandidate> candidates;
    size_t compacted = 0u;
    {
        std::unique_lock lock(dev.resources_mutex_);
        auto& q = dev.prune_state_.retired_queue;
        size_t popped = 0u;
        while (!q.empty() && popped < kMaxRetiredPruneBatch &&
               retired_window_elapsed(q.front().retired_present, current_present)) {
            const RetiredStamp stamp = q.front();
            q.pop_front();
            ++popped;
            const auto it = dev.retired_resources_.find(stamp.resource_id);
            if (it != dev.retired_resources_.end() && it->second == stamp.retired_present) {
                candidates.push_back(RetiredCandidate{stamp.resource_id, stamp.retired_present, false});
            }
        }
        sync_retired_queue_hints(dev.prune_state_);
        if (candidates.empty()) {
            compact_and_count(dev.retired_resources_, &compacted);
            add_stat(dev.prune_state_.buckets_compacted, compacted);
            return 0u;
        }
    }

    // Verify outside resources_mutex_ (zero lock nesting): never prune a retired ID still pinned
    // by an unexecuted command list, active in the current frame, or queued for deferred destroy.
    for (RetiredCandidate& c : candidates) {
        if (dev.recorded_counts_.contains(c.resource_id)) {
            c.keep = true;
        }
    }
    {
        std::lock_guard rlock(dev.retire_mutex_);
        for (RetiredCandidate& c : candidates) {
            if (!c.keep &&
                (dev.frame_used_resources_.count(c.resource_id) != 0u ||
                 dev.deferred_destroy_set_.count(c.resource_id) != 0u)) {
                c.keep = true;
            }
        }
    }

    size_t pruned = 0u;
    {
        std::unique_lock lock(dev.resources_mutex_);
        auto& q = dev.prune_state_.retired_queue;
        for (const RetiredCandidate& c : candidates) {
            const auto it = dev.retired_resources_.find(c.resource_id);
            if (it == dev.retired_resources_.end() || it->second != c.retired_present) {
                continue;  // Re-registered or re-retired concurrently.
            }
            if (c.keep) {
                it->second = current_present;
                q.push_back(RetiredStamp{c.resource_id, current_present});
            } else {
                dev.retired_resources_.erase(it);
                ++pruned;
            }
        }
        sync_retired_queue_hints(dev.prune_state_);
        compact_and_count(dev.retired_resources_, &compacted);
    }

    add_stat(dev.prune_state_.retired_pruned, pruned);
    add_stat(dev.prune_state_.buckets_compacted, compacted);
    return pruned;
}

size_t StateBridgePruner::prune_resource_last_use(StateBridgeDevice& dev, bool advance_window) {
    std::vector<LastUseCandidate> candidates;
    size_t compacted = 0u;
    bool hit_batch_cap = false;
    {
        std::lock_guard rlock(dev.retire_mutex_);
        const uint64_t stale_before = dev.prune_state_.prev_window_use_tick;
        const uint64_t cur_tick = dev.resource_use_tick_;
        if (stale_before != 0u && !dev.resource_last_use_.empty()) {
            for (const auto& [id, tick] : dev.resource_last_use_) {
                if (tick <= stale_before &&
                    dev.frame_used_resources_.count(id) == 0u &&
                    dev.deferred_destroy_set_.count(id) == 0u) {
                    candidates.push_back(LastUseCandidate{id, tick});
                    if (candidates.size() >= kMaxLastUsePruneBatch) {
                        hit_batch_cap = true;
                        break;
                    }
                }
            }
        }
        if (advance_window) {
            dev.prune_state_.prev_window_use_tick = cur_tick;
        }
        compact_and_count(dev.frame_used_resources_, &compacted);
        compact_and_count(dev.deferred_destroy_set_, &compacted);
        trim_vector_capacity(dev.deferred_destroys_, kCmdListEntryFloor);
        if (candidates.empty()) {
            dev.prune_state_.last_use_backlog.store(false, std::memory_order_relaxed);
            compact_and_count(dev.resource_last_use_, &compacted);
            add_stat(dev.prune_state_.buckets_compacted, compacted);
            return 0u;
        }
    }

    // Preserve 100% of live registered textures and buffers (even if untouched for hours).
    {
        std::shared_lock lock(dev.resources_mutex_);
        candidates.erase(
            std::remove_if(candidates.begin(), candidates.end(),
                           [&](const LastUseCandidate& c) {
                               return dev.textures_.find(c.resource_id) != dev.textures_.end() ||
                                      dev.buffer_va_.find(c.resource_id) != dev.buffer_va_.end();
                           }),
            candidates.end());
    }
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(),
                       [&](const LastUseCandidate& c) { return dev.recorded_counts_.contains(c.resource_id); }),
        candidates.end());

    size_t pruned = 0u;
    {
        std::lock_guard rlock(dev.retire_mutex_);
        for (const LastUseCandidate& c : candidates) {
            const auto it = dev.resource_last_use_.find(c.resource_id);
            if (it != dev.resource_last_use_.end() && it->second == c.tick &&
                dev.frame_used_resources_.count(c.resource_id) == 0u &&
                dev.deferred_destroy_set_.count(c.resource_id) == 0u) {
                dev.resource_last_use_.erase(it);
                ++pruned;
            }
        }
        compact_and_count(dev.resource_last_use_, &compacted);
    }

    dev.prune_state_.last_use_backlog.store(hit_batch_cap && pruned != 0u, std::memory_order_relaxed);
    add_stat(dev.prune_state_.last_use_pruned, pruned);
    add_stat(dev.prune_state_.buckets_compacted, compacted);
    return pruned;
}

size_t StateBridgePruner::prune_device_shared_links(StateBridgeDevice& dev) {
    size_t pruned = 0u;
    size_t compacted = 0u;
    {
        std::lock_guard lock(dev.shared_bg_mutex_);
        if (dev.device_shared_groups_.empty()) {
            pruned = dev.device_shared_by_resource_.size() + dev.stale_shared_resource_links_;
            dev.device_shared_by_content_.clear();
            dev.device_shared_by_resource_.clear();
            std::deque<std::pair<uint64_t, uint32_t>>().swap(dev.warm_shared_lru_);
            dev.warm_shared_count_ = 0u;
            dev.stale_shared_resource_links_ = 0u;
        } else {
            for (auto it = dev.device_shared_by_resource_.begin(); it != dev.device_shared_by_resource_.end();) {
                std::vector<uint32_t>& ids = it->second;
                const size_t before = ids.size();
                ids.erase(std::remove_if(ids.begin(), ids.end(),
                                         [&](uint32_t bg_id) {
                                             return dev.device_shared_groups_.find(bg_id) ==
                                                    dev.device_shared_groups_.end();
                                         }),
                          ids.end());
                pruned += (before - ids.size());
                if (ids.empty()) {
                    it = dev.device_shared_by_resource_.erase(it);
                } else {
                    trim_vector_capacity(ids, kSharedVecCapTrimFloor);
                    ++it;
                }
            }
            dev.stale_shared_resource_links_ = 0u;
            if (dev.warm_shared_lru_.size() > dev.warm_shared_count_ * 2u + 64u) {
                dev.compact_warm_shared_lru_locked();
            }
        }
        dev.prune_state_.stale_shared_links.store(0u, std::memory_order_release);
        compact_and_count(dev.device_shared_by_resource_, &compacted);
        compact_and_count(dev.device_shared_groups_, &compacted);
        compact_and_count(dev.device_shared_by_content_, &compacted);
    }
    add_stat(dev.prune_state_.shared_links_pruned, pruned);
    add_stat(dev.prune_state_.buckets_compacted, compacted);
    return pruned;
}

size_t StateBridgePruner::prune_views(StateBridgeDevice& dev) {
    size_t tail_popped = 0u;
    size_t links_pruned = 0u;
    size_t compacted = 0u;
    {
        std::lock_guard lock(dev.views_mutex_);
        for (auto it = dev.views_by_texture_.begin(); it != dev.views_by_texture_.end();) {
            const uint32_t tex_key = it->first;
            std::vector<uint32_t>& ids = it->second;
            const size_t before = ids.size();
            ids.erase(std::remove_if(ids.begin(), ids.end(),
                                     [&](uint32_t id) {
                                         if (id == 0u || id > dev.view_live_.size() || dev.view_live_[id - 1u] == 0u) {
                                             return true;
                                         }
                                         const ViewRecord& rec = dev.views_[id - 1u];
                                         return rec.texture_id != tex_key && rec.resource_id != tex_key;
                                     }),
                      ids.end());
            links_pruned += (before - ids.size());
            if (ids.empty()) {
                it = dev.views_by_texture_.erase(it);
            } else {
                trim_vector_capacity(ids, kSharedVecCapTrimFloor);
                ++it;
            }
        }

        // std::deque::pop_back() never invalidates pointers/references to remaining live views.
        while (!dev.view_live_.empty() && dev.view_live_.back() == 0u) {
            dev.views_.pop_back();
            dev.view_live_.pop_back();
            ++tail_popped;
        }
        const size_t new_len = dev.views_.size();
        if (new_len == 0u) {
            std::deque<ViewRecord>().swap(dev.views_);
            std::deque<uint8_t>().swap(dev.view_live_);
            std::vector<uint32_t>().swap(dev.free_views_);
        } else if (!dev.free_views_.empty()) {
            dev.free_views_.erase(
                std::remove_if(dev.free_views_.begin(), dev.free_views_.end(),
                               [&](uint32_t id) {
                                   return id == 0u || id > new_len || dev.view_live_[id - 1u] != 0u;
                               }),
                dev.free_views_.end());
            // Sort descending so intern_view() reuses the lowest free IDs first (.back()).
            std::sort(dev.free_views_.begin(), dev.free_views_.end(), std::greater<uint32_t>{});
            dev.free_views_.erase(std::unique(dev.free_views_.begin(), dev.free_views_.end()),
                                  dev.free_views_.end());
            trim_vector_capacity(dev.free_views_, kCmdListEntryFloor);
        }
        dev.prune_state_.free_view_count.store(dev.free_views_.size(), std::memory_order_release);
        compact_and_count(dev.view_ids_, &compacted);
        compact_and_count(dev.views_by_texture_, &compacted);
    }
    add_stat(dev.prune_state_.views_tail_trimmed, tail_popped);
    add_stat(dev.prune_state_.view_texture_links_pruned, links_pruned);
    add_stat(dev.prune_state_.buckets_compacted, compacted);
    return tail_popped + links_pruned;
}

PruneStats StateBridgePruner::stats(const StateBridgeDevice& dev) noexcept {
    PruneStats out{};
    out.prune_passes = dev.prune_state_.prune_passes.load(std::memory_order_relaxed);
    out.retired_pruned = dev.prune_state_.retired_pruned.load(std::memory_order_relaxed);
    out.last_use_pruned = dev.prune_state_.last_use_pruned.load(std::memory_order_relaxed);
    out.shared_links_pruned = dev.prune_state_.shared_links_pruned.load(std::memory_order_relaxed);
    out.views_tail_trimmed = dev.prune_state_.views_tail_trimmed.load(std::memory_order_relaxed);
    out.view_texture_links_pruned = dev.prune_state_.view_texture_links_pruned.load(std::memory_order_relaxed);
    out.buckets_compacted = dev.prune_state_.buckets_compacted.load(std::memory_order_relaxed);
    return out;
}

MemoryFootprint StateBridgePruner::inspect_footprint(const StateBridgeDevice& dev) {
    MemoryFootprint fp{};
    {
        std::shared_lock lock(dev.resources_mutex_);
        fp.retired_resources = dev.retired_resources_.size();
        fp.retired_buckets = dev.retired_resources_.bucket_count();
        fp.retired_queue = dev.prune_state_.retired_queue.size();
    }
    {
        std::lock_guard lock(dev.retire_mutex_);
        fp.resource_last_use = dev.resource_last_use_.size();
        fp.resource_last_use_buckets = dev.resource_last_use_.bucket_count();
    }
    {
        std::lock_guard lock(dev.shared_bg_mutex_);
        fp.shared_by_resource = dev.device_shared_by_resource_.size();
        fp.shared_by_resource_buckets = dev.device_shared_by_resource_.bucket_count();
        for (const auto& [rid, vec] : dev.device_shared_by_resource_) {
            (void)rid;
            fp.shared_by_resource_vec_cap += vec.capacity();
        }
    }
    {
        std::lock_guard lock(dev.views_mutex_);
        fp.views_size = dev.views_.size();
        fp.view_live_size = dev.view_live_.size();
        fp.live_views = dev.view_ids_.size();
        fp.free_views_size = dev.free_views_.size();
        fp.free_views_cap = dev.free_views_.capacity();
        fp.views_by_texture = dev.views_by_texture_.size();
        fp.views_by_texture_buckets = dev.views_by_texture_.bucket_count();
    }
    return fp;
}

CommandListBridgeCapacities StateBridgePruner::inspect_bridge_capacities(const CommandListBridge& bridge) {
    CommandListBridgeCapacities cap{};
    {
        std::lock_guard lock(bridge.cache_mutex_);
        cap.memory_groups_cap = bridge.memory_groups_.capacity();
        cap.memory_groups_data = bridge.memory_groups_.data();
        cap.memory_group_index_buckets = bridge.memory_group_index_.bucket_count();
        cap.pinned_budget_cap = bridge.pinned_budget_bgs_.capacity();
        cap.pinned_budget_data = bridge.pinned_budget_bgs_.data();
        cap.pinned_budget_set_buckets = bridge.pinned_budget_set_.bucket_count();
        cap.scoped_bind_groups_buckets = bridge.scoped_bind_groups_.bucket_count();
        cap.refresh_owned_cap = bridge.refresh_owned_ids_.capacity();
    }
    {
        std::lock_guard lock(bridge.recorded_mutex_);
        cap.recorded_resources_buckets = bridge.recorded_resources_.bucket_count();
    }
    return cap;
}

}  // namespace playgta6::gpu::bridge::prune

// Storage relocation home bookkeeping of Device (counts, cold reclaim, home lookups), split from
// gpu/d3d12_guest_resources.cpp to keep it within its file line budget.
#include "gpu/d3d12_guest_resources.h"
#include "gpu/wide_storage_coalesce.h"

#include <algorithm>
#include <mutex>

namespace playgta6::gpu::d3d12_guest {

size_t Device::relocated_storage_count() const {
    std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
    return storage_relocations_.size();
}

uint64_t Device::relocated_storage_bytes() const {
    std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
    return storage_relocation_bytes_;
}

uint64_t Device::relocated_storage_dedicated_bytes() const {
    std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
    return storage_relocation_lru_.dedicated_bytes();
}

size_t Device::reclaim_cold_storage_homes(uint64_t cur_present, CommandEncoder& out) {
    if (cur_present < reloc_policy::kColdReclaimIdlePresents ||
        storage_dedicated_bytes_.load(std::memory_order_relaxed) <= kStorageColdSoftBudgetBytes) {
        return 0;
    }

    bridge_->advance_present_frame(presents(), out);

    std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
    if (storage_relocation_lru_.dedicated_bytes() <= kStorageColdSoftBudgetBytes) {
        storage_dedicated_bytes_.store(storage_relocation_lru_.dedicated_bytes(), std::memory_order_relaxed);
        return 0;
    }

    std::array<StorageLru::Node*, kStorageColdMaxVictimsPerPresent> victims{};
    const size_t victim_count = storage_relocation_lru_.select_cold_dedicated(
        cur_present, reloc_policy::kColdReclaimIdlePresents, kStorageColdSoftBudgetBytes,
        kStorageColdTargetBudgetBytes, victims.data(), victims.size(),
        [this](const StorageLru::Node& n) {
            const uint32_t id = n.entry->buffer_id;
            return !bridge_->is_resource_used_in_frame(id) && !bridge_->is_resource_recorded(id);
        });
    if (victim_count == 0) {
        return 0;
    }

    std::array<uint32_t, kStorageColdMaxVictimsPerPresent> victim_ids{};
    size_t erased_count = 0;
    for (size_t i = 0; i < victim_count; ++i) {
        RelocatedStorage* entry = victims[i]->entry;
        const auto it = storage_relocations_.find(RelocatedStorageKey{entry->va, entry->size, entry->dedicated});
        if (it == storage_relocations_.end() || !it->second.dedicated) {
            continue;
        }
        const uint32_t old_id = it->second.buffer_id;
        victim_ids[erased_count++] = old_id;
        storage_relocation_lru_.erase(&it->second.lru_node);
        storage_relocation_bytes_ -= std::min(storage_relocation_bytes_, it->second.slot_capacity);
        if (it->second.wide) {
            storage_wide_bytes_ -= std::min(storage_wide_bytes_, it->second.slot_capacity);
            wide_storage::erase_wide_key(storage_wide_keys_, it->first);
        }
        const uint64_t hkey = storage_home_key(old_id, it->second.offset);
        storage_home_index_.erase(hkey);
        storage_home_spans_.erase(hkey);
        storage_page_index_.remove(&it->second);
        crosscheck_storage_.erase(&it->second);
        storage_unprimed_.erase(&it->second);
        storage_slot_tracker_.erase(&it->second);
        reloc_policy_stats_.note_eviction(it->second.va, reloc_policy::EvictReason::ColdReclaim);
        reloc_home_stats::global().note_evict(it->first.va, it->first.size, true, reloc_policy::EvictReason::ColdReclaim);
        storage_relocations_.erase(it);
        relocation_evictions_.fetch_add(1, std::memory_order_relaxed);
    }
    storage_dedicated_bytes_.store(storage_relocation_lru_.dedicated_bytes(), std::memory_order_relaxed);
    if (erased_count == 0) {
        return 0;
    }

    const std::span<const uint32_t> ids(victim_ids.data(), erased_count);
    storage_relocation_buffers_.erase(
        std::remove_if(storage_relocation_buffers_.begin(), storage_relocation_buffers_.end(),
                       [ids](uint32_t id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); }),
        storage_relocation_buffers_.end());
    {
        std::unique_lock<std::shared_mutex> id_lock(storage_home_ids_mutex_);
        for (const uint32_t id : ids) {
            storage_home_ids_.erase(id);
        }
    }
    bridge_->unregister_resources(ids);
    for (const uint32_t id : ids) {
        bridge_->destroy_or_defer_resource(id, out);
        reloc_policy::global_slot_dirty_tracker().clear_buffer(this, id);
    }
    return erased_count;
}

size_t Device::evict_non_wide_dedicated_for_soft_bytes_locked(uint64_t present, uint64_t need, CommandEncoder& enc) {
    // Enforce soft byte cap across ALL relocated storage bytes (including wide homes), while
    // protecting wide homes used in the current or previous present from soft eviction.
    if (!reloc_policy::over_soft_bytes(storage_relocation_bytes_, need)) {
        return 0;
    }
    std::array<StorageLru::Node*, reloc_policy::kSoftDedicatedByteEvictCap> victims{};
    size_t victim_count = 0;
    uint64_t projected = storage_relocation_bytes_;
    constexpr size_t kMaxScan = reloc_policy::kSoftDedicatedByteEvictCap * 8u;
    size_t scanned = 0;
    for (StorageLru::Node* n = storage_relocation_lru_.dedicated_front();
         n != nullptr && victim_count < victims.size() && scanned < kMaxScan &&
         reloc_policy::over_soft_bytes(projected, need);
         n = StorageLru::dedicated_next(n), ++scanned) {
        if (!reloc_policy::can_evict_soft_home(present, n->last_used_present)) {
            break;  // dedicated list is oldest-first; remaining nodes are from current frame
        }
        if (n->entry == nullptr) {
            continue;
        }
        if (n->entry->wide && !reloc_policy::can_evict_soft_wide_home(present, n->last_used_present)) {
            continue;  // never evict wide homes touched in the current or previous present
        }
        victims[victim_count++] = n;
        projected -= std::min(projected, n->slot_capacity);
    }
    if (victim_count == 0) {
        return 0;
    }
    auto& dirty_tracker = reloc_policy::global_slot_dirty_tracker();
    size_t evicted = 0;
    for (size_t i = 0; i < victim_count; ++i) {
        RelocatedStorage* entry = victims[i]->entry;
        const auto it = storage_relocations_.find(RelocatedStorageKey{entry->va, entry->size, entry->dedicated});
        if (it == storage_relocations_.end() || !it->second.dedicated) {
            continue;
        }
        const uint32_t old_id = it->second.buffer_id;
        bridge_->unregister_resource(old_id);
        bridge_->advance_present_frame(presents(), enc);
        bridge_->destroy_or_defer_resource(old_id, enc);
        storage_relocation_buffers_.erase(
            std::remove(storage_relocation_buffers_.begin(), storage_relocation_buffers_.end(), old_id),
            storage_relocation_buffers_.end());
        note_storage_home_buffer(old_id, false);
        dirty_tracker.clear_buffer(this, old_id);
        reloc_home_stats::global().note_evict(it->second.va, it->second.size, true,
                                              reloc_policy::EvictReason::SoftBytes);
        storage_relocation_lru_.erase(&it->second.lru_node);
        storage_relocation_bytes_ -= std::min(storage_relocation_bytes_, it->second.slot_capacity);
        if (it->second.wide) {
            storage_wide_bytes_ -= std::min(storage_wide_bytes_, it->second.slot_capacity);
            wide_storage::erase_wide_key(storage_wide_keys_, it->first);
        }
        const uint64_t hkey = storage_home_key(old_id, it->second.offset);
        storage_home_index_.erase(hkey);
        storage_home_spans_.erase(hkey);
        storage_page_index_.remove(&it->second);
        crosscheck_storage_.erase(&it->second);
        storage_unprimed_.erase(&it->second);
        storage_slot_tracker_.erase(&it->second);
        reloc_policy_stats_.note_eviction(it->second.va, reloc_policy::EvictReason::SoftBytes);
        storage_relocations_.erase(it);
        relocation_evictions_.fetch_add(1, std::memory_order_relaxed);
        ++evicted;
    }
    storage_dedicated_bytes_.store(storage_relocation_lru_.dedicated_bytes(), std::memory_order_relaxed);
    return evicted;
}

size_t Device::relocated_storage_chunk_count() const {
    std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
    const size_t dedicated = storage_relocation_lru_.dedicated_size();
    return storage_relocation_buffers_.size() >= dedicated ? storage_relocation_buffers_.size() - dedicated : 0;
}

bool Device::storage_relocation_home(uint32_t buffer_id) const {
    std::shared_lock<std::shared_mutex> lock(storage_home_ids_mutex_);
    return storage_home_ids_.count(buffer_id) != 0;
}

void Device::note_storage_home_buffer(uint32_t buffer_id, bool live) {
    std::unique_lock<std::shared_mutex> lock(storage_home_ids_mutex_);
    if (live) {
        storage_home_ids_.insert(buffer_id);
    } else {
        storage_home_ids_.erase(buffer_id);
    }
}

bool Device::storage_homes_unmoved(const std::pair<uint32_t, uint64_t>* homes, size_t count, uint64_t since_epoch) {
    if (count == 0) {
        return true;
    }
    const uint64_t present = present_epoch();
    std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
    const auto find_home = [&](uint32_t buf_id, uint64_t off) -> RelocatedStorage* {
        const uint64_t key = storage_home_key(buf_id, off);
        if (const auto exact = storage_home_index_.find(key); exact != storage_home_index_.end()) {
            return &exact->second->second;
        }
        auto it = storage_home_spans_.upper_bound(key);
        if (it != storage_home_spans_.begin()) {
            --it;
            RelocatedStorage& rs = it->second->second;
            if (rs.buffer_id == buf_id && off >= rs.offset && off - rs.offset < rs.size) {
                return &rs;
            }
        }
        return nullptr;
    };
    for (size_t i = 0; i < count; ++i) {
        const RelocatedStorage* rs = find_home(homes[i].first, homes[i].second);
        if (rs == nullptr || rs->created_epoch > since_epoch) {
            return false;  // evicted, or handed to another range since: resolve again
        }
    }
    // Same LRU bookkeeping as a hit in relocate_storage_buffer (the #663 reuse guard counts it).
    for (size_t i = 0; i < count; ++i) {
        if (RelocatedStorage* rs = find_home(homes[i].first, homes[i].second)) {
            touch_storage_lru(*rs, present);
        }
    }
    return true;
}

bool Device::storage_home_range(uint32_t buffer_id, uint64_t offset, uint64_t* va, uint64_t* size) const {
    std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
    const uint64_t key = storage_home_key(buffer_id, offset);
    if (const auto found = storage_home_index_.find(key); found != storage_home_index_.end()) {
        *va = found->second->second.va;
        *size = found->second->second.size;
        return true;
    }
    auto it = storage_home_spans_.upper_bound(key);
    if (it != storage_home_spans_.begin()) {
        --it;
        const RelocatedStorage& rs = it->second->second;
        if (rs.buffer_id == buffer_id && offset >= rs.offset && offset - rs.offset < rs.size) {
            const uint64_t delta = offset - rs.offset;
            *va = rs.va + delta;
            *size = rs.size - delta;
            return true;
        }
    }
    return false;
}

void Device::touch_storage_lru(RelocatedStorage& r, uint64_t present) {
    storage_relocation_lru_.touch(&r.lru_node, present);
}

}  // namespace playgta6::gpu::d3d12_guest

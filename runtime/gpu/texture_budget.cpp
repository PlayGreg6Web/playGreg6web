#include "gpu/texture_budget.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <limits>

namespace playgta6::gpu {

namespace {

// Exact overflow-free integer check for `used_bytes * 100 >= budget_bytes * pct` (pct <= 100).
bool pct_at_least(uint64_t used_bytes, uint64_t budget_bytes, uint32_t pct) noexcept {
    if (budget_bytes == 0) {
        return false;
    }
    const uint64_t q = budget_bytes / 100u;
    const uint64_t r = budget_bytes % 100u;
    const uint64_t rem_prod = r * pct;
    const uint64_t req_full = q * pct + rem_prod / 100u;
    const uint64_t req_rem = rem_prod % 100u;
    return req_rem == 0 ? (used_bytes >= req_full) : (used_bytes > req_full);
}

uint64_t pct_of(uint64_t budget_bytes, uint32_t pct) noexcept {
    if (budget_bytes == 0) {
        return 0;
    }
    const uint64_t q = budget_bytes / 100u;
    const uint64_t r = budget_bytes % 100u;
    return q * pct + (r * pct) / 100u;
}

uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

uint32_t drop_for_side(uint32_t side, uint32_t mips, uint32_t cap) noexcept {
    if (cap == 0 || mips <= 1 || side <= cap) {
        return 0;
    }
    uint32_t drop = static_cast<uint32_t>(std::bit_width(side) - std::bit_width(cap));
    if ((side >> drop) > cap) {
        ++drop;
    }
    return std::min(drop, mips - 1u);
}

size_t hash_resource_id(uint32_t id, size_t mask) noexcept {
    uint32_t x = id;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return static_cast<size_t>(x) & mask;
}

}  // namespace

uint64_t texture_chain_bytes(uint32_t width, uint32_t height, uint32_t depth, uint32_t mips, uint32_t block_w,
                             uint32_t block_h, uint32_t block_bytes, uint32_t start_mip,
                             uint32_t array_layers) noexcept {
    if (block_w == 0 || block_h == 0 || block_bytes == 0 || array_layers == 0) {
        return 0;
    }
    const uint32_t eff_mips = std::max(mips, 1u);
    uint64_t total = 0;
    for (uint32_t m = start_mip; m < eff_mips; ++m) {
        const uint64_t w = m >= 32 ? 1u : std::max<uint64_t>(1u, width >> m);
        const uint64_t h = m >= 32 ? 1u : std::max<uint64_t>(1u, height >> m);
        const uint64_t d = m >= 32 ? 1u : std::max<uint64_t>(1u, depth >> m);
        const uint64_t bx = (w + block_w - 1u) / block_w;
        const uint64_t by = (h + block_h - 1u) / block_h;
        total += bx * by * d * uint64_t{array_layers} * block_bytes;
    }
    return total;
}

uint32_t cap_floor_for(uint32_t width, uint32_t height, uint32_t mips, uint32_t cap) noexcept {
    return drop_for_side(std::max(width, height), mips, cap);
}

uint32_t cap_floor_for_3d(uint32_t width, uint32_t height, uint32_t depth, uint32_t mips, uint32_t cap) noexcept {
    return drop_for_side(std::max({width, height, depth}), mips, cap);
}

uint32_t cap_for_pressure(uint64_t used_bytes, uint64_t budget_bytes, uint32_t base_cap) noexcept {
    uint32_t tier = 0;
    if (budget_bytes != 0) {
        if (pct_at_least(used_bytes, budget_bytes, kTextureCapHighPercent)) {
            tier = kTextureCapHigh;
        } else if (pct_at_least(used_bytes, budget_bytes, kTextureCapMediumPercent)) {
            tier = kTextureCapMedium;
        }
    }
    if (tier == 0) {
        return base_cap;
    }
    return base_cap == 0 ? tier : std::min(base_cap, tier);
}

BudgetPressureTier pressure_tier_for(uint64_t used_bytes, uint64_t budget_bytes) noexcept {
    if (budget_bytes == 0) {
        return BudgetPressureTier::Normal;
    }
    if (pct_at_least(used_bytes, budget_bytes, kTextureReclaimCriticalPercent)) {
        return BudgetPressureTier::Critical;
    }
    if (pct_at_least(used_bytes, budget_bytes, kTextureCapHighPercent)) {
        return BudgetPressureTier::High;
    }
    if (pct_at_least(used_bytes, budget_bytes, kTextureReclaimTriggerPercent)) {
        return BudgetPressureTier::Reclaim;
    }
    if (pct_at_least(used_bytes, budget_bytes, kTextureCapMediumPercent)) {
        return BudgetPressureTier::Medium;
    }
    return BudgetPressureTier::Normal;
}

uint64_t reclaim_target_bytes(uint64_t used_bytes, uint64_t budget_bytes, bool reclaim_active,
                              uint64_t incoming_bytes) noexcept {
    if (budget_bytes == 0) {
        return 0;
    }
    const uint64_t projected = saturating_add(used_bytes, incoming_bytes);
    const uint64_t target = pct_of(budget_bytes, kTextureReclaimTargetPercent);
    const bool triggered = pct_at_least(projected, budget_bytes, kTextureReclaimTriggerPercent);
    if (!triggered && !reclaim_active) {
        return 0;
    }
    if (projected <= target) {
        return 0;
    }
    return projected - target;
}

void TextureBudget::set_budget_bytes(uint64_t bytes) noexcept {
    budget_.store(bytes, std::memory_order_relaxed);
    budget_raise_.store(0, std::memory_order_relaxed);
    raise_at_gpu_sample_.store(0, std::memory_order_relaxed);
}

uint64_t TextureBudget::effective_budget_bytes() const noexcept {
    return saturating_add(budget_.load(std::memory_order_relaxed), budget_raise_.load(std::memory_order_relaxed));
}

void TextureBudget::set_base_cap(uint32_t cap) noexcept { base_cap_.store(cap, std::memory_order_relaxed); }

void TextureBudget::set_pressure_mip_cap_enabled(bool enabled) noexcept {
    pressure_mip_cap_enabled_.store(enabled, std::memory_order_relaxed);
}

bool TextureBudget::pressure_mip_cap_enabled() const noexcept {
    return pressure_mip_cap_enabled_.load(std::memory_order_relaxed);
}

void TextureBudget::reset() noexcept {
    budget_ = 0;
    budget_raise_ = 0;
    budget_raises_ = 0;
    budget_lowers_ = 0;
    gpu_local_usage_ = 0;
    gpu_local_budget_ = 0;
    raise_at_gpu_sample_ = 0;
    sync_copied_ = 0;
    sync_unchanged_ = 0;
    used_ = 0;
    pending_ = 0;
    peak_ = 0;
    base_cap_ = 0;
    last_cap_ = 0;
    pressure_mip_cap_enabled_.store(true, std::memory_order_relaxed);
    cap_changes_ = 0;
    capped_ = 0;
    mips_dropped_ = 0;
    bytes_skipped_ = 0;
    restored_ = 0;
    reallocs_ = 0;
    saved_ = 0;
    reclaim_active_.store(false, std::memory_order_relaxed);
    exhausted_frame_.store(UINT64_MAX, std::memory_order_relaxed);
    exhausted_used_.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(lru_mutex_);
    lru_nodes_.clear();
    lru_free_.clear();
    lru_hash_slots_.clear();
    lru_hash_mask_ = 0;
    lru_head_ = kInvalidLru;
    lru_tail_ = kInvalidLru;
    lru_live_count_ = 0;
    lru_live_atomic_.store(0, std::memory_order_relaxed);
    lru_tick_ = 0;
    lru_tracked_bytes_ = 0;
    lru_pinned_count_ = 0;
    lru_pending_count_ = 0;
    lru_evictable_bytes_ = 0;
    lru_pinned_bytes_ = 0;
    lru_non_evictable_unpinned_bytes_ = 0;
    lru_evictable_count_ = 0;
    lru_pinned_resident_count_ = 0;
    lru_non_evictable_unpinned_count_ = 0;
    lru_evictions_ = 0;
    lru_bytes_reclaimed_ = 0;
    latest_frame_ = 0;
    recreations_ = 0;
    recreated_bytes_ = 0;
    thrash_window_start_ = 0;
    thrash_window_count_ = 0;
    next_raise_frame_ = 0;
}

uint64_t TextureBudget::host_used() const noexcept {
    const uint64_t used = used_.load(std::memory_order_relaxed);
    const uint64_t pending = pending_.load(std::memory_order_relaxed);
    return used > pending ? used - pending : 0;
}

void TextureBudget::note_peak() noexcept {
    const uint64_t now = host_used();
    uint64_t peak = peak_.load(std::memory_order_relaxed);
    while (now > peak && !peak_.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
}

void TextureBudget::note_created(uint64_t bytes) noexcept {
    used_.fetch_add(bytes, std::memory_order_relaxed);
    note_peak();
}

void TextureBudget::note_destroyed(uint64_t bytes) noexcept {
    uint64_t cur = used_.load(std::memory_order_relaxed);
    uint64_t next = cur > bytes ? cur - bytes : 0;
    while (!used_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
        next = cur > bytes ? cur - bytes : 0;
    }
    const uint64_t budget = effective_budget_bytes();
    if (budget == 0 || host_used() <= pct_of(budget, kTextureReclaimTargetPercent)) {
        reclaim_active_.store(false, std::memory_order_relaxed);
    }
}

uint32_t TextureBudget::current_cap() noexcept {
    const uint32_t base_cap = base_cap_.load(std::memory_order_relaxed);
    const uint32_t cap = pressure_mip_cap_enabled_.load(std::memory_order_relaxed)
                             ? cap_for_pressure(host_used(), effective_budget_bytes(), base_cap)
                             : base_cap;
    const uint32_t prev = last_cap_.exchange(cap, std::memory_order_relaxed);
    if (prev != cap) {
        const uint64_t n = cap_changes_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 64) {  // bounded log: a use hovering at a threshold must not flood
            std::fprintf(stderr, "[gpu] texture size cap %u -> %u px (%llu of %llu MiB in use)\n", prev, cap,
                         static_cast<unsigned long long>(host_used() >> 20),
                         static_cast<unsigned long long>(effective_budget_bytes() >> 20));
        }
    }
    return cap;
}

void TextureBudget::note_capped(uint32_t mips, uint64_t bytes) noexcept {
    capped_.fetch_add(1, std::memory_order_relaxed);
    mips_dropped_.fetch_add(mips, std::memory_order_relaxed);
    bytes_skipped_.fetch_add(bytes, std::memory_order_relaxed);
}

uint32_t TextureBudget::cap_with_extra(uint64_t extra_bytes) const noexcept {
    const uint32_t base_cap = base_cap_.load(std::memory_order_relaxed);
    if (!pressure_mip_cap_enabled_.load(std::memory_order_relaxed)) {
        return base_cap;
    }
    return cap_for_pressure(saturating_add(host_used(), extra_bytes),
                            effective_budget_bytes(), base_cap);
}

bool TextureBudget::restore_fits(uint32_t width, uint32_t height, uint32_t mips, uint32_t target_floor,
                                 uint64_t extra_bytes) const noexcept {
    return cap_floor_for(width, height, mips, cap_with_extra(extra_bytes)) <= target_floor;
}

void TextureBudget::note_host_realloc(int64_t saved_delta) noexcept {
    reallocs_.fetch_add(1, std::memory_order_relaxed);
    if (saved_delta > 0) {
        const uint64_t d = static_cast<uint64_t>(saved_delta);
        note_destroyed(d);
        saved_.fetch_add(d, std::memory_order_relaxed);
    } else if (saved_delta < 0) {
        const uint64_t d = static_cast<uint64_t>(-saved_delta);
        note_created(d);
        uint64_t cur = saved_.load(std::memory_order_relaxed);
        while (!saved_.compare_exchange_weak(cur, cur > d ? cur - d : 0, std::memory_order_relaxed)) {
        }
    }
}

void TextureBudget::note_shrunk_released(uint64_t saved_bytes) noexcept {
    if (saved_bytes == 0) {
        return;
    }
    used_.fetch_add(saved_bytes, std::memory_order_relaxed);  // no peak: the full size leaves right after
    uint64_t cur = saved_.load(std::memory_order_relaxed);
    while (!saved_.compare_exchange_weak(cur, cur > saved_bytes ? cur - saved_bytes : 0, std::memory_order_relaxed)) {
    }
}

void TextureBudget::update_hysteresis_after_free_locked() noexcept {
    const uint64_t budget = effective_budget_bytes();
    if (budget == 0 || host_used() <= pct_of(budget, kTextureReclaimTargetPercent)) {
        reclaim_active_.store(false, std::memory_order_relaxed);
    }
}

void TextureBudget::add_resident_bucket_locked(const LruEntry& e) noexcept {
    if (!e.resident) {
        return;
    }
    if (e.pinned) {
        lru_pinned_bytes_ += e.bytes;
        ++lru_pinned_resident_count_;
    } else if (e.evictable) {
        lru_evictable_bytes_ += e.bytes;
        ++lru_evictable_count_;
    } else {
        lru_non_evictable_unpinned_bytes_ += e.bytes;
        ++lru_non_evictable_unpinned_count_;
    }
}

void TextureBudget::sub_resident_bucket_locked(const LruEntry& e) noexcept {
    if (!e.resident) {
        return;
    }
    if (e.pinned) {
        lru_pinned_bytes_ = lru_pinned_bytes_ >= e.bytes ? lru_pinned_bytes_ - e.bytes : 0;
        if (lru_pinned_resident_count_ > 0) {
            --lru_pinned_resident_count_;
        }
    } else if (e.evictable) {
        lru_evictable_bytes_ = lru_evictable_bytes_ >= e.bytes ? lru_evictable_bytes_ - e.bytes : 0;
        if (lru_evictable_count_ > 0) {
            --lru_evictable_count_;
        }
    } else {
        lru_non_evictable_unpinned_bytes_ =
            lru_non_evictable_unpinned_bytes_ >= e.bytes ? lru_non_evictable_unpinned_bytes_ - e.bytes : 0;
        if (lru_non_evictable_unpinned_count_ > 0) {
            --lru_non_evictable_unpinned_count_;
        }
    }
}

void TextureBudget::drop_pending_locked(const LruEntry& e) noexcept {
    if (e.resident) {
        return;
    }
    const uint64_t pending = pending_.load(std::memory_order_relaxed);
    pending_.store(pending > e.bytes ? pending - e.bytes : 0, std::memory_order_relaxed);
    if (lru_pending_count_ > 0) {
        --lru_pending_count_;
    }
}

uint32_t TextureBudget::lru_find_locked(uint32_t resource_id) const noexcept {
    if (lru_hash_slots_.empty()) {
        return kInvalidLru;
    }
    const size_t mask = lru_hash_mask_;
    size_t slot = hash_resource_id(resource_id, mask);
    for (;;) {
        const uint32_t stored = lru_hash_slots_[slot];
        if (stored == 0u) {
            return kInvalidLru;
        }
        const uint32_t idx = stored - 1u;
        if (lru_nodes_[idx].resource_id == resource_id) [[likely]] {
            return idx;
        }
        slot = (slot + 1u) & mask;
    }
}

void TextureBudget::lru_rehash_locked(size_t new_cap) {
    std::vector<uint32_t> next(new_cap, 0u);
    const size_t new_mask = new_cap - 1u;
    for (const uint32_t stored : lru_hash_slots_) {
        if (stored == 0u) {
            continue;
        }
        const uint32_t idx = stored - 1u;
        size_t slot = hash_resource_id(lru_nodes_[idx].resource_id, new_mask);
        while (next[slot] != 0u) {
            slot = (slot + 1u) & new_mask;
        }
        next[slot] = stored;
    }
    lru_hash_slots_.swap(next);
    lru_hash_mask_ = new_mask;
}

void TextureBudget::lru_insert_hash_locked(uint32_t resource_id, uint32_t node_idx) {
    if (lru_hash_slots_.empty()) {
        lru_rehash_locked(64u);
    } else if ((size_t{lru_live_count_} + 1u) * 2u > lru_hash_slots_.size()) {
        lru_rehash_locked(lru_hash_slots_.size() * 2u);
    }
    const size_t mask = lru_hash_mask_;
    size_t slot = hash_resource_id(resource_id, mask);
    while (lru_hash_slots_[slot] != 0u) {
        slot = (slot + 1u) & mask;
    }
    lru_hash_slots_[slot] = node_idx + 1u;
}

void TextureBudget::lru_erase_hash_locked(uint32_t resource_id) noexcept {
    if (lru_hash_slots_.empty()) {
        return;
    }
    const size_t mask = lru_hash_mask_;
    size_t slot = hash_resource_id(resource_id, mask);
    for (;;) {
        const uint32_t stored = lru_hash_slots_[slot];
        if (stored == 0u) {
            return;
        }
        if (lru_nodes_[stored - 1u].resource_id == resource_id) {
            break;
        }
        slot = (slot + 1u) & mask;
    }
    // Backward-shift deletion preserves linear-probing invariant without tombstones.
    size_t hole = slot;
    size_t cur = (hole + 1u) & mask;
    while (lru_hash_slots_[cur] != 0u) {
        const uint32_t cur_stored = lru_hash_slots_[cur];
        const size_t home = hash_resource_id(lru_nodes_[cur_stored - 1u].resource_id, mask);
        if (((hole - home) & mask) < ((cur - home) & mask)) {
            lru_hash_slots_[hole] = cur_stored;
            hole = cur;
        }
        cur = (cur + 1u) & mask;
    }
    lru_hash_slots_[hole] = 0u;
}

void TextureBudget::lru_move_front_locked(uint32_t idx) noexcept {
    if (idx == lru_head_) {
        return;
    }
    LruEntry& e = lru_nodes_[idx];
    const uint32_t prev = e.prev;
    const uint32_t next = e.next;
    if (prev != kInvalidLru) {
        lru_nodes_[prev].next = next;
    }
    if (next != kInvalidLru) {
        lru_nodes_[next].prev = prev;
    } else {
        lru_tail_ = prev;
    }
    e.prev = kInvalidLru;
    e.next = lru_head_;
    if (lru_head_ != kInvalidLru) {
        lru_nodes_[lru_head_].prev = idx;
    } else {
        lru_tail_ = idx;
    }
    lru_head_ = idx;
}

uint32_t TextureBudget::lru_alloc_node_locked() {
    if (!lru_free_.empty()) {
        const uint32_t idx = lru_free_.back();
        lru_free_.pop_back();
        return idx;
    }
    const uint32_t idx = static_cast<uint32_t>(lru_nodes_.size());
    lru_nodes_.emplace_back();
    return idx;
}

void TextureBudget::lru_erase_node_locked(uint32_t idx) noexcept {
    LruEntry& e = lru_nodes_[idx];
    lru_erase_hash_locked(e.resource_id);
    if (e.prev != kInvalidLru) {
        lru_nodes_[e.prev].next = e.next;
    } else {
        lru_head_ = e.next;
    }
    if (e.next != kInvalidLru) {
        lru_nodes_[e.next].prev = e.prev;
    } else {
        lru_tail_ = e.prev;
    }
    e.prev = kInvalidLru;
    e.next = kInvalidLru;
    e.resource_id = 0;
    --lru_live_count_;
    lru_live_atomic_.store(lru_live_count_, std::memory_order_relaxed);
    lru_free_.push_back(idx);
}

void TextureBudget::register_texture(uint32_t resource_id, uint64_t bytes, uint64_t frame, bool pinned,
                                     bool evictable, bool resident) {
    if (resource_id == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(lru_mutex_);
    const uint64_t tick = ++lru_tick_;
    latest_frame_ = std::max(latest_frame_, frame);
    const uint32_t existing = lru_find_locked(resource_id);
    if (existing != kInvalidLru) {
        LruEntry& e = lru_nodes_[existing];
        sub_resident_bucket_locked(e);
        lru_tracked_bytes_ = lru_tracked_bytes_ >= e.bytes ? (lru_tracked_bytes_ - e.bytes) + bytes : bytes;
        drop_pending_locked(e);
        if (!resident) {
            pending_.fetch_add(bytes, std::memory_order_relaxed);
            ++lru_pending_count_;
        }
        e.resident = resident;
        if (e.pinned != pinned) {
            if (pinned) {
                ++lru_pinned_count_;
            } else if (lru_pinned_count_ > 0) {
                --lru_pinned_count_;
            }
        }
        e.bytes = bytes;
        e.last_used_tick = tick;
        e.last_used_frame = std::max(e.last_used_frame, frame);
        e.pinned = pinned;
        e.evictable = evictable;
        add_resident_bucket_locked(e);
        lru_move_front_locked(existing);
        return;
    }
    const uint32_t idx = lru_alloc_node_locked();
    LruEntry& e = lru_nodes_[idx];
    e.resource_id = resource_id;
    e.bytes = bytes;
    e.last_used_tick = tick;
    e.last_used_frame = frame;
    e.evicted_frame = 0;
    e.pinned = pinned;
    e.evictable = evictable;
    e.resident = resident;
    e.prev = kInvalidLru;
    e.next = lru_head_;
    if (lru_head_ != kInvalidLru) {
        lru_nodes_[lru_head_].prev = idx;
    } else {
        lru_tail_ = idx;
    }
    lru_head_ = idx;
    lru_insert_hash_locked(resource_id, idx);
    ++lru_live_count_;
    lru_live_atomic_.store(lru_live_count_, std::memory_order_relaxed);
    lru_tracked_bytes_ += bytes;
    if (pinned) {
        ++lru_pinned_count_;
    }
    if (!resident) {
        pending_.fetch_add(bytes, std::memory_order_relaxed);
        ++lru_pending_count_;
    }
    add_resident_bucket_locked(e);
}

void TextureBudget::set_texture_resident(uint32_t resource_id) {
    if (resource_id == 0 || lru_live_atomic_.load(std::memory_order_relaxed) == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(lru_mutex_);
        const uint32_t idx = lru_find_locked(resource_id);
        if (idx == kInvalidLru || lru_nodes_[idx].resident) {
            return;
        }
        LruEntry& e = lru_nodes_[idx];
        drop_pending_locked(e);
        e.resident = true;
        add_resident_bucket_locked(e);
        if (e.evicted_frame != 0) {
            note_recreated_locked(e.evicted_frame - 1, e.bytes);
            e.evicted_frame = 0;
        }
    }
    note_peak();
}

void TextureBudget::touch_texture(uint32_t resource_id, uint64_t frame) {
    if (resource_id == 0 || lru_live_atomic_.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(lru_mutex_);
    const uint32_t idx = lru_find_locked(resource_id);
    if (idx == kInvalidLru) {
        return;
    }
    LruEntry& e = lru_nodes_[idx];
    e.last_used_tick = ++lru_tick_;
    if (frame > e.last_used_frame) {
        e.last_used_frame = frame;
    }
    latest_frame_ = std::max(latest_frame_, frame);
    lru_move_front_locked(idx);
}

void TextureBudget::update_texture_bytes(uint32_t resource_id, uint64_t new_bytes) {
    if (resource_id == 0 || lru_live_atomic_.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(lru_mutex_);
    const uint32_t idx = lru_find_locked(resource_id);
    if (idx == kInvalidLru) {
        return;
    }
    LruEntry& e = lru_nodes_[idx];
    sub_resident_bucket_locked(e);
    lru_tracked_bytes_ = lru_tracked_bytes_ >= e.bytes ? (lru_tracked_bytes_ - e.bytes) + new_bytes : new_bytes;
    if (!e.resident) {
        const uint64_t pending = pending_.load(std::memory_order_relaxed);
        pending_.store((pending > e.bytes ? pending - e.bytes : 0) + new_bytes, std::memory_order_relaxed);
    }
    e.bytes = new_bytes;
    add_resident_bucket_locked(e);
}

void TextureBudget::set_texture_pinned(uint32_t resource_id, bool pinned) {
    if (resource_id == 0 || lru_live_atomic_.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(lru_mutex_);
    const uint32_t idx = lru_find_locked(resource_id);
    if (idx == kInvalidLru) {
        return;
    }
    LruEntry& e = lru_nodes_[idx];
    if (e.pinned == pinned) {
        return;
    }
    sub_resident_bucket_locked(e);
    e.pinned = pinned;
    if (pinned) {
        ++lru_pinned_count_;
    } else if (lru_pinned_count_ > 0) {
        --lru_pinned_count_;
    }
    add_resident_bucket_locked(e);
}

void TextureBudget::set_texture_evictable(uint32_t resource_id, bool evictable) {
    if (resource_id == 0 || lru_live_atomic_.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(lru_mutex_);
    const uint32_t idx = lru_find_locked(resource_id);
    if (idx == kInvalidLru) {
        return;
    }
    LruEntry& e = lru_nodes_[idx];
    if (e.evictable == evictable) {
        return;
    }
    sub_resident_bucket_locked(e);
    e.evictable = evictable;
    add_resident_bucket_locked(e);
}

void TextureBudget::unregister_texture(uint32_t resource_id) {
    if (resource_id == 0 || lru_live_atomic_.load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(lru_mutex_);
    const uint32_t idx = lru_find_locked(resource_id);
    if (idx == kInvalidLru) {
        return;
    }
    const LruEntry& e = lru_nodes_[idx];
    sub_resident_bucket_locked(e);
    lru_tracked_bytes_ = lru_tracked_bytes_ >= e.bytes ? lru_tracked_bytes_ - e.bytes : 0;
    if (e.pinned && lru_pinned_count_ > 0) {
        --lru_pinned_count_;
    }
    drop_pending_locked(e);
    lru_erase_node_locked(idx);
}

BudgetPressureTier TextureBudget::current_pressure_tier() const noexcept {
    return pressure_tier_for(host_used(), effective_budget_bytes());
}

bool TextureBudget::is_reclaim_active() const noexcept {
    return reclaim_active_.load(std::memory_order_relaxed);
}

uint64_t TextureBudget::bytes_to_reclaim(uint64_t incoming_bytes) noexcept {
    const uint64_t used = host_used();
    const uint64_t budget = effective_budget_bytes();
    if (budget == 0) {
        reclaim_active_.store(false, std::memory_order_relaxed);
        return 0;
    }
    const uint64_t projected = saturating_add(used, incoming_bytes);
    const uint64_t target = pct_of(budget, kTextureReclaimTargetPercent);
    bool active = reclaim_active_.load(std::memory_order_relaxed);
    if (pct_at_least(projected, budget, kTextureReclaimTriggerPercent)) {
        active = true;
        reclaim_active_.store(true, std::memory_order_relaxed);
    } else if (projected <= target) {
        active = false;
        reclaim_active_.store(false, std::memory_order_relaxed);
    }
    return reclaim_target_bytes(used, budget, active, incoming_bytes);
}

bool TextureBudget::over_hard_ceiling(uint64_t incoming_bytes) const noexcept {
    return pct_at_least(saturating_add(host_used(), incoming_bytes), effective_budget_bytes(),
                        kTextureHardCeilingPercent);
}

void TextureBudget::note_reclaim_exhausted(uint64_t frame) noexcept {
    exhausted_used_.store(host_used(), std::memory_order_relaxed);
    exhausted_frame_.store(frame, std::memory_order_relaxed);
}

bool TextureBudget::reclaim_exhausted(uint64_t frame, uint64_t incoming_bytes) const noexcept {
    if (exhausted_frame_.load(std::memory_order_relaxed) != frame || over_hard_ceiling(incoming_bytes)) {
        return false;
    }
    const uint64_t projected = saturating_add(host_used(), incoming_bytes);
    return projected < saturating_add(exhausted_used_.load(std::memory_order_relaxed), kTextureReclaimRetryBytes);
}

std::vector<LruEvictCandidate> TextureBudget::select_eviction_candidates(uint64_t current_frame, uint64_t target_bytes,
                                                                         uint32_t max_candidates,
                                                                         uint64_t min_age_frames) {
    return select_eviction_candidates_filtered(current_frame, target_bytes, max_candidates, min_age_frames, nullptr,
                                               nullptr, 0u);
}

std::vector<LruEvictCandidate> TextureBudget::select_eviction_candidates_filtered(
    uint64_t current_frame, uint64_t target_bytes, uint32_t max_candidates, uint64_t min_age_frames,
    EvictAcceptFn accept, void* accept_ctx, uint64_t after_tick) {
    std::vector<LruEvictCandidate> out;
    if (max_candidates == 0) {
        return out;
    }
    const uint64_t goal = target_bytes != 0 ? target_bytes : bytes_to_reclaim(0);
    if (goal == 0) {
        return out;
    }
    // The working set (touched within min_age_frames) is protected up to the hard ceiling, not only
    // below the Critical tier: a working set over the soft cap is kept, not evicted and re-created.
    const bool over_ceiling = over_hard_ceiling(0);

    std::lock_guard<std::mutex> lock(lru_mutex_);
    uint64_t accumulated = 0;
    for (uint32_t cur = lru_tail_; cur != kInvalidLru; cur = lru_nodes_[cur].prev) {
        if (out.size() >= max_candidates || accumulated >= goal) {
            break;
        }
        const LruEntry& e = lru_nodes_[cur];
        if (after_tick != 0 && e.last_used_tick <= after_tick) {
            continue;
        }
        if (e.pinned || !e.evictable || !e.resident) {
            continue;
        }
        if (min_age_frames > 0) {
            // Current-frame textures are always protected (even over the hard ceiling).
            if (e.last_used_frame >= current_frame) {
                continue;
            }
            // Below the hard ceiling, also protect textures touched within min_age_frames.
            if (!over_ceiling && (current_frame - e.last_used_frame) < min_age_frames) {
                continue;
            }
        }
        if (accept != nullptr && !accept(e.resource_id, accept_ctx)) {
            continue;
        }
        out.push_back(LruEvictCandidate{e.resource_id, e.bytes, e.last_used_tick, e.last_used_frame});
        accumulated = saturating_add(accumulated, e.bytes);
    }
    return out;
}

void TextureBudget::note_lru_evicted(uint32_t resource_id, uint64_t bytes_reclaimed) {
    std::lock_guard<std::mutex> lock(lru_mutex_);
    uint64_t reclaimed = bytes_reclaimed;
    if (resource_id != 0) {
        const uint32_t idx = lru_find_locked(resource_id);
        if (idx != kInvalidLru) {
            const LruEntry& e = lru_nodes_[idx];
            if (reclaimed == 0) {
                reclaimed = e.bytes;
            }
            sub_resident_bucket_locked(e);
            lru_tracked_bytes_ = lru_tracked_bytes_ >= e.bytes ? lru_tracked_bytes_ - e.bytes : 0;
            if (e.pinned && lru_pinned_count_ > 0) {
                --lru_pinned_count_;
            }
            drop_pending_locked(e);
            lru_erase_node_locked(idx);
        }
    }
    ++lru_evictions_;
    lru_bytes_reclaimed_ += reclaimed;
    update_hysteresis_after_free_locked();
}

bool TextureBudget::note_lru_evicted_to_pending(uint32_t resource_id, uint64_t bytes_reclaimed) {
    if (resource_id == 0 || lru_live_atomic_.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(lru_mutex_);
    const uint32_t idx = lru_find_locked(resource_id);
    if (idx == kInvalidLru) {
        return false;
    }
    LruEntry& e = lru_nodes_[idx];
    if (!e.resident) {
        return false;
    }
    const uint64_t reclaimed = bytes_reclaimed != 0 ? bytes_reclaimed : e.bytes;
    sub_resident_bucket_locked(e);
    e.resident = false;
    e.evicted_frame = latest_frame_ + 1;
    pending_.fetch_add(e.bytes, std::memory_order_relaxed);
    ++lru_pending_count_;
    ++lru_evictions_;
    lru_bytes_reclaimed_ += reclaimed;
    update_hysteresis_after_free_locked();
    return true;
}

void TextureBudget::note_recreated(uint64_t evicted_frame, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(lru_mutex_);
    note_recreated_locked(evicted_frame, bytes);
}

void TextureBudget::note_recreated_locked(uint64_t evicted_frame, uint64_t bytes) noexcept {
    const uint64_t frame = latest_frame_;
    if (frame > evicted_frame && frame - evicted_frame > kTextureThrashWindowFrames) {
        return;  // evicted long ago: an ordinary reload, not churn
    }
    ++recreations_;
    recreated_bytes_ += bytes;
    if (frame >= thrash_window_start_ + kTextureThrashWindowFrames) {
        thrash_window_start_ = frame;
        thrash_window_count_ = 0;
    }
    if (++thrash_window_count_ < kTextureThrashRaiseCount) {
        return;
    }
    thrash_window_start_ = frame;
    thrash_window_count_ = 0;
    const uint64_t budget = budget_.load(std::memory_order_relaxed);
    if (budget == 0 || budget >= kTextureAdaptiveBudgetCeilingBytes || frame < next_raise_frame_) {
        return;
    }
    next_raise_frame_ = frame + kTextureThrashWindowFrames;
    uint64_t max_raise = std::min(budget, kTextureAdaptiveBudgetCeilingBytes - budget);
    const uint64_t prev = budget_raise_.load(std::memory_order_relaxed);
    const uint64_t local_budget = gpu_local_budget_.load(std::memory_order_relaxed);
    if (local_budget == 0) {
        max_raise = std::min(max_raise, kTextureAdaptiveRaiseFallbackBytes);
    } else {
        const uint64_t limit = pct_of(local_budget, kTextureRaiseGpuLocalPercent);
        const uint64_t local_usage = gpu_local_usage_.load(std::memory_order_relaxed);
        // Raises since that sample are not in its usage yet.
        const uint64_t raise_at_sample = raise_at_gpu_sample_.load(std::memory_order_relaxed);
        const uint64_t used = saturating_add(local_usage, prev > raise_at_sample ? prev - raise_at_sample : 0);
        const uint64_t headroom = used < limit ? limit - used : 0;
        max_raise = std::min(max_raise, saturating_add(prev, headroom));
    }
    const uint64_t step = std::max<uint64_t>(pct_of(budget, kTextureBudgetRaisePercent), 1);
    const uint64_t next = std::min(max_raise, saturating_add(prev, step));
    if (next == prev) {
        return;
    }
    budget_raise_.store(next, std::memory_order_relaxed);
    const uint64_t n = budget_raises_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16) {
        std::fprintf(stderr,
                     "[gpu] texture budget raised to %llu MiB (configured %llu MiB): %u evicted textures re-created "
                     "within %llu frames (frame %llu, %llu MiB in use)\n",
                     static_cast<unsigned long long>((budget + next) >> 20),
                     static_cast<unsigned long long>(budget >> 20),
                     kTextureThrashRaiseCount, static_cast<unsigned long long>(kTextureThrashWindowFrames),
                     static_cast<unsigned long long>(frame), static_cast<unsigned long long>(host_used() >> 20));
    }
}

void TextureBudget::note_gpu_memory(uint64_t local_usage, uint64_t local_budget) noexcept {
    gpu_local_usage_.store(local_usage, std::memory_order_relaxed);
    gpu_local_budget_.store(local_budget, std::memory_order_relaxed);
    const uint64_t limit = pct_of(local_budget, kTextureRaiseGpuLocalPercent);
    uint64_t prev = budget_raise_.load(std::memory_order_relaxed);
    raise_at_gpu_sample_.store(prev, std::memory_order_relaxed);
    if (local_budget == 0 || local_usage <= limit || prev == 0) {
        return;
    }
    const uint64_t excess = local_usage - limit;
    uint64_t next = prev > excess ? prev - excess : 0;
    while (!budget_raise_.compare_exchange_weak(prev, next, std::memory_order_relaxed)) {
        if (prev == 0) {
            return;
        }
        next = prev > excess ? prev - excess : 0;
    }
    raise_at_gpu_sample_.store(next, std::memory_order_relaxed);
    const uint64_t n = budget_lowers_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16) {
        std::fprintf(stderr,
                     "[gpu] texture budget lowered to %llu MiB: GPU local %llu of %llu MiB is over %u%%\n",
                     static_cast<unsigned long long>(effective_budget_bytes() >> 20),
                     static_cast<unsigned long long>(local_usage >> 20),
                     static_cast<unsigned long long>(local_budget >> 20), kTextureRaiseGpuLocalPercent);
    }
}

TextureBudgetStats TextureBudget::stats() const noexcept {
    TextureBudgetStats s;
    s.budget_bytes = effective_budget_bytes();
    s.configured_budget_bytes = budget_.load(std::memory_order_relaxed);
    s.budget_raises = budget_raises_.load(std::memory_order_relaxed);
    s.budget_lowers = budget_lowers_.load(std::memory_order_relaxed);
    s.gpu_local_usage_bytes = gpu_local_usage_.load(std::memory_order_relaxed);
    s.gpu_local_budget_bytes = gpu_local_budget_.load(std::memory_order_relaxed);
    s.sync_copied_bytes = sync_copied_.load(std::memory_order_relaxed);
    s.sync_unchanged_bytes = sync_unchanged_.load(std::memory_order_relaxed);
    s.used_bytes = host_used();
    s.pending_bytes = pending_.load(std::memory_order_relaxed);
    s.peak_used_bytes = peak_.load(std::memory_order_relaxed);
    s.base_cap = base_cap_.load(std::memory_order_relaxed);
    s.current_cap = last_cap_.load(std::memory_order_relaxed);
    s.cap_changes = cap_changes_.load(std::memory_order_relaxed);
    s.textures_capped = capped_.load(std::memory_order_relaxed);
    s.mips_dropped = mips_dropped_.load(std::memory_order_relaxed);
    s.bytes_not_uploaded = bytes_skipped_.load(std::memory_order_relaxed);
    s.textures_restored = restored_.load(std::memory_order_relaxed);
    s.host_reallocs = reallocs_.load(std::memory_order_relaxed);
    s.host_bytes_saved = saved_.load(std::memory_order_relaxed);
    s.pressure_tier = static_cast<uint8_t>(pressure_tier_for(s.used_bytes, s.budget_bytes));
    s.reclaim_active = reclaim_active_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(lru_mutex_);
        s.lru_tracked_textures = lru_live_count_;
        s.lru_tracked_bytes = lru_tracked_bytes_;
        s.lru_evictions = lru_evictions_;
        s.lru_bytes_reclaimed = lru_bytes_reclaimed_;
        s.recreations = recreations_;
        s.recreated_bytes = recreated_bytes_;
        s.lru_pinned_textures = lru_pinned_count_;
        s.evictable_bytes = lru_evictable_bytes_;
        s.pinned_bytes = lru_pinned_bytes_;
        s.non_evictable_unpinned_bytes = lru_non_evictable_unpinned_bytes_;
        s.evictable_count = lru_evictable_count_;
        s.pinned_count = lru_pinned_resident_count_;
        s.non_evictable_unpinned_count = lru_non_evictable_unpinned_count_;
        s.pending_textures = lru_pending_count_;
    }
    return s;
}

TextureBudget& texture_budget() noexcept {
    static TextureBudget instance;
    return instance;
}

}  // namespace playgta6::gpu

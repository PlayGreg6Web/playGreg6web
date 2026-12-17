#include "gpu/rt_arena.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace playgta6::gpu::rt_arena {

namespace {

bool range_overflows_40bit(uint64_t addr, uint64_t size) {
    const uint64_t span = size ? size : 1ull;
    const uint64_t masked = addr & kAddressMask;
    return (span - 1ull) > (kAddressMask - masked);
}

uint32_t f_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

bool finite_3x4(const float m[3][4]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(m[r][c])) return false;
        }
    }
    return true;
}

bool invert_3x4(const float m[3][4], float out[3][4]) {
    if (!finite_3x4(m)) {
        return false;
    }
    const double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2], tx = m[0][3];
    const double a10 = m[1][0], a11 = m[1][1], a12 = m[1][2], ty = m[1][3];
    const double a20 = m[2][0], a21 = m[2][1], a22 = m[2][2], tz = m[2][3];

    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = a12 * a20 - a10 * a22;
    const double c02 = a10 * a21 - a11 * a20;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (det == 0.0 || !std::isfinite(det)) {
        return false;
    }
    const double inv_det = 1.0 / det;
    const double r00 = c00 * inv_det;
    const double r01 = (a02 * a21 - a01 * a22) * inv_det;
    const double r02 = (a01 * a12 - a02 * a11) * inv_det;

    const double r10 = c01 * inv_det;
    const double r11 = (a00 * a22 - a02 * a20) * inv_det;
    const double r12 = (a02 * a10 - a00 * a12) * inv_det;

    const double r20 = c02 * inv_det;
    const double r21 = (a01 * a20 - a00 * a21) * inv_det;
    const double r22 = (a00 * a11 - a01 * a10) * inv_det;

    float tmp[3][4];
    tmp[0][0] = static_cast<float>(r00);
    tmp[0][1] = static_cast<float>(r01);
    tmp[0][2] = static_cast<float>(r02);
    tmp[0][3] = static_cast<float>(-(r00 * tx + r01 * ty + r02 * tz));

    tmp[1][0] = static_cast<float>(r10);
    tmp[1][1] = static_cast<float>(r11);
    tmp[1][2] = static_cast<float>(r12);
    tmp[1][3] = static_cast<float>(-(r10 * tx + r11 * ty + r12 * tz));

    tmp[2][0] = static_cast<float>(r20);
    tmp[2][1] = static_cast<float>(r21);
    tmp[2][2] = static_cast<float>(r22);
    tmp[2][3] = static_cast<float>(-(r20 * tx + r21 * ty + r22 * tz));
    if (!finite_3x4(tmp)) {
        return false;
    }
    std::memcpy(out, tmp, sizeof(tmp));
    return true;
}

}  // namespace

const char* skip_reason_name(SkipReason r) {
    switch (r) {
    case SkipReason::RtOff: return "rt_off";
    case SkipReason::ArenaFull: return "arena_full";
    case SkipReason::NotResident: return "not_resident";
    case SkipReason::Atomic64: return "atomic64";
    case SkipReason::TranslatorPending: return "translator_pending";
    case SkipReason::StructuresUnavailable: return "structures_unavailable";
    case SkipReason::Count: break;
    }
    return "?";
}

bool pack_instance_3x4(const Instance3x4& desc, uint32_t out_dwords[kInstance3x4Dwords]) {
    if (out_dwords == nullptr) return false;
    auto write_inactive = [&]() {
        std::memset(out_dwords, 0, kInstance3x4Dwords * sizeof(uint32_t));
        out_dwords[15] = 0xFFFFFFFFu;
    };
    if ((desc.blas_address & ~kAddressMask) != 0 || (desc.blas_address & 0xFFull) != 0) {
        write_inactive();
        return false;
    }
    float inv[3][4];
    if (desc.transform_is_inverse) {
        if (!finite_3x4(desc.transform)) {
            write_inactive();
            return false;
        }
        std::memcpy(inv, desc.transform, sizeof(inv));
    } else if (!invert_3x4(desc.transform, inv)) {
        write_inactive();
        return false;
    }
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t c = 0; c < 4u; ++c) {
            out_dwords[r * 4u + c] = f_bits(inv[r][c]);
        }
    }
    out_dwords[12] = (desc.instance_id & 0xFFFFFFu) | (static_cast<uint32_t>(desc.instance_mask) << 24);
    out_dwords[13] = (desc.hit_group_contribution & 0xFFFFFFu) | (static_cast<uint32_t>(desc.flags) << 24);
    out_dwords[14] = static_cast<uint32_t>((desc.blas_address & kAddressMask) >> 8);
    out_dwords[15] = desc.blas_root_node;
    return true;
}

size_t pack_instances_3x4(const Instance3x4* instances, size_t count, uint32_t* out_dwords,
                          size_t out_dword_capacity) {
    if (instances == nullptr || out_dwords == nullptr) return 0;
    const size_t max_count = std::min(count, out_dword_capacity / kInstance3x4Dwords);
    size_t packed = 0;
    for (size_t i = 0; i < max_count; ++i) {
        if (pack_instance_3x4(instances[i], out_dwords + i * kInstance3x4Dwords)) {
            ++packed;
        }
    }
    return packed;
}

Arena::Arena(uint32_t arenas, uint32_t pages_per_arena)
    : arenas_(std::min(std::max(arenas, 1u), kArenaCount)),
      pages_per_arena_(std::max(pages_per_arena, 1u)),
      capacity_(static_cast<uint64_t>(arenas_) * pages_per_arena_),
      dir_(kTopEntries, 0),
      scratch_budget_pages_(static_cast<uint32_t>(
          std::min<uint64_t>(kDefaultScratchBudgetPages, static_cast<uint64_t>(arenas_) * pages_per_arena_))) {
    for (uint32_t& head : small_bucket_head_) {
        head = kNoSlot;
    }
}

uint32_t Arena::find_linear_slot(uint64_t page) const noexcept {
    if (page >> (kAddressBits - kPageShift)) return kNoSlot;
    const uint32_t t = dir_[top_index(page)];
    if (t == 0) return kNoSlot;
    const uint32_t e = dir_[kTopEntries + (t - 1) * kL2Entries + l2_index(page)];
    if (!entry_valid(e) || (zero_guard_entry_ != 0 && e == zero_guard_entry_)) return kNoSlot;
    return entry_arena(e) * pages_per_arena_ + entry_slot(e);
}

void Arena::evict_unlink(uint32_t idx) noexcept {
    PageMeta& m = slot_meta_[idx];
    if (!m.in_evict) return;
    if (m.evict_prev != kNoSlot) {
        slot_meta_[m.evict_prev].evict_next = m.evict_next;
    } else {
        evict_head_ = m.evict_next;
    }
    if (m.evict_next != kNoSlot) {
        slot_meta_[m.evict_next].evict_prev = m.evict_prev;
    } else {
        evict_tail_ = m.evict_prev;
    }
    m.evict_prev = kNoSlot;
    m.evict_next = kNoSlot;
    m.in_evict = false;
}

void Arena::evict_push_front(uint32_t idx) noexcept {
    PageMeta& m = slot_meta_[idx];
    m.evict_prev = kNoSlot;
    m.evict_next = evict_head_;
    if (evict_head_ != kNoSlot) {
        slot_meta_[evict_head_].evict_prev = idx;
    } else {
        evict_tail_ = idx;
    }
    evict_head_ = idx;
    m.in_evict = true;
}

void Arena::evict_push_back(uint32_t idx) noexcept {
    PageMeta& m = slot_meta_[idx];
    m.evict_next = kNoSlot;
    m.evict_prev = evict_tail_;
    if (evict_tail_ != kNoSlot) {
        slot_meta_[evict_tail_].evict_next = idx;
    } else {
        evict_head_ = idx;
    }
    evict_tail_ = idx;
    m.in_evict = true;
}

void Arena::evict_move_front(uint32_t idx) noexcept {
    if (idx == evict_head_) return;
    evict_unlink(idx);
    evict_push_front(idx);
}

void Arena::evict_move_back(uint32_t idx) noexcept {
    if (idx == evict_tail_) return;
    evict_unlink(idx);
    evict_push_back(idx);
}

void Arena::sync_evict_membership(uint32_t idx) noexcept {
    PageMeta& m = slot_meta_[idx];
    const bool evictable = (m.pins == 0 && !m.gpu_owned);
    if (evictable) {
        if (!m.in_evict) {
            if (m.epoch == epoch_) {
                evict_push_front(idx);
            } else {
                evict_push_back(idx);
            }
        }
    } else if (m.in_evict) {
        evict_unlink(idx);
    }
}

void Arena::unpin_page_range(uint64_t first_page, uint32_t page_count) noexcept {
    for (uint32_t i = 0; i < page_count; ++i) {
        const uint32_t lslot = find_linear_slot(first_page + i);
        if (lslot != kNoSlot) {
            PageMeta& m = slot_meta_[lslot];
            if (m.pins > 0) {
                --m.pins;
                if (m.pins == 0) {
                    --pinned_count_;
                    if (!m.gpu_owned) {
                        sync_evict_membership(lslot);
                    }
                }
            }
        }
    }
}

void Arena::rehash_structures(size_t new_cap) {
    std::vector<StructureSlot> next(new_cap);
    const size_t mask = new_cap - 1;
    for (const StructureSlot& s : structures_) {
        if (s.page_count == 0) continue;
        size_t idx = hash_u64(s.id) & mask;
        while (next[idx].page_count != 0) {
            idx = (idx + 1) & mask;
        }
        next[idx] = s;
    }
    structures_.swap(next);
}

void Arena::insert_structure(uint64_t id, uint64_t first_page, uint32_t page_count) {
    if ((structure_count_ + 1) * 10 > structures_.size() * 7) {
        rehash_structures(structures_.empty() ? 16 : structures_.size() * 2);
    }
    const size_t mask = structures_.size() - 1;
    size_t idx = hash_u64(id) & mask;
    for (;;) {
        StructureSlot& s = structures_[idx];
        if (s.page_count == 0) {
            s.id = id;
            s.first_page = first_page;
            s.page_count = page_count;
            ++structure_count_;
            return;
        }
        if (s.id == id) {
            s.first_page = first_page;
            s.page_count = page_count;
            return;
        }
        idx = (idx + 1) & mask;
    }
}

bool Arena::erase_structure(uint64_t id, uint64_t* first_page, uint32_t* page_count) noexcept {
    if (structures_.empty()) return false;
    const size_t mask = structures_.size() - 1;
    size_t pos = hash_u64(id) & mask;
    for (;;) {
        const StructureSlot& s = structures_[pos];
        if (s.page_count == 0) return false;
        if (s.id == id) break;
        pos = (pos + 1) & mask;
    }
    *first_page = structures_[pos].first_page;
    *page_count = structures_[pos].page_count;
    size_t empty = pos;
    size_t cur = (pos + 1) & mask;
    while (structures_[cur].page_count != 0) {
        const size_t home = hash_u64(structures_[cur].id) & mask;
        if (((empty - home) & mask) < ((cur - home) & mask)) {
            structures_[empty] = structures_[cur];
            empty = cur;
        }
        cur = (cur + 1) & mask;
    }
    structures_[empty] = StructureSlot{};
    --structure_count_;
    return true;
}

void Arena::rehash_active_scratch(size_t new_cap) {
    std::vector<ActiveScratchSlot> next(new_cap);
    const size_t mask = new_cap - 1;
    for (const ActiveScratchSlot& s : active_scratch_) {
        if (s.pool_id == 0) continue;
        size_t idx = hash_u64(s.pool_id) & mask;
        while (next[idx].pool_id != 0) {
            idx = (idx + 1) & mask;
        }
        next[idx] = s;
    }
    active_scratch_.swap(next);
}

void Arena::insert_active_scratch(const RecycledScratch& entry) {
    if ((active_scratch_count_ + 1) * 10 > active_scratch_.size() * 7) {
        rehash_active_scratch(active_scratch_.empty() ? 16 : active_scratch_.size() * 2);
    }
    const size_t mask = active_scratch_.size() - 1;
    size_t idx = hash_u64(entry.pool_id) & mask;
    for (;;) {
        ActiveScratchSlot& s = active_scratch_[idx];
        if (s.pool_id == 0) {
            s.pool_id = entry.pool_id;
            s.page_count = entry.page_count;
            s.first_page = entry.first_page;
            ++active_scratch_count_;
            return;
        }
        if (s.pool_id == entry.pool_id) {
            s.page_count = entry.page_count;
            s.first_page = entry.first_page;
            return;
        }
        idx = (idx + 1) & mask;
    }
}

bool Arena::erase_active_scratch(uint32_t pool_id, RecycledScratch* out) noexcept {
    if (pool_id == 0 || active_scratch_.empty()) return false;
    const size_t mask = active_scratch_.size() - 1;
    size_t pos = hash_u64(pool_id) & mask;
    for (;;) {
        const ActiveScratchSlot& s = active_scratch_[pos];
        if (s.pool_id == 0) return false;
        if (s.pool_id == pool_id) break;
        pos = (pos + 1) & mask;
    }
    out->first_page = active_scratch_[pos].first_page;
    out->page_count = active_scratch_[pos].page_count;
    out->pool_id = active_scratch_[pos].pool_id;
    size_t empty = pos;
    size_t cur = (pos + 1) & mask;
    while (active_scratch_[cur].pool_id != 0) {
        const size_t home = hash_u64(active_scratch_[cur].pool_id) & mask;
        if (((empty - home) & mask) < ((cur - home) & mask)) {
            active_scratch_[empty] = active_scratch_[cur];
            empty = cur;
        }
        cur = (cur + 1) & mask;
    }
    active_scratch_[empty] = ActiveScratchSlot{};
    --active_scratch_count_;
    return true;
}

void Arena::push_recycled_scratch(const RecycledScratch& entry) {
    uint32_t idx = 0;
    if (!free_scratch_nodes_.empty()) {
        idx = free_scratch_nodes_.back();
        free_scratch_nodes_.pop_back();
        scratch_nodes_[idx] = ScratchNode{};
    } else {
        idx = static_cast<uint32_t>(scratch_nodes_.size());
        scratch_nodes_.emplace_back();
    }
    ScratchNode& node = scratch_nodes_[idx];
    node.first_page = entry.first_page;
    node.page_count = entry.page_count;
    node.pool_id = entry.pool_id;

    // Append to FIFO tail (O(1)).
    node.fifo_prev = recycled_fifo_tail_;
    node.fifo_next = kNoSlot;
    if (recycled_fifo_tail_ != kNoSlot) {
        scratch_nodes_[recycled_fifo_tail_].fifo_next = idx;
    } else {
        recycled_fifo_head_ = idx;
    }
    recycled_fifo_tail_ = idx;

    // Index by page_count for O(1) small best-fit / O(log K) large best-fit.
    if (entry.page_count <= kSmallScratchMaxPages) {
        const uint32_t b = entry.page_count - 1u;
        const uint32_t old_head = small_bucket_head_[b];
        node.size_prev = kNoSlot;
        node.size_next = old_head;
        if (old_head != kNoSlot) {
            scratch_nodes_[old_head].size_prev = idx;
        }
        small_bucket_head_[b] = idx;
        small_bucket_mask_ |= (uint64_t{1} << b);
    } else {
        const std::pair<uint32_t, uint32_t> key{entry.page_count, idx};
        const auto pos = std::lower_bound(large_recycled_.begin(), large_recycled_.end(), key);
        large_recycled_.insert(pos, key);
    }
    scratch_recycled_pages_ += entry.page_count;
}

void Arena::unlink_recycled_node(uint32_t idx) {
    ScratchNode& node = scratch_nodes_[idx];
    // Unlink from FIFO list (O(1)).
    if (node.fifo_prev != kNoSlot) {
        scratch_nodes_[node.fifo_prev].fifo_next = node.fifo_next;
    } else {
        recycled_fifo_head_ = node.fifo_next;
    }
    if (node.fifo_next != kNoSlot) {
        scratch_nodes_[node.fifo_next].fifo_prev = node.fifo_prev;
    } else {
        recycled_fifo_tail_ = node.fifo_prev;
    }

    // Unlink from size index.
    if (node.page_count <= kSmallScratchMaxPages) {
        const uint32_t b = node.page_count - 1u;
        if (node.size_prev != kNoSlot) {
            scratch_nodes_[node.size_prev].size_next = node.size_next;
        } else {
            small_bucket_head_[b] = node.size_next;
            if (node.size_next == kNoSlot) {
                small_bucket_mask_ &= ~(uint64_t{1} << b);
            }
        }
        if (node.size_next != kNoSlot) {
            scratch_nodes_[node.size_next].size_prev = node.size_prev;
        }
    } else {
        const std::pair<uint32_t, uint32_t> key{node.page_count, idx};
        const auto pos = std::lower_bound(large_recycled_.begin(), large_recycled_.end(), key);
        if (pos != large_recycled_.end() && *pos == key) {
            large_recycled_.erase(pos);
        }
    }
    scratch_recycled_pages_ -= node.page_count;
    free_scratch_nodes_.push_back(idx);
}

bool Arena::pop_best_fit_recycled_scratch(uint32_t needed, RecycledScratch* out) {
    if (needed <= kSmallScratchMaxPages) {
        const uint64_t avail = small_bucket_mask_ >> (needed - 1u);
        if (avail != 0) {
            const uint32_t b = (needed - 1u) + static_cast<uint32_t>(std::countr_zero(avail));
            const uint32_t idx = small_bucket_head_[b];
            const ScratchNode& node = scratch_nodes_[idx];
            *out = RecycledScratch{node.first_page, node.page_count, node.pool_id};
            unlink_recycled_node(idx);
            return true;
        }
    }
    if (!large_recycled_.empty()) {
        const auto pos = std::lower_bound(
            large_recycled_.begin(), large_recycled_.end(), std::pair<uint32_t, uint32_t>{needed, 0u});
        if (pos != large_recycled_.end()) {
            const uint32_t idx = pos->second;
            const ScratchNode& node = scratch_nodes_[idx];
            *out = RecycledScratch{node.first_page, node.page_count, node.pool_id};
            unlink_recycled_node(idx);
            return true;
        }
    }
    return false;
}

void Arena::touch_dir(uint32_t word) {
    dirty_first_ = std::min(dirty_first_, word);
    dirty_last_ = std::max(dirty_last_, word);
}

bool Arena::take_dir_dirty(uint32_t* first, uint32_t* last) {
    if (dirty_first_ == 0xffffffffu) return false;
    if (first != nullptr) *first = dirty_first_;
    if (last != nullptr) *last = dirty_last_;
    dirty_first_ = 0xffffffffu;
    dirty_last_ = 0;
    return true;
}

bool Arena::set_entry(uint64_t page, uint32_t entry) {
    const uint32_t top = top_index(page);
    uint32_t t = dir_[top];
    if (t == 0) {
        if (entry == 0) return true;
        if (l2_used_ >= kMaxL2Tables) return false;
        t = ++l2_used_;  // 1-based table number
        dir_.resize(static_cast<size_t>(kTopEntries) + static_cast<size_t>(t) * kL2Entries, 0);
        dir_[top] = t;
        touch_dir(top);
    }
    const uint32_t word = kTopEntries + (t - 1) * kL2Entries + l2_index(page);
    dir_[word] = entry;
    touch_dir(word);
    return true;
}

uint32_t Arena::lookup_entry(uint64_t addr) const {
    const uint64_t page = page_of(addr);
    const uint32_t t = dir_[top_index(page)];
    if (t == 0) return 0;
    return dir_[kTopEntries + (t - 1) * kL2Entries + l2_index(page)];
}

uint32_t Arena::load32_simulated(uint64_t addr, const uint32_t* const arenas[kArenaCount],
                                 uint64_t* fault_counter) const {
    const uint32_t e = lookup_entry(addr);
    if (!entry_valid(e)) {
        if (fault_counter != nullptr) ++(*fault_counter);
        return 0u;
    }
    const uint32_t a = entry_arena(e);
    if (arenas == nullptr || a >= arenas_ || arenas[a] == nullptr) {
        if (fault_counter != nullptr) ++(*fault_counter);
        return 0u;
    }
    const uint64_t w = static_cast<uint64_t>(entry_slot(e)) * (kPageBytes / 4u) + ((addr & (kPageBytes - 1u)) >> 2);
    return arenas[a][w];
}

bool Arena::alloc_slot(uint32_t* linear_slot, uint32_t* arena, uint32_t* slot) {
    uint32_t lslot = 0;
    if (!free_slots_.empty()) {
        lslot = free_slots_.back();
        free_slots_.pop_back();
    } else if (next_fresh_ < capacity_) {
        lslot = static_cast<uint32_t>(next_fresh_);
        ++next_fresh_;
        if (slot_meta_.size() <= lslot) {
            slot_meta_.resize(static_cast<size_t>(lslot) + 1u);
        }
    } else {
        return false;
    }
    *linear_slot = lslot;
    *arena = lslot / pages_per_arena_;
    *slot = lslot % pages_per_arena_;
    if (*arena < kArenaCount && *slot + 1u > arena_high_water_[*arena]) {
        arena_high_water_[*arena] = *slot + 1u;
    }
    return true;
}

uint32_t Arena::arena_high_water_pages(uint32_t arena) const noexcept {
    return arena < arenas_ ? arena_high_water_[arena] : 0u;
}

uint32_t Arena::arenas_touched() const noexcept {
    uint32_t touched = 0;
    for (uint32_t a = 0; a < arenas_; ++a) {
        if (arena_high_water_[a] != 0u) ++touched;
    }
    return touched;
}

uint64_t Arena::allocated_arena_bytes() const noexcept {
    return static_cast<uint64_t>(arenas_touched()) * pages_per_arena_ * kPageBytes;
}

uint64_t Arena::arena_committed_slab_bytes(uint32_t arena, uint64_t slab_bytes) const noexcept {
    if (arena >= arenas_ || arena_high_water_[arena] == 0u) return 0u;
    const uint64_t max_bytes = static_cast<uint64_t>(pages_per_arena_) * kPageBytes;
    const uint64_t used_bytes = static_cast<uint64_t>(arena_high_water_[arena]) * kPageBytes;
    if (slab_bytes == 0u || slab_bytes >= max_bytes) return max_bytes;
    const uint64_t slabs = (used_bytes + slab_bytes - 1u) / slab_bytes;
    if (slabs > max_bytes / slab_bytes) return max_bytes;
    return std::min(slabs * slab_bytes, max_bytes);
}

uint64_t Arena::committed_slab_bytes(uint64_t slab_bytes) const noexcept {
    uint64_t total = 0;
    for (uint32_t a = 0; a < arenas_; ++a) {
        total += arena_committed_slab_bytes(a, slab_bytes);
    }
    return total;
}

bool Arena::reclaim_oldest_recycled_scratch() {
    if (recycled_fifo_head_ == kNoSlot) {
        return false;
    }
    const uint32_t idx = recycled_fifo_head_;
    const ScratchNode& node = scratch_nodes_[idx];
    const RecycledScratch old{node.first_page, node.page_count, node.pool_id};
    unlink_recycled_node(idx);
    // Release GPU ownership and current-dispatch epoch protection on discarded scratch pages so
    // O(1) LRU eviction can immediately reclaim them even within the same dispatch.
    for (uint32_t i = 0; i < old.page_count; ++i) {
        const uint32_t lslot = find_linear_slot(old.first_page + i);
        if (lslot != kNoSlot) {
            PageMeta& m = slot_meta_[lslot];
            if (m.gpu_owned) {
                m.gpu_owned = false;
                --gpu_owned_count_;
            }
            m.dirty = false;
            m.epoch = 0;
            if (m.pins == 0) {
                if (m.in_evict) {
                    evict_move_back(lslot);
                } else {
                    evict_push_back(lslot);
                }
            }
        }
    }
    release_scratch_va_range(old.first_page, old.page_count);
    ++stats_.scratch_evictions;
    return true;
}

bool Arena::evict_one() {
    auto evict_tail = [&]() -> bool {
        if (evict_tail_ == kNoSlot) {
            return false;
        }
        const uint32_t lslot = evict_tail_;
        PageMeta& m = slot_meta_[lslot];
        if (m.epoch == epoch_) {
            return false;
        }
        evict_unlink(lslot);
        set_entry(m.page, 0);
        if (m.page >= 1u && m.page <= zero_guard_high_water_) {
            zero_guard_high_water_ = m.page - 1u;
        }
        m.entry = 0;
        free_slots_.push_back(lslot);
        --resident_count_;
        ++stats_.evictions;
        return true;
    };
    if (evict_tail()) {
        return true;
    }
    // Fall back to reclaiming unpinned idle recycled scratch blocks so idle scratch never causes
    // false ArenaFull when regular RT buffers/BVHs need arena slots.
    while (reclaim_oldest_recycled_scratch()) {
        if (evict_tail()) {
            return true;
        }
    }
    return false;
}

Ensure Arena::ensure_page_impl(uint64_t page, bool pin, bool queue_upload) {
    if (page >> (kAddressBits - kPageShift)) {
        ++stats_.out_of_range;
        return Ensure::OutOfRange;
    }
    const uint32_t existing = find_linear_slot(page);
    if (existing != kNoSlot) {
        PageMeta& m = slot_meta_[existing];
        m.last_frame = frame_;
        m.epoch = epoch_;
        if (pin) {
            if (m.pins == 0) {
                ++pinned_count_;
                evict_unlink(existing);
            }
            ++m.pins;
        } else if (m.in_evict) {
            evict_move_front(existing);
        }
        if (m.dirty) {
            m.dirty = false;
            if (m.gpu_owned) {
                ++stats_.skipped_gpu_owned;
            } else {
                if (queue_upload) {
                    uploads_.push_back({page, entry_arena(m.entry), entry_slot(m.entry)});
                    ++stats_.uploads;
                }
                return Ensure::Uploaded;
            }
        }
        return Ensure::Resident;
    }
    // A fresh page may need a directory table; refuse before consuming a slot.
    if (dir_[top_index(page)] == 0 && l2_used_ >= kMaxL2Tables) {
        ++stats_.table_full;
        return Ensure::TableFull;
    }
    uint32_t lslot = 0, arena = 0, slot = 0;
    while (!alloc_slot(&lslot, &arena, &slot)) {
        if (!evict_one()) {
            ++stats_.arena_full;
            return Ensure::ArenaFull;
        }
    }
    PageMeta& m = slot_meta_[lslot];
    m.page = page;
    m.entry = pack_entry(arena, slot);
    m.last_frame = frame_;
    m.epoch = epoch_;
    m.pins = pin ? 1u : 0u;
    m.gpu_owned = false;
    m.dirty = false;
    m.evict_prev = kNoSlot;
    m.evict_next = kNoSlot;
    m.in_evict = false;
    set_entry(page, m.entry);
    ++resident_count_;
    if (pin) {
        ++pinned_count_;
    } else {
        evict_push_front(lslot);
    }
    if (queue_upload) {
        uploads_.push_back({page, arena, slot});
        ++stats_.uploads;
    }
    return Ensure::Uploaded;
}

Ensure Arena::ensure_page(uint64_t page, bool pin) {
    return ensure_page_impl(page, pin, true);
}

Ensure Arena::ensure_range(uint64_t addr, uint64_t size, bool pin) {
    if (range_overflows_40bit(addr, size)) {
        ++stats_.out_of_range;
        return Ensure::OutOfRange;
    }
    const uint64_t span = size ? size : 1ull;
    const uint64_t masked = addr & kAddressMask;
    const uint64_t first = page_of(masked);
    const uint64_t last = page_of(masked + span - 1ull);
    Ensure worst = Ensure::Resident;
    for (uint64_t p = first; p <= last; ++p) {
        const Ensure e = ensure_page(p, pin);
        if (e == Ensure::ArenaFull || e == Ensure::TableFull || e == Ensure::OutOfRange) {
            if (pin && p > first) {
                unpin_page_range(first, static_cast<uint32_t>(p - first));
            }
            return e;
        }
        if (e == Ensure::Uploaded) worst = e;
    }
    return worst;
}

Ensure Arena::ensure_zero_guard_range(uint64_t first_page, uint64_t page_count) {
    if (page_count == 0u) return Ensure::Resident;
    constexpr uint64_t kMaxPage = (1ull << (kAddressBits - kPageShift)) - 1ull;
    if (first_page > kMaxPage || page_count - 1ull > kMaxPage - first_page) {
        ++stats_.out_of_range;
        return Ensure::OutOfRange;
    }
    const uint64_t last_page = first_page + page_count - 1ull;
    if (first_page == 1u && zero_guard_entry_ != 0u && last_page <= zero_guard_high_water_) {
        return Ensure::Resident;
    }
    bool allocated_now = false;
    for (uint64_t p = first_page; p <= last_page; ++p) {
        if (is_resident(p)) continue;
        if (dir_[top_index(p)] == 0u && l2_used_ >= kMaxL2Tables) {
            ++stats_.table_full;
            return Ensure::TableFull;
        }
        if (zero_guard_entry_ == 0u) {
            uint32_t lslot = 0, arena = 0, slot = 0;
            while (!alloc_slot(&lslot, &arena, &slot)) {
                if (!evict_one()) {
                    ++stats_.arena_full;
                    return Ensure::ArenaFull;
                }
            }
            PageMeta& m = slot_meta_[lslot];
            m.page = 0u;
            m.entry = pack_entry(arena, slot);
            m.last_frame = frame_;
            m.epoch = epoch_;
            m.pins = 1u;
            m.gpu_owned = false;
            m.dirty = false;
            m.evict_prev = kNoSlot;
            m.evict_next = kNoSlot;
            m.in_evict = false;
            zero_guard_entry_ = m.entry;
            zero_guard_linear_slot_ = lslot;
            ++resident_count_;
            ++pinned_count_;
            uploads_.push_back({0u, arena, slot, /*zero_fill=*/true});
            ++stats_.uploads;
            allocated_now = true;
        }
        if (!set_entry(p, zero_guard_entry_)) {
            ++stats_.table_full;
            return Ensure::TableFull;
        }
    }
    if (first_page == 1u && last_page > zero_guard_high_water_) {
        zero_guard_high_water_ = last_page;
    }
    return allocated_now ? Ensure::Uploaded : Ensure::Resident;
}

Ensure Arena::pin_structure(uint64_t id, uint64_t addr, uint64_t size) {
    if (range_overflows_40bit(addr, size)) {
        ++stats_.out_of_range;
        return Ensure::OutOfRange;
    }
    release_structure(id);
    const uint64_t span = size ? size : 1ull;
    const uint64_t masked = addr & kAddressMask;
    const uint64_t first = page_of(masked);
    const uint64_t last = page_of(masked + span - 1ull);
    const uint32_t count = static_cast<uint32_t>(last - first + 1ull);

    Ensure worst = Ensure::Resident;
    for (uint64_t p = first; p <= last; ++p) {
        const Ensure e = ensure_page(p, true);
        if (e == Ensure::ArenaFull || e == Ensure::TableFull || e == Ensure::OutOfRange) {
            if (p > first) {
                unpin_page_range(first, static_cast<uint32_t>(p - first));
            }
            return e;
        }
        if (e == Ensure::Uploaded) worst = e;
    }
    insert_structure(id, first, count);
    return worst;
}

void Arena::release_structure(uint64_t id) {
    uint64_t first_page = 0;
    uint32_t page_count = 0;
    if (!erase_structure(id, &first_page, &page_count)) return;
    unpin_page_range(first_page, page_count);
}

Ensure Arena::stage_structure(uint64_t structure_id, uint64_t gpu_addr, uint64_t byte_size,
                              bool mark_gpu_owned, std::vector<StagedWrite>* out_writes) {
    if (out_writes != nullptr) {
        out_writes->clear();
    }
    if (range_overflows_40bit(gpu_addr, byte_size)) {
        ++stats_.out_of_range;
        return Ensure::OutOfRange;
    }
    // When the caller uploads staged BVH bytes directly via `out_writes` and marks pages
    // GPU-owned, suppress queuing guest-memory uploads in `uploads_` so `take_uploads()` cannot
    // subsequently overwrite the staged structure with stale/zero guest memory.
    const bool queue_guest_uploads = !(out_writes != nullptr && mark_gpu_owned);
    release_structure(structure_id);
    const uint64_t span = byte_size ? byte_size : 1ull;
    const uint64_t masked = gpu_addr & kAddressMask;
    const uint64_t first = page_of(masked);
    const uint64_t last = page_of(masked + span - 1ull);
    const uint32_t count = static_cast<uint32_t>(last - first + 1ull);

    Ensure res = Ensure::Resident;
    for (uint64_t p = first; p <= last; ++p) {
        const Ensure e = ensure_page_impl(p, true, queue_guest_uploads);
        if (e == Ensure::ArenaFull || e == Ensure::TableFull || e == Ensure::OutOfRange) {
            if (p > first) {
                unpin_page_range(first, static_cast<uint32_t>(p - first));
            }
            return e;
        }
        if (e == Ensure::Uploaded) res = e;
    }
    insert_structure(structure_id, first, count);

    if (mark_gpu_owned) {
        mark_gpu_written_range(gpu_addr, span);
    }
    if (out_writes != nullptr && byte_size > 0) {
        if (out_writes->capacity() < count) {
            out_writes->reserve(count);
        }
        uint64_t src_off = 0;
        while (src_off < byte_size) {
            const uint64_t cur_addr = masked + src_off;
            const uint64_t page_off = cur_addr & (kPageBytes - 1u);
            const uint64_t chunk = std::min<uint64_t>(byte_size - src_off, kPageBytes - page_off);
            const uint32_t e = lookup_entry(cur_addr);
            if (!entry_valid(e)) {
                return Ensure::ArenaFull;
            }
            out_writes->push_back({
                entry_arena(e),
                slot_byte_offset(entry_slot(e)) + page_off,
                src_off,
                static_cast<uint32_t>(chunk),
            });
            src_off += chunk;
        }
    }
    ++stats_.staged_structures;
    stats_.staged_bytes += byte_size;
    return res;
}

void Arena::set_scratch_budget_pages(uint32_t max_pages) {
    scratch_budget_pages_ = static_cast<uint32_t>(std::min<uint64_t>(max_pages, capacity_));
    trim_recycled_scratch_to_budget(0u);
}

void Arena::set_scratch_base(uint64_t base_addr) {
    if (active_scratch_count_ != 0) {
        return;  // never alias active scratch allocations
    }
    while (reclaim_oldest_recycled_scratch()) {
    }
    free_va_by_page_.clear();
    free_va_by_len_.clear();
    scratch_base_ = (base_addr & kAddressMask) & ~(kPageBytes - 1u);
    scratch_next_page_ = scratch_base_ >> kPageShift;
}

void Arena::release_scratch_va_range(uint64_t first_page, uint32_t page_count) {
    if (page_count == 0) return;
    auto next = free_va_by_page_.lower_bound(first_page);
    if (next != free_va_by_page_.end() && first_page + page_count == next->first) {
        page_count += next->second;
        free_va_by_len_.erase({next->second, next->first});
        next = free_va_by_page_.erase(next);
    }
    if (next != free_va_by_page_.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == first_page) {
            first_page = prev->first;
            page_count += prev->second;
            free_va_by_len_.erase({prev->second, prev->first});
            free_va_by_page_.erase(prev);
        }
    }
    if (first_page + page_count == scratch_next_page_) {
        scratch_next_page_ = first_page;
        return;
    }
    free_va_by_page_.emplace(first_page, page_count);
    free_va_by_len_.emplace(page_count, first_page);
}

bool Arena::alloc_scratch_va_range(uint32_t page_count, uint64_t* out_first_page) {
    auto it = free_va_by_len_.lower_bound({page_count, 0ull});
    if (it != free_va_by_len_.end()) {
        const uint32_t len = it->first;
        const uint64_t start = it->second;
        free_va_by_len_.erase(it);
        free_va_by_page_.erase(start);
        *out_first_page = start;
        if (len > page_count) {
            const uint64_t rem_start = start + page_count;
            const uint32_t rem_len = len - page_count;
            free_va_by_page_.emplace(rem_start, rem_len);
            free_va_by_len_.emplace(rem_len, rem_start);
        }
        return true;
    }
    const uint64_t max_page = kAddressMask >> kPageShift;
    if (scratch_next_page_ > max_page || page_count - 1u > max_page - scratch_next_page_) {
        return false;
    }
    *out_first_page = scratch_next_page_;
    scratch_next_page_ += page_count;
    return true;
}

void Arena::trim_recycled_scratch_to_budget(uint32_t reserve_for_new) {
    while (recycled_fifo_head_ != kNoSlot &&
           static_cast<uint64_t>(scratch_live_pages_) + scratch_recycled_pages_ + reserve_for_new >
               scratch_budget_pages_) {
        reclaim_oldest_recycled_scratch();
    }
}

Ensure Arena::acquire_scratch(uint64_t byte_size, ScratchAllocation* out) {
    if (out != nullptr) {
        *out = {};
    }
    const uint64_t span = byte_size ? byte_size : 1ull;
    const uint64_t needed64 = 1ull + (span - 1ull) / kPageBytes;
    if (needed64 > scratch_budget_pages_ || needed64 > capacity_) {
        ++stats_.scratch_budget_exceeded;
        ++stats_.arena_full;
        return Ensure::ArenaFull;
    }
    const uint32_t needed = static_cast<uint32_t>(needed64);

    // 1. O(1)/O(log K) best-fit recycle from previously released scratch blocks (zero new pages / zero allocs).
    RecycledScratch chosen{};
    if (pop_best_fit_recycled_scratch(needed, &chosen)) {
        Ensure worst = Ensure::Resident;
        for (uint32_t i = 0; i < chosen.page_count; ++i) {
            const Ensure e = ensure_page(chosen.first_page + i, true);
            if (e == Ensure::ArenaFull || e == Ensure::TableFull || e == Ensure::OutOfRange) {
                if (i > 0) {
                    unpin_page_range(chosen.first_page, i);
                }
                // Restore block to recycled pool so its pages are never leaked.
                push_recycled_scratch(chosen);
                return e;
            }
            if (e == Ensure::Uploaded) worst = e;
        }
        for (uint32_t i = 0; i < chosen.page_count; ++i) {
            mark_gpu_written(chosen.first_page + i);
        }
        scratch_live_pages_ += chosen.page_count;
        insert_active_scratch(chosen);
        ++stats_.scratch_reuses;
        if (out != nullptr) {
            out->gpu_addr = chosen.first_page << kPageShift;
            out->size_bytes = static_cast<uint64_t>(chosen.page_count) * kPageBytes;
            out->first_page = chosen.first_page;
            out->page_count = chosen.page_count;
            out->pool_id = chosen.pool_id;
        }
        return worst;
    }

    // 2. Evict unpinned recycled blocks if needed to fit within bounded scratch budget.
    if (static_cast<uint64_t>(scratch_live_pages_) + needed > scratch_budget_pages_) {
        ++stats_.scratch_budget_exceeded;
        ++stats_.arena_full;
        return Ensure::ArenaFull;
    }
    trim_recycled_scratch_to_budget(needed);

    uint64_t first_page = 0;
    if (!alloc_scratch_va_range(needed, &first_page)) {
        ++stats_.out_of_range;
        return Ensure::OutOfRange;
    }
    Ensure worst = Ensure::Resident;
    for (uint32_t i = 0; i < needed; ++i) {
        const Ensure e = ensure_page(first_page + i, true);
        if (e == Ensure::ArenaFull || e == Ensure::TableFull || e == Ensure::OutOfRange) {
            for (uint32_t j = 0; j < i; ++j) {
                const uint32_t lslot = find_linear_slot(first_page + j);
                if (lslot != kNoSlot) {
                    PageMeta& m = slot_meta_[lslot];
                    if (m.pins > 0) {
                        --m.pins;
                        if (m.pins == 0) --pinned_count_;
                    }
                    if (m.gpu_owned) {
                        m.gpu_owned = false;
                        --gpu_owned_count_;
                    }
                    m.epoch = 0;
                    if (m.pins == 0) {
                        if (m.in_evict) {
                            evict_move_back(lslot);
                        } else {
                            evict_push_back(lslot);
                        }
                    }
                }
            }
            release_scratch_va_range(first_page, needed);
            return e;
        }
        if (e == Ensure::Uploaded) worst = e;
    }
    for (uint32_t i = 0; i < needed; ++i) {
        mark_gpu_written(first_page + i);
    }

    scratch_live_pages_ += needed;
    const uint32_t pool_id = scratch_next_id_;
    if (++scratch_next_id_ == 0) {
        scratch_next_id_ = 1;
    }
    const RecycledScratch entry{first_page, needed, pool_id};
    insert_active_scratch(entry);
    if (out != nullptr) {
        out->gpu_addr = first_page << kPageShift;
        out->size_bytes = static_cast<uint64_t>(needed) * kPageBytes;
        out->first_page = first_page;
        out->page_count = needed;
        out->pool_id = pool_id;
    }
    return worst;
}

void Arena::release_scratch(const ScratchAllocation& alloc) {
    if (!alloc.valid()) return;
    RecycledScratch entry{};
    if (!erase_active_scratch(alloc.pool_id, &entry)) return;

    unpin_page_range(entry.first_page, entry.page_count);
    scratch_live_pages_ -= entry.page_count;
    push_recycled_scratch(entry);
    trim_recycled_scratch_to_budget(0u);
}

void Arena::mark_gpu_written(uint64_t page) {
    const uint32_t lslot = find_linear_slot(page);
    if (lslot != kNoSlot) {
        PageMeta& m = slot_meta_[lslot];
        if (!m.gpu_owned) {
            m.gpu_owned = true;
            ++gpu_owned_count_;
            evict_unlink(lslot);
        }
        m.dirty = false;
    }
}

void Arena::mark_gpu_written_range(uint64_t addr, uint64_t size) {
    if (size == 0) return;
    const uint64_t masked = addr & kAddressMask;
    const uint64_t end_addr = (size - 1ull > kAddressMask - masked) ? kAddressMask : (masked + size - 1ull);
    for (uint64_t p = page_of(masked); p <= page_of(end_addr); ++p) {
        mark_gpu_written(p);
    }
}

void Arena::mark_cpu_remapped(uint64_t addr, uint64_t size) {
    if (size == 0) return;
    const uint64_t masked = addr & kAddressMask;
    const uint64_t end_addr = (size - 1ull > kAddressMask - masked) ? kAddressMask : (masked + size - 1ull);
    for (uint64_t p = page_of(masked); p <= page_of(end_addr); ++p) {
        const uint32_t lslot = find_linear_slot(p);
        if (lslot == kNoSlot) continue;
        PageMeta& m = slot_meta_[lslot];
        if (m.gpu_owned) {
            m.gpu_owned = false;
            --gpu_owned_count_;
            if (m.pins == 0) {
                sync_evict_membership(lslot);
            }
        }
        m.dirty = true;
    }
}

void Arena::mark_cpu_dirty(uint64_t page) {
    const uint32_t lslot = find_linear_slot(page);
    if (lslot != kNoSlot) {
        slot_meta_[lslot].dirty = true;
    }
}

bool Arena::is_resident(uint64_t page) const {
    if (page >> (kAddressBits - kPageShift)) return false;
    const uint32_t t = dir_[top_index(page)];
    if (t == 0) return false;
    return entry_valid(dir_[kTopEntries + (t - 1) * kL2Entries + l2_index(page)]);
}

bool Arena::is_gpu_owned(uint64_t page) const {
    const uint32_t lslot = find_linear_slot(page);
    return lslot != kNoSlot && slot_meta_[lslot].gpu_owned;
}

std::vector<Upload> Arena::take_uploads() {
    std::vector<Upload> out;
    out.swap(uploads_);
    return out;
}

void Arena::take_uploads_into(std::vector<Upload>& out) {
    out.clear();
    if (out.capacity() < uploads_.size()) {
        out.reserve(uploads_.size());
    }
    out.insert(out.end(), uploads_.begin(), uploads_.end());
    uploads_.clear();
}

void Arena::reserve_upload_capacity(size_t count) {
    uploads_.reserve(count);
    scratch_nodes_.reserve(std::min<size_t>(count, 64u));
}

Stats Arena::stats() const {
    Stats s = stats_;
    s.resident = resident_count_;
    s.pinned = pinned_count_;
    s.gpu_owned = gpu_owned_count_;
    s.scratch_live_pages = scratch_live_pages_;
    s.scratch_recycled_pages = scratch_recycled_pages_;
    return s;
}

std::string Arena::json() const {
    const Stats s = stats();
    char buf[2048];
    const int n = std::snprintf(
        buf, sizeof buf,
        "{\"arena_bytes\": %llu, \"allocated_arena_bytes\": %llu, \"committed_slab_bytes\": %llu, "
        "\"resident_bytes\": %llu, \"arenas_touched\": %u, \"pages_resident\": %llu, \"pages_pinned\": %llu, "
        "\"pages_gpu_owned\": %llu, \"uploads\": %llu, \"evictions\": %llu, "
        "\"skipped_gpu_owned\": %llu, \"arena_full\": %llu, \"table_full\": %llu, "
        "\"out_of_range\": %llu, \"rt_fault\": %llu, \"dispatches\": %llu, \"unreadable_pages\": %llu, "
        "\"dir_words\": %zu, \"scratch_live_pages\": %llu, \"scratch_recycled_pages\": %llu, "
        "\"scratch_reuses\": %llu, \"scratch_evictions\": %llu, \"scratch_budget_exceeded\": %llu, "
        "\"staged_structures\": %llu, \"staged_bytes\": %llu, \"skips\": {",
        (unsigned long long)capacity_bytes(), (unsigned long long)allocated_arena_bytes(),
        (unsigned long long)committed_slab_bytes(), (unsigned long long)resident_bytes(),
        arenas_touched(), (unsigned long long)s.resident,
        (unsigned long long)s.pinned, (unsigned long long)s.gpu_owned,
        (unsigned long long)s.uploads, (unsigned long long)s.evictions,
        (unsigned long long)s.skipped_gpu_owned, (unsigned long long)s.arena_full,
        (unsigned long long)s.table_full, (unsigned long long)s.out_of_range,
        (unsigned long long)s.faults, (unsigned long long)s.dispatches,
        (unsigned long long)s.unreadable_pages, dir_.size(),
        (unsigned long long)s.scratch_live_pages, (unsigned long long)s.scratch_recycled_pages,
        (unsigned long long)s.scratch_reuses, (unsigned long long)s.scratch_evictions,
        (unsigned long long)s.scratch_budget_exceeded, (unsigned long long)s.staged_structures,
        (unsigned long long)s.staged_bytes);
    std::string out;
    out.reserve(static_cast<size_t>(n > 0 ? n : 0) + 256u);
    if (n > 0) {
        out.append(buf, static_cast<size_t>(n));
    }
    for (size_t i = 0; i < static_cast<size_t>(SkipReason::Count); ++i) {
        if (i) out += ", ";
        const int sn = std::snprintf(buf, sizeof buf, "\"%s\": %llu", skip_reason_name(static_cast<SkipReason>(i)),
                                     (unsigned long long)s.skips[i]);
        if (sn > 0) {
            out.append(buf, static_cast<size_t>(sn));
        }
    }
    out += "}}";
    return out;
}

namespace {
std::mutex g_report_mutex;
std::condition_variable g_report_cv;
const void* g_report_owner = nullptr;
std::function<std::string()> g_report_provider;
size_t g_report_in_flight = 0;
std::thread::id g_report_in_flight_thread{};
}  // namespace

void set_report_provider(const void* owner, std::function<std::string()> provider) {
    std::lock_guard<std::mutex> lock(g_report_mutex);
    g_report_owner = owner;
    g_report_provider = std::move(provider);
}

void clear_report_provider(const void* owner) {
    std::unique_lock<std::mutex> lock(g_report_mutex);
    if (g_report_owner == owner) {
        g_report_owner = nullptr;
        g_report_provider = nullptr;
        // Wait for any in-flight report_json() invocation on another thread to finish before the
        // owner is destroyed (prevents UAF on the captured owner pointer without holding the mutex
        // during provider execution).
        g_report_cv.wait(lock, [] {
            return g_report_in_flight == 0 ||
                   (g_report_in_flight == 1 && g_report_in_flight_thread == std::this_thread::get_id());
        });
    }
}

std::string report_json() {
    std::function<std::string()> provider;
    {
        std::lock_guard<std::mutex> lock(g_report_mutex);
        provider = g_report_provider;
        if (!provider) {
            return std::string("{}");
        }
        ++g_report_in_flight;
        g_report_in_flight_thread = std::this_thread::get_id();
    }
    struct InFlightGuard {
        ~InFlightGuard() {
            std::lock_guard<std::mutex> lock(g_report_mutex);
            --g_report_in_flight;
            if (g_report_in_flight == 0) {
                g_report_in_flight_thread = {};
                g_report_cv.notify_all();
            }
        }
    } guard;
    return provider();
}

}  // namespace playgta6::gpu::rt_arena

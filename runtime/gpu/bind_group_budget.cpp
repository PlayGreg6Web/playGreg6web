#include "gpu/bind_group_budget.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <limits>

namespace playgta6::gpu {

namespace {

bool read_env_budget(const char* name, size_t fallback, size_t* out) noexcept {
    if (name == nullptr || out == nullptr) {
        return false;
    }
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return false;
    }
    const bool non_empty = buf[0] != '\0';
    if (non_empty) {
        *out = parse_bind_group_budget_value(buf, fallback);
    }
    std::free(buf);
    return non_empty;
#else
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    *out = parse_bind_group_budget_value(v, fallback);
    return true;
#endif
}

}  // namespace

size_t parse_bind_group_budget_value(const char* value, size_t fallback) noexcept {
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    // Reject leading whitespace/signs to keep env parsing strict and predictable.
    if (value[0] < '0' || value[0] > '9') {
        return fallback;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (errno == ERANGE || end == value || end == nullptr || *end != '\0') {
        return fallback;
    }
    if (parsed > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
        return std::numeric_limits<size_t>::max();
    }
    return static_cast<size_t>(parsed);
}

size_t default_bind_group_budget_from_env() noexcept {
#if defined(__EMSCRIPTEN__)
    // Browser Wasm64 / WebGPU has tighter GPU-process descriptor and JS-handle budgets than
    // native desktop Dawn; keep guest live bind groups tightly bounded so wgpu_worker never
    // accumulates ~9k-12k stale bind groups (#2419, #663). Still overridable via env vars.
    constexpr size_t kFallback = 4096u;
#else
    constexpr size_t kFallback = kDefaultBindGroupBudget;
#endif
    size_t value = kFallback;
    if (read_env_budget("PLAYGTA6_GUEST_BIND_GROUP_BUDGET", kFallback, &value)) {
        return value;
    }
    if (read_env_budget("PG6_GUEST_BIND_GROUP_BUDGET", kFallback, &value)) {
        return value;
    }
    if (read_env_budget("PLAYGTA6_BIND_GROUP_BUDGET", kFallback, &value)) {
        return value;
    }
    return kFallback;
}

void merge_capped_unique_budget_ids(std::vector<uint32_t>& dst, std::span<const uint32_t> incoming,
                                    size_t max_count) {
    if (incoming.empty() || max_count == 0) {
        return;
    }
    const size_t prev_n = dst.size();
    if (prev_n == 0) {
        dst.reserve(std::min(incoming.size(), max_count));
        for (const uint32_t id : incoming) {
            if (id != 0) {
                dst.push_back(id);
                if (dst.size() >= max_count) {
                    break;
                }
            }
        }
        return;
    }
    if (prev_n >= max_count) {
        return;
    }
    if (!std::is_sorted(dst.begin(), dst.end())) {
        std::sort(dst.begin(), dst.end());
    }
    for (const uint32_t id : incoming) {
        const uint32_t* base = dst.data();
        if (id != 0 && !std::binary_search(base, base + prev_n, id)) {
            dst.push_back(id);
            if (dst.size() >= max_count) {
                break;
            }
        }
    }
    if (dst.size() > prev_n) {
        std::sort(dst.begin(), dst.end());
        dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
    }
}

BindGroupBudget::BindGroupBudget(size_t limit) : limit_(limit) {}

void BindGroupBudget::set_limit(size_t limit) noexcept {
    limit_.store(limit, std::memory_order_relaxed);
}

uint32_t BindGroupBudget::hash_id(uint32_t id) noexcept {
    // 32-bit Murmur3 finalizer for uniform distribution of sequential resource ids.
    uint32_t x = id;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

void BindGroupBudget::link_head(uint32_t& head, uint32_t& tail, uint32_t idx) noexcept {
    Node& n = nodes_[idx];
    n.prev = kNone;
    n.next = head;
    if (head != kNone) {
        nodes_[head].prev = idx;
    } else {
        tail = idx;
    }
    head = idx;
}

void BindGroupBudget::unlink(uint32_t& head, uint32_t& tail, uint32_t idx) noexcept {
    Node& n = nodes_[idx];
    if (n.prev != kNone) {
        nodes_[n.prev].next = n.next;
    } else {
        head = n.next;
    }
    if (n.next != kNone) {
        nodes_[n.next].prev = n.prev;
    } else {
        tail = n.prev;
    }
    n.prev = kNone;
    n.next = kNone;
}

uint32_t BindGroupBudget::find_node_locked(uint32_t id) const noexcept {
    if (id == 0 || map_.empty()) {
        return kNone;
    }
    const size_t mask = map_.size() - 1;
    size_t pos = static_cast<size_t>(hash_id(id)) & mask;
    for (size_t probe = 0; probe < map_.size(); ++probe) {
        const HashSlot& s = map_[pos];
        if (s.state == kSlotEmpty) {
            return kNone;
        }
        if (s.state == kSlotOccupied && s.key == id) {
            return s.node_idx;
        }
        pos = (pos + 1) & mask;
    }
    return kNone;
}

void BindGroupBudget::rehash_map_locked(size_t new_cap) {
    new_cap = std::bit_ceil(std::max<size_t>(new_cap, 256u));
    std::vector<HashSlot> next(new_cap);
    const size_t mask = new_cap - 1;
    size_t occupied = 0;
    for (const HashSlot& s : map_) {
        if (s.state != kSlotOccupied) {
            continue;
        }
        size_t pos = static_cast<size_t>(hash_id(s.key)) & mask;
        while (next[pos].state == kSlotOccupied) {
            pos = (pos + 1) & mask;
        }
        next[pos].key = s.key;
        next[pos].node_idx = s.node_idx;
        next[pos].state = kSlotOccupied;
        ++occupied;
    }
    map_.swap(next);
    map_occupied_ = occupied;
    map_tombstones_ = 0;
}

void BindGroupBudget::insert_map_locked(uint32_t id, uint32_t node_idx) {
    if (map_.empty()) {
        rehash_map_locked(256u);
    } else if ((map_occupied_ + map_tombstones_ + 1u) * 10u >= map_.size() * 7u) {
        // Grow when live occupancy >= 50%; shrink oversized tables after a transient burst;
        // otherwise rehash in place to clear tombstones without changing capacity.
        size_t next_cap = map_.size();
        if (map_occupied_ * 2u >= map_.size()) {
            next_cap = map_.size() * 2u;
        } else if (map_.size() >= 1024u && map_occupied_ * 8u < map_.size()) {
            next_cap = std::max<size_t>(256u, std::bit_ceil(std::max<size_t>(map_occupied_ * 4u, 256u)));
        }
        rehash_map_locked(next_cap);
    }
    const size_t mask = map_.size() - 1;
    size_t pos = static_cast<size_t>(hash_id(id)) & mask;
    size_t first_tombstone = map_.size();
    for (;;) {
        HashSlot& s = map_[pos];
        if (s.state == kSlotEmpty) {
            HashSlot& dst = (first_tombstone < map_.size()) ? map_[first_tombstone] : s;
            if (dst.state == kSlotTombstone) {
                --map_tombstones_;
            }
            dst.key = id;
            dst.node_idx = node_idx;
            dst.state = kSlotOccupied;
            ++map_occupied_;
            return;
        }
        if (s.state == kSlotTombstone && first_tombstone == map_.size()) {
            first_tombstone = pos;
        } else if (s.state == kSlotOccupied && s.key == id) {
            s.node_idx = node_idx;
            return;
        }
        pos = (pos + 1) & mask;
    }
}

void BindGroupBudget::erase_map_locked(uint32_t id) noexcept {
    if (id == 0 || map_.empty()) {
        return;
    }
    const size_t mask = map_.size() - 1;
    size_t pos = static_cast<size_t>(hash_id(id)) & mask;
    for (size_t probe = 0; probe < map_.size(); ++probe) {
        HashSlot& s = map_[pos];
        if (s.state == kSlotEmpty) {
            return;
        }
        if (s.state == kSlotOccupied && s.key == id) {
            s.key = 0;
            s.node_idx = kNone;
            s.state = kSlotTombstone;
            --map_occupied_;
            ++map_tombstones_;
            return;
        }
        pos = (pos + 1) & mask;
    }
}

uint32_t BindGroupBudget::alloc_node_locked() {
    if (free_head_ != kNone) {
        const uint32_t idx = free_head_;
        free_head_ = nodes_[idx].next;
        nodes_[idx] = Node{};
        nodes_[idx].in_use = true;
        return idx;
    }
    const uint32_t idx = static_cast<uint32_t>(nodes_.size());
    nodes_.emplace_back();
    nodes_[idx].in_use = true;
    return idx;
}

void BindGroupBudget::free_node_locked(uint32_t idx) noexcept {
    Node& n = nodes_[idx];
    n.id = 0;
    n.pin_count = 0;
    n.owner_id = kBindGroupOwnerDevice;
    n.prev = kNone;
    n.next = free_head_;
    n.in_use = false;
    free_head_ = idx;
}

void BindGroupBudget::sync_unpinned_atomics_locked() noexcept {
    const size_t cur_live = live_.load(std::memory_order_relaxed);
    unpinned_count_.store(cur_live > pinned_count_ ? (cur_live - pinned_count_) : 0u, std::memory_order_relaxed);
    unpinned_head_id_.store(unpinned_head_ != kNone ? nodes_[unpinned_head_].id : 0u, std::memory_order_relaxed);
}

void BindGroupBudget::untrack_node_locked(uint32_t idx, bool was_evicted) noexcept {
    Node& n = nodes_[idx];
    const uint32_t id = n.id;
    if (n.pin_count == 0) {
        unlink(unpinned_head_, unpinned_tail_, idx);
    } else {
        unlink(pinned_head_, pinned_tail_, idx);
        if (pinned_count_ > 0) {
            --pinned_count_;
        }
    }
    erase_map_locked(id);
    free_node_locked(idx);
    const size_t cur = live_.load(std::memory_order_relaxed);
    if (cur > 0) {
        live_.store(cur - 1u, std::memory_order_relaxed);
    }
    if (was_evicted) {
        ++evicted_;
    }
    sync_unpinned_atomics_locked();
}

bool BindGroupBudget::track(uint32_t id, uint64_t owner_id) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t existing = find_node_locked(id);
    if (existing != kNone) {
        Node& n = nodes_[existing];
        n.owner_id = owner_id;
        if (n.pin_count == 0 && unpinned_head_ != existing) {
            unlink(unpinned_head_, unpinned_tail_, existing);
            link_head(unpinned_head_, unpinned_tail_, existing);
            sync_unpinned_atomics_locked();
        }
        return false;
    }
    const uint32_t idx = alloc_node_locked();
    Node& n = nodes_[idx];
    n.id = id;
    n.owner_id = owner_id;
    n.pin_count = 0;
    link_head(unpinned_head_, unpinned_tail_, idx);
    insert_map_locked(id, idx);
    const size_t new_live = live_.load(std::memory_order_relaxed) + 1u;
    live_.store(new_live, std::memory_order_relaxed);
    if (new_live > peak_live_) {
        peak_live_ = new_live;
    }
    ++tracked_total_;
    sync_unpinned_atomics_locked();
    return true;
}

bool BindGroupBudget::track_pinned(uint32_t id, uint64_t owner_id) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t existing = find_node_locked(id);
    if (existing != kNone) {
        Node& n = nodes_[existing];
        n.owner_id = owner_id;
        if (n.pin_count == 0) {
            unlink(unpinned_head_, unpinned_tail_, existing);
            link_head(pinned_head_, pinned_tail_, existing);
            ++pinned_count_;
            sync_unpinned_atomics_locked();
        }
        if (n.pin_count < std::numeric_limits<uint32_t>::max()) {
            ++n.pin_count;
        }
        return false;
    }
    const uint32_t idx = alloc_node_locked();
    Node& n = nodes_[idx];
    n.id = id;
    n.owner_id = owner_id;
    n.pin_count = 1;
    link_head(pinned_head_, pinned_tail_, idx);
    ++pinned_count_;
    insert_map_locked(id, idx);
    const size_t new_live = live_.load(std::memory_order_relaxed) + 1u;
    live_.store(new_live, std::memory_order_relaxed);
    if (new_live > peak_live_) {
        peak_live_ = new_live;
    }
    ++tracked_total_;
    sync_unpinned_atomics_locked();
    return true;
}

bool BindGroupBudget::touch(uint32_t id) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t idx = find_node_locked(id);
    if (idx == kNone) {
        return false;
    }
    Node& n = nodes_[idx];
    if (n.pin_count == 0 && unpinned_head_ != idx) {
        unlink(unpinned_head_, unpinned_tail_, idx);
        link_head(unpinned_head_, unpinned_tail_, idx);
        sync_unpinned_atomics_locked();
    }
    return true;
}

void BindGroupBudget::touch_if_unpinned(uint32_t id) {
    if (id == 0) {
        return;
    }
    if (unpinned_count_.load(std::memory_order_relaxed) == 0u ||
        unpinned_head_id_.load(std::memory_order_relaxed) == id) {
        return;
    }
    touch(id);
}

bool BindGroupBudget::untrack(uint32_t id, bool was_evicted) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t idx = find_node_locked(id);
    if (idx == kNone) {
        return false;
    }
    untrack_node_locked(idx, was_evicted);
    return true;
}

size_t BindGroupBudget::untrack_batch(std::span<const uint32_t> ids, bool was_evicted) {
    if (ids.empty()) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    size_t removed = 0;
    for (const uint32_t id : ids) {
        if (id == 0) {
            continue;
        }
        const uint32_t idx = find_node_locked(id);
        if (idx == kNone) {
            continue;
        }
        Node& n = nodes_[idx];
        if (n.pin_count == 0) {
            unlink(unpinned_head_, unpinned_tail_, idx);
        } else {
            unlink(pinned_head_, pinned_tail_, idx);
            if (pinned_count_ > 0) {
                --pinned_count_;
            }
        }
        erase_map_locked(id);
        free_node_locked(idx);
        ++removed;
    }
    if (removed > 0) {
        const size_t cur = live_.load(std::memory_order_relaxed);
        live_.store(cur > removed ? (cur - removed) : 0u, std::memory_order_relaxed);
        if (was_evicted) {
            evicted_ += removed;
        }
        sync_unpinned_atomics_locked();
    }
    return removed;
}

bool BindGroupBudget::pin(uint32_t id) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t idx = find_node_locked(id);
    if (idx == kNone) {
        return false;
    }
    Node& n = nodes_[idx];
    if (n.pin_count == 0) {
        unlink(unpinned_head_, unpinned_tail_, idx);
        link_head(pinned_head_, pinned_tail_, idx);
        ++pinned_count_;
        sync_unpinned_atomics_locked();
    }
    if (n.pin_count < std::numeric_limits<uint32_t>::max()) {
        ++n.pin_count;
    }
    return true;
}

bool BindGroupBudget::unpin(uint32_t id) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t idx = find_node_locked(id);
    if (idx == kNone) {
        return false;
    }
    Node& n = nodes_[idx];
    if (n.pin_count == 0) {
        return false;
    }
    --n.pin_count;
    if (n.pin_count == 0) {
        unlink(pinned_head_, pinned_tail_, idx);
        link_head(unpinned_head_, unpinned_tail_, idx);
        if (pinned_count_ > 0) {
            --pinned_count_;
        }
        sync_unpinned_atomics_locked();
    }
    return true;
}

void BindGroupBudget::unpin_batch(std::span<const uint32_t> ids) {
    if (ids.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    bool changed = false;
    for (const uint32_t id : ids) {
        if (id == 0) {
            continue;
        }
        const uint32_t idx = find_node_locked(id);
        if (idx == kNone) {
            continue;
        }
        Node& n = nodes_[idx];
        if (n.pin_count == 0) {
            continue;
        }
        --n.pin_count;
        if (n.pin_count == 0) {
            unlink(pinned_head_, pinned_tail_, idx);
            link_head(unpinned_head_, unpinned_tail_, idx);
            if (pinned_count_ > 0) {
                --pinned_count_;
            }
            changed = true;
        }
    }
    if (changed) {
        sync_unpinned_atomics_locked();
    }
}

bool BindGroupBudget::is_pinned(uint32_t id) const {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t idx = find_node_locked(id);
    return idx != kNone && nodes_[idx].pin_count > 0;
}

bool BindGroupBudget::contains(uint32_t id) const {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return find_node_locked(id) != kNone;
}

size_t BindGroupBudget::compute_evict_count_locked(size_t target_live, size_t max_candidates) const noexcept {
    const size_t cur_live = live_.load(std::memory_order_relaxed);
    size_t target = target_live;
    if (target == kUseCurrentLimit) {
        target = limit_.load(std::memory_order_relaxed);
        if (target == 0) {
            return 0;  // unlimited
        }
    }
    if (cur_live <= target) {
        return 0;
    }
    const size_t unpinned = cur_live > pinned_count_ ? (cur_live - pinned_count_) : 0u;
    if (unpinned == 0) {
        return 0;
    }
    size_t need = cur_live - target;
    if (need > unpinned) {
        need = unpinned;
    }
    if (max_candidates != 0 && need > max_candidates) {
        need = max_candidates;
    }
    return need;
}

size_t BindGroupBudget::collect_eviction_candidates(std::vector<BindGroupEvictCandidate>* out,
                                                    size_t target_live,
                                                    size_t max_candidates) const {
    if (out != nullptr) {
        out->clear();
    }
    const size_t fast_live = live_.load(std::memory_order_relaxed);
    if (target_live == kUseCurrentLimit) {
        const size_t fast_lim = limit_.load(std::memory_order_relaxed);
        if (fast_lim == 0 || fast_live <= fast_lim) {
            return 0;
        }
    } else if (fast_live <= target_live) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t need = compute_evict_count_locked(target_live, max_candidates);
    if (need == 0 || unpinned_tail_ == kNone) {
        return 0;
    }
    if (out != nullptr) {
        out->reserve(need);
    }
    size_t count = 0;
    uint32_t cur = unpinned_tail_;
    while (cur != kNone && count < need) {
        const Node& n = nodes_[cur];
        if (out != nullptr) {
            out->push_back(BindGroupEvictCandidate{n.id, n.owner_id});
        }
        cur = n.prev;
        ++count;
    }
    return count;
}

size_t BindGroupBudget::evict_to_target(std::vector<BindGroupEvictCandidate>* out, size_t target_live) {
    if (out != nullptr) {
        out->clear();
    }
    const size_t fast_live = live_.load(std::memory_order_relaxed);
    if (target_live == kUseCurrentLimit) {
        const size_t fast_lim = limit_.load(std::memory_order_relaxed);
        if (fast_lim == 0 || fast_live <= fast_lim) {
            return 0;
        }
    } else if (fast_live <= target_live) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t need = compute_evict_count_locked(target_live, 0);
    if (need == 0 || unpinned_tail_ == kNone) {
        return 0;
    }
    if (out != nullptr) {
        out->reserve(need);
    }
    size_t count = 0;
    while (unpinned_tail_ != kNone && count < need) {
        const uint32_t victim_idx = unpinned_tail_;
        if (out != nullptr) {
            const Node& n = nodes_[victim_idx];
            out->push_back(BindGroupEvictCandidate{n.id, n.owner_id});
        }
        untrack_node_locked(victim_idx, /*was_evicted=*/true);
        ++count;
    }
    return count;
}

void BindGroupBudget::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    nodes_.clear();
    free_head_ = kNone;
    unpinned_head_ = kNone;
    unpinned_tail_ = kNone;
    pinned_head_ = kNone;
    pinned_tail_ = kNone;
    pinned_count_ = 0;
    map_.clear();
    map_occupied_ = 0;
    map_tombstones_ = 0;
    live_.store(0, std::memory_order_relaxed);
    unpinned_count_.store(0, std::memory_order_relaxed);
    unpinned_head_id_.store(0, std::memory_order_relaxed);
}

BindGroupBudgetStats BindGroupBudget::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    BindGroupBudgetStats s;
    s.limit = limit_.load(std::memory_order_relaxed);
    s.live = live_.load(std::memory_order_relaxed);
    s.pinned = pinned_count_;
    s.peak_live = peak_live_;
    s.tracked_total = tracked_total_;
    s.evicted = evicted_;
    s.copy_reused = copy_reused_.load(std::memory_order_relaxed);
    s.copy_destroyed = copy_destroyed_.load(std::memory_order_relaxed);
    return s;
}

}  // namespace playgta6::gpu

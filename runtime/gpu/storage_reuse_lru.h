// Least recently used order of the relocated storage homes, with an index for the miss path's reuse
// scan (Device::relocate_storage_buffer, #663 / #2256).
//
// The scan walks the homes oldest first, at most `window` of them, stops at the first home still in
// use (bound fewer than `reuse_after` presents ago) and takes the first settled home of the same kind
// (dedicated or shared chunk slot) whose capacity is at least `need`. find_reuse_linear() is that walk.
// find_reuse() gives the same answer without the walk:
// - every node carries a sequence number that grows along the order (a bind moves the node to the back
//   with a new one), so "before" is a number compare;
// - `boundary_` is the node at rank `window` (the first one the walk cannot reach), kept in O(1) per
//   insert / erase / bind;
// - nodes are also listed per bind present (oldest first): the walk stops at the oldest node of the
//   presents that are not settled yet (a handful, the last reuse_after ones);
// - and per kind and capacity bucket (four buckets per power of two, oldest first): every node of a
//   bucket above need's bucket is large enough, so its front is its oldest candidate; need's own bucket
//   is walked from the front until a large enough node or a node past the best one so far.
// The answer is the oldest candidate if it is before both the boundary and the first unsettled node.
// Dedicated homes are also linked in their own oldest-first intrusive list (`dedicated_front()` /
// `dedicated_bytes()`) so idle cold-home reclamation (`select_cold_dedicated()`, #2419 / #663) runs
// in O(k) without scanning shared-chunk nodes.
// Nodes are owned by the caller (embedded in its entries) and linked in place: no allocation per bind.
// Not thread-safe: the owner locks.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>

namespace playgta6::gpu::d3d12_guest {

inline constexpr uint64_t kMaxReuseSlackBytes = uint64_t{64u} << 10;

// Upper bound on candidate slot capacity when reusing a settled home for a `need`-byte range:
// `max(need * 2, need + 64 KiB)` with overflow saturation. Keeps small misses from stealing
// multi-MiB homes and cascading settled-byte evictions (#2419).
inline constexpr uint64_t max_reuse_capacity(uint64_t need) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t doubled = need <= kMax / 2u ? need * 2u : kMax;
    const uint64_t padded = need <= kMax - kMaxReuseSlackBytes ? need + kMaxReuseSlackBytes : kMax;
    return doubled > padded ? doubled : padded;
}

template <class Entry>
class StorageReuseLru {
public:
    struct Node {
        Entry* entry = nullptr;
        uint64_t last_used_present = 0;  // present at the last bind (reuse guard, #663)
        uint64_t slot_capacity = 0;
        bool dedicated = false;

    private:
        friend class StorageReuseLru;
        struct PresentGroup;
        uint64_t seq_ = 0;
        Node* prev_ = nullptr;   // whole order
        Node* next_ = nullptr;
        Node* bprev_ = nullptr;  // capacity bucket
        Node* bnext_ = nullptr;
        Node* dprev_ = nullptr;  // dedicated-only order (when dedicated == true)
        Node* dnext_ = nullptr;
        Node* gprev_ = nullptr;  // present group
        Node* gnext_ = nullptr;
        PresentGroup* group_ = nullptr;
        struct PresentGroup {
            Node* head = nullptr;
            Node* tail = nullptr;
        };
    };

    explicit StorageReuseLru(size_t window) : window_(window) {}
    StorageReuseLru(const StorageReuseLru&) = delete;
    StorageReuseLru& operator=(const StorageReuseLru&) = delete;

    bool empty() const noexcept { return head_ == nullptr; }
    size_t size() const noexcept { return size_; }
    Node* front() const noexcept { return head_; }
    static Node* next(const Node* n) noexcept { return n->next_; }
    Node* dedicated_front() const noexcept { return dedicated_head_; }
    static Node* dedicated_next(const Node* n) noexcept { return n->dnext_; }
    size_t dedicated_size() const noexcept { return dedicated_size_; }
    uint64_t dedicated_bytes() const noexcept { return dedicated_bytes_; }

    // Links `n` (not linked) at the back as bound at `present`.
    // Guard against duplicate push on an already-linked node so intrusive links can never cycle.
    void push_back(Node* n, Entry* entry, uint64_t present, uint64_t slot_capacity, bool dedicated) {
        if (n == nullptr) return;
        if (n->group_ != nullptr) {
            touch(n, present);
            return;
        }
        n->entry = entry;
        n->slot_capacity = slot_capacity;
        n->dedicated = dedicated;
        link_back(n, present);
    }
    // A bind: `n` moves to the back with this present.
    void touch(Node* n, uint64_t present) {
        if (n == nullptr || n->group_ == nullptr) return;
        if (present < n->last_used_present) present = n->last_used_present;
        if (n == tail_ && n->last_used_present == present) [[likely]] {
            return;
        }
        // Move `n` to the back of the global order (updating boundary_ in O(1)) and its capacity
        // bucket (skipping bucket unlink/relink when already at its bucket tail).
        if (n != tail_) {
            if (boundary_ != nullptr && (n == boundary_ || n->seq_ < boundary_->seq_)) {
                boundary_ = boundary_->next_;
                if (boundary_ == nullptr && size_ > window_) {
                    boundary_ = n;
                }
            }
            (n->prev_ != nullptr ? n->prev_->next_ : head_) = n->next_;
            n->next_->prev_ = n->prev_;
            n->prev_ = tail_;
            n->next_ = nullptr;
            tail_->next_ = n;
            tail_ = n;
        }
        n->seq_ = ++seq_;

        if (n->bnext_ != nullptr) {
            const size_t kind = n->dedicated ? 1 : 0;
            const size_t b = bucket_of(n->slot_capacity);
            List& bl = buckets_[kind][b];
            (n->bprev_ != nullptr ? n->bprev_->bnext_ : bl.head) = n->bnext_;
            n->bnext_->bprev_ = n->bprev_;
            n->bprev_ = bl.tail;
            n->bnext_ = nullptr;
            bl.tail->bnext_ = n;
            bl.tail = n;
        }
        if (n->dedicated && n->dnext_ != nullptr) {
            (n->dprev_ != nullptr ? n->dprev_->dnext_ : dedicated_head_) = n->dnext_;
            n->dnext_->dprev_ = n->dprev_;
            n->dprev_ = dedicated_tail_;
            n->dnext_ = nullptr;
            dedicated_tail_->dnext_ = n;
            dedicated_tail_ = n;
        }

        // Same-present bind (the common per-frame case): keep `n` in its existing PresentGroup
        // without erasing/re-allocating a std::map node.
        if (n->last_used_present == present) [[likely]] {
            if (n->gnext_ != nullptr) {
                typename Node::PresentGroup& pg = *n->group_;
                (n->gprev_ != nullptr ? n->gprev_->gnext_ : pg.head) = n->gnext_;
                n->gnext_->gprev_ = n->gprev_;
                n->gprev_ = pg.tail;
                n->gnext_ = nullptr;
                pg.tail->gnext_ = n;
                pg.tail = n;
            }
            return;
        }

        // Cross-present bind: detach from the old present group and attach to `present`'s group.
        typename Node::PresentGroup& old_pg = *n->group_;
        (n->gprev_ != nullptr ? n->gprev_->gnext_ : old_pg.head) = n->gnext_;
        (n->gnext_ != nullptr ? n->gnext_->gprev_ : old_pg.tail) = n->gprev_;
        if (old_pg.head == nullptr) {
            groups_.erase(n->last_used_present);
        }
        n->last_used_present = present;
        auto g = groups_.empty() || groups_.rbegin()->first != present ? groups_.try_emplace(present).first
                                                                       : std::prev(groups_.end());
        typename Node::PresentGroup& pg = g->second;
        n->group_ = &pg;
        n->gnext_ = nullptr;
        n->gprev_ = pg.tail;
        (pg.tail != nullptr ? pg.tail->gnext_ : pg.head) = n;
        pg.tail = n;
    }
    void erase(Node* n) { unlink(n); }
    // Forgets every node (their memory is the caller's).
    void clear() noexcept {
        head_ = tail_ = boundary_ = nullptr;
        dedicated_head_ = dedicated_tail_ = nullptr;
        size_ = 0;
        dedicated_size_ = 0;
        dedicated_bytes_ = 0;
        groups_.clear();
        buckets_ = {};
        nonempty_ = {};
    }

    // Selects up to `max_victims` oldest cold dedicated nodes when live dedicated bytes exceed
    // `soft_budget_bytes`, stopping once remaining dedicated bytes <= `target_budget_bytes`, at the
    // first warm dedicated node (not idle for at least `cold_presents` presents), or after scanning
    // at most `max_scan` nodes (defaults to 4 * max_victims when 0). `can_evict(const Node&)` filters
    // out nodes still referenced by the current frame or an unexecuted command list. Writes selected
    // nodes into `out[0..returned)` (caller-owned buffer: zero allocations) without unlinking them.
    template <class CanEvict>
    size_t select_cold_dedicated(uint64_t cur_present, uint64_t cold_presents, uint64_t soft_budget_bytes,
                                 uint64_t target_budget_bytes, Node** out, size_t max_victims,
                                 CanEvict&& can_evict, size_t max_scan = 0) const {
        if (dedicated_bytes_ <= soft_budget_bytes || max_victims == 0 || out == nullptr ||
            cur_present < cold_presents) {
            return 0;
        }
        const uint64_t cold_cutoff = cur_present - cold_presents;
        const uint64_t target = std::min(target_budget_bytes, soft_budget_bytes);
        const size_t kMaxSize = std::numeric_limits<size_t>::max();
        const size_t scan_limit = max_scan != 0 ? max_scan : (max_victims <= kMaxSize / 4 ? max_victims * 4 : kMaxSize);
        uint64_t projected_bytes = dedicated_bytes_;
        size_t count = 0;
        size_t scanned = 0;
        for (Node* n = dedicated_head_;
             n != nullptr && count < max_victims && scanned < scan_limit && projected_bytes > target;
             n = n->dnext_, ++scanned) {
            if (n->last_used_present > cold_cutoff) {
                break;
            }
            if (!can_evict(*n)) {
                continue;
            }
            out[count++] = n;
            projected_bytes -= std::min(projected_bytes, n->slot_capacity);
        }
        return count;
    }

    // The reference walk (see the file comment). *steps = nodes looked at.
    // When `max_capacity > 0`, skips slots whose `slot_capacity > max_capacity` (0 = unbounded).
    Node* find_reuse_linear(uint64_t present, bool forced, uint64_t need, bool dedicated, uint64_t reuse_after,
                            size_t* steps, uint64_t max_capacity = 0) const {
        if (max_capacity != 0 && max_capacity < need) {
            if (steps != nullptr) {
                *steps = 0;
            }
            return nullptr;
        }
        size_t scanned = 0;
        Node* found = nullptr;
        for (Node* l = head_; l != nullptr && scanned < window_; l = l->next_, ++scanned) {
            if (!forced && present < l->last_used_present + reuse_after) {
                break;
            }
            if (l->dedicated == dedicated && l->slot_capacity >= need &&
                (max_capacity == 0 || l->slot_capacity <= max_capacity)) {
                found = l;
                break;
            }
        }
        if (steps != nullptr) {
            *steps = scanned;
        }
        return found;
    }

    // Same answer as find_reuse_linear. *steps = groups, buckets and nodes looked at.
    // When `max_capacity > 0`, skips slots whose `slot_capacity > max_capacity` (0 = unbounded).
    Node* find_reuse(uint64_t present, bool forced, uint64_t need, bool dedicated, uint64_t reuse_after,
                     size_t* steps, uint64_t max_capacity = 0) const {
        if (max_capacity != 0 && max_capacity < need) {
            if (steps != nullptr) {
                *steps = 0;
            }
            return nullptr;
        }
        size_t looked = 0;
        // The walk cannot reach nodes at or after `bound`.
        uint64_t bound = boundary_ != nullptr ? boundary_->seq_ : kNoSeq;
        if (!forced) {
            for (auto g = groups_.rbegin(); g != groups_.rend() && present < g->first + reuse_after; ++g) {
                ++looked;
                bound = std::min(bound, g->second.head->seq_);
            }
        }
        Node* best = nullptr;
        uint64_t best_seq = bound;
        const auto& kind = buckets_[dedicated ? 1 : 0];
        const auto& mask = nonempty_[dedicated ? 1 : 0];
        const size_t first = bucket_of(need);
        const size_t last = max_capacity != 0 ? bucket_of(max_capacity) : kBuckets;
        // Buckets strictly between `first` and `last`: every node fits `[need, max_capacity]`, so
        // its front is the bucket's oldest valid candidate.
        const size_t above = first + 1;  // < kBuckets: bucket_of() is at most 251
        if (above < last) {
            const size_t first_w = above / 64;
            const size_t last_w = (last - 1) / 64;
            for (size_t w = first_w; w <= last_w; ++w) {
                uint64_t bits = mask[w];
                if (w == first_w) {
                    bits &= ~uint64_t{0} << (above % 64);
                }
                if (w == last_w && (last % 64) != 0) {
                    bits &= (uint64_t{1} << (last % 64)) - 1u;
                }
                while (bits != 0) {
                    const size_t b = w * 64 + static_cast<size_t>(std::countr_zero(bits));
                    bits &= bits - 1;
                    ++looked;
                    Node* h = kind[b].head;
                    if (h->seq_ < best_seq) {
                        best = h;
                        best_seq = h->seq_;
                    }
                }
            }
        }
        // need's own bucket: oldest first, up to the best candidate so far.
        for (Node* n = kind[first].head; n != nullptr && n->seq_ < best_seq; n = n->bnext_) {
            ++looked;
            if (n->slot_capacity >= need && (max_capacity == 0 || n->slot_capacity <= max_capacity)) {
                best = n;
                best_seq = n->seq_;
                break;
            }
        }
        // max_capacity's own bucket (when distinct from `first`): every node is >= need; check <= max_capacity.
        if (max_capacity != 0 && last > first) {
            for (Node* n = kind[last].head; n != nullptr && n->seq_ < best_seq; n = n->bnext_) {
                ++looked;
                if (n->slot_capacity <= max_capacity) {
                    best = n;
                    best_seq = n->seq_;
                    break;
                }
            }
        }
        if (steps != nullptr) {
            *steps = looked;
        }
        return best;
    }

private:
    static constexpr uint64_t kNoSeq = std::numeric_limits<uint64_t>::max();
    static constexpr size_t kBuckets = 256;  // 4 per power of two over 64-bit capacities (252 used)
    struct List {
        Node* head = nullptr;
        Node* tail = nullptr;
    };

    // Monotone in the capacity: [0, 4) one bucket each, then four per power of two.
    static size_t bucket_of(uint64_t cap) noexcept {
        if (cap < 4) {
            return static_cast<size_t>(cap);
        }
        const unsigned e = 63u - static_cast<unsigned>(std::countl_zero(cap));
        return 4u * (e - 1u) + static_cast<size_t>((cap >> (e - 2u)) & 3u);
    }

    void link_back(Node* n, uint64_t present) {
        n->last_used_present = present;
        n->seq_ = ++seq_;
        n->next_ = nullptr;
        n->prev_ = tail_;
        (tail_ != nullptr ? tail_->next_ : head_) = n;
        tail_ = n;
        ++size_;
        if (boundary_ == nullptr && size_ > window_) {
            boundary_ = n;  // size was window_: n is the node at rank window_
        }

        const size_t kind = n->dedicated ? 1 : 0;
        const size_t b = bucket_of(n->slot_capacity);
        List& bl = buckets_[kind][b];
        n->bnext_ = nullptr;
        n->bprev_ = bl.tail;
        (bl.tail != nullptr ? bl.tail->bnext_ : bl.head) = n;
        bl.tail = n;
        nonempty_[kind][b / 64] |= uint64_t{1} << (b % 64);

        if (n->dedicated) {
            n->dnext_ = nullptr;
            n->dprev_ = dedicated_tail_;
            (dedicated_tail_ != nullptr ? dedicated_tail_->dnext_ : dedicated_head_) = n;
            dedicated_tail_ = n;
            ++dedicated_size_;
            dedicated_bytes_ += n->slot_capacity;
        } else {
            n->dprev_ = n->dnext_ = nullptr;
        }

        // Presents only grow, so the group is nearly always the last one.
        auto g = groups_.empty() || groups_.rbegin()->first != present ? groups_.try_emplace(present).first
                                                                       : std::prev(groups_.end());
        typename Node::PresentGroup& pg = g->second;
        n->group_ = &pg;
        n->gnext_ = nullptr;
        n->gprev_ = pg.tail;
        (pg.tail != nullptr ? pg.tail->gnext_ : pg.head) = n;
        pg.tail = n;
    }

    void unlink(Node* n) {
        if (n == nullptr || n->group_ == nullptr) return;
        if (boundary_ != nullptr && (n == boundary_ || n->seq_ < boundary_->seq_)) {
            boundary_ = boundary_->next_;  // one node before it left the window: the next one moves in
        }
        (n->prev_ != nullptr ? n->prev_->next_ : head_) = n->next_;
        (n->next_ != nullptr ? n->next_->prev_ : tail_) = n->prev_;
        n->prev_ = n->next_ = nullptr;
        --size_;

        const size_t kind = n->dedicated ? 1 : 0;
        const size_t b = bucket_of(n->slot_capacity);
        List& bl = buckets_[kind][b];
        (n->bprev_ != nullptr ? n->bprev_->bnext_ : bl.head) = n->bnext_;
        (n->bnext_ != nullptr ? n->bnext_->bprev_ : bl.tail) = n->bprev_;
        n->bprev_ = n->bnext_ = nullptr;
        if (bl.head == nullptr) {
            nonempty_[kind][b / 64] &= ~(uint64_t{1} << (b % 64));
        }

        if (n->dedicated) {
            (n->dprev_ != nullptr ? n->dprev_->dnext_ : dedicated_head_) = n->dnext_;
            (n->dnext_ != nullptr ? n->dnext_->dprev_ : dedicated_tail_) = n->dprev_;
            n->dprev_ = n->dnext_ = nullptr;
            --dedicated_size_;
            dedicated_bytes_ -= std::min(dedicated_bytes_, n->slot_capacity);
        }

        typename Node::PresentGroup& pg = *n->group_;
        (n->gprev_ != nullptr ? n->gprev_->gnext_ : pg.head) = n->gnext_;
        (n->gnext_ != nullptr ? n->gnext_->gprev_ : pg.tail) = n->gprev_;
        n->gprev_ = n->gnext_ = nullptr;
        n->group_ = nullptr;
        if (pg.head == nullptr) {
            groups_.erase(n->last_used_present);
        }
    }

    size_t window_;
    Node* head_ = nullptr;
    Node* tail_ = nullptr;
    Node* boundary_ = nullptr;  // node at rank window_, or null while size_ <= window_
    Node* dedicated_head_ = nullptr;
    Node* dedicated_tail_ = nullptr;
    size_t size_ = 0;
    size_t dedicated_size_ = 0;
    uint64_t dedicated_bytes_ = 0;
    uint64_t seq_ = 0;
    std::map<uint64_t, typename Node::PresentGroup> groups_;  // present -> its nodes, oldest first
    std::array<std::array<List, kBuckets>, 2> buckets_{};     // [dedicated][capacity bucket]
    std::array<std::array<uint64_t, kBuckets / 64>, 2> nonempty_{};
};

}  // namespace playgta6::gpu::d3d12_guest

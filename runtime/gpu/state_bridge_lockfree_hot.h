#pragma once

// Lock-free root-constant ring allocator and dedicated leaf-mutex @group(3) bind-group cache
// + per-command-list 1-slot MRU cache (#2419).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/dyn_heap_bridge.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/ro_pack_direct.h"
#include "gpu/rt_arena.h"
#include "gpu/st_spill_bridge.h"

namespace playgta6::gpu::bridge {

namespace lockfree_detail {
inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
inline uint64_t hash_combine64(uint64_t seed, uint64_t value) noexcept {
    return seed ^ (splitmix64(value) + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2));
}
}  // namespace lockfree_detail

// Lock-free linear ring allocator packing `(lap_32 << 32) | cursor_32` into one atomic word.
// At default 16 MiB ring size, 32-bit `lap` wraps only after 64 PiB of root-constant uploads.
class AtomicRingCursor {
public:
    struct Allocation {
        uint32_t offset = 0;
        uint64_t lap = 0;
        bool wrapped = false;
    };

    AtomicRingCursor() noexcept = default;

    Allocation allocate(uint32_t aligned_size, uint32_t ring_bytes) noexcept {
        uint64_t cur = state_.load(std::memory_order_relaxed);
        for (;;) {
            uint32_t cursor = static_cast<uint32_t>(cur);
            uint32_t lap = static_cast<uint32_t>(cur >> 32);
            bool wrapped = false;
            if (uint64_t{cursor} + uint64_t{aligned_size} > uint64_t{ring_bytes}) {
                cursor = 0u;
                ++lap;
                wrapped = true;
            }
            const uint32_t offset = cursor;
            const uint64_t next = (uint64_t{lap} << 32) | uint64_t{cursor + aligned_size};
            if (state_.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return Allocation{offset, uint64_t{lap}, wrapped};
            }
        }
    }

    void reset() noexcept { state_.store(0u, std::memory_order_release); }
    uint32_t cursor() const noexcept { return static_cast<uint32_t>(state_.load(std::memory_order_acquire)); }
    uint64_t lap() const noexcept { return static_cast<uint64_t>(state_.load(std::memory_order_acquire) >> 32); }

private:
    std::atomic<uint64_t> state_{0};
};

// Content key for runtime-owned @group(3) bind groups (ro_pack, st_spill, rt_arena, dyn_heap, mesh_output).
struct RuntimeGroup3BindGroupKey {
    uint32_t layout_id = 0, ro_buffer_id = 0;
    uint64_t ro_byte_offset = 0, ro_byte_size = 0;
    uint32_t st_buffer_id = 0;
    uint64_t st_byte_offset = 0, st_byte_size = 0;
    bool rt_arena = false;
    uint32_t dyn_meta = 0, dyn_arena = 0, dyn_ctx = 0, dyn_arena1 = 0, dyn_arena2 = 0, dyn_arena3 = 0;
    bool mesh_output = false;
    ro_pack_direct::Bindings direct{};  // ro_pack direct alternates (count 0 = none)

    bool operator==(const RuntimeGroup3BindGroupKey& o) const noexcept {
        return layout_id == o.layout_id && ro_buffer_id == o.ro_buffer_id && ro_byte_offset == o.ro_byte_offset &&
               ro_byte_size == o.ro_byte_size && st_buffer_id == o.st_buffer_id &&
               st_byte_offset == o.st_byte_offset && st_byte_size == o.st_byte_size && rt_arena == o.rt_arena &&
               dyn_meta == o.dyn_meta && dyn_arena == o.dyn_arena && dyn_ctx == o.dyn_ctx &&
               dyn_arena1 == o.dyn_arena1 && dyn_arena2 == o.dyn_arena2 && dyn_arena3 == o.dyn_arena3 &&
               mesh_output == o.mesh_output && direct == o.direct;
    }
};

struct RuntimeGroup3BindGroupKeyHash {
    size_t operator()(const RuntimeGroup3BindGroupKey& k) const noexcept {
        using lockfree_detail::hash_combine64;
        using lockfree_detail::splitmix64;
        uint64_t h = hash_combine64(splitmix64((uint64_t{k.layout_id} << 32) | k.ro_buffer_id), k.ro_byte_offset);
        h = hash_combine64(hash_combine64(h, k.ro_byte_size),
                           (uint64_t{k.st_buffer_id} << 2) | (k.rt_arena ? 1ull : 0ull) | (k.mesh_output ? 2ull : 0ull));
        h = hash_combine64(hash_combine64(h, k.st_byte_offset), k.st_byte_size);
        h = hash_combine64(hash_combine64(h, (uint64_t{k.dyn_meta} << 32) | k.dyn_arena),
                           (uint64_t{k.dyn_ctx} << 32) | k.dyn_arena1);
        return static_cast<size_t>(
            hash_combine64(hash_combine64(h, (uint64_t{k.dyn_arena2} << 32) | k.dyn_arena3), k.direct.hash()));
    }
};

inline uint32_t fill_runtime_group3_entries(const RuntimeGroup3BindGroupKey& k, uint32_t mesh_buf,
                                            const uint32_t* rt_bufs, uint64_t dyn_meta_bytes,
                                            uint64_t dyn_arena_bytes, uint64_t dyn_arena1_bytes,
                                            GpuBindGroupEntry2* out, uint64_t dyn_arena2_bytes = 0u,
                                            uint64_t dyn_arena3_bytes = 0u) noexcept {
    uint32_t n = 0;
    auto push_buf = [&](uint32_t binding, uint32_t id, uint64_t offset, uint64_t size) noexcept {
        GpuBindGroupEntry2& dst = out[n++];
        dst = GpuBindGroupEntry2{};
        dst.binding = binding;
        dst.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        dst.resource_id = id;
        dst.offset = offset;
        dst.size = size;
    };
    if (k.mesh_output) push_buf(0u, mesh_buf, 0u, 0u);
    if (k.ro_buffer_id != 0u) {
        push_buf(ro_pack::kBindBuffer, k.ro_buffer_id, k.ro_byte_offset, k.ro_byte_size);
        n += ro_pack_direct::write_bind_entries(k.direct, out + n);
    }
    if (k.st_buffer_id != 0u) push_buf(st_spill::kBindBuffer, k.st_buffer_id, k.st_byte_offset, k.st_byte_size);
    if (k.dyn_meta != 0u) {
        push_buf(dyn_heap::kBindMeta, k.dyn_meta, 0u, dyn_meta_bytes);
        push_buf(dyn_heap::kBindArena, k.dyn_arena, 0u, dyn_arena_bytes);
        push_buf(dyn_heap::kBindCtx, k.dyn_ctx, 0u, dyn_heap::kCtxBytes);
        if (k.dyn_arena1 != 0u) push_buf(dyn_heap::kBindArena1, k.dyn_arena1, 0u, dyn_arena1_bytes);
        if (k.dyn_arena2 != 0u) push_buf(dyn_heap::kBindArena2, k.dyn_arena2, 0u, dyn_arena2_bytes);
        if (k.dyn_arena3 != 0u) push_buf(dyn_heap::kBindArena3, k.dyn_arena3, 0u, dyn_arena3_bytes);
    }
    if (k.rt_arena && rt_bufs != nullptr) {
        for (uint32_t i = 0; i < 6u; ++i) push_buf(rt_arena::kBindArena0 + i, rt_bufs[i], 0u, 0u);
    }
    return n;
}

// Per-CommandListBridge 1-slot MRU cache for @group(3) bind groups (0 locks, 0 hash lookups on hit).
struct RuntimeGroup3MruSlot {
    RuntimeGroup3BindGroupKey key{};
    uint32_t id = 0;
    uint64_t epoch = ~uint64_t{0};

    uint32_t lookup(uint64_t cur_epoch, const RuntimeGroup3BindGroupKey& want) const noexcept {
        return (id != 0u && epoch == cur_epoch && key == want) ? id : 0u;
    }
    void store(const RuntimeGroup3BindGroupKey& k, uint32_t bg_id, uint64_t ep) noexcept {
        key = k; id = bg_id; epoch = ep;
    }
    void reset() noexcept { id = 0u; epoch = ~uint64_t{0}; }
};

// Dedicated leaf-mutex bounded LRU cache for runtime @group(3) bind groups.
// Never invokes callbacks holding external locks; bumps atomic `epoch_` on any removal/eviction/clear.
class RuntimeGroup3Cache {
public:
    struct LookupResult { uint32_t id = 0; uint64_t epoch = 0; };
    struct PublishResult { uint32_t id = 0; uint64_t epoch = 0; bool inserted = false; };

    explicit RuntimeGroup3Cache(size_t max_entries = 512u) noexcept
        : max_entries_(std::max<size_t>(max_entries, 1u)) {}

    uint64_t epoch() const noexcept { return epoch_.load(std::memory_order_acquire); }

    LookupResult find_and_touch(const RuntimeGroup3BindGroupKey& key) {
        std::lock_guard lock(mutex_);
        const auto it = groups_.find(key);
        if (it == groups_.end() || it->second.id == 0u) return {};
        touch_locked(key, it->second);
        return LookupResult{it->second.id, epoch_.load(std::memory_order_relaxed)};
    }

    PublishResult publish_or_get(const RuntimeGroup3BindGroupKey& key, uint32_t candidate_id,
                                 std::vector<uint32_t>* evicted) {
        if (candidate_id == 0u) return {};
        std::lock_guard lock(mutex_);
        if (const auto it = groups_.find(key); it != groups_.end() && it->second.id != 0u) {
            touch_locked(key, it->second);
            return PublishResult{it->second.id, epoch_.load(std::memory_order_relaxed), false};
        }
        const uint64_t my_tick = ++tick_;
        groups_[key] = Entry{candidate_id, my_tick};
        lru_.emplace_back(my_tick, key);
        bool any_evicted = false;
        while (groups_.size() > max_entries_ && !lru_.empty()) {
            const auto [entry_tick, victim_key] = lru_.front();
            lru_.pop_front();
            const auto vit = groups_.find(victim_key);
            if (vit == groups_.end() || vit->second.tick != entry_tick || victim_key == key) continue;
            if (evicted != nullptr && vit->second.id != 0u) evicted->push_back(vit->second.id);
            groups_.erase(vit);
            any_evicted = true;
        }
        if (lru_.size() > max_entries_ * 4u) compact_lru_locked();
        uint64_t ep = epoch_.load(std::memory_order_relaxed);
        if (any_evicted) ep = epoch_.fetch_add(1u, std::memory_order_release) + 1u;
        return PublishResult{candidate_id, ep, true};
    }

    template <typename Pred>
    size_t erase_if(Pred&& pred, std::vector<uint32_t>* stale) {
        std::lock_guard lock(mutex_);
        size_t removed = 0u;
        for (auto it = groups_.begin(); it != groups_.end();) {
            if (pred(it->first)) {
                if (stale != nullptr && it->second.id != 0u) stale->push_back(it->second.id);
                it = groups_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        if (removed != 0u) epoch_.fetch_add(1u, std::memory_order_release);
        return removed;
    }

    void clear(std::vector<uint32_t>* stale = nullptr) {
        std::lock_guard lock(mutex_);
        if (stale != nullptr) {
            for (const auto& [k, v] : groups_) { if (v.id != 0u) stale->push_back(v.id); }
        }
        groups_.clear();
        lru_.clear();
        epoch_.fetch_add(1u, std::memory_order_release);
    }

    size_t size() const { std::lock_guard lock(mutex_); return groups_.size(); }

private:
    struct Entry { uint32_t id = 0; uint64_t tick = 0; };
    void touch_locked(const RuntimeGroup3BindGroupKey& key, Entry& slot) {
        if (slot.tick == tick_) return;
        slot.tick = ++tick_;
        lru_.emplace_back(slot.tick, key);
        if (lru_.size() > max_entries_ * 4u) compact_lru_locked();
    }
    void compact_lru_locked() {
        std::deque<std::pair<uint64_t, RuntimeGroup3BindGroupKey>> kept;
        for (const auto& [entry_tick, k] : lru_) {
            const auto fit = groups_.find(k);
            if (fit != groups_.end() && fit->second.tick == entry_tick) kept.emplace_back(entry_tick, k);
        }
        lru_.swap(kept);
    }

    const size_t max_entries_;
    mutable std::mutex mutex_;
    std::unordered_map<RuntimeGroup3BindGroupKey, Entry, RuntimeGroup3BindGroupKeyHash> groups_;
    std::deque<std::pair<uint64_t, RuntimeGroup3BindGroupKey>> lru_;
    uint64_t tick_ = 0;
    std::atomic<uint64_t> epoch_{0};
};

}  // namespace playgta6::gpu::bridge

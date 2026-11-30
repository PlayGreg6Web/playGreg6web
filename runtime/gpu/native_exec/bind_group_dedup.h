#pragma once

// Content-keyed reuse of the executor's Dawn bind groups (create_bind_group2). The D3D12 layer creates and
// destroys thousands of stream bind groups per frame (a heavy frame ~6.5k), most of them binding exactly
// what an earlier group bound. A Dawn bind group is an immutable (layout, entries) tuple, so a group whose
// layout and every entry (binding, buffer + offset + size, sampler, texture view) are the same objects as a
// cached one is that group: the stream id gets the cached handle instead of a new CreateBindGroup.
//
// The key is raw handle pointers. A cached group holds references to its layout and every bound object, so
// none of those addresses can be reused by a new object while the entry exists: a key match always means
// the very same objects. Entries pin destroyed resources, so they are dropped when a resource they depend on
// (`add_dep`: the buffers and textures behind the entries) is retired, and unreferenced entries beyond the
// capacity are evicted least recently used first. Each stream id holds one reference on its entry until it
// is destroyed, evicted or created again.
//
// `Handle` is any handle type with Get() and a bool conversion (wgpu::BindGroup; a fake in the tests).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec {

struct BgDedupEntry {
    uint32_t binding = 0;
    const void* buffer = nullptr;
    uint64_t offset = 0, size = 0;
    const void* sampler = nullptr;
    const void* view = nullptr;
};

template <class Handle>
class BindGroupDedup {
public:
    struct Stats {
        uint64_t hits = 0;        // ids given a cached group
        uint64_t inserts = 0;     // created groups entered into the cache
        uint64_t collisions = 0;  // a created group not cached: its hash slot holds a referenced other key
        uint64_t evicted = 0;     // unreferenced entries dropped for the capacity
        uint64_t purged = 0;      // entries dropped because a resource they bind was retired
    };

    explicit BindGroupDedup(size_t capacity = 32768) : cap_(capacity) {}
    bool enabled() const { return cap_ != 0; }
    size_t capacity() const { return cap_; }
    size_t size() const { return slots_.size(); }
    size_t tracked_ids() const { return ids_.size(); }
    const Stats& stats() const { return stats_; }

    // Builds the key of the group being created (scratch kept across calls: no allocation once warm).
    void begin(const void* layout, size_t entry_count) {
        key_.clear();
        deps_.clear();
        key_.push_back(reinterpret_cast<uintptr_t>(layout));
        key_.push_back(entry_count);
    }
    void add(const BgDedupEntry& e) {
        key_.push_back(e.binding);
        key_.push_back(reinterpret_cast<uintptr_t>(e.buffer));
        key_.push_back(e.offset);
        key_.push_back(e.size);
        key_.push_back(reinterpret_cast<uintptr_t>(e.sampler));
        key_.push_back(reinterpret_cast<uintptr_t>(e.view));
    }
    // A destroyable resource the group binds (directly or through a view / twin): retiring it drops the entry.
    void add_dep(const void* resource) {
        if (resource && std::find(deps_.begin(), deps_.end(), resource) == deps_.end()) deps_.push_back(resource);
    }

    // The cached group of the current key (null: none). On a hit `id` holds a reference on it; the caller
    // has released whatever `id` held before.
    Handle find(uint32_t id, uint64_t now) {
        auto it = slots_.find(hash());
        if (it == slots_.end() || it->second.dead || it->second.key != key_) return Handle{};
        Slot& s = it->second;
        ++s.refs;
        s.last_use = now;
        ids_[id] = it->first;
        ++stats_.hits;
        return s.group;
    }

    // Enters the group just created for the current key; `id` holds a reference on it. `on_drop(handle)` gets
    // an unreferenced entry this replaces. False: not cached (null group, or a referenced entry of another key
    // holds the hash slot).
    template <class OnDrop>
    bool insert(uint32_t id, const Handle& group, uint64_t now, OnDrop on_drop) {
        if (!group) return false;
        const uint64_t h = hash();
        auto it = slots_.find(h);
        if (it != slots_.end()) {
            if (it->second.refs != 0) {
                ++stats_.collisions;
                return false;
            }
            on_drop(it->second.group);
            slots_.erase(it);
        }
        Slot& s = slots_[h];
        s.key = key_;
        s.deps = deps_;
        s.group = group;
        s.refs = 1;
        s.last_use = now;
        ids_[id] = h;
        ++stats_.inserts;
        return true;
    }

    // Drops `id`'s reference. True: the id's group is the cache's (the caller leaves its per-handle records
    // to the cache, which hands the handle to `on_drop` when the entry goes). An entry already marked dead
    // goes with its last reference.
    template <class OnDrop>
    bool release(uint32_t id, OnDrop on_drop) {
        auto iit = ids_.find(id);
        if (iit == ids_.end()) return false;
        const uint64_t h = iit->second;
        ids_.erase(iit);
        auto it = slots_.find(h);
        if (it == slots_.end()) return false;
        Slot& s = it->second;
        if (s.refs) --s.refs;
        if (s.dead && s.refs == 0) {
            on_drop(s.group);
            slots_.erase(it);
        }
        return true;
    }

    // `id`'s creation failed validation (an invalid group must not be handed to another id): its entry gets
    // no further hits and goes with its last reference.
    void invalidate(uint32_t id) {
        auto iit = ids_.find(id);
        if (iit == ids_.end()) return;
        auto it = slots_.find(iit->second);
        if (it != slots_.end()) it->second.dead = true;
    }

    // Drops the entries binding a resource `dead(ptr)` says is retired; a referenced one is only marked (no
    // further hits) and goes with its last reference. Returns the number of entries dropped or marked.
    template <class Dead, class OnDrop>
    size_t purge(Dead dead, OnDrop on_drop) {
        size_t n = 0;
        for (auto it = slots_.begin(); it != slots_.end();) {
            Slot& s = it->second;
            bool d = s.dead;
            if (!d)
                for (const void* r : s.deps)
                    if (dead(r)) {
                        d = true;
                        break;
                    }
            if (!d || s.dead) {
                ++it;
                continue;
            }
            ++n;
            ++stats_.purged;
            if (s.refs == 0) {
                on_drop(s.group);
                it = slots_.erase(it);
            } else {
                s.dead = true;
                ++it;
            }
        }
        return n;
    }

    // Over the capacity: evicts unreferenced entries, least recently used first, down to 3/4 of it.
    template <class OnDrop>
    size_t trim(OnDrop on_drop) {
        if (cap_ == 0 || slots_.size() <= cap_) return 0;
        const size_t target = cap_ - cap_ / 4;
        std::vector<std::pair<uint64_t, uint64_t>> cand;  // (last_use, hash)
        for (const auto& [h, s] : slots_)
            if (s.refs == 0) cand.push_back({s.last_use, h});
        const size_t want = std::min(slots_.size() - target, cand.size());
        if (want < cand.size()) std::nth_element(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(want), cand.end());
        for (size_t i = 0; i < want; ++i) {
            auto it = slots_.find(cand[i].second);
            on_drop(it->second.group);
            slots_.erase(it);
        }
        stats_.evicted += want;
        return want;
    }

    void clear() {
        slots_.clear();
        ids_.clear();
    }

private:
    struct Slot {
        std::vector<uint64_t> key;
        std::vector<const void*> deps;
        Handle group;
        uint32_t refs = 0;
        uint64_t last_use = 0;
        bool dead = false;
    };

    uint64_t hash() const {
        uint64_t h = 0x9e3779b97f4a7c15ull ^ key_.size();
        for (uint64_t w : key_) {
            uint64_t z = w + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            h ^= z ^ (z >> 31);
        }
        return h;
    }

    size_t cap_;
    std::unordered_map<uint64_t, Slot> slots_;
    std::unordered_map<uint32_t, uint64_t> ids_;  // stream id -> its entry's hash
    std::vector<uint64_t> key_;
    std::vector<const void*> deps_;
    Stats stats_;
};

}  // namespace playgta6::gpu::native_exec

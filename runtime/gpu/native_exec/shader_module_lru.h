// Native executor: bounded LRU tracker for live pack-backed Dawn ShaderModule handles.
// Dawn retains the full parsed tint::Program AST (~10-30 MiB for large compute shaders) for the
// entire lifetime of every wgpu::ShaderModule. Bounding live pack-backed modules and releasing
// cold handles after pipelines have been created keeps exec_shader host RAM bounded while
// preserving all cached WGSL reflection/scan metadata on ShaderEntry for cheap re-materialization.
// Pure C++20, zero Dawn/WebGPU headers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>

namespace playgta6::gpu::native_exec {

inline constexpr size_t kMaxLivePackShaderModules = 32;

class ShaderModuleLru {
public:
    // Marks `id` as most-recently-used. O(1); zero allocations on hit.
    void touch(uint32_t id) {
        auto it = index_.find(id);
        if (it != index_.end()) {
            order_.splice(order_.begin(), order_, it->second);
            return;
        }
        order_.push_front(id);
        index_.emplace(id, order_.begin());
    }

    // Removes `id` from tracking if present. O(1).
    bool erase(uint32_t id) {
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        order_.erase(it->second);
        index_.erase(it);
        return true;
    }

    bool contains(uint32_t id) const { return index_.find(id) != index_.end(); }

    void clear() {
        index_.clear();
        order_.clear();
    }

    size_t size() const { return order_.size(); }
    bool empty() const { return order_.empty(); }

    // Evicts oldest entries until size() <= max_live or no evictable entries remain.
    // Entries for which `can_evict(id)` returns false (e.g. pinned by a deferred pipeline)
    // are skipped without stopping the scan so older evictable entries are still reclaimed.
    // Removes each evicted id from the LRU before calling `on_evict(id)`.
    template <class Pred, class Fn>
    size_t evict_oldest(size_t max_live, Pred&& can_evict, Fn&& on_evict) {
        if (order_.size() <= max_live) return 0;
        size_t evicted = 0;
        auto it = order_.end();
        while (order_.size() > max_live && it != order_.begin()) {
            --it;
            const uint32_t id = *it;
            if (!can_evict(id)) continue;
            index_.erase(id);
            it = order_.erase(it);
            ++evicted;
            on_evict(id);
        }
        return evicted;
    }

private:
    // Front = most-recently-used, back = least-recently-used.
    std::list<uint32_t> order_;
    std::unordered_map<uint32_t, std::list<uint32_t>::iterator> index_;
};

}  // namespace playgta6::gpu::native_exec

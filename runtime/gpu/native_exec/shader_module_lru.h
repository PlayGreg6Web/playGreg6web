// Native executor: bounded LRU tracker for live pack-backed Dawn ShaderModule handles.
// Dawn retains the full parsed tint::Program AST (~10-30 MiB for large compute shaders) for the
// entire lifetime of every wgpu::ShaderModule. Bounding live pack-backed modules and releasing
// cold handles after pipelines have been created keeps exec_shader host RAM bounded while
// preserving all cached WGSL reflection/scan metadata on ShaderEntry for cheap re-materialization.
// The count cap alone does not bound the bytes: Tint keeps ~65x the WGSL's size per live module (#2419,
// bench_dawn_pipeline_mem), so 32 multi-MB shaders are GiBs. Each entry therefore carries its WGSL size and
// evict_oldest() can also hold the sum of the live sizes under a budget.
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
    // Marks `id` as most-recently-used. O(1); zero allocations on hit. `weight` (the WGSL bytes of the module,
    // 0 = unknown) replaces the entry's weight when nonzero.
    void touch(uint32_t id, uint64_t weight = 0) {
        auto it = index_.find(id);
        if (it != index_.end()) {
            order_.splice(order_.begin(), order_, it->second.pos);
            if (weight != 0) {
                total_weight_ = total_weight_ - it->second.weight + weight;
                it->second.weight = weight;
            }
            return;
        }
        order_.push_front(id);
        index_.emplace(id, Slot{order_.begin(), weight});
        total_weight_ += weight;
    }

    // Removes `id` from tracking if present. O(1).
    bool erase(uint32_t id) {
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        total_weight_ -= it->second.weight;
        order_.erase(it->second.pos);
        index_.erase(it);
        return true;
    }

    bool contains(uint32_t id) const { return index_.find(id) != index_.end(); }

    void clear() {
        index_.clear();
        order_.clear();
        total_weight_ = 0;
    }

    // Sum of the live entries' weights.
    uint64_t total_weight() const { return total_weight_; }

    size_t size() const { return order_.size(); }
    bool empty() const { return order_.empty(); }

    // Evicts oldest entries until size() <= max_live (and, with a nonzero `max_weight`, until the live weight is
    // <= max_weight, always keeping the most recently used entry) or no evictable entries remain.
    // Entries for which `can_evict(id)` returns false (e.g. pinned by a deferred pipeline)
    // are skipped without stopping the scan so older evictable entries are still reclaimed.
    // Removes each evicted id from the LRU before calling `on_evict(id)`.
    template <class Pred, class Fn>
    size_t evict_oldest(size_t max_live, Pred&& can_evict, Fn&& on_evict, uint64_t max_weight = 0) {
        auto over = [&] { return order_.size() > max_live || (max_weight != 0 && total_weight_ > max_weight && order_.size() > 1); };
        if (!over()) return 0;
        size_t evicted = 0;
        auto it = order_.end();
        while (over() && it != order_.begin()) {
            --it;
            const uint32_t id = *it;
            if (!can_evict(id)) continue;
            auto slot = index_.find(id);
            total_weight_ -= slot->second.weight;
            index_.erase(slot);
            it = order_.erase(it);
            ++evicted;
            on_evict(id);
        }
        return evicted;
    }

private:
    struct Slot {
        std::list<uint32_t>::iterator pos;
        uint64_t weight = 0;
    };
    // Front = most-recently-used, back = least-recently-used.
    std::list<uint32_t> order_;
    std::unordered_map<uint32_t, Slot> index_;
    uint64_t total_weight_ = 0;
};

}  // namespace playgta6::gpu::native_exec

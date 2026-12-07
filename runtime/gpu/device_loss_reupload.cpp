// Device-loss re-upload of the buffers the worker's replay returns zeroed (gpu/device_loss_reupload.h).

#include "gpu/device_loss_reupload.h"

#include "gpu/d3d12_guest_objects.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/device_generation.h"
#include "os/guest_window.h"

#include <cstdio>
#include <unordered_map>

namespace playgta6::gpu::d3d12_guest {

using device_loss_reupload::Family;
using device_loss_reupload::Item;
using device_loss_reupload::lost_by_replay;

uint64_t Resource::forget_shadow_after_device_loss() {
    if (cpu_va_ == 0 || shadow_size_ == 0) {
        return 0;
    }
    for (auto& chunk : shadow_chunks_) {
        chunk.reset();
    }
    device_->note_shadow_bytes(0, -static_cast<int64_t>(shadow_resident_));
    shadow_resident_ = 0;
    // A full comparison next (as for a new buffer): no write tracking or window marks vouch for any page.
    write_tracked_ = false;
    tracked_host_ = 0;
    window_marked_ = false;
    return shadow_size_;
}

device_loss_reupload::Stats Device::device_loss_reupload_stats() {
    std::lock_guard<std::mutex> lock(flush_mutex_);
    return reupload_.stats;
}

void Device::set_device_loss_reupload_budget(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(flush_mutex_);
    reupload_.budget_bytes = bytes;
}

// Under flush_mutex_, before the flush takes the write marks.
void Device::reupload_after_device_loss() {
    device_generation::poll();  // flush_cpu_buffers runs before submit_parts' poll
    const uint32_t generation = device_generation::current();
    if (generation != reupload_.seen_generation) {
        reupload_.seen_generation = generation;
        reupload_.queue.restart();
        auto& stats = reupload_.stats;
        ++stats.recoveries;
        uint64_t cpu_backed_large = 0;
        const auto queue = [&](const Item& item) {
            reupload_.queue.push(item);
            ++stats.queued;
            stats.queued_bytes += item.bytes;
        };
        {
            std::lock_guard<std::mutex> lock(tracked_mutex_);
            for (const Resource* r : tracked_) {
                // The host buffer's size (Resource::initialize: 4-byte aligned) decides what the replay restores.
                if (lost_by_replay((r->shadow_bytes() + 3) & ~uint64_t{3})) {
                    ++cpu_backed_large;
                    queue({Family::Buffer, r->id(), 0, false, r->shadow_bytes()});
                }
            }
        }
        {
            // Shared homes live in 4 MiB chunks; a dedicated home is a buffer of its slot capacity.
            std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
            for (const auto& [key, r] : storage_relocations_) {
                if (!r.dedicated || lost_by_replay(r.slot_capacity)) {
                    queue({Family::Storage, key.va, key.size, key.dedicated, r.size});
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
            for (const auto& [key, r] : ia_relocations_) {
                if (lost_by_replay(r.buffer_bytes)) {
                    queue({Family::Ia, key.first, key.second, false, r.buffer_bytes});
                }
            }
        }
        const uint64_t large = large_buffers_.load(std::memory_order_relaxed);
        stats.gpu_only_lost = large > cpu_backed_large ? large - cpu_backed_large : 0;
        if (stats.gpu_only_lost != 0 && !reupload_.warned_gpu_only) {
            reupload_.warned_gpu_only = true;
            std::fprintf(stderr,
                         "[gpu] device recovery %u: %llu buffer(s) over %llu bytes have no CPU source (GPU-written) "
                         "and stay zeroed until the title rewrites them; %zu CPU-backed buffer(s) / range(s) re-upload\n",
                         generation, static_cast<unsigned long long>(stats.gpu_only_lost),
                         static_cast<unsigned long long>(device_loss_reupload::kReplayRestoredMaxBytes),
                         reupload_.queue.pending());
        }
    }
    if (reupload_.queue.empty()) {
        return;
    }
    reupload_.queue.take(reupload_.budget_bytes, &reupload_.batch);
    auto& stats = reupload_.stats;
    ++stats.flushes_with_reset;
    const auto reset = [&](uint64_t bytes) {
        ++stats.reset;
        stats.reset_bytes += bytes;
    };
    {
        std::lock_guard<std::mutex> lock(tracked_mutex_);
        std::unordered_map<uint64_t, Resource*> by_id;
        for (const Item& item : reupload_.batch) {
            if (item.family == Family::Buffer && by_id.empty()) {
                for (Resource* r : tracked_) {
                    by_id.emplace(r->id(), r);
                }
            }
            if (item.family != Family::Buffer) {
                continue;
            }
            const auto it = by_id.find(item.key);
            if (it == by_id.end()) {
                continue;  // released since the recovery
            }
            Resource* r = it->second;
            reset(r->forget_shadow_after_device_loss());
            // Visited by this flush whatever index it uses (as a new buffer).
            r->flush_primed = false;
            tracked_unprimed_.insert(r);
            tracked_slot_tracker_.mark_unindexed(r);
            r->set_slot_indexed(false);
        }
    }
    {
        std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
        for (const Item& item : reupload_.batch) {
            if (item.family != Family::Storage) {
                continue;
            }
            const auto it = storage_relocations_.find({item.key, item.size, item.dedicated});
            if (it == storage_relocations_.end()) {
                continue;
            }
            RelocatedStorage& r = it->second;
            // As a home never uploaded: hashed and written whole by this flush.
            r.ever_uploaded = false;
            r.hash_next_flush = true;
            r.last_hash = 0;
            r.block_hashes.clear();
            r.write_primed = false;
            r.index_primed = false;
            storage_unprimed_.insert(&r);
            storage_slot_tracker_.mark_unindexed(&r);
            reset(r.size);
        }
    }
    {
        std::lock_guard<std::mutex> lock(ia_relocation_mutex_);
        for (const Item& item : reupload_.batch) {
            if (item.family != Family::Ia) {
                continue;
            }
            const auto it = ia_relocations_.find({item.key, item.size});
            if (it == ia_relocations_.end()) {
                continue;
            }
            RelocatedIa& r = it->second;
            r.last_hash = 0;
            r.write_primed = false;
            r.index_primed = false;
            ia_unprimed_.insert(&r);
            ia_slot_tracker_.mark_unindexed(&r);
            // An IA range whose window slots are unmarked is not hashed (it was uploaded when created).
            os::guest_window::mark_written(cpu_address_for_gpu(r.va), static_cast<size_t>(r.size));
            reset(r.buffer_bytes);
        }
    }
}

}  // namespace playgta6::gpu::d3d12_guest

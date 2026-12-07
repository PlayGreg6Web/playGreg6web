// Dynamic descriptor heap view, bridge side (docs/DYNAMIC_DESCRIPTOR_ABI.md R2-R4, #2419): the
// device-wide buffers behind a `dyn_heap` stage's group-3 bindings 24-26 and their upkeep.
//
//   24 pg6_dyn_meta   header | the bound CBV_SRV_UAV heap's descriptor words | VA -> arena ranges
//   25 pg6_dyn_arena  the buffer resources the heap's buffer descriptors name (dyn_heap::Arena)
//   26 pg6_dyn_ctx    32 zero bytes: every base a stage names is the heap start (see below)
//
// Off by default (boot option `dynamic_descriptors`). Off, or with no readable heap, a dyn_heap
// stage still gets the three bindings: an empty meta (0 slots, 0 ranges) reads as 0 everywhere,
// the same as the zero dummies the unresolved bindings had before.
//
// On, before each dyn_heap dispatch (prepare):
//   * the heap words are re-read when the heap or its generation changed (at most once per command
//     list) and written into the meta in changed runs; the scan also lists the buffers the heap
//     names (dyn_heap::collect_heap_buffers) as the arena candidates;
//   * the arena makes the candidates resident; a resident resource is copied again when its content
//     version changed. The version is the later of the command list's serial (CPU uploads land
//     before a list runs, so every list re-copies once) and the serial of the last compute dispatch
//     that bound the resource writable (note_gpu_write), so GPU-written inputs are seen;
//   * the copies are returned to the caller, which encodes them in the command stream (the ro_pack
//     compute copy pipeline) before the dispatch. The meta header and ranges are queue writes.
// After a worker device recovery (gpu/device_generation.h) the replay recreates the three buffers
// under their ids but not what was written into them (the arena is GPU-copied): the next prepare
// empties the arena and rewrites the meta (heap rescan, every word, header and ranges).
// Limits of the prototype: meta writes are queue-ordered (a later residency change in the same
// submission is visible to earlier dispatches; no eviction happens while the candidates fit the
// arena), render-pass storage writes do not bump versions, and a base that is a descriptor table
// rather than the heap start reads from slot 0 (counted as `table_bases`).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/dyn_heap_arena.h"

namespace playgta6::gpu::d3d12_state {
class DescriptorHeap;
class DescriptorSlotSource;
}  // namespace playgta6::gpu::d3d12_state

namespace playgta6::gpu::dyn_heap {

struct Options {
    bool enabled = false;
    uint64_t arena_bytes = 256ull << 20;
};
// Boot option `dynamic_descriptors` (and `dynamic_descriptors_mb`), process-wide.
void configure(const Options& options);
Options options();
bool enabled();

inline constexpr uint32_t kMaxRanges = 16384;
inline constexpr uint32_t kWriteChunkBytes = 64u << 10;

struct Bindings {
    uint32_t meta = 0;
    uint32_t arena = 0;
    uint32_t ctx = 0;
    uint64_t meta_bytes = 0;
    uint64_t arena_bytes = 0;
    bool valid() const noexcept { return meta != 0 && arena != 0 && ctx != 0; }
};

struct DeviceHooks {
    std::function<uint32_t()> allocate_id;
    // Records a device-global object's creation (StateBridgeDevice::emit_device_object).
    std::function<void(uint32_t id, CommandEncoder& encoder, const std::function<void(CommandEncoder&)>& emit)>
        emit_device_object;
    std::function<void(uint32_t id)> destroy;
    // The buffer resource holding GPU address `va` (id, base VA, bytes); false when none.
    std::function<bool(uint64_t va, Resource* out)> lookup;
};

struct Counters {
    uint64_t dispatches = 0, dispatches_off = 0, no_heap = 0, unreadable_heap = 0;
    uint64_t heap_scans = 0, heap_slots = 0, heap_buffers = 0, heap_unmapped = 0, candidates = 0;
    uint64_t meta_writes = 0, meta_write_bytes = 0, meta_grows = 0, ranges_truncated = 0;
    uint64_t gpu_writes_noted = 0, table_bases = 0, device_recoveries = 0;
};

class DeviceState {
public:
    explicit DeviceState(DeviceHooks hooks);
    ~DeviceState();
    DeviceState(const DeviceState&) = delete;
    DeviceState& operator=(const DeviceState&) = delete;

    // Monotonic serial shared by command lists and GPU writes (never 0).
    uint64_t next_serial();
    // Buffers for one dyn_heap dispatch of a list with serial `list_serial`; `copies` receives the
    // arena refreshes to encode before it. `heap` / `source`: the bound CBV_SRV_UAV heap and the
    // descriptor-memory reader (null: empty view).
    Bindings prepare(const d3d12_state::DescriptorHeap* heap, const d3d12_state::DescriptorSlotSource* source,
                     uint64_t list_serial, bool table_base, CommandEncoder& encoder, std::vector<CopyOp>* copies);
    // A compute dispatch bound `resource_id` writable (its arena copy is stale from now on).
    void note_gpu_write(uint32_t resource_id);
    // Resources destroyed or re-placed: dropped from the arena and the candidates.
    void forget(std::span<const uint32_t> resource_ids);
    std::string report_json() const;

private:
    void ensure_buffers_locked(uint64_t meta_bytes_needed, CommandEncoder& encoder);
    void write_meta_locked(uint64_t byte_offset, const uint32_t* words, size_t count, CommandEncoder& encoder);
    void scan_heap_locked(const d3d12_state::DescriptorHeap* heap, const d3d12_state::DescriptorSlotSource* source,
                          CommandEncoder& encoder);
    void write_header_and_ranges_locked(CommandEncoder& encoder);
    void note_device_generation_locked();

    DeviceHooks hooks_;
    mutable std::mutex mutex_;
    Arena arena_;
    Bindings buffers_{};
    uint64_t serial_ = 0;
    // Heap view: the heap the words were read from, its generation, the list that scanned it.
    const d3d12_state::DescriptorHeap* heap_ = nullptr;
    uint64_t heap_generation_ = 0;
    uint64_t heap_scan_list_ = 0;
    uint32_t heap_slots_ = 0;
    std::vector<uint32_t> words_;       // last heap words written to the meta
    std::vector<uint8_t> snapshot_;     // scratch: the heap's bytes
    std::vector<Resource> candidates_;  // the heap's buffers (versions refreshed per prepare)
    std::vector<uint32_t> meta_scratch_;
    std::unordered_map<uint32_t, uint64_t> write_serial_;
    bool ranges_dirty_ = true;
    uint32_t device_generation_ = 0;  // device_generation::current() the buffers' contents belong to
    Plan plan_{};
    Counters counters_{};
};

// The last device's counters as the boot report's "dyn_heap" block ({"enabled": false} when off).
std::string report_json();

}  // namespace playgta6::gpu::dyn_heap

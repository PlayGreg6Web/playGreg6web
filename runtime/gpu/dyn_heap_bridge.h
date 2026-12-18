// Dynamic descriptor heap view, bridge side (docs/DYNAMIC_DESCRIPTOR_ABI.md R2-R4, #2419): the
// device-wide buffers behind a `dyn_heap` stage's group-3 bindings 24-26 and their upkeep.
//
//   24 pg6_dyn_meta   header | the bound CBV_SRV_UAV heap's descriptor words | VA -> arena ranges
//   25 pg6_dyn_arena  the selected buffer resources the heap's buffer descriptors name (dyn_heap::Arena)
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
//   * selection (at most once per command list, when something changed): only candidates that hold
//     content are made resident, i.e. ones written since boot by a CPU upload (note_cpu_write) or a
//     compute dispatch (note_gpu_write). A buffer nothing wrote reads 0 through the arena or
//     without it, so it costs nothing to leave out. The most recently written come first, a
//     resource above a quarter of the budget is left out, and the selection stops at the budget;
//   * the arena buffer is sized to the selection (a power of two from 4 MiB up to the budget) and
//     replaced by a larger one when the selection outgrows it;
//   * the arena places the selection (at most kMaxPlacementsPerDispatch new resources per
//     dispatch, the rest in later dispatches) and copies a resident resource again only after a
//     compute dispatch wrote it (version = serial of that write). CPU uploads into a resident
//     resource are mirrored into its arena range as queue writes at the upload (note_cpu_write),
//     so nothing is copied per command list;
//   * the copies are returned to the caller, which pins their sources, drops the ones whose
//     resource went away meanwhile (confirm_copies) and encodes the rest in the command stream
//     (the ro_pack compute copy pipeline) before the dispatch. The meta header and ranges are queue
//     writes.
// A replaced meta or arena buffer is retired through DeviceHooks::retire: the bridge drops the
// group-3 bind groups over it and destroys both only once no unexecuted command list records them.
// After a worker device recovery (gpu/device_generation.h) the replay recreates the three buffers
// under their ids but not what was written into them (the arena is GPU-copied): the next prepare
// empties the arena, marks the current selection dirty to re-copy and rewrites the meta (heap
// rescan, every word, header and ranges).
// Limits of the prototype: meta writes are queue-ordered (a later residency change in the same
// submission is visible to earlier dispatches; no eviction happens while the selection fits the
// arena), render-pass storage writes are not seen (such a buffer is neither selected for that
// nor re-copied), and a base that is a descriptor table rather than the heap start reads from
// slot 0 (counted as `table_bases`).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/dyn_heap_arena.h"

namespace playgta6::gpu::d3d12_state {
class DescriptorHeap;
class DescriptorSlotSource;
}  // namespace playgta6::gpu::d3d12_state

namespace playgta6::gpu::dyn_heap {

inline constexpr uint64_t kDefaultArenaBytes = 384ull << 20;

struct Options {
    bool enabled = false;
    // Browser-parity default budget (384 MiB fits inside a single <= 512 MiB WebGPU arena 0;
    // arenas 1..3 stay 256 B unless raised via dynamic_descriptors_mb / PG6_DYN_HEAP_ARENA_MB).
    uint64_t arena_bytes = kDefaultArenaBytes;
};
// Boot option `dynamic_descriptors` (and `dynamic_descriptors_mb`), process-wide.
void configure(const Options& options);
Options options();
bool enabled();

inline constexpr uint32_t kMaxRanges = 32768;
inline constexpr uint32_t kWriteChunkBytes = 64u << 10;
inline constexpr uint64_t kGuestSmallHashChunkBytes = 4u << 10;
inline constexpr uint64_t kGuestSmallSpanBytes = 64u << 10;
inline constexpr uint64_t kMaxGuestRefreshScanBytesPerList = 8ull << 20;
inline constexpr uint64_t kMinArenaBytes = 4ull << 20;
// Consecutive under-utilized selections (want <= capacity / 2) before shrinking the arena on idle.
inline constexpr uint32_t kArenaShrinkIdleSelections = 8;
inline constexpr uint32_t kMaxPlacementsPerDispatch = 64;
inline constexpr uint64_t kMaxPlacementBytesPerDispatch = 32ull << 20;
inline constexpr uint32_t kMaxPlacementsPerDispatchDma = 512;
inline constexpr uint64_t kMaxPlacementBytesPerDispatchDma = 256ull << 20;

struct Bindings {
    uint32_t meta = 0;
    uint32_t arena = 0;
    uint32_t ctx = 0;
    uint32_t arena1 = 0;
    uint32_t arena2 = 0;
    uint32_t arena3 = 0;
    uint64_t meta_bytes = 0;
    uint64_t arena_bytes = 0;
    uint64_t arena1_bytes = 0;
    uint64_t arena2_bytes = 0;
    uint64_t arena3_bytes = 0;
    uint32_t arena_id(uint32_t idx) const noexcept {
        switch (idx) {
            case 0u: return arena;
            case 1u: return arena1;
            case 2u: return arena2;
            case 3u: return arena3;
            default: return 0u;
        }
    }
    bool valid() const noexcept { return meta != 0 && arena != 0 && ctx != 0; }
};

struct DeviceHooks {
    std::function<uint32_t()> allocate_id;
    // Records a device-global object's creation (StateBridgeDevice::emit_device_object).
    std::function<void(uint32_t id, CommandEncoder& encoder, const std::function<void(CommandEncoder&)>& emit)>
        emit_device_object;
    // A meta or arena buffer was replaced: drop the bind groups over it, destroy it once no
    // unexecuted command list records it (StateBridgeDevice::retire_dyn_heap_buffer).
    std::function<void(uint32_t id)> retire;
    // The buffer resource holding GPU address `va` (id, base VA, bytes); false when none.
    std::function<bool(uint64_t va, Resource* out)> lookup;
    // Optional guest GPU-VA memory reader (Xbox UMA / raw-VA allocations & unwritten buffer probes).
    std::function<bool(uint64_t va, void* dst, size_t bytes)> read_guest;
};

struct Counters {
    uint64_t dispatches = 0, dispatches_off = 0, no_heap = 0, unreadable_heap = 0;
    uint64_t heap_scans = 0, heap_slots = 0, heap_buffers = 0, heap_unmapped = 0, candidates = 0;
    uint64_t meta_writes = 0, meta_write_bytes = 0, meta_grows = 0, ranges_truncated = 0;
    uint64_t gpu_writes_noted = 0, cpu_writes_noted = 0, table_bases = 0, device_recoveries = 0;
    // Selection (the last one, and how often it ran) and arena sizing.
    uint64_t selections = 0, selected = 0, selected_bytes = 0, unwritten = 0, oversized = 0, over_budget = 0;
    uint64_t over_budget_bytes = 0, over_budget_small = 0;
    uint64_t arena_grows = 0, arena_shrinks = 0, tail_defrags = 0, full_resets = 0;
    // CPU uploads mirrored into the arena, copies dropped because their resource went away.
    uint64_t mirror_writes = 0, mirror_bytes = 0, copies_dropped = 0;
    // Raw-VA (heap_unmapped) descriptors and unwritten ID3D12Resource guest-RAM recovery.
    uint64_t raw_va_candidates = 0, raw_va_bytes = 0, raw_va_unreadable = 0;
    uint64_t raw_va_selected = 0, raw_va_selected_bytes = 0;
    uint64_t raw_va_uploads = 0, raw_va_upload_bytes = 0;
    uint64_t raw_va_refreshes = 0, raw_va_refresh_bytes = 0;
    uint64_t unwritten_nonzero_guest = 0, unwritten_nonzero_bytes = 0;
};

class DeviceState {
public:
    explicit DeviceState(DeviceHooks hooks);
    ~DeviceState();
    DeviceState(const DeviceState&) = delete;
    DeviceState& operator=(const DeviceState&) = delete;

    // Monotonic serial shared by command lists and writes (never 0).
    uint64_t next_serial();
    // Buffers for one dyn_heap dispatch of a list with serial `list_serial`; `copies` receives the
    // arena refreshes to encode before it. `heap` / `source`: the bound CBV_SRV_UAV heap and the
    // descriptor-memory reader (null: empty view).
    Bindings prepare(const d3d12_state::DescriptorHeap* heap, const d3d12_state::DescriptorSlotSource* source,
                     uint64_t list_serial, bool table_base, CommandEncoder& encoder, std::vector<CopyOp>* copies);
    // Called after the caller pinned the copies' sources in its list: drops the copies whose resource
    // was forgotten (released) since prepare, so no copy reads a buffer that may be destroyed.
    void confirm_copies(std::vector<CopyOp>* copies);
    // A compute dispatch bound `resource_id` writable (its arena copy is stale from now on).
    void note_gpu_write(uint32_t resource_id);
    // A compute dispatch / GPU pass wrote `[offset, offset + bytes)` of `resource_id`: narrows the
    // arena refresh copy to the dirtied subrange(s) when resident (full resource when bytes == 0 or UINT64_MAX).
    void note_gpu_write_range(uint32_t resource_id, uint64_t offset, uint64_t bytes);
    // CPU bytes uploaded into `resource_id` at `offset` (a queue write in `encoder`): marks the
    // resource as holding content and writes the same bytes into its arena range when resident.
    void note_cpu_write(uint32_t resource_id, uint64_t offset, const void* data, uint64_t bytes,
                        CommandEncoder& encoder);
    // Resources destroyed or re-placed: dropped from the arena, the candidates and the write log.
    void forget(std::span<const uint32_t> resource_ids);
    std::string report_json() const;

private:
    void ensure_buffers_locked(uint64_t meta_bytes_needed, CommandEncoder& encoder);
    void write_meta_locked(uint64_t byte_offset, const uint32_t* words, size_t count, CommandEncoder& encoder);
    void scan_heap_locked(const d3d12_state::DescriptorHeap* heap, const d3d12_state::DescriptorSlotSource* source,
                          CommandEncoder& encoder);
    void select_locked(CommandEncoder& encoder);
    void write_header_and_ranges_locked(CommandEncoder& encoder);
    void note_device_generation_locked();
    void drain_cpu_writes_locked();  // note_cpu_write's queue -> last_write_
    void sync_mirror_locked();       // arena residency -> the mirror's copy of it
    uint64_t trim_readable_guest_span_locked(uint64_t va, uint64_t bytes) const;
    bool probe_guest_nonzero_locked(uint64_t va, uint64_t bytes) const;
    void upload_guest_backed_copy_locked(const CopyOp& c, CommandEncoder& encoder);
    void refresh_guest_backed_locked(uint64_t list_serial, CommandEncoder& encoder);
    void read_guest_chunk_locked(uint64_t va, uint64_t valid_bytes, uint64_t off, uint64_t len, uint8_t* dst) const;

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
    std::vector<uint32_t> words_;              // last heap words written to the meta
    std::vector<uint32_t> fresh_words_;        // scratch: current heap words during scan
    std::vector<uint8_t> snapshot_;            // scratch: the heap's bytes
    std::vector<Resource> candidates_;         // the heap's buffers
    std::unordered_set<uint32_t> candidate_ids_;
    std::vector<Resource> wanted_;             // the selection (versions refreshed per plan)
    std::vector<uint32_t> ranges_scratch_;     // scratch: packed range table dwords
    std::vector<uint32_t> last_ranges_words_;  // last range table dwords written to the meta
    uint32_t last_ranges_dw_ = 0;
    uint32_t last_header_[kHeaderDwords] = {};
    bool last_header_valid_ = false;
    std::unordered_map<uint32_t, uint64_t> last_write_;   // resource -> serial of its last write (CPU or GPU)
    std::unordered_map<uint32_t, uint64_t> gpu_write_;    // resource -> serial of its last compute write
    std::unordered_map<uint32_t, DirtyRangeSet> gpu_dirty_;  // resident resource -> dirty GPU subranges
    bool ranges_dirty_ = true;
    uint32_t device_generation_ = 0;  // device_generation::current() the buffers' contents belong to
    bool selection_dirty_ = true;     // candidates or the written set changed since the last selection
    bool defragged_for_selection_ = false;
    bool selection_plan_pending_ = false;  // full Arena::plan needed (new selection / deferred / recovery)
    bool plan_dirty_ = false;         // the arena has work: new selection, deferred placements, stale copies
    uint64_t selection_list_ = 0;
    uint64_t last_selection_serial_ = 0;
    uint32_t shrink_idle_selections_ = 0;
    Plan plan_{};
    Counters counters_{};
    std::vector<uint64_t> selected_top_bytes_;
    std::vector<uint64_t> over_budget_top_bytes_;
    std::vector<uint64_t> unwritten_top_bytes_;
    std::vector<uint64_t> raw_va_top_bytes_;
    std::vector<RawSpan> raw_spans_scratch_;
    std::vector<uint8_t> raw_upload_scratch_;
    uint32_t next_raw_id_ = 1;
    std::unordered_map<uint64_t, uint32_t> raw_id_by_va_;
    std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> guest_span_by_id_;
    std::unordered_set<uint32_t> guest_backed_ids_;
    std::unordered_map<uint32_t, std::vector<uint64_t>> guest_chunk_hashes_;
    std::unordered_map<uint32_t, uint64_t> guest_uploaded_list_;
    std::unordered_set<uint32_t> guest_hot_ids_;
    uint64_t guest_refresh_list_ = 0;
    size_t guest_refresh_large_cursor_ = 0;
    std::unordered_set<uint32_t> probed_unwritten_;
    // note_cpu_write's state, under the leaf mirror_mutex_ (taken inside mutex_, never around it):
    // where each resident resource lives in the arena, and the resources written since the last drain.
    struct MirrorRange {
        uint64_t arena_offset = 0, bytes = 0;
        uint32_t arena_index = 0;
    };
    mutable std::mutex mirror_mutex_;
    uint32_t mirror_arenas_[kArenaCount] = {};
    std::unordered_map<uint32_t, MirrorRange> mirror_resident_;
    std::vector<uint32_t> pending_writes_;
    std::unordered_set<uint32_t> pending_written_;
    Counters mirror_counts_{};  // cpu_writes_noted, mirror_writes, mirror_bytes
};

// The last device's counters as the boot report's "dyn_heap" block ({"enabled": false} when off).
std::string report_json();

}  // namespace playgta6::gpu::dyn_heap

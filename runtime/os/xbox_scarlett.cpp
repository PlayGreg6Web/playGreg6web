#include "os/xbox_scarlett.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "os/dstorage_pipeline.h"
#include "os/guest_heap.h"
#include "os/guest_window.h"
#include "os/host_alloc_tags.h"
#include "os/reader_epochs.h"
#include "os/httpfs_mailbox.h"
#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/surface_blocks.h"
#include "os/xmem_event_ring.h"
#include "os/xmem_lazy_commit.h"
#include "os/xmem_slab_evacuate.h"
#include "os/xmem_slab_reclaim.h"
#include "os/xmem_windows.h"
#include "os/xg_format_metrics.h"
#include "guest/com_bridge.h"

namespace playgta6::os::scarlett {

namespace {

using gdk::E_FAIL_HR;
using gdk::E_INVALIDARG_HR;
using gdk::E_OUTOFMEMORY_HR;
using gdk::E_POINTER_HR;
using gdk::S_OK_HR;

constexpr size_t kMinAlignment = 16;
constexpr size_t kMaxHeapAlignment = 2 * 1024 * 1024;  // 2 MiB
constexpr uint32_t kDefaultStagingBufferSize = 32u * 1024u * 1024u;
constexpr uint32_t kMinStagingBufferSize = 64u * 1024u;
constexpr uint32_t kMaxStagingBufferSize = 256u * 1024u * 1024u;

// Non-zero replaces the retirement-grace clock (xmem_set_retire_clock_for_testing).
std::atomic<uint64_t> g_frozen_clock_us{0};

uint64_t steady_microseconds() {
    const uint64_t frozen = g_frozen_clock_us.load(std::memory_order_relaxed);
    if (frozen != 0) {
        return frozen;
    }
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

// All XMem memory comes from the guest address space (os/guest_heap.h, os/vmem.h): heap blocks and
// physical-page backing from the guest heap (HeapFamily::XMem), XMemVirtualAlloc regions straight
// from the arena. The shims below hand out host pointers (the import bridge translates top-level
// results to guest VAs) and convert back with guest_of() when looking blocks up.
VirtualMemoryArena& xmem_arena() {
    return *win32::get_vmem_arena();
}

uint64_t guest_of(const void* host) {
    return host == nullptr ? 0 : xmem_arena().guest_address(host);
}

void* host_of(uint64_t va) {
    return va == 0 ? nullptr : xmem_arena().translate(va);
}

// O29: the guest VA of a pointer argument as the import thunks translated it. With the
// translated CPU window on, a window VA arrives as the host page backing its slot (or, for an
// unmapped slot, as va + kTrapDelta); both decode to the window VA. A page that also has an arena
// name (a pool-view page mapped into the window) decodes to the window VA: callers that key
// objects by host pointer look the raw pointer up first. Everything else: guest_of().
uint64_t guest_of_arg(const void* host) {
    if (host != nullptr && os::guest_window::enabled()) [[unlikely]] {
        const uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host));
        if (os::guest_window::in_window(h - os::guest_window::kTrapDelta)) {
            return h - os::guest_window::kTrapDelta;
        }
        const uint64_t va = os::guest_window::guest_address(host);
        if (os::guest_window::in_window(va)) {
            return va;
        }
    }
    return guest_of(host);
}

void* aligned_alloc_bytes(size_t size, size_t alignment, bool zero = false) {
    GuestHeap& heap = default_guest_heap();
    const uint64_t va = heap.alloc(size,
                                   std::max(alignment, kMinAlignment),
                                   HeapFamily::XMem,
                                   zero ? kHeapZeroMemory : 0u);
    return heap.to_host(va);
}

void aligned_free_bytes(void* ptr, size_t alignment) {
    (void)alignment;
    if (ptr == nullptr) {
        return;
    }
    GuestHeap& heap = default_guest_heap();
    heap.free(heap.to_guest(ptr));
}

// Win32 PAGE_* value -> arena protection; console modifier bits (PAGE_GUARD, NOCACHE,
// WRITECOMBINE, GPU hints) in bits 8 and up are accepted and ignored.
bool xmem_protect(uint32_t protect, PageProtect& out) {
    switch (protect & 0xFFu) {
        case win32::PAGE_NOACCESS: out = PageProtect::NoAccess; return true;
        case win32::PAGE_READONLY: out = PageProtect::ReadOnly; return true;
        case win32::PAGE_READWRITE:
        case 0x08u: out = PageProtect::ReadWrite; return true;  // PAGE_WRITECOPY
        case win32::PAGE_EXECUTE_READ: out = PageProtect::ExecuteRead; return true;
        case win32::PAGE_EXECUTE_READWRITE:
        case 0x80u: out = PageProtect::ExecuteReadWrite; return true;  // PAGE_EXECUTE_WRITECOPY
        case 0x00u:
            // Only PAGE_GRAPHICS_* bits: the CPU view of a GPU-only mapping.
            if ((protect & 0x800u) != 0) {  // PAGE_GRAPHICS_NOACCESS
                out = PageProtect::NoAccess;
                return true;
            }
            if ((protect & 0x1000u) != 0) {  // PAGE_GRAPHICS_READONLY
                out = PageProtect::ReadOnly;
                return true;
            }
            if ((protect & 0x2000u) != 0) {  // PAGE_GRAPHICS_READWRITE
                out = PageProtect::ReadWrite;
                return true;
            }
            return false;
        default: return false;
    }
}

size_t decode_xmem_alignment(uint64_t attributes) {
    const uint64_t code = (attributes >> kXMemAttrAlignmentShift) & kXMemAttrAlignmentMask;
    if (code == 0) {
        return kMinAlignment;
    }
    if (code <= 20) {
        const size_t requested = size_t{1} << (code + 1u);
        return std::clamp(requested, kMinAlignment, kMaxHeapAlignment);
    }
    return static_cast<size_t>(kXMemPageSize64K);
}

uint64_t decode_physical_page_size(uint32_t flags) {
    if ((flags & kXMemFlagPage2M) != 0 || (flags & kXMemFlagLargePages) != 0) {
        return kXMemPageSize2M;
    }
    if ((flags & kXMemFlagPage4K) != 0) {
        return kXMemPageSize4K;
    }
    return kXMemPageSize64K;
}

uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    if (alignment == 0) {
        return value;
    }
    const uint64_t rem = value % alignment;
    return rem == 0 ? value : (value + (alignment - rem));
}

// ===========================================================================
// 1. xmem.dll internal state
// ===========================================================================

struct HeapAllocation {
    size_t size = 0;
    size_t alignment = kMinAlignment;
    uint64_t attributes = 0;
};

struct PhysicalPage {
    uint64_t handle = 0;
    uint64_t page_size = kXMemPageSize64K;
    uint64_t attributes = 0;
    // Guest heap block holding the page contents while the page has no home; 0 means "all zero,
    // or currently at its home" (see the physical page model below).
    uint64_t store_va = 0;
    // Guest VA where the page's bytes currently live (a real mapping), 0 if none.
    uint64_t home_va = 0;
    uint32_t mapped_slots = 0;  // real and phantom mappings
    // R19: translated-window slots this page is mapped at (they alias the page's bytes).
    std::vector<uint64_t> window_slots;
    // O36: native hosts: the page's shared memory object (one per page once it is mapped into a
    // shared reservation) and the runtime's own view of it. While it exists the page's bytes live
    // there, seen at every shared slot it is mapped at; home_va and store_va are unused.
    void* shared = nullptr;
    uint8_t* view = nullptr;
    // O29: the page's first real mapping (the title maps every pool page into its pool view
    // first), 0 if none. A CPU-window slot of a page whose pool_va lies outside that window
    // aliases those bytes under the translated window, so two such window slots are
    // host-contiguous exactly when their pages' pool VAs are adjacent.
    uint64_t pool_va = 0;
};

struct VirtualRegion {
    void* base = nullptr;
    size_t size = 0;
    size_t alignment = static_cast<size_t>(kXMemPageSize64K);
    uint64_t committed_bytes = 0;  // bytes committed via XMemVirtualAlloc (excluding per-slot physical maps)
    uint32_t allocation_type = 0;
    uint32_t protect = win32::PAGE_READWRITE;
    bool committed = false;
    bool phantom = false;             // O27: placed in the phantom space (no guest memory)
    bool cpu_window = false;          // O27: a CPU window (xmem_windows.h)
    bool translated = false;          // R19: the CPU window at os/guest_window.h's translated range
    bool shared = false;              // O36: in the arena's shared zone (slots are views of shared pages)
    bool pool_view = false;           // first non-translated CPU window (streaming page pool view)
    bool pool_view_deferred = false;  // Wasm64: defer committing pool_view slots; back runs in compact_slabs
};

// A guest heap block that XMemMapPhysicalPages(nullptr, ...) created for its pages.
struct OwnedBlock {
    uint64_t size = 0;
    size_t alignment = static_cast<size_t>(kXMemPageSize64K);
};

struct XMemState {
    std::mutex mutex;
    XMemAllocHookFn alloc_hook = nullptr;
    XMemFreeHookFn free_hook = nullptr;
    uint64_t guest_hook_table = 0;   // exported __XMemAllocationHooks__ ({alloc, free, ...})
    uint64_t guest_alloc_routine = 0;  // XMemSetAllocationHooks
    uint64_t guest_free_routine = 0;

    std::unordered_map<void*, HeapAllocation> heap_allocs;
    std::unordered_map<uint64_t, std::shared_ptr<PhysicalPage>> physical_pages;
    std::unordered_map<void*, VirtualRegion> virtual_regions;
    std::map<uint64_t, void*> region_index;     // guest base -> virtual_regions key
    std::map<uint64_t, OwnedBlock> owned_blocks;  // guest base -> block
    std::map<uint64_t, uint64_t> page_slots;      // mapped page VA (guest) -> page handle

    uint64_t next_page_handle = 0x1000ULL;
    uint64_t heap_allocated_bytes = 0;
    uint64_t physical_pages_bytes = 0;
    uint64_t virtual_committed_bytes = 0;
    uint64_t virtual_reserved_bytes = 0;
    uint64_t mapped_physical_bytes = 0;
    uint64_t peak_working_set_bytes = 0;
    uint64_t alias_conflicts = 0;  // a page mapped at a second real address while it had a home
    uint64_t zero_fills = 0;       // O36: slots zeroed by memset (fresh commits skip it)
    uint64_t alias_slots = 0;      // O36: ... mapped as an alias of its bytes instead (one memory)
    bool shared_exhausted_logged = false;
    bool translated_window_live = false;  // R19: the one translated window is in use
    // O29: CPU-window mappings of pages that live elsewhere (their pool view), and how often such
    // a mapping lands next to a mapped slot whose page is its pool-view neighbour
    // (host-contiguous under the translated window's aliasing).
    uint64_t cpu_window_maps = 0;
    uint64_t cpu_window_neighbour_pairs = 0;
    uint64_t cpu_window_neighbour_pairs_contiguous = 0;
    uint64_t cpu_window_neighbour_pairs_reversed = 0;  // pool-view neighbours in reverse order
    // O29: the translated window's run keeper (keep_window_run_locked).
    uint64_t run_kept = 0;      // a new slot already sat next to its neighbour's bytes
    uint64_t run_moves = 0;     // ... after moving the page's bytes (a frame swap)
    uint64_t run_breaks = 0;    // ... could not be kept contiguous
    uint64_t run_relocations = 0;  // whole runs moved to fresh frames (merges)
    bool keeping_runs = false;     // inside keep_window_run_locked (intermediate states are fine)
    // Slots the current map_slots call maps right after the one being mapped, each one page further
    // (the run keeps growing rightward): a relocation makes room for them too.
    uint64_t run_grow_pages = 0;
    uint64_t run_bytes_moved = 0;
    // Guest VA -> handle of the page whose bytes live there after a frame swap (validated on use:
    // the page must still exist and have that home).
    std::unordered_map<uint64_t, uint64_t> moved_homes;
    // O37: physical-page reservations handed to the title at a window range (guest_window
    // runtime ranges) under the window memory models: arena (backing) VA -> {window VA, bytes}.
    // XMem keeps working on the arena VAs; the title only sees the window VAs, so its stores into
    // the memory carry write marks. XMem's own writes there mark through mark_mirror_locked.
    struct Mirror {
        uint64_t window_va = 0;
        uint64_t bytes = 0;
    };
    std::map<uint64_t, Mirror> mirrors;
    bool mirror_exhausted_logged = false;
    bool pool_view_placed = false;  // O36: the first CPU window past the translated one was placed

    // R40: map/unmap data work outside the lock (map_slots). A plain map or unmap does its
    // bookkeeping under the lock, marks its slot (and the page whose bytes move) in flight, drops
    // the lock for the commit / copy / zeroing / shared-view work, and retakes it to finish. An
    // operation on an in-flight slot or page waits for it; anything else that touches page bytes
    // (the other map/unmap shapes, VirtualFree, XMemFreePhysicalPages, ...) waits until nothing is
    // in flight (wait_idle_locked), and new in-flight work waits while such an operation does.
    std::condition_variable idle_cv;
    std::unordered_set<uint64_t> busy_slots;  // guest VAs
    std::unordered_set<uint64_t> busy_pages;  // page handles
    uint32_t idle_waiters = 0;
    std::vector<uint8_t> swap_scratch;        // O48: reusable buffer for swap_frames_locked()
    // Previously-live pool frames and store blocks retired by relocate_run_locked so concurrent
    // readers holding cached host pointers / window-table deltas never see another page's bytes.
    // Reused once every online guest thread passed reader_stamp (os/reader_epochs.h).
    struct RetiredFrame {
        uint64_t va = 0;             // pool-view or compact-slab arena VA
        uint64_t source_slot = 0;    // window VA that was relocated away from this frame
        uint64_t retired_epoch = 0;  // monotonic retire_epoch at retirement
        uint64_t retired_us = 0;     // steady_microseconds() at retirement
        uint64_t reader_stamp = 0;   // reader epoch after the new deltas were published (0: not yet)
    };
    struct RetiredStore {
        uint64_t store_va = 0;       // guest-heap store VA
        uint64_t source_slot = 0;    // window VA that previously pointed here (0 if multi/unknown)
        uint64_t retired_epoch = 0;  // monotonic retire_epoch at retirement
        uint64_t retired_us = 0;     // steady_microseconds() at retirement
        uint64_t reader_stamp = 0;   // as RetiredFrame::reader_stamp
    };
    using CompactSlab = xmem_slab_evacuate::CompactSlab;
    std::vector<CompactSlab> compact_slabs;
    uint64_t compact_slabs_total_bytes = 0;
    uint64_t compact_slabs_released = 0;
    std::unordered_set<uint64_t> retired_frames;
    std::deque<RetiredFrame> retired_frame_queue;
    std::deque<RetiredStore> retired_stores;
    uint64_t retire_epoch = 0;
    uint64_t last_retired_frame_sweep_epoch = 0;
    uint64_t last_retired_frame_sweep_us = 0;
    uint64_t retired_stores_reclaimed = 0;
    // #3423: reads of never-written physical pages answered with zeros (no store made for them),
    // and all-zero stores dropped when their page left its last window slot.
    uint64_t zero_page_reads = 0;
    uint64_t zero_stores_dropped = 0;
    uint64_t retired_stores_since_segment_reclaim = 0;
    uint64_t retired_forced = 0;  // reused before every reader passed them (reclaim_forced_locked)
    // Over the compact-slab reclaim threshold (reclaim_over_limit_locked): slabs grown past it
    // instead of forcing a reuse, and bounded waits for readers to pass retirements.
    uint64_t over_limit_grows = 0;
    reader_epochs::PastWait over_limit_wait;
    xmem_slab_reclaim::SlabReclaimPlan slab_reclaim_plan;
    xmem_slab_reclaim::SlabReclaimTelemetry slab_reclaim_telemetry;
    std::vector<xmem_slab_reclaim::SlabDescriptor> slab_reclaim_descs;
    std::vector<std::pair<uint64_t, uint64_t>> slab_evac_runs;
    size_t last_evac_slab_count = 0;
    uint64_t last_evac_soft_limit = 0;

    void update_peak_locked() {
        const uint64_t current =
            heap_allocated_bytes + physical_pages_bytes + virtual_committed_bytes;
        if (current > peak_working_set_bytes) {
            peak_working_set_bytes = current;
        }
    }

    VirtualRegion* find_virtual_region_locked(void* ptr, size_t needed_bytes) {
        if (ptr == nullptr) {
            return nullptr;
        }
        auto it = virtual_regions.find(ptr);
        if (it == virtual_regions.end()) {
            return nullptr;
        }
        if (it->second.size < needed_bytes) {
            return nullptr;
        }
        return &it->second;
    }

    // Region containing the guest range [va, va + len), if any.
    VirtualRegion* region_containing_locked(uint64_t va, uint64_t len);
    // Owned block containing [va, va + len): its base, or 0.
    uint64_t block_containing_locked(uint64_t va, uint64_t len) const {
        auto it = owned_blocks.upper_bound(va);
        if (it == owned_blocks.begin()) {
            return 0;
        }
        --it;
        return va - it->first < it->second.size && len <= it->second.size - (va - it->first) ? it->first : 0;
    }

    // Guest memory belongs to the arena; nothing to give back at process exit (the arena may
    // already be gone during static destruction).
};

XMemState& xmem_state() {
    static XMemState state;
    return state;
}

// Wasm64 linear-memory compaction: place the 3.88 GiB streaming page pool view in phantom VA space
// (above 16 GiB via xmem_windows::reserve_phantom) and defer committing its slots (xmem_windows.h:22-26
// — guest code only checks pool_view != nullptr and passes it to D3D12 slots 74/31, which both ignore
// the VA). That consumes 0 bytes of the [4 GiB, 16 GiB) Wasm64 VA arena and 0 bytes of linear memory;
// active streaming pages materialize on demand into bottom-up GuestHeap stores and CompactSlabs so
// linear memory tracks active working set rather than the full 3.88 GiB reservation. On native hosts,
// Windows lazy commit (VEH) already defers OS commit until first touch; overridable in unit tests via
// xmem_set_defer_pool_view_commit_for_testing.
constexpr uint64_t kAutoDeferPoolViewMinBytes = uint64_t{3} << 30;
#ifdef __EMSCRIPTEN__
constexpr bool kDefaultDeferPoolViewCommit = true;
#else
constexpr bool kDefaultDeferPoolViewCommit = false;
#endif
std::atomic<bool> g_defer_pool_view_commit{kDefaultDeferPoolViewCommit};
std::atomic<bool> g_defer_pool_view_commit_force_small{false};

bool should_defer_pool_view_commit(uint64_t aligned_size) {
    if (!g_defer_pool_view_commit.load(std::memory_order_relaxed)) {
        return false;
    }
    return aligned_size >= kAutoDeferPoolViewMinBytes ||
           g_defer_pool_view_commit_force_small.load(std::memory_order_relaxed);
}

constexpr uint64_t kDefaultCompactSlabReclaimThresholdBytes = uint64_t{1536} << 20;  // 1.5 GiB
std::atomic<uint64_t> g_compact_slab_reclaim_threshold_bytes{
    kDefaultCompactSlabReclaimThresholdBytes};
// Over the reclaim threshold, slabs keep growing instead of reusing a retired frame a reader may
// still hold while the retired-frame backlog stays at or below this; past it, reuse is forced.
constexpr uint64_t kDefaultRetiredOverLimitCapBytes = uint64_t{256} << 20;  // 256 MiB
std::atomic<uint64_t> g_retired_over_limit_cap_bytes{kDefaultRetiredOverLimitCapBytes};
// How long a relocation over the threshold waits for online readers to pass the retirements.
constexpr uint64_t kDefaultOverLimitReaderWaitUs = 2000;  // 2 ms
std::atomic<uint64_t> g_over_limit_reader_wait_us{kDefaultOverLimitReaderWaitUs};

const XMemState::CompactSlab* find_compact_slab_locked(const XMemState& st, uint64_t va) {
    return xmem_slab_evacuate::find_slab(st.compact_slabs, va);
}
void insert_compact_slab_locked(XMemState& st, uint64_t base, uint64_t size) {
    xmem_slab_evacuate::insert_slab(st.compact_slabs, st.compact_slabs_total_bytes, base, size);
}
void compact_slab_note_home_added_locked(XMemState& st, uint64_t va, bool mapped) {
    xmem_slab_evacuate::note_home_added(st.compact_slabs, va, mapped);
}
void compact_slab_note_home_removed_locked(XMemState& st, uint64_t va, bool mapped) {
    xmem_slab_evacuate::note_home_removed(st.compact_slabs, va, mapped);
}
void compact_slab_note_window_mapped_state_changed_locked(
    XMemState& st, uint64_t home_va, bool was_mapped, bool now_mapped) {
    xmem_slab_evacuate::note_mapped_state_changed(st.compact_slabs, home_va, was_mapped, now_mapped);
}
void compact_slab_note_retired_added_locked(XMemState& st, uint64_t va) {
    xmem_slab_evacuate::note_retired_added(st.compact_slabs, va);
}
void compact_slab_note_retired_removed_locked(XMemState& st, uint64_t va) {
    xmem_slab_evacuate::note_retired_removed(st.compact_slabs, va);
}

bool add_retired_frame_locked(XMemState& st,
                              uint64_t va,
                              uint64_t source_slot,
                              uint64_t epoch,
                              uint64_t now_us) {
    if (!st.retired_frames.insert(va).second) {
        return false;
    }
    st.retired_frame_queue.push_back({va, source_slot, epoch, now_us, 0});
    compact_slab_note_retired_added_locked(st, va);
    return true;
}

bool erase_retired_frame_locked(XMemState& st, uint64_t va) {
    if (st.retired_frames.erase(va) == 0) {
        return false;
    }
    xmem_ring::record(xmem_ring::Kind::Retire, 0, va);
    compact_slab_note_retired_removed_locked(st, va);
    return true;
}

void set_page_home_locked(XMemState& st,
                          PhysicalPage& page,
                          uint64_t new_home,
                          bool track_moved_home) {
    const uint64_t old_home = page.home_va;
    if (old_home == new_home) {
        if (new_home != 0 && track_moved_home) {
            st.moved_homes[new_home] = page.handle;
        }
        return;
    }
    const bool mapped = !page.window_slots.empty();
    if (old_home != 0) {
        const bool old_in_slab = find_compact_slab_locked(st, old_home) != nullptr;
        compact_slab_note_home_removed_locked(st, old_home, mapped);
        if (track_moved_home || old_in_slab) {
            st.moved_homes.erase(old_home);
        }
    }
    page.home_va = new_home;
    if (new_home != 0) {
        compact_slab_note_home_added_locked(st, new_home, mapped);
        if (track_moved_home) {
            st.moved_homes[new_home] = page.handle;
        }
    }
}

void page_push_window_slot_locked(XMemState& st, PhysicalPage& page, uint64_t slot) {
    const bool was_mapped = !page.window_slots.empty();
    page.window_slots.push_back(slot);
    if (!was_mapped && page.home_va != 0) {
        compact_slab_note_window_mapped_state_changed_locked(st, page.home_va, false, true);
    }
}

void page_pop_window_slot_locked(XMemState& st, PhysicalPage& page) {
    if (page.window_slots.empty()) {
        return;
    }
    page.window_slots.pop_back();
    if (page.window_slots.empty() && page.home_va != 0) {
        compact_slab_note_window_mapped_state_changed_locked(st, page.home_va, true, false);
    }
}

void page_erase_window_slot_locked(XMemState& st, PhysicalPage& page, uint64_t slot) {
    const bool was_mapped = !page.window_slots.empty();
    page.window_slots.erase(std::remove(page.window_slots.begin(), page.window_slots.end(), slot),
                            page.window_slots.end());
    if (was_mapped && page.window_slots.empty() && page.home_va != 0) {
        compact_slab_note_window_mapped_state_changed_locked(st, page.home_va, true, false);
    }
}

bool is_deferred_pool_page_locked(XMemState& st, const PhysicalPage& page) {
    if (page.pool_va == 0) {
        return false;
    }
    const VirtualRegion* r = st.region_containing_locked(page.pool_va, 1);
    return r != nullptr && r->pool_view_deferred;
}

// Fast O(1) owner lookup for CompactSlab frames (which are never in st.page_slots, avoiding an
// O(log N) walk over the 63,632-entry pool_view map on every empty slab frame).
PhysicalPage* compact_slab_owner_locked(XMemState& st, uint64_t va) {
    if (auto it = st.moved_homes.find(va); it != st.moved_homes.end()) {
        auto pit = st.physical_pages.find(it->second);
        if (pit != st.physical_pages.end() && pit->second->home_va == va) {
            return pit->second.get();
        }
        st.moved_homes.erase(it);
    }
    return nullptr;
}

// Epoch-bounded retirement for displaced 64 KiB GuestHeap store blocks: keeps recently retired
// stores alive across the reader-safe grace window (matching reclaim_retired_frames_locked's
// reader safety discipline) so concurrent readers holding cached window-table deltas never UAF,
// then drains them cleanly so empty 2 MiB GuestHeap segments can be reclaimed without permanent
// Swiss-cheese pinning.
constexpr size_t kRetiredStoreMaxKeep = 32;               // 2 MiB FIFO grace buffer
constexpr size_t kRetiredStoreHardCap = 1024;             // 64 MiB hard cap under burst storms
constexpr uint64_t kRetiredStoreUnmappedEpochGrace = 8;   // epochs after source slot unmaps
constexpr uint64_t kRetiredStoreUnmappedGraceUs = 10000;  // 10 ms after source slot unmaps
constexpr uint64_t kRetiredStoreSegmentReclaimBatch = 16; // 1 MiB of freed stores -> trim GuestHeap
// A frame or store whose source slot stays mapped is reused once every other online guest thread
// passed its reader stamp. A thread that never passes one (long host work, a load-only loop) holds
// it back for at most this long; reusing it then is forced (retired_forced).
constexpr uint64_t kRetiredFallbackGraceUs = 1000000;     // 1 s
constexpr uint64_t kRetiredSweepEpochs = 16;              // periodic sweep: every 16 retirements
constexpr uint64_t kRetiredSweepUs = 10000;               // or 10 ms

// Stamps the retirements recorded since the last stamp. Call right after their new deltas were
// published: a reader that passes the stamp can no longer load an old delta.
void stamp_retirements_locked(XMemState& st) {
    const uint64_t stamp = reader_epochs::advance();
    for (auto it = st.retired_frame_queue.rbegin();
         it != st.retired_frame_queue.rend() && it->reader_stamp == 0; ++it) {
        it->reader_stamp = stamp;
    }
    for (auto it = st.retired_stores.rbegin(); it != st.retired_stores.rend() && it->reader_stamp == 0;
         ++it) {
        it->reader_stamp = stamp;
    }
}

// Counts a reuse no reader epoch allowed; logs the 1st, 2nd, 4th, ... one with the lagging reader.
void reclaim_forced_locked(XMemState& st, const reader_epochs::Horizon& h, uint64_t age_us) {
    const uint64_t n = ++st.retired_forced;
    if ((n & (n - 1)) == 0) {
        std::fprintf(stderr,
                     "[xmem] retired frame reused before every reader passed it (#%llu, age %llu ms, "
                     "lagging reader slot %u, epoch lag %llu)\n",
                     static_cast<unsigned long long>(n), static_cast<unsigned long long>(age_us / 1000),
                     h.lagging_slot,
                     static_cast<unsigned long long>(
                         h.lagging_slot != 0 ? reader_epochs::stats().epoch - h.epoch : 0));
    }
}

void retire_store_locked(XMemState& st, uint64_t store_va, uint64_t source_slot) {
    if (store_va == 0) {
        return;
    }
    ++st.retire_epoch;
    st.retired_stores.push_back({store_va, source_slot, st.retire_epoch, steady_microseconds(), 0});
}

// #3423: `page` just left its last window slot. If its bytes are an all-zero store (it was mapped
// for the CPU but never written there, e.g. a buffer only the GPU fills), the store goes: the page
// reads as zero again, like a page nobody touched, and gets a fresh store if it is mapped again.
// Retired rather than freed, so a reader that still holds the slot's old host pointer keeps reading
// zeros until it passed (collect_reclaimable_retired_stores_locked).
void drop_zero_store_locked(XMemState& st, PhysicalPage& page, uint64_t slot) {
    if (!page.window_slots.empty() || page.home_va != 0 || page.store_va == 0 || page.view != nullptr) {
        return;
    }
    if (!xmem_lazy::is_all_zero_or_unmaterialized(static_cast<const uint8_t*>(host_of(page.store_va)),
                                                  static_cast<size_t>(page.page_size))) {
        return;
    }
    retire_store_locked(st, page.store_va, slot);
    page.store_va = 0;
    ++st.zero_stores_dropped;
}

void collect_reclaimable_retired_stores_locked(XMemState& st,
                                               std::vector<uint64_t>& to_free,
                                               bool* trigger_segment_reclaim) {
    if (st.retired_stores.empty()) {
        return;
    }
    const uint64_t now_us = steady_microseconds();
    const reader_epochs::Horizon horizon = reader_epochs::horizon();
    size_t remaining = st.retired_stores.size();
    std::deque<XMemState::RetiredStore> kept;
    while (!st.retired_stores.empty()) {
        const auto rs = st.retired_stores.front();
        st.retired_stores.pop_front();
        const uint64_t age_epochs = st.retire_epoch - rs.retired_epoch;
        const uint64_t age_us = now_us >= rs.retired_us ? (now_us - rs.retired_us) : 0;
        const bool source_unmapped =
            rs.source_slot != 0 && guest_window::slot_host(rs.source_slot) == nullptr;
        const bool unmapped_ready =
            source_unmapped &&
            (age_epochs >= kRetiredStoreUnmappedEpochGrace ||
             age_us >= kRetiredStoreUnmappedGraceUs ||
             remaining > kRetiredStoreMaxKeep);
        const bool readers_done = reader_epochs::safe(horizon, rs.reader_stamp);
        const bool fallback = age_us >= kRetiredFallbackGraceUs || remaining > kRetiredStoreHardCap;
        if (unmapped_ready || readers_done || fallback) {
            if (!unmapped_ready && !readers_done) {
                reclaim_forced_locked(st, horizon, age_us);
            }
            to_free.push_back(rs.store_va);
            ++st.retired_stores_reclaimed;
            ++st.retired_stores_since_segment_reclaim;
            --remaining;
        } else {
            kept.push_back(rs);
        }
    }
    st.retired_stores = std::move(kept);
    if (!to_free.empty() && trigger_segment_reclaim != nullptr &&
        (st.retired_stores_since_segment_reclaim >= kRetiredStoreSegmentReclaimBatch ||
         (st.retired_stores.empty() && st.retired_stores_since_segment_reclaim >= 8))) {
        st.retired_stores_since_segment_reclaim = 0;
        *trigger_segment_reclaim = true;
    }
}

void free_reclaimed_stores(const std::vector<uint64_t>& to_free, bool trigger_segment_reclaim) {
    if (to_free.empty()) {
        return;
    }
    GuestHeap& heap = default_guest_heap();
    for (const uint64_t va : to_free) {
        heap.free(va);
    }
    if (trigger_segment_reclaim) {
        heap.reclaim_empty_segments();
    }
}

// Physical page model (O24, reworked in O27 for the title's call shapes)
// ----------------------------------------------------------------------
// XMemAllocatePhysicalPages(attributes, &count, pfns) returns page frame numbers for
// runtime-tracked pages; the pages own no memory until they hold data. Frame numbers count 4 KiB
// frames, as on the console (O30): a 64 KiB page's number is a multiple of 16 and the next page's
// is 16 higher. The title relies on it: its streaming code keeps pfn >> 4 per page and passes
// (pfn >> 4) << 4 to XMemMapPhysicalPagesScatter, so numbers 1 apart would collapse 16 pages
// into one. Pages are mapped one 64 KiB
// slot at a time: XMemMapPhysicalPages(va, count, pfns) maps consecutive slots (a null pfn array
// unmaps them), XMemMapPhysicalPagesScatter(vas, count, pfns) maps one slot per VA (a null array
// or a 0 pfn unmaps that slot), both into XMemVirtualAlloc reservations (only the mapped pages are
// committed; unmapping decommits them). A page's bytes live in exactly one place: its home (the
// real slot it was last mapped at) or, without a home, a store block in the guest heap. Mapping a
// page at a new real slot moves the bytes there; unmapping its home moves them back to the store.
// Slots in phantom reservations (xmem_windows.h: GPU windows) never become homes and hold no
// bytes, so mapping a page into the CPU window and the GPU window keeps one copy. Mapping a page
// at two real slots at once (the title does: the same page at several addresses of a CPU window)
// must alias, as on the console: a write through one address is seen through the others. O36:
// under the window memory models a slot of a reservation handed out at a window range (mirrors,
// O37) shows the page's bytes through the window table (an alias slot, guest_window::
// map_alias_slot) instead of a copy; native arenas back such reservations with shared page
// views (see shared_page below). Anything else (an arena slot of a page that already has a home)
// still gets a copy and the newer slot becomes the home (counted in alias_conflicts).
VirtualRegion* XMemState::region_containing_locked(uint64_t va, uint64_t len) {
    auto it = region_index.upper_bound(va);
    if (it == region_index.begin()) {
        return nullptr;
    }
    --it;
    auto rit = virtual_regions.find(it->second);
    if (rit == virtual_regions.end()) {
        return nullptr;
    }
    VirtualRegion& r = rit->second;
    if (va - it->first >= r.size || len > r.size - (va - it->first)) {
        return nullptr;
    }
    return &r;
}

// A store block holding a copy of `n` bytes (0 when they are all zero or still lazily deferred:
// no store needed, and untouched lazy pages are never fault-materialized). Needs no XMem lock.
uint64_t copy_to_store(const uint8_t* bytes, uint64_t n) {
    const size_t len = static_cast<size_t>(n);
    if (xmem_lazy::is_all_zero_or_unmaterialized(bytes, len)) {
        return 0;
    }
    GuestHeap& heap = default_guest_heap();
    const uint64_t va = heap.alloc(len, kPageSize, HeapFamily::XMem);
    if (va == 0) {
        std::fprintf(stderr, "[xmem] out of guest memory saving a physical page; contents lost\n");
        return 0;
    }
    std::memcpy(heap.to_host(va), bytes, len);
    return va;
}

void save_page_contents(PhysicalPage& page, const uint8_t* bytes) {
    if (page.store_va != 0) {
        default_guest_heap().free(page.store_va);
        page.store_va = 0;
    }
    page.store_va = copy_to_store(bytes, page.page_size);
}

void release_virtual_region(const VirtualRegion& region) {
    if (region.phantom || region.translated || region.pool_view_deferred) {
        return;  // no arena reservation behind it
    }
    xmem_arena().release(guest_of(region.base));
}

// R19: host bytes of `page` (its home, else its store; a zeroed store is created for a page that
// has neither, so a translated window slot always has backing).
uint8_t* page_bytes_locked(PhysicalPage& page) {
    if (page.view != nullptr) {
        return page.view;
    }
    if (page.home_va != 0) {
        return static_cast<uint8_t*>(host_of(page.home_va));
    }
    if (page.store_va == 0) {
        GuestHeap& heap = default_guest_heap();
        const uint64_t va = heap.alloc(static_cast<size_t>(page.page_size), kXMemPageSize64K, HeapFamily::XMem);
        if (va == 0) {
            return nullptr;
        }
        std::memset(heap.to_host(va), 0, static_cast<size_t>(page.page_size));
        page.store_va = va;
    }
    return static_cast<uint8_t*>(host_of(page.store_va));
}

// O36: the page's shared memory object (native hosts), created on first use with the page's
// current bytes (its home's or store's), which from then on live only there. An arena slot that
// was its home keeps a copy (as any second real mapping does). Null when the host has none.
uint8_t* shared_bytes_locked(XMemState& st, PhysicalPage& page) {
    if (page.view != nullptr) {
        return page.view;
    }
    const uint64_t ps = page.page_size;
    void* object = create_shared_page(ps);
    uint8_t* view = object != nullptr ? view_shared_page(object, ps) : nullptr;
    if (view == nullptr) {
        release_shared_page(object);
        return nullptr;
    }
    if (page.home_va != 0) {
        std::memcpy(view, host_of(page.home_va), static_cast<size_t>(ps));
        set_page_home_locked(st, page, 0, /*track_moved_home=*/false);
        ++st.alias_conflicts;  // the old home keeps a copy
    } else if (page.store_va != 0) {
        std::memcpy(view, host_of(page.store_va), static_cast<size_t>(ps));
        default_guest_heap().free(page.store_va);
        page.store_va = 0;
    }
    page.shared = object;
    page.view = view;
    return view;
}

void release_shared_locked(PhysicalPage& page) {
    if (page.view != nullptr) {
        unview_shared_page(page.view, page.page_size);
        page.view = nullptr;
    }
    if (page.shared != nullptr) {
        release_shared_page(page.shared);
        page.shared = nullptr;
    }
}

// Maps every 64 KiB guest-window slot covered by a physical page of size `ps` (64 KiB or 2 MiB).
void map_window_page(uint64_t slot_va, void* host_bytes, uint64_t ps, bool alias) {
    auto* base = static_cast<uint8_t*>(host_bytes);
    const uint64_t step = guest_window::kSlotBytes;
    const uint64_t len = ps >= step ? ps : step;
    for (uint64_t off = 0; off < len; off += step) {
        if (alias) {
            guest_window::map_alias_slot(slot_va + off, base + off);
        } else {
            guest_window::map_slot(slot_va + off, base + off);
        }
    }
}

// Unmaps every 64 KiB guest-window slot covered by a physical page of size `ps` (64 KiB or 2 MiB).
void unmap_window_page(uint64_t slot_va, uint64_t ps) {
    const uint64_t step = guest_window::kSlotBytes;
    const uint64_t len = ps >= step ? ps : step;
    for (uint64_t off = 0; off < len; off += step) {
        guest_window::unmap_slot(slot_va + off);
    }
}

// R19: points every translated-window slot of `page` at the page's current bytes (after its home
// or store moved). Publishes non-alias primary translated slots before mirrored alias slots so
// guest_window::alias_groups always links both regardless of map order.
void retarget_window_slots_locked(PhysicalPage& page) {
    if (page.window_slots.empty()) {
        return;
    }
    uint8_t* bytes = page_bytes_locked(page);
    if (bytes == nullptr) {
        return;
    }
    for (uint64_t slot : page.window_slots) {
        if (slot < guest_window::kRuntimeRangeBase) {
            map_window_page(slot, bytes, page.page_size, false);
        }
    }
    for (uint64_t slot : page.window_slots) {
        if (slot >= guest_window::kRuntimeRangeBase) {
            map_window_page(slot, bytes, page.page_size, true);
        }
    }
    for (uint64_t slot : page.window_slots) {
        // O29: the bytes moved (their home was unmapped or the page was mapped elsewhere): with
        // contiguous runs required, the slot's neighbours in the primary CPU window must still be
        // host-adjacent. Mirrored reservation alias slots (>= kRuntimeRangeBase) can legitimately
        // sit adjacent to primary mirrored pages or 2 MiB pages and cannot always be moved.
        if (guest_window::contiguous_runs_required() && !xmem_state().keeping_runs) {
            const uint64_t ps = page.page_size;
            const bool left_ok = guest_window::slot_host(slot - ps) == nullptr ||
                                 static_cast<uint8_t*>(guest_window::slot_host(slot - ps)) + ps == bytes;
            const bool right_ok = guest_window::slot_host(slot + ps) == nullptr ||
                                  static_cast<uint8_t*>(guest_window::slot_host(slot + ps)) == bytes + ps;
            if (!left_ok || !right_ok) {
                ++xmem_state().run_breaks;
                if (slot < guest_window::kRuntimeRangeBase) {
                    guest_window::contiguity_violation(slot);
                }
            }
        }
    }
}

// O29: the page whose bytes live at guest VA `va` (a real mapping's home), or null.
PhysicalPage* home_owner_locked(XMemState& st, uint64_t va) {
    if (auto it = st.moved_homes.find(va); it != st.moved_homes.end()) {
        auto pit = st.physical_pages.find(it->second);
        if (pit != st.physical_pages.end() && pit->second->home_va == va) {
            return pit->second.get();
        }
        st.moved_homes.erase(it);
    }
    if (auto sit = st.page_slots.find(va); sit != st.page_slots.end()) {
        auto pit = st.physical_pages.find(sit->second);
        if (pit != st.physical_pages.end() && pit->second->home_va == va) {
            return pit->second.get();
        }
    }
    return nullptr;
}

// O37: the window VA the title knows arena VA `va` of a mirrored reservation by (0: none).
uint64_t mirror_window_va_locked(const XMemState& st, uint64_t va) {
    auto it = st.mirrors.upper_bound(va);
    if (it == st.mirrors.begin()) {
        return 0;
    }
    --it;
    return va - it->first < it->second.bytes ? it->second.window_va + (va - it->first) : 0;
}

// O37: XMem changed the bytes at arena VA [va, va + len) itself (a page mapped, unmapped or moved
// there): marks the window slots the title sees them at.
void mark_mirror_locked(const XMemState& st, uint64_t va, uint64_t len) {
    if (st.mirrors.empty()) {
        return;
    }
    if (const uint64_t w = mirror_window_va_locked(st, va)) {
        guest_window::mark_written(w, static_cast<size_t>(len));
    }
}

// O37: the arena VA behind a guest VA the title passed: a window VA of a mirrored reservation
// becomes its arena VA; anything else is returned as it is.
uint64_t unmirror(uint64_t va) {
    if (void* h = guest_window::runtime_range_host(va)) {
        return guest_of(h);
    }
    return va;
}

// Removes the page mapped at slot `va` (guest VA); the caller holds the lock. `keep_committed`
// (remap_in_place_locked said so): the slot's arena memory stays committed and its mirrored window
// slots stay shown, because the caller maps another page there right away and fills the memory in
// place (docs/XMEM_REMAP.md).
void unmap_slot_locked(XMemState& st, uint64_t va, bool keep_committed = false) {
    auto sit = st.page_slots.find(va);
    if (sit == st.page_slots.end()) {
        return;
    }
    auto pit = st.physical_pages.find(sit->second);
    st.page_slots.erase(sit);
    if (pit == st.physical_pages.end()) {
        return;
    }
    PhysicalPage& page = *pit->second;
    const uint64_t ps = page.page_size;
    if (xmem_ring::active()) {
        const uint64_t w = guest_window::in_window(va) ? va : mirror_window_va_locked(st, va);
        xmem_ring::record(xmem_ring::Kind::XUnmap, va, w, page.handle,
                          xmem_ring::kShapeLocked | (keep_committed ? xmem_ring::kShapeInPlace : 0), w, ps);
    }
    if (page.mapped_slots > 0) {
        --page.mapped_slots;
    }
    st.mapped_physical_bytes -= ps;
    // O36: a view of the page in a shared reservation (native): it goes, the page stays.
    if (VirtualRegion* sr = st.region_containing_locked(va, ps); sr != nullptr && sr->shared) {
        xmem_arena().unmap_shared(va, ps);
        return;
    }
    // O36: an alias slot of a mirrored reservation: unmap back to kTrapDelta (or its own arena
    // memory for committed regions); the page's bytes stay where they are.
    if (const uint64_t w = mirror_window_va_locked(st, va);
        w != 0 && std::find(page.window_slots.begin(), page.window_slots.end(), w) != page.window_slots.end()) {
        page_erase_window_slot_locked(st, page, w);
        VirtualRegion* mr = st.region_containing_locked(va, ps);
        if (mr != nullptr && mr->committed) {
            map_window_page(w, host_of(va), ps, false);
        } else {
            unmap_window_page(w, ps);
        }
        ++st.retire_epoch;
        drop_zero_store_locked(st, page, w);
        return;
    }
    if (VirtualRegion* tr = st.region_containing_locked(va, ps); tr != nullptr && tr->translated) {
        // R19: an alias of the page's bytes; nothing moves.
        page_erase_window_slot_locked(st, page, va);
        unmap_window_page(va, ps);
        xmem_windows::note_cpu_window_mapping(-static_cast<int64_t>(ps));
        ++st.retire_epoch;
        drop_zero_store_locked(st, page, va);
        return;
    }
    if (VirtualRegion* pr = st.region_containing_locked(va, ps); pr != nullptr && pr->pool_view_deferred) {
        // Deferred Wasm64 pool-view slot was never committed and never owns page bytes.
        if (pr->cpu_window) {
            xmem_windows::note_cpu_window_mapping(-static_cast<int64_t>(ps));
        }
        return;
    }
    // The bytes living here (the page's own, or after a frame swap another page's, O29) go to a
    // store before the slot loses its memory.
    if (PhysicalPage* owner = page.home_va == va ? &page : home_owner_locked(st, va)) {
        // O30: a page that is still mapped at its first real slot (the title's pool view), whose
        // memory holds nobody else's bytes and is not retired, goes back there instead of into a
        // new store block: one copy, and no store per page the title streams through its CPU window.
        // Never copy into a deferred (uncommitted) pool-view slot: fall back to save_page_contents.
        const uint64_t back = owner->pool_va;
        const VirtualRegion* back_region =
            back != 0 ? st.region_containing_locked(back, owner->page_size) : nullptr;
        const bool back_usable =
            back != 0 && back != va && (back_region == nullptr || !back_region->pool_view_deferred);
        const auto still = back_usable ? st.page_slots.find(back) : st.page_slots.end();
        if (still != st.page_slots.end() && still->second == owner->handle &&
            home_owner_locked(st, back) == nullptr && st.retired_frames.count(back) == 0) {
            if (xmem_lazy::is_all_zero_or_unmaterialized(static_cast<const uint8_t*>(host_of(va)),
                                                         static_cast<size_t>(owner->page_size))) {
                zero_host_range(host_of(back), owner->page_size);
            } else {
                std::memcpy(host_of(back), host_of(va), static_cast<size_t>(owner->page_size));
            }
            mark_mirror_locked(st, back, owner->page_size);
            set_page_home_locked(st, *owner, back, /*track_moved_home=*/false);
        } else {
            save_page_contents(*owner, static_cast<const uint8_t*>(host_of(va)));
            set_page_home_locked(st, *owner, 0, /*track_moved_home=*/false);
        }
        retarget_window_slots_locked(*owner);
    }
    erase_retired_frame_locked(st, va);
    VirtualRegion* region = st.region_containing_locked(va, ps);
    if (const uint64_t w = mirror_window_va_locked(st, va)) {
        if (region != nullptr && region->committed) {
            mark_mirror_locked(st, va, ps);
        } else if (!keep_committed) {
            // Unmap before decommit so concurrent guest code cannot access decommitted memory and
            // unmapped MEM_PHYSICAL slots do not form split pairs with adjacent alias runs.
            unmap_window_page(w, ps);
        }
    }
    if (region != nullptr && !region->phantom) {
        if (!region->committed && !keep_committed) {
            xmem_arena().decommit(va, ps);
            st.virtual_committed_bytes -= ps;
        }
        if (region->cpu_window) {
            xmem_windows::note_cpu_window_mapping(-static_cast<int64_t>(ps));
        }
    }
}

uint64_t region_guest_base(const VirtualRegion& region) {
    return region.translated ? guest_window::kWindowBase : guest_of(region.base);
}

// Whether `page` lives outside `region` (its first mapping is elsewhere): its slots in `region`
// alias those bytes under the translated window.
bool aliases_into(const PhysicalPage& page, uint64_t base, const VirtualRegion& region) {
    return page.pool_va != 0 && page.pool_va - base >= region.size;
}

// O29: a page was just mapped at CPU-window slot `va` of `region`: count the mapping (if the page
// lives elsewhere) and its mapped neighbours that do too, and whether each neighbour's page is the
// page's pool-view neighbour.
void note_cpu_window_map_locked(XMemState& st, uint64_t va, const PhysicalPage& page, const VirtualRegion& region) {
    const uint64_t base = region_guest_base(region);
    if (!aliases_into(page, base, region)) {
        return;
    }
    ++st.cpu_window_maps;
    const uint64_t ps = page.page_size;
    for (const int64_t step : {-1, 1}) {
        const uint64_t nva = va + static_cast<uint64_t>(step * static_cast<int64_t>(ps));
        if (nva - base >= region.size) {
            continue;
        }
        const auto sit = st.page_slots.find(nva);
        if (sit == st.page_slots.end()) {
            continue;
        }
        const auto pit = st.physical_pages.find(sit->second);
        if (pit == st.physical_pages.end() || !aliases_into(*pit->second, base, region)) {
            continue;
        }
        ++st.cpu_window_neighbour_pairs;
        if (pit->second->pool_va - page.pool_va == nva - va) {
            ++st.cpu_window_neighbour_pairs_contiguous;
        } else if (page.pool_va - pit->second->pool_va == nva - va) {
            ++st.cpu_window_neighbour_pairs_reversed;
        }
    }
}

// O29: the guest VA of `page`'s bytes (its home, else its store), 0 if it has neither yet.
uint64_t page_position(const PhysicalPage& page) {
    return page.home_va != 0 ? page.home_va : page.store_va;
}

// O29: the page mapped at translated-window or mirrored-reservation window slot `va`, or null.
PhysicalPage* window_page_locked(XMemState& st, uint64_t va) {
    if (!guest_window::in_window(va)) {
        return nullptr;
    }
    const uint64_t key = va >= guest_window::kRuntimeRangeBase ? unmirror(va) : va;
    auto sit = st.page_slots.find(key);
    if (sit == st.page_slots.end()) {
        return nullptr;
    }
    auto pit = st.physical_pages.find(sit->second);
    return pit != st.physical_pages.end() ? pit->second.get() : nullptr;
}

// Neighbour of window slot `va` at `va + delta_bytes` within the same window region (never
// crossing between the primary translated CPU window and mirrored runtime ranges, or between
// distinct mirrored reservations).
PhysicalPage* window_neighbour_locked(XMemState& st, uint64_t va, int64_t delta_bytes) {
    const uint64_t nva = va + static_cast<uint64_t>(delta_bytes);
    if (!guest_window::in_window(nva)) {
        return nullptr;
    }
    const bool va_runtime = va >= guest_window::kRuntimeRangeBase;
    const bool nva_runtime = nva >= guest_window::kRuntimeRangeBase;
    if (va_runtime != nva_runtime) {
        return nullptr;
    }
    if (va_runtime) {
        if (guest_window::runtime_range_host(nva) == nullptr) {
            return nullptr;
        }
        const VirtualRegion* r1 = st.region_containing_locked(unmirror(va), 1);
        const VirtualRegion* r2 = st.region_containing_locked(unmirror(nva), 1);
        if (r1 == nullptr || r1 != r2) {
            return nullptr;
        }
    }
    return window_page_locked(st, nva);
}

// O29: moves `page`'s bytes to guest VA `want`, the home of `other` (a page in no window run),
// whose bytes go where `page`'s were (its home or its store): two 64 KiB copies.
// SAFETY: caller MUST ensure neither `page` (unpublished newly-mapped slot) nor `other`
// (window_slots.empty()) is live in __playgta6_window_table, and `want` is not a retired frame.
void swap_frames_locked(XMemState& st, PhysicalPage& page, PhysicalPage& other, uint64_t want) {
    const uint64_t ps = page.page_size;
    const uint64_t from = page_position(page);
    const size_t bytes = static_cast<size_t>(ps);
    if (st.swap_scratch.size() < bytes) {
        st.swap_scratch.resize(bytes);
    }
    std::memcpy(st.swap_scratch.data(), host_of(want), bytes);
    std::memcpy(host_of(want), host_of(from), bytes);
    std::memcpy(host_of(from), st.swap_scratch.data(), bytes);
    mark_mirror_locked(st, want, ps);
    mark_mirror_locked(st, from, ps);
    const uint64_t old_page_home = page.home_va;
    const bool page_mapped = !page.window_slots.empty();
    const bool other_mapped = !other.window_slots.empty();
    if (old_page_home != 0) {
        compact_slab_note_home_removed_locked(st, old_page_home, page_mapped);
    }
    compact_slab_note_home_removed_locked(st, want, other_mapped);

    other.home_va = old_page_home;  // 0 when `page` lived in a store
    if (old_page_home == 0) {
        other.store_va = page.store_va;  // the store block now holds `other`'s bytes
        page.store_va = 0;
    }
    page.home_va = want;
    compact_slab_note_home_added_locked(st, want, page_mapped);
    st.moved_homes[want] = page.handle;
    if (other.home_va != 0) {
        compact_slab_note_home_added_locked(st, other.home_va, other_mapped);
        st.moved_homes[other.home_va] = other.handle;
    }
    ++st.run_moves;
    st.run_bytes_moved += 2 * ps;
}

// O31: the reservation whose slots the keeper may move `page`'s bytes between: the one holding the
// page's first real mapping (pool_va), the title's unmirrored pool view, which it never reads
// (os/xmem_windows.h). Null when the page has none, or when its pool_va lives in a mirrored
// reservation (which the title DOES read/write through its window VA). Bytes at any other real
// mapping (the title's XMem heaps, mapped right after the pool view) stay where they are.
const VirtualRegion* frame_region_locked(XMemState& st, const PhysicalPage& page) {
    if (page.pool_va == 0 || mirror_window_va_locked(st, page.pool_va) != 0) {
        return nullptr;
    }
    const VirtualRegion* r = st.region_containing_locked(page.pool_va, 1);
    return r != nullptr && !r->translated && !r->phantom ? r : nullptr;
}

// O31: whether guest VA `va` is a frame `page`'s bytes may move to or from.
bool is_frame_locked(XMemState& st, uint64_t va, const PhysicalPage& page) {
    const VirtualRegion* r = frame_region_locked(st, page);
    if (r == nullptr) {
        return false;
    }
    if (r->pool_view_deferred) {
        return (va % kXMemPageSize64K) == 0 && find_compact_slab_locked(st, va) != nullptr;
    }
    return st.region_containing_locked(va, 1) == r;
}

// Single O(R) sweep reclaiming every retired frame whose original window slot is already unmapped,
// that every online reader passed, or that is past the fallback grace.
void sweep_safe_retired_frames_locked(XMemState& st) {
    const uint64_t now_us = steady_microseconds();
    st.last_retired_frame_sweep_epoch = st.retire_epoch;
    st.last_retired_frame_sweep_us = now_us;
    if (st.retired_frame_queue.empty()) {
        return;
    }
    const reader_epochs::Horizon horizon = reader_epochs::horizon();
    std::deque<XMemState::RetiredFrame> kept;
    while (!st.retired_frame_queue.empty()) {
        const auto rf = st.retired_frame_queue.front();
        st.retired_frame_queue.pop_front();
        if (st.retired_frames.count(rf.va) == 0) {
            continue;
        }
        const bool unmapped_source = guest_window::slot_host(rf.source_slot) == nullptr;
        const bool readers_done = reader_epochs::safe(horizon, rf.reader_stamp);
        const uint64_t age_us = now_us >= rf.retired_us ? (now_us - rf.retired_us) : 0;
        if (unmapped_source || readers_done || age_us >= kRetiredFallbackGraceUs) {
            if (!unmapped_source && !readers_done) {
                reclaim_forced_locked(st, horizon, age_us);
            }
            erase_retired_frame_locked(st, rf.va);
        } else {
            kept.push_back(rf);
        }
    }
    st.retired_frame_queue = std::move(kept);
}

// True once kRetiredSweepEpochs retirements or kRetiredSweepUs passed since the last sweep, so
// periodic sweeps stay O(1) amortized.
bool retired_frame_sweep_due_locked(const XMemState& st) {
    return st.retire_epoch >= st.last_retired_frame_sweep_epoch + kRetiredSweepEpochs ||
           steady_microseconds() >= st.last_retired_frame_sweep_us + kRetiredSweepUs;
}

struct SlabReleaseOps {
    XMemState& st;
    PhysicalPage* slab_owner(uint64_t va) const { return compact_slab_owner_locked(st, va); }
    void* host_of(uint64_t va) const { return ::playgta6::os::scarlett::host_of(va); }
    void erase_moved_home(uint64_t va) const { st.moved_homes.erase(va); }
    void sweep_safe_retired() const { sweep_safe_retired_frames_locked(st); }
    void release_slab_at(size_t idx, uint64_t base, uint64_t size) const {
        xmem_arena().release(base);
        st.virtual_committed_bytes -= std::min(st.virtual_committed_bytes, size);
        st.compact_slabs_total_bytes -= std::min(st.compact_slabs_total_bytes, size);
        st.compact_slabs.erase(st.compact_slabs.begin() + static_cast<std::ptrdiff_t>(idx));
        ++st.compact_slabs_released;
    }
};

// Releases completely empty CompactSlabs (0 mapped frames AND 0 retired frames) back to
// xmem_arena() (os/xmem_slab_evacuate.h). Caller must hold st.mutex and not RelocationScope.
size_t release_empty_compact_slabs_locked(XMemState& st) {
    SlabReleaseOps ops{st};
    return xmem_slab_evacuate::release_empty_compact_slabs(st.compact_slabs, ops);
}

// O(S) check for any CompactSlab with 0 mapped frames; sweeps safe retired frames only when a
// 0-mapped slab is blocked solely by retired frames, then releases all empty slabs.
void maybe_release_empty_compact_slabs_locked(XMemState& st) {
    SlabReleaseOps ops{st};
    xmem_slab_evacuate::maybe_release_empty_compact_slabs(
        st.compact_slabs, !st.retired_frame_queue.empty(), ops);
}

// O29: puts newly-mapped (not yet published) `page`'s bytes at `want` unless `want` is live,
// retired, or outside the pool view (or compact slabs when pool_view is deferred), or `page`'s
// bytes also serve another window slot. Never touches any live mapped host frame.
bool place_at_locked(XMemState& st, PhysicalPage& page, uint64_t want) {
    if (page.view != nullptr) {
        return false;
    }
    const uint64_t cur_pos = page_position(page);
    if (cur_pos != 0 && cur_pos == want) {
        return true;
    }
    const VirtualRegion* fr = frame_region_locked(st, page);
    const bool compact = fr != nullptr && fr->pool_view_deferred;
    if (page.window_slots.size() > 1 || !is_frame_locked(st, want, page) ||
        (!compact && st.page_slots.find(want) == st.page_slots.end()) ||
        (page.home_va != 0 && !is_frame_locked(st, page.home_va, page))) {
        return false;
    }
    if (st.retired_frames.count(want) != 0) {
        sweep_safe_retired_frames_locked(st);
        if (st.retired_frames.count(want) != 0) {
            return false;
        }
    }
    PhysicalPage* other =
        compact ? compact_slab_owner_locked(st, want) : home_owner_locked(st, want);
    if (other == &page) {
        return false;
    }
    const uint64_t ps = page.page_size;
    if (other == nullptr) {
        // Free unowned pool frame: copy (or zero-fill for a fresh deferred page) directly,
        // zero live frames touched, no swap and no throwaway GuestHeap store needed.
        if (cur_pos == 0) {
            std::memset(host_of(want), 0, static_cast<size_t>(ps));
        } else {
            std::memcpy(host_of(want), host_of(cur_pos), static_cast<size_t>(ps));
        }
        mark_mirror_locked(st, want, ps);
        if (page.home_va == 0 && page.store_va != 0) {
            default_guest_heap().free(page.store_va);
            page.store_va = 0;
        }
        set_page_home_locked(st, page, want, /*track_moved_home=*/true);
        ++st.run_moves;
        st.run_bytes_moved += ps;
        return true;
    }
    if (!other->window_slots.empty() || other->page_size != ps) {
        return false;
    }
    if (cur_pos == 0) {
        // Fresh untouched deferred-pool page replacing an unmapped occupant: evict occupant to
        // store (0 bytes if all-zero) and zero `want` directly instead of allocating a throwaway store.
        save_page_contents(*other, static_cast<const uint8_t*>(host_of(want)));
        set_page_home_locked(st, *other, 0, /*track_moved_home=*/true);
        std::memset(host_of(want), 0, static_cast<size_t>(ps));
        mark_mirror_locked(st, want, ps);
        set_page_home_locked(st, page, want, /*track_moved_home=*/true);
        ++st.run_moves;
        st.run_bytes_moved += ps;
        return true;
    }
    swap_frames_locked(st, page, *other, want);
    return true;
}

// Finds `n` consecutive free, non-retired pool frames in `frames` disjoint from `member_positions`,
// preferring a free span with headroom on both sides so subsequent adjacent maps hit
// place_at_locked instead of triggering cascading relocations. Returns 0 if no span fits.
uint64_t find_relocation_span_locked(XMemState& st,
                                     const VirtualRegion* frames,
                                     uint64_t n,
                                     uint64_t ps,
                                     const std::unordered_set<uint64_t>& member_positions,
                                     const std::unordered_set<PhysicalPage*>& member_set,
                                     size_t max_compact_slab_count = SIZE_MAX) {
    constexpr uint64_t kDesiredPad = 16;
    const uint64_t base = guest_of(frames->base);
    const uint64_t end = base + frames->size;
    uint64_t best_start = 0;
    uint64_t best_len = 0;
    uint64_t best_slab_base = 0;
    uint64_t run_start = 0;
    uint64_t run_len = 0;
    uint64_t prev = 0;

    if (frames->pool_view_deferred) {
        // For CompactSlabs, keep growth padding tight (0.5-4 MiB rightward, 0.5-2 MiB between
        // adjacent runs) so runs pack densely in 8 MiB slabs without ballooning Wasm64 linear
        // memory. Slabs are sorted by base (lowest VA first) and skipped in O(1) whenever their
        // non-mapped/non-retired frame count is smaller than `n`.
        const uint64_t right_pad = std::clamp<uint64_t>(n / 2, 8, 64);
        const uint64_t mid_left_pad = std::clamp<uint64_t>(n, 8, 32);
        const uint64_t slab_base_left_pad = std::min<uint64_t>(kDesiredPad, mid_left_pad);
        const size_t slab_limit = std::min(st.compact_slabs.size(), max_compact_slab_count);
        for (size_t si = 0; si < slab_limit; ++si) {
            const auto& slab = st.compact_slabs[si];
            const uint64_t slab_frames = slab.size / ps;
            const uint64_t blocked_frames = static_cast<uint64_t>(slab.mapped_frames) +
                                            static_cast<uint64_t>(slab.retired_frames);
            if (slab_frames < n || slab_frames - std::min(slab_frames, blocked_frames) < n) {
                continue;
            }
            auto finish_slab_run = [&]() -> uint64_t {
                if (run_len >= n) {
                    const uint64_t left_pad =
                        run_start == slab.base ? slab_base_left_pad : mid_left_pad;
                    if (run_len >= n + left_pad + right_pad) {
                        return run_start + left_pad * ps;
                    }
                    if (run_len > best_len) {
                        best_start = run_start;
                        best_len = run_len;
                        best_slab_base = slab.base;
                    }
                }
                return 0;
            };
            run_len = 0;
            for (uint64_t va = slab.base; va + ps <= slab.base + slab.size; va += ps) {
                bool free = st.retired_frames.count(va) == 0 && member_positions.count(va) == 0;
                if (free) {
                    PhysicalPage* owner = compact_slab_owner_locked(st, va);
                    if (owner != nullptr) {
                        free = owner->window_slots.empty() && owner->page_size == ps &&
                               member_set.count(owner) == 0;
                    }
                }
                if (!free) {
                    if (const uint64_t exact = finish_slab_run(); exact != 0) {
                        return exact;
                    }
                    run_len = 0;
                    continue;
                }
                if (run_len == 0) {
                    run_start = va;
                    run_len = 1;
                } else {
                    ++run_len;
                }
            }
            if (const uint64_t exact = finish_slab_run(); exact != 0) {
                return exact;
            }
        }
        if (best_len >= n) {
            const uint64_t slack = best_len - n;
            const uint64_t cap =
                best_start == best_slab_base ? slab_base_left_pad : mid_left_pad;
            const uint64_t lp = std::min<uint64_t>(slack / 4, cap);
            return best_start + lp * ps;
        }
        return 0;
    }

    auto finish_run = [&]() -> uint64_t {
        if (run_len >= n) {
            if (run_len >= n + 2 * kDesiredPad) {
                return run_start + kDesiredPad * ps;
            }
            if (run_len > best_len) {
                best_start = run_start;
                best_len = run_len;
            }
        }
        return 0;
    };

    for (auto it = st.page_slots.lower_bound(base); it != st.page_slots.end() && it->first < end; ++it) {
        const uint64_t va = it->first;
        bool free = st.retired_frames.count(va) == 0 && member_positions.count(va) == 0;
        if (free) {
            PhysicalPage* owner = home_owner_locked(st, va);
            if (owner != nullptr) {
                free = owner->window_slots.empty() && owner->page_size == ps && member_set.count(owner) == 0;
            }
        }
        if (!free) {
            if (const uint64_t exact = finish_run(); exact != 0) {
                return exact;
            }
            run_len = 0;
            continue;
        }
        if (run_len == 0 || va != prev + ps) {
            if (const uint64_t exact = finish_run(); exact != 0) {
                return exact;
            }
            run_start = va;
            run_len = 1;
        } else {
            ++run_len;
        }
        prev = va;
    }
    if (const uint64_t exact = finish_run(); exact != 0) {
        return exact;
    }
    if (best_len >= n) {
        return best_start + ((best_len - n) / 2) * ps;
    }
    return 0;
}

// Reclaims retired frames in O(R) batches instead of calling find_relocation_span_locked per
// frame (which was O(R * F * log(pool_slots)) under st.mutex!).
// Pass 0 (safe_only): sweep_safe_retired_frames_locked.
// Pass 1 (only when safe_only == false, i.e. pool/slab budget exhausted): reclaims oldest
// remaining retired frames in batches of max(n, 64) until a span of length `n` fits. A reader may
// still hold those: each counts as forced.
void reclaim_retired_frames_locked(XMemState& st,
                                   const VirtualRegion* frames,
                                   uint64_t n,
                                   uint64_t ps,
                                   const std::unordered_set<uint64_t>& member_positions,
                                   const std::unordered_set<PhysicalPage*>& member_set,
                                   bool safe_only = false) {
    if (st.retired_frame_queue.empty()) {
        return;
    }
    // Pass 0: single O(R) sweep over safe-to-reclaim frames.
    sweep_safe_retired_frames_locked(st);
    if (safe_only || st.retired_frame_queue.empty()) {
        return;
    }
    if (find_relocation_span_locked(st, frames, n, ps, member_positions, member_set) != 0) {
        return;
    }
    // Pass 1: bounded fallback when pool/budget is full or CompactSlabs crossed the reclaim
    // threshold — reclaims oldest non-pinned retired frames in at most kMaxPass1Probes batches
    // (total O(R) queue pops + <= 4 span scans), preserving any frame whose source slot currently
    // overlaps another thread's active WritePin.
    constexpr size_t kMaxPass1Probes = 4;
    const size_t total_queued = st.retired_frame_queue.size();
    size_t chunk = std::max<size_t>(
        std::max<size_t>(static_cast<size_t>(n), size_t{256}),
        (total_queued + kMaxPass1Probes - 1) / kMaxPass1Probes);
    std::deque<XMemState::RetiredFrame> kept_pinned;
    const reader_epochs::Horizon horizon = reader_epochs::horizon();
    const uint64_t now_us = steady_microseconds();
    for (size_t probe = 0; probe < kMaxPass1Probes && !st.retired_frame_queue.empty(); ++probe) {
        size_t erased = 0;
        const size_t target =
            (probe + 1 == kMaxPass1Probes) ? st.retired_frame_queue.size() : chunk;
        while (!st.retired_frame_queue.empty() && erased < target) {
            const auto rf = st.retired_frame_queue.front();
            st.retired_frame_queue.pop_front();
            if (st.retired_frames.count(rf.va) == 0) {
                continue;
            }
            if (rf.source_slot != 0 &&
                guest_window::has_other_thread_write_pin(rf.source_slot, rf.source_slot + ps - 1)) {
                kept_pinned.push_back(rf);
                continue;
            }
            if (erase_retired_frame_locked(st, rf.va)) {
                if (!reader_epochs::safe(horizon, rf.reader_stamp)) {
                    reclaim_forced_locked(st, horizon, now_us >= rf.retired_us ? now_us - rf.retired_us : 0);
                }
                ++erased;
            }
        }
        if (erased != 0 &&
            find_relocation_span_locked(st, frames, n, ps, member_positions, member_set) != 0) {
            break;
        }
        if (chunk <= total_queued) {
            chunk *= 2;
        }
    }
    if (!kept_pinned.empty()) {
        for (auto it = kept_pinned.rbegin(); it != kept_pinned.rend(); ++it) {
            st.retired_frame_queue.push_front(*it);
        }
    }
}

enum class OverLimitReclaimResult { Done, Grow, NeedWaitEpoch };

// Compact slabs are over the reclaim threshold and no span is free. Reuses the retired frames every
// reader passed; when an online reader still lags behind the newest retirement, bubbles
// NeedWaitEpoch out to map_slots() so wait_past_unlocked() can wait with st.mutex dropped (no
// self-deadlock against readers blocked trying to enter XMemMapPhysicalPages). Forces reuse only
// while the retired-frame backlog is over g_retired_over_limit_cap_bytes; otherwise returns Grow.
OverLimitReclaimResult reclaim_over_limit_locked(
    XMemState& st,
    const VirtualRegion* frames,
    uint64_t n,
    uint64_t ps,
    const std::unordered_set<uint64_t>& member_positions,
    const std::unordered_set<PhysicalPage*>& member_set,
    uint64_t* start,
    uint64_t* wait_epoch = nullptr,
    bool allow_epoch_wait = true) {
    // Newest retirement first: once every reader passed it, they passed all of them.
    uint64_t newest = 0;
    for (auto it = st.retired_frame_queue.rbegin(); it != st.retired_frame_queue.rend(); ++it) {
        if (it->reader_stamp != 0) {
            newest = it->reader_stamp;
            break;
        }
    }
    if (newest != 0) {
        const reader_epochs::Horizon h = reader_epochs::horizon();
        if (reader_epochs::safe(h, newest)) {
            reclaim_retired_frames_locked(st, frames, n, ps, member_positions, member_set,
                                          /*safe_only=*/true);
            *start = find_relocation_span_locked(st, frames, n, ps, member_positions, member_set);
            if (*start != 0) {
                return OverLimitReclaimResult::Done;
            }
        } else if (allow_epoch_wait && wait_epoch != nullptr &&
                   (h.lagging_slot != st.over_limit_wait.stuck_slot ||
                    h.epoch != st.over_limit_wait.stuck_epoch)) {
            *wait_epoch = newest;
            return OverLimitReclaimResult::NeedWaitEpoch;
        }
    }
    const uint64_t backlog = static_cast<uint64_t>(st.retired_frames.size()) * ps;
    if (backlog <= g_retired_over_limit_cap_bytes.load(std::memory_order_relaxed)) {
        return OverLimitReclaimResult::Grow;
    }
    reclaim_retired_frames_locked(st, frames, n, ps, member_positions, member_set,
                                  /*safe_only=*/false);
    *start = find_relocation_span_locked(st, frames, n, ps, member_positions, member_set);
    return OverLimitReclaimResult::Done;
}

enum class RelocateResult { Ok, Failed, NeedWaitPin, NeedWaitEpoch };

// O29: merging runs without in-place live-page corruption. Copies the pages of the window run
// [first, first + n slots) into `n` consecutive unmapped, non-retired frames of their pool view
// (or CompactSlabs when pool_view is deferred) FIRST, then atomically publishes all `n`
// window-table entries together via map_slots_batch and retires the old live frames so concurrent
// readers holding cached host pointers / deltas never observe torn or wrong-page bytes.
// All arena/GuestHeap allocations (CompactSlab growth and evicting unmapped target occupants)
// happen BEFORE acquiring guest_window::RelocationScope, so no VirtualMemoryArena or GuestHeap
// lock is ever acquired while RelocationScope is held.
RelocateResult relocate_run_locked(XMemState& st,
                                   uint64_t first,
                                   uint64_t n,
                                   uint64_t ps,
                                   uint64_t new_va,
                                   uint64_t* wait_pin_first = nullptr,
                                   uint64_t* wait_pin_last = nullptr,
                                   uint64_t* wait_epoch = nullptr,
                                   bool allow_epoch_wait = true,
                                   size_t max_compact_slab_count = SIZE_MAX,
                                   bool allow_slab_grow = true) {
    std::vector<PhysicalPage*> members;
    std::vector<uint64_t> old_pos;
    members.reserve(static_cast<size_t>(n));
    old_pos.reserve(static_cast<size_t>(n));
    std::unordered_set<PhysicalPage*> member_set;
    std::unordered_set<uint64_t> member_positions;
    const VirtualRegion* frames = nullptr;
    const uint64_t run_end = first + n * ps;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t slot_va = first + i * ps;
        PhysicalPage* m = window_page_locked(st, slot_va);
        if (m == nullptr || m->view != nullptr || m->page_size != ps || !member_set.insert(m).second) {
            return RelocateResult::Failed;
        }
        // A page mapped at multiple window slots can still be relocated if all of its other slots
        // are isolated (no mapped neighbours and outside this run); otherwise moving it would
        // break another contiguous run (or cannot make a page host-adjacent to itself).
        if (m->window_slots.size() != 1) {
            for (const uint64_t other_slot : m->window_slots) {
                if (other_slot == slot_va) {
                    continue;
                }
                if (other_slot >= first && other_slot < run_end) {
                    return RelocateResult::Failed;
                }
                if (window_neighbour_locked(st, other_slot, -static_cast<int64_t>(ps)) != nullptr ||
                    window_neighbour_locked(st, other_slot, static_cast<int64_t>(ps)) != nullptr) {
                    return RelocateResult::Failed;
                }
            }
        }
        const VirtualRegion* r = frame_region_locked(st, *m);
        const bool home_ok =
            m->home_va == 0 ||
            (r != nullptr && r->pool_view_deferred
                 ? find_compact_slab_locked(st, m->home_va) != nullptr
                 : st.region_containing_locked(m->home_va, 1) == r);
        if (r == nullptr || (frames != nullptr && r != frames) || !home_ok) {
            return RelocateResult::Failed;
        }
        uint64_t pos = page_position(*m);
        if (pos == 0 && (slot_va != new_va || m->window_slots.size() > 1)) {
            if (page_bytes_locked(*m) == nullptr) {
                return RelocateResult::Failed;
            }
            pos = page_position(*m);
        }
        frames = r;
        members.push_back(m);
        old_pos.push_back(pos);
        if (pos != 0) {
            member_positions.insert(pos);
        }
    }

    // Keep stale retired frames from accumulating and fragmenting CompactSlabs (O(1) amortized:
    // rate-limited by retired_frame_sweep_due_locked).
    if (allow_slab_grow && frames->pool_view_deferred &&
        st.retired_frame_queue.size() > kRetiredSweepEpochs * 4 &&
        retired_frame_sweep_due_locked(st)) {
        sweep_safe_retired_frames_locked(st);
        release_empty_compact_slabs_locked(st);
    }

    // When the run grows rightward through one map_slots call (the title mapping a large allocation
    // with one XMemMapPhysicalPagesScatter), make room for the pages still to come so they land
    // next to it by place_at_locked. Otherwise the run outgrows its headroom every ~64 pages and is
    // copied whole each time: quadratic (a 128 MiB run copied ~2.8 GiB and held the lock ~1 s).
    const uint64_t span_n =
        new_va == first + (n - 1) * ps && st.run_grow_pages != 0 ? n + st.run_grow_pages : n;
    uint64_t start = find_relocation_span_locked(
        st, frames, span_n, ps, member_positions, member_set, max_compact_slab_count);
    if (start == 0) {
        reclaim_retired_frames_locked(st, frames, span_n, ps, member_positions, member_set,
                                      /*safe_only=*/frames->pool_view_deferred);
        start = find_relocation_span_locked(
            st, frames, span_n, ps, member_positions, member_set, max_compact_slab_count);
    }
    bool over_limit_grow = false;
    if (start == 0 && allow_slab_grow && frames->pool_view_deferred) {
        // Above the reclaim-before-grow threshold (1.5 GiB default), reuse the retired frames the
        // readers passed BEFORE allocating a brand-new CompactSlab from xmem_arena(), and grow past
        // the threshold rather than reuse one a reader may still hold (reclaim_over_limit_locked).
        const uint64_t reclaim_threshold =
            g_compact_slab_reclaim_threshold_bytes.load(std::memory_order_relaxed);
        if (st.compact_slabs_total_bytes >= reclaim_threshold && !st.retired_frame_queue.empty()) {
            const OverLimitReclaimResult orr = reclaim_over_limit_locked(
                st, frames, span_n, ps, member_positions, member_set, &start,
                wait_epoch, allow_epoch_wait);
            if (orr == OverLimitReclaimResult::NeedWaitEpoch) {
                return RelocateResult::NeedWaitEpoch;
            }
            over_limit_grow = (orr == OverLimitReclaimResult::Grow);
        }
    }
    if (start == 0 && allow_slab_grow && frames->pool_view_deferred) {
        // Before allocating a new slab from xmem_arena(), release any completely empty slabs so
        // their lower VA ranges can coalesce and be reused instead of pushing linear memory higher.
        release_empty_compact_slabs_locked(st);

        // Grow bottom-up compact frame slabs on demand with tight headroom (minimum 8 MiB slab,
        // extra headroom capped at +4 MiB, and total compact_slabs strictly bounded by frames->size).
        constexpr uint64_t kMinCompactSlabBytes = uint64_t{8} << 20;       // 8 MiB (128 x 64 KiB)
        constexpr uint64_t kMaxCompactSlabExtraBytes = uint64_t{4} << 20;  // cap headroom at +4 MiB
        const uint64_t run_bytes = span_n * ps;
        const uint64_t extra_bytes =
            std::min<uint64_t>(run_bytes / 2 + (uint64_t{1} << 20), kMaxCompactSlabExtraBytes);
        const uint64_t want_bytes =
            align_up_u64(std::max(kMinCompactSlabBytes, run_bytes + extra_bytes), kXMemPageSize64K);
        const uint64_t total_compact = st.compact_slabs_total_bytes;
        const uint64_t budget_left = frames->size > total_compact ? frames->size - total_compact : 0;
        const uint64_t alloc_bytes =
            budget_left >= run_bytes ? std::min(want_bytes, align_down(budget_left, kXMemPageSize64K)) : 0;
        if (alloc_bytes >= run_bytes) {
            uint64_t slab_bytes = alloc_bytes;
            uint64_t slab_va = xmem_arena().virtual_alloc(
                0, slab_bytes, kMemReserve | kMemCommit, PageProtect::ReadWrite);
            if (slab_va == 0 && slab_bytes > run_bytes) {
                // Arena headroom is tight: first try reclaiming remaining retired frames and
                // releasing any empty slabs before falling back to an exact-fit run_bytes slab.
                reclaim_retired_frames_locked(st, frames, span_n, ps, member_positions, member_set,
                                              /*safe_only=*/false);
                start = find_relocation_span_locked(st, frames, span_n, ps, member_positions, member_set);
                if (start == 0) {
                    release_empty_compact_slabs_locked(st);
                    const uint64_t post_budget_left =
                        frames->size > st.compact_slabs_total_bytes
                            ? frames->size - st.compact_slabs_total_bytes
                            : 0;
                    slab_bytes = align_up_u64(run_bytes, kXMemPageSize64K);
                    if (slab_bytes <= post_budget_left) {
                        slab_va = xmem_arena().virtual_alloc(
                            0, slab_bytes, kMemReserve | kMemCommit, PageProtect::ReadWrite);
                    }
                }
            }
            if (slab_va != 0) {
                if (over_limit_grow) {
                    ++st.over_limit_grows;
                }
                insert_compact_slab_locked(st, slab_va, slab_bytes);
                st.virtual_committed_bytes += slab_bytes;
                st.update_peak_locked();
                start = find_relocation_span_locked(st, frames, span_n, ps, member_positions, member_set);
            }
        }
        if (start == 0) {
            reclaim_retired_frames_locked(st, frames, span_n, ps, member_positions, member_set,
                                          /*safe_only=*/false);
            start = find_relocation_span_locked(st, frames, span_n, ps, member_positions, member_set);
        }
    }
    if (start == 0 && span_n != n) {
        start = find_relocation_span_locked(
            st, frames, n, ps, member_positions, member_set, max_compact_slab_count);
    }
    if (start == 0) {
        return RelocateResult::Failed;
    }

    // Step 1 (before RelocationScope): Evict unmapped pages currently owning [start, start + n*ps)
    // to their own stores (0 bytes allocated when all-zero), NEVER touching any live source frame
    // in `old_pos`. Because all evicted pages have window_slots.empty(), doing this before
    // try_begin avoids calling GuestHeap::alloc / xmem_arena() while RelocationScope is held.
    uint64_t extra_bytes_moved = 0;
    const bool deferred_frames = frames->pool_view_deferred;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t want = start + i * ps;
        PhysicalPage* other =
            deferred_frames ? compact_slab_owner_locked(st, want) : home_owner_locked(st, want);
        if (other != nullptr) {
            save_page_contents(*other, static_cast<const uint8_t*>(host_of(want)));
            if (other->store_va != 0) {
                extra_bytes_moved += ps;
            }
            set_page_home_locked(st, *other, 0, /*track_moved_home=*/true);
        }
    }

    // Acquire RelocationScope only after all VirtualMemoryArena / GuestHeap allocations have
    // completed so no arena or heap lock is ever taken while RelocationScope is active.
    const uint64_t last_inclusive = first + n * ps - 1;
    guest_window::RelocationScope relocation_scope;
    if (!relocation_scope.try_begin(first, last_inclusive)) {
        if (wait_pin_first != nullptr) {
            *wait_pin_first = first;
        }
        if (wait_pin_last != nullptr) {
            *wait_pin_last = last_inclusive;
        }
        return RelocateResult::NeedWaitPin;
    }

    // Step 2: Copy ALL `n` pages (or zero-fill an unbacked newly-mapped deferred page) into the
    // contiguous target span BEFORE modifying any window table entry. Every existing live frame
    // in `old_pos` remains 100% intact and untouched.
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t want = start + i * ps;
        const uint64_t src_pos = old_pos[static_cast<size_t>(i)];
        if (src_pos == 0) {
            std::memset(host_of(want), 0, static_cast<size_t>(ps));
        } else {
            std::memcpy(host_of(want), host_of(src_pos), static_cast<size_t>(ps));
        }
        mark_mirror_locked(st, want, ps);
    }

    // Step 3: Update metadata and retire previously-live source frames/stores, then publish ALL
    // window slots of the relocated run atomically in one locked batch (non-alias slots first).
    std::vector<guest_window::SlotMapping> batch;
    batch.reserve(static_cast<size_t>(n));
    std::vector<guest_window::SlotMapping> alias_batch;
    std::vector<uint64_t> free_stores_after_scope;
    const uint64_t now_us = steady_microseconds();
    uint64_t batch_retire_epoch = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t slot_va = first + i * ps;
        const uint64_t want = start + i * ps;
        PhysicalPage* m = members[static_cast<size_t>(i)];
        const bool was_live = slot_va != new_va || m->window_slots.size() > 1;
        const uint64_t prev_home = m->home_va;
        if (prev_home == 0 && m->store_va != 0) {
            if (was_live) {
                retire_store_locked(st, m->store_va, slot_va);
            } else {
                free_stores_after_scope.push_back(m->store_va);
            }
            m->store_va = 0;
        }
        set_page_home_locked(st, *m, want, /*track_moved_home=*/true);
        if (prev_home != 0 && was_live) {
            if (batch_retire_epoch == 0) {
                batch_retire_epoch = ++st.retire_epoch;
            }
            add_retired_frame_locked(st, prev_home, slot_va, batch_retire_epoch, now_us);
        }
        void* const new_host = host_of(want);
        for (const uint64_t s : m->window_slots) {
            if (s >= guest_window::kRuntimeRangeBase) {
                alias_batch.push_back({s, new_host, true});
            } else {
                batch.push_back({s, new_host, false});
            }
        }
    }
    batch.insert(batch.end(), alias_batch.begin(), alias_batch.end());
    guest_window::map_slots_batch(batch.data(), batch.size());
    stamp_retirements_locked(st);
    relocation_scope.end();
    if (xmem_ring::active()) {
        // #2419: bytes of the old frame that differ from the new one right after the switch: a store
        // made through the old mapping after the copy (lost), or one already made through the new one.
        for (uint64_t i = 0; i < n; ++i) {
            const uint64_t src_pos = old_pos[static_cast<size_t>(i)];
            const auto* old_bytes = static_cast<const uint8_t*>(src_pos != 0 ? host_of(src_pos) : nullptr);
            const auto* new_bytes = static_cast<const uint8_t*>(host_of(start + i * ps));
            uint64_t differ = 0;
            if (old_bytes != nullptr) {
                for (uint64_t k = 0; k < ps; ++k) {
                    differ += old_bytes[k] != new_bytes[k] ? 1 : 0;
                }
            }
            const uint64_t slot_va = first + i * ps;
            xmem_ring::record(xmem_ring::Kind::Reloc, slot_va, reinterpret_cast<uintptr_t>(old_bytes),
                              reinterpret_cast<uintptr_t>(new_bytes), differ, slot_va, ps);
        }
    }

    for (const uint64_t store_va : free_stores_after_scope) {
        default_guest_heap().free(store_va);
    }
    if (allow_slab_grow && deferred_frames && st.compact_slabs.size() > 1) {
        release_empty_compact_slabs_locked(st);
    }

    st.run_moves += n;
    st.run_bytes_moved += n * ps + extra_bytes_moved;
    ++st.run_relocations;
    return RelocateResult::Ok;
}

// Downward compact-slab evacuation adapter (os/xmem_slab_evacuate.h). Drains high-VA slabs
// strictly downward when compact_slabs exceed soft_limit_bytes, keeping per-call work bounded.
void evacuate_high_compact_slabs_locked(XMemState& st, uint64_t soft_limit_bytes) {
    struct EvacOps : SlabReleaseOps {
        uint64_t total_slab_bytes() const { return st.compact_slabs_total_bytes; }
        bool is_frame_free(uint64_t va) const {
            return st.retired_frames.count(va) == 0 && compact_slab_owner_locked(st, va) == nullptr;
        }
        void unhome_zero_page(PhysicalPage* owner) const {
            if (owner->store_va != 0) {
                default_guest_heap().free(owner->store_va);
                owner->store_va = 0;
            }
            set_page_home_locked(st, *owner, 0, /*track_moved_home=*/true);
        }
        void set_page_home(PhysicalPage* owner, uint64_t dst_va) const {
            set_page_home_locked(st, *owner, dst_va, /*track_moved_home=*/true);
        }
        PhysicalPage* window_neighbour(uint64_t va, int64_t delta) const {
            return window_neighbour_locked(st, va, delta);
        }
        PhysicalPage* window_page(uint64_t va) const { return window_page_locked(st, va); }
        xmem_slab_evacuate::LiveRelocStatus relocate_live_run_downward(
            uint64_t run_first, uint64_t run_len, size_t donor_idx) const {
            const RelocateResult rr = relocate_run_locked(
                st, run_first, run_len, kXMemPageSize64K, UINT64_MAX,
                nullptr, nullptr, nullptr, /*allow_epoch_wait=*/false,
                /*max_compact_slab_count=*/donor_idx, /*allow_slab_grow=*/false);
            if (rr == RelocateResult::Ok) {
                return xmem_slab_evacuate::LiveRelocStatus::Ok;
            }
            return rr == RelocateResult::NeedWaitPin
                       ? xmem_slab_evacuate::LiveRelocStatus::NeedWaitPin
                       : xmem_slab_evacuate::LiveRelocStatus::Failed;
        }
    } ops{{st}};

    const auto res = xmem_slab_evacuate::run_downward_evacuation_pass(
        st.compact_slabs, soft_limit_bytes, st.slab_reclaim_descs, st.slab_evac_runs,
        st.slab_reclaim_plan, st.slab_reclaim_telemetry, ops);
    if (res.made_progress()) {
        st.last_evac_slab_count = 0;
        st.last_evac_soft_limit = 0;
    } else {
        st.last_evac_slab_count = st.compact_slabs.size();
        st.last_evac_soft_limit = soft_limit_bytes;
    }
}

enum class KeepResult { Ok, Relocated, NeedWaitPin, NeedWaitEpoch };

// O29: window-centric placement. Under the translated window (and mirrored reservations in
// [kRuntimeRangeBase, kWindowBase + kWindowMaxSize)) a slot aliases its page's bytes, so two
// adjacent slots are host-contiguous only when their pages' bytes are. `page` was just mapped at
// window slot `va` (already listed in its window_slots, not yet published in window_table). Runs
// on either side are contiguous already (this keeps them so), so `page`'s bytes must sit right
// after the left run's last page and right before the right run's first: placed there without
// touching live frames when possible, else the whole merged run is copied to fresh unmapped frames
// and switched over atomically while retiring the old live frames. Active only while contiguous
// runs are required.
KeepResult keep_window_run_locked(XMemState& st,
                                  uint64_t va,
                                  PhysicalPage& page,
                                  uint64_t* wait_pin_first = nullptr,
                                  uint64_t* wait_pin_last = nullptr,
                                  uint64_t* wait_epoch = nullptr,
                                  bool allow_epoch_wait = true) {
    // Only code lifted with contiguous runs needs it: moving pages leaves the pool view's VAs
    // naming other pages' bytes (the title never reads its pool view, os/xmem_windows.h), which
    // the plain windowed model has no reason to accept.
    if (!guest_window::contiguous_runs_required()) {
        return KeepResult::Ok;
    }
    struct Keeping {
        XMemState& st;
        explicit Keeping(XMemState& s) : st(s) { st.keeping_runs = true; }
        ~Keeping() { st.keeping_runs = false; }
    } keeping(st);
    const uint64_t ps = page.page_size;
    PhysicalPage* left = window_neighbour_locked(st, va, -static_cast<int64_t>(ps));
    PhysicalPage* right = window_neighbour_locked(st, va, static_cast<int64_t>(ps));
    if (left == nullptr && right == nullptr) {
        return KeepResult::Ok;
    }
    if (left != nullptr) {
        page_bytes_locked(*left);
    }
    if (right != nullptr) {
        page_bytes_locked(*right);
    }
    const uint64_t want = left != nullptr ? page_position(*left) + ps : page_position(*right) - ps;
    const bool sides_line_up = left == nullptr || right == nullptr || page_position(*right) == page_position(*left) + 2 * ps;
    if (sides_line_up && page_position(page) != 0 && page_position(page) == want) {
        ++st.run_kept;
        return KeepResult::Ok;
    }
    if (sides_line_up && ps == kXMemPageSize64K && place_at_locked(st, page, want)) {
        return KeepResult::Ok;
    }
    // Merge: move the whole run around `va` to fresh unmapped frames.
    uint64_t first = va;
    while (window_neighbour_locked(st, first, -static_cast<int64_t>(ps)) != nullptr) {
        first -= ps;
    }
    uint64_t last = va;
    while (window_neighbour_locked(st, last, static_cast<int64_t>(ps)) != nullptr) {
        last += ps;
    }
    if (ps == kXMemPageSize64K) {
        const RelocateResult rr = relocate_run_locked(
            st, first, (last - first) / ps + 1, ps, va, wait_pin_first, wait_pin_last,
            wait_epoch, allow_epoch_wait);
        if (rr == RelocateResult::Ok) {
            return KeepResult::Relocated;
        }
        if (rr == RelocateResult::NeedWaitPin) {
            return KeepResult::NeedWaitPin;
        }
        if (rr == RelocateResult::NeedWaitEpoch) {
            return KeepResult::NeedWaitEpoch;
        }
    }
    ++st.run_breaks;
    if (va < guest_window::kRuntimeRangeBase) {
        guest_window::contiguity_violation(va);
    }
    return KeepResult::Ok;
}

enum class MapResult { Ok, Failed, NeedWaitPin, NeedWaitEpoch };

// The mapped slot of a mirrored MEM_PHYSICAL reservation whose window slots show the slot's own
// arena memory, holding its page's bytes (the page's home): what an in-place remap starts from.
const PhysicalPage* mirrored_home_locked(XMemState& st, uint64_t va, const VirtualRegion* region) {
    if (region == nullptr || region->committed || region->phantom || region->translated || region->shared) {
        return nullptr;
    }
    const uint64_t w = mirror_window_va_locked(st, va);
    const auto sit = w != 0 ? st.page_slots.find(va) : st.page_slots.end();
    if (sit == st.page_slots.end()) {
        return nullptr;
    }
    const auto pit = st.physical_pages.find(sit->second);
    if (pit == st.physical_pages.end()) {
        return nullptr;
    }
    const PhysicalPage& old = *pit->second;
    const bool primary = std::find(old.window_slots.begin(), old.window_slots.end(), w) == old.window_slots.end();  // not an alias slot
    return old.home_va == va && primary ? &old : nullptr;
}

// Whether mapping `page` at slot `va` of `region` replaces the page there in place
// (docs/XMEM_REMAP.md): the slot is the primary mirrored slot of a MEM_PHYSICAL reservation (its
// window slots show the slot's own arena memory), another page of the same size lives there (its
// home), and `page` lives nowhere else, so its bytes are copied into that memory. Then the memory
// stays committed and the window slots stay shown across the remap and the new bytes are copied
// over the old ones under the arena lock: the title's own loads (window table, no lock) see the
// old or the new page, never the trap delta or a page committed again but not filled yet.
bool has_translated_window_slot(const PhysicalPage& page) {
    for (const uint64_t slot : page.window_slots) {
        if (slot < guest_window::kRuntimeRangeBase) {
            return true;
        }
    }
    return false;
}

bool remap_in_place_locked(XMemState& st, uint64_t va, const PhysicalPage& page, const VirtualRegion* region) {
    if (page.home_va != 0 || page.view != nullptr || is_deferred_pool_page_locked(st, page) ||
        has_translated_window_slot(page)) {
        return false;
    }
    const PhysicalPage* old = mirrored_home_locked(st, va, region);
    return old != nullptr && old != &page && old->page_size == page.page_size;
}

// Maps `page` at slot `va` (guest VA); the caller validated the page and holds the lock.
MapResult map_slot_locked(XMemState& st,
                          uint64_t va,
                          PhysicalPage& page,
                          uint64_t* wait_pin_first = nullptr,
                          uint64_t* wait_pin_last = nullptr,
                          uint64_t* wait_epoch = nullptr,
                          bool allow_epoch_wait = true) {
    const uint64_t ps = page.page_size;
    if ((va % std::min<uint64_t>(ps, kXMemPageSize64K)) != 0) {
        return MapResult::Failed;
    }
    VirtualRegion* region = st.region_containing_locked(va, ps);
    const bool in_block = region == nullptr && st.block_containing_locked(va, ps) != 0;
    if (region == nullptr && !in_block) {
        return MapResult::Failed;
    }
    if (mirrored_home_locked(st, va, region) == &page) {
        return MapResult::Ok;  // already shown there: remapping it changes nothing (as on the console)
    }
    const bool in_place = remap_in_place_locked(st, va, page, region);
    if (xmem_ring::active()) {
        const uint64_t w = guest_window::in_window(va) ? va : mirror_window_va_locked(st, va);
        xmem_ring::record(xmem_ring::Kind::XMap, va, w, page.handle,
                          xmem_ring::kShapeLocked | (in_place ? xmem_ring::kShapeInPlace : 0), w, ps);
    }
    unmap_slot_locked(st, va, in_place);
    st.page_slots[va] = page.handle;
    ++page.mapped_slots;
    st.mapped_physical_bytes += ps;
    if (region != nullptr && region->phantom) {
        return MapResult::Ok;  // address only: no bytes move
    }
    if (region != nullptr && region->translated) {
        // R19: the window slot aliases the page's bytes (its home or store) through the table.
        // Defer page_bytes_locked until after keep_window_run_locked so fresh deferred-pool pages
        // placed into a CompactSlab skip allocating and freeing a throwaway 64 KiB GuestHeap store.
        page_push_window_slot_locked(st, page, va);
        const KeepResult keep = keep_window_run_locked(
            st, va, page, wait_pin_first, wait_pin_last, wait_epoch, allow_epoch_wait);
        if (keep == KeepResult::NeedWaitPin || keep == KeepResult::NeedWaitEpoch) {
            page_pop_window_slot_locked(st, page);
            st.page_slots.erase(va);
            --page.mapped_slots;
            st.mapped_physical_bytes -= ps;
            return keep == KeepResult::NeedWaitPin ? MapResult::NeedWaitPin
                                                   : MapResult::NeedWaitEpoch;
        }
        if (keep != KeepResult::Relocated) {
            uint8_t* bytes = page_bytes_locked(page);
            if (bytes == nullptr) {
                page_pop_window_slot_locked(st, page);
                st.page_slots.erase(va);
                --page.mapped_slots;
                st.mapped_physical_bytes -= ps;
                return MapResult::Failed;
            }
            if (page.window_slots.size() > 1 && ps == kXMemPageSize64K) {
                // Re-publish primary translated slot(s) before mirrored alias slot(s) in one
                // batch so guest_window::alias_groups always links both regardless of map order.
                std::vector<guest_window::SlotMapping> batch;
                batch.reserve(page.window_slots.size());
                for (const uint64_t s : page.window_slots) {
                    if (s < guest_window::kRuntimeRangeBase) {
                        batch.push_back({s, bytes, false});
                    }
                }
                for (const uint64_t s : page.window_slots) {
                    if (s >= guest_window::kRuntimeRangeBase) {
                        batch.push_back({s, bytes, true});
                    }
                }
                guest_window::map_slots_batch(batch.data(), batch.size());
            } else {
                map_window_page(va, bytes, ps, false);
            }
        }
        xmem_windows::note_cpu_window_mapping(static_cast<int64_t>(ps));
        note_cpu_window_map_locked(st, va, page, *region);
        return MapResult::Ok;
    }
    // O36: the page already lives at another real slot (or is already shown in a translated/window
    // slot, or belongs to a deferred pool view) and this slot belongs to a mirrored reservation:
    // its window VA shows those bytes (one copy, aliased as on the console), and keeps contiguous
    // runs under --contiguous-runs just like the primary translated CPU window.
    if ((page.home_va != 0 && page.home_va != va) || is_deferred_pool_page_locked(st, page) ||
        has_translated_window_slot(page)) {
        if (const uint64_t w = mirror_window_va_locked(st, va)) {
            page_push_window_slot_locked(st, page, w);
            const KeepResult keep = keep_window_run_locked(
                st, w, page, wait_pin_first, wait_pin_last, wait_epoch, allow_epoch_wait);
            if (keep == KeepResult::NeedWaitPin || keep == KeepResult::NeedWaitEpoch) {
                page_pop_window_slot_locked(st, page);
                st.page_slots.erase(va);
                --page.mapped_slots;
                st.mapped_physical_bytes -= ps;
                return keep == KeepResult::NeedWaitPin ? MapResult::NeedWaitPin
                                                       : MapResult::NeedWaitEpoch;
            }
            if (keep != KeepResult::Relocated) {
                uint8_t* bytes = page_bytes_locked(page);
                if (bytes == nullptr) {
                    page_pop_window_slot_locked(st, page);
                    st.page_slots.erase(va);
                    --page.mapped_slots;
                    st.mapped_physical_bytes -= ps;
                    return MapResult::Failed;
                }
                map_window_page(w, bytes, ps, true);
            }
            ++st.alias_slots;
            return MapResult::Ok;
        }
    }
    // O36: a shared reservation (native): the slot is a view of the page's shared memory object,
    // one memory for every address the page is mapped at.
    if (region != nullptr && region->shared) {
        uint8_t* bytes = (ps % kXMemPageSize64K) == 0 ? shared_bytes_locked(st, page) : nullptr;
        if (bytes == nullptr || !xmem_arena().map_shared(va, page.shared, ps)) {
            st.page_slots.erase(va);
            --page.mapped_slots;
            st.mapped_physical_bytes -= ps;
            return MapResult::Failed;
        }
        if (page.mapped_slots > 1) {
            ++st.alias_slots;
        }
        if (page.pool_va == 0) {
            page.pool_va = va;
        }
        if (region->cpu_window) {
            xmem_windows::note_cpu_window_mapping(static_cast<int64_t>(ps));
            note_cpu_window_map_locked(st, va, page, *region);
        }
        retarget_window_slots_locked(page);
        return MapResult::Ok;
    }
    if (region != nullptr && region->pool_view_deferred) {
        // Wasm64: defer committing the 3.88 GiB streaming page pool view. Guest code never
        // dereferences pool_view directly (xmem_windows.h:26); active pages materialize on demand
        // into bottom-up GuestHeap stores and CompactSlabs when mapped into the CPU window.
        if (page.pool_va == 0) {
            page.pool_va = va;
        }
        if (region->cpu_window) {
            xmem_windows::note_cpu_window_mapping(static_cast<int64_t>(ps));
            note_cpu_window_map_locked(st, va, page, *region);
        }
        return MapResult::Ok;
    }
    // O36: a slot committed just now reads as zero already (the arena zero-fills fresh commits;
    // in the browser untouched linear memory is zero): zeroing it again would make every mapped
    // page resident, e.g. the whole multi-GiB pool view the title maps once at startup.
    bool fresh_zero = false;
    if (region != nullptr && !region->committed && !in_place) {  // in place: still committed, counted
        PageProtect pp = PageProtect::ReadWrite;
        xmem_protect(region->protect, pp);
        if (pp == PageProtect::NoAccess) {
            pp = PageProtect::ReadWrite;
        }
        uint64_t newly = 0;
        if (!xmem_arena().commit(va, ps, pp, &newly)) {
            st.page_slots.erase(va);
            --page.mapped_slots;
            st.mapped_physical_bytes -= ps;
            return MapResult::Failed;
        }
        st.virtual_committed_bytes += ps;
        fresh_zero = newly == ps;
    }
    erase_retired_frame_locked(st, va);
    auto* dst = static_cast<uint8_t*>(host_of(va));
    if (page.view != nullptr) {
        // O36: the page lives in its shared memory object: this arena slot gets a copy.
        std::memcpy(dst, page.view, static_cast<size_t>(ps));
        ++st.alias_conflicts;
        if (page.pool_va == 0) {
            page.pool_va = va;
        }
        if (const uint64_t w = mirror_window_va_locked(st, va)) {
            map_window_page(w, dst, ps, false);
        }
        return MapResult::Ok;
    }
    uint64_t old_store = 0;
    if (page.home_va != 0 && page.home_va != va) {
        std::memcpy(dst, host_of(page.home_va), static_cast<size_t>(ps));
        ++st.alias_conflicts;
    } else if (page.store_va != 0) {
        // In place: the old bytes are overwritten under the arena lock (whole for locked readers).
        if (!in_place || !xmem_arena().fill_committed(va, host_of(page.store_va), static_cast<size_t>(ps))) {
            std::memcpy(dst, host_of(page.store_va), static_cast<size_t>(ps));
        }
        old_store = page.store_va;
        page.store_va = 0;
    } else if (page.home_va == 0 && !fresh_zero) {
        if (!in_place || !xmem_arena().fill_committed(va, nullptr, static_cast<size_t>(ps))) {
            zero_host_range(dst, ps);
        }
        ++st.zero_fills;
    }
    if (page.pool_va == 0) {
        page.pool_va = va;
    }
    set_page_home_locked(st, page, va, /*track_moved_home=*/false);
    if (const uint64_t w = mirror_window_va_locked(st, va)) {
        // Publish primary mirrored slot(s) BEFORE retargeting alias slots so s.reverse[dst] is set.
        map_window_page(w, dst, ps, false);
        if (guest_window::contiguous_runs_required() && !st.keeping_runs) {
            const bool left_ok = guest_window::slot_host(w - ps) == nullptr ||
                                 static_cast<uint8_t*>(guest_window::slot_host(w - ps)) + ps == dst;
            const bool right_ok = guest_window::slot_host(w + ps) == nullptr ||
                                  static_cast<uint8_t*>(guest_window::slot_host(w + ps)) == dst + ps;
            if (!left_ok || !right_ok) {
                // Mirrored reservations can legitimately mix primary mappings with adjacent alias
                // or 2 MiB mappings; record the break without fatally aborting the guest.
                ++st.run_breaks;
            }
        }
    }
    if (region != nullptr && region->cpu_window) {
        xmem_windows::note_cpu_window_mapping(static_cast<int64_t>(ps));
        note_cpu_window_map_locked(st, va, page, *region);
    }
    retarget_window_slots_locked(page);
    if (old_store != 0) {
        if (!page.window_slots.empty()) {
            const uint64_t src_slot = page.window_slots.size() == 1 ? page.window_slots[0] : 0;
            retire_store_locked(st, old_store, src_slot);
            stamp_retirements_locked(st);  // the slots show the new bytes already
        } else {
            default_guest_heap().free(old_store);
        }
    }
    return MapResult::Ok;
}

// R40: waits (dropping the lock meanwhile) until no map/unmap has data work in flight; new
// in-flight work waits while this does. For anything that touches page bytes or slots other
// than through the in-flight paths below.
void wait_idle_locked(XMemState& st, std::unique_lock<std::mutex>& lock) {
    if (st.busy_slots.empty() && st.busy_pages.empty()) {
        return;
    }
    ++st.idle_waiters;
    st.idle_cv.wait(lock, [&] { return st.busy_slots.empty() && st.busy_pages.empty(); });
    if (--st.idle_waiters == 0) {
        st.idle_cv.notify_all();  // in-flight work held back by this wait may start
    }
}

void finish_in_flight_locked(XMemState& st, uint64_t va, uint64_t handle) {
    st.busy_slots.erase(va);
    if (handle != 0) {
        st.busy_pages.erase(handle);
    }
    st.idle_cv.notify_all();
}

enum class FastResult { NotTaken, Ok, Failed };

// R40: maps `page` at slot `va` with the data work outside the lock, for the plain shapes: a
// free slot of an arena reservation (commit + the page's bytes from its store, or zeroes) or of a
// shared reservation (the page's shared view, created on first use, mapped at the slot), the page
// living in no real slot (no home) and shown in no window slot. Anything else is NotTaken
// (map_slot_locked handles it). The caller waited until neither `va` nor the page is in flight.
FastResult map_slot_fast(XMemState& st, std::unique_lock<std::mutex>& lock, uint64_t va,
                         const std::shared_ptr<PhysicalPage>& page_ref) {
    PhysicalPage& page = *page_ref;
    const uint64_t ps = page.page_size;
    if ((va % std::min<uint64_t>(ps, kXMemPageSize64K)) != 0) {
        return FastResult::NotTaken;
    }
    VirtualRegion* region = st.region_containing_locked(va, ps);
    if (region == nullptr || region->phantom || region->translated || st.page_slots.count(va) != 0 ||
        page.home_va != 0 || !page.window_slots.empty()) {
        return FastResult::NotTaken;
    }
    if (region->pool_view_deferred) {
        // Wasm64: defer committing the 3.88 GiB streaming page pool view (0 linear-memory bytes
        // until a page is actually mapped into the translated CPU window).
        st.page_slots[va] = page.handle;
        ++page.mapped_slots;
        st.mapped_physical_bytes += ps;
        if (page.pool_va == 0) {
            page.pool_va = va;
        }
        if (region->cpu_window) {
            xmem_windows::note_cpu_window_mapping(static_cast<int64_t>(ps));
            note_cpu_window_map_locked(st, va, page, *region);
        }
        return FastResult::Ok;
    }
    if (const uint64_t mirror_w = mirror_window_va_locked(st, va); mirror_w != 0) {
        // Deferred pool pages always alias through window_slots rather than homing inside a
        // mirrored reservation (matching committed pool_view semantics where page.home_va != 0).
        if (is_deferred_pool_page_locked(st, page)) {
            return FastResult::NotTaken;
        }
        if (guest_window::contiguous_runs_required()) {
            auto* const want_host = static_cast<uint8_t*>(host_of(va));
            if (window_neighbour_locked(st, mirror_w, -static_cast<int64_t>(ps)) != nullptr &&
                static_cast<uint8_t*>(guest_window::slot_host(mirror_w - ps)) + ps != want_host) {
                return FastResult::NotTaken;
            }
            if (window_neighbour_locked(st, mirror_w, static_cast<int64_t>(ps)) != nullptr &&
                static_cast<uint8_t*>(guest_window::slot_host(mirror_w + ps)) != want_host + ps) {
                return FastResult::NotTaken;
            }
        }
    }
    const bool shared = region->shared;
    if (shared ? (ps % kXMemPageSize64K) != 0 : page.view != nullptr) {
        return FastResult::NotTaken;
    }
    const bool cpu_window = region->cpu_window;
    const uint64_t handle = page.handle;
    if (xmem_ring::active()) {
        const uint64_t w = mirror_window_va_locked(st, va);
        xmem_ring::record(xmem_ring::Kind::XMap, va, w, handle, xmem_ring::kShapeFast, w, ps);
    }
    st.page_slots[va] = handle;
    ++page.mapped_slots;
    st.mapped_physical_bytes += ps;
    const uint64_t old_pool = page.pool_va;
    // Shared: the page's view, or the store its new view starts from. Arena: the store the slot's
    // bytes come from (zeroes without one).
    void* object = page.shared;
    const bool create = shared && page.view == nullptr;
    const uint64_t store = shared && !create ? 0 : page.store_va;
    page.store_va = shared && !create ? page.store_va : 0;
    const bool commit = !shared && !region->committed;
    PageProtect pp = PageProtect::ReadWrite;
    if (commit) {
        xmem_protect(region->protect, pp);
        if (pp == PageProtect::NoAccess) {
            pp = PageProtect::ReadWrite;
        }
        st.virtual_committed_bytes += ps;
    }
    if (!shared) {
        if (page.pool_va == 0) {
            page.pool_va = va;
        }
        page.home_va = va;
    }
    st.busy_slots.insert(va);
    st.busy_pages.insert(handle);
    lock.unlock();

    bool ok = true;
    bool fresh_zero = false;  // O36: slot committed just now, already zero
    bool zero_filled = false;
    uint8_t* view = nullptr;
    if (shared) {
        if (create) {
            object = create_shared_page(ps);
            view = object != nullptr ? view_shared_page(object, ps) : nullptr;
            if (view == nullptr) {
                release_shared_page(object);
                object = nullptr;
                ok = false;
            } else if (store != 0) {
                std::memcpy(view, host_of(store), static_cast<size_t>(ps));
                default_guest_heap().free(store);
            }
        }
        ok = ok && xmem_arena().map_shared(va, object, ps);
    } else {
        uint64_t newly = 0;
        ok = !commit || xmem_arena().commit(va, ps, pp, &newly);
        fresh_zero = commit && ok && newly == ps;
        if (ok) {
            auto* dst = static_cast<uint8_t*>(host_of(va));
            if (store != 0) {
                std::memcpy(dst, host_of(store), static_cast<size_t>(ps));
                default_guest_heap().free(store);
            } else if (!fresh_zero) {
                zero_host_range(dst, ps);
                zero_filled = true;
            }
        }
    }

    lock.lock();
    if (zero_filled) {
        ++st.zero_fills;
    }
    if (create && view != nullptr) {
        page.shared = object;  // kept even if the slot could not show it (as shared_bytes_locked)
        page.view = view;
    } else if (create || (!shared && !ok)) {
        page.store_va = store;  // nothing moved
    }
    if (!ok) {
        st.page_slots.erase(va);
        --page.mapped_slots;
        st.mapped_physical_bytes -= ps;
        if (commit) {
            st.virtual_committed_bytes -= ps;
        }
        if (!shared) {
            page.home_va = 0;
            page.pool_va = old_pool;
        }
        finish_in_flight_locked(st, va, handle);
        return FastResult::Failed;
    }
    if (shared) {
        if (page.mapped_slots > 1) {
            ++st.alias_slots;
        }
        if (page.pool_va == 0) {
            page.pool_va = va;
        }
    } else {
        erase_retired_frame_locked(st, va);
        if (const uint64_t w = mirror_window_va_locked(st, va)) {
            map_window_page(w, host_of(va), ps, false);
        }
    }
    if (cpu_window) {
        xmem_windows::note_cpu_window_mapping(static_cast<int64_t>(ps));
        if (const VirtualRegion* r = st.region_containing_locked(va, ps)) {
            note_cpu_window_map_locked(st, va, page, *r);
        }
    }
    finish_in_flight_locked(st, va, handle);
    return FastResult::Ok;
}

// R40: unmaps slot `va` with the data work outside the lock, for the plain shapes: a slot of a
// shared reservation (its view goes), or an arena slot that is its page's home (the bytes go to a
// store, the slot is decommitted) or a copy of a page living elsewhere. Anything else (alias and
// window slots, frame swaps, a pool-view page going back to its pool slot) is NotTaken.
FastResult unmap_slot_fast(XMemState& st, std::unique_lock<std::mutex>& lock, uint64_t va) {
    auto sit = st.page_slots.find(va);
    if (sit == st.page_slots.end()) {
        return FastResult::Ok;
    }
    auto pit = st.physical_pages.find(sit->second);
    if (pit == st.physical_pages.end()) {
        return FastResult::NotTaken;
    }
    PhysicalPage& page = *pit->second;
    const uint64_t ps = page.page_size;
    VirtualRegion* region = st.region_containing_locked(va, ps);
    if (region == nullptr || region->phantom || region->translated) {
        return FastResult::NotTaken;
    }
    if (region->pool_view_deferred) {
        // Deferred pool-view slot was never committed and never owns page bytes.
        st.page_slots.erase(sit);
        if (page.mapped_slots > 0) {
            --page.mapped_slots;
        }
        st.mapped_physical_bytes -= ps;
        if (region->cpu_window) {
            xmem_windows::note_cpu_window_mapping(-static_cast<int64_t>(ps));
        }
        return FastResult::Ok;
    }
    const bool shared = region->shared;
    bool owner = false;
    if (!shared) {
        if (const uint64_t w = mirror_window_va_locked(st, va);
            w != 0 && std::find(page.window_slots.begin(), page.window_slots.end(), w) != page.window_slots.end()) {
            return FastResult::NotTaken;  // an alias slot
        }
        if (page.home_va == va) {
            const uint64_t back = page.pool_va;
            const VirtualRegion* back_region =
                back != 0 ? st.region_containing_locked(back, ps) : nullptr;
            const bool back_usable =
                back != 0 && back != va && (back_region == nullptr || !back_region->pool_view_deferred);
            const auto still = back_usable ? st.page_slots.find(back) : st.page_slots.end();
            if (!page.window_slots.empty() ||
                (still != st.page_slots.end() && still->second == page.handle && home_owner_locked(st, back) == nullptr)) {
                return FastResult::NotTaken;  // window slots to retarget, or back to the pool slot (O30)
            }
            owner = true;
        } else if (home_owner_locked(st, va) != nullptr) {
            return FastResult::NotTaken;  // another page's bytes live here (O29)
        }
    }
    const uint64_t handle = owner ? page.handle : 0;
    if (xmem_ring::active()) {
        const uint64_t w = shared ? 0 : mirror_window_va_locked(st, va);
        xmem_ring::record(xmem_ring::Kind::XUnmap, va, w, page.handle, xmem_ring::kShapeFast, w, ps);
    }
    st.page_slots.erase(sit);
    if (page.mapped_slots > 0) {
        --page.mapped_slots;
    }
    st.mapped_physical_bytes -= ps;
    uint64_t old_store = 0;
    if (owner) {
        page.home_va = 0;
        old_store = page.store_va;
        page.store_va = 0;
    }
    const bool decommit = !shared && !region->committed;
    if (decommit) {
        st.virtual_committed_bytes -= ps;
    }
    if (!shared && region->cpu_window) {
        xmem_windows::note_cpu_window_mapping(-static_cast<int64_t>(ps));
    }
    if (!shared) {
        erase_retired_frame_locked(st, va);
        if (const uint64_t w = mirror_window_va_locked(st, va)) {
            if (!region->committed) {
                // Unmap before decommitting outside the lock so concurrent readers never touch
                // decommitted memory and unmapped slots return to kTrapDelta.
                unmap_window_page(w, ps);
            } else {
                mark_mirror_locked(st, va, ps);
            }
        }
    }
    st.busy_slots.insert(va);
    if (owner) {
        st.busy_pages.insert(handle);
    }
    lock.unlock();

    uint64_t new_store = 0;
    if (shared) {
        xmem_arena().unmap_shared(va, ps);
    } else {
        if (owner) {
            if (old_store != 0) {
                default_guest_heap().free(old_store);
            }
            new_store = copy_to_store(static_cast<const uint8_t*>(host_of(va)), ps);
        }
        if (decommit) {
            xmem_arena().decommit(va, ps);
        }
    }

    lock.lock();
    if (owner) {
        page.store_va = new_store;  // the page is in flight: it still exists
    }
    if (!shared) {
        mark_mirror_locked(st, va, ps);  // O37: the title's view of the slot loses its bytes
    }
    finish_in_flight_locked(st, va, handle);
    return FastResult::Ok;
}

// Maps (pfn != 0) or unmaps (pfn == 0 / null array) one slot per entry of `vas`; all-or-nothing
// validation of the page handles first. R40: plain entries do their data work outside the lock
// (map_slot_fast / unmap_slot_fast); the rest runs under it with nothing in flight.
bool map_slots(const uint64_t* vas, size_t count, const uint64_t* pfns) {
    auto& st = xmem_state();
    std::unique_lock<std::mutex> lock(st.mutex);
    if (pfns != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            if (pfns[i] != 0 && st.physical_pages.find(pfns[i]) == st.physical_pages.end()) {
                win32::SetLastError(win32::ERROR_INVALID_PARAMETER);
                return false;
            }
        }
    }
    bool ok = true;
    bool unmapped_any = false;
    size_t epoch_waited_slot = SIZE_MAX;
    // grow[i]: how many of the following entries map the next 64 KiB slots in order (see
    // XMemState::run_grow_pages).
    std::vector<uint32_t> grow(pfns != nullptr ? count : 0, 0);
    for (size_t i = grow.size(); i-- > 1;) {
        if (pfns[i] != 0 && pfns[i - 1] != 0 && unmirror(vas[i]) == unmirror(vas[i - 1]) + kXMemPageSize64K) {
            grow[i - 1] = grow[i] + 1;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        const uint64_t va = unmirror(vas[i]);  // O37: a mirrored reservation's window VA
        const uint64_t handle = pfns == nullptr ? 0 : pfns[i];
        // Wait until this slot, the page going there and the page leaving it are out of flight,
        // and no operation is waiting for everything to be.
        st.idle_cv.wait(lock, [&] {
            if (st.idle_waiters != 0) {
                return false;  // they wake once nothing is in flight, and notify when done
            }
            if (st.busy_slots.empty() && st.busy_pages.empty()) {
                return true;
            }
            if (st.busy_slots.count(va) != 0 ||
                (handle != 0 && st.busy_pages.count(handle) != 0)) {
                return false;
            }
            const auto sit = st.page_slots.find(va);
            return sit == st.page_slots.end() || st.busy_pages.count(sit->second) == 0;
        });
        if (handle == 0) {
            unmapped_any = true;
            if (unmap_slot_fast(st, lock, va) == FastResult::NotTaken) {
                wait_idle_locked(st, lock);
                unmap_slot_locked(st, va);
            }
            continue;
        }
        auto pit = st.physical_pages.find(handle);
        if (pit == st.physical_pages.end()) {
            ok = false;  // freed meanwhile
            continue;
        }
        const std::shared_ptr<PhysicalPage> page = pit->second;
        const FastResult fast = map_slot_fast(st, lock, va, page);
        if (fast == FastResult::NotTaken) {
            wait_idle_locked(st, lock);
            pit = st.physical_pages.find(handle);
            if (pit == st.physical_pages.end()) {
                ok = false;
            } else {
                uint64_t pin_first = 0;
                uint64_t pin_last = 0;
                uint64_t wait_epoch = 0;
                const bool allow_epoch_wait = (epoch_waited_slot != i);
                st.run_grow_pages = grow.empty() ? 0 : grow[i];
                const MapResult mr = map_slot_locked(
                    st, va, *pit->second, &pin_first, &pin_last, &wait_epoch, allow_epoch_wait);
                st.run_grow_pages = 0;
                if (mr == MapResult::NeedWaitPin) {
                    lock.unlock();
                    guest_window::wait_other_thread_write_pins(pin_first, pin_last);
                    lock.lock();
                    --i;
                    continue;
                }
                if (mr == MapResult::NeedWaitEpoch) {
                    const uint64_t wait_us =
                        g_over_limit_reader_wait_us.load(std::memory_order_relaxed);
                    const uint32_t clamped_us =
                        wait_us > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(wait_us);
                    reader_epochs::wait_past_unlocked(
                        st.over_limit_wait, wait_epoch, lock, clamped_us);
                    epoch_waited_slot = i;
                    --i;
                    continue;
                }
                if (mr != MapResult::Ok) {
                    ok = false;
                }
            }
        } else if (fast == FastResult::Failed) {
            ok = false;
        }
    }
    if (st.busy_slots.empty() && st.busy_pages.empty()) {
        bool swept_any = false;
        if (unmapped_any) {
            // Unmapping makes retired frames of the cleared slots safe: sweep them (and any past
            // their grace window) now instead of only when a later placement runs short of room.
            if (!st.retired_frame_queue.empty() && retired_frame_sweep_due_locked(st)) {
                const size_t before = st.retired_frames.size();
                sweep_safe_retired_frames_locked(st);
                swept_any = st.retired_frames.size() < before;
            }
            if (st.compact_slabs.size() > 1) {
                maybe_release_empty_compact_slabs_locked(st);
            }
        }
        const uint64_t soft_limit =
            g_compact_slab_reclaim_threshold_bytes.load(std::memory_order_relaxed);
        if (st.compact_slabs.size() > 1 && st.compact_slabs_total_bytes > soft_limit) {
            if (!st.retired_frame_queue.empty()) {
                const size_t before = st.retired_frames.size();
                sweep_safe_retired_frames_locked(st);
                swept_any = swept_any || st.retired_frames.size() < before;
            }
            maybe_release_empty_compact_slabs_locked(st);
            if (st.compact_slabs.size() > 1 && st.compact_slabs_total_bytes > soft_limit &&
                (unmapped_any || swept_any || st.compact_slabs.size() != st.last_evac_slab_count ||
                 soft_limit != st.last_evac_soft_limit)) {
                evacuate_high_compact_slabs_locked(st, soft_limit);
            }
        }
    }
    st.update_peak_locked();
    std::vector<uint64_t> stores_to_free;
    bool trigger_segment_reclaim = false;
    collect_reclaimable_retired_stores_locked(st, stores_to_free, &trigger_segment_reclaim);
    lock.unlock();
    free_reclaimed_stores(stores_to_free, trigger_segment_reclaim);
    reader_epochs::quiesce();
    if (!ok) {
        win32::SetLastError(win32::ERROR_INVALID_PARAMETER);
    }
    return ok;
}

// Unmaps every slot in [base, base + size).
void unmap_range_locked(XMemState& st, uint64_t base, uint64_t size) {
    std::vector<uint64_t> slots;
    for (auto it = st.page_slots.lower_bound(base); it != st.page_slots.end() && it->first < base + size; ++it) {
        slots.push_back(it->first);
    }
    for (uint64_t va : slots) {
        unmap_slot_locked(st, va);
    }
}

// ===========================================================================
// 2. XCRDAPI.dll (DirectStorage) internal state & COM implementations
// ===========================================================================

struct DStorageGlobalState {
    std::shared_mutex mutex;
    std::unordered_map<std::string, std::vector<uint8_t>> virtual_files;
    DStorageHostOpenCallback host_open_cb;
    DStorageHostReadCallback host_read_cb;
    uint32_t staging_buffer_size = kDefaultStagingBufferSize;
};

DStorageGlobalState& dstorage_state() {
    static DStorageGlobalState state;
    return state;
}

enum class DStorageFileBackend {
    VirtualTable,
    HostCallback,
    Httpfs,
    UserdataOverlay,
};

class DStorageFileImpl final : public Pg6IDStorageFile {
public:
    DStorageFileImpl(std::string normalized_path,
                     DStorageFileBackend backend,
                     uint64_t file_size,
                     int32_t httpfs_handle = -1,
                     HttpfsMailboxClient* httpfs_client = nullptr,
                     uint64_t httpfs_gen = 0,
                     bool file_size_known = true)
        : path_(std::move(normalized_path)),
          backend_(backend),
          file_size_(file_size),
          file_size_known_(file_size_known),
          httpfs_handle_(httpfs_handle),
          httpfs_client_(httpfs_client),
          httpfs_gen_(httpfs_gen) {}

    ~DStorageFileImpl() override { Close(); }

    Pg6HResult QueryInterface(const Pg6Guid& riid, void** ppv_object) override {
        if (ppv_object == nullptr) {
            return E_POINTER_HR;
        }
        if (riid == kIidIUnknown || riid == kIidIDStorageFile) {
            AddRef();
            *ppv_object = static_cast<Pg6IDStorageFile*>(this);
            return S_OK_HR;
        }
        *ppv_object = nullptr;
        return E_NOINTERFACE_HR;
    }

    uint32_t AddRef() override { return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1; }

    uint32_t Release() override {
        const uint32_t next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    void Close() override {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (closed_) {
            return;
        }
        closed_ = true;
        if (backend_ == DStorageFileBackend::Httpfs && httpfs_handle_ >= 0) {
            if (httpfs_client_ != nullptr &&
                win32::get_httpfs_client() == httpfs_client_ &&
                win32::httpfs_client_generation() == httpfs_gen_) {
                httpfs_client_->close(httpfs_handle_);
            }
            httpfs_handle_ = -1;
            httpfs_client_ = nullptr;
        }
    }

    Pg6HResult GetFileInformation(Pg6DStorageFileInfo* info) override {
        if (info == nullptr) {
            return E_POINTER_HR;
        }
        {
            std::shared_lock<std::shared_mutex> lock(mutex_);
            if (closed_) {
                return gdk::E_HANDLE_HR;
            }
            if (file_size_known_ || backend_ != DStorageFileBackend::Httpfs) {
                info->file_size = file_size_;
                return S_OK_HR;
            }
        }
        std::unique_lock<std::shared_mutex> lock(mutex_);
        if (closed_) {
            return gdk::E_HANDLE_HR;
        }
        if (!file_size_known_ && backend_ == DStorageFileBackend::Httpfs &&
            httpfs_client_ != nullptr && httpfs_handle_ >= 0 &&
            win32::get_httpfs_client() == httpfs_client_ &&
            win32::httpfs_client_generation() == httpfs_gen_) {
            const int64_t st_size = httpfs_client_->stat(path_);
            if (st_size >= 0) {
                file_size_ = static_cast<uint64_t>(st_size);
                file_size_known_ = true;
            } else {
                // Fallback when a legacy mock responder does not implement HttpfsOp::Stat.
                uint8_t probe = 0;
                const int64_t first = httpfs_client_->read(httpfs_handle_, 0, &probe, 1);
                if (first == 0) {
                    file_size_ = 0;
                    file_size_known_ = true;
                } else if (first > 0) {
                    uint64_t lo = 1;
                    uint64_t hi = 64;
                    bool ok = true;
                    while (true) {
                        const int64_t r = httpfs_client_->read(httpfs_handle_, hi, &probe, 1);
                        if (r < 0) {
                            ok = false;
                            break;
                        }
                        if (r == 0) {
                            break;
                        }
                        lo = hi + 1;
                        if (hi > (std::numeric_limits<uint64_t>::max() / 2)) {
                            ok = false;
                            break;
                        }
                        hi *= 2;
                    }
                    while (ok && lo < hi) {
                        const uint64_t mid = lo + (hi - lo) / 2;
                        const int64_t r = httpfs_client_->read(httpfs_handle_, mid, &probe, 1);
                        if (r < 0) {
                            ok = false;
                            break;
                        }
                        if (r > 0) {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    if (ok) {
                        file_size_ = lo;
                        file_size_known_ = true;
                    }
                }
            }
        }
        info->file_size = file_size_;
        return S_OK_HR;
    }

    // For read batches: when this file reads through a live HTTPFS client, takes the shared lock
    // into `lock` (held until the batch finishes, so Close() cannot pull the handle away) and
    // returns the handle and client; otherwise false and the read goes through read_at().
    bool batch_target(std::shared_lock<std::shared_mutex>* lock, int32_t* handle, HttpfsMailboxClient** client) {
        std::shared_lock<std::shared_mutex> held(mutex_);
        if (closed_ || backend_ != DStorageFileBackend::Httpfs || httpfs_client_ == nullptr || httpfs_handle_ < 0 ||
            win32::get_httpfs_client() != httpfs_client_ || win32::httpfs_client_generation() != httpfs_gen_) {
            return false;
        }
        *handle = httpfs_handle_;
        *client = httpfs_client_;
        *lock = std::move(held);
        return true;
    }

    Pg6HResult read_at(uint64_t offset, void* dst, uint32_t size) {
        const HostAllocTagScope alloc_tag(HostAllocTag::DStorage);
        if (size == 0) {
            return S_OK_HR;
        }
        if (dst == nullptr) {
            return E_POINTER_HR;
        }
        std::shared_lock<std::shared_mutex> lock(mutex_);
        if (closed_) {
            return gdk::E_HANDLE_HR;
        }
        if (backend_ == DStorageFileBackend::VirtualTable) {
            auto& ds = dstorage_state();
            std::shared_lock<std::shared_mutex> glock(ds.mutex);
            auto it = ds.virtual_files.find(path_);
            if (it == ds.virtual_files.end()) {
                return E_FILE_NOT_FOUND_HR;
            }
            const auto& bytes = it->second;
            if (offset > bytes.size() || size > bytes.size() - offset) {
                return E_EOF_HR;
            }
            const uint64_t dst_va = guest_window::enabled() ? guest_window::guest_address(dst) : 0u;
            if (guest_window::in_window(dst_va)) {
                dstorage::copy_staged_to_window_pinned(dst_va, dst, bytes.data() + offset, size);
            } else {
                const HostWriteScope host_write(dst, size);
                std::memcpy(dst, bytes.data() + offset, size);
            }
            return S_OK_HR;
        }
        // P1.3 (#2419): never hold WritePin across blocking I/O; stage window reads and pin only on memcpy.
        dstorage::ScopedWindowReadDst staged(dst, size);
        if (!staged.ok()) {
            return E_OUTOFMEMORY_HR;
        }
        void* const io_dst = staged.io_dst();
        const HostWriteScope host_write(staged.staged() ? nullptr : io_dst, staged.staged() ? 0u : size);
        Pg6HResult hr = E_FAIL_HR;
        if (backend_ == DStorageFileBackend::HostCallback) {
            DStorageHostReadCallback read_cb;
            {
                auto& ds = dstorage_state();
                std::shared_lock<std::shared_mutex> glock(ds.mutex);
                read_cb = ds.host_read_cb;
            }
            if (read_cb) {
                const int64_t n = read_cb(path_, offset, io_dst, size);
                hr = n < 0 ? E_FAIL_HR : static_cast<uint64_t>(n) < size ? E_EOF_HR : S_OK_HR;
            }
        } else if (backend_ == DStorageFileBackend::Httpfs) {
            if (httpfs_client_ != nullptr && httpfs_handle_ >= 0 &&
                win32::get_httpfs_client() == httpfs_client_ &&
                win32::httpfs_client_generation() == httpfs_gen_) {
                const int64_t n = httpfs_client_->read(httpfs_handle_, offset, io_dst, size);
                hr = n < 0 ? E_FAIL_HR : static_cast<uint64_t>(n) < size ? E_EOF_HR : S_OK_HR;
            }
        } else if (backend_ == DStorageFileBackend::UserdataOverlay) {
            uint64_t file_size = 0;
            if (!win32::userdata_file_size(path_, &file_size)) {
                hr = E_FILE_NOT_FOUND_HR;
            } else if (offset > file_size || size > file_size - offset ||
                       !win32::read_userdata_range(path_, offset, io_dst, size)) {
                hr = E_EOF_HR;
            } else {
                hr = S_OK_HR;
            }
        }
        if (hr == S_OK_HR) {
            staged.commit();
        }
        return hr;
    }

private:
    std::atomic<uint32_t> ref_count_{1};
    std::shared_mutex mutex_;
    std::string path_;
    DStorageFileBackend backend_;
    uint64_t file_size_ = 0;
    bool file_size_known_ = true;
    int32_t httpfs_handle_ = -1;
    HttpfsMailboxClient* httpfs_client_ = nullptr;
    uint64_t httpfs_gen_ = 0;
    bool closed_ = false;
};

class DStorageStatusArrayImpl final : public Pg6IDStorageStatusArray {
public:
    explicit DStorageStatusArrayImpl(uint32_t capacity)
        : capacity_(capacity), slots_(std::make_unique<Slot[]>(capacity)) {}

    Pg6HResult QueryInterface(const Pg6Guid& riid, void** ppv_object) override {
        if (ppv_object == nullptr) {
            return E_POINTER_HR;
        }
        if (riid == kIidIUnknown || riid == kIidIDStorageStatusArray) {
            AddRef();
            *ppv_object = static_cast<Pg6IDStorageStatusArray*>(this);
            return S_OK_HR;
        }
        *ppv_object = nullptr;
        return E_NOINTERFACE_HR;
    }

    uint32_t AddRef() override { return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1; }

    uint32_t Release() override {
        const uint32_t next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    bool IsComplete(uint32_t index) override {
        if (index >= capacity_) {
            return false;
        }
        return slots_[index].complete.load(std::memory_order_acquire) != 0u;
    }

    Pg6HResult GetHResult(uint32_t index) override {
        if (index >= capacity_) {
            return E_INVALIDARG_HR;
        }
        (void)slots_[index].complete.load(std::memory_order_acquire);
        return slots_[index].hr.load(std::memory_order_acquire);
    }

    void mark_pending(uint32_t index) {
        if (index < capacity_) {
            slots_[index].complete.store(0u, std::memory_order_relaxed);
            slots_[index].hr.store(gdk::E_PENDING_HR, std::memory_order_release);
        }
    }

    void mark_complete(uint32_t index, Pg6HResult hr) {
        if (index < capacity_) {
            slots_[index].hr.store(hr, std::memory_order_relaxed);
            slots_[index].complete.store(1u, std::memory_order_release);
        }
    }

private:
    struct Slot {
        std::atomic<Pg6HResult> hr{S_OK_HR};
        std::atomic<uint8_t> complete{0};
    };
    std::atomic<uint32_t> ref_count_{1};
    uint32_t capacity_ = 0;
    std::unique_ptr<Slot[]> slots_;
};

class DStorageQueueImpl final : public Pg6IDStorageQueue {
public:
    explicit DStorageQueueImpl(const Pg6DStorageQueueDesc& desc)
        : capacity_(desc.capacity == 0 ? 256u : desc.capacity) {
        pending_.reserve(std::min<uint32_t>(capacity_, 64u));
    }

    ~DStorageQueueImpl() override { Close(); }

    Pg6HResult QueryInterface(const Pg6Guid& riid, void** ppv_object) override {
        if (ppv_object == nullptr) {
            return E_POINTER_HR;
        }
        if (riid == kIidIUnknown || riid == kIidIDStorageQueue) {
            AddRef();
            *ppv_object = static_cast<Pg6IDStorageQueue*>(this);
            return S_OK_HR;
        }
        *ppv_object = nullptr;
        return E_NOINTERFACE_HR;
    }

    uint32_t AddRef() override { return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1; }

    uint32_t Release() override {
        const uint32_t next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    void EnqueueRequest(const Pg6DStorageRequest* request) override {
        const HostAllocTagScope alloc_tag(HostAllocTag::DStorage);
        if (request == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) {
            return;
        }
        QueueItem item;
        item.kind = ItemKind::Read;
        item.file = static_cast<DStorageFileImpl*>(request->file);
        if (item.file != nullptr) {
            item.file->AddRef();
        }
        item.offset = request->offset;
        item.size = request->size;
        item.destination = request->destination;
        item.destination_size =
            request->destination_size == 0 ? request->size : request->destination_size;
        item.cancellation_tag = request->cancellation_tag;
        pending_.push_back(std::move(item));
    }

    void EnqueueRead(Pg6IDStorageFile* file,
                     uint64_t offset,
                     void* destination,
                     uint32_t size) override {
        Pg6DStorageRequest req{};
        req.file = file;
        req.offset = offset;
        req.size = size;
        req.destination_size = size;
        req.destination = destination;
        EnqueueRequest(&req);
    }

    void EnqueueStatus(Pg6IDStorageStatusArray* status_array, uint32_t index) override {
        if (status_array == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) {
            return;
        }
        auto* impl = static_cast<DStorageStatusArrayImpl*>(status_array);
        impl->AddRef();
        impl->mark_pending(index);
        QueueItem item;
        item.kind = ItemKind::Status;
        item.status_array = impl;
        item.status_index = index;
        pending_.push_back(std::move(item));
    }

    void EnqueueSignal(Pg6Handle event_handle, uint64_t value) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) {
            return;
        }
        QueueItem item;
        item.kind = ItemKind::Signal;
        item.signal_handle = event_handle;
        item.signal_value = value;
        pending_.push_back(std::move(item));
    }

    void Submit() override {
        const HostAllocTagScope alloc_tag(HostAllocTag::DStorage);
        std::vector<QueueItem> batch;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (closed_ || pending_.empty()) {
                return;
            }
            batch.swap(pending_);
            if (!recycled_batch_.empty() || recycled_batch_.capacity() > 0u) {
                pending_.swap(recycled_batch_);
            }
        }

        Pg6HResult batch_hr = S_OK_HR;
        for (auto& item : batch) {
            switch (item.kind) {
                case ItemKind::Read: {
                    if (item.cancelled) {
                        if (item.file != nullptr) {
                            item.file->Release();
                        }
                        break;
                    }
                    Pg6HResult hr = S_OK_HR;
                    if (item.file == nullptr || (item.size > 0 && item.destination == nullptr)) {
                        hr = E_INVALIDARG_HR;
                    } else if (item.destination_size < item.size) {
                        hr = gdk::E_NOT_SUFFICIENT_BUFFER_HR;
                    } else {
                        hr = item.file->read_at(item.offset, item.destination, item.size);
                    }
                    if (gdk::failed(hr)) {
                        record_error(hr, item.offset, item.size);
                        if (gdk::succeeded(batch_hr)) {
                            batch_hr = hr;
                        }
                    }
                    if (item.file != nullptr) {
                        item.file->Release();
                    }
                    break;
                }
                case ItemKind::Status: {
                    if (item.status_array != nullptr) {
                        item.status_array->mark_complete(item.status_index, batch_hr);
                        item.status_array->Release();
                    }
                    batch_hr = S_OK_HR;
                    break;
                }
                case ItemKind::Signal: {
                    if (item.signal_handle != win32::kNullHandle) {
                        win32::SetEvent(item.signal_handle);
                    }
                    break;
                }
            }
        }

        // Recycle the drained batch vector capacity so subsequent Enqueue/Submit cycles stay zero-alloc.
        batch.clear();
        if (batch.capacity() <= 4096u) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!closed_) {
                if (pending_.empty() && pending_.capacity() < batch.capacity()) {
                    pending_.swap(batch);
                } else if (recycled_batch_.capacity() < batch.capacity()) {
                    recycled_batch_.swap(batch);
                }
            }
        }
    }

    void CancelRequestsWithTag(uint64_t mask, uint64_t value) override {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& item : pending_) {
            if (item.kind == ItemKind::Read && (item.cancellation_tag & mask) == value) {
                item.cancelled = true;
            }
        }
    }

    void Close() override {
        std::vector<QueueItem> leftover;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (closed_) {
                return;
            }
            closed_ = true;
            leftover.swap(pending_);
            std::vector<QueueItem>().swap(recycled_batch_);
        }
        for (auto& item : leftover) {
            if (item.file != nullptr) {
                item.file->Release();
            }
            if (item.status_array != nullptr) {
                item.status_array->mark_complete(item.status_index, gdk::E_ABORT_HR);
                item.status_array->Release();
            }
        }
    }

    uint32_t RetrieveErrorRecord(Pg6DStorageErrorRecord* record) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const uint32_t count = error_record_.failure_count;
        if (record != nullptr) {
            *record = error_record_;
        }
        error_record_ = Pg6DStorageErrorRecord{};
        return count;
    }

    uint32_t QueryPendingCount() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return static_cast<uint32_t>(pending_.size());
    }

private:
    enum class ItemKind {
        Read,
        Status,
        Signal,
    };

    struct QueueItem {
        ItemKind kind = ItemKind::Read;
        DStorageFileImpl* file = nullptr;
        uint64_t offset = 0;
        uint32_t size = 0;
        uint32_t destination_size = 0;
        void* destination = nullptr;
        uint64_t cancellation_tag = 0;
        bool cancelled = false;
        DStorageStatusArrayImpl* status_array = nullptr;
        uint32_t status_index = 0;
        Pg6Handle signal_handle = win32::kNullHandle;
        uint64_t signal_value = 0;
    };

    void record_error(Pg6HResult hr, uint64_t offset, uint32_t size) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_record_.failure_count == 0) {
            error_record_.first_failure_hresult = hr;
            error_record_.first_failure_offset = offset;
            error_record_.first_failure_size = size;
        }
        ++error_record_.failure_count;
    }

    std::atomic<uint32_t> ref_count_{1};
    mutable std::mutex mutex_;
    uint32_t capacity_ = 256;
    bool closed_ = false;
    std::vector<QueueItem> pending_;
    std::vector<QueueItem> recycled_batch_;
    Pg6DStorageErrorRecord error_record_{};
};

class DStorageFactoryImpl final : public Pg6IDStorageFactory {
public:
    Pg6HResult QueryInterface(const Pg6Guid& riid, void** ppv_object) override {
        if (ppv_object == nullptr) {
            return E_POINTER_HR;
        }
        if (riid == kIidIUnknown || riid == kIidIDStorageFactory) {
            AddRef();
            *ppv_object = static_cast<Pg6IDStorageFactory*>(this);
            return S_OK_HR;
        }
        *ppv_object = nullptr;
        return E_NOINTERFACE_HR;
    }

    uint32_t AddRef() override { return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1; }

    uint32_t Release() override {
        const uint32_t next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    Pg6HResult CreateQueue(const Pg6DStorageQueueDesc* desc,
                           const Pg6Guid& riid,
                           void** ppv) override {
        if (ppv == nullptr) {
            return E_POINTER_HR;
        }
        *ppv = nullptr;
        if (desc == nullptr) {
            return E_INVALIDARG_HR;
        }
        if (riid != kIidIUnknown && riid != kIidIDStorageQueue) {
            return E_NOINTERFACE_HR;
        }
        auto* queue = new (std::nothrow) DStorageQueueImpl(*desc);
        if (queue == nullptr) {
            return E_OUTOFMEMORY_HR;
        }
        *ppv = static_cast<Pg6IDStorageQueue*>(queue);
        return S_OK_HR;
    }

    Pg6HResult OpenFile(const char16_t* path, const Pg6Guid& riid, void** ppv) override {
        if (ppv == nullptr) {
            return E_POINTER_HR;
        }
        *ppv = nullptr;
        if (path == nullptr) {
            return E_INVALIDARG_HR;
        }
        const std::string utf8 = win32::utf16_to_utf8(path);
        return OpenFileA(utf8.c_str(), riid, ppv);
    }

    Pg6HResult OpenFileA(const char* path, const Pg6Guid& riid, void** ppv) override {
        if (ppv == nullptr) {
            return E_POINTER_HR;
        }
        *ppv = nullptr;
        if (path == nullptr || path[0] == '\0') {
            return E_INVALIDARG_HR;
        }
        if (riid != kIidIUnknown && riid != kIidIDStorageFile) {
            return E_NOINTERFACE_HR;
        }

        const std::string normalized = win32::normalize_path(path);
        if (normalized.empty()) {
            return E_INVALIDARG_HR;
        }

        // 1. In-memory virtual file table (highest priority).
        {
            auto& ds = dstorage_state();
            std::shared_lock<std::shared_mutex> lock(ds.mutex);
            auto it = ds.virtual_files.find(normalized);
            if (it != ds.virtual_files.end()) {
                auto* file = new (std::nothrow) DStorageFileImpl(
                    normalized, DStorageFileBackend::VirtualTable, it->second.size());
                if (file == nullptr) {
                    return E_OUTOFMEMORY_HR;
                }
                *ppv = static_cast<Pg6IDStorageFile*>(file);
                return S_OK_HR;
            }
        }

        // 2. Host read callback hook.
        {
            DStorageHostOpenCallback open_cb;
            DStorageHostReadCallback read_cb;
            {
                auto& ds = dstorage_state();
                std::shared_lock<std::shared_mutex> lock(ds.mutex);
                open_cb = ds.host_open_cb;
                read_cb = ds.host_read_cb;
            }
            if (read_cb) {
                const int64_t size = open_cb ? open_cb(normalized) : 0;
                if (size >= 0) {
                    auto* file = new (std::nothrow) DStorageFileImpl(
                        normalized, DStorageFileBackend::HostCallback, static_cast<uint64_t>(size));
                    if (file == nullptr) {
                        return E_OUTOFMEMORY_HR;
                    }
                    *ppv = static_cast<Pg6IDStorageFile*>(file);
                    return S_OK_HR;
                }
            }
        }

        // 3. HTTPFS mailbox client.
        {
            const uint64_t gen_before = win32::httpfs_client_generation();
            auto* client = win32::get_httpfs_client();
            const uint64_t gen_after = win32::httpfs_client_generation();
            if (client != nullptr && (gen_before & 1u) == 0u && gen_before == gen_after) {
                const int32_t handle = client->open(normalized);
                if (handle >= 0) {
                    if (win32::httpfs_client_generation() != gen_before) {
                        return E_FILE_NOT_FOUND_HR;
                    }
                    uint64_t file_size = 0;
                    bool file_size_known = false;
                    const int64_t st_size = client->stat(normalized);
                    if (st_size >= 0) {
                        file_size = static_cast<uint64_t>(st_size);
                        file_size_known = true;
                    }
                    auto* file = new (std::nothrow) DStorageFileImpl(
                        normalized, DStorageFileBackend::Httpfs, file_size, handle, client, gen_before,
                        file_size_known);
                    if (file == nullptr) {
                        client->close(handle);
                        return E_OUTOFMEMORY_HR;
                    }
                    *ppv = static_cast<Pg6IDStorageFile*>(file);
                    return S_OK_HR;
                }
            }
        }

        // 4. /userdata overlay fallback.
        if (win32::userdata_file_exists(normalized)) {
            uint64_t overlay_size = 0;
            if (win32::userdata_file_size(normalized, &overlay_size)) {
                auto* file = new (std::nothrow) DStorageFileImpl(
                    normalized, DStorageFileBackend::UserdataOverlay, overlay_size);
                if (file == nullptr) {
                    return E_OUTOFMEMORY_HR;
                }
                *ppv = static_cast<Pg6IDStorageFile*>(file);
                return S_OK_HR;
            }
        }

        return E_FILE_NOT_FOUND_HR;
    }

    Pg6HResult CreateStatusArray(uint32_t capacity,
                                 const char* name,
                                 const Pg6Guid& riid,
                                 void** ppv) override {
        (void)name;
        if (ppv == nullptr) {
            return E_POINTER_HR;
        }
        *ppv = nullptr;
        if (capacity == 0) {
            return E_INVALIDARG_HR;
        }
        if (riid != kIidIUnknown && riid != kIidIDStorageStatusArray) {
            return E_NOINTERFACE_HR;
        }
        auto* arr = new (std::nothrow) DStorageStatusArrayImpl(capacity);
        if (arr == nullptr) {
            return E_OUTOFMEMORY_HR;
        }
        *ppv = static_cast<Pg6IDStorageStatusArray*>(arr);
        return S_OK_HR;
    }

    Pg6HResult SetStagingBufferSize(uint32_t size) override {
        if (size < kMinStagingBufferSize || size > kMaxStagingBufferSize) {
            return E_INVALIDARG_HR;
        }
        auto& ds = dstorage_state();
        std::unique_lock<std::shared_mutex> lock(ds.mutex);
        ds.staging_buffer_size = size;
        return S_OK_HR;
    }

    uint32_t GetStagingBufferSize() const override {
        auto& ds = dstorage_state();
        std::shared_lock<std::shared_mutex> lock(ds.mutex);
        return ds.staging_buffer_size;
    }

private:
    std::atomic<uint32_t> ref_count_{1};
};

// ===========================================================================
// 3. xg_xs.dll (Texture Address Computer) implementation
// ===========================================================================

class XGTextureAddressComputerImpl final : public Pg6IXGTextureAddressComputer {
public:
    explicit XGTextureAddressComputerImpl(const Pg6XgTextureDesc& desc) : desc_(desc) {
        metrics_ = format_metrics(desc.format);
        const bool is_3d = desc.dimension == kXgDimensionTexture3D;
        const bool is_1d = desc.dimension == kXgDimensionTexture1D;
        const uint32_t base_height = is_1d ? 1u : std::max(desc.height, 1u);
        const uint32_t base_depth = is_3d ? std::max(desc.depth_or_array_size, 1u) : 1u;
        const uint32_t array_size = is_3d ? 1u : std::max(desc.depth_or_array_size, 1u);

        const uint32_t max_mips = compute_full_mip_count(desc.width, base_height, base_depth);
        const uint32_t mips =
            desc.mip_levels == 0 ? max_mips : std::min({desc.mip_levels, max_mips, 16u});

        const uint32_t pitch_align = desc.pitch_alignment == 0 ? 256u : desc.pitch_alignment;
        const uint64_t mip_placement_align =
            desc.tile_mode == kXgTileModeStandard64KB ? kXMemPageSize64K : 512ULL;
        const uint64_t base_align =
            desc.tile_mode == kXgTileModeLinear ? 256ULL : kXMemPageSize64K;

        layout_.mip_levels = mips;
        layout_.array_size = array_size;
        layout_.tile_mode = desc.tile_mode;
        layout_.base_alignment_bytes = base_align;

        uint64_t cursor = 0;
        for (uint32_t m = 0; m < mips; ++m) {
            const uint32_t mip_w = std::max(1u, desc.width >> m);
            const uint32_t mip_h = is_1d ? 1u : std::max(1u, base_height >> m);
            const uint32_t mip_d = is_3d ? std::max(1u, base_depth >> m) : 1u;

            const uint32_t blocks_x =
                (mip_w + metrics_.block_width - 1u) / metrics_.block_width;
            const uint32_t blocks_y =
                (mip_h + metrics_.block_height - 1u) / metrics_.block_height;

            const uint32_t raw_row_bytes = blocks_x * metrics_.bytes_per_block;
            const uint32_t row_pitch =
                static_cast<uint32_t>(align_up_u64(raw_row_bytes, pitch_align));
            const uint64_t slice_size = static_cast<uint64_t>(row_pitch) * blocks_y;
            const uint64_t mip_total =
                slice_size * static_cast<uint64_t>(is_3d ? mip_d : array_size);

            cursor = align_up_u64(cursor, mip_placement_align);

            Pg6XgMipLevelLayout& ml = layout_.mips[m];
            ml.offset_bytes = cursor;
            ml.size_bytes = mip_total;
            ml.slice_size_bytes = slice_size;
            ml.width = mip_w;
            ml.height = mip_h;
            ml.depth = mip_d;
            ml.row_pitch_bytes = row_pitch;
            ml.padded_rows = blocks_y;
            ml.tile_mode = desc.tile_mode;

            cursor += mip_total;
        }

        layout_.size_bytes = align_up_u64(cursor, base_align);

        // The 64 KiB-block mode for the surfaces os/surface_blocks.h covers (single-sample 2D,
        // one mip, one slice, 1x1-element formats, at least one block in each dimension): padded
        // to whole blocks. Everything else keeps the linear layout above. Only sizes, pitches
        // and padded extents follow the block rule; element order inside blocks is not modelled.
        surface::Block64kLayout block{};
        if (desc.tile_mode == kXgTileModeStandard64KB && desc.dimension == 3 && mips == 1 && array_size == 1 &&
            std::max(desc.sample_count, 1u) == 1 && metrics_.block_width == 1 && metrics_.block_height == 1 &&
            surface::block64k_layout_2d(desc.width, base_height, metrics_.bytes_per_block, &block)) {
            Pg6XgMipLevelLayout& ml = layout_.mips[0];
            ml.row_pitch_bytes = static_cast<uint32_t>(block.row_pitch_bytes);
            ml.padded_rows = block.padded_height;
            ml.slice_size_bytes = block.size_bytes;
            ml.size_bytes = block.size_bytes;
            layout_.size_bytes = block.size_bytes;
            layout_.base_alignment_bytes = block.alignment;
        }
    }

    Pg6HResult QueryInterface(const Pg6Guid& riid, void** ppv_object) override {
        if (ppv_object == nullptr) {
            return E_POINTER_HR;
        }
        if (riid == kIidIUnknown || riid == kIidIXGTextureAddressComputer) {
            AddRef();
            *ppv_object = static_cast<Pg6IXGTextureAddressComputer*>(this);
            return S_OK_HR;
        }
        *ppv_object = nullptr;
        return E_NOINTERFACE_HR;
    }

    uint32_t AddRef() override { return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1; }

    uint32_t Release() override {
        const uint32_t next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    Pg6HResult GetResourceLayout(Pg6XgResourceLayout* out_layout) override {
        if (out_layout == nullptr) {
            return E_POINTER_HR;
        }
        *out_layout = layout_;
        return S_OK_HR;
    }

    uint64_t GetResourceSizeBytes() override { return layout_.size_bytes; }

    uint64_t GetResourceBaseAlignmentBytes() override { return layout_.base_alignment_bytes; }

    uint64_t GetMipLevelOffsetBytes(uint32_t plane, uint32_t mip_level) override {
        if (plane != 0 || mip_level >= layout_.mip_levels) {
            return ~uint64_t{0};
        }
        return layout_.mips[mip_level].offset_bytes;
    }

    uint64_t GetTexelElementOffsetBytes(uint32_t plane,
                                        uint32_t mip_level,
                                        uint64_t x,
                                        uint32_t y,
                                        uint32_t z_or_slice,
                                        uint32_t sample) override {
        (void)sample;
        if (plane != 0 || mip_level >= layout_.mip_levels) {
            return ~uint64_t{0};
        }
        const Pg6XgMipLevelLayout& ml = layout_.mips[mip_level];
        const uint32_t max_slices =
            desc_.dimension == kXgDimensionTexture3D ? ml.depth : layout_.array_size;
        if (x >= ml.width || y >= ml.height || z_or_slice >= max_slices) {
            return ~uint64_t{0};
        }
        const uint64_t bx = x / metrics_.block_width;
        const uint64_t by = y / metrics_.block_height;
        return ml.offset_bytes + static_cast<uint64_t>(z_or_slice) * ml.slice_size_bytes +
               by * ml.row_pitch_bytes + bx * metrics_.bytes_per_block;
    }

    uint32_t GetMipLevelRowPitchBytes(uint32_t mip_level) override {
        if (mip_level >= layout_.mip_levels) {
            return 0;
        }
        return layout_.mips[mip_level].row_pitch_bytes;
    }

    uint64_t GetMipLevelSliceSizeBytes(uint32_t mip_level) override {
        if (mip_level >= layout_.mip_levels) {
            return 0;
        }
        return layout_.mips[mip_level].slice_size_bytes;
    }

    Pg6HResult CopyIntoSubresource(void* dst_base,
                                   uint32_t plane,
                                   uint32_t subresource,
                                   const void* src_data,
                                   uint32_t src_row_pitch,
                                   uint32_t src_slice_pitch) override {
        if (dst_base == nullptr || src_data == nullptr) {
            return E_POINTER_HR;
        }
        if (plane != 0 || layout_.mip_levels == 0) {
            return E_INVALIDARG_HR;
        }
        const uint32_t mip = subresource % layout_.mip_levels;
        const uint32_t slice = subresource / layout_.mip_levels;
        const bool is_3d = desc_.dimension == kXgDimensionTexture3D;
        if (!is_3d && slice >= layout_.array_size) {
            return E_INVALIDARG_HR;
        }
        if (is_3d && slice != 0) {
            return E_INVALIDARG_HR;
        }

        const Pg6XgMipLevelLayout& ml = layout_.mips[mip];
        const uint32_t blocks_x = (ml.width + metrics_.block_width - 1u) / metrics_.block_width;
        const uint32_t row_bytes = blocks_x * metrics_.bytes_per_block;
        const uint32_t depth_count = is_3d ? ml.depth : 1u;

        auto* dst_root = static_cast<uint8_t*>(dst_base) + ml.offset_bytes +
                         static_cast<uint64_t>(slice) * ml.slice_size_bytes;
        const auto* src_root = static_cast<const uint8_t*>(src_data);

        for (uint32_t z = 0; z < depth_count; ++z) {
            auto* dst_slice = dst_root + static_cast<uint64_t>(z) * ml.slice_size_bytes;
            const auto* src_slice = src_root + static_cast<uint64_t>(z) * src_slice_pitch;
            for (uint32_t r = 0; r < ml.padded_rows; ++r) {
                std::memcpy(dst_slice + static_cast<uint64_t>(r) * ml.row_pitch_bytes,
                            src_slice + static_cast<uint64_t>(r) * src_row_pitch,
                            row_bytes);
            }
        }
        return S_OK_HR;
    }

    Pg6HResult CopyFromSubresource(void* dst_data,
                                   uint32_t dst_row_pitch,
                                   uint32_t dst_slice_pitch,
                                   const void* src_base,
                                   uint32_t plane,
                                   uint32_t subresource) override {
        if (dst_data == nullptr || src_base == nullptr) {
            return E_POINTER_HR;
        }
        if (plane != 0 || layout_.mip_levels == 0) {
            return E_INVALIDARG_HR;
        }
        const uint32_t mip = subresource % layout_.mip_levels;
        const uint32_t slice = subresource / layout_.mip_levels;
        const bool is_3d = desc_.dimension == kXgDimensionTexture3D;
        if (!is_3d && slice >= layout_.array_size) {
            return E_INVALIDARG_HR;
        }
        if (is_3d && slice != 0) {
            return E_INVALIDARG_HR;
        }

        const Pg6XgMipLevelLayout& ml = layout_.mips[mip];
        const uint32_t blocks_x = (ml.width + metrics_.block_width - 1u) / metrics_.block_width;
        const uint32_t row_bytes = blocks_x * metrics_.bytes_per_block;
        const uint32_t depth_count = is_3d ? ml.depth : 1u;

        const auto* src_root = static_cast<const uint8_t*>(src_base) + ml.offset_bytes +
                               static_cast<uint64_t>(slice) * ml.slice_size_bytes;
        auto* dst_root = static_cast<uint8_t*>(dst_data);

        for (uint32_t z = 0; z < depth_count; ++z) {
            const auto* src_slice = src_root + static_cast<uint64_t>(z) * ml.slice_size_bytes;
            auto* dst_slice = dst_root + static_cast<uint64_t>(z) * dst_slice_pitch;
            for (uint32_t r = 0; r < ml.padded_rows; ++r) {
                std::memcpy(dst_slice + static_cast<uint64_t>(r) * dst_row_pitch,
                            src_slice + static_cast<uint64_t>(r) * ml.row_pitch_bytes,
                            row_bytes);
            }
        }
        return S_OK_HR;
    }

private:
    std::atomic<uint32_t> ref_count_{1};
    Pg6XgTextureDesc desc_{};
    FormatMetrics metrics_{};
    Pg6XgResourceLayout layout_{};
};

// ===========================================================================
// 4. GameInput.dll internal state & COM implementations
// ===========================================================================

struct GameInputGlobalState {
    std::mutex mutex;
    std::atomic<bool> attached{false};
    playgta6::InputState* shared_state = nullptr;
    GameInputReader reader;
    int64_t accum_mouse_x = 0;
    int64_t accum_mouse_y = 0;
    uint32_t focus_policy = 0;
    // Press latch (O36): the title samples GameInput once per frame, so a key tap that goes down
    // and up between two of its readings was lost. Press edges are latched on input writes
    // (HostInputSource / InputScriptPlayer), on mmdevice's <= 10 ms service wakes, and on
    // IGameInput::GetCurrentReading; the next reading reports them as down once (#2419, #663).
    uint32_t latch_last_buttons = 0;  // newest buttons seen by the sampler or a reading
    uint32_t latch_pending = 0;       // press edges not reported by a reading yet
    uint64_t seq_bias = 0;            // keeps reading sequence numbers distinct around latched readings
    bool latch_emitted = false;       // the previous reading carried latched buttons
};

GameInputGlobalState& game_input_state() {
    static GameInputGlobalState state;
    return state;
}

void sample_game_input_presses_locked(GameInputGlobalState& gi) {
    if (!gi.reader.is_attached()) {
        return;
    }
    playgta6::InputState snap{};
    if (!gi.reader.read_snapshot(snap, 4)) {
        return;
    }
    gi.latch_pending |= snap.buttons & ~gi.latch_last_buttons;
    gi.latch_last_buttons = snap.buttons;
}

uint32_t map_sab_buttons_to_gamepad(uint32_t raw_buttons) {
    uint32_t out = gamepad_button::kNone;
    if ((raw_buttons & (input_button::kGamepadA | input_button::kJump)) != 0) {
        out |= gamepad_button::kA;
    }
    if ((raw_buttons & input_button::kGamepadB) != 0) {
        out |= gamepad_button::kB;
    }
    if ((raw_buttons & input_button::kGamepadX) != 0) {
        out |= gamepad_button::kX;
    }
    if ((raw_buttons & input_button::kGamepadY) != 0) {
        out |= gamepad_button::kY;
    }
    if ((raw_buttons & input_button::kLeftBumper) != 0) {
        out |= gamepad_button::kLeftShoulder;
    }
    if ((raw_buttons & input_button::kRightBumper) != 0) {
        out |= gamepad_button::kRightShoulder;
    }
    if ((raw_buttons & input_button::kMenu) != 0) {
        out |= gamepad_button::kMenu;
    }
    if ((raw_buttons & input_button::kView) != 0) {
        out |= gamepad_button::kView;
    }
    if ((raw_buttons & (input_button::kSprint | input_button::kLeftStickPress)) != 0) {
        out |= gamepad_button::kLeftThumbstick;
    }
    if ((raw_buttons & input_button::kRightStickPress) != 0) {
        out |= gamepad_button::kRightThumbstick;
    }
    if ((raw_buttons & input_button::kDPadUp) != 0) {
        out |= gamepad_button::kDPadUp;
    }
    if ((raw_buttons & input_button::kDPadDown) != 0) {
        out |= gamepad_button::kDPadDown;
    }
    if ((raw_buttons & input_button::kDPadLeft) != 0) {
        out |= gamepad_button::kDPadLeft;
    }
    if ((raw_buttons & input_button::kDPadRight) != 0) {
        out |= gamepad_button::kDPadRight;
    }
    return out;
}

class GameInputReadingImpl final : public Pg6IGameInputReading {
public:
    GameInputReadingImpl(uint32_t input_kind,
                         uint64_t sequence,
                         uint64_t timestamp,
                         uint32_t raw_buttons,
                         const Pg6GameInputGamepadState& gamepad,
                         const Pg6GameInputMouseState& mouse)
        : input_kind_(input_kind),
          sequence_(sequence),
          timestamp_(timestamp),
          raw_buttons_(raw_buttons),
          gamepad_(gamepad),
          mouse_(mouse) {}

    Pg6HResult QueryInterface(const Pg6Guid& riid, void** ppv_object) override {
        if (ppv_object == nullptr) {
            return E_POINTER_HR;
        }
        if (riid == kIidIUnknown || riid == kIidIGameInputReading) {
            AddRef();
            *ppv_object = static_cast<Pg6IGameInputReading*>(this);
            return S_OK_HR;
        }
        *ppv_object = nullptr;
        return E_NOINTERFACE_HR;
    }

    uint32_t AddRef() override { return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1; }

    uint32_t Release() override {
        const uint32_t next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    uint32_t GetInputKind() override { return input_kind_; }

    uint64_t GetSequenceNumber(uint32_t input_kind) override {
        (void)input_kind;
        return sequence_;
    }

    uint64_t GetTimestamp() override { return timestamp_; }

    bool GetGamepadState(Pg6GameInputGamepadState* state) override {
        if (state == nullptr) {
            return false;
        }
        *state = gamepad_;
        return true;
    }

    bool GetMouseState(Pg6GameInputMouseState* state) override {
        if (state == nullptr) {
            return false;
        }
        *state = mouse_;
        return true;
    }

    uint32_t GetRawButtons() override { return raw_buttons_; }

private:
    std::atomic<uint32_t> ref_count_{1};
    uint32_t input_kind_ = kGameInputKindGamepad;
    uint64_t sequence_ = 0;
    uint64_t timestamp_ = 0;
    uint32_t raw_buttons_ = 0;
    Pg6GameInputGamepadState gamepad_{};
    Pg6GameInputMouseState mouse_{};
};

class GameInputImpl final : public Pg6IGameInput {
public:
    Pg6HResult QueryInterface(const Pg6Guid& riid, void** ppv_object) override {
        if (ppv_object == nullptr) {
            return E_POINTER_HR;
        }
        if (riid == kIidIUnknown || riid == kIidIGameInput) {
            AddRef();
            *ppv_object = static_cast<Pg6IGameInput*>(this);
            return S_OK_HR;
        }
        *ppv_object = nullptr;
        return E_NOINTERFACE_HR;
    }

    uint32_t AddRef() override { return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1; }

    uint32_t Release() override {
        const uint32_t next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    uint64_t GetCurrentTimestamp() override { return steady_microseconds(); }

    Pg6HResult GetCurrentReading(uint32_t input_kind,
                                 void* device,
                                 Pg6IGameInputReading** reading) override {
        (void)device;
        if (reading == nullptr) {
            return E_POINTER_HR;
        }
        *reading = nullptr;
        if (input_kind == kGameInputKindUnknown) {
            return E_INVALIDARG_HR;
        }

        Pg6GameInputGamepadState gp{};
        Pg6GameInputMouseState mouse{};
        uint64_t seq = 0;
        uint32_t raw_buttons = 0;

        {
            auto& gi = game_input_state();
            std::lock_guard<std::mutex> lock(gi.mutex);
            sample_game_input_presses_locked(gi);
            GameInputFrame frame{};
            if (gi.reader.is_attached() && gi.reader.poll(frame, true)) {
                // Presses that went down and up since the previous reading are reported once.
                const uint32_t latched = gi.latch_pending & ~frame.buttons;
                gi.latch_pending = 0;
                gi.latch_last_buttons = frame.buttons;
                if (latched != 0 || gi.latch_emitted) {
                    gi.seq_bias += 1;
                }
                gi.latch_emitted = latched != 0;
                frame.buttons |= latched;
                seq = frame.seq + gi.seq_bias;
                raw_buttons = frame.buttons;
                gp.buttons = map_sab_buttons_to_gamepad(frame.buttons);
                gp.left_trigger = frame.left_trigger;
                gp.right_trigger = frame.right_trigger;
                gp.left_thumbstick_x = frame.left_stick.x;
                gp.left_thumbstick_y = frame.left_stick.y;
                gp.right_thumbstick_x = frame.right_stick.x;
                gp.right_thumbstick_y = frame.right_stick.y;

                // Synthesize left stick from WASD when analog stick is neutral.
                if (gp.left_thumbstick_x == 0.0f && gp.left_thumbstick_y == 0.0f) {
                    float sx = 0.0f;
                    float sy = 0.0f;
                    if ((frame.buttons & input_button::kMoveRight) != 0) sx += 1.0f;
                    if ((frame.buttons & input_button::kMoveLeft) != 0) sx -= 1.0f;
                    if ((frame.buttons & input_button::kMoveForward) != 0) sy += 1.0f;
                    if ((frame.buttons & input_button::kMoveBackward) != 0) sy -= 1.0f;
                    const float mag = std::hypot(sx, sy);
                    if (mag > 1.0f) {
                        sx /= mag;
                        sy /= mag;
                    }
                    gp.left_thumbstick_x = sx;
                    gp.left_thumbstick_y = sy;
                }

                gi.accum_mouse_x += frame.mouse_delta.dx;
                gi.accum_mouse_y += frame.mouse_delta.dy;
                mouse.position_x = gi.accum_mouse_x;
                mouse.position_y = gi.accum_mouse_y;
            }
        }

        const uint32_t resolved_kind =
            (input_kind & kGameInputKindGamepad) != 0 ? kGameInputKindGamepad : input_kind;
        auto* impl = new (std::nothrow) GameInputReadingImpl(
            resolved_kind, seq, steady_microseconds(), raw_buttons, gp, mouse);
        if (impl == nullptr) {
            return E_OUTOFMEMORY_HR;
        }
        *reading = static_cast<Pg6IGameInputReading*>(impl);
        return S_OK_HR;
    }

    Pg6HResult GetNextReading(Pg6IGameInputReading* reference_reading,
                              uint32_t input_kind,
                              void* device,
                              Pg6IGameInputReading** reading) override {
        if (reading == nullptr) {
            return E_POINTER_HR;
        }
        *reading = nullptr;
        if (reference_reading == nullptr) {
            return GetCurrentReading(input_kind, device, reading);
        }
        Pg6IGameInputReading* latest = nullptr;
        const Pg6HResult hr = GetCurrentReading(input_kind, device, &latest);
        if (gdk::failed(hr)) {
            return hr;
        }
        if (latest->GetSequenceNumber(input_kind) <=
            reference_reading->GetSequenceNumber(input_kind)) {
            latest->Release();
            return GAMEINPUT_E_READING_NOT_FOUND;
        }
        *reading = latest;
        return S_OK_HR;
    }

    Pg6HResult GetPreviousReading(Pg6IGameInputReading* reference_reading,
                                  uint32_t input_kind,
                                  void* device,
                                  Pg6IGameInputReading** reading) override {
        (void)reference_reading;
        (void)input_kind;
        (void)device;
        if (reading == nullptr) {
            return E_POINTER_HR;
        }
        *reading = nullptr;
        return GAMEINPUT_E_READING_NOT_FOUND;
    }

    void SetFocusPolicy(uint32_t policy) override {
        auto& gi = game_input_state();
        std::lock_guard<std::mutex> lock(gi.mutex);
        gi.focus_policy = policy;
    }

private:
    std::atomic<uint32_t> ref_count_{1};
};

}  // namespace

// ---------------------------------------------------------------------------
// Public C++ helpers in playgta6::os::scarlett
// ---------------------------------------------------------------------------

void xmem_set_allocation_hooks(XMemAllocHookFn alloc_hook, XMemFreeHookFn free_hook) {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.alloc_hook = alloc_hook;
    st.free_hook = free_hook;
}

void xmem_set_guest_hook_table(uint64_t table_va) {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.guest_hook_table = table_va;
}

uint64_t xmem_guest_hook_table() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.guest_hook_table;
}

namespace {

// The guest routine for XMemAlloc (index 0) or XMemFree (index 1), 0 if none.
uint64_t guest_hook_routine(size_t index) {
    uint64_t table = 0;
    uint64_t explicit_routine = 0;
    {
        auto& st = xmem_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        if (st.guest_alloc_routine != 0 || st.guest_free_routine != 0) {
            explicit_routine = index == 0 ? st.guest_alloc_routine : st.guest_free_routine;
            return explicit_routine;
        }
        table = st.guest_hook_table;
    }
    uint64_t routine = 0;
    if (table != 0 && !xmem_arena().read(table + 8 * index, &routine, sizeof(routine))) {
        routine = 0;
    }
    return routine;
}

// Calls a guest routine with two integer arguments on this thread's guest state. The state is
// restored afterwards: the caller may be a shim inside another guest call (D3D12 resource
// creation allocating through XMemAlloc). Except while a guest exception (or longjmp) raised by
// the routine propagates to an enclosing guest frame: the state then holds the restored context
// with `unwind_pending` set, and restoring the saved state would silently drop the exception
// (docs/LIFTER_STATE_CONTRACT.md). It is kept as it is and the result is 0; the import thunk
// sees `unwind_pending` and returns straight into the unwind.
uint64_t call_guest_routine(uint64_t routine, uint64_t a0, uint64_t a1) {
    namespace gcom = playgta6::guest::com;
    GuestState& state = gcom::current_guest_state();
    const GuestState saved = state;
    const uint64_t result = gcom::GuestFunction<uint64_t(uint64_t, uint64_t)>(routine).call(state, a0, a1);
    if (state.unwind_pending != 0) {
        return 0;
    }
    state = saved;
    return result;
}

}  // namespace

bool xmem_get_allocation_info(const void* address, XMemAllocInfo* out_info) {
    if (address == nullptr) {
        return false;
    }
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    auto it = st.heap_allocs.find(const_cast<void*>(address));
    if (it == st.heap_allocs.end()) {
        return false;
    }
    if (out_info != nullptr) {
        out_info->size = it->second.size;
        out_info->alignment = it->second.alignment;
        out_info->attributes = it->second.attributes;
    }
    return true;
}

namespace {

void release_virtual_region_entry_locked(XMemState& st,
                                         std::unordered_map<void*, VirtualRegion>::iterator it,
                                         bool release_arena) {
    // Unmap every physical page mapped inside this reservation (their bytes go back to the store).
    const uint64_t base_va = guest_of(it->first);
    unmap_range_locked(st, base_va, it->second.size);

    const uint64_t sub_committed = std::min(st.virtual_committed_bytes, it->second.committed_bytes);
    st.virtual_committed_bytes -= sub_committed;
    if (!it->second.phantom && !it->second.translated && !it->second.pool_view_deferred) {
        const uint64_t sub_reserved =
            std::min(st.virtual_reserved_bytes, static_cast<uint64_t>(it->second.size));
        st.virtual_reserved_bytes -= sub_reserved;
    }
    if (it->second.translated) {
        st.translated_window_live = false;
    }
    if (it->second.pool_view) {
        st.pool_view_placed = false;
    }
    if (it->second.pool_view_deferred && !st.compact_slabs.empty()) {
        // Evacuate any live physical page whose home sits inside a compact slab back to its
        // GuestHeap store and retarget live window slots before releasing the slabs.
        for (auto& [handle, page] : st.physical_pages) {
            if (page->home_va != 0 && find_compact_slab_locked(st, page->home_va) != nullptr) {
                save_page_contents(*page, static_cast<const uint8_t*>(host_of(page->home_va)));
                st.moved_homes.erase(page->home_va);
                page->home_va = 0;
                retarget_window_slots_locked(*page);
            }
        }
        for (auto mh = st.moved_homes.begin(); mh != st.moved_homes.end();) {
            if (find_compact_slab_locked(st, mh->first) != nullptr) {
                mh = st.moved_homes.erase(mh);
            } else {
                ++mh;
            }
        }
        for (auto rf = st.retired_frames.begin(); rf != st.retired_frames.end();) {
            if (find_compact_slab_locked(st, *rf) != nullptr) {
                rf = st.retired_frames.erase(rf);
            } else {
                ++rf;
            }
        }
        std::deque<XMemState::RetiredFrame> kept_rf;
        for (const auto& entry : st.retired_frame_queue) {
            if (find_compact_slab_locked(st, entry.va) == nullptr) {
                kept_rf.push_back(entry);
            }
        }
        st.retired_frame_queue = std::move(kept_rf);
        for (const auto& slab : st.compact_slabs) {
            xmem_arena().release(slab.base);
            st.virtual_committed_bytes -= std::min(st.virtual_committed_bytes, slab.size);
        }
        st.compact_slabs.clear();
        st.compact_slabs_total_bytes = 0;
    }
    xmem_windows::forget_window(base_va);
    const auto mit = st.mirrors.find(base_va);
    if (mit != st.mirrors.end() &&
        mit->second.bytes == align_up_u64(it->second.size, kXMemPageSize64K)) {
        guest_window::unmap_runtime_range(mit->second.window_va, mit->second.bytes);  // O37
        st.mirrors.erase(mit);
    }
    if (release_arena) {
        release_virtual_region(it->second);
    }
    st.region_index.erase(base_va);
    st.virtual_regions.erase(it);
}

bool xmem_on_virtual_free(uint64_t arena_va, uint64_t size, uint32_t free_type, bool* handled) {
    *handled = false;
    if (free_type == win32::MEM_RELEASE) {
        if (size != 0) {
            return false;
        }
        auto& st = xmem_state();
        std::unique_lock<std::mutex> lock(st.mutex);
        wait_idle_locked(st, lock);
        const auto idx_it = st.region_index.find(arena_va);
        if (idx_it == st.region_index.end()) {
            return false;
        }
        const auto rit = st.virtual_regions.find(idx_it->second);
        if (rit == st.virtual_regions.end()) {
            return false;
        }
        release_virtual_region_entry_locked(st, rit, /*release_arena=*/true);
        *handled = true;
        return true;
    }
    if (free_type == (win32::MEM_RELEASE | kMemPreservePlaceholder)) {
        auto& st = xmem_state();
        std::unique_lock<std::mutex> lock(st.mutex);
        wait_idle_locked(st, lock);
        const auto idx_it = st.region_index.find(arena_va);
        if (idx_it != st.region_index.end()) {
            const auto rit = st.virtual_regions.find(idx_it->second);
            if (rit != st.virtual_regions.end() &&
                (rit->second.allocation_type & kMemReplacePlaceholder) != 0 &&
                rit->second.size == size) {
                // Reservation that replaced a placeholder is reverting to a placeholder; drop XMem
                // bookkeeping and let win32::VirtualFree perform the arena placeholder revert.
                release_virtual_region_entry_locked(st, rit, /*release_arena=*/false);
            }
        }
        return false;
    }
    if (free_type == win32::MEM_DECOMMIT) {
        auto& st = xmem_state();
        std::unique_lock<std::mutex> lock(st.mutex);
        wait_idle_locked(st, lock);
        auto idx_it = st.region_index.upper_bound(arena_va);
        if (idx_it == st.region_index.begin()) {
            return false;
        }
        --idx_it;
        const auto rit = st.virtual_regions.find(idx_it->second);
        if (rit == st.virtual_regions.end()) {
            return false;
        }
        const uint64_t base_va = idx_it->first;
        VirtualRegion& region = rit->second;
        if (arena_va - base_va >= region.size) {
            return false;
        }
        *handled = true;
        if (region.phantom || region.translated || region.shared || region.pool_view_deferred) {
            return false;
        }
        uint64_t dec_start = 0;
        uint64_t dec_end = 0;
        if (size == 0) {
            if (arena_va != base_va) {
                return false;
            }
            dec_start = base_va;
            dec_end = base_va + region.size;
        } else {
            if (arena_va > UINT64_MAX - size) {
                return false;
            }
            dec_start = align_down(arena_va, kPageSize);
            if (!align_up_checked(arena_va + size, kPageSize, dec_end)) {
                return false;
            }
            if (dec_start < base_va || dec_end > base_va + region.size) {
                return false;
            }
        }
        unmap_range_locked(st, dec_start, dec_end - dec_start);
        uint64_t freed = 0;
        if (!xmem_arena().decommit(dec_start, dec_end - dec_start, &freed)) {
            return false;
        }
        region.committed_bytes -= std::min(region.committed_bytes, freed);
        st.virtual_committed_bytes -= std::min(st.virtual_committed_bytes, freed);
        const auto first_slot = st.page_slots.lower_bound(base_va);
        const bool has_mapped_slots =
            first_slot != st.page_slots.end() && first_slot->first < base_va + region.size;
        if (!has_mapped_slots) {
            region.committed = (region.committed_bytes >= region.size);
        }
        if (mirror_window_va_locked(st, base_va) != 0) {
            const uint64_t slot_lo = align_down(dec_start, kXMemPageSize64K);
            const uint64_t slot_hi = align_up_u64(dec_end, kXMemPageSize64K);
            for (uint64_t slot_va = slot_lo; slot_va < slot_hi; slot_va += kXMemPageSize64K) {
                if (st.page_slots.find(slot_va) != st.page_slots.end()) {
                    continue;
                }
                const uint64_t check_len =
                    std::min<uint64_t>(kXMemPageSize64K, base_va + region.size - slot_va);
                const MemoryBasicInfo q = xmem_arena().query(slot_va);
                if (q.state != MemState::Commit && q.region_size >= check_len) {
                    if (const uint64_t w = mirror_window_va_locked(st, slot_va)) {
                        guest_window::unmap_slot(w);
                    }
                }
            }
        }
        return true;
    }
    return false;
}

void ensure_virtual_free_hook_installed() {
    static std::once_flag once;
    std::call_once(once, [] { win32::set_virtual_free_hook(&xmem_on_virtual_free); });
}

}  // namespace

bool xmem_virtual_free(void* address) {
    if (address == nullptr) {
        return false;
    }
    auto& st = xmem_state();
    std::unique_lock<std::mutex> lock(st.mutex);
    wait_idle_locked(st, lock);  // R40
    auto it = st.virtual_regions.find(address);
    if (it == st.virtual_regions.end()) {
        // The translated window, as the import thunk handed its base over (O29), or a mirrored
        // reservation's window VA (O37).
        address = host_of(unmirror(guest_of_arg(address)));
        it = st.virtual_regions.find(address);
    }
    if (it == st.virtual_regions.end()) {
        return false;
    }
    release_virtual_region_entry_locked(st, it, /*release_arena=*/true);
    return true;
}

bool xmem_write_physical_pages(const std::function<bool(size_t index, uint64_t* entry)>& entry_at,
                               const uint8_t* data,
                               size_t len,
                               uint64_t first_offset) {
    if (len == 0) {
        return true;
    }
    auto& st = xmem_state();
    std::unique_lock<std::mutex> lock(st.mutex);
    auto find_page = [&](uint64_t entry) -> std::shared_ptr<PhysicalPage> {
        if ((entry & (kXMemPageSize4K - 1)) == 0) {
            auto it = st.physical_pages.find(entry >> 12);  // a physical address
            if (it != st.physical_pages.end()) {
                return it->second;
            }
        }
        auto it = st.physical_pages.find(entry);  // a frame number
        return it != st.physical_pages.end() ? it->second : nullptr;
    };
    struct Target {
        std::shared_ptr<PhysicalPage> page;
        uint8_t* bytes = nullptr;
        uint64_t skip = 0;
        size_t off = 0;
        size_t n = 0;
    };
    std::vector<Target> targets;
    dstorage::ScopedBusyPageSet guard(st.busy_pages, st.idle_cv, lock);
    for (;;) {
        if (st.idle_waiters != 0) {
            st.idle_cv.wait(lock, [&] { return st.idle_waiters == 0; });
        }
        targets.clear();
        uint64_t busy_handle = 0;
        for (size_t done = 0; done < len;) {
            uint64_t entry = 0;
            if (!entry_at(targets.size(), &entry)) {
                return false;
            }
            std::shared_ptr<PhysicalPage> page = find_page(entry);
            if (!page) {
                return false;
            }
            const uint64_t skip = targets.empty() ? first_offset : 0;
            if (skip >= page->page_size) {
                return false;
            }
            if (st.busy_pages.count(page->handle) != 0) {
                busy_handle = page->handle;
                break;
            }
            const size_t n = static_cast<size_t>(std::min<uint64_t>(page->page_size - skip, len - done));
            targets.push_back(Target{std::move(page), nullptr, skip, done, n});
            done += n;
        }
        if (busy_handle != 0) {
            st.idle_cv.wait(lock, [&] { return st.idle_waiters == 0 && st.busy_pages.count(busy_handle) == 0; });
            continue;
        }
        for (Target& t : targets) {
            t.bytes = page_bytes_locked(*t.page);
            if (t.bytes == nullptr) {
                return false;
            }
        }
        guard.reserve(targets.size());
        for (const Target& t : targets) {
            guard.claim_locked(t.page->handle);
        }
        break;
    }

    // P1.3 (#2419): release st.mutex across bulk memcpy while busy_pages serializes conflicting
    // map/unmap/free/write operations on the target pages.
    lock.unlock();
    for (const Target& t : targets) {
        std::memcpy(t.bytes + t.skip, data + t.off, t.n);
    }
    lock.lock();
    for (const Target& t : targets) {
        PhysicalPage& page = *t.page;
        if (xmem_ring::active()) {
            const uint64_t w = page.window_slots.empty() ? 0 : page.window_slots.front();
            xmem_ring::record(xmem_ring::Kind::PhysWrite, page.home_va, w, page.handle, (t.skip << 32) | t.n,
                              w == 0 ? 0 : w + t.skip, t.n);
        }
        if (page.home_va != 0) {
            guest_window::mark_written(page.home_va + t.skip, t.n);
            mark_mirror_locked(st, page.home_va + t.skip, t.n);
        }
        for (const uint64_t w : page.window_slots) {
            guest_window::mark_written(w + t.skip, t.n);
        }
    }
    xmem_windows::note_physical_page_write();
    guard.release();
    return true;
}

bool xmem_read_mapped_page(uint64_t slot_va, uint32_t offset, void* out, size_t len) {
    if (len == 0) {
        return true;
    }
    if (slot_va == 0 || out == nullptr) {
        return false;
    }
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const uint64_t aligned = slot_va & ~(kXMemPageSize64K - 1);
    const auto sit = st.page_slots.find(aligned);
    if (sit == st.page_slots.end()) {
        return false;
    }
    const auto pit = st.physical_pages.find(sit->second);
    if (pit == st.physical_pages.end() || !pit->second) {
        return false;
    }
    PhysicalPage& page = *pit->second;
    if (uint64_t{offset} + len > page.page_size) {
        return false;
    }
    if (page.view == nullptr && page.home_va == 0 && page.store_va == 0) {
        // #3423: never written: zeros, without making a 64 KiB store just to read them.
        std::memset(out, 0, len);
        ++st.zero_page_reads;
        return true;
    }
    const uint8_t* bytes = page_bytes_locked(page);
    if (bytes == nullptr) {
        return false;
    }
    std::memcpy(out, bytes + offset, len);
    return true;
}

bool xmem_unmap_physical_pages(void* virtual_address) {
    if (virtual_address == nullptr) {
        return false;
    }
    auto& st = xmem_state();
    std::unique_lock<std::mutex> lock(st.mutex);
    wait_idle_locked(st, lock);  // R40
    const uint64_t base = guest_of(virtual_address);
    auto bit = st.owned_blocks.find(base);
    if (bit != st.owned_blocks.end()) {
        unmap_range_locked(st, base, bit->second.size);
        aligned_free_bytes(virtual_address, bit->second.alignment);
        st.owned_blocks.erase(bit);
        return true;
    }
    VirtualRegion* region = st.find_virtual_region_locked(virtual_address, 0);
    if (region == nullptr) {
        return false;
    }
    auto first = st.page_slots.lower_bound(base);
    if (first == st.page_slots.end() || first->first >= base + region->size) {
        return false;
    }
    unmap_range_locked(st, base, region->size);
    return true;
}

XMemWindowContiguity xmem_window_contiguity() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    XMemWindowContiguity c;
    c.maps = st.cpu_window_maps;
    c.neighbour_pairs = st.cpu_window_neighbour_pairs;
    c.neighbour_pairs_contiguous = st.cpu_window_neighbour_pairs_contiguous;
    c.neighbour_pairs_reversed = st.cpu_window_neighbour_pairs_reversed;
    c.run_kept = st.run_kept;
    c.run_moves = st.run_moves;
    c.run_breaks = st.run_breaks;
    c.run_relocations = st.run_relocations;
    c.run_bytes_moved = st.run_bytes_moved;
    c.alias_slots = st.alias_slots;
    c.alias_conflicts = st.alias_conflicts;
    c.zero_fills = st.zero_fills;
    for (const auto& [key, region] : st.virtual_regions) {
        if (!region.cpu_window || region.phantom) {
            continue;
        }
        XMemWindowContiguity::Region r;
        r.base = region_guest_base(region);
        r.size = region.size;
        r.translated = region.translated;
        uint64_t prev_va = 0;
        const PhysicalPage* prev = nullptr;
        uint64_t run = 0;
        for (auto it = st.page_slots.lower_bound(r.base); it != st.page_slots.end() && it->first - r.base < r.size;
             ++it) {
            const auto pit = st.physical_pages.find(it->second);
            const PhysicalPage* page = pit != st.physical_pages.end() ? pit->second.get() : nullptr;
            const uint64_t ps = page != nullptr ? page->page_size : kXMemPageSize64K;
            const bool aliased = page != nullptr && aliases_into(*page, r.base, region);
            ++r.mapped_slots;
            r.aliased_slots += aliased ? 1 : 0;
            if (run != 0 && it->first == prev_va + ps) {
                ++run;
                ++r.adjacent_pairs;
                if (aliased && prev != nullptr && aliases_into(*prev, r.base, region)) {
                    ++r.aliased_pairs;
                    if (page->pool_va == prev->pool_va + ps) {
                        ++r.contiguous_pairs;
                    }
                }
            } else {
                ++r.runs;
                run = 1;
            }
            r.longest_run = std::max(r.longest_run, run);
            prev_va = it->first;
            prev = page;
        }
        c.regions.push_back(r);
    }
    std::sort(c.regions.begin(), c.regions.end(),
              [](const XMemWindowContiguity::Region& a, const XMemWindowContiguity::Region& b) { return a.base < b.base; });
    return c;
}

XMemMemorySummary xmem_memory_summary() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    XMemMemorySummary m;
    m.heap_allocated_bytes = st.heap_allocated_bytes;
    m.physical_pages_bytes = st.physical_pages_bytes;
    m.virtual_committed_bytes = st.virtual_committed_bytes;
    m.virtual_reserved_bytes = st.virtual_reserved_bytes;
    m.mapped_physical_bytes = st.mapped_physical_bytes;
    m.peak_working_set_bytes = st.peak_working_set_bytes;
    m.pages = st.physical_pages.size();
    const VirtualMemoryArena& arena = xmem_arena();
    uint64_t deferred = 0;
    for (const auto& [base_va, key] : st.region_index) {
        const auto rit = st.virtual_regions.find(key);
        if (rit == st.virtual_regions.end()) {
            continue;
        }
        const VirtualRegion& r = rit->second;
        if (r.phantom || r.translated || r.shared || r.pool_view_deferred || r.size == 0) {
            continue;
        }
        deferred += arena.lazy_deferred_bytes_in_range(base_va, r.size);
    }
    m.virtual_lazy_deferred_bytes = std::min(deferred, m.virtual_committed_bytes);
    m.virtual_host_committed_bytes = m.virtual_committed_bytes - m.virtual_lazy_deferred_bytes;
    for (const auto& [handle, page] : st.physical_pages) {
        if (page->shared != nullptr) {
            ++m.pages_shared;
        } else if (page->store_va != 0) {
            ++m.pages_in_store;
            m.store_bytes += page->page_size;
        } else if (page->home_va != 0) {
            ++m.pages_at_home;
        } else {
            ++m.pages_unbacked;
            continue;
        }
        m.resident_page_bytes += page->page_size;
    }
    for (const auto& [base, block] : st.owned_blocks) {
        m.owned_block_bytes += block.size;
    }
    m.zero_page_reads = st.zero_page_reads;
    m.zero_stores_dropped = st.zero_stores_dropped;
    return m;
}

void xmem_reset_for_testing() {
    auto& st = xmem_state();
    std::unique_lock<std::mutex> lock(st.mutex);
    wait_idle_locked(st, lock);  // R40
    st.alloc_hook = nullptr;
    st.free_hook = nullptr;
    st.guest_hook_table = 0;
    st.guest_alloc_routine = 0;
    st.guest_free_routine = 0;
    for (auto& [ptr, rec] : st.heap_allocs) {
        aligned_free_bytes(ptr, rec.alignment);
    }
    st.heap_allocs.clear();
    st.page_slots.clear();
    for (auto& [base, block] : st.owned_blocks) {
        aligned_free_bytes(host_of(base), block.alignment);
    }
    st.owned_blocks.clear();
    for (auto& [ptr, region] : st.virtual_regions) {
        release_virtual_region(region);
    }
    st.virtual_regions.clear();
    st.region_index.clear();
    st.alias_conflicts = 0;
    st.zero_fills = 0;
    st.alias_slots = 0;
    st.shared_exhausted_logged = false;
    st.cpu_window_maps = 0;
    st.cpu_window_neighbour_pairs = 0;
    st.cpu_window_neighbour_pairs_contiguous = 0;
    st.cpu_window_neighbour_pairs_reversed = 0;
    st.run_kept = 0;
    st.run_moves = 0;
    st.run_breaks = 0;
    st.run_relocations = 0;
    st.run_bytes_moved = 0;
    st.moved_homes.clear();
    st.mirrors.clear();
    st.mirror_exhausted_logged = false;
    st.pool_view_placed = false;
    st.translated_window_live = false;
    xmem_windows::reset_for_testing();
    for (auto& [handle, page] : st.physical_pages) {
        if (page->store_va != 0) {
            default_guest_heap().free(page->store_va);
        }
        release_shared_locked(*page);
    }
    st.physical_pages.clear();
    st.next_page_handle = 0x1000ULL;
    st.heap_allocated_bytes = 0;
    st.physical_pages_bytes = 0;
    st.virtual_committed_bytes = 0;
    st.virtual_reserved_bytes = 0;
    st.mapped_physical_bytes = 0;
    st.peak_working_set_bytes = 0;
    st.swap_scratch.clear();
    st.swap_scratch.shrink_to_fit();
    for (const auto& slab : st.compact_slabs) {
        xmem_arena().release(slab.base);
    }
    st.compact_slabs.clear();
    st.compact_slabs_total_bytes = 0;
    st.compact_slabs_released = 0;
    st.retired_frames.clear();
    st.retired_frame_queue.clear();
    for (const auto& rs : st.retired_stores) {
        default_guest_heap().free(rs.store_va);
    }
    st.retired_stores.clear();
    st.retire_epoch = 0;
    st.last_retired_frame_sweep_epoch = 0;
    st.last_retired_frame_sweep_us = 0;
    st.retired_stores_reclaimed = 0;
    st.retired_stores_since_segment_reclaim = 0;
    st.retired_forced = 0;
    st.over_limit_grows = 0;
    st.over_limit_wait = {};
    st.slab_reclaim_plan.clear_results();
    st.slab_reclaim_telemetry = {};
    st.slab_reclaim_descs.clear();
    st.slab_evac_runs.clear();
    st.last_evac_slab_count = 0;
    st.last_evac_soft_limit = 0;
    g_retired_over_limit_cap_bytes.store(kDefaultRetiredOverLimitCapBytes, std::memory_order_relaxed);
    g_over_limit_reader_wait_us.store(kDefaultOverLimitReaderWaitUs, std::memory_order_relaxed);
    g_defer_pool_view_commit.store(kDefaultDeferPoolViewCommit, std::memory_order_relaxed);
    g_defer_pool_view_commit_force_small.store(false, std::memory_order_relaxed);
    g_compact_slab_reclaim_threshold_bytes.store(
        kDefaultCompactSlabReclaimThresholdBytes, std::memory_order_relaxed);
}

void xmem_set_defer_pool_view_commit_for_testing(bool enabled) {
    g_defer_pool_view_commit.store(enabled, std::memory_order_relaxed);
    g_defer_pool_view_commit_force_small.store(enabled, std::memory_order_relaxed);
}

void xmem_set_retire_clock_for_testing(uint64_t us) {
    g_frozen_clock_us.store(us, std::memory_order_relaxed);
}

void xmem_set_compact_slab_reclaim_threshold_for_testing(uint64_t bytes) {
    g_compact_slab_reclaim_threshold_bytes.store(bytes, std::memory_order_relaxed);
}

void xmem_set_retired_over_limit_cap_for_testing(uint64_t bytes) {
    g_retired_over_limit_cap_bytes.store(bytes, std::memory_order_relaxed);
}

void xmem_set_over_limit_reader_wait_for_testing(uint64_t us) {
    g_over_limit_reader_wait_us.store(us, std::memory_order_relaxed);
}

size_t xmem_retired_store_count_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.retired_stores.size();
}

uint64_t xmem_retired_stores_reclaimed_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.retired_stores_reclaimed;
}

XMemCompactSlabSummary xmem_compact_slab_summary() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    XMemCompactSlabSummary out;
    out.bytes = st.compact_slabs_total_bytes;
    out.count = st.compact_slabs.size();
    for (const auto& slab : st.compact_slabs) {
        out.max_end = std::max(out.max_end, slab.base + slab.size);
    }
    out.released = st.compact_slabs_released;
    out.retired = st.retired_frames.size() + st.retired_stores.size();
    out.retired_forced = st.retired_forced;
    out.over_limit_grows = st.over_limit_grows;
    out.over_limit_reader_waits = st.over_limit_wait.waits;
    out.over_limit_reader_wait_hits = st.over_limit_wait.hits;
    return out;
}

uint64_t xmem_compact_slab_bytes_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.compact_slabs_total_bytes;
}

size_t xmem_compact_slab_count_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.compact_slabs.size();
}

uint64_t xmem_compact_slab_max_va_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.compact_slabs.empty()) {
        return 0;
    }
    const auto& last = st.compact_slabs.back();
    return last.base + last.size;
}

uint64_t xmem_compact_slabs_released_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.compact_slabs_released;
}

xmem_slab_reclaim::SlabReclaimTelemetry xmem_slab_reclaim_telemetry_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.slab_reclaim_telemetry;
}

size_t xmem_retired_frame_count_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    return st.retired_frames.size();
}

bool xmem_verify_compact_slab_invariants_for_testing() {
    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    uint64_t sum_bytes = 0;
    for (size_t i = 0; i < st.compact_slabs.size(); ++i) {
        const auto& s = st.compact_slabs[i];
        if (s.size == 0 || (s.base % kXMemPageSize64K) != 0 || (s.size % kXMemPageSize64K) != 0) {
            return false;
        }
        if (i > 0 && st.compact_slabs[i - 1].base + st.compact_slabs[i - 1].size > s.base) {
            return false;
        }
        sum_bytes += s.size;
    }
    if (sum_bytes != st.compact_slabs_total_bytes) {
        return false;
    }
    std::vector<uint32_t> expected_homed(st.compact_slabs.size(), 0);
    std::vector<uint32_t> expected_mapped(st.compact_slabs.size(), 0);
    std::vector<uint32_t> expected_retired(st.compact_slabs.size(), 0);
    auto slab_index_of = [&](uint64_t va) -> std::ptrdiff_t {
        const auto* s = find_compact_slab_locked(st, va);
        if (s == nullptr) {
            return -1;
        }
        return s - st.compact_slabs.data();
    };
    for (const auto& [handle, page] : st.physical_pages) {
        if (page->home_va == 0) {
            continue;
        }
        const std::ptrdiff_t idx = slab_index_of(page->home_va);
        if (idx >= 0) {
            ++expected_homed[static_cast<size_t>(idx)];
            if (!page->window_slots.empty()) {
                ++expected_mapped[static_cast<size_t>(idx)];
            }
            if (st.retired_frames.count(page->home_va) != 0) {
                return false;
            }
            auto mh = st.moved_homes.find(page->home_va);
            if (mh == st.moved_homes.end() || mh->second != handle) {
                return false;
            }
        }
    }
    for (const uint64_t rva : st.retired_frames) {
        const std::ptrdiff_t idx = slab_index_of(rva);
        if (idx >= 0) {
            ++expected_retired[static_cast<size_t>(idx)];
        }
    }
    for (size_t i = 0; i < st.compact_slabs.size(); ++i) {
        const auto& s = st.compact_slabs[i];
        if (s.homed_frames != expected_homed[i] || s.mapped_frames != expected_mapped[i] ||
            s.retired_frames != expected_retired[i]) {
            return false;
        }
    }
    return true;
}

void register_dstorage_virtual_file(std::string_view path, std::vector<uint8_t> data) {
    const std::string normalized = win32::normalize_path(path);
    if (normalized.empty()) {
        return;
    }
    auto& ds = dstorage_state();
    std::unique_lock<std::shared_mutex> lock(ds.mutex);
    ds.virtual_files[normalized] = std::move(data);
}

void unregister_dstorage_virtual_file(std::string_view path) {
    const std::string normalized = win32::normalize_path(path);
    auto& ds = dstorage_state();
    std::unique_lock<std::shared_mutex> lock(ds.mutex);
    ds.virtual_files.erase(normalized);
}

void clear_dstorage_virtual_files() {
    auto& ds = dstorage_state();
    std::unique_lock<std::shared_mutex> lock(ds.mutex);
    ds.virtual_files.clear();
}

void set_dstorage_host_callbacks(DStorageHostOpenCallback open_cb,
                                 DStorageHostReadCallback read_cb) {
    auto& ds = dstorage_state();
    std::unique_lock<std::shared_mutex> lock(ds.mutex);
    ds.host_open_cb = std::move(open_cb);
    ds.host_read_cb = std::move(read_cb);
}

Pg6HResult dstorage_file_read_at(Pg6IDStorageFile* file, uint64_t offset, void* dst, uint32_t size) {
    if (file == nullptr) {
        return E_INVALIDARG_HR;
    }
    return static_cast<DStorageFileImpl*>(file)->read_at(offset, dst, size);
}

void dstorage_file_read_batch(DStorageBatchRead* reads, size_t n) {
    constexpr size_t kMax = kHttpfsMaxReadv;
    for (size_t base = 0; base < n; base += kMax) {
        DStorageBatchRead* const group = reads + base;
        const size_t count = std::min(n - base, kMax);
        const HostAllocTagScope alloc_tag(HostAllocTag::DStorage);
        dstorage::ScopedWindowBatchStaging staged;
        std::array<HttpfsReadvItem, kMax> items;
        std::array<size_t, kMax> owner{};
        std::array<bool, kMax> batched{};
        std::array<DStorageFileImpl*, kMax> locked_files{};
        std::array<int32_t, kMax> locked_handles{};
        std::array<HttpfsMailboxClient*, kMax> locked_clients{};
        std::array<std::shared_lock<std::shared_mutex>, kMax> locks;
        size_t locked = 0;
        size_t m = 0;
        HttpfsMailboxClient* client = nullptr;
        for (size_t i = 0; i < count; ++i) {
            auto* file = static_cast<DStorageFileImpl*>(group[i].file);
            if (file == nullptr || group[i].dst == nullptr || group[i].size == 0) {
                continue;
            }
            size_t slot = locked;
            for (size_t k = 0; k < locked; ++k) {
                if (locked_files[k] == file) {
                    slot = k;
                }
            }
            if (slot == locked) {
                if (!file->batch_target(&locks[locked], &locked_handles[locked], &locked_clients[locked])) {
                    continue;
                }
                locked_files[locked++] = file;
            }
            const int32_t handle = locked_handles[slot];
            HttpfsMailboxClient* const file_client = locked_clients[slot];
            if (client != nullptr && client != file_client) {
                continue;
            }
            client = file_client;
            void* io_dst = nullptr;
            if (!staged.prepare(i, group[i].dst, group[i].size, &io_dst)) {
                continue;
            }
            items[m] = HttpfsReadvItem{handle, group[i].offset, io_dst, group[i].size, -1};
            owner[m] = i;
            batched[i] = true;
            ++m;
        }
        if (m >= 2 && client->supports_readv()) {
            client->readv(items.data(), m);
            for (size_t j = 0; j < m; ++j) {
                const size_t idx = owner[j];
                const int64_t got = items[j].result;
                group[idx].hr = got < 0 ? E_FAIL_HR
                                : static_cast<uint64_t>(got) < group[idx].size ? E_EOF_HR : S_OK_HR;
                if (group[idx].hr == S_OK_HR) {
                    staged.commit(idx, group[idx].dst, group[idx].size);
                }
            }
        } else {
            std::fill(batched.begin(), batched.end(), false);
        }
        for (auto& lock : locks) {
            if (lock.owns_lock()) {
                lock.unlock();
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (!batched[i]) {
                group[i].hr = dstorage_file_read_at(group[i].file, group[i].offset, group[i].dst, group[i].size);
            }
        }
    }
}

void reset_dstorage_for_testing() {
    auto& ds = dstorage_state();
    std::unique_lock<std::shared_mutex> lock(ds.mutex);
    ds.virtual_files.clear();
    ds.host_open_cb = nullptr;
    ds.host_read_cb = nullptr;
    ds.staging_buffer_size = kDefaultStagingBufferSize;
}

void set_game_input_state(playgta6::InputState* shared_state, SeqlockMode mode) {
    auto& gi = game_input_state();
    std::lock_guard<std::mutex> lock(gi.mutex);
    gi.shared_state = shared_state;
    gi.reader.attach(shared_state, mode);
    gi.attached.store(shared_state != nullptr, std::memory_order_release);
    gi.accum_mouse_x = 0;
    gi.accum_mouse_y = 0;
    gi.latch_last_buttons = 0;
    gi.latch_pending = 0;
    gi.seq_bias = 0;
    gi.latch_emitted = false;
}

void sample_game_input_presses() {
    auto& gi = game_input_state();
    if (!gi.attached.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(gi.mutex);
    sample_game_input_presses_locked(gi);
}

void set_game_input_press_sampler(bool enabled) {
    // Dedicated `pg6-gameinput` thread eliminated (#2419, #663): press edges are sampled on
    // input-state writes, mmdevice's <= 10 ms service ticks, and IGameInput::GetCurrentReading.
    if (enabled) {
        sample_game_input_presses();
    }
}

playgta6::InputState* get_game_input_state() {
    auto& gi = game_input_state();
    std::lock_guard<std::mutex> lock(gi.mutex);
    return gi.shared_state;
}

void set_game_input_deadzone(const DeadzoneConfig& config) {
    auto& gi = game_input_state();
    std::lock_guard<std::mutex> lock(gi.mutex);
    gi.reader.set_deadzone(config);
}

size_t register_all_scarlett_exports() {
    using win32::export_entry;
    using win32::register_exports;

    static std::mutex reg_mutex;
    std::lock_guard<std::mutex> lock(reg_mutex);

    size_t total = 0;
    total += register_exports(
        "xmem.dll",
        {
            export_entry("XMemAlloc", &pg6_xbox_XMemAlloc),
            export_entry("XMemSetAllocationHooks", &pg6_xbox_XMemSetAllocationHooks),
            export_entry("XMemAllocDefault", &pg6_xbox_XMemAllocDefault),
            export_entry("XMemAllocatePhysicalPages", &pg6_xbox_XMemAllocatePhysicalPages),
            export_entry("XMemFree", &pg6_xbox_XMemFree),
            export_entry("XMemFreeDefault", &pg6_xbox_XMemFreeDefault),
            export_entry("XMemFreePhysicalPages", &pg6_xbox_XMemFreePhysicalPages),
            export_entry("XMemGetWorkingSetStatistics", &pg6_xbox_XMemGetWorkingSetStatistics),
            export_entry("XMemIsToolsMemAvailable", &pg6_xbox_XMemIsToolsMemAvailable),
            export_entry("XMemMapPhysicalPages", &pg6_xbox_XMemMapPhysicalPages),
            export_entry("XMemMapPhysicalPagesScatter", &pg6_xbox_XMemMapPhysicalPagesScatter),
            export_entry("XMemTransferMemory", &pg6_xbox_XMemTransferMemory),
            export_entry("XMemVirtualAlloc", &pg6_xbox_XMemVirtualAlloc),
        });

    total += register_exports(
        "XCRDAPI.dll",
        {
            export_entry("DStorageGetFactory", &pg6_xbox_DStorageGetFactory),
        });

    total += register_exports(
        "xg_xs.dll",
        {
            export_entry("XGCreateTextureComputer", &pg6_xbox_XGCreateTextureComputer),
            export_entry("XGSuggestSwizzleMode", &pg6_xbox_XGSuggestSwizzleMode),
        });

    total += register_exports(
        "GameInput.dll",
        {
            export_entry("GameInputCreate", &pg6_xbox_GameInputCreate, 1u),
        });

    return total;
}

}  // namespace playgta6::os::scarlett

// ---------------------------------------------------------------------------
// extern "C" entrypoints
// ---------------------------------------------------------------------------

extern "C" {

void* pg6_xbox_XMemAlloc(size_t size, uint64_t attributes) {
    playgta6::os::scarlett::XMemAllocHookFn hook = nullptr;
    {
        auto& st = playgta6::os::scarlett::xmem_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        hook = st.alloc_hook;
    }
    if (hook != nullptr) {
        return hook(size, attributes);
    }
    if (const uint64_t routine = playgta6::os::scarlett::guest_hook_routine(0); routine != 0) {
        const uint64_t va = playgta6::os::scarlett::call_guest_routine(routine, size, attributes);
        return playgta6::os::scarlett::host_of(va);
    }
    return pg6_xbox_XMemAllocDefault(size, attributes);
}

void pg6_xbox_XMemSetAllocationHooks(uint64_t alloc_routine, uint64_t free_routine) {
    auto& st = playgta6::os::scarlett::xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.guest_alloc_routine = alloc_routine;
    st.guest_free_routine = free_routine;
}

void* pg6_xbox_XMemAllocDefault(size_t size, uint64_t attributes) {
    using namespace playgta6::os::scarlett;
    const size_t align = decode_xmem_alignment(attributes);
    void* ptr = aligned_alloc_bytes(size, align);
    if (ptr == nullptr) {
        playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    if ((attributes & kXMemAttrZeroInitBit) != 0 && size > 0) {
        std::memset(ptr, 0, size);
    }

    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.heap_allocs.emplace(ptr, HeapAllocation{size, align, attributes});
    st.heap_allocated_bytes += size;
    st.update_peak_locked();
    return ptr;
}

void pg6_xbox_XMemFree(void* address, uint64_t attributes) {
    if (address == nullptr) {
        return;
    }
    playgta6::os::scarlett::XMemFreeHookFn hook = nullptr;
    {
        auto& st = playgta6::os::scarlett::xmem_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        hook = st.free_hook;
    }
    if (hook != nullptr) {
        hook(address, attributes);
        return;
    }
    if (const uint64_t routine = playgta6::os::scarlett::guest_hook_routine(1); routine != 0) {
        // The title's allocator may hand out translated-window addresses: the guest routine gets
        // the address it returned, in whatever form the import thunk passed it (O31).
        playgta6::os::scarlett::call_guest_routine(routine, playgta6::os::scarlett::guest_of_arg(address), attributes);
        return;
    }
    pg6_xbox_XMemFreeDefault(address, attributes);
}

void pg6_xbox_XMemFreeDefault(void* address, uint64_t attributes) {
    (void)attributes;
    if (address == nullptr) {
        return;
    }
    using namespace playgta6::os::scarlett;
    size_t align = kMinAlignment;
    {
        auto& st = xmem_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        auto it = st.heap_allocs.find(address);
        if (it == st.heap_allocs.end()) {
            playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
            return;
        }
        align = it->second.alignment;
        st.heap_allocated_bytes -= it->second.size;
        st.heap_allocs.erase(it);
    }
    aligned_free_bytes(address, align);
}

int32_t pg6_xbox_XMemAllocatePhysicalPages(uint64_t attributes, size_t* num_pages, uint64_t* page_array) {
    using namespace playgta6::os::scarlett;
    if (num_pages == nullptr || page_array == nullptr || *num_pages == 0) {
        playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
        return 0;
    }

    // The title sizes every page set in 64 KiB units (attributes 0x180 / 0x280 / 0x380); the
    // page-size bits of the runtime's own flag encoding are honoured for host callers.
    const uint64_t page_size = decode_physical_page_size(static_cast<uint32_t>(attributes));
    const size_t count = *num_pages;

    std::vector<std::shared_ptr<PhysicalPage>> created;
    created.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto page = std::make_shared<PhysicalPage>();
        page->page_size = page_size;
        page->attributes = attributes;
        created.push_back(std::move(page));
    }

    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    // Frame numbers in 4 KiB units: a page of page_size bytes takes page_size / 4 KiB numbers,
    // aligned to that (O30; see the physical page model above).
    const uint64_t frames = page_size / kXMemPageSize4K;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t handle = align_up_u64(st.next_page_handle, frames);
        st.next_page_handle = handle + frames;
        created[i]->handle = handle;
        page_array[i] = handle;
        st.physical_pages.emplace(handle, std::move(created[i]));
        st.physical_pages_bytes += page_size;
    }
    st.update_peak_locked();
    return 1;
}

int32_t pg6_xbox_XMemFreePhysicalPages(size_t num_pages, const uint64_t* page_array) {
    using namespace playgta6::os::scarlett;
    if (num_pages == 0 || page_array == nullptr) {
        playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
        return 0;
    }

    auto& st = xmem_state();
    std::unique_lock<std::mutex> lock(st.mutex);
    wait_idle_locked(st, lock);  // R40
    for (size_t i = 0; i < num_pages; ++i) {
        if (st.physical_pages.find(page_array[i]) == st.physical_pages.end()) {
            playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
            return 0;
        }
    }
    for (size_t i = 0; i < num_pages; ++i) {
        auto it = st.physical_pages.find(page_array[i]);
        if (it != st.physical_pages.end()) {
            // Freed while mapped: the slots stop referring to it (their memory stays as is). R40:
            // only then: a walk over every mapped slot per freed page, under the lock, stalled
            // every other thread's map/unmap.
            for (auto sit = st.page_slots.begin(); it->second->mapped_slots > 0 && sit != st.page_slots.end();) {
                sit = sit->second == page_array[i] ? st.page_slots.erase(sit) : std::next(sit);
            }
            st.mapped_physical_bytes -= it->second->mapped_slots * it->second->page_size;
            st.physical_pages_bytes -= it->second->page_size;
            if (it->second->home_va != 0) {
                compact_slab_note_home_removed_locked(
                    st, it->second->home_va, !it->second->window_slots.empty());
                st.moved_homes.erase(it->second->home_va);
            }
            if (it->second->store_va != 0) {
                playgta6::os::default_guest_heap().free(it->second->store_va);
            }
            release_shared_locked(*it->second);  // views still mapped keep the memory alive
            st.physical_pages.erase(it);
        }
    }
    maybe_release_empty_compact_slabs_locked(st);
    return 1;
}

void* pg6_xbox_XMemMapPhysicalPages(void* virtual_address, size_t num_pages, const uint64_t* page_array) {
    using namespace playgta6::os::scarlett;
    if (num_pages == 0 || (virtual_address == nullptr && page_array == nullptr)) {
        playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    uint64_t page_size = kXMemPageSize64K;
    if (page_array != nullptr) {
        auto& st = xmem_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        auto it = st.physical_pages.find(page_array[0]);
        if (it == st.physical_pages.end()) {
            playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        page_size = it->second->page_size;
    }
    void* base = virtual_address;
    if (base == nullptr) {
        // No address: a fresh guest heap block holds the pages (released by
        // xmem_unmap_physical_pages).
        const size_t align = static_cast<size_t>(std::min<uint64_t>(page_size, kXMemPageSize64K));
        base = aligned_alloc_bytes(static_cast<size_t>(num_pages * page_size), align, true);
        if (base == nullptr) {
            playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_NOT_ENOUGH_MEMORY);
            return nullptr;
        }
        auto& st = xmem_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.owned_blocks[guest_of(base)] = OwnedBlock{num_pages * page_size, align};
    }
    // A caller's address may be a translated-window VA (O29: guest_of_arg decodes the thunk's form).
    const uint64_t base_va = virtual_address != nullptr ? guest_of_arg(virtual_address) : guest_of(base);
    // (map_slots turns a mirrored reservation's window VAs into its arena VAs, O37.)
    std::vector<uint64_t> vas(num_pages);
    for (size_t i = 0; i < num_pages; ++i) {
        vas[i] = base_va + i * page_size;
    }
    if (!map_slots(vas.data(), num_pages, page_array)) {
        if (virtual_address == nullptr) {
            xmem_unmap_physical_pages(base);
        }
        return nullptr;
    }
    // The caller's address in the form the thunk translates back to the same VA.
    return virtual_address != nullptr ? host_of(base_va) : base;
}

int32_t pg6_xbox_XMemMapPhysicalPagesScatter(const uint64_t* virtual_addresses,
                                             size_t num_pages,
                                             const uint64_t* page_array) {
    using namespace playgta6::os::scarlett;
    if (num_pages == 0 || virtual_addresses == nullptr) {
        playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
        return 0;
    }
    return map_slots(virtual_addresses, num_pages, page_array) ? 1 : 0;
}

void* pg6_xbox_XMemVirtualAlloc(void* address,
                                size_t size,
                                uint32_t allocation_type,
                                uint32_t xmem_flags,
                                uint32_t protect) {
    (void)xmem_flags;  // memory category for the title's budgets; one guest pool here
    using namespace playgta6::os::scarlett;
    namespace os = playgta6::os;
    if (size == 0) {
        os::win32::SetLastError(os::win32::ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    // Console-only flags (MEM_LARGE_PAGES, MEM_TOP_DOWN, MEM_WRITE_WATCH, ...) are accepted; only
    // MEM_RESERVE / MEM_COMMIT select the operation, large pages are normal 64 KiB pages.
    const bool want_reserve = (allocation_type & os::kMemReserve) != 0;
    const bool want_commit = (allocation_type & os::kMemCommit) != 0;
    os::PageProtect pp = os::PageProtect::NoAccess;
    if ((!want_reserve && !want_commit) || !xmem_protect(protect, pp)) {
        os::win32::SetLastError(os::win32::ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    const uint64_t page_align =
        (allocation_type & kXMemFlagLargePages) != 0 ? kXMemPageSize64K : os::kPageSize;
    const uint64_t aligned_size = align_up_u64(size, page_align);
    if (aligned_size < size) {
        os::win32::SetLastError(os::win32::ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }

    ensure_virtual_free_hook_installed();
    auto& st = xmem_state();
    std::unique_lock<std::mutex> lock(st.mutex);
    wait_idle_locked(st, lock);  // R40: commits in place, replaces placeholders under mapped slots
    os::VirtualMemoryArena& arena = xmem_arena();
    // O37: an address inside a reservation handed out at a window range means its arena VA (the
    // import thunk passes the window VA's host page; a direct caller may pass the window VA).
    if (address != nullptr && !st.mirrors.empty()) {
        const uint64_t g = unmirror(guest_of_arg(address));
        if (mirror_window_va_locked(st, g) != 0) {
            address = host_of(g);
        }
    }

    // Committing an existing XMemVirtualAlloc reservation (whole or sub-range) in place.
    if (address != nullptr && !want_reserve && want_commit) {
        const uint64_t raw_va = guest_of(address);
        if (raw_va > UINT64_MAX - size) {
            os::win32::SetLastError(os::win32::ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        const uint64_t req_start = os::align_down(raw_va, os::kPageSize);
        uint64_t req_end = 0;
        if (!os::align_up_checked(raw_va + size, page_align, req_end)) {
            os::win32::SetLastError(os::win32::ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        const uint64_t req_size = req_end - req_start;
        VirtualRegion* existing = st.region_containing_locked(req_start, req_size);
        if (existing != nullptr) {
            if (existing->phantom || existing->translated || existing->shared ||
                existing->pool_view_deferred) {
                os::win32::SetLastError(os::win32::ERROR_INVALID_PARAMETER);
                return nullptr;
            }
            uint64_t newly = 0;
            if (!arena.commit(req_start, req_size, pp, &newly)) {
                os::win32::SetLastError(os::win32::ERROR_NOT_ENOUGH_MEMORY);
                return nullptr;
            }
            existing->committed_bytes += newly;
            if (existing->committed_bytes >= existing->size) {
                existing->committed = true;
            }
            existing->protect = protect;
            st.virtual_committed_bytes += newly;
            if (newly != 0) {
                st.update_peak_locked();
            }
            if (const uint64_t w = mirror_window_va_locked(st, req_start)) {
                const uint64_t slot_lo = os::align_down(req_start, kXMemPageSize64K);
                const uint64_t slot_hi = align_up_u64(req_end, kXMemPageSize64K);
                if (const uint64_t w_lo = mirror_window_va_locked(st, slot_lo)) {
                    for (uint64_t off = 0; off < slot_hi - slot_lo; off += kXMemPageSize64K) {
                        os::guest_window::map_slot(w_lo + off, static_cast<uint8_t*>(host_of(slot_lo)) + off);
                    }
                }
                return host_of(w);  // O37: a mirrored region, in the title's form
            }
            return host_of(req_start);
        }
        // Not one of ours: plain VirtualAlloc semantics on whatever the arena has reserved there.
        const uint64_t committed =
            arena.virtual_alloc(raw_va, aligned_size, os::kMemCommit, pp);
        if (committed == 0) {
            os::win32::SetLastError(os::win32::ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        if (const uint64_t w = mirror_window_va_locked(st, committed)) {
            const uint64_t slot_lo = os::align_down(committed, kXMemPageSize64K);
            const uint64_t slot_hi = align_up_u64(committed + aligned_size, kXMemPageSize64K);
            if (const uint64_t w_lo = mirror_window_va_locked(st, slot_lo)) {
                for (uint64_t off = 0; off < slot_hi - slot_lo; off += kXMemPageSize64K) {
                    os::guest_window::map_slot(w_lo + off, static_cast<uint8_t*>(host_of(slot_lo)) + off);
                }
            }
            return host_of(w);
        }
        return host_of(committed);
    }

    // O27: CPU / GPU windows (xmem_windows.h). Under the phantom policy a GPU window gets an
    // address outside the guest pool and no arena reservation.
    playgta6::os::xmem_windows::WindowKind window_kind{};
    const bool window =
        address == nullptr && playgta6::os::xmem_windows::classify(allocation_type, protect, aligned_size, &window_kind);
    const bool phantom = window && playgta6::os::xmem_windows::place_phantom(window_kind);
    // R19: the (first) CPU window goes to the translated range when that policy and the window
    // table are on; it needs no arena reservation.
    const bool translated = window && !phantom && !st.translated_window_live &&
                            playgta6::os::xmem_windows::place_translated(window_kind) &&
                            os::guest_window::enabled() && aligned_size <= os::guest_window::kWindowMaxSize &&
                            !want_commit;

    // A non-null address is a placement request that must be honoured exactly.
    // Placeholders (MEM_RESERVE_PLACEHOLDER / MEM_REPLACE_PLACEHOLDER) are the arena's.
    const uint32_t placeholder_bits =
        allocation_type & (os::kMemReservePlaceholder | os::kMemReplacePlaceholder);
    const uint32_t arena_type =
        (want_reserve ? os::kMemReserve : 0u) | (want_commit ? os::kMemCommit : 0u) | placeholder_bits;
    // O36/O37: classify the first CPU window past the translated one as the streaming page pool's
    // view (never directly dereferenced by guest code — xmem_windows.h:22-26) and subsequent CPU
    // windows as mirrored GPU-buffer windows. On Wasm64 (__EMSCRIPTEN__), the deferred pool view
    // is placed in the phantom VA space (above 16 GiB via xmem_windows::reserve_phantom) so it
    // consumes 0 bytes of the [4 GiB, 16 GiB) linear-memory VA arena; mirrored CPU windows stay
    // bottom-up in the arena because GPU buffers commit there.
    const bool cpu_window_after_translated =
        window && window_kind == playgta6::os::xmem_windows::WindowKind::Cpu && !translated && !phantom &&
        st.translated_window_live;
    const bool is_pool_view = cpu_window_after_translated && !st.pool_view_placed && !want_commit;
    const bool mirrored_window = cpu_window_after_translated && st.pool_view_placed;
    const bool defer_pool_view = is_pool_view && should_defer_pool_view_commit(aligned_size);

    uint64_t va = 0;
    bool shared = false;
    if (phantom) {
        va = playgta6::os::xmem_windows::reserve_phantom(aligned_size);
    } else if (translated) {
        va = os::guest_window::kWindowBase;
        st.translated_window_live = true;
    } else if (defer_pool_view && address == nullptr) {
        // Wasm64: allocate the deferred streaming pool view in phantom VA space (above 16 GiB) so
        // it takes 0 bytes from the [4 GiB, 16 GiB) Wasm64 linear-memory VA arena. `region.phantom`
        // stays false so pool_view_deferred keeps full page_slots / pool_va / CPU-window tracking.
        va = playgta6::os::xmem_windows::reserve_phantom(aligned_size);
    } else {
        // O36: native hosts: physical-page reservations (CPU windows, pool views and smaller ones:
        // the title maps its physical pages into them, the same page at several addresses) go to
        // the arena's shared zone, where every slot is a view of the page's own memory. GPU
        // windows stay in the arena (D3D12 reads their pages through the CPU window); placeholders
        // are the arena's.
        const bool physical_reserve = !want_commit && placeholder_bits == 0 &&
                                      (allocation_type & playgta6::os::xmem_windows::kMemPhysical) != 0;
        const bool gpu_window = window && window_kind == playgta6::os::xmem_windows::WindowKind::Gpu;
        if (physical_reserve && !gpu_window && address == nullptr && !os::guest_window::enabled() &&
            arena.has_shared_zone() && (aligned_size % kXMemPageSize64K) == 0) {
            va = arena.reserve_shared(aligned_size);
            if (va != 0) {
                shared = true;
            } else if (!st.shared_exhausted_logged) {
                st.shared_exhausted_logged = true;
                std::fprintf(stderr,
                             "[xmem] no shared-zone room for a %llu-byte window: it is placed in the arena "
                             "(its pages mapped at several addresses get copies)\n",
                             static_cast<unsigned long long>(aligned_size));
            }
        }
        if (va == 0) {
            try {
                if (mirrored_window && address == nullptr && !want_commit && placeholder_bits == 0) {
                    // Mirrored GPU-buffer CPU windows commit pages on demand; keep them bottom-up.
                    va = arena.reserve(0, aligned_size, pp, /*top_down=*/false);
                } else {
                    va = arena.virtual_alloc(guest_of(address), aligned_size, arena_type, pp);
                }
            } catch (const std::bad_alloc&) {
                va = 0;
            }
        }
    }
    if (va == 0) {
        os::win32::SetLastError(os::win32::ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    // O37: under the window memory models the title's XMemVirtualAlloc regions are handed out at
    // a window range above the CPU window, backed by this arena reservation slot for slot: stores
    // into them carry write marks. That covers its physical-page reservations, the placeholders it
    // splits into them, and (O36) its committed regions and the CPU windows past the translated one,
    // which it sub-allocates GPU buffers from. The first of those CPU windows is the page pool's
    // view (xmem_windows.h): the title never reads it and the keeper's frames live in it, so it
    // stays in the arena, as do plain reservations. XMem keeps using the arena VA; its result is
    // the window VA's form. Without room a region stays where it is (logged once).
    uint64_t mirror = 0;
    if (cpu_window_after_translated) {
        st.pool_view_placed = true;
    }
    const bool mirrored_kind =
        mirrored_window ||
        (!window && (want_commit || (allocation_type & os::kMemReservePlaceholder) != 0 ||
                     (allocation_type & playgta6::os::xmem_windows::kMemPhysical) != 0));
    if (address == nullptr && mirrored_kind && st.translated_window_live &&
        os::guest_window::enabled() && (va & (kXMemPageSize64K - 1)) == 0) {
        const uint64_t bytes = align_up_u64(aligned_size, kXMemPageSize64K);
        // Committed regions map all slots 1:1 immediately; uncommitted MEM_PHYSICAL and
        // placeholder reservations stay unmapped (kTrapDelta) until committed or populated via
        // XMemMapPhysicalPages so unmapped slots never create split pairs around alias runs.
        mirror = os::guest_window::map_runtime_range(host_of(va), bytes, want_commit);
        if (mirror != 0) {
            st.mirrors[va] = {mirror, bytes};
        } else if (!st.mirror_exhausted_logged) {
            st.mirror_exhausted_logged = true;
            std::fprintf(stderr,
                         "[xmem] no window range left for a %llu-byte region: it stays in the arena at "
                         "0x%llx (stores into it carry no write marks)\n",
                         static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(va));
        }
    }
    if ((allocation_type & os::kMemReservePlaceholder) != 0) {
        // A placeholder is not usable memory: it is split with VirtualFree and its pieces are
        // replaced by XMemVirtualAlloc(MEM_REPLACE_PLACEHOLDER), which become regions here.
        return mirror != 0 ? host_of(mirror) : host_of(va);
    }

    VirtualRegion region;
    region.base = host_of(va);
    region.size = static_cast<size_t>(aligned_size);
    region.alignment = static_cast<size_t>(kXMemPageSize64K);
    region.committed_bytes = want_commit ? aligned_size : 0;
    region.allocation_type = allocation_type;
    region.protect = protect;
    region.committed = want_commit;
    region.phantom = phantom;
    region.cpu_window = window && window_kind == playgta6::os::xmem_windows::WindowKind::Cpu;
    region.translated = translated;
    region.shared = shared;
    region.pool_view = is_pool_view;
    region.pool_view_deferred = defer_pool_view;

    if (!phantom && !translated && !defer_pool_view) {
        st.virtual_reserved_bytes += aligned_size;
    }
    if (want_commit) {
        st.virtual_committed_bytes += aligned_size;
    }
    st.virtual_regions[region.base] = region;
    st.region_index[va] = region.base;
    st.update_peak_locked();
    if (window) {
        playgta6::os::xmem_windows::Window w;
        w.base = va;
        w.size = aligned_size;
        w.kind = window_kind;
        w.protect = protect;
        w.phantom = phantom || defer_pool_view;
        playgta6::os::xmem_windows::note_window(w);  // may call alias listeners (they must not call back into xmem)
    }
    if (mirror != 0) {
        return host_of(mirror);  // the window VA (the thunk hands the title this address)
    }
    if (const uint64_t w = mirror_window_va_locked(st, va)) {
        if (want_commit || (allocation_type & playgta6::os::xmem_windows::kMemPhysical) == 0) {
            const uint64_t bytes = align_up_u64(aligned_size, kXMemPageSize64K);
            for (uint64_t off = 0; off < bytes; off += kXMemPageSize64K) {
                os::guest_window::map_slot(w + off, static_cast<uint8_t*>(host_of(va)) + off);
            }
        }
        return host_of(w);  // a piece replacing part of a mirrored placeholder
    }
    return region.base;
}

Pg6HResult pg6_xbox_XMemTransferMemory(void* dst, const void* src, size_t size, uint32_t flags) {
    (void)flags;
    if (size == 0) {
        return playgta6::os::gdk::S_OK_HR;
    }
    if (dst == nullptr || src == nullptr) {
        playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
        return playgta6::os::gdk::E_INVALIDARG_HR;
    }
    playgta6::os::xmem_lazy::transfer_lazy_aware(dst, src, size);
    return playgta6::os::gdk::S_OK_HR;
}

Pg6HResult pg6_xbox_XMemGetWorkingSetStatistics(Pg6XMemWorkingSetStats* stats) {
    using namespace playgta6::os::scarlett;
    if (stats == nullptr) {
        playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
        return playgta6::os::gdk::E_INVALIDARG_HR;
    }

    auto& st = xmem_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const uint64_t used =
        st.heap_allocated_bytes + st.physical_pages_bytes + st.virtual_committed_bytes;

    stats->total_physical_bytes = kConsoleTotalRamBytes;
    stats->title_budget_bytes = kConsoleTitleBudgetBytes;
    stats->heap_allocated_bytes = st.heap_allocated_bytes;
    stats->physical_pages_bytes = st.physical_pages_bytes;
    stats->virtual_committed_bytes = st.virtual_committed_bytes;
    stats->virtual_reserved_bytes = st.virtual_reserved_bytes;
    stats->mapped_physical_bytes = st.mapped_physical_bytes;
    stats->peak_working_set_bytes = st.peak_working_set_bytes;
    stats->available_title_bytes =
        used >= kConsoleTitleBudgetBytes ? 0ULL : (kConsoleTitleBudgetBytes - used);
    stats->tools_mem_bytes = 0ULL;
    stats->live_heap_allocations = static_cast<uint32_t>(st.heap_allocs.size());
    stats->live_physical_pages = static_cast<uint32_t>(st.physical_pages.size());
    stats->live_virtual_mappings = static_cast<uint32_t>(st.page_slots.size());  // mapped page slots
    stats->reserved = 0u;
    return playgta6::os::gdk::S_OK_HR;
}

int32_t pg6_xbox_XMemIsToolsMemAvailable(void) {
    return 0;
}

Pg6HResult pg6_xbox_DStorageGetFactory(const Pg6Guid* riid, void** ppv) {
    using namespace playgta6::os::scarlett;
    if (ppv == nullptr) {
        return playgta6::os::gdk::E_POINTER_HR;
    }
    *ppv = nullptr;
    if (riid != nullptr && *riid != kIidIUnknown && *riid != kIidIDStorageFactory) {
        return E_NOINTERFACE_HR;
    }
    auto* factory = new (std::nothrow) DStorageFactoryImpl();
    if (factory == nullptr) {
        return playgta6::os::gdk::E_OUTOFMEMORY_HR;
    }
    *ppv = static_cast<Pg6IDStorageFactory*>(factory);
    return playgta6::os::gdk::S_OK_HR;
}

Pg6HResult pg6_xbox_XGCreateTextureComputer(const Pg6XgTextureDesc* desc,
                                            Pg6IXGTextureAddressComputer** out_computer) {
    using namespace playgta6::os::scarlett;
    if (out_computer == nullptr) {
        return playgta6::os::gdk::E_POINTER_HR;
    }
    *out_computer = nullptr;
    if (desc == nullptr || desc->width == 0 || desc->depth_or_array_size == 0) {
        return playgta6::os::gdk::E_INVALIDARG_HR;
    }
    if (desc->dimension != kXgDimensionTexture1D && desc->height == 0) {
        return playgta6::os::gdk::E_INVALIDARG_HR;
    }
    auto* comp = new (std::nothrow) XGTextureAddressComputerImpl(*desc);
    if (comp == nullptr) {
        return playgta6::os::gdk::E_OUTOFMEMORY_HR;
    }
    *out_computer = static_cast<Pg6IXGTextureAddressComputer*>(comp);
    return playgta6::os::gdk::S_OK_HR;
}

uint32_t pg6_xbox_XGSuggestSwizzleMode(const Pg6XgTextureDesc* desc) {
    using namespace playgta6::os::scarlett;
    if (desc == nullptr || desc->width == 0) {
        return kXgTileModeInvalid;
    }
    // WebGPU textures consume linear row-major upload layouts cleanly without GPU unswizzling.
    return kXgTileModeLinear;
}

Pg6HResult pg6_xbox_GameInputCreate(Pg6IGameInput** game_input) {
    using namespace playgta6::os::scarlett;
    if (game_input == nullptr) {
        return playgta6::os::gdk::E_POINTER_HR;
    }
    *game_input = nullptr;
    auto* impl = new (std::nothrow) GameInputImpl();
    if (impl == nullptr) {
        return playgta6::os::gdk::E_OUTOFMEMORY_HR;
    }
    *game_input = static_cast<Pg6IGameInput*>(impl);
    return playgta6::os::gdk::S_OK_HR;
}

size_t pg6_xbox_scarlett_register_all(void) {
    return playgta6::os::scarlett::register_all_scarlett_exports();
}

}  // extern "C"

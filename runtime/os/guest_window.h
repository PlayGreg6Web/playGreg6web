#pragma once

// Translated CPU window (task R19, prototype; off unless a test or the boot configuration turns
// it on). Design, alternatives and measurements: recomp/src/lift/memory.rs (lifter side) and the
// section "R19: a translated window" in os/vmem.h.
//
// The title reserves a 16 GiB CPU window (24 GiB on the other console profile) and maps 64 KiB
// pool pages at arbitrary window slots (os/xmem_windows.h). The browser's identity-mapped guest
// pool is 12 GiB, so the window lives *outside* linear memory, at guest VAs
// [kWindowBase, kWindowBase + kWindowMaxSize) (above the 16 GiB wasm64 maximum), and every access
// to it translates through a per-64 KiB-slot delta table:
//
//     host = va + __playgta6_window_table[(va - kWindowBase) >> 16]        (window VAs)
//     host = va + __playgta6_guest_base                                    (everything else)
//
// A mapped slot's delta points the whole 64 KiB window page at the host bytes of the pool page
// mapped there; an unmapped slot holds kTrapDelta, which moves the address to >= 2^63: beyond any
// wasm64 memory (the access traps "out of bounds") and non-canonical natively (it faults). The
// table is 3 MiB of runtime memory (393,216 slots). Lifted code built with the lifter's
// `MemoryModel::Windowed` reads the same table; translate() below is the one runtime-side
// implementation every host consumer must use for guest pointers that may point into the window.
//
// Host code and the window: a guest buffer inside the window is contiguous in guest VA space but
// its slots may be backed by non-adjacent host pages. Code that takes (pointer, length) must
// either copy segment by segment (copy_from_guest / copy_to_guest) or ask for a contiguous view
// (contiguous(), which succeeds when every slot of the range is backed by host-adjacent pages, the
// common case when the title maps consecutive pool pages at consecutive window slots).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "os/reader_epochs.h"

namespace playgta6::os::guest_window {

inline constexpr uint64_t kSlotBytes = 64ull << 10;
inline constexpr uint32_t kSlotShift = 16;
inline constexpr uint64_t kWindowBase = 0x4'0000'0000ull;     // 16 GiB: above wasm64 memory
inline constexpr uint64_t kWindowMaxSize = 0x6'0000'0000ull;  // 24 GiB (larger console profile)
inline constexpr uint64_t kWindowSlots = kWindowMaxSize / kSlotBytes;
inline constexpr uint64_t kTrapDelta = 1ull << 63;

// Turns the translated window on (window VAs translate through the table) or off (default; every
// slot unmapped). Off -> on keeps nothing: all slots start unmapped.
void set_enabled(bool enabled);
bool enabled();

inline constexpr bool in_window(uint64_t va) {
    return va - kWindowBase < kWindowMaxSize;
}

// Maps the window slot containing `window_va` onto the 64 KiB host page `host_page` (nullptr
// unmaps). Returns false outside the window.
bool map_slot(uint64_t window_va, void* host_page);
bool unmap_slot(uint64_t window_va);
// O36: maps a slot onto a host page that another slot already shows (an alias of the same
// physical page, e.g. a page the title maps at two addresses): like map_slot, but host pointers
// keep naming the page's own slot (guest_address), and a write mark on any slot of the group is
// a write mark on all of them (MarkPass). Remapping or unmapping the slot ends the alias.
bool map_alias_slot(uint64_t window_va, void* host_page);
// Atomically publishes a batch of slot mappings under one window-table lock with release ordering,
// so concurrent readers never observe partially relocated runs. Non-alias entries should precede
// alias entries targeting the same host page so alias groups include the page's primary slot.
struct SlotMapping {
    uint64_t window_va = 0;
    void* host_page = nullptr;
    bool alias = false;
};
void map_slots_batch(const SlotMapping* mappings, size_t count);
// Slots currently mapped as aliases (diagnostics, tests).
size_t alias_slot_count();
// Host page backing the slot of `window_va`, or nullptr if unmapped / outside.
void* slot_host(uint64_t window_va);

// Whether `va` translates through the window table right now (in the window, window on). Host
// consumers that validate guest pointers against an arena take the window path when this holds.
inline bool translated(uint64_t va) {
    return in_window(va) && enabled();
}

// The window part of translate(): `va` lies in the window.
void* translate_window(uint64_t va);

// The shared translation: host address of guest `va` (window slots through the table, everything
// else through __playgta6_guest_base). nullptr for an unmapped window slot. Outside the window
// (always, with the window off) the cost is one compare and a not-taken branch.
inline void* translate(uint64_t va) {
    if (in_window(va)) [[unlikely]] {
        return translate_window(va);
    }
    return reinterpret_cast<void*>(static_cast<uintptr_t>(__playgta6_guest_base + va));
}

// What a host consumer that must not see null for a non-null guest pointer uses (the generated
// import thunks): like translate(), but 0 stays null and an unmapped window slot gives the
// address the lifted code would access (va + kTrapDelta), so dereferencing it faults like the
// guest's own access would.
inline void* host_or_trap(uint64_t va) {
    if (in_window(va)) [[unlikely]] {
        void* host = translate_window(va);
        return host != nullptr ? host : reinterpret_cast<void*>(static_cast<uintptr_t>(va + kTrapDelta));
    }
    return va == 0 ? nullptr : reinterpret_cast<void*>(static_cast<uintptr_t>(__playgta6_guest_base + va));
}

// The reverse of translate(): the guest VA of host address `host`. A host page that backs a
// mapped window slot answers with the window VA (the address guest code knows the bytes by;
// a page mapped at several slots answers with one of them), an active Buffers bounce copy on the
// calling thread answers with its bounced guest VA, and anything else with
// host - __playgta6_guest_base. nullptr stays 0.
uint64_t guest_address(const void* host);

// High-bit tag distinguishing canonical guest-window VA sync keys from host pointer keys.
inline constexpr uint64_t kSyncKeyWindowTag = uint64_t{1} << 63;

// Resolves `host` to its guest window VA when the translated window is enabled and `host` points
// either into one of the calling thread's active Buffers bounce copies or into a currently mapped
// window slot. Returns 0 otherwise (window disabled, null, or flat/host memory). When non-null,
// `*out_is_bounce` is set to true iff `host` matched an active Buffers bounce copy.
uint64_t resolve_window_va(const void* host, bool* out_is_bounce = nullptr);

// When `host` is exactly the start of one of the calling thread's active Buffers bounce copies of
// `bytes` bytes, stops Buffers::finish() from copying that bounce back to the guest: a sync
// primitive that already synchronized with live guest memory must not have its newer fields (set
// by other threads since the copy was taken) overwritten by the stale bounce bytes.
void disarm_bounce_writeback(const void* host, size_t bytes);

// Canonical synchronization identity for `host`: when the translated window is enabled and `host`
// belongs to a window slot or an active bounce copy, returns `window_va | kSyncKeyWindowTag` so
// slot relocations and bounce copies share one stable key that never collides with host pointers.
inline uint64_t canonical_sync_key(const void* host) {
    if (enabled()) [[unlikely]] {
        if (const uint64_t va = resolve_window_va(host); va != 0) {
            return va | kSyncKeyWindowTag;
        }
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host));
}

// Host pointer for [va, va + len) when the range is host-contiguous (outside the window, or every
// window slot it touches mapped onto adjacent host pages), else nullptr.
void* contiguous(uint64_t va, size_t len);

// Segmented copies through translate(); false (nothing or a prefix copied) on an unmapped slot.
bool copy_from_guest(void* dst, uint64_t va, size_t len);
bool copy_to_guest(uint64_t va, const void* src, size_t len);
// memmove / memset between guest ranges (window or not), overlap-safe.
bool move_guest(uint64_t dst, uint64_t src, size_t len);
bool fill_guest(uint64_t dst, uint8_t value, size_t len);

// Write marks (O37; docs/wasm_abi.md "__playgta6_window_dirty"): the browser has no OS write
// watch, so window slots carry their own. Lifted code marks a slot after storing into it; host code
// that writes window memory marks the range after the write (mark_written; the segmented copies,
// fill, move and Buffers do it themselves) and remapping a slot marks it. A reader that keeps a
// copy of window memory takes the marks of its range (take_written: appends the offsets of the
// marked slots within the range, relative to `va` and clamped to 0, and clears them) before it
// compares, so a write racing with the comparison is reported again. take_written is false for a
// range outside the window or with the window off: such memory has no marks.
void mark_written(uint64_t va, size_t len);
bool take_written(uint64_t va, size_t len, std::vector<uint64_t>* slot_offsets);
// Runtime-owned window ranges (O37): the XMem layer hands the title its physical-page
// reservations at window VAs (their arena memory mapped slot by slot, in order), so the title's
// stores into them are marked like stores into its CPU window. Ranges come from
// [kRuntimeRangeBase, kWindowBase + kWindowMaxSize), the part of the window the 16 GiB console
// profile leaves free; a range whose slots are already mapped (a title window that large) is never
// handed out. `host` must be kSlotBytes-aligned and stay valid until unmap_runtime_range. Returns
// the window VA, or 0 (window off, misaligned, no room).
inline constexpr uint64_t kRuntimeRangeBase = kWindowBase + (uint64_t{16} << 30);
// When `map_slots` is true (default), all slots of the range are mapped 1:1 onto `host` right
// away; when false (uncommitted MEM_PHYSICAL / placeholder reservations), slots stay unmapped
// (kTrapDelta) until committed or populated by XMemMapPhysicalPages. A 1-slot unmapped guard gap
// is kept before and between runtime ranges so separate allocations never form split pairs.
uint64_t map_runtime_range(void* host, uint64_t bytes, bool map_slots = true);
void unmap_runtime_range(uint64_t va, uint64_t bytes);
// Host address behind window VA `va` of a runtime-owned range (the range's host memory, mapped or
// not), or nullptr when `va` lies in no such range.
void* runtime_range_host(uint64_t va);

// Scoped pin for a host thread writing directly into a mapped window range (writable Buffers
// in-place views, DirectStorage / ReadFile destinations). XMem run relocation waits for active
// write pins from other threads overlapping a relocated run before copying and switching frames.
class WritePin {
public:
    WritePin() = default;
    WritePin(uint64_t window_va, size_t bytes);
    WritePin(const WritePin&) = delete;
    WritePin& operator=(const WritePin&) = delete;
    WritePin(WritePin&& other) noexcept;
    WritePin& operator=(WritePin&& other) noexcept;
    ~WritePin();
    void release();

private:
    uint64_t id_ = 0;
};

// Temporarily suspends all active WritePins owned by the current thread for the duration of a
// blocking wait (e.g. contended EnterCriticalSection, AcquireSRWLock*, SleepConditionVariable*,
// WaitFor*, InitOnce*, Sleep) so concurrent XMemMapPhysicalPages run relocations never deadlock
// waiting on a sleeping thread. On destruction, waits for any in-flight overlapping relocation to
// publish its new window slots before restoring the thread's pins. Zero heap allocations for up
// to 4 concurrent pins per thread; a single relaxed atomic load when the process has no pins.
// The thread is also offline for reader epochs (os/reader_epochs.h) while the scope is held.
class ScopedSuspendWritePins {
public:
    ScopedSuspendWritePins();
    ScopedSuspendWritePins(const ScopedSuspendWritePins&) = delete;
    ScopedSuspendWritePins& operator=(const ScopedSuspendWritePins&) = delete;
    ~ScopedSuspendWritePins();

private:
    static constexpr size_t kInlineCap = 4;
    reader_epochs::OfflineScope offline_;  // first member: back online only after the pins
    uint64_t inline_ids_[kInlineCap] = {};
    size_t inline_count_ = 0;
    std::vector<uint64_t> extra_ids_;
};

// Scoped relocation fence held by XMem run relocation while copying live window frames and
// atomically publishing their new slot mappings. `try_begin` fails (without installing a fence)
// if another thread holds an active overlapping WritePin; while held, new or restored WritePins
// on overlapping slots wait until the relocation finishes publishing.
class RelocationScope {
public:
    RelocationScope() = default;
    RelocationScope(const RelocationScope&) = delete;
    RelocationScope& operator=(const RelocationScope&) = delete;
    RelocationScope(RelocationScope&& other) noexcept;
    RelocationScope& operator=(RelocationScope&& other) noexcept;
    ~RelocationScope();

    bool try_begin(uint64_t first_va, uint64_t last_va_inclusive);
    void end();

private:
    uint64_t id_ = 0;
};

bool has_other_thread_write_pin(uint64_t first_va, uint64_t last_va_inclusive);
void wait_other_thread_write_pins(uint64_t first_va, uint64_t last_va_inclusive);

struct PinEntryDiag {
    uint32_t tid = 0;
    uint64_t first_va = 0;
    uint64_t last_va = 0;
};

struct PinDiagnostics {
    static constexpr size_t kMaxEntryDiag = 16;
    uint32_t active_write_pins = 0;
    uint32_t suspended_write_pins = 0;
    uint32_t pin_waiters = 0;
    uint64_t pin_wait_count = 0;
    double max_pin_wait_ms = 0.0;
    double current_max_pin_wait_ms = 0.0;
    uint32_t suspended_pin_count = 0;
    PinEntryDiag suspended_pins[kMaxEntryDiag] = {};
};
PinDiagnostics pin_diagnostics();

// Verification (tests, and real-program runs): a reader that uses the marks also compares the
// unmarked slots and reports changes found there (note_verify_miss): a miss is a writer that did
// not mark.
void set_write_marks_verified(bool on);
bool write_marks_verified();
void note_verify_miss(uint64_t va);
// Whether the slot of `va` is marked written right now (no change to the mark): a change found in
// an unmarked page whose slot is marked by now was written while the reader compared (it is
// reported again), not missed.
bool write_marked(uint64_t va);
uint64_t verify_misses();

// O36: one pass over the marks (a submission's flush) with several readers. take_written clears a
// slot's mark, so a second reader of the same slot (two buffers sharing a slot, a relocated range
// inside a buffer) would no longer see it. A pass takes each slot's mark once, on its first query,
// and answers every later query of that slot in the same pass from that result.
class MarkPass {
public:
    // Starts a new pass (marks taken in earlier passes are not reported again).
    void begin();
    // take_written within the pass: false if [va, va + len) is not translated; otherwise appends
    // the offsets (from `va`, as take_written) of the slots marked when this pass first took them.
    bool take(uint64_t va, size_t len, std::vector<uint64_t>* slot_offsets);
    // Takes every marked slot of the window at once (one scan of the mark table, alias groups
    // expanded) and appends their slot numbers to `slots`; every later take() of this pass answers
    // from that scan. False (nothing taken) with the window off.
    bool take_dirty(std::vector<uint64_t>* slots);
    // Allocation-free query of an existing take_dirty scan (does not take or clear marks).
    // True only when at most half of the range's bytes were in marked slots. False before
    // a scan or for an invalid range; unaligned edge slots count only their covered bytes.
    bool at_most_half_marked(uint64_t va, size_t len) const;

private:
    std::vector<uint32_t> pass_of_;  // per slot: the pass that took its mark (0: none yet)
    std::vector<uint8_t> marked_;    // per slot: whether that take found it marked
    std::vector<uint8_t> scan_marked_;  // per slot: marked in this pass's take_dirty scan
    std::vector<uint64_t> scan_dirty_;  // the slots set in scan_marked_
    bool scanned_ = false;
    uint32_t pass_ = 0;
};

// O36: window slot -> the keys (buffers) whose range overlaps it, so a flush visits only the
// buffers of dirty slots instead of walking every tracked buffer. Not thread-safe (the owner locks).
class SlotIndex {
public:
    // Indexes [va, va + len) (a window range) under `key`; replaces an earlier entry of the key.
    void add(const void* key, uint64_t va, uint64_t len);
    void remove(const void* key);
    // Appends each key overlapping any of `slots` (slot numbers from MarkPass::take_dirty) once.
    void collect(const std::vector<uint64_t>& slots, std::vector<const void*>* out) const;
    void clear();
    size_t size() const;

private:
    struct Entry {
        const void* key = nullptr;
        uint64_t first = 0;
        uint64_t last = 0;
        mutable uint64_t last_seen_gen = 0;
    };

    uint64_t next_visit_gen() const;
    void unlink(uint32_t id, uint64_t first, uint64_t last);

    std::unordered_map<const void*, uint32_t> key_to_id_;
    std::vector<Entry> pool_;
    std::vector<uint32_t> free_ids_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> by_slot_;
    mutable uint64_t visit_gen_ = 0;
};

// (pointer, length) marshaling for host code called with guest buffers (O29; the generated
// import thunks of code lifted with the windowed memory model use one per call). Outside the
// window a buffer is its flat host pointer. A window buffer whose slots are mapped onto adjacent
// host pages is passed as that contiguous view ("pinned": the host reads and writes the guest's
// bytes in place). Any other window buffer is passed as a bounce copy of the guest bytes, copied
// back (writable buffers) by finish(), which the destructor calls: a segmented copy. NUL-terminated
// strings are measured through the window and handled the same way. guest_address() maps a host
// pointer into a bounce copy back to the guest address it stands for (pointer results).
// A bounce copy is a different address: host code that keeps the pointer beyond the call, or
// relies on its identity or on atomicity, only sees the guest's bytes in place for contiguous
// buffers (always, once the runtime keeps window runs contiguous; see guest/memory_model.h).
class Buffers {
public:
    Buffers() = default;
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
    ~Buffers() {
        finish();
        if (active_linked_) [[unlikely]] {
            unlink_active_bounces();
        }
    }

    // Host pointer for the guest buffer [va, va + bytes).
    void* range(uint64_t va, uint64_t bytes, bool writable) {
        if (!in_window(va)) [[likely]] {
            return host_or_trap(va);
        }
        return range_window(va, bytes, writable);
    }
    // Host pointer for the NUL-terminated guest string at va (`char_size` bytes per character).
    void* string(uint64_t va, size_t char_size) {
        if (!in_window(va)) [[likely]] {
            return host_or_trap(va);
        }
        return string_window(va, char_size);
    }
    // Host pointer for a numeric string parsed by strto*/atoi*/atof/wcstoul at va: scans only
    // leading C-locale whitespace and the numeric token body so calls into multi-MB text
    // buffers stay O(token_len) with zero bounce when the token stops inside the first slot.
    void* numeric_string(uint64_t va, size_t char_size) {
        if (!in_window(va)) [[likely]] {
            return host_or_trap(va);
        }
        return numeric_string_window(va, char_size);
    }
    // Host pointer for a writable NUL-terminated string at dst that the callee extends with the
    // string at src (strcpy / strcat shapes: no length parameter).
    void* string_out(uint64_t dst, uint64_t src, size_t char_size) {
        if (!in_window(dst)) [[likely]] {
            return host_or_trap(dst);
        }
        return string_out_window(dst, src, char_size);
    }
    // A writable buffer the host writes in place (a contiguous view, or the COM bridge's direct
    // pointer arguments): its window slots are marked written by finish(), after the host call.
    void note_written(uint64_t va, uint64_t bytes) {
        if (in_window(va) && bytes != 0) [[unlikely]] {
            written_.push_back({va, bytes});
        }
    }
    // Copies writable bounce copies back to the guest and marks written ranges (once).
    void finish();
    // guest_window::guest_address(), plus pointers into this call's bounce copies.
    uint64_t guest_address(const void* host) const;
    size_t bounce_count() const { return bounces_.size(); }
    // Resolves `host` against any active bounce copies on the calling thread (0 if none match).
    static uint64_t active_bounce_guest_address(const void* host) noexcept;
    // See guest_window::disarm_bounce_writeback(). True iff a matching bounce was disarmed.
    static bool disarm_active_bounce(const void* host, size_t bytes) noexcept;

private:
    struct Bounce {
        uint64_t va = 0;
        size_t bytes = 0;
        bool writable = false;
        std::unique_ptr<uint8_t[]> data;
    };
    void* range_window(uint64_t va, uint64_t bytes, bool writable);
    void* range_window_nul_terminated(uint64_t va, uint64_t bytes, size_t nul_bytes);
    void* string_window(uint64_t va, size_t char_size);
    void* numeric_string_window(uint64_t va, size_t char_size);
    void* string_out_window(uint64_t dst, uint64_t src, size_t char_size);
    uint64_t bounce_guest_address(uintptr_t h) const noexcept;
    void link_active_bounces() noexcept;
    void unlink_active_bounces() noexcept;
    std::vector<Bounce> bounces_;  // empty (no allocation) unless a window buffer is split
    struct Written {
        uint64_t va = 0;
        uint64_t bytes = 0;
    };
    std::vector<Written> written_;  // window ranges written in place (marked by finish())
    std::vector<WritePin> pins_;    // active writable in-place pins (released by finish())
    Buffers* prev_active_ = nullptr;
    Buffers* next_active_ = nullptr;
    bool active_linked_ = false;
};

// Contiguous runs (O29): code lifted with the windowed model's `contiguous_runs` has no straddle
// check, so every two adjacent mapped slots must sit on adjacent host pages. The XMem layer keeps
// them so where it can (it moves a page's bytes to the frame next to its neighbour's); when it
// cannot, and runs are required, it reports the slot through the violation handler (the boot's
// stops the guest with a fault) instead of letting lifted code read the wrong bytes.
using ContiguityViolationFn = void (*)(uint64_t window_va);
void set_contiguous_runs_required(bool required, ContiguityViolationFn on_violation = nullptr);
bool contiguous_runs_required();
// Reports a slot whose neighbours could not be kept host-contiguous (no-op unless required).
void contiguity_violation(uint64_t window_va);

struct Stats {
    uint64_t mapped_slots = 0;
    // Adjacent pairs of mapped slots whose host pages are adjacent / not adjacent: how often a
    // range spanning two slots is host-contiguous.
    uint64_t contiguous_pairs = 0;
    uint64_t split_pairs = 0;
    uint64_t map_calls = 0;
    uint64_t unmap_calls = 0;
};
Stats stats();

void reset_for_testing();

}  // namespace playgta6::os::guest_window

extern "C" {
// The window's delta table read by lifted code (`MemoryModel::Windowed`), kWindowSlots entries.
extern int64_t __playgta6_window_table[];
// Write marks, kWindowSlots + 1 entries (the last is the spare branch-free checks store to).
extern uint8_t __playgta6_window_dirty[];
}

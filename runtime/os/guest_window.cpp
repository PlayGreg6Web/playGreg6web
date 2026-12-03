// Translated CPU window (R19 prototype). Design: guest_window.h.

#include "os/guest_window.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iterator>
#include <unordered_map>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "os/win32_sync.h"
#include "os/xmem_event_ring.h"

extern "C" {
alignas(64) int64_t __playgta6_window_table[playgta6::os::guest_window::kWindowSlots];
// O37: write marks, one per slot plus the spare entry branch-free window checks store to.
alignas(64) uint8_t __playgta6_window_dirty[playgta6::os::guest_window::kWindowSlots + 1];
}

namespace playgta6::os::guest_window {

static_assert(kWindowBase == kGuestWindowBase && kWindowMaxSize == kGuestWindowSize);
static_assert(kSlotBytes == kGuestWindowSlotBytes && kTrapDelta == kGuestWindowTrapDelta);

namespace {

struct State {
    std::mutex mutex;  // serialises writers; readers (lifted code, translate) read entries atomically
    std::atomic<bool> enabled{false};
    uint64_t map_calls = 0;
    uint64_t unmap_calls = 0;
    // guest_address(): host page -> the (last) slot mapped onto it; reverse_entries mirrors its
    // size so the common case (nothing mapped) needs no lock. mapping_epoch is even when quiescent
    // and odd while `reverse` is mutating under `mutex`, validating per-thread lookup caches.
    std::map<uint64_t, uint64_t> reverse;
    std::atomic<size_t> reverse_entries{0};
    std::atomic<uint64_t> mapping_epoch{2};
    // Runtime-owned ranges handed out (va -> {bytes, host}), kept apart from the title's mappings.
    struct RuntimeRange {
        uint64_t bytes = 0;
        uint8_t* host = nullptr;
    };
    std::map<uint64_t, RuntimeRange> runtime_ranges;
    // O36: alias groups, by host page: the slots showing that page when at least one of them was
    // mapped with map_alias_slot (the page's own slot first). alias_of: alias slot -> its host page.
    std::unordered_map<uint64_t, std::vector<uint64_t>> alias_groups;
    std::unordered_map<uint64_t, uint64_t> alias_of;
    std::atomic<size_t> alias_group_count{0};

    // Active writable host pins (Buffers in-place views, DStorage / ReadFile destinations).
    struct ActivePin {
        uint64_t id = 0;
        uint64_t first_slot = 0;
        uint64_t last_slot = 0;
        std::thread::id owner{};
        uint32_t win32_tid = 0;
        bool suspended = false;
    };
    struct ActiveRelocation {
        uint64_t id = 0;
        uint64_t first_slot = 0;
        uint64_t last_slot = 0;
        std::thread::id owner{};
    };
    struct ActivePinWaiter {
        uint64_t id = 0;
        std::chrono::steady_clock::time_point started_at{};
    };
    std::mutex pin_mutex;
    std::condition_variable pin_cv;
    std::atomic<uint32_t> active_pins{0};
    uint32_t active_pin_count = 0;
    uint64_t next_pin_id = 1;
    std::vector<ActivePin> pins;
    uint64_t next_relocation_id = 1;
    std::vector<ActiveRelocation> relocations;
    uint64_t next_waiter_id = 1;
    std::vector<ActivePinWaiter> pin_waiters_active;
    uint64_t pin_wait_count = 0;
    uint64_t max_pin_wait_ns = 0;
};

State& state() {
    static State s;
    return s;
}

std::atomic_ref<int64_t> entry(uint64_t slot) {
    return std::atomic_ref<int64_t>(__playgta6_window_table[slot]);
}

uint64_t slot_of(uint64_t va) {
    return (va - kWindowBase) >> kSlotShift;
}

uint64_t slot_va(uint64_t slot) {
    return kWindowBase + (slot << kSlotShift);
}

void fill_unmapped_locked() {
    for (uint64_t i = 0; i < kWindowSlots; ++i) {
        entry(i).store(static_cast<int64_t>(kTrapDelta), std::memory_order_relaxed);
    }
    state().reverse.clear();
    state().reverse_entries.store(0, std::memory_order_release);
    state().alias_groups.clear();
    state().alias_of.clear();
    state().alias_group_count.store(0, std::memory_order_release);
}

// O36: `slot` stops showing `host` (it is remapped or unmapped): it leaves that page's alias group.
void leave_alias_group_locked(State& s, uint64_t slot, uint64_t host) {
    s.alias_of.erase(slot);
    auto it = s.alias_groups.find(host);
    if (it == s.alias_groups.end()) {
        return;
    }
    auto& slots = it->second;
    slots.erase(std::remove(slots.begin(), slots.end(), slot), slots.end());
    // A group of one is no group; its last member may be an alias still (its page's own slot was
    // remapped): keep it as an alias of nobody until it is remapped too.
    if (slots.size() <= 1) {
        s.alias_groups.erase(it);
        s.alias_group_count.store(s.alias_groups.size(), std::memory_order_release);
    }
}

// The host page `slot` shows (0 when unmapped).
uint64_t slot_host_locked(uint64_t slot) {
    const uint64_t delta = static_cast<uint64_t>(entry(slot).load(std::memory_order_relaxed));
    return delta == kTrapDelta ? 0 : slot_va(slot) + delta;
}

// Forgets the reverse entry of `slot`'s current host page (if it still names this slot).
void forget_reverse_locked(State& s, uint64_t slot) {
    const uint64_t delta = static_cast<uint64_t>(entry(slot).load(std::memory_order_relaxed));
    if (delta == kTrapDelta) {
        return;
    }
    const auto it = s.reverse.find(slot_va(slot) + delta);
    if (it != s.reverse.end() && it->second == slot) {
        s.reverse.erase(it);
        s.reverse_entries.store(s.reverse.size(), std::memory_order_release);
    }
}

// Host address of `va` when [va, va + run) stays inside one translation unit (a window slot, or
// the flat space), else of the first byte; `run` is set to the bytes left in that unit.
uint8_t* host_and_run(uint64_t va, size_t want, size_t* run) {
    if (!in_window(va) || !state().enabled.load(std::memory_order_acquire)) {
        // Flat space: contiguous up to the window start (if it is ahead).
        uint64_t limit = want;
        if (va < kWindowBase && kWindowBase - va < limit) {
            limit = kWindowBase - va;
        }
        *run = static_cast<size_t>(limit);
        return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(__playgta6_guest_base + va));
    }
    const uint64_t delta = static_cast<uint64_t>(entry(slot_of(va)).load(std::memory_order_acquire));
    const uint64_t left = kSlotBytes - (va & (kSlotBytes - 1));
    *run = static_cast<size_t>(std::min<uint64_t>(left, want));
    if (delta == kTrapDelta) {
        return nullptr;
    }
    return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(va + delta));
}

struct ReverseWriteGuard {
    explicit ReverseWriteGuard(State& st) : s(st) {
        s.mapping_epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    ~ReverseWriteGuard() {
        s.mapping_epoch.fetch_add(1, std::memory_order_release);
    }
    ReverseWriteGuard(const ReverseWriteGuard&) = delete;
    ReverseWriteGuard& operator=(const ReverseWriteGuard&) = delete;
    State& s;
};

struct ReverseCacheEntry {
    uint64_t range_base = 0;
    uint64_t range_end = 0;
    uint64_t slot_va = 0;  // 0 = negative cache (known outside s.reverse)
    uint64_t epoch = 0;
};

constexpr size_t kReverseCacheSize = 64;

struct ReverseThreadCache {
    ReverseCacheEntry entries[kReverseCacheSize]{};
};

thread_local ReverseThreadCache t_reverse_cache;
thread_local Buffers* t_active_bounce_buffers = nullptr;

uint64_t lookup_reverse_window_va(State& s, uint64_t h) {
    if (s.reverse_entries.load(std::memory_order_acquire) == 0) {
        return 0;
    }
    const size_t idx = static_cast<size_t>((h >> kSlotShift) & (kReverseCacheSize - 1));
    const uint64_t ep = s.mapping_epoch.load(std::memory_order_acquire);
    if ((ep & 1u) == 0u) [[likely]] {
        const ReverseCacheEntry& e = t_reverse_cache.entries[idx];
        if (e.epoch == ep && h >= e.range_base && h < e.range_end) [[likely]] {
            return e.slot_va != 0 ? (e.slot_va + (h - e.range_base)) : 0;
        }
    }
    std::lock_guard<std::mutex> lock(s.mutex);
    const uint64_t locked_ep = s.mapping_epoch.load(std::memory_order_relaxed);
    auto it = s.reverse.upper_bound(h);
    const uint64_t gap_hi = (it != s.reverse.end()) ? it->first : ~uint64_t{0};
    uint64_t gap_lo = 0;
    if (it != s.reverse.begin()) {
        auto prev = std::prev(it);
        const uint64_t page_base = prev->first;
        const uint64_t page_end = page_base + kSlotBytes;
        if (h - page_base < kSlotBytes) {
            const uint64_t sv = slot_va(prev->second);
            t_reverse_cache.entries[idx] = ReverseCacheEntry{page_base, page_end, sv, locked_ep};
            return sv + (h - page_base);
        }
        gap_lo = page_end;
    }
    t_reverse_cache.entries[idx] = ReverseCacheEntry{gap_lo, gap_hi, 0, locked_ep};
    return 0;
}

}  // namespace

void set_enabled(bool enabled) {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (enabled && !s.enabled.load(std::memory_order_relaxed)) {
        ReverseWriteGuard rwg(s);
        fill_unmapped_locked();
    }
    s.enabled.store(enabled, std::memory_order_release);
}

bool enabled() {
    return state().enabled.load(std::memory_order_acquire);
}

namespace {

std::atomic_ref<uint8_t> mark(uint64_t slot) {
    return std::atomic_ref<uint8_t>(__playgta6_window_dirty[slot]);
}

uint64_t clamped_last_va(uint64_t va, uint64_t len) {
    const uint64_t max_bytes = (kWindowBase + kWindowMaxSize) - va;
    return va + (std::min<uint64_t>(len, max_bytes) - 1);
}

uint32_t load_dirty_chunk8_relaxed(uint64_t base, uint8_t out[8]) {
    out[0] = mark(base + 0).load(std::memory_order_relaxed);
    out[1] = mark(base + 1).load(std::memory_order_relaxed);
    out[2] = mark(base + 2).load(std::memory_order_relaxed);
    out[3] = mark(base + 3).load(std::memory_order_relaxed);
    out[4] = mark(base + 4).load(std::memory_order_relaxed);
    out[5] = mark(base + 5).load(std::memory_order_relaxed);
    out[6] = mark(base + 6).load(std::memory_order_relaxed);
    out[7] = mark(base + 7).load(std::memory_order_relaxed);
    return static_cast<uint32_t>(out[0]) | static_cast<uint32_t>(out[1]) |
           static_cast<uint32_t>(out[2]) | static_cast<uint32_t>(out[3]) |
           static_cast<uint32_t>(out[4]) | static_cast<uint32_t>(out[5]) |
           static_cast<uint32_t>(out[6]) | static_cast<uint32_t>(out[7]);
}

std::atomic<bool> g_verify{false};
std::atomic<uint64_t> g_verify_misses{0};

}  // namespace

void mark_written(uint64_t va, size_t len) {
    if (!in_window(va) || len == 0) {
        return;
    }
    const uint64_t last_va = clamped_last_va(va, static_cast<uint64_t>(len));
    for (uint64_t slot = slot_of(va); slot <= slot_of(last_va); ++slot) {
        mark(slot).store(1, std::memory_order_release);
    }
}

bool take_written(uint64_t va, size_t len, std::vector<uint64_t>* slot_offsets) {
    if (!translated(va) || len == 0) {
        return false;
    }
    const uint64_t first = slot_of(va);
    const uint64_t last = slot_of(clamped_last_va(va, static_cast<uint64_t>(len)));
    uint64_t slot = first;
    while (slot + 7 <= last) {
        uint8_t bytes[8];
        if (load_dirty_chunk8_relaxed(slot, bytes) != 0) {
            for (uint64_t k = 0; k < 8; ++k) {
                if (bytes[k] != 0 && mark(slot + k).exchange(0, std::memory_order_acq_rel) != 0 &&
                    slot_offsets != nullptr) {
                    const uint64_t start = slot_va(slot + k);
                    slot_offsets->push_back(start > va ? start - va : 0);
                }
            }
        }
        slot += 8;
    }
    for (; slot <= last; ++slot) {
        if (mark(slot).load(std::memory_order_relaxed) != 0 &&
            mark(slot).exchange(0, std::memory_order_acq_rel) != 0 &&
            slot_offsets != nullptr) {
            const uint64_t start = slot_va(slot);
            slot_offsets->push_back(start > va ? start - va : 0);
        }
    }
    return true;
}

void MarkPass::begin() {
    if (++pass_ == 0) {  // wrapped: forget every earlier pass
        std::fill(pass_of_.begin(), pass_of_.end(), 0u);
        pass_ = 1;
    }
    for (const uint64_t slot : scan_dirty_) {
        scan_marked_[slot] = 0;
    }
    scan_dirty_.clear();
    scanned_ = false;
}

bool MarkPass::take_dirty(std::vector<uint64_t>* slots) {
    if (!enabled()) {
        return false;
    }
    if (pass_ == 0) {
        pass_ = 1;
    }
    if (scan_marked_.empty()) {
        scan_marked_.assign(kWindowSlots, 0u);
    }
    State& s = state();
    std::unique_lock<std::mutex> lock(s.mutex, std::defer_lock);
    if (s.alias_group_count.load(std::memory_order_acquire) != 0) {
        lock.lock();
    }
    auto add = [&](uint64_t slot) {
        if (scan_marked_[slot] != 0) {
            return;
        }
        scan_marked_[slot] = 1;
        scan_dirty_.push_back(slot);
        if (slots != nullptr) {
            slots->push_back(slot);
        }
    };
    auto take_slot = [&](uint64_t slot) {
        if (mark(slot).exchange(0, std::memory_order_acq_rel) == 0) {
            return;
        }
        add(slot);
        if (lock.owns_lock()) {
            const auto git = s.alias_groups.find(slot_host_locked(slot));
            if (git != s.alias_groups.end()) {
                for (const uint64_t g : git->second) {
                    if (g != slot) {
                        mark(g).exchange(0, std::memory_order_acq_rel);
                        add(g);
                    }
                }
            }
        }
    };
    uint64_t base = 0;
    for (; base + 8 <= kWindowSlots; base += 8) {
        uint8_t bytes[8];
        if (load_dirty_chunk8_relaxed(base, bytes) == 0) {
            continue;
        }
        for (uint64_t k = 0; k < 8; ++k) {
            if (bytes[k] != 0) {
                take_slot(base + k);
            }
        }
    }
    for (uint64_t slot = base; slot < kWindowSlots; ++slot) {
        if (mark(slot).load(std::memory_order_relaxed) != 0) {
            take_slot(slot);
        }
    }
    scanned_ = true;
    return true;
}

bool MarkPass::at_most_half_marked(uint64_t va, size_t len) const {
    const uint64_t len64 = static_cast<uint64_t>(len);
    if (!scanned_ || !translated(va) || len64 == 0 || len64 > kWindowBase + kWindowMaxSize - va) {
        return false;
    }
    const uint64_t end = va + len64;
    const uint64_t first = slot_of(va);
    const uint64_t last = slot_of(end - 1);
    if (first == last) {
        return scan_marked_[first] == 0;
    }
    const uint64_t half = len64 / 2;
    uint64_t marked_bytes = 0;
    if (scan_marked_[first] != 0) {
        marked_bytes += kSlotBytes - (va & (kSlotBytes - 1));
        if (marked_bytes > half) {
            return false;
        }
    }
    // Interior slots [first + 1, last - 1] each cover a full kSlotBytes; every byte of
    // scan_marked_ is strictly 0 or 1, so std::popcount(word) equals the marked-slot count in an
    // 8-slot chunk regardless of host endianness.
    uint64_t slot = first + 1;
    while (slot + 8 <= last) {
        uint64_t word = 0;
        std::memcpy(&word, scan_marked_.data() + slot, sizeof(word));
        if (word != 0) {
            marked_bytes += static_cast<uint64_t>(std::popcount(word)) << kSlotShift;
            if (marked_bytes > half) {
                return false;
            }
        }
        slot += 8;
    }
    for (; slot < last; ++slot) {
        if (scan_marked_[slot] != 0) {
            marked_bytes += kSlotBytes;
            if (marked_bytes > half) {
                return false;
            }
        }
    }
    if (scan_marked_[last] != 0) {
        marked_bytes += end - slot_va(last);
        if (marked_bytes > half) {
            return false;
        }
    }
    return true;
}

bool MarkPass::take(uint64_t va, size_t len, std::vector<uint64_t>* slot_offsets) {
    if (!translated(va) || len == 0) {
        return false;
    }
    if (scanned_) {
        if (slot_offsets == nullptr) {
            return true;
        }
        const uint64_t last = slot_of(clamped_last_va(va, static_cast<uint64_t>(len)));
        uint64_t slot = slot_of(va);
        while (slot + 7 <= last) {
            uint64_t word = 0;
            std::memcpy(&word, scan_marked_.data() + slot, sizeof(word));
            if (word != 0) {
                for (uint64_t k = 0; k < 8; ++k) {
                    if (scan_marked_[slot + k] != 0) {
                        const uint64_t start = slot_va(slot + k);
                        slot_offsets->push_back(start > va ? start - va : 0);
                    }
                }
            }
            slot += 8;
        }
        for (; slot <= last; ++slot) {
            if (scan_marked_[slot] != 0) {
                const uint64_t start = slot_va(slot);
                slot_offsets->push_back(start > va ? start - va : 0);
            }
        }
        return true;
    }
    if (pass_of_.empty()) {
        pass_of_.assign(kWindowSlots, 0u);
        marked_.assign(kWindowSlots, 0u);
    }
    if (pass_ == 0) {
        pass_ = 1;
    }
    const uint64_t last_va = clamped_last_va(va, static_cast<uint64_t>(len));
    // O36: slots showing one physical page (alias groups) share their marks: a write through any
    // of them is a write for every reader of the page.
    State& s = state();
    std::unique_lock<std::mutex> lock(s.mutex, std::defer_lock);
    if (s.alias_group_count.load(std::memory_order_acquire) != 0) {
        lock.lock();
    }
    for (uint64_t slot = slot_of(va); slot <= slot_of(last_va); ++slot) {
        if (pass_of_[slot] != pass_) {
            const auto git = lock.owns_lock() ? s.alias_groups.find(slot_host_locked(slot)) : s.alias_groups.end();
            if (lock.owns_lock() && git != s.alias_groups.end()) {
                uint8_t any = 0;
                for (const uint64_t g : git->second) {
                    if (pass_of_[g] == pass_) {
                        any |= marked_[g];
                    } else {
                        any |= mark(g).exchange(0, std::memory_order_acq_rel) != 0 ? 1 : 0;
                    }
                }
                for (const uint64_t g : git->second) {
                    pass_of_[g] = pass_;
                    marked_[g] = any;
                }
                pass_of_[slot] = pass_;
                marked_[slot] = any;
            } else {
                pass_of_[slot] = pass_;
                marked_[slot] = (mark(slot).load(std::memory_order_relaxed) != 0 &&
                                 mark(slot).exchange(0, std::memory_order_acq_rel) != 0)
                                    ? 1
                                    : 0;
            }
        }
        if (marked_[slot] != 0 && slot_offsets != nullptr) {
            const uint64_t start = slot_va(slot);
            slot_offsets->push_back(start > va ? start - va : 0);
        }
    }
    return true;
}

uint64_t SlotIndex::next_visit_gen() const {
    if (++visit_gen_ == 0) {
        for (const Entry& e : pool_) {
            e.last_seen_gen = 0;
        }
        visit_gen_ = 1;
    }
    return visit_gen_;
}

void SlotIndex::unlink(uint32_t id, uint64_t first, uint64_t last) {
    for (uint64_t slot = first; slot <= last; ++slot) {
        const auto sit = by_slot_.find(slot);
        if (sit == by_slot_.end()) {
            continue;
        }
        auto& bucket = sit->second;
        for (size_t i = 0; i < bucket.size(); ++i) {
            if (bucket[i] == id) {
                bucket[i] = bucket.back();
                bucket.pop_back();
                break;
            }
        }
        if (bucket.empty()) {
            by_slot_.erase(sit);
        }
    }
}

void SlotIndex::add(const void* key, uint64_t va, uint64_t len) {
    if (!in_window(va) || len == 0) {
        remove(key);
        return;
    }
    const uint64_t first = slot_of(va);
    const uint64_t last = slot_of(clamped_last_va(va, len));
    const auto it = key_to_id_.find(key);
    uint32_t id = 0;
    if (it != key_to_id_.end()) {
        id = it->second;
        Entry& e = pool_[id];
        if (e.first == first && e.last == last) {
            return;
        }
        unlink(id, e.first, e.last);
        e.first = first;
        e.last = last;
    } else {
        if (!free_ids_.empty()) {
            id = free_ids_.back();
            free_ids_.pop_back();
            Entry& e = pool_[id];
            e.key = key;
            e.first = first;
            e.last = last;
            e.last_seen_gen = 0;
        } else {
            id = static_cast<uint32_t>(pool_.size());
            pool_.push_back(Entry{key, first, last, 0});
        }
        key_to_id_.emplace(key, id);
    }
    for (uint64_t slot = first; slot <= last; ++slot) {
        by_slot_[slot].push_back(id);
    }
}

void SlotIndex::remove(const void* key) {
    const auto it = key_to_id_.find(key);
    if (it == key_to_id_.end()) {
        return;
    }
    const uint32_t id = it->second;
    Entry& e = pool_[id];
    const uint64_t old_first = e.first;
    const uint64_t old_last = e.last;
    e.key = nullptr;
    e.first = 0;
    e.last = 0;
    e.last_seen_gen = 0;
    key_to_id_.erase(it);
    unlink(id, old_first, old_last);
    if (key_to_id_.empty()) {
        pool_.clear();
        free_ids_.clear();
    } else {
        free_ids_.push_back(id);
    }
}

void SlotIndex::collect(const std::vector<uint64_t>& slots, std::vector<const void*>* out) const {
    if (out == nullptr || slots.empty() || key_to_id_.empty()) {
        return;
    }
    if (slots.size() == 1) {
        const auto it = by_slot_.find(slots[0]);
        if (it != by_slot_.end()) {
            for (const uint32_t id : it->second) {
                out->push_back(pool_[id].key);
            }
        }
        return;
    }
    const uint64_t gen = next_visit_gen();
    for (const uint64_t slot : slots) {
        const auto it = by_slot_.find(slot);
        if (it == by_slot_.end()) {
            continue;
        }
        for (const uint32_t id : it->second) {
            const Entry& e = pool_[id];
            if (e.last_seen_gen != gen) {
                e.last_seen_gen = gen;
                out->push_back(e.key);
            }
        }
    }
}

void SlotIndex::clear() {
    key_to_id_.clear();
    pool_.clear();
    free_ids_.clear();
    by_slot_.clear();
    visit_gen_ = 0;
}

size_t SlotIndex::size() const {
    return key_to_id_.size();
}

uint64_t map_runtime_range(void* host, uint64_t bytes, bool map_slots_now) {
    const auto h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host));
    if (!enabled() || host == nullptr || bytes == 0 || (h & (kSlotBytes - 1)) != 0 ||
        (bytes & (kSlotBytes - 1)) != 0) {
        return 0;
    }
    State& s = state();
    uint64_t va = 0;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        // First fit after the handed-out ranges, leaving 1 unmapped guard slot before the first
        // runtime range (separating it from the 16 GiB CPU window) and between every pair of
        // runtime ranges so distinct reservations never share adjacent mapped slots (split pairs).
        uint64_t at = kRuntimeRangeBase + kSlotBytes;
        const uint64_t end = kWindowBase + kWindowMaxSize;
        while (at + bytes <= end && va == 0) {
            auto next = s.runtime_ranges.lower_bound(at);
            if (next != s.runtime_ranges.begin()) {
                auto prev = std::prev(next);
                if (prev->first + prev->second.bytes + kSlotBytes > at) {
                    at = prev->first + prev->second.bytes + kSlotBytes;
                    continue;
                }
            }
            if (next != s.runtime_ranges.end() && next->first < at + bytes + kSlotBytes) {
                at = next->first + next->second.bytes + kSlotBytes;
                continue;
            }
            bool free = true;
            for (uint64_t off = 0; off < bytes; off += kSlotBytes) {
                if (static_cast<uint64_t>(entry(slot_of(at + off)).load(std::memory_order_acquire)) != kTrapDelta) {
                    at = at + off + kSlotBytes;
                    free = false;
                    break;
                }
            }
            if (free) {
                va = at;
            }
        }
        if (va == 0) {
            return 0;
        }
        s.runtime_ranges[va] = {bytes, static_cast<uint8_t*>(host)};
        if (map_slots_now) {
            ReverseWriteGuard rwg(s);
            for (uint64_t off = 0; off < bytes; off += kSlotBytes) {
                const uint64_t slot = slot_of(va + off);
                mark(slot).store(1, std::memory_order_release);
                const uint64_t host_addr = h + off;
                ++s.map_calls;
                entry(slot).store(static_cast<int64_t>(host_addr - slot_va(slot)), std::memory_order_release);
                s.reverse[host_addr] = slot;
            }
            s.reverse_entries.store(s.reverse.size(), std::memory_order_release);
        }
    }
    return va;
}

void* runtime_range_host(uint64_t va) {
    if (!in_window(va) || va < kRuntimeRangeBase) {
        return nullptr;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto it = s.runtime_ranges.upper_bound(va);
    if (it == s.runtime_ranges.begin()) {
        return nullptr;
    }
    --it;
    if (va - it->first >= it->second.bytes) {
        return nullptr;
    }
    return it->second.host + (va - it->first);
}

void unmap_runtime_range(uint64_t va, uint64_t bytes) {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (in_window(va)) {
        ReverseWriteGuard rwg(s);
        const uint64_t limit = std::min<uint64_t>(bytes, (kWindowBase + kWindowMaxSize) - va);
        for (uint64_t off = 0; off < limit; off += kSlotBytes) {
            const uint64_t slot = slot_of(va + off);
            const uint64_t prev = slot_host_locked(slot);
            if (prev == 0) {
                continue;
            }
            mark(slot).store(1, std::memory_order_release);
            if (!s.alias_groups.empty()) {
                leave_alias_group_locked(s, slot, prev);
            }
            forget_reverse_locked(s, slot);
            ++s.unmap_calls;
            entry(slot).store(static_cast<int64_t>(kTrapDelta), std::memory_order_release);
        }
    }
    s.runtime_ranges.erase(va);
}

namespace {

bool overlaps_other_thread_pin_locked(const State& s, uint64_t first_slot, uint64_t last_slot, std::thread::id self) {
    for (const auto& p : s.pins) {
        if (!p.suspended && p.owner != self && p.first_slot <= last_slot && p.last_slot >= first_slot) {
            return true;
        }
    }
    return false;
}

bool overlaps_other_thread_relocation_locked(const State& s,
                                             uint64_t first_slot,
                                             uint64_t last_slot,
                                             std::thread::id self) {
    for (const auto& r : s.relocations) {
        if (r.owner != self && r.first_slot <= last_slot && r.last_slot >= first_slot) {
            return true;
        }
    }
    return false;
}

}  // namespace

WritePin::WritePin(uint64_t window_va, size_t bytes) {
    if (!in_window(window_va) || bytes == 0 || !enabled()) {
        return;
    }
    const uint64_t first = slot_of(window_va);
    const uint64_t last_va = std::min<uint64_t>(window_va + (bytes - 1), kWindowBase + kWindowMaxSize - 1);
    const uint64_t last = slot_of(last_va);
    const std::thread::id self = std::this_thread::get_id();
    const uint32_t win32_tid = win32::GetCurrentThreadId();
    State& s = state();
    std::unique_lock<std::mutex> lock(s.pin_mutex);
    if (!s.relocations.empty()) {
        s.pin_cv.wait(lock, [&] { return !overlaps_other_thread_relocation_locked(s, first, last, self); });
    }
    id_ = s.next_pin_id++;
    s.pins.push_back(State::ActivePin{id_, first, last, self, win32_tid, false});
    ++s.active_pin_count;
    s.active_pins.store(s.active_pin_count, std::memory_order_release);
}

WritePin::WritePin(WritePin&& other) noexcept : id_(other.id_) {
    other.id_ = 0;
}

WritePin& WritePin::operator=(WritePin&& other) noexcept {
    if (this != &other) {
        release();
        id_ = other.id_;
        other.id_ = 0;
    }
    return *this;
}

WritePin::~WritePin() {
    release();
}

void WritePin::release() {
    if (id_ == 0) {
        return;
    }
    const uint64_t id = id_;
    id_ = 0;
    State& s = state();
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(s.pin_mutex);
        for (size_t i = 0; i < s.pins.size(); ++i) {
            if (s.pins[i].id == id) {
                if (!s.pins[i].suspended) {
                    --s.active_pin_count;
                    s.active_pins.store(s.active_pin_count, std::memory_order_release);
                    notify = true;
                }
                s.pins[i] = s.pins.back();
                s.pins.pop_back();
                break;
            }
        }
    }
    if (notify) {
        s.pin_cv.notify_all();
    }
}

ScopedSuspendWritePins::ScopedSuspendWritePins() {
    State& s = state();
    if (s.active_pins.load(std::memory_order_acquire) == 0) {
        return;
    }
    const std::thread::id self = std::this_thread::get_id();
    uint32_t suspended_now = 0;
    {
        std::lock_guard<std::mutex> lock(s.pin_mutex);
        for (auto& p : s.pins) {
            if (!p.suspended && p.owner == self) {
                p.suspended = true;
                if (inline_count_ < kInlineCap) {
                    inline_ids_[inline_count_++] = p.id;
                } else {
                    extra_ids_.push_back(p.id);
                }
                ++suspended_now;
            }
        }
        if (suspended_now != 0) {
            s.active_pin_count -= suspended_now;
            s.active_pins.store(s.active_pin_count, std::memory_order_release);
        }
    }
    if (suspended_now != 0) {
        s.pin_cv.notify_all();
    }
}

ScopedSuspendWritePins::~ScopedSuspendWritePins() {
    if (inline_count_ == 0 && extra_ids_.empty()) {
        return;
    }
    const std::thread::id self = std::this_thread::get_id();
    State& s = state();
    std::unique_lock<std::mutex> lock(s.pin_mutex);
    auto for_each_id = [&](auto&& fn) {
        for (size_t i = 0; i < inline_count_; ++i) {
            fn(inline_ids_[i]);
        }
        for (const uint64_t id : extra_ids_) {
            fn(id);
        }
    };
    if (!s.relocations.empty()) {
        s.pin_cv.wait(lock, [&] {
            if (s.relocations.empty()) {
                return true;
            }
            bool blocked = false;
            for_each_id([&](uint64_t id) {
                if (blocked) {
                    return;
                }
                for (const auto& p : s.pins) {
                    if (p.id == id &&
                        overlaps_other_thread_relocation_locked(s, p.first_slot, p.last_slot, self)) {
                        blocked = true;
                        break;
                    }
                }
            });
            return !blocked;
        });
    }
    uint32_t restored = 0;
    for_each_id([&](uint64_t id) {
        for (auto& p : s.pins) {
            if (p.id == id && p.suspended) {
                p.suspended = false;
                ++restored;
                break;
            }
        }
    });
    if (restored != 0) {
        s.active_pin_count += restored;
        s.active_pins.store(s.active_pin_count, std::memory_order_release);
    }
}

RelocationScope::RelocationScope(RelocationScope&& other) noexcept : id_(other.id_) {
    other.id_ = 0;
}

RelocationScope& RelocationScope::operator=(RelocationScope&& other) noexcept {
    if (this != &other) {
        end();
        id_ = other.id_;
        other.id_ = 0;
    }
    return *this;
}

RelocationScope::~RelocationScope() {
    end();
}

bool RelocationScope::try_begin(uint64_t first_va, uint64_t last_va_inclusive) {
    end();
    if (!in_window(first_va) || !in_window(last_va_inclusive)) {
        return true;
    }
    const uint64_t first_slot = slot_of(std::min(first_va, last_va_inclusive));
    const uint64_t last_slot = slot_of(std::max(first_va, last_va_inclusive));
    const std::thread::id self = std::this_thread::get_id();
    State& s = state();
    std::lock_guard<std::mutex> lock(s.pin_mutex);
    if (overlaps_other_thread_pin_locked(s, first_slot, last_slot, self)) {
        return false;
    }
    id_ = s.next_relocation_id++;
    s.relocations.push_back(State::ActiveRelocation{id_, first_slot, last_slot, self});
    return true;
}

void RelocationScope::end() {
    if (id_ == 0) {
        return;
    }
    const uint64_t id = id_;
    id_ = 0;
    State& s = state();
    {
        std::lock_guard<std::mutex> lock(s.pin_mutex);
        for (size_t i = 0; i < s.relocations.size(); ++i) {
            if (s.relocations[i].id == id) {
                s.relocations[i] = s.relocations.back();
                s.relocations.pop_back();
                break;
            }
        }
    }
    s.pin_cv.notify_all();
}

bool has_other_thread_write_pin(uint64_t first_va, uint64_t last_va_inclusive) {
    State& s = state();
    if (s.active_pins.load(std::memory_order_acquire) == 0 || !in_window(first_va) || !in_window(last_va_inclusive)) {
        return false;
    }
    const uint64_t first_slot = slot_of(std::min(first_va, last_va_inclusive));
    const uint64_t last_slot = slot_of(std::max(first_va, last_va_inclusive));
    const std::thread::id self = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(s.pin_mutex);
    return overlaps_other_thread_pin_locked(s, first_slot, last_slot, self);
}

void wait_other_thread_write_pins(uint64_t first_va, uint64_t last_va_inclusive) {
    State& s = state();
    if (s.active_pins.load(std::memory_order_acquire) == 0 || !in_window(first_va) || !in_window(last_va_inclusive)) {
        return;
    }
    const uint64_t first_slot = slot_of(std::min(first_va, last_va_inclusive));
    const uint64_t last_slot = slot_of(std::max(first_va, last_va_inclusive));
    const std::thread::id self = std::this_thread::get_id();
    std::unique_lock<std::mutex> lock(s.pin_mutex);
    if (!overlaps_other_thread_pin_locked(s, first_slot, last_slot, self)) {
        return;
    }
    const auto started_at = std::chrono::steady_clock::now();
    const uint64_t waiter_id = s.next_waiter_id++;
    s.pin_waiters_active.push_back(State::ActivePinWaiter{waiter_id, started_at});
    ++s.pin_wait_count;
    s.pin_cv.wait(lock, [&] { return !overlaps_other_thread_pin_locked(s, first_slot, last_slot, self); });
    const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - started_at)
                                .count();
    if (elapsed_ns > 0 && static_cast<uint64_t>(elapsed_ns) > s.max_pin_wait_ns) {
        s.max_pin_wait_ns = static_cast<uint64_t>(elapsed_ns);
    }
    for (size_t i = 0; i < s.pin_waiters_active.size(); ++i) {
        if (s.pin_waiters_active[i].id == waiter_id) {
            s.pin_waiters_active[i] = s.pin_waiters_active.back();
            s.pin_waiters_active.pop_back();
            break;
        }
    }
}

PinDiagnostics pin_diagnostics() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.pin_mutex);
    PinDiagnostics out;
    out.active_write_pins = s.active_pin_count;
    out.suspended_write_pins =
        s.pins.size() >= s.active_pin_count
            ? static_cast<uint32_t>(s.pins.size() - s.active_pin_count)
            : 0u;
    out.pin_waiters = static_cast<uint32_t>(s.pin_waiters_active.size());
    out.pin_wait_count = s.pin_wait_count;
    uint64_t live_max_ns = 0;
    if (!s.pin_waiters_active.empty()) {
        const auto now = std::chrono::steady_clock::now();
        for (const auto& w : s.pin_waiters_active) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - w.started_at).count();
            if (ns > 0 && static_cast<uint64_t>(ns) > live_max_ns) {
                live_max_ns = static_cast<uint64_t>(ns);
            }
        }
    }
    const uint64_t total_max_ns = std::max(s.max_pin_wait_ns, live_max_ns);
    out.max_pin_wait_ms = static_cast<double>(total_max_ns) / 1e6;
    out.current_max_pin_wait_ms = static_cast<double>(live_max_ns) / 1e6;
    for (const auto& p : s.pins) {
        if (p.suspended && out.suspended_pin_count < PinDiagnostics::kMaxEntryDiag) {
            out.suspended_pins[out.suspended_pin_count++] = PinEntryDiag{
                p.win32_tid,
                slot_va(p.first_slot),
                slot_va(p.last_slot) + (kSlotBytes - 1),
            };
        }
    }
    return out;
}

void set_write_marks_verified(bool on) {
    g_verify.store(on, std::memory_order_relaxed);
}

bool write_marks_verified() {
    return g_verify.load(std::memory_order_relaxed);
}

void note_verify_miss(uint64_t) {
    g_verify_misses.fetch_add(1, std::memory_order_relaxed);
}

bool write_marked(uint64_t va) {
    return in_window(va) && mark(slot_of(va)).load(std::memory_order_acquire) != 0;
}

uint64_t verify_misses() {
    return g_verify_misses.load(std::memory_order_relaxed);
}

bool map_slot(uint64_t window_va, void* host_page) {
    if (!in_window(window_va)) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    ReverseWriteGuard rwg(s);
    const uint64_t slot = slot_of(window_va);
    // Other bytes appear at the slot (or none): a reader's copy of it is stale.
    mark(slot).store(1, std::memory_order_release);
    if (const uint64_t prev = slot_host_locked(slot); prev != 0 && !s.alias_groups.empty()) {
        leave_alias_group_locked(s, slot, prev);
    }
    const uint64_t prev_host = slot_host_locked(slot);
    forget_reverse_locked(s, slot);
    if (host_page == nullptr) {
        ++s.unmap_calls;
        entry(slot).store(static_cast<int64_t>(kTrapDelta), std::memory_order_release);
        xmem_ring::record(xmem_ring::Kind::WinUnmap, slot_va(slot), 0, prev_host, 0, slot_va(slot), kSlotBytes);
        return true;
    }
    ++s.map_calls;
    const uint64_t host = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_page));
    entry(slot).store(static_cast<int64_t>(host - slot_va(slot)), std::memory_order_release);
    s.reverse[host] = slot;
    s.reverse_entries.store(s.reverse.size(), std::memory_order_release);
    xmem_ring::record(xmem_ring::Kind::WinMap, slot_va(slot), host, prev_host, 0, slot_va(slot), kSlotBytes);
    return true;
}

bool unmap_slot(uint64_t window_va) {
    return map_slot(window_va, nullptr);
}

bool map_alias_slot(uint64_t window_va, void* host_page) {
    if (!in_window(window_va) || host_page == nullptr) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    ReverseWriteGuard rwg(s);
    const uint64_t slot = slot_of(window_va);
    const uint64_t host = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_page));
    mark(slot).store(1, std::memory_order_release);
    const uint64_t prev_host = slot_host_locked(slot);
    if (prev_host != 0) {
        leave_alias_group_locked(s, slot, prev_host);
    }
    forget_reverse_locked(s, slot);
    ++s.map_calls;
    entry(slot).store(static_cast<int64_t>(host - slot_va(slot)), std::memory_order_release);
    xmem_ring::record(xmem_ring::Kind::WinMap, slot_va(slot), host, prev_host, 1, slot_va(slot), kSlotBytes);
    auto& group = s.alias_groups[host];
    if (group.empty()) {
        // The page's own slot (the one host pointers name) joins first.
        if (const auto it = s.reverse.find(host); it != s.reverse.end() && it->second != slot) {
            group.push_back(it->second);
        }
    }
    if (std::find(group.begin(), group.end(), slot) == group.end()) {
        group.push_back(slot);
    }
    s.alias_of[slot] = host;
    s.alias_group_count.store(s.alias_groups.size(), std::memory_order_release);
    return true;
}

void map_slots_batch(const SlotMapping* mappings, size_t count) {
    if (mappings == nullptr || count == 0) {
        return;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    ReverseWriteGuard rwg(s);
    std::atomic_thread_fence(std::memory_order_release);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t window_va = mappings[i].window_va;
        void* const host_page = mappings[i].host_page;
        if (!in_window(window_va)) {
            continue;
        }
        const uint64_t slot = slot_of(window_va);
        mark(slot).store(1, std::memory_order_release);
        const uint64_t prev_host = slot_host_locked(slot);
        if (prev_host != 0 && !s.alias_groups.empty()) {
            leave_alias_group_locked(s, slot, prev_host);
        }
        forget_reverse_locked(s, slot);
        if (host_page == nullptr) {
            ++s.unmap_calls;
            entry(slot).store(static_cast<int64_t>(kTrapDelta), std::memory_order_release);
            xmem_ring::record(xmem_ring::Kind::WinUnmap, slot_va(slot), 0, prev_host, 0, slot_va(slot), kSlotBytes);
            continue;
        }
        ++s.map_calls;
        const uint64_t host = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_page));
        entry(slot).store(static_cast<int64_t>(host - slot_va(slot)), std::memory_order_release);
        xmem_ring::record(xmem_ring::Kind::WinMap, slot_va(slot), host, prev_host, mappings[i].alias ? 1 : 0,
                          slot_va(slot), kSlotBytes);
        if (mappings[i].alias) {
            auto& group = s.alias_groups[host];
            if (group.empty()) {
                if (const auto it = s.reverse.find(host); it != s.reverse.end() && it->second != slot) {
                    group.push_back(it->second);
                }
            }
            if (std::find(group.begin(), group.end(), slot) == group.end()) {
                group.push_back(slot);
            }
            s.alias_of[slot] = host;
            s.alias_group_count.store(s.alias_groups.size(), std::memory_order_release);
        } else {
            s.reverse[host] = slot;
            s.reverse_entries.store(s.reverse.size(), std::memory_order_release);
        }
    }
}

size_t alias_slot_count() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.alias_of.size();
}

void* slot_host(uint64_t window_va) {
    if (!in_window(window_va)) {
        return nullptr;
    }
    const uint64_t slot = slot_of(window_va);
    const uint64_t delta = static_cast<uint64_t>(entry(slot).load(std::memory_order_acquire));
    if (delta == kTrapDelta) {
        return nullptr;
    }
    return reinterpret_cast<void*>(static_cast<uintptr_t>(slot_va(slot) + delta));
}

void* translate_window(uint64_t va) {
    size_t run = 0;
    return host_and_run(va, 1, &run);
}

uint64_t resolve_window_va(const void* host, bool* out_is_bounce) {
    if (out_is_bounce != nullptr) {
        *out_is_bounce = false;
    }
    if (host == nullptr || !enabled()) {
        return 0;
    }
    if (const uint64_t bounce_va = Buffers::active_bounce_guest_address(host); bounce_va != 0) [[unlikely]] {
        if (out_is_bounce != nullptr) {
            *out_is_bounce = true;
        }
        return bounce_va;
    }
    const uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host));
    return lookup_reverse_window_va(state(), h);
}

uint64_t guest_address(const void* host) {
    if (host == nullptr) {
        return 0;
    }
    if (const uint64_t bounce_va = Buffers::active_bounce_guest_address(host); bounce_va != 0) [[unlikely]] {
        return bounce_va;
    }
    const uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host));
    if (const uint64_t va = lookup_reverse_window_va(state(), h); va != 0) {
        return va;
    }
    return h - __playgta6_guest_base;
}

void* contiguous(uint64_t va, size_t len) {
    if (len == 0) {
        return translate(va);
    }
    size_t run = 0;
    uint8_t* first = host_and_run(va, len, &run);
    if (first == nullptr) {
        return nullptr;
    }
    uint64_t done = run;
    while (done < len) {
        uint8_t* next = host_and_run(va + done, len - done, &run);
        if (next != first + done) {
            return nullptr;
        }
        done += run;
    }
    return first;
}

bool copy_from_guest(void* dst, uint64_t va, size_t len) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        size_t run = 0;
        const uint8_t* src = host_and_run(va + done, len - done, &run);
        if (src == nullptr) {
            return false;
        }
        std::memcpy(out + done, src, run);
        done += run;
    }
    return true;
}

bool copy_to_guest(uint64_t va, const void* src, size_t len) {
    const auto* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        size_t run = 0;
        uint8_t* dst = host_and_run(va + done, len - done, &run);
        if (dst == nullptr) {
            return false;
        }
        std::memcpy(dst, in + done, run);
        mark_written(va + done, run);
        done += run;
    }
    return true;
}

bool move_guest(uint64_t dst, uint64_t src, size_t len) {
    if (len == 0 || dst == src) {
        return true;
    }
    if (void* d = contiguous(dst, len)) {
        if (void* s = contiguous(src, len)) {
            std::memmove(d, s, len);
            mark_written(dst, len);
            return true;
        }
    }
    // Segments of the two ranges do not line up and may overlap in host memory: bounce.
    std::vector<uint8_t> bounce(len);
    return copy_from_guest(bounce.data(), src, len) && copy_to_guest(dst, bounce.data(), len);
}

bool fill_guest(uint64_t dst, uint8_t value, size_t len) {
    size_t done = 0;
    while (done < len) {
        size_t run = 0;
        uint8_t* p = host_and_run(dst + done, len - done, &run);
        if (p == nullptr) {
            return false;
        }
        std::memset(p, value, run);
        mark_written(dst + done, run);
        done += run;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Buffers: (pointer, length) marshaling
// ---------------------------------------------------------------------------------------------

namespace {

// Larger buffers are passed as they are (the host sees the first slot's page): a bounce copy of
// more than this is not worth it, and no caller passes window buffers that large.
constexpr uint64_t kMaxBounceBytes = uint64_t{256} << 20;

}  // namespace

void* Buffers::range_window(uint64_t va, uint64_t bytes, bool writable) {
    if (!enabled() || bytes == 0 || bytes > kMaxBounceBytes) {
        if (writable) {
            note_written(va, bytes);
        }
        return host_or_trap(va);
    }
    if (void* view = contiguous(va, static_cast<size_t>(bytes))) {
        if (writable) {
            pins_.emplace_back(va, static_cast<size_t>(bytes));
            // Re-check contiguity after installing the pin in case a relocation raced with us.
            if (void* rechecked = contiguous(va, static_cast<size_t>(bytes))) {
                view = rechecked;
                note_written(va, bytes);  // pinned: the host writes the guest's bytes in place
                return view;
            }
            pins_.pop_back();
        } else {
            return view;
        }
    }
    Bounce b;
    b.va = va;
    b.bytes = static_cast<size_t>(bytes);
    b.writable = writable;
    b.data = std::make_unique<uint8_t[]>(b.bytes);
    if (!copy_from_guest(b.data.get(), va, b.bytes)) {
        return host_or_trap(va);  // a slot of the range is unmapped: fault like the guest would
    }
    void* host = b.data.get();
    bounces_.push_back(std::move(b));
    if (!active_linked_) {
        link_active_bounces();
    }
    return host;
}

void* Buffers::range_window_nul_terminated(uint64_t va, uint64_t bytes, size_t nul_bytes) {
    if (!enabled() || bytes == 0 || bytes > kMaxBounceBytes) {
        return host_or_trap(va);
    }
    if (void* view = contiguous(va, static_cast<size_t>(bytes))) {
        return view;
    }
    Bounce b;
    b.va = va;
    b.bytes = static_cast<size_t>(bytes);
    b.writable = false;
    b.data = std::make_unique<uint8_t[]>(b.bytes + nul_bytes);
    if (!copy_from_guest(b.data.get(), va, b.bytes)) {
        return host_or_trap(va);  // a slot of the range is unmapped: fault like the guest would
    }
    if (nul_bytes != 0) {
        std::memset(b.data.get() + b.bytes, 0, nul_bytes);
    }
    void* host = b.data.get();
    bounces_.push_back(std::move(b));
    return host;
}

namespace {

// C-locale whitespace (' ', '\t', '\n', '\v', '\f', '\r') skipped by strto*/atoi*/atof/wcstoul.
inline constexpr bool is_numeric_ws(uint32_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

// 256-entry LUT for characters that may appear in a C-standard numeric token body:
// '+', '-', '.', '0'..'9', 'A'..'Z', 'a'..'z', '(', ')', '_' (strictly NO whitespace, NO NUL).
inline constexpr std::array<uint8_t, 256> make_numeric_body_lut() {
    std::array<uint8_t, 256> lut{};
    lut[static_cast<uint8_t>('+')] = 1;
    lut[static_cast<uint8_t>('-')] = 1;
    lut[static_cast<uint8_t>('.')] = 1;
    lut[static_cast<uint8_t>('(')] = 1;
    lut[static_cast<uint8_t>(')')] = 1;
    lut[static_cast<uint8_t>('_')] = 1;
    for (uint8_t c = '0'; c <= '9'; ++c) {
        lut[c] = 1;
    }
    for (uint8_t c = 'A'; c <= 'Z'; ++c) {
        lut[c] = 1;
    }
    for (uint8_t c = 'a'; c <= 'z'; ++c) {
        lut[c] = 1;
    }
    return lut;
}

inline constexpr std::array<uint8_t, 256> kNumericBodyChar = make_numeric_body_lut();

inline constexpr bool is_numeric_body(uint32_t c) {
    return c < 256u && kNumericBodyChar[c] != 0;
}

// Bytes of the NUL-terminated string at guest `va` (terminator included), measured slot by slot
// starting at `start_bytes` through the shared translation; 0 if it runs into an unmapped slot,
// leaves the window, or exceeds kMaxBounceBytes.
uint64_t measure_string_from(uint64_t va, size_t char_size, uint64_t start_bytes) {
    const bool started_in_window = in_window(va);
    uint64_t bytes = start_bytes;
    for (;;) {
        const uint64_t at = va + bytes;
        if (started_in_window && !in_window(at)) {
            return 0;
        }
        const auto* p = static_cast<const uint8_t*>(translate(at));
        if (p == nullptr) {
            return 0;
        }
        const uint64_t left = kSlotBytes - (at & (kSlotBytes - 1));
        if (char_size == 1) {
            if (const void* nul = std::memchr(p, 0, static_cast<size_t>(left))) {
                const auto off = static_cast<uint64_t>(static_cast<const uint8_t*>(nul) - p);
                const uint64_t total = bytes + off + 1;
                return total <= kMaxBounceBytes ? total : 0;
            }
            bytes += left;
            if (bytes >= kMaxBounceBytes) {
                return 0;
            }
            continue;
        }
        uint64_t i = 0;
        if (char_size == 2) {
            if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
                const auto* u16 = reinterpret_cast<const uint16_t*>(p);
                const size_t count = static_cast<size_t>(left >> 1);
                for (size_t idx = 0; idx < count; ++idx) {
                    if (u16[idx] == 0) {
                        const uint64_t total = bytes + (static_cast<uint64_t>(idx) << 1) + 2;
                        return total <= kMaxBounceBytes ? total : 0;
                    }
                }
                i = static_cast<uint64_t>(count) << 1;
            } else {
                for (; i + 2 <= left; i += 2) {
                    uint16_t u = 0;
                    std::memcpy(&u, p + i, 2);
                    if (u == 0) {
                        const uint64_t total = bytes + i + 2;
                        return total <= kMaxBounceBytes ? total : 0;
                    }
                }
            }
        } else {
            for (; i + char_size <= left; i += char_size) {
                bool zero = true;
                for (size_t k = 0; k < char_size; ++k) {
                    zero = zero && p[i + k] == 0;
                }
                if (zero) {
                    const uint64_t total = bytes + i + char_size;
                    return total <= kMaxBounceBytes ? total : 0;
                }
            }
        }
        if (i != left) {
            // A character straddles the slot end (odd alignment): measure it through a copy.
            uint8_t ch[4] = {};
            if (!copy_from_guest(ch, at + i, char_size)) {
                return 0;
            }
            bool zero = true;
            for (size_t k = 0; k < char_size; ++k) {
                zero = zero && ch[k] == 0;
            }
            if (zero) {
                const uint64_t total = bytes + i + char_size;
                return total <= kMaxBounceBytes ? total : 0;
            }
            i += char_size;
        }
        bytes += i;
        if (bytes >= kMaxBounceBytes) {
            return 0;
        }
    }
}

uint64_t measure_string(uint64_t va, size_t char_size) {
    return measure_string_from(va, char_size, 0);
}

}  // namespace

void* Buffers::string_window(uint64_t va, size_t char_size) {
    if (!enabled() || char_size == 0 || char_size > 4) {
        return host_or_trap(va);
    }
    if (char_size == 1) {
        const auto* p = static_cast<const uint8_t*>(translate(va));
        if (p == nullptr) {
            return host_or_trap(va);
        }
        const uint64_t left = kSlotBytes - (va & (kSlotBytes - 1));
        if (std::memchr(p, 0, static_cast<size_t>(left)) != nullptr) {
            return const_cast<uint8_t*>(p);
        }
        const uint64_t bytes = measure_string_from(va, 1, left);
        return bytes == 0 ? host_or_trap(va) : range_window(va, bytes, false);
    }
    if (char_size == 2) {
        const auto* p = static_cast<const uint8_t*>(translate(va));
        if (p == nullptr) {
            return host_or_trap(va);
        }
        const uint64_t left = kSlotBytes - (va & (kSlotBytes - 1));
        uint64_t i = 0;
        if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
            const auto* u16 = reinterpret_cast<const uint16_t*>(p);
            const size_t count = static_cast<size_t>(left >> 1);
            for (size_t idx = 0; idx < count; ++idx) {
                if (u16[idx] == 0) {
                    return const_cast<uint8_t*>(p);
                }
            }
            i = static_cast<uint64_t>(count) << 1;
        } else {
            for (; i + 2 <= left; i += 2) {
                uint16_t u = 0;
                std::memcpy(&u, p + i, 2);
                if (u == 0) {
                    return const_cast<uint8_t*>(p);
                }
            }
        }
        const uint64_t bytes = measure_string_from(va, 2, i);
        return bytes == 0 ? host_or_trap(va) : range_window(va, bytes, false);
    }
    const uint64_t bytes = measure_string(va, char_size);
    return bytes == 0 ? host_or_trap(va) : range_window(va, bytes, false);
}

void* Buffers::numeric_string_window(uint64_t va, size_t char_size) {
    if (!enabled() || char_size == 0 || char_size > 4) {
        return host_or_trap(va);
    }
    const auto* first_p = static_cast<const uint8_t*>(translate(va));
    if (first_p == nullptr) {
        return host_or_trap(va);
    }

    bool in_leading_ws = true;
    uint64_t bytes = 0;

    if (char_size == 1) {
        // Fast path: scan slot 0 directly; return in place as soon as a stopping byte appears.
        const uint64_t first_left = kSlotBytes - (va & (kSlotBytes - 1));
        uint64_t i = 0;
        while (i < first_left && is_numeric_ws(first_p[i])) {
            ++i;
        }
        if (i < first_left) {
            in_leading_ws = false;
            while (i < first_left && kNumericBodyChar[first_p[i]] != 0) {
                ++i;
            }
            if (i < first_left) {
                return const_cast<uint8_t*>(first_p);
            }
        }
        bytes = first_left;
        // Slow path: leading whitespace or token body crossed the first 64 KiB slot boundary.
        while (bytes < kMaxBounceBytes) {
            const uint64_t at = va + bytes;
            if (!in_window(at)) {
                return host_or_trap(va);
            }
            const auto* p = static_cast<const uint8_t*>(translate(at));
            if (p == nullptr) {
                return host_or_trap(va);
            }
            const uint64_t left = kSlotBytes - (at & (kSlotBytes - 1));
            uint64_t j = 0;
            if (in_leading_ws) {
                while (j < left && is_numeric_ws(p[j])) {
                    ++j;
                }
                if (j < left) {
                    in_leading_ws = false;
                }
            }
            if (!in_leading_ws) {
                while (j < left && kNumericBodyChar[p[j]] != 0) {
                    ++j;
                }
                if (j < left) {
                    return range_window_nul_terminated(va, bytes + j + 1, 1);
                }
            }
            bytes += left;
        }
        return host_or_trap(va);
    }

    auto step_code_unit = [&](uint32_t u) -> bool {
        if (in_leading_ws) {
            if (is_numeric_ws(u)) {
                return true;
            }
            in_leading_ws = false;
        }
        return is_numeric_body(u);
    };

    for (;;) {
        const uint64_t at = va + bytes;
        if (!in_window(at)) {
            return host_or_trap(va);
        }
        const auto* p = (bytes == 0) ? first_p : static_cast<const uint8_t*>(translate(at));
        if (p == nullptr) {
            return host_or_trap(va);
        }
        const uint64_t left = kSlotBytes - (at & (kSlotBytes - 1));
        uint64_t i = 0;
        if (char_size == 2) {
            for (; i + 2 <= left; i += 2) {
                uint16_t u = 0;
                std::memcpy(&u, p + i, 2);
                if (!step_code_unit(u)) {
                    if (bytes == 0) {
                        return const_cast<uint8_t*>(first_p);
                    }
                    return range_window_nul_terminated(va, bytes + i + 2, 2);
                }
            }
        } else {
            for (; i + char_size <= left; i += char_size) {
                uint32_t u = 0;
                std::memcpy(&u, p + i, char_size);
                if (!step_code_unit(u)) {
                    if (bytes == 0) {
                        return const_cast<uint8_t*>(first_p);
                    }
                    return range_window_nul_terminated(va, bytes + i + char_size, char_size);
                }
            }
        }
        if (i != left) {
            // A wide character straddles the slot boundary (unaligned): read via segmented copy.
            uint8_t ch[4] = {};
            if (!copy_from_guest(ch, at + i, char_size)) {
                return host_or_trap(va);
            }
            uint32_t u = 0;
            std::memcpy(&u, ch, char_size);
            if (!step_code_unit(u)) {
                return range_window_nul_terminated(va, bytes + i + char_size, char_size);
            }
            i += char_size;
        }
        bytes += i;
        if (bytes >= kMaxBounceBytes) {
            return host_or_trap(va);
        }
    }
}

void* Buffers::string_out_window(uint64_t dst, uint64_t src, size_t char_size) {
    if (!enabled() || char_size == 0 || char_size > 4) {
        return host_or_trap(dst);
    }
    // Room for the destination's current string followed by the source's (strcat; an upper
    // bound for strcpy): a bounce copy may be larger than what the callee writes, never smaller.
    const uint64_t have = measure_string(dst, char_size);
    const uint64_t add = src != 0 ? measure_string(src, char_size) : 0;
    if (add == 0) {
        return host_or_trap(dst);
    }
    return range_window(dst, (have != 0 ? have - char_size : 0) + add, true);
}

void Buffers::finish() {
    // The call is over: this call's bounce copies stop resolving as live sync identities.
    if (active_linked_) [[unlikely]] {
        unlink_active_bounces();
    }
    for (Bounce& b : bounces_) {
        if (b.writable) {
            copy_to_guest(b.va, b.data.get(), b.bytes);  // marks the range
            b.writable = false;
        }
    }
    for (const Written& w : written_) {
        mark_written(w.va, static_cast<size_t>(w.bytes));
    }
    written_.clear();
    pins_.clear();
}

uint64_t Buffers::guest_address(const void* host) const {
    const auto h = reinterpret_cast<uintptr_t>(host);
    for (const Bounce& b : bounces_) {
        const auto start = reinterpret_cast<uintptr_t>(b.data.get());
        if (h >= start && h <= start + b.bytes) {
            return b.va + (h - start);
        }
    }
    return guest_window::guest_address(host);
}

uint64_t Buffers::bounce_guest_address(uintptr_t h) const noexcept {
    for (const Bounce& b : bounces_) {
        const auto start = reinterpret_cast<uintptr_t>(b.data.get());
        if (h >= start && h < start + b.bytes) {
            return b.va + (h - start);
        }
    }
    return 0;
}

void Buffers::link_active_bounces() noexcept {
    prev_active_ = t_active_bounce_buffers;
    next_active_ = nullptr;
    if (prev_active_ != nullptr) {
        prev_active_->next_active_ = this;
    }
    t_active_bounce_buffers = this;
    active_linked_ = true;
}

void Buffers::unlink_active_bounces() noexcept {
    if (prev_active_ != nullptr) {
        prev_active_->next_active_ = next_active_;
    }
    if (next_active_ != nullptr) {
        next_active_->prev_active_ = prev_active_;
    } else if (t_active_bounce_buffers == this) {
        t_active_bounce_buffers = prev_active_;
    }
    prev_active_ = nullptr;
    next_active_ = nullptr;
    active_linked_ = false;
}

uint64_t Buffers::active_bounce_guest_address(const void* host) noexcept {
    Buffers* cur = t_active_bounce_buffers;
    if (cur == nullptr) [[likely]] {
        return 0;
    }
    const auto h = reinterpret_cast<uintptr_t>(host);
    while (cur != nullptr) {
        if (const uint64_t va = cur->bounce_guest_address(h); va != 0) {
            return va;
        }
        cur = cur->prev_active_;
    }
    return 0;
}

bool Buffers::disarm_active_bounce(const void* host, size_t bytes) noexcept {
    const auto h = reinterpret_cast<uintptr_t>(host);
    for (Buffers* cur = t_active_bounce_buffers; cur != nullptr; cur = cur->prev_active_) {
        for (Bounce& b : cur->bounces_) {
            if (reinterpret_cast<uintptr_t>(b.data.get()) == h && b.bytes == bytes) {
                b.writable = false;
                return true;
            }
        }
    }
    return false;
}

void disarm_bounce_writeback(const void* host, size_t bytes) {
    if (host != nullptr && bytes != 0) {
        Buffers::disarm_active_bounce(host, bytes);
    }
}

namespace {

std::atomic<bool> g_runs_required{false};
std::atomic<ContiguityViolationFn> g_on_violation{nullptr};

}  // namespace

void set_contiguous_runs_required(bool required, ContiguityViolationFn on_violation) {
    g_on_violation.store(on_violation, std::memory_order_release);
    g_runs_required.store(required, std::memory_order_release);
}

bool contiguous_runs_required() {
    return g_runs_required.load(std::memory_order_acquire);
}

void contiguity_violation(uint64_t window_va) {
    if (!contiguous_runs_required()) {
        return;
    }
    if (ContiguityViolationFn fn = g_on_violation.load(std::memory_order_acquire)) {
        fn(window_va);
    }
}

Stats stats() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    Stats out;
    out.map_calls = s.map_calls;
    out.unmap_calls = s.unmap_calls;
    if (!s.enabled.load(std::memory_order_relaxed)) {
        return out;
    }
    int64_t prev = static_cast<int64_t>(kTrapDelta);
    for (uint64_t i = 0; i < kWindowSlots; ++i) {
        const int64_t d = entry(i).load(std::memory_order_relaxed);
        if (d != static_cast<int64_t>(kTrapDelta)) {
            ++out.mapped_slots;
            if (prev != static_cast<int64_t>(kTrapDelta)) {
                // Same delta == the next slot's page directly follows the previous one.
                (d == prev ? out.contiguous_pairs : out.split_pairs) += 1;
            }
        }
        prev = d;
    }
    return out;
}

void reset_for_testing() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    ReverseWriteGuard rwg(s);
    fill_unmapped_locked();
    s.enabled.store(false, std::memory_order_release);
    s.map_calls = 0;
    s.unmap_calls = 0;
    s.runtime_ranges.clear();
    for (uint64_t i = 0; i <= kWindowSlots; ++i) {
        mark(i).store(0, std::memory_order_relaxed);
    }
    g_verify.store(false, std::memory_order_relaxed);
    g_verify_misses.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> pin_lock(s.pin_mutex);
        s.pins.clear();
        s.relocations.clear();
        s.pin_waiters_active.clear();
        s.active_pin_count = 0;
        s.active_pins.store(0, std::memory_order_release);
        s.pin_wait_count = 0;
        s.max_pin_wait_ns = 0;
    }
}

}  // namespace playgta6::os::guest_window

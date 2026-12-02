#include "os/guest_heap.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <mutex>
#include <iterator>
#include <new>
#include <vector>

#include "os/win32_kernel.h"

namespace playgta6::os {

// Scoped lock on GuestHeap::mutex_ that counts acquisitions and, for acquisitions that found the
// mutex held, the time spent blocked (uncontended path: one try_lock and three plain increments).
class HeapLock {
public:
    explicit HeapLock(const GuestHeap& heap) : heap_(heap), lock_(heap.mutex_, std::try_to_lock) {
        if (!lock_.owns_lock()) {
            const auto t0 = std::chrono::steady_clock::now();
            lock_.lock();
            const auto waited = std::chrono::steady_clock::now() - t0;
            ++heap_.lock_contended_;
            heap_.lock_wait_ns_ += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count());
        }
        ++heap_.lock_acquisitions_;
    }
    void unlock() { lock_.unlock(); }

private:
    const GuestHeap& heap_;
    std::unique_lock<std::mutex> lock_;
};

namespace {

constexpr uint64_t kSmallAlign = GuestHeap::kMinAlignment;

uint64_t round_up(uint64_t value, uint64_t alignment) {
    return (value + (alignment - 1u)) & ~(alignment - 1u);
}

bool is_pow2(uint64_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

uint64_t small_capacity(uint64_t size) {
    return round_up(size == 0 ? 1 : size, kSmallAlign);
}

// 64 segregated size-class bins:
//   0..14: exact 16-byte classes [16, 32, ..., 240]
//  15..62: 4 sub-bins per power of two from 256 B (2^8) up to < 1 MiB (2^20)
//      63: >= 1 MiB (including full 2 MiB segments)
uint8_t bin_for_size(uint64_t size) {
    if (size < 256) {
        return static_cast<uint8_t>((size >> 4) - 1);
    }
    if (size >= (uint64_t{1} << 20)) {
        return 63;
    }
    const unsigned exp = 63u - static_cast<unsigned>(std::countl_zero(size));
    const unsigned sub = static_cast<unsigned>((size >> (exp - 2u)) & 3u);
    return static_cast<uint8_t>(15u + (exp - 8u) * 4u + sub);
}

uint64_t bin_min_size(uint8_t bin) {
    if (bin < 15) {
        return (uint64_t{bin} + 1u) << 4;
    }
    if (bin >= 63) {
        return uint64_t{1} << 20;
    }
    const unsigned off = static_cast<unsigned>(bin) - 15u;
    const unsigned exp = 8u + (off >> 2);
    const unsigned sub = off & 3u;
    return uint64_t{4u + sub} << (exp - 2u);
}

uint64_t arena_alloc(VirtualMemoryArena& arena, uint64_t addr, uint64_t size) {
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
        return arena.virtual_alloc(addr, size, kMemReserve | kMemCommit, PageProtect::ReadWrite);
    } catch (const std::bad_alloc&) {
        return 0;
    }
#else
    return arena.virtual_alloc(addr, size, kMemReserve | kMemCommit, PageProtect::ReadWrite);
#endif
}

}  // namespace

GuestHeap::GuestHeap(VirtualMemoryArena& arena) : arena_(arena) {}

GuestHeap::~GuestHeap() {
    if (!abandoned_) {
        release_all();
    }
}

// ---------------------------------------------------------------------------
// Accounting
// ---------------------------------------------------------------------------

bool GuestHeap::charge_locked(uint64_t size, HeapFamily family) {
    if (soft_limit_ != 0 && (size > soft_limit_ || stats_.live_bytes > soft_limit_ - size)) {
        return false;
    }
    GuestHeapFamilyStats& f = stats_.family[static_cast<size_t>(family)];
    stats_.live_bytes += size;
    stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.live_bytes);
    stats_.live_blocks += 1;
    stats_.total_allocs += 1;
    f.live_bytes += size;
    f.peak_bytes = std::max(f.peak_bytes, f.live_bytes);
    f.live_blocks += 1;
    f.total_allocs += 1;
    return true;
}

void GuestHeap::uncharge_locked(uint64_t size, HeapFamily family) {
    GuestHeapFamilyStats& f = stats_.family[static_cast<size_t>(family)];
    stats_.live_bytes -= size;
    stats_.live_blocks -= 1;
    f.live_bytes -= size;
    f.live_blocks -= 1;
}

void GuestHeap::resize_charge_locked(const Block& block, uint64_t new_size) {
    GuestHeapFamilyStats& f = stats_.family[static_cast<size_t>(block.family)];
    stats_.live_bytes = stats_.live_bytes - block.size + new_size;
    stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.live_bytes);
    f.live_bytes = f.live_bytes - block.size + new_size;
    f.peak_bytes = std::max(f.peak_bytes, f.live_bytes);
    if (block.large) {
        stats_.large_live_bytes = stats_.large_live_bytes - block.size + new_size;
        stats_.large_peak_bytes = std::max(stats_.large_peak_bytes, stats_.large_live_bytes);
    }
}

void GuestHeap::fail_locked(HeapStatus* status, HeapStatus why) {
    if (why == HeapStatus::OutOfMemory || why == HeapStatus::InvalidParameter) {
        stats_.failed_allocs += 1;
    }
    if (status != nullptr) {
        *status = why;
    }
}

void GuestHeap::note_invalid_free(uint64_t va) {
    stats_.invalid_frees += 1;
    if (invalid_logged_ < 8) {
        ++invalid_logged_;
        std::fprintf(stderr,
                     "[guest_heap] ignoring free/realloc of unknown block 0x%llx "
                     "(foreign pointer or double free)\n",
                     static_cast<unsigned long long>(va));
    }
}

void GuestHeap::zero(uint64_t va, uint64_t len) const {
    if (len != 0) {
        std::memset(arena_.translate(va), 0, static_cast<size_t>(len));
    }
}

// ---------------------------------------------------------------------------
// Small / medium backend (segregated size-class bins + O(1) bitmask scan)
// ---------------------------------------------------------------------------

void GuestHeap::insert_free_locked(uint64_t addr, uint64_t size) {
    const uint8_t b = bin_for_size(size);
    auto& vec = bins_[b];
    const size_t idx = vec.size();
    auto [it, inserted] = free_by_addr_.emplace(addr, FreeRange{size, b, idx});
    (void)inserted;
    vec.push_back(BinEntry{addr, size, it});
    free_bin_mask_ |= (uint64_t{1} << b);
}

GuestHeap::FreeAddrMap::iterator GuestHeap::erase_free_locked(FreeAddrMap::iterator it) {
    const uint8_t b = it->second.bin;
    const size_t idx = it->second.bin_index;
    auto& vec = bins_[b];
    if (idx + 1 < vec.size()) {
        const BinEntry moved = vec.back();
        vec[idx] = moved;
        moved.addr_it->second.bin_index = idx;
    }
    vec.pop_back();
    if (vec.empty()) {
        free_bin_mask_ &= ~(uint64_t{1} << b);
    }
    return free_by_addr_.erase(it);
}

std::vector<GuestHeap::Segment>::iterator GuestHeap::find_segment_locked(uint64_t addr) {
    auto it = std::upper_bound(segments_.begin(), segments_.end(), addr,
                               [](uint64_t a, const Segment& s) { return a < s.base; });
    if (it == segments_.begin()) {
        return segments_.end();
    }
    --it;
    return addr < it->base + it->size ? it : segments_.end();
}

void GuestHeap::add_free_locked(uint64_t addr, uint64_t size) {
    auto seg_it = find_segment_locked(addr);
    const uint64_t seg_base = seg_it != segments_.end() ? seg_it->base : 0;
    const uint64_t seg_size = seg_it != segments_.end() ? seg_it->size : 0;
    const uint64_t seg_end = seg_base + seg_size;

    // Bi-directional address coalescing within the same segment (single map lookup).
    auto it = free_by_addr_.lower_bound(addr);
    if (it != free_by_addr_.end() && it->first == addr + size && it->first < seg_end) {
        size += it->second.size;
        it = erase_free_locked(it);
    }
    if (it != free_by_addr_.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second.size == addr && prev->first >= seg_base) {
            addr = prev->first;
            size += prev->second.size;
            erase_free_locked(prev);
        }
    }

    // O54: When a segment becomes completely free, retain at most 1 hot cached empty segment to
    // avoid alloc/free thrashing and immediately release any excess empty segments to the arena.
    if (seg_it != segments_.end() && addr == seg_base && size == seg_size) {
        if (cached_empty_segment_ == 0 || cached_empty_segment_ == seg_base) {
            cached_empty_segment_ = seg_base;
            insert_free_locked(addr, size);
        } else {
            segments_.erase(seg_it);
            stats_.committed_bytes -= seg_size;
            stats_.active_segments = segments_.size();
            stats_.segments_reclaimed += 1;
            stats_.reclaimed_bytes += seg_size;
            arena_.release(seg_base);
        }
        return;
    }
    insert_free_locked(addr, size);
}

uint64_t GuestHeap::take_free_locked(uint64_t capacity, uint64_t alignment) {
    if (free_bin_mask_ == 0) {
        return 0;
    }
    auto try_take_from_bin = [&](uint8_t b, size_t max_scan) -> uint64_t {
        auto& vec = bins_[b];
        const size_t n = vec.size();
        const size_t limit = max_scan == 0 ? n : std::min(n, max_scan);
        for (size_t k = 0; k < limit; ++k) {
            const BinEntry& e = vec[n - 1 - k];
            if (e.size < capacity) {
                continue;
            }
            const uint64_t start = alignment == kSmallAlign ? e.addr : round_up(e.addr, alignment);
            if (start - e.addr + capacity > e.size) {
                continue;
            }
            const uint64_t addr = e.addr;
            const uint64_t size = e.size;
            const auto addr_it = e.addr_it;
            erase_free_locked(addr_it);
            if (addr == cached_empty_segment_) {
                cached_empty_segment_ = 0;
            }
            if (start > addr) {
                insert_free_locked(addr, start - addr);
            }
            const uint64_t tail = addr + size - (start + capacity);
            if (tail != 0) {
                insert_free_locked(start + capacity, tail);
            }
            return start;
        }
        return 0;
    };

    // Free ranges start 16-byte aligned, so any range of capacity + alignment - 16 bytes is
    // guaranteed to fit an aligned block. Probe a few entries in smaller bins first, then jump in
    // O(1) via bitmask scan to the smallest non-empty bin whose minimum size >= guaranteed.
    const uint64_t guaranteed = capacity + (alignment > kSmallAlign ? alignment - kSmallAlign : 0);
    const uint8_t start_bin = bin_for_size(capacity);
    const uint8_t guar_bin = bin_for_size(guaranteed);
    const uint8_t first_always_fit =
        guaranteed <= bin_min_size(guar_bin)
            ? guar_bin
            : static_cast<uint8_t>(std::min<unsigned>(guar_bin + 1u, kNumSizeBins));

    uint64_t partial_mask = free_bin_mask_ & (~uint64_t{0} << start_bin);
    if (first_always_fit < kNumSizeBins) {
        partial_mask &= (uint64_t{1} << first_always_fit) - 1u;
    }
    int tries_left = 16;
    while (partial_mask != 0 && tries_left > 0) {
        const uint8_t b = static_cast<uint8_t>(std::countr_zero(partial_mask));
        partial_mask &= partial_mask - 1u;
        const size_t scan = static_cast<size_t>(tries_left);
        const size_t avail = bins_[b].size();
        if (const uint64_t got = try_take_from_bin(b, scan); got != 0) {
            return got;
        }
        tries_left -= static_cast<int>(std::min(avail, scan));
    }

    if (first_always_fit < kNumSizeBins) {
        const uint64_t guar_mask = free_bin_mask_ & (~uint64_t{0} << first_always_fit);
        if (guar_mask != 0) {
            const uint8_t b = static_cast<uint8_t>(std::countr_zero(guar_mask));
            if (const uint64_t got = try_take_from_bin(b, 1); got != 0) {
                return got;
            }
            // Fallback in case guaranteed > bin_min_size(63) (cannot happen for small blocks).
            if (const uint64_t got = try_take_from_bin(b, 0); got != 0) {
                return got;
            }
        }
    }

    // No guaranteed bin was non-empty: exhaustively check remaining partial-bin entries before
    // growing a new 2 MiB segment.
    uint64_t fallback_mask = free_bin_mask_ & (~uint64_t{0} << start_bin);
    if (first_always_fit < kNumSizeBins) {
        fallback_mask &= (uint64_t{1} << first_always_fit) - 1u;
    }
    while (fallback_mask != 0) {
        const uint8_t b = static_cast<uint8_t>(std::countr_zero(fallback_mask));
        fallback_mask &= fallback_mask - 1u;
        if (const uint64_t got = try_take_from_bin(b, 0); got != 0) {
            return got;
        }
    }
    return 0;
}

bool GuestHeap::grow_locked(uint64_t capacity, uint64_t alignment) {
    const uint64_t need = capacity + (alignment > kSmallAlign ? alignment : 0);
    const uint64_t seg = round_up(std::max(need, kSegmentSize), kAllocationGranularity);
    const uint64_t base = arena_alloc(arena_, 0, seg);
    if (base == 0) {
        return false;
    }
    auto pos = std::lower_bound(segments_.begin(), segments_.end(), base,
                                [](const Segment& s, uint64_t a) { return s.base < a; });
    segments_.insert(pos, Segment{base, seg});
    stats_.committed_bytes += seg;
    stats_.active_segments = segments_.size();
    insert_free_locked(base, seg);
    return true;
}

uint64_t GuestHeap::alloc_small_locked(uint64_t size, uint64_t alignment, HeapFamily family) {
    const uint64_t capacity = small_capacity(size);
    uint64_t addr = take_free_locked(capacity, alignment);
    if (addr == 0 && grow_locked(capacity, alignment)) {
        addr = take_free_locked(capacity, alignment);
    }
    if (addr == 0) {
        return 0;
    }
    Block block;
    block.size = size;
    block.extent = capacity;
    block.committed = capacity;
    block.alignment = alignment;
    block.family = family;
    block.large = false;
    live_.insert(addr, block);
    return addr;
}

// ---------------------------------------------------------------------------
// Large backend
// ---------------------------------------------------------------------------

uint64_t GuestHeap::reserve_large(uint64_t size, uint64_t alignment) {
    const uint64_t rounded = round_up(size == 0 ? 1 : size, kPageSize);
    if (alignment <= kAllocationGranularity) {
        return arena_alloc(arena_, 0, rounded);
    }
    // Alignment above the reservation granularity: find an aligned hole bottom-up (committed large
    // heap blocks must stay at the low end of Wasm64 linear memory) and take it exactly.
    for (int attempt = 0; attempt < 8; ++attempt) {
        const uint64_t probe =
            arena_.reserve(0, rounded + alignment, PageProtect::NoAccess, /*top_down=*/false);
        if (probe == 0) {
            return 0;
        }
        const uint64_t aligned = round_up(probe, alignment);
        arena_.release(probe);
        const uint64_t got = arena_alloc(arena_, aligned, rounded);
        if (got == aligned) {
            return got;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

uint64_t GuestHeap::alloc(uint64_t size,
                          uint64_t alignment,
                          HeapFamily family,
                          uint32_t flags,
                          HeapStatus* status) {
    if (status != nullptr) {
        *status = HeapStatus::Ok;
    }
    if (alignment < kMinAlignment) {
        alignment = kMinAlignment;
    }
    if (!is_pow2(alignment)) {
        HeapLock lock(*this);
        fail_locked(status, HeapStatus::InvalidParameter);
        return 0;
    }
    if (size > kMaxRequest || alignment > kMaxRequest) {
        HeapLock lock(*this);
        fail_locked(status, HeapStatus::OutOfMemory);
        return 0;
    }
    const bool large = size > kLargeThreshold || alignment > kAllocationGranularity;

    {
        HeapLock lock(*this);
        if (!charge_locked(size, family)) {
            fail_locked(status, HeapStatus::OutOfMemory);
            return 0;
        }
        if (!large) {
            const uint64_t va = alloc_small_locked(size, alignment, family);
            if (va == 0) {
                uncharge_locked(size, family);
                stats_.total_allocs -= 1;
                stats_.family[static_cast<size_t>(family)].total_allocs -= 1;
                fail_locked(status, HeapStatus::OutOfMemory);
                return 0;
            }
            // Zero outside the global heap mutex so other threads are not blocked during memset.
            lock.unlock();
            if ((flags & kHeapZeroMemory) != 0) {
                zero(va, size);
            }
            return va;
        }
    }

    const uint64_t va = reserve_large(size, alignment);
    HeapLock lock(*this);
    if (va == 0) {
        uncharge_locked(size, family);
        stats_.total_allocs -= 1;
        stats_.family[static_cast<size_t>(family)].total_allocs -= 1;
        fail_locked(status, HeapStatus::OutOfMemory);
        return 0;
    }
    Block block;
    block.size = size;
    block.extent = round_up(size == 0 ? 1 : size, kPageSize);
    block.committed = block.extent;
    block.alignment = alignment;
    block.family = family;
    block.large = true;
    live_.insert(va, block);
    stats_.large_live_bytes += size;
    stats_.large_peak_bytes = std::max(stats_.large_peak_bytes, stats_.large_live_bytes);
    stats_.large_live_blocks += 1;
    stats_.committed_bytes += block.committed;
    // Fresh arena commits are zero filled: calloc of a large block needs no memset.
    return va;
}

uint64_t GuestHeap::calloc(uint64_t count,
                           uint64_t size,
                           uint64_t alignment,
                           HeapFamily family,
                           HeapStatus* status) {
    if (count != 0 && size > kMaxRequest / count) {
        HeapLock lock(*this);
        fail_locked(status, HeapStatus::OutOfMemory);
        return 0;
    }
    return alloc(count * size, alignment, family, kHeapZeroMemory, status);
}

bool GuestHeap::free(uint64_t va, HeapStatus* status) {
    if (status != nullptr) {
        *status = HeapStatus::Ok;
    }
    if (va == 0) {
        return true;
    }
    HeapLock lock(*this);
    Block block;
    if (!live_.erase(va, &block)) {
        note_invalid_free(va);
        if (status != nullptr) {
            *status = HeapStatus::InvalidPointer;
        }
        return false;
    }
    uncharge_locked(block.size, block.family);
    stats_.total_frees += 1;
    if (block.large) {
        stats_.large_live_bytes -= block.size;
        stats_.large_live_blocks -= 1;
        stats_.committed_bytes -= block.committed;
        lock.unlock();
        arena_.release(va);
    } else {
        add_free_locked(va, block.extent);
    }
    return true;
}

// 0 = resized in place, 1 = must move, 2 = soft limit.
int GuestHeap::resize_in_place_locked(uint64_t va, Block& block, uint64_t size, uint32_t flags,
                                      uint64_t* zero_va_out, uint64_t* zero_len_out) {
    if (size > block.size && soft_limit_ != 0 &&
        stats_.live_bytes + (size - block.size) > soft_limit_) {
        return 2;
    }
    const bool new_large = size > kLargeThreshold;
    const uint64_t old_size = block.size;
    if (block.large) {
        if (!new_large) {
            return 1;
        }
        const uint64_t want = round_up(size, kPageSize);
        if (want <= block.committed) {
            if (block.committed - want >= kPageSize) {
                if (!arena_.decommit(va + want, block.committed - want)) {
                    return 1;
                }
                stats_.committed_bytes -= block.committed - want;
                block.committed = want;
            }
        } else if (want <= block.extent) {
            if (!arena_.commit(va + block.committed, want - block.committed,
                               PageProtect::ReadWrite)) {
                return 1;
            }
            stats_.committed_bytes += want - block.committed;
            block.committed = want;
        } else {
            return 1;
        }
    } else {
        if (new_large) {
            return 1;
        }
        const uint64_t cap = small_capacity(size);
        if (cap <= block.extent) {
            if (block.extent - cap >= kSmallAlign) {
                add_free_locked(va + cap, block.extent - cap);
                block.extent = cap;
                block.committed = cap;
            }
        } else {
            auto nf = free_by_addr_.find(va + block.extent);
            if (nf == free_by_addr_.end() || block.extent + nf->second.size < cap) {
                return 1;
            }
            auto seg_it = find_segment_locked(va);
            if (seg_it == segments_.end() || nf->first >= seg_it->base + seg_it->size) {
                return 1;
            }
            const uint64_t remainder = block.extent + nf->second.size - cap;
            erase_free_locked(nf);
            if (remainder != 0) {
                insert_free_locked(va + cap, remainder);
            }
            block.extent = cap;
            block.committed = cap;
        }
    }
    resize_charge_locked(block, size);
    block.size = size;
    if ((flags & kHeapZeroMemory) != 0 && size > old_size) {
        if (zero_va_out != nullptr && zero_len_out != nullptr) {
            *zero_va_out = va + old_size;
            *zero_len_out = size - old_size;
        } else {
            zero(va + old_size, size - old_size);
        }
    }
    return 0;
}

uint64_t GuestHeap::realloc(uint64_t va,
                            uint64_t size,
                            uint64_t alignment,
                            HeapFamily family,
                            uint32_t flags,
                            HeapStatus* status) {
    if (status != nullptr) {
        *status = HeapStatus::Ok;
    }
    if (va == 0) {
        return alloc(size, alignment == 0 ? kMinAlignment : alignment, family, flags, status);
    }
    if (size == 0) {
        free(va, status);
        return 0;
    }
    if (alignment != 0 && !is_pow2(alignment)) {
        HeapLock lock(*this);
        fail_locked(status, HeapStatus::InvalidParameter);
        return 0;
    }
    if (size > kMaxRequest) {
        HeapLock lock(*this);
        fail_locked(status, HeapStatus::OutOfMemory);
        return 0;
    }

    Block old;
    uint64_t new_align = 0;
    uint64_t zero_va = 0;
    uint64_t zero_len = 0;
    bool resized_in_place = false;
    {
        HeapLock lock(*this);
        Block* live_block = live_.find(va);
        if (live_block == nullptr) {
            note_invalid_free(va);
            if (status != nullptr) {
                *status = HeapStatus::InvalidPointer;
            }
            return 0;
        }
        old = *live_block;
        new_align = std::max(alignment == 0 ? old.alignment : alignment, kMinAlignment);
        if ((va & (new_align - 1u)) == 0) {
            const int r = resize_in_place_locked(va, *live_block, size, flags, &zero_va, &zero_len);
            if (r == 0) {
                live_block->alignment = std::max(old.alignment, new_align);
                resized_in_place = true;
            } else if (r == 2) {
                fail_locked(status, HeapStatus::OutOfMemory);
                return 0;
            }
        }
    }
    if (resized_in_place) {
        if (zero_len != 0) {
            zero(zero_va, zero_len);
        }
        return va;
    }

    // Move: allocate, copy outside the lock, free the old block.
    const uint64_t moved = this->alloc(size, new_align, old.family, 0, status);
    if (moved == 0) {
        return 0;
    }
    const uint64_t keep = std::min(old.size, size);
    std::memcpy(arena_.translate(moved), arena_.translate(va), static_cast<size_t>(keep));
    if ((flags & kHeapZeroMemory) != 0 && size > old.size) {
        zero(moved + old.size, size - old.size);
    }
    free(va);
    return moved;
}

uint64_t GuestHeap::expand(uint64_t va, uint64_t size, HeapStatus* status) {
    if (status != nullptr) {
        *status = HeapStatus::Ok;
    }
    HeapLock lock(*this);
    Block* live_block = live_.find(va);
    if (va == 0 || live_block == nullptr) {
        if (va != 0) {
            note_invalid_free(va);
        }
        if (status != nullptr) {
            *status = HeapStatus::InvalidPointer;
        }
        return 0;
    }
    if (size == 0 || size > kMaxRequest) {
        fail_locked(status, size == 0 ? HeapStatus::InvalidParameter : HeapStatus::OutOfMemory);
        return 0;
    }
    if (resize_in_place_locked(va, *live_block, size, 0) != 0) {
        fail_locked(status, HeapStatus::OutOfMemory);
        return 0;
    }
    return va;
}

uint64_t GuestHeap::usable_size(uint64_t va) const {
    HeapLock lock(*this);
    const Block* live_block = live_.find(va);
    return live_block == nullptr ? kInvalidSize : live_block->size;
}

bool GuestHeap::block_info(uint64_t va, HeapBlockInfo* out) const {
    HeapLock lock(*this);
    const Block* live_block = live_.find(va);
    if (va == 0 || live_block == nullptr) {
        return false;
    }
    if (out != nullptr) {
        out->size = live_block->size;
        out->alignment = live_block->alignment;
        out->family = live_block->family;
        out->large = live_block->large;
    }
    return true;
}

GuestHeapStats GuestHeap::stats() const {
    HeapLock lock(*this);
    GuestHeapStats copy = stats_;
    copy.soft_limit_bytes = soft_limit_;
    copy.lock_acquisitions = lock_acquisitions_;
    copy.lock_contended = lock_contended_;
    copy.lock_wait_ns = lock_wait_ns_;
    copy.active_segments = segments_.size();
    return copy;
}

void GuestHeap::set_soft_limit(uint64_t bytes) {
    HeapLock lock(*this);
    soft_limit_ = bytes;
}

uint64_t GuestHeap::soft_limit() const {
    HeapLock lock(*this);
    return soft_limit_;
}

uint64_t GuestHeap::reclaim_empty_segments() {
    HeapLock lock(*this);
    uint64_t reclaimed = 0;
    size_t write_idx = 0;
    for (size_t i = 0; i < segments_.size(); ++i) {
        const uint64_t base = segments_[i].base;
        const uint64_t seg_size = segments_[i].size;
        auto free_it = free_by_addr_.find(base);
        if (free_it != free_by_addr_.end() && free_it->second.size == seg_size) {
            erase_free_locked(free_it);
            if (cached_empty_segment_ == base) {
                cached_empty_segment_ = 0;
            }
            stats_.committed_bytes -= seg_size;
            stats_.segments_reclaimed += 1;
            stats_.reclaimed_bytes += seg_size;
            reclaimed += seg_size;
            arena_.release(base);
        } else {
            if (write_idx != i) {
                segments_[write_idx] = segments_[i];
            }
            ++write_idx;
        }
    }
    segments_.resize(write_idx);
    stats_.active_segments = segments_.size();
    return reclaimed;
}

void GuestHeap::abandon() {
    HeapLock lock(*this);
    abandoned_ = true;
    live_.clear();
    segments_.clear();
    free_by_addr_.clear();
    for (auto& bin : bins_) {
        bin.clear();
    }
    free_bin_mask_ = 0;
    cached_empty_segment_ = 0;
    stats_ = GuestHeapStats{};
}

void GuestHeap::release_all() {
    HeapLock lock(*this);
    live_.for_each([this](uint64_t va, const Block& block) {
        if (block.large) {
            arena_.release(va);
        }
    });
    for (const Segment& seg : segments_) {
        arena_.release(seg.base);
    }
    live_.clear();
    segments_.clear();
    free_by_addr_.clear();
    for (auto& bin : bins_) {
        bin.clear();
    }
    free_bin_mask_ = 0;
    cached_empty_segment_ = 0;
    stats_ = GuestHeapStats{};
}

// ---------------------------------------------------------------------------
// Default (process) heap
// ---------------------------------------------------------------------------

namespace {

struct DefaultHeapState {
    std::mutex mutex;
    std::atomic<GuestHeap*> current{nullptr};
    std::vector<GuestHeap*> retired;  // kept reachable and alive on purpose
};

DefaultHeapState& default_state() {
    static DefaultHeapState* state = new DefaultHeapState();
    return *state;
}

}  // namespace

GuestHeap& default_guest_heap() {
    VirtualMemoryArena* arena = win32::get_vmem_arena();
    DefaultHeapState& st = default_state();
    GuestHeap* h = st.current.load(std::memory_order_acquire);
    if (h != nullptr && &h->arena() == arena) {
        return *h;
    }
    std::lock_guard<std::mutex> lock(st.mutex);
    h = st.current.load(std::memory_order_acquire);
    if (h != nullptr && &h->arena() == arena) {
        return *h;
    }
    uint64_t limit = 0;
    if (h != nullptr) {
        limit = h->soft_limit();
        h->abandon();
        st.retired.push_back(h);
    }
    GuestHeap* fresh = new GuestHeap(*arena);
    fresh->set_soft_limit(limit);
    st.current.store(fresh, std::memory_order_release);
    return *fresh;
}

// ---------------------------------------------------------------------------
// CRT family
// ---------------------------------------------------------------------------

namespace guest_crt {

namespace {

void set_err(int32_t* out, int32_t value) {
    if (out != nullptr) {
        *out = value;
    }
}

int32_t errno_for(HeapStatus status) {
    return (status == HeapStatus::InvalidParameter || status == HeapStatus::InvalidPointer)
               ? EINVAL
               : ENOMEM;
}

}  // namespace

void* malloc(size_t size, int32_t* errno_out) {
    GuestHeap& h = default_guest_heap();
    HeapStatus st = HeapStatus::Ok;
    const uint64_t va = h.alloc(size, GuestHeap::kMinAlignment, HeapFamily::Crt, 0, &st);
    if (va == 0) {
        set_err(errno_out, ENOMEM);
        return nullptr;
    }
    return h.to_host(va);
}

void* calloc(size_t count, size_t size, int32_t* errno_out) {
    GuestHeap& h = default_guest_heap();
    HeapStatus st = HeapStatus::Ok;
    const uint64_t va = h.calloc(count, size, GuestHeap::kMinAlignment, HeapFamily::Crt, &st);
    if (va == 0) {
        set_err(errno_out, ENOMEM);
        return nullptr;
    }
    return h.to_host(va);
}

void* realloc(void* ptr, size_t size, int32_t* errno_out) {
    GuestHeap& h = default_guest_heap();
    HeapStatus st = HeapStatus::Ok;
    const uint64_t va = h.realloc(h.to_guest(ptr), size, 0, HeapFamily::Crt, 0, &st);
    if (va == 0 && (size != 0 || st != HeapStatus::Ok)) {
        set_err(errno_out, errno_for(st));
    }
    return h.to_host(va);
}

void* recalloc(void* ptr, size_t count, size_t size, int32_t* errno_out) {
    GuestHeap& h = default_guest_heap();
    if (count != 0 && size > GuestHeap::kMaxRequest / count) {
        set_err(errno_out, ENOMEM);
        return nullptr;
    }
    HeapStatus st = HeapStatus::Ok;
    const uint64_t total = static_cast<uint64_t>(count) * size;
    const uint64_t va =
        h.realloc(h.to_guest(ptr), total, 0, HeapFamily::Crt, kHeapZeroMemory, &st);
    if (va == 0 && (total != 0 || st != HeapStatus::Ok)) {
        set_err(errno_out, errno_for(st));
    }
    return h.to_host(va);
}

void* expand(void* ptr, size_t size, int32_t* errno_out) {
    GuestHeap& h = default_guest_heap();
    HeapStatus st = HeapStatus::Ok;
    const uint64_t va = h.expand(h.to_guest(ptr), size, &st);
    if (va == 0) {
        set_err(errno_out, errno_for(st));
        return nullptr;
    }
    return h.to_host(va);
}

void free(void* ptr) {
    GuestHeap& h = default_guest_heap();
    h.free(h.to_guest(ptr));
}

void* aligned_malloc(size_t size, size_t alignment, int32_t* errno_out) {
    if (!is_pow2(alignment)) {
        set_err(errno_out, EINVAL);
        return nullptr;
    }
    GuestHeap& h = default_guest_heap();
    HeapStatus st = HeapStatus::Ok;
    const uint64_t va = h.alloc(size, alignment, HeapFamily::Crt, 0, &st);
    if (va == 0) {
        set_err(errno_out, errno_for(st));
        return nullptr;
    }
    return h.to_host(va);
}

void* aligned_realloc(void* ptr, size_t size, size_t alignment, int32_t* errno_out) {
    if (!is_pow2(alignment)) {
        set_err(errno_out, EINVAL);
        return nullptr;
    }
    if (ptr == nullptr) {
        return aligned_malloc(size, alignment, errno_out);
    }
    GuestHeap& h = default_guest_heap();
    if (size == 0) {
        h.free(h.to_guest(ptr));
        return nullptr;
    }
    HeapStatus st = HeapStatus::Ok;
    const uint64_t va = h.realloc(h.to_guest(ptr), size, alignment, HeapFamily::Crt, 0, &st);
    if (va == 0) {
        set_err(errno_out, errno_for(st));
        return nullptr;
    }
    return h.to_host(va);
}

void aligned_free(void* ptr) {
    free(ptr);
}

size_t msize(void* ptr, int32_t* errno_out) {
    GuestHeap& h = default_guest_heap();
    const uint64_t size = h.usable_size(h.to_guest(ptr));
    if (size == GuestHeap::kInvalidSize) {
        set_err(errno_out, EINVAL);
        return static_cast<size_t>(-1);
    }
    return static_cast<size_t>(size);
}

char* strdup(const char* str, int32_t* errno_out) {
    if (str == nullptr) {
        set_err(errno_out, EINVAL);
        return nullptr;
    }
    const size_t len = std::strlen(str) + 1;
    char* copy = static_cast<char*>(guest_crt::malloc(len, errno_out));
    if (copy != nullptr) {
        std::memcpy(copy, str, len);
    }
    return copy;
}

uint16_t* wcsdup(const uint16_t* str, int32_t* errno_out) {
    if (str == nullptr) {
        set_err(errno_out, EINVAL);
        return nullptr;
    }
    size_t n = 0;
    while (str[n] != 0) {
        ++n;
    }
    auto* copy = static_cast<uint16_t*>(guest_crt::malloc((n + 1) * sizeof(uint16_t), errno_out));
    if (copy != nullptr) {
        std::memcpy(copy, str, (n + 1) * sizeof(uint16_t));
    }
    return copy;
}

}  // namespace guest_crt

}  // namespace playgta6::os

extern "C" {

int32_t pg6_guest_heap_get_stats(Pg6GuestHeapStats* out) {
    if (out == nullptr) {
        return 0;
    }
    const playgta6::os::GuestHeapStats s = playgta6::os::default_guest_heap().stats();
    auto fam = [](const playgta6::os::GuestHeapFamilyStats& f) {
        return Pg6GuestHeapFamilyStats{f.live_bytes, f.peak_bytes, f.live_blocks, f.total_allocs};
    };
    out->live_bytes = s.live_bytes;
    out->peak_bytes = s.peak_bytes;
    out->live_blocks = s.live_blocks;
    out->total_allocs = s.total_allocs;
    out->total_frees = s.total_frees;
    out->failed_allocs = s.failed_allocs;
    out->invalid_frees = s.invalid_frees;
    out->soft_limit_bytes = s.soft_limit_bytes;
    out->large_live_bytes = s.large_live_bytes;
    out->large_peak_bytes = s.large_peak_bytes;
    out->large_live_blocks = s.large_live_blocks;
    out->committed_bytes = s.committed_bytes;
    out->crt = fam(s.family[0]);
    out->xmem = fam(s.family[1]);
    out->other = fam(s.family[2]);
    return 1;
}

void pg6_guest_heap_set_soft_limit(uint64_t bytes) {
    playgta6::os::default_guest_heap().set_soft_limit(bytes);
}

}  // extern "C"

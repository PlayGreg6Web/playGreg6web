#include "os/vmem.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

#include "os/vmem_backing.h"

// The translation base lifted code and the import bridge add to every guest address
// (docs/wasm_abi.md "Guest Address Space"). Identity until an arena is published.
extern "C" {
uint64_t __playgta6_guest_base = 0;
}

namespace playgta6::os {

namespace {

#ifdef __EMSCRIPTEN__
// The wasm pool cannot spare address space for an inaccessible [0, space_base) prefix.
constexpr bool kGuardLowAddresses = false;
#else
constexpr bool kGuardLowAddresses = true;
#endif

std::atomic<ArenaObserver> g_arena_observer{nullptr};

thread_local int t_diagnostic_reads = 0;

// DiagnosticReads: the lock may be held by this very thread (a fault inside a held view), where
// waiting can never succeed, or briefly by another one; give up after a short bounded wait.
bool try_lock_bounded(std::unique_lock<std::mutex>& lock) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    do {
        if (lock.try_lock()) {
            return true;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

void notify(const VirtualMemoryArena& arena,
            ArenaEvent event,
            uint64_t va,
            uint64_t size,
            PageProtect protect,
            bool ok) {
    if (ArenaObserver observer = g_arena_observer.load(std::memory_order_acquire)) {
        observer(arena, event, va, size, protect, ok);
    }
}

}  // namespace

namespace {

// Committed runs, newest last (see take_written_pages): a bounded log, so a caller that falls
// further behind than kCommitLogSize commits gets `false`.
struct CommitRecord {
    uintptr_t start = 0;
    uint64_t len = 0;
};
constexpr uint64_t kCommitLogSize = 16384;
std::mutex g_commit_log_mutex;
std::vector<CommitRecord> g_commit_log(kCommitLogSize);
uint64_t g_commit_seq = 0;  // number of runs ever logged

void log_commit(const uint8_t* p, uint64_t len) {
    std::lock_guard<std::mutex> lock(g_commit_log_mutex);
    g_commit_log[static_cast<size_t>(g_commit_seq % kCommitLogSize)] = {reinterpret_cast<uintptr_t>(p), len};
    ++g_commit_seq;
}

}  // namespace

void set_write_tracking(bool on) {
    backing::set_write_watch(on);
}

void set_lazy_commit(bool on) {
    backing::set_lazy_commit(on);
}

bool lazy_commit_enabled() {
    return backing::lazy_commit_enabled();
}

uint64_t lazy_deferred_bytes() {
    return backing::lazy_deferred_bytes();
}

uint64_t lazy_commit_faults() {
    return backing::lazy_commit_faults();
}

bool take_written_pages(const void* host, uint64_t len, uint64_t* commit_seq, std::vector<uint64_t>* offsets) {
    if (commit_seq == nullptr) {
        return false;
    }
    // The commit_seq form has no fan-out position: it is told only what this call consumed.
    WriteCursor cursor{*commit_seq, 0, ~uint64_t{0}};
    const bool ok = take_written_pages(host, len, &cursor, offsets);
    *commit_seq = cursor.commit_seq;
    return ok;
}

static bool take_written_pages_impl(const void* host, uint64_t len, WriteCursor* cursor,
                                    std::vector<uint64_t>* offsets, bool views_only) {
    uint64_t* commit_seq = cursor != nullptr ? &cursor->commit_seq : nullptr;
    if (host == nullptr || len == 0 || commit_seq == nullptr || offsets == nullptr) {
        return false;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(host) & ~(uintptr_t{kWrittenPageSize} - 1);
    const uintptr_t end = reinterpret_cast<uintptr_t>(host) + static_cast<uintptr_t>(len);
    {
        std::lock_guard<std::mutex> lock(g_commit_log_mutex);
        if (*commit_seq > g_commit_seq || g_commit_seq - *commit_seq > kCommitLogSize) {
            *commit_seq = g_commit_seq;
            return false;
        }
        for (uint64_t s = *commit_seq; s < g_commit_seq; ++s) {
            const CommitRecord& r = g_commit_log[static_cast<size_t>(s % kCommitLogSize)];
            const uintptr_t lo = std::max<uintptr_t>(r.start, start);
            const uintptr_t hi = std::min<uintptr_t>(r.start + static_cast<uintptr_t>(r.len), end);
            for (uintptr_t page = (lo - start) / kWrittenPageSize * kWrittenPageSize + start; lo < hi && page < hi;
                 page += kWrittenPageSize) {
                offsets->push_back(static_cast<uint64_t>(page - start));
            }
        }
        *commit_seq = g_commit_seq;
    }
    return views_only ? backing::take_written_view_pages(static_cast<const uint8_t*>(host), len, &cursor->view_clock, offsets)
                      : backing::take_written_pages(static_cast<const uint8_t*>(host), len, &cursor->view_clock,
                                                    cursor->watch_epoch == ~uint64_t{0} ? nullptr : &cursor->watch_epoch,
                                                    cursor->peek_watch, offsets);
}

void take_written_pages_ranges(const std::vector<std::pair<uintptr_t, uintptr_t>>& ranges, WriteCursor* cursor,
                               std::vector<uintptr_t>* pages, std::vector<uint8_t>* ok) {
    ok->assign(ranges.size(), 0);
    if (cursor == nullptr || pages == nullptr || ranges.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_commit_log_mutex);
        if (cursor->commit_seq > g_commit_seq || g_commit_seq - cursor->commit_seq > kCommitLogSize) {
            cursor->commit_seq = g_commit_seq;
            return;  // all unknown
        }
        for (uint64_t s = cursor->commit_seq; s < g_commit_seq; ++s) {
            const CommitRecord& r = g_commit_log[static_cast<size_t>(s % kCommitLogSize)];
            const uintptr_t r_end = r.start + static_cast<uintptr_t>(r.len);
            // The first range ending after the record's start.
            auto it = std::upper_bound(ranges.begin(), ranges.end(), r.start,
                                       [](uintptr_t v, const std::pair<uintptr_t, uintptr_t>& x) { return v < x.second; });
            for (; it != ranges.end() && it->first < r_end; ++it) {
                const uintptr_t lo = std::max<uintptr_t>(r.start, it->first);
                const uintptr_t hi = std::min<uintptr_t>(r_end, it->second);
                for (uintptr_t page = lo & ~(uintptr_t{kWrittenPageSize} - 1); page < hi; page += kWrittenPageSize) {
                    pages->push_back(page);
                }
            }
        }
        cursor->commit_seq = g_commit_seq;
    }
    // The new position: the clocks read before any range is taken (a take's own result stays where
    // it was for a range without views or watch bits, so it says nothing about the others).
    uint64_t view_clock = cursor->view_clock;
    uint64_t watch_epoch = cursor->watch_epoch;
    backing::write_positions(&view_clock, &watch_epoch);
    if (cursor->watch_epoch == ~uint64_t{0}) {
        watch_epoch = ~uint64_t{0};  // the consumed-only form stays so
    }
    // The ranges a WriteBatch already collected are served in one pass; the rest one take each.
    std::vector<uint8_t> batched;
    if (cursor->watch_epoch != ~uint64_t{0} && !cursor->peek_watch) {
        backing::take_precollected_pages(ranges, cursor->watch_epoch, &batched, pages);
    }
    // #663: the others (shared views in them, or outside a collected range) in one batched take when
    // there are views among them, else one take each.
    thread_local std::vector<std::pair<uintptr_t, uintptr_t>> rest;
    rest.clear();
    for (size_t i = 0; i < ranges.size(); ++i) {
        if ((batched.empty() || batched[i] == 0) && ranges[i].second > ranges[i].first) {
            rest.push_back(ranges[i]);
        }
    }
    bool rest_taken = false;
    if (!rest.empty()) {
        uint64_t vc = cursor->view_clock;
        uint64_t ep = cursor->watch_epoch;
        rest_taken = backing::take_written_pages_batch(rest, &vc, cursor->watch_epoch == ~uint64_t{0} ? nullptr : &ep,
                                                       cursor->peek_watch, pages);
    }
    std::vector<uint64_t> offsets;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (!batched.empty() && batched[i] != 0) {
            (*ok)[i] = 1;
            continue;
        }
        if (rest_taken) {
            (*ok)[i] = ranges[i].second > ranges[i].first ? 1 : 0;
            continue;
        }
        const auto& [lo, hi] = ranges[i];
        uint64_t vc = cursor->view_clock;
        uint64_t ep = cursor->watch_epoch;
        offsets.clear();
        if (hi > lo && backing::take_written_pages(reinterpret_cast<const uint8_t*>(lo), static_cast<uint64_t>(hi - lo), &vc,
                                                   cursor->watch_epoch == ~uint64_t{0} ? nullptr : &ep,
                                                   cursor->peek_watch, &offsets)) {
            (*ok)[i] = 1;
            const uintptr_t base = lo & ~(uintptr_t{kWrittenPageSize} - 1);
            for (uint64_t off : offsets) {
                pages->push_back(base + static_cast<uintptr_t>(off));
            }
        }
    }
    cursor->view_clock = view_clock;
    cursor->watch_epoch = watch_epoch;
}

WriteBatch::WriteBatch(std::vector<std::pair<uintptr_t, uintptr_t>>* ranges) {
    backing::precollect_begin(ranges);
}

WriteBatch::~WriteBatch() {
    backing::precollect_end();
}

void thread_write_watch_stats(uint64_t* calls, uint64_t* scanned_bytes) {
    backing::thread_watch_stats(calls, scanned_bytes);
}

void set_cold_parking(uint32_t idle_precollects) {
    backing::set_cold_parking(idle_precollects);
}

void cold_parking_stats(uint64_t* parked_bytes, uint64_t* faults, uint64_t* unparks) {
    backing::cold_parking_stats(parked_bytes, faults, unparks);
}

bool take_written_pages(const void* host, uint64_t len, WriteCursor* cursor, std::vector<uint64_t>* offsets) {
    return take_written_pages_impl(host, len, cursor, offsets, false);
}

bool take_written_view_pages(const void* host, uint64_t len, WriteCursor* cursor, std::vector<uint64_t>* offsets) {
    return take_written_pages_impl(host, len, cursor, offsets, true);
}

uint64_t shared_view_write_faults() {
    return backing::tracked_view_faults();
}

bool materialize_host_range(const void* p, uint64_t len) {
    if (p == nullptr || len == 0) {
        return true;
    }
    return backing::materialize_for_write(static_cast<uint8_t*>(const_cast<void*>(p)), static_cast<size_t>(len));
}

HostWriteScope::HostWriteScope(const void* p, uint64_t len) {
    if (p != nullptr && len != 0) {
        lo_ = reinterpret_cast<uintptr_t>(p);
        hi_ = lo_ + static_cast<uintptr_t>(len);
        backing::pin_views(lo_, hi_, true);
    }
}

HostWriteScope::~HostWriteScope() {
    if (hi_ != 0) {
        backing::pin_views(lo_, hi_, false);
    }
}

ArenaObserver set_arena_observer(ArenaObserver observer) {
    return g_arena_observer.exchange(observer, std::memory_order_acq_rel);
}

VirtualMemoryArena::VirtualMemoryArena(uint64_t default_base,
                                       uint64_t space_size,
                                       ArenaPlacement placement,
                                       uint64_t shared_zone) {
    uint64_t aligned = kDefaultArenaBase;
    if (default_base >= kAllocationGranularity &&
        align_up_checked(default_base, kAllocationGranularity, aligned) &&
        aligned >= kAllocationGranularity) {
        default_base_ = aligned;
    } else {
        default_base_ = kDefaultArenaBase;
    }
    space_base_ = default_base_;
    occupied_prefix_end_ = default_base_;

    uint64_t size = 0;
    if (space_size == 0 || !align_up_checked(space_size, kAllocationGranularity, size) ||
        size > UINT64_MAX - space_base_) {
        return;
    }
    space_size_ = size;

    // O36: the shared zone is the top of the space; the backing keeps it able to hold views.
    uint64_t zone = 0;
    if (shared_zone != 0 && backing::shared_pages_supported() &&
        align_up_checked(shared_zone, kAllocationGranularity, zone) && zone < size) {
        shared_zone_size_ = zone;
        shared_zone_base_ = space_base_ + size - zone;
    }
    auto reserve_backing = [&](uint64_t bytes, uint64_t preferred, uint64_t zone_start_offset) -> uint8_t* {
        return shared_zone_size_ != 0 ? backing::reserve_with_shared_zone(bytes, preferred, zone_start_offset)
                                      : backing::reserve(bytes, preferred);
    };

    if (placement == ArenaPlacement::PreferIdentity) {
        if (uint8_t* host = reserve_backing(size, space_base_, size - shared_zone_size_)) {
            backing_ = host;
            backing_size_ = size;
            guest_base_ = 0;
            return;
        }
    }
    if (kGuardLowAddresses) {
        // Back guest VAs [0, space_end): the part below space_base_ is never committed, so null
        // and small guest pointers fault.
        // One extra granule so that the base can be 64 KiB aligned (mmap only aligns to 4 KiB):
        // guest 64 KiB alignment then carries over to host pointers.
        const uint64_t total = space_base_ + size + kAllocationGranularity;
        // (Hosts with shared zones return 64 KiB aligned reservations: guest_base_ == host.)
        if (uint8_t* host = reserve_backing(total, 0, space_base_ + size - shared_zone_size_)) {
            backing_ = host;
            backing_size_ = total;
            uint64_t aligned = 0;
            align_up_checked(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host)),
                             kAllocationGranularity, aligned);
            guest_base_ = aligned;
        }
    } else if (uint8_t* host = reserve_backing(size, 0, size - shared_zone_size_)) {
        backing_ = host;
        backing_size_ = size;
        guest_base_ = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host)) - space_base_;
    }
    if (backing_ == nullptr) {
        shared_zone_size_ = 0;
        shared_zone_base_ = 0;
    }
}

VirtualMemoryArena::~VirtualMemoryArena() {
    if (backing_ != nullptr) {
        backing::release(backing_, backing_size_);
    }
}

bool VirtualMemoryArena::protections_enforced() {
    return backing::enforces_protection();
}

bool VirtualMemoryArena::is_valid_protect(PageProtect protect) {
    switch (protect) {
        case PageProtect::NoAccess:
        case PageProtect::ReadOnly:
        case PageProtect::ReadWrite:
        case PageProtect::ExecuteRead:
        case PageProtect::ExecuteReadWrite:
            return true;
        default:
            return false;
    }
}

void VirtualMemoryArena::invalidate_lookup_cache_locked() const {
    last_res_ = nullptr;
    lookup_cache_.fill(nullptr);
}

void VirtualMemoryArena::mark_decommitted_page_locked(uint64_t va,
                                                      uint64_t& cached_key,
                                                      DecommitChunk*& cached_chunk) {
    if (va < space_base_) {
        return;
    }
    const uint64_t rel = va - space_base_;
    const uint64_t key = rel >> kDecommitChunkShift;
    if (cached_chunk == nullptr || key != cached_key) {
        cached_key = key;
        cached_chunk = &decommitted_chunks_[key];
    }
    const size_t idx = static_cast<size_t>((rel >> 12) & 0xFFFu);
    const uint64_t mask = uint64_t{1} << (idx & 63u);
    if ((cached_chunk->bits[idx >> 6] & mask) == 0) {
        cached_chunk->bits[idx >> 6] |= mask;
        ++cached_chunk->count;
    }
}

bool VirtualMemoryArena::consume_reclaimed_page_locked(uint64_t va,
                                                       uint64_t& cached_key,
                                                       DecommitChunk*& cached_chunk) {
    if (decommitted_chunks_.empty() || va < space_base_) {
        return false;
    }
    const uint64_t rel = va - space_base_;
    const uint64_t key = rel >> kDecommitChunkShift;
    if (cached_chunk == nullptr || key != cached_key) {
        auto it = decommitted_chunks_.find(key);
        if (it == decommitted_chunks_.end()) {
            cached_key = key;
            cached_chunk = nullptr;
            return false;
        }
        cached_key = key;
        cached_chunk = &it->second;
    }
    const size_t idx = static_cast<size_t>((rel >> 12) & 0xFFFu);
    const uint64_t mask = uint64_t{1} << (idx & 63u);
    if ((cached_chunk->bits[idx >> 6] & mask) == 0) {
        return false;
    }
    cached_chunk->bits[idx >> 6] &= ~mask;
    if (--cached_chunk->count == 0) {
        decommitted_chunks_.erase(key);
        cached_chunk = nullptr;
    }
    return true;
}

VirtualMemoryArena::Reservation* VirtualMemoryArena::find_reservation_locked(uint64_t addr) {
    return const_cast<Reservation*>(
        static_cast<const VirtualMemoryArena*>(this)->find_reservation_locked(addr));
}

const VirtualMemoryArena::Reservation* VirtualMemoryArena::find_reservation_locked(uint64_t addr) const {
    if (last_res_ != nullptr && addr >= last_res_->base && addr < last_res_->base + last_res_->size) {
        return last_res_;
    }
    const size_t slot = static_cast<size_t>((addr >> 20) & (kLookupCacheSize - 1));
    const Reservation* cached = lookup_cache_[slot];
    if (cached != nullptr && addr >= cached->base && addr < cached->base + cached->size) {
        last_res_ = cached;
        return cached;
    }
    auto it = reservations_.upper_bound(addr);
    if (it == reservations_.begin()) {
        return nullptr;
    }
    --it;
    const Reservation& res = it->second;
    if (addr >= res.base && addr < res.base + res.size) {
        lookup_cache_[slot] = &res;
        last_res_ = &res;
        return &res;
    }
    return nullptr;
}

// Every page of [addr, addr + len) is committed with a readable (or writable) protection.
// The range may cross reservations.
bool VirtualMemoryArena::pages_allow_locked(uint64_t addr, size_t len, bool need_write) const {
    if (len == 0 || addr > UINT64_MAX - len) {
        return false;
    }
    const uint64_t end = addr + len;
    uint64_t cursor = addr;
    while (cursor < end) {
        const Reservation* res = find_reservation_locked(cursor);
        if (res == nullptr) {
            return false;
        }
        const uint64_t res_end = res->base + res->size;
        const uint64_t stop = std::min(end, res_end);
        if (res->page_chunks.empty()) {
            return false;
        }
        const size_t first_page = static_cast<size_t>((cursor - res->base) / kPageSize);
        const size_t last_page = static_cast<size_t>((stop - 1u - res->base) / kPageSize);
        for (size_t p = first_page; p <= last_page; ++p) {
            const PageMeta page = res->get_page(p);
            if (page.state() != MemState::Commit ||
                !(need_write ? is_writable(page.protect()) : is_readable(page.protect()))) {
                return false;
            }
        }
        cursor = stop;
    }
    return true;
}

bool VirtualMemoryArena::range_overlaps_locked(uint64_t start, uint64_t end) const {
    auto it = reservations_.lower_bound(start);
    if (it != reservations_.end()) {
        if (it->second.base < end) {
            return true;
        }
    }
    if (it != reservations_.begin()) {
        --it;
        const uint64_t prev_end = it->second.base + it->second.granularity_size;
        if (prev_end > start) {
            return true;
        }
    }
    return false;
}

uint64_t VirtualMemoryArena::find_free_va_locked(uint64_t granularity_size) {
    const uint64_t space_end = shared_zone_size_ != 0 ? shared_zone_base_ : space_base_ + space_size_;
    uint64_t candidate = occupied_prefix_end_;
    // Hinted inserts and placeholder coalesces may cover the cached boundary.
    auto it = reservations_.upper_bound(candidate);
    if (it != reservations_.begin()) --it;
    for (; it != reservations_.end(); ++it) {
        const auto& res = it->second;
        const uint64_t res_end = res.base + res.granularity_size;
        if (res_end <= candidate) {
            continue;
        }
        // Learn only contiguous occupied prefixes, never skip a hole that a smaller
        // future request could use. Do this lazily so hinted reservations pay no search.
        if (res.base <= occupied_prefix_end_) occupied_prefix_end_ = res_end;
        if (candidate <= UINT64_MAX - granularity_size &&
            candidate + granularity_size <= res.base) {
            break;
        }
        if (res_end > candidate) {
            candidate = res_end;
        }
    }
    if (candidate > space_end || granularity_size > space_end - candidate) {
        return 0;  // address space exhausted
    }
    return candidate;
}

uint64_t VirtualMemoryArena::reserve_locked(uint64_t hint_addr,
                                            uint64_t size,
                                            PageProtect allocation_protect) {
    if (size == 0 || !is_valid_protect(allocation_protect) || !valid()) {
        return 0;
    }

    uint64_t base = 0;
    uint64_t res_size = 0;
    uint64_t gran_size = 0;

    if (hint_addr != 0) {
        base = align_down(hint_addr, kAllocationGranularity);
        if (base < kAllocationGranularity) {
            return 0;
        }
        if (hint_addr > UINT64_MAX - size) {
            return 0;
        }
        uint64_t aligned_end = 0;
        if (!align_up_checked(hint_addr + size, kPageSize, aligned_end)) {
            return 0;
        }
        res_size = aligned_end - base;
        if (!align_up_checked(res_size, kAllocationGranularity, gran_size)) {
            return 0;
        }
        if (base > UINT64_MAX - gran_size) {
            return 0;
        }
        // Only addresses inside the backed space can be handed out (and, O36, not in the shared
        // zone: its pages can only be views).
        if (base < space_base_ || gran_size > space_size_ ||
            base - space_base_ > space_size_ - gran_size) {
            return 0;
        }
        if (shared_zone_size_ != 0 && base + gran_size > shared_zone_base_) {
            return 0;
        }
        if (range_overlaps_locked(base, base + gran_size)) {
            return 0;
        }
    } else {
        if (!align_up_checked(size, kPageSize, res_size)) {
            return 0;
        }
        if (!align_up_checked(res_size, kAllocationGranularity, gran_size)) {
            return 0;
        }
        base = find_free_va_locked(gran_size);
        if (base == 0) {
            return 0;
        }
    }

    const size_t page_count = static_cast<size_t>(res_size / kPageSize);
    Reservation res;
    res.base = base;
    res.size = res_size;
    res.granularity_size = gran_size;
    res.allocation_protect = allocation_protect;
    res.page_count = page_count;

    reservations_.emplace(base, std::move(res));
    reserved_bytes_ += res_size;
    return base;
}

bool VirtualMemoryArena::commit_locked(uint64_t addr, uint64_t size, PageProtect protect, uint64_t* newly_committed) {
    if (newly_committed != nullptr) {
        *newly_committed = 0;
    }
    if (size == 0 || !is_valid_protect(protect)) {
        return false;
    }
    if (addr > UINT64_MAX - size) {
        return false;
    }

    Reservation* res = find_reservation_locked(addr);
    if (!res || res->placeholder || res->shared) {
        return false;  // placeholders and shared-zone reservations are never committed
    }

    const uint64_t start = align_down(addr, kPageSize);
    uint64_t end = 0;
    if (!align_up_checked(addr + size, kPageSize, end)) {
        return false;
    }
    if (start < res->base || end > res->base + res->size) {
        return false;
    }

    const size_t first_page = static_cast<size_t>((start - res->base) / kPageSize);
    const size_t last_page = static_cast<size_t>((end - res->base) / kPageSize);
    auto run_ptr = [&](size_t page) { return translate(res->base + page * kPageSize); };

    const bool defer_noaccess = protect == PageProtect::NoAccess;

    // Back maximal runs of unbacked pages (when protect != NoAccess); on failure undo those runs
    // so bookkeeping never disagrees with backing. Commits with NoAccess stay deferred (0 OS
    // commit, 0 Wasm grow) until protect() or commit() makes them readable/writable.
    if (!defer_noaccess) {
        for (size_t i = first_page; i < last_page;) {
            if (res->get_page(i).is_backed()) {
                ++i;
                continue;
            }
            const size_t run_start = i;
            while (i < last_page && !res->get_page(i).is_backed()) {
                ++i;
            }
            const uint64_t run_bytes = static_cast<uint64_t>(i - run_start) * kPageSize;
            if (!backing::commit(run_ptr(run_start), run_bytes, protect)) {
                for (size_t p = first_page; p < run_start;) {
                    if (res->get_page(p).is_backed()) {
                        ++p;
                        continue;
                    }
                    const size_t rb_start = p;
                    while (p < run_start && !res->get_page(p).is_backed()) {
                        ++p;
                    }
                    backing::decommit(run_ptr(rb_start), static_cast<uint64_t>(p - rb_start) * kPageSize);
                }
                return false;
            }
            log_commit(run_ptr(run_start), run_bytes);
        }
    }

    // Already backed pages keep their data and take the new protection.
    for (size_t i = first_page; i < last_page;) {
        const PageMeta pm = res->get_page(i);
        if (!pm.is_backed() || pm.protect() == protect) {
            ++i;
            continue;
        }
        const size_t run_start = i;
        while (i < last_page) {
            const PageMeta cur = res->get_page(i);
            if (!cur.is_backed() || cur.protect() == protect) {
                break;
            }
            ++i;
        }
        backing::protect(run_ptr(run_start), static_cast<uint64_t>(i - run_start) * kPageSize,
                         protect);
    }

    uint64_t newly_committed_bytes = 0;
    uint64_t newly_deferred_noaccess = 0;
    uint64_t materialized_deferred_noaccess = 0;
    const bool check_reuse = !decommitted_chunks_.empty();
    uint64_t cached_key = ~uint64_t{0};
    DecommitChunk* cached_chunk = nullptr;
    for (size_t p = first_page; p < last_page; ++p) {
        const PageMeta prev = res->get_page(p);
        if (prev.state() != MemState::Commit) {
            newly_committed_bytes += kPageSize;
            if (check_reuse &&
                consume_reclaimed_page_locked(res->base + p * kPageSize, cached_key, cached_chunk)) {
                ++reclaimed_pages_reused_;
            }
            if (defer_noaccess) {
                newly_deferred_noaccess += kPageSize;
                res->set_page(p, PageMeta{MemState::Commit, PageProtect::NoAccess, true});
            } else {
                res->set_page(p, PageMeta{MemState::Commit, protect, false});
            }
        } else if (prev.is_deferred_noaccess()) {
            if (!defer_noaccess) {
                materialized_deferred_noaccess += kPageSize;
                res->set_page(p, PageMeta{MemState::Commit, protect, false});
            }
        } else {
            res->set_page(p, PageMeta{MemState::Commit, protect, false});
        }
    }
    committed_bytes_ += newly_committed_bytes;
    deferred_noaccess_bytes_ = deferred_noaccess_bytes_ + newly_deferred_noaccess - materialized_deferred_noaccess;
    if (committed_bytes_ > peak_committed_bytes_) {
        peak_committed_bytes_ = committed_bytes_;
    }
    if (newly_committed != nullptr) {
        *newly_committed = newly_committed_bytes;
    }
    return true;
}

bool VirtualMemoryArena::decommit_locked(uint64_t addr, uint64_t size) {
    Reservation* res = find_reservation_locked(addr);
    if (!res || res->shared) {
        return false;  // shared-zone pages are views: unmap_shared
    }

    uint64_t start = 0;
    uint64_t end = 0;
    if (size == 0) {
        if (addr != res->base) {
            return false;
        }
        start = res->base;
        end = res->base + res->size;
    } else {
        if (addr > UINT64_MAX - size) {
            return false;
        }
        start = align_down(addr, kPageSize);
        if (!align_up_checked(addr + size, kPageSize, end)) {
            return false;
        }
        if (start < res->base || end > res->base + res->size) {
            return false;
        }
    }

    if (res->page_chunks.empty()) {
        return true;  // nothing committed in this reservation
    }

    const size_t first_page = static_cast<size_t>((start - res->base) / kPageSize);
    const size_t last_page = static_cast<size_t>((end - res->base) / kPageSize);

    uint64_t freed_bytes = 0;
    uint64_t freed_deferred_noaccess = 0;
    uint64_t cached_key = ~uint64_t{0};
    DecommitChunk* cached_chunk = nullptr;
    size_t backed_run_start = last_page;
    auto flush_backed_run = [&](size_t run_end) {
        if (backed_run_start < run_end) {
            backing::decommit(translate(res->base + backed_run_start * kPageSize),
                              static_cast<uint64_t>(run_end - backed_run_start) * kPageSize);
            backed_run_start = last_page;
        }
    };

    for (size_t p = first_page; p < last_page;) {
        const size_t c = p / kMetaChunkPages;
        if (!res->page_chunks[c]) {
            flush_backed_run(p);
            p = std::min(last_page, (c + 1) * kMetaChunkPages);
            continue;
        }
        const PageMeta pm = res->get_page(p);
        if (pm.is_backed()) {
            if (backed_run_start == last_page) {
                backed_run_start = p;
            }
        } else {
            flush_backed_run(p);
        }
        if (pm.state() == MemState::Commit) {
            freed_bytes += kPageSize;
            if (pm.is_deferred_noaccess()) {
                freed_deferred_noaccess += kPageSize;
            }
            mark_decommitted_page_locked(res->base + p * kPageSize, cached_key, cached_chunk);
            res->set_page(p, PageMeta{});
        }
        ++p;
    }
    flush_backed_run(last_page);

    if (freed_bytes != 0) {
        decommitted_bytes_total_ += freed_bytes;
    }
    deferred_noaccess_bytes_ -= freed_deferred_noaccess;
    committed_bytes_ -= freed_bytes;
    return true;
}

bool VirtualMemoryArena::release_locked(uint64_t base_addr) {
    auto it = reservations_.find(base_addr);
    if (it == reservations_.end()) {
        return false;
    }
    const Reservation& res = it->second;
    uint64_t res_committed = 0;
    uint64_t res_deferred_noaccess = 0;
    if (!res.page_chunks.empty()) {
        uint64_t cached_key = ~uint64_t{0};
        DecommitChunk* cached_chunk = nullptr;
        if (res.shared) {
            // O36: views still mapped go away; step by actual mapped view size (64 KiB or 2 MiB).
            constexpr size_t kPagesPerGranule = static_cast<size_t>(kAllocationGranularity / kPageSize);
            for (size_t p = 0; p < res.page_count;) {
                const size_t c = p / kMetaChunkPages;
                if (!res.page_chunks[c]) {
                    p = std::min(res.page_count, (c + 1) * kMetaChunkPages);
                    continue;
                }
                if (res.get_page(p).state() == MemState::Commit) {
                    uint8_t* host = translate(res.base + p * kPageSize);
                    uint64_t view_bytes = backing::shared_view_size(host);
                    if (view_bytes < kAllocationGranularity || (view_bytes % kAllocationGranularity) != 0) {
                        view_bytes = kAllocationGranularity;
                    }
                    const size_t view_pages = std::min<size_t>(static_cast<size_t>(view_bytes / kPageSize),
                                                               res.page_count - p);
                    backing::unmap_shared_page(host, static_cast<uint64_t>(view_pages) * kPageSize);
                    for (size_t q = p; q < p + view_pages; ++q) {
                        if (res.get_page(q).state() == MemState::Commit) {
                            res_committed += kPageSize;
                        }
                    }
                    p += view_pages;
                } else {
                    p += kPagesPerGranule;
                }
            }
        } else {
            size_t backed_run_start = res.page_count;
            auto flush_backed_run = [&](size_t run_end) {
                if (backed_run_start < run_end) {
                    backing::decommit(translate(res.base + backed_run_start * kPageSize),
                                      static_cast<uint64_t>(run_end - backed_run_start) * kPageSize);
                    backed_run_start = res.page_count;
                }
            };
            for (size_t p = 0; p < res.page_count;) {
                const size_t c = p / kMetaChunkPages;
                if (!res.page_chunks[c]) {
                    flush_backed_run(p);
                    p = std::min(res.page_count, (c + 1) * kMetaChunkPages);
                    continue;
                }
                const PageMeta pm = res.get_page(p);
                if (pm.is_backed()) {
                    if (backed_run_start == res.page_count) {
                        backed_run_start = p;
                    }
                } else {
                    flush_backed_run(p);
                }
                if (pm.state() == MemState::Commit) {
                    res_committed += kPageSize;
                    if (pm.is_deferred_noaccess()) {
                        res_deferred_noaccess += kPageSize;
                    }
                    mark_decommitted_page_locked(res.base + p * kPageSize, cached_key, cached_chunk);
                }
                ++p;
            }
            flush_backed_run(res.page_count);
        }
    }
    if (res_committed != 0) {
        decommitted_bytes_total_ += res_committed;
    }
    reserved_bytes_ -= res.size;
    deferred_noaccess_bytes_ -= res_deferred_noaccess;
    committed_bytes_ -= res_committed;
    invalidate_lookup_cache_locked();
    occupied_prefix_end_ = std::min(occupied_prefix_end_, base_addr);
    reservations_.erase(it);
    return true;
}

void* create_shared_page(uint64_t size) {
    return backing::shared_pages_supported() ? backing::create_shared_page(size) : nullptr;
}

void release_shared_page(void* page) {
    backing::release_shared_page(page);
}

uint8_t* view_shared_page(void* page, uint64_t size) {
    return backing::view_shared_page(page, size);
}

void unview_shared_page(uint8_t* view, uint64_t size) {
    backing::unview_shared_page(view, size);
}

uint64_t VirtualMemoryArena::reserve_shared(uint64_t size) {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t gran_size = 0;
    if (shared_zone_size_ == 0 || size == 0 || !align_up_checked(size, kAllocationGranularity, gran_size)) {
        notify(*this, ArenaEvent::Reserve, 0, size, PageProtect::NoAccess, false);
        return 0;
    }
    // First fit in the zone.
    const uint64_t zone_end = shared_zone_base_ + shared_zone_size_;
    uint64_t candidate = shared_zone_base_;
    for (auto it = reservations_.lower_bound(shared_zone_base_); it != reservations_.end(); ++it) {
        if (candidate + gran_size <= it->second.base) {
            break;
        }
        candidate = std::max(candidate, it->second.base + it->second.granularity_size);
    }
    if (candidate > zone_end || gran_size > zone_end - candidate) {
        notify(*this, ArenaEvent::Reserve, 0, size, PageProtect::NoAccess, false);
        return 0;
    }
    Reservation res;
    res.base = candidate;
    res.size = gran_size;
    res.granularity_size = gran_size;
    res.allocation_protect = PageProtect::NoAccess;
    res.page_count = static_cast<size_t>(gran_size / kPageSize);
    res.shared = true;
    reservations_.emplace(candidate, std::move(res));
    reserved_bytes_ += gran_size;
    notify(*this, ArenaEvent::Reserve, candidate, size, PageProtect::NoAccess, true);
    return candidate;
}

// R40: the host calls (view placement, placeholder splits) run outside the arena lock, so slots of
// one shared reservation map and unmap in parallel. Callers serialize work on the same slot and
// keep the reservation alive meanwhile (XMem: its in-flight slots, os/xbox_scarlett.cpp).
bool VirtualMemoryArena::map_shared(uint64_t va, void* page, uint64_t size) {
    bool was_shown = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Reservation* res = find_reservation_locked(va);
        if (res == nullptr || !res->shared || page == nullptr || size == 0 || (va % kAllocationGranularity) != 0 ||
            (size % kAllocationGranularity) != 0 || va - res->base > res->size - size) {
            return false;
        }
        const size_t first = static_cast<size_t>((va - res->base) / kPageSize);
        was_shown = res->get_page(first).state() == MemState::Commit;
        if (was_shown) {
            // The pages stop reading as committed before the host view goes away: a reader holding
            // the arena lock (host_ptr_const_held) must never see Commit over a view that is being
            // unmapped below (outside the lock), or it faults the host.
            const size_t count = static_cast<size_t>(size / kPageSize);
            for (size_t p = first; p < first + count; ++p) {
                res->set_page(p, PageMeta{});
            }
            committed_bytes_ -= size;
            decommitted_bytes_total_ += size;
        }
    }
    if (was_shown) {
        backing::unmap_shared_page(translate(va), size);  // another page was shown here
    }
    const bool ok = backing::map_shared_page(translate(va), page, size);
    std::lock_guard<std::mutex> lock(mutex_);
    Reservation* res = find_reservation_locked(va);
    if (res == nullptr || !res->shared) {
        return false;  // released meanwhile (a caller's bug)
    }
    const size_t first = static_cast<size_t>((va - res->base) / kPageSize);
    const size_t count = static_cast<size_t>(size / kPageSize);
    const PageMeta meta = ok ? PageMeta{MemState::Commit, PageProtect::ReadWrite}
                             : PageMeta{};
    for (size_t p = first; p < first + count; ++p) {
        res->set_page(p, meta);
    }
    if (!ok) {
        return false;
    }
    committed_bytes_ += size;
    if (committed_bytes_ > peak_committed_bytes_) {
        peak_committed_bytes_ = committed_bytes_;
    }
    notify(*this, ArenaEvent::Commit, va, size, PageProtect::ReadWrite, true);
    return true;
}

bool VirtualMemoryArena::unmap_shared(uint64_t va, uint64_t size) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Reservation* res = find_reservation_locked(va);
        if (res == nullptr || !res->shared || size == 0 || va - res->base > res->size - size) {
            return false;
        }
        const size_t first = static_cast<size_t>((va - res->base) / kPageSize);
        if (res->get_page(first).state() != MemState::Commit) {
            return true;
        }
        // The pages stop reading as committed before the host view goes away (below, outside the
        // lock): a reader holding the arena lock must never see Commit over a vanishing view.
        const size_t count = static_cast<size_t>(size / kPageSize);
        for (size_t p = first; p < first + count; ++p) {
            res->set_page(p, PageMeta{});
        }
        committed_bytes_ -= size;
        decommitted_bytes_total_ += size;
        notify(*this, ArenaEvent::Decommit, va, size, PageProtect::NoAccess, true);
    }
    backing::unmap_shared_page(translate(va), size);
    return true;
}

bool VirtualMemoryArena::is_shared(uint64_t va) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const Reservation* res = find_reservation_locked(va);
    return res != nullptr && res->shared;
}

uint64_t VirtualMemoryArena::reserve(uint64_t hint_addr,
                                     uint64_t size,
                                     PageProtect allocation_protect) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t base = reserve_locked(hint_addr, size, allocation_protect);
    notify(*this, ArenaEvent::Reserve, base != 0 ? base : hint_addr, size, allocation_protect, base != 0);
    return base;
}

bool VirtualMemoryArena::commit(uint64_t addr, uint64_t size, PageProtect protect, uint64_t* newly_committed) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool ok = commit_locked(addr, size, protect, newly_committed);
    notify(*this, ArenaEvent::Commit, addr, size, protect, ok);
    return ok;
}

bool VirtualMemoryArena::decommit(uint64_t addr, uint64_t size) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool ok = decommit_locked(addr, size);
    notify(*this, ArenaEvent::Decommit, addr, size, PageProtect::NoAccess, ok);
    return ok;
}

bool VirtualMemoryArena::protect(uint64_t addr,
                                 uint64_t size,
                                 PageProtect new_protect,
                                 PageProtect* old_protect) {
    if (size == 0 || !is_valid_protect(new_protect)) {
        return false;
    }
    if (addr > UINT64_MAX - size) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    Reservation* res = find_reservation_locked(addr);
    if (!res) {
        return false;
    }

    const uint64_t start = align_down(addr, kPageSize);
    uint64_t end = 0;
    if (!align_up_checked(addr + size, kPageSize, end)) {
        return false;
    }
    if (start < res->base || end > res->base + res->size) {
        return false;
    }

    const size_t first_page = static_cast<size_t>((start - res->base) / kPageSize);
    const size_t last_page = static_cast<size_t>((end - res->base) / kPageSize);
    auto run_ptr = [&](size_t page) { return translate(res->base + page * kPageSize); };

    if (res->page_chunks.empty()) {
        return false;
    }
    for (size_t p = first_page; p < last_page; ++p) {
        if (res->get_page(p).state() != MemState::Commit) {
            return false;
        }
    }

    const bool stay_noaccess = new_protect == PageProtect::NoAccess;
    // Materialize deferred-NoAccess pages when transitioning to an accessible protection.
    if (!stay_noaccess) {
        for (size_t i = first_page; i < last_page;) {
            if (!res->get_page(i).is_deferred_noaccess()) {
                ++i;
                continue;
            }
            const size_t run_start = i;
            while (i < last_page && res->get_page(i).is_deferred_noaccess()) {
                ++i;
            }
            const uint64_t run_bytes = static_cast<uint64_t>(i - run_start) * kPageSize;
            if (!backing::commit(run_ptr(run_start), run_bytes, new_protect)) {
                for (size_t p = first_page; p < run_start;) {
                    if (!res->get_page(p).is_deferred_noaccess()) {
                        ++p;
                        continue;
                    }
                    const size_t rb_start = p;
                    while (p < run_start && res->get_page(p).is_deferred_noaccess()) {
                        ++p;
                    }
                    backing::decommit(run_ptr(rb_start), static_cast<uint64_t>(p - rb_start) * kPageSize);
                }
                return false;
            }
            log_commit(run_ptr(run_start), run_bytes);
        }
    }

    // Apply OS protection to already-backed runs.
    for (size_t i = first_page; i < last_page;) {
        if (!res->get_page(i).is_backed()) {
            ++i;
            continue;
        }
        const size_t run_start = i;
        while (i < last_page && res->get_page(i).is_backed()) {
            ++i;
        }
        if (!backing::protect(run_ptr(run_start), static_cast<uint64_t>(i - run_start) * kPageSize, new_protect)) {
            // Restore original protections on any already-updated backed runs before run_start.
            for (size_t p = first_page; p < run_start;) {
                const PageMeta orig = res->get_page(p);
                if (!orig.is_backed()) {
                    ++p;
                    continue;
                }
                const size_t rb_start = p;
                while (p < run_start) {
                    const PageMeta cur = res->get_page(p);
                    if (!cur.is_backed() || cur.protect() != orig.protect()) {
                        break;
                    }
                    ++p;
                }
                backing::protect(run_ptr(rb_start), static_cast<uint64_t>(p - rb_start) * kPageSize, orig.protect());
            }
            if (!stay_noaccess) {
                for (size_t p = first_page; p < last_page;) {
                    if (!res->get_page(p).is_deferred_noaccess()) {
                        ++p;
                        continue;
                    }
                    const size_t rb_start = p;
                    while (p < last_page && res->get_page(p).is_deferred_noaccess()) {
                        ++p;
                    }
                    backing::decommit(run_ptr(rb_start), static_cast<uint64_t>(p - rb_start) * kPageSize);
                }
            }
            return false;
        }
    }

    if (old_protect != nullptr) {
        *old_protect = res->get_page(first_page).protect();
    }
    uint64_t materialized_deferred = 0;
    for (size_t p = first_page; p < last_page; ++p) {
        const PageMeta prev = res->get_page(p);
        if (prev.is_deferred_noaccess()) {
            if (!stay_noaccess) {
                materialized_deferred += kPageSize;
                res->set_page(p, PageMeta{MemState::Commit, new_protect, false});
            }
        } else {
            res->set_page(p, PageMeta{MemState::Commit, new_protect, false});
        }
    }
    deferred_noaccess_bytes_ -= materialized_deferred;
    return true;
}

bool VirtualMemoryArena::release(uint64_t base_addr) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool ok = release_locked(base_addr);
    notify(*this, ArenaEvent::Release, base_addr, 0, PageProtect::NoAccess, ok);
    return ok;
}

uint64_t VirtualMemoryArena::virtual_alloc(uint64_t addr,
                                           uint64_t size,
                                           uint32_t alloc_type,
                                           PageProtect protect) {
    constexpr uint32_t kAllowed = kMemReserve | kMemCommit | kMemReservePlaceholder |
                                  kMemReplacePlaceholder | kMemReset | kMemResetUndo;
    if (size == 0 || alloc_type == 0 || (alloc_type & ~kAllowed) != 0) {
        return 0;
    }
    if (!is_valid_protect(protect)) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    if ((alloc_type & (kMemReset | kMemResetUndo)) != 0) {
        // MEM_RESET and MEM_RESET_UNDO cannot be combined with any other flag and require an
        // existing committed range; committed state and protection are preserved.
        if (alloc_type != kMemReset && alloc_type != kMemResetUndo) {
            return 0;
        }
        if (addr == 0 || addr > UINT64_MAX - size) {
            return 0;
        }
        Reservation* res = find_reservation_locked(addr);
        if (res == nullptr || res->placeholder || res->shared) {
            return 0;
        }
        const uint64_t start = align_down(addr, kPageSize);
        uint64_t end = 0;
        if (!align_up_checked(addr + size, kPageSize, end) || start < res->base ||
            end > res->base + res->size) {
            return 0;
        }
        const size_t first_page = static_cast<size_t>((start - res->base) / kPageSize);
        const size_t last_page = static_cast<size_t>((end - res->base) / kPageSize);
        if (res->page_chunks.empty()) {
            return 0;
        }
        for (size_t p = first_page; p < last_page; ++p) {
            if (res->get_page(p).state() != MemState::Commit) {
                return 0;
            }
        }
        bool ok = true;
        for (size_t i = first_page; i < last_page;) {
            if (!res->get_page(i).is_backed()) {
                ++i;
                continue;
            }
            const size_t run_start = i;
            while (i < last_page && res->get_page(i).is_backed()) {
                ++i;
            }
            uint8_t* ptr = translate(res->base + run_start * kPageSize);
            const uint64_t bytes = static_cast<uint64_t>(i - run_start) * kPageSize;
            ok = alloc_type == kMemReset ? backing::reset_pages(ptr, bytes)
                                         : backing::reset_undo_pages(ptr, bytes);
            if (!ok) {
                break;
            }
        }
        notify(*this, ArenaEvent::Reset, start, end - start, PageProtect::NoAccess, ok);
        return ok ? start : 0;
    }

    if ((alloc_type & kMemReservePlaceholder) != 0) {
        // A new placeholder: reserve only, no access, allocation-granularity aligned.
        if (alloc_type != (kMemReserve | kMemReservePlaceholder) || protect != PageProtect::NoAccess ||
            (addr % kAllocationGranularity) != 0 || (size % kAllocationGranularity) != 0) {
            return 0;
        }
        const uint64_t base = reserve_locked(addr, size, protect);
        notify(*this, ArenaEvent::Reserve, base != 0 ? base : addr, size, protect, base != 0);
        if (base != 0) {
            reservations_.at(base).placeholder = true;
        }
        return base;
    }
    if ((alloc_type & kMemReplacePlaceholder) != 0) {
        // Exactly one placeholder becomes a normal reservation (address space is unchanged).
        if ((alloc_type & kMemReserve) == 0 || addr == 0) {
            return 0;
        }
        auto it = reservations_.find(addr);
        if (it == reservations_.end() || !it->second.placeholder || it->second.size != size) {
            return 0;
        }
        Reservation& res = it->second;
        res.placeholder = false;
        res.replaced_placeholder = true;
        res.allocation_protect = protect;
        if ((alloc_type & kMemCommit) != 0) {
            const bool ok = commit_locked(addr, size, protect);
            notify(*this, ArenaEvent::Commit, addr, size, protect, ok);
            if (!ok) {
                res.placeholder = true;  // back to a placeholder: the call fails as a whole
                res.replaced_placeholder = false;
                res.allocation_protect = PageProtect::NoAccess;
                return 0;
            }
        }
        return addr;
    }

    const bool do_reserve = (alloc_type & kMemReserve) != 0 || addr == 0;
    const bool do_commit = (alloc_type & kMemCommit) != 0;

    if (do_reserve) {
        const uint64_t base = reserve_locked(addr, size, protect);
        notify(*this, ArenaEvent::Reserve, base != 0 ? base : addr, size, protect, base != 0);
        if (base == 0) {
            return 0;
        }
        if (do_commit) {
            const Reservation* res = find_reservation_locked(base);
            const bool ok = res != nullptr && commit_locked(base, res->size, protect);
            notify(*this, ArenaEvent::Commit, base, size, protect, ok);
            if (!ok) {
                release_locked(base);
                notify(*this, ArenaEvent::Release, base, 0, PageProtect::NoAccess, true);
                return 0;
            }
        }
        return base;
    }

    // Commit only on an existing reservation.
    const bool ok = commit_locked(addr, size, protect);
    notify(*this, ArenaEvent::Commit, addr, size, protect, ok);
    if (!ok) {
        return 0;
    }
    return align_down(addr, kPageSize);
}

bool VirtualMemoryArena::split_placeholder_locked(uint64_t addr, uint64_t size) {
    if (size == 0 || (addr % kAllocationGranularity) != 0 || (size % kAllocationGranularity) != 0 ||
        addr > UINT64_MAX - size) {
        return false;
    }
    Reservation* found = find_reservation_locked(addr);
    if (found == nullptr) {
        return false;
    }
    const uint64_t base = found->base;
    const uint64_t end = base + found->size;
    if (addr + size > end) {
        return false;
    }
    if (!found->placeholder) {
        // A reservation that replaced a placeholder goes back to being one (its whole range).
        if (!found->replaced_placeholder || addr != base || size != found->size) {
            return false;
        }
        decommit_locked(base, found->size);
        found->placeholder = true;
        found->replaced_placeholder = false;
        found->allocation_protect = PageProtect::NoAccess;
        invalidate_lookup_cache_locked();
        return true;
    }
    if (addr == base && size == found->size) {
        return true;  // already exactly this placeholder
    }
    // [base, addr) / [addr, addr + size) / [addr + size, end): each non-empty piece is a placeholder.
    invalidate_lookup_cache_locked();
    reservations_.erase(base);
    auto piece = [&](uint64_t from, uint64_t to) {
        if (from == to) {
            return;
        }
        Reservation r;
        r.base = from;
        r.size = to - from;
        r.granularity_size = to - from;
        r.allocation_protect = PageProtect::NoAccess;
        r.page_count = static_cast<size_t>((to - from) / kPageSize);
        r.placeholder = true;
        reservations_.emplace(from, std::move(r));
    };
    piece(base, addr);
    piece(addr, addr + size);
    piece(addr + size, end);
    return true;
}

bool VirtualMemoryArena::coalesce_placeholders_locked(uint64_t addr, uint64_t size) {
    if (size == 0 || addr > UINT64_MAX - size) {
        return false;
    }
    const uint64_t end = addr + size;
    // The placeholders starting at addr must tile [addr, end) exactly.
    uint64_t cursor = addr;
    std::vector<uint64_t> bases;
    while (cursor < end) {
        auto it = reservations_.find(cursor);
        if (it == reservations_.end() || !it->second.placeholder || it->second.size > end - cursor) {
            return false;
        }
        bases.push_back(cursor);
        cursor += it->second.size;
    }
    if (bases.size() < 2) {
        return bases.size() == 1;  // a single placeholder is already coalesced
    }
    invalidate_lookup_cache_locked();
    Reservation merged;
    merged.base = addr;
    merged.size = size;
    merged.granularity_size = size;
    merged.allocation_protect = PageProtect::NoAccess;
    merged.page_count = static_cast<size_t>(size / kPageSize);
    merged.placeholder = true;
    for (const uint64_t b : bases) {
        reservations_.erase(b);
    }
    reservations_.emplace(addr, std::move(merged));
    return true;
}

bool VirtualMemoryArena::virtual_free(uint64_t addr, uint64_t size, uint32_t free_type) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_type == (kMemRelease | kMemPreservePlaceholder)) {
        return split_placeholder_locked(addr, size);
    }
    if (free_type == (kMemRelease | kMemCoalescePlaceholders)) {
        return coalesce_placeholders_locked(addr, size);
    }
    if (free_type == kMemDecommit) {
        const Reservation* res = find_reservation_locked(addr);
        if (res != nullptr && res->placeholder) {
            return false;
        }
    }
    if (free_type == kMemRelease) {
        if (size != 0) {
            return false;
        }
        const bool ok = release_locked(addr);
        notify(*this, ArenaEvent::Release, addr, 0, PageProtect::NoAccess, ok);
        return ok;
    }
    if (free_type == kMemDecommit) {
        const bool ok = decommit_locked(addr, size);
        notify(*this, ArenaEvent::Decommit, addr, size, PageProtect::NoAccess, ok);
        return ok;
    }
    return false;
}

MemoryBasicInfo VirtualMemoryArena::query(uint64_t addr) const {
    const uint64_t page_addr = align_down(addr, kPageSize);

    std::lock_guard<std::mutex> lock(mutex_);
    const Reservation* res = find_reservation_locked(page_addr);
    if (res != nullptr) {
        const size_t idx = static_cast<size_t>((page_addr - res->base) / kPageSize);
        const PageMeta first = res->get_page(idx);
        size_t end_idx = idx + 1;
        if (res->page_chunks.empty()) {
            end_idx = res->page_count;
        } else {
            while (end_idx < res->page_count) {
                const size_t c = end_idx / kMetaChunkPages;
                if (!res->page_chunks[c]) {
                    if (first.state() != MemState::Reserve || first.protect() != PageProtect::NoAccess) {
                        break;
                    }
                    end_idx = std::min(res->page_count, (c + 1) * kMetaChunkPages);
                    continue;
                }
                const PageMeta cur = res->get_page(end_idx);
                if (cur.state() != first.state() || cur.protect() != first.protect()) {
                    break;
                }
                ++end_idx;
            }
        }
        MemoryBasicInfo info;
        info.base_address = page_addr;
        info.allocation_base = res->base;
        info.region_size = static_cast<uint64_t>(end_idx - idx) * kPageSize;
        info.state = first.state();
        info.protect = first.protect();
        info.allocation_protect = res->allocation_protect;
        return info;
    }

    MemoryBasicInfo free_info;
    free_info.base_address = page_addr;
    free_info.allocation_base = 0;
    free_info.state = MemState::Free;
    free_info.protect = PageProtect::NoAccess;
    free_info.allocation_protect = PageProtect::NoAccess;

    // A free region extends to the next reservation, or to the end of the guest address space.
    auto next_it = reservations_.upper_bound(page_addr);
    const uint64_t space_end = space_base_ + space_size_;
    if (next_it != reservations_.end()) {
        free_info.region_size = next_it->second.base - page_addr;
    } else if (page_addr < space_end) {
        free_info.region_size = space_end - page_addr;
    } else {
        free_info.region_size = 0;
    }
    return free_info;
}

VirtualMemoryArena::DiagnosticReads::DiagnosticReads() { ++t_diagnostic_reads; }
VirtualMemoryArena::DiagnosticReads::~DiagnosticReads() { --t_diagnostic_reads; }
bool VirtualMemoryArena::DiagnosticReads::active() { return t_diagnostic_reads > 0; }

bool VirtualMemoryArena::read(uint64_t addr, void* dst, size_t len) const {
    if (len == 0) {
        return true;
    }
    if (dst == nullptr) {
        return false;
    }
    std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
    if (DiagnosticReads::active()) [[unlikely]] {
        if (!try_lock_bounded(lock)) {
            return false;
        }
    } else {
        lock.lock();
    }
    if (!pages_allow_locked(addr, len, false)) {
        return false;
    }
    return backing::read_backing(translate(addr), dst, len, DiagnosticReads::active());
}

void VirtualMemoryArena::read_many(ReadRequest* requests, size_t count) const {
    if (count == 0) {
        return;
    }
    std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
    const bool diagnostic = DiagnosticReads::active();
    if (diagnostic) [[unlikely]] {
        if (!try_lock_bounded(lock)) {
            for (size_t i = 0; i < count; ++i) {
                requests[i].ok = requests[i].len == 0;
            }
            return;
        }
    } else {
        lock.lock();
    }
    for (size_t i = 0; i < count; ++i) {
        ReadRequest& r = requests[i];
        if (r.len == 0) {
            r.ok = true;
            continue;
        }
        r.ok = r.dst != nullptr && pages_allow_locked(r.addr, r.len, false) &&
               backing::read_backing(translate(r.addr), r.dst, r.len, diagnostic);
    }
}

bool VirtualMemoryArena::write(uint64_t addr, const void* src, size_t len) {
    if (len == 0) {
        return true;
    }
    if (src == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pages_allow_locked(addr, len, true)) {
        notify(*this, ArenaEvent::Write, addr, len, PageProtect::NoAccess, false);
        return false;
    }
    uint8_t* dst = translate(addr);
    if (!backing::materialize_for_write(dst, len)) {
        notify(*this, ArenaEvent::Write, addr, len, PageProtect::NoAccess, false);
        return false;
    }
    std::memcpy(dst, src, len);
    notify(*this, ArenaEvent::Write, addr, len, PageProtect::NoAccess, true);
    return true;
}

bool VirtualMemoryArena::fill_committed(uint64_t addr, const void* src, size_t len) {
    if (len == 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pages_allow_locked(addr, len, false)) {
        return false;
    }
    uint8_t* dst = translate(addr);
    if (src != nullptr) {
        if (!backing::materialize_for_write(dst, len)) {
            return false;
        }
        std::memcpy(dst, src, len);
    } else {
        backing::zero_backing(dst, len);
    }
    return true;
}

uint8_t* VirtualMemoryArena::host_ptr(uint64_t addr, size_t len) {
    std::lock_guard<std::mutex> lock(mutex_);
    return pages_allow_locked(addr, len, true) ? translate(addr) : nullptr;
}

const uint8_t* VirtualMemoryArena::host_ptr_const(uint64_t addr, size_t len) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pages_allow_locked(addr, len, false) ? translate(addr) : nullptr;
}

const uint8_t* VirtualMemoryArena::host_ptr_const_held(uint64_t addr, size_t len,
                                                       std::unique_lock<std::mutex>& hold) const {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!pages_allow_locked(addr, len, false)) {
        return nullptr;
    }
    hold = std::move(lock);
    return translate(addr);
}

uint64_t VirtualMemoryArena::reserved_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reserved_bytes_;
}

uint64_t VirtualMemoryArena::committed_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return committed_bytes_;
}

uint64_t VirtualMemoryArena::lazy_deferred_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t backing_deferred =
        backing_ != nullptr ? backing::lazy_deferred_bytes_in_range(backing_, backing_size_) : 0;
    return deferred_noaccess_bytes_ + backing_deferred;
}

uint64_t VirtualMemoryArena::host_committed_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t backing_deferred =
        backing_ != nullptr ? backing::lazy_deferred_bytes_in_range(backing_, backing_size_) : 0;
    const uint64_t deferred = deferred_noaccess_bytes_ + backing_deferred;
    return committed_bytes_ > deferred ? committed_bytes_ - deferred : 0;
}

uint64_t VirtualMemoryArena::peak_committed_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return peak_committed_bytes_;
}

uint64_t VirtualMemoryArena::decommitted_bytes_total() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return decommitted_bytes_total_;
}

uint64_t VirtualMemoryArena::reclaimed_pages_reused() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reclaimed_pages_reused_;
}

size_t VirtualMemoryArena::reservation_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reservations_.size();
}

void publish_guest_address_space(const VirtualMemoryArena& arena) {
    __playgta6_guest_base = arena.guest_base();
}

}  // namespace playgta6::os

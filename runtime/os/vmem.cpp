#include "os/vmem.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

#include "os/futex_wait.h"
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
std::atomic<uint64_t> g_next_arena_id{1};

constexpr uint32_t kRwWriterFlag = 0x80000000u;
constexpr uint32_t kRwReaderMask = 0x7FFFFFFFu;

thread_local int t_diagnostic_reads = 0;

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
std::atomic<uint64_t> g_commit_seq{0};  // number of runs ever logged

void log_commit(const uint8_t* p, uint64_t len) {
    std::lock_guard<std::mutex> lock(g_commit_log_mutex);
    const uint64_t seq = g_commit_seq.load(std::memory_order_relaxed);
    g_commit_log[static_cast<size_t>(seq % kCommitLogSize)] = {reinterpret_cast<uintptr_t>(p), len};
    g_commit_seq.store(seq + 1, std::memory_order_release);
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
    if (*commit_seq != g_commit_seq.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_commit_log_mutex);
        const uint64_t cur_seq = g_commit_seq.load(std::memory_order_relaxed);
        if (*commit_seq > cur_seq || cur_seq - *commit_seq > kCommitLogSize) {
            *commit_seq = cur_seq;
            return false;
        }
        for (uint64_t s = *commit_seq; s < cur_seq; ++s) {
            const CommitRecord& r = g_commit_log[static_cast<size_t>(s % kCommitLogSize)];
            const uintptr_t lo = std::max<uintptr_t>(r.start, start);
            const uintptr_t hi = std::min<uintptr_t>(r.start + static_cast<uintptr_t>(r.len), end);
            for (uintptr_t page = (lo - start) / kWrittenPageSize * kWrittenPageSize + start; lo < hi && page < hi;
                 page += kWrittenPageSize) {
                offsets->push_back(static_cast<uint64_t>(page - start));
            }
        }
        *commit_seq = cur_seq;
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
    if (cursor->commit_seq != g_commit_seq.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_commit_log_mutex);
        const uint64_t cur_seq = g_commit_seq.load(std::memory_order_relaxed);
        if (cursor->commit_seq > cur_seq || cur_seq - cursor->commit_seq > kCommitLogSize) {
            cursor->commit_seq = cur_seq;
            return;  // all unknown
        }
        for (uint64_t s = cursor->commit_seq; s < cur_seq; ++s) {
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
        cursor->commit_seq = cur_seq;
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
    thread_local std::vector<uint8_t> batched;
    batched.clear();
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
    thread_local std::vector<uint64_t> offsets;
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
    if (batched.capacity() > 16384) {
        std::vector<uint8_t>().swap(batched);
    }
    if (rest.capacity() > 4096) {
        std::vector<std::pair<uintptr_t, uintptr_t>>().swap(rest);
    }
    if (offsets.capacity() > 4096) {
        std::vector<uint64_t>().swap(offsets);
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

bool is_host_range_unmaterialized(const void* p, uint64_t len) {
    if (p == nullptr || len == 0) {
        return false;
    }
    return backing::is_range_unmaterialized(static_cast<const uint8_t*>(p), static_cast<size_t>(len));
}

void zero_host_range(void* p, uint64_t len) {
    if (p == nullptr || len == 0) {
        return;
    }
    backing::zero_backing(static_cast<uint8_t*>(p), static_cast<size_t>(len));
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
                                       uint64_t shared_zone)
    : arena_id_(g_next_arena_id.fetch_add(1, std::memory_order_relaxed)) {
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
            uint64_t aligned_host = 0;
            align_up_checked(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host)),
                             kAllocationGranularity, aligned_host);
            guest_base_ = aligned_host;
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

bool VirtualMemoryArena::presize_linear_memory() {
#if defined(__EMSCRIPTEN__)
    return backing::presize_pool();
#else
    return true;
#endif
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

struct VirtualMemoryArena::SharedLockGuard {
    const VirtualMemoryArena& arena;
    explicit SharedLockGuard(const VirtualMemoryArena& a) : arena(a) { arena.rw_lock_shared(); }
    ~SharedLockGuard() { arena.rw_unlock_shared(); }
    SharedLockGuard(const SharedLockGuard&) = delete;
    SharedLockGuard& operator=(const SharedLockGuard&) = delete;
};

struct VirtualMemoryArena::ExclusiveLockGuard {
    const VirtualMemoryArena& arena;
    std::lock_guard<std::mutex> mlock;
    explicit ExclusiveLockGuard(const VirtualMemoryArena& a) : arena(a), mlock(a.mutex_) {
        arena.rw_lock_exclusive();
    }
    ~ExclusiveLockGuard() { arena.rw_unlock_exclusive(); }
    ExclusiveLockGuard(const ExclusiveLockGuard&) = delete;
    ExclusiveLockGuard& operator=(const ExclusiveLockGuard&) = delete;
};

void VirtualMemoryArena::rw_lock_shared() const {
    uint32_t s = rw_state_.load(std::memory_order_relaxed);
    for (;;) {
        if ((s & kRwWriterFlag) != 0) {
            futex_wait(rw_state_, s);  // not std::atomic::wait: a sleep-poll in the browser (futex_wait.h)
            s = rw_state_.load(std::memory_order_relaxed);
            continue;
        }
        if (rw_state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
            return;
        }
    }
}

bool VirtualMemoryArena::rw_try_lock_shared_bounded() const {
    uint32_t s = rw_state_.load(std::memory_order_relaxed);
    if ((s & kRwWriterFlag) == 0 &&
        rw_state_.compare_exchange_strong(s, s + 1u, std::memory_order_acquire,
                                          std::memory_order_relaxed)) {
        return true;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    do {
        s = rw_state_.load(std::memory_order_relaxed);
        if ((s & kRwWriterFlag) == 0 &&
            rw_state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
            return true;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

void VirtualMemoryArena::rw_unlock_shared() const {
    const uint32_t prev = rw_state_.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev == (kRwWriterFlag | 1u)) {
        futex_wake_all(rw_state_);
    }
}

void VirtualMemoryArena::rw_lock_exclusive() const {
    // Caller already holds mutex_, so at most one writer enters at a time.
    uint32_t s = rw_state_.fetch_or(kRwWriterFlag, std::memory_order_acq_rel) | kRwWriterFlag;
    while ((s & kRwReaderMask) != 0) {
        futex_wait(rw_state_, s);
        s = rw_state_.load(std::memory_order_acquire);
    }
}

void VirtualMemoryArena::rw_unlock_exclusive() const {
    rw_state_.fetch_and(~kRwWriterFlag, std::memory_order_acq_rel);
    futex_wake_all(rw_state_);
}

bool VirtualMemoryArena::exclusive_pending_for_testing() const {
    return (rw_state_.load(std::memory_order_acquire) & kRwWriterFlag) != 0;
}

VirtualMemoryArena::ReadHold& VirtualMemoryArena::ReadHold::operator=(ReadHold&& other) noexcept {
    if (this != &other) {
        unlock();
        arena_ = std::exchange(other.arena_, nullptr);
    }
    return *this;
}

void VirtualMemoryArena::ReadHold::unlock() {
    if (arena_ != nullptr) {
        std::exchange(arena_, nullptr)->rw_unlock_shared();
    }
}

void VirtualMemoryArena::invalidate_lookup_cache_locked() const {
    topology_gen_.fetch_add(1, std::memory_order_relaxed);
}

void VirtualMemoryArena::insert_reservation_locked(std::unique_ptr<Reservation> res) {
    const uint64_t base = res->base;
    if (res_bases_.empty() || base > res_bases_.back()) {
        res_bases_.push_back(base);
        reservations_.push_back(std::move(res));
    } else {
        auto it = std::lower_bound(res_bases_.begin(), res_bases_.end(), base);
        const auto pos = it - res_bases_.begin();
        res_bases_.insert(it, base);
        reservations_.insert(reservations_.begin() + pos, std::move(res));
    }
    reservation_count_.store(reservations_.size(), std::memory_order_release);
}

size_t VirtualMemoryArena::find_exact_reservation_index_locked(uint64_t base) const {
    auto it = std::lower_bound(res_bases_.begin(), res_bases_.end(), base);
    if (it != res_bases_.end() && *it == base) {
        return static_cast<size_t>(it - res_bases_.begin());
    }
    return reservations_.size();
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
    struct ThreadLookupCache {
        uint64_t arena_id = 0;
        uint64_t gen = 0;
        const Reservation* last = nullptr;
        std::array<const Reservation*, kLookupCacheSize> slots{};
    };
    thread_local ThreadLookupCache t_cache;

    const uint64_t gen = topology_gen_.load(std::memory_order_relaxed);
    const size_t slot = static_cast<size_t>((addr >> 20) & (kLookupCacheSize - 1));
    if (t_cache.arena_id == arena_id_ && t_cache.gen == gen) {
        if (t_cache.last != nullptr && addr >= t_cache.last->base &&
            addr < t_cache.last->base + t_cache.last->size) {
            return t_cache.last;
        }
        const Reservation* cached = t_cache.slots[slot];
        if (cached != nullptr && addr >= cached->base && addr < cached->base + cached->size) {
            t_cache.last = cached;
            return cached;
        }
    } else {
        t_cache.arena_id = arena_id_;
        t_cache.gen = gen;
        t_cache.last = nullptr;
        t_cache.slots.fill(nullptr);
    }

    auto it = std::upper_bound(res_bases_.begin(), res_bases_.end(), addr);
    if (it == res_bases_.begin()) {
        return nullptr;
    }
    const size_t idx = static_cast<size_t>((it - res_bases_.begin()) - 1);
    const Reservation* res = reservations_[idx].get();
    if (addr >= res->base && addr < res->base + res->size) {
        t_cache.slots[slot] = res;
        t_cache.last = res;
        return res;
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
        if (res == nullptr || res->page_chunks.empty()) {
            return false;
        }
        const uint64_t res_end = res->base + res->size;
        const uint64_t stop = std::min(end, res_end);
        size_t p = static_cast<size_t>((cursor - res->base) / kPageSize);
        const size_t last_page = static_cast<size_t>((stop - 1u - res->base) / kPageSize);
        while (p <= last_page) {
            const size_t c = p / kMetaChunkPages;
            const PageMetaChunk* chunk = res->page_chunks[c].get();
            if (chunk == nullptr) {
                return false;
            }
            const size_t chunk_end = std::min(last_page, (c + 1) * kMetaChunkPages - 1);
            const uint16_t ok_count = need_write ? chunk->writable_count : chunk->readable_count;
            if (ok_count == kMetaChunkPages) {
                p = chunk_end + 1;
                continue;
            }
            if (ok_count == 0) {
                return false;
            }
            const size_t off_end = chunk_end - c * kMetaChunkPages;
            const PageMeta* pages = chunk->pages.data();
            for (size_t off = p - c * kMetaChunkPages; off <= off_end; ++off) {
                const PageMeta page = pages[off];
                if (page.state_raw == 0 ||
                    !(need_write ? is_writable(page.protect()) : is_readable(page.protect()))) {
                    return false;
                }
            }
            p = chunk_end + 1;
        }
        cursor = stop;
    }
    return true;
}

bool VirtualMemoryArena::range_overlaps_locked(uint64_t start, uint64_t end) const {
    if (res_bases_.empty()) {
        return false;
    }
    const Reservation& last = *reservations_.back();
    if (start >= last.base + last.granularity_size) {
        return false;
    }
    auto it = std::lower_bound(res_bases_.begin(), res_bases_.end(), start);
    const size_t idx = static_cast<size_t>(it - res_bases_.begin());
    if (idx < res_bases_.size() && res_bases_[idx] < end) {
        return true;
    }
    if (idx > 0) {
        const Reservation& prev = *reservations_[idx - 1];
        if (prev.base + prev.granularity_size > start) {
            return true;
        }
    }
    return false;
}

uint64_t VirtualMemoryArena::find_free_va_locked(uint64_t granularity_size) {
    const uint64_t space_end = shared_zone_size_ != 0 ? shared_zone_base_ : space_base_ + space_size_;
    uint64_t candidate = occupied_prefix_end_;
    if (!res_bases_.empty()) {
        const Reservation& back = *reservations_.back();
        const uint64_t back_end = back.base + back.granularity_size;
        if (back_end <= candidate) {
            if (candidate > space_end || granularity_size > space_end - candidate) {
                return 0;
            }
            return candidate;
        }
        // Hinted inserts and placeholder coalesces may cover the cached boundary.
        auto it = std::upper_bound(res_bases_.begin(), res_bases_.end(), candidate);
        size_t idx = static_cast<size_t>(it - res_bases_.begin());
        if (idx > 0) {
            --idx;
        }
        for (; idx < reservations_.size(); ++idx) {
            const Reservation& res = *reservations_[idx];
            const uint64_t res_end = res.base + res.granularity_size;
            if (res_end <= candidate) {
                continue;
            }
            // Learn only contiguous occupied prefixes, never skip a hole that a smaller
            // future request could use. Do this lazily so hinted reservations pay no search.
            if (res.base <= occupied_prefix_end_) {
                occupied_prefix_end_ = res_end;
            }
            if (candidate <= UINT64_MAX - granularity_size &&
                candidate + granularity_size <= res.base) {
                break;
            }
            if (res_end > candidate) {
                candidate = res_end;
            }
        }
    }
    if (candidate > space_end || granularity_size > space_end - candidate) {
        return 0;  // address space exhausted
    }
    return candidate;
}

uint64_t VirtualMemoryArena::find_free_va_top_down_locked(uint64_t granularity_size) const {
    const uint64_t space_end = shared_zone_size_ != 0 ? shared_zone_base_ : space_base_ + space_size_;
    if (granularity_size == 0 || space_end < space_base_ || granularity_size > space_end - space_base_) {
        return 0;
    }
    uint64_t gap_end = space_end;
    size_t idx = reservations_.size();
    if (shared_zone_size_ != 0) {
        auto it = std::lower_bound(res_bases_.begin(), res_bases_.end(), space_end);
        idx = static_cast<size_t>(it - res_bases_.begin());
    }
    while (idx > 0) {
        --idx;
        const Reservation& res = *reservations_[idx];
        const uint64_t res_end = res.base + res.granularity_size;
        if (res_end < gap_end && gap_end - res_end >= granularity_size) {
            return gap_end - granularity_size;
        }
        if (res.base < gap_end) {
            gap_end = res.base;
        }
    }
    if (gap_end >= space_base_ && gap_end - space_base_ >= granularity_size) {
        return gap_end - granularity_size;
    }
    return 0;  // address space exhausted
}

uint64_t VirtualMemoryArena::reserve_locked(uint64_t hint_addr,
                                            uint64_t size,
                                            PageProtect allocation_protect,
                                            bool placeholder,
                                            bool top_down) {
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
        base = top_down ? find_free_va_top_down_locked(gran_size) : find_free_va_locked(gran_size);
        if (base == 0) {
            return 0;
        }
    }

    const size_t page_count = static_cast<size_t>(res_size / kPageSize);
    auto res = std::make_unique<Reservation>();
    res->base = base;
    res->size = res_size;
    res->granularity_size = gran_size;
    res->allocation_protect = allocation_protect;
    res->page_count = page_count;
    res->placeholder = placeholder;

    insert_reservation_locked(std::move(res));
    if (base <= occupied_prefix_end_ && base + gran_size > occupied_prefix_end_) {
        occupied_prefix_end_ = base + gran_size;
    }
    reserved_bytes_.store(reserved_bytes_.load(std::memory_order_relaxed) + res_size,
                          std::memory_order_release);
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
                reclaimed_pages_reused_.store(
                    reclaimed_pages_reused_.load(std::memory_order_relaxed) + 1,
                    std::memory_order_release);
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
    const uint64_t new_committed =
        committed_bytes_.load(std::memory_order_relaxed) + newly_committed_bytes;
    committed_bytes_.store(new_committed, std::memory_order_release);
    const uint64_t new_deferred =
        deferred_noaccess_bytes_.load(std::memory_order_relaxed) + newly_deferred_noaccess -
        materialized_deferred_noaccess;
    deferred_noaccess_bytes_.store(new_deferred, std::memory_order_release);
    if (new_committed > peak_committed_bytes_.load(std::memory_order_relaxed)) {
        peak_committed_bytes_.store(new_committed, std::memory_order_release);
    }
    if (newly_committed != nullptr) {
        *newly_committed = newly_committed_bytes;
    }
    return true;
}

bool VirtualMemoryArena::decommit_locked(uint64_t addr, uint64_t size, uint64_t* newly_decommitted) {
    if (newly_decommitted != nullptr) {
        *newly_decommitted = 0;
    }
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
        decommitted_bytes_total_.store(
            decommitted_bytes_total_.load(std::memory_order_relaxed) + freed_bytes,
            std::memory_order_release);
    }
    deferred_noaccess_bytes_.store(
        deferred_noaccess_bytes_.load(std::memory_order_relaxed) - freed_deferred_noaccess,
        std::memory_order_release);
    committed_bytes_.store(
        committed_bytes_.load(std::memory_order_relaxed) - freed_bytes,
        std::memory_order_release);
    if (newly_decommitted != nullptr) {
        *newly_decommitted = freed_bytes;
    }
    return true;
}

bool VirtualMemoryArena::release_locked(uint64_t base_addr) {
    const size_t idx = find_exact_reservation_index_locked(base_addr);
    if (idx == reservations_.size()) {
        return false;
    }
    const Reservation& res = *reservations_[idx];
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
        decommitted_bytes_total_.store(
            decommitted_bytes_total_.load(std::memory_order_relaxed) + res_committed,
            std::memory_order_release);
    }
    reserved_bytes_.store(reserved_bytes_.load(std::memory_order_relaxed) - res.size,
                          std::memory_order_release);
    deferred_noaccess_bytes_.store(
        deferred_noaccess_bytes_.load(std::memory_order_relaxed) - res_deferred_noaccess,
        std::memory_order_release);
    committed_bytes_.store(committed_bytes_.load(std::memory_order_relaxed) - res_committed,
                           std::memory_order_release);
    invalidate_lookup_cache_locked();
    occupied_prefix_end_ = std::min(occupied_prefix_end_, base_addr);
    res_bases_.erase(res_bases_.begin() + static_cast<ptrdiff_t>(idx));
    reservations_.erase(reservations_.begin() + static_cast<ptrdiff_t>(idx));
    reservation_count_.store(reservations_.size(), std::memory_order_release);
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
    ExclusiveLockGuard lock(*this);
    uint64_t gran_size = 0;
    if (shared_zone_size_ == 0 || size == 0 || !align_up_checked(size, kAllocationGranularity, gran_size)) {
        notify(*this, ArenaEvent::Reserve, 0, size, PageProtect::NoAccess, false);
        return 0;
    }
    // First fit in the zone.
    const uint64_t zone_end = shared_zone_base_ + shared_zone_size_;
    uint64_t candidate = shared_zone_base_;
    auto it = std::lower_bound(res_bases_.begin(), res_bases_.end(), shared_zone_base_);
    for (size_t idx = static_cast<size_t>(it - res_bases_.begin()); idx < reservations_.size(); ++idx) {
        const Reservation& cur = *reservations_[idx];
        if (candidate + gran_size <= cur.base) {
            break;
        }
        candidate = std::max(candidate, cur.base + cur.granularity_size);
    }
    if (candidate > zone_end || gran_size > zone_end - candidate) {
        notify(*this, ArenaEvent::Reserve, 0, size, PageProtect::NoAccess, false);
        return 0;
    }
    auto res = std::make_unique<Reservation>();
    res->base = candidate;
    res->size = gran_size;
    res->granularity_size = gran_size;
    res->allocation_protect = PageProtect::NoAccess;
    res->page_count = static_cast<size_t>(gran_size / kPageSize);
    res->shared = true;
    insert_reservation_locked(std::move(res));
    reserved_bytes_.store(reserved_bytes_.load(std::memory_order_relaxed) + gran_size,
                          std::memory_order_release);
    notify(*this, ArenaEvent::Reserve, candidate, size, PageProtect::NoAccess, true);
    return candidate;
}

// R40: the host calls (view placement, placeholder splits) run outside the arena lock, so slots of
// one shared reservation map and unmap in parallel. Callers serialize work on the same slot and
// keep the reservation alive meanwhile (XMem: its in-flight slots, os/xbox_scarlett.cpp).
bool VirtualMemoryArena::map_shared(uint64_t va, void* page, uint64_t size) {
    bool was_shown = false;
    {
        ExclusiveLockGuard lock(*this);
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
            committed_bytes_.store(committed_bytes_.load(std::memory_order_relaxed) - size,
                                   std::memory_order_release);
            decommitted_bytes_total_.store(
                decommitted_bytes_total_.load(std::memory_order_relaxed) + size,
                std::memory_order_release);
        }
    }
    if (was_shown) {
        backing::unmap_shared_page(translate(va), size);  // another page was shown here
    }
    const bool ok = backing::map_shared_page(translate(va), page, size);
    ExclusiveLockGuard lock(*this);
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
    const uint64_t new_committed = committed_bytes_.load(std::memory_order_relaxed) + size;
    committed_bytes_.store(new_committed, std::memory_order_release);
    if (new_committed > peak_committed_bytes_.load(std::memory_order_relaxed)) {
        peak_committed_bytes_.store(new_committed, std::memory_order_release);
    }
    notify(*this, ArenaEvent::Commit, va, size, PageProtect::ReadWrite, true);
    return true;
}

bool VirtualMemoryArena::unmap_shared(uint64_t va, uint64_t size) {
    {
        ExclusiveLockGuard lock(*this);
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
        committed_bytes_.store(committed_bytes_.load(std::memory_order_relaxed) - size,
                               std::memory_order_release);
        decommitted_bytes_total_.store(
            decommitted_bytes_total_.load(std::memory_order_relaxed) + size,
            std::memory_order_release);
        notify(*this, ArenaEvent::Decommit, va, size, PageProtect::NoAccess, true);
    }
    backing::unmap_shared_page(translate(va), size);
    return true;
}

bool VirtualMemoryArena::is_shared(uint64_t va) const {
    SharedLockGuard lock(*this);
    const Reservation* res = find_reservation_locked(va);
    return res != nullptr && res->shared;
}

uint64_t VirtualMemoryArena::reserve(uint64_t hint_addr,
                                     uint64_t size,
                                     PageProtect allocation_protect,
                                     bool top_down) {
    ExclusiveLockGuard lock(*this);
    const uint64_t base = reserve_locked(hint_addr, size, allocation_protect, /*placeholder=*/false, top_down);
    notify(*this, ArenaEvent::Reserve, base != 0 ? base : hint_addr, size, allocation_protect, base != 0);
    return base;
}

void VirtualMemoryArena::set_top_down_uncommitted(bool enabled, uint64_t min_size) {
    top_down_uncommitted_min_size_.store(min_size, std::memory_order_release);
    top_down_uncommitted_.store(enabled, std::memory_order_release);
}

bool VirtualMemoryArena::top_down_uncommitted() const {
    return top_down_uncommitted_.load(std::memory_order_acquire);
}

uint64_t VirtualMemoryArena::top_down_uncommitted_min_size() const {
    return top_down_uncommitted_min_size_.load(std::memory_order_acquire);
}

bool VirtualMemoryArena::commit(uint64_t addr, uint64_t size, PageProtect protect, uint64_t* newly_committed) {
    ExclusiveLockGuard lock(*this);
    const bool ok = commit_locked(addr, size, protect, newly_committed);
    notify(*this, ArenaEvent::Commit, addr, size, protect, ok);
    return ok;
}

bool VirtualMemoryArena::decommit(uint64_t addr, uint64_t size, uint64_t* newly_decommitted) {
    ExclusiveLockGuard lock(*this);
    const bool ok = decommit_locked(addr, size, newly_decommitted);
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

    ExclusiveLockGuard lock(*this);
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
    deferred_noaccess_bytes_.store(
        deferred_noaccess_bytes_.load(std::memory_order_relaxed) - materialized_deferred,
        std::memory_order_release);
    return true;
}

bool VirtualMemoryArena::release(uint64_t base_addr) {
    ExclusiveLockGuard lock(*this);
    const bool ok = release_locked(base_addr);
    notify(*this, ArenaEvent::Release, base_addr, 0, PageProtect::NoAccess, ok);
    return ok;
}

uint64_t VirtualMemoryArena::virtual_alloc(uint64_t addr,
                                           uint64_t size,
                                           uint32_t alloc_type,
                                           PageProtect protect) {
    constexpr uint32_t kAllowed = kMemReserve | kMemCommit | kMemReservePlaceholder |
                                  kMemReplacePlaceholder | kMemReset | kMemResetUndo | kMemTopDown;
    const bool want_top_down = (alloc_type & kMemTopDown) != 0;
    const uint32_t effective_type = alloc_type & ~kMemTopDown;
    if (size == 0 || effective_type == 0 || (alloc_type & ~kAllowed) != 0) {
        return 0;
    }
    if (!is_valid_protect(protect)) {
        return 0;
    }

    ExclusiveLockGuard lock(*this);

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

    const bool auto_top_down =
        top_down_uncommitted_.load(std::memory_order_acquire) &&
        size >= top_down_uncommitted_min_size_.load(std::memory_order_acquire);

    if ((effective_type & kMemReservePlaceholder) != 0) {
        // A new placeholder: reserve only, no access, allocation-granularity aligned.
        if (effective_type != (kMemReserve | kMemReservePlaceholder) || protect != PageProtect::NoAccess ||
            (addr % kAllocationGranularity) != 0 || (size % kAllocationGranularity) != 0) {
            return 0;
        }
        const bool top_down = want_top_down || auto_top_down;
        const uint64_t base = reserve_locked(addr, size, protect, /*placeholder=*/true, top_down);
        notify(*this, ArenaEvent::Reserve, base != 0 ? base : addr, size, protect, base != 0);
        return base;
    }
    if ((effective_type & kMemReplacePlaceholder) != 0) {
        // Exactly one placeholder becomes a normal reservation (address space is unchanged).
        if ((effective_type & kMemReserve) == 0 || addr == 0) {
            return 0;
        }
        const size_t idx = find_exact_reservation_index_locked(addr);
        if (idx == reservations_.size() || !reservations_[idx]->placeholder || reservations_[idx]->size != size) {
            return 0;
        }
        Reservation& res = *reservations_[idx];
        res.placeholder = false;
        res.replaced_placeholder = true;
        res.allocation_protect = protect;
        if ((effective_type & kMemCommit) != 0) {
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

    const bool do_reserve = (effective_type & kMemReserve) != 0 || addr == 0;
    const bool do_commit = (effective_type & kMemCommit) != 0;

    if (do_reserve) {
        const bool top_down = want_top_down || (!do_commit && auto_top_down);
        const uint64_t base = reserve_locked(addr, size, protect, /*placeholder=*/false, top_down);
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
    const size_t idx = find_exact_reservation_index_locked(base);
    if (idx == reservations_.size()) {
        return false;
    }
    invalidate_lookup_cache_locked();
    res_bases_.erase(res_bases_.begin() + static_cast<ptrdiff_t>(idx));
    reservations_.erase(reservations_.begin() + static_cast<ptrdiff_t>(idx));
    size_t insert_at = idx;
    auto piece = [&](uint64_t from, uint64_t to) {
        if (from == to) {
            return;
        }
        auto r = std::make_unique<Reservation>();
        r->base = from;
        r->size = to - from;
        r->granularity_size = to - from;
        r->allocation_protect = PageProtect::NoAccess;
        r->page_count = static_cast<size_t>((to - from) / kPageSize);
        r->placeholder = true;
        res_bases_.insert(res_bases_.begin() + static_cast<ptrdiff_t>(insert_at), from);
        reservations_.insert(reservations_.begin() + static_cast<ptrdiff_t>(insert_at), std::move(r));
        ++insert_at;
    };
    piece(base, addr);
    piece(addr, addr + size);
    piece(addr + size, end);
    reservation_count_.store(reservations_.size(), std::memory_order_release);
    return true;
}

bool VirtualMemoryArena::coalesce_placeholders_locked(uint64_t addr, uint64_t size) {
    if (size == 0 || addr > UINT64_MAX - size) {
        return false;
    }
    const uint64_t end = addr + size;
    // The placeholders starting at addr must tile [addr, end) exactly.
    const size_t first_idx = find_exact_reservation_index_locked(addr);
    if (first_idx == reservations_.size()) {
        return false;
    }
    uint64_t cursor = addr;
    size_t idx = first_idx;
    while (cursor < end) {
        if (idx >= reservations_.size() || res_bases_[idx] != cursor ||
            !reservations_[idx]->placeholder || reservations_[idx]->size > end - cursor) {
            return false;
        }
        cursor += reservations_[idx]->size;
        ++idx;
    }
    const size_t count = idx - first_idx;
    if (count < 2) {
        return count == 1;  // a single placeholder is already coalesced
    }
    invalidate_lookup_cache_locked();
    auto merged = std::make_unique<Reservation>();
    merged->base = addr;
    merged->size = size;
    merged->granularity_size = size;
    merged->allocation_protect = PageProtect::NoAccess;
    merged->page_count = static_cast<size_t>(size / kPageSize);
    merged->placeholder = true;
    res_bases_.erase(res_bases_.begin() + static_cast<ptrdiff_t>(first_idx + 1),
                     res_bases_.begin() + static_cast<ptrdiff_t>(idx));
    reservations_[first_idx] = std::move(merged);
    reservations_.erase(reservations_.begin() + static_cast<ptrdiff_t>(first_idx + 1),
                        reservations_.begin() + static_cast<ptrdiff_t>(idx));
    reservation_count_.store(reservations_.size(), std::memory_order_release);
    return true;
}

bool VirtualMemoryArena::virtual_free(uint64_t addr, uint64_t size, uint32_t free_type) {
    ExclusiveLockGuard lock(*this);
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

    SharedLockGuard lock(*this);
    const Reservation* res = find_reservation_locked(page_addr);
    if (res != nullptr) {
        const size_t idx = static_cast<size_t>((page_addr - res->base) / kPageSize);
        const PageMeta first = res->get_page(idx);
        const MemState first_state = first.state();
        const PageProtect first_protect = first.protect();
        size_t end_idx = idx + 1;
        if (res->page_chunks.empty()) {
            end_idx = res->page_count;
        } else {
            while (end_idx < res->page_count) {
                const size_t c = end_idx / kMetaChunkPages;
                const PageMetaChunk* chunk = res->page_chunks[c].get();
                const size_t chunk_limit = std::min(res->page_count, (c + 1) * kMetaChunkPages);
                if (chunk == nullptr) {
                    if (first_state != MemState::Reserve || first_protect != PageProtect::NoAccess) {
                        break;
                    }
                    end_idx = chunk_limit;
                    continue;
                }
                const PageMeta* pages = chunk->pages.data();
                const size_t base_off = c * kMetaChunkPages;
                bool matched_all = true;
                for (; end_idx < chunk_limit; ++end_idx) {
                    const PageMeta cur = pages[end_idx - base_off];
                    if (cur.state() != first_state || cur.protect() != first_protect) {
                        matched_all = false;
                        break;
                    }
                }
                if (!matched_all) {
                    break;
                }
            }
        }
        MemoryBasicInfo info;
        info.base_address = page_addr;
        info.allocation_base = res->base;
        info.region_size = static_cast<uint64_t>(end_idx - idx) * kPageSize;
        info.state = first_state;
        info.protect = first_protect;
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
    auto next_it = std::upper_bound(res_bases_.begin(), res_bases_.end(), page_addr);
    const uint64_t space_end = space_base_ + space_size_;
    if (next_it != res_bases_.end()) {
        free_info.region_size = *next_it - page_addr;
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
    const bool diagnostic = DiagnosticReads::active();
    if (diagnostic) [[unlikely]] {
        if (!rw_try_lock_shared_bounded()) {
            return false;
        }
    } else {
        rw_lock_shared();
    }
    const bool allowed = pages_allow_locked(addr, len, false);
    const bool ok = allowed && backing::read_backing(translate(addr), dst, len, diagnostic);
    rw_unlock_shared();
    return ok;
}

void VirtualMemoryArena::read_many(ReadRequest* requests, size_t count) const {
    if (count == 0) {
        return;
    }
    const bool diagnostic = DiagnosticReads::active();
    if (diagnostic) [[unlikely]] {
        if (!rw_try_lock_shared_bounded()) {
            for (size_t i = 0; i < count; ++i) {
                requests[i].ok = requests[i].len == 0;
            }
            return;
        }
    } else {
        rw_lock_shared();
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
    rw_unlock_shared();
}

bool VirtualMemoryArena::write(uint64_t addr, const void* src, size_t len) {
    if (len == 0) {
        return true;
    }
    if (src == nullptr) {
        return false;
    }
    // Exclusive lock preserves whole-write atomicity against concurrent read() and
    // host_ptr_const_held() / GuestRangeView readers as well as serialized ArenaObserver callbacks.
    ExclusiveLockGuard lock(*this);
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
    ExclusiveLockGuard lock(*this);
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
    SharedLockGuard lock(*this);
    return pages_allow_locked(addr, len, true) ? translate(addr) : nullptr;
}

const uint8_t* VirtualMemoryArena::host_ptr_const(uint64_t addr, size_t len) const {
    SharedLockGuard lock(*this);
    return pages_allow_locked(addr, len, false) ? translate(addr) : nullptr;
}

const uint8_t* VirtualMemoryArena::host_ptr_const_held(uint64_t addr, size_t len,
                                                       ReadHold& hold) const {
    hold.unlock();
    rw_lock_shared();
    ReadHold lock(*this);
    if (!pages_allow_locked(addr, len, false)) {
        return nullptr;
    }
    hold = std::move(lock);
    return translate(addr);
}

uint64_t VirtualMemoryArena::reserved_bytes() const {
    return reserved_bytes_.load(std::memory_order_acquire);
}

uint64_t VirtualMemoryArena::committed_bytes() const {
    return committed_bytes_.load(std::memory_order_acquire);
}

uint64_t VirtualMemoryArena::lazy_deferred_bytes() const {
    SharedLockGuard lock(*this);
    const uint64_t backing_deferred =
        backing_ != nullptr ? backing::lazy_deferred_bytes_in_range(backing_, backing_size_) : 0;
    return deferred_noaccess_bytes_.load(std::memory_order_relaxed) + backing_deferred;
}

uint64_t VirtualMemoryArena::lazy_deferred_bytes_in_range(uint64_t addr, uint64_t size) const {
    if (size == 0 || !valid() || addr > UINT64_MAX - size) {
        return 0;
    }
    const uint64_t space_end = space_base_ + space_size_;
    const uint64_t raw_lo = std::max(addr, space_base_);
    const uint64_t raw_hi = std::min(addr + size, space_end);
    if (raw_lo >= raw_hi) {
        return 0;
    }
    const uint64_t range_lo = align_down(raw_lo, kPageSize);
    uint64_t range_hi = 0;
    if (!align_up_checked(raw_hi, kPageSize, range_hi) || range_hi > space_end) {
        range_hi = space_end;
    }
    SharedLockGuard lock(*this);
    uint64_t deferred_noaccess = 0;
    if (deferred_noaccess_bytes_.load(std::memory_order_relaxed) != 0 && !res_bases_.empty()) {
        auto it = std::upper_bound(res_bases_.begin(), res_bases_.end(), range_lo);
        size_t idx = static_cast<size_t>(it - res_bases_.begin());
        if (idx > 0) {
            --idx;
        }
        for (; idx < reservations_.size(); ++idx) {
            const Reservation& res = *reservations_[idx];
            if (res.base >= range_hi) {
                break;
            }
            const uint64_t res_end = res.base + res.size;
            if (res_end <= range_lo || res.shared || res.page_chunks.empty()) {
                continue;
            }
            const uint64_t ov_lo = std::max(range_lo, res.base);
            const uint64_t ov_hi = std::min(range_hi, res_end);
            const size_t first_page = static_cast<size_t>((ov_lo - res.base) / kPageSize);
            const size_t last_page = static_cast<size_t>((ov_hi - res.base) / kPageSize);
            for (size_t p = first_page; p < last_page;) {
                const size_t c = p / kMetaChunkPages;
                const PageMetaChunk* chunk = res.page_chunks[c].get();
                if (chunk == nullptr) {
                    p = std::min(last_page, (c + 1) * kMetaChunkPages);
                    continue;
                }
                const size_t chunk_end = std::min(last_page, (c + 1) * kMetaChunkPages);
                const size_t base_off = c * kMetaChunkPages;
                const PageMeta* pages = chunk->pages.data();
                for (; p < chunk_end; ++p) {
                    if (pages[p - base_off].is_deferred_noaccess()) {
                        deferred_noaccess += kPageSize;
                    }
                }
            }
        }
    }
    const uint64_t backing_deferred =
        backing_ != nullptr ? backing::lazy_deferred_bytes_in_range(translate(range_lo), range_hi - range_lo) : 0;
    return deferred_noaccess + backing_deferred;
}

uint64_t VirtualMemoryArena::host_committed_bytes() const {
    SharedLockGuard lock(*this);
    const uint64_t backing_deferred =
        backing_ != nullptr ? backing::lazy_deferred_bytes_in_range(backing_, backing_size_) : 0;
    const uint64_t deferred =
        deferred_noaccess_bytes_.load(std::memory_order_relaxed) + backing_deferred;
    const uint64_t committed = committed_bytes_.load(std::memory_order_relaxed);
    return committed > deferred ? committed - deferred : 0;
}

uint64_t VirtualMemoryArena::peak_committed_bytes() const {
    return peak_committed_bytes_.load(std::memory_order_acquire);
}

uint64_t VirtualMemoryArena::decommitted_bytes_total() const {
    return decommitted_bytes_total_.load(std::memory_order_acquire);
}

uint64_t VirtualMemoryArena::reclaimed_pages_reused() const {
    return reclaimed_pages_reused_.load(std::memory_order_acquire);
}

size_t VirtualMemoryArena::reservation_count() const {
    return reservation_count_.load(std::memory_order_acquire);
}

VirtualMemoryArena::CommittedLayout VirtualMemoryArena::committed_layout(uint64_t band_size, size_t top_n) const {
    CommittedLayout out;
    if (!valid() || band_size == 0) {
        return out;
    }
    out.band_size = band_size;
    const size_t bands = static_cast<size_t>((space_size_ + band_size - 1) / band_size);
    out.band_committed.assign(bands, 0);
    out.band_touched.assign(bands, 0);
    std::vector<LayoutReservation> all;
    {
        SharedLockGuard lock(*this);
        for (const auto& owned : reservations_) {
            const Reservation& res = *owned;
            if (res.page_chunks.empty()) {
                continue;
            }
            LayoutReservation row{res.base, res.size, 0, 0};
            for (size_t c = 0; c < res.page_chunks.size(); ++c) {
                const PageMetaChunk* chunk = res.page_chunks[c].get();
                if (chunk == nullptr || chunk->committed_count == 0) {
                    continue;
                }
                const uint64_t bytes = uint64_t{chunk->committed_count} * kPageSize;
                const uint64_t chunk_va = res.base + uint64_t{c} * kMetaChunkPages * kPageSize;
                row.committed += bytes;
                const size_t band = static_cast<size_t>((chunk_va - space_base_) / band_size);
                if (band < bands) {
                    out.band_committed[band] += bytes;
                }
                const size_t pages = std::min<size_t>(kMetaChunkPages, res.page_count - c * kMetaChunkPages);
                for (size_t p = pages; p > 0; --p) {
                    if (chunk->pages[p - 1].state_raw != 0) {
                        row.committed_end = std::max(row.committed_end, chunk_va + uint64_t{p} * kPageSize);
                        break;
                    }
                }
            }
            if (row.committed != 0) {
                out.highest_committed_end = std::max(out.highest_committed_end, row.committed_end);
                all.push_back(row);
            }
        }
    }
    if (backing_ != nullptr) {
        for (size_t band = 0; band < bands; ++band) {
            const uint64_t lo = space_base_ + uint64_t{band} * band_size;
            const uint64_t len = std::min(band_size, space_base_ + space_size_ - lo);
            out.band_touched[band] = backing::touched_bytes_in_range(translate(lo), len);
            out.touched_bytes += out.band_touched[band];
        }
    }
    auto take_top = [&](auto better) {
        std::vector<LayoutReservation> rows = all;
        const size_t n = std::min(top_n, rows.size());
        std::partial_sort(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(n), rows.end(), better);
        rows.resize(n);
        return rows;
    };
    out.top = take_top([](const LayoutReservation& a, const LayoutReservation& b) { return a.committed > b.committed; });
    out.highest =
        take_top([](const LayoutReservation& a, const LayoutReservation& b) { return a.committed_end > b.committed_end; });
    return out;
}

std::string runtime_heap_growth_json() { return backing::heap_growth_json(); }

void publish_guest_address_space(const VirtualMemoryArena& arena) {
    __playgta6_guest_base = arena.guest_base();
}

}  // namespace playgta6::os

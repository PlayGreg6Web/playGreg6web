#include "guest/com_bridge.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>

#include "guest/guest_rtl.h"
#include "os/guest_window.h"
#include "os/os_shim.h"
#include "os/win32_kernel.h"
#include "os/win32_rtl.h"

namespace playgta6::guest::com {

struct ObjectAccess;

namespace {

constexpr uint64_t kChunkSize = 256 * 1024;
constexpr uint64_t kLargeBlock = 64 * 1024;
constexpr size_t kMaxDiagnostics = 256;
constexpr uint32_t kReleasedVtableSlots = 128;

std::mutex g_last_unimpl_mutex;
std::string g_last_unimpl_json;

std::atomic<os::VirtualMemoryArena*> g_arena{nullptr};
// Bumped by reset_com_bridge(): objects and lazy guest threads of an older generation no longer
// touch guest memory.
std::atomic<uint64_t> g_generation{1};

// ---------------------------------------------------------------------------
// Guest memory allocator
// ---------------------------------------------------------------------------

struct GuestHeap {
    static constexpr size_t kSmallFreeBins = 32;  // rounded sizes 16..512 in 16-byte steps
    std::mutex mutex;
    uint64_t chunk_base = 0;
    uint64_t chunk_used = 0;
    uint64_t chunk_size = 0;
    std::array<std::vector<uint64_t>, kSmallFreeBins> small_free_lists;
    std::map<uint64_t, std::vector<uint64_t>> free_lists;  // rounded size > 512 -> blocks
    std::unordered_map<uint64_t, uint64_t> live;           // block -> rounded size
    std::unordered_map<uint64_t, uint64_t> large;          // own reservation -> size
    uint64_t bytes_in_use = 0;
};

GuestHeap& heap() {
    static GuestHeap instance;
    return instance;
}

// ---------------------------------------------------------------------------
// Starvation-free atomic reader-writer lock (zero std::mutex on read)
// ---------------------------------------------------------------------------
//
// Bit layout of state_:
//   bit  31     : writer active (exclusive ownership)
//   bits 16..30 : waiting writer count (prevents reader starvation of writers)
//   bits  0..15 : active reader count
//
// Uncontended reads pay a single fetch_add(acquire) and fetch_sub(release) with
// no libc++ shared_mutex internal mutex lock/unlock overhead.

class AtomicRwLock {
public:
    void lock_shared() noexcept {
        const uint32_t prev = state_.fetch_add(1u, std::memory_order_acquire);
        if ((prev & kWriterMask) == 0u) [[likely]] {
            return;
        }
        // A writer is active or waiting: immediately undo the optimistic reader increment
        // and wait read-only until writers drain so the writer sees readers == 0.
        state_.fetch_sub(1u, std::memory_order_relaxed);
        lock_shared_slow();
    }

    void unlock_shared() noexcept { state_.fetch_sub(1u, std::memory_order_release); }

    void lock_exclusive() noexcept {
        // Announce a waiting writer so new readers defer instead of starving us.
        uint32_t s = state_.fetch_add(kWriterWaitUnit, std::memory_order_relaxed) + kWriterWaitUnit;
        uint32_t spins = 0;
        for (;;) {
            if ((s & (kWriterActive | kReaderMask)) == 0u) {
                const uint32_t desired = (s - kWriterWaitUnit) | kWriterActive;
                if (state_.compare_exchange_weak(s, desired, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
                continue;
            }
            backoff(spins);
            s = state_.load(std::memory_order_relaxed);
        }
    }

    void unlock_exclusive() noexcept { state_.fetch_sub(kWriterActive, std::memory_order_release); }

private:
    static constexpr uint32_t kWriterActive = 1u << 31;
    static constexpr uint32_t kWriterWaitUnit = 1u << 16;
    static constexpr uint32_t kWriterWaitMask = 0x7FFF'0000u;
    static constexpr uint32_t kWriterMask = kWriterActive | kWriterWaitMask;
    static constexpr uint32_t kReaderMask = 0x0000'FFFFu;

    static void backoff(uint32_t& spins) noexcept {
        if (spins < 64u) {
            ++spins;
        } else {
            std::this_thread::yield();
        }
    }

    void lock_shared_slow() noexcept {
        uint32_t spins = 0;
        uint32_t s = state_.load(std::memory_order_relaxed);
        for (;;) {
            if ((s & kWriterMask) == 0u) {
                if (state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
                    return;
                }
                continue;
            }
            backoff(spins);
            s = state_.load(std::memory_order_relaxed);
        }
    }

    alignas(64) std::atomic<uint32_t> state_{0};
};

struct SharedGuard {
    AtomicRwLock& lock;
    explicit SharedGuard(AtomicRwLock& l) noexcept : lock(l) { lock.lock_shared(); }
    ~SharedGuard() { lock.unlock_shared(); }
    SharedGuard(const SharedGuard&) = delete;
    SharedGuard& operator=(const SharedGuard&) = delete;
};

struct UniqueGuard {
    AtomicRwLock& lock;
    explicit UniqueGuard(AtomicRwLock& l) noexcept : lock(l) { lock.lock_exclusive(); }
    ~UniqueGuard() { lock.unlock_exclusive(); }
    UniqueGuard(const UniqueGuard&) = delete;
    UniqueGuard& operator=(const UniqueGuard&) = delete;
};

// ---------------------------------------------------------------------------
// Flat open-addressed interface table (power-of-2, linear probe, backward-shift delete)
// ---------------------------------------------------------------------------

struct InterfaceSlot {
    uint64_t key = 0;  // 0 == empty (guest_alloc never returns 0)
    const InterfaceInfo* iface = nullptr;
    void* host = nullptr;
    std::shared_ptr<ComObject> object;
};

class InterfaceTable {
public:
    static constexpr size_t kInitialCapacity = 64;

    const InterfaceSlot* find(uint64_t key) const noexcept {
        if (key == 0 || slots_.empty()) [[unlikely]] {
            return nullptr;
        }
        const size_t mask = mask_;
        size_t idx = hash_key(key, mask);
        for (;;) {
            const InterfaceSlot& slot = slots_[idx];
            if (slot.key == key) [[likely]] {
                return &slot;
            }
            if (slot.key == 0) {
                return nullptr;
            }
            idx = (idx + 1) & mask;
        }
    }

    void insert(uint64_t key, std::shared_ptr<ComObject> object, const InterfaceInfo* iface, void* host) {
        if (key == 0) {
            return;
        }
        if (slots_.empty()) {
            rehash(kInitialCapacity);
        } else if ((size_ + 1) * 2 > slots_.size()) {
            rehash(slots_.size() * 2);
        }
        const size_t mask = mask_;
        size_t idx = hash_key(key, mask);
        for (;;) {
            InterfaceSlot& slot = slots_[idx];
            if (slot.key == 0) {
                slot.key = key;
                slot.iface = iface;
                slot.host = host;
                slot.object = std::move(object);
                ++size_;
                return;
            }
            if (slot.key == key) {
                slot.iface = iface;
                slot.host = host;
                slot.object = std::move(object);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    bool erase(uint64_t key) noexcept {
        if (key == 0 || slots_.empty()) {
            return false;
        }
        const size_t mask = mask_;
        size_t idx = hash_key(key, mask);
        for (;;) {
            const uint64_t k = slots_[idx].key;
            if (k == 0) {
                return false;
            }
            if (k == key) {
                break;
            }
            idx = (idx + 1) & mask;
        }

        // Backward-shift deletion preserves the linear-probing invariant without tombstones.
        size_t hole = idx;
        size_t cur = (hole + 1) & mask;
        while (slots_[cur].key != 0) {
            const size_t home = hash_key(slots_[cur].key, mask);
            if (((hole - home) & mask) < ((cur - home) & mask)) {
                slots_[hole] = std::move(slots_[cur]);
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        slots_[hole].key = 0;
        slots_[hole].iface = nullptr;
        slots_[hole].host = nullptr;
        slots_[hole].object.reset();
        --size_;
        return true;
    }

    void clear() noexcept {
        slots_.clear();
        mask_ = 0;
        size_ = 0;
    }

    void swap(InterfaceTable& other) noexcept {
        slots_.swap(other.slots_);
        std::swap(mask_, other.mask_);
        std::swap(size_, other.size_);
    }

private:
    static inline size_t hash_key(uint64_t key, size_t mask) noexcept {
        // SplitMix64 finalizer: full 64-bit avalanche so sequential 8-byte-aligned guest
        // interface pointers distribute uniformly across power-of-2 buckets.
        uint64_t x = key;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<size_t>(x) & mask;
    }

    void rehash(size_t new_cap) {
        std::vector<InterfaceSlot> next(new_cap);
        const size_t new_mask = new_cap - 1;
        for (InterfaceSlot& old : slots_) {
            if (old.key == 0) {
                continue;
            }
            size_t idx = hash_key(old.key, new_mask);
            while (next[idx].key != 0) {
                idx = (idx + 1) & new_mask;
            }
            next[idx] = std::move(old);
        }
        slots_.swap(next);
        mask_ = new_mask;
    }

    std::vector<InterfaceSlot> slots_;
    size_t mask_ = 0;
    size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// Object registry, vtables, stubs, diagnostics
// ---------------------------------------------------------------------------

struct StubRecord {
    const InterfaceInfo* iface = nullptr;
    uint32_t slot = 0;
    std::string label;        // "IFoo::Name" or "IFoo::slot N"
    std::string method_name;  // declared stub name, may be empty
    bool released_object = false;
    std::atomic<uint64_t> hits{0};
};

struct VtableRecord {
    uint64_t va = 0;
    std::vector<uint64_t> slots;
};

struct Bridge {
    alignas(64) AtomicRwLock registry_lock;
    alignas(64) InterfaceTable interfaces;                                // interface pointer
    std::unordered_map<uint64_t, std::shared_ptr<ComObject>> objects;     // identity

    alignas(64) AtomicRwLock vtable_lock;
    std::unordered_map<const InterfaceInfo*, VtableRecord> vtables;
    uint64_t iunknown_thunks[3] = {0, 0, 0};
    std::atomic<uint64_t> released_vtable_va{0};

    std::shared_mutex stub_mutex;
    std::deque<StubRecord> stubs;
    std::unordered_map<uint64_t, StubRecord*> stub_by_address;
    std::map<std::pair<const InterfaceInfo*, uint32_t>, StubRecord*> stub_by_slot;

    std::mutex diag_mutex;
    std::deque<std::string> diags;

    std::atomic<uint64_t> objects_created{0};
    std::atomic<uint64_t> objects_destroyed{0};
    std::atomic<uint64_t> lazy_threads{0};

    std::atomic<GuestThreadInitHook> init_hook{nullptr};
    std::atomic<uint64_t> lazy_stack_size{kDefaultGuestStackSize};
};

Bridge& bridge() {
    static Bridge instance;
    return instance;
}

constexpr InterfaceInfo kReleasedObjectInterface = [] {
    InterfaceInfo info{};
    info.name = "<released object>";
    info.iunknown = false;
    info.slot_count = kReleasedVtableSlots;
    info.policy = SlotPolicy::Trap;
    return info;
}();

std::string iface_label(const InterfaceInfo& iface) {
    return std::string(iface.name != nullptr ? iface.name : "<interface>");
}

void report(const std::string& message) {
    os::log(message);
    Bridge& b = bridge();
    std::lock_guard<std::mutex> lock(b.diag_mutex);
    b.diags.push_back(message);
    while (b.diags.size() > kMaxDiagnostics) {
        b.diags.pop_front();
    }
}

std::string hex(uint64_t value) {
    static constexpr char kHex[] = "0123456789abcdef";
    char buffer[18];
    buffer[0] = '0';
    buffer[1] = 'x';
    for (int i = 15; i >= 0; --i) {
        buffer[2 + i] = kHex[value & 0xFu];
        value >>= 4;
    }
    return std::string(buffer, sizeof(buffer));
}

std::string synthetic_name(uint64_t va) {
    SyntheticTarget target;
    if (describe_synthetic(va, &target) && target.name != nullptr) {
        return target.name;
    }
    return "method at " + hex(va);
}

// ---------------------------------------------------------------------------
// Lazy guest threads and state binding
// ---------------------------------------------------------------------------

struct LazyGuestThread {
    GuestThread thread{};
    os::VirtualMemoryArena* arena = nullptr;
    uint64_t generation = 0;
    bool created = false;

    ~LazyGuestThread() {
        if (created && generation == g_generation.load(std::memory_order_acquire)) {
            rtl::run_fls_thread_exit(thread.state);  // FLS destructors of this thread (O26)
            destroy_guest_thread(*arena, thread);
            bridge().lazy_threads.fetch_sub(1, std::memory_order_relaxed);
        } else if (created) {
            os::win32::fls_run_thread_exit(nullptr, nullptr);  // stale thread: only release the storage
        }
    }
};

thread_local GuestState* t_bound_state = nullptr;
thread_local LazyGuestThread t_lazy_thread;

}  // namespace

// ---------------------------------------------------------------------------
// GUIDs
// ---------------------------------------------------------------------------

void detail::invalid_guid_string() {
    os::log("com bridge: malformed GUID string");
    std::abort();
}

std::string format_guid(const Guid& g) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    auto put_hex = [](char* dst, uint32_t v, int digits) noexcept {
        for (int i = digits - 1; i >= 0; --i) {
            dst[i] = kHex[v & 0xFu];
            v >>= 4;
        }
    };
    char buffer[38];
    buffer[0] = '{';
    put_hex(buffer + 1, g.data1, 8);
    buffer[9] = '-';
    put_hex(buffer + 10, g.data2, 4);
    buffer[14] = '-';
    put_hex(buffer + 15, g.data3, 4);
    buffer[19] = '-';
    put_hex(buffer + 20, g.data4[0], 2);
    put_hex(buffer + 22, g.data4[1], 2);
    buffer[24] = '-';
    for (int i = 0; i < 6; ++i) {
        put_hex(buffer + 25 + 2 * i, g.data4[2 + i], 2);
    }
    buffer[37] = '}';
    return std::string(buffer, sizeof(buffer));
}

// ---------------------------------------------------------------------------
// Guest memory
// ---------------------------------------------------------------------------

void set_guest_memory(os::VirtualMemoryArena* arena) {
    g_arena.store(arena, std::memory_order_release);
}

os::VirtualMemoryArena& guest_memory() {
    if (os::VirtualMemoryArena* arena = g_arena.load(std::memory_order_acquire)) {
        return *arena;
    }
    return *os::win32::get_vmem_arena();
}

void* guest_to_host(uint64_t va, size_t len) {
    if (va == 0) {
        return nullptr;
    }
    // The translated CPU window (O29): mapped slots whose host pages are contiguous over the range.
    if (os::guest_window::translated(va)) [[unlikely]] {
        return os::guest_window::contiguous(va, len == 0 ? 1 : len);
    }
    // Readable is enough (the documented contract): `const` data such as formats, strings and
    // GUIDs often lives in read-only image sections. Writes through the pointer to read-only
    // memory fault, as they would on the console.
    return const_cast<uint8_t*>(guest_memory().host_ptr_const(va, len == 0 ? 1 : len));
}

namespace {

// The host bytes of window range [va, va + n) (host-contiguous), with the arena lock held in `hold`
// when they are arena pages; nullptr (and `hold` empty) when the range is not mapped in one piece.
// The window shows arena pages: another guest thread decommitting them mid-access would fault the
// host, so the arena lock is held over the access like the flat path does (the pages are re-checked
// under it; a decommitted range reads as not mapped). Runtime-owned window ranges live outside the
// arena and need no lock.
// The window translation is re-checked under the lock too: an XMem remap unmaps the window slot
// before it decommits, then commits (zero) and copies the new page's bytes in before it maps the
// slot again, so a translation read before the lock may name memory that is committed again but
// not filled yet. Under the lock the slot either still shows these bytes (the decommit waits for
// the lock) or it changed: then the range is translated again (a few times; a slot that keeps
// moving reads as not mapped).
// Lock order (#1913): only the arena lock is taken here, and the window translation it re-checks
// is lock-free; callers must not hold the window or XMem locks.
uint8_t* window_range_held(uint64_t va, size_t n, os::VirtualMemoryArena::ReadHold& hold) {
    auto* p = static_cast<uint8_t*>(os::guest_window::contiguous(va, n));
    if (p == nullptr) {
        return nullptr;
    }
    // Fault reporting may hold the arena lock on this thread already: read without it there.
    if (os::VirtualMemoryArena::DiagnosticReads::active()) {
        return p;
    }
    os::VirtualMemoryArena& arena = guest_memory();
    for (int attempt = 0; attempt < 4 && p != nullptr; ++attempt) {
        const uint64_t arena_va = arena.guest_address(p);
        if (arena_va < arena.space_base() || arena_va - arena.space_base() >= arena.space_size()) {
            return p;  // runtime-owned window range
        }
        if (arena.host_ptr_const_held(arena_va, n, hold) != p) {
            return nullptr;  // decommitted / released: not mapped
        }
        auto* again = static_cast<uint8_t*>(os::guest_window::contiguous(va, n));
        if (again == p) {
            return p;
        }
        hold.unlock();
        p = again;
    }
    if (hold.owns_lock()) {
        hold.unlock();
    }
    return nullptr;
}

// Runs access(host, offset, n) over window range [va, va + len): in one piece when it is
// host-contiguous, else slot by slot, each piece under window_range_held. False when a piece is
// not mapped (a prefix may have been accessed).
template <typename Access>
bool window_access(uint64_t va, size_t len, Access&& access) {
    size_t done = 0;
    while (done < len) {
        const uint64_t at = va + done;
        size_t n = len - done;
        os::VirtualMemoryArena::ReadHold hold;
        uint8_t* p = window_range_held(at, n, hold);
        if (p == nullptr) {
            const uint64_t left = os::guest_window::kSlotBytes - (at & (os::guest_window::kSlotBytes - 1));
            if (left >= n) {
                return false;  // one slot already: not mapped
            }
            n = static_cast<size_t>(left);
            p = window_range_held(at, n, hold);
            if (p == nullptr) {
                return false;
            }
        }
        access(p, done, n);
        done += n;
    }
    return true;
}

}  // namespace

GuestRangeView::GuestRangeView(uint64_t va, size_t len) {
    if (va == 0) {
        return;
    }
    if (os::guest_window::translated(va)) [[unlikely]] {
        data_ = window_range_held(va, len == 0 ? 1 : len, hold_);
        return;
    }
    data_ = guest_memory().host_ptr_const_held(va, len == 0 ? 1 : len, hold_);
}

uint64_t host_to_guest(const void* host) {
    if (host == nullptr) {
        return 0;
    }
    if (os::guest_window::enabled()) [[unlikely]] {
        const uint64_t va = os::guest_window::guest_address(host);
        if (os::guest_window::in_window(va)) {
            return va;
        }
    }
    return guest_memory().guest_address(host);
}

bool read_guest(uint64_t va, void* dst, size_t len) {
    if (os::guest_window::translated(va)) [[unlikely]] {
        auto* out = static_cast<uint8_t*>(dst);
        return window_access(va, len, [out](const uint8_t* host, size_t at, size_t n) {
            std::memcpy(out + at, host, n);
        });
    }
    return va != 0 && guest_memory().read(va, dst, len);
}

void read_guest_many(os::VirtualMemoryArena::ReadRequest* requests, size_t count) {
    if (count == 0) {
        return;
    }
    bool all_direct_arena = true;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t addr = requests[i].addr;
        if (addr == 0 || os::guest_window::translated(addr)) [[unlikely]] {
            all_direct_arena = false;
            break;
        }
    }
    if (all_direct_arena) [[likely]] {
        guest_memory().read_many(requests, count);
        return;
    }
    thread_local std::vector<os::VirtualMemoryArena::ReadRequest> arena_reads;
    thread_local std::vector<size_t> arena_index;
    arena_reads.clear();
    arena_index.clear();
    for (size_t i = 0; i < count; ++i) {
        os::VirtualMemoryArena::ReadRequest& r = requests[i];
        if (os::guest_window::translated(r.addr)) [[unlikely]] {
            r.ok = read_guest(r.addr, r.dst, r.len);
        } else if (r.addr == 0) {
            r.ok = false;
        } else {
            arena_reads.push_back(r);
            arena_index.push_back(i);
        }
    }
    guest_memory().read_many(arena_reads.data(), arena_reads.size());
    for (size_t k = 0; k < arena_reads.size(); ++k) {
        requests[arena_index[k]].ok = arena_reads[k].ok;
    }
}

bool write_guest(uint64_t va, const void* src, size_t len) {
    if (os::guest_window::translated(va)) [[unlikely]] {
        const auto* in = static_cast<const uint8_t*>(src);
        const bool ok = window_access(va, len, [in](uint8_t* host, size_t at, size_t n) {
            std::memcpy(host, in + at, n);
        });
        os::guest_window::mark_written(va, len);  // after the arena lock is released
        return ok;
    }
    return va != 0 && guest_memory().write(va, src, len);
}

uint64_t guest_alloc(uint64_t size) {
    uint64_t rounded = 0;
    if (!os::align_up_checked(size == 0 ? 16 : size, 16, rounded)) {
        return 0;
    }
    os::VirtualMemoryArena& arena = guest_memory();
    GuestHeap& h = heap();
    std::lock_guard<std::mutex> lock(h.mutex);
    if (rounded > kLargeBlock) {
        const uint64_t va = arena.virtual_alloc(0, rounded, os::kMemReserve | os::kMemCommit,
                                                os::PageProtect::ReadWrite);
        if (va == 0) {
            return 0;
        }
        h.large[va] = rounded;
        h.bytes_in_use += rounded;
        return va;
    }
    uint64_t va = 0;
    bool reused = false;
    if (rounded <= GuestHeap::kSmallFreeBins * 16) [[likely]] {
        auto& bin = h.small_free_lists[static_cast<size_t>((rounded >> 4) - 1)];
        if (!bin.empty()) {
            va = bin.back();
            bin.pop_back();
            reused = true;
        }
    } else if (auto it = h.free_lists.find(rounded); it != h.free_lists.end() && !it->second.empty()) {
        va = it->second.back();
        it->second.pop_back();
        reused = true;
    }
    if (reused) {
        alignas(64) static constexpr uint8_t kZeroChunk[4096] = {};
        uint64_t offset = 0;
        while (offset < rounded) {
            const size_t chunk =
                static_cast<size_t>(std::min<uint64_t>(sizeof(kZeroChunk), rounded - offset));
            arena.write(va + offset, kZeroChunk, chunk);
            offset += chunk;
        }
    } else {
        if (h.chunk_base == 0 || h.chunk_size - h.chunk_used < rounded) {
            const uint64_t chunk = arena.virtual_alloc(0, kChunkSize, os::kMemReserve | os::kMemCommit,
                                                       os::PageProtect::ReadWrite);
            if (chunk == 0) {
                return 0;
            }
            h.chunk_base = chunk;
            h.chunk_used = 0;
            h.chunk_size = kChunkSize;
        }
        va = h.chunk_base + h.chunk_used;
        h.chunk_used += rounded;
    }
    h.live[va] = rounded;
    h.bytes_in_use += rounded;
    return va;
}

void guest_free(uint64_t va) {
    if (va == 0) {
        return;
    }
    GuestHeap& h = heap();
    std::lock_guard<std::mutex> lock(h.mutex);
    if (auto it = h.live.find(va); it != h.live.end()) {
        const uint64_t rounded = it->second;
        if (rounded <= GuestHeap::kSmallFreeBins * 16) [[likely]] {
            h.small_free_lists[static_cast<size_t>((rounded >> 4) - 1)].push_back(va);
        } else {
            h.free_lists[rounded].push_back(va);
        }
        h.bytes_in_use -= rounded;
        h.live.erase(it);
        return;
    }
    if (auto it = h.large.find(va); it != h.large.end()) {
        guest_memory().release(va);
        h.bytes_in_use -= it->second;
        h.large.erase(it);
        return;
    }
    report("com bridge: guest_free of unknown block " + hex(va));
}

// ---------------------------------------------------------------------------
// Diagnostics helpers
// ---------------------------------------------------------------------------

void detail::diagnostic(const char* message) {
    report(message);
}

void detail::log_bad_pointer(const char* what, uint64_t va) {
    report(std::string("com bridge: invalid ") + what + " " + hex(va));
}

void detail::fault_bad_stack(GuestState& state, uint64_t va) {
    report("com bridge: guest stack argument not readable at " + hex(va));
    raise_fault(FaultKind::BadStack, &state, state.rip, va);
}

std::vector<std::string> diagnostics() {
    Bridge& b = bridge();
    std::lock_guard<std::mutex> lock(b.diag_mutex);
    return std::vector<std::string>(b.diags.begin(), b.diags.end());
}

void clear_diagnostics() {
    Bridge& b = bridge();
    std::lock_guard<std::mutex> lock(b.diag_mutex);
    b.diags.clear();
}

// ---------------------------------------------------------------------------
// Call context
// ---------------------------------------------------------------------------

uint64_t CallContext::int_arg_stack(unsigned pos) const {
    const uint64_t va = entry_rsp + kGuestStackArgOffset + 8ull * (pos - 4);
    uint64_t value = 0;
    if (!guest_memory().read(va, &value, sizeof(value))) {
        detail::fault_bad_stack(state, va);
    }
    return value;
}

// ---------------------------------------------------------------------------
// Objects
// ---------------------------------------------------------------------------

struct ObjectAccess {
    static std::atomic<uint32_t>& refs(ComObject& o) { return o.refs_; }
    static void reset_slots(ComObject& o, size_t count) {
        o.slot_count_ = 0;
        o.extra_slots_.clear();
        if (count > ComObject::kInlineSlots) {
            o.extra_slots_.reserve(count - ComObject::kInlineSlots);
        }
    }
    static void add_slot(ComObject& o, const InterfaceInfo* iface, void* host) {
        if (o.slot_count_ < ComObject::kInlineSlots) {
            o.inline_slots_[o.slot_count_] = ComObject::Slot{iface, host};
        } else {
            o.extra_slots_.push_back(ComObject::Slot{iface, host});
        }
        ++o.slot_count_;
    }

    static void set_layout(ComObject& o, uint64_t base, uint64_t block, uint64_t payload,
                           uint64_t payload_size, const char* name) {
        o.guest_base_ = base;
        o.block_size_ = block;
        o.payload_ = payload;
        o.payload_size_ = payload_size;
        o.class_name_ = name;
    }

    static uint64_t block_size(const ComObject& o) { return o.block_size_; }
    static void set_serial(ComObject& o, uint64_t serial) { o.serial_ = serial; }
    static uint64_t serial(const ComObject& o) { return o.serial_; }

    // Final release: unregister, poison the vtable pointers, free the block.
    static void destroy(ComObject& o) {
        Bridge& b = bridge();
        std::shared_ptr<ComObject> owner;
        const size_t nslots = o.slot_count_;
        {
            UniqueGuard lock(b.registry_lock);
            auto it = b.objects.find(o.guest_base_);
            if (it == b.objects.end() || it->second.get() != &o) {
                return;  // not registered (bridge reset, or a failed creation)
            }
            owner = std::move(it->second);
            b.objects.erase(it);
            for (size_t i = 0; i < nslots; ++i) {
                b.interfaces.erase(o.guest_base_ + 8 * i);
            }
        }
        uint64_t dead = b.released_vtable_va.load(std::memory_order_acquire);
        if (dead == 0) [[unlikely]] {
            dead = vtable_address(kReleasedObjectInterface);
            b.released_vtable_va.store(dead, std::memory_order_release);
        }
        if (nslots > 0) {
            constexpr size_t kInlineDead = 16;
            if (nslots <= kInlineDead) [[likely]] {
                uint64_t dead_ptrs[kInlineDead];
                for (size_t i = 0; i < nslots; ++i) {
                    dead_ptrs[i] = dead;
                }
                write_guest(o.guest_base_, dead_ptrs, nslots * sizeof(uint64_t));
            } else {
                std::vector<uint64_t> dead_ptrs(nslots, dead);
                write_guest(o.guest_base_, dead_ptrs.data(), nslots * sizeof(uint64_t));
            }
        }
        guest_free(o.guest_base_);
        b.objects_destroyed.fetch_add(1, std::memory_order_relaxed);
        owner.reset();  // the host object dies now, or when the last in-flight call returns
    }
};

uint32_t ComObject::add_ref() {
    return refs_.fetch_add(1, std::memory_order_relaxed) + 1;
}

uint32_t ComObject::release() {
    const uint32_t before = refs_.fetch_sub(1, std::memory_order_acq_rel);
    if (before == 0) {
        refs_.fetch_add(1, std::memory_order_relaxed);
        report(std::string("com bridge: Release on ") + class_name_ + " " + hex(guest_base_) +
               " with a zero reference count");
        return 0;
    }
    if (before == 1) {
        ObjectAccess::destroy(*this);
    }
    return before - 1;
}

uint64_t ComObject::interface_pointer(const InterfaceInfo& iface) const {
    for (size_t i = 0; i < slot_count_; ++i) {
        if (slot_at(i).iface == &iface) {
            return guest_base_ + 8 * i;
        }
    }
    return 0;
}

HResult ComObject::query_interface(const Guid& iid, uint64_t* out) {
    if (out == nullptr) {
        return E_POINTER_HR;
    }
    *out = 0;
    if (iid == IID_IUnknown_GUID) {
        add_ref();
        *out = guest_base_;
        return S_OK_HR;
    }
    for (size_t i = 0; i < slot_count_; ++i) {
        if (slot_at(i).iface->answers(iid)) {
            add_ref();
            *out = guest_base_ + 8 * i;
            return S_OK_HR;
        }
    }
    return query_interface_extra(iid, out);
}

HResult ComObject::query_interface_extra(const Guid& /*iid*/, uint64_t* out) {
    *out = 0;
    return E_NOINTERFACE_HR;
}

bool detail::register_object(std::shared_ptr<ComObject> object,
                             const char* class_name,
                             uint64_t payload_size,
                             std::span<const InterfaceBinding> bindings) {
    constexpr size_t kInlineVtables = 16;
    uint64_t stack_vtables[kInlineVtables];
    std::vector<uint64_t> heap_vtables;
    uint64_t* vtables = stack_vtables;
    if (bindings.size() > kInlineVtables) [[unlikely]] {
        heap_vtables.resize(bindings.size());
        vtables = heap_vtables.data();
    }
    for (size_t i = 0; i < bindings.size(); ++i) {
        const uint64_t vt = vtable_address(*bindings[i].iface);
        if (vt == 0) {
            report(std::string("com bridge: cannot materialize vtable of ") + iface_label(*bindings[i].iface));
            return false;
        }
        vtables[i] = vt;
    }
    const uint64_t header = 8 * bindings.size();
    uint64_t payload_offset = 0;
    os::align_up_checked(header, 16, payload_offset);
    const uint64_t block = payload_offset + payload_size;
    const uint64_t base = guest_alloc(block);
    if (base == 0) {
        report(std::string("com bridge: out of guest memory creating ") + class_name);
        return false;
    }
    if (!bindings.empty()) {
        write_guest(base, vtables, bindings.size() * sizeof(uint64_t));
    }
    ComObject& o = *object;
    ObjectAccess::reset_slots(o, bindings.size());
    for (const InterfaceBinding& binding : bindings) {
        ObjectAccess::add_slot(o, binding.iface, binding.host);
    }
    ObjectAccess::set_layout(o, base, block, payload_size != 0 ? base + payload_offset : 0,
                             payload_size, class_name);
    ObjectAccess::refs(o).store(1, std::memory_order_release);

    Bridge& b = bridge();
    ObjectAccess::set_serial(o, b.objects_created.fetch_add(1, std::memory_order_relaxed) + 1);
    {
        UniqueGuard lock(b.registry_lock);
        for (size_t i = 0; i < bindings.size(); ++i) {
            b.interfaces.insert(base + 8 * i, object, bindings[i].iface, bindings[i].host);
        }
        b.objects[base] = std::move(object);
    }
    return true;
}

bool detail::lookup_interface(uint64_t va, Resolved* out) {
    if (va == 0) [[unlikely]] {
        return false;
    }
    Bridge& b = bridge();
    SharedGuard lock(b.registry_lock);
    const InterfaceSlot* slot = b.interfaces.find(va);
    if (slot == nullptr) [[unlikely]] {
        return false;
    }
    out->object = slot->object;
    out->iface = slot->iface;
    out->host = slot->host;
    return true;
}

namespace {

detail::Resolved resolve_any_or_fault(GuestState& state, const char* method) {
    const uint64_t self = state.gpr[GuestReg::Rcx];
    detail::Resolved r;
    if (!detail::lookup_interface(self, &r)) {
        report(std::string("com bridge: ") + method + " called on unknown object this=" + hex(self));
        raise_fault(FaultKind::Trap, &state, state.rip, self);
    }
    return r;
}

}  // namespace

detail::Resolved detail::resolve_this_or_fault(GuestState& state, const void* host_tag) {
    const uint64_t self = state.gpr[GuestReg::Rcx];
    Resolved r;
    if (!lookup_interface(self, &r)) {
        report("com bridge: " + synthetic_name(state.rip) + " called on unknown object this=" + hex(self));
        raise_fault(FaultKind::Trap, &state, state.rip, self);
    }
    if (r.iface->host_tag != host_tag) {
        report("com bridge: " + synthetic_name(state.rip) + " called with this=" + hex(self) +
               ", which is a " + iface_label(*r.iface) + " pointer of " + r.object->class_name());
        raise_fault(FaultKind::Trap, &state, state.rip, self);
    }
    return r;
}

// ---------------------------------------------------------------------------
// IUnknown and stub thunks
// ---------------------------------------------------------------------------

namespace {

void qi_thunk(void* raw) {
    GuestState& state = *static_cast<GuestState*>(raw);
    detail::Resolved r = resolve_any_or_fault(state, "IUnknown::QueryInterface");
    const uint64_t riid = state.gpr[GuestReg::Rdx];
    const uint64_t ppv = state.gpr[GuestReg::R8];
    HResult hr = E_POINTER_HR;
    if (ppv != 0) {
        const uint64_t zero = 0;
        if (!write_guest(ppv, zero)) {
            detail::log_bad_pointer("QueryInterface out pointer", ppv);
        } else {
            Guid iid;
            if (riid == 0 || !read_guest(riid, iid)) {
                if (riid != 0) {
                    detail::log_bad_pointer("QueryInterface riid", riid);
                }
            } else {
                uint64_t result = 0;
                hr = r.object->query_interface(iid, &result);
                if (hr >= 0 && !write_guest(ppv, result)) {
                    r.object->release();
                    hr = E_POINTER_HR;
                }
            }
        }
    }
    state.gpr[GuestReg::Rax] = static_cast<uint64_t>(static_cast<int64_t>(hr));
    detail::pop_return(state);
}

void addref_thunk(void* raw) {
    GuestState& state = *static_cast<GuestState*>(raw);
    detail::Resolved r = resolve_any_or_fault(state, "IUnknown::AddRef");
    auto& refs = ObjectAccess::refs(*r.object);
    uint32_t count = refs.load(std::memory_order_relaxed);
    while (count != 0 && !refs.compare_exchange_weak(count, count + 1, std::memory_order_relaxed)) {
    }
    if (count == 0) {
        report(std::string("com bridge: AddRef on released ") + r.object->class_name());
        state.gpr[GuestReg::Rax] = 0;
    } else {
        state.gpr[GuestReg::Rax] = count + 1;
    }
    detail::pop_return(state);
}

void release_thunk(void* raw) {
    GuestState& state = *static_cast<GuestState*>(raw);
    detail::Resolved r = resolve_any_or_fault(state, "IUnknown::Release");
    state.gpr[GuestReg::Rax] = r.object->release();
    detail::pop_return(state);
}

void stub_thunk(void* raw) {
    GuestState& state = *static_cast<GuestState*>(raw);
    Bridge& b = bridge();
    StubRecord* stub = nullptr;
    {
        std::shared_lock<std::shared_mutex> lock(b.stub_mutex);
        auto it = b.stub_by_address.find(state.rip);
        if (it != b.stub_by_address.end()) {
            stub = it->second;
        }
    }
    if (stub == nullptr) {
        report("com bridge: stub entered with unknown rip " + hex(state.rip));
        raise_fault(FaultKind::UnimplementedSlot, &state, state.rip, 0);
    }
    const uint64_t hits = stub->hits.fetch_add(1, std::memory_order_relaxed) + 1;
    uint64_t return_address = 0;
    read_guest(state.gpr[GuestReg::Rsp], return_address);
    if (stub->released_object) {
        report("com bridge: call to slot " + std::to_string(stub->slot) +
               " through a released object this=" + hex(state.gpr[GuestReg::Rcx]) +
               " (return address " + hex(return_address) + ")");
        raise_fault(FaultKind::Trap, &state, state.rip, state.gpr[GuestReg::Rcx]);
    }
    {
        auto esc = [](const std::string& in) {
            std::string out;
            for (const char c : in) {
                if (c == '"' || c == '\\') out += '\\';
                if (static_cast<unsigned char>(c) >= 0x20) out += c;
            }
            return out;
        };
        std::string json = "{\"interface\": \"" + esc(iface_label(*stub->iface)) + "\", \"guid\": \"" +
                           esc(format_guid(stub->iface->iid)) + "\", \"slot\": " + std::to_string(stub->slot) +
                           ", \"name\": " +
                           (stub->method_name.empty() ? std::string("null") : "\"" + esc(stub->method_name) + "\"") + "}";
        std::lock_guard<std::mutex> lock(g_last_unimpl_mutex);
        g_last_unimpl_json = std::move(json);
    }
    if (hits == 1) {
        std::string message = "com bridge: unimplemented " + iface_label(*stub->iface) + " " +
                              format_guid(stub->iface->iid) + " slot " + std::to_string(stub->slot);
        if (!stub->method_name.empty()) {
            message += " (" + stub->method_name + ")";
        }
        message += " called, this=" + hex(state.gpr[GuestReg::Rcx]) + " return address " +
                   hex(return_address);
        report(message);
    }
    if (stub->iface->policy == SlotPolicy::ReturnNotImpl) {
        state.gpr[GuestReg::Rax] = static_cast<uint64_t>(static_cast<int64_t>(E_NOTIMPL_HR));
        detail::pop_return(state);
        return;
    }
    if (stub->iface->policy == SlotPolicy::ReturnFixed) {
        state.gpr[GuestReg::Rax] = static_cast<uint64_t>(static_cast<int64_t>(stub->iface->stub_result));
        detail::pop_return(state);
        return;
    }
    raise_fault(FaultKind::UnimplementedSlot, &state, state.rip, stub->slot);
}

uint64_t register_stub_locked(Bridge& b, const InterfaceInfo& iface, uint32_t slot, const char* name) {
    StubRecord& rec = b.stubs.emplace_back();
    rec.iface = &iface;
    rec.slot = slot;
    rec.released_object = (&iface == &kReleasedObjectInterface);
    rec.method_name = name != nullptr ? name : "";
    rec.label = iface_label(iface) + "::" +
                (rec.method_name.empty() ? "slot " + std::to_string(slot) : rec.method_name) +
                " (unimplemented)";
    const uint64_t va = register_host_callable(&stub_thunk, rec.label.c_str());
    if (va == 0) {
        b.stubs.pop_back();
        return 0;
    }
    std::unique_lock<std::shared_mutex> lock(b.stub_mutex);
    b.stub_by_address[va] = &rec;
    b.stub_by_slot[{&iface, slot}] = &rec;
    return va;
}

}  // namespace

uint64_t vtable_address(const InterfaceInfo& iface) {
    Bridge& b = bridge();
    {
        SharedGuard lock(b.vtable_lock);
        if (auto it = b.vtables.find(&iface); it != b.vtables.end()) [[likely]] {
            return it->second.va;
        }
    }
    UniqueGuard lock(b.vtable_lock);
    if (auto it = b.vtables.find(&iface); it != b.vtables.end()) {
        return it->second.va;
    }
    if (iface.iunknown && b.iunknown_thunks[0] == 0) {
        b.iunknown_thunks[0] = register_host_callable(&qi_thunk, "IUnknown::QueryInterface");
        b.iunknown_thunks[1] = register_host_callable(&addref_thunk, "IUnknown::AddRef");
        b.iunknown_thunks[2] = register_host_callable(&release_thunk, "IUnknown::Release");
    }
    VtableRecord rec;
    rec.slots.resize(iface.slot_count, 0);
    const uint32_t first = iface.first_method_slot();
    for (uint32_t slot = 0; slot < iface.slot_count; ++slot) {
        uint64_t address = 0;
        if (slot < first) {
            address = b.iunknown_thunks[slot];
        } else if (slot - first < iface.methods.size() && iface.methods[slot - first].thunk != nullptr) {
            const MethodDesc& m = iface.methods[slot - first];
            const std::string label =
                iface_label(iface) + "::" + (m.name != nullptr ? m.name : "slot " + std::to_string(slot));
            address = register_host_callable(m.thunk, label.c_str());
        } else {
            const char* name =
                slot - first < iface.methods.size() ? iface.methods[slot - first].name : nullptr;
            address = register_stub_locked(b, iface, slot, name);
        }
        if (address == 0) {
            return 0;
        }
        rec.slots[slot] = address;
    }
    rec.va = guest_alloc(8ull * std::max<uint32_t>(iface.slot_count, 1));
    if (rec.va == 0 || (iface.slot_count != 0 &&
                        !write_guest(rec.va, rec.slots.data(), rec.slots.size() * sizeof(uint64_t)))) {
        return 0;
    }
    const uint64_t va = rec.va;
    b.vtables.emplace(&iface, std::move(rec));
    return va;
}

uint64_t slot_address(const InterfaceInfo& iface, uint32_t slot) {
    Bridge& b = bridge();
    {
        SharedGuard lock(b.vtable_lock);
        if (auto it = b.vtables.find(&iface); it != b.vtables.end()) [[likely]] {
            return slot < it->second.slots.size() ? it->second.slots[slot] : 0;
        }
    }
    if (vtable_address(iface) == 0) {
        return 0;
    }
    SharedGuard lock(b.vtable_lock);
    const auto it = b.vtables.find(&iface);
    return (it != b.vtables.end() && slot < it->second.slots.size()) ? it->second.slots[slot] : 0;
}

uint64_t stub_hits(const InterfaceInfo& iface, uint32_t slot) {
    Bridge& b = bridge();
    std::shared_lock<std::shared_mutex> lock(b.stub_mutex);
    auto it = b.stub_by_slot.find({&iface, slot});
    return it != b.stub_by_slot.end() ? it->second->hits.load(std::memory_order_relaxed) : 0;
}

std::vector<StubHit> stub_hit_report() {
    Bridge& b = bridge();
    std::vector<StubHit> out;
    {
        std::shared_lock<std::shared_mutex> lock(b.stub_mutex);
        for (const StubRecord& rec : b.stubs) {
            const uint64_t hits = rec.hits.load(std::memory_order_relaxed);
            if (hits != 0) {
                out.push_back(StubHit{iface_label(*rec.iface), rec.iface->iid, rec.slot, rec.method_name, hits});
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const StubHit& a, const StubHit& c) {
        return a.interface_name != c.interface_name ? a.interface_name < c.interface_name : a.slot < c.slot;
    });
    return out;
}

// ---------------------------------------------------------------------------
// Leak accounting
// ---------------------------------------------------------------------------

BridgeStats bridge_stats() {
    Bridge& b = bridge();
    BridgeStats s;
    s.objects_created = b.objects_created.load(std::memory_order_relaxed);
    s.objects_destroyed = b.objects_destroyed.load(std::memory_order_relaxed);
    {
        SharedGuard lock(b.registry_lock);
        s.live_objects = b.objects.size();
    }
    {
        GuestHeap& h = heap();
        std::lock_guard<std::mutex> lock(h.mutex);
        s.guest_bytes_in_use = h.bytes_in_use;
    }
    s.lazy_guest_threads = b.lazy_threads.load(std::memory_order_relaxed);
    return s;
}

std::vector<LiveObject> live_objects() {
    Bridge& b = bridge();
    std::vector<LiveObject> out;
    {
        SharedGuard lock(b.registry_lock);
        out.reserve(b.objects.size());
        for (const auto& [identity, object] : b.objects) {
            out.push_back(LiveObject{object->class_name(), identity, object->ref_count()});
        }
    }
    std::sort(out.begin(), out.end(),
              [](const LiveObject& a, const LiveObject& c) { return a.identity < c.identity; });
    return out;
}

// ---------------------------------------------------------------------------
// Guest state binding and host -> guest calls
// ---------------------------------------------------------------------------

void detail::push_bound_state(GuestState* state, GuestState** previous) {
    *previous = t_bound_state;
    t_bound_state = state;
}

void detail::pop_bound_state(GuestState* previous) {
    t_bound_state = previous;
}

GuestState* bound_guest_state() {
    return t_bound_state;
}

GuestState& current_guest_state(uint64_t min_stack_size) {
    if (t_bound_state != nullptr) {
        return *t_bound_state;
    }
    LazyGuestThread& lazy = t_lazy_thread;
    const uint64_t generation = g_generation.load(std::memory_order_acquire);
    if (!lazy.created || lazy.generation != generation) {
        lazy = LazyGuestThread{};  // a stale thread from before a reset is forgotten, not freed
        os::VirtualMemoryArena& arena = guest_memory();
        Bridge& b = bridge();
        const uint64_t stack_size =
            std::max(b.lazy_stack_size.load(std::memory_order_relaxed), min_stack_size);
        if (!create_guest_thread(arena, stack_size, lazy.thread)) {
            report("com bridge: cannot allocate a guest stack for this host thread");
            raise_fault(FaultKind::BadStack, nullptr, 0, 0);
        }
        lazy.arena = &arena;
        lazy.generation = generation;
        lazy.created = true;
        os::win32::fls_mark_thread_hooked();  // ~LazyGuestThread runs this thread's FLS destructors
        b.lazy_threads.fetch_add(1, std::memory_order_relaxed);
        if (GuestThreadInitHook hook = b.init_hook.load(std::memory_order_acquire)) {
            hook(lazy.thread);
        }
    }
    return lazy.thread.state;
}

void set_guest_thread_init_hook(GuestThreadInitHook hook) {
    bridge().init_hook.store(hook, std::memory_order_release);
}

void set_lazy_guest_stack_size(uint64_t bytes) {
    bridge().lazy_stack_size.store(bytes == 0 ? kDefaultGuestStackSize : bytes, std::memory_order_relaxed);
}

uint64_t detail::call_guest_raw(GuestState& state,
                                uint64_t va,
                                const uint64_t* bits,
                                const bool* is_float,
                                size_t count,
                                const void* tag) {
    for (size_t i = 0; i < count && i < 4; ++i) {
        if (is_float[i]) {
            state.xmm[i][0] = bits[i];
            state.xmm[i][1] = 0;
        }
    }
    GuestStateScope scope(state);
    return call_guest_tagged(guest_memory(), state, va, std::span<const uint64_t>(bits, count), tag);
}

uint64_t guest_method_address(GuestState& state, uint64_t iface_ptr, uint32_t slot) {
    uint64_t vtable = 0;
    uint64_t target = 0;
    if (iface_ptr == 0 || !read_guest(iface_ptr, vtable) || vtable == 0 ||
        !read_guest(vtable + 8ull * slot, target)) {
        report("com bridge: cannot read vtable slot " + std::to_string(slot) + " of guest object " +
               hex(iface_ptr));
        raise_fault(FaultKind::Trap, &state, state.rip, iface_ptr);
    }
    return target;
}

// ---------------------------------------------------------------------------
// Testing
// ---------------------------------------------------------------------------

void reset_com_bridge() {
    Bridge& b = bridge();
    g_generation.fetch_add(1, std::memory_order_acq_rel);
    InterfaceTable old_interfaces;
    std::unordered_map<uint64_t, std::shared_ptr<ComObject>> objects;
    {
        UniqueGuard lock(b.registry_lock);
        old_interfaces.swap(b.interfaces);
        objects.swap(b.objects);
    }
    old_interfaces.clear();
    // Host destructors run outside the lock, newest object first: a host object may hold a Ref to one created before
    // it (a parent releasing its child in its destructor), and hash order would free that child under the parent.
    std::vector<std::shared_ptr<ComObject>> dying;
    dying.reserve(objects.size());
    for (auto& entry : objects) {
        dying.push_back(std::move(entry.second));
    }
    objects.clear();
    std::sort(dying.begin(), dying.end(), [](const std::shared_ptr<ComObject>& a, const std::shared_ptr<ComObject>& b) {
        return ObjectAccess::serial(*a) > ObjectAccess::serial(*b);
    });
    // Drop cross-object com::Ref<> edges to newer objects while every object in `dying` is still alive.
    for (std::shared_ptr<ComObject>& object : dying) {
        if (object) {
            object->on_bridge_reset();
        }
    }
    for (std::shared_ptr<ComObject>& object : dying) {
        object.reset();
    }
    dying.clear();
    {
        UniqueGuard lock(b.vtable_lock);
        b.vtables.clear();
        b.iunknown_thunks[0] = b.iunknown_thunks[1] = b.iunknown_thunks[2] = 0;
        b.released_vtable_va.store(0, std::memory_order_release);
        std::unique_lock<std::shared_mutex> stub_lock(b.stub_mutex);
        b.stub_by_address.clear();
        b.stub_by_slot.clear();
        b.stubs.clear();
    }
    {
        GuestHeap& h = heap();
        std::lock_guard<std::mutex> lock(h.mutex);
        h.chunk_base = h.chunk_used = h.chunk_size = 0;
        for (auto& bin : h.small_free_lists) {
            bin.clear();
        }
        h.free_lists.clear();
        h.live.clear();
        h.large.clear();
        h.bytes_in_use = 0;
    }
    clear_diagnostics();
    b.objects_created.store(0, std::memory_order_relaxed);
    b.objects_destroyed.store(0, std::memory_order_relaxed);
    b.lazy_threads.store(0, std::memory_order_relaxed);
    b.init_hook.store(nullptr, std::memory_order_release);
    b.lazy_stack_size.store(kDefaultGuestStackSize, std::memory_order_relaxed);
    t_lazy_thread.created = false;
}


// ---------------------------------------------------------------------------
// COM call trace
// ---------------------------------------------------------------------------
std::atomic<bool> g_com_trace{[] {
    const char* e = std::getenv("PG6_COM_TRACE");
    return e != nullptr && e[0] != 0 && e[0] != '0';
}()};

namespace {
struct TraceKey {
    const InterfaceInfo* iface;
    uint32_t slot;
    bool operator<(const TraceKey& o) const {
        return iface != o.iface ? iface < o.iface : slot < o.slot;
    }
};
struct TraceEntry {
    uint64_t count = 0;
    int32_t hresult = 0;
};
std::mutex g_trace_mutex;
std::map<TraceKey, TraceEntry>& trace_map() {
    static std::map<TraceKey, TraceEntry> m;
    return m;
}
uint32_t g_trace_next_fn = 0;
}  // namespace

void set_trace_enabled(bool on) { g_com_trace.store(on, std::memory_order_relaxed); }

void trace_reset() {
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    trace_map().clear();
}

uint32_t trace_next_function_id() {
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    return ++g_trace_next_fn;
}

TraceSnap trace_snap(const GuestState& state) {
    TraceSnap s;
    s.rip = state.rip;
    s.rsp = state.gpr[GuestReg::Rsp];
    s.args[0] = state.gpr[GuestReg::Rcx];
    s.args[1] = state.gpr[GuestReg::Rdx];
    s.args[2] = state.gpr[GuestReg::R8];
    s.args[3] = state.gpr[GuestReg::R9];
    return s;
}

void trace_record(const InterfaceInfo* iface, uint32_t fn_id, const TraceSnap& snap, int32_t hresult) {
    uint32_t slot = fn_id;
    if (iface != nullptr) {
        slot = 0xFFFFFFFFu;
        Bridge& b = bridge();
        SharedGuard lock(b.vtable_lock);
        if (auto it = b.vtables.find(iface); it != b.vtables.end()) {
            for (uint32_t i = 0; i < it->second.slots.size(); ++i) {
                if (it->second.slots[i] == snap.rip) {
                    slot = i;
                    break;
                }
            }
        }
    }
    bool first = false;
    {
        std::lock_guard<std::mutex> lock(g_trace_mutex);
        TraceEntry& e = trace_map()[TraceKey{iface, slot}];
        first = (e.count++ == 0);
        e.hresult = hresult;
    }
    if (first) {
        uint64_t caller = 0;
        read_guest(snap.rsp, caller);
        report("com trace: " + (iface != nullptr ? iface_label(*iface) + " " + format_guid(iface->iid)
                                                : std::string("function")) +
               " slot " + std::to_string(slot) + " caller " + hex(caller) + " args " + hex(snap.args[0]) +
               " " + hex(snap.args[1]) + " " + hex(snap.args[2]) + " " + hex(snap.args[3]) +
               " hresult " + hex(static_cast<uint32_t>(hresult)));
    }
}

std::vector<TraceRow> trace_report() {
    std::vector<TraceRow> rows;
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    for (const auto& [k, v] : trace_map()) {
        TraceRow r;
        r.interface_name = k.iface != nullptr ? iface_label(*k.iface) + " " + format_guid(k.iface->iid)
                                              : "function";
        r.slot = k.slot;
        r.count = v.count;
        r.hresult = v.hresult;
        rows.push_back(std::move(r));
    }
    return rows;
}

std::string last_unimplemented_slot_json() {
    std::lock_guard<std::mutex> lock(g_last_unimpl_mutex);
    return g_last_unimpl_json;
}

}  // namespace playgta6::guest::com

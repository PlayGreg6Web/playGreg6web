#include "os/win32_kernel.h"

#include "os/audio_file_stats.h"
#include "os/blocked_sync_diag.h"
#include "os/futex_wait.h"
#include "os/guest_window.h"
#include "os/host_sleep.h"
#include "os/win32_sync.h"
#include "os/xmem_windows.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <shared_mutex>
#include <unordered_map>
#include <vector>
#include "os/thread_spans.h"
#include "os/threading.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace playgta6::os::win32 {

namespace {

// ---------------------------------------------------------------------------
// Thread-local last error & monotonic clock anchor
// ---------------------------------------------------------------------------

thread_local uint32_t g_last_error = ERROR_SUCCESS;
// When a guest thread runs on this host thread, its TEB LastErrorValue (see SetThreadLastErrorSlot).
thread_local uint32_t* g_last_error_slot = nullptr;

#ifdef __EMSCRIPTEN__
double process_start_ms() {
    static const double kStartMs = emscripten_get_now();
    return kStartMs;
}

int64_t raw_elapsed_ns() {
    const double elapsed_ms = emscripten_get_now() - process_start_ms();
    return elapsed_ms > 0.0 ? static_cast<int64_t>(elapsed_ms * 1'000'000.0) : 0;
}
#else
const std::chrono::steady_clock::time_point& process_start_time() {
    static const auto kStart = std::chrono::steady_clock::now();
    return kStart;
}

int64_t raw_elapsed_ns() {
    const auto elapsed = std::chrono::steady_clock::now() - process_start_time();
    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    return ns > 0 ? ns : 0;
}
#endif

// Read-only-on-hot-path seqlock for host stall compensation.
// QueryPerformanceCounter / GetTickCount64 never write to shared memory (zero cache-line bouncing
// across 52+ pthreads), while monotonicity across ReportHostStall is guaranteed because:
// - readers sample steady_clock::now() BEFORE verifying seq unchanged, and
// - ReportHostStall samples steady_clock::now() AFTER bumping seq to odd, setting floor_ns >= any
//   timestamp observable in the previous epoch.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
struct alignas(64) StallClockState {
    std::atomic<uint64_t> seq{0};       // even = stable, odd = update in progress
    std::atomic<int64_t> stall_ns{0};
    std::atomic<int64_t> floor_ns{0};
    // Live GPU waits: the clock freezes at raw time freeze_at_ns (earliest active wait's start +
    // threshold; INT64_MAX: none) for at most max_freeze_ns.
    std::atomic<int64_t> freeze_at_ns{INT64_MAX};
    std::atomic<int64_t> max_freeze_ns{kHostGpuWaitMaxFreezeNs};
    std::mutex write_mutex;
    // Guarded by write_mutex.
    std::multiset<int64_t> gpu_wait_starts;
    int64_t gpu_wait_threshold_ns = kHostGpuWaitThresholdNs;
    std::atomic<int64_t> gpu_wait_hidden_ns{0};
    // Per-present cap (SetGuestClockPresentCap): on top of the clock above (minus cap_shift_ns), the
    // guest clock holds at cap_at_ns (INT64_MAX: none) for at most cap_max_hold_ns until a present.
    std::atomic<int64_t> cap_at_ns{INT64_MAX};
    std::atomic<int64_t> cap_shift_ns{0};
    std::atomic<int64_t> cap_max_hold_ns{0};
    // Guarded by write_mutex.
    GuestClockCapStats cap;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

StallClockState& stall_clock() {
    static StallClockState state;
    return state;
}

inline void clock_retry_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    __asm__ __volatile__("yield");
#endif
#endif
}

// Raw elapsed time with the live GPU-wait freeze applied: flat from `freeze_at` for at most
// `max_freeze`, then running again (shifted by max_freeze). Continuous and non-decreasing.
inline int64_t frozen_elapsed(int64_t elapsed, int64_t freeze_at, int64_t max_freeze) noexcept {
    if (elapsed <= freeze_at) [[likely]] {
        return elapsed;
    }
    return elapsed - freeze_at > max_freeze ? elapsed - max_freeze : freeze_at;
}

// Guest-visible nanoseconds since process start, minus compensated host stalls; never regresses.
int64_t guest_clock_ns() {
    StallClockState& sc = stall_clock();
    for (;;) {
        const uint64_t seq1 = sc.seq.load(std::memory_order_acquire);
        if ((seq1 & 1u) != 0u) [[unlikely]] {
            clock_retry_pause();
            continue;
        }
        const int64_t stall_ns = sc.stall_ns.load(std::memory_order_relaxed);
        const int64_t floor_ns = sc.floor_ns.load(std::memory_order_relaxed);
        const int64_t freeze_at = sc.freeze_at_ns.load(std::memory_order_relaxed);
        const int64_t max_freeze = sc.max_freeze_ns.load(std::memory_order_relaxed);
        const int64_t cap_at = sc.cap_at_ns.load(std::memory_order_relaxed);
        const int64_t cap_shift = sc.cap_shift_ns.load(std::memory_order_relaxed);
        const int64_t cap_hold = sc.cap_max_hold_ns.load(std::memory_order_relaxed);
        const int64_t elapsed = raw_elapsed_ns();
        std::atomic_thread_fence(std::memory_order_acquire);
        if (sc.seq.load(std::memory_order_relaxed) == seq1) [[likely]] {
            const int64_t ns = frozen_elapsed(elapsed, freeze_at, max_freeze) - stall_ns;
            return frozen_elapsed((ns < floor_ns ? floor_ns : ns) - cap_shift, cap_at, cap_hold);
        }
    }
}

// ---------------------------------------------------------------------------
// Injectable backend pointers
// ---------------------------------------------------------------------------

std::atomic<VirtualMemoryArena*> g_vmem_arena{nullptr};
std::atomic<VirtualFreeHook> g_virtual_free_hook{nullptr};
std::atomic<TlsTable*> g_tls_table{nullptr};
std::atomic<HttpfsMailboxClient*> g_httpfs_client{nullptr};
// Even = stable, odd = set_httpfs_client() transition in progress.
std::atomic<uint64_t> g_httpfs_client_generation{2};

// ---------------------------------------------------------------------------
// In-memory /userdata overlay
// ---------------------------------------------------------------------------

// FILETIME ticks (100 ns since 1601) used for the overlay's per-file timestamps.
uint64_t now_filetime_ticks() {
    constexpr uint64_t kEpochDiff100Ns = 116444736000000000ULL;
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const int64_t unix_100ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count() / 100;
    return kEpochDiff100Ns + static_cast<uint64_t>(unix_100ns > 0 ? unix_100ns : 0);
}

struct UserdataMeta {
    uint64_t created = 0;
    uint64_t accessed = 0;
    uint64_t written = 0;
    uint32_t attributes = 0;  // settable attribute bits only (READONLY, HIDDEN, ...)
};

struct UserdataOverlay {
    std::mutex mutex;
    std::unordered_map<std::string, std::vector<uint8_t>> files;
    // O15: explicit directories (a directory also exists implicitly while a file is below it)
    // and per-entry timestamps/attributes, keyed by the same normalized "/userdata/..." keys.
    std::set<std::string> dirs;
    std::unordered_map<std::string, UserdataMeta> meta;
};

UserdataOverlay& userdata_overlay() {
    static UserdataOverlay overlay;
    return overlay;
}

// ---------------------------------------------------------------------------
// Unified kernel handle table (dispatcher objects from os/win32_sync, and Files)
// ---------------------------------------------------------------------------

enum class KernelObjectKind : uint8_t {
    Dispatcher,
    File,
    Opaque,  // O15: find handles, registry keys, ... owned by os/win32_compat
};

struct FileObject {
    playgta6::os::SrwLock mutex;
    bool is_userdata = false;
    bool is_overlapped = false;
    uint32_t desired_access = 0;
    std::atomic<uint64_t> cursor{0};
    std::string userdata_key;
    HttpfsMailboxClient* httpfs_client = nullptr;
    int32_t httpfs_handle = -1;
    std::string httpfs_key;  // normalized path of a read-only HTTPFS file (size cache key)
    bool has_cached_size = false;
    uint64_t cached_size = 0;
};

struct KernelHandleEntry {
    KernelObjectKind kind = KernelObjectKind::Dispatcher;
    uint32_t opaque_tag = 0;
    std::shared_ptr<void> object;
};

// Sharded flat open-addressed handle table backed by lock-free 64-bit SrwLock (zero pthread_mutex
// overhead on Emscripten libc++ reads, zero wrapper heap allocations, single shared_ptr refcount
// bump on WaitForSingleObject / SetEvent / ReleaseSemaphore / ReadFile).
struct KernelHandleTable {
    static constexpr size_t kNumShards = 64;
    static constexpr size_t kInitialShardCap = 16;

    struct Slot {
        Handle handle = kNullHandle;
        KernelObjectKind kind = KernelObjectKind::Dispatcher;
        uint32_t opaque_tag = 0;
        std::shared_ptr<void> object;
    };

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
    struct alignas(64) Shard {
        playgta6::os::SrwLock mutex;
        std::vector<Slot> slots;
        size_t mask = 0;
        size_t count = 0;

        static size_t hash_handle(Handle h, size_t m) noexcept {
            uint64_t x = static_cast<uint64_t>(h) >> 8;
            x ^= x >> 16;
            x *= 0x9E3779B97F4A7C15ULL;
            x ^= x >> 32;
            return static_cast<size_t>(x) & m;
        }

        void rehash(size_t new_cap) {
            std::vector<Slot> next(new_cap);
            const size_t new_mask = new_cap - 1u;
            for (Slot& s : slots) {
                if (s.handle == kNullHandle) {
                    continue;
                }
                size_t idx = hash_handle(s.handle, new_mask);
                while (next[idx].handle != kNullHandle) {
                    idx = (idx + 1u) & new_mask;
                }
                next[idx] = std::move(s);
            }
            slots.swap(next);
            mask = new_mask;
        }

        const Slot* find_locked(Handle h) const noexcept {
            if (count == 0u || slots.empty()) {
                return nullptr;
            }
            const size_t m = mask;
            size_t idx = hash_handle(h, m);
            for (;;) {
                const Slot& s = slots[idx];
                if (s.handle == h) {
                    return &s;
                }
                if (s.handle == kNullHandle) {
                    return nullptr;
                }
                idx = (idx + 1u) & m;
            }
        }

        bool insert_locked(Handle h, KernelObjectKind kind, uint32_t tag, std::shared_ptr<void>& obj) {
            if (slots.empty()) {
                rehash(kInitialShardCap);
            } else if ((count + 1u) * 3u > slots.size() * 2u) {
                rehash(slots.size() * 2u);
            }
            const size_t m = mask;
            size_t idx = hash_handle(h, m);
            for (;;) {
                Slot& s = slots[idx];
                if (s.handle == kNullHandle) {
                    s.handle = h;
                    s.kind = kind;
                    s.opaque_tag = tag;
                    s.object = std::move(obj);
                    ++count;
                    return true;
                }
                if (s.handle == h) {
                    return false;
                }
                idx = (idx + 1u) & m;
            }
        }

        void erase_at_locked(size_t idx) noexcept {
            const size_t m = mask;
            size_t hole = idx;
            size_t cur = (hole + 1u) & m;
            while (slots[cur].handle != kNullHandle) {
                const size_t home = hash_handle(slots[cur].handle, m);
                if (((hole - home) & m) < ((cur - home) & m)) {
                    slots[hole] = std::move(slots[cur]);
                    slots[cur].handle = kNullHandle;
                    hole = cur;
                }
                cur = (cur + 1u) & m;
            }
            slots[hole].handle = kNullHandle;
            slots[hole].object.reset();
            --count;
        }
    };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    // Step by 4 like Windows kernel handles so bit 0 is always 0 (safe for OVERLAPPED::hEvent | 1).
    std::atomic<Handle> next_handle{4};
    std::array<Shard, kNumShards> shards;

    static size_t shard_index(Handle h) noexcept {
        return static_cast<size_t>((h >> 2) & (kNumShards - 1));
    }

    Handle allocate_candidate() noexcept {
        for (;;) {
            const Handle h = next_handle.fetch_add(4, std::memory_order_relaxed);
            if (h != kNullHandle && h != INVALID_HANDLE_VALUE) {
                return h;
            }
        }
    }

    Handle insert(KernelObjectKind kind, std::shared_ptr<void> obj, uint32_t opaque_tag = 0) {
        for (;;) {
            const Handle h = allocate_candidate();
            Shard& shard = shards[shard_index(h)];
            std::unique_lock<playgta6::os::SrwLock> lock(shard.mutex);
            if (shard.insert_locked(h, kind, opaque_tag, obj)) {
                return h;
            }
        }
    }

    template <typename T>
    std::shared_ptr<T> lookup_typed(Handle h, KernelObjectKind expected_kind) {
        if (h == kNullHandle || h == INVALID_HANDLE_VALUE) [[unlikely]] {
            return nullptr;
        }
        Shard& shard = shards[shard_index(h)];
        std::shared_lock<playgta6::os::SrwLock> lock(shard.mutex);
        const Slot* slot = shard.find_locked(h);
        if (slot == nullptr || slot->kind != expected_kind) {
            return nullptr;
        }
        return std::static_pointer_cast<T>(slot->object);
    }

    std::shared_ptr<void> lookup_opaque(Handle h, uint32_t tag) {
        if (h == kNullHandle || h == INVALID_HANDLE_VALUE) [[unlikely]] {
            return nullptr;
        }
        Shard& shard = shards[shard_index(h)];
        std::shared_lock<playgta6::os::SrwLock> lock(shard.mutex);
        const Slot* slot = shard.find_locked(h);
        if (slot == nullptr || slot->kind != KernelObjectKind::Opaque || slot->opaque_tag != tag) {
            return nullptr;
        }
        return slot->object;
    }

    bool remove(Handle h, KernelHandleEntry& out) {
        if (h == kNullHandle || h == INVALID_HANDLE_VALUE) [[unlikely]] {
            return false;
        }
        Shard& shard = shards[shard_index(h)];
        std::unique_lock<playgta6::os::SrwLock> lock(shard.mutex);
        if (shard.count == 0u || shard.slots.empty()) {
            return false;
        }
        const size_t m = shard.mask;
        size_t idx = Shard::hash_handle(h, m);
        for (;;) {
            Slot& s = shard.slots[idx];
            if (s.handle == h) {
                out.kind = s.kind;
                out.opaque_tag = s.opaque_tag;
                out.object = std::move(s.object);
                shard.erase_at_locked(idx);
                return true;
            }
            if (s.handle == kNullHandle) {
                return false;
            }
            idx = (idx + 1u) & m;
        }
    }

    std::shared_ptr<void> remove_opaque(Handle h, uint32_t tag) {
        if (h == kNullHandle || h == INVALID_HANDLE_VALUE) [[unlikely]] {
            return nullptr;
        }
        Shard& shard = shards[shard_index(h)];
        std::unique_lock<playgta6::os::SrwLock> lock(shard.mutex);
        if (shard.count == 0u || shard.slots.empty()) {
            return nullptr;
        }
        const size_t m = shard.mask;
        size_t idx = Shard::hash_handle(h, m);
        for (;;) {
            Slot& s = shard.slots[idx];
            if (s.handle == h) {
                if (s.kind != KernelObjectKind::Opaque || s.opaque_tag != tag) {
                    return nullptr;
                }
                std::shared_ptr<void> payload = std::move(s.object);
                shard.erase_at_locked(idx);
                return payload;
            }
            if (s.handle == kNullHandle) {
                return nullptr;
            }
            idx = (idx + 1u) & m;
        }
    }
};

KernelHandleTable& handle_table() {
    static KernelHandleTable table;
    return table;
}

}  // namespace

KernelHandleCounts live_kernel_handles() {
    KernelHandleTable& t = handle_table();
    KernelHandleCounts c;
    for (auto& shard : t.shards) {
        std::shared_lock<playgta6::os::SrwLock> lock(shard.mutex);
        if (shard.count == 0u) {
            continue;
        }
        for (const auto& slot : shard.slots) {
            if (slot.handle == kNullHandle) {
                continue;
            }
            switch (slot.kind) {
                case KernelObjectKind::Dispatcher:
                    ++c.dispatcher;
                    break;
                case KernelObjectKind::File:
                    ++c.file;
                    break;
                default:
                    ++c.opaque;
                    break;
            }
        }
    }
    return c;
}

namespace {

// Called with overlay.mutex held: stamps an entry as created (new) or written (modified).
void stamp_locked(UserdataOverlay& overlay, const std::string& key, bool created) {
    const uint64_t now = now_filetime_ticks();
    UserdataMeta& m = overlay.meta[key];
    if (created || m.created == 0) {
        m.created = now;
    }
    m.accessed = now;
    m.written = now;
}

constexpr char kUserdataRoot[] = "/userdata";

// Called with overlay.mutex held.
bool dir_exists_locked(const UserdataOverlay& overlay, const std::string& key) {
    if (key == kUserdataRoot || overlay.dirs.count(key) != 0) {
        return true;
    }
    const std::string prefix = key + "/";
    for (const auto& kv : overlay.files) {
        if (kv.first.compare(0, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    for (const auto& d : overlay.dirs) {
        if (d.compare(0, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

std::string parent_key(const std::string& key) {
    const size_t slash = key.rfind('/');
    return slash == std::string::npos ? std::string() : key.substr(0, slash);
}

// ---------------------------------------------------------------------------
// Helper utilities
// ---------------------------------------------------------------------------

bool to_page_protect(uint32_t protect, PageProtect& out) {
    constexpr uint32_t kModifiers = PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE;
    if ((protect & ~(0xFFu | kModifiers)) != 0u) {
        return false;
    }
    switch (protect & 0xFFu) {
        case PAGE_NOACCESS:
            out = PageProtect::NoAccess;
            return true;
        case PAGE_READONLY:
            out = PageProtect::ReadOnly;
            return true;
        case PAGE_READWRITE:
        case PAGE_WRITECOPY:
            out = PageProtect::ReadWrite;
            return true;
        case PAGE_EXECUTE:
        case PAGE_EXECUTE_READ:
            out = PageProtect::ExecuteRead;
            return true;
        case PAGE_EXECUTE_READWRITE:
        case PAGE_EXECUTE_WRITECOPY:
            out = PageProtect::ExecuteReadWrite;
            return true;
        default:
            return false;
    }
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool equals_ascii_ci(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

// Sizes of read-only HTTPFS game files by normalized path. The size probe below costs about
// 2*log2(size) mailbox roundtrips (each one an HTTP range read in the browser), and the guest
// asks again for every handle (GetFileAttributes* / GetFileSizeEx open, probe and close the
// file each time), so a file's size is resolved once per client. Cleared when the client changes.
struct HttpfsSizeCache {
    playgta6::os::SrwLock mutex;
    std::unordered_map<std::string, uint64_t> sizes;
};

HttpfsSizeCache& httpfs_size_cache() {
    static HttpfsSizeCache cache;
    return cache;
}

bool lookup_httpfs_size(const std::string& key, uint64_t& out_size) {
    HttpfsSizeCache& cache = httpfs_size_cache();
    std::shared_lock<playgta6::os::SrwLock> lock(cache.mutex);
    const auto it = cache.sizes.find(key);
    if (it == cache.sizes.end()) {
        return false;
    }
    out_size = it->second;
    return true;
}

void remember_httpfs_size(const FileObject& file, uint64_t size) {
    if (file.httpfs_client != nullptr && file.httpfs_handle >= 0) file.httpfs_client->set_handle_file_size(file.httpfs_handle, size);
    if (file.httpfs_key.empty() || file.httpfs_client != g_httpfs_client.load(std::memory_order_acquire)) {
        return;
    }
    HttpfsSizeCache& cache = httpfs_size_cache();
    std::unique_lock<playgta6::os::SrwLock> lock(cache.mutex);
    cache.sizes[file.httpfs_key] = size;
}

bool resolve_httpfs_file_size_locked(FileObject& file, uint64_t& out_size) {
    if (file.has_cached_size) {
        out_size = file.cached_size;
        return true;
    }
    if (file.httpfs_client == nullptr || file.httpfs_handle < 0) {
        return false;
    }
    if (!file.httpfs_key.empty() && lookup_httpfs_size(file.httpfs_key, out_size)) {
        file.cached_size = out_size;
        file.has_cached_size = true;
        file.httpfs_client->set_handle_file_size(file.httpfs_handle, out_size);
        return true;
    }

    // Fast path: 1-roundtrip HTTPFS Stat (served from io_worker's in-memory manifest with zero
    // network fetches), avoiding ~40-60 sequential 1-byte ReadAt binary-search probes per archive.
    if (!file.httpfs_key.empty()) {
        const int64_t st_size = file.httpfs_client->stat(file.httpfs_key);
        if (st_size >= 0) {
            const uint64_t resolved = static_cast<uint64_t>(st_size);
            file.cached_size = resolved;
            file.has_cached_size = true;
            out_size = resolved;
            remember_httpfs_size(file, resolved);
            return true;
        }
    }

    uint8_t probe = 0;
    const int64_t first = file.httpfs_client->read(file.httpfs_handle, 0, &probe, 1);
    if (first < 0) {
        return false;
    }
    if (first == 0) {
        file.cached_size = 0;
        file.has_cached_size = true;
        out_size = 0;
        remember_httpfs_size(file, 0);
        return true;
    }

    // Exponential probing followed by binary search to find exact EOF in O(log N) probes.
    uint64_t lo = 1;
    uint64_t hi = 64;
    while (true) {
        const int64_t r = file.httpfs_client->read(file.httpfs_handle, hi, &probe, 1);
        if (r < 0) {
            return false;
        }
        if (r == 0) {
            break;
        }
        lo = hi + 1;
        if (hi > (std::numeric_limits<uint64_t>::max() / 2)) {
            return false;
        }
        hi *= 2;
    }

    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        const int64_t r = file.httpfs_client->read(file.httpfs_handle, mid, &probe, 1);
        if (r < 0) {
            return false;
        }
        if (r > 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    file.cached_size = lo;
    file.has_cached_size = true;
    out_size = lo;
    remember_httpfs_size(file, lo);
    return true;
}

Handle create_file_impl_inner(std::string_view raw_path,
                        uint32_t desired_access,
                        uint32_t creation_disposition,
                        uint32_t flags_and_attributes,
                        audio_files::Outcome& outcome) {
    outcome = audio_files::Outcome::Failed;  // only the miss sites below downgrade it
    if (raw_path.empty()) {
        SetLastError(ERROR_PATH_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    }

    bool is_userdata = false;
    const std::string normalized = normalize_path(raw_path, &is_userdata);
    if (normalized.empty()) {
        SetLastError(ERROR_PATH_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    }

    if (is_userdata) {
        auto& overlay = userdata_overlay();
        std::lock_guard<std::mutex> lock(overlay.mutex);
        if (overlay.dirs.count(normalized) != 0) {
            SetLastError(ERROR_ACCESS_DENIED);
            return INVALID_HANDLE_VALUE;
        }
        auto it = overlay.files.find(normalized);
        const bool exists = (it != overlay.files.end());

        switch (creation_disposition) {
            case CREATE_NEW:
                if (exists) {
                    SetLastError(ERROR_FILE_EXISTS);
                    return INVALID_HANDLE_VALUE;
                }
                overlay.files.emplace(normalized, std::vector<uint8_t>{});
                stamp_locked(overlay, normalized, true);
                SetLastError(ERROR_SUCCESS);
                break;

            case CREATE_ALWAYS:
                overlay.files[normalized].clear();
                stamp_locked(overlay, normalized, !exists);
                SetLastError(exists ? ERROR_ALREADY_EXISTS : ERROR_SUCCESS);
                break;

            case OPEN_EXISTING:
                if (!exists) {
                    outcome = audio_files::Outcome::NotFound;
                    SetLastError(ERROR_FILE_NOT_FOUND);
                    return INVALID_HANDLE_VALUE;
                }
                SetLastError(ERROR_SUCCESS);
                break;

            case OPEN_ALWAYS:
                if (!exists) {
                    overlay.files.emplace(normalized, std::vector<uint8_t>{});
                    stamp_locked(overlay, normalized, true);
                    SetLastError(ERROR_SUCCESS);
                } else {
                    SetLastError(ERROR_ALREADY_EXISTS);
                }
                break;

            case TRUNCATE_EXISTING:
                if (!exists) {
                    outcome = audio_files::Outcome::NotFound;
                    SetLastError(ERROR_FILE_NOT_FOUND);
                    return INVALID_HANDLE_VALUE;
                }
                if (!has_write_access(desired_access)) {
                    SetLastError(ERROR_ACCESS_DENIED);
                    return INVALID_HANDLE_VALUE;
                }
                it->second.clear();
                stamp_locked(overlay, normalized, false);
                SetLastError(ERROR_SUCCESS);
                break;

            default:
                SetLastError(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
        }

        auto file = std::make_shared<FileObject>();
        file->is_userdata = true;
        file->is_overlapped = (flags_and_attributes & FILE_FLAG_OVERLAPPED) != 0u;
        file->desired_access = desired_access;
        file->userdata_key = normalized;
        return handle_table().insert(KernelObjectKind::File, std::move(file));
    }

    // Read-only HTTPFS asset path.
    if (has_write_access(desired_access) ||
        creation_disposition == CREATE_NEW ||
        creation_disposition == CREATE_ALWAYS ||
        creation_disposition == TRUNCATE_EXISTING) {
        SetLastError(ERROR_ACCESS_DENIED);
        return INVALID_HANDLE_VALUE;
    }
    if (creation_disposition != OPEN_EXISTING && creation_disposition != OPEN_ALWAYS) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    }

    HttpfsMailboxClient* client = get_httpfs_client();
    if (client == nullptr) {
        SetLastError(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    }

    const int32_t hfs_handle = client->open(normalized);
    if (hfs_handle < 0) {
        outcome = audio_files::Outcome::NotFound;
        SetLastError(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    }

    auto file = std::make_shared<FileObject>();
    file->is_userdata = false;
    file->is_overlapped = (flags_and_attributes & FILE_FLAG_OVERLAPPED) != 0u;
    file->desired_access = desired_access;
    file->httpfs_client = client;
    file->httpfs_handle = hfs_handle;
    file->httpfs_key = normalized;
    if (uint64_t sz = 0; lookup_httpfs_size(normalized, sz)) {
        file->cached_size = sz; file->has_cached_size = true; client->set_handle_file_size(hfs_handle, sz);
    }
    SetLastError(ERROR_SUCCESS);
    return handle_table().insert(KernelObjectKind::File, std::move(file));
}

bool audio_trace_enabled();

Handle create_file_impl(std::string_view raw_path,
                        uint32_t desired_access,
                        uint32_t creation_disposition,
                        uint32_t flags_and_attributes) {
    audio_files::Outcome outcome = audio_files::Outcome::Failed;
    const Handle h =
        create_file_impl_inner(raw_path, desired_access, creation_disposition, flags_and_attributes, outcome);
    if (h != INVALID_HANDLE_VALUE) outcome = audio_files::Outcome::Ok;
    audio_files::stats().record(raw_path, outcome);
    // PG6_AUDIO_TRACE=1: every open of a path naming audio, with the key it resolved to.
    if (audio_trace_enabled() && audio_files::path_names_audio(raw_path)) {
        static std::atomic<uint32_t> lines{0};
        if (lines.fetch_add(1) < 400) {
            const uint32_t err = h == INVALID_HANDLE_VALUE ? GetLastError() : 0;
            std::fprintf(stderr, "audio-trace: CreateFile '%.*s' -> key '%s' access 0x%x disp %u: %s (error %u)\n",
                         static_cast<int>(raw_path.size()), raw_path.data(), normalize_path(raw_path).c_str(),
                         desired_access, creation_disposition, h == INVALID_HANDLE_VALUE ? "failed" : "ok", err);
            if (h == INVALID_HANDLE_VALUE) SetLastError(err);
        }
    }
    return h;
}

}  // namespace

// ---------------------------------------------------------------------------
// Injectable backends & overlay helpers
// ---------------------------------------------------------------------------

std::atomic<bool> g_process_shared_zone{true};  // set_process_shared_zone

void set_process_shared_zone(bool on) {
    g_process_shared_zone.store(on, std::memory_order_relaxed);
}

VirtualMemoryArena& default_vmem_arena() {
    // The process guest address space: identity-mapped where the platform allows it, and the
    // translation base lifted code uses unless set_vmem_arena() installs another arena.
    struct ProcessArena {
        VirtualMemoryArena arena{kDefaultArenaBase, kProcessGuestSpaceSize, ArenaPlacement::PreferIdentity,
                                 g_process_shared_zone.load(std::memory_order_relaxed) ? kProcessSharedZoneSize : 0};
        ProcessArena() {
            if (g_vmem_arena.load(std::memory_order_acquire) == nullptr) {
                publish_guest_address_space(arena);
            }
        }
    };
    static ProcessArena instance;
    return instance.arena;
}

void set_vmem_arena(VirtualMemoryArena* arena) {
    g_vmem_arena.store(arena, std::memory_order_release);
    publish_guest_address_space(arena != nullptr ? *arena : default_vmem_arena());
}

VirtualMemoryArena* get_vmem_arena() {
    VirtualMemoryArena* arena = g_vmem_arena.load(std::memory_order_acquire);
    return arena != nullptr ? arena : &default_vmem_arena();
}

TlsTable& default_tls_table() {
    static TlsTable table;
    return table;
}

void set_tls_table(TlsTable* table) {
    g_tls_table.store(table, std::memory_order_release);
}

TlsTable* get_tls_table() {
    TlsTable* table = g_tls_table.load(std::memory_order_acquire);
    return table != nullptr ? table : &default_tls_table();
}

void set_httpfs_client(HttpfsMailboxClient* client) {
    HttpfsSizeCache& cache = httpfs_size_cache();
    std::unique_lock<playgta6::os::SrwLock> lock(cache.mutex);
    // Seqlock-style generation: odd during transition, even once the new client is visible.
    g_httpfs_client_generation.fetch_add(1, std::memory_order_acq_rel);
    cache.sizes.clear();
    if (client != nullptr) client->clear_block_cache();
    g_httpfs_client.store(client, std::memory_order_release);
    g_httpfs_client_generation.fetch_add(1, std::memory_order_acq_rel);
}

HttpfsMailboxClient* get_httpfs_client() {
    return g_httpfs_client.load(std::memory_order_acquire);
}

uint64_t httpfs_client_generation() {
    return g_httpfs_client_generation.load(std::memory_order_acquire);
}

Handle insert_dispatcher_object(std::shared_ptr<DispatcherObject> object) {
    if (!object) {
        return kNullHandle;
    }
    return handle_table().insert(KernelObjectKind::Dispatcher, std::move(object));
}

Handle insert_opaque_object(uint32_t tag, std::shared_ptr<void> payload) {
    return handle_table().insert(KernelObjectKind::Opaque, std::move(payload), tag);
}

std::shared_ptr<void> lookup_opaque_object(Handle handle, uint32_t tag) {
    return handle_table().lookup_opaque(handle, tag);
}

std::shared_ptr<void> remove_opaque_object(Handle handle, uint32_t tag) {
    return handle_table().remove_opaque(handle, tag);
}

std::shared_ptr<DispatcherObject> lookup_dispatcher_object(Handle handle) {
    return handle_table().lookup_typed<DispatcherObject>(handle, KernelObjectKind::Dispatcher);
}

void clear_userdata_overlay() {
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    overlay.files.clear();
    overlay.dirs.clear();
    overlay.meta.clear();
}

bool userdata_file_exists(std::string_view path) {
    bool is_ud = false;
    const std::string key = normalize_path(path, &is_ud);
    if (!is_ud || key.empty()) {
        return false;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    return overlay.files.find(key) != overlay.files.end();
}

bool read_userdata_file(std::string_view path, std::vector<uint8_t>& out) {
    bool is_ud = false;
    const std::string key = normalize_path(path, &is_ud);
    if (!is_ud || key.empty()) {
        return false;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    auto it = overlay.files.find(key);
    if (it == overlay.files.end()) {
        return false;
    }
    out = it->second;
    return true;
}

bool userdata_file_size(std::string_view path, uint64_t* size) {
    bool is_ud = false;
    const std::string key = normalize_path(path, &is_ud);
    if (!is_ud || key.empty()) {
        return false;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    auto it = overlay.files.find(key);
    if (it == overlay.files.end()) {
        return false;
    }
    if (size != nullptr) {
        *size = it->second.size();
    }
    return true;
}

bool read_userdata_range(std::string_view path, uint64_t offset, void* dst, size_t len) {
    bool is_ud = false;
    const std::string key = normalize_path(path, &is_ud);
    if (!is_ud || key.empty()) {
        return false;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    auto it = overlay.files.find(key);
    if (it == overlay.files.end() || offset > it->second.size() || len > it->second.size() - offset) {
        return false;
    }
    if (len != 0) {
        std::memcpy(dst, it->second.data() + offset, len);
    }
    return true;
}

void write_userdata_file(std::string_view path, std::vector<uint8_t> data) {
    bool is_ud = false;
    const std::string key = normalize_path(path, &is_ud);
    if (!is_ud || key.empty()) {
        return;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    const bool existed = overlay.files.find(key) != overlay.files.end();
    overlay.files[key] = std::move(data);
    stamp_locked(overlay, key, !existed);
}

// ---------------------------------------------------------------------------
// Virtual filesystem seam (O15): directories, timestamps, attributes on the /userdata overlay
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kErrDirNotEmpty = 145u;
constexpr uint32_t kErrDirectory = 267u;
constexpr uint32_t kFileAttrReadOnly = 0x1u;
constexpr uint32_t kSettableAttrMask = 0x1u | 0x2u | 0x4u | 0x20u | 0x100u | 0x2000u;

bool is_userdata_key(std::string_view key) {
    constexpr std::string_view root = "/userdata";
    return key.size() >= root.size() && key.compare(0, root.size(), root) == 0 &&
           (key.size() == root.size() || key[root.size()] == '/');
}

// overlay.mutex held. ERROR_FILE_NOT_FOUND when the parent exists, else ERROR_PATH_NOT_FOUND.
uint32_t missing_error_locked(const UserdataOverlay& overlay, const std::string& key) {
    const std::string parent = parent_key(key);
    if (!parent.empty() && is_userdata_key(parent) && dir_exists_locked(overlay, parent) &&
        overlay.files.find(parent) == overlay.files.end()) {
        return ERROR_FILE_NOT_FOUND;
    }
    return ERROR_PATH_NOT_FOUND;
}

// overlay.mutex held; the entry must exist.
void fill_entry_locked(UserdataOverlay& overlay,
                       const std::string& key,
                       bool is_dir,
                       UserdataEntry* out) {
    UserdataMeta& m = overlay.meta[key];
    if (m.created == 0) {
        const uint64_t now = now_filetime_ticks();
        m.created = m.accessed = m.written = now;
    }
    out->is_directory = is_dir;
    out->size = 0;
    if (!is_dir) {
        out->size = overlay.files.find(key)->second.size();
    }
    out->created = m.created;
    out->accessed = m.accessed;
    out->written = m.written;
    out->attributes = m.attributes;
}

}  // namespace

uint32_t userdata_stat(std::string_view key_view, UserdataEntry* out) {
    const std::string key(key_view);
    if (out == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    *out = UserdataEntry{};
    if (!is_userdata_key(key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    if (overlay.files.find(key) != overlay.files.end()) {
        fill_entry_locked(overlay, key, false, out);
        return ERROR_SUCCESS;
    }
    if (dir_exists_locked(overlay, key)) {
        fill_entry_locked(overlay, key, true, out);
        return ERROR_SUCCESS;
    }
    return missing_error_locked(overlay, key);
}

uint32_t userdata_create_directory(std::string_view key_view) {
    const std::string key(key_view);
    if (!is_userdata_key(key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    if (overlay.files.find(key) != overlay.files.end() || dir_exists_locked(overlay, key)) {
        return ERROR_ALREADY_EXISTS;
    }
    const std::string parent = parent_key(key);
    if (overlay.files.find(parent) != overlay.files.end() || !dir_exists_locked(overlay, parent)) {
        return ERROR_PATH_NOT_FOUND;
    }
    overlay.dirs.insert(key);
    stamp_locked(overlay, key, true);
    return ERROR_SUCCESS;
}

uint32_t userdata_remove_directory(std::string_view key_view) {
    const std::string key(key_view);
    if (!is_userdata_key(key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    if (overlay.files.find(key) != overlay.files.end()) {
        return kErrDirectory;
    }
    if (!dir_exists_locked(overlay, key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    if (key == kUserdataRoot) {
        return ERROR_ACCESS_DENIED;
    }
    const std::string prefix = key + "/";
    for (const auto& kv : overlay.files) {
        if (kv.first.compare(0, prefix.size(), prefix) == 0) {
            return kErrDirNotEmpty;
        }
    }
    for (const auto& d : overlay.dirs) {
        if (d.compare(0, prefix.size(), prefix) == 0) {
            return kErrDirNotEmpty;
        }
    }
    overlay.dirs.erase(key);
    overlay.meta.erase(key);
    return ERROR_SUCCESS;
}

uint32_t userdata_delete_file(std::string_view key_view) {
    const std::string key(key_view);
    if (!is_userdata_key(key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    auto it = overlay.files.find(key);
    if (it == overlay.files.end()) {
        return dir_exists_locked(overlay, key) ? ERROR_ACCESS_DENIED
                                               : missing_error_locked(overlay, key);
    }
    auto mit = overlay.meta.find(key);
    if (mit != overlay.meta.end() && (mit->second.attributes & kFileAttrReadOnly) != 0) {
        return ERROR_ACCESS_DENIED;
    }
    overlay.files.erase(it);
    overlay.meta.erase(key);
    return ERROR_SUCCESS;
}

uint32_t userdata_list_directory(std::string_view key_view, std::vector<UserdataEntry>* out) {
    const std::string key(key_view);
    if (out == nullptr) {
        return ERROR_INVALID_PARAMETER;
    }
    out->clear();
    if (!is_userdata_key(key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    if (overlay.files.find(key) != overlay.files.end() || !dir_exists_locked(overlay, key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    const std::string prefix = key + "/";
    std::map<std::string, bool> children;  // name -> is_directory (sorted by name)
    for (const auto& kv : overlay.files) {
        if (kv.first.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        const std::string rest = kv.first.substr(prefix.size());
        const size_t slash = rest.find('/');
        if (slash == std::string::npos) {
            children[rest] = false;
        } else {
            children[rest.substr(0, slash)] = true;
        }
    }
    for (const auto& d : overlay.dirs) {
        if (d.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        const std::string rest = d.substr(prefix.size());
        const size_t slash = rest.find('/');
        children[slash == std::string::npos ? rest : rest.substr(0, slash)] = true;
    }
    for (const auto& child : children) {
        UserdataEntry entry;
        fill_entry_locked(overlay, prefix + child.first, child.second, &entry);
        entry.name = child.first;
        out->push_back(std::move(entry));
    }
    return ERROR_SUCCESS;
}

uint32_t userdata_rename(std::string_view from_view,
                         std::string_view to_view,
                         bool replace_existing) {
    const std::string from(from_view);
    const std::string to(to_view);
    if (!is_userdata_key(from) || !is_userdata_key(to) || from == kUserdataRoot ||
        to == kUserdataRoot) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    const bool from_is_file = overlay.files.find(from) != overlay.files.end();
    if (!from_is_file && !dir_exists_locked(overlay, from)) {
        return missing_error_locked(overlay, from);
    }
    if (from == to) {
        return ERROR_SUCCESS;
    }
    const std::string to_parent = parent_key(to);
    if (overlay.files.find(to_parent) != overlay.files.end() ||
        !dir_exists_locked(overlay, to_parent)) {
        return ERROR_PATH_NOT_FOUND;
    }
    const bool to_is_file = overlay.files.find(to) != overlay.files.end();
    const bool to_is_dir = !to_is_file && dir_exists_locked(overlay, to);
    if (to_is_file || to_is_dir) {
        if (!replace_existing) {
            return ERROR_ALREADY_EXISTS;
        }
        if (!from_is_file || to_is_dir) {
            return ERROR_ACCESS_DENIED;  // replacing is only defined for file over file
        }
    }
    if (!from_is_file && to.compare(0, from.size() + 1, from + "/") == 0) {
        return ERROR_INVALID_PARAMETER;  // directory into itself
    }

    if (from_is_file) {
        auto node = overlay.files.extract(from);
        overlay.files.erase(to);
        node.key() = to;
        overlay.files.insert(std::move(node));
        auto mit = overlay.meta.find(from);
        if (mit != overlay.meta.end()) {
            const UserdataMeta m = mit->second;
            overlay.meta.erase(mit);
            overlay.meta[to] = m;
        }
        return ERROR_SUCCESS;
    }

    const std::string from_prefix = from + "/";
    auto rekey = [&](const std::string& old_key) { return to + old_key.substr(from.size()); };
    std::vector<std::string> moved_files;
    for (const auto& kv : overlay.files) {
        if (kv.first.compare(0, from_prefix.size(), from_prefix) == 0) {
            moved_files.push_back(kv.first);
        }
    }
    for (const auto& old_key : moved_files) {
        auto node = overlay.files.extract(old_key);
        node.key() = rekey(old_key);
        overlay.files.insert(std::move(node));
    }
    std::vector<std::string> moved_dirs;
    for (const auto& d : overlay.dirs) {
        if (d == from || d.compare(0, from_prefix.size(), from_prefix) == 0) {
            moved_dirs.push_back(d);
        }
    }
    for (const auto& d : moved_dirs) {
        overlay.dirs.erase(d);
        overlay.dirs.insert(rekey(d));
    }
    std::vector<std::string> moved_meta;
    for (const auto& kv : overlay.meta) {
        if (kv.first == from || kv.first.compare(0, from_prefix.size(), from_prefix) == 0) {
            moved_meta.push_back(kv.first);
        }
    }
    for (const auto& old_key : moved_meta) {
        const UserdataMeta m = overlay.meta[old_key];
        overlay.meta.erase(old_key);
        overlay.meta[rekey(old_key)] = m;
    }
    overlay.dirs.insert(to);  // the moved directory keeps existing even when it ends up empty
    return ERROR_SUCCESS;
}

uint32_t userdata_set_times(std::string_view key_view,
                            const uint64_t* created,
                            const uint64_t* accessed,
                            const uint64_t* written) {
    const std::string key(key_view);
    if (!is_userdata_key(key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    const bool is_file = overlay.files.find(key) != overlay.files.end();
    if (!is_file && !dir_exists_locked(overlay, key)) {
        return missing_error_locked(overlay, key);
    }
    UserdataEntry unused;
    fill_entry_locked(overlay, key, !is_file, &unused);  // materializes the meta record
    UserdataMeta& m = overlay.meta[key];
    if (created != nullptr) {
        m.created = *created;
    }
    if (accessed != nullptr) {
        m.accessed = *accessed;
    }
    if (written != nullptr) {
        m.written = *written;
    }
    return ERROR_SUCCESS;
}

uint32_t userdata_set_attributes(std::string_view key_view, uint32_t attributes) {
    const std::string key(key_view);
    if (!is_userdata_key(key)) {
        return ERROR_PATH_NOT_FOUND;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    const bool is_file = overlay.files.find(key) != overlay.files.end();
    if (!is_file && !dir_exists_locked(overlay, key)) {
        return missing_error_locked(overlay, key);
    }
    UserdataEntry unused;
    fill_entry_locked(overlay, key, !is_file, &unused);
    // Only explicit attribute bits are stored; FILE_ATTRIBUTE_NORMAL (0x80) is the "none set"
    // marker so a later query can tell it from a never-touched entry.
    uint32_t stored = attributes & kSettableAttrMask;
    if (stored == 0) {
        stored = 0x80u;
    }
    overlay.meta[key].attributes = stored;
    return ERROR_SUCCESS;
}

uint64_t userdata_total_bytes() {
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> lock(overlay.mutex);
    uint64_t total = 0;
    for (const auto& kv : overlay.files) {
        total += kv.second.size();
    }
    return total;
}

bool query_file_handle(Handle handle, FileHandleInfo* out) {
    if (out == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    *out = FileHandleInfo{};
    auto file = handle_table().lookup_typed<FileObject>(handle, KernelObjectKind::File);
    if (!file) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    std::shared_lock<playgta6::os::SrwLock> lock(file->mutex);
    out->is_userdata = file->is_userdata;
    out->desired_access = file->desired_access;
    out->cursor = file->cursor.load(std::memory_order_relaxed);
    out->userdata_key = file->userdata_key;
    return true;
}

bool set_end_of_file_at_cursor(Handle handle) {
    auto file = handle_table().lookup_typed<FileObject>(handle, KernelObjectKind::File);
    if (!file) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    std::unique_lock<playgta6::os::SrwLock> lock(file->mutex);
    if (!file->is_userdata || !has_write_access(file->desired_access)) {
        SetLastError(ERROR_ACCESS_DENIED);
        return false;
    }
    // Zero-extension is bounded so a hostile seek position cannot exhaust host memory.
    constexpr uint64_t kMaxUserdataFileBytes = 1ull << 32;
    const uint64_t cursor = file->cursor.load(std::memory_order_relaxed);
    if (cursor > kMaxUserdataFileBytes) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return false;
    }
    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> ud_lock(overlay.mutex);
    auto it = overlay.files.find(file->userdata_key);
    if (it == overlay.files.end()) {
        SetLastError(ERROR_FILE_NOT_FOUND);
        return false;
    }
    it->second.resize(static_cast<size_t>(cursor), 0);
    stamp_locked(overlay, file->userdata_key, false);
    return true;
}

std::string utf16_to_utf8(const char16_t* src) {
    if (src == nullptr) {
        return {};
    }
    std::string out;
    for (size_t i = 0; src[i] != 0; ++i) {
        const uint16_t unit = static_cast<uint16_t>(src[i]);
        if (unit >= 0xD800u && unit <= 0xDBFFu) {
            const uint16_t next = static_cast<uint16_t>(src[i + 1]);
            if (next >= 0xDC00u && next <= 0xDFFFu) {
                const uint32_t cp =
                    0x10000u + ((static_cast<uint32_t>(unit - 0xD800u) << 10) |
                                static_cast<uint32_t>(next - 0xDC00u));
                append_utf8(out, cp);
                ++i;
            } else {
                append_utf8(out, 0xFFFDu);
            }
        } else if (unit >= 0xDC00u && unit <= 0xDFFFu) {
            append_utf8(out, 0xFFFDu);
        } else {
            append_utf8(out, unit);
        }
    }
    return out;
}

std::string normalize_path(std::string_view raw_path, bool* is_userdata) {
    if (is_userdata != nullptr) {
        *is_userdata = false;
    }
    if (raw_path.empty()) {
        return {};
    }

    auto is_sep = [](char c) { return c == '/' || c == '\\'; };
    const size_t n = raw_path.size();
    size_t pos = 0;

    // Strip Win32 extended-length or device prefix (\\?\ or \\.\).
    if (n >= 4 && is_sep(raw_path[0]) && is_sep(raw_path[1]) &&
        (raw_path[2] == '?' || raw_path[2] == '.') && is_sep(raw_path[3])) {
        pos = 4;
    }

    // Strip Windows / Xbox drive prefixes such as G:\, D:\, T:\, C:\.
    if (pos + 2 <= n &&
        std::isalpha(static_cast<unsigned char>(raw_path[pos])) &&
        raw_path[pos + 1] == ':') {
        pos += 2;
        if (pos < n && is_sep(raw_path[pos])) {
            ++pos;
        }
    }

    // Parse into normalized path segments (collapsing duplicate slashes, '.', and '..') without
    // temporary heap allocations in the common <= 16-segment case.
    constexpr size_t kStackSegs = 16;
    std::string_view stack_segs[kStackSegs];
    size_t seg_count = 0;
    std::vector<std::string_view> heap_segs;
    auto push_seg = [&](std::string_view seg) {
        if (!heap_segs.empty()) {
            heap_segs.push_back(seg);
        } else if (seg_count < kStackSegs) {
            stack_segs[seg_count++] = seg;
        } else {
            heap_segs.reserve(kStackSegs * 2);
            heap_segs.assign(stack_segs, stack_segs + seg_count);
            heap_segs.push_back(seg);
        }
    };
    auto pop_seg = [&]() {
        if (!heap_segs.empty()) {
            heap_segs.pop_back();
        } else if (seg_count > 0) {
            --seg_count;
        }
    };

    while (pos < n) {
        while (pos < n && is_sep(raw_path[pos])) {
            ++pos;
        }
        if (pos >= n) {
            break;
        }
        size_t end = pos;
        while (end < n && !is_sep(raw_path[end])) {
            ++end;
        }
        const std::string_view seg = raw_path.substr(pos, end - pos);
        pos = end;

        if (seg.empty() || seg == ".") {
            continue;
        }
        if (seg == "..") {
            pop_seg();
            continue;
        }
        push_seg(seg);
    }

    const std::string_view* segs = heap_segs.empty() ? stack_segs : heap_segs.data();
    const size_t count = heap_segs.empty() ? seg_count : heap_segs.size();
    if (count == 0) {
        return {};
    }

    if (equals_ascii_ci(segs[0], "userdata")) {
        if (count < 2) {
            return {};
        }
        if (is_userdata != nullptr) {
            *is_userdata = true;
        }
        size_t total_len = 9;  // "/userdata"
        for (size_t i = 1; i < count; ++i) {
            total_len += 1 + segs[i].size();
        }
        std::string result;
        result.reserve(total_len);
        result.append("/userdata");
        for (size_t i = 1; i < count; ++i) {
            result.push_back('/');
            result.append(segs[i]);
        }
        return result;
    }

    size_t total_len = count - 1;
    for (size_t i = 0; i < count; ++i) {
        total_len += segs[i].size();
    }
    std::string result;
    result.reserve(total_len);
    for (size_t i = 0; i < count; ++i) {
        if (i > 0) {
            result.push_back('/');
        }
        result.append(segs[i]);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Virtual memory shims
// ---------------------------------------------------------------------------

namespace {

// O31: a range touching the translated CPU window (os/guest_window.h) is XMem's: its pages are
// mapped through the window table, not the arena (which only holds a no-access reservation over
// the range natively, or nothing in the browser). VirtualAlloc / VirtualProtect / VirtualFree
// there would act on that reservation instead, so they are refused.
// O37: the arena VA behind a window VA of a runtime-owned range (the XMem layer's physical-page
// reservations handed out at window ranges); any other address as it is.
uint64_t unmirror_va(uint64_t address) {
    if (void* h = guest_window::runtime_range_host(address)) {
        return get_vmem_arena()->guest_address(h);
    }
    return address;
}

bool touches_translated_window(uint64_t address, uint64_t size) {
    if (!guest_window::enabled()) {
        return false;
    }
    const uint64_t end = size == 0 || address > UINT64_MAX - size ? address + 1 : address + size;
    return address < guest_window::kWindowBase + guest_window::kWindowMaxSize && end > guest_window::kWindowBase;
}

}  // namespace

uint64_t VirtualAlloc(uint64_t address,
                      uint64_t size,
                      uint32_t allocation_type,
                      uint32_t protect) {
    PageProtect pp = PageProtect::NoAccess;
    constexpr uint32_t kHintFlags = MEM_TOP_DOWN | MEM_WRITE_WATCH | MEM_LARGE_PAGES;
    constexpr uint32_t kAllowedFlags = MEM_RESERVE | MEM_COMMIT | MEM_RESET | MEM_RESET_UNDO | kHintFlags;
    const uint32_t core_type = allocation_type & ~kHintFlags;
    if (size == 0 || core_type == 0 ||
        (allocation_type & ~kAllowedFlags) != 0 ||
        !to_page_protect(protect, pp)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if ((core_type & (MEM_RESET | MEM_RESET_UNDO)) != 0 &&
        core_type != MEM_RESET && core_type != MEM_RESET_UNDO) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    }

    const uint64_t window_address = address;
    address = unmirror_va(address);
    if (address != 0 && touches_translated_window(address, size)) {
        SetLastError(ERROR_INVALID_ADDRESS);
        return 0;
    }
    uint64_t result = get_vmem_arena()->virtual_alloc(address, size, core_type, pp);
    if (result != 0 && window_address != address) {
        result = window_address - address + result;  // the title's form of the address
    }
    if (result == 0) {
        SetLastError((core_type == MEM_RESET || core_type == MEM_RESET_UNDO)
                         ? ERROR_INVALID_PARAMETER
                         : ERROR_NOT_ENOUGH_MEMORY);
    }
    return result;
}

bool VirtualProtect(uint64_t address,
                    uint64_t size,
                    uint32_t new_protect,
                    uint32_t* old_protect) {
    PageProtect pp = PageProtect::NoAccess;
    if (size == 0 || !to_page_protect(new_protect, pp)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }

    address = unmirror_va(address);
    if (touches_translated_window(address, size)) {
        SetLastError(ERROR_INVALID_ADDRESS);
        return false;
    }
    PageProtect prev = PageProtect::NoAccess;
    const bool ok = get_vmem_arena()->protect(address, size, pp, &prev);
    if (!ok) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    if (old_protect != nullptr) {
        *old_protect = static_cast<uint32_t>(prev);
    }
    return true;
}

void set_virtual_free_hook(VirtualFreeHook hook) {
    g_virtual_free_hook.store(hook, std::memory_order_release);
}

bool VirtualFree(uint64_t address, uint64_t size, uint32_t free_type) {
    // MEM_RELEASE may carry MEM_PRESERVE_PLACEHOLDER (split / back to a placeholder) or
    // MEM_COALESCE_PLACEHOLDERS; the arena implements both.
    if (free_type != MEM_DECOMMIT && free_type != MEM_RELEASE &&
        free_type != (MEM_RELEASE | kMemPreservePlaceholder) &&
        free_type != (MEM_RELEASE | kMemCoalescePlaceholders)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    address = unmirror_va(address);
    if (touches_translated_window(address, size)) {
        SetLastError(ERROR_INVALID_ADDRESS);
        return false;
    }
    if (VirtualFreeHook hook = g_virtual_free_hook.load(std::memory_order_acquire)) {
        bool handled = false;
        const bool hook_ok = hook(address, size, free_type, &handled);
        if (handled) {
            if (!hook_ok) {
                SetLastError(ERROR_INVALID_PARAMETER);
            }
            return hook_ok;
        }
    }
    const bool ok = get_vmem_arena()->virtual_free(address, size, free_type);
    if (!ok) {
        SetLastError(ERROR_INVALID_PARAMETER);
    }
    return ok;
}

size_t VirtualQuery(uint64_t address, MemoryBasicInformation* buffer, size_t length) {
    if (buffer == nullptr || length < sizeof(MemoryBasicInformation)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return 0;
    }

    const uint64_t backing = unmirror_va(address);
    MemoryBasicInfo info = get_vmem_arena()->query(backing);
    if (backing != address) {
        // O37: a mirrored reservation reads like its arena reservation, at the title's addresses.
        const uint64_t shift = address - backing;
        info.base_address += shift;
        info.allocation_base += shift;
    }
    xmem_windows::Window phantom;
    xmem_windows::Window window;
    if (guest_window::translated(address) && xmem_windows::find_window(address, 1, &window)) {
        // O31: the translated CPU window: a reservation whose mapped 64 KiB slots read as committed
        // with the window's protection, the rest as reserved. The region runs while the state does.
        const uint64_t slot = address & ~(guest_window::kSlotBytes - 1);
        const bool mapped = guest_window::slot_host(slot) != nullptr;
        uint64_t end = slot + guest_window::kSlotBytes;
        while (end < window.base + window.size && (guest_window::slot_host(end) != nullptr) == mapped) {
            end += guest_window::kSlotBytes;
        }
        info.base_address = address & ~(kPageSize - 1);
        info.allocation_base = window.base;
        info.region_size = end - info.base_address;
        info.state = mapped ? MemState::Commit : MemState::Reserve;
        PageProtect window_protect = PageProtect::ReadWrite;
        to_page_protect(window.protect, window_protect);
        info.protect = mapped ? window_protect : PageProtect::NoAccess;
        info.allocation_protect = window_protect;
    }
    if (info.state == MemState::Free && xmem_windows::is_phantom(address) &&
        xmem_windows::find_window(address, 1, &phantom)) {
        // O27: a GPU window placed outside the guest pool reads as a no-access reservation.
        info.base_address = address & ~(kPageSize - 1);
        info.allocation_base = phantom.base;
        info.region_size = phantom.base + phantom.size - info.base_address;
        info.state = MemState::Reserve;
        info.protect = PageProtect::NoAccess;
        info.allocation_protect = PageProtect::NoAccess;
    }
    buffer->base_address = info.base_address;
    buffer->allocation_base = info.allocation_base;
    buffer->allocation_protect = static_cast<uint32_t>(info.allocation_protect);
    buffer->partition_id = 0;
    buffer->region_size = info.region_size;
    buffer->state = static_cast<uint32_t>(info.state);
    buffer->protect = static_cast<uint32_t>(info.protect);
    buffer->type = (info.state == MemState::Free) ? 0u : MEM_PRIVATE;
    return sizeof(MemoryBasicInformation);
}

// ---------------------------------------------------------------------------
// Threading & TLS shims
// ---------------------------------------------------------------------------

uint32_t TlsAlloc() {
    const uint32_t idx = get_tls_table()->tls_alloc();
    if (idx == TLS_OUT_OF_INDEXES) {
        SetLastError(ERROR_NO_MORE_ITEMS);
    }
    return idx;
}

bool TlsFree(uint32_t tls_index) {
    const bool ok = get_tls_table()->tls_free(tls_index);
    if (!ok) {
        SetLastError(ERROR_INVALID_PARAMETER);
    }
    return ok;
}

void* TlsGetValue(uint32_t tls_index) {
    if (tls_index >= TlsTable::kMaxSlots) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    void* val = get_tls_table()->tls_get(tls_index);
    SetLastError(ERROR_SUCCESS);
    return val;
}

bool TlsSetValue(uint32_t tls_index, void* value) {
    const bool ok = get_tls_table()->tls_set(tls_index, value);
    if (!ok) {
        SetLastError(ERROR_INVALID_PARAMETER);
    }
    return ok;
}

namespace {

// Sharded host-side SRWLock table keyed by canonical sync key (`window_va | kSyncKeyWindowTag`
// when `guest_window::enabled()` and the lock resides in the translated window or an active bounce
// copy, or raw pointer when misaligned). Properly aligned flat/host SRWLOCKs execute directly
// in-place on `Pg6SrwLock::reserved` with zero locks, zero hash lookups, and zero heap allocations.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
struct alignas(64) SrwShard {
    std::mutex mutex;
    std::unordered_map<uint64_t, std::unique_ptr<playgta6::os::SrwLock>> locks;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

constexpr size_t kSrwShardCount = 64;

playgta6::os::SrwLock& srw_lock_for_key_slow(uint64_t key) {
    static auto* shards = new std::array<SrwShard, kSrwShardCount>();
    const size_t idx = static_cast<size_t>(((key >> 3) ^ (key >> 9)) & (kSrwShardCount - 1));
    SrwShard& shard = (*shards)[idx];
    std::lock_guard<std::mutex> guard(shard.mutex);
    std::unique_ptr<playgta6::os::SrwLock>& entry = shard.locks[key];
    if (!entry) {
        entry = std::make_unique<playgta6::os::SrwLock>();
    }
    return *entry;
}

// SRWLOCK has no delete API, so entries live forever and a per-thread direct-mapped cache skips
// the shard mutex and hash lookup on steady-state guest-window / misaligned calls.
struct SrwCacheSlot {
    uint64_t key = 0;
    playgta6::os::SrwLock* lock = nullptr;
};
constexpr size_t kSrwCacheSlots = 64;

playgta6::os::SrwLock& srw_lock_for_key(uint64_t key) {
    thread_local SrwCacheSlot cache[kSrwCacheSlots];
    const size_t idx = static_cast<size_t>(((key >> 3) ^ (key >> 9)) & (kSrwCacheSlots - 1));
    SrwCacheSlot& slot = cache[idx];
    if (slot.key != key || slot.lock == nullptr) [[unlikely]] {
        slot.lock = &srw_lock_for_key_slow(key);
        slot.key = key;
    }
    return *slot.lock;
}

inline bool is_aligned_8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

// Returns 0 when `srw_lock` can safely operate in-place on `Pg6SrwLock::reserved` (flat/host
// memory and 8-byte aligned). Otherwise returns the stable canonical host-table key so guest
// window slot relocations and bounce copies never deadlock or lose wakeups.
inline uint64_t srw_host_table_key(const SrwLock* srw_lock) {
    if (guest_window::enabled()) [[unlikely]] {
        bool is_bounce = false;
        if (const uint64_t va = guest_window::resolve_window_va(srw_lock, &is_bounce); va != 0) {
            if (is_bounce) [[unlikely]] {
                // Host-table locks never mutate the guest SRWLOCK bytes: skip a racy writeback of
                // the stale split-page bounce copy after the lock was handed to another thread.
                guest_window::disarm_bounce_writeback(srw_lock, sizeof(SrwLock));
            }
            return va | guest_window::kSyncKeyWindowTag;
        }
    }
    if (is_aligned_8(srw_lock)) [[likely]] {
        return 0;
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srw_lock));
}

}  // namespace

void InitializeSRWLock(SrwLock* srw_lock) {
    if (srw_lock == nullptr) {
        return;
    }
    if (srw_host_table_key(srw_lock) == 0) [[likely]] {
        std::atomic_ref<uint64_t>(srw_lock->reserved).store(0, std::memory_order_relaxed);
    } else {
        srw_lock->reserved = 0;
        bool is_bounce = false;
        if (const uint64_t va = guest_window::resolve_window_va(srw_lock, &is_bounce); is_bounce) {
            // The bounce writeback is disarmed (see srw_host_table_key): publish the zero now.
            const guest_window::WritePin pin(va, sizeof(SrwLock));
            guest_window::copy_to_guest(va, &srw_lock->reserved, sizeof(srw_lock->reserved));
        }
    }
}

void AcquireSRWLockExclusive(SrwLock* srw_lock) {
    if (srw_lock == nullptr) {
        return;
    }
    if (const uint64_t key = srw_host_table_key(srw_lock); key == 0) [[likely]] {
        if (!playgta6::os::srw_word::try_lock_exclusive(srw_lock->reserved)) [[unlikely]] {
            const ScopedBlockedSync diag(GetCurrentThreadId(), "srw_excl",
                                         static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srw_lock)));
            playgta6::os::srw_word::lock_exclusive(srw_lock->reserved);
        }
    } else {
        playgta6::os::SrwLock& lock = srw_lock_for_key(key);
        if (!lock.try_lock_exclusive()) [[unlikely]] {
            const ScopedBlockedSync diag(GetCurrentThreadId(), "srw_excl", key);
            lock.lock_exclusive();
        }
    }
}

void ReleaseSRWLockExclusive(SrwLock* srw_lock) {
    if (srw_lock == nullptr) {
        return;
    }
    if (const uint64_t key = srw_host_table_key(srw_lock); key == 0) [[likely]] {
        playgta6::os::srw_word::unlock_exclusive(srw_lock->reserved);
    } else {
        srw_lock_for_key(key).unlock_exclusive();
    }
}

void AcquireSRWLockShared(SrwLock* srw_lock) {
    if (srw_lock == nullptr) {
        return;
    }
    if (const uint64_t key = srw_host_table_key(srw_lock); key == 0) [[likely]] {
        if (!playgta6::os::srw_word::try_lock_shared(srw_lock->reserved)) [[unlikely]] {
            const ScopedBlockedSync diag(GetCurrentThreadId(), "srw_shared",
                                         static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srw_lock)));
            playgta6::os::srw_word::lock_shared(srw_lock->reserved);
        }
    } else {
        playgta6::os::SrwLock& lock = srw_lock_for_key(key);
        if (!lock.try_lock_shared()) [[unlikely]] {
            const ScopedBlockedSync diag(GetCurrentThreadId(), "srw_shared", key);
            lock.lock_shared();
        }
    }
}

void ReleaseSRWLockShared(SrwLock* srw_lock) {
    if (srw_lock == nullptr) {
        return;
    }
    if (const uint64_t key = srw_host_table_key(srw_lock); key == 0) [[likely]] {
        playgta6::os::srw_word::unlock_shared(srw_lock->reserved);
    } else {
        srw_lock_for_key(key).unlock_shared();
    }
}

bool TryAcquireSRWLockExclusive(SrwLock* srw_lock) {
    if (srw_lock == nullptr) {
        return false;
    }
    if (const uint64_t key = srw_host_table_key(srw_lock); key == 0) [[likely]] {
        return playgta6::os::srw_word::try_lock_exclusive(srw_lock->reserved);
    } else {
        return srw_lock_for_key(key).try_lock_exclusive();
    }
}

bool TryAcquireSRWLockShared(SrwLock* srw_lock) {
    if (srw_lock == nullptr) {
        return false;
    }
    if (const uint64_t key = srw_host_table_key(srw_lock); key == 0) [[likely]] {
        return playgta6::os::srw_word::try_lock_shared(srw_lock->reserved);
    } else {
        return srw_lock_for_key(key).try_lock_shared();
    }
}

// ---------------------------------------------------------------------------
// Synchronization shims (CriticalSection & Event)
// ---------------------------------------------------------------------------

namespace {

// 3-state futex/atomic-wait lock word used both in-place on `Pg6CriticalSection::lock_semaphore`
// (aligned flat/host memory) and inside `HostCriticalSection::state` (guest-window or misaligned):
//   0                 : unlocked, no waiters (matches both Initialize* and static zero-init)
//   tid               : owned by `tid` (non-zero 32-bit thread id), uncontended
//   tid | kCsWaiters  : owned by `tid`, one or more threads may be parked in atomic_ref::wait
constexpr uint64_t kCsWaitersBit = uint64_t{1} << 63;

// Stable host-side CriticalSection state for guest-window (direct or bounce) and misaligned
// sections. Keeps synchronization and recursion count off relocatable/bounced guest bytes.
struct HostCriticalSection {
    explicit HostCriticalSection(uint32_t spin = 0) noexcept : spin_count(spin) {}

    alignas(8) uint64_t state = 0;
    int32_t recursion_count = 0;
    uint32_t spin_count = 0;
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional cache-line alignment padding
#endif
struct alignas(64) CriticalSectionShard {
    std::mutex mutex;
    std::unordered_map<uint64_t, std::shared_ptr<HostCriticalSection>> locks;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

constexpr size_t kCriticalSectionShards = 64;

CriticalSectionShard& critical_section_shard(uint64_t key) {
    static auto* shards = new std::array<CriticalSectionShard, kCriticalSectionShards>();
    const size_t idx = static_cast<size_t>(((key >> 4) ^ (key >> 10)) & (kCriticalSectionShards - 1));
    return (*shards)[idx];
}

std::atomic<uint64_t> g_host_cs_generation{1};

std::shared_ptr<HostCriticalSection> host_cs_lookup_slow(uint64_t key, bool create, uint32_t spin) {
    CriticalSectionShard& shard = critical_section_shard(key);
    std::lock_guard<std::mutex> guard(shard.mutex);
    auto it = shard.locks.find(key);
    if (it != shard.locks.end()) {
        return it->second;
    }
    if (!create) {
        return nullptr;
    }
    auto entry = std::make_shared<HostCriticalSection>(spin);
    shard.locks.emplace(key, entry);
    return entry;
}

// Per-thread direct-mapped cache holding a strong shared_ptr reference so cached entries stay
// alive even if another thread concurrently calls DeleteCriticalSection (zero UAF risk, zero
// shard mutex and zero refcount atomics on cache hit).
struct HostCsCacheSlot {
    uint64_t key = 0;
    uint64_t generation = 0;
    std::shared_ptr<HostCriticalSection> entry;
};
constexpr size_t kHostCsCacheSlots = 64;

HostCriticalSection* host_cs_lookup(uint64_t key, bool create, uint32_t spin) {
    thread_local HostCsCacheSlot cache[kHostCsCacheSlots];
    const uint64_t generation = g_host_cs_generation.load(std::memory_order_acquire);
    const size_t idx = static_cast<size_t>(((key >> 4) ^ (key >> 10)) & (kHostCsCacheSlots - 1));
    HostCsCacheSlot& slot = cache[idx];
    if (slot.key == key && slot.generation == generation && slot.entry) [[likely]] {
        return slot.entry.get();
    }
    auto entry = host_cs_lookup_slow(key, create, spin);
    if (!entry) {
        return nullptr;
    }
    HostCriticalSection* raw = entry.get();
    slot.key = key;
    slot.generation = generation;
    slot.entry = std::move(entry);
    return raw;
}

inline uint64_t cs_host_table_key(const CriticalSection* cs,
                                  uint64_t* out_window_va,
                                  bool* out_is_bounce) {
    *out_window_va = 0;
    *out_is_bounce = false;
    if (guest_window::enabled()) [[unlikely]] {
        if (const uint64_t va = guest_window::resolve_window_va(cs, out_is_bounce); va != 0) {
            *out_window_va = va;
            return va | guest_window::kSyncKeyWindowTag;
        }
    }
    if (is_aligned_8(cs)) [[likely]] {
        return 0;
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cs));
}

uint64_t current_thread_owner_id() {
    return static_cast<uint64_t>(win32::GetCurrentThreadId());
}

inline void cpu_pause_hint() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// `diag_key` identifies the section in the blocked-sync census while parked (guest pointer or
// canonical window key).
void acquire_cs_word_contended(uint64_t& word, uint64_t self, uint32_t spin, uint64_t diag_key) {
    std::atomic_ref<uint64_t> state(word);
    const uint32_t limit = spin != 0 ? std::min(spin, 256u) : 32u;
    for (uint32_t i = 0; i < limit; ++i) {
        uint64_t cur = state.load(std::memory_order_relaxed);
        if ((cur & ~kCsWaitersBit) == 0) {
            const uint64_t desired = (cur & kCsWaitersBit) != 0 ? (self | kCsWaitersBit) : self;
            if (state.compare_exchange_weak(cur, desired,
                                            std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return;
            }
        }
        cpu_pause_hint();
    }

    // About to park: suspend this thread's guest_window WritePins (e.g. the generated thunk's pin on
    // this very CRITICAL_SECTION) so a window run relocation never waits on a sleeping thread.
    const guest_window::ScopedSuspendWritePins suspend_pins;
    const ScopedBlockedSync diag(static_cast<uint32_t>(self), "cs", diag_key);
    for (;;) {
        uint64_t cur = state.load(std::memory_order_acquire);
        if ((cur & ~kCsWaitersBit) == 0) {
            // Acquire from the contended wait loop with kCsWaitersBit set so any other sleeping
            // waiter will be woken on unlock (3-state futex mutex protocol).
            if (state.compare_exchange_weak(cur, self | kCsWaitersBit,
                                            std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                return;
            }
            continue;
        }
        if ((cur & kCsWaitersBit) == 0) {
            if (!state.compare_exchange_weak(cur, cur | kCsWaitersBit,
                                             std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
                continue;
            }
            cur |= kCsWaitersBit;
        }
        futex_wait_value(word, cur);
    }
}

void mirror_cs_guest_fields(CriticalSection* cs,
                            uint64_t window_va,
                            bool is_bounce,
                            int32_t recursion_count,
                            uint64_t owning_thread) {
    const int32_t lock_count = recursion_count - 1;
    if (window_va != 0) {
        guest_window::WritePin bounce_pin;
        if (is_bounce) [[unlikely]] {
            // A split-page bounce copy: keep the caller's copy coherent, but write the live guest
            // bytes now (under a pin, so a run relocation cannot copy the frame mid-write) and
            // disarm the bounce writeback so Buffers::finish() never overwrites ownership fields
            // another thread has set since.
            cs->recursion_count = recursion_count;
            cs->lock_count = lock_count;
            cs->owning_thread = owning_thread;
            guest_window::disarm_bounce_writeback(cs, sizeof(CriticalSection));
            bounce_pin = guest_window::WritePin(window_va, sizeof(CriticalSection));
        }
        if (void* live = guest_window::contiguous(window_va, sizeof(CriticalSection))) [[likely]] {
            auto* live_cs = static_cast<CriticalSection*>(live);
            live_cs->recursion_count = recursion_count;
            live_cs->lock_count = lock_count;
            live_cs->owning_thread = owning_thread;
            return;
        }
        struct CsFields {
            int32_t lock_count;
            int32_t recursion_count;
            uint64_t owning_thread;
        } fields{lock_count, recursion_count, owning_thread};
        static_assert(offsetof(CriticalSection, lock_count) == 8);
        static_assert(offsetof(CriticalSection, recursion_count) == 12);
        static_assert(offsetof(CriticalSection, owning_thread) == 16);
        guest_window::copy_to_guest(window_va + offsetof(CriticalSection, lock_count),
                                    &fields, sizeof(fields));
        return;
    }
    cs->recursion_count = recursion_count;
    cs->lock_count = lock_count;
    cs->owning_thread = owning_thread;
}

// Initialize/Delete on a split-page bounce copy: publish the whole section to live guest memory
// now and disarm the bounce writeback, so a later Buffers::finish() cannot clobber fields another
// thread has mirrored since (e.g. the next owner entering right after initialization).
void publish_cs_bounce(const CriticalSection* cs, uint64_t window_va, bool is_bounce) {
    if (!is_bounce || window_va == 0) [[likely]] {
        return;
    }
    guest_window::disarm_bounce_writeback(cs, sizeof(CriticalSection));
    const guest_window::WritePin pin(window_va, sizeof(CriticalSection));
    guest_window::copy_to_guest(window_va, cs, sizeof(CriticalSection));
}

}  // namespace

void InitializeCriticalSectionWithSpinCount(CriticalSection* critical_section, uint32_t spin_count) {
    if (critical_section == nullptr) {
        return;
    }
    // Construct in place: never read what the guest storage held before (uninitialized memory,
    // or a section that was deleted and is now initialized again).
    *critical_section = CriticalSection{~uint64_t{0}, -1, 0, 0, 0, spin_count};
    uint64_t window_va = 0;
    bool is_bounce = false;
    if (const uint64_t key = cs_host_table_key(critical_section, &window_va, &is_bounce); key != 0) [[unlikely]] {
        CriticalSectionShard& shard = critical_section_shard(key);
        std::lock_guard<std::mutex> guard(shard.mutex);
        auto& entry = shard.locks[key];
        if (entry) {
            g_host_cs_generation.fetch_add(1, std::memory_order_acq_rel);
        }
        entry = std::make_shared<HostCriticalSection>(spin_count & 0xFFFFFFu);
        publish_cs_bounce(critical_section, window_va, is_bounce);
    }
}

void InitializeCriticalSection(CriticalSection* critical_section) {
    InitializeCriticalSectionWithSpinCount(critical_section, 0);
}

void DeleteCriticalSection(CriticalSection* critical_section) {
    if (critical_section == nullptr) {
        return;
    }
    uint64_t window_va = 0;
    bool is_bounce = false;
    const uint64_t key = cs_host_table_key(critical_section, &window_va, &is_bounce);
    if (key == 0) [[likely]] {
        std::atomic_ref<uint64_t>(critical_section->lock_semaphore).store(0, std::memory_order_relaxed);
        critical_section->debug_info = 0;
        critical_section->lock_count = -1;
        critical_section->recursion_count = 0;
        critical_section->owning_thread = 0;
        critical_section->spin_count = 0;
        return;
    }
    {
        CriticalSectionShard& shard = critical_section_shard(key);
        std::lock_guard<std::mutex> guard(shard.mutex);
        if (shard.locks.erase(key) != 0) {
            g_host_cs_generation.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    critical_section->debug_info = 0;
    critical_section->lock_count = -1;
    critical_section->recursion_count = 0;
    critical_section->owning_thread = 0;
    critical_section->lock_semaphore = 0;
    critical_section->spin_count = 0;
    publish_cs_bounce(critical_section, window_va, is_bounce);
}

void EnterCriticalSection(CriticalSection* critical_section) {
    if (critical_section == nullptr) {
        SetLastError(ERROR_INVALID_HANDLE);
        return;
    }
    uint64_t window_va = 0;
    bool is_bounce = false;
    const uint64_t key = cs_host_table_key(critical_section, &window_va, &is_bounce);
    const uint64_t self = current_thread_owner_id();
    if (key == 0) [[likely]] {
        std::atomic_ref<uint64_t> state(critical_section->lock_semaphore);
        const uint64_t cur = state.load(std::memory_order_relaxed);
        if ((cur & ~kCsWaitersBit) == self) {
            ++critical_section->recursion_count;
            critical_section->lock_count = critical_section->recursion_count - 1;
            return;
        }
        uint64_t expected = 0;
        if (!state.compare_exchange_strong(expected, self,
                                           std::memory_order_acquire,
                                           std::memory_order_relaxed)) [[unlikely]] {
            const uint32_t spin = static_cast<uint32_t>(critical_section->spin_count & 0xFFFFFFu);
            acquire_cs_word_contended(critical_section->lock_semaphore, self, spin,
                                      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(critical_section)));
        }
        critical_section->recursion_count = 1;
        critical_section->lock_count = 0;
        critical_section->owning_thread = self;
        return;
    }

    const uint32_t guest_spin = static_cast<uint32_t>(critical_section->spin_count & 0xFFFFFFu);
    HostCriticalSection* const entry = host_cs_lookup(key, /*create=*/true, guest_spin);
    std::atomic_ref<uint64_t> state(entry->state);
    const uint64_t cur = state.load(std::memory_order_relaxed);
    if ((cur & ~kCsWaitersBit) == self) {
        ++entry->recursion_count;
        mirror_cs_guest_fields(critical_section, window_va, is_bounce, entry->recursion_count, self);
        return;
    }
    uint64_t expected = 0;
    if (!state.compare_exchange_strong(expected, self,
                                       std::memory_order_acquire,
                                       std::memory_order_relaxed)) [[unlikely]] {
        acquire_cs_word_contended(entry->state, self, entry->spin_count, key);
    }
    entry->recursion_count = 1;
    mirror_cs_guest_fields(critical_section, window_va, is_bounce, 1, self);
}

bool TryEnterCriticalSection(CriticalSection* critical_section) {
    if (critical_section == nullptr) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }
    uint64_t window_va = 0;
    bool is_bounce = false;
    const uint64_t key = cs_host_table_key(critical_section, &window_va, &is_bounce);
    const uint64_t self = current_thread_owner_id();
    if (key == 0) [[likely]] {
        std::atomic_ref<uint64_t> state(critical_section->lock_semaphore);
        const uint64_t cur = state.load(std::memory_order_relaxed);
        if ((cur & ~kCsWaitersBit) == self) {
            ++critical_section->recursion_count;
            critical_section->lock_count = critical_section->recursion_count - 1;
            return true;
        }
        uint64_t expected = 0;
        if (state.compare_exchange_strong(expected, self,
                                          std::memory_order_acquire,
                                          std::memory_order_relaxed)) [[likely]] {
            critical_section->recursion_count = 1;
            critical_section->lock_count = 0;
            critical_section->owning_thread = self;
            return true;
        }
        if (expected == kCsWaitersBit &&
            state.compare_exchange_strong(expected, self | kCsWaitersBit,
                                          std::memory_order_acquire,
                                          std::memory_order_relaxed)) {
            critical_section->recursion_count = 1;
            critical_section->lock_count = 0;
            critical_section->owning_thread = self;
            return true;
        }
        return false;
    }

    const uint32_t guest_spin = static_cast<uint32_t>(critical_section->spin_count & 0xFFFFFFu);
    HostCriticalSection* const entry = host_cs_lookup(key, /*create=*/true, guest_spin);
    std::atomic_ref<uint64_t> state(entry->state);
    const uint64_t cur = state.load(std::memory_order_relaxed);
    if ((cur & ~kCsWaitersBit) == self) {
        ++entry->recursion_count;
        mirror_cs_guest_fields(critical_section, window_va, is_bounce, entry->recursion_count, self);
        return true;
    }
    uint64_t expected = 0;
    if (state.compare_exchange_strong(expected, self,
                                      std::memory_order_acquire,
                                      std::memory_order_relaxed)) [[likely]] {
        entry->recursion_count = 1;
        mirror_cs_guest_fields(critical_section, window_va, is_bounce, 1, self);
        return true;
    }
    if (expected == kCsWaitersBit &&
        state.compare_exchange_strong(expected, self | kCsWaitersBit,
                                      std::memory_order_acquire,
                                      std::memory_order_relaxed)) {
        entry->recursion_count = 1;
        mirror_cs_guest_fields(critical_section, window_va, is_bounce, 1, self);
        return true;
    }
    return false;
}

void LeaveCriticalSection(CriticalSection* critical_section) {
    if (critical_section == nullptr) {
        SetLastError(ERROR_INVALID_HANDLE);
        return;
    }
    uint64_t window_va = 0;
    bool is_bounce = false;
    const uint64_t key = cs_host_table_key(critical_section, &window_va, &is_bounce);
    const uint64_t self = current_thread_owner_id();
    if (key == 0) [[likely]] {
        std::atomic_ref<uint64_t> state(critical_section->lock_semaphore);
        const uint64_t cur = state.load(std::memory_order_relaxed);
        if ((cur & ~kCsWaitersBit) != self || critical_section->recursion_count <= 0) [[unlikely]] {
            SetLastError(ERROR_INVALID_HANDLE);
            return;
        }
        if (critical_section->recursion_count > 1) {
            --critical_section->recursion_count;
            critical_section->lock_count = critical_section->recursion_count - 1;
            return;
        }
        critical_section->recursion_count = 0;
        critical_section->lock_count = -1;
        critical_section->owning_thread = 0;
        uint64_t expected = self;
        if (state.compare_exchange_strong(expected, 0,
                                          std::memory_order_release,
                                          std::memory_order_relaxed)) [[likely]] {
            return;
        }
        state.store(0, std::memory_order_release);
        futex_wake_one_value(critical_section->lock_semaphore);
        return;
    }

    HostCriticalSection* const entry = host_cs_lookup(key, /*create=*/false, 0);
    if (entry == nullptr) {
        SetLastError(ERROR_INVALID_HANDLE);
        return;
    }
    std::atomic_ref<uint64_t> state(entry->state);
    const uint64_t cur = state.load(std::memory_order_relaxed);
    if ((cur & ~kCsWaitersBit) != self || entry->recursion_count <= 0) [[unlikely]] {
        SetLastError(ERROR_INVALID_HANDLE);
        return;
    }
    if (entry->recursion_count > 1) {
        --entry->recursion_count;
        mirror_cs_guest_fields(critical_section, window_va, is_bounce, entry->recursion_count, self);
        return;
    }
    entry->recursion_count = 0;
    mirror_cs_guest_fields(critical_section, window_va, is_bounce, 0, 0);
    uint64_t expected = self;
    if (state.compare_exchange_strong(expected, 0,
                                      std::memory_order_release,
                                      std::memory_order_relaxed)) [[likely]] {
        return;
    }
    state.store(0, std::memory_order_release);
    futex_wake_one_value(entry->state);
}

int32_t critical_section_owned_recursion(const CriticalSection* critical_section) {
    if (critical_section == nullptr) {
        return 0;
    }
    uint64_t window_va = 0;
    bool is_bounce = false;
    const uint64_t key = cs_host_table_key(critical_section, &window_va, &is_bounce);
    const uint64_t self = current_thread_owner_id();
    if (key == 0) [[likely]] {
        const uint64_t cur = std::atomic_ref<uint64_t>(
            const_cast<CriticalSection*>(critical_section)->lock_semaphore)
                                 .load(std::memory_order_relaxed);
        if ((cur & ~kCsWaitersBit) != self) {
            return 0;
        }
        return critical_section->recursion_count > 0 ? critical_section->recursion_count : 0;
    }
    HostCriticalSection* const entry = host_cs_lookup(key, /*create=*/false, 0);
    if (entry == nullptr) {
        return 0;
    }
    const uint64_t cur = std::atomic_ref<uint64_t>(entry->state).load(std::memory_order_relaxed);
    if ((cur & ~kCsWaitersBit) != self) {
        return 0;
    }
    return entry->recursion_count > 0 ? entry->recursion_count : 0;
}

// CreateEventA/W, SetEvent, ResetEvent and WaitForSingleObject live in os/win32_sync.cpp.

// ---------------------------------------------------------------------------
// File I/O shims
// ---------------------------------------------------------------------------

Handle CreateFileA(const char* file_name,
                   uint32_t desired_access,
                   uint32_t share_mode,
                   void* security_attributes,
                   uint32_t creation_disposition,
                   uint32_t flags_and_attributes,
                   Handle template_file) {
    (void)share_mode;
    (void)security_attributes;
    (void)template_file;
    if (file_name == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    }
    return create_file_impl(file_name, desired_access, creation_disposition, flags_and_attributes);
}

Handle CreateFileW(const char16_t* file_name,
                   uint32_t desired_access,
                   uint32_t share_mode,
                   void* security_attributes,
                   uint32_t creation_disposition,
                   uint32_t flags_and_attributes,
                   Handle template_file) {
    (void)share_mode;
    (void)security_attributes;
    (void)template_file;
    if (file_name == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE;
    }
    const std::string utf8_path = utf16_to_utf8(file_name);
    return create_file_impl(utf8_path, desired_access, creation_disposition, flags_and_attributes);
}

namespace {

// x64 OVERLAPPED: Internal, InternalHigh, Offset, OffsetHigh, hEvent (32 bytes).
struct OverlappedLayout {
    uint64_t internal;
    uint64_t internal_high;
    uint32_t offset;
    uint32_t offset_high;
    uint64_t event;
};
static_assert(sizeof(OverlappedLayout) == 32, "OVERLAPPED is 32 bytes on x64");

uint64_t overlapped_offset(const void* overlapped) {
    OverlappedLayout o;
    std::memcpy(&o, overlapped, sizeof(o));
    return (static_cast<uint64_t>(o.offset_high) << 32) | o.offset;
}

// Every transfer completes synchronously: record the status and byte count in the OVERLAPPED and
// signal its event, as a completed asynchronous operation would.
void complete_overlapped(void* overlapped, uint32_t status, uint64_t transferred) {
    OverlappedLayout o;
    std::memcpy(&o, overlapped, sizeof(o));
    o.internal = status;
    o.internal_high = transferred;
    std::memcpy(overlapped, &o, sizeof(o));
    // Bit 0 of hEvent suppresses IOCP notification on Windows and is not part of the event handle.
    const Handle ev = static_cast<Handle>(o.event & ~uint64_t{1});
    if (ev != 0) {
        SetEvent(ev);
    }
}

constexpr uint32_t kStatusSuccess = 0;
constexpr uint32_t kStatusEndOfFile = 0xC0000011u;

}  // namespace

namespace {

bool audio_trace_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("PG6_AUDIO_TRACE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// PG6_AUDIO_TRACE=1: ReadFile on a path naming audio (at most 2000 lines).
void trace_audio_read(const std::string& path, uint64_t offset, uint32_t size, int64_t got,
                      std::chrono::steady_clock::time_point start) {
    if (!audio_trace_enabled()) {
        return;
    }
    static std::atomic<uint32_t> lines{0};
    std::string lower = path;
    for (char& c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (lower.find("audio") == std::string::npos || lines.fetch_add(1) >= 2000) {
        return;
    }
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start);
    char line[400];
    std::snprintf(line, sizeof(line), "audio-trace: ReadFile '%s' +0x%llx %u -> %lld (%lld us)", path.c_str(),
                  static_cast<unsigned long long>(offset), size, static_cast<long long>(got),
                  static_cast<long long>(us.count()));
    std::fprintf(stderr, "%s\n", line);
}

// Reads at `*start` (an OVERLAPPED offset) or at the file pointer; either way the file pointer
// ends after the bytes read, as for a synchronous handle.
bool read_file_at(Handle file_handle,
                  void* buffer,
                  uint32_t bytes_to_read,
                  uint32_t* bytes_read,
                  const uint64_t* start) {
    auto file = handle_table().lookup_typed<FileObject>(file_handle, KernelObjectKind::File);
    if (!file) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }

    // Fast concurrent path: OVERLAPPED reads on immutable HTTPFS handles take a shared lock so
    // multiple threads reading from the same archive execute concurrently across 8-lane HTTPFS,
    // while CloseHandle (unique_lock) still waits for in-flight reads to drain.
    if (start != nullptr && !file->is_userdata) {
        std::shared_lock<playgta6::os::SrwLock> lock(file->mutex);
        const uint64_t offset = *start;
        if (!file->is_overlapped) {
            file->cursor.store(offset, std::memory_order_relaxed);
        }
        if (!has_read_access(file->desired_access)) {
            SetLastError(ERROR_ACCESS_DENIED);
            return false;
        }
        if (bytes_to_read == 0) {
            return true;
        }
        if (buffer == nullptr) {
            SetLastError(ERROR_INVALID_PARAMETER);
            return false;
        }
        if (file->httpfs_client == nullptr || file->httpfs_handle < 0) {
            SetLastError(ERROR_INVALID_HANDLE);
            return false;
        }
        const bool trace = audio_trace_enabled();
        const auto read_start = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        int64_t got = 0;
        {
            HostStallScope stall;
            got = file->httpfs_client->read(file->httpfs_handle, offset, buffer, bytes_to_read);
        }
        if (trace) {
            trace_audio_read(file->httpfs_key, offset, bytes_to_read, got, read_start);
        }
        if (got < 0) {
            SetLastError(ERROR_READ_FAULT);
            return false;
        }
        if (!file->is_overlapped) {
            file->cursor.store(offset + static_cast<uint64_t>(got), std::memory_order_relaxed);
        }
        if (bytes_read != nullptr) {
            *bytes_read = static_cast<uint32_t>(got);
        }
        return true;
    }

    std::unique_lock<playgta6::os::SrwLock> lock(file->mutex);
    uint64_t cursor = start != nullptr ? *start : file->cursor.load(std::memory_order_relaxed);
    if (start != nullptr && !file->is_overlapped) {
        file->cursor.store(cursor, std::memory_order_relaxed);
    }

    if (!has_read_access(file->desired_access)) {
        SetLastError(ERROR_ACCESS_DENIED);
        return false;
    }
    if (bytes_to_read == 0) {
        return true;
    }
    if (buffer == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }

    if (file->is_userdata) {
        auto& overlay = userdata_overlay();
        std::lock_guard<std::mutex> ud_lock(overlay.mutex);
        auto it = overlay.files.find(file->userdata_key);
        if (it == overlay.files.end()) {
            SetLastError(ERROR_FILE_NOT_FOUND);
            return false;
        }
        const auto& data = it->second;
        if (cursor >= data.size()) {
            if (bytes_read != nullptr) {
                *bytes_read = 0;
            }
            return true;
        }
        const size_t avail = data.size() - static_cast<size_t>(cursor);
        const size_t to_copy = std::min<size_t>(avail, bytes_to_read);
        std::memcpy(buffer, data.data() + static_cast<size_t>(cursor), to_copy);
        if (start == nullptr || !file->is_overlapped) {
            file->cursor.store(cursor + to_copy, std::memory_order_relaxed);
        }
        if (bytes_read != nullptr) {
            *bytes_read = static_cast<uint32_t>(to_copy);
        }
        return true;
    }

    if (file->httpfs_client == nullptr || file->httpfs_handle < 0) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }

    const bool trace = audio_trace_enabled();
    const auto read_start = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int64_t got = 0;
    {
        HostStallScope stall;  // a package read can block on the network/disk for seconds
        got = file->httpfs_client->read(file->httpfs_handle, cursor, buffer, bytes_to_read);
    }
    if (trace) {
        trace_audio_read(file->httpfs_key, cursor, bytes_to_read, got, read_start);
    }
    if (got < 0) {
        SetLastError(ERROR_READ_FAULT);
        return false;
    }
    if (start == nullptr || !file->is_overlapped) {
        file->cursor.store(cursor + static_cast<uint64_t>(got), std::memory_order_relaxed);
    }
    if (bytes_read != nullptr) {
        *bytes_read = static_cast<uint32_t>(got);
    }
    return true;
}

bool write_file_at(Handle file_handle,
                   const void* buffer,
                   uint32_t bytes_to_write,
                   uint32_t* bytes_written,
                   const uint64_t* start) {
    auto file = handle_table().lookup_typed<FileObject>(file_handle, KernelObjectKind::File);
    if (!file) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }

    std::unique_lock<playgta6::os::SrwLock> lock(file->mutex);
    uint64_t cursor = start != nullptr ? *start : file->cursor.load(std::memory_order_relaxed);
    if (start != nullptr && !file->is_overlapped) {
        file->cursor.store(cursor, std::memory_order_relaxed);
    }

    if (!file->is_userdata || !has_write_access(file->desired_access)) {
        SetLastError(ERROR_ACCESS_DENIED);
        return false;
    }
    if (bytes_to_write == 0) {
        return true;
    }
    if (buffer == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }

    constexpr uint64_t kMaxUserdataFileBytes = 1ull << 32;
    if (cursor > kMaxUserdataFileBytes || bytes_to_write > kMaxUserdataFileBytes - cursor) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return false;
    }

    auto& overlay = userdata_overlay();
    std::lock_guard<std::mutex> ud_lock(overlay.mutex);
    auto it = overlay.files.find(file->userdata_key);
    if (it == overlay.files.end()) {
        SetLastError(ERROR_FILE_NOT_FOUND);
        return false;
    }
    auto& data = it->second;
    const uint64_t end_pos = cursor + bytes_to_write;
    if (end_pos > data.size()) {
        data.resize(static_cast<size_t>(end_pos), 0);
    }
    std::memcpy(data.data() + static_cast<size_t>(cursor), buffer, bytes_to_write);
    if (start == nullptr || !file->is_overlapped) {
        file->cursor.store(end_pos, std::memory_order_relaxed);
    }
    stamp_locked(overlay, file->userdata_key, false);
    if (bytes_written != nullptr) {
        *bytes_written = bytes_to_write;
    }
    return true;
}

}  // namespace

bool ReadFile(Handle file_handle,
              void* buffer,
              uint32_t bytes_to_read,
              uint32_t* bytes_read,
              void* overlapped) {
    if (bytes_read != nullptr) {
        *bytes_read = 0;
    }
    if (overlapped == nullptr) {
        return read_file_at(file_handle, buffer, bytes_to_read, bytes_read, nullptr);
    }
    // A read with an OVERLAPPED starts at its Offset/OffsetHigh, not at the file pointer, and
    // reading at or past the end fails with ERROR_HANDLE_EOF.
    const uint64_t offset = overlapped_offset(overlapped);
    uint32_t got = 0;
    if (!read_file_at(file_handle, buffer, bytes_to_read, &got, &offset)) {
        return false;
    }
    if (bytes_read != nullptr) {
        *bytes_read = got;
    }
    if (got == 0 && bytes_to_read != 0) {
        complete_overlapped(overlapped, kStatusEndOfFile, 0);
        SetLastError(ERROR_HANDLE_EOF);
        return false;
    }
    complete_overlapped(overlapped, kStatusSuccess, got);
    return true;
}

bool WriteFile(Handle file_handle,
               const void* buffer,
               uint32_t bytes_to_write,
               uint32_t* bytes_written,
               void* overlapped) {
    if (bytes_written != nullptr) {
        *bytes_written = 0;
    }
    if (overlapped == nullptr) {
        return write_file_at(file_handle, buffer, bytes_to_write, bytes_written, nullptr);
    }
    // A write with an OVERLAPPED starts at its Offset/OffsetHigh, not at the file pointer.
    const uint64_t offset = overlapped_offset(overlapped);
    uint32_t put = 0;
    if (!write_file_at(file_handle, buffer, bytes_to_write, &put, &offset)) {
        return false;
    }
    if (bytes_written != nullptr) {
        *bytes_written = put;
    }
    complete_overlapped(overlapped, kStatusSuccess, put);
    return true;
}

bool SetFilePointerEx(Handle file_handle,
                      int64_t distance_to_move,
                      int64_t* new_file_pointer,
                      uint32_t move_method) {
    auto file = handle_table().lookup_typed<FileObject>(file_handle, KernelObjectKind::File);
    if (!file) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }

    std::unique_lock<playgta6::os::SrwLock> lock(file->mutex);

    int64_t base = 0;
    switch (move_method) {
        case FILE_BEGIN:
            base = 0;
            break;

        case FILE_CURRENT: {
            const uint64_t cur = file->cursor.load(std::memory_order_relaxed);
            if (cur > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                SetLastError(ERROR_INVALID_PARAMETER);
                return false;
            }
            base = static_cast<int64_t>(cur);
            break;
        }

        case FILE_END: {
            uint64_t size = 0;
            if (file->is_userdata) {
                auto& overlay = userdata_overlay();
                std::lock_guard<std::mutex> ud_lock(overlay.mutex);
                auto it = overlay.files.find(file->userdata_key);
                if (it == overlay.files.end()) {
                    SetLastError(ERROR_FILE_NOT_FOUND);
                    return false;
                }
                size = it->second.size();
            } else {
                if (!resolve_httpfs_file_size_locked(*file, size)) {
                    SetLastError(ERROR_READ_FAULT);
                    return false;
                }
            }
            if (size > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                SetLastError(ERROR_INVALID_PARAMETER);
                return false;
            }
            base = static_cast<int64_t>(size);
            break;
        }

        default:
            SetLastError(ERROR_INVALID_PARAMETER);
            return false;
    }

    if ((distance_to_move > 0 &&
         base > std::numeric_limits<int64_t>::max() - distance_to_move) ||
        (distance_to_move < 0 &&
         base < std::numeric_limits<int64_t>::min() - distance_to_move)) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }

    const int64_t target = base + distance_to_move;
    if (target < 0) {
        SetLastError(ERROR_NEGATIVE_SEEK);
        return false;
    }

    file->cursor.store(static_cast<uint64_t>(target), std::memory_order_relaxed);
    if (new_file_pointer != nullptr) {
        *new_file_pointer = target;
    }
    return true;
}

bool GetFileSizeEx(Handle file_handle, int64_t* file_size) {
    if (file_size == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }

    auto file = handle_table().lookup_typed<FileObject>(file_handle, KernelObjectKind::File);
    if (!file) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }

    if (!file->is_userdata) {
        std::shared_lock<playgta6::os::SrwLock> rlock(file->mutex);
        if (file->has_cached_size) {
            *file_size = static_cast<int64_t>(file->cached_size);
            return true;
        }
    }
    std::unique_lock<playgta6::os::SrwLock> lock(file->mutex);

    uint64_t size = 0;
    if (file->is_userdata) {
        auto& overlay = userdata_overlay();
        std::lock_guard<std::mutex> ud_lock(overlay.mutex);
        auto it = overlay.files.find(file->userdata_key);
        if (it == overlay.files.end()) {
            SetLastError(ERROR_FILE_NOT_FOUND);
            return false;
        }
        size = it->second.size();
    } else {
        if (!resolve_httpfs_file_size_locked(*file, size)) {
            SetLastError(ERROR_READ_FAULT);
            return false;
        }
    }

    *file_size = static_cast<int64_t>(size);
    return true;
}

bool CloseHandle(Handle handle) {
    KernelHandleEntry entry;
    if (!handle_table().remove(handle, entry)) {
        SetLastError(ERROR_INVALID_HANDLE);
        return false;
    }

    if (entry.kind == KernelObjectKind::File) {
        auto* file = static_cast<FileObject*>(entry.object.get());
        std::unique_lock<playgta6::os::SrwLock> lock(file->mutex);
        if (!file->is_userdata && file->httpfs_client != nullptr && file->httpfs_handle >= 0) {
            file->httpfs_client->close(file->httpfs_handle);
            file->httpfs_handle = -1;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Timing & thread-local error state
// ---------------------------------------------------------------------------

bool QueryPerformanceFrequency(int64_t* frequency) {
    if (frequency == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    *frequency = 1'000'000'000LL;  // 1 GHz (nanosecond ticks)
    return true;
}

bool QueryPerformanceCounter(int64_t* performance_count) {
    if (performance_count == nullptr) {
        SetLastError(ERROR_INVALID_PARAMETER);
        return false;
    }
    *performance_count = guest_clock_ns() + 1;
    return true;
}

uint64_t GetTickCount64() {
    return static_cast<uint64_t>(guest_clock_ns() / 1'000'000LL);
}

void ReportHostStall(int64_t stall_ns) {
    if (stall_ns < kHostStallThresholdNs) {
        return;
    }
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    const uint64_t seq = sc.seq.load(std::memory_order_relaxed);
    // Mark update in progress (odd) with release+seq_cst ordering so any reader that verified
    // `seq` before this point sampled `raw_elapsed_ns()` strictly before `elapsed_now` below.
    sc.seq.store(seq + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int64_t old_stall = sc.stall_ns.load(std::memory_order_relaxed);
    const int64_t elapsed_now =
        frozen_elapsed(raw_elapsed_ns(), sc.freeze_at_ns.load(std::memory_order_relaxed),
                       sc.max_freeze_ns.load(std::memory_order_relaxed));
    const int64_t candidate_floor = elapsed_now > old_stall ? elapsed_now - old_stall : 0;
    const int64_t prev_floor = sc.floor_ns.load(std::memory_order_relaxed);
    if (candidate_floor > prev_floor) {
        sc.floor_ns.store(candidate_floor, std::memory_order_relaxed);
    }
    sc.stall_ns.store(old_stall + stall_ns, std::memory_order_relaxed);
    sc.seq.store(seq + 2, std::memory_order_release);
}

int64_t TotalHostStallNs() {
    return stall_clock().stall_ns.load(std::memory_order_acquire);
}

namespace {

// Moves the freeze point to the earliest active wait and re-anchors stall_ns so the guest clock
// keeps its value at `now`. Called with write_mutex held and seq odd.
int64_t retarget_gpu_freeze_locked(StallClockState& sc, int64_t now) {
    const int64_t max_freeze = sc.max_freeze_ns.load(std::memory_order_relaxed);
    const int64_t old_freeze = sc.freeze_at_ns.load(std::memory_order_relaxed);
    const int64_t new_freeze = sc.gpu_wait_starts.empty() || sc.gpu_wait_threshold_ns <= 0
                                   ? INT64_MAX
                                   : *sc.gpu_wait_starts.begin() + sc.gpu_wait_threshold_ns;
    if (new_freeze == old_freeze) {
        return 0;
    }
    // A wait that ends (or a later one taking over) can only move the freeze later: hidden >= 0.
    const int64_t hidden = frozen_elapsed(now, new_freeze, max_freeze) - frozen_elapsed(now, old_freeze, max_freeze);
    sc.stall_ns.store(sc.stall_ns.load(std::memory_order_relaxed) + hidden, std::memory_order_relaxed);
    sc.gpu_wait_hidden_ns.fetch_add(hidden, std::memory_order_relaxed);
    sc.freeze_at_ns.store(new_freeze, std::memory_order_relaxed);
    return hidden;
}

// raw_ns < 0: sample the host clock inside the update (after seq turns odd, as ReportHostStall).
int64_t begin_gpu_wait(int64_t raw_ns) {
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    if (sc.gpu_wait_threshold_ns <= 0) {
        return -1;
    }
    const uint64_t seq = sc.seq.load(std::memory_order_relaxed);
    sc.seq.store(seq + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int64_t now = raw_ns >= 0 ? raw_ns : raw_elapsed_ns();
    sc.gpu_wait_starts.insert(now);
    (void)retarget_gpu_freeze_locked(sc, now);
    sc.seq.store(seq + 2, std::memory_order_release);
    return now;
}

// Returns the guest time this end hid (banked frozen time), 0 when the clock was not frozen.
int64_t end_gpu_wait(int64_t token, int64_t raw_ns) {
    if (token < 0) {
        return 0;
    }
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    const auto it = sc.gpu_wait_starts.find(token);
    if (it == sc.gpu_wait_starts.end()) {
        return 0;  // reset (tests) or switched off while waiting
    }
    const uint64_t seq = sc.seq.load(std::memory_order_relaxed);
    sc.seq.store(seq + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int64_t now = raw_ns >= 0 ? raw_ns : raw_elapsed_ns();
    sc.gpu_wait_starts.erase(it);
    const int64_t hidden = retarget_gpu_freeze_locked(sc, now);
    sc.seq.store(seq + 2, std::memory_order_release);
    return hidden;
}

}  // namespace

void SetHostGpuWaitCompensation(int64_t threshold_ns, int64_t max_freeze_ns) {
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    const uint64_t seq = sc.seq.load(std::memory_order_relaxed);
    sc.seq.store(seq + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int64_t now = raw_elapsed_ns();
    // Bank the freeze so far under the old settings, then apply the new ones from `now`.
    sc.gpu_wait_starts.clear();
    (void)retarget_gpu_freeze_locked(sc, now);
    sc.gpu_wait_threshold_ns = threshold_ns;
    sc.max_freeze_ns.store(max_freeze_ns > 0 ? max_freeze_ns : 0, std::memory_order_relaxed);
    sc.seq.store(seq + 2, std::memory_order_release);
}

int64_t BeginHostGpuWait() {
    return begin_gpu_wait(-1);
}

void EndHostGpuWait(int64_t token) {
    if (const int64_t hidden = end_gpu_wait(token, -1); hidden >= 1'000'000'000LL) {
        std::fprintf(stderr, "[gpu-wait] guest clock held %.1f s for a host GPU wait (total %.1f s)\n",
                     static_cast<double>(hidden) / 1e9, static_cast<double>(TotalHostGpuWaitNs()) / 1e9);
    }
}

int64_t TotalHostGpuWaitNs() {
    return stall_clock().gpu_wait_hidden_ns.load(std::memory_order_relaxed);
}

uint32_t ActiveHostGpuWaits() {
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    return static_cast<uint32_t>(sc.gpu_wait_starts.size());
}

int64_t BeginHostGpuWaitAtForTesting(int64_t raw_ns) {
    return begin_gpu_wait(raw_ns);
}

void EndHostGpuWaitAtForTesting(int64_t token, int64_t raw_ns) {
    (void)end_gpu_wait(token, raw_ns);
}

namespace {

// The guest clock at host time `raw_ns` without the per-present cap. Called with write_mutex held.
int64_t uncapped_clock_locked(const StallClockState& sc, int64_t raw_ns) {
    const int64_t ns = frozen_elapsed(raw_ns, sc.freeze_at_ns.load(std::memory_order_relaxed),
                                      sc.max_freeze_ns.load(std::memory_order_relaxed)) -
                       sc.stall_ns.load(std::memory_order_relaxed);
    const int64_t floor_ns = sc.floor_ns.load(std::memory_order_relaxed);
    return (ns < floor_ns ? floor_ns : ns) - sc.cap_shift_ns.load(std::memory_order_relaxed);
}

// Releases a cap hold at `raw_ns` (banks the held time into cap_shift_ns, so the clock keeps its
// value) and starts the next budget. Returns the guest time the hold hid.
int64_t release_cap_hold(int64_t raw_ns, bool present) {
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    if (sc.cap.budget_ns <= 0 && sc.cap_at_ns.load(std::memory_order_relaxed) == INT64_MAX) {
        return 0;
    }
    const uint64_t seq = sc.seq.load(std::memory_order_relaxed);
    sc.seq.store(seq + 1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int64_t uncapped = uncapped_clock_locked(sc, raw_ns >= 0 ? raw_ns : raw_elapsed_ns());
    const int64_t now = frozen_elapsed(uncapped, sc.cap_at_ns.load(std::memory_order_relaxed),
                                       sc.cap_max_hold_ns.load(std::memory_order_relaxed));
    const int64_t hidden = uncapped - now;
    sc.cap_shift_ns.store(sc.cap_shift_ns.load(std::memory_order_relaxed) + hidden, std::memory_order_relaxed);
    sc.cap_at_ns.store(sc.cap.budget_ns > 0 ? now + sc.cap.budget_ns : INT64_MAX, std::memory_order_relaxed);
    sc.cap.held_ns += hidden;
    sc.cap.holds += hidden > 0 ? 1 : 0;
    sc.cap.presents += present ? 1 : 0;
    sc.seq.store(seq + 2, std::memory_order_release);
    return hidden;
}

}  // namespace

void SetGuestClockPresentCap(int64_t budget_ns, int64_t max_hold_ns, int64_t raw_ns) {
    (void)release_cap_hold(raw_ns, false);  // bank a hold under the old settings
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    const uint64_t seq = sc.seq.load(std::memory_order_relaxed);
    sc.seq.store(seq + 1, std::memory_order_release);
    sc.cap.budget_ns = budget_ns > 0 ? budget_ns : 0;
    sc.cap_max_hold_ns.store(max_hold_ns > 0 ? max_hold_ns : 0, std::memory_order_relaxed);
    sc.cap_at_ns.store(budget_ns > 0 ? uncapped_clock_locked(sc, raw_ns >= 0 ? raw_ns : raw_elapsed_ns()) + budget_ns : INT64_MAX,
                       std::memory_order_relaxed);
    sc.seq.store(seq + 2, std::memory_order_release);
}

void NoteGuestPresent() {
    (void)release_cap_hold(-1, true);
    // While the cap is on: one stats line a minute (a boot stopped from outside writes no report).
    static std::atomic<int64_t> next_line_ns{60'000'000'000LL};
    int64_t due = next_line_ns.load(std::memory_order_relaxed);
    const int64_t now = raw_elapsed_ns();
    if (now >= due && next_line_ns.compare_exchange_strong(due, now + 60'000'000'000LL)) {
        if (const GuestClockCapStats s = GuestClockPresentCapStats(); s.budget_ns > 0) {
            std::fprintf(stderr, "[guest-clock] guest %.1f s host %.1f s, cap held %.1f s in %llu holds, %llu presents\n",
                         static_cast<double>(s.guest_ns) / 1e9, static_cast<double>(s.host_ns) / 1e9,
                         static_cast<double>(s.held_ns) / 1e9, static_cast<unsigned long long>(s.holds),
                         static_cast<unsigned long long>(s.presents));
        }
    }
}

void NoteGuestPresentAtForTesting(int64_t raw_ns) {
    (void)release_cap_hold(raw_ns, true);
}

GuestClockCapStats GuestClockPresentCapStats() {
    GuestClockCapStats out;
    {
        StallClockState& sc = stall_clock();
        std::lock_guard<std::mutex> guard(sc.write_mutex);
        out = sc.cap;
    }
    out.guest_ns = guest_clock_ns();
    out.host_ns = raw_elapsed_ns();
    return out;
}

int64_t GuestClockNsAtForTesting(int64_t raw_ns) {
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    return frozen_elapsed(uncapped_clock_locked(sc, raw_ns), sc.cap_at_ns.load(std::memory_order_relaxed),
                          sc.cap_max_hold_ns.load(std::memory_order_relaxed));
}

int64_t GuestTimeoutRemainingNs(int64_t requested_ns,
                                int64_t guest_elapsed_ns,
                                int64_t host_elapsed_ns,
                                int64_t max_extension_ns) {
    if (guest_elapsed_ns >= requested_ns) {
        return 0;
    }
    // Bound: never more than max_extension_ns past the host-time timeout.
    const int64_t cap_left = requested_ns + max_extension_ns - host_elapsed_ns;
    if (cap_left <= 0) {
        return 0;
    }
    const int64_t owed = requested_ns - guest_elapsed_ns;
    return owed < cap_left ? owed : cap_left;
}

GuestTimeout::GuestTimeout(uint32_t timeout_ms) {
    if (timeout_ms >= kGuestTimeoutMinMs && timeout_ms != 0xFFFFFFFFu) {
        requested_ns_ = static_cast<int64_t>(timeout_ms) * 1'000'000LL;
        guest_start_ns_ = guest_clock_ns();
        host_start_ns_ = raw_elapsed_ns();
    }
}

uint32_t GuestTimeout::remaining_ms() const {
    if (requested_ns_ == 0) {
        return 0;
    }
    const int64_t ns = GuestTimeoutRemainingNs(requested_ns_, guest_clock_ns() - guest_start_ns_,
                                               raw_elapsed_ns() - host_start_ns_,
                                               stall_clock().max_freeze_ns.load(std::memory_order_relaxed));
    return ns > 0 ? static_cast<uint32_t>((ns + 999'999) / 1'000'000) : 0;
}

void ResetHostStallForTesting() {
    StallClockState& sc = stall_clock();
    std::lock_guard<std::mutex> guard(sc.write_mutex);
    const uint64_t seq = sc.seq.load(std::memory_order_relaxed);
    sc.seq.store(seq + 1, std::memory_order_release);
    sc.stall_ns.store(0, std::memory_order_relaxed);
    sc.floor_ns.store(0, std::memory_order_relaxed);
    sc.gpu_wait_starts.clear();
    sc.freeze_at_ns.store(INT64_MAX, std::memory_order_relaxed);
    sc.gpu_wait_hidden_ns.store(0, std::memory_order_relaxed);
    sc.cap_at_ns.store(INT64_MAX, std::memory_order_relaxed);
    sc.cap_shift_ns.store(0, std::memory_order_relaxed);
    sc.cap = {};
    sc.seq.store(0, std::memory_order_release);
}

void GetSystemTimeAsFileTime(FileTime* system_time_as_file_time) {
    if (system_time_as_file_time == nullptr) {
        return;
    }
    constexpr uint64_t kEpochDiff100Ns = 116444736000000000ULL;
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const int64_t unix_100ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count() / 100;
    const uint64_t filetime_ticks =
        kEpochDiff100Ns + static_cast<uint64_t>(unix_100ns > 0 ? unix_100ns : 0);
    system_time_as_file_time->low_date_time =
        static_cast<uint32_t>(filetime_ticks & 0xFFFFFFFFULL);
    system_time_as_file_time->high_date_time =
        static_cast<uint32_t>((filetime_ticks >> 32) & 0xFFFFFFFFULL);
}

uint32_t GetLastError() {
    return g_last_error_slot != nullptr ? *g_last_error_slot : g_last_error;
}

void SetLastError(uint32_t error_code) {
    if (g_last_error_slot != nullptr) {
        *g_last_error_slot = error_code;
    } else {
        g_last_error = error_code;
    }
}

uint32_t* SetThreadLastErrorSlot(uint32_t* slot) {
    uint32_t* previous = g_last_error_slot;
    g_last_error_slot = slot;
    return previous;
}

}  // namespace playgta6::os::win32

// ---------------------------------------------------------------------------
// Prefixed C-ABI entrypoints
// ---------------------------------------------------------------------------

extern "C" {

uint64_t pg6_win32_virtual_alloc(uint64_t address,
                                 uint64_t size,
                                 uint32_t allocation_type,
                                 uint32_t protect) {
    return playgta6::os::win32::VirtualAlloc(address, size, allocation_type, protect);
}

int32_t pg6_win32_virtual_protect(uint64_t address,
                                  uint64_t size,
                                  uint32_t new_protect,
                                  uint32_t* old_protect) {
    return playgta6::os::win32::VirtualProtect(address, size, new_protect, old_protect) ? 1 : 0;
}

int32_t pg6_win32_virtual_free(uint64_t address, uint64_t size, uint32_t free_type) {
    return playgta6::os::win32::VirtualFree(address, size, free_type) ? 1 : 0;
}

size_t pg6_win32_virtual_query(uint64_t address,
                               Pg6MemoryBasicInformation* buffer,
                               size_t length) {
    return playgta6::os::win32::VirtualQuery(address, buffer, length);
}

uint32_t pg6_win32_tls_alloc(void) {
    return playgta6::os::win32::TlsAlloc();
}

int32_t pg6_win32_tls_free(uint32_t tls_index) {
    return playgta6::os::win32::TlsFree(tls_index) ? 1 : 0;
}

void* pg6_win32_tls_get_value(uint32_t tls_index) {
    return playgta6::os::win32::TlsGetValue(tls_index);
}

int32_t pg6_win32_tls_set_value(uint32_t tls_index, void* value) {
    return playgta6::os::win32::TlsSetValue(tls_index, value) ? 1 : 0;
}

void pg6_win32_initialize_srw_lock(Pg6SrwLock* srw_lock) {
    playgta6::os::win32::InitializeSRWLock(srw_lock);
}

void pg6_win32_acquire_srw_lock_exclusive(Pg6SrwLock* srw_lock) {
    if (playgta6::os::win32::TryAcquireSRWLockExclusive(srw_lock)) {
        return;
    }
    const playgta6::os::ThreadSpan frame_span(playgta6::os::SpanKind::Lock);  // contended
    playgta6::os::win32::AcquireSRWLockExclusive(srw_lock);
}

void pg6_win32_release_srw_lock_exclusive(Pg6SrwLock* srw_lock) {
    playgta6::os::win32::ReleaseSRWLockExclusive(srw_lock);
}

void pg6_win32_acquire_srw_lock_shared(Pg6SrwLock* srw_lock) {
    if (playgta6::os::win32::TryAcquireSRWLockShared(srw_lock)) {
        return;
    }
    const playgta6::os::ThreadSpan frame_span(playgta6::os::SpanKind::Lock);  // contended
    playgta6::os::win32::AcquireSRWLockShared(srw_lock);
}

void pg6_win32_release_srw_lock_shared(Pg6SrwLock* srw_lock) {
    playgta6::os::win32::ReleaseSRWLockShared(srw_lock);
}

int32_t pg6_win32_try_acquire_srw_lock_exclusive(Pg6SrwLock* srw_lock) {
    return playgta6::os::win32::TryAcquireSRWLockExclusive(srw_lock) ? 1 : 0;
}

int32_t pg6_win32_try_acquire_srw_lock_shared(Pg6SrwLock* srw_lock) {
    return playgta6::os::win32::TryAcquireSRWLockShared(srw_lock) ? 1 : 0;
}

void pg6_win32_initialize_critical_section(Pg6CriticalSection* critical_section) {
    playgta6::os::win32::InitializeCriticalSection(critical_section);
}

void pg6_win32_delete_critical_section(Pg6CriticalSection* critical_section) {
    playgta6::os::win32::DeleteCriticalSection(critical_section);
}

void pg6_win32_enter_critical_section(Pg6CriticalSection* critical_section) {
    if (playgta6::os::win32::TryEnterCriticalSection(critical_section)) {
        return;
    }
    const playgta6::os::ThreadSpan frame_span(playgta6::os::SpanKind::Lock);  // contended
    playgta6::os::win32::EnterCriticalSection(critical_section);
}

int32_t pg6_win32_try_enter_critical_section(Pg6CriticalSection* critical_section) {
    return playgta6::os::win32::TryEnterCriticalSection(critical_section) ? 1 : 0;
}

void pg6_win32_leave_critical_section(Pg6CriticalSection* critical_section) {
    playgta6::os::win32::LeaveCriticalSection(critical_section);
}

Pg6Handle pg6_win32_create_event_a(void* security_attributes,
                                   int32_t manual_reset,
                                   int32_t initial_state,
                                   const char* name) {
    return playgta6::os::win32::CreateEventA(
        security_attributes, manual_reset != 0, initial_state != 0, name);
}

Pg6Handle pg6_win32_create_event_w(void* security_attributes,
                                   int32_t manual_reset,
                                   int32_t initial_state,
                                   const char16_t* name) {
    return playgta6::os::win32::CreateEventW(
        security_attributes, manual_reset != 0, initial_state != 0, name);
}

int32_t pg6_win32_set_event(Pg6Handle event_handle) {
    return playgta6::os::win32::SetEvent(event_handle) ? 1 : 0;
}

int32_t pg6_win32_reset_event(Pg6Handle event_handle) {
    return playgta6::os::win32::ResetEvent(event_handle) ? 1 : 0;
}

uint32_t pg6_win32_wait_for_single_object(Pg6Handle handle, uint32_t timeout_ms) {
    if (timeout_ms != 0) {
        const playgta6::os::ThreadSpan frame_span(playgta6::os::SpanKind::Wait);
        const playgta6::os::host_sleep::GuestTimedWait tw(timeout_ms);
        const uint32_t r = playgta6::os::win32::WaitForSingleObject(handle, timeout_ms);
        tw.done(r == playgta6::os::win32::WAIT_TIMEOUT);
        return r;
    }
    return playgta6::os::win32::WaitForSingleObject(handle, timeout_ms);
}

Pg6Handle pg6_win32_create_file_a(const char* file_name,
                                  uint32_t desired_access,
                                  uint32_t share_mode,
                                  void* security_attributes,
                                  uint32_t creation_disposition,
                                  uint32_t flags_and_attributes,
                                  Pg6Handle template_file) {
    return playgta6::os::win32::CreateFileA(
        file_name, desired_access, share_mode, security_attributes,
        creation_disposition, flags_and_attributes, template_file);
}

Pg6Handle pg6_win32_create_file_w(const char16_t* file_name,
                                  uint32_t desired_access,
                                  uint32_t share_mode,
                                  void* security_attributes,
                                  uint32_t creation_disposition,
                                  uint32_t flags_and_attributes,
                                  Pg6Handle template_file) {
    return playgta6::os::win32::CreateFileW(
        file_name, desired_access, share_mode, security_attributes,
        creation_disposition, flags_and_attributes, template_file);
}

Pg6Handle pg6_win32_create_file_2(const char16_t* file_name,
                                  uint32_t desired_access,
                                  uint32_t share_mode,
                                  uint32_t creation_disposition,
                                  const Pg6CreateFile2Params* params) {
    uint32_t flags_and_attributes = 0;
    void* security_attributes = nullptr;
    Pg6Handle template_file{};
    if (params != nullptr) {
        if (params->size < sizeof(Pg6CreateFile2Params)) {
            playgta6::os::win32::SetLastError(playgta6::os::win32::ERROR_INVALID_PARAMETER);
            return playgta6::os::win32::INVALID_HANDLE_VALUE;
        }
        flags_and_attributes = params->file_attributes | params->file_flags | params->security_qos_flags;
        security_attributes = params->security_attributes;
        template_file = params->template_file;
    }
    return playgta6::os::win32::CreateFileW(file_name, desired_access, share_mode, security_attributes,
                                            creation_disposition, flags_and_attributes, template_file);
}

int32_t pg6_win32_read_file(Pg6Handle file_handle,
                            void* buffer,
                            uint32_t bytes_to_read,
                            uint32_t* bytes_read,
                            void* overlapped) {
    return playgta6::os::win32::ReadFile(
               file_handle, buffer, bytes_to_read, bytes_read, overlapped)
               ? 1
               : 0;
}

int32_t pg6_win32_write_file(Pg6Handle file_handle,
                             const void* buffer,
                             uint32_t bytes_to_write,
                             uint32_t* bytes_written,
                             void* overlapped) {
    return playgta6::os::win32::WriteFile(
               file_handle, buffer, bytes_to_write, bytes_written, overlapped)
               ? 1
               : 0;
}

int32_t pg6_win32_set_file_pointer_ex(Pg6Handle file_handle,
                                      int64_t distance_to_move,
                                      int64_t* new_file_pointer,
                                      uint32_t move_method) {
    return playgta6::os::win32::SetFilePointerEx(
               file_handle, distance_to_move, new_file_pointer, move_method)
               ? 1
               : 0;
}

int32_t pg6_win32_get_file_size_ex(Pg6Handle file_handle, int64_t* file_size) {
    return playgta6::os::win32::GetFileSizeEx(file_handle, file_size) ? 1 : 0;
}

int32_t pg6_win32_close_handle(Pg6Handle handle) {
    return playgta6::os::win32::CloseHandle(handle) ? 1 : 0;
}

int32_t pg6_win32_query_performance_counter(int64_t* performance_count) {
    return playgta6::os::win32::QueryPerformanceCounter(performance_count) ? 1 : 0;
}

int32_t pg6_win32_query_performance_frequency(int64_t* frequency) {
    return playgta6::os::win32::QueryPerformanceFrequency(frequency) ? 1 : 0;
}

uint64_t pg6_win32_get_tick_count64(void) {
    return playgta6::os::win32::GetTickCount64();
}

void pg6_win32_get_system_time_as_file_time(Pg6FileTime* system_time_as_file_time) {
    playgta6::os::win32::GetSystemTimeAsFileTime(system_time_as_file_time);
}

uint32_t pg6_win32_get_last_error(void) {
    return playgta6::os::win32::GetLastError();
}

void pg6_win32_set_last_error(uint32_t error_code) {
    playgta6::os::win32::SetLastError(error_code);
}

}  // extern "C"

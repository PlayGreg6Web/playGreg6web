#include "os/guest_window.h"
#include "os/xgameruntime_provider.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "guest/guest_callbacks.h"
#include "guest/guest_runtime.h"
#include "os/os_shim.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/xasync_provider.h"
#include "os/xbox_offline.h"
#include "os/xgameruntime.h"
#include "os/xgamesave_local.h"

// Evidence and mapping
// --------------------
// A static survey of the game executable (aggregate data only) found:
//   * one lazy loader: LoadLibraryExW("xgameruntime.dll") then GetProcAddress of QueryApiImpl,
//     InitializeApiImpl, InitializeApiImplEx, InitializeApiImplEx2, XErrorReport and
//     UninitializeApiImpl; a missing QueryApiImpl / XErrorReport / UninitializeApiImpl (or all
//     three Initialize* exports) fails the client with 0x89240101. Initialization tries
//     InitializeApiImplEx2(u64, u64, flags, options*) first, then Ex(u64, u64, flags), then
//     InitializeApiImpl(u32, u32); XErrorReport(HRESULT, const char*) reports client errors.
//   * QueryApiImpl(const GUID* provider, const GUID* iid, void** out) -> HRESULT, called by 161
//     one-per-API wrappers, each doing QueryApiImpl -> one vtable call -> Release (slot 2), with
//     no caching, no QueryInterface/AddRef: 19 (provider, iid) pairs, 17 providers, 322 vtable
//     call sites. REGDB_E_CLASSNOTREG (0x80040154) from QueryApiImpl is turned into
//     0x89240107 by the client; other failures are returned by the API wrapper as is.
// Slot -> GDK function mapping (argument counts exclude `this`; h/m/l = confidence):
//   {073b7dcb-...} XAsync/XTaskQueue: s3 XAsyncGetStatus(2) h, s4 XAsyncGetResultSize(2) m,
//     s5 XAsyncCancel(1) m, s6 XAsyncRun(2) h, s7 XAsyncBegin(5) h, s9 XAsyncSchedule(2) m,
//     s10 XAsyncComplete(3) h, s11 XAsyncGetResult(5) m, s12 XTaskQueueCreate(3) m,
//     s13 CreateComposite(3) h, s14 GetPort(3) h, s15 DuplicateHandle(2) h, s16 Dispatch(3) h,
//     s17 CloseHandle(1) h, s19 SubmitDelayedCallback(5) h, s22 Terminate(4) m,
//     s25 GetCurrentProcessTaskQueue(1) h, s29 ()->void called first by 58 wrappers
//     (XThreadAssertNotTimeSensitive) m. O22 implements s5..s7, s9..s11, s13 and s14 on the XAsync
//     provider framework (os/xasync_provider.h); the evidence's argument counts match the GDK
//     signatures: XAsyncCancel(block), XAsyncRun(block, work), XAsyncBegin(block, context,
//     identity, identityName, provider), XAsyncSchedule(block, delayMs), XAsyncComplete(block, hr,
//     requiredBufferSize), XAsyncGetResult(block, identity, bufferSize, buffer, bufferUsed),
//     XTaskQueueCreateComposite(workPort, completionPort, queue*), XTaskQueueGetPort(queue, port,
//     portHandle*). s8 has no call-site evidence (XAsyncBeginAlloc would take 7 arguments) and
//     stays a stub like the other unmapped slots.
//   {01acd177-...} XUser: s4 CloseHandle h, s7 AddAsync h, s8 AddResult h, s11 GetId m,
//     s20 CheckPrivilege m, s21/s22 ResolvePrivilegeWithUiAsync/Result m,
//     s23 GetTokenAndSignatureAsync(9) h, s24 ...ResultSize m, s33/s34 Register/Unregister
//     ForChangeEvent h; s9 GetLocalId(2) h: the slots follow the public header order (Duplicate,
//     Close, Compare, GetMaxUsers, AddAsync, AddResult, GetLocalId, FindUserByLocalId, GetId,
//     FindUserById, ...); the executable keeps {handle, s11 XUID, s9 8-byte value} per user and
//     rebuilds that record from the value through s10 (value, &handle), i.e. FindUserByLocalId.
//     s3 DuplicateHandle(2) h. s5 Compare, s10 FindUserByLocalId, s12 FindUserById, s14 GetState:
//     the single local offline user (owner decision 2026-11-27). Stub: s25 GetTokenAndSignatureResult. s13 GetIsGuest(2) h: the executable passes a one-byte
//     local and stores it as a flag (header order: FindUserById, GetIsGuest, ...); the local
//     offline user is not a guest. s19 GetAgeGroup(2) h (a 4-byte result the caller keeps only
//     when 1..3): the configured age group (--user-age-group, default Unknown).
//   {01acd177-...}/{cef4fac0-...} XUser extension: s3 XUserGetGamertag(5) m.
//   {8836fe87-...} s3 XGameRuntimeIsFeatureAvailable(1)->bool h.
//   {e349bd1a-...}/{1861cf2e-...} XSystem: s3 GetConsoleId(3) h, s4 GetXboxLiveSandboxId(3) h
//     (the configured console sandbox; none: E_NOTIMPL), s5 GetAppSpecificDeviceId E_NOTIMPL (owner decision). XSystemGetDeviceType /
//     GetAnalyticsInfo are never called.
//   {973a344e-...}/{2549f142-...} XGame: s3 XGameGetXboxTitleId(1) h, s4 XLaunchNewGame(3) h (self: relaunch
//     via kRelaunchSelfExitCode; another title: E_NOTIMPL).
//   {0dd112ac-...}/{b09d803c-...} XStore: s3 CreateContext h, s4 CloseContextHandle h, s28/s65 truthful
//     offline failures (owner decision 2026-11-27); the other used slots stay trapping stubs (O8 offline
//     policy: nothing about licences is invented).
//   {0dd112ac-...}/{2d42fea5-...} XStore extension: s71 AcquireLicenseForDurablesAsync, s72
//     AcquireLicenseForDurablesResult (O37: truthful synchronous E_NOTIMPL, claiming zero
//     ownership/entitlement; all other slots stay trapping stubs).
//   {37e56907-...}/{bf2346b2-...} XNetworking: s15 GetConnectivityHint h, s16/s17
//     Register/UnregisterConnectivityHintChanged h.
//   {af406016-...}/{0b9d556e-...} XPackage: s3 GetCurrentProcessPackageIdentifier(2) h (local
//     deterministic id), s4 IsPackagedProcess()->bool h, s5 CreateInstallationMonitor(6) h,
//     s6 CloseInstallationMonitorHandle(1) h, s7 GetInstallationProgress(2) h,
//     s9 RegisterInstallationProgressChanged(4) h (the local package is complete: progress is
//     always finished and launchable, and never changes), s39 EnumeratePackages(4) h (no local
//     content packages; game-package enumeration returns E_NOTIMPL), s37/s38 MountWithUiAsync(2)/
//     MountWithUiResult(2) h, s25 GetMountPath(3) h, s26 CloseMountHandle(1) h (the title's own
//     installed package mounts at the game-data root "G:\\"; any other identifier is not found).
//   {f4faf4d4-...}/{41a4e10c-...} XPersistentLocalStorage: s3 GetPathSize, s5 GetSpaceInfo, s6/s7 EnsureSpace; s4 GetPath(3) h ("T:\userdata\pls\",
//     a directory of the /userdata overlay).
//   {03f0fe74-...}/{35f07670-...}: s4 has the call shape of XDisplayTryEnableHdrMode(2) h
//     (returns Disabled: the runtime presents SDR).
//   {3e241977-...}/{d722b373-...} XSpeechSynthesizer (silent synthesizer: fixed handle, empty WAVE
//     streams). The executable's wrappers use s8 EnumerateInstalledVoices(2) h, s9 Create(1) h,
//     s10 CloseHandle(1), s11 SetDefaultVoice(1), s12 SetCustomVoice(2), s13 CreateStreamFromText(3),
//     s14 CloseStreamHandle(1), s15 GetStreamDataSize(2), s16 GetStreamData(4) (public header
//     order from s8), and s21 a second 3-argument stream creator: CreateStreamFromSsml.
//   {704c3f58-...}/{1bfff3af-...} XGameSave: s3 InitializeProvider(4) h, s4 InitializeProviderAsync(4) h,
//     s5 InitializeProviderResult, s6 CloseProvider (O34: a local provider on the host directory
//     --save-dir, never any cloud sync; s5/s6 by public header order), s13
//     EnumerateContainerInfoByName(provider, prefix, context, callback) and s14
//     EnumerateContainerInfo(provider, context, callback) (the title calls s13 with "Player" and
//     "SettingsProfileSettings", s14 once; the callback is a code address and compares the name).
//     R40, from the title's save manager (container handle at +0xc0, update handle at +0xc8,
//     provider at +0x88): s16 CreateContainer(provider, name, handle*) h (also called before every
//     read and write), s17 CloseContainer(handle) h (the manager's reset), s19
//     EnumerateBlobInfoByName(container, "Save Game Header", context, callback) h (the callback
//     sizes the read buffer as 24 + strlen(name) + 1 + size, i.e. XGameSaveBlob is {name, size,
//     data}), s20 ReadBlobData(container, names, &count, size, blobs) h, s21/s22
//     ReadBlobDataAsync(container, names, u32 count, block) / Result(block, size, blobs, &count) h,
//     s23 CreateUpdate(container, displayName, handle*) h, s24 CloseUpdate h, s25
//     SubmitBlobWrite(update, name, data, size) h (header 0x128 bytes + payload), s28/s29
//     SubmitUpdateAsync(update, block) / Result(block) h, s8/s9 GetRemainingQuotaAsync/Result h,
//     s11/s12 DeleteContainerAsync/Result h; s7, s10, s18, s26, s27 (no title wrappers) by the
//     same order m. s15 (no wrapper; GetContainerInfo; the public header has no such function, so
//     its signature is unknown) answers E_NOTIMPL without touching any argument.
//   R40 non-trapping stub-only interfaces (every slot logs, then answers one documented HRESULT):
//     events {bbfbdcc7-...} S_OK, shell {1b339674-...} and capture {a4f1aee2-...}
//     HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED), XGameUi {dfcd4649-...} E_ABORT.
//   {b884675d-...}: s3 is called through a wrapper that takes one pointer, passes a zeroed 0x90-byte
//     local as the hidden return slot and copies 0x90 bytes from the returned pointer: a
//     no-argument function returning a 144-byte struct by value, i.e. XSystemGetAnalyticsInfo()
//     -> XSystemAnalyticsInfo {XVersion osVersion, hostingOsVersion; char family[64], form[64]}.

namespace playgta6::os::gdk::provider {

namespace com = playgta6::guest::com;
namespace cbk = playgta6::guest::callbacks;
using com::CallContext;
using com::GuestPtr;
using com::Guid;
using com::OutPtr;

namespace {

// ---------------------------------------------------------------------------
// Guest-visible handles
// ---------------------------------------------------------------------------

// Starvation-free 32-bit atomic RW lock (reader-concurrent on Windows, Linux, and Emscripten).
class ProviderRwLock {
public:
    struct ReadGuard {
        const ProviderRwLock& lock;
        explicit ReadGuard(const ProviderRwLock& l) : lock(l) { lock.lock_shared(); }
        ~ReadGuard() { lock.unlock_shared(); }
        ReadGuard(const ReadGuard&) = delete;
        ReadGuard& operator=(const ReadGuard&) = delete;
    };

    struct WriteGuard {
        const ProviderRwLock& lock;
        std::lock_guard<std::mutex> mlock;
        explicit WriteGuard(const ProviderRwLock& l) : lock(l), mlock(l.write_mutex_) {
            lock.lock_exclusive_under_mutex();
        }
        ~WriteGuard() { lock.unlock_exclusive_under_mutex(); }
        WriteGuard(const WriteGuard&) = delete;
        WriteGuard& operator=(const WriteGuard&) = delete;
    };

private:
    static constexpr uint32_t kWriterFlag = 0x80000000u;
    static constexpr uint32_t kReaderMask = 0x7FFFFFFFu;

    void lock_shared() const {
        uint32_t s = state_.load(std::memory_order_relaxed);
        for (;;) {
            if ((s & kWriterFlag) != 0) {
                state_.wait(s, std::memory_order_relaxed);
                s = state_.load(std::memory_order_relaxed);
                continue;
            }
            if (state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
                                             std::memory_order_relaxed)) {
                return;
            }
        }
    }

    void unlock_shared() const {
        const uint32_t prev = state_.fetch_sub(1u, std::memory_order_acq_rel);
        if (prev == (kWriterFlag | 1u)) {
            state_.notify_all();
        }
    }

    void lock_exclusive_under_mutex() const {
        uint32_t s = state_.fetch_or(kWriterFlag, std::memory_order_acq_rel) | kWriterFlag;
        while ((s & kReaderMask) != 0) {
            state_.wait(s, std::memory_order_acquire);
            s = state_.load(std::memory_order_acquire);
        }
    }

    void unlock_exclusive_under_mutex() const {
        state_.fetch_and(~kWriterFlag, std::memory_order_acq_rel);
        state_.notify_all();
    }

    mutable std::mutex write_mutex_;
    mutable std::atomic<uint32_t> state_{0};
};

// XTaskQueue / XUser / XStore handles given to guest code are the host shims' handle values
// (64-bit, opaque to the guest). Every one handed out is counted here, so a bogus handle coming
// back is rejected with a diagnostic instead of being dereferenced by a shim.
class HandleTable {
public:
    HandleTable() : slots_(kInitialCapacity) {}

    void add(const void* handle) {
        if (handle == nullptr) {
            return;
        }
        ProviderRwLock::WriteGuard guard(lock_);
        if ((live_ + 1) * 3 >= slots_.size() * 2) {
            rehash_locked(slots_.size() * 2);
        }
        const uintptr_t key = reinterpret_cast<uintptr_t>(handle);
        const size_t mask = slots_.size() - 1;
        size_t idx = hash_key(key, mask);
        for (;;) {
            Slot& s = slots_[idx];
            if (s.key == 0) {
                s.key = key;
                s.count = 1;
                ++live_;
                size_atomic_.store(live_, std::memory_order_release);
                return;
            }
            if (s.key == key) {
                ++s.count;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    bool remove(const void* handle) {
        if (handle == nullptr) {
            return false;
        }
        ProviderRwLock::WriteGuard guard(lock_);
        const uintptr_t key = reinterpret_cast<uintptr_t>(handle);
        const size_t mask = slots_.size() - 1;
        size_t idx = hash_key(key, mask);
        for (;;) {
            Slot& s = slots_[idx];
            if (s.key == 0) {
                return false;
            }
            if (s.key == key) {
                if (--s.count == 0) {
                    erase_slot_locked(idx);
                    --live_;
                    size_atomic_.store(live_, std::memory_order_release);
                    return true;
                }
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    bool contains(const void* handle) const {
        if (handle == nullptr || size_atomic_.load(std::memory_order_acquire) == 0) {
            return false;
        }
        ProviderRwLock::ReadGuard guard(lock_);
        const uintptr_t key = reinterpret_cast<uintptr_t>(handle);
        const size_t mask = slots_.size() - 1;
        size_t idx = hash_key(key, mask);
        for (;;) {
            const Slot& s = slots_[idx];
            if (s.key == 0) {
                return false;
            }
            if (s.key == key) {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    void clear() {
        ProviderRwLock::WriteGuard guard(lock_);
        for (Slot& s : slots_) {
            s.key = 0;
            s.count = 0;
        }
        live_ = 0;
        size_atomic_.store(0, std::memory_order_release);
    }

    size_t size() const { return size_atomic_.load(std::memory_order_acquire); }

private:
    static constexpr size_t kInitialCapacity = 64;
    struct Slot {
        uintptr_t key = 0;
        uint64_t count = 0;
    };

    static size_t hash_key(uintptr_t key, size_t mask) {
        uint64_t h = (static_cast<uint64_t>(key) >> 3) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
        return static_cast<size_t>(h) & mask;
    }

    void erase_slot_locked(size_t pos) {
        const size_t mask = slots_.size() - 1;
        size_t hole = pos;
        size_t cur = (hole + 1) & mask;
        while (slots_[cur].key != 0) {
            const size_t home = hash_key(slots_[cur].key, mask);
            const bool wraps = (cur < hole) ? (home > cur && home <= hole)
                                            : (home <= hole || home > cur);
            if (wraps) {
                slots_[hole] = slots_[cur];
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        slots_[hole] = Slot{};
    }

    void rehash_locked(size_t new_cap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(new_cap, Slot{});
        const size_t mask = new_cap - 1;
        for (const Slot& s : old) {
            if (s.key != 0) {
                size_t idx = hash_key(s.key, mask);
                while (slots_[idx].key != 0) {
                    idx = (idx + 1) & mask;
                }
                slots_[idx] = s;
            }
        }
    }

    mutable ProviderRwLock lock_;
    std::vector<Slot> slots_;
    size_t live_ = 0;
    std::atomic<size_t> size_atomic_{0};
};

HandleTable& queues() {
    static HandleTable t;
    return t;
}
HandleTable& users() {
    static HandleTable t;
    return t;
}
HandleTable& stores() {
    static HandleTable t;
    return t;
}
HandleTable& ports() {
    static HandleTable t;
    return t;
}
HandleTable& installation_monitors() {
    static HandleTable t;
    return t;
}
HandleTable& package_mounts() {
    static HandleTable t;
    return t;
}

template <typename T>
T* from_guest(uint64_t value) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(value));
}

uint64_t to_guest(const void* handle) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(handle));
}

bool check_handle(HandleTable& table, uint64_t value, const char* what) {
    if (value != 0 && table.contains(from_guest<void>(value))) {
        return true;
    }
    com::detail::log_bad_pointer(what, value);
    return false;
}

// Process task queue reference handed out by GetCurrentProcessTaskQueue (null queue argument).
bool optional_queue_ok(uint64_t value) {
    return value == 0 || check_handle(queues(), value, "XTaskQueue handle");
}

// Bounded FIFO tracker for guest XAsyncBlock shadows started through this provider. Operations
// without a Result getter (e.g. XAsyncRun, XUserGetTokenAndSignatureAsync, or abandoned calls)
// otherwise keep their host shadow in guest_callbacks indefinitely; this reclaims finished
// (!xasync_in_flight) shadows once more than kMaxTrackedShadows are tracked while never touching
// in-flight operations or recent completed blocks.
class GuestShadowTracker {
public:
    static constexpr size_t kMaxTrackedShadows = 64;

    GuestShadowTracker() { order_.reserve(kMaxTrackedShadows + 4); }

    void track_and_reclaim(uint64_t guest_block) {
        uint64_t stack_end[kMaxTrackedShadows];
        size_t stack_count = 0;
        std::vector<uint64_t> overflow_end;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto existing = std::find(order_.begin(), order_.end(), guest_block);
            if (existing != order_.end()) {
                order_.erase(existing);
            }
            if (order_.size() >= kMaxTrackedShadows) {
                size_t write = 0;
                const size_t n = order_.size();
                size_t remaining = n;
                for (size_t read = 0; read < n; ++read) {
                    const uint64_t candidate = order_[read];
                    if (remaining >= kMaxTrackedShadows) {
                        Pg6XAsyncBlock* shadow = cbk::async_shadow_find(candidate);
                        if (shadow == nullptr) {
                            --remaining;
                            continue;
                        }
                        if (!xasync_in_flight(shadow)) {
                            if (stack_count < kMaxTrackedShadows) {
                                stack_end[stack_count++] = candidate;
                            } else {
                                overflow_end.push_back(candidate);
                            }
                            --remaining;
                            continue;
                        }
                    }
                    order_[write++] = candidate;
                }
                order_.resize(write);
            }
            order_.push_back(guest_block);
            size_atomic_.store(order_.size(), std::memory_order_release);
        }
        for (size_t i = 0; i < stack_count; ++i) {
            cbk::async_shadow_end(stack_end[i]);
        }
        for (uint64_t va : overflow_end) {
            cbk::async_shadow_end(va);
        }
    }

    void untrack(uint64_t guest_block) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = std::find(order_.begin(), order_.end(), guest_block);
        if (it != order_.end()) {
            order_.erase(it);
            size_atomic_.store(order_.size(), std::memory_order_release);
        }
    }

    size_t size() const { return size_atomic_.load(std::memory_order_acquire); }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        order_.clear();
        size_atomic_.store(0, std::memory_order_release);
    }

private:
    mutable std::mutex mutex_;
    std::vector<uint64_t> order_;
    std::atomic<size_t> size_atomic_{0};
};

GuestShadowTracker& shadow_tracker() {
    static GuestShadowTracker instance;
    return instance;
}

// Begins a shadowed async call for a guest XAsyncBlock (validates its queue first).
Pg6XAsyncBlock* begin_async(uint64_t guest_block) {
    cbk::GuestAsyncBlock guest{};
    if (guest_block == 0 || !com::read_guest(guest_block, guest)) {
        com::detail::log_bad_pointer("XAsyncBlock", guest_block);
        return nullptr;
    }
    if (!optional_queue_ok(guest.queue)) {
        return nullptr;
    }
    Pg6XAsyncBlock* shadow = cbk::async_shadow_begin(guest_block);
    if (shadow != nullptr) {
        shadow_tracker().track_and_reclaim(guest_block);
    }
    return shadow;
}

void end_async(uint64_t guest_block) {
    cbk::async_shadow_end(guest_block);
    if (cbk::async_shadow_find(guest_block) == nullptr) {
        shadow_tracker().untrack(guest_block);
    }
}

Pg6XAsyncBlock* find_async(uint64_t guest_block) {
    Pg6XAsyncBlock* shadow = cbk::async_shadow_find(guest_block);
    if (shadow == nullptr) {
        com::detail::log_bad_pointer("XAsyncBlock (no operation started on it)", guest_block);
    }
    return shadow;
}

// ---------------------------------------------------------------------------
// Guest async providers (O22)
// ---------------------------------------------------------------------------

// XAsyncProviderData in guest memory (Win64 layout).
struct GuestAsyncProviderData {
    uint64_t async;        // XAsyncBlock* (the guest block)
    uint64_t buffer_size;  // size_t
    uint64_t buffer;       // void*
    uint64_t context;      // void*
};
static_assert(sizeof(GuestAsyncProviderData) == 32, "XAsyncProviderData is 32 bytes on x64");
static_assert(offsetof(GuestAsyncProviderData, buffer_size) == 8);
static_assert(offsetof(GuestAsyncProviderData, buffer) == 16);
static_assert(offsetof(GuestAsyncProviderData, context) == 24);

// A guest XAsyncProvider function behind the framework. Its XAsyncProviderData lives in guest
// memory for the operation's lifetime; `async` is the guest block, `buffer` (GetResult) the guest
// buffer. DoWork is a queue callback and runs as a top-level callback; Begin, GetResult, Cancel
// and Cleanup run in the guest frames that caused them. A provider call left by an unwind (an
// exception caught by an outer guest frame) counts as failed with E_ABORT.
class GuestProvider final : public XAsyncProviderImpl {
public:
    GuestProvider(uint64_t function, uint64_t guest_block, uint64_t context) : function_(function) {
        data_ = com::guest_alloc(sizeof(GuestAsyncProviderData));
        const GuestAsyncProviderData data{guest_block, 0, 0, context};
        if (data_ != 0 && !com::write_guest(data_, data)) {
            com::guest_free(data_);
            data_ = 0;
        }
    }
    ~GuestProvider() override {
        if (data_ != 0) {
            com::guest_free(data_);
        }
    }
    bool ok() const { return data_ != 0; }

    HResult call(XAsyncOp op, XAsyncBlock* /*shadow*/, size_t buffer_size, uint64_t buffer) override {
        if (op == XAsyncOp::GetResult) {
            const uint64_t pair[2] = {static_cast<uint64_t>(buffer_size), buffer};
            com::write_guest(data_ + offsetof(GuestAsyncProviderData, buffer_size), pair, sizeof(pair));
        }
        playgta6::GuestState& state = com::current_guest_state();
        const com::GuestFunction<int32_t(uint32_t, uint64_t)> provider(function_);
        const auto code = static_cast<uint32_t>(op);
        const int32_t hr = op == XAsyncOp::DoWork ? provider.call_top_level(state, code, data_)
                                                  : provider.call(state, code, data_);
        return playgta6::guest::unwind_pending(state) ? E_ABORT_HR : hr;
    }

private:
    uint64_t function_ = 0;
    uint64_t data_ = 0;
};

std::string guest_string(uint64_t va, size_t max) {
    std::string text;
    if (va == 0 || max == 0) {
        return text;
    }
    char chunk[64];
    size_t offset = 0;
    while (offset < max) {
        const uint64_t cur = va + offset;
        const size_t page_rem = 4096u - static_cast<size_t>(cur & 4095u);
        const size_t to_read = std::min({sizeof(chunk), max - offset, page_rem});
        if (!com::read_guest(cur, chunk, to_read)) {
            // Partial-page fallback (only if a custom reader fails on chunk reads).
            for (size_t j = 0; j < to_read; ++j) {
                char c = 0;
                if (!com::read_guest(cur + j, &c, 1) || c == 0) {
                    return text;
                }
                text.push_back(c);
            }
            offset += to_read;
            continue;
        }
        const void* nul = std::memchr(chunk, '\0', to_read);
        if (nul != nullptr) {
            text.append(chunk, static_cast<const char*>(nul) - chunk);
            break;
        }
        text.append(chunk, to_read);
        offset += to_read;
    }
    return text;
}

// ---------------------------------------------------------------------------
// Delayed task queue callbacks
// ---------------------------------------------------------------------------

// XTaskQueueSubmitDelayedCallback: the O5 queue has no timers, so delayed submissions wait on
// one scheduler thread and are submitted when due (a zero delay submits immediately).
class DelayScheduler {
public:
    struct Item {
        std::chrono::steady_clock::time_point due;
        Pg6XTaskQueueHandle queue;
        uint32_t port;
        cbk::HostCallback<Pg6XTaskQueueCallback> callback;
    };

    void schedule(Item item) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!thread_.joinable()) {
            thread_ = std::thread([this] { run(); });
        }
        pg6_gdk_xtask_queue_duplicate_handle(item.queue, &item.queue);  // keep the queue alive
        const bool wake = items_.empty() || item.due < items_.begin()->first;
        items_.emplace(item.due, item);
        if (wake) {
            cv_.notify_one();
        }
    }

    void cancel_queue(Pg6XTaskQueueHandle target) {
        if (target == nullptr) {
            return;
        }
        std::vector<Item> canceled;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = items_.begin(); it != items_.end();) {
                if (it->second.queue == target) {
                    canceled.push_back(it->second);
                    it = items_.erase(it);
                } else {
                    ++it;
                }
            }
            if (!canceled.empty()) {
                cv_.notify_all();
            }
        }
        for (Item& item : canceled) {
            if (item.callback.function != nullptr) {
                item.callback.function(item.callback.context, true);
            } else {
                cbk::destroy_trampoline(item.callback.trampoline);
            }
            pg6_gdk_xtask_queue_close_handle(item.queue);
        }
    }

    void reset() {
        std::vector<Item> dropped;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto& [due, item] : items_) {
                (void)due;
                dropped.push_back(item);
            }
            items_.clear();
            cv_.notify_all();
        }
        for (Item& item : dropped) {
            cbk::destroy_trampoline(item.callback.trampoline);
            pg6_gdk_xtask_queue_close_handle(item.queue);
        }
    }

    ~DelayScheduler() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            cv_.notify_all();
        }
        if (thread_.joinable()) {
            thread_.join();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [due, item] : items_) {
            (void)due;
            cbk::destroy_trampoline(item.callback.trampoline);
            pg6_gdk_xtask_queue_close_handle(item.queue);
        }
        items_.clear();
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_) {
            if (items_.empty()) {
                cv_.wait(lock);
                continue;
            }
            auto it = items_.begin();
            if (std::chrono::steady_clock::now() < it->first) {
                cv_.wait_until(lock, it->first);
                continue;
            }
            Item item = it->second;
            items_.erase(it);
            lock.unlock();
            if (pg6_gdk_xtask_queue_submit_callback(item.queue, item.port, item.callback.context,
                                                    item.callback.function) < 0) {
                cbk::destroy_trampoline(item.callback.trampoline);
            }
            pg6_gdk_xtask_queue_close_handle(item.queue);
            lock.lock();
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::multimap<std::chrono::steady_clock::time_point, Item> items_;
    std::thread thread_;
    bool stop_ = false;
};

DelayScheduler& delay_scheduler() {
    static DelayScheduler instance;
    return instance;
}

// ---------------------------------------------------------------------------
// Interface implementations
// ---------------------------------------------------------------------------

// {073b7dcb-1fcf-4030-94be-e3c9eb623428}: XAsync + XTaskQueue (+ XThread).
class AsyncQueueApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XAsync/XTaskQueue";

    int32_t GetStatus(uint64_t block, bool wait) {
        Pg6XAsyncBlock* shadow = find_async(block);
        return shadow != nullptr ? pg6_gdk_xasync_get_status(shadow, wait ? 1 : 0) : E_INVALIDARG_HR;
    }

    int32_t GetResultSize(uint64_t block, GuestPtr<uint64_t> size) {
        Pg6XAsyncBlock* shadow = find_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        size_t host_size = 0;
        const int32_t hr = pg6_gdk_xasync_get_result_size(shadow, &host_size);
        if (!size.is_null()) {
            size.write(static_cast<uint64_t>(host_size));
        }
        return hr;
    }

    int32_t Create(uint32_t work_mode, uint32_t completion_mode, OutPtr queue) {
        if (queue.is_null()) {
            return E_POINTER_HR;
        }
        Pg6XTaskQueueHandle handle = nullptr;
        const int32_t hr = pg6_gdk_xtask_queue_create(work_mode, completion_mode, &handle);
        queues().add(handle);
        queue.write(to_guest(handle));
        return hr;
    }

    int32_t DuplicateHandle(uint64_t queue, OutPtr duplicated) {
        if (duplicated.is_null()) {
            return E_POINTER_HR;
        }
        duplicated.write(0);
        if (!check_handle(queues(), queue, "XTaskQueue handle")) {
            return E_INVALIDARG_HR;
        }
        Pg6XTaskQueueHandle handle = nullptr;
        const int32_t hr = pg6_gdk_xtask_queue_duplicate_handle(from_guest<Pg6XTaskQueue>(queue), &handle);
        queues().add(handle);
        duplicated.write(to_guest(handle));
        return hr;
    }

    bool Dispatch(uint64_t queue, uint32_t port, uint32_t timeout_ms) {
        if (!check_handle(queues(), queue, "XTaskQueue handle")) {
            return false;
        }
        return pg6_gdk_xtask_queue_dispatch(from_guest<Pg6XTaskQueue>(queue), port, timeout_ms) != 0;
    }

    void CloseHandle(uint64_t queue) {
        if (check_handle(queues(), queue, "XTaskQueue handle")) {
            auto* host_queue = from_guest<Pg6XTaskQueue>(queue);
            if (queues().remove(host_queue)) {
                std::lock_guard<std::mutex> lock(meta_mutex_);
                composite_queues_.erase(host_queue);
                auto pit = owned_ports_.find(host_queue);
                if (pit != owned_ports_.end()) {
                    for (const void* p : pit->second) {
                        if (p != nullptr) {
                            ports().remove(p);
                        }
                    }
                    owned_ports_.erase(pit);
                }
            }
            pg6_gdk_xtask_queue_close_handle(host_queue);
        }
    }

    int32_t SubmitCallback(uint64_t queue, uint32_t port, uint64_t context, uint64_t callback) {
        return SubmitDelayedCallback(queue, port, 0, context, callback);
    }

    int32_t SubmitDelayedCallback(uint64_t queue, uint32_t port, uint32_t delay_ms, uint64_t context,
                                  uint64_t callback) {
        if (callback == 0 || port > 1 || !check_handle(queues(), queue, "XTaskQueue handle")) {
            return E_INVALIDARG_HR;
        }
        cbk::HostCallback<Pg6XTaskQueueCallback> cb = cbk::adapt_task_queue_callback(callback, context);
        auto* host_queue = from_guest<Pg6XTaskQueue>(queue);
        if (delay_ms == 0) {
            const int32_t hr = pg6_gdk_xtask_queue_submit_callback(host_queue, port, cb.context, cb.function);
            if (hr < 0) {
                cbk::destroy_trampoline(cb.trampoline);
            }
            return hr;
        }
        delay_scheduler().schedule(DelayScheduler::Item{
            std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms), host_queue, port, cb});
        return S_OK_HR;
    }

    int32_t RegisterMonitor(uint64_t queue, uint64_t /*context*/, uint64_t callback, GuestPtr<uint64_t> token) {
        if (!check_handle(queues(), queue, "XTaskQueue handle") || callback == 0 || token.is_null()) {
            return E_INVALIDARG_HR;
        }
        uint64_t t = 0;
        {
            std::lock_guard<std::mutex> lock(meta_mutex_);
            t = next_monitor_token_++;
            monitor_tokens_.insert(t);
        }
        return token.write(t) ? S_OK_HR : E_INVALIDARG_HR;
    }

    void UnregisterMonitor(uint64_t queue, uint64_t token) {
        if (!check_handle(queues(), queue, "XTaskQueue handle")) {
            return;
        }
        std::lock_guard<std::mutex> lock(meta_mutex_);
        monitor_tokens_.erase(token);
    }

    int32_t Terminate(uint64_t queue, bool wait, uint64_t context, uint64_t callback) {
        if (!check_handle(queues(), queue, "XTaskQueue handle")) {
            return E_INVALIDARG_HR;
        }
        auto* host_queue = from_guest<Pg6XTaskQueue>(queue);
        delay_scheduler().cancel_queue(host_queue);
        if (callback == 0) {
            return pg6_gdk_xtask_queue_terminate(host_queue, wait ? 1 : 0, nullptr, nullptr);
        }
        cbk::HostCallback<Pg6XTaskQueueTerminatedCallback> cb =
            cbk::adapt_task_queue_terminated_callback(callback, context);
        const int32_t hr = pg6_gdk_xtask_queue_terminate(host_queue, wait ? 1 : 0, cb.context, cb.function);
        if (hr < 0) {
            cbk::destroy_trampoline(cb.trampoline);
        }
        return hr;
    }

    bool GetCurrentProcessTaskQueue(OutPtr queue) {
        if (queue.is_null()) {
            return false;
        }
        Pg6XTaskQueueHandle handle = nullptr;
        const bool ok = pg6_gdk_xtask_queue_get_current_process_task_queue(&handle) != 0;
        queues().add(handle);
        queue.write(to_guest(handle));
        return ok;
    }

    // XThreadAssertNotTimeSensitive (called at the top of 58 API wrappers): nothing to check.
    void AssertNotTimeSensitive() {}

    // XAsync provider API (O22, os/xasync_provider.h) on the guest block's shadow.
    void Cancel(uint64_t block) {
        if (Pg6XAsyncBlock* shadow = find_async(block)) {
            XAsyncCancel(shadow);
        }
    }

    int32_t Run(uint64_t block, uint64_t work) {
        if (work == 0) {
            return E_INVALIDARG_HR;
        }
        Pg6XAsyncBlock* shadow = begin_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        const int32_t hr = XAsyncRunWith(shadow, [work, block](XAsyncBlock*) -> HResult {
            // DoWork of the queue: a top-level callback.
            return com::GuestFunction<int32_t(uint64_t)>(work).call_top_level(com::current_guest_state(), block);
        });
        if (hr < 0) {
            end_async(block);
        }
        return hr;
    }

    int32_t Begin(uint64_t block, uint64_t context, uint64_t identity, uint64_t identity_name, uint64_t provider) {
        if (provider == 0) {
            return E_INVALIDARG_HR;
        }
        Pg6XAsyncBlock* shadow = begin_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        auto adapter = std::make_unique<GuestProvider>(provider, block, context);
        if (!adapter->ok()) {
            end_async(block);
            return E_OUTOFMEMORY_HR;
        }
        const std::string name = guest_string(identity_name, 128);
        const int32_t hr = XAsyncBeginWith(shadow, std::move(adapter), identity, name.c_str());
        if (hr < 0) {
            end_async(block);
        }
        return hr;
    }

    int32_t Schedule(uint64_t block, uint32_t delay_ms) {
        Pg6XAsyncBlock* shadow = find_async(block);
        return shadow != nullptr ? XAsyncSchedule(shadow, delay_ms) : E_INVALIDARG_HR;
    }

    void Complete(uint64_t block, int32_t result, uint64_t required_buffer_size) {
        if (Pg6XAsyncBlock* shadow = find_async(block)) {
            XAsyncComplete(shadow, result, static_cast<size_t>(required_buffer_size));
        }
    }

    int32_t GetResult(uint64_t block, uint64_t identity, uint64_t buffer_size, uint64_t buffer,
                      GuestPtr<uint64_t> buffer_used) {
        if (!buffer_used.is_null()) {
            buffer_used.write(0);
        }
        Pg6XAsyncBlock* shadow = find_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        size_t used = 0;
        const int32_t hr = XAsyncGetResultWith(shadow, identity, static_cast<size_t>(buffer_size), buffer, &used);
        if (!buffer_used.is_null()) {
            buffer_used.write(static_cast<uint64_t>(used));
        }
        return hr;
    }

    int32_t CreateComposite(uint64_t work_port, uint64_t completion_port, OutPtr queue) {
        if (queue.is_null()) {
            return E_POINTER_HR;
        }
        queue.write(0);
        if (!check_handle(ports(), work_port, "XTaskQueuePortHandle") ||
            !check_handle(ports(), completion_port, "XTaskQueuePortHandle")) {
            return E_INVALIDARG_HR;
        }
        Pg6XTaskQueueHandle handle = nullptr;
        const int32_t hr = pg6_gdk_xtask_queue_create_composite(from_guest<Pg6XTaskQueuePort>(work_port),
                                                                from_guest<Pg6XTaskQueuePort>(completion_port), &handle);
        if (handle != nullptr) {
            queues().add(handle);
            std::lock_guard<std::mutex> lock(meta_mutex_);
            composite_queues_.insert(handle);
        }
        queue.write(to_guest(handle));
        return hr;
    }

    int32_t GetPort(uint64_t queue, uint32_t port, OutPtr port_handle) {
        if (port_handle.is_null()) {
            return E_POINTER_HR;
        }
        port_handle.write(0);
        if (!check_handle(queues(), queue, "XTaskQueue handle")) {
            return E_INVALIDARG_HR;
        }
        auto* host_queue = from_guest<Pg6XTaskQueue>(queue);
        Pg6XTaskQueuePortHandle handle = nullptr;
        const int32_t hr = pg6_gdk_xtask_queue_get_port(host_queue, port, &handle);
        if (handle != nullptr) {
            if (!ports().contains(handle)) {
                ports().add(handle);
            }
            if (port <= 1) {
                std::lock_guard<std::mutex> lock(meta_mutex_);
                if (composite_queues_.count(host_queue) == 0) {
                    owned_ports_[host_queue][port] = handle;
                }
            }
        }
        port_handle.write(to_guest(handle));
        return hr;
    }

private:
    std::mutex meta_mutex_;
    std::unordered_set<const void*> composite_queues_;
    std::unordered_map<const void*, std::array<const void*, 2>> owned_ports_;
    std::unordered_set<uint64_t> monitor_tokens_;
    uint64_t next_monitor_token_ = 1;
};

// {01acd177-91f9-4763-a38e-ccbb55ce32e0}: XUser.
// Configured age group of the local user (set_user_age_group).
std::atomic<uint32_t> g_user_age_group{static_cast<uint32_t>(UserAgeGroup::Unknown)};

struct UserChangeTokens {
    std::mutex mutex;
    std::unordered_set<uint64_t> active;
    uint64_t next = 1;
};

UserChangeTokens& user_change_tokens() {
    static UserChangeTokens instance;
    return instance;
}

class UserApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XUser";

    void CloseHandle(uint64_t user) {
        if (check_handle(users(), user, "XUserHandle")) {
            users().remove(from_guest<void>(user));
            pg6_gdk_xuser_close_handle(from_guest<Pg6XUser>(user));
        }
    }

    int32_t AddAsync(uint32_t options, uint64_t block) {
        Pg6XAsyncBlock* shadow = begin_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        const int32_t hr = pg6_gdk_xuser_add_async(options, shadow);
        if (hr < 0) {
            end_async(block);
        }
        return hr;
    }

    int32_t AddResult(uint64_t block, OutPtr user) {
        if (user.is_null()) {
            return E_POINTER_HR;
        }
        user.write(0);
        Pg6XAsyncBlock* shadow = find_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        Pg6XUserHandle handle = nullptr;
        const int32_t hr = pg6_gdk_xuser_add_result(shadow, &handle);
        if (hr != E_PENDING_HR) {
            end_async(block);
        }
        if (handle != nullptr) {
            if (!user.write(to_guest(handle))) {
                pg6_gdk_xuser_close_handle(handle);
                return E_INVALIDARG_HR;
            }
            users().add(handle);
        }
        return hr;
    }

    int32_t GetId(uint64_t user, GuestPtr<uint64_t> id) {
        if (!check_handle(users(), user, "XUserHandle")) {
            return E_INVALIDARG_HR;
        }
        uint64_t xuid = 0;
        const int32_t hr = pg6_gdk_xuser_get_id(from_guest<Pg6XUser>(user), &xuid);
        if (id.is_null()) {
            return E_INVALIDARG_HR;
        }
        id.write(xuid);
        return hr;
    }

    // s3 XUserDuplicateHandle(user, XUserHandle* duplicated): a new handle to the same local user
    // (closed independently with s4).
    int32_t DuplicateHandle(uint64_t user, OutPtr duplicated) {
        if (duplicated.is_null() || !duplicated.write(0) || !check_handle(users(), user, "XUserHandle")) {
            return E_INVALIDARG_HR;
        }
        Pg6XUserHandle copy = nullptr;
        const int32_t hr = gdk::XUserDuplicateHandle(from_guest<Pg6XUser>(user), &copy);
        if (hr < 0 || copy == nullptr) {
            return hr < 0 ? hr : E_INVALIDARG_HR;
        }
        users().add(copy);
        duplicated.write(to_guest(copy));
        return S_OK_HR;
    }

    // Owner decision 2026-11-27 (docs/HARD_STOPS.md 7.2): XUserCompare, XUserFindUserByLocalId,
    // XUserFindUserById and XUserGetState answer for the single local offline user only. They claim
    // a local session, never a token or online access (slots 23/24 keep failing offline).

    // s5 XUserCompare(user1, user2) -> int: 0 when both handles refer to the same local user
    // (compared by XUID, so duplicate handles match), non-zero otherwise or for an invalid handle.
    int32_t Compare(uint64_t user1, uint64_t user2) {
        if (!check_handle(users(), user1, "XUserHandle") || !check_handle(users(), user2, "XUserHandle")) {
            return -1;
        }
        uint64_t a = 0;
        uint64_t b = 0;
        if (pg6_gdk_xuser_get_id(from_guest<Pg6XUser>(user1), &a) < 0 ||
            pg6_gdk_xuser_get_id(from_guest<Pg6XUser>(user2), &b) < 0) {
            return -1;
        }
        return a == b ? 0 : (a < b ? -1 : 1);
    }

    // s10 XUserFindUserByLocalId(XUserLocalId, XUserHandle*) / s12 XUserFindUserById(xuid,
    // XUserHandle*): a new handle when the id is our local user's and that user has been added
    // (a handle is open); otherwise E_GAMEUSER_USER_NOT_FOUND and a null handle.
    int32_t FindUserByLocalId(uint64_t local_id, OutPtr handle) {
        return find_local_user(local_id == kOfflineUserLocalId, handle);
    }
    int32_t FindUserById(uint64_t xuid, OutPtr handle) {
        return find_local_user(xuid == kOfflineUserXuid, handle);
    }

    // s14 XUserGetState(user, XUserState*): SignedIn (0) for a handle to the local offline user;
    // an invalid handle is E_INVALIDARG and leaves the state untouched.
    int32_t GetState(uint64_t user, GuestPtr<uint32_t> state) {
        if (!check_handle(users(), user, "XUserHandle") || state.is_null()) {
            return E_INVALIDARG_HR;
        }
        constexpr uint32_t kXUserStateSignedIn = 0;
        state.write(kXUserStateSignedIn);
        return S_OK_HR;
    }

    // s9 XUserGetLocalId(user, XUserLocalId* localId): the local (per-console) identifier of the
    // runtime's one local user: stable for the user's lifetime, non-zero, distinct from the XUID.
    // It claims nothing about sign-in, privileges or ownership.
    int32_t GetLocalId(uint64_t user, GuestPtr<uint64_t> local_id) {
        if (!check_handle(users(), user, "XUserHandle") || local_id.is_null()) {
            return E_INVALIDARG_HR;
        }
        local_id.write(kOfflineUserLocalId);
        return S_OK_HR;
    }

    // s13 XUserGetIsGuest(user, bool* isGuest): the runtime's one local user is a real local
    // account, not a guest. Claims nothing about sign-in, privileges or ownership.
    int32_t GetIsGuest(uint64_t user, GuestPtr<uint8_t> is_guest) {
        if (!check_handle(users(), user, "XUserHandle") || is_guest.is_null()) {
            return E_INVALIDARG_HR;
        }
        is_guest.write(0);
        return S_OK_HR;
    }

    // s19 XUserGetAgeGroup(user, XUserAgeGroup* ageGroup): the configured age group of the local
    // user (set_user_age_group; default Unknown, the truthful answer without account data).
    int32_t GetAgeGroup(uint64_t user, GuestPtr<uint32_t> age_group) {
        if (!check_handle(users(), user, "XUserHandle") || age_group.is_null()) {
            return E_INVALIDARG_HR;
        }
        age_group.write(g_user_age_group.load(std::memory_order_relaxed));
        return S_OK_HR;
    }

    int32_t CheckPrivilege(uint64_t user, uint32_t options, uint32_t privilege, GuestPtr<uint8_t> has_privilege,
                           GuestPtr<uint32_t> deny_reasons) {
        if (!check_handle(users(), user, "XUserHandle") || has_privilege.is_null()) {
            return E_INVALIDARG_HR;
        }
        bool has = false;
        uint32_t reason = 0;
        const int32_t hr =
            pg6_gdk_xuser_check_privilege(from_guest<Pg6XUser>(user), options, privilege, &has, &reason);
        has_privilege.write(has ? 1 : 0);
        deny_reasons.write(reason);
        return hr;
    }

    int32_t ResolvePrivilegeWithUiAsync(uint64_t user, uint32_t options, uint32_t privilege, uint64_t block) {
        if (!check_handle(users(), user, "XUserHandle")) {
            return E_INVALIDARG_HR;
        }
        Pg6XAsyncBlock* shadow = begin_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        const int32_t hr = pg6_gdk_xuser_resolve_privilege_with_ui_async(from_guest<Pg6XUser>(user), options, privilege,
                                                                         shadow);
        if (hr < 0) {
            end_async(block);
        }
        return hr;
    }

    int32_t ResolvePrivilegeWithUiResult(uint64_t block) {
        Pg6XAsyncBlock* shadow = find_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        const int32_t hr = pg6_gdk_xuser_resolve_privilege_with_ui_result(shadow);
        if (hr != E_PENDING_HR) {
            end_async(block);
        }
        return hr;
    }

    int32_t GetTokenAndSignatureAsync(uint64_t user, uint32_t options, const char* method, const char* url,
                                      uint64_t header_count, const void* headers, uint64_t body_size,
                                      const void* body, uint64_t block) {
        if (!check_handle(users(), user, "XUserHandle")) {
            return E_INVALIDARG_HR;
        }
        Pg6XAsyncBlock* shadow = begin_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        // Offline: the shim completes with the offline result without reading the request.
        const int32_t hr = pg6_gdk_xuser_get_token_and_signature_async(
            from_guest<Pg6XUser>(user), options, method, url, static_cast<size_t>(header_count), headers,
            static_cast<size_t>(body_size), body, shadow);
        if (hr < 0) {
            end_async(block);
        }
        return hr;
    }

    int32_t GetTokenAndSignatureResultSize(uint64_t block, GuestPtr<uint64_t> size) {
        if (size.is_null()) {
            return E_INVALIDARG_HR;
        }
        size.write(0);
        Pg6XAsyncBlock* shadow = find_async(block);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        size_t host_size = 0;
        const int32_t hr = pg6_gdk_xuser_get_token_and_signature_result_size(shadow, &host_size);
        size.write(static_cast<uint64_t>(host_size));
        return hr;
    }

    // Local offline user: there are no user changes to report, the registration only hands out a
    // token (as for XNetworking's connectivity hint).
    int32_t RegisterForChangeEvent(uint64_t queue, uint64_t /*context*/, uint64_t callback,
                                   GuestPtr<uint64_t> token) {
        if (callback == 0 || token.is_null() || !optional_queue_ok(queue)) {
            return E_INVALIDARG_HR;
        }
        uint64_t id = 0;
        {
            auto& tokens = user_change_tokens();
            std::lock_guard<std::mutex> lock(tokens.mutex);
            id = tokens.next++;
            tokens.active.insert(id);
        }
        token.write(id);
        return S_OK_HR;
    }

    bool UnregisterForChangeEvent(uint64_t token, bool /*wait*/) {
        auto& tokens = user_change_tokens();
        std::lock_guard<std::mutex> lock(tokens.mutex);
        return tokens.active.erase(token) != 0;
    }

private:
    // E_GAMEUSER_USER_NOT_FOUND (public XGameErr.h).
    static constexpr int32_t kUserNotFound = static_cast<int32_t>(0x89245104u);

    int32_t find_local_user(bool id_matches, OutPtr handle) {
        if (handle.is_null() || !handle.write(0)) {
            return E_INVALIDARG_HR;
        }
        if (!id_matches || users().size() == 0) {
            return kUserNotFound;
        }
        Pg6XUserHandle found = nullptr;
        const int32_t hr = gdk::XUserOpenLocalUser(&found);
        if (hr < 0 || found == nullptr) {
            return hr < 0 ? hr : E_INVALIDARG_HR;
        }
        users().add(found);
        handle.write(to_guest(found));
        return S_OK_HR;
    }
};

// {01acd177-...}/{cef4fac0-7676-4a94-a119-4c43f9eb5b74}: XUser extension.
class UserExtApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XUser extension";

    int32_t GetGamertag(uint64_t user, uint32_t component, uint64_t size, uint64_t buffer,
                        GuestPtr<uint64_t> used) {
        if (!check_handle(users(), user, "XUserHandle")) {
            return E_INVALIDARG_HR;
        }
        char* host_buffer = nullptr;
        if (buffer != 0) {
            host_buffer = static_cast<char*>(com::guest_to_host(buffer, static_cast<size_t>(size)));
            if (host_buffer == nullptr) {
                com::detail::log_bad_pointer("XUserGetGamertag buffer", buffer);
                return E_INVALIDARG_HR;
            }
        }
        size_t host_used = 0;
        const int32_t hr = pg6_gdk_xuser_get_gamertag(from_guest<Pg6XUser>(user), component,
                                                      static_cast<size_t>(size), host_buffer, &host_used);
        if (hr >= 0 && buffer != 0 && host_used > 0) {
            os::guest_window::mark_written(buffer, host_used);  // O37
        }
        used.write(static_cast<uint64_t>(host_used));
        return hr;
    }
};

// {8836fe87-edb9-4fe3-8dad-05f0d2cd5b40}: XGameRuntimeIsFeatureAvailable(XGameRuntimeFeature).
// R-verify: the numbering is the public XGameRuntimeFeature enum, zero based in declaration order
// (Accessibility 0, AppCapture 1, Async 2, AsyncProvider 3, Display 4, Game 5, GameInvite 6, GameSave 7,
// GameUI 8, Launcher 9, Networking 10, Package 11, PersistentLocalStorage 12, SpeechSynthesizer 13,
// Store 14, System 15, TaskQueue 16, Thread 17, User 18; later areas follow). Static survey of the
// executable: the title reaches this interface through exactly one wrapper (one GUID reference) and
// that wrapper has exactly two call sites, so exactly two ids are ever asked:
//   10 (XNetworking): gates one helper that calls only XNetworkingGetConnectivityHint (s15) and reads
//      the networkInitialized flag; implemented, and the answer it reads is the offline hint. TRUE.
//   20: gates the Events wrapper (event write, 6 arguments), telemetry only. Left false (R40, #1576).
// The bundled libHttpClient.GDK.dll holds an unreferenced copy of the same wrapper. Every other id
// (including all store, licence, sign-in, invite, streaming and thread areas) stays false: the title
// never asks, and a wrong number would route it into code paths that are not served.
constexpr uint32_t kAvailableFeatures[] = {
    10,  // XNetworking (connectivity hint, offline)
};

bool feature_is_served(uint32_t feature) {
    for (const uint32_t served : kAvailableFeatures) {
        if (served == feature) {
            return true;
        }
    }
    return false;
}

class FeatureApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XGameRuntimeFeature";
    bool IsFeatureAvailable(uint32_t feature) {
        const bool available = feature_is_served(feature);
        if (feature < 64u) {
            const uint64_t bit = uint64_t{1} << feature;
            if ((seen_fast_mask_.load(std::memory_order_relaxed) & bit) == 0 &&
                (seen_fast_mask_.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
                os::log("xgameruntime: XGameRuntimeIsFeatureAvailable(" + std::to_string(feature) + ") -> " +
                        (available ? "true" : "false"));
            }
            return available;
        }
        {
            std::lock_guard<std::mutex> lock(seen_mutex_);
            if (seen_.insert(feature).second) {
                os::log("xgameruntime: XGameRuntimeIsFeatureAvailable(" + std::to_string(feature) + ") -> " +
                        (available ? "true" : "false"));
            }
        }
        return available;
    }

private:
    std::atomic<uint64_t> seen_fast_mask_{0};
    std::mutex seen_mutex_;
    std::set<uint32_t> seen_;
};

// {e349bd1a-...}/{1861cf2e-...}: XSystem.
std::mutex& sandbox_mutex() {
    static std::mutex m;
    return m;
}
std::string& sandbox_id_storage() {
    static std::string s;
    return s;
}
std::string configured_sandbox_id() {
    std::lock_guard<std::mutex> lock(sandbox_mutex());
    return sandbox_id_storage();
}


class SystemApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XSystem";

    // Deterministic local console id: all zero digits (size includes the terminator).
    int32_t GetConsoleId(uint64_t size, uint64_t buffer, GuestPtr<uint64_t> used) {
        constexpr uint64_t kConsoleIdBytes = 39;
        used.write(kConsoleIdBytes);
        if (size < kConsoleIdBytes || buffer == 0) {
            return E_NOT_SUFFICIENT_BUFFER_HR;
        }
        char id[kConsoleIdBytes];
        std::memset(id, '0', sizeof(id) - 1);
        id[kConsoleIdBytes - 1] = '\0';
        return com::write_guest(buffer, id, sizeof(id)) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // s4 XSystemGetXboxLiveSandboxId(size, buffer, used): the emulated console's sandbox
    // (set_xbox_live_sandbox_id; console environment configuration, not a sign-in result). With
    // none configured: E_NOTIMPL, an empty string and used = 0. Otherwise used = length + 1 and
    // the terminated string, or E_NOT_SUFFICIENT_BUFFER when it does not fit.
    int32_t GetXboxLiveSandboxId(uint64_t size, uint64_t buffer, GuestPtr<uint64_t> used) {
        const std::string sandbox = configured_sandbox_id();
        if (sandbox.empty()) {
            if (!used.is_null()) {
                used.write(0);
            }
            if (buffer != 0 && size != 0) {
                const char nul = '\0';
                com::write_guest(buffer, &nul, 1);
            }
            if (!sandbox_logged_.exchange(true)) {
                os::log("xgameruntime: XSystemGetXboxLiveSandboxId: no sandbox configured; returning E_NOTIMPL");
            }
            return com::E_NOTIMPL_HR;
        }
        const uint64_t needed = sandbox.size() + 1;
        if (!used.is_null()) {
            used.write(needed);
        }
        if (buffer == 0) {
            return E_INVALIDARG_HR;
        }
        if (size < needed) {
            return E_NOT_SUFFICIENT_BUFFER_HR;
        }
        if (!sandbox_logged_.exchange(true)) {
            os::log("xgameruntime: XSystemGetXboxLiveSandboxId: configured sandbox \"" + sandbox + "\"");
        }
        return com::write_guest(buffer, sandbox.c_str(), static_cast<size_t>(needed)) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // s5 XSystemGetAppSpecificDeviceId(size, buffer, used). Owner decision 2026-11-27 (docs/HARD_STOPS.md
    // 7.1, option A): no device identity is claimed. E_NOTIMPL, and no argument is written.
    int32_t GetAppSpecificDeviceId() {
        if (!device_id_logged_.exchange(true)) {
            os::log("xgameruntime: XSystemGetAppSpecificDeviceId: no device identity; returning E_NOTIMPL");
        }
        return com::E_NOTIMPL_HR;
    }

private:
    std::atomic<bool> sandbox_logged_{false};
    std::atomic<bool> device_id_logged_{false};
};

std::atomic<uint32_t> g_title_id{0};

// {973a344e-...}/{2549f142-...}: XGame.
class GameApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XGame";

    int32_t GetXboxTitleId(GuestPtr<uint32_t> title_id) {
        if (title_id.is_null()) {
            return E_INVALIDARG_HR;
        }
        title_id.write(g_title_id.load(std::memory_order_relaxed));
        return S_OK_HR;
    }

    // XLaunchNewGame(exePath, args, defaultUser). The running title relaunching itself is a restart,
    // not a store or licence call: the guest stops with kRelaunchSelfExitCode through the
    // TerminateProcess path and the harness / browser boot start it again with the same arguments.
    // Like the real call it does not return on success (only without an exit handler, i.e. tests).
    // Launching another title stays E_NOTIMPL.
    int32_t LaunchNewGame(const char* exe_path, const char* args, uint64_t /*default_user*/) {
        if (exe_path == nullptr || exe_path[0] == '\0') {
            return E_INVALIDARG_HR;
        }
        const char* command_line = pg6_win32_get_command_line_a();
        if (!is_self_launch_target(exe_path, command_line != nullptr ? command_line : "")) {
            os::log(std::string("xgameruntime: XLaunchNewGame(\"") + exe_path +
                    "\"): another title; returning E_NOTIMPL");
            return com::E_NOTIMPL_HR;
        }
        os::log(std::string("xgameruntime: XLaunchNewGame(\"") + exe_path + "\", args \"" +
                (args != nullptr ? args : "") + "\"): relaunch of the running title requested");
        // Constrained-change then suspend routines (and the ~1 s grace) run in the prepare hook the
        // boot installs; the new arguments travel to the host through win32::relaunch_requested.
        win32::begin_guest_relaunch(args != nullptr ? args : "");
        pg6_win32_terminate_process(win32::kCurrentProcessPseudoHandle, win32::kRelaunchSelfExitCode);
        return S_OK_HR;
    }
};

// {0dd112ac-...}/{b09d803c-...}: XStore (contexts only; queries keep the O8 offline policy and are
// stubs until a boot shows which ones are needed).
class StoreApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XStore";

    int32_t CreateContext(uint64_t user, OutPtr context) {
        if (context.is_null()) {
            return E_POINTER_HR;
        }
        context.write(0);
        if (user != 0 && !check_handle(users(), user, "XUserHandle")) {
            return E_INVALIDARG_HR;
        }
        Pg6XStoreContextHandle handle = nullptr;
        const int32_t hr = pg6_gdk_xstore_create_context(from_guest<Pg6XUser>(user), &handle);
        stores().add(handle);
        context.write(to_guest(handle));
        return hr;
    }

    void CloseContextHandle(uint64_t context) {
        if (check_handle(stores(), context, "XStoreContextHandle")) {
            stores().remove(from_guest<void>(context));
            pg6_gdk_xstore_close_context_handle(from_guest<Pg6XStoreContext>(context));
        }
    }

    // Owner decision 2026-11-27 (docs/HARD_STOPS.md 7.3, option A, truthful offline). Neither slot
    // touches an argument, queues a completion or hands out a licence; every other XStore slot keeps
    // trapping as a tripwire (a hit there means something claimed a success).
    // s28 XStoreQueryGameLicenseAsync(context, XAsyncBlock*): synchronous
    // HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE); the title then runs as the full game.
    int32_t QueryGameLicenseAsync() {
        if (!game_license_logged_.exchange(true)) {
            os::log("xgameruntime: XStoreQueryGameLicenseAsync: offline mode (no store); "
                    "returning HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)");
        }
        return static_cast<int32_t>(0x800704CFu);
    }

    // s65 XStoreQueryPackageIdentifier(storeId, size, packageIdentifier): HRESULT_FROM_WIN32(
    // ERROR_NOT_FOUND); the title marks the add-on unavailable.
    int32_t QueryPackageIdentifier() {
        if (!package_id_logged_.exchange(true)) {
            os::log("xgameruntime: XStoreQueryPackageIdentifier: offline mode (no store); "
                    "returning HRESULT_FROM_WIN32(ERROR_NOT_FOUND)");
        }
        return static_cast<int32_t>(0x80070490u);
    }

private:
    std::atomic<bool> game_license_logged_{false};
    std::atomic<bool> package_id_logged_{false};
};

// {0dd112ac-...}/{2d42fea5-...}: XStore extension (O37: offline-truthful synchronous failure on
// durable license acquisition; claims zero ownership/entitlement and never invents a license).
class StoreExtApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XStore extension";

    // s71: XStoreAcquireLicenseForDurablesAsync(XStoreContextHandle, const char* storeId,
    // XAsyncBlock*): synchronous E_NOTIMPL offline failure (never allocates a license handle or
    // queues fake async completion).
    int32_t AcquireLicenseForDurablesAsync(uint64_t context, GuestPtr<const char> store_id,
                                           GuestPtr<Pg6XAsyncBlock> async_block) {
        if (!check_handle(stores(), context, "XStoreContextHandle") || store_id.is_null() ||
            async_block.is_null()) {
            return E_INVALIDARG_HR;
        }
        if (!acquire_logged_.exchange(true)) {
            os::log("xgameruntime: XStoreAcquireLicenseForDurablesAsync: offline mode (no store/entitlement); "
                    "returning E_NOTIMPL");
        }
        return com::E_NOTIMPL_HR;
    }

    // s72: XStoreAcquireLicenseForDurablesResult(XAsyncBlock*, XStoreLicenseHandle*): clears the
    // out handle if non-null and returns E_NOTIMPL.
    int32_t AcquireLicenseForDurablesResult(GuestPtr<Pg6XAsyncBlock> /*async_block*/, OutPtr license_handle) {
        if (!license_handle.is_null()) {
            license_handle.write(0);
        }
        if (!result_logged_.exchange(true)) {
            os::log("xgameruntime: XStoreAcquireLicenseForDurablesResult: offline mode (no store/entitlement); "
                    "returning E_NOTIMPL");
        }
        return com::E_NOTIMPL_HR;
    }

private:
    std::atomic<bool> acquire_logged_{false};
    std::atomic<bool> result_logged_{false};
};

// The guest callback of one connectivity registration. Tracked so both initial delivery and
// early unregistration reclaim the record cleanly with zero leaks and zero races.
struct GuestConnectivityCallback {
    uint64_t function = 0;
    uint64_t context = 0;
    uint64_t token = 0;
};

struct ConnectivityCallbackTable {
    std::mutex mutex;
    std::unordered_map<void*, std::unique_ptr<GuestConnectivityCallback>> live;
};

ConnectivityCallbackTable& connectivity_callbacks() {
    static ConnectivityCallbackTable instance;
    return instance;
}

// Guest-readable copy of the hint handed to guest callbacks (the offline hint is constant).
uint64_t guest_connectivity_hint() {
    static const uint64_t va = com::guest_alloc(sizeof(Pg6XNetworkingConnectivityHint));
    return va;
}

void forward_connectivity_change(void* context, const Pg6XNetworkingConnectivityHint* hint) {
    std::unique_ptr<GuestConnectivityCallback> cb;
    {
        auto& table = connectivity_callbacks();
        std::lock_guard<std::mutex> lock(table.mutex);
        auto it = table.live.find(context);
        if (it == table.live.end()) {
            return;  // already unregistered
        }
        cb = std::move(it->second);
        table.live.erase(it);
    }
    const uint64_t va = guest_connectivity_hint();
    if (va == 0 || hint == nullptr || !com::write_guest(va, *hint)) {
        com::detail::log_bad_pointer("XNetworkingConnectivityHint (guest copy)", va);
        return;
    }
    // XNetworkingConnectivityHintChangedCallback(void* context, const XNetworkingConnectivityHint*).
    com::GuestFunction<void(uint64_t, uint64_t)>(cb->function).call_top_level(cb->context, va);
}

// {37e56907-...}/{bf2346b2-...}: XNetworking.
class NetworkingApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XNetworking";

    // Slots 3/4/5 (preferred local UDP multiplayer port, sync/async/result), 8/9/10 (security
    // information for a URL, async/result size/result) and 14 (server certificate verification):
    // an unplugged console has no network, so the preferred port is unknown and no URL or server
    // can be reached, vouched for or verified. Every one answers HRESULT_FROM_WIN32(
    // ERROR_NETWORK_UNREACHABLE) without touching a guest argument, without queueing completion
    // and without any host network call. Security/certificate answers are never invented.
    int32_t NetworkUnreachable() {
        if (!unreachable_logged_.exchange(true)) {
            os::log("xgameruntime: XNetworking port/security/certificate query: offline mode; "
                    "returning HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)");
        }
        return static_cast<int32_t>(0x800704CFu);
    }

    int32_t GetConnectivityHint(GuestPtr<Pg6XNetworkingConnectivityHint> hint) {
        Pg6XNetworkingConnectivityHint value{};
        const int32_t hr = pg6_gdk_xnetworking_get_connectivity_hint(&value);
        if (hint.is_null()) {
            return E_INVALIDARG_HR;
        }
        hint.write(value);
        return hr;
    }

    // The O8 shim sends the documented initial notification (offline, network initialized) to
    // the queue's completion port; it is forwarded to the guest callback.
    int32_t RegisterConnectivityHintChanged(uint64_t queue, uint64_t context, uint64_t callback,
                                            GuestPtr<uint64_t> token) {
        if (callback == 0 || token.is_null() || !optional_queue_ok(queue)) {
            return E_INVALIDARG_HR;
        }
        auto cb = std::make_unique<GuestConnectivityCallback>(GuestConnectivityCallback{callback, context, 0});
        void* key = cb.get();
        {
            auto& table = connectivity_callbacks();
            std::lock_guard<std::mutex> lock(table.mutex);
            table.live.emplace(key, std::move(cb));
        }
        Pg6XTaskQueueRegistrationToken host_token{};
        const int32_t hr = pg6_gdk_xnetworking_register_connectivity_hint_changed(
            from_guest<Pg6XTaskQueue>(queue), key, &forward_connectivity_change, &host_token);
        {
            auto& table = connectivity_callbacks();
            std::lock_guard<std::mutex> lock(table.mutex);
            auto it = table.live.find(key);
            if (it != table.live.end()) {
                if (hr < 0) {
                    table.live.erase(it);
                } else {
                    it->second->token = host_token.token;
                }
            }
        }
        token.write(host_token.token);
        return hr;
    }

    bool UnregisterConnectivityHintChanged(uint64_t token, bool wait) {
        Pg6XTaskQueueRegistrationToken host_token{};
        host_token.token = token;
        const bool ok = pg6_gdk_xnetworking_unregister_connectivity_hint_changed(host_token, wait ? 1 : 0) != 0;
        if (token != 0) {
            auto& table = connectivity_callbacks();
            std::lock_guard<std::mutex> lock(table.mutex);
            for (auto it = table.live.begin(); it != table.live.end(); ++it) {
                if (it->second->token == token) {
                    table.live.erase(it);
                    break;
                }
            }
        }
        return ok;
    }

private:
    std::atomic<bool> unreachable_logged_{false};
};

// XPackageInstallationProgress (x64): totalBytes, installedBytes, launchable, completed.
struct GuestInstallationProgress {
    uint64_t total_bytes;
    uint64_t installed_bytes;
    uint8_t launchable;
    uint8_t completed;
    uint8_t padding[6];
};
static_assert(sizeof(GuestInstallationProgress) == 24, "XPackageInstallationProgress is 24 bytes on x64");

// Async operation whose work is done at once on the queue: completes with `hr`; the result
// half writes `result_size` bytes through `write`.
class PackageReadyOp final : public XAsyncProviderImpl {
public:
    using Write = std::function<HResult(uint64_t buffer)>;
    PackageReadyOp(HResult hr, size_t result_size, Write write)
        : hr_(hr), result_size_(result_size), write_(std::move(write)) {}
    HResult call(XAsyncOp op, XAsyncBlock* block, size_t /*buffer_size*/, uint64_t buffer) override {
        switch (op) {
        case XAsyncOp::Begin:
            return XAsyncSchedule(block, 0);
        case XAsyncOp::DoWork:
            XAsyncComplete(block, hr_, hr_ < 0 ? 0 : result_size_);
            return E_PENDING_HR;
        case XAsyncOp::GetResult:
            return write_ ? write_(buffer) : S_OK_HR;
        default:
            return S_OK_HR;
        }
    }

private:
    HResult hr_;
    size_t result_size_;
    Write write_;
};

const char kPkgInstallIdentity = 0;
const char kPkgMountIdentity = 0;
const char kPlsEnsureIdentity = 0;

uint64_t async_identity_tag(const void* tag) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tag));
}

int32_t begin_ready_async(uint64_t async, const void* identity, const char* name, HResult hr, size_t result_size,
                          PackageReadyOp::Write write) {
    Pg6XAsyncBlock* shadow = begin_async(async);
    if (shadow == nullptr) {
        return E_INVALIDARG_HR;
    }
    const int32_t begin_hr = XAsyncBeginWith(shadow, std::make_unique<PackageReadyOp>(hr, result_size, std::move(write)),
                                             async_identity_tag(identity), name);
    if (begin_hr < 0) {
        end_async(async);
    }
    return begin_hr;
}

// Result half: copies the result to `buffer` and ends the shadow block once it is no longer pending.
int32_t finish_ready_async(uint64_t async, const void* identity, uint64_t size, uint64_t buffer) {
    Pg6XAsyncBlock* shadow = find_async(async);
    if (shadow == nullptr) {
        return E_INVALIDARG_HR;
    }
    size_t used = 0;
    const int32_t hr = XAsyncGetResultWith(shadow, async_identity_tag(identity), static_cast<size_t>(size), buffer, &used);
    if (hr != E_PENDING_HR && hr != E_NOT_SUFFICIENT_BUFFER_HR) {
        end_async(async);
    }
    return hr;
}

// {af406016-...}/{0b9d556e-...}: XPackage.
class PackageApi : public com::ComObject {
    struct InstallationMonitor {
        uint64_t unused = 0;
    };
    // Equal non-zero byte counts: their ratio is 1, never 0/0.
    static constexpr uint64_t kInstalledBytes = 1;
    std::mutex progress_tokens_mutex_;
    std::unordered_set<uint64_t> progress_tokens_;
    std::atomic<uint64_t> next_progress_token_{1};

public:
    static constexpr const char* kComClassName = "xgameruntime XPackage";
    bool IsPackagedProcess() { return true; }

    // XPackageGetCurrentProcessPackageIdentifier(bufferSize, buffer): a deterministic local
    // identifier, 32 zero digits (XPACKAGE_IDENTIFIER_MAX_LENGTH, 33 bytes with the terminator),
    // like XSystemGetConsoleId. No package, licence or store state is derived from it here.
    int32_t GetCurrentProcessPackageIdentifier(uint64_t size, uint64_t buffer) {
        constexpr uint64_t kIdentifierBytes = 33;
        if (buffer == 0) {
            return E_INVALIDARG_HR;
        }
        if (size < kIdentifierBytes) {
            return E_NOT_SUFFICIENT_BUFFER_HR;
        }
        char id[kIdentifierBytes];
        std::memset(id, '0', sizeof(id) - 1);
        id[kIdentifierBytes - 1] = '\0';
        return com::write_guest(buffer, id, sizeof(id)) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // XPackageCreateInstallationMonitor(packageIdentifier, selectorCount, selectors,
    // minimumUpdateIntervalMs, queue, installationMonitor*). The package is installed in full on
    // the local device, so a monitor only ever reports a finished installation and never fires.
    int32_t CreateInstallationMonitor(uint64_t /*identifier*/, uint64_t selector_count, uint64_t selectors,
                                      uint64_t /*interval_ms*/, uint64_t queue, OutPtr monitor) {
        if (monitor.is_null()) {
            return E_POINTER_HR;
        }
        monitor.write(0);
        if ((static_cast<uint32_t>(selector_count) != 0 && selectors == 0) || !optional_queue_ok(queue)) {
            return E_INVALIDARG_HR;
        }
        auto* handle = new InstallationMonitor{};
        installation_monitors().add(handle);
        monitor.write(to_guest(handle));
        return S_OK_HR;
    }

    void CloseInstallationMonitorHandle(uint64_t monitor) {
        if (check_handle(installation_monitors(), monitor, "XPackageInstallationMonitorHandle")) {
            installation_monitors().remove(from_guest<void>(monitor));
            delete from_guest<InstallationMonitor>(monitor);
        }
    }

    // XPackageRegisterInstallationProgressChanged(monitor, context, callback, token*): a finished
    // installation never changes, so the callback is not kept and never runs.
    int32_t RegisterInstallationProgressChanged(uint64_t monitor, uint64_t /*context*/, uint64_t callback,
                                                GuestPtr<uint64_t> token) {
        if (!check_handle(installation_monitors(), monitor, "XPackageInstallationMonitorHandle") ||
            callback == 0 || token.is_null()) {
            return E_INVALIDARG_HR;
        }
        const uint64_t t = next_progress_token_.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(progress_tokens_mutex_);
            progress_tokens_.insert(t);
        }
        token.write(t);
        return S_OK_HR;
    }

    // s10: XPackageUnregisterInstallationProgressChanged(monitor, token, wait) -> bool.
    bool UnregisterInstallationProgressChanged(uint64_t monitor, uint64_t token, bool /*wait*/) {
        if (!check_handle(installation_monitors(), monitor, "XPackageInstallationMonitorHandle")) {
            return false;
        }
        std::lock_guard<std::mutex> lock(progress_tokens_mutex_);
        return progress_tokens_.erase(token) != 0;
    }

    // XPackageEnumeratePackages(kind, scope, context, callback). Content packages (kind 1): none
    // are installed locally, so the callback never runs. Game packages (kind 0) are not modelled
    // yet and fail with E_NOTIMPL, so a boot that needs them shows it.
    int32_t EnumeratePackages(uint64_t kind, uint64_t /*scope*/, uint64_t /*context*/, uint64_t callback) {
        constexpr uint32_t kXPackageKindContent = 1;
        if (callback == 0) {
            return E_INVALIDARG_HR;
        }
        if (static_cast<uint32_t>(kind) != kXPackageKindContent) {
            os::log("xgameruntime: XPackageEnumeratePackages(kind " + std::to_string(static_cast<uint32_t>(kind)) +
                    ") is not modelled; returning E_NOTIMPL");
            return com::E_NOTIMPL_HR;
        }
        return S_OK_HR;
    }

    // The chunk selectors (count and array pointer) must be consistent; their contents do not
    // matter because the whole package, every chunk and every language, is installed.
    static bool selectors_ok(uint64_t identifier, uint64_t count, uint64_t selectors) {
        return identifier != 0 && !(static_cast<uint32_t>(count) != 0 && selectors == 0);
    }

    // s11: XPackageGetUserLocale(localeSize, locale): the package's user locale ("en-US", one of
    // the manifest's languages).
    int32_t GetUserLocale(uint64_t size, uint64_t locale) {
        static constexpr char kLocale[] = "en-US";
        if (locale == 0) {
            return E_INVALIDARG_HR;
        }
        if (size < sizeof(kLocale)) {
            return E_NOT_SUFFICIENT_BUFFER_HR;
        }
        return com::write_guest(locale, kLocale, sizeof(kLocale)) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // s12: XPackageFindChunkAvailability(id, selectorCount, selectors, XPackageChunkAvailability*):
    // every chunk is installed, so Ready (0).
    int32_t FindChunkAvailability(uint64_t identifier, uint64_t count, uint64_t selectors,
                                  GuestPtr<uint32_t> availability) {
        constexpr uint32_t kReady = 0;
        if (availability.is_null()) {
            return E_POINTER_HR;
        }
        if (!selectors_ok(identifier, count, selectors)) {
            return E_INVALIDARG_HR;
        }
        availability.write(kReady);
        return S_OK_HR;
    }

    // s14: XPackageChangeChunkInstallOrder(id, selectorCount, selectors): nothing is left to install.
    int32_t ChangeChunkInstallOrder(uint64_t identifier, uint64_t count, uint64_t selectors) {
        return selectors_ok(identifier, count, selectors) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // s16: XPackageInstallChunksAsync(id, selectorCount, selectors, minimumUpdateIntervalMs,
    // suppressUserConfirmation, XAsyncBlock*). Completes at once; Result hands out a monitor that
    // reports a finished installation.
    int32_t InstallChunksAsync(uint64_t identifier, uint64_t count, uint64_t selectors, uint64_t /*interval_ms*/,
                               uint64_t /*suppress_ui*/, uint64_t async) {
        if (async == 0 || !selectors_ok(identifier, count, selectors)) {
            return E_INVALIDARG_HR;
        }
        return begin_ready_async(async, &kPkgInstallIdentity, "XPackageInstallChunksAsync", S_OK_HR, sizeof(uint64_t),
                                 [](uint64_t buffer) -> HResult {
                                     auto* handle = new InstallationMonitor{};
                                     installation_monitors().add(handle);
                                     if (!com::write_guest(buffer, to_guest(handle))) {
                                         installation_monitors().remove(handle);
                                         delete handle;
                                         return E_INVALIDARG_HR;
                                     }
                                     return S_OK_HR;
                                 });
    }

    // s17: XPackageInstallChunksResult(XAsyncBlock*, XPackageInstallationMonitorHandle*).
    int32_t InstallChunksResult(uint64_t async, uint64_t monitor) {
        if (monitor == 0) {
            return E_POINTER_HR;
        }
        com::write_guest(monitor, uint64_t{0});
        return finish_ready_async(async, &kPkgInstallIdentity, sizeof(uint64_t), monitor);
    }

    // s18: XPackageEstimateDownloadSize(id, selectorCount, selectors, uint64_t* downloadSize,
    // bool* shouldPresentUserConfirmation): nothing to download, nothing to confirm.
    int32_t EstimateDownloadSize(uint64_t identifier, uint64_t count, uint64_t selectors, GuestPtr<uint64_t> size,
                                 GuestPtr<uint8_t> present_confirmation) {
        if (size.is_null()) {
            return E_POINTER_HR;
        }
        if (!selectors_ok(identifier, count, selectors)) {
            return E_INVALIDARG_HR;
        }
        size.write(0);
        if (!present_confirmation.is_null()) {
            present_confirmation.write(0);
        }
        return S_OK_HR;
    }

    // s19: XPackageUninstallChunks(id, selectorCount, selectors): accepted; the installed package
    // is read-only game data here, so nothing is removed.
    int32_t UninstallChunks(uint64_t identifier, uint64_t count, uint64_t selectors) {
        return selectors_ok(identifier, count, selectors) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // Mount of the title's own, fully installed package (call sites: an object holds the package
    // identifier string, a 0x38-byte XAsyncBlock and a mount handle; it calls s37(identifier,
    // block), waits with XAsyncGetStatus, then s38(block, &mount), s25(mount, 0x100, path) and
    // strips one trailing '/'; s26(mount) when done). Mounting a local directory asserts no
    // licence: only the running title's own identifier (see GetCurrentProcessPackageIdentifier)
    // is accepted; every other identifier is not found.
    struct PackageMount {
        uint64_t unused = 0;
    };
    static constexpr char kMountPath[] = "G:\\";

    static bool is_own_package(uint64_t identifier) {
        constexpr size_t kIdentifierChars = 32;
        char id[kIdentifierChars + 1] = {};
        if (identifier == 0 || !com::read_guest(identifier, id, sizeof(id))) {
            return false;
        }
        for (size_t i = 0; i < kIdentifierChars; ++i) {
            if (id[i] != '0') {
                return false;
            }
        }
        return id[kIdentifierChars] == '\0';
    }

    // s37: XPackageMountWithUiAsync(packageIdentifier, XAsyncBlock*). No UI is ever needed.
    int32_t MountWithUiAsync(uint64_t identifier, uint64_t async) {
        constexpr int32_t kNotFound = static_cast<int32_t>(0x80070490u);  // HRESULT_FROM_WIN32(ERROR_NOT_FOUND)
        if (identifier == 0 || async == 0) {
            return E_INVALIDARG_HR;
        }
        if (!is_own_package(identifier)) {
            return kNotFound;
        }
        return begin_ready_async(async, &kPkgMountIdentity, "XPackageMountWithUiAsync", S_OK_HR, sizeof(uint64_t),
                                 [](uint64_t buffer) -> HResult {
                                     auto* handle = new PackageMount{};
                                     package_mounts().add(handle);
                                     if (!com::write_guest(buffer, to_guest(handle))) {
                                         package_mounts().remove(handle);
                                         delete handle;
                                         return E_INVALIDARG_HR;
                                     }
                                     return S_OK_HR;
                                 });
    }

    // s38: XPackageMountWithUiResult(XAsyncBlock*, XPackageMountHandle*).
    int32_t MountWithUiResult(uint64_t async, uint64_t mount) {
        if (mount == 0) {
            return E_POINTER_HR;
        }
        com::write_guest(mount, uint64_t{0});
        return finish_ready_async(async, &kPkgMountIdentity, sizeof(uint64_t), mount);
    }

    // s24: XPackageGetMountPathSize(mount, size_t* pathSize): bytes with the terminator.
    int32_t GetMountPathSize(uint64_t mount, GuestPtr<uint64_t> size) {
        if (size.is_null()) {
            return E_POINTER_HR;
        }
        if (!check_handle(package_mounts(), mount, "XPackageMountHandle")) {
            return E_INVALIDARG_HR;
        }
        return size.write(sizeof(kMountPath)) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // s25: XPackageGetMountPath(mount, pathSize, path): the game-data root, NUL-terminated.
    int32_t GetMountPath(uint64_t mount, uint64_t size, uint64_t path) {
        if (!check_handle(package_mounts(), mount, "XPackageMountHandle") || path == 0) {
            return E_INVALIDARG_HR;
        }
        if (size < sizeof(kMountPath)) {
            return E_NOT_SUFFICIENT_BUFFER_HR;
        }
        return com::write_guest(path, kMountPath, sizeof(kMountPath)) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // s26: XPackageCloseMountHandle(mount).
    void CloseMountHandle(uint64_t mount) {
        if (check_handle(package_mounts(), mount, "XPackageMountHandle")) {
            package_mounts().remove(from_guest<void>(mount));
            delete from_guest<PackageMount>(mount);
        }
    }

    // s34 (not an uninstall): bool(const char* name). Call site (static survey): the title's wrapper
    // passes one string and uses the low byte of the result; true skips a "start installing /
    // report progress" branch, false takes it, i.e. the question is "is this already installed".
    // The public GDK API this is cannot be named with certainty. Truthful answer without any
    // licence or entitlement claim: true only for the title's own, fully installed package
    // identifier; null, empty or any other name is false (nothing else is claimed present).
    bool IsPackageInstalled(uint64_t identifier) { return is_own_package(identifier); }

    // XPackageGetInstallationProgress(monitor, progress*): complete and launchable.
    void GetInstallationProgress(uint64_t monitor, GuestPtr<GuestInstallationProgress> progress) {
        if (!check_handle(installation_monitors(), monitor, "XPackageInstallationMonitorHandle") ||
            progress.is_null()) {
            return;
        }
        GuestInstallationProgress value{};
        value.total_bytes = kInstalledBytes;
        value.installed_bytes = kInstalledBytes;
        value.launchable = 1;
        value.completed = 1;
        progress.write(value);
    }
};

// {f4faf4d4-...}/{41a4e10c-...}: XPersistentLocalStorage. The storage is a directory of the
// runtime's writable /userdata overlay.
class PersistentLocalStorageApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XPersistentLocalStorage";
    static constexpr char kPath[] = "T:\\userdata\\pls\\";
    // The manifest asks for 2048 MB of persistent local storage.
    static constexpr uint64_t kQuotaBytes = 2048ull * 1024 * 1024;

    // XPersistentLocalStorageSpaceInfo: available free, total free, used and total bytes.
    struct SpaceInfo {
        uint64_t available_free_bytes;
        uint64_t total_free_bytes;
        uint64_t used_bytes;
        uint64_t total_bytes;
    };

    // Bytes held by files below the storage directory (the quota is measured on real contents).
    static uint64_t used_bytes(const std::string& key = "/userdata/pls", int depth = 0) {
        std::vector<win32::UserdataEntry> entries;
        if (depth > 16 || win32::userdata_list_directory(key, &entries) != 0) {
            return 0;
        }
        uint64_t total = 0;
        for (const auto& entry : entries) {
            total += entry.is_directory ? used_bytes(key + "/" + entry.name, depth + 1) : entry.size;
        }
        return total;
    }

    static SpaceInfo space_info() {
        const uint64_t used = used_bytes();
        const uint64_t free_bytes = used >= kQuotaBytes ? 0 : kQuotaBytes - used;
        return {free_bytes, free_bytes, used, kQuotaBytes};
    }

    // s3: XPersistentLocalStorageGetPathSize(size_t* pathSize): bytes with the terminator.
    int32_t GetPathSize(GuestPtr<uint64_t> size) {
        if (size.is_null()) {
            return E_POINTER_HR;
        }
        size.write(sizeof(kPath));
        return S_OK_HR;
    }

    // s4: XPersistentLocalStorageGetPath(pathSize, path, pathUsed*): size in bytes with the
    // terminator. A buffer that is too small fails with E_FAIL (the console's result).
    int32_t GetPath(uint64_t size, uint64_t path, GuestPtr<uint64_t> used) {
        constexpr uint64_t kBytes = sizeof(kPath);
        if (!used.is_null()) {
            used.write(kBytes);
        }
        if (path == 0) {
            return E_INVALIDARG_HR;
        }
        if (size < kBytes) {
            return com::E_FAIL_HR;
        }
        win32::userdata_create_directory("/userdata/pls");
        return com::write_guest(path, kPath, kBytes) ? S_OK_HR : E_INVALIDARG_HR;
    }

    // s5: XPersistentLocalStorageGetSpaceInfo(XPersistentLocalStorageSpaceInfo*).
    int32_t GetSpaceInfo(GuestPtr<SpaceInfo> info) {
        if (info.is_null()) {
            return E_POINTER_HR;
        }
        info.write(space_info());
        return S_OK_HR;
    }

    // s6: XPersistentLocalStorageEnsureSpaceAsync(requestedBytes, XAsyncBlock*): granted at once
    // when the bytes fit in what is free, otherwise it completes with E_ABORT.
    int32_t EnsureSpaceAsync(uint64_t requested_bytes, uint64_t async) {
        if (async == 0) {
            return E_INVALIDARG_HR;
        }
        const HResult hr = requested_bytes <= space_info().available_free_bytes ? S_OK_HR : E_ABORT_HR;
        return begin_ready_async(async, &kPlsEnsureIdentity, "XPersistentLocalStorageEnsureSpaceAsync", hr, 0, nullptr);
    }

    // s7: XPersistentLocalStorageEnsureSpaceResult(XAsyncBlock*).
    int32_t EnsureSpaceResult(uint64_t async) { return finish_ready_async(async, &kPlsEnsureIdentity, 0, 0); }
};

// {03f0fe74-...}/{35f07670-...}: slot 4 is called through a two-argument wrapper (a preference
// enum, a pointer to a 12-byte result) whose enum result the caller compares with 1 before taking
// an HDR set-up path: the shape of XDisplayTryEnableHdrMode(preference, XDisplayHdrModeInfo*) ->
// XDisplayHdrModeResult {Unknown, Enabled, Disabled}. The runtime presents SDR: Disabled.
class HdrModeApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XDisplay (HDR mode)";
    static constexpr uint32_t kHdrModeDisabled = 2;

    uint32_t TryEnableHdrMode(uint64_t /*preference*/, uint64_t info) {
        if (info != 0) {
            const float zero[3] = {0.0f, 0.0f, 0.0f};  // min / max / max full-frame tone-map nits
            com::write_guest(info, zero, sizeof(zero));
        }
        return kHdrModeDisabled;
    }
};

// XSpeechSynthesizer: a truthful silent synthesizer. Create returns a fixed handle, every stream
// (from text or SSML) is a valid 16 kHz mono 16-bit PCM WAVE with no samples, size / get calls
// report that stream, closing is free, and voice enumeration callbacks never run (no voices are
// installed). Slot map: see the table at kSpeechTable (s8..s16 in public header order, s21 SSML).
class SpeechApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XSpeechSynthesizer";
    static constexpr uint64_t kSynthesizerHandle = 0x5350454543480001ull;
    static constexpr uint64_t kStreamHandle = 0x5350454543530001ull;
    static constexpr uint64_t kWaveHeaderSize = 44;

    static void BuildSilentWave(uint8_t (&h)[44]) {
        auto put32 = [&](size_t o, uint32_t v) { for (int i = 0; i < 4; ++i) h[o + i] = uint8_t(v >> (8 * i)); };
        auto put16 = [&](size_t o, uint16_t v) { h[o] = uint8_t(v); h[o + 1] = uint8_t(v >> 8); };
        std::memcpy(h, "RIFF", 4);
        put32(4, 36);  // no samples
        std::memcpy(h + 8, "WAVEfmt ", 8);
        put32(16, 16);
        put16(20, 1);       // PCM
        put16(22, 1);       // mono
        put32(24, 16000);   // sample rate
        put32(28, 32000);   // byte rate
        put16(32, 2);       // block align
        put16(34, 16);      // bits per sample
        std::memcpy(h + 36, "data", 4);
        put32(40, 0);
    }

    // s8: XSpeechSynthesizerEnumerateInstalledVoices(void* context, callback*).
    // No voices are installed, so the callback never runs.
    int32_t EnumerateInstalledVoices(uint64_t /*context*/, uint64_t callback) {
        if (callback == 0) {
            return E_INVALIDARG_HR;
        }
        return S_OK_HR;
    }

    // s9: XSpeechSynthesizerCreate(XSpeechSynthesizerHandle*).
    int32_t Create(GuestPtr<uint64_t> handle) {
        if (handle.is_null()) {
            return E_INVALIDARG_HR;
        }
        handle.write(kSynthesizerHandle);
        return S_OK_HR;
    }

    // s10: close (free).
    int32_t Close(uint64_t /*handle*/) { return S_OK_HR; }

    // s11: SetDefaultVoice(handle): the default voice is the only one.
    int32_t SetDefaultVoice(uint64_t /*handle*/) { return S_OK_HR; }

    // s12: SetCustomVoice(handle, voiceId): no voices are installed, so no id names one.
    int32_t SetCustomVoice(uint64_t /*handle*/, uint64_t /*voice_id*/) { return E_INVALIDARG_HR; }

    // s13 / s21: CreateStreamFromText / FromSsml(handle, text, streamHandle*).
    int32_t CreateStream(uint64_t /*handle*/, uint64_t /*text*/, GuestPtr<uint64_t> stream) {
        if (stream.is_null()) {
            return E_INVALIDARG_HR;
        }
        stream.write(kStreamHandle);
        return S_OK_HR;
    }

    // s14: close stream (free).
    int32_t CloseStream(uint64_t /*stream*/) { return S_OK_HR; }

    // s15: GetStreamDataSize(stream, uint64_t* size).
    int32_t GetStreamSize(uint64_t /*stream*/, GuestPtr<uint64_t> size) {
        if (size.is_null()) {
            return E_INVALIDARG_HR;
        }
        size.write(kWaveHeaderSize);
        return S_OK_HR;
    }

    // s16: GetStreamData(stream, bufferSize, buffer, uint64_t* used).
    int32_t GetStreamData(uint64_t /*stream*/, uint64_t buffer_size, uint64_t buffer, GuestPtr<uint64_t> used) {
        if (buffer == 0) {
            return E_INVALIDARG_HR;
        }
        if (buffer_size < kWaveHeaderSize) {
            return E_NOT_SUFFICIENT_BUFFER_HR;
        }
        uint8_t header[44];
        BuildSilentWave(header);
        if (!com::write_guest(buffer, header, sizeof(header))) {
            return E_INVALIDARG_HR;
        }
        if (!used.is_null()) {
            used.write(kWaveHeaderSize);
        }
        return S_OK_HR;
    }
};

// XGameSave (public header order: s3 XGameSaveInitializeProvider, s4 XGameSaveInitializeProviderAsync,
// s5 XGameSaveInitializeProviderResult, s6 XGameSaveCloseProvider). The executable calls s4
// through a wrapper (user, configuration id string, bool syncOnDemand, 0x38-byte block =
// XAsyncBlock). O34: the provider is local, like a console's offline save store
// (os/xgamesave_local.h, host directory --save-dir). That is a truthful offline answer, not a
// cloud or entitlement claim: nothing is ever synchronised.
struct SaveProvider {
    gamesave::Store store;
    std::string configuration_id;
};

// XGameSaveContainerHandle: a name in a provider. Like the GDK, creating the handle does not create
// the container in storage; the first submitted update does.
struct SaveContainer {
    std::shared_ptr<SaveProvider> provider;
    std::string name;
};

// XGameSaveUpdateHandle: blob writes and deletes collected until one submit applies them all.
struct SaveUpdate {
    std::shared_ptr<SaveProvider> provider;
    std::string container;
    std::string display_name;
    std::mutex mutex;
    std::vector<gamesave::BlobWrite> writes;
    std::vector<std::string> deletes;
    bool submitted = false;
};

// Opaque guest handle values -> host objects (one table per handle type, distinct ranges).
template <typename T>
class SaveHandles {
public:
    explicit constexpr SaveHandles(uint64_t first) : first_(first) {}
    uint64_t add(std::shared_ptr<T> object) {
        ProviderRwLock::WriteGuard guard(lock_);
        const uint64_t id = first_ + next_++;
        objects_.emplace_back(id, std::move(object));
        size_atomic_.store(objects_.size(), std::memory_order_release);
        return id;
    }
    std::shared_ptr<T> find(uint64_t id) const {
        if (id < first_ || size_atomic_.load(std::memory_order_acquire) == 0) {
            return nullptr;
        }
        ProviderRwLock::ReadGuard guard(lock_);
        auto it = std::lower_bound(
            objects_.begin(), objects_.end(), id,
            [](const Entry& e, uint64_t key) { return e.first < key; });
        return (it != objects_.end() && it->first == id) ? it->second : nullptr;
    }
    bool remove(uint64_t id) {
        if (id < first_) {
            return false;
        }
        ProviderRwLock::WriteGuard guard(lock_);
        auto it = std::lower_bound(
            objects_.begin(), objects_.end(), id,
            [](const Entry& e, uint64_t key) { return e.first < key; });
        if (it == objects_.end() || it->first != id) {
            return false;
        }
        objects_.erase(it);
        size_atomic_.store(objects_.size(), std::memory_order_release);
        return true;
    }
    void clear() {
        ProviderRwLock::WriteGuard guard(lock_);
        objects_.clear();
        size_atomic_.store(0, std::memory_order_release);
    }
    size_t size() const { return size_atomic_.load(std::memory_order_acquire); }

private:
    using Entry = std::pair<uint64_t, std::shared_ptr<T>>;
    uint64_t first_;
    mutable ProviderRwLock lock_;
    std::vector<Entry> objects_;
    uint64_t next_ = 1;
    std::atomic<size_t> size_atomic_{0};
};

SaveHandles<SaveProvider>& save_providers() {
    static SaveHandles<SaveProvider> h(0x5047530000000ULL);
    return h;
}
SaveHandles<SaveContainer>& save_containers() {
    static SaveHandles<SaveContainer> h(0x5047430000000ULL);
    return h;
}
SaveHandles<SaveUpdate>& save_updates() {
    static SaveHandles<SaveUpdate> h(0x5047550000000ULL);
    return h;
}

uint64_t add_save_provider(const std::string& configuration_id) {
    return save_providers().add(std::make_shared<SaveProvider>(
        SaveProvider{gamesave::open_store(configuration_id), configuration_id}));
}

// Blobs read for XGameSaveReadBlobData(Async).
struct ReadBlobs {
    std::vector<std::pair<std::string, std::vector<uint8_t>>> blobs;
    // Each XGameSaveBlob entry plus its name and data, packed (what the title sizes its buffer to:
    // sizeof(XGameSaveBlob) + strlen(name) + 1 + size).
    size_t required() const;
};

// XGameSaveBlobInfo / XGameSaveBlob (x64).
struct GuestBlobInfo {
    uint64_t name;  // const char*
    uint32_t size;
    uint32_t pad;
};
struct GuestBlob {
    GuestBlobInfo info;
    uint64_t data;  // uint8_t*
};
static_assert(sizeof(GuestBlobInfo) == 16 && sizeof(GuestBlob) == 24);

size_t ReadBlobs::required() const {
    size_t total = 0;
    for (const auto& blob : blobs) {
        total += sizeof(GuestBlob) + blob.first.size() + 1 + blob.second.size();
    }
    return total;
}

// Reads the named blobs (all blobs when `names` is empty) of a container. A container that was
// never submitted has no blobs.
HResult read_blobs(const SaveContainer& container, std::vector<std::string> names, ReadBlobs* out) {
    out->blobs.clear();
    if (names.empty()) {
        std::vector<gamesave::BlobInfo> infos;
        const HResult hr = container.provider->store.enumerate_blobs(container.name, &infos);
        if (hr < 0 && hr != gamesave::E_GS_NO_SUCH_CONTAINER) {
            return hr;
        }
        for (const gamesave::BlobInfo& info : infos) {
            names.push_back(info.name);
        }
    }
    for (const std::string& name : names) {
        std::vector<uint8_t> data;
        HResult hr = container.provider->store.read_blob(container.name, name, &data);
        if (hr == gamesave::E_GS_NO_SUCH_CONTAINER) {
            hr = gamesave::E_GS_BLOB_NOT_FOUND;
        }
        if (hr < 0) {
            out->blobs.clear();
            return hr;
        }
        out->blobs.emplace_back(name, std::move(data));
    }
    return S_OK_HR;
}

// Lays out the XGameSaveBlob array at `buffer`, followed by each blob's data and name.
bool write_blobs(uint64_t buffer, const ReadBlobs& read) {
    uint64_t cursor = buffer + read.blobs.size() * sizeof(GuestBlob);
    for (size_t i = 0; i < read.blobs.size(); ++i) {
        const auto& [name, data] = read.blobs[i];
        GuestBlob entry{};
        entry.data = cursor;
        entry.info.size = static_cast<uint32_t>(data.size());
        if (!data.empty() && !com::write_guest(cursor, data.data(), data.size())) {
            return false;
        }
        cursor += data.size();
        entry.info.name = cursor;
        if (!com::write_guest(cursor, name.c_str(), name.size() + 1)) {
            return false;
        }
        cursor += name.size() + 1;
        if (!com::write_guest(buffer + i * sizeof(GuestBlob), entry)) {
            return false;
        }
    }
    return true;
}

// Applies an update atomically: creates the container on first write and commits blobs + display
// name in one directory swap; a failing update leaves no new container and bumps no dirty state.
HResult submit_update(SaveUpdate& update) {
    std::vector<gamesave::BlobWrite> writes;
    std::vector<std::string> deletes;
    {
        std::lock_guard<std::mutex> lock(update.mutex);
        if (update.submitted) {
            return E_ILLEGAL_METHOD_CALL_HR;
        }
        update.submitted = true;
        writes = std::move(update.writes);
        deletes = std::move(update.deletes);
    }
    const std::string* display_name = update.display_name.empty() ? nullptr : &update.display_name;
    return update.provider->store.submit_update(update.container, writes, deletes, display_name,
                                                /*create_if_missing=*/true);
}

// Guest blob-name array (const char* names[count]).
bool guest_names(uint64_t names, uint32_t count, std::vector<std::string>* out) {
    out->clear();
    if (count > 4096 || (count != 0 && names == 0)) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t ptr = 0;
        if (!com::read_guest(names + 8ull * i, ptr) || ptr == 0) {
            return false;
        }
        out->push_back(guest_string(ptr, 256));
    }
    return true;
}

const char kSaveInitIdentity = 0;
const char kSaveQuotaIdentity = 0;
const char kSaveDeleteIdentity = 0;
const char kSaveReadIdentity = 0;
const char kSaveUpdateIdentity = 0;

// XGameSaveInitializeProviderAsync: the provider is created in DoWork and handed over by Result.
// If cancelled or abandoned before Result hands out the handle, Cleanup removes it from the table.
class SaveInitOp final : public XAsyncProviderImpl {
public:
    explicit SaveInitOp(std::string configuration_id) : configuration_id_(std::move(configuration_id)) {}
    ~SaveInitOp() override { release_unclaimed(); }

    HResult call(XAsyncOp op, XAsyncBlock* block, size_t /*buffer_size*/, uint64_t buffer) override {
        switch (op) {
        case XAsyncOp::Begin:
            return XAsyncSchedule(block, 0);
        case XAsyncOp::DoWork:
            handle_ = add_save_provider(configuration_id_);
            XAsyncComplete(block, S_OK_HR, sizeof(uint64_t));
            return E_PENDING_HR;
        case XAsyncOp::GetResult:
            if (!com::write_guest(buffer, handle_)) {
                return E_INVALIDARG_HR;
            }
            handle_ = 0;
            return S_OK_HR;
        case XAsyncOp::Cancel:
            return E_NOTIMPL_HR;
        case XAsyncOp::Cleanup:
            release_unclaimed();
            return S_OK_HR;
        default:
            return S_OK_HR;
        }
    }

private:
    void release_unclaimed() {
        if (handle_ != 0) {
            save_providers().remove(handle_);
            handle_ = 0;
        }
    }

    std::string configuration_id_;
    uint64_t handle_ = 0;
};

// An XGameSave async operation whose work runs on the queue's work port: `work` returns the
// HRESULT and the result size, `result` writes the result into the guest buffer, and `cleanup`
// (optional) releases any side-table state on completion, cancellation, or abandonment.
class SaveWorkOp final : public XAsyncProviderImpl {
public:
    using Work = std::function<HResult(size_t* required)>;
    using Result = std::function<HResult(uint64_t buffer)>;
    using Cleanup = std::function<void()>;
    using OnBegin = std::function<void()>;
    SaveWorkOp(Work work, Result result, Cleanup cleanup = nullptr, OnBegin on_begin = nullptr)
        : work_(std::move(work)),
          result_(std::move(result)),
          cleanup_(std::move(cleanup)),
          on_begin_(std::move(on_begin)) {}
    ~SaveWorkOp() override { run_cleanup(); }

    HResult call(XAsyncOp op, XAsyncBlock* block, size_t /*buffer_size*/, uint64_t buffer) override {
        switch (op) {
        case XAsyncOp::Begin:
            if (on_begin_) {
                on_begin_();
            }
            return XAsyncSchedule(block, 0);
        case XAsyncOp::DoWork: {
            size_t required = 0;
            const HResult hr = work_(&required);
            XAsyncComplete(block, hr, hr < 0 ? 0 : required);
            return E_PENDING_HR;
        }
        case XAsyncOp::GetResult:
            return result_ ? result_(buffer) : S_OK_HR;
        case XAsyncOp::Cancel:
            return E_NOTIMPL_HR;
        case XAsyncOp::Cleanup:
            run_cleanup();
            return S_OK_HR;
        default:
            return S_OK_HR;
        }
    }

private:
    void run_cleanup() {
        if (cleanup_) {
            auto fn = std::move(cleanup_);
            cleanup_ = nullptr;
            fn();
        }
    }

    Work work_;
    Result result_;
    Cleanup cleanup_;
    OnBegin on_begin_;
};

// ReadBlobDataAsync results by guest XAsyncBlock until ReadBlobDataResult hands them over (the
// blob count is an output of Result, next to the buffer the framework fills).
struct PendingRead {
    std::mutex mutex;
    ReadBlobs read;
};
std::mutex g_pending_reads_mutex;
std::map<uint64_t, std::shared_ptr<PendingRead>> g_pending_reads;

void erase_pending_read_if_match(uint64_t async, const std::shared_ptr<PendingRead>& expected) {
    std::lock_guard<std::mutex> lock(g_pending_reads_mutex);
    auto it = g_pending_reads.find(async);
    if (it != g_pending_reads.end() && it->second == expected) {
        g_pending_reads.erase(it);
    }
}

class GameSaveApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XGameSave";

    // s3: XGameSaveInitializeProvider(user, configurationId, syncOnDemand, XGameSaveProviderHandle*).
    int32_t InitializeProvider(uint64_t user, uint64_t configuration_id, uint64_t /*sync_on_demand*/,
                               GuestPtr<uint64_t> provider) {
        if (provider.is_null()) {
            return E_POINTER_HR;
        }
        provider.write(0);
        if (user == 0 || configuration_id == 0) {
            return E_INVALIDARG_HR;
        }
        log_once("XGameSaveInitializeProvider");
        const uint64_t handle = add_save_provider(guest_string(configuration_id, 256));
        if (!provider.write(handle)) {
            save_providers().remove(handle);
            return E_INVALIDARG_HR;
        }
        return S_OK_HR;
    }

    // s4: XGameSaveInitializeProviderAsync(user, configurationId, syncOnDemand, XAsyncBlock*).
    int32_t InitializeProviderAsync(uint64_t user, uint64_t configuration_id, uint64_t /*sync_on_demand*/,
                                    uint64_t async) {
        if (async == 0 || user == 0 || configuration_id == 0) {
            return E_INVALIDARG_HR;
        }
        log_once("XGameSaveInitializeProviderAsync");
        Pg6XAsyncBlock* shadow = begin_async(async);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        const int32_t hr = XAsyncBeginWith(shadow, std::make_unique<SaveInitOp>(guest_string(configuration_id, 256)),
                                           async_identity_tag(&kSaveInitIdentity), "XGameSaveInitializeProviderAsync");
        if (hr < 0) {
            end_async(async);
        }
        return hr;
    }

    // s5: XGameSaveInitializeProviderResult(XAsyncBlock*, XGameSaveProviderHandle*).
    int32_t InitializeProviderResult(uint64_t async, uint64_t provider) {
        if (provider == 0) {
            return E_POINTER_HR;
        }
        com::write_guest(provider, uint64_t{0});
        return finish_async(async, &kSaveInitIdentity, sizeof(uint64_t), provider);
    }

    // s7: XGameSaveGetRemainingQuota(provider, int64_t* remainingQuota).
    int32_t GetRemainingQuota(uint64_t provider_handle, uint64_t remaining) {
        auto provider = save_providers().find(provider_handle);
        if (!provider || remaining == 0) {
            return E_INVALIDARG_HR;
        }
        int64_t value = 0;
        const int32_t hr = provider->store.remaining_quota(&value);
        if (!com::write_guest(remaining, hr < 0 ? int64_t{0} : value)) {
            return E_INVALIDARG_HR;
        }
        return hr;
    }

    // s8: XGameSaveGetRemainingQuotaAsync(provider, XAsyncBlock*).
    int32_t GetRemainingQuotaAsync(uint64_t provider_handle, uint64_t async) {
        auto provider = save_providers().find(provider_handle);
        if (!provider || async == 0) {
            return E_INVALIDARG_HR;
        }
        auto value = std::make_shared<int64_t>(0);
        return begin_work(async, &kSaveQuotaIdentity, "XGameSaveGetRemainingQuotaAsync",
                          [provider, value](size_t* required) {
                              *required = sizeof(int64_t);
                              return provider->store.remaining_quota(value.get());
                          },
                          [value](uint64_t buffer) {
                              return com::write_guest(buffer, *value) ? S_OK_HR : E_INVALIDARG_HR;
                          });
    }

    // s9: XGameSaveGetRemainingQuotaResult(XAsyncBlock*, int64_t* remainingQuota).
    int32_t GetRemainingQuotaResult(uint64_t async, uint64_t remaining) {
        if (remaining == 0) {
            return E_POINTER_HR;
        }
        com::write_guest(remaining, int64_t{0});
        return finish_async(async, &kSaveQuotaIdentity, sizeof(int64_t), remaining);
    }

    // s10: XGameSaveDeleteContainer(provider, containerName).
    int32_t DeleteContainer(uint64_t provider_handle, uint64_t name) {
        auto provider = save_providers().find(provider_handle);
        if (!provider || name == 0) {
            return E_INVALIDARG_HR;
        }
        return provider->store.delete_container(guest_string(name, 512));
    }

    // s11: XGameSaveDeleteContainerAsync(provider, containerName, XAsyncBlock*).
    int32_t DeleteContainerAsync(uint64_t provider_handle, uint64_t name, uint64_t async) {
        auto provider = save_providers().find(provider_handle);
        if (!provider || name == 0 || async == 0) {
            return E_INVALIDARG_HR;
        }
        const std::string container = guest_string(name, 512);
        if (!gamesave::valid_container_name(container)) {
            return gamesave::E_GS_INVALID_CONTAINER_NAME;
        }
        return begin_work(async, &kSaveDeleteIdentity, "XGameSaveDeleteContainerAsync",
                          [provider, container](size_t*) { return provider->store.delete_container(container); },
                          nullptr);
    }

    // s12: XGameSaveDeleteContainerResult(XAsyncBlock*).
    int32_t DeleteContainerResult(uint64_t async) { return finish_async(async, &kSaveDeleteIdentity, 0, 0); }

    // XGameSaveContainerInfo as handed to the enumeration callback (x64; GDK field order: name,
    // displayName, blobCount, totalSize, lastModifiedTime, needsSync).
    struct GuestContainerInfo {
        uint64_t name;
        uint64_t display_name;
        uint32_t blob_count;
        uint32_t pad;
        uint64_t total_size;
        uint64_t last_modified;  // time_t (seconds since 1970)
        uint8_t needs_sync;      // never: nothing is synchronised
        uint8_t pad2[7];
    };
    static_assert(sizeof(GuestContainerInfo) == 48);

    // Calls bool callback(const XGameSaveContainerInfo*, void* context) for every container whose
    // name starts with `prefix`, until the callback returns false.
    int32_t EnumerateContainers(uint64_t provider_handle, const std::string& prefix, uint64_t context,
                                uint64_t callback) {
        auto provider = save_providers().find(provider_handle);
        if (!provider || callback == 0) {
            return E_INVALIDARG_HR;
        }
        std::vector<gamesave::ContainerInfo> containers;
        const int32_t hr = provider->store.enumerate_containers(prefix, &containers);
        if (hr < 0) {
            return hr;
        }
        constexpr uint64_t kEpochDiffSecs = 11644473600ull;
        const com::GuestFunction<uint64_t(uint64_t, uint64_t)> cb(callback);
        playgta6::GuestState& guest_state = com::current_guest_state();
        for (const gamesave::ContainerInfo& info : containers) {
            const uint64_t size = sizeof(GuestContainerInfo) + info.name.size() + 1 + info.display_name.size() + 1;
            const uint64_t block = com::guest_alloc(size);
            if (block == 0) {
                return E_OUTOFMEMORY_HR;
            }
            GuestContainerInfo guest{};
            guest.name = block + sizeof(GuestContainerInfo);
            guest.display_name = guest.name + info.name.size() + 1;
            guest.total_size = info.total_size;
            guest.blob_count = info.blob_count;
            const uint64_t secs = info.last_modified / 10000000ull;
            guest.last_modified = secs >= kEpochDiffSecs ? secs - kEpochDiffSecs : 0;
            com::write_guest(block, guest);
            com::write_guest(guest.name, info.name.c_str(), info.name.size() + 1);
            com::write_guest(guest.display_name, info.display_name.c_str(), info.display_name.size() + 1);
            const bool keep_going = (cb.call(guest_state, block, context) & 0xFF) != 0;
            com::guest_free(block);
            if (!keep_going || playgta6::guest::unwind_pending(guest_state)) {
                break;
            }
        }
        return S_OK_HR;
    }

    // s13: XGameSaveEnumerateContainerInfoByName(provider, prefix, context, callback).
    // Per GDK spec, a null prefix enumerates all containers.
    int32_t EnumerateContainerInfoByName(uint64_t provider, uint64_t prefix, uint64_t context, uint64_t callback) {
        return EnumerateContainers(provider, prefix == 0 ? std::string() : guest_string(prefix, 256), context,
                                   callback);
    }

    // s14: XGameSaveEnumerateContainerInfo(provider, context, callback).
    int32_t EnumerateContainerInfo(uint64_t provider, uint64_t context, uint64_t callback) {
        return EnumerateContainers(provider, std::string(), context, callback);
    }

    // s15: no public XGameSave function, signature unknown: documented E_NOTIMPL, arguments untouched.
    int32_t GetContainerInfoUnsupported() {
        log_once("XGameSave slot 15 (GetContainerInfo)");
        return E_NOTIMPL_HR;
    }

    // s16: XGameSaveCreateContainer(provider, containerName, XGameSaveContainerHandle*). The title
    // opens every container it reads or writes this way (handle kept in its save manager, closed
    // through s17 before the next one is opened).
    int32_t CreateContainer(uint64_t provider_handle, uint64_t name, uint64_t container) {
        if (container == 0) {
            return E_POINTER_HR;
        }
        com::write_guest(container, uint64_t{0});
        auto provider = save_providers().find(provider_handle);
        if (!provider || name == 0) {
            return E_INVALIDARG_HR;
        }
        std::string text = guest_string(name, 512);
        if (!gamesave::valid_container_name(text)) {
            return gamesave::E_GS_INVALID_CONTAINER_NAME;
        }
        const uint64_t handle =
            save_containers().add(std::make_shared<SaveContainer>(SaveContainer{provider, std::move(text)}));
        if (!com::write_guest(container, handle)) {
            save_containers().remove(handle);
            return E_INVALIDARG_HR;
        }
        return S_OK_HR;
    }

    // s17: XGameSaveCloseContainer(XGameSaveContainerHandle).
    void CloseContainer(uint64_t container) {
        if (container != 0 && !save_containers().remove(container)) {
            com::detail::log_bad_pointer("XGameSaveContainerHandle", container);
        }
    }

    // Calls bool callback(const XGameSaveBlobInfo*, void* context) for every blob whose name starts
    // with `prefix`, until the callback returns false. A container never submitted has no blobs.
    int32_t EnumerateBlobs(uint64_t container_handle, const std::string& prefix, uint64_t context, uint64_t callback) {
        auto container = save_containers().find(container_handle);
        if (!container || callback == 0) {
            return E_INVALIDARG_HR;
        }
        std::vector<gamesave::BlobInfo> blobs;
        const int32_t hr = container->provider->store.enumerate_blobs(container->name, &blobs);
        if (hr < 0 && hr != gamesave::E_GS_NO_SUCH_CONTAINER) {
            return hr;
        }
        const com::GuestFunction<uint64_t(uint64_t, uint64_t)> cb(callback);
        playgta6::GuestState& guest_state = com::current_guest_state();
        for (const gamesave::BlobInfo& info : blobs) {
            if (info.name.compare(0, prefix.size(), prefix) != 0) {
                continue;
            }
            const uint64_t block = com::guest_alloc(sizeof(GuestBlobInfo) + info.name.size() + 1);
            if (block == 0) {
                return E_OUTOFMEMORY_HR;
            }
            GuestBlobInfo guest{};
            guest.name = block + sizeof(GuestBlobInfo);
            guest.size = info.size;
            com::write_guest(block, guest);
            com::write_guest(guest.name, info.name.c_str(), info.name.size() + 1);
            const bool keep_going = (cb.call(guest_state, block, context) & 0xFF) != 0;
            com::guest_free(block);
            if (!keep_going || playgta6::guest::unwind_pending(guest_state)) {
                break;
            }
        }
        return S_OK_HR;
    }

    // s18: XGameSaveEnumerateBlobInfo(container, context, callback).
    int32_t EnumerateBlobInfo(uint64_t container, uint64_t context, uint64_t callback) {
        return EnumerateBlobs(container, std::string(), context, callback);
    }

    // s19: XGameSaveEnumerateBlobInfoByName(container, blobNamePrefix, context, callback). The title
    // looks up "Save Game Header" this way and sizes its read buffer from the reported size.
    // Per GDK spec, a null prefix enumerates all blobs.
    int32_t EnumerateBlobInfoByName(uint64_t container, uint64_t prefix, uint64_t context, uint64_t callback) {
        return EnumerateBlobs(container, prefix == 0 ? std::string() : guest_string(prefix, 256), context, callback);
    }

    // s20: XGameSaveReadBlobData(container, const char** blobNames, uint32_t* countOfBlobs,
    // size_t blobsSize, XGameSaveBlob* blobData). No names (count 0) reads every blob.
    int32_t ReadBlobData(uint64_t container_handle, uint64_t names, uint64_t count_ptr, uint64_t size,
                         uint64_t buffer) {
        auto container = save_containers().find(container_handle);
        uint32_t count = 0;
        if (!container || count_ptr == 0 || !com::read_guest(count_ptr, count)) {
            return E_INVALIDARG_HR;
        }
        com::write_guest(count_ptr, uint32_t{0});
        std::vector<std::string> wanted;
        if (!guest_names(names, count, &wanted)) {
            return E_INVALIDARG_HR;
        }
        ReadBlobs read;
        const int32_t hr = read_blobs(*container, std::move(wanted), &read);
        if (hr < 0) {
            return hr;
        }
        if (size < read.required()) {
            return gamesave::E_GS_PROVIDED_BUFFER_TOO_SMALL;
        }
        if (!read.blobs.empty() && (buffer == 0 || !write_blobs(buffer, read))) {
            return E_INVALIDARG_HR;
        }
        com::write_guest(count_ptr, static_cast<uint32_t>(read.blobs.size()));
        return S_OK_HR;
    }

    // s21: XGameSaveReadBlobDataAsync(container, const char** blobNames, uint32_t countOfBlobs,
    // XAsyncBlock*). The result size (XAsyncGetResultSize) is what s22 needs as its buffer.
    int32_t ReadBlobDataAsync(uint64_t container_handle, uint64_t names, uint32_t count, uint64_t async) {
        auto container = save_containers().find(container_handle);
        std::vector<std::string> wanted;
        if (!container || async == 0 || !guest_names(names, count, &wanted)) {
            return E_INVALIDARG_HR;
        }
        if (Pg6XAsyncBlock* existing = cbk::async_shadow_find(async);
            existing != nullptr && XAsyncGetStatus(existing, false) == E_PENDING_HR) {
            return E_INVALIDARG_HR;
        }
        auto pending = std::make_shared<PendingRead>();
        // Register in g_pending_reads inside XAsyncOp::Begin (after XAsyncBeginWith confirms
        // `async` is not already in-flight) so a duplicate call never clobbers a live read.
        const int32_t hr = begin_work(
            async, &kSaveReadIdentity, "XGameSaveReadBlobDataAsync",
            [container, wanted, pending](size_t* required) {
                std::lock_guard<std::mutex> lock(pending->mutex);
                const HResult r = read_blobs(*container, wanted, &pending->read);
                *required = pending->read.required();
                return r;
            },
            [pending](uint64_t buffer) {
                std::lock_guard<std::mutex> lock(pending->mutex);
                return write_blobs(buffer, pending->read) ? S_OK_HR : E_INVALIDARG_HR;
            },
            [async, pending]() { erase_pending_read_if_match(async, pending); },
            [async, pending]() {
                std::lock_guard<std::mutex> lock(g_pending_reads_mutex);
                g_pending_reads[async] = pending;
            });
        return hr;
    }

    // s22: XGameSaveReadBlobDataResult(XAsyncBlock*, size_t blobsSize, XGameSaveBlob* blobData,
    // uint32_t* countOfBlobs).
    int32_t ReadBlobDataResult(uint64_t async, uint64_t size, uint64_t buffer, uint64_t count_ptr) {
        if (count_ptr == 0) {
            return E_POINTER_HR;
        }
        com::write_guest(count_ptr, uint32_t{0});
        std::shared_ptr<PendingRead> pending;
        {
            std::lock_guard<std::mutex> lock(g_pending_reads_mutex);
            auto it = g_pending_reads.find(async);
            if (it != g_pending_reads.end()) {
                pending = it->second;
            }
        }
        const int32_t hr = finish_async(async, &kSaveReadIdentity, size, buffer);
        if (hr == E_NOT_SUFFICIENT_BUFFER_HR) {
            return gamesave::E_GS_PROVIDED_BUFFER_TOO_SMALL;
        }
        if (hr == E_PENDING_HR) {
            return hr;
        }
        if (pending) {
            erase_pending_read_if_match(async, pending);
        }
        if (hr >= 0 && pending) {
            std::lock_guard<std::mutex> lock(pending->mutex);
            com::write_guest(count_ptr, static_cast<uint32_t>(pending->read.blobs.size()));
        }
        return hr;
    }

    // s23: XGameSaveCreateUpdate(container, containerDisplayName, XGameSaveUpdateHandle*).
    int32_t CreateUpdate(uint64_t container_handle, uint64_t display_name, uint64_t update) {
        if (update == 0) {
            return E_POINTER_HR;
        }
        com::write_guest(update, uint64_t{0});
        auto container = save_containers().find(container_handle);
        if (!container) {
            return E_INVALIDARG_HR;
        }
        auto state = std::make_shared<SaveUpdate>();
        state->provider = container->provider;
        state->container = container->name;
        state->display_name = guest_string(display_name, gamesave::kMaxDisplayNameChars);
        const uint64_t handle = save_updates().add(std::move(state));
        if (!com::write_guest(update, handle)) {
            save_updates().remove(handle);
            return E_INVALIDARG_HR;
        }
        return S_OK_HR;
    }

    // s24: XGameSaveCloseUpdate(XGameSaveUpdateHandle). An unsubmitted update is dropped.
    void CloseUpdate(uint64_t update) {
        if (update != 0 && !save_updates().remove(update)) {
            com::detail::log_bad_pointer("XGameSaveUpdateHandle", update);
        }
    }

    // s25: XGameSaveSubmitBlobWrite(update, blobName, const uint8_t* data, size_t size). The data is
    // copied now; a second write of the same blob replaces the first.
    int32_t SubmitBlobWrite(uint64_t update_handle, uint64_t name, uint64_t data, uint64_t size) {
        auto update = save_updates().find(update_handle);
        if (!update || name == 0 || (data == 0 && size != 0) || size > gamesave::kMaxBlobBytes) {
            return E_INVALIDARG_HR;
        }
        gamesave::BlobWrite write;
        write.name = guest_string(name, 256);
        if (!gamesave::valid_blob_name(write.name)) {
            return E_INVALIDARG_HR;
        }
        write.data.resize(static_cast<size_t>(size));
        if (size != 0 && !com::read_guest(data, write.data.data(), write.data.size())) {
            return E_INVALIDARG_HR;
        }
        std::lock_guard<std::mutex> lock(update->mutex);
        if (update->submitted) {
            return E_ILLEGAL_METHOD_CALL_HR;
        }
        std::erase(update->deletes, write.name);
        std::erase_if(update->writes, [&](const gamesave::BlobWrite& w) { return w.name == write.name; });
        update->writes.push_back(std::move(write));
        return S_OK_HR;
    }

    // s26: XGameSaveSubmitBlobDelete(update, blobName).
    int32_t SubmitBlobDelete(uint64_t update_handle, uint64_t name) {
        auto update = save_updates().find(update_handle);
        if (!update || name == 0) {
            return E_INVALIDARG_HR;
        }
        std::string blob = guest_string(name, 256);
        if (!gamesave::valid_blob_name(blob)) {
            return E_INVALIDARG_HR;
        }
        std::lock_guard<std::mutex> lock(update->mutex);
        if (update->submitted) {
            return E_ILLEGAL_METHOD_CALL_HR;
        }
        std::erase_if(update->writes, [&](const gamesave::BlobWrite& w) { return w.name == blob; });
        if (std::find(update->deletes.begin(), update->deletes.end(), blob) == update->deletes.end()) {
            update->deletes.push_back(std::move(blob));
        }
        return S_OK_HR;
    }

    // s27: XGameSaveSubmitUpdate(update): all writes and deletes, or nothing.
    int32_t SubmitUpdate(uint64_t update_handle) {
        auto update = save_updates().find(update_handle);
        return update ? submit_update(*update) : E_INVALIDARG_HR;
    }

    // s28: XGameSaveSubmitUpdateAsync(update, XAsyncBlock*). The title submits its header and
    // payload blobs this way and reads the outcome in the completion callback (s29).
    int32_t SubmitUpdateAsync(uint64_t update_handle, uint64_t async) {
        auto update = save_updates().find(update_handle);
        if (!update || async == 0) {
            return E_INVALIDARG_HR;
        }
        return begin_work(async, &kSaveUpdateIdentity, "XGameSaveSubmitUpdateAsync",
                          [update](size_t*) { return submit_update(*update); }, nullptr);
    }

    // s29: XGameSaveSubmitUpdateResult(XAsyncBlock*).
    int32_t SubmitUpdateResult(uint64_t async) { return finish_async(async, &kSaveUpdateIdentity, 0, 0); }

    // s6: XGameSaveCloseProvider(XGameSaveProviderHandle).
    void CloseProvider(uint64_t provider) {
        if (provider != 0 && !save_providers().remove(provider)) {
            com::detail::log_bad_pointer("XGameSaveProviderHandle", provider);
        }
    }

private:
    int32_t begin_work(uint64_t async, const void* identity, const char* name, SaveWorkOp::Work work,
                       SaveWorkOp::Result result, SaveWorkOp::Cleanup cleanup = nullptr,
                       SaveWorkOp::OnBegin on_begin = nullptr) {
        Pg6XAsyncBlock* shadow = begin_async(async);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        const int32_t hr = XAsyncBeginWith(
            shadow,
            std::make_unique<SaveWorkOp>(std::move(work), std::move(result), std::move(cleanup), std::move(on_begin)),
            async_identity_tag(identity), name);
        if (hr < 0) {
            end_async(async);
        }
        return hr;
    }

    // Result half of an async call: copies the result (size bytes) to `buffer` and ends the
    // shadow block once the operation is no longer pending.
    static int32_t finish_async(uint64_t async, const void* identity, uint64_t size, uint64_t buffer) {
        Pg6XAsyncBlock* shadow = find_async(async);
        if (shadow == nullptr) {
            return E_INVALIDARG_HR;
        }
        size_t used = 0;
        const int32_t hr =
            XAsyncGetResultWith(shadow, async_identity_tag(identity), static_cast<size_t>(size), buffer, &used);
        if (hr != E_PENDING_HR && hr != E_NOT_SUFFICIENT_BUFFER_HR) {  // a larger buffer may follow
            end_async(async);
        }
        return hr;
    }

    void log_once(const char* api) {
        if (!logged_.exchange(true)) {
            os::log(std::string("xgameruntime: ") + api + ": local game-save provider (dir " +
                    gamesave::save_dir() + "); no cloud sync");
        }
    }

    std::atomic<bool> logged_{false};
};

// XSystemAnalyticsInfo (x64): two XVersion (four uint16 each) and two 64-byte strings.
struct GuestAnalyticsInfo {
    uint16_t os_version[4];       // major, minor, build, revision
    uint16_t hosting_version[4];
    char family[64];
    char form[64];
};
static_assert(sizeof(GuestAnalyticsInfo) == 0x90, "XSystemAnalyticsInfo is 144 bytes");

// {b884675d-...}: XSystemGetAnalyticsInfo (returned by value through the hidden result pointer).
// A fixed, local description of the emulated console (the boot's default console type).
class AnalyticsInfoApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime XSystemAnalyticsInfo";

    uint64_t GetAnalyticsInfo(uint64_t result) {
        GuestAnalyticsInfo info{};
        info.os_version[0] = 10;
        info.os_version[2] = 22621;
        info.hosting_version[0] = 10;
        info.hosting_version[2] = 22621;
        std::strncpy(info.family, "Windows.Xbox", sizeof(info.family) - 1);
        std::strncpy(info.form, "Xbox Series X", sizeof(info.form) - 1);
        if (result != 0) {
            com::write_guest(result, &info, sizeof(info));
        }
        return result;
    }
};

// Interfaces whose slots are all logging stubs.
class StubApi : public com::ComObject {
public:
    static constexpr const char* kComClassName = "xgameruntime (stub interface)";
};

// ---------------------------------------------------------------------------
// Interface declarations
// ---------------------------------------------------------------------------

template <typename Host>
using M = com::Methods<Host>;

// Builds a method table for slots first..first+N-1 from {slot, desc} pairs (gaps are stubs).
template <size_t N>
struct SlotTable {
    com::MethodDesc slots[N];
};

template <size_t N>
constexpr SlotTable<N> slot_table(std::initializer_list<std::pair<uint32_t, com::MethodDesc>> entries) {
    SlotTable<N> table{};
    for (const auto& [slot, desc] : entries) {
        table.slots[slot - 3] = desc;
    }
    return table;
}

constexpr Guid kAsyncQueueGuid = com::make_guid("073b7dcb-1fcf-4030-94be-e3c9eb623428");
constexpr Guid kUserGuid = com::make_guid("01acd177-91f9-4763-a38e-ccbb55ce32e0");
constexpr Guid kUserExtIid = com::make_guid("cef4fac0-7676-4a94-a119-4c43f9eb5b74");
constexpr Guid kFeatureGuid = com::make_guid("8836fe87-edb9-4fe3-8dad-05f0d2cd5b40");
constexpr Guid kSystemProvider = com::make_guid("e349bd1a-fc20-4e40-b99c-4178cc6b409f");
constexpr Guid kSystemIid = com::make_guid("1861cf2e-e18b-4834-a9f5-b4a4e6efb4cf");
constexpr Guid kGameProvider = com::make_guid("973a344e-24bf-4d0f-8457-56c534892b29");
constexpr Guid kGameIid = com::make_guid("2549f142-6419-4a06-97b5-931aab7c2f34");
constexpr Guid kStoreProvider = com::make_guid("0dd112ac-7c24-448c-b92b-3960fb5bd30c");
constexpr Guid kStoreIid = com::make_guid("b09d803c-2414-4a05-82c6-66dfdc9e9a44");
constexpr Guid kStoreExtIid = com::make_guid("2d42fea5-e71d-4b76-97cd-c50afbb3ae5d");
constexpr Guid kNetworkingProvider = com::make_guid("37e56907-2f10-41e8-b72f-36edb185331a");
constexpr Guid kNetworkingIid = com::make_guid("bf2346b2-39af-4658-b5ea-44713c7e83b3");
constexpr Guid kPackageProvider = com::make_guid("af406016-e850-4aa8-a88d-2f3dcb9dac7e");
constexpr Guid kPackageIid = com::make_guid("0b9d556e-ab70-43f4-baa0-9999ac4cb040");
constexpr Guid kGameSaveProvider = com::make_guid("704c3f58-e629-4cc2-b197-30511b996fe2");
constexpr Guid kGameSaveIid = com::make_guid("1bfff3af-f14a-40a3-8e35-9ada906593f9");
constexpr Guid kPlsProvider = com::make_guid("f4faf4d4-2d04-4fce-b3e0-474a713a3e84");
constexpr Guid kPlsIid = com::make_guid("41a4e10c-5a7e-41d9-8c37-37bde62a07d6");
constexpr Guid kSpeechProvider = com::make_guid("3e241977-6237-41e9-8559-102c2d9983f1");
constexpr Guid kSpeechIid = com::make_guid("d722b373-8c4d-4692-9e51-d6ad9b37aa7d");
constexpr Guid kEventGuid = com::make_guid("bbfbdcc7-bfe7-409b-a5ca-edf054960b4d");
constexpr Guid kDisplayGuid = com::make_guid("1b339674-328d-4283-a200-3171f18d3639");
constexpr Guid kUnmapped3Provider = com::make_guid("03f0fe74-fdd9-4e5c-b630-f9339c47acc5");
constexpr Guid kUnmapped3Iid = com::make_guid("35f07670-706e-4bfb-9476-090798c5ebf3");
constexpr Guid kUnmapped9Provider = com::make_guid("a4f1aee2-4bf1-4485-b008-a7c26d52ac27");
constexpr Guid kUnmapped9Iid = com::make_guid("22e672d7-b4e3-406c-bd50-8f0d25236f9e");
constexpr Guid kUnmapped10Guid = com::make_guid("b884675d-b738-4a9c-815d-9a9a1e0c6c9b");
constexpr Guid kUnmapped13Provider = com::make_guid("dfcd4649-4ff8-4043-ba07-35d607df98b0");
constexpr Guid kUnmapped13Iid = com::make_guid("eaf669df-5542-4590-99a3-8dc061f837cc");

using AQ = M<AsyncQueueApi>;
constexpr auto kAsyncQueueTable = slot_table<27>({
    {3, AQ::method<&AsyncQueueApi::GetStatus>("XAsyncGetStatus")},
    {4, AQ::method<&AsyncQueueApi::GetResultSize>("XAsyncGetResultSize")},
    {5, AQ::method<&AsyncQueueApi::Cancel>("XAsyncCancel")},
    {6, AQ::method<&AsyncQueueApi::Run>("XAsyncRun")},
    {7, AQ::method<&AsyncQueueApi::Begin>("XAsyncBegin")},
    {9, AQ::method<&AsyncQueueApi::Schedule>("XAsyncSchedule")},
    {10, AQ::method<&AsyncQueueApi::Complete>("XAsyncComplete")},
    {11, AQ::method<&AsyncQueueApi::GetResult>("XAsyncGetResult")},
    {12, AQ::method<&AsyncQueueApi::Create>("XTaskQueueCreate")},
    {13, AQ::method<&AsyncQueueApi::CreateComposite>("XTaskQueueCreateComposite")},
    {14, AQ::method<&AsyncQueueApi::GetPort>("XTaskQueueGetPort")},
    {15, AQ::method<&AsyncQueueApi::DuplicateHandle>("XTaskQueueDuplicateHandle")},
    {16, AQ::method<&AsyncQueueApi::Dispatch>("XTaskQueueDispatch")},
    {17, AQ::method<&AsyncQueueApi::CloseHandle>("XTaskQueueCloseHandle")},
    {18, AQ::method<&AsyncQueueApi::SubmitCallback>("XTaskQueueSubmitCallback")},
    {19, AQ::method<&AsyncQueueApi::SubmitDelayedCallback>("XTaskQueueSubmitDelayedCallback")},
    {20, AQ::method<&AsyncQueueApi::RegisterMonitor>("XTaskQueueRegisterMonitor")},
    {21, AQ::method<&AsyncQueueApi::UnregisterMonitor>("XTaskQueueUnregisterMonitor")},
    {22, AQ::method<&AsyncQueueApi::Terminate>("XTaskQueueTerminate")},
    {25, AQ::method<&AsyncQueueApi::GetCurrentProcessTaskQueue>("XTaskQueueGetCurrentProcessTaskQueue")},
    {29, AQ::method<&AsyncQueueApi::AssertNotTimeSensitive>("XThreadAssertNotTimeSensitive")},
});
constexpr auto kIAsyncQueue =
    com::declare_interface<AsyncQueueApi>("xgameruntime.XAsyncTaskQueue", kAsyncQueueGuid, kAsyncQueueTable.slots,
                                          {.slot_count = 40});

using US = M<UserApi>;
constexpr auto kUserTable = slot_table<32>({
    {3, US::method<&UserApi::DuplicateHandle>("XUserDuplicateHandle")},
    {4, US::method<&UserApi::CloseHandle>("XUserCloseHandle")},
    {5, US::method<&UserApi::Compare>("XUserCompare")},
    {7, US::method<&UserApi::AddAsync>("XUserAddAsync")},
    {8, US::method<&UserApi::AddResult>("XUserAddResult")},
    {9, US::method<&UserApi::GetLocalId>("XUserGetLocalId")},
    {10, US::method<&UserApi::FindUserByLocalId>("XUserFindUserByLocalId")},
    {11, US::method<&UserApi::GetId>("XUserGetId")},
    {12, US::method<&UserApi::FindUserById>("XUserFindUserById")},
    {13, US::method<&UserApi::GetIsGuest>("XUserGetIsGuest")},
    {14, US::method<&UserApi::GetState>("XUserGetState")},
    {19, US::method<&UserApi::GetAgeGroup>("XUserGetAgeGroup")},
    {20, US::method<&UserApi::CheckPrivilege>("XUserCheckPrivilege")},
    {21, US::method<&UserApi::ResolvePrivilegeWithUiAsync>("XUserResolvePrivilegeWithUiAsync")},
    {22, US::method<&UserApi::ResolvePrivilegeWithUiResult>("XUserResolvePrivilegeWithUiResult")},
    {23, US::method<&UserApi::GetTokenAndSignatureAsync>("XUserGetTokenAndSignatureAsync")},
    {24, US::method<&UserApi::GetTokenAndSignatureResultSize>("XUserGetTokenAndSignatureResultSize")},
    {25, US::stub("XUserGetTokenAndSignatureResult")},
    {33, US::method<&UserApi::RegisterForChangeEvent>("XUserRegisterForChangeEvent")},
    {34, US::method<&UserApi::UnregisterForChangeEvent>("XUserUnregisterForChangeEvent")},
});
constexpr auto kIUser =
    com::declare_interface<UserApi>("xgameruntime.XUser", kUserGuid, kUserTable.slots, {.slot_count = 48});

using UE = M<UserExtApi>;
constexpr com::MethodDesc kUserExtMethods[] = {UE::method<&UserExtApi::GetGamertag>("XUserGetGamertag")};
constexpr auto kIUserExt = com::declare_interface<UserExtApi>("xgameruntime.XUserExt", kUserExtIid,
                                                              kUserExtMethods, {.slot_count = 16});

using FE = M<FeatureApi>;
constexpr com::MethodDesc kFeatureMethods[] = {
    FE::method<&FeatureApi::IsFeatureAvailable>("XGameRuntimeIsFeatureAvailable")};
constexpr auto kIFeature = com::declare_interface<FeatureApi>("xgameruntime.XGameRuntimeFeature", kFeatureGuid,
                                                              kFeatureMethods, {.slot_count = 16});

using SY = M<SystemApi>;
constexpr com::MethodDesc kSystemMethods[] = {
    SY::method<&SystemApi::GetConsoleId>("XSystemGetConsoleId"),
    SY::method<&SystemApi::GetXboxLiveSandboxId>("XSystemGetXboxLiveSandboxId"),
    SY::method<&SystemApi::GetAppSpecificDeviceId>("XSystemGetAppSpecificDeviceId"),
};
constexpr auto kISystem =
    com::declare_interface<SystemApi>("xgameruntime.XSystem", kSystemIid, kSystemMethods, {.slot_count = 24});

using GA = M<GameApi>;
constexpr com::MethodDesc kGameMethods[] = {
    GA::method<&GameApi::GetXboxTitleId>("XGameGetXboxTitleId"),
    GA::method<&GameApi::LaunchNewGame>("XLaunchNewGame"),
};
constexpr auto kIGame =
    com::declare_interface<GameApi>("xgameruntime.XGame", kGameIid, kGameMethods, {.slot_count = 16});

using ST = M<StoreApi>;
constexpr auto kStoreTable = slot_table<67>({
    {3, ST::method<&StoreApi::CreateContext>("XStoreCreateContext")},
    {4, ST::method<&StoreApi::CloseContextHandle>("XStoreCloseContextHandle")},
    {28, ST::method<&StoreApi::QueryGameLicenseAsync>("XStoreQueryGameLicenseAsync")},
    {65, ST::method<&StoreApi::QueryPackageIdentifier>("XStoreQueryPackageIdentifier")},
    {66, ST::stub("XStoreRegisterGameLicenseChanged")},
    {67, ST::stub("XStoreUnregisterGameLicenseChanged")},
    {68, ST::stub("XStoreRegisterPackageLicenseLost")},
    {69, ST::stub("XStoreUnregisterPackageLicenseLost")},
});
constexpr auto kIStore =
    com::declare_interface<StoreApi>("xgameruntime.XStore", kStoreIid, kStoreTable.slots, {.slot_count = 96});

using NW = M<NetworkingApi>;
constexpr auto kNetworkingTable = slot_table<15>({
    {3, NW::method<&NetworkingApi::NetworkUnreachable>("XNetworkingQueryPreferredLocalUdpMultiplayerPort")},
    {4, NW::method<&NetworkingApi::NetworkUnreachable>("XNetworkingQueryPreferredLocalUdpMultiplayerPortAsync")},
    {5, NW::method<&NetworkingApi::NetworkUnreachable>("XNetworkingQueryPreferredLocalUdpMultiplayerPortAsyncResult")},
    {8, NW::method<&NetworkingApi::NetworkUnreachable>("XNetworkingQuerySecurityInformationForUrlAsync")},
    {9, NW::method<&NetworkingApi::NetworkUnreachable>("XNetworkingQuerySecurityInformationForUrlAsyncResultSize")},
    {10, NW::method<&NetworkingApi::NetworkUnreachable>("XNetworkingQuerySecurityInformationForUrlAsyncResult")},
    {14, NW::method<&NetworkingApi::NetworkUnreachable>("XNetworkingVerifyServerCertificate")},
    {15, NW::method<&NetworkingApi::GetConnectivityHint>("XNetworkingGetConnectivityHint")},
    {16, NW::method<&NetworkingApi::RegisterConnectivityHintChanged>("XNetworkingRegisterConnectivityHintChanged")},
    {17, NW::method<&NetworkingApi::UnregisterConnectivityHintChanged>(
             "XNetworkingUnregisterConnectivityHintChanged")},
});
constexpr auto kINetworking = com::declare_interface<NetworkingApi>("xgameruntime.XNetworking", kNetworkingIid,
                                                                    kNetworkingTable.slots, {.slot_count = 32});

using PK = M<PackageApi>;
constexpr auto kPackageTable = slot_table<37>({
    {3, PK::method<&PackageApi::GetCurrentProcessPackageIdentifier>("XPackageGetCurrentProcessPackageIdentifier")},
    {4, PK::method<&PackageApi::IsPackagedProcess>("XPackageIsPackagedProcess")},
    {5, PK::method<&PackageApi::CreateInstallationMonitor>("XPackageCreateInstallationMonitor")},
    {6, PK::method<&PackageApi::CloseInstallationMonitorHandle>("XPackageCloseInstallationMonitorHandle")},
    {7, PK::method<&PackageApi::GetInstallationProgress>("XPackageGetInstallationProgress")},
    {9, PK::method<&PackageApi::RegisterInstallationProgressChanged>(
            "XPackageRegisterInstallationProgressChanged")},
    {10, PK::method<&PackageApi::UnregisterInstallationProgressChanged>(
             "XPackageUnregisterInstallationProgressChanged")},
    {11, PK::method<&PackageApi::GetUserLocale>("XPackageGetUserLocale")},
    {12, PK::method<&PackageApi::FindChunkAvailability>("XPackageFindChunkAvailability")},
    {14, PK::method<&PackageApi::ChangeChunkInstallOrder>("XPackageChangeChunkInstallOrder")},
    {16, PK::method<&PackageApi::InstallChunksAsync>("XPackageInstallChunksAsync")},
    {17, PK::method<&PackageApi::InstallChunksResult>("XPackageInstallChunksResult")},
    {18, PK::method<&PackageApi::EstimateDownloadSize>("XPackageEstimateDownloadSize")},
    {19, PK::method<&PackageApi::UninstallChunks>("XPackageUninstallChunks")},
    {24, PK::method<&PackageApi::GetMountPathSize>("XPackageGetMountPathSize")},
    {25, PK::method<&PackageApi::GetMountPath>("XPackageGetMountPath")},
    {26, PK::method<&PackageApi::CloseMountHandle>("XPackageCloseMountHandle")},
    {34, PK::method<&PackageApi::IsPackageInstalled>("XPackage slot 34 (bool(name), installed query)")},
    {37, PK::method<&PackageApi::MountWithUiAsync>("XPackageMountWithUiAsync")},
    {38, PK::method<&PackageApi::MountWithUiResult>("XPackageMountWithUiResult")},
    {39, PK::method<&PackageApi::EnumeratePackages>("XPackageEnumeratePackages")},
});
constexpr auto kIPackage = com::declare_interface<PackageApi>("xgameruntime.XPackage", kPackageIid,
                                                              kPackageTable.slots, {.slot_count = 48});

using GS = M<GameSaveApi>;
constexpr auto kGameSaveTable = slot_table<27>({
    {3, GS::method<&GameSaveApi::InitializeProvider>("XGameSaveInitializeProvider")},
    {4, GS::method<&GameSaveApi::InitializeProviderAsync>("XGameSaveInitializeProviderAsync")},
    {5, GS::method<&GameSaveApi::InitializeProviderResult>("XGameSaveInitializeProviderResult")},
    {6, GS::method<&GameSaveApi::CloseProvider>("XGameSaveCloseProvider")},
    {7, GS::method<&GameSaveApi::GetRemainingQuota>("XGameSaveGetRemainingQuota")},
    {8, GS::method<&GameSaveApi::GetRemainingQuotaAsync>("XGameSaveGetRemainingQuotaAsync")},
    {9, GS::method<&GameSaveApi::GetRemainingQuotaResult>("XGameSaveGetRemainingQuotaResult")},
    {10, GS::method<&GameSaveApi::DeleteContainer>("XGameSaveDeleteContainer")},
    {11, GS::method<&GameSaveApi::DeleteContainerAsync>("XGameSaveDeleteContainerAsync")},
    {12, GS::method<&GameSaveApi::DeleteContainerResult>("XGameSaveDeleteContainerResult")},
    {13, GS::method<&GameSaveApi::EnumerateContainerInfoByName>("XGameSaveEnumerateContainerInfoByName")},
    {14, GS::method<&GameSaveApi::EnumerateContainerInfo>("XGameSaveEnumerateContainerInfo")},
    {15, GS::method<&GameSaveApi::GetContainerInfoUnsupported>("XGameSaveGetContainerInfo")},
    {16, GS::method<&GameSaveApi::CreateContainer>("XGameSaveCreateContainer")},
    {17, GS::method<&GameSaveApi::CloseContainer>("XGameSaveCloseContainer")},
    {18, GS::method<&GameSaveApi::EnumerateBlobInfo>("XGameSaveEnumerateBlobInfo")},
    {19, GS::method<&GameSaveApi::EnumerateBlobInfoByName>("XGameSaveEnumerateBlobInfoByName")},
    {20, GS::method<&GameSaveApi::ReadBlobData>("XGameSaveReadBlobData")},
    {21, GS::method<&GameSaveApi::ReadBlobDataAsync>("XGameSaveReadBlobDataAsync")},
    {22, GS::method<&GameSaveApi::ReadBlobDataResult>("XGameSaveReadBlobDataResult")},
    {23, GS::method<&GameSaveApi::CreateUpdate>("XGameSaveCreateUpdate")},
    {24, GS::method<&GameSaveApi::CloseUpdate>("XGameSaveCloseUpdate")},
    {25, GS::method<&GameSaveApi::SubmitBlobWrite>("XGameSaveSubmitBlobWrite")},
    {26, GS::method<&GameSaveApi::SubmitBlobDelete>("XGameSaveSubmitBlobDelete")},
    {27, GS::method<&GameSaveApi::SubmitUpdate>("XGameSaveSubmitUpdate")},
    {28, GS::method<&GameSaveApi::SubmitUpdateAsync>("XGameSaveSubmitUpdateAsync")},
    {29, GS::method<&GameSaveApi::SubmitUpdateResult>("XGameSaveSubmitUpdateResult")},
});
constexpr auto kIGameSave = com::declare_interface<GameSaveApi>("xgameruntime.XGameSave", kGameSaveIid,
                                                               kGameSaveTable.slots, {.slot_count = 40});
using SX = M<StoreExtApi>;
constexpr auto kStoreExtTable = slot_table<70>({
    {71, SX::method<&StoreExtApi::AcquireLicenseForDurablesAsync>("XStoreAcquireLicenseForDurablesAsync")},
    {72, SX::method<&StoreExtApi::AcquireLicenseForDurablesResult>("XStoreAcquireLicenseForDurablesResult")},
});
constexpr auto kIStoreExt = com::declare_interface<StoreExtApi>("xgameruntime.XStoreExt", kStoreExtIid,
                                                                kStoreExtTable.slots, {.slot_count = 96});
using PL = M<PersistentLocalStorageApi>;
constexpr auto kPlsTable = slot_table<5>({
    {3, PL::method<&PersistentLocalStorageApi::GetPathSize>("XPersistentLocalStorageGetPathSize")},
    {4, PL::method<&PersistentLocalStorageApi::GetPath>("XPersistentLocalStorageGetPath")},
    {5, PL::method<&PersistentLocalStorageApi::GetSpaceInfo>("XPersistentLocalStorageGetSpaceInfo")},
    {6, PL::method<&PersistentLocalStorageApi::EnsureSpaceAsync>("XPersistentLocalStorageEnsureSpaceAsync")},
    {7, PL::method<&PersistentLocalStorageApi::EnsureSpaceResult>("XPersistentLocalStorageEnsureSpaceResult")},
});
constexpr auto kIPersistentLocalStorage = com::declare_interface<PersistentLocalStorageApi>(
    "xgameruntime.XPersistentLocalStorage", kPlsIid, kPlsTable.slots, {.slot_count = 16});
using SP = M<SpeechApi>;
// Slot map from the executable's wrappers (argument counts in brackets): s8 EnumerateInstalledVoices
// (2), s9 Create (1), s10 CloseHandle (1), s11 SetDefaultVoice (1), s12 SetCustomVoice (2), s13
// CreateStreamFromText (3), s14 CloseStreamHandle (1), s15 GetStreamDataSize (2), s16 GetStreamData
// (4), s21 CreateStreamFromSsml (3). s17..s20 are not called.
constexpr auto kSpeechTable = slot_table<19>({
    {8, SP::method<&SpeechApi::EnumerateInstalledVoices>("XSpeechSynthesizerEnumerateInstalledVoices")},
    {9, SP::method<&SpeechApi::Create>("XSpeechSynthesizerCreate")},
    {10, SP::method<&SpeechApi::Close>("XSpeechSynthesizerCloseHandle")},
    {11, SP::method<&SpeechApi::SetDefaultVoice>("XSpeechSynthesizerSetDefaultVoice")},
    {12, SP::method<&SpeechApi::SetCustomVoice>("XSpeechSynthesizerSetCustomVoice")},
    {13, SP::method<&SpeechApi::CreateStream>("XSpeechSynthesizerCreateStreamFromText")},
    {14, SP::method<&SpeechApi::CloseStream>("XSpeechSynthesizerCloseStreamHandle")},
    {15, SP::method<&SpeechApi::GetStreamSize>("XSpeechSynthesizerGetStreamDataSize")},
    {16, SP::method<&SpeechApi::GetStreamData>("XSpeechSynthesizerGetStreamData")},
    {21, SP::method<&SpeechApi::CreateStream>("XSpeechSynthesizerCreateStreamFromSsml")},
});
constexpr auto kISpeech = com::declare_interface<SpeechApi>("xgameruntime.XSpeechSynthesizer", kSpeechIid,
                                                            kSpeechTable.slots, {.slot_count = 32});
// R40: the four areas the title reaches from its legal and privacy screens no longer trap; every slot
// of an interface answers one fixed HRESULT. Evidence: static survey of the executable's wrappers and
// of every caller of them (R40 verification; no runtime trace of these slots exists yet):
//   events {bbfbdcc7}: S_OK. One wrapper, s3 (6 arguments), reached only after XGameRuntimeIsFeatureAvailable
//     (feature 20) answers true; with the feature table at false the wrapper returns E_NOTIMPL before it
//     queries this interface, so the slot answer is unobservable today. A truthful no-op if enabled.
//   shell {1b339674}: ERROR_NOT_SUPPORTED. s3(handle, ptr) fails into a logged error and the caller reports
//     failure; s4(&handle) result is ignored and its handle stays null; s5(handle) is only called for a
//     non-null handle. The function itself is not identified; every caller tolerates any failure.
//   capture {a4f1aee2}: ERROR_NOT_SUPPORTED. One wrapper, s5(2 arguments); the caller stores a status
//     (success 0, 0x82323002 3, any other failure 1) in a list and continues. Function not identified.
//   XGameUi {dfcd4649}: E_ABORT. s7/s8 = ShowPlayerProfileCardAsync/Result and s17/s18/s19 =
//     ShowTextEntryAsync/ResultSize/Result (named by the title's own error strings); s7 and s17 failing
//     logs the error and returns, so the Result slots are never reached. A profile-card success
//     answer would need a real dialog, so it stays a refusal.
constexpr int32_t kHrNotSupported = static_cast<int32_t>(0x80070032u);  // HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)
constexpr auto kIEvent = com::declare_interface<StubApi>(
    "xgameruntime.XGameEvent", kEventGuid, {},
    {.slot_count = 16, .policy = com::SlotPolicy::ReturnFixed, .stub_result = 0});
constexpr auto kIDisplay = com::declare_interface<StubApi>(
    "xgameruntime.{1b339674} (shell)", kDisplayGuid, {},
    {.slot_count = 16, .policy = com::SlotPolicy::ReturnFixed, .stub_result = kHrNotSupported});
using HD = M<HdrModeApi>;
constexpr auto kUnmapped3Table = slot_table<2>({
    {4, HD::method<&HdrModeApi::TryEnableHdrMode>("XDisplayTryEnableHdrMode")},
});
constexpr auto kIUnmapped3 = com::declare_interface<HdrModeApi>("xgameruntime.{03f0fe74}", kUnmapped3Iid,
                                                                kUnmapped3Table.slots, {.slot_count = 16});
constexpr auto kIUnmapped9 = com::declare_interface<StubApi>(
    "xgameruntime.{a4f1aee2} (capture)", kUnmapped9Iid, {},
    {.slot_count = 16, .policy = com::SlotPolicy::ReturnFixed, .stub_result = kHrNotSupported});
using AI = M<AnalyticsInfoApi>;
constexpr auto kUnmapped10Table = slot_table<1>({
    {3, AI::method<&AnalyticsInfoApi::GetAnalyticsInfo>("XSystemGetAnalyticsInfo")},
});
constexpr auto kIUnmapped10 = com::declare_interface<AnalyticsInfoApi>(
    "xgameruntime.{b884675d}", kUnmapped10Guid, kUnmapped10Table.slots, {.slot_count = 16});
constexpr auto kIUnmapped13 = com::declare_interface<StubApi>(
    "xgameruntime.{dfcd4649} (XGameUi)", kUnmapped13Iid, {},
    {.slot_count = 32, .policy = com::SlotPolicy::ReturnFixed, .stub_result = E_ABORT_HR});

// ---------------------------------------------------------------------------
// API table and singletons
// ---------------------------------------------------------------------------

struct ApiEntry {
    Guid provider;
    Guid iid;
    const com::InterfaceInfo* iface;
    com::ComObject* (*create)();  // returns an object holding one reference, nullptr on failure
};

template <typename T, typename Host>
com::ComObject* make(const com::Interface<Host>& iface) {
    return com::create_object<T>(com::implements(iface)).release_ownership();
}

const ApiEntry kApis[] = {
    {kAsyncQueueGuid, kAsyncQueueGuid, &kIAsyncQueue.info, [] { return make<AsyncQueueApi>(kIAsyncQueue); }},
    {kUserGuid, kUserGuid, &kIUser.info, [] { return make<UserApi>(kIUser); }},
    {kUserGuid, kUserExtIid, &kIUserExt.info, [] { return make<UserExtApi>(kIUserExt); }},
    {kFeatureGuid, kFeatureGuid, &kIFeature.info, [] { return make<FeatureApi>(kIFeature); }},
    {kSystemProvider, kSystemIid, &kISystem.info, [] { return make<SystemApi>(kISystem); }},
    {kGameProvider, kGameIid, &kIGame.info, [] { return make<GameApi>(kIGame); }},
    {kStoreProvider, kStoreIid, &kIStore.info, [] { return make<StoreApi>(kIStore); }},
    {kNetworkingProvider, kNetworkingIid, &kINetworking.info, [] { return make<NetworkingApi>(kINetworking); }},
    {kPackageProvider, kPackageIid, &kIPackage.info, [] { return make<PackageApi>(kIPackage); }},
    {kGameSaveProvider, kGameSaveIid, &kIGameSave.info, [] { return make<GameSaveApi>(kIGameSave); }},
    {kStoreProvider, kStoreExtIid, &kIStoreExt.info, [] { return make<StoreExtApi>(kIStoreExt); }},
    {kPlsProvider, kPlsIid, &kIPersistentLocalStorage.info,
     [] { return make<PersistentLocalStorageApi>(kIPersistentLocalStorage); }},
    {kSpeechProvider, kSpeechIid, &kISpeech.info, [] { return make<SpeechApi>(kISpeech); }},
    {kEventGuid, kEventGuid, &kIEvent.info, [] { return make<StubApi>(kIEvent); }},
    {kDisplayGuid, kDisplayGuid, &kIDisplay.info, [] { return make<StubApi>(kIDisplay); }},
    {kUnmapped3Provider, kUnmapped3Iid, &kIUnmapped3.info, [] { return make<HdrModeApi>(kIUnmapped3); }},
    {kUnmapped9Provider, kUnmapped9Iid, &kIUnmapped9.info, [] { return make<StubApi>(kIUnmapped9); }},
    {kUnmapped10Guid, kUnmapped10Guid, &kIUnmapped10.info, [] { return make<AnalyticsInfoApi>(kIUnmapped10); }},
    {kUnmapped13Provider, kUnmapped13Iid, &kIUnmapped13.info, [] { return make<StubApi>(kIUnmapped13); }},
};
constexpr size_t kApiCount = sizeof(kApis) / sizeof(kApis[0]);

struct ProviderState {
    std::mutex mutex;
    std::atomic<com::ComObject*> singletons[kApiCount]{};
    std::atomic<uint64_t> known_counts[kApiCount]{};
    std::map<std::pair<std::string, std::string>, uint64_t> unknown_requests;
    std::atomic<uint64_t> query_api{0};
    std::atomic<uint64_t> initialize_api{0};
    std::atomic<uint64_t> uninitialize_api{0};
};

ProviderState& state() {
    static ProviderState instance;
    return instance;
}

// ---------------------------------------------------------------------------
// Exports
// ---------------------------------------------------------------------------

int32_t QueryApiImpl(GuestPtr<Guid> provider_ptr, GuestPtr<Guid> iid_ptr, OutPtr out) {
    if (out.is_null()) {
        return E_POINTER_HR;
    }
    if (!out.write(0)) {
        com::detail::log_bad_pointer("QueryApiImpl out pointer", out.va());
        return E_POINTER_HR;
    }
    Guid provider{};
    Guid iid{};
    if (!provider_ptr.read(provider) || !iid_ptr.read(iid)) {
        com::detail::log_bad_pointer("QueryApiImpl GUID pointer", provider_ptr.is_null() ? provider_ptr.va() : iid_ptr.va());
        return E_POINTER_HR;
    }
    ProviderState& st = state();
    size_t index = kApiCount;
    for (size_t i = 0; i < kApiCount; ++i) {
        if (kApis[i].provider == provider && kApis[i].iid == iid) {
            index = i;
            break;
        }
    }
    if (index == kApiCount) [[unlikely]] {
        const std::string p_str = com::format_guid(provider);
        const std::string i_str = com::format_guid(iid);
        bool first_hit = false;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            first_hit = (++st.unknown_requests[{p_str, i_str}] == 1);
        }
        if (first_hit) {
            com::detail::diagnostic(("xgameruntime: QueryApiImpl for unknown API provider " +
                                     p_str + " interface " + i_str)
                                        .c_str());
        }
        return kUnknownApiResult;
    }

    st.known_counts[index].fetch_add(1, std::memory_order_relaxed);
    com::ComObject* object = st.singletons[index].load(std::memory_order_acquire);
    if (object == nullptr) [[unlikely]] {
        std::lock_guard<std::mutex> lock(st.mutex);
        object = st.singletons[index].load(std::memory_order_relaxed);
        if (object == nullptr) {
            object = kApis[index].create();
            st.singletons[index].store(object, std::memory_order_release);
        }
    }
    if (object == nullptr) {
        return E_OUTOFMEMORY_HR;
    }
    uint64_t pointer = 0;
    const int32_t hr = object->query_interface(iid, &pointer);
    if (hr >= 0 && !out.write(pointer)) {
        object->release();
        return E_POINTER_HR;
    }
    return hr;
}

int32_t InitializeApiImpl(uint32_t /*version_major*/, uint32_t /*version_minor*/) {
    return pg6_gdk_xgame_runtime_initialize();
}

int32_t InitializeApiImplEx(uint64_t /*version*/, uint64_t /*build*/, uint32_t /*flags*/) {
    return pg6_gdk_xgame_runtime_initialize();
}

int32_t InitializeApiImplEx2(uint64_t /*version*/, uint64_t /*build*/, uint32_t /*flags*/, uint64_t /*options*/) {
    return pg6_gdk_xgame_runtime_initialize();
}

void UninitializeApiImpl() {
    pg6_gdk_xgame_runtime_uninitialize();
}

void XErrorReport(int32_t hr, uint64_t message) {
    const std::string text = guest_string(message, 512);
    char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "xgameruntime: XErrorReport hr=0x%08X ", static_cast<uint32_t>(hr));
    com::detail::diagnostic((prefix + text).c_str());
}

struct ExportSpec {
    const char* name;
    playgta6::guest::HostThunkFn thunk;
    std::atomic<uint64_t> ProviderState::*slot;
};

const ExportSpec kExports[] = {
    {"QueryApiImpl", com::function_thunk<&QueryApiImpl>(), &ProviderState::query_api},
    {"InitializeApiImpl", com::function_thunk<&InitializeApiImpl>(), &ProviderState::initialize_api},
    {"InitializeApiImplEx", com::function_thunk<&InitializeApiImplEx>(), nullptr},
    {"InitializeApiImplEx2", com::function_thunk<&InitializeApiImplEx2>(), nullptr},
    {"UninitializeApiImpl", com::function_thunk<&UninitializeApiImpl>(), &ProviderState::uninitialize_api},
    {"XErrorReport", com::function_thunk<&XErrorReport>(), nullptr},
};

}  // namespace

uint64_t register_xgameruntime_provider() {
    namespace win32 = playgta6::os::win32;
    ProviderState& st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    const uint64_t module = win32::register_virtual_module("xgameruntime.dll", /*pinned=*/true);
    if (module == 0) {
        return 0;
    }
    for (const ExportSpec& e : kExports) {
        const uint64_t proc = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(e.thunk));
        // Re-registers the guest callable after a reset_guest_runtime() (tests); otherwise no-op.
        uint64_t callable = playgta6::guest::guest_callable_for_proc(proc);
        if (callable == 0) {
            callable = playgta6::guest::register_host_callable(e.thunk, e.name, proc);
        }
        if (callable == 0 || !win32::register_export("xgameruntime.dll", e.name, 0, proc)) {
            return 0;
        }
        if (e.slot != nullptr) {
            (st.*(e.slot)).store(callable, std::memory_order_release);
        }
    }
    return module;
}

uint64_t query_api_address() {
    return state().query_api.load(std::memory_order_acquire);
}

uint64_t initialize_api_address() {
    return state().initialize_api.load(std::memory_order_acquire);
}

uint64_t uninitialize_api_address() {
    return state().uninitialize_api.load(std::memory_order_acquire);
}

std::vector<ApiRequest> api_requests() {
    ProviderState& st = state();
    std::vector<ApiRequest> out;
    for (size_t i = 0; i < kApiCount; ++i) {
        const uint64_t count = st.known_counts[i].load(std::memory_order_relaxed);
        if (count != 0) {
            out.push_back(ApiRequest{com::format_guid(kApis[i].provider),
                                     com::format_guid(kApis[i].iid), count, true});
        }
    }
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        for (const auto& [key, count] : st.unknown_requests) {
            out.push_back(ApiRequest{key.first, key.second, count, false});
        }
    }
    std::sort(out.begin(), out.end(), [](const ApiRequest& a, const ApiRequest& b) {
        if (a.provider != b.provider) {
            return a.provider < b.provider;
        }
        return a.interface_id < b.interface_id;
    });
    return out;
}

namespace {
std::string_view exe_basename(std::string_view path) {
    while (!path.empty() && (path.back() == ' ' || path.back() == '\t')) {
        path.remove_suffix(1);
    }
    const size_t slash = path.find_last_of("\\/");
    return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

bool iequals_ascii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; };
        if (lower(a[i]) != lower(b[i])) {
            return false;
        }
    }
    return true;
}
}  // namespace

bool is_self_launch_target(std::string_view exe_path, std::string_view command_line) {
    size_t start = command_line.find_first_not_of(" \t");
    if (start == std::string_view::npos) {
        return false;
    }
    std::string_view first;
    if (command_line[start] == '"') {
        const size_t end = command_line.find('"', start + 1);
        first = command_line.substr(start + 1, end == std::string_view::npos ? std::string_view::npos : end - start - 1);
    } else {
        const size_t end = command_line.find_first_of(" \t", start);
        first = command_line.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
    }
    const std::string_view self = exe_basename(first);
    const std::string_view target = exe_basename(exe_path);
    return !self.empty() && iequals_ascii(self, target);
}

void set_xbox_title_id(uint32_t title_id) {
    g_title_id.store(title_id, std::memory_order_relaxed);
}

void set_xbox_live_sandbox_id(const std::string& sandbox_id) {
    std::lock_guard<std::mutex> lock(sandbox_mutex());
    sandbox_id_storage() = sandbox_id.substr(0, 15);  // XSystemXboxLiveSandboxIdMaxBytes is 16
}

std::string xbox_live_sandbox_id() {
    return configured_sandbox_id();
}

void set_user_age_group(UserAgeGroup group) {
    g_user_age_group.store(static_cast<uint32_t>(group), std::memory_order_relaxed);
}

UserAgeGroup user_age_group() {
    return static_cast<UserAgeGroup>(g_user_age_group.load(std::memory_order_relaxed));
}

bool parse_user_age_group(const std::string& text, UserAgeGroup* group) {
    static constexpr std::pair<const char*, UserAgeGroup> kNames[] = {
        {"unknown", UserAgeGroup::Unknown},
        {"child", UserAgeGroup::Child},
        {"teen", UserAgeGroup::Teen},
        {"adult", UserAgeGroup::Adult},
    };
    for (const auto& [name, value] : kNames) {
        if (text == name) {
            *group = value;
            return true;
        }
    }
    return false;
}

ProviderHandleCounts provider_handle_counts() {
    ProviderHandleCounts counts{};
    counts.task_queues = queues().size();
    counts.users = users().size();
    counts.stores = stores().size();
    counts.save_providers = save_providers().size();
    counts.save_containers = save_containers().size();
    counts.save_updates = save_updates().size();
    {
        std::lock_guard<std::mutex> reads(g_pending_reads_mutex);
        counts.pending_save_reads = g_pending_reads.size();
    }
    counts.tracked_async_shadows = shadow_tracker().size();
    return counts;
}

void reset_xgameruntime_provider() {
    delay_scheduler().reset();
    ProviderState& st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    for (auto& object : st.singletons) {
        object.store(nullptr, std::memory_order_release);  // owned by the COM bridge registry, dropped by reset_com_bridge()
    }
    for (auto& count : st.known_counts) {
        count.store(0, std::memory_order_relaxed);
    }
    st.unknown_requests.clear();
    st.query_api.store(0, std::memory_order_release);
    st.initialize_api.store(0, std::memory_order_release);
    st.uninitialize_api.store(0, std::memory_order_release);
    queues().clear();
    users().clear();
    stores().clear();
    ports().clear();
    installation_monitors().clear();
    package_mounts().clear();
    save_providers().clear();
    save_containers().clear();
    save_updates().clear();
    shadow_tracker().clear();
    {
        std::lock_guard<std::mutex> reads(g_pending_reads_mutex);
        g_pending_reads.clear();
    }
    {
        auto& tokens = user_change_tokens();
        std::lock_guard<std::mutex> tlock(tokens.mutex);
        tokens.active.clear();
        tokens.next = 1;
    }
    {
        auto& table = connectivity_callbacks();
        std::lock_guard<std::mutex> clock(table.mutex);
        table.live.clear();
    }
    g_title_id.store(0, std::memory_order_relaxed);
    set_xbox_live_sandbox_id("");
    set_user_age_group(UserAgeGroup::Unknown);
}

}  // namespace playgta6::os::gdk::provider

// The native harness's global operator new / delete (every overload: sized, aligned, nothrow) on
// mimalloc. Linked into playgta6_boot only (runtime/CMakeLists.txt, playgta6_host_alloc), so every C++
// allocation of the runtime and of the statically linked Dawn uses it; malloc / free, the CRT DLLs' own
// allocations and the guest's memory stay as they are.
//
// Same overload set as mimalloc-new-delete.h, plus the byte-sampling attribution of
// os/host_alloc_tags.h: a thread-local countdown per allocation, a filter bit test per free.
#include <mimalloc.h>

#include <cstddef>
#include <cstdint>
#include <new>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "os/host_alloc_tags.h"

namespace {

using playgta6::os::g_host_alloc_tracker;
using playgta6::os::HostAllocTracker;

// A sampled allocation: the tag of the calling thread and the return addresses (this function and the
// operator new that called it skipped: they are the same in every sample).
__declspec(noinline) void record_sample(HostAllocTracker* t, void* p) {
    void* frames[12];
    const USHORT n = RtlCaptureStackBackTrace(2, 12, frames, nullptr);
    uintptr_t addr[HostAllocTracker::kMaxFrames];
    const unsigned m = n < HostAllocTracker::kMaxFrames ? n : static_cast<unsigned>(HostAllocTracker::kMaxFrames);
    for (unsigned i = 0; i < m; ++i) addr[i] = reinterpret_cast<uintptr_t>(frames[i]);
    t->record(p, mi_usable_size(p), static_cast<playgta6::os::HostAllocTag>(playgta6::os::t_host_alloc_tag), addr, m);
}

inline void* track(void* p, size_t n) {
    if (p != nullptr) {
        HostAllocTracker* t = g_host_alloc_tracker.load(std::memory_order_relaxed);
        if (t != nullptr && playgta6::os::host_alloc_should_sample(n, t->interval())) record_sample(t, p);
    }
    return p;
}

// Before the block goes back: once it is free its address can be handed out (and sampled) again.
inline void untrack(void* p) {
    HostAllocTracker* t = g_host_alloc_tracker.load(std::memory_order_relaxed);
    if (t != nullptr) t->on_free(p);
}

}  // namespace

#if defined(_MSC_VER) && defined(_Ret_notnull_) && defined(_Post_writable_byte_size_)
#define pg6_decl_new(n) mi_decl_nodiscard mi_decl_restrict _Ret_notnull_ _Post_writable_byte_size_(n)
#define pg6_decl_new_nothrow(n) \
    mi_decl_nodiscard mi_decl_restrict _Ret_maybenull_ _Success_(return != NULL) _Post_writable_byte_size_(n)
#else
#define pg6_decl_new(n) mi_decl_nodiscard mi_decl_restrict
#define pg6_decl_new_nothrow(n) mi_decl_nodiscard mi_decl_restrict
#endif

void operator delete(void* p) noexcept { untrack(p); mi_free(p); }
void operator delete[](void* p) noexcept { untrack(p); mi_free(p); }

void operator delete(void* p, const std::nothrow_t&) noexcept { untrack(p); mi_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { untrack(p); mi_free(p); }

pg6_decl_new(n) void* operator new(std::size_t n) noexcept(false) { return track(mi_new(n), n); }
pg6_decl_new(n) void* operator new[](std::size_t n) noexcept(false) { return track(mi_new(n), n); }

pg6_decl_new_nothrow(n) void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    return track(mi_new_nothrow(n), n);
}
pg6_decl_new_nothrow(n) void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    return track(mi_new_nothrow(n), n);
}

void operator delete(void* p, std::size_t n) noexcept { untrack(p); mi_free_sized(p, n); }
void operator delete[](void* p, std::size_t n) noexcept { untrack(p); mi_free_sized(p, n); }

#if defined(__cpp_aligned_new)
void operator delete(void* p, std::align_val_t al) noexcept { untrack(p); mi_free_aligned(p, static_cast<size_t>(al)); }
void operator delete[](void* p, std::align_val_t al) noexcept { untrack(p); mi_free_aligned(p, static_cast<size_t>(al)); }
void operator delete(void* p, std::size_t n, std::align_val_t al) noexcept {
    untrack(p);
    mi_free_sized_aligned(p, n, static_cast<size_t>(al));
}
void operator delete[](void* p, std::size_t n, std::align_val_t al) noexcept {
    untrack(p);
    mi_free_sized_aligned(p, n, static_cast<size_t>(al));
}
void operator delete(void* p, std::align_val_t al, const std::nothrow_t&) noexcept {
    untrack(p);
    mi_free_aligned(p, static_cast<size_t>(al));
}
void operator delete[](void* p, std::align_val_t al, const std::nothrow_t&) noexcept {
    untrack(p);
    mi_free_aligned(p, static_cast<size_t>(al));
}

void* operator new(std::size_t n, std::align_val_t al) noexcept(false) {
    return track(mi_new_aligned(n, static_cast<size_t>(al)), n);
}
void* operator new[](std::size_t n, std::align_val_t al) noexcept(false) {
    return track(mi_new_aligned(n, static_cast<size_t>(al)), n);
}
void* operator new(std::size_t n, std::align_val_t al, const std::nothrow_t&) noexcept {
    return track(mi_new_aligned_nothrow(n, static_cast<size_t>(al)), n);
}
void* operator new[](std::size_t n, std::align_val_t al, const std::nothrow_t&) noexcept {
    return track(mi_new_aligned_nothrow(n, static_cast<size_t>(al)), n);
}
#endif

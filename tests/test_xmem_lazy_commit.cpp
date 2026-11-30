// #1077: Lazy commit (commit-on-first-touch) end-to-end tests for XMem virtual allocations,
// sub-range commit/decommit/release synchronization with win32::VirtualFree, protection changes,
// zero-skip transfer/unmap paths, MEM_WRITE_WATCH dirty tracking, VEH safety, concurrency, and
// memory_budget telemetry.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "os/memory_budget.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_lazy_commit.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_xmem_lazy_commit.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os;
using namespace playgta6::os::scarlett;
namespace w32 = playgta6::os::win32;

constexpr uint32_t kProtNoAccess = static_cast<uint32_t>(PageProtect::NoAccess);
constexpr uint32_t kProtReadOnly = static_cast<uint32_t>(PageProtect::ReadOnly);
constexpr uint32_t kProtReadWrite = static_cast<uint32_t>(PageProtect::ReadWrite);
constexpr uint32_t kProtExecRead = static_cast<uint32_t>(PageProtect::ExecuteRead);
constexpr uint32_t kProtExecReadWrite = static_cast<uint32_t>(PageProtect::ExecuteReadWrite);

bool all_zero(const uint8_t* p, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (p[i] != 0) {
            return false;
        }
    }
    return true;
}

#if defined(_WIN32) && defined(_MSC_VER)
bool faults_on_read(const void* p) {
    __try {
        volatile uint8_t v = *static_cast<const volatile uint8_t*>(p);
        (void)v;
        return false;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        return true;
    }
}

bool faults_on_write(void* p) {
    __try {
        *static_cast<volatile uint8_t*>(p) = 0x5Au;
        return false;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        return true;
    }
}
#endif

void test_xmem_large_commit_lazy_and_first_touch() {
    xmem_reset_for_testing();
    auto& arena = *w32::get_vmem_arena();
    const uint64_t arena_hc0 = arena.host_committed_bytes();

#if defined(_WIN32)
    const bool prev_lazy = lazy_commit_enabled();
    set_lazy_commit(true);
#endif

    constexpr uint64_t k64M = 64ull << 20;
    constexpr uint64_t k1M = 1ull << 20;

    void* ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k64M),
                                          kMemReserve | kMemCommit, 0x183u, kProtReadWrite);
    CHECK(ptr != nullptr);
    if (ptr == nullptr) {
#if defined(_WIN32)
        set_lazy_commit(prev_lazy);
#endif
        return;
    }
    const uint64_t va = arena.guest_address(ptr);
    auto* bytes = static_cast<uint8_t*>(ptr);

    // Working-set stats and VirtualQuery report logical committed state accurately.
    Pg6XMemWorkingSetStats ws{};
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_reserved_bytes == k64M);
    CHECK(ws.virtual_committed_bytes == k64M);

    w32::MemoryBasicInformation mbi{};
    CHECK(w32::VirtualQuery(va + 19 * k1M, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.allocation_base == va);
    CHECK(mbi.state == kMemCommit);
    CHECK(mbi.protect == kProtReadWrite);
    CHECK(mbi.region_size == k64M - 19 * k1M);

    // arena.read() and zero fill_committed() read/keep zeros without materializing untouched pages.
    std::vector<uint8_t> buf(256 * 1024, 0xEE);
    CHECK(arena.read(va + 10 * k1M, buf.data(), buf.size()));
    CHECK(all_zero(buf.data(), buf.size()));
    CHECK(arena.fill_committed(va + 12 * k1M, nullptr, k1M));

#if defined(_WIN32)
    constexpr uint64_t k64K = 64ull << 10;
    {
        MEMORY_BASIC_INFORMATION os_mbi{};
        CHECK(::VirtualQuery(bytes + 19 * k1M, &os_mbi, sizeof(os_mbi)) == sizeof(os_mbi));
        CHECK(os_mbi.State == MEM_RESERVE);

        const XMemMemorySummary xm = xmem_memory_summary();
        CHECK(xm.virtual_committed_bytes == k64M);
        CHECK(xm.virtual_lazy_deferred_bytes == k64M);
        CHECK(xm.virtual_host_committed_bytes == 0);
        CHECK(arena.host_committed_bytes() == arena_hc0);
        CHECK(is_host_range_unmaterialized(bytes, k64M));
    }

    // First raw write faults in exactly one 64 KiB granule, zero-filled around the written byte.
    const uint64_t faults0 = lazy_commit_faults();
    bytes[19 * k1M + 77] = 0x6Du;
    CHECK(lazy_commit_faults() == faults0 + 1);
    CHECK(bytes[19 * k1M] == 0 && bytes[19 * k1M + 77] == 0x6Du && bytes[19 * k1M + k64K - 1] == 0);
    {
        const XMemMemorySummary xm = xmem_memory_summary();
        CHECK(xm.virtual_host_committed_bytes == k64K);
        CHECK(xm.virtual_lazy_deferred_bytes == k64M - k64K);
        CHECK(arena.host_committed_bytes() == arena_hc0 + k64K);
        CHECK(!is_host_range_unmaterialized(bytes + 19 * k1M, k64K));
        CHECK(is_host_range_unmaterialized(bytes + 41 * k1M, k64K));
    }

    // First raw read faults in one 64 KiB granule and yields zero.
    const volatile uint8_t* vbytes = bytes;
    CHECK(vbytes[41 * k1M + 13] == 0);
    CHECK(lazy_commit_faults() == faults0 + 2);
    CHECK(xmem_memory_summary().virtual_host_committed_bytes == 2 * k64K);
#else
    bytes[19 * k1M + 77] = 0x6Du;
    CHECK(bytes[19 * k1M] == 0 && bytes[19 * k1M + 77] == 0x6Du);
    CHECK(bytes[41 * k1M + 13] == 0);
#endif

    // arena.write() materializes only the written pages and preserves written values.
    std::vector<uint8_t> pattern(kPageSize, 0xA7u);
    CHECK(arena.write(va + 5 * k1M, pattern.data(), pattern.size()));
    std::vector<uint8_t> readback(kPageSize, 0);
    CHECK(arena.read(va + 5 * k1M, readback.data(), readback.size()));
    CHECK(std::memcmp(readback.data(), pattern.data(), kPageSize) == 0);
#if defined(_WIN32)
    CHECK(xmem_memory_summary().virtual_host_committed_bytes == 2 * k64K + kPageSize);
    CHECK(arena.host_committed_bytes() == arena_hc0 + 2 * k64K + kPageSize);
#endif

    // Releasing through standard Win32 VirtualFree(MEM_RELEASE) cleans up XMem accounting too.
    CHECK(w32::VirtualFree(va, 0, kMemRelease));
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_reserved_bytes == 0);
    CHECK(ws.virtual_committed_bytes == 0);
    const XMemMemorySummary xm_after = xmem_memory_summary();
    CHECK(xm_after.virtual_lazy_deferred_bytes == 0);
    CHECK(xm_after.virtual_host_committed_bytes == 0);
    CHECK(arena.host_committed_bytes() == arena_hc0);
    CHECK(w32::VirtualQuery(va, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == kMemFree);

#if defined(_WIN32)
    set_lazy_commit(prev_lazy);
#endif
}

void test_xmem_subrange_commit_decommit_and_recommit() {
    xmem_reset_for_testing();
    auto& arena = *w32::get_vmem_arena();

    constexpr uint64_t k16M = 16ull << 20;
    constexpr uint64_t k4M = 4ull << 20;
    constexpr uint64_t k256K = 256ull << 10;
    constexpr uint64_t k128K = 128ull << 10;

    // Reserve 16 MiB without committing.
    void* base_ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k16M),
                                               kMemReserve, 0x21u, kProtReadWrite);
    CHECK(base_ptr != nullptr);
    if (base_ptr == nullptr) {
        return;
    }
    const uint64_t base = arena.guest_address(base_ptr);
    auto* bytes = static_cast<uint8_t*>(base_ptr);

    Pg6XMemWorkingSetStats ws{};
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_reserved_bytes == k16M);
    CHECK(ws.virtual_committed_bytes == 0);

    // Sub-range commit at base (256 KiB): must commit ONLY 256 KiB, not all 16 MiB!
    void* c0 = pg6_xbox_XMemVirtualAlloc(base_ptr, static_cast<size_t>(k256K),
                                         kMemCommit, 0x21u, kProtReadWrite);
    CHECK(c0 == base_ptr);
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_committed_bytes == k256K);

    w32::MemoryBasicInformation mbi{};
    CHECK(w32::VirtualQuery(base, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == kMemCommit && mbi.region_size == k256K && mbi.protect == kProtReadWrite);
    CHECK(w32::VirtualQuery(base + k256K, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == kMemReserve && mbi.region_size == k16M - k256K);

    // Second sub-range commit at base + 4 MiB (128 KiB).
    void* c1 = pg6_xbox_XMemVirtualAlloc(bytes + k4M, static_cast<size_t>(k128K),
                                         kMemCommit, 0x21u, kProtReadWrite);
    CHECK(c1 == bytes + k4M);
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_committed_bytes == k256K + k128K);
#if defined(_WIN32)
    CHECK(xmem_memory_summary().virtual_lazy_deferred_bytes == k256K + k128K);
    CHECK(xmem_memory_summary().virtual_host_committed_bytes == 0);
#endif

    // Re-committing overlapping [base, base + 256 KiB) with ReadOnly must not double-count.
    CHECK(pg6_xbox_XMemVirtualAlloc(base_ptr, static_cast<size_t>(k256K),
                                    kMemCommit, 0x21u, kProtReadOnly) == base_ptr);
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_committed_bytes == k256K + k128K);
    CHECK(w32::VirtualQuery(base, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == kMemCommit && mbi.protect == kProtReadOnly);

    // Make writable again, touch both halves of [0, 256 KiB), then decommit [0, 128 KiB).
    uint32_t old_prot = 0;
    CHECK(w32::VirtualProtect(base, k256K, kProtReadWrite, &old_prot));
    CHECK(old_prot == kProtReadOnly);
    bytes[100] = 0x11u;
    bytes[k128K + 100] = 0x22u;

    CHECK(w32::VirtualFree(base, k128K, kMemDecommit));
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_committed_bytes == k128K + k128K);
    CHECK(w32::VirtualQuery(base, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == kMemReserve && mbi.region_size == k128K);
    // Surviving half retains its data.
    CHECK(bytes[k128K + 100] == 0x22u);

    // Re-commit [0, 128 KiB): must be zero-filled again.
    CHECK(pg6_xbox_XMemVirtualAlloc(base_ptr, static_cast<size_t>(k128K),
                                    kMemCommit, 0x21u, kProtReadWrite) == base_ptr);
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_committed_bytes == k256K + k128K);
    CHECK(bytes[100] == 0);

    // Decommit entire region with size == 0 at base, then release.
    CHECK(w32::VirtualFree(base, 0, kMemDecommit));
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_committed_bytes == 0);
    CHECK(w32::VirtualFree(base, 0, kMemRelease));
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_reserved_bytes == 0 && ws.virtual_committed_bytes == 0);

    // Reuse the same guest VA via a fresh XMemVirtualAlloc (no stale VirtualRegion entry).
    void* reused = pg6_xbox_XMemVirtualAlloc(base_ptr, static_cast<size_t>(k256K),
                                             kMemReserve | kMemCommit, 0x21u, kProtReadWrite);
    CHECK(reused == base_ptr);
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_reserved_bytes == k256K && ws.virtual_committed_bytes == k256K);
    CHECK(w32::VirtualFree(base, 0, kMemRelease));
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_reserved_bytes == 0 && ws.virtual_committed_bytes == 0);
}

void test_xmem_virtual_protect_noaccess_and_veh_safety() {
    xmem_reset_for_testing();
    auto& arena = *w32::get_vmem_arena();

    constexpr uint64_t k1M = 1ull << 20;
    constexpr uint64_t k256K = 256ull << 10;

    // Cross-platform deferred NoAccess commit: 0 host commit on Windows, Linux, and Wasm64.
    void* na_ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k1M),
                                             kMemReserve | kMemCommit, 0, kProtNoAccess);
    CHECK(na_ptr != nullptr);
    if (na_ptr == nullptr) {
        return;
    }
    const uint64_t na_va = arena.guest_address(na_ptr);
    {
        const XMemMemorySummary xm = xmem_memory_summary();
        CHECK(xm.virtual_committed_bytes == k1M);
        CHECK(xm.virtual_lazy_deferred_bytes == k1M);
        CHECK(xm.virtual_host_committed_bytes == 0);
    }
    w32::MemoryBasicInformation mbi{};
    CHECK(w32::VirtualQuery(na_va, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == kMemCommit && mbi.protect == kProtNoAccess);

    // Transition sub-ranges: [0, 256K) -> ReadOnly, [256K, 512K) -> ReadWrite, [512K, 768K) -> ExecReadWrite.
    uint32_t old_prot = 0;
    CHECK(w32::VirtualProtect(na_va, k256K, kProtReadOnly, &old_prot));
    CHECK(old_prot == kProtNoAccess);
    CHECK(w32::VirtualProtect(na_va + k256K, k256K, kProtReadWrite, &old_prot));
    CHECK(old_prot == kProtNoAccess);
    CHECK(w32::VirtualProtect(na_va + 2 * k256K, k256K, kProtExecReadWrite, &old_prot));
    CHECK(old_prot == kProtNoAccess);

#if defined(_WIN32)
    // On Windows, transitioning NoAccess -> ReadOnly/ReadWrite enters lazy backing without eager commit!
    CHECK(xmem_memory_summary().virtual_lazy_deferred_bytes == k1M);
    CHECK(xmem_memory_summary().virtual_host_committed_bytes == 0);
#if defined(_MSC_VER)
    auto* na_bytes = static_cast<uint8_t*>(na_ptr);
    // ReadOnly reads zero and faults on write.
    CHECK(!faults_on_read(na_bytes + 32));
    CHECK(na_bytes[32] == 0);
    CHECK(faults_on_write(na_bytes + 32));
    // Remaining [768K, 1M) is still NoAccess: faults on both read and write.
    CHECK(faults_on_read(na_bytes + 3 * k256K + 16));
    CHECK(faults_on_write(na_bytes + 3 * k256K + 16));
#endif
#else
    uint64_t zero_val = 0x123456789ABCDEF0ull;
    CHECK(arena.read(na_va + 32, &zero_val, sizeof(zero_val)) && zero_val == 0);
#endif

    // Write to [256K, 512K), then MEM_RESET / MEM_RESET_UNDO across mixed materialized/unmaterialized pages.
    auto* rw_bytes = static_cast<uint8_t*>(na_ptr) + k256K;
    rw_bytes[16] = 0x42u;
    CHECK(rw_bytes[16] == 0x42u);
    CHECK(w32::VirtualAlloc(na_va + k256K, k256K, kMemReset, kProtReadWrite) == na_va + k256K);
    CHECK(w32::VirtualAlloc(na_va + k256K, k256K, kMemResetUndo, kProtReadWrite) == na_va + k256K);

    // Protect ReadWrite -> ReadOnly -> ExecRead -> NoAccess -> ReadWrite.
    CHECK(w32::VirtualProtect(na_va + k256K, k256K, kProtExecRead, &old_prot));
    CHECK(old_prot == kProtReadWrite);
    CHECK(w32::VirtualProtect(na_va + k256K, k256K, kProtNoAccess, &old_prot));
    CHECK(old_prot == kProtExecRead);
    CHECK(w32::VirtualProtect(na_va + k256K, k256K, kProtReadWrite, &old_prot));
    CHECK(old_prot == kProtNoAccess);

#if defined(_WIN32) && defined(_MSC_VER)
    constexpr uint64_t k64K = 64ull << 10;
    // VEH livelock guard: an externally re-protected PAGE_READONLY page inside a partially
    // materialized LazyRange (e.g. cold-granule parking or guard page) must pass cleanly to
    // EXCEPTION_CONTINUE_SEARCH instead of retrying forever.
    void* guard_ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k256K),
                                                kMemReserve | kMemCommit, 0, kProtReadWrite);
    CHECK(guard_ptr != nullptr);
    if (guard_ptr != nullptr) {
        auto* gp = static_cast<uint8_t*>(guard_ptr);
        gp[0] = 0x77u;  // materializes [0, 64K); [64K, 256K) stays lazy
        CHECK(!is_host_range_unmaterialized(gp, k64K));
        CHECK(is_host_range_unmaterialized(gp + k64K, k64K));
        DWORD prev_os_prot = 0;
        CHECK(::VirtualProtect(gp, kPageSize, PAGE_READONLY, &prev_os_prot) != 0);
        CHECK(faults_on_write(gp));  // must fault cleanly into __except, never livelock!
        CHECK(::VirtualProtect(gp, kPageSize, prev_os_prot, &prev_os_prot) != 0);
        gp[0] = 0x88u;
        CHECK(gp[0] == 0x88u);
        CHECK(w32::VirtualFree(arena.guest_address(guard_ptr), 0, kMemRelease));
    }
#endif

    CHECK(w32::VirtualFree(na_va, 0, kMemRelease));
    CHECK(xmem_memory_summary().virtual_committed_bytes == 0);
}

void test_xmem_transfer_and_physical_unmap_zero_skip() {
    xmem_reset_for_testing();
    auto& arena = *w32::get_vmem_arena();

    constexpr uint64_t k256K = 256ull << 10;
    constexpr uint64_t k64K = 64ull << 10;

    void* a_ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k256K),
                                            kMemReserve | kMemCommit, 0, kProtReadWrite);
    void* b_ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k256K),
                                            kMemReserve | kMemCommit, 0, kProtReadWrite);
    CHECK(a_ptr != nullptr && b_ptr != nullptr);
    if (a_ptr == nullptr || b_ptr == nullptr) {
        return;
    }
    auto* a = static_cast<uint8_t*>(a_ptr);
    auto* b = static_cast<uint8_t*>(b_ptr);

    // Direct helper checks (zero, tail non-zero, empty).
    uint8_t small[37] = {};
    CHECK(xmem_lazy::is_all_zero_or_unmaterialized(small, sizeof(small)));
    CHECK(xmem_lazy::is_all_zero_or_unmaterialized(nullptr, 0));
    small[36] = 1u;
    CHECK(!xmem_lazy::is_all_zero_or_unmaterialized(small, sizeof(small)));

    // 1. Untouched lazy src -> untouched lazy dst: zero faults, zero host commit on Windows.
    const uint64_t faults0 = lazy_commit_faults();
    CHECK(xmem_lazy::is_all_zero_or_unmaterialized(a, static_cast<size_t>(k256K)));
    CHECK(pg6_xbox_XMemTransferMemory(b, a, static_cast<size_t>(k256K), 0) == gdk::S_OK_HR);
#if defined(_WIN32)
    CHECK(lazy_commit_faults() == faults0);
    CHECK(is_host_range_unmaterialized(a, k256K));
    CHECK(is_host_range_unmaterialized(b, k256K));
#else
    (void)faults0;
#endif

    // 2. Write non-zero into b[0..4K), transfer from untouched lazy a -> b: zeroes b without faulting a.
    std::memset(b, 0x5Eu, kPageSize);
    const uint64_t faults1 = lazy_commit_faults();
    CHECK(pg6_xbox_XMemTransferMemory(b, a, static_cast<size_t>(k256K), 0) == gdk::S_OK_HR);
    CHECK(all_zero(b, kPageSize));
#if defined(_WIN32)
    CHECK(lazy_commit_faults() == faults1);
    CHECK(is_host_range_unmaterialized(a, k256K));
    CHECK(is_host_range_unmaterialized(b + k64K, k256K - k64K));
#else
    (void)faults1;
#endif

    // 3. Materialized src -> untouched lazy dst (non-overlapping), plus overlapping self-transfer.
    for (size_t i = 0; i < 4096; ++i) {
        a[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    }
    CHECK(pg6_xbox_XMemTransferMemory(b + k64K, a, 4096, 0) == gdk::S_OK_HR);
    CHECK(std::memcmp(b + k64K, a, 4096) == 0);
    // Overlapping forward move inside b + k64K.
    CHECK(pg6_xbox_XMemTransferMemory(b + k64K + 128, b + k64K, 2048, 0) == gdk::S_OK_HR);
    CHECK(std::memcmp(b + k64K + 128, a, 2048) == 0);

    CHECK(w32::VirtualFree(arena.guest_address(a_ptr), 0, kMemRelease));
    CHECK(w32::VirtualFree(arena.guest_address(b_ptr), 0, kMemRelease));

    // 4. Physical page mapped into a non-shared plain reservation (MEM_LARGE_PAGES | MEM_RESERVE)
    // and unmapped without ever being touched: copy_to_store must NOT fault-materialize it.
    void* phys_res = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(2 * k64K),
                                               kXMemFlagLargePages | kMemReserve, 0x21u, kProtReadWrite);
    CHECK(phys_res != nullptr);
    if (phys_res != nullptr) {
        size_t n = 2;
        uint64_t pfns[2] = {};
        CHECK(pg6_xbox_XMemAllocatePhysicalPages(kXMemFlagPage64K, &n, pfns) == 1);
        CHECK(pg6_xbox_XMemMapPhysicalPages(phys_res, 1, &pfns[0]) == phys_res);
        const uint64_t faults_before_unmap = lazy_commit_faults();
        CHECK(pg6_xbox_XMemMapPhysicalPages(phys_res, 1, nullptr) == phys_res);
#if defined(_WIN32)
        CHECK(lazy_commit_faults() == faults_before_unmap);
#else
        (void)faults_before_unmap;
#endif
        const XMemMemorySummary xm_unmap = xmem_memory_summary();
        CHECK(xm_unmap.pages_in_store == 0 && xm_unmap.store_bytes == 0);

        // Now map page 1, write non-zero bytes, unmap (saved to store), remap and verify preserved!
        CHECK(pg6_xbox_XMemMapPhysicalPages(phys_res, 1, &pfns[1]) == phys_res);
        static_cast<uint8_t*>(phys_res)[1234] = 0xC9u;
        CHECK(pg6_xbox_XMemMapPhysicalPages(phys_res, 1, nullptr) == phys_res);
        CHECK(xmem_memory_summary().pages_in_store == 1);
        CHECK(pg6_xbox_XMemMapPhysicalPages(phys_res, 1, &pfns[1]) == phys_res);
        CHECK(static_cast<uint8_t*>(phys_res)[1234] == 0xC9u);
        CHECK(pg6_xbox_XMemMapPhysicalPages(phys_res, 1, nullptr) == phys_res);
        CHECK(pg6_xbox_XMemFreePhysicalPages(2, pfns) == 1);
        CHECK(w32::VirtualFree(arena.guest_address(phys_res), 0, kMemRelease));
    }
}

void test_xmem_write_watch_on_lazy_virtual_alloc() {
#if defined(_WIN32)
    xmem_reset_for_testing();
    VirtualMemoryArena* prev_arena = w32::get_vmem_arena();
    const bool prev_lazy = lazy_commit_enabled();
    set_lazy_commit(true);
    set_write_tracking(true);
    VirtualMemoryArena watched(kDefaultArenaBase, 64ull << 20, ArenaPlacement::Anywhere);
    set_write_tracking(false);
    CHECK(watched.valid());
    if (!watched.valid()) {
        set_lazy_commit(prev_lazy);
        return;
    }
    w32::set_vmem_arena(&watched);

    constexpr uint64_t k512K = 512ull << 10;
    constexpr uint64_t k64K = 64ull << 10;
    void* ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k512K),
                                          kMemReserve | kMemCommit, 0x183u, kProtReadWrite);
    CHECK(ptr != nullptr);
    if (ptr != nullptr) {
        const uint64_t va = watched.guest_address(ptr);
        auto* p = static_cast<uint8_t*>(ptr);
        CHECK(watched.host_committed_bytes() == 0);

        WriteCursor cur;
        std::vector<uint64_t> dirty;
        // First take consumes the initial commit-log entry.
        CHECK(take_written_pages(p, k512K, &cur, &dirty));
        dirty.clear();
        // Second take: untouched lazy pages report zero dirty pages and stay deferred.
        CHECK(take_written_pages(p, k512K, &cur, &dirty) && dirty.empty());
        CHECK(watched.host_committed_bytes() == 0);

        // Raw read of page 5 faults in its 64 KiB granule. On Windows MEM_WRITE_WATCH, resolving
        // the demand-zero fault for page 5 may mark page 5 itself, but must NOT mark the other
        // 15 pages in the 64 KiB granule or any untouched lazy granules.
        const volatile uint8_t* vp = p;
        CHECK(vp[5 * kWrittenPageSize] == 0);
        CHECK(watched.host_committed_bytes() == k64K);
        CHECK(take_written_pages(p, k512K, &cur, &dirty));
        CHECK(dirty.empty() || dirty == (std::vector<uint64_t>{5 * kWrittenPageSize}));
        dirty.clear();

        // Raw write to page 20 faults in its 64 KiB granule; only page 20 is reported written.
        p[20 * kWrittenPageSize + 9] = 0x5Bu;
        CHECK(watched.host_committed_bytes() == 2 * k64K);
        CHECK(take_written_pages(p, k512K, &cur, &dirty));
        CHECK(dirty == (std::vector<uint64_t>{20 * kWrittenPageSize}));
        dirty.clear();

        // arena.write() to page 40 materializes and marks only page 40.
        const uint32_t tag = 0xDEADC0DEu;
        CHECK(watched.write(va + 40 * kWrittenPageSize, &tag, sizeof(tag)));
        CHECK(take_written_pages(p, k512K, &cur, &dirty));
        CHECK(dirty == (std::vector<uint64_t>{40 * kWrittenPageSize}));

        CHECK(w32::VirtualFree(va, 0, kMemRelease));
    }

    xmem_reset_for_testing();
    w32::set_vmem_arena(prev_arena);
    set_lazy_commit(prev_lazy);
#endif
}

void test_xmem_concurrent_lazy_first_touch() {
    xmem_reset_for_testing();
    auto& arena = *w32::get_vmem_arena();

    constexpr uint64_t k8M = 8ull << 20;
    constexpr uint64_t k64K = 64ull << 10;
    constexpr uint64_t k1M = 1ull << 20;

    void* ptr = pg6_xbox_XMemVirtualAlloc(nullptr, static_cast<size_t>(k8M),
                                          kMemReserve | kMemCommit, 0x183u, kProtReadWrite);
    CHECK(ptr != nullptr);
    if (ptr == nullptr) {
        return;
    }
    const uint64_t base = arena.guest_address(ptr);
    auto* raw = static_cast<uint8_t*>(ptr);

    std::atomic<int> errors{0};
    std::vector<std::thread> threads;

    // 4 threads concurrently racing first-touch writes/reads on overlapping and adjacent 64 KiB granules
    // in [0, 4 MiB) (each thread writes to its own byte lane inside every page so overlapping
    // granule faults race without data races on the same byte).
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            const uint8_t tag = static_cast<uint8_t>(0x30u + t);
            for (uint64_t g = 0; g < 64; ++g) {
                const uint64_t idx = (g * 17u + static_cast<uint64_t>(t) * 13u) % 64u;
                const uint64_t off = idx * k64K + static_cast<uint64_t>(t) * 64u;
                if (raw[off] != 0) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
                raw[off] = tag;
                {
                    VirtualMemoryArena::ReadHold hold;
                    const uint8_t* held = arena.host_ptr_const_held(base + idx * k64K, k64K, hold);
                    if (held == nullptr || held[static_cast<size_t>(t) * 64u] != tag) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                w32::MemoryBasicInformation mbi{};
                if (w32::VirtualQuery(base + idx * k64K, &mbi, sizeof(mbi)) != sizeof(mbi) ||
                    mbi.state != kMemCommit) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    // 2 threads concurrently toggling VirtualProtect (ReadOnly <-> ReadWrite) and reading in [4 MiB, 6 MiB).
    for (int t = 0; t < 2; ++t) {
        threads.emplace_back([&, t] {
            const uint64_t sub_base = base + (4 + static_cast<uint64_t>(t)) * k1M;
            std::vector<uint8_t> tmp(kPageSize, 0xFFu);
            for (int iter = 0; iter < 40; ++iter) {
                uint32_t old_p = 0;
                const uint64_t gran = sub_base + static_cast<uint64_t>(iter % 16) * k64K;
                if (!w32::VirtualProtect(gran, k64K, (iter & 1) ? kProtReadOnly : kProtReadWrite, &old_p)) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
                if (!arena.read(gran, tmp.data(), tmp.size()) || !all_zero(tmp.data(), tmp.size())) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    // 2 threads concurrently cycling MEM_DECOMMIT + XMemVirtualAlloc(MEM_COMMIT) + touch in [6 MiB, 8 MiB).
    for (int t = 0; t < 2; ++t) {
        threads.emplace_back([&, t] {
            const uint64_t sub_base = base + (6 + static_cast<uint64_t>(t)) * k1M;
            uint8_t* sub_raw = raw + (6 + static_cast<uint64_t>(t)) * k1M;
            for (int iter = 0; iter < 24; ++iter) {
                const uint64_t off = static_cast<uint64_t>(iter % 8) * k64K;
                if (!w32::VirtualFree(sub_base + off, k64K, kMemDecommit)) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (pg6_xbox_XMemVirtualAlloc(sub_raw + off, static_cast<size_t>(k64K),
                                              kMemCommit, 0x183u, kProtReadWrite) != sub_raw + off) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (sub_raw[off + 7] != 0) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
                sub_raw[off + 7] = static_cast<uint8_t>(0xA0u + t);
            }
        });
    }

    for (auto& th : threads) {
        th.join();
    }
    CHECK(errors.load() == 0);

    // Verify all 4 overlapping writer lanes in [0, 4 MiB) survived intact.
    for (uint64_t g = 0; g < 64; ++g) {
        for (int t = 0; t < 4; ++t) {
            CHECK(raw[g * k64K + static_cast<uint64_t>(t) * 64u] == static_cast<uint8_t>(0x30u + t));
        }
    }

    CHECK(w32::VirtualFree(base, 0, kMemRelease));
    Pg6XMemWorkingSetStats ws{};
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.virtual_reserved_bytes == 0 && ws.virtual_committed_bytes == 0);
}

void test_memory_budget_lazy_telemetry() {
    // Backward-compatible default (deferred == 0): host_private == arena_committed + shadow_resident.
    MemoryBudgetInput base;
    base.arena_committed = 4ull << 30;
    base.shadow_resident = 128ull << 20;
    base.xmem_virtual_committed = 3ull << 30;
    const MemoryBudgetTotals t0 = memory_budget_totals(base);
    CHECK(t0.arena_lazy_deferred == 0);
    CHECK(t0.arena_host_committed == (4ull << 30));
    CHECK(t0.host_private == (4ull << 30) + (128ull << 20));
    CHECK(t0.xmem_virtual_host_committed == (3ull << 30));
    CHECK(t0.xmem_virtual_lazy_deferred == 0);

    // Lazy commit saving ~1.7 GiB of untouched virtual commit.
    MemoryBudgetInput lazy = base;
    lazy.arena_lazy_deferred = 1700ull << 20;
    lazy.arena_lazy_commit_faults = 12345;
    lazy.xmem_virtual_lazy_deferred = 1600ull << 20;
    const MemoryBudgetTotals t1 = memory_budget_totals(lazy);
    CHECK(t1.arena_lazy_deferred == (1700ull << 20));
    CHECK(t1.arena_host_committed == (4ull << 30) - (1700ull << 20));
    CHECK(t1.arena_lazy_commit_faults == 12345);
    CHECK(t1.host_private == t1.arena_host_committed + (128ull << 20));
    CHECK(t1.xmem_virtual_lazy_deferred == (1600ull << 20));
    CHECK(t1.xmem_virtual_host_committed == (3ull << 30) - (1600ull << 20));

    const std::string json = memory_budget_json(lazy);
    CHECK(json.find("\"host_committed\": " + std::to_string(t1.arena_host_committed)) != std::string::npos);
    CHECK(json.find("\"lazy_deferred\": " + std::to_string(t1.arena_lazy_deferred)) != std::string::npos);
    CHECK(json.find("\"lazy_commit_faults\": 12345") != std::string::npos);
    CHECK(json.find("\"virtual_host_committed\": " + std::to_string(t1.xmem_virtual_host_committed)) !=
          std::string::npos);
    CHECK(json.find("\"virtual_lazy_deferred\": " + std::to_string(t1.xmem_virtual_lazy_deferred)) !=
          std::string::npos);

    // Defensive clamping when deferred > committed.
    MemoryBudgetInput clamped = lazy;
    clamped.arena_lazy_deferred = clamped.arena_committed + 4096;
    clamped.xmem_virtual_lazy_deferred = clamped.xmem_virtual_committed + 4096;
    const MemoryBudgetTotals tc = memory_budget_totals(clamped);
    CHECK(tc.arena_host_committed == 0 && tc.arena_lazy_deferred == clamped.arena_committed);
    CHECK(tc.xmem_virtual_host_committed == 0 &&
          tc.xmem_virtual_lazy_deferred == clamped.xmem_virtual_committed);
}

}  // namespace

int main() {
    test_xmem_large_commit_lazy_and_first_touch();
    test_xmem_subrange_commit_decommit_and_recommit();
    test_xmem_virtual_protect_noaccess_and_veh_safety();
    test_xmem_transfer_and_physical_unmap_zero_skip();
    test_xmem_write_watch_on_lazy_virtual_alloc();
    test_xmem_concurrent_lazy_first_touch();
    test_memory_budget_lazy_telemetry();

    xmem_reset_for_testing();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_xmem_lazy_commit: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xmem_lazy_commit: all checks passed\n");
    return 0;
}

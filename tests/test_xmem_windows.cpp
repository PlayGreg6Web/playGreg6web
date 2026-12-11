// XMem CPU/GPU windows (O27): recognition, alias pairs, phantom placement, physical pages mapped
// into the windows with one copy of the bytes, GPU page table, accounting and the browser budget
// planner replaying the title's reservation sequence. Synthetic data only.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <utility>
#include <cstring>
#include <vector>

#include "os/ucrt_bridge.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"
#include "test_scratch.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_xmem_windows.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os;
namespace xw = playgta6::os::xmem_windows;
using namespace playgta6::os::scarlett;

constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t k64K = 64ull << 10;

// The title's window reservation shapes (xmem_windows.h): MEM_RESERVE | MEM_64K_PAGES, no commit.
constexpr uint32_t kWindowType = 0x20402000u;
constexpr uint32_t kCpuProtect = 0x4u;    // PAGE_READWRITE
constexpr uint32_t kGpuProtect = 0x801u;  // PAGE_GRAPHICS_NOACCESS | PAGE_NOACCESS

VirtualMemoryArena& arena() {
    return *win32::get_vmem_arena();
}

uint64_t va_of(const void* p) {
    return arena().guest_address(p);
}

// Window size used in process-arena tests: the real 16 GiB where the arena can hold it (native,
// 64 GiB), 1 GiB in the 4 GiB wasm test arena.
uint64_t window_size() {
    return arena().space_size() >= 40 * GiB ? 16 * GiB : 1 * GiB;
}

void reset() {
    xmem_reset_for_testing();  // also resets xmem_windows
}

void test_classification() {
    xw::WindowKind kind{};
    CHECK(xw::classify(kWindowType, kCpuProtect, 16 * GiB, &kind) && kind == xw::WindowKind::Cpu);
    CHECK(xw::classify(kWindowType, kGpuProtect, 16 * GiB, &kind) && kind == xw::WindowKind::Gpu);
    CHECK(!xw::classify(kWindowType | 0x1000u, kCpuProtect, 16 * GiB, &kind));  // committed
    CHECK(!xw::classify(0x20002000u, kCpuProtect, 16 * GiB, &kind));            // no MEM_PHYSICAL bit
    CHECK(!xw::classify(kWindowType, kCpuProtect, 256 * MiB, &kind));           // a heap, not a window
}

void test_windows_alias_pairs_and_listeners() {
    reset();
    xw::set_policy(xw::PlacementPolicy::Arena);
    std::vector<xw::AliasPair> early, late;
    const uint64_t early_id = xw::add_alias_listener([&](const xw::AliasPair& p) { early.push_back(p); });
    const uint64_t S = window_size();
    const uint64_t reserved0 = arena().reserved_bytes();
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);
    CHECK(arena().reserved_bytes() == reserved0 + 2 * S);  // Arena policy: both in the pool
    const auto pairs = xw::alias_pairs();
    CHECK(pairs.size() == 1 && pairs[0].cpu_base == va_of(cpu) && pairs[0].gpu_base == va_of(gpu) &&
          pairs[0].size == S);
    CHECK(early.size() == 1 && early[0].gpu_base == va_of(gpu));
    // A listener subscribing later sees the existing pair at once.
    const uint64_t late_id = xw::add_alias_listener([&](const xw::AliasPair& p) { late.push_back(p); });
    CHECK(late.size() == 1 && late[0].cpu_base == va_of(cpu));
    // A second GPU window of the same size has no CPU partner left: no new pair.
    void* gpu2 = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    CHECK(gpu2 != nullptr && xw::alias_pairs().size() == 1 && early.size() == 1);
    const xw::Accounting a = xw::accounting();
    CHECK(a.cpu_windows == 1 && a.gpu_windows == 2 && a.alias_pairs == 1 && a.cpu_window_reserved == S &&
          a.gpu_window_reserved == 2 * S && a.phantom_reserved == 0);
    // Releasing a window drops its pair.
    CHECK(xmem_virtual_free(gpu));
    CHECK(xw::alias_pairs().empty());
    CHECK(xmem_virtual_free(gpu2) && xmem_virtual_free(cpu));
    CHECK(arena().reserved_bytes() == reserved0);
    xw::remove_alias_listener(early_id);
    xw::remove_alias_listener(late_id);
    reset();
}

void test_phantom_gpu_window() {
    reset();
    xw::set_policy(xw::PlacementPolicy::PhantomGpuWindows);
    const uint64_t S = window_size();
    const uint64_t reserved0 = arena().reserved_bytes();
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);
    const uint64_t gpu_va = va_of(gpu);
    CHECK(gpu_va == xw::kPhantomBase && xw::is_phantom(gpu_va, S) && !xw::is_phantom(va_of(cpu)));
    CHECK(arena().reserved_bytes() == reserved0 + S);  // only the CPU window takes pool space
    // VirtualQuery reports the phantom window as a no-access reservation.
    win32::MemoryBasicInformation mbi{};
    CHECK(win32::VirtualQuery(gpu_va + 5 * k64K + 12, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == win32::MEM_RESERVE && mbi.allocation_base == gpu_va && mbi.protect == win32::PAGE_NOACCESS);
    // The runtime seam never translates a phantom address.
    CHECK(arena().host_ptr(gpu_va, 1) == nullptr);
    CHECK(xw::alias_pairs().size() == 1 && xw::accounting().phantom_reserved == S);
    CHECK(xmem_virtual_free(gpu) && !xw::is_phantom(gpu_va));
    CHECK(xmem_virtual_free(cpu));
    CHECK(arena().reserved_bytes() == reserved0);
    reset();
}

// The streaming pattern: a pool of pages, mapped once into a pool view, then mapped page by page
// into the CPU window (scatter) and the GPU window; one copy of the bytes, commits only for
// mapped CPU pages.
void test_pool_pages_in_windows() {
    reset();
    xw::set_policy(xw::PlacementPolicy::PhantomGpuWindows);
    const uint64_t S = window_size();
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);
    const uint64_t C = va_of(cpu), G = va_of(gpu);

    size_t count = 4;
    uint64_t pfn[4]{};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 4);
    // Pool view (a CPU-accessible physical reservation smaller than a window).
    void* view = pg6_xbox_XMemVirtualAlloc(nullptr, 4 * k64K, kWindowType, 0x23u, 0x2004u);
    CHECK(view != nullptr);
    CHECK(pg6_xbox_XMemMapPhysicalPages(view, 4, pfn) == view);
    auto* v = static_cast<uint8_t*>(view);
    v[0] = 0xA1;            // page 0
    v[2 * k64K + 7] = 0xC3;  // page 2

    // Map pool pages 2 and 0 at window pages 1000 and 3 of the CPU window: the bytes move there.
    const uint64_t committed0 = arena().committed_bytes();
    const uint64_t cpu_vas[2] = {C + 1000 * k64K, C + 3 * k64K};
    const uint64_t pages[2] = {pfn[2], pfn[0]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(cpu_vas, 2, pages) == 1);
    CHECK(arena().committed_bytes() == committed0 + 2 * k64K);  // only the mapped pages
    const auto* w1000 = static_cast<const uint8_t*>(arena().translate(C + 1000 * k64K));
    const auto* w3 = static_cast<const uint8_t*>(arena().translate(C + 3 * k64K));
    CHECK(w1000[7] == 0xC3 && w3[0] == 0xA1);
    CHECK(xw::accounting().cpu_window_mapped == 2 * k64K);
    // The same pages in the phantom GPU window: no bytes move, nothing is committed.
    const uint64_t gpu_vas[2] = {G + 1000 * k64K, G + 3 * k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(gpu_vas, 2, pages) == 1);
    CHECK(arena().committed_bytes() == committed0 + 2 * k64K);
    CHECK(w1000[7] == 0xC3);
    // The CPU writes through the window; unmapping the window page saves the bytes, a later
    // mapping (here back into the window at another index) shows them.
    const_cast<uint8_t*>(w3)[1] = 0x5A;
    const uint64_t unmap_vas[1] = {C + 3 * k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(unmap_vas, 1, nullptr) == 1);
    CHECK(arena().query(C + 3 * k64K).state == MemState::Reserve);  // the window page is decommitted
    CHECK(arena().query(C + 1000 * k64K).state == MemState::Commit);
    const uint64_t again_vas[1] = {C + 7 * k64K};
    const uint64_t again_pages[1] = {pfn[0]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(again_vas, 1, again_pages) == 1);
    const auto* w7 = static_cast<const uint8_t*>(arena().translate(C + 7 * k64K));
    CHECK(w7[0] == 0xA1 && w7[1] == 0x5A);
    // A pfn of 0 unmaps that slot only.
    const uint64_t mixed_vas[2] = {C + 7 * k64K, C + 1000 * k64K};
    const uint64_t mixed_pages[2] = {0, pfn[2]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(mixed_vas, 2, mixed_pages) == 1);
    CHECK(w1000[7] == 0xC3);
    // Unknown frame numbers fail before anything changes.
    const uint64_t bad[1] = {0xDEAD};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(again_vas, 1, bad) == 0);
    // Addresses outside any reservation fail.
    const uint64_t stray[1] = {0x1234'0000};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(stray, 1, again_pages) == 0);

    Pg6XMemWorkingSetStats ws{};
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&ws) == gdk::S_OK_HR);
    CHECK(ws.live_physical_pages == 4);
    CHECK(xmem_virtual_free(gpu) && xmem_virtual_free(cpu) && xmem_virtual_free(view));
    CHECK(pg6_xbox_XMemFreePhysicalPages(4, pfn) == 1);
    reset();
}

void test_gpu_page_table() {
    reset();
    xw::set_policy(xw::PlacementPolicy::PhantomGpuWindows);
    const uint64_t S = window_size();
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    const uint64_t G = va_of(gpu);
    // The title's update shape: per range a GPU-window address and {kind, pool page, count}.
    std::vector<xw::PageMappingRange> ranges(2);
    ranges[0].gpu_va = G + 10 * k64K;
    ranges[0].entries = {{1, 5, 1}, {1, 9, 1}, {2, 0, 2}, {7, 0, 1}};
    ranges[1].gpu_va = 0x1000;  // not a GPU window
    ranges[1].entries = {{1, 1, 1}};
    const auto r = xw::apply_gpu_page_mappings(ranges, 0, 64);
    CHECK(r.mapped_pages == 2 && r.unmapped_pages == 2 && r.skipped_entries == 1 && r.outside_window == 1);
    CHECK(xw::gpu_page_pool_index(G + 10 * k64K + 100) == 5 && xw::gpu_page_pool_index(G + 11 * k64K) == 9);
    CHECK(xw::gpu_page_pool_index(G + 12 * k64K) == -1);
    CHECK(xw::accounting().gpu_window_mapped == 2 * k64K);
    std::vector<xw::PageMappingRange> unmap(1);
    unmap[0].gpu_va = G + 10 * k64K;
    unmap[0].entries = {{2, 0, 1}};
    xw::apply_gpu_page_mappings(unmap, 0, 64);
    CHECK(xw::gpu_page_pool_index(G + 10 * k64K) == -1 && xw::accounting().gpu_window_mapped == k64K);
    // Pool page beyond the pool is rejected.
    std::vector<xw::PageMappingRange> beyond(1);
    beyond[0].gpu_va = G;
    beyond[0].entries = {{1, 64, 1}};
    CHECK(xw::apply_gpu_page_mappings(beyond, 0, 64).outside_window == 1);
    CHECK(xmem_virtual_free(gpu) && xmem_virtual_free(cpu));
    CHECK(xw::accounting().gpu_window_mapped == 0);
    reset();
}

// O33: the four page-mapping kinds. 0 maps consecutive pool pages, 1 repeats one pool page at
// every destination page, 2 unmaps, 3 leaves the pages alone; every kind advances the destination.
void test_gpu_page_mapping_kinds() {
    reset();
    xw::set_policy(xw::PlacementPolicy::PhantomGpuWindows);
    const uint64_t S = window_size();
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    const uint64_t G = va_of(gpu);
    auto page = [&](uint64_t n) { return xw::gpu_page_pool_index(G + n * k64K); };

    // Kind 0: pool pages 10, 11, 12 at GPU pages 0..2.
    std::vector<xw::PageMappingRange> ranges(1);
    ranges[0].gpu_va = G;
    ranges[0].entries = {{0, 10, 3}};
    auto r = xw::apply_gpu_page_mappings(ranges, 0, 64);
    CHECK(r.mapped_pages == 3 && r.kind_entries[0] == 1 && r.skipped_entries == 0);
    CHECK(page(0) == 10 && page(1) == 11 && page(2) == 12 && page(3) == -1);

    // Kind 1: pool page 7 at every one of GPU pages 3..6.
    ranges[0].gpu_va = G + 3 * k64K;
    ranges[0].entries = {{1, 7, 4}};
    r = xw::apply_gpu_page_mappings(ranges, 0, 64);
    CHECK(r.mapped_pages == 4 && r.kind_entries[1] == 1 && r.repeated_single_runs == 1);
    CHECK(page(3) == 7 && page(4) == 7 && page(5) == 7 && page(6) == 7 && page(7) == -1);

    // Kind 3 then kind 2: keep pages 0..1, unmap pages 2..3, keep 4, then kind 0 at page 5.
    ranges[0].gpu_va = G;
    ranges[0].entries = {{3, 99, 2}, {2, 0, 2}, {3, 0, 1}, {0, 20, 1}};
    r = xw::apply_gpu_page_mappings(ranges, 0, 64);
    CHECK(r.kept_pages == 3 && r.unmapped_pages == 2 && r.mapped_pages == 1 && r.outside_window == 0);
    CHECK(r.kind_entries[0] == 1 && r.kind_entries[2] == 1 && r.kind_entries[3] == 2);
    CHECK(page(0) == 10 && page(1) == 11 && page(2) == -1 && page(3) == -1 && page(4) == 7 && page(5) == 20);
    CHECK(page(6) == 7);

    // Pool bounds: kind 0 runs past the pool on its last page only; kind 1 checks its one page.
    ranges[0].entries = {{0, 62, 3}, {1, 64, 2}};
    r = xw::apply_gpu_page_mappings(ranges, 0, 64);
    CHECK(r.mapped_pages == 2 && r.outside_window == 3);
    CHECK(page(0) == 62 && page(1) == 63 && page(2) == -1 && page(3) == -1);

    // Unknown kinds are skipped and counted; they do not advance the destination.
    ranges[0].entries = {{4, 0, 5}, {0, 30, 1}};
    r = xw::apply_gpu_page_mappings(ranges, 0, 64);
    CHECK(r.skipped_entries == 1 && r.mapped_pages == 1 && page(0) == 30);

    const auto a = xw::accounting();
    CHECK(a.gpu_mapping_kind_entries[0] == 4 && a.gpu_mapping_kind_entries[1] == 2);
    CHECK(a.gpu_mapping_kind_entries[2] == 1 && a.gpu_mapping_kind_entries[3] == 2);
    CHECK(a.gpu_mapping_repeated_single_runs == 2 && a.gpu_mapping_skipped_entries == 1);
    CHECK(xmem_virtual_free(gpu) && xmem_virtual_free(cpu));
    reset();
    CHECK(xw::accounting().gpu_mapping_kind_entries[1] == 0);
}

// O30: physical page frame numbers count 4 KiB frames. The title's streaming code keeps
// pfn >> 4 per 64 KiB pool page and maps window slots with (pfn >> 4) << 4, one scatter entry per
// 64 KiB slot; the same window pages reach the GPU window through queue slot 31 by pool page
// index. Synthetic sequence in that shape.
void test_title_shaped_streaming() {
    reset();
    xw::set_policy(xw::PlacementPolicy::PhantomGpuWindows);
    const uint64_t S = window_size();
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);
    const uint64_t C = va_of(cpu), G = va_of(gpu);

    constexpr size_t kPool = 64;
    size_t count = kPool;
    uint64_t pfn[kPool]{};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == kPool);
    for (size_t i = 0; i < kPool; ++i) {
        CHECK(pfn[i] % 16 == 0);                          // a 64 KiB page is 16 frames
        CHECK(i == 0 || pfn[i] == pfn[i - 1] + 16);
    }
    void* view = pg6_xbox_XMemVirtualAlloc(nullptr, kPool * k64K, kWindowType, 0x23u, 0x2004u);
    CHECK(view != nullptr && pg6_xbox_XMemMapPhysicalPages(view, kPool, pfn) == view);
    auto* v = static_cast<uint8_t*>(view);
    for (size_t i = 0; i < kPool; ++i) {
        std::memset(v + i * k64K, static_cast<int>(0x80 + i), k64K);
    }

    // The title's packed table and scatter arrays: pool pages 8..39 at window slots 0..31.
    uint32_t packed[kPool];
    for (size_t i = 0; i < kPool; ++i) {
        packed[i] = static_cast<uint32_t>(pfn[i] >> 4);
    }
    constexpr size_t kFirst = 8, kSlots = 32;
    uint64_t vas[kSlots], pages[kSlots];
    for (size_t j = 0; j < kSlots; ++j) {
        vas[j] = C + j * k64K;
        pages[j] = static_cast<uint64_t>(packed[kFirst + j]) << 4;
    }
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(vas, kSlots, pages) == 1);
    for (size_t j = 0; j < kSlots; ++j) {  // every slot shows its own page, none repeats
        const auto* w = static_cast<const uint8_t*>(arena().translate(C + j * k64K));
        CHECK(w[0] == 0x80 + kFirst + j && w[k64K - 1] == 0x80 + kFirst + j);
    }
    // The same window pages in the GPU window (queue slot 31: pool page indices) agree.
    std::vector<xw::PageMappingRange> ranges(1);
    ranges[0].gpu_va = G;
    for (size_t j = 0; j < kSlots; ++j) {
        ranges[0].entries.push_back({1, static_cast<uint32_t>(kFirst + j), 1});
    }
    CHECK(xw::apply_gpu_page_mappings(ranges, va_of(view), kPool).mapped_pages == kSlots);
    for (size_t j = 0; j < kSlots; ++j) {
        const int64_t index = xw::gpu_page_pool_index(G + j * k64K);
        CHECK(index == static_cast<int64_t>(kFirst + j));
        const auto* w = static_cast<const uint8_t*>(arena().translate(C + j * k64K));
        CHECK(w[5] == 0x80 + index);
    }
    // Unmap four slots (null array), then remap one of their pages while it is still mapped at
    // another slot of the window.
    static_cast<uint8_t*>(arena().translate(C + 4 * k64K))[9] = 0x3C;  // written through the window
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(vas + 4, 4, nullptr) == 1);
    CHECK(arena().query(C + 4 * k64K).state == MemState::Reserve);
    // The unmapped pages' bytes went back to their pool-view slots (no store copies).
    CHECK(v[(kFirst + 4) * k64K + 9] == 0x3C && v[(kFirst + 4) * k64K + 10] == 0x80 + kFirst + 4);
    const uint64_t again_va[1] = {C + 100 * k64K};
    const uint64_t again_page[1] = {static_cast<uint64_t>(packed[kFirst + 1]) << 4};  // still at slot 1
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(again_va, 1, again_page) == 1);
    CHECK(static_cast<const uint8_t*>(arena().translate(C + 100 * k64K))[3] == 0x80 + kFirst + 1);
    // A frame number inside a page (not its first frame) is not a page.
    const uint64_t inside[1] = {pfn[3] + 1};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(again_va, 1, inside) == 0);

    // Other page sizes take their size in frames: 4 KiB pages 1, 2 MiB pages 512.
    size_t n4 = 2, n2m = 2;
    uint64_t p4[2]{}, p2m[2]{};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(kXMemFlagPage4K, &n4, p4) == 1 && p4[1] == p4[0] + 1);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(kXMemFlagPage2M, &n2m, p2m) == 1);
    CHECK(p2m[0] % 512 == 0 && p2m[1] == p2m[0] + 512);
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, p4) == 1 && pg6_xbox_XMemFreePhysicalPages(2, p2m) == 1);

    CHECK(xmem_virtual_free(gpu) && xmem_virtual_free(cpu) && xmem_virtual_free(view));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn) == 1);
    reset();
}

// Exhaustion fails cleanly: the planner reports the first reservation that does not fit, and a
// window bigger than the whole arena is refused by XMemVirtualAlloc without side effects.
void test_exhaustion() {
    reset();
    const xw::PlannedReservation seq[] = {{3 * MiB, 0x1000u | 0x2000u, kCpuProtect}, {2 * MiB, 0x3000u, kCpuProtect}};
    const auto fit = xw::plan_fit(seq, 4 * MiB, 0, xw::PlacementPolicy::Arena);
    CHECK(!fit.fits && fit.first_failure == 1 && fit.identity_bytes == 3 * MiB);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuWindows);
    const uint64_t reserved0 = arena().reserved_bytes();
    const uint64_t too_big = arena().space_size() + 64 * GiB;
    CHECK(pg6_xbox_XMemVirtualAlloc(nullptr, too_big, kWindowType, 0x21u, kCpuProtect) == nullptr);
    CHECK(win32::GetLastError() == win32::ERROR_NOT_ENOUGH_MEMORY);
    CHECK(arena().reserved_bytes() == reserved0 && xw::windows().empty());
    // The GPU window of that size still has a (phantom) place.
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, too_big, kWindowType, 0x3u, kGpuProtect);
    CHECK(gpu != nullptr && xw::alias_pairs().empty());
    CHECK(xmem_virtual_free(gpu));
    reset();
}

// Replays the title's reservation sequence (sizes and flags from the executable, xmem_windows.h)
// against the browser's 12 GiB identity pool.
void test_browser_budget_replay() {
    const uint64_t pool = 12 * GiB;
    const uint64_t image = 0xB06D000;  // image mapping at 5 GiB (0xB06'D000 bytes)
    // Series X profile: windows of 16 GiB, 3.88 GiB pool view, fixed committed budgets.
    const xw::PlannedReservation series_x[] = {
        {16 * GiB, kWindowType, kCpuProtect},             // CPU window
        {16 * GiB, kWindowType, kGpuProtect},             // GPU window
        {0xF890'0000ull, kWindowType, 0x2004u},           // page pool view (mapped, committed)
        {0x4050'0000ull + (96 + 100 + 80 + 16 + 16 + 8 + 1) * MiB, 0x3000u, kCpuProtect},  // heap budgets
        {0xDC0'0000ull, kWindowType, kCpuProtect},        // physical-page heap
    };
    // Arena policy: the CPU window alone exceeds the pool.
    auto a = xw::plan_fit(series_x, pool, image, xw::PlacementPolicy::Arena);
    CHECK(!a.fits && a.first_failure == 0);
    // Phantom GPU windows: the GPU window costs nothing, the CPU window still does not fit.
    auto p = xw::plan_fit(series_x, pool, image, xw::PlacementPolicy::PhantomGpuWindows);
    CHECK(!p.fits && p.first_failure == 0 && p.phantom_bytes == 16 * GiB);
    // Everything except the CPU window fits with room to spare (5.4 GiB of 12).
    std::vector<xw::PlannedReservation> without_cpu(std::begin(series_x) + 1, std::end(series_x));
    auto w = xw::plan_fit(without_cpu, pool, image, xw::PlacementPolicy::PhantomGpuWindows);
    CHECK(w.fits && w.identity_bytes < 6 * GiB);
    // Even the largest possible pool (16 GiB linear memory, 1 GiB runtime) cannot hold the CPU window
    // next to the image.
    auto big = xw::plan_fit(series_x, 15 * GiB, image, xw::PlacementPolicy::PhantomGpuWindows);
    CHECK(!big.fits && big.first_failure == 0);
    // The other console profile is larger still (24 GiB windows, 6.09 GiB pool).
    const xw::PlannedReservation other[] = {
        {24 * GiB, kWindowType, kCpuProtect},
        {24 * GiB, kWindowType, kGpuProtect},
        {0x1'85C0'0000ull, kWindowType, 0x2004u},
    };
    auto o = xw::plan_fit(other, pool, image, xw::PlacementPolicy::PhantomGpuWindows);
    CHECK(!o.fits && o.phantom_bytes == 24 * GiB);
}

// On a native 64 GiB arena the real sequence is reserved as is (both policies).
void test_native_full_size_sequence() {
    if (arena().space_size() < 40 * GiB) {
        return;  // wasm test arena (4 GiB): covered by the planner
    }
    for (auto policy : {xw::PlacementPolicy::Arena, xw::PlacementPolicy::PhantomGpuWindows}) {
        reset();
        xw::set_policy(policy);
        void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
        void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x3u, kGpuProtect);
        CHECK(cpu != nullptr && gpu != nullptr && xw::alias_pairs().size() == 1);
        CHECK(xw::is_phantom(va_of(gpu)) == (policy == xw::PlacementPolicy::PhantomGpuWindows));
        CHECK(xmem_virtual_free(cpu) && xmem_virtual_free(gpu));
    }
    reset();
}

// O36: a physical page mapped at several addresses is ONE page (native shared views): a write
// through any address is seen through the others, at once, and unmapping one address leaves the
// others showing the page. Native process arena only (the browser aliases through the window
// table, test_guest_window).
void test_native_shared_page_aliases() {
    if (!arena().has_shared_zone()) {
        return;
    }
    reset();
    xw::set_policy(xw::PlacementPolicy::Arena);
    void* res = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * k64K, kWindowType, 0x23u, kCpuProtect);
    void* other = pg6_xbox_XMemVirtualAlloc(nullptr, 8 * k64K, kWindowType, 0x23u, kCpuProtect);
    CHECK(res != nullptr && other != nullptr && arena().is_shared(va_of(res)) && arena().is_shared(va_of(other)));
    size_t count = 2;
    uint64_t pfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 2);
    const uint64_t R = va_of(res), O = va_of(other);
    // One page at three addresses: slots 0 and 5 of one reservation, slot 2 of another.
    const uint64_t at[] = {R, R + 5 * k64K, O + 2 * k64K};
    const uint64_t same[] = {pfn[0], pfn[0], pfn[0]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at, 3, same) == 1);
    auto* a = arena().translate(R);
    auto* b = arena().translate(R + 5 * k64K);
    auto* c = arena().translate(O + 2 * k64K);
    a[100] = 0x11;
    CHECK(b[100] == 0x11 && c[100] == 0x11);
    c[k64K - 1] = 0x22;
    CHECK(a[k64K - 1] == 0x22 && b[k64K - 1] == 0x22);
    // Unmapping one address: the others keep the page; the address is reserved again.
    const uint64_t first[] = {R};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(first, 1, nullptr) == 1);
    CHECK(arena().query(R).state == MemState::Reserve);
    b[7] = 0x33;
    CHECK(c[7] == 0x33 && c[100] == 0x11);
    // Mapping it back: still the same page.
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(first, 1, &pfn[0]) == 1);
    CHECK(a[7] == 0x33 && a[100] == 0x11);
    // The last 64 KiB of a larger unmapped stretch (slots 1..4 are one piece after the maps above).
    const uint64_t tail[] = {R + 4 * k64K, O + 3 * k64K};
    const uint64_t second[] = {pfn[1], pfn[1]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(tail, 2, second) == 1);
    arena().translate(R + 4 * k64K)[1] = 0x44;
    CHECK(arena().translate(O + 3 * k64K)[1] == 0x44);
    // Another page at an address replaces the view; the first page is unchanged elsewhere.
    const uint64_t replace[] = {R + 5 * k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(replace, 1, &pfn[1]) == 1);
    CHECK(b[1] == 0x44 && a[100] == 0x11);
    CHECK(xmem_virtual_free(res) && xmem_virtual_free(other));
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, pfn) == 1);
    reset();
}

// O36 (texture sync): take_written_view_pages is the non-destructive form for callers that only
// skip work while nothing was written (a known-zero or already-hashed texture). Over view-backed
// memory it matches take_written_pages (a first take reports everything, then only writes, one
// reader never hides a write from another); over a range not wholly covered by views it answers
// false so the caller keeps its full read.
void test_view_only_write_tracking() {
    if (!arena().has_shared_zone()) {
        return;
    }
#if defined(_WIN32)
    reset();
    xw::set_policy(xw::PlacementPolicy::Arena);
    void* res = pg6_xbox_XMemVirtualAlloc(nullptr, 4 * k64K, kWindowType, 0x23u, kCpuProtect);
    CHECK(res != nullptr);
    size_t count = 1;
    uint64_t pfn[1] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 1);
    const uint64_t R = va_of(res);
    const uint64_t at[] = {R};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at, 1, pfn) == 1);
    uint8_t* a = arena().translate(R);
    std::vector<uint64_t> pages;
    WriteCursor cur;
    WriteCursor other;
    // The first take reports the new mapping (or answers false when the commit log is behind; it
    // then brings the cursor up to date), then nothing until a write.
    take_written_view_pages(a, k64K, &cur, &pages);
    pages.clear();
    CHECK(take_written_view_pages(a, k64K, &cur, &pages));
    CHECK(pages.empty() || pages.size() == k64K / kWrittenPageSize);
    pages.clear();
    CHECK(take_written_view_pages(a, k64K, &cur, &pages) && pages.empty());
    a[40] = 0x7;
    CHECK(take_written_view_pages(a, k64K, &cur, &pages) && pages.size() == k64K / kWrittenPageSize);
    pages.clear();
    CHECK(take_written_view_pages(a, k64K, &cur, &pages) && pages.empty());
    // A second reader at its own position still sees that write (stamps are per cursor).
    take_written_view_pages(a, k64K, &other, &pages);
    pages.clear();
    CHECK(take_written_view_pages(a, k64K, &other, &pages));
    // A range reaching past the view (an unmapped neighbour slot) is refused, never guessed.
    pages.clear();
    CHECK(!take_written_view_pages(a, 2 * k64K, &cur, &pages));
    CHECK(xmem_virtual_free(res));
    CHECK(pg6_xbox_XMemFreePhysicalPages(1, pfn) == 1);
    reset();
#endif
}

// R40: shared page views carry no MEM_WRITE_WATCH; take_written_pages tracks them by write
// protection instead. A page with one address reports its written 4 KiB pages; a second address
// keeps the contents, both addresses stay one memory, and a write through either is reported to a
// caller watching the other. Overlapping callers each see a write; each write interval costs one
// fault per page, and nothing is reported (or faults) while nothing is written.
void test_native_shared_view_write_tracking() {
    if (!arena().has_shared_zone()) {
        return;
    }
#if defined(_WIN32)
    reset();
    xw::set_policy(xw::PlacementPolicy::Arena);
    void* res = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * k64K, kWindowType, 0x23u, kCpuProtect);
    void* other = pg6_xbox_XMemVirtualAlloc(nullptr, 8 * k64K, kWindowType, 0x23u, kCpuProtect);
    CHECK(res != nullptr && other != nullptr && arena().is_shared(va_of(res)) && arena().is_shared(va_of(other)));
    size_t count = 2;
    uint64_t pfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 2);
    const uint64_t R = va_of(res), O = va_of(other);
    const uint64_t at[] = {R, R + k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at, 2, pfn) == 1);
    uint8_t* a = arena().translate(R);
    std::vector<uint64_t> pages;
    WriteCursor cur;
    auto take = [&](WriteCursor& c, const uint8_t* p, uint64_t len) {
        pages.clear();
        return take_written_pages(p, len, &c, &pages);
    };
    // Single address: the first call reports the new mapping, then only what is written.
    CHECK(take(cur, a, 2 * k64K));
    CHECK(pages.size() == 2 * k64K / kWrittenPageSize);
    CHECK(take(cur, a, 2 * k64K) && pages.empty());
    const uint64_t faults0 = shared_view_write_faults();
    a[3 * kWrittenPageSize + 5] = 0x11;
    a[3 * kWrittenPageSize + 6] = 0x12;  // (same interval: no second fault)
    CHECK(shared_view_write_faults() == faults0 + 1);
    CHECK(take(cur, a, 2 * k64K));
    // A write is reported per view (a 64 KiB page): its 16 4 KiB pages, none of the other view's.
    CHECK(pages.size() == k64K / kWrittenPageSize && pages.front() == 0 && pages.back() == k64K - kWrittenPageSize);
    CHECK(take(cur, a, 2 * k64K) && pages.empty());
    CHECK(shared_view_write_faults() == faults0 + 1);
    a[k64K + 9] = 0x13;  // the second page only
    CHECK(take(cur, a, 2 * k64K) && pages.size() == k64K / kWrittenPageSize && pages.front() == k64K);
    // A second address of the first page: contents kept, one memory, writes through either seen.
    const uint64_t alias[] = {O + 2 * k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(alias, 1, &pfn[0]) == 1);
    uint8_t* c = arena().translate(O + 2 * k64K);
    CHECK(c[3 * kWrittenPageSize + 5] == 0x11 && c[3 * kWrittenPageSize + 6] == 0x12);
    CHECK(take(cur, a, 2 * k64K) && !pages.empty());  // (a new mapping counts as written)
    CHECK(take(cur, a, 2 * k64K) && pages.empty());
    c[100] = 0x21;  // through the alias: reported for the first address
    CHECK(a[100] == 0x21);
    CHECK(take(cur, a, 2 * k64K) && pages.size() == k64K / kWrittenPageSize && pages.front() == 0);
    a[200] = 0x22;
    CHECK(c[200] == 0x22);
    // Two callers whose ranges overlap (one through the alias): both see the next write once.
    WriteCursor cur2;
    CHECK(take(cur2, c, k64K));
    CHECK(take(cur2, c, k64K) && pages.empty());
    CHECK(take(cur, a, k64K) && !pages.empty());  // a[200]
    a[300] = 0x23;
    CHECK(take(cur, a, k64K) && pages.size() == k64K / kWrittenPageSize);
    CHECK(take(cur2, c, k64K) && pages.size() == k64K / kWrittenPageSize);
    CHECK(take(cur, a, k64K) && pages.empty());
    CHECK(take(cur2, c, k64K) && pages.empty());
    // Host writers (memcpy into guest memory) are caught the same way.
    const uint32_t v = 0x31;
    CHECK(arena().write(R + k64K + 0x40, &v, sizeof(v)));
    CHECK(take(cur, a, 2 * k64K) && pages.size() == k64K / kWrittenPageSize && pages.front() == k64K);
    // Kernel writers (ReadFile into a guest buffer) cannot fault into the tracker: an armed view
    // makes them fail, so they write inside a HostWriteScope, which keeps the page writable and
    // reported written, and stamps it written again when it ends.
    {
        const std::string path_str = pg6_test::scratch_path("test_xmem_windows_r40.tmp");
        const char* path = path_str.c_str();
        if (std::FILE* f = std::fopen(path, "wb")) {
            const std::vector<uint8_t> fill(64, 0x5a);
            std::fwrite(fill.data(), 1, fill.size(), f);
            std::fclose(f);
        }
        std::FILE* f = std::fopen(path, "rb");
        CHECK(f != nullptr);
        if (f != nullptr) {
            std::setvbuf(f, nullptr, _IONBF, 0);  // (fread straight from the kernel into the buffer)
            CHECK(take(cur, a, 2 * k64K) && pages.empty());  // (armed)
            CHECK(std::fread(a + 0x80, 1, 64, f) == 0);
            std::clearerr(f);
            {
                const HostWriteScope host_write(a + 0x80, 64);
                CHECK(take(cur, a, 2 * k64K) && pages.size() == k64K / kWrittenPageSize && pages.front() == 0);
                CHECK(std::fseek(f, 0, SEEK_SET) == 0);
                CHECK(std::fread(a + 0x80, 1, 64, f) == 64);
            }
            std::fclose(f);
            CHECK(a[0x80] == 0x5a && a[0x80 + 63] == 0x5a && c[0x80] == 0x5a);
            CHECK(take(cur, a, 2 * k64K) && pages.size() == k64K / kWrittenPageSize && pages.front() == 0);
            CHECK(take(cur, a, 2 * k64K) && pages.empty());
        }
        std::remove(path);
    }
    // The same through the guest CRT entry points: pg6_crt_fread into an armed page succeeds, and a
    // guest stdio buffer on an armed page (pg6_crt_setvbuf) is never handed to the kernel.
    {
        const std::string path_str = pg6_test::scratch_path("test_xmem_windows_r40b.tmp");
        const char* path = path_str.c_str();
        if (std::FILE* f = std::fopen(path, "wb")) {
            const std::vector<uint8_t> fill(8192, 0x6b);
            std::fwrite(fill.data(), 1, fill.size(), f);
            std::fclose(f);
        }
        std::FILE* f = std::fopen(path, "rb");
        CHECK(f != nullptr);
        if (f != nullptr) {
            CHECK(take(cur, a, 2 * k64K));  // (arms the views)
            CHECK(pg6_crt_setvbuf(f, reinterpret_cast<char*>(a + 0x2000), 0 /*_IOFBF*/, 4096) == 0);
            uint8_t host[16] = {};
            CHECK(pg6_crt_fread(host, 1, sizeof(host), f) == sizeof(host) && host[0] == 0x6b);
            CHECK(pg6_crt_fread(a + 0x100, 1, 64, f) == 64);
            CHECK(a[0x100] == 0x6b && a[0x100 + 63] == 0x6b);
            std::fclose(f);
        }
        std::remove(path);
    }
    // Unmapping the alias leaves the first address tracked; remapping a slot counts as written.
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(alias, 1, nullptr) == 1);
    a[400] = 0x24;
    CHECK(take(cur, a, 2 * k64K) && !pages.empty() && pages.front() == 0);
    const uint64_t swap[] = {R};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(swap, 1, &pfn[1]) == 1);
    CHECK(a[k64K + 9] == 0x13 && a[0x40] == 0x31);
    CHECK(take(cur, a, 2 * k64K) && pages.size() == 2 * k64K / kWrittenPageSize);
    CHECK(take(cur, a, 2 * k64K) && pages.empty());
    // A guest protection change leaves the page untracked: always reported, never faulting.
    PageProtect old{};
    CHECK(arena().protect(R + k64K, k64K, PageProtect::ReadOnly, &old));
    CHECK(arena().protect(R + k64K, k64K, PageProtect::ReadWrite, &old));
    const uint64_t faults1 = shared_view_write_faults();
    a[k64K + 1] = 0x25;
    CHECK(shared_view_write_faults() == faults1);
    CHECK(take(cur, a, 2 * k64K) && pages.size() == 2 * k64K / kWrittenPageSize);
    CHECK(xmem_virtual_free(res) && xmem_virtual_free(other));
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, pfn) == 1);
    reset();
#endif
}

// #663: shared-view takes are answered from what changed (the disarm log, the unarmed views and the
// coalesced view runs) instead of a walk over every view. Writes between two flushes are seen by the
// flush cursor and by an independent reader, exactly per written view; a range reaching into an
// unmapped slot still reports that slot; a cursor older than the log ring (falls back to the walk)
// still sees every write.
void test_shared_view_dirty_log() {
    if (!arena().has_shared_zone()) {
        return;
    }
#if defined(_WIN32)
    reset();
    xw::set_policy(xw::PlacementPolicy::Arena);
    void* res = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * k64K, kWindowType, 0x23u, kCpuProtect);
    CHECK(res != nullptr && arena().is_shared(va_of(res)));
    size_t count = 6;
    uint64_t pfn[6] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 6);
    const uint64_t R = va_of(res);
    // Slots 0..3 and 6..7 mapped (one page each); 4..5 stay unmapped.
    const uint64_t at[] = {R, R + k64K, R + 2 * k64K, R + 3 * k64K, R + 6 * k64K, R + 7 * k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at, 6, pfn) == 1);
    uint8_t* a = arena().translate(R);
    const uintptr_t base = reinterpret_cast<uintptr_t>(a);
    const std::vector<std::pair<uintptr_t, uintptr_t>> ranges{{base, base + 4 * k64K},
                                                              {base + 6 * k64K, base + 8 * k64K}};
    std::vector<uintptr_t> taken;
    std::vector<uint8_t> ok;
    WriteCursor flush;
    WriteCursor old;
    auto take_flush = [&]() {
        taken.clear();
        take_written_pages_ranges(ranges, &flush, &taken, &ok);
        std::sort(taken.begin(), taken.end());
        return ok == std::vector<uint8_t>{1, 1};
    };
    auto slot_pages = [&](std::initializer_list<int> slots) {
        std::vector<uintptr_t> out;
        for (int s : slots) {
            for (uint64_t off = 0; off < k64K; off += kWrittenPageSize) {
                out.push_back(base + static_cast<uintptr_t>(s) * k64K + off);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    // Prime (the mappings count as written), then nothing while nothing is written.
    take_flush();
    std::vector<uint64_t> pages;
    take_written_pages(a, 8 * k64K, &old, &pages);
    CHECK(take_flush() && taken.empty());
    CHECK(take_flush() && taken.empty());
    // Writes between flushes: each flush sees exactly the views written since the previous one.
    const int order[] = {1, 6, 3, 0, 7, 2, 1, 1};
    for (int s : order) {
        a[static_cast<uint64_t>(s) * k64K + 77] = static_cast<uint8_t>(s + 1);
        CHECK(take_flush() && taken == slot_pages({s}));
    }
    a[2 * k64K + 5] = 1;
    a[7 * k64K + 5] = 1;
    CHECK(take_flush() && taken == slot_pages({2, 7}));
    CHECK(take_flush() && taken.empty());
    // An independent reader over the whole range (unmapped slots included) sees every write since
    // its own previous take, plus the unmapped slots (never tracked), in address order.
    pages.clear();
    CHECK(take_written_pages(a, 8 * k64K, &old, &pages));
    CHECK(std::is_sorted(pages.begin(), pages.end()));
    CHECK(pages.size() == 8 * k64K / kWrittenPageSize);  // all six views written, plus slots 4..5
    pages.clear();
    CHECK(take_written_pages(a, 8 * k64K, &old, &pages));
    CHECK(pages.size() == 2 * k64K / kWrittenPageSize && pages.front() == 4 * k64K);
    // A host write (HostWriteScope pins the page): reported while pinned and once after.
    {
        const HostWriteScope host_write(a + 3 * k64K, 16);
        std::memset(a + 3 * k64K, 0x5a, 16);
        CHECK(take_flush() && taken == slot_pages({3}));
        CHECK(take_flush() && taken == slot_pages({3}));
    }
    CHECK(take_flush() && taken == slot_pages({3}));
    CHECK(take_flush() && taken.empty());
    // More disarms than the log ring holds: the old cursor falls back to the walk and still sees
    // the writes; the flush cursor keeps seeing each one.
    pages.clear();
    take_written_pages(a, 8 * k64K, &old, &pages);
    for (int i = 0; i < 70000; ++i) {
        a[k64K + static_cast<uint64_t>(i % 64)] = static_cast<uint8_t>(i);
        if (!take_flush() || taken != slot_pages({1})) {
            CHECK(false);
            break;
        }
    }
    a[6 * k64K] = 9;
    pages.clear();
    CHECK(take_written_pages(a, 8 * k64K, &old, &pages));
    for (uint64_t off : {uint64_t{1} * k64K, uint64_t{6} * k64K}) {
        CHECK(std::find(pages.begin(), pages.end(), off) != pages.end());
    }
    CHECK(std::find(pages.begin(), pages.end(), uint64_t{0}) == pages.end());
    CHECK(take_flush() && taken == slot_pages({6}));
    // Unmapping a slot inside a run: the run splits; the slot is then reported as unmapped memory.
    const uint64_t unmap[] = {R + k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(unmap, 1, nullptr) == 1);
    CHECK(take_flush() && taken == slot_pages({1}));
    a[2 * k64K] = 3;
    CHECK(take_flush() && taken == slot_pages({1, 2}));
    CHECK(xmem_virtual_free(res));
    CHECK(pg6_xbox_XMemFreePhysicalPages(6, pfn) == 1);
    reset();
#endif
}

// #1077: Chunked GPU page table crosses 256 MiB chunk boundaries cleanly and reclaims on unmap / forget.
void test_gpu_page_table_chunk_boundaries_and_reclaim() {
    reset();
    xw::set_policy(xw::PlacementPolicy::PhantomGpuWindows);
    const uint64_t S = 1 * GiB;
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, S, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);
    const uint64_t G = va_of(gpu);

    // Map across the 256 MiB chunk boundary (4094..4099) and in chunk 2 (512 MiB + 10).
    std::vector<xw::PageMappingRange> ranges(2);
    ranges[0].gpu_va = G + 4094 * k64K;
    ranges[0].entries = {{0, 100, 6}};  // 2 pages in chunk 0, 4 pages in chunk 1
    ranges[1].gpu_va = G + 512 * MiB + 10 * k64K;
    ranges[1].entries = {{1, 777, 3}};  // 3 pages in chunk 2
    auto r = xw::apply_gpu_page_mappings(ranges, 0, 4096);
    CHECK(r.mapped_pages == 9 && r.outside_window == 0);
    CHECK(xw::accounting().gpu_window_mapped == 9 * k64K);
    for (uint64_t i = 0; i < 6; ++i) {
        CHECK(xw::gpu_page_pool_index(G + (4094 + i) * k64K) == static_cast<int64_t>(100 + i));
    }
    CHECK(xw::gpu_page_pool_index(G + 512 * MiB + 11 * k64K) == 777);

    // Unmap chunk 0 pages completely (reclaims chunk 0) while leaving chunk 1 intact.
    std::vector<xw::PageMappingRange> unmap(1);
    unmap[0].gpu_va = G + 4094 * k64K;
    unmap[0].entries = {{2, 0, 2}};
    xw::apply_gpu_page_mappings(unmap, 0, 4096);
    CHECK(xw::gpu_page_pool_index(G + 4094 * k64K) == -1);
    CHECK(xw::gpu_page_pool_index(G + 4095 * k64K) == -1);
    CHECK(xw::gpu_page_pool_index(G + 4096 * k64K) == 102);
    CHECK(xw::accounting().gpu_window_mapped == 7 * k64K);

    // Releasing the GPU window reclaims all remaining chunks.
    CHECK(xmem_virtual_free(gpu) && xmem_virtual_free(cpu));
    CHECK(xw::accounting().gpu_window_mapped == 0);
    CHECK(xw::gpu_page_pool_index(G + 4096 * k64K) == -1);
    CHECK(xw::gpu_page_pool_index(G + 512 * MiB + 11 * k64K) == -1);
    reset();
}

// GPU-only streamed texture pages written via xmem_write_physical_pages (DirectStorage phys=1)
// and mapped only into the GPU window via Queue slot 31 (never into the CPU window) resolve through
// lookup_gpu_page / gpu_page_backing_va / xmem_read_mapped_page.
void test_gpu_page_table_backing_and_reads() {
    reset();
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 1 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, 1 * GiB, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);
    const uint64_t G = va_of(gpu);

    constexpr size_t kPool = 8;
    size_t count = kPool;
    uint64_t pfn[kPool]{};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(kXMemFlagPage64K, &count, pfn) == 1 && count == kPool);
    void* view = pg6_xbox_XMemVirtualAlloc(nullptr, kPool * k64K, kWindowType, 0x23u, 0x2004u);
    CHECK(view != nullptr && pg6_xbox_XMemMapPhysicalPages(view, kPool, pfn) == view);
    const uint64_t pool_va = va_of(view);

    // Write distinct patterns directly to physical pages 2 and 5 (DirectStorage phys=1 path),
    // without mapping them into the CPU window.
    const uint64_t gen0 = xw::physical_page_write_generation();
    std::vector<uint8_t> payload(2 * k64K);
    std::memset(payload.data(), 0xA5, k64K);
    std::memset(payload.data() + k64K, 0x5A, k64K);
    const uint64_t write_pfns[2] = {pfn[2], pfn[5]};
    CHECK(playgta6::os::scarlett::xmem_write_physical_pages(
        [&](size_t idx, uint64_t* entry) {
            if (idx >= 2) return false;
            *entry = write_pfns[idx];
            return true;
        },
        payload.data(), payload.size(), 0));
    CHECK(xw::physical_page_write_generation() > gen0);

    // Map GPU pages 10 -> pool page 2 and 11 -> pool page 5 (scattered in pool, consecutive in GPU).
    std::vector<xw::PageMappingRange> ranges(1);
    ranges[0].gpu_va = G + 10 * k64K;
    ranges[0].entries = {{0, 2, 1}, {0, 5, 1}};
    CHECK(xw::apply_gpu_page_mappings(ranges, pool_va, kPool).mapped_pages == 2);

    CHECK(!xw::has_gpu_page_mappings_in_range(G, 10 * k64K));
    CHECK(xw::has_gpu_page_mappings_in_range(G + 9 * k64K, 2 * k64K));
    CHECK(xw::has_gpu_page_mappings_in_range(G + 10 * k64K, 2 * k64K));

    xw::GpuPageMapping m0{}, m1{};
    CHECK(xw::lookup_gpu_page(G + 10 * k64K + 123, &m0) && m0.pool_va == pool_va && m0.pool_page == 2);
    CHECK(xw::lookup_gpu_page(G + 11 * k64K + 456, &m1) && m1.pool_va == pool_va && m1.pool_page == 5);
    const uint64_t b0 = xw::gpu_page_backing_va(G + 10 * k64K);
    const uint64_t b1 = xw::gpu_page_backing_va(G + 11 * k64K);
    CHECK(b0 == pool_va + 2 * k64K && b1 == pool_va + 5 * k64K);

    uint8_t buf0[16]{}, buf1[16]{};
    CHECK(playgta6::os::scarlett::xmem_read_mapped_page(b0, 128, buf0, sizeof(buf0)));
    CHECK(playgta6::os::scarlett::xmem_read_mapped_page(b1, 256, buf1, sizeof(buf1)));
    CHECK(buf0[0] == 0xA5 && buf0[15] == 0xA5);
    CHECK(buf1[0] == 0x5A && buf1[15] == 0x5A);

    // Unmap GPU page 10 and confirm backing clears cleanly while page 11 remains mapped.
    std::vector<xw::PageMappingRange> unmap(1);
    unmap[0].gpu_va = G + 10 * k64K;
    unmap[0].entries = {{2, 0, 1}};
    xw::apply_gpu_page_mappings(unmap, pool_va, kPool);
    CHECK(xw::gpu_page_backing_va(G + 10 * k64K) == 0);
    CHECK(xw::gpu_page_backing_va(G + 11 * k64K) == b1);
    CHECK(!xw::has_gpu_page_mappings_in_range(G + 10 * k64K, k64K));
    CHECK(xw::has_gpu_page_mappings_in_range(G + 10 * k64K, 2 * k64K));

    CHECK(xmem_virtual_free(gpu) && xmem_virtual_free(cpu) && xmem_virtual_free(view));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn) == 1);
    reset();
}

}  // namespace

int main() {
    test_classification();
    test_windows_alias_pairs_and_listeners();
    test_phantom_gpu_window();
    test_pool_pages_in_windows();
    test_gpu_page_table();
    test_gpu_page_mapping_kinds();
    test_title_shaped_streaming();
    test_exhaustion();
    test_browser_budget_replay();
    test_native_full_size_sequence();
    test_native_shared_page_aliases();
    test_native_shared_view_write_tracking();
    test_view_only_write_tracking();
    test_shared_view_dirty_log();
    test_gpu_page_table_chunk_boundaries_and_reclaim();
    test_gpu_page_table_backing_and_reads();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_xmem_windows: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xmem_windows: all tests passed\n");
    return 0;
}

// R19 translated CPU window (os/guest_window.h): the delta table, the shared translation,
// segmented copies, contiguity statistics, the slow-path helpers lifted code calls, and the XMem
// integration (PlacementPolicy::PhantomGpuTranslatedCpu): a 16 GiB CPU window that takes no pool
// address space, pool pages scattered across it, aliasing the pool view. Synthetic data only.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/guest_heap.h"
#include "os/guest_window.h"
#include "os/reader_epochs.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/win32_rtl.h"
#include "os/win32_sync.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_event_ring.h"
#include "os/xmem_windows.h"

namespace playgta6::os::scarlett {
void xmem_set_defer_pool_view_commit_for_testing(bool enabled);
size_t xmem_retired_store_count_for_testing();
uint64_t xmem_retired_stores_reclaimed_for_testing();
uint64_t xmem_compact_slab_bytes_for_testing();
}  // namespace playgta6::os::scarlett

extern "C" {
void* __playgta6_guest_read(uint64_t va, uint64_t n);
void* __playgta6_guest_scratch();
void __playgta6_guest_write(uint64_t va, uint64_t n);
void __playgta6_guest_memmove(uint64_t dst, uint64_t src, uint64_t n);
void __playgta6_guest_memset(uint64_t dst, uint8_t value, uint64_t n);
}

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_guest_window.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os;
namespace gw = playgta6::os::guest_window;
namespace xw = playgta6::os::xmem_windows;
using namespace playgta6::os::scarlett;

constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t k64K = 64ull << 10;
constexpr uint64_t W = gw::kWindowBase;
constexpr uint32_t kWindowType = 0x20402000u;  // MEM_RESERVE | MEM_64K_PAGES | MEM_PHYSICAL bit
constexpr uint32_t kCpuProtect = 0x4u;
constexpr uint32_t kGpuProtect = 0x801u;
// The wasm64 test build gives the process arena 4 GiB (runtime/CMakeLists.txt,
// PLAYGTA6_WASM_TESTS). A 16 GiB CPU window outside the translated window, or a 7 GiB window
// range (backed slot for slot by an arena reservation of its size), cannot be placed there; the
// checks that make one run where the arena is large enough (native: 64 GiB).
constexpr bool kArenaHoldsMultiGiBRegions = kProcessGuestSpaceSize >= 32 * GiB;

VirtualMemoryArena& arena() {
    return *win32::get_vmem_arena();
}

struct GuestFault : std::runtime_error {
    explicit GuestFault(uint64_t va) : std::runtime_error("guest fault"), va(va) {}
    uint64_t va;
};

void throwing_handler(const Pg6GuestFaultInfo* info) {
    throw GuestFault(info->va);
}

// Eight host pages (a 512 KiB arena block) the tests map window slots onto.
struct Pages {
    uint64_t va = 0;
    uint8_t* host = nullptr;
    Pages() {
        va = arena().virtual_alloc(0, 8 * k64K, kMemReserve | kMemCommit, PageProtect::ReadWrite);
        host = va != 0 ? arena().translate(va) : nullptr;
    }
    ~Pages() {
        if (va != 0) {
            arena().release(va);
        }
    }
    uint8_t* page(int i) const { return host + i * k64K; }
};

void test_table_translation_and_copies() {
    gw::reset_for_testing();
    CHECK(gw::translate(W) == reinterpret_cast<void*>(static_cast<uintptr_t>(__playgta6_guest_base + W)));
    gw::set_enabled(true);
    CHECK(gw::enabled());
    CHECK(gw::translate(W) == nullptr);  // every slot starts unmapped
    CHECK(__playgta6_window_table[0] == static_cast<int64_t>(gw::kTrapDelta));

    Pages pages;
    CHECK(pages.host != nullptr);
    // Slots 0,1 on adjacent pages (a contiguous run), slot 2 on page 7, slot 5 on page 3.
    CHECK(gw::map_slot(W, pages.page(0)));
    CHECK(gw::map_slot(W + k64K, pages.page(1)));
    CHECK(gw::map_slot(W + 2 * k64K + 123, pages.page(7)));  // any address inside the slot
    CHECK(gw::map_slot(W + 5 * k64K, pages.page(3)));
    CHECK(!gw::map_slot(W - k64K, pages.page(0)));  // outside the window
    CHECK(gw::translate(W + 17) == pages.page(0) + 17);
    CHECK(gw::translate(W + 2 * k64K + 5) == pages.page(7) + 5);
    CHECK(gw::translate(W + 3 * k64K) == nullptr);
    CHECK(gw::slot_host(W + 5 * k64K + 9) == pages.page(3));
    // The table holds deltas: host = va + table[slot] (what lifted code computes).
    CHECK(W + 5 * k64K + 9 + static_cast<uint64_t>(__playgta6_window_table[5]) ==
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pages.page(3) + 9)));
    // Outside the window: the flat translation.
    CHECK(gw::translate(0x1'4000'0000ull) == arena().translate(0x1'4000'0000ull));

    // Contiguity: slots 0|1 are host-adjacent, 1|2 are not.
    CHECK(gw::contiguous(W + k64K - 8, 16) == pages.page(0) + k64K - 8);
    CHECK(gw::contiguous(2 * k64K + W - 8, 16) == nullptr);
    CHECK(gw::contiguous(W + 3 * k64K - 8, 16) == nullptr);  // runs into an unmapped slot

    // Segmented copies across non-adjacent slots.
    std::vector<uint8_t> data(3 * k64K);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(i * 13 + 7);
    }
    CHECK(gw::copy_to_guest(W, data.data(), data.size()));
    CHECK(std::memcmp(pages.page(1), data.data() + k64K, k64K) == 0);
    CHECK(std::memcmp(pages.page(7), data.data() + 2 * k64K, k64K) == 0);
    std::vector<uint8_t> back(data.size());
    CHECK(gw::copy_from_guest(back.data(), W, back.size()));
    CHECK(back == data);
    CHECK(!gw::copy_from_guest(back.data(), W + 2 * k64K, 2 * k64K));  // slot 3 unmapped
    // Overlapping move across slots (memmove semantics) and a fill.
    CHECK(gw::move_guest(W + k64K - 100, W + k64K - 300, 0x400));
    CHECK(gw::copy_from_guest(back.data(), W + k64K - 100, 0x400));
    CHECK(std::memcmp(back.data(), data.data() + k64K - 300, 0x400) == 0);
    CHECK(gw::fill_guest(W + 2 * k64K - 10, 0xEE, 20));
    CHECK(pages.page(1)[k64K - 1] == 0xEE && pages.page(7)[9] == 0xEE && pages.page(7)[10] != 0xEE);

    const gw::Stats s = gw::stats();
    CHECK(s.mapped_slots == 4);
    CHECK(s.contiguous_pairs == 1 && s.split_pairs == 1);  // 0|1 adjacent, 1|2 split (5 alone)

    // O29: the reverse translation answers with the window VA for bytes of a mapped slot's page,
    // flat for everything else; host_or_trap never turns a non-null guest pointer into null.
    CHECK(gw::guest_address(pages.page(7) + 5) == W + 2 * k64K + 5);
    CHECK(gw::guest_address(pages.page(0) + k64K - 1) == W + k64K - 1);
    CHECK(gw::guest_address(pages.page(1)) == W + k64K);
    CHECK(gw::guest_address(nullptr) == 0);
    const void* flat = arena().translate(0x1'4000'0000ull);
    CHECK(gw::guest_address(flat) == 0x1'4000'0000ull);
    CHECK(gw::guest_address(pages.page(4)) ==
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pages.page(4))) - __playgta6_guest_base);
    CHECK(gw::host_or_trap(0) == nullptr);
    CHECK(gw::host_or_trap(W + 2 * k64K + 5) == pages.page(7) + 5);
    CHECK(reinterpret_cast<uintptr_t>(gw::host_or_trap(W + 3 * k64K + 1)) == W + 3 * k64K + 1 + gw::kTrapDelta);
    CHECK(gw::host_or_trap(0x1'4000'0000ull) == flat);
    CHECK(gw::translated(W + 3 * k64K) && !gw::translated(W - 1));

    CHECK(gw::unmap_slot(W + 5 * k64K));
    CHECK(gw::translate(W + 5 * k64K) == nullptr);
    CHECK(gw::guest_address(pages.page(3)) != W + 5 * k64K);  // forgotten with the slot
    // Remapping a slot moves its reverse entry with it.
    CHECK(gw::map_slot(W + 2 * k64K, pages.page(6)));
    CHECK(gw::guest_address(pages.page(6) + 1) == W + 2 * k64K + 1);
    CHECK(gw::guest_address(pages.page(7) + 1) != W + 2 * k64K + 1);
    gw::reset_for_testing();
    CHECK(gw::guest_address(pages.page(6)) != W + 2 * k64K);
    CHECK(!gw::translated(W));
}

// O29: the COM bridge's guest pointer seam (guest_to_host / read_guest / write_guest /
// host_to_guest) serves window addresses through the shared translation.
void test_com_bridge_window() {
    namespace com = playgta6::guest::com;
    gw::reset_for_testing();
    gw::set_enabled(true);
    Pages pages;
    CHECK(gw::map_slot(W, pages.page(0)));
    CHECK(gw::map_slot(W + k64K, pages.page(2)));  // not host-adjacent to slot 0
    CHECK(com::guest_to_host(W + 10, 16) == pages.page(0) + 10);
    CHECK(com::guest_to_host(W + k64K - 8, 16) == nullptr);  // straddles non-adjacent pages
    CHECK(com::guest_to_host(W + 5 * k64K, 4) == nullptr);   // unmapped
    const uint8_t data[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    CHECK(com::write_guest(W + k64K - 8, data, sizeof(data)));
    CHECK(std::memcmp(pages.page(0) + k64K - 8, data, 8) == 0);
    CHECK(std::memcmp(pages.page(2), data + 8, 8) == 0);
    uint8_t back[16] = {};
    CHECK(com::read_guest(W + k64K - 8, back, sizeof(back)) && std::memcmp(back, data, 16) == 0);
    CHECK(!com::read_guest(W + 5 * k64K, back, 4));
    CHECK(com::host_to_guest(pages.page(2) + 4) == W + k64K + 4);
    CHECK(com::host_to_guest(pages.page(4)) == pages.va + 4 * k64K);
    gw::reset_for_testing();
    CHECK(com::host_to_guest(pages.page(2)) == pages.va + 2 * k64K);  // window off: the arena
}

void test_slow_path_helpers() {
    gw::reset_for_testing();
    gw::set_enabled(true);
    Pages pages;
    gw::map_slot(W, pages.page(4));
    gw::map_slot(W + k64K, pages.page(2));  // not adjacent: every straddle crosses pages
    const uint64_t at = W + k64K - 3;
    for (int i = 0; i < 8; ++i) {
        CHECK(gw::copy_to_guest(at + i, &i, 1));
    }
    const auto* read = static_cast<const uint8_t*>(__playgta6_guest_read(at, 8));
    bool same = true;
    for (int i = 0; i < 8; ++i) {
        same &= read[i] == i;
    }
    CHECK(same);
    auto* scratch = static_cast<uint8_t*>(__playgta6_guest_scratch());
    const uint64_t value = 0x1122334455667788ull;
    std::memcpy(scratch, &value, 8);
    __playgta6_guest_write(at, 8);
    uint64_t back = 0;
    CHECK(gw::copy_from_guest(&back, at, 8) && back == value);
    CHECK(pages.page(4)[k64K - 1] == 0x66 && pages.page(2)[0] == 0x55);
    __playgta6_guest_memset(W + 100, 0xAB, 2 * k64K - 200);
    CHECK(pages.page(4)[100] == 0xAB && pages.page(2)[k64K - 101] == 0xAB && pages.page(2)[k64K - 100] != 0xAB);
    __playgta6_guest_memmove(W + 10, W + k64K + 10, 64);
    CHECK(pages.page(4)[10] == 0xAB);

    // An unmapped slot raises a guest fault at the faulting address. The helpers are extern "C";
    // MSVC's /EHsc assumes such calls never throw, so they are called through pointers whose
    // targets the compiler cannot see (the runtime calls them from lifted code the same way).
    playgta6::guest::set_fault_handler(throwing_handler);
    void* (*volatile read_fn)(uint64_t, uint64_t) = __playgta6_guest_read;
    void (*volatile memset_fn)(uint64_t, uint8_t, uint64_t) = __playgta6_guest_memset;
    uint64_t faulted = 0;
    try {
        read_fn(W + 2 * k64K - 4, 8);
    } catch (const GuestFault& f) {
        faulted = f.va;
    }
    CHECK(faulted == W + 2 * k64K - 4);
    faulted = 0;
    try {
        memset_fn(W + 5 * k64K, 0, 16);
    } catch (const GuestFault& f) {
        faulted = f.va;
    }
    CHECK(faulted == W + 5 * k64K);
    playgta6::guest::set_fault_handler(nullptr);
    gw::reset_for_testing();
}

uint64_t va_of(const void* p) {
    return arena().guest_address(p);
}

void test_xmem_translated_cpu_window() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    const uint64_t reserved0 = arena().reserved_bytes();

    // The title's sequence: CPU window, GPU window (16 GiB each), a pool of physical pages mapped
    // once into its own view.
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);
    CHECK(va_of(cpu) == W);
    CHECK(xw::is_phantom(va_of(gpu), 16 * GiB));
    CHECK(arena().reserved_bytes() == reserved0);  // neither window takes pool address space
    const auto pairs = xw::alias_pairs();
    CHECK(pairs.size() == 1 && pairs[0].cpu_base == W);

    constexpr size_t kPool = 16;
    size_t count = kPool;
    uint64_t pfn[kPool] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == kPool);
    void* view = pg6_xbox_XMemVirtualAlloc(nullptr, kPool * k64K, kWindowType & ~0x400000u, 0x23u, kCpuProtect);
    CHECK(view != nullptr);
    CHECK(pg6_xbox_XMemMapPhysicalPages(view, kPool, pfn) == view);
    auto* pool = static_cast<uint8_t*>(view);  // host pointer of the view (identity or offset)
    for (size_t p = 0; p < kPool; ++p) {
        std::memset(pool + p * k64K, static_cast<int>(0x10 + p), k64K);
    }

    // Scatter pool pages across the window, far apart and out of order, plus one run of three
    // consecutive pool pages at consecutive slots (the contiguous case).
    const uint64_t slots[] = {W + 3 * GiB, W + 15 * GiB + 7 * k64K, W, W + k64K, W + 2 * k64K, W + 9 * GiB};
    const uint64_t pages[] = {pfn[5], pfn[0], pfn[8], pfn[9], pfn[10], pfn[15]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(slots, 6, pages) == 1);
    // Reads through the window see the pool page's bytes (one copy, aliased).
    uint8_t b = 0;
    CHECK(gw::copy_from_guest(&b, W + 3 * GiB + 77, 1) && b == 0x15);
    CHECK(gw::copy_from_guest(&b, W + 15 * GiB + 7 * k64K, 1) && b == 0x10);
    CHECK(gw::copy_from_guest(&b, W + 9 * GiB + k64K - 1, 1) && b == 0x1F);
    // Writes through the window land in the pool view, and the other way round.
    const uint32_t marker = 0xC0FFEE42u;
    CHECK(gw::copy_to_guest(W + 3 * GiB + 0x100, &marker, 4));
    uint32_t seen = 0;
    std::memcpy(&seen, pool + 5 * k64K + 0x100, 4);
    CHECK(seen == marker);
    pool[0x200] = 0x99;
    CHECK(gw::copy_from_guest(&b, W + 15 * GiB + 7 * k64K + 0x200, 1) && b == 0x99);
    // The consecutive run is host-contiguous; the scattered ones are not.
    CHECK(gw::contiguous(W + k64K - 16, 32) != nullptr);
    CHECK(gw::contiguous(W + 3 * k64K - 16, 32) == nullptr);
    const gw::Stats s = gw::stats();
    CHECK(s.mapped_slots == 6 && s.contiguous_pairs == 2 && s.split_pairs == 0);
    CHECK(xw::accounting().cpu_window_mapped == 6 * k64K);
    // O31: the Win32 virtual-memory shims see the translated window as XMem's reservation: mapped
    // slots committed (the run W .. W + 3 slots), others reserved; no arena operation touches it.
    {
        win32::MemoryBasicInformation mbi{};
        CHECK(win32::VirtualQuery(W + k64K + 5, &mbi, sizeof(mbi)) == sizeof(mbi));
        CHECK(mbi.state == kMemCommit && mbi.allocation_base == W && mbi.base_address == W + k64K);
        CHECK(mbi.region_size == 2 * k64K && mbi.protect == kCpuProtect);
        CHECK(win32::VirtualQuery(W + 4 * k64K, &mbi, sizeof(mbi)) == sizeof(mbi));
        CHECK(mbi.state == kMemReserve && mbi.protect == static_cast<uint32_t>(PageProtect::NoAccess));
        CHECK(!win32::VirtualFree(W, 0, win32::MEM_RELEASE));
        CHECK(!win32::VirtualProtect(W, k64K, kCpuProtect, nullptr));
        CHECK(win32::VirtualAlloc(W + 4 * k64K, k64K, win32::MEM_COMMIT, kCpuProtect) == 0);
    }
    // O29: XMem's view of the same mapping sequence (what the boot report records).
    {
        const XMemWindowContiguity c = xmem_window_contiguity();
        CHECK(c.maps == 6 && c.neighbour_pairs == 2 && c.neighbour_pairs_contiguous == 2);
        const XMemWindowContiguity::Region* cpu_region = nullptr;
        for (const auto& r : c.regions) {
            cpu_region = r.translated ? &r : cpu_region;
        }
        CHECK(cpu_region != nullptr);
        if (cpu_region != nullptr) {
            CHECK(cpu_region->base == W && cpu_region->mapped_slots == 6 && cpu_region->aliased_slots == 6);
            CHECK(cpu_region->runs == 4 && cpu_region->longest_run == 3);
            CHECK(cpu_region->adjacent_pairs == 2 && cpu_region->aliased_pairs == 2 &&
                  cpu_region->contiguous_pairs == 2);
        }
    }

    // Unmap one slot (it traps afterwards), remap another slot to a different page.
    const uint64_t unmap[] = {W + 9 * GiB};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(unmap, 1, nullptr) == 1);
    CHECK(gw::translate(W + 9 * GiB) == nullptr);
    const uint64_t remap[] = {W + 3 * GiB};
    const uint64_t remap_page[] = {pfn[1]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(remap, 1, remap_page) == 1);
    CHECK(gw::copy_from_guest(&b, W + 3 * GiB + 5, 1) && b == 0x11);
    CHECK(xw::accounting().cpu_window_mapped == 5 * k64K);

    // A page mapped into the window without a pool-view home gets a zeroed store as backing.
    size_t one = 1;
    uint64_t lone[1] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &one, lone) == 1);
    const uint64_t lone_slot[] = {W + 12 * GiB};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(lone_slot, 1, lone) == 1);
    CHECK(gw::copy_from_guest(&b, W + 12 * GiB + 9, 1) && b == 0);
    CHECK(gw::copy_to_guest(W + 12 * GiB + 9, &marker, 1));

    // O29: window addresses as the windowed import thunks hand them over (the slot's backing page,
    // or va + kTrapDelta for an unmapped slot) name the window VA.
    const uint64_t two_pages[] = {pfn[2], pfn[3]};
    void* mapped = pg6_xbox_XMemMapPhysicalPages(gw::host_or_trap(W + 7 * GiB), 2, two_pages);
    CHECK(mapped != nullptr && gw::guest_address(mapped) == W + 7 * GiB);
    CHECK(gw::translate(W + 7 * GiB + 3) == pool + 2 * k64K + 3);
    CHECK(gw::translate(W + 7 * GiB + k64K) == pool + 3 * k64K);
    CHECK(pg6_xbox_XMemMapPhysicalPages(gw::host_or_trap(W + 7 * GiB), 2, nullptr) != nullptr);  // unmap
    CHECK(gw::translate(W + 7 * GiB) == nullptr);

    CHECK(xmem_virtual_free(gw::host_or_trap(W)));  // slot 0 is mapped: its backing page arrives
    CHECK(gw::translate(W + 3 * GiB) == nullptr);
    CHECK(gw::stats().mapped_slots == 0);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

uint64_t g_violation = 0;
void record_violation(uint64_t window_va) {
    g_violation = window_va;
}

// O29: window-centric placement. A page mapped next to a mapped window slot whose bytes are not
// its neighbours' moves there (a frame swap with the page living at the wanted position); what
// cannot be kept contiguous is counted and, with contiguous runs required, reported.
void test_xmem_window_run_keeper() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    CHECK(cpu != nullptr && va_of(cpu) == W);
    constexpr size_t kPool = 16;
    size_t count = kPool;
    uint64_t pfn[kPool] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == kPool);
    void* view = pg6_xbox_XMemVirtualAlloc(nullptr, kPool * k64K, kWindowType & ~0x400000u, 0x23u, kCpuProtect);
    CHECK(view != nullptr && pg6_xbox_XMemMapPhysicalPages(view, kPool, pfn) == view);
    auto* pool = static_cast<uint8_t*>(view);
    for (size_t p = 0; p < kPool; ++p) {
        std::memset(pool + p * k64K, static_cast<int>(0x40 + p), k64K);
    }
    const auto byte_at = [](uint64_t va) {
        uint8_t b = 0;
        CHECK(gw::copy_from_guest(&b, va, 1));
        return b;
    };

    // The keeper works while contiguous runs are required (a violation handler that only records).
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;
    // Slot 0 <- page 5, slot 1 <- page 9: page 9's bytes swap frames with page 6 (in no window run).
    const uint64_t a[] = {W, W + k64K};
    const uint64_t pa[] = {pfn[5], pfn[9]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(a, 2, pa) == 1);
    CHECK(gw::contiguous(W + k64K - 8, 16) != nullptr);
    CHECK(byte_at(W) == 0x45 && byte_at(W + k64K) == 0x49 && byte_at(W + 2 * k64K - 1) == 0x49);
    // Page 6 kept its bytes (now in page 9's old frame): visible when it is mapped somewhere.
    const uint64_t b[] = {W + 8 * k64K};
    const uint64_t pb[] = {pfn[6]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(b, 1, pb) == 1);
    CHECK(byte_at(W + 8 * k64K + 77) == 0x46);
    // Mapping to the left of a run works too: slot 7 <- page 2 moves next to page 6's frame.
    const uint64_t c[] = {W + 7 * k64K};
    const uint64_t pc[] = {pfn[2]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(c, 1, pc) == 1);
    CHECK(gw::contiguous(W + 8 * k64K - 8, 16) != nullptr && byte_at(W + 7 * k64K) == 0x42);
    XMemWindowContiguity s = xmem_window_contiguity();
    CHECK(s.run_moves == 2 && s.run_breaks == 0 && s.run_bytes_moved == 4 * k64K);

    CHECK(g_violation == 0);
    // The same page at two adjacent slots (one copy of its bytes cannot sit at both): a break,
    // reported through guest_window.
    const uint64_t d[] = {W + 2 * k64K};
    const uint64_t pd[] = {pfn[9]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(d, 1, pd) == 1);
    CHECK(g_violation == W + 2 * k64K);
    s = xmem_window_contiguity();
    CHECK(s.run_breaks == 1);
    CHECK(gw::contiguous(W + 2 * k64K - 8, 16) == nullptr);
    gw::set_contiguous_runs_required(false);
    CHECK(!gw::contiguous_runs_required());

    // Unmapping the pool view slot whose frame now holds page 9's bytes keeps them (store).
    CHECK(pg6_xbox_XMemMapPhysicalPages(static_cast<uint8_t*>(view) + 6 * k64K, 1, nullptr) != nullptr);
    CHECK(byte_at(W + k64K + 5) == 0x49);

    CHECK(xmem_virtual_free(cpu));
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// O31: the keeper only moves bytes within the reservation where the page was first mapped (the
// pool view). The windowed boot of the title faulted when it swapped a page the title uses in an
// XMem heap mapped right after the pool view.
void test_xmem_run_keeper_stays_in_the_pool() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    CHECK(cpu != nullptr && va_of(cpu) == W);
    size_t count = 5;
    uint64_t pfn[5] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 5);
    // Pool view of four pages, and right after it a heap region holding the fifth page.
    void* view = pg6_xbox_XMemVirtualAlloc(nullptr, 5 * k64K, kWindowType & ~0x400000u, 0x23u, kCpuProtect);
    CHECK(view != nullptr);
    CHECK(xmem_virtual_free(view));  // only to learn a free range of five pages
    void* pool = pg6_xbox_XMemVirtualAlloc(view, 4 * k64K, kWindowType & ~0x400000u, 0x23u, kCpuProtect);
    void* heap = pg6_xbox_XMemVirtualAlloc(static_cast<uint8_t*>(view) + 4 * k64K, k64K,
                                           kWindowType & ~0x400000u, 0x23u, kCpuProtect);
    CHECK(pool != nullptr && heap != nullptr);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, 4, pfn) == pool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(heap, 1, pfn + 4) == heap);
    for (int i = 0; i < 4; ++i) {
        std::memset(static_cast<uint8_t*>(pool) + i * k64K, 0x10 + i, k64K);
    }
    std::memset(heap, 0xEE, k64K);
    // Slot 0 <- pool page 3 (the pool's last frame), slot 1 <- pool page 0: the frame after page 3
    // is the heap's page, which must not move; the run moves to two free pool frames instead.
    const uint64_t vas[] = {W, W + k64K};
    const uint64_t pages[] = {pfn[3], pfn[0]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(vas, 2, pages) == 1);
    CHECK(static_cast<uint8_t*>(heap)[0] == 0xEE && static_cast<uint8_t*>(heap)[k64K - 1] == 0xEE);
    const XMemWindowContiguity c = xmem_window_contiguity();
    CHECK(c.run_breaks == 0 && c.run_relocations == 1 && g_violation == 0);
    const uint8_t* run = static_cast<const uint8_t*>(gw::contiguous(W, 2 * k64K));
    CHECK(run != nullptr && run[0] == 0x13 && run[k64K - 1] == 0x13 && run[k64K] == 0x10);
    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(cpu));
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// O37: write marks. Host writers mark the slots they write (after the write), remapping marks,
// take_written reports and clears, read-only uses never mark, and Buffers marks in-place writable
// views only when the host call is done.
std::vector<uint64_t> taken(uint64_t va, size_t len) {
    std::vector<uint64_t> out;
    CHECK(gw::take_written(va, len, &out));
    return out;
}

void test_write_marks() {
    gw::reset_for_testing();
    std::vector<uint64_t> none;
    CHECK(!gw::take_written(W, k64K, &none));  // window off: no marks
    gw::set_enabled(true);
    Pages pages;
    CHECK(gw::map_slot(W, pages.page(0)));
    CHECK(gw::map_slot(W + k64K, pages.page(1)));
    CHECK(gw::map_slot(W + 2 * k64K, pages.page(5)));
    // Mapping marks: the slot's bytes changed.
    CHECK((taken(W, 3 * k64K) == std::vector<uint64_t>{0, k64K, 2 * k64K}));
    CHECK(taken(W, 3 * k64K).empty());  // taking clears
    CHECK(!gw::take_written(W - k64K, 16, &none));  // outside the window: untracked

    // Segmented copy over a slot boundary marks both slots; offsets relative to the range.
    uint8_t data[64] = {1, 2, 3};
    CHECK(gw::copy_to_guest(W + k64K - 32, data, sizeof(data)));
    CHECK((taken(W + 100, 3 * k64K - 100) == std::vector<uint64_t>{0, k64K - 100}));
    // Reads mark nothing.
    uint8_t back[64] = {};
    CHECK(gw::copy_from_guest(back, W + 10, sizeof(back)));
    CHECK(gw::contiguous(W, 2 * k64K) != nullptr);
    CHECK(taken(W, 3 * k64K).empty());
    // fill and move mark their destination only.
    CHECK(gw::fill_guest(W + 2 * k64K + 5, 0x11, 10));
    CHECK((taken(W, 3 * k64K) == std::vector<uint64_t>{2 * k64K}));
    CHECK(gw::move_guest(W + 8, W + 2 * k64K, 16));
    CHECK((taken(W, 3 * k64K) == std::vector<uint64_t>{0}));
    gw::mark_written(W + 3 * k64K - 1, 2);  // past the mapped slots: still a slot mark
    CHECK((taken(W, 4 * k64K) == std::vector<uint64_t>{2 * k64K, 3 * k64K}));

    // Buffers: a writable in-place view is marked by finish(), not when it is handed out; a
    // read-only one is never marked; a writable bounce copy is marked when it is copied back.
    {
        gw::Buffers b;
        CHECK(b.range(W + 16, 64, true) == pages.page(0) + 16);
        CHECK(b.range(W + k64K + 16, 64, false) == pages.page(1) + 16);
        CHECK(taken(W, 3 * k64K).empty());
        b.finish();
        CHECK((taken(W, 3 * k64K) == std::vector<uint64_t>{0}));
    }
    {
        gw::Buffers b;
        void* bounce = b.range(W + 2 * k64K - 8, 16, true);  // slots 1 | 2 are not host-adjacent
        CHECK(bounce != nullptr && b.bounce_count() == 1);
        std::memset(bounce, 0x22, 16);
    }
    CHECK((taken(W, 3 * k64K) == std::vector<uint64_t>{k64K, 2 * k64K}));
    CHECK(pages.page(5)[7] == 0x22);

    // The slow-path store helper lifted code calls for straddling stores marks too.
    std::memset(__playgta6_guest_scratch(), 0x33, 8);
    __playgta6_guest_write(W + k64K - 4, 8);
    CHECK((taken(W, 3 * k64K) == std::vector<uint64_t>{0, k64K}));

    // write_marked peeks at a mark without taking it.
    gw::mark_written(W + 5, 1);
    CHECK(gw::write_marked(W + 0xFFFF) && !gw::write_marked(W + k64K));
    CHECK((taken(W, k64K) == std::vector<uint64_t>{0}));
    CHECK(!gw::write_marked(W));

    // O36: a mark pass takes a slot's mark once and reports it to every reader in the pass.
    {
        gw::MarkPass pass;
        pass.begin();
        gw::mark_written(W + k64K + 8, 4);
        std::vector<uint64_t> a, b, c;
        CHECK(pass.take(W, 2 * k64K, &a) && (a == std::vector<uint64_t>{k64K}));
        CHECK(pass.take(W + k64K + 0x100, 16, &b) && (b == std::vector<uint64_t>{0}));  // same slot, same pass
        CHECK(!gw::write_marked(W + k64K));  // taken once, from the table
        pass.begin();
        CHECK(pass.take(W, 2 * k64K, &c) && c.empty());  // a new pass: nothing new
        gw::mark_written(W + 5, 1);
        c.clear();
        CHECK(pass.take(W, 2 * k64K, &c) && c.empty());  // slot 0 was taken in this pass already
        pass.begin();
        c.clear();
        CHECK(pass.take(W, 2 * k64K, &c) && (c == std::vector<uint64_t>{0}));  // the next pass sees it
        CHECK(!pass.take(0x1000, 16, &c));  // not translated
    }

    // O36: one scan takes every dirty slot; a slot index visits only the buffers overlapping them.
    {
        gw::MarkPass pass;
        pass.begin();
        std::vector<uint64_t> drain;
        CHECK(pass.take_dirty(&drain));  // clear whatever earlier checks left marked
        pass.begin();
        gw::SlotIndex index;
        std::vector<int> keys(3000);
        for (int i = 0; i < 3000; ++i) {
            index.add(&keys[i], W + static_cast<uint64_t>(10 + i) * k64K, k64K);  // one slot each
        }
        index.add(&keys[0], W + 10 * k64K, 2 * k64K);  // keys[0] now spans slots 10 and 11 (replaces)
        CHECK(index.size() == 3000);
        gw::mark_written(W + 1500 * k64K + 5, 1);
        gw::mark_written(W + 11 * k64K, 1);  // shared slot: keys[0] and keys[1]
        std::vector<uint64_t> dirty;
        CHECK(pass.take_dirty(&dirty) && dirty.size() == 2);
        CHECK(!pass.at_most_half_marked(W + 11 * k64K + 5, k64K - 5));
        CHECK(pass.at_most_half_marked(W + 10 * k64K, 2 * k64K));  // exactly half
        CHECK(!pass.at_most_half_marked(W + 10 * k64K + 5, 2 * k64K - 5));  // over half
        CHECK(pass.at_most_half_marked(W + 10 * k64K, 2 * k64K - 5));  // below half
        CHECK(!pass.at_most_half_marked(0, k64K) && !pass.at_most_half_marked(W, 0));
        CHECK(!pass.at_most_half_marked(W + gw::kWindowMaxSize - 1, 2));
        CHECK(!pass.at_most_half_marked(W, ~uint64_t{0}));
        std::vector<uint64_t> queried;
        CHECK(pass.take(W + 11 * k64K, k64K, &queried) && queried == std::vector<uint64_t>{0});
        gw::mark_written(W + 10 * k64K, 1);  // a write after the scan belongs to the next pass
        CHECK(pass.at_most_half_marked(W + 10 * k64K, 2 * k64K));
        CHECK(gw::write_marked(W + 10 * k64K));  // the query did not clear that later write
        std::vector<uint64_t> late;
        CHECK(gw::take_written(W + 10 * k64K, k64K, &late) && late == std::vector<uint64_t>{0});
        std::vector<const void*> visit;
        index.collect(dirty, &visit);
        CHECK(visit.size() == 3);
        CHECK(std::find(visit.begin(), visit.end(), &keys[0]) != visit.end());
        CHECK(std::find(visit.begin(), visit.end(), &keys[1]) != visit.end());
        CHECK(std::find(visit.begin(), visit.end(), &keys[1490]) != visit.end());
        // The pass answers later takes from the scan: marked slots only, none re-taken.
        std::vector<uint64_t> r;
        CHECK(pass.take(W + 1490 * k64K, 12 * k64K, &r) && (r == std::vector<uint64_t>{10 * k64K}));
        index.remove(&keys[0]);
        visit.clear();
        index.collect(dirty, &visit);
        CHECK(visit.size() == 2);
        pass.begin();
        CHECK(!pass.at_most_half_marked(W + 10 * k64K, 2 * k64K));  // no scan yet
        dirty.clear();
        CHECK(pass.take_dirty(&dirty) && dirty.empty());
        CHECK(pass.at_most_half_marked(W + 10 * k64K, 2 * k64K));
    }

    // Verification counters.
    CHECK(!gw::write_marks_verified() && gw::verify_misses() == 0);
    gw::set_write_marks_verified(true);
    gw::note_verify_miss(W);
    CHECK(gw::write_marks_verified() && gw::verify_misses() == 1);
    gw::reset_for_testing();
    CHECK(!gw::write_marks_verified() && gw::verify_misses() == 0);
}

// O37: under the window memory model the title's physical-page reservations (and placeholders) are
// handed out at window ranges above the CPU window, backed slot for slot by their arena
// reservation, so stores into them carry write marks; XMem itself keeps working on the arena VA.
void test_xmem_physical_reservations_in_the_window() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    constexpr uint32_t kPhysicalReserve = 0x20402000u;  // MEM_RESERVE | MEM_PHYSICAL | large pages
    constexpr uint32_t kPlaceholder = 0x42000u;         // MEM_RESERVE | MEM_RESERVE_PLACEHOLDER
    // Before the CPU window exists (or with the window off) nothing moves.
    void* early = pg6_xbox_XMemVirtualAlloc(nullptr, 4 * k64K, kPhysicalReserve, 0x23u, kCpuProtect);
    CHECK(early != nullptr && !gw::in_window(va_of(early)));
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    CHECK(cpu != nullptr && va_of(cpu) == W);

    // A physical reservation: a window VA in the runtime-owned part of the window.
    void* heap = pg6_xbox_XMemVirtualAlloc(nullptr, 4 * k64K, kPhysicalReserve, 0x23u, kCpuProtect);
    const uint64_t H = va_of(heap);
    CHECK(H >= gw::kRuntimeRangeBase && gw::in_window(H));
    CHECK(gw::runtime_range_host(H + 5) != nullptr);
    std::vector<uint64_t> none;
    CHECK(gw::take_written(H, 4 * k64K, &none));  // clear the marks of the range's mapping
    // Mapping pages through the window VA (direct caller form and the thunk's host-page form).
    size_t count = 3;
    uint64_t pfn[3] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 3);
    CHECK(pg6_xbox_XMemMapPhysicalPages(heap, 2, pfn) == heap);
    std::vector<uint64_t> marked;
    CHECK(gw::take_written(H, 4 * k64K, &marked));
    CHECK((marked == std::vector<uint64_t>{0, k64K}));  // mapping marks the slots
    // The title writes through the window (as lifted code does) and reads its bytes back; the
    // bytes are the region's arena memory, contiguous over the run.
    const uint32_t marker = 0x5EED1234u;
    CHECK(gw::copy_to_guest(H + k64K - 2, &marker, 4));  // straddles slots 0 | 1, both marked
    uint32_t back = 0;
    CHECK(gw::copy_from_guest(&back, H + k64K - 2, 4) && back == marker);
    CHECK(gw::contiguous(H, 2 * k64K) != nullptr);
    marked.clear();
    CHECK(gw::take_written(H, 4 * k64K, &marked) && (marked == std::vector<uint64_t>{0, k64K}));
    // Scatter with window VAs, unmap and remap: every change of a slot's bytes marks it.
    const uint64_t at[] = {H + 2 * k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at, 1, &pfn[2]) == 1);
    const uint64_t zero[] = {0};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at, 1, zero) == 1);  // unmap
    marked.clear();
    CHECK(gw::take_written(H, 4 * k64K, &marked) && (marked == std::vector<uint64_t>{2 * k64K}));
    const uint64_t remap[] = {H};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(remap, 1, &pfn[2]) == 1);  // other bytes at slot 0
    marked.clear();
    CHECK(gw::take_written(H, 4 * k64K, &marked) && (marked == std::vector<uint64_t>{0}));
    // VirtualQuery reads the reservation at the title's addresses.
    playgta6::os::win32::MemoryBasicInformation mbi{};
    CHECK(playgta6::os::win32::VirtualQuery(H + 0x100, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.allocation_base == H);

    // A placeholder: split with VirtualFree at window VAs and replaced piece by piece, as the
    // title does; the pieces keep the window VAs.
    void* ph = pg6_xbox_XMemVirtualAlloc(nullptr, 8 * k64K, kPlaceholder, 0x7u, 0x1u);
    const uint64_t P = va_of(ph);
    CHECK(P >= gw::kRuntimeRangeBase && P >= H + 4 * k64K);
    CHECK(playgta6::os::win32::VirtualFree(P, 2 * k64K, 0x8002u));  // MEM_RELEASE | PRESERVE_PLACEHOLDER
    void* piece = pg6_xbox_XMemVirtualAlloc(ph, 2 * k64K, 0x20406000u, 0x27u, kCpuProtect);
    CHECK(piece != nullptr && va_of(piece) == P);
    CHECK(pg6_xbox_XMemMapPhysicalPages(piece, 1, &pfn[0]) == piece);
    CHECK(gw::copy_from_guest(&back, P + k64K - 2, 2));  // pfn[0] holds the marker's low half

    // A reservation large enough to be a window (>= 1 GiB) is not one of these: it is placed as a
    // window (here, with the CPU window taken, in the arena), as before.
    void* second_window = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kPhysicalReserve, 0x23u, kCpuProtect);
    CHECK(second_window != nullptr && !gw::in_window(va_of(second_window)));
    // O36: that first one is the page pool's view; a later CPU window (the title places GPU
    // buffers in it) is handed out at a window range, and mapping into it marks.
    void* third_window = pg6_xbox_XMemVirtualAlloc(nullptr, GiB, kPhysicalReserve, 0x23u, kCpuProtect);
    const uint64_t T = va_of(third_window);
    CHECK(third_window != nullptr && T >= gw::kRuntimeRangeBase && gw::in_window(T));
    CHECK(gw::take_written(T, 2 * k64K, &none));
    CHECK(pg6_xbox_XMemMapPhysicalPages(third_window, 1, &pfn[1]) == third_window);
    marked.clear();
    CHECK(gw::take_written(T, 2 * k64K, &marked) && (marked == std::vector<uint64_t>{0}));
    CHECK(xmem_virtual_free(third_window));
    CHECK(gw::runtime_range_host(T) == nullptr);
    // Exhaustion: what does not fit in the 8 GiB above the CPU window stays in the arena.
    if (kArenaHoldsMultiGiBRegions) {
        void* big = pg6_xbox_XMemVirtualAlloc(nullptr, 7 * GiB, kPlaceholder, 0x7u, 0x1u);
        CHECK(big != nullptr && gw::in_window(va_of(big)));
        void* over = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kPlaceholder, 0x7u, 0x1u);
        CHECK(over != nullptr && !gw::in_window(va_of(over)));
    }

    CHECK(xmem_virtual_free(second_window));
    CHECK(xmem_virtual_free(heap));
    CHECK(xmem_virtual_free(early));
    CHECK(xmem_virtual_free(cpu));
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// O36: the title's committed XMemVirtualAlloc regions (it sub-allocates GPU buffers from them) are
// handed out at window ranges too; reserve-then-commit keeps the window form, and freeing a region
// gives its window range back. Without the window model nothing moves.
void test_xmem_committed_regions_in_the_window() {
    constexpr uint32_t kCommitLarge = 0x20003000u;  // MEM_RESERVE | MEM_COMMIT | large pages
    constexpr uint32_t kReserve = 0x2000u;
    constexpr uint32_t kCommit = 0x1000u;
    for (const bool windowed : {false, true}) {
        if (!windowed && !kArenaHoldsMultiGiBRegions) {
            continue;  // the 16 GiB CPU window would have to fit in the arena
        }
        xmem_reset_for_testing();
        gw::reset_for_testing();
        gw::set_enabled(windowed);
        xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
        void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
        CHECK(cpu != nullptr && gw::in_window(va_of(cpu)) == windowed);
        void* heap = pg6_xbox_XMemVirtualAlloc(nullptr, 5 * k64K, kCommitLarge, 0x183u, kCpuProtect);
        const uint64_t H = va_of(heap);
        CHECK(heap != nullptr && gw::in_window(H) == windowed);
        if (!windowed) {
            CHECK(xmem_virtual_free(heap));
            CHECK(xmem_virtual_free(cpu));
            continue;
        }
        CHECK(H >= gw::kRuntimeRangeBase);
        // A store into the region (as lifted code makes it) lands in its memory and marks its slot.
        std::vector<uint64_t> marked;
        CHECK(gw::take_written(H, 5 * k64K, &marked));
        const uint64_t v = 0x0123456789ABCDEFull;
        CHECK(gw::copy_to_guest(H + 3 * k64K + 8, &v, sizeof(v)));
        marked.clear();
        CHECK(gw::take_written(H, 5 * k64K, &marked) && (marked == std::vector<uint64_t>{3 * k64K}));
        uint64_t back = 0;
        CHECK(gw::copy_from_guest(&back, H + 3 * k64K + 8, sizeof(back)) && back == v);
        CHECK(gw::contiguous(H, 5 * k64K) != nullptr);
        // A plain reservation (as a pool view is) stays in the arena.
        void* plain = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * k64K, kReserve, 0x3u, kCpuProtect);
        CHECK(plain != nullptr && !gw::in_window(va_of(plain)));
        CHECK(xmem_virtual_free(plain));
        // A physical reservation committed in place at its window VA: the commit answers with it.
        void* res = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * k64K, 0x20402000u, 0x3u, kCpuProtect);
        const uint64_t R = va_of(res);
        CHECK(res != nullptr && R >= H + 5 * k64K);
        void* committed = pg6_xbox_XMemVirtualAlloc(res, 2 * k64K, kCommit, 0x3u, kCpuProtect);
        CHECK(committed == res);
        CHECK(gw::copy_to_guest(R + k64K, &v, sizeof(v)));
        // A region whose size is not a whole number of slots still gives its range back when freed.
        void* odd = pg6_xbox_XMemVirtualAlloc(nullptr, 3 * 4096, kReserve | kCommit, 0x3u, kCpuProtect);
        const uint64_t O = va_of(odd);
        CHECK(odd != nullptr && gw::in_window(O));
        CHECK(xmem_virtual_free(odd));
        CHECK(gw::runtime_range_host(O) == nullptr);
        CHECK(xmem_virtual_free(res));
        CHECK(xmem_virtual_free(heap));
        CHECK(gw::runtime_range_host(H) == nullptr);
        void* again = pg6_xbox_XMemVirtualAlloc(nullptr, 5 * k64K, kCommitLarge, 0x183u, kCpuProtect);
        CHECK(va_of(again) == H);  // the freed range is handed out again
        CHECK(xmem_virtual_free(again));
        CHECK(xmem_virtual_free(cpu));
    }
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// O36: a physical page the title maps at two addresses of a mirrored reservation (and one it maps
// in the pool view and again in a mirrored window) is ONE page: a write through either address is
// seen through the other, write marks of either address reach readers of both, and unmapping the
// page's first address keeps the other showing its bytes.
void test_xmem_aliases_in_the_window() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);  // pool view
    void* second = pg6_xbox_XMemVirtualAlloc(nullptr, GiB, kWindowType, 0x23u, kCpuProtect);    // mirrored
    const uint64_t S = va_of(second);
    CHECK(cpu != nullptr && pool != nullptr && !gw::in_window(va_of(pool)) && S >= gw::kRuntimeRangeBase);
    size_t count = 2;
    uint64_t pfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 2);

    // One page at slots 0 and 3 of the mirrored window.
    const uint64_t at[] = {S, S + 3 * k64K};
    const uint64_t same[] = {pfn[0], pfn[0]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at, 2, same) == 1);
    CHECK(gw::alias_slot_count() == 1);
    const uint32_t a = 0xA11A5ED1u;
    CHECK(gw::copy_to_guest(S + 3 * k64K + 0x40, &a, 4));
    uint32_t back = 0;
    CHECK(gw::copy_from_guest(&back, S + 0x40, 4) && back == a);  // written at slot 3, read at slot 0
    const uint32_t b = 0xB0B0B0B0u;
    CHECK(gw::copy_to_guest(S + 0x80, &b, 4));
    CHECK(gw::copy_from_guest(&back, S + 3 * k64K + 0x80, 4) && back == b);
    // A write through one address is a write mark for readers of the other.
    {
        gw::MarkPass pass;
        pass.begin();
        std::vector<uint64_t> none;
        CHECK(pass.take(S, 4 * k64K, &none));
        pass.begin();
        CHECK(gw::copy_to_guest(S + 3 * k64K + 0x10, &a, 4));
        std::vector<uint64_t> marked;
        CHECK(pass.take(S, k64K, &marked) && (marked == std::vector<uint64_t>{0}));
    }
    // Unmapping the page's first address: the other keeps showing its bytes.
    const uint64_t first[] = {S};
    const uint64_t zero[] = {0};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(first, 1, zero) == 1);
    CHECK(gw::copy_from_guest(&back, S + 3 * k64K + 0x40, 4) && back == a);
    CHECK(gw::copy_from_guest(&back, S + 3 * k64K + 0x80, 4) && back == b);
    // ... and mapping it back makes slot 0 its address again, still one page.
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(first, 1, &pfn[0]) == 1);
    CHECK(gw::copy_to_guest(S + 0x40, &b, 4));
    CHECK(gw::copy_from_guest(&back, S + 3 * k64K + 0x40, 4) && back == b);

    // A page in the pool view (arena memory) mapped again in the mirrored window: the same bytes.
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, 1, &pfn[1]) == pool);
    const uint64_t at2[] = {S + 8 * k64K};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at2, 1, &pfn[1]) == 1);
    CHECK(gw::copy_to_guest(S + 8 * k64K + 4, &a, 4));
    uint32_t pooled = 0;
    std::memcpy(&pooled, static_cast<uint8_t*>(pool) + 4, 4);
    CHECK(pooled == a);
    // Unmapping the alias leaves the pool view page alone, and the slot no longer shows it.
    const uint64_t zero1[] = {0};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(at2, 1, zero1) == 1);
    std::memcpy(&pooled, static_cast<uint8_t*>(pool) + 4, 4);
    CHECK(pooled == a);

    CHECK(xmem_virtual_free(second));
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(gw::alias_slot_count() == 0);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// R40: under the window model, XMem map/unmap from many threads at once (plain slots do their
// data work outside the XMem lock): a mirrored physical reservation's disjoint slots keep every
// thread's bytes, while threads fighting over the same slots and pages - some in the translated
// CPU window, which take the locked path, next to the in-flight ones - leave every page's bytes
// intact and the accounting balanced.
void test_xmem_concurrent_map_unmap_in_the_window() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    constexpr int kThreads = 8;
    constexpr uint64_t kOwn = 4;
    constexpr uint64_t kShared = 3;
    constexpr uint64_t kPool = 6;
    constexpr int kRounds = 30;
    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    CHECK(cpu != nullptr && va_of(cpu) == W);
    const uint64_t slots = kThreads * kOwn + kShared + kPool;
    void* heap = pg6_xbox_XMemVirtualAlloc(nullptr, slots * k64K, 0x20402000u, 0x23u, kCpuProtect);
    const uint64_t H = va_of(heap);
    CHECK(heap != nullptr && H >= gw::kRuntimeRangeBase);
    auto host = [&](uint64_t slot) { return static_cast<uint8_t*>(gw::runtime_range_host(H + slot * k64K)); };
    auto map = [](uint64_t va, uint64_t page) {
        const uint64_t at[] = {va};
        const uint64_t pg[] = {page};
        return pg6_xbox_XMemMapPhysicalPagesScatter(at, 1, pg) == 1;
    };
    size_t n = kThreads * kOwn + kPool;
    std::vector<uint64_t> pfn(n);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &n, pfn.data()) == 1);
    const uint64_t* pool = pfn.data() + kThreads * kOwn;
    const uint64_t pool_slot = kThreads * kOwn + kShared;
    for (uint64_t p = 0; p < kPool; ++p) {
        CHECK(map(H + (pool_slot + p) * k64K, pool[p]));
        std::memset(host(pool_slot + p), static_cast<int>(0xA0 + p), k64K);
        CHECK(map(H + (pool_slot + p) * k64K, 0));
    }
    std::atomic<int> bad{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            for (int r = 0; r < kRounds; ++r) {
                for (uint64_t k = 0; k < kOwn; ++k) {
                    const uint64_t s = t * kOwn + k;
                    const auto mark = static_cast<uint8_t>(t * 31 + r * 7 + k);
                    if (!map(H + s * k64K, pfn[s])) {
                        ++bad;
                        continue;
                    }
                    host(s)[r * 97 + k] = mark;
                    map(H + s * k64K, 0);
                    map(H + s * k64K, pfn[s]);
                    bad += host(s)[r * 97 + k] == mark ? 0 : 1;
                    map(H + s * k64K, 0);
                }
                // A shared slot of the reservation, or one of the translated CPU window.
                const uint64_t i = static_cast<uint64_t>(t + r) % kShared;
                const uint64_t va = (r % 3) == 0 ? W + i * k64K : H + (kThreads * kOwn + i) * k64K;
                bad += map(va, pool[static_cast<uint64_t>(t * 5 + r) % kPool]) ? 0 : 1;
                if ((r & 1) != 0) {
                    map(va, 0);
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    CHECK(bad.load() == 0);
    for (uint64_t i = 0; i < kShared; ++i) {
        map(W + i * k64K, 0);
        map(H + (kThreads * kOwn + i) * k64K, 0);
    }
    Pg6XMemWorkingSetStats stats{};
    CHECK(pg6_xbox_XMemGetWorkingSetStatistics(&stats) == gdk::S_OK_HR);
    CHECK(stats.live_virtual_mappings == 0 && stats.mapped_physical_bytes == 0);
    for (int t = 0; t < kThreads; ++t) {
        for (uint64_t k = 0; k < kOwn; ++k) {
            const uint64_t s = t * kOwn + k;
            CHECK(map(H + s * k64K, pfn[s]));
            for (int r = 0; r < kRounds; ++r) {
                CHECK(host(s)[r * 97 + k] == static_cast<uint8_t>(t * 31 + r * 7 + k));
            }
        }
    }
    for (uint64_t p = 0; p < kPool; ++p) {
        CHECK(map(H + (pool_slot + p) * k64K, pool[p]));
        const uint8_t* b = host(pool_slot + p);
        CHECK(b[0] == 0xA0 + p && b[k64K / 2] == 0xA0 + p && b[k64K - 1] == 0xA0 + p);
    }
    CHECK(xmem_virtual_free(heap));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(pfn.size(), pfn.data()) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Rank #2 regression: mirrored reservations and alias slots in [kRuntimeRangeBase, kWindowBase +
// kWindowMaxSize) must maintain contiguous runs (split_pairs == 0) under --contiguous-runs and
// report impossible adjacent aliases instead of silently violating the lifter contract.
void test_xmem_mirrored_alias_contiguity_zero_split_pairs() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    void* committed = pg6_xbox_XMemVirtualAlloc(nullptr, 4 * k64K, 0x20003000u, 0x183u, kCpuProtect);
    void* phys_heap = pg6_xbox_XMemVirtualAlloc(nullptr, 8 * k64K, kWindowType, 0x23u, kCpuProtect);
    void* second = pg6_xbox_XMemVirtualAlloc(nullptr, GiB, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr && committed != nullptr && phys_heap != nullptr && second != nullptr);
    const uint64_t H = va_of(phys_heap);
    const uint64_t S = va_of(second);
    CHECK(H >= gw::kRuntimeRangeBase && S >= gw::kRuntimeRangeBase);

    constexpr size_t kPool = 48;
    size_t count = kPool;
    uint64_t pfn[kPool] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn) == pool);
    auto* pool_bytes = static_cast<uint8_t*>(pool);
    for (size_t p = 0; p < kPool; ++p) {
        std::memset(pool_bytes + p * k64K, static_cast<int>(0x20 + p), k64K);
    }

    // Separate physical pages mapped into `phys_heap` (fresh homes, contiguous in arena).
    size_t hcount = 2;
    uint64_t hpfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &hcount, hpfn) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPages(phys_heap, 2, hpfn) == phys_heap);

    // Map a live blocker right after pool page 5 in primary window W so mapping an adjacent alias
    // in `second` forces `relocate_run_locked` on mirrored alias slots too.
    const uint64_t block_va[] = {W + 100 * k64K};
    const uint64_t block_pg[] = {pfn[6]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(block_va, 1, block_pg) == 1);

    // Map out-of-order pool pages into adjacent slots of the mirrored second CPU window `S`:
    // S + 10*64K <- pfn[5], S + 11*64K <- pfn[19], S + 12*64K <- pfn[2].
    // Also map pfn[30] at an isolated slot in W and then into an adjacent run in S.
    const uint64_t iso_va[] = {W + 200 * k64K};
    const uint64_t iso_pg[] = {pfn[30]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(iso_va, 1, iso_pg) == 1);

    const uint64_t s_vas[] = {S + 10 * k64K, S + 11 * k64K, S + 12 * k64K, S + 13 * k64K};
    const uint64_t s_pgs[] = {pfn[5], pfn[19], pfn[2], pfn[30]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(s_vas, 4, s_pgs) == 1);

    CHECK(g_violation == 0);
    const XMemWindowContiguity c = xmem_window_contiguity();
    const gw::Stats ws = gw::stats();
    CHECK(c.run_breaks == 0);
    CHECK(c.run_relocations >= 1);
    CHECK(ws.split_pairs == 0);

    // Contiguous direct host pointer spans all 4 alias slots with exact expected bytes.
    const auto* run = static_cast<const uint8_t*>(gw::contiguous(S + 10 * k64K, 4 * k64K));
    CHECK(run != nullptr);
    if (run != nullptr) {
        CHECK(run[0] == 0x25 && run[k64K - 1] == 0x25);
        CHECK(run[k64K] == 0x20 + 19 && run[2 * k64K - 1] == 0x20 + 19);
        CHECK(run[2 * k64K] == 0x22 && run[3 * k64K - 1] == 0x22);
        CHECK(run[3 * k64K] == 0x20 + 30 && run[4 * k64K - 1] == 0x20 + 30);
    }
    // Isolated slot in W still points to pfn[30]'s bytes after relocation.
    uint8_t b = 0;
    CHECK(gw::copy_from_guest(&b, W + 200 * k64K + 123, 1) && b == 0x20 + 30);

    // Impossible adjacent self-alias in a mirrored reservation (>= kRuntimeRangeBase) must record
    // a run_break without triggering a fatal contiguity_violation (real games mix primary and
    // alias/2 MiB pages in mirrored reservations).
    const uint64_t bad_va[] = {S + 14 * k64K};
    const uint64_t bad_pg[] = {pfn[30]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(bad_va, 1, bad_pg) == 1);
    CHECK(g_violation == 0);
    CHECK(xmem_window_contiguity().run_breaks == 1);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(second));
    CHECK(xmem_virtual_free(phys_heap));
    CHECK(xmem_virtual_free(committed));
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn) == 1);
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, hpfn) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Rank #1 regression (readers): relocating a live mapped run under --contiguous-runs must never
// overwrite live mapped frames in place or expose torn/wrong-page bytes to concurrent readers
// scanning across 64 KiB boundaries with cached window-table deltas.
void test_xmem_concurrent_relocation_no_torn_reads() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr);

    constexpr size_t kPool = 128;
    size_t count = kPool;
    uint64_t pfn[kPool] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn) == pool);

    // Stamp each pool page with unique 64-bit words; page 0 starts with 'PSIN' like a PSO buffer.
    auto* pool_bytes = static_cast<uint8_t*>(pool);
    auto expected_word = [](size_t page_idx, size_t word_idx) -> uint64_t {
        if (page_idx == 0 && word_idx == 0) {
            return 0xA5A5A5A54E495350ull;  // "PSIN" + tag
        }
        return (static_cast<uint64_t>(page_idx + 1) << 32) | static_cast<uint64_t>(word_idx * 0x9E37u + 1u);
    };
    constexpr size_t kWordsPerPage = k64K / sizeof(uint64_t);
    for (size_t p = 0; p < kPool; ++p) {
        auto* words = reinterpret_cast<uint64_t*>(pool_bytes + p * k64K);
        for (size_t w = 0; w < kWordsPerPage; ++w) {
            words[w] = expected_word(p, w);
        }
    }

    // Live 2-page run [W + 16*k64K, W + 18*k64K) holding pages 0 and 1.
    const uint64_t run_va = W + 16 * k64K;
    const uint64_t init_vas[] = {run_va, run_va + k64K};
    const uint64_t init_pgs[] = {pfn[0], pfn[1]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(init_vas, 2, init_pgs) == 1);

    std::atomic<bool> stop{false};
    std::atomic<int> readers_ready{0};
    std::atomic<uint64_t> torn_reads{0};
    std::atomic<uint64_t> total_scans{0};
    // Mapping calls started by the relocation storm below. The readers run guest code (reader
    // epochs, os/reader_epochs.h), so a retired frame waits for them, except when the pool has no
    // free span left (reclaim pass 1, counted as forced): then a reader descheduled mid-scan on a
    // loaded CI VM can legitimately read a reused frame. Such a reclaim needs a mapping call that
    // started after the reader loaded its delta (the call that retired the frame cannot reuse it:
    // it was still a live member then), so a scan with no call started during it must be exact.
    std::atomic<uint64_t> mutations_started{0};
    std::atomic<uint64_t> overlapped_scans{0};
    constexpr int kReaders = 4;
    std::vector<std::thread> readers;
    for (int t = 0; t < kReaders; ++t) {
        readers.emplace_back([&] {
            const uint64_t slot0 = (run_va - W) >> gw::kSlotShift;
            const reader_epochs::GuestCodeScope online;
            readers_ready.fetch_add(1, std::memory_order_release);
            while (!stop.load(std::memory_order_relaxed)) {
                reader_epochs::quiesce();  // an import call between two scans
                // Simulate lifted --contiguous-runs code: load delta for slot0 once, then read
                // straight across the 64 KiB boundary into slot1 without a straddle check.
                const uint64_t seq0 = mutations_started.load(std::memory_order_seq_cst);
                const uint64_t delta = static_cast<uint64_t>(
                    std::atomic_ref<int64_t>(__playgta6_window_table[slot0]).load(std::memory_order_acquire));
                if (delta == gw::kTrapDelta) {
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                // A mismatch counts only when no mapping call started during the scan (see above).
                const auto report_mismatch = [&] {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (mutations_started.load(std::memory_order_seq_cst) != seq0) {
                        overlapped_scans.fetch_add(1, std::memory_order_relaxed);
                        return false;
                    }
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                    return true;
                };
                const auto* words = reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(run_va + delta));
                bool mismatch = false;
                for (size_t i = 0; i < 2 * kWordsPerPage && !mismatch; i += 17) {
                    const size_t p = i / kWordsPerPage;
                    const size_t w = i % kWordsPerPage;
                    mismatch = words[i] != expected_word(p, w);
                }
                if (mismatch) {
                    if (report_mismatch()) {
                        return;
                    }
                    continue;
                }
                // Also verify the exact 64 KiB straddle word.
                uint64_t straddle = 0;
                std::memcpy(&straddle,
                            reinterpret_cast<const uint8_t*>(words) + k64K - 4,
                            sizeof(straddle));
                uint64_t expect_straddle = 0;
                const uint64_t last_p0 = expected_word(0, kWordsPerPage - 1);
                const uint64_t first_p1 = expected_word(1, 0);
                std::memcpy(&expect_straddle, reinterpret_cast<const uint8_t*>(&last_p0) + 4, 4);
                std::memcpy(reinterpret_cast<uint8_t*>(&expect_straddle) + 4, &first_p1, 4);
                if (straddle != expect_straddle) {
                    if (report_mismatch()) {
                        return;
                    }
                    continue;
                }
                total_scans.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    // Ensure all reader threads are actively scanning before starting the relocation storm.
    while (readers_ready.load(std::memory_order_acquire) < kReaders ||
           total_scans.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
    }

    // Repeatedly force relocate_run_locked on the live run [run_va, run_va + 2*k64K):
    // pin the pool frame right after run_va + k64K by mapping whatever pool page lives there into
    // a separate live window slot, then map a 3rd page at run_va + 2*k64K (forcing full run
    // relocation), then unmap the 3rd page and the blocker.
    const uint64_t blocker_slot = W + 64 * k64K;
    const uint64_t third_slot = run_va + 2 * k64K;
    const uint64_t unmap_zero[] = {0};
    const auto map_one = [&](const uint64_t* va, const uint64_t* pg) {
        mutations_started.fetch_add(1, std::memory_order_seq_cst);
        return pg6_xbox_XMemMapPhysicalPagesScatter(va, 1, pg);
    };
    constexpr size_t kRelocationRounds = 32;
    for (size_t r = 0; r < kRelocationRounds; ++r) {
        // Find which pool page currently sits right after `run_va + k64K` and pin it in blocker_slot.
        const auto* h1 = static_cast<const uint8_t*>(gw::slot_host(run_va + k64K));
        CHECK(h1 != nullptr);
        const size_t next_pool_idx = static_cast<size_t>((h1 - pool_bytes) / k64K) + 1;
        if (next_pool_idx < kPool) {
            // Map all non-member pages around next_pool_idx? No, mapping the single page owning
            // next_pool_idx makes place_at_locked fail and forces relocate_run_locked.
            // Determine which pfn owns pool + next_pool_idx * k64K from its stamped word!
            uint64_t stamped = 0;
            std::memcpy(&stamped, pool_bytes + next_pool_idx * k64K + 8, sizeof(stamped));
            const size_t owner_idx = static_cast<size_t>((stamped >> 32) - 1);
            if (owner_idx >= 2 && owner_idx < kPool) {
                const uint64_t bpg = pfn[owner_idx];
                CHECK(map_one(&blocker_slot, &bpg) == 1);
            }
        }
        const uint64_t third_pg = pfn[2 + (r % 20)];
        if (gw::slot_host(blocker_slot) != nullptr) {
            uint64_t b_word = 0;
            std::memcpy(&b_word, static_cast<const uint8_t*>(gw::slot_host(blocker_slot)) + 8, sizeof(b_word));
            const size_t b_idx = static_cast<size_t>((b_word >> 32) - 1);
            const uint64_t use_pg = (b_idx == 2 + (r % 20)) ? pfn[30 + (r % 20)] : third_pg;
            CHECK(map_one(&third_slot, &use_pg) == 1);
        } else {
            CHECK(map_one(&third_slot, &third_pg) == 1);
        }
        CHECK(map_one(&third_slot, unmap_zero) == 1);
        CHECK(map_one(&blocker_slot, unmap_zero) == 1);
    }

    stop.store(true, std::memory_order_release);
    for (auto& th : readers) {
        th.join();
    }

    const XMemWindowContiguity c = xmem_window_contiguity();
    const gw::Stats ws = gw::stats();
    std::printf("  concurrent relocation: %llu clean scans, %llu mismatches overlapping a mapping call\n",
                static_cast<unsigned long long>(total_scans.load()),
                static_cast<unsigned long long>(overlapped_scans.load()));
    CHECK(torn_reads.load() == 0);
    CHECK(total_scans.load() > 0);
    CHECK(c.run_relocations >= 16);
    CHECK(c.run_breaks == 0);
    CHECK(g_violation == 0);
    CHECK(ws.split_pairs == 0);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Rank #1 regression (concurrent host writers): relocating a live run while another thread holds a
// writable Buffers in-place view must wait for the write to finish so zero bytes are lost into a
// retired frame.
void test_xmem_concurrent_write_pin_and_relocation() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr);

    constexpr size_t kPool = 32;
    size_t count = kPool;
    uint64_t pfn[kPool] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn) == pool);

    const uint64_t run_va = W + 8 * k64K;
    const uint64_t init_vas[] = {run_va, run_va + k64K, W + 40 * k64K};
    const uint64_t init_pgs[] = {pfn[0], pfn[1], pfn[2]};  // pfn[2] blocks pool frame 2!
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(init_vas, 3, init_pgs) == 1);

    std::atomic<bool> pinned{false};
    std::atomic<bool> copied{false};
    std::vector<uint8_t> payload(2 * k64K);
    payload[0] = 'P';
    payload[1] = 'S';
    payload[2] = 'I';
    payload[3] = 'N';
    for (size_t i = 4; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 29u + 13u) & 0xFFu);
    }

    std::thread writer([&] {
        gw::Buffers bufs;
        void* dst = bufs.range(run_va, payload.size(), true);
        CHECK(dst != nullptr && bufs.bounce_count() == 0);
        pinned.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (dst != nullptr) {
            std::memcpy(dst, payload.data(), payload.size());
        }
        // Set BEFORE the pin is released: the remap may only return after this point.
        copied.store(true, std::memory_order_release);
        bufs.finish();
    });

    while (!pinned.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    // Map a 3rd page adjacent to `run_va + k64K`: must relocate [run_va, run_va + 3*k64K), and
    // must wait for `writer`'s WritePin before copying & switching frames!
    const uint64_t third_va = run_va + 2 * k64K;
    const uint64_t third_pg = pfn[10];
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&third_va, 1, &third_pg) == 1);
    // The remap returns only once the pin is released, which happens after the copy completed.
    // (Checking "writer thread fully finished" here would race with the thread's tail after finish().)
    CHECK(copied.load(std::memory_order_acquire));
    writer.join();

    // Every byte written by `writer` must be intact in the relocated run!
    std::vector<uint8_t> back(payload.size(), 0);
    CHECK(gw::copy_from_guest(back.data(), run_va, back.size()));
    CHECK(back == payload);
    const XMemWindowContiguity c = xmem_window_contiguity();
    CHECK(c.run_relocations >= 1 && c.run_breaks == 0 && g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    const gw::PinDiagnostics pdiag = gw::pin_diagnostics();
    CHECK(pdiag.active_write_pins == 0);
    CHECK(pdiag.suspended_write_pins == 0);
    CHECK(pdiag.pin_waiters == 0);
    CHECK(pdiag.pin_wait_count >= 1);
    CHECK(pdiag.max_pin_wait_ms > 0.0);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Regression (overnight_diag_v7 P0): blocking Win32 sync waits on locks/CVs/InitOnce inside
// guest_window (marshaled via writable Buffers::range -> WritePin) must suspend their thread's
// WritePins while blocked and preserve canonical guest-VA identity + re-translate after relocation
// so concurrent XMemMapPhysicalPages run relocations never deadlock and never write retired frames.
void test_xmem_blocking_sync_waits_do_not_deadlock_relocation() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr);

    constexpr size_t kPool = 64;
    size_t count = kPool;
    uint64_t pfn[kPool] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn) == pool);

    // Map 2 pages at run_va; each force_relocate() maps a distant page 2 slots past the run's tail
    // and then bridges the gap between them, so sides_line_up is always false and
    // keep_window_run_locked deterministically relocates the entire run to fresh frames.
    const uint64_t run_va = W + 16 * k64K;
    const uint64_t init_vas[] = {run_va, run_va + k64K};
    const uint64_t init_pgs[] = {pfn[0], pfn[1]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(init_vas, 2, init_pgs) == 1);

    uint64_t next_slot_idx = 2;
    size_t next_pfn_idx = 10;
    auto force_relocate = [&]() {
        const void* before = gw::slot_host(run_va);
        const uint64_t bridge_va = run_va + next_slot_idx * k64K;
        const uint64_t right_va = run_va + (next_slot_idx + 1) * k64K;
        next_slot_idx += 2;
        const uint64_t right_pg = pfn[next_pfn_idx++];
        const uint64_t bridge_pg = pfn[next_pfn_idx++];
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&right_va, 1, &right_pg) == 1);
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&bridge_va, 1, &bridge_pg) == 1);
        CHECK(gw::slot_host(run_va) != before);
    };

    auto wait_for_suspended_pins = [](uint32_t min_suspended) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            const gw::PinDiagnostics d = gw::pin_diagnostics();
            if (d.suspended_write_pins >= min_suspended && d.active_write_pins == 0) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };

    const uint64_t cs_va = run_va + 0x100;
    const uint64_t cv_cs_va = run_va + 0x200;
    const uint64_t srw_va = run_va + 0x300;
    const uint64_t cv_srw_va = run_va + 0x380;
    const uint64_t once_va = run_va + 0x400;
    const uint64_t once_ctx_va = run_va + 0x480;

    // 1. Contended EnterCriticalSection while holding a Buffers WritePin + relocation by lock owner.
    {
        auto* cs0 = static_cast<Pg6CriticalSection*>(gw::translate(cs_va));
        CHECK(cs0 != nullptr);
        pg6_win32_initialize_critical_section(cs0);
        pg6_win32_enter_critical_section(cs0);

        std::atomic<int32_t> observed_recursion{0};
        std::thread waiter([&] {
            gw::Buffers bufs;
            auto* cs = static_cast<Pg6CriticalSection*>(
                bufs.range(cs_va, sizeof(Pg6CriticalSection), true));
            CHECK(cs != nullptr && bufs.bounce_count() == 0);
            pg6_win32_enter_critical_section(cs);
            // Must have updated the *current* relocated frame, not the stale retired one!
            auto* cur = static_cast<Pg6CriticalSection*>(gw::translate(cs_va));
            CHECK(cur != nullptr);
            observed_recursion.store(cur->recursion_count, std::memory_order_release);
            pg6_win32_leave_critical_section(cur);
            bufs.finish();
        });

        CHECK(wait_for_suspended_pins(1));
        force_relocate();  // Previously deadlocked permanently waiting on waiter's WritePin!
        auto* cs1 = static_cast<Pg6CriticalSection*>(gw::translate(cs_va));
        CHECK(cs1 != nullptr && cs1 != cs0);
        pg6_win32_leave_critical_section(cs1);
        waiter.join();
        CHECK(observed_recursion.load(std::memory_order_acquire) == 1);
        pg6_win32_delete_critical_section(static_cast<Pg6CriticalSection*>(gw::translate(cs_va)));
    }

    // 2. SleepConditionVariableCS with 2 Buffers WritePins (cv + cs) + relocation + Wake on new frame.
    {
        auto* cs0 = static_cast<Pg6CriticalSection*>(gw::translate(cs_va));
        auto* cv0 = static_cast<Pg6ConditionVariable*>(gw::translate(cv_cs_va));
        pg6_win32_initialize_critical_section(cs0);
        pg6_win32_initialize_condition_variable(cv0);

        std::atomic<bool> ready{false};
        std::atomic<bool> woke_ok{false};
        std::atomic<int32_t> recursion_after_wake{0};
        std::thread waiter([&] {
            gw::Buffers bufs;
            auto* cv = static_cast<Pg6ConditionVariable*>(
                bufs.range(cv_cs_va, sizeof(Pg6ConditionVariable), true));
            auto* cs = static_cast<Pg6CriticalSection*>(
                bufs.range(cs_va, sizeof(Pg6CriticalSection), true));
            CHECK(cv != nullptr && cs != nullptr && bufs.bounce_count() == 0);
            pg6_win32_enter_critical_section(cs);
            while (!ready.load(std::memory_order_acquire)) {
                const int32_t ok = pg6_win32_sleep_condition_variable_cs(cv, cs, win32::INFINITE_TIMEOUT);
                CHECK(ok == 1);
            }
            auto* cur_cs = static_cast<Pg6CriticalSection*>(gw::translate(cs_va));
            CHECK(cur_cs != nullptr);
            recursion_after_wake.store(cur_cs->recursion_count, std::memory_order_release);
            woke_ok.store(true, std::memory_order_release);
            pg6_win32_leave_critical_section(cur_cs);
            bufs.finish();
        });

        CHECK(wait_for_suspended_pins(2));
        force_relocate();
        auto* cs1 = static_cast<Pg6CriticalSection*>(gw::translate(cs_va));
        auto* cv1 = static_cast<Pg6ConditionVariable*>(gw::translate(cv_cs_va));
        pg6_win32_enter_critical_section(cs1);
        ready.store(true, std::memory_order_release);
        pg6_win32_leave_critical_section(cs1);
        pg6_win32_wake_condition_variable(cv1);
        waiter.join();
        CHECK(woke_ok.load(std::memory_order_acquire));
        CHECK(recursion_after_wake.load(std::memory_order_acquire) == 1);
        pg6_win32_delete_critical_section(static_cast<Pg6CriticalSection*>(gw::translate(cs_va)));
    }

    // 3. SleepConditionVariableSRW with 2 Buffers WritePins (cv + srw) + relocation + WakeAll.
    {
        auto* srw0 = static_cast<Pg6SrwLock*>(gw::translate(srw_va));
        auto* cv0 = static_cast<Pg6ConditionVariable*>(gw::translate(cv_srw_va));
        pg6_win32_initialize_srw_lock(srw0);
        pg6_win32_initialize_condition_variable(cv0);

        std::atomic<bool> ready{false};
        std::atomic<bool> woke_ok{false};
        std::thread waiter([&] {
            gw::Buffers bufs;
            auto* cv = static_cast<Pg6ConditionVariable*>(
                bufs.range(cv_srw_va, sizeof(Pg6ConditionVariable), true));
            auto* srw = static_cast<Pg6SrwLock*>(bufs.range(srw_va, sizeof(Pg6SrwLock), true));
            CHECK(cv != nullptr && srw != nullptr && bufs.bounce_count() == 0);
            pg6_win32_acquire_srw_lock_exclusive(srw);
            while (!ready.load(std::memory_order_acquire)) {
                const int32_t ok =
                    pg6_win32_sleep_condition_variable_srw(cv, srw, win32::INFINITE_TIMEOUT, 0);
                CHECK(ok == 1);
            }
            woke_ok.store(true, std::memory_order_release);
            pg6_win32_release_srw_lock_exclusive(
                static_cast<Pg6SrwLock*>(gw::translate(srw_va)));
            bufs.finish();
        });

        CHECK(wait_for_suspended_pins(2));
        force_relocate();
        auto* srw1 = static_cast<Pg6SrwLock*>(gw::translate(srw_va));
        auto* cv1 = static_cast<Pg6ConditionVariable*>(gw::translate(cv_srw_va));
        pg6_win32_acquire_srw_lock_exclusive(srw1);
        ready.store(true, std::memory_order_release);
        pg6_win32_release_srw_lock_exclusive(srw1);
        pg6_win32_wake_all_condition_variable(cv1);
        waiter.join();
        CHECK(woke_ok.load(std::memory_order_acquire));
    }

    // 4. InitOnceExecuteOnce (runner + waiter both holding Buffers WritePins) + relocation.
    {
        auto* once0 = static_cast<Pg6InitOnce*>(gw::translate(once_va));
        once0->ptr = 0;
        const Pg6Handle gate = win32::CreateEventA(nullptr, true, false, nullptr);
        CHECK(gate != 0);

        struct InitParam {
            Pg6Handle gate = 0;
            std::atomic<bool> entered{false};
        } param{gate};

        auto init_fn = [](Pg6InitOnce*, void* p, void** ctx_out) -> int32_t {
            auto* ip = static_cast<InitParam*>(p);
            ip->entered.store(true, std::memory_order_release);
            win32::WaitForSingleObject(ip->gate, win32::INFINITE_TIMEOUT);
            *ctx_out = reinterpret_cast<void*>(static_cast<uintptr_t>(0x12340u));
            return 1;
        };

        std::atomic<int32_t> r1{0};
        std::atomic<int32_t> r2{0};
        std::thread runner([&] {
            gw::Buffers bufs;
            auto* once = static_cast<Pg6InitOnce*>(bufs.range(once_va, sizeof(Pg6InitOnce), true));
            auto* ctx = static_cast<void**>(bufs.range(once_ctx_va, sizeof(void*), true));
            r1.store(pg6_win32_init_once_execute_once(once, init_fn, &param, ctx),
                     std::memory_order_release);
            bufs.finish();
        });

        while (!param.entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        std::atomic<uintptr_t> waiter_ctx{0};
        std::thread waiter([&] {
            gw::Buffers bufs;
            auto* once = static_cast<Pg6InitOnce*>(bufs.range(once_va, sizeof(Pg6InitOnce), true));
            void* ctx_local = nullptr;
            r2.store(pg6_win32_init_once_execute_once(once, init_fn, &param, &ctx_local),
                     std::memory_order_release);
            waiter_ctx.store(reinterpret_cast<uintptr_t>(ctx_local), std::memory_order_release);
            bufs.finish();
        });

        // runner holds 2 suspended pins (once + ctx), waiter holds 1 suspended pin (once).
        CHECK(wait_for_suspended_pins(3));
        force_relocate();
        CHECK(win32::SetEvent(gate));
        runner.join();
        waiter.join();
        CHECK(r1.load(std::memory_order_acquire) == 1);
        CHECK(r2.load(std::memory_order_acquire) == 1);
        CHECK(waiter_ctx.load(std::memory_order_acquire) == 0x12340u);
        auto* once_cur = static_cast<Pg6InitOnce*>(gw::translate(once_va));
        CHECK(once_cur != nullptr && once_cur->ptr == (0x12340u | 2u));
        void* written_ctx = nullptr;
        CHECK(gw::copy_from_guest(&written_ctx, once_ctx_va, sizeof(written_ctx)));
        CHECK(reinterpret_cast<uintptr_t>(written_ctx) == 0x12340u);
        CHECK(win32::CloseHandle(gate));
    }

    const gw::PinDiagnostics final_diag = gw::pin_diagnostics();
    CHECK(final_diag.active_write_pins == 0);
    CHECK(final_diag.suspended_write_pins == 0);
    CHECK(final_diag.pin_waiters == 0);
    CHECK(final_diag.pin_wait_count == 0);  // none of the relocations blocked on suspended pins!
    const XMemWindowContiguity c = xmem_window_contiguity();
    CHECK(c.run_relocations >= 4 && c.run_breaks == 0 && g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Regression (overnight_diag_v8 audit): when a CRITICAL_SECTION, SRWLOCK, CONDITION_VARIABLE, or
// INIT_ONCE straddles two non-contiguous 64 KiB guest_window slots, Buffers::range_window allocates
// thread-private heap Bounce copies. resolve_window_va() must resolve active thread-local bounce
// pointers to their canonical guest window VA so cross-thread synchronization never hashes distinct
// heap pointers or suffers lost wakeups / deadlocks.
void test_split_page_bounce_buffers_sync_primitives_resolve_canonical_va() {
    gw::reset_for_testing();
    gw::set_enabled(true);

    // Allocate 8 host 64 KiB pages and map pairs out of host order so every adjacent slot pair is
    // guaranteed non-contiguous (forcing Buffers::range_window to allocate Bounce copies).
    constexpr size_t kPages = 8;
    std::vector<uint8_t> backing((kPages + 1) * k64K, 0);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(backing.data());
    uint8_t* aligned = reinterpret_cast<uint8_t*>((raw + k64K - 1) & ~(k64K - 1));
    auto page = [&](size_t idx) { return aligned + idx * k64K; };

    const uint64_t slot0 = W + 0 * k64K;
    const uint64_t slot1 = W + 1 * k64K;
    const uint64_t slot2 = W + 2 * k64K;
    const uint64_t slot3 = W + 3 * k64K;
    const uint64_t slot4 = W + 4 * k64K;
    const uint64_t slot5 = W + 5 * k64K;
    const uint64_t slot6 = W + 6 * k64K;
    const uint64_t slot7 = W + 7 * k64K;
    CHECK(gw::map_slot(slot0, page(2)));
    CHECK(gw::map_slot(slot1, page(0)));
    CHECK(gw::map_slot(slot2, page(3)));
    CHECK(gw::map_slot(slot3, page(1)));
    CHECK(gw::map_slot(slot4, page(6)));
    CHECK(gw::map_slot(slot5, page(4)));
    CHECK(gw::map_slot(slot6, page(7)));
    CHECK(gw::map_slot(slot7, page(5)));

    // 40-byte CRITICAL_SECTION (8-byte aligned) straddling slot0/slot1;
    // 8-byte CONDITION_VARIABLE straddling slot2/slot3;
    // 8-byte SRWLOCK straddling slot4/slot5;
    // 64-byte struct containing an 8-byte-aligned INIT_ONCE straddling slot6/slot7.
    const uint64_t cs_va = slot1 - 16;
    const uint64_t cv_va = slot3 - 4;
    const uint64_t srw_va = slot5 - 4;
    const uint64_t once_struct_va = slot7 - 32;
    const uint64_t once_va = once_struct_va + 8;  // 8-byte aligned inside split-page struct

    CHECK(gw::contiguous(cs_va, sizeof(Pg6CriticalSection)) == nullptr);
    CHECK(gw::contiguous(cv_va, sizeof(Pg6ConditionVariable)) == nullptr);
    CHECK(gw::contiguous(srw_va, sizeof(Pg6SrwLock)) == nullptr);
    CHECK(gw::contiguous(once_struct_va, 64) == nullptr);

    // 1. Two threads simultaneously holding thread-private Bounce copies must resolve to the exact
    // same canonical guest window VA via resolve_window_va() and guest_address().
    {
        std::atomic<bool> ready_a{false};
        std::atomic<bool> ready_b{false};
        std::atomic<uintptr_t> ptr_cs_a{0};
        std::atomic<uintptr_t> ptr_cs_b{0};
        std::atomic<uintptr_t> ptr_cv_a{0};
        std::atomic<uintptr_t> ptr_cv_b{0};

        auto probe = [&](std::atomic<bool>& my_ready,
                         std::atomic<bool>& other_ready,
                         std::atomic<uintptr_t>& my_cs_ptr,
                         std::atomic<uintptr_t>& my_cv_ptr) {
            gw::Buffers bufs;
            void* cs_p = bufs.range(cs_va, sizeof(Pg6CriticalSection), true);
            void* cv_p = bufs.range(cv_va, sizeof(Pg6ConditionVariable), true);
            CHECK(cs_p != nullptr && cv_p != nullptr && bufs.bounce_count() == 2);
            bool is_bounce = false;
            CHECK(gw::resolve_window_va(cs_p, &is_bounce) == cs_va && is_bounce);
            my_cs_ptr.store(reinterpret_cast<uintptr_t>(cs_p), std::memory_order_release);
            my_cv_ptr.store(reinterpret_cast<uintptr_t>(cv_p), std::memory_order_release);
            my_ready.store(true, std::memory_order_release);
            while (!other_ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            is_bounce = false;
            CHECK(gw::resolve_window_va(cs_p, &is_bounce) == cs_va && is_bounce);
            CHECK(gw::canonical_sync_key(cs_p) == (cs_va | gw::kSyncKeyWindowTag));
            CHECK(gw::guest_address(cs_p) == cs_va);

            is_bounce = false;
            CHECK(gw::resolve_window_va(cv_p, &is_bounce) == cv_va && is_bounce);
            CHECK(gw::canonical_sync_key(cv_p) == (cv_va | gw::kSyncKeyWindowTag));
            CHECK(gw::guest_address(cv_p) == cv_va);

            // Interior byte offset resolves accurately; one-past-end does not match.
            const uint8_t* cs_bytes = static_cast<const uint8_t*>(cs_p);
            CHECK(gw::resolve_window_va(cs_bytes + 16) == cs_va + 16);
            CHECK(gw::guest_address(cs_bytes + 16) == cs_va + 16);
            CHECK(gw::resolve_window_va(cs_bytes + sizeof(Pg6CriticalSection)) == 0);

            bufs.finish();
            CHECK(gw::Buffers::active_bounce_guest_address(cs_p) == 0);
            CHECK(gw::resolve_window_va(cs_p) == 0);
            CHECK(gw::resolve_window_va(cv_p) == 0);
        };

        std::thread ta(probe, std::ref(ready_a), std::ref(ready_b), std::ref(ptr_cs_a), std::ref(ptr_cv_a));
        std::thread tb(probe, std::ref(ready_b), std::ref(ready_a), std::ref(ptr_cs_b), std::ref(ptr_cv_b));
        ta.join();
        tb.join();
        CHECK(ptr_cs_a.load() != 0 && ptr_cs_b.load() != 0 && ptr_cs_a.load() != ptr_cs_b.load());
        CHECK(ptr_cv_a.load() != 0 && ptr_cv_b.load() != 0 && ptr_cv_a.load() != ptr_cv_b.load());
    }

    // 2. Multi-threaded CRITICAL_SECTION + CONDITION_VARIABLE ping-pong where every Win32 call
    // marshals split-page guest VAs through a fresh Buffers Bounce copy (0 deadlocks, 0 lost wakes).
    {
        {
            gw::Buffers init_bufs;
            auto* cs = static_cast<Pg6CriticalSection*>(
                init_bufs.range(cs_va, sizeof(Pg6CriticalSection), true));
            auto* cv = static_cast<Pg6ConditionVariable*>(
                init_bufs.range(cv_va, sizeof(Pg6ConditionVariable), true));
            CHECK(init_bufs.bounce_count() == 2);
            pg6_win32_initialize_critical_section(cs);
            pg6_win32_initialize_condition_variable(cv);
            init_bufs.finish();
        }

        constexpr int kRounds = 200;
        constexpr uint32_t kWaitTimeoutMs = 5000;
        int turn = 0;
        int completed = 0;
        std::atomic<bool> in_cs{false};
        std::atomic<int> failures{0};

        auto enter_cs = [&]() {
            gw::Buffers b;
            auto* cs = static_cast<Pg6CriticalSection*>(b.range(cs_va, sizeof(Pg6CriticalSection), true));
            CHECK(b.bounce_count() == 1);
            pg6_win32_enter_critical_section(cs);
            b.finish();
        };
        auto leave_cs = [&]() {
            gw::Buffers b;
            auto* cs = static_cast<Pg6CriticalSection*>(b.range(cs_va, sizeof(Pg6CriticalSection), true));
            CHECK(b.bounce_count() == 1);
            pg6_win32_leave_critical_section(cs);
            b.finish();
        };
        auto sleep_cv = [&]() -> bool {
            gw::Buffers b;
            auto* cv = static_cast<Pg6ConditionVariable*>(
                b.range(cv_va, sizeof(Pg6ConditionVariable), true));
            auto* cs = static_cast<Pg6CriticalSection*>(b.range(cs_va, sizeof(Pg6CriticalSection), true));
            CHECK(b.bounce_count() == 2);
            const int32_t ok = pg6_win32_sleep_condition_variable_cs(cv, cs, kWaitTimeoutMs);
            b.finish();
            return ok == 1;
        };
        auto wake_cv = [&]() {
            gw::Buffers b;
            auto* cv = static_cast<Pg6ConditionVariable*>(
                b.range(cv_va, sizeof(Pg6ConditionVariable), true));
            CHECK(b.bounce_count() == 1);
            pg6_win32_wake_condition_variable(cv);
            b.finish();
        };

        std::thread consumer([&] {
            for (int r = 0; r < kRounds; ++r) {
                enter_cs();
                if (in_cs.exchange(true, std::memory_order_acq_rel)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                while (turn != r * 2 + 1) {
                    in_cs.store(false, std::memory_order_release);
                    if (!sleep_cv()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        leave_cs();
                        return;
                    }
                    if (in_cs.exchange(true, std::memory_order_acq_rel)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                ++completed;
                turn = r * 2 + 2;
                in_cs.store(false, std::memory_order_release);
                leave_cs();
                wake_cv();
            }
        });

        std::thread producer([&] {
            for (int r = 0; r < kRounds; ++r) {
                enter_cs();
                if (in_cs.exchange(true, std::memory_order_acq_rel)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                turn = r * 2 + 1;
                in_cs.store(false, std::memory_order_release);
                leave_cs();
                wake_cv();

                enter_cs();
                if (in_cs.exchange(true, std::memory_order_acq_rel)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                while (turn != r * 2 + 2) {
                    in_cs.store(false, std::memory_order_release);
                    if (!sleep_cv()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        leave_cs();
                        return;
                    }
                    if (in_cs.exchange(true, std::memory_order_acq_rel)) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (completed != r + 1) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                in_cs.store(false, std::memory_order_release);
                leave_cs();
            }
        });

        producer.join();
        consumer.join();
        CHECK(failures.load() == 0);
        CHECK(completed == kRounds);

        Pg6CriticalSection final_cs{};
        CHECK(gw::copy_from_guest(&final_cs, cs_va, sizeof(final_cs)));
        CHECK(final_cs.recursion_count == 0);
        CHECK(final_cs.owning_thread == 0);

        {
            gw::Buffers del_bufs;
            auto* cs = static_cast<Pg6CriticalSection*>(
                del_bufs.range(cs_va, sizeof(Pg6CriticalSection), true));
            pg6_win32_delete_critical_section(cs);
            del_bufs.finish();
        }
    }

    // 3. Split-page SRWLOCK + CONDITION_VARIABLE and split-page struct INIT_ONCE across two threads.
    {
        {
            gw::Buffers init_bufs;
            auto* srw = static_cast<Pg6SrwLock*>(init_bufs.range(srw_va, sizeof(Pg6SrwLock), true));
            auto* cv = static_cast<Pg6ConditionVariable*>(
                init_bufs.range(cv_va, sizeof(Pg6ConditionVariable), true));
            CHECK(init_bufs.bounce_count() == 2);
            pg6_win32_initialize_srw_lock(srw);
            pg6_win32_initialize_condition_variable(cv);
            init_bufs.finish();
        }

        constexpr int kSrwRounds = 60;
        int srw_state = 0;
        std::atomic<int> srw_failures{0};

        std::thread waiter([&] {
            for (int r = 0; r < kSrwRounds; ++r) {
                gw::Buffers b;
                auto* srw = static_cast<Pg6SrwLock*>(b.range(srw_va, sizeof(Pg6SrwLock), true));
                auto* cv = static_cast<Pg6ConditionVariable*>(
                    b.range(cv_va, sizeof(Pg6ConditionVariable), true));
                CHECK(b.bounce_count() == 2);
                pg6_win32_acquire_srw_lock_exclusive(srw);
                while (srw_state != r * 2 + 1) {
                    if (pg6_win32_sleep_condition_variable_srw(cv, srw, 5000, 0) != 1) {
                        srw_failures.fetch_add(1, std::memory_order_relaxed);
                        pg6_win32_release_srw_lock_exclusive(srw);
                        b.finish();
                        return;
                    }
                }
                srw_state = r * 2 + 2;
                pg6_win32_release_srw_lock_exclusive(srw);
                pg6_win32_wake_condition_variable(cv);
                b.finish();
            }
        });

        std::thread waker([&] {
            for (int r = 0; r < kSrwRounds; ++r) {
                gw::Buffers b;
                auto* srw = static_cast<Pg6SrwLock*>(b.range(srw_va, sizeof(Pg6SrwLock), true));
                auto* cv = static_cast<Pg6ConditionVariable*>(
                    b.range(cv_va, sizeof(Pg6ConditionVariable), true));
                CHECK(b.bounce_count() == 2);
                pg6_win32_acquire_srw_lock_exclusive(srw);
                srw_state = r * 2 + 1;
                pg6_win32_release_srw_lock_exclusive(srw);
                pg6_win32_wake_condition_variable(cv);

                pg6_win32_acquire_srw_lock_exclusive(srw);
                while (srw_state != r * 2 + 2) {
                    if (pg6_win32_sleep_condition_variable_srw(cv, srw, 5000, 0) != 1) {
                        srw_failures.fetch_add(1, std::memory_order_relaxed);
                        pg6_win32_release_srw_lock_exclusive(srw);
                        b.finish();
                        return;
                    }
                }
                pg6_win32_release_srw_lock_exclusive(srw);
                b.finish();
            }
        });

        waiter.join();
        waker.join();
        CHECK(srw_failures.load() == 0);
        CHECK(srw_state == kSrwRounds * 2);

        // InitOnce inside a split-page 64-byte bounce buffer: callback runs exactly once across two threads.
        std::atomic<int> init_calls{0};
        auto init_fn = [](Pg6InitOnce*, void* p, void** ctx_out) -> int32_t {
            auto* calls = static_cast<std::atomic<int>*>(p);
            calls->fetch_add(1, std::memory_order_acq_rel);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            *ctx_out = reinterpret_cast<void*>(static_cast<uintptr_t>(0x56780u));
            return 1;
        };
        std::atomic<uintptr_t> ctx_a{0};
        std::atomic<uintptr_t> ctx_b{0};
        auto run_once = [&](std::atomic<uintptr_t>& out_ctx) {
            gw::Buffers b;
            auto* raw_struct = static_cast<uint8_t*>(b.range(once_struct_va, 64, true));
            CHECK(raw_struct != nullptr && b.bounce_count() == 1);
            auto* once = reinterpret_cast<Pg6InitOnce*>(raw_struct + (once_va - once_struct_va));
            void* ctx = nullptr;
            CHECK(pg6_win32_init_once_execute_once(once, init_fn, &init_calls, &ctx) == 1);
            out_ctx.store(reinterpret_cast<uintptr_t>(ctx), std::memory_order_release);
            b.finish();
        };
        std::thread o1(run_once, std::ref(ctx_a));
        std::thread o2(run_once, std::ref(ctx_b));
        o1.join();
        o2.join();
        CHECK(init_calls.load() == 1);
        CHECK(ctx_a.load() == 0x56780u);
        CHECK(ctx_b.load() == 0x56780u);
        Pg6InitOnce final_once{};
        CHECK(gw::copy_from_guest(&final_once, once_va, sizeof(final_once)));
        CHECK(final_once.ptr == (0x56780u | 2u));
    }

    gw::reset_for_testing();
}

// Regression: mirrored reservations (>= kRuntimeRangeBase) can legitimately mix primary mappings
// with adjacent alias mappings (e.g. a page whose home lives in another reservation) under
// --contiguous-runs. That must record run_breaks without triggering a fatal contiguity_violation.
void test_xmem_mirrored_mixed_primary_and_alias_no_fatal_trap() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    void* mirror_a = pg6_xbox_XMemVirtualAlloc(nullptr, 64 * k64K, kWindowType, 0x23u, kCpuProtect);
    void* mirror_b = pg6_xbox_XMemVirtualAlloc(nullptr, 64 * k64K, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr && mirror_a != nullptr && mirror_b != nullptr);
    const uint64_t wa = va_of(mirror_a);
    const uint64_t wb = va_of(mirror_b);
    CHECK(wa >= gw::kRuntimeRangeBase && wb >= gw::kRuntimeRangeBase);

    size_t count = 2;
    uint64_t pfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn) == 1 && count == 2);

    // Map pfn[0] as a primary page in mirror_a, then alias it at mirror_b[0], and map pfn[1] as a
    // primary page right beside it at mirror_b[1] (non-adjacent host frames in a mirrored region).
    const uint64_t a0 = wa;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&a0, 1, &pfn[0]) == 1);
    const uint64_t b0 = wb;
    const uint64_t b1 = wb + k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&b0, 1, &pfn[0]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&b1, 1, &pfn[1]) == 1);

    // Must not trigger a fatal contiguity_violation on mirrored slots (>= kRuntimeRangeBase).
    CHECK(g_violation == 0);
    CHECK(xmem_window_contiguity().run_breaks >= 1);

    const uint32_t tag0 = 0x11223344u;
    const uint32_t tag1 = 0x55667788u;
    CHECK(gw::copy_to_guest(b0, &tag0, sizeof(tag0)));
    CHECK(gw::copy_to_guest(b1, &tag1, sizeof(tag1)));
    uint32_t read_a0 = 0;
    uint32_t read_b1 = 0;
    CHECK(gw::copy_from_guest(&read_a0, a0, sizeof(read_a0)) && read_a0 == tag0);
    CHECK(gw::copy_from_guest(&read_b1, b1, sizeof(read_b1)) && read_b1 == tag1);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(mirror_b));
    CHECK(xmem_virtual_free(mirror_a));
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, pfn) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Regression: mapping a 2 MiB physical page into an uncommitted mirrored MEM_PHYSICAL reservation
// must populate ALL 32 x 64 KiB guest-window slots (not just slot 0), and unmapping must clear
// all 32 slots cleanly.
void test_xmem_mirrored_2mb_page_maps_all_32_slots() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    constexpr uint64_t k2M = 2ull << 20;
    void* mirror_2m = pg6_xbox_XMemVirtualAlloc(nullptr, 4 * k2M, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr && mirror_2m != nullptr);
    const uint64_t wm = va_of(mirror_2m);
    CHECK(wm >= gw::kRuntimeRangeBase);

    // 0x20000000 = MEM_LARGE_PAGES (2 MiB pages) in XMemAllocatePhysicalPages.
    size_t count = 1;
    uint64_t pfn[1] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x20000380u, &count, pfn) == 1 && count == 1);

    // Uncommitted mirrored MEM_PHYSICAL reservation starts unmapped.
    CHECK(gw::slot_host(wm) == nullptr);
    CHECK(gw::slot_host(wm + 31 * k64K) == nullptr);

    // Map the 2 MiB page: ALL 32 64 KiB slots must become mapped and host-contiguous!
    CHECK(pg6_xbox_XMemMapPhysicalPages(mirror_2m, 1, pfn) == mirror_2m);
    CHECK(g_violation == 0);
    auto* base_host = static_cast<uint8_t*>(gw::slot_host(wm));
    CHECK(base_host != nullptr);
    for (uint64_t s = 0; s < 32; ++s) {
        CHECK(gw::slot_host(wm + s * k64K) == base_host + s * k64K);
    }
    // Full 2 MiB range must be directly host-contiguous (no kTrapDelta in slots 1..31).
    CHECK(gw::contiguous(wm, static_cast<size_t>(k2M)) == base_host);
    const uint32_t sentinel = 0xCAFEBABEu;
    CHECK(gw::copy_to_guest(wm + 31 * k64K + 4096, &sentinel, sizeof(sentinel)));
    uint32_t back = 0;
    CHECK(gw::copy_from_guest(&back, wm + 31 * k64K + 4096, sizeof(back)) && back == sentinel);

    // Unmap the 2 MiB page: ALL 32 slots must return to unmapped.
    CHECK(pg6_xbox_XMemMapPhysicalPages(mirror_2m, 1, nullptr) == mirror_2m);
    for (uint64_t s = 0; s < 32; ++s) {
        CHECK(gw::slot_host(wm + s * k64K) == nullptr);
    }

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(mirror_2m));
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(1, pfn) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Issue #2271: 8-slot relaxed fast-skip dirty scanning in MarkPass::take_dirty, take_written,
// and scanned MarkPass::take: mod-8 offsets, boundaries, non-multiple-of-8 tails, empty/sparse/
// full windows, null output clearing, and concurrent write-mark visibility.
void test_fast_dirty_scan_and_take_written() {
    gw::reset_for_testing();
    gw::set_enabled(true);

    gw::MarkPass pass;
    std::vector<uint64_t> dirty;
    // Empty window: zero dirty slots.
    pass.begin();
    CHECK(pass.take_dirty(&dirty) && dirty.empty());
    CHECK(taken(W, 25 * k64K).empty());

    // Single dirty slot at every offset modulo 8 (0..7) in both take_dirty and take_written.
    for (uint64_t rem = 0; rem < 8; ++rem) {
        const uint64_t slot = 64 + rem;
        gw::mark_written(W + slot * k64K + 123, 1);
        pass.begin();
        dirty.clear();
        CHECK(pass.take_dirty(&dirty) && dirty == std::vector<uint64_t>{slot});
        // Scanned MarkPass::take over a multi-chunk range finds only that slot.
        std::vector<uint64_t> offsets;
        CHECK(pass.take(W + 48 * k64K, 32 * k64K, &offsets) &&
              offsets == std::vector<uint64_t>{(slot - 48) * k64K});
        CHECK(pass.take(W + 48 * k64K, 32 * k64K, nullptr));
        // Second pass sees nothing.
        pass.begin();
        dirty.clear();
        CHECK(pass.take_dirty(&dirty) && dirty.empty());

        // Same mod-8 offset via take_written over a 23-slot range (2 full 8-slot chunks + 7 tail).
        gw::mark_written(W + slot * k64K, 1);
        CHECK((taken(W + 56 * k64K, 23 * k64K) == std::vector<uint64_t>{(slot - 56) * k64K}));
        CHECK(taken(W + 56 * k64K, 23 * k64K).empty());
    }

    // First slot, last slot, and 8-slot boundary pairs (7|8 and kWindowSlots-9|kWindowSlots-8).
    const std::vector<uint64_t> sparse_slots = {
        0, 7, 8, 123456, gw::kWindowSlots - 9, gw::kWindowSlots - 8, gw::kWindowSlots - 1,
    };
    for (const uint64_t s : sparse_slots) {
        gw::mark_written(W + s * k64K, 1);
    }
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty == sparse_slots);
    // Verify scan_marked_ reset cleanly on next pass.
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty.empty());

    // Non-multiple-of-8 slot counts for take_written (1..19 slots) with dirty marks in body & tail.
    for (uint64_t count = 1; count <= 19; ++count) {
        const uint64_t base_slot = 200;
        const uint64_t base_va = W + base_slot * k64K + 37;
        const size_t len = static_cast<size_t>((count - 1) * k64K + 128);
        // Mark first and last slot of the range.
        gw::mark_written(W + base_slot * k64K, 1);
        gw::mark_written(W + (base_slot + count - 1) * k64K, 1);
        std::vector<uint64_t> expected = {0};
        if (count > 1) {
            expected.push_back((count - 1) * k64K - 37);
        }
        CHECK(taken(base_va, len) == expected);
        CHECK(taken(base_va, len).empty());
    }

    // take_written with nullptr output still clears marks across chunks and tail.
    gw::mark_written(W + 300 * k64K, 13 * k64K);
    CHECK(gw::take_written(W + 300 * k64K, 13 * k64K, nullptr));
    CHECK(taken(W + 300 * k64K, 13 * k64K).empty());

    // All-dirty window: every slot reported exactly once in ascending order, then cleared.
    gw::mark_written(W, static_cast<size_t>(gw::kWindowMaxSize));
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty));
    CHECK(dirty.size() == gw::kWindowSlots);
    CHECK(!dirty.empty() && dirty.front() == 0 && dirty.back() == gw::kWindowSlots - 1);
    bool monotonic = true;
    for (size_t i = 0; i < dirty.size(); ++i) {
        if (dirty[i] != static_cast<uint64_t>(i)) {
            monotonic = false;
            break;
        }
    }
    CHECK(monotonic);
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty.empty());

    // Concurrent write-mark visibility: a final write + mark_written on a worker thread must never
    // be lost by concurrent take_dirty / take_written scans (13 slots covers an 8-slot chunk plus
    // a 5-slot tail).
    constexpr uint64_t kConcBaseSlot = 512;
    constexpr uint64_t kConcSlots = 13;
    constexpr uint64_t kFinalValue = 0x5A5A'1234'0000'0400ull;
    std::atomic<uint64_t> published[kConcSlots];
    for (uint64_t i = 0; i < kConcSlots; ++i) {
        published[i].store(0, std::memory_order_relaxed);
    }
    std::atomic<bool> writer_done{false};
    std::vector<uint64_t> observed(kConcSlots, 0);
    std::thread writer([&] {
        for (uint64_t step = 1; step <= 1024; ++step) {
            const uint64_t v = 0x5A5A'1234'0000'0000ull + step;
            for (uint64_t i = 0; i < kConcSlots; ++i) {
                published[i].store(v, std::memory_order_relaxed);
                gw::mark_written(W + (kConcBaseSlot + i) * k64K + 64, sizeof(uint64_t));
            }
        }
        writer_done.store(true, std::memory_order_release);
    });
    std::vector<uint64_t> scan_slots;
    auto drain_once = [&](bool use_take_dirty) {
        if (use_take_dirty) {
            pass.begin();
            scan_slots.clear();
            CHECK(pass.take_dirty(&scan_slots));
            for (const uint64_t s : scan_slots) {
                if (s >= kConcBaseSlot && s < kConcBaseSlot + kConcSlots) {
                    const uint64_t idx = s - kConcBaseSlot;
                    const uint64_t val = published[idx].load(std::memory_order_relaxed);
                    CHECK(val >= observed[idx]);
                    observed[idx] = val;
                }
            }
        } else {
            scan_slots.clear();
            CHECK(gw::take_written(W + kConcBaseSlot * k64K, static_cast<size_t>(kConcSlots * k64K),
                                   &scan_slots));
            for (const uint64_t off : scan_slots) {
                const uint64_t idx = off >> gw::kSlotShift;
                if (idx < kConcSlots) {
                    const uint64_t val = published[idx].load(std::memory_order_relaxed);
                    CHECK(val >= observed[idx]);
                    observed[idx] = val;
                }
            }
        }
    };
    size_t iter = 0;
    while (!writer_done.load(std::memory_order_acquire)) {
        drain_once((iter++ & 1u) == 0u);
    }
    writer.join();
    // Final drain after writer completion must observe every slot's final value.
    drain_once(true);
    for (uint64_t i = 0; i < kConcSlots; ++i) {
        CHECK(observed[i] == kFinalValue);
    }

    gw::reset_for_testing();
}

// Issue #2271: MarkPass::at_most_half_marked across multi-8-slot clean gaps, exact half / half-1 /
// half+1 byte thresholds, unaligned edge slots, single-slot and straddling 2-byte ranges.
void test_at_most_half_marked_boundaries() {
    gw::reset_for_testing();
    gw::set_enabled(true);

    gw::MarkPass pass;
    std::vector<uint64_t> dirty;

    // Before take_dirty: always false.
    pass.begin();
    CHECK(!pass.at_most_half_marked(W, k64K));

    // Clean full window: true for any valid range including the entire 24 GiB window.
    CHECK(pass.take_dirty(&dirty) && dirty.empty());
    CHECK(pass.at_most_half_marked(W, static_cast<size_t>(gw::kWindowMaxSize)));
    CHECK(pass.at_most_half_marked(W + gw::kWindowMaxSize - 1, 1));

    // 64-slot range (8 chunks of 8 slots) with multi-8-slot clean gaps:
    // 32 marked slots = exact half (true), 33 marked slots = over half (false).
    const uint64_t base_slot = 100;
    const uint64_t base_va = W + base_slot * k64K;
    for (uint64_t i = 0; i < 32; ++i) {
        // Place 32 dirty slots in the upper half [32..63], leaving 4 full 8-slot clean chunks first.
        gw::mark_written(base_va + (32 + i) * k64K, 1);
    }
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty.size() == 32);
    CHECK(pass.at_most_half_marked(base_va, 64 * k64K));           // 32*64K / 64*64K = exact half
    CHECK(!pass.at_most_half_marked(base_va + k64K, 63 * k64K));   // 32*64K / 63*64K > half
    CHECK(pass.at_most_half_marked(base_va, 64 * k64K - 1));       // (32*64K - 1) <= (64*64K - 1)/2
    CHECK(!pass.at_most_half_marked(base_va + 1, 64 * k64K - 1));  // 32*64K > (64*64K - 1)/2

    // Add 1 more dirty slot in the clean gap (slot 103, mod-8 offset 3): now 33 / 64 > half.
    for (uint64_t i = 0; i < 32; ++i) {
        gw::mark_written(base_va + (32 + i) * k64K, 1);
    }
    gw::mark_written(base_va + 3 * k64K, 1);
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty.size() == 33);
    CHECK(!pass.at_most_half_marked(base_va, 64 * k64K));

    // Non-multiple-of-8 interior: 19 slots [400..418] (1 leading + 17 interior = 2*8+1 + 1 trailing).
    // Range [W + 400*k64K + 1000, W + 418*k64K + 1000): len = 18 * k64K, half = 9 * k64K.
    // Leading slot 400 covers (k64K - 1000) bytes and trailing slot 418 covers 1000 bytes (sum = k64K).
    // Mark leading (400), trailing (418), and 8 interior slots (including the tail interior slot 417):
    // total marked = (k64K - 1000) + 8*k64K + 1000 = 9*k64K == exact half.
    const uint64_t u_va = W + 400 * k64K + 1000;
    const size_t u_len = static_cast<size_t>(18 * k64K);
    gw::mark_written(W + 400 * k64K, 1);
    gw::mark_written(W + 418 * k64K, 1);
    for (const uint64_t s : {401ull, 403ull, 405ull, 408ull, 410ull, 412ull, 415ull, 417ull}) {
        gw::mark_written(W + s * k64K, 1);
    }
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty.size() == 10);
    CHECK(pass.at_most_half_marked(u_va, u_len));        // 9*k64K <= 9*k64K (exact half)
    CHECK(!pass.at_most_half_marked(u_va, u_len + 1));   // (9*k64K + 1) > 9*k64K (half + 1 byte)
    CHECK(pass.at_most_half_marked(u_va, u_len - 1));    // (9*k64K - 1) <= (9*k64K - 1) (exact half)
    CHECK(pass.at_most_half_marked(u_va, u_len - 2));    // (9*k64K - 2) <= (9*k64K - 1) (half - 1 byte)
    CHECK(!pass.at_most_half_marked(u_va - 1, u_len + 1));  // leading gains 1 marked byte -> over half

    // Single-slot and 2-byte slot-straddling ranges.
    gw::mark_written(W + 500 * k64K, 1);
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty == std::vector<uint64_t>{500});
    CHECK(!pass.at_most_half_marked(W + 500 * k64K + 5, 1));          // single dirty slot (1 byte)
    CHECK(pass.at_most_half_marked(W + 501 * k64K + 5, 1));           // single clean slot (1 byte)
    CHECK(pass.at_most_half_marked(W + 501 * k64K - 1, 2));           // 1 dirty + 1 clean = exact half
    CHECK(!pass.at_most_half_marked(W + 501 * k64K - 2, 3));          // 2 dirty + 1 clean > half
    CHECK(pass.at_most_half_marked(W + 501 * k64K - 1, 3));           // 1 dirty + 2 clean < half

    // Window-end boundary.
    gw::mark_written(W + (gw::kWindowSlots - 1) * k64K, 1);
    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty) && dirty == std::vector<uint64_t>{gw::kWindowSlots - 1});
    CHECK(!pass.at_most_half_marked(W + gw::kWindowMaxSize - 1, 1));
    CHECK(pass.at_most_half_marked(W + gw::kWindowMaxSize - 2 * k64K, 2 * k64K));
    CHECK(!pass.at_most_half_marked(W + gw::kWindowMaxSize - 2 * k64K + 1, 2 * k64K - 1));

    gw::reset_for_testing();
}

// Issue #2271: SlotIndex zero-allocation generation-stamped deduplication, add/re-key/remove/clear
// lifecycle, and 4,000-entry stress parity against a brute-force overlap oracle.
void test_slot_index_stress_and_parity() {
    gw::SlotIndex index;
    int a = 0, b = 0, c = 0;

    // Empty index & null output.
    std::vector<const void*> out;
    index.collect({0, 1, 2}, &out);
    CHECK(out.empty() && index.size() == 0);
    index.collect({0}, nullptr);

    // Basic add, same-range re-add, re-key, single-slot & multi-slot & duplicate-slot collect,
    // repeated collect calls (dedup resets cleanly), and preserving pre-existing `out` entries.
    index.add(&a, W + 10 * k64K, 3 * k64K);   // slots 10..12
    index.add(&a, W + 10 * k64K, 3 * k64K);   // identical range (no-op)
    index.add(&b, W + 11 * k64K, 2 * k64K);   // slots 11..12
    index.add(&c, W + 12 * k64K, 1 * k64K);   // slot 12
    CHECK(index.size() == 3);

    // Repeated collects must return identical deduplicated sets every time.
    for (int rep = 0; rep < 4; ++rep) {
        out.clear();
        index.collect({10, 11, 12, 11, 12}, &out);
        CHECK(out.size() == 3);
        std::sort(out.begin(), out.end());
        std::vector<const void*> want = {&a, &b, &c};
        std::sort(want.begin(), want.end());
        CHECK(out == want);
    }

    // Single-slot fast path + pre-existing `out` content preserved.
    out = {&c};
    index.collect({10}, &out);
    CHECK(out.size() == 2 && out[0] == &c && out[1] == &a);

    // Re-keying with empty length or out-of-window VA removes the key.
    index.add(&b, W + 11 * k64K, 0);
    CHECK(index.size() == 2);
    index.add(&c, W - k64K, k64K);
    CHECK(index.size() == 1);
    index.remove(&b);  // removing absent key is a safe no-op
    index.remove(&a);  // removing last key resets pool & free list
    CHECK(index.size() == 0);
    out.clear();
    index.collect({10, 11, 12}, &out);
    CHECK(out.empty());

    // Re-add after draining to empty, then clear.
    index.add(&a, W + 5 * k64K, k64K);
    CHECK(index.size() == 1);
    index.clear();
    CHECK(index.size() == 0);

    // 4,000-entry stress parity against brute-force overlap oracle.
    constexpr size_t kKeys = 4000;
    constexpr uint64_t kSlotSpace = 512;
    struct OracleRange {
        bool live = false;
        uint64_t first = 0;
        uint64_t last = 0;
    };
    std::vector<int> keys(kKeys);
    std::vector<OracleRange> oracle(kKeys);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1Dull;
    };

    auto verify_query = [&](const std::vector<uint64_t>& query_slots) {
        std::vector<const void*> actual;
        actual.reserve(kKeys);
        index.collect(query_slots, &actual);

        // Verify zero duplicates in `actual`.
        std::sort(actual.begin(), actual.end());
        const size_t before_unique = actual.size();
        actual.erase(std::unique(actual.begin(), actual.end()), actual.end());
        CHECK(actual.size() == before_unique);

        // Build expected set via brute-force scan over all 4,000 entries.
        std::vector<const void*> expected;
        for (size_t i = 0; i < kKeys; ++i) {
            if (!oracle[i].live) {
                continue;
            }
            for (const uint64_t s : query_slots) {
                if (s >= oracle[i].first && s <= oracle[i].last) {
                    expected.push_back(&keys[i]);
                    break;
                }
            }
        }
        std::sort(expected.begin(), expected.end());
        CHECK(actual == expected);
    };

    // Populate all 4,000 keys with ranges spanning 1..24 slots.
    for (size_t i = 0; i < kKeys; ++i) {
        const uint64_t first = next_u64() % kSlotSpace;
        const uint64_t span = 1 + (next_u64() % 24);
        const uint64_t last = std::min<uint64_t>(first + span - 1, kSlotSpace - 1);
        const uint64_t offset = next_u64() % k64K;
        const uint64_t va = W + first * k64K + offset;
        const uint64_t len = (last - first) * k64K + (k64K - offset);
        index.add(&keys[i], va, len);
        oracle[i] = {true, first, last};
    }
    CHECK(index.size() == kKeys);

    // Run mixed remove / re-key / re-add rounds and compare against brute-force oracle.
    for (int round = 0; round < 20; ++round) {
        for (int op = 0; op < 200; ++op) {
            const size_t idx = static_cast<size_t>(next_u64() % kKeys);
            const uint64_t action = next_u64() % 3;
            if (action == 0) {
                index.remove(&keys[idx]);
                oracle[idx].live = false;
            } else {
                const uint64_t first = next_u64() % kSlotSpace;
                const uint64_t span = 1 + (next_u64() % 24);
                const uint64_t last = std::min<uint64_t>(first + span - 1, kSlotSpace - 1);
                index.add(&keys[idx], W + first * k64K, (last - first + 1) * k64K);
                oracle[idx] = {true, first, last};
            }
        }
        size_t live_count = 0;
        for (const auto& o : oracle) {
            live_count += o.live ? 1u : 0u;
        }
        CHECK(index.size() == live_count);

        // Single-slot query.
        verify_query({next_u64() % kSlotSpace});
        // Multi-slot sparse query (with intentional duplicate slot).
        const uint64_t s0 = next_u64() % kSlotSpace;
        const uint64_t s1 = next_u64() % kSlotSpace;
        const uint64_t s2 = next_u64() % kSlotSpace;
        verify_query({s0, s1, s2, s1});
        // Dense overlapping run of 16 consecutive slots.
        std::vector<uint64_t> dense;
        const uint64_t start = next_u64() % (kSlotSpace - 16);
        for (uint64_t k = 0; k < 16; ++k) {
            dense.push_back(start + k);
        }
        verify_query(dense);
    }

    index.clear();
    CHECK(index.size() == 0);
}

// Buffers::string_window fast paths (memchr for char_size == 1, uint16_t scan for char_size == 2),
// multi-slot contiguous pass-through, and multi-slot non-contiguous bounce copies.
void test_string_window_fast_path_and_bounce() {
    gw::reset_for_testing();
    gw::set_enabled(true);
    Pages pages;
    CHECK(pages.host != nullptr);

    // Slots 0 | 1 contiguous (pages 0, 1); slot 2 non-adjacent (page 4).
    CHECK(gw::map_slot(W, pages.page(0)));
    CHECK(gw::map_slot(W + k64K, pages.page(1)));
    CHECK(gw::map_slot(W + 2 * k64K, pages.page(4)));

    // Single-slot char_size == 1 fast path: NUL inside slot 0 -> direct pointer, zero bounce.
    {
        const char msg[] = "single-slot-cstr";
        const uint64_t va = W + 128;
        CHECK(gw::copy_to_guest(va, msg, sizeof(msg)));
        gw::Buffers b;
        const char* p = static_cast<const char*>(b.string(va, 1));
        CHECK(p == reinterpret_cast<const char*>(pages.page(0) + 128));
        CHECK(b.bounce_count() == 0);
        CHECK(std::strcmp(p, msg) == 0);
    }

    // Multi-slot contiguous char_size == 1 (slots 0 | 1): direct pointer, zero bounce.
    {
        const char msg[] = "contiguous-across-slot-0-and-1";
        const uint64_t va = W + k64K - 10;
        CHECK(gw::copy_to_guest(va, msg, sizeof(msg)));
        gw::Buffers b;
        const char* p = static_cast<const char*>(b.string(va, 1));
        CHECK(p == reinterpret_cast<const char*>(pages.page(0) + k64K - 10));
        CHECK(b.bounce_count() == 0);
        CHECK(std::strcmp(p, msg) == 0);
    }

    // Multi-slot non-contiguous char_size == 1 (slots 1 | 2): bounced copy + guest_address round-trip.
    {
        const char msg[] = "split-across-slot-1-and-2";
        const uint64_t va = W + 2 * k64K - 7;
        CHECK(gw::copy_to_guest(va, msg, sizeof(msg)));
        gw::Buffers b;
        const char* p = static_cast<const char*>(b.string(va, 1));
        CHECK(p != nullptr && p != reinterpret_cast<const char*>(pages.page(1) + k64K - 7));
        CHECK(b.bounce_count() == 1);
        CHECK(std::strcmp(p, msg) == 0);
        CHECK(b.guest_address(p + 12) == va + 12);
    }

    // Single-slot char_size == 2 (aligned and odd-aligned): direct pointer, zero bounce.
    {
        const uint16_t wmsg[] = {'h', 'i', '!', 0};
        for (const uint64_t off : {uint64_t{64}, uint64_t{65}}) {
            const uint64_t va = W + off;
            CHECK(gw::copy_to_guest(va, wmsg, sizeof(wmsg)));
            gw::Buffers b;
            const void* p = b.string(va, 2);
            CHECK(p == pages.page(0) + off);
            CHECK(b.bounce_count() == 0);
        }
    }

    // Multi-slot contiguous char_size == 2 (slots 0 | 1): direct pointer, zero bounce.
    {
        const uint16_t wmsg[] = {'a', 'b', 'c', 'd', 'e', 'f', 0};
        const uint64_t va = W + k64K - 6;
        CHECK(gw::copy_to_guest(va, wmsg, sizeof(wmsg)));
        gw::Buffers b;
        const void* p = b.string(va, 2);
        CHECK(p == pages.page(0) + k64K - 6);
        CHECK(b.bounce_count() == 0);
    }

    // Multi-slot non-contiguous char_size == 2 (slots 1 | 2), both aligned and odd-aligned straddle.
    {
        const uint16_t wmsg[] = {'1', '2', '3', '4', '5', 0};
        for (const uint64_t va : {W + 2 * k64K - 4, W + 2 * k64K - 3}) {
            CHECK(gw::copy_to_guest(va, wmsg, sizeof(wmsg)));
            gw::Buffers b;
            const void* p = b.string(va, 2);
            CHECK(p != nullptr && p != pages.page(1) + (va - (W + k64K)));
            CHECK(b.bounce_count() == 1);
            CHECK(std::memcmp(p, wmsg, sizeof(wmsg)) == 0);
            CHECK(b.guest_address(static_cast<const uint8_t*>(p) + 6) == va + 6);
        }
    }

    gw::reset_for_testing();
}

// Buffers::numeric_string_window: O(token_len) zero-bounce fast path inside multi-slot
// non-contiguous buffers, NUL-terminated minimal bounce across slot boundaries, and perf sanity.
void test_numeric_string_window_and_perf() {
    gw::reset_for_testing();
    gw::set_enabled(true);
    Pages pages;
    CHECK(pages.host != nullptr);

    // 4 non-contiguous 64 KiB slots (256 KiB total): pages 0, 3, 5, 7 (zero adjacent host pages).
    CHECK(gw::map_slot(W + 0 * k64K, pages.page(0)));
    CHECK(gw::map_slot(W + 1 * k64K, pages.page(3)));
    CHECK(gw::map_slot(W + 2 * k64K, pages.page(5)));
    CHECK(gw::map_slot(W + 3 * k64K, pages.page(7)));
    // Plus a contiguous pair at slots 10 | 11 -> pages 1, 2 (disjoint pages).
    CHECK(gw::map_slot(W + 10 * k64K, pages.page(1)));
    CHECK(gw::map_slot(W + 11 * k64K, pages.page(2)));

    constexpr size_t kBufBytes = 4 * k64K;
    // Fill 256 KiB buffer with space-separated numbers (single NUL only at the very end).
    std::string text;
    text.reserve(kBufBytes);
    std::vector<uint64_t> token_offsets;
    std::vector<unsigned long> token_values;
    unsigned long seq = 1;
    while (text.size() + 16 < kBufBytes) {
        token_offsets.push_back(static_cast<uint64_t>(text.size()));
        token_values.push_back(seq);
        text += std::to_string(seq);
        text.push_back(' ');
        seq = (seq * 1103515245ul + 12345ul) & 0xFFFFul;
    }
    text.resize(kBufBytes - 1, ' ');
    text.push_back('\0');
    CHECK(gw::copy_to_guest(W, text.data(), text.size()));

    // Verify every token parses identically, with ZERO bounces when stopping inside slot 0..3
    // and exact small bounce + guest_address(endptr) when straddling a slot boundary.
    size_t straddling_bounces = 0;
    for (size_t idx = 0; idx < token_offsets.size(); ++idx) {
        const uint64_t va = W + token_offsets[idx];
        const size_t digits_len = std::to_string(token_values[idx]).size();
        const uint64_t stop_va = va + digits_len;  // points to the trailing ' '
        const bool same_slot = ((va - W) >> gw::kSlotShift) == ((stop_va - W) >> gw::kSlotShift);

        gw::Buffers b;
        const char* p = static_cast<const char*>(b.numeric_string(va, 1));
        CHECK(p != nullptr);
        if (same_slot) {
            CHECK(b.bounce_count() == 0);
            CHECK(p == gw::translate(va));
        } else {
            CHECK(b.bounce_count() == 1);
            ++straddling_bounces;
            // Bounce must be NUL-terminated right after the stopping delimiter.
            CHECK(p[digits_len] == ' ' && p[digits_len + 1] == '\0');
        }
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(p, &end, 10);
        CHECK(parsed == token_values[idx]);
        CHECK(b.guest_address(end) == stop_va);
    }
    CHECK(straddling_bounces > 0 && straddling_bounces <= 3);

    // Performance sanity: 100,000 calls across the non-contiguous 256 KiB buffer must finish fast.
    {
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t acc = 0;
        const size_t count = token_offsets.size();
        for (size_t iter = 0; iter < 100000; ++iter) {
            const uint64_t va = W + token_offsets[iter % count];
            gw::Buffers b;
            const char* p = static_cast<const char*>(b.numeric_string(va, 1));
            acc += static_cast<uint8_t>(p[0]);
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(acc > 0);
        CHECK(elapsed_ms < 2000);
    }

    // Specialized numeric formats & edge cases across non-contiguous slot boundary (slot 0 | slot 1):
    // comma-separated hex, newline-separated floats, inf, infinity, nan(tag), unclosed nan(abc,
    // leading whitespace straddling slot boundary, and empty string at last byte of slot 0.
    auto check_strtod_case = [&](uint64_t va, const char* input, bool expect_bounce,
                                 size_t expect_end_off, auto verify_val) {
        // Fill remaining slot 1 tail with non-NUL 'X' so missing NUL-termination would be caught.
        CHECK(gw::fill_guest(W + k64K, 'X', 256));
        CHECK(gw::copy_to_guest(va, input, std::strlen(input)));
        gw::Buffers b;
        const char* p = static_cast<const char*>(b.numeric_string(va, 1));
        CHECK(p != nullptr);
        CHECK(b.bounce_count() == (expect_bounce ? 1u : 0u));
        if (!expect_bounce) {
            CHECK(p == gw::translate(va));
        }
        char* end = nullptr;
        const double v = std::strtod(p, &end);
        CHECK(verify_val(v));
        CHECK(b.guest_address(end) == va + expect_end_off);
    };

    // Comma-separated hex in-slot (zero bounce) and straddling slot 0 | 1 (bounce + NUL).
    {
        const char hex_csv[] = "0x1a,0x2b,0x3c";
        const uint64_t in_slot = W + 256;
        CHECK(gw::copy_to_guest(in_slot, hex_csv, sizeof(hex_csv)));
        {
            gw::Buffers b;
            const char* p = static_cast<const char*>(b.numeric_string(in_slot, 1));
            CHECK(p == gw::translate(in_slot) && b.bounce_count() == 0);
            char* end = nullptr;
            CHECK(std::strtoul(p, &end, 0) == 0x1au && b.guest_address(end) == in_slot + 4);
        }
        const uint64_t split = W + k64K - 2;  // "0x" in slot 0, "1a," in slot 1
        CHECK(gw::copy_to_guest(split, hex_csv, sizeof(hex_csv)));
        {
            gw::Buffers b;
            const char* p = static_cast<const char*>(b.numeric_string(split, 1));
            CHECK(b.bounce_count() == 1 && p[4] == ',' && p[5] == '\0');
            char* end = nullptr;
            CHECK(std::strtoul(p, &end, 0) == 0x1au && b.guest_address(end) == split + 4);
        }
    }

    // Newline-separated floats, inf, infinity, nan(tag), and unclosed nan(abc right at slot boundary.
    check_strtod_case(W + 512, "-1.25e-3\n2.5\n", false, 8,
                      [](double v) { return std::fabs(v - (-1.25e-3)) < 1e-12; });
    check_strtod_case(W + k64K - 4, "-1.25e-3\n2.5\n", true, 8,
                      [](double v) { return std::fabs(v - (-1.25e-3)) < 1e-12; });
    check_strtod_case(W + k64K - 2, "inf,next", true, 3,
                      [](double v) { return std::isinf(v) && v > 0; });
    check_strtod_case(W + k64K - 4, "-infinity;tail", true, 9,
                      [](double v) { return std::isinf(v) && v < 0; });
    check_strtod_case(W + k64K - 5, "nan(tag_1) rest", true, 10,
                      [](double v) { return std::isnan(v); });
    // Unclosed "nan(abc" straddling slot boundary, stopped by space (and synthetic NUL after it).
    check_strtod_case(W + k64K - 5, "nan(abc rest", true, 3,
                      [](double v) { return std::isnan(v); });
    // Leading whitespace straddling slot boundary into digits.
    check_strtod_case(W + k64K - 2, "  \t\r\n42.5,", true, 9,
                      [](double v) { return std::fabs(v - 42.5) < 1e-12; });

    // Empty string at the very last byte of slot 0: stops immediately inside slot 0 (zero bounce).
    {
        const uint64_t last_byte = W + k64K - 1;
        const uint8_t nul = 0;
        CHECK(gw::copy_to_guest(last_byte, &nul, 1));
        gw::Buffers b;
        const char* p = static_cast<const char*>(b.numeric_string(last_byte, 1));
        CHECK(p == gw::translate(last_byte) && b.bounce_count() == 0);
    }

    // Contiguous multi-slot numeric token (slots 10 | 11): zero bounce.
    {
        const uint64_t va = W + 11 * k64K - 3;
        const char tok[] = "987654,";
        CHECK(gw::copy_to_guest(va, tok, sizeof(tok)));
        gw::Buffers b;
        const char* p = static_cast<const char*>(b.numeric_string(va, 1));
        CHECK(p == gw::translate(va) && b.bounce_count() == 0);
        char* end = nullptr;
        CHECK(std::strtoul(p, &end, 10) == 987654ul && b.guest_address(end) == va + 6);
    }

    // UTF-16 (char_size == 2) numeric strings: in-slot fast path, non-ASCII delimiter stop,
    // aligned split straddle, and odd-aligned split straddle with 2-byte NUL termination.
    {
        const uint16_t w_in_slot[] = {' ', '1', '2', '3', 0x00E9, '9', '9', 0};
        const uint64_t va = W + 1024;
        CHECK(gw::copy_to_guest(va, w_in_slot, sizeof(w_in_slot)));
        gw::Buffers b;
        const void* p = b.numeric_string(va, 2);
        CHECK(p == gw::translate(va) && b.bounce_count() == 0);
    }
    {
        const uint16_t w_split[] = {' ', '4', '2', '9', ',', '8', 0};
        for (const uint64_t va : {W + k64K - 4, W + k64K - 3}) {
            CHECK(gw::copy_to_guest(va, w_split, sizeof(w_split)));
            gw::Buffers b;
            const auto* p = static_cast<const uint8_t*>(b.numeric_string(va, 2));
            CHECK(p != nullptr && b.bounce_count() == 1);
            // 5 code units (" 429,") = 10 bytes copied + 2 trailing NUL bytes.
            CHECK(std::memcmp(p, w_split, 10) == 0);
            uint16_t trail_nul = 0xFFFFu;
            std::memcpy(&trail_nul, p + 10, 2);
            CHECK(trail_nul == 0u);
            CHECK(b.guest_address(p + 8) == va + 8);
        }
    }

    gw::reset_for_testing();
}

}  // namespace

// A GuestRangeView over a window range holds the arena lock (a concurrent decommit of the arena
// pages behind the window must wait for the view, then the range reads as unmapped).
void test_range_view_holds_the_arena_lock_in_the_window() {
    gw::reset_for_testing();
    gw::set_enabled(true);
    Pages pages;
    CHECK(pages.host != nullptr);
    CHECK(gw::map_slot(W, pages.page(0)));
    std::atomic<bool> decommitted{false};
    std::thread decommitter;
    {
        const playgta6::guest::com::GuestRangeView view(W + 64, 4096);
        CHECK(view.data() == pages.page(0) + 64);
        CHECK(view.held());
        decommitter = std::thread([&] {
            CHECK(arena().decommit(pages.va, k64K));
            decommitted.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(!decommitted.load());  // blocked while the view is alive
    }
    decommitter.join();
    CHECK(decommitted.load());
    const playgta6::guest::com::GuestRangeView after(W + 64, 4096);
    CHECK(after.data() == nullptr);  // decommitted: not mapped, no fault
    gw::reset_for_testing();
}

// A shared page view that is unmapped or re-pointed while readers hold the arena lock over it
// (host_ptr_const_held, what GuestRangeView does) must read as not mapped from the moment the
// pages leave the Commit state: the host unmap runs outside the lock, and a reader that saw Commit
// over a vanishing view faulted the host (flush_cpu_buffers hashing a window range).
void test_shared_view_unmap_never_faults_a_locked_reader() {
    if (!arena().has_shared_zone()) {
        return;
    }
    const uint64_t va = arena().reserve_shared(2 * k64K);
    void* page_a = create_shared_page(k64K);
    void* page_b = create_shared_page(k64K);
    CHECK(va != 0 && page_a != nullptr && page_b != nullptr);
    if (va == 0 || page_a == nullptr || page_b == nullptr) {
        return;
    }
    CHECK(arena().map_shared(va, page_a, k64K));
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};
    std::vector<std::thread> readers;
    for (int r = 0; r < 3; ++r) {
        readers.emplace_back([&] {
            uint64_t sink = 0;
            while (!stop.load()) {
                VirtualMemoryArena::ReadHold hold;
                const uint8_t* p = arena().host_ptr_const_held(va, k64K, hold);
                if (p != nullptr) {
                    sink += *static_cast<const volatile uint8_t*>(p);  // the first byte: a read of an unmapped view faults
                    reads.fetch_add(1);
                }
            }
            (void)sink;
        });
    }
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (std::chrono::steady_clock::now() < until) {
        CHECK(arena().map_shared(va, page_b, k64K));  // another page shown: unmap, then map
        CHECK(arena().unmap_shared(va, k64K));
        CHECK(arena().map_shared(va, page_a, k64K));
    }
    stop.store(true);
    for (std::thread& r : readers) {
        r.join();
    }
    CHECK(reads.load() > 0);
    CHECK(arena().unmap_shared(va, k64K));
    {
        VirtualMemoryArena::ReadHold hold;
        CHECK(arena().host_ptr_const_held(va, k64K, hold) == nullptr);
    }
    CHECK(arena().release(va));
    release_shared_page(page_a);
    release_shared_page(page_b);
}

// A host fault inside a held view (content_hash under a GuestRangeView hold) reports on the
// faulting thread, which still holds the arena lock: under DiagnosticReads the report's guest reads
// on that thread only try the lock (never a blocking self-wait: MSVC resource_deadlock_would_occur ->
// terminate -> exit 9 with no report). The hold is shared, so they read the bytes, as do other
// threads; while a thread waits to change the page metadata they fail fast instead.
void test_diagnostic_reads_do_not_block_on_a_held_arena_lock() {
    Pages pages;
    CHECK(pages.host != nullptr);
    std::memcpy(pages.page(0), "diag", 4);
    uint32_t word = 0;
    {
        VirtualMemoryArena::ReadHold hold;
        CHECK(arena().host_ptr_const_held(pages.va, 64, hold) == pages.page(0));
        CHECK(hold.owns_lock());
        const VirtualMemoryArena::DiagnosticReads diagnostic;
        CHECK(VirtualMemoryArena::DiagnosticReads::active());
        CHECK(arena().read(pages.va, &word, sizeof(word)));  // shared with this thread's hold
        CHECK(std::memcmp(&word, "diag", 4) == 0);
        // Another thread (no scope) reads while the view is held.
        std::atomic<bool> other_read{false};
        std::thread other([&] {
            CHECK(!VirtualMemoryArena::DiagnosticReads::active());
            uint32_t w = 0;
            other_read.store(arena().read(pages.va, &w, sizeof(w)) && std::memcmp(&w, "diag", 4) == 0);
        });
        other.join();
        CHECK(other_read.load());
        // A protection change waits for the hold; meanwhile this thread's diagnostic read fails fast.
        std::atomic<bool> changer_entered{false};
        std::atomic<bool> changed{false};
        std::thread changer([&] {
            changer_entered.store(true, std::memory_order_release);
            changed.store(arena().protect(pages.va, k64K, PageProtect::ReadWrite), std::memory_order_release);
        });
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!changer_entered.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::yield();
        }
        CHECK(changer_entered.load(std::memory_order_acquire));
        // Wait until `changer` has actually queued on the arena lock's writer flag rather than
        // relying on a fixed sleep that can expire before the thread runs on a busy CI runner.
        // Once queued behind `hold`, the writer flag stays set until `hold.unlock()`, so
        // DiagnosticReads' bounded try-lock fails fast without blocking.
        bool read_blocked = false;
        auto fail_elapsed = std::chrono::steady_clock::duration::zero();
        while (std::chrono::steady_clock::now() < wait_deadline) {
            const auto start = std::chrono::steady_clock::now();
            if (!arena().read(pages.va, &word, sizeof(word))) {
                fail_elapsed = std::chrono::steady_clock::now() - start;
                read_blocked = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(!changed.load(std::memory_order_acquire));
        CHECK(read_blocked);  // busy (a waiting writer): not readable
        CHECK(fail_elapsed < std::chrono::seconds(2));
        hold.unlock();
        changer.join();
        CHECK(changed.load(std::memory_order_acquire));
        CHECK(arena().read(pages.va, &word, sizeof(word)));  // free again: the scope reads normally
        CHECK(std::memcmp(&word, "diag", 4) == 0);
    }
    CHECK(!VirtualMemoryArena::DiagnosticReads::active());
}

// Memory PR 2: Wasm64 deferred pool-view commit + top-down placement + bottom-up CompactSlabs.
// Verifies that:
//  1) The streaming pool view lands top-down and commits 0 bytes on bulk XMemMapPhysicalPages.
//  2) Subsequent mirrored CPU windows (GPU buffer sub-allocators) stay bottom-up.
//  3) Isolated CPU-window pages use bottom-up GuestHeap stores (0 CompactSlab bytes).
//  4) Multi-page contiguous CPU-window runs allocate bottom-up CompactSlabs (strictly below the
//     uncommitted top-down pool view), maintain split_pairs == 0, and preserve 100% of bytes.
//  5) Unmapping a mirrored-window alias never touches the uncommitted deferred pool view.
//  6) Freeing the deferred pool view evacuates live CompactSlab pages to GuestHeap stores and
//     retargets live translated-window slots cleanly with zero data loss.
void test_xmem_deferred_pool_view_compact_slabs_and_evacuation() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    const bool prev_td = arena().top_down_uncommitted();
    const uint64_t prev_min = arena().top_down_uncommitted_min_size();
    arena().set_top_down_uncommitted(true, 0);
    xmem_set_defer_pool_view_commit_for_testing(true);

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    void* gpu_buf_win = pg6_xbox_XMemVirtualAlloc(nullptr, 1 * GiB, kWindowType, 0x21u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr && gpu_buf_win != nullptr);

    const uint64_t pool_va = reinterpret_cast<uint64_t>(pool) - arena().guest_base();
    const uint64_t gpu_buf_arena_va =
        reinterpret_cast<uint64_t>(gw::runtime_range_host(
            reinterpret_cast<uint64_t>(gpu_buf_win) - arena().guest_base())) -
        arena().guest_base();
    // Pool view lives in phantom VA space (above the arena and bottom-up mirrored CPU window).
    CHECK(xw::is_phantom(pool_va, 2 * GiB));
    CHECK(pool_va > gpu_buf_arena_va + 1 * GiB);

    constexpr size_t kPool = 256;  // 16 MiB of physical pages
    size_t count = kPool;
    std::vector<uint64_t> pfn(kPool, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) == 1 && count == kPool);

    const uint64_t committed_before_pool_map = arena().committed_bytes();
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn.data()) == pool);
    // Deferred pool view commits ZERO bytes on bulk map!
    CHECK(arena().committed_bytes() == committed_before_pool_map);
    CHECK(xmem_compact_slab_bytes_for_testing() == 0);

    // Isolated CPU-window slots materialize into bottom-up GuestHeap stores (0 compact slab bytes).
    const uint64_t iso_a = W + 10 * k64K;
    const uint64_t iso_b = W + 20 * k64K;
    const uint64_t iso_vas[] = {iso_a, iso_b};
    const uint64_t iso_pgs[] = {pfn[3], pfn[9]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(iso_vas, 2, iso_pgs) == 1);
    CHECK(xmem_compact_slab_bytes_for_testing() == 0);
    const uint64_t iso_a_host_va =
        reinterpret_cast<uint64_t>(gw::slot_host(iso_a)) - arena().guest_base();
    CHECK(iso_a_host_va < pool_va);

    std::vector<uint8_t> pat_a(k64K, 0x3Au);
    std::vector<uint8_t> pat_b(k64K, 0x7Bu);
    CHECK(gw::copy_to_guest(iso_a, pat_a.data(), k64K));
    CHECK(gw::copy_to_guest(iso_b, pat_b.data(), k64K));

    // Map a 4-page run out of order (0, 2, 3, then bridge 1) to force relocate_run_locked ->
    // allocates a bottom-up CompactSlab strictly below `pool_va`.
    const uint64_t run_va = W + 64 * k64K;
    const uint64_t r0 = run_va;
    const uint64_t r1 = run_va + k64K;
    const uint64_t r2 = run_va + 2 * k64K;
    const uint64_t r3 = run_va + 3 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&r0, 1, &pfn[20]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&r2, 1, &pfn[40]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&r3, 1, &pfn[41]) == 1);
    std::vector<uint8_t> p0(k64K, 0x11u), p1(k64K, 0x22u), p2(k64K, 0x33u), p3(k64K, 0x44u);
    CHECK(gw::copy_to_guest(r0, p0.data(), k64K));
    CHECK(gw::copy_to_guest(r2, p2.data(), k64K));
    CHECK(gw::copy_to_guest(r3, p3.data(), k64K));

    // Bridge slot 1: merges r0 + r1 + r2 + r3 into one contiguous 4-page CompactSlab span!
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&r1, 1, &pfn[30]) == 1);
    CHECK(gw::copy_to_guest(r1, p1.data(), k64K));
    CHECK(xmem_compact_slab_bytes_for_testing() > 0);
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);

    // Every frame of the relocated run must be host-contiguous AND strictly below `pool_va`.
    const uint8_t* h0 = static_cast<const uint8_t*>(gw::slot_host(r0));
    CHECK(h0 != nullptr);
    for (uint64_t i = 0; i < 4; ++i) {
        const uint8_t* hi = static_cast<const uint8_t*>(gw::slot_host(run_va + i * k64K));
        CHECK(hi == h0 + i * k64K);
        CHECK(reinterpret_cast<uint64_t>(hi) - arena().guest_base() < pool_va);
    }

    // Verify all 4 pages' bytes survived relocation intact.
    std::vector<uint8_t> got(k64K, 0);
    CHECK(gw::copy_from_guest(got.data(), r0, k64K) && got == p0);
    CHECK(gw::copy_from_guest(got.data(), r1, k64K) && got == p1);
    CHECK(gw::copy_from_guest(got.data(), r2, k64K) && got == p2);
    CHECK(gw::copy_from_guest(got.data(), r3, k64K) && got == p3);

    // Map a physical page into the mirrored 2nd CPU window, write bytes, and unmap it:
    // unmap_slot must NOT touch the uncommitted deferred pool view; bytes save to store cleanly.
    const uint64_t m_va = reinterpret_cast<uint64_t>(gpu_buf_win) - arena().guest_base();
    CHECK(pg6_xbox_XMemMapPhysicalPages(gpu_buf_win, 1, &pfn[55]) == gpu_buf_win);
    std::vector<uint8_t> m_pat(k64K, 0x9Du);
    CHECK(gw::copy_to_guest(m_va, m_pat.data(), k64K));
    const uint64_t unmap_zero = 0;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&m_va, 1, &unmap_zero) == 1);
    // Remap pfn[55] into the translated window and confirm its bytes survived via store!
    const uint64_t check_va = W + 120 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&check_va, 1, &pfn[55]) == 1);
    CHECK(gw::copy_from_guest(got.data(), check_va, k64K) && got == m_pat);

    // Freeing the deferred pool view while translated-window slots are still live must evacuate
    // CompactSlab pages to GuestHeap stores, retarget live window slots, and release all slabs.
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_compact_slab_bytes_for_testing() == 0);
    CHECK(gw::copy_from_guest(got.data(), r0, k64K) && got == p0);
    CHECK(gw::copy_from_guest(got.data(), r1, k64K) && got == p1);
    CHECK(gw::copy_from_guest(got.data(), r2, k64K) && got == p2);
    CHECK(gw::copy_from_guest(got.data(), r3, k64K) && got == p3);
    CHECK(gw::copy_from_guest(got.data(), iso_a, k64K) && got == pat_a);
    CHECK(gw::copy_from_guest(got.data(), iso_b, k64K) && got == pat_b);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(gpu_buf_win));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn.data()) == 1);
    arena().set_top_down_uncommitted(prev_td, prev_min);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Memory PR 2: epoch reclamation of retired GuestHeap stores + periodic empty-segment reclaim.
// Repeatedly retires hundreds of GuestHeap stores during run relocations under concurrent readers
// and verifies retired_stores stays bounded, active reclamation happens, and zero torn reads occur.
void test_xmem_retired_store_reclamation_bounded_and_safe() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    xmem_set_defer_pool_view_commit_for_testing(true);

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr);

    constexpr size_t kPool = 400;
    size_t count = kPool;
    std::vector<uint64_t> pfn(kPool, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn.data()) == pool);

    // Set up a stable slot that we periodically relocate while a reader scans it, plus churn slots
    // that map isolated pages (allocating GuestHeap stores), merge into 2-page runs (retiring the
    // isolated store into st.retired_stores!), and unmap so epoch advances and stores reclaim.
    const uint64_t stable_va = W + 8 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&stable_va, 1, &pfn[0]) == 1);
    std::vector<uint8_t> stable_pat(k64K, 0x5Cu);
    CHECK(gw::copy_to_guest(stable_va, stable_pat.data(), k64K));

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reader_errors{0};
    std::atomic<uint64_t> reader_scans{0};
    std::thread reader([&] {
        std::vector<uint8_t> buf(k64K);
        while (!stop.load(std::memory_order_acquire)) {
            if (gw::copy_from_guest(buf.data(), stable_va, k64K)) {
                if (buf[0] != 0x5Cu || buf[k64K - 1] != 0x5Cu) {
                    reader_errors.fetch_add(1, std::memory_order_relaxed);
                }
                reader_scans.fetch_add(1, std::memory_order_release);
            }
        }
    });

    // Wait for the reader thread to be scheduled and complete at least one scan before starting
    // the writer churn so concurrent scanning is guaranteed even on busy 2-vCPU CI runners.
    while (reader_scans.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
    }

    const uint64_t unmap_two[2] = {0, 0};
    for (int iter = 0; iter < 180; ++iter) {
        const size_t p_idx = 2 + static_cast<size_t>(iter) * 2;
        const uint64_t slot0 = W + (32 + static_cast<uint64_t>(iter % 16) * 4) * k64K;
        const uint64_t slot1 = slot0 + k64K;
        // Map slot1 first -> allocates a GuestHeap store at S. Write non-zero bytes.
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&slot1, 1, &pfn[p_idx]) == 1);
        const uint8_t tag = static_cast<uint8_t>(1 + (iter & 0x7Fu));
        uint8_t word[8];
        std::memset(word, tag, sizeof(word));
        CHECK(gw::copy_to_guest(slot1, word, sizeof(word)));
        // Map slot0 (left of slot1) -> its store lands at S + 64 KiB (not S - 64 KiB), so
        // keep_window_run_locked deterministically relocates [slot0, slot1] into CompactSlab and
        // retires slot1's live GuestHeap store into st.retired_stores!
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&slot0, 1, &pfn[p_idx + 1]) == 1);
        uint8_t got[8] = {};
        CHECK(gw::copy_from_guest(got, slot1, sizeof(got)) && std::memcmp(got, word, sizeof(word)) == 0);
        // Unmap both slots -> advances retire_epoch and makes slot1 unmapped for safe reclamation.
        const uint64_t both[2] = {slot0, slot1};
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(both, 2, unmap_two) == 1);
    }

    stop.store(true, std::memory_order_release);
    reader.join();

    CHECK(reader_errors.load() == 0);
    CHECK(reader_scans.load() > 0);
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    // Retired stores were actively reclaimed and stayed strictly bounded (never leaked permanently).
    CHECK(xmem_retired_stores_reclaimed_for_testing() >= 150);
    CHECK(xmem_retired_store_count_for_testing() <= 32);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn.data()) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Regression 1a (#2419): deferred-pool pages mapped into BOTH a mirrored reservation (0x8_xxxx_xxxx)
// and the translated CPU window (0x4_xxxx_xxxx) in either order must always alias through
// window_slots (never committing the mirrored arena slot or homing the page inside the mirrored
// reservation), propagate write marks across both aliases, and keep translated runs relocatable
// with zero contiguity violations and zero split pairs.
void test_xmem_deferred_pool_view_mirrored_alias_and_relocation() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    xmem_set_defer_pool_view_commit_for_testing(true);

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    void* gpu_buf_win = pg6_xbox_XMemVirtualAlloc(nullptr, 1 * GiB, kWindowType, 0x21u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr && gpu_buf_win != nullptr);

    constexpr size_t kPool = 64;
    size_t count = kPool;
    std::vector<uint64_t> pfn(kPool, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn.data()) == pool);

    const uint64_t m_base = reinterpret_cast<uint64_t>(gpu_buf_win) - arena().guest_base();
    const uint64_t m_arena_base =
        reinterpret_cast<uint64_t>(gw::runtime_range_host(m_base)) - arena().guest_base();

    // Order A: map pfn[5] into mirrored reservation FIRST, then into translated CPU window.
    const uint64_t m_slot_a = m_base;
    const uint64_t t_slot_a = W + 32 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&m_slot_a, 1, &pfn[5]) == 1);
    // Mirrored arena backing must remain uncommitted (aliased, not homed in mirrored region).
    CHECK(arena().query(m_arena_base).state == playgta6::os::MemState::Reserve);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&t_slot_a, 1, &pfn[5]) == 1);
    CHECK(gw::slot_host(m_slot_a) != nullptr && gw::slot_host(m_slot_a) == gw::slot_host(t_slot_a));

    // Order B: map pfn[6] into translated CPU window FIRST, then into mirrored reservation.
    const uint64_t m_slot_b = m_base + 4 * k64K;
    const uint64_t t_slot_b = W + 40 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&t_slot_b, 1, &pfn[6]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&m_slot_b, 1, &pfn[6]) == 1);
    CHECK(arena().query(m_arena_base + 4 * k64K).state == playgta6::os::MemState::Reserve);
    CHECK(gw::slot_host(m_slot_b) != nullptr && gw::slot_host(m_slot_b) == gw::slot_host(t_slot_b));

    // Writes through one alias must be visible through the other AND propagate dirty marks via
    // MarkPass in BOTH orders.
    gw::MarkPass pass;
    pass.begin();
    std::vector<uint64_t> dirty;
    CHECK(pass.take_dirty(&dirty));  // drain initial map marks

    std::vector<uint8_t> pat_a(k64K, 0xA5u);
    std::vector<uint8_t> pat_b(k64K, 0x5Au);
    CHECK(gw::copy_to_guest(m_slot_a, pat_a.data(), k64K));
    CHECK(gw::copy_to_guest(t_slot_b, pat_b.data(), k64K));

    std::vector<uint8_t> got(k64K, 0);
    CHECK(gw::copy_from_guest(got.data(), t_slot_a, k64K) && got == pat_a);
    CHECK(gw::copy_from_guest(got.data(), m_slot_b, k64K) && got == pat_b);

    pass.begin();
    dirty.clear();
    CHECK(pass.take_dirty(&dirty));
    const uint64_t t_idx_a = (t_slot_a - W) / k64K;
    const uint64_t m_idx_a = (m_slot_a - W) / k64K;
    const uint64_t t_idx_b = (t_slot_b - W) / k64K;
    const uint64_t m_idx_b = (m_slot_b - W) / k64K;
    CHECK(std::find(dirty.begin(), dirty.end(), t_idx_a) != dirty.end());
    CHECK(std::find(dirty.begin(), dirty.end(), m_idx_a) != dirty.end());
    CHECK(std::find(dirty.begin(), dirty.end(), t_idx_b) != dirty.end());
    CHECK(std::find(dirty.begin(), dirty.end(), m_idx_b) != dirty.end());

    // Map neighbours next to t_slot_a and t_slot_b to force relocate_run_locked into CompactSlab:
    // must succeed with zero contiguity violations, zero split pairs, and keep mirrored aliases live.
    const uint64_t adj_a = t_slot_a + k64K;
    const uint64_t adj_b = t_slot_b + k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&adj_a, 1, &pfn[7]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&adj_b, 1, &pfn[8]) == 1);
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    CHECK(gw::slot_host(m_slot_a) == gw::slot_host(t_slot_a));
    CHECK(gw::slot_host(m_slot_b) == gw::slot_host(t_slot_b));
    CHECK(gw::copy_from_guest(got.data(), m_slot_a, k64K) && got == pat_a);
    CHECK(gw::copy_from_guest(got.data(), m_slot_b, k64K) && got == pat_b);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(gpu_buf_win));
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn.data()) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Regression 1b (#2419): large deferred pool (4,096 pages) with runs growing past 32 MiB (512
// pages) plus interleaved multi-run growth and concurrent WritePin must NOT hit O(R * F * log N)
// retired-frame reclamation stalls, linear 16-page slab explosion, or RelocationScope/arena deadlocks.
void test_xmem_deferred_pool_view_large_growth_reclaim_and_write_pin() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    xmem_set_defer_pool_view_commit_for_testing(true);

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr);

    constexpr size_t kPool = 4096;  // 256 MiB streaming pool
    size_t count = kPool;
    std::vector<uint64_t> pfn(kPool, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn.data()) == pool);

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Interleave 8 concurrently growing runs of 48 pages each (would collide every 16 pages
    //    under the old kDesiredPad=16 policy) and verify zero split pairs & intact data.
    constexpr size_t kRuns = 8;
    constexpr size_t kPagesPerRun = 48;
    size_t next_pfn = 0;
    for (size_t step = 0; step < kPagesPerRun; ++step) {
        for (size_t r = 0; r < kRuns; ++r) {
            const uint64_t slot = W + (static_cast<uint64_t>(r) * 128 + step) * k64K;
            CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&slot, 1, &pfn[next_pfn++]) == 1);
            const uint32_t tag = static_cast<uint32_t>((r << 16) | step);
            CHECK(gw::copy_to_guest(slot, &tag, sizeof(tag)));
        }
    }
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    for (size_t r = 0; r < kRuns; ++r) {
        for (size_t step = 0; step < kPagesPerRun; ++step) {
            const uint64_t slot = W + (static_cast<uint64_t>(r) * 128 + step) * k64K;
            uint32_t got_tag = 0;
            CHECK(gw::copy_from_guest(&got_tag, slot, sizeof(got_tag)));
            CHECK(got_tag == static_cast<uint32_t>((r << 16) | step));
        }
    }

    // 2. Grow a single contiguous run past the 32 MiB (512-page) slab boundary to 700 pages
    //    (43.75 MiB) while another thread periodically takes short WritePins on its head slot.
    //    Old linear (n + 32) slab growth allocated >12 slabs (>450 MiB) and stalled in O(R*F*logN)
    //    reclaim; geometric growth keeps CompactSlabs bounded and completes in milliseconds.
    constexpr size_t kBigRun = 700;
    const uint64_t big_base = W + 2048 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&big_base, 1, &pfn[next_pfn++]) == 1);
    const uint32_t head_magic = 0xDEADBEEFu;
    CHECK(gw::copy_to_guest(big_base, &head_magic, sizeof(head_magic)));

    std::atomic<bool> stop_pinner{false};
    std::atomic<uint32_t> pin_ops{0};
    std::thread pinner([&] {
        while (!stop_pinner.load(std::memory_order_acquire)) {
            gw::WritePin pin(big_base, k64K);
            uint32_t v = 0;
            if (gw::copy_from_guest(&v, big_base, sizeof(v))) {
                if (v == head_magic) {
                    pin_ops.fetch_add(1, std::memory_order_relaxed);
                }
            }
            pin.release();
            std::this_thread::yield();
        }
    });

    for (size_t i = 1; i < kBigRun; ++i) {
        const uint64_t slot = big_base + i * k64K;
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&slot, 1, &pfn[next_pfn++]) == 1);
        const uint32_t tag = static_cast<uint32_t>(0xBEEF0000u | i);
        CHECK(gw::copy_to_guest(slot, &tag, sizeof(tag)));
    }

    stop_pinner.store(true, std::memory_order_release);
    pinner.join();

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    CHECK(elapsed_ms < 10000);  // must complete quickly with zero quadratic stall
    // Geometric slab sizing keeps committed CompactSlabs well below linear 16-page explosion.
    CHECK(xmem_compact_slab_bytes_for_testing() <= (uint64_t{256} << 20));

    // Spot-check head, middle, and tail of the 700-page run + contiguous host address.
    const uint8_t* h0 = static_cast<const uint8_t*>(gw::slot_host(big_base));
    CHECK(h0 != nullptr);
    CHECK(static_cast<const uint8_t*>(gw::slot_host(big_base + (kBigRun - 1) * k64K)) ==
          h0 + (kBigRun - 1) * k64K);
    uint32_t v0 = 0, v_mid = 0, v_end = 0;
    CHECK(gw::copy_from_guest(&v0, big_base, sizeof(v0)) && v0 == head_magic);
    CHECK(gw::copy_from_guest(&v_mid, big_base + 350 * k64K, sizeof(v_mid)) &&
          v_mid == (0xBEEF0000u | 350u));
    CHECK(gw::copy_from_guest(&v_end, big_base + (kBigRun - 1) * k64K, sizeof(v_end)) &&
          v_end == (0xBEEF0000u | static_cast<uint32_t>(kBigRun - 1)));

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn.data()) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// Regression (#2419, #663): deferred 3.88 GiB streaming pool_view must live in the phantom VA
// space (above 16 GiB via xmem_windows::reserve_phantom), consuming 0 bytes of xmem_arena() VA
// space so GuestHeap + CompactSlabs can use the entire arena right up to its top without colliding
// with pool_view; VirtualQuery reports MEM_RESERVE and VirtualFree(MEM_RELEASE) cleanly releases
// the phantom pool_view and evacuates/frees CompactSlabs.
void test_xmem_deferred_pool_view_phantom_zero_arena_va() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;

    xmem_set_defer_pool_view_commit_for_testing(true);

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* gpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x3u, kGpuProtect);
    CHECK(cpu != nullptr && gpu != nullptr);

    const uint64_t arena_reserved_before = arena().reserved_bytes();
    const uint64_t arena_committed_before = arena().committed_bytes();
    const uint64_t arena_top = arena().space_base() + arena().space_size();
    // Measure the exact top of xmem_arena()'s normal reservation space (below any native shared
    // zone) before allocating the deferred 3.88 GiB pool_view.
    const uint64_t top_probe_before =
        arena().reserve(0, k64K, PageProtect::NoAccess, /*top_down=*/true);
    CHECK(top_probe_before != 0);
    const uint64_t usable_top = top_probe_before + k64K;
    CHECK(arena().release(top_probe_before));

    constexpr uint64_t kPoolViewBytes = 0xF890'0000ull;  // Series X 3.88 GiB streaming pool view
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, kPoolViewBytes, kWindowType, 0x23u, kCpuProtect);
    CHECK(pool != nullptr);

    const uint64_t pool_va = reinterpret_cast<uint64_t>(pool) - arena().guest_base();
    // Placed in phantom space (outside xmem_arena()), consuming 0 bytes of arena VA or commit.
    CHECK(pool_va >= xw::kPhantomBase && pool_va < xw::kPhantomLimit);
    CHECK(pool_va >= arena_top);
    CHECK(xw::is_phantom(pool_va, kPoolViewBytes));
    CHECK(arena().reserved_bytes() == arena_reserved_before);
    CHECK(arena().committed_bytes() == arena_committed_before);
    CHECK(xmem_memory_summary().virtual_reserved_bytes == 0);

    // Top of xmem_arena() is completely untouched (not occupied by a top-down 3.88 GiB pool_view).
    const uint64_t top_probe_after =
        arena().reserve(0, k64K, PageProtect::NoAccess, /*top_down=*/true);
    CHECK(top_probe_after == top_probe_before);
    CHECK(arena().release(top_probe_after));

    // VirtualQuery on a phantom-backed deferred pool_view returns valid MEM_RESERVE metadata.
    win32::MemoryBasicInformation mbi{};
    CHECK(win32::VirtualQuery(pool_va + 64 * k64K, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == win32::MEM_RESERVE);
    CHECK(mbi.allocation_base == pool_va);
    CHECK(mbi.base_address == pool_va + 64 * k64K);
    CHECK(mbi.region_size == kPoolViewBytes - 64 * k64K);

    // Commit-in-place / MEM_DECOMMIT on a phantom deferred pool_view must fail cleanly without
    // touching xmem_arena().
    CHECK(pg6_xbox_XMemVirtualAlloc(pool, k64K, kMemCommit, 0, kCpuProtect) == nullptr);
    CHECK(!win32::VirtualFree(pool_va, k64K, win32::MEM_DECOMMIT));
    CHECK(arena().committed_bytes() == arena_committed_before);

    // Fill xmem_arena() bottom-up right up to within 128 MiB of `usable_top`, proving the full
    // arena (including the upper 3.88 GiB that a top-down arena pool_view used to eat!) remains
    // available for GuestHeap + CompactSlabs without colliding with `pool_view`.
    std::vector<uint64_t> fillers;
    uint64_t filler_bytes = 0;
    const uint64_t usable_size = usable_top - arena().space_base();
    const uint64_t leave_headroom = uint64_t{128} << 20;  // 128 MiB for GuestHeap + CompactSlab
    const uint64_t target_fill =
        usable_size > arena_reserved_before + leave_headroom
            ? usable_size - arena_reserved_before - leave_headroom
            : 0;
    uint64_t remaining = target_fill;
    for (uint64_t chunk = 1 * GiB; chunk >= (uint64_t{16} << 20) && remaining >= (uint64_t{16} << 20);
         chunk >>= 1) {
        while (remaining >= chunk) {
            const uint64_t rva = arena().reserve(0, chunk, PageProtect::NoAccess, /*top_down=*/false);
            if (rva == 0) {
                break;
            }
            fillers.push_back(rva);
            filler_bytes += chunk;
            remaining -= chunk;
        }
    }
    // We must have been able to consume well into the upper 3.88 GiB of usable arena VA space!
    CHECK(target_fill < (uint64_t{16} << 20) || filler_bytes > 0);
    CHECK(usable_size < kPoolViewBytes + leave_headroom ||
          arena().reserved_bytes() > usable_size - kPoolViewBytes);

    constexpr size_t kPool = 64;
    size_t count = kPool;
    std::vector<uint64_t> pfn(kPool, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn.data()) == pool);

    // Map an isolated page (GuestHeap store) and a 4-page out-of-order run (CompactSlab) while
    // xmem_arena() is filled to within 128 MiB of its top.
    const uint64_t iso_slot = W + 8 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&iso_slot, 1, &pfn[0]) == 1);
    std::vector<uint8_t> iso_pat(k64K, 0x4Du);
    CHECK(gw::copy_to_guest(iso_slot, iso_pat.data(), k64K));

    const uint64_t run_base = W + 64 * k64K;
    const uint64_t s0 = run_base;
    const uint64_t s1 = run_base + k64K;
    const uint64_t s2 = run_base + 2 * k64K;
    const uint64_t s3 = run_base + 3 * k64K;
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s0, 1, &pfn[10]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s2, 1, &pfn[12]) == 1);
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s3, 1, &pfn[13]) == 1);
    std::vector<uint8_t> b0(k64K, 0xA1u), b1(k64K, 0xB2u), b2(k64K, 0xC3u), b3(k64K, 0xD4u);
    CHECK(gw::copy_to_guest(s0, b0.data(), k64K));
    CHECK(gw::copy_to_guest(s2, b2.data(), k64K));
    CHECK(gw::copy_to_guest(s3, b3.data(), k64K));
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&s1, 1, &pfn[11]) == 1);
    CHECK(gw::copy_to_guest(s1, b1.data(), k64K));

    CHECK(g_violation == 0);
    CHECK(gw::stats().split_pairs == 0);
    CHECK(xmem_compact_slab_bytes_for_testing() > 0);
    const uint8_t* h0 = static_cast<const uint8_t*>(gw::slot_host(s0));
    CHECK(h0 != nullptr);
    const uint64_t h0_va = reinterpret_cast<uint64_t>(h0) - arena().guest_base();
    CHECK(h0_va >= arena().space_base() && h0_va < arena_top);
    CHECK(static_cast<const uint8_t*>(gw::slot_host(s3)) == h0 + 3 * k64K);

    for (const uint64_t rva : fillers) {
        CHECK(arena().release(rva));
    }
    fillers.clear();

    // VirtualFree(MEM_RELEASE) on the phantom pool_view must cleanly release phantom bookkeeping,
    // evacuate CompactSlab pages to GuestHeap stores, and free all CompactSlabs.
    CHECK(win32::VirtualFree(pool_va, 0, win32::MEM_RELEASE));
    CHECK(!xw::is_phantom(pool_va));
    CHECK(xmem_compact_slab_bytes_for_testing() == 0);
    win32::MemoryBasicInformation mbi_after{};
    CHECK(win32::VirtualQuery(pool_va, &mbi_after, sizeof(mbi_after)) == sizeof(mbi_after));
    CHECK(mbi_after.state == win32::MEM_FREE);

    std::vector<uint8_t> got(k64K, 0);
    CHECK(gw::copy_from_guest(got.data(), iso_slot, k64K) && got == iso_pat);
    CHECK(gw::copy_from_guest(got.data(), s0, k64K) && got == b0);
    CHECK(gw::copy_from_guest(got.data(), s1, k64K) && got == b1);
    CHECK(gw::copy_from_guest(got.data(), s2, k64K) && got == b2);
    CHECK(gw::copy_from_guest(got.data(), s3, k64K) && got == b3);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(gpu));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn.data()) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

// #2419: the XMem event ring keeps each window slot's own history of what it showed.
void test_xmem_event_ring_slot_history() {
    namespace ring = playgta6::os::xmem_ring;
    gw::reset_for_testing();
    gw::set_enabled(true);
    Pages pages;
    CHECK(gw::map_slot(W, pages.page(0)));  // before recording: not kept
    ring::enable(0, 1024);
    CHECK(ring::active());
    CHECK(gw::map_slot(W, pages.page(1)));
    CHECK(gw::unmap_slot(W));
    CHECK(gw::map_alias_slot(W + k64K, pages.page(2)));
    ring::record(ring::Kind::DsEnd, W + 100, 0x1234, 3 * k64K, 1, W + 100, 3 * k64K);  // covers slots 0..3
    const auto h0 = ring::slot_history(W + 77);
    CHECK(h0.size() == 3);
    if (h0.size() == 3) {
        const auto page = [&](int i) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pages.page(i))); };
        CHECK(h0[0].kind == ring::Kind::WinMap && h0[0].a == W && h0[0].b == page(1) && h0[0].c == page(0));
        CHECK(h0[1].kind == ring::Kind::WinUnmap && h0[1].c == page(1));
        CHECK(h0[2].kind == ring::Kind::DsEnd && h0[2].a == W + 100 && h0[2].seq > h0[1].seq);
    }
    const auto h1 = ring::slot_history(W + k64K);
    CHECK(h1.size() == 2 && h1[0].kind == ring::Kind::WinMap && h1[0].d == 1);
    CHECK(ring::slot_history(W + 3 * k64K).size() == 1);
    CHECK(ring::slot_history(W + 4 * k64K).empty());
    CHECK(ring::snapshot().size() == 4);
    CHECK(ring::dump(W, 2, "test", 1000) == 1 + h0.size() + 2);  // header, slot W - 64K (none), slot W, tail
    ring::disable();
    CHECK(!ring::active());
    CHECK(gw::map_slot(W, pages.page(3)));
    CHECK(ring::slot_history(W).size() == 3);  // nothing recorded while off
    gw::reset_for_testing();
}

int main() {
    std::printf("test_guest_window\n");
    test_xmem_event_ring_slot_history();
    test_table_translation_and_copies();
    test_slow_path_helpers();
    test_com_bridge_window();
    test_xmem_translated_cpu_window();
    test_xmem_window_run_keeper();
    test_xmem_run_keeper_stays_in_the_pool();
    test_write_marks();
    test_xmem_physical_reservations_in_the_window();
    test_xmem_committed_regions_in_the_window();
    test_xmem_aliases_in_the_window();
    test_xmem_concurrent_map_unmap_in_the_window();
    test_xmem_mirrored_alias_contiguity_zero_split_pairs();
    test_xmem_concurrent_relocation_no_torn_reads();
    test_xmem_concurrent_write_pin_and_relocation();
    test_xmem_blocking_sync_waits_do_not_deadlock_relocation();
    test_split_page_bounce_buffers_sync_primitives_resolve_canonical_va();
    test_xmem_mirrored_mixed_primary_and_alias_no_fatal_trap();
    test_range_view_holds_the_arena_lock_in_the_window();
    test_xmem_mirrored_2mb_page_maps_all_32_slots();
    test_shared_view_unmap_never_faults_a_locked_reader();
    test_diagnostic_reads_do_not_block_on_a_held_arena_lock();
    test_fast_dirty_scan_and_take_written();
    test_at_most_half_marked_boundaries();
    test_slot_index_stress_and_parity();
    test_string_window_fast_path_and_bounce();
    test_numeric_string_window_and_perf();
    test_xmem_deferred_pool_view_compact_slabs_and_evacuation();
    test_xmem_retired_store_reclamation_bounded_and_safe();
    test_xmem_deferred_pool_view_mirrored_alias_and_relocation();
    test_xmem_deferred_pool_view_large_growth_reclaim_and_write_pin();
    test_xmem_deferred_pool_view_phantom_zero_arena_va();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_guest_window: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_guest_window: all tests passed\n");
    return 0;
}

// Backlog 29: the memory budget map (os/memory_budget.h), XMem's per-kind summary and the
// ranged /userdata overlay read that replaced a whole-file copy per DirectStorage read.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "os/guest_heap.h"
#include "os/linear_memory_report.h"
#include "os/memory_budget.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_scarlett.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_memory_budget.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os;

void test_totals_and_json() {
    MemoryBudgetInput in;
    in.arena_committed = uint64_t{3} << 30;
    in.shadow_resident = uint64_t{1} << 30;
    in.shadow_covered = uint64_t{5} << 30;
    in.gpu_texture_bytes = 700;
    in.gpu_parked_bytes = 100;
    in.xmem_pages_nominal = 4 << 20;
    in.xmem_pages_resident = 1 << 20;
    const MemoryBudgetTotals t = memory_budget_totals(in);
    CHECK(t.host_private == (uint64_t{4} << 30));  // covered-but-unallocated shadow costs nothing
    CHECK(t.gpu_visible == 700);                   // parked textures are a subset
    CHECK(t.wasm_headroom == static_cast<int64_t>(uint64_t{12} << 30));
    CHECK(t.xmem_pages_saved == (3u << 20));
    in.arena_committed = uint64_t{17} << 30;
    CHECK(memory_budget_totals(in).wasm_headroom < 0);  // over the browser limit shows negative
    const std::string j = memory_budget_json(in);
    CHECK(j.front() == '{' && j.back() == '}');
    CHECK(j.find("\"pages_not_backed_bytes\": 3145728") != std::string::npos);
    CHECK(j.find("\"headroom\": -") != std::string::npos);
}

void test_process_view() {
    MemoryBudgetInput in;
    // Defaults: the whole process section is zero (no platform call) and the JSON stays well formed.
    MemoryBudgetTotals t0 = memory_budget_totals(in);
    CHECK(t0.host_unattributed == 0);
    const std::string j0 = memory_budget_json(in);
    CHECK(j0.find("\"process\": {\"private\": 0") != std::string::npos);
    CHECK(j0.find("\"top_private_outside_arena\": []") != std::string::npos);

    in.shadow_resident = 100;
    in.shader_pack_index_bytes = 10;
    in.stage_reflection_bytes = 40;
    in.commit_map.other_private = 1000;
    in.commit_map.top_bytes[0] = 600;
    in.commit_map.top_base[0] = 4096;
    in.commit_map.size_bytes[0] = 16u << 20;
    in.commit_map.size_count[0] = 8;
    CHECK(memory_budget_totals(in).host_unattributed == 850);  // 1000 - (100 + 10 + 40)
    const std::string j = memory_budget_json(in);
    CHECK(j.find("\"top_private_outside_arena\": [{\"base\": 4096, \"bytes\": 600}]") != std::string::npos);
    CHECK(j.find("\"large_allocs_by_size\": [{\"bytes\": 16777216, \"count\": 8}]") != std::string::npos);
    CHECK(j.find("\"unattributed\": 850") != std::string::npos);
    CHECK(j.back() == '}');
}

void test_o54_reclaim_and_slack_telemetry() {
    // Default inputs keep all new fields 0 (backward compatible).
    MemoryBudgetInput empty;
    const MemoryBudgetTotals t0 = memory_budget_totals(empty);
    CHECK(t0.guest_heap_slack == 0);
    CHECK(t0.arena_peak_committed == 0);
    CHECK(t0.arena_reclaimed_bytes == 0);
    CHECK(t0.guest_heap_reclaimed_bytes == 0);

    // Explicit slack & reclamation numbers.
    MemoryBudgetInput in;
    in.arena_reserved = uint64_t{64} << 20;
    in.arena_committed = uint64_t{10} << 20;
    in.arena_peak_committed = uint64_t{24} << 20;
    in.arena_reclaimed_bytes = uint64_t{14} << 20;
    in.guest_heap_committed = uint64_t{6} << 20;
    in.guest_heap_live = uint64_t{2} << 20;
    in.guest_heap_reclaimed_bytes = uint64_t{8} << 20;
    const MemoryBudgetTotals t = memory_budget_totals(in);
    CHECK(t.guest_heap_slack == (uint64_t{4} << 20));
    CHECK(t.arena_peak_committed == (uint64_t{24} << 20));
    CHECK(t.arena_reclaimed_bytes == (uint64_t{14} << 20));
    CHECK(t.guest_heap_reclaimed_bytes == (uint64_t{8} << 20));

    // When guest_heap_live > guest_heap_committed (defensive), slack clamps cleanly to 0.
    MemoryBudgetInput clamped = in;
    clamped.guest_heap_live = clamped.guest_heap_committed + 1024;
    CHECK(memory_budget_totals(clamped).guest_heap_slack == 0);

    const std::string j = memory_budget_json(in);
    CHECK(j.find("\"guest_heap_slack\": 4194304") != std::string::npos);
    CHECK(j.find("\"arena_peak_committed\": 25165824") != std::string::npos);
    CHECK(j.find("\"arena_reclaimed_bytes\": 14680064") != std::string::npos);
    CHECK(j.find("\"guest_heap_reclaimed_bytes\": 8388608") != std::string::npos);

    // Live arena + GuestHeap integration into MemoryBudgetInput.
    VirtualMemoryArena arena(kDefaultArenaBase, uint64_t{64} << 20, ArenaPlacement::Anywhere);
    CHECK(arena.valid());
    if (arena.valid()) {
        GuestHeap heap(arena);
        std::vector<uint64_t> ptrs;
        for (int i = 0; i < 400; ++i) {
            ptrs.push_back(heap.alloc(16384));
        }
        for (uint64_t p : ptrs) {
            CHECK(heap.free(p));
        }
        const GuestHeapStats hs = heap.stats();
        MemoryBudgetInput live;
        live.arena_reserved = arena.reserved_bytes();
        live.arena_committed = arena.committed_bytes();
        live.arena_peak_committed = arena.peak_committed_bytes();
        live.arena_reclaimed_bytes = arena.decommitted_bytes_total();
        live.guest_heap_committed = hs.committed_bytes;
        live.guest_heap_live = hs.live_bytes;
        live.guest_heap_reclaimed_bytes = hs.reclaimed_bytes;
        const MemoryBudgetTotals lt = memory_budget_totals(live);
        CHECK(lt.arena_peak_committed > lt.host_private);
        CHECK(lt.arena_reclaimed_bytes >= GuestHeap::kSegmentSize);
        CHECK(lt.guest_heap_reclaimed_bytes >= GuestHeap::kSegmentSize);
        CHECK(lt.guest_heap_slack <= GuestHeap::kSegmentSize);
        heap.reclaim_empty_segments();
    }
}

// #2419: committed_layout (bands, top / highest reservations) and the linear-memory JSON.
void test_linear_memory_layout() {
    const uint64_t MiB = uint64_t{1} << 20;
    VirtualMemoryArena arena(kDefaultArenaBase, 64 * MiB, ArenaPlacement::Anywhere);
    CHECK(arena.valid());
    if (!arena.valid()) {
        return;
    }
    const uint64_t low = arena.reserve(0, 8 * MiB);
    const uint64_t high = arena.reserve(0, 8 * MiB);
    CHECK(low != 0 && high > low);
    CHECK(arena.commit(low, 6 * MiB, PageProtect::ReadWrite));
    CHECK(arena.commit(high + 4 * MiB, 64 * 1024, PageProtect::ReadWrite));
    const VirtualMemoryArena::CommittedLayout l = arena.committed_layout(16 * MiB, 4);
    CHECK(l.band_size == 16 * MiB);
    CHECK(l.band_committed.size() == 4);
    uint64_t sum = 0;
    for (uint64_t b : l.band_committed) {
        sum += b;
    }
    CHECK(sum == 6 * MiB + 64 * 1024);
    CHECK(l.highest_committed_end == high + 4 * MiB + 64 * 1024);
    CHECK(l.top.size() == 2 && l.top[0].base == low && l.top[0].committed == 6 * MiB);
    CHECK(l.highest.size() == 2 && l.highest[0].base == high && l.highest[0].committed_end == l.highest_committed_end);
    CHECK(arena.decommit(low, 6 * MiB));
    const VirtualMemoryArena::CommittedLayout after = arena.committed_layout(16 * MiB, 1);
    CHECK(after.top.size() == 1 && after.top[0].base == high);

    LinearMemoryInput in;
    in.heap_size = uint64_t{6} << 30;
    in.runtime_limit = uint64_t{4} << 30;
    in.runtime_break = uint64_t{1} << 30;
    in.arena_committed = 512 * MiB;
    in.arena_space_base = kDefaultArenaBase;
    in.layout = l;
    in.layout.touched_bytes = 768 * MiB;
    in.compact_slab_max_end = 0x140000000;
    const std::string j = linear_memory_json(in);
    CHECK(j.find("\"heap_size\":6442450944") != std::string::npos);
    CHECK(j.find("\"above_break\":3221225472") != std::string::npos);
    CHECK(j.find("\"span\":2147483648") != std::string::npos);
    CHECK(j.find("\"decommitted_resident\":268435456") != std::string::npos);
    CHECK(j.find("\"never_touched\":1342177280") != std::string::npos);
    CHECK(j.find("\"max_end\":\"0x140000000\"") != std::string::npos);
    CHECK(j.find("\"bands\":[[\"0x100000000\",") != std::string::npos);
    CHECK(j.front() == '{' && j.back() == '}');
}

void test_xmem_summary() {
    scarlett::xmem_reset_for_testing();
    const scarlett::XMemMemorySummary before = scarlett::xmem_memory_summary();
    CHECK(before.pages == 0 && before.resident_page_bytes == 0);
    size_t count = 4;
    uint64_t pfns[4] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &count, pfns) == 1);
    scarlett::XMemMemorySummary m = scarlett::xmem_memory_summary();
    CHECK(m.pages == 4);
    CHECK(m.physical_pages_bytes == 4 * (64u << 10));
    CHECK(m.pages_unbacked == 4 && m.resident_page_bytes == 0);  // reserved, nothing committed
    void* mapped = pg6_xbox_XMemMapPhysicalPages(nullptr, 2, pfns);
    CHECK(mapped != nullptr);
    m = scarlett::xmem_memory_summary();
    CHECK(m.pages_unbacked == 2);  // the two mapped pages got bytes, the others stay free
    CHECK(m.resident_page_bytes == 2 * (64u << 10));
    CHECK(m.owned_block_bytes == 2 * (64u << 10));
    CHECK(pg6_xbox_XMemFreePhysicalPages(4, pfns) == 1);
    CHECK(scarlett::xmem_memory_summary().pages == 0);
    scarlett::xmem_reset_for_testing();
}

void test_userdata_range() {
    win32::clear_userdata_overlay();
    std::vector<uint8_t> data(1000);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(i * 7);
    }
    win32::write_userdata_file("/userdata/mb.bin", data);
    uint64_t size = 0;
    CHECK(win32::userdata_file_size("/userdata/mb.bin", &size) && size == 1000);
    uint8_t buf[16] = {};
    CHECK(win32::read_userdata_range("/userdata/mb.bin", 100, buf, sizeof(buf)));
    CHECK(std::memcmp(buf, data.data() + 100, sizeof(buf)) == 0);
    CHECK(win32::read_userdata_range("/userdata/mb.bin", 984, buf, sizeof(buf)));  // exactly to the end
    CHECK(!win32::read_userdata_range("/userdata/mb.bin", 985, buf, sizeof(buf)));
    CHECK(!win32::read_userdata_range("/userdata/mb.bin", 1001, buf, 0));
    CHECK(!win32::userdata_file_size("/userdata/none.bin", &size));
    CHECK(!win32::read_userdata_range("/userdata/none.bin", 0, buf, 1));
    win32::clear_userdata_overlay();
}
}  // namespace

int main() {
    test_totals_and_json();
    test_process_view();
    test_o54_reclaim_and_slack_telemetry();
    test_linear_memory_layout();
    test_xmem_summary();
    test_userdata_range();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_memory_budget: ok");
    return 0;
}

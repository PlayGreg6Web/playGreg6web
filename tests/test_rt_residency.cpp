// Unit tests for gpu/rt_residency.h: address_sources parsing, dispatch residency planning (root
// params / root constants / user data, BVH roots through a TLAS), the structures_unavailable gate and
// the fault tracker.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "gpu/gfx10_descriptors.h"
#include "gpu/rt_arena.h"
#include "gpu/rt_bvh.h"
#include "gpu/rt_bvh_builder_bridge.h"
#include "gpu/rt_residency.h"
#include "gpu/rt_tlas_descriptor.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_rt_residency.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
using namespace playgta6::gpu;
using namespace playgta6::gpu::rt_residency;

struct Guest {
    std::map<uint64_t, uint32_t> dw;
    bool read(uint64_t a, void* dst, size_t n) const {
        auto* p = static_cast<uint32_t*>(dst);
        for (size_t i = 0; i < n / 4; ++i) {
            const auto it = dw.find(a + 4 * i);
            p[i] = it == dw.end() ? 0u : it->second;
        }
        return true;
    }
};

constexpr uint64_t kBlasA = 0x100000, kBlasB = 0x300000, kTlas = 0x200000;

Guest make_guest() {
    Guest g;
    const auto blas = [&](uint64_t at, uint32_t slots) {
        g.dw[at] = rt_bvh::kHeaderVersion | rt_bvh::kHeaderFlagBottomLevel;
        g.dw[at + 4] = slots;
    };
    blas(kBlasA, 1024);  // 64 KiB -> exactly one page
    blas(kBlasB, 2048);  // 128 KiB -> two pages
    g.dw[kTlas] = rt_bvh::kHeaderVersion;
    g.dw[kTlas + 4] = 16;      // 1 KiB
    g.dw[kTlas + 12] = 3;      // 3 instances (two share a BLAS)
    g.dw[kTlas + 10 * 4] = 64; // instances start at +64 (StructureHeader::elements_offset_bytes)
    const uint64_t blases[3] = {kBlasA, kBlasB, kBlasA};
    for (int i = 0; i < 3; ++i) {
        const uint64_t at = kTlas + 64 + rt_bvh::kInstanceNodeBytes * i;
        g.dw[at + 14 * 4] = 5;  // blas_root_node
        g.dw[at + 15 * 4] = static_cast<uint32_t>(blases[i] >> 8);
    }
    return g;
}

DispatchInputs inputs(const Guest& g) {
    DispatchInputs in;
    in.root_param = [](uint32_t i, uint64_t* va) {
        if (i == 1) { *va = 0x500000; return true; }
        if (i == 2) { *va = 0; return true; }  // null
        return false;
    };
    in.root_constant = [](uint32_t i, uint32_t d, uint32_t* v) {
        if (i != 0) return false;
        const uint64_t tlas = kTlas;
        if (d == 4) { *v = static_cast<uint32_t>(tlas); return true; }
        if (d == 5) { *v = static_cast<uint32_t>(tlas >> 32); return true; }
        return false;
    };
    in.user_data = [](uint32_t i, uint32_t* v) {
        if (i == 8) { *v = 0x00700000; return true; }
        if (i == 9) { *v = 0; return true; }
        return false;
    };
    in.read_guest = [&g](uint64_t a, void* d, size_t n) { return g.read(a, d, n); };
    return in;
}

void test_parse() {
    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(
        R"([{"kind":"root_param","index":3,"extent":65536},
            {"kind":"root_constants","index":0,"dword":4,"bvh_root":true},
            {"kind":"user_data","index":8}])", &s, &err));
    CHECK(s.size() == 3);
    CHECK(s[0].kind == SourceKind::RootParam && s[0].index == 3 && s[0].extent == 65536 && !s[0].bvh_root);
    CHECK(s[1].kind == SourceKind::RootConstants && s[1].dword == 4 && s[1].bvh_root && s[1].extent == 1);
    CHECK(s[2].kind == SourceKind::UserData && s[2].index == 8);
    CHECK(!parse_address_sources(R"([{"kind":"nope","index":1}])", &s, &err));
    CHECK(!parse_address_sources(R"([{"kind":"root_param"}])", &s, &err));
    CHECK(!parse_address_sources("{", &s, &err));
    CHECK(parse_address_sources("[]", &s, &err) && s.empty());
}

void test_plan_and_prepare() {
    const Guest g = make_guest();
    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(
        R"([{"kind":"root_param","index":1,"extent":70000},
            {"kind":"root_param","index":2},
            {"kind":"root_param","index":9},
            {"kind":"root_constants","index":0,"dword":4,"bvh_root":true},
            {"kind":"user_data","index":8,"extent":4}])", &s, &err));
    rt_arena::Arena arena(1, 64);
    Plan plan;
    const Outcome o = prepare_dispatch(arena, s, inputs(g), &plan);
    CHECK(o.ok);
    CHECK(plan.unresolved == 2);  // the null param and the unbound one
    CHECK(plan.structures == 3);  // TLAS + two distinct BLAS (visited once)
    // Resident: root_param 0x500000 + 70000 B (2 pages), TLAS 1 page, BLAS A 1 page, BLAS B 2 pages.
    CHECK(arena.is_resident(rt_arena::page_of(0x500000)) && arena.is_resident(rt_arena::page_of(0x500000) + 1));
    CHECK(arena.is_resident(rt_arena::page_of(kTlas)));
    CHECK(arena.is_resident(rt_arena::page_of(kBlasA)));
    CHECK(arena.is_resident(rt_arena::page_of(kBlasB)) && arena.is_resident(rt_arena::page_of(kBlasB) + 1));
    CHECK(arena.is_resident(rt_arena::page_of(0x700000)));
}

void test_unresolved_reasons() {
    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(
        R"([{"kind":"root_param","index":2},{"kind":"root_param","index":9},
            {"kind":"user_data","index":20},{"kind":"user_data","index":30},{"kind":"user_data","index":8}])", &s, &err));
    const Guest g = make_guest();
    DispatchInputs in = inputs(g);
    in.user_data_failure = [](uint32_t i) { return i == 30 ? Unresolved::DescriptorTable : Unresolved::OutOfRange; };
    const Plan plan = plan_dispatch(s, in, nullptr);
    CHECK(plan.unresolved == 4);
    CHECK(plan.unresolved_by_reason[static_cast<size_t>(Unresolved::Null)] == 1);
    CHECK(plan.unresolved_by_reason[static_cast<size_t>(Unresolved::Unbound)] == 1);
    CHECK(plan.unresolved_by_reason[static_cast<size_t>(Unresolved::OutOfRange)] == 1);
    CHECK(plan.unresolved_by_reason[static_cast<size_t>(Unresolved::DescriptorTable)] == 1);
    CHECK(plan.ranges.size() == 1 && plan.ranges[0].first == 0x700000);
    const Plan none = plan_dispatch(s, DispatchInputs{}, nullptr);
    CHECK(none.unresolved_by_reason[static_cast<size_t>(Unresolved::NoInput)] == 5);
}

void test_descriptor_table() {
    Guest g = make_guest();
    const uint64_t table = 0x900000;
    const auto put = [&](uint32_t slot, const uint32_t* w, int n) {
        for (int i = 0; i < n; ++i) g.dw[table + slot * 32 + i * 4] = w[i];
    };
    gfx10::BufferResource b;
    b.format = gfx10::Fmt::F32;
    uint32_t w[8] = {};
    b.base = 0x700000;
    b.stride = 16;
    b.num_records = 256;
    gfx10::encode(b, w);
    CHECK(gfx10::classify_slot(w) == gfx10::SlotContent::Buffer);
    put(0, w, 8);
    // slot 1 stays zero; slot 2 is garbage (not a buffer); slot 3 a second buffer; slot 4 unreadable.
    const uint32_t junk[8] = {1, 2, 3, 0x7fffffffu, 5, 6, 7, 8};
    put(2, junk, 8);
    b.base = 0x710000;
    b.stride = 0;
    b.num_records = 4096;
    gfx10::encode(b, w);
    put(3, w, 8);
    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(R"([{"kind":"user_data","index":30}])", &s, &err));
    DispatchInputs in = inputs(g);
    in.user_data_failure = [](uint32_t) { return Unresolved::DescriptorTable; };
    in.read_guest = [&](uint64_t a, void* dst, size_t n) { return a < table + 4 * 32 ? g.read(a, dst, n) : false; };
    in.descriptor_table = [&](uint32_t idx, DescriptorTableRef* t) {
        if (idx != 30) return false;
        t->address = table;
        t->count = 5;
        return true;
    };
    Plan plan = plan_dispatch(s, in, nullptr);
    CHECK(plan.unresolved == 0 && plan.tables_followed == 1 && plan.table_buffers == 2);
    CHECK(plan.ranges.size() == 2 && plan.ranges[0].first == 0x700000 && plan.ranges[0].second == 4096);
    CHECK(plan.ranges[1].first == 0x710000 && plan.ranges[1].second == 4096);
    CHECK(plan.table_skips[static_cast<size_t>(TableSkip::Zero)] == 1);
    CHECK(plan.table_skips[static_cast<size_t>(TableSkip::NotBuffer)] == 1);
    CHECK(plan.table_skips[static_cast<size_t>(TableSkip::Unreadable)] == 1);
    // Bounded: a huge table is clamped to kMaxTableDescriptors and counted.
    in.descriptor_table = [&](uint32_t, DescriptorTableRef* t) {
        t->address = table;
        t->count = 100000;
        return true;
    };
    plan = plan_dispatch(s, in, nullptr);
    CHECK(plan.table_skips[static_cast<size_t>(TableSkip::Truncated)] == 1);
    CHECK(plan.table_skips[static_cast<size_t>(TableSkip::Unreadable)] == kMaxTableDescriptors - 4);
    // A table the bridge cannot resolve stays descriptor_table.
    in.descriptor_table = [](uint32_t, DescriptorTableRef*) { return false; };
    plan = plan_dispatch(s, in, nullptr);
    CHECK(plan.unresolved_by_reason[static_cast<size_t>(Unresolved::DescriptorTable)] == 1 && plan.ranges.empty());
}

void test_unavailable_and_bad() {
    Guest g = make_guest();
    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(R"([{"kind":"root_constants","index":0,"dword":4,"bvh_root":true}])", &s, &err));
    // A GPU-built TLAS cannot be walked.
    rt_arena::Arena arena(1, 64);
    arena.ensure_page(rt_arena::page_of(kTlas));
    arena.mark_gpu_written(rt_arena::page_of(kTlas));
    Plan plan;
    Outcome o = prepare_dispatch(arena, s, inputs(g), &plan);
    CHECK(!o.ok && o.reason == rt_arena::SkipReason::StructuresUnavailable);
    CHECK(arena.stats().skips[static_cast<size_t>(rt_arena::SkipReason::StructuresUnavailable)] == 1);
    CHECK(!arena.is_resident(rt_arena::page_of(kBlasA)));  // nothing was made resident
    // Unreadable guest memory is the same skip.
    rt_arena::Arena a2(1, 64);
    DispatchInputs in = inputs(g);
    in.read_guest = nullptr;
    o = prepare_dispatch(a2, s, in);
    CHECK(!o.ok && o.reason == rt_arena::SkipReason::StructuresUnavailable);
    // A bvh_root that is not a structure: counted, only its header page is made resident.
    g.dw[kTlas] = 0;
    rt_arena::Arena a3(1, 64);
    Plan p3;
    o = prepare_dispatch(a3, s, inputs(g), &p3);
    CHECK(o.ok && p3.bad_headers == 1 && p3.structures == 0);
    CHECK(a3.is_resident(rt_arena::page_of(kTlas)) && !a3.is_resident(rt_arena::page_of(kBlasA)));

    // An unreadable child BLAS inside a valid TLAS (e.g. stale/freed instance) is skipped as a
    // bad header without aborting the entire RT dispatch or dropping valid sibling BLASes.
    Guest g4 = make_guest();
    DispatchInputs in4 = inputs(g4);
    in4.read_guest = [&g4](uint64_t a, void* dst, size_t n) {
        if (a >= kBlasB && a < kBlasB + 0x10000) return false;  // kBlasB unmapped
        return g4.read(a, dst, n);
    };
    rt_arena::Arena a4(1, 64);
    Plan p4;
    o = prepare_dispatch(a4, s, in4, &p4);
    CHECK(o.ok && p4.structures == 2 && p4.bad_headers == 1);
    CHECK(a4.is_resident(rt_arena::page_of(kTlas)) && a4.is_resident(rt_arena::page_of(kBlasA)));
}

void test_arena_full() {
    const Guest g = make_guest();
    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(R"([{"kind":"root_constants","index":0,"dword":4,"bvh_root":true}])", &s, &err));
    rt_arena::Arena tiny(1, 2);  // the structure set needs 4 pages
    const Outcome o = prepare_dispatch(tiny, s, inputs(g));
    CHECK(!o.ok && o.reason == rt_arena::SkipReason::ArenaFull);
}

void test_faults() {
    rt_arena::Arena arena(1, 16);
    FaultTracker t;
    uint32_t w[kStatsWords] = {};
    CHECK(!t.consume(w, kStatsWords, arena));  // quiet frame
    w[0] = 5;
    w[1] = 5;
    w[2] = 100 + 1;
    w[3] = 100 + 1;  // duplicate
    w[4] = 200 + 1;
    w[5] = 300 + 1;
    arena.ensure_page(300);  // already resident
    arena.take_uploads();
    CHECK(t.consume(w, kStatsWords, arena));
    CHECK(t.stats().faults == 5);
    CHECK(t.stats().pages_serviced == 2 && t.stats().pages_already_resident == 1);
    CHECK(arena.is_resident(100) && arena.is_resident(200));
    CHECK(arena.take_uploads().size() == 2);  // they upload with the next dispatch
    CHECK(arena.stats().faults == 5);
    // The caller cleared words 1..31; word 0 keeps counting.
    std::memset(w + 1, 0, sizeof(w) - 4);
    w[0] = 7;
    w[1] = 40;  // log overflow: 30 recorded + 10 unlogged
    for (uint32_t i = 0; i < kFaultLogEntries; ++i) w[2 + i] = 1000 + i + 1;
    CHECK(t.consume(w, kStatsWords, arena));
    CHECK(t.stats().faults == 7);
    CHECK(t.stats().unlogged == 10);
    CHECK(t.stats().pages_serviced + t.stats().pages_unserviceable == 2 + 30);
    CHECK(t.stats().pages_unserviceable > 0);  // the 16-page arena cannot hold them
    CHECK(t.json().find("\"pages_serviced\"") != std::string::npos);
}

void test_40bit_overflow_and_bounded_walk() {
    // 1) parse_address_sources rejects null output pointer and negative/out-of-range numeric indices.
    std::string err;
    CHECK(!parse_address_sources("[]", nullptr, &err));
    std::vector<AddressSource> parsed;
    CHECK(!parse_address_sources(R"([{"kind":"root_param","index":-1}])", &parsed, &err));
    CHECK(!parse_address_sources(R"([{"kind":"root_param","index":5000000000}])", &parsed, &err));
    CHECK(!parse_address_sources(R"([{"kind":"root_constants","index":0,"dword":-2}])", &parsed, &err));

    // 2) 40-bit boundary wrap guard in Walker::gpu_owned() and Walker::walk().
    constexpr uint64_t kNearTop = 0xFFFFFFFC00ull;  // 1 KiB below 40-bit ceiling
    Guest g;
    g.dw[kNearTop] = rt_bvh::kHeaderVersion | rt_bvh::kHeaderFlagBottomLevel;
    g.dw[kNearTop + 4] = 64;  // 4 KiB -> overflows 40-bit address space!

    std::vector<AddressSource> src;
    CHECK(parse_address_sources(R"([{"kind":"root_param","index":0,"bvh_root":true}])", &src, &err));

    DispatchInputs in;
    in.root_param = [](uint32_t i, uint64_t* va) {
        if (i == 0) { *va = kNearTop; return true; }
        return false;
    };
    in.read_guest = [&g](uint64_t a, void* d, size_t n) { return g.read(a, d, n); };

    // When the near-top page is GPU-owned, gpu_owned() must detect it instead of wrapping to page 0.
    rt_arena::Arena arena(1, 32);
    const uint64_t top_page = rt_arena::page_of(kNearTop);
    CHECK(arena.ensure_page(top_page) == rt_arena::Ensure::Uploaded);
    arena.mark_gpu_written(top_page);
    Plan p_gpu;
    const Outcome o_gpu = prepare_dispatch(arena, src, in, &p_gpu);
    CHECK(!o_gpu.ok && o_gpu.reason == rt_arena::SkipReason::StructuresUnavailable);

    // When NOT GPU-owned, the 40-bit overflowing structure size is flagged as a bad header cleanly.
    rt_arena::Arena arena2(1, 32);
    Plan p_overflow;
    plan_dispatch_into(src, in, &arena2, &p_overflow);
    CHECK(p_overflow.bad_headers == 1u && p_overflow.structures == 0u);

    // 3) Corrupted TLAS with instance offset < 64 (overlapping header) is flagged as bad header.
    constexpr uint64_t kBadTlas = 0x400000ull;
    g.dw[kBadTlas] = rt_bvh::kHeaderVersion;
    g.dw[kBadTlas + 4] = 16;   // 1 KiB
    g.dw[kBadTlas + 12] = 2;   // 2 instances
    g.dw[kBadTlas + 10 * 4] = 16;  // overlaps header (< 64)
    in.root_param = [](uint32_t i, uint64_t* va) {
        if (i == 0) { *va = kBadTlas; return true; }
        return false;
    };
    Plan p_bad_off;
    plan_dispatch_into(src, in, nullptr, &p_bad_off);
    CHECK(p_bad_off.bad_headers == 1u);

    // 4) Zero-alloc steady-state PlanScratch + bounded walk_truncated on large TLAS (> inline 16 cap).
    constexpr uint64_t kBigTlas = 0x800000ull;
    constexpr uint32_t kNumBlas = 40u;
    g.dw[kBigTlas] = rt_bvh::kHeaderVersion;
    g.dw[kBigTlas + 4] = 1u + kNumBlas * rt_bvh::kInstanceNodeSlots;
    g.dw[kBigTlas + 12] = kNumBlas;
    g.dw[kBigTlas + 10 * 4] = 64u;
    for (uint32_t i = 0; i < kNumBlas; ++i) {
        const uint64_t baddr = 0x1000000ull + uint64_t{i} * 0x10000ull;
        g.dw[baddr] = rt_bvh::kHeaderVersion | rt_bvh::kHeaderFlagBottomLevel;
        g.dw[baddr + 4] = 16;  // 1 KiB
        const uint64_t iat = kBigTlas + 64u + uint64_t{i} * rt_bvh::kInstanceNodeBytes;
        g.dw[iat + 14 * 4] = 5u;
        g.dw[iat + 15 * 4] = static_cast<uint32_t>(baddr >> 8);
    }
    in.root_param = [](uint32_t i, uint64_t* va) {
        if (i == 0) { *va = kBigTlas; return true; }
        return false;
    };

    PlanScratch scratch;
    Plan reusable_plan;
    plan_dispatch_into(src, in, nullptr, &reusable_plan, &scratch);
    CHECK(reusable_plan.structures == 1u + kNumBlas);
    CHECK(!reusable_plan.walk_truncated);
    const size_t steady_scratch_bytes = scratch.bytes_allocated();
    const size_t steady_ranges_cap = reusable_plan.ranges.capacity();
    CHECK(steady_scratch_bytes > 0u);
    for (int iter = 0; iter < 10; ++iter) {
        plan_dispatch_into(src, in, nullptr, &reusable_plan, &scratch);
        CHECK(reusable_plan.structures == 1u + kNumBlas);
        CHECK(scratch.bytes_allocated() == steady_scratch_bytes);
        CHECK(reusable_plan.ranges.capacity() == steady_ranges_cap);
    }

    // Tight max_walked_structures ceiling truncates cleanly and sets walk_truncated.
    scratch.max_walked_structures = 20u;
    plan_dispatch_into(src, in, nullptr, &reusable_plan, &scratch);
    CHECK(reusable_plan.walk_truncated);
    CHECK(reusable_plan.structures == 20u);

    scratch.reset();
    CHECK(scratch.bytes_allocated() == 0u);
}

void test_fault_tracker_reset_and_zero_slot() {
    rt_arena::Arena arena(1, 16);
    FaultTracker t;
    uint32_t w[kStatsWords] = {};
    w[0] = 4;
    w[1] = 3;
    w[2] = 50 + 1;
    w[3] = 0;  // reserved slot not yet visible -> skipped safely without underflowing page index
    w[4] = 60 + 1;
    CHECK(t.consume(w, kStatsWords, arena));
    CHECK(t.stats().faults == 4u);
    CHECK(t.stats().pages_serviced == 2u);
    CHECK(t.stats().pages_unserviceable == 0u);

    // Device teardown reset: GPU pg6_rt_stats restarts at 0; must NOT wrap around to ~4B faults.
    t.reset();
    CHECK(t.stats().faults == 0u && t.stats().readbacks == 0u && t.stats().pages_serviced == 0u);
    std::memset(w, 0, sizeof(w));
    CHECK(!t.consume(w, kStatsWords, arena));
    CHECK(t.stats().faults == 0u && t.stats().readbacks == 1u);
    w[0] = 2;
    w[1] = 1;
    w[2] = 70 + 1;
    CHECK(t.consume(w, kStatsWords, arena));
    CHECK(t.stats().faults == 2u && t.stats().pages_serviced == 1u);
}

void test_bounded_streaming_residency_and_teardown() {
    // 24-page arena, residency cache capped to 16 pinned pages and 12 live structures.
    rt_arena::Arena arena(1, 24);
    StructureResidencyCache cache(16u, 12u);

    // Reject invalid addresses / sizes (null, misaligned, >40-bit, too small, 40-bit overflow).
    CHECK(cache.pin_or_touch(arena, 0ull, 4096u, false) == rt_arena::Ensure::OutOfRange);
    CHECK(cache.pin_or_touch(arena, 0x10040ull, 4096u, false) == rt_arena::Ensure::OutOfRange);
    CHECK(cache.pin_or_touch(arena, (1ull << 40) | 0x10000ull, 4096u, false) == rt_arena::Ensure::OutOfRange);
    CHECK(cache.pin_or_touch(arena, 0x10000ull, 32u, false) == rt_arena::Ensure::OutOfRange);
    CHECK(cache.pin_or_touch(arena, 0xFFFFFFF000ull, 0x2000u, false) == rt_arena::Ensure::OutOfRange);
    CHECK(cache.stats().rejected_invalid == 5u);

    // Sustained 3D-world streaming: 1 live TLAS (1 page) + sliding window of 6 BLASes (2 pages each = 12 pages)
    // across 100 frames (100 unique BLAS addresses streaming past).
    constexpr uint64_t kTlasAddr = 0x100000ull;
    constexpr uint64_t kBlasStride = 0x40000ull;  // 256 KiB apart
    constexpr uint64_t kBlasSize = 2u * rt_arena::kPageBytes;
    constexpr uint64_t kTlasSize = rt_arena::kPageBytes;

    CHECK(cache.pin_or_touch(arena, kTlasAddr, kTlasSize, true, 1u) == rt_arena::Ensure::Uploaded);
    std::vector<uint64_t> active_blases;
    for (uint32_t frame = 0; frame < 100u; ++frame) {
        arena.begin_frame();
        arena.begin_dispatch();
        cache.begin_frame();
        active_blases.clear();
        for (uint32_t w = 0; w < 6u; ++w) {
            const uint64_t baddr = 0x1000000ull + uint64_t{frame + w} * kBlasStride;
            const auto res = cache.pin_or_touch(arena, baddr, kBlasSize, false, frame + 1u);
            CHECK(res == rt_arena::Ensure::Uploaded || res == rt_arena::Ensure::Resident);
            active_blases.push_back(baddr);
        }
        // Include duplicate BLAS entry + non-resident address to verify dedup & safety.
        active_blases.push_back(active_blases[0]);
        active_blases.push_back(0x99990000ull);
        CHECK(cache.set_tlas_references(kTlasAddr, active_blases.data(), active_blases.size()));

        const ResidencyStats st = cache.stats();
        CHECK(st.pinned_pages <= 16u);
        CHECK(st.live_structures <= 12u);
        CHECK(st.referenced_blas == 6u);
        CHECK(arena.stats().pinned == st.pinned_pages);

        // Every active BLAS referenced by the live TLAS must stay resident (zero dangling refs).
        for (uint32_t w = 0; w < 6u; ++w) {
            StructureEntry e;
            CHECK(cache.lookup(active_blases[w], &e));
            CHECK(e.tlas_refs == 1u && !e.is_tlas);
            CHECK(arena.is_resident(rt_arena::page_of(active_blases[w])));
        }
    }
    CHECK(cache.stats().evictions >= 90u);

    // Releasing a BLAS that is still referenced by the live TLAS must be refused (force=false).
    CHECK(!cache.release(arena, active_blases[0], false));
    CHECK(cache.contains(active_blases[0]));

    // Updating TLAS to empty reference list drops BLAS refs cleanly so stale eviction reclaims them.
    CHECK(cache.set_tlas_references(kTlasAddr, nullptr, 0u));
    CHECK(cache.stats().referenced_blas == 0u);
    for (int i = 0; i < 4; ++i) {
        arena.begin_frame();
        arena.begin_dispatch();
        cache.begin_frame();
    }
    const uint32_t stale_evicted = cache.evict_stale(arena, 2u);
    CHECK(stale_evicted > 0u);
    CHECK(cache.stats().live_structures == 0u);
    CHECK(cache.stats().pinned_pages == 0u);
    CHECK(arena.stats().pinned == 0u);

    // Re-populate and verify complete device teardown reset.
    arena.begin_frame();
    arena.begin_dispatch();
    CHECK(cache.pin_or_touch(arena, kTlasAddr, kTlasSize, true, 1u) != rt_arena::Ensure::ArenaFull);
    CHECK(cache.pin_or_touch(arena, 0x2000000ull, kBlasSize, false, 1u) != rt_arena::Ensure::ArenaFull);
    const uint64_t ref_one[1] = {0x2000000ull};
    CHECK(cache.set_tlas_references(kTlasAddr, ref_one, 1u));
    CHECK(arena.stats().pinned == 3u);

    cache.reset(&arena);
    const ResidencyStats after_reset = cache.stats();
    CHECK(after_reset.live_structures == 0u && after_reset.live_tlas == 0u && after_reset.live_blas == 0u);
    CHECK(after_reset.referenced_blas == 0u && after_reset.pinned_pages == 0u && after_reset.resets == 1u);
    CHECK(arena.stats().pinned == 0u);
    CHECK(!cache.contains(kTlasAddr) && !cache.contains(0x2000000ull));
}

void test_concurrent_residency_and_fault_reads() {
    rt_arena::Arena arena(1, 32);
    StructureResidencyCache cache(16u, 12u);
    FaultTracker tracker;

    constexpr uint64_t kTlasAddr = 0x100000ull;
    constexpr uint64_t kBlasBase = 0x2000000ull;
    constexpr uint64_t kBlasStride = 0x20000ull;

    std::atomic<int> readers_ready{0};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reader_checks{0};
    std::atomic<uint32_t> reader_violations{0};

    constexpr int kReaderThreads = 4;
    std::vector<std::thread> readers;
    for (int t = 0; t < kReaderThreads; ++t) {
        readers.emplace_back([&, t]() {
            readers_ready.fetch_add(1, std::memory_order_release);
            uint32_t iter = 0;
            while (!stop.load(std::memory_order_acquire)) {
                const uint64_t addr = kBlasBase + uint64_t{(iter + static_cast<uint32_t>(t)) % 32u} * kBlasStride;
                StructureEntry entry;
                if (cache.lookup(addr, &entry)) {
                    if (entry.gpu_addr != addr || entry.page_count == 0u) {
                        reader_violations.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                (void)cache.contains(kTlasAddr);
                const ResidencyStats st = cache.stats();
                if (st.pinned_pages > 16u || st.live_structures > 12u) {
                    reader_violations.fetch_add(1u, std::memory_order_relaxed);
                }
                const FaultStats fs = tracker.stats();
                if (fs.pages_serviced > fs.faults + 1000u) {
                    reader_violations.fetch_add(1u, std::memory_order_relaxed);
                }
                if ((iter & 31u) == 0u) {
                    const std::string j = tracker.json();
                    if (j.find("rt_fault") == std::string::npos) {
                        reader_violations.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                reader_checks.fetch_add(1u, std::memory_order_relaxed);
                ++iter;
            }
        });
    }

    while (readers_ready.load(std::memory_order_acquire) < kReaderThreads) {
        std::this_thread::yield();
    }

    // Writer thread streams updates, evictions, fault readbacks, and a mid-run reset.
    uint32_t fault_words[kStatsWords] = {};
    uint32_t fault_counter = 0;
    for (uint32_t step = 0; step < 200u; ++step) {
        if (step == 100u) {
            cache.reset(&arena);
            tracker.reset();
            fault_counter = 0;
            continue;
        }
        arena.begin_frame();
        arena.begin_dispatch();
        cache.begin_frame();
        (void)cache.pin_or_touch(arena, kTlasAddr, rt_arena::kPageBytes, true, step);
        uint64_t refs[4];
        for (uint32_t k = 0; k < 4u; ++k) {
            refs[k] = kBlasBase + uint64_t{(step + k) % 32u} * kBlasStride;
            (void)cache.pin_or_touch(arena, refs[k], rt_arena::kPageBytes, false, step);
        }
        (void)cache.set_tlas_references(kTlasAddr, refs, 4u);
        if ((step % 5u) == 0u) {
            (void)cache.evict_stale(arena, 3u);
        }
        std::memset(fault_words, 0, sizeof(fault_words));
        fault_counter += 1u;
        fault_words[0] = fault_counter;
        fault_words[1] = 1u;
        fault_words[2] = 500u + (step % 8u) + 1u;
        (void)tracker.consume(fault_words, kStatsWords, arena);
    }

    stop.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();

    CHECK(reader_checks.load() > 0u);
    CHECK(reader_violations.load() == 0u);
    cache.reset(&arena);
    CHECK(arena.stats().pinned == 0u);
}
}  // namespace

void test_descriptor_table_tlas_bvh() {
    Guest g = make_guest();
    const uint64_t table = 0x600000;
    uint32_t w[8] = {};
    CHECK(rt_tlas_descriptor::encode_tlas_bvh_words(kTlas, w));
    // Verify classify_slot itself still treats type-8 BVH descriptors as Unknown (not Buffer/Image),
    // and that follow_table explicitly recognizes them and walks the TLAS + referenced BLAS hierarchy.
    CHECK(gfx10::classify_slot(w) == gfx10::SlotContent::Unknown);
    for (int i = 0; i < 8; ++i) g.dw[table + 4 * i] = w[i];

    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(R"([{"kind":"user_data","index":30,"bvh_root":true}])", &s, &err));
    DispatchInputs in = inputs(g);
    in.user_data_failure = [](uint32_t) { return Unresolved::DescriptorTable; };
    in.descriptor_table = [&](uint32_t idx, DescriptorTableRef* t) {
        if (idx != 30) return false;
        t->address = table;
        t->count = 1;
        return true;
    };
    rt_arena::Arena arena(1, 64);
    Plan plan;
    const Outcome o = prepare_dispatch(arena, s, in, &plan);
    CHECK(o.ok);
    CHECK(plan.tables_followed == 1 && plan.table_buffers == 1);
    CHECK(plan.table_skips[static_cast<size_t>(TableSkip::NotBuffer)] == 0);
    CHECK(plan.structures == 3 && plan.bad_headers == 0);
    CHECK(arena.is_resident(rt_arena::page_of(kTlas)));
    CHECK(arena.is_resident(rt_arena::page_of(kBlasA)));
    CHECK(arena.is_resident(rt_arena::page_of(kBlasB)));
}

void test_1d_image_not_misclassified_as_bvh_and_stale_known_tlas() {
    Guest g = make_guest();
    const uint64_t table = 0x610000;

    // Slot 0: genuine GFX10.3 1D texture (SQ_RSRC_IMG_1D has type == 8 in w[3] bits 31:28,
    // identical top nibble to type-8 BVH descriptors, but plausible_image == true).
    gfx10::ImageResource img1d{};
    img1d.base = 0x700000;
    img1d.format = gfx10::Fmt::F32;
    img1d.width = 256;
    img1d.height = 1;
    img1d.resource_level = true;
    img1d.dst_sel = {gfx10::Sel::X, gfx10::Sel::Zero, gfx10::Sel::Zero, gfx10::Sel::One};
    img1d.type = 8;  // SQ_RSRC_IMG_1D
    uint32_t w_img[8] = {};
    gfx10::encode(img1d, w_img);
    CHECK(rt_tlas_descriptor::is_bvh_descriptor_words(w_img));
    CHECK(gfx10::plausible_image(w_img));
    for (int i = 0; i < 8; ++i) g.dw[table + 4 * i] = w_img[i];

    // Slot 1: genuine type-8 BVH descriptor pointing to kTlas.
    uint32_t w_bvh[8] = {};
    CHECK(rt_tlas_descriptor::encode_tlas_bvh_words(kTlas, w_bvh));
    CHECK(!gfx10::plausible_image(w_bvh));
    for (int i = 0; i < 8; ++i) g.dw[table + 32 + 4 * i] = w_bvh[i];

    // Known TLAS list contains one valid TLAS (kTlas), one overwritten non-BVH address, one
    // BLAS address (reused VA), and one unmapped address. None of the stale entries may inflate
    // bad_headers or abort the dispatch.
    constexpr uint64_t kOverwritten = 0x720000;
    constexpr uint64_t kUnmapped = 0x730000;
    g.dw[kOverwritten] = 0xCAFEBABEu;

    std::vector<AddressSource> s;
    std::string err;
    CHECK(parse_address_sources(R"([{"kind":"user_data","index":5,"bvh_root":true}])", &s, &err));
    DispatchInputs in = inputs(g);
    in.user_data_failure = [](uint32_t) { return Unresolved::DescriptorTable; };
    in.read_guest = [&](uint64_t a, void* dst, size_t n) {
        if (a >= kUnmapped && a < kUnmapped + 0x10000) return false;
        return g.read(a, dst, n);
    };
    in.descriptor_table = [&](uint32_t idx, DescriptorTableRef* t) {
        if (idx != 5) return false;
        t->address = table;
        t->count = 2;
        t->is_implicit_heap = true;
        return true;
    };
    in.known_tlas_addresses = [=](std::vector<uint64_t>* out) {
        out->push_back(kOverwritten);
        out->push_back(kBlasA);
        out->push_back(kUnmapped);
        out->push_back(kTlas);
    };

    rt_arena::Arena arena(1, 64);
    Plan plan;
    const Outcome o = prepare_dispatch(arena, s, in, &plan);
    CHECK(o.ok);
    CHECK(plan.bad_headers == 0u);
    CHECK(plan.structures == 3u);  // kTlas + kBlasA + kBlasB
    CHECK(plan.table_buffers == 1u);
    CHECK(plan.table_skips[static_cast<size_t>(TableSkip::NotBuffer)] == 1u);
    CHECK(!arena.is_resident(rt_arena::page_of(kOverwritten)));
    CHECK(!arena.is_resident(rt_arena::page_of(kUnmapped)));
}

void test_implicit_heap_zero_base_guard_and_unreadable_child_blas() {
    Guest g = make_guest();
    const uint64_t table = 0x620000;

    // 1) Non-BVH implicit resource heap source pre-stages low zero-based guard pages (page 1..N)
    // so shaders whose implicit heap SGPR lowered to 0u do not spin-fault millions of times before
    // async fault readbacks complete.
    std::vector<AddressSource> non_bvh;
    std::string err;
    CHECK(parse_address_sources(R"([{"kind":"user_data","index":10}])", &non_bvh, &err));
    DispatchInputs in = inputs(g);
    in.user_data_failure = [](uint32_t) { return Unresolved::DescriptorTable; };
    in.descriptor_table = [&](uint32_t idx, DescriptorTableRef* t) {
        if (idx != 10) return false;
        t->address = table;
        t->count = 4;
        t->is_implicit_heap = true;
        return true;
    };

    rt_arena::Arena big_arena(1, 256);
    Plan p_big;
    CHECK(prepare_dispatch(big_arena, non_bvh, in, &p_big).ok);
    CHECK(!big_arena.is_resident(0u));  // page 0 is short-circuited by pg6_resolve
    CHECK(big_arena.stats().resident == 1u);  // single shared 64 KiB zero-guard slot
    for (uint64_t pg : {1u, 32u, 512u, 1500u, 1501u, 4095u}) {
        CHECK(big_arena.is_resident(pg));
    }
    CHECK(!big_arena.is_resident(4096u));

    // Small arena shares the same single 64 KiB zero-guard slot so it never triggers ArenaFull.
    rt_arena::Arena tiny_arena(1, 16);
    Plan p_tiny;
    CHECK(prepare_dispatch(tiny_arena, non_bvh, in, &p_tiny).ok);
    CHECK(tiny_arena.stats().resident == 1u);
    CHECK(tiny_arena.is_resident(1u) && tiny_arena.is_resident(1500u) && tiny_arena.is_resident(4095u) &&
          !tiny_arena.is_resident(4096u));

    // 2) Unreadable child BLAS inside a valid TLAS stages its header page as resident so rays
    // entering a stale instance AABB read zero cleanly instead of faulting.
    std::vector<AddressSource> bvh_src;
    CHECK(parse_address_sources(R"([{"kind":"root_constants","index":0,"dword":4,"bvh_root":true}])", &bvh_src, &err));
    DispatchInputs in_stale = inputs(g);
    in_stale.read_guest = [&g](uint64_t a, void* dst, size_t n) {
        if (a >= kBlasB && a < kBlasB + 0x10000) return false;
        return g.read(a, dst, n);
    };
    rt_arena::Arena stale_arena(1, 64);
    Plan p_stale;
    CHECK(prepare_dispatch(stale_arena, bvh_src, in_stale, &p_stale).ok);
    CHECK(p_stale.bad_headers == 1u && p_stale.structures == 2u);
    CHECK(stale_arena.is_resident(rt_arena::page_of(kBlasB)));
}

void test_bvh_bridge_forgets_reused_tlas_va_on_blas_write() {
    std::map<uint64_t, uint8_t> mem;
    auto write_bytes = [&](uint64_t a, const void* s, size_t n) {
        const auto* p = static_cast<const uint8_t*>(s);
        for (size_t i = 0; i < n; ++i) mem[a + i] = p[i];
    };
    auto read_bytes = [&](uint64_t a, void* d, size_t n) {
        auto* p = static_cast<uint8_t*>(d);
        for (size_t i = 0; i < n; ++i) {
            const auto it = mem.find(a + i);
            p[i] = it == mem.end() ? 0u : it->second;
        }
        return true;
    };

    rt_bvh_bridge::reset_stats();
    rt_bvh_bridge::MemoryHooks hooks{};
    hooks.read = [](uint64_t a, void* d, size_t n, void* u) {
        return (*static_cast<decltype(read_bytes)*>(u))(a, d, n);
    };
    hooks.write = [](uint64_t a, const void* s, size_t n, void* u) {
        auto* pair = static_cast<std::pair<decltype(read_bytes)*, decltype(write_bytes)*>*>(u);
        (*pair->second)(a, s, n);
        return true;
    };
    std::pair<decltype(read_bytes)*, decltype(write_bytes)*> ctx{&read_bytes, &write_bytes};
    hooks.read = [](uint64_t a, void* d, size_t n, void* u) {
        auto* pair = static_cast<std::pair<decltype(read_bytes)*, decltype(write_bytes)*>*>(u);
        return (*pair->first)(a, d, n);
    };
    hooks.user_data = &ctx;
    rt_bvh_bridge::set_memory_hooks(hooks);

    constexpr uint64_t kSharedVa = 0x4000000ull;
    rt_bvh_bridge::BatchedBuildDesc2 tlas_desc{};
    tlas_desc.desc.dest_acceleration_structure_data = kSharedVa;
    tlas_desc.desc.inputs.type = rt_bvh_bridge::kAccelTopLevel;
    tlas_desc.desc.inputs.num_descs = 0u;
    rt_bvh_bridge::build_batched_2x(nullptr, nullptr, 1u, &tlas_desc);

    std::vector<uint64_t> known;
    rt_bvh_bridge::copy_known_tlas_addresses(&known);
    CHECK(known.size() == 1u && known[0] == kSharedVa);

    // Reusing kSharedVa for a BLAS must remove it from known_tlas_addrs.
    rt_bvh_bridge::BatchedBuildDesc2 blas_desc{};
    blas_desc.desc.dest_acceleration_structure_data = kSharedVa;
    blas_desc.desc.inputs.type = rt_bvh_bridge::kAccelBottomLevel;
    blas_desc.desc.inputs.num_descs = 0u;
    rt_bvh_bridge::build_batched_2x(nullptr, nullptr, 1u, &blas_desc);

    rt_bvh_bridge::copy_known_tlas_addresses(&known);
    CHECK(known.empty());

    rt_bvh_bridge::set_memory_hooks({});
    rt_bvh_bridge::reset_stats();
}

void test_implicit_heap_guard_scales_with_heap_byte_size_and_fault_samples() {
    Guest g = make_guest();
    const uint64_t table = 0x640000;
    std::vector<AddressSource> non_bvh;
    std::string err;
    CHECK(parse_address_sources(R"([{"kind":"user_data","index":10}])", &non_bvh, &err));

    // 1) An implicit CBV/SRV/UAV heap aliases L2 table 0 (pages 1..4095 = 256 MiB, including
    // live Xbox pages 1500..1501 at 0x5DC0000..0x5DDFFFF) to a single shared pinned 64 KiB zero
    // slot (1 VRAM slot + 1 zero_fill upload total, zero faults, zero unreadable_pages).
    DispatchInputs in = inputs(g);
    in.user_data_failure = [](uint32_t) { return Unresolved::DescriptorTable; };
    in.descriptor_table = [&](uint32_t idx, DescriptorTableRef* t) {
        if (idx != 10) return false;
        t->address = table;
        t->count = 2;
        t->is_implicit_heap = true;
        t->heap_byte_size = 8ull << 20;
        return true;
    };
    rt_arena::Arena arena(1, 2048);
    Plan plan;
    CHECK(prepare_dispatch(arena, non_bvh, in, &plan).ok);
    CHECK(!arena.is_resident(0u));
    CHECK(arena.is_resident(1u) && arena.is_resident(33u) && arena.is_resident(512u) &&
          arena.is_resident(1500u) && arena.is_resident(1501u) && arena.is_resident(4095u));
    CHECK(!arena.is_resident(4096u));
    CHECK(arena.stats().resident == 1u && arena.stats().pinned == 1u);
    const std::vector<rt_arena::Upload> ups = arena.take_uploads();
    CHECK(ups.size() == 1u && ups[0].zero_fill);

    // Simulated GPU loads at pages 1500 & 1501 read zero with zero faults.
    std::vector<uint32_t> backing(2048u * (rt_arena::kPageBytes / 4u), 0xDEADBEEFu);
    std::memset(backing.data() + static_cast<size_t>(ups[0].slot) * (rt_arena::kPageBytes / 4u), 0,
                rt_arena::kPageBytes);
    const uint32_t* arenas_ptr[rt_arena::kArenaCount] = {backing.data(), nullptr, nullptr, nullptr};
    uint64_t sim_faults = 0;
    CHECK(arena.load32_simulated(1500ull << rt_arena::kPageShift, arenas_ptr, &sim_faults) == 0u);
    CHECK(arena.load32_simulated((1501ull << rt_arena::kPageShift) + 0x100u, arenas_ptr, &sim_faults) == 0u);
    CHECK(sim_faults == 0u);

    // Subsequent ensure_page(1500) seamlessly upgrades page 1500 to its own dedicated slot while
    // page 1501 stays mapped to the shared zero slot.
    CHECK(arena.ensure_page(1500u) == rt_arena::Ensure::Uploaded);
    CHECK(arena.stats().resident == 2u);
    const std::vector<rt_arena::Upload> ups2 = arena.take_uploads();
    CHECK(ups2.size() == 1u && !ups2[0].zero_fill && ups2[0].page == 1500u);
    backing[static_cast<size_t>(ups2[0].slot) * (rt_arena::kPageBytes / 4u)] = 0x12345678u;
    CHECK(arena.load32_simulated(1500ull << rt_arena::kPageShift, arenas_ptr, &sim_faults) == 0x12345678u);
    CHECK(arena.load32_simulated(1501ull << rt_arena::kPageShift, arenas_ptr, &sim_faults) == 0u);
    CHECK(sim_faults == 0u);

    // 2) Oversized heap_byte_size (512 MiB) still clamps cleanly to L2 table 0 (pages 1..4095)
    // and steady-state second dispatch is an O(1) no-op with zero additional uploads.
    in.descriptor_table = [&](uint32_t idx, DescriptorTableRef* t) {
        if (idx != 10) return false;
        t->address = table;
        t->count = 2;
        t->is_implicit_heap = true;
        t->heap_byte_size = 512ull << 20;
        return true;
    };
    rt_arena::Arena large_arena(1, 4096);
    CHECK(prepare_dispatch(large_arena, non_bvh, in, &plan).ok);
    CHECK(large_arena.stats().resident == 1u);
    CHECK(large_arena.is_resident(1500u) && large_arena.is_resident(4095u) && !large_arena.is_resident(4096u));
    (void)large_arena.take_uploads();
    CHECK(prepare_dispatch(large_arena, non_bvh, in, &plan).ok);
    CHECK(large_arena.take_uploads().empty());

    // 3) FaultTracker records distinct faulted page samples in stats() and json(), and clears on reset().
    rt_arena::Arena f_arena(1, 64);
    FaultTracker ft;
    uint32_t words[kStatsWords] = {};
    words[0] = 500;
    words[1] = 3;
    words[2] = 33 + 1;  // page 33
    words[3] = 41 + 1;  // page 41
    words[4] = 33 + 1;  // duplicate ignored
    CHECK(ft.consume(words, kStatsWords, f_arena));
    const FaultStats fs = ft.stats();
    CHECK(fs.sample_page_count == 2u && fs.sample_pages[0] == 33u && fs.sample_pages[1] == 41u);
    const std::string j = ft.json();
    CHECK(j.find("\"sample_pages\": [33, 41]") != std::string::npos);
    ft.reset();
    CHECK(ft.stats().sample_page_count == 0u);
    CHECK(ft.json().find("\"sample_pages\": []") != std::string::npos);
}

int main() {
    test_parse();
    test_plan_and_prepare();
    test_unresolved_reasons();
    test_descriptor_table();
    test_descriptor_table_tlas_bvh();
    test_1d_image_not_misclassified_as_bvh_and_stale_known_tlas();
    test_implicit_heap_zero_base_guard_and_unreadable_child_blas();
    test_bvh_bridge_forgets_reused_tlas_va_on_blas_write();
    test_implicit_heap_guard_scales_with_heap_byte_size_and_fault_samples();
    test_unavailable_and_bad();
    test_arena_full();
    test_faults();
    test_40bit_overflow_and_bounded_walk();
    test_fault_tracker_reset_and_zero_slot();
    test_bounded_streaming_residency_and_teardown();
    test_concurrent_residency_and_fault_reads();
    if (g_failures == 0) std::printf("test_rt_residency: OK\n");
    return g_failures == 0 ? 0 : 1;
}

// Unit tests for the dynamic descriptor heap view (gpu/dyn_heap_arena.h, docs/DYNAMIC_DESCRIPTOR_ABI.md):
// residency / LRU / version copies, the packed meta buffer, the heap scan over synthetic GFX10
// descriptors, and the CPU twin of the WGSL prelude reading a buffer through a dynamic V#.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/dyn_heap_arena.h"
#include "gpu/gfx10_descriptors.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_dyn_heap_arena.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
using namespace playgta6::gpu::dyn_heap;
namespace gfx10 = playgta6::gpu::gfx10;

constexpr size_t kSkipFull = static_cast<size_t>(Skip::ArenaFull);

void test_residency_and_versions() {
    Arena a(4096);
    CHECK(a.capacity() == 4096);
    const Resource res[] = {{1, 0x10000, 100, 7}, {2, 0x20000, 300, 1}, {1, 0x10000, 100, 7}};
    Plan p;
    a.plan(res, 3, 1, &p);
    CHECK(p.resident == 2 && p.copies.size() == 2 && p.ranges_changed);
    CHECK(p.copies[0].resource_id == 1 && p.copies[0].arena_offset == 0 && p.copies[0].bytes == 100);
    CHECK(p.copies[1].resource_id == 2 && p.copies[1].arena_offset == 256 && p.copies[1].bytes == 300);
    uint64_t off = 0, valid = 0;
    CHECK(a.resolve(0x10010, &off, &valid) && off == 16 && valid == 84);
    CHECK(a.resolve(0x20000, &off, &valid) && off == 256 && valid == 300);
    CHECK(!a.resolve(0x10064, &off, &valid));  // one past the end of resource 1
    CHECK(!a.resolve(0xFFFF, &off, &valid));

    // Unchanged: nothing to copy. Version bump: copy in place, range table unchanged.
    a.plan(res, 2, 2, &p);
    CHECK(p.resident == 2 && p.copies.empty() && !p.ranges_changed);
    const Resource bumped[] = {{2, 0x20000, 300, 2}};
    a.plan(bumped, 1, 3, &p);
    CHECK(p.copies.size() == 1 && p.copies[0].arena_offset == 256 && !p.ranges_changed);

    // Same id re-created at another address: old range dropped, new one placed.
    const Resource moved[] = {{1, 0x30000, 64, 1}};
    a.plan(moved, 1, 4, &p);
    CHECK(p.ranges_changed && p.copies.size() == 1);
    CHECK(!a.resolve(0x10000, &off, &valid) && a.resolve(0x30000, &off, &valid));
    CHECK(a.stats().resident_resources == 2 && a.stats().resident_bytes == 364);

    a.forget(2);
    CHECK(!a.resolve(0x20000, &off, &valid) && a.range_count() == 1);
    a.reset();
    CHECK(a.range_count() == 0 && a.stats().resident_resources == 0 && a.stats().resident_bytes == 0);
}

void test_skips_and_eviction() {
    Arena a(1024);  // four 256-byte blocks
    Plan p;
    const Resource bad[] = {{1, 0x1000, 0, 0}, {2, 0x2000, 2048, 0}, {3, 0x3000, 200, 0}, {4, 0x3080, 16, 0}};
    a.plan(bad, 4, 1, &p);
    CHECK(p.skipped[static_cast<size_t>(Skip::Empty)] == 1);
    CHECK(p.skipped[static_cast<size_t>(Skip::TooLarge)] == 1);
    CHECK(p.skipped[static_cast<size_t>(Skip::Overlap)] == 1);  // 4 lies inside 3
    CHECK(p.resident == 1);

    // Fill: epoch 2 wants 10, 11, 12 (3 + the resident 3 = 4 blocks).
    const Resource e2[] = {{10, 0x10000, 256, 0}, {11, 0x11000, 256, 0}, {12, 0x12000, 256, 0}};
    a.plan(e2, 3, 2, &p);
    CHECK(p.resident == 3 && a.stats().resident_resources == 4);
    // Epoch 3 touches 11 and 12 and wants a new 13: the oldest (3, epoch 1) goes, then 10 (epoch 2).
    const Resource e3[] = {{11, 0x11000, 256, 0}, {12, 0x12000, 256, 0}, {13, 0x13000, 512, 0}};
    a.plan(e3, 3, 3, &p);
    CHECK(p.resident == 3 && p.copies.size() == 1 && p.copies[0].resource_id == 13);
    CHECK(a.stats().evictions == 2);
    uint64_t off = 0, valid = 0;
    CHECK(!a.resolve(0x3000, &off, &valid) && !a.resolve(0x10000, &off, &valid));
    CHECK(a.resolve(0x11000, &off, &valid) && a.resolve(0x13000, &off, &valid));
    // Everything resident is wanted by this dispatch: a new resource cannot evict it.
    const Resource e4[] = {{11, 0x11000, 256, 0}, {12, 0x12000, 256, 0}, {13, 0x13000, 512, 0}, {14, 0x14000, 4, 0}};
    a.plan(e4, 4, 4, &p);
    CHECK(p.skipped[kSkipFull] == 1 && p.resident == 3 && a.stats().evictions == 2);
    // Freed blocks coalesce: dropping 11 and 12 leaves room for a 512-byte resource.
    a.forget(11);
    a.forget(12);
    const Resource e5[] = {{15, 0x15000, 512, 0}};
    a.plan(e5, 1, 5, &p);
    CHECK(p.resident == 1 && p.skipped[kSkipFull] == 0);
}

// Placements per plan are capped (count and bytes); the rest are deferred, resident ones still
// re-copied. resize drops everything; find reports where a resident resource lives.
void test_placement_cap_and_resize() {
    constexpr size_t kDeferred = static_cast<size_t>(Skip::Deferred);
    Arena a(8192);
    const Resource r[] = {{1, 0x1000, 256, 0}, {2, 0x2000, 256, 0}, {3, 0x3000, 1024, 0}, {4, 0x4000, 256, 0}};
    Plan p;
    a.plan(r, 4, 1, &p, 2);
    CHECK(p.copies.size() == 2 && p.resident == 2 && p.skipped[kDeferred] == 2);
    // Byte cap: the first new placement always goes, then 3 (1024) would pass 512.
    Resource again[] = {{1, 0x1000, 256, 5}, {2, 0x2000, 256, 0}, {3, 0x3000, 1024, 0}, {4, 0x4000, 256, 0}};
    a.plan(again, 4, 2, &p, 8, 512);
    CHECK(p.copies.size() == 2 && p.copies[0].resource_id == 1 && p.copies[1].resource_id == 3);
    CHECK(p.skipped[kDeferred] == 1);  // 4
    a.plan(again, 4, 3, &p, 8, 512);
    CHECK(p.copies.size() == 1 && p.copies[0].resource_id == 4 && p.skipped[kDeferred] == 0);
    uint64_t off = 0, bytes = 0;
    CHECK(a.find(3, &off, &bytes) && off == 512 && bytes == 1024 && a.contains(3));
    a.resize(1u << 20);
    CHECK(a.capacity() == (1u << 20) && a.range_count() == 0 && !a.find(3, &off, &bytes));
    CHECK(std::string(skip_name(Skip::Deferred)) == "deferred");
}

void put_buffer(std::vector<uint32_t>& heap, uint32_t slot, uint64_t base, uint32_t stride, uint32_t num_records,
                uint32_t oob) {
    gfx10::BufferResource b;
    b.base = base;
    b.stride = stride;
    b.num_records = num_records;
    b.format = 4;  // 32 (BUF_FMT), any non-reserved data format
    b.oob_select = oob;
    gfx10::encode(b, &heap[size_t{slot} * kSlotDwords]);
}

// The heap scan finds each referenced resource once; the prelude twin reads through a V# the
// stage loads at a run-time slot and rewrites (structured -> raw, as the instance cull stage does).
void test_synthetic_heap_end_to_end() {
    constexpr uint32_t kSlots = 8;
    std::vector<uint32_t> heap(kSlots * kSlotDwords, 0u);
    const uint64_t va_a = 0x12'3456'0000ull, va_b = 0x12'3460'0000ull;
    put_buffer(heap, 1, va_a + 64, 0, 128, 3);    // raw view 64 bytes into A
    put_buffer(heap, 2, va_b, 16, 4, 0);          // structured: 4 x 16 bytes of B
    put_buffer(heap, 4, 0x7700'0000ull, 0, 64, 3);  // nothing mapped there
    put_buffer(heap, 5, va_a, 0, 256, 3);         // A again
    gfx10::ImageResource img;
    img.base = 0x100000;
    img.format = 0x38;
    img.width = 4;
    img.height = 4;
    gfx10::encode(img, &heap[3 * kSlotDwords]);
    heap[6 * kSlotDwords] = 0xdeadbeefu;  // not a descriptor

    const LookupFn lookup = [&](uint64_t va, Resource* out) {
        if (va >= va_a && va < va_a + 256) {
            *out = Resource{100, va_a, 256, 1};
            return true;
        }
        if (va >= va_b && va < va_b + 64) {
            *out = Resource{200, va_b, 64, 1};
            return true;
        }
        return false;
    };
    std::vector<Resource> wanted;
    ScanStats ss;
    collect_heap_buffers(heap.data(), kSlots, lookup, &wanted, &ss);
    CHECK(wanted.size() == 2 && wanted[0].id == 100 && wanted[1].id == 200);
    CHECK(ss.buffers == 4 && ss.unmapped == 1 && ss.zero == 2 && ss.images == 1 && ss.unknown == 1);

    Arena a(1 << 20);
    Plan p;
    a.plan(wanted.data(), wanted.size(), 1, &p);
    CHECK(p.copies.size() == 2);
    // Do the copies: resource A dword i = 0xA0000 + i, B dword i = 0xB0000 + i.
    std::vector<uint32_t> arena(a.capacity() / 4, 0u);
    for (const CopyOp& c : p.copies) {
        for (uint64_t i = 0; i < c.bytes / 4; ++i) {
            arena[c.arena_offset / 4 + i] = (c.resource_id == 100 ? 0xA0000u : 0xB0000u) + static_cast<uint32_t>(i);
        }
    }
    std::vector<uint32_t> meta;
    a.pack_meta(heap.data(), kSlots, &meta);
    CHECK(meta[kHdrMagic] == kMetaMagic && meta[kHdrRangeCount] == 2);
    CHECK(meta.size() == kHeaderDwords + kSlots * kSlotDwords + 2 * kRangeDwords);

    // Base 0 = heap start, base 1 = a table starting at slot 1.
    const uint32_t ctx[kMaxBases] = {0, 32, 0, 0, 0, 0, 0, 0};
    uint32_t vs[4], r[2];
    // Slot 1 through base 1 at dynamic byte offset 0: A + 64, raw 128 bytes.
    for (uint32_t k = 0; k < 4; ++k) {
        vs[k] = twin_word(meta, ctx, 1, k * 4);
    }
    twin_resolve(meta, vs, r);
    CHECK(r[1] == 128);
    CHECK(twin_load32(arena, r, 0) == 0xA0000u + 16);
    CHECK(twin_load32(arena, r, 124) == 0xA0000u + 47);
    CHECK(twin_load32(arena, r, 128) == 0u);  // out of bounds of the view

    // Slot 2 (structured B) through base 0 at 2 * 32: rewrite to raw like the stage does
    // (num_records *= stride, stride cleared, oob_select = 3).
    for (uint32_t k = 0; k < 4; ++k) {
        vs[k] = twin_word(meta, ctx, 0, 2 * kSlotBytes + k * 4);
    }
    twin_resolve(meta, vs, r);
    CHECK(r[1] == 64);
    const uint32_t stride = (vs[1] >> 16) & 0x3fffu;
    vs[2] *= stride;
    vs[1] &= 0xC000FFFFu;
    vs[3] |= 0x30000000u;
    twin_resolve(meta, vs, r);
    CHECK(r[1] == 64 && twin_load32(arena, r, 60) == 0xB0000u + 15);
    // The stage moves the base forward: the delta is kept.
    vs[0] += 32;
    twin_resolve(meta, vs, r);
    CHECK(r[1] == 32 && twin_load32(arena, r, 0) == 0xB0000u + 8);

    // Unmapped slot 4 and the image slot 3 read as zero; past the heap end reads zero words.
    for (uint32_t k = 0; k < 4; ++k) {
        vs[k] = twin_word(meta, ctx, 0, 4 * kSlotBytes + k * 4);
    }
    twin_resolve(meta, vs, r);
    CHECK(r[0] == 0 && r[1] == 0 && twin_load32(arena, r, 0) == 0u);
    CHECK(twin_word(meta, ctx, 0, kSlots * kSlotBytes) == 0u);
    CHECK(twin_word(meta, ctx, kMaxBases, 0) == 0u);

    // CPU resolve agrees with the twin.
    uint64_t off = 0, valid = 0;
    CHECK(a.resolve(va_a + 64, &off, &valid) && valid == 192);
}

void test_prelude_contract() {
    const std::string s = kPreludeWgsl;
    CHECK(s.find("@group(3) @binding(24) var<storage, read> pg6_dyn_meta") != std::string::npos);
    CHECK(s.find("@group(3) @binding(25) var<storage, read> pg6_dyn_arena") != std::string::npos);
    CHECK(s.find("@group(3) @binding(26) var<uniform> pg6_dyn_ctx") != std::string::npos);
    CHECK(s.find("@group(3) @binding(27) var<storage, read> pg6_dyn_arena1") != std::string::npos);
    CHECK(s.find("@group(3) @binding(28) var<storage, read> pg6_dyn_arena2") != std::string::npos);
    CHECK(s.find("@group(3) @binding(29) var<storage, read> pg6_dyn_arena3") != std::string::npos);
    CHECK(s.find("fn pg6_dyn_word(") != std::string::npos && s.find("fn pg6_dyn_resolve(") != std::string::npos &&
          s.find("fn pg6_dyn_load32(") != std::string::npos);
    CHECK(kBindGroup == 3 && kBindMeta == 24 && kBindArena == 25 && kBindCtx == 26 && kBindArena1 == 27 &&
          kBindArena2 == 28 && kBindArena3 == 29 && kCtxBytes == 32);
    CHECK(std::string(skip_name(Skip::ArenaFull)) == "arena_full");
}

void test_two_arena_spill_and_twin_load() {
    // 768 MiB total = 512 MiB arena 0 + 256 MiB arena 1. Two 300 MiB resources cannot both fit in
    // arena 0, so the second spills cleanly into arena 1 with bit 31 set in meta range word 3.
    Arena a(768ull << 20);
    CHECK(a.arena_capacity(0) == (512ull << 20) && a.arena_capacity(1) == (256ull << 20));
    const uint64_t k300M = 300ull << 20;
    const uint64_t k100M = 100ull << 20;
    const uint64_t va0 = 0x100000000ull, va1 = 0x200000000ull;
    const Resource want[2] = {
        {10, va0, k300M, 1},
        {11, va1, k100M, 1},
    };
    // Fill arena 0 with 300 MiB + 212 MiB (so 0 bytes left in arena 0), then place 100 MiB -> arena 1.
    const Resource want3[3] = {
        {10, va0, k300M, 1},
        {12, 0x300000000ull, 212ull << 20, 1},
        {11, va1, k100M, 1},
    };
    Plan p;
    a.plan(want3, 3, 1, &p);
    CHECK(p.resident == 3 && p.copies.size() == 3);
    CHECK(p.copies[0].arena_index == 0 && p.copies[1].arena_index == 0 && p.copies[2].arena_index == 1);
    CHECK(p.copies[2].arena_offset == 0);
    uint64_t off = 0, sz = 0;
    uint32_t aidx = 0;
    CHECK(a.find(11, &off, &sz, &aidx) && aidx == 1 && off == 0 && sz == k100M);

    std::vector<uint32_t> meta;
    a.pack_meta(nullptr, 0, &meta);
    const uint64_t view_va = va1 + 64;
    const uint32_t vs[4] = {
        static_cast<uint32_t>(view_va),
        static_cast<uint32_t>((view_va >> 32) & 0xffffu),
        256u,
        0x30000000u,
    };
    uint32_t r[2]{};
    twin_resolve(meta, vs, r);
    CHECK((r[0] & kArenaIdBit) != 0u && (r[0] & ~kArenaIdBit) == 64u && r[1] == 256u);
    std::vector<uint32_t> arena0(64, 0x11111111u);
    std::vector<uint32_t> arena1(64, 0u);
    arena1[16] = 0xDEADBEEFu;  // byte offset 64
    CHECK(twin_load32(arena0, r, 0, &arena1) == 0xDEADBEEFu);

    // 4-arena (2 GiB) spill into arena 2 and arena 3 with backward-compatible bits 31:30 encoding.
    Arena a4(2048ull << 20);
    CHECK(a4.arena_capacity(0) == (512ull << 20) && a4.arena_capacity(1) == (512ull << 20) &&
          a4.arena_capacity(2) == (512ull << 20) && a4.arena_capacity(3) == (512ull << 20));
    const Resource want4[4] = {
        {20, 0x400000000ull, 512ull << 20, 1},
        {21, 0x500000000ull, 512ull << 20, 1},
        {22, 0x600000000ull, 512ull << 20, 1},
        {23, 0x700000000ull, 256ull << 20, 1},
    };
    Plan p4;
    a4.plan(want4, 4, 1, &p4);
    CHECK(p4.resident == 4 && p4.copies.size() == 4);
    CHECK(p4.copies[0].arena_index == 0 && p4.copies[1].arena_index == 1 &&
          p4.copies[2].arena_index == 2 && p4.copies[3].arena_index == 3);
    std::vector<uint32_t> meta4;
    a4.pack_meta(nullptr, 0, &meta4);
    std::vector<uint32_t> arena2(64, 0u), arena3(64, 0u);
    arena2[8] = 0xCAFEBABEu;
    arena3[12] = 0xFEEDFACEu;
    const uint32_t vs2[4] = {32u, 0x6u, 256u, 0x30000000u};
    const uint32_t vs3[4] = {48u, 0x7u, 256u, 0x30000000u};
    uint32_t r2[2]{}, r3[2]{};
    twin_resolve(meta4, vs2, r2);
    twin_resolve(meta4, vs3, r3);
    CHECK(decode_arena_index(r2[0]) == 2u && (r2[0] & kArenaOffsetMask) == 32u);
    CHECK(decode_arena_index(r3[0]) == 3u && (r3[0] & kArenaOffsetMask) == 48u);
    CHECK(twin_load32(arena0, r2, 0, &arena1, &arena2, &arena3) == 0xCAFEBABEu);
    CHECK(twin_load32(arena0, r3, 0, &arena1, &arena2, &arena3) == 0xFEEDFACEu);
    (void)want;
}
void test_raw_span_collection_and_clipping() {
    std::vector<uint32_t> heap(8 * kSlotDwords, 0u);
    put_buffer(heap, 0, 0x100000, 0, 0x2000, 3);  // registered resource
    put_buffer(heap, 1, 0x200000, 0, 0x1000, 3);  // raw A
    put_buffer(heap, 2, 0x201800, 0, 0x1000, 3);  // raw B (within 4 KiB gap of A -> coalesces!)
    put_buffer(heap, 3, 0x0FF000, 0, 0x4000, 3);  // raw straddling registered [0x100000, 0x102000) -> splits
    put_buffer(heap, 4, 0x500000, 0, 0xFFFFFFFFu, 3);  // sentinel unbounded raw V# -> capped at 4 MiB
    std::vector<Resource> out;
    std::vector<RawSpan> raw;
    ScanStats stats{};
    auto lookup = [](uint64_t va, Resource* r) {
        if (va >= 0x100000 && va < 0x102000) {
            *r = Resource{42, 0x100000, 0x2000, 0};
            return true;
        }
        return false;
    };
    collect_heap_buffers(heap.data(), 8, lookup, &out, &stats, &raw);
    CHECK(out.size() == 1 && out[0].id == 42);
    CHECK(stats.unmapped == 4);
    // Expected raw spans: [0x0FF000, 0x100000), [0x102000, 0x103000), [0x200000, 0x202800), [0x500000, 0x500000 + 4 MiB)
    CHECK(raw.size() == 4);
    if (raw.size() == 4) {
        CHECK(raw[0].va == 0x0FF000 && raw[0].bytes == 0x1000);
        CHECK(raw[1].va == 0x102000 && raw[1].bytes == 0x1000);
        CHECK(raw[2].va == 0x200000 && raw[2].bytes == 0x2800);
        CHECK(raw[3].va == 0x500000 && raw[3].bytes == kMaxRawSentinelVSharpBytes);
    }
    // Stale overlap eviction: a resident range not wanted in the new epoch is evicted instead of
    // blocking a newly placed overlapping resource with Skip::Overlap.
    Arena a(8192);
    Plan p;
    const Resource old_raw[] = {{kRawResourceIdBit | 1u, 0x300000, 1024, 0}};
    a.plan(old_raw, 1, 1, &p);
    CHECK(p.resident == 1 && p.skipped[static_cast<size_t>(Skip::Overlap)] == 0);
    const Resource new_res[] = {{77u, 0x300200, 512, 1}};
    a.plan(new_res, 1, 2, &p);
    CHECK(p.resident == 1 && p.skipped[static_cast<size_t>(Skip::Overlap)] == 0 && p.ranges_changed);
    uint64_t off = 0, valid = 0;
    CHECK(!a.resolve(0x300000, &off, &valid) && a.resolve(0x300200, &off, &valid) && valid == 512);
}
}  // namespace

int main() {
    test_residency_and_versions();
    test_skips_and_eviction();
    test_placement_cap_and_resize();
    test_synthetic_heap_end_to_end();
    test_prelude_contract();
    test_two_arena_spill_and_twin_load();
    test_raw_span_collection_and_clipping();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dyn_heap_arena: ok\n");
    return 0;
}

// Unit and integration tests for Wave 4 / R14 (Fixes 1, 3, 5) + R13 Task 4 (#2419):
//  - R14 Fix 1: Direct band emission on single_linear_direct & single_console_linear_direct
//               surfaces with 0 sync_copied_bytes and byte-exact WriteTexture packets.
//  - R14 Fix 3: Exact 64 KiB DirtySlotMask -> DirtyBandMask mapping, shared-slot false-positive
//               skip, and G75 fraction_dirty() >= 0.75f guard.
//  - R14 Fix 5: Segmented in-place split-window hashing (0 sync_copied_bytes on zero/unchanged)
//               and Wasm SIMD128 / SSE2 content_hash_simd parity & sensitivity.
//  - R13 Task 4: Bounded device-wide texture_sync_scratch::Pool (max 4 buffers / 24 MiB, >2 MiB
//                auto-release) and bounded 4096-entry BoundedLruMap for native_by_digest_.

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/gfx10_detile.h"
#include "gpu/texture_band_upload.h"
#include "gpu/texture_budget.h"
#include "gpu/texture_dirty_slots.h"
#include "gpu/texture_sync_scratch.h"
#include "gpu/upload_diff_helpers.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

namespace dg = playgta6::gpu::d3d12_guest;
namespace ud = playgta6::gpu::upload_diff;
namespace tbu = playgta6::gpu::texture_band_upload;
namespace tds = playgta6::gpu::texture_dirty_slots;
namespace tss = playgta6::gpu::texture_sync_scratch;
namespace gfx10 = playgta6::gpu::gfx10;
namespace gpu = playgta6::gpu;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;
namespace gw = playgta6::os::guest_window;
namespace xw = playgta6::os::xmem_windows;
namespace sc = playgta6::os::scarlett;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct DecodedWriteTex {
    playgta6::GpuWriteTexturePayload hdr{};
    std::vector<uint8_t> data;
};

std::vector<DecodedWriteTex> decode_write_textures(const gpu::CommandEncoder& enc, uint32_t filter_id = 0) {
    std::vector<DecodedWriteTex> out;
    size_t off = 0;
    while (off + sizeof(playgta6::GpuPacketHeader) <= enc.size()) {
        playgta6::GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        off += sizeof(h);
        if (off + h.payload_bytes > enc.size()) {
            break;
        }
        if (static_cast<playgta6::GpuOpcode>(h.opcode) == playgta6::GpuOpcode::WriteTexture &&
            h.payload_bytes >= sizeof(playgta6::GpuWriteTexturePayload)) {
            DecodedWriteTex rec{};
            std::memcpy(&rec.hdr, enc.data() + off, sizeof(rec.hdr));
            if (filter_id == 0 || rec.hdr.texture_id == filter_id) {
                const uint8_t* bytes = enc.data() + off + sizeof(rec.hdr);
                rec.data.assign(bytes, bytes + rec.hdr.data_len);
                out.push_back(std::move(rec));
            }
        }
        off += h.payload_bytes;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// 1. content_hash_simd / ContentHasher parity, chunking invariance & sensitivity (R14 Fix 5)
// ---------------------------------------------------------------------------------------------
void test_content_hash_simd_parity_and_sensitivity() {
    std::vector<uint8_t> buf(8192 + 32, 0);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 5));
    }

    // Empty input never returns 0 and matches scalar reference + ContentHasher.
    const uint64_t h0 = ud::content_hash_simd(buf.data(), 0);
    CHECK(h0 != 0);
    CHECK(h0 == ud::content_hash_scalar_ref(buf.data(), 0));
    {
        ud::ContentHasher ch;
        CHECK(ch.finish() == h0);
    }

    // Exact parity across lengths, unaligned starts, and arbitrary chunking.
    const size_t lengths[] = {1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 513, 4096, 8192};
    const size_t chunks[] = {1, 5, 13, 31, 32, 64, 100, 1024};
    for (size_t align = 0; align < 8; ++align) {
        for (size_t len : lengths) {
            const uint8_t* ptr = buf.data() + align;
            const uint64_t h_simd = ud::content_hash_simd(ptr, len);
            const uint64_t h_scalar = ud::content_hash_scalar_ref(ptr, len);
            CHECK(h_simd != 0);
            CHECK(h_simd == h_scalar);
            CHECK(dg::content_hash(ptr, len) == h_simd);

            for (size_t chunk : chunks) {
                ud::ContentHasher ch;
                size_t off = 0;
                while (off < len) {
                    const size_t step = std::min(chunk, len - off);
                    ch.update(ptr + off, step);
                    off += step;
                }
                CHECK(ch.finish() == h_simd);
            }
        }
    }

    // update_zeros() matches real zero bytes across split boundaries.
    std::vector<uint8_t> zeros(5000, 0);
    for (size_t len : {size_t{0}, size_t{1}, size_t{31}, size_t{32}, size_t{65}, size_t{4096}, size_t{5000}}) {
        ud::ContentHasher ch;
        ch.update_zeros(len);
        CHECK(ch.finish() == ud::content_hash_simd(zeros.data(), len));
    }
    {
        // Mixed non-zero + zeros + non-zero matches contiguous buffer.
        std::vector<uint8_t> mixed(200, 0);
        for (size_t i = 0; i < 37; ++i) mixed[i] = static_cast<uint8_t>(i + 1);
        for (size_t i = 150; i < 200; ++i) mixed[i] = static_cast<uint8_t>(i * 3);
        ud::ContentHasher ch;
        ch.update(mixed.data(), 37);
        ch.update_zeros(113);
        ch.update(mixed.data() + 150, 50);
        CHECK(ch.finish() == ud::content_hash_simd(mixed.data(), mixed.size()));
    }

    // Single-bit flip sensitivity, length sensitivity, and 32-byte half-swap sensitivity.
    std::vector<uint8_t> probe(256);
    for (size_t i = 0; i < probe.size(); ++i) probe[i] = static_cast<uint8_t>(i * 29u + 7u);
    const uint64_t base = ud::content_hash_simd(probe.data(), probe.size());
    CHECK(ud::content_hash_simd(probe.data(), probe.size() - 1) != base);
    for (size_t pos = 0; pos < probe.size(); ++pos) {
        probe[pos] ^= 0x01u;
        CHECK(ud::content_hash_simd(probe.data(), probe.size()) != base);
        probe[pos] ^= 0x81u;  // flips bit 0 back and sets bit 7
        CHECK(ud::content_hash_simd(probe.data(), probe.size()) != base);
        probe[pos] ^= 0x80u;
    }
    std::vector<uint8_t> swapped(64);
    std::memcpy(swapped.data(), probe.data() + 32, 32);
    std::memcpy(swapped.data() + 32, probe.data(), 32);
    CHECK(ud::content_hash_simd(swapped.data(), 64) != ud::content_hash_simd(probe.data(), 64));
}

// ---------------------------------------------------------------------------------------------
// 2. texture_sync_scratch::Pool bounds, zero-alloc reuse, >2 MiB auto-release & BoundedLruMap
// ---------------------------------------------------------------------------------------------
void test_scratch_pool_and_bounded_lru() {
    // Pool with default 4 buffers / 24 MiB / 2 MiB auto-release threshold.
    tss::Pool pool;
    CHECK(pool.max_buffers() == 4);
    CHECK(pool.max_pool_bytes() == (size_t{24u} << 20));
    CHECK(pool.max_retained_buffer_bytes() == (size_t{2u} << 20));

    // Unused Lease touches nothing.
    {
        tss::Lease unused(&pool);
        CHECK(unused.data() == nullptr && unused.capacity() == 0);
    }
    CHECK(pool.stats().hits == 0 && pool.stats().misses == 0 && pool.stats().pooled_buffers == 0);

    // Steady-state hit: acquire 512 KiB, return, acquire 256 KiB -> best-fit HIT, 0 new allocs!
    uint8_t* first_ptr = nullptr;
    {
        tss::Lease l(&pool);
        first_ptr = l.ensure(512u << 10);
        CHECK(first_ptr != nullptr && l.capacity() == (512u << 10));
        std::memset(first_ptr, 0xAB, 64);
    }
    {
        const tss::PoolStats s = pool.stats();
        CHECK(s.pooled_buffers == 1 && s.pooled_bytes == (512u << 10) && s.misses == 1 && s.hits == 0);
    }
    {
        tss::Lease l(&pool);
        uint8_t* p = l.ensure(256u << 10);
        CHECK(p == first_ptr && l.capacity() == (512u << 10) && l.size() == (256u << 10));
    }
    CHECK(pool.stats().hits == 1 && pool.stats().misses == 1);

    // High-water > 2 MiB buffer auto-releases immediately on return!
    {
        tss::Lease big(&pool);
        uint8_t* p = big.ensure(3u << 20);
        CHECK(p != nullptr && big.capacity() == (3u << 20));
    }
    {
        const tss::PoolStats s = pool.stats();
        CHECK(s.auto_released == 1);
        CHECK(s.pooled_buffers == 1 && s.pooled_bytes == (512u << 10));
    }

    // Max-buffers cap (4 buffers): holding 5 concurrent <= 2 MiB leases and returning all 5 retains at most 4.
    pool.clear();
    {
        tss::Lease l0(&pool), l1(&pool), l2(&pool), l3(&pool), l4(&pool);
        CHECK(l0.ensure(1u << 20) != nullptr);
        CHECK(l1.ensure(1u << 20) != nullptr);
        CHECK(l2.ensure(1u << 20) != nullptr);
        CHECK(l3.ensure(1u << 20) != nullptr);
        CHECK(l4.ensure(1u << 20) != nullptr);
    }
    {
        const tss::PoolStats s = pool.stats();
        CHECK(s.pooled_buffers == 4);
        CHECK(s.pooled_bytes == (4u << 20));
        CHECK(s.cap_evictions == 1);
    }

    // Global byte cap enforcement (custom pool: max 4 buffers, 2.5 MiB total, 2 MiB max single).
    // LIFO destruction returns `b` (1 MiB) first, then `a` (2 MiB) evicts `b` to stay <= 2.5 MiB.
    {
        tss::Pool tight_pool(4, (2u << 20) + (512u << 10), 2u << 20);
        {
            tss::Lease a(&tight_pool), b(&tight_pool);
            CHECK(a.ensure(2u << 20) != nullptr);
            CHECK(b.ensure(1u << 20) != nullptr);
        }
        const tss::PoolStats s = tight_pool.stats();
        CHECK(s.pooled_bytes <= (2u << 20) + (512u << 10));
        CHECK(s.pooled_buffers == 1 && s.pooled_bytes == (2u << 20) && s.cap_evictions == 1);
    }

    // BoundedLruMap: cap + LRU eviction order + touch-on-find.
    {
        struct U32Hash {
            size_t operator()(uint32_t k) const noexcept { return static_cast<size_t>(k * 2654435761u); }
        };
        tss::BoundedLruMap<uint32_t, uint32_t, U32Hash, 4> lru;
        for (uint32_t k = 1; k <= 4; ++k) {
            CHECK(lru.emplace(k, k * 10u));
        }
        CHECK(lru.size() == 4);
        // Touch key 1 so key 2 becomes the LRU victim.
        uint32_t v = 0;
        CHECK(lru.find_and_touch(1, &v) && v == 10u);
        CHECK(lru.emplace(5, 50u));
        CHECK(lru.size() == 4);
        CHECK(!lru.find_and_touch(2, &v));  // evicted!
        CHECK(lru.find_and_touch(1, &v) && v == 10u);
        CHECK(lru.find_and_touch(5, &v) && v == 50u);
    }
    // 4096-entry cap stress (matches Device::native_by_digest_).
    {
        struct U64Hash {
            size_t operator()(uint64_t k) const noexcept { return static_cast<size_t>(k * 0x9E3779B97F4A7C15ull); }
        };
        tss::BoundedLruMap<uint64_t, uint64_t, U64Hash, 4096> big_lru;
        for (uint64_t k = 0; k < 5000; ++k) {
            big_lru.emplace(k, k + 1u);
        }
        CHECK(big_lru.size() == 4096);
        uint64_t v = 0;
        CHECK(!big_lru.find_and_touch(0, &v));
        CHECK(!big_lru.find_and_touch(903, &v));
        CHECK(big_lru.find_and_touch(904, &v) && v == 905u);
        CHECK(big_lru.find_and_touch(4999, &v) && v == 5000u);
    }
}

// ---------------------------------------------------------------------------------------------
// 3. DirtySlotMask & DirtyBandMask unit tests (<=4 MiB inline + >4 MiB vector + unaligned)
// ---------------------------------------------------------------------------------------------
void test_dirty_slot_mask_and_band_mapping() {
    // Inline <= 64 slots (4 MiB): zero extra_words allocation.
    tds::DirtySlotMask m;
    m.reset_for_range(32, /*mark_all_dirty=*/false);
    CHECK(!m.any() && m.count_dirty() == 0 && m.fraction_dirty() == 0.0f);
    m.mark_slot(3);
    m.mark_slot(19);
    CHECK(m.any() && m.extra_words.empty());
    CHECK(m.test_slot(3) && m.test_slot(19) && !m.test_slot(4));
    CHECK(m.count_dirty() == 2);
    CHECK(m.fraction_dirty() > 0.06f && m.fraction_dirty() < 0.07f);

    // > 64 slots (130 slots ~= 4K Bink2 Y plane 8.3 MiB): spillover extra_words.
    tds::DirtySlotMask big;
    big.reset_for_range(130, /*mark_all_dirty=*/false);
    big.mark_slot(0);
    big.mark_slot(63);
    big.mark_slot(64);
    big.mark_slot(129);
    CHECK(big.count_dirty() == 4);
    CHECK(big.test_slot(0) && big.test_slot(63) && big.test_slot(64) && big.test_slot(129));
    CHECK(!big.test_slot(65) && !big.test_slot(130));
    CHECK(big.fraction_dirty() < 0.05f);

    // record_sorted_dirty_slots filters exact overlapping slots from sorted array.
    const uint64_t base_va = gw::kWindowBase + 100u * gw::kSlotBytes;
    const uint64_t tex_size = 8u * gw::kSlotBytes;  // slots 100..107
    tds::DirtySlotMask rec;
    rec.reset_for_range(8, false);
    const uint64_t dirty[] = {50, 99, 100, 103, 107, 108, 200};
    tds::record_sorted_dirty_slots(rec, base_va, tex_size, dirty, std::size(dirty));
    CHECK(rec.count_dirty() == 3);
    CHECK(rec.test_slot(0) && rec.test_slot(3) && rec.test_slot(7));
    CHECK(!rec.test_slot(1) && !rec.test_slot(2) && !rec.test_slot(4));

    // Unaligned VA -> exact band mapping (base_va + 4 KiB, row_stride = 1024, 256 rows = 4 bands of 64 rows).
    const uint64_t unaligned_va = gw::kWindowBase + 4096u;
    // Spans [4 KiB, 260 KiB) -> 5 slots (slot 0..4).
    const tds::SlotSpan span = tds::slot_span_for_window_range(unaligned_va, 256u * 1024u);
    CHECK(span.valid && span.first_slot == 0 && span.slot_count == 5);

    // Slot 1 covers [64K, 128K) -> offsets [60K, 124K) -> rows [60, 123] -> bands 0 and 1 ONLY.
    tds::DirtySlotMask s1;
    s1.reset_for_range(span.slot_count, false);
    s1.mark_slot(1);
    tds::DirtyBandMask bmask;
    tds::map_dirty_slots_to_bands(s1, unaligned_va, 1024u, 256u, 64u, &bmask);
    CHECK(bmask.count() == 2 && bmask.test(0) && bmask.test(1) && !bmask.test(2) && !bmask.test(3));

    // Slot 4 covers [256K, 320K) -> offsets [252K, 256K) -> rows [252, 255] -> band 3 ONLY.
    tds::DirtySlotMask s4;
    s4.reset_for_range(span.slot_count, false);
    s4.mark_slot(4);
    tds::map_dirty_slots_to_bands(s4, unaligned_va, 1024u, 256u, 64u, &bmask);
    CHECK(bmask.count() == 1 && bmask.test(3) && !bmask.test(0) && !bmask.test(1) && !bmask.test(2));
}

// ---------------------------------------------------------------------------------------------
// 4. R14 Fix 1: Direct band emission on native arena (view->held() == true) -> 0 sync_copied_bytes
// ---------------------------------------------------------------------------------------------
void test_direct_band_emission_zero_sync_copy() {
    gw::reset_for_testing();
    xw::set_policy(xw::PlacementPolicy::Arena);
    os::set_write_tracking(false);
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    gpu::texture_budget().reset();
    gpu::texture_budget().reset_sync_unchanged_split();

    dg::DeviceOptions opts;
    opts.sink = [](const uint8_t*, size_t) {};
    auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
    dev->initialize_guest_payload();

    // Case A: single_linear_direct with row padding needed (300x192 R8_UNORM: tight_row=300, pitch=512).
    {
        constexpr uint32_t kW = 300u;
        constexpr uint32_t kH = 192u;  // 3 bands of 64 rows
        constexpr uint32_t kPitch = 512u;
        constexpr size_t kSize = size_t{kW} * kH;
        const uint64_t va = arena.virtual_alloc(0, 64u << 10, os::kMemCommit | os::kMemReserve,
                                                os::PageProtect::ReadWrite);
        CHECK(va != 0);
        std::vector<uint8_t> pixels(kSize, 0);
        for (uint32_t r = 0; r < kH; ++r) {
            std::memset(pixels.data() + size_t{r} * kW, static_cast<uint8_t>((r & 0x7Fu) + 1u), kW);
        }
        CHECK(com::write_guest(va, pixels.data(), pixels.size()));

        const uint32_t tex_id = dev->ensure_address_texture(
            va, /*R8_UNORM=*/61u, kW, kH, 1u, 1u, /*D3D12_TEXTURE_LAYOUT_UNKNOWN=*/0u,
            playgta6::GpuTextureDimension::Dim2D, false);
        CHECK(tex_id != 0);

        // Baseline upload: 0 sync_copied_bytes!
        const uint64_t copied_before = gpu::texture_budget().stats().sync_copied_bytes;
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copied_before);
            const auto wts = decode_write_textures(enc, tex_id);
            CHECK(wts.size() == 1);
            if (wts.size() == 1) {
                CHECK(wts[0].hdr.origin_y == 0 && wts[0].hdr.width == kW && wts[0].hdr.height == kH);
                CHECK(wts[0].hdr.bytes_per_row == kPitch && wts[0].data.size() == size_t{kPitch} * kH);
                // Verify byte-exact rows + zero-padded tails!
                for (uint32_t r = 0; r < kH; ++r) {
                    CHECK(std::memcmp(wts[0].data.data() + size_t{r} * kPitch, pixels.data() + size_t{r} * kW, kW) ==
                          0);
                    CHECK(ud::all_zero_bytes_simd(wts[0].data.data() + size_t{r} * kPitch + kW, kPitch - kW));
                }
            }
        }

        // Unchanged re-sync: 0 sync_copied_bytes, returns false, increments non-window unchanged counter!
        const uint64_t unch_non_win_before = gpu::texture_budget().sync_unchanged_non_window_bytes();
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(!dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copied_before);
            CHECK(gpu::texture_budget().sync_unchanged_non_window_bytes() == unch_non_win_before + kSize);
            CHECK(decode_write_textures(enc, tex_id).empty());
        }

        // Modify ONLY band 1 (rows 64..127): uploads ONLY rows 64..127 with 0 sync_copied_bytes!
        for (uint32_t r = 64u; r < 128u; ++r) {
            std::memset(pixels.data() + size_t{r} * kW, static_cast<uint8_t>(0xD0u + (r & 0x1Fu)), kW);
        }
        CHECK(com::write_guest(va + size_t{64u} * kW, pixels.data() + size_t{64u} * kW, size_t{64u} * kW));
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copied_before);
            const auto wts = decode_write_textures(enc, tex_id);
            CHECK(wts.size() == 1);
            if (wts.size() == 1) {
                CHECK(wts[0].hdr.origin_y == 64u && wts[0].hdr.width == kW && wts[0].hdr.height == 64u);
                CHECK(wts[0].hdr.bytes_per_row == kPitch && wts[0].data.size() == size_t{kPitch} * 64u);
                for (uint32_t r = 0; r < 64u; ++r) {
                    CHECK(std::memcmp(wts[0].data.data() + size_t{r} * kPitch,
                                      pixels.data() + size_t{64u + r} * kW, kW) == 0);
                    CHECK(ud::all_zero_bytes_simd(wts[0].data.data() + size_t{r} * kPitch + kW, kPitch - kW));
                }
            }
        }
        arena.virtual_free(va, 0, os::kMemRelease);
    }

    // Case B: single_console_linear_direct (layout 0x100, 512x256 RGBA8 = 512 KiB, 4 bands) -> 0 sync_copied_bytes!
    {
        constexpr uint32_t kW = 512u;
        constexpr uint32_t kH = 256u;
        constexpr uint32_t kPitch = kW * 4u;  // 2048 (256B-aligned)
        constexpr size_t kSize = size_t{kPitch} * kH;
        const uint64_t va = arena.virtual_alloc(0, kSize, os::kMemCommit | os::kMemReserve,
                                                os::PageProtect::ReadWrite);
        CHECK(va != 0);
        std::vector<uint8_t> pixels(kSize, 0x33u);
        CHECK(com::write_guest(va, pixels.data(), pixels.size()));

        const uint32_t tex_id = dev->ensure_address_texture(
            va, /*R8G8B8A8_UNORM=*/28u, kW, kH, 1u, 1u, gfx10::kConsoleLinearLayout,
            playgta6::GpuTextureDimension::Dim2D, false);
        CHECK(tex_id != 0);

        const uint64_t copied_before = gpu::texture_budget().stats().sync_copied_bytes;
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copied_before);
            const auto wts = decode_write_textures(enc, tex_id);
            CHECK(wts.size() == 1 && wts[0].hdr.height == kH && wts[0].data.size() == kSize);
            if (wts.size() == 1) {
                CHECK(ud::same_bytes_simd(wts[0].data.data(), pixels.data(), kSize));
            }
        }

        // Modify band 2 (rows 128..191): 0 sync_copied_bytes, emits ONLY band 2!
        std::memset(pixels.data() + size_t{128u} * kPitch, 0x77u, size_t{64u} * kPitch);
        CHECK(com::write_guest(va + size_t{128u} * kPitch, pixels.data() + size_t{128u} * kPitch,
                               size_t{64u} * kPitch));
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copied_before);
            const auto wts = decode_write_textures(enc, tex_id);
            CHECK(wts.size() == 1 && wts[0].hdr.origin_y == 128u && wts[0].hdr.height == 64u);
            if (wts.size() == 1) {
                CHECK(ud::same_bytes_simd(wts[0].data.data(), pixels.data() + size_t{128u} * kPitch,
                                          size_t{64u} * kPitch));
            }
        }
        arena.virtual_free(va, 0, os::kMemRelease);
    }

    dev.reset();
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
    os::set_write_tracking(true);
}

// ---------------------------------------------------------------------------------------------
// 5. R14 Fix 3: Shared-slot false-positive partial-band skip & G75 fraction_dirty() guard
// ---------------------------------------------------------------------------------------------
void test_slot_scoped_dirty_bands_and_g75_guard() {
    constexpr uint64_t k64K = gw::kSlotBytes;
    constexpr uint64_t k16G = 16ull << 30;
    constexpr uint32_t kType = 0x20402000u;

    os::set_write_tracking(false);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);

    // 512x512 RGBA8 = 1 MiB = 16 slots of 64 KiB, 8 bands of 64 rows (128 KiB = 2 slots per band).
    constexpr uint32_t kW = 512u;
    constexpr uint32_t kH = 512u;
    constexpr uint32_t kPitch = kW * 4u;  // 2048 B/row
    constexpr size_t kTexBytes = size_t{kPitch} * kH;  // 1 MiB
    constexpr size_t kTexSlots = kTexBytes / k64K;     // 16 slots

    void* cpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x21u, 0x4u);
    void* gpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x3u, 0x801u);
    CHECK(cpu_win != nullptr && gpu_win != nullptr);
    const uint64_t C = os::win32::get_vmem_arena()->guest_address(cpu_win);
    const uint64_t G = os::win32::get_vmem_arena()->guest_address(gpu_win);
    CHECK(C == gw::kWindowBase && xw::is_phantom(G, k16G));

    size_t alloc_count = kTexSlots;
    std::vector<uint64_t> pfn(kTexSlots, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &alloc_count, pfn.data()) == 1 && alloc_count == kTexSlots);
    const uint64_t tex_cpu = C + 4u * k64K;
    const uint64_t tex_gpu = G + 4u * k64K;
    std::vector<uint64_t> slot_vas(kTexSlots);
    for (size_t i = 0; i < kTexSlots; ++i) {
        slot_vas[i] = tex_cpu + i * k64K;
    }
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(slot_vas.data(), kTexSlots, pfn.data()) == 1);

    com::reset_com_bridge();
    com::set_guest_memory(os::win32::get_vmem_arena());
    gpu::texture_budget().reset();
    gpu::texture_budget().reset_sync_unchanged_split();

    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        const uint32_t tex_id = dev->ensure_address_texture(
            tex_gpu, /*R8G8B8A8_UNORM=*/28u, kW, kH, 1u, 1u, gfx10::kConsoleLinearLayout,
            playgta6::GpuTextureDimension::Dim2D, false);
        CHECK(tex_id != 0);

        auto sync_once = [&](gpu::CommandEncoder& tex_enc) {
            gpu::CommandEncoder buf_enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(buf_enc);
            const bool uploaded = dev->sync_bound_texture_memory(tex_id, tex_enc);
            dev->end_submission();
            return uploaded;
        };

        std::vector<uint8_t> pixels(kTexBytes, 0x22u);
        CHECK(com::write_guest(tex_cpu, pixels.data(), pixels.size()));

        // Baseline upload (frame 0): establishes all 8 band hashes (1 MiB splits into two 512 KiB packets).
        {
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            const auto wts = decode_write_textures(enc, tex_id);
            uint32_t total_rows = 0;
            for (const auto& w : wts) total_rows += w.hdr.height;
            CHECK(wts.size() == 2 && total_rows == kH);
        }

        // Shared-slot false positive: mark ONLY slot 0 dirty (without changing bytes).
        // Slot 0 overlaps ONLY band 0 (128 KiB), so unchanged scan MUST be 128 KiB (not 1 MiB!)
        // and MUST return false with 0 uploads!
        gw::mark_written(tex_cpu, 64);
        const uint64_t unch_in_win_before = gpu::texture_budget().sync_unchanged_in_window_bytes();
        const uint64_t copied_before = gpu::texture_budget().stats().sync_copied_bytes;
        {
            gpu::CommandEncoder enc;
            CHECK(!sync_once(enc));
            CHECK(decode_write_textures(enc, tex_id).empty());
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copied_before);
            const uint64_t scanned = gpu::texture_budget().sync_unchanged_in_window_bytes() - unch_in_win_before;
            CHECK(scanned == 128u * 1024u);  // ONLY band 0 (64 rows * 2048 B = 128 KiB), not 1 MiB!
        }

        // Drive into G75 streaming mode (3 consecutive full-surface dirty updates -> streaming_full_frames == 3).
        for (uint8_t step = 1; step <= 3; ++step) {
            std::fill(pixels.begin(), pixels.end(), static_cast<uint8_t>(0x30u + step));
            CHECK(com::write_guest(tex_cpu, pixels.data(), pixels.size()));
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            dg::TrackedTexture info{};
            CHECK(dev->tracked_texture_info(tex_id, &info));
            CHECK(info.streaming_full_frames == step);
        }

        // G75 fraction_dirty() >= 0.75f guard test:
        // Mark ONLY 1 of 16 slots (fraction = 1/16 = 0.0625 < 0.75) without changing pixel content
        // (simulating a shared-slot neighbor CPU buffer write on a held Bink2 frame).
        // MUST NOT trigger skip_streaming_hash: 0 uploads, only 128 KiB scanned, streaming_full_frames resets to 0!
        gw::mark_written(tex_cpu + 15u * k64K, 64);  // slot 15 -> band 7 only
        const uint64_t unch_before_guard = gpu::texture_budget().sync_unchanged_in_window_bytes();
        {
            gpu::CommandEncoder enc;
            CHECK(!sync_once(enc));
            CHECK(decode_write_textures(enc, tex_id).empty());
            CHECK(gpu::texture_budget().sync_unchanged_in_window_bytes() - unch_before_guard == 128u * 1024u);
            dg::TrackedTexture info{};
            CHECK(dev->tracked_texture_info(tex_id, &info));
            CHECK(info.streaming_full_frames == 0);
        }

        // Now re-enter streaming mode (3 full updates), then write 12/16 slots (fraction = 0.75 >= 0.75):
        // skip_streaming_hash MUST trigger on frame 4 with 0 sync_copied_bytes!
        for (uint8_t step = 1; step <= 3; ++step) {
            std::fill(pixels.begin(), pixels.end(), static_cast<uint8_t>(0x60u + step));
            CHECK(com::write_guest(tex_cpu, pixels.data(), pixels.size()));
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
        }
        std::fill(pixels.begin(), pixels.begin() + 12u * k64K, 0x99u);
        CHECK(com::write_guest(tex_cpu, pixels.data(), 12u * k64K));
        {
            const uint64_t c0 = gpu::texture_budget().stats().sync_copied_bytes;
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == c0);
            const auto wts = decode_write_textures(enc, tex_id);
            uint32_t total_rows = 0;
            for (const auto& w : wts) total_rows += w.hdr.height;
            CHECK(wts.size() == 2 && total_rows == kH);
            dg::TrackedTexture info{};
            CHECK(dev->tracked_texture_info(tex_id, &info));
            CHECK(info.streaming_full_frames >= 3 && info.last_upload_hash == 0);
        }
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    xw::set_policy(xw::PlacementPolicy::Arena);
    os::set_write_tracking(true);
}

// ---------------------------------------------------------------------------------------------
// 6. R14 Fix 5: Split-window in-place hashing (0 sync_copied_bytes on zero/unchanged)
// ---------------------------------------------------------------------------------------------
void test_split_window_in_place_hashing() {
    constexpr uint64_t k64K = gw::kSlotBytes;
    constexpr uint64_t k16G = 16ull << 30;
    constexpr uint32_t kType = 0x20402000u;

    os::set_write_tracking(false);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);

    // 256x256 RGBA8 console-linear = 256 KiB = 4 slots of 64 KiB, 4 bands of 64 rows (64 KiB = 1 slot/band).
    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 256u;
    constexpr uint32_t kPitch = kW * 4u;  // 1024 B/row
    constexpr size_t kTexBytes = size_t{kPitch} * kH;  // 256 KiB = 4 slots

    void* cpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x21u, 0x4u);
    void* gpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x3u, 0x801u);
    CHECK(cpu_win != nullptr && gpu_win != nullptr);
    const uint64_t C = os::win32::get_vmem_arena()->guest_address(cpu_win);
    const uint64_t G = os::win32::get_vmem_arena()->guest_address(gpu_win);
    CHECK(C == gw::kWindowBase && xw::is_phantom(G, k16G));

    // Map 4 explicitly non-adjacent 64 KiB host buffers into consecutive window slots so
    // gw::contiguous() / GuestRangeView::data() is GUARANTEED nullptr (genuine split-window!).
    // (XMemMapPhysicalPagesScatter compacts runs to stay contiguous; direct map_slot keeps them split.)
    std::vector<uint8_t> backing(8u * k64K, 0);
    const uint64_t tex_cpu = C + 4u * k64K;
    const uint64_t tex_gpu = G + 4u * k64K;
    for (size_t i = 0; i < 4; ++i) {
        CHECK(gw::map_slot(tex_cpu + i * k64K, backing.data() + (i * 2u) * k64K));
    }

    // Confirm this range is genuinely non-contiguous (split-window!).
    CHECK(gw::contiguous(tex_cpu, kTexBytes) == nullptr);

    com::reset_com_bridge();
    com::set_guest_memory(os::win32::get_vmem_arena());
    gpu::texture_budget().reset();
    gpu::texture_budget().reset_sync_unchanged_split();

    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        const uint32_t tex_id = dev->ensure_address_texture(
            tex_gpu, /*R8G8B8A8_UNORM=*/28u, kW, kH, 1u, 1u, gfx10::kConsoleLinearLayout,
            playgta6::GpuTextureDimension::Dim2D, false);
        CHECK(tex_id != 0);

        auto sync_once = [&](gpu::CommandEncoder& tex_enc) {
            gpu::CommandEncoder buf_enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(buf_enc);
            const bool uploaded = dev->sync_bound_texture_memory(tex_id, tex_enc);
            dev->end_submission();
            return uploaded;
        };

        // 1. All-zero split-window initial check: returns false with 0 sync_copied_bytes!
        {
            const uint64_t c0 = gpu::texture_budget().stats().sync_copied_bytes;
            gpu::CommandEncoder enc;
            CHECK(!sync_once(enc));
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == c0);
            CHECK(decode_write_textures(enc, tex_id).empty());
        }

        // 2. Write distinct data into all 4 split slots; verify inspect_split_window_surface hash parity!
        std::vector<uint8_t> pixels(kTexBytes);
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = static_cast<uint8_t>(((i * 37u) + 11u) & 0xFFu);
        }
        CHECK(com::write_guest(tex_cpu, pixels.data(), pixels.size()));
        const auto probe = tbu::inspect_split_window_surface(tex_cpu, kTexBytes, true);
        CHECK(probe.any_readable && !probe.all_zero);
        CHECK(probe.hash == ud::content_hash_simd(pixels.data(), pixels.size()));

        // Baseline upload of split-window texture: exact pixels uploaded.
        {
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            const auto wts = decode_write_textures(enc, tex_id);
            CHECK(wts.size() == 1 && wts[0].hdr.height == kH && wts[0].data.size() == kTexBytes);
            if (wts.size() == 1) {
                CHECK(ud::same_bytes_simd(wts[0].data.data(), pixels.data(), kTexBytes));
            }
        }

        // 3. Re-mark all slots dirty without changing bytes -> segmented in-place hash skips with 0 copies!
        gw::mark_written(tex_cpu, kTexBytes);
        {
            const uint64_t c0 = gpu::texture_budget().stats().sync_copied_bytes;
            gpu::CommandEncoder enc;
            CHECK(!sync_once(enc));
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == c0);
            CHECK(decode_write_textures(enc, tex_id).empty());
        }

        // 4. Modify ONLY band 2 (slot 2, 64 KiB out of 256 KiB):
        //    Only band 2 (64 KiB) is copied & uploaded (not 256 KiB!), byte-exact!
        std::memset(pixels.data() + 2u * k64K, 0xEEu, k64K);
        CHECK(com::write_guest(tex_cpu + 2u * k64K, pixels.data() + 2u * k64K, k64K));
        {
            const uint64_t c0 = gpu::texture_budget().stats().sync_copied_bytes;
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            CHECK(gpu::texture_budget().stats().sync_copied_bytes - c0 == k64K);
            const auto wts = decode_write_textures(enc, tex_id);
            CHECK(wts.size() == 1 && wts[0].hdr.origin_y == 128u && wts[0].hdr.height == 64u);
            if (wts.size() == 1) {
                CHECK(ud::same_bytes_simd(wts[0].data.data(), pixels.data() + 2u * k64K, k64K));
            }
        }
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    xw::set_policy(xw::PlacementPolicy::Arena);
    os::set_write_tracking(true);
}

}  // namespace

int main() {
    test_content_hash_simd_parity_and_sensitivity();
    test_scratch_pool_and_bounded_lru();
    test_dirty_slot_mask_and_band_mapping();
    test_direct_band_emission_zero_sync_copy();
    test_slot_scoped_dirty_bands_and_g75_guard();
    test_split_window_in_place_hashing();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_texture_sync_opt: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_texture_sync_opt: all tests passed\n");
    return 0;
}

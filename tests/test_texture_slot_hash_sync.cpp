// Unit & integration tests for Wave 5 / R19 Fixes 1A + 1C + texture_sync_generation wiring (#2419):
//  - Fix 1A: TextureBudget split sync_unchanged_in_window / sync_unchanged_non_window in stats(),
//            reset(), and browser_diag_json.cpp serialization.
//  - Fix 1B-Device: Device wires bo.texture_sync_generation (non-null, non-zero, monotonic on
//            dirty-mark / invalidation / eviction / remap) so CommandListBridge::tex_sync_dedup_
//            deduplicates repeated draws without ever hiding a genuine CPU texture write.
//  - Fix 1C: SlotHashTable per-64-KiB-slot SIMD hashing (16 MiB -> 64 KiB on 1 dirty slot,
//            1-byte flip lossless detection, unaligned start & partial tail slots) and end-to-end
//            in-window tiled / mipmapped texture sync (contiguous & split-window).
//  - Device recovery: a device_generation bump makes the next submit re-upload tracked textures once.

#include "abi/playgta6_abi.h"
#include "gpu/browser_diag_json.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/device_generation.h"
#include "gpu/gfx10_detile.h"
#include "gpu/texture_budget.h"
#include "gpu/texture_dirty_slots.h"
#include "gpu/texture_slot_hashes.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace dg = playgta6::gpu::d3d12_guest;
namespace tds = playgta6::gpu::texture_dirty_slots;
namespace tsh = playgta6::gpu::texture_slot_hashes;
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

bool has(std::string_view s, std::string_view needle) {
    return s.find(needle) != std::string_view::npos;
}

uint32_t count_write_textures(const gpu::CommandEncoder& enc, uint32_t filter_id) {
    uint32_t count = 0;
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
            playgta6::GpuWriteTexturePayload p{};
            std::memcpy(&p, enc.data() + off, sizeof(p));
            if (filter_id == 0 || p.texture_id == filter_id) {
                ++count;
            }
        }
        off += h.payload_bytes;
    }
    return count;
}

// ---------------------------------------------------------------------------------------------
// 1. Fix 1A: TextureBudget split telemetry -> stats() -> reset() -> browser_diag_json
// ---------------------------------------------------------------------------------------------
void test_split_sync_unchanged_telemetry_and_json() {
    constexpr uint64_t kMiB = 1ull << 20;
    gpu::texture_budget().reset();
    {
        const gpu::TextureBudgetStats s0 = gpu::texture_budget().stats();
        CHECK(s0.sync_unchanged_bytes == 0);
        CHECK(s0.sync_unchanged_in_window_bytes == 0);
        CHECK(s0.sync_unchanged_non_window_bytes == 0);
    }

    gpu::texture_budget().note_sync_copy(12ull * kMiB);
    gpu::texture_budget().note_sync_unchanged_split(37ull * kMiB, /*in_window=*/true);
    gpu::texture_budget().note_sync_unchanged_split(19ull * kMiB, /*in_window=*/false);

    const gpu::TextureBudgetStats s1 = gpu::texture_budget().stats();
    CHECK(s1.sync_copied_bytes == 12ull * kMiB);
    CHECK(s1.sync_unchanged_bytes == 56ull * kMiB);
    CHECK(s1.sync_unchanged_in_window_bytes == 37ull * kMiB);
    CHECK(s1.sync_unchanged_non_window_bytes == 19ull * kMiB);

    gpu::BrowserGpuDiagSnapshot snap{};
    snap.texture_budget = s1;
    const std::string json = gpu::browser_gpu_diagnostics_json(snap);
    CHECK(has(json, "\"sync_copied_mb\":12"));
    CHECK(has(json, "\"sync_unchanged_mb\":56"));
    CHECK(has(json, "\"sync_unchanged_in_window_mb\":37"));
    CHECK(has(json, "\"sync_unchanged_non_window_mb\":19"));

    gpu::texture_budget().reset();
    const gpu::TextureBudgetStats s2 = gpu::texture_budget().stats();
    CHECK(s2.sync_unchanged_bytes == 0);
    CHECK(s2.sync_unchanged_in_window_bytes == 0);
    CHECK(s2.sync_unchanged_non_window_bytes == 0);
    CHECK(gpu::texture_budget().sync_unchanged_in_window_bytes() == 0);
    CHECK(gpu::texture_budget().sync_unchanged_non_window_bytes() == 0);
}

// ---------------------------------------------------------------------------------------------
// 2. Fix 1C: SlotHashTable (16 MiB single-slot skip, 1-byte flip, unaligned start & partial end)
// ---------------------------------------------------------------------------------------------
void test_slot_hash_table_16mb_and_unaligned_edges() {
    constexpr size_t k64K = static_cast<size_t>(gw::kSlotBytes);
    constexpr size_t k16M = 16u * 1024u * 1024u;  // 256 slots
    constexpr uint32_t kSlots = static_cast<uint32_t>(k16M / k64K);

    std::vector<uint8_t> surf(k16M);
    for (size_t i = 0; i < surf.size(); ++i) {
        surf[i] = static_cast<uint8_t>((i * 29u + 7u) ^ (i >> 8));
    }

    const uint64_t aligned_va = gw::kWindowBase + 16ull * k64K;
    const tds::SlotSpan span = tds::slot_span_for_window_range(aligned_va, k16M);
    CHECK(span.valid && span.first_slot == 16u && span.slot_count == kSlots);

    tsh::SlotHashTable table;
    table.populate(surf.data(), surf.size(), span);
    CHECK(table.matches_span(span));
    CHECK(table.matches(aligned_va, surf.size(), span));
    CHECK(table.surface_hash() != 0);

    // 1 dirty slot unchanged -> returns false and scans ONLY 64 KiB (256x smaller than 16 MiB!).
    tds::DirtySlotMask dirty;
    dirty.reset_for_range(kSlots, /*mark_all_dirty=*/false);
    dirty.mark_slot(137u);
    uint64_t scanned = 0;
    CHECK(!table.any_dirty_slot_changed(surf.data(), surf.size(), span, dirty, &scanned));
    CHECK(scanned == k64K);

    // 1-byte flip in slot 137 (first, middle, last byte) -> MUST detect every flip!
    for (size_t delta : {size_t{0}, k64K / 2u, k64K - 1u}) {
        const size_t idx = size_t{137u} * k64K + delta;
        surf[idx] ^= 0x01u;
        uint64_t flip_scanned = 0;
        CHECK(table.any_dirty_slot_changed(surf.data(), surf.size(), span, dirty, &flip_scanned));
        CHECK(flip_scanned == k64K);
        surf[idx] ^= 0x01u;  // restore -> unchanged again
        CHECK(!table.any_dirty_slot_changed(surf.data(), surf.size(), span, dirty, &flip_scanned));
        CHECK(flip_scanned == k64K);
    }

    // all_dirty forces full check (returns true).
    dirty.mark_all();
    CHECK(table.any_dirty_slot_changed(surf.data(), surf.size(), span, dirty, &scanned));

    // Unaligned start + partial tail slot:
    // cpu_va = kWindowBase + 0x1234, size = 0x24000 ->
    //   slot 0: [0, 0xEDCC) (60876 B), slot 1: [0xEDCC, 0x1EDCC) (65536 B), slot 2: [0x1EDCC, 0x24000) (21044 B).
    const uint64_t unaligned_va = gw::kWindowBase + 0x1234ull;
    constexpr size_t kUnalignedSize = 0x24000u;
    const tds::SlotSpan uspan = tds::slot_span_for_window_range(unaligned_va, kUnalignedSize);
    CHECK(uspan.valid && uspan.first_slot == 0u && uspan.slot_count == 3u);

    std::vector<uint8_t> ubuf(kUnalignedSize);
    for (size_t i = 0; i < ubuf.size(); ++i) {
        ubuf[i] = static_cast<uint8_t>((i * 53u + 3u) & 0xFFu);
    }
    tsh::SlotHashTable utable;
    utable.populate(ubuf.data(), ubuf.size(), unaligned_va, uspan);
    CHECK(utable.matches(unaligned_va, ubuf.size(), uspan));

    const size_t expected_lens[3] = {0x10000u - 0x1234u, 0x10000u, kUnalignedSize - (0x20000u - 0x1234u)};
    CHECK(expected_lens[0] + expected_lens[1] + expected_lens[2] == kUnalignedSize);
    const size_t slot_starts[3] = {0u, expected_lens[0], expected_lens[0] + expected_lens[1]};

    for (uint32_t s = 0; s < 3u; ++s) {
        tds::DirtySlotMask dm;
        dm.reset_for_range(3u, false);
        dm.mark_slot(s);
        uint64_t uscan = 0;
        CHECK(!utable.any_dirty_slot_changed(ubuf.data(), ubuf.size(), unaligned_va, uspan, dm, &uscan));
        CHECK(uscan == expected_lens[s]);

        // Flip first and last byte of each partial/full slot.
        for (size_t pos : {slot_starts[s], slot_starts[s] + expected_lens[s] - 1u}) {
            ubuf[pos] ^= 0x80u;
            CHECK(utable.any_dirty_slot_changed(ubuf.data(), ubuf.size(), unaligned_va, uspan, dm, &uscan));
            CHECK(uscan == expected_lens[s]);
            ubuf[pos] ^= 0x80u;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Fix 1C + 1B-Device E2E: In-window tiled texture slot-hash skip + texture_sync_generation
// ---------------------------------------------------------------------------------------------
void test_in_window_tiled_slot_hash_and_sync_generation() {
    constexpr uint64_t k64K = gw::kSlotBytes;
    constexpr uint64_t k16G = 16ull << 30;
    constexpr uint32_t kType = 0x20402000u;

    os::set_write_tracking(false);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);

    void* cpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x21u, 0x4u);
    void* gpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x3u, 0x801u);
    CHECK(cpu_win != nullptr && gpu_win != nullptr);
    const uint64_t C = os::win32::get_vmem_arena()->guest_address(cpu_win);
    const uint64_t G = os::win32::get_vmem_arena()->guest_address(gpu_win);
    CHECK(C == gw::kWindowBase && xw::is_phantom(G, k16G));

    // 1024x1024 RGBA8 tiled console texture (layout 0x109 = SW_64KB_S): 4 MiB = 64 slots of 64 KiB.
    // Bypasses can_partial_bands because !direct_2d_linear -> uses Fix 1C SlotHashTable!
    constexpr uint32_t kW = 1024u;
    constexpr uint32_t kH = 1024u;
    constexpr uint32_t kTiledLayout = 0x109u;
    gfx10::TextureLayoutDesc tdesc{};
    tdesc.dxgi_format = 28u;  // R8G8B8A8_UNORM
    tdesc.width = kW;
    tdesc.height = kH;
    tdesc.depth = 1u;
    tdesc.mip_levels = 1u;
    tdesc.d3d12_layout = kTiledLayout;
    tdesc.array_size = 1u;
    const gfx10::MipPlacement mp = gfx10::mip_placement(tdesc, 0u);
    CHECK(mp.ok && mp.surface_bytes >= 4ull * 1024u * 1024u);
    const size_t tex_slots = static_cast<size_t>((mp.surface_bytes + k64K - 1u) / k64K);

    size_t alloc_count = tex_slots;
    std::vector<uint64_t> pfn(tex_slots, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &alloc_count, pfn.data()) == 1 && alloc_count == tex_slots);
    const uint64_t tex_cpu = C + 8u * k64K;
    const uint64_t tex_gpu = G + 8u * k64K;
    std::vector<uint64_t> slot_vas(tex_slots);
    for (size_t i = 0; i < tex_slots; ++i) {
        slot_vas[i] = tex_cpu + i * k64K;
    }
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(slot_vas.data(), tex_slots, pfn.data()) == 1);

    com::reset_com_bridge();
    com::set_guest_memory(os::win32::get_vmem_arena());
    gpu::texture_budget().reset();

    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // Fix 1B-Device: bo.texture_sync_generation MUST be wired non-null and non-zero!
        const auto& gen_cb = dev->state_bridge().options().texture_sync_generation;
        CHECK(static_cast<bool>(gen_cb));
        const uint64_t gen0 = gen_cb(1u);
        CHECK(gen0 != 0 && gen0 == dev->texture_sync_generation());

        const uint32_t tex_id = dev->ensure_address_texture(
            tex_gpu, /*R8G8B8A8_UNORM=*/28u, kW, kH, 1u, 1u, kTiledLayout,
            playgta6::GpuTextureDimension::Dim2D, false);
        CHECK(tex_id != 0);
        const uint64_t gen_after_track = gen_cb(tex_id);
        CHECK(gen_after_track != gen0);

        auto sync_once = [&](gpu::CommandEncoder& tex_enc) {
            gpu::CommandEncoder buf_enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(buf_enc);
            const bool uploaded = dev->sync_bound_texture_memory(tex_id, tex_enc);
            dev->end_submission();
            return uploaded;
        };

        // Write non-zero tiled payload and perform baseline upload.
        std::vector<uint8_t> bytes(static_cast<size_t>(mp.surface_bytes), 0x4Au);
        CHECK(com::write_guest(tex_cpu, bytes.data(), bytes.size()));
        {
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            CHECK(count_write_textures(enc, tex_id) >= 1u);
            dg::TrackedTexture info{};
            CHECK(dev->tracked_texture_info(tex_id, &info));
            CHECK(info.ever_uploaded && info.slot_hashes.slot_count == tex_slots);
        }

        // Shared-slot false positive: mark ONLY slot 5 dirty without changing bytes.
        // 1) flush_cpu_buffers() MUST bump texture_sync_generation!
        // 2) sync_bound_texture_memory() MUST scan ONLY 64 KiB (not 4+ MiB!), copy 0 bytes,
        //    upload 0 packets, and record 64 KiB in sync_unchanged_in_window_bytes!
        const uint64_t gen_before_dirty = gen_cb(tex_id);
        const uint64_t unch_before = gpu::texture_budget().stats().sync_unchanged_in_window_bytes;
        const uint64_t copied_before = gpu::texture_budget().stats().sync_copied_bytes;
        gw::mark_written(tex_cpu + 5u * k64K, 128);
        {
            gpu::CommandEncoder buf_enc;
            gpu::CommandEncoder tex_enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(buf_enc);
            const uint64_t gen_after_dirty = gen_cb(tex_id);
            CHECK(gen_after_dirty != gen_before_dirty);
            CHECK(!dev->sync_bound_texture_memory(tex_id, tex_enc));
            dev->end_submission();
            CHECK(count_write_textures(tex_enc, tex_id) == 0u);
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copied_before);
            CHECK(gpu::texture_budget().stats().sync_unchanged_in_window_bytes - unch_before == k64K);
        }

        // Clean in-window texture returns stable generation across repeated calls (enables tex_sync_dedup_),
        // and clean flush MUST NOT bump texture_sync_generation!
        const uint64_t gen_before_clean = gen_cb(tex_id);
        CHECK(gen_before_clean == dev->texture_sync_generation());
        CHECK(gen_cb(tex_id) == gen_before_clean);
        {
            gpu::CommandEncoder buf_enc;
            dev->flush_cpu_buffers(buf_enc);
            CHECK(gen_cb(tex_id) == gen_before_clean);
            CHECK(dev->texture_sync_generation() == gen_before_clean);
        }

        // Direct in-window CPU write (even BEFORE flush_cpu_buffers!) immediately changes gen_cb(tex_id)!
        const uint8_t flipped = static_cast<uint8_t>(bytes[5u * k64K + 321u] ^ 0xFFu);
        bytes[5u * k64K + 321u] = flipped;
        CHECK(com::write_guest(tex_cpu + 5u * k64K + 321u, &flipped, 1u));
        CHECK(gen_cb(tex_id) != gen_before_clean);
        {
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            CHECK(count_write_textures(enc, tex_id) >= 1u);
        }

        const uint64_t unch_after_refresh = gpu::texture_budget().stats().sync_unchanged_in_window_bytes;
        gw::mark_written(tex_cpu + 5u * k64K, 64);
        {
            gpu::CommandEncoder enc;
            CHECK(!sync_once(enc));
            CHECK(count_write_textures(enc, tex_id) == 0u);
            CHECK(gpu::texture_budget().stats().sync_unchanged_in_window_bytes - unch_after_refresh == k64K);
        }

        // Worker device recovery (gpu/device_generation.h): the host texture was recreated zeroed, so the next
        // submit forgets its upload state and the unchanged guest bytes are uploaded again, once.
        {
            const uint64_t gen_before_rec = gen_cb(tex_id);
            dev->submit_parts({}, {});
            CHECK(gen_cb(tex_id) == gen_before_rec);  // no new generation: nothing forgotten
            CHECK(gpu::device_generation::note(gpu::device_generation::current() + 1u));
            dev->submit_parts({}, {});
            CHECK(gen_cb(tex_id) != gen_before_rec);
            dg::TrackedTexture info{};
            CHECK(dev->tracked_texture_info(tex_id, &info) && !info.ever_uploaded && info.subresource_hashes.empty());
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            CHECK(count_write_textures(enc, tex_id) >= 1u);
            const uint64_t gen_after_upload = gen_cb(tex_id);
            dev->submit_parts({}, {});  // the same generation again: no second reset
            CHECK(gen_cb(tex_id) == gen_after_upload);
            gpu::CommandEncoder again;
            CHECK(!sync_once(again));
            CHECK(count_write_textures(again, tex_id) == 0u);
        }

        // Invalidation via note_texture_copy_destination & untrack_guest_texture bumps generation.
        const uint64_t gen_before_inv = gen_cb(tex_id);
        dev->note_texture_copy_destination(tex_id);
        const uint64_t gen_after_copy_dst = gen_cb(tex_id);
        CHECK(gen_after_copy_dst != gen_before_inv);
        dev->untrack_guest_texture(tex_id);
        CHECK(gen_cb(tex_id) != gen_after_copy_dst);
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    xw::set_policy(xw::PlacementPolicy::Arena);
    os::set_write_tracking(true);
}

// ---------------------------------------------------------------------------------------------
// 4. Fix 1C Split-Window: non-contiguous in-window tiled texture uses SlotHashTable (0 copies!)
// ---------------------------------------------------------------------------------------------
void test_split_window_tiled_slot_hash_skip() {
    constexpr uint64_t k64K = gw::kSlotBytes;
    constexpr uint64_t k16G = 16ull << 30;
    constexpr uint32_t kType = 0x20402000u;

    os::set_write_tracking(false);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);

    void* cpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x21u, 0x4u);
    void* gpu_win = pg6_xbox_XMemVirtualAlloc(nullptr, k16G, kType, 0x3u, 0x801u);
    CHECK(cpu_win != nullptr && gpu_win != nullptr);
    const uint64_t C = os::win32::get_vmem_arena()->guest_address(cpu_win);
    const uint64_t G = os::win32::get_vmem_arena()->guest_address(gpu_win);

    // 512x512 RGBA8 tiled (layout 0x109 = 1 MiB = 16 slots), mapped non-contiguously!
    constexpr uint32_t kW = 512u;
    constexpr uint32_t kH = 512u;
    constexpr uint32_t kTiledLayout = 0x109u;
    gfx10::TextureLayoutDesc tdesc{};
    tdesc.dxgi_format = 28u;
    tdesc.width = kW;
    tdesc.height = kH;
    tdesc.depth = 1u;
    tdesc.mip_levels = 1u;
    tdesc.d3d12_layout = kTiledLayout;
    tdesc.array_size = 1u;
    const gfx10::MipPlacement mp = gfx10::mip_placement(tdesc, 0u);
    CHECK(mp.ok && mp.surface_bytes >= 1024u * 1024u);
    const size_t tex_slots = static_cast<size_t>((mp.surface_bytes + k64K - 1u) / k64K);

    std::vector<uint8_t> backing(tex_slots * 2u * k64K, 0x55u);
    const uint64_t tex_cpu = C + 4u * k64K;
    const uint64_t tex_gpu = G + 4u * k64K;
    for (size_t i = 0; i < tex_slots; ++i) {
        CHECK(gw::map_slot(tex_cpu + i * k64K, backing.data() + (i * 2u) * k64K));
    }
    CHECK(gw::contiguous(tex_cpu, static_cast<size_t>(mp.surface_bytes)) == nullptr);

    com::reset_com_bridge();
    com::set_guest_memory(os::win32::get_vmem_arena());
    gpu::texture_budget().reset();

    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        const uint32_t tex_id = dev->ensure_address_texture(
            tex_gpu, 28u, kW, kH, 1u, 1u, kTiledLayout, playgta6::GpuTextureDimension::Dim2D, false);
        CHECK(tex_id != 0);

        auto sync_once = [&](gpu::CommandEncoder& tex_enc) {
            gpu::CommandEncoder buf_enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(buf_enc);
            const bool uploaded = dev->sync_bound_texture_memory(tex_id, tex_enc);
            dev->end_submission();
            return uploaded;
        };

        {
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            CHECK(count_write_textures(enc, tex_id) >= 1u);
        }

        // Mark ONLY slot 3 dirty without changing bytes -> 0 copies, 64 KiB unchanged scan!
        const uint64_t unch0 = gpu::texture_budget().stats().sync_unchanged_in_window_bytes;
        const uint64_t copy0 = gpu::texture_budget().stats().sync_copied_bytes;
        gw::mark_written(tex_cpu + 3u * k64K, 16);
        {
            gpu::CommandEncoder enc;
            CHECK(!sync_once(enc));
            CHECK(count_write_textures(enc, tex_id) == 0u);
            CHECK(gpu::texture_budget().stats().sync_copied_bytes == copy0);
            CHECK(gpu::texture_budget().stats().sync_unchanged_in_window_bytes - unch0 == k64K);
        }

        // Flip 1 byte in split slot 3 -> detects and re-uploads!
        const uint8_t flip = 0xAAu;
        CHECK(com::write_guest(tex_cpu + 3u * k64K + 77u, &flip, 1u));
        {
            gpu::CommandEncoder enc;
            CHECK(sync_once(enc));
            CHECK(count_write_textures(enc, tex_id) >= 1u);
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
    test_split_sync_unchanged_telemetry_and_json();
    test_slot_hash_table_16mb_and_unaligned_edges();
    test_in_window_tiled_slot_hash_and_sync_generation();
    test_split_window_tiled_slot_hash_skip();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_texture_slot_hash_sync: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_texture_slot_hash_sync: all tests passed\n");
    return 0;
}

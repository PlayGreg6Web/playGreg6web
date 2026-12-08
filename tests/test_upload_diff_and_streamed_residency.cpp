// Unit tests for Wasm SIMD128/SSE2 shadow compare, coalesced sub-range diff uploads,
// storage-home covering/zero deduplication, and streamed texture residency fixes 1-3 (#2419).

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/gfx10_detile.h"
#include "gpu/streamed_texture_residency.h"
#include "gpu/upload_diff_helpers.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace dg = playgta6::gpu::d3d12_guest;
namespace ud = playgta6::gpu::upload_diff;
namespace sr = playgta6::gpu::streamed_residency;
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

struct DecodedWriteBuf {
    uint32_t id = 0;
    uint32_t offset = 0;
    std::vector<uint8_t> bytes;
};

struct DecodedWriteTex {
    uint32_t id = 0;
    uint32_t mip = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t data_len = 0;
};

std::vector<DecodedWriteBuf> decode_write_buffers(const uint8_t* data, size_t size, uint32_t filter_id = 0) {
    std::vector<DecodedWriteBuf> out;
    size_t off = 0;
    while (off + sizeof(playgta6::GpuPacketHeader) <= size) {
        playgta6::GpuPacketHeader h{};
        std::memcpy(&h, data + off, sizeof(h));
        off += sizeof(h);
        if (off + h.payload_bytes > size) {
            break;
        }
        if (static_cast<playgta6::GpuOpcode>(h.opcode) == playgta6::GpuOpcode::WriteBuffer &&
            h.payload_bytes >= sizeof(playgta6::GpuWriteBufferPayload)) {
            playgta6::GpuWriteBufferPayload w{};
            std::memcpy(&w, data + off, sizeof(w));
            if (filter_id == 0 || w.id == filter_id) {
                DecodedWriteBuf rec{};
                rec.id = w.id;
                rec.offset = w.dst_offset;
                const uint8_t* payload = data + off + sizeof(w);
                rec.bytes.assign(payload, payload + w.data_len);
                out.push_back(std::move(rec));
            }
        }
        off += h.payload_bytes;
    }
    return out;
}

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
            playgta6::GpuWriteTexturePayload w{};
            std::memcpy(&w, enc.data() + off, sizeof(w));
            if (filter_id == 0 || w.texture_id == filter_id) {
                out.push_back({w.texture_id, w.mip_level, w.width, w.height, w.data_len});
            }
        }
        off += h.payload_bytes;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// 1. SIMD same_bytes / all_zero_bytes edge cases (unaligned offsets, 16B/64B/128B boundaries)
// ---------------------------------------------------------------------------------------------
void test_simd_same_and_all_zero_bytes() {
    std::vector<uint8_t> a(512, 0);
    std::vector<uint8_t> b(512, 0);

    CHECK(ud::same_bytes_simd(a.data(), b.data(), 0));
    CHECK(ud::all_zero_bytes_simd(a.data(), 0));

    // Exhaustive lengths 1..260 across unaligned start offsets 0..7.
    const size_t boundary_lengths[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257};
    for (size_t align = 0; align < 8; ++align) {
        for (size_t len : boundary_lengths) {
            std::fill(a.begin(), a.end(), 0);
            std::fill(b.begin(), b.end(), 0);
            uint8_t* pa = a.data() + align;
            uint8_t* pb = b.data() + align;

            CHECK(ud::all_zero_bytes_simd(pa, len));
            CHECK(dg::all_zero_bytes(pa, len));
            CHECK(ud::same_bytes_simd(pa, pb, len));
            CHECK(dg::same_bytes(pa, pb, len));

            // Flip first, middle, and last byte with both bit 0 (0x01) and bit 7 (0x80).
            const size_t positions[] = {0, len / 2, len - 1};
            for (size_t pos : positions) {
                for (uint8_t mask : {uint8_t{0x01u}, uint8_t{0x80u}}) {
                    pa[pos] = mask;
                    CHECK(!ud::all_zero_bytes_simd(pa, len));
                    CHECK(!ud::same_bytes_simd(pa, pb, len));
                    pb[pos] = mask;
                    CHECK(ud::same_bytes_simd(pa, pb, len));
                    pa[pos] = 0;
                    pb[pos] = 0;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Coalesced sub-range diffing (append_dirty_spans + FlushShadowScratch + Resource::flush_shadow)
// ---------------------------------------------------------------------------------------------
void test_coalesced_subrange_diffing() {
    constexpr size_t kPage = 4096;
    std::vector<uint8_t> old_buf(kPage, 0x11);
    std::vector<uint8_t> new_buf = old_buf;
    std::vector<ud::DirtySpan> spans;

    // Unchanged buffer -> 0 spans.
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.empty());

    // Single 4-byte change inside 4 KiB page -> single 4-byte span at exact dword offset.
    new_buf[301] = 0xAA;  // dword at offset 300
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.size() == 1);
    CHECK(spans[0].offset == 300 && spans[0].length == 4);

    // Second change within 256-byte default gap threshold (at offset 368: gap = 368 - 304 = 64 <= 256) coalesces.
    spans.clear();
    new_buf[368] = 0xBB;
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.size() == 1);
    CHECK(spans[0].offset == 300 && spans[0].length == 72);

    // Third change at exact 256-byte default gap boundary (at offset 628: gap = 628 - 372 = 256 <= 256) coalesces.
    spans.clear();
    new_buf[628] = 0xCC;
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.size() == 1);
    CHECK(spans[0].offset == 300 && spans[0].length == 332);

    // Explicit 64-byte gap override still splits gaps > 64 (gap = 628 - 372 = 256 > 64).
    spans.clear();
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, 64u, &spans);
    CHECK(spans.size() == 2);
    CHECK(spans[0].offset == 300 && spans[0].length == 72);
    CHECK(spans[1].offset == 628 && spans[1].length == 4);

    // Fourth change past default 256-byte gap threshold (at offset 892: gap = 892 - 632 = 260 > 256) starts a new span.
    spans.clear();
    new_buf[892] = 0xDD;
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.size() == 2);
    CHECK(spans[0].offset == 300 && spans[0].length == 332);
    CHECK(spans[1].offset == 892 && spans[1].length == 4);

    // Null old_bytes (lazy all-zero shadow chunk) + cross-page coalescing.
    spans.clear();
    std::vector<uint8_t> page0(kPage, 0);
    std::vector<uint8_t> page1(kPage, 0);
    page0[kPage - 8] = 1;  // [4088, 4092)
    page1[12] = 2;         // [4108, 4112); gap from 4092 to 4108 is 16 <= 64 -> coalesces across page boundary!
    ud::append_dirty_spans(0, nullptr, page0.data(), kPage, 2 * kPage, ud::kDefaultGapMergeBytes, &spans);
    ud::append_dirty_spans(kPage, nullptr, page1.data(), kPage, 2 * kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.size() == 1);
    CHECK(spans[0].offset == 4088 && spans[0].length == 24);

    // Unaligned tail (length = 102, not a multiple of 4).
    spans.clear();
    std::vector<uint8_t> tail(102, 0);
    tail[101] = 0x77;
    ud::append_dirty_spans(4096, nullptr, tail.data(), tail.size(), 4096 + tail.size(), ud::kDefaultGapMergeBytes,
                           &spans);
    CHECK(spans.size() == 1);
    CHECK(spans[0].offset == 4096 + 100 && spans[0].length == 2);

    // Scratch reuse and excess capacity trimming.
    {
        ud::FlushShadowScratch& s = ud::thread_flush_shadow_scratch();
        {
            ud::FlushShadowScratchGuard g(s);
            s.copy.resize(8u << 20, 1);  // > 4 MiB cap
            s.dirty_page_indices.resize(32, 0);
        }
        CHECK(s.copy.capacity() == 0);
        CHECK(s.dirty_page_indices.empty());
        CHECK(s.dirty_page_indices.capacity() >= 32);
    }

    // End-to-end Resource::flush_shadow: single 4B write inside 16 KiB buffer uploads 4B (not 4096B).
    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        const uint64_t buf_va = com::guest_alloc(16384);
        CHECK(buf_va != 0);
        dg::GuestResourceDesc d{};
        d.Dimension = dg::ResourceDimension::Buffer;
        d.Width = 16384;
        d.Height = 1;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.SampleCount = 1;
        d.Layout = 1;
        dg::Resource::Placement place{};
        place.address = buf_va;
        auto res = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource), dg::device_ref(dev.get()), d,
                                                    std::move(place), 0u);
        CHECK(res && res->initialize());

        // Prime initial shadow (all zeros -> 0 bytes uploaded).
        {
            gpu::CommandEncoder enc;
            CHECK(res->flush_shadow(enc) == 0);
            CHECK(res->flush_shadow(enc) == 0);
        }

        // Write 4 bytes at offset 4096 + 128 -> uploads exactly 4 bytes at offset 4096 + 128.
        const uint32_t magic = 0x11223344u;
        CHECK(com::write_guest(buf_va + 4096 + 128, magic));
        {
            gpu::CommandEncoder enc;
            const uint64_t uploaded = res->flush_shadow(enc);
            CHECK(uploaded == 4);
            const auto ws = decode_write_buffers(enc.data(), enc.size(), res->id());
            CHECK(ws.size() == 1);
            CHECK(ws[0].offset == 4096 + 128 && ws[0].bytes.size() == 4);
            uint32_t got = 0;
            std::memcpy(&got, ws[0].bytes.data(), 4);
            CHECK(got == magic);
        }

        // Unchanged -> 0 bytes uploaded.
        {
            gpu::CommandEncoder enc;
            CHECK(res->flush_shadow(enc) == 0);
        }

        // Two nearby writes (gap = 28 <= 256) coalesce; distant write (gap = 460 > 256) splits.
        CHECK(com::write_guest(buf_va + 8192 + 16, uint32_t{0xAAAA0001u}));
        CHECK(com::write_guest(buf_va + 8192 + 48, uint32_t{0xAAAA0002u}));
        CHECK(com::write_guest(buf_va + 8192 + 512, uint32_t{0xAAAA0003u}));
        {
            gpu::CommandEncoder enc;
            const uint64_t uploaded = res->flush_shadow(enc);
            CHECK(uploaded == 36 + 4);
            const auto ws = decode_write_buffers(enc.data(), enc.size(), res->id());
            CHECK(ws.size() == 2);
            CHECK(ws[0].offset == 8192 + 16 && ws[0].bytes.size() == 36);
            CHECK(ws[1].offset == 8192 + 512 && ws[1].bytes.size() == 4);
        }

        com::guest_free(buf_va);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// ---------------------------------------------------------------------------------------------
// 3. Storage-home covering lookup + fresh all-zero / sparse dedup + large uniform sub-range diff
// ---------------------------------------------------------------------------------------------
void test_storage_home_dedup_and_uniform_subrange_diff() {
    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts;
        opts.sink = [&](const uint8_t* data, size_t n) { stream.insert(stream.end(), data, data + n); };
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // A. Fresh all-zero storage home emits 0 WriteBuffer bytes.
        const uint64_t zero_va = com::guest_alloc(8192);
        CHECK(zero_va != 0);
        uint32_t zero_id = 0;
        uint64_t zero_off = 0;
        const size_t before_zero = stream.size();
        CHECK(dev->relocate_storage_buffer(zero_va, 4096, &zero_id, &zero_off, false));
        dev->submit(gpu::CommandEncoder{});
        const auto zero_writes =
            decode_write_buffers(stream.data() + before_zero, stream.size() - before_zero, zero_id);
        CHECK(zero_writes.empty());

        // B. 256-byte covering lookup reuses existing storage home with 0 WriteBuffer bytes,
        //    and storage_homes_unmoved accepts covering sub-offsets.
        const uint64_t parent_va = com::guest_alloc(16384);
        CHECK(parent_va != 0);
        CHECK(com::write_guest(parent_va + 64, uint32_t{0xCAFEBABEu}));
        CHECK(com::write_guest(parent_va + 512 + 12, uint32_t{0xDEADBEEFu}));

        uint32_t parent_id = 0;
        uint64_t parent_off = 0;
        const size_t before_parent = stream.size();
        CHECK(dev->relocate_storage_buffer(parent_va, 12288, &parent_id, &parent_off, false));
        dev->submit(gpu::CommandEncoder{});
        // Fresh sparse 12 KiB home only uploaded its 2 sparse non-zero dwords (8 bytes total!), not 12288 B!
        const auto parent_writes =
            decode_write_buffers(stream.data() + before_parent, stream.size() - before_parent, parent_id);
        uint64_t parent_uploaded = 0;
        for (const auto& w : parent_writes) {
            parent_uploaded += w.bytes.size();
        }
        CHECK(parent_uploaded == 8);

        // Sub-range at +512 (256-byte aligned) hits parent home -> 0 new WriteBuffer bytes!
        uint32_t sub_id = 0;
        uint64_t sub_off = 0;
        const size_t before_sub = stream.size();
        CHECK(dev->relocate_storage_buffer(parent_va + 512, 1024, &sub_id, &sub_off, false));
        CHECK(sub_id == parent_id && sub_off == parent_off + 512);
        dev->submit(gpu::CommandEncoder{});
        CHECK(decode_write_buffers(stream.data() + before_sub, stream.size() - before_sub, parent_id).empty());

        // storage_homes_unmoved accepts both exact offset and covering sub-offset.
        const std::pair<uint32_t, uint64_t> check_homes[2] = {{parent_id, parent_off}, {sub_id, sub_off}};
        CHECK(dev->storage_homes_unmoved(check_homes, 2, ~uint64_t{0}));

        // First 4B edit inside the 12 KiB parent storage home uploads only ONE 256 B sub-block (thanks
        // to pre-populated block_hashes), not all 4 KiB or 12 KiB!
        {
            gpu::CommandEncoder prime_enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(prime_enc);
            dev->end_submission();
        }
        CHECK(com::write_guest(parent_va + 8192 + 16, uint32_t{0x55667788u}));
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            const auto ws = decode_write_buffers(enc.data(), enc.size(), parent_id);
            CHECK(ws.size() == 1);
            CHECK(ws[0].offset == parent_off + 8192 && ws[0].bytes.size() == 256);
        }

        // C. Large RelocatedUniform (> 256 B) diffs at sub-range granularity on subsequent updates.
        const uint64_t uni_va = com::guest_alloc(4096);
        CHECK(uni_va != 0);
        uint32_t uni_id = 0;
        uint64_t uni_off = 0;
        CHECK(dev->relocate_uniform(uni_va, 4096, 4096, &uni_id, &uni_off));
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
        }
        CHECK(com::write_guest(uni_va + 1024, uint32_t{0x42424242u}));
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            const auto ws = decode_write_buffers(enc.data(), enc.size(), uni_id);
            CHECK(ws.size() == 1);
            CHECK(ws[0].offset == uni_off + 1024 && ws[0].bytes.size() == 4);
        }

        com::guest_free(uni_va);
        com::guest_free(parent_va);
        com::guest_free(zero_va);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// ---------------------------------------------------------------------------------------------
// 4. Streamed Texture Residency Fixes 1, 2, 3 (partial-page read, slot-70 streamable, Slot 31 remap)
// ---------------------------------------------------------------------------------------------
void test_streamed_texture_residency_fixes() {
    constexpr uint64_t k64K = 64ull << 10;
    constexpr uint64_t k16G = 16ull << 30;
    constexpr uint32_t kType = 0x20402000u;

    // Static check on Fix 2 streamability classification.
    CHECK(sr::address_texture_is_streamable(0x105u, 8u, false));
    CHECK(sr::address_texture_is_streamable(0x100u, 4u, false));
    CHECK(!sr::address_texture_is_streamable(0x105u, 1u, false));  // single-mip cannot clamp
    CHECK(!sr::address_texture_is_streamable(0x105u, 8u, true));   // UAV textures are not streamable

    // Set up translated CPU window + phantom GPU alias window (same topology as browser Wasm64).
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

    // Build a 256x256 RGBA8 9-mip console-tiled (0x109 = SW_64KB_S) surface: in GFX10 addrlib,
    // the mip tail + lower mips occupy the leading 64 KiB slots and mip 0 occupies the trailing
    // 4 x 64 KiB slots starting at `mp0.macro_block_offset` (64 KiB-aligned).
    gfx10::TextureLayoutDesc desc{};
    desc.dxgi_format = 28u;  // DXGI_FORMAT_R8G8B8A8_UNORM
    desc.width = 256u;
    desc.height = 256u;
    desc.depth = 1u;
    desc.array_size = 1u;
    desc.mip_levels = 9u;
    desc.d3d12_layout = 0x109u;  // SW_64KB_S
    const uint64_t surf_bytes = gfx10::surface_bytes(desc);
    const gfx10::MipPlacement mp0 = gfx10::mip_placement(desc, 0u);
    const gfx10::MipPlacement mp1 = gfx10::mip_placement(desc, 1u);
    CHECK(surf_bytes >= 5u * k64K);
    CHECK(mp0.ok && mp1.ok && mp0.macro_block_offset >= k64K && (mp0.macro_block_offset % k64K) == 0u &&
          mp0.slice_bytes == 4u * k64K);
    CHECK(mp0.macro_block_offset + mp0.slice_bytes == surf_bytes);

    // Tile valid non-zero pixels for ALL mips into a reference host buffer.
    std::vector<uint8_t> full_tiled(static_cast<size_t>(surf_bytes), 0);
    for (uint32_t m = 0; m < desc.mip_levels; ++m) {
        const uint32_t mw = std::max(1u, desc.width >> m);
        const uint32_t mh = std::max(1u, desc.height >> m);
        std::vector<uint8_t> linear(size_t{mw} * mh * 4u, static_cast<uint8_t>(0x20u + m * 17u));
        CHECK(gfx10::tile_surface_subresource(desc, m, 0u, linear.data(), linear.size(), full_tiled.data(),
                                              full_tiled.size()));
    }

    const size_t total_slots = static_cast<size_t>((surf_bytes + k64K - 1u) / k64K);
    const size_t tail_slot_count = static_cast<size_t>(mp0.macro_block_offset / k64K);
    const size_t mip0_slot_count = total_slots - tail_slot_count;
    CHECK(tail_slot_count >= 1u && mip0_slot_count >= 4u);

    size_t alloc_count = total_slots;
    std::vector<uint64_t> pfn(total_slots, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &alloc_count, pfn.data()) == 1 && alloc_count == total_slots);

    const uint64_t tex_offset = 16u * k64K;
    const uint64_t tex_cpu = C + tex_offset;
    const uint64_t tex_gpu = G + tex_offset;

    // Completely unmapped texture -> has_any_readable_guest_page is false and 0 scratch allocated.
    CHECK(!sr::has_any_readable_guest_page(tex_cpu, static_cast<size_t>(surf_bytes)));
    bool alloc_called = false;
    const uint8_t* out_ptr = nullptr;
    size_t out_sz = 0;
    CHECK(!sr::read_texture_memory_best_effort(
        tex_cpu, static_cast<size_t>(surf_bytes),
        [&](size_t) -> uint8_t* {
            alloc_called = true;
            return nullptr;
        },
        &out_ptr, &out_sz));
    CHECK(!alloc_called);

    // Map ONLY the lower mip tail slots [0, tail_slot_count), leaving mip 0 slots [tail_slot_count, total_slots) UNMAPPED!
    std::vector<uint64_t> tail_slots;
    std::vector<uint64_t> tail_pfns;
    for (size_t s = 0; s < tail_slot_count; ++s) {
        tail_slots.push_back(tex_cpu + s * k64K);
        tail_pfns.push_back(pfn[s]);
    }
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(tail_slots.data(), tail_slots.size(), tail_pfns.data()) == 1);
    // Populate the mapped lower mip tail pages with the tiled lower mip data.
    for (size_t s = 0; s < tail_slot_count; ++s) {
        const size_t off = s * static_cast<size_t>(k64K);
        const size_t len = std::min<size_t>(static_cast<size_t>(k64K), full_tiled.size() - off);
        CHECK(com::write_guest(tex_cpu + off, full_tiled.data() + off, len));
    }

    // Verify Fix 1 directly via read_guest_partial_best_effort:
    // mapped lower mip tail slots match full_tiled verbatim, unmapped mip 0 slots are zero-filled.
    {
        std::vector<uint8_t> partial_buf(static_cast<size_t>(surf_bytes), 0xEE);
        sr::PartialReadResult pr{};
        CHECK(sr::read_guest_partial_best_effort(tex_cpu, partial_buf.data(), partial_buf.size(), &pr));
        CHECK(pr.any_readable && !pr.all_readable);
        CHECK(pr.readable_bytes == tail_slot_count * k64K);
        CHECK(pr.unreadable_bytes == surf_bytes - tail_slot_count * k64K);
        CHECK(ud::same_bytes_simd(partial_buf.data(), full_tiled.data(), tail_slot_count * static_cast<size_t>(k64K)));
        CHECK(ud::all_zero_bytes_simd(partial_buf.data() + tail_slot_count * k64K,
                                      static_cast<size_t>(surf_bytes - tail_slot_count * k64K)));
    }

    // Now test end-to-end with Device::ensure_address_texture + sync_bound_texture_memory + Slot 31 remap!
    com::reset_com_bridge();
    com::set_guest_memory(os::win32::get_vmem_arena());
    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        const uint32_t tex_id = dev->ensure_address_texture(tex_gpu, desc.dxgi_format, desc.width, desc.height, 1u,
                                                            desc.mip_levels, desc.d3d12_layout,
                                                            playgta6::GpuTextureDimension::Dim2D, false);
        CHECK(tex_id != 0);

        // Initial sync: mip 0 is UNMAPPED, mips 1..8 ARE resident.
        // Fix 1 preserves mips 1..8 instead of aborting; Fix 2 marks tt.streamable = true so
        // resident_mip_floor clamps to 1 (avoiding black mip 0).
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
            const auto wt = decode_write_textures(enc, tex_id);
            CHECK(wt.size() == desc.mip_levels - 1u);
            for (const auto& w : wt) {
                CHECK(w.mip >= 1u);
            }
            playgta6::gpu::bridge::TextureInfo info{};
            CHECK(dev->state_bridge().texture_info(tex_id, &info));
            CHECK(info.resident_mip_floor == 1u);
        }

        // Flush to clear window write marks so the texture is now clean & window_checked.
        {
            gpu::CommandEncoder flush_enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(flush_enc);
            dev->end_submission();
        }
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(!dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
        }

        // Now simulate streaming mip 0 in: map mip 0 slots into CPU window, clear their write marks
        // to prove Queue Slot 31 (apply_gpu_page_mappings) itself marks them dirty (Fix 3!), and
        // write mip 0 bytes directly to the host backing (bypassing com::write_guest marks).
        std::vector<uint64_t> mip0_slot_vas;
        std::vector<uint64_t> mip0_pfns;
        for (size_t s = tail_slot_count; s < total_slots; ++s) {
            mip0_slot_vas.push_back(tex_cpu + s * k64K);
            mip0_pfns.push_back(pfn[s]);
        }
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(mip0_slot_vas.data(), mip0_slot_vas.size(), mip0_pfns.data()) == 1);
        for (size_t s = tail_slot_count; s < total_slots; ++s) {
            void* host_slot = gw::slot_host(tex_cpu + s * k64K);
            CHECK(host_slot != nullptr);
            if (host_slot != nullptr) {
                std::memcpy(host_slot, full_tiled.data() + s * k64K, static_cast<size_t>(k64K));
            }
        }
        // Drain marks from XMemMapPhysicalPagesScatter so ONLY Slot 31 can mark mip 0 dirty.
        std::vector<uint64_t> drained;
        CHECK(gw::take_written(tex_cpu, static_cast<size_t>(surf_bytes), &drained));
        CHECK(!gw::write_marked(tex_cpu + tail_slot_count * k64K));

        // Queue Slot 31 GPU page remap over mip 0's GPU VA range -> Fix 3 marks CPU slots written!
        const uint64_t gen_before = xw::gpu_mapping_generation();
        xw::PageMappingRange range{};
        range.gpu_va = tex_gpu + tail_slot_count * k64K;
        range.entries.push_back(
            xw::PageMappingEntry{xw::kMapConsecutive, 0u, static_cast<uint32_t>(mip0_slot_count)});
        const xw::PageMappingResult map_res = xw::apply_gpu_page_mappings(std::span(&range, 1), 0u, 1024u);
        CHECK(map_res.mapped_pages == mip0_slot_count);
        CHECK(xw::gpu_mapping_generation() == gen_before + 1u);
        for (size_t s = tail_slot_count; s < total_slots; ++s) {
            CHECK(gw::write_marked(tex_cpu + s * k64K));
        }

        // Next sync_bound_texture_memory immediately detects mip 0 via Slot 31's mark, uploads mip 0,
        // and drops resident_mip_floor to 0 (100% lossless full resolution!).
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            CHECK(dev->sync_bound_texture_memory(tex_id, enc));
            dev->end_submission();
            const auto wt = decode_write_textures(enc, tex_id);
            CHECK(wt.size() == 1u && wt[0].mip == 0u && wt[0].width == 256u && wt[0].height == 256u);
            playgta6::gpu::bridge::TextureInfo info{};
            CHECK(dev->state_bridge().texture_info(tex_id, &info));
            CHECK(info.resident_mip_floor == 0u);
        }
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
    sc::xmem_reset_for_testing();
    gw::reset_for_testing();
    xw::set_policy(xw::PlacementPolicy::Arena);
    os::set_write_tracking(true);
}

// Native-arena partial-page read test (non-windowed host arena with uncommitted leading pages).
void test_native_arena_partial_best_effort_read() {
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    constexpr size_t kTotal = 128u << 10;
    constexpr size_t kCommitOff = 64u << 10;
    // Reserve 128 KiB, commit ONLY the second 64 KiB (leaving leading 64 KiB uncommitted/unreadable).
    const uint64_t base = arena.virtual_alloc(0, kTotal, os::kMemReserve, os::PageProtect::NoAccess);
    CHECK(base != 0);
    CHECK(arena.virtual_alloc(base + kCommitOff, kTotal - kCommitOff, os::kMemCommit, os::PageProtect::ReadWrite) ==
          base + kCommitOff);

    std::vector<uint8_t> tail_data(kTotal - kCommitOff, 0x5Au);
    CHECK(com::write_guest(base + kCommitOff, tail_data.data(), tail_data.size()));

    CHECK(sr::has_any_readable_guest_page(base, kTotal));
    std::vector<uint8_t> out(kTotal, 0xCC);
    sr::PartialReadResult pr{};
    CHECK(sr::read_guest_partial_best_effort(base, out.data(), out.size(), &pr));
    CHECK(pr.any_readable && !pr.all_readable);
    CHECK(pr.unreadable_bytes == kCommitOff);
    CHECK(pr.readable_bytes == kTotal - kCommitOff);
    CHECK(ud::all_zero_bytes_simd(out.data(), kCommitOff));
    CHECK(ud::same_bytes_simd(out.data() + kCommitOff, tail_data.data(), tail_data.size()));

    arena.virtual_free(base, 0, os::kMemRelease);
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// ---------------------------------------------------------------------------------------------
// 5. RelocatedUniform home-order sorting + contiguous WriteBuffer coalescing (#2419)
// ---------------------------------------------------------------------------------------------
void test_relocated_uniform_contiguous_coalescing() {
    for (const bool tracked : {true, false}) {
        os::set_write_tracking(tracked);
        gw::reset_for_testing();
        os::VirtualMemoryArena arena;
        com::reset_com_bridge();
        com::set_guest_memory(&arena);
        {
            dg::DeviceOptions opts;
            opts.sink = [](const uint8_t*, size_t) {};
            auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
            dev->initialize_guest_payload();

            // Allocate a backing region and place 3 x 256 B uniform ranges at intentionally
            // out-of-order guest VAs so (buffer_id, offset) order differs from VA order.
            const uint64_t base_va = com::guest_alloc(16384);
            CHECK(base_va != 0);
            const uint64_t va0 = base_va + 8192;  // highest VA -> home offset 0
            const uint64_t va1 = base_va + 0;     // lowest VA  -> home offset 256
            const uint64_t va2 = base_va + 4096;  // middle VA  -> home offset 512

            std::vector<uint8_t> d0(256, 0x11u);
            std::vector<uint8_t> d1(256, 0x22u);
            std::vector<uint8_t> d2(256, 0x33u);
            CHECK(com::write_guest(va0, d0.data(), d0.size()));
            CHECK(com::write_guest(va1, d1.data(), d1.size()));
            CHECK(com::write_guest(va2, d2.data(), d2.size()));

            uint32_t id0 = 0, id1 = 0, id2 = 0;
            uint64_t off0 = 0, off1 = 0, off2 = 0;
            CHECK(dev->relocate_uniform(va0, 256, 256, &id0, &off0));
            CHECK(dev->relocate_uniform(va1, 256, 256, &id1, &off1));
            CHECK(dev->relocate_uniform(va2, 256, 256, &id2, &off2));
            CHECK(id0 == id1 && id1 == id2);
            CHECK(off0 == 0 && off1 == 256 && off2 == 512);

            // Initial flush: all 3 out-of-VA-order contiguous slots coalesce into 1 x 768 B WriteBuffer.
            {
                gpu::CommandEncoder enc;
                dev->begin_submission();
                dev->flush_cpu_buffers(enc);
                dev->end_submission();
                const auto ws = decode_write_buffers(enc.data(), enc.size(), id0);
                CHECK(ws.size() == 1);
                if (ws.size() == 1) {
                    CHECK(ws[0].offset == 0 && ws[0].bytes.size() == 768);
                    CHECK(std::memcmp(ws[0].bytes.data() + 0, d0.data(), 256) == 0);
                    CHECK(std::memcmp(ws[0].bytes.data() + 256, d1.data(), 256) == 0);
                    CHECK(std::memcmp(ws[0].bytes.data() + 512, d2.data(), 256) == 0);
                }
            }

            // Steady-state update to all 3 slots: still coalesces into 1 x 768 B WriteBuffer.
            std::fill(d0.begin(), d0.end(), uint8_t{0x44u});
            std::fill(d1.begin(), d1.end(), uint8_t{0x55u});
            std::fill(d2.begin(), d2.end(), uint8_t{0x66u});
            CHECK(com::write_guest(va0, d0.data(), d0.size()));
            CHECK(com::write_guest(va1, d1.data(), d1.size()));
            CHECK(com::write_guest(va2, d2.data(), d2.size()));
            {
                gpu::CommandEncoder enc;
                dev->begin_submission();
                dev->flush_cpu_buffers(enc);
                dev->end_submission();
                const auto ws = decode_write_buffers(enc.data(), enc.size(), id0);
                CHECK(ws.size() == 1);
                if (ws.size() == 1) {
                    CHECK(ws[0].offset == 0 && ws[0].bytes.size() == 768);
                    CHECK(std::memcmp(ws[0].bytes.data() + 0, d0.data(), 256) == 0);
                    CHECK(std::memcmp(ws[0].bytes.data() + 256, d1.data(), 256) == 0);
                    CHECK(std::memcmp(ws[0].bytes.data() + 512, d2.data(), 256) == 0);
                }
            }

            // Disjoint update (slot 0 and slot 2 only, slot 1 clean): 2 x 256 B packets (zero extra bytes).
            d0[12] = 0xAAu;
            d2[200] = 0xBBu;
            CHECK(com::write_guest(va0, d0.data(), d0.size()));
            CHECK(com::write_guest(va2, d2.data(), d2.size()));
            {
                gpu::CommandEncoder enc;
                dev->begin_submission();
                dev->flush_cpu_buffers(enc);
                dev->end_submission();
                const auto ws = decode_write_buffers(enc.data(), enc.size(), id0);
                CHECK(ws.size() == 2);
                if (ws.size() == 2) {
                    CHECK(ws[0].offset == 0 && ws[0].bytes.size() == 256);
                    CHECK(ws[1].offset == 512 && ws[1].bytes.size() == 256);
                    CHECK(std::memcmp(ws[0].bytes.data(), d0.data(), 256) == 0);
                    CHECK(std::memcmp(ws[1].bytes.data(), d2.data(), 256) == 0);
                }
            }

            // Large (>256 B) uniform tail diff + immediately following 256 B uniform coalesce into 1 packet.
            const uint64_t va3 = base_va + 12288;  // 512 B -> home offset 768
            const uint64_t va4 = base_va + 1024;   // 256 B -> home offset 1280
            std::vector<uint8_t> d3(512, 0x77u);
            std::vector<uint8_t> d4(256, 0x88u);
            CHECK(com::write_guest(va3, d3.data(), d3.size()));
            CHECK(com::write_guest(va4, d4.data(), d4.size()));
            uint32_t id3 = 0, id4 = 0;
            uint64_t off3 = 0, off4 = 0;
            CHECK(dev->relocate_uniform(va3, 512, 512, &id3, &off3));
            CHECK(dev->relocate_uniform(va4, 256, 256, &id4, &off4));
            CHECK(id3 == id0 && id4 == id0 && off3 == 768 && off4 == 1280);
            {
                gpu::CommandEncoder prime;
                dev->begin_submission();
                dev->flush_cpu_buffers(prime);
                dev->end_submission();
            }
            const uint32_t tail_word = 0xDEADC0DEu;
            std::memcpy(d3.data() + 508, &tail_word, sizeof(tail_word));
            std::fill(d4.begin(), d4.end(), uint8_t{0x99u});
            CHECK(com::write_guest(va3 + 508, tail_word));
            CHECK(com::write_guest(va4, d4.data(), d4.size()));
            {
                gpu::CommandEncoder enc;
                dev->begin_submission();
                dev->flush_cpu_buffers(enc);
                dev->end_submission();
                const auto ws = decode_write_buffers(enc.data(), enc.size(), id0);
                CHECK(ws.size() == 1);
                if (ws.size() == 1) {
                    CHECK(ws[0].offset == 1276 && ws[0].bytes.size() == 260);
                    CHECK(std::memcmp(ws[0].bytes.data(), &tail_word, 4) == 0);
                    CHECK(std::memcmp(ws[0].bytes.data() + 4, d4.data(), 256) == 0);
                }
            }

            com::guest_free(base_va);
        }
        com::reset_com_bridge();
        com::set_guest_memory(nullptr);
    }
    os::set_write_tracking(true);
}

void test_window_indexed_storage_dirty_slot_flush() {
    os::set_write_tracking(false);
    gw::reset_for_testing();
    gw::set_enabled(true);
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);

    constexpr size_t kSlot = static_cast<size_t>(gw::kSlotBytes);  // 64 KiB
    constexpr size_t kNumSlots = 4;
    constexpr size_t kTotalBytes = kNumSlots * kSlot;
    // Allocate backing slots from a 64 KiB-aligned buffer inside a vector.
    std::vector<uint8_t> backing(kTotalBytes + kSlot, 0x22u);
    uintptr_t raw_addr = reinterpret_cast<uintptr_t>(backing.data());
    uint8_t* aligned = reinterpret_cast<uint8_t*>((raw_addr + kSlot - 1u) & ~(kSlot - 1u));
    const uint64_t win_va = gw::kWindowBase + 0x100000ull;
    for (size_t s = 0; s < kNumSlots; ++s) {
        CHECK(gw::map_slot(win_va + s * kSlot, aligned + s * kSlot));
    }

    // Also map 1 slot for a small (<= 256 B) storage home.
    std::vector<uint8_t> small_backing(2 * kSlot, 0x33u);
    uint8_t* small_aligned = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(small_backing.data()) + kSlot - 1u) & ~(kSlot - 1u));
    const uint64_t small_va = gw::kWindowBase + 0x200000ull;
    CHECK(gw::map_slot(small_va, small_aligned));

    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        uint32_t big_id = 0, small_id = 0;
        uint64_t big_off = 0, small_off = 0;
        CHECK(dev->relocate_storage_buffer(win_va, kTotalBytes, &big_id, &big_off, true));
        CHECK(dev->relocate_storage_buffer(small_va, 128, &small_id, &small_off, false));

        // Prime flush: nothing changed since relocation -> 0 bytes uploaded, both indexed.
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            CHECK(decode_write_buffers(enc.data(), enc.size(), big_id).empty());
            CHECK(decode_write_buffers(enc.data(), enc.size(), small_id).empty());
        }

        // Mark slot 2 dirty WITHOUT changing bytes -> hashes only slot 2, uploads 0 bytes.
        gw::mark_written(win_va + 2 * kSlot, 64);
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            CHECK(decode_write_buffers(enc.data(), enc.size(), big_id).empty());
        }

        // Modify 1 byte in slot 2 at offset 2*64K + 512 + 7 and mark slot 2 -> uploads exactly 256 B.
        aligned[2 * kSlot + 512 + 7] = 0xEEu;
        gw::mark_written(win_va + 2 * kSlot + 512, 16);
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            const auto ws = decode_write_buffers(enc.data(), enc.size(), big_id);
            CHECK(ws.size() == 1);
            if (ws.size() == 1) {
                CHECK(ws[0].offset == big_off + 2 * kSlot + 512);
                CHECK(ws[0].bytes.size() == 256);
                CHECK(ws[0].bytes[7] == 0xEEu);
            }
        }

        // Clean-slot skip verification: touch slot 0 WITHOUT marking it, and edit+mark slot 3.
        // Only slot 3's 256 B block is uploaded (slot 0 is not re-hashed).
        aligned[64] = 0xAAu;
        aligned[3 * kSlot + 1024 + 3] = 0xDDu;
        gw::mark_written(win_va + 3 * kSlot + 1024, 16);
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            const auto ws = decode_write_buffers(enc.data(), enc.size(), big_id);
            CHECK(ws.size() == 1);
            if (ws.size() == 1) {
                CHECK(ws[0].offset == big_off + 3 * kSlot + 1024);
                CHECK(ws[0].bytes.size() == 256);
                CHECK(ws[0].bytes[3] == 0xDDu);
            }
        }

        // Small (<= 256 B) storage home update works with single-pass root hash.
        small_aligned[100] = 0x7Fu;
        gw::mark_written(small_va, 128);
        {
            gpu::CommandEncoder enc;
            dev->begin_submission();
            dev->flush_cpu_buffers(enc);
            dev->end_submission();
            const auto ws = decode_write_buffers(enc.data(), enc.size(), small_id);
            CHECK(ws.size() == 1);
            if (ws.size() == 1) {
                CHECK(ws[0].offset == small_off);
                CHECK(ws[0].bytes.size() == 128);
                CHECK(ws[0].bytes[100] == 0x7Fu);
            }
        }
    }

    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
    gw::reset_for_testing();
    os::set_write_tracking(true);
}

}  // namespace

int main() {
    test_simd_same_and_all_zero_bytes();
    test_coalesced_subrange_diffing();
    test_storage_home_dedup_and_uniform_subrange_diff();
    test_streamed_texture_residency_fixes();
    test_native_arena_partial_best_effort_read();
    test_relocated_uniform_contiguous_coalescing();
    test_window_indexed_storage_dirty_slot_flush();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_upload_diff_and_streamed_residency: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_upload_diff_and_streamed_residency: all tests passed\n");
    return 0;
}

// Changed-block uploads of relocated storage ranges (#2419, gpu/storage_block_diff.h): replaying the
// encoded WriteBuffers onto a model of the home always yields the guest bytes, while only changed
// blocks are sent.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/storage_block_diff.h"
#include "gpu/upload_diff_helpers.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6;
using namespace playgta6::gpu;
namespace sbd = playgta6::gpu::storage_block_diff;
namespace ud = playgta6::gpu::upload_diff;

constexpr uint32_t kHomeId = 9;
constexpr uint64_t kHomeOffset = 512;

struct Replay {
    size_t packets = 0;
    size_t max_packet_data = 0;
    bool aligned = true;
};

// Applies the WriteBuffers in `enc` to `home` (the whole home buffer).
Replay replay_into(const CommandEncoder& enc, std::vector<uint8_t>& home) {
    Replay r;
    size_t at = 0;
    while (at + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + at, sizeof(h));
        const uint8_t* payload = enc.data() + at + sizeof(h);
        if (h.opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer)) {
            GpuWriteBufferPayload wb{};
            std::memcpy(&wb, payload, sizeof(wb));
            CHECK(wb.id == kHomeId);
            r.aligned = r.aligned && wb.dst_offset % 4 == 0 && wb.data_len % 4 == 0;
            if (wb.dst_offset + wb.data_len <= home.size()) {
                std::memcpy(home.data() + wb.dst_offset, payload + sizeof(wb), wb.data_len);
            } else {
                CHECK(false);
            }
            ++r.packets;
            r.max_packet_data = std::max<size_t>(r.max_packet_data, wb.data_len);
        }
        at += sizeof(h) + h.payload_bytes;
    }
    return r;
}

bool home_holds(const std::vector<uint8_t>& home, const std::vector<uint8_t>& guest) {
    return std::memcmp(home.data() + kHomeOffset, guest.data(), guest.size()) == 0;
}

void test_first_upload_writes_everything_split_at_packet_cap() {
    std::vector<uint8_t> guest(5 * sbd::kBlockBytes + 6);
    for (size_t i = 0; i < guest.size(); ++i) {
        guest[i] = static_cast<uint8_t>(i * 7 + 1);
    }
    std::vector<uint8_t> home(kHomeOffset + guest.size() + 64, 0xEE);
    std::vector<uint64_t> cur;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    CHECK(cur.size() == 6);
    CommandEncoder enc;
    const uint64_t written = sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, cur,
                                                 2 * sbd::kBlockBytes);
    const Replay r = replay_into(enc, home);
    CHECK(home_holds(home, guest));
    CHECK(written == guest.size() + 2);  // the 6-byte tail block goes out padded to 8
    CHECK(r.aligned);
    CHECK(r.max_packet_data <= 2 * sbd::kBlockBytes);
    // The padding is zeros, and nothing past it is touched.
    CHECK(home[kHomeOffset + guest.size()] == 0 && home[kHomeOffset + guest.size() + 1] == 0);
    CHECK(home[kHomeOffset + guest.size() + 2] == 0xEE);
}

void test_only_changed_blocks_are_sent() {
    std::vector<uint8_t> guest(8 * sbd::kBlockBytes, 3);
    std::vector<uint8_t> home(kHomeOffset + guest.size(), 0);
    std::vector<uint64_t> prev;
    sbd::hash_blocks(guest.data(), guest.size(), &prev);
    {
        CommandEncoder enc;
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, prev, 1u << 20);
        replay_into(enc, home);
    }
    // Change one byte in block 1, two adjacent blocks 4-5 and the last byte of block 7.
    guest[1 * sbd::kBlockBytes + 17] = 99;
    guest[4 * sbd::kBlockBytes + (sbd::kBlockBytes - 1)] = 98;
    guest[5 * sbd::kBlockBytes] = 97;
    guest[guest.size() - 1] = 96;
    std::vector<uint64_t> cur;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    CommandEncoder enc;
    const uint64_t written =
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
    const Replay r = replay_into(enc, home);
    CHECK(home_holds(home, guest));
    CHECK(written == 4 * sbd::kBlockBytes);
    CHECK(r.packets == 3);  // block 1, blocks 4-5 joined, block 7
    // Unchanged again: nothing.
    CommandEncoder none;
    CHECK(sbd::encode_changed(none, kHomeId, kHomeOffset, guest.data(), guest.size(), cur, cur, 1u << 20) == 0);
    CHECK(none.empty());
}

void test_changed_partial_tail_block() {
    std::vector<uint8_t> guest(sbd::kBlockBytes + 3, 1);
    std::vector<uint8_t> home(kHomeOffset + guest.size() + 8, 0);
    std::vector<uint64_t> prev;
    sbd::hash_blocks(guest.data(), guest.size(), &prev);
    {
        CommandEncoder enc;
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, prev, 1u << 20);
        replay_into(enc, home);
    }
    guest[sbd::kBlockBytes + 2] = 5;
    std::vector<uint64_t> cur;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    CommandEncoder enc;
    const uint64_t written =
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
    const Replay r = replay_into(enc, home);
    CHECK(home_holds(home, guest));
    CHECK(written == 4);
    CHECK(r.packets == 1);
    CHECK(r.aligned);
}

void test_block_count_mismatch_rewrites_all() {
    std::vector<uint8_t> guest(3 * sbd::kBlockBytes, 2);
    std::vector<uint64_t> cur;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    const std::vector<uint64_t> stale(2, 0);
    CommandEncoder enc;
    CHECK(sbd::encode_changed(enc, kHomeId, 0, guest.data(), guest.size(), stale, cur, 1u << 20) == guest.size());
}

void test_small_edit_in_4k_page_emits_256b() {
    static_assert(sbd::kBlockBytes == 256);
    static_assert(sbd::kCoarsePageBytes == 4096);
    static_assert(sbd::kBlocksPerCoarsePage == 16);

    std::vector<uint8_t> guest(2 * sbd::kCoarsePageBytes, 0x22);
    std::vector<uint8_t> home(kHomeOffset + guest.size(), 0);
    std::vector<uint64_t> prev;
    sbd::hash_blocks(guest.data(), guest.size(), &prev);
    CHECK(prev.size() == 2 * sbd::kBlocksPerCoarsePage);
    {
        CommandEncoder enc;
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, prev, 1u << 20);
        replay_into(enc, home);
        CHECK(home_holds(home, guest));
    }

    // 1-byte edit inside page 0 emits exactly 256 B (not 4,096 B).
    guest[512 + 3] = 0xAB;
    std::vector<uint64_t> cur;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    {
        CommandEncoder enc;
        const uint64_t written =
            sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(written == 256);
        CHECK(r.packets == 1);
        CHECK(r.max_packet_data == 256);
        CHECK(r.aligned);
    }

    // 16-byte struct edit inside page 1 emits exactly 256 B (16x reduction vs 4 KiB).
    prev.swap(cur);
    std::memset(guest.data() + sbd::kCoarsePageBytes + 768 + 16, 0x5E, 16);
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    {
        CommandEncoder enc;
        const uint64_t written =
            sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(written == 256);
        CHECK(r.packets == 1);
        CHECK(r.max_packet_data == 256);
    }
}

void test_contiguous_4k_and_cross_page_coalescing() {
    std::vector<uint8_t> guest(3 * sbd::kCoarsePageBytes, 0x10);
    std::vector<uint8_t> home(kHomeOffset + guest.size(), 0);
    std::vector<uint64_t> prev;
    sbd::hash_blocks(guest.data(), guest.size(), &prev);
    {
        CommandEncoder enc;
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, prev, 1u << 20);
        replay_into(enc, home);
    }

    // Edit every 256 B sub-block in page 0 -> 1 single coalesced 4 KiB WriteBuffer (NOT 16 packets).
    for (size_t i = 0; i < sbd::kCoarsePageBytes; ++i) {
        guest[i] = static_cast<uint8_t>(0x80u ^ (i & 0xFFu));
    }
    std::vector<uint64_t> cur;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    {
        CommandEncoder enc;
        const uint64_t written =
            sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(written == sbd::kCoarsePageBytes);
        CHECK(r.packets == 1);
        CHECK(r.max_packet_data == sbd::kCoarsePageBytes);
    }

    // Cross-4 KiB-page boundary edit: last sub-block of page 0 + first sub-block of page 1 -> 1 x 512 B packet.
    prev.swap(cur);
    guest[sbd::kCoarsePageBytes - 1] ^= 0xFFu;
    guest[sbd::kCoarsePageBytes] ^= 0xFFu;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    {
        CommandEncoder enc;
        const uint64_t written =
            sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(written == 512);
        CHECK(r.packets == 1);
        CHECK(r.max_packet_data == 512);
    }

    // Dirty last sub-block of page 1 followed by completely clean page 2 -> flushes 256 B and skips page 2.
    prev.swap(cur);
    guest[2 * sbd::kCoarsePageBytes - 4] ^= 0x55u;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    {
        CommandEncoder enc;
        const uint64_t written =
            sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(written == 256);
        CHECK(r.packets == 1);
        CHECK(r.max_packet_data == 256);
    }
}

void test_two_disjoint_edits_in_4k_emit_two_256b_spans() {
    std::vector<uint8_t> guest(sbd::kCoarsePageBytes, 0x33);
    std::vector<uint8_t> home(kHomeOffset + guest.size(), 0);
    std::vector<uint64_t> prev;
    sbd::hash_blocks(guest.data(), guest.size(), &prev);
    {
        CommandEncoder enc;
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, prev, 1u << 20);
        replay_into(enc, home);
    }

    // Two edits separated by > 256 B (block 1 and block 10) emit 2 minimal 256 B spans (512 B total).
    guest[1 * sbd::kBlockBytes + 4] = 0xF1;
    guest[10 * sbd::kBlockBytes + 200] = 0xF2;
    std::vector<uint64_t> cur;
    sbd::hash_blocks(guest.data(), guest.size(), &cur);
    CommandEncoder enc;
    const uint64_t written =
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
    const Replay r = replay_into(enc, home);
    CHECK(home_holds(home, guest));
    CHECK(written == 512);
    CHECK(r.packets == 2);
    CHECK(r.max_packet_data == 256);
}

void test_small_unaligned_and_unchanged_fast_path() {
    // Empty range.
    {
        std::vector<uint64_t> hashes = {1, 2, 3};
        sbd::hash_blocks(nullptr, 0, &hashes);
        CHECK(hashes.empty());
        CommandEncoder enc;
        CHECK(sbd::encode_changed(enc, kHomeId, kHomeOffset, nullptr, 0, hashes, hashes, 1u << 20) == 0);
        CHECK(enc.empty());
    }

    // Buffer smaller than one 256 B block with unaligned length (102 B).
    {
        std::vector<uint8_t> guest(102, 0x44);
        std::vector<uint8_t> home(kHomeOffset + guest.size() + 8, 0xCC);
        std::vector<uint64_t> prev;
        sbd::hash_blocks(guest.data(), guest.size(), &prev);
        CHECK(prev.size() == 1);
        {
            CommandEncoder enc;
            const uint64_t w = sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, prev,
                                                   1u << 20);
            const Replay r = replay_into(enc, home);
            CHECK(home_holds(home, guest));
            CHECK(w == 104);
            CHECK(r.aligned);
        }
        guest[101] = 0x99;
        std::vector<uint64_t> cur;
        sbd::hash_blocks(guest.data(), guest.size(), &cur);
        CommandEncoder enc;
        const uint64_t w =
            sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), prev, cur, 1u << 20);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(w == 104);
        CHECK(r.aligned);
    }

    // Multi-page (32 KiB = 8 coarse pages) unchanged fast path emits 0 writes.
    {
        std::vector<uint8_t> guest(8 * sbd::kCoarsePageBytes, 0x7A);
        std::vector<uint64_t> hashes;
        sbd::hash_blocks(guest.data(), guest.size(), &hashes);
        CHECK(hashes.size() == 8 * sbd::kBlocksPerCoarsePage);
        CommandEncoder enc;
        CHECK(sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), hashes, hashes, 1u << 20) ==
              0);
        CHECK(enc.empty());
    }
}

void test_unaligned_tail_coalesces_with_final_body_chunk() {
    // 102-byte range: body (100 B) + padded 4 B tail coalesce into 1 single 104 B WriteBuffer packet.
    {
        std::vector<uint8_t> guest(102);
        for (size_t i = 0; i < guest.size(); ++i) {
            guest[i] = static_cast<uint8_t>(0x30u + i);
        }
        std::vector<uint8_t> home(kHomeOffset + guest.size() + 8, 0xEE);
        std::vector<uint64_t> cur;
        sbd::hash_blocks(guest.data(), guest.size(), &cur);
        CommandEncoder enc;
        const uint64_t w = sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, cur, 1u << 20);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(w == 104);
        CHECK(r.packets == 1);
        CHECK(r.max_packet_data == 104);
        CHECK(r.aligned);
        CHECK(home[kHomeOffset + 102] == 0 && home[kHomeOffset + 103] == 0);
        CHECK(home[kHomeOffset + 104] == 0xEE);
    }

    // Exact packet-cap boundary (512 + 2 = 514 B with max_packet_bytes = 512): must split into 512 B + 4 B.
    {
        std::vector<uint8_t> guest(514, 0x5Au);
        guest[513] = 0xA5u;
        std::vector<uint8_t> home(kHomeOffset + guest.size() + 8, 0xCC);
        std::vector<uint64_t> cur;
        sbd::hash_blocks(guest.data(), guest.size(), &cur);
        CommandEncoder enc;
        const uint64_t w = sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), guest.size(), {}, cur, 512);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(w == 516);
        CHECK(r.packets == 2);
        CHECK(r.max_packet_data == 512);
        CHECK(r.aligned);
    }

    // Separate encode_changed calls on adjacent home offsets must keep independent packet boundaries
    // (so deferred StorageHashJob Nop-patching can drop one job without corrupting the previous packet).
    {
        std::vector<uint8_t> a(102, 0x11u);
        std::vector<uint8_t> b(104, 0x22u);
        std::vector<uint64_t> ha, hb;
        sbd::hash_blocks(a.data(), a.size(), &ha);
        sbd::hash_blocks(b.data(), b.size(), &hb);
        CommandEncoder enc;
        sbd::encode_changed(enc, kHomeId, kHomeOffset, a.data(), a.size(), {}, ha, 1u << 20);
        const size_t split_at = enc.size();
        sbd::encode_changed(enc, kHomeId, kHomeOffset + 104, b.data(), b.size(), {}, hb, 1u << 20);
        std::vector<uint8_t> home(kHomeOffset + 256, 0xEE);
        const Replay r = replay_into(enc, home);
        CHECK(r.packets == 2);
        CHECK(split_at > 0 && split_at < enc.size());
        CHECK(std::memcmp(home.data() + kHomeOffset, a.data(), a.size()) == 0);
        CHECK(std::memcmp(home.data() + kHomeOffset + 104, b.data(), b.size()) == 0);
    }
}

void test_upload_diff_default_256b_gap_merge() {
    static_assert(ud::kDefaultGapMergeBytes == 256);
    constexpr size_t kPage = 4096;
    std::vector<uint8_t> old_buf(kPage, 0);
    std::vector<uint8_t> new_buf(kPage, 0);
    std::vector<ud::DirtySpan> spans;

    // Two dwords separated by exactly 256 B ([64, 68) and [324, 328), gap = 256) merge under default.
    new_buf[64] = 1;
    new_buf[324] = 2;
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.size() == 1);
    CHECK(spans[0].offset == 64 && spans[0].length == 264);

    // Explicit 64-byte override still splits a 256 B gap.
    spans.clear();
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, 64u, &spans);
    CHECK(spans.size() == 2);
    CHECK(spans[0].offset == 64 && spans[0].length == 4);
    CHECK(spans[1].offset == 324 && spans[1].length == 4);

    // A third dword separated by 260 B ([588, 592), gap = 588 - 328 = 260 > 256) splits under default.
    spans.clear();
    new_buf[588] = 3;
    ud::append_dirty_spans(0, old_buf.data(), new_buf.data(), kPage, kPage, ud::kDefaultGapMergeBytes, &spans);
    CHECK(spans.size() == 2);
    CHECK(spans[0].offset == 64 && spans[0].length == 264);
    CHECK(spans[1].offset == 588 && spans[1].length == 4);
}

void test_hash_blocks_and_root_parity_and_single_byte_edits() {
    // Empty range.
    {
        std::vector<uint64_t> blocks = {42};
        const uint64_t r = sbd::hash_blocks_and_root(nullptr, 0, &blocks);
        CHECK(r == 0);
        CHECK(blocks.empty());
    }

    // Small range (<= kBlockBytes): leaves out_blocks empty (zero alloc) and uses content_hash_simd directly.
    for (size_t sz : {size_t{1}, size_t{63}, size_t{128}, size_t{256}}) {
        std::vector<uint8_t> data(sz);
        for (size_t i = 0; i < sz; ++i) {
            data[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        }
        std::vector<uint64_t> blocks = {999};
        const uint64_t init_hash = sbd::hash_blocks_and_root(data.data(), sz, &blocks);
        CHECK(blocks.empty());
        CHECK(init_hash == ud::content_hash_simd(data.data(), sz));

        // Unchanged check returns changed == false.
        const sbd::HashResult same =
            sbd::hash_blocks_and_root(data.data(), sz, &blocks, init_hash, true, nullptr, &blocks);
        CHECK(!same.changed);
        CHECK(same.root_hash == init_hash);
        CHECK(blocks.empty());

        // Single-byte flip returns changed == true and updates hash.
        data[sz - 1] ^= 0x80u;
        const sbd::HashResult diff =
            sbd::hash_blocks_and_root(data.data(), sz, &blocks, init_hash, true, nullptr, &blocks);
        CHECK(diff.changed);
        CHECK(diff.root_hash == ud::content_hash_simd(data.data(), sz));
        CHECK(diff.root_hash != init_hash);
        CHECK(blocks.empty());
    }

    // Multi-block range (> kBlockBytes, including partial tail): bit-identical to hash_blocks + root hash.
    const size_t sz = 11 * sbd::kBlockBytes + 37;
    std::vector<uint8_t> data(sz);
    for (size_t i = 0; i < sz; ++i) {
        data[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
    }
    std::vector<uint64_t> ref_blocks;
    sbd::hash_blocks(data.data(), sz, &ref_blocks);
    const uint64_t ref_root = ud::content_hash_simd(ref_blocks.data(), ref_blocks.size() * sizeof(uint64_t));

    std::vector<uint64_t> prev_blocks;
    const uint64_t init_root = sbd::hash_blocks_and_root(data.data(), sz, &prev_blocks);
    CHECK(init_root == ref_root);
    CHECK(prev_blocks == ref_blocks);

    // Unchanged full pass: changed == false, zero allocation on out_blocks.
    {
        std::vector<uint64_t> out_blocks;
        const sbd::HashResult same =
            sbd::hash_blocks_and_root(data.data(), sz, &prev_blocks, init_root, true, nullptr, &out_blocks);
        CHECK(!same.changed);
        CHECK(same.root_hash == init_root);
        CHECK(out_blocks.empty());
        CHECK(out_blocks.capacity() == 0);
    }

    // Flip 1 byte in every single block (first, middle, partial tail) and verify exact detection + parity.
    for (size_t b = 0; b < ref_blocks.size(); ++b) {
        const size_t pos = std::min(sz - 1, b * sbd::kBlockBytes + (b * 19u) % 256u);
        data[pos] ^= 0x5Au;
        std::vector<uint64_t> out_blocks;
        const sbd::HashResult res =
            sbd::hash_blocks_and_root(data.data(), sz, &prev_blocks, init_root, true, nullptr, &out_blocks);
        std::vector<uint64_t> expected_blocks;
        sbd::hash_blocks(data.data(), sz, &expected_blocks);
        const uint64_t expected_root =
            ud::content_hash_simd(expected_blocks.data(), expected_blocks.size() * sizeof(uint64_t));
        CHECK(res.changed);
        CHECK(res.root_hash == expected_root);
        CHECK(res.root_hash != init_root);
        CHECK(out_blocks == expected_blocks);
        data[pos] ^= 0x5Au;
    }
}

void test_hash_blocks_and_root_dirty_slot_filter() {
    constexpr uint64_t kSlotBytes = 64ull << 10;
    constexpr uint64_t kBaseVa = 0x4'0010'0080ull;  // Unaligned (+128 B): block 255 straddles slot 0 / slot 1!
    constexpr size_t kSize = 4 * static_cast<size_t>(kSlotBytes);  // 256 KiB (4 slots + partial 5th slot)

    std::vector<uint8_t> guest(kSize);
    for (size_t i = 0; i < kSize; ++i) {
        guest[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
    }
    std::vector<uint8_t> home(kHomeOffset + kSize, 0xCC);
    std::vector<uint64_t> prev_blocks;
    uint64_t prev_root = sbd::hash_blocks_and_root(guest.data(), kSize, &prev_blocks);
    CHECK(prev_blocks.size() == kSize / sbd::kBlockBytes);
    {
        CommandEncoder enc;
        sbd::encode_changed(enc, kHomeId, kHomeOffset, guest.data(), kSize, {}, prev_blocks, 1u << 20);
        replay_into(enc, home);
        CHECK(home_holds(home, guest));
    }

    // Clean-slot skip proof: mutate a byte in slot 0 AND a byte in slot 2, but tell filter ONLY slot 2 is dirty.
    // Slot 0 MUST be skipped (preserving prev_blocks for slot 0) while slot 2 is hashed & updated.
    const uint64_t slot1_off = kSlotBytes - (kBaseVa & (kSlotBytes - 1u));       // 0xFF80
    const uint64_t slot2_off = slot1_off + kSlotBytes;                            // 0x1FF80
    const uint64_t slot3_off = slot2_off + kSlotBytes;                            // 0x2FF80

    // First verify empty dirty-slot list -> 0 hashes, changed == false, zero alloc.
    {
        const sbd::DirtySlotFilter empty_filter{kBaseVa, kSlotBytes, nullptr, 0};
        std::vector<uint64_t> out_blocks;
        const sbd::HashResult res =
            sbd::hash_blocks_and_root(guest.data(), kSize, &prev_blocks, prev_root, true, &empty_filter, &out_blocks);
        CHECK(!res.changed);
        CHECK(res.root_hash == prev_root);
        CHECK(out_blocks.capacity() == 0);
    }

    // Dirty slot 2 with UNCHANGED bytes -> hashes only slot 2, returns changed == false with zero alloc.
    {
        const uint64_t offsets[] = {slot2_off};
        const sbd::DirtySlotFilter filter{kBaseVa, kSlotBytes, offsets, 1};
        std::vector<uint64_t> out_blocks;
        const sbd::HashResult res =
            sbd::hash_blocks_and_root(guest.data(), kSize, &prev_blocks, prev_root, true, &filter, &out_blocks);
        CHECK(!res.changed);
        CHECK(res.root_hash == prev_root);
        CHECK(out_blocks.capacity() == 0);
    }

    // Prove clean slot 0 is genuinely skipped when only slot 2 is listed in DirtySlotFilter.
    {
        std::vector<uint8_t> probe = guest;
        probe[17] ^= 0xFFu;  // In clean slot 0 (must be skipped!)
        const uint64_t offsets[] = {slot2_off};
        const sbd::DirtySlotFilter filter{kBaseVa, kSlotBytes, offsets, 1};
        std::vector<uint64_t> out_blocks;
        const sbd::HashResult res =
            sbd::hash_blocks_and_root(probe.data(), kSize, &prev_blocks, prev_root, true, &filter, &out_blocks);
        CHECK(!res.changed);
        CHECK(res.root_hash == prev_root);
        CHECK(out_blocks.capacity() == 0);
    }

    // Edit byte inside the boundary-straddling block 255 (at offset 0xFF80, first byte of slot 1)
    // and verify DirtySlotFilter for slot 1 alone catches it and hash_and_encode replays bit-identically.
    guest[slot1_off + 2] ^= 0xA5u;
    {
        const uint64_t offsets[] = {slot1_off};
        const sbd::DirtySlotFilter filter{kBaseVa, kSlotBytes, offsets, 1};
        std::vector<uint64_t> cur_blocks;
        CommandEncoder enc;
        const sbd::DiffEncodeResult res = sbd::hash_and_encode(
            enc, kHomeId, kHomeOffset, guest.data(), kSize, &prev_blocks, prev_root, true, &filter, 1u << 20,
            &cur_blocks);
        CHECK(res.changed);
        CHECK(res.upload_bytes == sbd::kBlockBytes);
        std::vector<uint64_t> full_blocks;
        const uint64_t full_root = sbd::hash_blocks_and_root(guest.data(), kSize, &full_blocks);
        CHECK(res.root_hash == full_root);
        CHECK(cur_blocks == full_blocks);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(r.packets == 1);
        prev_blocks.swap(cur_blocks);
        prev_root = res.root_hash;
    }

    // Adjacent dirty slots (slot 0 + slot 1) AND out-of-order offsets (slot 3, slot 0) both match full hash.
    guest[64] ^= 0x3Cu;               // slot 0
    guest[slot3_off + 1024] ^= 0xC3u; // slot 3
    {
        const uint64_t unsorted_offsets[] = {slot3_off, 0u};
        const sbd::DirtySlotFilter filter{kBaseVa, kSlotBytes, unsorted_offsets, 2};
        std::vector<uint64_t> cur_blocks;
        CommandEncoder enc;
        const sbd::DiffEncodeResult res = sbd::hash_and_encode(
            enc, kHomeId, kHomeOffset, guest.data(), kSize, &prev_blocks, prev_root, true, &filter, 1u << 20,
            &cur_blocks);
        CHECK(res.changed);
        CHECK(res.upload_bytes == 2 * sbd::kBlockBytes);
        std::vector<uint64_t> full_blocks;
        const uint64_t full_root = sbd::hash_blocks_and_root(guest.data(), kSize, &full_blocks);
        CHECK(res.root_hash == full_root);
        CHECK(cur_blocks == full_blocks);
        const Replay r = replay_into(enc, home);
        CHECK(home_holds(home, guest));
        CHECK(r.packets == 2);
    }
}

void test_content_hash_simd_scalar_parity_0_to_4096() {
    std::vector<uint8_t> buf(4096 + 16);
    for (size_t i = 0; i < buf.size(); ++i) {
        // High-entropy non-zero bytes including high-bit values (0x80..0xFF) to stress unsigned
        // 32x32 -> 64 widening multiplication in Wasm SIMD128 extmul / SSE2 pmuludq.
        buf[i] = static_cast<uint8_t>((i * 131u + (i >> 3) * 73u + 0xA5u) & 0xFFu);
    }

    // Exhaustive sizes 0..4096 at offset 0.
    for (size_t sz = 0; sz <= 4096; ++sz) {
        const uint64_t h_simd = ud::content_hash_simd(buf.data(), sz);
        const uint64_t h_ref = ud::content_hash_scalar_ref(buf.data(), sz);
        CHECK(h_simd == h_ref);
        CHECK(h_simd != 0);
    }

    // Unaligned starts (1..15) across key stripe/tail boundary sizes + streaming ContentHasher parity.
    const size_t key_sizes[] = {0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 1023, 1024, 4096};
    for (size_t align = 1; align < 16; ++align) {
        for (size_t sz : key_sizes) {
            const uint8_t* p = buf.data() + align;
            const uint64_t h_simd = ud::content_hash_simd(p, sz);
            const uint64_t h_ref = ud::content_hash_scalar_ref(p, sz);
            CHECK(h_simd == h_ref);

            ud::ContentHasher ch;
            size_t off = 0;
            size_t step = 13;
            while (off < sz) {
                const size_t n = std::min(step, sz - off);
                ch.update(p + off, n);
                off += n;
                step = (step * 7u + 5u) % 97u + 1u;
            }
            CHECK(ch.finish() == h_ref);
        }
    }

    // All-0xFF pattern (maximum unsigned 32-bit products: 0xFFFFFFFF * 0xFFFFFFFF).
    std::vector<uint8_t> all_ff(512, 0xFFu);
    for (size_t sz : {size_t{32}, size_t{64}, size_t{256}, size_t{512}}) {
        CHECK(ud::content_hash_simd(all_ff.data(), sz) == ud::content_hash_scalar_ref(all_ff.data(), sz));
    }
}

}  // namespace

int main() {
    test_first_upload_writes_everything_split_at_packet_cap();
    test_only_changed_blocks_are_sent();
    test_changed_partial_tail_block();
    test_block_count_mismatch_rewrites_all();
    test_small_edit_in_4k_page_emits_256b();
    test_contiguous_4k_and_cross_page_coalescing();
    test_two_disjoint_edits_in_4k_emit_two_256b_spans();
    test_small_unaligned_and_unchanged_fast_path();
    test_unaligned_tail_coalesces_with_final_body_chunk();
    test_upload_diff_default_256b_gap_merge();
    test_hash_blocks_and_root_parity_and_single_byte_edits();
    test_hash_blocks_and_root_dirty_slot_filter();
    test_content_hash_simd_scalar_parity_0_to_4096();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("storage_block_diff tests passed");
    return 0;
}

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
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("storage_block_diff tests passed");
    return 0;
}

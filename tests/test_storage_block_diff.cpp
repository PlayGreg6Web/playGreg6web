// Changed-block uploads of relocated storage ranges (#2419, gpu/storage_block_diff.h): replaying the
// encoded WriteBuffers onto a model of the home always yields the guest bytes, while only changed
// blocks are sent.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/storage_block_diff.h"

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
    guest[4 * sbd::kBlockBytes + 4095] = 98;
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

}  // namespace

int main() {
    test_first_upload_writes_everything_split_at_packet_cap();
    test_only_changed_blocks_are_sent();
    test_changed_partial_tail_block();
    test_block_count_mismatch_rewrites_all();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("storage_block_diff tests passed");
    return 0;
}

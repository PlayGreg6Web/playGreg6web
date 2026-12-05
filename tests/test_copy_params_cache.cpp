// Copy dispatch params reuse (#2419, gpu/copy_params_cache.h): a repeat of params already uploaded in
// this recording binds the earlier ring slot and sends no WriteBuffer; clear() (ring wrap, Reset)
// forgets every slot.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu/copy_params_cache.h"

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

struct Packet {
    uint16_t opcode;
    std::vector<uint8_t> payload;
};

std::vector<Packet> walk(const CommandEncoder& enc) {
    std::vector<Packet> out;
    size_t off = 0;
    while (enc.size() - off >= sizeof(GpuPacketHeader)) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        const uint8_t* p = enc.data() + off + sizeof(h);
        out.push_back({h.opcode, std::vector<uint8_t>(p, p + h.payload_bytes)});
        off += sizeof(h) + h.payload_bytes;
    }
    return out;
}

size_t count(const std::vector<Packet>& ps, GpuOpcode op) {
    size_t n = 0;
    for (const Packet& p : ps) {
        n += p.opcode == static_cast<uint16_t>(op) ? 1u : 0u;
    }
    return n;
}

ro_pack::CopyOp copy_op(uint64_t src, uint64_t dst, uint32_t words) {
    ro_pack::CopyOp op{};
    op.src_buffer_id = 10;
    op.dst_buffer_id = 11;
    op.src_byte_offset = src;
    op.dst_byte_offset = dst;
    op.word_len = words;
    return op;
}

struct Ring {
    uint32_t cursor = 0;
    uint32_t allocs = 0;
    uint32_t operator()(uint32_t) {
        ++allocs;
        const uint32_t at = cursor;
        cursor += 256;
        return at;
    }
};

uint32_t dynamic_offset_of(const Packet& set) {
    uint32_t off = 0;
    std::memcpy(&off, set.payload.data() + sizeof(GpuSetBindGroup2Payload), sizeof(off));
    return off;
}

void test_params_match_the_uncached_emitter() {
    const ro_pack::CopyOp op = copy_op(64, 1024, 300);
    CommandEncoder plain;
    ro_pack::emit_copy_dispatch(plain, 1, 2, 3, 512, op);
    const std::vector<Packet> ps = walk(plain);
    CHECK(ps.size() == 4);
    CHECK(ps[0].opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer));
    const ro_pack::CopyPassParams expect = ro_pack::copy_pass_params(op);
    CHECK(ps[0].payload.size() == sizeof(GpuWriteBufferPayload) + sizeof(expect));
    CHECK(std::memcmp(ps[0].payload.data() + sizeof(GpuWriteBufferPayload), &expect, sizeof(expect)) == 0);
    CHECK(expect.src_word_offset == 16 && expect.dst_word_offset == 256 && expect.word_count == 300);

    CommandEncoder skipped;
    ro_pack::emit_copy_dispatch(skipped, 1, 2, 3, 512, op, false);
    const std::vector<Packet> qs = walk(skipped);
    CHECK(qs.size() == 3);
    CHECK(count(qs, GpuOpcode::WriteBuffer) == 0);
    CHECK(count(qs, GpuOpcode::DispatchCompute) == 1);
}

void test_repeat_reuses_slot_without_write() {
    CopyParamsCache cache;
    Ring ring;
    CommandEncoder enc;
    const ro_pack::CopyOp in = copy_op(0, 4096, 64);
    const ro_pack::CopyOp out = copy_op(4096, 0, 64);
    cache.emit(enc, ring, 1, 2, 3, in);
    cache.emit(enc, ring, 1, 2, 3, out);
    cache.emit(enc, ring, 1, 2, 3, in);   // repeat: earlier slot
    cache.emit(enc, ring, 1, 5, 3, out);  // other bind group (buffers), same params: still a repeat
    const std::vector<Packet> ps = walk(enc);
    CHECK(count(ps, GpuOpcode::WriteBuffer) == 2);
    CHECK(count(ps, GpuOpcode::DispatchCompute) == 4);
    CHECK(ring.allocs == 2);
    CHECK(cache.hits() == 2);
    std::vector<uint32_t> offsets;
    for (const Packet& p : ps) {
        if (p.opcode == static_cast<uint16_t>(GpuOpcode::SetBindGroup2)) {
            offsets.push_back(dynamic_offset_of(p));
        }
    }
    CHECK(offsets.size() == 4);
    CHECK(offsets.size() == 4 && offsets[0] == 0 && offsets[1] == 256 && offsets[2] == 0 && offsets[3] == 256);
}

void test_clear_forgets_slots() {
    CopyParamsCache cache;
    Ring ring;
    CommandEncoder enc;
    const ro_pack::CopyOp op = copy_op(0, 4096, 64);
    cache.emit(enc, ring, 1, 2, 3, op);
    cache.clear();  // ring wrap inside the recording, or Reset
    cache.emit(enc, ring, 1, 2, 3, op);
    CHECK(count(walk(enc), GpuOpcode::WriteBuffer) == 2);
    CHECK(ring.allocs == 2);
}

void test_alloc_that_clears_still_stores_new_slot() {
    CopyParamsCache cache;
    uint32_t cursor = 0;
    // An allocator that wraps (clears the cache) on its second call, like allocate_ring.
    auto alloc = [&](uint32_t) {
        if (cursor == 256) {
            cache.clear();
        }
        const uint32_t at = cursor;
        cursor += 256;
        return at;
    };
    CommandEncoder enc;
    cache.emit(enc, alloc, 1, 2, 3, copy_op(0, 64, 16));
    cache.emit(enc, alloc, 1, 2, 3, copy_op(0, 128, 16));  // wraps: first slot forgotten
    cache.emit(enc, alloc, 1, 2, 3, copy_op(0, 64, 16));   // miss
    cache.emit(enc, alloc, 1, 2, 3, copy_op(0, 128, 16));  // hit: stored after the wrap
    CHECK(count(walk(enc), GpuOpcode::WriteBuffer) == 3);
    CHECK(cache.hits() == 1);
}

void test_slot_collisions_and_empty_copies() {
    CopyParamsCache cache;
    Ring ring;
    CommandEncoder enc;
    // More distinct params than slots: every one is written once, never confused with another.
    for (uint32_t i = 0; i < 3 * CopyParamsCache::kSlots; ++i) {
        cache.emit(enc, ring, 1, 2, 3, copy_op(uint64_t{i} * 4, 0, 4));
    }
    CHECK(count(walk(enc), GpuOpcode::WriteBuffer) == 3 * CopyParamsCache::kSlots);
    CHECK(cache.hits() == 0);
    CommandEncoder none;
    cache.emit(none, ring, 1, 2, 3, copy_op(0, 0, 0));  // zero words: nothing emitted
    cache.emit(none, ring, 0, 2, 3, copy_op(0, 0, 4));  // no pipeline: nothing emitted
    CHECK(none.empty());
}

}  // namespace

int main() {
    test_params_match_the_uncached_emitter();
    test_repeat_reuses_slot_without_write();
    test_clear_forgets_slots();
    test_alloc_that_clears_still_stores_new_slot();
    test_slot_collisions_and_empty_copies();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("copy_params_cache tests passed");
    return 0;
}

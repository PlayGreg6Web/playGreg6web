// Copy dispatch params reuse (#2419, gpu/copy_params_cache.h): a repeat of params already uploaded in
// this recording binds the earlier ring slot and sends no WriteBuffer; clear() (ring wrap, Reset)
// forgets every slot. emit_batch uploads a run's params as merged WriteBuffers (CommandEncoder::
// write_buffer_merging) and sets the copy pipeline once.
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

GpuWriteBufferPayload write_of(const Packet& p) {
    GpuWriteBufferPayload w{};
    std::memcpy(&w, p.payload.data(), sizeof(w));
    return w;
}

void test_write_buffer_merging() {
    const uint8_t a[4] = {1, 2, 3, 4};
    const uint8_t b[4] = {5, 6, 7, 8};
    CommandEncoder enc;
    enc.write_buffer_merging(7, 100, a, 4);
    enc.write_buffer_merging(7, 104, b, 4);  // adjacent: one packet
    std::vector<Packet> ps = walk(enc);
    CHECK(ps.size() == 1);
    CHECK(write_of(ps[0]).dst_offset == 100 && write_of(ps[0]).data_len == 8);
    CHECK(ps[0].payload.size() == sizeof(GpuWriteBufferPayload) + 8);
    CHECK(ps[0].payload.size() == 24 && ps[0].payload[16] == 1 && ps[0].payload[23] == 8);

    enc.write_buffer_merging(7, 112, a, 4);  // a gap: new packet
    enc.write_buffer_merging(8, 116, a, 4);  // another buffer: new packet
    enc.write_buffer(8, 120, a, 4);          // plain write_buffer never merges ...
    enc.write_buffer_merging(8, 124, b, 4);  // ... nor is merged into
    enc.dispatch_compute(1);
    enc.write_buffer_merging(8, 128, a, 4);  // a packet in between: new packet
    ps = walk(enc);
    CHECK(count(ps, GpuOpcode::WriteBuffer) == 6);

    enc.clear();
    enc.write_buffer_merging(9, 0, a, 4);
    CHECK(walk(enc).size() == 1);
    CommandEncoder copy = enc;  // copies and moves never merge into the copied packet
    copy.write_buffer_merging(9, 4, b, 4);
    CHECK(walk(copy).size() == 2);

    CommandEncoder big;
    std::vector<uint8_t> chunk(CommandEncoder::kMaxMergedWriteBytes / 2, 0xAB);
    big.write_buffer_merging(1, 0, chunk.data(), static_cast<uint32_t>(chunk.size()));
    big.write_buffer_merging(1, static_cast<uint32_t>(chunk.size()), chunk.data(), static_cast<uint32_t>(chunk.size()));
    big.write_buffer_merging(1, 2u * static_cast<uint32_t>(chunk.size()), a, 4);  // over the cap: new packet
    ps = walk(big);
    CHECK(ps.size() == 2 && write_of(ps[0]).data_len == CommandEncoder::kMaxMergedWriteBytes);
}

void test_emit_batch_matches_per_copy_emit() {
    std::vector<ro_pack::CopyOp> ops;
    for (uint32_t i = 0; i < 5; ++i) {
        ops.push_back(copy_op(uint64_t{i} * 64, 4096 + uint64_t{i} * 64, 16 + i));
    }
    ops.push_back(copy_op(0, 0, 0));  // zero words: skipped
    ops.push_back(ops[1]);            // repeat: reuses its slot

    CopyParamsCache per_copy;
    Ring ring_a;
    CommandEncoder a;
    for (const ro_pack::CopyOp& op : ops) {
        per_copy.emit(a, ring_a, 1, 2, 3, op);
    }
    CopyParamsCache batched;
    Ring ring_b;
    CommandEncoder b;
    uint32_t groups_asked = 0;
    batched.emit_batch(b, ring_b, 1, 3, 256, ops, [&](const ro_pack::CopyOp&) {
        ++groups_asked;
        return 2u;
    });
    const std::vector<Packet> pa = walk(a), pb = walk(b);
    CHECK(count(pa, GpuOpcode::WriteBuffer) == 5 && count(pa, GpuOpcode::SetComputePipeline) == 6);
    CHECK(count(pb, GpuOpcode::WriteBuffer) == 1);  // 5 adjacent slots, one packet
    CHECK(count(pb, GpuOpcode::SetComputePipeline) == 1);
    CHECK(count(pb, GpuOpcode::DispatchCompute) == 6 && count(pa, GpuOpcode::DispatchCompute) == 6);
    CHECK(groups_asked == 6 && ring_a.allocs == 5 && ring_b.allocs == 5);
    CHECK(pb[0].opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer));
    const GpuWriteBufferPayload w = write_of(pb[0]);
    CHECK(w.id == 3 && w.dst_offset == 0 && w.data_len == 5 * 256);
    // Same dynamic offsets and dispatch sizes as the per-copy emitter, and each slot holds its params.
    std::vector<uint32_t> oa, ob, ga, gb;
    for (const Packet& p : pa) {
        if (p.opcode == static_cast<uint16_t>(GpuOpcode::SetBindGroup2)) oa.push_back(dynamic_offset_of(p));
        if (p.opcode == static_cast<uint16_t>(GpuOpcode::DispatchCompute)) ga.push_back(p.payload[0]);
    }
    for (const Packet& p : pb) {
        if (p.opcode == static_cast<uint16_t>(GpuOpcode::SetBindGroup2)) ob.push_back(dynamic_offset_of(p));
        if (p.opcode == static_cast<uint16_t>(GpuOpcode::DispatchCompute)) gb.push_back(p.payload[0]);
    }
    CHECK(oa == ob && ga == gb);
    for (size_t i = 0; i < 5 && w.data_len == 5 * 256; ++i) {
        const ro_pack::CopyPassParams expect = ro_pack::copy_pass_params(ops[i]);
        const uint8_t* slot = pb[0].payload.data() + sizeof(GpuWriteBufferPayload) + i * 256;
        CHECK(std::memcmp(slot, &expect, sizeof(expect)) == 0);
        CHECK(slot[sizeof(expect)] == 0 && slot[255] == 0);
    }

    // A slot handed out away from the run (another list took the ring in between): a second packet.
    CopyParamsCache split;
    uint32_t cursor = 0;
    auto gappy = [&](uint32_t) {
        const uint32_t at = cursor;
        cursor += cursor == 256 ? 512 : 256;
        return at;
    };
    CommandEncoder c;
    split.emit_batch(c, gappy, 1, 3, 256, std::span<const ro_pack::CopyOp>(ops.data(), 4),
                     [](const ro_pack::CopyOp&) { return 2u; });
    CHECK(count(walk(c), GpuOpcode::WriteBuffer) == 2);

    CommandEncoder none;
    split.emit_batch(none, ring_b, 1, 3, 256, ops, [](const ro_pack::CopyOp&) { return 0u; });  // no groups
    CHECK(count(walk(none), GpuOpcode::DispatchCompute) == 0 && count(walk(none), GpuOpcode::SetComputePipeline) == 0);
}

}  // namespace

int main() {
    test_params_match_the_uncached_emitter();
    test_repeat_reuses_slot_without_write();
    test_clear_forgets_slots();
    test_alloc_that_clears_still_stores_new_slot();
    test_slot_collisions_and_empty_copies();
    test_write_buffer_merging();
    test_emit_batch_matches_per_copy_emit();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("copy_params_cache tests passed");
    return 0;
}

// Batched runtime copy dispatches (#2419, gpu/copy_batch.h). A small model of the worker runs the
// emitted packets against CPU buffers with the copy shader's semantics (entry `workgroup_id.y` of the
// bound 256-byte params slot, invocations of one dispatch unordered) and compares the result with the
// copies applied one by one, the way the unbatched path ran them. It also flags two invocations of one
// dispatch that touch the same word (a race the batch must never create).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

#include "gpu/copy_batch.h"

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
using Kind = copy_batch::Kind;

constexpr uint32_t kPipeline = 1;
constexpr uint32_t kRing = 2;
constexpr uint32_t kRingBytes = 64u << 10;

struct Group {
    uint32_t src = 0;
    uint32_t dst = 0;
};

// Buffers, bind groups and the packet interpreter.
struct Gpu {
    std::map<uint32_t, std::vector<uint32_t>> buffers;
    std::map<uint32_t, Group> groups;
    uint32_t pipeline = 0;
    uint32_t group = 0;
    uint32_t dyn_offset = 0;
    bool race = false;
    size_t dispatches = 0;
    size_t writes = 0;
    size_t pipeline_sets = 0;
    std::vector<uint16_t> opcodes;

    Gpu() { buffers[kRing].assign(kRingBytes / 4u, 0xdeadbeefu); }

    uint32_t add_group(uint32_t id, uint32_t src, uint32_t dst) {
        groups[id] = Group{src, dst};
        return id;
    }

    void run(const CommandEncoder& enc) {
        size_t off = 0;
        while (enc.size() - off >= sizeof(GpuPacketHeader)) {
            GpuPacketHeader h{};
            std::memcpy(&h, enc.data() + off, sizeof(h));
            const uint8_t* p = enc.data() + off + sizeof(h);
            exec(h.opcode, p, h.payload_bytes);
            opcodes.push_back(h.opcode);
            off += sizeof(h) + h.payload_bytes;
        }
    }

    void exec(uint16_t opcode, const uint8_t* p, uint32_t n) {
        switch (static_cast<GpuOpcode>(opcode)) {
            case GpuOpcode::WriteBuffer: {
                GpuWriteBufferPayload w{};
                std::memcpy(&w, p, sizeof(w));
                std::vector<uint32_t>& b = buffers[w.id];
                std::memcpy(reinterpret_cast<uint8_t*>(b.data()) + w.dst_offset, p + sizeof(w), w.data_len);
                ++writes;
                break;
            }
            case GpuOpcode::SetComputePipeline:
                std::memcpy(&pipeline, p, 4);
                ++pipeline_sets;
                break;
            case GpuOpcode::SetBindGroup2: {
                GpuSetBindGroup2Payload s{};
                std::memcpy(&s, p, sizeof(s));
                CHECK(s.group_index == 0 && s.dynamic_offset_count == 1 && n == sizeof(s) + 4);
                group = s.bind_group_id;
                std::memcpy(&dyn_offset, p + sizeof(s), 4);
                break;
            }
            case GpuOpcode::DispatchCompute: {
                GpuDispatchComputePayload d{};
                std::memcpy(&d, p, sizeof(d));
                dispatch(d);
                break;
            }
            default:
                break;
        }
    }

    // The copy shader (ro_pack::copy_shader_wgsl) over every invocation of the dispatch. Reads see
    // the buffers as they were before the dispatch; a word written twice, or read after another
    // invocation wrote it, is a race.
    void dispatch(const GpuDispatchComputePayload& d) {
        ++dispatches;
        CHECK(pipeline == kPipeline);
        CHECK(dyn_offset % copy_batch::kSlotBytes == 0 && dyn_offset + copy_batch::kSlotBytes <= kRingBytes);
        const Group g = groups.at(group);
        const std::vector<uint32_t> src = buffers.at(g.src);
        std::vector<uint32_t>& dst = buffers.at(g.dst);
        std::vector<int64_t> writer(dst.size(), -1);
        const std::vector<uint32_t>& ring = buffers.at(kRing);
        for (uint32_t y = 0; y < d.workgroup_y; ++y) {
            const uint32_t* e = &ring[(dyn_offset + 16u * std::min(y, 15u)) / 4u];
            const uint32_t stride = std::max(e[3], 64u);
            for (uint32_t x = 0; x < d.workgroup_x * 64u; ++x) {
                const int64_t inv = int64_t{y} << 32 | x;
                for (uint32_t i = x; i < e[2]; i += stride) {
                    const uint32_t s = e[0] + i;
                    const uint32_t w = e[1] + i;
                    if (w >= dst.size()) {
                        continue;
                    }
                    if (writer[w] != -1 && writer[w] != inv) {
                        race = true;
                    }
                    writer[w] = inv;
                    dst[w] = s < src.size() ? src[s] : 0u;
                }
            }
        }
    }
};

// The copies one at a time, in order (what separate dispatches produced before batching).
void reference(std::map<uint32_t, std::vector<uint32_t>>* buffers, const std::map<uint32_t, Group>& groups,
               const std::vector<std::pair<uint32_t, ro_pack::CopyOp>>& copies) {
    for (const auto& [bg, op] : copies) {
        const Group g = groups.at(bg);
        const std::vector<uint32_t> src = buffers->at(g.src);
        std::vector<uint32_t>& dst = buffers->at(g.dst);
        for (uint32_t i = 0; i < op.word_len; ++i) {
            const uint64_t s = op.src_byte_offset / 4u + i;
            const uint64_t w = op.dst_byte_offset / 4u + i;
            if (w < dst.size()) {
                dst[w] = s < src.size() ? src[s] : 0u;
            }
        }
    }
}

struct Ring {
    uint32_t cursor = 0;
    uint32_t allocs = 0;
    uint32_t operator()(uint32_t bytes) {
        ++allocs;
        const uint32_t size = (bytes + 255u) & ~255u;
        if (cursor + size > kRingBytes) {
            cursor = 0;
        }
        const uint32_t at = cursor;
        cursor += size;
        return at;
    }
};

ro_pack::CopyOp op(uint32_t src, uint32_t dst, uint64_t src_off, uint64_t dst_off, uint32_t words) {
    ro_pack::CopyOp o{};
    o.src_buffer_id = src;
    o.dst_buffer_id = dst;
    o.src_byte_offset = src_off;
    o.dst_byte_offset = dst_off;
    o.word_len = words;
    return o;
}

void fill(std::vector<uint32_t>* b, size_t words, uint32_t seed) {
    b->resize(words);
    for (size_t i = 0; i < words; ++i) {
        (*b)[i] = seed * 0x9E3779B1u + static_cast<uint32_t>(i) * 2654435761u;
    }
}

struct Case {
    Gpu gpu;
    std::vector<std::pair<uint32_t, ro_pack::CopyOp>> copies;

    Case() {
        fill(&gpu.buffers[10], 4096, 1);
        fill(&gpu.buffers[11], 4096, 2);
        fill(&gpu.buffers[12], 4096, 3);
        fill(&gpu.buffers[20], 8192, 4);
        fill(&gpu.buffers[21], 1000, 5);  // smaller than some copies: zero / skip past the end
        gpu.add_group(100, 10, 20);
        gpu.add_group(101, 11, 20);
        gpu.add_group(102, 12, 21);
        gpu.add_group(103, 20, 12);
    }

    void add(CopyBatch& batch, CommandEncoder& enc, Ring& ring, uint32_t bg, Kind kind, const ro_pack::CopyOp& o) {
        copies.emplace_back(bg, o);
        batch.add(enc, ring, kPipeline, kRing, bg, kind, o);
    }

    // Runs `enc` and checks the buffers equal the one-by-one result.
    bool matches(const CommandEncoder& enc) {
        std::map<uint32_t, std::vector<uint32_t>> expect = gpu.buffers;
        reference(&expect, gpu.groups, copies);
        gpu.run(enc);
        bool same = true;
        for (const auto& [id, words] : expect) {
            if (id != kRing) {
                same = same && gpu.buffers[id] == words;
            }
        }
        return same && !gpu.race;
    }
};

void test_mixed_pairs_one_write_one_pipeline() {
    copy_batch::reset_totals_for_test();
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    c.add(batch, enc, ring, 100, Kind::RoPackEntry, op(10, 20, 0, 0, 64));
    c.add(batch, enc, ring, 101, Kind::RoPackEntry, op(11, 20, 256, 256, 300));
    c.add(batch, enc, ring, 102, Kind::DynHeap, op(12, 21, 64, 128, 50));
    c.add(batch, enc, ring, 100, Kind::HomeIn, op(10, 20, 1024, 4096, 700));
    CHECK(enc.size() == 0);  // nothing reaches the encoder before the flush
    batch.flush(enc, ring);
    CHECK(batch.empty());
    CHECK(c.matches(enc));
    CHECK(c.gpu.writes == 1);
    CHECK(c.gpu.pipeline_sets == 1);
    CHECK(c.gpu.dispatches == 4);
    CHECK(ring.allocs == 1);
    const copy_batch::Totals t = copy_batch::totals();
    CHECK(t.flushes == 1 && t.dispatches == 4 && t.params_writes == 1 && t.mixed_kind_flushes == 1);
    CHECK(t.copies[static_cast<size_t>(Kind::RoPackEntry)] == 2);
    CHECK(t.bytes[static_cast<size_t>(Kind::HomeIn)] == 700u * 4u);
}

void test_same_pair_merges_into_one_dispatch() {
    copy_batch::reset_totals_for_test();
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    for (uint32_t i = 0; i < 5; ++i) {
        c.add(batch, enc, ring, 100, Kind::DynHeap, op(10, 20, i * 512u, 4096u + i * 1024u, 10u + i * 60u));
    }
    batch.flush(enc, ring);
    CHECK(c.matches(enc));
    CHECK(c.gpu.dispatches == 1);
    CHECK(c.gpu.writes == 1);
    CHECK(copy_batch::totals().merged == 4);
}

void test_overlapping_destinations_keep_order() {
    copy_batch::reset_totals_for_test();
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    c.add(batch, enc, ring, 100, Kind::HomeOut, op(10, 20, 0, 0, 200));
    c.add(batch, enc, ring, 100, Kind::HomeOut, op(10, 20, 4000, 400, 200));   // overlaps words 100..199
    c.add(batch, enc, ring, 100, Kind::HomeOut, op(10, 20, 8000, 2000, 10));   // disjoint: joins the 2nd run
    c.add(batch, enc, ring, 103, Kind::HomeIn, op(20, 12, 0, 0, 300));         // reads what the runs wrote
    batch.flush(enc, ring);
    CHECK(c.matches(enc));
    CHECK(c.gpu.dispatches == 3);
    const copy_batch::Totals t = copy_batch::totals();
    CHECK(t.overlap_splits == 1 && t.merged == 1);
}

void test_runs_split_at_sixteen_entries() {
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    for (uint32_t i = 0; i < 40; ++i) {
        c.add(batch, enc, ring, 100, Kind::RoPackEntry, op(10, 20, i * 64u, i * 256u, 16u + i));
    }
    batch.flush(enc, ring);
    CHECK(c.matches(enc));
    CHECK(c.gpu.dispatches == 3);  // 16 + 16 + 8
    CHECK(c.gpu.writes == 1);
}

void test_single_copy_reuses_params_slot() {
    copy_batch::reset_totals_for_test();
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    c.add(batch, enc, ring, 100, Kind::HomeIn, op(10, 20, 0, 4096, 64));
    batch.flush(enc, ring);
    c.add(batch, enc, ring, 100, Kind::HomeIn, op(10, 20, 0, 4096, 64));
    batch.flush(enc, ring);
    CHECK(c.matches(enc));
    CHECK(c.gpu.writes == 1);
    CHECK(c.gpu.dispatches == 2);
    CHECK(copy_batch::totals().params_reused == 1);
    batch.on_ring_reuse();  // a wrap inside the recording: no reuse after it
    CommandEncoder again;
    c.add(batch, again, ring, 100, Kind::HomeIn, op(10, 20, 0, 4096, 64));
    batch.flush(again, ring);
    CHECK(c.matches(again));
    CHECK(c.gpu.writes == 2);
}

void test_large_copy_does_not_widen_small_ones() {
    Case c;
    const uint32_t big = 65535u * 64u + 1000u;  // more words than one pass of the clamped grid
    fill(&c.gpu.buffers[30], big + 64u, 6);
    c.gpu.buffers[31].assign(big + 4096u, 7u);
    c.gpu.add_group(104, 30, 31);
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    c.add(batch, enc, ring, 104, Kind::RoPackEntry, op(30, 31, 0, 0, 100));
    c.add(batch, enc, ring, 104, Kind::RoPackEntry, op(30, 31, 400, 8000, big));
    c.add(batch, enc, ring, 104, Kind::RoPackEntry, op(30, 31, 0, 4000, 1000));
    batch.flush(enc, ring);
    CHECK(c.matches(enc));
    CHECK(c.gpu.dispatches == 2);  // a third entry would launch the clamped grid once more
    CHECK(copy_batch::totals().size_splits == 1);
}

void test_full_batch_flushes_itself_in_order() {
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    for (uint32_t i = 0; i < copy_batch::kMaxPending + 5u; ++i) {
        const uint32_t bg = 100u + (i % 2u);
        c.add(batch, enc, ring, bg, Kind::DynHeap, op(10u + (i % 2u), 20, i * 16u, (i % 7u) * 256u, 64u + i));
    }
    CHECK(enc.size() != 0);  // the first kMaxPending copies went out when the batch filled
    CHECK(batch.pending() == 5);
    batch.flush(enc, ring);
    CHECK(c.matches(enc));
    CHECK(c.gpu.writes >= 3);  // 64 runs need two 32-slot writes, then the rest
}

void test_header_copy_batches_with_entries() {
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    c.gpu.add_group(105, kRing, 20);
    const std::vector<uint32_t> header = {1, 2, 3, 4, 5, 6, 7, 8};
    ro_pack::emit_gpu_ordered_header_copy(
        enc, kPipeline, 105, kRing, kRingBytes,
        [](void* ctx, uint32_t bytes) { return (*static_cast<Ring*>(ctx))(bytes); }, &ring, 20, 512, header, 4,
        &batch, Kind::RoPackHeader);
    CHECK(batch.pending() == 1);
    c.add(batch, enc, ring, 100, Kind::RoPackEntry, op(10, 20, 0, 1024, 32));
    batch.flush(enc, ring);
    c.gpu.run(enc);
    const std::vector<uint32_t>& dst = c.gpu.buffers[20];
    CHECK(std::equal(header.begin(), header.end(), dst.begin() + 128));
    CHECK(std::equal(dst.begin() + 256, dst.begin() + 288, c.gpu.buffers[10].begin()));
    CHECK(c.gpu.writes == 2);  // header words, then both copies' params
    CHECK(c.gpu.dispatches == 2);
    CHECK(!c.gpu.race);
}

void test_window_line() {
    copy_batch::reset_totals_for_test();
    copy_batch::WindowReporter w;
    CHECK(w.report(10, copy_batch::totals()).empty());
    Case c;
    CopyBatch batch;
    Ring ring;
    CommandEncoder enc;
    c.add(batch, enc, ring, 100, Kind::HomeOut, op(10, 20, 0, 0, 64));
    c.add(batch, enc, ring, 100, Kind::HomeOut, op(10, 20, 256, 256, 64));
    batch.flush(enc, ring);
    const std::string line = w.report(12, copy_batch::totals());
    CHECK(line.find("[copy_batch] presents 10-12 (2): 1 copies/present") == 0);
    CHECK(line.find("home_out 1/") != std::string::npos);
    CHECK(line.find(", merged ") != std::string::npos);
}

}  // namespace

int main() {
    test_mixed_pairs_one_write_one_pipeline();
    test_same_pair_merges_into_one_dispatch();
    test_overlapping_destinations_keep_order();
    test_runs_split_at_sixteen_entries();
    test_single_copy_reuses_params_slot();
    copy_batch::reset_totals_for_test();
    test_large_copy_does_not_widen_small_ones();
    test_full_batch_flushes_itself_in_order();
    test_header_copy_batches_with_entries();
    test_window_line();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_copy_batch: OK\n");
    return 0;
}

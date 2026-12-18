// ro_pack direct alternates (#2419, gpu/ro_pack_direct.h): a CPU model runs the plan the way the
// GPU does (header write + packed copies into the slice, alternates bound in place) and reads every
// slot back the way the translated shader does (`pg6_ro_pack_u32` with the direct flag, then
// `pg6_ro_direct_j[(base & 0x0fffffffu) + word_idx]` with `j = base >> 28u`). Checks: every word
// equals an unpacked read of the view (0 past its end), multiple views into the same buffer share
// one direct binding, nothing is truncated while each view fits one binding, the stage stays at 16
// storage bindings, and only a single view larger than one binding is cut (and counted).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "gpu/ro_pack_cap.h"
#include "gpu/ro_pack_direct.h"
#include "gpu/stage_reflection.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6::gpu;

constexpr uint64_t kKiB = 1ull << 10;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint32_t kSliceBuffer = 999;

// Buffer `id` of `bytes` holding words (id << 24) ^ index, so every word is distinct.
struct Source {
    uint32_t id;
    std::vector<uint32_t> words;
};

Source make_source(uint32_t id, uint64_t bytes) {
    Source s{id, std::vector<uint32_t>(bytes / 4u)};
    for (size_t w = 0; w < s.words.size(); ++w) {
        s.words[w] = (id << 24) ^ static_cast<uint32_t>(w);
    }
    return s;
}

const Source* find(const std::vector<Source>& sources, uint32_t id) {
    for (const Source& s : sources) {
        if (s.id == id) {
            return &s;
        }
    }
    return nullptr;
}

struct Gpu {
    std::vector<uint32_t> slice;
    ro_pack_direct::Bindings direct;
};

// Builds the plan, "allocates" the slice, runs the header write and packed copies.
Gpu run(const std::vector<ro_pack::ResolvedEntry>& entries, const std::vector<Source>& sources, uint32_t direct_n,
        ro_pack::PackPlan* plan, uint64_t max_binding = ro_pack_direct::kMaxBindingBytes) {
    ro_pack_direct::Scratch scratch;
    Gpu g;
    ro_pack_direct::build_plan(entries, direct_n, ro_pack::kDefaultMaxEntryBytes, ro_pack::kDefaultMaxSlabBytes,
                               &scratch, plan, &g.direct, max_binding);
    const ro_pack::Slice slice{kSliceBuffer, 0, plan->total_bytes};
    ro_pack::populate_slice_offsets(plan, slice);
    ro_pack_direct::fill_unused(&g.direct, direct_n, slice);
    g.slice.assign(plan->total_words, 0u);
    for (size_t i = 0; i < plan->header_words.size(); ++i) {
        g.slice[i] = plan->header_words[i];
    }
    for (const ro_pack::CopyOp& op : plan->copies) {
        const Source* src = find(sources, op.src_buffer_id);
        const size_t w0 = static_cast<size_t>(op.src_byte_offset / 4u);
        for (uint32_t i = 0; i < op.word_len; ++i) {
            g.slice[op.word_offset + i] = w0 + i < src->words.size() ? src->words[w0 + i] : 0u;
        }
    }
    return g;
}

// `pg6_ro_pack_u32(slot, word_idx)` of a stage with direct alternates.
uint32_t shader_read(const Gpu& g, const std::vector<Source>& sources, uint32_t slot, uint64_t word_idx) {
    const uint32_t base = g.slice[2u * slot + 0u];
    const uint32_t len = g.slice[2u * slot + 1u];
    if (word_idx >= (len & ~ro_pack_direct::kFlag)) {
        return 0u;
    }
    if ((len & ro_pack_direct::kFlag) == 0u) {
        return g.slice[base + word_idx];
    }
    const uint32_t j = base >> ro_pack_direct::kSlotShift;
    const ro_pack_direct::Binding& b = g.direct.b[j];
    const uint64_t i = (base & ro_pack_direct::kRelWordMask) + word_idx;
    const Source* src = find(sources, b.buffer_id);
    if (src == nullptr || i >= b.byte_size / 4u) {
        return 0xdeadbeefu;  // out of the binding: the header must never allow this
    }
    return src->words[b.byte_offset / 4u + i];
}

// The unpacked read of the original binding: the view's word, or 0 past its end.
uint32_t unpacked_read(const ro_pack::ResolvedEntry& e, const std::vector<Source>& sources, uint64_t word_idx) {
    const Source* src = find(sources, e.buffer_id);
    if (src == nullptr || word_idx >= e.src_byte_size / 4u) {
        return 0u;
    }
    return src->words[e.src_byte_offset / 4u + word_idx];
}

uint64_t mismatches(const Gpu& g, const std::vector<ro_pack::ResolvedEntry>& entries,
                    const std::vector<Source>& sources) {
    uint64_t bad = 0;
    for (uint32_t k = 0; k < entries.size(); ++k) {
        const uint64_t words = entries[k].src_byte_size / 4u;
        for (uint64_t w = 0; w <= words; ++w) {  // includes the first word past the end
            bad += shader_read(g, sources, k, w) != unpacked_read(entries[k], sources, w) ? 1u : 0u;
        }
    }
    return bad;
}

// 15 views shaped like the in-game buckets: tiny, a few KiB, 64 KiB, 1 MiB and several > 4 MiB,
// at offsets that are 4-byte but not 256-byte aligned.
void make_set(std::vector<Source>* sources, std::vector<ro_pack::ResolvedEntry>* entries) {
    const uint64_t sizes[15] = {256,      4 * kKiB, 64 * kKiB, 1 * kMiB,  12 * kMiB, 3 * kMiB,  200,     6 * kMiB,
                                16 * kKiB, 9 * kMiB, 2 * kMiB,  5 * kMiB,  128,       8 * kMiB, 512 * kKiB};
    for (uint32_t k = 0; k < 15; ++k) {
        const uint64_t offset = 4ull * (k * 7u + 1u);  // never 256-aligned
        sources->push_back(make_source(k + 1u, offset + sizes[k] + 64u));
        entries->push_back(ro_pack::ResolvedEntry{k + 1u, offset, sizes[k]});
    }
}

void test_direct_alternates_read_back_exactly_without_truncation() {
    std::vector<Source> sources;
    std::vector<ro_pack::ResolvedEntry> entries;
    make_set(&sources, &entries);
    // Like a stage with 15 packed slots and 8 free storage slots: 1 pack + 8 alternates.
    ro_pack::PackPlan plan;
    const Gpu g = run(entries, sources, 8, &plan);
    CHECK(plan.truncated_entries == 0);
    CHECK(plan.truncated_bytes == 0);
    CHECK(plan.direct_entries == 8);
    CHECK(plan.non_zero_entries == 15);
    CHECK(plan.zero_entries == 0);
    CHECK(mismatches(g, entries, sources) == 0);
    // The 8 largest views are bound in place; the packed rest stays under the 16 MiB set cap.
    uint64_t largest_packed = 0;
    for (const ro_pack::CopyOp& op : plan.copies) {
        largest_packed = std::max<uint64_t>(largest_packed, uint64_t{op.word_len} * 4u);
    }
    CHECK(largest_packed <= 1 * kMiB);
    CHECK(plan.copied_bytes < 2 * kMiB);
    // Binding count: pg6_ro_pack + 8 alternates, each 256-aligned and within one binding.
    CHECK(g.direct.count == 8);
    CHECK(1u + g.direct.count <= 16u);
    for (uint32_t j = 0; j < g.direct.count; ++j) {
        CHECK(g.direct.b[j].byte_offset % 256u == 0u);
        CHECK(g.direct.b[j].byte_size % 4u == 0u);
        CHECK(g.direct.b[j].byte_size <= ro_pack_direct::kMaxBindingBytes);
        CHECK(g.direct.b[j].byte_size >= 4u);
    }
}

void test_same_set_capped_without_alternates_truncates() {
    std::vector<Source> sources;
    std::vector<ro_pack::ResolvedEntry> entries;
    make_set(&sources, &entries);
    ro_pack::PackPlan plan;
    const Gpu g = run(entries, sources, 0, &plan);
    CHECK(plan.direct_entries == 0);
    CHECK(g.direct.count == 0);
    CHECK(plan.truncated_entries > 0);  // the old behaviour the alternates remove
    CHECK(mismatches(g, entries, sources) > 0);
}

void test_unused_alternates_bind_the_slice_and_few_views_fit() {
    std::vector<Source> sources{make_source(1, 64 * kKiB), make_source(2, 4 * kKiB)};
    std::vector<ro_pack::ResolvedEntry> entries{{1, 256, 32 * kKiB}, {0, 0, 0}, {2, 12, 1 * kKiB}};
    ro_pack::PackPlan plan;
    const Gpu g = run(entries, sources, 5, &plan);
    CHECK(plan.direct_entries == 2);
    CHECK(plan.zero_entries == 1);
    CHECK(plan.copies.empty());
    CHECK(g.direct.count == 5);
    for (uint32_t j = 2; j < 5; ++j) {
        CHECK(g.direct.b[j].buffer_id == kSliceBuffer);
    }
    CHECK(mismatches(g, entries, sources) == 0);
    // The empty slot reads 0 like an unbound view.
    CHECK(shader_read(g, sources, 1, 0) == 0u);
}

void test_only_a_view_larger_than_one_binding_is_cut() {
    // Scaled down: a 1 MiB "binding limit", one 1.5 MiB view among small ones.
    std::vector<Source> sources{make_source(1, 2 * kMiB), make_source(2, 64 * kKiB), make_source(3, 512 * kKiB)};
    std::vector<ro_pack::ResolvedEntry> entries{{1, 40, 1536 * kKiB}, {2, 0, 64 * kKiB}, {3, 0, 512 * kKiB}};
    ro_pack::PackPlan plan;
    const Gpu g = run(entries, sources, 3, &plan, 1 * kMiB);
    CHECK(plan.direct_entries == 3);
    CHECK(plan.truncated_entries == 1);
    // The cut keeps delta + words within the binding: 1 MiB minus the 40-byte delta is visible.
    CHECK(plan.truncated_bytes == 1536 * kKiB - (1 * kMiB - 40));
    CHECK(g.direct.b[0].byte_size == 1 * kMiB);
    for (uint64_t w = 0; w < (1 * kMiB - 40) / 4u; w += 997) {
        CHECK(shader_read(g, sources, 0, w) == unpacked_read(entries[0], sources, w));
    }
    CHECK(shader_read(g, sources, 0, (1 * kMiB - 40) / 4u) == 0u);  // first word past the cut
    for (uint32_t k = 1; k < 3; ++k) {
        for (uint64_t w = 0; w <= entries[k].src_byte_size / 4u; ++w) {
            CHECK(shader_read(g, sources, k, w) == unpacked_read(entries[k], sources, w));
        }
    }
}

void test_ties_pick_lower_slots_and_bindings_compare_by_range() {
    std::vector<ro_pack::ResolvedEntry> entries{{1, 0, 4096}, {2, 0, 4096}, {3, 0, 4096}};
    ro_pack_direct::Scratch scratch;
    ro_pack::PackPlan plan;
    ro_pack_direct::Bindings a;
    ro_pack_direct::build_plan(entries, 2, ro_pack::kDefaultMaxEntryBytes, ro_pack::kDefaultMaxSlabBytes, &scratch,
                               &plan, &a);
    CHECK(a.count == 2 && a.b[0].slot == 0 && a.b[1].slot == 1);
    CHECK((plan.header_words[1] & ro_pack_direct::kFlag) != 0 && (plan.header_words[5] & ro_pack_direct::kFlag) == 0);
    ro_pack_direct::Bindings b = a;
    CHECK(a == b && a.hash() == b.hash());
    b.b[1].byte_offset += 256;
    CHECK(!(a == b));
}

std::string sidecar_with_direct(const char* direct) {
    return std::string(R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
      "0x0000000000009001": {"stage": "compute",
        "bindings": [{"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": true}}],
        "ro_pack": {"group": 3, "binding": 5, "entries": [
          {"slot": 0, "kind": "read_only_storage", "min_binding_size_bytes": 0,
           "source": {"user_sgpr": 4, "table_byte_offset": 0}},
          {"slot": 1, "kind": "read_only_storage", "min_binding_size_bytes": 0,
           "source": {"user_sgpr": 4, "table_byte_offset": 32}}],
          "direct": )") +
           direct + "}}}}";
}

void test_sidecar_direct_list_parses_to_the_alternate_count() {
    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(sidecar_with_direct("[40, 41]"), &idx, &err));
    CHECK(err.empty());
    CHECK(idx.size() == 1 && idx.at(0x9001).ro_pack_direct == 2);
    CHECK(idx.at(0x9001).ro_pack_entries().size() == 2);

    StageReflectionIndex none;
    CHECK(parse_stage_reflection_json(sidecar_with_direct("[]"), &none, &err));
    CHECK(none.size() == 1 && none.at(0x9001).ro_pack_direct == 0);

    for (const char* bad : {"[41]", "[40, 42]"}) {
        StageReflectionIndex b;
        std::string e;
        parse_stage_reflection_json(sidecar_with_direct(bad), &b, &e);
        CHECK(!e.empty());  // a gap or a binding outside 40.. rejects the sidecar
    }
}

}  // namespace

void test_same_buffer_views_share_one_direct_binding() {
    // 6 non-256B-aligned views spread across one 12 MiB buffer + 2 views in a second buffer,
    // with only 2 direct alternates available: all 8 slots must be served directly with 0 copies.
    std::vector<Source> sources{make_source(7, 12 * kMiB), make_source(11, 2 * kMiB)};
    std::vector<ro_pack::ResolvedEntry> entries{
        {7, 12, 4 * kKiB},
        {7, 1 * kMiB + 28, 64 * kKiB},
        {11, 40, 128 * kKiB},
        {7, 4 * kMiB + 100, 128 * kKiB},
        {7, 8 * kMiB + 4, 256 * kKiB},
        {11, 1 * kMiB + 16, 64 * kKiB},
        {7, 11 * kMiB + 252, 64 * kKiB},
        {7, 12, 4 * kKiB},  // identical view inside the same shared buffer
    };
    ro_pack::PackPlan plan;
    const Gpu g = run(entries, sources, 2, &plan);
    CHECK(g.direct.count == 2);
    CHECK(g.direct.b[0].buffer_id == 7);
    CHECK(g.direct.b[1].buffer_id == 11);
    CHECK(g.direct.b[0].byte_offset == 0);
    CHECK(g.direct.b[0].byte_size == 11 * kMiB + 252 + 64 * kKiB);
    CHECK(plan.direct_entries == 8);
    CHECK(plan.copies.empty());
    CHECK(plan.copied_bytes == 0);
    CHECK(plan.truncated_entries == 0);
    CHECK(mismatches(g, entries, sources) == 0);
}

void test_same_buffer_exceeding_binding_limit_splits_into_windows() {
    // Two views into buffer 7 separated beyond the 1 MiB binding limit must split into two
    // non-truncating windows instead of overflowing a single binding.
    std::vector<Source> sources{make_source(7, 2 * kMiB)};
    std::vector<ro_pack::ResolvedEntry> entries{
        {7, 36, 128 * kKiB},
        {7, 1536 * kKiB + 20, 256 * kKiB},
    };
    // With 2 direct slots: both windows bind directly, zero copies, zero truncation.
    {
        ro_pack::PackPlan plan;
        const Gpu g = run(entries, sources, 2, &plan, 1 * kMiB);
        CHECK(g.direct.count == 2);
        CHECK(plan.direct_entries == 2);
        CHECK(plan.copies.empty());
        CHECK(plan.truncated_entries == 0);
        CHECK(g.direct.b[0].byte_size <= 1 * kMiB && g.direct.b[1].byte_size <= 1 * kMiB);
        CHECK(mismatches(g, entries, sources) == 0);
    }
    // With 1 direct slot: larger window (256 KiB) takes slot 0, smaller (128 KiB) packs cleanly.
    {
        ro_pack::PackPlan plan;
        const Gpu g = run(entries, sources, 1, &plan, 1 * kMiB);
        CHECK(g.direct.count == 1);
        CHECK(plan.direct_entries == 1);
        CHECK(plan.copies.size() == 1);
        CHECK(plan.truncated_entries == 0);
        CHECK(g.direct.b[0].byte_offset == 1536 * kKiB);
        CHECK(mismatches(g, entries, sources) == 0);
    }
}

void test_direct_header_encodes_28bit_rel_word_offset_at_high_slot() {
    // 15 distinct buffers so the smallest (buffer 15, two views spanning 174 MiB) lands on j = 14
    // (the highest 4-bit slot index), exercising both high j and large 28-bit rel_word_offset.
    std::vector<ro_pack::ResolvedEntry> entries;
    for (uint32_t i = 0; i < 14; ++i) {
        entries.push_back(ro_pack::ResolvedEntry{i + 1u, 0, (300ull - i) * kMiB});
    }
    constexpr uint64_t kSecondOff = 174ull * kMiB + 12ull;
    entries.push_back(ro_pack::ResolvedEntry{15u, 256ull, 64ull * kKiB});
    entries.push_back(ro_pack::ResolvedEntry{15u, kSecondOff, 64ull * kKiB});

    ro_pack_direct::Scratch scratch;
    ro_pack::PackPlan plan;
    ro_pack_direct::Bindings out;
    ro_pack_direct::build_plan(entries, ro_pack_direct::kMaxDirect, ro_pack::kDefaultMaxEntryBytes,
                               ro_pack::kDefaultMaxSlabBytes, &scratch, &plan, &out);
    CHECK(out.count == ro_pack_direct::kMaxDirect);
    CHECK(out.b[14].buffer_id == 15u);
    CHECK(out.b[14].byte_offset == 256ull);
    CHECK(plan.direct_entries == 16u);
    CHECK(plan.copies.empty());
    CHECK(plan.truncated_entries == 0u);

    const uint32_t hdr_base = plan.header_words[15u * 2u + 0u];
    const uint32_t hdr_len = plan.header_words[15u * 2u + 1u];
    CHECK((hdr_len & ro_pack_direct::kFlag) != 0u);
    CHECK((hdr_len & ~ro_pack_direct::kFlag) == (64u * kKiB) / 4u);
    CHECK((hdr_base >> ro_pack_direct::kSlotShift) == 14u);
    CHECK((hdr_base & ro_pack_direct::kRelWordMask) == static_cast<uint32_t>((kSecondOff - 256ull) / 4ull));
}

int main() {
    test_sidecar_direct_list_parses_to_the_alternate_count();
    test_direct_alternates_read_back_exactly_without_truncation();
    test_same_set_capped_without_alternates_truncates();
    test_unused_alternates_bind_the_slice_and_few_views_fit();
    test_only_a_view_larger_than_one_binding_is_cut();
    test_ties_pick_lower_slots_and_bindings_compare_by_range();
    test_same_buffer_views_share_one_direct_binding();
    test_same_buffer_exceeding_binding_limit_splits_into_windows();
    test_direct_header_encodes_28bit_rel_word_offset_at_high_slot();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_ro_pack_direct: ok\n");
    return 0;
}

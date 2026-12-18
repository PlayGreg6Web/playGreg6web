// ro_pack size caps (#2419, gpu/ro_pack_cap.h): a CPU model packs synthetic views the way the GPU
// copy pass does and reads them back the way the translated shader does (`pg6_ro_pack_u32`: header
// offset + bounds check against the copied length). Capped, a view past 4 MiB (or a set past the
// 16 MiB slab) reads 0 after the cut and is counted truncated; uncapped, every word reads back equal
// to its source, nothing is truncated, and the set still fits one baseline-sized binding.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "gpu/ro_pack_cap.h"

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

constexpr uint64_t kMiB = 1ull << 20;

struct Source {
    uint32_t id;
    std::vector<uint32_t> words;
};

// Buffer i holds words (i << 24) ^ index, so every word of every buffer is distinct.
Source make_source(uint32_t id, uint64_t bytes) {
    Source s{id, std::vector<uint32_t>(bytes / 4u)};
    for (size_t w = 0; w < s.words.size(); ++w) {
        s.words[w] = (id << 24) ^ static_cast<uint32_t>(w);
    }
    return s;
}

// The packed slice after the header write and the per-entry copies.
std::vector<uint32_t> run_pack(const ro_pack::PackPlan& plan, const std::vector<Source>& sources) {
    std::vector<uint32_t> slice(plan.total_words, 0u);
    for (size_t i = 0; i < plan.header_words.size(); ++i) {
        slice[i] = plan.header_words[i];
    }
    for (const ro_pack::CopyOp& op : plan.copies) {
        const Source* src = nullptr;
        for (const Source& s : sources) {
            if (s.id == op.src_buffer_id) {
                src = &s;
            }
        }
        const size_t src_word = static_cast<size_t>(op.src_byte_offset / 4u);
        for (uint32_t i = 0; i < op.word_len; ++i) {
            slice[op.word_offset + i] = src_word + i < src->words.size() ? src->words[src_word + i] : 0u;
        }
    }
    return slice;
}

// `pg6_ro_pack_u32(slot, word_idx)` from the translated shader.
uint32_t shader_read(const std::vector<uint32_t>& slice, uint32_t slot, uint64_t word_idx) {
    const uint32_t off = slice[2u * slot + 0u];
    const uint32_t len = slice[2u * slot + 1u];
    return word_idx < len ? slice[off + word_idx] : 0u;
}

// Words of slot `k` whose shader read differs from the source view.
uint64_t mismatches(const std::vector<uint32_t>& slice, const std::vector<ro_pack::ResolvedEntry>& entries,
                    const std::vector<Source>& sources, uint32_t k) {
    const ro_pack::ResolvedEntry& e = entries[k];
    const Source* src = nullptr;
    for (const Source& s : sources) {
        if (s.id == e.buffer_id) {
            src = &s;
        }
    }
    uint64_t bad = 0;
    const uint64_t first = e.src_byte_offset / 4u;
    for (uint64_t w = 0; w < e.src_byte_size / 4u; ++w) {
        if (shader_read(slice, k, w) != src->words[first + w]) {
            ++bad;
        }
    }
    return bad;
}

// 15 views like an in-game compute set: small constants, mid-size views, and three big ones.
struct Scene {
    std::vector<Source> sources;
    std::vector<ro_pack::ResolvedEntry> entries;
};

Scene make_scene() {
    Scene s;
    const uint64_t sizes[] = {256, 64, 4096, 1024, 65536, 256 * 1024, 1 * kMiB, 3 * kMiB,
                              6 * kMiB, 20 * kMiB, 512, 2 * kMiB, 9 * kMiB, 128, 32768};
    uint32_t id = 1;
    for (const uint64_t bytes : sizes) {
        s.sources.push_back(make_source(id, bytes + 512u));
        s.entries.push_back(ro_pack::ResolvedEntry{id, 256u, bytes});  // view starts 256 B into its buffer
        ++id;
    }
    return s;
}

void test_capped_truncates() {
    ro_pack::set_uncapped(false);
    const Scene s = make_scene();
    ro_pack::PackPlan plan;
    ro_pack::build_pack_plan(s.entries, &plan, ro_pack::entry_cap_bytes(),
                             ro_pack::set_cap_bytes(ro_pack::kDefaultMaxSlabBytes));
    CHECK(plan.over_default_entries == 3u);  // 6, 20 and 9 MiB
    CHECK(plan.truncated_entries >= 3u);
    CHECK(plan.truncated_bytes > 0u);
    CHECK(plan.total_bytes <= ro_pack::kDefaultMaxSlabBytes);
    const std::vector<uint32_t> slice = run_pack(plan, s.sources);
    uint64_t bad = 0;
    for (uint32_t k = 0; k < s.entries.size(); ++k) {
        bad += mismatches(slice, s.entries, s.sources, k);
    }
    CHECK(bad * 4u == plan.truncated_bytes);  // every lost byte is a word the shader reads as 0
    // A read past 4 MiB of the 6 MiB view (slot 8) sees 0 instead of the source word.
    CHECK(shader_read(slice, 8u, (4u * kMiB) / 4u + 1u) == 0u);
}

void test_uncapped_reads_match() {
    ro_pack::set_uncapped(true);
    const Scene s = make_scene();
    ro_pack::PackPlan plan;
    ro_pack::build_pack_plan(s.entries, &plan, ro_pack::entry_cap_bytes(),
                             ro_pack::set_cap_bytes(ro_pack::kDefaultMaxSlabBytes));
    CHECK(plan.truncated_entries == 0u);
    CHECK(plan.truncated_bytes == 0u);
    CHECK(plan.non_zero_entries == s.entries.size());
    CHECK(plan.copied_bytes == plan.view_bytes);
    // Still one binding, within the baseline maxStorageBufferBindingSize.
    CHECK(plan.total_bytes <= ro_pack::kUncappedSetBytes);
    const std::vector<uint32_t> slice = run_pack(plan, s.sources);
    for (uint32_t k = 0; k < s.entries.size(); ++k) {
        CHECK(mismatches(slice, s.entries, s.sources, k) == 0u);
    }
    // The device's pool hands out a slice that large only in this mode.
    const ro_pack::PoolConfig base{};
    uint32_t next_id = 100;
    auto alloc = [&]() { return next_id++; };
    auto create = [](uint32_t, uint64_t) {};
    ro_pack::MegaBufferPool capped_pool(base);
    CHECK(!capped_pool.allocate_slice(plan.total_bytes, alloc, create, nullptr).valid());
    ro_pack::MegaBufferPool pool(ro_pack::effective_pool_config(base));
    CHECK(pool.config().max_total_bytes == ro_pack::kUncappedSetBytes);
    const ro_pack::Slice slice_ref = pool.allocate_slice(plan.total_bytes, alloc, create, nullptr);
    CHECK(slice_ref.valid());
    CHECK(slice_ref.byte_size >= plan.total_bytes);
    // Even after smaller slices populate the pool, a full kUncappedSetBytes (128 MiB) set still fits.
    const ro_pack::Slice max_slice = pool.allocate_slice(ro_pack::kUncappedSetBytes, alloc, create, nullptr);
    CHECK(max_slice.valid());
    CHECK(max_slice.byte_size == ro_pack::kUncappedSetBytes);
    ro_pack::set_uncapped(false);
}

void test_small_sets_unchanged() {
    // A set under both caps packs identically in both modes.
    std::vector<ro_pack::ResolvedEntry> entries;
    for (uint32_t i = 1; i <= 15; ++i) {
        entries.push_back(ro_pack::ResolvedEntry{i, 16u * i, 4096u * i});
    }
    ro_pack::PackPlan a;
    ro_pack::PackPlan b;
    ro_pack::set_uncapped(false);
    ro_pack::build_pack_plan(entries, &a, ro_pack::entry_cap_bytes(), ro_pack::set_cap_bytes(ro_pack::kDefaultMaxSlabBytes));
    ro_pack::set_uncapped(true);
    ro_pack::build_pack_plan(entries, &b, ro_pack::entry_cap_bytes(), ro_pack::set_cap_bytes(ro_pack::kDefaultMaxSlabBytes));
    ro_pack::set_uncapped(false);
    CHECK(a.header_words == b.header_words);
    CHECK(a.copies.size() == b.copies.size());
    CHECK(a.total_bytes == b.total_bytes);
    CHECK(a.truncated_entries == 0u && b.truncated_entries == 0u);
}

void test_over_binding_limit_still_counted() {
    // A view past the baseline binding size cannot fit one binding: cut and counted even uncapped.
    ro_pack::set_uncapped(true);
    const std::vector<ro_pack::ResolvedEntry> entries = {{1u, 0u, 64u}, {2u, 0u, 200u * kMiB}};
    ro_pack::PackPlan plan;
    ro_pack::build_pack_plan(entries, &plan, ro_pack::entry_cap_bytes(), ro_pack::set_cap_bytes(ro_pack::kDefaultMaxSlabBytes));
    CHECK(plan.truncated_entries == 1u);
    CHECK(plan.total_bytes <= ro_pack::kUncappedSetBytes);
    // Unbound and empty slots are not truncation.
    const std::vector<ro_pack::ResolvedEntry> empty = {{0u, 0u, 0u}, {3u, 0u, 0u}, {4u, 0u, 2u}};
    ro_pack::build_pack_plan(empty, &plan, ro_pack::entry_cap_bytes(), ro_pack::set_cap_bytes(ro_pack::kDefaultMaxSlabBytes));
    CHECK(plan.truncated_entries == 0u);
    CHECK(plan.zero_entries == 3u);
    ro_pack::set_uncapped(false);
}

void test_report_window() {
    CHECK(ro_pack::report_window(10).empty());  // arms
    ro_pack::PackPlan plan;
    const std::vector<ro_pack::ResolvedEntry> entries = {{1u, 0u, 64u}, {2u, 0u, 6u * kMiB}};
    ro_pack::build_pack_plan(entries, &plan, ro_pack::entry_cap_bytes(), ro_pack::kDefaultMaxSlabBytes);
    ro_pack::note_plan(plan);
    ro_pack::note_plan(plan);
    const std::string line = ro_pack::report_window(12);
    CHECK(line.find("[ro_pack] presents=2 mode=capped") == 0u);
    CHECK(line.find("sets=1 entries=2") != std::string::npos);
    CHECK(line.find("truncated=1 truncated_mb=2.0") != std::string::npos);
    CHECK(line.find("over4m=1 over4m_mb=6.0") != std::string::npos);
    CHECK(line.find("window_max_entry_mb=6.0") != std::string::npos);
    CHECK(ro_pack::report_window(13).find("sets=0 entries=0") != std::string::npos);
}

}  // namespace

void test_within_set_span_dedup_identical_and_contained() {
    ro_pack::set_uncapped(false);
    const std::vector<Source> sources = {make_source(10u, 4096u), make_source(11u, 4096u)};

    // Identical, contained-after, contained-before, transitive containment, and distinct-buffer views.
    const std::vector<ro_pack::ResolvedEntry> entries = {
        {10u, 300u, 64u},   // slot 0: contained BEFORE larger slot 2 ([256, 768)), non-16B-aligned delta
        {10u, 280u, 120u},  // slot 1: transitively contained in slot 2
        {10u, 256u, 512u},  // slot 2: maximal owner for buffer 10 [256, 768)
        {10u, 256u, 512u},  // slot 3: exact duplicate of slot 2
        {10u, 516u, 128u},  // slot 4: contained AFTER larger slot 2
        {11u, 256u, 512u},  // slot 5: same offset/len in a DIFFERENT buffer -> must NOT alias slot 2
        {10u, 900u, 64u},   // slot 6: disjoint span in buffer 10 -> own copy
    };
    ro_pack::PackPlan plan;
    ro_pack::build_pack_plan(entries, &plan);
    CHECK(plan.non_zero_entries == 7u);
    CHECK(plan.zero_entries == 0u);
    CHECK(plan.truncated_entries == 0u);
    CHECK(plan.copies.size() == 3u);  // only slots 2, 5, and 6
    CHECK(plan.copies[0].entry_index == 2u && plan.copies[1].entry_index == 5u && plan.copies[2].entry_index == 6u);
    CHECK(plan.copied_bytes == 512u + 512u + 64u);
    // Aliased offsets match their relative word offsets inside slot 2's copy.
    const uint32_t owner_word = plan.header_words[2u * 2u + 0u];
    CHECK(plan.header_words[0u * 2u + 0u] == owner_word + (300u - 256u) / 4u);
    CHECK(plan.header_words[1u * 2u + 0u] == owner_word + (280u - 256u) / 4u);
    CHECK(plan.header_words[3u * 2u + 0u] == owner_word);
    CHECK(plan.header_words[4u * 2u + 0u] == owner_word + (516u - 256u) / 4u);

    const std::vector<uint32_t> slice = run_pack(plan, sources);
    for (uint32_t k = 0; k < entries.size(); ++k) {
        CHECK(mismatches(slice, entries, sources, k) == 0u);
    }

    // Clamping interaction: if max_entry_bytes clamps slot 0 to [0, 256), slot 1 ([200, 328)) extends
    // past the clamped range and must NOT falsely alias into slot 0.
    const std::vector<ro_pack::ResolvedEntry> clamped_entries = {
        {10u, 0u, 512u},    // clamped to [0, 256)
        {10u, 200u, 128u},  // [200, 328) -> NOT contained in [0, 256)
        {10u, 64u, 128u},   // [64, 192)  -> IS contained in [0, 256)
    };
    ro_pack::PackPlan clamped_plan;
    ro_pack::build_pack_plan(clamped_entries, &clamped_plan, /*max_entry_bytes=*/256u, ro_pack::kDefaultMaxSlabBytes);
    CHECK(clamped_plan.copies.size() == 2u);
    CHECK(clamped_plan.copies[0].entry_index == 0u && clamped_plan.copies[1].entry_index == 1u);
    CHECK(clamped_plan.truncated_entries == 1u && clamped_plan.truncated_bytes == 256u);
    const std::vector<uint32_t> clamped_slice = run_pack(clamped_plan, sources);
    CHECK(mismatches(clamped_slice, clamped_entries, sources, 1u) == 0u);
    CHECK(mismatches(clamped_slice, clamped_entries, sources, 2u) == 0u);
}

int main() {
    test_capped_truncates();
    test_uncapped_reads_match();
    test_small_sets_unchanged();
    test_over_binding_limit_still_counted();
    test_report_window();
    test_within_set_span_dedup_identical_and_contained();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_ro_pack_cap: ok\n");
    return 0;
}

// Unit tests for Wave 6B: Multi-Command Batched Indirect Clamp Kernel Core (#2419).
// Verifies:
//   1. WGSL storage/uniform POD struct size, alignment, and member offsets.
//   2. BatchedClampAccumulator batching, 64-entry capacity boundary, key/buffer mismatch flush
//      trigger, O(1) clear/reuse, exact binary serialization, and noexcept/zero-alloc guarantees.
//   3. WGSL generation for Draw (0), DrawIndexed (1), Dispatch (2), DispatchMesh (3),
//      DrawRectListExpanded (4), DispatchSplit (5), and generic EXPECT_KIND.
//   4. Bit-for-bit CPU reference parity between batched and single-command indirect clamp
//      semantics across all edge cases (count==0, count-buffer clamping, OOB src/count, overflow
//      clamps, Dispatch zero-dim canonicalization and >65535 / >MAX_GROUPS clamping, and 64-entry
//      end-to-end serialized batches).
#include "gpu/indirect_clamp_batch_kernel.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace bridge = playgta6::gpu::bridge;

namespace {

// ---- 1. Compile-time WGSL storage/uniform layout checks ----

static_assert(bridge::kMaxBatchedClampEntries == 64u);
static_assert(sizeof(bridge::BatchedClampEntry) == 32u);
static_assert(alignof(bridge::BatchedClampEntry) == 16u);
static_assert(sizeof(bridge::BatchedClampEntry) % 16u == 0u);
static_assert(std::is_trivially_copyable_v<bridge::BatchedClampEntry>);
static_assert(std::is_standard_layout_v<bridge::BatchedClampEntry>);
static_assert(offsetof(bridge::BatchedClampEntry, src_word_offset) == 0u);
static_assert(offsetof(bridge::BatchedClampEntry, dst_word_offset) == 4u);
static_assert(offsetof(bridge::BatchedClampEntry, count_word_offset) == 8u);
static_assert(offsetof(bridge::BatchedClampEntry, max_count) == 12u);
static_assert(offsetof(bridge::BatchedClampEntry, stride_words) == 16u);
static_assert(offsetof(bridge::BatchedClampEntry, index_limit) == 20u);
static_assert(offsetof(bridge::BatchedClampEntry, group_limit) == 24u);
static_assert(offsetof(bridge::BatchedClampEntry, flags) == 28u);

static_assert(sizeof(bridge::BatchedClampHeader) == 16u);
static_assert(alignof(bridge::BatchedClampHeader) == 16u);
static_assert(std::is_trivially_copyable_v<bridge::BatchedClampHeader>);
static_assert(std::is_standard_layout_v<bridge::BatchedClampHeader>);
static_assert(offsetof(bridge::BatchedClampHeader, entry_count) == 0u);
static_assert(offsetof(bridge::BatchedClampHeader, kind) == 4u);
static_assert(offsetof(bridge::BatchedClampHeader, batch_flags) == 8u);
static_assert(offsetof(bridge::BatchedClampHeader, reserved) == 12u);

static_assert(sizeof(bridge::BatchedClampParams) == 2064u);
static_assert(alignof(bridge::BatchedClampParams) == 16u);
static_assert(std::is_trivially_copyable_v<bridge::BatchedClampParams>);
static_assert(std::is_standard_layout_v<bridge::BatchedClampParams>);
static_assert(offsetof(bridge::BatchedClampParams, header) == 0u);
static_assert(offsetof(bridge::BatchedClampParams, entries) == 16u);
static_assert(bridge::kBatchedClampMinParamsBytes == 48u);

// Zero-alloc structural guarantee: inline fixed storage, trivially copyable, noexcept hot methods.
static_assert(std::is_trivially_copyable_v<bridge::BatchedClampAccumulator>);
static_assert(noexcept(std::declval<bridge::BatchedClampAccumulator&>().can_append(bridge::BatchedClampKey{})));
static_assert(noexcept(std::declval<bridge::BatchedClampAccumulator&>().append(
    bridge::BatchedClampKey{}, bridge::BatchedClampEntry{})));
static_assert(noexcept(std::declval<bridge::BatchedClampAccumulator&>().clear()));
static_assert(noexcept(std::declval<const bridge::BatchedClampAccumulator&>().write_bytes(nullptr, 0u)));

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_indirect_clamp_batched_kernel.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// ---- Lexical WGSL helpers ----

bool wgsl_delimiters_balanced(std::string_view src) {
    int braces = 0;
    int parens = 0;
    int brackets = 0;
    bool in_line_comment = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        if (in_line_comment) {
            if (c == '\n') {
                in_line_comment = false;
            }
            continue;
        }
        if (c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
            in_line_comment = true;
            ++i;
            continue;
        }
        switch (c) {
        case '{': ++braces; break;
        case '}':
            if (--braces < 0) return false;
            break;
        case '(': ++parens; break;
        case ')':
            if (--parens < 0) return false;
            break;
        case '[': ++brackets; break;
        case ']':
            if (--brackets < 0) return false;
            break;
        default: break;
        }
    }
    return braces == 0 && parens == 0 && brackets == 0;
}

std::string_view slice_between(std::string_view src, std::string_view start_tok, std::string_view end_tok) {
    const size_t a = src.find(start_tok);
    if (a == std::string_view::npos) {
        return {};
    }
    const size_t b = src.find(end_tok, a + start_tok.size());
    if (b == std::string_view::npos) {
        return {};
    }
    return src.substr(a, b - a);
}

// ---- 2. BatchedClampAccumulator tests ----

void test_accumulator_batching_and_capacity() {
    bridge::BatchedClampAccumulator acc;
    CHECK(acc.empty());
    CHECK(!acc.full());
    CHECK(acc.size() == 0u);
    CHECK(acc.capacity() == 64u);
    CHECK(acc.remaining() == 64u);
    CHECK(acc.serialized_bytes() == 0u);
    CHECK(acc.dispatch_workgroups_x() == 0u);

    std::array<uint8_t, sizeof(bridge::BatchedClampParams)> buf{};
    CHECK(acc.write_bytes(buf.data(), buf.size()) == 0u);

    const bridge::BatchedClampKey key{bridge::kBatchedClampKindDispatch, 101u, 102u, 103u};
    CHECK(acc.can_append(key));
    CHECK(acc.can_append(key.kind, key.src_buffer, key.count_buffer, key.dst_buffer));

    for (uint32_t i = 0; i < bridge::kMaxBatchedClampEntries; ++i) {
        CHECK(acc.can_append(key));
        const auto entry = bridge::make_batched_clamp_entry(
            /*src_word_offset=*/i * 4u,
            /*dst_word_offset=*/i * 64u,
            /*max_count=*/1u,
            /*stride_words=*/3u,
            /*count_word_offset=*/i,
            /*has_count=*/(i & 1u) != 0u,
            /*index_limit=*/0xFFFFFFFFu,
            /*group_limit=*/bridge::kBatchedClampMaxDim);
        CHECK(acc.append(key, entry));
        CHECK(acc.size() == i + 1u);
        CHECK(acc.remaining() == bridge::kMaxBatchedClampEntries - (i + 1u));
        CHECK(acc.dispatch_workgroups_x() == 1u);
        CHECK(acc.serialized_bytes() == 16u + static_cast<size_t>(i + 1u) * 32u);
    }

    CHECK(acc.full());
    CHECK(!acc.empty());
    CHECK(acc.size() == 64u);
    CHECK(acc.remaining() == 0u);
    CHECK(acc.serialized_bytes() == sizeof(bridge::BatchedClampParams));
    CHECK(!acc.can_append(key));

    // 65th append must be rejected cleanly without corrupting entry 63.
    const auto overflow_entry = bridge::make_batched_clamp_entry(999u, 888u, 1u, 3u);
    CHECK(!acc.append(key, overflow_entry));
    CHECK(acc.size() == 64u);
    CHECK(acc.entry(63u).src_word_offset == 63u * 4u);
    CHECK(acc.entry(63u).dst_word_offset == 63u * 64u);
    CHECK(acc.stats().batches_started == 1u);
    CHECK(acc.stats().entries_appended == 64u);
    CHECK(acc.stats().rejected_full == 1u);
    CHECK(acc.stats().rejected_key_mismatch == 0u);

    // Undersized / null write_bytes must fail safely with 0.
    CHECK(acc.write_bytes(nullptr, buf.size()) == 0u);
    CHECK(acc.write_bytes(buf.data(), sizeof(bridge::BatchedClampParams) - 1u) == 0u);

    // Exact-size write_bytes must serialize header + all 64 entries verbatim.
    const size_t written = acc.write_bytes(buf.data(), buf.size(), /*batch_flags=*/0xA5u);
    CHECK(written == sizeof(bridge::BatchedClampParams));

    bridge::BatchedClampParams decoded{};
    std::memcpy(&decoded, buf.data(), sizeof(decoded));
    CHECK(decoded.header.entry_count == 64u);
    CHECK(decoded.header.kind == bridge::kBatchedClampKindDispatch);
    CHECK(decoded.header.batch_flags == 0xA5u);
    CHECK(decoded.header.reserved == 0u);
    for (uint32_t i = 0; i < 64u; ++i) {
        CHECK(decoded.entries[i].src_word_offset == i * 4u);
        CHECK(decoded.entries[i].dst_word_offset == i * 64u);
        CHECK(decoded.entries[i].max_count == 1u);
        CHECK(decoded.entries[i].stride_words == 3u);
        if ((i & 1u) != 0u) {
            CHECK(decoded.entries[i].flags == bridge::kBatchedClampFlagHasCount);
            CHECK(decoded.entries[i].count_word_offset == i);
        } else {
            CHECK(decoded.entries[i].flags == 0u);
            CHECK(decoded.entries[i].count_word_offset == bridge::kBatchedClampNoCountWord);
        }
    }

    const bridge::BatchedClampParams snap = acc.snapshot_params(/*batch_flags=*/0xA5u);
    CHECK(std::memcmp(&snap, &decoded, sizeof(snap)) == 0);
}

void test_accumulator_key_mismatch_and_reset() {
    bridge::BatchedClampAccumulator acc;
    const bridge::BatchedClampKey base{bridge::kBatchedClampKindDraw, 10u, 20u, 30u};
    const auto e0 = bridge::make_batched_clamp_entry(0u, 16u, 1u, 4u);
    CHECK(acc.append(base, e0));
    CHECK(acc.size() == 1u);

    // Differing kind, src_buffer, count_buffer, or dst_buffer must all trigger flush (return false).
    const bridge::BatchedClampKey diff_kind{bridge::kBatchedClampKindDrawIndexed, 10u, 20u, 30u};
    const bridge::BatchedClampKey diff_src{bridge::kBatchedClampKindDraw, 11u, 20u, 30u};
    const bridge::BatchedClampKey diff_cnt{bridge::kBatchedClampKindDraw, 10u, 0u, 30u};
    const bridge::BatchedClampKey diff_dst{bridge::kBatchedClampKindDraw, 10u, 20u, 31u};

    for (const auto& k : {diff_kind, diff_src, diff_cnt, diff_dst}) {
        CHECK(!acc.can_append(k));
        CHECK(!acc.append(k, bridge::make_batched_clamp_entry(4u, 32u, 1u, 4u)));
    }
    CHECK(acc.size() == 1u);
    CHECK(acc.stats().rejected_key_mismatch == 4u);

    // Partial batch serialization writes compact 16 + 2 * 32 = 80 bytes.
    const auto e1 = bridge::make_batched_clamp_entry(8u, 48u, 2u, 4u);
    CHECK(acc.append(base.kind, base.src_buffer, base.count_buffer, base.dst_buffer, e1));
    CHECK(acc.size() == 2u);
    CHECK(acc.serialized_bytes() == 80u);

    std::array<uint8_t, 80u> compact{};
    CHECK(acc.write_bytes(compact.data(), compact.size()) == 80u);
    bridge::BatchedClampHeader hdr{};
    bridge::BatchedClampEntry out_entries[2]{};
    std::memcpy(&hdr, compact.data(), sizeof(hdr));
    std::memcpy(out_entries, compact.data() + sizeof(hdr), sizeof(out_entries));
    CHECK(hdr.entry_count == 2u);
    CHECK(hdr.kind == bridge::kBatchedClampKindDraw);
    CHECK(out_entries[0].dst_word_offset == 16u);
    CHECK(out_entries[1].dst_word_offset == 48u);
    CHECK(out_entries[1].max_count == 2u);

    // snapshot_params zero-pads unused tail entries even after reuse.
    const bridge::BatchedClampParams snap = acc.snapshot_params();
    CHECK(snap.header.entry_count == 2u);
    CHECK(snap.entries[2].src_word_offset == 0u);
    CHECK(snap.entries[2].dst_word_offset == 0u);
    CHECK(snap.entries[2].flags == 0u);

    // O(1) clear allows immediate reuse with a completely different key.
    acc.clear();
    CHECK(acc.empty());
    CHECK(acc.size() == 0u);
    CHECK(acc.stats().clears == 1u);
    CHECK(acc.can_append(diff_kind));
    CHECK(acc.append(diff_kind, bridge::make_batched_clamp_entry(12u, 64u, 1u, 5u)));
    CHECK(acc.size() == 1u);
    CHECK(acc.key() == diff_kind);
    CHECK(acc.stats().batches_started == 2u);
    CHECK(acc.stats().entries_appended == 3u);

    // Clear on already-empty accumulator does not bump clear count.
    acc.clear();
    acc.clear();
    CHECK(acc.stats().clears == 2u);

    acc.reset_stats();
    CHECK(acc.stats().batches_started == 0u);
    CHECK(acc.stats().entries_appended == 0u);
    CHECK(acc.stats().rejected_full == 0u);
    CHECK(acc.stats().rejected_key_mismatch == 0u);
    CHECK(acc.stats().clears == 0u);
}

// ---- 3. WGSL generation tests ----

void verify_wgsl_common(const std::string& wgsl, uint32_t expected_kind, bool is_generic) {
    CHECK(!wgsl.empty());
    CHECK(wgsl_delimiters_balanced(wgsl));
    if (is_generic) {
        CHECK(wgsl.find("const EXPECT_KIND: u32 = 0xFFFFFFFFu;") != std::string::npos);
    } else {
        CHECK(wgsl.find("const EXPECT_KIND: u32 = " + std::to_string(expected_kind) + "u;") != std::string::npos);
        CHECK(wgsl.find("const EXPECT_KIND: u32 = 0xFFFFFFFFu;") == std::string::npos);
    }

    // Required WGSL bindings and types (Naga + Tint standard WebGPU WGSL, no extensions).
    CHECK(wgsl.find("enable ") == std::string::npos);
    CHECK(wgsl.find("struct BatchedClampEntry") != std::string::npos);
    CHECK(wgsl.find("struct BatchedClampParams") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(0) var<storage, read> params: BatchedClampParams;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(1) var<storage, read> src: array<u32>;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(2) var<storage, read> cnt: array<u32>;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(3) var<storage, read_write> dst: array<u32>;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;") != std::string::npos);

    // Workgroup size, entry point, and bounds guards.
    CHECK(wgsl.find("@compute @workgroup_size(64)") != std::string::npos);
    CHECK(wgsl.find("fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>)") != std::string::npos);
    CHECK(wgsl.find("if (idx >= params.entry_count || idx >= arrayLength(&params.entries))") != std::string::npos);
    CHECK(wgsl.find("let e = params.entries[idx];") != std::string::npos);
    CHECK(wgsl.find("if ((e.flags & FLAG_HAS_COUNT) != 0u)") != std::string::npos);

    // Exact clamp constants and expressions.
    CHECK(wgsl.find("const MAX_DRAW_WORK: u32 = 67108864u;") != std::string::npos);
    CHECK(wgsl.find("const MAX_GROUPS: u32 = 262144u;") != std::string::npos);
    CHECK(wgsl.find("const MAX_DIM: u32 = 65535u;") != std::string::npos);
    CHECK(wgsl.find("fn cut_instances(per_instance: u32, instances: u32) -> u32") != std::string::npos);
    CHECK(wgsl.find("let vertices = min(src[base], MAX_DRAW_WORK);") != std::string::npos);
    CHECK(wgsl.find("if (first < e.index_limit)") != std::string::npos);
    CHECK(wgsl.find("indices = min(src[base], e.index_limit - first);") != std::string::npos);
    CHECK(wgsl.find("var x = min(rx, e.group_limit);") != std::string::npos);

    // Zero-dimension canonicalization happens before note_dispatch in kind == 2.
    const std::string_view k2 = slice_between(wgsl, "else if (kind == 2u)", "else if (kind == 3u)");
    CHECK(!k2.empty());
    const size_t zero_if = k2.find("if (x == 0u || y == 0u || z == 0u)");
    const size_t else_tok = k2.find("} else {", zero_if);
    const size_t note_call = k2.find("note_dispatch(rx, ry, rz, x, y, z, shader_tag);", zero_if);
    CHECK(zero_if != std::string_view::npos);
    CHECK(else_tok != std::string_view::npos && zero_if < else_tok);
    CHECK(note_call != std::string_view::npos && else_tok < note_call);
}

void test_wgsl_generation_all_kinds() {
    verify_wgsl_common(bridge::indirect_clamp_batched_wgsl(), bridge::kBatchedClampKindAny, /*is_generic=*/true);
    for (uint32_t kind : {bridge::kBatchedClampKindDraw,
                          bridge::kBatchedClampKindDrawIndexed,
                          bridge::kBatchedClampKindDispatch,
                          bridge::kBatchedClampKindDispatchMesh,
                          bridge::kBatchedClampKindDrawRectListExpanded,
                          bridge::kBatchedClampKindDispatchSplit,
                          bridge::kBatchedClampKindDrawIndexedRectListExpanded}) {
        verify_wgsl_common(bridge::indirect_clamp_batched_wgsl_for_kind(kind), kind, /*is_generic=*/false);
    }
    const std::string generic_wgsl = bridge::indirect_clamp_batched_wgsl();
    CHECK(generic_wgsl.find("const MAX_BOGUS_DIM: u32 = 16777216u;") != std::string::npos);
    CHECK(generic_wgsl.find("else if (kind == 6u)") != std::string::npos);

    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDraw) == 4u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDrawIndexed) == 5u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDispatch) == 3u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDispatchMesh) == 7u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDrawRectListExpanded) == 4u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDrawIndexedRectListExpanded) == 4u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDispatchSplit, 0u) == 64u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDispatchSplit, 4u) == 256u);
    CHECK(bridge::batched_clamp_output_words(bridge::kBatchedClampKindDispatchSplit, 99u) == 32u * 64u);
}

// ---- 4. CPU reference models: single-command (indirect_clamp_wgsl) vs batched ----

struct ClampStats {
    uint32_t oversize = 0u;
    uint32_t max_x = 0u;
    uint32_t dropped = 0u;
    uint32_t split = 0u;

    bool operator==(const ClampStats& o) const noexcept = default;
};

uint32_t ref_cut_instances(uint32_t per_instance, uint32_t instances) {
    if (per_instance == 0u || instances <= bridge::kBatchedClampMaxDrawWork / per_instance) {
        return instances;
    }
    return std::max(bridge::kBatchedClampMaxDrawWork / per_instance, 1u);
}

void ref_note_dispatch(uint32_t x, uint32_t y, uint32_t z, uint32_t gx, uint32_t gy, uint32_t gz, ClampStats& st) {
    if (x == 0u || y == 0u || z == 0u) {
        return;
    }
    if (x > bridge::kBatchedClampMaxDim || y > bridge::kBatchedClampMaxDim || z > bridge::kBatchedClampMaxDim) {
        ++st.oversize;
        st.max_x = std::max(st.max_x, x);
    }
    if (gx < x || gy < y || gz < z) {
        ++st.dropped;
    }
}

void ref_split_dispatch(std::vector<uint32_t>& dst,
                        uint32_t out,
                        uint32_t rx,
                        uint32_t ry,
                        uint32_t rz,
                        uint32_t slots,
                        ClampStats& st) {
    uint32_t x = std::min(rx, slots * bridge::kBatchedClampMaxDim);
    uint32_t y = std::min(ry, bridge::kBatchedClampMaxDim);
    uint32_t z = std::min(rz, bridge::kBatchedClampMaxDim);
    if (x == 0u || y == 0u || z == 0u) {
        x = 0u;
        y = 1u;
        z = 1u;
    } else {
        if (x > bridge::kBatchedClampMaxSplitGroups / (y * z)) {
            x = std::max(bridge::kBatchedClampMaxSplitGroups / (y * z), 1u);
        }
        ref_note_dispatch(rx, ry, rz, x, y, z, st);
        if (x > bridge::kBatchedClampMaxDim) {
            ++st.split;
        }
    }
    const uint32_t dst_len = static_cast<uint32_t>(dst.size());
    for (uint32_t k = 0u; k < slots; ++k) {
        const uint32_t s = out + k * 64u;
        if (s < out || s >= dst_len || 12u > dst_len - s) {
            return;
        }
        const uint32_t b = k * bridge::kBatchedClampMaxDim;
        const uint32_t xk = b < x ? std::min(x - b, bridge::kBatchedClampMaxDim) : 0u;
        dst[s] = xk;
        dst[s + 1u] = y;
        dst[s + 2u] = z;
        dst[s + 3u] = 0u;
        dst[s + 4u] = b;
        dst[s + 5u] = 0u;
        dst[s + 6u] = 0u;
        dst[s + 7u] = 0u;
        dst[s + 8u] = x;
        dst[s + 9u] = y;
        dst[s + 10u] = z;
        dst[s + 11u] = 0u;
    }
}

// Faithful CPU simulation of single-command indirect_clamp_wgsl_for_kind(expect_kind),
// writing into dst starting at `dst_base_word`.
struct SingleClampParams {
    uint32_t src_word = 0u;
    uint32_t stride_words = 0u;
    uint32_t count = 0u;
    uint32_t count_word = 0u;
    uint32_t has_count = 0u;
    uint32_t kind = 0u;
    uint32_t index_limit = 0xFFFFFFFFu;
    uint32_t group_limit = bridge::kBatchedClampMaxDim;
};

void simulate_single_clamp_cpu(uint32_t expect_kind,
                               const SingleClampParams& p,
                               const std::vector<uint32_t>& src,
                               const std::vector<uint32_t>& cnt,
                               std::vector<uint32_t>& dst,
                               uint32_t dst_base_word,
                               ClampStats& st) {
    uint32_t words = 4u;
    uint32_t out_words = 4u;
    if (p.kind == 1u) {
        words = 5u;
        out_words = 5u;
    } else if (p.kind == 2u || p.kind == 5u) {
        words = 3u;
        out_words = 3u;
    } else if (p.kind == 3u) {
        words = 3u;
        out_words = 7u;
    }
    uint32_t n = p.count;
    if (p.has_count != 0u) {
        n = 0u;
        if (p.count_word < cnt.size()) {
            n = std::min(cnt[p.count_word], p.count);
        }
    }
    const bool kind_ok = expect_kind == bridge::kBatchedClampKindAny || p.kind == expect_kind;
    const uint32_t slots = std::clamp(p.index_limit, 1u, 32u);
    const uint32_t src_len = static_cast<uint32_t>(src.size());
    const uint32_t dst_len = static_cast<uint32_t>(dst.size());
    for (uint32_t i = 0u; i < p.count; ++i) {
        const uint32_t base = p.src_word + i * p.stride_words;
        const bool live = kind_ok && i < n && base < src_len && words <= src_len - base;
        const uint32_t out = dst_base_word + (p.kind == 5u ? i * slots * 64u : i * out_words);
        if (out < dst_base_word || out >= dst_len || out_words > dst_len - out) {
            continue;
        }
        for (uint32_t k = 0u; k < out_words; ++k) {
            uint32_t v = 0u;
            if (live && k < words) {
                v = src[base + k];
            }
            dst[out + k] = v;
        }
        if (p.kind == 5u) {
            ref_split_dispatch(dst, out, dst[out], dst[out + 1u], dst[out + 2u], slots, st);
            continue;
        }
        if (!live) {
            continue;
        }
        if (p.kind == 0u) {
            const uint32_t vertices = std::min(dst[out], bridge::kBatchedClampMaxDrawWork);
            dst[out] = vertices;
            dst[out + 1u] = ref_cut_instances(vertices, dst[out + 1u]);
        } else if (p.kind == 4u) {
            const uint32_t rects = std::min(dst[out] / 3u, bridge::kBatchedClampMaxDrawWork / 6u);
            const uint32_t vertices = rects * 6u;
            dst[out] = vertices;
            dst[out + 1u] = ref_cut_instances(vertices, dst[out + 1u]);
            const uint32_t start_rects = std::min(dst[out + 2u] / 3u, bridge::kBatchedClampMaxRectListStartRects);
            dst[out + 2u] = start_rects * 6u;
        } else if (p.kind == 1u) {
            const uint32_t first = dst[out + 2u];
            uint32_t indices = 0u;
            if (first < p.index_limit) {
                indices = std::min(dst[out], p.index_limit - first);
            }
            indices = std::min(indices, bridge::kBatchedClampMaxDrawWork);
            dst[out] = indices;
            dst[out + 1u] = ref_cut_instances(indices, dst[out + 1u]);
        } else if (p.kind == 2u) {
            const uint32_t rx = dst[out];
            const uint32_t ry = dst[out + 1u];
            const uint32_t rz = dst[out + 2u];
            uint32_t x = std::min(rx, p.group_limit);
            uint32_t y = std::min(ry, p.group_limit);
            uint32_t z = std::min(rz, p.group_limit);
            if (x == 0u || y == 0u || z == 0u) {
                x = 0u;
                y = 1u;
                z = 1u;
            } else {
                if (y > bridge::kBatchedClampMaxGroups / x) {
                    y = std::max(bridge::kBatchedClampMaxGroups / x, 1u);
                }
                if (z > bridge::kBatchedClampMaxGroups / (x * y)) {
                    z = std::max(bridge::kBatchedClampMaxGroups / (x * y), 1u);
                }
                ref_note_dispatch(rx, ry, rz, x, y, z, st);
            }
            dst[out] = x;
            dst[out + 1u] = y;
            dst[out + 2u] = z;
        } else if (p.kind == 3u) {
            const uint32_t total = std::min(p.group_limit, bridge::kBatchedClampMaxGroups);
            uint32_t x = std::min(std::min(dst[out], bridge::kBatchedClampMaxDim), total);
            uint32_t y = std::min(dst[out + 1u], bridge::kBatchedClampMaxDim);
            uint32_t z = std::min(dst[out + 2u], bridge::kBatchedClampMaxDim);
            if (x == 0u || y == 0u || z == 0u) {
                x = 0u;
                y = 1u;
                z = 1u;
            }
            if (x != 0u && y > total / x) {
                y = std::max(total / x, 1u);
            }
            if (x != 0u && z > total / (x * y)) {
                z = std::max(total / (x * y), 1u);
            }
            dst[out] = x;
            dst[out + 1u] = y;
            dst[out + 2u] = z;
            dst[out + 3u] = x * y * z * p.index_limit;
            dst[out + 4u] = 1u;
        }
    }
}

// Faithful CPU simulation of indirect_clamp_batched_wgsl_for_kind(expect_kind),
// consuming the raw serialized byte block produced by BatchedClampAccumulator::write_bytes().
void simulate_batched_clamp_cpu(uint32_t expect_kind,
                                const uint8_t* params_bytes,
                                size_t params_size,
                                const std::vector<uint32_t>& src,
                                const std::vector<uint32_t>& cnt,
                                std::vector<uint32_t>& dst,
                                ClampStats& st) {
    if (params_bytes == nullptr || params_size < sizeof(bridge::BatchedClampHeader)) {
        return;
    }
    bridge::BatchedClampHeader hdr{};
    std::memcpy(&hdr, params_bytes, sizeof(hdr));
    const size_t avail_entries =
        (params_size - sizeof(bridge::BatchedClampHeader)) / sizeof(bridge::BatchedClampEntry);
    const uint32_t src_len = static_cast<uint32_t>(src.size());
    const uint32_t dst_len = static_cast<uint32_t>(dst.size());

    // Simulate all 64 lanes of @workgroup_size(64).
    for (uint32_t idx = 0u; idx < bridge::kMaxBatchedClampEntries; ++idx) {
        if (idx >= hdr.entry_count || idx >= avail_entries) {
            continue;
        }
        bridge::BatchedClampEntry e{};
        std::memcpy(&e,
                    params_bytes + sizeof(bridge::BatchedClampHeader) + idx * sizeof(bridge::BatchedClampEntry),
                    sizeof(e));
        const uint32_t kind = hdr.kind;
        uint32_t words = 4u;
        uint32_t out_words = 4u;
        if (kind == 1u) {
            words = 5u;
            out_words = 5u;
        } else if (kind == 2u || kind == 5u) {
            words = 3u;
            out_words = 3u;
        } else if (kind == 3u) {
            words = 3u;
            out_words = 7u;
        }
        uint32_t n = e.max_count;
        if ((e.flags & bridge::kBatchedClampFlagHasCount) != 0u) {
            n = 0u;
            if (e.count_word_offset < cnt.size()) {
                n = std::min(cnt[e.count_word_offset], e.max_count);
            }
        }
        const bool kind_ok = expect_kind == bridge::kBatchedClampKindAny || kind == expect_kind;
        const uint32_t slots = std::clamp(e.index_limit, 1u, 32u);
        for (uint32_t cmd = 0u; cmd < e.max_count; ++cmd) {
            const uint32_t base = e.src_word_offset + cmd * e.stride_words;
            const bool src_ok = base >= e.src_word_offset && base < src_len && words <= src_len - base;
            const bool live = kind_ok && cmd < n && src_ok;
            const uint32_t out = e.dst_word_offset + (kind == 5u ? cmd * slots * 64u : cmd * out_words);
            if (out < e.dst_word_offset || out >= dst_len || out_words > dst_len - out) {
                continue;
            }
            if (kind == 5u) {
                const uint32_t rx = live ? src[base] : 0u;
                const uint32_t ry = live ? src[base + 1u] : 0u;
                const uint32_t rz = live ? src[base + 2u] : 0u;
                ref_split_dispatch(dst, out, rx, ry, rz, slots, st);
                continue;
            }
            if (!live) {
                for (uint32_t k = 0u; k < out_words; ++k) {
                    dst[out + k] = 0u;
                }
                continue;
            }
            if (kind == 0u) {
                const uint32_t vertices = std::min(src[base], bridge::kBatchedClampMaxDrawWork);
                dst[out] = vertices;
                dst[out + 1u] = ref_cut_instances(vertices, src[base + 1u]);
                dst[out + 2u] = src[base + 2u];
                dst[out + 3u] = src[base + 3u];
            } else if (kind == 4u) {
                const uint32_t rects = std::min(src[base] / 3u, bridge::kBatchedClampMaxDrawWork / 6u);
                const uint32_t vertices = rects * 6u;
                dst[out] = vertices;
                dst[out + 1u] = ref_cut_instances(vertices, src[base + 1u]);
                const uint32_t start_rects =
                    std::min(src[base + 2u] / 3u, bridge::kBatchedClampMaxRectListStartRects);
                dst[out + 2u] = start_rects * 6u;
                dst[out + 3u] = src[base + 3u];
            } else if (kind == 1u) {
                const uint32_t first = src[base + 2u];
                uint32_t indices = 0u;
                if (first < e.index_limit) {
                    indices = std::min(src[base], e.index_limit - first);
                }
                indices = std::min(indices, bridge::kBatchedClampMaxDrawWork);
                dst[out] = indices;
                dst[out + 1u] = ref_cut_instances(indices, src[base + 1u]);
                dst[out + 2u] = first;
                dst[out + 3u] = src[base + 3u];
                dst[out + 4u] = src[base + 4u];
            } else if (kind == 2u) {
                const uint32_t rx = src[base];
                const uint32_t ry = src[base + 1u];
                const uint32_t rz = src[base + 2u];
                uint32_t x = std::min(rx, e.group_limit);
                uint32_t y = std::min(ry, e.group_limit);
                uint32_t z = std::min(rz, e.group_limit);
                if (x == 0u || y == 0u || z == 0u) {
                    x = 0u;
                    y = 1u;
                    z = 1u;
                } else {
                    if (y > bridge::kBatchedClampMaxGroups / x) {
                        y = std::max(bridge::kBatchedClampMaxGroups / x, 1u);
                    }
                    if (z > bridge::kBatchedClampMaxGroups / (x * y)) {
                        z = std::max(bridge::kBatchedClampMaxGroups / (x * y), 1u);
                    }
                    ref_note_dispatch(rx, ry, rz, x, y, z, st);
                }
                dst[out] = x;
                dst[out + 1u] = y;
                dst[out + 2u] = z;
            } else if (kind == 3u) {
                const uint32_t total = std::min(e.group_limit, bridge::kBatchedClampMaxGroups);
                uint32_t x = std::min(std::min(src[base], bridge::kBatchedClampMaxDim), total);
                uint32_t y = std::min(src[base + 1u], bridge::kBatchedClampMaxDim);
                uint32_t z = std::min(src[base + 2u], bridge::kBatchedClampMaxDim);
                if (x == 0u || y == 0u || z == 0u) {
                    x = 0u;
                    y = 1u;
                    z = 1u;
                }
                if (x != 0u && y > total / x) {
                    y = std::max(total / x, 1u);
                }
                if (x != 0u && z > total / (x * y)) {
                    z = std::max(total / (x * y), 1u);
                }
                dst[out] = x;
                dst[out + 1u] = y;
                dst[out + 2u] = z;
                dst[out + 3u] = x * y * z * e.index_limit;
                dst[out + 4u] = 1u;
                dst[out + 5u] = 0u;
                dst[out + 6u] = 0u;
            } else {
                for (uint32_t k = 0u; k < out_words; ++k) {
                    dst[out + k] = k < words ? src[base + k] : 0u;
                }
            }
        }
    }
}

void verify_batch_matches_single(uint32_t expect_kind,
                                 const bridge::BatchedClampAccumulator& acc,
                                 const std::vector<uint32_t>& src,
                                 const std::vector<uint32_t>& cnt,
                                 size_t dst_words,
                                 std::vector<uint32_t>* out_dst = nullptr,
                                 ClampStats* out_stats = nullptr) {
    // Fill both dst buffers with a non-zero sentinel so untouched slots and zeroed slots are both verified.
    constexpr uint32_t kSentinel = 0xDEADBEEFu;
    std::vector<uint32_t> dst_single(dst_words, kSentinel);
    std::vector<uint32_t> dst_batched(dst_words, kSentinel);
    ClampStats st_single{};
    ClampStats st_batched{};

    for (uint32_t i = 0u; i < acc.size(); ++i) {
        const auto& e = acc.entry(i);
        SingleClampParams sp{};
        sp.src_word = e.src_word_offset;
        sp.stride_words = e.stride_words;
        sp.count = e.max_count;
        sp.count_word = e.count_word_offset;
        sp.has_count = (e.flags & bridge::kBatchedClampFlagHasCount) != 0u ? 1u : 0u;
        sp.kind = acc.key().kind;
        sp.index_limit = e.index_limit;
        sp.group_limit = e.group_limit;
        simulate_single_clamp_cpu(expect_kind, sp, src, cnt, dst_single, e.dst_word_offset, st_single);
    }

    std::array<uint8_t, sizeof(bridge::BatchedClampParams)> serialized{};
    const size_t nbytes = acc.write_bytes(serialized.data(), serialized.size());
    CHECK(nbytes == acc.serialized_bytes());
    simulate_batched_clamp_cpu(expect_kind, serialized.data(), nbytes, src, cnt, dst_batched, st_batched);

    CHECK(dst_batched == dst_single);
    CHECK(st_batched == st_single);
    if (out_dst != nullptr) {
        *out_dst = std::move(dst_batched);
    }
    if (out_stats != nullptr) {
        *out_stats = st_batched;
    }
}

void test_cpu_parity_draw_edge_cases() {
    // Source records for Draw (4 words each: vertex_count, instance_count, first_vertex, first_instance).
    const std::vector<uint32_t> src = {
        36u,        2u,          10u, 3u,   // [0] normal draw
        100000000u, 4u,          0u,  1u,   // [4] vertex_count > MAX_DRAW_WORK -> vertices=67108864, inst=1
        10000u,     10000u,      5u,  7u,   // [8] vertices*instances > MAX_DRAW_WORK -> inst=6710
        0u,         500000000u,  1u,  2u,   // [12] zero vertices -> instances untouched (per_instance == 0)
        6u,         1u,          0u,  0u,   // [16] multi-cmd slot 0
        12u,        2u,          6u,  0u,   // [20] multi-cmd slot 1
        18u,        3u,          12u, 0u,   // [24] multi-cmd slot 2
    };
    const std::vector<uint32_t> cnt = {0u, 2u, 10u};

    bridge::BatchedClampAccumulator acc;
    const bridge::BatchedClampKey key{bridge::kBatchedClampKindDraw, 1u, 2u, 3u};

    // Normal, overflow vertex, overflow product, zero-vertex, max_count==0, count==0, count-clamped multi, OOB count, OOB src.
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 0u, 1u, 4u)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(4u, 4u, 1u, 4u)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(8u, 8u, 1u, 4u)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(12u, 12u, 1u, 4u)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 16u, 0u, 4u)));                        // max_count == 0 -> untouched
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 20u, 1u, 4u, 0u, /*has_count=*/true))); // cnt[0]==0 -> zeros
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(16u, 24u, 3u, 4u, 1u, /*has_count=*/true))); // cnt[1]==2 -> cmd 2 zeroed
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 36u, 1u, 4u, 99u, /*has_count=*/true))); // OOB count_word -> zeros
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 40u, 1u, 4u, bridge::kBatchedClampNoCountWord, true))); // sentinel w/ has_count -> zeros
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(26u, 44u, 1u, 4u)));                       // OOB src -> zeros

    std::vector<uint32_t> dst;
    verify_batch_matches_single(bridge::kBatchedClampKindDraw, acc, src, cnt, 48u, &dst);

    // Spot-check exact clamped values.
    CHECK(dst[0] == 36u && dst[1] == 2u && dst[2] == 10u && dst[3] == 3u);
    CHECK(dst[4] == bridge::kBatchedClampMaxDrawWork && dst[5] == 1u);
    CHECK(dst[8] == 10000u && dst[9] == bridge::kBatchedClampMaxDrawWork / 10000u);
    CHECK(dst[12] == 0u && dst[13] == 500000000u);
    CHECK(dst[16] == 0xDEADBEEFu && dst[17] == 0xDEADBEEFu);  // max_count == 0 leaves dst untouched
    CHECK(dst[20] == 0u && dst[21] == 0u && dst[22] == 0u && dst[23] == 0u);
    CHECK(dst[24] == 6u && dst[28] == 12u && dst[32] == 0u && dst[33] == 0u);
    CHECK(dst[36] == 0u && dst[40] == 0u && dst[44] == 0u);

    // EXPECT_KIND mismatch must zero every active command's dst words identically to single-command.
    std::vector<uint32_t> dst_mismatch;
    verify_batch_matches_single(bridge::kBatchedClampKindDispatch, acc, src, cnt, 48u, &dst_mismatch);
    CHECK(dst_mismatch[0] == 0u && dst_mismatch[1] == 0u && dst_mismatch[2] == 0u && dst_mismatch[3] == 0u);
    CHECK(dst_mismatch[16] == 0xDEADBEEFu);  // max_count == 0 still untouched
}

void test_cpu_parity_draw_indexed_edge_cases() {
    // DrawIndexed records (5 words: index_count, instance_count, first_index, base_vertex, first_instance).
    const std::vector<uint32_t> src = {
        60u,        3u,     10u, 0xFFFFFFF0u, 5u,  // [0] fits within index_limit=100
        60u,        3u,     80u, 0xFFFFFFF4u, 9u,  // [5] first+count > 100 -> clamped to 20
        60u,        3u,     100u, 42u,        1u,  // [10] first == index_limit -> indices=0
        90000000u,  10u,    0u,  0u,          0u,  // [15] huge index_limit -> clamped to MAX_DRAW_WORK, inst=1
    };
    const std::vector<uint32_t> cnt = {0u, 1u};

    bridge::BatchedClampAccumulator acc;
    const bridge::BatchedClampKey key{bridge::kBatchedClampKindDrawIndexed, 11u, 12u, 13u};
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 0u, 1u, 5u, bridge::kBatchedClampNoCountWord, false, 100u)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(5u, 5u, 1u, 5u, bridge::kBatchedClampNoCountWord, false, 100u)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(10u, 10u, 1u, 5u, bridge::kBatchedClampNoCountWord, false, 100u)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(15u, 15u, 1u, 5u, bridge::kBatchedClampNoCountWord, false, 0xFFFFFFFFu)));
    CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 20u, 1u, 5u, 0u, true, 100u)));

    std::vector<uint32_t> dst;
    verify_batch_matches_single(bridge::kBatchedClampKindDrawIndexed, acc, src, cnt, 25u, &dst);

    CHECK(dst[0] == 60u && dst[1] == 3u && dst[2] == 10u && dst[3] == 0xFFFFFFF0u && dst[4] == 5u);
    CHECK(dst[5] == 20u && dst[6] == 3u && dst[7] == 80u && dst[8] == 0xFFFFFFF4u && dst[9] == 9u);
    CHECK(dst[10] == 0u && dst[11] == 3u && dst[12] == 100u && dst[13] == 42u && dst[14] == 1u);
    CHECK(dst[15] == bridge::kBatchedClampMaxDrawWork && dst[16] == 1u);
    CHECK(dst[20] == 0u && dst[21] == 0u && dst[22] == 0u && dst[23] == 0u && dst[24] == 0u);
}

void test_cpu_parity_dispatch_edge_cases_and_full_64_batch() {
    // Dispatch records (3 words: x, y, z) covering all zero-dim, >65535, and MAX_GROUPS cases.
    const std::vector<uint32_t> src = {
        16u,     8u,      2u,  // [0] normal
        0u,      1u,      1u,  // [3] x==0 -> (0,1,1), no stats
        360u,    0u,      0u,  // [6] y==0, z==0 -> (0,1,1), no stats
        360u,    1u,      0u,  // [9] z==0 -> (0,1,1), no stats
        200000u, 0u,      1u,  // [12] oversize x with y==0 -> (0,1,1), no stats
        200000u, 2u,      1u,  // [15] x>65535 -> (65535,2,1), oversize+1, max_x=200000, dropped+1
        1024u,   1024u,   4u,  // [18] x*y > 262144 -> (1024,256,1), dropped+1 (not oversize)
        65535u,  65535u,  65535u,  // [21] product clamp -> (65535,4,1), dropped+1
        100u,    70000u,  1u,  // [24] y>65535 -> (100,2621,1), oversize+1, max_x>=100, dropped+1
        500u,    500u,    500u,    // [27] x*y=250000 <= 262144, z clamped to 1 -> (500,500,1)
    };
    const std::vector<uint32_t> cnt = {0u, 1u};

    bridge::BatchedClampAccumulator acc;
    const bridge::BatchedClampKey key{bridge::kBatchedClampKindDispatch, 21u, 22u, 23u};

    // Pack a full 64-entry batch mixing all edge cases, count-buffer kills, group_limit==0, and OOB src.
    for (uint32_t i = 0u; i < bridge::kMaxBatchedClampEntries; ++i) {
        const uint32_t dst_word = i * 4u;  // 16-byte spaced output slots
        if (i == 60u) {
            // group_limit == 0 must canonicalize to (0, 1, 1) without div-by-zero or stats.
            CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, dst_word, 1u, 3u,
                                                                   bridge::kBatchedClampNoCountWord, false,
                                                                   0xFFFFFFFFu, /*group_limit=*/0u)));
        } else if (i == 61u) {
            // Count buffer == 0 -> dead record (0, 0, 0), no stats.
            CHECK(acc.append(key, bridge::make_batched_clamp_entry(15u, dst_word, 1u, 3u, 0u, /*has_count=*/true)));
        } else if (i == 62u) {
            // OOB src -> dead record (0, 0, 0), no stats.
            CHECK(acc.append(key, bridge::make_batched_clamp_entry(29u, dst_word, 1u, 3u)));
        } else if (i == 63u) {
            // max_count == 0 -> untouched dst sentinel.
            CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, dst_word, 0u, 3u)));
        } else {
            const uint32_t src_rec = (i % 10u) * 3u;
            const bool use_live_cnt = (i % 7u) == 0u;
            CHECK(acc.append(key, bridge::make_batched_clamp_entry(src_rec, dst_word, 1u, 3u,
                                                                   use_live_cnt ? 1u : bridge::kBatchedClampNoCountWord,
                                                                   use_live_cnt)));
        }
    }
    CHECK(acc.full());
    CHECK(acc.dispatch_workgroups_x() == 1u);

    std::vector<uint32_t> dst;
    ClampStats st{};
    verify_batch_matches_single(bridge::kBatchedClampKindDispatch, acc, src, cnt, 64u * 4u, &dst, &st);

    // Spot-check key entries.
    CHECK(dst[0] == 16u && dst[1] == 8u && dst[2] == 2u);
    CHECK(dst[4] == 0u && dst[5] == 1u && dst[6] == 1u);
    CHECK(dst[8] == 0u && dst[9] == 1u && dst[10] == 1u);
    CHECK(dst[12] == 0u && dst[13] == 1u && dst[14] == 1u);
    CHECK(dst[16] == 0u && dst[17] == 1u && dst[18] == 1u);
    CHECK(dst[20] == 65535u && dst[21] == 2u && dst[22] == 1u);
    CHECK(dst[24] == 1024u && dst[25] == 256u && dst[26] == 1u);
    CHECK(dst[28] == 65535u && dst[29] == 4u && dst[30] == 1u);
    CHECK(dst[60u * 4u] == 0u && dst[60u * 4u + 1u] == 1u && dst[60u * 4u + 2u] == 1u);
    CHECK(dst[61u * 4u] == 0u && dst[61u * 4u + 1u] == 0u && dst[61u * 4u + 2u] == 0u);
    CHECK(dst[62u * 4u] == 0u && dst[62u * 4u + 1u] == 0u && dst[62u * 4u + 2u] == 0u);
    CHECK(dst[63u * 4u] == 0xDEADBEEFu);
    CHECK(st.oversize == 12u);   // 6x rec[15] + 6x rec[24] across i=0..59
    CHECK(st.max_x == 200000u);
    CHECK(st.dropped == 30u);    // 6x rec[15], rec[18], rec[21], rec[24], rec[27]
}

void test_cpu_parity_mesh_rectlist_and_split_kinds() {
    // Kind 3: DispatchMesh (3 src words -> 7 dst words).
    {
        const std::vector<uint32_t> src = {4u, 2u, 1u, 100u, 100u, 1u, 10u, 0u, 1u};
        const std::vector<uint32_t> cnt = {0u};
        bridge::BatchedClampAccumulator acc;
        const bridge::BatchedClampKey key{bridge::kBatchedClampKindDispatchMesh, 31u, 32u, 33u};
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 0u, 1u, 3u, bridge::kBatchedClampNoCountWord, false, 384u, 1024u)));
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(3u, 7u, 1u, 3u, bridge::kBatchedClampNoCountWord, false, 384u, 1024u)));
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(6u, 14u, 1u, 3u, bridge::kBatchedClampNoCountWord, false, 384u, 1024u)));
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 21u, 1u, 3u, 0u, true, 384u, 1024u)));
        std::vector<uint32_t> dst;
        verify_batch_matches_single(bridge::kBatchedClampKindDispatchMesh, acc, src, cnt, 28u, &dst);
        CHECK(dst[0] == 4u && dst[1] == 2u && dst[2] == 1u && dst[3] == 8u * 384u && dst[4] == 1u && dst[5] == 0u && dst[6] == 0u);
        CHECK(dst[7] == 100u && dst[8] == 10u && dst[9] == 1u && dst[10] == 1000u * 384u && dst[11] == 1u);
        CHECK(dst[14] == 0u && dst[15] == 1u && dst[16] == 1u && dst[17] == 0u && dst[18] == 1u);
        CHECK(dst[21] == 0u && dst[24] == 0u && dst[25] == 0u);
    }

    // Kind 4: DrawRectListExpanded (4 src words -> 4 dst words, 3-vertex rects expanded to 6).
    {
        const std::vector<uint32_t> src = {9u, 2u, 6u, 1u, 0xFFFFFFFFu, 10u, 0xFFFFFFFFu, 4u};
        const std::vector<uint32_t> cnt{};
        bridge::BatchedClampAccumulator acc;
        const bridge::BatchedClampKey key{bridge::kBatchedClampKindDrawRectListExpanded, 41u, 0u, 43u};
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 0u, 1u, 4u)));
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(4u, 4u, 1u, 4u)));
        std::vector<uint32_t> dst;
        verify_batch_matches_single(bridge::kBatchedClampKindDrawRectListExpanded, acc, src, cnt, 8u, &dst);
        CHECK(dst[0] == 18u && dst[1] == 2u && dst[2] == 12u && dst[3] == 1u);
        CHECK(dst[4] == (bridge::kBatchedClampMaxDrawWork / 6u) * 6u && dst[5] == 1u);
        CHECK(dst[6] == bridge::kBatchedClampMaxRectListStartRects * 6u && dst[7] == 4u);
    }

    // Kind 5: DispatchSplit (3 src words -> slots * 64 dst words).
    {
        const std::vector<uint32_t> src = {200000u, 2u, 1u, 200000u, 0u, 1u};
        const std::vector<uint32_t> cnt{};
        bridge::BatchedClampAccumulator acc;
        const bridge::BatchedClampKey key{bridge::kBatchedClampKindDispatchSplit, 51u, 0u, 53u};
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(0u, 0u, 1u, 3u, bridge::kBatchedClampNoCountWord, false, 4u)));
        CHECK(acc.append(key, bridge::make_batched_clamp_entry(3u, 256u, 1u, 3u, bridge::kBatchedClampNoCountWord, false, 4u)));
        std::vector<uint32_t> dst;
        ClampStats st{};
        verify_batch_matches_single(bridge::kBatchedClampKindDispatchSplit, acc, src, cnt, 512u, &dst, &st);
        CHECK(dst[0] == 65535u && dst[64] == 65535u && dst[128] == 65535u && dst[192] == 200000u - 3u * 65535u);
        CHECK(dst[256] == 0u && dst[257] == 1u && dst[258] == 1u);
        CHECK(st.oversize == 1u && st.max_x == 200000u && st.dropped == 0u && st.split == 1u);
    }
}

}  // namespace

int main() {
    test_accumulator_batching_and_capacity();
    test_accumulator_key_mismatch_and_reset();
    test_wgsl_generation_all_kinds();
    test_cpu_parity_draw_edge_cases();
    test_cpu_parity_draw_indexed_edge_cases();
    test_cpu_parity_dispatch_edge_cases_and_full_64_batch();
    test_cpu_parity_mesh_rectlist_and_split_kinds();

    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_indirect_clamp_batched_kernel: ok");
    return 0;
}

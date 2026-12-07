// Unit tests for indirect_clamp_wgsl zero-dimension canonicalization (#2419):
// Dispatch (kind == 2) and split_dispatch (kind == 5) must canonicalize any record with
// x == 0 || y == 0 || z == 0 to (0, 1, 1) without recording oversize/cut/split stats.
#include "gpu/state_bridge.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace bridge = playgta6::gpu::bridge;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_indirect_clamp_zero_dim.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// Basic lexical/structural WGSL sanity check: balanced delimiters outside // comments.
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

void check_wgsl_sanity(const std::string& wgsl, uint32_t expected_kind) {
    CHECK(!wgsl.empty());
    CHECK(wgsl_delimiters_balanced(wgsl));
    CHECK(wgsl.find("const EXPECT_KIND: u32 = " + std::to_string(expected_kind) + "u;") != std::string::npos);
    CHECK(wgsl.find("const EXPECT_KIND: u32 = 0xFFFFFFFFu;") == std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(0) var<uniform> p: Params;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(1) var<storage, read> src: array<u32>;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(2) var<storage, read> cnt: array<u32>;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(3) var<storage, read_write> dst: array<u32>;") != std::string::npos);
    CHECK(wgsl.find("@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;") != std::string::npos);
    CHECK(wgsl.find("@compute @workgroup_size(64)") != std::string::npos);
    CHECK(wgsl.find("fn cs_main(@builtin(global_invocation_id) id: vec3<u32>)") != std::string::npos);
}

void test_wgsl_zero_dim_canonicalization_kind2_and_kind5() {
    const std::string kind2 = bridge::indirect_clamp_wgsl_for_kind(2u);
    const std::string kind5 = bridge::indirect_clamp_wgsl_for_kind(5u);
    check_wgsl_sanity(kind2, 2u);
    check_wgsl_sanity(kind5, 5u);

    // 1. note_dispatch must ignore zero-workgroup records before updating any atomic stats.
    {
        const std::string_view nd = slice_between(kind2, "fn note_dispatch(", "fn split_dispatch(");
        CHECK(!nd.empty());
        const size_t zero_guard = nd.find("if (x == 0u || y == 0u || z == 0u)");
        const size_t stat0 = nd.find("atomicAdd(&stats[0]");
        const size_t stat1 = nd.find("atomicMax(&stats[1]");
        const size_t stat2 = nd.find("atomicAdd(&stats[2]");
        CHECK(zero_guard != std::string_view::npos);
        CHECK(stat0 != std::string_view::npos && zero_guard < stat0);
        CHECK(stat1 != std::string_view::npos && zero_guard < stat1);
        CHECK(stat2 != std::string_view::npos && zero_guard < stat2);
    }

    // 2. Dispatch (p.kind == 2u): canonicalize y==0 || z==0 to (0, 1, 1) and only call
    // note_dispatch in the non-zero else branch.
    {
        const std::string_view k2 = slice_between(kind2, "else if (p.kind == 2u)", "else if (p.kind == 3u)");
        CHECK(!k2.empty());
        const size_t zero_if = k2.find("if (x == 0u || y == 0u || z == 0u)");
        const size_t set_x0 = k2.find("x = 0u;", zero_if);
        const size_t set_y1 = k2.find("y = 1u;", zero_if);
        const size_t set_z1 = k2.find("z = 1u;", zero_if);
        const size_t else_tok = k2.find("} else {", zero_if);
        const size_t note_call = k2.find("note_dispatch(", zero_if);
        const size_t write_dst = k2.find("dst[out] = x;", zero_if);
        CHECK(zero_if != std::string_view::npos);
        CHECK(set_x0 != std::string_view::npos && set_x0 < else_tok);
        CHECK(set_y1 != std::string_view::npos && set_y1 < else_tok);
        CHECK(set_z1 != std::string_view::npos && set_z1 < else_tok);
        CHECK(else_tok != std::string_view::npos);
        CHECK(note_call != std::string_view::npos && else_tok < note_call && note_call < write_dst);
    }

    // 3. split_dispatch (p.kind == 5u): canonicalize x==0 || y==0 || z==0 to (0, 1, 1) before
    // note_dispatch / stats[3] so all split slots get (0, 1, 1) and no oversize stats are recorded.
    {
        const std::string_view k5 = slice_between(kind5, "fn split_dispatch(", "@compute");
        CHECK(!k5.empty());
        const size_t zero_if = k5.find("if (x == 0u || y == 0u || z == 0u)");
        const size_t set_x0 = k5.find("x = 0u;", zero_if);
        const size_t set_y1 = k5.find("y = 1u;", zero_if);
        const size_t set_z1 = k5.find("z = 1u;", zero_if);
        const size_t else_tok = k5.find("} else {", zero_if);
        const size_t note_call = k5.find("note_dispatch(", zero_if);
        const size_t stat3 = k5.find("atomicAdd(&stats[3], 1u)", zero_if);
        const size_t loop_tok = k5.find("for (var k = 0u; k < slots;", zero_if);
        CHECK(zero_if != std::string_view::npos);
        CHECK(set_x0 != std::string_view::npos && set_x0 < else_tok);
        CHECK(set_y1 != std::string_view::npos && set_y1 < else_tok);
        CHECK(set_z1 != std::string_view::npos && set_z1 < else_tok);
        CHECK(else_tok != std::string_view::npos);
        CHECK(note_call != std::string_view::npos && else_tok < note_call && note_call < loop_tok);
        CHECK(stat3 != std::string_view::npos && else_tok < stat3 && stat3 < loop_tok);
    }
}

// Reference model mirroring the WGSL kind == 2 and kind == 5 zero-dim logic and stats accounting.
constexpr uint32_t kMaxDim = 65535u;
constexpr uint32_t kMaxGroups = 262144u;
constexpr uint32_t kMaxSplitGroups = 4194304u;

struct Stats {
    uint32_t oversize = 0;
    uint32_t max_x = 0;
    uint32_t dropped = 0;
    uint32_t split = 0;
};

void ref_note_dispatch(uint32_t x, uint32_t y, uint32_t z, uint32_t gx, uint32_t gy, uint32_t gz, Stats& st) {
    if (x == 0u || y == 0u || z == 0u) {
        return;
    }
    if (x > kMaxDim || y > kMaxDim || z > kMaxDim) {
        ++st.oversize;
        st.max_x = std::max(st.max_x, x);
    }
    if (gx < x || gy < y || gz < z) {
        ++st.dropped;
    }
}

std::array<uint32_t, 3> ref_clamp_kind2(uint32_t rx, uint32_t ry, uint32_t rz, uint32_t group_limit, Stats& st) {
    uint32_t x = std::min(rx, group_limit);
    uint32_t y = std::min(ry, group_limit);
    uint32_t z = std::min(rz, group_limit);
    if (x == 0u || y == 0u || z == 0u) {
        x = 0u;
        y = 1u;
        z = 1u;
    } else {
        if (y > kMaxGroups / x) {
            y = std::max(kMaxGroups / x, 1u);
        }
        if (z > kMaxGroups / (x * y)) {
            z = std::max(kMaxGroups / (x * y), 1u);
        }
        ref_note_dispatch(rx, ry, rz, x, y, z, st);
    }
    return {x, y, z};
}

struct SplitSlot {
    uint32_t x, y, z, base_x, gx, gy, gz;
};

std::vector<SplitSlot> ref_split_kind5(uint32_t rx, uint32_t ry, uint32_t rz, uint32_t slots, Stats& st) {
    uint32_t x = std::min(rx, slots * kMaxDim);
    uint32_t y = std::min(ry, kMaxDim);
    uint32_t z = std::min(rz, kMaxDim);
    if (x == 0u || y == 0u || z == 0u) {
        x = 0u;
        y = 1u;
        z = 1u;
    } else {
        if (x > kMaxSplitGroups / (y * z)) {
            x = std::max(kMaxSplitGroups / (y * z), 1u);
        }
        ref_note_dispatch(rx, ry, rz, x, y, z, st);
        if (x > kMaxDim) {
            ++st.split;
        }
    }
    std::vector<SplitSlot> out;
    out.reserve(slots);
    for (uint32_t k = 0; k < slots; ++k) {
        const uint32_t b = k * kMaxDim;
        const uint32_t xk = b < x ? std::min(x - b, kMaxDim) : 0u;
        out.push_back({xk, y, z, b, x, y, z});
    }
    return out;
}

void test_zero_dim_semantics_model() {
    const std::array<uint32_t, 3> zero_cases[] = {
        {360u, 0u, 0u},      {360u, 1u, 0u},      {360u, 0u, 1u},      {0u, 1u, 1u},
        {0u, 0u, 0u},        {200000u, 0u, 0u},   {200000u, 1u, 0u},   {0u, 200000u, 1u},
    };
    for (const auto& c : zero_cases) {
        Stats st2{};
        const auto d2 = ref_clamp_kind2(c[0], c[1], c[2], kMaxDim, st2);
        CHECK(d2[0] == 0u && d2[1] == 1u && d2[2] == 1u);
        CHECK(st2.oversize == 0u && st2.max_x == 0u && st2.dropped == 0u && st2.split == 0u);

        Stats st5{};
        const auto slots = ref_split_kind5(c[0], c[1], c[2], 4u, st5);
        CHECK(slots.size() == 4u);
        for (uint32_t k = 0; k < 4u; ++k) {
            CHECK(slots[k].x == 0u && slots[k].y == 1u && slots[k].z == 1u);
            CHECK(slots[k].base_x == k * kMaxDim);
            CHECK(slots[k].gx == 0u && slots[k].gy == 1u && slots[k].gz == 1u);
        }
        CHECK(st5.oversize == 0u && st5.max_x == 0u && st5.dropped == 0u && st5.split == 0u);
    }

    // Active oversize records still clamp and record stats accurately.
    {
        Stats st2{};
        const auto d = ref_clamp_kind2(200000u, 2u, 1u, kMaxDim, st2);
        CHECK(d[0] == kMaxDim && d[1] == 2u && d[2] == 1u);
        CHECK(st2.oversize == 1u && st2.max_x == 200000u && st2.dropped == 1u);
    }
    {
        Stats st5{};
        const auto slots = ref_split_kind5(200000u, 2u, 1u, 4u, st5);
        CHECK(slots[0].x == kMaxDim && slots[1].x == kMaxDim && slots[2].x == kMaxDim &&
              slots[3].x == 200000u - 3u * kMaxDim);
        CHECK(slots[0].y == 2u && slots[0].z == 1u);
        CHECK(st5.oversize == 1u && st5.max_x == 200000u && st5.dropped == 0u && st5.split == 1u);
    }
}

}  // namespace

int main() {
    test_wgsl_zero_dim_canonicalization_kind2_and_kind5();
    test_zero_dim_semantics_model();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_indirect_clamp_zero_dim: ok");
    return 0;
}

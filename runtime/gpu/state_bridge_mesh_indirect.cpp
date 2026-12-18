// G66 ExecuteIndirect clamp / root-constant WGSL builders and mesh pipeline layout / vertex shader
// helpers declared in runtime/gpu/state_bridge.h.
// Extracted from state_bridge.cpp to keep state_bridge.cpp within its file line budget.

#include "gpu/root_descriptor_reloc.h"
#include "gpu/rt_bvh_builder_bridge.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"
#include "gpu/state_bridge_mesh_indirect.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace playgta6::gpu::bridge {

// ---- G66: ExecuteIndirect clamp pass ----

const char* indirect_clamp_wgsl() noexcept {
    // One invocation per command. Params: the source record (word index and stride), the command
    // count, the count buffer word (when has_count), the record kind and the index buffer's element
    // count. Commands at or past the count buffer's value, or whose record does not fit in the
    // source buffer, are written as all zeros (no work). Indexed draws are clamped to the index
    // buffer, dispatches to the per-dimension workgroup limit. Every draw is cut to MAX_DRAW_WORK
    // vertices (indices) x instances and every dispatch to MAX_GROUPS workgroups in all: a garbage
    // record (GPU-written arguments) would otherwise keep the GPU busy for seconds (a TDR, device lost).
    // MAX_GROUPS is 2^18 (16.7M invocations of a 64-wide group), below the 2^22 of a direct dispatch (a
    // CPU-chosen count): the std-pack boot's hung submit held one compute pass with 91 indirect dispatches
    // behind a counter-clear kernel whose translated count is never loaded (0x56d744a4394aeb41), and 91 of
    // them cut at 2^22 is ~24G invocations, far past the ~2 s Windows' TDR allows.
    // EXPECT_KIND: the bridge runs one pipeline per kind (indirect_clamp_wgsl_for_kind) and a pass
    // whose parameters name another kind writes all zeros. The parameters live in the root-constant
    // ring, whose CPU writes reach the GPU ahead of the span's passes; a ring reuse inside one span
    // hands a clamp another execution's parameters, and a mesh window filled as a draw record made its
    // DrawIndirect (window + 12) read garbage counts: DXGI_ERROR_DEVICE_HUNG (#2419).
    // Kind 5 splits a dispatch over p.index_limit 256-byte slots (indirect_dispatch_split.h, whose
    // plan() mirrors split_dispatch); kinds 2 and 5 count oversize records into `stats` (binding 4).
    return R"(const EXPECT_KIND: u32 = 0xFFFFFFFFu;
const MAX_DRAW_WORK: u32 = 67108864u;
const MAX_GROUPS: u32 = 262144u;
const MAX_DIM: u32 = 65535u;
const MAX_SPLIT_GROUPS: u32 = 4194304u;
const MAX_BOGUS_DIM: u32 = 16777216u;
const MAX_RECTLIST_START_RECTS: u32 = 715827882u;
fn cut_instances(per_instance: u32, instances: u32) -> u32 {
    if (per_instance == 0u || instances <= MAX_DRAW_WORK / per_instance) {
        return instances;
    }
    return max(MAX_DRAW_WORK / per_instance, 1u);
}
struct Params {
    src_word: u32,
    stride_words: u32,
    count: u32,
    count_word: u32,
    has_count: u32,
    kind: u32,
    index_limit: u32,
    group_limit: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> cnt: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;

// stats: [0] records over MAX_DIM in a dimension, [1] their largest x, [2] records cut (work
// dropped), [3] records split over more than one slot, [4..35] up to 16 (tag, max_x) pairs.
fn note_dispatch(x: u32, y: u32, z: u32, gx: u32, gy: u32, gz: u32, tag: u32) {
    if (x == 0u || y == 0u || z == 0u) {
        return;
    }
    if (x > MAX_DIM || y > MAX_DIM || z > MAX_DIM) {
        atomicAdd(&stats[0], 1u);
        atomicMax(&stats[1], x);
        if (tag != 0u) {
            for (var s = 0u; s < 16u; s = s + 1u) {
                let idx = 4u + s * 2u;
                let cur = atomicLoad(&stats[idx]);
                if (cur == tag) {
                    atomicMax(&stats[idx + 1u], x);
                    break;
                }
                if (cur == 0u) {
                    let r = atomicCompareExchangeWeak(&stats[idx], 0u, tag);
                    if (r.exchanged || r.old_value == tag) {
                        atomicMax(&stats[idx + 1u], x);
                        break;
                    }
                }
            }
        }
    }
    if (gx < x || gy < y || gz < z) {
        atomicAdd(&stats[2], 1u);
    }
}
// One record over `slots` 256-byte slots at `out`: slot k = (x_k, y, z, 0, k * MAX_DIM, 0, 0, 0,
// x, y, z, 0), x_k the slot's share of x (0 past the end). y and z are clamped, x is cut to the
// slots and to MAX_SPLIT_GROUPS in all. A zero dimension canonicalizes every slot to (0, 1, 1)
// without recording oversize stats.
fn split_dispatch(out: u32, rx: u32, ry: u32, rz: u32, slots: u32, tag: u32) {
    let bogus = rx > MAX_BOGUS_DIM || ry > MAX_BOGUS_DIM || rz > MAX_BOGUS_DIM;
    var x = select(min(rx, slots * MAX_DIM), min(rx, MAX_DIM), bogus);
    var y = min(ry, MAX_DIM);
    var z = min(rz, MAX_DIM);
    if (x == 0u || y == 0u || z == 0u) {
        x = 0u;
        y = 1u;
        z = 1u;
    } else {
        if (x > MAX_SPLIT_GROUPS / (y * z)) {
            x = max(MAX_SPLIT_GROUPS / (y * z), 1u);
        }
        note_dispatch(rx, ry, rz, x, y, z, tag);
        if (x > MAX_DIM) {
            atomicAdd(&stats[3], 1u);
        }
    }
    for (var k = 0u; k < slots; k = k + 1u) {
        let s = out + k * 64u;
        let b = k * MAX_DIM;
        var xk = 0u;
        if (b < x) {
            xk = min(x - b, MAX_DIM);
        }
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

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p.count) {
        return;
    }
    var words = 4u;
    var out_words = 4u;
    if (p.kind == 1u) {
        words = 5u;
        out_words = 5u;
    } else if (p.kind == 6u) {
        words = 5u;
        out_words = 4u;
    } else if (p.kind == 2u || p.kind == 5u) {
        words = 3u;
        out_words = 3u;
    } else if (p.kind == 3u) {
        words = 3u;
        out_words = 7u;
    }
    var n = p.count;
    if (p.has_count != 0u) {
        n = 0u;
        if (p.count_word < arrayLength(&cnt)) {
            n = min(cnt[p.count_word], p.count);
        }
    }
    let base = p.src_word + i * p.stride_words;
    let kind_ok = EXPECT_KIND == 0xFFFFFFFFu || p.kind == EXPECT_KIND;
    let live = kind_ok && i < n && base < arrayLength(&src) && words <= arrayLength(&src) - base;
    let slots = clamp(p.index_limit & 0xFFu, 1u, 32u);
    let shader_tag = p.index_limit >> 8u;
    var out = i * out_words;
    if (p.kind == 5u) {
        out = i * slots * 64u;
    }
    for (var k = 0u; k < out_words; k = k + 1u) {
        var v = 0u;
        if (live && k < words) {
            v = src[base + k];
        }
        dst[out + k] = v;
    }
    if (p.kind == 5u) {
        split_dispatch(out, dst[out], dst[out + 1u], dst[out + 2u], slots, shader_tag);  // a dead record: all slots zero
        return;
    }
    if (!live) {
        return;
    }
    if (p.kind == 0u) {
        let vertices = min(dst[out], MAX_DRAW_WORK);
        dst[out] = vertices;
        dst[out + 1u] = cut_instances(vertices, dst[out + 1u]);
    } else if (p.kind == 4u) {
        let rects = min(dst[out] / 3u, MAX_DRAW_WORK / 6u);
        let vertices = rects * 6u;
        dst[out] = vertices;
        dst[out + 1u] = cut_instances(vertices, dst[out + 1u]);
        let start_rects = min(dst[out + 2u] / 3u, MAX_RECTLIST_START_RECTS);
        dst[out + 2u] = start_rects * 6u;
    } else if (p.kind == 6u) {
        let max_rects = p.index_limit / 3u;
        let start_rects = min(dst[out + 2u] / 3u, min(max_rects, MAX_RECTLIST_START_RECTS));
        let avail_rects = max_rects - start_rects;
        let rects = min(dst[out] / 3u, min(avail_rects, MAX_DRAW_WORK / 6u));
        let vertices = rects * 6u;
        dst[out] = vertices;
        dst[out + 1u] = cut_instances(vertices, dst[out + 1u]);
        dst[out + 2u] = start_rects * 6u;
        dst[out + 3u] = src[base + 4u];
    } else if (p.kind == 1u) {
        let first = dst[out + 2u];
        var indices = 0u;
        if (first < p.index_limit) {
            indices = min(dst[out], p.index_limit - first);
        }
        indices = min(indices, MAX_DRAW_WORK);
        dst[out] = indices;
        dst[out + 1u] = cut_instances(indices, dst[out + 1u]);
    } else if (p.kind == 2u) {
        let rx = dst[out];
        let ry = dst[out + 1u];
        let rz = dst[out + 2u];
        var x = min(rx, p.group_limit);
        var y = min(ry, p.group_limit);
        var z = min(rz, p.group_limit);
        if (x == 0u || y == 0u || z == 0u) {
            x = 0u;
            y = 1u;
            z = 1u;
        } else {
            if (y > MAX_GROUPS / x) {
                y = max(MAX_GROUPS / x, 1u);
            }
            if (z > MAX_GROUPS / (x * y)) {
                z = max(MAX_GROUPS / (x * y), 1u);
            }
            note_dispatch(rx, ry, rz, x, y, z, shader_tag);
        }
        dst[out] = x;
        dst[out + 1u] = y;
        dst[out + 2u] = z;
    } else if (p.kind == 3u) {
        // Mesh dispatch: x, y, z groups, each at most MAX_DIM and x * y * z at most group_limit (the
        // records the output buffer holds; the translated stage indexes its record by the linear
        // group x + nx * (y + ny * z)). y, then z, are cut first, as for dispatches. A zero dimension
        // is no work. The draw that follows covers index_limit (max primitives * 3) vertices per group.
        let total = min(p.group_limit, MAX_GROUPS);
        var x = min(min(dst[out], MAX_DIM), total);
        var y = min(dst[out + 1u], MAX_DIM);
        var z = min(dst[out + 2u], MAX_DIM);
        if (x == 0u || y == 0u || z == 0u) {
            x = 0u;
            y = 1u;
            z = 1u;
        }
        if (x != 0u && y > total / x) {
            y = max(total / x, 1u);
        }
        if (x != 0u && z > total / (x * y)) {
            z = max(total / (x * y), 1u);
        }
        dst[out] = x;
        dst[out + 1u] = y;
        dst[out + 2u] = z;
        dst[out + 3u] = x * y * z * p.index_limit;
        dst[out + 4u] = 1u;
    }
}
)";
}

std::string indirect_clamp_wgsl_for_kind(uint32_t kind) {
    std::string wgsl = indirect_clamp_wgsl();
    static constexpr char kAny[] = "const EXPECT_KIND: u32 = 0xFFFFFFFFu;";
    const size_t at = wgsl.find(kAny);
    if (at != std::string::npos) {
        wgsl.replace(at, sizeof(kAny) - 1, "const EXPECT_KIND: u32 = " + std::to_string(kind) + "u;");
    }
    return wgsl;
}

uint32_t indirect_output_bytes(IndirectKind kind) noexcept {
    switch (kind) {
    case IndirectKind::Draw: return 16u;
    case IndirectKind::DrawIndexed: return 20u;
    case IndirectKind::Dispatch: return 12u;
    case IndirectKind::DispatchMesh: return 28u;
    }
    return 16u;
}

const char* indirect_constants_wgsl() noexcept {
    // One invocation per command. Slots of dead commands (past the count buffer's value, or whose
    // record does not fit in the source buffer) keep the parameter's current values.
    return R"(@group(0) @binding(0) var<storage, read_write> chunk: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> cnt: array<u32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let count = chunk[2];
    if (i >= count) {
        return;
    }
    let nargs = chunk[5];
    var n = count;
    if (chunk[4] != 0u) {
        n = 0u;
        if (chunk[3] < arrayLength(&cnt)) {
            n = min(cnt[chunk[3]], count);
        }
    }
    let base = chunk[0] + i * chunk[1];
    let live = i < n && base < arrayLength(&src) && chunk[7] <= arrayLength(&src) - base;
    for (var j = 0u; j < nargs; j = j + 1u) {
        let a = 8u + 4u * j;
        let slot = chunk[6] + (i * nargs + j) * 64u;
        let basew = 64u + 64u * j;
        for (var k = 0u; k < 64u; k = k + 1u) {
            chunk[slot + k] = chunk[basew + k];
        }
        if (live) {
            for (var k = 0u; k < chunk[a + 2u]; k = k + 1u) {
                let d = chunk[a + 1u] + k;
                if (d < 64u) {
                    chunk[slot + d] = src[base + chunk[a] + k];
                }
            }
        }
    }
}
)";
}

// ---- G66: mesh pipelines ----

bool valid_mesh_output_layout(const MeshOutputLayout& l) noexcept {
    return l.max_vertices >= 1 && l.max_vertices <= 256 && l.max_primitives >= 1 && l.max_primitives <= 256 &&
           l.vertex_words >= 4 && l.vertex_words % 4 == 0 && l.vertex_words <= 4 + 4 * kMaxMeshAttributes;
}

uint32_t mesh_group_record_words(const MeshOutputLayout& l) noexcept {
    return 4u + l.max_vertices * l.vertex_words + l.max_primitives * 3u;
}

uint32_t mesh_max_groups(const MeshOutputLayout& l) noexcept {
    if (!valid_mesh_output_layout(l)) {
        return 0;
    }
    const uint64_t fit = kMeshOutputBytes / (uint64_t{mesh_group_record_words(l)} * 4u);
    return static_cast<uint32_t>(std::min<uint64_t>(fit, kMaxIndirectWorkgroups));
}

namespace {

bool is_wgsl_ws(char c) noexcept { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

bool is_wgsl_id(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

std::string_view trim_wgsl(std::string_view s) noexcept {
    size_t b = 0, e = s.size();
    while (b < e && is_wgsl_ws(s[b])) ++b;
    while (e > b && is_wgsl_ws(s[e - 1])) --e;
    return s.substr(b, e - b);
}

std::string strip_wgsl_comments_simple(std::string_view src) {
    std::string out;
    out.reserve(src.size());
    for (size_t i = 0; i < src.size();) {
        if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '/') {
            i += 2;
            while (i < src.size() && src[i] != '\n') ++i;
            out.push_back(' ');
        } else if (i + 1 < src.size() && src[i] == '/' && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) ++i;
            i = (i + 1 < src.size()) ? i + 2 : src.size();
            out.push_back(' ');
        } else {
            out.push_back(src[i++]);
        }
    }
    return out;
}

size_t find_matching_delim(std::string_view s, size_t open_pos, char open_ch, char close_ch) noexcept {
    int depth = 0;
    for (size_t i = open_pos; i < s.size(); ++i) {
        if (s[i] == open_ch) ++depth;
        else if (s[i] == close_ch && --depth == 0) return i;
    }
    return std::string_view::npos;
}

bool is_wgsl_integer_type(std::string_view raw) noexcept {
    std::string compact;
    compact.reserve(raw.size());
    for (char c : raw) {
        if (!is_wgsl_ws(c)) compact.push_back(c);
    }
    if (compact == "u32" || compact == "i32") return true;
    if (compact.size() == 5 && compact.compare(0, 3, "vec") == 0 && compact[3] >= '2' && compact[3] <= '4' &&
        (compact[4] == 'u' || compact[4] == 'i')) {
        return true;
    }
    return compact == "vec2<u32>" || compact == "vec3<u32>" || compact == "vec4<u32>" ||
           compact == "vec2<i32>" || compact == "vec3<i32>" || compact == "vec4<i32>";
}

void split_top_commas(std::string_view s, std::vector<std::string_view>* out) {
    out->clear();
    int paren = 0, angle = 0, brace = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(') ++paren;
        else if (c == ')' && paren > 0) --paren;
        else if (c == '<') ++angle;
        else if (c == '>' && angle > 0) --angle;
        else if (c == '{') ++brace;
        else if (c == '}' && brace > 0) --brace;
        else if (c == ',' && paren == 0 && angle == 0 && brace == 0) {
            out->push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    if (start < s.size()) out->push_back(s.substr(start));
}

bool find_struct_body(std::string_view stripped, std::string_view name, std::string_view* body) noexcept {
    for (size_t pos = stripped.find("struct"); pos != std::string_view::npos; pos = stripped.find("struct", pos + 6)) {
        if ((pos > 0 && is_wgsl_id(stripped[pos - 1])) ||
            (pos + 6 < stripped.size() && is_wgsl_id(stripped[pos + 6]))) {
            continue;
        }
        size_t cur = pos + 6;
        while (cur < stripped.size() && is_wgsl_ws(stripped[cur])) ++cur;
        const size_t id_start = cur;
        while (cur < stripped.size() && is_wgsl_id(stripped[cur])) ++cur;
        if (stripped.substr(id_start, cur - id_start) != name) continue;
        while (cur < stripped.size() && is_wgsl_ws(stripped[cur])) ++cur;
        if (cur >= stripped.size() || stripped[cur] != '{') continue;
        const size_t close_b = find_matching_delim(stripped, cur, '{', '}');
        if (close_b == std::string_view::npos) return false;
        *body = stripped.substr(cur + 1, close_b - cur - 1);
        return true;
    }
    return false;
}

void scan_frag_io_item(std::string_view stripped, std::string_view item, uint32_t* mask, bool allow_struct) {
    const std::string_view t = trim_wgsl(item);
    if (t.empty()) return;
    bool has_loc = false, has_builtin = false, is_flat = false;
    uint32_t loc = 0;
    size_t cur = 0;
    while (cur < t.size()) {
        while (cur < t.size() && is_wgsl_ws(t[cur])) ++cur;
        if (cur >= t.size() || t[cur] != '@') break;
        ++cur;
        while (cur < t.size() && is_wgsl_ws(t[cur])) ++cur;
        const size_t astart = cur;
        while (cur < t.size() && is_wgsl_id(t[cur])) ++cur;
        const std::string_view aname = t.substr(astart, cur - astart);
        while (cur < t.size() && is_wgsl_ws(t[cur])) ++cur;
        std::string_view aargs;
        if (cur < t.size() && t[cur] == '(') {
            const size_t close_p = find_matching_delim(t, cur, '(', ')');
            if (close_p == std::string_view::npos) return;
            aargs = trim_wgsl(t.substr(cur + 1, close_p - cur - 1));
            cur = close_p + 1;
        }
        if (aname == "builtin") {
            has_builtin = true;
        } else if (aname == "location" && !aargs.empty()) {
            uint32_t v = 0;
            bool ok = true;
            for (char c : aargs) {
                if (c >= '0' && c <= '9') {
                    v = v * 10u + static_cast<uint32_t>(c - '0');
                } else if (c == 'u' || c == 'i') {
                    break;
                } else {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                has_loc = true;
                loc = v;
            }
        } else if (aname == "interpolate") {
            size_t e = 0;
            while (e < aargs.size() && is_wgsl_id(aargs[e])) ++e;
            if (aargs.substr(0, e) == "flat") {
                is_flat = true;
            }
        }
    }
    const size_t colon = t.find(':', cur);
    if (colon == std::string_view::npos) return;
    const std::string_view ty = trim_wgsl(t.substr(colon + 1));
    if (has_loc) {
        if (loc < kMaxMeshAttributes && (is_flat || is_wgsl_integer_type(ty))) {
            *mask |= (1u << loc);
        }
        return;
    }
    if (allow_struct && !has_builtin && !ty.empty()) {
        bool plain = true;
        for (char c : ty) {
            if (!is_wgsl_id(c)) {
                plain = false;
                break;
            }
        }
        std::string_view body;
        if (plain && find_struct_body(stripped, ty, &body)) {
            std::vector<std::string_view> members;
            split_top_commas(body, &members);
            for (const std::string_view m : members) {
                scan_frag_io_item(stripped, m, mask, false);
            }
        }
    }
}

}  // namespace

uint32_t extract_ps_flat_location_mask(std::string_view ps_wgsl) {
    if (ps_wgsl.empty()) {
        return 0u;
    }
    const std::string stripped = strip_wgsl_comments_simple(ps_wgsl);
    const std::string_view sv(stripped);
    for (size_t pos = 0; pos < sv.size(); ++pos) {
        if (sv[pos] != '@') continue;
        size_t cur = pos + 1;
        while (cur < sv.size() && is_wgsl_ws(sv[cur])) ++cur;
        const size_t astart = cur;
        while (cur < sv.size() && is_wgsl_id(sv[cur])) ++cur;
        if (sv.substr(astart, cur - astart) != "fragment") continue;
        while (cur < sv.size()) {
            while (cur < sv.size() && is_wgsl_ws(sv[cur])) ++cur;
            if (cur >= sv.size() || sv[cur] != '@') break;
            ++cur;
            while (cur < sv.size() && is_wgsl_ws(sv[cur])) ++cur;
            while (cur < sv.size() && is_wgsl_id(sv[cur])) ++cur;
            while (cur < sv.size() && is_wgsl_ws(sv[cur])) ++cur;
            if (cur < sv.size() && sv[cur] == '(') {
                const size_t close_p = find_matching_delim(sv, cur, '(', ')');
                if (close_p == std::string_view::npos) break;
                cur = close_p + 1;
            }
        }
        const size_t fstart = cur;
        while (cur < sv.size() && is_wgsl_id(sv[cur])) ++cur;
        if (sv.substr(fstart, cur - fstart) != "fn") continue;
        while (cur < sv.size() && is_wgsl_ws(sv[cur])) ++cur;
        while (cur < sv.size() && is_wgsl_id(sv[cur])) ++cur;
        while (cur < sv.size() && is_wgsl_ws(sv[cur])) ++cur;
        if (cur >= sv.size() || sv[cur] != '(') continue;
        const size_t close_p = find_matching_delim(sv, cur, '(', ')');
        if (close_p == std::string_view::npos) return 0u;
        uint32_t mask = 0u;
        std::vector<std::string_view> params;
        split_top_commas(sv.substr(cur + 1, close_p - cur - 1), &params);
        for (const std::string_view param : params) {
            scan_frag_io_item(sv, param, &mask, true);
        }
        return mask;
    }
    return 0u;
}

std::string mesh_draw_vertex_wgsl(const MeshOutputLayout& l, const MeshInterstageRemap* remap, uint32_t flat_mask) {
    const uint32_t attributes = l.vertex_words >= 4 ? (l.vertex_words - 4u) / 4u : 0u;
    const bool use_remap = remap != nullptr && remap->count > 0;
    const uint32_t out_count = use_remap ? std::min<uint32_t>(remap->count, kMaxMeshAttributes) : attributes;
    std::string w;
    w += "struct VsOut {\n    @builtin(position) position: vec4<f32>,\n";
    for (uint32_t a = 0; a < out_count; ++a) {
        w += "    @location(" + std::to_string(a) + ")";
        if (a < 32u && (flat_mask & (1u << a)) != 0u) {
            w += " @interpolate(flat)";
        }
        w += " a" + std::to_string(a) + ": vec4<f32>,\n";
    }
    w += "}\n";
    w += "@group(" + std::to_string(kMeshOutputGroup) + ") @binding(0) var<storage, read> ms_out: array<u32>;\n";
    w += "const RECORD_WORDS: u32 = " + std::to_string(mesh_group_record_words(l)) + "u;\n";
    w += "const MAX_VERTICES: u32 = " + std::to_string(l.max_vertices) + "u;\n";
    w += "const MAX_PRIMITIVES: u32 = " + std::to_string(l.max_primitives) + "u;\n";
    w += "const VERTEX_WORDS: u32 = " + std::to_string(l.vertex_words) + "u;\n";
    w += "const INDEX_BASE: u32 = " + std::to_string(4u + l.max_vertices * l.vertex_words) + "u;\n";
    w += R"(fn load4(w: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(ms_out[w], ms_out[w + 1u], ms_out[w + 2u], ms_out[w + 3u]));
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    var o: VsOut;
    // Unused primitives: all three corners at one point outside the depth range (no fragments).
    o.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    let per_group = MAX_PRIMITIVES * 3u;
    let g = vertex_index / per_group;
    let k = vertex_index % per_group;
    let prim = k / 3u;
    let rec = g * RECORD_WORDS;
    if (rec + RECORD_WORDS > arrayLength(&ms_out)) {
        return o;
    }
    let vertices = min(ms_out[rec], MAX_VERTICES);
    let primitives = min(ms_out[rec + 1u], MAX_PRIMITIVES);
    if (prim >= primitives) {
        return o;
    }
    let tri = rec + INDEX_BASE + prim * 3u;
    if (max(ms_out[tri], max(ms_out[tri + 1u], ms_out[tri + 2u])) >= vertices) {
        return o;
    }
    let v = rec + 4u + ms_out[tri + k % 3u] * VERTEX_WORDS;
    o.position = load4(v);
)";
    for (uint32_t a = 0; a < out_count; ++a) {
        const uint32_t src_slot = use_remap ? static_cast<uint32_t>(remap->slot[a]) : a;
        if (src_slot < attributes) {
            w += "    o.a" + std::to_string(a) + " = load4(v + " + std::to_string(4u + 4u * src_slot) + "u);\n";
        } else {
            w += "    o.a" + std::to_string(a) + " = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n";
        }
    }
    w += "    return o;\n}\n";
    return w;
}

uint64_t mesh_draw_vertex_identity(const MeshOutputLayout& l, const MeshInterstageRemap* remap,
                                   uint32_t flat_mask) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    const uint32_t words[4] = {0x4d534456u /* "MSDV" */, l.max_vertices, l.max_primitives, l.vertex_words};
    for (uint32_t word : words) {
        for (int b = 0; b < 4; ++b) {
            h ^= (word >> (8 * b)) & 0xFFu;
            h *= 0x100000001b3ull;
        }
    }
    if (remap != nullptr && remap->count > 0) {
        const uint32_t cnt = std::min<uint32_t>(remap->count, kMaxMeshAttributes);
        h ^= 0x52u;
        h *= 0x100000001b3ull;
        h ^= cnt & 0xFFu;
        h *= 0x100000001b3ull;
        for (uint32_t i = 0; i < cnt; ++i) {
            h ^= remap->slot[i];
            h *= 0x100000001b3ull;
        }
    }
    if (flat_mask != 0u) {
        h ^= 0x46u;  // 'F'
        h *= 0x100000001b3ull;
        for (int b = 0; b < 4; ++b) {
            h ^= (flat_mask >> (8 * b)) & 0xFFu;
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

void StateBridgeDevice::register_mesh_draw_vertex(uint64_t identity, const MeshOutputLayout& output,
                                                  const MeshInterstageRemap* remap) {
    MeshDrawVsSpec spec{output.max_vertices, output.max_primitives, output.vertex_words, remap != nullptr, {}};
    if (remap != nullptr) spec.remap = *remap;
    std::unique_lock lock(resources_mutex_);
    mesh_draw_vs_specs_[identity] = spec;
}

StateBridgeDevice::PipelineLayoutRecord* StateBridgeDevice::mesh_layout(PipelineLayoutRecord* base, uint32_t visibility,
                                                                        uint8_t binding_type) {
    std::lock_guard lock(objects_mutex_);
    if (base == nullptr || base->mesh_base != nullptr) {
        return nullptr;
    }
    const bool group3_runtime_owned = base->groups.size() > kMeshOutputGroup &&
                                      base->groups[kMeshOutputGroup] != nullptr &&
                                      base->groups[kMeshOutputGroup]->runtime_owned;
    if (!is_valid_mesh_base_group_count(base->groups.size(), kMeshOutputGroup, group3_runtime_owned)) {
        return nullptr;
    }
    const uint32_t mesh_spec = (visibility << 8) | binding_type;
    PipelineLayoutRecord*& found = mesh_layouts_[MeshLayoutKey{base, mesh_spec}];
    if (found != nullptr) {
        return found;
    }
    const size_t user_groups = std::min<size_t>(base->groups.size(), kMeshOutputGroup);
    std::vector<GroupLayoutRecord*> groups(base->groups.begin(), base->groups.begin() + user_groups);
    while (groups.size() < kMeshOutputGroup) {
        if (empty_group_layout_ == nullptr) {
            auto record = std::make_unique<GroupLayoutRecord>();
            record->id = allocate_id();
            record->header.id = record->id;
            record->runtime_owned = false;
            record->content_hash = hash_combine64(splitmix64(0), 0);
            record->content_hash = hash_combine64(record->content_hash, 0);
            empty_group_layout_ = record.get();
            group_layouts_by_hash_[record->content_hash].push_back(empty_group_layout_);
            group_layouts_.push_back(std::move(record));
        }
        groups.push_back(empty_group_layout_);
    }
    const RuntimeGroup3Key g3_key{
        base->rt_arena,
        base->ro_pack,
        base->st_spill,
        base->ro_pack_visibility,
        base->st_spill_visibility,
        base->dyn_heap,
        base->dyn_heap ? base->dyn_heap_extra_arenas : uint8_t{0},
        mesh_spec,
        base->ro_pack ? base->ro_pack_direct : 0u,
    };
    GroupLayoutRecord*& output = runtime_group3_layouts_[g3_key];
    if (output == nullptr) {
        auto record = std::make_unique<GroupLayoutRecord>();
        record->id = allocate_id();
        record->header.id = record->id;
        auto push_entry = [&](uint32_t binding, uint32_t vis, uint8_t btype) {
            GpuBindGroupLayoutEntry entry{};
            entry.binding = binding;
            entry.visibility = vis;
            entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            entry.binding_type = btype;
            record->entries.push_back(entry);
            record->layout_entries.push_back(entry);
            record->joins.push_back(d3d::ShaderBinding{});
        };
        push_entry(0u, visibility, binding_type);
        if (base->ro_pack) {
            push_entry(ro_pack::kBindBuffer, base->ro_pack_visibility,
                       static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
        }
        for (uint32_t j = 0; j < g3_key.ro_pack_direct; ++j) {
            const GpuBindGroupLayoutEntry entry = ro_pack_direct::layout_entry(j, base->ro_pack_visibility);
            record->entries.push_back(entry);
            record->layout_entries.push_back(entry);
            record->joins.push_back(d3d::ShaderBinding{});
        }
        if (base->st_spill) {
            push_entry(st_spill::kBindBuffer, base->st_spill_visibility,
                       static_cast<uint8_t>(GpuBufferBindingType::Storage));
        }
        if (base->dyn_heap) {
            const uint32_t dyn_end = dyn_heap::kBindCtx + g3_key.dyn_heap_extra_arenas;
            for (uint32_t b = dyn_heap::kBindMeta; b <= dyn_end; ++b) {
                push_entry(b, GpuShaderStageBits::Compute,
                           static_cast<uint8_t>(b == dyn_heap::kBindCtx ? GpuBufferBindingType::Uniform
                                                                        : GpuBufferBindingType::ReadOnlyStorage));
            }
        }
        if (base->rt_arena) {
            for (uint32_t b = rt_arena::kBindArena0; b <= rt_arena::kBindStats; ++b) {
                push_entry(b, GpuShaderStageBits::Compute,
                           static_cast<uint8_t>(b == rt_arena::kBindDirectory
                                                    ? GpuBufferBindingType::ReadOnlyStorage
                                                    : GpuBufferBindingType::Storage));
            }
        }
        record->header.entry_count = static_cast<uint32_t>(record->layout_entries.size());
        record->runtime_owned = true;
        output = record.get();
        group_layouts_.push_back(std::move(record));
    }
    groups.push_back(output);
    auto layout = std::make_unique<PipelineLayoutRecord>();
    layout->id = allocate_id();
    layout->groups = std::move(groups);
    layout->rt_arena = base->rt_arena;
    layout->rt_address_sources = base->rt_address_sources;
    layout->ro_pack = base->ro_pack;
    layout->ro_pack_visibility = base->ro_pack_visibility;
    layout->ro_pack_direct = base->ro_pack_direct;
    layout->ro_pack_entries = base->ro_pack_entries;
    layout->dyn_heap = base->dyn_heap;
    layout->dyn_heap_arena1 = base->dyn_heap_arena1;
    layout->dyn_heap_extra_arenas = base->dyn_heap_extra_arenas;
    layout->st_spill = base->st_spill;
    layout->st_spill_visibility = base->st_spill_visibility;
    layout->st_spill_entries = base->st_spill_entries;
    layout->mesh_base = base;
    layout->mesh_spec = mesh_spec;
    found = layout.get();
    pipeline_layouts_.push_back(std::move(layout));
    return found;
}

uint32_t StateBridgeDevice::mesh_output_group(const GroupLayoutRecord& group, CommandEncoder& encoder) {
    std::lock_guard lock(objects_mutex_);
    if (mesh_output_buffer_ == 0) {
        mesh_output_buffer_ = allocate_id();
        emit_device_object(mesh_output_buffer_, encoder, [&](CommandEncoder& dst) {
            dst.create_buffer(mesh_output_buffer_, GpuBufferUsage::Storage, kMeshOutputBytes);
        });
        mesh_output_buffer_cached_.store(mesh_output_buffer_, std::memory_order_release);
    }
    uint32_t& id = mesh_output_groups_[group.id];
    if (id == 0) {
        id = allocate_id();
        GpuBindGroupEntry2 e{};
        e.binding = 0;
        e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e.resource_id = mesh_output_buffer_;
        GpuCreateBindGroup2Payload g{};
        g.id = id;
        g.layout_id = group.id;
        g.entry_count = 1;
        emit_device_object(id, encoder, [&](CommandEncoder& dst) {
            dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), &e, sizeof(e));
        });
    }
    return id;
}

void StateBridgeDevice::ensure_mesh_pipeline_materialized(MeshPipelineState* state) {
    if (state == nullptr || state->materialized_.load(std::memory_order_acquire)) [[likely]] {
        return;
    }
    std::lock_guard lock(mesh_materialize_mutex_);
    if (state->materialized_.load(std::memory_order_relaxed)) {
        return;
    }

    // Build compute sub-object (`stage_`) with its mesh-extended layout and deduplicated plans.
    std::unique_ptr<ComputePipelineState> stage(new ComputePipelineState());
    pso::D3D12ComputePsoDesc stage_desc{};
    stage_desc.cs = state->mesh_shader_;
    stage_desc.root_signature_id = state->root_signature_id_;
    stage->key_ = pso::make_compute_pipeline_key(stage_desc);
    stage->root_signature_ = state->root_signature_;
    stage->cs_module_id_ = state->stage_cs_module_id_;
    stage->diagnostics_ = state->stage_diagnostics_;
    if (state->stage_base_layout_ != nullptr) {
        stage->layout_ = mesh_layout(state->stage_base_layout_, GpuShaderStageBits::Compute,
                                     static_cast<uint8_t>(GpuBufferBindingType::Storage));
        if (stage->layout_ != nullptr && state->root_signature_ != nullptr) {
            stage->plans_ = intern_bind_group_plans(*state->root_signature_, stage->layout_, d3d::WebGpuStage::Compute);
            stage->ro_pack_plan_ = build_ro_pack_plan(*state->root_signature_, stage->layout_, d3d::WebGpuStage::Compute);
            stage->st_spill_plan_ =
                build_st_spill_plan(*state->root_signature_, stage->layout_, d3d::WebGpuStage::Compute);
        }
    }
    if (stage->cs_module_id_ != 0) {
        stage->pipeline_id_ = pipeline_cache_->acquire(stage->key_).pipeline_id;
    }

    // Build graphics sub-object (`draw_`) with its mesh-extended layout and deduplicated plans.
    pso::D3D12GraphicsPsoDesc draw_desc{};
    draw_desc.root_signature_id = state->root_signature_id_;
    draw_desc.vs = state->draw_vs_;
    draw_desc.ps = state->draw_ps_;
    if (state->draw_state_ != nullptr) {
        const MeshDrawState& ds = *state->draw_state_;
        draw_desc.ds = ds.ds;
        draw_desc.hs = ds.hs;
        draw_desc.gs = ds.gs;
        draw_desc.as = ds.as;
        draw_desc.ms = ds.ms;
        draw_desc.ps_output_mask = ds.ps_output_mask;
        draw_desc.stream_output_enabled = ds.stream_output_enabled;
        draw_desc.BlendState = ds.blend_state;
        draw_desc.SampleMask = ds.sample_mask;
        draw_desc.RasterizerState = ds.rasterizer_state;
        draw_desc.DepthStencilState = ds.depth_stencil_state;
        draw_desc.IBStripCutValue = ds.ib_strip_cut_value;
        draw_desc.PrimitiveTopologyType = ds.primitive_topology_type;
        draw_desc.NumRenderTargets = ds.num_render_targets;
        for (uint32_t i = 0; i < pso::kD3D12SimultaneousRenderTargetCount; ++i) {
            draw_desc.RTVFormats[i] = ds.rtv_formats[i];
        }
        draw_desc.DSVFormat = ds.dsv_format;
        draw_desc.SampleDesc = ds.sample_desc;
    }
    pso::PipelineKeyOptions key_options;
    key_options.features = options_.features;
    key_options.max_color_attachment_bytes_per_sample = options_.max_color_attachment_bytes_per_sample;
    std::unique_ptr<GraphicsPipelineState> draw(new GraphicsPipelineState(draw_desc, key_options));
    draw->root_signature_ = state->root_signature_;
    draw->vs_module_id_ = state->draw_vs_module_id_;
    draw->fs_module_id_ = state->draw_fs_module_id_;
    draw->diagnostics_ = state->draw_diagnostics_;
    if (state->draw_base_layout_ != nullptr) {
        draw->layout_ = mesh_layout(state->draw_base_layout_, GpuShaderStageBits::Vertex,
                                    static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
        if (draw->layout_ != nullptr && state->root_signature_ != nullptr) {
            draw->plans_ = intern_bind_group_plans(*state->root_signature_, draw->layout_,
                                                   d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
            draw->ro_pack_plan_ = build_ro_pack_plan(*state->root_signature_, draw->layout_,
                                                     d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
        }
    }

    state->stage_ = std::move(stage);
    state->draw_ = std::move(draw);
    state->draw_state_.reset();
    state->materialized_.store(true, std::memory_order_release);
}

bool CommandListBridge::prepare_mesh_stage() {
    device_.ensure_mesh_pipeline_materialized(mesh_pso_);
    ComputePipelineState* stage = mesh_pso_->stage_.get();
    if (stage == nullptr || stage->layout_ == nullptr || stage->plans_ == nullptr ||
        stage->plans_->size() != stage->layout_->groups.size() ||
        prepare_compute_dispatch(stage, d3d::BindPoint::Graphics) == nullptr) {
        return false;
    }
    return true;
}

bool CommandListBridge::prepare_mesh_draw() {
    device_.ensure_mesh_pipeline_materialized(mesh_pso_);
    GraphicsPipelineState* draw = mesh_pso_->draw_.get();
    if (draw == nullptr || draw->layout_ == nullptr || draw->plans_ == nullptr ||
        draw->plans_->size() != draw->layout_->groups.size()) {
        return false;
    }
    if (graphics_pso_ != draw) {
        graphics_pso_ = draw;
        tracker_.SetPipelineState(&draw->pso_);
    }
    // The emulated mesh output is a triangle list whatever topology the list has set.
    const pso::D3DPrimitiveTopology topology = tracker_.variant_state().topology;
    tracker_.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    const bool ok = prepare_render_draw();
    tracker_.IASetPrimitiveTopology(topology);
    return ok;
}

void CommandListBridge::mesh_compute_prologue(ComputePipelineState* stage,
                                              bool copy_in_write_only,
                                              std::vector<StorageRedirect>* active) {
    collect_active_compute_redirects(compute_groups_, redirects_, active);
    if (!active->empty()) {
        note_redirects_used(*active);
    }
    bool copied_in = emit_compute_redirects_in(
        *active,
        copy_in_write_only,
        [this](const StorageRedirect& r) { return emit_stencil_twin_in(r); },
        [this](const StorageRedirect& r) { return emit_depth_twin_in(r); },
        [this](const StorageRedirect& r) { emit_storage_conversion(r, true); });
    copied_in = emit_home_copies(true) || copied_in;
    if (copied_in && stage != nullptr) {
        rebind_compute_stage(stage, d3d::BindPoint::Graphics);  // the mesh stage reads graphics root arguments
    }
}

void CommandListBridge::rebind_compute_stage(ComputePipelineState* state, d3d::BindPoint bind_point) {
    rebind_compute_pipeline_and_groups(encoder_, state->pipeline_id_, compute_groups_);
    // A group whose bound record was dropped while the helpers were recorded (its bind group retired)
    // was not set again above, so the slot still holds the helper's group: Dawn rejects the stage's
    // dispatch with a bind group layout mismatch and the whole command buffer is lost. Look the stage's
    // groups up again; apply_bind_groups sets only what differs from the records.
    if (state->layout_ == nullptr || state->plans_ == nullptr ||
        state->plans_->size() != state->layout_->groups.size() ||
        !compute_groups_need_rebuild(compute_groups_, state->layout_->groups)) {
        return;
    }
    ++stats_.compute_groups_rebuilt;
    apply_bind_groups(bind_point, state->layout_, state->plans_, &compute_groups_, false);
}

void CommandListBridge::mesh_compute_epilogue(ComputePipelineState* stage,
                                              std::vector<StorageRedirect>* active) {
    if (dyn_heap::enabled()) {
        note_dyn_heap_writes();
    }
    const bool homes_out = emit_home_copies(false);
    if (stage != nullptr && stage->layout_ != nullptr && stage->layout_->dyn_heap) {
        pass_home_tracker_.freshness().invalidate_all();
    }
    record_compute_written_textures(compute_groups_, &dispatch_written_);
    flush_st_spill();
    if (stage != nullptr && stage->layout_ != nullptr && stage->layout_->rt_arena) {
        GpuReadbackBufferPayload rb{};
        uint32_t stats_buffer = 0;
        if (device_.rt_fault_readback_begin(&rb, &stats_buffer)) {
            Readback(GpuOpcode::ReadbackBuffer, &rb, sizeof(rb), stats_buffer, kGpuPacketFlagNonBlockingReadback);
        }
    }
    emit_compute_redirects_out(
        *active,
        [this](const StorageRedirect& r) {
            for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
                stencil_twin_.note_twin_written(r.texture, r.mip, layer);
            }
            stencil_twin_flush_[r.texture] = r;
            emit_stencil_twin_out(r);
        },
        [this](const StorageRedirect& r) {
            for (uint32_t layer = r.base_layer; layer < r.base_layer + r.layer_count; ++layer) {
                depth_twin_.note_twin_written(r.texture, r.mip, layer);
            }
            depth_twin_flush_[r.texture] = r;
            emit_depth_twin_out(r);
        },
        [this](const StorageRedirect& r) { emit_storage_conversion(r, false); });
    if (!active->empty() || homes_out) {
        compute_pipeline_bound_ = 0;
        compute_groups_.clear();
        active->clear();
    }
}

bool CommandListBridge::DispatchMesh(uint32_t x, uint32_t y, uint32_t z) {
    if (!writable()) {
        return false;
    }
    const uint64_t groups = uint64_t{x} * y * z;
    const uint32_t max_groups = mesh_pso_ != nullptr ? mesh_max_groups(mesh_pso_->output_) : 0u;
    if (mesh_pso_ == nullptr || x > kMaxIndirectWorkgroups || y > kMaxIndirectWorkgroups ||
        z > kMaxIndirectWorkgroups || groups > max_groups) {
        if (mesh_pso_ != nullptr && groups > max_groups) {
            static std::atomic<uint32_t> s_overflow_logs{0};
            if (s_overflow_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                std::fprintf(stderr,
                             "[mesh] DispatchMesh(%u, %u, %u) = %llu groups exceeds mesh output ring limit %u\n",
                             x, y, z, static_cast<unsigned long long>(groups), max_groups);
            }
        }
        ++stats_.mesh_skipped;
        diagnostics_ |= BridgeDiag::DrawSkipped;
        pending_st_spill_active_ = false;
        pending_st_spill_slice_ = {};
        return false;
    }
    if (groups == 0) {
        pending_st_spill_active_ = false;
        pending_st_spill_slice_ = {};
        return true;  // no groups
    }
    if (!prepare_mesh_stage()) {
        ++stats_.mesh_skipped;
        diagnostics_ |= BridgeDiag::DrawSkipped;
        return false;
    }
    ComputePipelineState* stage = mesh_pso_->stage_.get();
    std::vector<StorageRedirect> active;
    mesh_compute_prologue(stage, /*copy_in_write_only=*/true, &active);
    encoder_.dispatch_compute(x, y, z);
    ++stats_.dispatches;
    mesh_compute_epilogue(stage, &active);
    if (!prepare_mesh_draw()) {
        ++stats_.mesh_skipped;
        return false;
    }
    encoder_.draw(static_cast<uint32_t>(groups) * mesh_pso_->output_.max_primitives * 3u, 1, 0, 0);
    ++stats_.draws;
    ++stats_.mesh_dispatches;
    return true;
}

// ROADMAP N2 (#3380): a mesh stage reads its raw root SRVs (d3d::ShaderBinding::root_len_phase) past
// the view's word phase, carried in the binding size (root_phase_view_size). Such a view is bound from
// the 256-byte aligned address below it: raw VAs share a relocated window (try_relocate_raw_root_storage),
// a view inside a buffer needs no copy. False leaves the entry to the plain path (null, retired, no home).
bool CommandListBridge::bind_root_phase_entry(const StateBridgeDevice::GroupLayoutRecord& group, size_t i,
                                              const d3d::BindGroupEntry& e, GpuBindGroupEntry2* out) {
    const GpuBindGroupLayoutEntry& layout = group.entries[i];
    if (i >= group.joins.size() || !group.joins[i].root_len_phase ||
        layout.type != static_cast<uint8_t>(GpuBindingLayoutType::Buffer) ||
        layout.binding_type != static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage)) {
        return false;
    }
    uint32_t id = 0;
    uint64_t va = 0, size = 0, home = 0;
    if (e.kind == d3d::BindResourceKind::Null) {
        RawRootStorageBinding sb{};
        if (e.offset == 0 || !try_relocate_raw_root_storage(e.offset, device_.options(), &sb, /*len_phase=*/true)) {
            return false;
        }
        pending_relocations_.push_back({static_cast<uint32_t>(i), true, sb.reloc_va, sb.reloc_size, 0, sb.buffer_id,
                                        sb.reloc_offset});
        id = sb.buffer_id;
        home = sb.bind_offset;
        size = sb.bind_size;
    } else if (e.kind == d3d::BindResourceKind::Buffer && e.resource_id != 0 && !device_.retired(e.resource_id)) {
        const uint64_t aligned = e.offset & ~(kRootPhaseAlign - 1u);
        const uint64_t allocated = device_.buffer_allocated_size(e.resource_id);
        uint64_t avail = allocated > aligned ? allocated - aligned : 0;
        // A root CBV bound as ReadOnlyStorage with root_len_phase covers the remainder of the buffer,
        // never a 64 KiB uniform slice (including prewarmed layouts lacking allow_any_readonly_buffer).
        const bool truncated_root_cbv = e.size == d3d::kMaxUniformBindingSize &&
                                        group.joins[i].register_class == d3d::DescriptorRangeType::Cbv;
        if (e.size != 0 && !truncated_root_cbv) {
            avail = std::min(avail, e.offset - aligned + e.size);
        }
        id = e.resource_id;
        home = aligned;
        size = root_phase_view_size(avail, e.offset - aligned);
        if (size == 0) {
            // Too little past the view for a phase-encoded size: a copy of whole 256-byte blocks from the
            // view's first byte (phase 0), as the plain path copies an unaligned view.
            const uint64_t room = allocated > e.offset ? allocated - e.offset : 0;
            const uint64_t base = device_.buffer_gpu_va(e.resource_id);
            va = base + e.offset;
            const uint64_t reloc_span = (e.size != 0 && !truncated_root_cbv) ? e.size : room;
            size = (std::min(reloc_span, kMaxRootStorageRelocBytes) + kRootPhaseAlign - 1u) & ~(kRootPhaseAlign - 1u);
            if (base == 0 || size == 0 || !device_.options().relocate_storage ||
                !device_.options().relocate_storage(va, size, &id, &home)) {
                return false;
            }
            pending_relocations_.push_back({static_cast<uint32_t>(i), true, va, size, 0, id, home});
        }
    } else {
        return false;
    }
    out->resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    out->resource_id = id;
    out->offset = home;
    out->size = size;
    note_recorded_resource(id);
    if (e.kind == d3d::BindResourceKind::Null || va != 0) {
        ++stats_.storage_relocated;
    }
    return true;
}

namespace {

uint32_t root_signature_total_dwords(const d3d::RootSignatureDesc& rs) noexcept {
    uint32_t total = 0;
    for (const d3d::RootParameterDesc& p : rs.parameters) {
        switch (p.parameter_type) {
            case d3d::RootParameterType::DescriptorTable: total += 1u; break;
            case d3d::RootParameterType::Constants32Bit: total += p.num_32bit_values; break;
            case d3d::RootParameterType::Cbv:
            case d3d::RootParameterType::Srv:
            case d3d::RootParameterType::Uav: total += 2u; break;
        }
    }
    return total;
}

bool is_implicit_compute_resource_heap_sgpr(const d3d::RootSignatureDesc& rs, uint32_t sgpr) noexcept {
    if ((rs.flags & d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed) == 0u) {
        return false;
    }
    return sgpr == kComputeUserDataBase + root_signature_total_dwords(rs);
}

}  // namespace

void populate_rt_dispatch_inputs(const d3d::RootArgumentState& root_args,
                                 d3d::BindPoint bind_point,
                                 const StateBridgeDevice& device,
                                 rt_residency::DispatchInputs* out) {
    if (out == nullptr) return;
    const d3d::BindPoint kBp = bind_point;
    const d3d::RootSignature* rs = root_args.root_signature(kBp);
    out->root_param = [&root_args, rs, kBp](uint32_t index, uint64_t* va) {
        if (rs == nullptr || index >= rs->parameter_count()) return false;
        const d3d::RootArgument& a = root_args.argument(kBp, index);
        if (!a.is_set || a.gpu_address == 0) return false;
        *va = a.gpu_address;
        return true;
    };
    out->root_constant = [&root_args, rs, kBp](uint32_t index, uint32_t dword, uint32_t* value) {
        if (rs == nullptr || index >= rs->parameter_count()) return false;
        const auto c = root_args.root_constants(kBp, index);
        if (dword >= c.size()) return false;
        *value = c[dword];
        return true;
    };
    out->user_data = [&root_args, rs, kBp](uint32_t sgpr, uint32_t* value) {
        uint32_t dword = 0;
        if (rs == nullptr) return false;
        const int pi = root_parameter_containing_user_sgpr(rs->desc(), true, sgpr, &dword, 0);
        if (pi < 0) return false;
        const d3d::RootParameterDesc& p = rs->desc().parameters[static_cast<size_t>(pi)];
        if (p.parameter_type == d3d::RootParameterType::Constants32Bit) {
            const auto c = root_args.root_constants(kBp, static_cast<uint32_t>(pi));
            if (dword >= c.size()) return false;
            *value = c[dword];
            return true;
        }
        if (p.parameter_type == d3d::RootParameterType::DescriptorTable) return false;
        const d3d::RootArgument& a = root_args.argument(kBp, static_cast<uint32_t>(pi));
        if (!a.is_set || a.gpu_address == 0 || dword > 1) return false;
        *value = dword == 0 ? static_cast<uint32_t>(a.gpu_address) : static_cast<uint32_t>(a.gpu_address >> 32);
        return true;
    };
    out->user_data_failure = [rs](uint32_t sgpr) {
        if (rs == nullptr) return rt_residency::Unresolved::NoInput;
        uint32_t dword = 0;
        const int pi = root_parameter_containing_user_sgpr(rs->desc(), true, sgpr, &dword, 0);
        if (pi < 0) {
            if (is_implicit_compute_resource_heap_sgpr(rs->desc(), sgpr)) {
                return rt_residency::Unresolved::DescriptorTable;
            }
            return rt_residency::Unresolved::OutOfRange;
        }
        if (rs->desc().parameters[static_cast<size_t>(pi)].parameter_type == d3d::RootParameterType::DescriptorTable) {
            return rt_residency::Unresolved::DescriptorTable;
        }
        return rt_residency::Unresolved::Unbound;
    };
    out->descriptor_table = [&root_args, rs, kBp](uint32_t sgpr, rt_residency::DescriptorTableRef* t) {
        uint32_t dword = 0;
        if (rs == nullptr || t == nullptr) return false;
        const int pi = root_parameter_containing_user_sgpr(rs->desc(), true, sgpr, &dword, 0);
        if (pi < 0) {
            if (!is_implicit_compute_resource_heap_sgpr(rs->desc(), sgpr)) return false;
            d3d::DescriptorHeap* heap = root_args.bound_heap(d3d::DescriptorHeapType::CbvSrvUav);
            t->is_implicit_heap = true;
            t->truncated = false;
            if (heap != nullptr && heap->desc().cpu_address != 0 && heap->increment() >= 32) {
                t->address = heap->desc().cpu_address;
                t->stride = heap->increment();
                t->count = static_cast<uint32_t>(
                    std::min<uint64_t>(heap->capacity(), rt_residency::kMaxTableDescriptors));
                t->heap_byte_size = static_cast<uint64_t>(heap->capacity()) * static_cast<uint64_t>(heap->increment());
            } else {
                t->address = 0;
                t->stride = 32;
                t->count = 0;
                t->heap_byte_size = 0;
            }
            return true;
        }
        const d3d::RootParameterDesc& p = rs->desc().parameters[static_cast<size_t>(pi)];
        if (p.parameter_type != d3d::RootParameterType::DescriptorTable) return false;
        const d3d::RootArgument& a = root_args.argument(kBp, static_cast<uint32_t>(pi));
        if (!a.is_set || a.heap == nullptr || a.heap->desc().cpu_address == 0 || a.base_index >= a.heap->capacity() ||
            a.heap->increment() < 32) {
            return false;
        }
        uint64_t slots = 0;
        for (const d3d::DescriptorRangeDesc& r : p.ranges) slots += r.num_descriptors;
        const uint64_t avail = a.heap->capacity() - a.base_index;
        t->is_implicit_heap = false;
        t->truncated = slots > avail;
        t->count = static_cast<uint32_t>(
            std::min<uint64_t>(std::min(slots, avail), rt_residency::kMaxTableDescriptors + 1));
        t->stride = a.heap->increment();
        t->address = a.heap->desc().cpu_address + uint64_t{a.base_index} * t->stride;
        return true;
    };
    out->read_guest = [&device](uint64_t addr, void* dst, size_t bytes) {
        return device.rt_read_guest(addr, dst, bytes);
    };
    out->known_tlas_addresses = [](std::vector<uint64_t>* tlas_out) {
        rt_bvh_bridge::copy_known_tlas_addresses(tlas_out);
    };
}

uint32_t StateBridgeDevice::ensure_sbuf_stride_pool(CommandEncoder& encoder) {
    if (const uint32_t cached = sbuf_stride_pool_id_cached_.load(std::memory_order_acquire); cached != 0) {
        return cached;
    }
    std::lock_guard lock(objects_mutex_);
    if (sbuf_stride_pool_id_ == 0) {
        sbuf_stride_pool_id_ = allocate_id();
        emit_device_object(sbuf_stride_pool_id_, encoder, [&](CommandEncoder& dst) {
            dst.create_buffer(sbuf_stride_pool_id_, GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst,
                              sbuf_stride::kPoolTotalBytes);
        });
        sbuf_stride_pool_id_cached_.store(sbuf_stride_pool_id_, std::memory_order_release);
    }
    return sbuf_stride_pool_id_;
}

bool CommandListBridge::bind_sbuf_stride_entry(const StateBridgeDevice::GroupLayoutRecord& group,
                                               const d3d::CachedBindGroup& cached,
                                               uint32_t binding,
                                               CommandEncoder& side,
                                               GpuBindGroupEntry2* out) {
    uint32_t words[sbuf_stride::kMaxSlots] = {};
    for (const sbuf_stride::Table& tbl : group.sbuf_stride_tables) {
        if (tbl.binding == binding) {
            sbuf_stride::gather_stride_words(tbl, cached.entries, ro_pack_strides_, words);
            break;
        }
    }
    out->resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    uint32_t slot = 0u;
    if (device_.sbuf_stride_pool().intern(words, &slot)) {
        const uint32_t pool_id = device_.ensure_sbuf_stride_pool(side);
        const uint64_t off = uint64_t{slot} * sbuf_stride::kPoolSlotBytes;
        const bool is_prelude = (&side != &encoder_);
        if (is_prelude || sbuf_stride_written_.mark_if_unset(slot)) {
            side.write_buffer(pool_id, off, words, sbuf_stride::kPoolSlotBytes);
        }
        out->resource_id = pool_id;
        out->offset = off;
        out->size = sbuf_stride::kPoolSlotBytes;
        note_recorded_resource(pool_id);
        return true;
    }
    // Fallback if >512 distinct stride vectors occur: allocate one 256B slot from root_constant_ring.
    const uint32_t ring_id = device_.ensure_root_constant_ring(side);
    bool wrapped = false;
    const uint32_t ring_off = device_.allocate_root_constants(sbuf_stride::kPoolSlotBytes, &wrapped);
    side.write_buffer(ring_id, ring_off, words, sbuf_stride::kPoolSlotBytes);
    out->resource_id = ring_id;
    out->offset = ring_off;
    out->size = sbuf_stride::kPoolSlotBytes;
    note_recorded_resource(ring_id);
    return true;
}

}  // namespace playgta6::gpu::bridge

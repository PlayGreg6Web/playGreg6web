#pragma once

// Native executor inter-stage WGSL compatibility (vertex outputs <-> fragment inputs, #2405).
//
// Mirrors `web/workers/pipeline_wgsl_compat.js` for the Dawn native executor:
//   - Parses vertex output and fragment input `@location(N)` / `@interpolate(...)` / WGSL types
//     into a compact, cacheable `StageIoSummary` (computed once per shader, before pack WGSL text
//     is dropped on the shader worker thread).
//   - Analyzes VS <-> PS compatibility in O(N + M) with zero WGSL re-reads on matching pairs.
//   - When a fragment shader reads `@location(N)` not exported by the paired VS (for example,
//     inline `mesh_draw_vertex_wgsl` where `vs.hash == 0` and `(vertex_words - 4)/4` is smaller
//     than the PS's read attributes, or position-only vertex shaders), or disagrees on
//     `@interpolate(...)` or scalar/vector type, synthesizes a valid patched vertex WGSL module
//     (in-place `struct VsOut` edit when safe, or a `@vertex` wrapper entry point otherwise).
//
// Header-only, STL-only (no Dawn dependency), so host unit tests run on every platform.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec::interstage {

enum class ScalarKind : uint8_t {
    Unknown = 0,
    F32,
    F16,
    U32,
    I32,
};

struct WgslTypeInfo {
    ScalarKind scalar = ScalarKind::Unknown;
    uint8_t components = 0;  // 1..4
    std::string canonical;   // e.g. "vec4<f32>", "f32", "vec2<u32>"

    bool valid() const noexcept { return scalar != ScalarKind::Unknown && components >= 1 && components <= 4; }
    bool is_integer() const noexcept { return scalar == ScalarKind::U32 || scalar == ScalarKind::I32; }

    bool operator==(const WgslTypeInfo& o) const noexcept {
        return scalar == o.scalar && components == o.components;
    }
    bool operator!=(const WgslTypeInfo& o) const noexcept { return !(*this == o); }
};

struct WgslInterpolate {
    std::string type;      // "", "perspective", "linear", "flat"
    std::string sampling;  // "", "center", "centroid", "sample", "first", "either"

    bool empty() const noexcept { return type.empty(); }
};

struct LocationEntry {
    uint32_t location = 0;
    WgslTypeInfo type;
    std::string raw_type;
    WgslInterpolate interp;
    bool has_interp = false;
};

struct F16InterpMap {
    uint32_t dst_loc = 0;
    uint8_t dst_ch = 0;  // 0..3 -> x,y,z,w
    uint32_t src_loc = 0;
    uint8_t src_ch = 0;  // 0..3 -> x,y,z,w
    bool is_hi = false;  // false -> .x (low f16), true -> .y (high f16)
};

struct StageIoSummary {
    bool valid = false;
    std::string entry_point;
    std::vector<LocationEntry> locations;  // sorted ascending by location
    std::vector<F16InterpMap> f16_interp;  // sorted by (dst_loc, dst_ch); from `// pg6_f16_interp:`
};

struct MissingLocation {
    uint32_t location = 0;
    WgslTypeInfo ps_type;
    std::string ps_raw_type;
    std::string target_interp_attr;  // "" or "@interpolate(...)"
};

struct InterpolateMismatch {
    uint32_t location = 0;
    std::string target_interp_attr;  // "" (remove attr) or "@interpolate(...)"
};

struct TypeMismatch {
    uint32_t location = 0;
    WgslTypeInfo vs_type;
    WgslTypeInfo ps_type;
    std::string target_interp_attr;
};

struct InterstageAnalysis {
    std::vector<MissingLocation> missing_locations;
    std::vector<InterpolateMismatch> interpolate_mismatches;
    std::vector<TypeMismatch> type_mismatches;
    bool has_f16_interp = false;
    std::string patch_signature;

    bool needs_patch() const noexcept {
        return !missing_locations.empty() || !interpolate_mismatches.empty() || !type_mismatches.empty() ||
               has_f16_interp;
    }
};

namespace detail {

inline bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

inline bool is_id_start(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_id_char(char c) noexcept {
    return is_id_start(c) || (c >= '0' && c <= '9');
}

inline std::string_view trim_sv(std::string_view s) noexcept {
    size_t a = 0, b = s.size();
    while (a < b && is_ws(s[a])) ++a;
    while (b > a && is_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline size_t skip_ws(std::string_view s, size_t i, size_t limit) noexcept {
    while (i < limit && is_ws(s[i])) ++i;
    return i;
}

inline std::string_view read_ident(std::string_view s, size_t* pos, size_t limit) noexcept {
    const size_t start = *pos;
    if (start >= limit || !is_id_start(s[start])) return {};
    size_t end = start + 1;
    while (end < limit && is_id_char(s[end])) ++end;
    *pos = end;
    return s.substr(start, end - start);
}

inline bool is_plain_ident(std::string_view s) noexcept {
    if (s.empty() || !is_id_start(s[0])) return false;
    for (size_t i = 1; i < s.size(); ++i) {
        if (!is_id_char(s[i])) return false;
    }
    return true;
}

// Replaces WGSL line (`//...`) and nested block (`/*...*/`) comments with spaces, preserving byte offsets 1:1.
inline std::string strip_wgsl_comments(std::string_view wgsl) {
    std::string out(wgsl);
    const size_t n = out.size();
    size_t i = 0;
    while (i < n) {
        if (i + 1 < n && out[i] == '/' && out[i + 1] == '/') {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            while (i < n && out[i] != '\n' && out[i] != '\r') {
                out[i] = ' ';
                ++i;
            }
        } else if (i + 1 < n && out[i] == '/' && out[i + 1] == '*') {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            int depth = 1;
            while (i < n && depth > 0) {
                if (i + 1 < n && out[i] == '/' && out[i + 1] == '*') {
                    out[i] = ' ';
                    out[i + 1] = ' ';
                    i += 2;
                    ++depth;
                } else if (i + 1 < n && out[i] == '*' && out[i + 1] == '/') {
                    out[i] = ' ';
                    out[i + 1] = ' ';
                    i += 2;
                    --depth;
                } else {
                    if (out[i] != '\n' && out[i] != '\r') out[i] = ' ';
                    ++i;
                }
            }
        } else {
            ++i;
        }
    }
    return out;
}

inline size_t match_delim(std::string_view s, size_t open_pos, size_t limit, char open_ch, char close_ch) noexcept {
    if (open_pos >= limit || s[open_pos] != open_ch) return std::string_view::npos;
    int depth = 0;
    for (size_t i = open_pos; i < limit; ++i) {
        if (s[i] == open_ch) ++depth;
        else if (s[i] == close_ch) {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string_view::npos;
}

inline std::vector<std::pair<size_t, size_t>> split_top_level_commas(std::string_view s, size_t from, size_t to) {
    std::vector<std::pair<size_t, size_t>> parts;
    int paren = 0, bracket = 0, brace = 0, angle = 0;
    size_t seg_start = from;
    for (size_t i = from; i < to; ++i) {
        const char c = s[i];
        if (c == '(') ++paren;
        else if (c == ')' && paren > 0) --paren;
        else if (c == '[') ++bracket;
        else if (c == ']' && bracket > 0) --bracket;
        else if (c == '{') ++brace;
        else if (c == '}' && brace > 0) --brace;
        else if (c == '<') ++angle;
        else if (c == '>' && angle > 0) --angle;
        else if (c == ',' && paren == 0 && bracket == 0 && brace == 0 && angle == 0) {
            parts.emplace_back(seg_start, i);
            seg_start = i + 1;
        }
    }
    if (seg_start < to) parts.emplace_back(seg_start, to);
    return parts;
}

inline bool parse_u32_literal(std::string_view raw, uint32_t* out) noexcept {
    std::string_view s = trim_sv(raw);
    if (!s.empty() && s.back() == ',') s = trim_sv(s.substr(0, s.size() - 1));
    if (s.empty()) return false;
    if (s.back() == 'u' || s.back() == 'U' || s.back() == 'i' || s.back() == 'I') s.remove_suffix(1);
    if (s.empty()) return false;
    uint64_t val = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        val = val * 10 + static_cast<uint64_t>(c - '0');
        if (val > 4294967295ull) return false;
    }
    *out = static_cast<uint32_t>(val);
    return true;
}

inline const char* scalar_name(ScalarKind s) noexcept {
    switch (s) {
        case ScalarKind::F32: return "f32";
        case ScalarKind::F16: return "f16";
        case ScalarKind::U32: return "u32";
        case ScalarKind::I32: return "i32";
        default: return "";
    }
}

inline const char* scalar_zero(ScalarKind s) noexcept {
    switch (s) {
        case ScalarKind::F32: return "0.0";
        case ScalarKind::F16: return "0.0h";
        case ScalarKind::U32: return "0u";
        case ScalarKind::I32: return "0i";
        default: return "0.0";
    }
}

inline WgslTypeInfo parse_wgsl_type(std::string_view raw) {
    std::string compact;
    compact.reserve(raw.size());
    for (char c : raw) {
        if (!is_ws(c)) compact.push_back(c);
    }
    auto make = [](ScalarKind sk, uint8_t n) {
        WgslTypeInfo t;
        t.scalar = sk;
        t.components = n;
        if (n == 1) t.canonical = scalar_name(sk);
        else t.canonical = std::string("vec") + std::to_string(n) + "<" + scalar_name(sk) + ">";
        return t;
    };
    if (compact == "f32") return make(ScalarKind::F32, 1);
    if (compact == "f16") return make(ScalarKind::F16, 1);
    if (compact == "u32") return make(ScalarKind::U32, 1);
    if (compact == "i32") return make(ScalarKind::I32, 1);
    if (compact.size() == 5 && compact.compare(0, 3, "vec") == 0 && compact[3] >= '2' && compact[3] <= '4') {
        const uint8_t n = static_cast<uint8_t>(compact[3] - '0');
        if (compact[4] == 'f') return make(ScalarKind::F32, n);
        if (compact[4] == 'h') return make(ScalarKind::F16, n);
        if (compact[4] == 'u') return make(ScalarKind::U32, n);
        if (compact[4] == 'i') return make(ScalarKind::I32, n);
    }
    if (compact.size() > 6 && compact.compare(0, 3, "vec") == 0 && compact[3] >= '2' && compact[3] <= '4' &&
        compact[4] == '<' && compact.back() == '>') {
        const uint8_t n = static_cast<uint8_t>(compact[3] - '0');
        const std::string_view inner = std::string_view(compact).substr(5, compact.size() - 6);
        if (inner == "f32") return make(ScalarKind::F32, n);
        if (inner == "f16") return make(ScalarKind::F16, n);
        if (inner == "u32") return make(ScalarKind::U32, n);
        if (inner == "i32") return make(ScalarKind::I32, n);
    }
    return {};
}

inline WgslInterpolate parse_interpolate_args(std::string_view args) {
    WgslInterpolate res;
    const auto parts = split_top_level_commas(args, 0, args.size());
    if (!parts.empty()) {
        res.type = std::string(trim_sv(args.substr(parts[0].first, parts[0].second - parts[0].first)));
    }
    if (parts.size() >= 2) {
        res.sampling = std::string(trim_sv(args.substr(parts[1].first, parts[1].second - parts[1].first)));
    }
    return res;
}

inline std::pair<std::string, std::string> normalize_interpolate(const WgslInterpolate& in, bool is_integer) {
    if (is_integer) {
        std::string samp = in.sampling.empty() ? "first" : in.sampling;
        return {"flat", std::move(samp)};
    }
    if (in.type.empty()) return {"perspective", "center"};
    if (in.type == "flat") {
        std::string samp = in.sampling.empty() ? "first" : in.sampling;
        return {"flat", std::move(samp)};
    }
    std::string samp = in.sampling.empty() ? "center" : in.sampling;
    return {in.type, std::move(samp)};
}

inline std::string format_interpolate_attr(const WgslInterpolate& in, bool is_integer) {
    const auto [ty, samp] = normalize_interpolate(in, is_integer);
    if (!is_integer && ty == "perspective" && samp == "center") return {};
    if (ty == "flat") {
        if (samp == "first") return "@interpolate(flat)";
        return "@interpolate(flat, " + samp + ")";
    }
    if (samp == "center") return "@interpolate(" + ty + ")";
    return "@interpolate(" + ty + ", " + samp + ")";
}

inline bool interpolate_effectively_equal(const WgslInterpolate& a, const WgslInterpolate& b, bool is_integer) {
    return normalize_interpolate(a, is_integer) == normalize_interpolate(b, is_integer);
}

inline std::string wgsl_zero_literal(const WgslTypeInfo& t) {
    if (!t.valid()) return "vec4<f32>(0.0)";
    if (t.components == 1) return scalar_zero(t.scalar);
    return t.canonical + "(" + scalar_zero(t.scalar) + ")";
}

inline std::string emit_type_adapter(const std::string& expr, const WgslTypeInfo& from, const WgslTypeInfo& to) {
    if (!from.valid() || !to.valid() || from == to) return expr;
    std::string cur = expr;
    uint8_t comps = from.components;
    const ScalarKind cur_scalar = from.scalar;

    if (comps > to.components) {
        const char* swiz = to.components == 1 ? "x" : to.components == 2 ? "xy" : "xyz";
        cur = "(" + cur + ")." + swiz;
        comps = to.components;
    } else if (comps < to.components) {
        std::string out = "vec" + std::to_string(to.components) + "<" + scalar_name(cur_scalar) + ">(" + cur;
        for (uint8_t i = comps; i < to.components; ++i) {
            out += ", ";
            out += scalar_zero(cur_scalar);
        }
        out += ")";
        cur = std::move(out);
        comps = to.components;
    }

    if (cur_scalar != to.scalar) {
        const bool both_32 = (cur_scalar == ScalarKind::F32 || cur_scalar == ScalarKind::U32 || cur_scalar == ScalarKind::I32) &&
                             (to.scalar == ScalarKind::F32 || to.scalar == ScalarKind::U32 || to.scalar == ScalarKind::I32);
        if (both_32) cur = "bitcast<" + to.canonical + ">(" + cur + ")";
        else cur = to.canonical + "(" + cur + ")";
    }
    return cur;
}

struct ParsedAttr {
    std::string name;
    std::string args;
    bool has_args = false;
    size_t start = 0;
    size_t end = 0;
};

struct ParsedIoItem {
    size_t span_start = 0;
    size_t span_end = 0;
    std::vector<ParsedAttr> attrs;
    bool has_location = false;
    uint32_t location = 0;
    size_t loc_start = 0;
    size_t loc_end = 0;
    bool has_interpolate = false;
    WgslInterpolate interp;
    size_t interp_start = 0;
    size_t interp_end = 0;
    bool has_builtin = false;
    std::string builtin;
    bool has_invariant = false;
    std::string name;      // identifier before ':' (empty for direct return)
    std::string raw_type;  // trimmed type string
    WgslTypeInfo type;
    size_t type_start = 0;
    size_t type_end = 0;
};

inline ParsedIoItem parse_io_item(std::string_view stripped, size_t from, size_t to, bool expect_colon_name) {
    ParsedIoItem item;
    item.span_start = from;
    item.span_end = to;

    size_t i = from;
    while (i < to) {
        if (stripped[i] != '@') {
            ++i;
            continue;
        }
        const size_t attr_start = i;
        ++i;
        i = skip_ws(stripped, i, to);
        const std::string_view aname = read_ident(stripped, &i, to);
        if (aname.empty()) continue;
        size_t attr_end = i;
        std::string_view args;
        bool has_args = false;
        const size_t after_ws = skip_ws(stripped, i, to);
        if (after_ws < to && stripped[after_ws] == '(') {
            const size_t close_p = match_delim(stripped, after_ws, to, '(', ')');
            if (close_p == std::string_view::npos) continue;
            args = stripped.substr(after_ws + 1, close_p - after_ws - 1);
            has_args = true;
            attr_end = close_p + 1;
            i = attr_end;
        }
        ParsedAttr pa;
        pa.name = std::string(aname);
        pa.args = std::string(args);
        pa.has_args = has_args;
        pa.start = attr_start;
        pa.end = attr_end;
        item.attrs.push_back(std::move(pa));

        if (aname == "location" && has_args) {
            uint32_t loc = 0;
            if (parse_u32_literal(args, &loc)) {
                item.has_location = true;
                item.location = loc;
                item.loc_start = attr_start;
                item.loc_end = attr_end;
            }
        } else if (aname == "interpolate" && has_args) {
            item.has_interpolate = true;
            item.interp = parse_interpolate_args(args);
            item.interp_start = attr_start;
            item.interp_end = attr_end;
        } else if (aname == "builtin" && has_args) {
            item.has_builtin = true;
            item.builtin = std::string(trim_sv(args));
        } else if (aname == "invariant") {
            item.has_invariant = true;
        }
    }

    // Reconstruct non-attribute substring while tracking offsets for the type token when needed.
    std::string rem;
    rem.reserve(to - from);
    size_t cur = from;
    for (const ParsedAttr& pa : item.attrs) {
        if (pa.start > cur) rem.append(stripped.data() + cur, pa.start - cur);
        cur = pa.end;
    }
    if (cur < to) rem.append(stripped.data() + cur, to - cur);

    if (expect_colon_name) {
        const size_t colon = rem.find(':');
        if (colon != std::string::npos) {
            item.name = std::string(trim_sv(std::string_view(rem).substr(0, colon)));
            item.raw_type = std::string(trim_sv(std::string_view(rem).substr(colon + 1)));
            item.type = parse_wgsl_type(item.raw_type);
            // Locate exact type span in `stripped` after the colon.
            const size_t raw_colon = stripped.find(':', from);
            if (raw_colon != std::string_view::npos && raw_colon < to) {
                size_t ts = skip_ws(stripped, raw_colon + 1, to);
                size_t te = to;
                while (te > ts && is_ws(stripped[te - 1])) --te;
                item.type_start = ts;
                item.type_end = te;
            }
        }
    } else {
        item.raw_type = std::string(trim_sv(rem));
        item.type = parse_wgsl_type(item.raw_type);
    }
    return item;
}

struct ParsedStruct {
    std::string name;
    size_t open_brace = 0;
    size_t close_brace = 0;
    std::vector<ParsedIoItem> members;
    bool has_trailing_comma = false;
    size_t last_member_end = 0;
};

inline bool parse_struct_def(std::string_view stripped, std::string_view struct_name, ParsedStruct* out) {
    const size_t n = stripped.size();
    for (size_t pos = stripped.find("struct"); pos != std::string_view::npos; pos = stripped.find("struct", pos + 6)) {
        if (pos > 0 && is_id_char(stripped[pos - 1])) continue;
        if (pos + 6 < n && is_id_char(stripped[pos + 6])) continue;
        size_t cur = skip_ws(stripped, pos + 6, n);
        const std::string_view name = read_ident(stripped, &cur, n);
        if (name != struct_name) continue;
        cur = skip_ws(stripped, cur, n);
        if (cur >= n || stripped[cur] != '{') continue;
        const size_t close_b = match_delim(stripped, cur, n, '{', '}');
        if (close_b == std::string_view::npos) return false;

        ParsedStruct ps;
        ps.name = std::string(struct_name);
        ps.open_brace = cur;
        ps.close_brace = close_b;

        const auto parts = split_top_level_commas(stripped, cur + 1, close_b);
        for (const auto& [a, b] : parts) {
            if (trim_sv(stripped.substr(a, b - a)).empty()) continue;
            ParsedIoItem m = parse_io_item(stripped, a, b, true);
            if (!m.name.empty() && !m.raw_type.empty()) {
                size_t trimmed_end = b;
                while (trimmed_end > a && is_ws(stripped[trimmed_end - 1])) --trimmed_end;
                ps.last_member_end = trimmed_end;
                ps.members.push_back(std::move(m));
            }
        }
        size_t back = close_b;
        while (back > cur + 1 && is_ws(stripped[back - 1])) --back;
        ps.has_trailing_comma = (back > cur + 1 && stripped[back - 1] == ',');
        *out = std::move(ps);
        return true;
    }
    return false;
}

struct ParsedEntryPoint {
    std::string fn_name;
    size_t stage_attr_start = 0;
    size_t stage_attr_end = 0;
    size_t fn_start = 0;
    size_t fn_name_start = 0;
    size_t fn_name_end = 0;
    size_t open_paren = 0;
    size_t close_paren = 0;
    bool has_return = false;
    size_t ret_start = 0;  // first char after "->"
    size_t ret_end = 0;    // position of '{'
};

inline bool find_stage_entry_point(std::string_view stripped, std::string_view stage_attr,
                                   std::string_view entry_point, ParsedEntryPoint* out) {
    const size_t n = stripped.size();
    for (size_t pos = 0; pos < n; ++pos) {
        if (stripped[pos] != '@') continue;
        size_t cur = skip_ws(stripped, pos + 1, n);
        const std::string_view attr = read_ident(stripped, &cur, n);
        if (attr != stage_attr) continue;
        const size_t stage_end = cur;

        // Skip any additional attributes between `@vertex`/`@fragment` and `fn`.
        while (cur < n) {
            cur = skip_ws(stripped, cur, n);
            if (cur >= n || stripped[cur] != '@') break;
            ++cur;
            cur = skip_ws(stripped, cur, n);
            if (read_ident(stripped, &cur, n).empty()) break;
            cur = skip_ws(stripped, cur, n);
            if (cur < n && stripped[cur] == '(') {
                const size_t close_p = match_delim(stripped, cur, n, '(', ')');
                if (close_p == std::string_view::npos) break;
                cur = close_p + 1;
            }
        }

        const size_t fn_kw_start = cur;
        if (read_ident(stripped, &cur, n) != "fn") continue;
        cur = skip_ws(stripped, cur, n);
        const size_t name_start = cur;
        const std::string_view fn_name = read_ident(stripped, &cur, n);
        if (fn_name.empty()) continue;
        const size_t name_end = cur;
        cur = skip_ws(stripped, cur, n);
        if (cur >= n || stripped[cur] != '(') continue;
        const size_t open_p = cur;
        const size_t close_p = match_delim(stripped, open_p, n, '(', ')');
        if (close_p == std::string_view::npos) continue;

        if (!entry_point.empty() && fn_name != entry_point) continue;

        cur = skip_ws(stripped, close_p + 1, n);
        bool has_ret = false;
        size_t ret_start = 0, ret_end = 0;
        if (cur + 1 < n && stripped[cur] == '-' && stripped[cur + 1] == '>') {
            has_ret = true;
            ret_start = cur + 2;
            // Scan forward to top-level '{'
            int paren = 0, angle = 0;
            size_t scan = ret_start;
            while (scan < n) {
                const char c = stripped[scan];
                if (c == '(') ++paren;
                else if (c == ')' && paren > 0) --paren;
                else if (c == '<') ++angle;
                else if (c == '>' && angle > 0) --angle;
                else if (c == '{' && paren == 0 && angle == 0) break;
                ++scan;
            }
            if (scan >= n) continue;
            ret_end = scan;
        }

        ParsedEntryPoint ep;
        ep.fn_name = std::string(fn_name);
        ep.stage_attr_start = pos;
        ep.stage_attr_end = stage_end;
        ep.fn_start = fn_kw_start;
        ep.fn_name_start = name_start;
        ep.fn_name_end = name_end;
        ep.open_paren = open_p;
        ep.close_paren = close_p;
        ep.has_return = has_ret;
        ep.ret_start = ret_start;
        ep.ret_end = ret_end;
        *out = std::move(ep);
        return true;
    }
    return false;
}

inline bool ident_used_in(std::string_view stripped, std::string_view ident) noexcept {
    if (ident.empty()) return false;
    const size_t n = stripped.size(), m = ident.size();
    for (size_t pos = stripped.find(ident); pos != std::string_view::npos; pos = stripped.find(ident, pos + m)) {
        if (pos > 0 && is_id_char(stripped[pos - 1])) continue;
        if (pos + m < n && is_id_char(stripped[pos + m])) continue;
        return true;
    }
    return false;
}

inline std::string pick_unique_ident(std::string_view stripped, std::string_view base) {
    if (!ident_used_in(stripped, base)) return std::string(base);
    for (uint32_t i = 1;; ++i) {
        std::string cand = std::string(base) + "_" + std::to_string(i);
        if (!ident_used_in(stripped, cand)) return cand;
    }
}

// True if `stripped` calls `StructName(<non-empty args>)` (a positional struct constructor that
// would break if extra fields were appended to `StructName` in place). Empty `StructName()` is
// safe in WGSL because it zero-initializes every field including appended ones.
inline bool has_positional_struct_constructor(std::string_view stripped, std::string_view struct_name) noexcept {
    if (struct_name.empty()) return false;
    const size_t n = stripped.size(), m = struct_name.size();
    for (size_t pos = stripped.find(struct_name); pos != std::string_view::npos;
         pos = stripped.find(struct_name, pos + m)) {
        if (pos > 0 && is_id_char(stripped[pos - 1])) continue;
        if (pos + m < n && is_id_char(stripped[pos + m])) continue;
        const size_t after = skip_ws(stripped, pos + m, n);
        if (after >= n || stripped[after] != '(') continue;
        const size_t close_p = match_delim(stripped, after, n, '(', ')');
        if (close_p == std::string_view::npos) return true;
        if (!trim_sv(stripped.substr(after + 1, close_p - after - 1)).empty()) return true;
    }
    return false;
}

struct TextEdit {
    size_t start = 0;
    size_t end = 0;
    std::string text;
};

inline std::string apply_edits_descending(std::string_view src, std::vector<TextEdit> edits) {
    if (edits.empty()) return std::string(src);
    std::sort(edits.begin(), edits.end(), [](const TextEdit& a, const TextEdit& b) {
        return a.start != b.start ? a.start > b.start : a.end > b.end;
    });
    std::string out(src);
    for (const TextEdit& e : edits) {
        if (e.start <= e.end && e.end <= out.size()) {
            out.replace(e.start, e.end - e.start, e.text);
        }
    }
    return out;
}

inline bool is_io_attr_name(std::string_view name) noexcept {
    return name == "location" || name == "builtin" || name == "interpolate" || name == "invariant";
}

inline bool parse_f16_ch(char c, uint8_t* out) noexcept {
    switch (c) {
        case 'x': *out = 0; return true;
        case 'y': *out = 1; return true;
        case 'z': *out = 2; return true;
        case 'w': *out = 3; return true;
        default: return false;
    }
}

// Parses optional header comment `// pg6_f16_interp: <dst_loc>.<dst_ch>=<src_loc>.<src_ch>.<lo|hi>,...`
// emitted by `shaders/` on fragment shaders that expect pre-rasterization f16x2 -> f32 unpacking.
inline std::vector<F16InterpMap> parse_f16_interp_header(std::string_view wgsl) {
    std::vector<F16InterpMap> out;
    static constexpr std::string_view kPrefix = "// pg6_f16_interp:";
    size_t pos = 0;
    while (pos < wgsl.size()) {
        size_t eol = wgsl.find('\n', pos);
        if (eol == std::string_view::npos) eol = wgsl.size();
        std::string_view line = trim_sv(wgsl.substr(pos, eol - pos));
        pos = eol < wgsl.size() ? eol + 1 : eol;
        if (line.empty()) continue;
        if (line.size() < 2 || line[0] != '/' || line[1] != '/') break;  // stop at first non-comment line
        if (line.size() < kPrefix.size() || line.substr(0, kPrefix.size()) != kPrefix) continue;
        std::string_view body = trim_sv(line.substr(kPrefix.size()));
        size_t s = 0;
        while (s < body.size()) {
            size_t comma = body.find(',', s);
            if (comma == std::string_view::npos) comma = body.size();
            std::string_view tok = trim_sv(body.substr(s, comma - s));
            s = comma < body.size() ? comma + 1 : comma;
            if (tok.empty()) continue;
            const size_t eq = tok.find('=');
            if (eq == std::string_view::npos) continue;
            const std::string_view lhs = trim_sv(tok.substr(0, eq));
            const std::string_view rhs = trim_sv(tok.substr(eq + 1));
            const size_t ldot = lhs.find('.');
            const size_t rdot1 = rhs.find('.');
            const size_t rdot2 = rdot1 != std::string_view::npos ? rhs.find('.', rdot1 + 1) : std::string_view::npos;
            if (ldot == std::string_view::npos || rdot1 == std::string_view::npos || rdot2 == std::string_view::npos)
                continue;
            uint32_t dloc = 0, sloc = 0;
            uint8_t dch = 0, sch = 0;
            if (!parse_u32_literal(lhs.substr(0, ldot), &dloc) || ldot + 2 != lhs.size() ||
                !parse_f16_ch(lhs[ldot + 1], &dch))
                continue;
            if (!parse_u32_literal(rhs.substr(0, rdot1), &sloc) || rdot2 != rdot1 + 2 ||
                !parse_f16_ch(rhs[rdot1 + 1], &sch))
                continue;
            const std::string_view half = rhs.substr(rdot2 + 1);
            if (half != "lo" && half != "hi") continue;
            out.push_back(F16InterpMap{dloc, dch, sloc, sch, half == "hi"});
        }
    }
    std::sort(out.begin(), out.end(), [](const F16InterpMap& a, const F16InterpMap& b) {
        return a.dst_loc != b.dst_loc ? a.dst_loc < b.dst_loc : a.dst_ch < b.dst_ch;
    });
    return out;
}

inline void append_strip_io_attrs(std::string_view src, const ParsedIoItem& item, std::vector<TextEdit>* edits) {
    for (const ParsedAttr& a : item.attrs) {
        if (!is_io_attr_name(a.name)) continue;
        size_t s = a.start;
        size_t e = a.end;
        if (e < item.span_end && src[e] == ' ') ++e;
        edits->push_back(TextEdit{s, e, {}});
    }
}

}  // namespace detail

// Extracts a compact, cacheable `StageIoSummary` from WGSL source for a vertex output or fragment
// input interface. Safe on invalid/empty WGSL (returns `valid = false`).
inline StageIoSummary extract_stage_io_summary(std::string_view wgsl, bool is_vertex,
                                               std::string_view entry_point = {}) {
    using namespace detail;
    StageIoSummary summary;
    if (wgsl.empty()) return summary;

    const std::string stripped = strip_wgsl_comments(wgsl);
    ParsedEntryPoint ep;
    if (!find_stage_entry_point(stripped, is_vertex ? "vertex" : "fragment", entry_point, &ep)) {
        return summary;
    }
    summary.valid = true;
    summary.entry_point = ep.fn_name;

    std::unordered_map<uint32_t, LocationEntry> by_loc;
    auto record = [&](const ParsedIoItem& item) {
        if (!item.has_location) return;
        LocationEntry le;
        le.location = item.location;
        le.type = item.type;
        le.raw_type = item.raw_type;
        le.interp = item.interp;
        le.has_interp = item.has_interpolate;
        by_loc.emplace(le.location, std::move(le));
    };

    if (!is_vertex) {
        summary.f16_interp = parse_f16_interp_header(wgsl);
        std::set<std::string> seen_structs;
        for (const auto& [a, b] : split_top_level_commas(stripped, ep.open_paren + 1, ep.close_paren)) {
            if (trim_sv(std::string_view(stripped).substr(a, b - a)).empty()) continue;
            const ParsedIoItem seg = parse_io_item(stripped, a, b, true);
            if (seg.has_location) {
                record(seg);
            } else if (!seg.has_builtin && is_plain_ident(seg.raw_type) && seen_structs.insert(seg.raw_type).second) {
                ParsedStruct st;
                if (parse_struct_def(stripped, seg.raw_type, &st)) {
                    for (const ParsedIoItem& m : st.members) record(m);
                }
            }
        }
    } else if (ep.has_return) {
        const ParsedIoItem ret = parse_io_item(stripped, ep.ret_start, ep.ret_end, false);
        if (ret.has_location) {
            record(ret);
        } else if (!ret.has_builtin && is_plain_ident(ret.raw_type)) {
            ParsedStruct st;
            if (parse_struct_def(stripped, ret.raw_type, &st)) {
                for (const ParsedIoItem& m : st.members) record(m);
            }
        }
    }

    summary.locations.reserve(by_loc.size());
    for (auto& [_, le] : by_loc) summary.locations.push_back(std::move(le));
    std::sort(summary.locations.begin(), summary.locations.end(),
              [](const LocationEntry& a, const LocationEntry& b) { return a.location < b.location; });
    return summary;
}

// Fast O(N + M) compatibility check between a vertex stage's outputs and a fragment stage's inputs.
inline InterstageAnalysis analyze_interstage_mismatch(const StageIoSummary& vs_io, const StageIoSummary& ps_io) {
    using namespace detail;
    InterstageAnalysis out;
    if (!vs_io.valid || !ps_io.valid || ps_io.locations.empty()) return out;

    size_t vi = 0;
    const size_t vn = vs_io.locations.size();
    for (const LocationEntry& p : ps_io.locations) {
        while (vi < vn && vs_io.locations[vi].location < p.location) ++vi;
        const bool is_int = p.type.is_integer();
        const std::string target_interp = format_interpolate_attr(p.interp, is_int);

        if (vi >= vn || vs_io.locations[vi].location != p.location) {
            MissingLocation miss;
            miss.location = p.location;
            miss.ps_type = p.type;
            miss.ps_raw_type = p.type.valid() ? p.type.canonical : p.raw_type;
            miss.target_interp_attr = target_interp;
            out.missing_locations.push_back(std::move(miss));
            continue;
        }
        const LocationEntry& v = vs_io.locations[vi];
        if (v.type.valid() && p.type.valid() && v.type != p.type) {
            TypeMismatch tm;
            tm.location = p.location;
            tm.vs_type = v.type;
            tm.ps_type = p.type;
            tm.target_interp_attr = target_interp;
            out.type_mismatches.push_back(std::move(tm));
            continue;
        }
        if (!interpolate_effectively_equal(v.interp, p.interp, is_int)) {
            InterpolateMismatch im;
            im.location = p.location;
            im.target_interp_attr = target_interp;
            out.interpolate_mismatches.push_back(std::move(im));
        }
    }

    if (!ps_io.f16_interp.empty()) {
        out.has_f16_interp = true;
    }

    if (!out.needs_patch()) return out;

    std::string sig;
    if (!out.missing_locations.empty()) {
        sig += "m:";
        for (size_t i = 0; i < out.missing_locations.size(); ++i) {
            if (i) sig.push_back(',');
            const auto& m = out.missing_locations[i];
            sig += std::to_string(m.location) + "=" + m.ps_raw_type;
            if (!m.target_interp_attr.empty()) sig += "[" + m.target_interp_attr + "]";
        }
    }
    if (!out.interpolate_mismatches.empty()) {
        if (!sig.empty()) sig.push_back('|');
        sig += "i:";
        for (size_t i = 0; i < out.interpolate_mismatches.size(); ++i) {
            if (i) sig.push_back(',');
            const auto& im = out.interpolate_mismatches[i];
            sig += std::to_string(im.location) + "=" + im.target_interp_attr;
        }
    }
    if (!out.type_mismatches.empty()) {
        if (!sig.empty()) sig.push_back('|');
        sig += "t:";
        for (size_t i = 0; i < out.type_mismatches.size(); ++i) {
            if (i) sig.push_back(',');
            const auto& tm = out.type_mismatches[i];
            sig += std::to_string(tm.location) + "=" + tm.vs_type.canonical + "->" + tm.ps_type.canonical;
            if (!tm.target_interp_attr.empty()) sig += "[" + tm.target_interp_attr + "]";
        }
    }
    if (out.has_f16_interp) {
        static constexpr char kCh[4] = {'x', 'y', 'z', 'w'};
        if (!sig.empty()) sig.push_back('|');
        sig += "f16:";
        for (size_t i = 0; i < ps_io.f16_interp.size(); ++i) {
            if (i) sig.push_back(',');
            const F16InterpMap& f = ps_io.f16_interp[i];
            sig += std::to_string(f.dst_loc);
            sig.push_back('.');
            sig.push_back(kCh[f.dst_ch & 3u]);
            sig.push_back('=');
            sig += std::to_string(f.src_loc);
            sig.push_back('.');
            sig.push_back(kCh[f.src_ch & 3u]);
            sig += f.is_hi ? ".hi" : ".lo";
        }
    }
    out.patch_signature = std::move(sig);
    return out;
}

// Rewrites `vs_wgsl` so its `@vertex` outputs satisfy `ps_io` / `analysis`.
// Returns `std::nullopt` when no change is needed or when the VS cannot be parsed cleanly.
inline std::optional<std::string> patch_vertex_wgsl_for_interstage(std::string_view vs_wgsl,
                                                                   std::string_view vs_entry_point,
                                                                   const StageIoSummary& ps_io,
                                                                   const InterstageAnalysis& analysis) {
    using namespace detail;
    if (vs_wgsl.empty() || !analysis.needs_patch()) return std::nullopt;

    const std::string stripped = strip_wgsl_comments(vs_wgsl);
    ParsedEntryPoint ep;
    if (!find_stage_entry_point(stripped, "vertex", vs_entry_point, &ep) || !ep.has_return) {
        return std::nullopt;
    }

    const ParsedIoItem direct_ret = parse_io_item(stripped, ep.ret_start, ep.ret_end, false);
    const bool is_direct_return = direct_ret.has_builtin || direct_ret.has_location;
    ParsedStruct ret_struct;
    bool has_struct_return = false;
    if (!is_direct_return && is_plain_ident(direct_ret.raw_type)) {
        has_struct_return = parse_struct_def(stripped, direct_ret.raw_type, &ret_struct);
    }
    if (!is_direct_return && !has_struct_return) return std::nullopt;

    // Strategy A: Fast in-place `struct VsOut` edit when there are no type mismatches, no
    // `pg6_f16_interp` pre-rasterization unpacks, and no positional `VsOut(a, b, ...)` constructors.
    const bool can_edit_in_place =
        has_struct_return && analysis.type_mismatches.empty() && !analysis.has_f16_interp &&
        !has_positional_struct_constructor(stripped, ret_struct.name);

    if (can_edit_in_place) {
        std::vector<TextEdit> edits;

        std::unordered_map<uint32_t, const ParsedIoItem*> member_by_loc;
        for (const ParsedIoItem& m : ret_struct.members) {
            if (m.has_location) member_by_loc.emplace(m.location, &m);
        }

        // 1. Fix `@interpolate(...)` mismatches on existing struct fields.
        for (const InterpolateMismatch& im : analysis.interpolate_mismatches) {
            auto it = member_by_loc.find(im.location);
            if (it == member_by_loc.end()) continue;
            const ParsedIoItem& m = *it->second;
            if (m.has_interpolate) {
                size_t s = m.interp_start;
                size_t e = m.interp_end;
                if (im.target_interp_attr.empty()) {
                    if (e < vs_wgsl.size() && vs_wgsl[e] == ' ') ++e;
                    else if (s > 0 && vs_wgsl[s - 1] == ' ') --s;
                    edits.push_back(TextEdit{s, e, {}});
                } else {
                    edits.push_back(TextEdit{s, e, im.target_interp_attr});
                }
            } else if (!im.target_interp_attr.empty()) {
                edits.push_back(TextEdit{m.loc_end, m.loc_end, " " + im.target_interp_attr});
            }
        }

        // 2. Append missing `@location(N)` fields (zero-initialized by `var o: VsOut;` / `VsOut()`).
        if (!analysis.missing_locations.empty()) {
            std::set<std::string> existing_names;
            for (const ParsedIoItem& m : ret_struct.members) existing_names.insert(m.name);

            std::string appended;
            for (const MissingLocation& miss : analysis.missing_locations) {
                std::string fname = "_pg6_link_loc_" + std::to_string(miss.location);
                for (uint32_t sfx = 1; existing_names.count(fname); ++sfx) {
                    fname = "_pg6_link_loc_" + std::to_string(miss.location) + "_" + std::to_string(sfx);
                }
                existing_names.insert(fname);
                const std::string type_str = miss.ps_type.valid() ? miss.ps_type.canonical : miss.ps_raw_type;
                if (type_str.empty()) return std::nullopt;
                appended += "    @location(" + std::to_string(miss.location) + ")";
                if (!miss.target_interp_attr.empty()) {
                    appended += " " + miss.target_interp_attr;
                }
                appended += " " + fname + ": " + type_str + ",\n";
            }

            if (!ret_struct.members.empty() && !ret_struct.has_trailing_comma) {
                edits.push_back(TextEdit{ret_struct.last_member_end, ret_struct.last_member_end, ","});
            }
            const bool need_nl = ret_struct.close_brace > ret_struct.open_brace + 1 &&
                                 vs_wgsl[ret_struct.close_brace - 1] != '\n';
            edits.push_back(TextEdit{ret_struct.close_brace, ret_struct.close_brace,
                                     (need_nl ? "\n" : "") + appended});
        }

        if (edits.empty()) return std::nullopt;
        return apply_edits_descending(vs_wgsl, std::move(edits));
    }

    // Strategy B: Synthesize a wrapper `@vertex` entry point that delegates to the original VS
    // converted into a plain internal helper function. Handles direct `@builtin(position)` returns,
    // positional `VsOut(...)` constructors, and scalar/vector type adapters cleanly.
    const std::string orig_helper = pick_unique_ident(stripped, "_pg6_orig_" + ep.fn_name);
    const std::string wrapper_struct = pick_unique_ident(stripped, "_Pg6LinkVsOut");
    const std::string raw_var = pick_unique_ident(stripped, "_pg6_raw");
    const std::string out_var = pick_unique_ident(stripped, "_pg6_out");

    std::vector<TextEdit> edits;

    // 1. Remove `@vertex` from original entry point.
    size_t stage_end = ep.stage_attr_end;
    while (stage_end < ep.fn_start && (vs_wgsl[stage_end] == ' ' || vs_wgsl[stage_end] == '\t')) ++stage_end;
    edits.push_back(TextEdit{ep.stage_attr_start, stage_end, {}});

    // 2. Rename original entry point.
    edits.push_back(TextEdit{ep.fn_name_start, ep.fn_name_end, orig_helper});

    // 3. Parse parameters; strip IO attrs from direct params; for struct params with IO attrs,
    //    generate a plain helper input struct without IO attrs so the non-entry-point helper is valid WGSL.
    std::vector<ParsedIoItem> params;
    for (const auto& [a, b] : split_top_level_commas(stripped, ep.open_paren + 1, ep.close_paren)) {
        if (trim_sv(std::string_view(stripped).substr(a, b - a)).empty()) continue;
        ParsedIoItem p = parse_io_item(stripped, a, b, true);
        if (p.name.empty() || p.raw_type.empty()) return std::nullopt;
        params.push_back(std::move(p));
    }

    std::string helper_in_structs;
    std::unordered_map<std::string, std::pair<std::string, ParsedStruct>> struct_param_helpers;
    std::vector<std::string> call_args;
    call_args.reserve(params.size());

    for (const ParsedIoItem& p : params) {
        append_strip_io_attrs(vs_wgsl, p, &edits);
        if (!p.has_location && !p.has_builtin && is_plain_ident(p.raw_type)) {
            ParsedStruct in_st;
            if (parse_struct_def(stripped, p.raw_type, &in_st)) {
                bool has_io = false;
                for (const ParsedIoItem& m : in_st.members) {
                    if (m.has_location || m.has_builtin || m.has_interpolate || m.has_invariant) {
                        has_io = true;
                        break;
                    }
                }
                if (has_io) {
                    auto it = struct_param_helpers.find(p.raw_type);
                    if (it == struct_param_helpers.end()) {
                        const std::string helper_st_name = pick_unique_ident(stripped, "_Pg6LinkIn_" + p.raw_type);
                        helper_in_structs += "\nstruct " + helper_st_name + " {\n";
                        for (const ParsedIoItem& m : in_st.members) {
                            helper_in_structs += "    " + m.name + ": " + m.raw_type + ",\n";
                        }
                        helper_in_structs += "}\n";
                        it = struct_param_helpers.emplace(p.raw_type, std::make_pair(helper_st_name, in_st)).first;
                    }
                    const std::string& helper_st_name = it->second.first;
                    if (p.type_start < p.type_end) {
                        edits.push_back(TextEdit{p.type_start, p.type_end, helper_st_name});
                    }
                    std::string ctor = helper_st_name + "(";
                    for (size_t mi = 0; mi < it->second.second.members.size(); ++mi) {
                        if (mi) ctor += ", ";
                        ctor += p.name + "." + it->second.second.members[mi].name;
                    }
                    ctor += ")";
                    call_args.push_back(std::move(ctor));
                    continue;
                }
            }
        }
        call_args.push_back(p.name);
    }

    // 4. Strip IO attrs from original return type or return struct.
    if (is_direct_return) {
        append_strip_io_attrs(vs_wgsl, direct_ret, &edits);
    } else {
        for (const ParsedIoItem& m : ret_struct.members) {
            append_strip_io_attrs(vs_wgsl, m, &edits);
        }
    }

    std::string transformed = apply_edits_descending(vs_wgsl, std::move(edits));

    // 5. Build wrapper output struct and `@vertex` entry point.
    std::unordered_map<uint32_t, const LocationEntry*> ps_by_loc;
    for (const LocationEntry& le : ps_io.locations) ps_by_loc.emplace(le.location, &le);

    std::set<std::string> used_fields;
    auto reserve_field = [&](const std::string& pref) {
        std::string nm = pref;
        for (uint32_t i = 1; used_fields.count(nm); ++i) nm = pref + "_" + std::to_string(i);
        used_fields.insert(nm);
        return nm;
    };

    std::string struct_body;
    std::string assign_body;
    struct OutLocMeta {
        std::string fname;
        WgslTypeInfo type;
    };
    struct SrcLocMeta {
        std::string expr;
        WgslTypeInfo type;
    };
    std::unordered_map<uint32_t, OutLocMeta> out_loc_meta;
    std::unordered_map<uint32_t, SrcLocMeta> src_loc_meta;

    auto emit_location_field = [&](uint32_t loc, const std::string& pref_name, const WgslTypeInfo& from_ty,
                                   const std::string& from_raw_ty, const WgslInterpolate& from_interp,
                                   const std::string& src_expr) -> bool {
        auto pit = ps_by_loc.find(loc);
        const LocationEntry* ps_loc = pit != ps_by_loc.end() ? pit->second : nullptr;
        const WgslTypeInfo& target_ty = (ps_loc && ps_loc->type.valid()) ? ps_loc->type : from_ty;
        const std::string target_type_str = target_ty.valid() ? target_ty.canonical : from_raw_ty;
        if (target_type_str.empty()) return false;
        const std::string interp_attr = ps_loc ? format_interpolate_attr(ps_loc->interp, target_ty.is_integer())
                                               : format_interpolate_attr(from_interp, target_ty.is_integer());
        const std::string fname = reserve_field(pref_name);
        struct_body += "    @location(" + std::to_string(loc) + ")";
        if (!interp_attr.empty()) struct_body += " " + interp_attr;
        struct_body += " " + fname + ": " + target_type_str + ",\n";
        assign_body += "    " + out_var + "." + fname + " = " + emit_type_adapter(src_expr, from_ty, target_ty) + ";\n";
        src_loc_meta.emplace(loc, SrcLocMeta{src_expr, from_ty});
        out_loc_meta.emplace(loc, OutLocMeta{fname, target_ty});
        return true;
    };

    if (is_direct_return) {
        if (direct_ret.has_builtin) {
            const std::string bname =
                reserve_field(direct_ret.builtin == "position" ? "position" : "_pg6_builtin_" + direct_ret.builtin);
            const std::string btype = direct_ret.type.valid() ? direct_ret.type.canonical : direct_ret.raw_type;
            if (btype.empty()) return std::nullopt;
            struct_body += "    ";
            if (direct_ret.has_invariant) struct_body += "@invariant ";
            struct_body += "@builtin(" + direct_ret.builtin + ") " + bname + ": " + btype + ",\n";
            assign_body += "    " + out_var + "." + bname + " = " + raw_var + ";\n";
        } else if (direct_ret.has_location) {
            if (!emit_location_field(direct_ret.location, "_pg6_loc_" + std::to_string(direct_ret.location),
                                     direct_ret.type, direct_ret.raw_type, direct_ret.interp, raw_var)) {
                return std::nullopt;
            }
        }
    } else {
        for (const ParsedIoItem& m : ret_struct.members) {
            if (m.has_builtin) {
                const std::string bname = reserve_field(m.name);
                const std::string btype = m.type.valid() ? m.type.canonical : m.raw_type;
                if (btype.empty()) return std::nullopt;
                struct_body += "    ";
                if (m.has_invariant) struct_body += "@invariant ";
                struct_body += "@builtin(" + m.builtin + ") " + bname + ": " + btype + ",\n";
                assign_body += "    " + out_var + "." + bname + " = " + raw_var + "." + m.name + ";\n";
            } else if (m.has_location) {
                if (!emit_location_field(m.location, m.name, m.type, m.raw_type, m.interp, raw_var + "." + m.name)) {
                    return std::nullopt;
                }
            }
        }
    }

    for (const MissingLocation& miss : analysis.missing_locations) {
        const std::string type_str = miss.ps_type.valid() ? miss.ps_type.canonical : miss.ps_raw_type;
        if (type_str.empty()) return std::nullopt;
        const std::string fname = reserve_field("_pg6_link_loc_" + std::to_string(miss.location));
        struct_body += "    @location(" + std::to_string(miss.location) + ")";
        if (!miss.target_interp_attr.empty()) struct_body += " " + miss.target_interp_attr;
        struct_body += " " + fname + ": " + type_str + ",\n";
        assign_body += "    " + out_var + "." + fname + " = " + wgsl_zero_literal(miss.ps_type) + ";\n";
        out_loc_meta.emplace(miss.location, OutLocMeta{fname, miss.ps_type});
    }

    if (!ps_io.f16_interp.empty()) {
        static constexpr char kCh[4] = {'x', 'y', 'z', 'w'};
        for (const F16InterpMap& m : ps_io.f16_interp) {
            auto oit = out_loc_meta.find(m.dst_loc);
            if (oit == out_loc_meta.end()) continue;
            const OutLocMeta& dst = oit->second;
            if (dst.type.valid() && (dst.type.scalar != ScalarKind::F32 || m.dst_ch >= dst.type.components)) continue;
            std::string dst_lhs = out_var + "." + dst.fname;
            if (!dst.type.valid() || dst.type.components > 1) {
                dst_lhs.push_back('.');
                dst_lhs.push_back(kCh[m.dst_ch & 3u]);
            }
            std::string rhs = "0.0";
            if (auto sit = src_loc_meta.find(m.src_loc); sit != src_loc_meta.end()) {
                const SrcLocMeta& src = sit->second;
                if (!src.type.valid() || m.src_ch < src.type.components) {
                    std::string comp = src.expr;
                    if (!src.type.valid() || src.type.components > 1) {
                        comp.push_back('.');
                        comp.push_back(kCh[m.src_ch & 3u]);
                    }
                    const bool is_u32 = src.type.valid() && src.type.scalar == ScalarKind::U32;
                    const std::string bits = is_u32 ? comp : ("bitcast<u32>(" + comp + ")");
                    rhs = "unpack2x16float(" + bits + ")." + (m.is_hi ? "y" : "x");
                }
            }
            assign_body += "    " + dst_lhs + " = " + rhs + ";\n";
        }
    }

    std::string args_joined;
    for (size_t i = 0; i < call_args.size(); ++i) {
        if (i) args_joined += ", ";
        args_joined += call_args[i];
    }

    const std::string_view orig_params_verbatim =
        vs_wgsl.substr(ep.open_paren + 1, ep.close_paren - ep.open_paren - 1);

    std::string wrapper;
    if (!helper_in_structs.empty()) wrapper += helper_in_structs;
    wrapper += "\nstruct " + wrapper_struct + " {\n" + struct_body + "}\n\n";
    wrapper += "@vertex\nfn " + ep.fn_name + "(";
    wrapper.append(orig_params_verbatim.data(), orig_params_verbatim.size());
    wrapper += ") -> " + wrapper_struct + " {\n";
    wrapper += "    let " + raw_var + " = " + orig_helper + "(" + args_joined + ");\n";
    wrapper += "    var " + out_var + ": " + wrapper_struct + ";\n";
    wrapper += assign_body;
    wrapper += "    return " + out_var + ";\n}\n";

    while (!transformed.empty() && (transformed.back() == ' ' || transformed.back() == '\t' ||
                                    transformed.back() == '\r' || transformed.back() == '\n')) {
        transformed.pop_back();
    }
    transformed += "\n";
    transformed += wrapper;
    return transformed;
}

}  // namespace playgta6::gpu::native_exec::interstage

// Which @location outputs a WGSL fragment entry point writes. Dawn rejects a render pipeline whose
// color target has a non-zero writeMask but no matching fragment output ("color target N has no
// corresponding fragment output"), so targets the stage does not write get writeMask 0.
// Conservative text scan: nullopt means "could not tell" and the caller keeps the key's writeMask.
#pragma once

#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace playgta6::gpu::native_exec {

namespace fragout_detail {

inline bool is_id(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

inline std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// Index just past the `}` matching the `{` at `open`, or npos.
inline size_t match_brace(const std::string& s, size_t open) {
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == '{') ++depth;
        else if (s[i] == '}' && --depth == 0) return i + 1;
    }
    return std::string::npos;
}

// Index of `)` matching `(` at `open`, or npos.
inline size_t match_paren(const std::string& s, size_t open) {
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        else if (s[i] == ')' && --depth == 0) return i;
    }
    return std::string::npos;
}

// Split comma-separated items while respecting `()`, `<>`, `{}` nesting.
inline std::vector<std::string> split_top_level(const std::string& s) {
    std::vector<std::string> out;
    int dp = 0, da = 0, db = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(') ++dp;
        else if (c == ')') --dp;
        else if (c == '<') ++da;
        else if (c == '>') --da;
        else if (c == '{') ++db;
        else if (c == '}') --db;
        else if (c == ',' && dp == 0 && da == 0 && db == 0) {
            std::string part = trim_ws(s.substr(start, i - start));
            if (!part.empty()) out.push_back(std::move(part));
            start = i + 1;
        }
    }
    std::string tail = trim_ws(s.substr(start));
    if (!tail.empty()) out.push_back(std::move(tail));
    return out;
}

// Strip leading `@attr(...)` / `@attr` annotations from a WGSL parameter or type fragment.
inline std::string strip_leading_attrs(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size() || s[i] != '@') break;
        ++i;
        while (i < s.size() && is_id(s[i])) ++i;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i < s.size() && s[i] == '(') {
            const size_t rp = match_paren(s, i);
            if (rp == std::string::npos) break;
            i = rp + 1;
        }
    }
    return trim_ws(s.substr(i));
}

// First `@location(N)` in [from, to), or nullopt.
inline std::optional<uint32_t> first_location_in(const std::string& s, size_t from, size_t to) {
    static const std::string kTag = "@location";
    for (size_t p = s.find(kTag, from); p != std::string::npos && p < to; p = s.find(kTag, p + 1)) {
        size_t i = p + kTag.size();
        while (i < to && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= to || s[i] != '(') continue;
        ++i;
        while (i < to && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        uint32_t n = 0;
        bool any = false;
        while (i < to && std::isdigit(static_cast<unsigned char>(s[i]))) { n = n * 10 + (s[i] - '0'); ++i; any = true; }
        if (any && n < 32) return n;
    }
    return std::nullopt;
}

// Map float WGSL output type to matching-width integer type (`u32` or `i32`). Empty if not float.
inline std::string float_to_int_wgsl_type(const std::string& ty, bool is_sint) {
    std::string compact;
    compact.reserve(ty.size());
    for (char c : ty) {
        if (!std::isspace(static_cast<unsigned char>(c))) compact.push_back(c);
    }
    const char* sc = is_sint ? "i32" : "u32";
    if (compact == "f32") return sc;
    if (compact == "vec2<f32>" || compact == "vec2f") return std::string("vec2<") + sc + ">";
    if (compact == "vec3<f32>" || compact == "vec3f") return std::string("vec3<") + sc + ">";
    if (compact == "vec4<f32>" || compact == "vec4f") return std::string("vec4<") + sc + ">";
    return {};
}

// OR of 1<<N for every `@location(N)` in [from, to).
inline uint32_t locations_in(const std::string& s, size_t from, size_t to) {
    uint32_t mask = 0;
    static const std::string kTag = "@location";
    for (size_t p = s.find(kTag, from); p != std::string::npos && p < to; p = s.find(kTag, p + 1)) {
        size_t i = p + kTag.size();
        while (i < to && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= to || s[i] != '(') continue;
        ++i;
        while (i < to && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        uint32_t n = 0;
        bool any = false;
        while (i < to && std::isdigit(static_cast<unsigned char>(s[i]))) { n = n * 10 + (s[i] - '0'); ++i; any = true; }
        if (any && n < 32) mask |= 1u << n;
    }
    return mask;
}

}  // namespace fragout_detail

// Bit N set: the fragment entry point `ep` (empty: the first @fragment) writes @location(N).
inline std::optional<uint32_t> wgsl_fragment_output_mask(const std::string& code, const std::string& ep) {
    using namespace fragout_detail;
    size_t at = code.find("@fragment");
    while (at != std::string::npos) {
        size_t fn = code.find("fn", at);
        while (fn != std::string::npos && !((fn == 0 || !is_id(code[fn - 1])) && fn + 2 < code.size() && !is_id(code[fn + 2])))
            fn = code.find("fn", fn + 1);
        if (fn == std::string::npos) return std::nullopt;
        size_t n = fn + 2;
        while (n < code.size() && std::isspace(static_cast<unsigned char>(code[n]))) ++n;
        size_t ne = n;
        while (ne < code.size() && is_id(code[ne])) ++ne;
        if (!ep.empty() && code.substr(n, ne - n) != ep) { at = code.find("@fragment", ne); continue; }
        const size_t lp = code.find('(', ne);
        if (lp == std::string::npos) return std::nullopt;
        const size_t rp = match_paren(code, lp);
        const size_t body = rp == std::string::npos ? std::string::npos : code.find('{', rp);
        if (rp == std::string::npos || body == std::string::npos) return std::nullopt;
        const size_t arrow = code.find("->", rp);
        if (arrow == std::string::npos || arrow > body) return 0u;  // no return value: writes nothing
        const uint32_t direct = locations_in(code, arrow, body);
        if (direct) return direct;
        // Return type: a struct name; its members carry the locations.
        size_t t = arrow + 2;
        while (t < body && !is_id(code[t])) ++t;
        size_t te = t;
        while (te < body && is_id(code[te])) ++te;
        const std::string type = code.substr(t, te - t);
        if (type.empty()) return std::nullopt;
        for (size_t s = code.find("struct"); s != std::string::npos; s = code.find("struct", s + 1)) {
            if (s > 0 && is_id(code[s - 1])) continue;
            size_t a = s + 6;
            while (a < code.size() && std::isspace(static_cast<unsigned char>(code[a]))) ++a;
            size_t ae = a;
            while (ae < code.size() && is_id(code[ae])) ++ae;
            if (code.substr(a, ae - a) != type) continue;
            const size_t ob = code.find('{', ae);
            if (ob == std::string::npos) return std::nullopt;
            const size_t cb = match_brace(code, ob);
            if (cb == std::string::npos) return std::nullopt;
            return locations_in(code, ob, cb);
        }
        return std::nullopt;
    }
    return std::nullopt;
}

// Adapts float fragment outputs (`vec4<f32>` / `f32` / etc.) to `vec4<u32>` or `vec4<i32>` via
// `bitcast<...>` when paired with integer color targets (`uint_mask` / `sint_mask`, bit N = @location(N)).
// Matches RDNA2 `EXP MRT` raw 32-bit VGPR export semantics when the translator lacked target format info.
// Returns nullopt when no adaptation is needed or the fragment entry point cannot be parsed cleanly.
inline std::optional<std::string> adapt_wgsl_fragment_output_types(const std::string& code, const std::string& ep,
                                                                   uint32_t uint_mask, uint32_t sint_mask) {
    using namespace fragout_detail;
    const uint32_t int_mask = uint_mask | sint_mask;
    if (int_mask == 0) return std::nullopt;

    size_t at = code.find("@fragment");
    while (at != std::string::npos) {
        size_t fn = code.find("fn", at);
        while (fn != std::string::npos && !((fn == 0 || !is_id(code[fn - 1])) && fn + 2 < code.size() && !is_id(code[fn + 2])))
            fn = code.find("fn", fn + 1);
        if (fn == std::string::npos) return std::nullopt;
        size_t n = fn + 2;
        while (n < code.size() && std::isspace(static_cast<unsigned char>(code[n]))) ++n;
        size_t ne = n;
        while (ne < code.size() && is_id(code[ne])) ++ne;
        const std::string fn_name = code.substr(n, ne - n);
        if (!ep.empty() && fn_name != ep) { at = code.find("@fragment", ne); continue; }

        const size_t lp = code.find('(', ne);
        if (lp == std::string::npos) return std::nullopt;
        const size_t rp = match_paren(code, lp);
        const size_t body = rp == std::string::npos ? std::string::npos : code.find('{', rp);
        if (rp == std::string::npos || body == std::string::npos) return std::nullopt;
        const size_t arrow = code.find("->", rp);
        if (arrow == std::string::npos || arrow > body) return std::nullopt;

        const std::string orig_params = code.substr(lp + 1, rp - (lp + 1));
        const std::vector<std::string> param_items = split_top_level(orig_params);
        std::string helper_params;
        std::string call_args;
        for (size_t i = 0; i < param_items.size(); ++i) {
            const std::string cleaned = strip_leading_attrs(param_items[i]);
            const size_t colon = cleaned.find(':');
            if (colon == std::string::npos) return std::nullopt;
            const std::string pname = trim_ws(cleaned.substr(0, colon));
            if (pname.empty()) return std::nullopt;
            if (i > 0) { helper_params += ", "; call_args += ", "; }
            helper_params += cleaned;
            call_args += pname;
        }

        const std::string helper_name = "pg6_orig_" + fn_name + "_";
        const std::string ret_frag = trim_ws(code.substr(arrow + 2, body - (arrow + 2)));

        // Case 1: direct `@location(N) <float_type>` return.
        if (const auto direct_loc = first_location_in(code, arrow, body)) {
            if (((int_mask >> *direct_loc) & 1u) == 0) return std::nullopt;
            const bool is_sint = ((sint_mask >> *direct_loc) & 1u) != 0;
            const std::string bare_ty = strip_leading_attrs(ret_frag);
            const std::string adapted_ty = float_to_int_wgsl_type(bare_ty, is_sint);
            if (adapted_ty.empty()) return std::nullopt;

            std::string out = code.substr(0, at);
            out += code.substr(at + 9, fn - (at + 9));
            out += "fn " + helper_name + "(" + helper_params + ") -> " + bare_ty + " ";
            out += code.substr(body);
            out += "\n@fragment\nfn " + fn_name + "(" + orig_params + ") -> @location(" +
                   std::to_string(*direct_loc) + ") " + adapted_ty + " {\n" +
                   "    return bitcast<" + adapted_ty + ">(" + helper_name + "(" + call_args + "));\n}\n";
            return out;
        }

        // Case 2: struct return type (`struct PsOut { @location(0) mrt_0_: vec4<f32>, ... }`).
        const std::string ret_struct = strip_leading_attrs(ret_frag);
        if (ret_struct.empty()) return std::nullopt;
        size_t ob = std::string::npos, cb = std::string::npos;
        for (size_t s = code.find("struct"); s != std::string::npos; s = code.find("struct", s + 1)) {
            if (s > 0 && is_id(code[s - 1])) continue;
            size_t a = s + 6;
            while (a < code.size() && std::isspace(static_cast<unsigned char>(code[a]))) ++a;
            size_t ae = a;
            while (ae < code.size() && is_id(code[ae])) ++ae;
            if (code.substr(a, ae - a) != ret_struct) continue;
            ob = code.find('{', ae);
            if (ob != std::string::npos) cb = match_brace(code, ob);
            break;
        }
        if (ob == std::string::npos || cb == std::string::npos) return std::nullopt;

        const std::vector<std::string> fields = split_top_level(code.substr(ob + 1, cb - ob - 2));
        if (fields.empty()) return std::nullopt;
        struct AdaptedField {
            std::string decl;
            std::string name;
            std::string cast_ty;  // empty if unchanged
        };
        std::vector<AdaptedField> adapted;
        bool any_changed = false;
        for (const std::string& f : fields) {
            const size_t colon = f.find(':');
            if (colon == std::string::npos) return std::nullopt;
            const std::string lhs = trim_ws(f.substr(0, colon));
            const std::string rhs = trim_ws(f.substr(colon + 1));
            const std::string fname = strip_leading_attrs(lhs);
            if (fname.empty() || rhs.empty()) return std::nullopt;
            std::string cast_ty;
            if (const auto loc = first_location_in(lhs, 0, lhs.size())) {
                if ((int_mask >> *loc) & 1u) {
                    const bool is_sint = ((sint_mask >> *loc) & 1u) != 0;
                    cast_ty = float_to_int_wgsl_type(rhs, is_sint);
                }
            }
            if (!cast_ty.empty()) {
                any_changed = true;
                adapted.push_back({lhs + ": " + cast_ty, fname, cast_ty});
            } else {
                adapted.push_back({f, fname, {}});
            }
        }
        if (!any_changed) return std::nullopt;

        std::string out = code.substr(0, at);
        out += code.substr(at + 9, fn - (at + 9));
        out += "fn " + helper_name + "(" + helper_params + ") -> " + ret_struct + " ";
        out += code.substr(body);
        out += "\nstruct Pg6AdaptedPsOut_ {\n";
        for (const auto& f : adapted) out += "    " + f.decl + ",\n";
        out += "}\n@fragment\nfn " + fn_name + "(" + orig_params + ") -> Pg6AdaptedPsOut_ {\n";
        out += "    let pg6_r_ = " + helper_name + "(" + call_args + ");\n";
        out += "    var pg6_o_: Pg6AdaptedPsOut_;\n";
        for (const auto& f : adapted) {
            if (!f.cast_ty.empty())
                out += "    pg6_o_." + f.name + " = bitcast<" + f.cast_ty + ">(pg6_r_." + f.name + ");\n";
            else
                out += "    pg6_o_." + f.name + " = pg6_r_." + f.name + ";\n";
        }
        out += "    return pg6_o_;\n}\n";
        return out;
    }
    return std::nullopt;
}

}  // namespace playgta6::gpu::native_exec

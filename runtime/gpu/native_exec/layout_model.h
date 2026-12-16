// Native executor: the worker's `layout:'auto'` bind-group remap, GPU-independent part. Ports
// web/workers/render_state_packets.js `parseWgslGroup0Bindings`, `mergeWgslGroup0Bindings`,
// `isExplicitLayoutCompatibleWithWgsl`, `synthLayoutEntryForWgslBinding` and the resource matching of
// `_getOrCreateRemappedBindGroup` (including the dynamic-offset folding). No WebGPU types, so
// tests/test_native_exec_model.cpp runs it on every host build. Design: docs/NATIVE_EXECUTOR_DESIGN.md.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/native_exec/m1_model.h"
#include "gpu/native_exec/reflection_model.h"

namespace playgta6::gpu::native_exec {

// ---- WGSL @group(0) binding parsing ----

enum class WgslBindingKind : uint8_t { Uniform, ReadOnlyStorage, Storage, Texture, StorageTexture, Sampler };
enum class WgslSampleType : uint8_t { Float, UnfilterableFloat, Depth, Sint, Uint };

struct WgslBinding {
    uint32_t binding = 0;
    WgslBindingKind kind = WgslBindingKind::Uniform;
    bool comparison = false;       // sampler_comparison
    uint8_t view_dim = 2;          // the layout view dimension codes: 1 1d, 2 2d, 3 2d-array, 4 cube, 5 cube-array, 6 3d
    bool multisampled = false;
    WgslSampleType sample_type = WgslSampleType::Float;  // texture (default 'float')
    std::string storage_format;    // storage-texture format name as written ("" = none)
    // Buffer: the size of the declared type (WGSL host-shareable layout; a runtime-sized array counts one
    // element), the minBindingSize Dawn derives for a layout:'auto' entry. 0 = unknown. Not part of ==.
    uint64_t min_size = 0;
    bool operator==(const WgslBinding& o) const {
        return binding == o.binding && kind == o.kind && comparison == o.comparison && view_dim == o.view_dim &&
               multisampled == o.multisampled && sample_type == o.sample_type && storage_format == o.storage_format;
    }
};

namespace layout_detail {

inline bool lw_is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
inline bool lw_is_ident_start(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; }
inline bool lw_is_ident_char(char c) { return lw_is_ident_start(c) || (c >= '0' && c <= '9'); }
inline bool lw_is_digit(char c) { return c >= '0' && c <= '9'; }

inline bool lw_starts_with(std::string_view s, size_t i, std::string_view p) { return s.substr(i, p.size()) == p; }
inline size_t lw_skip_ws(std::string_view s, size_t i) {
    while (i < s.size() && lw_is_ws(s[i])) ++i;
    return i;
}

// `\(\s*(\d+)[ui]?\s*\)` after an attribute name at `i` (pointing just past the name). `want_zero`
// restricts the number to the literal 0 (the group attribute: `0[ui]?`).
inline bool match_attr_args(std::string_view s, size_t& i, bool want_zero, uint32_t* value) {
    size_t j = lw_skip_ws(s, i);
    if (j >= s.size() || s[j] != '(') return false;
    j = lw_skip_ws(s, j + 1);
    if (j >= s.size() || !lw_is_digit(s[j])) return false;
    uint64_t v = 0;
    const size_t d0 = j;
    while (j < s.size() && lw_is_digit(s[j])) {
        v = v * 10 + static_cast<uint64_t>(s[j] - '0');
        if (v > 0xffffffffull) v = 0xffffffffull;
        ++j;
    }
    if (want_zero && !(j - d0 == 1 && s[d0] == '0')) return false;
    if (j < s.size() && (s[j] == 'u' || s[j] == 'i')) ++j;
    j = lw_skip_ws(s, j);
    if (j >= s.size() || s[j] != ')') return false;
    i = j + 1;
    if (value) *value = static_cast<uint32_t>(v);
    return true;
}

struct VarMatch {
    uint32_t group = 0;
    uint32_t binding = 0;
    std::string addr_raw, var_name, type_raw;
    size_t end = 0;
};

// WGSL_GROUP0_VAR_RE at position `i` (which holds '@'): either attribute order, then
// `var(<addr>)? name : type ;`. `any_group` accepts every @group(N) (N in m->group).
inline bool match_group0_var(std::string_view s, size_t i, VarMatch* m, bool any_group = false) {
    size_t p = i;
    uint32_t binding = 0;
    uint32_t group = 0;
    auto group_attr = [&](size_t& q) {
        if (!lw_starts_with(s, q, "@group")) return false;
        q += 6;
        return match_attr_args(s, q, !any_group, &group);
    };
    auto binding_attr = [&](size_t& q) {
        if (!lw_starts_with(s, q, "@binding")) return false;
        q += 8;
        return match_attr_args(s, q, false, &binding);
    };
    bool ok = false;
    {
        size_t q = p;
        if (group_attr(q)) {
            q = lw_skip_ws(s, q);
            if (binding_attr(q)) { p = q; ok = true; }
        }
    }
    if (!ok) {
        size_t q = p;
        if (binding_attr(q)) {
            q = lw_skip_ws(s, q);
            if (group_attr(q)) { p = q; ok = true; }
        }
    }
    if (!ok) return false;
    p = lw_skip_ws(s, p);
    if (!lw_starts_with(s, p, "var")) return false;
    p += 3;
    std::string addr;
    {
        size_t q = lw_skip_ws(s, p);
        if (q < s.size() && s[q] == '<') {
            size_t r = lw_skip_ws(s, q + 1);
            const size_t a0 = r;
            while (r < s.size() && s[r] != '>') ++r;
            if (r < s.size() && r > a0) {  // `([^>]+)`, then `>`
                size_t a1 = r;
                while (a1 > a0 && lw_is_ws(s[a1 - 1])) --a1;
                addr.assign(s.substr(a0, a1 - a0));
                p = r + 1;
            }
        }
    }
    const size_t ws0 = p;
    p = lw_skip_ws(s, p);
    if (p == ws0) return false;  // `\s+`
    if (p >= s.size() || !lw_is_ident_start(s[p])) return false;
    const size_t n0 = p;
    while (p < s.size() && lw_is_ident_char(s[p])) ++p;
    const std::string name(s.substr(n0, p - n0));
    p = lw_skip_ws(s, p);
    if (p >= s.size() || s[p] != ':') return false;
    p = lw_skip_ws(s, p + 1);
    const size_t t0 = p;
    while (p < s.size() && s[p] != ';') ++p;
    if (p >= s.size() || p == t0) return false;
    m->group = group;
    m->binding = binding;
    m->addr_raw = addr;
    m->var_name = name;
    m->type_raw.assign(s.substr(t0, p - t0));
    m->end = p + 1;
    return true;
}

inline std::string lw_trim(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && lw_is_ws(s[a])) ++a;
    while (b > a && lw_is_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}
inline std::string lw_lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

inline uint8_t classify_texture_dim(std::string_view prefix) {
    auto ends = [&](std::string_view e) { return prefix.size() >= e.size() && prefix.substr(prefix.size() - e.size()) == e; };
    if (ends("_2d_array")) return 3;
    if (ends("_cube_array")) return 5;
    if (ends("_cube")) return 4;
    if (ends("_3d")) return 6;
    if (ends("_1d")) return 1;
    return 2;  // _2d, texture_external, anything else
}

// extractWgslFunctionBodies: the text of every `fn name(...) { ... }` body, newline separated.
inline bool extract_function_bodies(std::string_view c, std::string* bodies) {
    bool found = false;
    size_t pos = 0;
    while (pos < c.size()) {
        // /\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(/g
        size_t f = c.find("fn", pos);
        if (f == std::string_view::npos) break;
        const bool boundary_before = f == 0 || !lw_is_ident_char(c[f - 1]);
        size_t q = f + 2;
        size_t q0 = q;
        q = lw_skip_ws(c, q);
        if (!boundary_before || q == q0 || q >= c.size() || !lw_is_ident_start(c[q])) { pos = f + 1; continue; }
        while (q < c.size() && lw_is_ident_char(c[q])) ++q;
        q = lw_skip_ws(c, q);
        if (q >= c.size() || c[q] != '(') { pos = f + 1; continue; }
        size_t i = q + 1;
        int paren = 1;
        while (i < c.size() && paren > 0) {
            if (c[i] == '(') ++paren;
            else if (c[i] == ')') --paren;
            ++i;
        }
        while (i < c.size() && c[i] != '{') {
            if (c[i] == ';') break;
            ++i;
        }
        if (i >= c.size() || c[i] != '{') { pos = q + 1; continue; }
        found = true;
        const size_t body_start = i + 1;
        int brace = 1;
        ++i;
        while (i < c.size() && brace > 0) {
            if (c[i] == '{') ++brace;
            else if (c[i] == '}') --brace;
            ++i;
        }
        const size_t body_end = std::max(body_start, i - 1);
        bodies->append(c.substr(body_start, body_end - body_start));
        *bodies += '\n';
        pos = i;
    }
    return found;
}

// /(?:^|[^A-Za-z0-9_.])NAME(?![A-Za-z0-9_])/.test(text)
inline bool references_name(std::string_view text, std::string_view name) {
    size_t p = 0;
    while (true) {
        p = text.find(name, p);
        if (p == std::string_view::npos) return false;
        const bool before_ok = p == 0 || !(lw_is_ident_char(text[p - 1]) || text[p - 1] == '.');
        const size_t e = p + name.size();
        const bool after_ok = e >= text.size() || !lw_is_ident_char(text[e]);
        if (before_ok && after_ok) return true;
        ++p;
    }
}

// The binding a matched `var` declares (its kind from the address space / type), or nullopt for a
// type the remap does not bind.
inline std::optional<WgslBinding> classify_wgsl_var(const VarMatch& m) {
    std::optional<WgslBinding> entry;
    const std::string type = m.type_raw;  // already trimmed at the start; ends may carry whitespace
    const std::string type_trim = lw_trim(type);
    if (!m.addr_raw.empty()) {
        // split(',') + lw_trim + lowercase
        std::vector<std::string> parts;
        size_t a = 0;
        while (true) {
            const size_t c = m.addr_raw.find(',', a);
            parts.push_back(lw_lower(lw_trim(m.addr_raw.substr(a, c == std::string::npos ? std::string::npos : c - a))));
            if (c == std::string::npos) break;
            a = c + 1;
        }
        WgslBinding b;
        b.binding = m.binding;
        if (parts[0] == "uniform") {
            b.kind = WgslBindingKind::Uniform;
            entry = b;
        } else if (parts[0] == "storage") {
            // `var<storage>` without an access mode is read-only in WGSL (Dawn rejects a read-write
            // layout entry for it).
            b.kind = parts.size() > 1 && (parts[1] == "read_write" || parts[1] == "write") ? WgslBindingKind::Storage
                                                                                           : WgslBindingKind::ReadOnlyStorage;
            entry = b;
        }
    } else if (type_trim.rfind("sampler_comparison", 0) == 0 &&
               (type_trim.size() == 18 || !lw_is_ident_char(type_trim[18]))) {
        WgslBinding b;
        b.binding = m.binding;
        b.kind = WgslBindingKind::Sampler;
        b.comparison = true;
        entry = b;
    } else if (type_trim.rfind("sampler", 0) == 0 && (type_trim.size() == 7 || !lw_is_ident_char(type_trim[7]))) {
        WgslBinding b;
        b.binding = m.binding;
        b.kind = WgslBindingKind::Sampler;
        entry = b;
    } else if (type_trim.rfind("texture_storage_", 0) == 0) {
        size_t e = 0;
        while (e < type_trim.size() && lw_is_ident_char(type_trim[e])) ++e;
        const std::string prefix = type_trim.substr(0, e);
        WgslBinding b;
        b.binding = m.binding;
        b.kind = WgslBindingKind::StorageTexture;
        b.view_dim = classify_texture_dim(prefix);
        // /^texture_storage_[A-Za-z0-9_]+\s*<\s*([A-Za-z0-9_-]+)/
        size_t q = lw_skip_ws(type_trim, e);
        if (q < type_trim.size() && type_trim[q] == '<') {
            q = lw_skip_ws(type_trim, q + 1);
            size_t f = q;
            while (f < type_trim.size() && (lw_is_ident_char(type_trim[f]) || type_trim[f] == '-')) ++f;
            if (f > q) b.storage_format = type_trim.substr(q, f - q);
        }
        entry = b;
    } else if (type_trim.rfind("texture_", 0) == 0) {
        size_t e = 0;
        while (e < type_trim.size() && lw_is_ident_char(type_trim[e])) ++e;
        const std::string prefix = type_trim.substr(0, e);
        WgslBinding b;
        b.binding = m.binding;
        b.kind = WgslBindingKind::Texture;
        b.view_dim = classify_texture_dim(prefix);
        if (prefix.find("_multisampled_") != std::string::npos) b.multisampled = true;
        if (prefix.rfind("texture_depth_", 0) == 0) {
            b.sample_type = WgslSampleType::Depth;
        } else {
            // /<\s*(u32|i32|f32)\s*>/ anywhere in the type
            for (size_t k = 0; k < type_trim.size(); ++k) {
                if (type_trim[k] != '<') continue;
                size_t q = lw_skip_ws(type_trim, k + 1);
                const std::string_view rest = std::string_view(type_trim).substr(q);
                for (const char* t : {"u32", "i32", "f32"}) {
                    if (rest.substr(0, 3) == t) {
                        const size_t r = lw_skip_ws(type_trim, q + 3);
                        if (r < type_trim.size() && type_trim[r] == '>') {
                            if (t[0] == 'u') b.sample_type = WgslSampleType::Uint;
                            else if (t[0] == 'i') b.sample_type = WgslSampleType::Sint;
                            k = type_trim.size();
                            break;
                        }
                    }
                }
            }
        }
        entry = b;
    }
    return entry;
}

// ---- WGSL host-shareable type sizes (the minBindingSize Dawn derives for layout:'auto') ----

struct WgslTypeLayout {
    uint64_t size = 0, align = 1;
    bool ok = false;
};

inline uint64_t lw_round_up(uint64_t align, uint64_t v) { return (v + align - 1) / align * align; }

// `struct Name { ... }` declarations of a comment-stripped source, by name (body without the braces).
class WgslTypeSizer {
public:
    explicit WgslTypeSizer(std::string_view src) {
        size_t pos = 0;
        while ((pos = src.find("struct", pos)) != std::string_view::npos) {
            const size_t at = pos;
            pos += 6;
            if (at > 0 && lw_is_ident_char(src[at - 1])) continue;
            size_t q = lw_skip_ws(src, pos);
            if (q == pos || q >= src.size() || !lw_is_ident_start(src[q])) continue;
            const size_t n0 = q;
            while (q < src.size() && lw_is_ident_char(src[q])) ++q;
            const std::string_view name = src.substr(n0, q - n0);
            q = lw_skip_ws(src, q);
            if (q >= src.size() || src[q] != '{') continue;
            const size_t close = src.find('}', q + 1);  // members hold no braces
            if (close == std::string_view::npos) break;
            structs_[std::string(name)] = src.substr(q + 1, close - q - 1);
            pos = close + 1;
        }
    }

    WgslTypeLayout layout_of(std::string_view type, int depth = 0) const {
        WgslTypeLayout r;
        type = trim_view(type);
        if (type.empty() || depth > 16) return r;
        if (const auto s = scalar_of(type)) return ok(s->first, s->second);
        // vecN<T> / vecNx
        if (type.size() >= 4 && type.substr(0, 3) == "vec" && type[3] >= '2' && type[3] <= '4') {
            const uint64_t n = static_cast<uint64_t>(type[3] - '0');
            const auto e = component_of(type.substr(4));
            if (!e) return r;
            return ok(n * *e, (n == 3 ? 4 : n) * *e);
        }
        // matCxR<T> / matCxRx
        if (type.size() >= 6 && type.substr(0, 3) == "mat" && type[3] >= '2' && type[3] <= '4' && type[4] == 'x' &&
            type[5] >= '2' && type[5] <= '4') {
            const uint64_t c = static_cast<uint64_t>(type[3] - '0'), rows = static_cast<uint64_t>(type[5] - '0');
            const auto e = component_of(type.substr(6));
            if (!e) return r;
            const uint64_t col_align = rows == 3 ? 4 * *e : rows * *e;
            r.size = c * lw_round_up(col_align, rows == 3 ? 3 * *e : rows * *e);
            r.align = col_align;
            r.ok = true;
            return r;
        }
        if (type.substr(0, 5) == "array" && (type.size() == 5 || !lw_is_ident_char(type[5]))) return array_of(type, depth);
        if (type.substr(0, 6) == "atomic") {
            const auto inner = angle_args(type.substr(6));
            if (inner.size() != 1) return r;
            return layout_of(inner[0], depth + 1);
        }
        const auto it = structs_.find(std::string(type));
        if (it == structs_.end()) return r;
        return struct_of(it->second, depth);
    }

private:
    static std::string_view trim_view(std::string_view s) {
        size_t a = 0, b = s.size();
        while (a < b && lw_is_ws(s[a])) ++a;
        while (b > a && lw_is_ws(s[b - 1])) --b;
        return s.substr(a, b - a);
    }
    static WgslTypeLayout ok(uint64_t size, uint64_t align) {
        WgslTypeLayout r;
        r.size = size;
        r.align = align;
        r.ok = true;
        return r;
    }

    static std::optional<std::pair<uint64_t, uint64_t>> scalar_of(std::string_view t) {
        if (t == "f32" || t == "i32" || t == "u32") return std::make_pair(uint64_t{4}, uint64_t{4});
        if (t == "f16") return std::make_pair(uint64_t{2}, uint64_t{2});
        return std::nullopt;
    }
    // The component byte size of the `<T>` or `f` / `i` / `u` / `h` suffix after `vecN` / `matCxR`.
    static std::optional<uint64_t> component_of(std::string_view rest) {
        rest = trim_view(rest);
        if (rest == "f" || rest == "i" || rest == "u") return 4;
        if (rest == "h") return 2;
        if (rest.empty() || rest[0] != '<') return std::nullopt;
        const auto a = angle_args(rest);
        if (a.size() != 1) return std::nullopt;
        const auto s = scalar_of(trim_view(a[0]));
        return s ? std::optional<uint64_t>(s->first) : std::nullopt;
    }
    // The top-level comma separated arguments of `<a, b<c, d>>` (empty on a malformed list).
    static std::vector<std::string_view> angle_args(std::string_view s) {
        std::vector<std::string_view> out;
        s = trim_view(s);
        if (s.size() < 2 || s.front() != '<' || s.back() != '>') return out;
        int depth = 0;
        size_t start = 1;
        for (size_t i = 1; i + 1 < s.size(); ++i) {
            const char c = s[i];
            if (c == '<' || c == '(') ++depth;
            else if (c == '>' || c == ')') --depth;
            else if (c == ',' && depth == 0) {
                out.push_back(s.substr(start, i - start));
                start = i + 1;
            }
            if (depth < 0) return {};
        }
        out.push_back(s.substr(start, s.size() - 1 - start));
        return out;
    }
    static std::optional<uint64_t> int_literal(std::string_view s) {
        s = trim_view(s);
        if (!s.empty() && (s.back() == 'u' || s.back() == 'i')) s.remove_suffix(1);
        if (s.empty() || s.size() > 9) return std::nullopt;
        uint64_t v = 0;
        for (char c : s) {
            if (!lw_is_digit(c)) return std::nullopt;
            v = v * 10 + static_cast<uint64_t>(c - '0');
        }
        return v;
    }

    WgslTypeLayout array_of(std::string_view t, int depth) const {
        WgslTypeLayout r;
        const auto args = angle_args(t.substr(5));
        if (args.empty() || args.size() > 2) return r;
        const WgslTypeLayout e = layout_of(args[0], depth + 1);
        if (!e.ok) return r;
        uint64_t count = 1;  // runtime-sized: one element
        if (args.size() == 2) {
            const auto n = int_literal(args[1]);
            if (!n || *n == 0) return r;
            count = *n;
        }
        const uint64_t stride = lw_round_up(e.align, e.size);
        r.size = count * stride;
        r.align = e.align;
        r.ok = true;
        return r;
    }

    // Members split on top-level commas: `@align(16) @size(32) name: type`.
    WgslTypeLayout struct_of(std::string_view body, int depth) const {
        WgslTypeLayout r;
        uint64_t offset = 0, align = 1;
        size_t start = 0;
        int nest = 0;
        auto member = [&](std::string_view m) {
            m = trim_view(m);
            if (m.empty()) return true;
            std::optional<uint64_t> a_attr, s_attr;
            while (!m.empty() && m[0] == '@') {
                size_t i = 1;
                while (i < m.size() && lw_is_ident_char(m[i])) ++i;
                const std::string_view attr = m.substr(1, i - 1);
                size_t j = lw_skip_ws(m, i);
                std::string_view args;
                if (j < m.size() && m[j] == '(') {
                    const size_t close = m.find(')', j);
                    if (close == std::string_view::npos) return false;
                    args = m.substr(j + 1, close - j - 1);
                    j = close + 1;
                }
                if (attr == "align" || attr == "size") {
                    const auto v = int_literal(args);
                    if (!v) return false;
                    (attr == "align" ? a_attr : s_attr) = v;
                }
                m = trim_view(m.substr(j));
            }
            const size_t colon = m.find(':');
            if (colon == std::string_view::npos) return false;
            const WgslTypeLayout t = layout_of(m.substr(colon + 1), depth + 1);
            if (!t.ok) return false;
            const uint64_t al = a_attr ? std::max(*a_attr, uint64_t{1}) : t.align;
            offset = lw_round_up(al, offset) + (s_attr ? *s_attr : t.size);
            align = std::max(align, al);
            return true;
        };
        for (size_t i = 0; i <= body.size(); ++i) {
            const char c = i < body.size() ? body[i] : ',';
            if (c == '<' || c == '(') ++nest;
            else if (c == '>' || c == ')') --nest;
            else if (c == ',' && nest == 0) {
                if (!member(body.substr(start, i - start))) return r;
                start = i + 1;
            }
        }
        if (offset == 0) return r;
        r.size = lw_round_up(align, offset);
        r.align = align;
        r.ok = true;
        return r;
    }

    std::unordered_map<std::string, std::string_view> structs_;
};

}  // namespace layout_detail

// parseWgslGroup0Bindings: the statically referenced @group(0) bindings of a WGSL source, sorted by
// binding and deduplicated (first declaration of a binding wins).
inline std::vector<WgslBinding> parse_wgsl_group0_bindings(std::string_view wgsl) {
    using namespace layout_detail;
    std::vector<WgslBinding> result;
    if (wgsl.empty()) return result;
    const std::string cleaned = strip_wgsl_comments(wgsl);
    if (cleaned.empty()) return result;

    std::vector<VarMatch> matches;
    for (size_t i = 0; i < cleaned.size();) {
        VarMatch m;
        if (cleaned[i] == '@' && match_group0_var(cleaned, i, &m)) {
            matches.push_back(m);
            i = m.end;
        } else {
            ++i;
        }
    }
    if (matches.empty()) return result;

    std::string usage;
    const bool has_function = extract_function_bodies(cleaned, &usage);

    std::vector<WgslBinding> by_binding;
    std::optional<WgslTypeSizer> sizer;
    auto seen = [&](uint32_t b) {
        for (const WgslBinding& x : by_binding)
            if (x.binding == b) return true;
        return false;
    };
    for (const VarMatch& m : matches) {
        if (seen(m.binding)) continue;
        if (has_function && !references_name(usage, m.var_name)) continue;

        std::optional<WgslBinding> entry = classify_wgsl_var(m);
        if (!entry) continue;
        if (entry->kind == WgslBindingKind::Uniform || entry->kind == WgslBindingKind::ReadOnlyStorage ||
            entry->kind == WgslBindingKind::Storage) {
            if (!sizer) sizer.emplace(cleaned);
            const WgslTypeLayout t = sizer->layout_of(m.type_raw);
            if (t.ok) entry->min_size = t.size;
        }
        by_binding.push_back(*entry);
    }
    result = std::move(by_binding);
    std::sort(result.begin(), result.end(), [](const WgslBinding& a, const WgslBinding& b) { return a.binding < b.binding; });
    return result;
}

// mergeWgslGroup0Bindings: vertex then fragment; a fragment `storage` upgrades a vertex `read-only-storage`.
inline std::vector<WgslBinding> merge_wgsl_group0_bindings(const std::vector<WgslBinding>& vs,
                                                           const std::vector<WgslBinding>& fs) {
    std::vector<WgslBinding> out;
    auto find = [&](uint32_t b) -> WgslBinding* {
        for (WgslBinding& x : out)
            if (x.binding == b) return &x;
        return nullptr;
    };
    for (const WgslBinding& b : vs) {
        if (WgslBinding* e = find(b.binding)) *e = b;
        else out.push_back(b);
    }
    for (const WgslBinding& fb : fs) {
        WgslBinding* e = find(fb.binding);
        if (!e) {
            out.push_back(fb);
        } else {
            // Dawn's auto layout takes the largest minimum any stage's declaration gives the binding.
            const uint64_t min_size = std::max(e->min_size, fb.min_size);
            if (e->kind == WgslBindingKind::ReadOnlyStorage && fb.kind == WgslBindingKind::Storage) *e = fb;
            e->min_size = min_size;
        }
    }
    std::sort(out.begin(), out.end(), [](const WgslBinding& a, const WgslBinding& b) { return a.binding < b.binding; });
    return out;
}

// The layout sample type code (0 float, 1 unfilterable-float, 2 depth, 3 sint, 4 uint) the WGSL's
// texture `binding` needs, or `fallback` when it is a plain `f32` texture or not a texture there. The
// reflection sidecar carries no sample type (it defaults to float), so a layout built from it alone
// rejects texture_depth_* / integer textures at pipeline creation and at bind group creation.
inline uint8_t wgsl_texture_sample_code(const std::vector<WgslBinding>& wgsl, uint32_t binding, uint8_t fallback) {
    for (const WgslBinding& b : wgsl) {
        if (b.binding != binding || b.kind != WgslBindingKind::Texture) continue;
        switch (b.sample_type) {
            case WgslSampleType::UnfilterableFloat: return 1;
            case WgslSampleType::Depth: return 2;
            case WgslSampleType::Sint: return 3;
            case WgslSampleType::Uint: return 4;
            default: return fallback;
        }
    }
    return fallback;
}

// The part of an explicit @group(0) layout entry the compatibility check reads.
struct Group0LayoutEntry {
    uint32_t binding = 0;
    uint8_t kind = 0;            // 0 buffer, 1 sampler, 2 texture, 3 storage texture (LayoutEntry::kind)
    uint8_t subtype = 0;         // buffer: 0 uniform, 1 storage, 2 read-only-storage; texture: sample type code
    uint8_t storage_format = 0;  // storage texture: WgpuTextureFormat code (0 = unchecked)
};

inline uint8_t format_code_by_name(std::string_view name);

// isExplicitLayoutCompatibleWithWgsl. `entries == nullptr` (manifest layout, no group 0) is compatible.
inline bool explicit_layout_compatible(const std::vector<Group0LayoutEntry>* entries,
                                       const std::vector<WgslBinding>& wgsl) {
    if (wgsl.empty() || !entries) return true;
    for (const WgslBinding& b : wgsl) {
        const Group0LayoutEntry* e = nullptr;
        for (const Group0LayoutEntry& x : *entries)
            if (x.binding == b.binding) { e = &x; break; }
        if (!e) return false;
        switch (b.kind) {
            case WgslBindingKind::Uniform:
                if (!(e->kind == 0 && e->subtype == 0)) return false;
                break;
            case WgslBindingKind::ReadOnlyStorage:  // Dawn: a read-write layout entry does not serve it
                if (!(e->kind == 0 && e->subtype == 2)) return false;
                break;
            case WgslBindingKind::Storage:
                if (!(e->kind == 0 && e->subtype == 1)) return false;
                break;
            case WgslBindingKind::Texture:
                if (e->kind != 2) return false;
                // A sample type Dawn rejects at pipeline creation ("shader's texture sample type isn't
                // compatible with the layout's"): depth/sint/uint need the same layout type; a float
                // shader binding takes float, unfilterable-float and depth layouts.
                switch (b.sample_type) {
                    case WgslSampleType::Depth: if (e->subtype != 2) return false; break;
                    case WgslSampleType::Sint: if (e->subtype != 3) return false; break;
                    case WgslSampleType::Uint: if (e->subtype != 4) return false; break;
                    default: if (e->subtype > 2) return false; break;
                }
                break;
            case WgslBindingKind::StorageTexture:
                if (e->kind != 3) return false;
                if (e->storage_format != 0 && !b.storage_format.empty()) {
                    const uint8_t wgsl_fmt = format_code_by_name(b.storage_format);
                    if (wgsl_fmt != 0 && wgsl_fmt != e->storage_format) return false;
                }
                break;
            case WgslBindingKind::Sampler:
                if (e->kind != 1) return false;
                break;
        }
    }
    return true;
}

// ---- resource matching of _getOrCreateRemappedBindGroup ----

constexpr uint32_t kRemapBufferUsageUniform = 0x0040;
constexpr uint32_t kRemapBufferUsageStorage = 0x0080;

// The usage bits a created buffer gets on top of the title's own: a storage buffer can also be bound as a
// uniform (D3D12 root CBVs address any buffer; a uniform layout entry over a buffer without the usage is
// a validation error).
constexpr uint32_t buffer_usage_with_uniform(uint32_t usage) {
    return (usage & kRemapBufferUsageStorage) ? (usage | kRemapBufferUsageUniform) : usage;
}
constexpr uint32_t kRemapTextureUsageBinding = 0x0004;
constexpr uint32_t kRemapTextureUsageStorage = 0x0008;

// One entry of a recorded bind group descriptor (`bindGroupDescriptors.get(id).resources`).
struct RemapResource {
    uint32_t binding = 0;
    WgslBindingKind kind = WgslBindingKind::Uniform;  // the descriptor kind: uniform / storage / read-only-storage /
                                                      // texture / storage-texture / sampler
    bool is_dummy = false;
    std::optional<uint32_t> buffer_usage;
    std::optional<uint32_t> texture_usage;
    std::optional<uint8_t> format;       // texture format code of the view
    std::optional<uint8_t> view_dim;     // layout view dimension code
    std::optional<bool> multisampled;
    std::optional<bool> comparison;
    uint64_t buffer_offset = 0, buffer_size = 0;  // buffer entry: the bound range (size 0 = whole)
    uint64_t buffer_total = 0;                    // the buffer's size (0 = unknown)
    bool has_dynamic_offset = false;
    uint32_t dynamic_offset_index = 0;
};

// resolveTextureSampleType for a format code (`float32_filterable`: the device feature).
inline WgslSampleType texture_sample_type(uint8_t format, bool float32_filterable) {
    if (!format_valid(format)) return WgslSampleType::Float;
    if (format_is_depth(format)) return WgslSampleType::Depth;
    const std::string_view n = format_info(format).name;
    if (format == 44 || (n.size() >= 4 && n.substr(n.size() - 4) == "uint")) return WgslSampleType::Uint;
    if (n.size() >= 4 && n.substr(n.size() - 4) == "sint") return WgslSampleType::Sint;
    if (format_is_float32(format)) return float32_filterable ? WgslSampleType::Float : WgslSampleType::UnfilterableFloat;
    return WgslSampleType::Float;
}

// A depth-format view bound to a layout entry whose sampleType cannot take it (float/sint/uint), or
// a non-depth view bound to a 'depth' entry: Dawn rejects the bind group. Mirrors the worker's
// other sample-type fallbacks (substitute the entry's dummy resource) instead of a validation error.
// layout_sample_type: the entry's code (0 float, 1 unfilterable-float, 2 depth, 3 sint, 4 uint).
inline bool depth_sample_type_mismatch(uint8_t layout_sample_type, uint8_t format) {
    const bool is_depth = format_valid(format) && format_is_depth(format);
    if (layout_sample_type == 2) return !is_depth;
    return is_depth && layout_sample_type != 1;
}

// How a depth-format texture is read through a layout entry (`pick_depth_read`).
//   Direct          the depth view binds as is (depth entry, or unfilterable-float entry)
//   StencilDirect   multisampled stencil-aspect view binds directly to a uint entry
//   TwinStencilRG8  single-sample 2D stencil-aspect view copied into an rg8uint twin as (s, s, 0, 1):
//                   D3D12 X24_TYPELESS_G8_UINT / X32_TYPELESS_G8X24_UINT / X16_TYPELESS_G8_UINT puts
//                   stencil in channel `.y` (G8), whereas WebGPU StencilOnly returns (s, 0, 0, 1).
//                   Duplicating into `.xy` serves both D3D12 `.y` guest shaders and `.x` readers.
//   Twin*           a color copy of the depth plane (see NativeExecutor::depth_twin)
//   Dummy           no real read exists; the entry's dummy is bound (counted)
enum class DepthRead : uint8_t {
    Dummy = 0,
    Direct,
    StencilDirect,
    TwinF32,  // r32float: float entry on a float32-filterable device
    TwinF16,  // r16float: float entry without float32-filterable (the only filterable float format; the
              // depth value is rounded to half precision, 11 bit mantissa)
    TwinU32,  // r32uint: uint entry
    TwinS32,  // r32sint: sint entry
    TwinStencilRG8,  // rg8uint: (s, s, 0, 1) stencil plane for D3D12 `.y` + WebGPU `.x` parity
};
constexpr size_t kDepthReadCount = 8;

// layout_sample_type: the entry's code (0 float, 1 unfilterable-float, 2 depth, 3 sint, 4 uint).
// aspect: the view's GpuTextureAspect (0 all, 1 depth, 2 stencil). A float entry that is multisampled
// is a WebGPU-invalid combination (Dawn rejects the layout); the executor creates such an entry as
// unfilterable-float, so it is treated as code 1 here.
inline DepthRead pick_depth_read(uint8_t layout_sample_type, bool layout_multisampled, uint8_t format,
                                 uint8_t aspect, uint32_t sample_count, uint8_t dimension,
                                 bool float32_filterable) {
    if (!format_valid(format) || !format_is_depth(format)) return DepthRead::Dummy;
    const bool has_stencil = format == 47 || format == 49;
    if (layout_sample_type == 0 && layout_multisampled) layout_sample_type = 1;
    // Stencil-aspect view (or an all-aspect view of a stencil-bearing format on a uint entry: D3D12
    // X24_TYPELESS_G8_UINT): single-sample 2D uses TwinStencilRG8 so `.y` holds stencil; MSAA binds direct.
    const bool stencil_plane = aspect == 2 || (aspect == 0 && has_stencil && layout_sample_type == 4);
    if (stencil_plane) {
        if (!has_stencil || layout_sample_type != 4) return DepthRead::Dummy;
        if (dimension == 1 && !layout_multisampled) return DepthRead::TwinStencilRG8;
        return DepthRead::StencilDirect;
    }
    if (layout_sample_type == 4)  // depth plane through an integer view: raw stored bits
        return dimension == 1 && !layout_multisampled ? DepthRead::TwinU32 : DepthRead::Dummy;
    switch (layout_sample_type) {
        case 1:
            return (sample_count > 1 && !layout_multisampled && dimension == 1) ? DepthRead::TwinF32 : DepthRead::Direct;
        case 2:
            return (sample_count > 1 && !layout_multisampled) ? DepthRead::Dummy : DepthRead::Direct;
        case 0:
            if (dimension != 1 || layout_multisampled) return DepthRead::Dummy;
            return float32_filterable ? DepthRead::TwinF32 : DepthRead::TwinF16;
        default: break;  // 3: sint
    }
    // sint: the depth plane's raw value through an integer view (not defined for multisampled r32 targets)
    if (layout_sample_type == 3 && dimension == 1 && !layout_multisampled) return DepthRead::TwinS32;
    return DepthRead::Dummy;
}

// The twin copy shader: one fullscreen triangle, @fragment fn fs writes the twin texel from the depth
// texel at the same coordinate (textureLoad, mip 0 of the single-mip/layer source view).
//   float kinds   the depth value (f16: rounded to half precision by the r16float target)
//   int kinds     the raw stored value, as D3D12 reads a depth resource through an R32_UINT / R32_SINT
//                 view of its typeless family: depth32float -> the f32 bit pattern; depth16unorm ->
//                 round(d * 65535); depth24plus(-stencil8) -> round(d * 16777215) (24-bit unorm).
//                 r32sint is the same 32 bits reinterpreted as i32 (a bit-cast, never a value conversion).
inline std::string depth_twin_wgsl(DepthRead kind, uint8_t src_format) {
    if (kind == DepthRead::TwinStencilRG8) {
        return "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
               "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
               "  return vec4f(p[i], 0.0, 1.0);\n}\n"
               "@group(0) @binding(0) var src: texture_2d<u32>;\n"
               "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec2<u32> {\n"
               "  let s = textureLoad(src, vec2i(pos.xy), 0).x;\n"
               "  return vec2<u32>(s, s);\n}\n";
    }
    std::string raw;
    if (src_format == 45) raw = "u32(round(d * 65535.0))";
    else if (src_format == 46 || src_format == 47) raw = "u32(round(d * 16777215.0))";
    else raw = "bitcast<u32>(d)";
    std::string out_ty = "f32", expr = "d";
    if (kind == DepthRead::TwinU32) { out_ty = "u32"; expr = raw; }
    else if (kind == DepthRead::TwinS32) { out_ty = "i32"; expr = "bitcast<i32>(" + raw + ")"; }
    return std::string("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
                       "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
                       "  return vec4f(p[i], 0.0, 1.0);\n}\n"
                       "@group(0) @binding(0) var src: texture_depth_2d;\n"
                       "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) ") +
           out_ty + " {\n  let d = textureLoad(src, vec2i(pos.xy), 0);\n  return " + expr + ";\n}\n";
}

// The reverse of a depth twin: a depth layout entry (texture_depth_*, sampled with a comparison sampler)
// meets a single-sample 2d colour texture that holds depth values as floats. D3D12 SampleCmp reads any
// float SRV (a shadow map kept in R32_FLOAT), WebGPU only a depth view, so Dawn rejects the bind group
// ("None of the supported sample types (Float|UnfilterableFloat) ... match the expected sample types
// (Depth)") and every draw / dispatch with it is skipped. Such a texture is read through a depth32float
// copy of its first channel (float_depth_twin_wgsl). layout_sample_type: 0 float, 1 unfilterable-float,
// 2 depth, 3 sint, 4 uint; dimension: the texture's (1 = 2d).
inline bool float_depth_twin_wanted(uint8_t layout_sample_type, bool layout_multisampled, uint8_t format,
                                    uint32_t sample_count, uint8_t dimension) {
    if (layout_sample_type != 2 || layout_multisampled || dimension != 1) return false;
    if (!format_valid(format) || format_is_depth_or_stencil(format)) return false;
    return sample_count == 1 || !format_is_bc(format);
}

// The float -> depth twin copy shader: one fullscreen triangle per mip / layer whose fragment depth is the
// source texel's first channel (clamped to the depth range a depth32float attachment stores).
inline const char* float_depth_twin_wgsl() {
    return "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
           "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
           "  return vec4f(p[i], 0.0, 1.0);\n}\n"
           "@group(0) @binding(0) var src: texture_2d<f32>;\n"
           "@fragment fn fs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {\n"
           "  return clamp(textureLoad(src, vec2i(pos.xy), 0).x, 0.0, 1.0);\n}\n";
}

struct PickResult {
    enum class Kind : uint8_t { Resource, FallbackSampler, Dummy } kind = Kind::Dummy;
    size_t index = 0;          // Resource: index into the available list
    uint64_t offset = 0;       // buffer: bound offset (dynamic offset folded in)
    uint64_t size = 0;         // buffer: bound size, 0 = whole (WebGPU "undefined")
    bool folded = false;       // a dynamic offset was folded in
    bool dyn_clamped = false;  // the size was clamped to the buffer remainder
    bool dyn_oob = false;      // the folded offset was out of bounds: dummy buffer
};

// pickResourceForBinding with its `usedIndices`. One picker per bind group build; call pick() for
// each WGSL binding in order.
class RemapPicker {
public:
    RemapPicker(const std::vector<RemapResource>& available, const std::vector<uint32_t>& dynamic_offsets,
                bool float32_filterable)
        : av_(available), dyn_(dynamic_offsets), f32f_(float32_filterable), used_(available.size(), false) {}

    PickResult pick(const WgslBinding& b) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < av_.size(); ++i) {
                if (used_[i]) continue;
                const RemapResource& r = av_[i];
                if (r.is_dummy) continue;
                const bool r_buf = r.kind == WgslBindingKind::Uniform || r.kind == WgslBindingKind::Storage ||
                                   r.kind == WgslBindingKind::ReadOnlyStorage;
                if (b.kind == WgslBindingKind::Uniform) {
                    if (!r_buf) continue;
                    if (pass == 0 && r.kind != WgslBindingKind::Uniform) continue;
                    if (r.buffer_usage) {
                        if ((*r.buffer_usage & kRemapBufferUsageUniform) == 0) continue;
                    } else if (r.kind != WgslBindingKind::Uniform) {
                        continue;
                    }
                    used_[i] = true;
                    return buffer_result(i, r);
                }
                if (b.kind == WgslBindingKind::ReadOnlyStorage || b.kind == WgslBindingKind::Storage) {
                    if (!r_buf) continue;
                    if (pass == 0 && !(r.kind == b.kind || (b.kind == WgslBindingKind::ReadOnlyStorage &&
                                                           r.kind == WgslBindingKind::Storage)))
                        continue;
                    if (r.buffer_usage) {
                        if ((*r.buffer_usage & kRemapBufferUsageStorage) == 0) continue;
                    } else if (!(r.kind == WgslBindingKind::Storage ||
                                 (b.kind == WgslBindingKind::ReadOnlyStorage && r.kind == WgslBindingKind::ReadOnlyStorage))) {
                        continue;
                    }
                    used_[i] = true;
                    return buffer_result(i, r);
                }
                if (pass > 0) continue;
                if (b.kind == WgslBindingKind::Texture) {
                    if (r.kind != WgslBindingKind::Texture) continue;
                    if (r.texture_usage && (*r.texture_usage & kRemapTextureUsageBinding) == 0) continue;
                    if (r.view_dim && *r.view_dim != b.view_dim) continue;
                    if (r.multisampled && *r.multisampled != b.multisampled) continue;
                    if (r.format) {
                        const WgslSampleType actual = texture_sample_type(*r.format, f32f_);
                        if (b.sample_type == WgslSampleType::UnfilterableFloat) {
                            if (actual != WgslSampleType::Float && actual != WgslSampleType::UnfilterableFloat) continue;
                        } else if (actual != b.sample_type) {
                            continue;
                        }
                    }
                    used_[i] = true;
                    return PickResult{PickResult::Kind::Resource, i};
                }
                if (b.kind == WgslBindingKind::StorageTexture) {
                    if (r.kind != WgslBindingKind::StorageTexture) continue;
                    if (r.texture_usage && (*r.texture_usage & kRemapTextureUsageStorage) == 0) continue;
                    if (r.view_dim && *r.view_dim != b.view_dim) continue;
                    if (r.format && !b.storage_format.empty() && format_info(*r.format).name != b.storage_format) continue;
                    used_[i] = true;
                    return PickResult{PickResult::Kind::Resource, i};
                }
                if (b.kind == WgslBindingKind::Sampler) {
                    if (r.kind != WgslBindingKind::Sampler) continue;
                    if (r.comparison && *r.comparison != b.comparison) continue;
                    used_[i] = true;
                    return PickResult{PickResult::Kind::Resource, i};
                }
            }
        }
        if (b.kind == WgslBindingKind::Sampler) return PickResult{PickResult::Kind::FallbackSampler};
        return PickResult{PickResult::Kind::Dummy};
    }

    // The resource bound at the WGSL's own binding number, else a dummy (a fallback sampler): the remap
    // of a layout whose group 0 already matches the WGSL binding for binding, rebuilt only to drop the
    // bindings the WGSL does not reference (fit_pipeline_layout, a layout over the per-stage limits).
    PickResult pick_binding(const WgslBinding& b) {
        for (size_t i = 0; i < av_.size(); ++i) {
            const RemapResource& r = av_[i];
            if (used_[i] || r.is_dummy || r.binding != b.binding) continue;
            // An integer view on a float texture binding (or the reverse) is never valid: a dummy, the view left
            // for pick_integer_texture.
            if (b.kind == WgslBindingKind::Texture && r.kind == WgslBindingKind::Texture && r.format &&
                integer_view(*r.format) != (b.sample_type == WgslSampleType::Uint || b.sample_type == WgslSampleType::Sint))
                return PickResult{PickResult::Kind::Dummy};
            if (b.kind == WgslBindingKind::StorageTexture) {
                if (r.kind != WgslBindingKind::StorageTexture ||
                    (r.texture_usage && (*r.texture_usage & kRemapTextureUsageStorage) == 0) ||
                    (r.view_dim && *r.view_dim != b.view_dim) ||
                    (r.format && !b.storage_format.empty() && format_info(*r.format).name != b.storage_format))
                    return PickResult{PickResult::Kind::Dummy};
            }
            used_[i] = true;
            const bool r_buf = r.kind == WgslBindingKind::Uniform || r.kind == WgslBindingKind::Storage ||
                               r.kind == WgslBindingKind::ReadOnlyStorage;
            // A buffer bound by number still needs the usage the WGSL binding reads it with.
            if (r_buf && r.buffer_usage) {
                const uint32_t need = b.kind == WgslBindingKind::Uniform ? kRemapBufferUsageUniform
                                      : (b.kind == WgslBindingKind::Storage || b.kind == WgslBindingKind::ReadOnlyStorage)
                                          ? kRemapBufferUsageStorage
                                          : 0u;
                if (need && (*r.buffer_usage & need) == 0) return PickResult{PickResult::Kind::Dummy};
            }
            return r_buf ? buffer_result(i, r) : PickResult{PickResult::Kind::Resource, i};
        }
        if (b.kind == WgslBindingKind::Sampler) return PickResult{PickResult::Kind::FallbackSampler};
        return PickResult{PickResult::Kind::Dummy};
    }

    // After pick() / pick_binding() gave a float texture binding a dummy: the integer view it passed over only
    // for its sample type (the same binding number when `by_binding`, else the first unused one of the binding's
    // dimension and sample count), taken. Its slot is a sample-type hint (sample_type_hints_model.h): with the
    // WGSL declaring it integer, pick() binds that view. nullopt: none.
    std::optional<size_t> pick_integer_texture(const WgslBinding& b, bool by_binding) {
        if (b.kind != WgslBindingKind::Texture || b.sample_type == WgslSampleType::Uint ||
            b.sample_type == WgslSampleType::Sint || b.sample_type == WgslSampleType::Depth)
            return std::nullopt;
        for (size_t i = 0; i < av_.size(); ++i) {
            const RemapResource& r = av_[i];
            if (used_[i] || r.is_dummy || r.kind != WgslBindingKind::Texture || !r.format || !integer_view(*r.format))
                continue;
            if (by_binding ? r.binding != b.binding
                           : (r.texture_usage && (*r.texture_usage & kRemapTextureUsageBinding) == 0) ||
                                 (r.view_dim && *r.view_dim != b.view_dim) ||
                                 (r.multisampled && *r.multisampled != b.multisampled))
                continue;
            used_[i] = true;
            return i;
        }
        return std::nullopt;
    }

private:
    static bool integer_view(uint8_t format) {
        const WgslSampleType t = texture_sample_type(format, true);
        return t == WgslSampleType::Uint || t == WgslSampleType::Sint;
    }

    PickResult buffer_result(size_t i, const RemapResource& r) {
        PickResult out{PickResult::Kind::Resource, i};
        out.offset = r.buffer_offset;
        out.size = r.buffer_size;
        const uint64_t dyn = dynamic_offset_for(r);
        if (dyn == 0) return out;
        const uint64_t eff = r.buffer_offset + dyn;
        uint64_t size = r.buffer_size;
        const uint64_t total = r.buffer_total;
        if (total > 0) {
            if (eff >= total) {
                PickResult d{PickResult::Kind::Dummy};
                d.dyn_oob = true;
                return d;
            }
            const uint64_t remaining = total - eff;
            if (size > 0 && size > remaining) {
                size = remaining;
                out.dyn_clamped = true;
            }
        }
        out.folded = true;
        out.offset = eff;
        out.size = size;
        return out;
    }

    uint64_t dynamic_offset_for(const RemapResource& r) const {
        return r.has_dynamic_offset && r.dynamic_offset_index < dyn_.size() ? dyn_[r.dynamic_offset_index] : 0;
    }

    const std::vector<RemapResource>& av_;
    const std::vector<uint32_t>& dyn_;
    bool f32f_;
    std::vector<bool> used_;
};

// An explicit layout built from the shader reflection may replace layout:'auto' for a remap pipeline
// only when its group 0 binds exactly the WGSL's @group(0) bindings (else the remapped bind group
// would carry entries the layout lacks, or miss ones it has).
inline bool remap_bindings_match(std::vector<uint32_t> layout_bindings, const std::vector<WgslBinding>& wgsl) {
    std::vector<uint32_t> w;
    for (const WgslBinding& b : wgsl) w.push_back(b.binding);
    std::sort(layout_bindings.begin(), layout_bindings.end());
    std::sort(w.begin(), w.end());
    return layout_bindings == w;
}

// A by-binding group 0 (fit_pipeline_layout, a title layout over the per-stage limits) keeps the title's
// buffer entries and their minBindingSize: the remap's minimum size per WGSL binding (`min_sizes`, from
// the reflection) is raised to the entry's, else Dawn rejects every group whose range only covers the
// WGSL's block ("Binding size ... is smaller than the minimum binding size").
inline void raise_remap_min_sizes(const std::vector<WgslBinding>& bindings,
                                  const std::vector<std::pair<uint32_t, uint64_t>>& entry_min_sizes,
                                  std::vector<uint64_t>* min_sizes) {
    if (min_sizes->size() < bindings.size()) min_sizes->resize(bindings.size(), 0);
    for (size_t i = 0; i < bindings.size(); ++i)
        for (const auto& [binding, min_size] : entry_min_sizes)
            if (binding == bindings[i].binding) (*min_sizes)[i] = std::max((*min_sizes)[i], min_size);
}

// The remap's minimum size per WGSL binding (`min_sizes`) raised to what the WGSL's own declaration
// needs (WgslBinding::min_size): a layout:'auto' pipeline without a usable reflection record takes its
// minBindingSize from the shader, so a range shorter than the declared block (a title CBV smaller than
// the translator's struct) is rejected by Dawn. Written storage is left alone: a padded copy of it
// would swallow the shader's writes.
inline void raise_remap_min_sizes_from_wgsl(const std::vector<WgslBinding>& bindings, std::vector<uint64_t>* min_sizes) {
    if (min_sizes->size() < bindings.size()) min_sizes->resize(bindings.size(), 0);
    for (size_t i = 0; i < bindings.size(); ++i)
        if (bindings[i].kind == WgslBindingKind::Uniform || bindings[i].kind == WgslBindingKind::ReadOnlyStorage)
            (*min_sizes)[i] = std::max((*min_sizes)[i], bindings[i].min_size);
}

// synthLayoutEntryForWgslBinding -> the executor's LayoutEntry fields (kind / subtype / format / dim)
// so the existing dummy resource builder can serve it. Buffers use minBindingSize 4096.
struct SynthLayoutEntry {
    uint32_t binding = 0;
    uint8_t kind = 0, subtype = 0, view_dim = 2, storage_format = 0;  // storage_format: code (0 = none)
    bool multisampled = false;
    uint64_t min_binding_size = 0;
};

inline uint8_t format_code_by_name(std::string_view name) {
    for (uint8_t c = 1; c < kFormatCodeCount; ++c)
        if (format_info(c).name == name) return c;
    return 0;
}

inline SynthLayoutEntry synth_layout_entry(const WgslBinding& b) {
    SynthLayoutEntry e;
    e.binding = b.binding;
    switch (b.kind) {
        case WgslBindingKind::Uniform: e.kind = 0; e.subtype = 0; e.min_binding_size = 4096; break;
        case WgslBindingKind::Storage: e.kind = 0; e.subtype = 1; e.min_binding_size = 4096; break;
        case WgslBindingKind::ReadOnlyStorage: e.kind = 0; e.subtype = 2; e.min_binding_size = 4096; break;
        case WgslBindingKind::Sampler: e.kind = 1; e.subtype = b.comparison ? 2 : 0; break;
        case WgslBindingKind::StorageTexture: {
            e.kind = 3;
            e.subtype = 0;  // write-only
            const uint8_t f = b.storage_format.empty() ? 0 : format_code_by_name(b.storage_format);
            e.storage_format = f ? f : 22;  // 'rgba8unorm' default
            e.view_dim = b.view_dim;
            break;
        }
        case WgslBindingKind::Texture:
            e.kind = 2;
            e.subtype = b.sample_type == WgslSampleType::Float ? 0
                        : b.sample_type == WgslSampleType::UnfilterableFloat ? 1
                        : b.sample_type == WgslSampleType::Depth ? 2
                        : b.sample_type == WgslSampleType::Sint ? 3 : 4;
            e.view_dim = b.view_dim;
            e.multisampled = b.multisampled;
            break;
    }
    return e;
}

// ---- pipeline layout fitting ----
//
// The title's explicit pipeline layout comes from its root signature; the pack WGSL of a stage can
// bind more than that layout has (the mesh-to-compute translations write their output through
// @group(3) @binding(0)), and a root signature whose resources are visible to every stage can put
// more bindings into one stage than the device allows (Dawn D3D12: 12 uniform and 16 storage buffers
// per stage), which makes the bind group layout, the pipeline layout and every pipeline built with it
// invalid. A fitted layout keeps the title's groups where they serve the WGSL and builds the others
// from the WGSL's own bindings.

constexpr uint32_t kFitMaxGroups = 4;  // WebGPU maxBindGroups default

// The statically referenced bindings of every @group(N), N < kFitMaxGroups (index = group), each
// sorted by binding and deduplicated like parse_wgsl_group0_bindings. Trailing unused groups are
// trimmed (an empty result: the WGSL binds nothing).
inline std::vector<std::vector<WgslBinding>> parse_wgsl_group_bindings(std::string_view wgsl) {
    using namespace layout_detail;
    std::vector<std::vector<WgslBinding>> groups;
    if (wgsl.empty()) return groups;
    const std::string cleaned = strip_wgsl_comments(wgsl);
    if (cleaned.empty()) return groups;
    std::vector<VarMatch> matches;
    for (size_t i = 0; i < cleaned.size();) {
        VarMatch m;
        if (cleaned[i] == '@' && match_group0_var(cleaned, i, &m, true)) {
            if (m.group < kFitMaxGroups) matches.push_back(m);
            i = m.end;
        } else {
            ++i;
        }
    }
    if (matches.empty()) return groups;
    std::string usage;
    const bool has_function = extract_function_bodies(cleaned, &usage);
    groups.resize(kFitMaxGroups);
    for (const VarMatch& m : matches) {
        std::vector<WgslBinding>& g = groups[m.group];
        bool seen = false;
        for (const WgslBinding& x : g) seen = seen || x.binding == m.binding;
        if (seen) continue;
        if (has_function && !references_name(usage, m.var_name)) continue;
        if (const std::optional<WgslBinding> entry = classify_wgsl_var(m)) g.push_back(*entry);
    }
    for (auto& g : groups)
        std::sort(g.begin(), g.end(), [](const WgslBinding& a, const WgslBinding& b) { return a.binding < b.binding; });
    while (!groups.empty() && groups.back().empty()) groups.pop_back();
    return groups;
}

// Stage visibility bits (GPUShaderStage): 1 vertex, 2 fragment, 4 compute.
constexpr uint32_t kFitVertex = 1, kFitFragment = 2, kFitCompute = 4;

// A WGSL binding of a fitted group with the stages that reference it.
struct FitBinding {
    WgslBinding b;
    uint32_t visibility = 0;
};

// One stage's WGSL bindings (by group) and its visibility bit.
struct FitStage {
    uint32_t stage_bit = 0;
    const std::vector<std::vector<WgslBinding>>* groups = nullptr;
};

// Every stage's bindings of `group` merged (merge_wgsl_group0_bindings' rule: a later `storage`
// upgrades a `read-only-storage`), with the visibility of every stage that binds it. A writable
// storage binding is not allowed in the vertex stage: the vertex bit is dropped when another stage
// binds it too.
inline std::vector<FitBinding> merge_fit_group(const std::vector<FitStage>& stages, size_t group) {
    std::vector<FitBinding> out;
    for (const FitStage& st : stages) {
        if (!st.groups || group >= st.groups->size()) continue;
        for (const WgslBinding& b : (*st.groups)[group]) {
            FitBinding* e = nullptr;
            for (FitBinding& x : out)
                if (x.b.binding == b.binding) e = &x;
            if (!e) {
                out.push_back(FitBinding{b, st.stage_bit});
                continue;
            }
            e->visibility |= st.stage_bit;
            if (e->b.kind == WgslBindingKind::ReadOnlyStorage && b.kind == WgslBindingKind::Storage) e->b = b;
        }
    }
    for (FitBinding& f : out) {
        const bool writable = f.b.kind == WgslBindingKind::Storage || f.b.kind == WgslBindingKind::StorageTexture;
        if (writable && (f.visibility & kFitVertex) && f.visibility != kFitVertex) f.visibility &= ~kFitVertex;
    }
    std::sort(out.begin(), out.end(), [](const FitBinding& a, const FitBinding& b) { return a.b.binding < b.b.binding; });
    return out;
}

// The per-stage binding limits a layout is checked against (GPUSupportedLimits *PerShaderStage).
struct StageLimits {
    uint32_t uniform_buffers = 12;
    uint32_t storage_buffers = 8;
    uint32_t sampled_textures = 16;
    uint32_t samplers = 16;
    uint32_t storage_textures = 4;
};

// One layout entry as the per-stage counts see it (kind / subtype as LayoutEntry: 0 buffer (0 uniform,
// 1 storage, 2 read-only storage), 1 sampler, 2 texture, 3 storage texture).
struct LimitEntry {
    uint32_t visibility = 0;
    uint8_t kind = 0, subtype = 0;
};

inline LimitEntry limit_entry_of(const FitBinding& f) {
    const SynthLayoutEntry se = synth_layout_entry(f.b);
    return LimitEntry{f.visibility, se.kind, se.subtype};
}

// "" when every stage stays within `lim` over all `entries` (all groups of one pipeline layout), else
// the first excess, e.g. "uniform buffers 15 > 12 (vertex)".
inline std::string stage_limit_excess(const std::vector<LimitEntry>& entries, const StageLimits& lim) {
    static const char* const kStage[3] = {"vertex", "fragment", "compute"};
    static const char* const kWhat[5] = {"uniform buffers", "storage buffers", "sampled textures", "samplers",
                                         "storage textures"};
    const uint32_t cap[5] = {lim.uniform_buffers, lim.storage_buffers, lim.sampled_textures, lim.samplers,
                             lim.storage_textures};
    for (uint32_t s = 0; s < 3; ++s) {
        const uint32_t bit = 1u << s;
        uint32_t n[5] = {};
        for (const LimitEntry& e : entries) {
            if (!(e.visibility & bit)) continue;
            if (e.kind == 0) ++n[e.subtype == 0 ? 0 : 1];
            else if (e.kind == 1) ++n[3];
            else if (e.kind == 2) ++n[2];
            else ++n[4];
        }
        for (int k = 0; k < 5; ++k)
            if (n[k] > cap[k])
                return std::string(kWhat[k]) + " " + std::to_string(n[k]) + " > " + std::to_string(cap[k]) + " (" +
                       kStage[s] + ")";
    }
    return {};
}

// A reflected layout entry (reflection_model.h) as the per-stage counts see it; an external texture
// counts as a sampled texture.
inline LimitEntry limit_entry_of(const reflect::LayoutEntryDesc& le) {
    using K = reflect::LayoutEntryDesc::Kind;
    const uint8_t kind = le.kind == K::Buffer ? 0 : le.kind == K::Sampler ? 1 : le.kind == K::StorageTexture ? 3 : 2;
    return LimitEntry{le.visibility, kind, static_cast<uint8_t>(le.kind == K::Buffer ? le.buffer_type : 0)};
}

// stage_limit_excess over every group of a layout built from the stages' reflection.
inline std::string reflected_limit_excess(const std::vector<std::vector<reflect::LayoutEntryDesc>>& groups,
                                          const StageLimits& lim) {
    std::vector<LimitEntry> entries;
    for (const auto& g : groups)
        for (const reflect::LayoutEntryDesc& le : g) entries.push_back(limit_entry_of(le));
    return stage_limit_excess(entries, lim);
}

// Where each group of a fitted layout comes from.
enum class FitSource : uint8_t {
    Explicit,  // the title's bind group layout (its bind groups bind as they are)
    Wgsl,      // built from the WGSL bindings (group 0: the remap binds it; others: dummies unless bound)
    Empty,     // padding below a used group
};

// One explicit group as the fit sees it: its entries (nullopt: not known, a manifest layout).
struct FitExplicitGroup {
    std::optional<std::vector<Group0LayoutEntry>> entries;
};

// The source of every group of the fitted layout: group 0 is Wgsl when `remap_group0` (the remap binds
// it), else the title's; a higher group is the title's when it serves the WGSL's bindings there (or the
// WGSL binds nothing in it), else built from the WGSL; a gap below a used group is Empty.
inline std::vector<FitSource> fit_layout_groups(const std::vector<FitExplicitGroup>& explicit_groups,
                                                const std::vector<std::vector<FitBinding>>& wgsl, bool remap_group0) {
    const size_t n = std::max(explicit_groups.size(), wgsl.size());
    std::vector<FitSource> out(n, FitSource::Empty);
    for (size_t g = 0; g < n; ++g) {
        const bool used = g < wgsl.size() && !wgsl[g].empty();
        const bool have = g < explicit_groups.size();
        if (g == 0 && remap_group0) {
            out[g] = FitSource::Wgsl;
            continue;
        }
        if (have) {
            bool serves = !used || !explicit_groups[g].entries;
            if (!serves) {
                std::vector<WgslBinding> wb;
                for (const FitBinding& f : wgsl[g]) wb.push_back(f.b);
                serves = explicit_layout_compatible(&*explicit_groups[g].entries, wb);
            }
            if (serves) {
                out[g] = FitSource::Explicit;
                continue;
            }
        }
        out[g] = used ? FitSource::Wgsl : FitSource::Empty;
    }
    return out;
}

// True when the title's layout cannot serve the WGSL as it is: a group the WGSL binds above group 0 is
// missing or does not match (group 0 has the remap), or the layout is over the per-stage limits.
inline bool layout_needs_fit(const std::vector<FitSource>& sources, size_t explicit_count, bool over_limits) {
    if (over_limits) return true;
    for (size_t g = 1; g < sources.size(); ++g)
        if (g >= explicit_count || sources[g] != FitSource::Explicit) return true;
    return false;
}

// The class of an async pipeline creation failure (Dawn's message), for the boot report:
// "missing_group" (the WGSL binds a group the layout lacks), "stage_limit_<what>" (a layout or the
// shader itself over a per-stage limit), "invalid_layout" (built with a layout that failed earlier,
// usually over a limit), "binding_mismatch" (a layout entry of another type than the WGSL's), "other".
inline std::string classify_pipeline_failure(std::string_view msg) {
    if (msg.find("doesn't have a BindGroupLayout for this index") != std::string_view::npos) return "missing_group";
    const size_t lim = msg.find("exceeds the maximum per-stage limit");
    if (lim != std::string_view::npos) {
        static const char* const kWhat[] = {"uniform buffers", "storage buffers", "sampled textures", "samplers",
                                            "storage textures"};
        for (const char* w : kWhat) {
            if (msg.find(std::string("number of ") + w) != std::string_view::npos) {
                std::string k = std::string("stage_limit_") + w;
                for (char& c : k)
                    if (c == ' ') c = '_';
                return k;
            }
        }
        return "stage_limit";
    }
    if (msg.find("PipelineLayout") != std::string_view::npos && msg.find("is invalid due to a previous error") != std::string_view::npos)
        return "invalid_layout";
    if (msg.find("is not compatible with the type in the layout") != std::string_view::npos ||
        msg.find("doesn't match the type in the layout") != std::string_view::npos)
        return "binding_mismatch";
    // The module itself failed (WGSL parse / validation): the cause is in the shader text, not the layout.
    if (msg.find("ShaderModule") != std::string_view::npos && msg.find("is invalid due to a previous error") != std::string_view::npos)
        return "invalid_module";
    if (msg.find("texture sample type") != std::string_view::npos) return "sample_type_mismatch";
    if (msg.find("doesn't match the fragment module output type") != std::string_view::npos) return "output_type_mismatch";
    if (msg.find("isn't compatible with the layout's") != std::string_view::npos ||
        msg.find("isn't compatible with the layout") != std::string_view::npos)
        return "binding_mismatch";
    return "other";
}

// Grouped summary of ALL async pipeline failures: key = kind + shader hashes, value = count.
inline std::string failure_group_key(const std::string& kind, uint64_t vs, uint64_t fs) {
    char b[48];
    std::snprintf(b, sizeof b, "|%016llx|%016llx", static_cast<unsigned long long>(vs), static_cast<unsigned long long>(fs));
    return kind + b;
}
// After a device recovery the journal replay builds every pipeline again: one that fails with a group that
// already failed is that failure again (recovery_replay_pipeline_failures), not a new one.
inline bool replayed_pipeline_failure(const std::map<std::string, uint64_t>& groups, const std::string& group, bool recovered) {
    return recovered && groups.count(group) != 0;
}
struct FailureGroup {
    std::string kind;
    uint64_t vs = 0, fs = 0, count = 0;
    std::string sample;  // the group's first message (top_failure_groups with `samples`)
};
// The first message of a group, cut to `max_len` with quotes, backslashes and control characters
// blanked (it is embedded verbatim in the stats JSON).
inline std::string failure_sample(std::string_view msg, size_t max_len = 240) {
    std::string out;
    for (size_t i = 0; i < msg.size() && out.size() < max_len; ++i) {
        const char c = msg[i];
        out += (static_cast<unsigned char>(c) < 0x20 || c == '"' || c == '\\') ? ' ' : c;
    }
    return out;
}
// The `n` largest groups (count descending, then key ascending for stable output).
inline std::vector<FailureGroup> top_failure_groups(const std::map<std::string, uint64_t>& groups, size_t n,
                                                    const std::map<std::string, std::string>* samples = nullptr) {
    std::vector<FailureGroup> out;
    for (const auto& [key, count] : groups) {
        FailureGroup g;
        g.count = count;
        const size_t a = key.find('|');
        if (a == std::string::npos) continue;
        g.kind = key.substr(0, a);
        unsigned long long vs = 0, fs = 0;
        std::sscanf(key.c_str() + a + 1, "%llx|%llx", &vs, &fs);
        g.vs = vs;
        g.fs = fs;
        if (samples) {
            const auto it = samples->find(key);
            if (it != samples->end()) g.sample = it->second;
        }
        out.push_back(std::move(g));
    }
    std::stable_sort(out.begin(), out.end(), [](const FailureGroup& x, const FailureGroup& y) { return x.count > y.count; });
    if (out.size() > n) out.resize(n);
    return out;
}

// A layout still over the limits after the fit: the title's groups the WGSL does not bind at all
// (descriptor tables of other root parameters, visible to every stage) still count against the
// stage limits. Replace them with padding, which the executor binds itself for this pipeline
// (`force` groups); returns the groups replaced (bit = group).
inline uint8_t replace_unused_groups(std::vector<FitSource>* sources, const std::vector<std::vector<FitBinding>>& wgsl) {
    uint8_t mask = 0;
    for (size_t g = 0; g < sources->size() && g < kFitMaxGroups; ++g) {
        const bool used = g < wgsl.size() && !wgsl[g].empty();
        if ((*sources)[g] == FitSource::Explicit && !used) {
            (*sources)[g] = FitSource::Empty;
            mask |= static_cast<uint8_t>(1u << g);
        }
    }
    return mask;
}

}  // namespace playgta6::gpu::native_exec

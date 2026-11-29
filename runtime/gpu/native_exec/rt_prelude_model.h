// Native executor: RT BVH WGSL prelude detection and injection (docs/RAYTRACING_DESIGN.md C3/C4,
// Issue #2348 / Refs #663). Pure C++20 with zero WebGPU/Dawn dependencies so unit tests run on
// every host build (tests/test_native_exec_model.cpp).
//
// Mirrors web/workers/rt_bvh_prelude.js:
// - Zero-copy / zero-allocation fast path for the 99.9% of non-RT shaders.
// - Skips `//` and nested `/* ... */` WGSL comments when scanning for live helper calls/definitions.
// - Preserves leading WGSL global directives (`enable ...;`, `requires ...;`, `diagnostic(...);`)
//   at the top of the module and deduplicates any directives present in `prelude`.
// - Idempotent: never double-defines `pg6_bvh_intersect` or `pg6_load32`.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace playgta6::gpu::native_exec {

namespace rt_prelude_detail {

inline bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

inline bool is_ident_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_ident_char(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

inline bool starts_with_utf8_bom(std::string_view s, size_t pos = 0) {
    return pos + 3 <= s.size() &&
           static_cast<unsigned char>(s[pos]) == 0xEF &&
           static_cast<unsigned char>(s[pos + 1]) == 0xBB &&
           static_cast<unsigned char>(s[pos + 2]) == 0xBF;
}

inline std::string_view strip_leading_utf8_bom(std::string_view s) {
    return starts_with_utf8_bom(s, 0) ? s.substr(3) : s;
}

inline size_t skip_comment_at(std::string_view s, size_t pos) {
    const size_t n = s.size();
    if (pos + 1 >= n || s[pos] != '/') return pos;
    const char next = s[pos + 1];
    if (next == '/') {
        size_t i = pos + 2;
        while (i < n && s[i] != '\n') ++i;
        return i;
    }
    if (next == '*') {
        size_t i = pos + 2;
        int depth = 1;
        while (i < n && depth > 0) {
            if (s[i] == '/' && i + 1 < n && s[i + 1] == '*') {
                ++depth;
                i += 2;
            } else if (s[i] == '*' && i + 1 < n && s[i + 1] == '/') {
                --depth;
                i += 2;
            } else {
                ++i;
            }
        }
        return i;
    }
    return pos;
}

inline size_t skip_trivia(std::string_view s, size_t pos) {
    const size_t n = s.size();
    while (pos < n) {
        if (is_ascii_space(s[pos])) {
            ++pos;
            continue;
        }
        if (starts_with_utf8_bom(s, pos)) {
            pos += 3;
            continue;
        }
        const size_t after = skip_comment_at(s, pos);
        if (after != pos) {
            pos = after;
            continue;
        }
        break;
    }
    return pos;
}

inline bool is_rt_helper_call_name(std::string_view ident) {
    return ident == "pg6_bvh_intersect" || ident == "pg6_load32" || ident == "pg6_bvh_trace_ray";
}

inline bool is_rt_helper_def_name(std::string_view ident) {
    return ident == "pg6_bvh_intersect" || ident == "pg6_load32";
}

struct HelperScanResult {
    bool has_call = false;
    bool has_def = false;
};

// Single-pass zero-allocation WGSL token scan for live RT helper calls and definitions.
inline HelperScanResult scan_rt_helpers(std::string_view wgsl) {
    HelperScanResult result;
    const size_t n = wgsl.size();
    size_t i = 0;
    bool prev_was_fn = false;
    bool prev_was_dot = false;
    while (i < n) {
        const size_t after_comment = skip_comment_at(wgsl, i);
        if (after_comment != i) {
            i = after_comment;
            continue;
        }
        if (is_ascii_space(wgsl[i])) {
            ++i;
            continue;
        }
        if (starts_with_utf8_bom(wgsl, i)) {
            i += 3;
            continue;
        }
        if (is_ident_start(wgsl[i])) {
            const size_t start = i;
            ++i;
            while (i < n && is_ident_char(wgsl[i])) ++i;
            const std::string_view ident = wgsl.substr(start, i - start);
            if (prev_was_fn) {
                if (is_rt_helper_def_name(ident)) {
                    const size_t after_ws = skip_trivia(wgsl, i);
                    if (after_ws < n && wgsl[after_ws] == '(') {
                        result.has_def = true;
                        return result;
                    }
                }
                prev_was_fn = false;
            } else if (!prev_was_dot && ident == "fn") {
                prev_was_fn = true;
            } else if (!prev_was_dot && is_rt_helper_call_name(ident)) {
                const size_t after_ws = skip_trivia(wgsl, i);
                if (after_ws < n && wgsl[after_ws] == '(') {
                    result.has_call = true;
                }
                prev_was_fn = false;
            } else {
                prev_was_fn = false;
            }
            prev_was_dot = false;
            continue;
        }
        prev_was_dot = (wgsl[i] == '.');
        prev_was_fn = false;
        ++i;
    }
    return result;
}

enum class DirectiveKind { None, Enable, Requires, Diagnostic };

struct DirectiveSpan {
    DirectiveKind kind = DirectiveKind::None;
    size_t kw_start = 0;
    size_t after_kw = 0;
    size_t semi_pos = 0;  // index of terminating ';'
};

inline DirectiveKind match_directive_keyword(std::string_view s, size_t pos, size_t* after_kw) {
    const size_t n = s.size();
    auto check = [&](std::string_view kw, bool allow_lparen) -> bool {
        if (pos + kw.size() > n || s.substr(pos, kw.size()) != kw) return false;
        const size_t after = pos + kw.size();
        if (after >= n) return false;
        const char ch = s[after];
        if (is_ascii_space(ch) || ch == '/' || (allow_lparen && ch == '(')) {
            *after_kw = after;
            return true;
        }
        return false;
    };
    if (check("enable", false)) return DirectiveKind::Enable;
    if (check("requires", false)) return DirectiveKind::Requires;
    if (check("diagnostic", true)) return DirectiveKind::Diagnostic;
    return DirectiveKind::None;
}

// Finds the byte offset immediately after any leading WGSL global directives (`enable ...;`,
// `requires ...;`, `diagnostic(...);`). Returns 0 when the module has no top-of-file directives.
inline size_t find_global_directives_end(std::string_view wgsl, std::vector<DirectiveSpan>* spans = nullptr) {
    const size_t n = wgsl.size();
    size_t pos = 0;
    size_t last_end = 0;

    while (pos < n) {
        const size_t kw_start = skip_trivia(wgsl, pos);
        if (kw_start >= n) break;
        size_t after_kw = 0;
        const DirectiveKind kind = match_directive_keyword(wgsl, kw_start, &after_kw);
        if (kind == DirectiveKind::None) break;

        size_t i = after_kw;
        int paren_depth = 0;
        bool found_semi = false;
        size_t semi_pos = 0;
        while (i < n) {
            const size_t after_comment = skip_comment_at(wgsl, i);
            if (after_comment != i) {
                i = after_comment;
                continue;
            }
            const char ch = wgsl[i];
            if (ch == '(') {
                ++paren_depth;
                ++i;
            } else if (ch == ')') {
                if (paren_depth > 0) --paren_depth;
                ++i;
            } else if (ch == ';' && paren_depth == 0) {
                semi_pos = i;
                ++i;
                found_semi = true;
                break;
            } else {
                ++i;
            }
        }
        if (!found_semi) break;

        // Keep any same-line trailing spaces/tabs, inline '//' comment, and line break with the directive.
        size_t tail = i;
        while (tail < n && (wgsl[tail] == ' ' || wgsl[tail] == '\t')) ++tail;
        if (tail + 1 < n && wgsl[tail] == '/' && wgsl[tail + 1] == '/') {
            tail = skip_comment_at(wgsl, tail);
        }
        if (tail < n && wgsl[tail] == '\r') {
            ++tail;
            if (tail < n && wgsl[tail] == '\n') ++tail;
            i = tail;
        } else if (tail < n && wgsl[tail] == '\n') {
            i = tail + 1;
        }

        if (spans) {
            spans->push_back(DirectiveSpan{kind, kw_start, after_kw, semi_pos});
        }
        last_end = i;
        pos = i;
    }

    return last_end;
}

inline void collect_enable_extensions(std::string_view wgsl, const DirectiveSpan& span,
                                      std::vector<std::string_view>* out) {
    size_t i = span.after_kw;
    while (i < span.semi_pos) {
        i = skip_trivia(wgsl, i);
        if (i >= span.semi_pos) break;
        if (is_ident_start(wgsl[i])) {
            const size_t start = i;
            ++i;
            while (i < span.semi_pos && is_ident_char(wgsl[i])) ++i;
            out->push_back(wgsl.substr(start, i - start));
        } else {
            ++i;
        }
    }
}

inline std::string normalize_directive_text(std::string_view wgsl, const DirectiveSpan& span) {
    std::string out;
    out.reserve((span.semi_pos - span.kw_start) + 1);
    size_t i = span.kw_start;
    bool need_space = false;
    while (i <= span.semi_pos && i < wgsl.size()) {
        const size_t after_comment = skip_comment_at(wgsl, i);
        if (after_comment != i) {
            need_space = !out.empty();
            i = after_comment;
            continue;
        }
        if (is_ascii_space(wgsl[i])) {
            need_space = !out.empty();
            ++i;
            continue;
        }
        if (need_space && is_ident_char(out.back()) && is_ident_char(wgsl[i])) {
            out.push_back(' ');
        }
        need_space = false;
        out.push_back(wgsl[i]);
        ++i;
    }
    return out;
}

inline bool contains_sv(const std::vector<std::string_view>& vec, std::string_view item) {
    for (const std::string_view v : vec) {
        if (v == item) return true;
    }
    return false;
}

inline bool contains_str(const std::vector<std::string>& vec, const std::string& item) {
    for (const std::string& v : vec) {
        if (v == item) return true;
    }
    return false;
}

}  // namespace rt_prelude_detail

// Returns true iff `wgsl` needs the runtime RT BVH prelude (`playgta6::gpu::rt_bvh::prelude_wgsl()`):
// - false if `wgsl` is empty or already defines `fn pg6_bvh_intersect(` or `fn pg6_load32(`
//   outside comments;
// - true if `reflection_rt_arena` is true, or `wgsl` calls `pg6_bvh_intersect(`, `pg6_load32(`,
//   or `pg6_bvh_trace_ray(` outside `//` and nested `/* ... */` comments.
// Performs zero heap allocations.
inline bool wgsl_needs_rt_bvh_prelude(std::string_view wgsl, bool reflection_rt_arena = false) {
    wgsl = rt_prelude_detail::strip_leading_utf8_bom(wgsl);
    if (wgsl.empty()) return false;
    const bool has_intersect = wgsl.find("pg6_bvh_intersect") != std::string_view::npos;
    const bool has_load32 = wgsl.find("pg6_load32") != std::string_view::npos;
    const bool has_trace_ray = wgsl.find("pg6_bvh_trace_ray") != std::string_view::npos;
    if (!reflection_rt_arena) {
        if (!has_intersect && !has_load32 && !has_trace_ray) return false;
    } else {
        if (!has_intersect && !has_load32) return true;
    }
    const rt_prelude_detail::HelperScanResult scan = rt_prelude_detail::scan_rt_helpers(wgsl);
    if (scan.has_def) return false;
    return reflection_rt_arena || scan.has_call;
}

// Zero-copy / zero-allocation fast path: returns false without modifying `out` when `wgsl` does
// not need the RT BVH prelude (or `prelude` is empty). When injection is needed, writes the
// combined WGSL into `*out` (safe even when `wgsl` aliases `*out`), placing `prelude` cleanly
// after any leading WGSL `enable` / `requires` / `diagnostic` directives and deduplicating any
// leading directives carried by `prelude` itself.
inline bool maybe_inject_rt_bvh_prelude(std::string_view wgsl, std::string_view prelude,
                                        bool reflection_rt_arena, std::string* out) {
    using namespace rt_prelude_detail;
    const std::string_view prelude_src = strip_leading_utf8_bom(prelude);
    if (prelude_src.empty() || !wgsl_needs_rt_bvh_prelude(wgsl, reflection_rt_arena)) {
        return false;
    }
    if (!out) return true;

    const std::string_view source = strip_leading_utf8_bom(wgsl);

    std::vector<DirectiveSpan> prelude_spans;
    const size_t prelude_dir_end = find_global_directives_end(prelude_src, &prelude_spans);

    std::string combined;
    combined.reserve(source.size() + prelude_src.size() + 2);

    if (prelude_dir_end == 0) {
        const size_t wgsl_dir_end = find_global_directives_end(source);
        if (wgsl_dir_end == 0) {
            combined.append(prelude_src);
            if (!combined.empty() && combined.back() != '\n' && !source.empty() &&
                source.front() != '\n' && source.front() != '\r') {
                combined.push_back('\n');
            }
            combined.append(source);
        } else {
            const std::string_view prefix = source.substr(0, wgsl_dir_end);
            const std::string_view rest = source.substr(wgsl_dir_end);
            combined.append(prefix);
            if (!prefix.empty() && prefix.back() != '\n') combined.push_back('\n');
            combined.append(prelude_src);
            if (!combined.empty() && combined.back() != '\n' && !rest.empty() &&
                rest.front() != '\n' && rest.front() != '\r') {
                combined.push_back('\n');
            }
            combined.append(rest);
        }
    } else {
        std::vector<DirectiveSpan> wgsl_spans;
        const size_t wgsl_dir_end = find_global_directives_end(source, &wgsl_spans);

        std::vector<std::string_view> existing_enables;
        std::vector<std::string> existing_other;
        for (const DirectiveSpan& s : wgsl_spans) {
            if (s.kind == DirectiveKind::Enable) {
                collect_enable_extensions(source, s, &existing_enables);
            } else {
                existing_other.push_back(normalize_directive_text(source, s));
            }
        }

        const std::string_view prefix = source.substr(0, wgsl_dir_end);
        const std::string_view rest = source.substr(wgsl_dir_end);
        combined.append(prefix);
        if (!prefix.empty() && prefix.back() != '\n') combined.push_back('\n');

        for (const DirectiveSpan& ps : prelude_spans) {
            if (ps.kind == DirectiveKind::Enable) {
                std::vector<std::string_view> exts;
                collect_enable_extensions(prelude_src, ps, &exts);
                bool emitted = false;
                for (const std::string_view ext : exts) {
                    if (contains_sv(existing_enables, ext)) continue;
                    existing_enables.push_back(ext);
                    if (!emitted) {
                        combined.append("enable ");
                        emitted = true;
                    } else {
                        combined.append(", ");
                    }
                    combined.append(ext);
                }
                if (emitted) combined.append(";\n");
            } else {
                std::string norm = normalize_directive_text(prelude_src, ps);
                if (contains_str(existing_other, norm)) continue;
                existing_other.push_back(std::move(norm));
                combined.append(prelude_src.substr(ps.kw_start, ps.semi_pos - ps.kw_start + 1));
                combined.push_back('\n');
            }
        }

        const std::string_view prelude_body = prelude_src.substr(prelude_dir_end);
        combined.append(prelude_body);
        if (!combined.empty() && combined.back() != '\n' && !rest.empty() &&
            rest.front() != '\n' && rest.front() != '\r') {
            combined.push_back('\n');
        }
        combined.append(rest);
    }

    *out = std::move(combined);
    return true;
}

// Convenience wrapper that returns the resulting WGSL string (unchanged copy if not needed).
inline std::string inject_rt_bvh_prelude_if_needed(std::string_view wgsl, std::string_view prelude,
                                                   bool reflection_rt_arena = false,
                                                   bool* injected_out = nullptr) {
    std::string out;
    const bool injected = maybe_inject_rt_bvh_prelude(wgsl, prelude, reflection_rt_arena, &out);
    if (injected_out) *injected_out = injected;
    if (!injected) return std::string(wgsl);
    return out;
}

}  // namespace playgta6::gpu::native_exec

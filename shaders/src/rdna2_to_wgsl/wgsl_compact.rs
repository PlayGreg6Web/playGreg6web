//! Semantic-preserving post-Naga WGSL compaction:
//!
//! 1. Redundant function-scope `var` zero-initializer stripping (`strip_redundant_wgsl_zero_inits`):
//!    by WGSL spec §7.2, function-scope `var x: T;` declarations with an explicit scalar or vector
//!    type are already zero-initialized (`0u`, `0i`, `+0.0`, `false`, `vecN<T>(0)`). Stripping
//!    `= 0u;`, `= 0i;`, `= 0f;` / `= 0.0;`, `= false;`, and vector zero constructors (`= vec4<f32>();`,
//!    `= vec4<f32>(0f);`, `= vec4<u32>(0u);`, `= vec4<i32>(0i);`, `= vec4<f32>(0f, 0f, 0f, 0f);`,
//!    `vec2`/`vec3`/`vec4` and shorthand `vecNf`/`vecNu`/`vecNi`) on typed function-scope `var`s
//!    (never on untyped `var`, `let`, `const`, `override`, `for(...)` headers, `-0.0`, or
//!    module-scope variables) shrinks WGSL losslessly.
//! 2. Lexer-aware, comment-preserving, dot-member-safe, collision-free bijective renaming of:
//!    - Naga's anonymous baked expression temporaries (`_e<digits>`), and
//!    - Verbose translator-generated function-scope internal locals (`v_<2+digits>_`, `s_<2+digits>_`,
//!      `ds_app_base_*`, `ds_cas_old_*`, `satomic_old_*`, `mtbuf_hw_*`, `mtbuf_w_*`, `lane_v*`,
//!      `_c5tex_load_*`, `_c5tex_samp_*`, `_btex_load_*`, `_pg6_f32_bits_spill*`,
//!      `_pg6_ro_base_*`, `_pg6_ro_len_*`, `_pg6_iter*`, `sbuf_ld_*`)
//!    into the shortest valid non-colliding WGSL identifiers (`_a`..`_Z`, `_a0`..`_ZZ`, ...),
//!    sorted by descending usage frequency and strictly never lengthening any identifier or
//!    touching entry points, `@group`/`@binding` globals, structs/fields, parameters, or builtins.

use std::collections::{HashMap, HashSet};

const FIRST_ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
const REST_ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// Returns `true` iff `ident` matches Naga's anonymous temporary pattern `^_e[0-9]+$`.
#[inline]
fn is_naga_temp_ident(ident: &str) -> bool {
    let bytes = ident.as_bytes();
    bytes.len() >= 3
        && bytes[0] == b'_'
        && bytes[1] == b'e'
        && bytes[2..].iter().all(|b| b.is_ascii_digit())
}

/// Returns `true` iff `ident` matches a verbose translator-generated internal function-scope local
/// that can be safely shortened without affecting entry points, reflection, or structural markers.
fn is_verbose_internal_local(ident: &str) -> bool {
    let bytes = ident.as_bytes();
    // Multi-digit VGPR/SGPR locals: `v_10_`..`v_255_`, `s_10_`..`s_105_` (optional trailing `_`).
    if bytes.len() >= 4 && matches!(bytes[0], b'v' | b's') && bytes[1] == b'_' {
        let rest = &bytes[2..];
        let digits = rest.strip_suffix(b"_").unwrap_or(rest);
        if digits.len() >= 2 && digits.iter().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    // Note: single-digit `v_0_`..`v_9_`/`s_0_`..`s_9_` and structural CF/dispatch markers
    // (`_pg6_loop`, `_pg6_sel`, `_pg6_pc`, `_pg6_desc_sel`) stay untouched in always-on
    // `wgsl_compact` so unit/integration tests inspecting translated WGSL stay green; pack-mode
    // minification (`wgsl_minify::minify_wgsl_for_pack`) compacts all of them.
    const VERBOSE_PREFIXES: &[&str] = &[
        "ds_app_base_",
        "ds_cas_old_",
        "satomic_old_",
        "mtbuf_hw_",
        "mtbuf_w_",
        "lane_v",
        "_c5tex_load_",
        "_c5tex_samp_",
        "_btex_load_",
        "_pg6_f32_bits_spill",
        "_pg6_ro_base_",
        "_pg6_ro_len_",
        "_pg6_iter",
        "sbuf_ld_",
    ];
    VERBOSE_PREFIXES.iter().any(|p| ident.starts_with(p))
}

/// Deterministic generator of valid WGSL identifiers of the form `_[a-zA-Z][0-9a-zA-Z]*`.
/// Never starts with `__` (reserved in WGSL), never starts with a digit, and never matches any
/// WGSL keyword (no WGSL keyword starts with `_`).
struct ShortIdentGen {
    len_after_underscore: usize,
    digits: Vec<usize>,
}

impl ShortIdentGen {
    fn new() -> Self {
        Self {
            len_after_underscore: 1,
            digits: vec![0],
        }
    }

    #[inline]
    fn current_len(&self) -> usize {
        1 + self.len_after_underscore
    }

    fn next_ident(&mut self) -> String {
        let mut s = String::with_capacity(1 + self.len_after_underscore);
        s.push('_');
        s.push(FIRST_ALPHABET[self.digits[0]] as char);
        for &d in &self.digits[1..] {
            s.push(REST_ALPHABET[d] as char);
        }

        // Increment mixed-radix counter (digit 0 is base 52, digits 1.. are base 62).
        let mut pos = self.digits.len();
        let mut carry = true;
        while pos > 0 && carry {
            pos -= 1;
            let radix = if pos == 0 {
                FIRST_ALPHABET.len()
            } else {
                REST_ALPHABET.len()
            };
            self.digits[pos] += 1;
            if self.digits[pos] < radix {
                carry = false;
            } else {
                self.digits[pos] = 0;
            }
        }
        if carry {
            self.len_after_underscore += 1;
            self.digits = vec![0; self.len_after_underscore];
        }
        s
    }
}

/// Advance `*i` past a WGSL numeric literal starting at `*i` (`bytes[*i].is_ascii_digit()`).
fn consume_numeric_literal(bytes: &[u8], i: &mut usize) {
    let len = bytes.len();
    let is_hex = bytes[*i] == b'0' && *i + 1 < len && matches!(bytes[*i + 1], b'x' | b'X');
    if is_hex {
        *i += 2;
        while *i < len && (bytes[*i].is_ascii_hexdigit() || bytes[*i] == b'.') {
            *i += 1;
        }
        if *i < len && matches!(bytes[*i], b'p' | b'P') {
            *i += 1;
            if *i < len && matches!(bytes[*i], b'+' | b'-') {
                *i += 1;
            }
            while *i < len && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
        }
    } else {
        while *i < len && (bytes[*i].is_ascii_digit() || bytes[*i] == b'.') {
            *i += 1;
        }
        if *i < len && matches!(bytes[*i], b'e' | b'E') {
            *i += 1;
            if *i < len && matches!(bytes[*i], b'+' | b'-') {
                *i += 1;
            }
            while *i < len && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
        }
    }
    if *i < len && matches!(bytes[*i], b'u' | b'i' | b'f' | b'h') {
        *i += 1;
    }
}

/// Returns `true` iff `lit` is an exact non-negative WGSL zero literal valid for scalar `ty`
/// (`u32`, `i32`, or `f32`). Strictly rejects negative zero (`-0.0`) because unary `-` is never
/// part of `lit`.
fn is_positive_zero_numeric_literal(lit: &str, ty: &str) -> bool {
    let bytes = lit.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_digit() {
        return false;
    }
    match ty {
        "u32" | "i32" => {
            let expected_suffix = if ty == "u32" { b'u' } else { b'i' };
            let core = match bytes.last().copied() {
                Some(s) if s == expected_suffix => &bytes[..bytes.len() - 1],
                Some(b'u' | b'i' | b'f' | b'h') => return false,
                _ => bytes,
            };
            if let Some(hex) = core.strip_prefix(b"0x").or_else(|| core.strip_prefix(b"0X")) {
                !hex.is_empty() && hex.iter().all(|&b| b == b'0')
            } else {
                !core.is_empty() && core.iter().all(|&b| b == b'0')
            }
        }
        "f32" => {
            let core = match bytes.last().copied() {
                Some(b'f') => &bytes[..bytes.len() - 1],
                Some(b'u' | b'i' | b'h') => return false,
                _ => bytes,
            };
            if let Some(hex) = core.strip_prefix(b"0x").or_else(|| core.strip_prefix(b"0X")) {
                let mantissa = match hex.iter().position(|&b| matches!(b, b'p' | b'P')) {
                    Some(pos) => &hex[..pos],
                    None => hex,
                };
                let mut saw_zero = false;
                let mut dot_count = 0usize;
                for &b in mantissa {
                    if b == b'0' {
                        saw_zero = true;
                    } else if b == b'.' {
                        dot_count += 1;
                    } else {
                        return false;
                    }
                }
                saw_zero && dot_count <= 1
            } else {
                let mantissa = match core.iter().position(|&b| matches!(b, b'e' | b'E')) {
                    Some(pos) => &core[..pos],
                    None => core,
                };
                let mut saw_zero = false;
                let mut dot_count = 0usize;
                for &b in mantissa {
                    if b == b'0' {
                        saw_zero = true;
                    } else if b == b'.' {
                        dot_count += 1;
                    } else {
                        return false;
                    }
                }
                saw_zero && dot_count <= 1
            }
        }
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ZeroInitType {
    Scalar(&'static str),
    Vector { lanes: u8, elem: &'static str },
}

/// Parse an explicit scalar or vector WGSL type starting at `*p`:
/// `u32`, `i32`, `f32`, `bool`, `vec[234]<u32|i32|f32|bool>`, or `vec[234][uif]`.
fn parse_zero_init_type(wgsl: &str, p: &mut usize) -> Option<ZeroInitType> {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let ty_start = *p;
    while *p < len && (bytes[*p].is_ascii_alphanumeric() || bytes[*p] == b'_') {
        *p += 1;
    }
    let ty = &wgsl[ty_start..*p];
    match ty {
        "u32" => Some(ZeroInitType::Scalar("u32")),
        "i32" => Some(ZeroInitType::Scalar("i32")),
        "f32" => Some(ZeroInitType::Scalar("f32")),
        "bool" => Some(ZeroInitType::Scalar("bool")),
        "vec2f" => Some(ZeroInitType::Vector { lanes: 2, elem: "f32" }),
        "vec2u" => Some(ZeroInitType::Vector { lanes: 2, elem: "u32" }),
        "vec2i" => Some(ZeroInitType::Vector { lanes: 2, elem: "i32" }),
        "vec3f" => Some(ZeroInitType::Vector { lanes: 3, elem: "f32" }),
        "vec3u" => Some(ZeroInitType::Vector { lanes: 3, elem: "u32" }),
        "vec3i" => Some(ZeroInitType::Vector { lanes: 3, elem: "i32" }),
        "vec4f" => Some(ZeroInitType::Vector { lanes: 4, elem: "f32" }),
        "vec4u" => Some(ZeroInitType::Vector { lanes: 4, elem: "u32" }),
        "vec4i" => Some(ZeroInitType::Vector { lanes: 4, elem: "i32" }),
        "vec2" | "vec3" | "vec4" => {
            let lanes = match ty {
                "vec2" => 2,
                "vec3" => 3,
                _ => 4,
            };
            while *p < len && bytes[*p].is_ascii_whitespace() {
                *p += 1;
            }
            if *p >= len || bytes[*p] != b'<' {
                return None;
            }
            *p += 1;
            while *p < len && bytes[*p].is_ascii_whitespace() {
                *p += 1;
            }
            let elem_start = *p;
            while *p < len && (bytes[*p].is_ascii_alphanumeric() || bytes[*p] == b'_') {
                *p += 1;
            }
            let elem = match &wgsl[elem_start..*p] {
                "f32" => "f32",
                "u32" => "u32",
                "i32" => "i32",
                "bool" => "bool",
                _ => return None,
            };
            while *p < len && bytes[*p].is_ascii_whitespace() {
                *p += 1;
            }
            if *p >= len || bytes[*p] != b'>' {
                return None;
            }
            *p += 1;
            Some(ZeroInitType::Vector { lanes, elem })
        }
        _ => None,
    }
}

/// Consume a single exact positive-zero scalar literal (or `false` for `bool`) at `*p`.
fn consume_positive_zero_scalar(wgsl: &str, p: &mut usize, ty: &str) -> bool {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    if *p >= len {
        return false;
    }
    if ty == "bool" {
        let val_start = *p;
        while *p < len && (bytes[*p].is_ascii_alphanumeric() || bytes[*p] == b'_') {
            *p += 1;
        }
        &wgsl[val_start..*p] == "false"
    } else {
        if !bytes[*p].is_ascii_digit() {
            return false;
        }
        let val_start = *p;
        consume_numeric_literal(bytes, p);
        is_positive_zero_numeric_literal(&wgsl[val_start..*p], ty)
    }
}

/// Consume an exact vector zero constructor matching `(lanes, elem)` at `*p`:
/// `vecN<T>()`, `vecN<T>(0)`, `vecN<T>(0, ..., 0)`, `vecNT(...)`, or `vecN(...)`.
fn consume_vector_zero_ctor(wgsl: &str, p: &mut usize, lanes: u8, elem: &str) -> bool {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let skip_ws = |idx: &mut usize| {
        while *idx < len && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };

    let ctor_start = *p;
    while *p < len && (bytes[*p].is_ascii_alphanumeric() || bytes[*p] == b'_') {
        *p += 1;
    }
    let ctor = &wgsl[ctor_start..*p];
    let expected_bare = match lanes {
        2 => "vec2",
        3 => "vec3",
        _ => "vec4",
    };
    let expected_short = match (lanes, elem) {
        (2, "f32") => Some("vec2f"),
        (2, "u32") => Some("vec2u"),
        (2, "i32") => Some("vec2i"),
        (3, "f32") => Some("vec3f"),
        (3, "u32") => Some("vec3u"),
        (3, "i32") => Some("vec3i"),
        (4, "f32") => Some("vec4f"),
        (4, "u32") => Some("vec4u"),
        (4, "i32") => Some("vec4i"),
        _ => None,
    };

    if Some(ctor) == expected_short {
        // Matched shorthand constructor e.g. `vec4f`.
    } else if ctor == expected_bare {
        skip_ws(p);
        // Optional explicit `<elem>` template argument.
        if *p < len && bytes[*p] == b'<' {
            *p += 1;
            skip_ws(p);
            let e_start = *p;
            while *p < len && (bytes[*p].is_ascii_alphanumeric() || bytes[*p] == b'_') {
                *p += 1;
            }
            if &wgsl[e_start..*p] != elem {
                return false;
            }
            skip_ws(p);
            if *p >= len || bytes[*p] != b'>' {
                return false;
            }
            *p += 1;
        }
    } else {
        return false;
    }

    skip_ws(p);
    if *p >= len || bytes[*p] != b'(' {
        return false;
    }
    *p += 1;
    skip_ws(p);

    // Empty zero-value constructor `vec4<f32>()`.
    if *p < len && bytes[*p] == b')' {
        *p += 1;
        return true;
    }

    // Either 1 splat zero literal or `lanes` individual zero literals (optional trailing comma).
    let mut count = 0u8;
    loop {
        if !consume_positive_zero_scalar(wgsl, p, elem) {
            return false;
        }
        count = count.saturating_add(1);
        if count > lanes {
            return false;
        }
        skip_ws(p);
        if *p >= len {
            return false;
        }
        if bytes[*p] == b',' {
            *p += 1;
            skip_ws(p);
            if *p < len && bytes[*p] == b')' {
                *p += 1;
                break;
            }
        } else if bytes[*p] == b')' {
            *p += 1;
            break;
        } else {
            return false;
        }
    }

    count == 1 || count == lanes
}

/// Try to match a typed function-scope `var [<function>] <ident>: <scalar|vec> = <zero>;`
/// starting right after the `var` keyword at `after_var`.
///
/// Returns `Some((type_end, after_semicolon))` when the initializer is provably redundant under
/// WGSL §7.2 (no comments dropped, explicit scalar or vector type present, exact non-negative zero
/// / `false` / zero vector constructor initializer followed immediately by `;`).
fn match_redundant_fn_var_zero_init(wgsl: &str, after_var: usize) -> Option<(usize, usize)> {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let mut p = after_var;
    let skip_ws = |idx: &mut usize| {
        while *idx < len && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };

    skip_ws(&mut p);
    // Optional `<function>` address-space template; reject any other address space.
    if p < len && bytes[p] == b'<' {
        p += 1;
        skip_ws(&mut p);
        let sp_start = p;
        while p < len && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'_') {
            p += 1;
        }
        if &wgsl[sp_start..p] != "function" {
            return None;
        }
        skip_ws(&mut p);
        if p >= len || bytes[p] != b'>' {
            return None;
        }
        p += 1;
        skip_ws(&mut p);
    }

    // Variable identifier.
    if p >= len || !(bytes[p].is_ascii_alphabetic() || bytes[p] == b'_') {
        return None;
    }
    p += 1;
    while p < len && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'_') {
        p += 1;
    }

    // Explicit type annotation `:` is MANDATORY (untyped `var x = 0u;` cannot drop initializer).
    skip_ws(&mut p);
    if p >= len || bytes[p] != b':' {
        return None;
    }
    p += 1;
    skip_ws(&mut p);

    // Explicit scalar or vector type.
    let zero_ty = parse_zero_init_type(wgsl, &mut p)?;
    let type_end = p;

    // Single `=` (not `==`).
    skip_ws(&mut p);
    if p >= len || bytes[p] != b'=' || (p + 1 < len && bytes[p + 1] == b'=') {
        return None;
    }
    p += 1;
    skip_ws(&mut p);

    // Exact zero / `false` / zero vector constructor initializer (no unary `-`, no expressions).
    match zero_ty {
        ZeroInitType::Scalar(ty) => {
            if !consume_positive_zero_scalar(wgsl, &mut p, ty) {
                return None;
            }
        }
        ZeroInitType::Vector { lanes, elem } => {
            if !consume_vector_zero_ctor(wgsl, &mut p, lanes, elem) {
                return None;
            }
        }
    }

    // Must terminate immediately with `;`.
    skip_ws(&mut p);
    if p >= len || bytes[p] != b';' {
        return None;
    }
    Some((type_end, p + 1))
}

/// Strip redundant zero initializers (`= 0u;`, `= 0i;`, `= 0f;`, `= 0.0;`, `= false;`) on
/// explicitly typed function-scope `var` declarations while preserving all comments, `const`,
/// `let`, `override`, untyped `var`, `-0.0`, `for(...)` headers, and module-scope declarations.
pub fn strip_redundant_wgsl_zero_inits(wgsl: &str) -> String {
    if !wgsl.contains("var") || !wgsl.contains('=') {
        return wgsl.to_string();
    }

    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut pending_struct = false;
    let mut struct_brace_depth: Option<usize> = None;
    let mut prev_non_ws: u8 = 0;

    while i < len {
        let b = bytes[i];
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&wgsl[start..i]);
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            let mut depth = 1usize;
            i += 2;
            while i < len && depth > 0 {
                if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push_str(&wgsl[start..i]);
            continue;
        }
        if b.is_ascii_whitespace() {
            out.push(b as char);
            i += 1;
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            consume_numeric_literal(bytes, &mut i);
            out.push_str(&wgsl[start..i]);
            prev_non_ws = b'0';
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &wgsl[start..i];
            if brace_depth == 0 && ident == "struct" {
                pending_struct = true;
            }
            if ident == "var"
                && brace_depth >= 1
                && struct_brace_depth.is_none()
                && paren_depth == 0
                && bracket_depth == 0
                && matches!(prev_non_ws, 0 | b';' | b'{' | b'}')
                && let Some((type_end, after_semi)) = match_redundant_fn_var_zero_init(wgsl, i)
            {
                out.push_str(&wgsl[start..type_end]);
                out.push(';');
                i = after_semi;
                prev_non_ws = b';';
                continue;
            }
            out.push_str(ident);
            prev_non_ws = b'a';
            continue;
        }

        match b {
            b'{' => {
                brace_depth += 1;
                if pending_struct && struct_brace_depth.is_none() {
                    struct_brace_depth = Some(brace_depth);
                    pending_struct = false;
                }
            }
            b'}' => {
                if struct_brace_depth == Some(brace_depth) {
                    struct_brace_depth = None;
                }
                brace_depth = brace_depth.saturating_sub(1);
            }
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b';' if brace_depth == 0 => pending_struct = false,
            _ => {}
        }
        let ch = wgsl[i..].chars().next().unwrap();
        out.push(ch);
        prev_non_ws = b;
        i += ch.len_utf8();
    }

    out
}

/// Lexer-aware, comment-preserving, collision-free WGSL compaction:
/// 1. Strips redundant zero initializers on typed function-scope `var` declarations.
/// 2. Renames Naga's `_e<digits>` anonymous temporaries and verbose translator-generated
///    function-scope internal locals (`v_128_`, `s_64_`, `ds_app_base_12`, ...) into shorter
///    valid WGSL identifiers (`_a`..`_Z`, `_a0`..`_ZZ`, ...).
///
/// Guarantees:
/// * Preserves all `//` and nested `/* ... */` comments verbatim.
/// * Preserves all numeric literals (including `1e5f`, `0xe0`, `-0.0`) and member accesses (`.x`).
/// * Never renames entry points, `@group`/`@binding` globals, struct names/fields, function
///   parameters, builtins, or module-scope symbols.
/// * Never collides with any existing identifier or keyword.
/// * Never lengthens any identifier (always `result.len() <= wgsl.len()`).
/// * 100% deterministic and idempotent across runs.
pub fn compact_wgsl_temp_names(wgsl: &str) -> String {
    let stripped = strip_redundant_wgsl_zero_inits(wgsl);
    let wgsl = stripped.as_str();

    let bytes = wgsl.as_bytes();
    let len = bytes.len();

    // Pass 1: collect all existing identifiers, forbidden (module-scope, struct-field, parameter,
    // member-access, non-temp declaration) exclusions, declared internal function-scope locals,
    // and frequency counts for compactable `_e<digits>` and verbose internal local tokens.
    let mut existing_idents: HashSet<&str> = HashSet::new();
    let mut forbidden_idents: HashSet<&str> = HashSet::new();
    let mut declared_internal_locals: HashSet<&str> = HashSet::new();
    let mut temp_counts: HashMap<&str, usize> = HashMap::new();
    let mut local_counts: HashMap<&str, usize> = HashMap::new();
    let mut i = 0usize;
    let mut prev_non_ws: u8 = 0;
    let mut prev_ident: &str = "";
    let mut brace_depth = 0usize;
    let mut pending_struct = false;
    let mut struct_brace_depth: Option<usize> = None;
    // Tracks `var` or `var<function>` or `let` expecting the declared local identifier next.
    let mut expecting_fn_local_decl = false;
    let mut in_var_template_after_var = false;

    while i < len {
        let b = bytes[i];
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < len && depth > 0 {
                if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() {
            consume_numeric_literal(bytes, &mut i);
            prev_non_ws = b'0';
            prev_ident = "";
            expecting_fn_local_decl = false;
            in_var_template_after_var = false;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &wgsl[start..i];
            let in_fn_body = brace_depth >= 1 && struct_brace_depth.is_none();

            if brace_depth == 0 && ident == "struct" {
                pending_struct = true;
            }

            // Inside `var<function>` template: keep waiting for `>` before the variable name.
            if in_var_template_after_var {
                existing_idents.insert(ident);
                if ident != "function" {
                    expecting_fn_local_decl = false;
                    in_var_template_after_var = false;
                }
                prev_non_ws = b'a';
                prev_ident = ident;
                continue;
            }

            let is_decl_site = expecting_fn_local_decl;
            expecting_fn_local_decl = false;

            if in_fn_body && matches!(ident, "var" | "let") && prev_non_ws != b'.' {
                existing_idents.insert(ident);
                expecting_fn_local_decl = true;
                prev_non_ws = b'a';
                prev_ident = ident;
                continue;
            }

            if !in_fn_body {
                // Module scope (including entry points, @group/@binding globals, function
                // parameters, type aliases, const/override) and struct bodies are strictly off-limits.
                forbidden_idents.insert(ident);
                existing_idents.insert(ident);
            } else if is_naga_temp_ident(ident) {
                let mut peek = i;
                while peek < len && bytes[peek].is_ascii_whitespace() {
                    peek += 1;
                }
                let followed_by_colon = peek < len && bytes[peek] == b':';
                let is_non_temp_decl = matches!(
                    prev_ident,
                    "var" | "fn" | "struct" | "alias" | "const" | "override"
                );
                if prev_non_ws == b'.' || followed_by_colon || is_non_temp_decl {
                    forbidden_idents.insert(ident);
                    existing_idents.insert(ident);
                } else {
                    *temp_counts.entry(ident).or_insert(0) += 1;
                }
            } else if is_verbose_internal_local(ident) {
                let is_forbidden_decl = matches!(
                    prev_ident,
                    "fn" | "struct" | "alias" | "const" | "override"
                );
                if prev_non_ws == b'.' || is_forbidden_decl {
                    forbidden_idents.insert(ident);
                    existing_idents.insert(ident);
                } else {
                    if is_decl_site {
                        declared_internal_locals.insert(ident);
                    }
                    *local_counts.entry(ident).or_insert(0) += 1;
                }
            } else {
                existing_idents.insert(ident);
            }
            prev_non_ws = b'a';
            prev_ident = ident;
            continue;
        }

        match b {
            b'{' => {
                brace_depth += 1;
                if pending_struct && struct_brace_depth.is_none() {
                    struct_brace_depth = Some(brace_depth);
                    pending_struct = false;
                }
                expecting_fn_local_decl = false;
                in_var_template_after_var = false;
            }
            b'}' => {
                if struct_brace_depth == Some(brace_depth) {
                    struct_brace_depth = None;
                }
                brace_depth = brace_depth.saturating_sub(1);
                expecting_fn_local_decl = false;
                in_var_template_after_var = false;
            }
            b'<' if expecting_fn_local_decl && prev_ident == "var" => {
                in_var_template_after_var = true;
            }
            b'>' if in_var_template_after_var => {
                in_var_template_after_var = false;
            }
            b';' if brace_depth == 0 => {
                pending_struct = false;
                expecting_fn_local_decl = false;
                in_var_template_after_var = false;
            }
            _ => {
                expecting_fn_local_decl = false;
                in_var_template_after_var = false;
            }
        }
        prev_non_ws = b;
        prev_ident = "";
        i += 1;
    }

    for forb in &forbidden_idents {
        temp_counts.remove(forb);
        local_counts.remove(forb);
    }
    // Only compact verbose internal locals that were explicitly declared as function-scope
    // `var` / `let` locals; preserve any undeclared reference as an existing identifier.
    local_counts.retain(|ident, _| {
        if declared_internal_locals.contains(ident) {
            true
        } else {
            existing_idents.insert(ident);
            false
        }
    });

    if temp_counts.is_empty() && local_counts.is_empty() {
        return stripped;
    }

    // Sort all eligible identifiers deterministically by descending frequency, then numeric temp
    // index (for `_e<digits>`), then lexicographic name.
    let mut ranked: Vec<(&str, usize, u64)> =
        Vec::with_capacity(temp_counts.len() + local_counts.len());
    for (ident, count) in temp_counts {
        let num = ident[2..].parse::<u64>().unwrap_or(u64::MAX);
        ranked.push((ident, count, num));
    }
    for (ident, count) in local_counts {
        ranked.push((ident, count, u64::MAX));
    }
    ranked.sort_unstable_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(b.0))
    });

    let mut ident_gen = ShortIdentGen::new();
    let mut rename_map: HashMap<&str, String> = HashMap::with_capacity(ranked.len());

    for (orig, _, _) in ranked {
        // Avoid consuming short candidate names when the next available identifier cannot
        // strictly shrink `orig`.
        if ident_gen.current_len() >= orig.len() {
            continue;
        }
        // Find the next valid short identifier that neither collides with any existing identifier
        // nor matches any compactable pattern (preserving strict bijection & idempotency even if
        // some identifier keeps its original name when no strictly shorter name remains).
        let cand = loop {
            let c = ident_gen.next_ident();
            if !existing_idents.contains(c.as_str())
                && !is_naga_temp_ident(&c)
                && !is_verbose_internal_local(&c)
            {
                break c;
            }
        };
        if cand.len() < orig.len() {
            rename_map.insert(orig, cand);
        }
    }

    if rename_map.is_empty() {
        return stripped;
    }

    // Pass 2: rewrite eligible non-member tokens strictly inside function bodies while copying
    // module-scope declarations, struct definitions, comments, and literals verbatim.
    let mut out = String::with_capacity(wgsl.len());
    let mut i = 0usize;
    let mut prev_non_ws: u8 = 0;
    let mut brace_depth = 0usize;
    let mut pending_struct = false;
    let mut struct_brace_depth: Option<usize> = None;

    while i < len {
        let b = bytes[i];
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&wgsl[start..i]);
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            let mut depth = 1usize;
            i += 2;
            while i < len && depth > 0 {
                if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push_str(&wgsl[start..i]);
            continue;
        }
        if b.is_ascii_whitespace() {
            out.push(b as char);
            i += 1;
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            consume_numeric_literal(bytes, &mut i);
            out.push_str(&wgsl[start..i]);
            prev_non_ws = b'0';
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &wgsl[start..i];
            if brace_depth == 0 && ident == "struct" {
                pending_struct = true;
            }
            let in_fn_body = brace_depth >= 1 && struct_brace_depth.is_none();
            if in_fn_body
                && prev_non_ws != b'.'
                && let Some(short) = rename_map.get(ident)
            {
                out.push_str(short);
            } else {
                out.push_str(ident);
            }
            prev_non_ws = b'a';
            continue;
        }
        match b {
            b'{' => {
                brace_depth += 1;
                if pending_struct && struct_brace_depth.is_none() {
                    struct_brace_depth = Some(brace_depth);
                    pending_struct = false;
                }
            }
            b'}' => {
                if struct_brace_depth == Some(brace_depth) {
                    struct_brace_depth = None;
                }
                brace_depth = brace_depth.saturating_sub(1);
            }
            b';' if brace_depth == 0 => pending_struct = false,
            _ => {}
        }
        let ch = wgsl[i..].chars().next().unwrap();
        out.push(ch);
        prev_non_ws = b;
        i += ch.len_utf8();
    }

    out
}

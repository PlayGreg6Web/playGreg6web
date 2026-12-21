#![forbid(unsafe_code)]

//! Lossless pack-mode WGSL minifier (`minify_wgsl_for_pack`).
//!
//! Designed for compiled shader packs where smaller WGSL cuts disk/fetch/decompression bytes and
//! Dawn/Tint parse & line-table overhead while preserving 100% bit-exact semantics and Naga/Tint
//! validity.
//!
//! ### Critical Module-Scope Preservation Invariant
//! Everything outside function bodies (`enable`, `diagnostic`, `requires`, `const_assert`,
//! `@group`/`@binding` declarations, `var<workgroup>`, `var<private>`, `struct ... { ... }`,
//! `const`, `override`, `alias`, function attributes/signatures, and `//` / `/* ... */` header
//! comments) is preserved **100% verbatim** so downstream JS/C++/Python parsers
//! (`wgsl_binding_parser.js`, `pipeline_wgsl_compat.js`, `dual_source_blend_compat.js`,
//! `wgsl_pack_meta.js`) see the exact unmodified module declarations.
//!
//! ### Transformations Strictly Inside Function Bodies (`{ ... }`)
//! 0. Redundant scalar & vector zero-initializer stripping (WGSL §7.2).
//! 1. WGSL vector type shorthands (`vec[234]<f32|u32|i32>` -> `vec[234][fui]`, including nested
//!    template closings such as `bitcast<vec4<f32>>(x)` -> `bitcast<vec4f>(x)`).
//! 2. Balanced redundant outer parenthesis stripping (`=(...);`, `return(...);`, `[(...)]`,
//!    `((...))` including `if((...)){` -> `if(...){`, and call/constructor argument parens)
//!    without ever altering operator precedence or stripping `if (cond)`'s required parens.
//! 3. Per-function local `var`/`let` identifier compaction into shortest valid non-colliding WGSL
//!    identifiers (`a..Z`, then `a0..ZZ`, ...), skipping all WGSL keywords, reserved words,
//!    predeclared types/builtins, module-scope/parameter names, and member/swizzle names after `.`.
//! 4. Lexer-safe intra-line operator/punctuator whitespace removal (never merging `- -` into `--`,
//!    `+ +` into `++`, `< <` into `<<`, `> >` into `>>`, `/ /` into `//`, `/ *` into `/*`, etc.,
//!    never splitting float exponents like `1.5e-5f` or hex literals like `0x1.8p-2f`, and
//!    preserving all comments verbatim).
//! 5. Bounded line joining (breaking after `;` or `}` once the current line reaches 2,048 bytes).

use std::collections::{HashMap, HashSet};

use super::wgsl_compact::strip_redundant_wgsl_zero_inits;

const MAX_MINIFIED_LINE_BYTES: usize = 2048;
const MAX_PAREN_STRIP_PASSES: usize = 8;

const FIRST_ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
const REST_ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokKind {
    Ident,
    Number,
    LineComment,
    BlockComment,
    Punct,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    text: String,
}

impl Token {
    #[inline]
    fn is_punct(&self, s: &str) -> bool {
        self.kind == TokKind::Punct && self.text == s
    }

    #[inline]
    fn is_ident(&self, s: &str) -> bool {
        self.kind == TokKind::Ident && self.text == s
    }

    #[inline]
    fn is_comment(&self) -> bool {
        matches!(self.kind, TokKind::LineComment | TokKind::BlockComment)
    }
}

/// Deterministic generator of shortest non-underscore WGSL identifiers:
/// 1-char `[a-zA-Z]` (52), 2-char `[a-zA-Z][0-9a-zA-Z]` (3,224), 3-char ..., etc.
struct CompactIdentGen {
    len: usize,
    digits: Vec<usize>,
}

impl CompactIdentGen {
    fn new() -> Self {
        Self {
            len: 1,
            digits: vec![0],
        }
    }

    #[inline]
    fn current_len(&self) -> usize {
        self.len
    }

    fn next_ident(&mut self) -> String {
        let mut s = String::with_capacity(self.len);
        s.push(FIRST_ALPHABET[self.digits[0]] as char);
        for &d in &self.digits[1..] {
            s.push(REST_ALPHABET[d] as char);
        }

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
            self.len += 1;
            self.digits = vec![0; self.len];
        }
        s
    }
}

/// Returns `true` iff `s` is a WGSL keyword (§15.2), WGSL reserved word (§15.3), or short/common
/// predeclared type, address space, access mode, or builtin name that must never be shadowed or
/// emitted as a generated local identifier.
fn is_wgsl_keyword_reserved_or_builtin(s: &str) -> bool {
    matches!(
        s,
        // WGSL §15.2 Keywords
        "alias"
            | "break"
            | "case"
            | "const"
            | "const_assert"
            | "continue"
            | "continuing"
            | "default"
            | "diagnostic"
            | "discard"
            | "else"
            | "enable"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "let"
            | "loop"
            | "override"
            | "requires"
            | "return"
            | "struct"
            | "switch"
            | "true"
            | "var"
            | "while"
            // WGSL §15.3 Reserved words (includes 2-char `as`, `do`, `of`!)
            | "NULL"
            | "Self"
            | "abstract"
            | "active"
            | "alignas"
            | "alignof"
            | "as"
            | "asm"
            | "asm_fragment"
            | "async"
            | "attribute"
            | "auto"
            | "await"
            | "become"
            | "cast"
            | "catch"
            | "class"
            | "co_await"
            | "co_return"
            | "co_yield"
            | "coherent"
            | "column_major"
            | "common"
            | "compile"
            | "compile_fragment"
            | "concept"
            | "const_cast"
            | "consteval"
            | "constexpr"
            | "constinit"
            | "crate"
            | "debugger"
            | "decltype"
            | "delete"
            | "demote"
            | "demote_to_helper"
            | "do"
            | "dynamic_cast"
            | "enum"
            | "explicit"
            | "export"
            | "extends"
            | "extern"
            | "external"
            | "fallthrough"
            | "filter"
            | "final"
            | "finally"
            | "friend"
            | "from"
            | "fxgroup"
            | "get"
            | "goto"
            | "groupshared"
            | "highp"
            | "impl"
            | "implements"
            | "import"
            | "inline"
            | "instanceof"
            | "interface"
            | "layout"
            | "lowp"
            | "macro"
            | "macro_rules"
            | "match"
            | "mediump"
            | "meta"
            | "mod"
            | "module"
            | "move"
            | "mut"
            | "mutable"
            | "namespace"
            | "new"
            | "nil"
            | "noexcept"
            | "noinline"
            | "nointerpolation"
            | "non_coherent"
            | "noncoherent"
            | "noperspective"
            | "null"
            | "nullptr"
            | "of"
            | "operator"
            | "package"
            | "packoffset"
            | "partition"
            | "pass"
            | "patch"
            | "pixelfragment"
            | "precise"
            | "precision"
            | "premerge"
            | "priv"
            | "protected"
            | "pub"
            | "public"
            | "readonly"
            | "ref"
            | "regardless"
            | "register"
            | "reinterpret_cast"
            | "require"
            | "resource"
            | "restrict"
            | "self"
            | "set"
            | "shared"
            | "sizeof"
            | "smooth"
            | "snorm"
            | "static"
            | "static_assert"
            | "static_cast"
            | "std"
            | "subroutine"
            | "super"
            | "target"
            | "template"
            | "this"
            | "thread_local"
            | "throw"
            | "trait"
            | "try"
            | "type"
            | "typedef"
            | "typeid"
            | "typename"
            | "typeof"
            | "union"
            | "unless"
            | "unorm"
            | "unsafe"
            | "unsized"
            | "use"
            | "using"
            | "varying"
            | "virtual"
            | "volatile"
            | "wgsl"
            | "where"
            | "with"
            | "writeonly"
            | "yield"
            // WGSL predeclared types, address spaces, access modes & common builtins
            | "bool"
            | "f16"
            | "f32"
            | "i32"
            | "u32"
            | "vec2"
            | "vec3"
            | "vec4"
            | "vec2f"
            | "vec2h"
            | "vec2i"
            | "vec2u"
            | "vec3f"
            | "vec3h"
            | "vec3i"
            | "vec3u"
            | "vec4f"
            | "vec4h"
            | "vec4i"
            | "vec4u"
            | "mat2x2"
            | "mat2x3"
            | "mat2x4"
            | "mat3x2"
            | "mat3x3"
            | "mat3x4"
            | "mat4x2"
            | "mat4x3"
            | "mat4x4"
            | "mat2x2f"
            | "mat2x3f"
            | "mat2x4f"
            | "mat3x2f"
            | "mat3x3f"
            | "mat3x4f"
            | "mat4x2f"
            | "mat4x3f"
            | "mat4x4f"
            | "mat2x2h"
            | "mat2x3h"
            | "mat2x4h"
            | "mat3x2h"
            | "mat3x3h"
            | "mat3x4h"
            | "mat4x2h"
            | "mat4x3h"
            | "mat4x4h"
            | "array"
            | "atomic"
            | "ptr"
            | "sampler"
            | "sampler_comparison"
            | "function"
            | "private"
            | "workgroup"
            | "uniform"
            | "storage"
            | "read"
            | "write"
            | "read_write"
            | "abs"
            | "acos"
            | "acosh"
            | "all"
            | "any"
            | "asin"
            | "asinh"
            | "atan"
            | "atan2"
            | "atanh"
            | "bitcast"
            | "ceil"
            | "clamp"
            | "cos"
            | "cosh"
            | "cross"
            | "degrees"
            | "determinant"
            | "distance"
            | "dot"
            | "dpdx"
            | "dpdxCoarse"
            | "dpdxFine"
            | "dpdy"
            | "dpdyCoarse"
            | "dpdyFine"
            | "exp"
            | "exp2"
            | "faceForward"
            | "floor"
            | "fma"
            | "fract"
            | "frexp"
            | "fwidth"
            | "fwidthCoarse"
            | "fwidthFine"
            | "inverseSqrt"
            | "ldexp"
            | "length"
            | "log"
            | "log2"
            | "max"
            | "min"
            | "mix"
            | "modf"
            | "normalize"
            | "pow"
            | "quantizeToF16"
            | "radians"
            | "reflect"
            | "refract"
            | "round"
            | "saturate"
            | "select"
            | "sign"
            | "sin"
            | "sinh"
            | "smoothstep"
            | "sqrt"
            | "step"
            | "tan"
            | "tanh"
            | "transpose"
            | "trunc"
    )
}

/// Returns `true` iff `s` spells a non-finite float token (`nan`, `inf`, `infinity`, optionally
/// suffixed `f`/`h`/`lf`) in any letter case. The post-emit structural check rejects such
/// identifiers, so a generated local name must never be one (`iNf`, `inF`, ... #3450).
pub(super) fn is_non_finite_float_token(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    let is_stem = |t: &str| matches!(t, "nan" | "inf" | "infinity");
    is_stem(&lower)
        || ["lf", "f", "h"]
            .iter()
            .any(|suffix| lower.strip_suffix(suffix).is_some_and(is_stem))
}

/// Advance `*i` past a WGSL numeric literal starting at `*i` (digit, or `.` followed by a digit).
fn consume_wgsl_number(bytes: &[u8], i: &mut usize) {
    let len = bytes.len();
    if bytes[*i] == b'.' {
        // Leading-dot floating-point literal (e.g. `.5`, `.25f`, `.5e-2f`).
        *i += 1;
        while *i < len && bytes[*i].is_ascii_digit() {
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
        if *i < len && matches!(bytes[*i], b'f' | b'h') {
            *i += 1;
        }
        return;
    }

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
        while *i < len && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i < len && bytes[*i] == b'.' {
            *i += 1;
            while *i < len && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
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

/// Skip a `//` line comment starting at `*i` (stops before `\n` or EOF).
fn consume_line_comment(bytes: &[u8], i: &mut usize) {
    let len = bytes.len();
    *i += 2;
    while *i < len && bytes[*i] != b'\n' && bytes[*i] != b'\r' {
        *i += 1;
    }
}

/// Skip a nested `/* ... */` block comment starting at `*i`.
fn consume_block_comment(bytes: &[u8], i: &mut usize) {
    let len = bytes.len();
    let mut depth = 1usize;
    *i += 2;
    while *i < len && depth > 0 {
        if bytes[*i] == b'/' && *i + 1 < len && bytes[*i + 1] == b'*' {
            depth += 1;
            *i += 2;
        } else if bytes[*i] == b'*' && *i + 1 < len && bytes[*i + 1] == b'/' {
            depth -= 1;
            *i += 2;
        } else {
            *i += 1;
        }
    }
}

#[inline]
fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Lex a function body slice (`{ ... }`) into WGSL tokens while preserving comments verbatim.
fn tokenize_fn_body(src: &str) -> Vec<Token> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut tokens = Vec::with_capacity(len / 3 + 8);
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            consume_line_comment(bytes, &mut i);
            tokens.push(Token {
                kind: TokKind::LineComment,
                text: src[start..i].to_string(),
            });
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            consume_block_comment(bytes, &mut i);
            tokens.push(Token {
                kind: TokKind::BlockComment,
                text: src[start..i].to_string(),
            });
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            consume_wgsl_number(bytes, &mut i);
            tokens.push(Token {
                kind: TokKind::Number,
                text: src[start..i].to_string(),
            });
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            tokens.push(Token {
                kind: TokKind::Ident,
                text: src[start..i].to_string(),
            });
            continue;
        }

        // 3-char punctuators (`<<=`, `>>=`).
        if i + 2 < len {
            let tri = &bytes[i..i + 3];
            if tri == b"<<=" || tri == b">>=" {
                tokens.push(Token {
                    kind: TokKind::Punct,
                    text: src[i..i + 3].to_string(),
                });
                i += 3;
                continue;
            }
        }
        // 2-char punctuators.
        if i + 1 < len {
            let pair = &bytes[i..i + 2];
            if matches!(
                pair,
                b"->"
                    | b"<<"
                    | b">>"
                    | b"<="
                    | b">="
                    | b"=="
                    | b"!="
                    | b"&&"
                    | b"||"
                    | b"++"
                    | b"--"
                    | b"+="
                    | b"-="
                    | b"*="
                    | b"/="
                    | b"%="
                    | b"&="
                    | b"|="
                    | b"^="
            ) {
                tokens.push(Token {
                    kind: TokKind::Punct,
                    text: src[i..i + 2].to_string(),
                });
                i += 2;
                continue;
            }
        }

        // Single character (UTF-8 safe).
        let ch = src[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        tokens.push(Token {
            kind: TokKind::Punct,
            text: src[i..i + ch_len].to_string(),
        });
        i += ch_len;
    }

    tokens
}

/// Segment WGSL into verbatim module-scope slices and function-body ranges (`{ ... }`),
/// while collecting every module-scope identifier (globals, structs/fields, consts, overrides,
/// aliases, function names, and function parameters).
#[derive(Debug, Clone, Copy)]
struct Segment {
    start: usize,
    end: usize,
    is_fn_body: bool,
}

fn segment_wgsl<'a>(wgsl: &'a str) -> (Vec<Segment>, HashSet<&'a str>) {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let mut segments: Vec<Segment> = Vec::new();
    let mut module_idents: HashSet<&'a str> = HashSet::new();

    let mut i = 0usize;
    let mut verbatim_start = 0usize;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut pending_struct = false;
    let mut pending_fn = false;
    let mut struct_brace_depth: Option<usize> = None;
    let mut fn_body_start: Option<usize> = None;
    let mut prev_non_ws: u8 = 0;

    while i < len {
        let b = bytes[i];
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            consume_line_comment(bytes, &mut i);
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            consume_block_comment(bytes, &mut i);
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            consume_wgsl_number(bytes, &mut i);
            prev_non_ws = b'0';
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            let ident = &wgsl[start..i];
            if fn_body_start.is_none() {
                module_idents.insert(ident);
                if brace_depth == 0 && paren_depth == 0 && prev_non_ws != b'.' {
                    if ident == "struct" {
                        pending_struct = true;
                        pending_fn = false;
                    } else if ident == "fn" {
                        pending_fn = true;
                        pending_struct = false;
                    }
                }
            }
            prev_non_ws = b'a';
            continue;
        }

        match b {
            b'(' => paren_depth += 1,
            b')' => paren_depth = paren_depth.saturating_sub(1),
            b'{' => {
                if brace_depth == 0 && pending_fn && !pending_struct {
                    if i > verbatim_start {
                        segments.push(Segment {
                            start: verbatim_start,
                            end: i,
                            is_fn_body: false,
                        });
                    }
                    fn_body_start = Some(i);
                    pending_fn = false;
                } else if brace_depth == 0 && pending_struct {
                    struct_brace_depth = Some(1);
                    pending_struct = false;
                }
                brace_depth += 1;
            }
            b'}' => {
                if struct_brace_depth == Some(brace_depth) {
                    struct_brace_depth = None;
                }
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0
                    && let Some(body_start) = fn_body_start.take()
                {
                    segments.push(Segment {
                        start: body_start,
                        end: i + 1,
                        is_fn_body: true,
                    });
                    verbatim_start = i + 1;
                }
            }
            b';' if brace_depth == 0 && paren_depth == 0 => {
                pending_struct = false;
                pending_fn = false;
            }
            _ => {}
        }

        let ch_len = wgsl[i..].chars().next().unwrap().len_utf8();
        prev_non_ws = b;
        i += ch_len;
    }

    // Flush trailing verbatim text (or unclosed brace fallback verbatim so we never drop bytes).
    let tail_start = fn_body_start.unwrap_or(verbatim_start);
    if tail_start < len {
        segments.push(Segment {
            start: tail_start,
            end: len,
            is_fn_body: false,
        });
    }

    (segments, module_idents)
}

/// Apply WGSL vector type shorthands (`vec[234]<f32|u32|i32>` -> `vec[234][fui]`) inside a
/// function body token stream, including nested template closings like `bitcast<vec4<f32>>(x)`.
fn apply_vector_shorthands(tokens: Vec<Token>, shadowed_vec_or_scalar: bool) -> Vec<Token> {
    if shadowed_vec_or_scalar || tokens.len() < 4 {
        return tokens;
    }
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    let n = tokens.len();

    while i < n {
        let preceded_by_dot = out.last().is_some_and(|t: &Token| t.is_punct("."));
        if !preceded_by_dot
            && i + 3 < n
            && tokens[i].kind == TokKind::Ident
            && tokens[i + 1].is_punct("<")
            && tokens[i + 2].kind == TokKind::Ident
            && (tokens[i + 3].is_punct(">") || tokens[i + 3].is_punct(">>"))
            && let Some(shorthand) = match (tokens[i].text.as_str(), tokens[i + 2].text.as_str()) {
                ("vec2", "f32") => Some("vec2f"),
                ("vec2", "u32") => Some("vec2u"),
                ("vec2", "i32") => Some("vec2i"),
                ("vec3", "f32") => Some("vec3f"),
                ("vec3", "u32") => Some("vec3u"),
                ("vec3", "i32") => Some("vec3i"),
                ("vec4", "f32") => Some("vec4f"),
                ("vec4", "u32") => Some("vec4u"),
                ("vec4", "i32") => Some("vec4i"),
                _ => None,
            }
        {
            out.push(Token {
                kind: TokKind::Ident,
                text: shorthand.to_string(),
            });
            if tokens[i + 3].is_punct(">>") {
                out.push(Token {
                    kind: TokKind::Punct,
                    text: ">".to_string(),
                });
            }
            i += 4;
            continue;
        }
        out.push(tokens[i].clone());
        i += 1;
    }

    out
}

#[inline]
fn is_assignment_punct(tok: &Token) -> bool {
    tok.kind == TokKind::Punct
        && matches!(
            tok.text.as_str(),
            "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
        )
}

#[inline]
fn is_call_like_open_paren(tokens: &[Token], open_idx: usize) -> bool {
    if open_idx == 0 {
        return false;
    }
    let prev = &tokens[open_idx - 1];
    if prev.is_punct(">") {
        // Template-parameterized call/constructor like `bitcast<u32>(...)` or `array<u32, 2u>(...)`.
        return true;
    }
    if prev.kind != TokKind::Ident {
        return false;
    }
    // Attribute arguments like `@diagnostic(...)` are never call expressions.
    if open_idx >= 2 && tokens[open_idx - 2].is_punct("@") {
        return false;
    }
    !matches!(
        prev.text.as_str(),
        "if" | "while" | "switch" | "for" | "return" | "case" | "diagnostic"
    )
}

/// Strip balanced redundant outer parentheses inside a function body token stream:
/// - `=(...);` (and compound assignment `op=(...);`)
/// - `return(...);`
/// - `[(...)]`
/// - `((...))` (including `if((...)){` -> `if(...){`, `while((...)){`, `switch((...)){`)
/// - Call/constructor argument parens `foo((a), (b))` -> `foo(a, b)`
///
/// Strictly preserves `if (cond)`'s parens, operator precedence, and all comments.
fn strip_redundant_parens(mut tokens: Vec<Token>) -> Vec<Token> {
    for _ in 0..MAX_PAREN_STRIP_PASSES {
        let n = tokens.len();
        if n < 4 {
            break;
        }

        let mut match_close: Vec<Option<usize>> = vec![None; n];
        let mut enclosing_open: Vec<Option<usize>> = vec![None; n];
        let mut stack: Vec<usize> = Vec::new();

        for idx in 0..n {
            if tokens[idx].is_punct("(") {
                enclosing_open[idx] = stack.last().copied();
                stack.push(idx);
            } else if tokens[idx].is_punct(")")
                && let Some(open_idx) = stack.pop()
            {
                match_close[open_idx] = Some(idx);
            }
        }

        let mut removed = vec![false; n];
        let mut changed = false;

        for open in 0..n {
            let Some(close) = match_close[open] else {
                continue;
            };
            // Never strip empty `()`.
            if close <= open + 1 {
                continue;
            }
            if removed[open] || removed[close] {
                continue;
            }
            // Never overlap with an already-removed adjacent paren in the same pass.
            if (open > 0 && removed[open - 1]) || (close + 1 < n && removed[close + 1]) {
                continue;
            }

            let can_strip = (open > 0
                && close + 1 < n
                && is_assignment_punct(&tokens[open - 1])
                && tokens[close + 1].is_punct(";"))
                || (open > 0
                    && close + 1 < n
                    && tokens[open - 1].is_ident("return")
                    && (open < 2 || !tokens[open - 2].is_punct("."))
                    && tokens[close + 1].is_punct(";"))
                || (open > 0
                    && close + 1 < n
                    && tokens[open - 1].is_punct("[")
                    && tokens[close + 1].is_punct("]"))
                || (open > 0
                    && close + 1 < n
                    && tokens[open - 1].is_punct("(")
                    && tokens[close + 1].is_punct(")")
                    && match_close[open - 1] == Some(close + 1))
                || enclosing_open[open].is_some_and(|c_open| {
                    is_call_like_open_paren(&tokens, c_open)
                        && !removed[c_open]
                        && match_close[c_open].is_some_and(|c_close| {
                            !removed[c_close]
                                && (open == c_open + 1 || tokens[open - 1].is_punct(","))
                                && (close + 1 == c_close || tokens[close + 1].is_punct(","))
                        })
                });

            if can_strip {
                removed[open] = true;
                removed[close] = true;
                changed = true;
            }
        }

        if !changed {
            break;
        }
        tokens = tokens
            .into_iter()
            .enumerate()
            .filter_map(|(idx, tok)| if removed[idx] { None } else { Some(tok) })
            .collect();
    }

    tokens
}

/// Collect declared function-local `var`/`let` identifiers inside a function body token stream.
fn collect_fn_declared_locals(tokens: &[Token]) -> HashSet<String> {
    let mut declared = HashSet::new();
    let n = tokens.len();
    let mut i = 0usize;

    while i < n {
        if tokens[i].kind == TokKind::Ident
            && matches!(tokens[i].text.as_str(), "var" | "let")
            && (i == 0 || !tokens[i - 1].is_punct("."))
        {
            let is_var = tokens[i].text == "var";
            let mut j = i + 1;
            while j < n && tokens[j].is_comment() {
                j += 1;
            }
            // Optional `var<function>` address-space template.
            if is_var && j < n && tokens[j].is_punct("<") {
                j += 1;
                while j < n && tokens[j].is_comment() {
                    j += 1;
                }
                if j >= n || !tokens[j].is_ident("function") {
                    i += 1;
                    continue;
                }
                j += 1;
                while j < n && tokens[j].is_comment() {
                    j += 1;
                }
                if j >= n || !tokens[j].is_punct(">") {
                    i += 1;
                    continue;
                }
                j += 1;
                while j < n && tokens[j].is_comment() {
                    j += 1;
                }
            }
            if j < n && tokens[j].kind == TokKind::Ident && tokens[j].text != "_" {
                declared.insert(tokens[j].text.clone());
            }
        }
        i += 1;
    }

    declared
}

/// Compact eligible function-local `var`/`let` identifiers in a function body token stream into
/// shortest valid non-colliding WGSL identifiers (`a..Z`, `a0..ZZ`, ...).
/// `true` iff the generated local name `c` may be used: it collides with no module-scope or body
/// identifier and is neither a WGSL keyword/reserved word/builtin nor a non-finite float token.
pub(super) fn is_free_generated_ident(
    c: &str,
    module_idents: &HashSet<&str>,
    body_non_dot_idents: &HashSet<String>,
) -> bool {
    !module_idents.contains(c)
        && !body_non_dot_idents.contains(c)
        && !is_wgsl_keyword_reserved_or_builtin(c)
        && !is_non_finite_float_token(c)
}

fn compact_fn_local_idents(
    tokens: &mut [Token],
    declared_locals: &HashSet<String>,
    module_idents: &HashSet<&str>,
) {
    if declared_locals.is_empty() {
        return;
    }

    let mut dot_member_idents: HashSet<String> = HashSet::new();
    let mut body_non_dot_idents: HashSet<String> = HashSet::new();
    let mut counts: HashMap<String, usize> = HashMap::new();

    for (idx, tok) in tokens.iter().enumerate() {
        if tok.kind != TokKind::Ident {
            continue;
        }
        let after_dot = idx > 0 && tokens[idx - 1].is_punct(".");
        if after_dot {
            dot_member_idents.insert(tok.text.clone());
        } else {
            body_non_dot_idents.insert(tok.text.clone());
            if declared_locals.contains(&tok.text) {
                *counts.entry(tok.text.clone()).or_insert(0) += 1;
            }
        }
    }

    // Filter to strictly safe rename sources:
    // - declared as a function-local `var`/`let`
    // - len > 1 (1-char names cannot shrink)
    // - never matches any module-scope/global/param/struct/field identifier
    // - never appears after `.` (member/swizzle)
    // - never a WGSL keyword, reserved word, predeclared type, or builtin
    let mut ranked: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(name, _)| {
            name.len() > 1
                && name != "_"
                && !module_idents.contains(name.as_str())
                && !dot_member_idents.contains(name)
                && !is_wgsl_keyword_reserved_or_builtin(name)
        })
        .collect();

    if ranked.is_empty() {
        return;
    }

    // Deterministic frequency ranking: most-used locals get the shortest 1-char names first.
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut ident_gen = CompactIdentGen::new();
    let mut rename_map: HashMap<String, String> = HashMap::with_capacity(ranked.len());

    for (orig, _) in ranked {
        if ident_gen.current_len() >= orig.len() {
            continue;
        }
        let cand = loop {
            let c = ident_gen.next_ident();
            if is_free_generated_ident(&c, module_idents, &body_non_dot_idents) {
                break c;
            }
        };
        if cand.len() < orig.len() {
            rename_map.insert(orig, cand);
        }
    }

    if rename_map.is_empty() {
        return;
    }

    for idx in 0..tokens.len() {
        if tokens[idx].kind == TokKind::Ident {
            let after_dot = idx > 0 && tokens[idx - 1].is_punct(".");
            if !after_dot
                && let Some(short) = rename_map.get(&tokens[idx].text)
            {
                tokens[idx].text.clone_from(short);
            }
        }
    }
}

/// Returns `true` iff two adjacent WGSL tokens require a single separating space to avoid
/// merging into a different token (e.g. `Ident + Ident`, `- -` -> `--`, `+ +` -> `++`,
/// `< <` -> `<<`, `> >` -> `>>`, `/ /` -> `//`, `/ *` -> `/*`, `* /` -> `*/`, `& &` -> `&&`).
fn needs_space_between(prev: &Token, next: &Token) -> bool {
    match (prev.kind, next.kind) {
        (TokKind::Ident | TokKind::Number, TokKind::Ident | TokKind::Number) => true,
        (TokKind::Number, TokKind::Punct) => next.text.starts_with('.'),
        (TokKind::Punct, TokKind::Number) => prev.text.ends_with('.'),
        (TokKind::Punct, TokKind::LineComment | TokKind::BlockComment) => {
            prev.text.ends_with('/') || prev.text.ends_with('*')
        }
        (TokKind::Punct, TokKind::Punct) => {
            let Some(&p_last) = prev.text.as_bytes().last() else {
                return false;
            };
            let Some(&n_first) = next.text.as_bytes().first() else {
                return false;
            };
            matches!(
                (p_last, n_first),
                (b'+', b'+' | b'=')
                    | (b'-', b'-' | b'=' | b'>')
                    | (b'*', b'=' | b'/')
                    | (b'/', b'/' | b'*' | b'=')
                    | (b'%', b'=')
                    | (b'&', b'&' | b'=')
                    | (b'|', b'|' | b'=')
                    | (b'^', b'=')
                    | (b'!', b'=')
                    | (b'=', b'=')
                    | (b'<', b'<' | b'=')
                    | (b'>', b'>' | b'=')
            )
        }
        _ => false,
    }
}

/// Emit a minified function body token stream into `out` with lexer-safe intra-line whitespace
/// removal and bounded line joining (breaks after `;` or `}` once the line reaches
/// `MAX_MINIFIED_LINE_BYTES`).
fn emit_minified_fn_body(tokens: &[Token], out: &mut String) {
    if tokens.is_empty() {
        return;
    }

    let mut line_bytes = out.rsplit('\n').next().map_or(0, str::len);
    let mut prev: Option<&Token> = None;

    for tok in tokens {
        if let Some(p) = prev {
            if p.kind == TokKind::LineComment {
                out.push('\n');
                line_bytes = 0;
            } else if line_bytes >= MAX_MINIFIED_LINE_BYTES
                && (p.is_punct(";") || p.is_punct("}"))
            {
                out.push('\n');
                line_bytes = 0;
            } else if needs_space_between(p, tok) {
                out.push(' ');
                line_bytes += 1;
            }
        }

        out.push_str(&tok.text);
        if tok.kind == TokKind::BlockComment && tok.text.contains('\n') {
            line_bytes = tok.text.rsplit('\n').next().map_or(0, str::len);
        } else {
            line_bytes += tok.text.len();
        }
        prev = Some(tok);
    }
}

/// Minify WGSL losslessly for compiled shader packs while preserving all module-scope
/// declarations, attributes, signatures, and header comments 100% verbatim.
///
/// Guarantees:
/// * Preserves `enable`, `diagnostic`, `@group`/`@binding var<...>`, `struct`, `const`, `override`,
///   `alias`, `fn` signatures & attributes, and `//` / `/* ... */` comments verbatim.
/// * Preserves float exponents (`1.5e-5f`), hex literals (`0x1fu`, `0x1.8p-2f`), `-0.0`,
///   `> >` template closings, `a - -b`, `a / *p`, and `.member`/`.xyzw` accesses.
/// * 100% deterministic, idempotent (`minify(minify(x)) == minify(x)`), and Naga-valid.
pub fn minify_wgsl_for_pack(wgsl: &str) -> String {
    if wgsl.is_empty() {
        return String::new();
    }

    // Step 0: Strip redundant function-scope typed scalar & vector zero initializers (WGSL §7.2).
    // Leaves all module-scope declarations and comments byte-for-byte identical.
    let zero_stripped = strip_redundant_wgsl_zero_inits(wgsl);
    let src = zero_stripped.as_str();

    // Step 1: Segment module-scope verbatim regions vs function bodies (`{ ... }`).
    let (segments, module_idents) = segment_wgsl(src);

    let mut out = String::with_capacity(src.len());
    for seg in segments {
        let slice = &src[seg.start..seg.end];
        if !seg.is_fn_body {
            out.push_str(slice);
            continue;
        }

        // Step 2: Tokenize function body.
        let tokens = tokenize_fn_body(slice);

        // Step 3: Collect declared function-local `var`/`let` identifiers.
        let declared_locals = collect_fn_declared_locals(&tokens);
        let shadowed_vec_or_scalar = [
            "vec2", "vec3", "vec4", "f32", "u32", "i32", "vec2f", "vec2u", "vec2i", "vec3f",
            "vec3u", "vec3i", "vec4f", "vec4u", "vec4i",
        ]
        .iter()
        .any(|name| declared_locals.contains(*name));

        // Step 4: Vector type shorthands (`vec4<f32>` -> `vec4f`, etc.).
        let tokens = apply_vector_shorthands(tokens, shadowed_vec_or_scalar);

        // Step 5: Balanced redundant outer parenthesis stripping.
        let mut tokens = strip_redundant_parens(tokens);

        // Step 6: Per-function local `var`/`let` identifier compaction.
        compact_fn_local_idents(&mut tokens, &declared_locals, &module_idents);

        // Step 7: Emit with intra-line whitespace removal & bounded line joining.
        emit_minified_fn_body(&tokens, &mut out);
    }

    out
}

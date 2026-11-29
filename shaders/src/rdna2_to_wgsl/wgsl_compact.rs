//! Semantic-preserving post-Naga WGSL anonymous temporary identifier compaction.
//!
//! Naga's WGSL backend names every unnamed baked expression `_e{arena_index}` using the raw
//! expression arena handle index (e.g. `_e128450`, 8 bytes per occurrence). On large RDNA2
//! compute shaders with tens of thousands of expressions, `_e<digits>` tokens alone account for
//! ~30-35% of the emitted WGSL byte size and push many compute shaders past Chrome/Tint's 256 KiB
//! compile cap.
//!
//! [`compact_wgsl_temp_names`] performs a lexer-aware, comment-preserving, dot-member-safe,
//! collision-free bijective renaming of Naga's `_e<digits>` anonymous temporary identifiers to the
//! shortest valid non-colliding WGSL identifiers (`_a`..`_Z`, `_a0`..`_ZZ`, `_a00`..`_ZZZ`, ...),
//! sorted by descending usage frequency (deterministic tie-breaking by numeric index) and strictly
//! never lengthening any identifier.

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

/// Lexer-aware, comment-preserving, collision-free renaming of Naga's `_e<digits>` anonymous
/// temporary identifiers into shorter valid WGSL identifiers (`_a`..`_Z`, `_a0`..`_ZZ`, ...).
///
/// Guarantees:
/// * Preserves all `//` and nested `/* ... */` comments verbatim.
/// * Preserves all numeric literals (including `1e5f` / `0xe0`) and member accesses (`.x`, `._e0`).
/// * Never collides with any existing identifier, global, local, struct member, function, or keyword.
/// * Never lengthens any identifier (always `result.len() <= wgsl.len()`).
/// * 100% deterministic across runs.
pub fn compact_wgsl_temp_names(wgsl: &str) -> String {
    if !wgsl.contains("_e") {
        return wgsl.to_string();
    }

    let bytes = wgsl.as_bytes();
    let len = bytes.len();

    // Pass 1: collect all existing identifiers, non-temp `_e<digits>` exclusions (member accesses,
    // struct fields, param/var/fn/struct declarations), and frequency-count temp `_e<digits>` tokens.
    let mut existing_idents: HashSet<&str> = HashSet::new();
    let mut forbidden_temps: HashSet<&str> = HashSet::new();
    let mut temp_counts: HashMap<&str, usize> = HashMap::new();
    let mut i = 0usize;
    let mut prev_non_ws: u8 = 0;
    let mut prev_ident: &str = "";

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
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &wgsl[start..i];
            if is_naga_temp_ident(ident) {
                // Peek next non-whitespace byte to detect `ident:` (struct field / param / typed decl).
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
                    forbidden_temps.insert(ident);
                    existing_idents.insert(ident);
                } else {
                    *temp_counts.entry(ident).or_insert(0) += 1;
                }
            } else {
                existing_idents.insert(ident);
            }
            prev_non_ws = b'a';
            prev_ident = ident;
            continue;
        }
        prev_non_ws = b;
        prev_ident = "";
        i += 1;
    }

    for forb in &forbidden_temps {
        temp_counts.remove(forb);
    }

    if temp_counts.is_empty() {
        return wgsl.to_string();
    }

    // Sort `_e<digits>` deterministically by descending frequency, then ascending numeric index.
    let mut ranked: Vec<(&str, usize, u64)> = temp_counts
        .into_iter()
        .map(|(ident, count)| {
            let num = ident[2..].parse::<u64>().unwrap_or(u64::MAX);
            (ident, count, num)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.0.cmp(b.0)));

    let mut ident_gen = ShortIdentGen::new();
    let mut rename_map: HashMap<&str, String> = HashMap::with_capacity(ranked.len());

    for (orig, _, _) in ranked {
        // Avoid consuming short candidate names when the next available identifier cannot
        // strictly shrink `orig`.
        if ident_gen.current_len() >= orig.len() {
            continue;
        }
        // Find the next valid short identifier that neither collides with any existing identifier
        // nor matches `_e<digits>` (preserving strict bijection even if some `_e<digits>` keeps
        // its original name when no strictly shorter name remains).
        let cand = loop {
            let c = ident_gen.next_ident();
            if !existing_idents.contains(c.as_str()) && !is_naga_temp_ident(&c) {
                break c;
            }
        };
        if cand.len() < orig.len() {
            rename_map.insert(orig, cand);
        }
    }

    if rename_map.is_empty() {
        return wgsl.to_string();
    }

    // Pass 2: rewrite non-member `_e<digits>` tokens while copying everything else verbatim.
    let mut out = String::with_capacity(wgsl.len());
    let mut i = 0usize;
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
            if prev_non_ws != b'.'
                && let Some(short) = rename_map.get(ident)
            {
                out.push_str(short);
            } else {
                out.push_str(ident);
            }
            prev_non_ws = b'a';
            continue;
        }
        let ch = wgsl[i..].chars().next().unwrap();
        out.push(ch);
        prev_non_ws = b;
        i += ch.len_utf8();
    }

    out
}

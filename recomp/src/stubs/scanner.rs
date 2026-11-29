//! Lightweight C++ header tokenizer, scope scanner, and type classifier for `extern "C"` shims.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::catalogue::{CType, TypeKind};

/// Alias resolution depth limit (guards against `using A = B; using B = A;`).
const MAX_ALIAS_DEPTH: u8 = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Tok {
    Ident(String),
    /// Number or character literal.
    Num(String),
    /// String literal contents (escapes kept verbatim).
    Str(String),
    Punct(char),
}

impl Tok {
    pub(super) fn ident(&self) -> Option<&str> {
        match self {
            Self::Ident(s) => Some(s),
            _ => None,
        }
    }

    pub(super) fn is_ident(&self, word: &str) -> bool {
        self.ident() == Some(word)
    }

    pub(super) fn is_punct(&self, c: char) -> bool {
        *self == Self::Punct(c)
    }

    pub(super) fn is_word(&self) -> bool {
        matches!(self, Self::Ident(_) | Self::Num(_))
    }
}

/// Split C++ source into tokens, dropping comments and preprocessor lines.
pub(super) fn tokenize(src: &str) -> Vec<Tok> {
    tokenize_impl(src, false)
}

/// Like [`tokenize`], but keeps preprocessor directives (`#define` X-macro tables): a directive
/// is `Punct('#')`, its tokens (line continuations joined) and a closing `Punct('\n')`.
pub(super) fn tokenize_keep_directives(src: &str) -> Vec<Tok> {
    tokenize_impl(src, true)
}

fn tokenize_impl(src: &str, keep_directives: bool) -> Vec<Tok> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut line_start = true;
    let mut in_directive = false;
    while i < b.len() {
        let c = b[i];
        if c == b'\n' {
            if in_directive {
                out.push(Tok::Punct('\n'));
                in_directive = false;
            }
            line_start = true;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if keep_directives && c == b'\\' {
            // Line continuation inside a kept directive.
            let mut j = i + 1;
            if j < b.len() && b[j] == b'\r' {
                j += 1;
            }
            if j < b.len() && b[j] == b'\n' {
                i = j + 1;
                continue;
            }
        }
        if c == b'#' && line_start && keep_directives {
            out.push(Tok::Punct('#'));
            in_directive = true;
            line_start = false;
            i += 1;
            continue;
        }
        if c == b'#' && line_start {
            while i < b.len() && b[i] != b'\n' {
                if b[i] == b'\\' {
                    // Line continuation (`\` + LF or CRLF) keeps the directive going.
                    let mut j = i + 1;
                    if j < b.len() && b[j] == b'\r' {
                        j += 1;
                    }
                    if j < b.len() && b[j] == b'\n' {
                        i = j + 1;
                        continue;
                    }
                }
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            i += 2;
            while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                i += 1;
            }
            i = (i + 2).min(b.len());
            continue;
        }
        line_start = false;
        if c == b'"' || c == b'\'' {
            let start = i + 1;
            i += 1;
            while i < b.len() && b[i] != c && b[i] != b'\n' {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            let end = i.min(b.len());
            let text = String::from_utf8_lossy(&b[start..end]).into_owned();
            i = (i + 1).min(b.len());
            out.push(if c == b'"' {
                Tok::Str(text)
            } else {
                Tok::Num(text)
            });
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || b[i] == b'\'') {
                i += 1;
            }
            out.push(Tok::Num(src[start..i].to_string()));
            continue;
        }
        if c.is_ascii() {
            out.push(Tok::Punct(char::from(c)));
            i += 1;
        } else {
            // Skip a non-ASCII character as a whole.
            let len = src[i..].chars().next().map_or(1, char::len_utf8);
            out.push(Tok::Punct('?'));
            i += len;
        }
    }
    out
}

/// Type names collected at global scope.
#[derive(Debug, Default)]
pub(super) struct TypeEnv {
    aliases: BTreeMap<String, Vec<Tok>>,
    structs: BTreeSet<String>,
    enums: BTreeSet<String>,
}

/// A function declaration before its types are classified.
#[derive(Debug)]
pub(super) struct RawDecl {
    pub(super) name: String,
    pub(super) ret: Vec<Tok>,
    pub(super) params: Vec<Vec<Tok>>,
    /// Declared parameter names (empty when unnamed), parallel to `params`.
    pub(super) param_names: Vec<String>,
    pub(super) variadic: bool,
    pub(super) header: usize,
}

/// Index of the `}` matching the `{` at `open` (or the last token when unbalanced).
fn matching_brace(toks: &[Tok], open: usize) -> usize {
    let mut depth = 0usize;
    for (j, tok) in toks.iter().enumerate().skip(open) {
        if tok.is_punct('{') {
            depth += 1;
        } else if tok.is_punct('}') {
            depth -= 1;
            if depth == 0 {
                return j;
            }
        }
    }
    toks.len().saturating_sub(1)
}

/// Index of the `)`/`]` matching the opener at `open` (or `toks.len()` when unbalanced).
fn matching_paren(toks: &[Tok], open: usize) -> usize {
    let mut depth = 0usize;
    for (j, tok) in toks.iter().enumerate().skip(open) {
        if tok.is_punct('(') || tok.is_punct('[') {
            depth += 1;
        } else if tok.is_punct(')') || tok.is_punct(']') {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return j;
            }
        }
    }
    toks.len()
}

/// Walk the statements of one scope.
pub(super) fn scan_scope(
    toks: &[Tok],
    extern_c: bool,
    header: usize,
    env: &mut TypeEnv,
    out: &mut Vec<RawDecl>,
) {
    let mut i = 0;
    while i < toks.len() {
        let start = i;
        let mut depth = 0i32;
        let mut block = None;
        let mut j = i;
        while j < toks.len() {
            let tok = &toks[j];
            if tok.is_punct('(') || tok.is_punct('[') {
                depth += 1;
            } else if tok.is_punct(')') || tok.is_punct(']') {
                depth -= 1;
            } else if depth <= 0 && (tok.is_punct(';') || tok.is_punct('}')) {
                break;
            } else if depth <= 0 && tok.is_punct('{') {
                block = Some((j, matching_brace(toks, j)));
                break;
            }
            j += 1;
        }
        let head = &toks[start..j.min(toks.len())];
        match block {
            None => {
                scan_statement(head, extern_c, header, env, out);
                i = j + 1;
            }
            Some((open, close)) => {
                scan_block(head, &toks[open + 1..close], extern_c, header, env, out);
                i = close + 1;
                let declarator_follows = matches!(
                    head.first().and_then(Tok::ident),
                    Some("struct" | "class" | "union" | "enum" | "typedef")
                ) || head.iter().any(|t| t.is_punct('='));
                if declarator_follows {
                    // `struct X { ... } x;` / `T y = { ... };`: skip to the end of the statement.
                    while i < toks.len() && !toks[i].is_punct(';') {
                        i += 1;
                    }
                    i += 1;
                } else if toks.get(i).is_some_and(|t| t.is_punct(';')) {
                    i += 1;
                }
            }
        }
    }
}

/// Drop leading `[[...]]` attributes.
fn strip_attributes(mut toks: &[Tok]) -> &[Tok] {
    while toks.len() >= 2 && toks[0].is_punct('[') && toks[1].is_punct('[') {
        let close = matching_paren(toks, 0);
        toks = &toks[(close + 1).min(toks.len())..];
    }
    toks
}

fn is_extern_c(toks: &[Tok]) -> bool {
    toks.len() >= 2 && toks[0].is_ident("extern") && toks[1] == Tok::Str("C".to_string())
}

/// First identifier naming a struct/enum in a head such as `struct alignas(8) Name : Base`.
fn tag_name(toks: &[Tok]) -> Option<String> {
    let mut i = 0;
    while i < toks.len() {
        match &toks[i] {
            Tok::Ident(w)
                if matches!(
                    w.as_str(),
                    "struct" | "class" | "union" | "enum" | "final" | "typedef"
                ) =>
            {
                i += 1;
            }
            Tok::Ident(w) if matches!(w.as_str(), "alignas" | "__declspec" | "__attribute__") => {
                i = matching_paren(toks, i + 1) + 1;
            }
            Tok::Punct('[') => i = matching_paren(toks, i) + 1,
            Tok::Ident(w) => return Some(w.clone()),
            _ => return None,
        }
    }
    None
}

fn record_tag(head: &[Tok], env: &mut TypeEnv) {
    let Some(keyword) = head.iter().find_map(Tok::ident) else {
        return;
    };
    let keyword = if keyword == "typedef" {
        head.iter().filter_map(Tok::ident).nth(1).unwrap_or("")
    } else {
        keyword
    };
    if let Some(name) = tag_name(head) {
        match keyword {
            "struct" | "class" | "union" => {
                env.structs.insert(name);
            }
            "enum" => {
                env.enums.insert(name);
            }
            _ => {}
        }
    }
}

fn scan_block(
    head: &[Tok],
    body: &[Tok],
    extern_c: bool,
    header: usize,
    env: &mut TypeEnv,
    out: &mut Vec<RawDecl>,
) {
    let head = strip_attributes(head);
    if is_extern_c(head) && head.len() == 2 {
        scan_scope(body, true, header, env, out);
        return;
    }
    match head.first().and_then(Tok::ident) {
        Some("namespace" | "inline" | "template") | None => {}
        Some("struct" | "class" | "union" | "enum" | "typedef") => record_tag(head, env),
        Some(_) => {
            // Inline function definition: inside `extern "C"` it still declares a C function.
            if extern_c || is_extern_c(head) {
                scan_statement(head, extern_c, header, env, out);
            }
        }
    }
}

fn scan_statement(
    stmt: &[Tok],
    extern_c: bool,
    header: usize,
    env: &mut TypeEnv,
    out: &mut Vec<RawDecl>,
) {
    let stmt = strip_attributes(stmt);
    if is_extern_c(stmt) {
        scan_statement(&stmt[2..], true, header, env, out);
        return;
    }
    let Some(first) = stmt.first().and_then(Tok::ident) else {
        return;
    };
    match first {
        "template" | "static_assert" | "namespace" | "friend" => {}
        "using" => {
            if let (Some(Tok::Ident(name)), Some(eq)) = (stmt.get(1), stmt.get(2))
                && eq.is_punct('=')
                && name != "namespace"
            {
                env.aliases.insert(name.clone(), stmt[3..].to_vec());
            }
        }
        "typedef" => record_typedef(&stmt[1..], env),
        "struct" | "class" | "union" | "enum"
            if stmt.len() <= 5 && !stmt.iter().any(|t| t.is_punct('(')) =>
        {
            record_tag(stmt, env);
        }
        _ => {
            if extern_c && let Some(decl) = parse_function(stmt, header) {
                out.push(decl);
            }
        }
    }
}

fn record_typedef(rest: &[Tok], env: &mut TypeEnv) {
    // Function pointer: `typedef R (*Name)(params)`.
    if let Some(p) = rest
        .windows(3)
        .position(|w| w[0].is_punct('(') && w[1].is_punct('*') && matches!(w[2], Tok::Ident(_)))
        && let Some(Tok::Ident(name)) = rest.get(p + 2)
    {
        let mut target = rest.to_vec();
        target.remove(p + 2);
        env.aliases.insert(name.clone(), target);
        return;
    }
    if let Some((Tok::Ident(name), target)) = rest.split_last()
        && !target.is_empty()
    {
        env.aliases.insert(name.clone(), target.to_vec());
    }
}

/// Keywords that can never be a parameter or function name.
fn is_type_keyword(word: &str) -> bool {
    matches!(
        word,
        "void"
            | "bool"
            | "char"
            | "short"
            | "int"
            | "long"
            | "signed"
            | "unsigned"
            | "float"
            | "double"
            | "wchar_t"
            | "char8_t"
            | "char16_t"
            | "char32_t"
            | "const"
            | "volatile"
            | "struct"
            | "class"
            | "union"
            | "enum"
            | "typename"
            | "auto"
    )
}

/// Drop storage-class keywords and `__declspec(...)`/`__attribute__((...))` from a return type.
fn clean_return_type(toks: &[Tok]) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        match &toks[i] {
            Tok::Ident(w)
                if matches!(
                    w.as_str(),
                    "extern" | "static" | "inline" | "constexpr" | "__cdecl" | "__stdcall"
                ) =>
            {
                i += 1;
            }
            Tok::Ident(w) if matches!(w.as_str(), "__declspec" | "__attribute__") => {
                i = matching_paren(toks, i + 1) + 1;
            }
            Tok::Punct('[') if toks.get(i + 1).is_some_and(|t| t.is_punct('[')) => {
                i = matching_paren(toks, i) + 1;
            }
            tok => {
                out.push(tok.clone());
                i += 1;
            }
        }
    }
    out
}

fn parse_function(stmt: &[Tok], header: usize) -> Option<RawDecl> {
    let stmt = &clean_return_type(stmt);
    let open = (1..stmt.len()).find(|&p| stmt[p].is_punct('('))?;
    if stmt[..open].iter().any(|t| t.is_punct('=')) {
        return None;
    }
    let name = stmt[open - 1].ident()?;
    if is_type_keyword(name) || matches!(name, "__declspec" | "__attribute__" | "alignas") {
        return None;
    }
    let close = matching_paren(stmt, open);
    if close >= stmt.len() {
        return None;
    }
    // Only qualifiers such as `noexcept` may follow the parameter list.
    if stmt[close + 1..]
        .iter()
        .any(|t| !matches!(t, Tok::Ident(_)))
    {
        return None;
    }
    let ret = clean_return_type(&stmt[..open - 1]);
    if ret.is_empty() {
        return None;
    }

    let mut params = Vec::new();
    let mut param_names = Vec::new();
    let mut variadic = false;
    let inner = &stmt[open + 1..close];
    let mut depth = 0i32;
    let mut current: Vec<Tok> = Vec::new();
    for tok in inner.iter().chain(std::iter::once(&Tok::Punct(','))) {
        if tok.is_punct('(') || tok.is_punct('[') || tok.is_punct('<') {
            depth += 1;
        } else if tok.is_punct(')') || tok.is_punct(']') || tok.is_punct('>') {
            depth -= 1;
        }
        if depth == 0 && tok.is_punct(',') {
            let param = std::mem::take(&mut current);
            if param.iter().filter(|t| t.is_punct('.')).count() >= 3 {
                variadic = true;
            } else if !param.is_empty() {
                let ty = strip_param_name(&param);
                param_names.push(match param.get(ty.len()) {
                    Some(Tok::Ident(name)) if ty.len() < param.len() => name.clone(),
                    _ => String::new(),
                });
                params.push(ty);
            }
        } else {
            current.push(tok.clone());
        }
    }
    if params.len() == 1 && params[0].len() == 1 && params[0][0].is_ident("void") {
        params.clear();
        param_names.clear();
    }
    Some(RawDecl {
        name: name.to_string(),
        ret,
        params,
        param_names,
        variadic,
        header,
    })
}

/// Remove a default argument and the parameter name, leaving the type.
fn strip_param_name(param: &[Tok]) -> Vec<Tok> {
    let mut depth = 0i32;
    let mut end = param.len();
    for (i, tok) in param.iter().enumerate() {
        if tok.is_punct('(') || tok.is_punct('[') {
            depth += 1;
        } else if tok.is_punct(')') || tok.is_punct(']') {
            depth -= 1;
        } else if depth == 0 && tok.is_punct('=') {
            end = i;
            break;
        }
    }
    let ty = &param[..end];
    if ty.iter().any(|t| t.is_punct('(') || t.is_punct('[')) {
        return ty.to_vec();
    }
    if let [.., before, Tok::Ident(last)] = ty
        && !is_type_keyword(last)
        && !before.ident().is_some_and(is_type_keyword_qualifier)
        && (before.is_word()
            || before.is_punct('*')
            || before.is_punct('&')
            || before.is_punct('>'))
    {
        return ty[..ty.len() - 1].to_vec();
    }
    ty.to_vec()
}

/// `struct X` / `const X`: the identifier after these is the type, not a parameter name.
fn is_type_keyword_qualifier(word: &str) -> bool {
    matches!(
        word,
        "struct" | "class" | "union" | "enum" | "typename" | "const" | "volatile"
    )
}

/// Join type tokens back into C++ (`const char16_t*`, `unsigned int`, `std::size_t`).
fn spell(toks: &[Tok]) -> String {
    let mut out = String::new();
    let mut prev_word = false;
    for tok in toks {
        let word = tok.is_word();
        if word && prev_word {
            out.push(' ');
        }
        match tok {
            Tok::Ident(s) | Tok::Num(s) => out.push_str(s),
            Tok::Str(s) => {
                let _ = write!(out, "\"{s}\"");
            }
            Tok::Punct(c) => out.push(*c),
        }
        prev_word = word;
    }
    out
}

impl TypeEnv {
    pub(super) fn ctype(&self, toks: &[Tok]) -> CType {
        CType {
            spelling: spell(toks),
            kind: self.classify(toks, 0),
        }
    }

    fn classify(&self, toks: &[Tok], depth: u8) -> TypeKind {
        if depth > MAX_ALIAS_DEPTH || toks.is_empty() {
            return TypeKind::Unknown;
        }
        if toks.iter().any(|t| t.is_punct('(')) {
            return if toks.iter().any(|t| t.is_punct('*')) {
                TypeKind::FnPtr
            } else {
                TypeKind::Unknown
            };
        }
        if toks.iter().any(|t| t.is_punct('[') || t.is_punct('&')) {
            return TypeKind::Unknown;
        }
        if toks.iter().any(|t| t.is_punct('*')) {
            return TypeKind::Ptr;
        }
        // Words that name the type: drop qualifiers and namespace paths (`std::`).
        let words: Vec<&str> = toks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                let w = t.ident()?;
                let qualified = toks.get(i + 1).is_some_and(|n| n.is_punct(':'));
                let skip = qualified
                    || matches!(
                        w,
                        "const" | "volatile" | "struct" | "class" | "union" | "enum" | "typename"
                    );
                (!skip).then_some(w)
            })
            .collect();
        if toks
            .iter()
            .any(|t| !matches!(t, Tok::Ident(_)) && !t.is_punct(':'))
        {
            return TypeKind::Unknown;
        }
        match words.as_slice() {
            ["void"] => TypeKind::Void,
            ["float"] => TypeKind::F32,
            ["double"] => TypeKind::F64,
            [single] => {
                if is_fixed_int(single) {
                    TypeKind::Int
                } else if let Some(target) = self.aliases.get(*single) {
                    self.classify(target, depth + 1)
                } else if self.enums.contains(*single) {
                    TypeKind::Int
                } else if self.structs.contains(*single) {
                    TypeKind::Struct
                } else if is_builtin_int_word(single) {
                    TypeKind::Int
                } else {
                    TypeKind::Unknown
                }
            }
            many if !many.is_empty() && many.iter().all(|w| is_builtin_int_word(w)) => {
                TypeKind::Int
            }
            _ => TypeKind::Unknown,
        }
    }
}

fn is_builtin_int_word(word: &str) -> bool {
    matches!(
        word,
        "bool"
            | "char"
            | "short"
            | "int"
            | "long"
            | "signed"
            | "unsigned"
            | "wchar_t"
            | "char8_t"
            | "char16_t"
            | "char32_t"
    )
}

fn is_fixed_int(word: &str) -> bool {
    matches!(
        word,
        "int8_t"
            | "int16_t"
            | "int32_t"
            | "int64_t"
            | "uint8_t"
            | "uint16_t"
            | "uint32_t"
            | "uint64_t"
            | "size_t"
            | "ssize_t"
            | "ptrdiff_t"
            | "intptr_t"
            | "uintptr_t"
    )
}

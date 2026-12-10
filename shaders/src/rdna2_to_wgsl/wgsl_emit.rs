
use std::collections::BTreeSet;
use std::fmt::Write as _;

use naga::valid::{
    Capabilities, ShaderStages as NagaShaderStages, SubgroupOperationSet, ValidationFlags,
    Validator,
};
use naga::{Binding, BuiltIn, Module, Statement};

use crate::binding_pack::{
    StageBindingLimits, compact_module_bindings_with_packs, deduplicate_module_bindings,
    trim_speculative_bounded_storage_textures,
};
use crate::convert::{ShaderStage, format_shader_hash};
use crate::ir_opt::{
    flatten_module_deep_expressions, lower_module_logical_ops_to_bitwise,
    optimize_module_with_config, sanitize_module_float_literals_and_const_bitcasts,
    validate_module_expression_scopes,
};
use crate::rdna2::{Rdna2Detail, analyze_instructions, decode_program};
use crate::rdna2_cfg::{BranchKind, ControlFlowGraph, structure_cfg};
use crate::wave_emul::WGSL_SUBGROUPS_ENABLE;

use super::ir_state::{IrEmitter, MAX_WEBGPU_BIND_GROUPS};
use super::isa_helpers::VertexInputMode;
use super::plan::plan_program;
use super::rectlist_expand::expand_rectlist_vertex_shader;
use super::rt_address_sources::collect_rt_address_sources;
use super::types::{
    RT_PRELUDE_VERSION, Rdna2BindingSummary, Rdna2TranslateError, Rdna2TranslateOptions,
    Rdna2WgslOutput, WgslBindingInfo, WgslVertexInputInfo,
};
use super::wgsl_compact::compact_wgsl_temp_names;

/// Semantic-preserving post-Naga WGSL whitespace compaction:
/// - Normalizes `\r\n` / `\r` line endings to LF (`\n`).
/// - Strips leading and trailing horizontal whitespace (`' '` / `'\t'`) on every line
///   (removing Naga's 4-space-per-nesting-level indentation that accounts for ~40% of pack size).
/// - Drops empty/blank lines while preserving all `//` comments, intra-line token spacing
///   (`@group(0) @binding(N) var<...>`, `@compute @workgroup_size(...) fn`, etc.), and line
///   boundaries so every downstream C++/JS/Python parser and Dawn/Tint/Naga parses identically.
/// - Guarantees a single trailing LF on non-empty WGSL text.
pub fn compact_wgsl_whitespace(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(raw.len());
    for line in raw.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        // Handle lone '\r' line breaks if any exist inside a chunk.
        for sub in line.split('\r') {
            let trimmed = sub.trim_matches(|c| c == ' ' || c == '\t');
            if !trimmed.is_empty() {
                out.push_str(trimmed);
                out.push('\n');
            }
        }
    }
    out
}

/// Skip WGSL whitespace, `//` line comments, and nested `/* ... */` block comments starting at `*i`.
pub(super) fn skip_wgsl_ws_and_comments(bytes: &[u8], i: &mut usize) -> Result<(), Rdna2TranslateError> {
    let len = bytes.len();
    while *i < len {
        let b = bytes[*i];
        if b.is_ascii_whitespace() {
            *i += 1;
            continue;
        }
        if b == b'/' && *i + 1 < len && bytes[*i + 1] == b'/' {
            *i += 2;
            while *i < len && bytes[*i] != b'\n' {
                *i += 1;
            }
            continue;
        }
        if b == b'/' && *i + 1 < len && bytes[*i + 1] == b'*' {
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
            if depth != 0 {
                return Err(Rdna2TranslateError::WgslParse(
                    "unterminated block comment in emitted WGSL".to_string(),
                ));
            }
            continue;
        }
        break;
    }
    Ok(())
}

/// Parse an unsigned integer attribute argument inside `( ... )`, e.g. `(0)`, `(0u)`, `(0x10)`.
pub(super) fn parse_wgsl_attr_u32_arg(
    wgsl: &str,
    i: &mut usize,
    attr_name: &str,
) -> Result<u32, Rdna2TranslateError> {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    skip_wgsl_ws_and_comments(bytes, i)?;
    if *i >= len || bytes[*i] != b'(' {
        return Err(Rdna2TranslateError::WgslParse(format!(
            "malformed @{attr_name} attribute: expected '(' in emitted WGSL"
        )));
    }
    *i += 1;
    skip_wgsl_ws_and_comments(bytes, i)?;
    let num_start = *i;
    let value = if *i + 2 <= len && bytes[*i] == b'0' && matches!(bytes[*i + 1], b'x' | b'X') {
        *i += 2;
        let hex_start = *i;
        while *i < len && bytes[*i].is_ascii_hexdigit() {
            *i += 1;
        }
        if *i == hex_start {
            return Err(Rdna2TranslateError::WgslParse(format!(
                "malformed @{attr_name} hex literal in emitted WGSL"
            )));
        }
        u32::from_str_radix(&wgsl[hex_start..*i], 16).map_err(|_| {
            Rdna2TranslateError::WgslParse(format!(
                "out-of-range @{attr_name} integer literal in emitted WGSL"
            ))
        })?
    } else {
        while *i < len && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == num_start {
            return Err(Rdna2TranslateError::WgslParse(format!(
                "malformed @{attr_name} attribute: expected non-negative integer in emitted WGSL"
            )));
        }
        wgsl[num_start..*i].parse::<u32>().map_err(|_| {
            Rdna2TranslateError::WgslParse(format!(
                "out-of-range @{attr_name} integer literal in emitted WGSL"
            ))
        })?
    };
    // Optional WGSL integer type suffix (`u` or `i`).
    if *i < len && matches!(bytes[*i], b'u' | b'i') {
        *i += 1;
    }
    skip_wgsl_ws_and_comments(bytes, i)?;
    // Optional trailing comma allowed by WGSL attribute grammar.
    if *i < len && bytes[*i] == b',' {
        *i += 1;
        skip_wgsl_ws_and_comments(bytes, i)?;
    }
    if *i >= len || bytes[*i] != b')' {
        return Err(Rdna2TranslateError::WgslParse(format!(
            "malformed @{attr_name} attribute: expected ')' in emitted WGSL"
        )));
    }
    *i += 1;
    Ok(value)
}

/// Commit a pending module-scope `@group(g) @binding(b)` pair into `seen_bindings`,
/// rejecting incomplete pairs or duplicate `(group, binding)` declarations.
pub(super) fn commit_module_binding_pair(
    pending_group: &mut Option<u32>,
    pending_binding: &mut Option<u32>,
    seen_bindings: &mut BTreeSet<(u32, u32)>,
) -> Result<(), Rdna2TranslateError> {
    match (pending_group.take(), pending_binding.take()) {
        (Some(g), Some(b)) => {
            if !seen_bindings.insert((g, b)) {
                return Err(Rdna2TranslateError::WgslParse(format!(
                    "duplicate @group({g}) @binding({b}) declaration in emitted WGSL"
                )));
            }
            Ok(())
        }
        (Some(g), None) => Err(Rdna2TranslateError::WgslParse(format!(
            "@group({g}) declaration missing @binding attribute in emitted WGSL"
        ))),
        (None, Some(b)) => Err(Rdna2TranslateError::WgslParse(format!(
            "@binding({b}) declaration missing @group attribute in emitted WGSL"
        ))),
        (None, None) => Ok(()),
    }
}

/// Verify reflection metadata in `emitted_bindings` satisfies WebGPU invariants:
/// - Every `group < MAX_WEBGPU_BIND_GROUPS` (4)
/// - Every `(group, binding)` pair is unique
/// - Every `"uniform"` binding has a non-zero 16-byte-aligned `min_binding_size_bytes` and
///   consistent `highest_vec4_offset < min_binding_size_bytes / 16`
/// - Vertex shaders never declare writable `"storage"` or `"storage-texture"` bindings
pub(super) fn validate_emitted_bindings(
    bindings: &[WgslBindingInfo],
    stage: ShaderStage,
) -> Result<(), Rdna2TranslateError> {
    let mut seen: BTreeSet<(u32, u32)> = BTreeSet::new();
    for b in bindings {
        if b.group >= MAX_WEBGPU_BIND_GROUPS {
            return Err(Rdna2TranslateError::WgslParse(format!(
                "binding `{}` uses @group({}) >= WebGPU baseline maxBindGroups ({MAX_WEBGPU_BIND_GROUPS})",
                b.name, b.group
            )));
        }
        if !seen.insert((b.group, b.binding)) {
            return Err(Rdna2TranslateError::WgslParse(format!(
                "duplicate reflection binding @group({}) @binding({}) (`{}`)",
                b.group, b.binding, b.name
            )));
        }
        if b.kind == "uniform" {
            let Some(min_bytes) = b.min_binding_size_bytes else {
                return Err(Rdna2TranslateError::WgslParse(format!(
                    "uniform binding `{}` missing min_binding_size_bytes",
                    b.name
                )));
            };
            if min_bytes == 0 || !min_bytes.is_multiple_of(16) {
                return Err(Rdna2TranslateError::WgslParse(format!(
                    "uniform binding `{}` has invalid non-16-byte-aligned size {min_bytes}",
                    b.name
                )));
            }
            let vec4_count = min_bytes / 16;
            let Some(highest) = b.highest_vec4_offset else {
                return Err(Rdna2TranslateError::WgslParse(format!(
                    "uniform binding `{}` missing highest_vec4_offset",
                    b.name
                )));
            };
            if highest >= vec4_count {
                return Err(Rdna2TranslateError::WgslParse(format!(
                    "uniform binding `{}` highest_vec4_offset ({highest}) >= vec4_count ({vec4_count})",
                    b.name
                )));
            }
        }
        if stage == ShaderStage::Vertex && matches!(b.kind, "storage" | "storage-texture") {
            return Err(Rdna2TranslateError::WgslParse(format!(
                "vertex stage illegally declares writable {} binding `{}`",
                b.kind, b.name
            )));
        }
    }
    Ok(())
}

/// Post-emit WGSL structural checks executed unconditionally after Naga emission:
/// - LF-only newlines (no `\r`)
/// - Balanced `{`/`}`, `(`/`)`, `[`/`]` delimiters and closed nested `/* ... */` comments
/// - No illegal module-scope `let` declarations
/// - No duplicate `@group(g) @binding(b)` pairs and no `@group(>= 4)`
/// - No disallowed module-scope `enable` directives (e.g. stray `enable f16;`)
/// - No non-finite float tokens (`nan`/`inf`/`infinity`) outside comments
/// - Present, non-empty entry point `fn <entry_point>(...) { ... }`
#[cfg(test)]
pub(super) fn validate_emitted_wgsl_structure(
    wgsl: &str,
    entry_point: &str,
) -> Result<(), Rdna2TranslateError> {
    validate_emitted_wgsl_structure_with_options(wgsl, entry_point, false)
}

pub(super) fn validate_emitted_wgsl_structure_with_options(
    wgsl: &str,
    entry_point: &str,
    allow_subgroups_enable: bool,
) -> Result<(), Rdna2TranslateError> {
    if wgsl.is_empty() {
        return Err(Rdna2TranslateError::WgslParse(
            "emitted WGSL output is empty".to_string(),
        ));
    }
    if wgsl.contains('\r') {
        return Err(Rdna2TranslateError::WgslParse(
            "emitted WGSL contains CR (\\r) newline characters".to_string(),
        ));
    }

    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth: usize = 0;
    let mut paren_depth: usize = 0;
    let mut bracket_depth: usize = 0;
    let mut block_comment_depth: usize = 0;

    let mut pending_group: Option<u32> = None;
    let mut pending_binding: Option<u32> = None;
    let mut seen_bindings: BTreeSet<(u32, u32)> = BTreeSet::new();

    // Entry-point state machine:
    //   0 = idle at module scope
    //   1 = saw `fn` at module scope, expecting identifier
    //   2 = saw `fn <entry_point>`, waiting for opening `{` at depth 0 -> 1
    //   3 = inside entry point `{ ... }` body (brace_depth >= 1)
    let mut ep_state: u8 = 0;
    let mut ep_found = false;
    let mut ep_body_has_code = false;

    while i < len {
        let b = bytes[i];

        if block_comment_depth > 0 {
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                block_comment_depth += 1;
                i += 2;
            } else if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                block_comment_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            block_comment_depth = 1;
            i += 2;
            continue;
        }

        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        let at_module_scope = brace_depth == 0 && paren_depth == 0 && bracket_depth == 0;

        // Parse module-scope `@group(N)` and `@binding(M)` attributes to enforce uniqueness
        // and WebGPU baseline `maxBindGroups = 4`.
        if at_module_scope && b == b'@' {
            i += 1;
            skip_wgsl_ws_and_comments(bytes, &mut i)?;
            if i < len && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                let attr_start = i;
                i += 1;
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let attr_name = &wgsl[attr_start..i];
                if attr_name == "group" {
                    let group_val = parse_wgsl_attr_u32_arg(wgsl, &mut i, "group")?;
                    if group_val >= MAX_WEBGPU_BIND_GROUPS {
                        return Err(Rdna2TranslateError::WgslParse(format!(
                            "@group({group_val}) exceeds WebGPU baseline maxBindGroups ({MAX_WEBGPU_BIND_GROUPS})"
                        )));
                    }
                    if pending_group.is_some() {
                        return Err(Rdna2TranslateError::WgslParse(
                            "duplicate @group attribute on single declaration in emitted WGSL"
                                .to_string(),
                        ));
                    }
                    pending_group = Some(group_val);
                } else if attr_name == "binding" {
                    let binding_val = parse_wgsl_attr_u32_arg(wgsl, &mut i, "binding")?;
                    if pending_binding.is_some() {
                        return Err(Rdna2TranslateError::WgslParse(
                            "duplicate @binding attribute on single declaration in emitted WGSL"
                                .to_string(),
                        ));
                    }
                    pending_binding = Some(binding_val);
                }
            }
            continue;
        }

        match b {
            b'{' => {
                if at_module_scope {
                    commit_module_binding_pair(
                        &mut pending_group,
                        &mut pending_binding,
                        &mut seen_bindings,
                    )?;
                }
                if ep_state == 3 {
                    ep_body_has_code = true;
                } else if ep_state == 2 && at_module_scope {
                    ep_state = 3;
                }
                brace_depth += 1;
                i += 1;
                continue;
            }
            b'}' => {
                if brace_depth == 0 {
                    return Err(Rdna2TranslateError::WgslParse(
                        "unbalanced closing '}' in emitted WGSL".to_string(),
                    ));
                }
                brace_depth -= 1;
                if ep_state == 3 && brace_depth == 0 {
                    ep_state = 0;
                }
                i += 1;
                continue;
            }
            b'(' => {
                if ep_state == 3 {
                    ep_body_has_code = true;
                }
                paren_depth += 1;
                i += 1;
                continue;
            }
            b')' => {
                if paren_depth == 0 {
                    return Err(Rdna2TranslateError::WgslParse(
                        "unbalanced closing ')' in emitted WGSL".to_string(),
                    ));
                }
                paren_depth -= 1;
                i += 1;
                continue;
            }
            b'[' => {
                if ep_state == 3 {
                    ep_body_has_code = true;
                }
                bracket_depth += 1;
                i += 1;
                continue;
            }
            b']' => {
                if bracket_depth == 0 {
                    return Err(Rdna2TranslateError::WgslParse(
                        "unbalanced closing ']' in emitted WGSL".to_string(),
                    ));
                }
                bracket_depth -= 1;
                i += 1;
                continue;
            }
            b';' if at_module_scope => {
                commit_module_binding_pair(
                    &mut pending_group,
                    &mut pending_binding,
                    &mut seen_bindings,
                )?;
                if ep_state == 1 || ep_state == 2 {
                    ep_state = 0;
                }
                i += 1;
                continue;
            }
            _ => {}
        }

        if ep_state == 3 {
            ep_body_has_code = true;
        }

        // Consume WGSL numeric literals (decimal, hex, float exponent, optional u/i/f/h suffix)
        // so numeric suffixes are never mis-tokenized as standalone identifiers.
        if b.is_ascii_digit() {
            if at_module_scope && ep_state == 1 {
                ep_state = 0;
            }
            let is_hex = b == b'0' && i + 1 < len && matches!(bytes[i + 1], b'x' | b'X');
            if is_hex {
                i += 2;
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < len && matches!(bytes[i], b'p' | b'P') {
                    i += 1;
                    if i < len && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            } else {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < len && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    if i < len && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            if i < len && matches!(bytes[i], b'u' | b'i' | b'f' | b'h') {
                i += 1;
            }
            continue;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &wgsl[start..i];
            if ident.eq_ignore_ascii_case("nan")
                || ident.eq_ignore_ascii_case("nanf")
                || ident.eq_ignore_ascii_case("nanh")
                || ident.eq_ignore_ascii_case("nanlf")
                || ident.eq_ignore_ascii_case("inf")
                || ident.eq_ignore_ascii_case("inff")
                || ident.eq_ignore_ascii_case("infh")
                || ident.eq_ignore_ascii_case("inflf")
                || ident.eq_ignore_ascii_case("infinity")
                || ident.eq_ignore_ascii_case("infinityf")
                || ident.eq_ignore_ascii_case("infinityh")
                || ident.eq_ignore_ascii_case("infinitylf")
            {
                return Err(Rdna2TranslateError::WgslParse(format!(
                    "non-finite float token `{ident}` outside comments in emitted WGSL"
                )));
            }
            if at_module_scope {
                if ident == "let" {
                    return Err(Rdna2TranslateError::WgslParse(
                        "illegal module-scope `let` declaration in emitted WGSL".to_string(),
                    ));
                }
                if ident == "enable" {
                    if !allow_subgroups_enable {
                        return Err(Rdna2TranslateError::WgslParse(
                            "disallowed module-scope `enable` directive in baseline WebGPU WGSL"
                                .to_string(),
                        ));
                    }
                    skip_wgsl_ws_and_comments(bytes, &mut i)?;
                    if i >= len || !(bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                        return Err(Rdna2TranslateError::WgslParse(
                            "malformed `enable` directive in emitted WGSL".to_string(),
                        ));
                    }
                    let ext_start = i;
                    i += 1;
                    while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let ext_ident = &wgsl[ext_start..i];
                    if ext_ident != "subgroups" {
                        return Err(Rdna2TranslateError::WgslParse(format!(
                            "disallowed module-scope `enable {ext_ident}` directive in emitted WGSL"
                        )));
                    }
                    skip_wgsl_ws_and_comments(bytes, &mut i)?;
                    if i >= len || bytes[i] != b';' {
                        return Err(Rdna2TranslateError::WgslParse(
                            "expected ';' after `enable subgroups` in emitted WGSL".to_string(),
                        ));
                    }
                    i += 1;
                    continue;
                }
                match ep_state {
                    0 if ident == "fn" => ep_state = 1,
                    1 => {
                        if ident == entry_point {
                            ep_found = true;
                            ep_state = 2;
                        } else {
                            ep_state = 0;
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        if at_module_scope && ep_state == 1 {
            ep_state = 0;
        }
        i += 1;
    }

    commit_module_binding_pair(&mut pending_group, &mut pending_binding, &mut seen_bindings)?;

    if block_comment_depth != 0 {
        return Err(Rdna2TranslateError::WgslParse(
            "unterminated block comment in emitted WGSL".to_string(),
        ));
    }
    if brace_depth != 0 {
        return Err(Rdna2TranslateError::WgslParse(format!(
            "unbalanced opening '{{' in emitted WGSL (remaining depth {brace_depth})"
        )));
    }
    if paren_depth != 0 {
        return Err(Rdna2TranslateError::WgslParse(format!(
            "unbalanced opening '(' in emitted WGSL (remaining depth {paren_depth})"
        )));
    }
    if bracket_depth != 0 {
        return Err(Rdna2TranslateError::WgslParse(format!(
            "unbalanced opening '[' in emitted WGSL (remaining depth {bracket_depth})"
        )));
    }
    if !ep_found {
        return Err(Rdna2TranslateError::WgslParse(format!(
            "missing entry point `fn {entry_point}` in emitted WGSL"
        )));
    }
    if !ep_body_has_code {
        return Err(Rdna2TranslateError::WgslParse(format!(
            "entry point `{entry_point}` has an empty body in emitted WGSL"
        )));
    }

    Ok(())
}

/// Naga capabilities for baseline WebGPU, plus `SUBGROUP` when the module emits subgroup ops.
fn validation_capabilities(uses_subgroups: bool) -> Capabilities {
    if uses_subgroups {
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP
    } else {
        BASELINE_WEBGPU_CAPABILITIES
    }
}

fn webgpu_validator(uses_subgroups: bool) -> Validator {
    let mut validator = Validator::new(
        ValidationFlags::all(),
        validation_capabilities(uses_subgroups),
    );
    if uses_subgroups {
        validator
            .subgroup_stages(NagaShaderStages::COMPUTE | NagaShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    validator
}

/// `true` when `module` passes both Naga validation and strict WGSL lexical-scope validation.
fn naga_module_validates(module: &Module) -> bool {
    webgpu_validator(module_uses_subgroups(module))
        .validate(module)
        .is_ok()
        && validate_module_expression_scopes(module).is_ok()
}

/// Returns `true` when `module` contains any Naga subgroup statement or subgroup built-in.
pub(super) fn module_uses_subgroups(module: &Module) -> bool {
    fn block_has_subgroup(block: &naga::Block) -> bool {
        block.iter().any(|stmt| match stmt {
            Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. } => true,
            Statement::Block(inner) => block_has_subgroup(inner),
            Statement::If { accept, reject, .. } => {
                block_has_subgroup(accept) || block_has_subgroup(reject)
            }
            Statement::Switch { cases, .. } => cases.iter().any(|c| block_has_subgroup(&c.body)),
            Statement::Loop {
                body, continuing, ..
            } => block_has_subgroup(body) || block_has_subgroup(continuing),
            _ => false,
        })
    }

    let has_builtin = module.entry_points.iter().any(|ep| {
        ep.function.arguments.iter().any(|arg| {
            matches!(
                arg.binding,
                Some(Binding::BuiltIn(
                    BuiltIn::SubgroupInvocationId
                        | BuiltIn::SubgroupSize
                        | BuiltIn::SubgroupId
                        | BuiltIn::NumSubgroups
                ))
            )
        })
    });
    has_builtin
        || module
            .entry_points
            .iter()
            .map(|ep| &ep.function)
            .chain(module.functions.iter().map(|(_, f)| f))
            .any(|f| block_has_subgroup(&f.body))
}

/// Locations statically accessed by the optimized fragment entry point. Decoded interpolation
/// instructions may be unreachable or their values may have been eliminated by optimization.
fn used_fragment_input_locations(module: &Module, info: &naga::valid::ModuleInfo) -> Vec<u32> {
    let mut locations = BTreeSet::new();
    for (ep_index, ep) in module.entry_points.iter().enumerate() {
        if ep.stage != naga::ShaderStage::Fragment {
            continue;
        }
        let function_info = info.get_entry_point(ep_index);
        for (handle, expression) in ep.function.expressions.iter() {
            let naga::Expression::FunctionArgument(index) = *expression else {
                continue;
            };
            if function_info[handle].ref_count == 0 {
                continue;
            }
            let arg = &ep.function.arguments[index as usize];
            if let Some(Binding::Location { location, .. }) = arg.binding {
                locations.insert(location);
            } else if let naga::TypeInner::Struct { ref members, .. } = module.types[arg.ty].inner {
                let mut member_accesses = 0;
                for (access, expression) in ep.function.expressions.iter() {
                    if let naga::Expression::AccessIndex { base, index } = *expression
                        && base == handle
                    {
                        member_accesses += 1;
                        if function_info[access].ref_count > 0
                            && let Some(Binding::Location { location, .. }) =
                                members[index as usize].binding
                        {
                            locations.insert(location);
                        }
                    }
                }
                // A whole-struct use (for example, an argument to a helper) may consume any
                // member. Retain every declared location unless member accesses account for
                // all references to the entry-point argument.
                if function_info[handle].ref_count > member_accesses {
                    for member in members {
                        if let Some(Binding::Location { location, .. }) = member.binding {
                            locations.insert(location);
                        }
                    }
                }
            }
        }
    }
    locations.into_iter().collect()
}

/// Baseline WebGPU capabilities permitted during Naga validation.
/// `SHADER_FLOAT16_IN_FLOAT32` enables core WGSL `pack2x16float`/`unpack2x16float`
/// built-ins (no `enable f16;` extension required in WebGPU), `CUBE_ARRAY_TEXTURES`
/// enables core WebGPU 1.0 `texture_cube_array`/`texture_depth_cube_array` types, and
/// `MULTISAMPLED_SHADING` enables core WebGPU 1.0 `@builtin(sample_index)` / `@builtin(sample_mask)`.
pub(super) const BASELINE_WEBGPU_CAPABILITIES: Capabilities = Capabilities::SHADER_FLOAT16_IN_FLOAT32
    .union(Capabilities::CUBE_ARRAY_TEXTURES)
    .union(Capabilities::MULTISAMPLED_SHADING);

/// Strip temporary Naga-validation stub definitions for runtime-owned RT prelude helpers
/// (`fn pg6_load32_stub(...) { ... }` and `fn pg6_bvh_intersect(...) { ... }`) from emitted WGSL
/// and rewrite `pg6_load32_stub(` call sites to `pg6_load32(`.
pub(super) fn strip_rt_prelude_stubs(wgsl: &str) -> String {
    const STUB_PREFIXES: &[&str] = &["fn pg6_load32_stub(", "fn pg6_bvh_intersect("];
    strip_stub_definitions(wgsl, STUB_PREFIXES).replace("pg6_load32_stub(", "pg6_load32(")
}

/// Remove module-scope `fn` definitions starting with one of `stub_prefixes` (comments kept).
pub(super) fn strip_stub_definitions(wgsl: &str, stub_prefixes: &[&str]) -> String {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut block_comment_depth = 0usize;

    while i < len {
        if block_comment_depth > 0 {
            if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                block_comment_depth += 1;
                out.push_str("/*");
                i += 2;
            } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                block_comment_depth -= 1;
                out.push_str("*/");
                i += 2;
            } else {
                let ch = wgsl[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&wgsl[start..i]);
            continue;
        }
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            block_comment_depth = 1;
            out.push_str("/*");
            i += 2;
            continue;
        }

        if brace_depth == 0
            && (i == 0
                || matches!(bytes[i - 1], b'\n' | b'\r' | b' ' | b'\t'))
            && stub_prefixes.iter().any(|p| wgsl[i..].starts_with(p))
        {
            let mut j = i;
            while j < len && bytes[j] != b'{' {
                j += 1;
            }
            if j < len && bytes[j] == b'{' {
                let mut depth = 1usize;
                j += 1;
                while j < len && depth > 0 {
                    if bytes[j] == b'{' {
                        depth += 1;
                    } else if bytes[j] == b'}' {
                        depth -= 1;
                    }
                    j += 1;
                }
                while j < len && matches!(bytes[j], b'\r' | b'\n') {
                    j += 1;
                }
                i = j;
                continue;
            }
        }

        if bytes[i] == b'{' {
            brace_depth += 1;
        } else if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
        }
        let ch = wgsl[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Translate a raw little-endian AMD RDNA2 (GFX10.3 / Scarlett) shader binary into
/// a complete, Naga-validated WebGPU WGSL module.
///
/// Never panics on empty, truncated, misaligned, or arbitrary input byte slices.
pub fn translate_rdna2_to_wgsl(
    bytes: &[u8],
    options: &Rdna2TranslateOptions,
) -> Result<Rdna2WgslOutput, Rdna2TranslateError> {
    let instructions = decode_program(bytes);
    let summary = analyze_instructions(bytes, &instructions);
    let mut plan = plan_program(bytes, &summary, &instructions, options);
    let dyn_plan = if options.dyn_heap { super::dyn_heap::plan_dyn_heap(&plan) } else { None };
    if dyn_plan.is_some() {
        let active = &instructions[..plan.active_inst_count];
        super::dyn_heap::reserve_dyn_sgprs(&mut plan, active);
    }
    let active = &instructions[..plan.active_inst_count];
    if plan.stage == ShaderStage::Compute
        && plan.uses_lds
        && let Some(hw_lds_bytes) = options
            .fssm_meta
            .as_ref()
            .and_then(|m| m.cs_pgm_rsrc2)
            .and_then(super::lds_extended::rsrc2_lds_size_bytes)
    {
        plan.lds_dwords = super::lds_extended::compute_lds_dwords_with_hw_hint(
            active,
            plan.uses_lds,
            plan.uses_wave_lds,
            Some(hw_lds_bytes),
        );
    }
    let cfg = ControlFlowGraph::from_instructions(active);
    let dynamic_rodata_plan =
        super::rodata_pool::prepare_dynamic_rodata_const_luts(bytes, active, &cfg, &mut plan);

    let mut emitter = IrEmitter::new(&plan);
    emitter.dyn_heap = dyn_plan;
    let dynamic_rodata_ctx = dynamic_rodata_plan.map(|p| p.bind_emitter(&mut emitter));
    let real_block_count = cfg.blocks.iter().filter(|b| !b.synthetic_exit).count();
    let has_branch = active.iter().any(|inst| {
        matches!(inst.detail, Rdna2Detail::Sopp { op, .. } if BranchKind::from_sopp_op(op).is_some())
    });
    if real_block_count <= 1 && !has_branch {
        // Fast path: straight-line program.
        for (inst_idx, inst) in active.iter().enumerate() {
            emitter.translate_instruction(inst_idx, inst);
        }
    } else {
        // Lift SOPP branches into structured WGSL control flow (if / loop / bounded
        // dispatcher). Every register is a function-scope `var` declared up front.
        emitter.structured_cf = true;
        let tree = structure_cfg(&cfg);
        emitter.lower_structured(&tree, &cfg, active);
    }

    let entry_point = plan.entry_point.clone();
    let dyn_plan = emitter.dyn_heap.take();
    let (
        mut module,
        translated_op_count,
        unsupported_op_count,
        unsupported_comments,
        mut note_comments,
        mut bindings,
        atomic_only_slots,
        bounded_only_stex_slots,
        cbv_merged_into_storage,
        uniform_promoted_to_storage,
    ) = emitter.finish(entry_point.clone());

    if let Some(ctx) = dynamic_rodata_ctx {
        ctx.rewrite_module(bytes, &mut module);
    }

    // Pre-ir_opt duplicate-binding folding (#2382): collapse identical canonical globals before
    // `optimize_module` so read-only global load CSE sees identical `GlobalVariable` handles
    // without prematurely spilling uniforms or pruning preserve-slots before dead-branch folding.
    let pre_opt_dedup = deduplicate_module_bindings(&mut module, &mut bindings);

    let has_compute_s_barrier = plan.stage == ShaderStage::Compute
        && active
            .iter()
            .any(|inst| matches!(inst.detail, Rdna2Detail::Sopp { op: 0x0A, .. }));
    let mut barriers_split = 0;
    let mut barriers_dropped = 0;

    // Hoist paired branch barriers BEFORE `optimize_module` while cross-instruction register
    // values still live in function-scope `LocalVariable`s so `local_forward`/`cse` optimize each
    // split arm cleanly without introducing cross-branch SSA dependencies.
    if has_compute_s_barrier {
        let mut candidate = module.clone();
        let split = crate::wave_emul::split_paired_branch_barriers(&mut candidate);
        if split > 0 && naga_module_validates(&candidate) {
            module = candidate;
            barriers_split += split;
        }
    }

    // Post-lowering Naga IR optimization (#2137, #2164, #2178): cancel identity/round-trip
    // bitcasts, fold pure constants/identities/dead branches, forward intra-block local loads,
    // CSE pure expressions and read-only global loads, and trim dead temps/emits prior to
    // post-opt binding compaction, Naga validation, and WGSL emission.
    let ir_opt = optimize_module_with_config(&mut module, &options.bisect.ir_opt);

    // Post-ir_opt binding compaction (#2110, #2340, #2382): prune every `@group/@binding` global
    // unreferenced after lowering OR after `ir_opt` dead-branch/dead-local/constant folding,
    // fold any remaining duplicate canonical bindings, re-trigger uniform -> `read-only-storage`
    // spillover using any freed storage-buffer headroom, and trim excess speculative
    // `BoundedIndexed` storage-texture dispatch arms only if live storage textures still > 8.
    let limits = StageBindingLimits::webgpu_d3d12();
    let (mut binding_pack, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        plan.rt_arena,
        plan.mesh_output.is_some(),
        &atomic_only_slots,
        limits,
    );
    // #3378: `ro_pack.direct` encodes `RO_DIRECT_FLAG` in the MSB of `hdr[2*s+1]` and routes
    // direct slots through `pg6_ro_direct_*`; `ro_hoist`/`ro_opt` assume flat `pg6_ro_pack`
    // directory entries and would clobber direct reads, so skip them whenever `direct` is non-empty.
    if ro_pack.as_ref().is_some_and(|rp| rp.direct.is_empty())
        && !options.bisect.ir_opt.disable_all
    {
        let _ro_hoist =
            crate::binding_pack_ro_hoist::hoist_ro_pack_directory_and_dedup_const_reads(
                &mut module,
            );
        let _ro_opt = crate::binding_pack_ro_opt::optimize_ro_pack_calls(&mut module);
    }
    binding_pack.dead_bindings_pruned += trim_speculative_bounded_storage_textures(
        &mut module,
        &mut bindings,
        &bounded_only_stex_slots,
        limits,
    );
    binding_pack.duplicate_bindings_folded += plan.duplicate_bindings_folded + pre_opt_dedup;
    binding_pack.cbv_merged_into_storage += cbv_merged_into_storage;
    binding_pack.uniform_promoted_to_storage += uniform_promoted_to_storage;
    validate_emitted_bindings(&bindings, plan.stage)?;
    let dyn_heap = dyn_plan.as_ref().and_then(|d| d.stage_block());
    if dyn_heap.is_some() {
        if !super::dyn_heap::fits_limits(&bindings, limits) {
            let fallback = Rdna2TranslateOptions { dyn_heap: false, ..options.clone() };
            return translate_rdna2_to_wgsl(bytes, &fallback);
        }
        bindings.extend(super::dyn_heap::dyn_heap_bindings());
    }

    // ROADMAP N2 (#3380): a mesh stage reads its raw root SRVs far past mostly 16-byte aligned root
    // VAs; reading past the view's word phase lets the runtime bind them 256-byte aligned and share
    // one window between VAs (`decode_root_view_phase`).
    let mut mesh_output = plan.mesh_output;
    if let Some(mo) = mesh_output.as_mut() {
        mo.root_len_phase = crate::binding_pack::decode_root_view_phase(&mut module, &bindings);
    }

    // Naga does not enforce WGSL's barrier uniformity rule (Tint does, at pipeline creation).
    // Retry paired branch barrier hoisting in case `ir_opt` dead-branch folding unlocked a pair,
    // then prove the rest uniform.
    if has_compute_s_barrier {
        let mut candidate = module.clone();
        let split = crate::wave_emul::split_paired_branch_barriers(&mut candidate);
        if split > 0 && naga_module_validates(&candidate) {
            module = candidate;
            barriers_split += split;
        }
        // A branch on an LDS word broadcast after a barrier is uniform once that word is read
        // with `workgroupUniformLoad`; keep the rewrite only when it proves more barriers.
        if !crate::wave_emul::barriers_are_workgroup_uniform(&module) {
            let mut candidate = module.clone();
            if crate::wave_emul::uniformize_fresh_workgroup_loads(&mut candidate) > 0
                && crate::wave_emul::unproven_barrier_count(&candidate, naga::Barrier::STORAGE)
                    < crate::wave_emul::unproven_barrier_count(&module, naga::Barrier::STORAGE)
                && naga_module_validates(&candidate)
            {
                module = candidate;
            }
        }
        if !crate::wave_emul::barriers_are_workgroup_uniform(&module) {
            if options.strict_barrier_uniformity {
                return Err(Rdna2TranslateError::NagaValidation(
                    "s_barrier is in control flow not proven workgroup-uniform".into(),
                ));
            }
            // Default: keep main's behaviour for the unproven `s_barrier`s (drop them so the
            // WGSL still passes Tint's uniformity analysis) and report the count.
            barriers_dropped =
                crate::wave_emul::drop_unproven_barriers(&mut module, naga::Barrier::STORAGE);
            if barriers_dropped > 0 {
                note_comments.push(format!(
                    "// warning: {barriers_dropped} s_barrier(s) skipped: control flow not proven workgroup-uniform"
                ));
            }
        }
    }

    // Procedural D3D_PRIMITIVE_TOPOLOGY_RECTLIST expansion (#663): wrap 3-vertex procedural
    // rect-list vertex shaders into a 6-vertex 2-triangle quad expansion entry point.
    let rect_list_expanded = if options.expand_rect_list
        && plan.stage == ShaderStage::Vertex
        && plan.mesh_output.is_none()
        && plan.vertex_input_mode == VertexInputMode::VertexIndex
    {
        expand_rectlist_vertex_shader(&mut module, &entry_point)
    } else {
        false
    };

    // Browser packs: Tint already bounds every runtime-sized array index (#2419).
    if options.tint_robust_indexing && !options.bisect.ir_opt.disable_all {
        crate::ir_opt::drop_tint_redundant_index_clamps(&mut module);
    }

    // Guarantee zero non-finite/unsafe `f32` literals (`NaN`, `±Inf`, `-0.0`, subnormals,
    // `>= 3.4e38`) and zero Tint-rejected const-eval `bitcast<f32>(...)` / `unpack2x16float(...)`
    // expressions reach WGSL emission.
    sanitize_module_float_literals_and_const_bitcasts(&mut module);

    // Spill deeply nested inline expression trees to `let` temporaries so emitted WGSL stays
    // well below Dawn Tint's 128-open-bracket parser recursion limit (and Naga's frontend cap).
    flatten_module_deep_expressions(&mut module);

    // Tint lowers each `||` / `&&` to an `if` plus a `bool` var; `|` / `&` stay flat (#2419).
    lower_module_logical_ops_to_bitwise(&mut module);

    let uses_subgroups = module_uses_subgroups(&module);

    // Unconditional Naga validation against baseline WebGPU capabilities (plus `SUBGROUP` when
    // `WaveEmulMode::Subgroups` emitted hardware subgroup operations), paired with strict WGSL
    // lexical-scope validation (catching cross-block SSA leaks that Naga 30's validator misses).
    let module_info = webgpu_validator(uses_subgroups)
        .validate(&module)
        .map_err(|err| Rdna2TranslateError::NagaValidation(err.emit_to_string("")))?;
    validate_module_expression_scopes(&module)
        .map_err(Rdna2TranslateError::NagaValidation)?;

    let raw_wgsl_body = naga::back::wgsl::write_string(
        &module,
        &module_info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .map_err(|err| Rdna2TranslateError::WgslEmit(err.to_string()))?;
    let wgsl_body = if plan.rt_arena {
        strip_rt_prelude_stubs(&raw_wgsl_body)
    } else {
        raw_wgsl_body
    };
    let wgsl_body = if dyn_heap.is_some() {
        super::dyn_heap::finish_dyn_heap_wgsl(&wgsl_body)
    } else {
        wgsl_body
    };

    // Prepend strictly sanitized WGSL header & graceful fallback opcode comments.
    let mut raw_wgsl = String::with_capacity(wgsl_body.len() + 256);
    let _ = writeln!(
        raw_wgsl,
        "// Translated from AMD RDNA2 (GFX10.3) by playgta6-shaders"
    );
    let _ = writeln!(
        raw_wgsl,
        "// hash: {} | stage: {} | translated_ops: {} | unsupported_ops: {}",
        format_shader_hash(summary.fnv1a_hash),
        plan.stage.as_str(),
        translated_op_count,
        unsupported_op_count
    );
    for comment in unsupported_comments.iter().chain(note_comments.iter()) {
        let single_line = comment.replace(['\r', '\n'], " ");
        let _ = writeln!(raw_wgsl, "{single_line}");
    }
    if uses_subgroups {
        raw_wgsl.push_str(WGSL_SUBGROUPS_ENABLE);
        raw_wgsl.push_str("diagnostic(off, subgroup_uniformity);\n");
    }
    raw_wgsl.push('\n');
    raw_wgsl.push_str(&wgsl_body);

    // Compact post-Naga indentation/blank lines, normalize line endings to LF, compact Naga's
    // anonymous `_e<digits>` temp names into shorter collision-free WGSL identifiers, optionally
    // minify browser-pack WGSL BEFORE validation (#3378), and enforce unconditional structural +
    // Naga WGSL round-trip validation in both debug and release builds.
    let compacted = compact_wgsl_temp_names(&compact_wgsl_whitespace(&raw_wgsl));
    let wgsl = if options.tint_robust_indexing && !options.bisect.no_wgsl_minify {
        super::wgsl_minify::minify_wgsl_for_pack(&compacted)
    } else {
        compacted
    };
    validate_emitted_wgsl_structure_with_options(&wgsl, &entry_point, uses_subgroups)?;

    // Unconditionally round-trip parse & validate the final WGSL text (including comments and
    // minification) via `naga::front::wgsl::parse_str` in all builds (#3378). For `rt_arena`
    // shaders, prepend the runtime-owned v1 RT prelude before parsing, matching runtime behavior.
    {
        const TEST_RT_PRELUDE_V1: &str = r#"// pg6 runtime prelude, version 1 (rt_bvh.h kPreludeVersion). Group 3, bindings 16-21: contract C3.
@group(3) @binding(16) var<storage, read_write> pg6_arena0: array<u32>;
@group(3) @binding(17) var<storage, read_write> pg6_arena1: array<u32>;
@group(3) @binding(18) var<storage, read_write> pg6_arena2: array<u32>;
@group(3) @binding(19) var<storage, read_write> pg6_arena3: array<u32>;
@group(3) @binding(20) var<storage, read> pg6_arena_dir: array<u32>;
@group(3) @binding(21) var<storage, read_write> pg6_rt_stats: array<atomic<u32>>;

fn pg6_load32(addr: vec2<u32>) -> u32 {
    let page = (addr.x >> 16u) | ((addr.y & 0xffu) << 16u);
    let t = pg6_arena_dir[page >> 12u];
    if (t == 0u) {
        atomicAdd(&pg6_rt_stats[0], 1u);
        return 0u;
    }
    let e = pg6_arena_dir[4096u + (t - 1u) * 4096u + (page & 0xfffu)];
    if ((e & 0x80000000u) == 0u) {
        atomicAdd(&pg6_rt_stats[0], 1u);
        return 0u;
    }
    let w = (e & 0x1fffffffu) * 16384u + ((addr.x & 0xffffu) >> 2u);
    switch ((e >> 29u) & 3u) {
        case 0u: { return pg6_arena0[w]; }
        case 1u: { return pg6_arena1[w]; }
        case 2u: { return pg6_arena2[w]; }
        default: { return pg6_arena3[w]; }
    }
}

fn pg6_add40(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    var carry = 0u;
    if (lo < a.x) { carry = 1u; }
    return vec2<u32>(lo, (a.y + b.y + carry) & 0xffu);
}

fn pg6_addr_off(a: vec2<u32>, off: u32) -> vec2<u32> {
    return pg6_add40(a, vec2<u32>(off, 0u));
}

fn pg6_f(a: vec2<u32>, off: u32) -> f32 {
    return bitcast<f32>(pg6_load32(pg6_addr_off(a, off)));
}

fn pg6_slab(mn: vec3<f32>, mx: vec3<f32>, o: vec3<f32>, inv: vec3<f32>, extent: f32) -> vec2<f32> {
    var lo = 0.0;
    var hi = extent;
    for (var a = 0u; a < 3u; a = a + 1u) {
        if (mn[a] > mx[a]) {
            return vec2<f32>(0.0, 0.0);
        }
        let t0 = (mn[a] - o[a]) * inv[a];
        let t1 = (mx[a] - o[a]) * inv[a];
        if (t0 != t0 || t1 != t1) {
            continue;
        }
        var a0 = t1;
        var a1 = t0;
        if (t0 < t1) {
            a0 = t0;
            a1 = t1;
        }
        if (a0 > lo) { lo = a0; }
        if (a1 < hi) { hi = a1; }
    }
    if (lo <= hi) {
        return vec2<f32>(1.0, lo);
    }
    return vec2<f32>(0.0, 0.0);
}

fn pg6_tri_miss() -> vec4<u32> {
    return vec4<u32>(0x7f800000u, 0x3f800000u, 0u, 0u);
}

fn pg6_vec_nan(v: vec3<f32>) -> bool {
    return v.x != v.x || v.y != v.y || v.z != v.z;
}

fn pg6_triangle(addr: vec2<u32>, kind: u32, o: vec3<f32>, d: vec3<f32>) -> vec4<u32> {
    var vi = vec3<u32>(0u, 1u, 2u);
    if (kind == 1u) { vi = vec3<u32>(1u, 3u, 2u); }
    if (kind == 2u) { vi = vec3<u32>(2u, 3u, 4u); }
    if (kind == 3u) { vi = vec3<u32>(2u, 4u, 0u); }
    var v: array<vec3<f32>, 3>;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let b = vi[i] * 12u;
        v[i] = vec3<f32>(pg6_f(addr, b), pg6_f(addr, b + 4u), pg6_f(addr, b + 8u)) - o;
    }
    var kz = 0u;
    var az = abs(d.x);
    if (abs(d.y) > az) { kz = 1u; az = abs(d.y); }
    if (abs(d.z) > az) { kz = 2u; }
    let dz = d[kz];
    if (dz == 0.0) {
        return pg6_tri_miss();
    }
    var kx = (kz + 1u) % 3u;
    var ky = (kx + 1u) % 3u;
    if (dz < 0.0) {
        let t = kx;
        kx = ky;
        ky = t;
    }
    let sx = d[kx] / dz;
    let sy = d[ky] / dz;
    let sz = 1.0 / dz;
    var px: array<f32, 3>;
    var py: array<f32, 3>;
    var pz: array<f32, 3>;
    for (var i = 0u; i < 3u; i = i + 1u) {
        px[i] = v[i][kx] - sx * v[i][kz];
        py[i] = v[i][ky] - sy * v[i][kz];
        pz[i] = sz * v[i][kz];
    }
    let u = px[2] * py[1] - py[2] * px[1];
    let vv = px[0] * py[2] - py[0] * px[2];
    let w = px[1] * py[0] - py[1] * px[0];
    if ((u < 0.0 || vv < 0.0 || w < 0.0) && (u > 0.0 || vv > 0.0 || w > 0.0)) {
        return pg6_tri_miss();
    }
    let det = u + vv + w;
    let t_num = u * pz[0] + vv * pz[1] + w * pz[2];
    if (det == 0.0 || det != det || t_num != t_num || u != u || vv != vv || w != w) {
        return pg6_tri_miss();
    }
    let sel = (pg6_load32(pg6_addr_off(addr, 60u)) >> (8u * kind)) & 0xffu;
    var wt = array<f32, 4>(u, vv, w, 0.0);
    return vec4<u32>(bitcast<u32>(t_num), bitcast<u32>(det), bitcast<u32>(wt[sel & 3u]),
                     bitcast<u32>(wt[(sel >> 2u) & 3u]));
}

fn pg6_bvh_intersect(desc: vec4<u32>, node: vec2<u32>, extent: f32, origin: vec3<f32>, dir: vec3<f32>,
                     inv_dir: vec3<f32>) -> vec4<u32> {
    let kind = node.x & 7u;
    if (kind >= 6u) {
        return pg6_tri_miss();
    }
    let nan_ray = extent != extent || pg6_vec_nan(origin) || pg6_vec_nan(dir) || pg6_vec_nan(inv_dir);
    let base = vec2<u32>(desc.x << 8u, ((desc.y & 0xffu) << 8u) | (desc.x >> 24u));
    let idx = vec2<u32>((node.x >> 3u) | (node.y << 29u), node.y >> 3u);
    let off = vec2<u32>(idx.x << 6u, (idx.y << 6u) | (idx.x >> 26u));
    let addr = pg6_add40(base, off);
    if (kind < 4u) {
        if (nan_ray) {
            return pg6_tri_miss();
        }
        return pg6_triangle(addr, kind, origin, dir);
    }
    if (nan_ray) {
        return vec4<u32>(0xffffffffu);
    }
    var ptr: array<u32, 4>;
    var key: array<f32, 4>;
    var hit: array<bool, 4>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        ptr[i] = pg6_load32(pg6_addr_off(addr, 4u * i));
        var mn: vec3<f32>;
        var mx: vec3<f32>;
        if (kind == 5u) {
            let b = 16u + 24u * i;
            mn = vec3<f32>(pg6_f(addr, b), pg6_f(addr, b + 4u), pg6_f(addr, b + 8u));
            mx = vec3<f32>(pg6_f(addr, b + 12u), pg6_f(addr, b + 16u), pg6_f(addr, b + 20u));
        } else {
            let b = 16u + 12u * i;
            let a = unpack2x16float(pg6_load32(pg6_addr_off(addr, b)));
            let bb = unpack2x16float(pg6_load32(pg6_addr_off(addr, b + 4u)));
            let c = unpack2x16float(pg6_load32(pg6_addr_off(addr, b + 8u)));
            mn = vec3<f32>(a.x, a.y, bb.x);
            mx = vec3<f32>(bb.y, c.x, c.y);
        }
        key[i] = 0.0;
        hit[i] = false;
        if (ptr[i] != 0xffffffffu) {
            let s = pg6_slab(mn, mx, origin, inv_dir, extent);
            hit[i] = s.x > 0.5;
            key[i] = s.y;
        }
    }
    var out = vec4<u32>(0xffffffffu);
    let sort = (desc.y >> 31u) != 0u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (!hit[i]) {
            continue;
        }
        var rank = i;
        if (sort) {
            rank = 0u;
            for (var j = 0u; j < 4u; j = j + 1u) {
                if (hit[j] && (key[j] < key[i] || (key[j] == key[i] && j < i))) {
                    rank = rank + 1u;
                }
            }
        }
        out[rank] = ptr[i];
    }
    return out;
}
"#;
        let stripped: String;
        let wgsl_for_naga = if uses_subgroups {
            // Naga 30's WGSL frontend parses subgroup builtins directly but rejects the
            // `enable subgroups;` and `diagnostic(off, subgroup_uniformity);` directives;
            // strip them solely for Naga round-trip validation.
            stripped = wgsl
                .replacen(WGSL_SUBGROUPS_ENABLE, "", 1)
                .replacen("diagnostic(off, subgroup_uniformity);\n", "", 1);
            &stripped
        } else {
            &wgsl
        };
        let combined: String;
        let parse_src = if plan.rt_arena {
            combined = format!("{TEST_RT_PRELUDE_V1}\n{wgsl_for_naga}");
            &combined
        } else {
            wgsl_for_naga
        };
        let reparsed = naga::front::wgsl::parse_str(parse_src)
            .map_err(|err| Rdna2TranslateError::WgslParse(err.emit_to_string(parse_src)))?;
        webgpu_validator(uses_subgroups)
            .validate(&reparsed)
            .map_err(|err| Rdna2TranslateError::NagaValidation(err.emit_to_string(parse_src)))?;
    }

    let output_locations: Vec<u32> = match plan.stage {
        ShaderStage::Vertex => plan.vs_params.iter().map(|&p| u32::from(p)).collect(),
        ShaderStage::Fragment => plan.ps_mrts.iter().map(|&m| u32::from(m)).collect(),
        ShaderStage::Compute => {
            if plan.mesh_output.is_some() {
                plan.vs_params.iter().map(|&p| u32::from(p)).collect()
            } else {
                Vec::new()
            }
        }
    };

    let surviving_cbv_vec4_count = bindings
        .iter()
        .filter(|b| b.kind == "uniform")
        .filter_map(|b| b.min_binding_size_bytes.map(|bytes| bytes / 16))
        .max()
        .unwrap_or(0);
    let binding_summary = Rdna2BindingSummary {
        has_cbv: bindings.iter().any(|b| b.kind == "uniform"),
        cbv_vec4_count: surviving_cbv_vec4_count,
        has_texture_2d: bindings.iter().any(|b| {
            matches!(
                b.kind,
                "texture"
                    | "texture_1d"
                    | "texture_2d"
                    | "texture_2d_array"
                    | "texture_3d"
                    | "texture_cube"
                    | "texture_cube_array"
                    | "texture_depth_2d"
                    | "texture_depth_2d_array"
                    | "texture_depth_cube"
                    | "texture_depth_cube_array"
                    | "texture_multisampled_2d"
                    | "texture_depth_multisampled_2d"
            )
        }),
        has_sampler: bindings
            .iter()
            .any(|b| matches!(b.kind, "sampler" | "sampler_comparison")),
        has_storage_buffer: bindings
            .iter()
            .any(|b| matches!(b.kind, "storage" | "read-only-storage")),
        has_storage_texture: bindings.iter().any(|b| b.kind == "storage-texture"),
        has_lds: plan.uses_lds,
        vertex_input_mode: plan.vertex_input_mode.as_str().to_string(),
        fragment_input_locations: plan.frag_attrs.iter().map(|&a| u32::from(a)).collect(),
        output_locations,
        exports_position: plan.stage == ShaderStage::Vertex || plan.mesh_output.is_some(),
        exports_depth: plan.stage == ShaderStage::Fragment && plan.ps_exports_depth,
    };

    let mut vertex_inputs: Vec<WgslVertexInputInfo> = if plan.stage == ShaderStage::Vertex
        && plan.vertex_input_mode == VertexInputMode::Attributes
    {
        plan.vertex_attrs
            .iter()
            .filter_map(|attr| {
                attr.byte_offset.map(|byte_offset| WgslVertexInputInfo {
                    location: attr.location,
                    vb_slot: attr.vb_slot,
                    byte_offset: u32::from(byte_offset),
                    components: attr.components,
                    component_type: attr.component_type,
                    fetch_format: attr.fetch_format,
                    positional: attr.positional,
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    vertex_inputs.sort_by_key(|v| (v.location, v.vb_slot, v.byte_offset));

    let vs_outputs = if plan.stage == ShaderStage::Vertex {
        options
            .fssm_meta
            .as_ref()
            .map(|m| m.vs_outputs.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let ps_inputs = if plan.stage == ShaderStage::Fragment {
        options
            .fssm_meta
            .as_ref()
            .map(|m| m.ps_inputs.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let address_sources = collect_rt_address_sources(active, &cfg, &plan);

    Ok(Rdna2WgslOutput {
        wgsl,
        stage: plan.stage,
        entry_point,
        hash_fnv1a64: summary.fnv1a_hash,
        translated_op_count,
        unsupported_op_count,
        naga_validated: true,
        bindings,
        vertex_inputs,
        vs_outputs,
        ps_inputs,
        mesh_output,
        rt_arena: plan.rt_arena,
        address_sources,
        ro_pack,
        st_spill,
        dyn_heap,
        rt_prelude_version: if plan.rt_arena {
            Some(RT_PRELUDE_VERSION)
        } else {
            None
        },
        bvh_ops: plan.bvh_ops,
        raw_address: plan.raw_address,
        atomic64: plan.atomic64,
        uses_subgroups,
        rect_list_expanded,
        binding_summary,
        active_fragment_input_locations: used_fragment_input_locations(&module, &module_info),
        binding_pack,
        ir_opt,
        barriers_split,
        barriers_dropped,
    })
}

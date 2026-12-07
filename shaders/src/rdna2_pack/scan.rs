use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::convert::{ShaderStage, fnv1a_64};
use crate::dxil_reflect::sanitize_source_path;
use crate::rdna2_to_wgsl::{Rdna2StageOverride, parse_fssm_stage_metadata};

use super::batch::matches_only_hashes;
use super::types::{
    Rdna2BlobInput, Rdna2FilenameHint, Rdna2PackError, SUPPORTED_RDNA2_EXTENSIONS,
};

/// Returns `true` if `path` has a supported RDNA2 shader blob extension
/// (`bin`, `rdna2`, or `shader`, ASCII case-insensitive).
pub fn is_supported_rdna2_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            SUPPORTED_RDNA2_EXTENSIONS
                .iter()
                .any(|allowed| ext.eq_ignore_ascii_case(allowed))
        })
}

fn parse_stage_token(token: &str) -> Option<Rdna2StageOverride> {
    if token.eq_ignore_ascii_case("vs") || token.eq_ignore_ascii_case("vertex") {
        Some(Rdna2StageOverride::Vertex)
    } else if token.eq_ignore_ascii_case("ps")
        || token.eq_ignore_ascii_case("fs")
        || token.eq_ignore_ascii_case("pixel")
        || token.eq_ignore_ascii_case("fragment")
    {
        Some(Rdna2StageOverride::Pixel)
    } else if token.eq_ignore_ascii_case("cs") || token.eq_ignore_ascii_case("compute") {
        Some(Rdna2StageOverride::Compute)
    } else if token.eq_ignore_ascii_case("ms")
        || token.eq_ignore_ascii_case("mesh")
        || token.eq_ignore_ascii_case("meshshader")
    {
        Some(Rdna2StageOverride::Mesh)
    } else {
        None
    }
}

fn parse_exact_hex_u64(token: &str) -> Option<u64> {
    let hex = token
        .strip_prefix("0x")
        .or_else(|| token.strip_prefix("0X"))
        .unwrap_or(token);
    if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Parse an ordered, deduplicated list of 64-bit shader hashes from newline-delimited text.
///
/// Each non-empty line (after stripping `#` comments and surrounding whitespace) must contain
/// a single 16-hex-digit 64-bit hash with an optional `0x` / `0X` prefix (ASCII
/// case-insensitive). Blank lines and `#` comment lines are ignored. Duplicate hashes preserve
/// their first-seen priority order.
pub fn parse_priority_hashes(text: &str) -> Result<Vec<u64>, Rdna2PackError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut hashes: Vec<u64> = Vec::new();
    let mut seen: BTreeSet<u64> = BTreeSet::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_num = idx + 1;
        let without_comment = raw_line.split('#').next().unwrap_or("");
        let token = without_comment.trim();
        if token.is_empty() {
            continue;
        }
        let Some(hash) = parse_exact_hex_u64(token) else {
            let preview: String = token.chars().take(64).collect();
            return Err(Rdna2PackError::InvalidPriorityHashes(format!(
                "line {line_num}: invalid 64-bit hex hash '{preview}' (expected 16 hex digits with optional '0x' prefix)"
            )));
        };
        if seen.insert(hash) {
            hashes.push(hash);
        }
    }

    Ok(hashes)
}

/// Read and parse a `--priority-hashes` file from disk via [`parse_priority_hashes`].
pub fn load_priority_hashes_file(path: &Path) -> Result<Vec<u64>, Rdna2PackError> {
    let label = sanitize_source_path(path, None);
    let meta = fs::metadata(path).map_err(|_| {
        Rdna2PackError::InvalidPriorityHashes(format!(
            "priority hashes file '{label}' does not exist or is unreadable"
        ))
    })?;
    if !meta.is_file() {
        return Err(Rdna2PackError::InvalidPriorityHashes(format!(
            "priority hashes path '{label}' is not a regular file"
        )));
    }
    let text = fs::read_to_string(path).map_err(|err| {
        Rdna2PackError::Io(format!(
            "failed to read priority hashes file '{label}': {}",
            err.kind()
        ))
    })?;
    parse_priority_hashes(&text)
}

/// Parse optional pipeline stage and 64-bit hex hash hints from a shader blob filename.
///
/// Supported patterns include:
/// * `vs_<16hex>.rdna2`, `ps_<16hex>.rdna2`, `cs_<16hex>.rdna2`
/// * `vs_0x<16hex>.bin`, `fs_<16hex>.shader`, `vertex-<16hex>.bin`
/// * `<16hex>.bin`, `0x<16hex>.rdna2`
/// * `<16hex>_ps.rdna2`, `splash_vs.bin`, `vs_splash_<16hex>.bin`
///
/// Any unrecognized name gracefully returns `Rdna2StageOverride::Auto` and `hash: None`.
pub fn parse_filename_hint(name: &str) -> Rdna2FilenameHint {
    let basename = name
        .rsplit(['/', '\\'])
        .find(|part| !part.is_empty())
        .unwrap_or("");
    if basename.is_empty() {
        return Rdna2FilenameHint::default();
    }

    let stem = match basename.rsplit_once('.') {
        Some((prefix, _ext)) if !prefix.is_empty() => prefix,
        Some(_) => return Rdna2FilenameHint::default(),
        None => basename,
    };

    let parts: Vec<&str> = stem
        .split(['_', '-', '.'])
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty() {
        return Rdna2FilenameHint::default();
    }

    let (stage, remaining): (Rdna2StageOverride, &[&str]) =
        if let Some(s) = parse_stage_token(parts[0]) {
            (s, &parts[1..])
        } else if parts.len() >= 2
            && parts[parts.len() - 2].eq_ignore_ascii_case("mesh")
            && parts[parts.len() - 1].eq_ignore_ascii_case("shader")
        {
            (Rdna2StageOverride::Mesh, &parts[..parts.len() - 2])
        } else if let Some(s) = parse_stage_token(parts[parts.len() - 1]) {
            (s, &parts[..parts.len() - 1])
        } else {
            (Rdna2StageOverride::Auto, &parts[..])
        };

    let hash = match remaining {
        [] => None,
        [single] => parse_exact_hex_u64(single),
        many => many
            .last()
            .and_then(|tok| parse_exact_hex_u64(tok))
            .or_else(|| many.first().and_then(|tok| parse_exact_hex_u64(tok))),
    };

    Rdna2FilenameHint { stage, hash }
}

pub(super) fn stage_to_override(stage: ShaderStage, is_mesh: bool) -> Rdna2StageOverride {
    if is_mesh {
        return Rdna2StageOverride::Mesh;
    }
    match stage {
        ShaderStage::Vertex => Rdna2StageOverride::Vertex,
        ShaderStage::Fragment => Rdna2StageOverride::Pixel,
        ShaderStage::Compute => Rdna2StageOverride::Compute,
    }
}

pub(super) fn override_to_stage(stage: Rdna2StageOverride) -> Option<ShaderStage> {
    match stage {
        Rdna2StageOverride::Auto => None,
        Rdna2StageOverride::Vertex => Some(ShaderStage::Vertex),
        Rdna2StageOverride::Pixel => Some(ShaderStage::Fragment),
        Rdna2StageOverride::Compute | Rdna2StageOverride::Mesh => Some(ShaderStage::Compute),
    }
}

pub(super) const fn stage_override_key(stage: Rdna2StageOverride) -> u8 {
    match stage {
        Rdna2StageOverride::Auto => 0,
        Rdna2StageOverride::Vertex => 1,
        Rdna2StageOverride::Pixel => 2,
        Rdna2StageOverride::Compute => 3,
        Rdna2StageOverride::Mesh => 4,
    }
}

pub(super) fn parse_manifest_stage(value: &str) -> Option<(ShaderStage, bool)> {
    if value.eq_ignore_ascii_case("vertex") || value.eq_ignore_ascii_case("vs") {
        Some((ShaderStage::Vertex, false))
    } else if value.eq_ignore_ascii_case("pixel")
        || value.eq_ignore_ascii_case("fragment")
        || value.eq_ignore_ascii_case("ps")
        || value.eq_ignore_ascii_case("fs")
    {
        Some((ShaderStage::Fragment, false))
    } else if value.eq_ignore_ascii_case("compute")
        || value.eq_ignore_ascii_case("cs")
        || value.eq_ignore_ascii_case("as")
        || value.eq_ignore_ascii_case("amplification")
        || value.eq_ignore_ascii_case("amplification_shader")
        || value.eq_ignore_ascii_case("amplification-shader")
        || value.eq_ignore_ascii_case("amplificationshader")
    {
        Some((ShaderStage::Compute, false))
    } else if value.eq_ignore_ascii_case("mesh")
        || value.eq_ignore_ascii_case("ms")
        || value.eq_ignore_ascii_case("mesh_shader")
        || value.eq_ignore_ascii_case("mesh-shader")
        || value.eq_ignore_ascii_case("meshshader")
    {
        Some((ShaderStage::Compute, true))
    } else {
        None
    }
}

pub(super) fn parse_manifest_hex_u64(token: &str) -> Option<u64> {
    let hex = token
        .strip_prefix("0x")
        .or_else(|| token.strip_prefix("0X"))?;
    if hex.is_empty() || hex.len() > 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Validate that a `code_file` path from `manifest.json` is strictly relative and contains no
/// traversal (`..`), root/drive prefixes, or NUL bytes, returning a normalized relative [`PathBuf`].
pub(super) fn validate_manifest_relative_path(raw: &str) -> Result<PathBuf, Rdna2PackError> {
    if raw.is_empty() || raw.bytes().any(|b| b == 0) {
        return Err(Rdna2PackError::InvalidManifest(
            "native_stages entry has empty or invalid code_file".to_string(),
        ));
    }
    // Reject explicit leading slashes or Windows drive prefixes like `C:...` on all platforms.
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(Rdna2PackError::InvalidManifest(
            "native_stages code_file must be a relative path".to_string(),
        ));
    }
    if raw.len() >= 2 && raw.as_bytes()[0].is_ascii_alphabetic() && raw.as_bytes()[1] == b':' {
        return Err(Rdna2PackError::InvalidManifest(
            "native_stages code_file must not contain a drive prefix".to_string(),
        ));
    }

    let mut rel = PathBuf::new();
    let mut normal_segments = 0usize;
    for segment in raw.split(['/', '\\']) {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return Err(Rdna2PackError::InvalidManifest(
                "native_stages code_file must not contain parent directory traversal ('..')"
                    .to_string(),
            ));
        }
        rel.push(segment);
        normal_segments += 1;
    }
    if normal_segments == 0 {
        return Err(Rdna2PackError::InvalidManifest(
            "native_stages code_file must name a file".to_string(),
        ));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Rdna2PackError::InvalidManifest(
                    "native_stages code_file must remain within the manifest directory".to_string(),
                ));
            }
        }
    }
    Ok(rel)
}

/// Collect regular RDNA2 blob files (`*.bin`, `*.rdna2`, `*.shader`) inside `input_dir`,
/// ignoring non-files and any symlinks that resolve outside `input_dir`.
fn collect_rdna2_blob_paths(input_dir: &Path) -> Result<Vec<(String, PathBuf)>, Rdna2PackError> {
    let meta = fs::metadata(input_dir).map_err(|_| {
        Rdna2PackError::InvalidInputDir(format!(
            "directory '{}' does not exist or is unreadable",
            sanitize_source_path(input_dir, None)
        ))
    })?;
    if !meta.is_dir() {
        return Err(Rdna2PackError::InvalidInputDir(format!(
            "'{}' is not a directory",
            sanitize_source_path(input_dir, None)
        )));
    }

    let canonical_root = fs::canonicalize(input_dir).map_err(|_| {
        Rdna2PackError::InvalidInputDir(format!(
            "failed to resolve directory '{}'",
            sanitize_source_path(input_dir, None)
        ))
    })?;

    let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    visited_dirs.insert(canonical_root.clone());

    let mut dir_stack: Vec<PathBuf> = vec![canonical_root.clone()];
    let mut files: Vec<(String, PathBuf)> = Vec::new();

    while let Some(dir) = dir_stack.pop() {
        let read_dir = fs::read_dir(&dir).map_err(|err| {
            Rdna2PackError::Io(format!(
                "failed to list directory '{}': {}",
                sanitize_source_path(&dir, Some(&canonical_root)),
                err.kind()
            ))
        })?;

        for entry_res in read_dir {
            let Ok(entry) = entry_res else {
                continue;
            };
            let path = entry.path();
            let Ok(sym_meta) = fs::symlink_metadata(&path) else {
                continue;
            };

            if sym_meta.file_type().is_symlink() {
                let Ok(target) = fs::canonicalize(&path) else {
                    // Ignore broken symlinks.
                    continue;
                };
                if !target.starts_with(&canonical_root) {
                    // Ignore symlinks escaping the input directory.
                    continue;
                }
                let Ok(target_meta) = fs::metadata(&target) else {
                    continue;
                };
                if target_meta.is_dir() {
                    if visited_dirs.insert(target.clone()) {
                        dir_stack.push(target);
                    }
                } else if target_meta.is_file() && is_supported_rdna2_extension(&path) {
                    let rel_key = sanitize_source_path(&path, Some(&canonical_root));
                    files.push((rel_key, target));
                }
                continue;
            }

            if sym_meta.is_dir() {
                if let Ok(canon_dir) = fs::canonicalize(&path)
                    && canon_dir.starts_with(&canonical_root)
                    && visited_dirs.insert(canon_dir.clone())
                {
                    dir_stack.push(canon_dir);
                }
                continue;
            }

            if sym_meta.is_file() && is_supported_rdna2_extension(&path) {
                let rel_key = sanitize_source_path(&path, Some(&canonical_root));
                files.push((rel_key, path));
            }
        }
    }

    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

pub(super) fn collect_directory_blobs_filtered(
    input_dir: &Path,
    only_hashes: Option<&BTreeSet<u64>>,
    default_stage: Rdna2StageOverride,
) -> Result<(Vec<Rdna2BlobInput>, usize), Rdna2PackError> {
    if let Some(only) = only_hashes
        && only.is_empty()
    {
        // Still validate that `input_dir` exists and is a readable directory, then skip scanning.
        let meta = fs::metadata(input_dir).map_err(|_| {
            Rdna2PackError::InvalidInputDir(format!(
                "directory '{}' does not exist or is unreadable",
                sanitize_source_path(input_dir, None)
            ))
        })?;
        if !meta.is_dir() {
            return Err(Rdna2PackError::InvalidInputDir(format!(
                "'{}' is not a directory",
                sanitize_source_path(input_dir, None)
            )));
        }
        let _ = fs::canonicalize(input_dir).map_err(|_| {
            Rdna2PackError::InvalidInputDir(format!(
                "failed to resolve directory '{}'",
                sanitize_source_path(input_dir, None)
            ))
        })?;
        return Ok((Vec::new(), 0));
    }

    let file_paths = collect_rdna2_blob_paths(input_dir)?;

    let initial_cap = match only_hashes {
        Some(only) => file_paths.len().min(only.len()),
        None => file_paths.len(),
    };
    let mut blobs = Vec::with_capacity(initial_cap);
    let mut read_failures = 0usize;

    for (rel_key, path) in &file_paths {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| rel_key.clone());

        let (stage_for_filter, hint_hash) = if only_hashes.is_some() {
            let hint = parse_filename_hint(&name);
            let stage = if hint.stage != Rdna2StageOverride::Auto {
                hint.stage
            } else {
                default_stage
            };
            (stage, hint.hash)
        } else {
            (default_stage, None)
        };

        // Fast early-skip before touching disk whenever the filename already carries a 64-bit hash
        // hint that cannot match `--only-hashes-file`.
        if let Some(only) = only_hashes
            && let Some(h) = hint_hash
            && !matches_only_hashes(only, h, stage_for_filter)
        {
            continue;
        }

        match fs::read(path) {
            Ok(bytes) => {
                if let Some(only) = only_hashes
                    && hint_hash.is_none()
                    && !matches_only_hashes(only, fnv1a_64(&bytes), stage_for_filter)
                {
                    continue;
                }
                let mut blob = Rdna2BlobInput::new(name, bytes);
                let meta_path = path.with_extension("meta");
                if let Ok(sm) = fs::symlink_metadata(&meta_path)
                    && !sm.file_type().is_symlink()
                    && sm.is_file()
                    && let Ok(meta_bytes) = fs::read(&meta_path)
                    && let Some(meta) = parse_fssm_stage_metadata(&meta_bytes)
                {
                    blob = blob.with_fssm_meta(meta);
                }
                blobs.push(blob);
            }
            Err(_) => {
                read_failures += 1;
            }
        }
    }

    Ok((blobs, read_failures))
}

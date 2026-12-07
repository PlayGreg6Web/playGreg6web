//! Xbox Series `FSSM` stage-metadata recovery across duplicate `native_stages[]` entries,
//! graphics/mesh/compute twin & sibling links, and `DXBC -> DXIL -> XDAT (0x0d) -> XBCH v3`
//! embedded `FSSM` containers (Wave 5 / R15, Refs `#2419`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use crate::convert::ShaderStage;
use crate::rdna2_to_wgsl::{FssmStageMetadata, parse_fssm_stage_metadata};

use super::scan::{parse_filename_hint, validate_manifest_relative_path};
use super::types::{PipelineDumpManifest, PipelineDumpNativeStage, PipelineDumpStageRef};

/// Delimiter separating multiple validated relative fallback metadata paths stored inside
/// `PipelineDumpNativeStage::register_metadata_file`. `validate_manifest_relative_path` forbids
/// NUL bytes, so single-candidate entries remain verbatim plain relative paths.
const FALLBACK_PATH_SEP: char = '\0';

const DXBC_MAGIC: &[u8; 4] = b"DXBC";
const DXIL_PART: &[u8; 4] = b"DXIL";
const XDAT_MAGIC: &[u8; 4] = b"XDAT";
const XBCH_MAGIC: &[u8; 4] = b"XBCH";
const FSSM_MAGIC: &[u8; 4] = b"FSSM";

const DXBC_MAX_PARTS: u32 = 256;
const XDAT_OFFSET: usize = 0x18;
const XDAT_MAX_ENTRIES: u32 = 64;
const XDAT_KIND_NATIVE: u32 = 0x0d;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER_BYTES: usize = 0x18;
const XBCH_MAX_UNPACKED_BYTES: u64 = 16 << 20;
const DXBC_FSSM_CACHE_MAX_ENTRIES: usize = 2048;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DxbcCacheKey {
    canonical_path: PathBuf,
    file_len: u64,
    modified: Option<SystemTime>,
}

struct BoundedDxbcFssmCache {
    order: VecDeque<DxbcCacheKey>,
    entries: HashMap<DxbcCacheKey, Option<FssmStageMetadata>>,
    max_entries: usize,
}

impl BoundedDxbcFssmCache {
    fn new(max_entries: usize) -> Self {
        Self { order: VecDeque::new(), entries: HashMap::new(), max_entries: max_entries.max(1) }
    }

    fn get(&self, key: &DxbcCacheKey) -> Option<Option<FssmStageMetadata>> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: DxbcCacheKey, value: Option<FssmStageMetadata>) {
        if let Some(slot) = self.entries.get_mut(&key) {
            *slot = value;
            return;
        }
        while self.entries.len() >= self.max_entries {
            let Some(evicted) = self.order.pop_front() else { break; };
            self.entries.remove(&evicted);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }
}

fn global_dxbc_fssm_cache() -> &'static Mutex<BoundedDxbcFssmCache> {
    static CACHE: OnceLock<Mutex<BoundedDxbcFssmCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedDxbcFssmCache::new(DXBC_FSSM_CACHE_MAX_ENTRIES)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LinkStageFamily { Vertex, Fragment, Mesh, Compute }

impl LinkStageFamily {
    fn from_native_stage(stage: &PipelineDumpNativeStage) -> Self {
        match (stage.stage, stage.is_mesh) {
            (ShaderStage::Fragment, _) => Self::Fragment,
            (_, true) => Self::Mesh,
            (ShaderStage::Vertex, false) => Self::Vertex,
            (ShaderStage::Compute, false) => Self::Compute,
        }
    }

    fn matches_stage(self, stage: &PipelineDumpNativeStage) -> bool {
        match self {
            Self::Vertex => stage.stage == ShaderStage::Vertex && !stage.is_mesh,
            Self::Fragment => stage.stage == ShaderStage::Fragment,
            // Slot-57 mesh stages may be dumped under "vertex" or "compute" before mesh promotion.
            Self::Mesh => stage.stage != ShaderStage::Fragment,
            Self::Compute => stage.stage == ShaderStage::Compute && !stage.is_mesh,
        }
    }
}

#[inline]
fn push_unique<T: PartialEq>(list: &mut Vec<T>, item: T) {
    if !list.contains(&item) { list.push(item); }
}

#[inline]
fn push_unique_str(list: &mut Vec<String>, item: &str) {
    if !list.iter().any(|s| s == item) { list.push(item.to_string()); }
}

/// Append a validated relative fallback path (`*.meta` or `*.dxbc`) into `slot` without
/// duplicating `primary` or any already-recorded candidate.
pub(super) fn append_fallback_metadata_path(
    slot: &mut Option<String>,
    primary: Option<&str>,
    candidate: &str,
) {
    if candidate.is_empty()
        || candidate.contains(FALLBACK_PATH_SEP)
        || primary == Some(candidate)
        || iter_fallback_metadata_paths(slot.as_deref()).any(|e| e == candidate)
    {
        return;
    }
    match slot {
        Some(existing) if !existing.is_empty() => {
            existing.push(FALLBACK_PATH_SEP);
            existing.push_str(candidate);
        }
        _ => *slot = Some(candidate.to_string()),
    }
}

/// Iterate over fallback metadata paths recorded in `register_metadata_file`.
pub(super) fn iter_fallback_metadata_paths(slot: Option<&str>) -> impl Iterator<Item = &str> {
    slot.into_iter().flat_map(|s| s.split(FALLBACK_PATH_SEP)).filter(|s| !s.is_empty())
}

/// Merge metadata candidates from a duplicate `native_stages[]` entry onto the kept entry so a
/// later `b"FSSM"` `.meta` is never lost when a slot-57 non-FSSM `.meta` appeared first.
pub(super) fn merge_duplicate_stage_metadata(
    kept: &mut PipelineDumpNativeStage,
    dup: &PipelineDumpNativeStage,
) {
    if kept.metadata_file.is_none() && dup.metadata_file.is_some() {
        kept.metadata_file = dup.metadata_file.clone();
    } else if let Some(dup_meta) = dup.metadata_file.as_deref() {
        append_fallback_metadata_path(&mut kept.register_metadata_file, kept.metadata_file.as_deref(), dup_meta);
    }
    for cand in iter_fallback_metadata_paths(dup.register_metadata_file.as_deref()) {
        append_fallback_metadata_path(&mut kept.register_metadata_file, kept.metadata_file.as_deref(), cand);
    }
}

/// Link fallback `FSSM` metadata sources across ALL stages (`Vertex`, `Fragment`, `Mesh`,
/// `Amplification`, `Compute`) from:
/// 1. Direct `(native_code_identity -> embedded_code_identity)` twins in `pipelines[]` /
///    `compute_pipelines[]`.
/// 2. Same-`identity` and same-`dxil_identity` sibling `native_stages[]` entries.
/// 3. Paired `manifest.dxil` `.dxbc` containers (`DXIL -> XDAT (0x0d) -> XBCH v3 -> FSSM`).
pub(super) fn link_manifest_fssm_metadata(manifest: &mut PipelineDumpManifest) {
    let stage_count = manifest.native_stages.len();
    if stage_count == 0 {
        return;
    }

    let dxil_file_by_id: HashMap<u64, &str> = manifest
        .dxil
        .iter()
        .map(|d| (d.identity, d.file.as_str()))
        .collect();

    let mut by_code: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut by_secondary: HashMap<u64, Vec<usize>> = HashMap::new();
    for (idx, stage) in manifest.native_stages.iter().enumerate() {
        by_code.entry(stage.code_identity).or_default().push(idx);
        if let Some(id) = stage.identity.filter(|&id| id != 0) {
            by_secondary.entry(id).or_default().push(idx);
        }
        if let Some(h) = parse_filename_hint(&stage.code_file).hash.filter(|&h| h != 0) {
            by_secondary.entry(h).or_default().push(idx);
        }
    }

    let mut fallback_metas: Vec<Vec<String>> = vec![Vec::new(); stage_count];
    let mut fallback_dxbcs: Vec<Vec<String>> = vec![Vec::new(); stage_count];
    // Directed `(native_idx, embedded_idx)` pairs so embedded twins never inherit their slot-57
    // native sibling's non-FSSM `.meta`.
    let mut directed_twins: HashSet<(usize, usize)> = HashSet::new();
    let mut dxil_groups: HashMap<(LinkStageFamily, u64), Vec<usize>> = HashMap::new();

    let collect_matching =
        |id: u64, family: LinkStageFamily, map: &HashMap<u64, Vec<usize>>, dst: &mut Vec<usize>| {
            if let Some(list) = (id != 0).then(|| map.get(&id)).flatten() {
                for &idx in list {
                    if family.matches_stage(&manifest.native_stages[idx]) {
                        push_unique(dst, idx);
                    }
                }
            }
        };

    let mut process_ref = |family: LinkStageFamily, stage_ref: PipelineDumpStageRef| {
        let mut native_idxs = Vec::new();
        if let Some(nc) = stage_ref.native_code_identity {
            collect_matching(nc, family, &by_code, &mut native_idxs);
        }
        if let Some(ni) = stage_ref.native_identity {
            collect_matching(ni, family, &by_secondary, &mut native_idxs);
        }
        let mut embedded_idxs = Vec::new();
        if let Some(ec) = stage_ref.embedded_code_identity {
            collect_matching(ec, family, &by_code, &mut embedded_idxs);
        }

        for &n_idx in &native_idxs {
            let n_code = manifest.native_stages[n_idx].code_identity;
            for &e_idx in &embedded_idxs {
                if manifest.native_stages[e_idx].code_identity == n_code {
                    continue;
                }
                directed_twins.insert((n_idx, e_idx));
                if let Some(meta) = manifest.native_stages[e_idx].metadata_file.as_deref() {
                    push_unique_str(&mut fallback_metas[n_idx], meta);
                }
            }
        }

        if let Some(dxil_id) = stage_ref.dxil_identity.filter(|&id| id != 0) {
            let mut ref_idxs = native_idxs;
            for idx in embedded_idxs {
                push_unique(&mut ref_idxs, idx);
            }
            collect_matching(dxil_id, family, &by_secondary, &mut ref_idxs);

            let group = dxil_groups.entry((family, dxil_id)).or_default();
            for &idx in &ref_idxs {
                push_unique(group, idx);
            }
            if let Some(&dxbc_file) = dxil_file_by_id.get(&dxil_id) {
                for &idx in &ref_idxs {
                    push_unique_str(&mut fallback_dxbcs[idx], dxbc_file);
                }
            }
        }
    };

    for pipe in &manifest.pipelines {
        for (fam, r) in [
            (LinkStageFamily::Vertex, pipe.vs),
            (LinkStageFamily::Fragment, pipe.ps),
            (LinkStageFamily::Mesh, pipe.ms),
            (LinkStageFamily::Compute, pipe.as_stage),
        ] {
            if let Some(sr) = r {
                process_ref(fam, sr);
            }
        }
    }
    for cpipe in &manifest.compute_pipelines {
        if let Some(cs) = cpipe.cs {
            process_ref(LinkStageFamily::Compute, cs);
        }
    }

    let mut identity_groups: HashMap<(LinkStageFamily, u64), Vec<usize>> = HashMap::new();
    for (idx, stage) in manifest.native_stages.iter().enumerate() {
        if let Some(id) = stage.identity.filter(|&id| id != 0) {
            identity_groups
                .entry((LinkStageFamily::from_native_stage(stage), id))
                .or_default()
                .push(idx);
            if let Some(&dxbc_file) = dxil_file_by_id.get(&id) {
                push_unique_str(&mut fallback_dxbcs[idx], dxbc_file);
            }
        }
    }
    for group in identity_groups.values().chain(dxil_groups.values()) {
        if group.len() < 2 {
            continue;
        }
        for &dst_idx in group {
            for &src_idx in group {
                if dst_idx == src_idx || directed_twins.contains(&(src_idx, dst_idx)) {
                    continue;
                }
                if let Some(meta) = manifest.native_stages[src_idx].metadata_file.as_deref()
                    && manifest.native_stages[dst_idx].metadata_file.as_deref() != Some(meta)
                {
                    push_unique_str(&mut fallback_metas[dst_idx], meta);
                }
            }
        }
    }

    for (idx, stage) in manifest.native_stages.iter_mut().enumerate() {
        let primary = stage.metadata_file.clone();
        for path in fallback_metas[idx].iter().chain(&fallback_dxbcs[idx]) {
            append_fallback_metadata_path(
                &mut stage.register_metadata_file,
                primary.as_deref(),
                path,
            );
        }
    }
}

fn is_dxbc_extension(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dxbc"))
}

fn fssm_satisfies_stage(
    meta: Option<&FssmStageMetadata>,
    stage: ShaderStage,
    is_mesh: bool,
) -> bool {
    let Some(m) = meta else {
        return false;
    };
    match stage {
        ShaderStage::Vertex if !is_mesh => !m.vs_outputs.is_empty() || !m.vs_inputs.is_empty(),
        ShaderStage::Fragment => !m.ps_inputs.is_empty() || m.ps_input_ena.is_some(),
        ShaderStage::Compute if is_mesh => {
            !m.vs_outputs.is_empty() || m.ms_num_threads.is_some() || m.cs_pgm_rsrc2.is_some()
        }
        ShaderStage::Compute | ShaderStage::Vertex => m.cs_pgm_rsrc2.is_some(),
    }
}

fn merge_fssm_into(dst: &mut Option<FssmStageMetadata>, src: &FssmStageMetadata) {
    let Some(target) = dst else {
        *dst = Some(src.clone());
        return;
    };
    if target.vs_inputs.is_empty() && !src.vs_inputs.is_empty() {
        target.vs_inputs = src.vs_inputs.clone();
    }
    if target.vs_outputs.is_empty() && !src.vs_outputs.is_empty() {
        target.vs_outputs = src.vs_outputs.clone();
    }
    if target.ps_inputs.is_empty() && !src.ps_inputs.is_empty() {
        target.ps_inputs = src.ps_inputs.clone();
    }
    if target.ps_input_ena.is_none() && src.ps_input_ena.is_some() {
        target.ps_input_ena = src.ps_input_ena;
    }
    if target.cs_pgm_rsrc2.is_none() && src.cs_pgm_rsrc2.is_some() {
        target.cs_pgm_rsrc2 = src.cs_pgm_rsrc2;
        target.cs_num_threads = src.cs_num_threads;
    }
    target.ms_num_threads = target.ms_num_threads.or(src.ms_num_threads);
    target.ms_max_vertices = target.ms_max_vertices.or(src.ms_max_vertices);
    target.ms_max_primitives = target.ms_max_primitives.or(src.ms_max_primitives);
}

fn read_fssm_from_dxbc_cached(canonical_path: &Path) -> Option<FssmStageMetadata> {
    let md = fs::metadata(canonical_path).ok()?;
    let key = DxbcCacheKey {
        canonical_path: canonical_path.to_path_buf(),
        file_len: md.len(),
        modified: md.modified().ok(),
    };
    if let Ok(cache) = global_dxbc_fssm_cache().lock()
        && let Some(cached) = cache.get(&key)
    {
        return cached;
    }
    let bytes = fs::read(canonical_path).ok()?;
    let parsed = extract_fssm_metadata_from_dxbc(&bytes);
    if let Ok(mut cache) = global_dxbc_fssm_cache().lock() {
        cache.insert(key, parsed.clone());
    }
    parsed
}

fn read_fssm_from_path(path: &Path, canonical_parent: &Path) -> Option<FssmStageMetadata> {
    let canon = fs::canonicalize(path).ok()?;
    if !canon.starts_with(canonical_parent) || !fs::metadata(&canon).ok()?.is_file() {
        return None;
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dxbc"))
    {
        return read_fssm_from_dxbc_cached(&canon);
    }
    let bytes = fs::read(&canon).ok()?;
    if bytes.starts_with(FSSM_MAGIC) {
        parse_fssm_stage_metadata(&bytes)
    } else if bytes.starts_with(DXBC_MAGIC) {
        extract_fssm_metadata_from_dxbc(&bytes)
    } else {
        None
    }
}

/// Resolve the best available `FssmStageMetadata` for a manifest stage:
/// 1. Stage's own `metadata_file` (or sibling `<code_file>.meta` when `metadata_file` is absent).
/// 2. Explicit `override_meta` from caller `Rdna2TranslateOptions`.
/// 3. Fallback `.meta` candidates (duplicate `native_stages[]`, graphics/compute twins, siblings).
/// 4. Paired DXBC container `DXIL -> XDAT (0x0d) -> XBCH v3 -> FSSM` (with bounded cache).
pub(super) fn resolve_stage_fssm_metadata(
    entry: &PipelineDumpNativeStage,
    canonical_file: &Path,
    canonical_parent: &Path,
    effective_stage: ShaderStage,
    effective_is_mesh: bool,
    override_meta: Option<&FssmStageMetadata>,
) -> Option<FssmStageMetadata> {
    let primary_path = entry
        .metadata_file
        .as_deref()
        .and_then(|rel| validate_manifest_relative_path(rel).ok())
        .map(|rel| canonical_parent.join(rel))
        .or_else(|| Some(canonical_file.with_extension("meta")));

    let mut fssm_meta = primary_path
        .and_then(|p| read_fssm_from_path(&p, canonical_parent))
        .or_else(|| override_meta.cloned());

    if !fssm_satisfies_stage(fssm_meta.as_ref(), effective_stage, effective_is_mesh) {
        let try_rel = |rel_str: &str, dst: &mut Option<FssmStageMetadata>| -> bool {
            let Ok(rel) = validate_manifest_relative_path(rel_str) else {
                return false;
            };
            let Some(recovered) = read_fssm_from_path(&canonical_parent.join(rel), canonical_parent) else {
                return false;
            };
            merge_fssm_into(dst, &recovered);
            fssm_satisfies_stage(dst.as_ref(), effective_stage, effective_is_mesh)
        };

        let mut dxbc_candidates: Vec<&str> = Vec::new();
        let mut satisfied = false;
        for cand in iter_fallback_metadata_paths(entry.register_metadata_file.as_deref()) {
            if is_dxbc_extension(cand) {
                dxbc_candidates.push(cand);
            } else if try_rel(cand, &mut fssm_meta) {
                satisfied = true;
                break;
            }
        }
        if !satisfied {
            let _ = dxbc_candidates.into_iter().any(|c| try_rel(c, &mut fssm_meta));
        }
    }

    fssm_meta
}

// DXBC -> DXIL -> XDAT (kind 0x0d) -> XBCH v3 -> FSSM (mirrors runtime/gpu/xbox_embedded_native.cpp:178-254).

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let s = buf.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Extract and parse embedded `FSSM` stage metadata from a DXBC container's
/// `DXIL -> XDAT (kind 0x0d) -> XBCH v3` compressed payload.
pub(super) fn extract_fssm_metadata_from_dxbc(bytes: &[u8]) -> Option<FssmStageMetadata> {
    let mut merged: Option<FssmStageMetadata> = None;
    for blob in extract_fssm_blobs_from_dxbc(bytes) {
        if let Some(parsed) = parse_fssm_stage_metadata(&blob) {
            merge_fssm_into(&mut merged, &parsed);
        }
    }
    merged
}

/// Extract all decompressed `b"FSSM"` blobs from a DXBC container's `DXIL` chunk's `XDAT`
/// (`kind == 0x0d`) `XBCH` v3 entries. Panic-free and strictly bounds-checked.
pub(super) fn extract_fssm_blobs_from_dxbc(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let Some(parts) = (bytes.len() >= 32 && bytes.get(0..4) == Some(DXBC_MAGIC.as_slice()))
        .then(|| read_u32_le(bytes, 28))
        .flatten()
        .filter(|&p| p <= DXBC_MAX_PARTS)
    else {
        return out;
    };
    if (parts as usize).checked_mul(4).and_then(|n| 32usize.checked_add(n)).is_none_or(|e| e > bytes.len()) {
        return out;
    }

    let mut dxil_payload: Option<&[u8]> = None;
    for i in 0..(parts as usize) {
        let Some(off) = read_u32_le(bytes, 32 + i * 4).map(|v| v as usize) else { return out; };
        let (Some(tag), Some(size)) = (
            off.checked_add(4).and_then(|e| bytes.get(off..e)),
            off.checked_add(4).and_then(|o| read_u32_le(bytes, o)).map(|v| v as usize),
        ) else {
            return out;
        };
        if tag == DXIL_PART {
            dxil_payload = off.checked_add(8).and_then(|s| s.checked_add(size).and_then(|e| bytes.get(s..e)));
            break;
        }
    }

    let Some(d) = dxil_payload
        .filter(|d| d.len() >= XDAT_OFFSET + 12 && d.get(XDAT_OFFSET..XDAT_OFFSET + 4) == Some(XDAT_MAGIC))
    else {
        return out;
    };
    let Some(count) = read_u32_le(d, XDAT_OFFSET + 4).filter(|&c| c <= XDAT_MAX_ENTRIES) else {
        return out;
    };
    if (count as usize).checked_mul(12).and_then(|n| (XDAT_OFFSET + 12).checked_add(n)).is_none_or(|e| e > d.len()) {
        return out;
    }

    for i in 0..(count as usize) {
        let at = XDAT_OFFSET + 12 + i * 12;
        if read_u32_le(d, at) != Some(XDAT_KIND_NATIVE) {
            continue;
        }
        let (Some(off), Some(size)) = (
            read_u32_le(d, at + 4).map(|v| v as usize),
            read_u32_le(d, at + 8).map(|v| v as usize),
        ) else {
            continue;
        };
        let Some(blob) = off.checked_add(size).and_then(|e| d.get(off..e)).filter(|b| {
            b.len() >= XBCH_HEADER_BYTES
                && b.get(0..4) == Some(XBCH_MAGIC.as_slice())
                && read_u32_le(b, 4) == Some(XBCH_VERSION)
        }) else {
            continue;
        };
        let (Some(packed_u64), Some(unpacked_u64)) = (read_u64_le(blob, 8), read_u64_le(blob, 16)) else {
            continue;
        };
        if unpacked_u64 > XBCH_MAX_UNPACKED_BYTES {
            continue;
        }
        let (Ok(packed), Ok(unpacked)) = (usize::try_from(packed_u64), usize::try_from(unpacked_u64)) else {
            continue;
        };
        let Some(compressed) = XBCH_HEADER_BYTES.checked_add(packed).and_then(|e| blob.get(XBCH_HEADER_BYTES..e)) else {
            continue;
        };
        if let Some(inflated) = inflate_zlib_or_raw_exact(compressed, unpacked)
            && inflated.starts_with(FSSM_MAGIC)
        {
            out.push(inflated);
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC 1950 (zlib) + RFC 1951 (raw deflate) inflater
// Mirrors `runtime/os/xbox_scarlett_guest.cpp:inflate_stream_with_workspace`.
// ---------------------------------------------------------------------------

const MAX_HUFF_BITS: usize = 15;
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];
const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

struct BitReader<'a> {
    src: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0, bitbuf: 0, bitcnt: 0 }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        while self.bitcnt < n {
            let &b = self.src.get(self.pos)?;
            self.pos += 1;
            self.bitbuf |= u64::from(b) << self.bitcnt;
            self.bitcnt += 8;
        }
        let val = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Some(val)
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let rem = self.bitcnt & 7;
        self.bitbuf >>= rem;
        self.bitcnt -= rem;
        self.pos -= (self.bitcnt / 8) as usize;
        self.bitbuf = 0;
        self.bitcnt = 0;
    }

    fn read_aligned_slice(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.src.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
}

struct HuffmanTable {
    count: [u16; MAX_HUFF_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn build(lengths: &[u8]) -> Option<Self> {
        let mut count = [0u16; MAX_HUFF_BITS + 1];
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_HUFF_BITS { return None; }
            if l > 0 { count[l] = count[l].checked_add(1)?; }
        }
        let mut left: i32 = 1;
        for &c in &count[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 { return None; }
        }
        let mut offs = [0usize; MAX_HUFF_BITS + 1];
        let mut total = 0usize;
        for len in 1..=MAX_HUFF_BITS {
            offs[len] = total;
            total += usize::from(count[len]);
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l > 0 {
                symbols[offs[l]] = sym as u16;
                offs[l] += 1;
            }
        }
        Some(Self { count, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Option<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0usize);
        for len in 1..=MAX_HUFF_BITS {
            code |= reader.read_bits(1)? as i32;
            let cnt = i32::from(self.count[len]);
            if code - cnt < first {
                return self.symbols.get(index + (code - first) as usize).copied();
            }
            index += cnt as usize;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        None
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn inflate_codes(
    reader: &mut BitReader<'_>,
    lit_table: &HuffmanTable,
    dist_table: &HuffmanTable,
    out: &mut Vec<u8>,
    expected_len: usize,
) -> Option<()> {
    loop {
        let sym = lit_table.decode(reader)?;
        if sym < 256 {
            if out.len() >= expected_len { return None; }
            out.push(sym as u8);
        } else if sym == 256 {
            return Some(());
        } else if sym <= 285 {
            let idx = usize::from(sym - 257);
            let length = LEN_BASE[idx] + reader.read_bits(LEN_EXTRA[idx])? as usize;
            let dsym = usize::from(dist_table.decode(reader)?);
            if dsym >= DIST_BASE.len() { return None; }
            let dist = DIST_BASE[dsym] + reader.read_bits(DIST_EXTRA[dsym])? as usize;
            if dist == 0 || dist > out.len() || expected_len - out.len() < length {
                return None;
            }
            let start = out.len() - dist;
            for i in 0..length {
                let b = out[start + i];
                out.push(b);
            }
        } else {
            return None;
        }
    }
}

fn inflate_zlib_or_raw_exact(src: &[u8], expected_len: usize) -> Option<Vec<u8>> {
    let is_zlib = src.len() >= 2
        && (src[0] & 0x0F) == 8
        && (src[0] >> 4) <= 7
        && (((u32::from(src[0]) << 8) | u32::from(src[1])) % 31) == 0;
    if is_zlib && (src[1] & 0x20) != 0 { return None; }
    let mut reader = BitReader::new(if is_zlib { &src[2..] } else { src });
    let mut out = Vec::with_capacity(expected_len.min(1 << 20));

    loop {
        let bfinal = reader.read_bits(1)?;
        match reader.read_bits(2)? {
            0 => {
                reader.align_to_byte();
                let hdr = reader.read_aligned_slice(4)?;
                let (len, nlen) = (u16::from_le_bytes([hdr[0], hdr[1]]), u16::from_le_bytes([hdr[2], hdr[3]]));
                let block_len = usize::from(len);
                if len != !nlen || expected_len.checked_sub(out.len())? < block_len { return None; }
                out.extend_from_slice(reader.read_aligned_slice(block_len)?);
            }
            1 => {
                let mut lit_lens = [8u8; 288];
                lit_lens[144..256].fill(9);
                lit_lens[256..280].fill(7);
                inflate_codes(&mut reader, &HuffmanTable::build(&lit_lens)?, &HuffmanTable::build(&[5u8; 30])?, &mut out, expected_len)?;
            }
            2 => {
                let hlit = reader.read_bits(5)? as usize + 257;
                let hdist = reader.read_bits(5)? as usize + 1;
                let hclen = reader.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 { return None; }
                let mut cl_lens = [0u8; 19];
                for &slot in &CODE_LENGTH_ORDER[..hclen] {
                    cl_lens[slot] = reader.read_bits(3)? as u8;
                }
                let cl_table = HuffmanTable::build(&cl_lens)?;
                let total = hlit + hdist;
                let mut lengths = vec![0u8; total];
                let mut idx = 0usize;
                while idx < total {
                    let sym = cl_table.decode(&mut reader)?;
                    if sym < 16 {
                        lengths[idx] = sym as u8;
                        idx += 1;
                        continue;
                    }
                    let (val, repeat) = match sym {
                        16 if idx > 0 => (lengths[idx - 1], reader.read_bits(2)? as usize + 3),
                        17 => (0u8, reader.read_bits(3)? as usize + 3),
                        18 => (0u8, reader.read_bits(7)? as usize + 11),
                        _ => return None,
                    };
                    if idx + repeat > total { return None; }
                    lengths[idx..idx + repeat].fill(val);
                    idx += repeat;
                }
                if lengths[256] == 0 { return None; }
                inflate_codes(
                    &mut reader,
                    &HuffmanTable::build(&lengths[..hlit])?,
                    &HuffmanTable::build(&lengths[hlit..])?,
                    &mut out,
                    expected_len,
                )?;
            }
            _ => return None,
        }
        if bfinal != 0 { break; }
    }

    if out.len() != expected_len { return None; }
    if is_zlib {
        reader.align_to_byte();
        let t = reader.read_aligned_slice(4)?;
        if adler32(&out) != u32::from_be_bytes([t[0], t[1], t[2], t[3]]) { return None; }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zlib_stored(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78u8, 0x01u8];
        let mut pos = 0usize;
        loop {
            let take = (payload.len() - pos).min(65535);
            let is_final = u8::from(pos + take == payload.len());
            out.push(is_final);
            let len = take as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(&payload[pos..pos + take]);
            pos += take;
            if pos >= payload.len() {
                break;
            }
        }
        out.extend_from_slice(&adler32(payload).to_be_bytes());
        out
    }

    #[test]
    fn inflate_handles_zlib_stored_fixed_dynamic_and_rejects_corrupt_streams() {
        let sample = b"FSSM_HELLO_WORLD_HELLO_WORLD_HELLO_WORLD_1234567890";
        let stored = zlib_stored(sample);
        assert_eq!(
            inflate_zlib_or_raw_exact(&stored, sample.len()).as_deref(),
            Some(sample.as_slice())
        );

        let mut bad_adler = stored.clone();
        *bad_adler.last_mut().unwrap() ^= 0xFF;
        assert_eq!(inflate_zlib_or_raw_exact(&bad_adler, sample.len()), None);
        assert_eq!(inflate_zlib_or_raw_exact(&stored, sample.len() + 1), None);

        // Fixed-Huffman (BTYPE=1) + LZ77 vector for "AB" * 8 (zlib + raw deflate).
        let fixed_vec: &[u8] = &[120, 156, 115, 116, 114, 68, 129, 0, 34, 216, 4, 25];
        assert_eq!(
            inflate_zlib_or_raw_exact(fixed_vec, 16).as_deref(),
            Some(b"ABABABABABABABAB".as_slice())
        );
        assert_eq!(
            inflate_zlib_or_raw_exact(&fixed_vec[2..fixed_vec.len() - 4], 16).as_deref(),
            Some(b"ABABABABABABABAB".as_slice())
        );

        // Dynamic-Huffman (BTYPE=2) + LZ77 vector (256-byte pattern).
        let dyn_expected: Vec<u8> = (0..256usize)
            .map(|i| b"abcd"[((i * 7 + i / 3) ^ (i >> 4)) & 3])
            .collect();
        let dyn_vec: &[u8] = &[
            120, 218, 165, 206, 169, 13, 0, 48, 16, 3, 193, 90, 253, 244, 95, 195, 73, 1, 73, 180,
            244, 200, 18, 15, 176, 154, 88, 186, 149, 157, 246, 245, 155, 78, 11, 96, 128, 2, 4,
            32, 0, 1, 48, 0, 238, 25, 247, 170, 229, 255, 1, 113, 144, 98, 126,
        ];
        assert_eq!((dyn_vec[2] >> 1) & 3, 2);
        assert_eq!(
            inflate_zlib_or_raw_exact(dyn_vec, dyn_expected.len()).as_deref(),
            Some(dyn_expected.as_slice())
        );

        for bad in [&[][..], &[0x78][..], &[0x78, 0x9c, 0x06][..], &[0xFF; 12][..]] {
            assert_eq!(inflate_zlib_or_raw_exact(bad, 16), None);
        }
    }

    #[test]
    fn bounded_dxbc_cache_evicts_oldest_without_unbounded_growth() {
        let mut cache = BoundedDxbcFssmCache::new(2);
        let k = |name: &str| DxbcCacheKey {
            canonical_path: PathBuf::from(name),
            file_len: 128,
            modified: None,
        };
        cache.insert(k("a.dxbc"), None);
        cache.insert(k("b.dxbc"), Some(FssmStageMetadata::default()));
        cache.insert(k("c.dxbc"), None);
        assert_eq!(cache.entries.len(), 2);
        assert!(cache.get(&k("a.dxbc")).is_none());
        assert!(cache.get(&k("b.dxbc")).is_some());
        assert!(cache.get(&k("c.dxbc")).is_some());
    }

    #[test]
    fn fssm_satisfies_stage_accepts_depth_only_mesh_with_ms_num_threads() {
        let depth_only_mesh = FssmStageMetadata {
            ms_num_threads: Some(128),
            ms_max_vertices: Some(128),
            ms_max_primitives: Some(128),
            ..FssmStageMetadata::default()
        };
        assert!(fssm_satisfies_stage(Some(&depth_only_mesh), ShaderStage::Compute, true));
        assert!(!fssm_satisfies_stage(Some(&depth_only_mesh), ShaderStage::Compute, false));
        assert!(!fssm_satisfies_stage(Some(&depth_only_mesh), ShaderStage::Vertex, false));

        let counts_without_threads = FssmStageMetadata {
            ms_max_vertices: Some(128),
            ms_max_primitives: Some(128),
            ..FssmStageMetadata::default()
        };
        assert!(!fssm_satisfies_stage(Some(&counts_without_threads), ShaderStage::Compute, true));
        assert!(!fssm_satisfies_stage(None, ShaderStage::Compute, true));
    }

    #[test]
    fn merge_fssm_into_preserves_mesh_slot48_fields_without_clobbering() {
        let src_full = FssmStageMetadata {
            ms_num_threads: Some(128),
            ms_max_vertices: Some(128),
            ms_max_primitives: Some(126),
            ..FssmStageMetadata::default()
        };

        // Empty destination receives all 3 fields.
        let mut dst_none: Option<FssmStageMetadata> = None;
        merge_fssm_into(&mut dst_none, &src_full);
        assert_eq!(dst_none.as_ref(), Some(&src_full));

        // Existing destination with default (None) MS fields receives all 3 fields.
        let mut dst_empty = Some(FssmStageMetadata::default());
        merge_fssm_into(&mut dst_empty, &src_full);
        assert_eq!(dst_empty.as_ref(), Some(&src_full));

        // Existing non-None values are preserved; only missing fields are filled from src.
        let mut dst_partial = Some(FssmStageMetadata {
            ms_num_threads: Some(64),
            ms_max_vertices: None,
            ms_max_primitives: Some(64),
            ..FssmStageMetadata::default()
        });
        merge_fssm_into(&mut dst_partial, &src_full);
        let merged = dst_partial.expect("merged metadata");
        assert_eq!(merged.ms_num_threads, Some(64));
        assert_eq!(merged.ms_max_vertices, Some(128));
        assert_eq!(merged.ms_max_primitives, Some(64));
    }

    fn build_slot48_fssm(
        ms_outputs: &[(u8, u8)],
        max_verts: u16,
        max_prims: u16,
        num_threads: u16,
    ) -> Vec<u8> {
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        let mut pl = vec![0u8; 0x700];
        pl[0..8].copy_from_slice(&6u64.to_le_bytes());
        for off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            pl[off..off + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        let ms_rec = 0x80usize;
        pl[0x48..0x50].copy_from_slice(&(ms_rec as u64).to_le_bytes());
        let ext = ms_rec + 0x54;
        for (i, &(sem, loc)) in ms_outputs.iter().enumerate() {
            let o = ext + 0xc8 + i * 6;
            pl[o..o + 6].copy_from_slice(&[6, sem, loc, 0, 0, 0]);
        }
        pl[ext + 0x188..ext + 0x18c].copy_from_slice(&(ms_outputs.len() as u32).to_le_bytes());
        let w448 = u32::from(max_verts) | (u32::from(max_prims) << 16);
        pl[ext + 0x448..ext + 0x44c].copy_from_slice(&w448.to_le_bytes());
        let w44c = u32::from(num_threads) | (529u32 << 16);
        pl[ext + 0x44c..ext + 0x450].copy_from_slice(&w44c.to_le_bytes());
        let mut out = Vec::with_capacity(16 + pl.len());
        out.extend_from_slice(b"FSSM");
        out.extend_from_slice(&0x101u32.to_le_bytes());
        out.extend_from_slice(&(pl.len() as u64).to_le_bytes());
        out.extend_from_slice(&pl);
        out
    }

    #[test]
    fn resolve_stage_fssm_metadata_short_circuits_depth_only_mesh_and_merges_partial_fallbacks() {
        let dir = std::env::temp_dir().join(format!(
            "playgta6_fssm_link_slot48_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let canon_parent = fs::canonicalize(&dir).unwrap();
        let code_path = canon_parent.join("ms.bin");
        fs::write(&code_path, [0u8; 16]).unwrap();

        fs::write(
            canon_parent.join("depth_primary.meta"),
            build_slot48_fssm(&[], 128, 128, 128),
        )
        .unwrap();
        fs::write(
            canon_parent.join("partial_primary.meta"),
            build_slot48_fssm(&[], 64, 0, 0),
        )
        .unwrap();
        fs::write(
            canon_parent.join("fallback.meta"),
            build_slot48_fssm(&[(4, 2)], 128, 126, 128),
        )
        .unwrap();

        let make_stage = |primary: &str, fallback: &str| PipelineDumpNativeStage {
            code_identity: 1,
            identity: None,
            stage: ShaderStage::Compute,
            is_mesh: true,
            code_file: "ms.bin".to_string(),
            metadata_file: Some(primary.to_string()),
            register_metadata_file: Some(fallback.to_string()),
            code_bytes: Some(16),
        };

        // Depth-only primary with ms_num_threads=128 satisfies stage immediately: fallback skipped.
        let depth_entry = make_stage("depth_primary.meta", "fallback.meta");
        let resolved_depth = resolve_stage_fssm_metadata(
            &depth_entry,
            &code_path,
            &canon_parent,
            ShaderStage::Compute,
            true,
            None,
        )
        .expect("depth-only primary resolves");
        assert_eq!(resolved_depth.ms_num_threads, Some(128));
        assert_eq!(resolved_depth.ms_max_vertices, Some(128));
        assert_eq!(resolved_depth.ms_max_primitives, Some(128));
        assert!(resolved_depth.vs_outputs.is_empty());

        // Partial primary (ms_num_threads=None, ms_max_vertices=64) merges fallback without
        // clobbering existing ms_max_vertices=64.
        let partial_entry = make_stage("partial_primary.meta", "fallback.meta");
        let resolved_merged = resolve_stage_fssm_metadata(
            &partial_entry,
            &code_path,
            &canon_parent,
            ShaderStage::Compute,
            true,
            None,
        )
        .expect("partial primary merges fallback");
        assert_eq!(resolved_merged.ms_num_threads, Some(128));
        assert_eq!(resolved_merged.ms_max_vertices, Some(64));
        assert_eq!(resolved_merged.ms_max_primitives, Some(126));
        assert_eq!(resolved_merged.vs_outputs.len(), 1);
        assert_eq!(resolved_merged.vs_outputs[0].semantic_reg, 4);
        assert_eq!(resolved_merged.vs_outputs[0].location, 2);

        let _ = fs::remove_dir_all(&dir);
    }
}

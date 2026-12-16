//! Content-addressed per-shader disk cache for `pack-rdna2 --shader-cache <dir>` (ROADMAP B1).
//!
//! A full pack translates ~40k stages; most come out the same as last time. Each stage's
//! translation result is stored under a 128-bit key over everything that shapes it:
//!
//! * the translator fingerprint (`build.rs`: every `shaders/src` file, `Cargo.toml`, `Cargo.lock`),
//! * the stage's RDNA2 code bytes,
//! * the full per-stage [`Rdna2TranslateOptions`] (stage, FSSM metadata, MRT types, wave mode,
//!   target flags, bisect flags, ...), via its `Debug` form, which lists every field,
//! * the stage's sample-type, storage-format and swizzle hint entries.
//!
//! Layout: `<dir>/<fingerprint>/<2 hex>/<32 hex>.bin`. Opening the cache removes other fingerprint
//! directories (results of an older translator can never be hit again). Files are written to a
//! temporary name and renamed; a truncated, corrupt or mismatched file is a miss and is rewritten.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use naga::StorageFormat;

use crate::rdna2_to_wgsl::{MrtOutputType, Rdna2TranslateOptions, SrvComponentMapping};

use super::batch::TranslatedStageData;
use super::disk_cache_codec::{Codec, Dec};
use super::storage_format_hints::{HintApplyTracker, translate_with_all_hints_tracked};

/// Fingerprint of the translator sources this binary was built from (`shaders/build.rs`).
pub const TRANSLATOR_FINGERPRINT: &str = env!("PG6_TRANSLATOR_FINGERPRINT");

const MAGIC: &[u8; 4] = b"PG6C";
/// Bump when the file layout or the key derivation changes.
const FORMAT_VERSION: u32 = 1;

const FNV128_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

fn fnv128(mut h: u128, bytes: &[u8]) -> u128 {
    for &b in bytes {
        h ^= u128::from(b);
        h = h.wrapping_mul(FNV128_PRIME);
    }
    h
}

fn fnv128_field(h: u128, bytes: &[u8]) -> u128 {
    fnv128(fnv128(h, &(bytes.len() as u64).to_le_bytes()), bytes)
}

/// Result of translating one stage, as the pack builders consume it.
pub(super) enum StageTranslation {
    /// Naga-validated WGSL plus reflection.
    Validated(Box<TranslatedStageData>),
    /// Translation produced WGSL that failed Naga validation.
    NotValidated,
    /// Translation failed; the error's display text.
    Error(String),
}

/// Hit/miss counters of one pack run (printed by the CLI; no paths or hashes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShaderCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub write_errors: u64,
}

pub struct ShaderDiskCache {
    dir: PathBuf,
    fingerprint: String,
    hits: AtomicU64,
    misses: AtomicU64,
    writes: AtomicU64,
    write_errors: AtomicU64,
}

impl fmt::Debug for ShaderDiskCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShaderDiskCache").field("fingerprint", &self.fingerprint).finish()
    }
}

impl PartialEq for ShaderDiskCache {
    fn eq(&self, other: &Self) -> bool {
        self.dir == other.dir
    }
}

impl Eq for ShaderDiskCache {}

impl ShaderDiskCache {
    /// Open (creating) the cache under `root` for this binary's translator.
    pub fn open(root: &Path) -> io::Result<Self> {
        Self::open_with_fingerprint(root, TRANSLATOR_FINGERPRINT)
    }

    pub(super) fn open_with_fingerprint(root: &Path, fingerprint: &str) -> io::Result<Self> {
        let dir = root.join(fingerprint);
        fs::create_dir_all(&dir)?;
        for entry in fs::read_dir(root)?.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let stale = name.len() == 32
                && name.bytes().all(|b| b.is_ascii_hexdigit())
                && name != fingerprint
                && entry.file_type().is_ok_and(|t| t.is_dir());
            if stale {
                let _ = fs::remove_dir_all(entry.path());
            }
        }
        Ok(Self {
            dir,
            fingerprint: fingerprint.to_string(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            write_errors: AtomicU64::new(0),
        })
    }

    pub fn stats(&self) -> ShaderCacheStats {
        ShaderCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            writes: self.writes.load(Ordering::Relaxed),
            write_errors: self.write_errors.load(Ordering::Relaxed),
        }
    }

    pub(super) fn key(
        &self,
        bytes: &[u8],
        options: &Rdna2TranslateOptions,
        sample: Option<&BTreeMap<(u32, u32), MrtOutputType>>,
        storage: Option<&BTreeMap<(u32, u32), StorageFormat>>,
        swizzle: Option<&BTreeMap<(u32, u32), SrvComponentMapping>>,
        strict_hints: bool,
    ) -> u128 {
        let mut h = fnv128_field(FNV128_OFFSET, &FORMAT_VERSION.to_le_bytes());
        h = fnv128_field(h, self.fingerprint.as_bytes());
        h = fnv128_field(h, bytes);
        h = fnv128_field(h, format!("{options:?}").as_bytes());
        h = fnv128_field(
            h,
            format!("{sample:?}|{storage:?}|{swizzle:?}|{strict_hints}").as_bytes(),
        );
        h
    }

    fn path(&self, key: u128) -> PathBuf {
        let name = format!("{key:032x}");
        self.dir.join(&name[..2]).join(format!("{name}.bin"))
    }

    pub(super) fn get(&self, key: u128) -> Option<StageTranslation> {
        let found = fs::read(self.path(key)).ok().and_then(|buf| decode_entry(&buf, key));
        let counter = if found.is_some() { &self.hits } else { &self.misses };
        counter.fetch_add(1, Ordering::Relaxed);
        found
    }

    pub(super) fn put(&self, key: u128, value: &StageTranslation) {
        let path = self.path(key);
        let tmp = path.with_extension(format!(
            "tmp{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let result = path
            .parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::write(&tmp, encode_entry(key, value)))
            .and_then(|()| fs::rename(&tmp, &path));
        if result.is_ok() {
            self.writes.fetch_add(1, Ordering::Relaxed);
        } else {
            let _ = fs::remove_file(&tmp);
            self.write_errors.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(super) fn encode_entry(key: u128, value: &StageTranslation) -> Vec<u8> {
    let mut out = Vec::with_capacity(match value {
        StageTranslation::Validated(data) => data.wgsl.len() + 1024,
        _ => 64,
    });
    out.extend_from_slice(MAGIC);
    FORMAT_VERSION.enc(&mut out);
    out.extend_from_slice(&key.to_le_bytes());
    let body_start = out.len();
    match value {
        StageTranslation::Validated(data) => {
            out.push(0);
            data.enc(&mut out);
        }
        StageTranslation::NotValidated => out.push(1),
        StageTranslation::Error(reason) => {
            out.push(2);
            reason.enc(&mut out);
        }
    }
    let check = fnv128(FNV128_OFFSET, &out[body_start..]) as u64;
    check.enc(&mut out);
    out
}

pub(super) fn decode_entry(buf: &[u8], key: u128) -> Option<StageTranslation> {
    let header = MAGIC.len() + 4 + 16;
    if buf.len() < header + 1 + 8 || &buf[..4] != MAGIC {
        return None;
    }
    let mut d = Dec::new(&buf[4..header]);
    if u32::dec(&mut d)? != FORMAT_VERSION || u128::from_le_bytes(buf[8..header].try_into().ok()?) != key {
        return None;
    }
    let (body, check) = buf[header..].split_at(buf.len() - header - 8);
    if fnv128(FNV128_OFFSET, body) as u64 != u64::from_le_bytes(check.try_into().ok()?) {
        return None;
    }
    let mut d = Dec::new(body);
    let value = match u8::dec(&mut d)? {
        0 => StageTranslation::Validated(Box::new(TranslatedStageData::dec(&mut d)?)),
        1 => StageTranslation::NotValidated,
        2 => StageTranslation::Error(String::dec(&mut d)?),
        _ => return None,
    };
    d.is_empty().then_some(value)
}

/// Translate one stage through `translate_with_all_hints_tracked`, reusing the cached result when
/// `cache` holds one for exactly these inputs.
#[allow(clippy::too_many_arguments)]
pub(super) fn translate_stage_cached(
    cache: Option<&ShaderDiskCache>,
    bytes: &[u8],
    options: &Rdna2TranslateOptions,
    sample: Option<&BTreeMap<(u32, u32), MrtOutputType>>,
    storage: Option<&BTreeMap<(u32, u32), StorageFormat>>,
    swizzle: Option<&BTreeMap<(u32, u32), SrvComponentMapping>>,
    tracker: Option<&HintApplyTracker>,
    strict_hints: bool,
) -> StageTranslation {
    let key = cache.map(|c| c.key(bytes, options, sample, storage, swizzle, strict_hints));
    if let (Some(c), Some(k)) = (cache, key)
        && let Some(hit) = c.get(k)
    {
        let has_any_hints = sample.is_some_and(|s| !s.is_empty())
            || storage.is_some_and(|s| !s.is_empty())
            || swizzle.is_some_and(|s| !s.is_empty());
        if has_any_hints && let Some(t) = tracker {
            t.record_cache_hit();
        }
        return hit;
    }
    let value = match translate_with_all_hints_tracked(
        bytes,
        options,
        sample,
        storage,
        swizzle,
        tracker,
        strict_hints,
    ) {
        Ok(out) if out.naga_validated => {
            StageTranslation::Validated(Box::new(TranslatedStageData::from_output(out)))
        }
        Ok(_) => StageTranslation::NotValidated,
        Err(err) => StageTranslation::Error(err.to_string()),
    };
    if let (Some(c), Some(k)) = (cache, key) {
        c.put(k, &value);
    }
    value
}

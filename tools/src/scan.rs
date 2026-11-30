use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use crate::rpf9::{
    RPF7_MAGIC, RPF7_MAGIC_LE, RPF8_MAGIC, RPF8_MAGIC_LE, RPF9_MAGIC, RPF9_MAGIC_LE,
    push_json_escaped,
};

const ABI_VERSION: u32 = 1;

/// Maximum directory recursion depth during a scan to prevent stack overflow
/// on pathologically deep trees or OS-level directory loops.
pub const MAX_SCAN_DEPTH: usize = 64;

/// Number of header bytes probed per file.
///
/// 520 bytes (`0x208`) covers DOS/PE headers at common offsets, full 24-byte RPF headers,
/// shader/audio magic bytes, text prefixes, and Xbox `msft-xvd` magic at both offset `0x000`
/// and the standard XVD header offset `0x200`.
const HEADER_PROBE_BYTES: usize = 0x208;

/// Case-insensitive temporary download suffixes used by torrent clients and browsers.
pub const INCOMPLETE_SUFFIXES: &[&str] = &[
    ".!qb",
    ".part",
    ".crdownload",
    ".tmp",
    ".download",
    ".aria2",
    ".bc!",
];

const XVD_MAGIC: &[u8; 8] = b"msft-xvd";
const XVD_STANDARD_OFFSET: usize = 0x200;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FileCategory {
    PeExecutable,
    RpfArchive,
    XboxContainer,
    ShaderOrAudio,
    MetadataOrConfig,
    Other,
}

impl FileCategory {
    pub const ALL: [FileCategory; 6] = [
        FileCategory::PeExecutable,
        FileCategory::RpfArchive,
        FileCategory::XboxContainer,
        FileCategory::ShaderOrAudio,
        FileCategory::MetadataOrConfig,
        FileCategory::Other,
    ];

    pub fn json_key(self) -> &'static str {
        match self {
            FileCategory::PeExecutable => "pe_executable",
            FileCategory::RpfArchive => "rpf_archive",
            FileCategory::XboxContainer => "xbox_container",
            FileCategory::ShaderOrAudio => "shader_or_audio",
            FileCategory::MetadataOrConfig => "metadata_or_config",
            FileCategory::Other => "other",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            FileCategory::PeExecutable => "PeExecutable",
            FileCategory::RpfArchive => "RpfArchive",
            FileCategory::XboxContainer => "XboxContainer",
            FileCategory::ShaderOrAudio => "ShaderOrAudio",
            FileCategory::MetadataOrConfig => "MetadataOrConfig",
            FileCategory::Other => "Other",
        }
    }

    fn index(self) -> usize {
        match self {
            FileCategory::PeExecutable => 0,
            FileCategory::RpfArchive => 1,
            FileCategory::XboxContainer => 2,
            FileCategory::ShaderOrAudio => 3,
            FileCategory::MetadataOrConfig => 4,
            FileCategory::Other => 5,
        }
    }
}

impl fmt::Display for FileCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_label())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncompleteReason {
    TempSuffix(String),
    EmptyFile,
    SparseOrZeroHeader,
    Unreadable(String),
}

impl IncompleteReason {
    pub fn json_code(&self) -> &'static str {
        match self {
            IncompleteReason::TempSuffix(_) => "temp_suffix",
            IncompleteReason::EmptyFile => "empty_file",
            IncompleteReason::SparseOrZeroHeader => "sparse_zero_header",
            IncompleteReason::Unreadable(_) => "unreadable",
        }
    }

    pub fn detail(&self) -> String {
        match self {
            IncompleteReason::TempSuffix(suffix) => format!(
                "temporary download suffix {}",
                sanitize_diagnostic_text(suffix)
            ),
            IncompleteReason::EmptyFile => "zero-byte file".to_string(),
            IncompleteReason::SparseOrZeroHeader => {
                "unallocated/zero-filled header bytes".to_string()
            }
            IncompleteReason::Unreadable(kind) => {
                format!("file unreadable ({})", sanitize_diagnostic_text(kind))
            }
        }
    }
}

impl fmt::Display for IncompleteReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedFile {
    pub rel_path: String,
    pub size: u64,
    pub category: FileCategory,
    pub format_tag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompleteFile {
    pub rel_path: String,
    pub size: u64,
    pub reason: IncompleteReason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NextStep {
    pub id: String,
    pub title: String,
    pub command: String,
    pub ready_files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanReport {
    pub total_files: usize,
    pub total_bytes: u64,
    pub completed_count: usize,
    pub completed_bytes: u64,
    pub incomplete_count: usize,
    pub incomplete_bytes: u64,
    pub skipped_dirs: usize,
    pub completed: Vec<ScannedFile>,
    pub incomplete: Vec<IncompleteFile>,
    pub next_steps: Vec<NextStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileProbe {
    Complete {
        category: FileCategory,
        format_tag: Option<String>,
    },
    Incomplete(IncompleteReason),
}

/// Parses a `.env` file body into key-value pairs, ignoring blank lines and `#` comments,
/// stripping optional `export ` prefixes, matching surrounding single/double quotes,
/// and removing trailing inline comments.
pub fn parse_dotenv_str(content: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let content = content.strip_prefix('\u{FEFF}').unwrap_or(content);

    for raw_line in content.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("export ") {
            line = rest.trim_start();
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        if key.is_empty() {
            continue;
        }
        let val = parse_dotenv_value(raw_val);
        map.insert(key.to_string(), val);
    }

    map
}

fn parse_dotenv_value(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    if let Some(rest) = trimmed.strip_prefix('"') {
        if let Some(end_idx) = rest.find('"') {
            return rest[..end_idx].to_string();
        }
        return rest.trim_end_matches('"').to_string();
    }

    if let Some(rest) = trimmed.strip_prefix('\'') {
        if let Some(end_idx) = rest.find('\'') {
            return rest[..end_idx].to_string();
        }
        return rest.trim_end_matches('\'').to_string();
    }

    // Unquoted value: strip inline comment when `#` starts the value or follows whitespace.
    let mut prev_ws = true;
    for (idx, ch) in trimmed.char_indices() {
        if ch == '#' && prev_ws {
            return trimmed[..idx].trim_end().to_string();
        }
        prev_ws = ch.is_whitespace();
    }

    trimmed.to_string()
}

/// Reads a single key from a specific `.env` file if present and non-empty.
pub fn read_dotenv_file_key(env_path: &Path, key: &str) -> Option<String> {
    let text = fs::read_to_string(env_path).ok()?;
    let values = parse_dotenv_str(&text);
    values.get(key).and_then(|v| {
        let trimmed = v.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

/// Walks upward from `start_dir` to locate a `.env` file (stopping after checking the repo root).
pub fn find_dotenv_path(start_dir: &Path) -> Option<PathBuf> {
    for dir in start_dir.ancestors() {
        let candidate = dir.join(".env");
        if candidate.is_file() {
            return Some(candidate);
        }
        if dir.join(".git").exists() {
            break;
        }
    }
    None
}

/// Resolves a config key from the process environment first, then `.env` in CWD or repo root.
pub fn resolve_env_key(key: &str) -> Option<String> {
    if let Ok(val) = env::var(key) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    if let Ok(cwd) = env::current_dir()
        && let Some(env_path) = find_dotenv_path(&cwd)
        && let Some(val) = read_dotenv_file_key(&env_path, key)
    {
        return Some(val);
    }

    if let Ok(exe) = env::current_exe()
        && let Some(exe_dir) = exe.parent()
        && let Some(env_path) = find_dotenv_path(exe_dir)
        && let Some(val) = read_dotenv_file_key(&env_path, key)
    {
        return Some(val);
    }

    None
}

/// Resolves `GTA6_GAME_DIR` from environment or `.env`.
pub fn resolve_game_dir_from_env() -> Option<PathBuf> {
    resolve_env_key("GTA6_GAME_DIR").map(PathBuf::from)
}

fn ends_with_ignore_ascii_case(haystack: &str, suffix: &str) -> bool {
    let h = haystack.as_bytes();
    let s = suffix.as_bytes();
    h.len() >= s.len() && h[h.len() - s.len()..].eq_ignore_ascii_case(s)
}

/// Returns the matching temporary download suffix (lowercased) if `path` looks like an in-progress download.
pub fn matching_incomplete_suffix(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;
    INCOMPLETE_SUFFIXES
        .iter()
        .copied()
        .find(|suffix| ends_with_ignore_ascii_case(name, suffix))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KnownExt {
    Exe,
    Dll,
    Rpf,
    Xvd,
    Xvc,
    Msixvc,
    Spv,
    Cso,
    Dxil,
    Awc,
    Opus,
    Wem,
    Xml,
    Json,
    Meta,
    Txt,
    Ini,
    Config,
}

impl KnownExt {
    fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        match ext.len() {
            3 => {
                if ext.eq_ignore_ascii_case("rpf") {
                    Some(Self::Rpf)
                } else if ext.eq_ignore_ascii_case("exe") {
                    Some(Self::Exe)
                } else if ext.eq_ignore_ascii_case("dll") {
                    Some(Self::Dll)
                } else if ext.eq_ignore_ascii_case("xvd") {
                    Some(Self::Xvd)
                } else if ext.eq_ignore_ascii_case("xvc") {
                    Some(Self::Xvc)
                } else if ext.eq_ignore_ascii_case("spv") {
                    Some(Self::Spv)
                } else if ext.eq_ignore_ascii_case("cso") {
                    Some(Self::Cso)
                } else if ext.eq_ignore_ascii_case("awc") {
                    Some(Self::Awc)
                } else if ext.eq_ignore_ascii_case("wem") {
                    Some(Self::Wem)
                } else if ext.eq_ignore_ascii_case("xml") {
                    Some(Self::Xml)
                } else if ext.eq_ignore_ascii_case("txt") {
                    Some(Self::Txt)
                } else if ext.eq_ignore_ascii_case("ini") {
                    Some(Self::Ini)
                } else {
                    None
                }
            }
            4 => {
                if ext.eq_ignore_ascii_case("meta") {
                    Some(Self::Meta)
                } else if ext.eq_ignore_ascii_case("json") {
                    Some(Self::Json)
                } else if ext.eq_ignore_ascii_case("dxil") {
                    Some(Self::Dxil)
                } else if ext.eq_ignore_ascii_case("opus") {
                    Some(Self::Opus)
                } else {
                    None
                }
            }
            6 => {
                if ext.eq_ignore_ascii_case("config") {
                    Some(Self::Config)
                } else if ext.eq_ignore_ascii_case("msixvc") {
                    Some(Self::Msixvc)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn lower_tag(self) -> &'static str {
        match self {
            Self::Exe => "exe",
            Self::Dll => "dll",
            Self::Rpf => "rpf",
            Self::Xvd => "xvd",
            Self::Xvc => "xvc",
            Self::Msixvc => "msixvc",
            Self::Spv => "spv",
            Self::Cso => "cso",
            Self::Dxil => "dxil",
            Self::Awc => "awc",
            Self::Opus => "opus",
            Self::Wem => "wem",
            Self::Xml => "xml",
            Self::Json => "json",
            Self::Meta => "meta",
            Self::Txt => "txt",
            Self::Ini => "ini",
            Self::Config => "config",
        }
    }
}

fn read_prefix_into(file: &mut fs::File, buf: &mut [u8]) -> io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(total)
}

fn read_exact_at_into(file: &mut fs::File, offset: u64, buf: &mut [u8]) -> io::Result<bool> {
    file.seek(SeekFrom::Start(offset))?;
    let mut total = 0;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => return Ok(false),
            Ok(n) => total += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(true)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeKind {
    Pe64X86_64,
    Pe64Arm64,
    Pe64Other,
    Pe32,
    NotPe,
}

fn inspect_pe_header(file: &mut fs::File, prefix: &[u8], file_size: u64) -> io::Result<PeKind> {
    if prefix.len() < 0x40 || &prefix[0..2] != b"MZ" {
        return Ok(PeKind::NotPe);
    }

    let e_lfanew =
        u32::from_le_bytes([prefix[0x3C], prefix[0x3D], prefix[0x3E], prefix[0x3F]]) as u64;
    let Some(min_pe_end) = e_lfanew.checked_add(26) else {
        return Ok(PeKind::NotPe);
    };
    if min_pe_end > file_size {
        return Ok(PeKind::NotPe);
    }

    let mut pe_stack = [0u8; 26];
    let pe_bytes: &[u8] = if let Ok(end_usize) = usize::try_from(min_pe_end)
        && end_usize <= prefix.len()
    {
        let start_usize = e_lfanew as usize;
        &prefix[start_usize..end_usize]
    } else if read_exact_at_into(file, e_lfanew, &mut pe_stack)? {
        &pe_stack
    } else {
        return Ok(PeKind::NotPe);
    };

    if &pe_bytes[0..4] != b"PE\0\0" {
        return Ok(PeKind::NotPe);
    }

    let machine = u16::from_le_bytes([pe_bytes[4], pe_bytes[5]]);
    let opt_header_size = u16::from_le_bytes([pe_bytes[20], pe_bytes[21]]);
    if opt_header_size < 2 {
        return Ok(PeKind::NotPe);
    }

    let opt_magic = u16::from_le_bytes([pe_bytes[24], pe_bytes[25]]);
    match opt_magic {
        0x020B => match machine {
            0x8664 => Ok(PeKind::Pe64X86_64),
            0xAA64 => Ok(PeKind::Pe64Arm64),
            _ => Ok(PeKind::Pe64Other),
        },
        0x010B => Ok(PeKind::Pe32),
        _ => Ok(PeKind::NotPe),
    }
}

fn has_xvd_magic(prefix: &[u8]) -> bool {
    if prefix.len() >= XVD_MAGIC.len() && &prefix[..XVD_MAGIC.len()] == XVD_MAGIC {
        return true;
    }
    if prefix.len() >= XVD_STANDARD_OFFSET + XVD_MAGIC.len()
        && &prefix[XVD_STANDARD_OFFSET..XVD_STANDARD_OFFSET + XVD_MAGIC.len()] == XVD_MAGIC
    {
        return true;
    }
    false
}

fn is_all_zero(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        if u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]) != 0
        {
            return false;
        }
    }
    rem.iter().all(|&b| b == 0)
}

fn sanitized_io_kind_str(err: &io::Error) -> &'static str {
    match err.kind() {
        io::ErrorKind::NotFound => "not_found",
        io::ErrorKind::PermissionDenied => "permission_denied",
        io::ErrorKind::InvalidInput => "invalid_input",
        io::ErrorKind::InvalidData => "invalid_data",
        io::ErrorKind::TimedOut => "timed_out",
        io::ErrorKind::WouldBlock => "would_block",
        io::ErrorKind::Interrupted => "interrupted",
        io::ErrorKind::UnexpectedEof => "unexpected_eof",
        _ => "io_error",
    }
}

fn strip_control_chars_cow(s: &str) -> Cow<'_, str> {
    if !s.chars().any(char::is_control) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(s.chars().filter(|c| !c.is_control()).collect())
    }
}

/// Extracts a sanitized basename label from a path string, stripping all host directory
/// prefixes (Unix roots, Windows drive letters, UNC paths, extended-length prefixes)
/// and ASCII control characters.
pub fn sanitize_basename_str(raw: &str) -> String {
    let cleaned = strip_control_chars_cow(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return "<root>".to_string();
    }

    let mut last_valid: Option<&str> = None;
    for seg in trimmed.split(['/', '\\']) {
        let seg = seg.trim();
        if seg.is_empty() || seg == "." || seg == ".." || seg == "?" {
            continue;
        }
        let b = seg.as_bytes();
        if b.len() == 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            continue;
        }
        last_valid = Some(seg);
    }

    match last_valid {
        Some(seg) => {
            let b = seg.as_bytes();
            let without_drive = if b.len() > 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
                &seg[2..]
            } else {
                seg
            };
            if without_drive.is_empty() || without_drive == "." || without_drive == ".." {
                "<root>".to_string()
            } else {
                without_drive.to_string()
            }
        }
        None => "<root>".to_string(),
    }
}

/// Extracts a sanitized basename label from `path` (never leaking parent host directories).
pub fn sanitize_basename(path: &Path) -> String {
    sanitize_basename_str(&path.to_string_lossy())
}

fn is_already_clean_relative_label(raw: &str) -> bool {
    if raw.is_empty() || raw.trim() != raw {
        return false;
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    if bytes[0] == b'/' || raw.contains('\\') || raw.chars().any(char::is_control) {
        return false;
    }
    raw.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn sanitize_relative_label_cow(raw: &str) -> Cow<'_, str> {
    if is_already_clean_relative_label(raw) {
        return Cow::Borrowed(raw);
    }
    let cleaned = strip_control_chars_cow(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Cow::Borrowed("<root>");
    }

    let bytes = trimmed.as_bytes();
    let has_drive_prefix = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let is_absolute = trimmed.starts_with('/') || trimmed.starts_with('\\') || has_drive_prefix;

    if is_absolute || trimmed.split(['/', '\\']).any(|seg| seg == "..") {
        return Cow::Owned(sanitize_basename_str(trimmed));
    }

    let mut out = String::with_capacity(trimmed.len());
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(seg);
    }

    if out.is_empty() {
        Cow::Borrowed("<root>")
    } else {
        Cow::Owned(out)
    }
}

/// Normalizes and sanitizes a relative path label for serialized outputs.
///
/// - Converts backslashes to forward slashes and strips ASCII control characters.
/// - Collapses host-absolute paths (leading `/` or `\`, Windows drive prefixes `X:`) or paths
///   containing parent traversal (`..`) down to only their sanitized basename so host directory
///   structures never leak into JSON or human reports.
pub fn sanitize_relative_label(raw: &str) -> String {
    sanitize_relative_label_cow(raw).into_owned()
}

fn looks_like_host_path(token: &str) -> bool {
    let trimmed = token.trim_matches(|c: char| {
        matches!(c, '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';')
    });
    if trimmed.is_empty() {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if has_drive || trimmed.starts_with('/') || trimmed.starts_with('\\') || trimmed.contains('\\')
    {
        return true;
    }
    trimmed.split('/').any(|seg| seg == "..")
}

fn push_sanitized_single_word(out: &mut String, word: &str) {
    if let Some((lhs, rhs)) = word.split_once('=')
        && looks_like_host_path(rhs)
    {
        let rhs_clean = rhs.trim_end_matches(':');
        out.push_str(lhs);
        out.push('=');
        out.push_str(&sanitize_basename_str(rhs_clean));
        return;
    }
    if looks_like_host_path(word) {
        let stripped = word.trim_matches(|c: char| {
            matches!(c, '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';')
        });
        let stripped = if stripped.len() > 2 {
            stripped.trim_end_matches(':')
        } else {
            stripped
        };
        out.push_str(&sanitize_basename_str(stripped));
        return;
    }
    out.push_str(word);
}

fn is_already_clean_diagnostic_text(raw: &str) -> bool {
    if raw.is_empty() || raw.starts_with(' ') || raw.ends_with(' ') {
        return false;
    }
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch.is_control() || (ch != ' ' && ch.is_whitespace()) {
            return false;
        }
        if ch == ' ' {
            if prev_space {
                return false;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
    }
    for word in raw.split(' ') {
        if let Some((_, rhs)) = word.split_once('=')
            && looks_like_host_path(rhs)
        {
            return false;
        }
        if looks_like_host_path(word) {
            return false;
        }
    }
    true
}

fn sanitize_diagnostic_text_cow(raw: &str) -> Cow<'_, str> {
    if is_already_clean_diagnostic_text(raw) {
        return Cow::Borrowed(raw);
    }

    let normalized: Cow<'_, str> = if raw.chars().any(char::is_control) {
        let mut buf = String::with_capacity(raw.len());
        for c in raw.chars() {
            if c.is_control() {
                if matches!(c, '\n' | '\r' | '\t') {
                    buf.push(' ');
                }
            } else {
                buf.push(c);
            }
        }
        Cow::Owned(buf)
    } else {
        Cow::Borrowed(raw)
    };

    let mut out = String::with_capacity(normalized.len());
    for word in normalized.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        push_sanitized_single_word(&mut out, word);
    }

    if out.is_empty() {
        Cow::Borrowed("unknown")
    } else {
        Cow::Owned(out)
    }
}

/// Sanitizes diagnostic text so embedded host-absolute paths and control characters
/// never leak into serialized reports or error summaries.
pub fn sanitize_diagnostic_text(raw: &str) -> String {
    sanitize_diagnostic_text_cow(raw).into_owned()
}

/// Formats an `io::Error` for diagnostics using only the sanitized basename of `target`
/// and a fixed error-kind code (never exposing host directory paths or raw OS strings).
pub fn format_sanitized_io_error(context: &str, target: &Path, err: &io::Error) -> String {
    let safe_context = sanitize_diagnostic_text_cow(context);
    let label = sanitize_basename(target);
    let kind = sanitized_io_kind_str(err);
    format!("{safe_context} ({label}): {kind}")
}

/// Checked `u64` byte-size accumulation across an iterator of sizes.
/// Returns `None` if the sum would overflow `u64::MAX`.
#[allow(dead_code)]
pub fn checked_sum_bytes<I>(sizes: I) -> Option<u64>
where
    I: IntoIterator<Item = u64>,
{
    sizes
        .into_iter()
        .try_fold(0u64, |acc, size| acc.checked_add(size))
}

/// Saturating `u64` byte-size accumulation across an iterator of sizes.
/// Never wraps or panics on overflow; clamps to `u64::MAX`.
pub fn saturating_sum_bytes<I>(sizes: I) -> u64
where
    I: IntoIterator<Item = u64>,
{
    sizes
        .into_iter()
        .fold(0u64, |acc, size| acc.saturating_add(size))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawIncompleteReason {
    TempSuffix(&'static str),
    EmptyFile,
    SparseOrZeroHeader,
    Unreadable(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawFileProbe {
    Complete {
        category: FileCategory,
        format_tag: Option<&'static str>,
    },
    Incomplete(RawIncompleteReason),
}

fn probe_file_raw(path: &Path, size: u64) -> RawFileProbe {
    if let Some(suffix) = matching_incomplete_suffix(path) {
        return RawFileProbe::Incomplete(RawIncompleteReason::TempSuffix(suffix));
    }

    if size == 0 {
        return RawFileProbe::Incomplete(RawIncompleteReason::EmptyFile);
    }

    let mut file = match fs::File::open(path) {
        Ok(f) => f,
        Err(err) => {
            return RawFileProbe::Incomplete(RawIncompleteReason::Unreadable(
                sanitized_io_kind_str(&err),
            ));
        }
    };

    let to_read =
        usize::try_from(size.min(HEADER_PROBE_BYTES as u64)).unwrap_or(HEADER_PROBE_BYTES);
    let mut prefix_buf = [0u8; HEADER_PROBE_BYTES];
    let read_len = match read_prefix_into(&mut file, &mut prefix_buf[..to_read]) {
        Ok(n) => n,
        Err(err) => {
            return RawFileProbe::Incomplete(RawIncompleteReason::Unreadable(
                sanitized_io_kind_str(&err),
            ));
        }
    };

    if read_len == 0 {
        return RawFileProbe::Incomplete(RawIncompleteReason::EmptyFile);
    }
    let prefix = &prefix_buf[..read_len];
    let ext = KnownExt::from_path(path);

    // 1. Sparse / zero-filled header checks for known binary formats.
    if let Some(known_ext) = ext {
        match known_ext {
            KnownExt::Exe | KnownExt::Dll => {
                if prefix.len() < 2 || (prefix[0] == 0x00 && prefix[1] == 0x00) {
                    return RawFileProbe::Incomplete(RawIncompleteReason::SparseOrZeroHeader);
                }
            }
            KnownExt::Rpf => {
                if prefix.len() < 4 || prefix[0..4] == [0x00, 0x00, 0x00, 0x00] {
                    return RawFileProbe::Incomplete(RawIncompleteReason::SparseOrZeroHeader);
                }
            }
            KnownExt::Xvd | KnownExt::Xvc | KnownExt::Msixvc => {
                if !has_xvd_magic(prefix) && is_all_zero(prefix) {
                    return RawFileProbe::Incomplete(RawIncompleteReason::SparseOrZeroHeader);
                }
            }
            KnownExt::Spv
            | KnownExt::Cso
            | KnownExt::Dxil
            | KnownExt::Awc
            | KnownExt::Opus
            | KnownExt::Wem => {
                let check_len = prefix.len().min(4);
                if is_all_zero(&prefix[..check_len]) {
                    return RawFileProbe::Incomplete(RawIncompleteReason::SparseOrZeroHeader);
                }
            }
            KnownExt::Xml
            | KnownExt::Json
            | KnownExt::Meta
            | KnownExt::Txt
            | KnownExt::Ini
            | KnownExt::Config => {
                if is_all_zero(prefix) {
                    return RawFileProbe::Incomplete(RawIncompleteReason::SparseOrZeroHeader);
                }
            }
        }
    }

    // 2. Magic-based classification for completed files.
    if prefix.len() >= 4 {
        let magic4 = [prefix[0], prefix[1], prefix[2], prefix[3]];
        if magic4 == RPF9_MAGIC || magic4 == RPF9_MAGIC_LE {
            return RawFileProbe::Complete {
                category: FileCategory::RpfArchive,
                format_tag: Some("RPF9"),
            };
        }
        if magic4 == RPF8_MAGIC || magic4 == RPF8_MAGIC_LE {
            return RawFileProbe::Complete {
                category: FileCategory::RpfArchive,
                format_tag: Some("RPF8"),
            };
        }
        if magic4 == RPF7_MAGIC || magic4 == RPF7_MAGIC_LE {
            return RawFileProbe::Complete {
                category: FileCategory::RpfArchive,
                format_tag: Some("RPF7"),
            };
        }
    }

    if matches!(ext, Some(KnownExt::Exe | KnownExt::Dll)) {
        match inspect_pe_header(&mut file, prefix, size) {
            Ok(PeKind::Pe64X86_64) => {
                return RawFileProbe::Complete {
                    category: FileCategory::PeExecutable,
                    format_tag: Some("PE64/x86-64"),
                };
            }
            Ok(PeKind::Pe64Arm64) => {
                return RawFileProbe::Complete {
                    category: FileCategory::PeExecutable,
                    format_tag: Some("PE64/ARM64"),
                };
            }
            Ok(PeKind::Pe64Other) => {
                return RawFileProbe::Complete {
                    category: FileCategory::PeExecutable,
                    format_tag: Some("PE64"),
                };
            }
            Ok(PeKind::Pe32) => {
                return RawFileProbe::Complete {
                    category: FileCategory::Other,
                    format_tag: Some("PE32"),
                };
            }
            Ok(PeKind::NotPe) => {}
            Err(err) => {
                return RawFileProbe::Incomplete(RawIncompleteReason::Unreadable(
                    sanitized_io_kind_str(&err),
                ));
            }
        }
    }

    if has_xvd_magic(prefix) {
        return RawFileProbe::Complete {
            category: FileCategory::XboxContainer,
            format_tag: Some("msft-xvd"),
        };
    }

    // 3. Extension-based classification for completed files.
    if let Some(known_ext) = ext {
        match known_ext {
            KnownExt::Xvd | KnownExt::Xvc | KnownExt::Msixvc => {
                return RawFileProbe::Complete {
                    category: FileCategory::XboxContainer,
                    format_tag: Some(known_ext.lower_tag()),
                };
            }
            KnownExt::Spv
            | KnownExt::Cso
            | KnownExt::Dxil
            | KnownExt::Awc
            | KnownExt::Opus
            | KnownExt::Wem => {
                return RawFileProbe::Complete {
                    category: FileCategory::ShaderOrAudio,
                    format_tag: Some(known_ext.lower_tag()),
                };
            }
            KnownExt::Xml
            | KnownExt::Json
            | KnownExt::Meta
            | KnownExt::Txt
            | KnownExt::Ini
            | KnownExt::Config => {
                return RawFileProbe::Complete {
                    category: FileCategory::MetadataOrConfig,
                    format_tag: Some(known_ext.lower_tag()),
                };
            }
            KnownExt::Exe | KnownExt::Dll | KnownExt::Rpf => {}
        }
    }

    RawFileProbe::Complete {
        category: FileCategory::Other,
        format_tag: None,
    }
}

/// Probes a single file read-only to determine whether it is incomplete or completed
/// (and if completed, its [`FileCategory`] and optional format tag).
pub fn probe_file(path: &Path, size: u64) -> FileProbe {
    match probe_file_raw(path, size) {
        RawFileProbe::Complete {
            category,
            format_tag,
        } => FileProbe::Complete {
            category,
            format_tag: format_tag.map(str::to_string),
        },
        RawFileProbe::Incomplete(RawIncompleteReason::TempSuffix(s)) => {
            FileProbe::Incomplete(IncompleteReason::TempSuffix(s.to_string()))
        }
        RawFileProbe::Incomplete(RawIncompleteReason::EmptyFile) => {
            FileProbe::Incomplete(IncompleteReason::EmptyFile)
        }
        RawFileProbe::Incomplete(RawIncompleteReason::SparseOrZeroHeader) => {
            FileProbe::Incomplete(IncompleteReason::SparseOrZeroHeader)
        }
        RawFileProbe::Incomplete(RawIncompleteReason::Unreadable(k)) => {
            FileProbe::Incomplete(IncompleteReason::Unreadable(k.to_string()))
        }
    }
}

/// Returns `true` if `path` appears complete and safe to include in an incremental manifest/bootset.
pub fn is_file_complete(path: &Path, size: u64) -> bool {
    matches!(probe_file_raw(path, size), RawFileProbe::Complete { .. })
}

fn normalize_rel_path(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let mut out = String::new();
    for component in rel.components() {
        match component {
            Component::Normal(seg) => {
                let lossy = seg.to_string_lossy();
                let cleaned = strip_control_chars_cow(&lossy);
                if !cleaned.is_empty() {
                    if !out.is_empty() {
                        out.push('/');
                    }
                    out.push_str(&cleaned);
                }
            }
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir | Component::ParentDir => {
                return None;
            }
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn canonical_dir_key(dir: &Path) -> PathBuf {
    fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf())
}

fn scan_dir_recursive(
    root: &Path,
    dir: &Path,
    depth: usize,
    visited_dirs: &mut BTreeSet<PathBuf>,
    completed: &mut BTreeMap<String, ScannedFile>,
    incomplete: &mut BTreeMap<String, IncompleteFile>,
    skipped_dirs: &mut usize,
) {
    let initial_prefix = if root == dir {
        String::new()
    } else {
        normalize_rel_path(root, dir).unwrap_or_default()
    };
    scan_dir_recursive_with_prefix(
        dir,
        &initial_prefix,
        depth,
        visited_dirs,
        completed,
        incomplete,
        skipped_dirs,
    );
}

fn scan_dir_recursive_with_prefix(
    dir: &Path,
    rel_prefix: &str,
    depth: usize,
    visited_dirs: &mut BTreeSet<PathBuf>,
    completed: &mut BTreeMap<String, ScannedFile>,
    incomplete: &mut BTreeMap<String, IncompleteFile>,
    skipped_dirs: &mut usize,
) {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(_) => {
            *skipped_dirs = skipped_dirs.saturating_add(1);
            return;
        }
    };

    // Collect immediate directory children in deterministic lexicographical order
    // before inspecting metadata or recursing.
    let mut sorted_entries: Vec<(String, fs::DirEntry)> = Vec::new();
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let file_name = entry.file_name();
        let lossy = file_name.to_string_lossy();
        let cleaned = strip_control_chars_cow(&lossy);
        let rel_path = if cleaned.is_empty() {
            if rel_prefix.is_empty() {
                continue;
            }
            rel_prefix.to_string()
        } else if rel_prefix.is_empty() {
            cleaned.into_owned()
        } else {
            let mut s = String::with_capacity(rel_prefix.len() + 1 + cleaned.len());
            s.push_str(rel_prefix);
            s.push('/');
            s.push_str(&cleaned);
            s
        };
        sorted_entries.push((rel_path, entry));
    }
    sorted_entries.sort_by(|a, b| a.0.cmp(&b.0));

    // Match BTreeMap deduplication semantics (keep last entry for identical normalized rel_path).
    let mut idx = 0usize;
    while idx < sorted_entries.len() {
        while idx + 1 < sorted_entries.len() && sorted_entries[idx].0 == sorted_entries[idx + 1].0
        {
            idx += 1;
        }
        let (rel_path, entry) = {
            let mut tmp = (String::new(), idx);
            std::mem::swap(&mut tmp.0, &mut sorted_entries[idx].0);
            (tmp.0, &sorted_entries[tmp.1].1)
        };
        idx += 1;

        let sym_meta = match entry.metadata() {
            Ok(m) => m,
            Err(err) => {
                incomplete.insert(
                    rel_path.clone(),
                    IncompleteFile {
                        rel_path,
                        size: 0,
                        reason: IncompleteReason::Unreadable(sanitized_io_kind_str(&err).to_string()),
                    },
                );
                continue;
            }
        };

        // Never follow symlinks: prevents symlink cycles and host-filesystem escapes.
        if sym_meta.file_type().is_symlink() {
            let points_to_dir_or_loop = sym_meta.is_dir()
                || match fs::metadata(entry.path()) {
                    Ok(target_meta) => target_meta.is_dir(),
                    Err(_) => true,
                };
            if points_to_dir_or_loop {
                *skipped_dirs = skipped_dirs.saturating_add(1);
            }
            continue;
        }

        if sym_meta.is_dir() {
            if depth >= MAX_SCAN_DEPTH {
                *skipped_dirs = skipped_dirs.saturating_add(1);
                continue;
            }
            let path = entry.path();
            let dir_key = canonical_dir_key(&path);
            if !visited_dirs.insert(dir_key) {
                *skipped_dirs = skipped_dirs.saturating_add(1);
                continue;
            }
            scan_dir_recursive_with_prefix(
                &path,
                &rel_path,
                depth.saturating_add(1),
                visited_dirs,
                completed,
                incomplete,
                skipped_dirs,
            );
        } else if sym_meta.is_file() {
            let size = sym_meta.len();
            let path = entry.path();
            match probe_file(&path, size) {
                FileProbe::Complete {
                    category,
                    format_tag,
                } => {
                    completed.insert(
                        rel_path.clone(),
                        ScannedFile {
                            rel_path,
                            size,
                            category,
                            format_tag,
                        },
                    );
                }
                FileProbe::Incomplete(reason) => {
                    incomplete.insert(
                        rel_path.clone(),
                        IncompleteFile {
                            rel_path,
                            size,
                            reason,
                        },
                    );
                }
            }
        }
    }
}

fn build_next_steps(completed: &[ScannedFile], incomplete: &[IncompleteFile]) -> Vec<NextStep> {
    let mut steps = Vec::with_capacity(5);
    let mut pe_files: Vec<&ScannedFile> = Vec::new();
    let mut rpf_files: Vec<&ScannedFile> = Vec::new();
    let mut bootset_ready: Vec<String> = Vec::new();
    let mut spv_ready: Vec<String> = Vec::new();

    for f in completed {
        match f.category {
            FileCategory::PeExecutable => pe_files.push(f),
            FileCategory::RpfArchive => rpf_files.push(f),
            FileCategory::ShaderOrAudio if f.format_tag.as_deref() == Some("spv") => {
                spv_ready.push(f.rel_path.clone());
            }
            _ => {}
        }
        if ends_with_ignore_ascii_case(&f.rel_path, ".rpf")
            || ends_with_ignore_ascii_case(&f.rel_path, ".config")
        {
            bootset_ready.push(f.rel_path.clone());
        }
    }

    // 1. PE64 executables ready for Track 1 (R1) import inspection.
    pe_files.sort_by(|a, b| {
        let a_is_exe = ends_with_ignore_ascii_case(&a.rel_path, ".exe");
        let b_is_exe = ends_with_ignore_ascii_case(&b.rel_path, ".exe");
        b_is_exe
            .cmp(&a_is_exe)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    if let Some(first_pe) = pe_files.first() {
        let ready_files = pe_files.iter().map(|f| f.rel_path.clone()).collect();
        steps.push(NextStep {
            id: "recomp-imports".to_string(),
            title: "Inspect completed PE64 executables with playgta6-recomp (R1)".to_string(),
            command: format!(
                "cargo run -p playgta6-recomp -- <GTA6_GAME_DIR>/{} --out work",
                first_pe.rel_path
            ),
            ready_files,
        });
    }

    // 2. RPF archives ready for header inspection & bootset generation.
    if !rpf_files.is_empty() {
        let first_rpf = rpf_files
            .iter()
            .find(|f| f.format_tag.as_deref() == Some("RPF9"))
            .unwrap_or(&rpf_files[0]);
        let ready_files = rpf_files.iter().map(|f| f.rel_path.clone()).collect();
        steps.push(NextStep {
            id: "rpf9-inspect".to_string(),
            title: "Inspect completed RPF archive headers (W4)".to_string(),
            command: format!(
                "cargo run -p playgta6-tools -- inspect-rpf <GTA6_GAME_DIR>/{}",
                first_rpf.rel_path
            ),
            ready_files,
        });
    }

    // 3. Bootset generation if any completed .rpf or .config file exists.
    if !bootset_ready.is_empty() {
        let flag = if incomplete.is_empty() {
            ""
        } else {
            " --skip-incomplete"
        };
        steps.push(NextStep {
            id: "bootset".to_string(),
            title: if incomplete.is_empty() {
                "Generate bootset.json from completed RPF/config files".to_string()
            } else {
                "Generate incremental bootset.json from already-completed RPF/config files"
                    .to_string()
            },
            command: format!("cargo run -p playgta6-tools -- bootset{flag}"),
            ready_files: bootset_ready,
        });
    }

    // 4. SPIR-V shaders ready for Track 4 (S1) WGSL conversion.
    if !spv_ready.is_empty() {
        steps.push(NextStep {
            id: "shader-convert".to_string(),
            title: "Convert completed SPIR-V shaders to WGSL packs (S1/S2)".to_string(),
            command:
                "cargo run -p playgta6-shaders -- convert --in <GTA6_GAME_DIR> --out work/shaders"
                    .to_string(),
            ready_files: spv_ready,
        });
    }

    // 5. Incremental or full manifest generation.
    if !completed.is_empty() {
        let is_partial = !incomplete.is_empty();
        steps.push(NextStep {
            id: if is_partial {
                "incremental-manifest".to_string()
            } else {
                "full-manifest".to_string()
            },
            title: if is_partial {
                "Build incremental data-manifest.json while remaining files download".to_string()
            } else {
                "Build full data-manifest.json for local streaming server".to_string()
            },
            command: if is_partial {
                "cargo run -p playgta6-tools -- manifest --skip-incomplete".to_string()
            } else {
                "cargo run -p playgta6-tools -- manifest".to_string()
            },
            ready_files: Vec::new(),
        });
    } else {
        steps.push(NextStep {
            id: "wait-for-downloads".to_string(),
            title: "No completed files detected yet — re-run scan as downloads finish".to_string(),
            command: "cargo run -p playgta6-tools -- scan --from-env".to_string(),
            ready_files: Vec::new(),
        });
    }

    steps
}

fn build_scan_report(
    completed: Vec<ScannedFile>,
    incomplete: Vec<IncompleteFile>,
    skipped_dirs: usize,
) -> ScanReport {
    let completed_count = completed.len();
    let completed_bytes = saturating_sum_bytes(completed.iter().map(|f| f.size));
    let incomplete_count = incomplete.len();
    let incomplete_bytes = saturating_sum_bytes(incomplete.iter().map(|f| f.size));
    let total_files = completed_count.saturating_add(incomplete_count);
    let total_bytes = completed_bytes.saturating_add(incomplete_bytes);

    let next_steps = build_next_steps(&completed, &incomplete);

    ScanReport {
        total_files,
        total_bytes,
        completed_count,
        completed_bytes,
        incomplete_count,
        incomplete_bytes,
        skipped_dirs,
        completed,
        incomplete,
        next_steps,
    }
}

/// Scans `root` read-only with deterministic sorted traversal, symlink-loop protection,
/// saturating `u64` byte accounting, and sanitized diagnostics (never exposing host paths).
pub fn scan_directory(root: &Path) -> io::Result<ScanReport> {
    let meta = fs::metadata(root).map_err(|err| {
        io::Error::new(
            err.kind(),
            format_sanitized_io_error("scan target inaccessible", root, &err),
        )
    })?;
    if !meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "scan target ({}) is not a directory",
                sanitize_basename(root)
            ),
        ));
    }

    let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    visited_dirs.insert(canonical_dir_key(root));

    let mut completed_map: BTreeMap<String, ScannedFile> = BTreeMap::new();
    let mut incomplete_map: BTreeMap<String, IncompleteFile> = BTreeMap::new();
    let mut skipped_dirs = 0usize;

    scan_dir_recursive(
        root,
        root,
        0,
        &mut visited_dirs,
        &mut completed_map,
        &mut incomplete_map,
        &mut skipped_dirs,
    );

    Ok(build_scan_report(
        completed_map.into_values().collect(),
        incomplete_map.into_values().collect(),
        skipped_dirs,
    ))
}

pub(crate) fn write_bytes(out: &mut String, bytes: u64) {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    let f = bytes as f64;
    if f >= GIB {
        let _ = write!(out, "{:.2} GiB", f / GIB);
    } else if f >= MIB {
        let _ = write!(out, "{:.2} MiB", f / MIB);
    } else if f >= KIB {
        let _ = write!(out, "{:.2} KiB", f / KIB);
    } else {
        let _ = write!(out, "{bytes} B");
    }
}

#[allow(dead_code)]
pub fn format_bytes(bytes: u64) -> String {
    let mut out = String::with_capacity(20);
    write_bytes(&mut out, bytes);
    out
}

impl ScanReport {
    /// Builds a deterministic, sanitized [`ScanReport`] from arbitrary entry lists using
    /// `BTreeMap` ordering/deduplication and saturating `u64` byte totals.
    #[allow(dead_code)]
    pub fn from_entries(
        completed: Vec<ScannedFile>,
        incomplete: Vec<IncompleteFile>,
        skipped_dirs: usize,
    ) -> Self {
        let mut completed_map: BTreeMap<String, ScannedFile> = BTreeMap::new();
        for mut file in completed {
            file.rel_path = sanitize_relative_label(&file.rel_path);
            completed_map.insert(file.rel_path.clone(), file);
        }

        let mut incomplete_map: BTreeMap<String, IncompleteFile> = BTreeMap::new();
        for mut file in incomplete {
            file.rel_path = sanitize_relative_label(&file.rel_path);
            incomplete_map.insert(file.rel_path.clone(), file);
        }

        build_scan_report(
            completed_map.into_values().collect(),
            incomplete_map.into_values().collect(),
            skipped_dirs,
        )
    }

    /// Computes the exact checked total byte count across completed and incomplete files,
    /// returning `None` if the sum would overflow `u64::MAX`.
    #[allow(dead_code)]
    pub fn checked_total_bytes(&self) -> Option<u64> {
        let completed = checked_sum_bytes(self.completed.iter().map(|f| f.size))?;
        let incomplete = checked_sum_bytes(self.incomplete.iter().map(|f| f.size))?;
        completed.checked_add(incomplete)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn category_stats(&self, category: FileCategory) -> (usize, u64) {
        let mut count = 0usize;
        let mut bytes = 0u64;
        for f in &self.completed {
            if f.category == category {
                count = count.saturating_add(1);
                bytes = bytes.saturating_add(f.size);
            }
        }
        (count, bytes)
    }

    fn all_category_stats(&self) -> [(usize, u64); 6] {
        let mut stats = [(0usize, 0u64); 6];
        for f in &self.completed {
            let slot = &mut stats[f.category.index()];
            slot.0 = slot.0.saturating_add(1);
            slot.1 = slot.1.saturating_add(f.size);
        }
        stats
    }

    /// Formats a sanitized JSON report using normalized relative paths only (never host paths or raw bytes).
    pub fn to_json(&self) -> String {
        let cat_stats = self.all_category_stats();
        let estimated_cap = 768
            + self.completed.len() * 112
            + self.incomplete.len() * 128
            + self.next_steps.len() * 256;
        let mut out = String::with_capacity(estimated_cap);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"abi_version\": {ABI_VERSION},");
        out.push_str("  \"summary\": {\n");
        let _ = writeln!(out, "    \"total_files\": {},", self.total_files);
        let _ = writeln!(out, "    \"total_bytes\": {},", self.total_bytes);
        let _ = writeln!(out, "    \"completed_files\": {},", self.completed_count);
        let _ = writeln!(out, "    \"completed_bytes\": {},", self.completed_bytes);
        let _ = writeln!(out, "    \"incomplete_files\": {},", self.incomplete_count);
        let _ = writeln!(out, "    \"incomplete_bytes\": {},", self.incomplete_bytes);
        let _ = writeln!(out, "    \"skipped_dirs\": {}", self.skipped_dirs);
        out.push_str("  },\n");

        out.push_str("  \"categories\": {\n");
        for (idx, cat) in FileCategory::ALL.iter().enumerate() {
            let (count, bytes) = cat_stats[cat.index()];
            let comma = if idx + 1 == FileCategory::ALL.len() {
                ""
            } else {
                ","
            };
            let _ = writeln!(
                out,
                "    \"{}\": {{\"count\": {}, \"bytes\": {}}}{}",
                cat.json_key(),
                count,
                bytes,
                comma
            );
        }
        out.push_str("  },\n");

        out.push_str("  \"completed\": [");
        if !self.completed.is_empty() {
            out.push('\n');
            for (idx, file) in self.completed.iter().enumerate() {
                let comma = if idx + 1 == self.completed.len() {
                    ""
                } else {
                    ","
                };
                let safe_path = sanitize_relative_label_cow(&file.rel_path);
                out.push_str("    {\"path\": \"");
                push_json_escaped(&mut out, &safe_path);
                let _ = write!(
                    out,
                    "\", \"size\": {}, \"category\": \"{}\", \"format\": ",
                    file.size,
                    file.category.json_key()
                );
                match &file.format_tag {
                    Some(tag) => {
                        let safe_tag = sanitize_diagnostic_text_cow(tag);
                        out.push('"');
                        push_json_escaped(&mut out, &safe_tag);
                        out.push('"');
                    }
                    None => out.push_str("null"),
                }
                let _ = writeln!(out, "}}{comma}");
            }
            out.push_str("  ");
        }
        out.push_str("],\n");

        out.push_str("  \"incomplete\": [");
        if !self.incomplete.is_empty() {
            out.push('\n');
            for (idx, file) in self.incomplete.iter().enumerate() {
                let comma = if idx + 1 == self.incomplete.len() {
                    ""
                } else {
                    ","
                };
                let safe_path = sanitize_relative_label_cow(&file.rel_path);
                out.push_str("    {\"path\": \"");
                push_json_escaped(&mut out, &safe_path);
                let _ = write!(
                    out,
                    "\", \"size\": {}, \"reason\": \"{}\", \"detail\": \"",
                    file.size,
                    file.reason.json_code()
                );
                match &file.reason {
                    IncompleteReason::EmptyFile => out.push_str("zero-byte file"),
                    IncompleteReason::SparseOrZeroHeader => {
                        out.push_str("unallocated/zero-filled header bytes")
                    }
                    _ => push_json_escaped(&mut out, &file.reason.detail()),
                }
                let _ = writeln!(out, "\"}}{comma}");
            }
            out.push_str("  ");
        }
        out.push_str("],\n");

        out.push_str("  \"next_steps\": [");
        if !self.next_steps.is_empty() {
            out.push('\n');
            for (idx, step) in self.next_steps.iter().enumerate() {
                let comma = if idx + 1 == self.next_steps.len() {
                    ""
                } else {
                    ","
                };
                out.push_str("    {\n");
                out.push_str("      \"id\": \"");
                push_json_escaped(&mut out, &step.id);
                out.push_str("\",\n      \"title\": \"");
                push_json_escaped(&mut out, &step.title);
                out.push_str("\",\n      \"command\": \"");
                let safe_cmd = sanitize_diagnostic_text_cow(&step.command);
                push_json_escaped(&mut out, &safe_cmd);
                out.push_str("\",\n      \"ready_files\": [");
                for (f_idx, rel) in step.ready_files.iter().enumerate() {
                    if f_idx > 0 {
                        out.push_str(", ");
                    }
                    let safe_rel = sanitize_relative_label_cow(rel);
                    out.push('"');
                    push_json_escaped(&mut out, &safe_rel);
                    out.push('"');
                }
                let _ = writeln!(out, "]\n    }}{comma}");
            }
            out.push_str("  ");
        }
        out.push_str("]\n");
        out.push_str("}\n");
        out
    }

    /// Formats a clean human-readable terminal summary using normalized relative paths only.
    pub fn format_human(&self) -> String {
        const MAX_LISTED: usize = 20;
        let cat_stats = self.all_category_stats();
        let mut out = String::with_capacity(
            512 + self.incomplete.len().min(MAX_LISTED) * 80 + self.next_steps.len() * 140,
        );
        out.push_str("=== playgta6web Game Folder Scan ===\n");
        let _ = write!(out, "Total files      : {} (", self.total_files);
        write_bytes(&mut out, self.total_bytes);
        let _ = writeln!(out, " / {} bytes)", self.total_bytes);

        let _ = write!(out, "Completed        : {} (", self.completed_count);
        write_bytes(&mut out, self.completed_bytes);
        let _ = writeln!(out, " / {} bytes)", self.completed_bytes);

        let _ = write!(out, "Incomplete       : {} (", self.incomplete_count);
        write_bytes(&mut out, self.incomplete_bytes);
        let _ = writeln!(out, " / {} bytes)", self.incomplete_bytes);

        if self.skipped_dirs > 0 {
            let _ = writeln!(out, "Skipped dirs     : {} (unreadable)", self.skipped_dirs);
        }

        out.push_str("\nCompleted by category:\n");
        for cat in FileCategory::ALL {
            let (count, bytes) = cat_stats[cat.index()];
            if count > 0 {
                let _ = write!(out, "  {:<18} {:>5} file(s)  (", cat.display_label(), count);
                write_bytes(&mut out, bytes);
                out.push_str(")\n");
            }
        }
        if self.completed_count == 0 {
            out.push_str("  (none yet)\n");
        }

        if !self.incomplete.is_empty() {
            out.push_str("\nIncomplete / downloading files:\n");
            for file in self.incomplete.iter().take(MAX_LISTED) {
                let safe_path = sanitize_relative_label_cow(&file.rel_path);
                let _ = write!(out, "  [incomplete] {safe_path} (");
                write_bytes(&mut out, file.size);
                let _ = writeln!(out, ") - {}", file.reason);
            }
            if self.incomplete.len() > MAX_LISTED {
                let _ = writeln!(
                    out,
                    "  ... and {} more incomplete file(s)",
                    self.incomplete.len() - MAX_LISTED
                );
            }
        }

        out.push_str("\nActionable next steps:\n");
        for (idx, step) in self.next_steps.iter().enumerate() {
            let _ = writeln!(out, "  {}. {}", idx + 1, step.title);
            if !step.ready_files.is_empty() {
                out.push_str("     Ready: ");
                for (r_idx, rel) in step.ready_files.iter().take(5).enumerate() {
                    if r_idx > 0 {
                        out.push_str(", ");
                    }
                    let safe_rel = sanitize_relative_label_cow(rel);
                    out.push_str(&safe_rel);
                }
                if step.ready_files.len() > 5 {
                    let _ = write!(out, " (+{} more)", step.ready_files.len() - 5);
                }
                out.push('\n');
            }
            let safe_cmd = sanitize_diagnostic_text_cow(&step.command);
            let _ = writeln!(out, "     Run  : {safe_cmd}");
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_temp_dir(label: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "playgta6_scan_{label}_{}_{}",
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_synthetic_pe64(machine: u16) -> Vec<u8> {
        let mut buf = vec![0u8; 0x120];
        buf[0..2].copy_from_slice(b"MZ");
        let e_lfanew: u32 = 0x80;
        buf[0x3C..0x40].copy_from_slice(&e_lfanew.to_le_bytes());
        let pe = e_lfanew as usize;
        buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
        buf[pe + 4..pe + 6].copy_from_slice(&machine.to_le_bytes());
        let opt_size: u16 = 0x00F0;
        buf[pe + 20..pe + 22].copy_from_slice(&opt_size.to_le_bytes());
        let opt_magic: u16 = 0x020B; // PE32+ (PE64)
        buf[pe + 24..pe + 26].copy_from_slice(&opt_magic.to_le_bytes());
        buf
    }

    fn make_synthetic_pe32() -> Vec<u8> {
        let mut buf = vec![0u8; 0x120];
        buf[0..2].copy_from_slice(b"MZ");
        let e_lfanew: u32 = 0x80;
        buf[0x3C..0x40].copy_from_slice(&e_lfanew.to_le_bytes());
        let pe = e_lfanew as usize;
        buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
        buf[pe + 4..pe + 6].copy_from_slice(&0x014Cu16.to_le_bytes());
        buf[pe + 20..pe + 22].copy_from_slice(&0x00E0u16.to_le_bytes());
        buf[pe + 24..pe + 26].copy_from_slice(&0x010Bu16.to_le_bytes()); // PE32
        buf
    }

    fn make_synthetic_rpf9() -> Vec<u8> {
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"RPF9");
        buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        buf[8..12].copy_from_slice(&16u32.to_le_bytes());
        buf
    }

    #[test]
    fn scans_mixed_completed_and_incomplete_game_folder() {
        let dir = unique_temp_dir("mixed");
        let game = dir.join("game");
        let sub_shaders = game.join("shaders");
        let sub_rpf = game.join("x64");
        fs::create_dir_all(&sub_shaders).unwrap();
        fs::create_dir_all(&sub_rpf).unwrap();

        // Completed files across all categories
        fs::write(game.join("GTA6.exe"), make_synthetic_pe64(0x8664)).unwrap();
        fs::write(game.join("helper32.dll"), make_synthetic_pe32()).unwrap();
        fs::write(sub_rpf.join("levels.rpf"), make_synthetic_rpf9()).unwrap();
        fs::write(game.join("MicrosoftGame.Config"), b"<Game></Game>").unwrap();
        fs::write(
            sub_shaders.join("pass.spv"),
            b"\x03\x02\x23\x07\x00\x00\x01\x00",
        )
        .unwrap();

        let mut xvd = vec![0u8; 0x220];
        xvd[0x200..0x208].copy_from_slice(b"msft-xvd");
        fs::write(game.join("package.xvc"), &xvd).unwrap();

        // Incomplete files: temp suffixes, sparse/zero headers, empty file
        fs::write(sub_rpf.join("audio.rpf.!qB"), b"partial data").unwrap();
        fs::write(sub_rpf.join("world.rpf.part"), b"partial data 2").unwrap();
        fs::write(sub_rpf.join("textures.rpf"), vec![0u8; 1024]).unwrap();
        fs::write(game.join("engine.dll"), vec![0u8; 512]).unwrap();
        fs::write(game.join("empty.bin"), b"").unwrap();

        let report = scan_directory(&game).unwrap();

        assert_eq!(report.completed_count, 6);
        assert_eq!(report.incomplete_count, 5);
        assert_eq!(report.total_files, 11);
        assert_eq!(
            report.total_bytes,
            report.completed_bytes + report.incomplete_bytes
        );

        // Verify categories
        assert_eq!(report.category_stats(FileCategory::PeExecutable).0, 1);
        assert_eq!(report.category_stats(FileCategory::RpfArchive).0, 1);
        assert_eq!(report.category_stats(FileCategory::XboxContainer).0, 1);
        assert_eq!(report.category_stats(FileCategory::ShaderOrAudio).0, 1);
        assert_eq!(report.category_stats(FileCategory::MetadataOrConfig).0, 1);
        assert_eq!(report.category_stats(FileCategory::Other).0, 1); // helper32.dll (PE32)

        // Verify PE64 classification
        let pe = report
            .completed
            .iter()
            .find(|f| f.rel_path == "GTA6.exe")
            .unwrap();
        assert_eq!(pe.category, FileCategory::PeExecutable);
        assert_eq!(pe.format_tag.as_deref(), Some("PE64/x86-64"));

        // Verify RPF9 classification
        let rpf = report
            .completed
            .iter()
            .find(|f| f.rel_path == "x64/levels.rpf")
            .unwrap();
        assert_eq!(rpf.category, FileCategory::RpfArchive);
        assert_eq!(rpf.format_tag.as_deref(), Some("RPF9"));

        // Verify incomplete reasons
        let qb = report
            .incomplete
            .iter()
            .find(|f| f.rel_path == "x64/audio.rpf.!qB")
            .unwrap();
        assert_eq!(qb.reason, IncompleteReason::TempSuffix(".!qb".to_string()));

        let part = report
            .incomplete
            .iter()
            .find(|f| f.rel_path == "x64/world.rpf.part")
            .unwrap();
        assert_eq!(
            part.reason,
            IncompleteReason::TempSuffix(".part".to_string())
        );

        let sparse_rpf = report
            .incomplete
            .iter()
            .find(|f| f.rel_path == "x64/textures.rpf")
            .unwrap();
        assert_eq!(sparse_rpf.reason, IncompleteReason::SparseOrZeroHeader);

        let sparse_dll = report
            .incomplete
            .iter()
            .find(|f| f.rel_path == "engine.dll")
            .unwrap();
        assert_eq!(sparse_dll.reason, IncompleteReason::SparseOrZeroHeader);

        let empty = report
            .incomplete
            .iter()
            .find(|f| f.rel_path == "empty.bin")
            .unwrap();
        assert_eq!(empty.reason, IncompleteReason::EmptyFile);

        // Verify actionable next steps
        assert!(report.next_steps.iter().any(|s| s.id == "recomp-imports"));
        assert!(report.next_steps.iter().any(|s| s.id == "rpf9-inspect"));
        assert!(report.next_steps.iter().any(|s| s.id == "bootset"));
        assert!(report.next_steps.iter().any(|s| s.id == "shader-convert"));
        assert!(
            report
                .next_steps
                .iter()
                .any(|s| s.id == "incremental-manifest")
        );

        // Verify JSON has no absolute host paths and includes expected fields
        let json = report.to_json();
        let abs_dir = game.to_string_lossy().to_string();
        assert!(!json.contains(&abs_dir));
        assert!(!json.contains(&abs_dir.replace('\\', "/")));
        assert!(json.contains("\"abi_version\": 1"));
        assert!(json.contains("\"completed_files\": 6"));
        assert!(json.contains("\"incomplete_files\": 5"));
        assert!(json.contains("\"path\": \"GTA6.exe\""));
        assert!(json.contains("\"path\": \"x64/levels.rpf\""));
        assert!(json.contains("\"reason\": \"temp_suffix\""));
        assert!(json.contains("\"reason\": \"sparse_zero_header\""));
        assert!(json.contains("\"reason\": \"empty_file\""));

        // Verify human report mentions key summaries and next steps
        let human = report.format_human();
        assert!(human.contains("Completed        : 6"));
        assert!(human.contains("Incomplete       : 5"));
        assert!(human.contains("PeExecutable"));
        assert!(human.contains("RpfArchive"));
        assert!(human.contains("GTA6.exe"));
        assert!(human.contains("--skip-incomplete"));
        assert!(!human.contains(&abs_dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_all_temporary_download_suffixes_case_insensitively() {
        for name in [
            "a.rpf.!qB",
            "b.rpf.!QB",
            "c.bin.PART",
            "d.exe.crdownload",
            "e.tmp",
            "f.Download",
            "g.rpf.aria2",
            "h.rpf.BC!",
        ] {
            assert!(
                matching_incomplete_suffix(Path::new(name)).is_some(),
                "expected {name} to match incomplete suffix"
            );
        }

        assert!(matching_incomplete_suffix(Path::new("levels.rpf")).is_none());
        assert!(matching_incomplete_suffix(Path::new("GTA6.exe")).is_none());
    }

    #[test]
    fn detects_pe64_with_large_e_lfanew_beyond_initial_probe() {
        let dir = unique_temp_dir("large_pe");
        let exe_path = dir.join("big_stub.exe");

        let mut buf = vec![0u8; 0x500];
        buf[0..2].copy_from_slice(b"MZ");
        let e_lfanew: u32 = 0x400; // Beyond HEADER_PROBE_BYTES (0x208)
        buf[0x3C..0x40].copy_from_slice(&e_lfanew.to_le_bytes());
        let pe = e_lfanew as usize;
        buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
        buf[pe + 4..pe + 6].copy_from_slice(&0x8664u16.to_le_bytes());
        buf[pe + 20..pe + 22].copy_from_slice(&0x00F0u16.to_le_bytes());
        buf[pe + 24..pe + 26].copy_from_slice(&0x020Bu16.to_le_bytes());
        fs::write(&exe_path, &buf).unwrap();

        let probe = probe_file(&exe_path, buf.len() as u64);
        assert_eq!(
            probe,
            FileProbe::Complete {
                category: FileCategory::PeExecutable,
                format_tag: Some("PE64/x86-64".to_string()),
            }
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_dotenv_with_quotes_comments_and_exports() {
        let sample = "\u{FEFF}# Local config\n\
            GTA6_GAME_DIR=\"C:\\Games\\GTA 6\" # inline comment\n\
            export GTA6_DATA_DIR='local-data'\n\
            GTA6_WORK_DIR=work # trailing comment\n\
            HASH_IN_PATH=C:\\Games\\build#1\n\
            EMPTY_VAL=\n\
            # COMMENTED=ignored\n";

        let parsed = parse_dotenv_str(sample);
        assert_eq!(
            parsed.get("GTA6_GAME_DIR").map(String::as_str),
            Some("C:\\Games\\GTA 6")
        );
        assert_eq!(
            parsed.get("GTA6_DATA_DIR").map(String::as_str),
            Some("local-data")
        );
        assert_eq!(
            parsed.get("GTA6_WORK_DIR").map(String::as_str),
            Some("work")
        );
        assert_eq!(
            parsed.get("HASH_IN_PATH").map(String::as_str),
            Some("C:\\Games\\build#1")
        );
        assert_eq!(parsed.get("EMPTY_VAL").map(String::as_str), Some(""));
        assert!(!parsed.contains_key("COMMENTED"));

        let dir = unique_temp_dir("dotenv_file");
        let env_file = dir.join(".env");
        fs::write(&env_file, sample).unwrap();
        assert_eq!(
            read_dotenv_file_key(&env_file, "GTA6_GAME_DIR").as_deref(),
            Some("C:\\Games\\GTA 6")
        );
        assert_eq!(read_dotenv_file_key(&env_file, "EMPTY_VAL"), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn escapes_special_characters_in_scan_json() {
        let report = ScanReport {
            total_files: 1,
            total_bytes: 12,
            completed_count: 1,
            completed_bytes: 12,
            incomplete_count: 0,
            incomplete_bytes: 0,
            skipped_dirs: 0,
            completed: vec![ScannedFile {
                rel_path: "dir/quote\"name.meta".to_string(),
                size: 12,
                category: FileCategory::MetadataOrConfig,
                format_tag: Some("meta".to_string()),
            }],
            incomplete: Vec::new(),
            next_steps: Vec::new(),
        };

        let json = report.to_json();
        assert!(json.contains("\"path\": \"dir/quote\\\"name.meta\""));
    }

    #[test]
    fn handles_all_incomplete_and_all_completed_folders() {
        let dir = unique_temp_dir("edge_states");

        // 1. All-incomplete folder
        let only_partial = dir.join("partial_only");
        fs::create_dir_all(&only_partial).unwrap();
        fs::write(only_partial.join("big.rpf.!qB"), b"chunk").unwrap();
        fs::write(only_partial.join("zero.xvd"), vec![0u8; 64]).unwrap();

        let partial_report = scan_directory(&only_partial).unwrap();
        assert_eq!(partial_report.completed_count, 0);
        assert_eq!(partial_report.incomplete_count, 2);
        assert!(
            partial_report
                .next_steps
                .iter()
                .any(|s| s.id == "wait-for-downloads")
        );
        let partial_json = partial_report.to_json();
        assert!(partial_json.contains("\"completed\": [],"));

        // 2. All-completed folder covering RPF7/8, extensionless msft-xvd, audio/shaders, metadata
        let all_done = dir.join("all_done");
        fs::create_dir_all(&all_done).unwrap();
        fs::write(all_done.join("legacy.rpf"), b"RPF7\x00\x00\x00\x00").unwrap();
        fs::write(all_done.join("mid.rpf"), b"RPF8\x00\x00\x00\x00").unwrap();
        fs::write(all_done.join("guid_container"), b"msft-xvd\x01\x02\x03\x04").unwrap();
        fs::write(all_done.join("voice.wem"), b"RIFF\x24\x00\x00\x00").unwrap();
        fs::write(all_done.join("settings.ini"), b"[display]\nvsync=1\n").unwrap();

        let done_report = scan_directory(&all_done).unwrap();
        assert_eq!(done_report.completed_count, 5);
        assert_eq!(done_report.incomplete_count, 0);
        assert_eq!(done_report.category_stats(FileCategory::RpfArchive).0, 2);
        assert_eq!(done_report.category_stats(FileCategory::XboxContainer).0, 1);
        assert_eq!(done_report.category_stats(FileCategory::ShaderOrAudio).0, 1);
        assert_eq!(
            done_report.category_stats(FileCategory::MetadataOrConfig).0,
            1
        );
        assert!(
            done_report
                .next_steps
                .iter()
                .any(|s| s.id == "full-manifest")
        );
        let done_json = done_report.to_json();
        assert!(done_json.contains("\"incomplete\": [],"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_dotenv_in_parent_repo_root() {
        let dir = unique_temp_dir("dotenv_walk");
        let repo_root = dir.join("repo");
        let nested = repo_root.join("tools").join("src");
        fs::create_dir_all(&nested).unwrap();
        fs::write(repo_root.join(".git"), b"gitdir: .git/worktrees/x\n").unwrap();
        let env_path = repo_root.join(".env");
        fs::write(&env_path, "GTA6_GAME_DIR=\"D:/Games/GTA6\"\n").unwrap();

        let found = find_dotenv_path(&nested).unwrap();
        assert_eq!(found, env_path);
        assert_eq!(
            read_dotenv_file_key(&found, "GTA6_GAME_DIR").as_deref(),
            Some("D:/Games/GTA6")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deterministic_sorted_traversal_and_repeated_scans_match_byte_for_byte() {
        let dir = unique_temp_dir("deterministic_traversal");
        let game = dir.join("game");
        fs::create_dir_all(game.join("z_dir")).unwrap();
        fs::create_dir_all(game.join("a_dir").join("deep")).unwrap();
        fs::create_dir_all(game.join("b_dir")).unwrap();

        // Populate files in deliberately unsorted creation order.
        fs::write(game.join("z_dir").join("b.rpf"), make_synthetic_rpf9()).unwrap();
        fs::write(game.join("z_dir").join("a.rpf"), make_synthetic_rpf9()).unwrap();
        fs::write(game.join("m_file.txt"), b"hello").unwrap();
        fs::write(game.join("a_dir").join("deep").join("c.meta"), b"<meta/>").unwrap();

        // Real Xbox Series little-endian 9FPR magic should classify as RPF9.
        let mut rpf9_le = vec![0u8; 64];
        rpf9_le[0..4].copy_from_slice(&RPF9_MAGIC_LE);
        fs::write(game.join("b_dir").join("real_le.rpf"), &rpf9_le).unwrap();

        // Unsorted incomplete files.
        fs::write(game.join("z_dir").join("partial.rpf.part"), b"chunk").unwrap();
        fs::write(game.join("a_dir").join("zero.rpf"), vec![0u8; 64]).unwrap();

        let first = scan_directory(&game).unwrap();
        let second = scan_directory(&game).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.to_json(), second.to_json());
        assert_eq!(first.format_human(), second.format_human());

        let completed_paths: Vec<&str> = first
            .completed
            .iter()
            .map(|f| f.rel_path.as_str())
            .collect();
        assert_eq!(
            completed_paths,
            vec![
                "a_dir/deep/c.meta",
                "b_dir/real_le.rpf",
                "m_file.txt",
                "z_dir/a.rpf",
                "z_dir/b.rpf",
            ]
        );
        let le_entry = first
            .completed
            .iter()
            .find(|f| f.rel_path == "b_dir/real_le.rpf")
            .unwrap();
        assert_eq!(le_entry.category, FileCategory::RpfArchive);
        assert_eq!(le_entry.format_tag.as_deref(), Some("RPF9"));

        let incomplete_paths: Vec<&str> = first
            .incomplete
            .iter()
            .map(|f| f.rel_path.as_str())
            .collect();
        assert_eq!(
            incomplete_paths,
            vec!["a_dir/zero.rpf", "z_dir/partial.rpf.part"]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn symlink_and_cycle_guard_prevents_infinite_recursion() {
        let dir = unique_temp_dir("cycle_guard");
        let game = dir.join("game");
        let sub = game.join("sub");
        let nested = sub.join("nested");
        fs::create_dir_all(&nested).unwrap();
        fs::write(game.join("root.txt"), b"root").unwrap();
        fs::write(nested.join("leaf.txt"), b"leaf").unwrap();

        // 1. Pre-seeding `visited_dirs` with `sub`'s canonical key simulates a directory
        //    alias/cycle deterministically on all platforms (even without symlink privileges).
        let mut visited = BTreeSet::new();
        visited.insert(canonical_dir_key(&game));
        visited.insert(canonical_dir_key(&sub));
        let mut completed = BTreeMap::new();
        let mut incomplete = BTreeMap::new();
        let mut skipped_dirs = 0usize;

        scan_dir_recursive(
            &game,
            &game,
            0,
            &mut visited,
            &mut completed,
            &mut incomplete,
            &mut skipped_dirs,
        );
        assert_eq!(skipped_dirs, 1);
        assert!(completed.contains_key("root.txt"));
        assert!(!completed.contains_key("sub/nested/leaf.txt"));

        // 2. Depth cap prevents unbounded recursion at `MAX_SCAN_DEPTH`.
        let mut visited_depth = BTreeSet::new();
        visited_depth.insert(canonical_dir_key(&game));
        let mut completed_depth = BTreeMap::new();
        let mut incomplete_depth = BTreeMap::new();
        let mut skipped_depth = 0usize;
        scan_dir_recursive(
            &game,
            &game,
            MAX_SCAN_DEPTH,
            &mut visited_depth,
            &mut completed_depth,
            &mut incomplete_depth,
            &mut skipped_depth,
        );
        assert_eq!(skipped_depth, 1);
        assert!(completed_depth.contains_key("root.txt"));
        assert!(!completed_depth.contains_key("sub/nested/leaf.txt"));

        // 3. When the OS permits creating a real directory symlink loop, verify
        //    `scan_directory` terminates cleanly, skips the symlink, and never duplicates files.
        let loop_link = sub.join("loop_to_root");
        #[cfg(unix)]
        let symlink_res = std::os::unix::fs::symlink(&game, &loop_link);
        #[cfg(windows)]
        let symlink_res = std::os::windows::fs::symlink_dir(&game, &loop_link);

        if symlink_res.is_ok() {
            let report = scan_directory(&game).unwrap();
            assert_eq!(report.completed_count, 2);
            assert_eq!(report.incomplete_count, 0);
            assert!(report.skipped_dirs >= 1);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_directory_and_nested_empty_subdirs_produce_clean_report() {
        let dir = unique_temp_dir("empty_dirs");
        let empty_root = dir.join("empty_root");
        fs::create_dir_all(&empty_root).unwrap();

        let report = scan_directory(&empty_root).unwrap();
        assert_eq!(report.total_files, 0);
        assert_eq!(report.total_bytes, 0);
        assert_eq!(report.completed_count, 0);
        assert_eq!(report.completed_bytes, 0);
        assert_eq!(report.incomplete_count, 0);
        assert_eq!(report.incomplete_bytes, 0);
        assert_eq!(report.skipped_dirs, 0);
        assert_eq!(report.checked_total_bytes(), Some(0));
        assert!(
            report
                .next_steps
                .iter()
                .any(|step| step.id == "wait-for-downloads")
        );

        let json = report.to_json();
        assert!(json.contains("\"total_files\": 0"));
        assert!(json.contains("\"completed\": [],"));
        assert!(json.contains("\"incomplete\": [],"));
        assert!(!json.contains(&empty_root.to_string_lossy().to_string()));

        let human = report.format_human();
        assert!(human.contains("(none yet)"));
        assert!(!human.contains(&empty_root.to_string_lossy().to_string()));

        // Nested empty subdirectories only.
        let nested_empty = dir.join("nested_empty");
        fs::create_dir_all(nested_empty.join("a").join("b")).unwrap();
        fs::create_dir_all(nested_empty.join("c")).unwrap();
        let nested_report = scan_directory(&nested_empty).unwrap();
        assert_eq!(nested_report.total_files, 0);
        assert_eq!(nested_report.total_bytes, 0);
        assert_eq!(nested_report.skipped_dirs, 0);
        assert_eq!(nested_report.checked_total_bytes(), Some(0));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checked_and_saturating_byte_totals_guard_against_u64_overflow() {
        assert_eq!(checked_sum_bytes([]), Some(0));
        assert_eq!(checked_sum_bytes([100, 200, 300]), Some(600));
        assert_eq!(checked_sum_bytes([u64::MAX, 0]), Some(u64::MAX));
        assert_eq!(checked_sum_bytes([u64::MAX, 1]), None);
        assert_eq!(checked_sum_bytes([u64::MAX - 10, 20]), None);

        assert_eq!(saturating_sum_bytes([]), 0);
        assert_eq!(saturating_sum_bytes([u64::MAX - 5, 100]), u64::MAX);

        let report = ScanReport::from_entries(
            vec![
                ScannedFile {
                    rel_path: "x64/huge_a.rpf".to_string(),
                    size: u64::MAX - 10,
                    category: FileCategory::RpfArchive,
                    format_tag: Some("RPF9".to_string()),
                },
                ScannedFile {
                    rel_path: "x64/huge_b.rpf".to_string(),
                    size: 50,
                    category: FileCategory::RpfArchive,
                    format_tag: Some("RPF9".to_string()),
                },
            ],
            vec![IncompleteFile {
                rel_path: "x64/partial.rpf.part".to_string(),
                size: 100,
                reason: IncompleteReason::TempSuffix(".part".to_string()),
            }],
            0,
        );

        assert_eq!(report.completed_count, 2);
        assert_eq!(report.incomplete_count, 1);
        assert_eq!(report.total_files, 3);
        assert_eq!(report.completed_bytes, u64::MAX);
        assert_eq!(report.incomplete_bytes, 100);
        assert_eq!(report.total_bytes, u64::MAX);
        assert_eq!(report.checked_total_bytes(), None);
        assert_eq!(
            report.category_stats(FileCategory::RpfArchive),
            (2, u64::MAX)
        );

        let json = report.to_json();
        assert!(json.contains(&format!("\"total_bytes\": {}", u64::MAX)));
        let human = report.format_human();
        assert!(human.contains("GiB"));
    }

    #[test]
    fn sanitizes_host_paths_in_labels_and_serialized_reports() {
        assert_eq!(
            sanitize_basename_str("/Users/alice/secret/Games/GTA6"),
            "GTA6"
        );
        assert_eq!(
            sanitize_basename_str("/Users/alice/secret/Games/GTA6/"),
            "GTA6"
        );
        assert_eq!(
            sanitize_basename_str(r"C:\Users\alice\secret\levels.rpf"),
            "levels.rpf"
        );
        assert_eq!(
            sanitize_basename_str(r"\\server\share\private\audio.awc"),
            "audio.awc"
        );
        assert_eq!(
            sanitize_basename_str(r"\\?\C:\Users\alice\GTA6.exe"),
            "GTA6.exe"
        );
        assert_eq!(sanitize_basename_str("C:local.rpf"), "local.rpf");
        assert_eq!(sanitize_basename_str("/"), "<root>");
        assert_eq!(sanitize_basename_str(r"C:\"), "<root>");
        assert_eq!(sanitize_basename_str("../.."), "<root>");
        assert_eq!(sanitize_basename_str(""), "<root>");
        assert_eq!(
            sanitize_basename_str("dir/bad\nname\x00.rpf"),
            "badname.rpf"
        );

        assert_eq!(
            sanitize_relative_label("x64\\levels.rpf"),
            "x64/levels.rpf"
        );
        assert_eq!(
            sanitize_relative_label("./x64//levels.rpf"),
            "x64/levels.rpf"
        );
        assert_eq!(
            sanitize_relative_label(r"C:\Users\alice\secret\levels.rpf"),
            "levels.rpf"
        );
        assert_eq!(
            sanitize_relative_label("/home/bob/private/GTA6.exe"),
            "GTA6.exe"
        );
        assert_eq!(
            sanitize_relative_label("../../Users/alice/secret.bin"),
            "secret.bin"
        );

        // Even if manually constructed with host-absolute paths, serialized JSON and human
        // diagnostics must never leak host directory segments.
        let dirty_report = ScanReport::from_entries(
            vec![ScannedFile {
                rel_path: r"C:\Users\alice\secret\GTA6.exe".to_string(),
                size: 512,
                category: FileCategory::PeExecutable,
                format_tag: Some("PE64/x86-64".to_string()),
            }],
            vec![IncompleteFile {
                rel_path: "/Users/alice/secret/broken.rpf".to_string(),
                size: 0,
                reason: IncompleteReason::Unreadable(
                    r"cannot open C:\Users\alice\secret\broken.rpf".to_string(),
                ),
            }],
            0,
        );

        let json = dirty_report.to_json();
        let human = dirty_report.format_human();
        for forbidden in ["Users", "alice", "secret", r"C:\", "/Users/"] {
            assert!(
                !json.contains(forbidden),
                "JSON leaked host path fragment {forbidden:?}:\n{json}"
            );
            assert!(
                !human.contains(forbidden),
                "Human report leaked host path fragment {forbidden:?}:\n{human}"
            );
        }
        assert!(json.contains("\"path\": \"GTA6.exe\""));
        assert!(json.contains("\"path\": \"broken.rpf\""));
        assert!(json.contains("cannot open broken.rpf"));
        assert!(json.contains("<GTA6_GAME_DIR>/GTA6.exe"));
    }

    #[test]
    fn error_formatting_sanitizes_host_paths_for_missing_and_non_dir_targets() {
        let dir = unique_temp_dir("error_fmt");
        let secret_parent = dir.join("secret_host_segment");
        fs::create_dir_all(&secret_parent).unwrap();
        let host_prefix = secret_parent.to_string_lossy().to_string();

        // 1. Missing directory target
        let missing = secret_parent.join("missing_game_dir");
        let missing_err = scan_directory(&missing).unwrap_err();
        assert_eq!(missing_err.kind(), io::ErrorKind::NotFound);
        let missing_msg = missing_err.to_string();
        assert!(missing_msg.contains("missing_game_dir"));
        assert!(missing_msg.contains("not_found"));
        assert!(!missing_msg.contains("secret_host_segment"));
        assert!(!missing_msg.contains(&host_prefix));

        // 2. Non-directory file target
        let file_target = secret_parent.join("not_a_dir.rpf");
        fs::write(&file_target, b"RPF9").unwrap();
        let file_err = scan_directory(&file_target).unwrap_err();
        assert_eq!(file_err.kind(), io::ErrorKind::InvalidInput);
        let file_msg = file_err.to_string();
        assert!(file_msg.contains("not_a_dir.rpf"));
        assert!(file_msg.contains("is not a directory"));
        assert!(!file_msg.contains("secret_host_segment"));
        assert!(!file_msg.contains(&host_prefix));

        // 3. Direct helper formatting across multiple io::ErrorKind values
        let cases = [
            (io::ErrorKind::PermissionDenied, "permission_denied"),
            (io::ErrorKind::UnexpectedEof, "unexpected_eof"),
            (io::ErrorKind::InvalidData, "invalid_data"),
            (io::ErrorKind::Other, "io_error"),
        ];
        for (kind, expected_code) in cases {
            let err = io::Error::new(kind, r"raw host path C:\Users\alice\secret\x.rpf");
            let formatted = format_sanitized_io_error(
                "read failed",
                Path::new(r"C:\Users\alice\secret\archive.rpf"),
                &err,
            );
            assert_eq!(formatted, format!("read failed (archive.rpf): {expected_code}"));
            assert!(!formatted.contains("alice"));
            assert!(!formatted.contains("secret"));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_entries_deduplicates_and_orders_unsorted_inputs_deterministically() {
        let a = ScannedFile {
            rel_path: "a/alpha.meta".to_string(),
            size: 10,
            category: FileCategory::MetadataOrConfig,
            format_tag: Some("meta".to_string()),
        };
        let b = ScannedFile {
            rel_path: "b/beta.rpf".to_string(),
            size: 20,
            category: FileCategory::RpfArchive,
            format_tag: Some("RPF9".to_string()),
        };
        let z = ScannedFile {
            rel_path: "z/zeta.exe".to_string(),
            size: 30,
            category: FileCategory::PeExecutable,
            format_tag: Some("PE64/x86-64".to_string()),
        };

        let report1 = ScanReport::from_entries(vec![z.clone(), a.clone(), b.clone()], vec![], 0);
        let report2 =
            ScanReport::from_entries(vec![b.clone(), z.clone(), a.clone(), b.clone()], vec![], 0);

        assert_eq!(report1, report2);
        assert_eq!(report1.to_json(), report2.to_json());
        assert_eq!(report1.checked_total_bytes(), Some(60));
        let paths: Vec<&str> = report1
            .completed
            .iter()
            .map(|f| f.rel_path.as_str())
            .collect();
        assert_eq!(paths, vec!["a/alpha.meta", "b/beta.rpf", "z/zeta.exe"]);
    }

    #[test]
    fn cow_sanitizers_fast_and_slow_paths_preserve_exact_semantics() {
        // Clean relative paths borrow without allocation.
        assert!(matches!(
            sanitize_relative_label_cow("x64/audio/sfx.awc"),
            Cow::Borrowed("x64/audio/sfx.awc")
        ));
        assert!(matches!(
            sanitize_relative_label_cow("GTA6.exe"),
            Cow::Borrowed("GTA6.exe")
        ));
        // Dirty relative paths normalize identically.
        assert_eq!(sanitize_relative_label("  x64/./sub//a.rpf "), "x64/sub/a.rpf");
        assert_eq!(sanitize_relative_label("   "), "<root>");
        assert_eq!(sanitize_relative_label("./."), "<root>");

        // Clean diagnostic strings borrow without allocation.
        assert!(matches!(
            sanitize_diagnostic_text_cow("PE64/x86-64"),
            Cow::Borrowed("PE64/x86-64")
        ));
        assert!(matches!(
            sanitize_diagnostic_text_cow("cargo run -p playgta6-tools -- bootset"),
            Cow::Borrowed("cargo run -p playgta6-tools -- bootset")
        ));
        // Dirty diagnostic strings collapse whitespace, strip controls, and redact host paths.
        assert_eq!(
            sanitize_diagnostic_text("  open\t\nC:\\Users\\bob\\secret.rpf  key=/home/bob/a.bin "),
            "open secret.rpf key=a.bin"
        );
        assert_eq!(sanitize_diagnostic_text("\x00\x01\t\n"), "unknown");
    }

    #[test]
    fn is_all_zero_checks_all_lengths_and_byte_positions() {
        assert!(!is_all_zero(&[]));
        for len in 1..=25 {
            let zeros = vec![0u8; len];
            assert!(is_all_zero(&zeros), "len={len} should be all zero");
            for pos in 0..len {
                let mut non_zero = zeros.clone();
                non_zero[pos] = 1;
                assert!(
                    !is_all_zero(&non_zero),
                    "len={len} pos={pos} should not be all zero"
                );
            }
        }
    }

    #[test]
    fn format_bytes_and_all_category_stats_match_exact_boundaries() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1024), "1.00 KiB");
        assert_eq!(format_bytes(1024 * 1024), "1.00 MiB");
        assert_eq!(format_bytes(1024 * 1024 * 1024), "1.00 GiB");

        let report = ScanReport::from_entries(
            vec![
                ScannedFile {
                    rel_path: "a.exe".to_string(),
                    size: 100,
                    category: FileCategory::PeExecutable,
                    format_tag: Some("PE64/x86-64".to_string()),
                },
                ScannedFile {
                    rel_path: "b.rpf".to_string(),
                    size: 200,
                    category: FileCategory::RpfArchive,
                    format_tag: Some("RPF9".to_string()),
                },
                ScannedFile {
                    rel_path: "c.bin".to_string(),
                    size: 50,
                    category: FileCategory::Other,
                    format_tag: None,
                },
            ],
            vec![],
            0,
        );
        let all = report.all_category_stats();
        for cat in FileCategory::ALL {
            assert_eq!(all[cat.index()], report.category_stats(cat));
        }
        let json = report.to_json();
        assert!(json.contains("\"format\": null"));
        assert!(json.contains("\"format\": \"PE64/x86-64\""));
    }
}

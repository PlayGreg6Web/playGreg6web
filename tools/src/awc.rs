//! Read-only RAGE `.awc` streaming audio bank header inspector (W28).
//!
//! This module parses only the container header and the small per-stream tables of an audio
//! wave container. It never reads, copies, decodes or prints audio payload bytes, never touches
//! key material, and contains no decryption code.
//!
//! # Provenance and confidence
//!
//! There was no real bank available when this was written. The layout below is reconstructed
//! from memory of the publicly documented `AWC` layout used by earlier RAGE titles (community
//! modding/research notes) and has NOT been verified against any file of the newest title. The
//! format revision used by that title is not publicly documented, so every field that is not
//! recognised is reported as unrecognised together with its raw numeric value instead of being
//! guessed at. Confidence is given per part:
//!
//! * `0x00` magic: `ADAT` = little-endian bank, `TADA` = big-endian bank. (high)
//! * `0x04` `u16` version, `0x06` `u16` flags, `0x08` `u32` stream count, `0x0C` `u32` data
//!   offset (the end of the header region). (medium: the version/flags split and the
//!   semantics of the data offset are the least certain part of the header)
//! * Flags (see [`FLAG_TABLE`]): chunk-indices (`0x0002`), multi-channel (`0x0004`) (low
//!   confidence on the exact bit positions), wide chunk descriptors (`0x0008`) (a guess made
//!   for this tool, see below). Any other set bit is reported as an unknown flag bit.
//! * Tables, directly after the header, in this order: optional `u16[stream_count]` chunk
//!   index table (only if the chunk-indices flag is set), `u32[stream_count]` stream id table
//!   (low 29 bits = stream id, high 3 bits = chunk count), then the chunk descriptors for all
//!   streams back to back. (medium)
//! * Chunk descriptor, narrow (default): one `u64` packed as tag = bits 0..8, size = bits
//!   8..36 (28 bits), offset = bits 36..64 (28 bits); offsets are taken as absolute from the
//!   start of the file. (medium)
//! * Chunk descriptor, wide (flag `0x0008`): this tool assumes 16 bytes, `u32` tag word (low
//!   byte = tag), `u32` size, `u64` offset. This is an assumption made to cover banks larger
//!   than the 28-bit limit; output for banks using it carries a warning. (low)
//! * Chunk tags: see [`CHUNK_TAG_TABLE`]. Unlisted tags are shown as `unknown(0xNN)`.
//! * Format chunk (tag `0xFA`, 20 bytes): `u32` sample count, `i32` loop point, `u16` sample
//!   rate, `i16` headroom, `u16` loop begin, `u16` loop end, `u16` play end, `u8` play begin,
//!   `u8` codec id. (medium)
//! * Stream-format chunk (tag `0x48`): `u32` block count, `u32` block size, `u32` channel
//!   count, then 16 bytes per channel: `u32` id, `u32` sample count, `i16` headroom, `u16`
//!   sample rate, `u8` codec id, 3 reserved bytes. (low)
//! * Codec ids: only ids with public documentation that this tool's author was confident about
//!   are listed in [`CODEC_TABLE`]. XMA2, Opus, Vorbis, MP3 and others are expected to exist in
//!   newer revisions but their numeric ids are not listed until verified; they print as
//!   `unknown(N)`. Extending the table is a one-line change.
//!
//! # Read bound
//!
//! At most [`MAX_READ_BYTES`] (16 MiB) are read from any file regardless of its size: the
//! 16-byte header, the three tables (at most [`MAX_STREAMS`] streams, so at most about 7.8 MiB),
//! and for the first [`MAX_DETAIL_STREAMS`] streams the format chunk (20 bytes) and the
//! stream-format chunk (at most 1036 bytes). Chunk ranges that overlap a data chunk are never
//! read. A read budget enforces the limit and returns [`AwcError::ReadBudgetExceeded`] if a
//! corrupt file would exceed it. Allocations are sized only after bounds checks against both
//! the file length and the caps.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::{self, Write as _};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::rpf9::{append_rel_component, push_json_escaped};
use crate::scan::write_bytes;

const ABI_VERSION: u32 = 1;

pub const AWC_MAGIC_LE: [u8; 4] = *b"ADAT";
pub const AWC_MAGIC_BE: [u8; 4] = *b"TADA";

/// Fixed header: magic, version, flags, stream count, data offset.
pub const AWC_HEADER_SIZE: u64 = 16;

/// Hard cap on declared streams; real banks hold far fewer.
pub const MAX_STREAMS: u64 = 65_536;
/// Maximum chunks a single stream can declare (3-bit count field in the stream ID entry).
pub const MAX_CHUNKS_PER_STREAM: u64 = 7;
/// Hard cap on total chunk descriptors across all streams in a single bank.
pub const MAX_TOTAL_CHUNKS: u64 = MAX_STREAMS * MAX_CHUNKS_PER_STREAM;
/// Streams whose format chunks are read; later streams only get their chunk list.
pub const MAX_DETAIL_STREAMS: usize = 4_096;
/// Minimum channels required in a valid stream-format chunk (guards against zero-division).
pub const MIN_CHANNELS: u32 = 1;
/// Maximum channels accepted in a stream-format chunk.
pub const MAX_CHANNELS: u32 = 64;
/// Minimum non-zero sample rate in Hz (guards against zero-division in duration math).
pub const MIN_SAMPLE_RATE: u16 = 1;
/// Absolute ceiling on bytes read from a bank.
pub const MAX_READ_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum warnings stored; further ones are only counted.
pub const MAX_WARNINGS: usize = 64;
/// Default number of streams listed in output.
pub const DEFAULT_MAX_LISTED_STREAMS: usize = 32;

const INDEX_ENTRY_SIZE: u64 = 2;
const STREAM_ID_ENTRY_SIZE: u64 = 4;
const NARROW_DESC_SIZE: u64 = 8;
const WIDE_DESC_SIZE: u64 = 16;
const FORMAT_CHUNK_SIZE: u64 = 20;
const STREAM_FORMAT_HEADER_SIZE: u64 = 12;
const STREAM_FORMAT_CHANNEL_SIZE: u64 = 16;
const STREAM_FORMAT_MAX_READ: u64 =
    STREAM_FORMAT_HEADER_SIZE + STREAM_FORMAT_CHANNEL_SIZE * MAX_CHANNELS as u64;

pub const TAG_DATA: u8 = 0x55;
pub const TAG_FORMAT: u8 = 0xFA;
pub const TAG_STREAM_FORMAT: u8 = 0x48;

pub const FLAG_CHUNK_INDICES: u16 = 0x0002;
pub const FLAG_MULTI_CHANNEL: u16 = 0x0004;
pub const FLAG_WIDE_DESCRIPTORS: u16 = 0x0008;

/// Versions this tool knows how to interpret. Anything else is reported as unrecognised and
/// the tables are not interpreted.
pub const KNOWN_VERSIONS: &[u16] = &[1];

/// Flag bits this tool understands (single table; extend here).
pub const FLAG_TABLE: &[(u16, &str)] = &[
    (FLAG_CHUNK_INDICES, "chunk_indices"),
    (FLAG_MULTI_CHANNEL, "multi_channel"),
    (FLAG_WIDE_DESCRIPTORS, "wide_descriptors"),
];

/// Chunk tags this tool names (single table; extend here).
pub const CHUNK_TAG_TABLE: &[(u8, &str)] = &[
    (TAG_DATA, "data"),
    (TAG_FORMAT, "format"),
    (TAG_STREAM_FORMAT, "stream_format"),
    (0x5B, "seek_table"),
    (0x5A, "markers"),
    (0x5C, "animation"),
    (0x36, "peak"),
    (0x68, "midi"),
    (0xD9, "granular_grains"),
    (0xBD, "granular_loops"),
];

/// Whether the web audio path (`web/workers/audio_mixer.js`) can decode a codec today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebSupport {
    Yes,
    /// Not decodable yet (for example XMA2); no listed codec uses it until its id is verified.
    #[allow(dead_code)]
    No,
    Unknown,
}

impl WebSupport {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yes => "yes",
            Self::No => "no",
            Self::Unknown => "unknown",
        }
    }
}

/// Codec ids this tool names (single table; extend here once an id is verified).
/// Entries: id, name, web decodable today.
pub const CODEC_TABLE: &[(u8, &str, WebSupport)] = &[
    (0x00, "PCM16", WebSupport::Yes),
    (0x04, "IMA-ADPCM", WebSupport::Yes),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u16(self, b: &[u8]) -> Option<u16> {
        let a: [u8; 2] = b.get(..2)?.try_into().ok()?;
        Some(match self {
            Self::Little => u16::from_le_bytes(a),
            Self::Big => u16::from_be_bytes(a),
        })
    }
    fn u32(self, b: &[u8]) -> Option<u32> {
        let a: [u8; 4] = b.get(..4)?.try_into().ok()?;
        Some(match self {
            Self::Little => u32::from_le_bytes(a),
            Self::Big => u32::from_be_bytes(a),
        })
    }
    fn u64(self, b: &[u8]) -> Option<u64> {
        let a: [u8; 8] = b.get(..8)?.try_into().ok()?;
        Some(match self {
            Self::Little => u64::from_le_bytes(a),
            Self::Big => u64::from_be_bytes(a),
        })
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Little => "little",
            Self::Big => "big",
        }
    }
}

/// Codec id resolved through [`CODEC_TABLE`]; unknown ids keep their raw value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Codec {
    pub id: u8,
}

impl Codec {
    pub fn entry(self) -> Option<&'static (u8, &'static str, WebSupport)> {
        CODEC_TABLE.iter().find(|e| e.0 == self.id)
    }
    #[allow(dead_code)]
    pub fn is_known(self) -> bool {
        self.entry().is_some()
    }
    pub fn web_support(self) -> WebSupport {
        self.entry().map_or(WebSupport::Unknown, |e| e.2)
    }
    fn label_cow(self, endian: Endian) -> Cow<'static, str> {
        match self.entry() {
            Some((_, "PCM16", _)) => Cow::Borrowed(match endian {
                Endian::Little => "PCM16-LE",
                Endian::Big => "PCM16-BE",
            }),
            Some((_, name, _)) => Cow::Borrowed(*name),
            None => Cow::Owned(format!("unknown({})", self.id)),
        }
    }
    fn write_label(self, out: &mut String, endian: Endian) {
        match self.entry() {
            Some((_, "PCM16", _)) => out.push_str(match endian {
                Endian::Little => "PCM16-LE",
                Endian::Big => "PCM16-BE",
            }),
            Some((_, name, _)) => out.push_str(name),
            None => {
                let _ = write!(out, "unknown({})", self.id);
            }
        }
    }
    /// Label; PCM16 carries the bank endianness.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn label(self, endian: Endian) -> String {
        self.label_cow(endian).into_owned()
    }
}

pub fn chunk_tag_name(tag: u8) -> Option<&'static str> {
    CHUNK_TAG_TABLE.iter().find(|e| e.0 == tag).map(|e| e.1)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkInfo {
    pub tag: u8,
    pub offset: u64,
    pub size: u64,
}

impl ChunkInfo {
    pub fn tag_name(&self) -> Option<&'static str> {
        chunk_tag_name(self.tag)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatInfo {
    pub samples: u32,
    pub loop_point: i32,
    pub sample_rate: u16,
    pub headroom: i16,
    pub loop_begin: u16,
    pub loop_end: u16,
    pub play_end: u16,
    pub play_begin: u8,
    pub codec: Codec,
}

impl FormatInfo {
    pub fn has_valid_sample_rate(&self) -> bool {
        self.sample_rate >= MIN_SAMPLE_RATE
    }

    pub fn duration_ms(&self) -> Option<u64> {
        duration_ms(self.samples, self.sample_rate)
    }
}

fn duration_ms(samples: u32, rate: u16) -> Option<u64> {
    if rate < MIN_SAMPLE_RATE {
        return None;
    }
    u64::from(samples)
        .checked_mul(1000)?
        .checked_div(u64::from(rate))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelFormat {
    pub id: u32,
    pub samples: u32,
    pub headroom: i16,
    pub sample_rate: u16,
    pub codec: Codec,
}

impl ChannelFormat {
    pub fn has_valid_sample_rate(&self) -> bool {
        self.sample_rate >= MIN_SAMPLE_RATE
    }

    pub fn duration_ms(&self) -> Option<u64> {
        duration_ms(self.samples, self.sample_rate)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamFormatInfo {
    pub block_count: u32,
    pub block_size: u32,
    pub channel_count: u32,
    pub channels: Vec<ChannelFormat>,
}

impl StreamFormatInfo {
    /// Bytes per channel in each streaming block, guarded against zero channels.
    #[allow(dead_code)]
    pub fn bytes_per_channel_block(&self) -> Option<u32> {
        if self.channel_count < MIN_CHANNELS {
            None
        } else {
            self.block_size.checked_div(self.channel_count)
        }
    }

    /// Total declared streaming block bytes (`block_count * block_size`), overflow-checked.
    #[allow(dead_code)]
    pub fn total_block_bytes(&self) -> Option<u64> {
        u64::from(self.block_count).checked_mul(u64::from(self.block_size))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamInfo {
    pub id: u32,
    pub chunk_index: Option<u16>,
    pub chunks: Vec<ChunkInfo>,
    pub format: Option<FormatInfo>,
    pub stream_format: Option<StreamFormatInfo>,
}

impl StreamInfo {
    pub fn data_bytes(&self) -> u64 {
        self.chunks
            .iter()
            .filter(|c| c.tag == TAG_DATA)
            .fold(0u64, |a, c| a.saturating_add(c.size))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwcReport {
    pub file_name: String,
    pub file_size: u64,
    pub endian: Endian,
    pub version: u16,
    pub version_known: bool,
    pub flags: u16,
    pub unknown_flag_bits: u16,
    pub stream_count: u32,
    pub data_offset: u32,
    /// False when the version is unrecognised and the tables were not interpreted.
    pub tables_parsed: bool,
    pub table_end: u64,
    pub streams: Vec<StreamInfo>,
    pub streams_inspected: usize,
    pub chunk_count: u64,
    /// Sum of data-chunk sizes per codec label (deterministic order).
    pub payload_bytes_by_codec: BTreeMap<String, u64>,
    pub bytes_read: u64,
    pub warnings: Vec<String>,
    pub warnings_suppressed: u64,
}

impl AwcReport {
    #[allow(dead_code)]
    pub fn flag_names(&self) -> Vec<&'static str> {
        FLAG_TABLE
            .iter()
            .filter(|(bit, _)| self.flags & bit != 0)
            .map(|(_, n)| *n)
            .collect()
    }
}

#[derive(Debug)]
pub enum AwcError {
    Io(io::Error),
    TruncatedHeader {
        actual: u64,
        expected: u64,
    },
    InvalidMagic {
        found: [u8; 4],
        looks_encrypted: bool,
    },
    TooManyStreams {
        count: u64,
        max: u64,
    },
    TooManyChunks {
        count: u64,
        max: u64,
    },
    TruncatedTable {
        table: &'static str,
        required: u64,
        actual: u64,
    },
    SizeOverflow,
    ReadBudgetExceeded {
        limit: u64,
    },
}

impl fmt::Display for AwcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error reading AWC bank: {err}"),
            Self::TruncatedHeader { actual, expected } => write!(
                f,
                "truncated AWC header: got {actual} bytes, need at least {expected} bytes"
            ),
            Self::InvalidMagic {
                found,
                looks_encrypted,
            } => {
                write!(
                    f,
                    "not a plain AWC header: magic {:02X} {:02X} {:02X} {:02X} (expected \"ADAT\" or \"TADA\")",
                    found[0], found[1], found[2], found[3]
                )?;
                if *looks_encrypted {
                    write!(
                        f,
                        "; the leading bytes look encrypted or compressed, which this tool does not handle"
                    )?;
                }
                Ok(())
            }
            Self::TooManyStreams { count, max } => write!(
                f,
                "implausible AWC stream count {count} (limit {max}); header is corrupt or an unrecognised revision"
            ),
            Self::TooManyChunks { count, max } => write!(
                f,
                "implausible AWC total chunk count {count} (limit {max}); header is corrupt or an unrecognised revision"
            ),
            Self::TruncatedTable {
                table,
                required,
                actual,
            } => write!(
                f,
                "truncated AWC {table}: needs {required} bytes but file is {actual} bytes"
            ),
            Self::SizeOverflow => write!(f, "AWC table sizes overflow 64-bit bounds"),
            Self::ReadBudgetExceeded { limit } => {
                write!(f, "AWC inspection would exceed the {limit} byte read limit")
            }
        }
    }
}

impl std::error::Error for AwcError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for AwcError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

struct Src<'a, R: Read + Seek> {
    reader: &'a mut R,
    file_size: u64,
    limit: u64,
    read: u64,
    pos: Option<u64>,
}

impl<R: Read + Seek> Src<'_, R> {
    fn check_bounds(&self, offset: u64, len: u64, what: &'static str) -> Result<(u64, u64), AwcError> {
        let end = offset.checked_add(len).ok_or(AwcError::SizeOverflow)?;
        if end > self.file_size {
            return Err(AwcError::TruncatedTable {
                table: what,
                required: end,
                actual: self.file_size,
            });
        }
        let total = self.read.checked_add(len).ok_or(AwcError::SizeOverflow)?;
        if total > self.limit {
            return Err(AwcError::ReadBudgetExceeded { limit: self.limit });
        }
        Ok((end, total))
    }

    /// Positioned bounded read directly into a caller-provided slice without heap allocation.
    fn read_at_into(
        &mut self,
        offset: u64,
        dst: &mut [u8],
        what: &'static str,
    ) -> Result<(), AwcError> {
        let len = dst.len() as u64;
        let (end, total) = self.check_bounds(offset, len, what)?;
        if dst.is_empty() {
            return Ok(());
        }
        if self.pos != Some(offset) {
            self.reader.seek(SeekFrom::Start(offset))?;
        }
        if let Err(err) = self.reader.read_exact(dst) {
            self.pos = None;
            return Err(AwcError::Io(err));
        }
        self.pos = Some(end);
        self.read = total;
        Ok(())
    }

    /// Positioned bounded read; the allocation happens only after all checks pass.
    fn read_at(&mut self, offset: u64, len: u64, what: &'static str) -> Result<Vec<u8>, AwcError> {
        let _ = self.check_bounds(offset, len, what)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let n = usize::try_from(len).map_err(|_| AwcError::SizeOverflow)?;
        let mut buf = vec![0u8; n];
        self.read_at_into(offset, &mut buf, what)?;
        Ok(buf)
    }
}

struct Warnings {
    list: Vec<String>,
    suppressed: u64,
}

impl Warnings {
    fn push(&mut self, msg: String) {
        if self.list.len() < MAX_WARNINGS {
            self.list.push(msg);
        } else {
            self.suppressed = self.suppressed.saturating_add(1);
        }
    }
}

fn looks_encrypted(head: &[u8]) -> bool {
    let Some(prefix) = head.get(..16) else {
        return false;
    };
    let mut seen = [false; 256];
    let mut distinct = 0u32;
    for &b in prefix {
        if !seen[b as usize] {
            seen[b as usize] = true;
            distinct += 1;
        }
    }
    distinct >= 12
}

/// Checked byte sizes and offsets for the optional chunk-index table and stream-id table.
/// Returns `(index_table_bytes, id_table_bytes, id_table_offset, desc_table_offset)`.
fn checked_stream_table_layout(
    stream_count: u64,
    has_indices: bool,
) -> Result<(u64, u64, u64, u64), AwcError> {
    if stream_count > MAX_STREAMS {
        return Err(AwcError::TooManyStreams {
            count: stream_count,
            max: MAX_STREAMS,
        });
    }
    let idx_len = if has_indices {
        stream_count
            .checked_mul(INDEX_ENTRY_SIZE)
            .ok_or(AwcError::SizeOverflow)?
    } else {
        0
    };
    let id_len = stream_count
        .checked_mul(STREAM_ID_ENTRY_SIZE)
        .ok_or(AwcError::SizeOverflow)?;
    let id_off = AWC_HEADER_SIZE
        .checked_add(idx_len)
        .ok_or(AwcError::SizeOverflow)?;
    let desc_off = id_off.checked_add(id_len).ok_or(AwcError::SizeOverflow)?;
    Ok((idx_len, id_len, id_off, desc_off))
}

/// Checked byte size and end offset for the chunk descriptor table.
/// Returns `(desc_table_bytes, table_end)`.
fn checked_desc_table_layout(
    desc_table_off: u64,
    total_chunks: u64,
    wide: bool,
) -> Result<(u64, u64), AwcError> {
    if total_chunks > MAX_TOTAL_CHUNKS {
        return Err(AwcError::TooManyChunks {
            count: total_chunks,
            max: MAX_TOTAL_CHUNKS,
        });
    }
    let desc_size = if wide {
        WIDE_DESC_SIZE
    } else {
        NARROW_DESC_SIZE
    };
    let desc_len = total_chunks
        .checked_mul(desc_size)
        .ok_or(AwcError::SizeOverflow)?;
    let table_end = desc_table_off
        .checked_add(desc_len)
        .ok_or(AwcError::SizeOverflow)?;
    Ok((desc_len, table_end))
}

/// Core inspector over any `Read + Seek` source, bounded by [`MAX_READ_BYTES`].
pub fn inspect_awc_reader<R: Read + Seek>(
    reader: &mut R,
    file_size: u64,
    file_name: &str,
) -> Result<AwcReport, AwcError> {
    inspect_awc_reader_with_limit(reader, file_size, file_name, MAX_READ_BYTES)
}

fn inspect_awc_reader_with_limit<R: Read + Seek>(
    reader: &mut R,
    file_size: u64,
    file_name: &str,
    limit: u64,
) -> Result<AwcReport, AwcError> {
    let mut src = Src {
        reader,
        file_size,
        limit,
        read: 0,
        pos: None,
    };
    let head_len = file_size.min(AWC_HEADER_SIZE);
    let mut head_buf = [0u8; AWC_HEADER_SIZE as usize];
    let head_len_usize = head_len as usize;
    src.read_at_into(0, &mut head_buf[..head_len_usize], "header")?;
    let head = &head_buf[..head_len_usize];
    let trunc = || AwcError::TruncatedHeader {
        actual: head_len,
        expected: AWC_HEADER_SIZE,
    };
    let magic: [u8; 4] = head
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(trunc)?;
    let endian = if magic == AWC_MAGIC_LE {
        Endian::Little
    } else if magic == AWC_MAGIC_BE {
        Endian::Big
    } else {
        return Err(AwcError::InvalidMagic {
            found: magic,
            looks_encrypted: looks_encrypted(head),
        });
    };
    if head_len < AWC_HEADER_SIZE {
        return Err(trunc());
    }
    let version = head
        .get(4..6)
        .and_then(|s| endian.u16(s))
        .ok_or_else(trunc)?;
    let flags = head
        .get(6..8)
        .and_then(|s| endian.u16(s))
        .ok_or_else(trunc)?;
    let stream_count = head
        .get(8..12)
        .and_then(|s| endian.u32(s))
        .ok_or_else(trunc)?;
    let data_offset = head
        .get(12..16)
        .and_then(|s| endian.u32(s))
        .ok_or_else(trunc)?;

    let known_bits = FLAG_TABLE.iter().fold(0u16, |a, (b, _)| a | b);
    let unknown_flag_bits = flags & !known_bits;
    let version_known = KNOWN_VERSIONS.contains(&version);
    let mut warn = Warnings {
        list: Vec::new(),
        suppressed: 0,
    };
    if !version_known {
        warn.push(format!(
            "unrecognised AWC version {version}; stream tables were not interpreted"
        ));
    }
    if unknown_flag_bits != 0 {
        warn.push(format!(
            "unrecognised flag bits 0x{unknown_flag_bits:04X} (raw flags 0x{flags:04X})"
        ));
    }

    let mut report = AwcReport {
        file_name: file_name.to_string(),
        file_size,
        endian,
        version,
        version_known,
        flags,
        unknown_flag_bits,
        stream_count,
        data_offset,
        tables_parsed: false,
        table_end: AWC_HEADER_SIZE,
        streams: Vec::new(),
        streams_inspected: 0,
        chunk_count: 0,
        payload_bytes_by_codec: BTreeMap::new(),
        bytes_read: 0,
        warnings: Vec::new(),
        warnings_suppressed: 0,
    };

    if !version_known {
        finish(&mut report, warn, src.read);
        return Ok(report);
    }

    let n = u64::from(stream_count);
    let has_indices = flags & FLAG_CHUNK_INDICES != 0;
    let wide = flags & FLAG_WIDE_DESCRIPTORS != 0;
    let (idx_len, id_len, id_off, desc_off) = checked_stream_table_layout(n, has_indices)?;
    if wide {
        warn.push(
            "wide chunk descriptors use an assumed layout (unverified); chunk values may be wrong"
                .to_string(),
        );
    }
    let desc_size: u64 = if wide {
        WIDE_DESC_SIZE
    } else {
        NARROW_DESC_SIZE
    };

    let indices = if has_indices {
        Some(src.read_at(AWC_HEADER_SIZE, idx_len, "chunk index table")?)
    } else {
        None
    };
    let id_bytes = src.read_at(id_off, id_len, "stream id table")?;

    let n_usize = usize::try_from(n).map_err(|_| AwcError::SizeOverflow)?;
    let expected_id_bytes = n_usize
        .checked_mul(STREAM_ID_ENTRY_SIZE as usize)
        .ok_or(AwcError::SizeOverflow)?;
    if id_bytes.len() != expected_id_bytes {
        return Err(AwcError::SizeOverflow);
    }

    let mut ids = Vec::with_capacity(n_usize);
    let mut total_chunks: u64 = 0;
    for entry in id_bytes.chunks_exact(STREAM_ID_ENTRY_SIZE as usize) {
        let v = endian.u32(entry).ok_or(AwcError::SizeOverflow)?;
        let count = v >> 29;
        total_chunks = total_chunks
            .checked_add(u64::from(count))
            .ok_or(AwcError::SizeOverflow)?;
        ids.push((v & 0x1FFF_FFFF, count as usize));
    }

    let (desc_len, table_end) = checked_desc_table_layout(desc_off, total_chunks, wide)?;
    let desc_bytes = src.read_at(desc_off, desc_len, "chunk descriptor table")?;
    report.table_end = table_end;
    report.tables_parsed = true;
    report.chunk_count = total_chunks;
    if u64::from(data_offset) < table_end {
        warn.push(format!(
            "data offset {data_offset} lies before the end of the header tables ({table_end})"
        ));
    }
    if u64::from(data_offset) > file_size {
        warn.push(format!(
            "data offset {data_offset} exceeds file size {file_size}"
        ));
    }
    if n == 0 {
        warn.push("bank declares zero streams".to_string());
    }

    // Build streams using exact-chunk iterators (validated lengths already match).
    let desc_size_usize = usize::try_from(desc_size).map_err(|_| AwcError::SizeOverflow)?;
    let mut desc_iter = desc_bytes.chunks_exact(desc_size_usize);
    let mut idx_iter = indices
        .as_deref()
        .map(|b| b.chunks_exact(INDEX_ENTRY_SIZE as usize));
    let mut streams = Vec::with_capacity(ids.len());
    for &(id, count) in &ids {
        let mut chunks = Vec::with_capacity(count);
        for _ in 0..count {
            let d = desc_iter.next().ok_or(AwcError::SizeOverflow)?;
            let chunk = if wide {
                let tagword = endian.u32(&d[..4]).ok_or(AwcError::SizeOverflow)?;
                let size = endian.u32(&d[4..8]).ok_or(AwcError::SizeOverflow)?;
                let offset = endian.u64(&d[8..16]).ok_or(AwcError::SizeOverflow)?;
                ChunkInfo {
                    tag: (tagword & 0xFF) as u8,
                    size: u64::from(size),
                    offset,
                }
            } else {
                let v = endian.u64(d).ok_or(AwcError::SizeOverflow)?;
                ChunkInfo {
                    tag: (v & 0xFF) as u8,
                    size: (v >> 8) & 0x0FFF_FFFF,
                    offset: (v >> 36) & 0x0FFF_FFFF,
                }
            };
            chunks.push(chunk);
        }
        let chunk_index = idx_iter
            .as_mut()
            .and_then(|it| it.next())
            .and_then(|b| endian.u16(b));
        streams.push(StreamInfo {
            id,
            chunk_index,
            chunks,
            format: None,
            stream_format: None,
        });
    }

    // Deterministic canonical stream enumeration: ascending stream ID,
    // stable sort preserves original table order for duplicate stream IDs.
    streams.sort_by_key(|s| s.id);

    // Detect duplicate stream IDs in deterministic ascending-id order via a single O(N) pass
    // over the already-sorted stream list (zero BTreeMap allocation).
    let mut i = 0usize;
    while i < streams.len() {
        let id = streams[i].id;
        let mut j = i + 1;
        while j < streams.len() && streams[j].id == id {
            j += 1;
        }
        let count = j - i;
        if count > 1 {
            warn.push(format!("duplicate stream id 0x{id:08X} appears {count} times"));
        }
        i = j;
    }
    report.streams = streams;

    // Collect bank-wide audio data ranges once so no format/stream-format read
    // can ever overlap audio payload from the same or any other stream.
    let bank_data_ranges = collect_merged_data_ranges(&report.streams);

    // Detail pass: only small format chunks are read, never data chunks.
    let detailed = report.streams.len().min(MAX_DETAIL_STREAMS);
    if report.streams.len() > detailed {
        warn.push(format!(
            "only the first {detailed} of {} streams had their format chunks read",
            report.streams.len()
        ));
    }
    for stream in report.streams.iter_mut().take(detailed) {
        inspect_stream(&mut src, endian, stream, &bank_data_ranges, &mut warn)?;
    }
    report.streams_inspected = detailed;

    // Payload totals (BTreeMap guarantees deterministic key order).
    let mut totals: BTreeMap<String, u64> = BTreeMap::new();
    for s in &report.streams[..detailed] {
        let bytes = s.data_bytes();
        if bytes == 0 {
            continue;
        }
        let label: Cow<'static, str> = if let Some(f) = &s.format {
            f.codec.label_cow(endian)
        } else if let Some(sf) = &s.stream_format {
            match sf.channels.first() {
                None => Cow::Borrowed("no format information"),
                Some(first_ch) => {
                    let first_label = first_ch.codec.label_cow(endian);
                    if sf.channels[1..]
                        .iter()
                        .all(|c| c.codec.id == first_ch.codec.id || c.codec.label_cow(endian) == first_label)
                    {
                        first_label
                    } else {
                        Cow::Borrowed("mixed")
                    }
                }
            }
        } else {
            Cow::Borrowed("no format information")
        };
        if let Some(existing) = totals.get_mut(label.as_ref()) {
            *existing = existing.saturating_add(bytes);
        } else {
            totals.insert(label.into_owned(), bytes);
        }
    }
    report.payload_bytes_by_codec = totals;

    finish(&mut report, warn, src.read);
    Ok(report)
}

fn finish(report: &mut AwcReport, warn: Warnings, bytes_read: u64) {
    report.warnings = warn.list;
    report.warnings_suppressed = warn.suppressed;
    report.bytes_read = bytes_read;
}

#[cfg(test)]
fn overlaps(a_off: u64, a_len: u64, b_off: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_start = u128::from(a_off);
    let a_end = a_start + u128::from(a_len);
    let b_start = u128::from(b_off);
    let b_end = b_start + u128::from(b_len);
    a_start < b_end && b_start < a_end
}

fn collect_merged_data_ranges(streams: &[StreamInfo]) -> Vec<(u128, u128)> {
    let mut ranges: Vec<(u128, u128)> = streams
        .iter()
        .flat_map(|s| s.chunks.iter())
        .filter(|c| c.tag == TAG_DATA && c.size > 0)
        .map(|c| {
            let start = u128::from(c.offset);
            (start, start + u128::from(c.size))
        })
        .collect();
    if ranges.len() <= 1 {
        return ranges;
    }
    ranges.sort_unstable();
    let mut write_idx = 0usize;
    for read_idx in 1..ranges.len() {
        let (start, end) = ranges[read_idx];
        if start <= ranges[write_idx].1 {
            ranges[write_idx].1 = ranges[write_idx].1.max(end);
        } else {
            write_idx += 1;
            ranges[write_idx] = (start, end);
        }
    }
    ranges.truncate(write_idx + 1);
    ranges
}

fn overlaps_merged_ranges(offset: u64, len: u64, merged: &[(u128, u128)]) -> bool {
    if len == 0 || merged.is_empty() {
        return false;
    }
    let start = u128::from(offset);
    let end = start + u128::from(len);
    let idx = merged.partition_point(|&(r_start, _)| r_start < end);
    idx > 0 && merged[idx - 1].1 > start
}

fn inspect_stream<R: Read + Seek>(
    src: &mut Src<'_, R>,
    endian: Endian,
    stream: &mut StreamInfo,
    data_ranges: &[(u128, u128)],
    warn: &mut Warnings,
) -> Result<(), AwcError> {
    let id = stream.id;
    let file_size = src.file_size;
    let mut first_format: Option<(u64, u64)> = None;
    let mut format_count = 0usize;
    let mut first_sfmt: Option<(u64, u64)> = None;
    let mut sfmt_count = 0usize;

    for c in &stream.chunks {
        match c.offset.checked_add(c.size) {
            None => {
                warn.push(format!(
                    "stream 0x{id:08X} chunk 0x{:02X} range {}+{} overflows u64 bounds",
                    c.tag, c.offset, c.size
                ));
            }
            Some(end) if end > file_size => {
                warn.push(format!(
                    "stream 0x{id:08X} chunk 0x{:02X} range {}..{} exceeds file size {file_size}",
                    c.tag, c.offset, end
                ));
            }
            Some(_) => {}
        }
        if c.tag == TAG_FORMAT {
            if first_format.is_none() {
                first_format = Some((c.offset, c.size));
            }
            format_count += 1;
        } else if c.tag == TAG_STREAM_FORMAT {
            if first_sfmt.is_none() {
                first_sfmt = Some((c.offset, c.size));
            }
            sfmt_count += 1;
        }
    }
    let readable = |offset: u64, size: u64| -> bool {
        match offset.checked_add(size) {
            Some(end) if end <= file_size => !overlaps_merged_ranges(offset, size, data_ranges),
            _ => false,
        }
    };

    if format_count > 1 {
        warn.push(format!(
            "stream 0x{id:08X} has {format_count} format chunks; inspecting the first"
        ));
    }
    if let Some((offset, size)) = first_format {
        if size < FORMAT_CHUNK_SIZE {
            warn.push(format!(
                "stream 0x{id:08X} format chunk is {size} bytes, expected at least {FORMAT_CHUNK_SIZE}"
            ));
        } else if !readable(offset, size) {
            warn.push(format!(
                "stream 0x{id:08X} format chunk is out of bounds or overlaps audio data; not read"
            ));
        } else {
            let mut b = [0u8; FORMAT_CHUNK_SIZE as usize];
            src.read_at_into(offset, &mut b, "format chunk")?;
            let bad = || AwcError::SizeOverflow;
            let format = FormatInfo {
                samples: endian.u32(&b[..4]).ok_or_else(bad)?,
                loop_point: endian.u32(&b[4..8]).ok_or_else(bad)? as i32,
                sample_rate: endian.u16(&b[8..10]).ok_or_else(bad)?,
                headroom: endian.u16(&b[10..12]).ok_or_else(bad)? as i16,
                loop_begin: endian.u16(&b[12..14]).ok_or_else(bad)?,
                loop_end: endian.u16(&b[14..16]).ok_or_else(bad)?,
                play_end: endian.u16(&b[16..18]).ok_or_else(bad)?,
                play_begin: b[18],
                codec: Codec { id: b[19] },
            };
            if !format.has_valid_sample_rate() {
                warn.push(format!(
                    "stream 0x{id:08X} format chunk declares invalid sample_rate 0 Hz; duration unavailable"
                ));
            }
            stream.format = Some(format);
        }
    }

    if sfmt_count > 1 {
        warn.push(format!(
            "stream 0x{id:08X} has {sfmt_count} stream-format chunks; inspecting the first"
        ));
    }
    if let Some((offset, size)) = first_sfmt {
        if size < STREAM_FORMAT_HEADER_SIZE {
            warn.push(format!(
                "stream 0x{id:08X} stream-format chunk is only {size} bytes"
            ));
        } else if !readable(offset, size) {
            warn.push(format!(
                "stream 0x{id:08X} stream-format chunk is out of bounds or overlaps audio data; not read"
            ));
        } else {
            let take = size.min(STREAM_FORMAT_MAX_READ);
            let take_usize = take as usize;
            let mut b_buf = [0u8; STREAM_FORMAT_MAX_READ as usize];
            src.read_at_into(offset, &mut b_buf[..take_usize], "stream-format chunk")?;
            let b = &b_buf[..take_usize];
            let bad = || AwcError::SizeOverflow;
            let block_count = endian.u32(&b[..4]).ok_or_else(bad)?;
            let block_size = endian.u32(&b[4..8]).ok_or_else(bad)?;
            let channel_count = endian.u32(&b[8..12]).ok_or_else(bad)?;
            if channel_count < MIN_CHANNELS {
                warn.push(format!(
                    "stream 0x{id:08X} declares 0 channels (expected {MIN_CHANNELS}..={MAX_CHANNELS}); channel table ignored"
                ));
            } else if channel_count > MAX_CHANNELS {
                warn.push(format!(
                    "stream 0x{id:08X} declares {channel_count} channels (limit {MAX_CHANNELS}); channel table ignored"
                ));
            } else {
                let chan_bytes = u64::from(channel_count)
                    .checked_mul(STREAM_FORMAT_CHANNEL_SIZE)
                    .ok_or_else(bad)?;
                let need = STREAM_FORMAT_HEADER_SIZE
                    .checked_add(chan_bytes)
                    .ok_or_else(bad)?;
                if need > take {
                    warn.push(format!(
                        "stream 0x{id:08X} stream-format chunk too small for {channel_count} channels"
                    ));
                } else {
                    if block_count > 0 && block_size == 0 {
                        warn.push(format!(
                            "stream 0x{id:08X} stream-format declares {block_count} blocks with block_size 0"
                        ));
                    }
                    let channel_count_usize =
                        usize::try_from(channel_count).map_err(|_| AwcError::SizeOverflow)?;
                    let header_size_usize = STREAM_FORMAT_HEADER_SIZE as usize;
                    let chan_size_usize = STREAM_FORMAT_CHANNEL_SIZE as usize;
                    let chan_table_end = header_size_usize
                        .checked_add(channel_count_usize * chan_size_usize)
                        .ok_or_else(bad)?;
                    let chan_slice = b.get(header_size_usize..chan_table_end).ok_or_else(bad)?;
                    let mut channels = Vec::with_capacity(channel_count_usize);
                    for (k, e) in chan_slice.chunks_exact(chan_size_usize).enumerate() {
                        let ch = ChannelFormat {
                            id: endian.u32(&e[..4]).ok_or_else(bad)?,
                            samples: endian.u32(&e[4..8]).ok_or_else(bad)?,
                            headroom: endian.u16(&e[8..10]).ok_or_else(bad)? as i16,
                            sample_rate: endian.u16(&e[10..12]).ok_or_else(bad)?,
                            codec: Codec { id: e[12] },
                        };
                        if !ch.has_valid_sample_rate() {
                            warn.push(format!(
                                "stream 0x{id:08X} channel {k} (id=0x{:08X}) declares invalid sample_rate 0 Hz; duration unavailable",
                                ch.id
                            ));
                        }
                        channels.push(ch);
                    }
                    stream.stream_format = Some(StreamFormatInfo {
                        block_count,
                        block_size,
                        channel_count,
                        channels,
                    });
                }
            }
        }
    }
    Ok(())
}

fn sanitize_file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().replace('\\', "/"))
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "unknown.awc".to_string())
}

/// Strictly read-only inspector for local `.awc` files of any size; see the module docs for the
/// read bound. Only the basename is stored in the report.
pub fn inspect_awc_file(path: &Path) -> Result<AwcReport, AwcError> {
    let mut file = fs::File::open(path)?;
    let size = file.metadata()?.len();
    inspect_awc_reader(&mut file, size, &sanitize_file_name(path))
}

/// One directory-mode result: path relative to the scanned root plus outcome.
pub type DirResult = (String, Result<AwcReport, AwcError>);

/// Recursively inspects every `*.awc` under `dir`, sorted deterministically by relative path.
pub fn inspect_awc_dir(dir: &Path) -> io::Result<Vec<DirResult>> {
    let mut found = Vec::new();
    let mut rel_buf = String::with_capacity(128);
    collect_awc(dir, &mut rel_buf, &mut found)?;
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = Vec::with_capacity(found.len());
    for (rel, path) in found {
        let result = fs::File::open(&path)
            .map_err(AwcError::from)
            .and_then(|mut f| {
                let size = f.metadata()?.len();
                inspect_awc_reader(&mut f, size, &rel)
            });
        out.push((rel, result));
    }
    Ok(out)
}

fn collect_awc(
    dir: &Path,
    rel_buf: &mut String,
    out: &mut Vec<(String, PathBuf)>,
) -> io::Result<()> {
    let mut subdirs: Vec<(OsString, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            subdirs.push((entry.file_name(), entry.path()));
        } else if file_type.is_file() {
            let file_name = entry.file_name();
            if Path::new(&file_name)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("awc"))
            {
                let prev_len = rel_buf.len();
                append_rel_component(rel_buf, &file_name);
                out.push((rel_buf.clone(), entry.path()));
                rel_buf.truncate(prev_len);
            }
        }
    }
    subdirs.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, path) in subdirs {
        let prev_len = rel_buf.len();
        append_rel_component(rel_buf, &name);
        let res = collect_awc(&path, rel_buf, out);
        rel_buf.truncate(prev_len);
        res?;
    }
    Ok(())
}

fn write_json_codec(o: &mut String, c: Codec, endian: Endian) {
    let entry = c.entry();
    let known = entry.is_some();
    let web = entry.map_or(WebSupport::Unknown, |e| e.2).as_str();
    let _ = write!(o, "{{\"id\": {}, \"name\": \"", c.id);
    c.write_label(o, endian);
    let _ = write!(o, "\", \"known\": {known}, \"web_decodable\": \"{web}\"}}");
}

fn write_opt_u64(o: &mut String, val: Option<u64>) {
    match val {
        Some(v) => {
            let _ = write!(o, "{v}");
        }
        None => o.push_str("null"),
    }
}

impl AwcReport {
    fn write_json(&self, o: &mut String, max_streams: usize, indent: &str, trailing_newline: bool) {
        let listed = self.streams.len().min(max_streams);
        o.push_str(indent);
        o.push_str("{\n");
        let _ = writeln!(o, "{indent}  \"abi_version\": {ABI_VERSION},");
        o.push_str(indent);
        o.push_str("  \"file_name\": \"");
        push_json_escaped(o, &self.file_name);
        o.push_str("\",\n");
        let _ = writeln!(o, "{indent}  \"file_size\": {},", self.file_size);
        let _ = writeln!(o, "{indent}  \"endianness\": \"{}\",", self.endian.as_str());
        let _ = writeln!(o, "{indent}  \"version\": {},", self.version);
        let _ = writeln!(o, "{indent}  \"version_known\": {},", self.version_known);
        let _ = write!(
            o,
            "{indent}  \"flags\": {{\"raw\": {}, \"hex\": \"0x{:04X}\", \"decoded\": [",
            self.flags, self.flags
        );
        let mut first_flag = true;
        for &(bit, name) in FLAG_TABLE {
            if self.flags & bit != 0 {
                if !first_flag {
                    o.push_str(", ");
                }
                first_flag = false;
                o.push('"');
                o.push_str(name);
                o.push('"');
            }
        }
        let _ = writeln!(o, "], \"unknown_bits\": {}}},", self.unknown_flag_bits);
        let _ = writeln!(o, "{indent}  \"stream_count\": {},", self.stream_count);
        let _ = writeln!(o, "{indent}  \"data_offset\": {},", self.data_offset);
        let _ = writeln!(o, "{indent}  \"tables_parsed\": {},", self.tables_parsed);
        let _ = writeln!(o, "{indent}  \"table_end\": {},", self.table_end);
        let _ = writeln!(o, "{indent}  \"chunk_count\": {},", self.chunk_count);
        let _ = writeln!(
            o,
            "{indent}  \"streams_inspected\": {},",
            self.streams_inspected
        );
        let _ = writeln!(o, "{indent}  \"streams_listed\": {listed},");
        let _ = writeln!(o, "{indent}  \"bytes_read\": {},", self.bytes_read);
        o.push_str(indent);
        o.push_str("  \"payload_bytes_by_codec\": {");
        for (i, (k, v)) in self.payload_bytes_by_codec.iter().enumerate() {
            if i > 0 {
                o.push_str(", ");
            }
            o.push('"');
            push_json_escaped(o, k);
            let _ = write!(o, "\": {v}");
        }
        o.push_str("},\n");
        o.push_str(indent);
        o.push_str("  \"streams\": [");
        for (i, s) in self.streams[..listed].iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            let _ = write!(o, "{indent}    {{\"id\": {}, ", s.id);
            match s.chunk_index {
                Some(ci) => {
                    let _ = write!(o, "\"chunk_index\": {ci}, ");
                }
                None => o.push_str("\"chunk_index\": null, "),
            }
            o.push_str("\"chunks\": [");
            for (ci, c) in s.chunks.iter().enumerate() {
                if ci > 0 {
                    o.push_str(", ");
                }
                let tag_name = c.tag_name();
                let _ = write!(o, "{{\"tag\": {}, \"name\": \"", c.tag);
                match tag_name {
                    Some(name) => o.push_str(name),
                    None => {
                        let _ = write!(o, "unknown(0x{:02X})", c.tag);
                    }
                }
                let _ = write!(
                    o,
                    "\", \"known\": {}, \"offset\": {}, \"size\": {}}}",
                    tag_name.is_some(),
                    c.offset,
                    c.size
                );
            }
            o.push_str("], ");
            match &s.format {
                Some(f) => {
                    let _ = write!(
                        o,
                        "\"format\": {{\"samples\": {}, \"sample_rate\": {}, \"channels\": 1, \"codec\": ",
                        f.samples, f.sample_rate
                    );
                    write_json_codec(o, f.codec, self.endian);
                    let _ = write!(
                        o,
                        ", \"loop_point\": {}, \"headroom\": {}, \"duration_ms\": ",
                        f.loop_point, f.headroom
                    );
                    write_opt_u64(o, f.duration_ms());
                    o.push_str("}, ");
                }
                None => o.push_str("\"format\": null, "),
            }
            match &s.stream_format {
                Some(sf) => {
                    let _ = write!(
                        o,
                        "\"stream_format\": {{\"block_count\": {}, \"block_size\": {}, \"channel_count\": {}, \"channels\": [",
                        sf.block_count, sf.block_size, sf.channel_count
                    );
                    for (ci, c) in sf.channels.iter().enumerate() {
                        if ci > 0 {
                            o.push_str(", ");
                        }
                        let _ = write!(
                            o,
                            "{{\"id\": {}, \"samples\": {}, \"sample_rate\": {}, \"headroom\": {}, \"codec\": ",
                            c.id, c.samples, c.sample_rate, c.headroom
                        );
                        write_json_codec(o, c.codec, self.endian);
                        o.push_str(", \"duration_ms\": ");
                        write_opt_u64(o, c.duration_ms());
                        o.push('}');
                    }
                    o.push_str("]}}");
                }
                None => o.push_str("\"stream_format\": null}"),
            }
        }
        if listed > 0 {
            o.push('\n');
            o.push_str(indent);
            o.push_str("  ");
        }
        o.push_str("],\n");
        o.push_str(indent);
        o.push_str("  \"warnings\": [");
        for (i, w) in self.warnings.iter().enumerate() {
            if i > 0 {
                o.push_str(", ");
            }
            o.push('"');
            push_json_escaped(o, w);
            o.push('"');
        }
        o.push_str("],\n");
        let _ = writeln!(
            o,
            "{indent}  \"warnings_suppressed\": {}",
            self.warnings_suppressed
        );
        o.push_str(indent);
        o.push('}');
        if trailing_newline {
            o.push('\n');
        }
    }

    /// Metadata-only JSON with deterministic field order (no audio bytes, basename only).
    /// `max_streams` limits how many streams are listed; totals still cover all inspected ones.
    pub fn to_json(&self, max_streams: usize) -> String {
        let listed = self.streams.len().min(max_streams);
        let mut o = String::with_capacity(640 + listed * 256 + self.warnings.len() * 64);
        self.write_json(&mut o, max_streams, "", true);
        o
    }

    fn write_line(&self, o: &mut String) {
        let _ = write!(
            o,
            "{}: {} endian, v{}{}, {} streams, {} chunks, ",
            self.file_name,
            self.endian.as_str(),
            self.version,
            if self.version_known {
                ""
            } else {
                " (unrecognised)"
            },
            self.stream_count,
            self.chunk_count,
        );
        write_bytes(o, self.file_size);
    }

    /// Compact one-line summary used in directory mode.
    #[allow(dead_code)]
    pub fn format_line(&self) -> String {
        let mut o = String::with_capacity(self.file_name.len() + 80);
        self.write_line(&mut o);
        o
    }

    pub fn format_human(&self, max_streams: usize) -> String {
        let listed = self.streams.len().min(max_streams);
        let mut o = String::with_capacity(512 + listed * 192 + self.warnings.len() * 64);
        o.push_str("AWC Audio Bank Header\n");
        let _ = writeln!(o, "  File:             {}", self.file_name);
        o.push_str("  File Size:        ");
        write_bytes(&mut o, self.file_size);
        let _ = writeln!(o, " ({} bytes)", self.file_size);
        let _ = writeln!(
            o,
            "  Endianness:       {} ({})",
            self.endian.as_str(),
            match self.endian {
                Endian::Little => "ADAT",
                Endian::Big => "TADA",
            }
        );
        let _ = writeln!(
            o,
            "  Version:          {} ({})",
            self.version,
            if self.version_known {
                "known"
            } else {
                "UNRECOGNISED"
            }
        );
        let _ = write!(o, "  Flags:            0x{:04X} (", self.flags);
        let mut first_flag = true;
        for &(bit, name) in FLAG_TABLE {
            if self.flags & bit != 0 {
                if !first_flag {
                    o.push_str(", ");
                }
                first_flag = false;
                o.push_str(name);
            }
        }
        if first_flag {
            o.push_str("none");
        }
        if self.unknown_flag_bits != 0 {
            let _ = write!(o, " + unknown bits 0x{:04X}", self.unknown_flag_bits);
        }
        o.push_str(")\n");
        let _ = writeln!(o, "  Streams:          {}", self.stream_count);
        let _ = writeln!(o, "  Chunks:           {}", self.chunk_count);
        let _ = writeln!(o, "  Data Offset:      {}", self.data_offset);
        let _ = writeln!(o, "  Tables End:       {}", self.table_end);
        let _ = writeln!(o, "  Bytes Read:       {}", self.bytes_read);
        if !self.tables_parsed {
            o.push_str("  Tables:           not interpreted (unrecognised version)\n");
        }
        if listed > 0 {
            let _ = writeln!(
                o,
                "Streams (showing {listed} of {}):",
                self.streams.len()
            );
        }
        for (i, s) in self.streams[..listed].iter().enumerate() {
            let _ = write!(o, "  #{i} id=0x{:08X} chunks={}", s.id, s.chunks.len());
            if let Some(ci) = s.chunk_index {
                let _ = write!(o, " chunk_index={ci}");
            }
            o.push('\n');
            for c in &s.chunks {
                match c.tag_name() {
                    Some(name) => {
                        let _ = writeln!(
                            o,
                            "      {name:<18} tag=0x{:02X} offset={} size={}",
                            c.tag, c.offset, c.size
                        );
                    }
                    None => {
                        // "unknown(0xNN)" is always 13 chars; pad to width 18 with 5 spaces.
                        let _ = writeln!(
                            o,
                            "      unknown(0x{:02X})      tag=0x{:02X} offset={} size={}",
                            c.tag, c.tag, c.offset, c.size
                        );
                    }
                }
            }
            if let Some(f) = &s.format {
                let _ = write!(o, "      format: {} Hz, {} samples", f.sample_rate, f.samples);
                if let Some(d) = f.duration_ms() {
                    let _ = write!(o, " ({d} ms)");
                }
                o.push_str(", codec ");
                f.codec.write_label(&mut o, self.endian);
                let _ = writeln!(o, " (web: {})", f.codec.web_support().as_str());
            }
            if let Some(sf) = &s.stream_format {
                let _ = writeln!(
                    o,
                    "      stream format: {} channels, {} blocks of {} bytes",
                    sf.channel_count, sf.block_count, sf.block_size
                );
                for (k, c) in sf.channels.iter().enumerate() {
                    let _ = write!(
                        o,
                        "        ch{k}: id={} {} Hz, {} samples, codec ",
                        c.id, c.sample_rate, c.samples
                    );
                    c.codec.write_label(&mut o, self.endian);
                    let _ = writeln!(o, " (web: {})", c.codec.web_support().as_str());
                }
            }
        }
        if !self.payload_bytes_by_codec.is_empty() {
            o.push_str("Payload bytes by codec:\n");
            for (k, v) in &self.payload_bytes_by_codec {
                let _ = write!(o, "  {k:<18} ");
                write_bytes(&mut o, *v);
                let _ = writeln!(o, " ({v} bytes)");
            }
        }
        if !self.warnings.is_empty() {
            o.push_str("Warnings:\n");
            for w in &self.warnings {
                let _ = writeln!(o, "  - {w}");
            }
            if self.warnings_suppressed > 0 {
                let _ = writeln!(
                    o,
                    "  - {} further warnings suppressed",
                    self.warnings_suppressed
                );
            }
        }
        o
    }
}

/// Renders directory-mode results as JSON (deterministic; relative paths only).
pub fn dir_to_json(results: &[DirResult], max_streams: usize) -> String {
    let errors = results.iter().filter(|r| r.1.is_err()).count();
    let mut o = String::with_capacity(128 + results.len() * 512);
    o.push_str("{\n");
    let _ = writeln!(o, "  \"abi_version\": {ABI_VERSION},");
    let _ = writeln!(o, "  \"file_count\": {},", results.len());
    let _ = writeln!(o, "  \"error_count\": {errors},");
    o.push_str("  \"files\": [");
    for (i, (rel, res)) in results.iter().enumerate() {
        o.push_str(if i == 0 { "\n" } else { ",\n" });
        match res {
            Ok(r) => r.write_json(&mut o, max_streams, "    ", false),
            Err(e) => {
                o.push_str("    {\"file_name\": \"");
                push_json_escaped(&mut o, rel);
                o.push_str("\", \"error\": \"");
                push_json_escaped(&mut o, &e.to_string());
                o.push_str("\"}");
            }
        }
    }
    if !results.is_empty() {
        o.push_str("\n  ");
    }
    o.push_str("]\n}\n");
    o
}

/// Renders directory-mode results as one line per file.
pub fn dir_format_human(results: &[DirResult]) -> String {
    let mut o = String::with_capacity(32 + results.len() * 96);
    let _ = writeln!(o, "AWC banks found: {}", results.len());
    for (rel, res) in results {
        match res {
            Ok(r) => {
                o.push_str("  ");
                r.write_line(&mut o);
                o.push('\n');
            }
            Err(e) => {
                let _ = writeln!(o, "  {rel}: ERROR {e}");
            }
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let d =
            std::env::temp_dir().join(format!("playgta6_awc_{label}_{}_{}", std::process::id(), n));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    // ---- in-test synthetic bank writer ----

    type Chunks = Vec<(u8, Vec<u8>)>;

    struct B {
        endian: Endian,
        version: u16,
        flags: u16,
        streams: Vec<(u32, Chunks)>,
        indices: Vec<u16>,
    }

    struct Built {
        bytes: Vec<u8>,
        table_end: usize,
        payload: Vec<(u64, u64)>,
    }

    fn put16(e: Endian, v: u16) -> [u8; 2] {
        match e {
            Endian::Little => v.to_le_bytes(),
            Endian::Big => v.to_be_bytes(),
        }
    }
    fn put32(e: Endian, v: u32) -> [u8; 4] {
        match e {
            Endian::Little => v.to_le_bytes(),
            Endian::Big => v.to_be_bytes(),
        }
    }
    fn put64(e: Endian, v: u64) -> [u8; 8] {
        match e {
            Endian::Little => v.to_le_bytes(),
            Endian::Big => v.to_be_bytes(),
        }
    }

    impl B {
        fn new(endian: Endian) -> Self {
            B {
                endian,
                version: 1,
                flags: 0,
                streams: Vec::new(),
                indices: Vec::new(),
            }
        }
        fn stream(mut self, id: u32, chunks: Chunks) -> Self {
            self.streams.push((id, chunks));
            self
        }
        fn flags(mut self, f: u16) -> Self {
            self.flags |= f;
            self
        }
        fn build(&self) -> Built {
            let e = self.endian;
            let wide = self.flags & FLAG_WIDE_DESCRIPTORS != 0;
            let has_idx = self.flags & FLAG_CHUNK_INDICES != 0;
            let n = self.streams.len();
            let total: usize = self.streams.iter().map(|s| s.1.len()).sum();
            let table_end =
                16 + if has_idx { n * 2 } else { 0 } + n * 4 + total * if wide { 16 } else { 8 };
            let mut out = Vec::new();
            out.extend_from_slice(match e {
                Endian::Little => &AWC_MAGIC_LE,
                Endian::Big => &AWC_MAGIC_BE,
            });
            out.extend_from_slice(&put16(e, self.version));
            out.extend_from_slice(&put16(e, self.flags));
            out.extend_from_slice(&put32(e, n as u32));
            out.extend_from_slice(&put32(e, table_end as u32));
            if has_idx {
                for i in 0..n {
                    let v = self.indices.get(i).copied().unwrap_or(i as u16);
                    out.extend_from_slice(&put16(e, v));
                }
            }
            for (id, chunks) in &self.streams {
                out.extend_from_slice(&put32(e, id | ((chunks.len() as u32) << 29)));
            }
            let mut body = Vec::new();
            let mut payload = Vec::new();
            let mut descs = Vec::new();
            for (_, chunks) in &self.streams {
                for (tag, data) in chunks {
                    let off = (table_end + body.len()) as u64;
                    let size = data.len() as u64;
                    if *tag == TAG_DATA {
                        payload.push((off, size));
                    }
                    if wide {
                        descs.extend_from_slice(&put32(e, u32::from(*tag)));
                        descs.extend_from_slice(&put32(e, size as u32));
                        descs.extend_from_slice(&put64(e, off));
                    } else {
                        descs.extend_from_slice(&put64(
                            e,
                            u64::from(*tag) | (size << 8) | (off << 36),
                        ));
                    }
                    body.extend_from_slice(data);
                }
            }
            out.extend_from_slice(&descs);
            assert_eq!(out.len(), table_end);
            out.extend_from_slice(&body);
            Built {
                bytes: out,
                table_end,
                payload,
            }
        }
    }

    fn fmt_chunk(e: Endian, samples: u32, rate: u16, codec: u8) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&put32(e, samples));
        v.extend_from_slice(&put32(e, (-1i32) as u32));
        v.extend_from_slice(&put16(e, rate));
        v.extend_from_slice(&put16(e, (-5i16) as u16));
        v.extend_from_slice(&put16(e, 1));
        v.extend_from_slice(&put16(e, 2));
        v.extend_from_slice(&put16(e, 3));
        v.push(4);
        v.push(codec);
        assert_eq!(v.len(), 20);
        v
    }

    fn sfmt_chunk(e: Endian, blocks: u32, bsize: u32, chans: &[(u32, u32, u16, u8)]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&put32(e, blocks));
        v.extend_from_slice(&put32(e, bsize));
        v.extend_from_slice(&put32(e, chans.len() as u32));
        for (id, samples, rate, codec) in chans {
            v.extend_from_slice(&put32(e, *id));
            v.extend_from_slice(&put32(e, *samples));
            v.extend_from_slice(&put16(e, 0));
            v.extend_from_slice(&put16(e, *rate));
            v.push(*codec);
            v.extend_from_slice(&[0, 0, 0]);
        }
        v
    }

    fn inspect(bytes: &[u8]) -> Result<AwcReport, AwcError> {
        let mut c = Cursor::new(bytes.to_vec());
        inspect_awc_reader(&mut c, bytes.len() as u64, "t.awc")
    }

    fn simple(e: Endian, codec: u8) -> Built {
        B::new(e)
            .stream(
                0x1234,
                vec![
                    (TAG_FORMAT, fmt_chunk(e, 48_000, 24_000, codec)),
                    (TAG_DATA, vec![0xEE; 256]),
                ],
            )
            .build()
    }

    // ---- reader wrappers ----

    struct Guard {
        inner: Cursor<Vec<u8>>,
        forbidden: Vec<(u64, u64)>,
        total: u64,
    }
    impl Read for Guard {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let pos = self.inner.position();
            if overlaps_any(pos, buf.len() as u64, &self.forbidden) {
                return Err(io::Error::other("touched payload"));
            }
            let n = self.inner.read(buf)?;
            self.total += n as u64;
            Ok(n)
        }
    }
    impl Seek for Guard {
        fn seek(&mut self, p: SeekFrom) -> io::Result<u64> {
            self.inner.seek(p)
        }
    }
    fn overlaps_any(pos: u64, len: u64, r: &[(u64, u64)]) -> bool {
        r.iter().any(|(o, l)| overlaps(pos, len, *o, *l))
    }

    // ---- tests ----

    #[test]
    fn parses_little_endian_single_stream() {
        let b = simple(Endian::Little, 0);
        let r = inspect(&b.bytes).unwrap();
        assert_eq!(r.endian, Endian::Little);
        assert_eq!(r.version, 1);
        assert!(r.version_known && r.tables_parsed);
        assert_eq!(r.stream_count, 1);
        assert_eq!(r.chunk_count, 2);
        assert_eq!(r.table_end, b.table_end as u64);
        let s = &r.streams[0];
        assert_eq!(s.id, 0x1234);
        assert_eq!(s.chunks.len(), 2);
        assert_eq!(s.chunks[0].tag_name(), Some("format"));
        assert_eq!(s.chunks[1].size, 256);
        let f = s.format.as_ref().unwrap();
        assert_eq!(f.samples, 48_000);
        assert_eq!(f.sample_rate, 24_000);
        assert_eq!(f.loop_point, -1);
        assert_eq!(f.headroom, -5);
        assert_eq!(
            (f.loop_begin, f.loop_end, f.play_end, f.play_begin),
            (1, 2, 3, 4)
        );
        assert_eq!(f.duration_ms(), Some(2000));
        assert_eq!(r.payload_bytes_by_codec.get("PCM16-LE"), Some(&256));
        assert!(r.warnings.is_empty(), "{:?}", r.warnings);
    }

    #[test]
    fn big_endian_matches_little_endian_contents() {
        let l = inspect(&simple(Endian::Little, 4).bytes).unwrap();
        let g = inspect(&simple(Endian::Big, 4).bytes).unwrap();
        assert_eq!(g.endian, Endian::Big);
        assert_eq!(l.streams, g.streams);
        assert_eq!(g.payload_bytes_by_codec.get("IMA-ADPCM"), Some(&256));
        let pcm_be = inspect(&simple(Endian::Big, 0).bytes).unwrap();
        assert!(pcm_be.payload_bytes_by_codec.contains_key("PCM16-BE"));
    }

    #[test]
    fn multi_channel_streaming_bank() {
        for e in [Endian::Little, Endian::Big] {
            let b = B::new(e)
                .flags(FLAG_MULTI_CHANNEL)
                .stream(
                    7,
                    vec![
                        (
                            TAG_STREAM_FORMAT,
                            sfmt_chunk(e, 10, 2048, &[(1, 1000, 32_000, 4), (2, 1000, 32_000, 4)]),
                        ),
                        (TAG_DATA, vec![0x11; 4096]),
                        (0x5B, vec![0; 16]),
                    ],
                )
                .build();
            let r = inspect(&b.bytes).unwrap();
            assert_eq!(r.flag_names(), vec!["multi_channel"]);
            let sf = r.streams[0].stream_format.as_ref().unwrap();
            assert_eq!(
                (sf.block_count, sf.block_size, sf.channel_count),
                (10, 2048, 2)
            );
            assert_eq!(sf.channels[1].id, 2);
            assert_eq!(sf.channels[1].sample_rate, 32_000);
            assert_eq!(r.payload_bytes_by_codec.get("IMA-ADPCM"), Some(&4096));
        }
    }

    #[test]
    fn mixed_channel_codecs_are_labelled_mixed() {
        let e = Endian::Little;
        let b = B::new(e)
            .stream(
                1,
                vec![
                    (
                        TAG_STREAM_FORMAT,
                        sfmt_chunk(e, 1, 1, &[(1, 1, 1, 0), (2, 1, 1, 4)]),
                    ),
                    (TAG_DATA, vec![0; 10]),
                ],
            )
            .build();
        let r = inspect(&b.bytes).unwrap();
        assert_eq!(r.payload_bytes_by_codec.get("mixed"), Some(&10));
    }

    #[test]
    fn every_listed_chunk_tag_is_named_and_unknown_is_raw() {
        for (tag, name) in CHUNK_TAG_TABLE {
            let b = B::new(Endian::Little)
                .stream(1, vec![(*tag, vec![0; 8])])
                .build();
            let r = inspect(&b.bytes).unwrap();
            assert_eq!(r.streams[0].chunks[0].tag_name(), Some(*name));
        }
        let b = B::new(Endian::Little)
            .stream(1, vec![(0x01, vec![0; 8])])
            .build();
        let r = inspect(&b.bytes).unwrap();
        assert_eq!(r.streams[0].chunks[0].tag_name(), None);
        let j = r.to_json(10);
        assert!(j.contains("\"name\": \"unknown(0x01)\""));
        assert!(r.format_human(10).contains("unknown(0x01)"));
    }

    #[test]
    fn chunk_tag_table_has_no_duplicates() {
        for (i, a) in CHUNK_TAG_TABLE.iter().enumerate() {
            for b in &CHUNK_TAG_TABLE[i + 1..] {
                assert_ne!(a.0, b.0);
            }
        }
        for (i, a) in CODEC_TABLE.iter().enumerate() {
            for b in &CODEC_TABLE[i + 1..] {
                assert_ne!(a.0, b.0);
            }
        }
    }

    #[test]
    fn known_and_unknown_codecs() {
        for (id, name, web) in CODEC_TABLE {
            let r = inspect(&simple(Endian::Little, *id).bytes).unwrap();
            let c = r.streams[0].format.as_ref().unwrap().codec;
            assert!(c.is_known());
            assert_eq!(c.web_support(), *web);
            assert!(c.label(Endian::Little).starts_with(name));
        }
        for id in [1u8, 7, 8, 0xFF] {
            let r = inspect(&simple(Endian::Little, id).bytes).unwrap();
            let c = r.streams[0].format.as_ref().unwrap().codec;
            assert!(!c.is_known());
            assert_eq!(c.web_support(), WebSupport::Unknown);
            assert_eq!(c.label(Endian::Little), format!("unknown({id})"));
            let j = r.to_json(4);
            assert!(j.contains(&format!("\"name\": \"unknown({id})\", \"known\": false")));
            assert!(
                r.payload_bytes_by_codec
                    .contains_key(&format!("unknown({id})"))
            );
        }
    }

    #[test]
    fn wide_descriptors_parse_and_warn() {
        for e in [Endian::Little, Endian::Big] {
            let b = B::new(e)
                .flags(FLAG_WIDE_DESCRIPTORS)
                .stream(
                    9,
                    vec![
                        (TAG_FORMAT, fmt_chunk(e, 100, 8000, 0)),
                        (TAG_DATA, vec![1; 64]),
                    ],
                )
                .build();
            let r = inspect(&b.bytes).unwrap();
            assert_eq!(r.table_end, b.table_end as u64);
            assert_eq!(r.streams[0].format.as_ref().unwrap().sample_rate, 8000);
            assert_eq!(r.streams[0].data_bytes(), 64);
            assert!(
                r.warnings
                    .iter()
                    .any(|w| w.contains("wide chunk descriptors"))
            );
        }
    }

    #[test]
    fn chunk_index_table_is_read() {
        let mut b = B::new(Endian::Little)
            .flags(FLAG_CHUNK_INDICES)
            .stream(1, vec![(TAG_DATA, vec![0; 4])])
            .stream(2, vec![(TAG_DATA, vec![0; 4])]);
        b.indices = vec![5, 9];
        let r = inspect(&b.build().bytes).unwrap();
        assert_eq!(r.streams[0].chunk_index, Some(5));
        assert_eq!(r.streams[1].chunk_index, Some(9));
        assert!(r.format_human(5).contains("chunk_index=9"));
    }

    #[test]
    fn unknown_version_is_reported_not_guessed() {
        let mut b = B::new(Endian::Little).stream(1, vec![(TAG_DATA, vec![0; 4])]);
        b.version = 0x77;
        let r = inspect(&b.build().bytes).unwrap();
        assert!(!r.version_known);
        assert!(!r.tables_parsed);
        assert!(r.streams.is_empty());
        assert_eq!(r.version, 0x77);
        assert!(r.warnings[0].contains("unrecognised AWC version 119"));
        assert!(r.format_human(5).contains("UNRECOGNISED"));
        assert!(r.to_json(5).contains("\"version_known\": false"));
    }

    #[test]
    fn unknown_flag_bits_are_reported() {
        let b = B::new(Endian::Little)
            .flags(0x8001)
            .stream(1, vec![(TAG_DATA, vec![0; 4])])
            .build();
        let r = inspect(&b.bytes).unwrap();
        assert_eq!(r.unknown_flag_bits, 0x8001);
        assert!(r.warnings.iter().any(|w| w.contains("0x8001")));
        assert!(r.to_json(5).contains("\"unknown_bits\": 32769"));
    }

    #[test]
    fn truncation_at_every_length_never_panics_and_errors_before_tables_end() {
        for e in [Endian::Little, Endian::Big] {
            let b = B::new(e)
                .flags(FLAG_CHUNK_INDICES)
                .stream(
                    1,
                    vec![
                        (TAG_FORMAT, fmt_chunk(e, 10, 100, 0)),
                        (TAG_DATA, vec![0xAA; 32]),
                    ],
                )
                .stream(
                    2,
                    vec![(TAG_STREAM_FORMAT, sfmt_chunk(e, 1, 1, &[(1, 1, 1, 0)]))],
                )
                .build();
            for len in 0..=b.bytes.len() {
                let res = inspect(&b.bytes[..len]);
                if len < b.table_end {
                    assert!(res.is_err(), "len {len} should fail");
                } else if let Ok(r) = res {
                    assert!(r.bytes_read <= len as u64);
                }
            }
            assert!(inspect(&b.bytes).unwrap().warnings.is_empty());
        }
    }

    #[test]
    fn truncation_errors_are_structured() {
        let b = simple(Endian::Little, 0);
        assert!(matches!(
            inspect(&b.bytes[..2]).unwrap_err(),
            AwcError::TruncatedHeader { .. } | AwcError::InvalidMagic { .. }
        ));
        assert!(matches!(
            inspect(&b.bytes[..10]).unwrap_err(),
            AwcError::TruncatedHeader {
                actual: 10,
                expected: 16
            }
        ));
        assert!(matches!(
            inspect(&b.bytes[..18]).unwrap_err(),
            AwcError::TruncatedTable { .. }
        ));
        assert!(inspect(&[]).is_err());
    }

    #[test]
    fn absurd_counts_error_cleanly() {
        let mut b = simple(Endian::Little, 0).bytes;
        b[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            inspect(&b).unwrap_err(),
            AwcError::TooManyStreams { .. }
        ));
        // Within cap but far larger than the file.
        b[8..12].copy_from_slice(&60_000u32.to_le_bytes());
        assert!(matches!(
            inspect(&b).unwrap_err(),
            AwcError::TruncatedTable {
                table: "stream id table",
                ..
            }
        ));
        // Max chunk counts in the id table exceed the file.
        let mut b = simple(Endian::Little, 0).bytes;
        b.truncate(40);
        b[16..20].copy_from_slice(&(0x1234u32 | (7 << 29)).to_le_bytes());
        assert!(matches!(
            inspect(&b).unwrap_err(),
            AwcError::TruncatedTable {
                table: "chunk descriptor table",
                ..
            }
        ));
    }

    #[test]
    fn absurd_chunk_offsets_warn_without_reading() {
        let mut b = simple(Endian::Little, 0).bytes;
        let v: u64 = u64::from(TAG_FORMAT) | (0x0FFF_FFFFu64 << 8) | (0x0FFF_FFFFu64 << 36);
        b[20..28].copy_from_slice(&v.to_le_bytes());
        let r = inspect(&b).unwrap();
        assert!(r.streams[0].format.is_none());
        assert!(r.warnings.iter().any(|w| w.contains("exceeds file size")));
    }

    #[test]
    fn format_chunk_overlapping_data_is_not_read() {
        let e = Endian::Little;
        let mut b = B::new(e)
            .stream(
                1,
                vec![(TAG_FORMAT, vec![0; 20]), (TAG_DATA, vec![0xEE; 64])],
            )
            .build();
        // Point the format chunk at the data chunk offset.
        let data_off = b.payload[0].0;
        let v = u64::from(TAG_FORMAT) | (20u64 << 8) | (data_off << 36);
        b.bytes[20..28].copy_from_slice(&v.to_le_bytes());
        let mut g = Guard {
            inner: Cursor::new(b.bytes.clone()),
            forbidden: b.payload.clone(),
            total: 0,
        };
        let r = inspect_awc_reader(&mut g, b.bytes.len() as u64, "x.awc").unwrap();
        assert!(r.streams[0].format.is_none());
        assert!(r.warnings.iter().any(|w| w.contains("overlaps audio data")));
    }

    #[test]
    fn zero_streams_is_valid_with_warning() {
        let b = B::new(Endian::Little).build();
        let r = inspect(&b.bytes).unwrap();
        assert_eq!(r.stream_count, 0);
        assert!(r.streams.is_empty());
        assert!(r.warnings.iter().any(|w| w.contains("zero streams")));
        assert!(r.to_json(5).contains("\"streams\": []"));
        assert!(r.format_human(5).contains("zero streams"));
    }

    #[test]
    fn duplicate_stream_ids_warn() {
        let b = B::new(Endian::Little)
            .stream(5, vec![(TAG_DATA, vec![0; 4])])
            .stream(5, vec![(TAG_DATA, vec![0; 4])])
            .build();
        let r = inspect(&b.bytes).unwrap();
        assert_eq!(r.streams.len(), 2);
        assert!(
            r.warnings
                .iter()
                .any(|w| w.contains("duplicate stream id 0x00000005"))
        );
    }

    #[test]
    fn payload_is_never_read_and_read_bound_holds() {
        for e in [Endian::Little, Endian::Big] {
            let mut bld = B::new(e);
            for i in 0..50u32 {
                bld = bld.stream(
                    i,
                    vec![
                        (TAG_FORMAT, fmt_chunk(e, 1000, 16_000, 4)),
                        (TAG_DATA, vec![0xEE; 10_000]),
                    ],
                );
            }
            bld = bld.stream(
                99,
                vec![
                    (TAG_STREAM_FORMAT, sfmt_chunk(e, 1, 1, &[(1, 1, 1, 0)])),
                    (TAG_DATA, vec![0xEE; 10_000]),
                ],
            );
            let b = bld.build();
            let mut g = Guard {
                inner: Cursor::new(b.bytes.clone()),
                forbidden: b.payload.clone(),
                total: 0,
            };
            let r = inspect_awc_reader(&mut g, b.bytes.len() as u64, "x.awc").unwrap();
            assert_eq!(r.streams.len(), 51);
            assert_eq!(g.total, r.bytes_read);
            let expected = 16 + 51 * 4 + 102 * 8 + 50 * 20 + (12 + 16);
            assert_eq!(r.bytes_read, expected as u64);
            assert!(r.bytes_read < MAX_READ_BYTES);
            assert!(r.bytes_read < (b.bytes.len() / 10) as u64);
        }
    }

    #[test]
    fn worst_case_bound_is_below_limit() {
        let tables = AWC_HEADER_SIZE + MAX_STREAMS * (2 + 4 + 7 * 16);
        let detail = MAX_DETAIL_STREAMS as u64 * (FORMAT_CHUNK_SIZE + STREAM_FORMAT_MAX_READ);
        assert!(tables + detail <= MAX_READ_BYTES);
    }

    #[test]
    fn read_budget_is_enforced() {
        let b = simple(Endian::Little, 0);
        let mut c = Cursor::new(b.bytes.clone());
        let err = inspect_awc_reader_with_limit(&mut c, b.bytes.len() as u64, "x", 20).unwrap_err();
        assert!(matches!(err, AwcError::ReadBudgetExceeded { limit: 20 }));
    }

    #[test]
    fn bad_magic_and_encrypted_looking_header() {
        let mut plain = vec![0u8; 64];
        plain[..4].copy_from_slice(b"RPF9");
        match inspect(&plain).unwrap_err() {
            AwcError::InvalidMagic {
                looks_encrypted, ..
            } => assert!(!looks_encrypted),
            other => panic!("{other:?}"),
        }
        let noisy: Vec<u8> = (0..64u32).map(|i| (i * 37 + 11) as u8).collect();
        let err = inspect(&noisy).unwrap_err();
        assert!(matches!(
            err,
            AwcError::InvalidMagic {
                looks_encrypted: true,
                ..
            }
        ));
        assert!(err.to_string().contains("look encrypted"));
    }

    #[test]
    fn json_is_deterministic_and_metadata_only() {
        let b = B::new(Endian::Little)
            .stream(
                1,
                vec![
                    (TAG_FORMAT, fmt_chunk(Endian::Little, 100, 50, 0)),
                    (TAG_DATA, vec![0xEE; 128]),
                ],
            )
            .stream(2, vec![(TAG_DATA, vec![0xDD; 128])])
            .build();
        let a = inspect(&b.bytes).unwrap().to_json(10);
        let c = inspect(&b.bytes).unwrap().to_json(10);
        assert_eq!(a, c);
        assert!(a.starts_with("{\n  \"abi_version\": 1,\n  \"file_name\": \"t.awc\","));
        assert!(!a.contains("EE") && !a.contains("DD"));
        assert!(a.contains(
            "\"payload_bytes_by_codec\": {\"PCM16-LE\": 128, \"no format information\": 128}"
        ));
        assert!(a.contains("\"duration_ms\": 2000"));
        // Stream listing limit.
        let limited = inspect(&b.bytes).unwrap().to_json(1);
        assert!(limited.contains("\"streams_listed\": 1"));
        assert!(!limited.contains("\"id\": 2,"));
        let human = inspect(&b.bytes).unwrap().format_human(1);
        assert!(human.contains("showing 1 of 2"));
    }

    #[test]
    fn warnings_are_capped() {
        let mut bld = B::new(Endian::Little);
        for i in 0..200u32 {
            bld = bld.stream(i, vec![(TAG_FORMAT, vec![0; 4])]);
        }
        let r = inspect(&bld.build().bytes).unwrap();
        assert_eq!(r.warnings.len(), MAX_WARNINGS);
        assert_eq!(r.warnings_suppressed, 200 - MAX_WARNINGS as u64);
        assert!(r.format_human(1).contains("further warnings suppressed"));
    }

    #[test]
    fn file_and_dir_inspection_use_relative_names() {
        let dir = temp_dir("files");
        let sub = dir.join("sfx");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join("b.AWC"), simple(Endian::Little, 0).bytes).unwrap();
        fs::write(dir.join("a.awc"), simple(Endian::Big, 4).bytes).unwrap();
        fs::write(dir.join("bad.awc"), b"nope nope nope nope").unwrap();
        fs::write(dir.join("skip.txt"), b"x").unwrap();

        let r = inspect_awc_file(&dir.join("a.awc")).unwrap();
        assert_eq!(r.file_name, "a.awc");
        assert!(
            !r.to_json(5)
                .contains(&dir.to_string_lossy().replace('\\', "\\\\"))
        );

        let res = inspect_awc_dir(&dir).unwrap();
        let names: Vec<&str> = res.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(names, vec!["a.awc", "bad.awc", "sfx/b.AWC"]);
        assert!(res[1].1.is_err());
        let j = dir_to_json(&res, 5);
        assert!(j.contains("\"file_count\": 3"));
        assert!(j.contains("\"error_count\": 1"));
        assert_eq!(j, dir_to_json(&res, 5));
        let h = dir_format_human(&res);
        assert!(h.contains("AWC banks found: 3"));
        assert!(h.contains("bad.awc: ERROR"));
        assert!(inspect_awc_file(&dir.join("missing.awc")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_containers_fail_without_panics_across_table_boundaries() {
        for e in [Endian::Little, Endian::Big] {
            // Empty & partial headers (0..16 bytes).
            let full = B::new(e)
                .flags(FLAG_CHUNK_INDICES | FLAG_WIDE_DESCRIPTORS)
                .stream(
                    0x42,
                    vec![
                        (TAG_FORMAT, fmt_chunk(e, 1000, 48_000, 0)),
                        (
                            TAG_STREAM_FORMAT,
                            sfmt_chunk(e, 4, 1024, &[(1, 500, 24_000, 4)]),
                        ),
                        (TAG_DATA, vec![0xCC; 32]),
                    ],
                )
                .build();

            for len in 0..AWC_HEADER_SIZE as usize {
                let err = inspect(&full.bytes[..len]).unwrap_err();
                assert!(
                    matches!(err, AwcError::TruncatedHeader { .. }),
                    "expected TruncatedHeader for len={len}, got {err:?}"
                );
            }

            // Truncated chunk-index table, stream-id table, and wide descriptor table.
            assert!(matches!(
                inspect(&full.bytes[..17]).unwrap_err(),
                AwcError::TruncatedTable {
                    table: "chunk index table",
                    ..
                }
            ));
            assert!(matches!(
                inspect(&full.bytes[..20]).unwrap_err(),
                AwcError::TruncatedTable {
                    table: "stream id table",
                    ..
                }
            ));
            assert!(matches!(
                inspect(&full.bytes[..full.table_end - 1]).unwrap_err(),
                AwcError::TruncatedTable {
                    table: "chunk descriptor table",
                    ..
                }
            ));

            // Truncated format & stream-format chunk payloads degrade to warnings, never panics.
            let short_chunks = B::new(e)
                .stream(
                    0x99,
                    vec![
                        (TAG_FORMAT, vec![0; 10]),
                        (TAG_STREAM_FORMAT, vec![0; 8]),
                    ],
                )
                .build();
            let r = inspect(&short_chunks.bytes).unwrap();
            assert!(r.streams[0].format.is_none());
            assert!(r.streams[0].stream_format.is_none());
            assert!(r.warnings.iter().any(|w| w.contains("format chunk is 10 bytes")));
            assert!(r
                .warnings
                .iter()
                .any(|w| w.contains("stream-format chunk is only 8 bytes")));
        }
    }

    #[test]
    fn overflowing_stream_and_chunk_counts_rejected_without_oom() {
        // Stream count above MAX_STREAMS rejected before any table allocation.
        let mut hdr = simple(Endian::Little, 0).bytes;
        hdr[8..12].copy_from_slice(&((MAX_STREAMS as u32) + 1).to_le_bytes());
        assert!(matches!(
            inspect(&hdr).unwrap_err(),
            AwcError::TooManyStreams {
                count,
                max: MAX_STREAMS
            } if count == MAX_STREAMS + 1
        ));

        // Direct checked table arithmetic catches u64 overflows and chunk cap violations.
        assert!(matches!(
            checked_stream_table_layout(u64::MAX, true),
            Err(AwcError::TooManyStreams { .. })
        ));
        assert!(matches!(
            checked_desc_table_layout(AWC_HEADER_SIZE, MAX_TOTAL_CHUNKS + 1, false),
            Err(AwcError::TooManyChunks {
                count,
                max: MAX_TOTAL_CHUNKS
            }) if count == MAX_TOTAL_CHUNKS + 1
        ));
        assert!(matches!(
            checked_desc_table_layout(u64::MAX - 4, 1, false),
            Err(AwcError::SizeOverflow)
        ));
        assert!(matches!(
            checked_desc_table_layout(u64::MAX - 8, 1, true),
            Err(AwcError::SizeOverflow)
        ));

        // Huge channel count (u32::MAX) in stream-format chunk warns and does not allocate.
        let mut bad_sfmt = Vec::new();
        bad_sfmt.extend_from_slice(&1u32.to_le_bytes());
        bad_sfmt.extend_from_slice(&512u32.to_le_bytes());
        bad_sfmt.extend_from_slice(&u32::MAX.to_le_bytes());
        let b = B::new(Endian::Little)
            .stream(1, vec![(TAG_STREAM_FORMAT, bad_sfmt)])
            .build();
        let r = inspect(&b.bytes).unwrap();
        assert!(r.streams[0].stream_format.is_none());
        assert!(r
            .warnings
            .iter()
            .any(|w| w.contains("declares 4294967295 channels")));

        // Corrupt header data_offset beyond file_size emits a warning cleanly.
        let mut bad_off = simple(Endian::Little, 0).bytes;
        bad_off[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        let r = inspect(&bad_off).unwrap();
        assert!(r.warnings.iter().any(|w| w.contains("exceeds file size")));
    }

    #[test]
    fn wide_descriptor_u64_overflow_and_bounds_guarded() {
        for e in [Endian::Little, Endian::Big] {
            let mut b = B::new(e)
                .flags(FLAG_WIDE_DESCRIPTORS)
                .stream(
                    0x10,
                    vec![
                        (TAG_FORMAT, fmt_chunk(e, 100, 16_000, 0)),
                        (TAG_DATA, vec![0xAA; 32]),
                    ],
                )
                .build();
            // Overwrite first wide descriptor (at byte 20) with offset = u64::MAX - 4, size = 20.
            let mut desc = Vec::new();
            desc.extend_from_slice(&put32(e, u32::from(TAG_FORMAT)));
            desc.extend_from_slice(&put32(e, 20));
            desc.extend_from_slice(&put64(e, u64::MAX - 4));
            b.bytes[20..36].copy_from_slice(&desc);

            let r = inspect(&b.bytes).unwrap();
            assert!(r.streams[0].format.is_none());
            assert!(r
                .warnings
                .iter()
                .any(|w| w.contains("overflows u64 bounds")));
            assert!(r
                .warnings
                .iter()
                .any(|w| w.contains("out of bounds or overlaps audio data")));
        }

        // Empty intervals never overlap, and u64::MAX-adjacent intervals do not overflow.
        assert!(!overlaps(100, 0, 50, 100));
        assert!(!overlaps(50, 100, 100, 0));
        assert!(overlaps(u64::MAX - 10, 20, u64::MAX - 5, 10));
        assert!(!overlaps(u64::MAX - 10, 5, u64::MAX - 5, 10));
    }

    #[test]
    fn zero_sample_rate_guard_prevents_zero_division() {
        for e in [Endian::Little, Endian::Big] {
            let b = B::new(e)
                .stream(
                    1,
                    vec![
                        (TAG_FORMAT, fmt_chunk(e, 48_000, 0, 0)),
                        (TAG_DATA, vec![0x11; 64]),
                    ],
                )
                .stream(
                    2,
                    vec![
                        (
                            TAG_STREAM_FORMAT,
                            sfmt_chunk(e, 2, 1024, &[(10, 48_000, 0, 4), (11, 48_000, 48_000, 4)]),
                        ),
                        (TAG_DATA, vec![0x22; 64]),
                    ],
                )
                .build();
            let r = inspect(&b.bytes).unwrap();
            let fmt = r.streams[0].format.as_ref().unwrap();
            assert!(!fmt.has_valid_sample_rate());
            assert_eq!(fmt.duration_ms(), None);

            let sf = r.streams[1].stream_format.as_ref().unwrap();
            assert!(!sf.channels[0].has_valid_sample_rate());
            assert_eq!(sf.channels[0].duration_ms(), None);
            assert!(sf.channels[1].has_valid_sample_rate());
            assert_eq!(sf.channels[1].duration_ms(), Some(1000));

            assert!(r
                .warnings
                .iter()
                .any(|w| w.contains("format chunk declares invalid sample_rate 0 Hz")));
            assert!(r
                .warnings
                .iter()
                .any(|w| w.contains("channel 0") && w.contains("invalid sample_rate 0 Hz")));

            let json = r.to_json(10);
            assert!(json.contains("\"duration_ms\": null"));
            assert!(json.contains("\"duration_ms\": 1000"));
            let human = r.format_human(10);
            assert!(human.contains("0 Hz, 48000 samples, codec"));
        }
    }

    #[test]
    fn zero_channel_and_zero_block_size_guards() {
        for e in [Endian::Little, Endian::Big] {
            // channel_count == 0 must be warned and ignored (zero-division guard).
            let b_zero_ch = B::new(e)
                .stream(
                    1,
                    vec![
                        (TAG_STREAM_FORMAT, sfmt_chunk(e, 4, 2048, &[])),
                        (TAG_DATA, vec![0; 32]),
                    ],
                )
                .build();
            let r = inspect(&b_zero_ch.bytes).unwrap();
            assert!(r.streams[0].stream_format.is_none());
            assert!(r
                .warnings
                .iter()
                .any(|w| w.contains("declares 0 channels")));

            // block_count > 0 with block_size == 0 warns cleanly without panicking.
            let b_zero_bs = B::new(e)
                .stream(
                    2,
                    vec![(
                        TAG_STREAM_FORMAT,
                        sfmt_chunk(e, 4, 0, &[(1, 100, 16_000, 0), (2, 100, 16_000, 0)]),
                    )],
                )
                .build();
            let r2 = inspect(&b_zero_bs.bytes).unwrap();
            let sf = r2.streams[0].stream_format.as_ref().unwrap();
            assert_eq!(sf.bytes_per_channel_block(), Some(0));
            assert_eq!(sf.total_block_bytes(), Some(0));
            assert!(r2.warnings.iter().any(|w| w.contains("block_size 0")));
        }

        // Direct zero-division guard on StreamFormatInfo helpers.
        let empty = StreamFormatInfo {
            block_count: 10,
            block_size: 2048,
            channel_count: 0,
            channels: Vec::new(),
        };
        assert_eq!(empty.bytes_per_channel_block(), None);
        assert_eq!(empty.total_block_bytes(), Some(20_480));

        let stereo = StreamFormatInfo {
            block_count: 10,
            block_size: 2048,
            channel_count: 2,
            channels: Vec::new(),
        };
        assert_eq!(stereo.bytes_per_channel_block(), Some(1024));
        assert_eq!(stereo.total_block_bytes(), Some(20_480));
    }

    #[test]
    fn cross_stream_data_overlap_is_never_read() {
        let e = Endian::Little;
        let mut b = B::new(e)
            .stream(0x10, vec![(TAG_FORMAT, vec![0; 20])])
            .stream(0x20, vec![(TAG_DATA, vec![0xEE; 64])])
            .build();
        // Point stream 0x10's format chunk directly into stream 0x20's audio payload.
        let data_off = b.payload[0].0;
        let desc_off = 16 + 2 * 4;
        let v = u64::from(TAG_FORMAT) | (20u64 << 8) | (data_off << 36);
        b.bytes[desc_off..desc_off + 8].copy_from_slice(&v.to_le_bytes());

        let mut g = Guard {
            inner: Cursor::new(b.bytes.clone()),
            forbidden: b.payload.clone(),
            total: 0,
        };
        let r = inspect_awc_reader(&mut g, b.bytes.len() as u64, "cross.awc").unwrap();
        assert!(r.streams[0].format.is_none());
        assert!(r.warnings.iter().any(|w| w.contains("overlaps audio data")));
    }

    #[test]
    fn deterministic_canonical_stream_enumeration() {
        let e = Endian::Little;
        // Unsorted stream IDs plus duplicate IDs must enumerate canonically by ascending ID,
        // preserving original table order for duplicate IDs.
        let mut b = B::new(e)
            .flags(FLAG_CHUNK_INDICES)
            .stream(
                0x300,
                vec![
                    (TAG_FORMAT, fmt_chunk(e, 300, 16_000, 0)),
                    (TAG_DATA, vec![0xAA; 16]),
                ],
            )
            .stream(
                0x100,
                vec![
                    (TAG_FORMAT, fmt_chunk(e, 100, 16_000, 4)),
                    (TAG_DATA, vec![0xBB; 32]),
                ],
            )
            .stream(
                0x200,
                vec![
                    (TAG_FORMAT, fmt_chunk(e, 201, 24_000, 0)),
                    (TAG_DATA, vec![0xCC; 24]),
                ],
            )
            .stream(
                0x200,
                vec![
                    (TAG_FORMAT, fmt_chunk(e, 202, 24_000, 4)),
                    (TAG_DATA, vec![0xDD; 48]),
                ],
            );
        b.indices = vec![30, 10, 21, 22];
        let built = b.build();

        let r1 = inspect(&built.bytes).unwrap();
        let r2 = inspect(&built.bytes).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1.to_json(10), r2.to_json(10));
        assert_eq!(r1.format_human(10), r2.format_human(10));

        let ordered_ids: Vec<(u32, Option<u16>, u32)> = r1
            .streams
            .iter()
            .map(|s| (s.id, s.chunk_index, s.format.as_ref().unwrap().samples))
            .collect();
        assert_eq!(
            ordered_ids,
            vec![
                (0x100, Some(10), 100),
                (0x200, Some(21), 201),
                (0x200, Some(22), 202),
                (0x300, Some(30), 300),
            ]
        );
    }

    #[test]
    fn dir_to_json_matches_exact_indented_single_report_json() {
        let e = Endian::Little;
        let bank_ok = B::new(e)
            .flags(FLAG_CHUNK_INDICES | FLAG_MULTI_CHANNEL)
            .stream(
                10,
                vec![
                    (TAG_FORMAT, fmt_chunk(e, 48_000, 48_000, 0)),
                    (0x01, vec![0; 4]),
                    (TAG_DATA, vec![0xAA; 64]),
                ],
            )
            .stream(
                20,
                vec![
                    (
                        TAG_STREAM_FORMAT,
                        sfmt_chunk(e, 2, 512, &[(1, 1000, 24_000, 4), (2, 1000, 24_000, 9)]),
                    ),
                    (TAG_DATA, vec![0xBB; 32]),
                ],
            )
            .build();
        let report_ok = inspect(&bank_ok.bytes).unwrap();
        let expected_indented: String = report_ok
            .to_json(10)
            .trim_end()
            .lines()
            .map(|l| format!("    {l}"))
            .collect::<Vec<_>>()
            .join("\n");

        let results: Vec<DirResult> = vec![
            ("ok.awc".to_string(), Ok(report_ok.clone())),
            (
                "bad\"name.awc".to_string(),
                Err(AwcError::TruncatedHeader {
                    actual: 2,
                    expected: 16,
                }),
            ),
        ];
        let dir_json = dir_to_json(&results, 10);
        let expected_dir_json = format!(
            "{{\n  \"abi_version\": 1,\n  \"file_count\": 2,\n  \"error_count\": 1,\n  \"files\": [\n{expected_indented},\n    {{\"file_name\": \"bad\\\"name.awc\", \"error\": \"truncated AWC header: got 2 bytes, need at least 16 bytes\"}}\n  ]\n}}\n"
        );
        assert_eq!(dir_json, expected_dir_json);

        // Verify format_line matches dir_format_human line verbatim.
        let human = dir_format_human(&results);
        assert!(human.contains(&format!("  {}\n", report_ok.format_line())));
        // Unknown chunk tag alignment matches width 18 ("unknown(0x01)     ").
        let single_human = report_ok.format_human(10);
        assert!(single_human.contains("      unknown(0x01)      tag=0x01"));
    }

    #[test]
    fn contiguous_tables_avoid_redundant_seeks_and_preserve_duplicate_warning_order() {
        struct SeekCountingGuard {
            inner: Guard,
            seeks: usize,
        }
        impl Read for SeekCountingGuard {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.inner.read(buf)
            }
        }
        impl Seek for SeekCountingGuard {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                self.seeks += 1;
                self.inner.seek(pos)
            }
        }

        let e = Endian::Little;
        let built = B::new(e)
            .flags(FLAG_CHUNK_INDICES)
            .stream(9, vec![(TAG_FORMAT, fmt_chunk(e, 100, 16_000, 0)), (TAG_DATA, vec![0xAA; 16])])
            .stream(3, vec![(TAG_DATA, vec![0xBB; 16])])
            .stream(9, vec![(TAG_DATA, vec![0xCC; 16])])
            .stream(1, vec![(TAG_DATA, vec![0xDD; 16])])
            .stream(3, vec![(TAG_DATA, vec![0xEE; 16])])
            .stream(3, vec![(TAG_DATA, vec![0xFF; 16])])
            .build();

        let mut reader = SeekCountingGuard {
            inner: Guard {
                inner: Cursor::new(built.bytes.clone()),
                forbidden: built.payload.clone(),
                total: 0,
            },
            seeks: 0,
        };
        let report = inspect_awc_reader(&mut reader, built.bytes.len() as u64, "dup.awc").unwrap();
        // Header + index table + id table + desc table + first stream's format chunk at table_end
        // are all contiguous: only the initial seek(0) is needed!
        assert_eq!(reader.seeks, 1);
        assert_eq!(reader.inner.total, report.bytes_read);

        // Duplicate warnings must appear in deterministic ascending stream-ID order.
        let dup_warnings: Vec<&str> = report
            .warnings
            .iter()
            .filter(|w| w.starts_with("duplicate stream id"))
            .map(String::as_str)
            .collect();
        assert_eq!(
            dup_warnings,
            vec![
                "duplicate stream id 0x00000003 appears 3 times",
                "duplicate stream id 0x00000009 appears 2 times",
            ]
        );
    }

    #[test]
    fn collect_merged_data_ranges_merges_overlapping_and_touching_in_place() {
        let make_stream = |chunks: Vec<(u8, u64, u64)>| StreamInfo {
            id: 1,
            chunk_index: None,
            chunks: chunks
                .into_iter()
                .map(|(tag, offset, size)| ChunkInfo { tag, offset, size })
                .collect(),
            format: None,
            stream_format: None,
        };

        assert!(collect_merged_data_ranges(&[]).is_empty());

        let streams = vec![
            make_stream(vec![
                (TAG_DATA, 100, 50), // 100..150
                (TAG_DATA, 200, 0),  // zero-length ignored
                (TAG_FORMAT, 10, 20), // non-data ignored
            ]),
            make_stream(vec![
                (TAG_DATA, 150, 20), // touching -> 100..170
                (TAG_DATA, 120, 10), // nested -> 100..170
                (TAG_DATA, 300, 40), // disjoint -> 300..340
                (TAG_DATA, 330, 30), // overlapping -> 300..360
                (TAG_DATA, 50, 20),  // unsorted earlier -> 50..70
            ]),
        ];
        assert_eq!(
            collect_merged_data_ranges(&streams),
            vec![(50, 70), (100, 170), (300, 360)]
        );
    }
}

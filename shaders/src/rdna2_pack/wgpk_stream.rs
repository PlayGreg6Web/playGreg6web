//! Auto-WGPK-v2 selection policy and zero-OOM streaming WGPK v1/v2 archive writer.

use std::io::{Read, Seek, SeekFrom, Write};

use crate::convert::ShaderStage;
use crate::pack::{
    PACK_ENTRY_BYTES, PACK_HEADER_BYTES, PACK_VERSION_V1, PackEntry, PackError, PackVersion,
    ResolvedPackLayout, TocEntry, checked_table_data_start_for_version, encode_pack_toc,
    pack_entry_bytes, resolve_pack_layout,
};

use super::types::Rdna2PackError;

/// Default 4 GiB WGPK v1 byte ceiling (`u32::MAX`) above which `PackVersion::Auto` upgrades to v2.
pub const DEFAULT_AUTO_V2_THRESHOLD_BYTES: u64 = u32::MAX as u64;

/// Recommended safety margin below 4 GiB (64 MiB) for proactive auto-WGPK-v2 selection when
/// packing multi-GB shader archives.
pub const DEFAULT_AUTO_V2_SAFETY_MARGIN_BYTES: u64 = 64 * 1024 * 1024;

/// Fixed streaming I/O buffer size (256 KiB) used when flushing spilled WGSL payloads to disk
/// so peak RAM stays O(1) while minimizing read/write syscalls even on 4+ GiB packs.
pub(super) const STREAMING_COPY_BUF_BYTES: usize = 256 * 1024;

/// Fixed zero-fill buffer size (16 KiB) used to reserve the header + TOC region up front.
const STREAMING_ZERO_RESERVE_BYTES: usize = 16 * 1024;

/// Zero-allocation incremental UTF-8 validator for streamed WGSL payloads across arbitrary chunk
/// boundaries (handles multi-byte code points split between `read_exact` chunks).
struct StreamingUtf8Validator {
    carry: [u8; 4],
    carry_len: usize,
}

impl StreamingUtf8Validator {
    const fn new() -> Self {
        Self {
            carry: [0u8; 4],
            carry_len: 0,
        }
    }

    fn push(&mut self, mut chunk: &[u8]) -> Result<(), String> {
        if chunk.is_empty() {
            return Ok(());
        }
        if self.carry_len > 0 {
            let needed = (4 - self.carry_len).min(chunk.len());
            self.carry[self.carry_len..self.carry_len + needed].copy_from_slice(&chunk[..needed]);
            let combined_len = self.carry_len + needed;
            match std::str::from_utf8(&self.carry[..combined_len]) {
                Ok(_) => {
                    self.carry_len = 0;
                    chunk = &chunk[needed..];
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if let Some(consumed_from_chunk) =
                        (valid > 0).then(|| valid.checked_sub(self.carry_len)).flatten()
                    {
                        self.carry_len = 0;
                        chunk = &chunk[consumed_from_chunk..];
                    } else if err.error_len().is_some() {
                        return Err(err.to_string());
                    } else {
                        self.carry_len = combined_len;
                        return Ok(());
                    }
                }
            }
        }

        match std::str::from_utf8(chunk) {
            Ok(_) => Ok(()),
            Err(err) => {
                if err.error_len().is_some() {
                    Err(err.to_string())
                } else {
                    let tail = &chunk[err.valid_up_to()..];
                    self.carry[..tail.len()].copy_from_slice(tail);
                    self.carry_len = tail.len();
                    Ok(())
                }
            }
        }
    }

    fn finish(self) -> Result<(), String> {
        if self.carry_len == 0 {
            Ok(())
        } else {
            Err(format!(
                "incomplete UTF-8 sequence at end of payload ({} trailing byte(s))",
                self.carry_len
            ))
        }
    }
}

/// Configurable threshold and margin controlling automatic WGPK v1 -> v2 upgrade when
/// `PackVersion::Auto` is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoVersionPolicy {
    /// Maximum total WGPK v1 archive size (header + TOC + payloads) before upgrading to WGPK v2.
    /// Clamped to `u32::MAX` (`4_294_967_295` bytes).
    pub v2_threshold_bytes: u64,
    /// Safety margin subtracted from `v2_threshold_bytes` so packs approaching 4 GiB upgrade to
    /// WGPK v2 proactively.
    pub v2_margin_bytes: u64,
}

impl Default for AutoVersionPolicy {
    fn default() -> Self {
        Self {
            v2_threshold_bytes: DEFAULT_AUTO_V2_THRESHOLD_BYTES,
            v2_margin_bytes: 0,
        }
    }
}

impl AutoVersionPolicy {
    /// Policy with an explicit threshold (useful for custom pack ceilings and synthetic tests).
    pub const fn with_threshold(v2_threshold_bytes: u64) -> Self {
        Self {
            v2_threshold_bytes,
            v2_margin_bytes: 0,
        }
    }

    /// Production 4 GiB policy with a safety margin (e.g. `DEFAULT_AUTO_V2_SAFETY_MARGIN_BYTES`).
    pub const fn with_safety_margin(v2_margin_bytes: u64) -> Self {
        Self {
            v2_threshold_bytes: DEFAULT_AUTO_V2_THRESHOLD_BYTES,
            v2_margin_bytes,
        }
    }

    /// Effective byte ceiling for selecting WGPK v1 under `PackVersion::Auto`.
    pub const fn effective_v1_limit(self) -> u64 {
        let clamped = if self.v2_threshold_bytes > DEFAULT_AUTO_V2_THRESHOLD_BYTES {
            DEFAULT_AUTO_V2_THRESHOLD_BYTES
        } else {
            self.v2_threshold_bytes
        };
        clamped.saturating_sub(self.v2_margin_bytes)
    }
}

/// Resolve the WGPK container version (`1` or `2`) and exact header/TOC/total byte layout using
/// `policy` whenever `requested == PackVersion::Auto`.
///
/// * `PackVersion::Auto`: chooses v1 iff `v1_total <= policy.effective_v1_limit()` and
///   `entry_count <= u32::MAX`; otherwise upgrades automatically to WGPK v2 (24-byte TOC, 64-bit offsets).
/// * `PackVersion::V1`: enforces `u32::MAX` hard limit.
/// * `PackVersion::V2`: always uses WGPK v2.
pub fn resolve_auto_pack_layout(
    requested: PackVersion,
    entry_count: usize,
    total_payload_bytes: u64,
    policy: AutoVersionPolicy,
) -> Result<ResolvedPackLayout, PackError> {
    let count_u32 = u32::try_from(entry_count)
        .map_err(|_| PackError::Overflow("entry count exceeds u32::MAX".to_string()))?;
    let v1_table = u64::from(count_u32) * (PACK_ENTRY_BYTES as u64);
    let v1_data_start = (PACK_HEADER_BYTES as u64) + v1_table;
    let v1_total = v1_data_start.checked_add(total_payload_bytes);

    match requested {
        PackVersion::V1 => resolve_pack_layout(PackVersion::V1, entry_count, total_payload_bytes),
        PackVersion::V2 => resolve_pack_layout(PackVersion::V2, entry_count, total_payload_bytes),
        PackVersion::Auto => {
            let v1_limit = policy.effective_v1_limit();
            if let Some(total) = v1_total
                && total <= v1_limit
            {
                Ok(ResolvedPackLayout {
                    version: PACK_VERSION_V1,
                    entry_bytes: PACK_ENTRY_BYTES,
                    data_start: v1_data_start,
                    total_size: total,
                })
            } else {
                resolve_pack_layout(PackVersion::V2, entry_count, total_payload_bytes)
            }
        }
    }
}

/// Summary returned by [`StreamingWgpkWriter::finish`] and [`write_wgpk_entries_streaming`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingWriteSummary {
    pub version: u32,
    pub flags: u32,
    pub entry_count: usize,
    pub data_start: u64,
    pub total_bytes: u64,
    pub total_payload_bytes: u64,
    pub toc_entries: Vec<TocEntry>,
}

/// Zero-OOM streaming WGPK v1/v2 archive writer operating directly on any `Write + Seek` sink
/// (such as `BufWriter<File>` or `Cursor<Vec<u8>>`).
///
/// Reserves the exact 16-byte header + TOC region (`data_start` bytes) up front, streams each
/// WGSL entry payload sequentially to the sink without retaining payload bytes in RAM, enforces
/// strictly ascending canonical 64-bit hash order, and rewinds to offset `0` in [`Self::finish`]
/// to write the finalized WGPK v1 or v2 header and TOC.
pub struct StreamingWgpkWriter<W: Write + Seek> {
    writer: W,
    version: u32,
    flags: u32,
    expected_entries: usize,
    data_start: u64,
    current_offset: u64,
    total_payload_bytes: u64,
    prev_hash: Option<u64>,
    allow_unordered_payloads: bool,
    toc_entries: Vec<TocEntry>,
    /// Lazily allocated reusable streaming copy buffer (avoids re-zeroing 64 KiB on the stack
    /// per entry across 30,000+ shaders).
    copy_buf: Vec<u8>,
}

impl<W: Write + Seek> StreamingWgpkWriter<W> {
    /// Start a streaming WGPK write using a pre-resolved [`ResolvedPackLayout`].
    ///
    /// Writes a zeroed header+TOC reservation of `layout.data_start` bytes so payloads stream
    /// directly starting at `layout.data_start` without keeping payload bytes in memory.
    pub fn begin_with_layout(
        mut writer: W,
        flags: u32,
        layout: ResolvedPackLayout,
        expected_entries: usize,
    ) -> Result<Self, Rdna2PackError> {
        let expected_entry_bytes = pack_entry_bytes(layout.version)
            .ok_or(Rdna2PackError::Pack(PackError::UnsupportedVersion(
                layout.version,
            )))?;
        if layout.entry_bytes != expected_entry_bytes {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "layout entry_bytes mismatch for WGPK v{}: expected {expected_entry_bytes}, got {}",
                layout.version, layout.entry_bytes
            ))));
        }
        let data_start = checked_table_data_start_for_version(layout.version, expected_entries)
            .map_err(Rdna2PackError::Pack)?;
        if data_start != layout.data_start {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "layout data_start mismatch: expected {data_start}, got {}",
                layout.data_start
            ))));
        }
        if layout.total_size < layout.data_start {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "layout total_size {} is smaller than data_start {}",
                layout.total_size, layout.data_start
            ))));
        }
        if layout.version == PACK_VERSION_V1 && layout.total_size > u64::from(u32::MAX) {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "WGPK v1 layout total_size {} exceeds u32::MAX ({})",
                layout.total_size,
                u32::MAX
            ))));
        }

        // Reserve header + TOC bytes sequentially using a small fixed zero buffer.
        writer
            .seek(SeekFrom::Start(0))
            .map_err(|e| Rdna2PackError::Io(format!("failed to seek stream start: {}", e.kind())))?;
        let zero_chunk = [0u8; STREAMING_ZERO_RESERVE_BYTES];
        let mut remaining = data_start;
        while remaining > 0 {
            let n = remaining.min(zero_chunk.len() as u64) as usize;
            writer.write_all(&zero_chunk[..n]).map_err(|e| {
                Rdna2PackError::Io(format!("failed to reserve WGPK TOC space: {}", e.kind()))
            })?;
            remaining -= n as u64;
        }

        Ok(Self {
            writer,
            version: layout.version,
            flags,
            expected_entries,
            data_start,
            current_offset: data_start,
            total_payload_bytes: 0,
            prev_hash: None,
            allow_unordered_payloads: false,
            toc_entries: Vec::with_capacity(expected_entries),
            copy_buf: Vec::new(),
        })
    }

    /// Start a streaming WGPK write with automatic v1/v2 selection via [`resolve_auto_pack_layout`].
    pub fn begin_auto(
        writer: W,
        flags: u32,
        requested_version: PackVersion,
        policy: AutoVersionPolicy,
        expected_entries: usize,
        projected_payload_bytes: u64,
    ) -> Result<Self, Rdna2PackError> {
        let layout = resolve_auto_pack_layout(
            requested_version,
            expected_entries,
            projected_payload_bytes,
            policy,
        )
        .map_err(Rdna2PackError::Pack)?;
        Self::begin_with_layout(writer, flags, layout, expected_entries)
    }

    /// Allow streaming payload bytes in non-hash order (for example priority-contiguous layout
    /// starting at `data_start`). [`Self::finish`] still sorts the TOC in strictly ascending
    /// 64-bit hash order and rejects duplicate hashes before writing the header/TOC.
    pub fn with_unordered_payloads(mut self) -> Self {
        self.allow_unordered_payloads = true;
        self
    }

    /// Toggle whether payload bytes may be streamed in non-hash order before [`Self::finish`]
    /// canonicalizes the TOC by ascending 64-bit hash.
    pub fn set_allow_unordered_payloads(&mut self, allow: bool) {
        self.allow_unordered_payloads = allow;
    }

    pub const fn version(&self) -> u32 {
        self.version
    }

    pub fn entries_written(&self) -> usize {
        self.toc_entries.len()
    }

    pub const fn bytes_written(&self) -> u64 {
        self.current_offset
    }

    /// Stream one shader payload directly to the underlying sink.
    ///
    /// Enforces strictly ascending canonical `hash` order (unless unordered payload streaming was
    /// enabled via [`Self::with_unordered_payloads`]), valid UTF-8 payload, exact entry count
    /// bounds, and v1 `u32::MAX` / v2 `u64::MAX` offset checks.
    pub fn write_entry(
        &mut self,
        hash: u64,
        stage: ShaderStage,
        wgsl_bytes: &[u8],
    ) -> Result<TocEntry, Rdna2PackError> {
        let entry_index = self.toc_entries.len();
        if entry_index >= self.expected_entries {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "streaming writer exceeded reserved entry count ({})",
                self.expected_entries
            ))));
        }

        if !self.allow_unordered_payloads
            && let Some(previous_hash) = self.prev_hash
        {
            if hash == previous_hash {
                return Err(Rdna2PackError::Pack(PackError::DuplicateHash {
                    first_index: entry_index - 1,
                    second_index: entry_index,
                    hash,
                }));
            }
            if hash < previous_hash {
                return Err(Rdna2PackError::Pack(PackError::NonCanonicalOrder {
                    entry_index,
                    previous_hash,
                    hash,
                }));
            }
        }

        if let Err(err) = std::str::from_utf8(wgsl_bytes) {
            return Err(Rdna2PackError::Pack(PackError::InvalidUtf8 {
                entry_index,
                detail: err.to_string(),
            }));
        }

        let length = u32::try_from(wgsl_bytes.len()).map_err(|_| {
            Rdna2PackError::Pack(PackError::Overflow(format!(
                "entry {entry_index} payload length {} exceeds u32::MAX",
                wgsl_bytes.len()
            )))
        })?;
        let offset = self.current_offset;
        let next_offset = offset.checked_add(u64::from(length)).ok_or_else(|| {
            Rdna2PackError::Pack(PackError::Overflow(format!(
                "entry {entry_index} payload [{offset}..+{length}] overflows u64"
            )))
        })?;
        if self.version == PACK_VERSION_V1 && next_offset > u64::from(u32::MAX) {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "WGPK v1 entry {entry_index} payload [{offset}..+{length}] exceeds u32::MAX"
            ))));
        }

        let next_total_payload = self
            .total_payload_bytes
            .checked_add(u64::from(length))
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow(format!(
                    "entry {entry_index} total payload size overflows u64"
                )))
            })?;

        self.writer.write_all(wgsl_bytes).map_err(|e| {
            Rdna2PackError::Io(format!(
                "failed to stream WGSL payload for entry {entry_index}: {}",
                e.kind()
            ))
        })?;

        let toc = TocEntry {
            hash,
            stage,
            offset,
            length,
        };
        self.toc_entries.push(toc);
        self.prev_hash = Some(hash);
        self.current_offset = next_offset;
        self.total_payload_bytes = next_total_payload;
        Ok(toc)
    }

    /// Stream one shader payload from any [`Read`] source of exact byte length `length` using a
    /// fixed 256 KiB reusable copy buffer (never allocates a full-entry buffer for huge payloads)
    /// while validating UTF-8 incrementally across chunk boundaries.
    pub fn write_entry_from_reader<R: Read>(
        &mut self,
        hash: u64,
        stage: ShaderStage,
        length: u32,
        reader: R,
    ) -> Result<TocEntry, Rdna2PackError> {
        self.write_entry_from_reader_inner(hash, stage, length, reader, true)
    }

    /// Stream one shader payload from a [`Read`] source whose bytes are already known to be valid
    /// UTF-8 (for example a temporary spill file written directly from Rust `String`s), skipping
    /// redundant multi-GB incremental UTF-8 re-validation during archive finalization.
    pub fn write_entry_from_trusted_utf8_reader<R: Read>(
        &mut self,
        hash: u64,
        stage: ShaderStage,
        length: u32,
        reader: R,
    ) -> Result<TocEntry, Rdna2PackError> {
        self.write_entry_from_reader_inner(hash, stage, length, reader, false)
    }

    fn write_entry_from_reader_inner<R: Read>(
        &mut self,
        hash: u64,
        stage: ShaderStage,
        length: u32,
        mut reader: R,
        validate_utf8: bool,
    ) -> Result<TocEntry, Rdna2PackError> {
        let entry_index = self.toc_entries.len();
        if entry_index >= self.expected_entries {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "streaming writer exceeded reserved entry count ({})",
                self.expected_entries
            ))));
        }
        if !self.allow_unordered_payloads
            && let Some(previous_hash) = self.prev_hash
        {
            if hash == previous_hash {
                return Err(Rdna2PackError::Pack(PackError::DuplicateHash {
                    first_index: entry_index - 1,
                    second_index: entry_index,
                    hash,
                }));
            }
            if hash < previous_hash {
                return Err(Rdna2PackError::Pack(PackError::NonCanonicalOrder {
                    entry_index,
                    previous_hash,
                    hash,
                }));
            }
        }

        let offset = self.current_offset;
        let next_offset = offset.checked_add(u64::from(length)).ok_or_else(|| {
            Rdna2PackError::Pack(PackError::Overflow(format!(
                "entry {entry_index} payload [{offset}..+{length}] overflows u64"
            )))
        })?;
        if self.version == PACK_VERSION_V1 && next_offset > u64::from(u32::MAX) {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "WGPK v1 entry {entry_index} payload [{offset}..+{length}] exceeds u32::MAX"
            ))));
        }
        let next_total_payload = self
            .total_payload_bytes
            .checked_add(u64::from(length))
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow(format!(
                    "entry {entry_index} total payload size overflows u64"
                )))
            })?;

        if self.copy_buf.is_empty() {
            self.copy_buf.resize(STREAMING_COPY_BUF_BYTES, 0);
        }
        let mut utf8 = validate_utf8.then(StreamingUtf8Validator::new);
        let mut remaining = u64::from(length);
        while remaining > 0 {
            let chunk_len = remaining.min(self.copy_buf.len() as u64) as usize;
            reader
                .read_exact(&mut self.copy_buf[..chunk_len])
                .map_err(|e| {
                    Rdna2PackError::Io(format!(
                        "failed to read spilled payload for entry {entry_index}: {}",
                        e.kind()
                    ))
                })?;
            if let Some(ref mut validator) = utf8
                && let Err(detail) = validator.push(&self.copy_buf[..chunk_len])
            {
                return Err(Rdna2PackError::Pack(PackError::InvalidUtf8 {
                    entry_index,
                    detail,
                }));
            }
            self.writer
                .write_all(&self.copy_buf[..chunk_len])
                .map_err(|e| {
                    Rdna2PackError::Io(format!(
                        "failed to stream payload for entry {entry_index}: {}",
                        e.kind()
                    ))
                })?;
            remaining -= chunk_len as u64;
        }
        if let Some(validator) = utf8
            && let Err(detail) = validator.finish()
        {
            return Err(Rdna2PackError::Pack(PackError::InvalidUtf8 {
                entry_index,
                detail,
            }));
        }

        let toc = TocEntry {
            hash,
            stage,
            offset,
            length,
        };
        self.toc_entries.push(toc);
        self.prev_hash = Some(hash);
        self.current_offset = next_offset;
        self.total_payload_bytes = next_total_payload;
        Ok(toc)
    }

    /// Seek back to offset `0`, write the canonical WGPK v1 or v2 header + TOC, and flush.
    pub fn finish(mut self) -> Result<StreamingWriteSummary, Rdna2PackError> {
        if self.toc_entries.len() != self.expected_entries {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "streaming writer finished with {} entries, expected {}",
                self.toc_entries.len(),
                self.expected_entries
            ))));
        }
        if self.version == PACK_VERSION_V1 && self.current_offset > u64::from(u32::MAX) {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "WGPK v1 stream total size {} exceeds u32::MAX ({})",
                self.current_offset,
                u32::MAX
            ))));
        }
        let expected_offset = self
            .data_start
            .checked_add(self.total_payload_bytes)
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow(
                    "finalized WGPK stream size overflows u64".to_string(),
                ))
            })?;
        if self.current_offset != expected_offset {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "streaming writer offset invariant mismatch: expected {expected_offset}, got {}",
                self.current_offset
            ))));
        }

        if self.allow_unordered_payloads && self.toc_entries.len() > 1 {
            self.toc_entries.sort_unstable_by_key(|e| e.hash);
            for (idx, pair) in self.toc_entries.windows(2).enumerate() {
                if pair[0].hash == pair[1].hash {
                    return Err(Rdna2PackError::Pack(PackError::DuplicateHash {
                        first_index: idx,
                        second_index: idx + 1,
                        hash: pair[0].hash,
                    }));
                }
            }
        }

        let toc_bytes = encode_pack_toc(self.version, self.flags, &self.toc_entries)
            .map_err(Rdna2PackError::Pack)?;
        if toc_bytes.len() as u64 != self.data_start {
            return Err(Rdna2PackError::Pack(PackError::Overflow(format!(
                "encoded WGPK TOC length {} does not match reserved data_start {}",
                toc_bytes.len(),
                self.data_start
            ))));
        }

        self.writer.seek(SeekFrom::Start(0)).map_err(|e| {
            Rdna2PackError::Io(format!("failed to seek to WGPK header: {}", e.kind()))
        })?;
        self.writer.write_all(&toc_bytes).map_err(|e| {
            Rdna2PackError::Io(format!("failed to write WGPK header/TOC: {}", e.kind()))
        })?;
        self.writer.flush().map_err(|e| {
            Rdna2PackError::Io(format!("failed to flush WGPK stream: {}", e.kind()))
        })?;

        Ok(StreamingWriteSummary {
            version: self.version,
            flags: self.flags,
            entry_count: self.toc_entries.len(),
            data_start: self.data_start,
            total_bytes: self.current_offset,
            total_payload_bytes: self.total_payload_bytes,
            toc_entries: self.toc_entries,
        })
    }
}

/// Stream a slice of [`PackEntry`] values directly to any `Write + Seek` sink in canonical
/// ascending 64-bit hash order, using [`AutoVersionPolicy`] to select WGPK v1 vs v2 automatically.
pub fn write_wgpk_entries_streaming<W: Write + Seek>(
    writer: W,
    entries: &[PackEntry],
    flags: u32,
    requested_version: PackVersion,
    policy: AutoVersionPolicy,
) -> Result<StreamingWriteSummary, Rdna2PackError> {
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_unstable_by_key(|&idx| entries[idx].hash);

    // Reject duplicate hashes before touching the sink.
    for pair in order.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if entries[a].hash == entries[b].hash {
            return Err(Rdna2PackError::Pack(PackError::DuplicateHash {
                first_index: a.min(b),
                second_index: a.max(b),
                hash: entries[a].hash,
            }));
        }
    }

    let mut total_payload_bytes = 0u64;
    for &idx in &order {
        let len = entries[idx].wgsl.len();
        let len_u32 = u32::try_from(len).map_err(|_| {
            Rdna2PackError::Pack(PackError::Overflow(format!(
                "entry {idx} payload length {len} exceeds u32::MAX"
            )))
        })?;
        total_payload_bytes = total_payload_bytes
            .checked_add(u64::from(len_u32))
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow(
                    "total payload size overflows u64".to_string(),
                ))
            })?;
    }

    let mut stream = StreamingWgpkWriter::begin_auto(
        writer,
        flags,
        requested_version,
        policy,
        order.len(),
        total_payload_bytes,
    )?;
    for &idx in &order {
        let entry = &entries[idx];
        stream.write_entry(entry.hash, entry.stage, entry.wgsl.as_bytes())?;
    }
    stream.finish()
}

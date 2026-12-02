//! Sanitized per-binding unresolved-reason classification for RDNA2 descriptor origin analysis.
//!
//! Tracks *why* an SGPR descriptor or pointer fell back to unresolved (zero game data, zero host
//! paths, zero raw register dumps) so `playgta6-stage-reflection` v3 sidecars emit concrete
//! `{"unresolved": "<reason>"}` diagnostic tags instead of opaque `true` (Refs `#663`).

use super::origin_lattice::{OriginState, SgprOrigin, TRACKED_SGPR_COUNT, origin_at};

/// Sanitized, deterministic category explaining why a descriptor SGPR / binding could not be
/// statically resolved to a console root parameter or descriptor-heap binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(super) enum UnresolvedReason {
    /// SGPR was never written along any reaching path before descriptor consumption.
    UnwrittenSgpr = 0,
    /// Generic fallback when no more specific provenance failure was recorded.
    UnknownOrigin = 1,
    /// System/ABI SGPR (`s0..s3` compute, `s0..s7` graphics, `s0..s15` mesh) or out-of-range SGPR.
    SystemOrUnmappedSgpr = 2,
    /// An unsupported or untracked SALU operation clobbered the descriptor/pointer origin.
    UnsupportedSaluOp = 3,
    /// Descriptor/pointer SGPR was spilled through VGPR/LDS/scratch with untracked lane or address.
    VgprSpillUntracked = 4,
    /// Dynamic offset or index could not be bounded to a static, CBV-indexed, or lane-indexed shape.
    DynamicOffsetUnbounded = 5,
    /// Descriptor words were loaded via `s_load_dword*` from an untracked/unknown base pointer.
    LoadedFromUnknownPtr = 6,
    /// Incompatible descriptor or pointer origins merged at a CFG join block or scalar select.
    CfgJoinConflict = 7,
    /// One or more words of a 4- or 8-dword V#/T#/S# descriptor were overwritten incompatibly.
    PartialDescriptorOverwrite = 8,
    /// A shader call (`s_swappc_b64` / `s_call_b64`) clobbered the descriptor SGPRs.
    ShaderCallClobber = 9,
    /// Descriptor words or base pointer were loaded from another CBV or buffer (`s_buffer_load_*`
    /// or `s_load_*` dereferencing a CBV/buffer-loaded pointer).
    DescriptorLoadedFromCbvOrBuffer = 10,
}

impl UnresolvedReason {
    /// Stable, sanitized `snake_case` tag emitted into `{"unresolved": "<tag>"}` sidecar entries.
    #[inline]
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::UnwrittenSgpr => "unwritten_sgpr",
            Self::UnknownOrigin => "unknown_origin",
            Self::SystemOrUnmappedSgpr => "system_or_unmapped_sgpr",
            Self::UnsupportedSaluOp => "unsupported_salu_op",
            Self::VgprSpillUntracked => "vgpr_spill_untracked",
            Self::DynamicOffsetUnbounded => "dynamic_offset_unbounded",
            Self::LoadedFromUnknownPtr => "loaded_from_unknown_ptr",
            Self::CfgJoinConflict => "cfg_join_conflict",
            Self::PartialDescriptorOverwrite => "partial_descriptor_overwrite",
            Self::ShaderCallClobber => "shader_call_clobber",
            Self::DescriptorLoadedFromCbvOrBuffer => "descriptor_loaded_from_cbv_or_buffer",
        }
    }

    /// Monotonic rank for semi-lattice joins (`UnwrittenSgpr` = bottom; more concrete causes rank
    /// higher so `join_unresolved_reason` is commutative, associative, and idempotent).
    #[inline]
    pub(super) const fn rank(self) -> u8 {
        self as u8
    }

    /// `true` when this reason carries a concrete root cause (not just `UnwrittenSgpr` or generic
    /// `UnknownOrigin`).
    #[inline]
    pub(super) const fn is_specific(self) -> bool {
        self.rank() >= Self::SystemOrUnmappedSgpr.rank()
    }
}

/// Strictly monotonic, commutative, associative, idempotent join of two unresolved reasons.
#[inline]
pub(super) const fn join_unresolved_reason(
    a: UnresolvedReason,
    b: UnresolvedReason,
) -> UnresolvedReason {
    if a.rank() >= b.rank() { a } else { b }
}

/// Returns `true` when `origin` represents a loaded or patched descriptor word whose intact
/// survival alongside an overwritten sibling indicates a partial 4-/8-dword descriptor overwrite.
#[inline]
fn is_intact_loaded_desc_word(origin: SgprOrigin) -> bool {
    matches!(
        origin,
        SgprOrigin::TableDesc { .. }
            | SgprOrigin::DynamicHeapDesc { .. }
            | SgprOrigin::CbvIndexedHeapDesc { .. }
            | SgprOrigin::Cbv2IndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDescWithCbv2 { .. }
            | SgprOrigin::BoundedCbvIndexedHeapDesc { .. }
            | SgprOrigin::CbvIndexedHeapDescChoice { .. }
            | SgprOrigin::VbDesc { .. }
            | SgprOrigin::PatchedDescWord { .. }
    )
}

/// Check whether any sibling word in `s[rsrc .. rsrc + word_count]` still carries an intact
/// descriptor origin while the whole descriptor failed to resolve.
fn has_partial_descriptor_survivor(
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    rsrc_sgpr: u8,
    word_count: usize,
) -> bool {
    let base = usize::from(rsrc_sgpr);
    let mut intact = 0usize;
    let mut broken = 0usize;
    for w in 0..word_count {
        let Some(&orig) = origins.get(base + w) else {
            break;
        };
        if is_intact_loaded_desc_word(orig) {
            intact += 1;
        } else {
            broken += 1;
        }
    }
    intact > 0 && broken > 0
}

/// Classify *why* a descriptor consumer (`MIMG` T#/S#, `MUBUF`/`MTBUF` V#, `s_buffer_load_*` V#,
/// or `s_load_dword*` base pointer) failed to resolve to a static/heap binding source.
pub(super) fn classify_unresolved_descriptor(
    state: &OriginState,
    rsrc_sgpr_opt: Option<u8>,
    word_count: usize,
    resolved_origin: SgprOrigin,
    is_smem_load_ptr: bool,
) -> UnresolvedReason {
    let Some(rsrc_sgpr) = rsrc_sgpr_opt else {
        return UnresolvedReason::SystemOrUnmappedSgpr;
    };
    let w0_reason = state.sgpr_reason(rsrc_sgpr);

    match resolved_origin {
        SgprOrigin::DivergentDesc { .. }
        | SgprOrigin::TableDescChoice { .. }
        | SgprOrigin::CbvDwordChoice { .. }
        | SgprOrigin::ScaledCbvDwordChoice { .. }
        | SgprOrigin::CbvIndexedHeapPtrChoice { .. }
        | SgprOrigin::CbvIndexedHeapDescChoice { .. } => UnresolvedReason::CfgJoinConflict,
        SgprOrigin::CbvDword { .. }
        | SgprOrigin::Cbv2Dword { .. }
        | SgprOrigin::ExeczCbvDword { .. }
        | SgprOrigin::ExeczCbv2Dword { .. }
        | SgprOrigin::BoundedCbvDword { .. } => {
            UnresolvedReason::DescriptorLoadedFromCbvOrBuffer
        }
        SgprOrigin::RawTableDesc { is_dynamic, .. } => {
            if is_dynamic {
                UnresolvedReason::DynamicOffsetUnbounded
            } else if w0_reason == UnresolvedReason::DescriptorLoadedFromCbvOrBuffer {
                UnresolvedReason::DescriptorLoadedFromCbvOrBuffer
            } else {
                UnresolvedReason::LoadedFromUnknownPtr
            }
        }
        SgprOrigin::ScaledCbvDword(_)
        | SgprOrigin::Cbv2ByteOffset { .. }
        | SgprOrigin::Cbv2Ptr { .. }
        | SgprOrigin::ScaledCbv2Dword { .. }
        | SgprOrigin::Cbv2IndexedHeapPtr { .. }
        | SgprOrigin::ScaledUserSgpr { .. }
        | SgprOrigin::LaneIndex { .. }
        | SgprOrigin::LaneIndexWithCbv2 { .. }
        | SgprOrigin::ScaledLaneIndex(_)
        | SgprOrigin::ScaledLaneIndexWithCbv2 { .. }
        | SgprOrigin::UnshiftedOrShifted { .. }
        | SgprOrigin::BoundedByteOffset { .. }
        | SgprOrigin::BoundedScaledCbvDword { .. }
        | SgprOrigin::DynamicHeapPtr(_)
        | SgprOrigin::CbvIndexedHeapPtr(_)
        | SgprOrigin::LaneIndexedHeapPtr(_)
        | SgprOrigin::LaneIndexedHeapPtrWithCbv2 { .. }
        | SgprOrigin::BoundedCbvIndexedHeapPtr { .. }
        | SgprOrigin::IndexedCbvPtr { .. } => {
            if w0_reason == UnresolvedReason::DescriptorLoadedFromCbvOrBuffer {
                UnresolvedReason::DescriptorLoadedFromCbvOrBuffer
            } else {
                UnresolvedReason::DynamicOffsetUnbounded
            }
        }
        SgprOrigin::PcRelative { .. } => UnresolvedReason::LoadedFromUnknownPtr,
        SgprOrigin::PatchedDescWord { .. } => {
            if !is_smem_load_ptr && word_count >= 4 {
                UnresolvedReason::PartialDescriptorOverwrite
            } else if w0_reason.is_specific() {
                w0_reason
            } else {
                UnresolvedReason::UnsupportedSaluOp
            }
        }
        SgprOrigin::Unwritten => {
            if !is_smem_load_ptr
                && word_count >= 4
                && has_partial_descriptor_survivor(&state.origins, rsrc_sgpr, word_count)
            {
                UnresolvedReason::PartialDescriptorOverwrite
            } else if state.has_seen_shader_call {
                UnresolvedReason::ShaderCallClobber
            } else {
                UnresolvedReason::UnwrittenSgpr
            }
        }
        SgprOrigin::UserTable { .. } | SgprOrigin::MaskedUserSgpr { .. } => {
            // Reached here when a UserTable SGPR was used directly as a V#/T#/S# without
            // valid synthesized root-V# words 2/3 (e.g. w2/w3 overwritten or unwritten).
            if !is_smem_load_ptr && word_count >= 4 {
                let base = usize::from(rsrc_sgpr);
                let w2_orig = origin_at(&state.origins, base + 2);
                let w3_orig = origin_at(&state.origins, base + 3);
                if matches!(w2_orig, SgprOrigin::CbvDword { .. })
                    || matches!(w3_orig, SgprOrigin::CbvDword { .. })
                {
                    UnresolvedReason::DescriptorLoadedFromCbvOrBuffer
                } else if has_partial_descriptor_survivor(&state.origins, rsrc_sgpr, word_count) {
                    UnresolvedReason::PartialDescriptorOverwrite
                } else {
                    let w2_r = state.sgpr_reason(rsrc_sgpr.saturating_add(2));
                    let w3_r = state.sgpr_reason(rsrc_sgpr.saturating_add(3));
                    let combined = join_unresolved_reason(w2_r, w3_r);
                    if combined.is_specific() {
                        combined
                    } else {
                        UnresolvedReason::PartialDescriptorOverwrite
                    }
                }
            } else {
                UnresolvedReason::SystemOrUnmappedSgpr
            }
        }
        SgprOrigin::RightShiftedPtr { .. } => UnresolvedReason::UnsupportedSaluOp,
        SgprOrigin::ConstImmediate { .. } => {
            if !is_smem_load_ptr
                && word_count >= 4
                && has_partial_descriptor_survivor(&state.origins, rsrc_sgpr, word_count)
            {
                UnresolvedReason::PartialDescriptorOverwrite
            } else {
                UnresolvedReason::UnsupportedSaluOp
            }
        }
        SgprOrigin::Unknown | SgprOrigin::ExeczScratch => {
            if !is_smem_load_ptr
                && word_count >= 4
                && has_partial_descriptor_survivor(&state.origins, rsrc_sgpr, word_count)
            {
                return UnresolvedReason::PartialDescriptorOverwrite;
            }
            if w0_reason.is_specific() {
                return w0_reason;
            }
            // Check sibling words in the descriptor quad/octet for a more specific cause
            // (e.g. word 0 was cleared while word 1..3 carried a recorded cause).
            let mut merged = w0_reason;
            for w in 1..word_count {
                if let Some(reg) = rsrc_sgpr.checked_add(w as u8) {
                    merged = join_unresolved_reason(merged, state.sgpr_reason(reg));
                }
            }
            if merged.is_specific() {
                merged
            } else if state.has_seen_shader_call {
                UnresolvedReason::ShaderCallClobber
            } else if merged == UnresolvedReason::UnwrittenSgpr {
                UnresolvedReason::UnwrittenSgpr
            } else {
                UnresolvedReason::UnknownOrigin
            }
        }
        // Descriptor origins that unexpectedly hit an unsupported consumer kind (e.g. VbDesc in compute)
        SgprOrigin::VbTablePtr { .. } | SgprOrigin::VbDesc { .. } => {
            UnresolvedReason::SystemOrUnmappedSgpr
        }
        SgprOrigin::TableDesc { .. }
        | SgprOrigin::DynamicHeapDesc { .. }
        | SgprOrigin::CbvIndexedHeapDesc { .. }
        | SgprOrigin::Cbv2IndexedHeapDesc { .. }
        | SgprOrigin::LaneIndexedHeapDesc { .. }
        | SgprOrigin::LaneIndexedHeapDescWithCbv2 { .. }
        | SgprOrigin::BoundedCbvIndexedHeapDesc { .. } => UnresolvedReason::UnknownOrigin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_REASONS: [UnresolvedReason; 11] = [
        UnresolvedReason::UnwrittenSgpr,
        UnresolvedReason::UnknownOrigin,
        UnresolvedReason::SystemOrUnmappedSgpr,
        UnresolvedReason::UnsupportedSaluOp,
        UnresolvedReason::VgprSpillUntracked,
        UnresolvedReason::DynamicOffsetUnbounded,
        UnresolvedReason::LoadedFromUnknownPtr,
        UnresolvedReason::CfgJoinConflict,
        UnresolvedReason::PartialDescriptorOverwrite,
        UnresolvedReason::ShaderCallClobber,
        UnresolvedReason::DescriptorLoadedFromCbvOrBuffer,
    ];

    #[test]
    fn reason_strings_are_sanitized_unique_snake_case() {
        let mut seen = std::collections::BTreeSet::new();
        for r in ALL_REASONS {
            let s = r.as_str();
            assert!(!s.is_empty() && s.len() <= 64, "bad len: {s}");
            assert!(
                s.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
                "non-snake_case reason tag: {s}"
            );
            assert!(seen.insert(s), "duplicate reason tag: {s}");
        }
    }

    #[test]
    fn join_reason_satisfies_semilattice_laws() {
        for &a in &ALL_REASONS {
            assert_eq!(join_unresolved_reason(a, a), a);
            assert_eq!(join_unresolved_reason(UnresolvedReason::UnwrittenSgpr, a), a);
            for &b in &ALL_REASONS {
                assert_eq!(join_unresolved_reason(a, b), join_unresolved_reason(b, a));
                assert!(join_unresolved_reason(a, b).rank() >= a.rank());
                assert!(join_unresolved_reason(a, b).rank() >= b.rank());
                for &c in &ALL_REASONS {
                    assert_eq!(
                        join_unresolved_reason(join_unresolved_reason(a, b), c),
                        join_unresolved_reason(a, join_unresolved_reason(b, c))
                    );
                }
            }
        }
    }
}

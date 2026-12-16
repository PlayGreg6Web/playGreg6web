#![forbid(unsafe_code)]

//! Pre-rasterization `f16x2` fragment attribute unpack planner (`// pg6_f16_interp: ...`).
//!
//! RDNA2 fragment shaders interpolate packed `fp16x2` vertex/mesh outputs with
//! `v_interp_p1ll_f16` / `v_interp_p1lv_f16` / `v_interp_p2_f16`. Rasterizing a packed `fp16x2`
//! `u32` as a raw IEEE-754 `f32` (`@location(N) vec4<f32>`) corrupts the low 16 bits across
//! triangles (sweeping through `65504`, `Inf`, and `NaN` whenever the high 16 bits change).
//!
//! This module plans a 100% lossless WebGPU 1.0 layout where the vertex stage (via runtime
//! `interstage_compat.h` Strategy B wrapper for both `MS -> mesh_draw_vs -> PS` and `VS -> PS`)
//! unpacks every `f16` channel to `f32` BEFORE rasterization:
//! - `low`-only and `low` of a `(low, high)` pair stay in-place at `@location(src_loc).<src_ch>`.
//! - `high`-only channels (never read as `low` or `f32`) stay in-place at `@location(src_loc).<src_ch>`.
//! - `high` of a `(low, high)` pair (and any `f16` channel colliding with an `f32` `VINTRP` read)
//!   packs 4-per-`vec4<f32>` into free `@location(dst_loc)` slots matching the source interpolation
//!   mode, preferring `max_attr + 1..15`, then unused gaps in `0..max_attr`, then `15`, then `16..30`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::isa_helpers::FragAttrInterp;
use super::types::MAX_INTER_STAGE_LOCATIONS;

/// Single pre-rasterization `f16` unpack directive entry (`dst_loc.dst_chan = src_loc.src_chan.<lo|hi>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FragF16InterpEntry {
    pub(super) dst_loc: u8,
    pub(super) dst_chan: u8,
    pub(super) src_loc: u8,
    pub(super) src_chan: u8,
    pub(super) is_hi: bool,
}

/// Complete fragment `f16` interpolation unpack plan.
#[derive(Debug, Default, Clone)]
pub(super) struct FragF16InterpPlan {
    /// Maps `(clamped_attr, attrchan, high)` -> `(dst_loc, dst_chan)` in `struct FragIn`.
    pub(super) slot_map: BTreeMap<(u8, u8, bool), (u8, u8)>,
    /// Deterministic sorted list of unpack directives emitted as `// pg6_f16_interp: ...`.
    pub(super) entries: Vec<FragF16InterpEntry>,
}

const MAX_EXTRA_INTER_STAGE_LOCATIONS: u8 = 30;

fn chan_char(chan: u8) -> char {
    match chan & 0x3 {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    }
}

/// Build the fragment `f16` pre-rasterization unpack plan, extending `frag_attr_set` and
/// `frag_attr_interp` with any extra `@location(N)` slots needed for paired `high` halves.
pub(super) fn build_frag_f16_interp_plan(
    frag_attr_set: &mut BTreeSet<u8>,
    frag_attr_interp: &mut BTreeMap<u8, FragAttrInterp>,
    frag_attr_f32_channels: &BTreeSet<(u8, u8)>,
    frag_attr_f16_low_channels: &BTreeSet<(u8, u8)>,
    frag_attr_f16_high_channels: &BTreeSet<(u8, u8)>,
    preserve_fragment_interpolation: bool,
) -> FragF16InterpPlan {
    if frag_attr_f16_low_channels.is_empty() && frag_attr_f16_high_channels.is_empty() {
        return FragF16InterpPlan::default();
    }

    let mut all_f16: BTreeSet<(u8, u8)> = BTreeSet::new();
    all_f16.extend(frag_attr_f16_low_channels.iter().copied());
    all_f16.extend(frag_attr_f16_high_channels.iter().copied());

    let mut slot_map: BTreeMap<(u8, u8, bool), (u8, u8)> = BTreeMap::new();
    let mut entries: Vec<FragF16InterpEntry> = Vec::new();
    let mut needs_extra: Vec<(u8, u8, bool)> = Vec::new();

    for (attr, chan) in all_f16 {
        let has_lo = frag_attr_f16_low_channels.contains(&(attr, chan));
        let has_hi = frag_attr_f16_high_channels.contains(&(attr, chan));
        let has_f32 = frag_attr_f32_channels.contains(&(attr, chan));
        if !has_f32 {
            if has_lo && !has_hi {
                slot_map.insert((attr, chan, false), (attr, chan));
                entries.push(FragF16InterpEntry {
                    dst_loc: attr,
                    dst_chan: chan,
                    src_loc: attr,
                    src_chan: chan,
                    is_hi: false,
                });
            } else if !has_lo && has_hi {
                slot_map.insert((attr, chan, true), (attr, chan));
                entries.push(FragF16InterpEntry {
                    dst_loc: attr,
                    dst_chan: chan,
                    src_loc: attr,
                    src_chan: chan,
                    is_hi: true,
                });
            } else if has_lo && has_hi {
                slot_map.insert((attr, chan, false), (attr, chan));
                entries.push(FragF16InterpEntry {
                    dst_loc: attr,
                    dst_chan: chan,
                    src_loc: attr,
                    src_chan: chan,
                    is_hi: false,
                });
                needs_extra.push((attr, chan, true));
            }
        } else {
            if has_lo {
                needs_extra.push((attr, chan, false));
            }
            if has_hi {
                needs_extra.push((attr, chan, true));
            }
        }
    }

    if !needs_extra.is_empty() {
        let next_after_max = frag_attr_set
            .iter()
            .next_back()
            .map_or(0, |&m| m.saturating_add(1));
        let mut free_locs: Vec<u8> = Vec::new();
        for loc in next_after_max..MAX_INTER_STAGE_LOCATIONS {
            if !frag_attr_set.contains(&loc) {
                free_locs.push(loc);
            }
        }
        for loc in 0..next_after_max.min(MAX_INTER_STAGE_LOCATIONS) {
            if !frag_attr_set.contains(&loc) {
                free_locs.push(loc);
            }
        }
        if !frag_attr_set.contains(&MAX_INTER_STAGE_LOCATIONS) {
            free_locs.push(MAX_INTER_STAGE_LOCATIONS);
        }
        for loc in (MAX_INTER_STAGE_LOCATIONS + 1)..MAX_EXTRA_INTER_STAGE_LOCATIONS {
            if !frag_attr_set.contains(&loc) {
                free_locs.push(loc);
            }
        }

        // Group extra channels by effective interpolation mode so every allocated vec4<f32>
        // carries the exact interpolation/sampling mode of its source attributes.
        let mut groups: Vec<(FragAttrInterp, Vec<(u8, u8, bool)>)> = Vec::new();
        for item in needs_extra {
            let interp = if preserve_fragment_interpolation {
                frag_attr_interp.get(&item.0).copied().unwrap_or_default()
            } else {
                FragAttrInterp::default()
            };
            if let Some((_, list)) = groups.iter_mut().find(|(k, _)| *k == interp) {
                list.push(item);
            } else {
                groups.push((interp, vec![item]));
            }
        }

        let mut free_iter = free_locs.into_iter();
        for (interp, list) in groups {
            for chunk in list.chunks(4) {
                let Some(dst_loc) = free_iter.next() else {
                    break;
                };
                frag_attr_set.insert(dst_loc);
                if preserve_fragment_interpolation {
                    frag_attr_interp.insert(dst_loc, interp);
                }
                for (ch_idx, &(src_loc, src_chan, is_hi)) in chunk.iter().enumerate() {
                    let dst_chan = ch_idx as u8;
                    slot_map.insert((src_loc, src_chan, is_hi), (dst_loc, dst_chan));
                    entries.push(FragF16InterpEntry {
                        dst_loc,
                        dst_chan,
                        src_loc,
                        src_chan,
                        is_hi,
                    });
                }
            }
        }
    }

    entries.sort_by_key(|e| (e.dst_loc, e.dst_chan));
    FragF16InterpPlan { slot_map, entries }
}

/// Append the `// pg6_f16_interp: ...` header directive to a fragment WGSL header when non-empty.
pub(super) fn write_frag_f16_interp_directive(
    out: &mut String,
    entries: &[FragF16InterpEntry],
) {
    if entries.is_empty() {
        return;
    }
    out.push_str("// pg6_f16_interp: ");
    for (idx, e) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let half = if e.is_hi { "hi" } else { "lo" };
        let _ = write!(
            out,
            "{}.{}={}.{}.{}",
            e.dst_loc,
            chan_char(e.dst_chan),
            e.src_loc,
            chan_char(e.src_chan),
            half
        );
    }
    out.push('\n');
}

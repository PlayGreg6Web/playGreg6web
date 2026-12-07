//! Coalesced multi-base burst lifting for [`MemoryModel::Windowed`] (`WindowCheck::Branch`) and
//! [`MemoryModel::PageTable`].
//!
//! A burst covers a contiguous slice of instructions inside one basic block that access up to
//! [`MAX_BURST_BASES`] unmodified 64-bit addressing bases (`[base + disp]` or
//! `[base + idx*scale + disp]`) within a bounded span (`<= BURST_MAX_SPAN`):
//! - Under `WindowCheck::Branch`: each active base performs one window range + single-slot check
//!   and at most one `@__playgta6_window_table` lookup; all burst accesses on the fast path use
//!   direct `base_host + disp` pointers with zero per-access branches/lookups, and written bases
//!   emit at most one coalesced dirty mark after all stores.
//! - Under `PageTable`: each active base checks `(lo & 65535) <= 65535 - span_m1` once, performs
//!   one `page_index` + `@__playgta6_page_table` lookup on the fast path, and runs the burst body
//!   with zero per-access checks or table loads.
//! - On any boundary/slot straddle (cold fallback), burst accesses route through compact runtime
//!   helpers (`__playgta6_guest_read` / `__playgta6_slow_storeN`).

use std::collections::BTreeMap;

use iced_x86::Instruction;

use super::super::{FlagMask, FunctionLifter, InsnError, R, imm};
use super::{LIKELY, UNLIKELY, const_addr};
use crate::lift::Support;
use crate::lift::memory::{
    Decl, MemoryModel, PAGE_TABLE_SYMBOL, SLOT_BYTES, SLOT_SHIFT, Window, WindowCheck,
};

/// Maximum span (in bytes) of a coalesced same-base burst.
pub(in super::super) const BURST_MAX_SPAN: u64 = 4096;

/// Maximum number of distinct unmodified base GPRs coalesced into a single burst.
pub(in super::super) const MAX_BURST_BASES: usize = 3;

/// Addressing base for one entry in a coalesced burst:
/// - `index == None`: plain `[base + disp]` (`base` is a 64-bit GPR index `0..16`).
/// - `index == Some((idx, scale))`: indexed `[base + idx*scale + disp]` (`base` and `idx` are
///   64-bit GPR indices `0..16`, `scale` is `1 | 2 | 4 | 8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in super::super) struct BurstKey {
    pub(in super::super) base: usize,
    pub(in super::super) index: Option<(usize, u32)>,
}

impl BurstKey {
    /// Bitmask of the 64-bit GPR(s) read by this addressing base (`base`, plus `idx` if indexed).
    pub(in super::super) const fn gpr_mask(self) -> u16 {
        let mut mask = 1u16 << self.base;
        if let Some((idx, _)) = self.index {
            mask |= 1u16 << idx;
        }
        mask
    }
}

/// One base tracked inside a coalesced burst (`[eff_base + min_d .. eff_base + max_end)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct BurstBase {
    /// Plain `[base + disp]` or indexed `[base + idx*scale + disp]` key.
    pub(in super::super) key: BurstKey,
    /// Minimum displacement relative to `eff_base`.
    pub(in super::super) min_d: i64,
    /// Maximum `disp + access_bytes` relative to `eff_base`.
    pub(in super::super) max_end: i64,
    /// Whether any instruction in the burst writes through this key.
    pub(in super::super) has_write: bool,
}

/// Active per-base state while lowering a coalesced burst.
#[derive(Clone)]
pub(in super::super) struct BurstOverrideBase {
    /// Plain `[base + disp]` or indexed `[base + idx*scale + disp]` key.
    pub(in super::super) key: BurstKey,
    /// Proven inclusive lower displacement relative to `eff_base`.
    pub(in super::super) min_d: i64,
    /// Proven exclusive upper displacement relative to `eff_base`.
    pub(in super::super) max_end: i64,
    /// Whether this base is checked and eligible for coalesced burst stores / dirty marking.
    pub(in super::super) has_write: bool,
    /// Host pointer base (`eff_base + delta`) in fast mode; `None` in slow fallback mode.
    pub(in super::super) base_host: Option<String>,
    /// Whether the fast path actually lowered at least one store through this base.
    pub(in super::super) saw_store: bool,
    /// Guest address SSA values emitted by `address()` for `[eff_base + disp]` -> `disp`.
    pub(in super::super) addrs: BTreeMap<String, i64>,
}

/// Active override for a coalesced multi-base burst (`[base_k + d_i]`, up to
/// [`MAX_BURST_BASES`] bases).
#[derive(Clone)]
pub(in super::super) struct BurstOverride {
    /// True in the hot path (flat or single 64 KiB slot per base), false in the cold
    /// boundary-crossing fallback (`__playgta6_guest_read` / `__playgta6_slow_storeN`).
    pub(in super::super) fast: bool,
    /// Active base descriptors (1..=[`MAX_BURST_BASES`] entries).
    pub(in super::super) bases: Vec<BurstOverrideBase>,
}

/// One coalesced multi-base access burst detected in a basic block's instruction list.
#[derive(Debug, Clone, Copy)]
pub(in super::super) struct WindowBurst {
    /// First instruction index in `body` (inclusive).
    pub(in super::super) start: usize,
    /// Last instruction index in `body` (inclusive).
    pub(in super::super) end: usize,
    /// Active base descriptors (`bases[..base_count as usize]`).
    pub(in super::super) bases: [BurstBase; MAX_BURST_BASES],
    /// Number of active base descriptors (`1..=MAX_BURST_BASES`).
    pub(in super::super) base_count: u8,
}

impl WindowBurst {
    pub(in super::super) fn active_bases(&self) -> &[BurstBase] {
        &self.bases[..usize::from(self.base_count)]
    }
}

impl FunctionLifter<'_> {
    /// Lifts a coalesced multi-base memory burst (`insns = body[burst.start..=burst.end]`, up to
    /// [`MAX_BURST_BASES`] unmodified base keys) under `WindowCheck::Branch` or `PageTable`.
    ///
    /// Returns `Ok(true)` if the burst was lifted, or `Ok(false)` (with state rolled back) if any
    /// instruction in the burst is unsupported so the caller can fall back instruction-by-instruction.
    pub(in super::super) fn lift_window_burst(
        &mut self,
        burst: WindowBurst,
        insns: &[Instruction],
        burst_dead: &[FlagMask],
    ) -> R<bool> {
        match self.memory {
            MemoryModel::Windowed(w) if w.check == WindowCheck::Branch => {
                self.lift_branch_window_burst(w, burst, insns, burst_dead)
            }
            MemoryModel::PageTable { pages, .. } => {
                self.lift_page_table_burst(pages, burst, insns, burst_dead)
            }
            _ => Ok(false),
        }
    }

    /// Computes effective base SSA values (`base` or `base + (idx << scale_shift)`) for each
    /// active burst base.
    fn burst_effective_bases(&mut self, active_bases: &[BurstBase]) -> R<Vec<String>> {
        let mut base_vals: Vec<String> = Vec::with_capacity(active_bases.len());
        for &b in active_bases {
            let base_val = self.load_gpr(b.key.base)?;
            let eff_base = match b.key.index {
                None => base_val,
                Some((idx_reg, scale)) => {
                    let mut scaled = self.load_gpr(idx_reg)?;
                    if scale > 1 {
                        scaled = self.val(&format!(
                            "shl i64 {scaled}, {}",
                            scale.trailing_zeros()
                        ));
                    }
                    self.val(&format!("add i64 {base_val}, {scaled}"))
                }
            };
            base_vals.push(eff_base);
        }
        Ok(base_vals)
    }

    /// Lowers the burst instruction slice under the current `burst_override`.
    fn lift_burst_body(&mut self, insns: &[Instruction], burst_dead: &[FlagMask]) -> R<()> {
        for (k, ins) in insns.iter().enumerate() {
            self.ea = None;
            self.dead_flags = burst_dead[k];
            let r = self.lift_instruction(ins);
            self.dead_flags = 0;
            r?;
        }
        Ok(())
    }

    /// Coalesced burst lowering for `MemoryModel::Windowed` (`WindowCheck::Branch`).
    fn lift_branch_window_burst(
        &mut self,
        w: Window,
        burst: WindowBurst,
        insns: &[Instruction],
        burst_dead: &[FlagMask],
    ) -> R<bool> {
        if (w.base & (SLOT_BYTES - 1)) != 0 || (w.size & (SLOT_BYTES - 1)) != 0 {
            return Ok(false);
        }
        // Skip any plain base register already known to be stack-flat (its accesses are already
        // flat with zero overhead) or a compile-time constant whose span lies strictly outside the
        // window (`const_window_access` already emits direct flat loads/stores with zero checks);
        // indexed `[base + idx*scale + disp]` is never assumed stack-flat.
        let mut active_bases: Vec<BurstBase> = Vec::with_capacity(MAX_BURST_BASES);
        let mut span_m1s: Vec<u64> = Vec::with_capacity(MAX_BURST_BASES);
        for &b in burst.active_bases() {
            if b.key.index.is_none()
                && self.stack_flat().is_some()
                && self.is_gpr_stack_proven(b.key.base)
            {
                continue;
            }
            let Some(span) = b
                .max_end
                .checked_sub(b.min_d)
                .and_then(|s| u64::try_from(s).ok())
            else {
                return Ok(false);
            };
            if span == 0 || span > BURST_MAX_SPAN {
                return Ok(false);
            }
            let span_m1 = span - 1;
            if b.key.index.is_none()
                && let Some(va) = self.known_gpr(b.key.base).and_then(const_addr)
            {
                let lo = va.wrapping_add(b.min_d as u64);
                let hi = lo.wrapping_add(span_m1);
                let win_end = w.base.wrapping_add(w.size);
                let outside = lo <= hi && w.base <= win_end && (hi < w.base || lo >= win_end);
                if outside {
                    continue;
                }
            }
            if w.base < span_m1 || w.size > u64::MAX - span_m1 {
                return Ok(false);
            }
            active_bases.push(b);
            span_m1s.push(span_m1);
        }
        if active_bases.is_empty() {
            return Ok(false);
        }

        let checkpoint = self.checkpoint();
        let result: R<()> = (|| {
            let base_vals = self.burst_effective_bases(&active_bases)?;
            let entry_known = self.known.clone();
            let entry_facts = self.block_entry_facts;
            let entry_ymmh_zeroed = self.known.ymmh_zeroed;
            self.support.insert(Support::Memory(Decl::WindowTable));
            let flat_base = self.flat_base_val(w.flat);
            let fast = self.new_label("gbf");
            let slow = self.new_label("gbs");
            let join = self.new_label("gbj");

            let mut deltas: Vec<String> = Vec::with_capacity(active_bases.len());
            let mut write_metas: Vec<Option<(String, String)>> =
                Vec::with_capacity(active_bases.len());
            for (idx, (&b, &span_m1)) in active_bases.iter().zip(&span_m1s).enumerate() {
                let base_val = &base_vals[idx];
                let lo = if b.min_d == 0 {
                    base_val.clone()
                } else {
                    self.val(&format!(
                        "add i64 {base_val}, {}",
                        imm(b.min_d as u64, 64)
                    ))
                };
                let ext_base = w.base - span_m1;
                let ext_size = w.size + span_m1;
                let rel_ext = self.val(&format!("sub i64 {lo}, {}", imm(ext_base, 64)));
                let touches = self.val(&format!("icmp ult i64 {rel_ext}, {}", imm(ext_size, 64)));
                let pred = self.current_block.clone();
                let win = self.new_label("gbw");
                let wtbl = self.new_label("gbt");
                let next = if idx + 1 == active_bases.len() {
                    fast.clone()
                } else {
                    self.new_label("gbc")
                };
                self.emit(&format!(
                    "br i1 {touches}, label %{win}, label %{next}, {UNLIKELY}"
                ));

                // Window check: all bytes of base `idx` lie in one 64 KiB slot inside [W, W + S).
                self.start_internal_block(&win);
                let rel = self.val(&format!("sub i64 {lo}, {}", imm(w.base, 64)));
                let in_win = self.val(&format!("icmp ult i64 {rel}, {}", imm(w.size, 64)));
                let off = self.val(&format!("and i64 {lo}, {}", SLOT_BYTES - 1));
                let fits =
                    self.val(&format!("icmp ule i64 {off}, {}", (SLOT_BYTES - 1) - span_m1));
                let ok = self.val(&format!("and i1 {in_win}, {fits}"));
                self.emit(&format!(
                    "br i1 {ok}, label %{wtbl}, label %{slow}, {LIKELY}"
                ));

                self.start_internal_block(&wtbl);
                let slot = self.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}"));
                let delta_win = self.window_entry(&rel);
                self.emit(&format!("br label %{next}"));

                self.start_internal_block(&next);
                let delta = self.val(&format!(
                    "phi i64 [ {flat_base}, %{pred} ], [ {delta_win}, %{wtbl} ]"
                ));
                let write_meta = if b.has_write {
                    let iw = self.val(&format!("phi i1 [ false, %{pred} ], [ true, %{wtbl} ]"));
                    let ws = self.val(&format!("phi i64 [ 0, %{pred} ], [ {slot}, %{wtbl} ]"));
                    Some((iw, ws))
                } else {
                    None
                };
                deltas.push(delta);
                write_metas.push(write_meta);
            }

            // Fast path (already positioned at `%fast`): flat outside window OR single window slot
            // for every active base.
            self.known = entry_known.clone();
            self.block_entry_facts = entry_facts;
            self.known.ymmh_zeroed = entry_ymmh_zeroed;
            self.clear_window_cache();
            self.mem_cache.clear();
            let mut fast_override_bases = Vec::with_capacity(active_bases.len());
            for (idx, &b) in active_bases.iter().enumerate() {
                let base_host = self.val(&format!("add i64 {}, {}", base_vals[idx], deltas[idx]));
                fast_override_bases.push(BurstOverrideBase {
                    key: b.key,
                    min_d: b.min_d,
                    max_end: b.max_end,
                    has_write: b.has_write,
                    base_host: Some(base_host),
                    saw_store: false,
                    addrs: BTreeMap::new(),
                });
            }
            self.burst_override = Some(BurstOverride {
                fast: true,
                bases: fast_override_bases,
            });
            self.lift_burst_body(insns, burst_dead)?;
            let fast_known = self.known.clone();
            let fast_facts = self.block_entry_facts;
            let fast_ymmh_zeroed = self.known.ymmh_zeroed;
            let done_fast = self.burst_override.take();
            let mut marks: Vec<(String, String)> = Vec::new();
            if let Some(done) = done_fast {
                for (slot, meta) in done.bases.iter().zip(write_metas) {
                    if slot.saw_store
                        && let Some((iw, ws)) = meta
                    {
                        marks.push((iw, ws));
                    }
                }
            }
            if marks.is_empty() {
                self.emit(&format!("br label %{join}"));
            } else {
                for (idx, (iw, ws)) in marks.iter().enumerate() {
                    let mark = self.new_label("gbm");
                    let next = if idx + 1 == marks.len() {
                        join.clone()
                    } else {
                        self.new_label("gbn")
                    };
                    self.emit(&format!(
                        "br i1 {iw}, label %{mark}, label %{next}, {UNLIKELY}"
                    ));
                    self.start_internal_block(&mark);
                    self.window_mark_then_br(ws, &next);
                    if idx + 1 < marks.len() {
                        self.start_internal_block(&next);
                    }
                }
            }

            // Cold fallback: any base's span crosses W, W+S, or a 64 KiB window slot boundary.
            self.start_internal_block(&slow);
            self.known = entry_known.clone();
            self.block_entry_facts = entry_facts;
            self.known.ymmh_zeroed = entry_ymmh_zeroed;
            self.clear_window_cache();
            self.mem_cache.clear();
            let slow_override_bases = active_bases
                .iter()
                .map(|&b| BurstOverrideBase {
                    key: b.key,
                    min_d: b.min_d,
                    max_end: b.max_end,
                    has_write: b.has_write,
                    base_host: None,
                    saw_store: false,
                    addrs: BTreeMap::new(),
                })
                .collect();
            self.burst_override = Some(BurstOverride {
                fast: false,
                bases: slow_override_bases,
            });
            self.lift_burst_body(insns, burst_dead)?;
            let slow_known = self.known.clone();
            let slow_facts = self.block_entry_facts;
            let slow_ymmh_zeroed = self.known.ymmh_zeroed;
            self.burst_override = None;
            self.emit(&format!("br label %{join}"));

            // Join block: preserve `entry_known` for registers/flags untouched by both arms,
            // intersect `ymmh_zeroed`, and clear modified registers so `mem2reg` merges via allocas.
            self.start_block(&join);
            self.restore_unchanged_known(&entry_known, &fast_known, &slow_known);
            self.restore_unchanged_block_entry_facts(&entry_facts, &fast_facts, &slow_facts);
            self.known.ymmh_zeroed = fast_ymmh_zeroed & slow_ymmh_zeroed;
            Ok(())
        })();

        match result {
            Ok(()) => Ok(true),
            Err(InsnError::Cfg(err)) => {
                self.burst_override = None;
                Err(InsnError::Cfg(err))
            }
            Err(InsnError::Unsupported(_)) => {
                self.burst_override = None;
                self.rollback(checkpoint);
                Ok(false)
            }
        }
    }

    /// Coalesced burst lowering for [`MemoryModel::PageTable`]:
    /// checks `(lo & 65535) <= 65535 - span_m1` once per active base, performs one `page_index` +
    /// `@__playgta6_page_table` lookup per active base on the fast path, runs the burst body with
    /// zero per-access checks/lookups, and falls back to cold `slow_read_ptr`/`slow_store` on any
    /// 64 KiB slot straddle.
    fn lift_page_table_burst(
        &mut self,
        pages: u64,
        burst: WindowBurst,
        insns: &[Instruction],
        burst_dead: &[FlagMask],
    ) -> R<bool> {
        let mut active_bases: Vec<BurstBase> = Vec::with_capacity(MAX_BURST_BASES);
        let mut span_m1s: Vec<u64> = Vec::with_capacity(MAX_BURST_BASES);
        for &b in burst.active_bases() {
            if b.key.index.is_none()
                && self.stack_flat().is_some()
                && self.is_gpr_stack_proven(b.key.base)
            {
                continue;
            }
            let Some(span) = b
                .max_end
                .checked_sub(b.min_d)
                .and_then(|s| u64::try_from(s).ok())
            else {
                return Ok(false);
            };
            if span == 0 || span > BURST_MAX_SPAN {
                return Ok(false);
            }
            active_bases.push(b);
            span_m1s.push(span - 1);
        }
        if active_bases.is_empty() {
            return Ok(false);
        }

        let checkpoint = self.checkpoint();
        let result: R<()> = (|| {
            let base_vals = self.burst_effective_bases(&active_bases)?;
            let entry_known = self.known.clone();
            let entry_facts = self.block_entry_facts;
            let entry_ymmh_zeroed = self.known.ymmh_zeroed;

            let mut los: Vec<String> = Vec::with_capacity(active_bases.len());
            let mut all_fits: Option<String> = None;
            for (idx, (&b, &span_m1)) in active_bases.iter().zip(&span_m1s).enumerate() {
                let base_val = &base_vals[idx];
                let lo = if b.min_d == 0 {
                    base_val.clone()
                } else {
                    self.val(&format!(
                        "add i64 {base_val}, {}",
                        imm(b.min_d as u64, 64)
                    ))
                };
                let off = self.val(&format!("and i64 {lo}, {}", SLOT_BYTES - 1));
                let fits =
                    self.val(&format!("icmp ule i64 {off}, {}", (SLOT_BYTES - 1) - span_m1));
                all_fits = Some(match all_fits {
                    None => fits,
                    Some(prev) => self.val(&format!("and i1 {prev}, {fits}")),
                });
                los.push(lo);
            }
            let all_fits = all_fits.expect("active_bases is non-empty");
            let fast = self.new_label("gbf");
            let slow = self.new_label("gbs");
            let join = self.new_label("gbj");
            self.emit(&format!(
                "br i1 {all_fits}, label %{fast}, label %{slow}, {LIKELY}"
            ));

            // Fast path: every active base's full span stays inside a single 64 KiB page.
            self.start_internal_block(&fast);
            self.known = entry_known.clone();
            self.block_entry_facts = entry_facts;
            self.known.ymmh_zeroed = entry_ymmh_zeroed;
            self.clear_window_cache();
            self.mem_cache.clear();
            let mut fast_override_bases = Vec::with_capacity(active_bases.len());
            for (idx, &b) in active_bases.iter().enumerate() {
                let page_idx = self.page_index(&los[idx], pages);
                let delta = self.cached_table_delta(PAGE_TABLE_SYMBOL, &page_idx);
                let base_host = self.val(&format!("add i64 {}, {delta}", base_vals[idx]));
                fast_override_bases.push(BurstOverrideBase {
                    key: b.key,
                    min_d: b.min_d,
                    max_end: b.max_end,
                    has_write: b.has_write,
                    base_host: Some(base_host),
                    saw_store: false,
                    addrs: BTreeMap::new(),
                });
            }
            self.burst_override = Some(BurstOverride {
                fast: true,
                bases: fast_override_bases,
            });
            self.lift_burst_body(insns, burst_dead)?;
            let fast_known = self.known.clone();
            let fast_facts = self.block_entry_facts;
            let fast_ymmh_zeroed = self.known.ymmh_zeroed;
            self.burst_override = None;
            self.emit(&format!("br label %{join}"));

            // Cold fallback: at least one active base straddles a 64 KiB page boundary.
            self.start_internal_block(&slow);
            self.known = entry_known.clone();
            self.block_entry_facts = entry_facts;
            self.known.ymmh_zeroed = entry_ymmh_zeroed;
            self.clear_window_cache();
            self.mem_cache.clear();
            let slow_override_bases = active_bases
                .iter()
                .map(|&b| BurstOverrideBase {
                    key: b.key,
                    min_d: b.min_d,
                    max_end: b.max_end,
                    has_write: b.has_write,
                    base_host: None,
                    saw_store: false,
                    addrs: BTreeMap::new(),
                })
                .collect();
            self.burst_override = Some(BurstOverride {
                fast: false,
                bases: slow_override_bases,
            });
            self.lift_burst_body(insns, burst_dead)?;
            let slow_known = self.known.clone();
            let slow_facts = self.block_entry_facts;
            let slow_ymmh_zeroed = self.known.ymmh_zeroed;
            self.burst_override = None;
            self.emit(&format!("br label %{join}"));

            self.start_block(&join);
            self.restore_unchanged_known(&entry_known, &fast_known, &slow_known);
            self.restore_unchanged_block_entry_facts(&entry_facts, &fast_facts, &slow_facts);
            self.known.ymmh_zeroed = fast_ymmh_zeroed & slow_ymmh_zeroed;
            Ok(())
        })();

        match result {
            Ok(()) => Ok(true),
            Err(InsnError::Cfg(err)) => {
                self.burst_override = None;
                Err(InsnError::Cfg(err))
            }
            Err(InsnError::Unsupported(_)) => {
                self.burst_override = None;
                self.rollback(checkpoint);
                Ok(false)
            }
        }
    }
}

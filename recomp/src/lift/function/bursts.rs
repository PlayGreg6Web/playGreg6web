//! Memory-burst discovery (`find_window_bursts`) and burst barrier/access classification for
//! coalescing consecutive `WindowCheck::Branch` and `PageTable` memory checks across shared
//! addressing bases.

use iced_x86::{Code, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register};

use crate::lift::MemoryModel;

use super::{FunctionLifter, RSP, is_control_transfer, memory_access, simd};

impl FunctionLifter<'_> {
    /// R58/R63/R64/R67: scans a basic block body for non-overlapping bursts of consecutive plain
    /// or indexed memory accesses sharing up to [`memory_access::MAX_BURST_BASES`] (3) 64-bit
    /// addressing bases (`[base + disp]` or `[base + idx*scale + disp]`) under
    /// `WindowCheck::Branch` (`window`, `window-stack`, `window-runs`) or `PageTable` (`page`,
    /// `page-runs`), so the entire burst pays one range/page check per active base instead of one
    /// per access.
    pub(super) fn find_window_bursts(
        &self,
        body: &[Instruction],
    ) -> Vec<memory_access::WindowBurst> {
        use crate::lift::memory::WindowCheck;
        let stack_flat = match self.memory {
            MemoryModel::Windowed(w) if w.check == WindowCheck::Branch => w.stack_flat,
            MemoryModel::PageTable { stack, .. } => stack.is_some(),
            _ => return Vec::new(),
        };
        if body.len() < 2 {
            return Vec::new();
        }
        const MAX_BURST_INSNS: usize = 64;
        #[derive(Clone, Copy)]
        struct Active {
            start: usize,
            end: usize,
            min_d: i64,
            max_end: i64,
            count: usize,
            has_write: bool,
            has_simd_mem: bool,
        }
        #[derive(Clone, Copy)]
        struct SingleCandidate {
            start: usize,
            end: usize,
            base: memory_access::BurstBase,
        }
        let span_ok = |min_d: i64, max_end: i64| -> bool {
            max_end
                .checked_sub(min_d)
                .and_then(|s| u64::try_from(s).ok())
                .is_some_and(|s| s > 0 && s <= memory_access::BURST_MAX_SPAN)
        };
        let meets_threshold = |count: usize, has_write: bool, has_simd_mem: bool| -> bool {
            count >= 3 || (count >= 2 && (has_write || has_simd_mem))
        };

        let mut barriers = vec![false; body.len()];
        let mut written = vec![0u16; body.len()];
        let mut accesses = vec![None; body.len()];
        let mut active: Vec<(memory_access::BurstKey, Active)> = Vec::with_capacity(8);
        let mut candidates: Vec<SingleCandidate> = Vec::new();
        let mut factory = InstructionInfoFactory::new();

        let emit_candidate =
            |key: memory_access::BurstKey, a: Active, out: &mut Vec<SingleCandidate>| {
                if a.end > a.start
                    && a.end - a.start < MAX_BURST_INSNS
                    && meets_threshold(a.count, a.has_write, a.has_simd_mem)
                    && span_ok(a.min_d, a.max_end)
                {
                    out.push(SingleCandidate {
                        start: a.start,
                        end: a.end,
                        base: memory_access::BurstBase {
                            key,
                            min_d: a.min_d,
                            max_end: a.max_end,
                            has_write: a.has_write,
                        },
                    });
                }
            };
        let close_all = |active: &mut Vec<(memory_access::BurstKey, Active)>,
                         out: &mut Vec<SingleCandidate>| {
            for (key, a) in active.drain(..) {
                emit_candidate(key, a, out);
            }
        };

        for (i, ins) in body.iter().enumerate() {
            if is_burst_barrier(ins) {
                barriers[i] = true;
                close_all(&mut active, &mut candidates);
                continue;
            }
            if matches!(ins.mnemonic(), Mnemonic::Nop | Mnemonic::Endbr64) {
                continue;
            }
            let info = factory.info(ins);
            let mut written_gprs = 0u16;
            for ur in info.used_registers() {
                if matches!(
                    ur.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) {
                    let r = ur.register();
                    if r.is_gpr() && r.full_register().is_gpr64() {
                        written_gprs |= 1u16 << r.full_register().number();
                    }
                }
            }
            written[i] = written_gprs;
            // Check if this instruction performs a plain `[base64 + disp]` or indexed
            // `[base64 + idx64*scale + disp]` memory access.
            let mem_access = plain_burst_mem_access(ins, info, stack_flat);
            accesses[i] = mem_access;
            let mem_key = mem_access.map(|(k, _, _, _, _)| k);

            // Any active key whose base or index GPR is written WITHOUT being this instruction's
            // own addressing key closes BEFORE instruction `i`.
            if written_gprs != 0 && !active.is_empty() {
                let mut idx = 0;
                while idx < active.len() {
                    let k = active[idx].0;
                    if written_gprs & k.gpr_mask() != 0 && mem_key != Some(k) {
                        let (key, a) = active.swap_remove(idx);
                        emit_candidate(key, a, &mut candidates);
                    } else {
                        idx += 1;
                    }
                }
            }

            if let Some((key, disp, size, is_write, is_simd_mem)) = mem_access {
                let end_d = disp.saturating_add(size as i64);
                let existing = active.iter().position(|(k, _)| *k == key);
                if let Some(pos) = existing {
                    let a = active[pos].1;
                    let extended = (i - a.start < MAX_BURST_INSNS).then(|| {
                        let new_min = a.min_d.min(disp);
                        let new_max = a.max_end.max(end_d);
                        span_ok(new_min, new_max).then_some(Active {
                            start: a.start,
                            end: i,
                            min_d: new_min,
                            max_end: new_max,
                            count: a.count + 1,
                            has_write: a.has_write || is_write,
                            has_simd_mem: a.has_simd_mem || is_simd_mem,
                        })
                    });
                    if let Some(Some(updated)) = extended {
                        active[pos].1 = updated;
                    } else {
                        emit_candidate(key, a, &mut candidates);
                        active[pos].1 = Active {
                            start: i,
                            end: i,
                            min_d: disp,
                            max_end: end_d,
                            count: 1,
                            has_write: is_write,
                            has_simd_mem: is_simd_mem,
                        };
                    }
                } else {
                    active.push((
                        key,
                        Active {
                            start: i,
                            end: i,
                            min_d: disp,
                            max_end: end_d,
                            count: 1,
                            has_write: is_write,
                            has_simd_mem: is_simd_mem,
                        },
                    ));
                }
            }

            // If this instruction also wrote its own memory base or index GPR (e.g.
            // `mov rdx, [rdx+8]`), close its burst right AFTER `i` so `i` is the final
            // instruction of the burst.
            if let Some(k) = mem_key
                && written_gprs & k.gpr_mask() != 0
                && let Some(pos) = active.iter().position(|(ak, _)| *ak == k)
            {
                let (key, a) = active.swap_remove(pos);
                emit_candidate(key, a, &mut candidates);
            }
        }
        close_all(&mut active, &mut candidates);

        // Pick non-overlapping bursts in program order (preferring earlier start, then larger span),
        // iteratively merging up to `MAX_BURST_BASES` (3) overlapping unmodified keys (R63b/R64b/R67).
        // Sort in reverse priority so `pop()` picks the highest-priority candidate in O(1).
        candidates.sort_unstable_by_key(|b| (std::cmp::Reverse(b.start), b.end));
        let mut chosen: Vec<memory_access::WindowBurst> = Vec::new();
        let mut partners: Vec<(memory_access::BurstKey, Partner)> = Vec::new();
        let mut next_candidates: Vec<SingleCandidate> = Vec::new();
        #[derive(Clone, Copy)]
        struct Partner {
            last_i: usize,
            min_d: i64,
            max_end: i64,
            count: usize,
            has_write: bool,
            has_simd_mem: bool,
            frozen: bool,
            dead: bool,
        }
        while let Some(a) = candidates.pop() {
            let limit = (a.start + MAX_BURST_INSNS - 1).min(body.len() - 1);
            let mut bases = [a.base; memory_access::MAX_BURST_BASES];
            let mut base_count = 1usize;
            let mut merged_end = a.end;
            let mut chosen_mask = a.base.key.gpr_mask();

            while base_count < memory_access::MAX_BURST_BASES {
                let mut max_end_idx = merged_end;
                if written[merged_end] & chosen_mask == 0 {
                    while max_end_idx < limit
                        && !barriers[max_end_idx + 1]
                        && written[max_end_idx + 1] & chosen_mask == 0
                    {
                        max_end_idx += 1;
                    }
                }

                partners.clear();
                let mut written_since_start: u16 = 0;

                for k in a.start..=max_end_idx {
                    if let Some((key, disp, size, is_write, is_simd_mem)) = accesses[k]
                        && !bases[..base_count].iter().any(|b| b.key == key)
                    {
                        let end_d = disp.saturating_add(size as i64);
                        if let Some((_, p)) = partners.iter_mut().find(|(pk, _)| *pk == key) {
                            if !p.dead && !p.frozen {
                                let new_min = p.min_d.min(disp);
                                let new_max = p.max_end.max(end_d);
                                if span_ok(new_min, new_max) {
                                    p.last_i = k;
                                    p.min_d = new_min;
                                    p.max_end = new_max;
                                    p.count += 1;
                                    p.has_write |= is_write;
                                    p.has_simd_mem |= is_simd_mem;
                                } else {
                                    p.frozen = true;
                                }
                            }
                        } else if k <= merged_end
                            && written_since_start & key.gpr_mask() == 0
                            && span_ok(disp, end_d)
                        {
                            // Only merge a partner key that overlaps the burst and whose base/index
                            // GPRs were unmodified since `a.start`.
                            partners.push((
                                key,
                                Partner {
                                    last_i: k,
                                    min_d: disp,
                                    max_end: end_d,
                                    count: 1,
                                    has_write: is_write,
                                    has_simd_mem: is_simd_mem,
                                    frozen: false,
                                    dead: false,
                                },
                            ));
                        }
                    }
                    let w_mask = written[k];
                    written_since_start |= w_mask;
                    if w_mask != 0 {
                        for (key2, p) in &mut partners {
                            if w_mask & key2.gpr_mask() != 0 && !p.dead {
                                if k < merged_end {
                                    // Modified strictly inside `[a.start, merged_end)`: unsafe to hoist.
                                    p.dead = true;
                                } else {
                                    // Modified at or after `merged_end`: valid through `k` as the
                                    // final instruction of the burst, so freeze further extension.
                                    p.frozen = true;
                                }
                            }
                        }
                    }
                }

                let best_partner = partners
                    .iter()
                    .filter(|(_, p)| {
                        !p.dead
                            && meets_threshold(p.count, p.has_write, p.has_simd_mem)
                            && span_ok(p.min_d, p.max_end)
                    })
                    .max_by_key(|&(key2, p)| {
                        (
                            p.count,
                            usize::from(p.has_write),
                            usize::from(p.has_simd_mem),
                            *key2,
                        )
                    })
                    .map(|&(key2, p)| (key2, p));

                let Some((key2, p)) = best_partner else {
                    break;
                };
                bases[base_count] = memory_access::BurstBase {
                    key: key2,
                    min_d: p.min_d,
                    max_end: p.max_end,
                    has_write: p.has_write,
                };
                base_count += 1;
                chosen_mask |= key2.gpr_mask();
                merged_end = merged_end.max(p.last_i);
            }

            chosen.push(memory_access::WindowBurst {
                start: a.start,
                end: merged_end,
                bases,
                base_count: base_count as u8,
            });

            // Drop covered candidates and trim any candidate whose tail extends past `merged_end`.
            let mut needs_sort = false;
            next_candidates.clear();
            for c in candidates.drain(..) {
                if c.start > merged_end {
                    next_candidates.push(c);
                } else if c.end > merged_end {
                    let mut trimmed: Option<Active> = None;
                    for (k, acc) in accesses
                        .iter()
                        .enumerate()
                        .take(c.end + 1)
                        .skip(merged_end + 1)
                    {
                        if let Some((key, disp, size, is_write, is_simd_mem)) = *acc
                            && key == c.base.key
                        {
                            let end_d = disp.saturating_add(size as i64);
                            trimmed = Some(match trimmed {
                                Some(t) => Active {
                                    start: t.start,
                                    end: k,
                                    min_d: t.min_d.min(disp),
                                    max_end: t.max_end.max(end_d),
                                    count: t.count + 1,
                                    has_write: t.has_write || is_write,
                                    has_simd_mem: t.has_simd_mem || is_simd_mem,
                                },
                                None => Active {
                                    start: k,
                                    end: k,
                                    min_d: disp,
                                    max_end: end_d,
                                    count: 1,
                                    has_write: is_write,
                                    has_simd_mem: is_simd_mem,
                                },
                            });
                        }
                    }
                    if let Some(t) = trimmed
                        && t.end > t.start
                        && t.end - t.start < MAX_BURST_INSNS
                        && meets_threshold(t.count, t.has_write, t.has_simd_mem)
                        && span_ok(t.min_d, t.max_end)
                    {
                        next_candidates.push(SingleCandidate {
                            start: t.start,
                            end: t.end,
                            base: memory_access::BurstBase {
                                key: c.base.key,
                                min_d: t.min_d,
                                max_end: t.max_end,
                                has_write: t.has_write,
                            },
                        });
                        needs_sort = true;
                    }
                }
            }
            std::mem::swap(&mut candidates, &mut next_candidates);
            if needs_sort {
                candidates.sort_unstable_by_key(|b| (std::cmp::Reverse(b.start), b.end));
            }
        }
        chosen
    }
}

/// True if `ins` cannot appear inside a coalesced window burst (control flow, calls, atomics,
/// fences, trapping/helper instructions, string/stack/masked-vector ops, or bit-test offsets).
fn is_burst_barrier(ins: &Instruction) -> bool {
    use Mnemonic as M;
    if ins.code() == Code::INVALID
        || ins.has_lock_prefix()
        || ins.is_string_instruction()
        || is_control_transfer(ins)
        || ins.is_vsib()
    {
        return true;
    }
    if ins.mnemonic() == M::Xchg
        && (ins.op_kind(0) == OpKind::Memory || ins.op_kind(1) == OpKind::Memory)
    {
        return true;
    }
    matches!(
        ins.mnemonic(),
        M::Call
            | M::Div
            | M::Idiv
            | M::Cmpxchg
            | M::Cmpxchg8b
            | M::Cmpxchg16b
            | M::Bt
            | M::Bts
            | M::Btr
            | M::Btc
            | M::Push
            | M::Pop
            | M::Pushfq
            | M::Popfq
            | M::Pushf
            | M::Popf
            | M::Enter
            | M::Leave
            | M::Xlatb
            | M::Clzero
            | M::Cpuid
            | M::Rdtsc
            | M::Rdtscp
            | M::Xgetbv
            | M::Mfence
            | M::Lfence
            | M::Sfence
            | M::Pause
            | M::Ldmxcsr
            | M::Vldmxcsr
            | M::Stmxcsr
            | M::Vstmxcsr
            | M::Vmaskmovps
            | M::Vmaskmovpd
            | M::Vpmaskmovd
            | M::Vpmaskmovq
            | M::Maskmovdqu
            | M::Vmaskmovdqu
            | M::Emms
            | M::Int3
            | M::Ud2
            | M::Hlt
    )
}

/// If `ins` performs a plain `[base64 + disp]` or indexed `[base64 + idx64*scale + disp]` memory
/// access (no `fs:`/`gs:`, not plain `rsp` when `stack_flat` is enabled, fixed byte width 1..=32),
/// returns `(burst_key, disp, bytes, is_write, is_simd_mem)`.
fn plain_burst_mem_access(
    ins: &Instruction,
    info: &iced_x86::InstructionInfo,
    stack_flat: bool,
) -> Option<(memory_access::BurstKey, i64, usize, bool, bool)> {
    use Mnemonic as M;
    if matches!(
        ins.mnemonic(),
        M::Lea
            | M::Nop
            | M::Endbr64
            | M::Prefetchnta
            | M::Prefetcht0
            | M::Prefetcht1
            | M::Prefetcht2
            | M::Prefetchw
            | M::Prefetchwt1
            | M::Prefetch
            | M::Prefetchit0
            | M::Prefetchit1
            | M::Clflush
            | M::Clflushopt
            | M::Clwb
            | M::Cldemote
            | M::Reservednop
    ) {
        return None;
    }
    let has_mem_op = (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Memory);
    if !has_mem_op {
        return None;
    }
    let base = ins.memory_base();
    if !base.is_gpr64() {
        return None;
    }
    let index_reg = ins.memory_index();
    let index = if index_reg == Register::None {
        None
    } else if index_reg.is_gpr64() {
        let scale = ins.memory_index_scale();
        if !matches!(scale, 1 | 2 | 4 | 8) {
            return None;
        }
        Some((index_reg.number(), scale))
    } else {
        return None;
    };
    if matches!(ins.memory_segment(), Register::FS | Register::GS) {
        return None;
    }
    let reg = base.number();
    // Only plain `[rsp + disp]` (no index) is guaranteed stack-flat.
    if stack_flat && index.is_none() && reg == RSP {
        return None;
    }
    let bytes = ins.memory_size().size();
    if bytes == 0 || bytes > 32 {
        return None;
    }
    let is_write = info.used_memory().iter().any(|m| {
        matches!(
            m.access(),
            OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        )
    });
    let is_simd_mem = bytes >= 16 || simd::is_simd(ins);
    let key = memory_access::BurstKey { base: reg, index };
    Some((
        key,
        ins.memory_displacement64() as i64,
        bytes,
        is_write,
        is_simd_mem,
    ))
}

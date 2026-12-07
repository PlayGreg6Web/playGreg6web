//! Interprocedural `can_unwind` analysis for lifted guest functions.
//!
//! A lifted function can return with `unwind_pending != 0` (see [`super::super::unwind`]) only if
//! it executes — directly or transitively through direct calls and tail calls — an operation that
//! hands `%state` to the runtime and can return:
//! - an indirect `call` (`__playgta6_indirect_call` / inline-cache dispatch),
//! - a `Terminator::IndirectJump` (runtime dispatcher fallback),
//! - a direct `call` or `Edge::TailCall` targeting a function outside the analysed set,
//! - an unknown/unsupported terminator or unresolved edge, or
//! - a `WritesAny` CPU helper (`cpuid` / `rdtsc` / `rdtscp` / `xgetbv`).
//!
//! Pure guest subtrees — even those containing `div`/`idiv`, `int3`/`__fastfail` traps,
//! `Terminator::NoReturnCall` (whose body call is analysed normally), `Terminator::Invalid`,
//! `lock` atomics, `cmpxchg16b`, `ldmxcsr`, or `rep` string instructions — can never set
//! `unwind_pending` and return to their caller (`can_unwind == false`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use iced_x86::{Code, Instruction, Mnemonic, OpKind};

use super::super::ends_in_transfer;
use crate::cfg::{self, CallTarget, DiagnosticKind, Edge, Terminator};

/// Computes `can_unwind` for every function in `functions` as the least fixed point over the
/// direct-call and tail-call graph (`O(V + E)` monotone boolean propagation).
pub(super) fn compute_can_unwind(functions: &[&cfg::Function]) -> BTreeMap<u64, bool> {
    let own: BTreeMap<u64, (bool, BTreeSet<u64>)> = functions
        .iter()
        .map(|f| (f.entry, own_can_unwind(f)))
        .collect();

    let mut can_unwind: BTreeMap<u64, bool> = BTreeMap::new();
    let mut callers: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    let mut work: VecDeque<u64> = VecDeque::new();

    for (&entry, (base, callees)) in &own {
        let mut reaches_external = false;
        for &callee in callees {
            if own.contains_key(&callee) {
                callers.entry(callee).or_default().insert(entry);
            } else {
                reaches_external = true;
            }
        }
        let initial = *base || reaches_external;
        can_unwind.insert(entry, initial);
        if initial {
            work.push_back(entry);
        }
    }

    while let Some(callee) = work.pop_front() {
        for &caller in callers.get(&callee).into_iter().flatten() {
            if let Some(flag) = can_unwind.get_mut(&caller)
                && !*flag
            {
                *flag = true;
                work.push_back(caller);
            }
        }
    }

    can_unwind
}

/// Returns `(base_can_unwind, direct_and_tail_callees)` for a single function.
fn own_can_unwind(func: &cfg::Function) -> (bool, BTreeSet<u64>) {
    let mut callees = BTreeSet::new();
    if !func.blocks.contains_key(&func.entry) {
        return (true, callees);
    }
    let mut base = false;
    for block in func.blocks.values() {
        let (body, transfer) = match block.instructions.split_last() {
            Some((last, rest)) if ends_in_transfer(block.terminator) => (rest, Some(last)),
            _ => (&block.instructions[..], None),
        };
        for ins in body {
            match ins.mnemonic() {
                Mnemonic::Call => {
                    if ins.op_kind(0) != OpKind::NearBranch64 {
                        base = true;
                    } else if let Some(target) = non_faulting_direct_call_target(block, ins) {
                        callees.insert(target);
                    }
                }
                Mnemonic::Cpuid | Mnemonic::Rdtsc | Mnemonic::Rdtscp | Mnemonic::Xgetbv => {
                    base = true;
                }
                _ => {}
            }
        }
        match (block.terminator, transfer) {
            (Terminator::Fallthrough | Terminator::Jump, _) => {}
            (Terminator::Branch, Some(ins))
                if ins.is_jcc_short_or_near()
                    || matches!(
                        ins.code(),
                        Code::Loop_rel8_64_RCX
                            | Code::Loope_rel8_64_RCX
                            | Code::Loopne_rel8_64_RCX
                            | Code::Jrcxz_rel8_64
                            | Code::Jecxz_rel8_64
                    ) => {}
            (Terminator::Return, Some(ins))
                if matches!(ins.code(), Code::Retnq | Code::Retnq_imm16) => {}
            // Traps (`int3`, `__fastfail`, `ud2`), `NoReturnCall` (whose body call was already
            // scanned above), and `Invalid` blocks lower to noreturn `cold_trap` sinks and never
            // set `unwind_pending` and return.
            (Terminator::Trap | Terminator::NoReturnCall | Terminator::Invalid, _) => {}
            // Indirect jumps (runtime dispatcher fallback) and any unknown/unsupported terminator.
            _ => {
                base = true;
            }
        }
        if matches!(
            block.terminator,
            Terminator::Fallthrough | Terminator::Jump | Terminator::Branch
        ) {
            if block.successors.is_empty() {
                base = true;
            }
            for edge in &block.successors {
                match *edge {
                    Edge::TailCall(target) => {
                        callees.insert(target);
                    }
                    _ => match edge.intra_target() {
                        Some(target) if func.blocks.contains_key(&target) => {}
                        _ => {
                            base = true;
                        }
                    },
                }
            }
        }
    }
    (base, callees)
}

/// Returns `Some(target)` when `ins` is a direct `call rel32` whose target did not fault in
/// discovery (`Unmapped` / `NotExecutable` calls lower to noreturn `trap`).
fn non_faulting_direct_call_target(block: &cfg::BasicBlock, ins: &Instruction) -> Option<u64> {
    let target = ins.near_branch_target();
    let faults = block.calls.iter().any(|call| {
        call.site == ins.ip()
            && call.target == CallTarget::Direct(target)
            && block.diagnostics.iter().any(|d| {
                d.site == call.site
                    && d.address == target
                    && matches!(
                        d.kind,
                        DiagnosticKind::Unmapped | DiagnosticKind::NotExecutable
                    )
            })
    });
    (!faults).then_some(target)
}

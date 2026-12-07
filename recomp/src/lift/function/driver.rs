//! Function-level lifting driver, prologue/epilogue assembly, checkpointing, and cold trap sink.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use iced_x86::{
    Formatter, Instruction, InstructionInfoFactory, IntelFormatter, Mnemonic, RflagsBits,
};

use crate::cfg::{self, CallTarget, DiagnosticKind, Edge, Terminator};
use crate::lift::{
    GUEST_BASE_SYMBOL, LiftError, LiftOptions, LiftedFunction, MemoryModel, Support,
    UnsupportedInstruction, function_symbol,
};

use super::control_flow::ColdDispatchSink;
use super::dataflow::compute_block_entry_gpr_facts;
use super::flag_liveness::{ALL_FLAGS, ALL_STATE, FlagSummaries};
use super::ir_postpass::{
    drop_overwritten_slot_stores, drop_unused_values, tag_state_and_guest_accesses,
};
use super::{
    Checkpoint, ColdTrapKind, FLAGS, FunctionLifter, GPR_NAMES, GprFact, InsnError, Known, RSP,
    TINY_LEAF_MAX_INSNS, block_label, ends_in_transfer, exit_label, flag_liveness, imm,
    is_control_transfer, memory_access, simd,
};

/// Lifts one function (see `super::lift_function`).
pub(in crate::lift) fn lift(
    func: &cfg::Function,
    memory: MemoryModel,
    flag_summaries: Option<&FlagSummaries>,
    options: LiftOptions,
) -> Result<LiftedFunction, LiftError> {
    if !func.blocks.contains_key(&func.entry) {
        return Err(LiftError::MissingEntryBlock { entry: func.entry });
    }
    let mut regs = [false; 16];
    regs[RSP] = true;
    let mut flags = [false; 6];
    let mut vector_regs = simd::Regs::default();
    let mut faulting_calls = BTreeSet::new();
    let mut return_blocks = 0usize;
    let mut indirect_jump_blocks = 0usize;
    let mut info = InstructionInfoFactory::new();
    for (&start, block) in &func.blocks {
        let first = block
            .instructions
            .first()
            .map_or(block.start, Instruction::ip);
        if block.start != start || first != start {
            return Err(LiftError::BlockStartMismatch {
                block: start,
                first_instruction: first,
            });
        }
        if block.instructions.is_empty() && block.terminator != Terminator::Invalid {
            return Err(LiftError::EmptyBlock { block: start });
        }
        if block.terminator == Terminator::Return {
            return_blocks += 1;
        }
        if block.terminator == Terminator::IndirectJump {
            indirect_jump_blocks += 1;
        }
        for ins in &block.instructions {
            let mut touched =
                ins.rflags_read() | ins.rflags_written() | ins.rflags_cleared() | ins.rflags_set();
            match ins.mnemonic() {
                Mnemonic::Rol | Mnemonic::Ror | Mnemonic::Rcl | Mnemonic::Rcr => {
                    touched |= RflagsBits::CF | RflagsBits::OF;
                }
                Mnemonic::Shl
                | Mnemonic::Sal
                | Mnemonic::Shr
                | Mnemonic::Sar
                | Mnemonic::Shld
                | Mnemonic::Shrd => {
                    touched |= RflagsBits::CF
                        | RflagsBits::OF
                        | RflagsBits::ZF
                        | RflagsBits::SF
                        | RflagsBits::PF;
                }
                _ => {}
            }
            if touched != 0 {
                for flag in FLAGS {
                    if touched & flag.rflags_bit() != 0 {
                        flags[flag as usize] = true;
                    }
                }
            }
            let ins_info = info.info(ins);
            for used in ins_info.used_registers() {
                let reg = used.register();
                if reg.is_gpr() && reg.full_register().is_gpr64() {
                    regs[reg.full_register().number()] = true;
                }
                if !matches!(ins.mnemonic(), Mnemonic::Vzeroupper | Mnemonic::Vzeroall) {
                    simd::note_register(reg, used.access(), &mut vector_regs);
                }
            }
            simd::note_instruction(ins, ins_info, &mut vector_regs);
        }
        // Direct calls whose target discovery found to be unmapped or non-executable fault.
        for call in &block.calls {
            if let CallTarget::Direct(target) = call.target
                && block.diagnostics.iter().any(|d| {
                    d.site == call.site
                        && d.address == target
                        && matches!(
                            d.kind,
                            DiagnosticKind::Unmapped | DiagnosticKind::NotExecutable
                        )
                })
            {
                faulting_calls.insert(call.site);
            }
        }
    }

    let (written_state, written_flags) = flag_liveness::own_written_state_and_flags(func);
    let mut lifter = FunctionLifter {
        func,
        regs,
        flags,
        written_state,
        written_flags,
        simd: vector_regs,
        faulting_calls,
        body: String::new(),
        current_block: String::new(),
        tmp: 0,
        label: 0,
        exits: Vec::new(),
        callees: Vec::new(),
        support: BTreeSet::new(),
        unsupported: Vec::new(),
        ea: None,
        memory,
        options,
        ic_sites: 0,
        stack_values: BTreeMap::new(),
        window_load_cache: Vec::new(),
        window_test_cache: Vec::new(),
        slot_delta_cache: Vec::new(),
        window_select_cache: Vec::new(),
        page_addr_cache: Vec::new(),
        burst_override: None,
        mem_cache: Vec::new(),
        guest_base: None,
        cold_traps: Vec::new(),
        share_ret: return_blocks > 1,
        has_shared_ret: false,
        unwind_sites: 0,
        state_ptrs: BTreeMap::new(),
        flag_summaries,
        block_live_out: BTreeMap::new(),
        dead_flags: 0,
        carry_source: None,
        known: Known::default(),
        block_entry_facts: [GprFact::Bottom; 16],
        edge_known: Vec::new(),
        cse: BTreeMap::new(),
        affine_cse: BTreeMap::new(),
        ssa_info: Vec::new(),
    };
    let mut dispatch_sink = ColdDispatchSink::new(indirect_jump_blocks > 1);
    lifter.lift_blocks(&mut dispatch_sink)?;
    Ok(lifter.finish(dispatch_sink))
}

impl FunctionLifter<'_> {
    // ----- driver -------------------------------------------------------------------------------

    fn lift_blocks(&mut self, dispatch_sink: &mut ColdDispatchSink) -> Result<(), LiftError> {
        let func = self.func;
        // Exact loop headers via iterative DFS back-edges (avoids spurious barriers on
        // non-loop lower-VA PGO/hot-cold merge blocks).
        let loop_heads: BTreeSet<u64> = func
            .back_edges()
            .into_iter()
            .map(|(_, dst)| dst)
            .collect();
        // Incoming edges per block: CFG edges, the function entry and resume-protocol re-entry.
        let mut preds: BTreeMap<u64, usize> = BTreeMap::new();
        for block in func.blocks.values() {
            for target in block.successors.iter().filter_map(Edge::intra_target) {
                *preds.entry(target).or_default() += 1;
            }
        }
        for &target in std::iter::once(&func.entry).chain(&func.resume_targets) {
            *preds.entry(target).or_default() += 1;
        }
        let entry_gpr_facts =
            compute_block_entry_gpr_facts(func, self.flag_summaries, &self.faulting_calls);
        let bursts_by_block: BTreeMap<u64, Vec<memory_access::WindowBurst>> = func
            .blocks
            .iter()
            .map(|(&start, block)| {
                let body = match block.instructions.split_last() {
                    Some((_, rest)) if ends_in_transfer(block.terminator) => rest,
                    _ => &block.instructions[..],
                };
                (start, self.find_window_bursts(body))
            })
            .collect();
        let (live_out_map, entry_prods) =
            flag_liveness::ebb_block_live_out(func, self.flag_summaries, &bursts_by_block);
        self.block_live_out = live_out_map;
        // Lift reachable blocks in reverse postorder so single-predecessor EBBs whose predecessor
        // sits at a higher VA (PGO/hot-cold layouts) inherit dominating `edge_known` values,
        // followed by any unreachable or resume blocks in ascending VA order.
        let mut block_order = func.reverse_postorder();
        if block_order.len() < func.blocks.len() {
            let mut seen: BTreeSet<u64> = block_order.iter().copied().collect();
            for &start in func.blocks.keys() {
                if seen.insert(start) {
                    block_order.push(start);
                }
            }
        }
        for start in block_order {
            let block = &func.blocks[&start];
            let label = block_label(start);
            self.start_block(&label);
            // Extended basic block: with a single incoming edge, already lifted, the values the
            // predecessor's branch knew dominate this block and the allocas still hold them.
            if preds.get(&start) == Some(&1)
                && !loop_heads.contains(&start)
                && let Some(at) = self.edge_known.iter().position(|(t, _)| *t == start)
            {
                self.known = self.edge_known.swap_remove(at).1;
            }
            if let Some(&raw_facts) = entry_gpr_facts.get(&start) {
                let mut facts = [GprFact::Bottom; 16];
                for idx in 0..16 {
                    let fact = match raw_facts[idx] {
                        GprFact::Top => GprFact::Bottom,
                        other => other,
                    };
                    facts[idx] = fact;
                    match fact {
                        GprFact::Const(c) => {
                            self.known.gprs[idx] = Some(imm(c, 64));
                        }
                        GprFact::StackOffset(d) => {
                            if let Some(v) = self.known.gprs[idx].clone()
                                && !self.stack_values.contains_key(&v)
                            {
                                self.note_stack_value(&v, d);
                            }
                        }
                        GprFact::StackFrame => {
                            if let Some(v) = self.known.gprs[idx].clone()
                                && !self.stack_values.contains_key(&v)
                            {
                                self.note_stack_bounded(&v, memory_access::STACK_FRAME_HALF);
                            }
                        }
                        GprFact::Top | GprFact::Bottom => {}
                    }
                }
                self.block_entry_facts = facts;
            }
            if loop_heads.contains(&start) {
                self.emit(crate::lift::LOOP_BARRIER);
            }
            let (body, transfer) = match block.instructions.split_last() {
                Some((last, rest)) if ends_in_transfer(block.terminator) => (rest, Some(last)),
                _ => (&block.instructions[..], None),
            };
            let mut trapped = false;
            let bursts = bursts_by_block.get(&start).map_or(&[][..], Vec::as_slice);
            let live_out = self
                .block_live_out
                .get(&start)
                .copied()
                .unwrap_or(ALL_FLAGS);
            let entry_prod = entry_prods.get(&start).copied().flatten();
            let block_dead = flag_liveness::dead_flags_for_block(
                block,
                live_out,
                self.flag_summaries,
                bursts,
                entry_prod,
            );
            let mut burst_cursor = 0usize;
            let mut idx = 0usize;
            while idx < body.len() {
                let ins = &body[idx];
                if is_control_transfer(ins) {
                    return Err(LiftError::InstructionAfterTerminator {
                        block: start,
                        address: ins.ip(),
                    });
                }
                while burst_cursor < bursts.len() && bursts[burst_cursor].start < idx {
                    burst_cursor += 1;
                }
                if let Some(&burst) = bursts.get(burst_cursor)
                    && burst.start == idx
                {
                    let slice = &body[burst.start..=burst.end];
                    if let Some(bad) = slice.iter().find(|i| is_control_transfer(i)) {
                        return Err(LiftError::InstructionAfterTerminator {
                            block: start,
                            address: bad.ip(),
                        });
                    }
                    match self.lift_window_burst(burst, slice, &block_dead[burst.start..=burst.end])
                    {
                        Ok(true) => {
                            idx = burst.end + 1;
                            burst_cursor += 1;
                            continue;
                        }
                        Ok(false) => {
                            burst_cursor += 1;
                        }
                        Err(InsnError::Cfg(err)) => return Err(err),
                        Err(InsnError::Unsupported(_)) => {
                            burst_cursor += 1;
                        }
                    }
                }
                let checkpoint = self.checkpoint();
                self.ea = None;
                self.dead_flags = block_dead[idx];
                let lifted = self.lift_instruction(ins);
                self.dead_flags = 0;
                match lifted {
                    Ok(()) => {}
                    Err(InsnError::Cfg(err)) => return Err(err),
                    Err(InsnError::Unsupported(reason)) => {
                        self.rollback(checkpoint);
                        self.trap_unsupported(ins, reason);
                        // The trap does not return; the rest of the block is dead.
                        trapped = true;
                        break;
                    }
                }
                idx += 1;
            }
            if !trapped {
                self.lift_terminator(block, transfer, dispatch_sink)?;
            }
        }
        Ok(())
    }

    fn finish(mut self, dispatch_sink: ColdDispatchSink) -> LiftedFunction {
        let entry = self.func.entry;
        let symbol = function_symbol(entry);
        self.unwind_blocks();

        let mut exits: Vec<u64> = std::mem::take(&mut self.exits);
        exits.sort_unstable();
        exits.dedup();
        for &target in &exits {
            let exit = exit_label(target);
            self.start_block(&exit);
            let state = self.state_needed_by(target);
            let flags = self.flags_needed_by(target);
            self.sync_out_parts(state, flags);
            self.emit(&format!(
                "tail call void @{}(ptr %state)",
                function_symbol(target)
            ));
            self.emit("ret void");
            self.callees.push(target);
        }

        if self.has_shared_ret {
            self.start_block("ret_epilog");
            self.sync_out();
            self.emit("ret void");
        }

        self.emit_cold_dispatch_sink(dispatch_sink);

        let has_cold_traps = !self.cold_traps.is_empty();
        self.emit_cold_trap_sink();

        let body = std::mem::take(&mut self.body);
        let mut ir = String::new();
        let _ = writeln!(
            ir,
            "define void @{symbol}(ptr noalias noundef %state) unnamed_addr #0 {{"
        );
        ir.push_str("entry:\n");
        for (idx, name) in GPR_NAMES.iter().enumerate() {
            if self.regs[idx] {
                let _ = writeln!(ir, "  %{name} = alloca i64");
            }
        }
        for flag in FLAGS {
            if self.flags[flag as usize] {
                let _ = writeln!(ir, "  {} = alloca i1", flag.slot());
            }
        }
        self.xmm_allocas(&mut ir);
        // The emit helpers write to `self.body`, which is empty again here: build the entry
        // block's state loads there and splice them in front of the lifted blocks.
        self.known = Known::default();
        let (entry_dead_state, entry_dead_flags) = self.entry_overwritten_state();
        self.sync_in_parts(ALL_STATE & !entry_dead_state, ALL_FLAGS & !entry_dead_flags);
        self.unwind_entry();
        if self.support.contains(&Support::GuestBase)
            && let Some(base_name) = &self.guest_base
        {
            let line = format!(
                "{base_name} = load i64, ptr @{GUEST_BASE_SYMBOL}, align 8, !invariant.load !{{}}"
            );
            self.emit(&line);
        }
        // Every state pointer the function uses, including the entry loads' just above.
        for (name, gep) in &self.state_ptrs {
            let _ = writeln!(ir, "  {name} = {gep}");
        }
        ir.push_str(&std::mem::take(&mut self.body));
        // A loop can also span functions (tail jumps from one to the next and back). Once LLVM
        // inlines the callee, the self tail call becomes a loop whose head is this entry, so
        // the entry of a function that tail-jumps is a barrier too (see `LOOP_BARRIER`). Every
        // function on such a cycle has a tail jump; leaf functions get none, as a barrier there
        // would sit inside the caller's loop after inlining and block its optimisation.
        if !exits.is_empty() {
            let _ = writeln!(ir, "  {}", crate::lift::LOOP_BARRIER);
        }
        let _ = writeln!(ir, "  br label %{}", block_label(entry));
        ir.push_str(&body);
        ir.push_str("}\n");
        let ir = drop_overwritten_slot_stores(&ir);
        let ir = drop_unused_values(&ir);
        let ir = tag_state_and_guest_accesses(&ir);

        // R65b: tag tiny internal true-leaf functions (no calls, tail calls, unwind handlers,
        // traps, or unsupported ops, and `<= TINY_LEAF_MAX_INSNS` x86 instructions) for
        // `alwaysinline` when emitted with `internal` linkage in a dispatch shard.
        let total_insns: usize = self
            .func
            .blocks
            .values()
            .map(|b| b.instructions.len())
            .sum();
        let has_non_leaf_block = self.func.blocks.values().any(|b| {
            matches!(
                b.terminator,
                Terminator::IndirectJump
                    | Terminator::NoReturnCall
                    | Terminator::Trap
                    | Terminator::Invalid
            ) || !b.calls.is_empty()
                || b.instructions
                    .iter()
                    .any(|ins| ins.mnemonic() == Mnemonic::Call)
        });
        let tiny_leaf = total_insns > 0
            && total_insns <= TINY_LEAF_MAX_INSNS
            && self.callees.is_empty()
            && exits.is_empty()
            && self.unwind_sites == 0
            && self.func.resume_targets.is_empty()
            && !has_cold_traps
            && self.unsupported.is_empty()
            && !has_non_leaf_block;

        let mut unsupported = std::mem::take(&mut self.unsupported);
        unsupported.sort_by_key(|u| u.address);
        LiftedFunction {
            entry,
            symbol,
            ir,
            callees: self.callees.iter().copied().collect(),
            ic_sites: self.ic_sites,
            unsupported,
            support: std::mem::take(&mut self.support),
            tiny_leaf,
        }
    }

    /// Emits the function's shared cold trap sink (`cold_trap:`), deduplicating `sync_out()`
    /// across all trap, unimplemented, divide-error, misaligned-`cmpxchg16b` and `ldmxcsr` sites.
    fn emit_cold_trap_sink(&mut self) {
        let traps = std::mem::take(&mut self.cold_traps);
        if traps.is_empty() {
            return;
        }
        self.start_block("cold_trap");
        let first_va = traps[0].1;
        let va = if traps.iter().all(|(_, va, _)| *va == first_va) {
            imm(first_va, 64)
        } else {
            let inputs: Vec<String> = traps
                .iter()
                .map(|(_, va, pred)| format!("[ {}, %{pred} ]", imm(*va, 64)))
                .collect();
            self.val(&format!("phi i64 {}", inputs.join(", ")))
        };
        let first_kind = traps[0].0;
        if traps.iter().all(|(kind, _, _)| *kind == first_kind) {
            self.sync_out();
            self.emit(&format!(
                "call void @{}(ptr %state, i64 {va})",
                first_kind.helper()
            ));
            self.emit("unreachable");
            return;
        }
        let kind_inputs: Vec<String> = traps
            .iter()
            .map(|(kind, _, pred)| format!("[ {}, %{pred} ]", kind.tag()))
            .collect();
        let kind_val = self.val(&format!("phi i8 {}", kind_inputs.join(", ")));
        self.sync_out();
        let mut kinds = Vec::new();
        for (kind, _, _) in &traps {
            if !kinds.contains(kind) {
                kinds.push(*kind);
            }
        }
        let default_kind = kinds[0];
        let mut arms = String::new();
        for &kind in &kinds[1..] {
            let _ = write!(arms, " i8 {}, label %cold_trap_{}", kind.tag(), kind.tag());
        }
        self.emit(&format!(
            "switch i8 {kind_val}, label %cold_trap_{} [{arms} ]",
            default_kind.tag()
        ));
        for kind in kinds {
            let label = format!("cold_trap_{}", kind.tag());
            self.start_block(&label);
            self.emit(&format!(
                "call void @{}(ptr %state, i64 {va})",
                kind.helper()
            ));
            self.emit("unreachable");
        }
    }

    pub(super) fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            body: self.body.len(),
            current_block: self.current_block.clone(),
            exits: self.exits.len(),
            callees: self.callees.len(),
            cold_traps: self.cold_traps.len(),
            has_shared_ret: self.has_shared_ret,
            support: self.support.clone(),
            known: self.known.clone(),
            block_entry_facts: self.block_entry_facts,
            edge_known: self.edge_known.len(),
            window_load_cache: self.window_load_cache.clone(),
            window_test_cache: self.window_test_cache.clone(),
            slot_delta_cache: self.slot_delta_cache.clone(),
            window_select_cache: self.window_select_cache.clone(),
            page_addr_cache: self.page_addr_cache.clone(),
        }
    }

    pub(super) fn rollback(&mut self, checkpoint: Checkpoint) {
        self.body.truncate(checkpoint.body);
        self.current_block = checkpoint.current_block;
        self.exits.truncate(checkpoint.exits);
        self.callees.truncate(checkpoint.callees);
        self.cold_traps.truncate(checkpoint.cold_traps);
        self.has_shared_ret = checkpoint.has_shared_ret;
        self.support = checkpoint.support;
        self.known = checkpoint.known;
        self.block_entry_facts = checkpoint.block_entry_facts;
        self.cse.clear();
        self.affine_cse.clear();
        self.mem_cache.clear();
        self.edge_known.truncate(checkpoint.edge_known);
        self.window_load_cache = checkpoint.window_load_cache;
        self.window_test_cache = checkpoint.window_test_cache;
        self.slot_delta_cache = checkpoint.slot_delta_cache;
        self.window_select_cache = checkpoint.window_select_cache;
        self.page_addr_cache = checkpoint.page_addr_cache;
        self.simd.clear_mem32();
    }

    pub(super) fn trap_unsupported(&mut self, ins: &Instruction, reason: String) {
        let mut text = String::new();
        IntelFormatter::new().format(ins, &mut text);
        self.unsupported.push(UnsupportedInstruction {
            address: ins.ip(),
            mnemonic: format!("{:?}", ins.mnemonic()).to_lowercase(),
            instruction: text,
            reason,
        });
        self.cold_traps.push((
            ColdTrapKind::Unimplemented,
            ins.ip(),
            self.current_block.clone(),
        ));
        self.emit("br label %cold_trap");
    }

    /// Ends the current LLVM block with a branch to the function's shared cold trap sink.
    pub(super) fn trap(&mut self, va: u64) {
        self.cold_traps
            .push((ColdTrapKind::Trap, va, self.current_block.clone()));
        self.emit("br label %cold_trap");
    }

    /// Branches to the function's shared cold trap sink when `fault` is true (`!prof UNLIKELY`)
    /// and continues lifting in a fresh continuation block.
    pub(super) fn cold_trap_branch(&mut self, fault: &str, kind: ColdTrapKind, va: u64) {
        let ok = self.new_label("cont");
        self.cold_traps.push((kind, va, self.current_block.clone()));
        self.emit(&format!(
            "br i1 {fault}, label %cold_trap, label %{ok}, {}",
            memory_access::UNLIKELY
        ));
        // `ok` has this block as its only predecessor: the known values stay valid there.
        let known = std::mem::take(&mut self.known);
        let facts = self.block_entry_facts;
        let cse = std::mem::take(&mut self.cse);
        let affine_cse = std::mem::take(&mut self.affine_cse);
        self.start_block(&ok);
        self.known = known;
        self.block_entry_facts = facts;
        self.cse = cse;
        self.affine_cse = affine_cse;
    }
}

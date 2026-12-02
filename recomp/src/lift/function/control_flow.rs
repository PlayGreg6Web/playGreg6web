//! Basic-block terminators, successor edge resolution, direct/indirect calls, returns, jump-table
//! switches, and conditional branches.

use std::fmt::Write as _;

use iced_x86::{Code, Instruction, OpKind};

use crate::cfg::{self, Edge, Terminator};
use crate::lift::{
    HELPER_INDIRECT_CALL, IC_DISPATCH, LiftError, Support, function_symbol, ic_site_symbol,
};

use super::flag_liveness::{ALL_FLAGS, ALL_STATE};
use super::{
    FLAGS, FunctionLifter, InsnError, R, RSP, block_label, exit_label, flag_liveness, imm,
    integer, memory_access, unsupported,
};

impl FunctionLifter<'_> {
    /// Ends the LLVM block for `block` according to its terminator and typed successor edges.
    /// `transfer` is the block's last instruction when it is the control transfer itself.
    ///
    /// Terminator kinds added to `cfg` later degrade like an unresolved indirect jump (runtime
    /// dispatch) when the block ends in an indirect `jmp`, and to an unsupported trap otherwise.
    pub(super) fn lift_terminator(
        &mut self,
        block: &cfg::BasicBlock,
        transfer: Option<&Instruction>,
    ) -> Result<(), LiftError> {
        let checkpoint = self.checkpoint();
        self.ea = None;
        let result = match (block.terminator, transfer) {
            (Terminator::Fallthrough | Terminator::Jump, _) => {
                self.goto(block, block.successors.first())
            }
            (Terminator::Branch, Some(ins)) => self.branch(block, ins),
            (Terminator::IndirectJump, Some(ins)) => self.indirect_jump(block, ins),
            (Terminator::Return, Some(ins)) => self.ret(ins),
            (Terminator::Trap, Some(ins)) => {
                self.trap(ins.ip());
                Ok(())
            }
            // The non-returning call itself was lifted with the block body. If it returns
            // anyway, execution would continue at the next instruction.
            (Terminator::NoReturnCall, _) => {
                self.trap(block.end);
                Ok(())
            }
            // Decoding stopped at `block.end` (the undecodable or unmapped address).
            (Terminator::Invalid, _) => {
                self.trap(block.end);
                Ok(())
            }
            // Fallback for terminator kinds added to `cfg` later (none exist today).
            #[allow(unreachable_patterns)]
            (_, Some(ins)) if ins.is_jmp_near_indirect() => self.indirect_jump(block, ins),
            (terminator, _) => unsupported(format!(
                "block terminator '{}' is not supported",
                terminator.as_str()
            )),
        };
        match result {
            Ok(()) => Ok(()),
            Err(InsnError::Cfg(err)) => Err(err),
            Err(InsnError::Unsupported(reason)) => {
                self.rollback(checkpoint);
                match transfer.or(block.instructions.last()) {
                    Some(ins) => self.trap_unsupported(ins, reason),
                    None => self.trap(block.end),
                }
                Ok(())
            }
        }
    }

    /// Resolves a successor edge to an LLVM label: a block of this function, or a tail-call exit.
    /// Edge kinds without a static target are reported as unsupported.
    fn successor(&mut self, block: &cfg::BasicBlock, edge: Option<&Edge>) -> R<String> {
        let Some(edge) = edge else {
            return unsupported("block has no successor edge");
        };
        if let Edge::TailCall(target) = *edge {
            self.exits.push(target);
            return Ok(exit_label(target));
        }
        match edge.intra_target() {
            Some(target) if self.func.blocks.contains_key(&target) => {
                self.edge_known.push((target, self.known.clone()));
                Ok(block_label(target))
            }
            Some(target) => Err(InsnError::Cfg(LiftError::UnknownSuccessor {
                block: block.start,
                target,
            })),
            None => unsupported(format!(
                "successor edge '{}' has no static target",
                edge.kind_str()
            )),
        }
    }

    fn goto(&mut self, block: &cfg::BasicBlock, edge: Option<&Edge>) -> R<()> {
        let target = self.successor(block, edge)?;
        self.emit(&format!("br label %{target}"));
        Ok(())
    }

    // ----- control flow --------------------------------------------------------------------------

    /// The call into the runtime dispatcher for an indirect `call`/`jmp` to `target` whose guest
    /// return address (the value at `[rsp]`) is `return_address`: through this site's inline cache
    /// when [`crate::lift::LiftOptions::indirect_call_cache`] is set.
    fn dispatch_call(&mut self, target: &str, return_address: &str) -> String {
        if !self.options.indirect_call_cache {
            return format!("call void @{HELPER_INDIRECT_CALL}(ptr %state, i64 {target})");
        }
        let site = ic_site_symbol(&function_symbol(self.func.entry), self.ic_sites);
        self.ic_sites += 1;
        self.support.insert(Support::IndirectCallCache);
        format!(
            "call void @{IC_DISPATCH}(ptr %state, i64 {target}, ptr @{site}, i64 {return_address})"
        )
    }

    /// Reads the 64-bit target of an indirect `call`/`jmp`.
    fn indirect_target(&mut self, ins: &Instruction) -> R<String> {
        if self.op_bits(ins, 0)? != 64 {
            return unsupported("indirect branch operand size");
        }
        self.read_op(ins, 0, 64)
    }

    pub(super) fn call(&mut self, ins: &Instruction) -> R<()> {
        if !ins.is_call_near() && !ins.is_call_near_indirect() {
            return unsupported("far call");
        }
        let return_address = imm(ins.next_ip(), 64);
        let live_flags_after = ALL_FLAGS & !self.dead_flags;
        if ins.op_kind(0) == OpKind::NearBranch64 {
            let target = ins.near_branch_target();
            self.push(&return_address, 64)?;
            if self.faulting_calls.contains(&ins.ip()) {
                // The target is not executable guest code: the call faults on arrival. Code after
                // it is unreachable, so continue in a fresh block without predecessors.
                self.trap(target);
                let dead = self.new_label("dead");
                self.start_block(&dead);
                return Ok(());
            }
            let flags = self.flags_sync_out_by(target);
            let written_flags = self.flags_written_by(target);
            let out_state = self.state_sync_out_by(target);
            let in_state = self.state_written_by(target);
            self.sync_out_parts(out_state, flags);
            let pre_known_gprs = self.known.gprs.clone();
            let pre_known_flags = self.known.flags.clone();
            let pre_known_xmms = self.known.xmms.clone();
            let pre_known_ymmhs = self.known.ymmhs.clone();
            let pre_fs_base = self.known.fs_base.clone();
            let pre_gs_base = self.known.gs_base.clone();
            let pre_sign_ext_rdx = self.known.sign_ext_rdx.clone();
            let pre_ymmh_zeroed = self.known.ymmh_zeroed;
            let pre_entry_facts = self.block_entry_facts;
            self.guest_call(&format!(
                "call void @{}(ptr %state)",
                function_symbol(target)
            ));
            self.callees.push(target);
            self.sync_in_parts(in_state, written_flags & live_flags_after);
            // `after_call` is dominated solely by the pre-call block: registers and flags the
            // callee never writes (other than `rsp`) still hold their pre-call SSA values and facts.
            for idx in 0..16 {
                if idx != RSP && self.regs[idx] && in_state & (1u64 << idx) == 0 {
                    self.known.gprs[idx] = pre_known_gprs[idx].clone();
                    self.block_entry_facts[idx] = pre_entry_facts[idx];
                }
                if self.simd.has_xmm(idx) && in_state & flag_liveness::xmm_state_bit(idx) == 0 {
                    self.known.xmms[idx] = pre_known_xmms[idx].clone();
                }
                if self.simd.has_ymmh(idx) && in_state & flag_liveness::ymmh_state_bit(idx) == 0 {
                    self.known.ymmhs[idx] = pre_known_ymmhs[idx].clone();
                }
            }
            for flag in FLAGS {
                let f = flag as usize;
                if self.flags[f] && written_flags & (1 << f) == 0 {
                    self.known.flags[f] = pre_known_flags[f].clone();
                }
            }
            if in_state != ALL_STATE {
                // Pure modelled callees never modify segment bases (`fs_base`/`gs_base`) and
                // preserve unread zeroed `%state.ymmhN` slots they do not touch.
                self.known.fs_base = pre_fs_base;
                self.known.gs_base = pre_gs_base;
                let rax_rdx_mask = (1u64 << integer::RAX) | (1u64 << integer::RDX);
                if in_state & rax_rdx_mask == 0 {
                    self.known.sign_ext_rdx = pre_sign_ext_rdx;
                }
                let written_ymmh = ((in_state >> flag_liveness::YMMH_STATE_SHIFT) & 0xFFFF) as u16;
                self.known.ymmh_zeroed = pre_ymmh_zeroed & !written_ymmh;
            }
        } else {
            // The target is read before the return address is pushed (`call [rsp+8]`).
            let target = self.indirect_target(ins)?;
            self.push(&return_address, 64)?;
            self.sync_out();
            let call = self.dispatch_call(&target, &return_address);
            self.guest_call(&call);
            self.sync_in_parts(ALL_STATE, live_flags_after);
        }
        Ok(())
    }

    fn ret(&mut self, ins: &Instruction) -> R<()> {
        let extra = match ins.code() {
            Code::Retnq => 0,
            Code::Retnq_imm16 => u64::from(ins.immediate16()),
            _ => return unsupported("far or 16/32-bit return"),
        };
        // Pop the return address (not checked: the host call stack already knows where to return).
        let rsp = self.load_gpr(RSP)?;
        let new_rsp = self.val(&format!("add i64 {rsp}, {}", 8 + extra));
        self.store_gpr(RSP, &new_rsp)?;
        if self.share_ret {
            self.has_shared_ret = true;
            self.emit("br label %ret_epilog");
        } else {
            self.sync_out();
            self.emit("ret void");
        }
        Ok(())
    }

    /// `jmp reg` / `jmp [mem]`. A resolved switch (`Edge::JumpTable` successors) becomes an LLVM
    /// `switch` on the computed guest target over the case blocks of this function; every other
    /// value (an incomplete table proof, a patched table) and unresolved indirect jumps leave the
    /// function through the runtime dispatcher as a tail call.
    fn indirect_jump(&mut self, block: &cfg::BasicBlock, ins: &Instruction) -> R<()> {
        if !ins.is_jmp_near_indirect() {
            return unsupported("far or non-indirect jump");
        }
        let target = self.indirect_target(ins)?;
        let mut cases: Vec<(u64, bool)> = block
            .successors
            .iter()
            .filter_map(|edge| match *edge {
                Edge::JumpTable(case) => Some((case, false)),
                // A case that is another function's entry (function-pointer table).
                Edge::TailCall(case) if block.terminator == Terminator::IndirectJump => {
                    Some((case, true))
                }
                _ => None,
            })
            .collect();
        cases.sort_unstable();
        cases.dedup();
        if !cases.is_empty() {
            // Validate every intra-function case target even if we fold a constant target below.
            for &(case, is_exit) in &cases {
                if !is_exit && !self.func.blocks.contains_key(&case) {
                    return Err(InsnError::Cfg(LiftError::UnknownSuccessor {
                        block: block.start,
                        target: case,
                    }));
                }
            }
            // If the computed jump target is a lift-time constant matching a known case, fold
            // directly to an unconditional branch with zero `switch`, `%dispatch`, or `sync_out`.
            if let Some(const_va) = memory_access::const_addr(&target)
                && let Some(&(_, is_exit)) = cases.iter().find(|&&(case, _)| case == const_va)
            {
                let label = if is_exit {
                    self.exits.push(const_va);
                    exit_label(const_va)
                } else {
                    self.edge_known.push((const_va, self.known.clone()));
                    block_label(const_va)
                };
                self.emit(&format!("br label %{label}"));
                return Ok(());
            }
            let mut arms = String::new();
            for (case, is_exit) in cases {
                if is_exit {
                    self.exits.push(case);
                    let _ = write!(arms, " i64 {}, label %{}", imm(case, 64), exit_label(case));
                    continue;
                }
                let _ = write!(arms, " i64 {}, label %{}", imm(case, 64), block_label(case));
                self.edge_known.push((case, self.known.clone()));
            }
            let dispatch = self.new_label("dispatch");
            self.emit(&format!("switch i64 {target}, label %{dispatch} [{arms} ]"));
            self.start_block(&dispatch);
        }
        self.sync_out();
        let return_address = if self.options.indirect_call_cache {
            let rsp = self.load_gpr(RSP)?;
            self.load_mem(&rsp, 64)
        } else {
            String::new()
        };
        let call = self.dispatch_call(&target, &return_address);
        self.emit(&format!("tail {call}"));
        self.emit("ret void");
        Ok(())
    }

    /// Validates that `edge` refers to a valid static successor without mutating `exits` or
    /// `edge_known` (used for the unreachable arm of a constant-folded conditional branch).
    fn validate_dead_successor(&self, block: &cfg::BasicBlock, edge: Option<&Edge>) -> R<()> {
        let Some(edge) = edge else {
            return unsupported("block has no successor edge");
        };
        if matches!(*edge, Edge::TailCall(_)) {
            return Ok(());
        }
        match edge.intra_target() {
            Some(target) if self.func.blocks.contains_key(&target) => Ok(()),
            Some(target) => Err(InsnError::Cfg(LiftError::UnknownSuccessor {
                block: block.start,
                target,
            })),
            None => unsupported(format!(
                "successor edge '{}' has no static target",
                edge.kind_str()
            )),
        }
    }

    /// `jcc`: the condition comes from the instruction, the targets from the `[taken, not taken]`
    /// successor edges (either may be a tail call into another function).
    fn branch(&mut self, block: &cfg::BasicBlock, ins: &Instruction) -> R<()> {
        let first = block.successors.first();
        let second = block.successors.get(1);
        // Side-effect-free `jcc` where taken and fallthrough target the same edge collapses to a
        // single unconditional branch without evaluating flags.
        if ins.is_jcc_short_or_near() && first.is_some() && first == second {
            let target = self.successor(block, first)?;
            self.emit(&format!("br label %{target}"));
            return Ok(());
        }
        let c = if ins.is_jcc_short_or_near() {
            self.condition(ins.condition_code())?
        } else {
            // `loop*` / `jrcxz` / `jecxz` (anything else is reported as unsupported).
            self.counter_branch_condition(ins)?
        };
        if c == "true" {
            self.validate_dead_successor(block, second)?;
            let taken = self.successor(block, first)?;
            self.emit(&format!("br label %{taken}"));
            return Ok(());
        }
        if c == "false" {
            self.validate_dead_successor(block, first)?;
            let not_taken = self.successor(block, second)?;
            self.emit(&format!("br label %{not_taken}"));
            return Ok(());
        }
        let taken = self.successor(block, first)?;
        let not_taken = self.successor(block, second)?;
        self.emit(&format!("br i1 {c}, label %{taken}, label %{not_taken}"));
        Ok(())
    }
}

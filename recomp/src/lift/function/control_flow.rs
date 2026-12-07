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

/// Shared cold indirect-jump dispatch sink for functions with multiple `IndirectJump` blocks.
pub(super) struct ColdDispatchSink {
    pub(super) shared: bool,
    /// `(target_ssa, site_symbol, pred_block)` for each edge branching into `%cold_dispatch`.
    pub(super) edges: Vec<(String, Option<String>, String)>,
}

impl ColdDispatchSink {
    pub(super) fn new(shared: bool) -> Self {
        Self {
            shared,
            edges: Vec::new(),
        }
    }
}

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
        dispatch_sink: &mut ColdDispatchSink,
    ) -> Result<(), LiftError> {
        let checkpoint = self.checkpoint();
        let saved_dispatch_edges = dispatch_sink.edges.len();
        let saved_ic_sites = self.ic_sites;
        self.ea = None;
        let result = match (block.terminator, transfer) {
            (Terminator::Fallthrough | Terminator::Jump, _) => {
                self.goto(block, block.successors.first())
            }
            (Terminator::Branch, Some(ins)) => self.branch(block, ins),
            (Terminator::IndirectJump, Some(ins)) => self.indirect_jump(block, ins, dispatch_sink),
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
            (_, Some(ins)) if ins.is_jmp_near_indirect() => {
                self.indirect_jump(block, ins, dispatch_sink)
            }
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
                dispatch_sink.edges.truncate(saved_dispatch_edges);
                self.ic_sites = saved_ic_sites;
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
            let callee_sym = function_symbol(target);
            if self
                .flag_summaries
                .is_some_and(|s| !s.target_can_unwind(target))
            {
                self.guest_call_nounwind(&callee_sym);
            } else {
                self.guest_call(&format!("call void @{callee_sym}(ptr %state)"));
            }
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
    /// `switch` (range-reduced to `i32` whenever `cases.len() >= 2` and `span <= u32::MAX`) with
    /// cold `!prof` default weights; every other value (an incomplete table proof, a patched table)
    /// and unresolved indirect jumps leave the function through the runtime dispatcher as a tail
    /// call (routed through a shared `%cold_dispatch` sink when a function has multiple
    /// `IndirectJump` blocks).
    fn indirect_jump(
        &mut self,
        block: &cfg::BasicBlock,
        ins: &Instruction,
        dispatch_sink: &mut ColdDispatchSink,
    ) -> R<()> {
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
        }
        let use_shared = dispatch_sink.shared;
        let site_sym = if use_shared && self.options.indirect_call_cache {
            let site = ic_site_symbol(&function_symbol(self.func.entry), self.ic_sites);
            self.ic_sites += 1;
            self.support.insert(Support::IndirectCallCache);
            Some(site)
        } else {
            None
        };
        if !cases.is_empty() {
            let dispatch = if use_shared {
                "cold_dispatch".to_string()
            } else {
                self.new_label("dispatch")
            };
            let min_case = cases[0].0;
            let max_case = cases[cases.len() - 1].0;
            let span = max_case - min_case;
            if cases.len() >= 2 && span <= u64::from(u32::MAX) {
                let rel = self.val(&format!("sub i64 {target}, {}", imm(min_case, 64)));
                let oob = self.val(&format!("icmp ugt i64 {rel}, {span}"));
                let sw_blk = self.new_label("sw");
                if use_shared {
                    dispatch_sink.edges.push((
                        target.clone(),
                        site_sym.clone(),
                        self.current_block.clone(),
                    ));
                }
                self.emit(&format!(
                    "br i1 {oob}, label %{dispatch}, label %{sw_blk}, {}",
                    memory_access::UNLIKELY
                ));
                let known = std::mem::take(&mut self.known);
                let facts = self.block_entry_facts;
                self.start_block(&sw_blk);
                self.known = known;
                self.block_entry_facts = facts;
                let rel32 = self.val(&format!("trunc i64 {rel} to i32"));
                let mut arms = String::new();
                let mut weights = String::from("!{!\"branch_weights\", i32 1");
                for &(case, is_exit) in &cases {
                    let delta = imm(case - min_case, 32);
                    if is_exit {
                        self.exits.push(case);
                        let _ = write!(arms, " i32 {delta}, label %{}", exit_label(case));
                    } else {
                        let _ = write!(arms, " i32 {delta}, label %{}", block_label(case));
                        self.edge_known.push((case, self.known.clone()));
                    }
                    weights.push_str(", i32 2000");
                }
                weights.push('}');
                if use_shared {
                    dispatch_sink
                        .edges
                        .push((target.clone(), site_sym, self.current_block.clone()));
                }
                self.emit(&format!(
                    "switch i32 {rel32}, label %{dispatch} [{arms} ], !prof {weights}"
                ));
            } else {
                let mut arms = String::new();
                let mut weights = String::from("!{!\"branch_weights\", i32 1");
                for &(case, is_exit) in &cases {
                    if is_exit {
                        self.exits.push(case);
                        let _ = write!(arms, " i64 {}, label %{}", imm(case, 64), exit_label(case));
                    } else {
                        let _ = write!(arms, " i64 {}, label %{}", imm(case, 64), block_label(case));
                        self.edge_known.push((case, self.known.clone()));
                    }
                    weights.push_str(", i32 2000");
                }
                weights.push('}');
                if use_shared {
                    dispatch_sink
                        .edges
                        .push((target.clone(), site_sym, self.current_block.clone()));
                }
                self.emit(&format!(
                    "switch i64 {target}, label %{dispatch} [{arms} ], !prof {weights}"
                ));
            }
            if use_shared {
                return Ok(());
            }
            self.start_block(&dispatch);
        } else if use_shared {
            dispatch_sink
                .edges
                .push((target, site_sym, self.current_block.clone()));
            self.emit("br label %cold_dispatch");
            return Ok(());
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

    /// Emits the function's shared cold indirect-jump dispatch sink (`cold_dispatch:`),
    /// deduplicating `sync_out()`, `[rsp]` loads, and runtime dispatch calls across multiple
    /// `IndirectJump` blocks.
    pub(super) fn emit_cold_dispatch_sink(&mut self, sink: ColdDispatchSink) {
        if sink.edges.is_empty() {
            return;
        }
        self.start_block("cold_dispatch");
        let target = if sink.edges.len() == 1 {
            sink.edges[0].0.clone()
        } else {
            let inputs: Vec<String> = sink
                .edges
                .iter()
                .map(|(tgt, _, pred)| format!("[ {tgt}, %{pred} ]"))
                .collect();
            self.val(&format!("phi i64 {}", inputs.join(", ")))
        };
        let site_arg = if self.options.indirect_call_cache {
            let first = sink.edges[0]
                .1
                .as_deref()
                .expect("IC site symbol present when indirect_call_cache is enabled");
            if sink.edges.iter().all(|(_, s, _)| s.as_deref() == Some(first)) {
                format!("@{first}")
            } else {
                let inputs: Vec<String> = sink
                    .edges
                    .iter()
                    .map(|(_, s, pred)| {
                        let sym = s
                            .as_deref()
                            .expect("IC site symbol present when indirect_call_cache is enabled");
                        format!("[ @{sym}, %{pred} ]")
                    })
                    .collect();
                self.val(&format!("phi ptr {}", inputs.join(", ")))
            }
        } else {
            String::new()
        };
        self.sync_out();
        if self.options.indirect_call_cache {
            let Ok(rsp) = self.load_gpr(RSP) else {
                unreachable!("rsp is always tracked");
            };
            let return_address = self.load_mem(&rsp, 64);
            self.emit(&format!(
                "tail call void @{IC_DISPATCH}(ptr %state, i64 {target}, ptr {site_arg}, i64 {return_address})"
            ));
        } else {
            self.emit(&format!(
                "tail call void @{HELPER_INDIRECT_CALL}(ptr %state, i64 {target})"
            ));
        }
        self.emit("ret void");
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

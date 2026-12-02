//! Guest state synchronization (`%state` GEPs, `sync_in`/`sync_out`, entry dead-load analysis),
//! GPR accessors (`load_gpr`/`store_gpr`/`read_reg`/`write_reg`/`merge_gpr`), effective address
//! computation, stack push, and generic operand read/write helpers.

use iced_x86::{Instruction, InstructionInfoFactory, OpKind, Register};

use crate::lift::GUEST_STATE_TYPE;

use super::flag_liveness::{
    ALL_FLAGS, ALL_STATE, ALL_XMM_STATE, ALL_YMMH_STATE, FlagMask, StateMask,
};
use super::{
    FLAGS, Flag, FunctionLifter, GPR_NAMES, GprFact, R, RSP, RegRef, ends_in_transfer,
    flag_liveness, imm, integer, is_control_transfer, is_immediate, mask, memory_access, reg_ref,
    unsupported,
};

impl FunctionLifter<'_> {
    // ----- guest state ---------------------------------------------------------------------------

    /// Pointer to `%state` field `field` (element `idx` of it when given), named after the slot
    /// (`%state.gpr3`, `%state.flag0`, `%state.xmm5`, `%state.f7`, ...). The `getelementptr` is
    /// emitted once at the top of `entry:` by [`Self::finish`], so every use shares it.
    pub(super) fn state_ptr(&mut self, field: u32, idx: Option<usize>) -> String {
        let name = match (field, idx) {
            (0, Some(i)) => format!("%state.gpr{i}"),
            (2, Some(i)) => format!("%state.flag{i}"),
            (5, Some(i)) => format!("%state.xmm{i}"),
            (6, Some(i)) => format!("%state.ymmh{i}"),
            (f, Some(i)) => format!("%state.f{f}.{i}"),
            (f, None) => format!("%state.f{f}"),
        };
        self.state_ptrs.entry(name.clone()).or_insert_with(|| {
            let elem = idx.map_or(String::new(), |i| format!(", i64 {i}"));
            format!(
                "getelementptr inbounds {GUEST_STATE_TYPE}, ptr %state, i64 0, i32 {field}{elem}"
            )
        });
        name
    }

    fn state_gpr_ptr(&mut self, idx: usize) -> String {
        self.state_ptr(0, Some(idx))
    }

    fn state_flag_ptr(&mut self, flag: Flag) -> String {
        self.state_ptr(2, Some(flag as usize))
    }

    /// R64a + R65a: `(dead_state, dead_flags)` that the function unconditionally overwrites before
    /// any read, call, return, or potentially trapping/unmodelled instruction.
    ///
    /// Covers GPRs, `xmm0..15`, `ymmh0..15`, and arithmetic flags across both the entry block and
    /// whole-function CFG (when all instructions lifted without unsupported traps). Skipping their
    /// entry-block `%state.*` loads is 100% sound because every path from `entry:` writes the full
    /// slot before any read or `sync_out()` (and `rsp` is never elided).
    pub(super) fn entry_overwritten_state(&self) -> (StateMask, FlagMask) {
        let rsp_bit: StateMask = 1u64 << RSP;
        let Some(entry_block) = self.func.blocks.get(&self.func.entry) else {
            return (0, 0);
        };
        let body = match entry_block.instructions.split_last() {
            Some((_, rest)) if ends_in_transfer(entry_block.terminator) => rest,
            _ => &entry_block.instructions[..],
        };
        let mut factory = InstructionInfoFactory::new();
        let mut state_read_before_write: StateMask = rsp_bit;
        let mut state_written_first: StateMask = 0;
        let mut flag_read_before_write: FlagMask = 0;
        let mut flag_written_first: FlagMask = 0;
        for ins in body {
            if is_control_transfer(ins) || self.unsupported.iter().any(|u| u.address == ins.ip()) {
                break;
            }
            let Some((flag_reads, flag_writes)) = flag_liveness::flag_effect(ins) else {
                break;
            };
            flag_read_before_write |= flag_reads & !flag_written_first;
            flag_written_first |= flag_writes & !flag_read_before_write;

            let info = factory.info(ins);
            let (state_reads, state_full_writes) = flag_liveness::state_rw_masks(ins, info);
            state_read_before_write |= state_reads & !state_written_first;
            state_written_first |= state_full_writes & !state_read_before_write;
        }
        let mut dead_state = state_written_first & !rsp_bit;
        let mut dead_flags = flag_written_first;
        // Whole-function backward liveness also catches diamond/multi-block unconditional full
        // overwrites (e.g. `if (c) eax = 1; else eax = 0; ret`) when no instruction trapped.
        if self.unsupported.is_empty() {
            let (live_state, live_flags) =
                flag_liveness::function_entry_live(self.func, self.flag_summaries);
            dead_state |= (ALL_STATE & !live_state) & !rsp_bit;
            dead_flags |= ALL_FLAGS & !live_flags;
        }
        (dead_state, dead_flags)
    }

    /// Loads all tracked registers and flags from `%state` into their allocas.
    pub(super) fn sync_in(&mut self) {
        self.sync_in_parts(ALL_STATE, ALL_FLAGS);
    }

    /// [`Self::sync_in`] loading only the GPRs, `xmm` and `ymmh` registers in `state` and the
    /// flags in `flags`.
    pub(super) fn sync_in_parts(&mut self, state: StateMask, flags: FlagMask) {
        for (idx, name) in GPR_NAMES.iter().enumerate() {
            if self.regs[idx] && state & (1u64 << idx) != 0 {
                let ptr = self.state_gpr_ptr(idx);
                let v = self.val(&format!("load i64, ptr {ptr}"));
                self.emit(&format!("store i64 {v}, ptr %{name}"));
                self.known.gprs[idx] = Some(v);
                self.block_entry_facts[idx] = GprFact::Bottom;
            }
        }
        self.known.flag_source = None;
        self.known.fs_base = None;
        self.known.gs_base = None;
        for flag in FLAGS {
            if self.flags[flag as usize] && flags & (1 << flag as usize) != 0 {
                let ptr = self.state_flag_ptr(flag);
                let byte = self.val(&format!("load i8, ptr {ptr}, !range !{{i8 0, i8 2}}"));
                let bit = self.val(&format!("trunc i8 {byte} to i1"));
                self.emit(&format!("store i1 {bit}, ptr {}", flag.slot()));
                self.known.flags[flag as usize] = Some(bit);
            } else {
                self.known.flags[flag as usize] = None;
            }
        }
        if state & (ALL_XMM_STATE | ALL_YMMH_STATE) != 0 {
            let reloaded_ymmh = ((state >> flag_liveness::YMMH_STATE_SHIFT) & 0xFFFF) as u16;
            self.known.ymmh_zeroed &= !reloaded_ymmh;
            self.sync_xmm_in(state);
        }
    }

    /// Stores all tracked registers and flags from their allocas back into `%state`.
    pub(super) fn sync_out(&mut self) {
        self.sync_out_parts(ALL_STATE, ALL_FLAGS);
    }

    /// Flags a tail jump to `target` has to store (see `flag_liveness`).
    pub(super) fn flags_needed_by(&self, target: u64) -> FlagMask {
        self.flag_summaries
            .map_or(ALL_FLAGS, |summaries| summaries.needed_by(target))
    }

    /// Flags a direct call to `target` has to store before calling (`touched_flags & live_in`).
    pub(super) fn flags_sync_out_by(&self, target: u64) -> FlagMask {
        self.flag_summaries
            .map_or(ALL_FLAGS, |summaries| summaries.sync_out_flags_by(target))
    }

    /// Flags a direct call to `target` may overwrite (`written_flags`).
    pub(super) fn flags_written_by(&self, target: u64) -> FlagMask {
        self.flag_summaries
            .map_or(ALL_FLAGS, |summaries| summaries.written_flags_by(target))
    }

    /// Guest state a tail jump to `target` has to store (see `flag_liveness`).
    pub(super) fn state_needed_by(&self, target: u64) -> StateMask {
        self.flag_summaries
            .map_or(ALL_STATE, |summaries| summaries.state_needed_by(target))
    }

    /// Guest state a direct call to `target` must store before calling (`touched & live_in_state`).
    pub(super) fn state_sync_out_by(&self, target: u64) -> StateMask {
        self.flag_summaries
            .map_or(ALL_STATE, |summaries| summaries.sync_out_state_by(target))
    }

    /// Guest state a direct call to `target` must reload after returning (`written`).
    pub(super) fn state_written_by(&self, target: u64) -> StateMask {
        self.flag_summaries
            .map_or(ALL_STATE, |summaries| summaries.written_by(target))
    }

    /// [`Self::sync_out`] storing only the tracked GPRs, `xmm` and `ymmh` registers in `state`
    /// and the tracked flags in `flags` that this function may actually have modified. Registers
    /// and flags the function only reads keep their exact values in `%state` throughout the call.
    pub(super) fn sync_out_parts(&mut self, state: StateMask, flags: FlagMask) {
        let state = state & self.written_state;
        let flags = flags & self.written_flags;
        for idx in 0..16 {
            if self.regs[idx] && state & (1u64 << idx) != 0 {
                let Ok(v) = self.load_gpr(idx) else {
                    unreachable!("register {idx} is tracked")
                };
                let ptr = self.state_gpr_ptr(idx);
                self.emit(&format!("store i64 {v}, ptr {ptr}"));
            }
        }
        for flag in FLAGS {
            if self.flags[flag as usize] && flags & (1 << flag as usize) != 0 {
                let bit = self.load_flag(flag);
                let byte = match bit.as_str() {
                    "true" => "1".to_string(),
                    "false" => "0".to_string(),
                    _ => self.val(&format!("zext i1 {bit} to i8")),
                };
                let ptr = self.state_flag_ptr(flag);
                self.emit(&format!("store i8 {byte}, ptr {ptr}"));
            }
        }
        if state & (ALL_XMM_STATE | ALL_YMMH_STATE) != 0 {
            self.sync_xmm_out(state);
        }
    }

    pub(super) fn segment_base(&mut self, field: u32) -> String {
        let cached = match field {
            3 => self.known.fs_base.as_ref(),
            4 => self.known.gs_base.as_ref(),
            _ => None,
        };
        if let Some(v) = cached {
            return v.clone();
        }
        let ptr = self.state_ptr(field, None);
        let v = self.val(&format!("load i64, ptr {ptr}"));
        match field {
            3 => self.known.fs_base = Some(v.clone()),
            4 => self.known.gs_base = Some(v.clone()),
            _ => {}
        }
        v
    }

    // ----- registers -----------------------------------------------------------------------------

    pub(super) fn gpr_slot(&self, idx: usize) -> R<String> {
        if idx < 16 && self.regs[idx] {
            Ok(format!("%{}", GPR_NAMES[idx]))
        } else {
            unsupported(format!("internal: register index {idx} is not tracked"))
        }
    }

    pub(super) fn load_gpr(&mut self, idx: usize) -> R<String> {
        let slot = self.gpr_slot(idx)?;
        let v = match &self.known.gprs[idx] {
            Some(v) => v.clone(),
            None => {
                let v = self.val(&format!("load i64, ptr {slot}"));
                self.known.gprs[idx] = Some(v.clone());
                if idx != RSP {
                    match self.block_entry_facts[idx] {
                        GprFact::StackOffset(d) => self.note_stack_value(&v, d),
                        GprFact::StackFrame => {
                            self.note_stack_bounded(&v, memory_access::STACK_FRAME_HALF)
                        }
                        GprFact::Top | GprFact::Const(_) | GprFact::Bottom => {}
                    }
                }
                v
            }
        };
        if idx == RSP && !self.stack_values.contains_key(&v) {
            self.note_stack_value(&v, 0);
        }
        Ok(v)
    }

    pub(super) fn store_gpr(&mut self, idx: usize, value: &str) -> R<()> {
        let slot = self.gpr_slot(idx)?;
        self.emit(&format!("store i64 {value}, ptr {slot}"));
        self.known.gprs[idx] = Some(value.to_string());
        self.block_entry_facts[idx] = GprFact::Bottom;
        if idx == integer::RAX || idx == integer::RDX {
            self.known.sign_ext_rdx = None;
        }
        Ok(())
    }

    /// Reads a GPR (any width) and returns `(value, bits)`.
    pub(super) fn read_reg(&mut self, reg: Register) -> R<(String, u32)> {
        match reg_ref(reg)? {
            RegRef::Low(idx, 64) => Ok((self.load_gpr(idx)?, 64)),
            RegRef::Low(idx, bits) => {
                let full = self.load_gpr(idx)?;
                if let Some(c) = memory_access::const_addr(&full) {
                    return Ok((imm(c, bits), bits));
                }
                Ok((self.val(&format!("trunc i64 {full} to i{bits}")), bits))
            }
            RegRef::High8(idx) => {
                let full = self.load_gpr(idx)?;
                if let Some(c) = memory_access::const_addr(&full) {
                    return Ok((imm(c >> 8, 8), 8));
                }
                let shifted = self.val(&format!("lshr i64 {full}, 8"));
                Ok((self.val(&format!("trunc i64 {shifted} to i8")), 8))
            }
        }
    }

    /// Writes a GPR with x86-64 semantics (32-bit writes zero-extend, 8/16-bit writes merge).
    pub(super) fn write_reg(&mut self, reg: Register, value: &str, bits: u32) -> R<()> {
        match reg_ref(reg)? {
            RegRef::Low(idx, reg_bits) if reg_bits != bits => unsupported(format!(
                "internal: writing {bits}-bit value to {reg_bits}-bit register {reg:?} ({idx})"
            )),
            RegRef::Low(idx, 64) => self.store_gpr(idx, value),
            RegRef::Low(idx, 32) => {
                // A constant 32-bit result (e.g. `xor r9d, r9d`) zero-extends at lift time.
                let wide = match value.parse::<i64>() {
                    Ok(c) => (c as u32 as u64).to_string(),
                    Err(_) => self.val(&format!("zext i32 {value} to i64")),
                };
                self.store_gpr(idx, &wide)
            }
            RegRef::Low(idx, bits) => self.merge_gpr(idx, value, bits, 0),
            RegRef::High8(idx) if bits == 8 => self.merge_gpr(idx, value, 8, 8),
            RegRef::High8(_) => unsupported("internal: high-byte register width mismatch"),
        }
    }

    /// Replaces bits `shift..shift+bits` of a 64-bit register, preserving the others.
    pub(super) fn merge_gpr(&mut self, idx: usize, value: &str, bits: u32, shift: u32) -> R<()> {
        let old = self.load_gpr(idx)?;
        let keep = !(mask(bits) << shift);
        if let Some(old_c) = memory_access::const_addr(&old) {
            let kept_c = old_c & keep;
            if let Ok(c) = value.parse::<i64>() {
                let placed = ((c as u64) & mask(bits)) << shift;
                return self.store_gpr(idx, &imm(kept_c | placed, 64));
            }
            let wide = self.val(&format!("zext i{bits} {value} to i64"));
            let placed = if shift == 0 {
                wide
            } else {
                self.val(&format!("shl i64 {wide}, {shift}"))
            };
            if kept_c == 0 {
                return self.store_gpr(idx, &placed);
            }
            let merged = self.val(&format!("or i64 {placed}, {}", imm(kept_c, 64)));
            return self.store_gpr(idx, &merged);
        }
        let kept = self.val(&format!("and i64 {old}, {}", imm(keep, 64)));
        if let Ok(c) = value.parse::<i64>() {
            let placed = ((c as u64) & mask(bits)) << shift;
            if placed == 0 {
                return self.store_gpr(idx, &kept);
            }
            let merged = self.val(&format!("or i64 {kept}, {}", imm(placed, 64)));
            return self.store_gpr(idx, &merged);
        }
        let wide = self.val(&format!("zext i{bits} {value} to i64"));
        let placed = if shift == 0 {
            wide
        } else {
            self.val(&format!("shl i64 {wide}, {shift}"))
        };
        let merged = self.val(&format!("or i64 {kept}, {placed}"));
        self.store_gpr(idx, &merged)
    }

    // ----- memory --------------------------------------------------------------------------------

    /// Computes the memory operand's address as an `i64`, optionally adding the `fs`/`gs` base.
    pub(super) fn address(&mut self, ins: &Instruction, with_segment: bool) -> R<String> {
        let base = ins.memory_base();
        let index = ins.memory_index();
        // For RIP-relative operands iced already returns the absolute target here.
        let disp = ins.memory_displacement64();
        let mut const_disp = disp;
        let mut addr32 = false;
        let mut acc: Option<String> = None;

        if base == Register::EIP {
            return unsupported("EIP-relative addressing");
        }
        if base != Register::None && base != Register::RIP {
            if !(base.is_gpr64() || base.is_gpr32()) {
                return unsupported(format!("memory base register {base:?}"));
            }
            addr32 |= base.is_gpr32();
            let base_val = self.read_addr_reg(base)?;
            if let Some(c) = memory_access::const_addr(&base_val) {
                const_disp = const_disp.wrapping_add(c);
            } else {
                acc = Some(base_val);
            }
        }
        if index != Register::None {
            if !(index.is_gpr64() || index.is_gpr32()) {
                return unsupported(format!("memory index register {index:?}"));
            }
            addr32 |= index.is_gpr32();
            let mut scaled = self.read_addr_reg(index)?;
            let scale = ins.memory_index_scale();
            if scale > 1 {
                if let Some(c) = memory_access::const_addr(&scaled) {
                    scaled = imm(c.wrapping_shl(scale.trailing_zeros()), 64);
                } else {
                    scaled = self.val(&format!("shl i64 {scaled}, {}", scale.trailing_zeros()));
                }
            }
            if let Some(c) = memory_access::const_addr(&scaled) {
                const_disp = const_disp.wrapping_add(c);
            } else {
                // Fold affine offsets into `const_disp` when combining base + scaled + disp so
                // chains like `lea rcx, [rsp+32]; lea rax, [rcx+rdx*4-32]` cancel cleanly.
                let mut sum_base = acc.take();
                let mut sum_idx = scaled;
                let base_off = sum_base.as_deref().map_or(0, |b| self.affine_root(b).1);
                let idx_off = if scale == 1 {
                    self.affine_root(&sum_idx).1
                } else {
                    0
                };
                if (const_disp != 0 || (base_off != 0 && idx_off != 0))
                    && (base_off != 0 || idx_off != 0)
                {
                    if let Some(b) = sum_base.take() {
                        let (root, off) = self.affine_root(&b);
                        const_disp = const_disp.wrapping_add(off as u64);
                        sum_base = Some(root);
                    }
                    if idx_off != 0 {
                        let (root, off) = self.affine_root(&sum_idx);
                        const_disp = const_disp.wrapping_add(off as u64);
                        sum_idx = root;
                    }
                }
                acc = Some(match sum_base {
                    Some(sum) if sum == sum_idx => self.val(&format!("shl i64 {sum}, 1")),
                    Some(sum) => self.val(&format!("add i64 {sum}, {sum_idx}")),
                    None => sum_idx,
                });
            }
        }
        let acc_base = if index == Register::None {
            acc.clone()
        } else {
            None
        };
        let mut addr = match acc {
            Some(sum) if const_disp != 0 => {
                self.val(&format!("add i64 {sum}, {}", imm(const_disp, 64)))
            }
            Some(sum) => sum,
            None => imm(
                if addr32 {
                    const_disp & mask(32)
                } else {
                    const_disp
                },
                64,
            ),
        };
        let has_fs_gs = with_segment && matches!(ins.memory_segment(), Register::FS | Register::GS);
        if addr32 {
            if let Some(va) = memory_access::const_addr(&addr) {
                addr = imm(va & mask(32), 64);
            } else {
                addr = self.val(&format!("and i64 {addr}, 4294967295"));
            }
        } else if base == Register::RSP && index == Register::None {
            if !self.stack_values.contains_key(&addr) {
                self.note_stack_value(&addr, disp as i64);
            }
        } else if index == Register::None
            && let Some(base_val) = &acc_base
        {
            if !self.stack_values.contains_key(&addr) {
                self.propagate_stack_offset(base_val, &addr, disp as i64);
            }
        }
        if !addr32
            && !has_fs_gs
            && base.is_gpr64()
            && (index == Register::None || index.is_gpr64())
            && let Some(burst) = &mut self.burst_override
        {
            let key = memory_access::BurstKey {
                base: base.number(),
                index: (index != Register::None)
                    .then(|| (index.number(), ins.memory_index_scale())),
            };
            if let Some(slot) = burst.bases.iter_mut().find(|b| b.key == key) {
                slot.addrs.insert(addr.clone(), disp as i64);
            }
        }
        if with_segment {
            let field = match ins.memory_segment() {
                Register::FS => Some(3),
                Register::GS => Some(4),
                _ => None,
            };
            if let Some(field) = field {
                let seg = self.segment_base(field);
                addr = self.val(&format!("add i64 {addr}, {seg}"));
            }
        }
        Ok(addr)
    }

    /// Computes `addr + offset` (64-bit wrapping), folding at lift time when `addr` is a constant
    /// literal and preserving bounded stack-pointer provenance and burst-override tracking.
    pub(super) fn offset_addr(&mut self, addr: &str, offset: u64) -> String {
        if offset == 0 {
            return addr.to_string();
        }
        if let Some(va) = memory_access::const_addr(addr) {
            return imm(va.wrapping_add(offset), 64);
        }
        let out = self.val(&format!("add i64 {addr}, {}", imm(offset, 64)));
        self.propagate_stack_offset(addr, &out, offset as i64);
        if let Some(burst) = &mut self.burst_override {
            for slot in &mut burst.bases {
                if let Some(&base_disp) = slot.addrs.get(addr)
                    && let Some(new_disp) = base_disp.checked_add(offset as i64)
                {
                    slot.addrs.insert(out.clone(), new_disp);
                }
            }
        }
        out
    }

    pub(in crate::lift) fn read_addr_reg(&mut self, reg: Register) -> R<String> {
        match reg_ref(reg)? {
            // For 32-bit address registers (`addr32 == true`), `address()` applies a single final
            // `and i64 ..., 4294967295` (modulo 2^32), so pre-masking base/index is redundant.
            RegRef::Low(idx, 64) | RegRef::Low(idx, 32) => self.load_gpr(idx),
            _ => {
                let (v, bits) = self.read_reg(reg)?;
                Ok(self.val(&format!("zext i{bits} {v} to i64")))
            }
        }
    }

    /// Effective (segmented) address of the current instruction's memory operand, computed once
    /// per instruction so read-modify-write and `xchg` see a consistent address.
    pub(super) fn mem_ea(&mut self, ins: &Instruction) -> R<String> {
        if let Some(ea) = &self.ea {
            return Ok(ea.clone());
        }
        let ea = self.address(ins, true)?;
        self.ea = Some(ea.clone());
        Ok(ea)
    }

    // Guest addresses become host pointers only in `memory_access.rs` (`guest_ptr`,
    // `guest_load`, `guest_store`, `guest_memmove`, `guest_memset`).

    pub(super) fn load_mem(&mut self, addr: &str, bits: u32) -> String {
        self.guest_load(addr, &format!("i{bits}"), u64::from(bits / 8))
    }

    pub(super) fn store_mem(&mut self, addr: &str, value: &str, bits: u32) {
        self.guest_store(addr, &format!("i{bits}"), value, u64::from(bits / 8));
    }

    pub(super) fn push(&mut self, value: &str, bits: u32) -> R<()> {
        let rsp = self.load_gpr(RSP)?;
        let delta = i64::from(bits / 8);
        let new_rsp = self.val(&format!("sub i64 {rsp}, {delta}"));
        if !self.stack_values.contains_key(&new_rsp) {
            self.propagate_stack_offset(&rsp, &new_rsp, -delta);
            if !self.stack_values.contains_key(&new_rsp) {
                self.note_stack_value(&new_rsp, -delta);
            }
        }
        self.store_mem(&new_rsp, value, bits);
        self.store_gpr(RSP, &new_rsp)
    }

    // ----- operands ------------------------------------------------------------------------------

    pub(super) fn op_bits(&self, ins: &Instruction, i: u32) -> R<u32> {
        match ins.op_kind(i) {
            OpKind::Register => {
                let reg = ins.op_register(i);
                if !reg.is_gpr() {
                    return unsupported(format!("register operand {reg:?}"));
                }
                Ok((reg.size() * 8) as u32)
            }
            OpKind::Memory => match ins.memory_size().size() {
                size @ (1 | 2 | 4 | 8) => Ok((size * 8) as u32),
                size => unsupported(format!("{size}-byte memory operand")),
            },
            kind => unsupported(format!("operand kind {kind:?}")),
        }
    }

    pub(super) fn read_op(&mut self, ins: &Instruction, i: u32, bits: u32) -> R<String> {
        match ins.op_kind(i) {
            OpKind::Register => {
                let (v, reg_bits) = self.read_reg(ins.op_register(i))?;
                if reg_bits != bits {
                    return unsupported("internal: operand width mismatch");
                }
                Ok(v)
            }
            OpKind::Memory => {
                let ea = self.mem_ea(ins)?;
                Ok(self.load_mem(&ea, bits))
            }
            kind if is_immediate(kind) => match ins.try_immediate(i) {
                Ok(value) => Ok(imm(value, bits)),
                Err(_) => unsupported("unreadable immediate"),
            },
            kind => unsupported(format!("operand kind {kind:?}")),
        }
    }

    pub(super) fn write_op(&mut self, ins: &Instruction, i: u32, value: &str, bits: u32) -> R<()> {
        match ins.op_kind(i) {
            OpKind::Register => self.write_reg(ins.op_register(i), value, bits),
            OpKind::Memory => {
                let ea = self.mem_ea(ins)?;
                self.store_mem(&ea, value, bits);
                Ok(())
            }
            kind => unsupported(format!("destination operand kind {kind:?}")),
        }
    }
}

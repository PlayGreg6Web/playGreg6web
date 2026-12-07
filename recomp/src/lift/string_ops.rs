//! String instructions: `movs`, `stos`, `lods`, `cmps`, `scas` (byte/word/dword/qword) with and
//! without `rep`/`repe`/`repne`, honouring DF.
//!
//! - One iteration reads `[seg:rsi]` (`fs`/`gs` overrides apply to the source only) and/or
//!   `[rdi]`, then moves `rsi`/`rdi` by `±size` (DF set: downwards).
//! - `rep`: `while rcx != 0 { iteration; rcx -= 1; [repe: stop if ZF = 0] [repne: stop if
//!   ZF = 1] }`. A zero count changes nothing (flags included). `cmps`/`scas` flags are those of
//!   the last executed comparison, `[rsi] - [rdi]` resp. `acc - [rdi]`.
//! - `rep movs` / `rep stos` take a bulk path (`llvm.memmove` / `llvm.memset`) only when it is
//!   observably identical to the element-by-element loop: the count is non-zero, the byte size
//!   does not overflow, and for `movs` the destination does not start inside the source range
//!   in the copy direction (an overlapping forward copy with `src < dst < src + n` replicates a
//!   pattern element by element, which neither `memcpy` nor `memmove` do); for `stos` the
//!   stored value must be one byte repeated. Everything else runs the exact loop.
//! - The 32-bit address-size forms (`ESI`/`EDI`/`ECX`) and `ins`/`outs` are unsupported; so is
//!   `repne` on `movs`/`stos`/`lods` (reserved).

use iced_x86::{Code, Instruction, OpKind, Register};

use super::integer::{RCX, RDI, RSI};
use super::memory_access::{LIKELY, STACK_FRAME_MAX_DISP, UNLIKELY};
use super::{Alu, FunctionLifter, R, imm, parse_const, unsupported};
use crate::lift::memory::{
    Decl, HELPER_GUEST_MEMMOVE, HELPER_GUEST_MEMSET, MemoryModel, SLOT_BYTES, SLOT_SHIFT,
    WINDOW_DIRTY_SYMBOL, WINDOW_TABLE_SYMBOL, Window, WindowCheck,
};
use crate::lift::{BitIntrinsic, GuestBase, Support, TBAA_GUEST_TAG};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StringOp {
    Movs,
    Stos,
    Lods,
    Cmps,
    Scas,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Repeat {
    Once,
    Rep,
    WhileEqual,
    WhileNotEqual,
}

fn accumulator(bits: u32) -> Register {
    match bits {
        8 => Register::AL,
        16 => Register::AX,
        32 => Register::EAX,
        _ => Register::RAX,
    }
}

impl FunctionLifter<'_> {
    pub(super) fn string_instruction(&mut self, ins: &Instruction) -> R<()> {
        use Code as C;
        use StringOp as S;
        let (op, bits) = match ins.code() {
            C::Movsb_m8_m8 => (S::Movs, 8),
            C::Movsw_m16_m16 => (S::Movs, 16),
            C::Movsd_m32_m32 => (S::Movs, 32),
            C::Movsq_m64_m64 => (S::Movs, 64),
            C::Stosb_m8_AL => (S::Stos, 8),
            C::Stosw_m16_AX => (S::Stos, 16),
            C::Stosd_m32_EAX => (S::Stos, 32),
            C::Stosq_m64_RAX => (S::Stos, 64),
            C::Lodsb_AL_m8 => (S::Lods, 8),
            C::Lodsw_AX_m16 => (S::Lods, 16),
            C::Lodsd_EAX_m32 => (S::Lods, 32),
            C::Lodsq_RAX_m64 => (S::Lods, 64),
            C::Cmpsb_m8_m8 => (S::Cmps, 8),
            C::Cmpsw_m16_m16 => (S::Cmps, 16),
            C::Cmpsd_m32_m32 => (S::Cmps, 32),
            C::Cmpsq_m64_m64 => (S::Cmps, 64),
            C::Scasb_AL_m8 => (S::Scas, 8),
            C::Scasw_AX_m16 => (S::Scas, 16),
            C::Scasd_EAX_m32 => (S::Scas, 32),
            C::Scasq_RAX_m64 => (S::Scas, 64),
            _ => {
                return unsupported(format!(
                    "string instruction {:?} is not supported",
                    ins.mnemonic()
                ));
            }
        };
        for i in 0..ins.op_count() {
            match ins.op_kind(i) {
                OpKind::Register | OpKind::MemorySegRSI | OpKind::MemoryESRDI => {}
                OpKind::MemorySegESI | OpKind::MemoryESEDI => {
                    return unsupported("string instruction with a 32-bit address size");
                }
                kind => return unsupported(format!("string operand kind {kind:?}")),
            }
        }
        let compares = matches!(op, S::Cmps | S::Scas);
        let repeat = match (ins.has_repe_prefix(), ins.has_repne_prefix()) {
            (false, false) => Repeat::Once,
            (true, false) if compares => Repeat::WhileEqual,
            (true, false) => Repeat::Rep,
            (false, true) if compares => Repeat::WhileNotEqual,
            _ => return unsupported(format!("reserved repeat prefix on {op:?}")),
        };
        // Source segment base (fs/gs overrides), computed once.
        let segment = if matches!(op, S::Movs | S::Lods | S::Cmps) {
            Some(ins.memory_segment())
        } else {
            None
        };
        // Direction flag, computed once so bulk paths and scalar loops share it.
        let df = self.load_df();
        let k = bits / 8;

        if repeat == Repeat::Once {
            let step = self.step_value(&df, k);
            self.clear_window_cache();
            return self.string_step(op, bits, &step, segment);
        }

        // Static `rcx == 0` is a guaranteed architectural no-op (touches no registers, memory, or
        // flags).
        let init_count = self.load_gpr(RCX)?;
        if parse_const(&init_count, 64) == Some(0) {
            return Ok(());
        }

        if matches!(op, S::Scas | S::Cmps) {
            return self.rep_scan_or_cmp(op, bits, repeat, &df, &init_count, segment);
        }

        let head = self.new_label("rep_head");
        let body = self.new_label("rep_body");
        let done = self.new_label("rep_done");
        // Compute loop-invariant step before entering the bulk/scalar split so the scalar loop
        // body never recomputes `select i1 %df, -k, k` per iteration.
        let step = self.step_value(&df, k);
        let needs_slow = match op {
            S::Movs => self.rep_movs_bulk(bits, &df, segment, &head, &done)?,
            S::Stos => self.rep_stos_bulk(bits, &df, &head, &done)?,
            _ => {
                self.emit(&format!("br label %{head}"));
                true
            }
        };

        if needs_slow {
            self.start_block(&head);
            let count = self.load_gpr(RCX)?;
            let zero = self.val(&format!("icmp eq i64 {count}, 0"));
            self.emit(&format!("br i1 {zero}, label %{done}, label %{body}"));

            self.start_block(&body);
            if op == StringOp::Movs && !matches!(self.memory, MemoryModel::Base(_)) {
                self.string_movs_slow_step(bits, &step, segment)?;
            } else {
                self.string_step(op, bits, &step, segment)?;
            }
            let next = self.val(&format!("sub i64 {count}, 1"));
            self.store_gpr(RCX, &next)?;
            self.emit(&format!("br label %{head}"));
        }
        self.start_block(&done);
        Ok(())
    }

    fn step_value(&mut self, df: &str, k: u32) -> String {
        if df == "false" {
            k.to_string()
        } else if df == "true" {
            (-i64::from(k)).to_string()
        } else {
            self.val(&format!("select i1 {df}, i64 {}, i64 {k}", -i64::from(k)))
        }
    }

    /// Source address `[seg:rsi]`.
    fn string_source(&mut self, segment: Option<Register>) -> R<(String, String)> {
        let rsi = self.load_gpr(RSI)?;
        let addr = match segment {
            Some(seg) => self.add_segment_base(&rsi, seg),
            None => rsi.clone(),
        };
        Ok((rsi, addr))
    }

    /// Compact cold-path single iteration of `rep movs` under table memory models (`Windowed` /
    /// `PageTable`). Only entered when `rep_movs_bulk` could not run (overlapping forward
    /// pattern-replication copy `0 < dst - src < total` or 64-bit byte-count overflow); routing
    /// through `slow_read_ptr` / `slow_store` preserves bit-exact element-by-element semantics
    /// and dirty marking without bloating lifted IR with two inline translation diamonds.
    fn string_movs_slow_step(
        &mut self,
        bits: u32,
        step: &str,
        segment: Option<Register>,
    ) -> R<()> {
        let (rsi, src) = self.string_source(segment)?;
        let rdi = self.load_gpr(RDI)?;
        let bytes = u64::from(bits / 8);
        let ty = format!("i{bits}");
        let rp = self.slow_read_ptr(&src, bytes);
        let v = self.val(&format!("load {ty}, ptr {rp}, align 1"));
        self.slow_store(&rdi, bytes, &ty, &v);
        self.advance(RSI, &rsi, step)?;
        self.advance(RDI, &rdi, step)?;
        Ok(())
    }

    /// One iteration of the string instruction.
    fn string_step(
        &mut self,
        op: StringOp,
        bits: u32,
        step: &str,
        segment: Option<Register>,
    ) -> R<()> {
        let acc = accumulator(bits);
        match op {
            StringOp::Movs => {
                let (rsi, src) = self.string_source(segment)?;
                let rdi = self.load_gpr(RDI)?;
                let v = self.load_mem(&src, bits);
                self.store_mem(&rdi, &v, bits);
                self.advance(RSI, &rsi, step)?;
                self.advance(RDI, &rdi, step)?;
            }
            StringOp::Stos => {
                let (v, _) = self.read_reg(acc)?;
                let rdi = self.load_gpr(RDI)?;
                self.store_mem(&rdi, &v, bits);
                self.advance(RDI, &rdi, step)?;
            }
            StringOp::Lods => {
                let (rsi, src) = self.string_source(segment)?;
                let v = self.load_mem(&src, bits);
                self.write_reg(acc, &v, bits)?;
                self.advance(RSI, &rsi, step)?;
            }
            StringOp::Cmps => {
                let (rsi, src) = self.string_source(segment)?;
                let rdi = self.load_gpr(RDI)?;
                let a = self.load_mem(&src, bits);
                let b = self.load_mem(&rdi, bits);
                self.alu_value(Alu::Cmp, &a, &b, bits);
                self.advance(RSI, &rsi, step)?;
                self.advance(RDI, &rdi, step)?;
            }
            StringOp::Scas => {
                let (a, _) = self.read_reg(acc)?;
                let rdi = self.load_gpr(RDI)?;
                let b = self.load_mem(&rdi, bits);
                self.alu_value(Alu::Cmp, &a, &b, bits);
                self.advance(RDI, &rdi, step)?;
            }
        }
        Ok(())
    }

    fn advance(&mut self, reg: usize, old: &str, step: &str) -> R<()> {
        let new = self.val(&format!("add i64 {old}, {step}"));
        self.store_gpr(reg, &new)
    }

    /// Common guards of the bulk paths: `(count, byte length, count != 0 && length fits)`.
    /// Constant-folds `count` when statically known (e.g. `mov ecx, 16; rep movsq`).
    fn bulk_length(&mut self, bits: u32) -> R<(String, String, String)> {
        let shift = (bits / 8).trailing_zeros();
        let count = self.load_gpr(RCX)?;
        if let Some(c) = parse_const(&count, 64) {
            if c == 0 {
                return Ok((count, "0".to_string(), "false".to_string()));
            }
            if c <= u64::MAX >> shift {
                return Ok((count, imm(c << shift, 64), "true".to_string()));
            }
            return Ok((count, "0".to_string(), "false".to_string()));
        }
        let total = if shift == 0 {
            count.clone()
        } else {
            self.val(&format!("shl i64 {count}, {shift}"))
        };
        let nonzero = self.val(&format!("icmp ne i64 {count}, 0"));
        let ok = if shift == 0 {
            nonzero
        } else {
            let fits = self.val(&format!(
                "icmp ule i64 {count}, {}",
                imm(u64::MAX >> shift, 64)
            ));
            self.val(&format!("and i1 {nonzero}, {fits}"))
        };
        Ok((count, total, ok))
    }

    /// Lowest address of a run of `total` bytes walked from `start` (DF set: downwards).
    /// Propagates bounded stack-pointer provenance when `total` is a small lift-time constant so
    /// stack-flat `rep movs`/`rep stos` fast paths trigger even when `DF` is loaded dynamically.
    fn run_low(&mut self, df: &str, start: &str, total: &str, bits: u32) -> String {
        if df == "false" {
            return start.to_string();
        }
        let span = self.val(&format!("sub i64 {total}, {}", bits / 8));
        let down = self.val(&format!("sub i64 {start}, {span}"));
        if let Some(span_c) = parse_const(&span, 64)
            && span_c <= STACK_FRAME_MAX_DISP as u64
        {
            self.propagate_stack_offset(start, &down, -(span_c as i64));
        }
        if df == "true" {
            down
        } else {
            let sel = self.val(&format!("select i1 {df}, i64 {down}, i64 {start}"));
            self.propagate_stack_join(&down, start, &sel);
            sel
        }
    }

    /// Final `rsi`/`rdi` adjustment of a bulk run: `±total`.
    fn run_delta(&mut self, df: &str, total: &str) -> String {
        if df == "false" {
            return total.to_string();
        }
        let neg = self.val(&format!("sub i64 0, {total}"));
        if df == "true" {
            neg
        } else {
            self.val(&format!("select i1 {df}, i64 {neg}, i64 {total}"))
        }
    }

    /// Flat host address `addr + base` reusing the function's hoisted `@__playgta6_guest_base`.
    fn bulk_flat_host(&mut self, addr: &str, base: GuestBase) -> String {
        match base {
            GuestBase::Constant(0) => addr.to_string(),
            GuestBase::Constant(c) => self.val_raw(&format!("add i64 {addr}, {}", imm(c, 64))),
            GuestBase::Symbol => {
                self.support.insert(Support::GuestBase);
                let base_val = if let Some(name) = &self.guest_base {
                    name.clone()
                } else {
                    let name = self.fresh_name();
                    self.guest_base = Some(name.clone());
                    name
                };
                if addr == "0" {
                    base_val
                } else {
                    self.val(&format!("add i64 {addr}, {base_val}"))
                }
            }
        }
    }

    /// Loads the window table delta for an in-window offset `rel` using the short-mask byte offset
    /// `(rel >>a 13) & -8` (`getelementptr i8`), matching `memory_access::window_offset`.
    fn bulk_window_delta(&mut self, rel: &str) -> String {
        self.support.insert(Support::Memory(Decl::WindowTable));
        let shifted = self.val(&format!("ashr i64 {rel}, {}", SLOT_SHIFT - 3));
        let offset = self.val(&format!("and i64 {shifted}, -8"));
        let entry = self.val(&format!(
            "getelementptr i8, ptr @{WINDOW_TABLE_SYMBOL}, i64 {offset}"
        ));
        self.val(&format!("load i64, ptr {entry}, align 8"))
    }

    /// Marks window slot `slot` dirty with check-before-atomic-store (`monotonic` load + `release`
    /// store when clean) and branches to `done`.
    fn bulk_window_mark_then_br(&mut self, slot: &str, done: &str) {
        self.support.insert(Support::Memory(Decl::WindowDirty));
        self.support.insert(Support::Atomics);
        let m = self.val(&format!(
            "getelementptr i8, ptr @{WINDOW_DIRTY_SYMBOL}, i64 {slot}"
        ));
        let cur = self.val(&format!("load atomic i8, ptr {m} monotonic, align 1"));
        let clean = self.val(&format!("icmp eq i8 {cur}, 0"));
        let set = self.new_label("gms");
        self.emit(&format!(
            "br i1 {clean}, label %{set}, label %{done}, {UNLIKELY}"
        ));
        self.start_block(&set);
        self.emit(&format!("store atomic i8 1, ptr {m} release, align 1"));
        self.emit(&format!("br label %{done}"));
    }

    /// Emits a tight counted loop storing `v` (`i{bits}`) to `count` contiguous elements at
    /// `dst_ptr` (`count >= 1`, no per-iteration guest translation or alloca traffic; LLVM
    /// auto-vectorizes this directly to AVX2 / Wasm128 stores).
    fn emit_contiguous_fill_loop(&mut self, dst_ptr: &str, v: &str, count: &str, bits: u32) {
        let pre = self.current_block.clone();
        let loop_lbl = self.new_label("rep_fill");
        let after = self.new_label("rep_fill_done");
        self.emit(&format!("br label %{loop_lbl}"));

        self.start_block(&loop_lbl);
        let idx = self.fresh_name();
        let idx_next = self.fresh_name();
        self.emit(&format!(
            "{idx} = phi i64 [ 0, %{pre} ], [ {idx_next}, %{loop_lbl} ]"
        ));
        let elem_ptr = self.val(&format!(
            "getelementptr i{bits}, ptr {dst_ptr}, i64 {idx}"
        ));
        self.emit(&format!("store i{bits} {v}, ptr {elem_ptr}, align 1"));
        self.emit(&format!("{idx_next} = add nuw i64 {idx}, 1"));
        let more = self.val(&format!("icmp ult i64 {idx_next}, {count}"));
        self.emit(&format!(
            "br i1 {more}, label %{loop_lbl}, label %{after}, {LIKELY}"
        ));
        self.start_block(&after);
    }

    /// Tests whether `[dst_low, dst_low + total)` (`total > 0`) is wrap-free and completely outside
    /// `[w.base, w.base + w.size)`. Returns `(flat_ok, no_wrap)`.
    fn bulk_window_flat_test(&mut self, dst_low: &str, total: &str, w: Window) -> (String, String) {
        self.support.insert(Support::Memory(Decl::WindowTable));
        let end_addr = self.val(&format!("add i64 {dst_low}, {total}"));
        let no_wrap = self.val(&format!("icmp ugt i64 {end_addr}, {dst_low}"));
        let win_end = imm(w.base.wrapping_add(w.size), 64);
        let below_end = self.val(&format!("icmp ult i64 {dst_low}, {win_end}"));
        let after_start = self.val(&format!("icmp ugt i64 {end_addr}, {}", imm(w.base, 64)));
        let touches = self.val(&format!("and i1 {below_end}, {after_start}"));
        let outside = self.val(&format!("xor i1 {touches}, true"));
        let flat_ok = self.val(&format!("and i1 {no_wrap}, {outside}"));
        (flat_ok, no_wrap)
    }

    /// Tests whether `[dst_low, dst_low + total)` (`total > 0`) fits inside a single 64 KiB slot of
    /// window `w`. Returns `(slot_ok, rel)`.
    fn bulk_window_single_slot_test(
        &mut self,
        dst_low: &str,
        total: &str,
        no_wrap: &str,
        w: Window,
    ) -> (String, String) {
        let rel = self.val(&format!("sub i64 {dst_low}, {}", imm(w.base, 64)));
        let in_win = self.val(&format!("icmp ult i64 {rel}, {}", imm(w.size, 64)));
        let off = self.val(&format!("and i64 {dst_low}, {}", SLOT_BYTES - 1));
        let rem = self.val(&format!("sub i64 {SLOT_BYTES}, {off}"));
        let fits_slot = self.val(&format!("icmp ule i64 {total}, {rem}"));
        let ok0 = self.val(&format!("and i1 {in_win}, {fits_slot}"));
        let slot_ok = self.val(&format!("and i1 {ok0}, {no_wrap}"));
        (slot_ok, rel)
    }

    /// Resolves one side (`addr_low`, byte length `total > 0`) of a `MemoryModel::Windowed(w)`
    /// bulk `rep movs` as either flat (outside `[w.base, w.base + w.size)` or `is_stack_flat_range`)
    /// or single-slot in-window (`bulk_window_single_slot_test` + `bulk_window_delta`), branching
    /// to `helper_blk` when the range wraps or straddles a 64 KiB slot boundary.
    ///
    /// Returns `(host_ptr, dirty_info)` where `dirty_info` is `Some((in_win, dst_slot))` only
    /// when `track_dirty` is true and the side is not statically stack-flat.
    fn resolve_bulk_window_side(
        &mut self,
        addr_low: &str,
        total: &str,
        w: Window,
        track_dirty: bool,
        helper_blk: &str,
    ) -> (String, Option<(String, String)>) {
        if self.is_stack_flat_range(addr_low, total, w) {
            let host = self.bulk_flat_host(addr_low, w.flat);
            let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
            return (ptr, None);
        }
        self.support.insert(Support::Memory(Decl::WindowTable));
        let end_addr = self.val(&format!("add i64 {addr_low}, {total}"));
        let wraps = self.val(&format!("icmp ule i64 {end_addr}, {addr_low}"));
        let win_end = imm(w.base.wrapping_add(w.size), 64);
        let below_end = self.val(&format!("icmp ult i64 {addr_low}, {win_end}"));
        let after_start = self.val(&format!("icmp ugt i64 {end_addr}, {}", imm(w.base, 64)));
        let touches = self.val(&format!("and i1 {below_end}, {after_start}"));
        let non_flat = self.val(&format!("or i1 {wraps}, {touches}"));
        let flat_host = self.bulk_flat_host(addr_low, w.flat);
        let pred = self.current_block.clone();
        let chk_blk = self.new_label("rep_mchk");
        let win_blk = self.new_label("rep_mwin");
        let join_blk = self.new_label("rep_mjoin");
        self.emit(&format!(
            "br i1 {non_flat}, label %{chk_blk}, label %{join_blk}, {UNLIKELY}"
        ));

        self.start_block(&chk_blk);
        // `total >= 1` is guaranteed by `bulk_length`; `total <= SLOT_BYTES - (addr_low & 65535)`
        // guarantees `[addr_low, addr_low + total)` stays inside one 64 KiB slot without wrapping.
        let rel = self.val(&format!("sub i64 {addr_low}, {}", imm(w.base, 64)));
        let in_win = self.val(&format!("icmp ult i64 {rel}, {}", imm(w.size, 64)));
        let off = self.val(&format!("and i64 {addr_low}, {}", SLOT_BYTES - 1));
        let rem = self.val(&format!("sub i64 {SLOT_BYTES}, {off}"));
        let fits_slot = self.val(&format!("icmp ule i64 {total}, {rem}"));
        let slot_ok = self.val(&format!("and i1 {in_win}, {fits_slot}"));
        self.emit(&format!(
            "br i1 {slot_ok}, label %{win_blk}, label %{helper_blk}, {LIKELY}"
        ));

        self.start_block(&win_blk);
        let delta_win = self.bulk_window_delta(&rel);
        let win_host = self.val(&format!("add i64 {addr_low}, {delta_win}"));
        let slot_win = if track_dirty {
            Some(self.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}")))
        } else {
            None
        };
        self.emit(&format!("br label %{join_blk}"));

        self.start_block(&join_blk);
        let host = self.val(&format!(
            "phi i64 [ {flat_host}, %{pred} ], [ {win_host}, %{win_blk} ]"
        ));
        let dirty = slot_win.map(|slot| {
            let in_win = self.val(&format!(
                "phi i1 [ false, %{pred} ], [ true, %{win_blk} ]"
            ));
            let dst_slot = self.val(&format!(
                "phi i64 [ 0, %{pred} ], [ {slot}, %{win_blk} ]"
            ));
            (in_win, dst_slot)
        });
        let ptr = self.val(&format!("inttoptr i64 {host} to ptr"));
        (ptr, dirty)
    }

    /// Translates a guest address `addr` whose access stays within a single 4 KiB page (and thus
    /// within a single 64 KiB slot for any 64 KiB-aligned window) once to a host `ptr`.
    fn translate_page_ptr(&mut self, addr: &str) -> String {
        match self.memory {
            MemoryModel::Base(base) => {
                let host = self.bulk_flat_host(addr, base);
                self.val(&format!("inttoptr i64 {host} to ptr"))
            }
            MemoryModel::Windowed(w) => {
                self.support.insert(Support::Memory(Decl::WindowTable));
                let rel = self.val(&format!("sub i64 {addr}, {}", imm(w.base, 64)));
                let in_win = self.val(&format!("icmp ult i64 {rel}, {}", imm(w.size, 64)));
                let flat_blk = self.new_label("rep_pflat");
                let win_blk = self.new_label("rep_pwin");
                let join_blk = self.new_label("rep_pjoin");
                self.emit(&format!(
                    "br i1 {in_win}, label %{win_blk}, label %{flat_blk}, {UNLIKELY}"
                ));

                self.start_block(&flat_blk);
                let host_flat = self.bulk_flat_host(addr, w.flat);
                self.emit(&format!("br label %{join_blk}"));

                self.start_block(&win_blk);
                let delta_win = self.bulk_window_delta(&rel);
                let host_win = self.val(&format!("add i64 {addr}, {delta_win}"));
                self.emit(&format!("br label %{join_blk}"));

                self.start_block(&join_blk);
                let host = self.val(&format!(
                    "phi i64 [ {host_flat}, %{flat_blk} ], [ {host_win}, %{win_blk} ]"
                ));
                self.val(&format!("inttoptr i64 {host} to ptr"))
            }
            MemoryModel::PageTable { .. } => unreachable!("caller gates PageTable out"),
        }
    }

    /// Vectorized Wasm64 SIMD128 lowering for `repe`/`repne scas{b,w,d,q}` and
    /// `repe`/`repne cmps{b,w,d,q}`:
    /// - When `DF == 0` under `MemoryModel::Base` or 64 KiB-aligned `MemoryModel::Windowed`,
    ///   scans/compares 16 bytes per iteration (`<16 x i8>`, `<8 x i16>`, `<4 x i32>`, `<2 x i64>`
    ///   with portable `bitcast <N x i1> to iN` -> Wasm64 `iNxM.bitmask` + `i32.ctz`), bounded to
    ///   each 4 KiB page so even `rcx = u64::MAX` (`strlen`/`wcslen`) never reads across a page or
    ///   64 KiB window slot boundary, and translates the window table at most once per 4 KiB page.
    /// - Both the SIMD128 path and the `DF == 1` / `PageTable` fallback compute all 6 x86 flags
    ///   (`CF PF AF ZF SF OF`) exactly once on exit from the final compared element pair, and keep
    ///   `rcx == 0` as a pure no-op preserving all registers, memory, and flags.
    fn rep_scan_or_cmp(
        &mut self,
        op: StringOp,
        bits: u32,
        repeat: Repeat,
        df: &str,
        init_count: &str,
        segment: Option<Register>,
    ) -> R<()> {
        let is_scas = op == StringOp::Scas;
        let k = bits / 8;
        let k_shift = k.trailing_zeros();
        let lanes = 16 / k;
        let lane_shift = lanes.trailing_zeros();
        // `repne` stops when elements are equal (`ZF = 1`); `repe` stops when unequal (`ZF = 0`).
        let stop_pred = if repeat == Repeat::WhileNotEqual {
            "eq"
        } else {
            "ne"
        };

        let done = self.new_label("rep_done");
        let count_nonzero = parse_const(init_count, 64).is_some_and(|c| c != 0);
        if !count_nonzero {
            let nz = self.new_label("rep_nz");
            let zero = self.val(&format!("icmp eq i64 {init_count}, 0"));
            self.emit(&format!(
                "br i1 {zero}, label %{done}, label %{nz}, {UNLIKELY}"
            ));
            self.start_block(&nz);
        }

        let can_simd = df != "true"
            && match self.memory {
                MemoryModel::Base(_) => true,
                MemoryModel::Windowed(w) => {
                    (w.base & (SLOT_BYTES - 1)) == 0 && (w.size & (SLOT_BYTES - 1)) == 0
                }
                MemoryModel::PageTable { .. } => false,
            };

        let head = self.new_label("rep_head");
        let needs_slow = !can_simd || df != "false";
        let slow_step = if can_simd {
            // `rep_head` is only entered when `df == true` (backward scan).
            (-i64::from(k)).to_string()
        } else {
            self.step_value(df, k)
        };

        if can_simd {
            let simd_entry = self.new_label("rep_simd");
            if needs_slow {
                self.emit(&format!(
                    "br i1 {df}, label %{head}, label %{simd_entry}, {UNLIKELY}"
                ));
            } else {
                self.emit(&format!("br label %{simd_entry}"));
            }

            self.start_block(&simd_entry);
            let rdi0 = self.load_gpr(RDI)?;
            let (needle_or_rsi0, src0, splat) = if is_scas {
                let (needle, _) = self.read_reg(accumulator(bits))?;
                let s0 = self.val(&format!(
                    "insertelement <{lanes} x i{bits}> poison, i{bits} {needle}, i32 0"
                ));
                let sp = self.val(&format!(
                    "shufflevector <{lanes} x i{bits}> {s0}, <{lanes} x i{bits}> poison, <{lanes} x i32> zeroinitializer"
                ));
                (needle, String::new(), sp)
            } else {
                let (rsi0, src0) = self.string_source(segment)?;
                (rsi0, src0, String::new())
            };
            let simd_pre = self.current_block.clone();

            let outer = self.new_label("rep_souter");
            let vec_setup = self.new_label("rep_vsetup");
            let vec_loop = self.new_label("rep_vloop");
            let vec_cont = self.new_label("rep_vcont");
            let vec_page_done = self.new_label("rep_vpdone");
            let vec_hit = self.new_label("rep_vhit");
            let vec_exhausted = self.new_label("rep_vexh");
            let scalar_step = self.new_label("rep_sstep");
            let scalar_latch = self.new_label("rep_slatch");
            let finish_cmp = self.new_label("rep_fcmp");
            self.emit(&format!("br label %{outer}"));

            // Outer per-4 KiB-page header (guaranteed `rem > 0`).
            self.start_block(&outer);
            let cur_rdi = self.fresh_name();
            let cur_rem = self.fresh_name();
            let cur_src = if is_scas {
                String::new()
            } else {
                self.fresh_name()
            };
            let s_rdi_next = self.fresh_name();
            let s_rem_next = self.fresh_name();
            let s_src_next = if is_scas {
                String::new()
            } else {
                self.fresh_name()
            };
            let v_rdi_next = self.fresh_name();
            let v_rem_next = self.fresh_name();
            let v_src_next = if is_scas {
                String::new()
            } else {
                self.fresh_name()
            };

            self.emit(&format!(
                "{cur_rdi} = phi i64 [ {rdi0}, %{simd_pre} ], [ {v_rdi_next}, %{vec_page_done} ], [ {s_rdi_next}, %{scalar_latch} ]"
            ));
            self.emit(&format!(
                "{cur_rem} = phi i64 [ {init_count}, %{simd_pre} ], [ {v_rem_next}, %{vec_page_done} ], [ {s_rem_next}, %{scalar_latch} ]"
            ));
            if !is_scas {
                self.emit(&format!(
                    "{cur_src} = phi i64 [ {src0}, %{simd_pre} ], [ {v_src_next}, %{vec_page_done} ], [ {s_src_next}, %{scalar_latch} ]"
                ));
            }

            let poff_d = self.val(&format!("and i64 {cur_rdi}, 4095"));
            let prem_d = self.val(&format!("sub i64 4096, {poff_d}"));
            let prem = if is_scas {
                prem_d
            } else {
                let poff_s = self.val(&format!("and i64 {cur_src}, 4095"));
                let prem_s = self.val(&format!("sub i64 4096, {poff_s}"));
                let s_lt_d = self.val(&format!("icmp ult i64 {prem_s}, {prem_d}"));
                self.val(&format!("select i1 {s_lt_d}, i64 {prem_s}, i64 {prem_d}"))
            };
            let pchunks = self.val(&format!("lshr i64 {prem}, 4"));
            let rchunks = self.val(&format!("lshr i64 {cur_rem}, {lane_shift}"));
            let use_r = self.val(&format!("icmp ult i64 {rchunks}, {pchunks}"));
            let chunks = self.val(&format!("select i1 {use_r}, i64 {rchunks}, i64 {pchunks}"));
            let has_vec = self.val(&format!("icmp ne i64 {chunks}, 0"));
            self.emit(&format!(
                "br i1 {has_vec}, label %{vec_setup}, label %{scalar_step}, {LIKELY}"
            ));

            // Translate guest VA(s) once per 4 KiB page.
            self.start_block(&vec_setup);
            let dptr0 = self.translate_page_ptr(&cur_rdi);
            let sptr0 = if is_scas {
                String::new()
            } else {
                self.translate_page_ptr(&cur_src)
            };
            let vec_pre = self.current_block.clone();
            self.emit(&format!("br label %{vec_loop}"));

            // Tight 16-byte Wasm64 SIMD128 loop.
            self.start_block(&vec_loop);
            let vi = self.fresh_name();
            let vi_next = self.fresh_name();
            let dp = self.fresh_name();
            let dp_next = self.fresh_name();
            let sp = if is_scas {
                String::new()
            } else {
                self.fresh_name()
            };
            let sp_next = if is_scas {
                String::new()
            } else {
                self.fresh_name()
            };
            self.emit(&format!(
                "{vi} = phi i64 [ 0, %{vec_pre} ], [ {vi_next}, %{vec_cont} ]"
            ));
            self.emit(&format!(
                "{dp} = phi ptr [ {dptr0}, %{vec_pre} ], [ {dp_next}, %{vec_cont} ]"
            ));
            if !is_scas {
                self.emit(&format!(
                    "{sp} = phi ptr [ {sptr0}, %{vec_pre} ], [ {sp_next}, %{vec_cont} ]"
                ));
            }
            let vec_b = self.val(&format!(
                "load <{lanes} x i{bits}>, ptr {dp}, align 1, !tbaa {TBAA_GUEST_TAG}"
            ));
            let vec_a = if is_scas {
                splat
            } else {
                self.val(&format!(
                    "load <{lanes} x i{bits}>, ptr {sp}, align 1, !tbaa {TBAA_GUEST_TAG}"
                ))
            };
            let vcmp = self.val(&format!(
                "icmp {stop_pred} <{lanes} x i{bits}> {vec_a}, {vec_b}"
            ));
            let vmask_raw = self.val(&format!("bitcast <{lanes} x i1> {vcmp} to i{lanes}"));
            let vmask = self.val(&format!("zext i{lanes} {vmask_raw} to i32"));
            let vhit = self.val(&format!("icmp ne i32 {vmask}, 0"));
            self.emit(&format!(
                "br i1 {vhit}, label %{vec_hit}, label %{vec_cont}, {UNLIKELY}"
            ));

            self.start_block(&vec_cont);
            self.emit(&format!("{vi_next} = add nuw i64 {vi}, 1"));
            self.emit(&format!("{dp_next} = getelementptr i8, ptr {dp}, i64 16"));
            if !is_scas {
                self.emit(&format!("{sp_next} = getelementptr i8, ptr {sp}, i64 16"));
            }
            let vmore = self.val(&format!("icmp ult i64 {vi_next}, {chunks}"));
            self.emit(&format!(
                "br i1 {vmore}, label %{vec_loop}, label %{vec_page_done}, {LIKELY}"
            ));

            self.start_block(&vec_page_done);
            let vbytes = self.val(&format!("shl i64 {chunks}, 4"));
            let velems = self.val(&format!("shl i64 {chunks}, {lane_shift}"));
            self.emit(&format!("{v_rdi_next} = add i64 {cur_rdi}, {vbytes}"));
            self.emit(&format!("{v_rem_next} = sub i64 {cur_rem}, {velems}"));
            if !is_scas {
                self.emit(&format!("{v_src_next} = add i64 {cur_src}, {vbytes}"));
            }
            let v_exhausted = self.val(&format!("icmp eq i64 {v_rem_next}, 0"));
            self.emit(&format!(
                "br i1 {v_exhausted}, label %{vec_exhausted}, label %{outer}"
            ));

            // Exhausted `rcx` right at the end of a SIMD chunk: last compared lane is `lanes - 1`.
            self.start_block(&vec_exhausted);
            let vexh_b = if is_scas && repeat == Repeat::WhileEqual {
                // Every lane matched `needle`.
                needle_or_rsi0.clone()
            } else {
                self.val(&format!(
                    "extractelement <{lanes} x i{bits}> {vec_b}, i32 {}",
                    lanes - 1
                ))
            };
            let vexh_a = if is_scas {
                String::new()
            } else {
                self.val(&format!(
                    "extractelement <{lanes} x i{bits}> {vec_a}, i32 {}",
                    lanes - 1
                ))
            };
            self.emit(&format!("br label %{finish_cmp}"));

            // Found stopping lane via `cttz.i32` on the SIMD bitmask.
            self.start_block(&vec_hit);
            self.support
                .insert(Support::BitIntrinsic(BitIntrinsic::Cttz, 32));
            let vtz = self.val(&format!("call i32 @llvm.cttz.i32(i32 {vmask}, i1 true)"));
            let vtz64 = self.val(&format!("zext i32 {vtz} to i64"));
            let vdone_prev = self.val(&format!("shl i64 {vi}, {lane_shift}"));
            let vdone_m1 = self.val(&format!("add i64 {vdone_prev}, {vtz64}"));
            let vdone = self.val(&format!("add i64 {vdone_m1}, 1"));
            let vhit_bytes = if k_shift == 0 {
                vdone.clone()
            } else {
                self.val(&format!("shl i64 {vdone}, {k_shift}"))
            };
            let vhit_rdi = self.val(&format!("add i64 {cur_rdi}, {vhit_bytes}"));
            let vhit_rcx = self.val(&format!("sub i64 {cur_rem}, {vdone}"));
            let vhit_b = if is_scas && repeat == Repeat::WhileNotEqual {
                // Stopping lane matched `needle`.
                needle_or_rsi0.clone()
            } else {
                self.val(&format!(
                    "extractelement <{lanes} x i{bits}> {vec_b}, i32 {vtz}"
                ))
            };
            let vhit_a = if is_scas {
                String::new()
            } else {
                self.val(&format!(
                    "extractelement <{lanes} x i{bits}> {vec_a}, i32 {vtz}"
                ))
            };
            self.emit(&format!("br label %{finish_cmp}"));

            // Scalar step for tail `< 16` bytes or the final `< 16` bytes before a 4 KiB page edge.
            self.start_block(&scalar_step);
            let sa = if is_scas {
                needle_or_rsi0.clone()
            } else {
                self.load_mem(&cur_src, bits)
            };
            let sb = self.load_mem(&cur_rdi, bits);
            self.emit(&format!("{s_rdi_next} = add i64 {cur_rdi}, {k}"));
            self.emit(&format!("{s_rem_next} = sub i64 {cur_rem}, 1"));
            if !is_scas {
                self.emit(&format!("{s_src_next} = add i64 {cur_src}, {k}"));
            }
            let s_hit = self.val(&format!("icmp {stop_pred} i{bits} {sa}, {sb}"));
            let s_zero = self.val(&format!("icmp eq i64 {s_rem_next}, 0"));
            let s_stop = self.val(&format!("or i1 {s_hit}, {s_zero}"));
            self.emit(&format!("br label %{scalar_latch}"));

            self.start_block(&scalar_latch);
            self.emit(&format!(
                "br i1 {s_stop}, label %{finish_cmp}, label %{outer}"
            ));

            // Single exit: write final registers and compute exact x86 flags once.
            self.start_block(&finish_cmp);
            let fin_rdi = self.val(&format!(
                "phi i64 [ {vhit_rdi}, %{vec_hit} ], [ {v_rdi_next}, %{vec_exhausted} ], [ {s_rdi_next}, %{scalar_latch} ]"
            ));
            let fin_rcx = self.val(&format!(
                "phi i64 [ {vhit_rcx}, %{vec_hit} ], [ 0, %{vec_exhausted} ], [ {s_rem_next}, %{scalar_latch} ]"
            ));
            let fin_b = self.val(&format!(
                "phi i{bits} [ {vhit_b}, %{vec_hit} ], [ {vexh_b}, %{vec_exhausted} ], [ {sb}, %{scalar_latch} ]"
            ));
            let fin_a = if is_scas {
                needle_or_rsi0
            } else {
                let fa = self.val(&format!(
                    "phi i{bits} [ {vhit_a}, %{vec_hit} ], [ {vexh_a}, %{vec_exhausted} ], [ {sa}, %{scalar_latch} ]"
                ));
                let done_bytes = self.val(&format!("sub i64 {fin_rdi}, {rdi0}"));
                let fin_rsi = self.val(&format!("add i64 {needle_or_rsi0}, {done_bytes}"));
                self.store_gpr(RSI, &fin_rsi)?;
                fa
            };
            self.store_gpr(RDI, &fin_rdi)?;
            self.store_gpr(RCX, &fin_rcx)?;
            self.alu_value(Alu::Cmp, &fin_a, &fin_b, bits);
            self.emit(&format!("br label %{done}"));
        } else {
            self.emit(&format!("br label %{head}"));
        }

        if needs_slow {
            // Exact deferred-flag do-while loop for `DF == 1` or `PageTable` (entered with `rcx != 0`):
            // computes only the loop-termination comparison per element, then materializes all 6 x86
            // flags once on exit from the last compared pair.
            let cmp_done = self.new_label("rep_cmp_done");
            self.start_block(&head);
            let cur_rcx = self.load_gpr(RCX)?;
            let (a, b) = if is_scas {
                let (acc_v, _) = self.read_reg(accumulator(bits))?;
                let rdi = self.load_gpr(RDI)?;
                let b = self.load_mem(&rdi, bits);
                self.advance(RDI, &rdi, &slow_step)?;
                (acc_v, b)
            } else {
                let (rsi, src) = self.string_source(segment)?;
                let rdi = self.load_gpr(RDI)?;
                let a = self.load_mem(&src, bits);
                let b = self.load_mem(&rdi, bits);
                self.advance(RSI, &rsi, &slow_step)?;
                self.advance(RDI, &rdi, &slow_step)?;
                (a, b)
            };
            let next_rcx = self.val(&format!("sub i64 {cur_rcx}, 1"));
            self.store_gpr(RCX, &next_rcx)?;
            let hit = self.val(&format!("icmp {stop_pred} i{bits} {a}, {b}"));
            let zero = self.val(&format!("icmp eq i64 {next_rcx}, 0"));
            let stop = self.val(&format!("or i1 {hit}, {zero}"));
            self.emit(&format!("br i1 {stop}, label %{cmp_done}, label %{head}"));

            self.start_block(&cmp_done);
            self.alu_value(Alu::Cmp, &a, &b, bits);
            self.emit(&format!("br label %{done}"));
        }

        self.start_block(&done);
        Ok(())
    }

    /// `rep movs` bulk path: `memmove` when the element loop provably equals it, i.e. the
    /// destination does not start strictly inside the not-yet-copied part of the source:
    /// forward (DF = 0) `(dst - src) mod 2^64 >= n`, backward `(src - dst) mod 2^64 >= n`.
    fn rep_movs_bulk(
        &mut self,
        bits: u32,
        df: &str,
        segment: Option<Register>,
        slow: &str,
        done: &str,
    ) -> R<bool> {
        let (_, total, ok) = self.bulk_length(bits)?;
        if ok == "false" {
            self.emit(&format!("br label %{slow}"));
            return Ok(true);
        }
        let (rsi, src) = self.string_source(segment)?;
        let rdi = self.load_gpr(RDI)?;
        let gap = if df == "false" {
            self.val(&format!("sub i64 {rdi}, {src}"))
        } else if df == "true" {
            self.val(&format!("sub i64 {src}, {rdi}"))
        } else {
            let forward_gap = self.val(&format!("sub i64 {rdi}, {src}"));
            let backward_gap = self.val(&format!("sub i64 {src}, {rdi}"));
            self.val(&format!(
                "select i1 {df}, i64 {backward_gap}, i64 {forward_gap}"
            ))
        };
        let apart = self.val(&format!("icmp uge i64 {gap}, {total}"));
        let ok = if ok == "true" {
            apart
        } else {
            self.val(&format!("and i1 {ok}, {apart}"))
        };
        let fast = self.new_label("rep_bulk");
        self.emit(&format!(
            "br i1 {ok}, label %{fast}, label %{slow}, {LIKELY}"
        ));

        self.start_block(&fast);
        let src_low = self.run_low(df, &src, &total, bits);
        let dst_low = self.run_low(df, &rdi, &total, bits);
        match self.memory {
            MemoryModel::Windowed(w)
                if self.is_stack_flat_range(&dst_low, &total, w)
                    && self.is_stack_flat_range(&src_low, &total, w) =>
            {
                let src_host = self.bulk_flat_host(&src_low, w.flat);
                let dst_host = self.bulk_flat_host(&dst_low, w.flat);
                let src_ptr = self.val(&format!("inttoptr i64 {src_host} to ptr"));
                let dst_ptr = self.val(&format!("inttoptr i64 {dst_host} to ptr"));
                self.support.insert(Support::Memmove);
                self.emit(&format!(
                    "call void @llvm.memmove.p0.p0.i64(ptr align 1 {dst_ptr}, ptr align 1 {src_ptr}, i64 {total}, i1 false)"
                ));
            }
            MemoryModel::Windowed(w)
                if w.check != WindowCheck::Outline
                    && (w.base & (SLOT_BYTES - 1)) == 0
                    && (w.size & (SLOT_BYTES - 1)) == 0 =>
            {
                let helper_blk = self.new_label("rep_mmhlp");
                let finish = self.new_label("rep_mmfin");
                let (src_ptr, _) =
                    self.resolve_bulk_window_side(&src_low, &total, w, false, &helper_blk);
                let (dst_ptr, dst_dirty) =
                    self.resolve_bulk_window_side(&dst_low, &total, w, true, &helper_blk);
                self.support.insert(Support::Memmove);
                self.emit(&format!(
                    "call void @llvm.memmove.p0.p0.i64(ptr align 1 {dst_ptr}, ptr align 1 {src_ptr}, i64 {total}, i1 false)"
                ));
                if let Some((dst_in_win, dst_slot)) = dst_dirty {
                    let mark_blk = self.new_label("rep_mmdirty");
                    self.emit(&format!(
                        "br i1 {dst_in_win}, label %{mark_blk}, label %{finish}, {UNLIKELY}"
                    ));
                    self.start_block(&mark_blk);
                    self.bulk_window_mark_then_br(&dst_slot, &finish);
                } else {
                    self.emit(&format!("br label %{finish}"));
                }

                self.start_block(&helper_blk);
                self.support.insert(Support::Memory(Decl::Memmove));
                self.emit(&format!(
                    "call void @{HELPER_GUEST_MEMMOVE}(i64 {dst_low}, i64 {src_low}, i64 {total})"
                ));
                self.emit(&format!("br label %{finish}"));
                self.start_block(&finish);
            }
            _ => {
                if !self.guest_memmove(&dst_low, &src_low, &total)? {
                    let src_ptr = self.guest_ptr(&src_low);
                    let dst_ptr = self.guest_ptr(&dst_low);
                    self.support.insert(Support::Memmove);
                    self.emit(&format!(
                        "call void @llvm.memmove.p0.p0.i64(ptr align 1 {dst_ptr}, ptr align 1 {src_ptr}, i64 {total}, i1 false)"
                    ));
                }
            }
        }
        let delta = self.run_delta(df, &total);
        self.advance(RSI, &rsi, &delta)?;
        self.advance(RDI, &rdi, &delta)?;
        self.store_gpr(RCX, "0")?;
        self.emit(&format!("br label %{done}"));
        Ok(true)
    }

    /// `rep stos` bulk paths:
    /// 1. Byte-splatted fills (`stosb`, zero-fill `xor eax, eax; rep stosq`, or any repeated byte)
    ///    emit native `@llvm.memset.p0.i64` for flat memory AND single-slot in-window ranges
    ///    (with atomic dirty-bit marking), falling back to `@__playgta6_guest_memset` for
    ///    multi-slot window straddles and page-table models.
    /// 2. Non-splat multi-byte fills (`stosw`/`stosd`/`stosq`) emit a tight contiguous SSA
    ///    pointer-incrementing fill loop for flat memory and single-slot in-window ranges (with
    ///    atomic dirty-bit marking), falling back to the exact scalar loop on multi-slot straddles
    ///    or page-table models.
    ///
    /// Returns `true` if any emitted branch can reach `slow`.
    fn rep_stos_bulk(&mut self, bits: u32, df: &str, slow: &str, done: &str) -> R<bool> {
        let (count, total, ok) = self.bulk_length(bits)?;
        if ok == "false" {
            self.emit(&format!("br label %{slow}"));
            return Ok(true);
        }
        let (v, _) = self.read_reg(accumulator(bits))?;
        let rdi = self.load_gpr(RDI)?;
        let static_splat = parse_const(&v, bits).map(|c| const_byte_splat(c, bits));

        let emit_memset_fast = |l: &mut Self, byte: &str| -> R<()> {
            let dst_low = l.run_low(df, &rdi, &total, bits);
            match l.memory {
                MemoryModel::Windowed(w) if l.is_stack_flat_range(&dst_low, &total, w) => {
                    let host = l.bulk_flat_host(&dst_low, w.flat);
                    let dst_ptr = l.val(&format!("inttoptr i64 {host} to ptr"));
                    l.support.insert(Support::Memset);
                    l.emit(&format!(
                        "call void @llvm.memset.p0.i64(ptr align 1 {dst_ptr}, i8 {byte}, i64 {total}, i1 false)"
                    ));
                }
                MemoryModel::Windowed(w) => {
                    let (flat_ok, no_wrap) = l.bulk_window_flat_test(&dst_low, &total, w);
                    let flat_blk = l.new_label("rep_mflat");
                    let non_flat = l.new_label("rep_mwin_chk");
                    let win_blk = l.new_label("rep_mwin");
                    let helper_blk = l.new_label("rep_mhlp");
                    let finish = l.new_label("rep_mfin");
                    l.emit(&format!(
                        "br i1 {flat_ok}, label %{flat_blk}, label %{non_flat}, {LIKELY}"
                    ));

                    l.start_block(&flat_blk);
                    let host = l.bulk_flat_host(&dst_low, w.flat);
                    let dst_ptr = l.val(&format!("inttoptr i64 {host} to ptr"));
                    l.support.insert(Support::Memset);
                    l.emit(&format!(
                        "call void @llvm.memset.p0.i64(ptr align 1 {dst_ptr}, i8 {byte}, i64 {total}, i1 false)"
                    ));
                    l.emit(&format!("br label %{finish}"));

                    l.start_block(&non_flat);
                    let (slot_ok, rel) =
                        l.bulk_window_single_slot_test(&dst_low, &total, &no_wrap, w);
                    l.emit(&format!(
                        "br i1 {slot_ok}, label %{win_blk}, label %{helper_blk}, {LIKELY}"
                    ));

                    l.start_block(&win_blk);
                    let slot = l.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}"));
                    let delta_win = l.bulk_window_delta(&rel);
                    let host_win = l.val(&format!("add i64 {dst_low}, {delta_win}"));
                    let ptr_win = l.val(&format!("inttoptr i64 {host_win} to ptr"));
                    l.support.insert(Support::Memset);
                    l.emit(&format!(
                        "call void @llvm.memset.p0.i64(ptr align 1 {ptr_win}, i8 {byte}, i64 {total}, i1 false)"
                    ));
                    l.bulk_window_mark_then_br(&slot, &finish);

                    l.start_block(&helper_blk);
                    l.support.insert(Support::Memory(Decl::Memset));
                    l.emit(&format!(
                        "call void @{HELPER_GUEST_MEMSET}(i64 {dst_low}, i8 {byte}, i64 {total})"
                    ));
                    l.emit(&format!("br label %{finish}"));

                    l.start_block(&finish);
                }
                _ => {
                    if !l.guest_memset(&dst_low, byte, &total)? {
                        let dst_ptr = l.guest_ptr(&dst_low);
                        l.support.insert(Support::Memset);
                        l.emit(&format!(
                            "call void @llvm.memset.p0.i64(ptr align 1 {dst_ptr}, i8 {byte}, i64 {total}, i1 false)"
                        ));
                    }
                }
            }
            let delta = l.run_delta(df, &total);
            l.advance(RDI, &rdi, &delta)?;
            l.store_gpr(RCX, "0")?;
            l.emit(&format!("br label %{done}"));
            Ok(())
        };

        let emit_fill_fast = |l: &mut Self| -> R<bool> {
            let dst_low = l.run_low(df, &rdi, &total, bits);
            match l.memory {
                MemoryModel::Base(_) => {
                    let dst_ptr = l.guest_ptr(&dst_low);
                    l.emit_contiguous_fill_loop(&dst_ptr, &v, &count, bits);
                    let delta = l.run_delta(df, &total);
                    l.advance(RDI, &rdi, &delta)?;
                    l.store_gpr(RCX, "0")?;
                    l.emit(&format!("br label %{done}"));
                    Ok(false)
                }
                MemoryModel::Windowed(w) if l.is_stack_flat_range(&dst_low, &total, w) => {
                    let host = l.bulk_flat_host(&dst_low, w.flat);
                    let dst_ptr = l.val(&format!("inttoptr i64 {host} to ptr"));
                    l.emit_contiguous_fill_loop(&dst_ptr, &v, &count, bits);
                    let delta = l.run_delta(df, &total);
                    l.advance(RDI, &rdi, &delta)?;
                    l.store_gpr(RCX, "0")?;
                    l.emit(&format!("br label %{done}"));
                    Ok(false)
                }
                MemoryModel::Windowed(w) => {
                    let (flat_ok, no_wrap) = l.bulk_window_flat_test(&dst_low, &total, w);
                    let flat_blk = l.new_label("rep_fflat");
                    let non_flat = l.new_label("rep_fwin_chk");
                    let win_blk = l.new_label("rep_fwin");
                    let finish = l.new_label("rep_ffin");
                    l.emit(&format!(
                        "br i1 {flat_ok}, label %{flat_blk}, label %{non_flat}, {LIKELY}"
                    ));

                    l.start_block(&flat_blk);
                    let host = l.bulk_flat_host(&dst_low, w.flat);
                    let dst_ptr = l.val(&format!("inttoptr i64 {host} to ptr"));
                    l.emit_contiguous_fill_loop(&dst_ptr, &v, &count, bits);
                    l.emit(&format!("br label %{finish}"));

                    l.start_block(&non_flat);
                    let (slot_ok, rel) =
                        l.bulk_window_single_slot_test(&dst_low, &total, &no_wrap, w);
                    l.emit(&format!(
                        "br i1 {slot_ok}, label %{win_blk}, label %{slow}, {LIKELY}"
                    ));

                    l.start_block(&win_blk);
                    let slot = l.val(&format!("lshr i64 {rel}, {SLOT_SHIFT}"));
                    let delta_win = l.bulk_window_delta(&rel);
                    let host_win = l.val(&format!("add i64 {dst_low}, {delta_win}"));
                    let ptr_win = l.val(&format!("inttoptr i64 {host_win} to ptr"));
                    l.emit_contiguous_fill_loop(&ptr_win, &v, &count, bits);
                    l.bulk_window_mark_then_br(&slot, &finish);

                    l.start_block(&finish);
                    let delta = l.run_delta(df, &total);
                    l.advance(RDI, &rdi, &delta)?;
                    l.store_gpr(RCX, "0")?;
                    l.emit(&format!("br label %{done}"));
                    Ok(true)
                }
                MemoryModel::PageTable { .. } => {
                    l.emit(&format!("br label %{slow}"));
                    Ok(true)
                }
            }
        };

        // 1. Always-byte (`stosb`) or compile-time constant byte-splat (e.g. `xor eax, eax; rep stosq`).
        if bits == 8 {
            let fast = self.new_label("rep_bulk");
            let branched_slow = ok != "true";
            if !branched_slow {
                self.emit(&format!("br label %{fast}"));
            } else {
                self.emit(&format!(
                    "br i1 {ok}, label %{fast}, label %{slow}, {LIKELY}"
                ));
            }
            self.start_block(&fast);
            emit_memset_fast(self, &v)?;
            return Ok(branched_slow);
        }
        if let Some(Some(b)) = static_splat {
            let fast = self.new_label("rep_bulk");
            let branched_slow = ok != "true";
            if !branched_slow {
                self.emit(&format!("br label %{fast}"));
            } else {
                self.emit(&format!(
                    "br i1 {ok}, label %{fast}, label %{slow}, {LIKELY}"
                ));
            }
            self.start_block(&fast);
            let byte = imm(u64::from(b), 8);
            emit_memset_fast(self, &byte)?;
            return Ok(branched_slow);
        }
        // 2. Compile-time constant non-splat multi-byte value (e.g. `mov eax, 0x3F800000; rep stosd`).
        if let Some(None) = static_splat {
            if matches!(self.memory, MemoryModel::PageTable { .. }) {
                self.emit(&format!("br label %{slow}"));
                return Ok(true);
            }
            let fast = self.new_label("rep_bulk_fill");
            let branched_slow = ok != "true";
            if !branched_slow {
                self.emit(&format!("br label %{fast}"));
            } else {
                self.emit(&format!(
                    "br i1 {ok}, label %{fast}, label %{slow}, {LIKELY}"
                ));
            }
            self.start_block(&fast);
            let fill_slow = emit_fill_fast(self)?;
            return Ok(branched_slow || fill_slow);
        }
        // 3. Dynamic multi-byte value: dispatch byte-splats to `@llvm.memset` and non-splat fills
        //    to the tight contiguous fill loop (or scalar loop under PageTable).
        let byte = self.val(&format!("trunc i{bits} {v} to i8"));
        let splat = imm(mask_bytes(bits), bits);
        let wide = self.val(&format!("zext i8 {byte} to i{bits}"));
        let repeated = self.val(&format!("mul i{bits} {wide}, {splat}"));
        let same = self.val(&format!("icmp eq i{bits} {repeated}, {v}"));
        if matches!(self.memory, MemoryModel::PageTable { .. }) {
            let cond = if ok == "true" {
                same
            } else {
                self.val(&format!("and i1 {ok}, {same}"))
            };
            let fast = self.new_label("rep_bulk");
            self.emit(&format!(
                "br i1 {cond}, label %{fast}, label %{slow}, {LIKELY}"
            ));
            self.start_block(&fast);
            emit_memset_fast(self, &byte)?;
            return Ok(true);
        }
        let dispatch = self.new_label("rep_stos_kind");
        let branched_slow = ok != "true";
        if !branched_slow {
            self.emit(&format!("br label %{dispatch}"));
        } else {
            self.emit(&format!(
                "br i1 {ok}, label %{dispatch}, label %{slow}, {LIKELY}"
            ));
        }
        self.start_block(&dispatch);
        let fast_memset = self.new_label("rep_bulk");
        let fast_fill = self.new_label("rep_bulk_fill");
        self.emit(&format!(
            "br i1 {same}, label %{fast_memset}, label %{fast_fill}"
        ));
        self.start_block(&fast_memset);
        emit_memset_fast(self, &byte)?;
        self.start_block(&fast_fill);
        let fill_slow = emit_fill_fast(self)?;
        Ok(branched_slow || fill_slow)
    }
}

/// `0x0101...01` with `bits / 8` bytes.
fn mask_bytes(bits: u32) -> u64 {
    (0..bits / 8).fold(0u64, |acc, i| acc | (1u64 << (8 * i)))
}

/// Returns `Some(b)` if `val`'s low `bits` bits consist of `b` repeated in every byte.
fn const_byte_splat(val: u64, bits: u32) -> Option<u8> {
    let b = val as u8;
    let rep = u64::from(b).wrapping_mul(mask_bytes(bits));
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    ((val & mask) == (rep & mask)).then_some(b)
}

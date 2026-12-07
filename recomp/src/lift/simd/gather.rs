//! AVX2 vector gather instructions (`vgather*` / `vpgather*`, VSIB addressing).
//!
//! All eight mnemonics in both 128-bit and 256-bit VEX encodings are supported:
//! - 32-bit data, 32-bit signed indices: `vgatherdps`, `vpgatherdd` (4 / 8 elements);
//! - 64-bit data, 32-bit signed indices: `vgatherdpd`, `vpgatherdq` (2 / 4 elements; index is
//!   always `xmm`);
//! - 32-bit data, 64-bit signed indices: `vgatherqps`, `vpgatherqd` (2 / 4 elements; destination
//!   and mask are always `xmm`, and the 128-bit form zeroes destination bits 64..127);
//! - 64-bit data, 64-bit signed indices: `vgatherqpd`, `vpgatherqq` (2 / 4 elements).
//!
//! Architectural rules preserved:
//! - Overlapping destination, index, or mask register numbers raise `#UD` on hardware and are
//!   rejected via `unsupported` (`__playgta6_unimplemented`).
//! - Masked-out elements (`mask[i]` sign bit == 0) never touch memory (cannot fault) and preserve
//!   the prior destination element (except `vgatherqps`/`vpgatherqd` 128-bit upper 64 bits, which
//!   are always zeroed).
//! - On completion, the entire 256-bit mask register is zeroed, and VEX-128 destinations zero
//!   bits 128..255 (`ymmh`).

use iced_x86::{EncodingKind, Instruction, Mnemonic, OpKind, Register};

use super::super::{FunctionLifter, R, imm, unsupported};
use super::{Elem, Intr, Ty, is_all_ones_vec};

/// Element geometry of an AVX2 gather instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GatherSpec {
    /// Loaded element type (`I32` or `I64`; integer view preserves NaN bit patterns).
    data: Elem,
    /// VSIB index element type (`I32` signed-extended to 64 bits, or `I64`).
    index: Elem,
}

fn spec(m: Mnemonic) -> Option<GatherSpec> {
    use Elem::{I32, I64};
    use Mnemonic as M;
    Some(match m {
        M::Vgatherdps | M::Vpgatherdd => GatherSpec {
            data: I32,
            index: I32,
        },
        M::Vgatherdpd | M::Vpgatherdq => GatherSpec {
            data: I64,
            index: I32,
        },
        M::Vgatherqps | M::Vpgatherqd => GatherSpec {
            data: I32,
            index: I64,
        },
        M::Vgatherqpd | M::Vpgatherqq => GatherSpec {
            data: I64,
            index: I64,
        },
        _ => return None,
    })
}

/// Whether `m` is one of the eight AVX2 gather mnemonics.
pub(in crate::lift) fn is_gather(m: Mnemonic) -> bool {
    spec(m).is_some()
}

/// Whether `ins` is a valid VEX-encoded AVX2 gather with distinct destination, index and mask
/// registers (`0..15`) and a supported base register (`None`, `gpr64`, or `gpr32`).
pub(super) fn is_valid_gather(ins: &Instruction) -> bool {
    if !is_gather(ins.mnemonic())
        || ins.encoding() != EncodingKind::VEX
        || !ins.is_vsib()
        || ins.op_count() != 3
        || ins.op_kind(0) != OpKind::Register
        || ins.op_kind(1) != OpKind::Memory
        || ins.op_kind(2) != OpKind::Register
    {
        return false;
    }
    let dst = ins.op_register(0);
    let idx = ins.memory_index();
    let mask = ins.op_register(2);
    let vec_ok = |r: Register| (r.is_xmm() || r.is_ymm()) && r.number() < 16;
    if !(vec_ok(dst) && vec_ok(idx) && vec_ok(mask)) {
        return false;
    }
    if dst.number() == idx.number()
        || dst.number() == mask.number()
        || idx.number() == mask.number()
    {
        return false;
    }
    let base = ins.memory_base();
    base == Register::None || base.is_gpr64() || base.is_gpr32()
}

impl FunctionLifter<'_> {
    /// Lifts any of the eight VEX-encoded AVX2 gather instructions (128- or 256-bit).
    pub(super) fn lift_gather(&mut self, ins: &Instruction) -> R<()> {
        let Some(g) = spec(ins.mnemonic()) else {
            return unsupported("internal: non-gather instruction");
        };
        if ins.encoding() != EncodingKind::VEX || !ins.is_vsib() || ins.op_count() != 3 {
            return unsupported("gather encoding is not supported");
        }
        let dst = ins.op_register(0);
        let idx = ins.memory_index();
        let mask_reg = ins.op_register(2);
        if dst.number() == idx.number()
            || dst.number() == mask_reg.number()
            || idx.number() == mask_reg.number()
        {
            return unsupported(
                "gather with overlapping destination, index, or mask register (#UD)",
            );
        }
        let base = ins.memory_base();
        if !(base == Register::None || base.is_gpr64() || base.is_gpr32()) {
            return unsupported(format!("gather memory base register {base:?}"));
        }
        let addr32 = base.is_gpr32();
        let disp = ins.memory_displacement64();
        let scale_shift = ins.memory_index_scale().trailing_zeros();
        let seg = ins.memory_segment();

        // Compute `base + disp` once in the dominating entry block.
        let base_plus_disp = if base == Register::None {
            imm(disp, 64)
        } else {
            let b = self.read_addr_reg(base)?;
            if disp != 0 {
                self.val(&format!("add i64 {b}, {}", imm(disp, 64)))
            } else {
                b
            }
        };

        // Determine element count and register half geometry.
        // - `vgatherqps`/`vpgatherqd`: dst/mask are always XMM; count = 2 (xmm idx) or 4 (ymm idx).
        // - `vgatherdpd`/`vpgatherdq`: idx is always XMM; count = 2 (xmm dst) or 4 (ymm dst).
        // - `vgatherdps`/`vpgatherdd`: count = 4 (xmm) or 8 (ymm).
        // - `vgatherqpd`/`vpgatherqq`: count = 2 (xmm) or 4 (ymm).
        let q_to_d = g.data == Elem::I32 && g.index == Elem::I64;
        let count: u32 = if q_to_d {
            if idx.is_ymm() { 4 } else { 2 }
        } else if dst.is_ymm() {
            2 * g.data.lanes()
        } else {
            g.data.lanes()
        };
        let dst_halves_n: u32 = if dst.is_ymm() { 2 } else { 1 };
        let idx_halves_n: u32 = if idx.is_ymm() { 2 } else { 1 };

        enum GatherMask {
            Zero,
            AllOnes,
            Dynamic(String),
        }

        // Pre-read mask bitmasks and any needed dst/index halves in the dominating entry block
        // before branching. Halves with a statically all-ones mask overwrite every active lane
        // (and zero inactive upper lanes on 128-bit `vgatherqps`/`vpgatherqd`), so `dst` is dead.
        let mut mask_halves = Vec::with_capacity(dst_halves_n as usize);
        let mut dst_halves: Vec<Option<String>> = Vec::with_capacity(dst_halves_n as usize);
        for h in 0..dst_halves_n {
            let mh = self.xget_half(mask_reg, h, g.data)?;
            let gm = if mh == "zeroinitializer" {
                GatherMask::Zero
            } else if is_all_ones_vec(&mh) {
                GatherMask::AllOnes
            } else {
                GatherMask::Dynamic(self.intr(Intr::Bitmask, Ty::v(g.data), &[&mh]))
            };
            if matches!(gm, GatherMask::AllOnes) {
                dst_halves.push(None);
            } else {
                dst_halves.push(Some(self.xget_half(dst, h, g.data)?));
            }
            mask_halves.push(gm);
        }
        let any_active = mask_halves
            .iter()
            .any(|m| !matches!(m, GatherMask::Zero));
        let mut idx_halves = Vec::with_capacity(if any_active { idx_halves_n as usize } else { 0 });
        if any_active {
            for h in 0..idx_halves_n {
                idx_halves.push(self.xget_half(idx, h, g.index)?);
            }
        }

        let lanes_per_dst_half = g.data.lanes();
        let lanes_per_idx_half = g.index.lanes();
        let vt = Ty::v(g.data).ir();
        let idx_vt = Ty::v(g.index).ir();
        let st = g.data.scalar();
        let bytes = u64::from(g.data.bits() / 8);

        let mut out_halves = Vec::with_capacity(dst_halves_n as usize);
        for h in 0..dst_halves_n {
            let active_lanes = (count - h * lanes_per_dst_half).min(lanes_per_dst_half);
            match &mask_halves[h as usize] {
                GatherMask::Zero => {
                    // Known-zero mask half: no memory accesses; preserve active lanes and zero any
                    // inactive upper lanes (`vgatherqps`/`vpgatherqd` 128-bit zeroes lanes 2..3).
                    let dst_h = dst_halves[h as usize].as_deref().unwrap();
                    let out_h = if dst_h == "zeroinitializer" {
                        "zeroinitializer".to_string()
                    } else if active_lanes < lanes_per_dst_half {
                        self.shuffle(dst_h, "zeroinitializer", Elem::I32, &[0, 1, 4, 4])
                    } else {
                        dst_h.to_string()
                    };
                    out_halves.push(out_h);
                }
                GatherMask::AllOnes => {
                    // Known-all-ones mask half (dominant `vpcmpeqd mask, mask, mask; vgather*`
                    // idiom): emit straight-line loads with zero per-lane branch diamonds or phis.
                    let mut acc = if active_lanes < lanes_per_dst_half {
                        "zeroinitializer".to_string()
                    } else {
                        "poison".to_string()
                    };
                    for l in 0..active_lanes {
                        let elem_idx = h * lanes_per_dst_half + l;
                        let ih = (elem_idx / lanes_per_idx_half) as usize;
                        let il = elem_idx % lanes_per_idx_half;
                        let loaded = self.gather_load_lane(
                            &idx_halves[ih],
                            il,
                            g.index,
                            &idx_vt,
                            scale_shift,
                            &base_plus_disp,
                            addr32,
                            seg,
                            st,
                            bytes,
                        );
                        acc = self.val(&format!("insertelement {vt} {acc}, {st} {loaded}, i32 {l}"));
                    }
                    out_halves.push(acc);
                }
                GatherMask::Dynamic(bm) => {
                    let dst_h = dst_halves[h as usize].as_deref().unwrap();
                    let mut acc = if active_lanes < lanes_per_dst_half {
                        "zeroinitializer".to_string()
                    } else {
                        "poison".to_string()
                    };
                    for l in 0..active_lanes {
                        let elem_idx = h * lanes_per_dst_half + l;
                        let ih = (elem_idx / lanes_per_idx_half) as usize;
                        let il = elem_idx % lanes_per_idx_half;

                        let old_lane = if dst_h == "zeroinitializer" {
                            "0".to_string()
                        } else {
                            self.val(&format!("extractelement {vt} {dst_h}, i32 {l}"))
                        };
                        let cond = if l == 0 {
                            self.val(&format!("trunc i32 {bm} to i1"))
                        } else {
                            let bit = self.val(&format!("and i32 {bm}, {}", 1u32 << l));
                            self.val(&format!("icmp ne i32 {bit}, 0"))
                        };
                        let pre = self.current_block.clone();
                        let act = self.new_label("gact");
                        let cont = self.new_label("gcont");
                        self.emit(&format!("br i1 {cond}, label %{act}, label %{cont}"));

                        self.start_block(&act);
                        let loaded = self.gather_load_lane(
                            &idx_halves[ih],
                            il,
                            g.index,
                            &idx_vt,
                            scale_shift,
                            &base_plus_disp,
                            addr32,
                            seg,
                            st,
                            bytes,
                        );
                        let from = self.current_block.clone();
                        self.emit(&format!("br label %{cont}"));

                        self.start_block(&cont);
                        let merged = self.val(&format!(
                            "phi {st} [ {loaded}, %{from} ], [ {old_lane}, %{pre} ]"
                        ));
                        acc = self.val(&format!("insertelement {vt} {acc}, {st} {merged}, i32 {l}"));
                    }
                    out_halves.push(acc);
                }
            }
        }

        // Write destination halves (VEX-128 `ymmh(dst)` zeroing follows in `lift_simd`).
        if dst.is_ymm() {
            self.set_halves(dst, &out_halves[0], Some(&out_halves[1]), g.data)?;
        } else {
            self.xset_half(dst, 0, &out_halves[0], g.data)?;
        }
        // Always zero the entire 256-bit mask register on completion.
        let mask_ymm = Register::YMM0 + mask_reg.number() as u32;
        self.xset_half(mask_ymm, 0, "zeroinitializer", Elem::I64)?;
        self.xset_half(mask_ymm, 1, "zeroinitializer", Elem::I64)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_load_lane(
        &mut self,
        idx_h: &str,
        il: u32,
        index_elem: Elem,
        idx_vt: &str,
        scale_shift: u32,
        base_plus_disp: &str,
        addr32: bool,
        seg: Register,
        st: &str,
        bytes: u64,
    ) -> String {
        let idx64 = if idx_h == "zeroinitializer" {
            "0".to_string()
        } else if index_elem == Elem::I32 {
            let raw = self.val(&format!("extractelement {idx_vt} {idx_h}, i32 {il}"));
            self.val(&format!("sext i32 {raw} to i64"))
        } else {
            self.val(&format!("extractelement {idx_vt} {idx_h}, i32 {il}"))
        };
        let scaled = if scale_shift > 0 && idx64 != "0" {
            self.val(&format!("shl i64 {idx64}, {scale_shift}"))
        } else {
            idx64
        };
        let mut ea = if base_plus_disp == "0" {
            scaled
        } else if scaled == "0" {
            base_plus_disp.to_string()
        } else {
            self.val(&format!("add i64 {base_plus_disp}, {scaled}"))
        };
        if addr32 {
            ea = self.val(&format!("and i64 {ea}, 4294967295"));
        }
        ea = self.add_segment_base(&ea, seg);
        self.guest_load(&ea, st, bytes)
    }
}

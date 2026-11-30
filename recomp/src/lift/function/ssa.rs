//! SSA value emission, local value numbering (`cse`/`affine_cse`), constant/identity/cast/icmp
//! folding, known-bits tracking (`SsaInfo`), and block/cache lifecycle management.

use std::fmt::Write as _;

use super::{
    FunctionLifter, GprFact, Known, RSP, contiguous_low_mask_bits, format_const, imm, mask,
    parse_const, parse_int_ty, sign_extend_u64,
};

/// Immutable per-SSA-value facts tracked for `%tN` definitions, used for locally sound constant,
/// identity, affine-offset, known-zero-bits, and redundant cast/bitcast folding.
#[derive(Clone)]
pub(super) struct SsaInfo {
    /// Bitmask of bits that may be 1 (any 0 bit is provably 0).
    nonzero_bits: u64,
    /// `zext i<src_bits> <src> to i<dst_bits>`.
    zext_from: Option<(String, u32, u32)>,
    /// `sext i<src_bits> <src> to i<dst_bits>`.
    sext_from: Option<(String, u32, u32)>,
    /// `trunc i<src_bits> <src> to i<dst_bits>`.
    trunc_from: Option<(String, u32, u32)>,
    /// `and i<bits> <src>, mask(low_bits)` (low `low_bits` preserved verbatim from `<src>`).
    mask_from: Option<(String, u32)>,
    /// `and i<bits> <src>, const_mask` (exact bitwise mask against a constant).
    and_const: Option<(String, u64, u32)>,
    /// `or i<bits> <src>, const_mask` (exact bitwise OR with a constant).
    or_const: Option<(String, u64, u32)>,
    /// `xor i<bits> <src>, const_mask` (exact bitwise XOR with a constant).
    xor_const: Option<(String, u64, u32)>,
    /// `shl`/`lshr`/`ashr i<bits> <src>, const_amt` (`const_amt < bits`).
    shift_const: Option<(&'static str, String, u32, u32)>,
    /// `bitcast <from_ty> <src> to <to_ty>`.
    bitcast_from: Option<(String, String, String)>,
    /// Canonical 64-bit affine address/offset: `base.wrapping_add(offset as u64)`.
    affine: Option<(String, i64)>,
}

impl SsaInfo {
    fn unknown() -> Self {
        Self {
            nonzero_bits: u64::MAX,
            zext_from: None,
            sext_from: None,
            trunc_from: None,
            mask_from: None,
            and_const: None,
            or_const: None,
            xor_const: None,
            shift_const: None,
            bitcast_from: None,
            affine: None,
        }
    }
}

/// Smallest bitmask `(1 << k) - 1` covering `max_val` (`0 -> 0`, `1 -> 1`, `5 -> 7`).
fn upper_bound_mask(max_val: u64) -> u64 {
    if max_val == 0 {
        0
    } else {
        u64::MAX >> max_val.leading_zeros()
    }
}

/// Bitmask with the low `tz` bits cleared (`tz >= 64` -> `0`).
fn low_zeros_mask(tz: u32) -> u64 {
    if tz >= 64 {
        0
    } else {
        !((1u64 << tz) - 1)
    }
}

impl FunctionLifter<'_> {
    // ----- IR emission primitives ---------------------------------------------------------------

    pub(super) fn emit(&mut self, line: &str) {
        self.body.push_str("  ");
        self.body.push_str(line);
        self.body.push('\n');
    }

    /// A new `%tN` name without emitting anything.
    pub(super) fn fresh_name(&mut self) -> String {
        let name = format!("%t{}", self.tmp);
        self.tmp += 1;
        self.ssa_info.push(SsaInfo::unknown());
        name
    }

    fn ssa_index(v: &str) -> Option<usize> {
        v.strip_prefix("%t")?.parse::<usize>().ok()
    }

    fn ssa_info(&self, v: &str) -> Option<&SsaInfo> {
        self.ssa_info.get(Self::ssa_index(v)?)
    }

    /// Bitmask of bits in `v` (of integer width `bits`) that may be 1.
    pub(super) fn nonzero_bits(&self, v: &str, bits: u32) -> u64 {
        let m = mask(bits);
        if let Some(c) = parse_const(v, bits) {
            return c & m;
        }
        self.ssa_info(v).map_or(m, |info| info.nonzero_bits & m)
    }

    /// Canonical `(root_base, offset)` for a 64-bit SSA address/offset value.
    pub(super) fn affine_root(&self, v: &str) -> (String, i64) {
        if let Some(info) = self.ssa_info(v)
            && let Some((base, off)) = &info.affine
        {
            return (base.clone(), *off);
        }
        (v.to_string(), 0)
    }

    /// Emits `%tN = <rhs>` without constant/identity folding (used where the exact IR shape is
    /// required, e.g. constant non-zero `GuestBase` translation).
    pub(super) fn val_raw(&mut self, rhs: &str) -> String {
        self.val_emit(rhs)
    }

    /// Emits `%tN = <rhs>` (or returns an already-equivalent constant / SSA value when locally
    /// provable by constant, identity, affine-offset, known-zero-bits, or cast-round-trip folding).
    pub(super) fn val(&mut self, rhs: &str) -> String {
        if let Some(folded) = self.try_fold_val(rhs) {
            return folded;
        }
        self.val_emit(rhs)
    }

    fn val_emit(&mut self, rhs: &str) -> String {
        const CSE_OPS: &[&str] = &[
            "add ",
            "sub ",
            "mul ",
            "and ",
            "or ",
            "xor ",
            "shl ",
            "lshr ",
            "ashr ",
            "icmp ",
            "fcmp ",
            "fadd ",
            "fsub ",
            "fmul ",
            "fdiv ",
            "fneg ",
            "select ",
            "trunc ",
            "zext ",
            "sext ",
            "fpext ",
            "fptrunc ",
            "sitofp ",
            "uitofp ",
            "bitcast ",
            "shufflevector ",
            "extractelement ",
            "insertelement ",
        ];
        const CSE_INTRINSICS: &[&str] = &[
            "@llvm.cttz.",
            "@llvm.ctlz.",
            "@llvm.ctpop.",
            "@llvm.bswap.",
            "@llvm.fshl.",
            "@llvm.fshr.",
            "@llvm.abs.",
            "@llvm.smax.",
            "@llvm.smin.",
            "@llvm.umax.",
            "@llvm.umin.",
            "@llvm.sqrt.",
            "@llvm.rint.",
            "@llvm.floor.",
            "@llvm.ceil.",
            "@llvm.trunc.",
            "@llvm.sadd.sat.",
            "@llvm.uadd.sat.",
            "@llvm.ssub.sat.",
            "@llvm.usub.sat.",
            "@llvm.fptosi.sat.",
            "@llvm.wasm.swizzle",
            "@llvm.wasm.narrow.",
            "@llvm.wasm.dot",
            "@llvm.wasm.avgr.",
            "@llvm.wasm.bitmask.",
            "@llvm.wasm.extadd.pairwise.",
            "@llvm.wasm.bitselect.",
            "@llvm.wasm.q15mulr.",
            "@llvm.wasm.anytrue.",
        ];
        let cacheable = CSE_OPS.iter().any(|op| rhs.starts_with(op))
            || (rhs.starts_with("call ") && CSE_INTRINSICS.iter().any(|f| rhs.contains(f)));
        if cacheable && let Some(prev) = self.cse.get(rhs) {
            return prev.clone();
        }
        let info = self.compute_ssa_info(rhs);
        let affine = info.affine.clone();
        let name = self.fresh_name();
        let id = (self.tmp - 1) as usize;
        self.ssa_info[id] = info;
        self.emit(&format!("{name} = {rhs}"));
        if cacheable {
            self.cse.insert(rhs.to_string(), name.clone());
        }
        if let Some(key) = affine {
            self.affine_cse.entry(key).or_insert_with(|| name.clone());
        }
        name
    }

    pub(super) fn try_fold_val(&mut self, rhs: &str) -> Option<String> {
        let (op, rest) = rhs.split_once(' ')?;
        match op {
            "add" | "sub" | "mul" | "and" | "or" | "xor" | "shl" | "lshr" | "ashr" => {
                let (ty_s, ops) = rest.split_once(' ')?;
                let bits = parse_int_ty(ty_s)?;
                let (a, b) = ops.split_once(", ")?;
                if a.contains(' ') || b.contains(' ') {
                    return None;
                }
                let ca = parse_const(a, bits);
                let cb = parse_const(b, bits);
                let nz_a = self.nonzero_bits(a, bits);
                let nz_b = self.nonzero_bits(b, bits);
                match op {
                    "add" => {
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            return Some(format_const(va.wrapping_add(vb), bits));
                        }
                        if cb == Some(0) {
                            return Some(a.to_string());
                        }
                        if ca == Some(0) {
                            return Some(b.to_string());
                        }
                        if bits == 64 {
                            let (dyn_op, delta) = match (ca, cb) {
                                (None, Some(d)) => (a, d as i64),
                                (Some(d), None) => (b, d as i64),
                                _ => return None,
                            };
                            let (root, base_off) = self.affine_root(dyn_op);
                            let total = base_off.wrapping_add(delta);
                            if total == 0 {
                                return Some(root);
                            }
                            if let Some(prev) = self.affine_cse.get(&(root.clone(), total)) {
                                return Some(prev.clone());
                            }
                            if base_off != 0 {
                                return Some(self.val_emit(&format!(
                                    "add i64 {root}, {}",
                                    imm(total as u64, 64)
                                )));
                            }
                        }
                        None
                    }
                    "sub" => {
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            return Some(format_const(va.wrapping_sub(vb), bits));
                        }
                        if cb == Some(0) {
                            return Some(a.to_string());
                        }
                        if a == b {
                            return Some(format_const(0, bits));
                        }
                        if bits == 64
                            && let (None, Some(d)) = (ca, cb)
                        {
                            let (root, base_off) = self.affine_root(a);
                            let total = base_off.wrapping_sub(d as i64);
                            if total == 0 {
                                return Some(root);
                            }
                            if let Some(prev) = self.affine_cse.get(&(root.clone(), total)) {
                                return Some(prev.clone());
                            }
                            if base_off != 0 {
                                return Some(self.val_emit(&format!(
                                    "add i64 {root}, {}",
                                    imm(total as u64, 64)
                                )));
                            }
                        }
                        None
                    }
                    "mul" => {
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            return Some(format_const(va.wrapping_mul(vb), bits));
                        }
                        if ca == Some(0) || cb == Some(0) {
                            return Some(format_const(0, bits));
                        }
                        if cb == Some(1) {
                            return Some(a.to_string());
                        }
                        if ca == Some(1) {
                            return Some(b.to_string());
                        }
                        None
                    }
                    "and" => {
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            return Some(format_const(va & vb, bits));
                        }
                        if ca == Some(0) || cb == Some(0) || (nz_a & nz_b) == 0 {
                            return Some(format_const(0, bits));
                        }
                        if let Some(m) = cb
                            && (nz_a & !m) == 0
                        {
                            return Some(a.to_string());
                        }
                        if let Some(m) = ca
                            && (nz_b & !m) == 0
                        {
                            return Some(b.to_string());
                        }
                        if a == b {
                            return Some(a.to_string());
                        }
                        if let Some(m2) = cb
                            && let Some((inner, m1, mb)) =
                                self.ssa_info(a).and_then(|i| i.and_const.clone())
                            && mb == bits
                            && (m1 & m2) != m1
                        {
                            return Some(self.val(&format!(
                                "and i{bits} {inner}, {}",
                                format_const(m1 & m2, bits)
                            )));
                        }
                        None
                    }
                    "or" => {
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            return Some(format_const(va | vb, bits));
                        }
                        if cb == Some(0) {
                            return Some(a.to_string());
                        }
                        if ca == Some(0) {
                            return Some(b.to_string());
                        }
                        let all = mask(bits);
                        if cb == Some(all) || ca == Some(all) {
                            return Some(format_const(all, bits));
                        }
                        if a == b {
                            return Some(a.to_string());
                        }
                        if let Some(c2) = cb
                            && let Some((inner, c1, ob)) =
                                self.ssa_info(a).and_then(|i| i.or_const.clone())
                            && ob == bits
                        {
                            if (c1 & c2) == c2 {
                                return Some(a.to_string());
                            }
                            return Some(self.val(&format!(
                                "or i{bits} {inner}, {}",
                                format_const(c1 | c2, bits)
                            )));
                        }
                        None
                    }
                    "xor" => {
                        if let (Some(va), Some(vb)) = (ca, cb) {
                            return Some(format_const(va ^ vb, bits));
                        }
                        if cb == Some(0) {
                            return Some(a.to_string());
                        }
                        if ca == Some(0) {
                            return Some(b.to_string());
                        }
                        if a == b {
                            return Some(format_const(0, bits));
                        }
                        if let Some(c2) = cb
                            && let Some((inner, c1, xb)) =
                                self.ssa_info(a).and_then(|i| i.xor_const.clone())
                            && xb == bits
                        {
                            return Some(self.val(&format!(
                                "xor i{bits} {inner}, {}",
                                format_const(c1 ^ c2, bits)
                            )));
                        }
                        None
                    }
                    "shl" => {
                        if ca == Some(0) && nz_b < u64::from(bits) {
                            return Some(format_const(0, bits));
                        }
                        let amt = cb?;
                        if amt == 0 {
                            return Some(a.to_string());
                        }
                        if amt < u64::from(bits) {
                            if let Some(va) = ca {
                                return Some(format_const(va.wrapping_shl(amt as u32), bits));
                            }
                            if nz_a == 0 {
                                return Some(format_const(0, bits));
                            }
                            if let Some(("shl", inner, k1, sb)) =
                                self.ssa_info(a).and_then(|i| i.shift_const.clone())
                                && sb == bits
                            {
                                let total = k1 + amt as u32;
                                return Some(if total >= bits {
                                    format_const(0, bits)
                                } else {
                                    self.val(&format!("shl i{bits} {inner}, {total}"))
                                });
                            }
                        }
                        None
                    }
                    "lshr" => {
                        if ca == Some(0) && nz_b < u64::from(bits) {
                            return Some(format_const(0, bits));
                        }
                        let amt = cb?;
                        if amt == 0 {
                            return Some(a.to_string());
                        }
                        if amt < u64::from(bits) {
                            if let Some(va) = ca {
                                return Some(format_const(va >> (amt as u32), bits));
                            }
                            if (nz_a >> (amt as u32)) == 0 {
                                return Some(format_const(0, bits));
                            }
                            if let Some(("lshr", inner, k1, sb)) =
                                self.ssa_info(a).and_then(|i| i.shift_const.clone())
                                && sb == bits
                            {
                                let total = k1 + amt as u32;
                                return Some(if total >= bits {
                                    format_const(0, bits)
                                } else {
                                    self.val(&format!("lshr i{bits} {inner}, {total}"))
                                });
                            }
                        }
                        None
                    }
                    "ashr" => {
                        if ca == Some(0) && nz_b < u64::from(bits) {
                            return Some(format_const(0, bits));
                        }
                        if ca == Some(mask(bits)) && nz_b < u64::from(bits) {
                            return Some(format_const(mask(bits), bits));
                        }
                        let amt = cb?;
                        if amt == 0 {
                            return Some(a.to_string());
                        }
                        if amt < u64::from(bits) {
                            if let Some(va) = ca {
                                let s = sign_extend_u64(va, bits) as i64;
                                return Some(format_const((s >> (amt as u32)) as u64, bits));
                            }
                            if let Some(("ashr", inner, k1, sb)) =
                                self.ssa_info(a).and_then(|i| i.shift_const.clone())
                                && sb == bits
                            {
                                let total = (k1 + amt as u32).min(bits - 1);
                                if total != k1 {
                                    return Some(
                                        self.val(&format!("ashr i{bits} {inner}, {total}")),
                                    );
                                }
                                return Some(a.to_string());
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            "trunc" | "zext" | "sext" => {
                let (lhs, dst_ty_s) = rest.split_once(" to ")?;
                let (src_ty_s, src) = lhs.split_once(' ')?;
                let src_bits = parse_int_ty(src_ty_s)?;
                let dst_bits = parse_int_ty(dst_ty_s)?;
                if src.contains(' ') {
                    return None;
                }
                if src_bits == dst_bits {
                    return Some(src.to_string());
                }
                if let Some(c) = parse_const(src, src_bits) {
                    let out = if op == "sext" {
                        sign_extend_u64(c, src_bits)
                    } else {
                        c
                    };
                    return Some(format_const(out, dst_bits));
                }
                match op {
                    "trunc" => {
                        let info = self.ssa_info(src)?.clone();
                        if let Some((inner, inner_bits, ext_dst)) =
                            info.zext_from.or(info.sext_from)
                            && ext_dst == src_bits
                        {
                            if inner_bits == dst_bits {
                                return Some(inner);
                            }
                            if dst_bits < inner_bits {
                                return Some(
                                    self.val(&format!(
                                        "trunc i{inner_bits} {inner} to i{dst_bits}"
                                    )),
                                );
                            }
                        }
                        if let Some((inner, inner_bits, trunc_dst)) = info.trunc_from
                            && trunc_dst == src_bits
                        {
                            return Some(
                                self.val(&format!("trunc i{inner_bits} {inner} to i{dst_bits}")),
                            );
                        }
                        if let Some((inner, low_bits)) = info.mask_from
                            && low_bits >= dst_bits
                        {
                            return Some(
                                self.val(&format!("trunc i{src_bits} {inner} to i{dst_bits}")),
                            );
                        }
                        None
                    }
                    "zext" => {
                        let info = self.ssa_info(src)?.clone();
                        if let Some((inner, inner_bits, trunc_dst)) = info.trunc_from
                            && inner_bits == dst_bits
                            && trunc_dst == src_bits
                            && (self.nonzero_bits(&inner, inner_bits) & !mask(src_bits)) == 0
                        {
                            return Some(inner);
                        }
                        if let Some((inner, inner_bits, ext_dst)) = info.zext_from
                            && ext_dst == src_bits
                        {
                            return Some(
                                self.val(&format!("zext i{inner_bits} {inner} to i{dst_bits}")),
                            );
                        }
                        None
                    }
                    "sext" => {
                        if src_bits > 1
                            && (self.nonzero_bits(src, src_bits) & (1u64 << (src_bits - 1))) == 0
                        {
                            return Some(
                                self.val(&format!("zext i{src_bits} {src} to i{dst_bits}")),
                            );
                        }
                        let info = self.ssa_info(src)?.clone();
                        if let Some((inner, inner_bits, ext_dst)) = info.sext_from
                            && ext_dst == src_bits
                        {
                            return Some(
                                self.val(&format!("sext i{inner_bits} {inner} to i{dst_bits}")),
                            );
                        }
                        if let Some((inner, inner_bits, ext_dst)) = info.zext_from
                            && ext_dst == src_bits
                            && inner_bits < src_bits
                        {
                            return Some(
                                self.val(&format!("zext i{inner_bits} {inner} to i{dst_bits}")),
                            );
                        }
                        None
                    }
                    _ => None,
                }
            }
            "bitcast" => {
                let (lhs, to_ty) = rest.split_once(" to ")?;
                let (from_ty, src) = lhs.rsplit_once(' ')?;
                if from_ty == to_ty {
                    return Some(src.to_string());
                }
                if let Some((inner, orig_ty, cur_ty)) =
                    self.ssa_info(src).and_then(|i| i.bitcast_from.clone())
                    && cur_ty == from_ty
                {
                    if orig_ty == to_ty {
                        return Some(inner);
                    }
                    return Some(self.val(&format!("bitcast {orig_ty} {inner} to {to_ty}")));
                }
                None
            }
            "icmp" => {
                let (pred, after_pred) = rest.split_once(' ')?;
                let (ty_s, ops) = after_pred.split_once(' ')?;
                let bits = parse_int_ty(ty_s)?;
                let (a, b) = ops.split_once(", ")?;
                if a.contains(' ') || b.contains(' ') {
                    return None;
                }
                let ca = parse_const(a, bits);
                let cb = parse_const(b, bits);
                if let (Some(va), Some(vb)) = (ca, cb) {
                    let sa = sign_extend_u64(va, bits) as i64;
                    let sb = sign_extend_u64(vb, bits) as i64;
                    let res = match pred {
                        "eq" => va == vb,
                        "ne" => va != vb,
                        "ult" => va < vb,
                        "ule" => va <= vb,
                        "ugt" => va > vb,
                        "uge" => va >= vb,
                        "slt" => sa < sb,
                        "sle" => sa <= sb,
                        "sgt" => sa > sb,
                        "sge" => sa >= sb,
                        _ => return None,
                    };
                    return Some(if res { "true" } else { "false" }.to_string());
                }
                if a == b {
                    let res = match pred {
                        "eq" | "ule" | "uge" | "sle" | "sge" => true,
                        "ne" | "ult" | "ugt" | "slt" | "sgt" => false,
                        _ => return None,
                    };
                    return Some(if res { "true" } else { "false" }.to_string());
                }
                if bits == 1 {
                    match (pred, ca, cb) {
                        ("eq", None, Some(1)) | ("ne", None, Some(0)) => return Some(a.to_string()),
                        ("eq", Some(1), None) | ("ne", Some(0), None) => return Some(b.to_string()),
                        ("eq", None, Some(0)) | ("ne", None, Some(1)) => {
                            return Some(self.val(&format!("xor i1 {a}, true")));
                        }
                        ("eq", Some(0), None) | ("ne", Some(1), None) => {
                            return Some(self.val(&format!("xor i1 {b}, true")));
                        }
                        _ => {}
                    }
                }
                let nz_a = self.nonzero_bits(a, bits);
                let nz_b = self.nonzero_bits(b, bits);
                match (pred, ca, cb) {
                    ("ult", _, Some(0)) | ("ugt", Some(0), _) => return Some("false".to_string()),
                    ("uge", _, Some(0)) | ("ule", Some(0), _) => return Some("true".to_string()),
                    ("ule", None, Some(0)) => {
                        return Some(self.val(&format!("icmp eq i{bits} {a}, 0")));
                    }
                    ("ugt", None, Some(0)) => {
                        return Some(self.val(&format!("icmp ne i{bits} {a}, 0")));
                    }
                    ("ult", Some(0), None) => {
                        return Some(self.val(&format!("icmp ne i{bits} {b}, 0")));
                    }
                    ("uge", Some(0), None) => {
                        return Some(self.val(&format!("icmp eq i{bits} {b}, 0")));
                    }
                    ("eq", None, Some(c)) if (c & !nz_a) != 0 => return Some("false".to_string()),
                    ("ne", None, Some(c)) if (c & !nz_a) != 0 => return Some("true".to_string()),
                    ("eq", Some(c), None) if (c & !nz_b) != 0 => return Some("false".to_string()),
                    ("ne", Some(c), None) if (c & !nz_b) != 0 => return Some("true".to_string()),
                    ("slt", None, Some(0)) if bits > 1 && (nz_a & (1u64 << (bits - 1))) == 0 => {
                        return Some("false".to_string());
                    }
                    ("sge", None, Some(0)) if bits > 1 && (nz_a & (1u64 << (bits - 1))) == 0 => {
                        return Some("true".to_string());
                    }
                    ("sle", None, Some(0)) if bits > 1 && (nz_a & (1u64 << (bits - 1))) == 0 => {
                        return Some(self.val(&format!("icmp eq i{bits} {a}, 0")));
                    }
                    ("sgt", None, Some(0)) if bits > 1 && (nz_a & (1u64 << (bits - 1))) == 0 => {
                        return Some(self.val(&format!("icmp ne i{bits} {a}, 0")));
                    }
                    _ => {}
                }
                if bits > 1
                    && cb == Some(0)
                    && let Some((inner, m, mb)) = self.ssa_info(a).and_then(|i| i.and_const.clone())
                    && mb == bits
                {
                    let sign_bit = 1u64 << (bits - 1);
                    if m == sign_bit {
                        match pred {
                            "ne" | "slt" => {
                                return Some(self.val(&format!("icmp slt i{bits} {inner}, 0")));
                            }
                            "eq" | "sge" => {
                                return Some(self.val(&format!("icmp sge i{bits} {inner}, 0")));
                            }
                            "sle" => return Some("true".to_string()),
                            "sgt" => return Some("false".to_string()),
                            _ => {}
                        }
                    } else if m == 1 && pred == "ne" {
                        return Some(self.val(&format!("trunc i{bits} {inner} to i1")));
                    }
                }
                None
            }
            "fcmp" => {
                let (pred, after_pred) = rest.split_once(' ')?;
                let (ty_s, ops) = after_pred.split_once(' ')?;
                if !matches!(ty_s, "float" | "double") {
                    return None;
                }
                let (a, b) = ops.split_once(", ")?;
                if a.contains(' ') || b.contains(' ') || a != b {
                    return None;
                }
                match pred {
                    "false" | "olt" | "ogt" | "one" => Some("false".to_string()),
                    "true" | "ueq" | "uge" | "ule" => Some("true".to_string()),
                    "oeq" | "oge" | "ole" => Some(self.val_emit(&format!("fcmp ord {ty_s} {a}, {a}"))),
                    "ult" | "ugt" | "une" => Some(self.val_emit(&format!("fcmp uno {ty_s} {a}, {a}"))),
                    _ => None,
                }
            }
            "select" => {
                let rest = rest.strip_prefix("i1 ")?;
                let (cond, branches) = rest.split_once(", ")?;
                let (left, right) = branches.split_once(", ")?;
                let (ty_l, a) = left.rsplit_once(' ')?;
                let (ty_r, b) = right.rsplit_once(' ')?;
                if ty_l != ty_r {
                    return None;
                }
                match cond {
                    "true" => return Some(a.to_string()),
                    "false" => return Some(b.to_string()),
                    _ if a == b => return Some(a.to_string()),
                    _ => {}
                }
                if let Some((inner, 1, 1)) =
                    self.ssa_info(cond).and_then(|i| i.xor_const.clone())
                {
                    return Some(self.val(&format!("select i1 {inner}, {ty_l} {b}, {ty_r} {a}")));
                }
                if ty_l == "i1" {
                    match (a, b) {
                        ("true", "false") => return Some(cond.to_string()),
                        ("false", "true") => return Some(self.val(&format!("xor i1 {cond}, true"))),
                        ("true", _) => return Some(self.val(&format!("or i1 {cond}, {b}"))),
                        (_, "false") => return Some(self.val(&format!("and i1 {cond}, {a}"))),
                        _ => {}
                    }
                } else if let Some(bits) = parse_int_ty(ty_l)
                    && bits > 1
                    && parse_const(b, bits) == Some(0)
                {
                    let ca = parse_const(a, bits);
                    if ca == Some(1) {
                        return Some(self.val(&format!("zext i1 {cond} to {ty_l}")));
                    }
                    if ca == Some(mask(bits)) {
                        return Some(self.val(&format!("sext i1 {cond} to {ty_l}")));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn compute_ssa_info(&self, rhs: &str) -> SsaInfo {
        let mut info = SsaInfo::unknown();
        let Some((op, rest)) = rhs.split_once(' ') else {
            return info;
        };
        match op {
            "add" | "sub" | "mul" | "udiv" | "urem" | "and" | "or" | "xor" | "shl" | "lshr"
            | "ashr" => {
                let Some((ty_s, ops)) = rest.split_once(' ') else {
                    return info;
                };
                let Some(bits) = parse_int_ty(ty_s) else {
                    return info;
                };
                let Some((a, b)) = ops.split_once(", ") else {
                    return info;
                };
                let m = mask(bits);
                let nz_a = self.nonzero_bits(a, bits);
                let nz_b = self.nonzero_bits(b, bits);
                match op {
                    "add" => {
                        let tz = nz_a.trailing_zeros().min(nz_b.trailing_zeros());
                        info.nonzero_bits = if (nz_a & nz_b) == 0 {
                            (nz_a | nz_b) & m
                        } else if let Some(sum) = nz_a.checked_add(nz_b)
                            && sum <= m
                        {
                            (upper_bound_mask(sum) & low_zeros_mask(tz)) & m
                        } else {
                            low_zeros_mask(tz) & m
                        };
                        if bits == 64 {
                            if let (None, Some(d)) = (parse_const(a, 64), parse_const(b, 64))
                                && a.starts_with('%')
                            {
                                let (root, off) = self.affine_root(a);
                                info.affine = Some((root, off.wrapping_add(d as i64)));
                            } else if let (Some(d), None) = (parse_const(a, 64), parse_const(b, 64))
                                && b.starts_with('%')
                            {
                                let (root, off) = self.affine_root(b);
                                info.affine = Some((root, off.wrapping_add(d as i64)));
                            }
                        }
                    }
                    "sub" => {
                        let tz = nz_a.trailing_zeros().min(nz_b.trailing_zeros());
                        info.nonzero_bits = low_zeros_mask(tz) & m;
                        if bits == 64
                            && let (None, Some(d)) = (parse_const(a, 64), parse_const(b, 64))
                            && a.starts_with('%')
                        {
                            let (root, off) = self.affine_root(a);
                            info.affine = Some((root, off.wrapping_sub(d as i64)));
                        }
                    }
                    "mul" => {
                        let tz = nz_a
                            .trailing_zeros()
                            .saturating_add(nz_b.trailing_zeros())
                            .min(64);
                        let prod = u128::from(nz_a) * u128::from(nz_b);
                        info.nonzero_bits = if prod <= u128::from(m) {
                            (upper_bound_mask(prod as u64) & low_zeros_mask(tz)) & m
                        } else {
                            low_zeros_mask(tz) & m
                        };
                    }
                    "udiv" => {
                        let max_q = match parse_const(b, bits) {
                            Some(c) if c != 0 => nz_a / c,
                            _ => nz_a,
                        };
                        info.nonzero_bits = upper_bound_mask(max_q) & m;
                    }
                    "urem" => {
                        let max_r = match parse_const(b, bits) {
                            Some(c) if c != 0 => nz_a.min(c - 1),
                            _ => nz_a,
                        };
                        info.nonzero_bits = upper_bound_mask(max_r) & m;
                    }
                    "and" => {
                        info.nonzero_bits = (nz_a & nz_b) & m;
                        if let Some(cb) = parse_const(b, bits)
                            && a.starts_with('%')
                        {
                            info.and_const = Some((a.to_string(), cb, bits));
                            if let Some(low) = contiguous_low_mask_bits(cb, bits) {
                                info.mask_from = Some((a.to_string(), low));
                            }
                        } else if let Some(ca) = parse_const(a, bits)
                            && b.starts_with('%')
                        {
                            info.and_const = Some((b.to_string(), ca, bits));
                            if let Some(low) = contiguous_low_mask_bits(ca, bits) {
                                info.mask_from = Some((b.to_string(), low));
                            }
                        }
                    }
                    "or" => {
                        info.nonzero_bits = (nz_a | nz_b) & m;
                        if let Some(cb) = parse_const(b, bits)
                            && a.starts_with('%')
                        {
                            info.or_const = Some((a.to_string(), cb, bits));
                        } else if let Some(ca) = parse_const(a, bits)
                            && b.starts_with('%')
                        {
                            info.or_const = Some((b.to_string(), ca, bits));
                        }
                    }
                    "xor" => {
                        info.nonzero_bits = (nz_a | nz_b) & m;
                        if let Some(cb) = parse_const(b, bits)
                            && a.starts_with('%')
                        {
                            info.xor_const = Some((a.to_string(), cb, bits));
                        } else if let Some(ca) = parse_const(a, bits)
                            && b.starts_with('%')
                        {
                            info.xor_const = Some((b.to_string(), ca, bits));
                        }
                    }
                    "shl" => {
                        if let Some(amt) = parse_const(b, bits)
                            && amt < u64::from(bits)
                        {
                            info.nonzero_bits = nz_a.wrapping_shl(amt as u32) & m;
                            if a.starts_with('%') {
                                info.shift_const = Some(("shl", a.to_string(), amt as u32, bits));
                            }
                        } else {
                            info.nonzero_bits = m;
                        }
                    }
                    "lshr" => {
                        if let Some(amt) = parse_const(b, bits)
                            && amt < u64::from(bits)
                        {
                            info.nonzero_bits = (nz_a & m) >> (amt as u32);
                            if a.starts_with('%') {
                                info.shift_const = Some(("lshr", a.to_string(), amt as u32, bits));
                            }
                        } else {
                            info.nonzero_bits = m;
                        }
                    }
                    "ashr" => {
                        if let Some(amt) = parse_const(b, bits)
                            && amt < u64::from(bits)
                        {
                            if bits > 1 && (nz_a & (1u64 << (bits - 1))) == 0 {
                                info.nonzero_bits = (nz_a & m) >> (amt as u32);
                            } else {
                                info.nonzero_bits = m;
                            }
                            if a.starts_with('%') {
                                info.shift_const = Some(("ashr", a.to_string(), amt as u32, bits));
                            }
                        } else {
                            info.nonzero_bits = m;
                        }
                    }
                    _ => {}
                }
            }
            "zext" => {
                if let Some((lhs, dst_ty_s)) = rest.split_once(" to ")
                    && let Some((src_ty_s, src)) = lhs.split_once(' ')
                    && let (Some(src_bits), Some(dst_bits)) =
                        (parse_int_ty(src_ty_s), parse_int_ty(dst_ty_s))
                {
                    info.nonzero_bits = self.nonzero_bits(src, src_bits) & mask(src_bits);
                    if src.starts_with('%') {
                        info.zext_from = Some((src.to_string(), src_bits, dst_bits));
                    }
                }
            }
            "sext" => {
                if let Some((lhs, dst_ty_s)) = rest.split_once(" to ")
                    && let Some((src_ty_s, src)) = lhs.split_once(' ')
                    && let (Some(src_bits), Some(dst_bits)) =
                        (parse_int_ty(src_ty_s), parse_int_ty(dst_ty_s))
                {
                    let src_nz = self.nonzero_bits(src, src_bits);
                    info.nonzero_bits = if src_bits > 1 && (src_nz & (1u64 << (src_bits - 1))) == 0
                    {
                        src_nz
                    } else {
                        mask(dst_bits)
                    };
                    if src.starts_with('%') {
                        info.sext_from = Some((src.to_string(), src_bits, dst_bits));
                    }
                }
            }
            "trunc" => {
                if let Some((lhs, dst_ty_s)) = rest.split_once(" to ")
                    && let Some((src_ty_s, src)) = lhs.split_once(' ')
                    && let (Some(src_bits), Some(dst_bits)) =
                        (parse_int_ty(src_ty_s), parse_int_ty(dst_ty_s))
                {
                    info.nonzero_bits = self.nonzero_bits(src, src_bits) & mask(dst_bits);
                    if src.starts_with('%') {
                        info.trunc_from = Some((src.to_string(), src_bits, dst_bits));
                    }
                }
            }
            "bitcast" => {
                if let Some((lhs, to_ty)) = rest.split_once(" to ")
                    && let Some((from_ty, src)) = lhs.rsplit_once(' ')
                    && src.starts_with('%')
                {
                    info.bitcast_from =
                        Some((src.to_string(), from_ty.to_string(), to_ty.to_string()));
                }
            }
            "select" => {
                if let Some(rest) = rest.strip_prefix("i1 ")
                    && let Some((_, branches)) = rest.split_once(", ")
                    && let Some((left, right)) = branches.split_once(", ")
                    && let Some((ty_l, a)) = left.rsplit_once(' ')
                    && let Some((ty_r, b)) = right.rsplit_once(' ')
                    && ty_l == ty_r
                    && let Some(bits) = parse_int_ty(ty_l)
                {
                    info.nonzero_bits =
                        (self.nonzero_bits(a, bits) | self.nonzero_bits(b, bits)) & mask(bits);
                }
            }
            "load" => {
                let ty_s = rest.split([',', ' ']).next().unwrap_or_default();
                if let Some(bits) = parse_int_ty(ty_s) {
                    info.nonzero_bits = if rhs.contains("!range !{i8 0, i8 2}") {
                        1
                    } else {
                        mask(bits)
                    };
                }
            }
            "icmp" | "fcmp" => {
                info.nonzero_bits = 1;
            }
            "call" => {
                if let Some((ty_s, callee)) = rest.split_once(' ')
                    && let Some(bits) = parse_int_ty(ty_s)
                {
                    if callee.starts_with("@llvm.cttz.")
                        || callee.starts_with("@llvm.ctlz.")
                        || callee.starts_with("@llvm.ctpop.")
                    {
                        // Result is in `0..=bits` (power-of-two width: 8->0xF, 16->0x1F, 32->0x3F, 64->0x7F).
                        info.nonzero_bits = ((u64::from(bits) << 1) - 1) & mask(bits);
                    } else if callee.starts_with("@llvm.wasm.bitmask.v16i8(") {
                        info.nonzero_bits = 0xFFFF;
                    } else if callee.starts_with("@llvm.wasm.bitmask.v8i16(") {
                        info.nonzero_bits = 0xFF;
                    } else if callee.starts_with("@llvm.wasm.bitmask.v4i32(") {
                        info.nonzero_bits = 0xF;
                    } else if callee.starts_with("@llvm.wasm.bitmask.v2i64(") {
                        info.nonzero_bits = 0x3;
                    } else if callee.starts_with("@llvm.wasm.anytrue.") {
                        info.nonzero_bits = 1;
                    }
                }
            }
            _ => {}
        }
        info
    }

    pub(super) fn new_label(&mut self, prefix: &str) -> String {
        let name = format!("{prefix}{}", self.label);
        self.label += 1;
        name
    }

    pub(super) fn start_block(&mut self, label: &str) {
        self.cse.clear();
        self.affine_cse.clear();
        self.known = Known::default();
        self.block_entry_facts = [GprFact::Bottom; 16];
        self.clear_window_cache();
        self.mem_cache.clear();
        self.current_block.clear();
        self.current_block.push_str(label);
        let _ = writeln!(self.body, "{label}:");
    }

    /// Starts an internal CFG block (e.g. a memory-access slow path or join) without discarding
    /// `self.known` or `self.window_load_cache`, which stay valid across single-entry regions that
    /// never write GPR/flag allocas or invoke runtime remapping helpers.
    pub(super) fn start_internal_block(&mut self, label: &str) {
        self.cse.clear();
        self.affine_cse.clear();
        self.current_block.clear();
        self.current_block.push_str(label);
        let _ = writeln!(self.body, "{label}:");
    }

    pub(super) fn clear_window_cache(&mut self) {
        self.window_load_cache.clear();
        self.window_test_cache.clear();
        self.slot_delta_cache.clear();
        self.window_select_cache.clear();
        self.page_addr_cache.clear();
    }

    pub(super) fn known_gpr(&self, idx: usize) -> Option<&str> {
        self.known.gprs[idx].as_deref()
    }

    /// True when GPR `idx` is currently provably stack-pointer-relative (either via its active
    /// SSA value in `stack_values`, or via cross-block `block_entry_facts` if not yet loaded or
    /// modified in this block).
    pub(super) fn is_gpr_stack_proven(&self, idx: usize) -> bool {
        if idx == RSP {
            return true;
        }
        match self.known.gprs[idx].as_deref() {
            Some(v) => self.stack_values.contains_key(v),
            None => matches!(
                self.block_entry_facts[idx],
                GprFact::StackOffset(_) | GprFact::StackFrame
            ),
        }
    }

    /// Preserves `block_entry_facts` across a window burst join for GPRs untouched by both arms.
    pub(super) fn restore_unchanged_block_entry_facts(
        &mut self,
        entry: &[GprFact; 16],
        a: &[GprFact; 16],
        b: &[GprFact; 16],
    ) {
        for i in 0..16 {
            if a[i] == entry[i] && b[i] == entry[i] {
                self.block_entry_facts[i] = entry[i];
            }
        }
    }

    /// Restores entries from `entry` that neither `a` nor `b` modified (the entry block strictly
    /// dominates the join block, so unchanged SSA values remain valid and still match their allocas).
    pub(super) fn restore_unchanged_known(&mut self, entry: &Known, a: &Known, b: &Known) {
        for i in 0..16 {
            if entry.gprs[i].is_some() && a.gprs[i] == entry.gprs[i] && b.gprs[i] == entry.gprs[i] {
                self.known.gprs[i] = entry.gprs[i].clone();
            }
            if entry.xmms[i].is_some() && a.xmms[i] == entry.xmms[i] && b.xmms[i] == entry.xmms[i] {
                self.known.xmms[i] = entry.xmms[i].clone();
            }
            if entry.ymmhs[i].is_some()
                && a.ymmhs[i] == entry.ymmhs[i]
                && b.ymmhs[i] == entry.ymmhs[i]
            {
                self.known.ymmhs[i] = entry.ymmhs[i].clone();
            }
        }
        for i in 0..6 {
            if entry.flags[i].is_some()
                && a.flags[i] == entry.flags[i]
                && b.flags[i] == entry.flags[i]
            {
                self.known.flags[i] = entry.flags[i].clone();
            }
        }
        if entry.fs_base.is_some() && a.fs_base == entry.fs_base && b.fs_base == entry.fs_base {
            self.known.fs_base = entry.fs_base.clone();
        }
        if entry.gs_base.is_some() && a.gs_base == entry.gs_base && b.gs_base == entry.gs_base {
            self.known.gs_base = entry.gs_base.clone();
        }
        if entry.flag_source.is_some()
            && a.flag_source == entry.flag_source
            && b.flag_source == entry.flag_source
        {
            self.known.flag_source = entry.flag_source.clone();
        }
    }
}

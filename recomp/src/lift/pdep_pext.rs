//! Branch-free `O(log 64)` 6-stage parallel-prefix (`Hacker's Delight` §7-4 / §7-5) helpers
//! and lift-time constant-mask stage-mask precomputation for BMI2 `pdep` / `pext`.
//!
//! Both `@__playgta6_pdep` and `@__playgta6_pext` are straight-line, zero-branch, zero-loop,
//! zero-memory portable LLVM IR (`readnone nounwind willreturn`) that lower cleanly on both
//! x86-64 hosts and `wasm64-unknown-unknown`.

/// `pdep`: scatters the low bits of `src` to the set bits of `mask` (lowest first) using the
/// 6-stage parallel-prefix butterfly expand algorithm (zero branches, zero loops).
pub(in crate::lift) const PDEP_IR: &str = "\
define internal i64 @__playgta6_pdep(i64 %src, i64 %mask) unnamed_addr nounwind readnone willreturn #0 {
entry:
  %nm = xor i64 %mask, -1
  %mk0 = shl i64 %nm, 1
  %p0a = shl i64 %mk0, 1
  %p0b = xor i64 %mk0, %p0a
  %p0c = shl i64 %p0b, 2
  %p0d = xor i64 %p0b, %p0c
  %p0e = shl i64 %p0d, 4
  %p0f = xor i64 %p0d, %p0e
  %p0g = shl i64 %p0f, 8
  %p0h = xor i64 %p0f, %p0g
  %p0i = shl i64 %p0h, 16
  %p0j = xor i64 %p0h, %p0i
  %p0k = shl i64 %p0j, 32
  %mp0 = xor i64 %p0j, %p0k
  %mv0 = and i64 %mp0, %mask
  %m0a = xor i64 %mask, %mv0
  %m0b = lshr i64 %mv0, 1
  %m1 = or i64 %m0a, %m0b
  %nmp0 = xor i64 %mp0, -1
  %mk1 = and i64 %mk0, %nmp0
  %p1a = shl i64 %mk1, 1
  %p1b = xor i64 %mk1, %p1a
  %p1c = shl i64 %p1b, 2
  %p1d = xor i64 %p1b, %p1c
  %p1e = shl i64 %p1d, 4
  %p1f = xor i64 %p1d, %p1e
  %p1g = shl i64 %p1f, 8
  %p1h = xor i64 %p1f, %p1g
  %p1i = shl i64 %p1h, 16
  %p1j = xor i64 %p1h, %p1i
  %p1k = shl i64 %p1j, 32
  %mp1 = xor i64 %p1j, %p1k
  %mv1 = and i64 %mp1, %m1
  %m1a = xor i64 %m1, %mv1
  %m1b = lshr i64 %mv1, 2
  %m2 = or i64 %m1a, %m1b
  %nmp1 = xor i64 %mp1, -1
  %mk2 = and i64 %mk1, %nmp1
  %p2a = shl i64 %mk2, 1
  %p2b = xor i64 %mk2, %p2a
  %p2c = shl i64 %p2b, 2
  %p2d = xor i64 %p2b, %p2c
  %p2e = shl i64 %p2d, 4
  %p2f = xor i64 %p2d, %p2e
  %p2g = shl i64 %p2f, 8
  %p2h = xor i64 %p2f, %p2g
  %p2i = shl i64 %p2h, 16
  %p2j = xor i64 %p2h, %p2i
  %p2k = shl i64 %p2j, 32
  %mp2 = xor i64 %p2j, %p2k
  %mv2 = and i64 %mp2, %m2
  %m2a = xor i64 %m2, %mv2
  %m2b = lshr i64 %mv2, 4
  %m3 = or i64 %m2a, %m2b
  %nmp2 = xor i64 %mp2, -1
  %mk3 = and i64 %mk2, %nmp2
  %p3a = shl i64 %mk3, 1
  %p3b = xor i64 %mk3, %p3a
  %p3c = shl i64 %p3b, 2
  %p3d = xor i64 %p3b, %p3c
  %p3e = shl i64 %p3d, 4
  %p3f = xor i64 %p3d, %p3e
  %p3g = shl i64 %p3f, 8
  %p3h = xor i64 %p3f, %p3g
  %p3i = shl i64 %p3h, 16
  %p3j = xor i64 %p3h, %p3i
  %p3k = shl i64 %p3j, 32
  %mp3 = xor i64 %p3j, %p3k
  %mv3 = and i64 %mp3, %m3
  %m3a = xor i64 %m3, %mv3
  %m3b = lshr i64 %mv3, 8
  %m4 = or i64 %m3a, %m3b
  %nmp3 = xor i64 %mp3, -1
  %mk4 = and i64 %mk3, %nmp3
  %p4a = shl i64 %mk4, 1
  %p4b = xor i64 %mk4, %p4a
  %p4c = shl i64 %p4b, 2
  %p4d = xor i64 %p4b, %p4c
  %p4e = shl i64 %p4d, 4
  %p4f = xor i64 %p4d, %p4e
  %p4g = shl i64 %p4f, 8
  %p4h = xor i64 %p4f, %p4g
  %p4i = shl i64 %p4h, 16
  %p4j = xor i64 %p4h, %p4i
  %p4k = shl i64 %p4j, 32
  %mp4 = xor i64 %p4j, %p4k
  %mv4 = and i64 %mp4, %m4
  %m4a = xor i64 %m4, %mv4
  %m4b = lshr i64 %mv4, 16
  %m5 = or i64 %m4a, %m4b
  %nmp4 = xor i64 %mp4, -1
  %mk5 = and i64 %mk4, %nmp4
  %p5a = shl i64 %mk5, 1
  %p5b = xor i64 %mk5, %p5a
  %p5c = shl i64 %p5b, 2
  %p5d = xor i64 %p5b, %p5c
  %p5e = shl i64 %p5d, 4
  %p5f = xor i64 %p5d, %p5e
  %p5g = shl i64 %p5f, 8
  %p5h = xor i64 %p5f, %p5g
  %p5i = shl i64 %p5h, 16
  %p5j = xor i64 %p5h, %p5i
  %p5k = shl i64 %p5j, 32
  %mp5 = xor i64 %p5j, %p5k
  %mv5 = and i64 %mp5, %m5
  %s5 = shl i64 %src, 32
  %d5 = xor i64 %src, %s5
  %a5 = and i64 %d5, %mv5
  %x5 = xor i64 %src, %a5
  %s4 = shl i64 %x5, 16
  %d4 = xor i64 %x5, %s4
  %a4 = and i64 %d4, %mv4
  %x4 = xor i64 %x5, %a4
  %s3 = shl i64 %x4, 8
  %d3 = xor i64 %x4, %s3
  %a3 = and i64 %d3, %mv3
  %x3 = xor i64 %x4, %a3
  %s2 = shl i64 %x3, 4
  %d2 = xor i64 %x3, %s2
  %a2 = and i64 %d2, %mv2
  %x2 = xor i64 %x3, %a2
  %s1 = shl i64 %x2, 2
  %d1 = xor i64 %x2, %s1
  %a1 = and i64 %d1, %mv1
  %x1 = xor i64 %x2, %a1
  %s0 = shl i64 %x1, 1
  %d0 = xor i64 %x1, %s0
  %a0 = and i64 %d0, %mv0
  %x0 = xor i64 %x1, %a0
  %res = and i64 %x0, %mask
  ret i64 %res
}
";

/// `pext`: gathers the bits of `src` at the set bits of `mask` into the low bits using the
/// 6-stage parallel-prefix butterfly compress algorithm (zero branches, zero loops).
pub(in crate::lift) const PEXT_IR: &str = "\
define internal i64 @__playgta6_pext(i64 %src, i64 %mask) unnamed_addr nounwind readnone willreturn #0 {
entry:
  %x0 = and i64 %src, %mask
  %nm = xor i64 %mask, -1
  %mk0 = shl i64 %nm, 1
  %p0a = shl i64 %mk0, 1
  %p0b = xor i64 %mk0, %p0a
  %p0c = shl i64 %p0b, 2
  %p0d = xor i64 %p0b, %p0c
  %p0e = shl i64 %p0d, 4
  %p0f = xor i64 %p0d, %p0e
  %p0g = shl i64 %p0f, 8
  %p0h = xor i64 %p0f, %p0g
  %p0i = shl i64 %p0h, 16
  %p0j = xor i64 %p0h, %p0i
  %p0k = shl i64 %p0j, 32
  %mp0 = xor i64 %p0j, %p0k
  %mv0 = and i64 %mp0, %mask
  %m0a = xor i64 %mask, %mv0
  %m0b = lshr i64 %mv0, 1
  %m1 = or i64 %m0a, %m0b
  %t0 = and i64 %x0, %mv0
  %x0a = xor i64 %x0, %t0
  %x0b = lshr i64 %t0, 1
  %x1 = or i64 %x0a, %x0b
  %nmp0 = xor i64 %mp0, -1
  %mk1 = and i64 %mk0, %nmp0
  %p1a = shl i64 %mk1, 1
  %p1b = xor i64 %mk1, %p1a
  %p1c = shl i64 %p1b, 2
  %p1d = xor i64 %p1b, %p1c
  %p1e = shl i64 %p1d, 4
  %p1f = xor i64 %p1d, %p1e
  %p1g = shl i64 %p1f, 8
  %p1h = xor i64 %p1f, %p1g
  %p1i = shl i64 %p1h, 16
  %p1j = xor i64 %p1h, %p1i
  %p1k = shl i64 %p1j, 32
  %mp1 = xor i64 %p1j, %p1k
  %mv1 = and i64 %mp1, %m1
  %m1a = xor i64 %m1, %mv1
  %m1b = lshr i64 %mv1, 2
  %m2 = or i64 %m1a, %m1b
  %t1 = and i64 %x1, %mv1
  %x1a = xor i64 %x1, %t1
  %x1b = lshr i64 %t1, 2
  %x2 = or i64 %x1a, %x1b
  %nmp1 = xor i64 %mp1, -1
  %mk2 = and i64 %mk1, %nmp1
  %p2a = shl i64 %mk2, 1
  %p2b = xor i64 %mk2, %p2a
  %p2c = shl i64 %p2b, 2
  %p2d = xor i64 %p2b, %p2c
  %p2e = shl i64 %p2d, 4
  %p2f = xor i64 %p2d, %p2e
  %p2g = shl i64 %p2f, 8
  %p2h = xor i64 %p2f, %p2g
  %p2i = shl i64 %p2h, 16
  %p2j = xor i64 %p2h, %p2i
  %p2k = shl i64 %p2j, 32
  %mp2 = xor i64 %p2j, %p2k
  %mv2 = and i64 %mp2, %m2
  %m2a = xor i64 %m2, %mv2
  %m2b = lshr i64 %mv2, 4
  %m3 = or i64 %m2a, %m2b
  %t2 = and i64 %x2, %mv2
  %x2a = xor i64 %x2, %t2
  %x2b = lshr i64 %t2, 4
  %x3 = or i64 %x2a, %x2b
  %nmp2 = xor i64 %mp2, -1
  %mk3 = and i64 %mk2, %nmp2
  %p3a = shl i64 %mk3, 1
  %p3b = xor i64 %mk3, %p3a
  %p3c = shl i64 %p3b, 2
  %p3d = xor i64 %p3b, %p3c
  %p3e = shl i64 %p3d, 4
  %p3f = xor i64 %p3d, %p3e
  %p3g = shl i64 %p3f, 8
  %p3h = xor i64 %p3f, %p3g
  %p3i = shl i64 %p3h, 16
  %p3j = xor i64 %p3h, %p3i
  %p3k = shl i64 %p3j, 32
  %mp3 = xor i64 %p3j, %p3k
  %mv3 = and i64 %mp3, %m3
  %m3a = xor i64 %m3, %mv3
  %m3b = lshr i64 %mv3, 8
  %m4 = or i64 %m3a, %m3b
  %t3 = and i64 %x3, %mv3
  %x3a = xor i64 %x3, %t3
  %x3b = lshr i64 %t3, 8
  %x4 = or i64 %x3a, %x3b
  %nmp3 = xor i64 %mp3, -1
  %mk4 = and i64 %mk3, %nmp3
  %p4a = shl i64 %mk4, 1
  %p4b = xor i64 %mk4, %p4a
  %p4c = shl i64 %p4b, 2
  %p4d = xor i64 %p4b, %p4c
  %p4e = shl i64 %p4d, 4
  %p4f = xor i64 %p4d, %p4e
  %p4g = shl i64 %p4f, 8
  %p4h = xor i64 %p4f, %p4g
  %p4i = shl i64 %p4h, 16
  %p4j = xor i64 %p4h, %p4i
  %p4k = shl i64 %p4j, 32
  %mp4 = xor i64 %p4j, %p4k
  %mv4 = and i64 %mp4, %m4
  %m4a = xor i64 %m4, %mv4
  %m4b = lshr i64 %mv4, 16
  %m5 = or i64 %m4a, %m4b
  %t4 = and i64 %x4, %mv4
  %x4a = xor i64 %x4, %t4
  %x4b = lshr i64 %t4, 16
  %x5 = or i64 %x4a, %x4b
  %nmp4 = xor i64 %mp4, -1
  %mk5 = and i64 %mk4, %nmp4
  %p5a = shl i64 %mk5, 1
  %p5b = xor i64 %mk5, %p5a
  %p5c = shl i64 %p5b, 2
  %p5d = xor i64 %p5b, %p5c
  %p5e = shl i64 %p5d, 4
  %p5f = xor i64 %p5d, %p5e
  %p5g = shl i64 %p5f, 8
  %p5h = xor i64 %p5f, %p5g
  %p5i = shl i64 %p5h, 16
  %p5j = xor i64 %p5h, %p5i
  %p5k = shl i64 %p5j, 32
  %mp5 = xor i64 %p5j, %p5k
  %mv5 = and i64 %mp5, %m5
  %t5 = and i64 %x5, %mv5
  %x5a = xor i64 %x5, %t5
  %x5b = lshr i64 %t5, 32
  %x6 = or i64 %x5a, %x5b
  ret i64 %x6
}
";

/// Precomputes the 6 parallel-prefix butterfly stage masks `(mv, m_before_stage)` for a
/// compile-time constant mask `m_val` (masked to `bits`, where `bits` is 32 or 64).
///
/// For `bits == 32`, `stages[5]` (`shift = 32`) is always `(0, _)`.
pub(super) fn stage_masks(m_val: u64, bits: u32) -> [(u64, u64); 6] {
    let full = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut m = m_val & full;
    let mut mk = (!m) << 1;
    let mut out = [(0u64, 0u64); 6];
    let stage_count = if bits == 32 { 5 } else { 6 };
    for (i, slot) in out.iter_mut().enumerate().take(stage_count) {
        let mut mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        mp ^= mp << 32;
        let mv = mp & m;
        *slot = (mv, m);
        if i + 1 < stage_count {
            let s = 1u32 << i;
            m = (m ^ mv) | (mv >> s);
            mk &= !mp;
        }
    }
    out
}

/// Evaluates `pdep`/`pext` at lift time when both `src` and `m_val` are compile-time constants.
pub(super) fn eval_const_pdep_pext(is_pdep: bool, src: u64, m_val: u64, bits: u32) -> u64 {
    let full = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut m = m_val & full;
    let mut s = src & full;
    let mut res = 0u64;
    if is_pdep {
        while m != 0 {
            let low = m & m.wrapping_neg();
            if (s & 1) != 0 {
                res |= low;
            }
            m ^= low;
            s >>= 1;
        }
    } else {
        let mut k = 1u64;
        while m != 0 {
            let low = m & m.wrapping_neg();
            if (s & low) != 0 {
                res |= k;
            }
            m ^= low;
            k <<= 1;
        }
    }
    res & full
}

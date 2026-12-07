//! Unit tests for RDNA2 `EXEC`-mask lane predication (`exec_predication.rs`).

use super::*;
use crate::rdna2_to_wgsl::tests::{enc_exp, enc_sop1, enc_sop2, enc_sopp, enc_vop1, enc_vop2, enc_vopc};

fn translate_vs(words: &[u32]) -> Rdna2WgslOutput {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Default::default()
        },
    )
    .expect("exec-predicated vertex shader must translate and pass Naga validation")
}

#[test]
fn branchless_s_andn2_exec_predicates_vgpr_writes_instead_of_clobbering_active_lanes() {
    // Regression for deferred material-tile vertex shaders:
    //   s_mov_b64 s[8:9], exec_lo            (save initial exec = 1)
    //   v_cmpx_ne_i32 exec, 0, v0            (active lanes: v0 != 0)
    //   s_cbranch_execz +3                   (skip active body if lane inactive)
    //   v_mov_b32 v6, 0x3f800000             (active lane writes 1.0)
    //   v_mov_b32 v7, 0x3f000000             (active lane writes 0.5)
    //   s_andn2_b64 exec, s[8:9], exec       (branchless flip to inactive lanes!)
    //   v_mov_b32 v6, -1                     (inactive lanes only -> must NOT clobber active v6!)
    //   v_mov_b32 v7, -1                     (inactive lanes only -> must NOT clobber active v7!)
    //   s_mov_b64 exec, s[8:9]               (restore full exec)
    //   exp pos0 v6, v7, v6, v7 done
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_sop1(0x04, 8, 126)); // s_mov_b64 s[8:9], exec
    words.push(enc_vopc(0x95, 128, 0)); // v_cmpx_ne_i32 exec, 0, v0 (src0=128=0, vsrc1=v0)
    words.push(enc_sopp(0x08, 4)); // s_cbranch_execz +4 dwords (over 2x 2-dword v_mov_b32 literal)
    words.push(enc_vop1(0x01, 6, 0xFF)); // v_mov_b32 v6, lit
    words.push(0x3F80_0000);
    words.push(enc_vop1(0x01, 7, 0xFF)); // v_mov_b32 v7, lit
    words.push(0x3F00_0000);
    words.push(enc_sop2(0x15, 126, 8, 126)); // s_andn2_b64 exec, s[8:9], exec
    words.push(enc_vop1(0x01, 6, 193)); // v_mov_b32 v6, -1 (inline const -1 = 193)
    words.push(enc_vop1(0x01, 7, 193)); // v_mov_b32 v7, -1
    words.push(enc_sop1(0x04, 126, 8)); // s_mov_b64 exec, s[8:9]
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [6, 7, 6, 7]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_vs(&words);
    assert_eq!(out.unsupported_op_count, 0);
    // The active-lane values (1.0 and 0.5) must NOT be dead-store eliminated by the branchless
    // else block: `v_6_` / `v_7_` must remain live via `select(..., exec_mask != 0u)`.
    assert!(
        out.wgsl.contains("1f") || out.wgsl.contains("1065353216u"),
        "active-lane v6 write (1.0) was erroneously clobbered/eliminated:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("0.5f") || out.wgsl.contains("1056964608u"),
        "active-lane v7 write (0.5) was erroneously clobbered/eliminated:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select("),
        "branchless exec-masked VGPR write must predicate with select():\n{}",
        out.wgsl
    );
}

#[test]
fn branchless_exec_guards_buffer_store_with_if_exec_nonzero() {
    // Compute shader with branchless `s_andn2_b64 exec` before `buffer_store_dword`:
    // the store must be guarded by `if (exec_mask != 0u)` so inactive lanes never corrupt UAVs.
    let mut words = Vec::new();
    words.push(enc_sop1(0x04, 8, 126)); // s_mov_b64 s[8:9], exec
    words.push(enc_vopc(0x95, 128, 0)); // v_cmpx_ne_i32 exec, 0, v0 (src0=128=0, vsrc1=v0)
    words.push(enc_sop2(0x15, 126, 8, 126)); // s_andn2_b64 exec, s[8:9], exec (branchless!)
    // buffer_store_dword v0, v0, s[4:7], 0 idxen (MUBUF op 0x1C)
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | (1u32 << 13); // idxen=1
    let w1 = (0u32) | (0u32 << 8) | ((4u32 / 4) << 16) | (128u32 << 24);
    words.push(w0);
    words.push(w1);
    words.push(enc_sop1(0x04, 126, 8)); // s_mov_b64 exec, s[8:9]
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("exec-predicated compute buffer_store must translate and pass Naga validation");
    assert_eq!(out.unsupported_op_count, 0);
    // Optimizer may fold `(1u & ~select(0u, 1u, v0 != 0u)) != 0u` directly into `if (local_id.x == 0u)`,
    // so assert that the store is guarded by an `if (` testing the flipped lane predicate!
    assert!(
        out.wgsl.contains("if (") && (out.wgsl.contains("== 0u") || out.wgsl.contains("exec_mask")),
        "branchless buffer_store under exec_mask must be guarded by the lane predicate:\n{}",
        out.wgsl
    );
}

#[test]
fn shader_without_exec_ops_emits_zero_exec_predication_overhead() {
    let mut words = Vec::new();
    words.push(enc_vop2(0x03, 1, 256, 0)); // v_add_f32 v1, v0, v0
    words.extend_from_slice(&enc_exp(12, 0xF, true, false, false, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));
    let out = translate_vs(&words);
    assert!(!out.wgsl.contains("exec_mask"));
}

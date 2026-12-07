#![forbid(unsafe_code)]

use crate::rdna2::decode_program;
use crate::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
use crate::wave_emul::interp::{Val, call_function};

use super::cascade_opt::{
    CascadePlan, collapse_cascade, optimize_structured, try_eliminate_trivial_breakable,
};
use super::{
    BranchKind, ControlFlowGraph, StructuredNode, emit_wgsl_control_flow, structure_cfg,
};

// ---------------------------------------------------------------------------
// Local RDNA2 encoders & Naga round-trip helpers
// ---------------------------------------------------------------------------

fn enc_sopp(op: u8, simm16: i16) -> u32 {
    0xBF80_0000 | (u32::from(op) << 16) | u32::from(simm16 as u16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    0xBE80_0000 | (u32::from(sdst) << 16) | (u32::from(op) << 8) | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    0x8000_0000
        | (u32::from(op) << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    0xBF00_0000 | (u32::from(op) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u8) -> u32 {
    0x7E00_0000 | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0)
}

fn enc_exp(
    target: u8,
    en: u8,
    compr: bool,
    done: bool,
    vm: bool,
    vsrc: [u8; 4],
) -> [u32; 2] {
    let w0 = 0xF800_0000
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn branch_simm(from_byte: usize, to_byte: usize) -> i16 {
    let delta = to_byte as isize - (from_byte as isize + 4);
    assert_eq!(delta % 4, 0, "branch delta must be dword-aligned");
    i16::try_from(delta / 4).expect("branch offset fits simm16")
}

fn branch_sopp_op(kind: BranchKind) -> u8 {
    match kind {
        BranchKind::Unconditional => 0x02,
        BranchKind::Scc0 => 0x04,
        BranchKind::Scc1 => 0x05,
        BranchKind::Vccz => 0x06,
        BranchKind::Vccnz => 0x07,
        BranchKind::Execz => 0x08,
        BranchKind::Execnz => 0x09,
    }
}

/// Validate `wgsl` with Naga, emit it back via Naga's WGSL backend, and re-parse + re-validate
/// the round-tripped WGSL.
fn assert_naga_roundtrip_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{wgsl}\nerror: {}", e.emit_to_string(wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed:\n{wgsl}\nerror: {e:#?}"));
    let roundtrip = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .unwrap_or_else(|e| panic!("WGSL write_string failed:\n{wgsl}\nerror: {e}"));
    let module2 = naga::front::wgsl::parse_str(&roundtrip).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip parse failed:\n{roundtrip}\nerror: {}",
            e.emit_to_string(&roundtrip)
        )
    });
    validator
        .validate(&module2)
        .unwrap_or_else(|e| panic!("WGSL round-trip validation failed:\n{roundtrip}\nerror: {e}"));
}

fn wrap_wgsl_body(body: &str) -> String {
    format!(
        "@compute @workgroup_size(1)\nfn main() {{\n    var scc: bool = false;\n    var vcc: u32 = 0u;\n    var exec_mask: u32 = 1u;\n{body}}}\n"
    )
}

fn has_breakable(node: &StructuredNode) -> bool {
    match node {
        StructuredNode::Breakable { .. } => true,
        StructuredNode::Seq(items) => items.iter().any(has_breakable),
        StructuredNode::If {
            then_branch,
            else_branch,
            ..
        } => has_breakable(then_branch) || else_branch.as_deref().is_some_and(has_breakable),
        StructuredNode::Loop { body } => has_breakable(body),
        StructuredNode::IfSel { then_branch, .. } => has_breakable(then_branch),
        _ => false,
    }
}

fn eval_pixel_mrt0_r(wgsl: &str) -> f32 {
    let mut module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL");
    let mut func = module.entry_points.remove(0).function;
    let args = vec![Val::U(0); func.arguments.len()];
    func.name = Some("probe_ps".into());
    module.functions.append(func, naga::Span::UNDEFINED);
    let res = call_function(&module, "probe_ps", args);
    match &res.comps()[0].comps()[0] {
        Val::F(v) => *v,
        other => panic!("expected f32 mrt0.x, got {other:?}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelOutcome {
    Fallthrough,
    Break(u32),
    Continue(u32),
}

/// Evaluate a collapsed cascade `StructuredNode` against an initial `_pg6_sel` value.
fn eval_cascade_node(node: Option<&StructuredNode>, init_sel: u32) -> SelOutcome {
    fn step(n: &StructuredNode, sel: &mut u32) -> Option<SelOutcome> {
        match n {
            StructuredNode::Seq(items) => {
                for item in items {
                    if let Some(out) = step(item, sel) {
                        return Some(out);
                    }
                }
                None
            }
            StructuredNode::SetSel(v) => {
                *sel = *v;
                None
            }
            StructuredNode::IfSel { value, then_branch } => {
                let cond = if *value == 0 {
                    *sel != 0
                } else {
                    *sel == *value
                };
                if cond { step(then_branch, sel) } else { None }
            }
            StructuredNode::Break => Some(SelOutcome::Break(*sel)),
            StructuredNode::Continue => Some(SelOutcome::Continue(*sel)),
            other => panic!("unexpected node in cascade: {other:?}"),
        }
    }
    let mut sel = init_sel;
    match node.and_then(|n| step(n, &mut sel)) {
        Some(out) => out,
        None => {
            assert_eq!(sel, init_sel);
            SelOutcome::Fallthrough
        }
    }
}

/// Reference semantics of the uncollapsed `O(K)` cascade for any `(break_code, cont_code, outer_codes)`.
fn reference_cascade(
    break_code: Option<u32>,
    cont_code: Option<u32>,
    outer_codes: &[u32],
    init_sel: u32,
) -> SelOutcome {
    if init_sel == 0 {
        return SelOutcome::Fallthrough;
    }
    if break_code == Some(init_sel) {
        return SelOutcome::Break(0);
    }
    if cont_code == Some(init_sel) {
        return SelOutcome::Continue(0);
    }
    if outer_codes.contains(&init_sel) {
        return SelOutcome::Break(init_sel);
    }
    unreachable!("invalid selector {init_sel} not in active code set");
}

// ---------------------------------------------------------------------------
// 1. Exhaustive tests for all 8 (break_code, cont_code, has_outer) combinations
// ---------------------------------------------------------------------------

#[test]
fn collapse_cascade_all_8_combinations_semantically_equivalent_and_valid_wgsl() {
    let bc = 3u32;
    let cc = 4u32;
    let outer_codes = [7u32, 9, 11, 15, 21];
    let empty_cfg = ControlFlowGraph::from_instructions(&[]);

    for break_code in [None, Some(bc)] {
        for cont_code in [None, Some(cc)] {
            for has_outer in [false, true] {
                let plan = CascadePlan {
                    break_code,
                    cont_code,
                    has_outer,
                };
                let collapsed = collapse_cascade(plan);
                assert_eq!(collapsed.is_none(), plan.is_empty());

                // Build exact domain of selector values reachable after this construct.
                let mut active = vec![0u32];
                if let Some(b) = break_code {
                    active.push(b);
                }
                if let Some(c) = cont_code {
                    active.push(c);
                }
                if has_outer {
                    active.extend_from_slice(&outer_codes);
                }

                for &sel in &active {
                    let expected = reference_cascade(
                        break_code,
                        cont_code,
                        if has_outer { &outer_codes } else { &[] },
                        sel,
                    );
                    let actual = eval_cascade_node(collapsed.as_ref(), sel);
                    assert_eq!(
                        actual, expected,
                        "mismatch for plan={plan:?}, sel={sel}, node={collapsed:#?}"
                    );
                }

                // Wrap inside a Loop so `break`/`continue` are valid WGSL and check exact WGSL shape + Naga round-trip.
                if let Some(node) = collapsed {
                    let wrapped = StructuredNode::Loop {
                        body: Box::new(StructuredNode::Seq(vec![
                            StructuredNode::SetSel(bc),
                            node,
                            StructuredNode::Break,
                        ])),
                    };
                    let body = emit_wgsl_control_flow(&wrapped, &empty_cfg, |_| String::new());
                    let wgsl = wrap_wgsl_body(&body);
                    assert_naga_roundtrip_valid(&wgsl);

                    match (break_code, cont_code, has_outer) {
                        (Some(_), None, false) => {
                            assert!(wgsl.contains("if (_pg6_sel == 3u)"), "{wgsl}");
                            assert!(!wgsl.contains("_pg6_sel != 0u"), "{wgsl}");
                        }
                        (None, Some(_), false) => {
                            assert!(wgsl.contains("if (_pg6_sel == 4u)"), "{wgsl}");
                            assert!(!wgsl.contains("_pg6_sel != 0u"), "{wgsl}");
                        }
                        (Some(_), None, true) => {
                            assert_eq!(wgsl.matches("if (_pg6_sel != 0u)").count(), 1, "{wgsl}");
                            assert!(
                                wgsl.contains("_pg6_sel = select(_pg6_sel, 0u, _pg6_sel == 3u);"),
                                "{wgsl}"
                            );
                        }
                        (None, None, true) => {
                            assert_eq!(wgsl.matches("if (_pg6_sel != 0u)").count(), 1, "{wgsl}");
                            assert!(!wgsl.contains("=="), "{wgsl}");
                        }
                        (Some(_), Some(_), true) => {
                            assert_eq!(wgsl.matches("if (_pg6_sel != 0u)").count(), 1, "{wgsl}");
                            assert!(wgsl.contains("if (_pg6_sel == 4u)"), "{wgsl}");
                            assert!(
                                wgsl.contains("_pg6_sel = select(_pg6_sel, 0u, _pg6_sel == 3u);"),
                                "{wgsl}"
                            );
                        }
                        (None, Some(_), true) | (Some(_), Some(_), false) => {
                            assert_eq!(wgsl.matches("if (_pg6_sel != 0u)").count(), 1, "{wgsl}");
                            assert!(wgsl.contains("if (_pg6_sel == 4u)"), "{wgsl}");
                            assert!(!wgsl.contains("select("), "{wgsl}");
                        }
                        (None, None, false) => unreachable!(),
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. O(D * K) -> O(D) cascade collapse on multi-exit loops & nested ladders
// ---------------------------------------------------------------------------

#[test]
fn multi_exit_loop_ladder_collapses_cascade_from_o_dk_to_o_d() {
    // Build a natural loop with K = 6 distinct exit targets, producing a D-deep ladder
    // of enclosing breakable blocks. Without cascade collapse, each depth d in 1..=K emits
    // up to K equality checks (O(D * K) = ~21 checks). With O(1) collapse, every enclosing
    // depth emits at most ONE `if (_pg6_sel != 0u)` (or single `==` at the outermost target).
    let k = 6usize;
    let nop = enc_sopp(0x00, 0);
    let end = enc_sopp(0x01, 0);

    // Layout (1 dword per instruction):
    // 0: pre-loop nop
    // 1: loop header nop
    // 2 .. 2+k: k conditional exits jumping to exit_block[m]
    // 2+k: loop latch back to 1
    // 3+k: normal exit branch -> join
    // for m in 0..k: exit_block[m] = nop; branch -> join
    // join: end
    let header_idx = 1usize;
    let latch_idx = 2 + k;
    let normal_exit_idx = latch_idx + 1;
    let first_exit_block = normal_exit_idx + 1;
    let join_idx = first_exit_block + 2 * k;

    let mut words = Vec::with_capacity(join_idx + 1);
    words.push(nop); // 0
    words.push(nop); // 1: header
    let kinds = [
        BranchKind::Scc0,
        BranchKind::Vccz,
        BranchKind::Execz,
        BranchKind::Scc1,
        BranchKind::Vccnz,
        BranchKind::Execnz,
    ];
    for m in 0..k {
        let from_idx = words.len();
        let target_idx = first_exit_block + 2 * m;
        words.push(enc_sopp(
            branch_sopp_op(kinds[m % kinds.len()]),
            branch_simm(from_idx * 4, target_idx * 4),
        ));
    }
    // Latch back to header
    words.push(enc_sopp(
        branch_sopp_op(BranchKind::Vccnz),
        branch_simm(latch_idx * 4, header_idx * 4),
    ));
    // Normal exit -> join
    words.push(enc_sopp(
        branch_sopp_op(BranchKind::Unconditional),
        branch_simm(normal_exit_idx * 4, join_idx * 4),
    ));
    for _ in 0..k {
        words.push(nop);
        let br_idx = words.len();
        words.push(enc_sopp(
            branch_sopp_op(BranchKind::Unconditional),
            branch_simm(br_idx * 4, join_idx * 4),
        ));
    }
    words.push(end);

    let insts = decode_program(&words_to_bytes(&words));
    let cfg = ControlFlowGraph::from_instructions(&insts);
    let node = structure_cfg(&cfg);
    assert!(node.is_fully_structured(), "{node:#?}");
    assert!(node.uses_selector(), "{node:#?}");

    let body = emit_wgsl_control_flow(&node, &cfg, |_| String::new());
    let wgsl = wrap_wgsl_body(&body);
    assert_naga_roundtrip_valid(&wgsl);

    let ne_checks = wgsl.matches("if (_pg6_sel != 0u)").count();
    let eq_if_checks = wgsl.matches("if (_pg6_sel == ").count();
    let select_clears = wgsl.matches("select(_pg6_sel, 0u, _pg6_sel == ").count();

    // O(D) collapse: total `if (_pg6_sel ...)` statements across the entire 6-exit + join
    // ladder (depth D = k + 1 = 7) is at most D, NOT O(D * K) (= 28)!
    assert!(
        ne_checks >= 5,
        "expected collapsed `if (_pg6_sel != 0u)` checks in 6-exit ladder:\n{wgsl}"
    );
    assert!(
        select_clears >= 5,
        "expected branchless `select(_pg6_sel, 0u, ...)` clears in 6-exit ladder:\n{wgsl}"
    );
    assert!(
        eq_if_checks <= 1,
        "expected <= 1 legacy `if (_pg6_sel == ...)` check (at outermost level), got {eq_if_checks}:\n{wgsl}"
    );
    assert!(
        ne_checks + eq_if_checks <= k + 1,
        "expected O(D) <= {} selector branches, got {}:\n{wgsl}",
        k + 1,
        ne_checks + eq_if_checks
    );
}

#[test]
fn multi_exit_loop_full_rdna2_to_wgsl_executes_exact_for_every_exit_path() {
    // Full pixel shader with a 5-exit loop (K = 5) driven by a constant threshold `target_exit`
    // in s1: tests normal exit (0) and every early exit (1..=5), verifying:
    //   - Naga validation & WGSL round-trip
    //   - O(D) collapsed `_pg6_sel != 0u` + branchless `select(` in final Naga WGSL
    //   - Bit-exact runtime MRT0.x output via `wave_emul` for every path!
    for target_exit in 0u8..=5 {
        let mut words: Vec<u32> = Vec::new();
        // s0 = 0 (loop counter), s1 = target_exit, v1 = 0.0
        words.push(enc_sop1(0x03, 0, 128)); // s_mov_b32 s0, 0
        words.push(enc_sop1(0x03, 1, 128 + target_exit)); // s_mov_b32 s1, target_exit
        words.push(enc_vop1(0x01, 1, 128)); // v_mov_b32 v1, 0

        let header_w = words.len();
        words.push(enc_sop2(0x00, 0, 0, 129)); // s_add_u32 s0, s0, 1

        // 5 conditional exit checks: if s1 == m (m = 1..=5) jump to exit_m
        let mut exit_branch_indices = Vec::new();
        for m in 1u8..=5 {
            words.push(enc_sopc(0x00, 1, 128 + m)); // s_cmp_eq_i32 s1, m
            exit_branch_indices.push(words.len());
            words.push(0); // placeholder for s_cbranch_scc1 exit_m
        }

        // Loop latch: while s0 < 3 goto header
        words.push(enc_sopc(0x0A, 0, 131)); // s_cmp_lt_u32 s0, 3
        let latch_w = words.len();
        words.push(enc_sopp(0x05, branch_simm(latch_w * 4, header_w * 4)));

        // Normal exit: v1 = 10.0; goto join
        words.push(enc_vop1(0x01, 1, 255));
        words.push(10.0f32.to_bits());
        let normal_br_w = words.len();
        words.push(0); // placeholder for s_branch join

        // 5 distinct exit blocks writing distinct float values (1.0 .. 5.0)
        let mut exit_block_starts = Vec::new();
        let mut exit_join_branches = Vec::new();
        for m in 1u8..=5 {
            exit_block_starts.push(words.len());
            words.push(enc_vop1(0x01, 1, 255));
            words.push((f32::from(m) * 1.5).to_bits());
            exit_join_branches.push(words.len());
            words.push(0); // placeholder for s_branch join
        }

        let join_w = words.len();
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
        words.push(enc_sopp(0x01, 0)); // s_endpgm

        // Patch branch offsets
        for (idx, &br_w) in exit_branch_indices.iter().enumerate() {
            words[br_w] = enc_sopp(0x05, branch_simm(br_w * 4, exit_block_starts[idx] * 4));
        }
        words[normal_br_w] = enc_sopp(0x02, branch_simm(normal_br_w * 4, join_w * 4));
        for &br_w in &exit_join_branches {
            words[br_w] = enc_sopp(0x02, branch_simm(br_w * 4, join_w * 4));
        }

        let bytes = words_to_bytes(&words);
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate succeeds");
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(!out.wgsl.contains("switch"), "no dispatcher:\n{}", out.wgsl);
        assert_naga_roundtrip_valid(&out.wgsl);

        let got = eval_pixel_mrt0_r(&out.wgsl);
        let expected = if target_exit == 0 {
            10.0f32
        } else {
            f32::from(target_exit) * 1.5
        };
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "target_exit={target_exit}: got {got}, expected {expected}\nWGSL:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn multi_exit_loop_dynamic_input_emits_collapsed_naga_wgsl() {
    // Dynamic-input 5-exit loop driven by VGPR v0 (live-in pixel position), so `ir_opt`
    // cannot constant-fold away the loop or its selector cascade. Verifies that final
    // Naga-emitted WGSL contains O(D) `!= 0u` guards + branchless `select(` clears!
    let enc_vopc_eq_f32 = |src0: u8, vsrc1: u8| -> u32 {
        // VOPC v_cmp_eq_f32 (op 0x02): bits[31:25]=0111110 (0x7C), bits[24:17]=op, bits[16:9]=vsrc1, bits[8:0]=src0
        0x7C00_0000 | (0x02u32 << 17) | (u32::from(vsrc1) << 9) | u32::from(src0)
    };
    let enc_vop2_add_f32 = |vdst: u8, src0: u8, vsrc1: u8| -> u32 {
        // VOP2 v_add_f32 (op 0x03)
        (0x03u32 << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0)
    };

    let mut words: Vec<u32> = Vec::new();
    // s0 = 0 (loop counter), v1 = v0 (dynamic input)
    words.push(enc_sop1(0x03, 0, 128)); // s0 = 0
    words.push(enc_vop1(0x01, 1, 256u16 as u8)); // v_mov_b32 v1, s0 (placeholder, overwritten below)
    words.pop();
    // Use v_add_f32 v1, 1.0, v0 so v1 depends on dynamic pixel input v0.
    words.push(enc_vop2_add_f32(1, 242, 0)); // v1 = 1.0 + v0

    let header_w = words.len();
    words.push(enc_sop2(0x00, 0, 0, 129)); // s0 += 1
    words.push(enc_vop2_add_f32(1, 242, 1)); // v1 += 1.0

    let mut exit_branch_indices = Vec::new();
    for m in 1u8..=5 {
        // v_cmp_eq_f32 vcc, (f32 literal m), v1 ; s_cbranch_vccnz exit_m
        words.push(enc_vopc_eq_f32(255, 1));
        words.push((f32::from(m) * 2.0).to_bits());
        exit_branch_indices.push(words.len());
        words.push(0); // placeholder for s_cbranch_vccnz exit_m
    }

    // Loop latch: while s0 < 4 goto header
    words.push(enc_sopc(0x0A, 0, 132));
    let latch_w = words.len();
    words.push(enc_sopp(0x05, branch_simm(latch_w * 4, header_w * 4)));

    // Normal exit: v1 = v1 + 0.5 ; goto join
    words.push(enc_vop2_add_f32(1, 240, 1));
    let normal_br_w = words.len();
    words.push(0);

    let mut exit_block_starts = Vec::new();
    let mut exit_join_branches = Vec::new();
    for m in 1u8..=5 {
        exit_block_starts.push(words.len());
        words.push(enc_vop1(0x01, 1, 255));
        words.push((f32::from(m) * 3.0).to_bits());
        exit_join_branches.push(words.len());
        words.push(0);
    }

    let join_w = words.len();
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));

    for (idx, &br_w) in exit_branch_indices.iter().enumerate() {
        words[br_w] = enc_sopp(0x07, branch_simm(br_w * 4, exit_block_starts[idx] * 4));
    }
    words[normal_br_w] = enc_sopp(0x02, branch_simm(normal_br_w * 4, join_w * 4));
    for &br_w in &exit_join_branches {
        words[br_w] = enc_sopp(0x02, branch_simm(br_w * 4, join_w * 4));
    }

    let bytes = words_to_bytes(&words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate succeeds");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("switch"), "no dispatcher:\n{}", out.wgsl);
    assert_naga_roundtrip_valid(&out.wgsl);

    let ne_count = out.wgsl.matches("!= 0u").count();
    let select_count = out.wgsl.matches("select(").count();
    let eq_if_count = out.wgsl.matches("if ((_").count();
    assert!(
        ne_count >= 4,
        "expected O(D) collapsed `!= 0u` guards (got {ne_count}) in Naga WGSL:\n{}",
        out.wgsl
    );
    assert!(
        select_count >= 4,
        "expected branchless `select(` clears (got {select_count}) in Naga WGSL:\n{}",
        out.wgsl
    );
    assert!(
        ne_count <= 6 && eq_if_count <= 15,
        "expected O(D) selector checks instead of O(D*K) in Naga WGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn three_level_nested_loop_with_break_and_continue_collapses_and_executes_exact() {
    // 3-level nested loops where L3 can:
    //   - continue L2 (multi-level continue at L3->L2 boundary)
    //   - break L2    (multi-level break at L3->L2 boundary)
    //   - break L1    (outer exit past L2 to L1 exit!)
    // Exercises the full `(Some(bc), Some(cc), true)` case in real RDNA2 -> Naga WGSL!
    for mode in 0u8..=3 {
        let mut words: Vec<u32> = Vec::new();
        // s0 = mode, s1 = L1 iter, s2 = L2 iter, s3 = L3 iter, s4 = accumulator
        words.push(enc_sop1(0x03, 0, 128 + mode)); // s0 = mode
        words.push(enc_sop1(0x03, 1, 128)); // s1 = 0
        words.push(enc_sop1(0x03, 4, 128)); // s4 = 0

        let l1_hdr = words.len();
        words.push(enc_sop2(0x00, 1, 1, 129)); // s1 += 1
        words.push(enc_sop1(0x03, 2, 128)); // s2 = 0

        let l2_hdr = words.len();
        words.push(enc_sop2(0x00, 2, 2, 129)); // s2 += 1
        words.push(enc_sop1(0x03, 3, 128)); // s3 = 0

        let l3_hdr = words.len();
        words.push(enc_sop2(0x00, 3, 3, 129)); // s3 += 1
        words.push(enc_sop2(0x00, 4, 4, 129)); // s4 += 1

        // if mode == 1 && s2 == 1 -> continue L2
        words.push(enc_sopc(0x00, 0, 129)); // s0 == 1
        let skip_c1 = words.len();
        words.push(0); // s_cbranch_scc0 next
        words.push(enc_sopc(0x00, 2, 129)); // s2 == 1
        let br_cont_l2 = words.len();
        words.push(0); // s_cbranch_scc1 l2_hdr
        let after_c1 = words.len();

        // if mode == 2 -> break L2
        words.push(enc_sopc(0x00, 0, 130)); // s0 == 2
        let br_break_l2 = words.len();
        words.push(0); // s_cbranch_scc1 l2_exit

        // if mode == 3 -> break L1 (outermost!)
        words.push(enc_sopc(0x00, 0, 131)); // s0 == 3
        let br_break_l1 = words.len();
        words.push(0); // s_cbranch_scc1 l1_exit

        // L3 latch: while s3 < 2 goto l3_hdr
        words.push(enc_sopc(0x0A, 3, 130));
        let l3_latch = words.len();
        words.push(enc_sopp(0x05, branch_simm(l3_latch * 4, l3_hdr * 4)));

        // L2 latch: while s2 < 2 goto l2_hdr
        words.push(enc_sopc(0x0A, 2, 130));
        let l2_latch = words.len();
        words.push(enc_sopp(0x05, branch_simm(l2_latch * 4, l2_hdr * 4)));

        let l2_exit = words.len();
        // L1 latch: while s1 < 2 goto l1_hdr
        words.push(enc_sopc(0x0A, 1, 130));
        let l1_latch = words.len();
        words.push(enc_sopp(0x05, branch_simm(l1_latch * 4, l1_hdr * 4)));

        let l1_exit = words.len();
        // v1 = f32(s4); export mrt0
        words.push(enc_vop1(0x06, 1, 4)); // v_cvt_f32_u32 v1, s4
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
        words.push(enc_sopp(0x01, 0));

        words[skip_c1] = enc_sopp(0x04, branch_simm(skip_c1 * 4, after_c1 * 4));
        words[br_cont_l2] = enc_sopp(0x05, branch_simm(br_cont_l2 * 4, l2_hdr * 4));
        words[br_break_l2] = enc_sopp(0x05, branch_simm(br_break_l2 * 4, l2_exit * 4));
        words[br_break_l1] = enc_sopp(0x05, branch_simm(br_break_l1 * 4, l1_exit * 4));

        let bytes = words_to_bytes(&words);
        let insts = decode_program(&bytes);
        let cfg = ControlFlowGraph::from_instructions(&insts);
        let tree = structure_cfg(&cfg);
        assert!(tree.is_fully_structured(), "{tree:#?}");
        assert!(tree.uses_selector(), "{tree:#?}");

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate succeeds");
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert_naga_roundtrip_valid(&out.wgsl);

        // Expected s4:
        // mode 0: 2 * 2 * 2 = 8
        // mode 1: L2 iter 1 runs L3 once then continues L2; L2 iter 2 runs L3 twice => 3 per L1 * 2 = 6
        // mode 2: breaks L2 on first L3 iter => 1 per L1 * 2 = 2
        // mode 3: breaks L1 on very first L3 iter => 1
        let expected = match mode {
            0 => 8.0f32,
            1 => 6.0f32,
            2 => 2.0f32,
            3 => 1.0f32,
            _ => unreachable!(),
        };
        let got = eval_pixel_mrt0_r(&out.wgsl);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "mode={mode}: got {got}, expected {expected}\nWGSL:\n{}",
            out.wgsl
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Trivial-Breakable elimination tests
// ---------------------------------------------------------------------------

#[test]
fn trivial_breakable_single_if_break_rewrites_without_loop() {
    // [Block(0), If { Scc0, then: Break, else: None }, Block(1), Block(2), Break]
    // -> [Block(0), If { Scc1, then: Seq([Block(1), Block(2)]), else: None }]
    let body = StructuredNode::Seq(vec![
        StructuredNode::Block(0),
        StructuredNode::If {
            cond_block: 0,
            cond: BranchKind::Scc0,
            then_branch: Box::new(StructuredNode::Break),
            else_branch: None,
        },
        StructuredNode::Block(1),
        StructuredNode::Block(2),
        StructuredNode::Break,
    ]);
    let node = StructuredNode::Breakable {
        body: Box::new(body),
    };
    let opt = optimize_structured(node);
    assert!(!has_breakable(&opt), "expected Breakable eliminated: {opt:#?}");
    assert_eq!(
        opt,
        StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc1,
                then_branch: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::Block(1),
                    StructuredNode::Block(2),
                ])),
                else_branch: None,
            },
        ])
    );

    let cfg = ControlFlowGraph::from_instructions(&[]);
    let wgsl = wrap_wgsl_body(&emit_wgsl_control_flow(&opt, &cfg, |_| String::new()));
    assert!(!wgsl.contains("loop {"), "expected zero fake loops:\n{wgsl}");
    assert!(wgsl.contains("if (scc)"), "expected negated if:\n{wgsl}");
    assert_naga_roundtrip_valid(&wgsl);
}

#[test]
fn trivial_breakable_variants_empty_else_multi_guard_and_return_tail() {
    // Variant A: empty suffix -> drops no-op If entirely.
    let empty_suffix = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Vccz,
                then_branch: Box::new(StructuredNode::Seq(vec![StructuredNode::Break])),
                else_branch: Some(Box::new(StructuredNode::Seq(Vec::new()))),
            },
            StructuredNode::Break,
        ])),
    };
    assert_eq!(optimize_structured(empty_suffix), StructuredNode::Block(0));

    // Variant B: else-break (`if (c) { B1 } else { break; } B2; break;`) -> `if (c) { B1; B2 }`
    let else_break = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Execnz,
                then_branch: Box::new(StructuredNode::Block(1)),
                else_branch: Some(Box::new(StructuredNode::Break)),
            },
            StructuredNode::Block(2),
            StructuredNode::Break,
        ])),
    };
    let opt_b = optimize_structured(else_break);
    assert!(!has_breakable(&opt_b), "{opt_b:#?}");
    assert_eq!(
        opt_b,
        StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Execnz,
                then_branch: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::Block(1),
                    StructuredNode::Block(2),
                ])),
                else_branch: None,
            },
        ])
    );

    // Variant C: then-break with else body (`if (c) { break; } else { B1 } B2; break;`)
    // -> `if (!c) { B1; B2 }`
    let then_break_else = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc1,
                then_branch: Box::new(StructuredNode::Break),
                else_branch: Some(Box::new(StructuredNode::Block(1))),
            },
            StructuredNode::Block(2),
            StructuredNode::Break,
        ])),
    };
    let opt_c = optimize_structured(then_break_else);
    assert!(!has_breakable(&opt_c), "{opt_c:#?}");
    assert_eq!(
        opt_c,
        StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc0,
                then_branch: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::Block(1),
                    StructuredNode::Block(2),
                ])),
                else_branch: None,
            },
        ])
    );

    // Variant D: two sequential flat `If { Break }` guards fold into nested `If` without `loop`.
    let two_guards = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc0,
                then_branch: Box::new(StructuredNode::Break),
                else_branch: None,
            },
            StructuredNode::Block(1),
            StructuredNode::If {
                cond_block: 1,
                cond: BranchKind::Vccz,
                then_branch: Box::new(StructuredNode::Break),
                else_branch: None,
            },
            StructuredNode::Block(2),
            StructuredNode::Break,
        ])),
    };
    let opt_d = optimize_structured(two_guards);
    assert!(!has_breakable(&opt_d), "{opt_d:#?}");
    assert_eq!(
        opt_d,
        StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc1,
                then_branch: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::Block(1),
                    StructuredNode::If {
                        cond_block: 1,
                        cond: BranchKind::Vccnz,
                        then_branch: Box::new(StructuredNode::Block(2)),
                        else_branch: None,
                    },
                ])),
                else_branch: None,
            },
        ])
    );

    // Variant E: Return-terminated trivial Breakable (`[B0, If(Scc0) { Break }, B1, Return]`)
    let ret_tail = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc0,
                then_branch: Box::new(StructuredNode::Break),
                else_branch: None,
            },
            StructuredNode::Block(1),
            StructuredNode::Return,
        ])),
    };
    let opt_e = optimize_structured(ret_tail);
    assert!(!has_breakable(&opt_e), "{opt_e:#?}");
    assert_eq!(
        opt_e,
        StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc1,
                then_branch: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::Block(1),
                    StructuredNode::Return,
                ])),
                else_branch: None,
            },
        ])
    );

    let cfg = ControlFlowGraph::from_instructions(&[]);
    for opt in [&opt_b, &opt_c, &opt_d, &opt_e] {
        let wgsl = wrap_wgsl_body(&emit_wgsl_control_flow(opt, &cfg, |_| String::new()));
        assert!(!wgsl.contains("loop {"), "expected zero fake loops:\n{wgsl}");
        assert_naga_roundtrip_valid(&wgsl);
    }
}

#[test]
fn redundant_and_nested_empty_breakables_inline_cleanly() {
    // Nested redundant `Breakable { [Breakable { [Block(0), Break] }, Breakable { Break }, Block(1), Break] }`
    let nested = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Breakable {
                body: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::Block(0),
                    StructuredNode::Break,
                ])),
            },
            StructuredNode::Breakable {
                body: Box::new(StructuredNode::Break),
            },
            StructuredNode::Block(1),
            StructuredNode::Break,
        ])),
    };
    let opt = optimize_structured(nested);
    assert!(!has_breakable(&opt), "{opt:#?}");
    assert_eq!(
        opt,
        StructuredNode::Seq(vec![StructuredNode::Block(0), StructuredNode::Block(1)])
    );

    // Pure empty Breakable -> empty Seq.
    let empty = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Break),
    };
    assert_eq!(optimize_structured(empty), StructuredNode::Seq(Vec::new()));
}

#[test]
fn non_trivial_and_outer_sel_breakables_are_preserved() {
    // Breakable containing SetSel targeting an outer construct MUST NOT be eliminated.
    let with_outer_sel = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc0,
                then_branch: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::SetSel(5),
                    StructuredNode::Break,
                ])),
                else_branch: None,
            },
            StructuredNode::Block(1),
            StructuredNode::Break,
        ])),
    };
    assert!(
        has_breakable(&optimize_structured(with_outer_sel)),
        "Breakable with outer SetSel must be preserved"
    );

    // Breakable with deeply nested `Break` inside `If { If { Break } }` cannot be flattened
    // without duplicating suffix blocks, so it must stay a `Breakable`.
    let nested_break = StructuredNode::Breakable {
        body: Box::new(StructuredNode::Seq(vec![
            StructuredNode::Block(0),
            StructuredNode::If {
                cond_block: 0,
                cond: BranchKind::Scc1,
                then_branch: Box::new(StructuredNode::Seq(vec![
                    StructuredNode::Block(1),
                    StructuredNode::If {
                        cond_block: 1,
                        cond: BranchKind::Execz,
                        then_branch: Box::new(StructuredNode::Break),
                        else_branch: None,
                    },
                    StructuredNode::Block(2),
                ])),
                else_branch: None,
            },
            StructuredNode::Block(3),
            StructuredNode::Break,
        ])),
    };
    assert!(
        has_breakable(&optimize_structured(nested_break.clone())),
        "non-trivial nested-if Breakable must be preserved"
    );
    assert!(
        try_eliminate_trivial_breakable(match &nested_break {
            StructuredNode::Breakable { body } => body,
            _ => unreachable!(),
        })
        .is_none()
    );
}

#[test]
fn trivial_breakable_real_rdna2_forward_guard_emits_zero_loops_and_executes_exact() {
    // Acyclic forward early-exit guard chain in a pixel shader:
    //   s0 = mode (0, 1, 2)
    //   if (s0 == 1) goto DONE (v1 = 1.0)
    //   v1 = 2.0
    //   if (s0 == 2) goto DONE
    //   v1 = 3.0
    // DONE: exp mrt0 v1 x4 ; s_endpgm
    for (mode, expected) in [(0u8, 3.0f32), (1, 1.0), (2, 2.0)] {
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 0, 128 + mode)); // s0 = mode
        words.push(enc_vop1(0x01, 1, 255)); // v1 = 1.0
        words.push(1.0f32.to_bits());
        words.push(enc_sopc(0x00, 0, 129)); // s0 == 1
        let br1 = words.len();
        words.push(0); // s_cbranch_scc1 DONE
        words.push(enc_vop1(0x01, 1, 255)); // v1 = 2.0
        words.push(2.0f32.to_bits());
        words.push(enc_sopc(0x00, 0, 130)); // s0 == 2
        let br2 = words.len();
        words.push(0); // s_cbranch_scc1 DONE
        words.push(enc_vop1(0x01, 1, 255)); // v1 = 3.0
        words.push(3.0f32.to_bits());
        let done_w = words.len();
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
        words.push(enc_sopp(0x01, 0));

        words[br1] = enc_sopp(0x05, branch_simm(br1 * 4, done_w * 4));
        words[br2] = enc_sopp(0x05, branch_simm(br2 * 4, done_w * 4));

        let bytes = words_to_bytes(&words);
        let insts = decode_program(&bytes);
        let cfg = ControlFlowGraph::from_instructions(&insts);
        let tree = structure_cfg(&cfg);
        assert!(tree.is_fully_structured(), "{tree:#?}");
        assert!(
            !has_breakable(&tree),
            "trivial early-exit guard chain should eliminate Breakable: {tree:#?}"
        );

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate succeeds");
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            !out.wgsl.contains("loop {"),
            "expected zero fake loops in WGSL:\n{}",
            out.wgsl
        );
        assert_naga_roundtrip_valid(&out.wgsl);

        let got = eval_pixel_mrt0_r(&out.wgsl);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "mode={mode}: got {got}, expected {expected}\nWGSL:\n{}",
            out.wgsl
        );
    }
}

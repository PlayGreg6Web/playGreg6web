use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{BinaryOperator, Block, Expression, Function, Literal, MathFunction, Module, Statement};

use crate::binding_pack::{RO_PACK_FN_LEN, RO_PACK_FN_U32, RO_PACK_FN_VEC4};
use crate::binding_pack_ro_hoist::{
    MAX_HOISTED_SLOTS, RO_PACK_FN_U32_PRE, RO_PACK_FN_VEC4_PRE,
    hoist_ro_pack_directory_and_dedup_const_reads,
};
use crate::ir_opt::validate_module_expression_scopes;
use crate::rdna2_to_wgsl::{
    FssmStageMetadata, Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode,
    translate_rdna2_to_wgsl,
};

fn parse_wgsl(src: &str) -> Module {
    naga::front::wgsl::parse_str(src).expect("WGSL fixture must parse")
}

fn validate_and_emit_wgsl(module: &Module) -> String {
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .unwrap_or_else(|e| panic!("Naga validation failed:\n{}", e.emit_to_string("")));
    validate_module_expression_scopes(module)
        .unwrap_or_else(|e| panic!("lexical scope validation failed: {e}"));
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("WGSL emission must succeed");
    // Round-trip parse & validate emitted WGSL text.
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed:\n{e}\nWGSL:\n{wgsl}"));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&reparsed)
        .unwrap_or_else(|e| {
            panic!(
                "WGSL round-trip validation failed:\n{}\nWGSL:\n{wgsl}",
                e.emit_to_string("")
            )
        });
    wgsl
}

const RO_PACK_HELPERS_WGSL: &str = r#"
@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

fn pg6_ro_pack_u32(slot: u32, word_idx: u32) -> u32 {
    let dir_idx = slot * 2u;
    let base = pg6_ro_pack[dir_idx];
    let len = pg6_ro_pack[dir_idx + 1u];
    if (word_idx < len) {
        return pg6_ro_pack[base + word_idx];
    }
    return 0u;
}

fn pg6_ro_pack_vec4(slot: u32, vec_idx: u32) -> vec4<u32> {
    let w = vec_idx * 4u;
    return vec4<u32>(
        pg6_ro_pack_u32(slot, w),
        pg6_ro_pack_u32(slot, w + 1u),
        pg6_ro_pack_u32(slot, w + 2u),
        pg6_ro_pack_u32(slot, w + 3u),
    );
}

fn pg6_ro_pack_len(slot: u32) -> u32 {
    return pg6_ro_pack[slot * 2u + 1u];
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalVal {
    U32(u32),
    Bool(bool),
    Vec4([u32; 4]),
    PackPtr(u32),
}

impl EvalVal {
    fn as_u32(self) -> u32 {
        match self {
            Self::U32(v) => v,
            other => panic!("expected U32, got {other:?}"),
        }
    }
    fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }
}

/// Deterministic Naga IR interpreter for `pg6_ro_pack_u32_pre` and `pg6_ro_pack_vec4_pre`.
/// Asserts every `pg6_ro_pack[idx]` access is strictly in-bounds of `pack` and counts loads.
fn eval_ro_pack_pre_ir(
    func: &Function,
    args: &[u32],
    pack: &[u32],
    valid_end: usize,
) -> (EvalVal, usize) {
    let mut vals: Vec<Option<EvalVal>> = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        vals[h.index()] = match *expr {
            Expression::FunctionArgument(i) => Some(EvalVal::U32(args[i as usize])),
            Expression::Literal(Literal::U32(v)) => Some(EvalVal::U32(v)),
            Expression::ZeroValue(_) => Some(EvalVal::Vec4([0, 0, 0, 0])),
            _ => None,
        };
    }

    let mut loads = 0usize;
    fn run_block(
        block: &Block,
        func: &Function,
        vals: &mut [Option<EvalVal>],
        pack: &[u32],
        valid_end: usize,
        loads: &mut usize,
    ) -> Option<EvalVal> {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let v = match &func.expressions[h] {
                            Expression::Binary { op, left, right } => match op {
                                BinaryOperator::LogicalAnd => {
                                    let l = vals[left.index()].expect("lhs").as_bool();
                                    let r = vals[right.index()].expect("rhs").as_bool();
                                    EvalVal::Bool(l && r)
                                }
                                _ => {
                                    let l = vals[left.index()].expect("lhs").as_u32();
                                    let r = vals[right.index()].expect("rhs").as_u32();
                                    match op {
                                        BinaryOperator::Add => EvalVal::U32(l.wrapping_add(r)),
                                        BinaryOperator::Subtract => EvalVal::U32(l.wrapping_sub(r)),
                                        BinaryOperator::Multiply => EvalVal::U32(l.wrapping_mul(r)),
                                        BinaryOperator::Less => EvalVal::Bool(l < r),
                                        BinaryOperator::LessEqual => EvalVal::Bool(l <= r),
                                        BinaryOperator::GreaterEqual => EvalVal::Bool(l >= r),
                                        other => panic!("unexpected op {other:?}"),
                                    }
                                }
                            },
                            Expression::Math { fun, arg, arg1, .. } => {
                                let a = vals[arg.index()].expect("arg").as_u32();
                                let b = vals[arg1.expect("arg1").index()].expect("arg1").as_u32();
                                match fun {
                                    MathFunction::Min => EvalVal::U32(a.min(b)),
                                    MathFunction::Max => EvalVal::U32(a.max(b)),
                                    other => panic!("unexpected math {other:?}"),
                                }
                            }
                            Expression::Select { condition, accept, reject } => {
                                let c = vals[condition.index()].expect("cond").as_bool();
                                if c {
                                    vals[accept.index()].expect("accept")
                                } else {
                                    vals[reject.index()].expect("reject")
                                }
                            }
                            Expression::Access { index, .. } => {
                                let idx = vals[index.index()].expect("idx").as_u32();
                                EvalVal::PackPtr(idx)
                            }
                            Expression::Load { pointer } => {
                                let EvalVal::PackPtr(idx) = vals[pointer.index()].expect("ptr") else {
                                    panic!("expected PackPtr");
                                };
                                let i = idx as usize;
                                assert!(
                                    i < valid_end && i < pack.len(),
                                    "OOB speculative load at pack[{i}] (valid_end={valid_end}, pack.len={})",
                                    pack.len()
                                );
                                *loads += 1;
                                EvalVal::U32(pack[i])
                            }
                            Expression::Compose { components, .. } => {
                                assert_eq!(components.len(), 4);
                                EvalVal::Vec4([
                                    vals[components[0].index()].expect("c0").as_u32(),
                                    vals[components[1].index()].expect("c1").as_u32(),
                                    vals[components[2].index()].expect("c2").as_u32(),
                                    vals[components[3].index()].expect("c3").as_u32(),
                                ])
                            }
                            other => panic!("unexpected expr {other:?}"),
                        };
                        vals[h.index()] = Some(v);
                    }
                }
                Statement::If { condition, accept, reject } => {
                    let cond = vals[condition.index()].expect("cond").as_bool();
                    let branch = if cond { accept } else { reject };
                    if let Some(ret) = run_block(branch, func, vals, pack, valid_end, loads) {
                        return Some(ret);
                    }
                }
                Statement::Return { value: Some(v) } => {
                    return Some(vals[v.index()].expect("ret"));
                }
                other => panic!("unexpected stmt {other:?}"),
            }
        }
        None
    }

    let ret = run_block(&func.body, func, &mut vals, pack, valid_end, &mut loads)
        .expect("helper must return");
    (ret, loads)
}

fn find_fn_by_name<'a>(module: &'a Module, name: &str) -> &'a Function {
    module
        .functions
        .iter()
        .find_map(|(_, f)| (f.name.as_deref() == Some(name)).then_some(f))
        .unwrap_or_else(|| panic!("missing function `{name}`"))
}

fn count_dir_loads_in_entry(wgsl: &str) -> usize {
    let ep_start = wgsl.find("fn main").expect("main entry point");
    let ep_body = &wgsl[ep_start..];
    ep_body.matches("pg6_ro_pack[").count()
}

#[test]
fn hoists_directory_loads_inlines_len_and_prunes_original_helpers() {
    let src = format!(
        r#"{RO_PACK_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    var acc = pg6_ro_pack_len(0u) + pg6_ro_pack_len(1u) + pg6_ro_pack_len(2u);
    acc += pg6_ro_pack_u32(0u, i);
    acc += pg6_ro_pack_u32(0u, i + 1u);
    acc += pg6_ro_pack_u32(1u, i);
    acc += pg6_ro_pack_u32(1u, i + 2u);
    acc += pg6_ro_pack_u32(2u, i);
    let v0 = pg6_ro_pack_vec4(0u, i);
    let v1 = pg6_ro_pack_vec4(1u, i + 1u);
    let v2 = pg6_ro_pack_vec4(2u, i);
    acc += v0.x + v0.y + v0.z + v0.w + v1.x + v2.w;
    out_buf[i] = acc;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let stats = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert_eq!(stats.entry_points_optimized, 1);
    assert_eq!(stats.slots_hoisted, 3);
    assert_eq!(stats.len_calls_inlined, 3);
    assert_eq!(stats.u32_calls_rewritten, 5);
    assert_eq!(stats.vec4_calls_rewritten, 3);
    assert_eq!(stats.dead_helpers_pruned, 3);

    // Directory loads reduced from 2*(3 len + 5 u32 + 3*4 vec4) = 40 -> 2*3 = 6!
    assert_eq!(
        count_dir_loads_in_entry(&wgsl),
        6,
        "expected exactly 2*N_slots = 6 directory loads in entry:\n{wgsl}"
    );
    for s in 0..3 {
        assert!(wgsl.contains(&format!("_pg6_ro_base_{s}")), "WGSL:\n{wgsl}");
        assert!(wgsl.contains(&format!("_pg6_ro_len_{s}")), "WGSL:\n{wgsl}");
    }
    assert!(wgsl.contains(&format!("fn {RO_PACK_FN_U32_PRE}(")), "WGSL:\n{wgsl}");
    assert!(wgsl.contains(&format!("fn {RO_PACK_FN_VEC4_PRE}(")), "WGSL:\n{wgsl}");
    assert!(!wgsl.contains(&format!("fn {RO_PACK_FN_U32}(")), "dead orig u32 not pruned:\n{wgsl}");
    assert!(!wgsl.contains(&format!("fn {RO_PACK_FN_VEC4}(")), "dead orig vec4 not pruned:\n{wgsl}");
    assert!(!wgsl.contains(&format!("fn {RO_PACK_FN_LEN}(")), "dead orig len not pruned:\n{wgsl}");

    // Idempotent on second run.
    let second = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    assert_eq!(second.entry_points_optimized, 0);
    assert_eq!(second.dead_helpers_pruned, 0);
}

#[test]
fn pre_helpers_exact_oob_returns_zero_and_partial_tail_parity() {
    let src = format!(
        r#"{RO_PACK_HELPERS_WGSL}
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let a = pg6_ro_pack_u32(0u, gid.x);
    let b = pg6_ro_pack_vec4(0u, gid.x);
    out_buf[0] = a + b.x + b.y + b.z + b.w;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let _ = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    let _ = validate_and_emit_wgsl(&module);

    let fn_u32_pre = find_fn_by_name(&module, RO_PACK_FN_U32_PRE);
    let fn_vec4_pre = find_fn_by_name(&module, RO_PACK_FN_VEC4_PRE);

    let base = 10u32;
    let mut pack = vec![0xDEAD_BEEFu32; 40];
    for k in 0..16u32 {
        pack[(base + k) as usize] = 0x1000 + k;
    }

    // Reference semantics matching original `pg6_ro_pack_u32` and `pg6_ro_pack_vec4`.
    let ref_u32 = |len: u32, w: u32| -> u32 {
        if w < len {
            pack[(base + w) as usize]
        } else {
            0
        }
    };
    let ref_vec4 = |len: u32, vidx: u32| -> [u32; 4] {
        let w = vidx.wrapping_mul(4);
        [
            ref_u32(len, w),
            ref_u32(len, w.wrapping_add(1)),
            ref_u32(len, w.wrapping_add(2)),
            ref_u32(len, w.wrapping_add(3)),
        ]
    };

    // Exhaustive check across len = 0..=15 (unbound, 1/2/3-word partial tails, full fast path)
    // and vec_idx = 0..=5 plus wrapping boundary indices.
    let test_vidxs = [0u32, 1, 2, 3, 4, 5, 0x3FFF_FFFF, 0x4000_0000, 0xFFFF_FFFF];
    for len in 0..=15u32 {
        let valid_end = (base + len) as usize;
        for word_idx in [0u32, 1, 2, 3, 4, 7, 14, 15, 16, u32::MAX] {
            let (got, loads) = eval_ro_pack_pre_ir(fn_u32_pre, &[base, len, word_idx], &pack, valid_end);
            assert_eq!(got, EvalVal::U32(ref_u32(len, word_idx)), "u32_pre len={len} idx={word_idx}");
            assert_eq!(loads, usize::from(word_idx < len), "u32_pre load count len={len} idx={word_idx}");
        }
        for vidx in test_vidxs {
            let (got, loads) = eval_ro_pack_pre_ir(fn_vec4_pre, &[base, len, vidx], &pack, valid_end);
            let expected = ref_vec4(len, vidx);
            assert_eq!(got, EvalVal::Vec4(expected), "vec4_pre len={len} vidx={vidx:#x}");
            let w = vidx.wrapping_mul(4);
            if w >= len {
                assert_eq!(loads, 0, "vec4_pre OOB must perform 0 loads (len={len}, vidx={vidx:#x})");
            } else if len >= 4 && w <= len - 4 {
                assert_eq!(loads, 4, "vec4_pre fast path must perform 4 loads (len={len}, vidx={vidx:#x})");
            } else {
                assert!(
                    loads <= 3,
                    "vec4_pre branchless tail must perform <= 3 strictly in-bounds loads (len={len}, vidx={vidx:#x}, got {loads})"
                );
            }
        }
    }
}

#[test]
fn deduplicates_repeated_const_slot_and_idx_reads_across_control_flow() {
    let src = format!(
        r#"{RO_PACK_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    var acc = pg6_ro_pack_u32(0u, 7u);
    if (i > 0u) {{
        acc += pg6_ro_pack_u32(0u, 7u);
        let v = pg6_ro_pack_vec4(1u, 3u);
        acc += v.x + v.y;
    }} else {{
        acc += pg6_ro_pack_u32(0u, 7u);
        let v2 = pg6_ro_pack_vec4(1u, 3u);
        acc += v2.z + v2.w;
    }}
    // Single-occurrence const read and dynamic read remain in-place.
    acc += pg6_ro_pack_u32(0u, 9u);
    acc += pg6_ro_pack_u32(0u, i);
    out_buf[i] = acc;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let stats = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert_eq!(stats.slots_hoisted, 2);
    // 3x u32(0,7) -> 1 (saved 2); 2x vec4(1,3) -> 1 (saved 1) => 3 deduplicated calls.
    assert_eq!(stats.const_reads_deduplicated, 3);
    assert_eq!(stats.u32_calls_rewritten, 5);
    assert_eq!(stats.vec4_calls_rewritten, 2);
    assert_eq!(stats.dead_helpers_pruned, 3);

    // Count actual call sites inside `fn main`:
    // 1 hoisted u32_pre(0, 7) + 1 in-place u32_pre(0, 9) + 1 dynamic u32_pre(0, i) = 3 u32_pre calls
    // 1 hoisted vec4_pre(1, 3) = 1 vec4_pre call
    let ep_body = &wgsl[wgsl.find("fn main").unwrap()..];
    assert_eq!(ep_body.matches("pg6_ro_pack_u32_pre(").count(), 3, "WGSL:\n{wgsl}");
    assert_eq!(ep_body.matches("pg6_ro_pack_vec4_pre(").count(), 1, "WGSL:\n{wgsl}");
    assert_eq!(count_dir_loads_in_entry(&wgsl), 4, "WGSL:\n{wgsl}");
}

#[test]
fn preserves_dynamic_slot_and_caps_hoisted_slots_at_32() {
    // 1. Dynamic slot keeps original helper alive while constant slot 0 is hoisted.
    let dyn_src = format!(
        r#"{RO_PACK_HELPERS_WGSL}
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let a = pg6_ro_pack_u32(0u, gid.x);
    let b = pg6_ro_pack_u32(gid.y, gid.x);
    out_buf[0] = a + b;
}}
"#
    );
    let mut dyn_mod = parse_wgsl(&dyn_src);
    let dyn_stats = hoist_ro_pack_directory_and_dedup_const_reads(&mut dyn_mod);
    let dyn_wgsl = validate_and_emit_wgsl(&dyn_mod);
    assert_eq!(dyn_stats.slots_hoisted, 1);
    assert_eq!(dyn_stats.u32_calls_rewritten, 1);
    assert!(
        dyn_mod.functions.iter().any(|(_, f)| f.name.as_deref() == Some(RO_PACK_FN_U32))
            && dyn_wgsl.contains(&format!("fn {RO_PACK_FN_U32}")),
        "orig helper needed for dynamic slot:\n{dyn_wgsl}"
    );
    assert!(dyn_wgsl.contains(&format!("fn {RO_PACK_FN_U32_PRE}(")), "pre helper needed for const slot");

    // 2. 36 distinct constant slots: only the top 32 hottest are hoisted; remaining 4 stay on orig.
    let mut body = String::from("var acc = 0u;\n");
    for s in 0..36u32 {
        body.push_str(&format!("    acc += pg6_ro_pack_u32({s}u, gid.x);\n"));
        if s >= 4 {
            // Make slots 4..36 hotter (2 calls each) than slots 0..4 (1 call each).
            body.push_str(&format!("    acc += pg6_ro_pack_u32({s}u, gid.x + 1u);\n"));
        }
    }
    let cap_src = format!(
        r#"{RO_PACK_HELPERS_WGSL}
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    {body}
    out_buf[0] = acc;
}}
"#
    );
    let mut cap_mod = parse_wgsl(&cap_src);
    let cap_stats = hoist_ro_pack_directory_and_dedup_const_reads(&mut cap_mod);
    let cap_wgsl = validate_and_emit_wgsl(&cap_mod);
    assert_eq!(cap_stats.slots_hoisted, MAX_HOISTED_SLOTS);
    assert_eq!(cap_stats.u32_calls_rewritten, 64); // 32 hot slots * 2 calls
    assert_eq!(count_dir_loads_in_entry(&cap_wgsl), MAX_HOISTED_SLOTS * 2);
    assert!(cap_wgsl.contains("_pg6_ro_base_35"), "hot slot 35 must be hoisted:\n{cap_wgsl}");
    assert!(!cap_wgsl.contains("_pg6_ro_base_0"), "cold slot 0 must stay on orig:\n{cap_wgsl}");
    assert!(
        cap_mod.functions.iter().any(|(_, f)| f.name.as_deref() == Some(RO_PACK_FN_U32))
            && cap_wgsl.contains(&format!("fn {RO_PACK_FN_U32}")),
        "orig helper needed for overflow cold slots:\n{cap_wgsl}"
    );
}

#[test]
fn len_only_slot_omits_unused_base_and_pre_helpers() {
    let src = format!(
        r#"{RO_PACK_HELPERS_WGSL}
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    out_buf[gid.x] = pg6_ro_pack_len(2u) + pg6_ro_pack_len(2u);
}}
"#
    );
    let mut module = parse_wgsl(&src);
    let stats = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert_eq!(stats.slots_hoisted, 1);
    assert_eq!(stats.len_calls_inlined, 2);
    assert_eq!(stats.dead_helpers_pruned, 3);
    assert_eq!(count_dir_loads_in_entry(&wgsl), 1, "only len load should be emitted:\n{wgsl}");
    assert!(wgsl.contains("_pg6_ro_len_2"));
    assert!(!wgsl.contains("_pg6_ro_base_2"));
    assert!(!wgsl.contains(RO_PACK_FN_U32_PRE));
    assert!(!wgsl.contains(RO_PACK_FN_VEC4_PRE));
}

// ---------------------------------------------------------------------------
// RDNA2 instruction encoders for end-to-end exact hardware LDS sizing tests
// ---------------------------------------------------------------------------

fn enc_vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> [u8; 4] {
    let word = ((op & 0x3F) << 25) | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF);
    word.to_le_bytes()
}

fn enc_ds(op: u32, offset0: u32, offset1: u32, addr: u32, data0: u32, data1: u32, vdst: u32) -> [u8; 8] {
    let w0 = (0x36u32 << 26)
        | ((op & 0xFF) << 18)
        | ((offset1 & 0xFF) << 8)
        | (offset0 & 0xFF);
    let w1 = ((vdst & 0xFF) << 24)
        | ((data1 & 0xFF) << 16)
        | ((data0 & 0xFF) << 8)
        | (addr & 0xFF);
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&w0.to_le_bytes());
    out[4..].copy_from_slice(&w1.to_le_bytes());
    out
}

fn enc_mubuf_store(srsrc_quad: u32, vaddr: u32, vdata: u32, soffset_idx: u32) -> [u8; 8] {
    let w0 = (0x38u32 << 26) | (0x1Cu32 << 18) | (1u32 << 12); // buffer_store_dword offen
    let w1 = ((soffset_idx & 0xFF) << 24)
        | ((srsrc_quad & 0x1F) << 16)
        | ((vdata & 0xFF) << 8)
        | (vaddr & 0xFF);
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&w0.to_le_bytes());
    out[4..].copy_from_slice(&w1.to_le_bytes());
    out
}

fn enc_s_endpgm() -> [u8; 4] {
    ((0x2Fu32 << 25) | (0x01u32 << 16)).to_le_bytes()
}

fn rsrc2_with_lds_blocks(lds_blocks_512b: u32) -> u32 {
    // USER_SGPR = 4 (bits 5:1), TGID_X_EN = 1 (bit 7), LDS_SIZE = bits 23:15
    (4u32 << 1) | (1u32 << 7) | ((lds_blocks_512b & 0x1FF) << 15)
}

fn make_dynamic_lds_shader(offset_bytes: u16) -> Vec<u8> {
    let mut code = Vec::new();
    // v2 = v0 << 2 (unbounded dynamic LDS byte offset)
    code.extend_from_slice(&enc_vop2(0x1A, 2, 128 + 2, 0));
    let off0 = u32::from(offset_bytes & 0xFF);
    let off1 = u32::from((offset_bytes >> 8) & 0xFF);
    code.extend_from_slice(&enc_ds(0x0D, off0, off1, 2, 0, 0, 0)); // ds_write_b32
    code.extend_from_slice(&enc_ds(0x36, off0, off1, 2, 0, 0, 3)); // ds_read_b32
    code.extend_from_slice(&enc_mubuf_store(0, 0, 3, 128));
    code.extend_from_slice(&enc_s_endpgm());
    code
}

#[test]
fn exact_hardware_lds_sizing_from_compute_pgm_rsrc2_metadata() {
    let dyn_shader = make_dynamic_lds_shader(0);

    let translate_with_lds_blocks = |code: &[u8], blocks: Option<u32>| -> String {
        let fssm_meta = blocks.map(|b| FssmStageMetadata {
            cs_pgm_rsrc2: Some(rsrc2_with_lds_blocks(b)),
            cs_num_threads: Some([64, 1, 1]),
            ..FssmStageMetadata::default()
        });
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::Subgroups,
            fssm_meta,
            ..Rdna2TranslateOptions::default()
        };
        let out = translate_rdna2_to_wgsl(code, &opts).expect("compute shader must translate");
        assert!(out.naga_validated);
        out.wgsl
    };

    // No metadata & LDS_SIZE == 0 preserve 4096-dword (16 KiB) fallback.
    assert!(translate_with_lds_blocks(&dyn_shader, None).contains("var<workgroup> lds: array<u32, 4096>;"));
    assert!(translate_with_lds_blocks(&dyn_shader, Some(0)).contains("var<workgroup> lds: array<u32, 4096>;"));

    // 1 block = 512 B -> 128 dwords.
    assert!(translate_with_lds_blocks(&dyn_shader, Some(1)).contains("var<workgroup> lds: array<u32, 128>;"));
    // 2 blocks = 1024 B -> 256 dwords.
    assert!(translate_with_lds_blocks(&dyn_shader, Some(2)).contains("var<workgroup> lds: array<u32, 256>;"));
    // 3 blocks = 1536 B (384 dwords) -> rounds up to next power-of-2 = 512 dwords.
    assert!(translate_with_lds_blocks(&dyn_shader, Some(3)).contains("var<workgroup> lds: array<u32, 512>;"));
    // 4 blocks = 2048 B -> 512 dwords.
    assert!(translate_with_lds_blocks(&dyn_shader, Some(4)).contains("var<workgroup> lds: array<u32, 512>;"));
    // 128 blocks = 64 KiB -> clamped to WebGPU baseline 16 KiB = 4096 dwords.
    assert!(translate_with_lds_blocks(&dyn_shader, Some(128)).contains("var<workgroup> lds: array<u32, 4096>;"));

    // Static immediate offset:1024 requires >= 257 dwords -> clamps UP to 512 dwords even if
    // metadata under-reports LDS_SIZE = 1 (512 B = 128 dwords).
    let off_shader = make_dynamic_lds_shader(1024);
    assert!(
        translate_with_lds_blocks(&off_shader, Some(1))
            .contains("var<workgroup> lds: array<u32, 512>;")
    );

    // Statically bounded 64-dword shader keeps tighter proven 64-dword allocation even with LDS_SIZE = 1 (512 B).
    let mut bounded = Vec::new();
    bounded.extend_from_slice(&enc_vop2(0x1B, 2, 128 + 63, 0)); // v2 = v0 & 63
    bounded.extend_from_slice(&enc_vop2(0x1A, 2, 128 + 2, 2)); // v2 <<= 2
    bounded.extend_from_slice(&enc_ds(0x0D, 0, 0, 2, 0, 0, 0));
    bounded.extend_from_slice(&enc_ds(0x36, 0, 0, 2, 0, 0, 3));
    bounded.extend_from_slice(&enc_mubuf_store(0, 0, 3, 128));
    bounded.extend_from_slice(&enc_s_endpgm());
    assert!(
        translate_with_lds_blocks(&bounded, Some(1))
            .contains("var<workgroup> lds: array<u32, 64>;")
    );
}

#[test]
fn ro_pack_followed_by_ro_hoist_end_to_end_compaction_and_roundtrip() {
    use std::collections::BTreeSet;
    use crate::binding_pack::{
        StageBindingLimits, compact_module_bindings_with_packs,
    };
    use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

    // Build an over-limit module (16 uniform CBVs + 15 RW SBs + 2 RO SBs = 33 buffers > 12 UB + 16 SB)
    // so `compact_module_bindings_with_packs` triggers `ro_pack`, then run `hoist_ro_pack_*`.
    let mut src = String::from("struct Rdna2Cbv4 { data: array<vec4<u32>, 4>, };\n");
    let mut bindings = Vec::new();
    for i in 0..16u32 {
        src.push_str(&format!("@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv4;\n"));
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(3),
            source: Some(WgslBindingSource::Table { user_sgpr: 0, table_byte_offset: i * 16 }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..15u32 {
        let b = 16 + i;
        src.push_str(&format!("@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;\n"));
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "storage",
            name: format!("rw{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table { user_sgpr: 2, table_byte_offset: i * 16 }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..2u32 {
        let b = 31 + i;
        src.push_str(&format!("@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;\n"));
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "read-only-storage",
            name: format!("ro{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: i * 16 }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    src.push_str("@compute @workgroup_size(64, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
    src.push_str("    let idx = gid.x;\n    var acc = 0u;\n");
    for i in 0..16u32 {
        // Read both repeated const element and vec4 from each CBV.
        src.push_str(&format!("    let v{i} = cb{i}.data[0];\n"));
        src.push_str(&format!("    acc += v{i}.x + cb{i}.data[1].y + cb{i}.data[1].y;\n"));
    }
    src.push_str("    acc += ro0[idx] + ro0[2u] + ro0[2u] + arrayLength(&ro0) + ro1[idx] + arrayLength(&ro1);\n");
    for i in 0..15u32 {
        src.push_str(&format!("    rw{i}[idx] = acc + {i}u;\n"));
    }
    src.push_str("}\n");

    let mut module = parse_wgsl(&src);
    let (_pack_stats, ro_pack, _st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    let rp = ro_pack.expect("over-limit module must activate ro_pack");
    assert!(rp.entries.len() >= 5, "expected packed slots, got {}", rp.entries.len());

    let hoist_stats = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert_eq!(hoist_stats.entry_points_optimized, 1);
    assert_eq!(hoist_stats.slots_hoisted, rp.entries.len());
    assert!(hoist_stats.const_reads_deduplicated >= 1, "expected const reads deduped: {hoist_stats:?}");
    assert!(hoist_stats.dead_helpers_pruned >= 1, "expected orig ro_pack helpers pruned: {hoist_stats:?}");
    assert_eq!(
        count_dir_loads_in_entry(&wgsl),
        rp.entries.len() * 2,
        "expected exactly 2*N_slots directory loads:\n{wgsl}"
    );
    assert!(
        !module.functions.iter().any(|(_, f)| matches!(
            f.name.as_deref(),
            Some(RO_PACK_FN_U32 | RO_PACK_FN_VEC4 | RO_PACK_FN_LEN)
        )),
        "all original ro_pack helpers should be pruned when all slots are constant"
    );
}

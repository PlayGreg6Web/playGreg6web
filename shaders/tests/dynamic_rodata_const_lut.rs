//! Dynamic PC-relative `.rodata` LUT lowering to WGSL `const` `array<u32, N>` (`#663`, `#2419`).
//!
//! Verifies that RDNA2 dynamic PC-relative constant-table reads:
//!   `s_getpc_b64` + `s_add_u32`/`s_addc_u32` + `(s_lshl_b64 dyn_idx, 2)` (or `s_lshl2_add_u32` /
//!   loop induction) -> `s_load_dword` / `s_load_dwordx2` / `s_load_dwordx4`
//! lower cleanly to embedded WGSL `const` `array<u32, N>` lookups with:
//! - zero external `uniform` bindings for the `.rodata` LUT and zero `dynamic_offset_unbounded`,
//! - exact bit-pattern preservation (including `-0.0`, `INT_MIN`, and `NaN` payloads),
//! - exact RDNA2 OOB-zero semantics (high-word overflow, negative underflow, past-tail indices),
//! - alias-safe destination overwrites (`sdata` overlapping `sbase`),
//! - bounded array length cap (`<= 16_384` dwords / `64 KiB`),
//! - full Naga validation and WGSL round-trip validity.

use std::collections::BTreeMap;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, BinaryOperator, Binding, Block, BuiltIn, Expression, Handle, Literal,
    MathFunction, Module, Statement, UnaryOperator,
};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource,
    translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities = Capabilities::SHADER_FLOAT16_IN_FLOAT32
    .union(Capabilities::CUBE_ARRAY_TEXTURES)
    .union(Capabilities::MULTISAMPLED_SHADING);

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase_pair: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn translate_compute(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Default::default()
    };
    translate_rdna2_to_wgsl(&bytes, &opts).expect("RDNA2 compute translation must succeed")
}

fn parse_and_validate_wgsl(out: &Rdna2WgslOutput) -> Module {
    assert!(
        out.naga_validated,
        "expected naga_validated=true:\n{}",
        out.wgsl
    );
    let module = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed:\n{}\n{}", e.emit_to_string(&out.wgsl), out.wgsl));
    Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES)
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL round-trip Naga validation failed:\n{}\n{}", e.emit_to_string(&out.wgsl), out.wgsl));
    module
}

// ---------------------------------------------------------------------------
// Minimal deterministic Naga IR compute evaluator for bit-exact LUT checks
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum EvalVal {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Vec3U32([u32; 3]),
    ArrayU32(Vec<u32>),
    LocalPtr(Handle<naga::LocalVariable>),
    GlobalPtr(Handle<naga::GlobalVariable>),
    StorageElemPtr(Handle<naga::GlobalVariable>, usize),
}

impl EvalVal {
    fn as_u32(&self) -> u32 {
        match *self {
            Self::U32(v) => v,
            Self::I32(v) => v as u32,
            Self::F32(v) => v.to_bits(),
            ref other => panic!("expected u32, got {other:?}"),
        }
    }

    fn as_i32(&self) -> i32 {
        match *self {
            Self::I32(v) => v,
            Self::U32(v) => v as i32,
            ref other => panic!("expected i32, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match *self {
            Self::Bool(b) => b,
            ref other => panic!("expected bool, got {other:?}"),
        }
    }
}

enum Flow {
    Next,
    Break,
    Continue,
    Return,
}

fn eval_const_u32_array(module: &Module, init: Handle<Expression>) -> Vec<u32> {
    match module.global_expressions[init] {
        Expression::Compose { ref components, .. } => components
            .iter()
            .map(|&c| match module.global_expressions[c] {
                Expression::Literal(Literal::U32(v)) => v,
                ref other => panic!("unexpected const array element: {other:?}"),
            })
            .collect(),
        ref other => panic!("unexpected const array init: {other:?}"),
    }
}

/// Execute the reparsed WGSL compute entry point for a given `local_invocation_id.x` (`lid_x`)
/// and return the final contents of its storage output buffer (`u32` words).
fn exec_compute_uav(module: &Module, lid_x: u32, uav_words: usize) -> Vec<u32> {
    let ep = &module.entry_points[0];
    let func = &ep.function;

    let mut locals: BTreeMap<Handle<naga::LocalVariable>, EvalVal> = BTreeMap::new();
    for (lh, lv) in func.local_variables.iter() {
        let init = match module.types[lv.ty].inner {
            naga::TypeInner::Scalar(s) => match s.kind {
                naga::ScalarKind::Uint => EvalVal::U32(0),
                naga::ScalarKind::Sint => EvalVal::I32(0),
                naga::ScalarKind::Float => EvalVal::F32(0.0),
                naga::ScalarKind::Bool => EvalVal::Bool(false),
                _ => EvalVal::U32(0),
            },
            _ => EvalVal::U32(0),
        };
        locals.insert(lh, init);
    }

    let mut storage_bufs: BTreeMap<Handle<naga::GlobalVariable>, Vec<u32>> = BTreeMap::new();
    let mut primary_uav = None;
    for (gh, gv) in module.global_variables.iter() {
        if matches!(gv.space, AddressSpace::Storage { .. }) {
            storage_bufs.insert(gh, vec![0u32; uav_words]);
            if primary_uav.is_none() {
                primary_uav = Some(gh);
            }
        } else if matches!(gv.space, AddressSpace::WorkGroup) {
            let len = match module.types[gv.ty].inner {
                naga::TypeInner::Array {
                    size: naga::ArraySize::Constant(n),
                    ..
                } => n.get() as usize,
                _ => 256,
            };
            storage_bufs.insert(gh, vec![0u32; len]);
        }
    }

    let mut evaluated: BTreeMap<Handle<Expression>, EvalVal> = BTreeMap::new();

    fn eval_expr(
        h: Handle<Expression>,
        module: &Module,
        func: &naga::Function,
        lid_x: u32,
        locals: &BTreeMap<Handle<naga::LocalVariable>, EvalVal>,
        storage_bufs: &BTreeMap<Handle<naga::GlobalVariable>, Vec<u32>>,
        evaluated: &BTreeMap<Handle<Expression>, EvalVal>,
    ) -> EvalVal {
        if let Some(v) = evaluated.get(&h) {
            return v.clone();
        }
        match func.expressions[h] {
            Expression::Literal(Literal::U32(v)) => EvalVal::U32(v),
            Expression::Literal(Literal::I32(v)) => EvalVal::I32(v),
            Expression::Literal(Literal::F32(v)) => EvalVal::F32(v),
            Expression::Literal(Literal::Bool(b)) => EvalVal::Bool(b),
            Expression::Literal(Literal::AbstractInt(v)) => EvalVal::U32(v as u32),
            Expression::ZeroValue(ty) => match module.types[ty].inner {
                naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Bool => {
                    EvalVal::Bool(false)
                }
                naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Sint => EvalVal::I32(0),
                naga::TypeInner::Scalar(s) if s.kind == naga::ScalarKind::Float => {
                    EvalVal::F32(0.0)
                }
                _ => EvalVal::U32(0),
            },
            Expression::Constant(ch) => {
                let c = &module.constants[ch];
                match module.types[c.ty].inner {
                    naga::TypeInner::Array { .. } => {
                        EvalVal::ArrayU32(eval_const_u32_array(module, c.init))
                    }
                    _ => match module.global_expressions[c.init] {
                        Expression::Literal(Literal::U32(v)) => EvalVal::U32(v),
                        Expression::Literal(Literal::I32(v)) => EvalVal::I32(v),
                        ref other => panic!("unexpected const expr: {other:?}"),
                    },
                }
            }
            Expression::LocalVariable(lh) => EvalVal::LocalPtr(lh),
            Expression::GlobalVariable(gh) => EvalVal::GlobalPtr(gh),
            Expression::FunctionArgument(idx) => match &func.arguments[idx as usize].binding {
                Some(Binding::BuiltIn(BuiltIn::LocalInvocationId)) => {
                    EvalVal::Vec3U32([lid_x, 0, 0])
                }
                Some(Binding::BuiltIn(BuiltIn::WorkGroupId | BuiltIn::GlobalInvocationId)) => {
                    EvalVal::Vec3U32([0, 0, 0])
                }
                Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex)) => EvalVal::U32(lid_x),
                other => panic!("unexpected argument binding: {other:?}"),
            },
            Expression::Load { pointer } => {
                match eval_expr(pointer, module, func, lid_x, locals, storage_bufs, evaluated) {
                    EvalVal::LocalPtr(lh) => locals[&lh].clone(),
                    EvalVal::StorageElemPtr(gh, idx) => EvalVal::U32(storage_bufs[&gh][idx]),
                    other => panic!("unexpected load ptr: {other:?}"),
                }
            }
            Expression::AccessIndex { base, index } => {
                match eval_expr(base, module, func, lid_x, locals, storage_bufs, evaluated) {
                    EvalVal::Vec3U32(v) => EvalVal::U32(v[index as usize]),
                    EvalVal::ArrayU32(arr) => EvalVal::U32(arr[index as usize]),
                    EvalVal::GlobalPtr(gh) => EvalVal::StorageElemPtr(gh, index as usize),
                    other => panic!("unexpected AccessIndex base: {other:?}"),
                }
            }
            Expression::Access { base, index } => {
                let idx = eval_expr(index, module, func, lid_x, locals, storage_bufs, evaluated)
                    .as_u32() as usize;
                match eval_expr(base, module, func, lid_x, locals, storage_bufs, evaluated) {
                    EvalVal::ArrayU32(arr) => EvalVal::U32(arr[idx]),
                    EvalVal::GlobalPtr(gh) => EvalVal::StorageElemPtr(gh, idx),
                    other => panic!("unexpected Access base: {other:?}"),
                }
            }
            Expression::ArrayLength(base) => {
                match eval_expr(base, module, func, lid_x, locals, storage_bufs, evaluated) {
                    EvalVal::GlobalPtr(gh) => EvalVal::U32(storage_bufs[&gh].len() as u32),
                    other => panic!("unexpected ArrayLength base: {other:?}"),
                }
            }
            Expression::Unary { op, expr } => {
                let v = eval_expr(expr, module, func, lid_x, locals, storage_bufs, evaluated);
                match op {
                    UnaryOperator::LogicalNot => EvalVal::Bool(!v.as_bool()),
                    UnaryOperator::BitwiseNot => EvalVal::U32(!v.as_u32()),
                    UnaryOperator::Negate => EvalVal::I32(v.as_i32().wrapping_neg()),
                }
            }
            Expression::Binary { op, left, right } => {
                let l = eval_expr(left, module, func, lid_x, locals, storage_bufs, evaluated);
                let r = eval_expr(right, module, func, lid_x, locals, storage_bufs, evaluated);
                match op {
                    BinaryOperator::Add => match (&l, &r) {
                        (EvalVal::I32(a), EvalVal::I32(b)) => EvalVal::I32(a.wrapping_add(*b)),
                        _ => EvalVal::U32(l.as_u32().wrapping_add(r.as_u32())),
                    },
                    BinaryOperator::Subtract => match (&l, &r) {
                        (EvalVal::I32(a), EvalVal::I32(b)) => EvalVal::I32(a.wrapping_sub(*b)),
                        _ => EvalVal::U32(l.as_u32().wrapping_sub(r.as_u32())),
                    },
                    BinaryOperator::Multiply => EvalVal::U32(l.as_u32().wrapping_mul(r.as_u32())),
                    BinaryOperator::And => match (&l, &r) {
                        (EvalVal::Bool(a), EvalVal::Bool(b)) => EvalVal::Bool(*a & *b),
                        _ => EvalVal::U32(l.as_u32() & r.as_u32()),
                    },
                    BinaryOperator::InclusiveOr => match (&l, &r) {
                        (EvalVal::Bool(a), EvalVal::Bool(b)) => EvalVal::Bool(*a | *b),
                        _ => EvalVal::U32(l.as_u32() | r.as_u32()),
                    },
                    BinaryOperator::ExclusiveOr => EvalVal::U32(l.as_u32() ^ r.as_u32()),
                    BinaryOperator::ShiftLeft => {
                        EvalVal::U32(l.as_u32().wrapping_shl(r.as_u32() & 31))
                    }
                    BinaryOperator::ShiftRight => match l {
                        EvalVal::I32(a) => EvalVal::I32(a.wrapping_shr(r.as_u32() & 31)),
                        _ => EvalVal::U32(l.as_u32().wrapping_shr(r.as_u32() & 31)),
                    },
                    BinaryOperator::Equal => match (&l, &r) {
                        (EvalVal::Bool(a), EvalVal::Bool(b)) => EvalVal::Bool(a == b),
                        _ => EvalVal::Bool(l.as_u32() == r.as_u32()),
                    },
                    BinaryOperator::NotEqual => match (&l, &r) {
                        (EvalVal::Bool(a), EvalVal::Bool(b)) => EvalVal::Bool(a != b),
                        _ => EvalVal::Bool(l.as_u32() != r.as_u32()),
                    },
                    BinaryOperator::Less => match (&l, &r) {
                        (EvalVal::I32(a), EvalVal::I32(b)) => EvalVal::Bool(a < b),
                        _ => EvalVal::Bool(l.as_u32() < r.as_u32()),
                    },
                    BinaryOperator::LessEqual => match (&l, &r) {
                        (EvalVal::I32(a), EvalVal::I32(b)) => EvalVal::Bool(a <= b),
                        _ => EvalVal::Bool(l.as_u32() <= r.as_u32()),
                    },
                    BinaryOperator::Greater => match (&l, &r) {
                        (EvalVal::I32(a), EvalVal::I32(b)) => EvalVal::Bool(a > b),
                        _ => EvalVal::Bool(l.as_u32() > r.as_u32()),
                    },
                    BinaryOperator::GreaterEqual => match (&l, &r) {
                        (EvalVal::I32(a), EvalVal::I32(b)) => EvalVal::Bool(a >= b),
                        _ => EvalVal::Bool(l.as_u32() >= r.as_u32()),
                    },
                    BinaryOperator::LogicalAnd => EvalVal::Bool(l.as_bool() && r.as_bool()),
                    BinaryOperator::LogicalOr => EvalVal::Bool(l.as_bool() || r.as_bool()),
                    other => panic!("unsupported binary op in test evaluator: {other:?}"),
                }
            }
            Expression::Math {
                fun, arg, arg1, ..
            } => {
                let a = eval_expr(arg, module, func, lid_x, locals, storage_bufs, evaluated);
                let b = arg1.map(|h| {
                    eval_expr(h, module, func, lid_x, locals, storage_bufs, evaluated)
                });
                match fun {
                    MathFunction::Min => EvalVal::U32(a.as_u32().min(b.unwrap().as_u32())),
                    MathFunction::Max => EvalVal::U32(a.as_u32().max(b.unwrap().as_u32())),
                    other => panic!("unsupported math op in test evaluator: {other:?}"),
                }
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let c = eval_expr(
                    condition,
                    module,
                    func,
                    lid_x,
                    locals,
                    storage_bufs,
                    evaluated,
                )
                .as_bool();
                if c {
                    eval_expr(accept, module, func, lid_x, locals, storage_bufs, evaluated)
                } else {
                    eval_expr(reject, module, func, lid_x, locals, storage_bufs, evaluated)
                }
            }
            Expression::As {
                expr,
                kind,
                convert,
            } => {
                let v = eval_expr(expr, module, func, lid_x, locals, storage_bufs, evaluated);
                match (kind, convert) {
                    (naga::ScalarKind::Uint, _) => EvalVal::U32(v.as_u32()),
                    (naga::ScalarKind::Sint, _) => EvalVal::I32(v.as_i32()),
                    (naga::ScalarKind::Float, None) => EvalVal::F32(f32::from_bits(v.as_u32())),
                    other => panic!("unsupported As op in test evaluator: {other:?}"),
                }
            }
            ref other => panic!("unsupported expr in test evaluator: {other:?}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_block(
        block: &Block,
        module: &Module,
        func: &naga::Function,
        lid_x: u32,
        locals: &mut BTreeMap<Handle<naga::LocalVariable>, EvalVal>,
        storage_bufs: &mut BTreeMap<Handle<naga::GlobalVariable>, Vec<u32>>,
        evaluated: &mut BTreeMap<Handle<Expression>, EvalVal>,
    ) -> Flow {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        evaluated.remove(&h);
                        let v = eval_expr(h, module, func, lid_x, locals, storage_bufs, evaluated);
                        evaluated.insert(h, v);
                    }
                }
                Statement::Store { pointer, value } => {
                    let val =
                        eval_expr(*value, module, func, lid_x, locals, storage_bufs, evaluated);
                    match eval_expr(
                        *pointer,
                        module,
                        func,
                        lid_x,
                        locals,
                        storage_bufs,
                        evaluated,
                    ) {
                        EvalVal::LocalPtr(lh) => {
                            locals.insert(lh, val);
                        }
                        EvalVal::StorageElemPtr(gh, idx) => {
                            if let Some(buf) = storage_bufs.get_mut(&gh)
                                && idx < buf.len()
                            {
                                let v = val.as_u32();
                                if matches!(module.global_variables[gh].space, AddressSpace::WorkGroup)
                                {
                                    // Single-lane evaluator simulates one active lane (`lid_x`) as
                                    // the first active lane of its wave for `pg6_wave_lds` broadcasts.
                                    buf.fill(v);
                                } else {
                                    buf[idx] = v;
                                }
                            }
                        }
                        other => panic!("unexpected store ptr: {other:?}"),
                    }
                }
                Statement::Block(inner) => {
                    match exec_block(inner, module, func, lid_x, locals, storage_bufs, evaluated) {
                        Flow::Next => {}
                        flow => return flow,
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond = eval_expr(
                        *condition,
                        module,
                        func,
                        lid_x,
                        locals,
                        storage_bufs,
                        evaluated,
                    )
                    .as_bool();
                    let branch = if cond { accept } else { reject };
                    match exec_block(branch, module, func, lid_x, locals, storage_bufs, evaluated) {
                        Flow::Next => {}
                        flow => return flow,
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    for _ in 0..1024 {
                        match exec_block(body, module, func, lid_x, locals, storage_bufs, evaluated)
                        {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            Flow::Return => return Flow::Return,
                        }
                        match exec_block(
                            continuing,
                            module,
                            func,
                            lid_x,
                            locals,
                            storage_bufs,
                            evaluated,
                        ) {
                            Flow::Next => {}
                            Flow::Break => break,
                            Flow::Return => return Flow::Return,
                            Flow::Continue => {}
                        }
                        if let Some(bi) = break_if {
                            let cond = eval_expr(
                                *bi,
                                module,
                                func,
                                lid_x,
                                locals,
                                storage_bufs,
                                evaluated,
                            )
                            .as_bool();
                            if cond {
                                break;
                            }
                        }
                    }
                }
                Statement::Break => return Flow::Break,
                Statement::Continue => return Flow::Continue,
                Statement::Return { .. } => return Flow::Return,
                Statement::ControlBarrier(_) | Statement::MemoryBarrier(_) => {}
                other => panic!("unsupported stmt in test evaluator: {other:?}"),
            }
        }
        Flow::Next
    }

    let _ = exec_block(
        &func.body,
        module,
        func,
        lid_x,
        &mut locals,
        &mut storage_bufs,
        &mut evaluated,
    );

    storage_bufs
        .remove(&primary_uav.expect("expected UAV storage buffer"))
        .unwrap()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn rodata_dynamic_pc_relative_s_lshl_b64_s_load_dword_x1_x2_x4_lowers_to_const_lut() {
    // Exact `cs150_w4` dynamic PC-relative `.rodata` LUT pattern:
    //   v_readfirstlane_b32 s8, v0          ; dynamic index (local_invocation_id.x)
    //   s_mov_b32 s9, 0
    //   s_getpc_b64 s[12:13]
    //   s_add_u32 s12, s12, rel_off
    //   s_addc_u32 s13, s13, 0
    //   s_lshl_b64 s[14:15], s[8:9], 2
    //   s_add_u32 s14, s12, s14
    //   s_addc_u32 s15, s13, s15
    //   s_load_dword   s20,     s[14:15], 0x0
    //   s_load_dwordx2 s[22:23], s[14:15], 0x0
    //   s_load_dwordx4 s[24:27], s[14:15], 0x0
    let mut words = Vec::new();
    // s8 = v0 (dynamic index), s9 = 0
    words.push(enc_vop1(0x02, 8, 256));
    words.push(enc_sop1(0x03, 9, 128));
    // s_getpc_b64 s[12:13]
    let getpc_next_pc = ((words.len() + 1) * 4) as u32;
    words.push(enc_sop1(0x1F, 12, 0));
    let rel_off_lit_idx = words.len() + 1;
    words.push(enc_sop2(0x00, 12, 12, 0xFF)); // s_add_u32 s12, s12, rel_off
    words.push(0);
    words.push(enc_sop2(0x04, 13, 13, 128)); // s_addc_u32 s13, s13, 0
    // s_lshl_b64 s[14:15], s[8:9], 2
    words.push(enc_sop2(0x1F, 14, 8, 128 + 2));
    // s_add_u32 s14, s12, s14; s_addc_u32 s15, s13, s15
    words.push(enc_sop2(0x00, 14, 12, 14));
    words.push(enc_sop2(0x04, 15, 13, 15));
    // s_load_dword s20, s[14:15], 0 (sbase=7 => s[14:15], soffset=0x7D NULL)
    words.extend_from_slice(&enc_smem(0x00, 20, 7, 0x7D, 0, false, false));
    // s_load_dwordx2 s[22:23], s[14:15], 0
    words.extend_from_slice(&enc_smem(0x01, 22, 7, 0x7D, 0, false, false));
    // s_load_dwordx4 s[24:27], s[14:15], 0
    words.extend_from_slice(&enc_smem(0x02, 24, 7, 0x7D, 0, false, false));

    // Fetch UAV V# from Table(s4, 0) into s[40:43] (sbase=2 => s[4:5]) and store all 7 dwords.
    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0, false, false));
    for (slot, sgpr) in [20u16, 22, 23, 24, 25, 26, 27].into_iter().enumerate() {
        words.push(enc_vop1(0x01, 1, sgpr)); // v_mov_b32 v1, s<sgpr>
        words.extend_from_slice(&enc_mubuf(
            0x1C,
            (slot * 4) as u16,
            false,
            false,
            0,
            1,
            10, // srsrc = 10 => s[40:43]
            0x80,
        ));
    }
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let rodata_offset = (words.len() * 4) as u32;
    words[rel_off_lit_idx] = rodata_offset - getpc_next_pc;

    // 6-dword `.rodata` LUT including special bit patterns (`-0.0`/`INT_MIN`, `NaN` payload).
    let lut: [u32; 6] = [
        0xDEAD_BEEF,
        0xCAFE_BABE,
        0x1234_5678,
        0x9ABC_DEF0,
        0x8000_0000,
        0x7FC0_1234,
    ];
    words.extend_from_slice(&lut);

    let out = translate_compute(&words);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.bindings.iter().any(|b| b.kind == "uniform"),
        "expected ZERO external uniform bindings, got: {:?}",
        out.bindings
    );
    assert!(
        out.bindings
            .iter()
            .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
        "expected ZERO dynamic_offset_unbounded bindings, got: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("const pg6_rodata_lut_0_: array<u32, 6>")
            || out.wgsl.contains("const pg6_rodata_lut_0: array<u32, 6>"),
        "expected deduplicated WGSL const array<u32, 6>:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("pg6_rodata_lut_1"),
        "all 3 SMEM loads must deduplicate onto one const LUT:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("var<private>"),
        "temporary sentinel var<private> globals must be pruned:\n{}",
        out.wgsl
    );

    let reparsed = parse_and_validate_wgsl(&out);

    // Verify exact bit-pattern reads for in-bounds, tail-crossing, OOB, and 32-bit wrap indices.
    assert_eq!(
        exec_compute_uav(&reparsed, 0, 7),
        vec![lut[0], lut[0], lut[1], lut[0], lut[1], lut[2], lut[3]]
    );
    assert_eq!(
        exec_compute_uav(&reparsed, 2, 7),
        vec![lut[2], lut[2], lut[3], lut[2], lut[3], lut[4], lut[5]]
    );
    assert_eq!(
        exec_compute_uav(&reparsed, 5, 7),
        vec![lut[5], lut[5], 0, lut[5], 0, 0, 0]
    );
    assert_eq!(exec_compute_uav(&reparsed, 6, 7), vec![0; 7]);
    assert_eq!(exec_compute_uav(&reparsed, 999, 7), vec![0; 7]);
    // `0x4000_0001 << 2` wraps low 32 bits to `4` while high 32 bits become `1` -> MUST be OOB 0u!
    assert_eq!(exec_compute_uav(&reparsed, 0x4000_0001, 7), vec![0; 7]);
}

#[test]
fn rodata_dynamic_pc_relative_negative_sign_extended_index_returns_zero_no_ub() {
    // Sign-extended 64-bit dynamic index: `s9 = s8 >> 31` (arithmetic), `s_lshl_b64 s[14:15], s[8:9], 2`
    let mut words = Vec::new();
    words.push(enc_vop1(0x02, 8, 256)); // s8 = local_invocation_id.x
    words.push(enc_sop2(0x22, 9, 8, 128 + 31)); // s_ashr_i32 s9, s8, 31
    let getpc_next_pc = ((words.len() + 1) * 4) as u32;
    words.push(enc_sop1(0x1F, 12, 0));
    let rel_off_lit_idx = words.len() + 1;
    words.push(enc_sop2(0x00, 12, 12, 0xFF));
    words.push(0);
    words.push(enc_sop2(0x04, 13, 13, 128));
    words.push(enc_sop2(0x1F, 14, 8, 128 + 2));
    words.push(enc_sop2(0x00, 12, 12, 14));
    words.push(enc_sop2(0x04, 13, 13, 15));
    words.extend_from_slice(&enc_smem(0x00, 20, 6, 0x7D, 0, false, false));

    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0, false, false));
    words.push(enc_vop1(0x01, 1, 20));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, 0, 1, 10, 0x80));
    words.push(enc_sopp(0x01, 0));

    let rodata_offset = (words.len() * 4) as u32;
    words[rel_off_lit_idx] = rodata_offset - getpc_next_pc;
    let lut: [u32; 4] = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    words.extend_from_slice(&lut);

    let out = translate_compute(&words);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(!out.bindings.iter().any(|b| b.kind == "uniform"));
    assert!(
        out.wgsl.contains("const pg6_rodata_lut_0_: array<u32, 4>")
            || out.wgsl.contains("const pg6_rodata_lut_0: array<u32, 4>"),
        "expected const array<u32, 4> in WGSL:\n{}",
        out.wgsl
    );
    let reparsed = parse_and_validate_wgsl(&out);

    assert_eq!(exec_compute_uav(&reparsed, 0, 1), vec![lut[0]]);
    assert_eq!(exec_compute_uav(&reparsed, 3, 1), vec![lut[3]]);
    // `-1i32`: `rodata_offset - 4 < rodata_offset` -> MUST return 0u (never read shader code!).
    assert_eq!(exec_compute_uav(&reparsed, u32::MAX, 1), vec![0]);
    // `INT_MIN` -> MUST return 0u.
    assert_eq!(exec_compute_uav(&reparsed, 0x8000_0000, 1), vec![0]);
    // Past end -> MUST return 0u.
    assert_eq!(exec_compute_uav(&reparsed, 4, 1), vec![0]);
}

#[test]
fn rodata_dynamic_pc_relative_aliasing_sdata_overwrites_sbase() {
    // `s_load_dwordx4 s[12:15], s[12:13], 0x0`: destination overwrites base pointer `s[12:13]`.
    let mut words = Vec::new();
    words.push(enc_vop1(0x02, 8, 256));
    words.push(enc_sop1(0x03, 9, 128));
    let getpc_next_pc = ((words.len() + 1) * 4) as u32;
    words.push(enc_sop1(0x1F, 12, 0));
    let rel_off_lit_idx = words.len() + 1;
    words.push(enc_sop2(0x00, 12, 12, 0xFF));
    words.push(0);
    words.push(enc_sop2(0x04, 13, 13, 128));
    words.push(enc_sop2(0x1F, 14, 8, 128 + 2));
    words.push(enc_sop2(0x00, 12, 12, 14));
    words.push(enc_sop2(0x04, 13, 13, 15));
    // Overwrite s[12:15] while reading from s[12:13] (sbase=6 => s[12:13])!
    words.extend_from_slice(&enc_smem(0x02, 12, 6, 0x7D, 0, false, false));

    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0, false, false));
    for (slot, sgpr) in [12u16, 13, 14, 15].into_iter().enumerate() {
        words.push(enc_vop1(0x01, 1, sgpr));
        words.extend_from_slice(&enc_mubuf(
            0x1C,
            (slot * 4) as u16,
            false,
            false,
            0,
            1,
            10,
            0x80,
        ));
    }
    words.push(enc_sopp(0x01, 0));

    let rodata_offset = (words.len() * 4) as u32;
    words[rel_off_lit_idx] = rodata_offset - getpc_next_pc;
    let lut: [u32; 5] = [
        0xAAAA_0001,
        0xBBBB_0002,
        0xCCCC_0003,
        0xDDDD_0004,
        0xEEEE_0005,
    ];
    words.extend_from_slice(&lut);

    let out = translate_compute(&words);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(!out.bindings.iter().any(|b| b.kind == "uniform"));
    let reparsed = parse_and_validate_wgsl(&out);

    assert_eq!(
        exec_compute_uav(&reparsed, 1, 4),
        vec![lut[1], lut[2], lut[3], lut[4]]
    );
    assert_eq!(exec_compute_uav(&reparsed, 3, 4), vec![lut[3], lut[4], 0, 0]);
}

#[test]
fn rodata_dynamic_pc_relative_lshl2_add_imm_offset_and_loop() {
    // Exercises:
    // 1) `s_lshl3_add_u32 s12, s8, s12` (stride-8 dynamic indexing, no trailing `s_addc_u32`),
    // 2) Two loads with distinct `imm_offset` (`0` and `4`) sharing one `const pg6_rodata_lut_0`,
    // 3) Structured loop advancing a PC-relative pointer `s16 += 4` across 2 iterations.
    let mut words = Vec::new();
    words.push(enc_vop1(0x02, 8, 256)); // s8 = lid.x
    let getpc_next_pc = ((words.len() + 1) * 4) as u32;
    words.push(enc_sop1(0x1F, 12, 0));
    let rel_off_lit_idx = words.len() + 1;
    words.push(enc_sop2(0x00, 12, 12, 0xFF));
    words.push(0);
    words.push(enc_sop2(0x04, 13, 13, 128));
    // Save base into s[16:17] for loop test.
    words.push(enc_sop1(0x04, 16, 12)); // s_mov_b64 s[16:17], s[12:13]
    // s_lshl3_add_u32 s12, s8, s12 (op=0x30 => (s8 << 3) + s12)
    words.push(enc_sop2(0x30, 12, 8, 12));
    words.extend_from_slice(&enc_smem(0x00, 20, 6, 0x7D, 0, false, false)); // field 0
    words.extend_from_slice(&enc_smem(0x00, 21, 6, 0x7D, 4, false, false)); // field 1

    // 2-iteration loop summing first two LUT entries via pointer increment `s16 += 4`:
    words.push(enc_sop1(0x03, 22, 128)); // sum = 0
    words.push(enc_sop1(0x03, 23, 128)); // iter = 0
    let loop_hdr_word = words.len();
    words.extend_from_slice(&enc_smem(0x00, 24, 8, 0x7D, 0, false, false)); // sbase=8 => s[16:17]
    words.push(enc_sop2(0x00, 22, 22, 24)); // sum += *p
    words.push(enc_sop2(0x00, 16, 16, 128 + 4)); // p += 4
    words.push(enc_sop2(0x04, 17, 17, 128));
    words.push(enc_sop2(0x00, 23, 23, 128 + 1)); // iter += 1
    words.push(enc_sopc(0x04, 23, 128 + 2)); // s_cmp_lt_u32 s23, 2
    let br_word = words.len();
    let rel_words = (loop_hdr_word as i32) - (br_word as i32 + 1);
    words.push(enc_sopp(0x05, (rel_words as i16) as u16)); // s_cbranch_scc1 loop_hdr

    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0, false, false));
    for (slot, sgpr) in [20u16, 21, 22].into_iter().enumerate() {
        words.push(enc_vop1(0x01, 1, sgpr));
        words.extend_from_slice(&enc_mubuf(
            0x1C,
            (slot * 4) as u16,
            false,
            false,
            0,
            1,
            10,
            0x80,
        ));
    }
    words.push(enc_sopp(0x01, 0));

    let rodata_offset = (words.len() * 4) as u32;
    words[rel_off_lit_idx] = rodata_offset - getpc_next_pc;
    let lut: [u32; 4] = [10, 20, 300, 400];
    words.extend_from_slice(&lut);

    let out = translate_compute(&words);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(!out.bindings.iter().any(|b| b.kind == "uniform"));
    assert!(
        out.wgsl.contains("const pg6_rodata_lut_0_: array<u32, 4>")
            || out.wgsl.contains("const pg6_rodata_lut_0: array<u32, 4>"),
        "expected const array<u32, 4> in WGSL:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("pg6_rodata_lut_1"));
    let reparsed = parse_and_validate_wgsl(&out);

    assert_eq!(exec_compute_uav(&reparsed, 0, 3), vec![10, 20, 30]);
    assert_eq!(exec_compute_uav(&reparsed, 1, 3), vec![300, 400, 30]);
    assert_eq!(exec_compute_uav(&reparsed, 2, 3), vec![0, 0, 30]);
}

#[test]
fn rodata_dynamic_pc_relative_caps_oversized_tail_safely() {
    // `.rodata` tail exceeding `MAX_RODATA_POOL_BYTES` (64 KiB = 16_384 dwords) must cap cleanly.
    let mut words = Vec::new();
    words.push(enc_vop1(0x02, 8, 256));
    words.push(enc_sop1(0x03, 9, 128));
    let getpc_next_pc = ((words.len() + 1) * 4) as u32;
    words.push(enc_sop1(0x1F, 12, 0));
    let rel_off_lit_idx = words.len() + 1;
    words.push(enc_sop2(0x00, 12, 12, 0xFF));
    words.push(0);
    words.push(enc_sop2(0x04, 13, 13, 128));
    words.push(enc_sop2(0x1F, 14, 8, 128 + 2));
    words.push(enc_sop2(0x00, 12, 12, 14));
    words.push(enc_sop2(0x04, 13, 13, 15));
    words.extend_from_slice(&enc_smem(0x00, 20, 6, 0x7D, 0, false, false));

    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0, false, false));
    words.push(enc_vop1(0x01, 1, 20));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, 0, 1, 10, 0x80));
    words.push(enc_sopp(0x01, 0));

    let rodata_offset = (words.len() * 4) as u32;
    words[rel_off_lit_idx] = rodata_offset - getpc_next_pc;
    // Append 20_000 dwords (80 KiB > 64 KiB cap).
    words.extend(std::iter::repeat_n(0x5A5A_A5A5u32, 20_000));

    let out = translate_compute(&words);
    assert_eq!(out.unsupported_op_count, 0);
    assert!(!out.bindings.iter().any(|b| b.kind == "uniform"));
    assert!(
        out.wgsl.contains("const pg6_rodata_lut_0_: array<u32, 16384>")
            || out.wgsl.contains("const pg6_rodata_lut_0: array<u32, 16384>"),
        "expected capped array<u32, 16384> declaration"
    );
    let _ = parse_and_validate_wgsl(&out);
}

#[test]
fn rodata_dynamic_pc_relative_ambiguous_cfg_join_does_not_mislower() {
    // Path 1 computes a PC-relative pointer in s[12:13]; path 2 leaves s[12:13] as an external
    // user-data pointer. The join MUST NOT mis-lower the SMEM load to `.rodata`.
    let mut words = Vec::new();
    words.push(enc_vop1(0x02, 8, 256));
    words.push(enc_sopc(0x00, 8, 128)); // s_cmp_eq_u32 s8, 0
    let br_idx = words.len();
    words.push(enc_sopp(0x05, 0)); // s_cbranch_scc1 skip_pc_rel (patched below)
    // Path 1: PC-relative dynamic pointer
    let getpc_next_pc = ((words.len() + 1) * 4) as u32;
    words.push(enc_sop1(0x1F, 12, 0));
    let rel_off_lit_idx = words.len() + 1;
    words.push(enc_sop2(0x00, 12, 12, 0xFF));
    words.push(0);
    words.push(enc_sop2(0x04, 13, 13, 128));
    words.push(enc_sop2(0x00, 12, 12, 8));
    // Join point:
    let join_word = words.len();
    words[br_idx] = enc_sopp(0x05, ((join_word - br_idx - 1) as i16) as u16);
    words.extend_from_slice(&enc_smem(0x00, 20, 6, 0x7D, 0, false, false));

    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0, false, false));
    words.push(enc_vop1(0x01, 1, 20));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, 0, 1, 10, 0x80));
    words.push(enc_sopp(0x01, 0));

    let rodata_offset = (words.len() * 4) as u32;
    words[rel_off_lit_idx] = rodata_offset - getpc_next_pc;
    words.extend_from_slice(&[0x1234_5678, 0x9ABC_DEF0]);

    let out = translate_compute(&words);
    assert!(
        !out.wgsl.contains("pg6_rodata_lut_0"),
        "ambiguous PC-rel + external pointer join must NOT mis-lower to .rodata:\n{}",
        out.wgsl
    );
    let _ = parse_and_validate_wgsl(&out);
}

#[test]
fn rodata_dynamic_pc_relative_root_const_index_zero_unbounded_cbv() {
    // Dynamic index read from root constant user SGPR `s8` (only legitimate binding is
    // `RootConstants` for `s8` and UAV `storage`; zero `dynamic_offset_unbounded` bindings!).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 128)); // s9 = 0
    let getpc_next_pc = ((words.len() + 1) * 4) as u32;
    words.push(enc_sop1(0x1F, 12, 0));
    let rel_off_lit_idx = words.len() + 1;
    words.push(enc_sop2(0x00, 12, 12, 0xFF));
    words.push(0);
    words.push(enc_sop2(0x04, 13, 13, 128));
    words.push(enc_sop2(0x1F, 14, 8, 128 + 2)); // s_lshl_b64 s[14:15], s[8:9], 2
    words.push(enc_sop2(0x00, 12, 12, 14));
    words.push(enc_sop2(0x04, 13, 13, 15));
    words.extend_from_slice(&enc_smem(0x00, 20, 6, 0x7D, 0, false, false));

    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0, false, false));
    words.push(enc_vop1(0x01, 1, 20));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, 0, 1, 10, 0x80));
    words.push(enc_sopp(0x01, 0));

    let rodata_offset = (words.len() * 4) as u32;
    words[rel_off_lit_idx] = rodata_offset - getpc_next_pc;
    words.extend_from_slice(&[0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10]);

    let out = translate_compute(&words);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings
            .iter()
            .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
        "expected ZERO dynamic_offset_unbounded bindings, got: {:?}",
        out.bindings
    );
    assert!(
        out.bindings
            .iter()
            .filter(|b| b.kind == "uniform")
            .all(|b| matches!(b.source, Some(WgslBindingSource::RootConstants { .. }))),
        "only resolved RootConstants uniform binding may exist, got: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("const pg6_rodata_lut_0_: array<u32, 4>")
            || out.wgsl.contains("const pg6_rodata_lut_0: array<u32, 4>"),
        "expected const LUT in WGSL:\n{}",
        out.wgsl
    );
    let _ = parse_and_validate_wgsl(&out);
}

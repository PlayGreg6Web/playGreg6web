//! Unit & round-trip bit-exact tests for module-scope read-only `var<private>` promotion
//! (`promote_ro_private`) and dead module item elimination (`dead_module_items`) (`#2419`).

use std::collections::BTreeMap;

use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, BinaryOperator, Block, BuiltIn, Expression, Handle, Literal, MathFunction,
    Module, ScalarKind, Statement, SwitchValue, UnaryOperator,
};
use playgta6_shaders::ir_opt::{
    IrOptStats, optimize_module, promote_readonly_private_globals, prune_dead_module_items,
    validate_module_expression_scopes,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities = Capabilities::SHADER_FLOAT16_IN_FLOAT32
    .union(Capabilities::CUBE_ARRAY_TEXTURES)
    .union(Capabilities::MULTISAMPLED_SHADING);

fn parse_wgsl(src: &str) -> Module {
    naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\n{src}", e.emit_to_string(src)))
}

fn validate_emit_and_roundtrip(module: &Module) -> (String, Module) {
    validate_module_expression_scopes(module).expect("lexical scope dominance must hold");
    let info = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES)
        .validate(module)
        .unwrap_or_else(|e| panic!("Naga validation failed before WGSL emit:\n{e:?}"));
    let wgsl = naga::back::wgsl::write_string(module, &info, WriterFlags::empty())
        .unwrap_or_else(|e| panic!("WGSL emit failed:\n{e:?}"));
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES)
        .validate(&reparsed)
        .unwrap_or_else(|e| {
            panic!("WGSL round-trip Naga validation failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl))
        });
    (wgsl, reparsed)
}

// ---------------------------------------------------------------------------
// Deterministic Naga IR compute evaluator for bit-exact equivalence checks
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Val {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Vec4U32([u32; 4]),
    Arr(Vec<Val>),
    LocalPtr(Handle<naga::LocalVariable>, Vec<usize>),
    GlobalPtr(Handle<naga::GlobalVariable>, Vec<usize>),
}

impl Val {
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
    fn as_f32(&self) -> f32 {
        match *self {
            Self::F32(v) => v,
            ref other => panic!("expected f32, got {other:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        match *self {
            Self::Bool(b) => b,
            ref other => panic!("expected bool, got {other:?}"),
        }
    }
    fn index_val(&self, idx: usize) -> Val {
        match self {
            Self::Arr(elems) => elems[idx.min(elems.len().saturating_sub(1))].clone(),
            Self::Vec4U32(v) => Self::U32(v[idx.min(3)]),
            other => panic!("cannot index value {other:?}"),
        }
    }
    fn set_path(&mut self, path: &[usize], val: Val) {
        if path.is_empty() {
            *self = val;
            return;
        }
        match self {
            Self::Arr(elems) => {
                let idx = path[0];
                if idx < elems.len() {
                    elems[idx].set_path(&path[1..], val);
                }
            }
            Self::Vec4U32(v) => {
                if path[0] < 4 {
                    v[path[0]] = val.as_u32();
                }
            }
            other => panic!("cannot store through path {path:?} on {other:?}"),
        }
    }
    fn get_path(&self, path: &[usize]) -> Val {
        let mut cur = self.clone();
        for &idx in path {
            cur = cur.index_val(idx);
        }
        cur
    }
}

enum Flow {
    Next,
    Break,
    Continue,
    Return(Option<Val>),
}

fn zero_val_for_type(module: &Module, ty: Handle<naga::Type>) -> Val {
    match module.types[ty].inner {
        naga::TypeInner::Scalar(s) => match s.kind {
            ScalarKind::Uint => Val::U32(0),
            ScalarKind::Sint => Val::I32(0),
            ScalarKind::Float => Val::F32(0.0),
            ScalarKind::Bool => Val::Bool(false),
            _ => Val::U32(0),
        },
        naga::TypeInner::Vector { scalar: naga::Scalar::U32, .. } => Val::Vec4U32([0; 4]),
        naga::TypeInner::Array {
            base,
            size: naga::ArraySize::Constant(n),
            ..
        } => Val::Arr(vec![zero_val_for_type(module, base); n.get() as usize]),
        naga::TypeInner::Struct { ref members, .. } => {
            Val::Arr(members.iter().map(|m| zero_val_for_type(module, m.ty)).collect())
        }
        _ => Val::U32(0),
    }
}

fn eval_global_const_expr(module: &Module, h: Handle<Expression>) -> Val {
    match module.global_expressions[h] {
        Expression::Literal(Literal::U32(v)) => Val::U32(v),
        Expression::Literal(Literal::I32(v)) => Val::I32(v),
        Expression::Literal(Literal::F32(v)) => Val::F32(v),
        Expression::Literal(Literal::Bool(b)) => Val::Bool(b),
        Expression::Constant(c) => eval_global_const_expr(module, module.constants[c].init),
        Expression::Override(o) => {
            eval_global_const_expr(module, module.overrides[o].init.expect("override init"))
        }
        Expression::ZeroValue(ty) => zero_val_for_type(module, ty),
        Expression::Compose { ty, ref components } => match module.types[ty].inner {
            naga::TypeInner::Vector { scalar: naga::Scalar::U32, .. } => {
                let mut arr = [0u32; 4];
                for (i, &c) in components.iter().enumerate() {
                    arr[i] = eval_global_const_expr(module, c).as_u32();
                }
                Val::Vec4U32(arr)
            }
            _ => Val::Arr(
                components
                    .iter()
                    .map(|&c| eval_global_const_expr(module, c))
                    .collect(),
            ),
        },
        ref other => panic!("unsupported global const expr in test eval: {other:?}"),
    }
}

fn exec_compute_uav(module: &Module, lid_idx: u32, uav_words: usize) -> Vec<u32> {
    let mut globals: BTreeMap<Handle<naga::GlobalVariable>, Val> = BTreeMap::new();
    let mut primary_uav = None;
    for (gh, gv) in module.global_variables.iter() {
        if matches!(gv.space, AddressSpace::Storage { .. }) && gv.binding.is_some() {
            globals.insert(gh, Val::Arr(vec![Val::U32(0); uav_words]));
            if primary_uav.is_none() {
                primary_uav = Some(gh);
            }
        } else if let Some(init) = gv.init {
            globals.insert(gh, eval_global_const_expr(module, init));
        } else {
            globals.insert(gh, zero_val_for_type(module, gv.ty));
        }
    }

    let ep = &module.entry_points[0];
    let ep_args: Vec<Val> = ep
        .function
        .arguments
        .iter()
        .map(|arg| match arg.binding {
            Some(naga::Binding::BuiltIn(BuiltIn::LocalInvocationIndex)) => Val::U32(lid_idx),
            _ => Val::U32(0),
        })
        .collect();

    let _ = exec_function(module, &ep.function, &ep_args, &mut globals);

    match globals.remove(&primary_uav.expect("primary storage UAV")).unwrap() {
        Val::Arr(elems) => elems.into_iter().map(|v| v.as_u32()).collect(),
        other => panic!("unexpected UAV storage value: {other:?}"),
    }
}

fn exec_function(
    module: &Module,
    func: &naga::Function,
    args: &[Val],
    globals: &mut BTreeMap<Handle<naga::GlobalVariable>, Val>,
) -> Option<Val> {
    let mut locals: BTreeMap<Handle<naga::LocalVariable>, Val> = BTreeMap::new();
    let mut evaluated: BTreeMap<Handle<Expression>, Val> = BTreeMap::new();
    for (lh, lv) in func.local_variables.iter() {
        let init_val = if let Some(init_h) = lv.init {
            eval_expr(init_h, module, func, args, &locals, globals, &evaluated)
        } else {
            zero_val_for_type(module, lv.ty)
        };
        locals.insert(lh, init_val);
    }
    match exec_block(&func.body, module, func, args, &mut locals, globals, &mut evaluated) {
        Flow::Return(v) => v,
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_expr(
    h: Handle<Expression>,
    module: &Module,
    func: &naga::Function,
    args: &[Val],
    locals: &BTreeMap<Handle<naga::LocalVariable>, Val>,
    globals: &BTreeMap<Handle<naga::GlobalVariable>, Val>,
    evaluated: &BTreeMap<Handle<Expression>, Val>,
) -> Val {
    if let Some(v) = evaluated.get(&h) {
        return v.clone();
    }
    match func.expressions[h] {
        Expression::Literal(Literal::U32(v)) => Val::U32(v),
        Expression::Literal(Literal::I32(v)) => Val::I32(v),
        Expression::Literal(Literal::F32(v)) => Val::F32(v),
        Expression::Literal(Literal::Bool(b)) => Val::Bool(b),
        Expression::Constant(c) => eval_global_const_expr(module, module.constants[c].init),
        Expression::ZeroValue(ty) => zero_val_for_type(module, ty),
        Expression::FunctionArgument(i) => args[i as usize].clone(),
        Expression::LocalVariable(lv) => Val::LocalPtr(lv, Vec::new()),
        Expression::GlobalVariable(gv) => Val::GlobalPtr(gv, Vec::new()),
        Expression::Access { base, index } => {
            let b = eval_expr(base, module, func, args, locals, globals, evaluated);
            let i = eval_expr(index, module, func, args, locals, globals, evaluated).as_u32() as usize;
            match b {
                Val::LocalPtr(lv, mut p) => {
                    p.push(i);
                    Val::LocalPtr(lv, p)
                }
                Val::GlobalPtr(gv, mut p) => {
                    p.push(i);
                    Val::GlobalPtr(gv, p)
                }
                other => other.index_val(i),
            }
        }
        Expression::AccessIndex { base, index } => {
            let b = eval_expr(base, module, func, args, locals, globals, evaluated);
            let i = index as usize;
            match b {
                Val::LocalPtr(lv, mut p) => {
                    p.push(i);
                    Val::LocalPtr(lv, p)
                }
                Val::GlobalPtr(gv, mut p) => {
                    p.push(i);
                    Val::GlobalPtr(gv, p)
                }
                other => other.index_val(i),
            }
        }
        Expression::Load { pointer } => {
            match eval_expr(pointer, module, func, args, locals, globals, evaluated) {
                Val::LocalPtr(lv, p) => locals[&lv].get_path(&p),
                Val::GlobalPtr(gv, p) => globals[&gv].get_path(&p),
                other => panic!("Load of non-pointer {other:?}"),
            }
        }
        Expression::Unary { op, expr } => {
            let v = eval_expr(expr, module, func, args, locals, globals, evaluated);
            match (op, v) {
                (UnaryOperator::Negate, Val::I32(x)) => Val::I32(x.wrapping_neg()),
                (UnaryOperator::Negate, Val::F32(x)) => Val::F32(-x),
                (UnaryOperator::LogicalNot, Val::Bool(b)) => Val::Bool(!b),
                (UnaryOperator::BitwiseNot, Val::U32(x)) => Val::U32(!x),
                (UnaryOperator::BitwiseNot, Val::I32(x)) => Val::I32(!x),
                other => panic!("unsupported unary {other:?}"),
            }
        }
        Expression::Binary { op, left, right } => {
            let l = eval_expr(left, module, func, args, locals, globals, evaluated);
            let r = eval_expr(right, module, func, args, locals, globals, evaluated);
            match (op, l, r) {
                (BinaryOperator::Add, Val::U32(a), Val::U32(b)) => Val::U32(a.wrapping_add(b)),
                (BinaryOperator::Add, Val::I32(a), Val::I32(b)) => Val::I32(a.wrapping_add(b)),
                (BinaryOperator::Add, Val::F32(a), Val::F32(b)) => Val::F32(a + b),
                (BinaryOperator::Subtract, Val::U32(a), Val::U32(b)) => Val::U32(a.wrapping_sub(b)),
                (BinaryOperator::Subtract, Val::I32(a), Val::I32(b)) => Val::I32(a.wrapping_sub(b)),
                (BinaryOperator::Multiply, Val::U32(a), Val::U32(b)) => Val::U32(a.wrapping_mul(b)),
                (BinaryOperator::ExclusiveOr, Val::U32(a), Val::U32(b)) => Val::U32(a ^ b),
                (BinaryOperator::InclusiveOr, Val::U32(a), Val::U32(b)) => Val::U32(a | b),
                (BinaryOperator::And, Val::U32(a), Val::U32(b)) => Val::U32(a & b),
                (BinaryOperator::Equal, Val::U32(a), Val::U32(b)) => Val::Bool(a == b),
                (BinaryOperator::NotEqual, Val::U32(a), Val::U32(b)) => Val::Bool(a != b),
                (BinaryOperator::Less, Val::U32(a), Val::U32(b)) => Val::Bool(a < b),
                (BinaryOperator::LessEqual, Val::U32(a), Val::U32(b)) => Val::Bool(a <= b),
                (BinaryOperator::Greater, Val::U32(a), Val::U32(b)) => Val::Bool(a > b),
                (BinaryOperator::GreaterEqual, Val::U32(a), Val::U32(b)) => Val::Bool(a >= b),
                (BinaryOperator::Modulo, Val::U32(a), Val::U32(b)) => Val::U32(a % b),
                other => panic!("unsupported binary {other:?}"),
            }
        }
        Expression::Select { condition, accept, reject } => {
            if eval_expr(condition, module, func, args, locals, globals, evaluated).as_bool() {
                eval_expr(accept, module, func, args, locals, globals, evaluated)
            } else {
                eval_expr(reject, module, func, args, locals, globals, evaluated)
            }
        }
        Expression::Math { fun: MathFunction::Min, arg, arg1: Some(a1), .. } => {
            let l = eval_expr(arg, module, func, args, locals, globals, evaluated).as_u32();
            let r = eval_expr(a1, module, func, args, locals, globals, evaluated).as_u32();
            Val::U32(l.min(r))
        }
        Expression::As { expr, kind, convert } => {
            let v = eval_expr(expr, module, func, args, locals, globals, evaluated);
            match (kind, convert) {
                (ScalarKind::Uint, None) => Val::U32(v.as_u32()),
                (ScalarKind::Uint, Some(_)) => Val::U32(v.as_u32()),
                (ScalarKind::Sint, None) => Val::I32(v.as_u32() as i32),
                (ScalarKind::Sint, Some(_)) => Val::I32(v.as_i32()),
                (ScalarKind::Float, None) => Val::F32(f32::from_bits(v.as_u32())),
                (ScalarKind::Float, Some(_)) => Val::F32(v.as_f32()),
                other => panic!("unsupported As {other:?}"),
            }
        }
        ref other => panic!("unsupported expr in test eval: {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_block(
    block: &Block,
    module: &Module,
    func: &naga::Function,
    args: &[Val],
    locals: &mut BTreeMap<Handle<naga::LocalVariable>, Val>,
    globals: &mut BTreeMap<Handle<naga::GlobalVariable>, Val>,
    evaluated: &mut BTreeMap<Handle<Expression>, Val>,
) -> Flow {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    evaluated.remove(&h);
                    let v = eval_expr(h, module, func, args, locals, globals, evaluated);
                    evaluated.insert(h, v);
                }
            }
            Statement::Store { pointer, value } => {
                let val = eval_expr(*value, module, func, args, locals, globals, evaluated);
                match eval_expr(*pointer, module, func, args, locals, globals, evaluated) {
                    Val::LocalPtr(lv, p) => locals.get_mut(&lv).unwrap().set_path(&p, val),
                    Val::GlobalPtr(gv, p) => globals.get_mut(&gv).unwrap().set_path(&p, val),
                    other => panic!("Store to non-pointer {other:?}"),
                }
            }
            Statement::Call { function, arguments, result } => {
                let call_args: Vec<Val> = arguments
                    .iter()
                    .map(|&a| eval_expr(a, module, func, args, locals, globals, evaluated))
                    .collect();
                let ret = exec_function(module, &module.functions[*function], &call_args, globals);
                if let Some(r) = result {
                    evaluated.insert(*r, ret.expect("Call result expected"));
                }
            }
            Statement::Block(inner) => {
                let flow = exec_block(inner, module, func, args, locals, globals, evaluated);
                if !matches!(flow, Flow::Next) {
                    return flow;
                }
            }
            Statement::If { condition, accept, reject } => {
                let cond =
                    eval_expr(*condition, module, func, args, locals, globals, evaluated).as_bool();
                let flow = exec_block(
                    if cond { accept } else { reject },
                    module,
                    func,
                    args,
                    locals,
                    globals,
                    evaluated,
                );
                if !matches!(flow, Flow::Next) {
                    return flow;
                }
            }
            Statement::Switch { selector, cases } => {
                let sel = eval_expr(*selector, module, func, args, locals, globals, evaluated).as_u32();
                let chosen = cases
                    .iter()
                    .find(|c| matches!(c.value, SwitchValue::U32(v) if v == sel))
                    .or_else(|| cases.iter().find(|c| matches!(c.value, SwitchValue::Default)));
                if let Some(case) = chosen {
                    match exec_block(&case.body, module, func, args, locals, globals, evaluated) {
                        Flow::Next | Flow::Break => {}
                        flow => return flow,
                    }
                }
            }
            Statement::Loop { body, continuing, break_if } => {
                for _ in 0..1024 {
                    match exec_block(body, module, func, args, locals, globals, evaluated) {
                        Flow::Next | Flow::Continue => {}
                        Flow::Break => break,
                        ret @ Flow::Return(_) => return ret,
                    }
                    match exec_block(continuing, module, func, args, locals, globals, evaluated) {
                        Flow::Next => {}
                        Flow::Break => break,
                        ret @ Flow::Return(_) => return ret,
                        Flow::Continue => {}
                    }
                    if let Some(cond) = break_if
                        && eval_expr(*cond, module, func, args, locals, globals, evaluated).as_bool()
                    {
                        break;
                    }
                }
            }
            Statement::Break => return Flow::Break,
            Statement::Continue => return Flow::Continue,
            Statement::Return { value } => {
                let v = value.map(|h| eval_expr(h, module, func, args, locals, globals, evaluated));
                return Flow::Return(v);
            }
            Statement::ControlBarrier(_) | Statement::MemoryBarrier(_) => {}
            other => panic!("unsupported stmt in test eval: {other:?}"),
        }
    }
    Flow::Next
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn ro_private_array_const_and_dynamic_indexing_promotes_and_roundtrips_bit_exact() {
    let src = r#"
var<private> pg6_rodata_0: array<u32, 6> = array<u32, 6>(
    3735928559u, 3405691582u, 305419896u, 2596069104u, 2147483648u, 2143294004u
);

@group(0) @binding(0)
var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(8, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let c0 = pg6_rodata_0[0];
    let c1 = pg6_rodata_0[1] + 1u;
    let c4 = pg6_rodata_0[4];
    let c5 = pg6_rodata_0[5];
    let dyn_v = pg6_rodata_0[min(lid, 5u)];
    out_buf[0] = c0;
    out_buf[1] = c1;
    out_buf[2] = c4;
    out_buf[3] = c5;
    out_buf[4] = dyn_v;
}
"#;
    let orig = parse_wgsl(src);
    let mut opt = orig.clone();
    let _stats = optimize_module(&mut opt);

    let (wgsl, reparsed) = validate_emit_and_roundtrip(&opt);
    assert!(
        !wgsl.contains("var<private>"),
        "read-only pg6_rodata_0 must be promoted out of var<private>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("const pg6_rodata_0"),
        "dynamic-indexed pg6_rodata_0 must become a module-scope const array:\n{wgsl}"
    );
    // Constant-indexed `pg6_rodata_0[1] + 1u` (0xCAFE_BABE + 1 = 3405691583u) must fold cleanly.
    assert!(
        wgsl.contains("3405691583u"),
        "expected constant-indexed read + arithmetic to fold to 3405691583u:\n{wgsl}"
    );

    for lid in 0..8u32 {
        assert_eq!(
            exec_compute_uav(&reparsed, lid, 5),
            exec_compute_uav(&orig, lid, 5),
            "bit-exact mismatch at lid={lid}"
        );
    }
}

#[test]
fn ro_private_constant_only_scalar_vector_struct_and_zero_init_fold_completely() {
    let src = r#"
struct Pair {
    a: u32,
    b: u32,
}

var<private> ro_scalar: u32 = 324478056u;
var<private> ro_vec: vec4<u32> = vec4<u32>(10u, 20u, 30u, 40u);
var<private> ro_struct: Pair = Pair(111u, 222u);
var<private> ro_zero: array<u32, 4> = array<u32, 4>();

@group(0) @binding(0)
var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    out_buf[0] = ro_scalar + ro_vec.z + ro_struct.b + ro_zero[2] + lid;
}
"#;
    let orig = parse_wgsl(src);
    let mut opt = orig.clone();
    let _stats = optimize_module(&mut opt);

    let (wgsl, reparsed) = validate_emit_and_roundtrip(&opt);
    assert!(
        !wgsl.contains("var<private>"),
        "all constant-only read-only var<private> globals must be eliminated:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("const ro_"),
        "constant-only folded globals should not leave unused module-scope consts:\n{wgsl}"
    );
    for lid in 0..4u32 {
        assert_eq!(
            exec_compute_uav(&reparsed, lid, 1),
            exec_compute_uav(&orig, lid, 1),
            "bit-exact mismatch at lid={lid}"
        );
    }
}

#[test]
fn writable_private_arrays_and_pointer_call_args_are_not_promoted() {
    let src = r#"
override K_OV: u32 = 7u;

var<private> mut_store_arr: array<u32, 4> = array<u32, 4>(1u, 2u, 3u, 4u);
var<private> mut_call_arr: array<u32, 4> = array<u32, 4>(5u, 6u, 7u, 8u);
var<private> ro_call_arr: array<u32, 4> = array<u32, 4>(9u, 10u, 11u, 12u);
var<private> uninit_priv: u32;
var<private> ov_priv: u32 = K_OV;

fn mutate_arr(p: ptr<private, array<u32, 4>>, i: u32) {
    (*p)[i] = (*p)[i] + 100u;
}

fn read_arr_ptr(p: ptr<private, array<u32, 4>>, i: u32) -> u32 {
    return (*p)[i];
}

@group(0) @binding(0)
var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(4, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let idx = min(lid, 3u);
    if (lid > 0u) {
        mut_store_arr[idx] = lid * 3u;
    }
    mutate_arr(&mut_call_arr, idx);
    let r = read_arr_ptr(&ro_call_arr, idx);
    out_buf[0] = mut_store_arr[idx];
    out_buf[1] = mut_call_arr[idx];
    out_buf[2] = r;
    out_buf[3] = uninit_priv + ov_priv;
}
"#;
    let orig = parse_wgsl(src);
    let mut opt = orig.clone();
    let mut ir_stats = IrOptStats::default();
    let promo = promote_readonly_private_globals(&mut opt, &mut ir_stats);
    assert_eq!(
        promo.globals_promoted, 0,
        "no writable, pointer-passed, uninitialized, or override-init private global may be promoted"
    );

    let _ = optimize_module(&mut opt);
    let (wgsl, reparsed) = validate_emit_and_roundtrip(&opt);
    for name in [
        "var<private> mut_store_arr",
        "var<private> mut_call_arr",
        "var<private> ro_call_arr",
        "var<private> uninit_priv",
        "var<private> ov_priv",
    ] {
        assert!(wgsl.contains(name), "expected `{name}` to stay var<private>:\n{wgsl}");
    }

    for lid in 0..4u32 {
        assert_eq!(
            exec_compute_uav(&reparsed, lid, 4),
            exec_compute_uav(&orig, lid, 4),
            "bit-exact mismatch at lid={lid}"
        );
    }
}

#[test]
fn dead_module_items_prunes_dead_workgroup_private_and_helpers_preserving_bindings_and_live_items() {
    let src = r#"
var<workgroup> lds: array<u32, 4096>;
var<workgroup> pg6_wave_lds: array<u32, 256>;
var<workgroup> live_lds: array<u32, 16>;
var<private> dead_rodata: array<u32, 4> = array<u32, 4>(1u, 2u, 3u, 4u);

@group(0) @binding(0)
var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(1)
var<uniform> unused_cbv: vec4<u32>;
@group(0) @binding(2)
var<storage, read> unused_srv: array<u32>;

fn pg6_u32_bits_to_float(x: u32) -> f32 {
    return bitcast<f32>(x);
}

fn pg6_unpack_half_pair(x: u32) -> vec2<f32> {
    return unpack2x16float(x);
}

fn pg6_pack_half_pair(v: vec2<f32>) -> u32 {
    return pack2x16float(v);
}

fn pg6_perm_b32(a: u32, b: u32) -> u32 {
    return a ^ b;
}

fn dead_inner(x: u32) -> u32 {
    return pg6_perm_b32(x, dead_rodata[0]) + lds[0] + pg6_wave_lds[0];
}

fn dead_outer(x: u32) -> u32 {
    return dead_inner(x) + 1u;
}

fn live_inner(idx: u32, v: u32) -> u32 {
    live_lds[idx] = v + 7u;
    return live_lds[idx];
}

fn live_outer(idx: u32, v: u32) -> u32 {
    return live_inner(idx, v) + 3u;
}

@compute @workgroup_size(4, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    out_buf[0] = live_outer(min(lid, 15u), lid * 2u);
}
"#;
    let orig = parse_wgsl(src);
    let mut opt = orig.clone();
    let dead_stats = prune_dead_module_items(&mut opt);
    assert_eq!(dead_stats.dead_globals_removed, 3, "lds, pg6_wave_lds, dead_rodata");
    assert_eq!(
        dead_stats.dead_functions_removed, 6,
        "4 unused pg6_* helpers + dead_inner + dead_outer"
    );

    let (wgsl, reparsed) = validate_emit_and_roundtrip(&opt);
    for gone in [
        "var<workgroup> lds",
        "var<workgroup> pg6_wave_lds",
        "dead_rodata",
        "fn pg6_u32_bits_to_float",
        "fn pg6_unpack_half_pair",
        "fn pg6_pack_half_pair",
        "fn pg6_perm_b32",
        "fn dead_inner",
        "fn dead_outer",
    ] {
        assert!(!wgsl.contains(gone), "dead item `{gone}` must be pruned:\n{wgsl}");
    }
    for kept in [
        "var<workgroup> live_lds",
        "fn live_inner",
        "fn live_outer",
        "var<storage, read_write> out_buf",
        "var<uniform> unused_cbv",
        "var<storage> unused_srv",
    ] {
        assert!(wgsl.contains(kept), "live/binding item `{kept}` must be preserved:\n{wgsl}");
    }

    for lid in 0..4u32 {
        assert_eq!(
            exec_compute_uav(&reparsed, lid, 1),
            exec_compute_uav(&orig, lid, 1),
            "bit-exact mismatch at lid={lid}"
        );
    }
}

#[test]
fn dead_branch_folding_unlocks_ro_private_promotion_and_dead_item_pruning() {
    let src = r#"
var<workgroup> dead_branch_lds: array<u32, 64>;
var<private> branch_rodata: array<u32, 4> = array<u32, 4>(11u, 22u, 33u, 44u);

@group(0) @binding(0)
var<storage, read_write> out_buf: array<u32>;

fn dead_branch_helper(x: u32) -> u32 {
    dead_branch_lds[0] = x;
    return dead_branch_lds[0];
}

@compute @workgroup_size(4, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var acc: u32 = branch_rodata[min(lid, 3u)];
    if (false) {
        branch_rodata[0] = 999u;
        acc = acc + dead_branch_helper(lid);
    }
    out_buf[0] = acc;
}
"#;
    let orig = parse_wgsl(src);
    let mut opt = orig.clone();
    let _ = optimize_module(&mut opt);
    let (wgsl, reparsed) = validate_emit_and_roundtrip(&opt);

    assert!(!wgsl.contains("dead_branch_lds"), "dead branch LDS must be pruned:\n{wgsl}");
    assert!(!wgsl.contains("dead_branch_helper"), "dead branch helper must be pruned:\n{wgsl}");
    assert!(!wgsl.contains("var<private>"), "branch_rodata must promote to const:\n{wgsl}");
    assert!(wgsl.contains("const branch_rodata"), "expected const branch_rodata:\n{wgsl}");

    for lid in 0..4u32 {
        assert_eq!(
            exec_compute_uav(&reparsed, lid, 1),
            exec_compute_uav(&orig, lid, 1),
            "bit-exact mismatch at lid={lid}"
        );
    }
}

#[test]
fn edge_cases_nan_neg_zero_int_min_and_divergent_control_flow_preserve_bit_exactness() {
    let src = r#"
var<private> edge_bits: array<u32, 6> = array<u32, 6>(
    2143294004u,  // qNaN payload 0x7FC0_1234
    2147483648u,  // -0.0f / INT_MIN bit pattern 0x8000_0000
    0u,           // +0.0f
    1u,           // smallest f32 subnormal 0x0000_0001
    2139095039u,  // f32::MAX 0x7F7F_FFFF
    4286578688u   // -Inf 0xFF80_0000
);
var<private> edge_i32: array<i32, 3> = array<i32, 3>(i32(-2147483648), -1i, 2147483647i);
var<private> edge_f32: array<f32, 2> = array<f32, 2>(-0.0f, 1.5f);

@group(0) @binding(0)
var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(8, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var acc_bits: u32 = 0u;
    var i: u32 = 0u;
    loop {
        if (i >= 3u) {
            break;
        }
        let idx = min(lid + i, 5u);
        if ((lid & 1u) == 0u) {
            let f_val = bitcast<f32>(edge_bits[idx]);
            acc_bits = acc_bits ^ bitcast<u32>(f_val);
        } else {
            acc_bits = acc_bits ^ edge_bits[idx];
        }
        i = i + 1u;
    }
    let neg_zero_bits = bitcast<u32>(edge_f32[0]);
    let int_min_bits = bitcast<u32>(edge_i32[0]);
    let dyn_i32 = bitcast<u32>(edge_i32[min(lid, 2u)]);
    out_buf[0] = acc_bits;
    out_buf[1] = neg_zero_bits;
    out_buf[2] = int_min_bits;
    out_buf[3] = dyn_i32;
    out_buf[4] = edge_bits[0]; // qNaN payload preserved bit-exact
    out_buf[5] = edge_bits[1]; // -0.0 bit pattern preserved bit-exact
}
"#;
    let orig = parse_wgsl(src);
    let mut opt = orig.clone();
    let _ = optimize_module(&mut opt);
    let (wgsl, reparsed) = validate_emit_and_roundtrip(&opt);

    assert!(
        !wgsl.contains("var<private>"),
        "all read-only edge-case private arrays must be promoted:\n{wgsl}"
    );
    for lid in 0..8u32 {
        assert_eq!(
            exec_compute_uav(&reparsed, lid, 6),
            exec_compute_uav(&orig, lid, 6),
            "bit-exact edge-case mismatch at lid={lid}"
        );
    }
    // Explicitly assert exact IEEE-754 bit patterns for -0.0, INT_MIN, and qNaN payload.
    let res0 = exec_compute_uav(&reparsed, 0, 6);
    assert_eq!(res0[1], 0x8000_0000u32, "-0.0 sign bit must be preserved");
    assert_eq!(res0[2], 0x8000_0000u32, "INT_MIN bit pattern must be preserved");
    assert_eq!(res0[4], 0x7FC0_1234u32, "qNaN payload must be preserved");
    assert_eq!(res0[5], 0x8000_0000u32, "-0.0 bit pattern must be preserved");
}

#[test]
fn multi_entry_point_and_library_module_reachability() {
    let multi_ep = r#"
var<workgroup> wg_a: array<u32, 4>;
var<workgroup> wg_b: array<u32, 4>;
var<workgroup> wg_dead: array<u32, 4>;

@group(0) @binding(0)
var<storage, read_write> out_buf: array<u32>;

fn helper_a(i: u32) -> u32 {
    wg_a[i] = i + 1u;
    return wg_a[i];
}

fn helper_b(i: u32) -> u32 {
    wg_b[i] = i + 2u;
    return wg_b[i];
}

fn helper_dead(i: u32) -> u32 {
    wg_dead[i] = i + 3u;
    return wg_dead[i];
}

@compute @workgroup_size(1, 1, 1)
fn ep_a(@builtin(local_invocation_index) lid: u32) {
    out_buf[0] = helper_a(min(lid, 3u));
}

@compute @workgroup_size(1, 1, 1)
fn ep_b(@builtin(local_invocation_index) lid: u32) {
    out_buf[0] = helper_b(min(lid, 3u));
}
"#;
    let mut m = parse_wgsl(multi_ep);
    let stats = prune_dead_module_items(&mut m);
    assert_eq!(stats.dead_globals_removed, 1);
    assert_eq!(stats.dead_functions_removed, 1);
    let (wgsl, _) = validate_emit_and_roundtrip(&m);
    assert!(wgsl.contains("var<workgroup> wg_a"));
    assert!(wgsl.contains("var<workgroup> wg_b"));
    assert!(!wgsl.contains("wg_dead"));
    assert!(wgsl.contains("fn helper_a"));
    assert!(wgsl.contains("fn helper_b"));
    assert!(!wgsl.contains("helper_dead"));

    // Library module with zero entry points must be left untouched.
    let lib_src = r#"
var<workgroup> lib_wg: array<u32, 4>;
fn lib_fn(i: u32) -> u32 {
    return lib_wg[i];
}
"#;
    let mut lib = parse_wgsl(lib_src);
    let lib_stats = prune_dead_module_items(&mut lib);
    assert_eq!(lib_stats.dead_globals_removed, 0);
    assert_eq!(lib_stats.dead_functions_removed, 0);
    assert_eq!(lib.functions.len(), 1);
    assert_eq!(lib.global_variables.len(), 1);
}

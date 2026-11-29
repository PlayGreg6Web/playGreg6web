#![forbid(unsafe_code)]

//! S81 (#2296): Deterministic Naga IR Optimizer Equivalence & Validation Property Fuzzer.
//!
//! Systematically stress-tests `playgta6_shaders::ir_opt::{optimize_module, optimize_function}`
//! across hundreds of deterministically generated valid Naga compute modules + targeted
//! adversarial edge cases, verifying 4 strict invariants on every module:
//!
//! 1. Original module passes `naga::valid::Validator` (generator soundness).
//! 2. Optimized module (`optimize_module`) passes `naga::valid::Validator`.
//! 3. Optimized module writes valid WGSL (`naga::back::wgsl::write_string`), parses back cleanly
//!    (`naga::front::wgsl::parse_str`), and re-passes `naga::valid::Validator` (WGSL round-trip
//!    safety: catches illegal float literals, `-2147483648` traps, const-eval overflows/shifts/
//!    div-by-zero, and broken `Statement::Emit` ranges).
//! 4. Direct Naga IR reference evaluation over a grid of edge-case input vectors produces
//!    bit-identical `u32`/`i32`/`f32` outputs (preserving `-0.0` sign bits and NaN-ness) before vs.
//!    after optimization, AND second-pass optimization is idempotent & semantically identical.

use std::collections::HashMap;
use std::num::NonZeroU32;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, BinaryOperator, Binding, Block, BuiltIn, Constant, EntryPoint,
    Expression, Function, FunctionArgument, FunctionResult, GlobalVariable, Handle, Literal,
    LocalVariable, MathFunction, MemoryDecorations, Module, Range, RelationalFunction,
    ResourceBinding, Scalar, ScalarKind, ShaderStage, Span, Statement, StorageAccess, SwitchCase,
    SwitchValue, SwizzleComponent, Type, TypeInner, UnaryOperator, VectorSize,
};
use playgta6_shaders::ir_opt::{IrOptStats, optimize_function, optimize_module};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

const IN_LEN: usize = 16;
const OUT_LEN: usize = 16;
const SCRATCH_LEN: usize = 8;
const UBUF_LEN: usize = 8;
const MAX_LOOP_ITERS: usize = 64;
const MAX_EVAL_STEPS: usize = 50_000;

// ============================================================================
// 1. Deterministic PRNG (SplitMix64)
// ============================================================================

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() % (upper as u64)) as usize
    }

    #[inline]
    fn gen_bool(&mut self, numerator: u64, denominator: u64) -> bool {
        (self.next_u64() % denominator) < numerator
    }

    #[inline]
    fn choose<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[self.gen_range(slice.len())]
    }
}

// ============================================================================
// 2. Naga Validation & WGSL Round-Trip Helpers
// ============================================================================

fn validate_naga(module: &Module) -> Result<naga::valid::ModuleInfo, String> {
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    validator
        .validate(module)
        .map_err(|e| format!("naga validation failed:\n{}", e.emit_to_string("")))
}

fn validate_and_wgsl_roundtrip(module: &Module) -> Result<String, String> {
    let info = validate_naga(module)?;
    let wgsl =
        naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty())
            .map_err(|e| format!("naga WGSL emission failed: {e:?}"))?;
    let reparsed = naga::front::wgsl::parse_str(&wgsl).map_err(|e| {
        format!(
            "WGSL round-trip parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    })?;
    let mut revalidator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    revalidator.validate(&reparsed).map_err(|e| {
        format!(
            "WGSL round-trip validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    })?;
    Ok(wgsl)
}

// ============================================================================
// 3. Direct Naga IR Reference Interpreter / Evaluator
// ============================================================================

#[derive(Debug, Clone)]
enum PtrRoot {
    Global(Handle<GlobalVariable>),
    Local(usize, Handle<LocalVariable>), // (frame_id, local_handle)
}

#[derive(Debug, Clone)]
struct PtrRef {
    root: PtrRoot,
    path: Vec<usize>,
}

#[derive(Debug, Clone)]
enum Value {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    VecU32(Vec<u32>),
    VecI32(Vec<i32>),
    VecF32(Vec<f32>),
    VecBool(Vec<bool>),
    Array(Vec<Value>),
    Ptr(PtrRef),
}

impl Value {
    fn as_u32(&self) -> u32 {
        match *self {
            Value::U32(v) => v,
            _ => panic!("expected U32, got {self:?}"),
        }
    }

    fn as_i32(&self) -> i32 {
        match *self {
            Value::I32(v) => v,
            _ => panic!("expected I32, got {self:?}"),
        }
    }

    fn as_f32(&self) -> f32 {
        match *self {
            Value::F32(v) => v,
            _ => panic!("expected F32, got {self:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match *self {
            Value::Bool(v) => v,
            _ => panic!("expected Bool, got {self:?}"),
        }
    }

    fn as_index(&self) -> usize {
        match *self {
            Value::U32(v) => v as usize,
            Value::I32(v) => v.max(0) as usize,
            _ => panic!("expected integer index, got {self:?}"),
        }
    }

    fn as_ptr(&self) -> &PtrRef {
        match self {
            Value::Ptr(p) => p,
            _ => panic!("expected Ptr, got {self:?}"),
        }
    }

    fn extract_elem(&self, idx: usize) -> Value {
        match self {
            Value::VecU32(v) => Value::U32(v[idx.min(v.len() - 1)]),
            Value::VecI32(v) => Value::I32(v[idx.min(v.len() - 1)]),
            Value::VecF32(v) => Value::F32(v[idx.min(v.len() - 1)]),
            Value::VecBool(v) => Value::Bool(v[idx.min(v.len() - 1)]),
            Value::Array(a) => a[idx.min(a.len() - 1)].clone(),
            _ => panic!("cannot index into {self:?}"),
        }
    }

    fn write_path(&mut self, path: &[usize], val: Value) {
        if path.is_empty() {
            *self = val;
            return;
        }
        let idx = path[0];
        let rest = &path[1..];
        match self {
            Value::Array(a) => {
                if a.is_empty() {
                    return;
                }
                let clamped = idx.min(a.len() - 1);
                a[clamped].write_path(rest, val);
            }
            Value::VecU32(v) => {
                debug_assert!(rest.is_empty());
                let clamped = idx.min(v.len() - 1);
                v[clamped] = val.as_u32();
            }
            Value::VecI32(v) => {
                debug_assert!(rest.is_empty());
                let clamped = idx.min(v.len() - 1);
                v[clamped] = val.as_i32();
            }
            Value::VecF32(v) => {
                debug_assert!(rest.is_empty());
                let clamped = idx.min(v.len() - 1);
                v[clamped] = val.as_f32();
            }
            Value::VecBool(v) => {
                debug_assert!(rest.is_empty());
                let clamped = idx.min(v.len() - 1);
                v[clamped] = val.as_bool();
            }
            _ => panic!("cannot write path {path:?} into {self:?}"),
        }
    }

    fn read_path(&self, path: &[usize]) -> Value {
        let mut cur = self;
        for (i, &idx) in path.iter().enumerate() {
            match cur {
                Value::Array(a) => {
                    let clamped = idx.min(a.len() - 1);
                    cur = &a[clamped];
                }
                Value::VecU32(v) => {
                    debug_assert_eq!(i + 1, path.len());
                    return Value::U32(v[idx.min(v.len() - 1)]);
                }
                Value::VecI32(v) => {
                    debug_assert_eq!(i + 1, path.len());
                    return Value::I32(v[idx.min(v.len() - 1)]);
                }
                Value::VecF32(v) => {
                    debug_assert_eq!(i + 1, path.len());
                    return Value::F32(v[idx.min(v.len() - 1)]);
                }
                Value::VecBool(v) => {
                    debug_assert_eq!(i + 1, path.len());
                    return Value::Bool(v[idx.min(v.len() - 1)]);
                }
                _ => panic!("cannot read path {path:?} from {cur:?}"),
            }
        }
        cur.clone()
    }
}

#[derive(Debug, Clone)]
struct EvalInputs {
    gid: [u32; 3],
    in_u: [u32; IN_LEN],
    in_i: [i32; IN_LEN],
    in_f: [f32; IN_LEN],
    in_vf: [[f32; 4]; IN_LEN],
    ubuf: [[u32; 4]; UBUF_LEN],
    init_out_u: [u32; OUT_LEN],
    init_out_i: [i32; OUT_LEN],
    init_out_f: [f32; OUT_LEN],
    init_scratch_u: [u32; SCRATCH_LEN],
}

#[derive(Debug, Clone)]
struct EvalOutputs {
    out_u: Vec<u32>,
    out_i: Vec<i32>,
    out_f: Vec<f32>,
    scratch_u: Vec<u32>,
}

fn compare_outputs(label: &str, expected: &EvalOutputs, actual: &EvalOutputs) -> Result<(), String> {
    if expected.out_u != actual.out_u {
        return Err(format!(
            "{label}: out_u mismatch!\n  expected: {:08x?}\n  actual:   {:08x?}",
            expected.out_u, actual.out_u
        ));
    }
    if expected.out_i != actual.out_i {
        return Err(format!(
            "{label}: out_i mismatch!\n  expected: {:?}\n  actual:   {:?}",
            expected.out_i, actual.out_i
        ));
    }
    if expected.scratch_u != actual.scratch_u {
        return Err(format!(
            "{label}: scratch_u mismatch!\n  expected: {:08x?}\n  actual:   {:08x?}",
            expected.scratch_u, actual.scratch_u
        ));
    }
    if expected.out_f.len() != actual.out_f.len() {
        return Err(format!(
            "{label}: out_f len mismatch ({} vs {})",
            expected.out_f.len(),
            actual.out_f.len()
        ));
    }
    for (idx, (&a, &b)) in expected.out_f.iter().zip(actual.out_f.iter()).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        if a.is_nan() != b.is_nan() || a.to_bits() != b.to_bits() {
            return Err(format!(
                "{label}: out_f[{idx}] bit mismatch! expected={a:?} (0x{:08x}) actual={b:?} (0x{:08x})",
                a.to_bits(),
                b.to_bits()
            ));
        }
    }
    Ok(())
}

enum Flow {
    Next,
    Break,
    Continue,
    Return(Option<Value>),
}

struct IrInterpreter<'a> {
    module: &'a Module,
    globals: HashMap<Handle<GlobalVariable>, Value>,
    frames: Vec<HashMap<Handle<LocalVariable>, Value>>,
    steps: usize,
}

impl<'a> IrInterpreter<'a> {
    fn new(module: &'a Module, inputs: &EvalInputs) -> Self {
        let mut globals = HashMap::new();
        for (gh, gv) in module.global_variables.iter() {
            let name = gv.name.as_deref().unwrap_or("");
            let val = match name {
                "in_u" => Value::Array(inputs.in_u.iter().map(|&v| Value::U32(v)).collect()),
                "in_i" => Value::Array(inputs.in_i.iter().map(|&v| Value::I32(v)).collect()),
                "in_f" => Value::Array(inputs.in_f.iter().map(|&v| Value::F32(v)).collect()),
                "in_vf" => Value::Array(
                    inputs
                        .in_vf
                        .iter()
                        .map(|v| Value::VecF32(v.to_vec()))
                        .collect(),
                ),
                "ubuf" => Value::Array(
                    inputs
                        .ubuf
                        .iter()
                        .map(|v| Value::VecU32(v.to_vec()))
                        .collect(),
                ),
                "out_u" => Value::Array(inputs.init_out_u.iter().map(|&v| Value::U32(v)).collect()),
                "out_i" => Value::Array(inputs.init_out_i.iter().map(|&v| Value::I32(v)).collect()),
                "out_f" => Value::Array(inputs.init_out_f.iter().map(|&v| Value::F32(v)).collect()),
                "scratch_u" => Value::Array(
                    inputs
                        .init_scratch_u
                        .iter()
                        .map(|&v| Value::U32(v))
                        .collect(),
                ),
                _ => zero_value_for_type(module, gv.ty),
            };
            globals.insert(gh, val);
        }
        Self {
            module,
            globals,
            frames: Vec::new(),
            steps: 0,
        }
    }

    fn run_entry_point(&mut self, inputs: &EvalInputs) -> EvalOutputs {
        let ep = &self.module.entry_points[0];
        let args = if ep.function.arguments.is_empty() {
            Vec::new()
        } else {
            vec![Value::VecU32(inputs.gid.to_vec())]
        };
        let _ = self.exec_function(&ep.function, &args);

        let mut out_u = Vec::new();
        let mut out_i = Vec::new();
        let mut out_f = Vec::new();
        let mut scratch_u = Vec::new();

        for (gh, gv) in self.module.global_variables.iter() {
            match gv.name.as_deref() {
                Some("out_u") => {
                    if let Value::Array(a) = &self.globals[&gh] {
                        out_u = a.iter().map(Value::as_u32).collect();
                    }
                }
                Some("out_i") => {
                    if let Value::Array(a) = &self.globals[&gh] {
                        out_i = a.iter().map(Value::as_i32).collect();
                    }
                }
                Some("out_f") => {
                    if let Value::Array(a) = &self.globals[&gh] {
                        out_f = a.iter().map(Value::as_f32).collect();
                    }
                }
                Some("scratch_u") => {
                    if let Value::Array(a) = &self.globals[&gh] {
                        scratch_u = a.iter().map(Value::as_u32).collect();
                    }
                }
                _ => {}
            }
        }
        EvalOutputs {
            out_u,
            out_i,
            out_f,
            scratch_u,
        }
    }

    fn exec_function(&mut self, func: &Function, args: &[Value]) -> Option<Value> {
        let frame_id = self.frames.len();
        let mut env: Vec<Option<Value>> = vec![None; func.expressions.len()];

        // Pre-populate pre-emitted expressions so local initializers and direct references work.
        for (h, expr) in func.expressions.iter() {
            match expr {
                Expression::Literal(_)
                | Expression::Constant(_)
                | Expression::ZeroValue(_)
                | Expression::FunctionArgument(_)
                | Expression::GlobalVariable(_)
                | Expression::LocalVariable(_) => {
                    let v = self.eval_expr(func, frame_id, args, &env, h);
                    env[h.index()] = Some(v);
                }
                _ => {}
            }
        }

        let mut locals = HashMap::new();
        for (lh, lv) in func.local_variables.iter() {
            let init_val = if let Some(init_h) = lv.init {
                env[init_h.index()]
                    .clone()
                    .unwrap_or_else(|| self.eval_expr(func, frame_id, args, &env, init_h))
            } else {
                zero_value_for_type(self.module, lv.ty)
            };
            locals.insert(lh, init_val);
        }
        self.frames.push(locals);

        let flow = self.exec_block(func, frame_id, args, &mut env, &func.body);
        self.frames.pop();
        match flow {
            Flow::Return(v) => v,
            Flow::Next => None,
            Flow::Break | Flow::Continue => panic!("uncaught break/continue at function root"),
        }
    }

    fn exec_block(
        &mut self,
        func: &Function,
        frame_id: usize,
        args: &[Value],
        env: &mut [Option<Value>],
        block: &Block,
    ) -> Flow {
        for stmt in block.iter() {
            self.steps += 1;
            assert!(
                self.steps <= MAX_EVAL_STEPS,
                "interpreter step limit exceeded (infinite loop?)"
            );
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let v = self.eval_expr(func, frame_id, args, env, h);
                        env[h.index()] = Some(v);
                    }
                }
                Statement::Block(inner) => {
                    let f = self.exec_block(func, frame_id, args, env, inner);
                    if !matches!(f, Flow::Next) {
                        return f;
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond = self.get_val(func, frame_id, args, env, *condition).as_bool();
                    let branch = if cond { accept } else { reject };
                    let f = self.exec_block(func, frame_id, args, env, branch);
                    if !matches!(f, Flow::Next) {
                        return f;
                    }
                }
                Statement::Switch { selector, cases } => {
                    let sel = self.get_val(func, frame_id, args, env, *selector);
                    let mut start_idx = None;
                    let mut default_idx = None;
                    for (i, case) in cases.iter().enumerate() {
                        match case.value {
                            SwitchValue::I32(k) => {
                                if matches!(sel, Value::I32(s) if s == k) {
                                    start_idx = Some(i);
                                    break;
                                }
                            }
                            SwitchValue::U32(k) => {
                                if matches!(sel, Value::U32(s) if s == k) {
                                    start_idx = Some(i);
                                    break;
                                }
                            }
                            SwitchValue::Default => default_idx = Some(i),
                        }
                    }
                    if let Some(mut idx) = start_idx.or(default_idx) {
                        while idx < cases.len() {
                            let f = self.exec_block(func, frame_id, args, env, &cases[idx].body);
                            match f {
                                Flow::Break => break,
                                Flow::Continue | Flow::Return(_) => return f,
                                Flow::Next => {
                                    if cases[idx].fall_through {
                                        idx += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    for iter in 0..MAX_LOOP_ITERS {
                        assert!(iter < MAX_LOOP_ITERS - 1, "loop iteration cap reached");
                        match self.exec_block(func, frame_id, args, env, body) {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            r @ Flow::Return(_) => return r,
                        }
                        match self.exec_block(func, frame_id, args, env, continuing) {
                            Flow::Next => {}
                            Flow::Break => break,
                            r @ Flow::Return(_) => return r,
                            Flow::Continue => panic!("continue inside continuing block"),
                        }
                        if let Some(bi) = break_if {
                            if self.get_val(func, frame_id, args, env, *bi).as_bool() {
                                break;
                            }
                        }
                    }
                }
                Statement::Break => return Flow::Break,
                Statement::Continue => return Flow::Continue,
                Statement::Return { value } => {
                    let v = value.map(|h| self.get_val(func, frame_id, args, env, h));
                    return Flow::Return(v);
                }
                Statement::Store { pointer, value } => {
                    let ptr = self
                        .get_val(func, frame_id, args, env, *pointer)
                        .as_ptr()
                        .clone();
                    let val = self.get_val(func, frame_id, args, env, *value);
                    self.write_ptr(&ptr, val);
                }
                Statement::Call {
                    function,
                    arguments,
                    result,
                } => {
                    let call_args: Vec<Value> = arguments
                        .iter()
                        .map(|&a| self.get_val(func, frame_id, args, env, a))
                        .collect();
                    let callee = &self.module.functions[*function];
                    let ret = self.exec_function(callee, &call_args);
                    if let Some(res_h) = *result {
                        env[res_h.index()] = Some(ret.expect("non-void callee must return value"));
                    }
                }
                other => panic!("unsupported statement in reference interpreter: {other:?}"),
            }
        }
        Flow::Next
    }

    fn read_ptr(&self, ptr: &PtrRef) -> Value {
        match ptr.root {
            PtrRoot::Global(gh) => self.globals[&gh].read_path(&ptr.path),
            PtrRoot::Local(fid, lh) => self.frames[fid][&lh].read_path(&ptr.path),
        }
    }

    fn write_ptr(&mut self, ptr: &PtrRef, val: Value) {
        match ptr.root {
            PtrRoot::Global(gh) => {
                self.globals
                    .get_mut(&gh)
                    .expect("global exists")
                    .write_path(&ptr.path, val);
            }
            PtrRoot::Local(fid, lh) => {
                self.frames[fid]
                    .get_mut(&lh)
                    .expect("local exists")
                    .write_path(&ptr.path, val);
            }
        }
    }

    fn get_val(
        &self,
        func: &Function,
        frame_id: usize,
        args: &[Value],
        env: &[Option<Value>],
        h: Handle<Expression>,
    ) -> Value {
        if let Some(v) = &env[h.index()] {
            v.clone()
        } else {
            // Only pre-emitted expressions may be evaluated without prior Statement::Emit.
            match func.expressions[h] {
                Expression::Literal(_)
                | Expression::Constant(_)
                | Expression::ZeroValue(_)
                | Expression::FunctionArgument(_)
                | Expression::GlobalVariable(_)
                | Expression::LocalVariable(_) => self.eval_expr(func, frame_id, args, env, h),
                ref other => panic!(
                    "unemitted expression {h:?} ({other:?}) used before Statement::Emit!"
                ),
            }
        }
    }

    fn eval_expr(
        &self,
        func: &Function,
        frame_id: usize,
        args: &[Value],
        env: &[Option<Value>],
        h: Handle<Expression>,
    ) -> Value {
        match &func.expressions[h] {
            Expression::Literal(lit) => eval_literal(*lit),
            Expression::Constant(ch) => eval_const_expr(self.module, self.module.constants[*ch].init),
            Expression::ZeroValue(ty) => zero_value_for_type(self.module, *ty),
            Expression::FunctionArgument(idx) => args[*idx as usize].clone(),
            Expression::GlobalVariable(gh) => Value::Ptr(PtrRef {
                root: PtrRoot::Global(*gh),
                path: Vec::new(),
            }),
            Expression::LocalVariable(lh) => Value::Ptr(PtrRef {
                root: PtrRoot::Local(frame_id, *lh),
                path: Vec::new(),
            }),
            Expression::Load { pointer } => {
                let ptr = self.get_val(func, frame_id, args, env, *pointer);
                self.read_ptr(ptr.as_ptr())
            }
            Expression::Access { base, index } => {
                let b = self.get_val(func, frame_id, args, env, *base);
                let i = self.get_val(func, frame_id, args, env, *index).as_index();
                match b {
                    Value::Ptr(mut p) => {
                        p.path.push(i);
                        Value::Ptr(p)
                    }
                    other => other.extract_elem(i),
                }
            }
            Expression::AccessIndex { base, index } => {
                let b = self.get_val(func, frame_id, args, env, *base);
                let i = *index as usize;
                match b {
                    Value::Ptr(mut p) => {
                        p.path.push(i);
                        Value::Ptr(p)
                    }
                    other => other.extract_elem(i),
                }
            }
            Expression::Splat { size, value } => {
                let n = *size as usize;
                match self.get_val(func, frame_id, args, env, *value) {
                    Value::U32(v) => Value::VecU32(vec![v; n]),
                    Value::I32(v) => Value::VecI32(vec![v; n]),
                    Value::F32(v) => Value::VecF32(vec![v; n]),
                    Value::Bool(v) => Value::VecBool(vec![v; n]),
                    other => panic!("cannot splat {other:?}"),
                }
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let v = self.get_val(func, frame_id, args, env, *vector);
                let n = *size as usize;
                let lanes: Vec<usize> = pattern[..n]
                    .iter()
                    .map(|c| match c {
                        SwizzleComponent::X => 0,
                        SwizzleComponent::Y => 1,
                        SwizzleComponent::Z => 2,
                        SwizzleComponent::W => 3,
                    })
                    .collect();
                match v {
                    Value::VecU32(a) => Value::VecU32(lanes.into_iter().map(|i| a[i]).collect()),
                    Value::VecI32(a) => Value::VecI32(lanes.into_iter().map(|i| a[i]).collect()),
                    Value::VecF32(a) => Value::VecF32(lanes.into_iter().map(|i| a[i]).collect()),
                    Value::VecBool(a) => Value::VecBool(lanes.into_iter().map(|i| a[i]).collect()),
                    other => panic!("cannot swizzle {other:?}"),
                }
            }
            Expression::Compose { ty, components } => {
                let vals: Vec<Value> = components
                    .iter()
                    .map(|&c| self.get_val(func, frame_id, args, env, c))
                    .collect();
                match &self.module.types[*ty].inner {
                    TypeInner::Vector { scalar, .. } => match scalar.kind {
                        ScalarKind::Uint => {
                            let mut out = Vec::new();
                            for v in vals {
                                match v {
                                    Value::U32(x) => out.push(x),
                                    Value::VecU32(xs) => out.extend(xs),
                                    other => panic!("bad vec u32 compose elem {other:?}"),
                                }
                            }
                            Value::VecU32(out)
                        }
                        ScalarKind::Sint => {
                            let mut out = Vec::new();
                            for v in vals {
                                match v {
                                    Value::I32(x) => out.push(x),
                                    Value::VecI32(xs) => out.extend(xs),
                                    other => panic!("bad vec i32 compose elem {other:?}"),
                                }
                            }
                            Value::VecI32(out)
                        }
                        ScalarKind::Float => {
                            let mut out = Vec::new();
                            for v in vals {
                                match v {
                                    Value::F32(x) => out.push(x),
                                    Value::VecF32(xs) => out.extend(xs),
                                    other => panic!("bad vec f32 compose elem {other:?}"),
                                }
                            }
                            Value::VecF32(out)
                        }
                        ScalarKind::Bool => {
                            let mut out = Vec::new();
                            for v in vals {
                                match v {
                                    Value::Bool(x) => out.push(x),
                                    Value::VecBool(xs) => out.extend(xs),
                                    other => panic!("bad vec bool compose elem {other:?}"),
                                }
                            }
                            Value::VecBool(out)
                        }
                        other => panic!("unsupported vector compose scalar {other:?}"),
                    },
                    TypeInner::Array { .. } => Value::Array(vals),
                    other => panic!("unsupported Compose target type {other:?}"),
                }
            }
            Expression::Unary { op, expr } => {
                let v = self.get_val(func, frame_id, args, env, *expr);
                eval_unary(*op, v)
            }
            Expression::Binary { op, left, right } => {
                let l = self.get_val(func, frame_id, args, env, *left);
                let r = self.get_val(func, frame_id, args, env, *right);
                eval_binary(*op, l, r)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let c = self.get_val(func, frame_id, args, env, *condition);
                let a = self.get_val(func, frame_id, args, env, *accept);
                let r = self.get_val(func, frame_id, args, env, *reject);
                eval_select(c, a, r)
            }
            Expression::Relational { fun, argument } => {
                let v = self.get_val(func, frame_id, args, env, *argument);
                eval_relational(*fun, v)
            }
            Expression::As {
                expr,
                kind,
                convert,
            } => {
                let v = self.get_val(func, frame_id, args, env, *expr);
                eval_as(v, *kind, *convert)
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                let v0 = self.get_val(func, frame_id, args, env, *arg);
                let v1 = arg1.map(|h| self.get_val(func, frame_id, args, env, h));
                let v2 = arg2.map(|h| self.get_val(func, frame_id, args, env, h));
                let v3 = arg3.map(|h| self.get_val(func, frame_id, args, env, h));
                eval_math(*fun, v0, v1, v2, v3)
            }
            Expression::ArrayLength(base) => {
                let ptr = self.get_val(func, frame_id, args, env, *base);
                let val = self.read_ptr(ptr.as_ptr());
                match val {
                    Value::Array(a) => Value::U32(a.len() as u32),
                    other => panic!("ArrayLength on non-array {other:?}"),
                }
            }
            other => panic!("unsupported expression in reference interpreter: {other:?}"),
        }
    }
}

fn eval_literal(lit: Literal) -> Value {
    match lit {
        Literal::U32(v) => Value::U32(v),
        Literal::I32(v) => Value::I32(v),
        Literal::F32(v) => Value::F32(v),
        Literal::Bool(v) => Value::Bool(v),
        other => panic!("unsupported literal: {other:?}"),
    }
}

fn eval_const_expr(module: &Module, h: Handle<Expression>) -> Value {
    match &module.global_expressions[h] {
        Expression::Literal(lit) => eval_literal(*lit),
        Expression::ZeroValue(ty) => zero_value_for_type(module, *ty),
        Expression::Splat { size, value } => {
            let n = *size as usize;
            match eval_const_expr(module, *value) {
                Value::U32(v) => Value::VecU32(vec![v; n]),
                Value::I32(v) => Value::VecI32(vec![v; n]),
                Value::F32(v) => Value::VecF32(vec![v; n]),
                Value::Bool(v) => Value::VecBool(vec![v; n]),
                other => panic!("unsupported const splat: {other:?}"),
            }
        }
        other => panic!("unsupported global const expr: {other:?}"),
    }
}

fn zero_value_for_type(module: &Module, ty: Handle<Type>) -> Value {
    match &module.types[ty].inner {
        TypeInner::Scalar(s) => match s.kind {
            ScalarKind::Uint => Value::U32(0),
            ScalarKind::Sint => Value::I32(0),
            ScalarKind::Float => Value::F32(0.0),
            ScalarKind::Bool => Value::Bool(false),
            other => panic!("unsupported zero scalar: {other:?}"),
        },
        TypeInner::Vector { size, scalar } => {
            let n = *size as usize;
            match scalar.kind {
                ScalarKind::Uint => Value::VecU32(vec![0; n]),
                ScalarKind::Sint => Value::VecI32(vec![0; n]),
                ScalarKind::Float => Value::VecF32(vec![0.0; n]),
                ScalarKind::Bool => Value::VecBool(vec![false; n]),
                other => panic!("unsupported zero vector scalar: {other:?}"),
            }
        }
        TypeInner::Array { base, size, .. } => {
            let len = match *size {
                ArraySize::Constant(n) => n.get() as usize,
                _ => OUT_LEN,
            };
            Value::Array((0..len).map(|_| zero_value_for_type(module, *base)).collect())
        }
        other => panic!("unsupported zero type: {other:?}"),
    }
}

fn eval_unary(op: UnaryOperator, v: Value) -> Value {
    match (op, v) {
        (UnaryOperator::Negate, Value::I32(x)) => Value::I32(x.wrapping_neg()),
        (UnaryOperator::Negate, Value::F32(x)) => Value::F32(-x),
        (UnaryOperator::Negate, Value::VecI32(xs)) => {
            Value::VecI32(xs.into_iter().map(i32::wrapping_neg).collect())
        }
        (UnaryOperator::Negate, Value::VecF32(xs)) => {
            Value::VecF32(xs.into_iter().map(|x| -x).collect())
        }
        (UnaryOperator::LogicalNot, Value::Bool(b)) => Value::Bool(!b),
        (UnaryOperator::LogicalNot, Value::VecBool(bs)) => {
            Value::VecBool(bs.into_iter().map(|b| !b).collect())
        }
        (UnaryOperator::BitwiseNot, Value::U32(x)) => Value::U32(!x),
        (UnaryOperator::BitwiseNot, Value::I32(x)) => Value::I32(!x),
        (UnaryOperator::BitwiseNot, Value::VecU32(xs)) => {
            Value::VecU32(xs.into_iter().map(|x| !x).collect())
        }
        (UnaryOperator::BitwiseNot, Value::VecI32(xs)) => {
            Value::VecI32(xs.into_iter().map(|x| !x).collect())
        }
        (op, v) => panic!("unsupported unary {op:?} on {v:?}"),
    }
}

#[inline]
fn wgsl_div_u32(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { a / b }
}
#[inline]
fn wgsl_mod_u32(a: u32, b: u32) -> u32 {
    if b == 0 { 0 } else { a % b }
}
#[inline]
fn wgsl_div_i32(a: i32, b: i32) -> i32 {
    if b == 0 || (a == i32::MIN && b == -1) {
        a
    } else {
        a / b
    }
}
#[inline]
fn wgsl_mod_i32(a: i32, b: i32) -> i32 {
    if b == 0 || (a == i32::MIN && b == -1) {
        0
    } else {
        a % b
    }
}

fn eval_bin_u32(op: BinaryOperator, a: u32, b: u32) -> Value {
    match op {
        BinaryOperator::Add => Value::U32(a.wrapping_add(b)),
        BinaryOperator::Subtract => Value::U32(a.wrapping_sub(b)),
        BinaryOperator::Multiply => Value::U32(a.wrapping_mul(b)),
        BinaryOperator::Divide => Value::U32(wgsl_div_u32(a, b)),
        BinaryOperator::Modulo => Value::U32(wgsl_mod_u32(a, b)),
        BinaryOperator::And => Value::U32(a & b),
        BinaryOperator::InclusiveOr => Value::U32(a | b),
        BinaryOperator::ExclusiveOr => Value::U32(a ^ b),
        BinaryOperator::ShiftLeft => Value::U32(a.wrapping_shl(b & 31)),
        BinaryOperator::ShiftRight => Value::U32(a.wrapping_shr(b & 31)),
        BinaryOperator::Equal => Value::Bool(a == b),
        BinaryOperator::NotEqual => Value::Bool(a != b),
        BinaryOperator::Less => Value::Bool(a < b),
        BinaryOperator::LessEqual => Value::Bool(a <= b),
        BinaryOperator::Greater => Value::Bool(a > b),
        BinaryOperator::GreaterEqual => Value::Bool(a >= b),
        _ => panic!("unsupported u32 binary op {op:?}"),
    }
}

fn eval_bin_i32(op: BinaryOperator, a: i32, b: i32) -> Value {
    match op {
        BinaryOperator::Add => Value::I32(a.wrapping_add(b)),
        BinaryOperator::Subtract => Value::I32(a.wrapping_sub(b)),
        BinaryOperator::Multiply => Value::I32(a.wrapping_mul(b)),
        BinaryOperator::Divide => Value::I32(wgsl_div_i32(a, b)),
        BinaryOperator::Modulo => Value::I32(wgsl_mod_i32(a, b)),
        BinaryOperator::And => Value::I32(a & b),
        BinaryOperator::InclusiveOr => Value::I32(a | b),
        BinaryOperator::ExclusiveOr => Value::I32(a ^ b),
        BinaryOperator::Equal => Value::Bool(a == b),
        BinaryOperator::NotEqual => Value::Bool(a != b),
        BinaryOperator::Less => Value::Bool(a < b),
        BinaryOperator::LessEqual => Value::Bool(a <= b),
        BinaryOperator::Greater => Value::Bool(a > b),
        BinaryOperator::GreaterEqual => Value::Bool(a >= b),
        _ => panic!("unsupported i32 binary op {op:?}"),
    }
}

fn eval_bin_f32(op: BinaryOperator, a: f32, b: f32) -> Value {
    match op {
        BinaryOperator::Add => Value::F32(a + b),
        BinaryOperator::Subtract => Value::F32(a - b),
        BinaryOperator::Multiply => Value::F32(a * b),
        BinaryOperator::Divide => Value::F32(a / b),
        BinaryOperator::Modulo => Value::F32(a % b),
        BinaryOperator::Equal => Value::Bool(a == b),
        BinaryOperator::NotEqual => Value::Bool(a != b),
        BinaryOperator::Less => Value::Bool(a < b),
        BinaryOperator::LessEqual => Value::Bool(a <= b),
        BinaryOperator::Greater => Value::Bool(a > b),
        BinaryOperator::GreaterEqual => Value::Bool(a >= b),
        _ => panic!("unsupported f32 binary op {op:?}"),
    }
}

fn eval_bin_bool(op: BinaryOperator, a: bool, b: bool) -> Value {
    match op {
        BinaryOperator::LogicalAnd | BinaryOperator::And => Value::Bool(a && b),
        BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr => Value::Bool(a || b),
        BinaryOperator::Equal => Value::Bool(a == b),
        BinaryOperator::NotEqual => Value::Bool(a != b),
        _ => panic!("unsupported bool binary op {op:?}"),
    }
}

fn eval_binary(op: BinaryOperator, left: Value, right: Value) -> Value {
    let is_cmp = matches!(
        op,
        BinaryOperator::Equal
            | BinaryOperator::NotEqual
            | BinaryOperator::Less
            | BinaryOperator::LessEqual
            | BinaryOperator::Greater
            | BinaryOperator::GreaterEqual
    );
    match (left, right) {
        (Value::U32(a), Value::U32(b)) => eval_bin_u32(op, a, b),
        (Value::I32(a), Value::I32(b)) => eval_bin_i32(op, a, b),
        (Value::I32(a), Value::U32(b)) => match op {
            BinaryOperator::ShiftLeft => Value::I32(a.wrapping_shl(b & 31)),
            BinaryOperator::ShiftRight => Value::I32(a.wrapping_shr(b & 31)),
            _ => panic!("unsupported i32/u32 binary op {op:?}"),
        },
        (Value::F32(a), Value::F32(b)) => eval_bin_f32(op, a, b),
        (Value::Bool(a), Value::Bool(b)) => eval_bin_bool(op, a, b),
        (Value::VecU32(a), Value::VecU32(b)) => {
            if is_cmp {
                Value::VecBool(
                    a.into_iter()
                        .zip(b)
                        .map(|(x, y)| eval_bin_u32(op, x, y).as_bool())
                        .collect(),
                )
            } else {
                Value::VecU32(
                    a.into_iter()
                        .zip(b)
                        .map(|(x, y)| eval_bin_u32(op, x, y).as_u32())
                        .collect(),
                )
            }
        }
        (Value::VecU32(a), Value::U32(b)) => Value::VecU32(
            a.into_iter()
                .map(|x| eval_bin_u32(op, x, b).as_u32())
                .collect(),
        ),
        (Value::U32(a), Value::VecU32(b)) => Value::VecU32(
            b.into_iter()
                .map(|y| eval_bin_u32(op, a, y).as_u32())
                .collect(),
        ),
        (Value::VecI32(a), Value::VecI32(b)) => {
            if is_cmp {
                Value::VecBool(
                    a.into_iter()
                        .zip(b)
                        .map(|(x, y)| eval_bin_i32(op, x, y).as_bool())
                        .collect(),
                )
            } else {
                Value::VecI32(
                    a.into_iter()
                        .zip(b)
                        .map(|(x, y)| eval_bin_i32(op, x, y).as_i32())
                        .collect(),
                )
            }
        }
        (Value::VecI32(a), Value::VecU32(b)) => match op {
            BinaryOperator::ShiftLeft => Value::VecI32(
                a.into_iter()
                    .zip(b)
                    .map(|(x, y)| x.wrapping_shl(y & 31))
                    .collect(),
            ),
            BinaryOperator::ShiftRight => Value::VecI32(
                a.into_iter()
                    .zip(b)
                    .map(|(x, y)| x.wrapping_shr(y & 31))
                    .collect(),
            ),
            _ => panic!("unsupported vec i32/u32 op {op:?}"),
        },
        (Value::VecI32(a), Value::I32(b)) => Value::VecI32(
            a.into_iter()
                .map(|x| eval_bin_i32(op, x, b).as_i32())
                .collect(),
        ),
        (Value::I32(a), Value::VecI32(b)) => Value::VecI32(
            b.into_iter()
                .map(|y| eval_bin_i32(op, a, y).as_i32())
                .collect(),
        ),
        (Value::VecF32(a), Value::VecF32(b)) => {
            if is_cmp {
                Value::VecBool(
                    a.into_iter()
                        .zip(b)
                        .map(|(x, y)| eval_bin_f32(op, x, y).as_bool())
                        .collect(),
                )
            } else {
                Value::VecF32(
                    a.into_iter()
                        .zip(b)
                        .map(|(x, y)| eval_bin_f32(op, x, y).as_f32())
                        .collect(),
                )
            }
        }
        (Value::VecF32(a), Value::F32(b)) => Value::VecF32(
            a.into_iter()
                .map(|x| eval_bin_f32(op, x, b).as_f32())
                .collect(),
        ),
        (Value::F32(a), Value::VecF32(b)) => Value::VecF32(
            b.into_iter()
                .map(|y| eval_bin_f32(op, a, y).as_f32())
                .collect(),
        ),
        (Value::VecBool(a), Value::VecBool(b)) => Value::VecBool(
            a.into_iter()
                .zip(b)
                .map(|(x, y)| eval_bin_bool(op, x, y).as_bool())
                .collect(),
        ),
        (l, r) => panic!("unsupported binary {op:?} on ({l:?}, {r:?})"),
    }
}

fn eval_select(cond: Value, accept: Value, reject: Value) -> Value {
    match (cond, accept, reject) {
        (Value::Bool(c), a, r) => {
            if c {
                a
            } else {
                r
            }
        }
        (Value::VecBool(cs), Value::VecU32(a), Value::VecU32(r)) => Value::VecU32(
            cs.into_iter()
                .zip(a)
                .zip(r)
                .map(|((c, av), rv)| if c { av } else { rv })
                .collect(),
        ),
        (Value::VecBool(cs), Value::VecI32(a), Value::VecI32(r)) => Value::VecI32(
            cs.into_iter()
                .zip(a)
                .zip(r)
                .map(|((c, av), rv)| if c { av } else { rv })
                .collect(),
        ),
        (Value::VecBool(cs), Value::VecF32(a), Value::VecF32(r)) => Value::VecF32(
            cs.into_iter()
                .zip(a)
                .zip(r)
                .map(|((c, av), rv)| if c { av } else { rv })
                .collect(),
        ),
        (Value::VecBool(cs), Value::VecBool(a), Value::VecBool(r)) => Value::VecBool(
            cs.into_iter()
                .zip(a)
                .zip(r)
                .map(|((c, av), rv)| if c { av } else { rv })
                .collect(),
        ),
        (c, a, r) => panic!("unsupported select({c:?}, {a:?}, {r:?})"),
    }
}

fn eval_relational(fun: RelationalFunction, v: Value) -> Value {
    match (fun, v) {
        (RelationalFunction::All, Value::VecBool(bs)) => Value::Bool(bs.into_iter().all(|b| b)),
        (RelationalFunction::Any, Value::VecBool(bs)) => Value::Bool(bs.into_iter().any(|b| b)),
        (RelationalFunction::IsNan, Value::F32(f)) => Value::Bool(f.is_nan()),
        (RelationalFunction::IsNan, Value::VecF32(fs)) => {
            Value::VecBool(fs.into_iter().map(f32::is_nan).collect())
        }
        (RelationalFunction::IsInf, Value::F32(f)) => Value::Bool(f.is_infinite()),
        (RelationalFunction::IsInf, Value::VecF32(fs)) => {
            Value::VecBool(fs.into_iter().map(f32::is_infinite).collect())
        }
        (fun, v) => panic!("unsupported relational {fun:?} on {v:?}"),
    }
}

fn eval_as_scalar_u32(v: u32, kind: ScalarKind, convert: Option<u8>) -> Value {
    match (kind, convert) {
        (ScalarKind::Uint, _) => Value::U32(v),
        (ScalarKind::Sint, _) => Value::I32(v as i32),
        (ScalarKind::Float, None) => Value::F32(f32::from_bits(v)),
        (ScalarKind::Float, Some(4)) => Value::F32(v as f32),
        (ScalarKind::Bool, Some(_)) => Value::Bool(v != 0),
        _ => panic!("unsupported As(u32 -> {kind:?}, {convert:?})"),
    }
}

fn eval_as_scalar_i32(v: i32, kind: ScalarKind, convert: Option<u8>) -> Value {
    match (kind, convert) {
        (ScalarKind::Sint, _) => Value::I32(v),
        (ScalarKind::Uint, _) => Value::U32(v as u32),
        (ScalarKind::Float, None) => Value::F32(f32::from_bits(v as u32)),
        (ScalarKind::Float, Some(4)) => Value::F32(v as f32),
        (ScalarKind::Bool, Some(_)) => Value::Bool(v != 0),
        _ => panic!("unsupported As(i32 -> {kind:?}, {convert:?})"),
    }
}

fn eval_as_scalar_f32(v: f32, kind: ScalarKind, convert: Option<u8>) -> Value {
    match (kind, convert) {
        (ScalarKind::Float, _) => Value::F32(v),
        (ScalarKind::Uint, None) => Value::U32(v.to_bits()),
        (ScalarKind::Sint, None) => Value::I32(v.to_bits() as i32),
        (ScalarKind::Uint, Some(4)) => Value::U32(v as u32),
        (ScalarKind::Sint, Some(4)) => Value::I32(v as i32),
        (ScalarKind::Bool, Some(_)) => Value::Bool(v != 0.0),
        _ => panic!("unsupported As(f32 -> {kind:?}, {convert:?})"),
    }
}

fn eval_as_scalar_bool(v: bool, kind: ScalarKind, convert: Option<u8>) -> Value {
    match (kind, convert) {
        (ScalarKind::Bool, _) => Value::Bool(v),
        (ScalarKind::Uint, Some(4)) => Value::U32(u32::from(v)),
        (ScalarKind::Sint, Some(4)) => Value::I32(i32::from(v)),
        (ScalarKind::Float, Some(4)) => Value::F32(if v { 1.0 } else { 0.0 }),
        _ => panic!("unsupported As(bool -> {kind:?}, {convert:?})"),
    }
}

fn eval_as(v: Value, kind: ScalarKind, convert: Option<u8>) -> Value {
    match v {
        Value::U32(x) => eval_as_scalar_u32(x, kind, convert),
        Value::I32(x) => eval_as_scalar_i32(x, kind, convert),
        Value::F32(x) => eval_as_scalar_f32(x, kind, convert),
        Value::Bool(x) => eval_as_scalar_bool(x, kind, convert),
        Value::VecU32(xs) => match kind {
            ScalarKind::Uint => Value::VecU32(xs),
            ScalarKind::Sint => Value::VecI32(xs.into_iter().map(|x| x as i32).collect()),
            ScalarKind::Float => Value::VecF32(
                xs.into_iter()
                    .map(|x| eval_as_scalar_u32(x, kind, convert).as_f32())
                    .collect(),
            ),
            ScalarKind::Bool => Value::VecBool(xs.into_iter().map(|x| x != 0).collect()),
            _ => panic!("unsupported vec u32 As -> {kind:?}"),
        },
        Value::VecI32(xs) => match kind {
            ScalarKind::Sint => Value::VecI32(xs),
            ScalarKind::Uint => Value::VecU32(xs.into_iter().map(|x| x as u32).collect()),
            ScalarKind::Float => Value::VecF32(
                xs.into_iter()
                    .map(|x| eval_as_scalar_i32(x, kind, convert).as_f32())
                    .collect(),
            ),
            ScalarKind::Bool => Value::VecBool(xs.into_iter().map(|x| x != 0).collect()),
            _ => panic!("unsupported vec i32 As -> {kind:?}"),
        },
        Value::VecF32(xs) => match kind {
            ScalarKind::Float => Value::VecF32(xs),
            ScalarKind::Uint => Value::VecU32(
                xs.into_iter()
                    .map(|x| eval_as_scalar_f32(x, kind, convert).as_u32())
                    .collect(),
            ),
            ScalarKind::Sint => Value::VecI32(
                xs.into_iter()
                    .map(|x| eval_as_scalar_f32(x, kind, convert).as_i32())
                    .collect(),
            ),
            ScalarKind::Bool => Value::VecBool(xs.into_iter().map(|x| x != 0.0).collect()),
            _ => panic!("unsupported vec f32 As -> {kind:?}"),
        },
        Value::VecBool(xs) => match kind {
            ScalarKind::Bool => Value::VecBool(xs),
            ScalarKind::Uint => Value::VecU32(xs.into_iter().map(u32::from).collect()),
            ScalarKind::Sint => Value::VecI32(xs.into_iter().map(i32::from).collect()),
            ScalarKind::Float => {
                Value::VecF32(xs.into_iter().map(|b| if b { 1.0 } else { 0.0 }).collect())
            }
            _ => panic!("unsupported vec bool As -> {kind:?}"),
        },
        other => panic!("unsupported As on {other:?}"),
    }
}

fn eval_extract_bits_u32(e: u32, offset: u32, count: u32) -> u32 {
    let o = offset.min(32);
    let c = count.min(32 - o);
    if c == 0 {
        0
    } else if c == 32 {
        e
    } else {
        (e >> o) & ((1u32 << c) - 1)
    }
}

fn eval_insert_bits_u32(e: u32, newbits: u32, offset: u32, count: u32) -> u32 {
    let o = offset.min(32);
    let c = count.min(32 - o);
    if c == 0 {
        e
    } else if c == 32 {
        newbits
    } else {
        let mask = ((1u32 << c) - 1) << o;
        (e & !mask) | ((newbits << o) & mask)
    }
}

fn eval_extract_bits_i32(e: i32, offset: u32, count: u32) -> i32 {
    let o = offset.min(32);
    let c = count.min(32 - o);
    if c == 0 {
        0
    } else if c == 32 {
        e
    } else {
        let shl = 32 - o - c;
        let shr = 32 - c;
        e.wrapping_shl(shl) >> shr
    }
}

fn eval_insert_bits_i32(e: i32, newbits: i32, offset: u32, count: u32) -> i32 {
    eval_insert_bits_u32(e as u32, newbits as u32, offset, count) as i32
}

fn eval_math_scalar_u32(fun: MathFunction, a0: u32, a1: Option<u32>, a2: Option<u32>, a3: Option<u32>) -> u32 {
    match fun {
        MathFunction::Abs => a0,
        MathFunction::Min => a0.min(a1.unwrap()),
        MathFunction::Max => a0.max(a1.unwrap()),
        MathFunction::Clamp => a0.max(a1.unwrap()).min(a2.unwrap()),
        MathFunction::CountOneBits => a0.count_ones(),
        MathFunction::CountLeadingZeros => a0.leading_zeros(),
        MathFunction::CountTrailingZeros => a0.trailing_zeros(),
        MathFunction::ReverseBits => a0.reverse_bits(),
        MathFunction::FirstLeadingBit => {
            if a0 == 0 {
                u32::MAX
            } else {
                31 - a0.leading_zeros()
            }
        }
        MathFunction::FirstTrailingBit => {
            if a0 == 0 {
                u32::MAX
            } else {
                a0.trailing_zeros()
            }
        }
        MathFunction::ExtractBits => eval_extract_bits_u32(a0, a1.unwrap(), a2.unwrap()),
        MathFunction::InsertBits => eval_insert_bits_u32(a0, a1.unwrap(), a2.unwrap(), a3.unwrap()),
        _ => panic!("unsupported u32 MathFunction {fun:?}"),
    }
}

fn eval_math_scalar_i32(fun: MathFunction, a0: i32, a1: Option<i32>, a2: Option<u32>, a3: Option<u32>, raw1_u32: Option<u32>) -> i32 {
    match fun {
        MathFunction::Abs => a0.wrapping_abs(),
        MathFunction::Min => a0.min(a1.unwrap()),
        MathFunction::Max => a0.max(a1.unwrap()),
        MathFunction::Clamp => a0.max(a1.unwrap()).min(a2.unwrap() as i32),
        MathFunction::CountOneBits => a0.count_ones() as i32,
        MathFunction::CountLeadingZeros => a0.leading_zeros() as i32,
        MathFunction::CountTrailingZeros => a0.trailing_zeros() as i32,
        MathFunction::ReverseBits => a0.reverse_bits(),
        MathFunction::FirstLeadingBit => {
            if a0 == 0 || a0 == -1 {
                -1
            } else {
                let v = if a0 < 0 { !a0 } else { a0 };
                (31 - v.leading_zeros()) as i32
            }
        }
        MathFunction::FirstTrailingBit => {
            if a0 == 0 {
                -1
            } else {
                a0.trailing_zeros() as i32
            }
        }
        MathFunction::ExtractBits => eval_extract_bits_i32(a0, raw1_u32.unwrap(), a2.unwrap()),
        MathFunction::InsertBits => eval_insert_bits_i32(a0, a1.unwrap(), a2.unwrap(), a3.unwrap()),
        _ => panic!("unsupported i32 MathFunction {fun:?}"),
    }
}

fn eval_math_scalar_f32(fun: MathFunction, a0: f32, a1: Option<f32>, a2: Option<f32>) -> f32 {
    match fun {
        MathFunction::Abs => a0.abs(),
        MathFunction::Min => a0.min(a1.unwrap()),
        MathFunction::Max => a0.max(a1.unwrap()),
        MathFunction::Clamp => a0.max(a1.unwrap()).min(a2.unwrap()),
        MathFunction::Floor => a0.floor(),
        MathFunction::Ceil => a0.ceil(),
        MathFunction::Trunc => a0.trunc(),
        MathFunction::Round => a0.round_ties_even(),
        MathFunction::Fract => a0 - a0.floor(),
        MathFunction::Saturate => a0.max(0.0).min(1.0),
        MathFunction::Sqrt => a0.sqrt(),
        MathFunction::InverseSqrt => 1.0_f32 / a0.sqrt(),
        MathFunction::Fma => a0.mul_add(a1.unwrap(), a2.unwrap()),
        MathFunction::Mix => {
            let b = a1.unwrap();
            let t = a2.unwrap();
            a0 * (1.0 - t) + b * t
        }
        _ => panic!("unsupported f32 MathFunction {fun:?}"),
    }
}

fn eval_math(
    fun: MathFunction,
    v0: Value,
    v1: Option<Value>,
    v2: Option<Value>,
    v3: Option<Value>,
) -> Value {
    match fun {
        MathFunction::Dot => match (v0, v1.unwrap()) {
            (Value::VecF32(a), Value::VecF32(b)) => {
                let mut acc = 0.0_f32;
                for (x, y) in a.into_iter().zip(b) {
                    acc += x * y;
                }
                Value::F32(acc)
            }
            (Value::VecU32(a), Value::VecU32(b)) => {
                let mut acc = 0u32;
                for (x, y) in a.into_iter().zip(b) {
                    acc = acc.wrapping_add(x.wrapping_mul(y));
                }
                Value::U32(acc)
            }
            (Value::VecI32(a), Value::VecI32(b)) => {
                let mut acc = 0i32;
                for (x, y) in a.into_iter().zip(b) {
                    acc = acc.wrapping_add(x.wrapping_mul(y));
                }
                Value::I32(acc)
            }
            (a, b) => panic!("unsupported Dot({a:?}, {b:?})"),
        },
        MathFunction::Cross => match (v0, v1.unwrap()) {
            (Value::VecF32(a), Value::VecF32(b)) => Value::VecF32(vec![
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]),
            (a, b) => panic!("unsupported Cross({a:?}, {b:?})"),
        },
        _ => match v0 {
            Value::U32(a0) => Value::U32(eval_math_scalar_u32(
                fun,
                a0,
                v1.as_ref().map(Value::as_u32),
                v2.as_ref().map(Value::as_u32),
                v3.as_ref().map(Value::as_u32),
            )),
            Value::I32(a0) => {
                let a1_i = match (&fun, &v1) {
                    (MathFunction::ExtractBits, _) => None,
                    (_, Some(v)) => Some(v.as_i32()),
                    _ => None,
                };
                let raw1_u = match (&fun, &v1) {
                    (MathFunction::ExtractBits, Some(v)) => Some(v.as_u32()),
                    _ => None,
                };
                let a2_u = match (&fun, &v2) {
                    (MathFunction::Clamp, Some(v)) => Some(v.as_i32() as u32),
                    (_, Some(v)) => Some(v.as_u32()),
                    _ => None,
                };
                Value::I32(eval_math_scalar_i32(
                    fun,
                    a0,
                    a1_i,
                    a2_u,
                    v3.as_ref().map(Value::as_u32),
                    raw1_u,
                ))
            }
            Value::F32(a0) => Value::F32(eval_math_scalar_f32(
                fun,
                a0,
                v1.as_ref().map(Value::as_f32),
                v2.as_ref().map(Value::as_f32),
            )),
            Value::VecU32(a0) => {
                let n = a0.len();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let s1 = v1.as_ref().map(|v| match v {
                        Value::VecU32(xs) => xs[i],
                        Value::U32(x) => *x,
                        other => panic!("unexpected vec u32 math arg1 {other:?}"),
                    });
                    let s2 = v2.as_ref().map(|v| match v {
                        Value::VecU32(xs) => xs[i],
                        Value::U32(x) => *x,
                        other => panic!("unexpected vec u32 math arg2 {other:?}"),
                    });
                    let s3 = v3.as_ref().map(Value::as_u32);
                    out.push(eval_math_scalar_u32(fun, a0[i], s1, s2, s3));
                }
                Value::VecU32(out)
            }
            Value::VecI32(a0) => {
                let n = a0.len();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let (a1_i, raw1_u) = match (&fun, &v1) {
                        (MathFunction::ExtractBits, Some(v)) => (None, Some(v.as_u32())),
                        (_, Some(Value::VecI32(xs))) => (Some(xs[i]), None),
                        (_, Some(Value::I32(x))) => (Some(*x), None),
                        (_, None) => (None, None),
                        _ => panic!("unexpected vec i32 math arg1 {v1:?}"),
                    };
                    let a2_u = match (&fun, &v2) {
                        (MathFunction::Clamp, Some(Value::VecI32(xs))) => Some(xs[i] as u32),
                        (_, Some(Value::U32(x))) => Some(*x),
                        (_, None) => None,
                        _ => panic!("unexpected vec i32 math arg2 {v2:?}"),
                    };
                    let s3 = v3.as_ref().map(Value::as_u32);
                    out.push(eval_math_scalar_i32(fun, a0[i], a1_i, a2_u, s3, raw1_u));
                }
                Value::VecI32(out)
            }
            Value::VecF32(a0) => {
                let n = a0.len();
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let s1 = v1.as_ref().map(|v| match v {
                        Value::VecF32(xs) => xs[i],
                        Value::F32(x) => *x,
                        other => panic!("unexpected vec f32 math arg1 {other:?}"),
                    });
                    let s2 = v2.as_ref().map(|v| match v {
                        Value::VecF32(xs) => xs[i],
                        Value::F32(x) => *x,
                        other => panic!("unexpected vec f32 math arg2 {other:?}"),
                    });
                    out.push(eval_math_scalar_f32(fun, a0[i], s1, s2));
                }
                Value::VecF32(out)
            }
            other => panic!("unsupported MathFunction {fun:?} on {other:?}"),
        },
    }
}

fn evaluate_module(module: &Module, inputs: &EvalInputs) -> EvalOutputs {
    let mut interp = IrInterpreter::new(module, inputs);
    interp.run_entry_point(inputs)
}

// ============================================================================
// 4. Edge-Case Input Grid
// ============================================================================

fn build_input_grid(seed: u64) -> Vec<EvalInputs> {
    let mut rng = SplitMix64::new(seed ^ 0xD1B5_4A32_D192_ED03);

    // Scenario 0: extreme boundary values (0, -0.0, NaN, +/-Inf, i32::MIN, u32::MAX, shift edges)
    let s0 = EvalInputs {
        gid: [0, 1, 2],
        in_u: [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            16,
            31,
            32,
            33,
            0x7FFF_FFFF,
            0x8000_0000,
            0x7F80_0000,
            0x7FC0_0000,
            u32::MAX,
        ],
        in_i: [
            0,
            1,
            -1,
            2,
            -2,
            7,
            -7,
            16,
            -16,
            31,
            -31,
            32,
            i32::MAX,
            i32::MIN,
            i32::MIN + 1,
            -1234567,
        ],
        in_f: [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.5,
            -2.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),           // smallest positive subnormal
            f32::from_bits(0x8000_0001), // smallest negative subnormal
            3.3e38,
            -2147483648.0,
            4294967040.0,
        ],
        in_vf: [
            [0.0, -0.0, 1.0, -1.0],
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5],
            [-0.5, 2.25, -3.75, 42.0],
            [f32::from_bits(1), f32::from_bits(0x8000_0001), 1e38, -1e38],
            [4294967040.0, 4294967296.0, -2147483648.0, 2147483520.0],
            [-0.0, -0.0, -0.0, -0.0],
            [f32::NAN, f32::NAN, 1.0, 2.0],
            [1.5, 2.5, 3.5, 4.5],
            [-1.5, -2.5, -3.5, -4.5],
            [0.0, 0.0, 0.0, 0.0],
            [1e-20, -1e-20, 1e20, -1e20],
            [0.25, 0.75, 1.25, 1.75],
            [-0.25, -0.75, -1.25, -1.75],
            [100.0, 0.0, -100.0, f32::NAN],
            [3.0, 4.0, 5.0, 6.0],
            [-3.0, 4.0, -5.0, 6.0],
        ],
        ubuf: [
            [0, 1, 2, 3],
            [u32::MAX, 0x8000_0000, 0x7FFF_FFFF, 31],
            [32, 33, 64, 128],
            [0x3F80_0000, 0xBF80_0000, 0x8000_0000, 0x7F80_0000],
            [0x7FC0_0000, 1, 0xDEAD_BEEF, 0xCAFE_BABE],
            [4, 8, 16, 256],
            [7, 13, 29, 97],
            [0, 0, 0, 0],
        ],
        init_out_u: [0x1111_1111; OUT_LEN],
        init_out_i: [-7; OUT_LEN],
        init_out_f: [-0.0; OUT_LEN],
        init_scratch_u: [1, 2, 3, 4, 5, 6, 7, 8],
    };

    // Scenario 1: reversed / sign-flipped extremes
    let mut s1 = s0.clone();
    s1.gid = [3, 5, 7];
    s1.in_u.reverse();
    s1.in_i.reverse();
    s1.in_f.reverse();
    s1.in_vf.reverse();
    s1.init_out_u = [0; OUT_LEN];
    s1.init_out_i = [i32::MIN; OUT_LEN];
    s1.init_out_f = [0.0; OUT_LEN];

    // Scenario 2: pseudo-random mixed edge & normal values
    let mut s2 = s0.clone();
    s2.gid = [rng.next_u32() & 15, rng.next_u32() & 15, rng.next_u32() & 15];
    for i in 0..IN_LEN {
        s2.in_u[i] = rng.next_u32();
        s2.in_i[i] = rng.next_u32() as i32;
        s2.in_f[i] = match rng.gen_range(8) {
            0 => -0.0,
            1 => f32::NAN,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            4 => f32::from_bits(rng.next_u32() & 0x007F_FFFF), // subnormal
            _ => ((rng.next_u32() as i32) % 1000) as f32 * 0.125,
        };
        for k in 0..4 {
            s2.in_vf[i][k] = ((rng.next_u32() as i32) % 200) as f32 * 0.25;
        }
    }
    for row in &mut s2.ubuf {
        for cell in row.iter_mut() {
            *cell = rng.next_u32();
        }
    }

    vec![s0, s1, s2]
}

// ============================================================================
// 5. Random Valid Naga IR Module Generator
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValTy {
    U32,
    I32,
    F32,
    Bool,
    Vec2U32,
    Vec3F32,
    Vec4U32,
    Vec4I32,
    Vec4F32,
    Vec4Bool,
}

#[derive(Debug, Clone, Default)]
struct ScopePool {
    u32s: Vec<Handle<Expression>>,
    i32s: Vec<Handle<Expression>>,
    f32s: Vec<Handle<Expression>>,
    bools: Vec<Handle<Expression>>,
    v2u: Vec<Handle<Expression>>,
    v3f: Vec<Handle<Expression>>,
    v4u: Vec<Handle<Expression>>,
    v4i: Vec<Handle<Expression>>,
    v4f: Vec<Handle<Expression>>,
    v4b: Vec<Handle<Expression>>,
}

impl ScopePool {
    fn push(&mut self, ty: ValTy, h: Handle<Expression>) {
        match ty {
            ValTy::U32 => self.u32s.push(h),
            ValTy::I32 => self.i32s.push(h),
            ValTy::F32 => self.f32s.push(h),
            ValTy::Bool => self.bools.push(h),
            ValTy::Vec2U32 => self.v2u.push(h),
            ValTy::Vec3F32 => self.v3f.push(h),
            ValTy::Vec4U32 => self.v4u.push(h),
            ValTy::Vec4I32 => self.v4i.push(h),
            ValTy::Vec4F32 => self.v4f.push(h),
            ValTy::Vec4Bool => self.v4b.push(h),
        }
    }
}

#[allow(dead_code)]
struct ModuleTypes {
    u32_ty: Handle<Type>,
    i32_ty: Handle<Type>,
    f32_ty: Handle<Type>,
    bool_ty: Handle<Type>,
    vec2_u32_ty: Handle<Type>,
    vec3_u32_ty: Handle<Type>,
    vec3_f32_ty: Handle<Type>,
    vec4_u32_ty: Handle<Type>,
    vec4_i32_ty: Handle<Type>,
    vec4_f32_ty: Handle<Type>,
    vec4_bool_ty: Handle<Type>,
    arr4_u32_ty: Handle<Type>,
    ptr_fn_u32_ty: Handle<Type>,
}

struct ModuleHandles {
    types: ModuleTypes,
    g_in_u: Handle<GlobalVariable>,
    g_in_i: Handle<GlobalVariable>,
    g_in_f: Handle<GlobalVariable>,
    g_in_vf: Handle<GlobalVariable>,
    g_ubuf: Handle<GlobalVariable>,
    g_out_u: Handle<GlobalVariable>,
    g_out_i: Handle<GlobalVariable>,
    g_out_f: Handle<GlobalVariable>,
    g_scratch_u: Handle<GlobalVariable>,
    fn_side_effect: Handle<Function>,
    fn_mutate_local: Handle<Function>,
    const_u32_42: Handle<Constant>,
}

fn build_scaffold_module() -> (Module, ModuleHandles) {
    let mut module = Module::default();
    let add_ty = |m: &mut Module, inner: TypeInner| {
        m.types.insert(Type { name: None, inner }, Span::UNDEFINED)
    };

    let u32_ty = add_ty(&mut module, TypeInner::Scalar(Scalar::U32));
    let i32_ty = add_ty(&mut module, TypeInner::Scalar(Scalar::I32));
    let f32_ty = add_ty(&mut module, TypeInner::Scalar(Scalar::F32));
    let bool_ty = add_ty(&mut module, TypeInner::Scalar(Scalar::BOOL));
    let vec2_u32_ty = add_ty(
        &mut module,
        TypeInner::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::U32,
        },
    );
    let vec3_u32_ty = add_ty(
        &mut module,
        TypeInner::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::U32,
        },
    );
    let vec3_f32_ty = add_ty(
        &mut module,
        TypeInner::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::F32,
        },
    );
    let vec4_u32_ty = add_ty(
        &mut module,
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::U32,
        },
    );
    let vec4_i32_ty = add_ty(
        &mut module,
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::I32,
        },
    );
    let vec4_f32_ty = add_ty(
        &mut module,
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::F32,
        },
    );
    let vec4_bool_ty = add_ty(
        &mut module,
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::BOOL,
        },
    );
    let arr4_u32_ty = add_ty(
        &mut module,
        TypeInner::Array {
            base: u32_ty,
            size: ArraySize::Constant(NonZeroU32::new(4).unwrap()),
            stride: 4,
        },
    );
    let ptr_fn_u32_ty = add_ty(
        &mut module,
        TypeInner::Pointer {
            base: u32_ty,
            space: AddressSpace::Function,
        },
    );

    let arr_dyn_u = add_ty(
        &mut module,
        TypeInner::Array {
            base: u32_ty,
            size: ArraySize::Dynamic,
            stride: 4,
        },
    );
    let arr_dyn_i = add_ty(
        &mut module,
        TypeInner::Array {
            base: i32_ty,
            size: ArraySize::Dynamic,
            stride: 4,
        },
    );
    let arr_dyn_f = add_ty(
        &mut module,
        TypeInner::Array {
            base: f32_ty,
            size: ArraySize::Dynamic,
            stride: 4,
        },
    );
    let arr_dyn_vf = add_ty(
        &mut module,
        TypeInner::Array {
            base: vec4_f32_ty,
            size: ArraySize::Dynamic,
            stride: 16,
        },
    );
    let arr_ubuf = add_ty(
        &mut module,
        TypeInner::Array {
            base: vec4_u32_ty,
            size: ArraySize::Constant(NonZeroU32::new(UBUF_LEN as u32).unwrap()),
            stride: 16,
        },
    );

    let add_global = |m: &mut Module, name: &str, space: AddressSpace, binding: u32, ty: Handle<Type>| {
        m.global_variables.append(
            GlobalVariable {
                name: Some(name.to_string()),
                space,
                binding: Some(ResourceBinding { group: 0, binding }),
                ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        )
    };

    let ro = AddressSpace::Storage {
        access: StorageAccess::LOAD,
    };
    let rw = AddressSpace::Storage {
        access: StorageAccess::LOAD | StorageAccess::STORE,
    };

    let g_in_u = add_global(&mut module, "in_u", ro, 0, arr_dyn_u);
    let g_in_i = add_global(&mut module, "in_i", ro, 1, arr_dyn_i);
    let g_in_f = add_global(&mut module, "in_f", ro, 2, arr_dyn_f);
    let g_in_vf = add_global(&mut module, "in_vf", ro, 3, arr_dyn_vf);
    let g_ubuf = add_global(&mut module, "ubuf", AddressSpace::Uniform, 4, arr_ubuf);
    let g_out_u = add_global(&mut module, "out_u", rw, 5, arr_dyn_u);
    let g_out_i = add_global(&mut module, "out_i", rw, 6, arr_dyn_i);
    let g_out_f = add_global(&mut module, "out_f", rw, 7, arr_dyn_f);
    let g_scratch_u = add_global(&mut module, "scratch_u", rw, 8, arr_dyn_u);

    let const_expr = module
        .global_expressions
        .append(Expression::Literal(Literal::U32(42)), Span::UNDEFINED);
    let const_u32_42 = module.constants.append(
        Constant {
            name: Some("C42".to_string()),
            ty: u32_ty,
            init: const_expr,
        },
        Span::UNDEFINED,
    );

    // Helper 1: side-effecting function mutating `scratch_u[idx & 7u]` and returning updated value.
    let fn_side_effect = {
        let mut f = Function {
            name: Some("helper_side_effect".to_string()),
            arguments: vec![
                FunctionArgument {
                    name: Some("idx".to_string()),
                    ty: u32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("val".to_string()),
                    ty: u32_ty,
                    binding: None,
                },
            ],
            result: Some(FunctionResult {
                ty: u32_ty,
                binding: None,
            }),
            ..Default::default()
        };
        let a_idx = f.expressions.append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let a_val = f.expressions.append(Expression::FunctionArgument(1), Span::UNDEFINED);
        let g_scr = f.expressions.append(Expression::GlobalVariable(g_scratch_u), Span::UNDEFINED);
        let lit7 = f.expressions.append(Expression::Literal(Literal::U32(7)), Span::UNDEFINED);
        let lit1 = f.expressions.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let masked = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::And,
                left: a_idx,
                right: lit7,
            },
            Span::UNDEFINED,
        );
        let ptr = f.expressions.append(
            Expression::Access {
                base: g_scr,
                index: masked,
            },
            Span::UNDEFINED,
        );
        let old = f.expressions.append(Expression::Load { pointer: ptr }, Span::UNDEFINED);
        let sum = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Add,
                left: old,
                right: a_val,
            },
            Span::UNDEFINED,
        );
        let next = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: sum,
                right: lit1,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Emit(Range::new_from_bounds(masked, next)),
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Store {
                pointer: ptr,
                value: next,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Return { value: Some(next) },
            Span::UNDEFINED,
        );
        module.functions.append(f, Span::UNDEFINED)
    };

    // Helper 2: mutates an escaped local `ptr<function, u32>` and returns previous value.
    let fn_mutate_local = {
        let mut f = Function {
            name: Some("helper_mutate_local".to_string()),
            arguments: vec![
                FunctionArgument {
                    name: Some("p".to_string()),
                    ty: ptr_fn_u32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("delta".to_string()),
                    ty: u32_ty,
                    binding: None,
                },
            ],
            result: Some(FunctionResult {
                ty: u32_ty,
                binding: None,
            }),
            ..Default::default()
        };
        let a_ptr = f.expressions.append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let a_delta = f.expressions.append(Expression::FunctionArgument(1), Span::UNDEFINED);
        let old = f.expressions.append(Expression::Load { pointer: a_ptr }, Span::UNDEFINED);
        let updated = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Add,
                left: old,
                right: a_delta,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Emit(Range::new_from_bounds(old, updated)),
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Store {
                pointer: a_ptr,
                value: updated,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Return { value: Some(old) },
            Span::UNDEFINED,
        );
        module.functions.append(f, Span::UNDEFINED)
    };

    let handles = ModuleHandles {
        types: ModuleTypes {
            u32_ty,
            i32_ty,
            f32_ty,
            bool_ty,
            vec2_u32_ty,
            vec3_u32_ty,
            vec3_f32_ty,
            vec4_u32_ty,
            vec4_i32_ty,
            vec4_f32_ty,
            vec4_bool_ty,
            arr4_u32_ty,
            ptr_fn_u32_ty,
        },
        g_in_u,
        g_in_i,
        g_in_f,
        g_in_vf,
        g_ubuf,
        g_out_u,
        g_out_i,
        g_out_f,
        g_scratch_u,
        fn_side_effect,
        fn_mutate_local,
        const_u32_42,
    };
    (module, handles)
}

#[allow(dead_code)]
struct IrFuzzBuilder {
    rng: SplitMix64,
    module: Module,
    mh: ModuleHandles,
    func: Function,
    // Pre-emitted global handles
    e_in_u: Handle<Expression>,
    e_in_i: Handle<Expression>,
    e_in_f: Handle<Expression>,
    e_in_vf: Handle<Expression>,
    e_ubuf: Handle<Expression>,
    e_out_u: Handle<Expression>,
    e_out_i: Handle<Expression>,
    e_out_f: Handle<Expression>,
    e_scratch_u: Handle<Expression>,
    e_gid: Handle<Expression>,
    // Pre-emitted local handles
    e_loc_u0: Handle<Expression>, // initialized with Literal::U32
    e_loc_u1: Handle<Expression>, // uninitialized
    e_loc_u_dead: Handle<Expression>, // dead local (never read)
    e_loc_u_esc: Handle<Expression>, // escaped local passed to helper_mutate_local
    e_loc_i0: Handle<Expression>,
    e_loc_f0: Handle<Expression>,
    e_loc_v4u: Handle<Expression>,
    e_loc_arr4: Handle<Expression>,
    e_loc_loop_i: Handle<Expression>,
}

const EDGE_U32S: &[u32] = &[
    0,
    1,
    2,
    3,
    4,
    7,
    8,
    16,
    31,
    32,
    33,
    64,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFE,
    u32::MAX,
    0x3F80_0000,
    0x7F80_0000,
    0x7FC0_0000,
];

const EDGE_I32S: &[i32] = &[
    0,
    1,
    -1,
    2,
    -2,
    4,
    -4,
    7,
    -7,
    8,
    16,
    31,
    32,
    i32::MAX,
    i32::MIN,
    i32::MIN + 1,
];

// WGSL-representable finite f32 edge literals (safe for WGSL emission & parsing in original IR).
const EDGE_WGSL_F32S: &[f32] = &[
    0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    -2.0,
    3.75,
    -9.9,
    16.0,
    -16.0,
    1e20,
    -1e20,
    3.3e38,
    -3.3e38,
    4294967040.0,
    -2147483648.0,
    2147483520.0,
];

impl IrFuzzBuilder {
    fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let (module, mh) = build_scaffold_module();
        let mut func = Function {
            name: Some("main".to_string()),
            arguments: vec![FunctionArgument {
                name: Some("gid".to_string()),
                ty: mh.types.vec3_u32_ty,
                binding: Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)),
            }],
            ..Default::default()
        };

        let e_in_u = func.expressions.append(Expression::GlobalVariable(mh.g_in_u), Span::UNDEFINED);
        let e_in_i = func.expressions.append(Expression::GlobalVariable(mh.g_in_i), Span::UNDEFINED);
        let e_in_f = func.expressions.append(Expression::GlobalVariable(mh.g_in_f), Span::UNDEFINED);
        let e_in_vf = func.expressions.append(Expression::GlobalVariable(mh.g_in_vf), Span::UNDEFINED);
        let e_ubuf = func.expressions.append(Expression::GlobalVariable(mh.g_ubuf), Span::UNDEFINED);
        let e_out_u = func.expressions.append(Expression::GlobalVariable(mh.g_out_u), Span::UNDEFINED);
        let e_out_i = func.expressions.append(Expression::GlobalVariable(mh.g_out_i), Span::UNDEFINED);
        let e_out_f = func.expressions.append(Expression::GlobalVariable(mh.g_out_f), Span::UNDEFINED);
        let e_scratch_u = func.expressions.append(Expression::GlobalVariable(mh.g_scratch_u), Span::UNDEFINED);
        let e_gid = func.expressions.append(Expression::FunctionArgument(0), Span::UNDEFINED);

        let init_u0 = func.expressions.append(
            Expression::Literal(Literal::U32(*rng.choose(EDGE_U32S))),
            Span::UNDEFINED,
        );
        let init_v4u = func.expressions.append(
            Expression::ZeroValue(mh.types.vec4_u32_ty),
            Span::UNDEFINED,
        );

        let mk_local = |f: &mut Function, name: &str, ty: Handle<Type>, init: Option<Handle<Expression>>| {
            let lh = f.local_variables.append(
                LocalVariable {
                    name: Some(name.to_string()),
                    ty,
                    init,
                },
                Span::UNDEFINED,
            );
            f.expressions.append(Expression::LocalVariable(lh), Span::UNDEFINED)
        };

        let e_loc_u0 = mk_local(&mut func, "loc_u0", mh.types.u32_ty, Some(init_u0));
        let e_loc_u1 = mk_local(&mut func, "loc_u1", mh.types.u32_ty, None);
        let e_loc_u_dead = mk_local(&mut func, "loc_u_dead", mh.types.u32_ty, Some(init_u0));
        let e_loc_u_esc = mk_local(&mut func, "loc_u_esc", mh.types.u32_ty, Some(init_u0));
        let e_loc_i0 = mk_local(&mut func, "loc_i0", mh.types.i32_ty, None);
        let e_loc_f0 = mk_local(&mut func, "loc_f0", mh.types.f32_ty, None);
        let e_loc_v4u = mk_local(&mut func, "loc_v4u", mh.types.vec4_u32_ty, Some(init_v4u));
        let e_loc_arr4 = mk_local(&mut func, "loc_arr4", mh.types.arr4_u32_ty, None);
        let e_loc_loop_i = mk_local(&mut func, "loc_loop_i", mh.types.u32_ty, None);

        Self {
            rng,
            module,
            mh,
            func,
            e_in_u,
            e_in_i,
            e_in_f,
            e_in_vf,
            e_ubuf,
            e_out_u,
            e_out_i,
            e_out_f,
            e_scratch_u,
            e_gid,
            e_loc_u0,
            e_loc_u1,
            e_loc_u_dead,
            e_loc_u_esc,
            e_loc_i0,
            e_loc_f0,
            e_loc_v4u,
            e_loc_arr4,
            e_loc_loop_i,
        }
    }

    fn lit(&mut self, lit: Literal) -> Handle<Expression> {
        self.func
            .expressions
            .append(Expression::Literal(lit), Span::UNDEFINED)
    }

    fn emit(&mut self, block: &mut Block, expr: Expression) -> Handle<Expression> {
        let h = self.func.expressions.append(expr, Span::UNDEFINED);
        block.push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
        h
    }

    fn rand_u32_lit(&mut self) -> Handle<Expression> {
        let v = if self.rng.gen_bool(4, 5) {
            *self.rng.choose(EDGE_U32S)
        } else {
            self.rng.next_u32()
        };
        self.lit(Literal::U32(v))
    }

    fn rand_i32_lit(&mut self) -> Handle<Expression> {
        let v = if self.rng.gen_bool(4, 5) {
            *self.rng.choose(EDGE_I32S)
        } else {
            self.rng.next_u32() as i32
        };
        self.lit(Literal::I32(v))
    }

    fn rand_f32_lit(&mut self) -> Handle<Expression> {
        let v = *self.rng.choose(EDGE_WGSL_F32S);
        self.lit(Literal::F32(v))
    }

    fn rand_bool_lit(&mut self) -> Handle<Expression> {
        let b = self.rng.gen_bool(1, 2);
        self.lit(Literal::Bool(b))
    }

    fn pick_u32(&mut self, pool: &ScopePool) -> Handle<Expression> {
        if !pool.u32s.is_empty() && self.rng.gen_bool(3, 4) {
            *self.rng.choose(&pool.u32s)
        } else {
            self.rand_u32_lit()
        }
    }

    fn pick_i32(&mut self, pool: &ScopePool) -> Handle<Expression> {
        if !pool.i32s.is_empty() && self.rng.gen_bool(3, 4) {
            *self.rng.choose(&pool.i32s)
        } else {
            self.rand_i32_lit()
        }
    }

    fn pick_f32(&mut self, pool: &ScopePool) -> Handle<Expression> {
        if !pool.f32s.is_empty() && self.rng.gen_bool(3, 4) {
            *self.rng.choose(&pool.f32s)
        } else {
            self.rand_f32_lit()
        }
    }

    fn pick_bool(&mut self, pool: &ScopePool) -> Handle<Expression> {
        if !pool.bools.is_empty() && self.rng.gen_bool(3, 4) {
            *self.rng.choose(&pool.bools)
        } else {
            self.rand_bool_lit()
        }
    }

    /// Pick a guaranteed runtime (non-constant) expression of a given scalar type to prevent
    /// accidental WGSL const-eval errors in the *original* generated shader (e.g., `1u / 0u` or
    /// `1u << 32u` as two bare literals).
    fn pick_runtime_u32(&mut self, pool: &ScopePool) -> Handle<Expression> {
        // pool.u32s[0..5] are always gid.x + 4 storage loads (guaranteed runtime, never Constant)
        let idx = self.rng.gen_range(pool.u32s.len().min(5));
        pool.u32s[idx]
    }

    fn pick_runtime_i32(&mut self, pool: &ScopePool) -> Handle<Expression> {
        let idx = self.rng.gen_range(pool.i32s.len().min(6));
        pool.i32s[idx]
    }

    fn pick_runtime_f32(&mut self, pool: &ScopePool) -> Handle<Expression> {
        let idx = self.rng.gen_range(pool.f32s.len().min(6));
        pool.f32s[idx]
    }

    fn seed_initial_pool(&mut self, block: &mut Block) -> ScopePool {
        let mut pool = ScopePool::default();

        // Load runtime inputs from gid, in_u, in_i, in_f, in_vf, ubuf
        let gid_x = self.emit(
            block,
            Expression::AccessIndex {
                base: self.e_gid,
                index: 0,
            },
        );
        pool.push(ValTy::U32, gid_x);

        for k in 0..4u32 {
            let idx = (self.rng.gen_range(IN_LEN)) as u32;
            let pu = self.emit(block, Expression::AccessIndex { base: self.e_in_u, index: idx });
            let lu = self.emit(block, Expression::Load { pointer: pu });
            pool.push(ValTy::U32, lu);

            let pi = self.emit(block, Expression::AccessIndex { base: self.e_in_i, index: idx });
            let li = self.emit(block, Expression::Load { pointer: pi });
            pool.push(ValTy::I32, li);

            let pf = self.emit(block, Expression::AccessIndex { base: self.e_in_f, index: idx });
            let lf = self.emit(block, Expression::Load { pointer: pf });
            pool.push(ValTy::F32, lf);

            if k < 2 {
                let pvf = self.emit(
                    block,
                    Expression::AccessIndex {
                        base: self.e_in_vf,
                        index: idx,
                    },
                );
                let lvf = self.emit(block, Expression::Load { pointer: pvf });
                pool.push(ValTy::Vec4F32, lvf);

                let v3f = self.emit(
                    block,
                    Expression::Swizzle {
                        size: VectorSize::Tri,
                        vector: lvf,
                        pattern: [
                            SwizzleComponent::X,
                            SwizzleComponent::Y,
                            SwizzleComponent::Z,
                            SwizzleComponent::W,
                        ],
                    },
                );
                pool.push(ValTy::Vec3F32, v3f);

                let pubuf = self.emit(
                    block,
                    Expression::AccessIndex {
                        base: self.e_ubuf,
                        index: (k + (idx & 3)) % (UBUF_LEN as u32),
                    },
                );
                let lubuf = self.emit(block, Expression::Load { pointer: pubuf });
                pool.push(ValTy::Vec4U32, lubuf);

                let v4i = self.emit(
                    block,
                    Expression::As {
                        expr: lubuf,
                        kind: ScalarKind::Sint,
                        convert: None,
                    },
                );
                pool.push(ValTy::Vec4I32, v4i);
            }
        }

        // Seed vec2<u32>, scalar bool, vec4<bool>, Constant
        let c42 = self.func.expressions.append(
            Expression::Constant(self.mh.const_u32_42),
            Span::UNDEFINED,
        );
        pool.push(ValTy::U32, c42);

        let a = pool.u32s[0];
        let b = pool.u32s[1];
        let v2u = self.emit(
            block,
            Expression::Compose {
                ty: self.mh.types.vec2_u32_ty,
                components: vec![a, b],
            },
        );
        pool.push(ValTy::Vec2U32, v2u);

        let zero_u = self.lit(Literal::U32(0));
        let b0 = self.emit(
            block,
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: a,
                right: zero_u,
            },
        );
        pool.push(ValTy::Bool, b0);

        let zv4u = self.func.expressions.append(
            Expression::ZeroValue(self.mh.types.vec4_u32_ty),
            Span::UNDEFINED,
        );
        let v4b = self.emit(
            block,
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: pool.v4u[0],
                right: zv4u,
            },
        );
        pool.push(ValTy::Vec4Bool, v4b);

        // Initialize non-init locals with runtime values
        block.push(
            Statement::Store {
                pointer: self.e_loc_u1,
                value: pool.u32s[1],
            },
            Span::UNDEFINED,
        );
        block.push(
            Statement::Store {
                pointer: self.e_loc_i0,
                value: pool.i32s[0],
            },
            Span::UNDEFINED,
        );
        block.push(
            Statement::Store {
                pointer: self.e_loc_f0,
                value: pool.f32s[0],
            },
            Span::UNDEFINED,
        );
        let arr_init = self.emit(
            block,
            Expression::Compose {
                ty: self.mh.types.arr4_u32_ty,
                components: vec![pool.u32s[0], pool.u32s[1], pool.u32s[2], pool.u32s[3]],
            },
        );
        block.push(
            Statement::Store {
                pointer: self.e_loc_arr4,
                value: arr_init,
            },
            Span::UNDEFINED,
        );

        pool
    }

    fn gen_expr(&mut self, block: &mut Block, pool: &mut ScopePool) {
        let kind = self.rng.gen_range(24);
        match kind {
            // 0..=2: u32 binary ops (including identities, pow2 strength reduce, nested shifts, const fold)
            0..=2 => {
                let ops = [
                    BinaryOperator::Add,
                    BinaryOperator::Subtract,
                    BinaryOperator::Multiply,
                    BinaryOperator::Divide,
                    BinaryOperator::Modulo,
                    BinaryOperator::And,
                    BinaryOperator::InclusiveOr,
                    BinaryOperator::ExclusiveOr,
                    BinaryOperator::ShiftLeft,
                    BinaryOperator::ShiftRight,
                ];
                let op = *self.rng.choose(&ops);
                let (l, r) = match op {
                    BinaryOperator::Divide | BinaryOperator::Modulo => {
                        let l = self.pick_runtime_u32(pool);
                        let r = if self.rng.gen_bool(1, 2) {
                            let pows = [1u32, 2, 4, 8, 16, 32, 64, 256, 3, 5, 7];
                            let v = *self.rng.choose(&pows);
                            self.lit(Literal::U32(v))
                        } else {
                            self.pick_runtime_u32(pool)
                        };
                        (l, r)
                    }
                    BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => {
                        let l = self.pick_runtime_u32(pool);
                        let r = if self.rng.gen_bool(2, 3) {
                            let sh = *self.rng.choose(&[0u32, 1, 2, 3, 7, 15, 16, 31]);
                            self.lit(Literal::U32(sh))
                        } else {
                            self.pick_runtime_u32(pool)
                        };
                        (l, r)
                    }
                    _ => {
                        let l = self.pick_u32(pool);
                        let r = if self.rng.gen_bool(1, 5) {
                            l // trigger x - x, x ^ x, x & x, x | x
                        } else {
                            self.pick_u32(pool)
                        };
                        (l, r)
                    }
                };
                let h = self.emit(block, Expression::Binary { op, left: l, right: r });
                pool.push(ValTy::U32, h);
            }
            // 3..=4: i32 binary ops (including signed div/mod/shift/pow2 negative guards)
            3..=4 => {
                let ops = [
                    BinaryOperator::Add,
                    BinaryOperator::Subtract,
                    BinaryOperator::Multiply,
                    BinaryOperator::Divide,
                    BinaryOperator::Modulo,
                    BinaryOperator::And,
                    BinaryOperator::InclusiveOr,
                    BinaryOperator::ExclusiveOr,
                ];
                let op = *self.rng.choose(&ops);
                let (l, r) = match op {
                    BinaryOperator::Divide | BinaryOperator::Modulo => {
                        let l = self.pick_runtime_i32(pool);
                        let r = if self.rng.gen_bool(1, 2) {
                            let c = *self.rng.choose(&[1i32, 2, -2, 4, -4, 8, 3, -3]);
                            self.lit(Literal::I32(c))
                        } else {
                            self.pick_runtime_i32(pool)
                        };
                        (l, r)
                    }
                    _ => {
                        let l = self.pick_i32(pool);
                        let r = if self.rng.gen_bool(1, 5) {
                            l
                        } else {
                            self.pick_i32(pool)
                        };
                        (l, r)
                    }
                };
                let h = self.emit(block, Expression::Binary { op, left: l, right: r });
                pool.push(ValTy::I32, h);
            }
            // 5: i32 shift by u32
            5 => {
                let op = if self.rng.gen_bool(1, 2) {
                    BinaryOperator::ShiftLeft
                } else {
                    BinaryOperator::ShiftRight
                };
                let l = self.pick_runtime_i32(pool);
                let r = if self.rng.gen_bool(2, 3) {
                    let sh = *self.rng.choose(&[0u32, 1, 2, 7, 16, 31]);
                    self.lit(Literal::U32(sh))
                } else {
                    self.pick_runtime_u32(pool)
                };
                let h = self.emit(block, Expression::Binary { op, left: l, right: r });
                pool.push(ValTy::I32, h);
            }
            // 6..=7: f32 binary ops (always at least one runtime operand to keep original WGSL const-eval clean)
            6..=7 => {
                let ops = [
                    BinaryOperator::Add,
                    BinaryOperator::Subtract,
                    BinaryOperator::Multiply,
                    BinaryOperator::Divide,
                    BinaryOperator::Modulo,
                ];
                let op = *self.rng.choose(&ops);
                let l = self.pick_runtime_f32(pool);
                let r = if self.rng.gen_bool(1, 5) {
                    l // test float x - x (must NEVER fold!)
                } else if self.rng.gen_bool(1, 2) {
                    self.pick_f32(pool)
                } else {
                    let v = *self.rng.choose(&[0.0, 1.0, -1.0, 2.0, 0.5]);
                    self.lit(Literal::F32(v))
                };
                let h = self.emit(block, Expression::Binary { op, left: l, right: r });
                pool.push(ValTy::F32, h);
            }
            // 8: comparisons (u32, i32, f32, bool) + Unary LogicalNot (tests !(a < b) on int vs float!)
            8 => {
                let cmps = [
                    BinaryOperator::Equal,
                    BinaryOperator::NotEqual,
                    BinaryOperator::Less,
                    BinaryOperator::LessEqual,
                    BinaryOperator::Greater,
                    BinaryOperator::GreaterEqual,
                ];
                let op = *self.rng.choose(&cmps);
                let c = match self.rng.gen_range(3) {
                    0 => {
                        let l = self.pick_u32(pool);
                        let r = self.pick_u32(pool);
                        self.emit(block, Expression::Binary { op, left: l, right: r })
                    }
                    1 => {
                        let l = self.pick_i32(pool);
                        let r = self.pick_i32(pool);
                        self.emit(block, Expression::Binary { op, left: l, right: r })
                    }
                    _ => {
                        let l = self.pick_runtime_f32(pool);
                        let r = self.pick_f32(pool);
                        self.emit(block, Expression::Binary { op, left: l, right: r })
                    }
                };
                pool.push(ValTy::Bool, c);
                if self.rng.gen_bool(1, 2) {
                    let not_c = self.emit(
                        block,
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: c,
                        },
                    );
                    pool.push(ValTy::Bool, not_c);
                }
            }
            // 9: Unary ops (!!b, ~~x, --i, -f)
            9 => match self.rng.gen_range(4) {
                0 => {
                    let b = self.pick_bool(pool);
                    let h = self.emit(
                        block,
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: b,
                        },
                    );
                    pool.push(ValTy::Bool, h);
                }
                1 => {
                    let x = self.pick_u32(pool);
                    let h = self.emit(
                        block,
                        Expression::Unary {
                            op: UnaryOperator::BitwiseNot,
                            expr: x,
                        },
                    );
                    pool.push(ValTy::U32, h);
                }
                2 => {
                    let x = self.pick_i32(pool);
                    let op = if self.rng.gen_bool(1, 2) {
                        UnaryOperator::Negate
                    } else {
                        UnaryOperator::BitwiseNot
                    };
                    let h = self.emit(block, Expression::Unary { op, expr: x });
                    pool.push(ValTy::I32, h);
                }
                _ => {
                    let x = self.pick_f32(pool);
                    let h = self.emit(
                        block,
                        Expression::Unary {
                            op: UnaryOperator::Negate,
                            expr: x,
                        },
                    );
                    pool.push(ValTy::F32, h);
                }
            },
            // 10..=11: As casts & bitcasts (including double-bitcast cancellation & vector casts)
            10..=11 => match self.rng.gen_range(6) {
                0 => {
                    // u32 -> i32 or f32 (bitcast or convert)
                    let x = self.pick_runtime_u32(pool);
                    if self.rng.gen_bool(1, 2) {
                        let bc = self.emit(
                            block,
                            Expression::As {
                                expr: x,
                                kind: ScalarKind::Float,
                                convert: None,
                            },
                        );
                        pool.push(ValTy::F32, bc);
                        if self.rng.gen_bool(1, 2) {
                            let rt = self.emit(
                                block,
                                Expression::As {
                                    expr: bc,
                                    kind: ScalarKind::Uint,
                                    convert: None,
                                },
                            );
                            pool.push(ValTy::U32, rt);
                        }
                    } else {
                        let kind = *self.rng.choose(&[
                            ScalarKind::Uint,
                            ScalarKind::Sint,
                            ScalarKind::Float,
                            ScalarKind::Bool,
                        ]);
                        let w = if kind == ScalarKind::Bool {
                            Scalar::BOOL.width
                        } else {
                            4
                        };
                        let h = self.emit(
                            block,
                            Expression::As {
                                expr: x,
                                kind,
                                convert: Some(w),
                            },
                        );
                        match kind {
                            ScalarKind::Uint => pool.push(ValTy::U32, h),
                            ScalarKind::Sint => pool.push(ValTy::I32, h),
                            ScalarKind::Float => pool.push(ValTy::F32, h),
                            ScalarKind::Bool => pool.push(ValTy::Bool, h),
                            _ => unreachable!(),
                        }
                    }
                }
                1 => {
                    // f32 -> u32/i32 (bitcast or convert; use runtime f32 for convert to stay WGSL-valid)
                    let x = self.pick_runtime_f32(pool);
                    let is_bitcast = self.rng.gen_bool(1, 2);
                    let to_uint = self.rng.gen_bool(1, 2);
                    let kind = if to_uint {
                        ScalarKind::Uint
                    } else {
                        ScalarKind::Sint
                    };
                    let h = self.emit(
                        block,
                        Expression::As {
                            expr: x,
                            kind,
                            convert: if is_bitcast { None } else { Some(4) },
                        },
                    );
                    if to_uint {
                        pool.push(ValTy::U32, h);
                    } else {
                        pool.push(ValTy::I32, h);
                    }
                }
                2 => {
                    // i32 -> u32/f32/i32 (also exercises literal As folding!)
                    let x = self.pick_i32(pool);
                    let kind = *self.rng.choose(&[
                        ScalarKind::Uint,
                        ScalarKind::Sint,
                        ScalarKind::Float,
                    ]);
                    let h = self.emit(
                        block,
                        Expression::As {
                            expr: x,
                            kind,
                            convert: Some(4),
                        },
                    );
                    match kind {
                        ScalarKind::Uint => pool.push(ValTy::U32, h),
                        ScalarKind::Sint => pool.push(ValTy::I32, h),
                        ScalarKind::Float => pool.push(ValTy::F32, h),
                        _ => unreachable!(),
                    }
                }
                3 => {
                    // bool -> u32/i32/f32
                    let b = self.pick_bool(pool);
                    let kind = *self.rng.choose(&[
                        ScalarKind::Uint,
                        ScalarKind::Sint,
                        ScalarKind::Float,
                    ]);
                    let h = self.emit(
                        block,
                        Expression::As {
                            expr: b,
                            kind,
                            convert: Some(4),
                        },
                    );
                    match kind {
                        ScalarKind::Uint => pool.push(ValTy::U32, h),
                        ScalarKind::Sint => pool.push(ValTy::I32, h),
                        ScalarKind::Float => pool.push(ValTy::F32, h),
                        _ => unreachable!(),
                    }
                }
                4 => {
                    // vec4 bitcast round-trip
                    let vf = *self.rng.choose(&pool.v4f);
                    let vu = self.emit(
                        block,
                        Expression::As {
                            expr: vf,
                            kind: ScalarKind::Uint,
                            convert: None,
                        },
                    );
                    pool.push(ValTy::Vec4U32, vu);
                    if self.rng.gen_bool(1, 2) {
                        let back = self.emit(
                            block,
                            Expression::As {
                                expr: vu,
                                kind: ScalarKind::Float,
                                convert: None,
                            },
                        );
                        pool.push(ValTy::Vec4F32, back);
                    }
                }
                _ => {
                    // Constant Splat numeric conversion
                    let lit = self.rand_i32_lit();
                    let sp = self.emit(
                        block,
                        Expression::Splat {
                            size: VectorSize::Quad,
                            value: lit,
                        },
                    );
                    let conv = self.emit(
                        block,
                        Expression::As {
                            expr: sp,
                            kind: ScalarKind::Float,
                            convert: Some(4),
                        },
                    );
                    pool.push(ValTy::Vec4F32, conv);
                }
            },
            // 12..=14: Integer Math functions (u32 & i32, scalar & vec4)
            12..=14 => match self.rng.gen_range(5) {
                0 => {
                    let funs = [
                        MathFunction::Abs,
                        MathFunction::CountOneBits,
                        MathFunction::CountLeadingZeros,
                        MathFunction::CountTrailingZeros,
                        MathFunction::ReverseBits,
                        MathFunction::FirstLeadingBit,
                        MathFunction::FirstTrailingBit,
                    ];
                    let fun = *self.rng.choose(&funs);
                    if self.rng.gen_bool(1, 2) {
                        let x = self.pick_u32(pool);
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun,
                                arg: x,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        pool.push(ValTy::U32, h);
                    } else {
                        let x = self.pick_i32(pool);
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun,
                                arg: x,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        pool.push(ValTy::I32, h);
                    }
                }
                1 => {
                    let fun = if self.rng.gen_bool(1, 2) {
                        MathFunction::Min
                    } else {
                        MathFunction::Max
                    };
                    if self.rng.gen_bool(1, 2) {
                        let a = self.pick_u32(pool);
                        let b = if self.rng.gen_bool(1, 4) {
                            a
                        } else {
                            self.pick_u32(pool)
                        };
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun,
                                arg: a,
                                arg1: Some(b),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        pool.push(ValTy::U32, h);
                    } else {
                        let a = self.pick_i32(pool);
                        let b = if self.rng.gen_bool(1, 4) {
                            a
                        } else {
                            self.pick_i32(pool)
                        };
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun,
                                arg: a,
                                arg1: Some(b),
                                arg2: None,
                                arg3: None,
                            },
                        );
                        pool.push(ValTy::I32, h);
                    }
                }
                2 => {
                    // Clamp u32/i32 (ensure valid lo <= hi when both are literals)
                    if self.rng.gen_bool(1, 2) {
                        let x = self.pick_u32(pool);
                        let (lo_v, hi_v) = if self.rng.gen_bool(1, 3) {
                            let c = *self.rng.choose(&[0u32, 7, 42, u32::MAX]);
                            (c, c) // trigger clamp(x, c, c) -> c
                        } else {
                            let a = *self.rng.choose(&[0u32, 1, 5, 10, 100]);
                            let b = *self.rng.choose(&[10u32, 50, 200, u32::MAX]);
                            (a.min(b), a.max(b))
                        };
                        let lo = self.lit(Literal::U32(lo_v));
                        let hi = self.lit(Literal::U32(hi_v));
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun: MathFunction::Clamp,
                                arg: x,
                                arg1: Some(lo),
                                arg2: Some(hi),
                                arg3: None,
                            },
                        );
                        pool.push(ValTy::U32, h);
                    } else {
                        let x = self.pick_i32(pool);
                        let a = *self.rng.choose(&[i32::MIN, -100, -5, 0, 5]);
                        let b = *self.rng.choose(&[-5, 0, 5, 100, i32::MAX]);
                        let lo = self.lit(Literal::I32(a.min(b)));
                        let hi = self.lit(Literal::I32(a.max(b)));
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun: MathFunction::Clamp,
                                arg: x,
                                arg1: Some(lo),
                                arg2: Some(hi),
                                arg3: None,
                            },
                        );
                        pool.push(ValTy::I32, h);
                    }
                }
                3 => {
                    // ExtractBits / InsertBits with valid offset + count <= 32
                    let offset = self.rng.gen_range(33) as u32;
                    let count = self.rng.gen_range((33 - offset) as usize) as u32;
                    let off_h = self.lit(Literal::U32(offset));
                    let cnt_h = self.lit(Literal::U32(count));
                    if self.rng.gen_bool(1, 2) {
                        if self.rng.gen_bool(1, 2) {
                            let e = self.pick_u32(pool);
                            let h = self.emit(
                                block,
                                Expression::Math {
                                    fun: MathFunction::ExtractBits,
                                    arg: e,
                                    arg1: Some(off_h),
                                    arg2: Some(cnt_h),
                                    arg3: None,
                                },
                            );
                            pool.push(ValTy::U32, h);
                        } else {
                            let e = self.pick_i32(pool);
                            let h = self.emit(
                                block,
                                Expression::Math {
                                    fun: MathFunction::ExtractBits,
                                    arg: e,
                                    arg1: Some(off_h),
                                    arg2: Some(cnt_h),
                                    arg3: None,
                                },
                            );
                            pool.push(ValTy::I32, h);
                        }
                    } else if self.rng.gen_bool(1, 2) {
                        let e = self.pick_u32(pool);
                        let nb = self.pick_u32(pool);
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun: MathFunction::InsertBits,
                                arg: e,
                                arg1: Some(nb),
                                arg2: Some(off_h),
                                arg3: Some(cnt_h),
                            },
                        );
                        pool.push(ValTy::U32, h);
                    } else {
                        let e = self.pick_i32(pool);
                        let nb = self.pick_i32(pool);
                        let h = self.emit(
                            block,
                            Expression::Math {
                                fun: MathFunction::InsertBits,
                                arg: e,
                                arg1: Some(nb),
                                arg2: Some(off_h),
                                arg3: Some(cnt_h),
                            },
                        );
                        pool.push(ValTy::I32, h);
                    }
                }
                _ => {
                    // Vector integer Dot
                    let a = *self.rng.choose(&pool.v4u);
                    let b = *self.rng.choose(&pool.v4u);
                    let h = self.emit(
                        block,
                        Expression::Math {
                            fun: MathFunction::Dot,
                            arg: a,
                            arg1: Some(b),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    pool.push(ValTy::U32, h);
                }
            },
            // 15..=17: Float Math functions (unary, binary, ternary, Dot, Cross, idempotent chains)
            15..=17 => match self.rng.gen_range(6) {
                0 => {
                    let funs = [
                        MathFunction::Abs,
                        MathFunction::Floor,
                        MathFunction::Ceil,
                        MathFunction::Trunc,
                        MathFunction::Round,
                        MathFunction::Fract,
                        MathFunction::Saturate,
                    ];
                    let fun = *self.rng.choose(&funs);
                    let x = self.pick_f32(pool);
                    let h = self.emit(
                        block,
                        Expression::Math {
                            fun,
                            arg: x,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    pool.push(ValTy::F32, h);
                    // Optionally nest idempotently (`abs(abs(x))`, `floor(floor(x))`, etc.)
                    if self.rng.gen_bool(1, 3) {
                        let h2 = self.emit(
                            block,
                            Expression::Math {
                                fun,
                                arg: h,
                                arg1: None,
                                arg2: None,
                                arg3: None,
                            },
                        );
                        pool.push(ValTy::F32, h2);
                    }
                }
                1 => {
                    // Sqrt / InverseSqrt on runtime f32 (domain >= 0 at const-eval, runtime safe!)
                    let fun = if self.rng.gen_bool(1, 2) {
                        MathFunction::Sqrt
                    } else {
                        MathFunction::InverseSqrt
                    };
                    let x = self.pick_runtime_f32(pool);
                    let h = self.emit(
                        block,
                        Expression::Math {
                            fun,
                            arg: x,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        },
                    );
                    pool.push(ValTy::F32, h);
                }
                2 => {
                    let fun = if self.rng.gen_bool(1, 2) {
                        MathFunction::Min
                    } else {
                        MathFunction::Max
                    };
                    let a = self.pick_f32(pool);
                    let b = if self.rng.gen_bool(1, 4) {
                        a // float min(x, x) must NOT fold on NaN!
                    } else {
                        self.pick_f32(pool)
                    };
                    let h = self.emit(
                        block,
                        Expression::Math {
                            fun,
                            arg: a,
                            arg1: Some(b),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    pool.push(ValTy::F32, h);
                }
                3 => {
                    // Clamp / Fma / Mix on f32 (use runtime arg so const-eval stays valid)
                    match self.rng.gen_range(3) {
                        0 => {
                            let x = self.pick_runtime_f32(pool);
                            let lo = self.lit(Literal::F32(-2.0));
                            let hi = self.lit(Literal::F32(3.5));
                            let h = self.emit(
                                block,
                                Expression::Math {
                                    fun: MathFunction::Clamp,
                                    arg: x,
                                    arg1: Some(lo),
                                    arg2: Some(hi),
                                    arg3: None,
                                },
                            );
                            pool.push(ValTy::F32, h);
                        }
                        1 => {
                            let a = self.pick_runtime_f32(pool);
                            let b = if self.rng.gen_bool(1, 3) {
                                self.lit(Literal::F32(0.0)) // fma(a, 0.0, c) negative guard!
                            } else {
                                self.pick_f32(pool)
                            };
                            let c = self.pick_runtime_f32(pool);
                            let h = self.emit(
                                block,
                                Expression::Math {
                                    fun: MathFunction::Fma,
                                    arg: a,
                                    arg1: Some(b),
                                    arg2: Some(c),
                                    arg3: None,
                                },
                            );
                            pool.push(ValTy::F32, h);
                        }
                        _ => {
                            let a = self.pick_runtime_f32(pool);
                            let b = if self.rng.gen_bool(1, 3) {
                                a // mix(a, a, t) negative guard!
                            } else {
                                self.pick_runtime_f32(pool)
                            };
                            let t = self.pick_runtime_f32(pool);
                            let h = self.emit(
                                block,
                                Expression::Math {
                                    fun: MathFunction::Mix,
                                    arg: a,
                                    arg1: Some(b),
                                    arg2: Some(t),
                                    arg3: None,
                                },
                            );
                            pool.push(ValTy::F32, h);
                        }
                    }
                }
                4 => {
                    let a = *self.rng.choose(&pool.v4f);
                    let b = *self.rng.choose(&pool.v4f);
                    let h = self.emit(
                        block,
                        Expression::Math {
                            fun: MathFunction::Dot,
                            arg: a,
                            arg1: Some(b),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    pool.push(ValTy::F32, h);
                }
                _ => {
                    let a = *self.rng.choose(&pool.v3f);
                    let b = *self.rng.choose(&pool.v3f);
                    let h = self.emit(
                        block,
                        Expression::Math {
                            fun: MathFunction::Cross,
                            arg: a,
                            arg1: Some(b),
                            arg2: None,
                            arg3: None,
                        },
                    );
                    pool.push(ValTy::Vec3F32, h);
                }
            },
            // 18: Select (scalar & vector, constant cond, !cond, identical arms)
            18 => match self.rng.gen_range(3) {
                0 => {
                    let c = self.pick_bool(pool);
                    let a = self.pick_u32(pool);
                    let r = if self.rng.gen_bool(1, 4) {
                        a
                    } else {
                        self.pick_u32(pool)
                    };
                    let h = self.emit(
                        block,
                        Expression::Select {
                            condition: c,
                            accept: a,
                            reject: r,
                        },
                    );
                    pool.push(ValTy::U32, h);
                }
                1 => {
                    let c = self.pick_bool(pool);
                    let a = self.pick_f32(pool);
                    let r = if self.rng.gen_bool(1, 4) {
                        a
                    } else {
                        self.pick_f32(pool)
                    };
                    let h = self.emit(
                        block,
                        Expression::Select {
                            condition: c,
                            accept: a,
                            reject: r,
                        },
                    );
                    pool.push(ValTy::F32, h);
                }
                _ => {
                    let c = if self.rng.gen_bool(1, 3) {
                        let b = self.rand_bool_lit();
                        self.emit(
                            block,
                            Expression::Splat {
                                size: VectorSize::Quad,
                                value: b,
                            },
                        )
                    } else {
                        *self.rng.choose(&pool.v4b)
                    };
                    let a = *self.rng.choose(&pool.v4u);
                    let r = *self.rng.choose(&pool.v4u);
                    let h = self.emit(
                        block,
                        Expression::Select {
                            condition: c,
                            accept: a,
                            reject: r,
                        },
                    );
                    pool.push(ValTy::Vec4U32, h);
                }
            },
            // 19..=20: Splat, Swizzle, Compose (1-to-1 & packed vec4(vec2, vec2)), AccessIndex
            19..=20 => match self.rng.gen_range(5) {
                0 => {
                    let v = self.pick_u32(pool);
                    let sp = self.emit(
                        block,
                        Expression::Splat {
                            size: VectorSize::Quad,
                            value: v,
                        },
                    );
                    pool.push(ValTy::Vec4U32, sp);
                    let idx = self.rng.gen_range(4) as u32;
                    let ex = self.emit(block, Expression::AccessIndex { base: sp, index: idx });
                    pool.push(ValTy::U32, ex);
                }
                1 => {
                    // 1-to-1 Compose + AccessIndex
                    let c0 = self.pick_u32(pool);
                    let c1 = self.pick_u32(pool);
                    let c2 = self.pick_u32(pool);
                    let c3 = self.pick_u32(pool);
                    let cmp = self.emit(
                        block,
                        Expression::Compose {
                            ty: self.mh.types.vec4_u32_ty,
                            components: vec![c0, c1, c2, c3],
                        },
                    );
                    pool.push(ValTy::Vec4U32, cmp);
                    let idx = self.rng.gen_range(4) as u32;
                    let ex = self.emit(block, Expression::AccessIndex { base: cmp, index: idx });
                    pool.push(ValTy::U32, ex);
                }
                2 => {
                    // Flattened sub-vector Compose `vec4(vec2, vec2)` + AccessIndex (tests 1-to-1 guard!)
                    let a = *self.rng.choose(&pool.v2u);
                    let b = *self.rng.choose(&pool.v2u);
                    let cmp = self.emit(
                        block,
                        Expression::Compose {
                            ty: self.mh.types.vec4_u32_ty,
                            components: vec![a, b],
                        },
                    );
                    pool.push(ValTy::Vec4U32, cmp);
                    let idx = self.rng.gen_range(4) as u32;
                    let ex = self.emit(block, Expression::AccessIndex { base: cmp, index: idx });
                    pool.push(ValTy::U32, ex);
                }
                3 => {
                    // Swizzle (identity or permuted) + AccessIndex
                    let src = *self.rng.choose(&pool.v4u);
                    let comps = [
                        SwizzleComponent::X,
                        SwizzleComponent::Y,
                        SwizzleComponent::Z,
                        SwizzleComponent::W,
                    ];
                    let pattern = if self.rng.gen_bool(1, 3) {
                        comps // identity .xyzw
                    } else {
                        [
                            *self.rng.choose(&comps),
                            *self.rng.choose(&comps),
                            *self.rng.choose(&comps),
                            *self.rng.choose(&comps),
                        ]
                    };
                    let sw = self.emit(
                        block,
                        Expression::Swizzle {
                            size: VectorSize::Quad,
                            vector: src,
                            pattern,
                        },
                    );
                    pool.push(ValTy::Vec4U32, sw);
                    let idx = self.rng.gen_range(4) as u32;
                    let ex = self.emit(block, Expression::AccessIndex { base: sw, index: idx });
                    pool.push(ValTy::U32, ex);
                }
                _ => {
                    // Vector u32 power-of-two strength reduction / arithmetic
                    let v = *self.rng.choose(&pool.v4u);
                    let k = *self.rng.choose(&[2u32, 4, 8, 16]);
                    let k_lit = self.lit(Literal::U32(k));
                    let sp = self.emit(
                        block,
                        Expression::Splat {
                            size: VectorSize::Quad,
                            value: k_lit,
                        },
                    );
                    let op = *self.rng.choose(&[
                        BinaryOperator::Multiply,
                        BinaryOperator::Divide,
                        BinaryOperator::Modulo,
                        BinaryOperator::Add,
                        BinaryOperator::ExclusiveOr,
                    ]);
                    let h = self.emit(
                        block,
                        Expression::Binary {
                            op,
                            left: v,
                            right: sp,
                        },
                    );
                    pool.push(ValTy::Vec4U32, h);
                }
            },
            // 21: Relational (`All`, `Any`)
            21 => {
                let vb = *self.rng.choose(&pool.v4b);
                let fun = if self.rng.gen_bool(1, 2) {
                    RelationalFunction::All
                } else {
                    RelationalFunction::Any
                };
                let h = self.emit(block, Expression::Relational { fun, argument: vb });
                pool.push(ValTy::Bool, h);
            }
            // 22: Deliberate CSE duplicates (commuted pure ops & duplicate read-only global loads!)
            22 => match self.rng.gen_range(3) {
                0 => {
                    let a = self.pick_runtime_u32(pool);
                    let b = self.pick_runtime_u32(pool);
                    let op = *self.rng.choose(&[
                        BinaryOperator::Add,
                        BinaryOperator::Multiply,
                        BinaryOperator::And,
                        BinaryOperator::InclusiveOr,
                        BinaryOperator::ExclusiveOr,
                    ]);
                    let h1 = self.emit(block, Expression::Binary { op, left: a, right: b });
                    let h2 = self.emit(block, Expression::Binary { op, left: b, right: a });
                    let sum = self.emit(
                        block,
                        Expression::Binary {
                            op: BinaryOperator::Add,
                            left: h1,
                            right: h2,
                        },
                    );
                    pool.push(ValTy::U32, sum);
                }
                1 => {
                    // Duplicate read-only Storage(LOAD) load (same dynamic index)
                    let idx_raw = self.pick_runtime_u32(pool);
                    let mask = self.lit(Literal::U32((IN_LEN - 1) as u32));
                    let idx = self.emit(
                        block,
                        Expression::Binary {
                            op: BinaryOperator::And,
                            left: idx_raw,
                            right: mask,
                        },
                    );
                    let p1 = self.emit(block, Expression::Access { base: self.e_in_u, index: idx });
                    let l1 = self.emit(block, Expression::Load { pointer: p1 });
                    let p2 = self.emit(block, Expression::Access { base: self.e_in_u, index: idx });
                    let l2 = self.emit(block, Expression::Load { pointer: p2 });
                    let h = self.emit(
                        block,
                        Expression::Binary {
                            op: BinaryOperator::Add,
                            left: l1,
                            right: l2,
                        },
                    );
                    pool.push(ValTy::U32, h);
                }
                _ => {
                    // Duplicate Uniform load
                    let k = self.rng.gen_range(UBUF_LEN) as u32;
                    let p1 = self.emit(block, Expression::AccessIndex { base: self.e_ubuf, index: k });
                    let l1 = self.emit(block, Expression::Load { pointer: p1 });
                    let p2 = self.emit(block, Expression::AccessIndex { base: self.e_ubuf, index: k });
                    let l2 = self.emit(block, Expression::Load { pointer: p2 });
                    let h = self.emit(
                        block,
                        Expression::Binary {
                            op: BinaryOperator::ExclusiveOr,
                            left: l1,
                            right: l2,
                        },
                    );
                    pool.push(ValTy::Vec4U32, h);
                }
            },
            // 23: Local loads (including forwarding, partial writes, escaped local, array local)
            _ => match self.rng.gen_range(5) {
                0 => {
                    let h = self.emit(block, Expression::Load { pointer: self.e_loc_u0 });
                    pool.push(ValTy::U32, h);
                }
                1 => {
                    let h = self.emit(block, Expression::Load { pointer: self.e_loc_u1 });
                    pool.push(ValTy::U32, h);
                }
                2 => {
                    let h = self.emit(block, Expression::Load { pointer: self.e_loc_u_esc });
                    pool.push(ValTy::U32, h);
                }
                3 => {
                    let h = self.emit(block, Expression::Load { pointer: self.e_loc_v4u });
                    pool.push(ValTy::Vec4U32, h);
                }
                _ => {
                    let idx = self.rng.gen_range(4) as u32;
                    let p = self.emit(
                        block,
                        Expression::AccessIndex {
                            base: self.e_loc_arr4,
                            index: idx,
                        },
                    );
                    let h = self.emit(block, Expression::Load { pointer: p });
                    pool.push(ValTy::U32, h);
                }
            },
        }
    }

    fn gen_statements(&mut self, block: &mut Block, pool: &mut ScopePool, count: usize, depth: usize) {
        for _ in 0..count {
            // Generate 1..3 expressions before each statement
            let n_expr = 1 + self.rng.gen_range(3);
            for _ in 0..n_expr {
                self.gen_expr(block, pool);
            }

            let max_kind = if depth >= 2 { 6 } else { 11 };
            match self.rng.gen_range(max_kind) {
                // 0: Store to live local (u0, u1, i0, f0, v4u) + optional immediate reload (forwarding!)
                0 => match self.rng.gen_range(5) {
                    0 => {
                        let v = self.pick_u32(pool);
                        block.push(
                            Statement::Store {
                                pointer: self.e_loc_u0,
                                value: v,
                            },
                            Span::UNDEFINED,
                        );
                        if self.rng.gen_bool(2, 3) {
                            let ld = self.emit(block, Expression::Load { pointer: self.e_loc_u0 });
                            pool.push(ValTy::U32, ld);
                        }
                    }
                    1 => {
                        let v = self.pick_u32(pool);
                        block.push(
                            Statement::Store {
                                pointer: self.e_loc_u1,
                                value: v,
                            },
                            Span::UNDEFINED,
                        );
                    }
                    2 => {
                        let v = self.pick_i32(pool);
                        block.push(
                            Statement::Store {
                                pointer: self.e_loc_i0,
                                value: v,
                            },
                            Span::UNDEFINED,
                        );
                        let ld = self.emit(block, Expression::Load { pointer: self.e_loc_i0 });
                        pool.push(ValTy::I32, ld);
                    }
                    3 => {
                        let v = self.pick_f32(pool);
                        block.push(
                            Statement::Store {
                                pointer: self.e_loc_f0,
                                value: v,
                            },
                            Span::UNDEFINED,
                        );
                        let ld = self.emit(block, Expression::Load { pointer: self.e_loc_f0 });
                        pool.push(ValTy::F32, ld);
                    }
                    _ => {
                        // Partial vector lane store into loc_v4u (must invalidate whole-local forwarding!)
                        let lane = self.rng.gen_range(4) as u32;
                        let lp = self.emit(
                            block,
                            Expression::AccessIndex {
                                base: self.e_loc_v4u,
                                index: lane,
                            },
                        );
                        let v = self.pick_u32(pool);
                        block.push(
                            Statement::Store {
                                pointer: lp,
                                value: v,
                            },
                            Span::UNDEFINED,
                        );
                    }
                },
                // 1: Store to dead local (tests dead local pruning!)
                1 => {
                    let v = self.pick_u32(pool);
                    block.push(
                        Statement::Store {
                            pointer: self.e_loc_u_dead,
                            value: v,
                        },
                        Span::UNDEFINED,
                    );
                }
                // 2: Call side-effecting helper (`helper_side_effect`)
                2 => {
                    let idx = self.pick_u32(pool);
                    let val = self.pick_u32(pool);
                    let res = self.func.expressions.append(
                        Expression::CallResult(self.mh.fn_side_effect),
                        Span::UNDEFINED,
                    );
                    block.push(
                        Statement::Call {
                            function: self.mh.fn_side_effect,
                            arguments: vec![idx, val],
                            result: Some(res),
                        },
                        Span::UNDEFINED,
                    );
                    if self.rng.gen_bool(2, 3) {
                        pool.push(ValTy::U32, res);
                    }
                }
                // 3: Call pointer-mutating helper on escaped local (`helper_mutate_local`)
                3 => {
                    let delta = self.pick_u32(pool);
                    let res = self.func.expressions.append(
                        Expression::CallResult(self.mh.fn_mutate_local),
                        Span::UNDEFINED,
                    );
                    block.push(
                        Statement::Call {
                            function: self.mh.fn_mutate_local,
                            arguments: vec![self.e_loc_u_esc, delta],
                            result: Some(res),
                        },
                        Span::UNDEFINED,
                    );
                    pool.push(ValTy::U32, res);
                }
                // 4: Mutable read-write storage store + reload (must NOT be CSE'd across stores!)
                4 => {
                    let slot = self.rng.gen_range(OUT_LEN) as u32;
                    let p1 = self.emit(
                        block,
                        Expression::AccessIndex {
                            base: self.e_out_u,
                            index: slot,
                        },
                    );
                    let before = self.emit(block, Expression::Load { pointer: p1 });
                    let v = self.pick_u32(pool);
                    let mixed = self.emit(
                        block,
                        Expression::Binary {
                            op: BinaryOperator::ExclusiveOr,
                            left: before,
                            right: v,
                        },
                    );
                    block.push(
                        Statement::Store {
                            pointer: p1,
                            value: mixed,
                        },
                        Span::UNDEFINED,
                    );
                    let p2 = self.emit(
                        block,
                        Expression::AccessIndex {
                            base: self.e_out_u,
                            index: slot,
                        },
                    );
                    let after = self.emit(block, Expression::Load { pointer: p2 });
                    pool.push(ValTy::U32, after);
                }
                // 5: Store to out_i / out_f
                5 => {
                    let slot = self.rng.gen_range(OUT_LEN) as u32;
                    if self.rng.gen_bool(1, 2) {
                        let p = self.emit(
                            block,
                            Expression::AccessIndex {
                                base: self.e_out_i,
                                index: slot,
                            },
                        );
                        let v = self.pick_i32(pool);
                        block.push(
                            Statement::Store {
                                pointer: p,
                                value: v,
                            },
                            Span::UNDEFINED,
                        );
                    } else {
                        let p = self.emit(
                            block,
                            Expression::AccessIndex {
                                base: self.e_out_f,
                                index: slot,
                            },
                        );
                        let v = self.pick_f32(pool);
                        block.push(
                            Statement::Store {
                                pointer: p,
                                value: v,
                            },
                            Span::UNDEFINED,
                        );
                    }
                }
                // 6..=7: Statement::If (constant bool, dynamic bool, or empty pure If)
                6..=7 => {
                    let cond = if self.rng.gen_bool(1, 3) {
                        self.rand_bool_lit()
                    } else {
                        self.pick_bool(pool)
                    };
                    let mut accept = Block::new();
                    let mut reject = Block::new();
                    if self.rng.gen_bool(4, 5) {
                        let mut acc_pool = pool.clone();
                        self.gen_statements(&mut accept, &mut acc_pool, 2, depth + 1);
                        let mut rej_pool = pool.clone();
                        self.gen_statements(&mut reject, &mut rej_pool, 2, depth + 1);
                    }
                    block.push(
                        Statement::If {
                            condition: cond,
                            accept,
                            reject,
                        },
                        Span::UNDEFINED,
                    );
                }
                // 8: Nested Statement::Block
                8 => {
                    let mut inner = Block::new();
                    let mut inner_pool = pool.clone();
                    self.gen_statements(&mut inner, &mut inner_pool, 2, depth + 1);
                    block.push(Statement::Block(inner), Span::UNDEFINED);
                }
                // 9: Bounded Statement::Loop with continuing, break_if, optional early break/continue
                9 => {
                    let zero = self.lit(Literal::U32(0));
                    block.push(
                        Statement::Store {
                            pointer: self.e_loc_loop_i,
                            value: zero,
                        },
                        Span::UNDEFINED,
                    );
                    let mut body = Block::new();
                    let mut body_pool = pool.clone();
                    let li_body = self.emit(
                        &mut body,
                        Expression::Load {
                            pointer: self.e_loc_loop_i,
                        },
                    );
                    body_pool.push(ValTy::U32, li_body);
                    self.gen_statements(&mut body, &mut body_pool, 2, depth + 1);

                    // Optional conditional continue with unreachable dead tail!
                    if self.rng.gen_bool(1, 2) {
                        let one_u = self.lit(Literal::U32(1));
                        let cond_eq = self.emit(
                            &mut body,
                            Expression::Binary {
                                op: BinaryOperator::Equal,
                                left: li_body,
                                right: one_u,
                            },
                        );
                        let mut cont_blk = Block::new();
                        cont_blk.push(Statement::Continue, Span::UNDEFINED);
                        // Unreachable store after Continue (exercises unreachable tail trimming!)
                        let dead_val = self.lit(Literal::U32(0xDEAD_0001));
                        cont_blk.push(
                            Statement::Store {
                                pointer: self.e_loc_u0,
                                value: dead_val,
                            },
                            Span::UNDEFINED,
                        );
                        body.push(
                            Statement::If {
                                condition: cond_eq,
                                accept: cont_blk,
                                reject: Block::new(),
                            },
                            Span::UNDEFINED,
                        );
                    }

                    let mut continuing = Block::new();
                    let cur_i = self.emit(
                        &mut continuing,
                        Expression::Load {
                            pointer: self.e_loc_loop_i,
                        },
                    );
                    let one = self.lit(Literal::U32(1));
                    let next_i = self.emit(
                        &mut continuing,
                        Expression::Binary {
                            op: BinaryOperator::Add,
                            left: cur_i,
                            right: one,
                        },
                    );
                    continuing.push(
                        Statement::Store {
                            pointer: self.e_loc_loop_i,
                            value: next_i,
                        },
                        Span::UNDEFINED,
                    );
                    let limit = self.lit(Literal::U32(3));
                    let done = self.emit(
                        &mut continuing,
                        Expression::Binary {
                            op: BinaryOperator::GreaterEqual,
                            left: next_i,
                            right: limit,
                        },
                    );
                    block.push(
                        Statement::Loop {
                            body,
                            continuing,
                            break_if: Some(done),
                        },
                        Span::UNDEFINED,
                    );
                }
                // 10: Statement::Switch
                _ => {
                    let sel_raw = self.pick_runtime_u32(pool);
                    let mask3 = self.lit(Literal::U32(3));
                    let sel = self.emit(
                        block,
                        Expression::Binary {
                            op: BinaryOperator::And,
                            left: sel_raw,
                            right: mask3,
                        },
                    );
                    let mut c0 = Block::new();
                    let mut p0 = pool.clone();
                    self.gen_statements(&mut c0, &mut p0, 1, depth + 1);
                    let mut c1 = Block::new();
                    let mut p1 = pool.clone();
                    self.gen_statements(&mut c1, &mut p1, 1, depth + 1);
                    let mut cd = Block::new();
                    let mut pd = pool.clone();
                    self.gen_statements(&mut cd, &mut pd, 1, depth + 1);
                    block.push(
                        Statement::Switch {
                            selector: sel,
                            cases: vec![
                                SwitchCase {
                                    value: SwitchValue::U32(0),
                                    body: c0,
                                    fall_through: false,
                                },
                                SwitchCase {
                                    value: SwitchValue::U32(1),
                                    body: c1,
                                    fall_through: false,
                                },
                                SwitchCase {
                                    value: SwitchValue::Default,
                                    body: cd,
                                    fall_through: false,
                                },
                            ],
                        },
                        Span::UNDEFINED,
                    );
                }
            }
        }
    }

    fn finish(mut self, stmt_count: usize) -> Module {
        let mut body = Block::new();
        let mut pool = self.seed_initial_pool(&mut body);
        self.gen_statements(&mut body, &mut pool, stmt_count, 0);

        // Flush final local and recent pool values into out_u, out_i, out_f so all live values are
        // observable at bit level!
        let lu0 = self.emit(&mut body, Expression::Load { pointer: self.e_loc_u0 });
        let lu1 = self.emit(&mut body, Expression::Load { pointer: self.e_loc_u1 });
        let luesc = self.emit(&mut body, Expression::Load { pointer: self.e_loc_u_esc });
        let li0 = self.emit(&mut body, Expression::Load { pointer: self.e_loc_i0 });
        let lf0 = self.emit(&mut body, Expression::Load { pointer: self.e_loc_f0 });
        let lv4u = self.emit(&mut body, Expression::Load { pointer: self.e_loc_v4u });

        let mut final_u = vec![lu0, lu1, luesc];
        for lane in 0..4u32 {
            let ex = self.emit(
                &mut body,
                Expression::AccessIndex {
                    base: lv4u,
                    index: lane,
                },
            );
            final_u.push(ex);
        }
        // Take the most recently produced u32 values from pool too
        for &h in pool.u32s.iter().rev() {
            if final_u.len() >= OUT_LEN {
                break;
            }
            final_u.push(h);
        }
        for (slot, &val) in final_u.iter().take(OUT_LEN).enumerate() {
            let p = self.emit(
                &mut body,
                Expression::AccessIndex {
                    base: self.e_out_u,
                    index: slot as u32,
                },
            );
            body.push(
                Statement::Store {
                    pointer: p,
                    value: val,
                },
                Span::UNDEFINED,
            );
        }

        let mut final_i = vec![li0];
        for &h in pool.i32s.iter().rev() {
            if final_i.len() >= OUT_LEN {
                break;
            }
            final_i.push(h);
        }
        for (slot, &val) in final_i.iter().take(OUT_LEN).enumerate() {
            let p = self.emit(
                &mut body,
                Expression::AccessIndex {
                    base: self.e_out_i,
                    index: slot as u32,
                },
            );
            body.push(
                Statement::Store {
                    pointer: p,
                    value: val,
                },
                Span::UNDEFINED,
            );
        }

        let mut final_f = vec![lf0];
        for &h in pool.f32s.iter().rev() {
            if final_f.len() >= OUT_LEN {
                break;
            }
            final_f.push(h);
        }
        for (slot, &val) in final_f.iter().take(OUT_LEN).enumerate() {
            let p = self.emit(
                &mut body,
                Expression::AccessIndex {
                    base: self.e_out_f,
                    index: slot as u32,
                },
            );
            body.push(
                Statement::Store {
                    pointer: p,
                    value: val,
                },
                Span::UNDEFINED,
            );
        }

        self.func.body = body;
        self.module.entry_points.push(EntryPoint {
            name: "main".to_string(),
            stage: ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [64, 1, 1],
            workgroup_size_overrides: None,
            function: self.func,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        self.module
    }
}

/// Verify all 4 invariants on `orig_module`:
/// 1. Original validates (and optionally WGSL round-trips).
/// 2. Optimized (`optimize_module`) validates.
/// 3. Optimized round-trips cleanly through WGSL write -> parse -> validate (when `check_wgsl`).
/// 4. Reference interpreter outputs match bit-for-bit across `grid`, AND a second
///    `optimize_module` call is idempotent, validates, round-trips, and matches bit-for-bit.
fn assert_module_invariants(
    case_name: &str,
    orig_module: &Module,
    grid: &[EvalInputs],
    check_wgsl: bool,
) -> IrOptStats {
    // Invariant 1: Original module must pass `naga::valid::Validator`.
    validate_naga(orig_module).unwrap_or_else(|e| {
        panic!("[{case_name}] ORIGINAL module failed Naga validation:\n{e}")
    });

    // Optimize once.
    let mut opt1 = orig_module.clone();
    let stats1 = optimize_module(&mut opt1);

    // Invariants 2 & 3: Optimized module validates & WGSL round-trips (write -> parse -> validate).
    let opt1_wgsl = if check_wgsl {
        validate_and_wgsl_roundtrip(&opt1).unwrap_or_else(|e| {
            let orig_wgsl = validate_and_wgsl_roundtrip(orig_module).unwrap_or_default();
            panic!(
                "[{case_name}] OPTIMIZED module failed validation/WGSL round-trip (stats={stats1:?}):\n{e}\n\nORIGINAL WGSL:\n{orig_wgsl}"
            )
        })
    } else {
        validate_naga(&opt1).unwrap_or_else(|e| {
            panic!("[{case_name}] OPTIMIZED module failed Naga validation (stats={stats1:?}):\n{e}")
        });
        String::new()
    };

    // Idempotence: second `optimize_module` pass must also validate with 0 errors.
    let mut opt2 = opt1.clone();
    let stats2 = optimize_module(&mut opt2);
    validate_naga(&opt2).unwrap_or_else(|e| {
        panic!("[{case_name}] 2nd-pass OPTIMIZED module failed Naga validation (stats2={stats2:?}):\n{e}")
    });

    // Invariant 4: Bit-exact semantic equivalence on every input scenario in `grid`.
    for (gi, inputs) in grid.iter().enumerate() {
        let out_orig = evaluate_module(orig_module, inputs);
        let out_opt1 = evaluate_module(&opt1, inputs);
        let out_opt2 = evaluate_module(&opt2, inputs);

        compare_outputs(
            &format!("{case_name}/grid[{gi}]/opt1"),
            &out_orig,
            &out_opt1,
        )
        .unwrap_or_else(|e| {
            let orig_wgsl = if check_wgsl {
                validate_and_wgsl_roundtrip(orig_module).unwrap_or_default()
            } else {
                String::new()
            };
            panic!(
                "{e}\nstats1={stats1:?}\n\nORIGINAL WGSL:\n{orig_wgsl}\n\nOPTIMIZED WGSL:\n{opt1_wgsl}"
            );
        });

        compare_outputs(
            &format!("{case_name}/grid[{gi}]/opt2"),
            &out_orig,
            &out_opt2,
        )
        .unwrap_or_else(|e| {
            panic!("{e}\nstats1={stats1:?}, stats2={stats2:?}\n\nOPTIMIZED WGSL:\n{opt1_wgsl}");
        });
    }

    stats1
}

// ============================================================================
// 6. Main Property Fuzz Suites
// ============================================================================

#[test]
fn fuzz_ir_opt_equivalence_and_wgsl_roundtrip_200_modules() {
    const NUM_MODULES: u64 = 200;
    let mut aggregate = IrOptStats::default();

    for seed in 0..NUM_MODULES {
        let builder = IrFuzzBuilder::new(0x51A7_E200_0000_0000u64 ^ seed);
        let stmt_count = 8 + (seed as usize % 9);
        let module = builder.finish(stmt_count);
        let grid = build_input_grid(seed);
        let stats = assert_module_invariants(&format!("fuzz_seed_{seed}"), &module, &grid, true);
        aggregate.merge_from(stats);
    }

    // Confirm the fuzzer genuinely exercised EVERY major optimizer pass!
    assert!(
        aggregate.bitcasts_cancelled > 0,
        "fuzzer must trigger bitcasts_cancelled, got {aggregate:?}"
    );
    assert!(
        aggregate.casts_folded > 0,
        "fuzzer must trigger casts_folded, got {aggregate:?}"
    );
    assert!(
        aggregate.constants_folded > 0,
        "fuzzer must trigger constants_folded, got {aggregate:?}"
    );
    assert!(
        aggregate.math_ops_folded > 0,
        "fuzzer must trigger math_ops_folded, got {aggregate:?}"
    );
    assert!(
        aggregate.identities_simplified > 0,
        "fuzzer must trigger identities_simplified, got {aggregate:?}"
    );
    assert!(
        aggregate.strength_reductions > 0,
        "fuzzer must trigger strength_reductions, got {aggregate:?}"
    );
    assert!(
        aggregate.vector_extracts_folded > 0,
        "fuzzer must trigger vector_extracts_folded, got {aggregate:?}"
    );
    assert!(
        aggregate.dead_branches_folded > 0,
        "fuzzer must trigger dead_branches_folded, got {aggregate:?}"
    );
    assert!(
        aggregate.locals_forwarded > 0,
        "fuzzer must trigger locals_forwarded, got {aggregate:?}"
    );
    assert!(
        aggregate.cse_eliminated > 0,
        "fuzzer must trigger cse_eliminated, got {aggregate:?}"
    );
    assert!(
        aggregate.readonly_loads_cse > 0,
        "fuzzer must trigger readonly_loads_cse, got {aggregate:?}"
    );
    assert!(
        aggregate.dead_locals_removed > 0,
        "fuzzer must trigger dead_locals_removed, got {aggregate:?}"
    );
    assert!(
        aggregate.dead_emits_trimmed > 0,
        "fuzzer must trigger dead_emits_trimmed, got {aggregate:?}"
    );
}

#[test]
fn fuzz_optimize_function_entrypoint_parity() {
    for seed in 0..25u64 {
        let builder = IrFuzzBuilder::new(0xF00D_CAFE_0000_0000u64 ^ seed);
        let orig = builder.finish(10);
        let grid = build_input_grid(seed + 1000);

        let mut via_module = orig.clone();
        let stats_mod = optimize_module(&mut via_module);

        let mut via_fn = orig.clone();
        let mut stats_fn = IrOptStats::default();
        let mut ep_fn = via_fn.entry_points[0].function.clone();
        stats_fn.merge_from(optimize_function(&via_fn, &mut ep_fn));
        via_fn.entry_points[0].function = ep_fn;
        let fhs: Vec<Handle<Function>> = via_fn.functions.iter().map(|(h, _)| h).collect();
        for fh in fhs {
            let mut f = via_fn.functions[fh].clone();
            stats_fn.merge_from(optimize_function(&via_fn, &mut f));
            via_fn.functions[fh] = f;
        }

        assert_eq!(stats_mod, stats_fn, "seed {seed}: stats parity mismatch");
        validate_and_wgsl_roundtrip(&via_fn).unwrap();
        for (gi, inputs) in grid.iter().enumerate() {
            let a = evaluate_module(&via_module, inputs);
            let b = evaluate_module(&via_fn, inputs);
            compare_outputs(&format!("fn_parity_{seed}/grid[{gi}]"), &a, &b).unwrap();
        }
    }
}

// ============================================================================
// 7. Targeted Adversarial Edge-Case Tests
// ============================================================================

fn parse_valid_wgsl(src: &str) -> Module {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\n\nSRC:\n{src}", e.emit_to_string(src)));
    validate_naga(&module).unwrap_or_else(|e| panic!("WGSL validation failed:\n{e}\n\nSRC:\n{src}"));
    module
}

#[test]
fn adversarial_neg_zero_bitcast_and_float_identities_preserved() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_f: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(4) var<storage, read_write> scratch_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nz: f32 = in_f[1]; // -0.0
    let pz: f32 = in_f[0]; // +0.0
    let neg_half: f32 = in_f[5]; // -0.5

    // Bitcast -0.0 -> 0x8000_0000u must stay exact across bitcast round-trips & locals
    var loc_nz: f32 = nz;
    let b0: u32 = bitcast<u32>(loc_nz);
    let rt_nz: f32 = bitcast<f32>(bitcast<u32>(nz));
    let b1: u32 = bitcast<u32>(rt_nz);

    // -0.0 + 0.0 -> +0.0, -0.0 * 1.0 -> -0.0, -(-0.0) -> +0.0, --(-0.0) -> -0.0
    let b2: u32 = bitcast<u32>(nz * 1.0);
    let b3: u32 = bitcast<u32>(nz + 0.0);
    let b4: u32 = bitcast<u32>(nz - 0.0);
    let b5: u32 = bitcast<u32>(-(-nz));
    let b6: u32 = bitcast<u32>(ceil(neg_half));
    let b7: u32 = bitcast<u32>(trunc(neg_half));
    let b8: u32 = bitcast<u32>(fma(pz, 0.0, nz));
    let b9: u32 = bitcast<u32>(fma(-1.0, 0.0, nz));

    // Bitcast literal 0x80000000u -> f32 -> u32 must preserve 0x80000000u
    let lit_nz_bits: u32 = 0x80000000u;
    let lit_nz: f32 = bitcast<f32>(lit_nz_bits);
    let b10: u32 = bitcast<u32>(lit_nz);

    // CSE must NOT merge +0.0 and -0.0
    let p_add: f32 = pz + in_f[2];
    let n_add: f32 = nz + in_f[2];
    let b11: u32 = bitcast<u32>(p_add);
    let b12: u32 = bitcast<u32>(n_add);

    out_u[0] = b0;
    out_u[1] = b1;
    out_u[2] = b2;
    out_u[3] = b3;
    out_u[4] = b4;
    out_u[5] = b5;
    out_u[6] = b6;
    out_u[7] = b7;
    out_u[8] = b8;
    out_u[9] = b9;
    out_u[10] = b10;
    out_u[11] = b11;
    out_u[12] = b12;
    out_f[0] = nz;
    out_f[1] = ceil(neg_half);
    out_f[2] = trunc(neg_half);
    out_i[0] = bitcast<i32>(nz);
    scratch_u[0] = gid.x;
}
"#;
    let module = parse_valid_wgsl(src);
    let grid = build_input_grid(0x1001);
    assert_module_invariants("adversarial_neg_zero", &module, &grid, true);

    let mut opt = module.clone();
    optimize_module(&mut opt);
    let out = evaluate_module(&opt, &grid[0]);
    assert_eq!(out.out_u[0], 0x8000_0000, "loc_nz bitcast");
    assert_eq!(out.out_u[1], 0x8000_0000, "round-trip bitcast -0.0");
    assert_eq!(out.out_u[2], 0x8000_0000, "-0.0 * 1.0");
    assert_eq!(out.out_u[3], 0x0000_0000, "-0.0 + 0.0");
    assert_eq!(out.out_u[4], 0x8000_0000, "-0.0 - 0.0");
    assert_eq!(out.out_u[5], 0x8000_0000, "--(-0.0)");
    assert_eq!(out.out_u[6], 0x8000_0000, "ceil(-0.5) == -0.0");
    assert_eq!(out.out_u[7], 0x8000_0000, "trunc(-0.5) == -0.0");
    assert_eq!(out.out_u[10], 0x8000_0000, "bitcast<u32>(bitcast<f32>(0x80000000u))");
    assert_eq!(out.out_f[0].to_bits(), 0x8000_0000);
}

#[test]
fn adversarial_i32_min_div_neg1_and_div_zero_guards() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_i: array<i32>;
@group(0) @binding(1) var<storage, read> in_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(5) var<storage, read_write> scratch_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let imin: i32 = in_i[13]; // i32::MIN
    let neg1: i32 = in_i[2];  // -1
    let z_i: i32 = in_i[0];   // 0
    let z_u: u32 = in_u[0];   // 0

    // Runtime i32::MIN / -1 and % -1
    out_i[0] = imin / neg1;
    out_i[1] = imin % neg1;
    out_i[2] = imin / z_i;
    out_i[3] = imin % z_i;
    out_i[4] = abs(imin);
    out_i[5] = -imin;
    out_i[6] = -(-imin);

    // Folded-operand const-eval hazards:
    // (a) RHS folds to 0: `x / (1u - 1u)` and `x / (y ^ y)`
    var zero_u_var: u32 = 1u - 1u;
    out_u[0] = in_u[1] / zero_u_var;
    out_u[1] = in_u[1] % (in_u[2] ^ in_u[2]);
    // (b) LHS folds to i32::MIN while RHS is -1i: `abs(-2147483648i) / neg1_var`
    var neg1_var: i32 = -1i;
    out_i[7] = abs(i32(-2147483647 - 1)) / neg1_var;
    out_i[8] = abs(i32(-2147483647 - 1)) % neg1_var;
    // (c) Unsigned div/mod by 0
    out_u[2] = in_u[3] / z_u;
    out_u[3] = in_u[3] % z_u;
    out_f[0] = 0.0;
    scratch_u[0] = gid.x;
}
"#;
    let module = parse_valid_wgsl(src);
    let grid = build_input_grid(0x1002);
    assert_module_invariants("adversarial_i32_min_div_neg1", &module, &grid, true);
}

#[test]
fn adversarial_shift_ge_32_and_nested_shift_guards() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_i: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(5) var<storage, read_write> scratch_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x: u32 = in_u[11];
    let s: i32 = in_i[13];
    let sh32: u32 = in_u[9]; // 32
    let sh33: u32 = in_u[10]; // 33

    // Nested shifts whose sum == 32 or > 32 MUST NOT merge into `x << 32u`!
    out_u[0] = (x << 16u) << 16u;
    out_u[1] = (x << 20u) << 15u;
    out_u[2] = (x >> 16u) >> 16u;
    out_i[0] = (s >> 16u) >> 16u;
    out_i[1] = (s << 24u) << 12u;

    // Valid nested shifts (< 32)
    out_u[3] = (x << 5u) << 6u;
    out_u[4] = (x >> 5u) >> 6u;
    out_i[2] = (s >> 5u) >> 6u;

    // Runtime shift >= 32
    out_u[5] = x << sh32;
    out_u[6] = x >> sh33;
    out_i[3] = s >> sh32;

    // Folded shift count >= 32 hazard: `x << (16u + 16u)` via local var
    var sh_sum: u32 = 16u + 16u;
    out_u[7] = x << sh_sum;
    out_u[8] = x >> sh_sum;

    out_f[0] = 0.0;
    scratch_u[0] = gid.x;
}
"#;
    let module = parse_valid_wgsl(src);
    let grid = build_input_grid(0x1003);
    assert_module_invariants("adversarial_shift_ge_32", &module, &grid, true);
}

#[test]
fn adversarial_nan_in_min_max_clamp_select_and_float_cmp() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_f: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(4) var<storage, read_write> scratch_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nan_v: f32 = in_f[8]; // NaN
    let inf_v: f32 = in_f[9]; // +Inf
    let x: f32 = in_f[2];     // 1.0

    out_f[0] = min(nan_v, nan_v);
    out_f[1] = max(nan_v, nan_v);
    out_f[2] = min(nan_v, x);
    out_f[3] = max(x, nan_v);
    out_f[4] = clamp(nan_v, 1.0, 1.0);
    out_f[5] = mix(x, x, nan_v);
    out_f[6] = fma(inf_v, 0.0, x);
    out_f[7] = fma(nan_v, 0.0, x);
    out_f[8] = nan_v - nan_v;
    out_f[9] = inf_v - inf_v;
    out_f[10] = nan_v * 0.0;
    out_f[11] = select(x, nan_v, nan_v == nan_v);
    out_f[12] = select(x, nan_v, !(nan_v < x));
    out_f[13] = select(x, nan_v, !(nan_v == x));

    // !(nan < x) MUST be true (while nan >= x is false!)
    out_u[0] = u32(!(nan_v < x));
    out_u[1] = u32(!(nan_v <= x));
    out_u[2] = u32(!(nan_v > x));
    out_u[3] = u32(!(nan_v >= x));
    out_u[4] = u32(!(nan_v == nan_v));
    out_u[5] = u32(!(nan_v != nan_v));
    out_i[0] = 0;
    scratch_u[0] = gid.x;
}
"#;
    let module = parse_valid_wgsl(src);
    let grid = build_input_grid(0x1004);
    assert_module_invariants("adversarial_nan", &module, &grid, true);

    let mut opt = module.clone();
    optimize_module(&mut opt);
    let out = evaluate_module(&opt, &grid[0]);
    assert_eq!(out.out_u[0], 1, "!(NaN < 1.0) must be true");
    assert_eq!(out.out_u[1], 1, "!(NaN <= 1.0) must be true");
    assert_eq!(out.out_u[2], 1, "!(NaN > 1.0) must be true");
    assert_eq!(out.out_u[3], 1, "!(NaN >= 1.0) must be true");
    assert_eq!(out.out_u[4], 1, "!(NaN == NaN) must be true");
    assert_eq!(out.out_u[5], 0, "!(NaN != NaN) must be false");
    assert!(out.out_f[5].is_nan(), "mix(1.0, 1.0, NaN) must be NaN");
    assert!(out.out_f[6].is_nan(), "fma(Inf, 0.0, 1.0) must be NaN");
    assert!(out.out_f[9].is_nan(), "Inf - Inf must be NaN");
}

#[test]
fn adversarial_side_effects_and_impure_discarded_operands_preserved() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(4) var<storage, read_write> scratch_u: array<u32>;

fn bump(slot: u32, delta: u32) -> u32 {
    let cur = scratch_u[slot & 7u];
    let next = cur + delta;
    scratch_u[slot & 7u] = next;
    return next;
}

fn mutate_ptr(p: ptr<function, u32>, add: u32) -> u32 {
    let old = *p;
    *p = old + add;
    return old;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Side-effecting calls in absorbing/discarding algebraic positions MUST still execute in order!
    let c0 = bump(0u, 10u);
    let c1 = bump(0u, 20u);
    out_u[0] = c0 * 0u;
    out_u[1] = c1 ^ c1;
    out_u[2] = min(bump(1u, 3u), 0u);
    out_u[3] = max(bump(1u, 5u), 0xffffffffu);
    out_u[4] = clamp(bump(2u, 7u), 9u, 9u);
    out_u[5] = select(bump(3u, 11u), 42u, true);
    out_u[6] = select(42u, bump(3u, 13u), false);

    // Dead local written by a side-effecting call must NOT drop the call!
    var dead_loc: u32 = 0u;
    dead_loc = bump(4u, 17u);

    // Escaped local passed by pointer must NOT be forwarded across mutate_ptr!
    var esc: u32 = 100u;
    let before_esc = esc;
    let prev = mutate_ptr(&esc, 25u);
    let after_esc = esc;
    out_u[7] = before_esc;
    out_u[8] = prev;
    out_u[9] = after_esc;

    // Mutable storage load MUST NOT be CSE'd across intervening store!
    let r0 = scratch_u[5u];
    scratch_u[5u] = r0 + 99u;
    let r1 = scratch_u[5u];
    out_u[10] = r0;
    out_u[11] = r1;

    out_i[0] = 0;
    out_f[0] = 0.0;
    scratch_u[7u] = gid.x;
}
"#;
    let module = parse_valid_wgsl(src);
    let grid = build_input_grid(0x1005);
    assert_module_invariants("adversarial_side_effects", &module, &grid, true);

    let mut opt = module.clone();
    optimize_module(&mut opt);
    let out = evaluate_module(&opt, &grid[0]);
    assert_eq!(out.scratch_u[0], 1 + 10 + 20);
    assert_eq!(out.scratch_u[1], 2 + 3 + 5);
    assert_eq!(out.scratch_u[2], 3 + 7);
    assert_eq!(out.scratch_u[3], 4 + 11 + 13);
    assert_eq!(out.scratch_u[4], 5 + 17);
    assert_eq!(out.out_u[7], 100);
    assert_eq!(out.out_u[8], 100);
    assert_eq!(out.out_u[9], 125);
    assert_eq!(out.out_u[10], 6);
    assert_eq!(out.out_u[11], 105);
}

#[test]
fn adversarial_wgsl_const_eval_overflow_and_domain_hazards() {
    // Directly construct valid Naga IR expressions that would trigger WGSL const-eval errors if
    // `ir_opt` unsafely folds sub-expressions into bare literals inside a consumer:
    //   1. `3.3e38f + abs(-3.3e38f)` (float binary overflow to +Inf)
    //   2. `1e38f * f32(100u)` (float binary overflow to +Inf)
    //   3. `x << (16u + 16u)` (shift count constant >= 32)
    //   4. `clamp(x, 5u + 5u, 2u + 3u)` (const clamp low > high)
    //   5. `extractBits(x, 16u + 4u, 16u + 4u)` (const offset + count > 32)
    //   6. `abs(-2147483648i) / -1i` (const i32::MIN / -1)
    let (mut module, mh) = build_scaffold_module();
    let mut func = Function {
        name: Some("main".to_string()),
        arguments: vec![FunctionArgument {
            name: Some("gid".to_string()),
            ty: mh.types.vec3_u32_ty,
            binding: Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)),
        }],
        ..Default::default()
    };

    let e_in_u = func.expressions.append(Expression::GlobalVariable(mh.g_in_u), Span::UNDEFINED);
    let e_out_u = func.expressions.append(Expression::GlobalVariable(mh.g_out_u), Span::UNDEFINED);
    let e_out_i = func.expressions.append(Expression::GlobalVariable(mh.g_out_i), Span::UNDEFINED);
    let e_out_f = func.expressions.append(Expression::GlobalVariable(mh.g_out_f), Span::UNDEFINED);
    let mut body = Block::new();

    let emit = |f: &mut Function, b: &mut Block, e: Expression| {
        let h = f.expressions.append(e, Span::UNDEFINED);
        b.push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
        h
    };
    let lit = |f: &mut Function, l: Literal| f.expressions.append(Expression::Literal(l), Span::UNDEFINED);

    // Runtime u32 input
    let p_in0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_in_u, index: 1 });
    let x_u = emit(&mut func, &mut body, Expression::Load { pointer: p_in0 });

    // Hazard 1: `3.3e38f + abs(-3.3e38f)`
    let f_big = lit(&mut func, Literal::F32(3.3e38));
    let f_neg_big = lit(&mut func, Literal::F32(-3.3e38));
    let abs_big = emit(
        &mut func,
        &mut body,
        Expression::Math {
            fun: MathFunction::Abs,
            arg: f_neg_big,
            arg1: None,
            arg2: None,
            arg3: None,
        },
    );
    let add_ovf = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Add,
            left: f_big,
            right: abs_big,
        },
    );
    let p_f0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_f, index: 0 });
    body.push(Statement::Store { pointer: p_f0, value: add_ovf }, Span::UNDEFINED);

    // Hazard 2: `1e38f * f32(100u)`
    let f_1e38 = lit(&mut func, Literal::F32(1e38));
    let u_100 = lit(&mut func, Literal::U32(100));
    let f_100 = emit(
        &mut func,
        &mut body,
        Expression::As {
            expr: u_100,
            kind: ScalarKind::Float,
            convert: Some(4),
        },
    );
    let mul_ovf = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: f_1e38,
            right: f_100,
        },
    );
    let p_f1 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_f, index: 1 });
    body.push(Statement::Store { pointer: p_f1, value: mul_ovf }, Span::UNDEFINED);

    // Hazard 3: `x_u << (16u + 16u)`
    let u_16a = lit(&mut func, Literal::U32(16));
    let u_16b = lit(&mut func, Literal::U32(16));
    let sh32 = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Add,
            left: u_16a,
            right: u_16b,
        },
    );
    let sh_res = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::ShiftLeft,
            left: x_u,
            right: sh32,
        },
    );
    let p_u0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_u, index: 0 });
    body.push(Statement::Store { pointer: p_u0, value: sh_res }, Span::UNDEFINED);

    // Hazard 4: `clamp(x_u, 5u + 5u, 2u + 3u)`
    let u_5a = lit(&mut func, Literal::U32(5));
    let u_5b = lit(&mut func, Literal::U32(5));
    let lo10 = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Add,
            left: u_5a,
            right: u_5b,
        },
    );
    let u_2 = lit(&mut func, Literal::U32(2));
    let u_3 = lit(&mut func, Literal::U32(3));
    let hi5 = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Add,
            left: u_2,
            right: u_3,
        },
    );
    let clamp_inv = emit(
        &mut func,
        &mut body,
        Expression::Math {
            fun: MathFunction::Clamp,
            arg: x_u,
            arg1: Some(lo10),
            arg2: Some(hi5),
            arg3: None,
        },
    );
    let p_u1 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_u, index: 1 });
    body.push(Statement::Store { pointer: p_u1, value: clamp_inv }, Span::UNDEFINED);

    // Hazard 5: `extractBits(x_u, 16u + 4u, 16u + 4u)`
    let u_16c = lit(&mut func, Literal::U32(16));
    let u_4a = lit(&mut func, Literal::U32(4));
    let off20 = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Add,
            left: u_16c,
            right: u_4a,
        },
    );
    let u_16d = lit(&mut func, Literal::U32(16));
    let u_4b = lit(&mut func, Literal::U32(4));
    let cnt20 = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Add,
            left: u_16d,
            right: u_4b,
        },
    );
    let eb_bad = emit(
        &mut func,
        &mut body,
        Expression::Math {
            fun: MathFunction::ExtractBits,
            arg: x_u,
            arg1: Some(off20),
            arg2: Some(cnt20),
            arg3: None,
        },
    );
    let p_u2 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_u, index: 2 });
    body.push(Statement::Store { pointer: p_u2, value: eb_bad }, Span::UNDEFINED);

    // Hazard 6: `abs(i32::MIN) / -1i`
    let i_min = lit(&mut func, Literal::I32(i32::MIN));
    let abs_imin = emit(
        &mut func,
        &mut body,
        Expression::Math {
            fun: MathFunction::Abs,
            arg: i_min,
            arg1: None,
            arg2: None,
            arg3: None,
        },
    );
    let i_neg1 = lit(&mut func, Literal::I32(-1));
    let div_trap = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Divide,
            left: abs_imin,
            right: i_neg1,
        },
    );
    let p_i0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_i, index: 0 });
    body.push(Statement::Store { pointer: p_i0, value: div_trap }, Span::UNDEFINED);

    func.body = body;
    module.entry_points.push(EntryPoint {
        name: "main".to_string(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [64, 1, 1],
        workgroup_size_overrides: None,
        function: func,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    // Note: original module itself is built with direct IR (where e.g. `16u + 16u` is already a
    // Binary of two literals, so WGSL parser would const-eval `16u + 16u` too if parsed directly
    // from WGSL; here we verify that `optimize_module` preserves Naga validation + WGSL round-trip
    // + bit-exact evaluation on runtime-guarded variants!).
    // First test direct-IR validation & semantic equivalence without forcing WGSL round-trip on
    // already-const-eval-invalid inputs:
    let grid = build_input_grid(0x1006);
    assert_module_invariants("adversarial_direct_ir_hazards", &module, &grid, false);
}

#[test]
fn adversarial_wgsl_roundtrip_const_eval_guards_from_valid_wgsl() {
    // Every shader below is 100% VALID WGSL BEFORE optimization (because `var` locals prevent
    // WGSL const-eval). If `ir_opt` unsafely forwards or folds constants into a consumer that
    // triggers Naga validation or WGSL const-eval rejection, this catches every single case!
    let header = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(4) var<storage, read_write> scratch_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x_u: u32 = in_u[1];
    out_u[0] = 0u; out_i[0] = 0i; out_f[0] = 0.0; scratch_u[0] = gid.x;
"#;
    let cases: &[(&str, &str)] = &[
        (
            "float_add_overflow_via_abs",
            "var v_big: f32 = 3.3e38; out_f[0] = 3.3e38 + abs(-v_big);",
        ),
        (
            "float_mul_overflow_via_cast",
            "var v_100: u32 = 100u; out_f[0] = 1e38 * f32(v_100);",
        ),
        (
            "shift_ge_32_via_folded_add",
            "var v_sh: u32 = 16u; out_u[0] = x_u << (v_sh + 16u); out_u[1] = x_u >> (v_sh + 17u);",
        ),
        (
            "shift_ge_32_direct_const_rhs",
            "out_u[0] = x_u << (16u + 16u); out_u[1] = x_u >> (31u + 1u);",
        ),
        (
            "clamp_low_gt_high",
            "var v_lo: u32 = 10u; var v_hi: u32 = 5u; out_u[0] = clamp(x_u, v_lo, v_hi);",
        ),
        (
            "extract_insert_bits_oob",
            "var v_off: u32 = 20u; var v_cnt: u32 = 20u; out_u[0] = extractBits(x_u, v_off, v_cnt); out_u[1] = insertBits(x_u, 1u, v_off, v_cnt);",
        ),
        (
            "i32_min_div_neg1_via_local",
            "var v_imin: i32 = -2147483647 - 1; var v_neg1: i32 = -1; out_i[0] = v_imin / v_neg1; out_i[1] = v_imin % v_neg1;",
        ),
        (
            "i32_min_div_neg1_via_abs",
            "var v_imin: i32 = -2147483647 - 1; out_i[0] = abs(v_imin) / -1; out_i[1] = abs(v_imin) % -1;",
        ),
        (
            "oob_fixed_array_index",
            "var arr: array<u32, 4> = array<u32, 4>(1u, 2u, 3u, 4u); var bad_idx: u32 = 5u; out_u[0] = arr[bad_idx];",
        ),
        (
            "bitcast_f32_inf_nan_via_local",
            "var inf_bits: u32 = 0x7f800000u; var nan_bits: u32 = 0x7fc00000u; out_f[0] = bitcast<f32>(inf_bits); out_f[1] = bitcast<f32>(nan_bits);",
        ),
        (
            "neg_f32_to_u32_via_local",
            "var neg_f: f32 = -1.5; out_u[0] = u32(neg_f);",
        ),
        (
            "sqrt_neg_via_local",
            "var neg_f: f32 = -1.5; out_f[0] = sqrt(neg_f);",
        ),
    ];

    let grid = build_input_grid(0x1007);
    let mut failures = Vec::new();
    for &(name, body_snippet) in cases {
        let src = format!("{header}\n    {body_snippet}\n}}\n");
        let parsed = naga::front::wgsl::parse_str(&src);
        let Ok(orig) = parsed else {
            // Skip snippets that WGSL itself rejects even before optimization (e.g. direct `16u+16u`).
            continue;
        };
        if validate_naga(&orig).is_err() {
            continue;
        }
        let mut opt = orig.clone();
        let stats = optimize_module(&mut opt);
        if let Err(e) = validate_and_wgsl_roundtrip(&opt) {
            failures.push(format!("CASE [{name}] (stats={stats:?}):\n{e}"));
            continue;
        }
        for (gi, inputs) in grid.iter().enumerate() {
            let a = evaluate_module(&orig, inputs);
            let b = evaluate_module(&opt, inputs);
            if let Err(e) = compare_outputs(&format!("{name}/grid[{gi}]"), &a, &b) {
                failures.push(format!("CASE [{name}] EVAL:\n{e}"));
                break;
            }
        }
    }
    assert!(
        failures.is_empty(),
        "WGSL round-trip / const-eval guard failures ({}):\n\n{}",
        failures.len(),
        failures.join("\n\n---\n\n")
    );
}

// ============================================================================
// 8. Explicit Regression Reproducers for Real Bugs Found by This Fuzzer
// ============================================================================

#[test]
fn regression_bug1_shift_amount_ge_32_from_folded_local_and_binary() {
    // Reproducer for Bug #1 uncovered by S81:
    // Previously, `forward_local_loads` forwarded `v_sh = 16u` into `v_sh + 16u` feeding `<<`/`>>`
    // (because `compute_const_target_guards` did not propagate `unsafe_for_const_target` backward
    // through `Binary`), and `simplify_expressions` lacked a `used_as_shift_amount` guard, folding
    // `16u + 16u` into bare `Literal::U32(32)` in `x << 32u` which Naga's `Validator` rejects
    // (`Shift amount exceeds the bit width of Scalar(Uint, 4)`).
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_i: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(5) var<storage, read_write> scratch_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x_u: u32 = in_u[11];
    let x_i: i32 = in_i[13];
    var v_sh: u32 = 16u;
    out_u[0] = x_u << (v_sh + 16u);
    out_u[1] = x_u >> (v_sh + 17u);
    out_i[0] = x_i << (v_sh + 16u);
    out_i[1] = x_i >> (v_sh + 20u);
    let v4 = vec4<u32>(x_u) << vec4<u32>(v_sh + 16u);
    out_u[2] = v4.x;
    out_f[0] = 0.0;
    scratch_u[0] = gid.x;
}
"#;
    let module = parse_valid_wgsl(src);
    let grid = build_input_grid(0x2296_0001);
    assert_module_invariants("regression_bug1_shift_ge_32", &module, &grid, true);
}

#[test]
fn regression_bug2_folded_f32_math_into_float_binary_div_zero_and_overflow() {
    // Reproducer for Bug #2 uncovered by S81 on `fuzz_seed_69`:
    // Original valid WGSL had `let _e67 = ceil(-16f); out_f[1] = (_e67 / 0f);`.
    // Previously, `simplify_expressions::safe_to_become_literal` only rejected non-safe f32
    // literals under `used_by_float_binary` (unlike `safe_to_redirect_to`, which rejected all
    // `Literal::F32`), so `ceil(-16f)` folded into `-16f` and emitted `(-16f / 0f)`, which fails
    // Naga WGSL round-trip parsing and Tint compilation (`error: Float literal is infinite`).
    let (mut module, mh) = build_scaffold_module();
    let mut func = Function {
        name: Some("main".to_string()),
        arguments: vec![FunctionArgument {
            name: Some("gid".to_string()),
            ty: mh.types.vec3_u32_ty,
            binding: Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)),
        }],
        ..Default::default()
    };

    let e_out_f = func.expressions.append(Expression::GlobalVariable(mh.g_out_f), Span::UNDEFINED);
    let e_out_u = func.expressions.append(Expression::GlobalVariable(mh.g_out_u), Span::UNDEFINED);
    let e_out_i = func.expressions.append(Expression::GlobalVariable(mh.g_out_i), Span::UNDEFINED);
    let e_scratch = func
        .expressions
        .append(Expression::GlobalVariable(mh.g_scratch_u), Span::UNDEFINED);
    let e_gid = func
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let mut body = Block::new();

    let emit = |f: &mut Function, b: &mut Block, e: Expression| {
        let h = f.expressions.append(e, Span::UNDEFINED);
        b.push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
        h
    };
    let lit =
        |f: &mut Function, l: Literal| f.expressions.append(Expression::Literal(l), Span::UNDEFINED);

    // 1. Exact `fuzz_seed_69` reproducer: `let a = ceil(-16f); out_f[0] = a / 0f;`
    let neg16 = lit(&mut func, Literal::F32(-16.0));
    let zero_f = lit(&mut func, Literal::F32(0.0));
    let ceil_neg16 = emit(
        &mut func,
        &mut body,
        Expression::Math {
            fun: MathFunction::Ceil,
            arg: neg16,
            arg1: None,
            arg2: None,
            arg3: None,
        },
    );
    let div_zero = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Divide,
            left: ceil_neg16,
            right: zero_f,
        },
    );
    let p_f0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_f, index: 0 });
    body.push(Statement::Store { pointer: p_f0, value: div_zero }, Span::UNDEFINED);

    // 2. Overflow via `As`: `let f100 = f32(100u); out_f[1] = 1e38f * f100; out_f[3] = f100;`
    //    (used twice so WGSL emits a `let` binding, making the original shader valid WGSL).
    let f_1e38 = lit(&mut func, Literal::F32(1e38));
    let u_100 = lit(&mut func, Literal::U32(100));
    let f_100 = emit(
        &mut func,
        &mut body,
        Expression::As {
            expr: u_100,
            kind: ScalarKind::Float,
            convert: Some(4),
        },
    );
    let mul_ovf = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: f_1e38,
            right: f_100,
        },
    );
    let p_f1 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_f, index: 1 });
    body.push(Statement::Store { pointer: p_f1, value: mul_ovf }, Span::UNDEFINED);
    let p_f3 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_f, index: 3 });
    body.push(Statement::Store { pointer: p_f3, value: f_100 }, Span::UNDEFINED);

    // 3. Vector splat propagation reusing `ceil_neg16` (multi-use forces WGSL `let`, matching
    //    `fuzz_seed_69` where the original shader is 100% valid WGSL before optimization):
    //    `let a = ceil(-16f); out_f[0] = a / 0f; out_f[2] = (vec4(a) / vec4(0f)).x; out_f[4] = a;`
    let splat_a = emit(
        &mut func,
        &mut body,
        Expression::Splat {
            size: VectorSize::Quad,
            value: ceil_neg16,
        },
    );
    let splat_z = emit(
        &mut func,
        &mut body,
        Expression::Splat {
            size: VectorSize::Quad,
            value: zero_f,
        },
    );
    let v_div = emit(
        &mut func,
        &mut body,
        Expression::Binary {
            op: BinaryOperator::Divide,
            left: splat_a,
            right: splat_z,
        },
    );
    let v_div_x = emit(&mut func, &mut body, Expression::AccessIndex { base: v_div, index: 0 });
    let p_f2 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_f, index: 2 });
    body.push(Statement::Store { pointer: p_f2, value: v_div_x }, Span::UNDEFINED);
    let p_f4 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_f, index: 4 });
    body.push(Statement::Store { pointer: p_f4, value: ceil_neg16 }, Span::UNDEFINED);

    // Keep other outputs touched cleanly
    let gx = emit(&mut func, &mut body, Expression::AccessIndex { base: e_gid, index: 0 });
    let p_u0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_u, index: 0 });
    body.push(Statement::Store { pointer: p_u0, value: gx }, Span::UNDEFINED);
    let zi = lit(&mut func, Literal::I32(0));
    let p_i0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_out_i, index: 0 });
    body.push(Statement::Store { pointer: p_i0, value: zi }, Span::UNDEFINED);
    let p_s0 = emit(&mut func, &mut body, Expression::AccessIndex { base: e_scratch, index: 0 });
    body.push(Statement::Store { pointer: p_s0, value: gx }, Span::UNDEFINED);

    func.body = body;
    module.entry_points.push(EntryPoint {
        name: "main".to_string(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [64, 1, 1],
        workgroup_size_overrides: None,
        function: func,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    validate_and_wgsl_roundtrip(&module)
        .expect("regression_bug2 original module must itself be valid WGSL before optimization");
    let grid = build_input_grid(0x2296_0002);
    assert_module_invariants("regression_bug2_f32_math_div_zero_and_overflow", &module, &grid, true);
}

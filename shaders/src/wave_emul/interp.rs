//! Test-only reference interpreter for the naga IR subset emitted by this module and by
//! naga's WGSL / SPIR-V front ends for the synthetic test shaders. One OS thread per
//! invocation, workgroup/storage memory behind a mutex, and real barriers, so the
//! workgroup-shared emulation helpers execute with the synchronization they rely on.

use std::sync::{Condvar, Mutex};

use naga::{
    AddressSpace, ArraySize, AtomicFunction, BinaryOperator, Binding, Block, BuiltIn, Expression,
    Function, Handle, Literal, MathFunction, Module, RelationalFunction, ScalarKind, Statement,
    Type, TypeInner, UnaryOperator,
};

/// Length used for runtime-sized arrays.
pub const RUNTIME_ARRAY_LEN: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    U(u32),
    I(i32),
    F(f32),
    B(bool),
    C(Vec<Val>),
    P(Ptr),
}

const PTR_INLINE_CAP: usize = 4;

#[derive(Clone, Debug, PartialEq)]
pub struct Ptr {
    global: bool,
    root: usize,
    inline_len: u8,
    inline: [usize; PTR_INLINE_CAP],
    overflow: Option<Vec<usize>>,
}

impl Ptr {
    #[inline]
    fn new(global: bool, root: usize) -> Self {
        Self {
            global,
            root,
            inline_len: 0,
            inline: [0; PTR_INLINE_CAP],
            overflow: None,
        }
    }

    #[inline]
    fn push(&mut self, index: usize) {
        if let Some(ref mut vec) = self.overflow {
            vec.push(index);
            return;
        }
        let len = self.inline_len as usize;
        if len < PTR_INLINE_CAP {
            self.inline[len] = index;
            self.inline_len = (len + 1) as u8;
        } else {
            let mut vec = Vec::with_capacity(PTR_INLINE_CAP + 4);
            vec.extend_from_slice(&self.inline);
            vec.push(index);
            self.overflow = Some(vec);
        }
    }

    #[inline]
    fn path(&self) -> &[usize] {
        match self.overflow {
            Some(ref vec) => vec.as_slice(),
            None => &self.inline[..self.inline_len as usize],
        }
    }
}

impl Val {
    pub fn u(&self) -> u32 {
        match self {
            Val::U(v) => *v,
            Val::I(v) => *v as u32,
            Val::F(v) => v.to_bits(),
            Val::B(v) => u32::from(*v),
            other => panic!("expected a scalar, got {other:?}"),
        }
    }

    pub fn b(&self) -> bool {
        match self {
            Val::B(v) => *v,
            other => panic!("expected bool, got {other:?}"),
        }
    }

    pub fn comps(&self) -> &[Val] {
        match self {
            Val::C(c) => c,
            other => panic!("expected a composite, got {other:?}"),
        }
    }

    pub fn u64_pair(value: u64) -> Val {
        Val::C(vec![Val::U(value as u32), Val::U((value >> 32) as u32)])
    }

    pub fn to_u64(&self) -> u64 {
        let c = self.comps();
        u64::from(c[0].u()) | (u64::from(c[1].u()) << 32)
    }

    fn index(&self) -> usize {
        match self {
            Val::U(v) => *v as usize,
            Val::I(v) => *v as usize,
            other => panic!("expected an index, got {other:?}"),
        }
    }

    fn ptr(self) -> Ptr {
        match self {
            Val::P(p) => p,
            other => panic!("expected a pointer, got {other:?}"),
        }
    }
}

pub fn zero(module: &Module, ty: Handle<Type>) -> Val {
    match &module.types[ty].inner {
        TypeInner::Scalar(s) | TypeInner::Atomic(s) => scalar_zero(s.kind),
        TypeInner::Vector { size, scalar } => {
            Val::C(vec![scalar_zero(scalar.kind); *size as usize])
        }
        TypeInner::Array { base, size, .. } => {
            let len = match size {
                ArraySize::Constant(n) => n.get() as usize,
                _ => RUNTIME_ARRAY_LEN,
            };
            Val::C(vec![zero(module, *base); len])
        }
        TypeInner::Struct { members, .. } => {
            Val::C(members.iter().map(|m| zero(module, m.ty)).collect())
        }
        other => panic!("unsupported type {other:?}"),
    }
}

fn scalar_zero(kind: ScalarKind) -> Val {
    match kind {
        ScalarKind::Uint => Val::U(0),
        ScalarKind::Sint => Val::I(0),
        ScalarKind::Float => Val::F(0.0),
        ScalarKind::Bool => Val::B(false),
        other => panic!("unsupported scalar {other:?}"),
    }
}

fn literal(l: Literal) -> Val {
    match l {
        Literal::U32(v) => Val::U(v),
        Literal::I32(v) => Val::I(v),
        Literal::F32(v) => Val::F(v),
        Literal::Bool(v) => Val::B(v),
        other => panic!("unsupported literal {other:?}"),
    }
}

fn eval_const(module: &Module, handle: Handle<Expression>) -> Val {
    match &module.global_expressions[handle] {
        Expression::Literal(l) => literal(*l),
        Expression::ZeroValue(ty) => zero(module, *ty),
        Expression::Constant(c) => eval_const(module, module.constants[*c].init),
        Expression::Compose { components, .. } => {
            Val::C(components.iter().map(|&h| eval_const(module, h)).collect())
        }
        Expression::Splat { size, value } => {
            Val::C(vec![eval_const(module, *value); *size as usize])
        }
        other => panic!("unsupported constant expression {other:?}"),
    }
}

fn get<'v>(mut value: &'v Val, path: &[usize]) -> &'v Val {
    for &i in path {
        value = &value.comps()[i];
    }
    value
}

fn get_mut<'v>(mut value: &'v mut Val, path: &[usize]) -> &'v mut Val {
    for &i in path {
        value = match value {
            Val::C(c) => &mut c[i],
            other => panic!("cannot index {other:?}"),
        };
    }
    value
}

/// Barrier that fails every waiter once a participant panicked (no hung tests).
pub struct TestBarrier {
    state: Mutex<(usize, usize, bool)>,
    condvar: Condvar,
    participants: usize,
}

impl TestBarrier {
    pub fn new(participants: usize) -> Self {
        Self {
            state: Mutex::new((0, 0, false)),
            condvar: Condvar::new(),
            participants,
        }
    }

    fn wait(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!state.2, "another invocation panicked");
        let generation = state.1;
        state.0 += 1;
        if state.0 == self.participants {
            state.0 = 0;
            state.1 += 1;
            self.condvar.notify_all();
            return;
        }
        while state.1 == generation && !state.2 {
            state = self.condvar.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        assert!(!state.2, "another invocation panicked");
    }

    fn poison(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.2 = true;
        self.condvar.notify_all();
    }
}

struct PoisonOnPanic<'a>(&'a TestBarrier);

impl Drop for PoisonOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.poison();
        }
    }
}

/// Non-private module memory (workgroup, storage, uniform), indexed densely by global handle index.
pub struct Memory {
    globals: Mutex<Vec<Option<Val>>>,
}

impl Memory {
    pub fn new(module: &Module) -> Self {
        let mut globals = vec![None; module.global_variables.len()];
        for (h, g) in module.global_variables.iter() {
            if g.space != AddressSpace::Private {
                globals[h.index()] = Some(zero(module, g.ty));
            }
        }
        Self {
            globals: Mutex::new(globals),
        }
    }

    fn index_of(module: &Module, name: &str) -> usize {
        module
            .global_variables
            .iter()
            .find(|(_, g)| g.name.as_deref() == Some(name))
            .map(|(h, _)| h.index())
            .unwrap_or_else(|| panic!("no global named {name}"))
    }

    pub fn set(&self, module: &Module, name: &str, value: Val) {
        let index = Self::index_of(module, name);
        self.lock()[index] = Some(value);
    }

    pub fn get(&self, module: &Module, name: &str) -> Val {
        let index = Self::index_of(module, name);
        self.lock()[index]
            .as_ref()
            .expect("module global")
            .clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Option<Val>>> {
        self.globals.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reset_workgroup(&self, module: &Module) {
        let mut globals = self.lock();
        for (h, g) in module.global_variables.iter() {
            if g.space == AddressSpace::WorkGroup {
                globals[h.index()] = Some(zero(module, g.ty));
            }
        }
    }
}

enum Flow {
    Next,
    Break,
    Continue,
    Return(Option<Val>),
}

struct Frame<'f> {
    function: &'f Function,
    args: Vec<Val>,
    locals: Vec<Val>,
    values: Vec<Option<Val>>,
}

struct Invocation<'a> {
    module: &'a Module,
    memory: &'a Memory,
    private: Vec<Option<Val>>,
    barrier: &'a TestBarrier,
}

impl<'a> Invocation<'a> {
    fn new(module: &'a Module, memory: &'a Memory, barrier: &'a TestBarrier) -> Self {
        let mut private = vec![None; module.global_variables.len()];
        for (h, g) in module.global_variables.iter() {
            if g.space == AddressSpace::Private {
                let value = match g.init {
                    Some(init) => eval_const(module, init),
                    None => zero(module, g.ty),
                };
                private[h.index()] = Some(value);
            }
        }
        Self {
            module,
            memory,
            private,
            barrier,
        }
    }

    fn call(&mut self, function: &Function, args: Vec<Val>) -> Option<Val> {
        let mut locals = Vec::with_capacity(function.local_variables.len());
        for (_, lv) in function.local_variables.iter() {
            locals.push(zero(self.module, lv.ty));
        }
        let mut frame = Frame {
            function,
            args,
            locals,
            values: vec![None; function.expressions.len()],
        };
        for (index, (_, local)) in function.local_variables.iter().enumerate() {
            if let Some(init) = local.init {
                frame.locals[index] = self.eval(&mut frame, init);
            }
        }
        match self.block(&mut frame, &function.body) {
            Flow::Return(value) => value,
            _ => None,
        }
    }

    fn read(&self, frame: &Frame, ptr: &Ptr) -> Val {
        let path = ptr.path();
        if !ptr.global {
            get(&frame.locals[ptr.root], path).clone()
        } else if let Some(ref priv_val) = self.private[ptr.root] {
            get(priv_val, path).clone()
        } else {
            let globals = self.memory.lock();
            get(globals[ptr.root].as_ref().expect("module global"), path).clone()
        }
    }

    fn modify(&mut self, frame: &mut Frame, ptr: &Ptr, f: impl FnOnce(&mut Val) -> Val) -> Val {
        let path = ptr.path();
        if !ptr.global {
            f(get_mut(&mut frame.locals[ptr.root], path))
        } else if let Some(ref mut priv_val) = self.private[ptr.root] {
            f(get_mut(priv_val, path))
        } else {
            let mut globals = self.memory.lock();
            let root = globals[ptr.root].as_mut().expect("module global");
            f(get_mut(root, path))
        }
    }

    fn block(&mut self, frame: &mut Frame, block: &Block) -> Flow {
        for statement in block.iter() {
            let flow = self.statement(frame, statement);
            if !matches!(flow, Flow::Next) {
                return flow;
            }
        }
        Flow::Next
    }

    fn statement(&mut self, frame: &mut Frame, statement: &Statement) -> Flow {
        match statement {
            Statement::Emit(range) => {
                for handle in range.clone() {
                    let value = self.compute(frame, handle);
                    frame.values[handle.index()] = Some(value);
                }
            }
            Statement::Block(inner) => return self.block(frame, inner),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let taken = if self.eval(frame, *condition).b() {
                    accept
                } else {
                    reject
                };
                return self.block(frame, taken);
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => loop {
                match self.block(frame, body) {
                    Flow::Break => break,
                    Flow::Return(v) => return Flow::Return(v),
                    Flow::Next | Flow::Continue => {}
                }
                match self.block(frame, continuing) {
                    Flow::Return(v) => return Flow::Return(v),
                    Flow::Break => break,
                    Flow::Next | Flow::Continue => {}
                }
                if let Some(condition) = break_if
                    && self.eval(frame, *condition).b()
                {
                    break;
                }
            },
            Statement::Break => return Flow::Break,
            Statement::Continue => return Flow::Continue,
            Statement::Return { value } => {
                return Flow::Return(value.map(|h| self.eval(frame, h)));
            }
            Statement::ControlBarrier(_) => self.barrier.wait(),
            Statement::MemoryBarrier(_) => {}
            Statement::Store { pointer, value } => {
                let ptr = self.eval(frame, *pointer).ptr();
                let value = self.eval(frame, *value);
                self.modify(frame, &ptr, |slot| std::mem::replace(slot, value));
            }
            Statement::Call {
                function,
                arguments,
                result,
            } => {
                let args = arguments.iter().map(|&a| self.eval(frame, a)).collect();
                let module = self.module;
                let value = self.call(&module.functions[*function], args);
                if let Some(result) = result {
                    let value = value.expect("call without a return value");
                    frame.values[result.index()] = Some(value);
                }
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                let ptr = self.eval(frame, *pointer).ptr();
                let operand = self.eval(frame, *value).u();
                let fun = *fun;
                let old = self.modify(frame, &ptr, |slot| {
                    let old = slot.u();
                    let new = match fun {
                        AtomicFunction::Add => old.wrapping_add(operand),
                        AtomicFunction::Subtract => old.wrapping_sub(operand),
                        AtomicFunction::InclusiveOr => old | operand,
                        AtomicFunction::And => old & operand,
                        AtomicFunction::Max => old.max(operand),
                        AtomicFunction::Min => old.min(operand),
                        other => panic!("unsupported atomic {other:?}"),
                    };
                    std::mem::replace(slot, Val::U(new))
                });
                if let Some(result) = result {
                    frame.values[result.index()] = Some(old);
                }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                let ptr = self.eval(frame, *pointer).ptr();
                self.barrier.wait();
                let value = self.read(frame, &ptr);
                self.barrier.wait();
                frame.values[result.index()] = Some(value);
            }
            other => panic!("unsupported statement {other:?}"),
        }
        Flow::Next
    }

    #[inline]
    fn eval(&mut self, frame: &mut Frame, handle: Handle<Expression>) -> Val {
        if let Some(ref value) = frame.values[handle.index()] {
            return value.clone();
        }
        self.compute(frame, handle)
    }

    fn compute(&mut self, frame: &mut Frame, handle: Handle<Expression>) -> Val {
        let function = frame.function;
        match &function.expressions[handle] {
            Expression::Literal(l) => literal(*l),
            Expression::Constant(c) => eval_const(self.module, self.module.constants[*c].init),
            Expression::ZeroValue(ty) => zero(self.module, *ty),
            Expression::Compose { components, .. } => {
                Val::C(components.iter().map(|&h| self.eval(frame, h)).collect())
            }
            Expression::Splat { size, value } => {
                Val::C(vec![self.eval(frame, *value); *size as usize])
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let v = self.eval(frame, *vector);
                Val::C(
                    pattern[..*size as usize]
                        .iter()
                        .map(|c| v.comps()[*c as usize].clone())
                        .collect(),
                )
            }
            Expression::AccessIndex { base, index } => {
                let base = self.eval(frame, *base);
                access(base, *index as usize)
            }
            Expression::Access { base, index } => {
                let base = self.eval(frame, *base);
                let index = self.eval(frame, *index).index();
                access(base, index)
            }
            Expression::Load { pointer } => {
                let ptr = self.eval(frame, *pointer).ptr();
                self.read(frame, &ptr)
            }
            Expression::Unary { op, expr } => {
                let v = self.eval(frame, *expr);
                let op = *op;
                map1(&v, |x| unary(op, x))
            }
            Expression::Binary { op, left, right } => {
                let l = self.eval(frame, *left);
                let r = self.eval(frame, *right);
                let op = *op;
                map2(&l, &r, |a, b| binary(op, a, b))
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let c = self.eval(frame, *condition);
                let a = self.eval(frame, *accept);
                let r = self.eval(frame, *reject);
                match c {
                    Val::B(true) => a,
                    Val::B(false) => r,
                    Val::C(cs) => Val::C(
                        cs.iter()
                            .enumerate()
                            .map(|(i, c)| {
                                if c.b() {
                                    a.comps()[i].clone()
                                } else {
                                    r.comps()[i].clone()
                                }
                            })
                            .collect(),
                    ),
                    other => panic!("bad select condition {other:?}"),
                }
            }
            Expression::Math { fun, arg, arg1, .. } => {
                let a = self.eval(frame, *arg);
                let b = arg1.map(|h| self.eval(frame, h));
                math(*fun, &a, b.as_ref())
            }
            Expression::As {
                expr,
                kind,
                convert,
            } => {
                let v = self.eval(frame, *expr);
                let kind = *kind;
                let is_convert = convert.is_some();
                map1(&v, |x| cast(x, kind, is_convert))
            }
            Expression::Relational { fun, argument } => {
                let v = self.eval(frame, *argument);
                let mut bools = v.comps().iter().map(Val::b);
                Val::B(match fun {
                    RelationalFunction::All => bools.all(|b| b),
                    RelationalFunction::Any => bools.any(|b| b),
                    other => panic!("unsupported relational {other:?}"),
                })
            }
            Expression::FunctionArgument(i) => frame.args[*i as usize].clone(),
            Expression::GlobalVariable(g) => Val::P(Ptr::new(true, g.index())),
            Expression::LocalVariable(l) => Val::P(Ptr::new(false, l.index())),
            Expression::ArrayLength(_) => Val::U(RUNTIME_ARRAY_LEN as u32),
            other => panic!("unsupported or not-yet-produced expression {other:?}"),
        }
    }
}

#[inline]
fn access(base: Val, index: usize) -> Val {
    match base {
        Val::P(mut p) => {
            p.push(index);
            Val::P(p)
        }
        Val::C(c) => c[index].clone(),
        other => panic!("cannot index {other:?}"),
    }
}

#[inline]
fn map1(v: &Val, f: impl Fn(&Val) -> Val) -> Val {
    match v {
        Val::C(c) => Val::C(c.iter().map(f).collect()),
        scalar => f(scalar),
    }
}

#[inline]
fn map2(a: &Val, b: &Val, f: impl Fn(&Val, &Val) -> Val) -> Val {
    match (a, b) {
        (Val::C(x), Val::C(y)) => Val::C(x.iter().zip(y).map(|(p, q)| f(p, q)).collect()),
        (Val::C(x), s) => Val::C(x.iter().map(|p| f(p, s)).collect()),
        (s, Val::C(y)) => Val::C(y.iter().map(|q| f(s, q)).collect()),
        (p, q) => f(p, q),
    }
}

fn unary(op: UnaryOperator, v: &Val) -> Val {
    match (op, v) {
        (UnaryOperator::Negate, Val::I(x)) => Val::I(x.wrapping_neg()),
        (UnaryOperator::Negate, Val::F(x)) => Val::F(-x),
        (UnaryOperator::LogicalNot, Val::B(x)) => Val::B(!x),
        (UnaryOperator::BitwiseNot, Val::U(x)) => Val::U(!x),
        (UnaryOperator::BitwiseNot, Val::I(x)) => Val::I(!x),
        other => panic!("unsupported unary {other:?}"),
    }
}

/// WGSL scalar semantics: wrapping integer arithmetic, shift amounts modulo 32.
fn binary(op: BinaryOperator, a: &Val, b: &Val) -> Val {
    use BinaryOperator as Op;
    match (a, b) {
        (Val::U(x), Val::U(y)) => {
            let (x, y) = (*x, *y);
            match op {
                Op::Add => Val::U(x.wrapping_add(y)),
                Op::Subtract => Val::U(x.wrapping_sub(y)),
                Op::Multiply => Val::U(x.wrapping_mul(y)),
                Op::Divide => Val::U(x.checked_div(y).unwrap_or(x)),
                Op::Modulo => Val::U(if y == 0 { 0 } else { x % y }),
                Op::And => Val::U(x & y),
                Op::InclusiveOr => Val::U(x | y),
                Op::ExclusiveOr => Val::U(x ^ y),
                Op::ShiftLeft => Val::U(x.wrapping_shl(y)),
                Op::ShiftRight => Val::U(x.wrapping_shr(y)),
                Op::Equal => Val::B(x == y),
                Op::NotEqual => Val::B(x != y),
                Op::Less => Val::B(x < y),
                Op::LessEqual => Val::B(x <= y),
                Op::Greater => Val::B(x > y),
                Op::GreaterEqual => Val::B(x >= y),
                other => panic!("unsupported u32 op {other:?}"),
            }
        }
        (Val::I(x), Val::U(y)) if matches!(op, Op::ShiftLeft | Op::ShiftRight) => {
            if op == Op::ShiftLeft {
                Val::I(x.wrapping_shl(*y))
            } else {
                Val::I(x.wrapping_shr(*y))
            }
        }
        (Val::I(x), Val::I(y)) => {
            let (x, y) = (*x, *y);
            match op {
                Op::Add => Val::I(x.wrapping_add(y)),
                Op::Subtract => Val::I(x.wrapping_sub(y)),
                Op::Multiply => Val::I(x.wrapping_mul(y)),
                Op::Divide => Val::I(if y == 0 { x } else { x.wrapping_div(y) }),
                Op::Modulo => Val::I(if y == 0 { 0 } else { x.wrapping_rem(y) }),
                Op::And => Val::I(x & y),
                Op::InclusiveOr => Val::I(x | y),
                Op::ExclusiveOr => Val::I(x ^ y),
                Op::Equal => Val::B(x == y),
                Op::NotEqual => Val::B(x != y),
                Op::Less => Val::B(x < y),
                Op::LessEqual => Val::B(x <= y),
                Op::Greater => Val::B(x > y),
                Op::GreaterEqual => Val::B(x >= y),
                other => panic!("unsupported i32 op {other:?}"),
            }
        }
        (Val::F(x), Val::F(y)) => {
            let (x, y) = (*x, *y);
            match op {
                Op::Add => Val::F(x + y),
                Op::Subtract => Val::F(x - y),
                Op::Multiply => Val::F(x * y),
                Op::Divide => Val::F(x / y),
                Op::Equal => Val::B(x == y),
                Op::NotEqual => Val::B(x != y),
                Op::Less => Val::B(x < y),
                Op::LessEqual => Val::B(x <= y),
                Op::Greater => Val::B(x > y),
                Op::GreaterEqual => Val::B(x >= y),
                other => panic!("unsupported f32 op {other:?}"),
            }
        }
        (Val::B(x), Val::B(y)) => {
            let (x, y) = (*x, *y);
            match op {
                Op::LogicalAnd | Op::And => Val::B(x && y),
                Op::LogicalOr | Op::InclusiveOr => Val::B(x || y),
                Op::Equal => Val::B(x == y),
                Op::NotEqual | Op::ExclusiveOr => Val::B(x != y),
                other => panic!("unsupported bool op {other:?}"),
            }
        }
        other => panic!("unsupported operands {other:?}"),
    }
}

fn math(fun: MathFunction, a: &Val, b: Option<&Val>) -> Val {
    match fun {
        MathFunction::Min | MathFunction::Max => {
            let min = fun == MathFunction::Min;
            map2(a, b.expect("binary math"), |x, y| match (x, y) {
                (Val::U(p), Val::U(q)) => Val::U(if min { *p.min(q) } else { *p.max(q) }),
                (Val::I(p), Val::I(q)) => Val::I(if min { *p.min(q) } else { *p.max(q) }),
                (Val::F(p), Val::F(q)) => Val::F(if min { p.min(*q) } else { p.max(*q) }),
                other => panic!("unsupported min/max {other:?}"),
            })
        }
        MathFunction::CountOneBits => map1(a, |x| Val::U(x.u().count_ones())),
        MathFunction::CountLeadingZeros => map1(a, |x| Val::U(x.u().leading_zeros())),
        MathFunction::FirstTrailingBit => map1(a, |x| {
            let v = x.u();
            Val::U(if v == 0 { u32::MAX } else { v.trailing_zeros() })
        }),
        MathFunction::FirstLeadingBit => map1(a, |x| {
            let v = x.u();
            Val::U(if v == 0 {
                u32::MAX
            } else {
                31 - v.leading_zeros()
            })
        }),
        MathFunction::Dot => {
            let b = b.expect("dot");
            Val::F(
                a.comps()
                    .iter()
                    .zip(b.comps())
                    .map(|(x, y)| match (x, y) {
                        (Val::F(p), Val::F(q)) => p * q,
                        other => panic!("unsupported dot {other:?}"),
                    })
                    .sum(),
            )
        }
        other => panic!("unsupported math {other:?}"),
    }
}

fn cast(v: &Val, kind: ScalarKind, convert: bool) -> Val {
    match (v, kind, convert) {
        (Val::U(x), ScalarKind::Uint, _) => Val::U(*x),
        (Val::I(x), ScalarKind::Sint, _) => Val::I(*x),
        (Val::F(x), ScalarKind::Float, _) => Val::F(*x),
        (Val::B(x), ScalarKind::Bool, _) => Val::B(*x),
        (Val::U(x), ScalarKind::Sint, _) => Val::I(*x as i32),
        (Val::I(x), ScalarKind::Uint, _) => Val::U(*x as u32),
        (Val::U(x), ScalarKind::Float, true) => Val::F(*x as f32),
        (Val::I(x), ScalarKind::Float, true) => Val::F(*x as f32),
        (Val::F(x), ScalarKind::Uint, true) => Val::U(*x as u32),
        (Val::F(x), ScalarKind::Sint, true) => Val::I(*x as i32),
        (Val::U(x), ScalarKind::Float, false) => Val::F(f32::from_bits(*x)),
        (Val::I(x), ScalarKind::Float, false) => Val::F(f32::from_bits(*x as u32)),
        (Val::F(x), ScalarKind::Uint, false) => Val::U(x.to_bits()),
        (Val::F(x), ScalarKind::Sint, false) => Val::I(x.to_bits() as i32),
        (Val::B(x), ScalarKind::Uint, true) => Val::U(u32::from(*x)),
        (Val::U(x), ScalarKind::Bool, true) => Val::B(*x != 0),
        other => panic!("unsupported cast {other:?}"),
    }
}

struct InvocationIds {
    local: [u32; 3],
    local_index: u32,
    workgroup: [u32; 3],
    size: [u32; 3],
    count: [u32; 3],
}

fn builtin_value(builtin: BuiltIn, ids: &InvocationIds) -> Val {
    let vec3 = |v: [u32; 3]| Val::C(v.iter().map(|&x| Val::U(x)).collect());
    match builtin {
        BuiltIn::LocalInvocationIndex => Val::U(ids.local_index),
        BuiltIn::LocalInvocationId => vec3(ids.local),
        BuiltIn::WorkGroupId => vec3(ids.workgroup),
        BuiltIn::NumWorkGroups => vec3(ids.count),
        BuiltIn::GlobalInvocationId => vec3([
            ids.workgroup[0] * ids.size[0] + ids.local[0],
            ids.workgroup[1] * ids.size[1] + ids.local[1],
            ids.workgroup[2] * ids.size[2] + ids.local[2],
        ]),
        other => panic!("unsupported entry built-in {other:?}"),
    }
}

/// Run compute entry point `entry` over `workgroups` (workgroups sequentially, one thread
/// per invocation, workgroup memory zeroed per workgroup).
pub fn run_compute(module: &Module, memory: &Memory, entry: &str, workgroups: [u32; 3]) {
    let ep = module
        .entry_points
        .iter()
        .find(|ep| ep.name == entry)
        .unwrap_or_else(|| panic!("no entry point {entry}"));
    let size = ep.workgroup_size;
    let total = size[0] * size[1] * size[2];
    for wz in 0..workgroups[2] {
        for wy in 0..workgroups[1] {
            for wx in 0..workgroups[0] {
                memory.reset_workgroup(module);
                let barrier = TestBarrier::new(total as usize);
                std::thread::scope(|scope| {
                    for local_index in 0..total {
                        let barrier = &barrier;
                        scope.spawn(move || {
                            let _guard = PoisonOnPanic(barrier);
                            let ids = InvocationIds {
                                local: [
                                    local_index % size[0],
                                    (local_index / size[0]) % size[1],
                                    local_index / (size[0] * size[1]),
                                ],
                                local_index,
                                workgroup: [wx, wy, wz],
                                size,
                                count: workgroups,
                            };
                            let args = ep
                                .function
                                .arguments
                                .iter()
                                .map(|arg| match &arg.binding {
                                    Some(Binding::BuiltIn(b)) => builtin_value(*b, &ids),
                                    _ => match &module.types[arg.ty].inner {
                                        TypeInner::Struct { members, .. } => Val::C(
                                            members
                                                .iter()
                                                .map(|m| match &m.binding {
                                                    Some(Binding::BuiltIn(b)) => {
                                                        builtin_value(*b, &ids)
                                                    }
                                                    other => panic!("binding {other:?}"),
                                                })
                                                .collect(),
                                        ),
                                        other => panic!("unsupported argument {other:?}"),
                                    },
                                })
                                .collect();
                            let mut invocation = Invocation::new(module, memory, barrier);
                            invocation.call(&ep.function, args);
                        });
                    }
                });
            }
        }
    }
}

/// Call a non-entry function by name in a single invocation.
pub fn call_function(module: &Module, name: &str, args: Vec<Val>) -> Val {
    let function = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some(name))
        .map(|(_, f)| f)
        .unwrap_or_else(|| panic!("no function {name}"));
    let memory = Memory::new(module);
    let barrier = TestBarrier::new(1);
    let mut invocation = Invocation::new(module, &memory, &barrier);
    invocation
        .call(function, args)
        .expect("function returned no value")
}

/// Value of the first global in `space` (for modules whose globals are unnamed).
pub fn first_global_in(memory: &Memory, module: &Module, space: AddressSpace) -> Val {
    let index = module
        .global_variables
        .iter()
        .find(|(_, g)| g.space == space)
        .map(|(h, _)| h.index())
        .expect("no global in that address space");
    memory.lock()[index]
        .as_ref()
        .expect("module global")
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptr_inline_and_overflow_paths_preserve_exact_indices() {
        let mut p = Ptr::new(true, 3);
        assert_eq!(p.path(), &[]);
        for idx in 0..6 {
            p.push(idx * 2);
        }
        assert_eq!(p.path(), &[0, 2, 4, 6, 8, 10]);
        assert!(p.overflow.is_some());
    }

    #[test]
    fn interp_executes_private_workgroup_and_nested_struct_paths() {
        let wgsl = r#"
struct Inner { v: array<u32, 2> }
struct Mid { inner: array<Inner, 2> }
struct Outer { mid: array<Mid, 2> }
@group(0) @binding(0) var<storage, read_write> out_buf: array<Outer, 2>;
var<private> priv_seed: u32 = 7u;

@compute @workgroup_size(2, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    priv_seed = priv_seed + lid;
    out_buf[lid].mid[1].inner[1].v[1] = priv_seed;
}
"#;
        let module = naga::front::wgsl::parse_str(wgsl).expect("parse wgsl");
        let memory = Memory::new(&module);
        run_compute(&module, &memory, "main", [1, 1, 1]);
        let out = memory.get(&module, "out_buf");
        assert_eq!(get(&out, &[0, 0, 1, 0, 1, 0, 1]).u(), 7);
        assert_eq!(get(&out, &[1, 0, 1, 0, 1, 0, 1]).u(), 8);
    }
}

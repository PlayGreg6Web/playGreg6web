//! Loop-Invariant Code Motion (LICM) for pure ALU, bitcasts, and safe Uniform loads (`#2419`).
//!
//! Inspects `Statement::Loop { body, continuing, break_if }`, identifies pure, total,
//! side-effect-free expressions in `body` whose operands are all loop-invariant (defined before
//! the loop or already hoisted, never depending on any `LocalVariable` written in `body` or
//! `continuing`), plus constant-indexed statically-in-bounds `AddressSpace::Uniform` loads, and
//! hoists them into a contiguous `Statement::Emit` immediately before the `Statement::Loop` while
//! preserving strict Naga expression arena topological order.
//!
//! Never hoists `Derivative`, `Subgroup*`, `ImageSample*`, `ImageLoad`, `ImageQuery`, `Atomic`,
//! `Call`, `RayQuery*`, `Cooperative*`, mutable/runtime-sized `Load`s, or unguarded `Div`/`Mod`.

use std::collections::{HashMap, HashSet};

use naga::{
    AddressSpace, Arena, ArraySize, BinaryOperator, Block, Expression, Function, Handle, Literal,
    LocalVariable, MathFunction, Module, RayQueryFunction, Statement, SwitchCase, TypeInner,
};

use super::hoist::push_contiguous_emits;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, is_emittable_expr, remap_block_exprs,
    remap_expr_children, visit_expr_children,
};
use super::type_infer::infer_all_expr_types;
use super::{ModuleContext, compute_func_barrier_or_uniform_flags, compute_pure_const_helpers};

/// Maximum outer passes per function to bubble invariants out of nested loops.
const MAX_NESTED_LOOP_PASSES: usize = 4;

/// Sanitized counters for [`hoist_function_loop_invariants`] / [`hoist_module_loop_invariants`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LicmStats {
    pub pure_exprs_hoisted: usize,
    pub uniform_loads_hoisted: usize,
}

impl LicmStats {
    pub const fn total_changes(&self) -> usize { self.pure_exprs_hoisted + self.uniform_loads_hoisted }
    pub const fn is_zero(&self) -> bool { self.total_changes() == 0 }
    pub fn merge_from(&mut self, other: Self) {
        self.pure_exprs_hoisted += other.pure_exprs_hoisted;
        self.uniform_loads_hoisted += other.uniform_loads_hoisted;
    }
}

#[inline]
fn is_pre_emitted(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_) | Expression::Constant(_) | Expression::Override(_)
            | Expression::ZeroValue(_) | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_) | Expression::LocalVariable(_)
    )
}

#[inline]
fn stmt_result_handle(stmt: &Statement) -> Option<Handle<Expression>> {
    match stmt {
        Statement::Call { result: Some(r), .. }
        | Statement::Atomic { result: Some(r), .. }
        | Statement::WorkGroupUniformLoad { result: r, .. }
        | Statement::SubgroupBallot { result: r, .. }
        | Statement::SubgroupCollectiveOperation { result: r, .. }
        | Statement::SubgroupGather { result: r, .. }
        | Statement::RayQuery { fun: RayQueryFunction::Proceed { result: r }, .. } => Some(*r),
        _ => None,
    }
}

#[inline]
fn is_safe_nonzero_divisor(exprs: &Arena<Expression>, h: Handle<Expression>) -> bool {
    let ok_lit = |lit: &Literal| match *lit {
        Literal::U32(k) => k != 0,
        Literal::I32(k) => k != 0 && k != -1,
        Literal::U64(k) => k != 0,
        Literal::I64(k) => k != 0 && k != -1,
        Literal::F32(f) => f.is_finite() && f != 0.0,
        Literal::F64(f) => f.is_finite() && f != 0.0,
        _ => false,
    };
    match &exprs[h] {
        Expression::Literal(l) => ok_lit(l),
        Expression::Splat { value, .. } => matches!(&exprs[*value], Expression::Literal(l) if ok_lit(l)),
        _ => false,
    }
}

#[inline]
fn is_pure_total_math_fn(fun: MathFunction) -> bool {
    use MathFunction as M;
    matches!(
        fun,
        M::Abs | M::Min | M::Max | M::Clamp | M::Saturate | M::Sign | M::Floor | M::Ceil
            | M::Round | M::Trunc | M::Fract | M::Fma | M::Mix | M::Step | M::SmoothStep
            | M::Sin | M::Cos | M::Tan | M::Exp | M::Exp2 | M::Sqrt | M::InverseSqrt
            | M::Dot | M::Cross | M::Length | M::Distance | M::Normalize | M::FaceForward
            | M::Reflect | M::Refract | M::Transpose | M::Determinant
            | M::CountTrailingZeros | M::CountLeadingZeros | M::CountOneBits | M::ReverseBits
            | M::ExtractBits | M::InsertBits | M::FirstTrailingBit | M::FirstLeadingBit
            | M::Pack4x8snorm | M::Pack4x8unorm | M::Pack2x16snorm | M::Pack2x16unorm
            | M::Pack2x16float | M::Pack4xI8 | M::Pack4xU8 | M::Pack4xI8Clamp | M::Pack4xU8Clamp
            | M::Unpack4x8snorm | M::Unpack4x8unorm | M::Unpack2x16snorm | M::Unpack2x16unorm
            | M::Unpack2x16float | M::Unpack4xI8 | M::Unpack4xU8 | M::QuantizeToF16
    )
}

/// Validates that `ptr` is a constant-indexed chain rooted at a statically-sized
/// `AddressSpace::Uniform` global with every index strictly in bounds, returning intermediate
/// emittable pointer handles (root-to-leaf) needed to hoist `Load(ptr)`.
fn validate_safe_uniform_ptr(
    ctx: &ModuleContext<'_>,
    func: &Function,
    ptr: Handle<Expression>,
    in_body: &[bool],
    avail: &[bool],
) -> Option<Vec<Handle<Expression>>> {
    let (mut cur, mut steps, mut root_global) = (ptr, Vec::new(), None);
    for _ in 0..16 {
        match func.expressions[cur] {
            Expression::GlobalVariable(g) => {
                if ctx.global_variables[g].space == AddressSpace::Uniform {
                    root_global = Some(g);
                }
                break;
            }
            Expression::AccessIndex { base, index } => {
                let need = if avail[cur.index()] { None } else if in_body[cur.index()] { Some(cur) } else { return None };
                steps.push((index, need));
                cur = base;
            }
            Expression::Access { base, index } => {
                let idx_u32 = match func.expressions[index] {
                    Expression::Literal(Literal::U32(k)) => k,
                    Expression::Literal(Literal::I32(k)) if k >= 0 => k as u32,
                    _ => return None,
                };
                let need = if avail[cur.index()] { None } else if in_body[cur.index()] { Some(cur) } else { return None };
                steps.push((idx_u32, need));
                cur = base;
            }
            _ => return None,
        }
    }
    let g = root_global?;
    steps.reverse();

    let (mut cur_ty, mut hoist_ptrs) = (ctx.global_variables[g].ty, Vec::new());
    for (idx, need) in steps {
        match &ctx.types[cur_ty].inner {
            TypeInner::Struct { members, .. } => cur_ty = members.get(idx as usize)?.ty,
            TypeInner::Array { base, size: ArraySize::Constant(n), .. } if idx < n.get() => cur_ty = *base,
            TypeInner::Vector { size, .. } if idx < *size as u32 => {}
            TypeInner::Matrix { columns, .. } if idx < *columns as u32 => {}
            _ => return None,
        }
        if let Some(h) = need {
            hoist_ptrs.push(h);
        }
    }
    Some(hoist_ptrs)
}

fn collect_written_locals(block: &Block, origins: &[Option<Handle<LocalVariable>>], written: &mut HashSet<Handle<LocalVariable>>) {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, .. } => { if let Some(lv) = origins[pointer.index()] { written.insert(lv); } }
            Statement::Block(b) => collect_written_locals(b, origins, written),
            Statement::If { accept, reject, .. } => {
                collect_written_locals(accept, origins, written);
                collect_written_locals(reject, origins, written);
            }
            Statement::Switch { cases, .. } => cases.iter().for_each(|c| collect_written_locals(&c.body, origins, written)),
            Statement::Loop { body, continuing, .. } => {
                collect_written_locals(body, origins, written);
                collect_written_locals(continuing, origins, written);
            }
            _ => {}
        }
    }
}

/// Collect emitted handles inside `body` (skipping nested `Loop`s so each hoisted expr has one owner).
fn collect_direct_body_emits(block: &Block, out: &mut Vec<Handle<Expression>>) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(r) => out.extend(r.clone()),
            Statement::Block(b) => collect_direct_body_emits(b, out),
            Statement::If { accept, reject, .. } => {
                collect_direct_body_emits(accept, out);
                collect_direct_body_emits(reject, out);
            }
            Statement::Switch { cases, .. } => cases.iter().for_each(|c| collect_direct_body_emits(&c.body, out)),
            _ => {}
        }
    }
}

struct LicmPlanner<'a> {
    ctx: &'a ModuleContext<'a>,
    func: &'a Function,
    origins: &'a [Option<Handle<LocalVariable>>],
    escaped: &'a HashSet<Handle<LocalVariable>>,
    is_ptr_expr: &'a [bool],
    in_scope: Vec<bool>,
    scope_stack: Vec<Handle<Expression>>,
    next_loop_id: usize,
    plans: HashMap<usize, Vec<Handle<Expression>>>,
    global_hoisted: Vec<bool>,
    stats: LicmStats,
}

impl LicmPlanner<'_> {
    fn pop_scope(&mut self, base: usize) {
        while self.scope_stack.len() > base {
            if let Some(h) = self.scope_stack.pop() {
                self.in_scope[h.index()] = false;
            }
        }
    }

    fn plan_loop(
        &mut self,
        loop_id: usize,
        body: &Block,
        continuing: &Block,
        break_if: Option<Handle<Expression>>,
    ) {
        // Hoisting out of a one-shot breakable block saves zero dynamic work and bloats VGPR live
        // ranges across earlier branches.
        if super::oneshot_loop_opt::is_one_shot_loop(body, continuing, break_if) {
            return;
        }

        let mut written = HashSet::new();
        collect_written_locals(body, self.origins, &mut written);
        collect_written_locals(continuing, self.origins, &mut written);

        let mut body_emits = Vec::new();
        collect_direct_body_emits(body, &mut body_emits);
        if body_emits.is_empty() {
            return;
        }
        let n = self.func.expressions.len();
        let mut in_body = vec![false; n];
        body_emits.iter().for_each(|h| in_body[h.index()] = true);

        let mut avail = self.in_scope.clone();
        let mut hoisted: Vec<Handle<Expression>> = Vec::new();
        let mut in_hoisted = vec![false; n];

        let mark_hoist = |h: Handle<Expression>, avail: &mut [bool], in_h: &mut [bool], list: &mut Vec<Handle<Expression>>| {
            if !in_h[h.index()] && !self.global_hoisted[h.index()] {
                in_h[h.index()] = true;
                avail[h.index()] = true;
                list.push(h);
            }
        };

        for &h in &body_emits {
            if in_hoisted[h.index()] || self.global_hoisted[h.index()] {
                continue;
            }
            let expr = &self.func.expressions[h];
            if !is_emittable_expr(expr) {
                continue;
            }
            let mut all_avail = true;
            visit_expr_children(expr, |c| all_avail &= avail[c.index()]);

            match expr {
                Expression::Load { pointer } => {
                    if let Expression::LocalVariable(lv) = self.func.expressions[*pointer]
                        && !self.escaped.contains(&lv)
                        && !written.contains(&lv)
                    {
                        mark_hoist(h, &mut avail, &mut in_hoisted, &mut hoisted);
                        self.stats.pure_exprs_hoisted += 1;
                    } else if let Some(ptr_steps) =
                        validate_safe_uniform_ptr(self.ctx, self.func, *pointer, &in_body, &avail)
                    {
                        for ph in ptr_steps {
                            mark_hoist(ph, &mut avail, &mut in_hoisted, &mut hoisted);
                        }
                        mark_hoist(h, &mut avail, &mut in_hoisted, &mut hoisted);
                        self.stats.uniform_loads_hoisted += 1;
                    }
                }
                _ if !all_avail => {}
                Expression::Binary { op, right, .. }
                    if !matches!(op, BinaryOperator::Divide | BinaryOperator::Modulo)
                        || is_safe_nonzero_divisor(&self.func.expressions, *right) =>
                {
                    mark_hoist(h, &mut avail, &mut in_hoisted, &mut hoisted);
                    self.stats.pure_exprs_hoisted += 1;
                }
                Expression::Unary { .. }
                | Expression::As { .. }
                | Expression::Compose { .. }
                | Expression::Splat { .. }
                | Expression::Swizzle { .. }
                | Expression::Select { .. }
                | Expression::Relational { .. }
                | Expression::ArrayLength(_) => {
                    mark_hoist(h, &mut avail, &mut in_hoisted, &mut hoisted);
                    self.stats.pure_exprs_hoisted += 1;
                }
                Expression::AccessIndex { base, .. } if !self.is_ptr_expr[base.index()] => {
                    mark_hoist(h, &mut avail, &mut in_hoisted, &mut hoisted);
                    self.stats.pure_exprs_hoisted += 1;
                }
                Expression::Math { fun, .. } if is_pure_total_math_fn(*fun) => {
                    mark_hoist(h, &mut avail, &mut in_hoisted, &mut hoisted);
                    self.stats.pure_exprs_hoisted += 1;
                }
                _ => {}
            }
        }

        if !hoisted.is_empty() {
            hoisted.sort_by_key(|h| h.index());
            hoisted.dedup();
            hoisted.iter().for_each(|h| self.global_hoisted[h.index()] = true);
            self.plans.insert(loop_id, hoisted);
        }
    }

    fn walk_block(&mut self, block: &Block, mut continue_mark: Option<&mut Option<usize>>) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if !self.global_hoisted[h.index()] {
                            self.in_scope[h.index()] = true;
                            self.scope_stack.push(h);
                        }
                    }
                }
                Statement::Block(b) => {
                    let base = self.scope_stack.len();
                    self.walk_block(b, continue_mark.as_deref_mut());
                    self.pop_scope(base);
                }
                Statement::If { accept, reject, .. } => {
                    let base = self.scope_stack.len();
                    self.walk_block(accept, continue_mark.as_deref_mut());
                    self.pop_scope(base);
                    self.walk_block(reject, continue_mark.as_deref_mut());
                    self.pop_scope(base);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        let base = self.scope_stack.len();
                        self.walk_block(&c.body, continue_mark.as_deref_mut());
                        self.pop_scope(base);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let loop_id = self.next_loop_id;
                    self.next_loop_id += 1;
                    self.plan_loop(loop_id, body, continuing, *break_if);

                    let base = self.scope_stack.len();
                    if let Some(hoisted) = self.plans.get(&loop_id) {
                        for &h in hoisted {
                            self.in_scope[h.index()] = true;
                            self.scope_stack.push(h);
                        }
                    }
                    let mut first_cont: Option<usize> = None;
                    self.walk_block(body, Some(&mut first_cont));
                    if let Some(mark) = first_cont {
                        self.pop_scope(mark);
                    }
                    self.walk_block(continuing, None);
                    self.pop_scope(base);
                }
                Statement::Continue => {
                    if let Some(ref mut mark) = continue_mark && mark.is_none() {
                        **mark = Some(self.scope_stack.len());
                    }
                }
                other => {
                    if let Some(r) = stmt_result_handle(other) {
                        self.in_scope[r.index()] = true;
                        self.scope_stack.push(r);
                    }
                }
            }
        }
    }
}

struct ArenaRebuilder<'a> {
    old_exprs: &'a Arena<Expression>,
    new_exprs: Arena<Expression>,
    old_to_new: Vec<Option<Handle<Expression>>>,
    global_hoisted: &'a [bool],
    plans: &'a HashMap<usize, Vec<Handle<Expression>>>,
    next_loop_id: usize,
}

impl ArenaRebuilder<'_> {
    fn append_expr(&mut self, old_h: Handle<Expression>) -> Handle<Expression> {
        if let Some(nh) = self.old_to_new[old_h.index()] {
            return nh;
        }
        let mut cloned = self.old_exprs[old_h].clone();
        remap_expr_children(&mut cloned, |c| {
            self.old_to_new[c.index()].expect("LICM topological invariant: operand must be mapped")
        });
        let nh = self.new_exprs.append(cloned, self.old_exprs.get_span(old_h));
        self.old_to_new[old_h.index()] = Some(nh);
        nh
    }

    fn rebuild_block(&mut self, old_block: Block) -> Block {
        let mut new_block = Block::with_capacity(old_block.len());
        for (stmt, span) in old_block.span_into_iter() {
            match stmt {
                Statement::Emit(range) => {
                    let mut surviving = Vec::new();
                    for old_h in range {
                        if !self.global_hoisted[old_h.index()] {
                            let nh = self.append_expr(old_h);
                            if is_emittable_expr(&self.new_exprs[nh]) {
                                surviving.push(nh);
                            }
                        }
                    }
                    push_contiguous_emits(&mut new_block, &surviving);
                }
                Statement::Block(b) => {
                    let inner = self.rebuild_block(b);
                    new_block.push(Statement::Block(inner), span);
                }
                Statement::If { condition, accept, reject } => {
                    let cond = self.old_to_new[condition.index()].unwrap();
                    let (acc, rej) = (self.rebuild_block(accept), self.rebuild_block(reject));
                    new_block.push(Statement::If { condition: cond, accept: acc, reject: rej }, span);
                }
                Statement::Switch { selector, cases } => {
                    let sel = self.old_to_new[selector.index()].unwrap();
                    let cases: Vec<SwitchCase> = cases
                        .into_iter()
                        .map(|mut c| { c.body = self.rebuild_block(c.body); c })
                        .collect();
                    new_block.push(Statement::Switch { selector: sel, cases }, span);
                }
                Statement::Loop { body, continuing, break_if } => {
                    let loop_id = self.next_loop_id;
                    self.next_loop_id += 1;
                    if let Some(hoist_list) = self.plans.get(&loop_id) {
                        let hoisted_new: Vec<Handle<Expression>> =
                            hoist_list.iter().map(|&oh| self.append_expr(oh)).collect();
                        push_contiguous_emits(&mut new_block, &hoisted_new);
                    }
                    let (body, continuing) = (self.rebuild_block(body), self.rebuild_block(continuing));
                    let break_if = break_if.map(|c| self.old_to_new[c.index()].unwrap());
                    new_block.push(Statement::Loop { body, continuing, break_if }, span);
                }
                other => {
                    if let Some(r) = stmt_result_handle(&other) {
                        self.append_expr(r);
                    }
                    let mut tmp = Block::with_capacity(1);
                    tmp.push(other, span);
                    remap_block_exprs(&mut tmp, true, &|h| self.old_to_new[h.index()].unwrap());
                    if let Some((s, sp)) = tmp.span_into_iter().next() {
                        new_block.push(s, sp);
                    }
                }
            }
        }
        new_block
    }
}

fn run_single_licm_pass(ctx: &ModuleContext<'_>, func: &mut Function) -> LicmStats {
    let n = func.expressions.len();
    if n == 0 || func.body.is_empty() {
        return LicmStats::default();
    }
    let origins = compute_local_ptr_origins(func);
    let escaped = compute_escaped_locals(func, &origins);
    let inferred = infer_all_expr_types(ctx, func);
    let is_ptr_expr: Vec<bool> = inferred
        .iter()
        .map(|t| matches!(t, Some(TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. })))
        .collect();

    let mut in_scope = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        if is_pre_emitted(expr) {
            in_scope[h.index()] = true;
        }
    }

    let mut planner = LicmPlanner {
        ctx,
        func,
        origins: &origins,
        escaped: &escaped,
        is_ptr_expr: &is_ptr_expr,
        in_scope,
        scope_stack: Vec::new(),
        next_loop_id: 0,
        plans: HashMap::new(),
        global_hoisted: vec![false; n],
        stats: LicmStats::default(),
    };
    planner.walk_block(&func.body, None);
    if planner.plans.is_empty() {
        return LicmStats::default();
    }

    let (stats, plans, global_hoisted) = (planner.stats, planner.plans, planner.global_hoisted);
    let old_body = std::mem::take(&mut func.body);
    let mut rebuilder = ArenaRebuilder {
        old_exprs: &func.expressions,
        new_exprs: Arena::new(),
        old_to_new: vec![None; n],
        global_hoisted: &global_hoisted,
        plans: &plans,
        next_loop_id: 0,
    };
    for (old_h, expr) in func.expressions.iter() {
        if is_pre_emitted(expr) {
            rebuilder.append_expr(old_h);
        }
    }
    let new_body = rebuilder.rebuild_block(old_body);
    for (old_h, _) in func.expressions.iter() {
        if rebuilder.old_to_new[old_h.index()].is_none() {
            rebuilder.append_expr(old_h);
        }
    }
    let flat_map: Vec<Handle<Expression>> =
        rebuilder.old_to_new.into_iter().map(Option::unwrap).collect();
    let new_exprs = rebuilder.new_exprs;

    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = flat_map[init_h.index()];
        }
    }
    for (old_h, name) in std::mem::take(&mut func.named_expressions) {
        let new_h = flat_map[old_h.index()];
        if is_emittable_expr(&new_exprs[new_h]) {
            func.named_expressions.insert(new_h, name);
        }
    }
    func.expressions = new_exprs;
    func.body = new_body;
    stats
}

/// Hoist loop-invariant pure expressions and safe constant-indexed `Uniform` loads in `func`.
pub(super) fn hoist_loop_invariant_code_with_ctx(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
) -> LicmStats {
    let mut total = LicmStats::default();
    for _ in 0..MAX_NESTED_LOOP_PASSES {
        let pass = run_single_licm_pass(ctx, func);
        if pass.is_zero() {
            break;
        }
        total.merge_from(pass);
    }
    total
}

fn build_module_tables(module: &Module) -> (Vec<Option<Handle<naga::Type>>>, Vec<bool>, Vec<bool>) {
    let ret_tys = module.functions.iter().map(|(_, f)| f.result.as_ref().map(|r| r.ty)).collect();
    (ret_tys, compute_pure_const_helpers(module), compute_func_barrier_or_uniform_flags(module))
}

macro_rules! licm_ctx {
    ($m:expr, $ret:expr, $pure:expr, $bar:expr) => {
        ModuleContext {
            types: &$m.types, constants: &$m.constants, overrides: &$m.overrides,
            global_variables: &$m.global_variables, func_ret_types: $ret,
            pure_const_helpers: $pure, func_has_barrier_or_uniform_op: $bar,
            u32_ty: None, f32_ty: None,
        }
    };
}

/// Hoist loop-invariant expressions in a single [`Function`].
pub fn hoist_function_loop_invariants(module: &Module, func: &mut Function) -> LicmStats {
    let (ret_tys, pure_helpers, barriers) = build_module_tables(module);
    let ctx = licm_ctx!(module, &ret_tys, &pure_helpers, &barriers);
    hoist_loop_invariant_code_with_ctx(&ctx, func)
}

/// Hoist loop-invariant expressions across every entry point and helper function in `module`.
pub fn hoist_module_loop_invariants(module: &mut Module) -> LicmStats {
    let (ret_tys, pure_helpers, barriers) = build_module_tables(module);
    let mut total = LicmStats::default();
    for ep in &mut module.entry_points {
        let ctx = licm_ctx!(module, &ret_tys, &pure_helpers, &barriers);
        total.merge_from(hoist_loop_invariant_code_with_ctx(&ctx, &mut ep.function));
    }
    let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        let ctx = licm_ctx!(module, &ret_tys, &pure_helpers, &barriers);
        total.merge_from(hoist_loop_invariant_code_with_ctx(&ctx, &mut module.functions[fh]));
    }
    total
}

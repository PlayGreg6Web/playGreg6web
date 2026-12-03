//! Transitive dead-read, dead-expression, and dead-local-store pruning for Naga IR.

use naga::{
    Arena, Block, Expression, FastIndexMap, Function, Handle, Literal, LocalVariable, Module,
    Range, Span, Statement, SwitchValue,
};

use super::{is_pre_emitted_expr, remap_block_with_emit, remap_expr_handles};

// Transitive dead-read / dead-expression / dead-local-store pruning
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn visit_expr_children_bp(expr: &Expression, mut f: impl FnMut(Handle<Expression>)) {
    match expr {
        Expression::Access { base, index } => {
            f(*base);
            f(*index);
        }
        Expression::AccessIndex { base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. }
        | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::Derivative { expr: base, .. }
        | Expression::Relational { argument: base, .. }
        | Expression::ArrayLength(base)
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => {
            f(*base);
        }
        Expression::Compose { components, .. } => {
            for &c in components {
                f(c);
            }
        }
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            f(*image);
            f(*sampler);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(o) = *offset {
                f(o);
            }
            match *level {
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => f(e),
                naga::SampleLevel::Gradient { x, y } => {
                    f(x);
                    f(y);
                }
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
            }
            if let Some(d) = *depth_ref {
                f(d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(s) = *sample {
                f(s);
            }
            if let Some(l) = *level {
                f(l);
            }
        }
        Expression::ImageQuery { image, query } => {
            f(*image);
            if let naga::ImageQuery::Size { level: Some(l) } = *query {
                f(l);
            }
        }
        Expression::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            f(*condition);
            f(*accept);
            f(*reject);
        }
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(*arg);
            if let Some(a1) = *arg1 {
                f(a1);
            }
            if let Some(a2) = *arg2 {
                f(a2);
            }
            if let Some(a3) = *arg3 {
                f(a3);
            }
        }
        Expression::CooperativeLoad { data, .. } => {
            f(data.pointer);
            f(data.stride);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            f(*a);
            f(*b);
            f(*c);
        }
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::LocalVariable(_)
        | Expression::GlobalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
    }
}

fn compute_local_origins_bp(func: &Function) -> Vec<Option<Handle<LocalVariable>>> {
    let mut origins: Vec<Option<Handle<LocalVariable>>> = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::LocalVariable(lv) => origins[h.index()] = Some(lv),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                origins[h.index()] = origins[base.index()];
            }
            _ => {}
        }
    }
    origins
}

fn compute_escaped_locals_bp(
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
) -> Vec<bool> {
    let mut escaped = vec![false; func.local_variables.len()];
    let mark = |h: Handle<Expression>, escaped: &mut [bool]| {
        if let Some(lv) = local_origins.get(h.index()).copied().flatten() {
            escaped[lv.index()] = true;
        }
    };
    for (_, expr) in func.expressions.iter() {
        match *expr {
            Expression::Access { index, .. } => mark(index, &mut escaped),
            Expression::AccessIndex { .. } | Expression::Load { .. } => {}
            _ => visit_expr_children_bp(expr, |c| mark(c, &mut escaped)),
        }
    }
    fn scan_block(
        block: &Block,
        local_origins: &[Option<Handle<LocalVariable>>],
        escaped: &mut [bool],
    ) {
        let mark = |h: Handle<Expression>, escaped: &mut [bool]| {
            if let Some(lv) = local_origins.get(h.index()).copied().flatten() {
                escaped[lv.index()] = true;
            }
        };
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => scan_block(inner, local_origins, escaped),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark(*condition, escaped);
                    scan_block(accept, local_origins, escaped);
                    scan_block(reject, local_origins, escaped);
                }
                Statement::Switch { selector, cases } => {
                    mark(*selector, escaped);
                    for c in cases {
                        scan_block(&c.body, local_origins, escaped);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(c) = break_if {
                        mark(*c, escaped);
                    }
                    scan_block(body, local_origins, escaped);
                    scan_block(continuing, local_origins, escaped);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark(*v, escaped);
                    }
                }
                Statement::Store { value, .. } => mark(*value, escaped),
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark(*image, escaped);
                    mark(*coordinate, escaped);
                    if let Some(a) = array_index {
                        mark(*a, escaped);
                    }
                    mark(*value, escaped);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    fun,
                    value,
                } => {
                    mark(*image, escaped);
                    mark(*coordinate, escaped);
                    if let Some(a) = array_index {
                        mark(*a, escaped);
                    }
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, escaped);
                    }
                    mark(*value, escaped);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark(*pointer, escaped);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, escaped);
                    }
                    mark(*value, escaped);
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => mark(*pointer, escaped),
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark(arg, escaped);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark(*query, escaped);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark(*acceleration_structure, escaped);
                            mark(*descriptor, escaped);
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark(*hit_t, escaped);
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark(*p, escaped);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark(*argument, escaped);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark(*argument, escaped);
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => mark(*idx, escaped),
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark(*target, escaped);
                    mark(data.pointer, escaped);
                    mark(data.stride, escaped);
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark(*acceleration_structure, escaped);
                    mark(*descriptor, escaped);
                    mark(*payload, escaped);
                }
            }
        }
    }
    scan_block(&func.body, local_origins, &mut escaped);
    escaped
}

/// Returns `true` iff `module` has at least one observable output or side effect in any entry
/// point (returned value, non-local memory store, image store, atomic, helper call, `discard`,
/// barrier-synchronized load, subgroup op, or ray query). Synthetic store-less unit shaders with
/// zero outputs return `false` so their diagnostic bindings stay intact.
pub(super) fn module_has_observable_output(module: &Module) -> bool {
    fn block_has_effect(block: &Block, local_origins: &[Option<Handle<LocalVariable>>]) -> bool {
        for stmt in block.iter() {
            match stmt {
                Statement::Return { value: Some(_) }
                | Statement::ImageStore { .. }
                | Statement::ImageAtomic { .. }
                | Statement::Atomic { .. }
                | Statement::WorkGroupUniformLoad { .. }
                | Statement::Call { .. }
                | Statement::Kill
                | Statement::RayQuery { .. }
                | Statement::SubgroupBallot { .. }
                | Statement::SubgroupCollectiveOperation { .. }
                | Statement::SubgroupGather { .. }
                | Statement::CooperativeStore { .. }
                | Statement::RayPipelineFunction(_) => return true,
                Statement::Store { pointer, .. } => {
                    if local_origins
                        .get(pointer.index())
                        .copied()
                        .flatten()
                        .is_none()
                    {
                        return true;
                    }
                }
                Statement::Block(inner) => {
                    if block_has_effect(inner, local_origins) {
                        return true;
                    }
                }
                Statement::If { accept, reject, .. } => {
                    if block_has_effect(accept, local_origins)
                        || block_has_effect(reject, local_origins)
                    {
                        return true;
                    }
                }
                Statement::Switch { cases, .. } => {
                    if cases
                        .iter()
                        .any(|c| block_has_effect(&c.body, local_origins))
                    {
                        return true;
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    if block_has_effect(body, local_origins)
                        || block_has_effect(continuing, local_origins)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
    for ep in &module.entry_points {
        let local_origins = compute_local_origins_bp(&ep.function);
        if block_has_effect(&ep.function.body, &local_origins) {
            return true;
        }
    }
    false
}

#[derive(Clone, PartialEq, Eq)]
struct LocalLiveBits {
    words: Vec<u64>,
}

impl LocalLiveBits {
    fn new(num_locals: usize) -> Self {
        Self {
            words: vec![0u64; num_locals.div_ceil(64)],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn insert(&mut self, lv: Handle<LocalVariable>) {
        let i = lv.index();
        self.words[i >> 6] |= 1u64 << (i & 63);
    }

    #[inline]
    fn remove(&mut self, lv: Handle<LocalVariable>) {
        let i = lv.index();
        self.words[i >> 6] &= !(1u64 << (i & 63));
    }

    #[inline]
    fn contains(&self, lv: Handle<LocalVariable>) -> bool {
        let i = lv.index();
        (self.words[i >> 6] & (1u64 << (i & 63))) != 0
    }

    #[inline]
    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (d, &s) in self.words.iter_mut().zip(&other.words) {
            let next = *d | s;
            if next != *d {
                *d = next;
                changed = true;
            }
        }
        changed
    }
}

/// Fold `If(Literal(Bool(b)))` and drop completely empty `Block`/`If`/`Switch` statements.
fn prune_unreachable_and_empty_cf_in_block(block: &mut Block, exprs: &Arena<Expression>) -> bool {
    let old = std::mem::replace(block, Block::new());
    let mut changed = false;
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Block(inner) => {
                changed |= prune_unreachable_and_empty_cf_in_block(inner, exprs);
                if inner.is_empty() {
                    changed = true;
                    continue;
                }
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                changed |= prune_unreachable_and_empty_cf_in_block(accept, exprs);
                changed |= prune_unreachable_and_empty_cf_in_block(reject, exprs);
                if let Ok(Expression::Literal(Literal::Bool(b))) = exprs.try_get(*condition) {
                    changed = true;
                    let chosen = if *b {
                        std::mem::replace(accept, Block::new())
                    } else {
                        std::mem::replace(reject, Block::new())
                    };
                    for (sub_stmt, sub_span) in chosen.span_into_iter() {
                        block.push(sub_stmt, sub_span);
                    }
                    continue;
                }
                if accept.is_empty() && reject.is_empty() {
                    changed = true;
                    continue;
                }
            }
            Statement::Switch { cases, .. } => {
                for c in cases.iter_mut() {
                    changed |= prune_unreachable_and_empty_cf_in_block(&mut c.body, exprs);
                }
                if cases.iter().all(|c| c.body.is_empty()) {
                    changed = true;
                    continue;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                changed |= prune_unreachable_and_empty_cf_in_block(body, exprs);
                changed |= prune_unreachable_and_empty_cf_in_block(continuing, exprs);
            }
            _ => {}
        }
        block.push(stmt, span);
    }
    changed
}

/// Collect expressions transitively required by live statements, local variable initializers,
/// and non-droppable opaque/cooperative expressions. Pure expressions AND side-effect-free reads
/// (`Load`, `ImageSample`, `ImageLoad`, `ImageQuery`, `Derivative`) are kept ONLY if reachable.
fn collect_strictly_live_exprs_bp(func: &Function) -> Vec<bool> {
    let n = func.expressions.len();
    let mut live = vec![false; n];
    let mut worklist: Vec<Handle<Expression>> = Vec::new();

    let mark = |h: Handle<Expression>, live: &mut [bool], wl: &mut Vec<Handle<Expression>>| {
        let i = h.index();
        if i < live.len() && !live[i] {
            live[i] = true;
            wl.push(h);
        }
    };

    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init {
            mark(init, &mut live, &mut worklist);
        }
    }

    fn seed_block(
        block: &Block,
        func: &Function,
        live: &mut [bool],
        wl: &mut Vec<Handle<Expression>>,
        mark: &impl Fn(Handle<Expression>, &mut [bool], &mut Vec<Handle<Expression>>),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(
                            Expression::RayQueryGetIntersection { .. }
                            | Expression::RayQueryVertexPositions { .. }
                            | Expression::CooperativeLoad { .. }
                            | Expression::CooperativeMultiplyAdd { .. },
                        ) = func.expressions.try_get(h)
                        {
                            mark(h, live, wl);
                        }
                    }
                }
                Statement::Block(inner) => seed_block(inner, func, live, wl, mark),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark(*condition, live, wl);
                    seed_block(accept, func, live, wl, mark);
                    seed_block(reject, func, live, wl, mark);
                }
                Statement::Switch { selector, cases } => {
                    mark(*selector, live, wl);
                    for c in cases {
                        seed_block(&c.body, func, live, wl, mark);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    seed_block(body, func, live, wl, mark);
                    seed_block(continuing, func, live, wl, mark);
                    if let Some(cond) = break_if {
                        mark(*cond, live, wl);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark(*v, live, wl);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark(*pointer, live, wl);
                    mark(*value, live, wl);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark(*image, live, wl);
                    mark(*coordinate, live, wl);
                    if let Some(a) = array_index {
                        mark(*a, live, wl);
                    }
                    mark(*value, live, wl);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    fun,
                    value,
                } => {
                    mark(*image, live, wl);
                    mark(*coordinate, live, wl);
                    if let Some(a) = array_index {
                        mark(*a, live, wl);
                    }
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, live, wl);
                    }
                    mark(*value, live, wl);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    result,
                } => {
                    mark(*pointer, live, wl);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, live, wl);
                    }
                    mark(*value, live, wl);
                    if let Some(r) = result {
                        mark(*r, live, wl);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, result } => {
                    mark(*pointer, live, wl);
                    mark(*result, live, wl);
                }
                Statement::Call {
                    arguments, result, ..
                } => {
                    for &arg in arguments {
                        mark(arg, live, wl);
                    }
                    if let Some(r) = result {
                        mark(*r, live, wl);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark(*query, live, wl);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark(*acceleration_structure, live, wl);
                            mark(*descriptor, live, wl);
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark(*hit_t, live, wl);
                        }
                        naga::RayQueryFunction::Proceed { result } => {
                            mark(*result, live, wl);
                        }
                        naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { result, predicate } => {
                    mark(*result, live, wl);
                    if let Some(p) = predicate {
                        mark(*p, live, wl);
                    }
                }
                Statement::SubgroupCollectiveOperation {
                    argument, result, ..
                } => {
                    mark(*argument, live, wl);
                    mark(*result, live, wl);
                }
                Statement::SubgroupGather {
                    mode,
                    argument,
                    result,
                } => {
                    mark(*argument, live, wl);
                    mark(*result, live, wl);
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => mark(*idx, live, wl),
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark(*target, live, wl);
                    mark(data.pointer, live, wl);
                    mark(data.stride, live, wl);
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark(*acceleration_structure, live, wl);
                    mark(*descriptor, live, wl);
                    mark(*payload, live, wl);
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
    }

    seed_block(&func.body, func, &mut live, &mut worklist, &mark);

    while let Some(h) = worklist.pop() {
        if let Ok(expr) = func.expressions.try_get(h) {
            visit_expr_children_bp(expr, |c| mark(c, &mut live, &mut worklist));
        }
    }
    live
}

fn trim_dead_emits_in_block(block: &mut Block, live: &[bool]) -> bool {
    let old = std::mem::replace(block, Block::new());
    let mut changed = false;
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Emit(range) => {
                let mut all_live = true;
                for h in range.clone() {
                    if !live.get(h.index()).copied().unwrap_or(false) {
                        all_live = false;
                        break;
                    }
                }
                if all_live {
                    block.push(stmt, span);
                    continue;
                }
                changed = true;
                let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
                for h in range.clone() {
                    if live.get(h.index()).copied().unwrap_or(false) {
                        match run {
                            Some((first, last)) if last.index() + 1 == h.index() => {
                                run = Some((first, h));
                            }
                            Some((first, last)) => {
                                block.push(
                                    Statement::Emit(Range::new_from_bounds(first, last)),
                                    span,
                                );
                                run = Some((h, h));
                            }
                            None => run = Some((h, h)),
                        }
                    }
                }
                if let Some((first, last)) = run {
                    block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
                }
                continue;
            }
            Statement::Block(inner) => changed |= trim_dead_emits_in_block(inner, live),
            Statement::If { accept, reject, .. } => {
                changed |= trim_dead_emits_in_block(accept, live);
                changed |= trim_dead_emits_in_block(reject, live);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    changed |= trim_dead_emits_in_block(&mut c.body, live);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                changed |= trim_dead_emits_in_block(body, live);
                changed |= trim_dead_emits_in_block(continuing, live);
            }
            _ => {}
        }
        block.push(stmt, span);
    }
    changed
}

struct BpDseCtx<'a> {
    exprs: &'a Arena<Expression>,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    escaped: &'a [bool],
    num_locals: usize,
}

impl BpDseCtx<'_> {
    #[inline]
    fn non_escaped(&self, expr: Handle<Expression>) -> Option<Handle<LocalVariable>> {
        self.local_origins
            .get(expr.index())
            .copied()
            .flatten()
            .filter(|lv| !self.escaped[lv.index()])
    }

    fn mark_all_non_escaped(&self, out: &mut LocalLiveBits) {
        for (i, &esc) in self.escaped.iter().enumerate() {
            if !esc {
                out.words[i >> 6] |= 1u64 << (i & 63);
            }
        }
    }

    fn collect_all_reads(&self, block: &Block, out: &mut LocalLiveBits) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.exprs.try_get(h)
                            && let Some(lv) = self.non_escaped(*pointer)
                        {
                            out.insert(lv);
                        }
                    }
                }
                Statement::Block(inner) => self.collect_all_reads(inner, out),
                Statement::If { accept, reject, .. } => {
                    self.collect_all_reads(accept, out);
                    self.collect_all_reads(reject, out);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        self.collect_all_reads(&c.body, out);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.collect_all_reads(body, out);
                    self.collect_all_reads(continuing, out);
                }
                _ => {}
            }
        }
    }

    fn compute_loop_fixpoint(
        &self,
        body: &Block,
        continuing: &Block,
        has_break_if: bool,
        live_after: &LocalLiveBits,
    ) -> (LocalLiveBits, LocalLiveBits) {
        const MAX_ITERS: usize = 64;
        let mut live_body_entry = LocalLiveBits::new(self.num_locals);
        let mut live_cont_entry = LocalLiveBits::new(self.num_locals);
        for _ in 0..MAX_ITERS {
            let mut cont_live = live_body_entry.clone();
            if has_break_if {
                cont_live.union_with(live_after);
            }
            self.analyze_block(continuing, &mut cont_live, Some(live_after), None);
            let mut body_live = cont_live.clone();
            self.analyze_block(body, &mut body_live, Some(live_after), Some(&cont_live));
            let changed_cont = live_cont_entry.union_with(&cont_live);
            let changed_body = live_body_entry.union_with(&body_live);
            if !changed_cont && !changed_body {
                return (live_body_entry, live_cont_entry);
            }
        }
        let mut fallback = live_after.clone();
        self.collect_all_reads(body, &mut fallback);
        self.collect_all_reads(continuing, &mut fallback);
        live_cont_entry.union_with(&fallback);
        live_body_entry.union_with(&fallback);
        (live_body_entry, live_cont_entry)
    }

    fn analyze_block(
        &self,
        block: &Block,
        live: &mut LocalLiveBits,
        break_live: Option<&LocalLiveBits>,
        continue_live: Option<&LocalLiveBits>,
    ) {
        for stmt in block.iter().rev() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.exprs.try_get(h)
                            && let Some(lv) = self.non_escaped(*pointer)
                        {
                            live.insert(lv);
                        }
                    }
                }
                Statement::Store { pointer, .. } => {
                    if let Ok(Expression::LocalVariable(lv)) = self.exprs.try_get(*pointer)
                        && !self.escaped[lv.index()]
                    {
                        live.remove(*lv);
                    }
                }
                Statement::Return { .. } => live.clear(),
                Statement::Break => {
                    if let Some(bl) = break_live {
                        *live = bl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                }
                Statement::Continue => {
                    if let Some(cl) = continue_live {
                        *live = cl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                }
                Statement::Block(inner) => {
                    self.analyze_block(inner, live, break_live, continue_live);
                }
                Statement::If { accept, reject, .. } => {
                    let mut la = live.clone();
                    let mut lr = live.clone();
                    self.analyze_block(accept, &mut la, break_live, continue_live);
                    self.analyze_block(reject, &mut lr, break_live, continue_live);
                    la.union_with(&lr);
                    *live = la;
                }
                Statement::Switch { cases, .. } => {
                    let live_after = live.clone();
                    let has_default = cases.iter().any(|c| matches!(c.value, SwitchValue::Default));
                    let mut joined = if has_default {
                        LocalLiveBits::new(self.num_locals)
                    } else {
                        live_after.clone()
                    };
                    let mut next_case_entry = live_after.clone();
                    for (idx, c) in cases.iter().enumerate().rev() {
                        let mut case_live = if c.fall_through && idx + 1 < cases.len() {
                            next_case_entry.clone()
                        } else {
                            live_after.clone()
                        };
                        self.analyze_block(
                            &c.body,
                            &mut case_live,
                            Some(&live_after),
                            continue_live,
                        );
                        joined.union_with(&case_live);
                        next_case_entry = case_live;
                    }
                    *live = joined;
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let live_after = live.clone();
                    let (live_body_entry, _) =
                        self.compute_loop_fixpoint(body, continuing, break_if.is_some(), &live_after);
                    *live = live_body_entry;
                }
                _ => {}
            }
        }
    }

    fn rewrite_block(
        &self,
        block: &mut Block,
        live: &mut LocalLiveBits,
        break_live: Option<&LocalLiveBits>,
        continue_live: Option<&LocalLiveBits>,
    ) -> bool {
        let old = std::mem::replace(block, Block::new());
        let stmts: Vec<(Statement, Span)> = old.span_into_iter().collect();
        let mut kept_rev: Vec<(Statement, Span)> = Vec::with_capacity(stmts.len());
        let mut removed = false;

        for (mut stmt, span) in stmts.into_iter().rev() {
            match &mut stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.exprs.try_get(h)
                            && let Some(lv) = self.non_escaped(*pointer)
                        {
                            live.insert(lv);
                        }
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Store { pointer, .. } => {
                    if let Some(lv) = self.non_escaped(*pointer) {
                        if !live.contains(lv) {
                            removed = true;
                            continue;
                        }
                        if matches!(self.exprs.try_get(*pointer), Ok(Expression::LocalVariable(_)))
                        {
                            live.remove(lv);
                        }
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Return { .. } => {
                    live.clear();
                    kept_rev.push((stmt, span));
                }
                Statement::Break => {
                    if let Some(bl) = break_live {
                        *live = bl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Continue => {
                    if let Some(cl) = continue_live {
                        *live = cl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Block(inner) => {
                    removed |= self.rewrite_block(inner, live, break_live, continue_live);
                    kept_rev.push((stmt, span));
                }
                Statement::If { accept, reject, .. } => {
                    let mut la = live.clone();
                    let mut lr = live.clone();
                    removed |= self.rewrite_block(accept, &mut la, break_live, continue_live);
                    removed |= self.rewrite_block(reject, &mut lr, break_live, continue_live);
                    la.union_with(&lr);
                    *live = la;
                    kept_rev.push((stmt, span));
                }
                Statement::Switch { cases, .. } => {
                    let live_after = live.clone();
                    let has_default = cases.iter().any(|c| matches!(c.value, SwitchValue::Default));
                    let mut joined = if has_default {
                        LocalLiveBits::new(self.num_locals)
                    } else {
                        live_after.clone()
                    };
                    let mut next_case_entry = live_after.clone();
                    let case_count = cases.len();
                    for idx in (0..case_count).rev() {
                        let fall_through = cases[idx].fall_through;
                        let mut case_live = if fall_through && idx + 1 < case_count {
                            next_case_entry.clone()
                        } else {
                            live_after.clone()
                        };
                        removed |= self.rewrite_block(
                            &mut cases[idx].body,
                            &mut case_live,
                            Some(&live_after),
                            continue_live,
                        );
                        joined.union_with(&case_live);
                        next_case_entry = case_live;
                    }
                    *live = joined;
                    kept_rev.push((stmt, span));
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let live_after = live.clone();
                    let (live_body_entry, live_cont_entry) =
                        self.compute_loop_fixpoint(body, continuing, break_if.is_some(), &live_after);
                    let mut cont_live = live_body_entry.clone();
                    if break_if.is_some() {
                        cont_live.union_with(&live_after);
                    }
                    removed |=
                        self.rewrite_block(continuing, &mut cont_live, Some(&live_after), None);
                    let mut body_live = live_cont_entry.clone();
                    removed |= self.rewrite_block(
                        body,
                        &mut body_live,
                        Some(&live_after),
                        Some(&live_cont_entry),
                    );
                    *live = live_body_entry;
                    kept_rev.push((stmt, span));
                }
                _ => {
                    kept_rev.push((stmt, span));
                }
            }
        }

        for (stmt, span) in kept_rev.into_iter().rev() {
            block.push(stmt, span);
        }
        removed
    }
}

fn compact_function_expressions_bp(func: &mut Function) {
    let live = collect_strictly_live_exprs_bp(func);
    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];

    for (old_h, expr) in func.expressions.iter() {
        if !live[old_h.index()] {
            continue;
        }
        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("live child expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_h.index()] = Some(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("live expression handle");
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        for old_h in range {
            if let Some(new_h) = old_to_new[old_h.index()] {
                if is_pre_emitted_expr(&new_exprs[new_h]) {
                    continue;
                }
                match run {
                    Some((first, last)) if last.index() + 1 == new_h.index() => {
                        run = Some((first, new_h));
                    }
                    Some((first, last)) => {
                        out_block.push(
                            Statement::Emit(Range::new_from_bounds(first, last)),
                            span,
                        );
                        run = Some((new_h, new_h));
                    }
                    None => run = Some((new_h, new_h)),
                }
            }
        }
        if let Some((first, last)) = run {
            out_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
        }
    };

    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);

    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = map_h(*init);
        }
    }
    if !func.named_expressions.is_empty() {
        let old_named = std::mem::take(&mut func.named_expressions);
        let mut new_named = FastIndexMap::default();
        for (old_h, name) in old_named {
            if let Some(new_h) = old_to_new.get(old_h.index()).copied().flatten() {
                new_named.insert(new_h, name);
            }
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
}

/// Losslessly eliminate transitively dead side-effect-free reads (`Load`, `ImageSample`,
/// `ImageLoad`, `ImageQuery`, `Derivative`), dead stores to non-escaped local variables,
/// unreachable post-terminator tails, and empty `If`/`Switch` branches in `func`, then compact
/// `func.expressions` so zero dangling references to newly-dead globals remain.
pub(super) fn prune_dead_read_chains_in_function(func: &mut Function) -> bool {
    if func.expressions.is_empty() && func.body.is_empty() {
        return false;
    }
    let local_origins = compute_local_origins_bp(func);
    let escaped = compute_escaped_locals_bp(func, &local_origins);
    let num_locals = func.local_variables.len();

    let mut ever_changed = false;
    for _ in 0..8 {
        let mut iter_changed = false;
        iter_changed |= prune_unreachable_and_empty_cf_in_block(&mut func.body, &func.expressions);
        let live = collect_strictly_live_exprs_bp(func);
        iter_changed |= trim_dead_emits_in_block(&mut func.body, &live);
        if num_locals > 0 {
            let ctx = BpDseCtx {
                exprs: &func.expressions,
                local_origins: &local_origins,
                escaped: &escaped,
                num_locals,
            };
            let mut live_out = LocalLiveBits::new(num_locals);
            iter_changed |= ctx.rewrite_block(&mut func.body, &mut live_out, None, None);
        }
        if !iter_changed {
            break;
        }
        ever_changed = true;
    }

    if ever_changed {
        // Final trim + compact arena so zero dead expressions referencing dead globals remain.
        let _ = prune_unreachable_and_empty_cf_in_block(&mut func.body, &func.expressions);
        let live = collect_strictly_live_exprs_bp(func);
        let _ = trim_dead_emits_in_block(&mut func.body, &live);
        compact_function_expressions_bp(func);
    }
    ever_changed
}

pub(super) fn prune_dead_read_chains_in_module(module: &mut Module) -> bool {
    let mut changed = false;
    for ep in &mut module.entry_points {
        changed |= prune_dead_read_chains_in_function(&mut ep.function);
    }
    for (_, func) in module.functions.iter_mut() {
        changed |= prune_dead_read_chains_in_function(func);
    }
    changed
}

// ---------------------------------------------------------------------------

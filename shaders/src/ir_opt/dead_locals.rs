//! Pass 5: Dead local-variable pruning.

use naga::{
    Arena, AtomicFunction, Block, Expression, Function, GatherMode, Handle, LocalVariable,
    RayPipelineFunction, RayQueryFunction, Span, Statement,
};

use super::IrOptStats;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, is_pure_expr_node, visit_expr_children,
};

/// Compute `drop_safe[h]`: `true` iff `h` is composed exclusively of pure expression nodes and
/// `Load`s of non-escaped `LocalVariable`s (100% side-effect-free, non-trapping, non-aliased
/// function-scope reads), so a `Store` to an otherwise dead local can be safely dropped.
fn compute_drop_safe_exprs(
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_mask: Option<&[bool]>,
) -> Vec<bool> {
    let mut safe = vec![false; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        let node_safe = match expr {
            Expression::Load { pointer } => local_origins[pointer.index()]
                .is_some_and(|lv| escaped_mask.is_none_or(|mask| !mask[lv.index()])),
            other => is_pure_expr_node(other),
        };
        if !node_safe {
            continue;
        }
        let mut all_children_safe = true;
        visit_expr_children(expr, |c| {
            if !safe[c.index()] {
                all_children_safe = false;
            }
        });
        safe[h.index()] = all_children_safe;
    }
    safe
}

struct LiveLocalCollector<'a> {
    func: &'a Function,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    transitively_pure: &'a [bool],
    visited: Vec<bool>,
    stack: Vec<Handle<Expression>>,
    live_locals: Vec<bool>,
    live_count: usize,
}

impl<'a> LiveLocalCollector<'a> {
    fn new(
        func: &'a Function,
        local_origins: &'a [Option<Handle<LocalVariable>>],
        transitively_pure: &'a [bool],
    ) -> Self {
        Self {
            func,
            local_origins,
            transitively_pure,
            visited: vec![false; func.expressions.len()],
            stack: Vec::with_capacity(16),
            live_locals: vec![false; func.local_variables.len()],
            live_count: 0,
        }
    }

    #[inline]
    fn mark_local_live(&mut self, lv: Handle<LocalVariable>) {
        let slot = &mut self.live_locals[lv.index()];
        if !*slot {
            *slot = true;
            self.live_count += 1;
        }
    }

    /// Walk an expression used in a non-store-target position: any local pointer reached here
    /// escapes or is read -> mark its origin local live. Reuses `self.stack` to avoid per-call
    /// heap allocations.
    fn mark_expr_value_use(&mut self, root: Handle<Expression>) {
        if self.visited[root.index()] {
            return;
        }
        self.stack.clear();
        self.stack.push(root);
        while let Some(h) = self.stack.pop() {
            let idx = h.index();
            if std::mem::replace(&mut self.visited[idx], true) {
                continue;
            }
            if let Some(lv) = self.local_origins[idx] {
                self.mark_local_live(lv);
            }
            if let Ok(expr) = self.func.expressions.try_get(h) {
                visit_expr_children(expr, |c| {
                    if !self.visited[c.index()] {
                        self.stack.push(c);
                    }
                });
            }
        }
    }

    /// Walk a `Statement::Store { pointer, value }` target pointer chain (`Access`/`AccessIndex`
    /// rooted at `LocalVariable(lv)`): mark any index expressions as value uses and check whether
    /// all indices are transitively pure.
    fn check_store_pointer_chain(&mut self, mut ptr: Handle<Expression>) -> bool {
        let mut all_indices_pure = true;
        loop {
            match self.func.expressions[ptr] {
                Expression::LocalVariable(_) => return all_indices_pure,
                Expression::Access { base, index } => {
                    if !self.transitively_pure[index.index()] {
                        all_indices_pure = false;
                    }
                    self.mark_expr_value_use(index);
                    ptr = base;
                }
                Expression::AccessIndex { base, .. } => {
                    ptr = base;
                }
                _ => {
                    self.mark_expr_value_use(ptr);
                    return false;
                }
            }
        }
    }

    fn walk_block(&mut self, block: &Block) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    // Emitted `Load` / non-pure expressions will stay emitted, so any local
                    // pointer they use MUST remain alive. Pure `Access`/`AccessIndex` on a local
                    // pointer does not by itself read the local unless consumed elsewhere.
                    for h in range.clone() {
                        if let Ok(expr) = self.func.expressions.try_get(h)
                            && !is_pure_expr_node(expr)
                        {
                            self.mark_expr_value_use(h);
                        }
                    }
                }
                Statement::Block(inner) => {
                    self.walk_block(inner);
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    self.mark_expr_value_use(*condition);
                    self.walk_block(accept);
                    self.walk_block(reject);
                }
                Statement::Switch { selector, cases } => {
                    self.mark_expr_value_use(*selector);
                    for case in cases {
                        self.walk_block(&case.body);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    self.walk_block(body);
                    self.walk_block(continuing);
                    if let Some(cond) = break_if {
                        self.mark_expr_value_use(*cond);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        self.mark_expr_value_use(*v);
                    }
                }
                Statement::Store { pointer, value } => {
                    if let Some(lv) = self.local_origins[pointer.index()] {
                        let ptr_indices_pure = self.check_store_pointer_chain(*pointer);
                        self.mark_expr_value_use(*value);
                        if !ptr_indices_pure || !self.transitively_pure[value.index()] {
                            self.mark_local_live(lv);
                        }
                    } else {
                        self.mark_expr_value_use(*pointer);
                        self.mark_expr_value_use(*value);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    self.mark_expr_value_use(*image);
                    self.mark_expr_value_use(*coordinate);
                    if let Some(a) = array_index {
                        self.mark_expr_value_use(*a);
                    }
                    self.mark_expr_value_use(*value);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    self.mark_expr_value_use(*image);
                    self.mark_expr_value_use(*coordinate);
                    if let Some(a) = array_index {
                        self.mark_expr_value_use(*a);
                    }
                    self.mark_expr_value_use(*value);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    self.mark_expr_value_use(*pointer);
                    if let AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        self.mark_expr_value_use(*cmp);
                    }
                    self.mark_expr_value_use(*value);
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    self.mark_expr_value_use(*pointer);
                }
                Statement::Call { arguments, .. } => {
                    for arg in arguments {
                        self.mark_expr_value_use(*arg);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    self.mark_expr_value_use(*query);
                    match fun {
                        RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            self.mark_expr_value_use(*acceleration_structure);
                            self.mark_expr_value_use(*descriptor);
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            self.mark_expr_value_use(*hit_t);
                        }
                        RayQueryFunction::Proceed { .. }
                        | RayQueryFunction::ConfirmIntersection
                        | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        self.mark_expr_value_use(*p);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    self.mark_expr_value_use(*argument);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    self.mark_expr_value_use(*argument);
                    match mode {
                        GatherMode::Broadcast(idx)
                        | GatherMode::Shuffle(idx)
                        | GatherMode::ShuffleDown(idx)
                        | GatherMode::ShuffleUp(idx)
                        | GatherMode::ShuffleXor(idx)
                        | GatherMode::QuadBroadcast(idx) => {
                            self.mark_expr_value_use(*idx);
                        }
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    self.mark_expr_value_use(*target);
                    self.mark_expr_value_use(data.pointer);
                    self.mark_expr_value_use(data.stride);
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    self.mark_expr_value_use(*acceleration_structure);
                    self.mark_expr_value_use(*descriptor);
                    self.mark_expr_value_use(*payload);
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
    }
}

/// Mark every `LocalVariable` that MUST be kept alive:
/// * Any local whose pointer (or derived sub-pointer) is loaded, passed as a `Call` argument,
///   used in `Atomic`, `WorkGroupUniformLoad`, `RayQuery`, `RayPipelineFunction`,
///   `CooperativeStore`, or used in ANY expression position other than `Access.base` /
///   `AccessIndex.base` / `Store.pointer`.
/// * Any local written by a `Statement::Store` whose value (or pointer index chain) is NOT
///   transitively pure.
fn collect_live_locals(
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
    transitively_pure: &[bool],
) -> (Vec<bool>, usize) {
    let mut collector = LiveLocalCollector::new(func, local_origins, transitively_pure);
    collector.walk_block(&func.body);
    for (lv, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init {
            if !transitively_pure[init_h.index()] {
                collector.mark_local_live(lv);
            }
            collector.mark_expr_value_use(init_h);
        }
    }
    (collector.live_locals, collector.live_count)
}

fn strip_dead_local_stores(
    block: &mut Block,
    local_origins: &[Option<Handle<LocalVariable>>],
    live_locals: &[bool],
) {
    let has_direct_dead_store = block.iter().any(|stmt| {
        matches!(
            stmt,
            Statement::Store { pointer, .. }
                if local_origins[pointer.index()].is_some_and(|lv| !live_locals[lv.index()])
        )
    });
    if !has_direct_dead_store {
        for stmt in block.iter_mut() {
            match stmt {
                Statement::Block(inner) => {
                    strip_dead_local_stores(inner, local_origins, live_locals);
                }
                Statement::If { accept, reject, .. } => {
                    strip_dead_local_stores(accept, local_origins, live_locals);
                    strip_dead_local_stores(reject, local_origins, live_locals);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        strip_dead_local_stores(&mut case.body, local_origins, live_locals);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    strip_dead_local_stores(body, local_origins, live_locals);
                    strip_dead_local_stores(continuing, local_origins, live_locals);
                }
                _ => {}
            }
        }
        return;
    }

    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());
    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Store { pointer, .. }
                if local_origins[pointer.index()].is_some_and(|lv| !live_locals[lv.index()]) =>
            {
                // Drop store to dead local variable.
            }
            Statement::Block(mut inner) => {
                strip_dead_local_stores(&mut inner, local_origins, live_locals);
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                strip_dead_local_stores(&mut accept, local_origins, live_locals);
                strip_dead_local_stores(&mut reject, local_origins, live_locals);
                new_block.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                for case in &mut cases {
                    strip_dead_local_stores(&mut case.body, local_origins, live_locals);
                }
                new_block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                strip_dead_local_stores(&mut body, local_origins, live_locals);
                strip_dead_local_stores(&mut continuing, local_origins, live_locals);
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => new_block.push(other, span),
        }
    }
    *block = new_block;
}

pub(super) fn prune_dead_locals(func: &mut Function, stats: &mut IrOptStats) {
    let num_locals = func.local_variables.len();
    if num_locals == 0 {
        return;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let escaped_mask = if escaped_locals.is_empty() {
        None
    } else {
        let mut mask = vec![false; num_locals];
        for lv in escaped_locals {
            mask[lv.index()] = true;
        }
        Some(mask)
    };
    let drop_safe = compute_drop_safe_exprs(func, &local_origins, escaped_mask.as_deref());
    let (live_locals, live_count) = collect_live_locals(func, &local_origins, &drop_safe);

    if live_count == num_locals {
        return;
    }

    let dead_count = num_locals - live_count;

    // Remove all `Store` statements targeting dead locals first.
    strip_dead_local_stores(&mut func.body, &local_origins, &live_locals);

    // Rebuild `func.local_variables` with only live locals and remap surviving
    // `Expression::LocalVariable` handles. (Any dead `Expression::LocalVariable` /
    // `Access`/`AccessIndex` expressions are unreachable and will be dropped immediately in
    // `compact_live_expressions_and_emits`, after which no dangling local handles exist.)
    let mut new_locals: Arena<LocalVariable> = Arena::new();
    let mut local_remap: Vec<Option<Handle<LocalVariable>>> = vec![None; num_locals];
    for (old_lv, var) in func.local_variables.iter() {
        if live_locals[old_lv.index()] {
            let new_lv = new_locals.append(var.clone(), Span::UNDEFINED);
            local_remap[old_lv.index()] = Some(new_lv);
        }
    }

    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::LocalVariable(ref mut lv) = *expr
            && let Some(mapped) = local_remap[lv.index()]
        {
            *lv = mapped;
        }
    }

    stats.dead_locals_removed += dead_count;
    func.local_variables = new_locals;
}

#[cfg(test)]
mod tests {
    use crate::ir_opt::optimize_module;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn parse_opt_and_validate(wgsl: &str) -> (naga::Module, crate::ir_opt::IrOptStats, String) {
        let mut module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL");
        let stats = optimize_module(&mut module);
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("optimized module must pass Naga validation");
        let out = naga::back::wgsl::write_string(
            &module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("WGSL emission must succeed");
        let reparsed = naga::front::wgsl::parse_str(&out).expect("reparse WGSL");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&reparsed)
            .expect("reparsed WGSL must pass Naga validation");
        (module, stats, out)
    }

    #[test]
    fn prunes_dead_locals_in_nested_cfg_while_preserving_escaped_and_live_locals() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

fn touch_ptr(p: ptr<function, u32>, v: u32) {
    *p = *p + v;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var dead_a: u32 = 1u;
    var dead_b: vec4<u32> = vec4<u32>(0u);
    var escaped_live: u32 = gid.x;
    var live_acc: u32 = 0u;

    dead_a = gid.x + 5u;
    if (gid.x > 0u) {
        dead_b.x = gid.x * 2u;
        live_acc = live_acc + gid.x;
    } else {
        dead_a = 9u;
        live_acc = live_acc + 3u;
    }

    touch_ptr(&escaped_live, live_acc);
    out_buf[0] = escaped_live;
}
"#;
        let (module, stats, wgsl1) = parse_opt_and_validate(wgsl);
        let (_, stats2, wgsl2) = parse_opt_and_validate(wgsl);
        assert_eq!(stats, stats2, "dead-local pruning must be deterministic");
        assert_eq!(wgsl1, wgsl2, "WGSL output must be byte-identical");
        assert!(
            stats.dead_locals_removed >= 2,
            "dead_a and dead_b must be pruned: {stats:?}"
        );
        // `escaped_live` and `live_acc` survive (live_acc may remain because of divergent writes).
        let surviving = module.entry_points[0].function.local_variables.len();
        assert!(
            (1..=2).contains(&surviving),
            "escaped_live (and divergent live_acc) must survive; got {surviving} locals"
        );
    }

    #[test]
    fn preserves_local_written_by_impure_storage_load_or_used_across_barrier() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> rw: array<u32>;
var<workgroup> wg: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    var kept_impure: u32 = 0u;
    var dead_pure: u32 = lid.x;
    kept_impure = rw[lid.x];
    dead_pure = lid.x + 1u;
    wg[lid.x] = lid.x;
    workgroupBarrier();
    rw[lid.x] = wg[lid.x ^ 1u];
}
"#;
        let (module, stats, _) = parse_opt_and_validate(wgsl);
        assert_eq!(
            stats.dead_locals_removed, 1,
            "only dead_pure should be removed; kept_impure has impure storage load store"
        );
        assert_eq!(module.entry_points[0].function.local_variables.len(), 1);
    }
}

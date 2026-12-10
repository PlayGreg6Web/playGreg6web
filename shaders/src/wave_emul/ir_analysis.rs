//! Naga IR wave operation detection, syntactic uniformity oracle, and call-context analysis.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use naga::{
    AddressSpace, Binding, Block, BuiltIn, CollectiveOperation, Expression, Function,
    FunctionArgument, GatherMode, Handle, Module, Statement, SubgroupOperation, Type, TypeInner,
    UniqueArena,
};

use super::types::{WaveGroupOp, WaveIntrinsic, WaveOp};
pub(super) fn module_has_wave_ops(module: &Module) -> bool {
    let has_subgroup_builtin = module.entry_points.iter().any(|ep| {
        ep.function
            .arguments
            .iter()
            .any(|arg| subgroup_builtin_of(arg, &module.types).is_some())
    });
    has_subgroup_builtin
        || module
            .functions
            .iter()
            .map(|(_, f)| f)
            .chain(module.entry_points.iter().map(|ep| &ep.function))
            .any(|f| block_has_subgroup_statement(&f.body))
}

fn block_has_subgroup_statement(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Statement::SubgroupBallot { .. }
        | Statement::SubgroupCollectiveOperation { .. }
        | Statement::SubgroupGather { .. } => true,
        Statement::Block(inner) => block_has_subgroup_statement(inner),
        Statement::If { accept, reject, .. } => {
            block_has_subgroup_statement(accept) || block_has_subgroup_statement(reject)
        }
        Statement::Switch { cases, .. } => {
            cases.iter().any(|c| block_has_subgroup_statement(&c.body))
        }
        Statement::Loop {
            body, continuing, ..
        } => block_has_subgroup_statement(body) || block_has_subgroup_statement(continuing),
        _ => false,
    })
}

/// The subgroup built-in carried by an entry-point argument (top level or struct member).
pub(super) fn subgroup_builtin_of(
    arg: &FunctionArgument,
    types: &UniqueArena<Type>,
) -> Option<BuiltIn> {
    let is_subgroup = |b: &Binding| match b {
        Binding::BuiltIn(
            builtin @ (BuiltIn::SubgroupSize
            | BuiltIn::SubgroupInvocationId
            | BuiltIn::NumSubgroups
            | BuiltIn::SubgroupId),
        ) => Some(*builtin),
        _ => None,
    };
    if let Some(binding) = &arg.binding {
        return is_subgroup(binding);
    }
    if let TypeInner::Struct { members, .. } = &types[arg.ty].inner {
        return members
            .iter()
            .find_map(|m| m.binding.as_ref().and_then(is_subgroup));
    }
    None
}

// ---------------------------------------------------------------------------
// naga IR lowering: analysis
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum FnRef {
    Function(Handle<Function>),
    Entry(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum GatherKind {
    BroadcastFirst,
    Broadcast,
    Shuffle,
    ShuffleXor,
    ShuffleUp,
    ShuffleDown,
}

impl GatherKind {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::BroadcastFirst => "read_first_lane",
            Self::Broadcast => "read_lane_at",
            Self::Shuffle => "shuffle",
            Self::ShuffleXor => "shuffle_xor",
            Self::ShuffleUp => "shuffle_up",
            Self::ShuffleDown => "shuffle_down",
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum SiteKind {
    Ballot {
        predicate: Option<Handle<Expression>>,
    },
    Collective {
        op: SubgroupOperation,
        collective: CollectiveOperation,
        argument: Handle<Expression>,
    },
    Gather {
        mode: GatherMode,
        argument: Handle<Expression>,
    },
}

#[derive(Clone, Copy)]
pub(super) struct Site {
    pub(super) result: Handle<Expression>,
    pub(super) kind: SiteKind,
    /// Uniform control flow relative to the enclosing function's entry.
    pub(super) uniform_position: bool,
}

impl Site {
    pub(super) fn intrinsic(&self) -> WaveIntrinsic {
        match self.kind {
            SiteKind::Ballot { .. } => WaveIntrinsic::Ballot,
            SiteKind::Collective { op, collective, .. } => {
                WaveIntrinsic::Collective(WaveOp::from_naga(op), WaveGroupOp::from_naga(collective))
            }
            SiteKind::Gather { mode, .. } => match mode {
                GatherMode::BroadcastFirst => WaveIntrinsic::ReadFirstLane,
                GatherMode::Broadcast(_) => WaveIntrinsic::ReadLaneAt,
                GatherMode::Shuffle(_) => WaveIntrinsic::Shuffle,
                GatherMode::ShuffleXor(_) => WaveIntrinsic::ShuffleXor,
                GatherMode::ShuffleUp(_) => WaveIntrinsic::ShuffleUp,
                GatherMode::ShuffleDown(_) => WaveIntrinsic::ShuffleDown,
                GatherMode::QuadBroadcast(_) => WaveIntrinsic::QuadBroadcast,
                GatherMode::QuadSwap(_) => WaveIntrinsic::QuadSwap,
            },
        }
    }
}

/// Conservative syntactic value-uniformity analysis (see module docs, `UniformOperand`).
pub(super) struct UniformityOracle<'a> {
    pub(super) module: &'a Module,
    pub(super) function: &'a Function,
    pub(super) is_entry: bool,
    pub(super) memo: HashMap<Handle<Expression>, bool>,
    pub(super) allow_readonly_storage: bool,
    pub(super) uniform_locals: BTreeSet<Handle<naga::LocalVariable>>,
}

impl UniformityOracle<'_> {
    pub(super) fn is_uniform(&mut self, handle: Handle<Expression>) -> bool {
        if let Some(&known) = self.memo.get(&handle) {
            return known;
        }
        let uniform = match self.function.expressions[handle] {
            Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_) => true,
            Expression::Splat { value, .. } => self.is_uniform(value),
            Expression::Swizzle { vector, .. } => self.is_uniform(vector),
            Expression::Unary { expr, .. }
            | Expression::As { expr, .. }
            | Expression::Relational { argument: expr, .. } => self.is_uniform(expr),
            Expression::AccessIndex { base, .. } => self.is_uniform(base),
            Expression::Access { base, index } => self.is_uniform(base) && self.is_uniform(index),
            Expression::Binary { left, right, .. } => {
                self.is_uniform(left) && self.is_uniform(right)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => self.is_uniform(condition) && self.is_uniform(accept) && self.is_uniform(reject),
            Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                self.is_uniform(arg)
                    && [arg1, arg2, arg3]
                        .into_iter()
                        .flatten()
                        .all(|h| self.is_uniform(h))
            }
            Expression::Compose { ref components, .. } => {
                let components = components.clone();
                components.into_iter().all(|h| self.is_uniform(h))
            }
            Expression::ArrayLength(pointer) => self.is_uniform_storage_array_pointer(pointer),
            Expression::ImageQuery { image, query } => {
                self.is_uniform_handle_expr(image)
                    && match query {
                        naga::ImageQuery::Size { level: Some(level) } => self.is_uniform(level),
                        _ => true,
                    }
            }
            Expression::WorkGroupUniformLoadResult { .. } => true,
            // Sampled-texture builtins put no uniformity restriction on their result in Tint:
            // uniform operands give a uniform texel.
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
                let level_uniform = match level {
                    naga::SampleLevel::Zero => true,
                    naga::SampleLevel::Exact(h) => self.is_uniform(h),
                    naga::SampleLevel::Gradient { x, y } => {
                        self.is_uniform(x) && self.is_uniform(y)
                    }
                    naga::SampleLevel::Auto | naga::SampleLevel::Bias(_) => false,
                };
                level_uniform
                    && self.is_uniform_handle_expr(image)
                    && self.is_uniform_handle_expr(sampler)
                    && self.is_uniform(coordinate)
                    && [array_index, offset, depth_ref]
                        .into_iter()
                        .flatten()
                        .all(|h| self.is_uniform(h))
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                self.is_sampled_image(image)
                    && self.is_uniform_handle_expr(image)
                    && self.is_uniform(coordinate)
                    && [array_index, sample, level]
                        .into_iter()
                        .flatten()
                        .all(|h| self.is_uniform(h))
            }
            Expression::Load { pointer } => self.is_uniform_pointer(pointer),
            Expression::FunctionArgument(index) => {
                self.is_entry
                    && matches!(
                        self.function
                            .arguments
                            .get(index as usize)
                            .and_then(|a| a.binding.as_ref()),
                        Some(Binding::BuiltIn(
                            BuiltIn::WorkGroupId | BuiltIn::NumWorkGroups | BuiltIn::WorkGroupSize
                        ))
                    )
            }
            _ => false,
        };
        self.memo.insert(handle, uniform);
        uniform
    }

    fn is_uniform_pointer(&mut self, pointer: Handle<Expression>) -> bool {
        match self.function.expressions[pointer] {
            Expression::LocalVariable(local) => self.uniform_locals.contains(&local),
            Expression::GlobalVariable(global) => {
                match self.module.global_variables[global].space {
                    AddressSpace::Uniform | AddressSpace::Immediate => true,
                    AddressSpace::Storage { access } => {
                        self.allow_readonly_storage && access == naga::StorageAccess::LOAD
                    }
                    _ => false,
                }
            }
            Expression::Access { base, index } => {
                self.is_uniform_pointer(base) && self.is_uniform(index)
            }
            Expression::AccessIndex { base, .. } => self.is_uniform_pointer(base),
            _ => false,
        }
    }

    fn is_uniform_storage_array_pointer(&mut self, pointer: Handle<Expression>) -> bool {
        match self.function.expressions[pointer] {
            Expression::GlobalVariable(global) => matches!(
                self.module.global_variables[global].space,
                AddressSpace::Storage { .. }
            ),
            Expression::AccessIndex { base, .. } => self.is_uniform_storage_array_pointer(base),
            Expression::Access { base, index } => {
                self.is_uniform_storage_array_pointer(base) && self.is_uniform(index)
            }
            _ => false,
        }
    }

    /// `true` for a sampled or depth texture (not a storage texture a shader may write).
    fn is_sampled_image(&self, expr: Handle<Expression>) -> bool {
        let global = match self.function.expressions[expr] {
            Expression::GlobalVariable(global) => global,
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                match self.function.expressions[base] {
                    Expression::GlobalVariable(global) => global,
                    _ => return false,
                }
            }
            _ => return false,
        };
        let mut ty = &self.module.types[self.module.global_variables[global].ty].inner;
        if let TypeInner::BindingArray { base, .. } = *ty {
            ty = &self.module.types[base].inner;
        }
        matches!(
            *ty,
            TypeInner::Image {
                class: naga::ImageClass::Sampled { .. } | naga::ImageClass::Depth { .. },
                ..
            }
        )
    }

    fn is_uniform_handle_expr(&mut self, expr: Handle<Expression>) -> bool {
        match self.function.expressions[expr] {
            Expression::GlobalVariable(global) => {
                self.module.global_variables[global].space == AddressSpace::Handle
            }
            Expression::AccessIndex { base, .. } => self.is_uniform_handle_expr(base),
            Expression::Access { base, index } => {
                self.is_uniform_handle_expr(base) && self.is_uniform(index)
            }
            _ => false,
        }
    }
}

pub(super) struct FunctionScan {
    pub(super) sites: Vec<Site>,
    pub(super) calls: Vec<(Handle<Function>, bool)>,
}

/// Collects subgroup sites and call sites with their structural control-flow uniformity.
struct ControlFlowWalker<'a> {
    oracle: UniformityOracle<'a>,
    scan: FunctionScan,
}

impl ControlFlowWalker<'_> {
    /// Returns `(left_function_nonuniformly, left_construct_nonuniformly)`.
    fn walk(&mut self, block: &Block, mut uniform: bool) -> (bool, bool) {
        let mut left_function = false;
        let mut left_construct = false;
        for statement in block.iter() {
            match *statement {
                Statement::SubgroupBallot { result, predicate } => self.scan.sites.push(Site {
                    result,
                    kind: SiteKind::Ballot { predicate },
                    uniform_position: uniform,
                }),
                Statement::SubgroupCollectiveOperation {
                    op,
                    collective_op,
                    argument,
                    result,
                } => self.scan.sites.push(Site {
                    result,
                    kind: SiteKind::Collective {
                        op,
                        collective: collective_op,
                        argument,
                    },
                    uniform_position: uniform,
                }),
                Statement::SubgroupGather {
                    mode,
                    argument,
                    result,
                } => self.scan.sites.push(Site {
                    result,
                    kind: SiteKind::Gather { mode, argument },
                    uniform_position: uniform,
                }),
                Statement::Call { function, .. } => self.scan.calls.push((function, uniform)),
                Statement::Block(ref inner) => {
                    let (f, c) = self.walk(inner, uniform);
                    left_function |= f;
                    left_construct |= c;
                }
                Statement::If {
                    condition,
                    ref accept,
                    ref reject,
                } => {
                    let branch_uniform = uniform && self.oracle.is_uniform(condition);
                    let (f1, c1) = self.walk(accept, branch_uniform);
                    let (f2, c2) = self.walk(reject, branch_uniform);
                    left_function |= f1 | f2;
                    left_construct |= c1 | c2;
                }
                Statement::Switch {
                    selector,
                    ref cases,
                } => {
                    let branch_uniform = uniform && self.oracle.is_uniform(selector);
                    for case in cases {
                        let (f, c) = self.walk(&case.body, branch_uniform);
                        left_function |= f;
                        left_construct |= c;
                    }
                }
                Statement::Loop {
                    ref body,
                    ref continuing,
                    ..
                } => {
                    // Loop bodies are conservatively non-uniform; their break/continue stay local.
                    let (f1, _) = self.walk(body, false);
                    let (f2, _) = self.walk(continuing, false);
                    left_function |= f1 | f2;
                }
                Statement::Return { .. } | Statement::Kill => left_function |= !uniform,
                Statement::Break | Statement::Continue => left_construct |= !uniform,
                _ => {}
            }
            if left_function || left_construct {
                uniform = false;
            }
        }
        (left_function, left_construct)
    }
}

pub(super) fn scan_function(module: &Module, function: &Function, is_entry: bool) -> FunctionScan {
    let mut walker = ControlFlowWalker {
        oracle: UniformityOracle {
            module,
            function,
            is_entry,
            memo: HashMap::new(),
            allow_readonly_storage: true,
            uniform_locals: BTreeSet::new(),
        },
        scan: FunctionScan {
            sites: Vec::new(),
            calls: Vec::new(),
        },
    };
    walker.walk(&function.body, true);
    walker.scan
}

fn root_local(
    function: &Function,
    expr: Handle<Expression>,
) -> Option<Handle<naga::LocalVariable>> {
    match function.expressions[expr] {
        Expression::LocalVariable(local) => Some(local),
        Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
            root_local(function, base)
        }
        _ => None,
    }
}

/// Returns `(root_local, is_whole_variable, dynamic_indices)` when `expr` addresses a
/// function-scope local variable.
fn local_access_info(
    function: &Function,
    expr: Handle<Expression>,
) -> Option<(Handle<naga::LocalVariable>, bool, Vec<Handle<Expression>>)> {
    let mut indices = Vec::new();
    let mut is_whole = true;
    let mut current = expr;
    loop {
        match function.expressions[current] {
            Expression::LocalVariable(local) => return Some((local, is_whole, indices)),
            Expression::AccessIndex { base, .. } => {
                is_whole = false;
                current = base;
            }
            Expression::Access { base, index } => {
                is_whole = false;
                indices.push(index);
                current = base;
            }
            _ => return None,
        }
    }
}

fn intersect_locals(
    a: &BTreeSet<Handle<naga::LocalVariable>>,
    b: &BTreeSet<Handle<naga::LocalVariable>>,
) -> BTreeSet<Handle<naga::LocalVariable>> {
    a.intersection(b).copied().collect()
}

fn merge_opt_locals(
    acc: &mut Option<BTreeSet<Handle<naga::LocalVariable>>>,
    next: Option<BTreeSet<Handle<naga::LocalVariable>>>,
) {
    match (acc.as_mut(), next) {
        (Some(existing), Some(other)) => existing.retain(|k| other.contains(k)),
        (None, Some(other)) => *acc = Some(other),
        (_, None) => {}
    }
}

/// Removes every function-scope `LocalVariable` that may be written, passed to a call, or
/// accessed by an atomic/ray-query anywhere inside `block`.
fn invalidate_mutated_locals(
    function: &Function,
    block: &Block,
    uniform_locals: &mut BTreeSet<Handle<naga::LocalVariable>>,
) {
    for statement in block.iter() {
        match *statement {
            Statement::Store { pointer, .. } => {
                if let Some(local) = root_local(function, pointer) {
                    uniform_locals.remove(&local);
                }
            }
            Statement::Call { ref arguments, .. } => {
                for &arg in arguments {
                    if let Some(local) = root_local(function, arg) {
                        uniform_locals.remove(&local);
                    }
                }
            }
            Statement::Atomic { pointer, .. } => {
                if let Some(local) = root_local(function, pointer) {
                    uniform_locals.remove(&local);
                }
            }
            Statement::RayQuery { query, .. } => {
                if let Some(local) = root_local(function, query) {
                    uniform_locals.remove(&local);
                }
            }
            Statement::Block(ref inner) => {
                invalidate_mutated_locals(function, inner, uniform_locals);
            }
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                invalidate_mutated_locals(function, accept, uniform_locals);
                invalidate_mutated_locals(function, reject, uniform_locals);
            }
            Statement::Switch { ref cases, .. } => {
                for case in cases {
                    invalidate_mutated_locals(function, &case.body, uniform_locals);
                }
            }
            Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => {
                invalidate_mutated_locals(function, body, uniform_locals);
                invalidate_mutated_locals(function, continuing, uniform_locals);
            }
            _ => {}
        }
    }
}

/// Returns `true` if `block` syntactically contains any `Return` or `Kill` statement.
fn block_has_return_or_kill(block: &Block) -> bool {
    block.iter().any(|statement| match *statement {
        Statement::Return { .. } | Statement::Kill => true,
        Statement::Block(ref inner) => block_has_return_or_kill(inner),
        Statement::If {
            ref accept,
            ref reject,
            ..
        } => block_has_return_or_kill(accept) || block_has_return_or_kill(reject),
        Statement::Switch { ref cases, .. } => {
            cases.iter().any(|c| block_has_return_or_kill(&c.body))
        }
        Statement::Loop {
            ref body,
            ref continuing,
            ..
        } => block_has_return_or_kill(body) || block_has_return_or_kill(continuing),
        _ => false,
    })
}

#[derive(Clone, Copy, Default)]
struct WalkOutcome {
    /// Non-uniform `return` or `kill` occurred.
    left_function: bool,
    /// Non-uniform `break` targeting the nearest enclosing breakable construct (`loop` or `switch`).
    left_break: bool,
    /// Non-uniform `continue` targeting the nearest enclosing `loop`.
    left_continue: bool,
    /// Every path through this block unconditionally exits (`return`/`kill`/`break`/`continue`).
    terminated: bool,
}

/// Walks one function in statement order and records, for every `ControlBarrier`, whether every
/// enclosing condition and all preceding control flow are proven workgroup-uniform under WGSL/Tint
/// uniformity rules. Naga's validator does not perform this check.
///
/// Tracks read-only `var<storage, read>` loads (with uniform indices), `arrayLength`, `ImageQuery`,
/// flow-sensitive function-scope `LocalVariable` uniformity (whole-variable vs. partial stores,
/// `Emit`-site SSA capture, call/atomic pointer invalidation), greatest-fixed-point uniform loop
/// invariants (including structured CFG `loop { ... switch pc { ... } }` dispatchers), and WGSL
/// §15.1 / Tint reconvergence after return-free non-uniform loops (while poisoning barriers inside
/// the loop and any locals mutated by it).
struct BarrierWalker<'a> {
    oracle: UniformityOracle<'a>,
    /// One entry per barrier, in the DFS order of [`retain_barriers`].
    proven: Vec<bool>,
    /// Per-enclosing-breakable-construct (`switch` or `loop`) intersection of `uniform_locals` at
    /// every `break` targeting that construct. Stored on the heap to keep recursion frames small.
    break_locals_stack: Vec<Option<BTreeSet<Handle<naga::LocalVariable>>>>,
    /// Per-enclosing-`loop` intersection of `uniform_locals` at every `continue` targeting that
    /// loop.
    continue_locals_stack: Vec<Option<BTreeSet<Handle<naga::LocalVariable>>>>,
    /// Collect [`Self::fresh_loads`] (see [`uniformize_fresh_workgroup_loads`]).
    collect_fresh: bool,
    /// Workgroup loads at a uniform address, in uniform control flow, with only function-local
    /// stores between them and the preceding workgroup barrier of their block.
    fresh_loads: Vec<Handle<Expression>>,
}

impl<'a> BarrierWalker<'a> {
    const MAX_LOOP_ITERS: usize = 32;
    const MAX_LOOP_DEPTH: usize = 4;

    fn run(module: &'a Module, function: &'a Function, is_entry: bool) -> Vec<bool> {
        Self::run_with(module, function, is_entry, false).0
    }

    fn run_with(
        module: &'a Module,
        function: &'a Function,
        is_entry: bool,
        collect_fresh: bool,
    ) -> (Vec<bool>, Vec<Handle<Expression>>) {
        let mut walker = BarrierWalker {
            oracle: UniformityOracle {
                module,
                function,
                is_entry,
                memo: HashMap::new(),
                allow_readonly_storage: true,
                uniform_locals: BTreeSet::new(),
            },
            proven: Vec::new(),
            break_locals_stack: Vec::new(),
            continue_locals_stack: Vec::new(),
            collect_fresh,
            fresh_loads: Vec::new(),
        };
        if is_entry {
            // In WGSL, function-scope `var`s without an initializer are zero-initialized (uniform);
            // initialized `var`s are uniform when their initializer expression is uniform.
            let mut initial_uniform = BTreeSet::new();
            for (local_handle, local_var) in function.local_variables.iter() {
                let init_uniform = local_var
                    .init
                    .is_none_or(|init| walker.oracle.is_uniform(init));
                if init_uniform {
                    initial_uniform.insert(local_handle);
                }
            }
            walker.oracle.uniform_locals = initial_uniform;
            walker.oracle.memo.clear();
        }
        // Barrier-bearing helpers need a call-context proof; treat them as unproven for now.
        walker.walk(&function.body, is_entry, true, 0);
        (walker.proven, walker.fresh_loads)
    }

    /// `true` when `handle` loads a scalar from a `var<workgroup>` (or one element of a
    /// workgroup array) at a uniform address.
    fn is_uniform_workgroup_load(&mut self, handle: Handle<Expression>) -> bool {
        let Expression::Load { pointer } = self.oracle.function.expressions[handle] else {
            return false;
        };
        let index = match self.oracle.function.expressions[pointer] {
            Expression::Access { index, .. } => Some(index),
            _ => None,
        };
        workgroup_load_scalar(self.oracle.module, self.oracle.function, pointer).is_some()
            && index.is_none_or(|index| self.oracle.is_uniform(index))
    }

    fn record_break_locals(&mut self) {
        if let Some(slot) = self.break_locals_stack.last_mut() {
            merge_opt_locals(slot, Some(self.oracle.uniform_locals.clone()));
        }
    }

    fn record_continue_locals(&mut self) {
        if let Some(slot) = self.continue_locals_stack.last_mut() {
            merge_opt_locals(slot, Some(self.oracle.uniform_locals.clone()));
        }
    }

    fn walk(
        &mut self,
        block: &Block,
        mut uniform: bool,
        record: bool,
        loop_depth: usize,
    ) -> WalkOutcome {
        let mut out = WalkOutcome::default();
        // No workgroup write since this block's last workgroup barrier.
        let mut fresh = false;

        for statement in block.iter() {
            match *statement {
                Statement::Emit(_) | Statement::ControlBarrier(_) => {}
                Statement::Store { pointer, .. }
                    if root_local(self.oracle.function, pointer).is_some() => {}
                _ => fresh = false,
            }
            match *statement {
                Statement::Emit(ref range) => {
                    // Evaluate and freeze each emitted SSA expression at its exact program point
                    // so subsequent mutations to a `LocalVariable` cannot retroactively alter
                    // uniformity of an earlier `Load`.
                    for handle in range.clone() {
                        self.oracle.memo.remove(&handle);
                        let _ = self.oracle.is_uniform(handle);
                        if self.collect_fresh
                            && fresh
                            && record
                            && uniform
                            && !out.terminated
                            && self.is_uniform_workgroup_load(handle)
                        {
                            self.fresh_loads.push(handle);
                        }
                    }
                }
                Statement::Store { pointer, value } => {
                    if !out.terminated {
                        self.walk_store(pointer, value, uniform);
                    }
                }
                Statement::Call {
                    function,
                    ref arguments,
                    result,
                } => {
                    if let Some(res) = result {
                        // A pure helper's result depends only on its arguments (as in Tint).
                        let uniform = is_pure_value_function(
                            self.oracle.module,
                            &self.oracle.module.functions[function],
                        ) && arguments.iter().all(|&arg| self.oracle.is_uniform(arg));
                        self.oracle.memo.insert(res, uniform);
                    }
                    if !out.terminated {
                        for &arg in arguments {
                            if let Some(local) = root_local(self.oracle.function, arg) {
                                self.oracle.uniform_locals.remove(&local);
                            }
                        }
                    }
                }
                Statement::Atomic {
                    pointer, result, ..
                } => {
                    if !out.terminated
                        && let Some(local) = root_local(self.oracle.function, pointer)
                    {
                        self.oracle.uniform_locals.remove(&local);
                    }
                    if let Some(res) = result {
                        self.oracle.memo.insert(res, false);
                    }
                }
                Statement::WorkGroupUniformLoad { result, .. } => {
                    self.oracle.memo.insert(result, true);
                }
                Statement::SubgroupBallot { result, .. }
                | Statement::SubgroupCollectiveOperation { result, .. }
                | Statement::SubgroupGather { result, .. } => {
                    self.oracle.memo.insert(result, false);
                }
                Statement::RayQuery { query, .. } => {
                    if !out.terminated
                        && let Some(local) = root_local(self.oracle.function, query)
                    {
                        self.oracle.uniform_locals.remove(&local);
                    }
                }
                Statement::ControlBarrier(flags) => {
                    if record {
                        self.proven.push(uniform);
                    }
                    if flags.contains(naga::Barrier::WORK_GROUP) {
                        fresh = true;
                    }
                }
                Statement::Block(ref inner) => {
                    let o = self.walk(inner, uniform, record, loop_depth);
                    if !out.terminated {
                        out.left_function |= o.left_function;
                        out.left_break |= o.left_break;
                        out.left_continue |= o.left_continue;
                        out.terminated |= o.terminated;
                    }
                }
                Statement::If {
                    condition,
                    ref accept,
                    ref reject,
                } => {
                    let o = self.walk_if(
                        condition,
                        accept,
                        reject,
                        uniform,
                        out.terminated,
                        record,
                        loop_depth,
                    );
                    if !out.terminated {
                        out.left_function |= o.left_function;
                        out.left_break |= o.left_break;
                        out.left_continue |= o.left_continue;
                        out.terminated |= o.terminated;
                    }
                }
                Statement::Switch {
                    selector,
                    ref cases,
                } => {
                    let o = self.walk_switch(
                        selector,
                        cases,
                        uniform,
                        out.terminated,
                        record,
                        loop_depth,
                    );
                    if !out.terminated {
                        out.left_function |= o.left_function;
                        out.left_continue |= o.left_continue;
                        out.terminated |= o.terminated;
                    }
                }
                Statement::Loop {
                    ref body,
                    ref continuing,
                    break_if,
                } => {
                    let o = self.walk_loop(
                        body,
                        continuing,
                        break_if,
                        uniform,
                        out.terminated,
                        record,
                        loop_depth,
                    );
                    if !out.terminated {
                        out.left_function |= o.left_function;
                    }
                }
                Statement::Return { .. } | Statement::Kill => {
                    if !out.terminated {
                        out.left_function |= !uniform;
                        out.terminated = true;
                    }
                }
                Statement::Break => {
                    if !out.terminated {
                        out.left_break |= !uniform;
                        self.record_break_locals();
                        out.terminated = true;
                    }
                }
                Statement::Continue => {
                    if !out.terminated {
                        out.left_continue |= !uniform;
                        self.record_continue_locals();
                        out.terminated = true;
                    }
                }
                _ => {}
            }
            if out.left_function || out.left_break || out.left_continue {
                uniform = false;
            }
        }

        out
    }

    #[inline(never)]
    fn walk_store(
        &mut self,
        pointer: Handle<Expression>,
        value: Handle<Expression>,
        uniform: bool,
    ) {
        if let Some((local, is_whole, indices)) = local_access_info(self.oracle.function, pointer) {
            let store_uniform = uniform
                && self.oracle.is_uniform(value)
                && indices.iter().all(|&idx| self.oracle.is_uniform(idx));
            if is_whole {
                if store_uniform {
                    self.oracle.uniform_locals.insert(local);
                } else {
                    self.oracle.uniform_locals.remove(&local);
                }
            } else if !store_uniform {
                // WGSL/Tint tracks uniformity at whole-variable granularity: a partial
                // store never restores uniformity and poisons the variable if non-uniform.
                self.oracle.uniform_locals.remove(&local);
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn walk_if(
        &mut self,
        condition: Handle<Expression>,
        accept: &Block,
        reject: &Block,
        uniform: bool,
        outer_terminated: bool,
        record: bool,
        loop_depth: usize,
    ) -> WalkOutcome {
        let branch = uniform && self.oracle.is_uniform(condition);
        let pre_locals = self.oracle.uniform_locals.clone();
        let o1 = self.walk(accept, branch, record, loop_depth);
        let post_accept = std::mem::replace(&mut self.oracle.uniform_locals, pre_locals);
        let o2 = self.walk(reject, branch, record, loop_depth);
        let post_reject = std::mem::take(&mut self.oracle.uniform_locals);
        self.oracle.uniform_locals =
            if !outer_terminated && branch && o1.terminated && !o2.terminated {
                post_reject
            } else if !outer_terminated && branch && o2.terminated && !o1.terminated {
                post_accept
            } else {
                intersect_locals(&post_accept, &post_reject)
            };
        WalkOutcome {
            left_function: o1.left_function | o2.left_function,
            left_break: o1.left_break | o2.left_break,
            left_continue: o1.left_continue | o2.left_continue,
            terminated: o1.terminated && o2.terminated,
        }
    }

    #[inline(never)]
    fn walk_switch(
        &mut self,
        selector: Handle<Expression>,
        cases: &[naga::SwitchCase],
        uniform: bool,
        outer_terminated: bool,
        record: bool,
        loop_depth: usize,
    ) -> WalkOutcome {
        let branch = uniform && self.oracle.is_uniform(selector);
        let pre_locals = self.oracle.uniform_locals.clone();
        let mut exit_locals: Option<BTreeSet<Handle<naga::LocalVariable>>> = None;
        let mut fallthrough_locals: Option<BTreeSet<Handle<naga::LocalVariable>>> = None;
        let mut fallthrough_uniform = branch;
        let mut switch_left_function = false;
        let mut switch_left_continue = false;
        let mut has_default = false;
        let mut all_terminated_without_break = true;

        for case in cases {
            if case.value == naga::SwitchValue::Default {
                has_default = true;
            }
            let case_uniform = if let Some(ft_locals) = fallthrough_locals.take() {
                self.oracle.uniform_locals = intersect_locals(&pre_locals, &ft_locals);
                branch && fallthrough_uniform
            } else {
                self.oracle.uniform_locals = pre_locals.clone();
                branch
            };
            self.break_locals_stack.push(None);
            let o = self.walk(&case.body, case_uniform, record, loop_depth);
            let case_break_locals = self.break_locals_stack.pop().flatten();
            switch_left_function |= o.left_function;
            switch_left_continue |= o.left_continue;
            if case_break_locals.is_some() {
                all_terminated_without_break = false;
                merge_opt_locals(&mut exit_locals, case_break_locals);
            }
            if !o.terminated {
                if case.fall_through {
                    fallthrough_locals = Some(self.oracle.uniform_locals.clone());
                    fallthrough_uniform =
                        case_uniform && !o.left_function && !o.left_break && !o.left_continue;
                } else {
                    all_terminated_without_break = false;
                    merge_opt_locals(&mut exit_locals, Some(self.oracle.uniform_locals.clone()));
                }
            }
        }
        if let Some(ft_locals) = fallthrough_locals {
            all_terminated_without_break = false;
            merge_opt_locals(&mut exit_locals, Some(ft_locals));
        }
        if !has_default {
            all_terminated_without_break = false;
            merge_opt_locals(&mut exit_locals, Some(pre_locals.clone()));
        }
        self.oracle.uniform_locals = exit_locals.unwrap_or(pre_locals);
        WalkOutcome {
            left_function: switch_left_function,
            // A `break` inside a `switch` leaves only the `switch`; all non-returning,
            // non-continuing lanes reconverge at the `switch` merge.
            left_break: false,
            left_continue: switch_left_continue,
            terminated: !outer_terminated && has_default && all_terminated_without_break,
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn walk_loop(
        &mut self,
        body: &Block,
        continuing: &Block,
        break_if: Option<Handle<Expression>>,
        uniform: bool,
        outer_terminated: bool,
        record: bool,
        loop_depth: usize,
    ) -> WalkOutcome {
        let pre_loop_locals = self.oracle.uniform_locals.clone();
        if uniform && !outer_terminated && is_one_shot_loop(body, continuing, break_if) {
            // No back-edge: the body runs at most once in the loop's own uniformity, like a
            // forward jump (Tint agrees). A non-uniform `break` only makes the rest of the body
            // non-uniform; every invocation reconverges after the loop.
            self.break_locals_stack.push(None);
            self.continue_locals_stack.push(None);
            let ob = self.walk(body, true, record, loop_depth + 1);
            let _ = self.break_locals_stack.pop();
            let _ = self.continue_locals_stack.pop();
            let mut post_locals = pre_loop_locals;
            invalidate_mutated_locals(self.oracle.function, body, &mut post_locals);
            self.oracle.uniform_locals = post_locals;
            return WalkOutcome {
                left_function: ob.left_function,
                ..WalkOutcome::default()
            };
        }
        let mut converged: Option<(
            BTreeSet<Handle<naga::LocalVariable>>,
            Option<BTreeSet<Handle<naga::LocalVariable>>>,
            BTreeSet<Handle<naga::LocalVariable>>,
        )> = None;

        if uniform && !outer_terminated && loop_depth < Self::MAX_LOOP_DEPTH {
            let mut header_locals = pre_loop_locals.clone();
            for _ in 0..Self::MAX_LOOP_ITERS {
                self.oracle.uniform_locals = header_locals.clone();
                self.break_locals_stack.push(None);
                self.continue_locals_stack.push(None);
                let ob = self.walk(body, true, false, loop_depth + 1);
                let mut loop_exit = self.break_locals_stack.pop().flatten();
                let mut cont_entry = self.continue_locals_stack.pop().flatten();
                if ob.left_function || ob.left_break || ob.left_continue {
                    break;
                }
                if !ob.terminated {
                    merge_opt_locals(&mut cont_entry, Some(self.oracle.uniform_locals.clone()));
                }
                let next_header = if let Some(ref cl) = cont_entry {
                    self.oracle.uniform_locals = cl.clone();
                    self.break_locals_stack.push(None);
                    self.continue_locals_stack.push(None);
                    let oc = self.walk(continuing, true, false, loop_depth + 1);
                    let _ = self.break_locals_stack.pop();
                    let _ = self.continue_locals_stack.pop();
                    if oc.left_function || oc.left_break || oc.left_continue {
                        break;
                    }
                    if let Some(bif) = break_if {
                        if !self.oracle.is_uniform(bif) {
                            break;
                        }
                        merge_opt_locals(&mut loop_exit, Some(self.oracle.uniform_locals.clone()));
                    }
                    if oc.terminated {
                        header_locals.clone()
                    } else {
                        intersect_locals(&header_locals, &self.oracle.uniform_locals)
                    }
                } else {
                    header_locals.clone()
                };
                if next_header == header_locals {
                    let final_exit = loop_exit.unwrap_or_else(|| header_locals.clone());
                    converged = Some((header_locals, cont_entry, final_exit));
                    break;
                }
                header_locals = next_header;
            }
        }

        if let Some((inv_header, cont_entry, final_exit)) = converged {
            if record {
                self.oracle.uniform_locals = inv_header;
                self.break_locals_stack.push(None);
                self.continue_locals_stack.push(None);
                let _ = self.walk(body, true, true, loop_depth + 1);
                let _ = self.break_locals_stack.pop();
                let _ = self.continue_locals_stack.pop();

                let (cont_uniform, cont_locals) = match cont_entry {
                    Some(cl) => (true, cl),
                    None => (false, self.oracle.uniform_locals.clone()),
                };
                self.oracle.uniform_locals = cont_locals;
                self.break_locals_stack.push(None);
                self.continue_locals_stack.push(None);
                let _ = self.walk(continuing, cont_uniform, true, loop_depth + 1);
                let _ = self.break_locals_stack.pop();
                let _ = self.continue_locals_stack.pop();
            }
            self.oracle.uniform_locals = final_exit;
            WalkOutcome::default()
        } else {
            self.oracle.uniform_locals = pre_loop_locals.clone();
            self.break_locals_stack.push(None);
            self.continue_locals_stack.push(None);
            let ob = self.walk(body, false, record, loop_depth + 1);
            let oc = self.walk(continuing, false, record, loop_depth + 1);
            let _ = self.break_locals_stack.pop();
            let _ = self.continue_locals_stack.pop();

            // Per WGSL §15.1 / Tint uniformity analysis, all invocations entering a return-free
            // loop reconverge after the loop exits, while any local mutated anywhere inside the
            // non-uniform loop loses uniformity.
            let mut post_locals = pre_loop_locals;
            invalidate_mutated_locals(self.oracle.function, body, &mut post_locals);
            invalidate_mutated_locals(self.oracle.function, continuing, &mut post_locals);
            self.oracle.uniform_locals = post_locals;

            let left_function = ob.left_function
                || oc.left_function
                || block_has_return_or_kill(body)
                || block_has_return_or_kill(continuing);
            WalkOutcome {
                left_function,
                // `break` and `continue` inside a loop target only this loop.
                left_break: false,
                left_continue: false,
                terminated: false,
            }
        }
    }
}

/// The scalar loaded through `pointer` when it addresses a scalar or atomic `var<workgroup>`, or
/// one element of a workgroup array of them.
fn workgroup_load_scalar(
    module: &Module,
    function: &Function,
    pointer: Handle<Expression>,
) -> Option<naga::Scalar> {
    let (global, element) = match function.expressions[pointer] {
        Expression::GlobalVariable(global) => (global, false),
        Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
            match function.expressions[base] {
                Expression::GlobalVariable(global) => (global, true),
                _ => return None,
            }
        }
        _ => return None,
    };
    let var = &module.global_variables[global];
    if var.space != AddressSpace::WorkGroup {
        return None;
    }
    let pointee = match module.types[var.ty].inner {
        TypeInner::Array { base, .. } if element => &module.types[base].inner,
        ref inner if !element => inner,
        _ => return None,
    };
    match *pointee {
        TypeInner::Scalar(scalar) | TypeInner::Atomic(scalar) => Some(scalar),
        _ => None,
    }
}

/// Turn workgroup loads that every invocation performs at the same address right after a
/// workgroup barrier into `workgroupUniformLoad`, and return how many were rewritten.
///
/// RDNA2 broadcasts a workgroup-wide result as `s_barrier; ds_read v, <const addr>;
/// v_readfirstlane s, v; s_cbranch ...` and then runs more `s_barrier`s under that branch. The
/// branch is workgroup-uniform on hardware (every wave reads the same LDS word after the
/// barrier), but a plain load is non-uniform to WGSL, so those barriers could not be proven and
/// were skipped. `workgroupUniformLoad` returns the same word with a uniform result; its extra
/// barriers are only placed where every invocation already is (uniform control flow).
/// Rewriting can make more code uniform, so this repeats until nothing new is found.
pub(crate) fn uniformize_fresh_workgroup_loads(module: &mut Module) -> usize {
    let mut rewritten = 0;
    for index in 0..module.entry_points.len() {
        if module.entry_points[index].stage != naga::ShaderStage::Compute {
            continue;
        }
        for _ in 0..8 {
            let (_, loads) =
                BarrierWalker::run_with(module, &module.entry_points[index].function, true, true);
            if loads.is_empty() {
                break;
            }
            let mut results = Vec::with_capacity(loads.len());
            for load in loads {
                let function = &module.entry_points[index].function;
                let Expression::Load { pointer } = function.expressions[load] else {
                    continue;
                };
                let Some(scalar) = workgroup_load_scalar(module, function, pointer) else {
                    continue;
                };
                let ty = module.types.insert(
                    Type {
                        name: None,
                        inner: TypeInner::Scalar(scalar),
                    },
                    naga::Span::UNDEFINED,
                );
                module.entry_points[index].function.expressions[load] =
                    Expression::WorkGroupUniformLoadResult { ty };
                results.push((load, pointer));
            }
            rewritten += results.len();
            let results: HashMap<_, _> = results.into_iter().collect();
            emit_uniform_loads(&mut module.entry_points[index].function.body, &results);
        }
    }
    rewritten
}

/// Split every `Emit` that covers a key of `results` and emit that expression through a
/// `WorkGroupUniformLoad` of its pointer instead.
fn emit_uniform_loads(
    block: &mut Block,
    results: &HashMap<Handle<Expression>, Handle<Expression>>,
) {
    let old = std::mem::take(block);
    for (mut statement, span) in old.span_into_iter() {
        match statement {
            Statement::Emit(ref range) if range.clone().any(|h| results.contains_key(&h)) => {
                let mut first = None;
                for handle in range.clone() {
                    if let Some(&pointer) = results.get(&handle) {
                        if let Some((a, b)) = first.take() {
                            block.push(Statement::Emit(naga::Range::new_from_bounds(a, b)), span);
                        }
                        block.push(
                            Statement::WorkGroupUniformLoad {
                                pointer,
                                result: handle,
                            },
                            span,
                        );
                    } else {
                        first = Some((first.map_or(handle, |(a, _)| a), handle));
                    }
                }
                if let Some((a, b)) = first {
                    block.push(Statement::Emit(naga::Range::new_from_bounds(a, b)), span);
                }
                continue;
            }
            Statement::Block(ref mut inner) => emit_uniform_loads(inner, results),
            Statement::If {
                ref mut accept,
                ref mut reject,
                ..
            } => {
                emit_uniform_loads(accept, results);
                emit_uniform_loads(reject, results);
            }
            Statement::Switch { ref mut cases, .. } => {
                for case in cases {
                    emit_uniform_loads(&mut case.body, results);
                }
            }
            Statement::Loop {
                ref mut body,
                ref mut continuing,
                ..
            } => {
                emit_uniform_loads(body, results);
                emit_uniform_loads(continuing, results);
            }
            _ => {}
        }
        block.push(statement, span);
    }
}

/// `true` for a helper that only computes a value from its value arguments: no pointer
/// arguments, no globals, calls, atomics, barriers, or other side effects.
fn is_pure_value_function(module: &Module, function: &Function) -> bool {
    fn pure_block(block: &Block) -> bool {
        block.iter().all(|statement| match *statement {
            Statement::Emit(_)
            | Statement::Return { .. }
            | Statement::Break
            | Statement::Continue => true,
            Statement::Store { .. } => true,
            Statement::Block(ref inner) => pure_block(inner),
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => pure_block(accept) && pure_block(reject),
            Statement::Switch { ref cases, .. } => cases.iter().all(|c| pure_block(&c.body)),
            Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => pure_block(body) && pure_block(continuing),
            _ => false,
        })
    }
    function.arguments.iter().all(|arg| {
        arg.binding.is_none() && !matches!(module.types[arg.ty].inner, TypeInner::Pointer { .. })
    }) && function.expressions.iter().all(|(_, expression)| {
        matches!(
            *expression,
            Expression::Literal(_)
                | Expression::Constant(_)
                | Expression::ZeroValue(_)
                | Expression::FunctionArgument(_)
                | Expression::LocalVariable(_)
                | Expression::Compose { .. }
                | Expression::Splat { .. }
                | Expression::Swizzle { .. }
                | Expression::Access { .. }
                | Expression::AccessIndex { .. }
                | Expression::Load { .. }
                | Expression::Unary { .. }
                | Expression::Binary { .. }
                | Expression::Select { .. }
                | Expression::Relational { .. }
                | Expression::Math { .. }
                | Expression::As { .. }
        )
    }) && pure_block(&function.body)
}

/// A `loop` without a back-edge: its body ends in `break`/`return` and never `continue`s.
fn is_one_shot_loop(
    body: &Block,
    continuing: &Block,
    break_if: Option<Handle<Expression>>,
) -> bool {
    fn continues(block: &Block) -> bool {
        block.iter().any(|statement| match *statement {
            Statement::Continue => true,
            Statement::Block(ref inner) => continues(inner),
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => continues(accept) || continues(reject),
            Statement::Switch { ref cases, .. } => cases.iter().any(|c| continues(&c.body)),
            _ => false,
        })
    }
    continuing.is_empty()
        && break_if.is_none()
        && matches!(
            body.last(),
            Some(Statement::Break | Statement::Return { .. } | Statement::Kill)
        )
        && !continues(body)
}

/// Visit every `ControlBarrier` in the same DFS order as [`BarrierWalker`]; returning `false`
/// from `keep` removes that barrier.
fn retain_barriers(block: &mut Block, keep: &mut dyn FnMut(naga::Barrier) -> bool) {
    let old = std::mem::take(block);
    for (mut statement, span) in old.span_into_iter() {
        match statement {
            Statement::ControlBarrier(flags) => {
                if !keep(flags) {
                    continue;
                }
            }
            Statement::Block(ref mut inner) => retain_barriers(inner, keep),
            Statement::If {
                ref mut accept,
                ref mut reject,
                ..
            } => {
                retain_barriers(accept, keep);
                retain_barriers(reject, keep);
            }
            Statement::Switch { ref mut cases, .. } => {
                for case in cases {
                    retain_barriers(&mut case.body, keep);
                }
            }
            Statement::Loop {
                ref mut body,
                ref mut continuing,
                ..
            } => {
                retain_barriers(body, keep);
                retain_barriers(continuing, keep);
            }
            _ => {}
        }
        block.push(statement, span);
    }
}

/// `true` when every barrier in the module is proven to sit in workgroup-uniform control flow.
pub(crate) fn barriers_are_workgroup_uniform(module: &Module) -> bool {
    let all_proven = |function, is_entry| {
        BarrierWalker::run(module, function, is_entry)
            .iter()
            .all(|&proven| proven)
    };
    module
        .functions
        .iter()
        .all(|(_, function)| all_proven(function, false))
        && module
            .entry_points
            .iter()
            .all(|entry| all_proven(&entry.function, true))
}

/// Number of entry-point barriers carrying `flags` that [`drop_unproven_barriers`] would remove.
pub(crate) fn unproven_barrier_count(module: &Module, flags: naga::Barrier) -> usize {
    let mut module = module.clone();
    drop_unproven_barriers(&mut module, flags)
}

/// Remove entry-point barriers carrying `flags` (the RDNA2 `s_barrier` lowering marks its
/// barriers with `STORAGE`) that are not proven workgroup-uniform, and return how many were
/// removed. Barriers in helpers and barriers without `flags` (LDS / cross-lane emulation) are
/// left untouched.
pub(crate) fn drop_unproven_barriers(module: &mut Module, flags: naga::Barrier) -> usize {
    let mut dropped = 0;
    for index in 0..module.entry_points.len() {
        let proven = BarrierWalker::run(module, &module.entry_points[index].function, true);
        let mut ordinal = 0;
        retain_barriers(
            &mut module.entry_points[index].function.body,
            &mut |barrier| {
                let keep = proven[ordinal] || !barrier.contains(flags);
                ordinal += 1;
                dropped += usize::from(!keep);
                keep
            },
        );
    }
    dropped
}

/// Hoist barriers out of two-armed branches whose arms each contain the same number of top-level
/// barriers and no other barrier:
///
/// `if c { A0; barrier; A1 } else { B0; barrier; B1 }` becomes
/// `if c { A0 } else { B0 }; barrier; if c { A1 } else { B1 }`.
///
/// RDNA2 NGG / mesh code uses this shape for wave-split LDS hand-offs (wave 0 writes, every wave
/// meets at `s_barrier`, the others read). A scalar branch is wave-uniform and `s_barrier` counts
/// waves, so on hardware every wave arrives at the k-th barrier of whichever arm it took; the
/// split form has every invocation meet at one shared barrier at the same point, which keeps
/// that ordering while moving the barrier out of the divergent branch. The condition expression
/// is evaluated once, before the original branch, so reusing it is exact. Arms whose pre-barrier
/// segments can leave the construct (`return`, `kill`, `break`, `continue`) are left alone.
///
/// An expression emitted before a barrier and used after it in the same arm would fall out of
/// scope, so callers must validate the result and keep the original module if validation fails.
pub(crate) fn split_paired_branch_barriers(module: &mut Module) -> usize {
    let mut split = 0;
    for (_, function) in module.functions.iter_mut() {
        split += split_block(&mut function.body);
    }
    for entry in &mut module.entry_points {
        split += split_block(&mut entry.function.body);
    }
    split
}

fn split_block(block: &mut Block) -> usize {
    let mut split = 0;
    let old = std::mem::take(block);
    for (mut statement, span) in old.span_into_iter() {
        match statement {
            Statement::Block(ref mut inner) => split += split_block(inner),
            Statement::If {
                ref mut accept,
                ref mut reject,
                ..
            } => {
                split += split_block(accept);
                split += split_block(reject);
            }
            Statement::Switch { ref mut cases, .. } => {
                for case in cases {
                    split += split_block(&mut case.body);
                }
            }
            Statement::Loop {
                ref mut body,
                ref mut continuing,
                ..
            } => {
                split += split_block(body);
                split += split_block(continuing);
            }
            _ => {}
        }
        let Statement::If {
            condition,
            accept,
            reject,
        } = statement
        else {
            block.push(statement, span);
            continue;
        };
        let (accept_cuts, reject_cuts) = match (barrier_cuts(&accept), barrier_cuts(&reject)) {
            (Some(a), Some(r)) if !a.is_empty() && a.len() == r.len() => (a, r),
            _ => {
                block.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
                continue;
            }
        };
        split += 1;
        let flags: Vec<naga::Barrier> = accept_cuts
            .iter()
            .zip(&reject_cuts)
            .map(|(&a, &r)| barrier_flags(&accept[a]) | barrier_flags(&reject[r]))
            .collect();
        let accept_segments = cut_segments(accept, &accept_cuts);
        let reject_segments = cut_segments(reject, &reject_cuts);
        for (k, (a, r)) in accept_segments.into_iter().zip(reject_segments).enumerate() {
            if k > 0 {
                block.push(Statement::ControlBarrier(flags[k - 1]), span);
            }
            if !a.is_empty() || !r.is_empty() {
                block.push(
                    Statement::If {
                        condition,
                        accept: a,
                        reject: r,
                    },
                    span,
                );
            }
        }
    }
    split
}

fn barrier_flags(statement: &Statement) -> naga::Barrier {
    match *statement {
        Statement::ControlBarrier(flags) => flags,
        _ => naga::Barrier::empty(),
    }
}

/// Indices of `block`'s top-level barriers, or `None` when a barrier is nested deeper or a
/// pre-barrier segment can leave the construct.
fn barrier_cuts(block: &Block) -> Option<Vec<usize>> {
    let mut cuts = Vec::new();
    let mut segment_exits = false;
    for (index, statement) in block.iter().enumerate() {
        if let Statement::ControlBarrier(_) = *statement {
            if segment_exits {
                return None;
            }
            cuts.push(index);
            continue;
        }
        let (has_barrier, exits) = barrier_and_exit(statement, false);
        if has_barrier {
            return None;
        }
        segment_exits |= exits;
    }
    Some(cuts)
}

/// Whether `statement` contains a barrier, and whether it can leave the enclosing construct
/// (`break` / `continue` count only outside nested loops and switches).
fn barrier_and_exit(statement: &Statement, in_breakable: bool) -> (bool, bool) {
    let block = |body: &Block, breakable: bool| {
        body.iter().fold((false, false), |(barrier, exit), s| {
            let (b, e) = barrier_and_exit(s, breakable);
            (barrier | b, exit | e)
        })
    };
    match *statement {
        Statement::ControlBarrier(_) => (true, false),
        Statement::Return { .. } | Statement::Kill => (false, true),
        Statement::Break | Statement::Continue => (false, !in_breakable),
        Statement::Block(ref inner) => block(inner, in_breakable),
        Statement::If {
            ref accept,
            ref reject,
            ..
        } => {
            let (b1, e1) = block(accept, in_breakable);
            let (b2, e2) = block(reject, in_breakable);
            (b1 | b2, e1 | e2)
        }
        Statement::Switch { ref cases, .. } => {
            cases.iter().fold((false, false), |(barrier, exit), case| {
                let (b, e) = block(&case.body, true);
                (barrier | b, exit | e)
            })
        }
        Statement::Loop {
            ref body,
            ref continuing,
            ..
        } => {
            let (b1, e1) = block(body, true);
            let (b2, e2) = block(continuing, true);
            (b1 | b2, e1 | e2)
        }
        _ => (false, false),
    }
}

/// Split `block` at the top-level statement indices in `cuts`, dropping the statements there.
fn cut_segments(block: Block, cuts: &[usize]) -> Vec<Block> {
    let mut segments = vec![Block::new()];
    let mut next_cut = cuts.iter().copied().peekable();
    for (index, (statement, span)) in block.span_into_iter().enumerate() {
        if next_cut.peek() == Some(&index) {
            next_cut.next();
            segments.push(Block::new());
        } else {
            segments.last_mut().unwrap().push(statement, span);
        }
    }
    segments
}

/// Per-function call context: reaching entry points and uniform entry.
pub(super) struct CallContext {
    pub(super) entries: BTreeSet<usize>,
    pub(super) uniformly_entered: bool,
}

pub(super) fn compute_call_contexts(
    module: &Module,
    scans: &BTreeMap<FnRef, FunctionScan>,
) -> BTreeMap<FnRef, CallContext> {
    let mut contexts: BTreeMap<FnRef, CallContext> = BTreeMap::new();
    for index in 0..module.entry_points.len() {
        contexts.insert(
            FnRef::Entry(index),
            CallContext {
                entries: BTreeSet::from([index]),
                uniformly_entered: true,
            },
        );
    }
    // Incoming call sites per callee: (caller, uniform position).
    let mut incoming: HashMap<Handle<Function>, Vec<(FnRef, bool)>> = HashMap::new();
    for (&caller, scan) in scans {
        for &(callee, uniform) in &scan.calls {
            incoming.entry(callee).or_default().push((caller, uniform));
        }
    }
    // naga requires callees to precede callers, so descending handle order visits every caller
    // before its callees.
    let handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for &handle in handles.iter().rev() {
        let mut context = CallContext {
            entries: BTreeSet::new(),
            uniformly_entered: true,
        };
        let mut reached = false;
        for &(caller, uniform) in incoming.get(&handle).into_iter().flatten() {
            if let Some(caller_context) = contexts.get(&caller)
                && !caller_context.entries.is_empty()
            {
                reached = true;
                context
                    .entries
                    .extend(caller_context.entries.iter().copied());
                context.uniformly_entered &= uniform && caller_context.uniformly_entered;
            }
        }
        if !reached {
            context.uniformly_entered = false;
        }
        contexts.insert(FnRef::Function(handle), context);
    }
    contexts
}

#[cfg(test)]
mod barrier_tests {
    use super::{
        BarrierWalker, barriers_are_workgroup_uniform, drop_unproven_barriers, retain_barriers,
        split_paired_branch_barriers,
    };

    #[test]
    fn accepts_only_proven_workgroup_uniform_control_flow() {
        let body = |code: &str| {
            format!(
                "@compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {{ {code} }}"
            )
        };
        for (code, expected) in [
            ("if (group.x < 4u) { workgroupBarrier(); }", true),
            ("if (lane < 4u) { workgroupBarrier(); }", false),
            ("if (lane < 4u) { return; } workgroupBarrier();", false),
            (
                "loop { if (lane < 4u) { break; } } workgroupBarrier();",
                true,
            ),
            (
                "loop { if (lane < 4u) { return; } break; } workgroupBarrier();",
                false,
            ),
            (
                "loop { if (group.x < 4u) { return; } if (lane < 4u) { break; } } workgroupBarrier();",
                false,
            ),
            ("loop { workgroupBarrier(); break; }", true),
            ("if (lane < 4u) { let a = 1u; } workgroupBarrier();", true),
        ] {
            let module = naga::front::wgsl::parse_str(&body(code)).unwrap();
            assert_eq!(barriers_are_workgroup_uniform(&module), expected, "{code}");
        }
    }

    #[test]
    fn loop_proof_rejects_varying_initialization_exits_and_mutation() {
        let prefix = "@compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) { ";
        for (code, expected) in [
            (
                "var x: u32; loop { workgroupBarrier(); x = x + 1u; if (x >= 4u) { break; } }",
                true,
            ),
            (
                "var x: u32; loop { x = x + 1u; if (x >= 4u) { break; } } workgroupBarrier();",
                true,
            ),
            (
                "var x: u32; x = lane; loop { workgroupBarrier(); x = x + 1u; if (x >= 4u) { break; } }",
                false,
            ),
            (
                "var x: u32; if (lane < 4u) { x = 1u; } loop { workgroupBarrier(); x = x + 1u; if (x >= 4u) { break; } }",
                false,
            ),
            (
                "var x: u32; loop { workgroupBarrier(); x = x + 1u; if (lane < 4u) { break; } }",
                false,
            ),
            (
                "var x: u32; if (lane < 4u) { return; } loop { x = x + 1u; if (x >= 4u) { break; } } workgroupBarrier();",
                false,
            ),
        ] {
            let module = naga::front::wgsl::parse_str(&format!("{prefix}{code} }}")).unwrap();
            assert_eq!(barriers_are_workgroup_uniform(&module), expected, "{code}");
        }
        let helper = "fn overwrite(p: ptr<function, u32>, lane: u32) { *p = lane; }";
        let code = "var x: u32; overwrite(&x, lane); loop { workgroupBarrier(); x = x + 1u; if (x >= 4u) { break; } }";
        let module = naga::front::wgsl::parse_str(&format!("{helper}{prefix}{code} }}")).unwrap();
        assert!(!barriers_are_workgroup_uniform(&module));
    }

    #[test]
    fn loop_proof_keeps_proven_barriers_and_drops_unproven_loop_barriers() {
        let prefix =
            "@compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane: u32) { ";
        let good = "var x: u32; storageBarrier(); loop { storageBarrier(); x = x + 1u; if (x >= 4u) { break; } } storageBarrier();";
        let mut module = naga::front::wgsl::parse_str(&format!("{prefix}{good} }}")).unwrap();
        assert_eq!(
            BarrierWalker::run(&module, &module.entry_points[0].function, true),
            vec![true, true, true]
        );
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            0
        );
        assert!(barriers_are_workgroup_uniform(&module));
        let return_free_bad = "var x: u32; storageBarrier(); loop { storageBarrier(); x = x + 1u; if (lane < 4u) { break; } } storageBarrier();";
        let mut module =
            naga::front::wgsl::parse_str(&format!("{prefix}{return_free_bad} }}")).unwrap();
        // The varying break rejects loop uniformity so the in-loop barrier is dropped, while the
        // return-free loop reconverges and preserves the post-loop barrier.
        assert_eq!(
            BarrierWalker::run(&module, &module.entry_points[0].function, true),
            vec![true, false, true]
        );
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            1
        );
        assert_eq!(
            BarrierWalker::run(&module, &module.entry_points[0].function, true),
            vec![true, true]
        );
        assert!(barriers_are_workgroup_uniform(&module));

        let returning_bad = "var x: u32; storageBarrier(); loop { storageBarrier(); if (lane < 4u) { return; } x = x + 1u; if (x >= 4u) { break; } } storageBarrier();";
        let mut module =
            naga::front::wgsl::parse_str(&format!("{prefix}{returning_bad} }}")).unwrap();
        // A non-uniform `return` inside the loop prevents post-loop reconvergence, dropping both
        // the in-loop and post-loop barriers while retaining the pre-loop barrier.
        assert_eq!(
            BarrierWalker::run(&module, &module.entry_points[0].function, true),
            vec![true, false, false]
        );
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            2
        );
        let body = &module.entry_points[0].function.body;
        let barrier = body
            .iter()
            .position(|s| matches!(s, naga::Statement::ControlBarrier(_)))
            .unwrap();
        let loop_index = body
            .iter()
            .position(|s| matches!(s, naga::Statement::Loop { .. }))
            .unwrap();
        assert!(
            barrier < loop_index,
            "the retained barrier must precede the loop"
        );
        assert_eq!(
            BarrierWalker::run(&module, &module.entry_points[0].function, true),
            vec![true]
        );
        assert!(barriers_are_workgroup_uniform(&module));
    }

    const NGG_PRELUDE: &str = "var<workgroup> lds: array<u32, 4>;
        @compute @workgroup_size(128) fn main(@builtin(local_invocation_index) lane: u32) {
            var v: u32 = lane;
            let wave0 = (lane >> 6u) == 0u;";

    fn ngg_module(arms: &str) -> naga::Module {
        naga::front::wgsl::parse_str(&format!("{NGG_PRELUDE} {arms} }}")).unwrap()
    }

    fn validates(module: &naga::Module) -> bool {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(module)
        .is_ok()
    }

    #[test]
    fn mesh_wave_split_barrier_pair_is_hoisted_and_proven() {
        // NGG / mesh hand-off: wave 0 writes LDS then waits, the other waves wait then read.
        let mut module = ngg_module(
            "if wave0 { lds[0] = v; workgroupBarrier(); v = 1u; }
             else { workgroupBarrier(); v = lds[0]; }",
        );
        assert!(!barriers_are_workgroup_uniform(&module));
        assert_eq!(split_paired_branch_barriers(&mut module), 1);
        assert!(validates(&module));
        assert!(barriers_are_workgroup_uniform(&module));
        // One shared barrier at function level, between the two halves of the branch.
        let body = &module.entry_points[0].function.body;
        let top_level = body
            .iter()
            .filter(|s| matches!(s, naga::Statement::ControlBarrier(_)))
            .count();
        assert_eq!(top_level, 1);
    }

    #[test]
    fn unmatched_or_exiting_branch_barriers_are_not_split() {
        for arms in [
            // Only one arm synchronises.
            "if wave0 { workgroupBarrier(); }",
            // Different barrier counts per arm.
            "if wave0 { workgroupBarrier(); workgroupBarrier(); } else { workgroupBarrier(); }",
            // A pre-barrier exit would skip the shared barrier.
            "if wave0 { if v == 3u { return; } workgroupBarrier(); } else { workgroupBarrier(); }",
            // Barrier nested deeper than the arm's top level.
            "if wave0 { if v == 3u { workgroupBarrier(); } } else { workgroupBarrier(); }",
        ] {
            let mut module = ngg_module(arms);
            assert_eq!(split_paired_branch_barriers(&mut module), 0, "{arms}");
            assert!(!barriers_are_workgroup_uniform(&module), "{arms}");
        }
    }

    #[test]
    fn drop_unproven_barriers_removes_only_flagged_unproven_entry_barriers() {
        let mut module = ngg_module(
            "workgroupBarrier(); storageBarrier(); if wave0 { workgroupBarrier(); storageBarrier(); }",
        );
        // Only the unproven `storageBarrier()` (the flag the `s_barrier` lowering carries) goes.
        assert_eq!(
            drop_unproven_barriers(&mut module, naga::Barrier::STORAGE),
            1
        );
        assert!(validates(&module));
        let mut flags = Vec::new();
        retain_barriers(&mut module.entry_points[0].function.body, &mut |barrier| {
            flags.push(barrier);
            true
        });
        assert_eq!(
            flags,
            [
                naga::Barrier::WORK_GROUP,
                naga::Barrier::STORAGE,
                naga::Barrier::WORK_GROUP
            ]
        );
    }
}

#[cfg(test)]
#[path = "tests_barrier_uniformity.rs"]
mod tests_barrier_uniformity;

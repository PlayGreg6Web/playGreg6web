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
            Expression::GlobalVariable(global) => {
                match self.module.global_variables[global].space {
                    AddressSpace::Uniform | AddressSpace::Immediate => true,
                    AddressSpace::Storage { access } => {
                        self.allow_readonly_storage && !access.contains(naga::StorageAccess::STORE)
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
        },
        scan: FunctionScan {
            sites: Vec::new(),
            calls: Vec::new(),
        },
    };
    walker.walk(&function.body, true);
    walker.scan
}

/// Walks one function in statement order and records, for every `ControlBarrier`, whether every
/// enclosing condition and all preceding control flow are proven workgroup-uniform. Naga's
/// validator does not perform this WGSL requirement. Loops and function-local values are
/// deliberately treated as unknown; supporting them needs a stronger data-flow proof.
struct BarrierWalker<'a> {
    oracle: UniformityOracle<'a>,
    /// One entry per barrier, in the DFS order of [`retain_barriers`].
    proven: Vec<bool>,
}

impl<'a> BarrierWalker<'a> {
    fn run(module: &'a Module, function: &'a Function, is_entry: bool) -> Vec<bool> {
        let mut walker = BarrierWalker {
            oracle: UniformityOracle {
                module,
                function,
                is_entry,
                memo: HashMap::new(),
                allow_readonly_storage: false,
            },
            proven: Vec::new(),
        };
        // Barrier-bearing helpers need a call-context proof; treat them as unproven for now.
        walker.walk(&function.body, is_entry);
        walker.proven
    }

    // Return nonuniform exits and whether a loop was encountered. A loop
    // may leave different invocations at its merge at different times.
    fn walk(&mut self, block: &Block, mut uniform: bool) -> (bool, bool, bool) {
        let (mut left_function, mut left_construct, mut saw_loop) = (false, false, false);
        for statement in block.iter() {
            match *statement {
                Statement::ControlBarrier(_) => self.proven.push(uniform),
                Statement::Block(ref inner) => {
                    let (f, c, l) = self.walk(inner, uniform);
                    left_function |= f;
                    left_construct |= c;
                    saw_loop |= l;
                }
                Statement::If {
                    condition,
                    ref accept,
                    ref reject,
                } => {
                    let branch = uniform && self.oracle.is_uniform(condition);
                    let (f1, c1, l1) = self.walk(accept, branch);
                    let (f2, c2, l2) = self.walk(reject, branch);
                    left_function |= f1 | f2;
                    left_construct |= c1 | c2;
                    saw_loop |= l1 | l2;
                }
                Statement::Switch {
                    selector,
                    ref cases,
                } => {
                    let branch = uniform && self.oracle.is_uniform(selector);
                    for case in cases {
                        let (f, c, l) = self.walk(&case.body, branch);
                        left_function |= f;
                        left_construct |= c;
                        saw_loop |= l;
                    }
                }
                Statement::Loop {
                    ref body,
                    ref continuing,
                    ..
                } => {
                    let (f1, _, _) = self.walk(body, false);
                    let (f2, _, _) = self.walk(continuing, false);
                    left_function |= f1 | f2;
                    saw_loop = true;
                }
                Statement::Return { .. } | Statement::Kill => left_function |= !uniform,
                Statement::Break | Statement::Continue => left_construct |= !uniform,
                _ => {}
            }
            if left_function || left_construct || saw_loop {
                uniform = false;
            }
        }
        (left_function, left_construct, saw_loop)
    }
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
        barriers_are_workgroup_uniform, drop_unproven_barriers, retain_barriers,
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
                false,
            ),
            ("loop { workgroupBarrier(); break; }", false),
            ("if (lane < 4u) { let a = 1u; } workgroupBarrier();", true),
        ] {
            let module = naga::front::wgsl::parse_str(&body(code)).unwrap();
            assert_eq!(barriers_are_workgroup_uniform(&module), expected, "{code}");
        }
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

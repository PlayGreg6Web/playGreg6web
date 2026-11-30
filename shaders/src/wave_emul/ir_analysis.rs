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

/// Reject a barrier unless every enclosing condition and all preceding control
/// flow are proven workgroup-uniform. Naga's validator does not perform this
/// WGSL requirement. Loops and function-local values are deliberately treated
/// as unknown; supporting them needs a stronger data-flow proof.
pub(crate) fn barriers_are_workgroup_uniform(module: &Module) -> bool {
    struct BarrierWalker<'a> {
        oracle: UniformityOracle<'a>,
        safe: bool,
    }
    impl BarrierWalker<'_> {
        // Return nonuniform exits and whether a loop was encountered. A loop
        // may leave different invocations at its merge at different times.
        fn walk(&mut self, block: &Block, mut uniform: bool) -> (bool, bool, bool) {
            let (mut left_function, mut left_construct, mut saw_loop) = (false, false, false);
            for statement in block.iter() {
                match *statement {
                    Statement::ControlBarrier(_) => self.safe &= uniform,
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
    // Barrier-bearing helpers need a call-context proof; reject them for now.
    for (_, function) in module.functions.iter() {
        let mut walker = BarrierWalker {
            oracle: UniformityOracle {
                module,
                function,
                is_entry: false,
                memo: HashMap::new(),
                allow_readonly_storage: false,
            },
            safe: true,
        };
        walker.walk(&function.body, false);
        if !walker.safe {
            return false;
        }
    }
    for entry in &module.entry_points {
        let function = &entry.function;
        let mut walker = BarrierWalker {
            oracle: UniformityOracle {
                module,
                function,
                is_entry: true,
                memo: HashMap::new(),
                allow_readonly_storage: false,
            },
            safe: true,
        };
        walker.walk(&function.body, true);
        if !walker.safe {
            return false;
        }
    }
    true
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
    use super::barriers_are_workgroup_uniform;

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
}

//! Naga IR wave lowering planner, scratch budgeting, and unique identifier prefixing.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use naga::proc::Layouter;
use naga::valid::ModuleInfo;
use naga::{
    AddressSpace, BuiltIn, CollectiveOperation, Expression, Function, GatherMode, Handle, Module,
    Scalar, ScalarKind, ShaderStage, SubgroupOperation, Type, TypeInner, UniqueArena, VectorSize,
};

use super::ir_analysis::{
    CallContext, FnRef, FunctionScan, GatherKind, Site, SiteKind, UniformityOracle,
    compute_call_contexts, scan_function, subgroup_builtin_of,
};
use super::mesh_compute::WGSL_RESERVED;
use super::types::{
    DEFAULT_HELPER_PREFIX, LoweredWaveOp, LoweringCondition, WaveBlocker, WaveIntrinsic,
    WaveLoweringOptions, WaveLoweringReport, WaveOp, WaveStrategy,
};
// ---------------------------------------------------------------------------
// naga IR lowering: planning
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum HelperKey {
    Identity {
        ty: Handle<Type>,
    },
    Wave1Exclusive {
        op: SubgroupOperation,
        ty: Handle<Type>,
    },
    Wave1Ballot,
    EmuCollective {
        op: SubgroupOperation,
        collective: CollectiveOperation,
        ty: Handle<Type>,
    },
    EmuGather {
        kind: GatherKind,
        ty: Handle<Type>,
        signed_index: bool,
    },
    EmuBallot,
    EmuLaneIndex,
    EmuWaveIndex,
}

impl HelperKey {
    /// Unified 32-bit unsigned scratch bucket and whether per-lane storage is required (`false`
    /// for `BroadcastFirst`, which only needs one slot per wave when no per-lane op shares the
    /// bucket).
    pub(super) fn scratch_requirement(self, types: &UniqueArena<Type>) -> Option<(ScratchBucket, bool)> {
        match self {
            Self::EmuCollective { ty, .. } => Some((ScratchBucket::for_type(types, ty), true)),
            Self::EmuGather { kind, ty, .. } => Some((
                ScratchBucket::for_type(types, ty),
                kind != GatherKind::BroadcastFirst,
            )),
            Self::EmuBallot => Some((ScratchBucket::U32, true)),
            _ => None,
        }
    }
}

/// Unified `u32` / `vecN<u32>` workgroup scratch storage bucket.
///
/// `bool`, `u32`, `i32`, `f32`, and ballot flags all share a single `array<u32>` via zero-cost,
/// bit-exact `bitcast`; `vecN<u32|i32|f32>` share one `array<vecN<u32>>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum ScratchBucket {
    U32,
    Vec2U32,
    Vec3U32,
    Vec4U32,
}

impl ScratchBucket {
    pub(super) fn for_type(types: &UniqueArena<Type>, ty: Handle<Type>) -> Self {
        match value_shape(types, ty).and_then(|s| s.size) {
            None => Self::U32,
            Some(VectorSize::Bi) => Self::Vec2U32,
            Some(VectorSize::Tri) => Self::Vec3U32,
            Some(VectorSize::Quad) => Self::Vec4U32,
        }
    }

    pub(super) const fn stride(self) -> u32 {
        match self {
            Self::U32 => 4,
            Self::Vec2U32 => 8,
            Self::Vec3U32 | Self::Vec4U32 => 16,
        }
    }

    pub(super) const fn tag(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::Vec2U32 => "vec2u32",
            Self::Vec3U32 => "vec3u32",
            Self::Vec4U32 => "vec4u32",
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum ArgSource {
    Expr(Handle<Expression>),
    True,
}

pub(super) enum SiteAction {
    Keep,
    Call {
        helper: HelperKey,
        args: Vec<ArgSource>,
    },
}

pub(super) enum BuiltinAction {
    Keep,
    Literal(u32),
    Helper(HelperKey),
}

pub(super) struct Plan {
    pub(super) sites: HashMap<(FnRef, Handle<Expression>), SiteAction>,
    pub(super) builtin_args: BTreeMap<usize, Vec<(usize, BuiltinAction)>>,
    pub(super) prologue_entries: BTreeSet<usize>,
    pub(super) helpers: BTreeSet<HelperKey>,
    pub(super) report: WaveLoweringReport,
}

pub(super) fn fn_label(module: &Module, fn_ref: FnRef) -> String {
    match fn_ref {
        FnRef::Entry(index) => format!("entry point '{}'", module.entry_points[index].name),
        FnRef::Function(handle) => match &module.functions[handle].name {
            Some(name) => format!("function '{name}'"),
            None => format!("function #{}", handle.index()),
        },
    }
}

pub(super) fn function_of(module: &Module, fn_ref: FnRef) -> &Function {
    match fn_ref {
        FnRef::Entry(index) => &module.entry_points[index].function,
        FnRef::Function(handle) => &module.functions[handle],
    }
}

pub(super) fn workgroup_invocations(size: [u32; 3]) -> u32 {
    size[0].saturating_mul(size[1]).saturating_mul(size[2])
}

/// Scalar description of a type usable by the emulation helpers.
#[derive(Clone, Copy)]
pub(super) struct ValueShape {
    pub(super) scalar: Scalar,
    pub(super) size: Option<VectorSize>,
}

pub(super) fn value_shape(types: &UniqueArena<Type>, ty: Handle<Type>) -> Option<ValueShape> {
    match types[ty].inner {
        TypeInner::Scalar(scalar) => Some(ValueShape { scalar, size: None }),
        TypeInner::Vector { size, scalar } => Some(ValueShape {
            scalar,
            size: Some(size),
        }),
        _ => None,
    }
}

/// 32-bit numeric scalars/vectors and scalar `bool` (stored as `u32` in scratch).
fn emulation_supports(shape: ValueShape) -> bool {
    match shape.scalar.kind {
        ScalarKind::Bool => shape.size.is_none(),
        ScalarKind::Float | ScalarKind::Sint | ScalarKind::Uint => shape.scalar.width == 4,
        _ => false,
    }
}

/// The exclusive scan's identity element (`0` for add, `1` for mul) is representable. naga's
/// validator only accepts add/mul scans, so other operations never reach the planner.
fn exclusive_identity_exists(op: SubgroupOperation, shape: ValueShape) -> bool {
    matches!(op, SubgroupOperation::Add | SubgroupOperation::Mul)
        && shape.scalar.width == 4
        && matches!(
            shape.scalar.kind,
            ScalarKind::Float | ScalarKind::Sint | ScalarKind::Uint
        )
}

fn index_scalar_kind(
    module: &Module,
    info: &ModuleInfo,
    fn_ref: FnRef,
    expr: Handle<Expression>,
) -> Option<ScalarKind> {
    let function_info = match fn_ref {
        FnRef::Entry(index) => info.get_entry_point(index),
        FnRef::Function(handle) => &info[handle],
    };
    match *function_info[expr].ty.inner_with(&module.types) {
        TypeInner::Scalar(Scalar {
            kind: kind @ (ScalarKind::Uint | ScalarKind::Sint),
            width: 4,
        }) => Some(kind),
        _ => None,
    }
}

/// A subgroup statement being planned.
struct SiteTarget {
    fn_ref: FnRef,
    site: Site,
    location: String,
    intrinsic: WaveIntrinsic,
    result_ty: Option<Handle<Type>>,
}

struct Planner<'a> {
    module: &'a Module,
    info: &'a ModuleInfo,
    options: &'a WaveLoweringOptions,
    plan: Plan,
}

pub(super) fn plan_lowering(
    module: &Module,
    info: &ModuleInfo,
    options: &WaveLoweringOptions,
) -> Plan {
    let mut scans: BTreeMap<FnRef, FunctionScan> = BTreeMap::new();
    for (handle, function) in module.functions.iter() {
        scans.insert(
            FnRef::Function(handle),
            scan_function(module, function, false),
        );
    }
    for (index, ep) in module.entry_points.iter().enumerate() {
        scans.insert(
            FnRef::Entry(index),
            scan_function(module, &ep.function, true),
        );
    }
    let contexts = compute_call_contexts(module, &scans);

    let mut planner = Planner {
        module,
        info,
        options,
        plan: Plan {
            sites: HashMap::new(),
            builtin_args: BTreeMap::new(),
            prologue_entries: BTreeSet::new(),
            helpers: BTreeSet::new(),
            report: WaveLoweringReport::default(),
        },
    };

    for (&fn_ref, scan) in &scans {
        let context = &contexts[&fn_ref];
        for site in &scan.sites {
            planner.plan_site(fn_ref, context, site);
        }
    }
    for index in 0..module.entry_points.len() {
        planner.plan_builtins(index);
    }
    planner.check_emulation_budget();
    planner.plan
}

impl Planner<'_> {
    fn lowered(
        &mut self,
        location: String,
        intrinsic: WaveIntrinsic,
        condition: LoweringCondition,
        helper: Option<HelperKey>,
    ) {
        let helper_name =
            helper.map(|key| helper_name(&self.options.helper_prefix, key, &self.module.types));
        if let Some(key) = helper {
            self.plan.helpers.insert(key);
        }
        self.plan.report.lowered.push(LoweredWaveOp {
            location,
            intrinsic,
            strategy: self.options.strategy,
            condition,
            helper: helper_name,
        });
    }

    fn blocked(&mut self, location: String, intrinsic: WaveIntrinsic, reason: impl Into<String>) {
        self.plan.report.blockers.push(WaveBlocker {
            location,
            intrinsic: Some(intrinsic),
            reason: reason.into(),
        });
    }

    fn plan_site(&mut self, fn_ref: FnRef, context: &CallContext, site: &Site) {
        let module = self.module;
        let function = function_of(module, fn_ref);
        let (result_ty, argument) = match site.kind {
            SiteKind::Ballot { .. } => (None, None),
            SiteKind::Collective { argument, .. } | SiteKind::Gather { argument, .. } => {
                let ty = match function.expressions[site.result] {
                    Expression::SubgroupOperationResult { ty } => Some(ty),
                    _ => None,
                };
                (ty, Some(argument))
            }
        };
        let target = SiteTarget {
            fn_ref,
            site: *site,
            location: fn_label(module, fn_ref),
            intrinsic: site.intrinsic(),
            result_ty,
        };

        if context.entries.is_empty() {
            self.plan_unreachable(target);
            return;
        }

        // Uniform-operand shortcut: exact under every strategy.
        let idempotent = match site.kind {
            SiteKind::Collective { op, collective, .. } => {
                WaveOp::from_naga(op).is_idempotent()
                    && collective != CollectiveOperation::ExclusiveScan
            }
            SiteKind::Gather { .. } => true,
            SiteKind::Ballot { .. } => false,
        };
        if let (true, Some(ty), Some(argument)) = (idempotent, result_ty, argument) {
            let mut oracle = UniformityOracle {
                module,
                function,
                is_entry: matches!(fn_ref, FnRef::Entry(_)),
                memo: HashMap::new(),
                allow_readonly_storage: true,
                allow_workgroup_loads: false,
                uniform_locals: BTreeSet::new(),
            };
            if oracle.is_uniform(argument) {
                let helper = HelperKey::Identity { ty };
                self.plan.sites.insert(
                    (fn_ref, site.result),
                    SiteAction::Call {
                        helper,
                        args: vec![ArgSource::Expr(argument)],
                    },
                );
                self.lowered(
                    target.location,
                    target.intrinsic,
                    LoweringCondition::UniformOperand,
                    Some(helper),
                );
                return;
            }
        }

        let stages: BTreeSet<ShaderStage> = context
            .entries
            .iter()
            .map(|&i| module.entry_points[i].stage)
            .collect();
        match self.options.strategy {
            WaveStrategy::SingleLane => self.plan_single_lane(target),
            WaveStrategy::NativeSubgroups => {
                if stages
                    .iter()
                    .any(|s| !matches!(s, ShaderStage::Compute | ShaderStage::Fragment))
                {
                    self.blocked(
                        target.location,
                        target.intrinsic,
                        "WGSL subgroup operations are only available in compute and fragment shaders",
                    );
                    return;
                }
                let condition = if target.intrinsic.is_quad()
                    && stages.iter().all(|s| *s == ShaderStage::Fragment)
                {
                    LoweringCondition::Exact
                } else {
                    LoweringCondition::RuntimeSubgroupSize64
                };
                self.plan
                    .sites
                    .insert((fn_ref, site.result), SiteAction::Keep);
                self.plan.report.requires_subgroups_feature = true;
                self.lowered(target.location, target.intrinsic, condition, None);
            }
            WaveStrategy::WorkgroupEmulation => self.plan_emulation(target, context, &stages),
        }
    }

    /// Code no entry point reaches never executes, so any valid replacement is exact.
    fn plan_unreachable(&mut self, target: SiteTarget) {
        let SiteTarget {
            fn_ref,
            site,
            location,
            intrinsic,
            result_ty,
        } = target;
        let (helper, args) = match (site.kind, result_ty) {
            (SiteKind::Ballot { predicate }, _) => (
                HelperKey::Wave1Ballot,
                vec![predicate.map_or(ArgSource::True, ArgSource::Expr)],
            ),
            (
                SiteKind::Collective {
                    op,
                    collective: CollectiveOperation::ExclusiveScan,
                    argument,
                },
                Some(ty),
            ) => (
                HelperKey::Wave1Exclusive { op, ty },
                vec![ArgSource::Expr(argument)],
            ),
            (
                SiteKind::Collective { argument, .. } | SiteKind::Gather { argument, .. },
                Some(ty),
            ) => (HelperKey::Identity { ty }, vec![ArgSource::Expr(argument)]),
            _ => {
                self.blocked(location, intrinsic, "operation result has no type");
                return;
            }
        };
        self.plan
            .sites
            .insert((fn_ref, site.result), SiteAction::Call { helper, args });
        self.lowered(
            format!("{location} (unreachable from every entry point)"),
            intrinsic,
            LoweringCondition::Exact,
            Some(helper),
        );
    }

    fn plan_single_lane(&mut self, target: SiteTarget) {
        let SiteTarget {
            fn_ref,
            site,
            location,
            intrinsic,
            result_ty,
        } = target;
        if intrinsic.is_quad() {
            self.blocked(
                location,
                intrinsic,
                "quad operation with a non-uniform operand: a one-lane quad would silently zero screen-space differences",
            );
            return;
        }
        if !self.options.allow_wave1_model {
            self.blocked(
                location,
                intrinsic,
                "cross-lane operation with an operand not proven uniform; SingleLane is exact only for uniform operands of idempotent operations (set allow_wave1_model to accept the wave-of-1 approximation)",
            );
            return;
        }
        let (helper, args) = match (site.kind, result_ty) {
            (SiteKind::Ballot { predicate }, _) => (
                HelperKey::Wave1Ballot,
                vec![predicate.map_or(ArgSource::True, ArgSource::Expr)],
            ),
            (
                SiteKind::Collective {
                    op,
                    collective: CollectiveOperation::ExclusiveScan,
                    argument,
                },
                Some(ty),
            ) => {
                let supported = value_shape(&self.module.types, ty)
                    .is_some_and(|shape| exclusive_identity_exists(op, shape));
                if !supported {
                    self.blocked(
                        location,
                        intrinsic,
                        "exclusive scan without a representable identity element (only add/mul scans of 32-bit numbers are supported)",
                    );
                    return;
                }
                (
                    HelperKey::Wave1Exclusive { op, ty },
                    vec![ArgSource::Expr(argument)],
                )
            }
            (
                SiteKind::Collective { argument, .. } | SiteKind::Gather { argument, .. },
                Some(ty),
            ) => (HelperKey::Identity { ty }, vec![ArgSource::Expr(argument)]),
            _ => {
                self.blocked(location, intrinsic, "operation result has no type");
                return;
            }
        };
        self.plan
            .sites
            .insert((fn_ref, site.result), SiteAction::Call { helper, args });
        self.lowered(
            location,
            intrinsic,
            LoweringCondition::Wave1Model,
            Some(helper),
        );
    }

    fn plan_emulation(
        &mut self,
        target: SiteTarget,
        context: &CallContext,
        stages: &BTreeSet<ShaderStage>,
    ) {
        let SiteTarget {
            fn_ref,
            site,
            location,
            intrinsic,
            result_ty,
        } = target;
        let module = self.module;
        if stages.iter().any(|s| *s != ShaderStage::Compute) {
            self.blocked(
                location,
                intrinsic,
                "workgroup emulation needs a compute stage (workgroup memory and barriers); reached from a non-compute entry point",
            );
            return;
        }
        if let Some(&index) = context
            .entries
            .iter()
            .find(|&&i| module.entry_points[i].workgroup_size_overrides.is_some())
        {
            self.blocked(
                location,
                intrinsic,
                format!(
                    "entry point '{}' has a pipeline-overridable workgroup size; the wave partition must be known when lowering",
                    module.entry_points[index].name
                ),
            );
            return;
        }
        if !(site.uniform_position && context.uniformly_entered) {
            self.blocked(
                location,
                intrinsic,
                "reached in potentially non-uniform control flow (inside a loop, under a branch on a value not proven uniform, after a non-uniform return/break, or through such a call site); the emulation's workgroup barriers would be unsound",
            );
            return;
        }
        if intrinsic.is_quad() {
            self.blocked(
                location,
                intrinsic,
                "quad operations are not emulated: D3D's compute-shader quad layout is not defined in terms of local_invocation_index",
            );
            return;
        }

        let (helper, args) = match site.kind {
            SiteKind::Ballot { predicate } => (
                HelperKey::EmuBallot,
                vec![predicate.map_or(ArgSource::True, ArgSource::Expr)],
            ),
            SiteKind::Collective {
                op,
                collective,
                argument,
            } => {
                let Some(ty) = result_ty else {
                    self.blocked(location, intrinsic, "operation result has no type");
                    return;
                };
                let Some(shape) = value_shape(&module.types, ty).filter(|s| emulation_supports(*s))
                else {
                    self.blocked(
                        location,
                        intrinsic,
                        "operand type is not a 32-bit scalar/vector or scalar bool",
                    );
                    return;
                };
                if collective == CollectiveOperation::ExclusiveScan
                    && !exclusive_identity_exists(op, shape)
                {
                    self.blocked(
                        location,
                        intrinsic,
                        "exclusive scan without a representable identity element (only add/mul scans of 32-bit numbers are supported)",
                    );
                    return;
                }
                (
                    HelperKey::EmuCollective { op, collective, ty },
                    vec![ArgSource::Expr(argument)],
                )
            }
            SiteKind::Gather { mode, argument } => {
                let Some(ty) = result_ty else {
                    self.blocked(location, intrinsic, "operation result has no type");
                    return;
                };
                if !value_shape(&module.types, ty).is_some_and(emulation_supports) {
                    self.blocked(
                        location,
                        intrinsic,
                        "operand type is not a 32-bit scalar/vector or scalar bool",
                    );
                    return;
                }
                let (kind, index) = match mode {
                    GatherMode::BroadcastFirst => (GatherKind::BroadcastFirst, None),
                    GatherMode::Broadcast(i) => (GatherKind::Broadcast, Some(i)),
                    GatherMode::Shuffle(i) => (GatherKind::Shuffle, Some(i)),
                    GatherMode::ShuffleXor(i) => (GatherKind::ShuffleXor, Some(i)),
                    GatherMode::ShuffleUp(i) => (GatherKind::ShuffleUp, Some(i)),
                    GatherMode::ShuffleDown(i) => (GatherKind::ShuffleDown, Some(i)),
                    GatherMode::QuadBroadcast(_) | GatherMode::QuadSwap(_) => return,
                };
                let mut args = vec![ArgSource::Expr(argument)];
                let mut signed_index = false;
                if let Some(index) = index {
                    match index_scalar_kind(module, self.info, fn_ref, index) {
                        Some(kind) => signed_index = kind == ScalarKind::Sint,
                        None => {
                            self.blocked(
                                location,
                                intrinsic,
                                "lane index operand is not a 32-bit integer scalar",
                            );
                            return;
                        }
                    }
                    args.push(ArgSource::Expr(index));
                }
                (
                    HelperKey::EmuGather {
                        kind,
                        ty,
                        signed_index,
                    },
                    args,
                )
            }
        };
        self.plan
            .prologue_entries
            .extend(context.entries.iter().copied());
        self.plan
            .sites
            .insert((fn_ref, site.result), SiteAction::Call { helper, args });
        self.lowered(
            location,
            intrinsic,
            LoweringCondition::WorkgroupUniformControlFlow,
            Some(helper),
        );
    }

    fn plan_builtins(&mut self, index: usize) {
        let module = self.module;
        let ep = &module.entry_points[index];
        for (arg_index, arg) in ep.function.arguments.iter().enumerate() {
            let Some(builtin) = subgroup_builtin_of(arg, &module.types) else {
                continue;
            };
            let intrinsic = match builtin {
                BuiltIn::SubgroupSize => WaveIntrinsic::LaneCount,
                BuiltIn::SubgroupInvocationId => WaveIntrinsic::LaneIndex,
                BuiltIn::NumSubgroups => WaveIntrinsic::NumWaves,
                _ => WaveIntrinsic::WaveIndex,
            };
            let location = format!("entry point '{}' argument #{arg_index}", ep.name);
            if arg.binding.is_none() {
                self.blocked(
                    location,
                    intrinsic,
                    "subgroup built-in inside an entry-point struct argument is not supported",
                );
                continue;
            }
            if module.types[arg.ty].inner != TypeInner::Scalar(Scalar::U32) {
                self.blocked(
                    location,
                    intrinsic,
                    "subgroup built-in argument is not a u32 scalar",
                );
                continue;
            }
            let compute = ep.stage == ShaderStage::Compute;
            let (action, condition) = match self.options.strategy {
                WaveStrategy::SingleLane => match intrinsic {
                    WaveIntrinsic::LaneCount | WaveIntrinsic::LaneIndex
                        if self.options.allow_wave1_model =>
                    {
                        let value = u32::from(intrinsic == WaveIntrinsic::LaneCount);
                        (BuiltinAction::Literal(value), LoweringCondition::Wave1Model)
                    }
                    WaveIntrinsic::LaneCount | WaveIntrinsic::LaneIndex => {
                        self.blocked(
                            location,
                            intrinsic,
                            "SingleLane maps this built-in only under the wave-of-1 model (set allow_wave1_model); WorkgroupEmulation lowers it exactly",
                        );
                        continue;
                    }
                    _ => {
                        self.blocked(
                            location,
                            intrinsic,
                            "no wave-of-1 mapping for NumSubgroups/SubgroupId (not produced by HLSL wave intrinsics)",
                        );
                        continue;
                    }
                },
                WaveStrategy::NativeSubgroups => {
                    let stage_ok = compute
                        || (ep.stage == ShaderStage::Fragment
                            && matches!(
                                intrinsic,
                                WaveIntrinsic::LaneCount | WaveIntrinsic::LaneIndex
                            ));
                    if !stage_ok {
                        self.blocked(
                            location,
                            intrinsic,
                            "WGSL subgroup built-ins are not available in this stage",
                        );
                        continue;
                    }
                    self.plan.report.requires_subgroups_feature = true;
                    (
                        BuiltinAction::Keep,
                        LoweringCondition::RuntimeSubgroupSize64,
                    )
                }
                WaveStrategy::WorkgroupEmulation => match intrinsic {
                    WaveIntrinsic::LaneCount => (
                        BuiltinAction::Literal(self.options.wave_size.lane_count()),
                        LoweringCondition::Exact,
                    ),
                    _ if !compute => {
                        self.blocked(
                            location,
                            intrinsic,
                            "lane/wave index emulation needs a compute stage (derived from local_invocation_index)",
                        );
                        continue;
                    }
                    _ if ep.workgroup_size_overrides.is_some() => {
                        self.blocked(
                            location,
                            intrinsic,
                            "pipeline-overridable workgroup size: the wave partition must be known when lowering",
                        );
                        continue;
                    }
                    WaveIntrinsic::NumWaves => (
                        BuiltinAction::Literal(
                            workgroup_invocations(ep.workgroup_size)
                                .div_ceil(self.options.wave_size.lane_count()),
                        ),
                        LoweringCondition::Exact,
                    ),
                    WaveIntrinsic::LaneIndex => {
                        self.plan.prologue_entries.insert(index);
                        (
                            BuiltinAction::Helper(HelperKey::EmuLaneIndex),
                            LoweringCondition::Exact,
                        )
                    }
                    _ => {
                        self.plan.prologue_entries.insert(index);
                        (
                            BuiltinAction::Helper(HelperKey::EmuWaveIndex),
                            LoweringCondition::Exact,
                        )
                    }
                },
            };
            let helper = match action {
                BuiltinAction::Helper(key) => Some(key),
                _ => None,
            };
            self.lowered(location, intrinsic, condition, helper);
            self.plan
                .builtin_args
                .entry(index)
                .or_default()
                .push((arg_index, action));
        }
    }

    fn check_emulation_budget(&mut self) {
        let mut buckets: BTreeMap<ScratchBucket, bool> = BTreeMap::new();
        for key in &self.plan.helpers {
            if let Some((bucket, per_lane)) = key.scratch_requirement(&self.module.types) {
                buckets
                    .entry(bucket)
                    .and_modify(|existing| *existing |= per_lane)
                    .or_insert(per_lane);
            }
        }
        if buckets.is_empty() {
            return;
        }
        let module = self.module;
        let lanes = self.scratch_len();
        let wave_lanes = self.options.wave_size.lane_count();
        let mut layouter = Layouter::default();
        if layouter.update(module.to_ctx()).is_err() {
            self.plan.report.blockers.push(WaveBlocker {
                location: "module".to_string(),
                intrinsic: None,
                reason: "type layout failed; workgroup storage cannot be budgeted".to_string(),
            });
            return;
        }
        let existing: u32 = module
            .global_variables
            .iter()
            .filter(|(_, var)| var.space == AddressSpace::WorkGroup)
            .map(|(_, var)| round_up(16, layouter[var.ty].size))
            .sum();
        let added: u32 = buckets
            .iter()
            .map(|(&bucket, &per_lane)| {
                let count = if per_lane {
                    lanes
                } else {
                    lanes.div_ceil(wave_lanes).max(1)
                };
                round_up(16, bucket.stride() * count)
            })
            .sum();
        self.plan.report.workgroup_scratch_bytes = added;
        if existing + added > self.options.max_workgroup_storage_bytes {
            self.plan.report.blockers.push(WaveBlocker {
                location: "module".to_string(),
                intrinsic: None,
                reason: format!(
                    "workgroup emulation needs {added} bytes of scratch on top of {existing} bytes already declared, exceeding the {} byte workgroup storage budget",
                    self.options.max_workgroup_storage_bytes
                ),
            });
        }
    }

    fn scratch_len(&self) -> u32 {
        scratch_lanes(self.module, &self.plan.prologue_entries)
    }
}

/// Scratch array length: the largest workgroup among the entry points using emulation.
pub(super) fn scratch_lanes(module: &Module, entries: &BTreeSet<usize>) -> u32 {
    entries
        .iter()
        .map(|&i| workgroup_invocations(module.entry_points[i].workgroup_size))
        .max()
        .unwrap_or(1)
        .max(1)
}

pub(super) const fn round_up(align: u32, value: u32) -> u32 {
    value.div_ceil(align) * align
}

pub(super) fn type_tag(types: &UniqueArena<Type>, ty: Handle<Type>) -> String {
    fn scalar_tag(scalar: Scalar) -> String {
        match scalar.kind {
            ScalarKind::Bool => "bool".to_string(),
            ScalarKind::Float => format!("f{}", scalar.width * 8),
            ScalarKind::Sint => format!("i{}", scalar.width * 8),
            ScalarKind::Uint => format!("u{}", scalar.width * 8),
            _ => format!("abstract{}", scalar.width * 8),
        }
    }
    match types[ty].inner {
        TypeInner::Scalar(scalar) => scalar_tag(scalar),
        TypeInner::Vector { size, scalar } => format!("vec{}{}", size as u8, scalar_tag(scalar)),
        _ => format!("ty{}", ty.index()),
    }
}

const fn op_tag(op: SubgroupOperation) -> &'static str {
    WaveOp::from_naga(op).as_str()
}

const fn collective_tag(collective: CollectiveOperation) -> &'static str {
    match collective {
        CollectiveOperation::Reduce => "reduce",
        CollectiveOperation::InclusiveScan => "inclusive_scan",
        CollectiveOperation::ExclusiveScan => "exclusive_scan",
    }
}

pub(super) fn helper_name(prefix: &str, key: HelperKey, types: &UniqueArena<Type>) -> String {
    match key {
        HelperKey::Identity { ty } => format!("{prefix}identity_{}", type_tag(types, ty)),
        HelperKey::Wave1Exclusive { op, ty } => format!(
            "{prefix}wave1_exclusive_{}_{}",
            op_tag(op),
            type_tag(types, ty)
        ),
        HelperKey::Wave1Ballot => format!("{prefix}wave1_ballot"),
        HelperKey::EmuCollective { op, collective, ty } => format!(
            "{prefix}wave_{}_{}_{}",
            op_tag(op),
            collective_tag(collective),
            type_tag(types, ty)
        ),
        HelperKey::EmuGather {
            kind,
            ty,
            signed_index,
        } => format!(
            "{prefix}wave_{}_{}{}",
            kind.as_str(),
            type_tag(types, ty),
            if signed_index { "_i32_lane" } else { "" }
        ),
        HelperKey::EmuBallot => format!("{prefix}wave_ballot"),
        HelperKey::EmuLaneIndex => format!("{prefix}wave_lane_index"),
        HelperKey::EmuWaveIndex => format!("{prefix}wave_index"),
    }
}

/// Make `base` unique against every module-scope name of `module`.
pub(super) fn unique_ir_prefix(module: &Module, base: &str) -> String {
    let mut names: Vec<&str> = Vec::new();
    names.extend(
        module
            .functions
            .iter()
            .filter_map(|(_, f)| f.name.as_deref()),
    );
    names.extend(
        module
            .global_variables
            .iter()
            .filter_map(|(_, g)| g.name.as_deref()),
    );
    names.extend(module.types.iter().filter_map(|(_, t)| t.name.as_deref()));
    names.extend(
        module
            .constants
            .iter()
            .filter_map(|(_, c)| c.name.as_deref()),
    );
    names.extend(
        module
            .overrides
            .iter()
            .filter_map(|(_, o)| o.name.as_deref()),
    );
    for ep in &module.entry_points {
        names.push(&ep.name);
        names.extend(ep.function.name.as_deref());
    }
    unique_prefix_among(names.into_iter(), base)
}

fn unique_prefix_among<'a>(names: impl Iterator<Item = &'a str> + Clone, base: &str) -> String {
    // Reject empty, double-underscore, digit-leading, non-identifier, or reserved bases so
    // generated WGSL identifiers are always valid and never shadow keywords/builtins.
    let valid_base = !base.is_empty()
        && !base.starts_with("__")
        && base
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && base.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !base.trim_end_matches('_').is_empty()
        && !WGSL_RESERVED.contains(&base);
    let safe_base = if valid_base {
        base
    } else {
        DEFAULT_HELPER_PREFIX
    };
    let stem = safe_base.trim_end_matches('_');
    let mut candidate = safe_base.to_string();
    let mut counter = 1u32;
    while WGSL_RESERVED.contains(&candidate.as_str())
        || names.clone().any(|name| name.starts_with(&candidate))
    {
        candidate = format!("{stem}{counter}_");
        counter += 1;
    }
    candidate
}

/// Return a prefix derived from `base` that no identifier in `existing_wgsl` starts with, so
/// generated helpers can be appended to that source without collisions.
pub fn unique_wgsl_prefix(existing_wgsl: &str, base: &str) -> String {
    let identifiers = existing_wgsl.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
    unique_prefix_among(identifiers.filter(|t| !t.is_empty()), base)
}

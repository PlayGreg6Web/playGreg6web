//! Naga IR wave lowering entry point, global/helper materialization, and AST rewriting.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use naga::{
    AddressSpace, Arena, ArraySize, Binding, Block, BuiltIn, Expression, Function,
    FunctionArgument, GlobalVariable, Handle, Literal, MemoryDecorations, Module, Range, Scalar,
    Span, Statement, Type, TypeInner, UniqueArena, VectorSize,
};

use super::ir_analysis::{FnRef, module_has_wave_ops};
use super::ir_helpers::build_helper;
use super::ir_plan::{
    ArgSource, BuiltinAction, HelperKey, Plan, ScratchBucket, SiteAction, plan_lowering,
    scratch_lanes, unique_ir_prefix, workgroup_invocations,
};
use super::types::{WaveBlocker, WaveLoweringOptions, WaveLoweringReport, WaveSize};
/// Lower every naga IR subgroup operation and subgroup built-in of `module` under
/// `options.strategy` (see the module documentation for the per-intrinsic table).
///
/// The rewrite is transactional: if any use cannot be lowered, every blocker is reported and the
/// module is left unchanged. On success the module validates with [`WaveLoweringReport::validator`]
/// capabilities plus whatever the input already needed.
pub fn lower_wave_ops(module: &mut Module, options: &WaveLoweringOptions) -> WaveLoweringReport {
    if !module_has_wave_ops(module) {
        return WaveLoweringReport::default();
    }

    let mut pre_validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    pre_validator
        .subgroup_stages(ShaderStages::all())
        .subgroup_operations(SubgroupOperationSet::all());
    let info = match pre_validator.validate(module) {
        Ok(info) => info,
        Err(err) => {
            return WaveLoweringReport {
                blockers: vec![WaveBlocker {
                    location: "module".to_string(),
                    intrinsic: None,
                    reason: format!(
                        "module does not validate even with subgroup capabilities, so operand types and control flow cannot be trusted: {}",
                        error_chain(err.as_inner())
                    ),
                }],
                ..WaveLoweringReport::default()
            };
        }
    };

    let plan = plan_lowering(module, &info, options);
    if !plan.report.blockers.is_empty() {
        return plan.report;
    }

    let backup = module.clone();
    let mut report = materialize(module, plan, options);
    let mut post_capabilities = Capabilities::all()
        - Capabilities::SUBGROUP
        - Capabilities::SUBGROUP_BARRIER
        - Capabilities::SUBGROUP_VERTEX_STAGE;
    if report.requires_subgroups_feature {
        post_capabilities |= Capabilities::SUBGROUP;
    }
    let mut post_validator = Validator::new(ValidationFlags::all(), post_capabilities);
    post_validator
        .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
        .subgroup_operations(SubgroupOperationSet::all());
    if let Err(err) = post_validator.validate(module) {
        *module = backup;
        report.applied = false;
        report.blockers.push(WaveBlocker {
            location: "module".to_string(),
            intrinsic: None,
            reason: format!(
                "internal: lowered module failed validation, lowering rolled back: {}",
                error_chain(err.as_inner())
            ),
        });
        return report;
    }
    report.applied = true;
    report
}

/// `error: source: source ...` on one line.
fn error_chain(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(inner) = source {
        let _ = write!(text, ": {inner}");
        source = inner.source();
    }
    text
}

// ---------------------------------------------------------------------------
// naga IR lowering: materialization
// ---------------------------------------------------------------------------

pub(super) struct LoweringGlobals {
    pub(super) prefix: String,
    pub(super) wave_size: WaveSize,
    pub(super) u32_ty: Handle<Type>,
    pub(super) i32_ty: Handle<Type>,
    pub(super) bool_ty: Handle<Type>,
    pub(super) vec4_u32_ty: Handle<Type>,
    pub(super) local_index: Option<Handle<GlobalVariable>>,
    pub(super) workgroup_invocations: Option<Handle<GlobalVariable>>,
    /// Present when every prologue entry point has the exact same workgroup invocation count,
    /// avoiding a `var<private>` global load and enabling full-wave constant folding.
    pub(super) uniform_workgroup_total: Option<u32>,
    /// Unified `u32`/`vecN<u32>` workgroup scratch arrays: `(global, per_lane)`.
    pub(super) scratch: BTreeMap<ScratchBucket, (Handle<GlobalVariable>, bool)>,
}

fn insert_type(module: &mut Module, inner: TypeInner) -> Handle<Type> {
    module
        .types
        .insert(Type { name: None, inner }, Span::UNDEFINED)
}

fn append_global(
    module: &mut Module,
    name: String,
    space: AddressSpace,
    ty: Handle<Type>,
) -> Handle<GlobalVariable> {
    module.global_variables.append(
        GlobalVariable {
            name: Some(name),
            space,
            binding: None,
            ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    )
}

fn materialize(
    module: &mut Module,
    plan: Plan,
    options: &WaveLoweringOptions,
) -> WaveLoweringReport {
    let Plan {
        sites,
        builtin_args,
        prologue_entries,
        helpers,
        mut report,
    } = plan;

    let prefix = unique_ir_prefix(module, &options.helper_prefix);
    if prefix != options.helper_prefix {
        // Names recorded during planning used the requested prefix; re-derive them.
        for op in &mut report.lowered {
            if let Some(name) = &mut op.helper
                && let Some(rest) = name.strip_prefix(&options.helper_prefix)
            {
                *name = format!("{prefix}{rest}");
            }
        }
    }

    let u32_ty = insert_type(module, TypeInner::Scalar(Scalar::U32));
    let i32_ty = insert_type(module, TypeInner::Scalar(Scalar::I32));
    let bool_ty = insert_type(module, TypeInner::Scalar(Scalar::BOOL));
    let vec4_u32_ty = insert_type(
        module,
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::U32,
        },
    );

    let lanes = scratch_lanes(module, &prologue_entries);
    let uniform_workgroup_total: Option<u32> = {
        let mut iter = prologue_entries
            .iter()
            .map(|&i| workgroup_invocations(module.entry_points[i].workgroup_size));
        iter.next()
            .filter(|&first| iter.all(|other| other == first))
    };
    let (local_index, workgroup_invocations_g) = if prologue_entries.is_empty() {
        (None, None)
    } else {
        let local_g = append_global(
            module,
            format!("{prefix}local_invocation_index"),
            AddressSpace::Private,
            u32_ty,
        );
        let total_g = uniform_workgroup_total.is_none().then(|| {
            append_global(
                module,
                format!("{prefix}workgroup_invocations"),
                AddressSpace::Private,
                u32_ty,
            )
        });
        (Some(local_g), total_g)
    };

    // Unified `u32`/`vecN<u32>` workgroup scratch arrays shared across scalar/vector element kinds
    // via zero-cost bit-exact `bitcast`. BroadcastFirst-only buckets allocate only `num_waves`
    // elements instead of `lanes`.
    let mut bucket_modes: BTreeMap<ScratchBucket, bool> = BTreeMap::new();
    for key in &helpers {
        if let Some((bucket, per_lane)) = key.scratch_requirement(&module.types) {
            bucket_modes
                .entry(bucket)
                .and_modify(|existing| *existing |= per_lane)
                .or_insert(per_lane);
        }
    }
    let wave_lanes = options.wave_size.lane_count();
    let mut scratch = BTreeMap::new();
    for (bucket, per_lane) in bucket_modes {
        let base = match bucket {
            ScratchBucket::U32 => u32_ty,
            ScratchBucket::Vec2U32 => insert_type(
                module,
                TypeInner::Vector {
                    size: VectorSize::Bi,
                    scalar: Scalar::U32,
                },
            ),
            ScratchBucket::Vec3U32 => insert_type(
                module,
                TypeInner::Vector {
                    size: VectorSize::Tri,
                    scalar: Scalar::U32,
                },
            ),
            ScratchBucket::Vec4U32 => vec4_u32_ty,
        };
        let count = if per_lane {
            lanes
        } else {
            lanes.div_ceil(wave_lanes).max(1)
        };
        let array_ty = insert_type(
            module,
            TypeInner::Array {
                base,
                size: ArraySize::Constant(
                    std::num::NonZeroU32::new(count).unwrap_or(std::num::NonZeroU32::MIN),
                ),
                stride: bucket.stride(),
            },
        );
        let name = format!("{prefix}scratch_{}", bucket.tag());
        let global = append_global(module, name, AddressSpace::WorkGroup, array_ty);
        scratch.insert(bucket, (global, per_lane));
    }

    let globals = LoweringGlobals {
        prefix: prefix.clone(),
        wave_size: options.wave_size,
        u32_ty,
        i32_ty,
        bool_ty,
        vec4_u32_ty,
        local_index,
        workgroup_invocations: workgroup_invocations_g,
        uniform_workgroup_total,
        scratch,
    };

    // Build helpers, then rebuild the function arena with helpers first (naga requires callees
    // to precede callers).
    let mut built: Vec<(HelperKey, Function)> = Vec::new();
    for &key in &helpers {
        built.push((key, build_helper(key, &globals, &module.types)));
    }
    let old_functions = std::mem::take(&mut module.functions);
    let mut new_functions = Arena::new();
    let mut helper_handles: HashMap<HelperKey, Handle<Function>> = HashMap::new();
    for (key, function) in built {
        report
            .helper_functions
            .push(function.name.clone().unwrap_or_default());
        helper_handles.insert(key, new_functions.append(function, Span::UNDEFINED));
    }
    let mut remap: Vec<Handle<Function>> = Vec::with_capacity(old_functions.len());
    let mut old_handles: Vec<Handle<Function>> = Vec::with_capacity(old_functions.len());
    let mut old_functions = old_functions;
    for (old_handle, function, span) in old_functions.drain() {
        old_handles.push(old_handle);
        remap.push(new_functions.append(function, span));
    }
    module.functions = new_functions;
    if let Some(doc_comments) = module.doc_comments.as_mut() {
        let functions = std::mem::take(&mut doc_comments.functions);
        doc_comments.functions = functions
            .into_iter()
            .map(|(handle, docs)| (remap[handle.index()], docs))
            .collect();
    }

    let rewriter = Rewriter {
        sites: &sites,
        helper_handles: &helper_handles,
        remap: &remap,
    };
    for (old_handle, &new_handle) in old_handles.iter().zip(remap.iter()) {
        let function = &mut module.functions[new_handle];
        rewriter.rewrite_function(function, FnRef::Function(*old_handle));
    }
    for index in 0..module.entry_points.len() {
        let mut function = std::mem::take(&mut module.entry_points[index].function);
        rewriter.rewrite_function(&mut function, FnRef::Entry(index));
        let actions = builtin_args.get(&index).map(Vec::as_slice).unwrap_or(&[]);
        let needs_prologue = prologue_entries.contains(&index);
        let total = workgroup_invocations(module.entry_points[index].workgroup_size);
        rewrite_entry_arguments(
            &mut function,
            &module.types,
            actions,
            needs_prologue,
            total,
            &globals,
            &helper_handles,
        );
        module.entry_points[index].function = function;
    }

    report
}

struct Rewriter<'a> {
    sites: &'a HashMap<(FnRef, Handle<Expression>), SiteAction>,
    helper_handles: &'a HashMap<HelperKey, Handle<Function>>,
    remap: &'a [Handle<Function>],
}

impl Rewriter<'_> {
    fn rewrite_function(&self, function: &mut Function, fn_ref: FnRef) {
        for (_, expr) in function.expressions.iter_mut() {
            if let Expression::CallResult(callee) = expr {
                *callee = self.remap[callee.index()];
            }
        }
        let mut body = std::mem::take(&mut function.body);
        self.rewrite_block(&mut body, &mut function.expressions, fn_ref);
        function.body = body;
    }

    fn rewrite_block(&self, block: &mut Block, expressions: &mut Arena<Expression>, fn_ref: FnRef) {
        for statement in block.iter_mut() {
            let result = match statement {
                Statement::Call { function, .. } => {
                    *function = self.remap[function.index()];
                    None
                }
                Statement::Block(inner) => {
                    self.rewrite_block(inner, expressions, fn_ref);
                    None
                }
                Statement::If { accept, reject, .. } => {
                    self.rewrite_block(accept, expressions, fn_ref);
                    self.rewrite_block(reject, expressions, fn_ref);
                    None
                }
                Statement::Switch { cases, .. } => {
                    for case in cases.iter_mut() {
                        self.rewrite_block(&mut case.body, expressions, fn_ref);
                    }
                    None
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.rewrite_block(body, expressions, fn_ref);
                    self.rewrite_block(continuing, expressions, fn_ref);
                    None
                }
                Statement::SubgroupBallot { result, .. }
                | Statement::SubgroupCollectiveOperation { result, .. }
                | Statement::SubgroupGather { result, .. } => Some(*result),
                _ => None,
            };
            let Some(result) = result else {
                continue;
            };
            let Some(SiteAction::Call { helper, args }) = self.sites.get(&(fn_ref, result)) else {
                continue;
            };
            let helper_handle = self.helper_handles[helper];
            let arguments = args
                .iter()
                .map(|arg| match *arg {
                    ArgSource::Expr(handle) => handle,
                    ArgSource::True => expressions
                        .append(Expression::Literal(Literal::Bool(true)), Span::UNDEFINED),
                })
                .collect();
            expressions[result] = Expression::CallResult(helper_handle);
            *statement = Statement::Call {
                function: helper_handle,
                arguments,
                result: Some(result),
            };
        }
    }
}

fn rewrite_entry_arguments(
    function: &mut Function,
    types: &UniqueArena<Type>,
    actions: &[(usize, BuiltinAction)],
    needs_prologue: bool,
    workgroup_total: u32,
    globals: &LoweringGlobals,
    helper_handles: &HashMap<HelperKey, Handle<Function>>,
) {
    let mut lane_calls: Vec<(Handle<Function>, Handle<Expression>)> = Vec::new();
    let mut removed: Vec<usize> = Vec::new();
    for (arg_index, action) in actions {
        let replacement = match action {
            BuiltinAction::Keep => continue,
            BuiltinAction::Literal(value) => Expression::Literal(Literal::U32(*value)),
            BuiltinAction::Helper(key) => Expression::CallResult(helper_handles[key]),
        };
        let uses: Vec<Handle<Expression>> = function
            .expressions
            .iter()
            .filter(
                |(_, e)| matches!(e, Expression::FunctionArgument(i) if *i as usize == *arg_index),
            )
            .map(|(h, _)| h)
            .collect();
        for handle in uses {
            if let (BuiltinAction::Helper(key), Expression::CallResult(_)) = (action, &replacement)
            {
                lane_calls.push((helper_handles[key], handle));
            }
            function.expressions[handle] = replacement.clone();
        }
        removed.push(*arg_index);
    }
    removed.sort_unstable();
    for &arg_index in removed.iter().rev() {
        function.arguments.remove(arg_index);
        for (_, expr) in function.expressions.iter_mut() {
            if let Expression::FunctionArgument(i) = expr
                && *i as usize > arg_index
            {
                *i -= 1;
            }
        }
    }

    let mut prologue = Block::new();
    if needs_prologue && let Some(local_index_g) = globals.local_index {
        let local_index = local_invocation_index_expr(function, types, globals, &mut prologue);
        let pointer = function
            .expressions
            .append(Expression::GlobalVariable(local_index_g), Span::UNDEFINED);
        prologue.push(
            Statement::Store {
                pointer,
                value: local_index,
            },
            Span::UNDEFINED,
        );
        if let Some(total_g) = globals.workgroup_invocations {
            let pointer = function
                .expressions
                .append(Expression::GlobalVariable(total_g), Span::UNDEFINED);
            let value = function.expressions.append(
                Expression::Literal(Literal::U32(workgroup_total)),
                Span::UNDEFINED,
            );
            prologue.push(Statement::Store { pointer, value }, Span::UNDEFINED);
        }
    }
    for (helper, result) in lane_calls {
        prologue.push(
            Statement::Call {
                function: helper,
                arguments: Vec::new(),
                result: Some(result),
            },
            Span::UNDEFINED,
        );
    }
    if !prologue.is_empty() {
        function.body.splice(0..0, prologue);
    }
}

/// Expression yielding `local_invocation_index` in an entry point, adding the argument if absent.
fn local_invocation_index_expr(
    function: &mut Function,
    types: &UniqueArena<Type>,
    globals: &LoweringGlobals,
    prologue: &mut Block,
) -> Handle<Expression> {
    let is_local_index =
        |b: &Option<Binding>| matches!(b, Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex)));
    for (arg_index, arg) in function.arguments.iter().enumerate() {
        if is_local_index(&arg.binding) {
            return function.expressions.append(
                Expression::FunctionArgument(arg_index as u32),
                Span::UNDEFINED,
            );
        }
        if let TypeInner::Struct { members, .. } = &types[arg.ty].inner
            && let Some(member) = members.iter().position(|m| is_local_index(&m.binding))
        {
            let base = function.expressions.append(
                Expression::FunctionArgument(arg_index as u32),
                Span::UNDEFINED,
            );
            let access = function.expressions.append(
                Expression::AccessIndex {
                    base,
                    index: member as u32,
                },
                Span::UNDEFINED,
            );
            prologue.push(
                Statement::Emit(Range::new_from_bounds(access, access)),
                Span::UNDEFINED,
            );
            return access;
        }
    }
    let arg_index = function.arguments.len() as u32;
    function.arguments.push(FunctionArgument {
        name: Some(format!("{}local_invocation_index_in", globals.prefix)),
        ty: globals.u32_ty,
        binding: Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex)),
    });
    function
        .expressions
        .append(Expression::FunctionArgument(arg_index), Span::UNDEFINED)
}

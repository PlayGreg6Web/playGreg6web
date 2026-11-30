//! Naga IR hardware subgroup statement builders and workgroup-emulation helper synthesis.

use naga::{
    Barrier, BinaryOperator, Block, CollectiveOperation, Expression, Function, FunctionArgument,
    FunctionResult, GatherMode, GlobalVariable, Handle, Literal, LocalVariable, MathFunction,
    Range, Scalar, ScalarKind, Span, Statement, SubgroupOperation, Type, TypeInner, UniqueArena,
};

use super::ir_analysis::GatherKind;
use super::ir_materialize::LoweringGlobals;
use super::ir_plan::{HelperKey, ScratchBucket, helper_name, value_shape};
use super::types::WaveSize;
// ---------------------------------------------------------------------------
// Naga IR hardware subgroup statement builders (shared with rdna2_to_wgsl)
// ---------------------------------------------------------------------------

/// Emit `subgroupBroadcastFirst(value)` into `func` and return its result expression handle.
pub fn emit_subgroup_broadcast_first(
    func: &mut Function,
    value: Handle<Expression>,
    ty: Handle<Type>,
) -> Handle<Expression> {
    let result = func
        .expressions
        .append(Expression::SubgroupOperationResult { ty }, Span::UNDEFINED);
    func.body.push(
        Statement::SubgroupGather {
            mode: GatherMode::BroadcastFirst,
            argument: value,
            result,
        },
        Span::UNDEFINED,
    );
    result
}

/// Emit `subgroupBallot(predicate)` into `func` and return its `vec4<u32>` result handle.
pub fn emit_subgroup_ballot(
    func: &mut Function,
    predicate: Option<Handle<Expression>>,
) -> Handle<Expression> {
    let result = func
        .expressions
        .append(Expression::SubgroupBallotResult, Span::UNDEFINED);
    func.body.push(
        Statement::SubgroupBallot { result, predicate },
        Span::UNDEFINED,
    );
    result
}

/// Emit `subgroupShuffle(value, lane)` into `func` and return its result expression handle.
pub fn emit_subgroup_shuffle(
    func: &mut Function,
    value: Handle<Expression>,
    lane: Handle<Expression>,
    ty: Handle<Type>,
) -> Handle<Expression> {
    let result = func
        .expressions
        .append(Expression::SubgroupOperationResult { ty }, Span::UNDEFINED);
    func.body.push(
        Statement::SubgroupGather {
            mode: GatherMode::Shuffle(lane),
            argument: value,
            result,
        },
        Span::UNDEFINED,
    );
    result
}

/// Emit `subgroupShuffleXor(value, mask)` into `func` and return its result expression handle.
pub fn emit_subgroup_shuffle_xor(
    func: &mut Function,
    value: Handle<Expression>,
    mask: Handle<Expression>,
    ty: Handle<Type>,
) -> Handle<Expression> {
    let result = func
        .expressions
        .append(Expression::SubgroupOperationResult { ty }, Span::UNDEFINED);
    func.body.push(
        Statement::SubgroupGather {
            mode: GatherMode::ShuffleXor(mask),
            argument: value,
            result,
        },
        Span::UNDEFINED,
    );
    result
}

/// Emit a subgroup collective reduction or scan (`subgroupAdd`, `subgroupMin`, `subgroupMax`,
/// `subgroupAnd`, `subgroupOr`, `subgroupXor`, `subgroupExclusiveAdd`, ...) into `func`.
pub fn emit_subgroup_collective(
    func: &mut Function,
    op: SubgroupOperation,
    collective_op: CollectiveOperation,
    value: Handle<Expression>,
    ty: Handle<Type>,
) -> Handle<Expression> {
    let result = func
        .expressions
        .append(Expression::SubgroupOperationResult { ty }, Span::UNDEFINED);
    func.body.push(
        Statement::SubgroupCollectiveOperation {
            op,
            collective_op,
            argument: value,
            result,
        },
        Span::UNDEFINED,
    );
    result
}

// ---------------------------------------------------------------------------
// naga IR helper construction
// ---------------------------------------------------------------------------

struct FnBuilder {
    function: Function,
    blocks: Vec<Block>,
    u32_ty: Handle<Type>,
}

impl FnBuilder {
    fn new(name: String, result: Handle<Type>, u32_ty: Handle<Type>) -> Self {
        Self {
            function: Function {
                name: Some(name),
                result: Some(FunctionResult {
                    ty: result,
                    binding: None,
                }),
                ..Function::default()
            },
            blocks: vec![Block::new()],
            u32_ty,
        }
    }

    fn arg(&mut self, name: &str, ty: Handle<Type>) -> Handle<Expression> {
        let index = self.function.arguments.len() as u32;
        self.function.arguments.push(FunctionArgument {
            name: Some(name.to_string()),
            ty,
            binding: None,
        });
        self.expr(Expression::FunctionArgument(index))
    }

    fn push(&mut self, statement: Statement) {
        if let Some(block) = self.blocks.last_mut() {
            block.push(statement, Span::UNDEFINED);
        }
    }

    fn expr(&mut self, expression: Expression) -> Handle<Expression> {
        let pre_emitted = expression.needs_pre_emit();
        let handle = self
            .function
            .expressions
            .append(expression, Span::UNDEFINED);
        if !pre_emitted {
            self.push(Statement::Emit(Range::new_from_bounds(handle, handle)));
        }
        handle
    }

    fn named(&mut self, name: &str, handle: Handle<Expression>) -> Handle<Expression> {
        self.function
            .named_expressions
            .insert(handle, name.to_string());
        handle
    }

    fn lit(&mut self, literal: Literal) -> Handle<Expression> {
        self.expr(Expression::Literal(literal))
    }

    fn u32(&mut self, value: u32) -> Handle<Expression> {
        self.lit(Literal::U32(value))
    }

    fn binary(
        &mut self,
        op: BinaryOperator,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Handle<Expression> {
        self.expr(Expression::Binary { op, left, right })
    }

    fn math2(
        &mut self,
        fun: MathFunction,
        arg: Handle<Expression>,
        arg1: Handle<Expression>,
    ) -> Handle<Expression> {
        self.expr(Expression::Math {
            fun,
            arg,
            arg1: Some(arg1),
            arg2: None,
            arg3: None,
        })
    }

    fn select(
        &mut self,
        condition: Handle<Expression>,
        accept: Handle<Expression>,
        reject: Handle<Expression>,
    ) -> Handle<Expression> {
        self.expr(Expression::Select {
            condition,
            accept,
            reject,
        })
    }

    fn global(&mut self, global: Handle<GlobalVariable>) -> Handle<Expression> {
        self.expr(Expression::GlobalVariable(global))
    }

    fn local(&mut self, name: &str, ty: Handle<Type>) -> Handle<Expression> {
        let local = self.function.local_variables.append(
            LocalVariable {
                name: Some(name.to_string()),
                ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        self.expr(Expression::LocalVariable(local))
    }

    fn load(&mut self, pointer: Handle<Expression>) -> Handle<Expression> {
        self.expr(Expression::Load { pointer })
    }

    fn store(&mut self, pointer: Handle<Expression>, value: Handle<Expression>) {
        self.push(Statement::Store { pointer, value });
    }

    fn index(&mut self, base: Handle<Expression>, index: Handle<Expression>) -> Handle<Expression> {
        self.expr(Expression::Access { base, index })
    }

    fn barrier(&mut self) {
        self.push(Statement::ControlBarrier(Barrier::WORK_GROUP));
    }

    fn open(&mut self) {
        self.blocks.push(Block::new());
    }

    fn close(&mut self) -> Block {
        self.blocks.pop().unwrap_or_default()
    }

    fn if_then(&mut self, condition: Handle<Expression>, accept: Block) {
        self.push(Statement::If {
            condition,
            accept,
            reject: Block::new(),
        });
    }

    fn ret(&mut self, value: Handle<Expression>) {
        self.push(Statement::Return { value: Some(value) });
    }

    /// `for (var <var_name> = start; <var_name> < end; <var_name>++) { body(i) }`.
    /// Caller guarantees `end > start` and `end <= 64`.
    fn bounded_lane_loop(
        &mut self,
        var_name: &str,
        start: u32,
        end: Handle<Expression>,
        body: impl FnOnce(&mut Self, Handle<Expression>),
    ) {
        let u32_ty = self.u32_ty;
        let counter = self.local(var_name, u32_ty);
        let first = self.u32(start);
        self.store(counter, first);
        self.open();
        let j = self.load(counter);
        body(self, j);
        let body_block = self.close();
        self.open();
        let current = self.load(counter);
        let one = self.u32(1);
        let next = self.binary(BinaryOperator::Add, current, one);
        self.store(counter, next);
        let done = self.binary(BinaryOperator::GreaterEqual, next, end);
        let continuing = self.close();
        self.push(Statement::Loop {
            body: body_block,
            continuing,
            break_if: Some(done),
        });
    }

    fn finish(mut self) -> Function {
        self.function.body = self.blocks.pop().unwrap_or_default();
        self.function
    }
}

fn load_local_index(b: &mut FnBuilder, globals: &LoweringGlobals) -> Handle<Expression> {
    let local_index_g = globals
        .local_index
        .expect("emulation helpers imply the local_invocation_index global");
    let pointer = b.global(local_index_g);
    let local_index = b.load(pointer);
    b.named("local_index", local_index)
}

fn load_invocations(b: &mut FnBuilder, globals: &LoweringGlobals) -> Handle<Expression> {
    if let Some(total) = globals.uniform_workgroup_total {
        return b.u32(total);
    }
    let total_g = globals
        .workgroup_invocations
        .expect("non-uniform workgroup totals imply the workgroup_invocations global");
    let pointer = b.global(total_g);
    let count = b.load(pointer);
    b.named("invocations", count)
}

fn compute_wave_base(
    b: &mut FnBuilder,
    globals: &LoweringGlobals,
    local_index: Handle<Expression>,
) -> Handle<Expression> {
    let wave_mask = b.u32(globals.wave_size.wave_base_mask());
    let base = b.binary(BinaryOperator::And, local_index, wave_mask);
    b.named("wave_base", base)
}

fn compute_lane(
    b: &mut FnBuilder,
    globals: &LoweringGlobals,
    local_index: Handle<Expression>,
) -> Handle<Expression> {
    let lane_mask = b.u32(globals.wave_size.lane_mask());
    let lane = b.binary(BinaryOperator::And, local_index, lane_mask);
    b.named("lane", lane)
}

pub(super) fn is_bool_type(types: &UniqueArena<Type>, ty: Handle<Type>) -> bool {
    matches!(
        types[ty].inner,
        TypeInner::Scalar(Scalar {
            kind: ScalarKind::Bool,
            ..
        })
    )
}

fn encode_bool(b: &mut FnBuilder, value: Handle<Expression>) -> Handle<Expression> {
    let one = b.u32(1);
    let zero = b.u32(0);
    b.select(value, one, zero)
}

/// Encode a 32-bit scalar/vector or `bool` into its unified `u32`/`vecN<u32>` scratch value
/// using zero-cost, bit-exact `bitcast` (preserves `NaN`, `-0.0`, `INT_MIN`).
fn encode_scratch(
    b: &mut FnBuilder,
    types: &UniqueArena<Type>,
    ty: Handle<Type>,
    value: Handle<Expression>,
) -> Handle<Expression> {
    match value_shape(types, ty).map(|s| s.scalar.kind) {
        Some(ScalarKind::Bool) => encode_bool(b, value),
        Some(ScalarKind::Uint) => value,
        Some(ScalarKind::Sint | ScalarKind::Float) => b.expr(Expression::As {
            expr: value,
            kind: ScalarKind::Uint,
            convert: None,
        }),
        _ => value,
    }
}

/// Decode a `u32`/`vecN<u32>` value loaded from unified workgroup scratch back to `ty`.
fn decode_scratch(
    b: &mut FnBuilder,
    types: &UniqueArena<Type>,
    ty: Handle<Type>,
    value: Handle<Expression>,
) -> Handle<Expression> {
    match value_shape(types, ty).map(|s| s.scalar.kind) {
        Some(ScalarKind::Bool) => {
            let zero = b.u32(0);
            b.binary(BinaryOperator::NotEqual, value, zero)
        }
        Some(ScalarKind::Uint) => value,
        Some(kind @ (ScalarKind::Sint | ScalarKind::Float)) => b.expr(Expression::As {
            expr: value,
            kind,
            convert: None,
        }),
        _ => value,
    }
}

/// Write the caller's value into scratch between two barriers; returns the scratch pointer.
fn publish(
    b: &mut FnBuilder,
    local_index: Handle<Expression>,
    scratch: Handle<GlobalVariable>,
    value: Handle<Expression>,
) -> Handle<Expression> {
    b.barrier();
    let array = b.global(scratch);
    let slot = b.index(array, local_index);
    b.store(slot, value);
    b.barrier();
    array
}

fn combine(
    b: &mut FnBuilder,
    op: SubgroupOperation,
    is_bool: bool,
    left: Handle<Expression>,
    right: Handle<Expression>,
) -> Handle<Expression> {
    match (op, is_bool) {
        (SubgroupOperation::Add, _) => b.binary(BinaryOperator::Add, left, right),
        (SubgroupOperation::Mul, _) => b.binary(BinaryOperator::Multiply, left, right),
        (SubgroupOperation::Min, _) => b.math2(MathFunction::Min, left, right),
        (SubgroupOperation::Max, _) => b.math2(MathFunction::Max, left, right),
        (SubgroupOperation::All | SubgroupOperation::And, true) => {
            b.binary(BinaryOperator::LogicalAnd, left, right)
        }
        (SubgroupOperation::Any | SubgroupOperation::Or, true) => {
            b.binary(BinaryOperator::LogicalOr, left, right)
        }
        (SubgroupOperation::Xor, true) => b.binary(BinaryOperator::NotEqual, left, right),
        (SubgroupOperation::And | SubgroupOperation::All, false) => {
            b.binary(BinaryOperator::And, left, right)
        }
        (SubgroupOperation::Or | SubgroupOperation::Any, false) => {
            b.binary(BinaryOperator::InclusiveOr, left, right)
        }
        (SubgroupOperation::Xor, false) => b.binary(BinaryOperator::ExclusiveOr, left, right),
    }
}

/// Identity element of an exclusive scan: `1` for mul, zero otherwise (add; and the value
/// returned by never-executed unreachable code).
fn identity_value(
    b: &mut FnBuilder,
    types: &UniqueArena<Type>,
    op: SubgroupOperation,
    ty: Handle<Type>,
) -> Handle<Expression> {
    let one = match value_shape(types, ty) {
        Some(shape) if op == SubgroupOperation::Mul => match shape.scalar.kind {
            ScalarKind::Float => Some((Literal::F32(1.0), shape.size)),
            ScalarKind::Sint => Some((Literal::I32(1), shape.size)),
            ScalarKind::Uint => Some((Literal::U32(1), shape.size)),
            _ => None,
        },
        _ => None,
    };
    match one {
        Some((literal, None)) => b.lit(literal),
        Some((literal, Some(size))) => {
            let value = b.lit(literal);
            b.expr(Expression::Splat { size, value })
        }
        None => b.expr(Expression::ZeroValue(ty)),
    }
}

pub(super) fn build_helper(
    key: HelperKey,
    globals: &LoweringGlobals,
    types: &UniqueArena<Type>,
) -> Function {
    let name = helper_name(&globals.prefix, key, types);
    let u32_ty = globals.u32_ty;
    match key {
        HelperKey::Identity { ty } => {
            let mut b = FnBuilder::new(name, ty, u32_ty);
            let value = b.arg("value", ty);
            b.ret(value);
            b.finish()
        }
        HelperKey::Wave1Exclusive { op, ty } => {
            let mut b = FnBuilder::new(name, ty, u32_ty);
            let _value = b.arg("value", ty);
            let identity = identity_value(&mut b, types, op, ty);
            b.ret(identity);
            b.finish()
        }
        HelperKey::Wave1Ballot => {
            let mut b = FnBuilder::new(name, globals.vec4_u32_ty, u32_ty);
            let predicate = b.arg("predicate", globals.bool_ty);
            let bit = encode_bool(&mut b, predicate);
            let zero = b.u32(0);
            let mask = b.expr(Expression::Compose {
                ty: globals.vec4_u32_ty,
                components: vec![bit, zero, zero, zero],
            });
            b.ret(mask);
            b.finish()
        }
        HelperKey::EmuLaneIndex => {
            let mut b = FnBuilder::new(name, u32_ty, u32_ty);
            let local_index = load_local_index(&mut b, globals);
            let lane = compute_lane(&mut b, globals, local_index);
            b.ret(lane);
            b.finish()
        }
        HelperKey::EmuWaveIndex => {
            let mut b = FnBuilder::new(name, u32_ty, u32_ty);
            let local_index = load_local_index(&mut b, globals);
            let shift = b.u32(globals.wave_size.wave_shift());
            let value = b.binary(BinaryOperator::ShiftRight, local_index, shift);
            b.ret(value);
            b.finish()
        }
        HelperKey::EmuBallot => build_emulated_ballot(name, globals),
        HelperKey::EmuCollective { op, collective, ty } => {
            build_emulated_collective(name, globals, types, op, collective, ty)
        }
        HelperKey::EmuGather {
            kind,
            ty,
            signed_index,
        } => build_emulated_gather(name, globals, types, kind, ty, signed_index),
    }
}

fn build_emulated_ballot(name: String, globals: &LoweringGlobals) -> Function {
    let u32_ty = globals.u32_ty;
    let mut b = FnBuilder::new(name, globals.vec4_u32_ty, u32_ty);
    let predicate = b.arg("predicate", globals.bool_ty);
    let local_index = load_local_index(&mut b, globals);
    let base = compute_wave_base(&mut b, globals, local_index);
    let encoded = encode_bool(&mut b, predicate);
    let (scratch, _) = globals.scratch[&ScratchBucket::U32];
    let array = publish(&mut b, local_index, scratch, encoded);

    let wave_lanes_const = globals.wave_size.lane_count();
    let full_waves_only = globals
        .uniform_workgroup_total
        .is_some_and(|t| t.is_multiple_of(wave_lanes_const));
    let single_small_wave = globals.uniform_workgroup_total.filter(|&t| t <= 32);

    let emit_word_loop = |b: &mut FnBuilder,
                          var_name: &str,
                          word_local: Handle<Expression>,
                          word_base: Handle<Expression>,
                          end: Handle<Expression>| {
        b.bounded_lane_loop(var_name, 0, end, |b, j| {
            let slot_index = b.binary(BinaryOperator::Add, word_base, j);
            let slot = b.index(array, slot_index);
            // Scratch holds `0u` or `1u` from `encode_bool`, so no `& 1u` mask is needed.
            let bit_val = b.load(slot);
            let mask31 = b.u32(31);
            let shift = b.binary(BinaryOperator::And, j, mask31);
            let bit = b.binary(BinaryOperator::ShiftLeft, bit_val, shift);
            let current = b.load(word_local);
            let updated = b.binary(BinaryOperator::InclusiveOr, current, bit);
            b.store(word_local, updated);
        });
    };

    let low = b.local("low", u32_ty);
    let zero = b.u32(0);
    b.store(low, zero);

    let high_value = if full_waves_only {
        let low_end = b.u32(32);
        emit_word_loop(&mut b, "j", low, base, low_end);
        if globals.wave_size == WaveSize::Wave64 {
            let high = b.local("high", u32_ty);
            let zero = b.u32(0);
            b.store(high, zero);
            let thirty_two = b.u32(32);
            let hi_base = b.binary(BinaryOperator::Add, base, thirty_two);
            let hi_base = b.named("hi_base", hi_base);
            let hi_end = b.u32(32);
            emit_word_loop(&mut b, "k", high, hi_base, hi_end);
            b.load(high)
        } else {
            b.u32(0)
        }
    } else if let Some(small_total) = single_small_wave {
        let low_end = b.u32(small_total);
        emit_word_loop(&mut b, "j", low, base, low_end);
        b.u32(0)
    } else {
        // Exact active lane count for this wave (always in 1..=wave_lanes); splitting low/high
        // 32-lane halves removes all inner branches and eliminates high-word work on Wave32.
        let count = load_invocations(&mut b, globals);
        let remaining = b.binary(BinaryOperator::Subtract, count, base);
        let wave_lanes = b.u32(wave_lanes_const);
        let wave_len = b.math2(MathFunction::Min, wave_lanes, remaining);
        let wave_len = b.named("wave_len", wave_len);

        let thirty_two = b.u32(32);
        let low_end = b.math2(MathFunction::Min, wave_len, thirty_two);
        let low_end = b.named("low_end", low_end);
        emit_word_loop(&mut b, "j", low, base, low_end);

        if globals.wave_size == WaveSize::Wave64 {
            let high = b.local("high", u32_ty);
            let zero = b.u32(0);
            b.store(high, zero);
            let has_high = b.binary(BinaryOperator::Greater, wave_len, thirty_two);
            b.open();
            let hi_end = b.binary(BinaryOperator::Subtract, wave_len, thirty_two);
            let hi_end = b.named("hi_end", hi_end);
            let hi_base = b.binary(BinaryOperator::Add, base, thirty_two);
            let hi_base = b.named("hi_base", hi_base);
            emit_word_loop(&mut b, "k", high, hi_base, hi_end);
            let high_block = b.close();
            b.if_then(has_high, high_block);
            b.load(high)
        } else {
            b.u32(0)
        }
    };

    let low_value = b.load(low);
    let zero = b.u32(0);
    let mask = b.expr(Expression::Compose {
        ty: globals.vec4_u32_ty,
        components: vec![low_value, high_value, zero, zero],
    });
    b.ret(mask);
    b.finish()
}

fn build_emulated_collective(
    name: String,
    globals: &LoweringGlobals,
    types: &UniqueArena<Type>,
    op: SubgroupOperation,
    collective: CollectiveOperation,
    ty: Handle<Type>,
) -> Function {
    let is_bool = is_bool_type(types, ty);
    let mut b = FnBuilder::new(name, ty, globals.u32_ty);
    let value = b.arg("value", ty);
    let local_index = load_local_index(&mut b, globals);
    let base = compute_wave_base(&mut b, globals, local_index);
    let encoded = encode_scratch(&mut b, types, ty, value);
    let bucket = ScratchBucket::for_type(types, ty);
    let (scratch, _) = globals.scratch[&bucket];
    let array = publish(&mut b, local_index, scratch, encoded);

    // Every lane combines in ascending lane order starting at lane 0, so all lanes of a wave
    // compute bit-identical reductions.
    let acc = b.local("acc", ty);
    let first_slot = b.index(array, base);
    let first = b.load(first_slot);
    let first = decode_scratch(&mut b, types, ty, first);
    b.store(acc, first);

    let emit_loop = |b: &mut FnBuilder, limit: Handle<Expression>| {
        b.bounded_lane_loop("j", 1, limit, |b, j| {
            let slot_index = b.binary(BinaryOperator::Add, base, j);
            let slot = b.index(array, slot_index);
            let lane_value = b.load(slot);
            let lane_value = decode_scratch(b, types, ty, lane_value);
            let current = b.load(acc);
            let combined = combine(b, op, is_bool, current, lane_value);
            b.store(acc, combined);
        });
    };

    let lane = if collective != CollectiveOperation::Reduce {
        Some(compute_lane(&mut b, globals, local_index))
    } else {
        None
    };

    let wave_lanes_const = globals.wave_size.lane_count();
    match collective {
        CollectiveOperation::Reduce => {
            if let Some(total) = globals.uniform_workgroup_total {
                if total == 1 {
                    // Single-invocation workgroup: lane 0 value is already the reduction result.
                } else if total.is_multiple_of(wave_lanes_const) {
                    let limit = b.u32(wave_lanes_const);
                    emit_loop(&mut b, limit);
                } else if total <= wave_lanes_const {
                    let limit = b.u32(total);
                    emit_loop(&mut b, limit);
                } else {
                    let count = b.u32(total);
                    let remaining = b.binary(BinaryOperator::Subtract, count, base);
                    let wave_lanes = b.u32(wave_lanes_const);
                    let wave_len = b.math2(MathFunction::Min, wave_lanes, remaining);
                    let wave_len = b.named("wave_len", wave_len);
                    let one = b.u32(1);
                    let has_more = b.binary(BinaryOperator::Greater, wave_len, one);
                    b.open();
                    emit_loop(&mut b, wave_len);
                    let loop_block = b.close();
                    b.if_then(has_more, loop_block);
                }
            } else {
                let count = load_invocations(&mut b, globals);
                let remaining = b.binary(BinaryOperator::Subtract, count, base);
                let wave_lanes = b.u32(wave_lanes_const);
                let wave_len = b.math2(MathFunction::Min, wave_lanes, remaining);
                let wave_len = b.named("wave_len", wave_len);
                let one = b.u32(1);
                let has_more = b.binary(BinaryOperator::Greater, wave_len, one);
                b.open();
                emit_loop(&mut b, wave_len);
                let loop_block = b.close();
                b.if_then(has_more, loop_block);
            }
        }
        CollectiveOperation::InclusiveScan => {
            let lane = lane.expect("scan needs lane");
            let one = b.u32(1);
            let scan_limit = b.binary(BinaryOperator::Add, lane, one);
            let scan_limit = b.named("scan_limit", scan_limit);
            let has_more = b.binary(BinaryOperator::Greater, scan_limit, one);
            b.open();
            emit_loop(&mut b, scan_limit);
            let loop_block = b.close();
            b.if_then(has_more, loop_block);
        }
        CollectiveOperation::ExclusiveScan => {
            let lane = lane.expect("scan needs lane");
            let one = b.u32(1);
            let has_more = b.binary(BinaryOperator::Greater, lane, one);
            b.open();
            emit_loop(&mut b, lane);
            let loop_block = b.close();
            b.if_then(has_more, loop_block);
        }
    }

    let result = b.load(acc);
    if collective == CollectiveOperation::ExclusiveScan {
        let lane = lane.expect("exclusive scan needs lane");
        let identity = identity_value(&mut b, types, op, ty);
        let zero = b.u32(0);
        let first_lane = b.binary(BinaryOperator::Equal, lane, zero);
        let out = b.select(first_lane, identity, result);
        b.ret(out);
    } else {
        b.ret(result);
    }
    b.finish()
}

fn build_emulated_gather(
    name: String,
    globals: &LoweringGlobals,
    types: &UniqueArena<Type>,
    kind: GatherKind,
    ty: Handle<Type>,
    signed_index: bool,
) -> Function {
    let mut b = FnBuilder::new(name, ty, globals.u32_ty);
    let value = b.arg("value", ty);
    let index = if kind == GatherKind::BroadcastFirst {
        None
    } else {
        let index_ty = if signed_index {
            globals.i32_ty
        } else {
            globals.u32_ty
        };
        let raw = b.arg("lane_operand", index_ty);
        Some(if signed_index {
            b.expr(Expression::As {
                expr: raw,
                kind: ScalarKind::Uint,
                convert: Some(4),
            })
        } else {
            raw
        })
    };
    let local_index = load_local_index(&mut b, globals);
    let encoded = encode_scratch(&mut b, types, ty, value);
    let bucket = ScratchBucket::for_type(types, ty);
    let (scratch, per_lane) = globals.scratch[&bucket];
    let wave_lanes_const = globals.wave_size.lane_count();

    // BroadcastFirst (readfirstlane): under uniform control flow lane 0 is always active and
    // strictly in-bounds; only lane 0 writes, and when no per-lane op shares the bucket we use a
    // compact `num_waves`-element array.
    if kind == GatherKind::BroadcastFirst {
        let lane = compute_lane(&mut b, globals, local_index);
        let slot_idx = if per_lane {
            compute_wave_base(&mut b, globals, local_index)
        } else if globals
            .uniform_workgroup_total
            .is_some_and(|t| t <= wave_lanes_const)
        {
            b.u32(0)
        } else {
            let shift = b.u32(globals.wave_size.wave_shift());
            b.binary(BinaryOperator::ShiftRight, local_index, shift)
        };
        b.barrier();
        let array = b.global(scratch);
        let zero = b.u32(0);
        let is_first = b.binary(BinaryOperator::Equal, lane, zero);
        b.open();
        let write_slot = b.index(array, slot_idx);
        b.store(write_slot, encoded);
        let write_block = b.close();
        b.if_then(is_first, write_block);
        b.barrier();
        let read_slot = b.index(array, slot_idx);
        let loaded = b.load(read_slot);
        let loaded = decode_scratch(&mut b, types, ty, loaded);
        b.ret(loaded);
        return b.finish();
    }

    let base = compute_wave_base(&mut b, globals, local_index);
    let array = publish(&mut b, local_index, scratch, encoded);

    let lanes = b.u32(wave_lanes_const);
    let (source, valid) = match (kind, index) {
        (GatherKind::Broadcast | GatherKind::Shuffle, Some(i)) => {
            let valid = b.binary(BinaryOperator::Less, i, lanes);
            (i, Some(valid))
        }
        (GatherKind::ShuffleXor, Some(i)) => {
            let lane = compute_lane(&mut b, globals, local_index);
            let source = b.binary(BinaryOperator::ExclusiveOr, lane, i);
            let valid = b.binary(BinaryOperator::Less, source, lanes);
            (source, Some(valid))
        }
        (GatherKind::ShuffleDown, Some(i)) => {
            let lane = compute_lane(&mut b, globals, local_index);
            let room = b.binary(BinaryOperator::Subtract, lanes, lane);
            let valid = b.binary(BinaryOperator::Less, i, room);
            let source = b.binary(BinaryOperator::Add, lane, i);
            (source, Some(valid))
        }
        (GatherKind::ShuffleUp, Some(i)) => {
            let lane = compute_lane(&mut b, globals, local_index);
            let valid = b.binary(BinaryOperator::LessEqual, i, lane);
            let source = b.binary(BinaryOperator::Subtract, lane, i);
            (source, Some(valid))
        }
        _ => (b.u32(0), None),
    };
    let lane_mask = b.u32(globals.wave_size.lane_mask());
    let wrapped = b.binary(BinaryOperator::And, source, lane_mask);
    let slot_index = b.binary(BinaryOperator::Add, base, wrapped);

    let full_waves_only = globals
        .uniform_workgroup_total
        .is_some_and(|t| t.is_multiple_of(wave_lanes_const));
    let (read_index, valid) = if full_waves_only {
        (slot_index, valid)
    } else {
        let count = load_invocations(&mut b, globals);
        let one = b.u32(1);
        let last = b.binary(BinaryOperator::Subtract, count, one);
        let clamped = b.math2(MathFunction::Min, slot_index, last);
        let exists = b.binary(BinaryOperator::Less, slot_index, count);
        let combined_valid = match valid {
            Some(valid) => b.binary(BinaryOperator::LogicalAnd, valid, exists),
            None => exists,
        };
        (clamped, Some(combined_valid))
    };

    let slot = b.index(array, read_index);
    let loaded = b.load(slot);
    let loaded = decode_scratch(&mut b, types, ty, loaded);
    // Out-of-range or nonexistent source lanes (undefined in SPIR-V) yield the caller's value.
    let out = match valid {
        Some(valid) => b.select(valid, loaded, value),
        None => loaded,
    };
    b.ret(out);
    b.finish()
}

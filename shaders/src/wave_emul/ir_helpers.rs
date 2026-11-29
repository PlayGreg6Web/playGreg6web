//! Naga IR hardware subgroup statement builders and workgroup-emulation helper synthesis.

use naga::{
    Barrier, BinaryOperator, Block, CollectiveOperation, Expression, Function, FunctionArgument,
    FunctionResult, GatherMode, GlobalVariable, Handle, Literal, LocalVariable, MathFunction,
    Range, Scalar, ScalarKind, Span, Statement, SubgroupOperation, Type, TypeInner, UniqueArena,
};

use super::ir_analysis::GatherKind;
use super::ir_materialize::LoweringGlobals;
use super::ir_plan::{HelperKey, ScratchElement, helper_name, value_shape};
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

/// Values every emulation helper derives from the private lane globals.
struct WaveCoords {
    local_index: Handle<Expression>,
    count: Handle<Expression>,
    base: Handle<Expression>,
    lane: Handle<Expression>,
}

fn wave_coords(b: &mut FnBuilder, globals: &LoweringGlobals) -> WaveCoords {
    // Emulation helpers are only planned together with a prologue entry point, which is what
    // creates these globals.
    let local_index_g = globals
        .local_index
        .expect("emulation helpers imply the local_invocation_index global");
    let total_g = globals
        .workgroup_invocations
        .expect("emulation helpers imply the workgroup_invocations global");
    let pointer = b.global(local_index_g);
    let local_index = b.load(pointer);
    let local_index = b.named("local_index", local_index);
    let pointer = b.global(total_g);
    let count = b.load(pointer);
    let count = b.named("invocations", count);
    let wave_mask = b.u32(globals.wave_size.wave_base_mask());
    let base = b.binary(BinaryOperator::And, local_index, wave_mask);
    let base = b.named("wave_base", base);
    let lane_mask = b.u32(globals.wave_size.lane_mask());
    let lane = b.binary(BinaryOperator::And, local_index, lane_mask);
    let lane = b.named("lane", lane);
    WaveCoords {
        local_index,
        count,
        base,
        lane,
    }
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

/// Encode a value for the scratch array (`bool` -> `u32`).
fn encode(b: &mut FnBuilder, value: Handle<Expression>, is_bool: bool) -> Handle<Expression> {
    if is_bool {
        let one = b.u32(1);
        let zero = b.u32(0);
        b.select(value, one, zero)
    } else {
        value
    }
}

fn decode(b: &mut FnBuilder, value: Handle<Expression>, is_bool: bool) -> Handle<Expression> {
    if is_bool {
        let zero = b.u32(0);
        b.binary(BinaryOperator::NotEqual, value, zero)
    } else {
        value
    }
}

/// Write the caller's value into scratch between two barriers; returns the scratch pointer.
fn publish(
    b: &mut FnBuilder,
    coords: &WaveCoords,
    scratch: Handle<GlobalVariable>,
    value: Handle<Expression>,
) -> Handle<Expression> {
    b.barrier();
    let array = b.global(scratch);
    let slot = b.index(array, coords.local_index);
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
            let bit = encode(&mut b, predicate, true);
            let zero = b.u32(0);
            let mask = b.expr(Expression::Compose {
                ty: globals.vec4_u32_ty,
                components: vec![bit, zero, zero, zero],
            });
            b.ret(mask);
            b.finish()
        }
        HelperKey::EmuLaneIndex | HelperKey::EmuWaveIndex => {
            let mut b = FnBuilder::new(name, u32_ty, u32_ty);
            let coords = wave_coords(&mut b, globals);
            let value = if key == HelperKey::EmuLaneIndex {
                coords.lane
            } else {
                let shift = b.u32(globals.wave_size.wave_shift());
                b.binary(BinaryOperator::ShiftRight, coords.local_index, shift)
            };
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
    let coords = wave_coords(&mut b, globals);
    let encoded = encode(&mut b, predicate, true);
    let scratch = globals.scratch[&ScratchElement::U32];
    let array = publish(&mut b, &coords, scratch, encoded);

    // Exact active lane count for this wave (always in 1..=wave_lanes); splitting low/high 32-lane
    // halves removes all inner branches and eliminates high-word work on Wave32 and partial waves.
    let remaining = b.binary(BinaryOperator::Subtract, coords.count, coords.base);
    let wave_lanes = b.u32(globals.wave_size.lane_count());
    let wave_len = b.math2(MathFunction::Min, wave_lanes, remaining);
    let wave_len = b.named("wave_len", wave_len);

    let low = b.local("low", u32_ty);
    let zero = b.u32(0);
    b.store(low, zero);

    let thirty_two = b.u32(32);
    let low_end = b.math2(MathFunction::Min, wave_len, thirty_two);
    let low_end = b.named("low_end", low_end);
    b.bounded_lane_loop("j", 0, low_end, |b, j| {
        let slot_index = b.binary(BinaryOperator::Add, coords.base, j);
        let slot = b.index(array, slot_index);
        let value = b.load(slot);
        let one = b.u32(1);
        let bit_val = b.binary(BinaryOperator::And, value, one);
        let mask31 = b.u32(31);
        let shift = b.binary(BinaryOperator::And, j, mask31);
        let bit = b.binary(BinaryOperator::ShiftLeft, bit_val, shift);
        let current = b.load(low);
        let updated = b.binary(BinaryOperator::InclusiveOr, current, bit);
        b.store(low, updated);
    });

    let high_value = if globals.wave_size == WaveSize::Wave64 {
        let high = b.local("high", u32_ty);
        let zero = b.u32(0);
        b.store(high, zero);
        let has_high = b.binary(BinaryOperator::Greater, wave_len, thirty_two);
        b.open();
        let hi_end = b.binary(BinaryOperator::Subtract, wave_len, thirty_two);
        let hi_end = b.named("hi_end", hi_end);
        let hi_base = b.binary(BinaryOperator::Add, coords.base, thirty_two);
        let hi_base = b.named("hi_base", hi_base);
        b.bounded_lane_loop("k", 0, hi_end, |b, k| {
            let slot_index = b.binary(BinaryOperator::Add, hi_base, k);
            let slot = b.index(array, slot_index);
            let value = b.load(slot);
            let one = b.u32(1);
            let bit_val = b.binary(BinaryOperator::And, value, one);
            let mask31 = b.u32(31);
            let shift = b.binary(BinaryOperator::And, k, mask31);
            let bit = b.binary(BinaryOperator::ShiftLeft, bit_val, shift);
            let current = b.load(high);
            let updated = b.binary(BinaryOperator::InclusiveOr, current, bit);
            b.store(high, updated);
        });
        let high_block = b.close();
        b.if_then(has_high, high_block);
        b.load(high)
    } else {
        b.u32(0)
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
    let coords = wave_coords(&mut b, globals);
    let encoded = encode(&mut b, value, is_bool);
    let scratch = globals.scratch[&ScratchElement::Of(ty)];
    let array = publish(&mut b, &coords, scratch, encoded);

    // Every lane combines in ascending lane order starting at lane 0, so all lanes of a wave
    // compute bit-identical reductions. Bounding the loop to the exact active range eliminates
    // inner branches and cuts scan/partial-wave work without changing evaluation order.
    let acc = b.local("acc", ty);
    let first_slot = b.index(array, coords.base);
    let first = b.load(first_slot);
    let first = decode(&mut b, first, is_bool);
    b.store(acc, first);

    let limit = match collective {
        CollectiveOperation::Reduce => {
            let remaining = b.binary(BinaryOperator::Subtract, coords.count, coords.base);
            let wave_lanes = b.u32(globals.wave_size.lane_count());
            let wave_len = b.math2(MathFunction::Min, wave_lanes, remaining);
            b.named("wave_len", wave_len)
        }
        CollectiveOperation::InclusiveScan => {
            let one = b.u32(1);
            let scan_limit = b.binary(BinaryOperator::Add, coords.lane, one);
            b.named("scan_limit", scan_limit)
        }
        CollectiveOperation::ExclusiveScan => coords.lane,
    };
    let one = b.u32(1);
    let has_more = b.binary(BinaryOperator::Greater, limit, one);
    b.open();
    b.bounded_lane_loop("j", 1, limit, |b, j| {
        let slot_index = b.binary(BinaryOperator::Add, coords.base, j);
        let slot = b.index(array, slot_index);
        let lane_value = b.load(slot);
        let lane_value = decode(b, lane_value, is_bool);
        let current = b.load(acc);
        let combined = combine(b, op, is_bool, current, lane_value);
        b.store(acc, combined);
    });
    let loop_block = b.close();
    b.if_then(has_more, loop_block);

    let result = b.load(acc);
    if collective == CollectiveOperation::ExclusiveScan {
        let identity = identity_value(&mut b, types, op, ty);
        let zero = b.u32(0);
        let first_lane = b.binary(BinaryOperator::Equal, coords.lane, zero);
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
    let is_bool = is_bool_type(types, ty);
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
    let coords = wave_coords(&mut b, globals);
    let encoded = encode(&mut b, value, is_bool);
    let scratch = globals.scratch[&ScratchElement::Of(ty)];
    let array = publish(&mut b, &coords, scratch, encoded);

    // BroadcastFirst (readfirstlane): under uniform control flow lane 0 (coords.base) is always
    // active and strictly in-bounds, so load it directly without bounds/select overhead.
    if kind == GatherKind::BroadcastFirst {
        let first_slot = b.index(array, coords.base);
        let loaded = b.load(first_slot);
        let loaded = decode(&mut b, loaded, is_bool);
        b.ret(loaded);
        return b.finish();
    }

    let lanes = b.u32(globals.wave_size.lane_count());
    let (source, valid) = match (kind, index) {
        (GatherKind::Broadcast | GatherKind::Shuffle, Some(i)) => {
            let valid = b.binary(BinaryOperator::Less, i, lanes);
            (i, Some(valid))
        }
        (GatherKind::ShuffleXor, Some(i)) => {
            let source = b.binary(BinaryOperator::ExclusiveOr, coords.lane, i);
            let valid = b.binary(BinaryOperator::Less, source, lanes);
            (source, Some(valid))
        }
        (GatherKind::ShuffleDown, Some(i)) => {
            let room = b.binary(BinaryOperator::Subtract, lanes, coords.lane);
            let valid = b.binary(BinaryOperator::Less, i, room);
            let source = b.binary(BinaryOperator::Add, coords.lane, i);
            (source, Some(valid))
        }
        (GatherKind::ShuffleUp, Some(i)) => {
            let valid = b.binary(BinaryOperator::LessEqual, i, coords.lane);
            let source = b.binary(BinaryOperator::Subtract, coords.lane, i);
            (source, Some(valid))
        }
        _ => (b.u32(0), None),
    };
    let lane_mask = b.u32(globals.wave_size.lane_mask());
    let wrapped = b.binary(BinaryOperator::And, source, lane_mask);
    let slot_index = b.binary(BinaryOperator::Add, coords.base, wrapped);
    let one = b.u32(1);
    let last = b.binary(BinaryOperator::Subtract, coords.count, one);
    let clamped = b.math2(MathFunction::Min, slot_index, last);
    let slot = b.index(array, clamped);
    let loaded = b.load(slot);
    let loaded = decode(&mut b, loaded, is_bool);
    let exists = b.binary(BinaryOperator::Less, slot_index, coords.count);
    let valid = match valid {
        Some(valid) => b.binary(BinaryOperator::LogicalAnd, valid, exists),
        None => exists,
    };
    // Out-of-range or nonexistent source lanes (undefined in SPIR-V) yield the caller's value.
    let out = b.select(valid, loaded, value);
    b.ret(out);
    b.finish()
}

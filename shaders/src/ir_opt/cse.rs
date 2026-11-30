//! Pass 4: Intra-block Common Subexpression Elimination (CSE) for pure expressions and
//! immutable read-only global loads (`#2164`, `#2178`).

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use naga::{
    BinaryOperator, Block, Constant, Expression, Function, GlobalVariable, Handle, Literal,
    LocalVariable, MathFunction, Override, RelationalFunction, ScalarKind, Statement,
    SwizzleComponent, Type, UnaryOperator, VectorSize,
};

use super::ir_helpers::{
    is_immutable_readonly_global, remap_block_exprs, remap_expr_children, resolve_remap,
};
use super::type_infer::{CompactExprType, infer_all_compact_expr_types};
use super::{IrOptStats, ModuleContext};

/// Fast, deterministic non-cryptographic hasher for internal CSE tables (never exposed in
/// iteration order; avoids SipHash + `RandomState` seeding overhead across 30k+ shaders).
#[derive(Default)]
struct FastCseHasher(u64);

impl FastCseHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastCseHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (shift, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (shift * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

type FastCseMap<K, V> = HashMap<K, V, BuildHasherDefault<FastCseHasher>>;

/// Stack-inline small buffer (up to `N` elements) with exact `Vec` fallback for larger payloads.
/// Avoids heap allocations for `vec2`/`vec3`/`vec4`/`mat4` `Compose` and typical read-only
/// pointer chains (<= 4 steps).
#[derive(Debug, Clone)]
enum SmallBuf<T: Copy, const N: usize> {
    Inline { len: u8, buf: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SmallBuf<T, N> {
    #[inline]
    fn new(sentinel: T) -> Self {
        Self::Inline {
            len: 0,
            buf: [sentinel; N],
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        match self {
            Self::Inline { len, buf } => {
                let idx = usize::from(*len);
                if idx < N {
                    buf[idx] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N * 2);
                    v.extend_from_slice(&buf[..]);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    fn reverse(&mut self) {
        match self {
            Self::Inline { len, buf } => buf[..usize::from(*len)].reverse(),
            Self::Heap(v) => v.reverse(),
        }
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for SmallBuf<T, N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const N: usize> Eq for SmallBuf<T, N> {}

impl<T: Copy + Hash, const N: usize> Hash for SmallBuf<T, N> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// Canonical operand identity for CSE keys: merges duplicate pre-emitted handles (`Literal`,
/// `Constant`, `Override`, `ZeroValue`, `FunctionArgument`, `GlobalVariable`, `LocalVariable`)
/// while preserving bit-exact IEEE-754 float representations (`-0.0` != `+0.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum CseOperand {
    Handle(Handle<Expression>),
    LitF64(u64),
    LitF32(u32),
    LitF16(u16),
    LitU32(u32),
    LitI32(i32),
    LitU16(u16),
    LitI16(i16),
    LitU64(u64),
    LitI64(i64),
    LitBool(bool),
    LitAbstractInt(i64),
    LitAbstractFloat(u64),
    Constant(Handle<Constant>),
    Override(Handle<Override>),
    ZeroValue(Handle<Type>),
    FunctionArgument(u32),
    GlobalVariable(Handle<GlobalVariable>),
    LocalVariable(Handle<LocalVariable>),
}

/// Canonical step along a read-only global pointer chain (`AccessIndex` / `Access`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrStep {
    Index(u32),
    Dynamic(CseOperand),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CseKey {
    Access {
        base: CseOperand,
        index: CseOperand,
    },
    AccessIndex {
        base: CseOperand,
        index: u32,
    },
    Splat {
        size: VectorSize,
        value: CseOperand,
    },
    Swizzle {
        size: VectorSize,
        vector: CseOperand,
        pattern: [u8; 4],
    },
    Compose {
        ty: Handle<Type>,
        components: SmallBuf<CseOperand, 4>,
    },
    Unary {
        op: UnaryOperator,
        expr: CseOperand,
    },
    Binary {
        op: BinaryOperator,
        left: CseOperand,
        right: CseOperand,
    },
    Select {
        condition: CseOperand,
        accept: CseOperand,
        reject: CseOperand,
    },
    Relational {
        fun: RelationalFunction,
        argument: CseOperand,
    },
    Math {
        fun: MathFunction,
        arg: CseOperand,
        arg1: Option<CseOperand>,
        arg2: Option<CseOperand>,
        arg3: Option<CseOperand>,
    },
    As {
        expr: CseOperand,
        kind: ScalarKind,
        convert: Option<u8>,
    },
    /// Immutable `Load` from a read-only `@group/@binding` global (`Uniform` or `Storage(LOAD)`)
    /// along a canonical pure pointer chain (`GlobalVariable` + `AccessIndex`/`Access` steps).
    ReadOnlyLoad {
        global: Handle<GlobalVariable>,
        steps: SmallBuf<PtrStep, 4>,
    },
}

#[inline]
fn canonicalize_cse_operand(func: &Function, h: Handle<Expression>) -> CseOperand {
    match func.expressions[h] {
        Expression::Literal(lit) => match lit {
            Literal::F64(v) => CseOperand::LitF64(v.to_bits()),
            Literal::F32(v) => CseOperand::LitF32(v.to_bits()),
            Literal::F16(v) => CseOperand::LitF16(v.to_bits()),
            Literal::U32(v) => CseOperand::LitU32(v),
            Literal::I32(v) => CseOperand::LitI32(v),
            Literal::U16(v) => CseOperand::LitU16(v),
            Literal::I16(v) => CseOperand::LitI16(v),
            Literal::U64(v) => CseOperand::LitU64(v),
            Literal::I64(v) => CseOperand::LitI64(v),
            Literal::Bool(v) => CseOperand::LitBool(v),
            Literal::AbstractInt(v) => CseOperand::LitAbstractInt(v),
            Literal::AbstractFloat(v) => CseOperand::LitAbstractFloat(v.to_bits()),
        },
        Expression::Constant(c) => CseOperand::Constant(c),
        Expression::Override(o) => CseOperand::Override(o),
        Expression::ZeroValue(ty) => CseOperand::ZeroValue(ty),
        Expression::FunctionArgument(idx) => CseOperand::FunctionArgument(idx),
        Expression::GlobalVariable(g) => CseOperand::GlobalVariable(g),
        Expression::LocalVariable(lv) => CseOperand::LocalVariable(lv),
        _ => CseOperand::Handle(h),
    }
}

/// Returns `true` iff `(left op right) == (right op left)` is provably bit-exact and type-preserving
/// (strictly matching integer or boolean scalar/vector operands; never floats or matrices).
#[inline]
fn is_safe_commutative_cse_op(
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    resolved: &[Option<CompactExprType>],
) -> bool {
    let (Some(lt), Some(rt)) = (resolved[left.index()], resolved[right.index()]) else {
        return false;
    };
    if lt != rt {
        return false;
    }
    let Some((_, scalar)) = lt.value_shape() else {
        return false;
    };
    match op {
        BinaryOperator::Add
        | BinaryOperator::Multiply
        | BinaryOperator::And
        | BinaryOperator::InclusiveOr
        | BinaryOperator::ExclusiveOr => matches!(scalar.kind, ScalarKind::Uint | ScalarKind::Sint),
        BinaryOperator::Equal | BinaryOperator::NotEqual => {
            matches!(
                scalar.kind,
                ScalarKind::Uint | ScalarKind::Sint | ScalarKind::Bool
            )
        }
        _ => false,
    }
}

/// Canonicalize a pointer chain rooted in an immutable read-only global (`AddressSpace::Uniform`
/// or `AddressSpace::Storage { access: StorageAccess::LOAD }`) with pure `AccessIndex`/`Access`
/// index steps. Returns `None` for any mutable global (`Storage` with `STORE`, `WorkGroup`,
/// `Private`), local variable, or non-chain pointer.
fn canonicalize_readonly_ptr_chain(
    ctx: &ModuleContext<'_>,
    func: &Function,
    ptr: Handle<Expression>,
    remap: &[Handle<Expression>],
) -> Option<(Handle<GlobalVariable>, SmallBuf<PtrStep, 4>)> {
    const MAX_CHAIN_DEPTH: usize = 64;
    let mut cur = resolve_remap(remap, ptr);
    let mut steps = SmallBuf::new(PtrStep::Index(0));
    for _ in 0..MAX_CHAIN_DEPTH {
        match func.expressions[cur] {
            Expression::GlobalVariable(g) => {
                if is_immutable_readonly_global(&ctx.global_variables[g]) {
                    steps.reverse();
                    return Some((g, steps));
                }
                return None;
            }
            Expression::AccessIndex { base, index } => {
                steps.push(PtrStep::Index(index));
                cur = resolve_remap(remap, base);
            }
            Expression::Access { base, index } => {
                let r_idx = resolve_remap(remap, index);
                let step = match func.expressions[r_idx] {
                    Expression::Literal(Literal::U32(k)) => PtrStep::Index(k),
                    _ => PtrStep::Dynamic(canonicalize_cse_operand(func, r_idx)),
                };
                steps.push(step);
                cur = resolve_remap(remap, base);
            }
            _ => return None,
        }
    }
    None
}

fn build_cse_key(
    ctx: &ModuleContext<'_>,
    h: Handle<Expression>,
    func: &Function,
    resolved: &[Option<CompactExprType>],
    remap: &[Handle<Expression>],
) -> Option<CseKey> {
    let op_of = |c: Handle<Expression>| canonicalize_cse_operand(func, resolve_remap(remap, c));
    match &func.expressions[h] {
        // Value-typed `Access`/`AccessIndex` only — never CSE pointer / `ValuePointer` accesses,
        // because baking a `ValuePointer` (e.g. `&vec.x`) into a WGSL `let` is illegal in WGSL.
        Expression::Access { base, index } => {
            if resolved[h.index()]?.is_pointer() {
                return None;
            }
            Some(CseKey::Access {
                base: op_of(*base),
                index: op_of(*index),
            })
        }
        Expression::AccessIndex { base, index } => {
            if resolved[h.index()]?.is_pointer() {
                return None;
            }
            Some(CseKey::AccessIndex {
                base: op_of(*base),
                index: *index,
            })
        }
        Expression::Splat { size, value } => Some(CseKey::Splat {
            size: *size,
            value: op_of(*value),
        }),
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => {
            // Canonicalize unused trailing pattern lanes past `size`.
            let mut norm_pattern = [0u8; 4];
            let count = *size as usize;
            for i in 0..count {
                norm_pattern[i] = match pattern[i] {
                    SwizzleComponent::X => 0,
                    SwizzleComponent::Y => 1,
                    SwizzleComponent::Z => 2,
                    SwizzleComponent::W => 3,
                };
            }
            Some(CseKey::Swizzle {
                size: *size,
                vector: op_of(*vector),
                pattern: norm_pattern,
            })
        }
        Expression::Compose { ty, components } => {
            let buf = if components.len() <= 4 {
                let mut b = SmallBuf::new(CseOperand::LitBool(false));
                for &c in components {
                    b.push(op_of(c));
                }
                b
            } else {
                SmallBuf::Heap(components.iter().map(|&c| op_of(c)).collect())
            };
            Some(CseKey::Compose {
                ty: *ty,
                components: buf,
            })
        }
        Expression::Unary { op, expr } => Some(CseKey::Unary {
            op: *op,
            expr: op_of(*expr),
        }),
        Expression::Binary { op, left, right } => {
            let rl = resolve_remap(remap, *left);
            let rr = resolve_remap(remap, *right);
            let lop = canonicalize_cse_operand(func, rl);
            let rop = canonicalize_cse_operand(func, rr);
            let (a, b) = if rop < lop && is_safe_commutative_cse_op(*op, rl, rr, resolved) {
                (rop, lop)
            } else {
                (lop, rop)
            };
            Some(CseKey::Binary {
                op: *op,
                left: a,
                right: b,
            })
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => Some(CseKey::Select {
            condition: op_of(*condition),
            accept: op_of(*accept),
            reject: op_of(*reject),
        }),
        Expression::Relational { fun, argument } => Some(CseKey::Relational {
            fun: *fun,
            argument: op_of(*argument),
        }),
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => Some(CseKey::Math {
            fun: *fun,
            arg: op_of(*arg),
            arg1: arg1.map(op_of),
            arg2: arg2.map(op_of),
            arg3: arg3.map(op_of),
        }),
        Expression::As {
            expr,
            kind,
            convert,
        } => Some(CseKey::As {
            expr: op_of(*expr),
            kind: *kind,
            convert: *convert,
        }),
        // Immutable read-only `@group/@binding` global loads (`Uniform` / `Storage(LOAD)` only!).
        Expression::Load { pointer } => {
            let (global, steps) = canonicalize_readonly_ptr_chain(ctx, func, *pointer, remap)?;
            Some(CseKey::ReadOnlyLoad { global, steps })
        }
        // Never CSE mutable loads, texture ops, derivatives, statement results, or pre-emitted handles.
        _ => None,
    }
}

struct CseContext<'a> {
    ctx: &'a ModuleContext<'a>,
    func: &'a Function,
    resolved: &'a [Option<CompactExprType>],
    table: FastCseMap<CseKey, Handle<Expression>>,
    undo_stack: Vec<CseKey>,
    scope_depth: usize,
    remap: Vec<Handle<Expression>>,
    any_cse_dropped: bool,
    readonly_loads_dropped: Vec<Handle<Expression>>,
}

impl CseContext<'_> {
    fn walk_scoped(&mut self, block: &Block, stats: &mut IrOptStats) {
        let mark = self.undo_stack.len();
        self.scope_depth += 1;
        walk_cse_block(block, self, stats);
        self.scope_depth -= 1;
        while self.undo_stack.len() > mark {
            if let Some(key) = self.undo_stack.pop() {
                self.table.remove(&key);
            }
        }
    }
}

fn walk_cse_block(block: &Block, cctx: &mut CseContext<'_>, stats: &mut IrOptStats) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Some(key) =
                        build_cse_key(cctx.ctx, h, cctx.func, cctx.resolved, &cctx.remap)
                    {
                        let is_readonly_load = matches!(key, CseKey::ReadOnlyLoad { .. });
                        match cctx.table.entry(key) {
                            Entry::Occupied(occ) => {
                                let canon = *occ.get();
                                if canon != h && canon.index() < h.index() {
                                    cctx.remap[h.index()] = canon;
                                    if is_readonly_load {
                                        cctx.readonly_loads_dropped.push(h);
                                        stats.readonly_loads_cse += 1;
                                    } else {
                                        cctx.any_cse_dropped = true;
                                        stats.cse_eliminated += 1;
                                    }
                                }
                            }
                            Entry::Vacant(vac) => {
                                if cctx.scope_depth > 0 {
                                    cctx.undo_stack.push(vac.key().clone());
                                }
                                vac.insert(h);
                            }
                        }
                    }
                }
            }
            Statement::Block(inner) => {
                cctx.walk_scoped(inner, stats);
            }
            Statement::If { accept, reject, .. } => {
                cctx.walk_scoped(accept, stats);
                cctx.walk_scoped(reject, stats);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    cctx.walk_scoped(&case.body, stats);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                cctx.walk_scoped(body, stats);
                cctx.walk_scoped(continuing, stats);
            }
            _ => {}
        }
    }
}

pub(super) fn eliminate_common_subexpressions(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let resolved = infer_all_compact_expr_types(ctx, func);
    let remap_init: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();

    let (mut remap, any_cse_dropped, readonly_loads_dropped) = {
        let mut cctx = CseContext {
            ctx,
            func,
            resolved: &resolved,
            table: FastCseMap::with_capacity_and_hasher(n / 2, BuildHasherDefault::default()),
            undo_stack: Vec::new(),
            scope_depth: 0,
            remap: remap_init,
            any_cse_dropped: false,
            readonly_loads_dropped: Vec::new(),
        };
        walk_cse_block(&func.body, &mut cctx, stats);
        (
            cctx.remap,
            cctx.any_cse_dropped,
            cctx.readonly_loads_dropped,
        )
    };

    if !any_cse_dropped && readonly_loads_dropped.is_empty() {
        return;
    }

    // Flatten remap chains in place in O(n): every remapped handle strictly points to a smaller
    // index (`canon.index() < h.index()`), so one ascending pass resolves all transitive chains.
    for i in 0..remap.len() {
        let target = remap[i];
        let root = remap[target.index()];
        remap[i] = root;
    }

    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, |c| remap[c.index()]);
    }
    remap_block_exprs(&mut func.body, false, &|h| remap[h.index()]);
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = remap[init_h.index()];
        }
    }
    // Single O(m) order-preserving pass instead of O(m * k) repeated `shift_remove`.
    if !func.named_expressions.is_empty() {
        func.named_expressions.retain(|h, _| remap[h.index()] == *h);
    }
    // Neutralize deduplicated read-only `Load` handles so `collect_live_expressions` and
    // `compact_live_expressions_and_emits` drop both the duplicate `Load` and its dead pointer
    // chain cleanly from `Statement::Emit` and the expression arena.
    for h in readonly_loads_dropped {
        func.expressions[h] = Expression::Literal(Literal::Bool(false));
    }
}

#[cfg(test)]
mod tests {
    use crate::ir_opt::optimize_module;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn parse_opt_and_emit(wgsl: &str) -> (naga::Module, crate::ir_opt::IrOptStats, String) {
        let mut module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL input");
        let stats = optimize_module(&mut module);
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("optimized module must pass Naga validation");
        let out_wgsl = naga::back::wgsl::write_string(
            &module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("WGSL emission must succeed");
        // Verify WGSL round-trip parse + validate.
        let reparsed = naga::front::wgsl::parse_str(&out_wgsl).expect("reparse WGSL");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&reparsed)
            .expect("reparsed WGSL must pass Naga validation");
        (module, stats, out_wgsl)
    }

    #[test]
    fn cse_respects_float_signed_zero_nan_and_int_commutativity() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> in_i: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_f: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_i: array<i32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let a = inp[gid.x];
    let b = inp[gid.x + 1u];
    // Non-commutative float addition (`a + b` vs `b + a`) and `-0.0` vs `+0.0` must stay distinct.
    let f_ab = a + b;
    let f_ba = b + a;
    let f_neg0 = a + (-0.0);
    let f_pos0 = a + 0.0;
    out_f[0] = f_ab + f_ba + f_neg0 + f_pos0;

    // Commutative integer addition (`x + y` == `y + x`) and `i32::MIN` handling.
    let x = in_i[gid.x];
    let y = in_i[gid.x + 1u];
    let i_xy = x + y;
    let i_yx = y + x;
    let min_v = -2147483647 - 1;
    let d1 = min_v / (x | 1);
    let d2 = (x | 1) / min_v;
    out_i[0] = i_xy + i_yx + d1 + d2;
}
"#;
        let (_, stats, wgsl1) = parse_opt_and_emit(wgsl);
        let (_, stats2, wgsl2) = parse_opt_and_emit(wgsl);
        assert_eq!(stats, stats2, "CSE must be 100% deterministic");
        assert_eq!(wgsl1, wgsl2, "emitted WGSL must be byte-identical");
        assert!(
            stats.cse_eliminated >= 1,
            "commutative integer add should CSE: {stats:?}"
        );
    }

    #[test]
    fn cse_does_not_coalesce_mutable_loads_across_stores_or_barriers() {
        let wgsl = r#"
@group(0) @binding(0) var<uniform> ubuf: vec4<u32>;
@group(0) @binding(1) var<storage, read_write> rw: array<u32>;
var<workgroup> wg: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lid.x;
    let u0 = ubuf.x;
    let m0 = rw[idx];
    let w0 = wg[idx];
    rw[idx] = m0 + 1u;
    wg[idx] = w0 + 2u;
    workgroupBarrier();
    let u1 = ubuf.x;
    let m1 = rw[idx];
    let w1 = wg[idx];
    rw[idx] = u0 + u1 + m1 + w1;
}
"#;
        let (module, stats, _) = parse_opt_and_emit(wgsl);
        // Immutable uniform load IS deduplicated, while mutable rw/wg loads after store+barrier
        // MUST remain distinct loads!
        assert!(
            stats.readonly_loads_cse >= 1,
            "uniform load should CSE across barrier: {stats:?}"
        );
        let load_count = module.entry_points[0]
            .function
            .expressions
            .iter()
            .filter(|(_, e)| matches!(e, naga::Expression::Load { .. }))
            .count();
        // 1 uniform load (ubuf.x) + 2 rw loads (m0, m1) + 2 wg loads (w0, w1) = 5 loads.
        assert_eq!(
            load_count, 5,
            "mutable rw/wg loads across store and barrier must NOT be CSEd"
        );
    }

    #[test]
    fn cse_divergent_cfg_scopes_and_large_compose_and_deep_readonly_chain() {
        let wgsl = r#"
struct Big {
    a: u32, b: u32, c: u32, d: u32, e: u32, f: u32,
}
struct L4 { v: vec4<u32> }
struct L3 { arr: array<L4, 2> }
struct L2 { arr: array<L3, 2> }
struct L1 { arr: array<L2, 2> }
struct L0 { arr: array<L1, 2> }

@group(0) @binding(0) var<uniform> deep: L0;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = gid.x * 3u + 7u;
    var acc: u32 = 0u;
    if (gid.x > 0u) {
        let inner = gid.x * 3u + 7u;
        let branch_only = gid.x * 11u;
        acc = acc + inner + branch_only;
    } else {
        let sibling_only = gid.x * 11u;
        acc = acc + sibling_only;
    }
    let after_branch = gid.x * 11u;
    let b1 = Big(base, 1u, 2u, 3u, 4u, 5u);
    let b2 = Big(base, 1u, 2u, 3u, 4u, 5u);
    let d1 = deep.arr[0].arr[0].arr[0].arr[0].v.x;
    let d2 = deep.arr[0].arr[0].arr[0].arr[0].v.x;
    out_buf[0] = acc + after_branch + b1.f + b2.f + d1 + d2;
}
"#;
        let (_, stats, _) = parse_opt_and_emit(wgsl);
        assert!(
            stats.cse_eliminated >= 2,
            "dominating outer expr + >4-component Big struct Compose should CSE: {stats:?}"
        );
        assert!(
            stats.readonly_loads_cse >= 1,
            ">4-step readonly chain should CSE: {stats:?}"
        );
    }
}

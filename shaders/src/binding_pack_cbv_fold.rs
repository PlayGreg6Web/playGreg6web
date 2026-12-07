//! CBV-into-storage and cross-address-space CBV folding passes.

use std::collections::{BTreeMap, BTreeSet};

use naga::{
    AddressSpace, Arena, BinaryOperator, Block, Expression, FastIndexMap, Function, GlobalVariable,
    Handle, Literal, MathFunction, Module, Range, Scalar, ScalarKind, Span, Statement,
    StorageAccess, Type, TypeInner, VectorSize,
};

use super::{
    GlobalAction, KnownTableSgprs, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts,
    StageBindingLimits, collect_call_arg_globals, dedup_alias_source, is_pre_emitted_expr,
    is_rdna2_cbv_vec4_u32_struct, is_runtime_u32_storage_array, merge_lane_max_count,
    module_has_local_pointer_in_space, rebuild_globals_with_remap, remap_block_with_emit,
    remap_expr_handles, sync_bindings_with_module,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

#[derive(Clone, Copy)]
pub(super) enum CbvIdx {
    Const(u32),
    Dyn(Handle<Expression>),
}

#[derive(Clone, Copy)]
pub(super) enum CbvChain {
    Global(Handle<GlobalVariable>),
    DataPtr(Handle<GlobalVariable>),
    VecPtr {
        cb: Handle<GlobalVariable>,
        vec_idx: CbvIdx,
    },
    CompPtr {
        cb: Handle<GlobalVariable>,
        vec_idx: CbvIdx,
        comp: CbvIdx,
    },
}

pub(super) fn classify_cbv_chains_in_function(
    func: &Function,
    candidates: &[bool],
    disqualified: &mut [bool],
) -> Vec<Option<CbvChain>> {
    let n = func.expressions.len();
    let mut chains: Vec<Option<CbvChain>> = vec![None; n];

    let mark_bad = |h: Handle<Expression>, chains: &[Option<CbvChain>], disq: &mut [bool]| {
        if let Some(ch) = chains.get(h.index()).copied().flatten() {
            let cb = match ch {
                CbvChain::Global(g)
                | CbvChain::DataPtr(g)
                | CbvChain::VecPtr { cb: g, .. }
                | CbvChain::CompPtr { cb: g, .. } => g,
            };
            disq[cb.index()] = true;
        }
    };

    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(g) if candidates.get(g.index()).copied().unwrap_or(false) => {
                chains[h.index()] = Some(CbvChain::Global(g));
            }
            Expression::AccessIndex { base, index } => {
                match chains.get(base.index()).copied().flatten() {
                    Some(CbvChain::Global(cb)) if index == 0 => {
                        chains[h.index()] = Some(CbvChain::DataPtr(cb));
                    }
                    Some(CbvChain::DataPtr(cb)) => {
                        chains[h.index()] = Some(CbvChain::VecPtr {
                            cb,
                            vec_idx: CbvIdx::Const(index),
                        });
                    }
                    Some(CbvChain::VecPtr { cb, vec_idx }) if index < 4 => {
                        chains[h.index()] = Some(CbvChain::CompPtr {
                            cb,
                            vec_idx,
                            comp: CbvIdx::Const(index),
                        });
                    }
                    Some(_) => mark_bad(base, &chains, disqualified),
                    None => {}
                }
            }
            Expression::Access { base, index } => {
                mark_bad(index, &chains, disqualified);
                match chains.get(base.index()).copied().flatten() {
                    Some(CbvChain::DataPtr(cb)) => {
                        chains[h.index()] = Some(CbvChain::VecPtr {
                            cb,
                            vec_idx: CbvIdx::Dyn(index),
                        });
                    }
                    Some(CbvChain::VecPtr { cb, vec_idx }) => {
                        chains[h.index()] = Some(CbvChain::CompPtr {
                            cb,
                            vec_idx,
                            comp: CbvIdx::Dyn(index),
                        });
                    }
                    Some(_) => mark_bad(base, &chains, disqualified),
                    None => {}
                }
            }
            Expression::Load { pointer } => {
                match chains.get(pointer.index()).copied().flatten() {
                    Some(CbvChain::VecPtr { .. } | CbvChain::CompPtr { .. }) => {
                        // Supported load site!
                    }
                    Some(_) => mark_bad(pointer, &chains, disqualified),
                    None => {}
                }
            }
            _ => {
                // Any other expression referencing a CbvChain pointer disqualifies that CBV.
                let mut tmp = expr.clone();
                remap_expr_handles(&mut tmp, &mut |child| {
                    mark_bad(child, &chains, disqualified);
                    child
                });
            }
        }
    }

    // Disqualify any CBV whose pointer handle appears directly in any statement or local init.
    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init {
            mark_bad(init, &chains, disqualified);
        }
    }
    fn check_stmt_block(
        block: &Block,
        chains: &[Option<CbvChain>],
        disq: &mut [bool],
        mark_bad: &impl Fn(Handle<Expression>, &[Option<CbvChain>], &mut [bool]),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_) => {}
                Statement::Block(inner) => check_stmt_block(inner, chains, disq, mark_bad),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_bad(*condition, chains, disq);
                    check_stmt_block(accept, chains, disq, mark_bad);
                    check_stmt_block(reject, chains, disq, mark_bad);
                }
                Statement::Switch { selector, cases } => {
                    mark_bad(*selector, chains, disq);
                    for case in cases {
                        check_stmt_block(&case.body, chains, disq, mark_bad);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(c) = break_if {
                        mark_bad(*c, chains, disq);
                    }
                    check_stmt_block(body, chains, disq, mark_bad);
                    check_stmt_block(continuing, chains, disq, mark_bad);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_bad(*v, chains, disq);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_bad(*pointer, chains, disq);
                    mark_bad(*value, chains, disq);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_bad(*pointer, chains, disq);
                    mark_bad(*value, chains, disq);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, chains, disq);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_bad(*pointer, chains, disq);
                }
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark_bad(arg, chains, disq);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_bad(*image, chains, disq);
                    mark_bad(*coordinate, chains, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, chains, disq);
                    }
                    mark_bad(*value, chains, disq);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_bad(*image, chains, disq);
                    mark_bad(*coordinate, chains, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, chains, disq);
                    }
                    mark_bad(*value, chains, disq);
                }
                _ => {}
            }
        }
    }
    check_stmt_block(&func.body, &chains, disqualified, &mark_bad);

    chains
}

pub(super) fn rewrite_folded_cbvs_in_function(
    func: &mut Function,
    cb_to_sbuf: &[Option<(Handle<GlobalVariable>, u32)>],
    vec4_u32_ty: Handle<Type>,
) {
    let active: Vec<bool> = cb_to_sbuf.iter().map(Option::is_some).collect();
    let mut disq = vec![false; active.len()];
    let chains = classify_cbv_chains_in_function(func, &active, &mut disq);
    if chains.iter().all(Option::is_none) {
        return;
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut extra_emits: Vec<Option<Range<Expression>>> = vec![None; old_len];

    // Collect every distinct target `sbuf` loaded by folded CBVs in this function so we hoist
    // `buf_len = arrayLength(&sbuf)` and `max_idx = max(buf_len, 1u) - 1u` once at function entry.
    let mut target_sbufs: BTreeSet<Handle<GlobalVariable>> = BTreeSet::new();
    for (_old_h, expr) in func.expressions.iter() {
        if let Expression::Load { pointer } = *expr
            && let Some(chain) = chains[pointer.index()]
            && let CbvChain::CompPtr { cb, .. } | CbvChain::VecPtr { cb, .. } = chain
        {
            let (sbuf, _) = cb_to_sbuf[cb.index()].expect("folded CBV must have target sbuf");
            target_sbufs.insert(sbuf);
        }
    }

    let mut hoisted_zero: Option<Handle<Expression>> = None;
    let mut sbuf_ptrs: BTreeMap<Handle<GlobalVariable>, Handle<Expression>> = BTreeMap::new();
    let mut hoisted_bounds: BTreeMap<Handle<GlobalVariable>, (Handle<Expression>, Handle<Expression>)> =
        BTreeMap::new();
    let mut hoist_emit_range: Option<Range<Expression>> = None;
    if !target_sbufs.is_empty() {
        // Append all hoisted pre-emitted expressions FIRST so all hoisted emitted ops stay contiguous.
        let zero = new_exprs.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
        let one = new_exprs.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        hoisted_zero = Some(zero);
        for &sbuf in &target_sbufs {
            let ptr = new_exprs.append(Expression::GlobalVariable(sbuf), Span::UNDEFINED);
            sbuf_ptrs.insert(sbuf, ptr);
        }
        let mut hoist_first: Option<Handle<Expression>> = None;
        let mut hoist_last: Option<Handle<Expression>> = None;
        for &sbuf in &target_sbufs {
            let sbuf_ptr = sbuf_ptrs[&sbuf];
            let buf_len = new_exprs.append(Expression::ArrayLength(sbuf_ptr), Span::UNDEFINED);
            let clamped_len = new_exprs.append(
                Expression::Math {
                    fun: MathFunction::Max,
                    arg: buf_len,
                    arg1: Some(one),
                    arg2: None,
                    arg3: None,
                },
                Span::UNDEFINED,
            );
            let max_idx = new_exprs.append(
                Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: clamped_len,
                    right: one,
                },
                Span::UNDEFINED,
            );
            hoist_first.get_or_insert(buf_len);
            hoist_last = Some(max_idx);
            hoisted_bounds.insert(sbuf, (buf_len, max_idx));
        }
        hoist_emit_range = hoist_first
            .zip(hoist_last)
            .map(|(first, last)| Range::new_from_bounds(first, last));
    }

    let append_guarded_word_load = |new_exprs: &mut Arena<Expression>,
                                    sbuf_ptr: Handle<Expression>,
                                    buf_len: Handle<Expression>,
                                    max_idx: Handle<Expression>,
                                    zero: Handle<Expression>,
                                    word_idx: Handle<Expression>|
     -> (Handle<Expression>, Handle<Expression>) {
        let in_bounds = new_exprs.append(
            Expression::Binary {
                op: BinaryOperator::Less,
                left: word_idx,
                right: buf_len,
            },
            Span::UNDEFINED,
        );
        let safe_idx = new_exprs.append(
            Expression::Math {
                fun: MathFunction::Min,
                arg: word_idx,
                arg1: Some(max_idx),
                arg2: None,
                arg3: None,
            },
            Span::UNDEFINED,
        );
        let elem_ptr = new_exprs.append(
            Expression::Access {
                base: sbuf_ptr,
                index: safe_idx,
            },
            Span::UNDEFINED,
        );
        let raw_val = new_exprs.append(Expression::Load { pointer: elem_ptr }, Span::UNDEFINED);
        let selected = new_exprs.append(
            Expression::Select {
                condition: in_bounds,
                accept: raw_val,
                reject: zero,
            },
            Span::UNDEFINED,
        );
        (in_bounds, selected)
    };

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        if chains[old_idx].is_some() {
            // Pointer expression into a folded CBV: elide completely.
            continue;
        }
        if let Expression::Load { pointer } = *expr
            && let Some(chain) = chains[pointer.index()]
        {
            match chain {
                CbvChain::CompPtr { cb, vec_idx, comp } => {
                    let (sbuf, word_offset) =
                        cb_to_sbuf[cb.index()].expect("folded CBV must have target sbuf");
                    let sbuf_ptr = sbuf_ptrs[&sbuf];
                    let (buf_len, max_idx) = hoisted_bounds[&sbuf];
                    let zero = hoisted_zero.expect("hoisted zero literal");
                    // Append all pre-emitted literals FIRST so all emitted ops stay contiguous.
                    let const_four = matches!(vec_idx, CbvIdx::Dyn(_))
                        .then(|| new_exprs.append(Expression::Literal(Literal::U32(4)), Span::UNDEFINED));
                    let const_word_lit = match (vec_idx, comp) {
                        (CbvIdx::Const(k), CbvIdx::Const(c)) => Some(new_exprs.append(
                            Expression::Literal(Literal::U32(
                                word_offset
                                    .saturating_add(k.saturating_mul(4))
                                    .saturating_add(c),
                            )),
                            Span::UNDEFINED,
                        )),
                        (CbvIdx::Const(k), CbvIdx::Dyn(_)) => Some(new_exprs.append(
                            Expression::Literal(Literal::U32(
                                word_offset.saturating_add(k.saturating_mul(4)),
                            )),
                            Span::UNDEFINED,
                        )),
                        (CbvIdx::Dyn(_), CbvIdx::Const(c)) => {
                            let add = word_offset.saturating_add(c);
                            (add > 0).then(|| {
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(add)),
                                    Span::UNDEFINED,
                                )
                            })
                        }
                        (CbvIdx::Dyn(_), CbvIdx::Dyn(_)) => (word_offset > 0).then(|| {
                            new_exprs.append(
                                Expression::Literal(Literal::U32(word_offset)),
                                Span::UNDEFINED,
                            )
                        }),
                    };

                    let (first_idx_emit, word_idx) = match (vec_idx, comp) {
                        (CbvIdx::Const(_), CbvIdx::Const(_)) => {
                            (None, const_word_lit.expect("const word lit"))
                        }
                        (CbvIdx::Const(_), CbvIdx::Dyn(c_h)) => {
                            let c_mapped = old_to_new[c_h.index()].expect("mapped comp idx");
                            let c_u32 = new_exprs.append(
                                Expression::As {
                                    expr: c_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_lit = const_word_lit.expect("const base lit");
                            let idx_expr = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Add,
                                    left: base_lit,
                                    right: c_u32,
                                },
                                Span::UNDEFINED,
                            );
                            (Some(c_u32), idx_expr)
                        }
                        (CbvIdx::Dyn(v_h), CbvIdx::Const(_)) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_w = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            );
                            let idx_expr = if let Some(add_lit) = const_word_lit {
                                new_exprs.append(
                                    Expression::Binary {
                                        op: BinaryOperator::Add,
                                        left: base_w,
                                        right: add_lit,
                                    },
                                    Span::UNDEFINED,
                                )
                            } else {
                                base_w
                            };
                            (Some(v_u32), idx_expr)
                        }
                        (CbvIdx::Dyn(v_h), CbvIdx::Dyn(c_h)) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let c_mapped = old_to_new[c_h.index()].expect("mapped comp idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let c_u32 = new_exprs.append(
                                Expression::As {
                                    expr: c_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_w = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            );
                            let sum = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Add,
                                    left: base_w,
                                    right: c_u32,
                                },
                                Span::UNDEFINED,
                            );
                            let idx_expr = if let Some(off_lit) = const_word_lit {
                                new_exprs.append(
                                    Expression::Binary {
                                        op: BinaryOperator::Add,
                                        left: sum,
                                        right: off_lit,
                                    },
                                    Span::UNDEFINED,
                                )
                            } else {
                                sum
                            };
                            (Some(v_u32), idx_expr)
                        }
                    };
                    let (first_load_emit, val) = append_guarded_word_load(
                        &mut new_exprs,
                        sbuf_ptr,
                        buf_len,
                        max_idx,
                        zero,
                        word_idx,
                    );
                    let first_emit = first_idx_emit.unwrap_or(first_load_emit);
                    extra_emits[old_idx] = Some(Range::new_from_bounds(first_emit, val));
                    old_to_new[old_idx] = Some(val);
                    continue;
                }
                CbvChain::VecPtr { cb, vec_idx } => {
                    let (sbuf, word_offset) =
                        cb_to_sbuf[cb.index()].expect("folded CBV must have target sbuf");
                    let sbuf_ptr = sbuf_ptrs[&sbuf];
                    let (buf_len, max_idx) = hoisted_bounds[&sbuf];
                    let zero = hoisted_zero.expect("hoisted zero literal");
                    // Append all pre-emitted literals FIRST so all emitted ops stay contiguous.
                    let (const_four, lane_lits) = match vec_idx {
                        CbvIdx::Const(k) => {
                            let base = word_offset.saturating_add(k.saturating_mul(4));
                            let lits = [
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base)),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base.saturating_add(1))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base.saturating_add(2))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base.saturating_add(3))),
                                    Span::UNDEFINED,
                                ),
                            ];
                            (None, lits)
                        }
                        CbvIdx::Dyn(_) => {
                            let four = new_exprs
                                .append(Expression::Literal(Literal::U32(4)), Span::UNDEFINED);
                            let lits = [
                                if word_offset == 0 {
                                    zero
                                } else {
                                    new_exprs.append(
                                        Expression::Literal(Literal::U32(word_offset)),
                                        Span::UNDEFINED,
                                    )
                                },
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(word_offset.saturating_add(1))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(word_offset.saturating_add(2))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(word_offset.saturating_add(3))),
                                    Span::UNDEFINED,
                                ),
                            ];
                            (Some(four), lits)
                        }
                    };

                    let mut first_emit: Option<Handle<Expression>> = None;
                    let dyn_base = match vec_idx {
                        CbvIdx::Const(_) => None,
                        CbvIdx::Dyn(v_h) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            first_emit = Some(v_u32);
                            Some(new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            ))
                        }
                    };
                    let mut comps = Vec::with_capacity(4);
                    for (lane, &lit) in lane_lits.iter().enumerate() {
                        let word_idx = match dyn_base {
                            None => lit,
                            Some(bw) if lane == 0 && word_offset == 0 => bw,
                            Some(bw) => new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Add,
                                    left: bw,
                                    right: lit,
                                },
                                Span::UNDEFINED,
                            ),
                        };
                        let (first_load_emit, lane_val) = append_guarded_word_load(
                            &mut new_exprs,
                            sbuf_ptr,
                            buf_len,
                            max_idx,
                            zero,
                            word_idx,
                        );
                        first_emit.get_or_insert(first_load_emit);
                        comps.push(lane_val);
                    }
                    let composed = new_exprs.append(
                        Expression::Compose {
                            ty: vec4_u32_ty,
                            components: comps,
                        },
                        Span::UNDEFINED,
                    );
                    extra_emits[old_idx] = Some(Range::new_from_bounds(
                        first_emit.expect("folded vec4 load must emit at least one expression"),
                        composed,
                    ));
                    old_to_new[old_idx] = Some(composed);
                    continue;
                }
                _ => {}
            }
        }

        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("referenced expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_idx] = Some(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("mapped handle");
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        let flush = |run: &mut Option<(Handle<Expression>, Handle<Expression>)>,
                     out_block: &mut Block| {
            if let Some((first, last)) = run.take() {
                out_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
            }
        };
        for old_h in range {
            if let Some(sub) = extra_emits[old_h.index()].clone() {
                flush(&mut run, out_block);
                out_block.push(Statement::Emit(sub), span);
                continue;
            }
            if let Some(new_h) = old_to_new[old_h.index()] {
                if is_pre_emitted_expr(&new_exprs[new_h]) {
                    continue;
                }
                match run {
                    Some((first, last)) if last.index() + 1 == new_h.index() => {
                        run = Some((first, new_h));
                    }
                    Some(_) => {
                        flush(&mut run, out_block);
                        run = Some((new_h, new_h));
                    }
                    None => {
                        run = Some((new_h, new_h));
                    }
                }
            }
        }
        flush(&mut run, out_block);
    };

    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);
    if let Some(hoist_range) = hoist_emit_range {
        let old_body = std::mem::replace(&mut func.body, Block::new());
        let mut new_body = Block::with_capacity(old_body.len() + 1);
        new_body.push(Statement::Emit(hoist_range), Span::UNDEFINED);
        for (stmt, span) in old_body.span_into_iter() {
            new_body.push(stmt, span);
        }
        func.body = new_body;
    }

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

/// Fold `Rdna2Cbv` (`struct { data: array<vec4<u32>, N> }`) globals into an existing non-atomic
/// `array<u32>` storage buffer that shares the exact same canonical [`WgslBindingSource`]:
/// * Always folds `var<storage, read> cb: Rdna2Cbv` into `array<u32>` (`-1` storage buffer).
/// * When `uniform_buffers > limits.max_uniform_buffers`, also folds non-`RootConstants`
///   `var<uniform> cb: Rdna2Cbv` into `array<u32>` (`-1` uniform buffer, `0` storage buffers added).
///
/// Returns `(storage_folded, cbv_uniform_merged)`.
pub(super) fn fold_cbv_into_existing_storage_buffers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> (usize, usize) {
    if module.global_variables.len() < 2 || bindings.len() < 2 {
        return (0, 0);
    }
    let known_table_sgprs = KnownTableSgprs::from_bindings(bindings);
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let need_uniform_fold = counts.uniform_buffers > limits.max_uniform_buffers
        || counts.storage_buffers > limits.max_storage_buffers;

    let num_globals = module.global_variables.len();
    let mut candidate_targets: Vec<Option<(Handle<GlobalVariable>, usize, usize, bool)>> =
        vec![None; num_globals];
    let mut any_candidate = false;
    {
        let slot_index = SlotIndex::new(bindings);
        // Collect lowest-slot non-atomic dynamic `array<u32>` storage buffer per canonical source.
        let mut sbuf_by_src: BTreeMap<
            WgslBindingSource,
            ((u32, u32), Handle<GlobalVariable>, usize),
        > = BTreeMap::new();
        for (h, var) in module.global_variables.iter() {
            if !matches!(var.space, AddressSpace::Storage { .. }) {
                continue;
            }
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP || !is_runtime_u32_storage_array(module, var.ty) {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            let Some(raw_src) = bindings[b_idx].source else {
                continue;
            };
            let canon = dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
            let slot = (rb.group, rb.binding);
            sbuf_by_src
                .entry(canon)
                .and_modify(|cur| {
                    if slot < cur.0 {
                        *cur = (slot, h, b_idx);
                    }
                })
                .or_insert((slot, h, b_idx));
        }
        if sbuf_by_src.is_empty() {
            return (0, 0);
        }

        for (h, var) in module.global_variables.iter() {
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP
                || is_rdna2_cbv_vec4_u32_struct(module, var.ty).is_none()
            {
                continue;
            }
            let is_uniform = match var.space {
                AddressSpace::Uniform if need_uniform_fold => true,
                AddressSpace::Storage { access } if !access.contains(StorageAccess::STORE) => false,
                _ => continue,
            };
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            let Some(raw_src) = bindings[b_idx].source else {
                continue;
            };
            if is_uniform && matches!(raw_src, WgslBindingSource::RootConstants { .. }) {
                continue;
            }
            let canon = dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
            if let Some(&(_, target_sbuf, target_bidx)) = sbuf_by_src.get(&canon)
                && target_sbuf != h
            {
                candidate_targets[h.index()] = Some((target_sbuf, target_bidx, b_idx, is_uniform));
                any_candidate = true;
            }
        }
    }
    if !any_candidate {
        return (0, 0);
    }

    let candidate_bits: Vec<bool> = candidate_targets.iter().map(Option::is_some).collect();
    let mut disqualified = vec![false; num_globals];
    for ep in &module.entry_points {
        let _ = classify_cbv_chains_in_function(&ep.function, &candidate_bits, &mut disqualified);
    }
    for (_, func) in module.functions.iter() {
        let _ = classify_cbv_chains_in_function(func, &candidate_bits, &mut disqualified);
    }

    let mut cb_to_sbuf: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut storage_folded = 0usize;
    let mut uniform_merged = 0usize;

    for (idx, target) in candidate_targets.into_iter().enumerate() {
        let Some((sbuf_h, target_bidx, src_bidx, is_uniform)) = target else {
            continue;
        };
        if disqualified[idx] {
            continue;
        }
        if actions.is_empty() {
            actions.resize(num_globals, GlobalAction::Keep);
        }
        let src = bindings[src_bidx].source;
        merge_lane_max_count(&mut bindings[target_bidx].source, src);
        cb_to_sbuf[idx] = Some((sbuf_h, 0));
        actions[idx] = GlobalAction::Prune;
        if is_uniform {
            uniform_merged += 1;
        } else {
            storage_folded += 1;
        }
    }

    if storage_folded == 0 && uniform_merged == 0 {
        return (0, 0);
    }

    let vec4_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );

    for ep in &mut module.entry_points {
        rewrite_folded_cbvs_in_function(&mut ep.function, &cb_to_sbuf, vec4_u32_ty);
    }
    for (_, func) in module.functions.iter_mut() {
        rewrite_folded_cbvs_in_function(func, &cb_to_sbuf, vec4_u32_ty);
    }

    rebuild_globals_with_remap(module, &actions);
    sync_bindings_with_module(module, bindings);

    (storage_folded, uniform_merged)
}

/// Fold `Rdna2Cbv` bindings across `AddressSpace::Uniform` and `AddressSpace::Storage(LOAD)` when
/// both share the exact same canonical alias source:
/// * When `uniform_buffers > limits.max_uniform_buffers`, folds non-`RootConstants`
///   `var<uniform> Rdna2Cbv` into an existing `var<storage, read> Rdna2Cbv` (`-1` UB, `0` SB).
/// * When `storage_buffers > limits.max_storage_buffers`, folds `var<storage, read> Rdna2Cbv`
///   (`vec4_count <= 4096`) into an existing `var<uniform> Rdna2Cbv` (`-1` SB, `0` UB).
///
/// Returns `(storage_folded, uniform_merged)`.
pub(super) fn fold_same_source_cbv_across_address_spaces(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> (usize, usize) {
    if module.global_variables.len() < 2 || bindings.len() < 2 {
        return (0, 0);
    }
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let over_ub = counts.uniform_buffers > limits.max_uniform_buffers;
    let over_sb = counts.storage_buffers > limits.max_storage_buffers;
    if !over_ub && !over_sb {
        return (0, 0);
    }
    if module_has_local_pointer_in_space(module, |s| {
        s == AddressSpace::Uniform || matches!(s, AddressSpace::Storage { .. })
    }) {
        return (0, 0);
    }

    let known_table_sgprs = KnownTableSgprs::from_bindings(bindings);
    let call_args = collect_call_arg_globals(module);
    let slot_index = SlotIndex::new(bindings);

    let mut uniform_by_src: BTreeMap<
        WgslBindingSource,
        ((u32, u32), Handle<GlobalVariable>, usize, u32, Handle<Type>),
    > = BTreeMap::new();
    let mut storage_by_src: BTreeMap<
        WgslBindingSource,
        ((u32, u32), Handle<GlobalVariable>, usize, u32, Handle<Type>),
    > = BTreeMap::new();

    for (h, var) in module.global_variables.iter() {
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP || call_args[h.index()] {
            continue;
        }
        let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) else {
            continue;
        };
        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
            continue;
        };
        let Some(raw_src) = bindings[b_idx].source else {
            continue;
        };
        let canon = dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
        let slot = (rb.group, rb.binding);
        match var.space {
            AddressSpace::Uniform if bindings[b_idx].kind == "uniform" => {
                uniform_by_src
                    .entry(canon)
                    .and_modify(|cur| {
                        if slot < cur.0 {
                            *cur = (slot, h, b_idx, cnt, var.ty);
                        }
                    })
                    .or_insert((slot, h, b_idx, cnt, var.ty));
            }
            AddressSpace::Storage { access }
                if access == StorageAccess::LOAD && bindings[b_idx].kind == "read-only-storage" =>
            {
                storage_by_src
                    .entry(canon)
                    .and_modify(|cur| {
                        if slot < cur.0 {
                            *cur = (slot, h, b_idx, cnt, var.ty);
                        }
                    })
                    .or_insert((slot, h, b_idx, cnt, var.ty));
            }
            _ => {}
        }
    }

    if uniform_by_src.is_empty() || storage_by_src.is_empty() {
        return (0, 0);
    }

    let num_globals = module.global_variables.len();
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut storage_folded = 0usize;
    let mut uniform_merged = 0usize;
    let mut rem_ub = counts.uniform_buffers;
    let mut rem_sb = counts.storage_buffers;

    for (src, &(_, u_h, u_bidx, u_cnt, u_ty)) in &uniform_by_src {
        let Some(&(_, s_h, s_bidx, s_cnt, s_ty)) = storage_by_src.get(src) else {
            continue;
        };
        if u_h == s_h {
            continue;
        }
        // Prefer reducing whichever resource class is over limit.
        if rem_ub > limits.max_uniform_buffers
            && !matches!(bindings[u_bidx].source, Some(WgslBindingSource::RootConstants { .. }))
        {
            if actions.is_empty() {
                actions.resize(num_globals, GlobalAction::Keep);
            }
            if u_cnt > s_cnt {
                module.global_variables[s_h].ty = u_ty;
            }
            let u_src = bindings[u_bidx].source;
            merge_lane_max_count(&mut bindings[s_bidx].source, u_src);
            actions[u_h.index()] = GlobalAction::Redirect(s_h);
            uniform_merged += 1;
            rem_ub -= 1;
        } else if rem_sb > limits.max_storage_buffers && s_cnt > 0 && s_cnt <= 4096 {
            if actions.is_empty() {
                actions.resize(num_globals, GlobalAction::Keep);
            }
            if s_cnt > u_cnt {
                module.global_variables[u_h].ty = s_ty;
                bindings[u_bidx].min_binding_size_bytes = Some(s_cnt * 16);
                bindings[u_bidx].highest_vec4_offset = Some(s_cnt - 1);
            }
            let s_src = bindings[s_bidx].source;
            merge_lane_max_count(&mut bindings[u_bidx].source, s_src);
            actions[s_h.index()] = GlobalAction::Redirect(u_h);
            storage_folded += 1;
            rem_sb -= 1;
        }
    }

    if storage_folded > 0 || uniform_merged > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }

    (storage_folded, uniform_merged)
}

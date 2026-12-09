//! Word phase of raw root SRV views in mesh stages (ROADMAP N2, #3380).
//!
//! A mesh stage reads its raw root SRVs (vertex pools of the streamed geometry arena) at the root
//! VA plus a per-draw offset of up to tens of MiB. Most of those VAs are only 16-byte aligned, but
//! WebGPU binds storage buffers at 256-byte aligned offsets only, so the runtime had to copy a
//! small window starting at each distinct VA. This pass lets the runtime bind the 256-byte aligned
//! address below the VA instead (and share one wide window between many VAs):
//!
//! * The runtime binds the view so that its byte size is `phase (mod 256)`, where `phase` is the
//!   VA's offset from the bound address (a multiple of 4). The low 6 bits of `arrayLength` are
//!   then the phase in words.
//! * Every read of such a binding here skips those words: an index `i` becomes
//!   `i + (arrayLength(&buf) & 63u)`, and `arrayLength(&buf)` becomes
//!   `arrayLength(&buf) - (arrayLength(&buf) & 63u)`. Bounds checks written against the length
//!   stay exact, and a view bound with a multiple of 256 bytes reads as before.
//!
//! Runs after binding compaction, so only root SRVs that still own their binding are rewritten
//! (a packed one goes through `pg6_ro_pack`). It covers every read-only `array<u32>` storage
//! binding sourced from a raw root descriptor, or none: the stage reflection says so with
//! `mesh_output.root_len_phase`, and the runtime applies the size rule to all of them.

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, Module, Range, Span, Statement,
};

use super::{
    is_pre_emitted_expr, is_runtime_u32_storage_array, remap_block_with_emit, remap_expr_handles,
    visit_expr_children_bp,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

/// Mask of the phase words carried in the low bits of a phase-encoded view's `arrayLength`.
pub const ROOT_PHASE_WORD_MASK: u32 = 63;

/// Rewrites every read of the module's raw root SRV storage bindings to skip the view's word phase
/// (module docs). Returns `true` when at least one binding was rewritten; `false` leaves the module
/// untouched (none present, or one is used in a way the rewrite does not cover).
pub fn decode_root_view_phase(module: &mut Module, bindings: &[WgslBindingInfo]) -> bool {
    let mut flagged = vec![false; module.global_variables.len()];
    for (h, var) in module.global_variables.iter() {
        let Some(rb) = var.binding.as_ref() else {
            continue;
        };
        flagged[h.index()] = is_runtime_u32_storage_array(module, var.ty)
            && bindings.iter().any(|b| {
                b.group == rb.group
                    && b.binding == rb.binding
                    && b.kind == "read-only-storage"
                    && matches!(
                        b.source,
                        Some(WgslBindingSource::RootDescriptor {
                            table_byte_offset: None,
                            ..
                        })
                    )
            });
    }
    if !flagged.iter().any(|&f| f) {
        return false;
    }
    let all_functions = module
        .functions
        .iter()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter().map(|ep| &ep.function));
    for func in all_functions {
        if !uses_are_covered(func, &flagged) {
            return false;
        }
    }
    for (_, func) in module.functions.iter_mut() {
        rewrite_function(func, &flagged);
    }
    for ep in &mut module.entry_points {
        rewrite_function(&mut ep.function, &flagged);
    }
    true
}

fn flagged_global(func: &Function, flagged: &[bool], h: Handle<Expression>) -> bool {
    matches!(func.expressions[h], Expression::GlobalVariable(g) if flagged[g.index()])
}

/// The rewrite handles a flagged global only as the base of `Access` / `AccessIndex` and as the
/// argument of `ArrayLength`.
fn uses_are_covered(func: &Function, flagged: &[bool]) -> bool {
    for (_, expr) in func.expressions.iter() {
        let mut ok = true;
        match *expr {
            Expression::Access { index, .. } => ok = !flagged_global(func, flagged, index),
            Expression::AccessIndex { .. } | Expression::ArrayLength(_) => {}
            _ => visit_expr_children_bp(expr, |c| ok &= !flagged_global(func, flagged, c)),
        }
        if !ok {
            return false;
        }
    }
    fn calls_ok(block: &Block, func: &Function, flagged: &[bool]) -> bool {
        block.iter().all(|stmt| match stmt {
            Statement::Call { arguments, .. } => {
                !arguments.iter().any(|&a| flagged_global(func, flagged, a))
            }
            Statement::Block(b) => calls_ok(b, func, flagged),
            Statement::If { accept, reject, .. } => {
                calls_ok(accept, func, flagged) && calls_ok(reject, func, flagged)
            }
            Statement::Switch { cases, .. } => {
                cases.iter().all(|c| calls_ok(&c.body, func, flagged))
            }
            Statement::Loop {
                body, continuing, ..
            } => calls_ok(body, func, flagged) && calls_ok(continuing, func, flagged),
            _ => true,
        })
    }
    calls_ok(&func.body, func, flagged)
}

fn rewrite_function(func: &mut Function, flagged: &[bool]) {
    let old_len = func.expressions.len();
    if !func
        .expressions
        .iter()
        .any(|(_, e)| matches!(e, Expression::GlobalVariable(g) if flagged[g.index()]))
    {
        return;
    }
    let mut new_exprs = naga::Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    // First new handle of an expression expanded into several (the phase computation before it).
    let mut first_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    for (old_h, expr) in func.expressions.iter() {
        let span = func.expressions.get_span(old_h);
        let map = |h: Handle<Expression>| old_to_new[h.index()].expect("mapped handle");
        let base = match *expr {
            Expression::Access { base, .. }
            | Expression::AccessIndex { base, .. }
            | Expression::ArrayLength(base) => Some(base),
            _ => None,
        };
        if let Some(base) = base
            && flagged_global(func, flagged, base)
        {
            let ptr = map(base);
            let mask = new_exprs.append(
                Expression::Literal(Literal::U32(ROOT_PHASE_WORD_MASK)),
                Span::UNDEFINED,
            );
            let const_index = match *expr {
                Expression::AccessIndex { index, .. } => Some(
                    new_exprs.append(Expression::Literal(Literal::U32(index)), Span::UNDEFINED),
                ),
                _ => None,
            };
            let len = new_exprs.append(Expression::ArrayLength(ptr), span);
            let phase = new_exprs.append(
                Expression::Binary {
                    op: BinaryOperator::And,
                    left: len,
                    right: mask,
                },
                span,
            );
            let result = match *expr {
                Expression::ArrayLength(_) => Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: len,
                    right: phase,
                },
                _ => {
                    let index = match *expr {
                        Expression::Access { index, .. } => map(index),
                        _ => const_index.expect("AccessIndex literal"),
                    };
                    let shifted = new_exprs.append(
                        Expression::Binary {
                            op: BinaryOperator::Add,
                            left: index,
                            right: phase,
                        },
                        span,
                    );
                    Expression::Access {
                        base: ptr,
                        index: shifted,
                    }
                }
            };
            old_to_new[old_h.index()] = Some(new_exprs.append(result, span));
            first_new[old_h.index()] = Some(len);
            continue;
        }
        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |c| map(c));
        old_to_new[old_h.index()] = Some(new_exprs.append(cloned, span));
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("mapped handle");
    let emit_fn = |range: Range<Expression>, out: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        for old_h in range {
            let last = map_h(old_h);
            let first = first_new[old_h.index()].unwrap_or(last);
            for h in Range::new_from_bounds(first, last) {
                if is_pre_emitted_expr(&new_exprs[h]) {
                    continue;
                }
                run = match run {
                    Some((a, b)) if b.index() + 1 == h.index() => Some((a, h)),
                    Some((a, b)) => {
                        out.push(Statement::Emit(Range::new_from_bounds(a, b)), span);
                        Some((h, h))
                    }
                    None => Some((h, h)),
                };
            }
        }
        if let Some((a, b)) = run {
            out.push(Statement::Emit(Range::new_from_bounds(a, b)), span);
        }
    };
    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(init) = lv.init.as_mut() {
            *init = map_h(*init);
        }
    }
    let named = std::mem::take(&mut func.named_expressions);
    func.named_expressions = named
        .into_iter()
        .map(|(h, name)| (map_h(h), name))
        .collect();
    func.expressions = new_exprs;
}

#[cfg(test)]
mod tests {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;

    fn root_srv(binding: u32, user_sgpr: u32, table_byte_offset: Option<u32>) -> WgslBindingInfo {
        WgslBindingInfo {
            group: 0,
            binding,
            kind: "read-only-storage",
            name: format!("root{binding}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            }),
            unresolved_reason: None,
            sample_type: None,
        }
    }

    fn emit(module: &Module) -> String {
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(module)
            .unwrap_or_else(|e| panic!("validate failed:\n{}", e.emit_to_string("")));
        naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("WGSL emit")
    }

    const SRC: &str = "
@group(0) @binding(0) var<storage, read> root0: array<u32>;
@group(0) @binding(1) var<storage, read> tbl1: array<u32>;
@group(0) @binding(2) var<storage, read_write> out2: array<u32>;
fn head() -> u32 { return root0[3]; }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = arrayLength(&root0);
    let i = min(id.x * 3u, max(n, 1u) - 1u);
    out2[id.x] = select(0u, root0[i], id.x * 3u < n) + tbl1[id.x] + head();
}
";

    #[test]
    fn root_srv_reads_skip_the_length_phase_and_other_buffers_stay() {
        let mut module = naga::front::wgsl::parse_str(SRC).expect("parse");
        let mut table = root_srv(1, 4, Some(16));
        table.source = Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 16,
        });
        assert!(decode_root_view_phase(&mut module, &[root_srv(0, 2, None), table]));
        let wgsl = emit(&module);
        // Every root0 access and length goes through the phase; tbl1 and out2 are untouched.
        assert_eq!(wgsl.matches("arrayLength((&root0_))").count(), 3, "{wgsl}");
        assert_eq!(wgsl.matches("& 63u)").count(), 3, "{wgsl}");
        assert!(wgsl.contains("(3u + "), "{wgsl}");
        assert!(!wgsl.contains("arrayLength((&tbl1_))"), "{wgsl}");
        assert!(wgsl.contains("tbl1_[id.x]"), "{wgsl}");
        let reparsed = naga::front::wgsl::parse_str(&wgsl).expect("reparse");
        emit(&reparsed);
    }

    #[test]
    fn no_root_srv_or_a_table_backed_root_leaves_the_module_alone() {
        let mut module = naga::front::wgsl::parse_str(SRC).expect("parse");
        let before = emit(&module);
        assert!(!decode_root_view_phase(&mut module, &[root_srv(0, 2, Some(32))]));
        assert!(!decode_root_view_phase(&mut module, &[]));
        assert_eq!(emit(&module), before);
    }

    #[test]
    fn a_root_srv_passed_to_a_call_disables_the_rewrite() {
        // A pointer argument is not something the rewrite covers: the whole stage keeps plain reads.
        let src = "
enable unrestricted_pointer_parameters;
@group(0) @binding(0) var<storage, read> root0: array<u32>;
fn rd(p: ptr<storage, array<u32>, read>) -> u32 { return (*p)[0]; }
@compute @workgroup_size(1) fn main() { _ = rd(&root0); }
";
        let Ok(mut module) = naga::front::wgsl::parse_str(src) else {
            return; // naga without pointer parameters to storage: nothing to check
        };
        assert!(!decode_root_view_phase(&mut module, &[root_srv(0, 2, None)]));
    }
}

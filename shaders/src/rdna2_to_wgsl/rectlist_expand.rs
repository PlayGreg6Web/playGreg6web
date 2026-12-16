//! Procedural 6-vertex `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` vertex-shader expansion (`#663`).
//!
//! Xbox Series / AMD RDNA2 `DI_PT_RECTLIST` renders each screen-space rectangle from 3 input
//! vertices `(V0, V1, V2)` and hardware-synthesizes the implied 4th corner `V3` to cover the full
//! quad. WebGPU has no `rect-list` topology, so procedural vertex shaders (those driven purely by
//! `@builtin(vertex_index)` with no per-vertex `@location` buffer attributes) are wrapped at the
//! Naga IR level:
//!
//! * Original VS body -> internal helper `fn pg6_rectlist_vertex(vid: u32, ...) -> VsOut`.
//! * New `@vertex fn <entry_point>(@builtin(vertex_index) pg6_rect_vid: u32, ...) -> VsOut`:
//!   * `rect_base = (pg6_rect_vid / 6u) * 3u`, `corner = pg6_rect_vid % 6u`.
//!   * Triangle 1 (`corner = 0, 1, 2`): returns `pg6_rectlist_vertex(rect_base + corner, ...)`.
//!   * Triangle 2 (`corner = 3, 4, 5`): evaluates `(V0, V1, V2)`, identifies the right-angle
//!     corner `Vc` unambiguously across all 3 vertex orderings via minimum `|dot|` of incident
//!     2D NDC edges, selects diagonal corners `(Va, Vb)` preserving exact Triangle-1 winding, and
//!     emits `(V3, Va, Vb)` where:
//!     * Floating-point varyings (`@builtin(position)` and non-flat `f32`/`vec*<f32>`) compute
//!       `Va.field + Vb.field - Vc.field`.
//!     * `@interpolate(flat)` and integer outputs (`u32`, `i32`, `vec*<u32>`, `vec*<i32>`)
//!       preserve `V0.field` (provoking vertex, identical across both triangles since Triangle 1
//!       starts at `V0` and Triangle 2 starts at `V3`).

use naga::{
    BinaryOperator, Binding, Block, BuiltIn, Expression, Function, Handle, Interpolation, Literal,
    LocalVariable, MathFunction, Module, Range, Scalar, ScalarKind, Span, Statement, StructMember,
    SwizzleComponent, TypeInner, VectorSize,
};

/// Output shape of an eligible procedural vertex shader.
enum VsReturnShape {
    /// Standard `struct VsOut { @builtin(position) pos: vec4<f32>, ... }`.
    Struct {
        ty: Handle<naga::Type>,
        pos_member_idx: u32,
        /// Per-member flag: `true` for affine `va + vb - vc`, `false` for provoking-vertex `v0`.
        member_affine: Vec<bool>,
    },
    /// Bare `@vertex fn vs_main(...) -> @builtin(position) vec4<f32>`.
    BarePosition { ty: Handle<naga::Type> },
}

/// Returns `true` iff a `VsOut` struct member should be synthesized via affine corner completion
/// (`va.field + vb.field - vc.field`); returns `false` when it must preserve the provoking vertex
/// `v0.field` (`@interpolate(flat)` or integer/non-float outputs).
fn member_uses_affine_interp(module: &Module, member: &StructMember) -> bool {
    if matches!(
        member.binding,
        Some(Binding::BuiltIn(BuiltIn::Position { .. }))
    ) {
        return true;
    }
    if matches!(
        member.binding,
        Some(Binding::Location {
            interpolation: Some(Interpolation::Flat),
            ..
        })
    ) {
        return false;
    }
    match module.types[member.ty].inner {
        TypeInner::Scalar(s) => s.kind == ScalarKind::Float,
        TypeInner::Vector { scalar, .. } => scalar.kind == ScalarKind::Float,
        _ => false,
    }
}

/// Pick a helper function name (`pg6_rectlist_vertex`, or with numeric suffix if taken).
fn choose_helper_name(module: &Module) -> String {
    let base = "pg6_rectlist_vertex";
    let name_exists = |candidate: &str| -> bool {
        module
            .functions
            .iter()
            .any(|(_, f)| f.name.as_deref() == Some(candidate))
            || module
                .entry_points
                .iter()
                .any(|ep| ep.name == candidate || ep.function.name.as_deref() == Some(candidate))
    };
    if !name_exists(base) {
        return base.to_string();
    }
    for suffix in 1u32.. {
        let candidate = format!("{base}_{suffix}");
        if !name_exists(&candidate) {
            return candidate;
        }
    }
    unreachable!("exhausted u32 helper suffixes")
}

/// Small Naga IR builder for the generated `@vertex` rect-list expansion wrapper.
struct WrapperBuilder<'a> {
    func: &'a mut Function,
}

impl<'a> WrapperBuilder<'a> {
    fn raw(&mut self, expr: Expression) -> Handle<Expression> {
        self.func.expressions.append(expr, Span::UNDEFINED)
    }

    fn emit(&mut self, block: &mut Block, expr: Expression) -> Handle<Expression> {
        let h = self.func.expressions.append(expr, Span::UNDEFINED);
        block.push(
            Statement::Emit(Range::new_from_bounds(h, h)),
            Span::UNDEFINED,
        );
        h
    }

    fn emit_named(
        &mut self,
        block: &mut Block,
        name: &str,
        expr: Expression,
    ) -> Handle<Expression> {
        let h = self.emit(block, expr);
        self.func.named_expressions.insert(h, name.to_string());
        h
    }

    fn lit_u32(&mut self, v: u32) -> Handle<Expression> {
        self.raw(Expression::Literal(Literal::U32(v)))
    }

    fn lit_f32(&mut self, v: f32) -> Handle<Expression> {
        self.raw(Expression::Literal(Literal::F32(v)))
    }

    fn bin(
        &mut self,
        block: &mut Block,
        op: BinaryOperator,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emit(block, Expression::Binary { op, left, right })
    }

    fn call_helper(
        &mut self,
        block: &mut Block,
        callee: Handle<Function>,
        vid_arg_idx: usize,
        vid_expr: Handle<Expression>,
        total_args: usize,
    ) -> Handle<Expression> {
        let mut args = Vec::with_capacity(total_args);
        for i in 0..total_args {
            if i == vid_arg_idx {
                args.push(vid_expr);
            } else {
                args.push(self.raw(Expression::FunctionArgument(i as u32)));
            }
        }
        let result = self.raw(Expression::CallResult(callee));
        block.push(
            Statement::Call {
                function: callee,
                arguments: args,
                result: Some(result),
            },
            Span::UNDEFINED,
        );
        result
    }

    /// Compute 2D NDC position `pos.xy * (1.0 / select(1.0, pos.w, pos.w != 0.0))` without any
    /// risk of division-by-zero or NaN propagation in unselected `select` operands.
    fn extract_ndc_xy(
        &mut self,
        block: &mut Block,
        vert: Handle<Expression>,
        pos_member_idx: Option<u32>,
    ) -> Handle<Expression> {
        let pos = match pos_member_idx {
            Some(idx) => self.emit(
                block,
                Expression::AccessIndex {
                    base: vert,
                    index: idx,
                },
            ),
            None => vert,
        };
        let xy = self.emit(
            block,
            Expression::Swizzle {
                size: VectorSize::Bi,
                vector: pos,
                pattern: [
                    SwizzleComponent::X,
                    SwizzleComponent::Y,
                    SwizzleComponent::X,
                    SwizzleComponent::X,
                ],
            },
        );
        let w = self.emit(
            block,
            Expression::AccessIndex {
                base: pos,
                index: 3,
            },
        );
        let zero = self.lit_f32(0.0);
        let one = self.lit_f32(1.0);
        let w_nonzero = self.bin(block, BinaryOperator::NotEqual, w, zero);
        let safe_w = self.emit(
            block,
            Expression::Select {
                condition: w_nonzero,
                accept: w,
                reject: one,
            },
        );
        let inv_w = self.bin(block, BinaryOperator::Divide, one, safe_w);
        self.bin(block, BinaryOperator::Multiply, xy, inv_w)
    }

    fn abs_dot(
        &mut self,
        block: &mut Block,
        a: Handle<Expression>,
        b: Handle<Expression>,
    ) -> Handle<Expression> {
        let dot = self.emit(
            block,
            Expression::Math {
                fun: MathFunction::Dot,
                arg: a,
                arg1: Some(b),
                arg2: None,
                arg3: None,
            },
        );
        self.emit(
            block,
            Expression::Math {
                fun: MathFunction::Abs,
                arg: dot,
                arg1: None,
                arg2: None,
                arg3: None,
            },
        )
    }

    fn store_tri(
        &mut self,
        block: &mut Block,
        va_ptr: Handle<Expression>,
        vb_ptr: Handle<Expression>,
        vc_ptr: Handle<Expression>,
        va_val: Handle<Expression>,
        vb_val: Handle<Expression>,
        vc_val: Handle<Expression>,
    ) {
        block.push(
            Statement::Store {
                pointer: va_ptr,
                value: va_val,
            },
            Span::UNDEFINED,
        );
        block.push(
            Statement::Store {
                pointer: vb_ptr,
                value: vb_val,
            },
            Span::UNDEFINED,
        );
        block.push(
            Statement::Store {
                pointer: vc_ptr,
                value: vc_val,
            },
            Span::UNDEFINED,
        );
    }
}

/// Expand a procedural `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` vertex entry point in `module` from 3
/// vertices per rectangle into 6 vertices (2 triangles) per rectangle.
///
/// Returns `true` when expansion was applied, or `false` (leaving `module` untouched) when the
/// entry point is not a procedural `@builtin(vertex_index)` vertex shader (for example, if it
/// consumes per-vertex `@location` buffer attributes, is not a vertex stage, or lacks a `vec4<f32>`
/// `@builtin(position)` output).
pub fn expand_rectlist_vertex_shader(module: &mut Module, entry_point: &str) -> bool {
    let Some(ep_idx) = module
        .entry_points
        .iter()
        .position(|ep| ep.stage == naga::ShaderStage::Vertex && ep.name == entry_point)
    else {
        return false;
    };

    // Verify all inputs are built-ins only (no per-vertex `@location` attributes) and locate
    // `@builtin(vertex_index): u32`.
    let (vid_arg_idx, total_args) = {
        let ep_fn = &module.entry_points[ep_idx].function;
        let mut found_vid: Option<usize> = None;
        for (idx, arg) in ep_fn.arguments.iter().enumerate() {
            match arg.binding {
                Some(Binding::BuiltIn(BuiltIn::VertexIndex)) => {
                    if module.types[arg.ty].inner != TypeInner::Scalar(Scalar::U32) {
                        return false;
                    }
                    if found_vid.is_some() {
                        return false;
                    }
                    found_vid = Some(idx);
                }
                Some(Binding::BuiltIn(_)) => {}
                // Reject any `@location(...)` or struct input (e.g. `VsIn` with vertex attributes).
                Some(Binding::Location { .. }) | None => return false,
            }
        }
        let Some(vid_idx) = found_vid else {
            return false;
        };
        (vid_idx, ep_fn.arguments.len())
    };

    // Inspect the vertex shader return type (`struct VsOut` or bare `@builtin(position) vec4<f32>`).
    let return_shape = {
        let Some(res) = module.entry_points[ep_idx].function.result.as_ref() else {
            return false;
        };
        let is_vec4_f32 = |ty: Handle<naga::Type>| {
            module.types[ty].inner
                == TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::F32,
                }
        };
        if matches!(
            res.binding,
            Some(Binding::BuiltIn(BuiltIn::Position { .. }))
        ) {
            if !is_vec4_f32(res.ty) {
                return false;
            }
            VsReturnShape::BarePosition { ty: res.ty }
        } else if res.binding.is_none() {
            let TypeInner::Struct { ref members, .. } = module.types[res.ty].inner else {
                return false;
            };
            let Some(pos_idx) = members.iter().position(|m| {
                matches!(m.binding, Some(Binding::BuiltIn(BuiltIn::Position { .. })))
                    && is_vec4_f32(m.ty)
            }) else {
                return false;
            };
            let member_affine = members
                .iter()
                .map(|m| member_uses_affine_interp(module, m))
                .collect();
            VsReturnShape::Struct {
                ty: res.ty,
                pos_member_idx: pos_idx as u32,
                member_affine,
            }
        } else {
            return false;
        }
    };

    let out_ty = match &return_shape {
        VsReturnShape::Struct { ty, .. } | VsReturnShape::BarePosition { ty } => *ty,
    };
    let pos_member_idx = match &return_shape {
        VsReturnShape::Struct { pos_member_idx, .. } => Some(*pos_member_idx),
        VsReturnShape::BarePosition { .. } => None,
    };

    let helper_name = choose_helper_name(module);

    // Move the original entry-point function into `module.functions` as `pg6_rectlist_vertex(...)`,
    // stripping stage-IO bindings from its parameters and bare return value.
    let mut orig_fn = std::mem::take(&mut module.entry_points[ep_idx].function);
    let mut wrapper_args = orig_fn.arguments.clone();
    wrapper_args[vid_arg_idx].name = Some("pg6_rect_vid".to_string());
    let wrapper_result = orig_fn.result.clone();

    orig_fn.name = Some(helper_name);
    for arg in &mut orig_fn.arguments {
        arg.binding = None;
    }
    if let Some(res) = orig_fn.result.as_mut() {
        res.binding = None;
    }
    let helper_handle = module.functions.append(orig_fn, Span::UNDEFINED);

    // Construct the new 6-vertex expansion wrapper entry point.
    let mut wrapper = Function {
        name: Some(entry_point.to_string()),
        arguments: wrapper_args,
        result: wrapper_result,
        ..Function::default()
    };

    let va_local = wrapper.local_variables.append(
        LocalVariable {
            name: Some("pg6_va".to_string()),
            ty: out_ty,
            init: None,
        },
        Span::UNDEFINED,
    );
    let vb_local = wrapper.local_variables.append(
        LocalVariable {
            name: Some("pg6_vb".to_string()),
            ty: out_ty,
            init: None,
        },
        Span::UNDEFINED,
    );
    let vc_local = wrapper.local_variables.append(
        LocalVariable {
            name: Some("pg6_vc".to_string()),
            ty: out_ty,
            init: None,
        },
        Span::UNDEFINED,
    );

    let mut body = Block::new();
    {
        let mut b = WrapperBuilder { func: &mut wrapper };

        let pg6_vid = b.raw(Expression::FunctionArgument(vid_arg_idx as u32));
        let u32_1 = b.lit_u32(1);
        let u32_2 = b.lit_u32(2);
        let u32_3 = b.lit_u32(3);
        let u32_4 = b.lit_u32(4);
        let u32_5 = b.lit_u32(5);
        let u32_6 = b.lit_u32(6);

        // let rect_base: u32 = (pg6_rect_vid / 6u) * 3u;
        // let corner: u32 = pg6_rect_vid % 6u;
        let rect_idx = b.bin(&mut body, BinaryOperator::Divide, pg6_vid, u32_6);
        let rect_base = b.emit_named(
            &mut body,
            "rect_base",
            Expression::Binary {
                op: BinaryOperator::Multiply,
                left: rect_idx,
                right: u32_3,
            },
        );
        let corner = b.emit_named(
            &mut body,
            "corner",
            Expression::Binary {
                op: BinaryOperator::Modulo,
                left: pg6_vid,
                right: u32_6,
            },
        );

        // Triangle 1 (corner 0, 1, 2): single invocation of `pg6_rectlist_vertex(rect_base + corner, ...)`.
        let is_tri1 = b.bin(&mut body, BinaryOperator::Less, corner, u32_3);
        let mut tri1_block = Block::new();
        let tri1_vid = b.bin(&mut tri1_block, BinaryOperator::Add, rect_base, corner);
        let tri1_out = b.call_helper(
            &mut tri1_block,
            helper_handle,
            vid_arg_idx,
            tri1_vid,
            total_args,
        );
        tri1_block.push(
            Statement::Return {
                value: Some(tri1_out),
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::If {
                condition: is_tri1,
                accept: tri1_block,
                reject: Block::new(),
            },
            Span::UNDEFINED,
        );

        // Triangle 2 (corner 3, 4, 5): evaluate V0, V1, V2 and detect the right-angle corner Vc.
        let v0 = b.call_helper(&mut body, helper_handle, vid_arg_idx, rect_base, total_args);
        let vid1 = b.bin(&mut body, BinaryOperator::Add, rect_base, u32_1);
        let v1 = b.call_helper(&mut body, helper_handle, vid_arg_idx, vid1, total_args);
        let vid2 = b.bin(&mut body, BinaryOperator::Add, rect_base, u32_2);
        let v2 = b.call_helper(&mut body, helper_handle, vid_arg_idx, vid2, total_args);

        let p0 = b.extract_ndc_xy(&mut body, v0, pos_member_idx);
        let p1 = b.extract_ndc_xy(&mut body, v1, pos_member_idx);
        let p2 = b.extract_ndc_xy(&mut body, v2, pos_member_idx);

        let e01 = b.bin(&mut body, BinaryOperator::Subtract, p1, p0);
        let e02 = b.bin(&mut body, BinaryOperator::Subtract, p2, p0);
        let e12 = b.bin(&mut body, BinaryOperator::Subtract, p2, p1);

        let d0 = b.abs_dot(&mut body, e01, e02);
        let d1 = b.abs_dot(&mut body, e01, e12);
        let d2 = b.abs_dot(&mut body, e02, e12);

        let va_ptr = b.raw(Expression::LocalVariable(va_local));
        let vb_ptr = b.raw(Expression::LocalVariable(vb_local));
        let vc_ptr = b.raw(Expression::LocalVariable(vc_local));

        // Select (va, vb, vc) so Triangle 2 = (V3, va, vb) with V3 = va + vb - vc has the exact
        // same signed area / winding as Triangle 1 = (V0, V1, V2) and shares the diagonal in
        // opposite direction:
        //   * Right angle at V0 (d0 <= d1 && d0 <= d2): va = V2, vb = V1, vc = V0 -> (V3, V2, V1)
        //   * Right angle at V1 (d1 <= d2):             va = V0, vb = V2, vc = V1 -> (V3, V0, V2)
        //   * Right angle at V2 (otherwise):            va = V1, vb = V0, vc = V2 -> (V3, V1, V0)
        let d0_le_d1 = b.bin(&mut body, BinaryOperator::LessEqual, d0, d1);
        let d0_le_d2 = b.bin(&mut body, BinaryOperator::LessEqual, d0, d2);
        let is_ra0 = b.bin(&mut body, BinaryOperator::LogicalAnd, d0_le_d1, d0_le_d2);

        let mut ra0_block = Block::new();
        b.store_tri(&mut ra0_block, va_ptr, vb_ptr, vc_ptr, v2, v1, v0);

        let mut ra12_block = Block::new();
        let is_ra1 = b.bin(&mut ra12_block, BinaryOperator::LessEqual, d1, d2);

        let mut ra1_block = Block::new();
        b.store_tri(&mut ra1_block, va_ptr, vb_ptr, vc_ptr, v0, v2, v1);

        let mut ra2_block = Block::new();
        b.store_tri(&mut ra2_block, va_ptr, vb_ptr, vc_ptr, v1, v0, v2);

        ra12_block.push(
            Statement::If {
                condition: is_ra1,
                accept: ra1_block,
                reject: ra2_block,
            },
            Span::UNDEFINED,
        );

        body.push(
            Statement::If {
                condition: is_ra0,
                accept: ra0_block,
                reject: ra12_block,
            },
            Span::UNDEFINED,
        );

        let va_val = b.emit(&mut body, Expression::Load { pointer: va_ptr });
        let vb_val = b.emit(&mut body, Expression::Load { pointer: vb_ptr });
        let vc_val = b.emit(&mut body, Expression::Load { pointer: vc_ptr });

        // corner == 4u -> return va;
        let is_c4 = b.bin(&mut body, BinaryOperator::Equal, corner, u32_4);
        let mut c4_block = Block::new();
        c4_block.push(
            Statement::Return {
                value: Some(va_val),
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::If {
                condition: is_c4,
                accept: c4_block,
                reject: Block::new(),
            },
            Span::UNDEFINED,
        );

        // corner == 5u -> return vb;
        let is_c5 = b.bin(&mut body, BinaryOperator::Equal, corner, u32_5);
        let mut c5_block = Block::new();
        c5_block.push(
            Statement::Return {
                value: Some(vb_val),
            },
            Span::UNDEFINED,
        );
        body.push(
            Statement::If {
                condition: is_c5,
                accept: c5_block,
                reject: Block::new(),
            },
            Span::UNDEFINED,
        );

        // corner == 3u -> synthesize V3 = Va + Vb - Vc (preserving v0 for flat/integer fields).
        let v3 = match return_shape {
            VsReturnShape::BarePosition { .. } => {
                let sum = b.bin(&mut body, BinaryOperator::Add, va_val, vb_val);
                b.bin(&mut body, BinaryOperator::Subtract, sum, vc_val)
            }
            VsReturnShape::Struct {
                ty, member_affine, ..
            } => {
                let mut components = Vec::with_capacity(member_affine.len());
                for (member_idx, is_affine) in member_affine.into_iter().enumerate() {
                    let idx = member_idx as u32;
                    let comp = if is_affine {
                        let a_m = b.emit(
                            &mut body,
                            Expression::AccessIndex {
                                base: va_val,
                                index: idx,
                            },
                        );
                        let b_m = b.emit(
                            &mut body,
                            Expression::AccessIndex {
                                base: vb_val,
                                index: idx,
                            },
                        );
                        let c_m = b.emit(
                            &mut body,
                            Expression::AccessIndex {
                                base: vc_val,
                                index: idx,
                            },
                        );
                        let sum = b.bin(&mut body, BinaryOperator::Add, a_m, b_m);
                        b.bin(&mut body, BinaryOperator::Subtract, sum, c_m)
                    } else {
                        b.emit(
                            &mut body,
                            Expression::AccessIndex {
                                base: v0,
                                index: idx,
                            },
                        )
                    };
                    components.push(comp);
                }
                b.emit(&mut body, Expression::Compose { ty, components })
            }
        };
        body.push(Statement::Return { value: Some(v3) }, Span::UNDEFINED);
    }

    wrapper.body = body;
    module.entry_points[ep_idx].function = wrapper;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::ShaderStage;
    use crate::ir_opt::validate_module_expression_scopes;
    use crate::rdna2_to_wgsl::{Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl};
    use crate::reflect::{SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar};

    /// Validate a Naga module, emit WGSL, re-parse with `naga::front::wgsl::parse_str`,
    /// validate the re-parsed module, and return the emitted WGSL string.
    fn roundtrip_validate_wgsl(module: &Module) -> String {
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let info = validator
            .validate(module)
            .expect("expanded Naga module must validate");
        validate_module_expression_scopes(module)
            .expect("expanded Naga module must pass lexical-scope check");
        let wgsl = naga::back::wgsl::write_string(
            module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("Naga WGSL write must succeed");
        let reparsed = naga::front::wgsl::parse_str(&wgsl)
            .unwrap_or_else(|e| panic!("WGSL round-trip parse failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(&wgsl)));
        validator
            .validate(&reparsed)
            .unwrap_or_else(|e| panic!("WGSL round-trip validation failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(&wgsl)));
        wgsl
    }

    /// Reference CPU evaluator mirroring the exact math emitted by `expand_rectlist_vertex_shader`,
    /// used alongside WGSL/Naga structural assertions to verify geometry, winding, and varyings.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct TestVertex {
        pos: [f32; 4],
        uv: [f32; 2],
        color: [f32; 3],
        scalar_f: f32,
        tile_u: u32,
        tile_i: i32,
        flat_vec_u: [u32; 2],
        flat_vec_i: [i32; 4],
    }

    fn eval_expanded_vertex(
        verts: &[TestVertex; 3],
        pg6_rect_vid: u32,
    ) -> TestVertex {
        let corner = pg6_rect_vid % 6;
        if corner < 3 {
            return verts[corner as usize];
        }
        let ndc = |v: TestVertex| -> [f32; 2] {
            let safe_w = if v.pos[3] != 0.0 { v.pos[3] } else { 1.0 };
            let inv_w = 1.0 / safe_w;
            [v.pos[0] * inv_w, v.pos[1] * inv_w]
        };
        let p0 = ndc(verts[0]);
        let p1 = ndc(verts[1]);
        let p2 = ndc(verts[2]);
        let sub2 = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
        let abs_dot = |a: [f32; 2], b: [f32; 2]| (a[0] * b[0] + a[1] * b[1]).abs();
        let e01 = sub2(p1, p0);
        let e02 = sub2(p2, p0);
        let e12 = sub2(p2, p1);
        let d0 = abs_dot(e01, e02);
        let d1 = abs_dot(e01, e12);
        let d2 = abs_dot(e02, e12);
        let (va, vb, vc) = if d0 <= d1 && d0 <= d2 {
            (verts[2], verts[1], verts[0])
        } else if d1 <= d2 {
            (verts[0], verts[2], verts[1])
        } else {
            (verts[1], verts[0], verts[2])
        };
        if corner == 4 {
            return va;
        }
        if corner == 5 {
            return vb;
        }
        TestVertex {
            pos: [
                va.pos[0] + vb.pos[0] - vc.pos[0],
                va.pos[1] + vb.pos[1] - vc.pos[1],
                va.pos[2] + vb.pos[2] - vc.pos[2],
                va.pos[3] + vb.pos[3] - vc.pos[3],
            ],
            uv: [
                va.uv[0] + vb.uv[0] - vc.uv[0],
                va.uv[1] + vb.uv[1] - vc.uv[1],
            ],
            color: [
                va.color[0] + vb.color[0] - vc.color[0],
                va.color[1] + vb.color[1] - vc.color[1],
                va.color[2] + vb.color[2] - vc.color[2],
            ],
            scalar_f: va.scalar_f + vb.scalar_f - vc.scalar_f,
            // Flat / integer outputs preserve provoking vertex v0.
            tile_u: verts[0].tile_u,
            tile_i: verts[0].tile_i,
            flat_vec_u: verts[0].flat_vec_u,
            flat_vec_i: verts[0].flat_vec_i,
        }
    }

    fn signed_area_2d(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> f32 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    fn make_vertex(x: f32, y: f32, u: f32, v: f32, tile_u: u32, tile_i: i32) -> TestVertex {
        TestVertex {
            pos: [x, y, 0.5, 1.0],
            uv: [u, v],
            color: [u * 0.5, v * 0.25, 1.0],
            scalar_f: u + 2.0 * v,
            tile_u,
            tile_i,
            flat_vec_u: [tile_u, tile_u + 1],
            flat_vec_i: [tile_i, -tile_i, 7, -3],
        }
    }

    #[test]
    fn right_angle_at_v0_synthesizes_v3_and_preserves_winding_and_flat_fields() {
        // V0=(0,0), V1=(1,0), V2=(0,1) -> V3=(1,1)
        let verts = [
            make_vertex(0.0, 0.0, 0.0, 0.0, 42, -9),
            make_vertex(1.0, 0.0, 1.0, 0.0, 99, -1),
            make_vertex(0.0, 1.0, 0.0, 1.0, 77, -2),
        ];
        let out: Vec<TestVertex> = (0..6).map(|vid| eval_expanded_vertex(&verts, vid)).collect();

        // Triangle 1 = (V0, V1, V2)
        assert_eq!(out[0], verts[0]);
        assert_eq!(out[1], verts[1]);
        assert_eq!(out[2], verts[2]);

        // Triangle 2 corner 3 = synthesized V3 = (1, 1)
        assert_close(out[3].pos[0], 1.0);
        assert_close(out[3].pos[1], 1.0);
        assert_close(out[3].pos[2], 0.5);
        assert_close(out[3].pos[3], 1.0);
        assert_close(out[3].uv[0], 1.0);
        assert_close(out[3].uv[1], 1.0);
        assert_close(out[3].color[0], 0.5);
        assert_close(out[3].color[1], 0.25);
        assert_close(out[3].color[2], 1.0);
        assert_close(out[3].scalar_f, 3.0);

        // Flat integer fields preserved from provoking vertex V0
        assert_eq!(out[3].tile_u, 42);
        assert_eq!(out[3].tile_i, -9);
        assert_eq!(out[3].flat_vec_u, [42, 43]);
        assert_eq!(out[3].flat_vec_i, [-9, 9, 7, -3]);

        // Same winding as Triangle 1 and equal non-zero area
        let area1 = signed_area_2d(out[0].pos, out[1].pos, out[2].pos);
        let area2 = signed_area_2d(out[3].pos, out[4].pos, out[5].pos);
        assert_close(area1, 1.0);
        assert_close(area2, area1);
    }

    #[test]
    fn right_angle_at_v1_and_v2_synthesize_v3_with_matching_winding() {
        // Right angle at V1: V0=(0,1), V1=(0,0), V2=(1,0) -> V3=(1,1)
        let verts_ra1 = [
            make_vertex(0.0, 1.0, 0.0, 1.0, 11, -5),
            make_vertex(0.0, 0.0, 0.0, 0.0, 22, -6),
            make_vertex(1.0, 0.0, 1.0, 0.0, 33, -7),
        ];
        let out1: Vec<TestVertex> = (0..6)
            .map(|vid| eval_expanded_vertex(&verts_ra1, vid))
            .collect();
        assert_close(out1[3].pos[0], 1.0);
        assert_close(out1[3].pos[1], 1.0);
        assert_close(out1[3].uv[0], 1.0);
        assert_close(out1[3].uv[1], 1.0);
        assert_eq!(out1[3].tile_u, 11);
        assert_eq!(out1[3].tile_i, -5);
        let a1_t1 = signed_area_2d(out1[0].pos, out1[1].pos, out1[2].pos);
        let a1_t2 = signed_area_2d(out1[3].pos, out1[4].pos, out1[5].pos);
        assert!(a1_t1.abs() > 0.5);
        assert_close(a1_t2, a1_t1);

        // Right angle at V2: V0=(1,0), V1=(0,1), V2=(0,0) -> V3=(1,1)
        let verts_ra2 = [
            make_vertex(1.0, 0.0, 1.0, 0.0, 55, -12),
            make_vertex(0.0, 1.0, 0.0, 1.0, 66, -13),
            make_vertex(0.0, 0.0, 0.0, 0.0, 77, -14),
        ];
        let out2: Vec<TestVertex> = (0..6)
            .map(|vid| eval_expanded_vertex(&verts_ra2, vid))
            .collect();
        assert_close(out2[3].pos[0], 1.0);
        assert_close(out2[3].pos[1], 1.0);
        assert_close(out2[3].uv[0], 1.0);
        assert_close(out2[3].uv[1], 1.0);
        assert_eq!(out2[3].tile_u, 55);
        assert_eq!(out2[3].tile_i, -12);
        let a2_t1 = signed_area_2d(out2[0].pos, out2[1].pos, out2[2].pos);
        let a2_t2 = signed_area_2d(out2[3].pos, out2[4].pos, out2[5].pos);
        assert!(a2_t1.abs() > 0.5);
        assert_close(a2_t2, a2_t1);
    }

    #[test]
    fn wgsl_roundtrip_handles_float_varyings_and_flat_integer_outputs() {
        let src = r#"
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) weight: f32,
    @location(3) @interpolate(flat) tile_id: u32,
    @location(4) @interpolate(flat) tile_signed: i32,
    @location(5) @interpolate(flat) tile_xy: vec2<u32>,
    @location(6) @interpolate(flat) tile_packed: vec4<i32>,
    @location(7) @interpolate(flat) flat_tint: vec4<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var out: VsOut;
    let c = vid % 3u;
    let x = select(0.0, 1.0, c == 1u);
    let y = select(0.0, 1.0, c == 2u);
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    out.color = vec3<f32>(x, y, 0.5);
    out.weight = x + y;
    out.tile_id = (vid / 3u) + iid;
    out.tile_signed = i32(vid / 3u) - 1i;
    out.tile_xy = vec2<u32>(vid / 3u, iid);
    out.tile_packed = vec4<i32>(1i, -2i, 3i, -4i);
    out.flat_tint = vec4<f32>(f32(iid), 1.0, 2.0, 3.0);
    return out;
}
"#;
        let mut module = naga::front::wgsl::parse_str(src).expect("source WGSL parses");
        assert!(expand_rectlist_vertex_shader(&mut module, "vs_main"));
        let wgsl = roundtrip_validate_wgsl(&module);

        assert!(
            wgsl.contains("fn pg6_rectlist_vertex("),
            "expected helper function in WGSL:\n{wgsl}"
        );
        assert!(
            wgsl.contains("@builtin(vertex_index) pg6_rect_vid: u32"),
            "expected pg6_rect_vid builtin in WGSL:\n{wgsl}"
        );
        assert!(
            wgsl.contains("@builtin(instance_index)"),
            "expected instance_index builtin forwarded in WGSL:\n{wgsl}"
        );
        assert!(
            wgsl.contains("rect_base"),
            "expected rect_base calculation in WGSL:\n{wgsl}"
        );
        // Locate the v0 call binding (`let <v0> = pg6_rectlist_vertex(rect_base, ...)`).
        let v0_var = wgsl
            .lines()
            .find_map(|line| {
                let trimmed = line.trim();
                let rest = trimmed.strip_prefix("let ")?;
                let (ident, rhs) = rest.split_once(" = ")?;
                rhs.starts_with("pg6_rectlist_vertex(rect_base,")
                    .then_some(ident)
            })
            .unwrap_or_else(|| panic!("expected v0 call binding in WGSL:\n{wgsl}"));
        let return_line = wgsl
            .lines()
            .rev()
            .find(|l| l.trim().starts_with("return VsOut("))
            .unwrap_or_else(|| panic!("expected VsOut synthesis return in WGSL:\n{wgsl}"));
        // Flat integer outputs and @interpolate(flat) float output must read from v0
        // (provoking vertex), not affine va + vb - vc.
        for flat_field in ["tile_id", "tile_signed", "tile_xy", "tile_packed", "flat_tint"] {
            let needle = format!("{v0_var}.{flat_field}");
            assert!(
                return_line.contains(&needle),
                "expected flat/integer field `{needle}` preserved from v0 in `{return_line}`"
            );
        }
        // Non-flat float varyings and position must use affine va + vb - vc synthesis.
        for affine_field in ["position", "uv", "color", "weight"] {
            assert!(
                return_line.contains(&format!(".{affine_field} + "))
                    && return_line.contains(&format!(".{affine_field}) - ")),
                "expected affine synthesis for `{affine_field}` in `{return_line}`"
            );
        }
    }

    #[test]
    fn wgsl_roundtrip_handles_bare_position_output() {
        let src = r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let c = vid % 3u;
    let x = select(0.0, 1.0, c == 1u);
    let y = select(0.0, 1.0, c == 2u);
    return vec4<f32>(x, y, 0.0, 1.0);
}
"#;
        let mut module = naga::front::wgsl::parse_str(src).expect("source WGSL parses");
        assert!(expand_rectlist_vertex_shader(&mut module, "vs_main"));
        let wgsl = roundtrip_validate_wgsl(&module);
        assert!(wgsl.contains("fn pg6_rectlist_vertex("), "WGSL:\n{wgsl}");
    }

    #[test]
    fn skips_vertex_shader_with_vertex_buffer_attributes() {
        let src = r#"
struct VsIn {
    @builtin(vertex_index) vid: u32,
    @location(0) pos: vec4<f32>,
};
struct VsOut {
    @builtin(position) position: vec4<f32>,
};
@vertex
fn vs_main(in_v: VsIn) -> VsOut {
    return VsOut(in_v.pos);
}
"#;
        let mut module = naga::front::wgsl::parse_str(src).expect("source WGSL parses");
        assert!(
            !expand_rectlist_vertex_shader(&mut module, "vs_main"),
            "attribute-fed VS must not be procedurally expanded"
        );
    }

    #[test]
    fn translate_rdna2_rectlist_sets_reflection_flag_and_validates() {
        // Minimal procedural RDNA2 VS reading v0 (`vertex_index`), computing position & param0,
        // and exporting pos0 + param0 + s_endpgm:
        //   v_cvt_f32_u32_e32 v1, v0        (VOP1 op=0x06, vdst=1, src0=256)
        //   exp pos0, v1, v1, v1, v1 done   (EXP target=12, en=0xF, done=1, vsrc=1,1,1,1)
        //   exp param0, v1, v1, v1, v1      (EXP target=32, en=0xF, done=0, vsrc=1,1,1,1)
        //   s_endpgm                        (0xBF810000)
        let words: [u32; 6] = [
            0x7E02_0D00, // v_cvt_f32_u32_e32 v1, v0 (enc=0111111, vdst=1, op=6, src0=256)
            0xF800_08CF, // exp pos0 (target=12, en=0xF, done=1)
            0x0101_0101, // vsrc0..3 = v1
            0xF800_020F, // exp param0 (target=32, en=0xF, done=0)
            0x0101_0101, // vsrc0..3 = v1
            0xBF81_0000, // s_endpgm
        ];
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }

        // Without expand_rect_list: not expanded, JSON omits rect_list_expanded.
        let plain = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Vertex,
                ..Default::default()
            },
        )
        .expect("plain VS translates");
        assert!(!plain.rect_list_expanded);
        assert!(!plain.wgsl.contains("pg6_rectlist_vertex"));
        assert!(!plain.to_json().contains("rect_list_expanded"));

        // With expand_rect_list: expanded, Naga & WGSL round-trip validated, JSON + sidecar emit flag.
        let expanded = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Vertex,
                expand_rect_list: true,
                ..Default::default()
            },
        )
        .expect("expanded rectlist VS translates and round-trips through Naga");
        assert!(expanded.naga_validated);
        assert!(expanded.rect_list_expanded);
        assert!(
            expanded.wgsl.contains("fn pg6_rectlist_vertex("),
            "WGSL:\n{}",
            expanded.wgsl
        );
        assert!(
            expanded.wgsl.contains("@builtin(vertex_index) pg6_rect_vid: u32"),
            "WGSL:\n{}",
            expanded.wgsl
        );
        assert!(
            expanded.to_json().contains("\"rect_list_expanded\": true"),
            "JSON:\n{}",
            expanded.to_json()
        );

        // Verify StageReflectionSidecar emits `"rect_list_expanded": true` when set and omits when false.
        let sidecar = StageReflectionSidecar::build(
            &[
                SidecarStageInput {
                    hash: 0x1111_2222_3333_4444,
                    stage: ShaderStage::Vertex,
                    bindings: &expanded.bindings,
                    vertex_inputs: &expanded.vertex_inputs,
                    vertex_input_mode: &expanded.binding_summary.vertex_input_mode,
                    vs_outputs: &expanded.vs_outputs,
                    ps_inputs: &expanded.ps_inputs,
                    mesh_output: None,
                    rt_arena: false,
                    rect_list_expanded: expanded.rect_list_expanded,
                    ro_pack: expanded.ro_pack.as_ref(),
                    st_spill: expanded.st_spill.as_ref(),
                },
                SidecarStageInput {
                    hash: 0x5555_6666_7777_8888,
                    stage: ShaderStage::Vertex,
                    bindings: &plain.bindings,
                    vertex_inputs: &plain.vertex_inputs,
                    vertex_input_mode: &plain.binding_summary.vertex_input_mode,
                    vs_outputs: &plain.vs_outputs,
                    ps_inputs: &plain.ps_inputs,
                    mesh_output: None,
                    rt_arena: false,
                    rect_list_expanded: plain.rect_list_expanded,
                    ro_pack: plain.ro_pack.as_ref(),
                    st_spill: plain.st_spill.as_ref(),
                },
            ],
            &SidecarBuildOptions::default(),
        );
        assert!(sidecar.validate().is_empty(), "errors: {:?}", sidecar.validate());
        assert!(sidecar.stages[&0x1111_2222_3333_4444].rect_list_expanded);
        assert!(!sidecar.stages[&0x5555_6666_7777_8888].rect_list_expanded);
        let sidecar_json = sidecar.render_json();
        assert_eq!(
            sidecar_json.matches("\"rect_list_expanded\": true").count(),
            1,
            "sidecar JSON must emit rect_list_expanded only for expanded stage:\n{sidecar_json}"
        );

        // Sidecar validation must reject rect_list_expanded on non-vertex stages.
        let mut bad = StageReflectionSidecar::default();
        bad.insert_stage(crate::reflect::SidecarStageEntry {
            hash: 0x9999,
            stage: ShaderStage::Fragment,
            bindings: Vec::new(),
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: true,
            ro_pack: None,
            st_spill: None,
            sbuf_strides: None,
        });
        assert!(
            bad.validate()
                .iter()
                .any(|e| e.contains("rect_list_expanded")),
            "expected validate() to reject rect_list_expanded on fragment stage: {:?}",
            bad.validate()
        );
    }

    #[test]
    fn manifest_packing_expands_only_exclusive_procedural_rectlist_vs() {
        use crate::convert::{fnv1a_64, format_shader_hash};
        use crate::rdna2_pack::{
            Rdna2PackOptions, Rdna2StreamingOptions, pack_rdna2_manifest,
            pack_rdna2_manifest_streaming_to_file,
        };

        // Build 4 distinct minimal procedural VS blobs (differing by constant operand so hashes differ).
        let make_proc_vs = |imm_vsrc: u32| -> Vec<u8> {
            let words: [u32; 5] = [
                0x7E02_0D00,                  // v_cvt_f32_u32_e32 v1, v0
                0x7E04_0280 | (imm_vsrc & 0x3F), // v_mov_b32 v2, inline_int_const
                0xF800_08CF,                  // exp pos0 done
                0x0201_0101,                  // vsrc0..2 = v1, vsrc3 = v2
                0xBF81_0000,                  // s_endpgm
            ];
            let mut out = Vec::with_capacity(words.len() * 4);
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        };

        let vs_rect_only = make_proc_vs(1); // rect_list: true, input_layout: [] -> EXPAND
        let vs_rect_inst = make_proc_vs(2); // rect_list: true, per_instance-only input_layout -> EXPAND
        let vs_shared = make_proc_vs(3);    // rect_list: true AND rect_list: false -> DO NOT EXPAND
        let vs_attr_rl = make_proc_vs(4);   // rect_list: true, per-vertex input_layout -> DO NOT EXPAND

        let h_rect_only = fnv1a_64(&vs_rect_only);
        let h_rect_inst = fnv1a_64(&vs_rect_inst);
        let h_shared = fnv1a_64(&vs_shared);
        let h_attr_rl = fnv1a_64(&vs_attr_rl);

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_dir = std::env::temp_dir().join(format!(
            "pg6_rectlist_manifest_test_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

        std::fs::write(tmp_dir.join("vs_rect_only.bin"), &vs_rect_only).unwrap();
        std::fs::write(tmp_dir.join("vs_rect_inst.bin"), &vs_rect_inst).unwrap();
        std::fs::write(tmp_dir.join("vs_shared.bin"), &vs_shared).unwrap();
        std::fs::write(tmp_dir.join("vs_attr_rl.bin"), &vs_attr_rl).unwrap();

        let manifest_json = format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{}", "stage": "vertex", "code_file": "vs_rect_only.bin"}},
    {{"code_identity": "{}", "stage": "vertex", "code_file": "vs_rect_inst.bin"}},
    {{"code_identity": "{}", "stage": "vertex", "code_file": "vs_shared.bin"}},
    {{"code_identity": "{}", "stage": "vertex", "code_file": "vs_attr_rl.bin"}}
  ],
  "pipelines": [
    {{"vs": {{"native_code_identity": "{}"}}, "rect_list": true, "input_layout": []}},
    {{"vs": {{"native_code_identity": "{}"}}, "rect_list": true, "input_layout": [{{"semantic": "INST", "per_instance": true}}]}},
    {{"vs": {{"native_code_identity": "{}"}}, "rect_list": true, "input_layout": []}},
    {{"vs": {{"native_code_identity": "{}"}}, "rect_list": false, "input_layout": []}},
    {{"vs": {{"native_code_identity": "{}"}}, "rect_list": true, "input_layout": [{{"semantic": "POSITION", "per_instance": false}}]}}
  ]
}}"#,
            format_shader_hash(h_rect_only),
            format_shader_hash(h_rect_inst),
            format_shader_hash(h_shared),
            format_shader_hash(h_attr_rl),
            format_shader_hash(h_rect_only),
            format_shader_hash(h_rect_inst),
            format_shader_hash(h_shared),
            format_shader_hash(h_shared),
            format_shader_hash(h_attr_rl),
        );
        let manifest_path = tmp_dir.join("manifest.json");
        std::fs::write(&manifest_path, manifest_json).unwrap();

        let pack_opts = Rdna2PackOptions {
            jobs: Some(1),
            ..Default::default()
        };
        let packed = pack_rdna2_manifest(&manifest_path, &pack_opts)
            .expect("manifest pack must succeed");
        let by_hash: std::collections::BTreeMap<u64, _> = packed
            .summary
            .entries
            .iter()
            .map(|e| (e.hash_fnv1a64, e))
            .collect();
        assert!(by_hash[&h_rect_only].rect_list_expanded);
        assert!(by_hash[&h_rect_inst].rect_list_expanded);
        assert!(!by_hash[&h_shared].rect_list_expanded);
        assert!(!by_hash[&h_attr_rl].rect_list_expanded);

        // Verify WGSL payloads and sidecar JSON match.
        for entry in &packed.entries {
            let expect_expanded = entry.hash == h_rect_only || entry.hash == h_rect_inst;
            assert_eq!(
                entry.wgsl.contains("fn pg6_rectlist_vertex("),
                expect_expanded,
                "unexpected expansion state for hash {:#x}:\n{}",
                entry.hash,
                entry.wgsl
            );
        }
        let sidecar = packed
            .summary
            .to_stage_reflection_sidecar(&SidecarBuildOptions::default());
        assert!(sidecar.validate().is_empty());
        assert_eq!(
            sidecar
                .render_json()
                .matches("\"rect_list_expanded\": true")
                .count(),
            2
        );

        // Verify streaming packer produces the exact same rect_list_expanded flags.
        let stream_pack_path = tmp_dir.join("out.wgsl.pack");
        let streamed = pack_rdna2_manifest_streaming_to_file(
            &manifest_path,
            &stream_pack_path,
            &Rdna2StreamingOptions {
                pack: pack_opts,
                ..Default::default()
            },
        )
        .expect("streaming manifest pack must succeed");
        let s_by_hash: std::collections::BTreeMap<u64, _> = streamed
            .summary
            .entries
            .iter()
            .map(|e| (e.hash_fnv1a64, e))
            .collect();
        assert!(s_by_hash[&h_rect_only].rect_list_expanded);
        assert!(s_by_hash[&h_rect_inst].rect_list_expanded);
        assert!(!s_by_hash[&h_shared].rect_list_expanded);
        assert!(!s_by_hash[&h_attr_rl].rect_list_expanded);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}

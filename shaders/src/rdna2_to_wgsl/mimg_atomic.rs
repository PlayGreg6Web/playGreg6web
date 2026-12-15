//! Standard WebGPU 1.0 emulation of AMD RDNA2 (GFX10.3) `MIMG image_atomic_*` instructions.
//!
//! WebGPU 1.0 has no atomic operations on `texture_storage_*<r32uint, read_write>`. Any storage
//! texture targeted by `image_atomic_{swap,cmpswap,add,sub,smin,umin,smax,umax,and,or,xor,inc,dec}`
//! is lowered to a standard `var<storage, read_write> uav_texK_: array<atomic<u32>>` binding with a
//! 4-dword header at `[0..3] = (width, height, depth_or_layers, flags)` followed by tightly packed
//! texels at `4u + ((z * height + y) * width + x)`.
//!
//! Reflection emits `kind: "storage"` with `view_dimension: Some("2d" | "2d-array" | "3d")`, so
//! Dawn/WebGPU bind-group layouts see a standard read-write storage buffer while `state_bridge`
//! redirects the guest texture into the shadow buffer (copy-in before the dispatch/pass, copy-out
//! after) on both compute and fragment stages across Native Dawn and Chrome Wasm64.

use std::collections::{BTreeMap, BTreeSet};

use naga::{
    AddressSpace, ArraySize, AtomicFunction, BinaryOperator, Expression, GlobalVariable, Handle,
    ImageClass, ImageDimension, LocalVariable, MemoryDecorations, PredeclaredType, ResourceBinding,
    Scalar, Span, Statement, StorageAccess, StorageFormat, Type, TypeInner,
};

use crate::binding_pack::naga_storage_format_to_wgpu_code;
use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::ir_state::{IrEmitter, alloc_group0_binding, insert_type};
use super::isa_helpers::{
    ProgramPlan, ResourceKey, StorageDispatch, TexDim, checked_vgpr_reg,
};
use super::types::WgslBindingInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ImageAtomicOp {
    Swap,
    CmpSwap,
    Add,
    Sub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    Inc,
    Dec,
}

#[inline]
pub(super) const fn decode_mimg_atomic_op(op: u8) -> Option<ImageAtomicOp> {
    match op {
        0x0F => Some(ImageAtomicOp::Swap),
        0x10 => Some(ImageAtomicOp::CmpSwap),
        0x11 => Some(ImageAtomicOp::Add),
        0x12 => Some(ImageAtomicOp::Sub),
        0x14 => Some(ImageAtomicOp::SMin),
        0x15 => Some(ImageAtomicOp::UMin),
        0x16 => Some(ImageAtomicOp::SMax),
        0x17 => Some(ImageAtomicOp::UMax),
        0x18 => Some(ImageAtomicOp::And),
        0x19 => Some(ImageAtomicOp::Or),
        0x1A => Some(ImageAtomicOp::Xor),
        0x1B => Some(ImageAtomicOp::Inc),
        0x1C => Some(ImageAtomicOp::Dec),
        _ => None,
    }
}

/// Collects every canonical storage-texture [`ResourceKey`] targeted by an `MIMG image_atomic_*`
/// instruction (excluding vertex shaders, where WebGPU forbids writable storage resources).
pub(super) fn collect_atomic_storage_tex_keys(
    insts: &[Rdna2Instruction],
    stage: ShaderStage,
    inst_storage_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    tex_dims: &mut BTreeMap<ResourceKey, TexDim>,
) -> BTreeSet<ResourceKey> {
    let mut keys = BTreeSet::new();
    if stage == ShaderStage::Vertex {
        return keys;
    }
    for (inst_idx, inst) in insts.iter().enumerate() {
        if inst.truncated {
            continue;
        }
        let Rdna2Detail::Mimg { op, srsrc, .. } = &inst.detail else {
            continue;
        };
        if decode_mimg_atomic_op(*op).is_none() {
            continue;
        }
        if let Some(dispatch) = inst_storage_tex_dispatches.get(&inst_idx) {
            match dispatch {
                StorageDispatch::TwoWayChoice { keys: pair, .. } => {
                    keys.insert(pair[0]);
                    keys.insert(pair[1]);
                }
                StorageDispatch::BoundedIndexed { keys: list, .. } => {
                    keys.extend(list.iter().copied());
                }
            }
        } else {
            let key = inst_storage_tex_keys
                .get(&inst_idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(*srsrc));
            keys.insert(key);
        }
    }
    // Any texture key promoted to an atomic shadow buffer is read/written exclusively through that
    // buffer (no duplicate read-only `texture_*` binding that would alias in WebGPU usage scope).
    for k in &keys {
        tex_dims.remove(k);
    }
    keys
}

/// Declares both normal `texture_storage_*` globals and atomic-image `array<atomic<u32>>` globals
/// for every slot in `plan.storage_tex_slots`.
#[allow(clippy::too_many_arguments)]
pub(super) fn declare_storage_tex_globals(
    module: &mut naga::Module,
    plan: &ProgramPlan,
    binding_base: u32,
    next_extra_binding: &mut u32,
    used_group0_bindings: &mut BTreeSet<(u32, u32)>,
    storage_tex_globals: &mut BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim, StorageFormat)>,
    atomic_image_globals: &mut BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim)>,
    bounded_only_stex_slots: &mut BTreeSet<(u32, u32)>,
    emitted_bindings: &mut Vec<WgslBindingInfo>,
) {
    if plan.storage_tex_slots.is_empty() || plan.stage == ShaderStage::Vertex {
        return;
    }
    let mut storage_tex_tys: BTreeMap<(ImageDimension, bool, StorageFormat), Handle<Type>> =
        BTreeMap::new();
    let mut atomic_u32_arr_ty: Option<Handle<Type>> = None;
    for (idx, &key) in plan.storage_tex_slots.iter().enumerate() {
        let tex_dim = plan.storage_tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
        let preferred_binding = binding_base.saturating_add(*next_extra_binding);
        *next_extra_binding = next_extra_binding.saturating_add(1);
        let binding_num = alloc_group0_binding(used_group0_bindings, preferred_binding);
        let name = format!("uav_tex{idx}");
        let source = key.to_source();
        let unresolved_reason = if source.is_none() {
            plan.storage_tex_unresolved_reasons
                .get(&key)
                .map(|r| r.as_str())
        } else {
            None
        };

        if plan.atomic_storage_tex_keys.contains(&key) {
            let arr_ty = *atomic_u32_arr_ty.get_or_insert_with(|| {
                let atomic_u32 = insert_type(module, None, TypeInner::Atomic(Scalar::U32));
                insert_type(
                    module,
                    None,
                    TypeInner::Array {
                        base: atomic_u32,
                        size: ArraySize::Dynamic,
                        stride: 4,
                    },
                )
            });
            let g = module.global_variables.append(
                GlobalVariable {
                    name: Some(name.clone()),
                    space: AddressSpace::Storage {
                        access: StorageAccess::LOAD | StorageAccess::STORE,
                    },
                    binding: Some(ResourceBinding {
                        group: 0,
                        binding: binding_num,
                    }),
                    ty: arr_ty,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            );
            atomic_image_globals.insert(key, (g, tex_dim));
            emitted_bindings.push(WgslBindingInfo {
                group: 0,
                binding: binding_num,
                kind: "storage",
                name,
                view_dimension: Some(tex_dim.view_dimension_name()),
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source,
                unresolved_reason,
                sample_type: None,
            });
            continue;
        }

        let format = plan
            .storage_tex_formats
            .get(&key)
            .copied()
            .unwrap_or(StorageFormat::Rgba8Unorm);
        let (dim, arrayed) = match tex_dim {
            TexDim::D2Array | TexDim::Cube | TexDim::CubeArray => (ImageDimension::D2, true),
            TexDim::D3 => (ImageDimension::D3, false),
            TexDim::D2 => (ImageDimension::D2, false),
        };
        let storage_tex_ty = *storage_tex_tys
            .entry((dim, arrayed, format))
            .or_insert_with(|| {
                insert_type(
                    module,
                    None,
                    TypeInner::Image {
                        dim,
                        arrayed,
                        class: ImageClass::Storage {
                            format,
                            access: StorageAccess::STORE,
                        },
                    },
                )
            });
        let g = module.global_variables.append(
            GlobalVariable {
                name: Some(name.clone()),
                space: AddressSpace::Handle,
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: binding_num,
                }),
                ty: storage_tex_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        storage_tex_globals.insert(key, (g, tex_dim, format));
        if plan.bounded_only_storage_tex_keys.contains(&key) {
            bounded_only_stex_slots.insert((0, binding_num));
        }
        emitted_bindings.push(WgslBindingInfo {
            group: 0,
            binding: binding_num,
            kind: "storage-texture",
            name,
            view_dimension: Some(tex_dim.view_dimension_name()),
            storage_format: Some(naga_storage_format_to_wgpu_code(format)),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source,
            unresolved_reason,
            sample_type: None,
        });
    }
}

impl IrEmitter {
    fn resolve_atomic_image_key(&self, inst_idx: usize, srsrc: u8, from_load: bool) -> ResourceKey {
        if from_load {
            if let Some(&k) = self.inst_tex_keys.get(&inst_idx) {
                return k;
            }
            if let Some(StorageDispatch::TwoWayChoice { keys, .. }) =
                self.inst_tex_dispatches.get(&inst_idx)
            {
                return keys[0];
            }
            if let Some(StorageDispatch::BoundedIndexed { keys, .. }) =
                self.inst_tex_dispatches.get(&inst_idx)
                && let Some(&k) = keys.iter().find(|k| self.atomic_image_globals.contains_key(k))
            {
                return k;
            }
        }
        match self.inst_storage_tex_dispatches.get(&inst_idx) {
            Some(StorageDispatch::TwoWayChoice { keys, .. }) => keys[0],
            Some(StorageDispatch::BoundedIndexed { keys, .. }) => keys
                .iter()
                .copied()
                .find(|k| self.atomic_image_globals.contains_key(k))
                .unwrap_or(ResourceKey::RawSlot(srsrc)),
            None => self
                .inst_storage_tex_keys
                .get(&inst_idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(srsrc)),
        }
    }

    pub(super) fn emit_atomic_header_load(
        &mut self,
        buf_ptr: Handle<Expression>,
        header_idx: u32,
    ) -> Handle<Expression> {
        let idx = self.lit_u32(header_idx);
        let elem = self.emit_expr(Expression::Access {
            base: buf_ptr,
            index: idx,
        });
        self.emit_expr(Expression::Load { pointer: elem })
    }

    fn emit_atomic_image_address(
        &mut self,
        buf_ptr: Handle<Expression>,
        tex_dim: TexDim,
        ix: Handle<Expression>,
        iy: Handle<Expression>,
        z_or_arr: Option<Handle<Expression>>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let ux = self.bitcast_i32_to_u32(ix);
        let uy = self.bitcast_i32_to_u32(iy);
        let w = self.emit_atomic_header_load(buf_ptr, 0);
        let h = self.emit_atomic_header_load(buf_ptr, 1);
        let x_ok = self.emit_bin(BinaryOperator::Less, ux, w);
        let y_ok = self.emit_bin(BinaryOperator::Less, uy, h);
        let xy_ok = self.emit_bin(BinaryOperator::LogicalAnd, x_ok, y_ok);
        let four = self.lit_u32(4);
        match tex_dim {
            TexDim::D2 => {
                let row = self.emit_bin(BinaryOperator::Multiply, uy, w);
                let lin = self.emit_bin(BinaryOperator::Add, row, ux);
                let elem_idx = self.emit_bin(BinaryOperator::Add, four, lin);
                (xy_ok, elem_idx)
            }
            TexDim::D2Array | TexDim::D3 | TexDim::Cube | TexDim::CubeArray => {
                let iz = z_or_arr.unwrap_or_else(|| self.lit_i32(0));
                let uz = self.bitcast_i32_to_u32(iz);
                let d = self.emit_atomic_header_load(buf_ptr, 2);
                let z_ok = self.emit_bin(BinaryOperator::Less, uz, d);
                let in_bounds = self.emit_bin(BinaryOperator::LogicalAnd, xy_ok, z_ok);
                let slice_row = self.emit_bin(BinaryOperator::Multiply, uz, h);
                let row_y = self.emit_bin(BinaryOperator::Add, slice_row, uy);
                let row_x = self.emit_bin(BinaryOperator::Multiply, row_y, w);
                let lin = self.emit_bin(BinaryOperator::Add, row_x, ux);
                let elem_idx = self.emit_bin(BinaryOperator::Add, four, lin);
                (in_bounds, elem_idx)
            }
        }
    }

    fn emit_atomic_inc_dec_cas(
        &mut self,
        buf_ptr: Handle<Expression>,
        elem_idx: Handle<Expression>,
        src_val: Handle<Expression>,
        is_dec: bool,
        glc: bool,
    ) -> Option<Handle<Expression>> {
        let old_local = self.func.local_variables.append(
            LocalVariable {
                name: Some(format!("_img_atm_old_{}", self.cf_local_counter)),
                ty: self.types.u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        self.cf_local_counter += 1;
        let zero = self.lit_u32(0);
        self.store_local(old_local, zero);

        let body = self.lower_nested(|s| {
            let elem_ptr = s.emit_expr(Expression::Access {
                base: buf_ptr,
                index: elem_idx,
            });
            let cur = s.emit_expr(Expression::Load { pointer: elem_ptr });
            let one = s.lit_u32(1);
            let zero = s.lit_u32(0);
            let next = if is_dec {
                let is_z = s.emit_bin(BinaryOperator::Equal, cur, zero);
                let gt_src = s.emit_bin(BinaryOperator::Greater, cur, src_val);
                let wrap = s.emit_bin(BinaryOperator::LogicalOr, is_z, gt_src);
                let dec = s.emit_bin(BinaryOperator::Subtract, cur, one);
                s.emit_select(wrap, src_val, dec)
            } else {
                let ge_src = s.emit_bin(BinaryOperator::GreaterEqual, cur, src_val);
                let inc = s.emit_bin(BinaryOperator::Add, cur, one);
                s.emit_select(ge_src, zero, inc)
            };
            let cmp_ty = s.module.generate_predeclared_type(
                PredeclaredType::AtomicCompareExchangeWeakResult(Scalar::U32),
            );
            let res = s.raw_expr(Expression::AtomicResult {
                ty: cmp_ty,
                comparison: true,
            });
            s.push_stmt(Statement::Atomic {
                pointer: elem_ptr,
                fun: AtomicFunction::Exchange { compare: Some(cur) },
                value: next,
                result: Some(res),
            });
            let exchanged = s.emit_expr(Expression::AccessIndex { base: res, index: 1 });
            let done_block = s.lower_nested(|s| {
                if glc {
                    let prev = s.emit_expr(Expression::AccessIndex { base: res, index: 0 });
                    s.store_local(old_local, prev);
                }
                s.push_stmt(Statement::Break);
            });
            s.push_stmt(Statement::If {
                condition: exchanged,
                accept: done_block,
                reject: naga::Block::new(),
            });
        });
        self.push_stmt(Statement::Loop {
            body,
            continuing: naga::Block::new(),
            break_if: None,
        });
        glc.then(|| self.load_local(old_local))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_mimg_atomic(
        &mut self,
        inst_idx: usize,
        op: u8,
        dim: u8,
        a16: bool,
        glc: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
        vdata: u8,
        srsrc: u8,
    ) -> bool {
        if self.stage == ShaderStage::Vertex {
            return false;
        }
        let Some(atomic_op) = decode_mimg_atomic_op(op) else {
            return false;
        };
        let key = self.resolve_atomic_image_key(inst_idx, srsrc, false);
        let Some(&(buf_global, tex_dim)) = self.atomic_image_globals.get(&key) else {
            return false;
        };
        let (ix, iy, z_or_arr, _) =
            self.unpack_mimg_int_coords(dim, 0, false, a16, nsize, vaddr, nsa_vaddrs);
        let src_val = self.load_vgpr_u32_with_compute_id_fallback(vdata);
        let cmp_val = if atomic_op == ImageAtomicOp::CmpSwap {
            checked_vgpr_reg(vdata, 1).map(|r| self.load_vgpr_u32_with_compute_id_fallback(r))
        } else {
            None
        };

        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let (in_bounds, elem_idx) =
            self.emit_atomic_image_address(buf_ptr, tex_dim, ix, iy, z_or_arr);

        let accept = self.lower_nested(|s| match atomic_op {
            ImageAtomicOp::SMin | ImageAtomicOp::SMax => {
                let is_max = atomic_op == ImageAtomicOp::SMax;
                if let Some(old_val) =
                    s.emit_signed_atomic_minmax_cas(buf_ptr, elem_idx, src_val, is_max, glc)
                {
                    s.store_vgpr_u32(vdata, old_val);
                }
            }
            ImageAtomicOp::Inc | ImageAtomicOp::Dec => {
                let is_dec = atomic_op == ImageAtomicOp::Dec;
                if let Some(old_val) =
                    s.emit_atomic_inc_dec_cas(buf_ptr, elem_idx, src_val, is_dec, glc)
                {
                    s.store_vgpr_u32(vdata, old_val);
                }
            }
            ImageAtomicOp::CmpSwap => {
                let elem_ptr = s.emit_expr(Expression::Access {
                    base: buf_ptr,
                    index: elem_idx,
                });
                let cmp = cmp_val.unwrap_or_else(|| s.lit_u32(0));
                let cmp_ty = s.module.generate_predeclared_type(
                    PredeclaredType::AtomicCompareExchangeWeakResult(Scalar::U32),
                );
                let res = s.raw_expr(Expression::AtomicResult {
                    ty: cmp_ty,
                    comparison: true,
                });
                s.push_stmt(Statement::Atomic {
                    pointer: elem_ptr,
                    fun: AtomicFunction::Exchange { compare: Some(cmp) },
                    value: src_val,
                    result: Some(res),
                });
                if glc {
                    let old_val = s.emit_expr(Expression::AccessIndex { base: res, index: 0 });
                    s.store_vgpr_u32(vdata, old_val);
                }
            }
            other => {
                let elem_ptr = s.emit_expr(Expression::Access {
                    base: buf_ptr,
                    index: elem_idx,
                });
                let fun = match other {
                    ImageAtomicOp::Swap => AtomicFunction::Exchange { compare: None },
                    ImageAtomicOp::Add => AtomicFunction::Add,
                    ImageAtomicOp::Sub => AtomicFunction::Subtract,
                    ImageAtomicOp::UMin => AtomicFunction::Min,
                    ImageAtomicOp::UMax => AtomicFunction::Max,
                    ImageAtomicOp::And => AtomicFunction::And,
                    ImageAtomicOp::Or => AtomicFunction::InclusiveOr,
                    ImageAtomicOp::Xor => AtomicFunction::ExclusiveOr,
                    _ => unreachable!(),
                };
                let res = s.raw_expr(Expression::AtomicResult {
                    ty: s.types.u32_ty,
                    comparison: false,
                });
                s.push_stmt(Statement::Atomic {
                    pointer: elem_ptr,
                    fun,
                    value: src_val,
                    result: Some(res),
                });
                if glc {
                    s.store_vgpr_u32(vdata, res);
                }
            }
        });
        let reject = if glc {
            self.lower_nested(|s| {
                let zero = s.lit_u32(0);
                s.store_vgpr_u32(vdata, zero);
            })
        } else {
            naga::Block::new()
        };
        self.push_stmt(Statement::If {
            condition: in_bounds,
            accept,
            reject,
        });
        true
    }

    /// Handles `image_load` targeting a texture promoted to an atomic shadow buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_translate_atomic_image_load(
        &mut self,
        inst_idx: usize,
        dmask: u8,
        dim: u8,
        has_lod: bool,
        a16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
        vdata: u8,
        srsrc: u8,
    ) -> bool {
        let key = self.resolve_atomic_image_key(inst_idx, srsrc, true);
        let Some(&(buf_global, tex_dim)) = self.atomic_image_globals.get(&key) else {
            return false;
        };
        let (ix, iy, z_or_arr, _) =
            self.unpack_mimg_int_coords(dim, 0, has_lod, a16, nsize, vaddr, nsa_vaddrs);
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let (in_bounds, elem_idx) =
            self.emit_atomic_image_address(buf_ptr, tex_dim, ix, iy, z_or_arr);
        let res_local = self.func.local_variables.append(
            LocalVariable {
                name: Some(format!("_img_atm_ld_{}", self.cf_local_counter)),
                ty: self.types.u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        self.cf_local_counter += 1;
        let zero = self.lit_u32(0);
        self.store_local(res_local, zero);
        let accept = self.lower_nested(|s| {
            let elem_ptr = s.emit_expr(Expression::Access {
                base: buf_ptr,
                index: elem_idx,
            });
            let loaded = s.emit_expr(Expression::Load { pointer: elem_ptr });
            s.store_local(res_local, loaded);
        });
        self.push_stmt(Statement::If {
            condition: in_bounds,
            accept,
            reject: naga::Block::new(),
        });
        let val = self.load_local(res_local);
        let eff_mask = if (dmask & 0xF) == 0 { 0xF } else { dmask & 0xF };
        let mut dst_off = 0u8;
        for ch in 0..4u8 {
            if (eff_mask & (1 << ch)) != 0 {
                if let Some(reg) = checked_vgpr_reg(vdata, dst_off) {
                    let v = if ch == 0 { val } else { self.lit_u32(0) };
                    self.store_vgpr_u32(reg, v);
                }
                dst_off = dst_off.saturating_add(1);
            }
        }
        true
    }

    /// Handles `image_store` targeting a texture promoted to an atomic shadow buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_translate_atomic_image_store(
        &mut self,
        inst_idx: usize,
        dim: u8,
        has_lod: bool,
        a16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
        vdata: u8,
        srsrc: u8,
    ) -> bool {
        let key = self.resolve_atomic_image_key(inst_idx, srsrc, false);
        let Some(&(buf_global, tex_dim)) = self.atomic_image_globals.get(&key) else {
            return false;
        };
        let (ix, iy, z_or_arr, _) =
            self.unpack_mimg_int_coords(dim, 0, has_lod, a16, nsize, vaddr, nsa_vaddrs);
        let val = self.load_vgpr_u32_with_compute_id_fallback(vdata);
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let (in_bounds, elem_idx) =
            self.emit_atomic_image_address(buf_ptr, tex_dim, ix, iy, z_or_arr);
        let accept = self.lower_nested(|s| {
            let elem_ptr = s.emit_expr(Expression::Access {
                base: buf_ptr,
                index: elem_idx,
            });
            s.push_stmt(Statement::Store {
                pointer: elem_ptr,
                value: val,
            });
        });
        self.push_stmt(Statement::If {
            condition: in_bounds,
            accept,
            reject: naga::Block::new(),
        });
        true
    }

    /// Handles `image_get_resinfo` targeting a texture promoted to an atomic shadow buffer.
    pub(super) fn try_translate_atomic_image_resinfo(
        &mut self,
        inst_idx: usize,
        dmask: u8,
        vdata: u8,
        srsrc: u8,
    ) -> bool {
        let key = self
            .inst_storage_tex_keys
            .get(&inst_idx)
            .or_else(|| self.inst_tex_keys.get(&inst_idx))
            .copied()
            .unwrap_or(ResourceKey::RawSlot(srsrc));
        let Some(&(buf_global, _)) = self.atomic_image_globals.get(&key) else {
            return false;
        };
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let eff_mask = if (dmask & 0xF) == 0 { 0xF } else { dmask & 0xF };
        let mut dst_off = 0u8;
        for ch in 0..4u8 {
            if (eff_mask & (1 << ch)) != 0 {
                if let Some(reg) = checked_vgpr_reg(vdata, dst_off) {
                    let val = match ch {
                        0 => self.emit_atomic_header_load(buf_ptr, 0),
                        1 => self.emit_atomic_header_load(buf_ptr, 1),
                        2 => self.emit_atomic_header_load(buf_ptr, 2),
                        _ => self.lit_u32(1),
                    };
                    self.store_vgpr_u32(reg, val);
                }
                dst_off = dst_off.saturating_add(1);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::{Rdna2StageOverride, Rdna2TranslateOptions};
    use super::super::wgsl_emit::translate_rdna2_to_wgsl;

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn encode_mimg(op: u8, dmask: u8, dim: u8, glc: bool, vaddr: u8, vdata: u8, srsrc_group: u8) -> [u32; 2] {
        let w0 = (0b111100u32 << 26)
            | (u32::from(op & 0x7F) << 18)
            | (u32::from(glc) << 13)
            | (u32::from(dmask & 0xF) << 8)
            | (u32::from(dim & 0x7) << 3);
        let w1 = u32::from(vaddr)
            | (u32::from(vdata) << 8)
            | (u32::from(srsrc_group & 0x1F) << 16);
        [w0, w1]
    }

    #[test]
    fn lowers_compute_image_atomic_or_umax_umin_add_and_cmpswap() {
        for (op, needle) in [
            (0x19u8, "atomicOr("),
            (0x17u8, "atomicMax("),
            (0x15u8, "atomicMin("),
            (0x11u8, "atomicAdd("),
            (0x12u8, "atomicSub("),
            (0x18u8, "atomicAnd("),
            (0x1Au8, "atomicXor("),
            (0x0Fu8, "atomicExchange("),
            (0x10u8, "atomicCompareExchangeWeak("),
            (0x14u8, "atomicCompareExchangeWeak("),
            (0x16u8, "atomicCompareExchangeWeak("),
            (0x1Bu8, "atomicCompareExchangeWeak("),
            (0x1Cu8, "atomicCompareExchangeWeak("),
        ] {
            let dmask = if op == 0x10 { 0x3 } else { 0x1 };
            let mimg = encode_mimg(op, dmask, 1 /* 2D */, true, 0, 4, 1);
            let bytes = words_to_bytes(&[mimg[0], mimg[1], 0xBF81_0000]);
            let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
                .unwrap_or_else(|e| panic!("op 0x{op:02x} failed: {e}"));
            assert_eq!(out.unsupported_op_count, 0, "op 0x{op:02x} WGSL:\n{}", out.wgsl);
            assert!(out.wgsl.contains("array<atomic<u32>>"), "op 0x{op:02x}:\n{}", out.wgsl);
            assert!(out.wgsl.contains(needle), "op 0x{op:02x} missing {needle}:\n{}", out.wgsl);
            assert!(
                out.bindings.iter().any(|b| b.kind == "storage" && b.view_dimension == Some("2d")),
                "op 0x{op:02x} binding missing view_dimension=2d: {:?}",
                out.bindings
            );
        }
    }

    #[test]
    fn lowers_fragment_image_atomic_umax_and_combined_load_store_3d() {
        // Fragment shader doing image_atomic_umax + image_load + image_store on the SAME 3D UAV.
        let load = encode_mimg(0x00, 0x1, 2 /* 3D */, false, 0, 4, 1);
        let umax = encode_mimg(0x17, 0x1, 2 /* 3D */, true, 0, 4, 1);
        let store = encode_mimg(0x08, 0x1, 2 /* 3D */, false, 0, 4, 1);
        let bytes = words_to_bytes(&[load[0], load[1], umax[0], umax[1], store[0], store[1], 0xBF81_0000]);
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("fragment atomic 3D translate");
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("atomicMax("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("atomicLoad("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("atomicStore("), "WGSL:\n{}", out.wgsl);
        let storage_cnt = out
            .bindings
            .iter()
            .filter(|b| b.kind == "storage" && b.view_dimension == Some("3d"))
            .count();
        assert_eq!(storage_cnt, 1, "must unify load/atomic/store to 1 atomic buffer: {:?}", out.bindings);
    }
}

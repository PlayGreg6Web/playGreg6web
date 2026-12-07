//! S89 (Refs #663): End-to-end synthetic RDNA2 + Naga validation + WGSL-interpreter tests for:
//! 1. Standalone & ceiling-fallback dynamic-offset `s_buffer_load*` CBVs feeding loop bounds
//!    (eliminating the 256 B `% 64u` / `& 63u` modulo-wrap GPU hang class).
//! 2. Compute/graphics descriptor origin-propagation fixes closing `{"unresolved": true}` gaps
//!    (`s_lshl{1..4}_add_u32`, `s_pack_ll/lh_b32_b16` stride packs, dynamic `s_or_b32`,
//!    `s_setreg_imm32_b32` non-clobber, dynamic-offset 64-bit Root/Table CBV `s_load_dword*`,
//!    `TableDesc` non-zero `addr_offset` CBV loads, split single-slot T# loads, `s_cbranch_execz`
//!    heap-descriptor merges, `v_cndmask_b32` descriptor/lane selects, and `BoundedCbvIndexedHeap`
//!    pointer-add + storage-buffer `switch` lowering).

use std::collections::{BTreeMap, BTreeSet};

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, AtomicFunction, BinaryOperator, BuiltIn, Expression, Function, Handle, Literal,
    MathFunction, Module, ScalarKind, Statement, SwitchValue, TypeInner, UnaryOperator,
};
use playgta6_shaders::binding_pack::{
    StageBindingLimitAudit, StageBindingLimits, WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE,
};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
    WgslBindingSource, translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::{
    SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
};

// ---------------------------------------------------------------------------
// Minimal RDNA2 instruction encoders (synthetic fixtures only, zero game code)
// ---------------------------------------------------------------------------

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

#[allow(clippy::too_many_arguments, dead_code)]
fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    omod: u8,
    abs: u8,
    neg: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(abs & 7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 7) << 29)
        | (u32::from(omod & 3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    glc: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(glc) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_mimg(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = (u32::from(vsrc[3]) << 24)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[1]) << 8)
        | u32::from(vsrc[0]);
    [w0, w1]
}

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> u16 {
    let rel_bytes = target_byte_off as isize - (branch_byte_off as isize + 4);
    assert_eq!(rel_bytes % 4, 0);
    ((rel_bytes / 4) as i16) as u16
}

fn translate_stage_with_tgid(
    words: &[u32],
    stage: Rdna2StageOverride,
    workgroup_id_sgpr_base: Option<u8>,
) -> Rdna2WgslOutput {
    translate_rdna2_to_wgsl(
        &words_to_bytes(words),
        &Rdna2TranslateOptions {
            stage,
            workgroup_id_sgpr_base,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("shader must translate cleanly")
}

fn translate_stage(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
    translate_stage_with_tgid(words, stage, None)
}

fn parse_and_validate_wgsl(out: &Rdna2WgslOutput) -> Module {
    assert!(out.naga_validated, "naga_validated must be true:\n{}", out.wgsl);
    let module = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\nWGSL:\n{}", e.emit_to_string(&out.wgsl), out.wgsl));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed: {e:?}\nWGSL:\n{}", out.wgsl));
    module
}

fn assert_unique_binding_names_and_slots(out: &Rdna2WgslOutput) {
    let mut names = BTreeSet::new();
    let mut slots = BTreeSet::new();
    for b in &out.bindings {
        assert!(
            names.insert(b.name.clone()),
            "duplicate WGSL binding name `{}` in {:?}",
            b.name,
            out.bindings
        );
        assert!(
            slots.insert((b.group, b.binding)),
            "duplicate (@group({}), @binding({})) in {:?}",
            b.group,
            b.binding,
            out.bindings
        );
    }
}

// ---------------------------------------------------------------------------
// Minimal deterministic WGSL / Naga IR compute interpreter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Val {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Vec3U([u32; 3]),
    Vec4U([u32; 4]),
}

impl Val {
    fn as_u32(&self) -> u32 {
        match *self {
            Val::U32(v) => v,
            Val::I32(v) => v as u32,
            Val::F32(v) => v.to_bits(),
            ref other => panic!("expected u32, got {other:?}"),
        }
    }
    fn as_i32(&self) -> i32 {
        match *self {
            Val::I32(v) => v,
            Val::U32(v) => v as i32,
            ref other => panic!("expected i32, got {other:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        match *self {
            Val::Bool(b) => b,
            ref other => panic!("expected bool, got {other:?}"),
        }
    }
    fn as_f32(&self) -> f32 {
        match *self {
            Val::F32(v) => v,
            Val::U32(v) => f32::from_bits(v),
            ref other => panic!("expected f32, got {other:?}"),
        }
    }
}

#[derive(Debug, Clone)]
enum Ptr {
    Local(Handle<naga::LocalVariable>),
    GlobalStorage { binding: (u32, u32), index: Option<usize> },
    GlobalUniformData { binding: (u32, u32), vec_index: Option<usize> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    Break,
    Continue,
    Return,
}

struct ComputeInterp<'a> {
    module: &'a Module,
    func: &'a Function,
    locals: BTreeMap<Handle<naga::LocalVariable>, Val>,
    buffers: BTreeMap<(u32, u32), Vec<u32>>,
    expr_vals: BTreeMap<Handle<Expression>, Val>,
    expr_ptrs: BTreeMap<Handle<Expression>, Ptr>,
    local_id: [u32; 3],
    workgroup_id: [u32; 3],
    global_id: [u32; 3],
    steps: usize,
    max_steps: usize,
}

impl<'a> ComputeInterp<'a> {
    fn run_single_invocation(
        module: &'a Module,
        buffers: BTreeMap<(u32, u32), Vec<u32>>,
        workgroup_id: [u32; 3],
        local_id: [u32; 3],
    ) -> (BTreeMap<(u32, u32), Vec<u32>>, usize) {
        Self::run_single_invocation_with_step_limit(
            module,
            buffers,
            workgroup_id,
            local_id,
            50_000,
        )
    }

    fn run_single_invocation_with_step_limit(
        module: &'a Module,
        buffers: BTreeMap<(u32, u32), Vec<u32>>,
        workgroup_id: [u32; 3],
        local_id: [u32; 3],
        max_steps: usize,
    ) -> (BTreeMap<(u32, u32), Vec<u32>>, usize) {
        let ep = &module.entry_points[0];
        let func = &ep.function;
        let wg = ep.workgroup_size;
        let global_id = [
            workgroup_id[0].wrapping_mul(wg[0].max(1)).wrapping_add(local_id[0]),
            workgroup_id[1].wrapping_mul(wg[1].max(1)).wrapping_add(local_id[1]),
            workgroup_id[2].wrapping_mul(wg[2].max(1)).wrapping_add(local_id[2]),
        ];
        let mut locals = BTreeMap::new();
        for (h, lv) in func.local_variables.iter() {
            let init = match &module.types[lv.ty].inner {
                TypeInner::Scalar(s) => match s.kind {
                    ScalarKind::Uint => Val::U32(0),
                    ScalarKind::Sint => Val::I32(0),
                    ScalarKind::Float => Val::F32(0.0),
                    ScalarKind::Bool => Val::Bool(false),
                    other => panic!("unsupported local scalar {other:?}"),
                },
                other => panic!("unsupported local type {other:?}"),
            };
            locals.insert(h, init);
        }
        let mut interp = Self {
            module,
            func,
            locals,
            buffers,
            expr_vals: BTreeMap::new(),
            expr_ptrs: BTreeMap::new(),
            local_id,
            workgroup_id,
            global_id,
            steps: 0,
            max_steps,
        };
        let _ = interp.exec_block(&func.body);
        (interp.buffers, interp.steps)
    }

    fn exec_block(&mut self, block: &naga::Block) -> Flow {
        for stmt in block.iter() {
            self.steps += 1;
            assert!(
                self.steps < self.max_steps,
                "WGSL interpreter exceeded step budget {} (infinite loop / GPU hang)",
                self.max_steps
            );
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        self.eval_and_cache(h);
                    }
                }
                Statement::Block(b) => {
                    let f = self.exec_block(b);
                    if f != Flow::Next {
                        return f;
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond = self.get_val(*condition).as_bool();
                    let f = if cond {
                        self.exec_block(accept)
                    } else {
                        self.exec_block(reject)
                    };
                    if f != Flow::Next {
                        return f;
                    }
                }
                Statement::Switch { selector, cases } => {
                    let sel = self.get_val(*selector).as_u32();
                    let chosen = cases
                        .iter()
                        .find(|c| matches!(c.value, SwitchValue::U32(v) if v == sel))
                        .or_else(|| cases.iter().find(|c| matches!(c.value, SwitchValue::Default)));
                    if let Some(case) = chosen {
                        let f = self.exec_block(&case.body);
                        if matches!(f, Flow::Continue | Flow::Return) {
                            return f;
                        }
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => loop {
                    match self.exec_block(body) {
                        Flow::Break => break,
                        Flow::Return => return Flow::Return,
                        Flow::Next | Flow::Continue => {}
                    }
                    if self.exec_block(continuing) == Flow::Return {
                        return Flow::Return;
                    }
                    if let Some(cond) = break_if
                        && self.get_val(*cond).as_bool()
                    {
                        break;
                    }
                },
                Statement::Break => return Flow::Break,
                Statement::Continue => return Flow::Continue,
                Statement::Return { .. } => return Flow::Return,
                Statement::Store { pointer, value } => {
                    let v = self.get_val(*value);
                    match self.get_ptr(*pointer) {
                        Ptr::Local(lv) => {
                            self.locals.insert(lv, v);
                        }
                        Ptr::GlobalStorage {
                            binding,
                            index: Some(idx),
                        } => {
                            let buf = self.buffers.get_mut(&binding).unwrap_or_else(|| {
                                panic!("missing storage buffer binding {binding:?}")
                            });
                            buf[idx] = v.as_u32();
                        }
                        other => panic!("unsupported Store target {other:?}"),
                    }
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    result,
                } => {
                    let rhs = self.get_val(*value).as_u32();
                    let Ptr::GlobalStorage {
                        binding,
                        index: Some(idx),
                    } = self.get_ptr(*pointer)
                    else {
                        panic!("atomic requires storage element pointer");
                    };
                    let buf = self.buffers.get_mut(&binding).unwrap();
                    let old = buf[idx];
                    let new = match fun {
                        AtomicFunction::Add => old.wrapping_add(rhs),
                        AtomicFunction::Subtract => old.wrapping_sub(rhs),
                        AtomicFunction::And => old & rhs,
                        AtomicFunction::InclusiveOr => old | rhs,
                        AtomicFunction::ExclusiveOr => old ^ rhs,
                        AtomicFunction::Min => old.min(rhs),
                        AtomicFunction::Max => old.max(rhs),
                        AtomicFunction::Exchange { compare: None } => rhs,
                        other => panic!("unsupported atomic op {other:?}"),
                    };
                    buf[idx] = new;
                    if let Some(res_h) = result {
                        self.expr_vals.insert(*res_h, Val::U32(old));
                    }
                }
                Statement::Call {
                    function,
                    arguments,
                    result,
                } => {
                    let callee = &self.module.functions[*function];
                    let name = callee.name.as_deref().unwrap_or("");
                    if name == "pg6_u32_bits_to_float" {
                        let bits = self.get_val(arguments[0]).as_u32();
                        if let Some(res_h) = result {
                            self.expr_vals.insert(*res_h, Val::F32(f32::from_bits(bits)));
                        }
                    } else {
                        panic!("unsupported Call target in WGSL interpreter: `{name}`");
                    }
                }
                Statement::ControlBarrier(_) | Statement::MemoryBarrier(_) => {}
                other => panic!("unsupported statement in WGSL interpreter: {other:?}"),
            }
        }
        Flow::Next
    }

    fn eval_and_cache(&mut self, h: Handle<Expression>) {
        match &self.func.expressions[h] {
            Expression::LocalVariable(lv) => {
                self.expr_ptrs.insert(h, Ptr::Local(*lv));
            }
            Expression::GlobalVariable(gv) => {
                let g = &self.module.global_variables[*gv];
                let rb = g.binding.as_ref().expect("global must have binding");
                let key = (rb.group, rb.binding);
                match g.space {
                    AddressSpace::Storage { .. } => {
                        self.expr_ptrs.insert(
                            h,
                            Ptr::GlobalStorage {
                                binding: key,
                                index: None,
                            },
                        );
                    }
                    AddressSpace::Uniform => {
                        self.expr_ptrs.insert(
                            h,
                            Ptr::GlobalUniformData {
                                binding: key,
                                vec_index: None,
                            },
                        );
                    }
                    other => panic!("unsupported global address space {other:?}"),
                }
            }
            Expression::AccessIndex { base, index } => {
                if self.is_ptr_expr(*base) {
                    let base_ptr = self.get_ptr(*base);
                    let next_ptr = match base_ptr {
                        Ptr::GlobalUniformData {
                            binding,
                            vec_index: None,
                        } if *index == 0 => Ptr::GlobalUniformData {
                            binding,
                            vec_index: None,
                        },
                        Ptr::GlobalUniformData {
                            binding,
                            vec_index: None,
                        } => Ptr::GlobalUniformData {
                            binding,
                            vec_index: Some(*index as usize),
                        },
                        Ptr::GlobalStorage {
                            binding,
                            index: None,
                        } => Ptr::GlobalStorage {
                            binding,
                            index: Some(*index as usize),
                        },
                        other => panic!("unsupported pointer AccessIndex {other:?}[{index}]"),
                    };
                    self.expr_ptrs.insert(h, next_ptr);
                } else {
                    let v = match self.get_val(*base) {
                        Val::Vec3U(a) => Val::U32(a[*index as usize]),
                        Val::Vec4U(a) => Val::U32(a[*index as usize]),
                        other => panic!("unsupported value AccessIndex {other:?}[{index}]"),
                    };
                    self.expr_vals.insert(h, v);
                }
            }
            Expression::Access { base, index } => {
                let idx = self.get_val(*index).as_u32() as usize;
                if self.is_ptr_expr(*base) {
                    let base_ptr = self.get_ptr(*base);
                    let next_ptr = match base_ptr {
                        Ptr::GlobalStorage { binding, .. } => Ptr::GlobalStorage {
                            binding,
                            index: Some(idx),
                        },
                        Ptr::GlobalUniformData { binding, .. } => Ptr::GlobalUniformData {
                            binding,
                            vec_index: Some(idx),
                        },
                        other => panic!("unsupported pointer Access {other:?}[{idx}]"),
                    };
                    self.expr_ptrs.insert(h, next_ptr);
                } else {
                    let v = match self.get_val(*base) {
                        Val::Vec3U(a) => Val::U32(a[idx]),
                        Val::Vec4U(a) => Val::U32(a[idx]),
                        other => panic!("unsupported value Access {other:?}[{idx}]"),
                    };
                    self.expr_vals.insert(h, v);
                }
            }
            _ => {
                let v = self.compute_val(h);
                self.expr_vals.insert(h, v);
            }
        }
    }

    fn is_ptr_expr(&self, h: Handle<Expression>) -> bool {
        if self.expr_ptrs.contains_key(&h) {
            return true;
        }
        match &self.func.expressions[h] {
            Expression::LocalVariable(_) | Expression::GlobalVariable(_) => true,
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                self.is_ptr_expr(*base)
            }
            _ => false,
        }
    }

    fn get_ptr(&mut self, h: Handle<Expression>) -> Ptr {
        if !self.expr_ptrs.contains_key(&h) {
            self.eval_and_cache(h);
        }
        self.expr_ptrs[&h].clone()
    }

    fn get_val(&mut self, h: Handle<Expression>) -> Val {
        if let Some(v) = self.expr_vals.get(&h) {
            return v.clone();
        }
        let v = self.compute_val(h);
        self.expr_vals.insert(h, v.clone());
        v
    }

    fn compute_val(&mut self, h: Handle<Expression>) -> Val {
        match &self.func.expressions[h] {
            Expression::Literal(lit) => match *lit {
                Literal::U32(v) => Val::U32(v),
                Literal::I32(v) => Val::I32(v),
                Literal::F32(v) => Val::F32(v),
                Literal::Bool(b) => Val::Bool(b),
                other => panic!("unsupported literal {other:?}"),
            },
            Expression::FunctionArgument(idx) => {
                let arg = &self.func.arguments[*idx as usize];
                match &arg.binding {
                    Some(naga::Binding::BuiltIn(BuiltIn::LocalInvocationId)) => {
                        Val::Vec3U(self.local_id)
                    }
                    Some(naga::Binding::BuiltIn(BuiltIn::WorkGroupId)) => {
                        Val::Vec3U(self.workgroup_id)
                    }
                    Some(naga::Binding::BuiltIn(BuiltIn::GlobalInvocationId)) => {
                        Val::Vec3U(self.global_id)
                    }
                    other => panic!("unsupported argument binding {other:?}"),
                }
            }
            Expression::Load { pointer } => match self.get_ptr(*pointer) {
                Ptr::Local(lv) => self.locals[&lv].clone(),
                Ptr::GlobalStorage {
                    binding,
                    index: Some(idx),
                } => Val::U32(self.buffers[&binding][idx]),
                Ptr::GlobalUniformData {
                    binding,
                    vec_index: Some(vi),
                } => {
                    let buf = &self.buffers[&binding];
                    let base = vi * 4;
                    Val::Vec4U([
                        buf.get(base).copied().unwrap_or(0),
                        buf.get(base + 1).copied().unwrap_or(0),
                        buf.get(base + 2).copied().unwrap_or(0),
                        buf.get(base + 3).copied().unwrap_or(0),
                    ])
                }
                other => panic!("unsupported Load pointer {other:?}"),
            },
            Expression::ArrayLength(base) => match self.get_ptr(*base) {
                Ptr::GlobalStorage { binding, .. } => Val::U32(self.buffers[&binding].len() as u32),
                other => panic!("ArrayLength on {other:?}"),
            },
            Expression::Unary { op, expr } => {
                let v = self.get_val(*expr);
                match op {
                    UnaryOperator::LogicalNot => Val::Bool(!v.as_bool()),
                    UnaryOperator::BitwiseNot => Val::U32(!v.as_u32()),
                    UnaryOperator::Negate => match v {
                        Val::I32(x) => Val::I32(x.wrapping_neg()),
                        Val::F32(x) => Val::F32(-x),
                        other => panic!("Negate on {other:?}"),
                    },
                }
            }
            Expression::Binary { op, left, right } => {
                let l = self.get_val(*left);
                let r = self.get_val(*right);
                match (&l, &r) {
                    (Val::U32(a), Val::U32(b)) => match op {
                        BinaryOperator::Add => Val::U32(a.wrapping_add(*b)),
                        BinaryOperator::Subtract => Val::U32(a.wrapping_sub(*b)),
                        BinaryOperator::Multiply => Val::U32(a.wrapping_mul(*b)),
                        BinaryOperator::Divide => Val::U32(if *b == 0 { 0 } else { a / b }),
                        BinaryOperator::Modulo => Val::U32(if *b == 0 { 0 } else { a % b }),
                        BinaryOperator::And => Val::U32(a & b),
                        BinaryOperator::InclusiveOr => Val::U32(a | b),
                        BinaryOperator::ExclusiveOr => Val::U32(a ^ b),
                        BinaryOperator::ShiftLeft => Val::U32(a.wrapping_shl(b & 31)),
                        BinaryOperator::ShiftRight => Val::U32(a.wrapping_shr(b & 31)),
                        BinaryOperator::Equal => Val::Bool(a == b),
                        BinaryOperator::NotEqual => Val::Bool(a != b),
                        BinaryOperator::Less => Val::Bool(a < b),
                        BinaryOperator::LessEqual => Val::Bool(a <= b),
                        BinaryOperator::Greater => Val::Bool(a > b),
                        BinaryOperator::GreaterEqual => Val::Bool(a >= b),
                        other => panic!("unsupported u32 binary op {other:?}"),
                    },
                    (Val::I32(a), Val::I32(b)) => match op {
                        BinaryOperator::Add => Val::I32(a.wrapping_add(*b)),
                        BinaryOperator::Subtract => Val::I32(a.wrapping_sub(*b)),
                        BinaryOperator::Equal => Val::Bool(a == b),
                        BinaryOperator::NotEqual => Val::Bool(a != b),
                        BinaryOperator::Less => Val::Bool(a < b),
                        BinaryOperator::LessEqual => Val::Bool(a <= b),
                        BinaryOperator::Greater => Val::Bool(a > b),
                        BinaryOperator::GreaterEqual => Val::Bool(a >= b),
                        other => panic!("unsupported i32 binary op {other:?}"),
                    },
                    (Val::Bool(a), Val::Bool(b)) => match op {
                        BinaryOperator::LogicalAnd | BinaryOperator::And => Val::Bool(*a && *b),
                        BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr => Val::Bool(*a || *b),
                        BinaryOperator::Equal => Val::Bool(a == b),
                        BinaryOperator::NotEqual => Val::Bool(a != b),
                        other => panic!("unsupported bool binary op {other:?}"),
                    },
                    other => panic!("unsupported binary operands {op:?} {other:?}"),
                }
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let c = self.get_val(*condition).as_bool();
                let a = self.get_val(*accept);
                let r = self.get_val(*reject);
                if c { a } else { r }
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                ..
            } => {
                let a = self.get_val(*arg);
                let b = arg1.map(|h1| self.get_val(h1));
                match (fun, &a, b.as_ref()) {
                    (MathFunction::Min, Val::U32(x), Some(Val::U32(y))) => Val::U32((*x).min(*y)),
                    (MathFunction::Max, Val::U32(x), Some(Val::U32(y))) => Val::U32((*x).max(*y)),
                    other => panic!("unsupported math op {other:?}"),
                }
            }
            Expression::As {
                expr,
                kind,
                convert,
            } => {
                let v = self.get_val(*expr);
                match (kind, convert) {
                    (ScalarKind::Uint, None) => Val::U32(v.as_u32()),
                    (ScalarKind::Sint, None) => Val::I32(v.as_u32() as i32),
                    (ScalarKind::Float, None) => Val::F32(f32::from_bits(v.as_u32())),
                    (ScalarKind::Uint, Some(_)) => Val::U32(match v {
                        Val::I32(x) => x as u32,
                        Val::U32(x) => x,
                        Val::F32(x) => x as u32,
                        Val::Bool(b) => u32::from(b),
                        other => panic!("convert to u32 from {other:?}"),
                    }),
                    (ScalarKind::Sint, Some(_)) => Val::I32(v.as_i32()),
                    (ScalarKind::Float, Some(_)) => Val::F32(v.as_f32()),
                    other => panic!("unsupported As {other:?}"),
                }
            }
            Expression::AccessIndex { base, index } => match self.get_val(*base) {
                Val::Vec3U(a) => Val::U32(a[*index as usize]),
                Val::Vec4U(a) => Val::U32(a[*index as usize]),
                other => panic!("unsupported AccessIndex {other:?}[{index}]"),
            },
            Expression::Access { base, index } => {
                let idx = self.get_val(*index).as_u32() as usize;
                match self.get_val(*base) {
                    Val::Vec3U(a) => Val::U32(a[idx]),
                    Val::Vec4U(a) => Val::U32(a[idx]),
                    other => panic!("unsupported Access {other:?}[{idx}]"),
                }
            }
            other => panic!("unsupported expression in WGSL interpreter: {other:?}"),
        }
    }
}

// ===========================================================================
// Bug 1: Dynamic-offset CBV 256 B wrap feeding loop bounds (`0x1d5ef96dc60f41ea` class)
// ===========================================================================

#[test]
fn s89_standalone_dynamic_s_buffer_load_promotes_to_storage_and_executes_past_256b_loop_bound() {
    // Models the `0x1d5ef96dc60f41ea` compute hang pattern:
    //   - Standalone V# at Table(s5, +0) read with dynamic `s_buffer_load_dword` indexed by
    //     `workgroup_id.x << 2` (s0 << 2), exceeding 256 B at workgroups >= 64.
    //   - Loaded dword drives a `!=` counted loop (`s13 = 0; while (s13 != s12) { s13 += 1; }`).
    //   - Final count is written to UAV buffer at Table(s4, +0x40) at `workgroup_id.x * 4`.
    let mut words = Vec::new();
    // s[10:11] = Table ptr s5 (standalone dynamic CBV), s[12:13] = Table ptr s4 (output UAV)
    words.push(enc_sop1(0x03, 10, 5));
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 4));
    words.push(enc_sop1(0x03, 13, 128));
    // Load standalone V# -> s[16:19] from s5+0, and output UAV V# -> s[20:23] from s4+0x40
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_smem(0x02, 20, 6, 0x7D, 0x40, false, false));
    // s8 = s0 << 2 (workgroup_id.x * 4 bytes)
    words.push(enc_sop2(0x1E, 8, 0, 128 + 2));
    // s24 = dynamic s_buffer_load_dword from s[16:19] at byte offset s8
    words.extend_from_slice(&enc_smem(0x08, 24, 8, 8, 0, false, false));
    // Counted `!=` loop: s25 = 0; while (s25 != s24) { s25 += 1; }
    words.push(enc_sop1(0x03, 25, 128)); // s25 = 0
    words.push(enc_sopc(0x06, 24, 128)); // s_cmp_eq_u32 s24, 0
    let skip_loop_idx = words.len();
    words.push(0); // s_cbranch_scc1 L_DONE
    let loop_head = words.len() * 4;
    words.push(enc_sop2(0x00, 25, 25, 128 + 1)); // s25 += 1
    words.push(enc_sopc(0x07, 25, 24)); // s_cmp_lg_u32 s25, s24
    let back_idx = words.len();
    words.push(enc_sopp(0x05, branch_simm(back_idx * 4, loop_head))); // s_cbranch_scc1 loop_head
    let done_off = words.len() * 4;
    words[skip_loop_idx] = enc_sopp(0x05, branch_simm(skip_loop_idx * 4, done_off));
    // Store s25 into UAV at byte offset s8
    words.push(enc_vop1(0x01, 4, 25)); // v4 = s25
    words.push(enc_vop1(0x01, 3, 8)); // v3 = s8
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 5, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert_eq!(out.binding_pack.uniform_promoted_to_storage, 1);
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "standalone dynamic s_buffer_load must NOT wrap at 256 B:\n{}",
        out.wgsl
    );

    let cb_binding = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: 0,
                })
        })
        .expect("expected promoted Table(s5, 0) binding");
    assert_eq!(cb_binding.kind, "read-only-storage");
    assert_eq!(cb_binding.name, "cb_buf0");
    assert_eq!(cb_binding.min_binding_size_bytes, None);

    let uav_binding = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x40,
                })
        })
        .expect("expected Table(s4, 0x40) UAV binding");
    assert_eq!(uav_binding.kind, "storage");

    let module = parse_and_validate_wgsl(&out);

    // Execute via WGSL interpreter across workgroups < 64, >= 64 (past 256 B!), and OOB:
    // Put a poison loop bound `999` at dword 0 so any 256 B wrap at wg=64 would immediately fail.
    let mut input = vec![0u32; 100];
    input[0] = 999;
    input[1] = 7;
    input[63] = 4;
    input[64] = 3;
    input[65] = 5;
    input[95] = 2;

    for &(wg_x, expected) in &[(1u32, 7u32), (63, 4), (64, 3), (65, 5), (95, 2), (112, 0)] {
        let mut bufs = BTreeMap::new();
        bufs.insert((cb_binding.group, cb_binding.binding), input.clone());
        bufs.insert((uav_binding.group, uav_binding.binding), vec![0xFFFF_FFFFu32; 128]);
        let (after, steps) = ComputeInterp::run_single_invocation(&module, bufs, [wg_x, 0, 0], [0, 0, 0]);
        let got = after[&(uav_binding.group, uav_binding.binding)][wg_x as usize];
        assert_eq!(
            got, expected,
            "wg_x={wg_x}: expected loop count {expected}, got {got} (steps={steps})"
        );
    }
}

#[test]
fn s89_dynamic_s_buffer_load_at_16_storage_ceiling_uses_oob_zero_not_modulo_wrap_and_executes() {
    // 15 live writable storage buffers + 2 standalone dynamic `s_buffer_load_dword` CBVs:
    //   - 1st promotes to `cb_buf0` (reaching the 16-storage-buffer D3D12 ceiling).
    //   - 2nd MUST stay `var<uniform>` `cb0` (256 B = 64 dwords), and MUST use RDNA2 V# OOB-zero
    //     bounds checking (`< 64u` + `select(0u, ...)`) instead of wrapping modulo 64!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4)); // Table ptr s4
    words.push(enc_sop1(0x03, 11, 128));
    // s8 = workgroup_id.x << 2
    words.push(enc_sop2(0x1E, 8, 0, 128 + 2));
    // 2 standalone dynamic CBVs at s4+0 and s4+32
    for i in 0..2i32 {
        words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 28 + i as u8, 8, 8, 0, false, false));
    }
    // v4 = s29 (loaded from the 2nd dynamic CBV that stayed `var<uniform>` `cb0`)
    words.push(enc_sop2(0x00, 30, 28, 29));
    words.push(enc_vop1(0x01, 4, 29));
    words.push(enc_vop1(0x01, 5, 30));
    // 15 live writable storage buffers at s4+0x100..+0x2C0
    for i in 0..15i32 {
        words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 0x100 + i * 32, false, false));
        let vdata = if i == 0 { 4 } else { 5 };
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, vdata, 5, 128));
    }
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);

    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must stay within D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.storage_buffers, WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE);
    assert_eq!(audit.counts.uniform_buffers, 1);
    assert_eq!(out.binding_pack.uniform_promoted_to_storage, 1);
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "even fixed-size uniform s_buffer_load fallback must NOT wrap modulo 64:\n{}",
        out.wgsl
    );

    let module = parse_and_validate_wgsl(&out);

    let cb_uniform = out.bindings.iter().find(|b| b.kind == "uniform").unwrap();
    let cb_promoted = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .unwrap();
    let uav0 = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x100,
                })
        })
        .unwrap();

    let mut uniform_data = vec![0u32; 64];
    uniform_data[0] = 0xDEAD_BEEF; // Poison dword 0: would leak on modulo-64 wrap!
    uniform_data[5] = 0x1234_5678;

    let make_bufs = || {
        let mut bufs = BTreeMap::new();
        for b in &out.bindings {
            if b.group == cb_uniform.group && b.binding == cb_uniform.binding {
                bufs.insert((b.group, b.binding), uniform_data.clone());
            } else if b.group == cb_promoted.group && b.binding == cb_promoted.binding {
                bufs.insert((b.group, b.binding), vec![11u32; 128]);
            } else {
                bufs.insert((b.group, b.binding), vec![0xAAAA_AAAAu32; 4]);
            }
        }
        bufs
    };

    // In-bounds dynamic word 5 -> reads exact value 0x1234_5678.
    let (after_ib, _) = ComputeInterp::run_single_invocation(&module, make_bufs(), [5, 0, 0], [0, 0, 0]);
    assert_eq!(after_ib[&(uav0.group, uav0.binding)][0], 0x1234_5678);

    // Out-of-bounds dynamic word 64 (and 128) -> returns 0u (NEVER 0xDEAD_BEEF from wrapping!).
    for oob_wg in [64u32, 128u32] {
        let (after_oob, _) =
            ComputeInterp::run_single_invocation(&module, make_bufs(), [oob_wg, 0, 0], [0, 0, 0]);
        assert_eq!(
            after_oob[&(uav0.group, uav0.binding)][0],
            0,
            "OOB dynamic s_buffer_load at wg={oob_wg} must return 0u, never wrap to dword 0"
        );
    }
}

#[test]
fn s89_mixed_static_dynamic_shared_compute_uav_merges_and_guards_root_sload_and_fragment() {
    // Part A: Compute shader with:
    //   1. Shared UAV at Table(s4, 0x20) having BOTH static and dynamic s_buffer_load* -> merges
    //      into the single `storage` binding (`cbv_merged_into_storage == 1`), no aliasing uniform.
    //   2. Standalone dynamic s_buffer_load* at Table(s4, 0x40) -> promotes to `cb_buf0`.
    //   3. Standalone static s_buffer_load* at Table(s4, 0x60) -> stays `uniform` `cb0` (no collision).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop2(0x1E, 8, 0, 128 + 2)); // s8 = wg_x << 2
    // Shared UAV V# at s4+0x20
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x20, false, false));
    words.extend_from_slice(&enc_smem(0x08, 24, 8, 0x7D, 0, false, false)); // static
    words.extend_from_slice(&enc_smem(0x08, 25, 8, 8, 64, false, false)); // dynamic
    // Standalone dynamic CBV at s4+0x40
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_smem(0x08, 26, 10, 8, 0, false, false)); // dynamic
    // Standalone static CBV at s4+0x60
    words.extend_from_slice(&enc_smem(0x02, 28, 5, 0x7D, 0x60, false, false));
    words.extend_from_slice(&enc_smem(0x08, 27, 14, 0x7D, 0, false, false)); // static
    // Combine and write to shared UAV s[16:19]
    words.push(enc_sop2(0x00, 24, 24, 25));
    words.push(enc_sop2(0x00, 24, 24, 26));
    words.push(enc_sop2(0x00, 24, 24, 27));
    words.push(enc_vop1(0x01, 4, 24));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 4, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert_eq!(out.binding_pack.cbv_merged_into_storage, 1);
    assert_eq!(out.binding_pack.uniform_promoted_to_storage, 1);
    assert_eq!(out.bindings.iter().filter(|b| b.kind == "uniform").count(), 1);
    assert_eq!(out.bindings.iter().filter(|b| b.kind == "read-only-storage").count(), 1);
    assert_eq!(out.bindings.iter().filter(|b| b.kind == "storage").count(), 1);
    let _ = parse_and_validate_wgsl(&out);

    // Part B: Dynamic `s_load_dwordx4` (`has_buffer_load == false`) on RootDescriptor(s7) stays `uniform`.
    let mut words_sload = Vec::new();
    words_sload.push(enc_sop1(0x03, 18, 7));
    words_sload.push(enc_sop1(0x03, 19, 128));
    words_sload.extend_from_slice(&enc_smem(0x02, 24, 9, 9, 0, false, false));
    words_sload.push(enc_vop1(0x01, 4, 24));
    words_sload.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0, false, false));
    words_sload.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 5, 128));
    words_sload.push(enc_sopp(0x01, 0));

    let out_sload = translate_stage(&words_sload, Rdna2StageOverride::Compute);
    assert_eq!(out_sload.unsupported_op_count, 0);
    let s7_b = out_sload
        .bindings
        .iter()
        .find(|b| matches!(b.source, Some(WgslBindingSource::RootDescriptor { user_sgpr: 7, .. })))
        .expect("expected RootDescriptor(s7)");
    assert_eq!(s7_b.kind, "uniform");
    let _ = parse_and_validate_wgsl(&out_sload);

    // Part C: Reflected fragment dynamic `s_buffer_load_dword` promotes cleanly to `read-only-storage`.
    let mut words_fs = Vec::new();
    words_fs.push(enc_sop1(0x03, 10, 16));
    words_fs.push(enc_sop1(0x03, 11, 128));
    words_fs.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 64, false, false));
    words_fs.push(enc_sop1(0x03, 24, 128 + 32));
    words_fs.extend_from_slice(&enc_smem(0x08, 12, 10, 24, 300, false, false));
    words_fs.push(enc_vop1(0x01, 0, 12));
    words_fs.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 0, 0, 0]));
    words_fs.push(enc_sopp(0x01, 0));

    let out_fs = translate_stage(&words_fs, Rdna2StageOverride::Pixel);
    assert_eq!(out_fs.stage, ShaderStage::Fragment);
    assert_eq!(out_fs.bindings.len(), 1);
    assert_eq!(out_fs.bindings[0].kind, "read-only-storage");
    assert_eq!(out_fs.bindings[0].min_binding_size_bytes, None);
    assert!(!out_fs.wgsl.contains("% 64u") && !out_fs.wgsl.contains("& 63u"));
    let _ = parse_and_validate_wgsl(&out_fs);
}

// ===========================================================================
// Bug 2: `b6` per-instance buffer writer origin-resolution gaps
// ===========================================================================

#[test]
fn s89_compute_root_vsharp_lshl_add_pack_ll_dynamic_or_and_setreg_resolve_zero_unresolved() {
    // Exercises 5 distinct RDNA2 compute origin-propagation fixes in a single b6-writer shader:
    //   1. `s_setreg_imm32_b32` (SOPK 0x13) with `sdst = 4` must NOT clobber table SGPR `s4`.
    //   2. Root SRV V# from s[6:7] with `s_lshl4_add_u32` dynamic base offset + `s_pack_ll_b32_b16`
    //      word-1 stride pack -> resolves to `RootDescriptor(s6)`.
    //   3. Table SRV V# at s4+0x20 with `s_lshl2_add_u32` dynamic base offset + dynamic `s_or_b32`
    //      word-1 stride patch -> resolves to `Table(s4, 0x20)`.
    //   4. 64-bit Root CBV s[8:9] dynamically offset via `s_lshl4_add_u32` + `s_addc_u32` ->
    //      `s_load_dwordx4` resolves to `RootDescriptor(s8)`.
    //   5. 2-level Table CBV pointer loaded from s4+0x40, dynamically offset via `s_add_u32` +
    //      `s_addc_u32` -> `s_load_dwordx4` resolves to `Table(s4, 0x40)` (suppressing outer load).
    let mut words = Vec::new();
    // 1) s_setreg_imm32_b32 (SOPK 0x13, sdst=4, simm16=0x0001) + 32-bit literal payload
    words.push(enc_sopk(0x13, 4, 0x0001));
    words.push(0x0000_0003);
    // Table pointer s[10:11] = (s4, 0)
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));

    // 2) Root SRV V# in s[12:15] from s[6:7] via s_lshl4_add_u32 + s_pack_ll_b32_b16 (stride=16)
    words.push(enc_sop2(0x31, 12, 0, 6)); // s_lshl4_add_u32 s12, s0, s6
    words.push(enc_sop2(0x04, 13, 7, 128)); // s_addc_u32 s13, s7, 0
    words.push(enc_sop2(0x32, 13, 13, 128 + 16)); // s_pack_ll_b32_b16 s13, s13, 16
    words.push(enc_sop1(0x03, 14, 193)); // num_records = -1
    words.push(enc_sop1(0x03, 15, 0xFF)); // rsrc3 = 0x31014000
    words.push(0x3101_4000);
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, false, 0, 4, 3, 128)); // buffer_load_dword v4

    // 3) Table SRV V# in s[16:19] from s4+0x20 via s_lshl2_add_u32 + dynamic s_or_b32 on w1
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x20, false, false));
    words.push(enc_sop2(0x2F, 16, 0, 16)); // s_lshl2_add_u32 s16, s0, s16
    words.push(enc_sop2(0x04, 17, 17, 128)); // s_addc_u32 s17, s17, 0
    words.push(enc_sop2(0x10, 17, 17, 1)); // s_or_b32 s17, s17, s1 (dynamic stride bits)
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, false, 0, 5, 4, 128)); // buffer_load_dword v5

    // 4) Dynamic-offset 64-bit Root CBV s[8:9] -> s[20:21] -> s_load_dwordx4 s[24:27]
    words.push(enc_sop2(0x31, 20, 0, 8)); // s_lshl4_add_u32 s20, s0, s8
    words.push(enc_sop2(0x04, 21, 9, 128)); // s_addc_u32 s21, s9, 0
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0, false, false));

    // 5) 2-level Table CBV pointer at s4+0x40 -> s[22:23], dynamic offset -> s_load_dwordx4 s[28:31]
    words.extend_from_slice(&enc_smem(0x01, 22, 5, 0x7D, 0x40, false, false));
    words.push(enc_sop2(0x00, 22, 22, 0)); // s_add_u32 s22, s22, s0
    words.push(enc_sop2(0x04, 23, 23, 128)); // s_addc_u32 s23, s23, 0
    words.extend_from_slice(&enc_smem(0x02, 28, 11, 0x7D, 0, false, false));

    // Combine all loaded values and write to output UAV (b6) at s4+0x60
    words.push(enc_vop2(0x25, 4, 256 + 4, 5)); // v4 += v5
    words.push(enc_vop2(0x25, 4, 24, 4)); // v4 += s24
    words.push(enc_vop2(0x25, 4, 28, 4)); // v4 += s28
    words.extend_from_slice(&enc_smem(0x02, 32, 5, 0x7D, 0x60, false, false));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 8, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    // `s_setreg_imm32_b32` (SOPK 0x13) is a hardware mode-register write (1 unsupported op) that
    // must NOT clobber user-data SGPR `s4` in origin analysis.
    assert!(out.unsupported_op_count <= 1, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must resolve (ZERO unresolved): {:?}",
        out.bindings
    );

    let expected_sources = [
        ("read-only-storage", WgslBindingSource::RootDescriptor { user_sgpr: 6, table_byte_offset: None }),
        ("read-only-storage", WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x20 }),
        ("uniform", WgslBindingSource::RootDescriptor { user_sgpr: 8, table_byte_offset: None }),
        ("uniform", WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x40 }),
        ("storage", WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x60 }),
    ];
    for (kind, src) in expected_sources {
        assert!(
            out.bindings.iter().any(|b| b.kind == kind && b.source == Some(src)),
            "missing expected ({kind}, {src:?}) in {:?}",
            out.bindings
        );
    }

    // Confirm v3 sidecar emits 0 unresolved bindings.
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x0993_5ba5_c865_5c5d,
            stage: ShaderStage::Compute,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: out.binding_summary.vertex_input_mode.as_str(),
            vs_outputs: &out.vs_outputs,
            ps_inputs: &out.ps_inputs,
            mesh_output: out.mesh_output,
            rt_arena: out.rt_arena,
            rect_list_expanded: out.rect_list_expanded,
            ro_pack: out.ro_pack.as_ref(),
            st_spill: out.st_spill.as_ref(),
        }],
        &SidecarBuildOptions::default(),
    );
    assert_eq!(sidecar.census.unresolved_bindings, 0);
    assert_eq!(sidecar.stages.len(), 1);
    let _ = parse_and_validate_wgsl(&out);
}

#[test]
fn s89_execz_guarded_heap_desc_split_tsharp_addr_offset_cbv_and_v_cndmask_resolve_cleanly() {
    // Exercises:
    //   1. TableDesc CBV V# (s4+0x20) with constant `addr_offset` (+0x40) -> `s_buffer_load_dword`
    //      at +0x10 yields `CbvDword(Table(4, 0x20), byte_offset: 0x50)` -> split 8-dword T# load
    //      at offset 0 and offset 16 -> `image_load` resolves cleanly with zero leaked CBV.
    //   2. `s_cbranch_execz` bypass merge around a `CbvIndexedHeapDesc` load into a scratch SGPR
    //      that previously held `Unknown` -> resolves to `CbvIndexedResourceHeap`, not `unresolved`.
    //   3. `v_cndmask_b32` selecting between `0` and `CbvDword` -> `v_readfirstlane_b32` ->
    //      `s_lshl_b32` -> `s_load_dwordx4` -> `buffer_load_dword` resolves to `CbvIndexedResourceHeap`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4)); // Table ptr s4
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 6)); // ResourceHeap base s6
    words.push(enc_sop1(0x03, 13, 128));

    // 1) CBV V# at s4+0x20 with constant addr_offset +0x40 -> s_buffer_load_dword at +0x10 (total 0x50)
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x20, false, false));
    words.push(enc_sop2(0x00, 16, 16, 128 + 64)); // addr_offset = +64 (0x40)
    words.push(enc_sop2(0x04, 17, 17, 128));
    words.extend_from_slice(&enc_smem(0x08, 24, 8, 0x7D, 0x10, false, false)); // CbvDword @ 0x50
    words.push(enc_sop2(0x1E, 25, 24, 128 + 5)); // s25 = idx << 5 (32B stride)
    words.push(enc_sop2(0x00, 26, 12, 25)); // CbvIndexedHeapPtr
    words.push(enc_sop2(0x04, 27, 13, 128));
    // Split 8-dword T# load: offset 0 -> s[32:35], offset 16 -> s[36:39]
    words.extend_from_slice(&enc_smem(0x02, 32, 13, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_smem(0x02, 36, 13, 0x7D, 16, false, false));
    // Patch word 0 of T# so recovery must also rely on upper words (including +16 half!)
    words.push(enc_sop2(0x00, 32, 32, 0));
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 8, 0)); // image_load v[4:7], T#=s[32:39]

    // 2) `s_cbranch_execz` merge around a `CbvIndexedHeapDesc` V# load into dirty scratch s[40:43]
    words.push(enc_sop2(0x00, 40, 0, 1)); // dirty s40 = Unknown before branch!
    // Produce a live per-lane `vcc` predicate (`v0 != 0`) so `s_and_saveexec_b32` does not
    // statically fold `exec_mask = 0u` and dead-branch-eliminate the exec-gated `buffer_load_dword`s.
    words.push((0b0111_110u32 << 25) | (0x85u32 << 17) | (0u32 << 9) | 128u32); // v_cmp_ne_i32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 44, 106)); // s_and_saveexec_b32 s44, vcc_lo
    let execz_idx = words.len();
    words.push(0); // s_cbranch_execz L_MERGE
    words.extend_from_slice(&enc_smem(0x08, 45, 8, 0x7D, 0x20, false, false)); // CbvDword @ 0x60
    words.push(enc_sop2(0x1E, 45, 45, 128 + 5));
    words.extend_from_slice(&enc_smem(0x02, 40, 6, 45, 0, false, false)); // CbvIndexedHeapDesc -> s[40:43]
    let merge_off = words.len() * 4;
    words[execz_idx] = enc_sopp(0x08, branch_simm(execz_idx * 4, merge_off));
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, false, 0, 8, 10, 128)); // buffer_load_dword s[40:43]

    // 3) `v_cndmask_b32` selecting between 0 and CbvDword (@ 0x70) -> v_readfirstlane_b32 -> V#
    words.extend_from_slice(&enc_smem(0x08, 46, 8, 0x7D, 0x30, false, false)); // CbvDword @ 0x70
    words.push(enc_vop1(0x01, 9, 46)); // v9 = s46
    words.push(enc_vop2(0x01, 10, 128, 9)); // v_cndmask_b32 v10, 0, v9 (preserves CbvDword!)
    words.push(enc_vop1(0x02, 47, 256 + 10)); // v_readfirstlane_b32 s47, v10
    words.push(enc_sop2(0x1E, 47, 47, 128 + 5));
    words.extend_from_slice(&enc_smem(0x02, 48, 6, 47, 0, false, false)); // V# -> s[48:51]
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, false, 0, 11, 12, 128));

    // Combine & store to UAV at s4+0x80
    words.push(enc_vop2(0x25, 4, 256 + 4, 8));
    words.push(enc_vop2(0x25, 4, 256 + 4, 11));
    words.extend_from_slice(&enc_smem(0x02, 52, 5, 0x7D, 0x80, false, false));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 13, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "all bindings must resolve with zero leaked CBVs or unresolved entries: {:?}",
        out.bindings
    );

    let mk_cbv_heap = |off: u32| {
        WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x20,
            },
            byte_offset: off,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        })
    };
    assert!(out.bindings.iter().any(|b| b.kind == "texture_2d" && b.source == Some(mk_cbv_heap(0x50))));
    assert!(out.bindings.iter().any(|b| b.kind == "read-only-storage" && b.source == Some(mk_cbv_heap(0x60))));
    assert!(out.bindings.iter().any(|b| b.kind == "read-only-storage" && b.source == Some(mk_cbv_heap(0x70))));
    let _ = parse_and_validate_wgsl(&out);

    // Negative soundness guard: dynamically-offset 32-bit descriptor-table pointer (s_hi = 0)
    // loading an unknown V# MUST NOT fabricate `Table(s4, 0)` or `RootDescriptor(s4)`!
    let mut neg = Vec::new();
    neg.push(enc_sop2(0x00, 10, 4, 0)); // s10 = s4 + s0 (unknown dynamic table offset)
    neg.push(enc_sop1(0x03, 11, 128)); // s11 = 0 (32-bit table ptr, NOT 64-bit Root CBV!)
    neg.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0, false, false)); // V# -> s[16:19]
    neg.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, false, 0, 4, 4, 128));
    neg.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x40, false, false)); // s4+0x40 UAV
    neg.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 5, 128));
    neg.push(enc_sopp(0x01, 0));

    let neg_out = translate_stage(&neg, Rdna2StageOverride::Compute);
    assert_eq!(neg_out.unsupported_op_count, 0);
    let neg_srv = neg_out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .expect("expected read-only-storage binding");
    assert_eq!(
        neg_srv.source, None,
        "unknown dynamic table offset must NEVER fabricate a static table/root source: {:?}",
        neg_out.bindings
    );
    let _ = parse_and_validate_wgsl(&neg_out);
}

#[test]
fn s89_bounded_cbv_heap_uav_buf_add_ptr_and_switch_executes_bit_exact() {
    // Compute shader writing to a bounded CBV-indexed heap UAV buffer (`idx < 3`):
    //   - `s_cmp_lt_u32 s0, 3; s_cbranch_scc0 EXIT`
    //   - `s_lshl2_add_u32 s24, s0, 0x10` -> `BoundedByteOffset(s0, +0x10, max=3)`
    //   - `s_buffer_load_dword s25, s[16:19], s24` (from Table(s4, 0x20)) -> `BoundedCbvDword`
    //   - `s_lshl_b32 s25, s25, 5` -> `BoundedScaledCbvDword`
    //   - `s_add_u32 s26, s6, s25; s_addc_u32 s27, 0, 0` -> `BoundedCbvIndexedHeapPtr`
    //   - `s_load_dwordx4 s[32:35], s[26:27], 0` -> `BoundedCbvIndexedHeapDesc`
    //   - Patch word 0 (`s_add_u32 s32, s32, s1`) -> exercises `resolve_vsharp_origin` recovery!
    //   - `buffer_store_dword` + `buffer_atomic_add` into the selected heap UAV buffer.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4)); // Table ptr s4
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 6)); // ResourceHeap base s6
    words.push(enc_sop1(0x03, 13, 128));
    // CBV V# at s4+0x20
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x20, false, false));
    // Guard: s0 < 3 (workgroup_id.x < 3)
    words.push(enc_sopc(0x0A, 0, 128 + 3));
    let exit_br = words.len();
    words.push(0); // s_cbranch_scc0 EXIT
    // s24 = (s0 << 2) + 0x10
    words.push(enc_sop2(0x2F, 24, 0, 128 + 16));
    // s25 = cbv[s24]
    words.extend_from_slice(&enc_smem(0x08, 25, 8, 24, 0, false, false));
    // s25 <<= 5
    words.push(enc_sop2(0x1E, 25, 25, 128 + 5));
    // Pointer add: s[26:27] = s[12:13] + s25 (BoundedCbvIndexedHeapPtr!)
    words.push(enc_sop2(0x00, 26, 12, 25));
    words.push(enc_sop2(0x04, 27, 13, 128));
    // Load V# -> s[32:35]
    words.extend_from_slice(&enc_smem(0x02, 32, 13, 0x7D, 0, false, false));
    // Dynamically offset word 0 to verify `resolve_vsharp_origin` recovers BoundedCbvIndexedHeapDesc
    words.push(enc_sop2(0x00, 32, 32, 1));
    // Store 0x55 at dword 0 and atomic-add 7 at dword 1 of the chosen UAV buffer
    words.push(enc_vop1(0x01, 4, 0xFF));
    words.push(0x0000_0055);
    words.push(enc_vop1(0x01, 3, 128)); // byte offset 0
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 8, 128));
    words.push(enc_vop1(0x01, 5, 128 + 7)); // atomic add value 7
    words.push(enc_vop1(0x01, 6, 128 + 4)); // byte offset 4 (dword 1)
    words.extend_from_slice(&enc_mubuf(0x32, 0, true, false, false, 6, 5, 8, 128));
    let exit_off = words.len() * 4;
    words[exit_br] = enc_sopp(0x04, branch_simm(exit_br * 4, exit_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "bounded UAV buffer switch must have zero unresolved bindings: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("switch"),
        "expected switch dispatch for bounded UAV buffers:\n{}",
        out.wgsl
    );

    let uavs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "storage").collect();
    assert_eq!(uavs.len(), 3, "expected 3 bounded UAV buffers: {:?}", out.bindings);
    for (k, uav) in uavs.iter().enumerate() {
        assert_eq!(
            uav.source,
            Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x20,
                },
                byte_offset: 0x10 + (k as u32) * 4,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: None,
            }))
        );
    }

    let module = parse_and_validate_wgsl(&out);

    // Execute via WGSL interpreter for wg_x = 0, 1, 2 and confirm each writes ONLY its own UAV!
    for target_idx in 0..3u32 {
        let mut bufs = BTreeMap::new();
        for b in &out.bindings {
            bufs.insert((b.group, b.binding), vec![0u32; 16]);
        }
        let (after, _) =
            ComputeInterp::run_single_invocation(&module, bufs, [target_idx, 0, 0], [0, 0, 0]);
        for (k, uav) in uavs.iter().enumerate() {
            let data = &after[&(uav.group, uav.binding)];
            if k == target_idx as usize {
                assert_eq!(data[0], 0x55, "target UAV {k} dword 0 mismatch");
                assert_eq!(data[1], 7, "target UAV {k} dword 1 atomic add mismatch");
            } else {
                assert_eq!(data[0], 0, "non-target UAV {k} must stay untouched");
                assert_eq!(data[1], 0, "non-target UAV {k} must stay untouched");
            }
        }
    }
}

#[test]
fn s89_nested_dynamic_cbv_loops_share_budget_and_guard_32bit_offset_overflow() {
    // End-to-end synthetic reproduction of the `0x1d5ef96dc60f41ea` two-level dynamic-CBV
    // nested `!=` loop pattern:
    //   1. `cb_buf0` @ Table(s5, +0): workgroup-indexed dynamic `s_buffer_load_dword` -> byte offset `s8`.
    //   2. `cb_buf1` @ Table(s4, +0x20): dynamic `s_buffer_load_dwordx2` at `s8 + 60` -> `(outer, inner)`.
    //      (Tests both normal offsets > 256 B AND sentinel `s8 = 0xFFFF_FFFC` + `60` 32-bit wrap!)
    //   3. Depth-2 nested `!=` counted loops (`outer` x `inner`) incrementing `s28` and writing
    //      the total inner-body count to `uav_buf0` @ Table(s4, +0x40)[0].
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 5)); // s[10:11] = Table ptr s5
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 4)); // s[12:13] = Table ptr s4
    words.push(enc_sop1(0x03, 13, 128));
    // Load V# descriptors: s[16:19] = Table(s5, +0), s[20:23] = Table(s4, +0x20), s[24:27] = Table(s4, +0x40)
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_smem(0x02, 20, 6, 0x7D, 0x20, false, false));
    words.extend_from_slice(&enc_smem(0x02, 24, 6, 0x7D, 0x40, false, false));
    // s8 = workgroup_id.x << 2 -> load byte offset from s[16:19]
    words.push(enc_sop2(0x1E, 8, 0, 128 + 2));
    words.extend_from_slice(&enc_smem(0x08, 8, 8, 8, 0, false, false)); // s8 = cb_buf0[wg_x]
    // Load (outer=s30, inner=s31) from s[20:23] at dynamic `s8 + 60`
    words.extend_from_slice(&enc_smem(0x09, 30, 10, 8, 60, false, false));
    // s28 = 0 (total inner-loop iterations), s32 = 0 (outer counter)
    words.push(enc_sop1(0x03, 28, 128));
    words.push(enc_sop1(0x03, 32, 128));
    // Guard outer != 0 and inner != 0
    words.push(enc_sopc(0x06, 30, 128));
    let skip_outer = words.len();
    words.push(0); // s_cbranch_scc1 EXIT
    words.push(enc_sopc(0x06, 31, 128));
    let skip_inner = words.len();
    words.push(0); // s_cbranch_scc1 EXIT

    let outer_pc = words.len() * 4;
    words.push(enc_sop1(0x03, 33, 128)); // s33 = 0 (inner counter)
    let inner_pc = words.len() * 4;
    words.push(enc_sop2(0x00, 28, 28, 129)); // s28 += 1
    words.push(enc_sop2(0x00, 33, 33, 129)); // s33 += 1
    words.push(enc_sopc(0x00, 33, 31)); // s_cmp_eq_i32 s33, s31
    let inner_latch = words.len() * 4;
    words.push(enc_sopp(0x04, branch_simm(inner_latch, inner_pc))); // s_cbranch_scc0 INNER
    words.push(enc_sop2(0x00, 32, 32, 129)); // s32 += 1
    words.push(enc_sopc(0x00, 32, 30)); // s_cmp_eq_i32 s32, s30
    let outer_latch = words.len() * 4;
    words.push(enc_sopp(0x04, branch_simm(outer_latch, outer_pc))); // s_cbranch_scc0 OUTER

    let exit_pc = words.len() * 4;
    words[skip_outer] = enc_sopp(0x05, branch_simm(skip_outer * 4, exit_pc));
    words[skip_inner] = enc_sopp(0x05, branch_simm(skip_inner * 4, exit_pc));
    words.push(enc_vop1(0x01, 4, 28)); // v4 = s28
    words.push(enc_vop1(0x01, 3, 128)); // v3 = 0
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 6, 128)); // uav[0] = v4
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "must not emit 256 B modulo wrap:\n{}",
        out.wgsl
    );
    assert_eq!(out.wgsl.matches("loop {").count(), 2, "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("_pg6_loop1"), "nested loops must share one budget:\n{}", out.wgsl);

    let module = parse_and_validate_wgsl(&out);
    let idx_cb = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: 0,
                })
        })
        .expect("cb_buf0");
    let rec_cb = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x20,
                })
        })
        .expect("cb_buf1");
    let uav = out
        .bindings
        .iter()
        .find(|b| b.kind == "storage")
        .expect("output UAV");

    // Case 1: Normal bounds loaded from workgroup_id.x = 80 (byte offset 320 > 256 B!)
    let mut idx_data = vec![0u32; 96];
    idx_data[80] = 320; // byte offset 320 -> +60 = 380 -> dword 95
    let mut rec_data = vec![0u32; 128];
    rec_data[14] = 9999; // trap value at wrapped dword 14 (56 >> 2)
    rec_data[15] = 9999;
    rec_data[95] = 5; // outer = 5
    rec_data[96] = 6; // inner = 6
    let mut bufs = BTreeMap::new();
    bufs.insert((idx_cb.group, idx_cb.binding), idx_data.clone());
    bufs.insert((rec_cb.group, rec_cb.binding), rec_data.clone());
    bufs.insert((uav.group, uav.binding), vec![0xDEAD; 4]);
    let (after, _) = ComputeInterp::run_single_invocation(&module, bufs, [80, 0, 0], [0, 0, 0]);
    assert_eq!(
        after[&(uav.group, uav.binding)][0], 30,
        "valid nested loop bounds past 256 B must run bit-exact 5 * 6 = 30"
    );

    // Case 2: Sentinel `s8 = 0xFFFF_FFFC` (`-4`) + imm `60` wraps 32-bit unsigned to `56` (dword 14).
    // Must be caught as OOB (returning 0u -> 0 iterations), NOT reading trap values at dword 14!
    idx_data[81] = 0xFFFF_FFFC;
    let mut bufs2 = BTreeMap::new();
    bufs2.insert((idx_cb.group, idx_cb.binding), idx_data.clone());
    bufs2.insert((rec_cb.group, rec_cb.binding), rec_data.clone());
    bufs2.insert((uav.group, uav.binding), vec![0xDEAD; 4]);
    let (after2, _) = ComputeInterp::run_single_invocation(&module, bufs2, [81, 0, 0], [0, 0, 0]);
    assert_eq!(
        after2[&(uav.group, uav.binding)][0], 0,
        "32-bit unsigned offset overflow must return 0u OOB instead of wrapping to dword 14"
    );

    // Case 3: Corrupted / huge nested bounds (outer = 2000, inner = 2000 => 4,000,000 iterations
    // without a shared budget, or 4.29B for 65536 x 65536). With the shared 65,536-step budget,
    // total outer + inner iterations MUST halt strictly within 65,536!
    idx_data[82] = 320;
    rec_data[95] = 2000;
    rec_data[96] = 2000;
    let mut bufs3 = BTreeMap::new();
    bufs3.insert((idx_cb.group, idx_cb.binding), idx_data);
    bufs3.insert((rec_cb.group, rec_cb.binding), rec_data);
    bufs3.insert((uav.group, uav.binding), vec![0xDEAD; 4]);
    let (after3, _) = ComputeInterp::run_single_invocation_with_step_limit(
        &module,
        bufs3,
        [82, 0, 0],
        [0, 0, 0],
        2_000_000,
    );
    let inner_count = after3[&(uav.group, uav.binding)][0];
    assert!(
        inner_count > 0 && inner_count < 65_536,
        "shared nested-loop budget must cap 2000x2000 strictly below 65,536 inner iterations (got {inner_count})"
    );
}

#[test]
fn s89_dynamic_s_load_uniform_cbv_returns_zero_oob_without_256b_modulo_wrap() {
    // Reproduces the `0x07e8dcfdd420edb4` `cb3_` pattern: dynamic-offset `s_load_dwordx4` from a
    // 64-bit RootDescriptor `var<uniform>` CBV (`user_sgpr: 7`, 256 B = 64 dwords).
    // Previously `translate_smem` emitted `raw_word % 64u` (`& 63u`), aliasing OOB offsets >= 256 B
    // onto dword 0..63 instead of returning `0u`.
    let mut words = Vec::new();
    // s[10:11] = Table(s4, +0x40) for output UAV V# in s[20:23]
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 0x40, false, false));
    // s[14:15] = RootDescriptor CBV pointer from user_sgpr s7 (low=s7, high=0)
    words.push(enc_sop1(0x03, 14, 7));
    words.push(enc_sop1(0x03, 15, 128));
    // Dynamic byte offset s8 = workgroup_id.x << 2
    words.push(enc_sop2(0x1E, 8, 0, 128 + 2));
    // Dynamic `s_load_dwordx4` (op 0x02) from RootDescriptor s[14:15] at dynamic `s8 + 16`
    words.extend_from_slice(&enc_smem(0x02, 24, 7, 8, 16, false, false));
    // Store loaded s[24:27] to output UAV dwords 0..3
    words.push(enc_vop1(0x01, 4, 24));
    words.push(enc_vop1(0x01, 5, 25));
    words.push(enc_vop1(0x01, 6, 26));
    words.push(enc_vop1(0x01, 7, 27));
    words.push(enc_vop1(0x01, 3, 128));
    words.extend_from_slice(&enc_mubuf(0x1E, 0, true, false, false, 3, 4, 5, 128)); // store_dwordx4
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage_with_tgid(&words, Rdna2StageOverride::Compute, Some(0));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "dynamic s_load_dword* on uniform CBV must NEVER wrap modulo 64 dwords:\n{}",
        out.wgsl
    );

    let module = parse_and_validate_wgsl(&out);
    let cb = out
        .bindings
        .iter()
        .find(|b| b.kind == "uniform")
        .expect("uniform RootDescriptor CBV");
    let uav = out
        .bindings
        .iter()
        .find(|b| b.kind == "storage")
        .expect("output UAV");

    let mut cb_data = vec![0u32; 64];
    for (i, slot) in cb_data.iter_mut().enumerate() {
        *slot = 0xA000_0000 + (i as u32);
    }

    // In-bounds: wg_x = 4 -> s8 = 16 -> +16 = byte 32 -> dwords 8..11
    let mut bufs_in = BTreeMap::new();
    bufs_in.insert((cb.group, cb.binding), cb_data.clone());
    bufs_in.insert((uav.group, uav.binding), vec![0xDEAD; 4]);
    let (after_in, _) = ComputeInterp::run_single_invocation(&module, bufs_in, [4, 0, 0], [0, 0, 0]);
    assert_eq!(
        after_in[&(uav.group, uav.binding)],
        vec![0xA000_0008, 0xA000_0009, 0xA000_000A, 0xA000_000B],
        "in-bounds dynamic s_load_dwordx4 must return exact dwords"
    );

    // Out-of-bounds: wg_x = 60 -> s8 = 240 -> +16 = byte 256 -> dword 64..67 (previously wrapped to 0..3!)
    let mut bufs_oob = BTreeMap::new();
    bufs_oob.insert((cb.group, cb.binding), cb_data.clone());
    bufs_oob.insert((uav.group, uav.binding), vec![0xDEAD; 4]);
    let (after_oob, _) =
        ComputeInterp::run_single_invocation(&module, bufs_oob, [60, 0, 0], [0, 0, 0]);
    assert_eq!(
        after_oob[&(uav.group, uav.binding)],
        vec![0, 0, 0, 0],
        "OOB dynamic s_load_dwordx4 must return 0u instead of wrapping modulo 64 dwords"
    );

    // 32-bit unsigned overflow: wg_x = 0x3FFF_FFFF -> s8 = 0xFFFF_FFFC -> +16 wraps to byte 12 (dword 3)
    let mut bufs_ovf = BTreeMap::new();
    bufs_ovf.insert((cb.group, cb.binding), cb_data);
    bufs_ovf.insert((uav.group, uav.binding), vec![0xDEAD; 4]);
    let (after_ovf, _) = ComputeInterp::run_single_invocation(
        &module,
        bufs_ovf,
        [0x3FFF_FFFF, 0, 0],
        [0, 0, 0],
    );
    assert_eq!(
        after_ovf[&(uav.group, uav.binding)],
        vec![0, 0, 0, 0],
        "32-bit byte-offset overflow must return 0u OOB"
    );
}

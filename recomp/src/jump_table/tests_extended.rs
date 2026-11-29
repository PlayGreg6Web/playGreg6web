use iced_x86::code_asm::*;
use iced_x86::{Code, Instruction, MemoryOperand, Register};

use crate::cfg::{Edge, Function, Terminator, UnresolvedJump};
use crate::code_image::{CodeImage, CodeSection};
use crate::discover::discover;
use crate::pdata::{FunctionRange, FunctionTable};

use super::tests::*;

// ---- R72: diamond CFG guards, 8/16/32-bit index tables, negative offsets, scaled & sibling chains ----

/// Helper: build a synthetic `Function` with a diamond CFG
/// `B0 (cmp ecx, 3; ja default) -> B_split (test edx, edx; je B2) -> {B1, B2} -> B3 (jmp)`
/// by running `discover` on the assembled function, then calling `resolve_in_cfg` directly on
/// the merge block `B3`.
fn diamond_cfg_image_and_func<'a>(
    code: &'a [u8],
    data: &'a [u8],
    ranges: &[(u32, u32, u32)],
) -> (CodeImage<'a>, Function, u64) {
    let mut image = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, code, true),
            CodeSection::new(DATA, data, false),
        ],
        vec![TEXT],
    );
    image.function_table = FunctionTable::new(
        ranges
            .iter()
            .map(|&(start, end, function)| FunctionRange {
                start: TEXT + u64::from(start),
                end: TEXT + u64::from(end),
                function: TEXT + u64::from(function),
            })
            .collect(),
    );
    let analysis = discover(&image);
    let func = analysis.functions[&TEXT].clone();
    let jmp_block = func
        .blocks
        .values()
        .find(|b| b.terminator == Terminator::IndirectJump)
        .expect("block ending in indirect jump")
        .start;
    (image, func, jmp_block)
}

#[test]
fn r72_resolve_in_cfg_handles_diamond_guards_and_rejects_clobbering_arms() {
    use super::resolve_in_cfg;

    // 1) Positive: diamond CFG where B0 guards `ecx <= 3` and loads table base `r12`,
    //    B_split branches to {B1, B2} which only touch unrelated `r8`, merging into B3 (jmp).
    let (code_ok, ips_ok) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut b3 = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        // B0: dominating guard + base setup
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        // B_split: diamond split
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        // B1: unrelated work
        a.mov(r8d, 1)?;
        a.jmp(b3)?;
        // B2: unrelated work
        a.set_label(&mut b2)?;
        a.mov(r8d, 2)?;
        // B3: multi-predecessor merge dispatch
        a.set_label(&mut b3)?;
        a.movsxd(rax, ecx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases_ok = [ips_ok[0], ips_ok[1], ips_ok[2], ips_ok[3]];
    let data_ok = rva_table(cases_ok.map(|va| (va - BASE) as u32));
    let (img_ok, func_ok, jmp_blk_ok) =
        diamond_cfg_image_and_func(&code_ok, &data_ok, &[(0, code_ok.len() as u32, 0)]);
    assert_eq!(func_ok.predecessors_of(jmp_blk_ok).len(), 2);
    let jt = resolve_in_cfg(&img_ok, &func_ok, jmp_blk_ok, None)
        .expect("diamond CFG guard resolves via resolve_in_cfg");
    assert!(!jt.inferred);
    assert_eq!(jt.targets, cases_ok);

    // 2) Negative: one arm (B1) clobbers the guarded index `ecx`.
    let (code_clobber_idx, ips_ci) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut b3 = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        // B1 clobbers ecx!
        a.mov(ecx, r9d)?;
        a.jmp(b3)?;
        a.set_label(&mut b2)?;
        a.mov(r8d, 2)?;
        a.set_label(&mut b3)?;
        a.movsxd(rax, ecx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases_ci = [ips_ci[0], ips_ci[1], ips_ci[2], ips_ci[3]];
    let data_ci = rva_table(cases_ci.map(|va| (va - BASE) as u32));
    // No .pdata so inference cannot mask a failed bound proof.
    let (img_ci, func_ci, jmp_blk_ci) = diamond_cfg_image_and_func(&code_clobber_idx, &data_ci, &[]);
    assert!(resolve_in_cfg(&img_ci, &func_ci, jmp_blk_ci, None).is_none());

    // 3) Negative: one arm (B2) clobbers the table base `r12`.
    let (code_clobber_base, ips_cb) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut b3 = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        a.mov(r8d, 1)?;
        a.jmp(b3)?;
        a.set_label(&mut b2)?;
        // B2 clobbers table base r12!
        a.mov(r12, r9)?;
        a.set_label(&mut b3)?;
        a.movsxd(rax, ecx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases_cb = [ips_cb[0], ips_cb[1], ips_cb[2], ips_cb[3]];
    let data_cb = rva_table(cases_cb.map(|va| (va - BASE) as u32));
    let (img_cb, func_cb, jmp_blk_cb) =
        diamond_cfg_image_and_func(&code_clobber_base, &data_cb, &[(0, code_clobber_base.len() as u32, 0)]);
    assert!(resolve_in_cfg(&img_cb, &func_cb, jmp_blk_cb, None).is_none());

    // 4) Negative: one arm calls a helper, clobbering volatile index `ecx`.
    let (code_call_vol, ips_cv) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut b3 = a.create_label();
        let mut helper = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        a.call(helper)?; // clobbers volatile ecx!
        a.jmp(b3)?;
        a.set_label(&mut b2)?;
        a.nop()?;
        a.set_label(&mut b3)?;
        a.movsxd(rax, ecx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        a.set_label(&mut helper)?;
        a.ret()?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases_cv = [ips_cv[0], ips_cv[1], ips_cv[2], ips_cv[3]];
    let data_cv = rva_table(cases_cv.map(|va| (va - BASE) as u32));
    let (img_cv, func_cv, jmp_blk_cv) = diamond_cfg_image_and_func(&code_call_vol, &data_cv, &[]);
    assert!(resolve_in_cfg(&img_cv, &func_cv, jmp_blk_cv, None).is_none());

    // 5) Positive: one arm calls a helper, but both index (`ebx`) and base (`r12`) are Win64
    //    non-volatile, so the guard and base survive across the call.
    let (code_call_nv, ips_nv) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut b3 = a.create_label();
        let mut helper = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ebx, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        a.call(helper)?;
        a.jmp(b3)?;
        a.set_label(&mut b2)?;
        a.nop()?;
        a.set_label(&mut b3)?;
        a.movsxd(rax, ebx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        a.set_label(&mut helper)?;
        a.ret()?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases_nv = [ips_nv[0], ips_nv[1], ips_nv[2], ips_nv[3]];
    let data_nv = rva_table(cases_nv.map(|va| (va - BASE) as u32));
    let (img_nv, func_nv, jmp_blk_nv) = diamond_cfg_image_and_func(&code_call_nv, &data_nv, &[]);
    let jt_nv = resolve_in_cfg(&img_nv, &func_nv, jmp_blk_nv, None)
        .expect("non-volatile index and base survive diamond call");
    assert!(!jt_nv.inferred);
    assert_eq!(jt_nv.targets, cases_nv);

    // 6) Negative: resume_target on the merge block invalidates dominating guards above it.
    let mut func_resume = func_ok.clone();
    func_resume.resume_targets.insert(jmp_blk_ok);
    let img_no_pdata = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code_ok, true),
            CodeSection::new(DATA, &data_ok, false),
        ],
        vec![TEXT],
    );
    assert!(resolve_in_cfg(&img_no_pdata, &func_resume, jmp_blk_ok, None).is_none());
}

#[test]
fn r72_resolves_8_16_32_bit_unsigned_and_signed_index_tables_and_rejects_negatives() {
    // 1) 16-bit `mov ax, word [base + idx*2 + disp]` + `movzx eax, ax` double-indirection.
    let code_mov16 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 5)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ax, word_ptr(rdx + rax * 2 + (DATA_RVA + 0x20) as i32))?;
        a.movzx(eax, ax)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_m16 = find_four_cases(&code_mov16);
    let jmp_m16 = find_indirect_jmp(&code_mov16);
    let mut data_m16 = rva_table(cases_m16[..3].iter().map(|va| (va - BASE) as u32));
    data_m16.resize(0x20, 0xcc);
    for idx in [0u16, 2, 1, 0, 2, 1] {
        data_m16.extend_from_slice(&idx.to_le_bytes());
    }
    let an_m16 = analyze(&code_mov16, &data_m16, &[0], &[(0, code_mov16.len() as u32, 0)]);
    let jt_m16 = an_m16.jump_tables.get(&jmp_m16).expect("mov r16 index table resolves");
    assert!(!jt_m16.inferred);
    assert_eq!(jt_m16.targets, cases_m16[..3]);
    assert_eq!(jt_m16.index.expect("index metadata").len, 12);

    // 2) 16-bit `movzx eax, word [rcx]` width-only fallback infers extent within `.pdata`.
    let code_zx16_wo = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.movzx(eax, word_ptr(rcx))?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_zx16 = find_four_cases(&code_zx16_wo);
    let jmp_zx16 = find_indirect_jmp(&code_zx16_wo);
    let mut data_zx16 = rva_table(cases_zx16.map(|va| (va - BASE) as u32));
    data_zx16.extend_from_slice(&0u32.to_le_bytes()); // terminator outside function
    let an_zx16 = analyze(
        &code_zx16_wo,
        &data_zx16,
        &[0],
        &[(0, code_zx16_wo.len() as u32, 0)],
    );
    let jt_zx16 = an_zx16
        .jump_tables
        .get(&jmp_zx16)
        .expect("movzx word width-only infers extent inside .pdata");
    assert!(jt_zx16.inferred);
    assert_eq!(jt_zx16.targets, cases_zx16);

    // 3) 32-bit `mov eax, dword [base + idx*4 + disp]` index table.
    let code_mov32 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 4)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rax * 4 + (DATA_RVA + 0x20) as i32))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_m32 = find_four_cases(&code_mov32);
    let jmp_m32 = find_indirect_jmp(&code_mov32);
    let mut data_m32 = rva_table(cases_m32[..3].iter().map(|va| (va - BASE) as u32));
    data_m32.resize(0x20, 0xcc);
    for idx in [0u32, 2, 1, 2, 0] {
        data_m32.extend_from_slice(&idx.to_le_bytes());
    }
    let an_m32 = analyze(&code_mov32, &data_m32, &[0], &[(0, code_mov32.len() as u32, 0)]);
    let jt_m32 = an_m32.jump_tables.get(&jmp_m32).expect("32-bit mov index table resolves");
    assert!(!jt_m32.inferred);
    assert_eq!(jt_m32.targets, cases_m32[..3]);
    assert_eq!(jt_m32.index.expect("index metadata").len, 20);

    // 4) 32-bit `movsxd rax, dword [base + idx*4 + disp]` (positive + negative rejection).
    let code_sxd32 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.movsxd(rax, dword_ptr(rdx + rax * 4 + (DATA_RVA + 0x20) as i32))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_s32 = find_four_cases(&code_sxd32);
    let jmp_s32 = find_indirect_jmp(&code_sxd32);
    let mut data_s32_ok = rva_table(cases_s32[..3].iter().map(|va| (va - BASE) as u32));
    data_s32_ok.resize(0x20, 0xcc);
    for idx in [0i32, 1, 2, 0] {
        data_s32_ok.extend_from_slice(&idx.to_le_bytes());
    }
    let an_s32_ok = analyze(&code_sxd32, &data_s32_ok, &[0], &[]);
    let jt_s32 = an_s32_ok.jump_tables.get(&jmp_s32).expect("movsxd 32-bit index table resolves");
    assert!(!jt_s32.inferred);
    assert_eq!(jt_s32.targets, cases_s32[..3]);
    assert_eq!(jt_s32.index.expect("index metadata").len, 16);

    let mut data_s32_neg = rva_table(cases_s32[..3].iter().map(|va| (va - BASE) as u32));
    data_s32_neg.resize(0x20, 0xcc);
    for idx in [0i32, -1, 2, 0] {
        data_s32_neg.extend_from_slice(&idx.to_le_bytes());
    }
    assert_unresolved(&analyze(&code_sxd32, &data_s32_neg, &[0], &[]), (jmp_s32 - TEXT) as u32);

    // 5) 8-bit `movsx eax, byte [base + idx + disp]` and 16-bit `movsx rax, word [base + idx*2 + disp]`.
    let code_sx8 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.movsx(eax, byte_ptr(rdx + rax + (DATA_RVA + 0x20) as i32))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sx8 = find_four_cases(&code_sx8);
    let jmp_sx8 = find_indirect_jmp(&code_sx8);
    let mut data_sx8_ok = rva_table(cases_sx8[..3].iter().map(|va| (va - BASE) as u32));
    data_sx8_ok.resize(0x20, 0xcc);
    data_sx8_ok.extend_from_slice(&[0u8, 2, 1, 0]);
    let an_sx8 = analyze(&code_sx8, &data_sx8_ok, &[0], &[]);
    assert_eq!(an_sx8.jump_tables[&jmp_sx8].targets, cases_sx8[..3]);
    assert_eq!(an_sx8.jump_tables[&jmp_sx8].index.expect("idx").len, 4);

    let mut data_sx8_neg = rva_table(cases_sx8[..3].iter().map(|va| (va - BASE) as u32));
    data_sx8_neg.resize(0x20, 0xcc);
    data_sx8_neg.extend_from_slice(&[0u8, 0xff, 1, 0]); // -1i8 must be rejected!
    assert_unresolved(&analyze(&code_sx8, &data_sx8_neg, &[0], &[]), (jmp_sx8 - TEXT) as u32);

    let code_sx16 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.movsx(rax, word_ptr(rdx + rax * 2 + (DATA_RVA + 0x20) as i32))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sx16 = find_four_cases(&code_sx16);
    let jmp_sx16 = find_indirect_jmp(&code_sx16);
    let mut data_sx16_ok = rva_table(cases_sx16[..3].iter().map(|va| (va - BASE) as u32));
    data_sx16_ok.resize(0x20, 0xcc);
    for idx in [0i16, 1, 2, 1] {
        data_sx16_ok.extend_from_slice(&idx.to_le_bytes());
    }
    let an_sx16 = analyze(&code_sx16, &data_sx16_ok, &[0], &[]);
    assert_eq!(an_sx16.jump_tables[&jmp_sx16].targets, cases_sx16[..3]);
    assert_eq!(an_sx16.jump_tables[&jmp_sx16].index.expect("idx").len, 8);

    let mut data_sx16_neg = rva_table(cases_sx16[..3].iter().map(|va| (va - BASE) as u32));
    data_sx16_neg.resize(0x20, 0xcc);
    for idx in [0i16, -2, 2, 1] {
        data_sx16_neg.extend_from_slice(&idx.to_le_bytes());
    }
    assert_unresolved(&analyze(&code_sx16, &data_sx16_neg, &[0], &[]), (jmp_sx16 - TEXT) as u32);
}

#[test]
fn r72_resolves_negative_case_offsets_lea_and_sub_negative_imm() {
    // 1) Signed range `[-4, 3]` shifted by `add ecx, 4` -> `[0, 7]`.
    let code_add = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, -4)?;
        a.jl(def)?;
        a.cmp(ecx, 3)?;
        a.jg(def)?;
        a.add(ecx, 4)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_add = find_four_cases(&code_add);
    let jmp_add = find_indirect_jmp(&code_add);
    let eight_targets: Vec<u64> = (0..8).map(|i| cases_add[i % 4]).collect();
    let data_add = rva_table(eight_targets.iter().map(|&va| (va - BASE) as u32));
    let an_add = analyze(&code_add, &data_add, &[0], &[]);
    let jt_add = an_add.jump_tables.get(&jmp_add).expect("negative range + add resolves");
    assert!(!jt_add.inferred);
    assert_eq!(jt_add.targets, eight_targets);

    // 2) Signed range `[-4, 3]` shifted by `sub eax, -4` (sign-extended negative imm8 `83 e8 fc`).
    let code_sub_neg = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(eax, -4)?;
        a.jl(def)?;
        a.cmp(eax, 3)?;
        a.jg(def)?;
        a.sub(eax, -4)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sn = find_four_cases(&code_sub_neg);
    let jmp_sn = find_indirect_jmp(&code_sub_neg);
    let targets_sn: Vec<u64> = (0..8).map(|i| cases_sn[i % 4]).collect();
    let data_sn = rva_table(targets_sn.iter().map(|&va| (va - BASE) as u32));
    let an_sn = analyze(&code_sub_neg, &data_sn, &[0], &[]);
    let jt_sn = an_sn.jump_tables.get(&jmp_sn).expect("sub eax, -4 resolves");
    assert!(!jt_sn.inferred);
    assert_eq!(jt_sn.targets, targets_sn);

    // 3) `lea eax, [rcx - 10]` scheduled BEFORE 64-bit `cmp rcx, 10; jb def; cmp rcx, 15; ja def`.
    let code_lea_pre = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.lea(eax, ptr(rcx - 10))?;
        a.cmp(rcx, 10)?;
        a.jb(def)?;
        a.cmp(rcx, 15)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_lp = find_four_cases(&code_lea_pre);
    let jmp_lp = find_indirect_jmp(&code_lea_pre);
    let targets_lp: Vec<u64> = (0..6).map(|i| cases_lp[i % 4]).collect();
    let data_lp = rva_table(targets_lp.iter().map(|&va| (va - BASE) as u32));
    let an_lp = analyze(&code_lea_pre, &data_lp, &[0], &[]);
    let jt_lp = an_lp.jump_tables.get(&jmp_lp).expect("lea before cmp rcx range resolves");
    assert!(!jt_lp.inferred);
    assert_eq!(jt_lp.targets, targets_lp);

    // 4) Negative: `lea eax, [rcx - 10]` with ONLY upper bound `cmp rcx, 15; ja def` (missing lower bound!).
    let code_lea_unsafe = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.lea(eax, ptr(rcx - 10))?;
        a.cmp(rcx, 15)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_lu = find_four_cases(&code_lea_unsafe);
    let jmp_lu = (find_indirect_jmp(&code_lea_unsafe) - TEXT) as u32;
    let data_lu = rva_table((0..6).map(|i| (cases_lu[i % 4] - BASE) as u32));
    assert_unresolved(&analyze(&code_lea_unsafe, &data_lu, &[0], &[]), jmp_lu);

    // 5) Guard on shifted register (`lea eax, [rcx - 10]; cmp eax, 3; ja def`), table indexed
    //    via another shifted copy (`lea r8d, [rcx - 10]`) or `sub eax, 10; mov r8d, eax; cmp eax, 3; ja def`.
    let code_sub_copy = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.sub(eax, 10)?;
        a.mov(r8d, eax)?;
        a.cmp(eax, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + r8 * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sc = find_four_cases(&code_sub_copy);
    let jmp_sc = find_indirect_jmp(&code_sub_copy);
    let data_sc = rva_table(cases_sc.map(|va| (va - BASE) as u32));
    let an_sc = analyze(&code_sub_copy, &data_sc, &[0], &[]);
    assert_eq!(an_sc.jump_tables[&jmp_sc].targets, cases_sc);
}

#[test]
fn r72_resolves_scaled_index_lea_doubling_and_32bit_copies() {
    // 1) Chained `lea rax, [rcx + rcx]; lea rax, [rax + rax]` (x4) + `mov ecx, [rdx + rax + table]`.
    let code_lea_x4 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rcx, ecx)?;
        a.lea(rax, ptr(rcx + rcx))?;
        a.lea(rax, ptr(rax + rax))?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_lx4 = find_four_cases(&code_lea_x4);
    let jmp_lx4 = find_indirect_jmp(&code_lea_x4);
    let data_lx4 = rva_table(cases_lx4.map(|va| (va - BASE) as u32));
    let an_lx4 = analyze(&code_lea_x4, &data_lx4, &[0], &[]);
    let jt_lx4 = an_lx4.jump_tables.get(&jmp_lx4).expect("lea [r+r] x4 resolves");
    assert!(!jt_lx4.inferred);
    assert_eq!(jt_lx4.targets, cases_lx4);

    // 2) 32-bit `shl eax, 2; mov r8d, eax` and `shl eax, 2; movsxd r8, eax` in `scaled_index`.
    for use_movsxd in [false, true] {
        let code = assemble_at_text(|a| {
            let (mut c0, mut c1, mut c2, mut def) = (
                a.create_label(),
                a.create_label(),
                a.create_label(),
                a.create_label(),
            );
            a.cmp(eax, 3)?;
            a.ja(def)?;
            a.shl(eax, 2)?;
            if use_movsxd {
                a.movsxd(r8, eax)?;
            } else {
                a.mov(r8d, eax)?;
            }
            lea_rip(a, Register::RDX, BASE)?;
            a.mov(ecx, dword_ptr(rdx + r8 + DATA_RVA as i32))?;
            a.add(rcx, rdx)?;
            a.jmp(rcx)?;
            emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
        });
        let cases = find_four_cases(&code);
        let jmp = find_indirect_jmp(&code);
        let data = rva_table(cases.map(|va| (va - BASE) as u32));
        let an = analyze(&code, &data, &[0], &[]);
        let jt = an.jump_tables.get(&jmp).expect("32-bit scaled_index copy resolves");
        assert!(!jt.inferred);
        assert_eq!(jt.targets, cases);
    }
}

#[test]
fn r72_sibling_copy_chains_and_live_span_clobber_soundness() {
    // 1) Guard on a copy while the table uses the original (`mov eax, ecx; mov r8, [rsi]; cmp eax, 3; ja def; movsxd rdx, ecx`).
    let code_guard_copy = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(eax, ecx)?;
        a.mov(r8, qword_ptr(rsi))?;
        a.cmp(eax, 3)?;
        a.ja(def)?;
        a.movsxd(r9, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + r9 * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_gc = find_four_cases(&code_guard_copy);
    let jmp_gc = find_indirect_jmp(&code_guard_copy);
    let data_gc = rva_table(cases_gc.map(|va| (va - BASE) as u32));
    let an_gc = analyze(&code_guard_copy, &data_gc, &[0], &[]);
    assert_eq!(an_gc.jump_tables[&jmp_gc].targets, cases_gc);

    // 2) Sibling copy when the common source is LATER clobbered:
    //    `mov eax, ecx; mov r9d, ecx; mov ecx, [rdi]; cmp r9d, 3; ja def; ... [rdx + rax*4]`.
    let code_sibling_ok = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(eax, ecx)?;
        a.mov(r9d, ecx)?;
        a.mov(ecx, dword_ptr(rdi))?; // clobbers common source AFTER both copies
        a.mov(r8, qword_ptr(rsi))?;
        a.cmp(r9d, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sok = find_four_cases(&code_sibling_ok);
    let jmp_sok = find_indirect_jmp(&code_sibling_ok);
    let data_sok = rva_table(cases_sok.map(|va| (va - BASE) as u32));
    let an_sok = analyze(&code_sibling_ok, &data_sok, &[0], &[]);
    let jt_sok = an_sok.jump_tables.get(&jmp_sok).expect("sibling copy resolves");
    assert!(!jt_sok.inferred);
    assert_eq!(jt_sok.targets, cases_sok);

    // 3) Negative: common source clobbered BETWEEN the two sibling copies -> MUST BE REJECTED!
    let code_sibling_bad = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(eax, ecx)?;
        a.mov(ecx, dword_ptr(rdi))?; // clobbers ecx BEFORE second copy!
        a.mov(r9d, ecx)?;
        a.cmp(r9d, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sbad = find_four_cases(&code_sibling_bad);
    let jmp_sbad = (find_indirect_jmp(&code_sibling_bad) - TEXT) as u32;
    let data_sbad = rva_table(cases_sbad.map(|va| (va - BASE) as u32));
    assert_unresolved(&analyze(&code_sibling_bad, &data_sbad, &[0], &[]), jmp_sbad);
}

#[test]
fn r72_zero_false_positive_target_bleed_rejection() {
    use super::resolve_in_cfg;

    // Build a diamond switch and verify all four bleed classes are rejected:
    // (a) target outside .pdata function bounds (inside another function),
    // (b) target outside executable section (in .data),
    // (c) target in unmapped address space,
    // (d) inferred/width-only target landing mid-instruction (non-boundary).
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut b3 = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        a.nop()?;
        a.jmp(b3)?;
        a.set_label(&mut b2)?;
        a.nop()?;
        a.set_label(&mut b3)?;
        a.movsxd(rax, ecx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases = [ips[0], ips[1], ips[2], ips[3]];

    // (a) Target outside .pdata function bounds (c3 belongs to a separate .pdata range).
    let c3_off = (cases[3] - TEXT) as u32;
    let data_a = rva_table(cases.map(|va| (va - BASE) as u32));
    let (img_a, func_a, blk_a) = diamond_cfg_image_and_func(
        &code,
        &data_a,
        &[(0, c3_off, 0), (c3_off, code.len() as u32, c3_off)],
    );
    assert!(resolve_in_cfg(&img_a, &func_a, blk_a, None).is_none());

    // (b) Target in non-executable .data section.
    let mut data_b = rva_table(cases.map(|va| (va - BASE) as u32));
    data_b[8..12].copy_from_slice(&DATA_RVA.to_le_bytes());
    let (img_b, func_b, blk_b) = diamond_cfg_image_and_func(&code, &data_b, &[]);
    assert!(resolve_in_cfg(&img_b, &func_b, blk_b, None).is_none());

    // (c) Target in unmapped address space.
    let mut data_c = rva_table(cases.map(|va| (va - BASE) as u32));
    data_c[12..16].copy_from_slice(&0x00ff_0000u32.to_le_bytes());
    let (img_c, func_c, blk_c) = diamond_cfg_image_and_func(&code, &data_c, &[]);
    assert!(resolve_in_cfg(&img_c, &func_c, blk_c, None).is_none());

    // (d) Width-only inferred table stops before a mid-instruction (non-boundary) entry.
    let code_wo = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.movzx(eax, word_ptr(rcx))?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_wo = find_four_cases(&code_wo);
    let jmp_wo = find_indirect_jmp(&code_wo);
    // Entry 2 lands 1 byte inside `mov eax, 2` (non-boundary): must stop at 2 entries!
    let data_wo = rva_table([
        (cases_wo[0] - BASE) as u32,
        (cases_wo[1] - BASE) as u32,
        (cases_wo[2] + 1 - BASE) as u32,
        (cases_wo[3] - BASE) as u32,
    ]);
    let an_wo = analyze(&code_wo, &data_wo, &[0], &[(0, code_wo.len() as u32, 0)]);
    let jt_wo = an_wo.jump_tables.get(&jmp_wo).expect("stops cleanly before non-boundary");
    assert!(jt_wo.inferred);
    assert_eq!(jt_wo.targets, cases_wo[..2]);
}

#[test]
fn resolves_bounded_and_sparse_fn_pointer_tables() {
    // 3 separate .pdata callee functions at aligned offsets, dispatched from a caller at TEXT.
    let mut a = CodeAssembler::new(64).expect("asm");
    let mut def = a.create_label();
    a.cmp(ecx, 2).unwrap();
    a.ja(def).unwrap();
    a.mov(eax, ecx).unwrap();
    lea_rip(&mut a, Register::RDX, DATA).unwrap();
    a.jmp(qword_ptr(rdx + rax * 8)).unwrap();
    a.set_label(&mut def).unwrap();
    a.xor(eax, eax).unwrap();
    a.ret().unwrap();
    let caller = a.assemble(TEXT).expect("caller");
    let jmp_va = find_indirect_jmp(&caller);

    let fn0_off = 0x40u32;
    let fn1_off = 0x50u32;
    let fn2_off = 0x60u32;
    let mut code = caller.clone();
    code.resize(0x70, 0xcc);
    for (i, off) in [fn0_off, fn1_off, fn2_off].into_iter().enumerate() {
        let o = off as usize;
        code[o] = 0xb8;
        code[o + 1..o + 5].copy_from_slice(&((i as u32) + 10).to_le_bytes());
        code[o + 5] = 0xc3;
    }
    let fn0 = TEXT + u64::from(fn0_off);
    let fn1 = TEXT + u64::from(fn1_off);
    let fn2 = TEXT + u64::from(fn2_off);
    let ranges = [
        (0, caller.len() as u32, 0),
        (fn0_off, fn0_off + 6, fn0_off),
        (fn1_off, fn1_off + 6, fn1_off),
        (fn2_off, fn2_off + 6, fn2_off),
    ];

    // (a) Bounded dense Absolute64 function-pointer table -> inferred: false, TailCall edges.
    let data_dense: Vec<u8> = [fn0, fn1, fn2]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let mut img_dense = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code, true),
            CodeSection::new(DATA, &data_dense, false),
        ],
        vec![TEXT],
    );
    img_dense.function_table = FunctionTable::new(
        ranges
            .iter()
            .map(|&(s, e, f)| FunctionRange {
                start: TEXT + u64::from(s),
                end: TEXT + u64::from(e),
                function: TEXT + u64::from(f),
            })
            .collect(),
    );
    for i in 0..3u64 {
        img_dense.data_relocs.insert(DATA + i * 8);
    }
    let an_dense = discover(&img_dense);
    let jt_dense = an_dense.jump_tables.get(&jmp_va).expect("bounded fn table resolves");
    assert!(!jt_dense.inferred);
    assert_eq!(jt_dense.targets, vec![fn0, fn1, fn2]);
    assert!(super::is_fn_table(&img_dense, jt_dense));
    assert!(an_dense.functions.contains_key(&fn0));
    assert!(an_dense.functions.contains_key(&fn1));
    assert!(an_dense.functions.contains_key(&fn2));
    assert_eq!(
        jump_successors(&an_dense.functions[&TEXT], jmp_va),
        [Edge::TailCall(fn0), Edge::TailCall(fn1), Edge::TailCall(fn2)]
    );

    // (b) Without data_relocs, bounded cross-function table must stay unresolved.
    let mut img_noreloc = img_dense.clone();
    img_noreloc.data_relocs.clear();
    let an_noreloc = discover(&img_noreloc);
    assert!(an_noreloc.jump_tables.is_empty());

    // (c) Bounded sparse table `[0, fn1, fn2]` -> resolves fn1, fn2 with inferred: true.
    let data_sparse_b: Vec<u8> = [0u64, fn1, fn2]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let mut img_sb = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code, true),
            CodeSection::new(DATA, &data_sparse_b, false),
        ],
        vec![TEXT],
    );
    img_sb.function_table = img_dense.function_table.clone();
    img_sb.data_relocs.insert(DATA + 8);
    img_sb.data_relocs.insert(DATA + 16);
    let an_sb = discover(&img_sb);
    let jt_sb = an_sb.jump_tables.get(&jmp_va).expect("bounded sparse fn table");
    assert!(jt_sb.inferred);
    assert_eq!(jt_sb.targets, vec![fn1, fn2]);

    // (d) Unbounded sparse table `[0, fn0, 0, 0, fn1, 0,0,0,0,0, fn2]`:
    //     skips 1 leading null and 2 interior nulls, stops at the 5-zero gap before fn2.
    let code_unbounded = assemble_at_text(|a| {
        lea_rip(a, Register::RDX, DATA)?;
        a.jmp(qword_ptr(rdx + rcx * 8))?;
        Ok(())
    });
    let jmp_ub = find_indirect_jmp(&code_unbounded);
    let mut code_ub = code_unbounded.clone();
    code_ub.resize(0x70, 0xcc);
    for (i, off) in [fn0_off, fn1_off, fn2_off].into_iter().enumerate() {
        let o = off as usize;
        code_ub[o] = 0xb8;
        code_ub[o + 1..o + 5].copy_from_slice(&((i as u32) + 10).to_le_bytes());
        code_ub[o + 5] = 0xc3;
    }
    let slots = [0u64, fn0, 0, 0, fn1, 0, 0, 0, 0, 0, fn2];
    let data_ub: Vec<u8> = slots.into_iter().flat_map(u64::to_le_bytes).collect();
    let mut img_ub = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code_ub, true),
            CodeSection::new(DATA, &data_ub, false),
        ],
        vec![TEXT],
    );
    img_ub.function_table = FunctionTable::new(
        [
            (0, code_unbounded.len() as u32, 0),
            (fn0_off, fn0_off + 6, fn0_off),
            (fn1_off, fn1_off + 6, fn1_off),
            (fn2_off, fn2_off + 6, fn2_off),
        ]
        .iter()
        .map(|&(s, e, f)| FunctionRange {
            start: TEXT + u64::from(s),
            end: TEXT + u64::from(e),
            function: TEXT + u64::from(f),
        })
        .collect(),
    );
    for idx in [1u64, 4, 10] {
        img_ub.data_relocs.insert(DATA + idx * 8);
    }
    let an_ub = discover(&img_ub);
    let jt_ub = an_ub.jump_tables.get(&jmp_ub).expect("unbounded sparse fn table");
    assert!(jt_ub.inferred);
    assert_eq!(jt_ub.targets, vec![fn0, fn1]);

    // (e) Negative: 2 leading nulls `[0, 0, fn0, fn1]` must NOT match an empty zero buffer.
    let data_two_nulls: Vec<u8> = [0u64, 0, fn0, fn1]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let mut img_2n = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code_ub, true),
            CodeSection::new(DATA, &data_two_nulls, false),
        ],
        vec![TEXT],
    );
    img_2n.function_table = img_ub.function_table.clone();
    img_2n.data_relocs.insert(DATA + 16);
    img_2n.data_relocs.insert(DATA + 24);
    let an_2n = discover(&img_2n);
    assert!(an_2n.jump_tables.is_empty());
}

#[test]
fn resolves_16bit_relative_offset_jump_tables() {
    // Unsigned 16-bit offset table relative to TEXT.
    let code_u16 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, DATA)?;
        a.movzx(eax, word_ptr(rdx + rax * 2))?;
        lea_rip(a, Register::R8, TEXT)?;
        a.add(rax, r8)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_u16 = find_four_cases(&code_u16);
    let jmp_u16 = find_indirect_jmp(&code_u16);
    let data_u16: Vec<u8> = cases_u16
        .iter()
        .flat_map(|&va| ((va - TEXT) as u16).to_le_bytes())
        .collect();
    let an_u16 = analyze(&code_u16, &data_u16, &[0], &[(0, code_u16.len() as u32, 0)]);
    assert_eq!(an_u16.jump_tables[&jmp_u16].targets, cases_u16);

    // Signed 16-bit offset table relative to an anchor AFTER the first cases (negative offsets!).
    let code_i16 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, DATA)?;
        a.movsx(rax, word_ptr(rdx + rax * 2))?;
        lea_rip(a, Register::R8, TEXT + 0x30)?;
        a.add(rax, r8)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_i16 = find_four_cases(&code_i16);
    let jmp_i16 = find_indirect_jmp(&code_i16);
    let anchor = TEXT + 0x30;
    let data_i16: Vec<u8> = cases_i16
        .iter()
        .flat_map(|&va| ((va as i64 - anchor as i64) as i16).to_le_bytes())
        .collect();
    let an_i16 = analyze(&code_i16, &data_i16, &[0], &[(0, code_i16.len() as u32, 0)]);
    assert_eq!(an_i16.jump_tables[&jmp_i16].targets, cases_i16);
}

#[test]
fn resolves_stack_spilled_base_and_disjoint_slot_bound() {
    // (a) Table base spilled to [rsp+0x20], unrelated write to [rsp+0x28], then reloaded.
    let code_ok = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(qword_ptr(rsp + 0x20), rdx)?;
        a.mov(qword_ptr(rsp + 0x28), r8)?; // disjoint stack slot
        a.xor(edx, edx)?; // clobber register
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        a.mov(rdx, qword_ptr(rsp + 0x20))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_ok = find_four_cases(&code_ok);
    let jmp_ok = find_indirect_jmp(&code_ok);
    let data_ok = rva_table(cases_ok.map(|va| (va - BASE) as u32));
    let an_ok = analyze(&code_ok, &data_ok, &[0], &[]);
    assert_eq!(an_ok.jump_tables[&jmp_ok].targets, cases_ok);

    // (b) Negative: overlapping write to [rsp+0x24] invalidates spilled base at [rsp+0x20..0x28).
    let code_bad = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(qword_ptr(rsp + 0x20), rdx)?;
        a.mov(dword_ptr(rsp + 0x24), r8d)?; // overlaps [rsp+0x20..0x28)!
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        a.mov(rdx, qword_ptr(rsp + 0x20))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_bad = find_four_cases(&code_bad);
    let jmp_bad = (find_indirect_jmp(&code_bad) - TEXT) as u32;
    let data_bad = rva_table(cases_bad.map(|va| (va - BASE) as u32));
    assert_unresolved(&analyze(&code_bad, &data_bad, &[0], &[]), jmp_bad);

    // (c) `slot_bound` tolerates disjoint stack write `[rsp+0x38]` between guard and reload.
    let code_slot = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(dword_ptr(rsp + 0x30), 3)?;
        a.ja(def)?;
        a.mov(qword_ptr(rsp + 0x38), r9)?; // disjoint
        a.mov(eax, dword_ptr(rsp + 0x30))?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_slot = find_four_cases(&code_slot);
    let jmp_slot = find_indirect_jmp(&code_slot);
    let data_slot = rva_table(cases_slot.map(|va| (va - BASE) as u32));
    let an_slot = analyze(&code_slot, &data_slot, &[0], &[]);
    assert_eq!(an_slot.jump_tables[&jmp_slot].targets, cases_slot);
}

#[test]
fn resolves_relocated_global_table_base_pointer() {
    // `ptr_slot` at DATA holds `DATA + 0x10` (the table VA) with a DIR64 data_reloc.
    let table_va = DATA + 0x10;
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        a.add_instruction(Instruction::with2(
            Code::Mov_r64_rm64,
            Register::RDX,
            MemoryOperand::with_base_displ(Register::RIP, DATA as i64),
        )?)?;
        a.movsxd(rcx, dword_ptr(rdx + rax * 4))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let mut data = Vec::new();
    data.extend_from_slice(&table_va.to_le_bytes());
    data.resize(0x10, 0);
    for &va in &cases {
        data.extend_from_slice(&((va as i64 - table_va as i64) as i32).to_le_bytes());
    }

    let mut img = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code, true),
            CodeSection::new(DATA, &data, false),
        ],
        vec![TEXT],
    );
    // Without data_relocs on ptr_slot, must stay unresolved.
    assert!(discover(&img).jump_tables.is_empty());

    img.data_relocs.insert(DATA);
    let an = discover(&img);
    assert_eq!(an.jump_tables[&jmp_va].targets, cases);
}

#[test]
fn resolves_imul_scaling_and_pre_offset_lea() {
    // (a) 3-operand `imul rax, rcx, 4` + `[rdx + rax + DATA_RVA]`.
    let code_imul3 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.mov(ecx, ecx)?; // zero-extend to 64-bit
        a.imul_3(rax, rcx, 4)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_i3 = find_four_cases(&code_imul3);
    let jmp_i3 = find_indirect_jmp(&code_imul3);
    let data_i3 = rva_table(cases_i3.map(|va| (va - BASE) as u32));
    let an_i3 = analyze(&code_imul3, &data_i3, &[0], &[]);
    assert_eq!(an_i3.jump_tables[&jmp_i3].targets, cases_i3);

    // (b) `lea rax, [rcx*4 + 0x10]` pre-offset into table at DATA + 0x10.
    let code_off = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.mov(ecx, ecx)?;
        a.lea(rax, rcx * 4 + 0x10)?;
        lea_rip(a, Register::RDX, DATA)?;
        a.movsxd(rcx, dword_ptr(rdx + rax))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_off = find_four_cases(&code_off);
    let jmp_off = find_indirect_jmp(&code_off);
    let mut data_off = vec![0u8; 0x10];
    for &va in &cases_off {
        data_off.extend_from_slice(&((va as i64 - DATA as i64) as i32).to_le_bytes());
    }
    let an_off = analyze(&code_off, &data_off, &[0], &[]);
    let jt_off = an_off.jump_tables.get(&jmp_off).expect("pre-offset lea resolves");
    assert_eq!(jt_off.table, DATA + 0x10);
    assert_eq!(jt_off.targets, cases_off);
}

#[test]
fn resolves_sub_flags_cmp_reg_const_and_cmov_clamp() {
    // (a) `sub` flag guard: `mov eax, ecx; sub ecx, 4; jae def; ... [rdx + rax*4]`.
    let code_sub = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(eax, ecx)?;
        a.sub(ecx, 4)?;
        a.jae(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sub = find_four_cases(&code_sub);
    let jmp_sub = find_indirect_jmp(&code_sub);
    let data_sub = rva_table(cases_sub.map(|va| (va - BASE) as u32));
    let an_sub = analyze(&code_sub, &data_sub, &[0], &[]);
    assert_eq!(an_sub.jump_tables[&jmp_sub].targets, cases_sub);

    // (b) Negative: `dec ecx; jae def` MUST NOT treat `dec` as setting CF!
    let code_dec_cf = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(eax, ecx)?;
        a.dec(ecx)?;
        a.jae(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_dcf = find_four_cases(&code_dec_cf);
    let jmp_dcf = (find_indirect_jmp(&code_dec_cf) - TEXT) as u32;
    let data_dcf = rva_table(cases_dcf.map(|va| (va - BASE) as u32));
    assert_unresolved(&analyze(&code_dec_cf, &data_dcf, &[0], &[]), jmp_dcf);

    // (c) `cmp reg, reg` with constant RHS AND swapped constant LHS.
    let code_cmp_reg = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(r8d, 3)?;
        a.cmp(r8d, ecx)?; // swapped: 3 < ecx -> default
        a.jb(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_cr = find_four_cases(&code_cmp_reg);
    let jmp_cr = find_indirect_jmp(&code_cmp_reg);
    let data_cr = rva_table(cases_cr.map(|va| (va - BASE) as u32));
    let an_cr = analyze(&code_cmp_reg, &data_cr, &[0], &[]);
    assert_eq!(an_cr.jump_tables[&jmp_cr].targets, cases_cr);

    // (d) Branchless `cmov` clamp: `mov edx, 3; cmp ecx, 3; cmova ecx, edx`.
    let code_cmov = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(edx, 3)?;
        a.cmp(ecx, 3)?;
        a.cmova(ecx, edx)?;
        lea_rip(a, Register::R8, BASE)?;
        a.mov(eax, dword_ptr(r8 + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, r8)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_cm = find_four_cases(&code_cmov);
    let jmp_cm = find_indirect_jmp(&code_cmov);
    let data_cm = rva_table(cases_cm.map(|va| (va - BASE) as u32));
    let an_cm = analyze(&code_cmov, &data_cm, &[0], &[]);
    let jt_cm = an_cm.jump_tables.get(&jmp_cm).expect("cmov clamp resolves");
    assert!(!jt_cm.inferred);
    assert_eq!(jt_cm.targets, cases_cm);
}

#[test]
fn resolves_non_byte_shr_width_only_and_classifies_jmp_mem_accurately() {
    // (a) `shr eax, 26` leaves width-only [0..=0x3f] (not 0xff/0xffff) on a 4-entry table ->
    //     must infer the 4-entry extent cleanly!
    let code_shr = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.shr(eax, 26)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_shr = find_four_cases(&code_shr);
    let jmp_shr = find_indirect_jmp(&code_shr);
    let data_shr = rva_table(cases_shr.map(|va| (va - BASE) as u32));
    let an_shr = analyze(&code_shr, &data_shr, &[0], &[(0, code_shr.len() as u32, 0)]);
    let jt_shr = an_shr.jump_tables.get(&jmp_shr).expect("shr width-only infers");
    assert!(jt_shr.inferred);
    assert_eq!(jt_shr.targets, cases_shr);

    // (b) Negative: `movzx eax, cl; cmp eax, 15; ja def` on a 4-entry table must NOT infer,
    //     because the `cmp` guard narrowed the bound (`width_only` must be cleared).
    let code_narrowed = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.movzx(eax, cl)?;
        a.cmp(eax, 15)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_nar = find_four_cases(&code_narrowed);
    let jmp_nar = (find_indirect_jmp(&code_narrowed) - TEXT) as u32;
    let data_nar = rva_table(cases_nar.map(|va| (va - BASE) as u32));
    assert_unresolved(
        &analyze(&code_narrowed, &data_nar, &[0], &[(0, code_narrowed.len() as u32, 0)]),
        jmp_nar,
    );

    // (c) `classify`: `jmp [rdx + rcx*8]` with known constant `rdx` (unbounded/non-code table)
    //     classifies as `TableUnbounded`, whereas live-in `rdx` stays `TableBaseUnknown`.
    let code_known = assemble_at_text(|a| {
        lea_rip(a, Register::RDX, DATA)?;
        a.jmp(qword_ptr(rdx + rcx * 8))?;
        Ok(())
    });
    let jmp_known = find_indirect_jmp(&code_known);
    let bad_data = vec![0x11u8; 32];
    let an_known = analyze(&code_known, &bad_data, &[0], &[]);
    assert_eq!(
        an_known.unresolved_jumps.get(&jmp_known),
        Some(&UnresolvedJump::TableUnbounded)
    );

    let code_unknown = assemble_at_text(|a| {
        a.jmp(qword_ptr(rdx + rcx * 8))?;
        Ok(())
    });
    let jmp_unknown = find_indirect_jmp(&code_unknown);
    let an_unknown = analyze(&code_unknown, &bad_data, &[0], &[]);
    assert_eq!(
        an_unknown.unresolved_jumps.get(&jmp_unknown),
        Some(&UnresolvedJump::TableBaseUnknown)
    );
}

#[test]
fn discover_resolves_diamond_cfg_signed_offset_switch_end_to_end() {
    // End-to-end `discover()` test (via `resolve_in_subgraph` wired in `discover.rs`):
    // signed negative range `[-2, 1]` guarded BEFORE a diamond merge, shifted `+ 2` -> `[0, 3]`
    // AFTER the merge. Neither sole-predecessor trace nor unsigned-only `reach.rs` proves this;
    // the wired dominator-chain fallback must resolve it cleanly!
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut merge = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, -2)?;
        a.jl(def)?;
        a.cmp(ecx, 1)?;
        a.jg(def)?;
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        a.mov(r9d, 1)?;
        a.jmp(merge)?;
        a.set_label(&mut b2)?;
        a.mov(r9d, 2)?;
        a.set_label(&mut merge)?;
        a.add(ecx, 2)?;
        a.movsxd(rax, ecx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases = [ips[0], ips[1], ips[2], ips[3]];
    let jmp_va = find_indirect_jmp(&code);
    let data = rva_table(cases.map(|va| (va - BASE) as u32));
    let an = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let jt = an
        .jump_tables
        .get(&jmp_va)
        .expect("discover resolves signed negative diamond switch end-to-end");
    assert!(!jt.inferred);
    assert_eq!(jt.targets, cases);

    // Negative: clobbering `ecx` in one arm of the diamond MUST NOT resolve as proven.
    let (code_clob, ips_clob) = assemble_labeled(|a, labels| {
        let mut b2 = a.create_label();
        let mut merge = a.create_label();
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, -2)?;
        a.jl(def)?;
        a.cmp(ecx, 1)?;
        a.jg(def)?;
        lea_rip(a, Register::R12, BASE)?;
        a.test(edx, edx)?;
        a.je(b2)?;
        a.mov(ecx, dword_ptr(rdi))?; // clobbers ecx in one diamond arm!
        a.jmp(merge)?;
        a.set_label(&mut b2)?;
        a.mov(r9d, 2)?;
        a.set_label(&mut merge)?;
        a.add(ecx, 2)?;
        a.movsxd(rax, ecx)?;
        a.mov(ecx, dword_ptr(r12 + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        labels.extend([c0, c1, c2, def]);
        Ok(())
    });
    let cases_clob = [ips_clob[0], ips_clob[1], ips_clob[2], ips_clob[3]];
    let jmp_clob = (find_indirect_jmp(&code_clob) - TEXT) as u32;
    let data_clob = rva_table(cases_clob.map(|va| (va - BASE) as u32));
    assert_not_proven(
        &analyze(&code_clob, &data_clob, &[0], &[(0, code_clob.len() as u32, 0)]),
        jmp_clob,
    );
}

use iced_x86::code_asm::*;
use iced_x86::{Decoder, DecoderOptions, Instruction, Register};

use crate::cfg::{Edge, UnresolvedJump};
use crate::code_image::{CodeImage, CodeSection};
use crate::discover::{Analysis, discover};
use crate::pdata::{FunctionRange, FunctionTable};
use crate::reloc::RelocKind;

use super::tests::*;

/// The boot's shape: a loop whose dispatch block starts at a merge. The table base `rsi` is
/// set in the entry block; the index `ecx` arrives as a different constant on every edge into
/// the merge; case 1 parks the base in `rbx`, reuses `rsi` for a stack address and restores it
/// before looping, while `rbx` holds another table address on entry.
/// ```text
/// entry: lea rsi, [rip+DATA]; lea rbx, [rip+DATA+0x40]; xor ecx, ecx; xor eax, eax
/// merge: test edi, edi; je done
///        dec edi; mov r8d, ecx; movsxd rdx, [rsi+r8*4]; add rdx, rsi; jmp rdx
/// case0: add eax, 1;    mov ecx, 1; jmp merge
/// case1: add eax, 10;   mov rbx, rsi; lea rsi, [rsp-8]; mov r9, [rsi]; mov rsi, rbx;
///        mov ecx, 2; jmp merge
/// case2: add eax, 100;  mov ecx, 3; jmp merge
/// case3: add eax, 1000; xor ecx, ecx; jmp merge
/// done:  ret
/// ```
/// `edi` iterations give eax = sum of the visited cases in the order 0, 1, 2, 3, 0, ...
fn merge_switch() -> (Vec<u8>, [u64; 4], u64) {
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut merge = a.create_label();
        let mut done = a.create_label();
        let mut dispatch = a.create_label();
        let mut cases = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        lea_rip(a, Register::RSI, DATA)?;
        lea_rip(a, Register::RBX, DATA + 0x40)?;
        a.xor(ecx, ecx)?;
        a.xor(eax, eax)?;
        a.set_label(&mut merge)?;
        a.test(edi, edi)?;
        a.je(done)?;
        a.dec(edi)?;
        a.mov(r8d, ecx)?;
        a.set_label(&mut dispatch)?;
        a.movsxd(rdx, dword_ptr(rsi + r8 * 4))?;
        a.add(rdx, rsi)?;
        a.jmp(rdx)?;
        a.set_label(&mut cases[0])?;
        a.add(eax, 1)?;
        a.mov(ecx, 1)?;
        a.jmp(merge)?;
        a.set_label(&mut cases[1])?;
        a.add(eax, 10)?;
        a.mov(rbx, rsi)?;
        a.lea(rsi, ptr(rsp - 8))?;
        a.mov(r9, qword_ptr(rsi))?;
        a.mov(rsi, rbx)?;
        a.mov(ecx, 2)?;
        a.jmp(merge)?;
        a.set_label(&mut cases[2])?;
        a.add(eax, 100)?;
        a.mov(ecx, 3)?;
        a.jmp(merge)?;
        a.set_label(&mut cases[3])?;
        a.add(eax, 1000)?;
        a.xor(ecx, ecx)?;
        a.jmp(merge)?;
        a.set_label(&mut done)?;
        a.ret()?;
        labels.extend([cases[0], cases[1], cases[2], cases[3], dispatch]);
        Ok(())
    });
    let cases = [ips[0], ips[1], ips[2], ips[3]];
    let jmp_va = find_indirect_jmp_after(&code, ips[4]);
    (code, cases, jmp_va)
}

#[test]
fn resolves_merge_switch_with_base_carried_through_a_register_copy() {
    // With a `.pdata` owner the base alone resolves it (inferred extent, as before R29).
    let (code, cases, jmp_va) = merge_switch();
    let analysis = analyze(
        &code,
        &signed_table(&cases),
        &[0],
        &[(0, code.len() as u32, 0)],
    );
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("merge switch resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
}

#[test]
fn resolves_merge_switch_from_the_index_constants_on_every_incoming_edge() {
    // Without `.pdata` no extent can be inferred: the bound [0, 3] comes from the constant
    // index on each of the five edges into the merge.
    let (code, cases, jmp_va) = merge_switch();
    let analysis = analyze(&code, &signed_table(&cases), &[0], &[]);
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("bounded by the reaching index values");
    assert!(!jt.inferred);
    assert_eq!(jt.targets, cases);
}

/// A merge whose dispatch reads `ecx`, entered from two guarded paths and (when `third` is
/// set) a third path built by `third`:
/// ```text
/// entry: lea rsi, [rip+DATA]; mov ecx, [rsp+8]; test edx, edx; jne b
///   a:   cmp ecx, 2; ja done; jmp merge
///   b:   and ecx, 3; jmp merge            (or the `third` variant before `jmp merge`)
/// merge: movsxd rax, [rsi+rcx*4]; add rax, rsi; jmp rax
/// cases, done
/// ```
fn guarded_merge(
    path_b: impl FnOnce(&mut CodeAssembler, CodeLabel, CodeLabel) -> Result<(), iced_x86::IcedError>,
) -> (Vec<u8>, [u64; 4], u64) {
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut b = a.create_label();
        let mut merge = a.create_label();
        let mut done = a.create_label();
        let mut helper = a.create_label();
        let mut cases = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        lea_rip(a, Register::RSI, DATA)?;
        a.mov(ecx, dword_ptr(rsp + 8))?;
        a.test(edx, edx)?;
        a.jne(b)?;
        a.cmp(ecx, 2)?;
        a.ja(done)?;
        a.jmp(merge)?;
        a.set_label(&mut b)?;
        path_b(a, done, helper)?;
        a.jmp(merge)?;
        a.set_label(&mut merge)?;
        a.mov(ecx, ecx)?;
        a.movsxd(rax, dword_ptr(rsi + rcx * 4))?;
        a.add(rax, rsi)?;
        a.jmp(rax)?;
        for (i, case) in cases.iter_mut().enumerate() {
            a.set_label(case)?;
            a.mov(eax, 0x20 + i as u32)?;
            a.ret()?;
        }
        a.set_label(&mut done)?;
        a.xor(eax, eax)?;
        a.ret()?;
        a.set_label(&mut helper)?;
        a.ret()?;
        labels.extend([cases[0], cases[1], cases[2], cases[3], merge]);
        Ok(())
    });
    let cases = [ips[0], ips[1], ips[2], ips[3]];
    let jmp_va = find_indirect_jmp_after(&code, ips[4]);
    (code, cases, jmp_va)
}

#[test]
fn resolves_switch_bounded_by_different_guards_on_each_incoming_path() {
    // Path a: `cmp ecx, 2; ja done` (<= 2); path b: `and ecx, 3` (<= 3): the larger bound.
    let (code, cases, jmp_va) = guarded_merge(|a, _, _| a.and(ecx, 3));
    let analysis = analyze(&code, &signed_table(&cases), &[0], &[]);
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("bounded on both paths");
    assert!(!jt.inferred);
    assert_eq!(jt.targets, cases);
}

#[test]
fn merge_switch_with_an_unguarded_path_stays_unresolved() {
    // Path b leaves the loaded index unbounded.
    let (code, cases, jmp_va) = guarded_merge(|a, _, _| a.nop());
    let analysis = analyze(&code, &signed_table(&cases), &[0], &[]);
    assert!(!analysis.jump_tables.contains_key(&jmp_va));
    assert_eq!(
        analysis.unresolved_jumps.get(&jmp_va),
        Some(&UnresolvedJump::TableUnbounded)
    );
}

#[test]
fn merge_switch_with_a_guard_on_the_wrong_register_stays_unresolved() {
    let (code, cases, jmp_va) = guarded_merge(|a, done, _| {
        a.cmp(edx, 3)?;
        a.ja(done)
    });
    let analysis = analyze(&code, &signed_table(&cases), &[0], &[]);
    assert!(!analysis.jump_tables.contains_key(&jmp_va));
}

#[test]
fn merge_switch_with_the_base_overwritten_after_the_guard_stays_unresolved() {
    // Path b bounds the index, then replaces the base with a loaded pointer.
    let (code, cases, jmp_va) = guarded_merge(|a, _, _| {
        a.and(ecx, 3)?;
        a.mov(rsi, qword_ptr(rsp + 16))
    });
    let analysis = analyze(&code, &signed_table(&cases), &[0], &[]);
    assert!(!analysis.jump_tables.contains_key(&jmp_va));
    assert_eq!(
        analysis.unresolved_jumps.get(&jmp_va),
        Some(&UnresolvedJump::TableBaseUnknown)
    );
}

#[test]
fn merge_switch_with_conflicting_bases_stays_unresolved() {
    // Path b bounds the index but points the base at another table.
    let (code, cases, jmp_va) = guarded_merge(|a, _, _| {
        a.and(ecx, 3)?;
        lea_rip(a, Register::RSI, DATA + 0x10)
    });
    let mut data = signed_table(&cases);
    data.extend(signed_table(&cases));
    let analysis = analyze(&code, &data, &[0], &[]);
    assert!(!analysis.jump_tables.contains_key(&jmp_va));
    assert_eq!(
        analysis.unresolved_jumps.get(&jmp_va),
        Some(&UnresolvedJump::TableBaseUnknown)
    );
}

#[test]
fn merge_switch_with_an_index_reloaded_after_a_call_stays_unresolved() {
    // Path b bounds ecx, spills it, calls (which may change the slot) and reloads it.
    let (code, cases, jmp_va) = guarded_merge(|a, _, helper| {
        a.and(ecx, 3)?;
        a.mov(dword_ptr(rsp + 0x20), ecx)?;
        a.call(helper)?;
        a.mov(ecx, dword_ptr(rsp + 0x20))
    });
    let analysis = analyze(&code, &signed_table(&cases), &[0], &[]);
    assert!(!analysis.jump_tables.contains_key(&jmp_va));
}

#[test]
fn large_loop_switch_keeps_its_table_once_the_cases_are_discovered() {
    // A dispatch loop (base in r14 before the loop, `cmp ecx, N-1; ja` guard at the merge)
    // whose cases, once discovered, put more than 512 blocks behind the merge: every case
    // branches and jumps back to the merge. The table must survive the final verification.
    const CASES: usize = 200;
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut merge = a.create_label();
        let mut done = a.create_label();
        let mut cases: Vec<CodeLabel> = (0..CASES).map(|_| a.create_label()).collect();
        lea_rip(a, Register::R14, DATA)?;
        a.xor(eax, eax)?;
        a.set_label(&mut merge)?;
        a.test(edi, edi)?;
        a.je(done)?;
        a.dec(edi)?;
        a.movzx(ecx, byte_ptr(rsi))?;
        a.inc(rsi)?;
        a.cmp(ecx, (CASES - 1) as u32)?;
        a.ja(merge)?;
        a.movsxd(rcx, dword_ptr(r14 + rcx * 4))?;
        a.add(rcx, r14)?;
        a.jmp(rcx)?;
        for (i, case) in cases.iter_mut().enumerate() {
            let mut skip = a.create_label();
            a.set_label(case)?;
            a.test(edx, edx)?;
            a.je(skip)?;
            a.add(eax, i as u32)?;
            a.set_label(&mut skip)?;
            a.inc(eax)?;
            a.jmp(merge)?;
        }
        a.set_label(&mut done)?;
        a.ret()?;
        labels.extend(cases.iter().copied());
        Ok(())
    });
    let jmp_va = find_indirect_jmp(&code);
    let analysis = analyze(
        &code,
        &signed_table(&ips),
        &[0],
        &[(0, code.len() as u32, 0)],
    );
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("table kept after the cases join the loop");
    assert!(!jt.inferred);
    assert_eq!(jt.targets, ips);
    let blocks = analysis.functions[&TEXT].blocks.len();
    assert!(blocks > 512, "{blocks} blocks");
}

// ---- R39: `!=` guard at the end of a masked range, behind a loop merge ------------------

/// A 15-case table indexed by `r10`, masked to `[0, 15]` and with `15` sent to the default
/// before a loop that leaves `r10` alone, so the slice stops at the loop header. The index
/// reaches `rcx` as `movzx ecx, r10b` (`byte_index`; the slice alone sees only the byte's width)
/// or as `mov ecx, r10d` (the slice alone sees no bound at all):
/// ```text
/// entry: and r10d, 0xf; cmp r10, 0xf; je default
///        xor esi, esi
/// loop:  inc rsi; cmp rsi, r11; jne loop
///        movzx ecx, r10b | mov ecx, r10d; lea rdx, [rip+DATA]; movsxd rcx, [rdx+rcx*4]; add rcx, rdx; jmp rcx
/// cases 0..=14: mov eax, 0x20+i; ret
/// default: xor eax, eax; ret
/// ```
fn not_equal_guarded_loop_switch(byte_index: bool) -> (Vec<u8>, Vec<u64>, u64) {
    const CASES: usize = 15;
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut lp = a.create_label();
        let mut default = a.create_label();
        let mut cases: Vec<CodeLabel> = (0..CASES).map(|_| a.create_label()).collect();
        a.and(r10d, 0xf)?;
        a.cmp(r10, 0xf)?;
        a.je(default)?;
        a.xor(esi, esi)?;
        a.set_label(&mut lp)?;
        a.inc(rsi)?;
        a.cmp(rsi, r11)?;
        a.jne(lp)?;
        if byte_index {
            a.movzx(ecx, r10b)?;
        } else {
            a.mov(ecx, r10d)?;
        }
        lea_rip(a, Register::RDX, DATA)?;
        a.movsxd(rcx, dword_ptr(rdx + rcx * 4))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        for (i, case) in cases.iter_mut().enumerate() {
            a.set_label(case)?;
            a.mov(eax, 0x20 + i as u32)?;
            a.ret()?;
        }
        a.set_label(&mut default)?;
        a.xor(eax, eax)?;
        a.ret()?;
        labels.extend(cases.iter().copied());
        Ok(())
    });
    let jmp_va = find_indirect_jmp(&code);
    (code, ips, jmp_va)
}

#[test]
fn resolves_masked_index_excluded_at_its_top_by_a_not_equal_guard_before_a_loop() {
    // With `.pdata` the slice alone infers the extent (from the byte width for `movzx`, from
    // nothing for `mov`); the bound proven by the reaching `!=` guard must replace it.
    for byte_index in [true, false] {
        let (code, cases, jmp_va) = not_equal_guarded_loop_switch(byte_index);
        assert_eq!(cases.len(), 15);
        // Entry 15 (right after the 15 cases) is a zero offset: the table itself, not code.
        let data = signed_table(&cases);
        assert_eq!(data.len(), 16 * 4);
        for ranges in [&[][..], &[(0, code.len() as u32, 0)]] {
            let analysis = analyze(&code, &data, &[0], ranges);
            let jt = analysis.jump_tables.get(&jmp_va).unwrap_or_else(|| {
                panic!("15-case table resolved (byte {byte_index}, ranges {ranges:?})")
            });
            assert!(!jt.inferred, "bound proven, not inferred: {jt:#x?}");
            assert_eq!(jt.table, DATA);
            assert_eq!(jt.targets, cases);
            assert!(!analysis.unresolved_jumps.contains_key(&jmp_va));
            let succs = jump_successors(&analysis.functions[&TEXT], jmp_va);
            assert!(
                !succs.contains(&Edge::IndirectJump { slot: None }),
                "no run-time dispatch fallback: {succs:x?}"
            );
            assert_eq!(succs.len(), 15, "{succs:x?}");
        }
    }
}

#[test]
fn not_equal_guard_on_an_interior_value_leaves_the_sentinel_unproven() {
    // `cmp r10, 7; je default` excludes an interior value only: [0, 15] still reaches the
    // non-code entry 15, so no proven table may be claimed.
    for byte_index in [true, false] {
        let (mut code, cases, jmp_va) = not_equal_guarded_loop_switch(byte_index);
        // `cmp r10, 0xf` is `49 83 fa 0f` right after `and r10d, 0xf` (`41 83 e2 0f`).
        assert_eq!(&code[4..8], &[0x49, 0x83, 0xfa, 0x0f]);
        code[7] = 7;
        for ranges in [&[][..], &[(0, code.len() as u32, 0)]] {
            let analysis = analyze(&code, &signed_table(&cases), &[0], ranges);
            assert_not_proven(&analysis, (jmp_va - TEXT) as u32);
        }
    }
}

/// `A: lea rdx, [DATA]; jmp [rdx + rcx*8]` (no guard) and four `ret` functions at
/// TEXT+0x20/0x30/0x40/0x50, each its own `.pdata` function. Returns the analysis and `A`'s jmp.
fn fn_table_analysis(slots: &[u64], relocated: &[usize]) -> (Analysis, u64) {
    fn_table_analysis_with(slots, relocated, true)
}

fn fn_table_analysis_with(
    slots: &[u64],
    relocated: &[usize],
    callee_pdata: bool,
) -> (Analysis, u64) {
    let mut code = vec![0xcc_u8; 0x60];
    code[..3].copy_from_slice(&[0x48, 0x8d, 0x15]);
    let disp = (DATA - (TEXT + 7)) as u32;
    code[3..7].copy_from_slice(&disp.to_le_bytes());
    code[7..10].copy_from_slice(&[0xff, 0x24, 0xca]);
    for at in [0x20, 0x30, 0x40, 0x50] {
        code[at] = 0xc3;
    }
    let data: Vec<u8> = slots.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut image = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code, true),
            CodeSection::new(DATA, &data, false),
        ],
        vec![TEXT],
    );
    let range = |start: u64, end: u64| FunctionRange {
        start: TEXT + start,
        end: TEXT + end,
        function: TEXT + start,
    };
    let mut ranges = vec![range(0, 0x20)];
    if callee_pdata {
        ranges.extend([
            range(0x20, 0x30),
            range(0x30, 0x40),
            range(0x40, 0x50),
            range(0x50, 0x60),
        ]);
    }
    image.function_table = FunctionTable::new(ranges);
    image.data_relocs = relocated.iter().map(|&i| DATA + 8 * i as u64).collect();
    (discover(&image), TEXT + 7)
}

#[test]
fn function_pointer_table_without_a_guard_becomes_a_bounded_tail_call_switch() {
    let f = |off: u64| TEXT + off;
    // Three function starts, then a pointer into the middle of a function: the table ends.
    let slots = [f(0x20), f(0x30), f(0x40), f(0x51), f(0x50)];
    let (analysis, jmp) = fn_table_analysis(&slots, &[0, 1, 2, 3, 4]);
    let jt = analysis.jump_tables.get(&jmp).expect("fn table resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, [f(0x20), f(0x30), f(0x40)]);
    assert!(
        jt.inferred,
        "no guard: the extent is inferred, never proven"
    );
    assert!(!analysis.unresolved_jumps.contains_key(&jmp));
    let a = &analysis.functions[&TEXT];
    assert_eq!(
        jump_successors(a, jmp),
        [
            Edge::TailCall(f(0x20)),
            Edge::TailCall(f(0x30)),
            Edge::TailCall(f(0x40))
        ]
    );
    for off in [0x20, 0x30, 0x40] {
        assert!(
            analysis.functions.contains_key(&f(off)),
            "{off:#x} is a function"
        );
    }
    assert!(!analysis.functions.contains_key(&f(0x50)));
}

#[test]
fn function_pointer_table_of_leaf_functions_without_pdata() {
    let f = |off: u64| TEXT + off;
    // Leaf functions have no `.pdata`: aligned starts after padding count, a mid-function
    // address (0x31, not aligned) ends the table.
    let slots = [f(0x20), f(0x30), f(0x40), f(0x51), f(0x50)];
    let (analysis, jmp) = fn_table_analysis_with(&slots, &[0, 1, 2, 3, 4], false);
    let jt = analysis
        .jump_tables
        .get(&jmp)
        .expect("leaf fn table resolved");
    assert_eq!(jt.targets, [f(0x20), f(0x30), f(0x40)]);
    for off in [0x20, 0x30, 0x40] {
        assert!(
            analysis.functions.contains_key(&f(off)),
            "{off:#x} is a function"
        );
    }
}

#[test]
fn function_pointer_table_stops_at_the_first_unrelocated_slot() {
    let f = |off: u64| TEXT + off;
    let slots = [f(0x20), f(0x30), f(0x40), f(0x50)];
    let (analysis, jmp) = fn_table_analysis(&slots, &[0, 1, 3]);
    let jt = analysis.jump_tables.get(&jmp).expect("resolved");
    assert_eq!(jt.targets, [f(0x20), f(0x30)]);
}

#[test]
fn function_pointer_table_needs_relocations_and_two_entries() {
    let f = |off: u64| TEXT + off;
    let slots = [f(0x20), f(0x30), f(0x40)];
    // No relocation data: nothing is recognised.
    let (analysis, jmp) = fn_table_analysis(&slots, &[]);
    assert!(analysis.jump_tables.is_empty());
    assert!(analysis.unresolved_jumps.contains_key(&jmp));
    // A single leading function start is not a table.
    let (analysis, _) = fn_table_analysis(&[f(0x20), 0, f(0x40)], &[0, 1, 2]);
    assert!(analysis.jump_tables.is_empty());
    // A value that is not a function start at slot 0 or 1.
    let (analysis, _) = fn_table_analysis(&[f(0x20), f(0x31), f(0x40)], &[0, 1, 2]);
    assert!(analysis.jump_tables.is_empty());
}

#[test]
fn unresolved_jumps_are_classified() {
    // Three functions: `jmp [rcx+8]`, `mov rax, [rcx]; jmp rax`, and `jmp rcx`.
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut f1 = a.create_label();
        let mut f2 = a.create_label();
        let mut f3 = a.create_label();
        a.set_label(&mut f1)?;
        a.jmp(qword_ptr(rcx + 8))?;
        a.set_label(&mut f2)?;
        a.mov(rax, qword_ptr(rcx))?;
        a.jmp(rax)?;
        a.set_label(&mut f3)?;
        a.add(rcx, 0x40)?;
        a.jmp(rdx)?;
        labels.extend([f1, f2, f3]);
        Ok(())
    });
    let entries: Vec<u32> = ips.iter().map(|&va| (va - TEXT) as u32).collect();
    let analysis = analyze(&code, &[0; 16], &entries, &[]);
    let kinds: Vec<UnresolvedJump> = analysis.unresolved_jumps.values().copied().collect();
    assert_eq!(
        kinds,
        [
            UnresolvedJump::MemoryOperand,
            UnresolvedJump::LoadedPointer,
            UnresolvedJump::RegisterLiveIn,
        ]
    );
}

// ---- R44: checked bounds, determinism, entry caps & slice-budget hardening -----------------

#[test]
fn r44_checked_arithmetic_rejects_rva_va_wraparound_and_short_chunks() {
    use super::{EntryEncoding, checked_disp_add, checked_rip_target, infer_extent, read};

    // Truncated chunks never panic.
    let enc_u32 = EntryEncoding::Unsigned32 { base: BASE };
    let enc_i32 = EntryEncoding::Signed32 { base: BASE };
    let enc_abs = EntryEncoding::Absolute64;
    assert_eq!(enc_u32.decode(&[]), None);
    assert_eq!(enc_u32.decode(&[1, 2, 3]), None);
    assert_eq!(enc_i32.decode(&[1, 2]), None);
    assert_eq!(enc_abs.decode(&[0; 7]), None);

    // Unsigned32 overflow past u64::MAX is rejected instead of wrapping into low memory.
    let high_u32 = EntryEncoding::Unsigned32 {
        base: u64::MAX - 0x10,
    };
    assert_eq!(high_u32.decode(&0x20u32.to_le_bytes()), None);
    assert_eq!(high_u32.decode(&0x10u32.to_le_bytes()), Some(u64::MAX));

    // Signed32 underflow below 0 and overflow past u64::MAX are rejected.
    let low_i32 = EntryEncoding::Signed32 { base: 0x10 };
    assert_eq!(low_i32.decode(&(-0x20i32).to_le_bytes()), None);
    assert_eq!(low_i32.decode(&(-0x10i32).to_le_bytes()), Some(0));
    let high_i32 = EntryEncoding::Signed32 {
        base: u64::MAX - 0x10,
    };
    assert_eq!(high_i32.decode(&0x20i32.to_le_bytes()), None);
    assert_eq!(high_i32.decode(&0x10i32.to_le_bytes()), Some(u64::MAX));

    // Signed displacement addition rejects wraparound in both directions.
    assert_eq!(checked_disp_add(BASE, 0x2000), Some(BASE + 0x2000));
    assert_eq!(
        checked_disp_add(BASE + 0x2000, (-0x1000i64) as u64),
        Some(BASE + 0x1000)
    );
    assert_eq!(checked_disp_add(0x10, (-0x20i64) as u64), None);
    assert_eq!(checked_disp_add(u64::MAX - 0x10, 0x20), None);

    // Wrapping RIP-relative LEA near u64::MAX is rejected.
    let lea_plus_100 = [0x48, 0x8d, 0x15, 0x00, 0x01, 0x00, 0x00]; // lea rdx, [rip + 0x100]
    let mut dec_ok = Decoder::with_ip(64, &lea_plus_100, BASE + 0x1000, DecoderOptions::NONE);
    assert_eq!(
        checked_rip_target(&dec_ok.decode()),
        Some(BASE + 0x1007 + 0x100)
    );
    let mut dec_wrap = Decoder::with_ip(64, &lea_plus_100, u64::MAX - 0x20, DecoderOptions::NONE);
    assert_eq!(checked_rip_target(&dec_wrap.decode()), None);

    // `read` rejects zero-length reads and VA wraparound across u64::MAX.
    let tail_bytes = [0x90u8; 16];
    let wrap_image = CodeImage::new(
        u64::MAX - 16,
        vec![CodeSection::new(u64::MAX - 8, &tail_bytes, false)],
        vec![],
    );
    assert_eq!(read(&wrap_image, u64::MAX - 8, 0), None);
    assert_eq!(read(&wrap_image, u64::MAX - 8, 12), None);
    assert_eq!(read(&wrap_image, u64::MAX - 8, 8).map(<[u8]>::len), Some(8));

    // `infer_extent` near u64::MAX stops cleanly without overflowing `va += entry_size`.
    let code = [0xff, 0xe1, 0xc3, 0xc3]; // jmp rcx; ret; ret
    let code_va = u64::MAX - 0x200;
    let table_va = u64::MAX - 8;
    let target_a = code_va + 2;
    let target_b = code_va + 3;
    let mut table_bytes = Vec::new();
    table_bytes.extend_from_slice(&((target_a - code_va) as u32).to_le_bytes());
    table_bytes.extend_from_slice(&((target_b - code_va) as u32).to_le_bytes());
    let mut high_image = CodeImage::new(
        code_va,
        vec![
            CodeSection::new(code_va, &code, true),
            CodeSection::new(table_va, &table_bytes, false),
        ],
        vec![code_va],
    );
    high_image.function_table = FunctionTable::new(vec![FunctionRange {
        start: code_va,
        end: code_va + code.len() as u64,
        function: code_va,
    }]);
    let jmp = Decoder::with_ip(64, &code, code_va, DecoderOptions::NONE).decode();
    let inferred = infer_extent(
        &high_image,
        &jmp,
        code_va,
        table_va,
        EntryEncoding::Unsigned32 { base: code_va },
        None,
        16,
    )
    .expect("two valid entries before u64::MAX resolve without overflowing");
    assert_eq!(inferred.targets, [target_a, target_b]);
}

#[test]
fn r44_bit_width_helpers_and_malformed_traces_never_panic() {
    use super::{Slicer, classify, mask, max_signed, min_signed, resolve, sign_extend};
    use iced_x86::Mnemonic;

    // Zero and oversized bit widths never panic on shift overflow.
    assert_eq!(mask(0), 0);
    assert_eq!(mask(64), u64::MAX);
    assert_eq!(mask(128), u64::MAX);
    assert_eq!(sign_extend(0xff, 0), 0);
    assert_eq!(sign_extend(0xff, 8), -1);
    assert_eq!(min_signed(0), 0);
    assert_eq!(max_signed(0), 0);
    assert!(Slicer::cmp_imm_fact(Mnemonic::Ja, false, 3, 0).is_none());
    assert!(Slicer::cmp_imm_fact(Mnemonic::Ja, false, 3, 128).is_none());

    // Empty trace and invalid Instruction::default() never panic.
    let image = CodeImage::new(BASE, vec![], vec![]);
    assert!(resolve(&image, &[]).is_none());
    assert_eq!(classify(&image, &[]), UnresolvedJump::Computed);

    let invalid = Instruction::default();
    let bad_trace = [super::Step {
        instr: &invalid,
        taken: None,
    }];
    assert!(resolve(&image, &bad_trace).is_none());
    assert_eq!(classify(&image, &bad_trace), UnresolvedJump::Computed);
}

#[test]
fn r44_deterministic_target_ordering_and_sorted_unique_targets() {
    use super::sorted_unique_targets;

    // 6-entry table with reversed and duplicated case targets.
    let code = assemble_at_text(|a| {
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
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let slot_targets = [cases[2], cases[0], cases[2], cases[1], cases[0], cases[3]];
    let data = rva_table(slot_targets.map(|va| (va - BASE) as u32));

    let run_a = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let run_b = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    assert_eq!(run_a, run_b);

    let jt = run_a
        .jump_tables
        .get(&jmp_va)
        .expect("switch with reversed/duplicate targets resolved");
    // Table-slot order is preserved for JumpTableEntry relocations.
    assert_eq!(jt.targets, slot_targets);
    // Canonical sorted unique target view is strictly ascending and deduplicated.
    let canonical = sorted_unique_targets(jt);
    let mut expected = cases.to_vec();
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(canonical, expected);
    assert_eq!(
        jump_successors(&run_a.functions[&TEXT], jmp_va),
        expected
            .iter()
            .copied()
            .map(Edge::JumpTable)
            .collect::<Vec<_>>()
    );

    // Duplicate `!=` guards on the upper bound still trim deterministically.
    let code_neq = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.and(ecx, 3)?;
        a.cmp(ecx, 3)?;
        a.je(def)?;
        a.cmp(ecx, 3)?;
        a.je(def)?;
        a.cmp(ecx, 2)?;
        a.je(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let neq_cases = find_four_cases(&code_neq);
    let neq_jmp = find_indirect_jmp(&code_neq);
    let neq_data = rva_table(neq_cases[..2].iter().map(|va| (va - BASE) as u32));
    let neq_analysis = analyze(&code_neq, &neq_data, &[0], &[(0, code_neq.len() as u32, 0)]);
    let neq_jt = neq_analysis
        .jump_tables
        .get(&neq_jmp)
        .expect("duplicate NotEqual guards trim deterministically");
    assert!(!neq_jt.inferred);
    assert_eq!(neq_jt.targets, neq_cases[..2]);
}

#[test]
fn r44_bounded_entry_caps_and_slicer_step_budget() {
    use super::{
        EntryEncoding, MAX_INFERRED_ENTRIES, MAX_JUMP_TABLE_ENTRIES, classify, infer_extent,
        resolve,
    };

    // 1) Proven bound exceeding MAX_JUMP_TABLE_ENTRIES is rejected cleanly.
    let code_over_cap = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, MAX_JUMP_TABLE_ENTRIES as u32)?; // 0..=65536 => 65537 entries > cap
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let over_cases = find_four_cases(&code_over_cap);
    let over_jmp = (find_indirect_jmp(&code_over_cap) - TEXT) as u32;
    let over_data = rva_table(over_cases.map(|va| (va - BASE) as u32));
    assert_unresolved(&analyze(&code_over_cap, &over_data, &[0], &[]), over_jmp);

    // 2) Inferred extent strictly caps at MAX_INFERRED_ENTRIES and rejects limit < 2.
    let (loop_code, loop_cases, loop_jmp) = loop_remainder_switch();
    let big_data = rva_table(std::iter::repeat_n(
        (loop_cases[0] - BASE) as u32,
        MAX_INFERRED_ENTRIES + 32,
    ));
    let big_analysis = analyze(
        &loop_code,
        &big_data,
        &[0],
        &[(0, loop_code.len() as u32, 0)],
    );
    let big_jt = big_analysis
        .jump_tables
        .get(&loop_jmp)
        .expect("large inferred table resolved up to cap");
    assert!(big_jt.inferred);
    assert_eq!(big_jt.targets.len(), MAX_INFERRED_ENTRIES);

    let mut img = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &loop_code, true),
            CodeSection::new(DATA, &big_data, false),
        ],
        vec![TEXT],
    );
    img.function_table = FunctionTable::new(vec![FunctionRange {
        start: TEXT,
        end: TEXT + loop_code.len() as u64,
        function: TEXT,
    }]);
    let mut dec = Decoder::with_ip(64, &loop_code, TEXT, DecoderOptions::NONE);
    let mut jmp_instr = Instruction::default();
    while dec.can_decode() {
        let i = dec.decode();
        if i.ip() == loop_jmp {
            jmp_instr = i;
            break;
        }
    }
    assert!(
        infer_extent(
            &img,
            &jmp_instr,
            loop_jmp,
            DATA,
            EntryEncoding::Unsigned32 { base: BASE },
            None,
            1,
        )
        .is_none()
    );

    // 3) Adversarial exponential-fanout `add rax, rax` chain hits MAX_SLICE_STEPS cleanly.
    let fanout_code = assemble_at_text(|a| {
        for _ in 0..24 {
            a.add(rax, rax)?;
        }
        a.jmp(rax)?;
        Ok(())
    });
    let fanout_img = CodeImage::new(
        BASE,
        vec![CodeSection::new(TEXT, &fanout_code, true)],
        vec![TEXT],
    );
    let mut dec = Decoder::with_ip(64, &fanout_code, TEXT, DecoderOptions::NONE);
    let mut instrs = Vec::new();
    while dec.can_decode() {
        instrs.push(dec.decode());
    }
    let steps: Vec<super::Step<'_>> = instrs
        .iter()
        .map(|instr| super::Step { instr, taken: None })
        .collect();
    assert!(resolve(&fanout_img, &steps).is_none());
    assert_eq!(classify(&fanout_img, &steps), UnresolvedJump::Computed);
}

#[test]
fn r44_truncated_tables_and_malformed_leaf_gaps_return_none() {
    use super::{EntryEncoding, infer_extent};

    // 1) Truncated 32-bit RVA table (missing 1..3 bytes of final entry).
    let code = switch_code(TEXT_RVA, DATA_RVA);
    let full_data = case_table(TEXT_RVA);
    for cut in 1..=3 {
        let truncated = &full_data[..full_data.len() - cut];
        assert_unresolved(&analyze(&code, truncated, &[0], &[]), 0x19);
    }

    // 2) Truncated 64-bit pointer table (missing final 4 bytes).
    let code_abs = assemble_at_text(|a| {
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
        a.mov(rax, qword_ptr(rdx + rax * 8))?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_abs = find_four_cases(&code_abs);
    let jmp_abs = (find_indirect_jmp(&code_abs) - TEXT) as u32;
    let data_abs: Vec<u8> = cases_abs.iter().flat_map(|&va| va.to_le_bytes()).collect();
    assert_unresolved(
        &analyze(&code_abs, &data_abs[..data_abs.len() - 4], &[0], &[]),
        jmp_abs,
    );

    // 3) Truncated 16-bit word index table (odd byte length, missing 1 byte of last u16).
    let code_word = assemble_at_text(|a| {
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
        a.movzx(eax, word_ptr(rdx + rax * 2 + (DATA_RVA + 0x20) as i32))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_word = find_four_cases(&code_word);
    let jmp_word = (find_indirect_jmp(&code_word) - TEXT) as u32;
    let mut data_word = rva_table(cases_word.map(|va| (va - BASE) as u32));
    data_word.resize(0x20, 0xcc);
    data_word.extend_from_slice(&[0, 0, 1, 0, 2, 0, 3]); // 7 bytes instead of 8!
    assert_unresolved(&analyze(&code_word, &data_word, &[0], &[]), jmp_word);

    // 4) Malformed / inverted leaf gap returns None cleanly without panicking.
    let leaf_code = [0xff, 0xe1, 0xc3, 0xc3];
    let leaf_data = rva_table([TEXT_RVA + 2, TEXT_RVA + 3]);
    let mut leaf_img = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &leaf_code, true),
            CodeSection::new(DATA, &leaf_data, false),
        ],
        vec![TEXT],
    );
    leaf_img.function_table = FunctionTable::new(vec![
        FunctionRange {
            start: TEXT - 0x20,
            end: TEXT - 0x10,
            function: TEXT - 0x20,
        },
        FunctionRange {
            start: TEXT + 0x10,
            end: TEXT + 0x20,
            function: TEXT + 0x10,
        },
    ]);
    let jmp = Decoder::with_ip(64, &leaf_code, TEXT, DecoderOptions::NONE).decode();
    // Inverted leaf extent (entry > next).
    assert!(
        infer_extent(
            &leaf_img,
            &jmp,
            TEXT,
            DATA,
            EntryEncoding::Unsigned32 { base: BASE },
            Some((TEXT + 0x10, TEXT)),
            16,
        )
        .is_none()
    );
    // Jump whose next_ip equals the end of the leaf extent (empty post-dispatch span).
    assert!(
        infer_extent(
            &leaf_img,
            &jmp,
            TEXT,
            DATA,
            EntryEncoding::Unsigned32 { base: BASE },
            Some((TEXT, jmp.next_ip())),
            16,
        )
        .is_none()
    );
}
/// Two copies of one value made before a merge (`mov ebx, edx; mov r14d, edx`), the guard on
/// one and the table indexed by the other. On one incoming path a call clobbers the common
/// source: the copies are still copies of each other, so the guard bounds the index.
#[test]
fn resolves_switch_indexed_by_a_sibling_copy_across_a_call() {
    let lea_disp = (i64::from(DATA_RVA) - i64::from(TEXT_RVA + 0x1a)) as i32;
    let code = [
        &[0x89, 0xd3][..],               // 0: mov ebx, edx
        &[0x41, 0x89, 0xd6],             // 2: mov r14d, edx
        &[0x85, 0xc9],                   // 5: test ecx, ecx
        &[0x74, 0x05],                   // 7: je e
        &[0xe8, 0x24, 0x00, 0x00, 0x00], // 9: call 32 (clobbers rdx)
        &[0x83, 0xfb, 0x03],             // e: cmp ebx, 3
        &[0x77, 0x1c],                   // 11: ja 2f
        &[0x48, 0x8d, 0x05],             // 13: lea rax, [table]
        &lea_disp.to_le_bytes(),         //
        &[0x4a, 0x63, 0x0c, 0xb0],       // 1a: movsxd rcx, [rax+r14*4]
        &[0x48, 0x01, 0xc1],             // 1e: add rcx, rax
        &[0xff, 0xe1],                   // 21: jmp rcx
        &[0x31, 0xc0, 0xc3],             // 23: case 0
        &[0x31, 0xc0, 0xc3],             // 26: case 1
        &[0x31, 0xc0, 0xc3],             // 29: case 2
        &[0x31, 0xc0, 0xc3],             // 2c: case 3
        &[0x31, 0xc0, 0xc3],             // 2f: default
        &[0xc3],                         // 32: callee
    ]
    .concat();
    let cases = [0x23u32, 0x26, 0x29, 0x2c];
    let mut data: Vec<u8> = cases
        .iter()
        .flat_map(|&c| ((TEXT_RVA + c) as i32 - DATA_RVA as i32).to_le_bytes())
        .collect();
    // A fifth in-code entry past the bound must not be read.
    data.extend_from_slice(&((TEXT_RVA + 0x2f) as i32 - DATA_RVA as i32).to_le_bytes());
    let analysis = analyze(&code, &data, &[0], &[]);
    let table = analysis
        .jump_tables
        .get(&(TEXT + 0x21))
        .expect("sibling-copy-indexed switch resolves");
    assert!(!table.inferred);
    assert_eq!(table.targets, cases.map(|c| TEXT + u64::from(c)).to_vec());
}

/// The merge in front of a switch gains its second incoming edge only once an earlier switch
/// resolves (its case calls, then falls into the merge). The first match of the later switch
/// sees the one early path, whose facts prove no bound; it is matched again once its slice
/// changes, and then the guard on a sibling copy bounds it.
#[test]
fn retries_a_switch_whose_merge_gains_an_edge_from_a_later_table() {
    let t1 = DATA_RVA;
    let t2 = DATA_RVA + 16;
    let lea1 = (i64::from(t1) - i64::from(TEXT_RVA + 0x11)) as i32;
    let lea2 = (i64::from(t2) - i64::from(TEXT_RVA + 0x2b)) as i32;
    let code = [
        &[0x89, 0xd3][..],               // 0: mov ebx, edx
        &[0x41, 0x89, 0xd6],             // 2: mov r14d, edx
        &[0x83, 0xfa, 0x04],             // 5: cmp edx, 4
        &[0x73, 0x15],                   // 8: jae 1f
        &[0x48, 0x8d, 0x05],             // a: lea rax, [t1]
        &lea1.to_le_bytes(),             //
        &[0x4a, 0x63, 0x0c, 0xb0],       // 11: movsxd rcx, [rax+r14*4]
        &[0x48, 0x01, 0xc1],             // 15: add rcx, rax
        &[0xff, 0xe1],                   // 18: jmp rcx
        &[0xe8, 0x24, 0x00, 0x00, 0x00], // 1a: call 43 (the only case of t1)
        &[0x83, 0xfb, 0x03],             // 1f: cmp ebx, 3 (merge)
        &[0x77, 0x1c],                   // 22: ja 40
        &[0x48, 0x8d, 0x05],             // 24: lea rax, [t2]
        &lea2.to_le_bytes(),             //
        &[0x4a, 0x63, 0x0c, 0xb0],       // 2b: movsxd rcx, [rax+r14*4]
        &[0x48, 0x01, 0xc1],             // 2f: add rcx, rax
        &[0xff, 0xe1],                   // 32: jmp rcx
        &[0x31, 0xc0, 0xc3],             // 34: case 0
        &[0x31, 0xc0, 0xc3],             // 37: case 1
        &[0x31, 0xc0, 0xc3],             // 3a: case 2
        &[0x31, 0xc0, 0xc3],             // 3d: case 3
        &[0x31, 0xc0, 0xc3],             // 40: default
        &[0xc3],                         // 43: callee
    ]
    .concat();
    let rel = |c: u32, base: u32| ((TEXT_RVA + c) as i32 - base as i32).to_le_bytes();
    let mut data: Vec<u8> = (0..4).flat_map(|_| rel(0x1a, t1)).collect();
    let cases = [0x34u32, 0x37, 0x3a, 0x3d];
    data.extend(cases.iter().flat_map(|&c| rel(c, t2)));
    data.extend_from_slice(&rel(0x40, t2));
    let analysis = analyze(&code, &data, &[0], &[]);
    assert_eq!(analysis.jump_tables[&(TEXT + 0x18)].targets, [TEXT + 0x1a; 4]);
    let table = analysis
        .jump_tables
        .get(&(TEXT + 0x32))
        .expect("switch behind the later merge resolves");
    assert!(!table.inferred);
    assert_eq!(table.targets, cases.map(|c| TEXT + u64::from(c)).to_vec());
}

/// The index lives in a copy made before a merge (`mov r9d, eax` ahead of a branch around a
/// block that reaches the guard): the guard on the source bounds the copy.
#[test]
fn resolves_switch_on_register_copy_made_before_a_merge() {
    let lea_disp = (i64::from(DATA_RVA) - i64::from(TEXT_RVA + 0x14)) as i32;
    let code = [
        &[0x41, 0x89, 0xc1][..],   // 0: mov r9d, eax
        &[0x85, 0xc9],             // 3: test ecx, ecx
        &[0x74, 0x01],             // 5: je 8
        &[0x90],                   // 7: nop
        &[0x83, 0xf8, 0x03],       // 8: cmp eax, 3
        &[0x77, 0x1d],             // b: ja 2a
        &[0x48, 0x8d, 0x15],       // d: lea rdx, [table]
        &lea_disp.to_le_bytes(),   //
        &[0x4e, 0x63, 0x0c, 0x8a], // 14: movsxd r9, [rdx+r9*4]
        &[0x49, 0x01, 0xd1],       // 18: add r9, rdx
        &[0x41, 0xff, 0xe1],       // 1b: jmp r9
        &[0x31, 0xc0, 0xc3],       // 1e: case 0
        &[0x31, 0xc0, 0xc3],       // 21: case 1
        &[0x31, 0xc0, 0xc3],       // 24: case 2
        &[0x31, 0xc0, 0xc3],       // 27: case 3
        &[0x31, 0xc0, 0xc3],       // 2a: default
    ]
    .concat();
    let cases = [0x1eu32, 0x21, 0x24, 0x27];
    let data: Vec<u8> = cases
        .iter()
        .flat_map(|&c| ((TEXT_RVA + c) as i32 - DATA_RVA as i32).to_le_bytes())
        .collect();
    let analysis = analyze(&code, &data, &[0], &[]);
    let table = analysis
        .jump_tables
        .get(&(TEXT + 0x1b))
        .expect("copy-indexed switch resolves");
    assert!(!table.inferred);
    assert_eq!(table.targets, cases.map(|c| TEXT + u64::from(c)).to_vec());
}

/// A bytecode dispatcher entered through one 64-bit pointer table and looping through
/// another: the base `rdx` reaches the dispatch as `TA` on one entry path and `TB` on the
/// other path and on the handlers' back edges; the opcode is the top byte of a dword.
/// ```text
/// entry: mov r15, rcx; test rdx, rdx; je alt
///        lea rdx, [rip+TA]; mov rax, r15; jmp dispatch
/// alt:   lea rdx, [rip+TB]; mov rax, r15      (`alt_base` replaces the lea when given)
/// dispatch: mov ecx, [rax]; mov eax, ecx; shr eax, 24; jmp [rdx+rax*8]
/// h0..h2: add r8d, k; mov rax, r15; add r15, 4; lea rdx, [rip+TB]; jmp dispatch
/// h3:    ret
/// ```
/// Tables at `DATA`: TA = [h0, h1], TB = [h2, h3] at `DATA + 16`, then a zero entry.
type AsmSnippet = fn(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>;

fn two_table_dispatch(
    alt_base: Option<AsmSnippet>,
) -> (Vec<u8>, Vec<u8>, [u64; 4], u64) {
    let ta = DATA;
    let tb = DATA + 16;
    let (code, ips) = assemble_labeled(|a, labels| {
        let mut alt = a.create_label();
        let mut dispatch = a.create_label();
        let mut h = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        a.mov(r15, rcx)?;
        a.test(rdx, rdx)?;
        a.je(alt)?;
        lea_rip(a, Register::RDX, ta)?;
        a.mov(rax, r15)?;
        a.jmp(dispatch)?;
        a.set_label(&mut alt)?;
        match alt_base {
            Some(f) => f(a)?,
            None => lea_rip(a, Register::RDX, tb)?,
        }
        a.mov(rax, r15)?;
        a.set_label(&mut dispatch)?;
        a.mov(ecx, dword_ptr(rax))?;
        a.mov(eax, ecx)?;
        a.shr(eax, 24)?;
        a.jmp(qword_ptr(rdx + rax * 8))?;
        for (k, label) in h.iter_mut().take(3).enumerate() {
            a.set_label(label)?;
            a.add(r8d, k as i32 + 1)?;
            a.mov(rax, r15)?;
            a.add(r15, 4)?;
            lea_rip(a, Register::RDX, tb)?;
            a.jmp(dispatch)?;
        }
        a.set_label(&mut h[3])?;
        a.ret()?;
        labels.extend([h[0], h[1], h[2], h[3], dispatch]);
        Ok(())
    });
    let handlers = [ips[0], ips[1], ips[2], ips[3]];
    let jmp_va = find_indirect_jmp_after(&code, ips[4]);
    let mut data: Vec<u8> = handlers.iter().flat_map(|va| va.to_le_bytes()).collect();
    data.extend(0u64.to_le_bytes());
    (code, data, handlers, jmp_va)
}

#[test]
fn resolves_a_dispatch_whose_base_is_one_of_two_tables() {
    let (code, data, h, jmp_va) = two_table_dispatch(None);
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("each base resolves its own table");
    // Only the width of the shifted opcode bounds the index: both extents are inferred, the
    // first one cut where the second table starts.
    assert!(jt.inferred);
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, [h[0], h[1]]);
    assert_eq!(jt.alternates.len(), 1);
    let alt = &jt.alternates[0];
    assert!(alt.inferred && alt.alternates.is_empty());
    assert_eq!((alt.site, alt.load_site), (jmp_va, jmp_va));
    assert_eq!(alt.table, DATA + 16);
    assert_eq!(alt.targets, [h[2], h[3]]);
    let expected: Vec<Edge> = h.iter().copied().map(Edge::JumpTable).collect();
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], jmp_va),
        expected
    );
    // Both tables are data, with a base relocation at the load each.
    let bases: Vec<u64> = analysis
        .relocations
        .entries()
        .iter()
        .filter(|r| r.site == jmp_va && r.kind == RelocKind::JumpTable)
        .map(|r| r.target)
        .collect();
    assert_eq!(bases, [DATA, DATA + 16]);
}

#[test]
fn dispatch_with_a_loaded_base_on_one_path_stays_unresolved() {
    // The second entry path loads the base from memory: no constant set, nothing resolved.
    let (code, data, h, jmp_va) = two_table_dispatch(Some(|a| a.mov(rdx, qword_ptr(rsp + 8))));
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    assert!(!analysis.jump_tables.contains_key(&jmp_va));
    let blocks = &analysis.functions[&TEXT].blocks;
    assert!(h.iter().all(|va| !blocks.contains_key(va)));
}

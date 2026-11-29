use crate::cfg::{Edge, Function, JumpTable, JumpTableIndex, Terminator};
use crate::code_image::{CodeImage, CodeSection, Region};
use crate::discover::{Analysis, discover};
use crate::pdata::{FunctionRange, FunctionTable};
use crate::reloc::{RelocKind, Relocation};

pub(super) const BASE: u64 = 0x1_4000_0000;
pub(super) const TEXT_RVA: u32 = 0x1000;
pub(super) const DATA_RVA: u32 = 0x2000;
pub(super) const TEXT: u64 = BASE + TEXT_RVA as u64;
pub(super) const DATA: u64 = BASE + DATA_RVA as u64;
/// Case blocks of [`switch_code`] (offsets); the last one is also the default.
pub(super) const CASES: [u32; 4] = [0x1b, 0x21, 0x27, 0x2d];

/// `lea rdx, [rip+x]` at `rva` addressing `__ImageBase`.
pub(super) fn lea_rdx_image_base(rva: u32) -> Vec<u8> {
    let disp = -i64::from(rva + 7) as i32;
    [&[0x48, 0x8d, 0x15][..], &disp.to_le_bytes()].concat()
}

/// MSVC-style `switch (ecx)` with three cases and a default at `text_rva`, reading a 32-bit
/// RVA table at `table_rva`.
pub(super) fn switch_code(text_rva: u32, table_rva: u32) -> Vec<u8> {
    [
        &[0x83, 0xf9, 0x03][..],           // 0: cmp ecx, 3
        &[0x77, 0x28],                     // 3: ja 0x2d
        &[0x48, 0x63, 0xc1],               // 5: movsxd rax, ecx
        &lea_rdx_image_base(text_rva + 8), // 8: lea rdx, [__ImageBase]
        &[0x8b, 0x8c, 0x82],
        &table_rva.to_le_bytes(), // f: mov ecx, [rdx+rax*4+table_rva]
        &[0x48, 0x01, 0xd1],      // 16: add rcx, rdx
        &[0xff, 0xe1],            // 19: jmp rcx
        &[0xb8, 0x00, 0x00, 0x00, 0x00, 0xc3], // 1b: mov eax, 0; ret
        &[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3], // 21: mov eax, 1; ret
        &[0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3], // 27: mov eax, 2; ret
        &[0x31, 0xc0, 0xc3],      // 2d: default: xor eax, eax; ret
    ]
    .concat()
}

pub(super) fn rva_table(rvas: impl IntoIterator<Item = u32>) -> Vec<u8> {
    rvas.into_iter().flat_map(u32::to_le_bytes).collect()
}

pub(super) fn case_table(text_rva: u32) -> Vec<u8> {
    rva_table(CASES.map(|c| text_rva + c))
}

pub(super) fn analyze(code: &[u8], data: &[u8], entries: &[u32], ranges: &[(u32, u32, u32)]) -> Analysis {
    let mut image = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, code, true),
            CodeSection::new(DATA, data, false),
        ],
        entries.iter().map(|&e| TEXT + u64::from(e)).collect(),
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
    discover(&image)
}

/// Successors of the block of `function` that ends in the jump at `jmp`.
pub(super) fn jump_successors(function: &Function, jmp: u64) -> &[Edge] {
    let block = function
        .blocks
        .values()
        .find(|b| b.instructions.last().map(|i| i.ip()) == Some(jmp))
        .expect("block ending in the jump");
    assert_eq!(block.terminator, Terminator::IndirectJump);
    &block.successors
}

/// No bound was proven for the jump at `jmp`: it is unresolved or only inferred.
pub(super) fn assert_not_proven(analysis: &Analysis, jmp: u32) {
    if let Some(table) = analysis.jump_tables.get(&(TEXT + u64::from(jmp))) {
        assert!(table.inferred, "bound must not be proven: {table:#x?}");
    }
}

pub(super) fn assert_unresolved(analysis: &Analysis, jmp: u32) {
    assert!(analysis.jump_tables.is_empty());
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], TEXT + u64::from(jmp)),
        [Edge::IndirectJump { slot: None }]
    );
}

#[test]
fn resolves_rva_table_switch() {
    let code = switch_code(TEXT_RVA, DATA_RVA);
    let data = case_table(TEXT_RVA);
    let targets = CASES.map(|c| TEXT + u64::from(c));
    for ranges in [&[][..], &[(0, 0x30, 0)]] {
        let analysis = analyze(&code, &data, &[0], ranges);
        assert_eq!(
            analysis.jump_tables.values().collect::<Vec<_>>(),
            [&JumpTable {
                site: TEXT + 0x19,
                load_site: TEXT + 0xf,
                table: DATA,
                targets: targets.to_vec(),
                index: None,
                inferred: false,
                alternates: Vec::new(),
            }]
        );
        assert_eq!(analysis.functions.len(), 1);
        let f = &analysis.functions[&TEXT];
        assert_eq!(
            jump_successors(f, TEXT + 0x19),
            targets.map(Edge::JumpTable)
        );
        assert_eq!(
            f.blocks.keys().map(|va| va - TEXT).collect::<Vec<_>>(),
            [0x0, 0x5, 0x1b, 0x21, 0x27, 0x2d]
        );
        let table_relocs: Vec<_> = analysis
            .relocations
            .entries()
            .iter()
            .filter(|r| matches!(r.kind, RelocKind::JumpTable | RelocKind::JumpTableEntry))
            .map(|r| (r.site, r.kind, r.target, r.region))
            .collect();
        assert_eq!(
            table_relocs,
            [
                (TEXT + 0xf, RelocKind::JumpTable, DATA, Region::Data),
                (DATA, RelocKind::JumpTableEntry, targets[0], Region::Code),
                (
                    DATA + 4,
                    RelocKind::JumpTableEntry,
                    targets[1],
                    Region::Code
                ),
                (
                    DATA + 8,
                    RelocKind::JumpTableEntry,
                    targets[2],
                    Region::Code
                ),
                (
                    DATA + 12,
                    RelocKind::JumpTableEntry,
                    targets[3],
                    Region::Code
                ),
            ]
        );
    }
}

#[test]
fn resolves_two_level_byte_index_switch() {
    let code = [
        &[0x83, 0xf9, 0x07][..],           // 0: cmp ecx, 7
        &[0x77, 0x2a],                     // 3: ja 0x2f
        &[0x48, 0x63, 0xc1],               // 5: movsxd rax, ecx
        &lea_rdx_image_base(TEXT_RVA + 8), // 8: lea rdx, [__ImageBase]
        &[0x0f, 0xb6, 0x84, 0x02],
        &(DATA_RVA + 0x20).to_le_bytes(), // f: movzx eax, byte [rdx+rax+index_rva]
        &[0x8b, 0x8c, 0x82],
        &DATA_RVA.to_le_bytes(), // 17: mov ecx, [rdx+rax*4+table_rva]
        &[0x48, 0x01, 0xd1],     // 1e: add rcx, rdx
        &[0xff, 0xe1],           // 21: jmp rcx
        &[0xb8, 0x0a, 0x00, 0x00, 0x00, 0xc3], // 23: mov eax, 10; ret
        &[0xb8, 0x0b, 0x00, 0x00, 0x00, 0xc3], // 29: mov eax, 11; ret
        &[0x31, 0xc0, 0xc3],     // 2f: default
    ]
    .concat();
    let mut data = rva_table([0x1023, 0x1029, 0x102f]);
    data.resize(0x20, 0xcc); // bytes past the proven 3 entries are never read
    data.extend_from_slice(&[0, 1, 0, 2, 2, 1, 0, 2]);
    data.extend_from_slice(&[0xff; 8]); // index bytes past the bound are never read

    let analysis = analyze(&code, &data, &[0], &[(0, 0x32, 0)]);
    let targets = [0x23, 0x29, 0x2f].map(|c| TEXT + c);
    assert_eq!(
        analysis.jump_tables[&(TEXT + 0x21)],
        JumpTable {
            site: TEXT + 0x21,
            load_site: TEXT + 0x17,
            table: DATA,
            targets: targets.to_vec(),
            index: Some(JumpTableIndex {
                load_site: TEXT + 0xf,
                table: DATA + 0x20,
                len: 8,
            }),
            inferred: false,
            alternates: Vec::new(),
        }
    );
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], TEXT + 0x21),
        targets.map(Edge::JumpTable)
    );
    assert_eq!(
        analysis.relocations.at(TEXT + 0xf),
        &[Relocation {
            site: TEXT + 0xf,
            kind: RelocKind::JumpTableIndex,
            target: DATA + 0x20,
            region: Region::Data,
        }]
    );
}

#[test]
fn rejects_targets_outside_the_function() {
    let code = switch_code(TEXT_RVA, DATA_RVA);
    let data = case_table(TEXT_RVA);
    // The default case belongs to another .pdata function.
    let analysis = analyze(&code, &data, &[0], &[(0, 0x2d, 0), (0x2d, 0x30, 0x2d)]);
    assert_unresolved(&analysis, 0x19);

    // An entry pointing into a data section.
    let mut data = case_table(TEXT_RVA);
    data[4..8].copy_from_slice(&(DATA_RVA + 0x10).to_le_bytes());
    data.resize(0x20, 0);
    assert_unresolved(&analyze(&code, &data, &[0], &[]), 0x19);

    // Table past the end of its section's bytes.
    assert_unresolved(&analyze(&code, &data[..12], &[0], &[]), 0x19);
}

#[test]
fn unprovable_bounds_stay_unresolved() {
    let data = case_table(TEXT_RVA);
    let base_code = switch_code(TEXT_RVA, DATA_RVA);

    // No guard at all.
    let mut code = base_code.clone();
    code[0..5].copy_from_slice(&[0x0f, 0x1f, 0x44, 0x00, 0x00]); // 5-byte nop
    assert_unresolved(&analyze(&code, &data, &[0], &[]), 0x19);

    // The branch bounds the wrong side (`jb default`).
    let mut code = base_code.clone();
    code[3] = 0x72;
    assert_unresolved(&analyze(&code, &data, &[0], &[]), 0x19);

    // 32-bit compare, but the full 64-bit register indexes the table (upper half unknown).
    let mut code = base_code.clone();
    code[5..8].copy_from_slice(&[0x0f, 0x1f, 0x00]); // 3-byte nop instead of movsxd
    code[0x11] = 0x8a; // mov ecx, [rdx+rcx*4+table]
    assert_unresolved(&analyze(&code, &data, &[0], &[]), 0x19);

    // The index comes from a register the guard did not check.
    let mut code = base_code.clone();
    code[5..8].copy_from_slice(&[0x48, 0x63, 0xc2]); // movsxd rax, edx
    assert_unresolved(&analyze(&code, &data, &[0], &[]), 0x19);

    // The table base is not __ImageBase.
    let mut code = base_code;
    code[0x0b..0x0f].copy_from_slice(&0i32.to_le_bytes()); // lea rdx, [rip]
    assert_unresolved(&analyze(&code, &data, &[0], &[]), 0x19);
}

#[test]
fn resolution_is_demoted_when_a_case_jumps_back_into_the_dispatch() {
    // Case 1 decrements the index and re-enters the dispatch without a guard, so the bound
    // proven in the first round no longer holds once the case code is decoded.
    let mut code = switch_code(TEXT_RVA, DATA_RVA);
    code[0x21..0x27].copy_from_slice(&[0xff, 0xc9, 0xeb, 0xe0, 0x90, 0x90]); // dec ecx; jmp 0x5
    let analysis = analyze(&code, &case_table(TEXT_RVA), &[0], &[]);
    assert_unresolved(&analysis, 0x19);
    assert!(
        analysis
            .relocations
            .entries()
            .iter()
            .all(|r| !matches!(r.kind, RelocKind::JumpTable | RelocKind::JumpTableEntry))
    );
}

#[test]
fn nested_switch_found_through_a_case_and_order_independent() {
    // The outer switch's case 0 is a second switch placed after the outer one; it is only
    // reachable through the outer table.
    let outer = switch_code(TEXT_RVA, DATA_RVA);
    let inner = switch_code(TEXT_RVA + 0x30, DATA_RVA + 0x10);
    let code = [outer, inner].concat();
    let mut data = rva_table([0x1030, 0x1021, 0x1027, 0x102d]);
    data.extend(case_table(TEXT_RVA + 0x30));

    let forward = analyze(&code, &data, &[0], &[(0, 0x60, 0)]);
    assert_eq!(
        forward.jump_tables.keys().copied().collect::<Vec<_>>(),
        [TEXT + 0x19, TEXT + 0x49]
    );
    assert_eq!(
        forward.jump_tables[&(TEXT + 0x49)].targets,
        CASES.map(|c| TEXT + 0x30 + u64::from(c))
    );
    let again = analyze(&code, &data, &[0], &[(0, 0x60, 0)]);
    assert_eq!(forward, again);
    // Seeding the inner switch directly resolves the same tables.
    let with_inner_entry = analyze(&code, &data, &[0x30, 0], &[(0, 0x60, 0)]);
    assert_eq!(forward.jump_tables, with_inner_entry.jump_tables);
    assert_eq!(forward.relocations, with_inner_entry.relocations);
}

#[test]
fn pdata_only_function_with_switch_in_synthetic_pe() {
    use crate::pdata::ExceptionDirectory;
    use crate::pdata::tests::{pe_with_pdata, put, unwind_bytes};
    use crate::pe::Pe64;
    use crate::summary::render_summary_json;

    let mut file = pe_with_pdata(&[(0x1100, 0x1130, 0x2700)]);
    put(&mut file, 0x2700, &unwind_bytes(0, &[]));
    put(&mut file, 0x1100, &switch_code(0x1100, 0x2600));
    put(&mut file, 0x2600, &case_table(0x1100));
    let pe = Pe64::parse(&file).expect("synthetic PE parses");
    let mut image = CodeImage::from_pe(&pe, &file);
    assert!(discover(&image).function(BASE + 0x1100).is_none());

    let pdata = ExceptionDirectory::from_pe(&pe, &file);
    assert!(pdata.diagnostics.is_empty());
    pdata.seed(&mut image);
    let analysis = discover(&image);
    let f = analysis
        .function(BASE + 0x1100)
        .expect("found through .pdata only");
    assert_eq!(
        jump_successors(f, BASE + 0x1119),
        CASES.map(|c| Edge::JumpTable(BASE + 0x1100 + u64::from(c)))
    );
    let json = render_summary_json(&image, &analysis);
    assert!(json.contains("\"pdata\": {\"functions\": 1, \"ranges\": 1},"));
    assert!(json.contains("\"jump_tables\": {\"resolved\": 1, \"unresolved\": 0},"));
    assert!(json.contains("\"jump_table_entry\": 4"));
}

/// Synthetic PE with `.pdata`: four switch functions (0x1100, 0x1140, 0x1180, 0x11c0) and a
/// caller at 0x1080 that calls two of them and tail-jumps into a third.
fn multi_switch_image(file: &[u8]) -> CodeImage<'_> {
    use crate::pdata::ExceptionDirectory;
    use crate::pe::Pe64;

    let pe = Pe64::parse(file).expect("synthetic PE parses");
    let mut image = CodeImage::from_pe(&pe, file);
    ExceptionDirectory::from_pe(&pe, file).seed(&mut image);
    image
}

fn multi_switch_file() -> Vec<u8> {
    use crate::pdata::tests::{pe_with_pdata, put, unwind_bytes};

    const SWITCHES: [u32; 4] = [0x1100, 0x1140, 0x1180, 0x11c0];
    let mut records = vec![(0x1080, 0x1090, 0x2700)];
    records.extend(SWITCHES.map(|rva| (rva, rva + 0x30, 0x2700)));
    let mut file = pe_with_pdata(&records);
    put(&mut file, 0x2700, &unwind_bytes(0, &[]));
    for (i, rva) in SWITCHES.into_iter().enumerate() {
        let table = 0x2600 + 0x10 * i as u32;
        put(&mut file, rva, &switch_code(rva, table));
        put(&mut file, table, &case_table(rva));
    }
    let rel = |from: u32, to: u32| (to.wrapping_sub(from + 5)).to_le_bytes();
    let caller = [
        &[0xe8][..],
        &rel(0x1080, 0x1100), // 0: call 0x1100
        &[0xe8],
        &rel(0x1085, 0x1140), // 5: call 0x1140
        &[0xe9],
        &rel(0x108a, 0x1180), // a: jmp 0x1180 (tail call)
    ]
    .concat();
    put(&mut file, 0x1080, &caller);
    file
}

#[test]
fn parallel_discovery_matches_serial_on_synthetic_pe() {
    use crate::discover::discover_with_threads;

    let file = multi_switch_file();
    let image = multi_switch_image(&file);
    let serial = discover_with_threads(&image, 1);
    assert_eq!(serial.jump_tables.len(), 4);
    assert!(serial.function(BASE + 0x1080).is_some());
    let parallel = discover_with_threads(&image, 4);
    assert_eq!(serial, parallel);
    assert_eq!(
        serial.functions.keys().collect::<Vec<_>>(),
        parallel.functions.keys().collect::<Vec<_>>()
    );
}

#[test]
fn discovery_is_deterministic_across_thread_counts() {
    use crate::discover::discover_with_threads;

    let file = multi_switch_file();
    let image = multi_switch_image(&file);
    let reference = discover_with_threads(&image, 1);
    for threads in [0, 2, 3, 5, 8, 64] {
        for _ in 0..3 {
            assert_eq!(
                reference,
                discover_with_threads(&image, threads),
                "{threads} threads"
            );
        }
    }
}

// ---- Extended MSVC x64 jump-table pattern tests ----

use iced_x86::code_asm::*;
use iced_x86::{Code, Decoder, DecoderOptions, Instruction, MemoryOperand, Register};

/// Emit `lea dst, [rip + (va - next_ip)]` in `CodeAssembler`.
pub(super) fn lea_rip(a: &mut CodeAssembler, dst: Register, va: u64) -> Result<(), iced_x86::IcedError> {
    let instr = Instruction::with2(
        Code::Lea_r64_m,
        dst,
        MemoryOperand::with_base_displ(Register::RIP, va as i64),
    )?;
    a.add_instruction(instr)
}

/// Assemble `build` at `TEXT` and return the encoded bytes.
pub(super) fn assemble_at_text(
    build: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> Vec<u8> {
    let mut a = CodeAssembler::new(64).expect("64-bit assembler");
    build(&mut a).expect("assemble");
    a.assemble(TEXT).expect("encode at TEXT")
}

/// Find the VA of the first indirect `jmp` in `code` (mapped at `TEXT`).
pub(super) fn find_indirect_jmp(code: &[u8]) -> u64 {
    let mut dec = Decoder::with_ip(64, code, TEXT, DecoderOptions::NONE);
    while dec.can_decode() {
        let instr = dec.decode();
        if instr.flow_control() == iced_x86::FlowControl::IndirectBranch {
            return instr.ip();
        }
    }
    panic!("no indirect jmp found");
}

/// Append 4 standard 6-byte case stubs (`mov eax, 0..=2; ret` and `xor eax, eax; ret`) to `a`
/// and return their offsets after assembly (caller extracts exact IPs via `find_case_ips`).
pub(super) fn emit_four_cases(
    a: &mut CodeAssembler,
    c0: &mut CodeLabel,
    c1: &mut CodeLabel,
    c2: &mut CodeLabel,
    def: &mut CodeLabel,
) -> Result<(), iced_x86::IcedError> {
    a.set_label(c0)?;
    a.mov(eax, 0x10)?;
    a.ret()?;
    a.set_label(c1)?;
    a.mov(eax, 0x11)?;
    a.ret()?;
    a.set_label(c2)?;
    a.mov(eax, 0x12)?;
    a.ret()?;
    a.set_label(def)?;
    a.xor(eax, eax)?;
    a.ret()?;
    Ok(())
}

/// Locate the 4 case VAs emitted by `emit_four_cases` (trailing `mov eax, 0x10/0x11/0x12` and
/// `xor eax, eax`).
pub(super) fn find_four_cases(code: &[u8]) -> [u64; 4] {
    let mut dec = Decoder::with_ip(64, code, TEXT, DecoderOptions::NONE);
    let mut found = [0u64; 4];
    while dec.can_decode() {
        let instr = dec.decode();
        if instr.mnemonic() == iced_x86::Mnemonic::Mov
            && instr.op0_register() == iced_x86::Register::EAX
            && let Ok(imm) = instr.try_immediate(1)
        {
            match imm {
                0x10 => found[0] = instr.ip(),
                0x11 => found[1] = instr.ip(),
                0x12 => found[2] = instr.ip(),
                _ => {}
            }
        } else if instr.mnemonic() == iced_x86::Mnemonic::Xor
            && instr.op0_register() == iced_x86::Register::EAX
            && instr.op1_register() == iced_x86::Register::EAX
        {
            found[3] = instr.ip();
        }
    }
    assert!(
        found.iter().all(|&va| va != 0),
        "missing case stub: {found:#x?}"
    );
    found
}

#[test]
fn resolves_rva_table_with_predecessor_lea_copy_and_movsxd() {
    // `lea r12, [__ImageBase]` in predecessor block, copied to `rdx`, loaded via `movsxd`,
    // added back to `r12`.
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        lea_rip(a, Register::R12, BASE)?;
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.mov(rdx, r12)?;
        a.movsxd(rax, ecx)?;
        a.movsxd(rcx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, r12)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let data = rva_table(cases.map(|va| (va - BASE) as u32));
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);

    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("predecessor lea + copy + movsxd resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], jmp_va),
        cases.map(Edge::JumpTable)
    );
}

/// Switch whose index is bounded in a stack slot and reloaded from it:
/// `cmp dword [rsp+0x30], 2; ja default; <between>; mov eax, [rsp+0x30]; ...; jmp rcx`.
fn stack_slot_switch(
    between: impl FnOnce(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>,
) -> (Vec<u8>, [u64; 4], u64) {
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.mov(dword_ptr(rsp + 0x30), ecx)?;
        a.cmp(dword_ptr(rsp + 0x30), 2)?;
        a.ja(def)?;
        between(a)?;
        a.mov(eax, dword_ptr(rsp + 0x30))?;
        lea_rip(a, Register::RDX, BASE)?;
        a.movsxd(rcx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    (code, cases, jmp_va)
}

#[test]
fn resolves_switch_with_index_bounded_in_a_stack_slot() {
    let (code, cases, jmp_va) = stack_slot_switch(|a| a.test(r8d, r8d));
    let data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("stack-slot bound resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases[..3]);
}

#[test]
fn stack_slot_bound_is_dropped_after_a_store_or_base_change() {
    type AsmStep = fn(&mut CodeAssembler) -> Result<(), iced_x86::IcedError>;
    let stores: [AsmStep; 3] = [
        |a| a.mov(dword_ptr(rsp + 0x30), r8d),
        |a| a.push(rbx),
        |a| a.call(0x1_4000_9000u64),
    ];
    for store in stores {
        let (code, cases, jmp_va) = stack_slot_switch(store);
        let data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
        let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
        assert_not_proven(&analysis, (jmp_va - TEXT) as u32);
    }
}

/// `movzx eax, dl; cmp al, 2; <jcc> default; ...; jmp rcx` over a three-entry table.
fn byte_guard_switch(signed: bool) -> (Vec<u8>, [u64; 4], u64) {
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.movzx(eax, dl)?;
        a.cmp(al, 2)?;
        if signed {
            a.jg(def)?;
        } else {
            a.ja(def)?;
        }
        lea_rip(a, Register::RDX, BASE)?;
        a.movsxd(rcx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    (code, cases, jmp_va)
}

#[test]
fn byte_guard_bounds_a_zero_extended_index() {
    let (code, cases, jmp_va) = byte_guard_switch(false);
    let mut data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
    data.extend_from_slice(&rva_table([DATA_RVA; 4])); // past the bound: never read
    let analysis = analyze(&code, &data, &[0], &[]);
    let table = &analysis.jump_tables[&jmp_va];
    assert!(!table.inferred);
    assert_eq!(table.targets, cases[..3]);

    // A signed byte guard does not bound the zero-extended value (0x80..0xff pass `jg`).
    let (code, cases, jmp_va) = byte_guard_switch(true);
    let mut data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
    data.extend_from_slice(&rva_table([DATA_RVA; 4]));
    assert_unresolved(&analyze(&code, &data, &[0], &[]), (jmp_va - TEXT) as u32);
}

/// `movzx eax, dx; shr eax, 4; cmp ax, 2; ja default` (a word guard on a shifted, zero-extended
/// index); with `zero_extended` false the index is `mov eax, edx` (bits 16..31 unknown).
fn shifted_word_guard_switch(zero_extended: bool) -> (Vec<u8>, [u64; 4], u64) {
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        if zero_extended {
            a.movzx(eax, dx)?;
        } else {
            a.mov(eax, edx)?;
        }
        a.shr(eax, 4)?;
        a.cmp(ax, 2)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.movsxd(rcx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    (code, cases, jmp_va)
}

#[test]
fn word_guard_bounds_a_shifted_zero_extended_index() {
    let (code, cases, jmp_va) = shifted_word_guard_switch(true);
    let mut data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
    data.extend_from_slice(&rva_table([DATA_RVA; 4])); // past the bound: never read
    let analysis = analyze(&code, &data, &[0], &[]);
    let table = &analysis.jump_tables[&jmp_va];
    assert!(!table.inferred);
    assert_eq!(table.targets, cases[..3]);

    // Without the zero extension bits 16..31 of the shifted value are unknown: no bound.
    let (code, cases, jmp_va) = shifted_word_guard_switch(false);
    let mut data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
    data.extend_from_slice(&rva_table([DATA_RVA; 4]));
    assert_unresolved(&analyze(&code, &data, &[0], &[]), (jmp_va - TEXT) as u32);
}

/// `jmp` through a table whose index is a remainder left by a loop (no guard bounds it).
pub(super) fn loop_remainder_switch() -> (Vec<u8>, [u64; 4], u64) {
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def, mut top, mut tail) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.set_label(&mut top)?;
        a.cmp(ecx, 3)?;
        a.jb(tail)?;
        a.sub(ecx, 3)?;
        a.jmp(top)?;
        a.set_label(&mut tail)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    (code, cases, jmp_va)
}

/// `jmp` through a table indexed by a zero-extended byte whose value nothing on the slice
/// bounds further (here a live-in register): the only bound is the byte's width.
fn zero_extended_byte_switch() -> (Vec<u8>, [u64; 4], u64) {
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.movzx(ecx, r10b)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    (code, cases, jmp_va)
}

#[test]
fn infers_the_extent_within_a_zero_extended_byte_bound() {
    let (code, cases, jmp_va) = zero_extended_byte_switch();
    // Three cases inside the function, then an entry that leaves it: the byte range (256
    // entries) is wider than the table, so the extent is inferred instead of rejected.
    let mut data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
    data.extend_from_slice(&rva_table([DATA_RVA, 0]));
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let table = &analysis.jump_tables[&jmp_va];
    assert!(table.inferred);
    assert_eq!(table.targets, cases[..3]);

    // A table that fills the whole byte range with valid cases keeps its proven bound.
    let mut data = rva_table(std::iter::repeat_n((cases[0] - BASE) as u32, 256));
    data.extend_from_slice(&rva_table([DATA_RVA]));
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let table = &analysis.jump_tables[&jmp_va];
    assert!(!table.inferred);
    assert_eq!(table.targets.len(), 256);
}

#[test]
fn inferred_extent_stops_at_an_entry_inside_an_instruction() {
    // A loop-state index with no provable bound, its table followed directly by the next
    // switch's table: read with the first table's base, the next entries land inside the
    // function but not on an instruction start. The extent ends there; that entry and every
    // later one (here a real case again) stay on the run-time dispatcher.
    let (code, cases, jmp_va) = loop_remainder_switch();
    let mut entries: Vec<u32> = cases[..3].iter().map(|va| (va - BASE) as u32).collect();
    entries.push((cases[0] + 1 - BASE) as u32);
    entries.push((cases[3] - BASE) as u32);
    let data = rva_table(entries);
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let table = &analysis.jump_tables[&jmp_va];
    assert!(table.inferred);
    assert_eq!(table.targets, cases[..3]);
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], jmp_va),
        cases[..3]
            .iter()
            .map(|&c| Edge::JumpTable(c))
            .collect::<Vec<_>>()
    );
}

#[test]
fn infers_the_extent_of_a_table_without_a_provable_bound() {
    let (code, cases, jmp_va) = loop_remainder_switch();
    // Three cases inside the function, then an entry that leaves it (the next table, data).
    let mut data = rva_table(cases[..3].iter().map(|va| (va - BASE) as u32));
    data.extend_from_slice(&rva_table([DATA_RVA, 0]));
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let table = &analysis.jump_tables[&jmp_va];
    assert!(table.inferred);
    assert_eq!(table.table, DATA);
    assert_eq!(table.targets, cases[..3]);
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], jmp_va),
        cases[..3]
            .iter()
            .map(|&c| Edge::JumpTable(c))
            .collect::<Vec<_>>()
    );

    // Without a `.pdata` function the extent is not inferred.
    let analysis = analyze(&code, &data, &[0], &[]);
    assert_unresolved(&analysis, (jmp_va - TEXT) as u32);

    // A leaf function (no `.pdata` record) followed by a `.pdata` function `next`: the
    // extent is [leaf entry, next entry) inside the `.pdata` gap.
    let end = code.len() as u32;
    let next = end + 0x10;
    let mut padded = code.clone();
    padded.resize(next as usize, 0xCC);
    padded.extend_from_slice(&[0xC3; 0x10]);
    let neighbours = [(0x0, 0x1, 0x0), (next, next + 0x10, next)];
    let analysis = analyze(&padded, &data, &[0, next], &neighbours);
    let table = &analysis.jump_tables[&jmp_va];
    assert!(table.inferred);
    assert_eq!(table.targets, cases[..3]);

    // `next` another leaf in the same gap: an entry at or past it ends the table.
    let mut two_leaves = padded.clone();
    two_leaves.extend_from_slice(&[0xC3; 0x10]);
    let gap_end = next + 0x10;
    let leaf_neighbours = [(0x0, 0x1, 0x0), (gap_end, gap_end + 0x10, gap_end)];
    let mut into_next = rva_table(cases[..2].iter().map(|va| (va - BASE) as u32));
    into_next.extend_from_slice(&rva_table([(TEXT - BASE) as u32 + next, 0]));
    let analysis = analyze(&two_leaves, &into_next, &[0, next], &leaf_neighbours);
    assert_eq!(analysis.jump_tables[&jmp_va].targets, cases[..2]);

    // The gap must be bounded on both sides, and the function by a next entry.
    let analysis = analyze(&padded, &data, &[0, next], &[(next, next + 0x10, next)]);
    assert_unresolved(&analysis, (jmp_va - TEXT) as u32);
    let analysis = analyze(&padded, &data, &[0], &neighbours);
    assert_unresolved(&analysis, (jmp_va - TEXT) as u32);

    // A single in-function entry is not a table.
    let mut short = rva_table([(cases[0] - BASE) as u32]);
    short.extend_from_slice(&rva_table([DATA_RVA, 0]));
    let analysis = analyze(&code, &short, &[0], &[(0, code.len() as u32, 0)]);
    assert!(analysis.jump_tables.is_empty());
}

/// Threaded bytecode dispatch: `jmp qword ptr [r12 + rbx*8]` with the index a scrambled
/// 16-bit opcode (`imul` by an odd constant, then `movzx` of the low word). Case 0 fetches the
/// next opcode and re-dispatches through the same table, with the base set before the merge.
/// Returns the code, the four case VAs, both dispatch jumps and the VA of a separate function
/// placed after the interpreter.
fn threaded_dispatch() -> (Vec<u8>, [u64; 4], [u64; 2], u64) {
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.movzx(edi, word_ptr(rcx))?;
        a.mov(rsi, rcx)?;
        lea_rip(a, Register::R12, DATA)?;
        a.imul_3(eax, edi, 0x3315)?;
        a.movzx(ebx, ax)?;
        a.jmp(qword_ptr(r12 + rbx * 8))?;
        a.add(rsi, 2)?;
        a.movzx(eax, word_ptr(rsi))?;
        a.imul_3(eax, eax, 0x3315)?;
        a.movzx(ebx, ax)?;
        a.jmp(qword_ptr(r12 + rbx * 8))?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        a.mov(eax, 0x99)?;
        a.ret()
    });
    let mut dec = Decoder::with_ip(64, &code, TEXT, DecoderOptions::NONE);
    let mut jumps = Vec::new();
    let mut fetch = 0;
    let mut other = 0;
    while dec.can_decode() {
        let instr = dec.decode();
        if instr.flow_control() == iced_x86::FlowControl::IndirectBranch {
            jumps.push(instr.ip());
            if fetch == 0 {
                fetch = instr.next_ip();
            }
        }
        if instr.mnemonic() == iced_x86::Mnemonic::Mov
            && instr.try_immediate(1).ok() == Some(0x99)
        {
            other = instr.ip();
        }
    }
    let four = find_four_cases(&code);
    (
        code,
        [fetch, four[0], four[1], four[2]],
        [jumps[0], jumps[1]],
        other,
    )
}

#[test]
fn resolves_threaded_dispatch_through_a_pointer_table_with_decoy_entries() {
    let (code, cases, jumps, other) = threaded_dispatch();
    let interpreter_end = (other - TEXT) as u32;
    let ranges = [
        (0, interpreter_end, 0),
        (interpreter_end, code.len() as u32, interpreter_end),
    ];
    // The handlers, then entries that are no case of this function: another function's entry,
    // a value outside the image and a data address. They are left to run-time dispatch.
    let mut data: Vec<u8> = cases.iter().flat_map(|va| va.to_le_bytes()).collect();
    for decoy in [other, 0x1234_5678_9abc, DATA] {
        data.extend_from_slice(&decoy.to_le_bytes());
    }
    // An in-function address past the first decoy (`mov rsi, rcx`) is not read as a case.
    let past = TEXT + 3;
    data.extend_from_slice(&past.to_le_bytes());
    let analysis = analyze(&code, &data, &[0, interpreter_end], &ranges);
    let expected: Vec<Edge> = {
        let mut sorted = cases.to_vec();
        sorted.sort_unstable();
        sorted.into_iter().map(Edge::JumpTable).collect()
    };
    for jmp in jumps {
        let table = &analysis.jump_tables[&jmp];
        assert!(table.inferred, "the word width is the only bound");
        assert_eq!(table.load_site, jmp, "the jump reads the table itself");
        assert_eq!(table.table, DATA);
        assert_eq!(table.targets, cases);
        assert_eq!(jump_successors(&analysis.functions[&TEXT], jmp), expected);
    }
    let blocks = &analysis.functions[&TEXT].blocks;
    assert!(!blocks.contains_key(&other) && !blocks.contains_key(&past));
}

#[test]
fn resolves_rva_table_with_separate_table_lea_and_lea_target() {
    // `lea rdx, [__ImageBase]; lea r8, [rdx + DATA_RVA]; mov eax, [r8 + rcx*4]; lea rax, [rdx + rax]; jmp rax`
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.mov(ecx, ecx)?; // zero-extend ecx -> rcx
        lea_rip(a, Register::RDX, BASE)?;
        a.lea(r8, ptr(rdx + DATA_RVA as i32))?;
        a.mov(eax, dword_ptr(r8 + rcx * 4))?;
        a.lea(rax, ptr(rdx + rax))?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let data = rva_table(cases.map(|va| (va - BASE) as u32));
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);

    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("separate lea rTab + lea target resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
}

#[test]
fn resolves_rva_table_with_nonvolatile_base_across_call() {
    // `lea rbx, [__ImageBase]` preserved across `call helper` per Win64 ABI.
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def, mut helper) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        lea_rip(a, Register::RBX, BASE)?;
        a.call(helper)?;
        a.cmp(eax, 3)?;
        a.ja(def)?;
        a.movsxd(rcx, eax)?;
        a.mov(eax, dword_ptr(rbx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rbx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        a.set_label(&mut helper)?;
        a.mov(eax, 1)?;
        a.ret()?;
        Ok(())
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let fn_end = (cases[3] - TEXT + 3) as u32;
    let data = rva_table(cases.map(|va| (va - BASE) as u32));
    let analysis = analyze(
        &code,
        &data,
        &[0],
        &[(0, fn_end, 0), (fn_end, code.len() as u32, fn_end)],
    );

    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("non-volatile base across call resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
}

/// A switch inside a loop whose table base was loaded before the loop:
/// ```text
///   0: lea r14, [rip+DATA]         7: xor ebx, ebx
///   9: loop: cmp ebx, 3            c: ja done
///   e: mov eax, ebx               10: movsxd rax, dword [r14+rax*4]
///  14: add rax, r14               17: jmp rax
///  19..: four cases `<case_body>; jmp loop`, then done: ret
/// ```
/// The dispatch's predecessor chain stops at the loop header (entry + four back edges), so the
/// `lea` is only visible through the definitions reaching the header.
fn loop_switch(case3_body: &[u8], call_in_case0: bool) -> (Vec<u8>, [u64; 4], u64) {
    let mut code = Vec::new();
    let disp = (DATA as i64 - (TEXT as i64 + 7)) as i32;
    code.extend([0x4c, 0x8d, 0x35]);
    code.extend(disp.to_le_bytes());
    code.extend([0x31, 0xdb]); // xor ebx, ebx
    let loop_head = code.len();
    code.extend([0x83, 0xfb, 0x03, 0x77, 0x00]); // cmp ebx, 3; ja done (patched)
    let ja_at = code.len() - 1;
    code.extend([
        0x89, 0xd8, 0x49, 0x63, 0x04, 0x86, 0x4c, 0x01, 0xf0, 0xff, 0xe0,
    ]);
    let jmp_va = TEXT + code.len() as u64 - 2;
    let mut cases = [0u64; 4];
    let mut call_at = None;
    for (i, case) in cases.iter_mut().enumerate() {
        *case = TEXT + code.len() as u64;
        match i {
            0 if call_in_case0 => {
                call_at = Some(code.len());
                code.extend([0xe8, 0, 0, 0, 0, 0xff, 0xc3]); // call callee; inc ebx
            }
            3 => code.extend(case3_body),
            _ => code.extend([0xff, 0xc3]), // inc ebx
        }
        let rel = loop_head as i64 - (code.len() as i64 + 2);
        code.extend([0xeb, rel as i8 as u8]); // jmp loop
    }
    let done = code.len();
    code[ja_at] = (done - (ja_at + 1)) as u8;
    code.push(0xc3);
    if let Some(at) = call_at {
        // The callee: a separate function after `done`.
        let rel = (code.len() - (at + 5)) as i32;
        code[at + 1..at + 5].copy_from_slice(&rel.to_le_bytes());
        code.push(0xc3);
    }
    (code, cases, jmp_va)
}

pub(super) fn signed_offsets(cases: &[u64]) -> Vec<u8> {
    cases
        .iter()
        .flat_map(|&va| ((va as i64 - DATA as i64) as i32).to_le_bytes())
        .collect()
}

#[test]
fn resolves_switch_with_table_base_loaded_before_the_loop() {
    let (code, cases, jmp_va) = loop_switch(&[0xff, 0xc3], false);
    let analysis = analyze(
        &code,
        &signed_offsets(&cases),
        &[0],
        &[(0, code.len() as u32, 0)],
    );
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("loop switch resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], jmp_va),
        cases.map(Edge::JumpTable)
    );
}

#[test]
fn loop_switch_stays_unresolved_when_a_path_changes_the_base() {
    // case 3: mov r14, rbx; inc ebx: the base differs on one back edge.
    let (code, cases, jmp_va) = loop_switch(&[0x49, 0x89, 0xde, 0xff, 0xc3], false);
    let analysis = analyze(
        &code,
        &signed_offsets(&cases),
        &[0],
        &[(0, code.len() as u32, 0)],
    );
    assert!(!analysis.jump_tables.contains_key(&jmp_va));
}

#[test]
fn loop_switch_keeps_a_nonvolatile_base_across_calls() {
    // case 0 calls (a function entry at the next instruction); r14 survives the call.
    let (code, cases, jmp_va) = loop_switch(&[0xff, 0xc3], true);
    let analysis = analyze(
        &code,
        &signed_offsets(&cases),
        &[0],
        &[(0, code.len() as u32, 0)],
    );
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("resolved across the call");
    assert_eq!(jt.targets, cases);
}

#[test]
fn resolves_table_relative_signed_offset_switch() {
    // `lea rdx, [rip + DATA]; movsxd rcx, dword ptr [rdx + rax*4]; add rcx, rdx; jmp rcx`
    // Note: DATA > TEXT, so all 32-bit offsets are NEGATIVE!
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
        lea_rip(a, Register::RDX, DATA)?;
        a.movsxd(rcx, dword_ptr(rdx + rax * 4))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let data: Vec<u8> = cases
        .iter()
        .flat_map(|&va| {
            let rel = (va as i64 - DATA as i64) as i32;
            assert!(rel < 0, "expected negative table-relative offset");
            rel.to_le_bytes()
        })
        .collect();
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);

    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("table-relative signed offset switch resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
    assert_eq!(
        jump_successors(&analysis.functions[&TEXT], jmp_va),
        cases.map(Edge::JumpTable)
    );
}

#[test]
fn resolves_arbitrary_anchor_relative_signed_table() {
    // `lea rdx, [rip + TEXT]` (section/function anchor, neither __ImageBase nor table_va),
    // `movsxd rax, dword ptr [rdx + rcx*4 + (DATA - TEXT)]`, `add rax, rdx`, `jmp rax`.
    let code = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rcx, ecx)?;
        lea_rip(a, Register::RDX, TEXT)?;
        a.movsxd(rax, dword_ptr(rdx + rcx * 4 + (DATA - TEXT) as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let data: Vec<u8> = cases
        .iter()
        .flat_map(|&va| ((va - TEXT) as i32).to_le_bytes())
        .collect();
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);

    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("anchor-relative table resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
}

#[test]
fn resolves_absolute_64bit_pointer_table_register_and_memory_jmp() {
    // Variant A: `lea rdx, [rip + DATA]; mov rax, qword ptr [rdx + rax*8]; jmp rax` (via discover)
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
        lea_rip(a, Register::RDX, DATA)?;
        a.mov(rax, qword_ptr(rdx + rax * 8))?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let data: Vec<u8> = cases.iter().flat_map(|&va| va.to_le_bytes()).collect();
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);

    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("64-bit pointer table via register jmp resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);

    // Variant B: direct `jmp qword ptr [rdx + rax*8]` resolved via `jump_table::resolve`.
    let code_mem = assemble_at_text(|a| {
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
        a.jmp(qword_ptr(rdx + rax * 8))?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_mem = find_four_cases(&code_mem);
    let data_mem: Vec<u8> = cases_mem.iter().flat_map(|&va| va.to_le_bytes()).collect();
    let mut image = CodeImage::new(
        BASE,
        vec![
            CodeSection::new(TEXT, &code_mem, true),
            CodeSection::new(DATA, &data_mem, false),
        ],
        vec![TEXT],
    );
    image.function_table = FunctionTable::new(vec![FunctionRange {
        start: TEXT,
        end: TEXT + code_mem.len() as u64,
        function: TEXT,
    }]);
    let mut dec = Decoder::with_ip(64, &code_mem, TEXT, DecoderOptions::NONE);
    let mut instrs = Vec::new();
    while dec.can_decode() {
        let i = dec.decode();
        let is_jmp = i.flow_control() == iced_x86::FlowControl::IndirectBranch;
        instrs.push(i);
        if is_jmp {
            break;
        }
    }
    let steps: Vec<super::Step<'_>> = instrs
        .iter()
        .map(|instr| super::Step {
            instr,
            taken: (instr.flow_control() == iced_x86::FlowControl::ConditionalBranch)
                .then_some(false),
        })
        .collect();
    let jt_mem = super::resolve(&image, &steps).expect("direct jmp [rdx+rax*8] resolved");
    assert_eq!(jt_mem.site, instrs.last().unwrap().ip());
    assert_eq!(jt_mem.load_site, jt_mem.site);
    assert_eq!(jt_mem.table, DATA);
    assert_eq!(jt_mem.targets, cases_mem);
}

#[test]
fn resolves_two_level_word_index_and_swapped_sib_byte_index() {
    // Variant A: 16-bit word index table `[rdx + rax*2 + idx_rva]` -> 32-bit RVA table.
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
        a.movzx(eax, word_ptr(rdx + rax * 2 + (DATA_RVA + 0x20) as i32))?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases = find_four_cases(&code);
    let jmp_va = find_indirect_jmp(&code);
    let mut data = rva_table(cases.map(|va| (va - BASE) as u32));
    data.resize(0x20, 0xcc);
    for idx in [0u16, 3, 1, 2, 3, 0] {
        data.extend_from_slice(&idx.to_le_bytes());
    }
    let analysis = analyze(&code, &data, &[0], &[(0, code.len() as u32, 0)]);
    let jt = analysis
        .jump_tables
        .get(&jmp_va)
        .expect("two-level word index table resolved");
    assert_eq!(jt.table, DATA);
    assert_eq!(jt.targets, cases);
    let idx = jt.index.expect("word JumpTableIndex present");
    assert_eq!(idx.table, DATA + 0x20);
    assert_eq!(idx.len, 12); // 6 u16 entries = 12 bytes

    // Variant B: Byte index table via `lea r8, [rip + idx_table]` with SWAPPED SIB `[rax + r8]`.
    let code_swapped = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 5)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::R8, DATA + 0x20)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.movzx(eax, byte_ptr(rax + r8))?; // swapped: index in base slot, table in index slot!
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_s = find_four_cases(&code_swapped);
    let jmp_s = find_indirect_jmp(&code_swapped);
    let mut data_s = rva_table(cases_s.map(|va| (va - BASE) as u32));
    data_s.resize(0x20, 0xcc);
    data_s.extend_from_slice(&[0, 1, 2, 3, 1, 0]);
    let analysis_s = analyze(
        &code_swapped,
        &data_s,
        &[0],
        &[(0, code_swapped.len() as u32, 0)],
    );
    let jt_s = analysis_s
        .jump_tables
        .get(&jmp_s)
        .expect("swapped SIB byte index table resolved");
    assert_eq!(jt_s.targets, cases_s);
    assert_eq!(jt_s.index.unwrap().table, DATA + 0x20);
    assert_eq!(jt_s.index.unwrap().len, 6);
}

#[test]
fn resolves_and_power_of_two_bounds() {
    // 32-bit `and ecx, 3` (no cmp/ja at all; also zero-extends rcx!).
    let code32 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.and(ecx, 3)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases32 = find_four_cases(&code32);
    let jmp32 = find_indirect_jmp(&code32);
    let data32 = rva_table(cases32.map(|va| (va - BASE) as u32));
    let analysis32 = analyze(&code32, &data32, &[0], &[(0, code32.len() as u32, 0)]);
    assert_eq!(
        analysis32
            .jump_tables
            .get(&jmp32)
            .expect("32-bit `and` bound resolved")
            .targets,
        cases32
    );

    // 64-bit `and rcx, 3` (no cmp/ja at all).
    let code64 = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.and(rcx, 3)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases64 = find_four_cases(&code64);
    let jmp64 = find_indirect_jmp(&code64);
    let data64 = rva_table(cases64.map(|va| (va - BASE) as u32));
    let analysis64 = analyze(&code64, &data64, &[0], &[(0, code64.len() as u32, 0)]);
    assert_eq!(
        analysis64
            .jump_tables
            .get(&jmp64)
            .expect("64-bit `and` bound resolved")
            .targets,
        cases64
    );
}

#[test]
fn resolves_sub_cmp_ja_and_signed_guards_in_predecessor_blocks() {
    // 1) `sub ecx, 10; cmp ecx, 3; ja default` WITHOUT `movsxd` (relies on 32-bit `sub` zero-extending `rcx`).
    let code_sub = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.sub(ecx, 10)?;
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_sub = find_four_cases(&code_sub);
    let jmp_sub = find_indirect_jmp(&code_sub);
    let data_sub = rva_table(cases_sub.map(|va| (va - BASE) as u32));
    let analysis_sub = analyze(&code_sub, &data_sub, &[0], &[(0, code_sub.len() as u32, 0)]);
    assert_eq!(
        analysis_sub
            .jump_tables
            .get(&jmp_sub)
            .expect("sub + cmp + ja without movsxd resolved")
            .targets,
        cases_sub
    );

    // 2) Range check BEFORE `lea eax, [rcx - 10]`: `cmp ecx, 10; jb def; cmp ecx, 13; ja def; lea eax, [rcx - 10]`.
    let code_range = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 10)?;
        a.jb(def)?;
        a.cmp(ecx, 13)?;
        a.ja(def)?;
        a.lea(eax, ptr(rcx - 10))?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_range = find_four_cases(&code_range);
    let jmp_range = find_indirect_jmp(&code_range);
    let data_range = rva_table(cases_range.map(|va| (va - BASE) as u32));
    let analysis_range = analyze(
        &code_range,
        &data_range,
        &[0],
        &[(0, code_range.len() as u32, 0)],
    );
    assert_eq!(
        analysis_range
            .jump_tables
            .get(&jmp_range)
            .expect("jb + ja + lea [rcx-10] resolved")
            .targets,
        cases_range
    );

    // 3) Signed `test + js + cmp + jg` in predecessor blocks.
    let code_jg = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.test(ecx, ecx)?;
        a.js(def)?;
        a.cmp(ecx, 3)?;
        a.jg(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_jg = find_four_cases(&code_jg);
    let jmp_jg = find_indirect_jmp(&code_jg);
    let data_jg = rva_table(cases_jg.map(|va| (va - BASE) as u32));
    let analysis_jg = analyze(&code_jg, &data_jg, &[0], &[(0, code_jg.len() as u32, 0)]);
    assert_eq!(
        analysis_jg
            .jump_tables
            .get(&jmp_jg)
            .expect("signed test+js+cmp+jg resolved")
            .targets,
        cases_jg
    );

    // 4) Signed `cmp ecx, 4; jge default` with `movsxd` scheduled BEFORE `cmp` + `jge`.
    let code_jge = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.movsxd(rax, ecx)?;
        a.cmp(ecx, 4)?;
        a.jge(def)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_jge = find_four_cases(&code_jge);
    let jmp_jge = find_indirect_jmp(&code_jge);
    let data_jge = rva_table(cases_jge.map(|va| (va - BASE) as u32));
    let analysis_jge = analyze(&code_jge, &data_jge, &[0], &[(0, code_jge.len() as u32, 0)]);
    assert_eq!(
        analysis_jge
            .jump_tables
            .get(&jmp_jge)
            .expect("movsxd before cmp+jge resolved")
            .targets,
        cases_jge
    );

    // 5) Pre-scaled index (`shl rax, 2`) + pre-computed element pointer (`lea rcx, [rdx + rax + table_rva]`).
    let code_prescaled = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 3)?;
        a.ja(def)?;
        a.movsxd(rax, ecx)?;
        a.shl(rax, 2)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.lea(rcx, ptr(rdx + rax + DATA_RVA as i32))?;
        a.mov(eax, dword_ptr(rcx))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_ps = find_four_cases(&code_prescaled);
    let jmp_ps = find_indirect_jmp(&code_prescaled);
    let data_ps = rva_table(cases_ps.map(|va| (va - BASE) as u32));
    let analysis_ps = analyze(
        &code_prescaled,
        &data_ps,
        &[0],
        &[(0, code_prescaled.len() as u32, 0)],
    );
    assert_eq!(
        analysis_ps
            .jump_tables
            .get(&jmp_ps)
            .expect("pre-scaled shl + lea ptr resolved")
            .targets,
        cases_ps
    );
}

#[test]
fn rejects_unsafe_and_invalid_extended_patterns() {
    // 1) Unguarded `sub` after upper-only check (`ecx` could be < 10 and wrap!).
    let code_wrap = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, 13)?;
        a.ja(def)?;
        a.sub(ecx, 10)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_wrap = find_four_cases(&code_wrap);
    let jmp_wrap = (find_indirect_jmp(&code_wrap) - TEXT) as u32;
    let data_wrap = rva_table(cases_wrap.map(|va| (va - BASE) as u32));
    assert_not_proven(
        &analyze(
            &code_wrap,
            &data_wrap,
            &[0],
            &[(0, code_wrap.len() as u32, 0)],
        ),
        jmp_wrap,
    );

    // 2) Negative signed upper bound (`cmp ecx, -1; jg default`).
    let code_neg = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.cmp(ecx, -1)?;
        a.jg(def)?;
        a.movsxd(rax, ecx)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(ecx, dword_ptr(rdx + rax * 4 + DATA_RVA as i32))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_neg = find_four_cases(&code_neg);
    let jmp_neg = (find_indirect_jmp(&code_neg) - TEXT) as u32;
    let data_neg = rva_table(cases_neg.map(|va| (va - BASE) as u32));
    assert_not_proven(
        &analyze(&code_neg, &data_neg, &[0], &[(0, code_neg.len() as u32, 0)]),
        jmp_neg,
    );

    // 3) Volatile base register (`rdx`) clobbered by `call` before jump-table lookup.
    let code_clobber = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def, mut helper) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        lea_rip(a, Register::RDX, BASE)?;
        a.call(helper)?;
        a.cmp(eax, 3)?;
        a.ja(def)?;
        a.movsxd(rcx, eax)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)?;
        a.set_label(&mut helper)?;
        a.mov(eax, 1)?;
        a.ret()?;
        Ok(())
    });
    let cases_cl = find_four_cases(&code_clobber);
    let jmp_cl = (find_indirect_jmp(&code_clobber) - TEXT) as u32;
    let data_cl = rva_table(cases_cl.map(|va| (va - BASE) as u32));
    assert_unresolved(&analyze(&code_clobber, &data_cl, &[0], &[]), jmp_cl);

    // 4) Table-relative signed offset pointing outside the containing `.pdata` function.
    let code_rel = assemble_at_text(|a| {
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
        a.movsxd(rcx, dword_ptr(rdx + rax * 4))?;
        a.add(rcx, rdx)?;
        a.jmp(rcx)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_rel = find_four_cases(&code_rel);
    let jmp_rel = (find_indirect_jmp(&code_rel) - TEXT) as u32;
    let data_rel: Vec<u8> = cases_rel
        .iter()
        .flat_map(|&va| ((va as i64 - DATA as i64) as i32).to_le_bytes())
        .collect();
    let def_off = (cases_rel[3] - TEXT) as u32;
    assert_unresolved(
        &analyze(
            &code_rel,
            &data_rel,
            &[0],
            &[(0, def_off, 0), (def_off, code_rel.len() as u32, def_off)],
        ),
        jmp_rel,
    );

    // 5) Absolute 64-bit pointer table with a non-code target in `.rdata`.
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
    let mut cases_abs = find_four_cases(&code_abs);
    cases_abs[2] = DATA + 0x20; // non-executable data target
    let jmp_abs = (find_indirect_jmp(&code_abs) - TEXT) as u32;
    let mut data_abs: Vec<u8> = cases_abs.iter().flat_map(|&va| va.to_le_bytes()).collect();
    data_abs.resize(0x30, 0);
    assert_unresolved(&analyze(&code_abs, &data_abs, &[0], &[]), jmp_abs);

    // 6) `and ecx, 7` when entries 4..7 point into data (out-of-code targets must reject all).
    let code_and = assemble_at_text(|a| {
        let (mut c0, mut c1, mut c2, mut def) = (
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        );
        a.and(ecx, 7)?;
        lea_rip(a, Register::RDX, BASE)?;
        a.mov(eax, dword_ptr(rdx + rcx * 4 + DATA_RVA as i32))?;
        a.add(rax, rdx)?;
        a.jmp(rax)?;
        emit_four_cases(a, &mut c0, &mut c1, &mut c2, &mut def)
    });
    let cases_and = find_four_cases(&code_and);
    let jmp_and = (find_indirect_jmp(&code_and) - TEXT) as u32;
    let mut data_and = rva_table(cases_and.map(|va| (va - BASE) as u32));
    data_and.extend_from_slice(&rva_table([DATA_RVA; 4]));
    assert_unresolved(&analyze(&code_and, &data_and, &[0], &[]), jmp_and);
}


/// Assembles `build` at `TEXT`; returns the bytes and the address of every label in `labels`
/// order (labels are created by `build` and pushed into the vector).
pub(super) fn assemble_labeled(
    build: impl FnOnce(&mut CodeAssembler, &mut Vec<CodeLabel>) -> Result<(), iced_x86::IcedError>,
) -> (Vec<u8>, Vec<u64>) {
    let mut a = CodeAssembler::new(64).expect("64-bit assembler");
    let mut labels = Vec::new();
    build(&mut a, &mut labels).expect("assemble");
    let result = a
        .assemble_options(
            TEXT,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .expect("encode at TEXT");
    let ips = labels
        .iter()
        .map(|l| result.label_ip(l).expect("label ip"))
        .collect();
    (result.inner.code_buffer, ips)
}

/// Table-relative signed 32-bit offsets of `targets` (table at `DATA`), followed by a zero
/// entry (which points at the table itself, not at code).
pub(super) fn signed_table(targets: &[u64]) -> Vec<u8> {
    let mut out = signed_offsets(targets);
    out.extend(0i32.to_le_bytes());
    out
}

pub(super) fn find_indirect_jmp_after(code: &[u8], from: u64) -> u64 {
    let mut dec = Decoder::with_ip(64, code, TEXT, DecoderOptions::NONE);
    while dec.can_decode() {
        let instr = dec.decode();
        if instr.ip() >= from && instr.flow_control() == iced_x86::FlowControl::IndirectBranch {
            return instr.ip();
        }
    }
    panic!("no indirect jmp after {from:#x}");
}

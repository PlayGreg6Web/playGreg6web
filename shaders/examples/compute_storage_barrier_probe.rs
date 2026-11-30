//! Original synthetic cross-wave storage exchange, with all producer stores
//! and consumer loads explicitly waited as required by the RDNA2 ISA.
use playgta6_shaders::rdna2::decode_program;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
fn vop1(op: u32, d: u32, s: u32) -> u32 {
    (0b0111_111 << 25) | (d << 17) | (op << 9) | s
}
fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    (op << 25) | (d << 17) | (b << 9) | a
}
fn sopc(op: u32, a: u32, b: u32) -> u32 {
    (0b1011_1111_0 << 23) | (op << 16) | (b << 8) | a
}
fn sopp(op: u32, i: i16) -> u32 {
    (0b1011_1111_1 << 23) | (op << 16) | (i as u16 as u32)
}
fn mubuf(op: u32, offset: u32, addr: u32, data: u32, desc: u32) -> [u32; 2] {
    [
        (0b111000 << 26) | (op << 18) | (1 << 12) | offset,
        (128 << 24) | (desc << 16) | (data << 8) | addr,
    ]
}
fn global_id(dest: u32, lane: u32) -> [u32; 2] {
    [
        (0b110101u32 << 26) | (0x346 << 16) | dest,
        ((256 + lane) << 18) | ((128 + 7) << 9) | 8,
    ]
}
fn main() {
    // Four independent workgroups; delay the upper 64 lanes with 50 dependent
    // loads from byte offsets 1024 and 1028 of a separate read-only buffer.
    let mut w = vec![
        vop2(0x25, 4, 129, 0),
        vop1(1, 6, 128),
        (0b0111_110u32 << 25) | (0xc1 << 17) | 191,
        sopp(6, 150),
    ];
    for _ in 0..50 {
        w.extend_from_slice(&mubuf(0x0c, 1024, 6, 6, 2));
        w.push(sopp(0x0c, 0x3f70));
    }
    w.push(vop2(0x25, 4, 262, 4));
    w.extend_from_slice(&global_id(7, 0));
    w.push(vop2(0x1a, 7, 130, 7));
    w.extend_from_slice(&mubuf(0x1c, 0, 7, 4, 3)); // scratch[group*128+lane] = lane+1
    w.push((0b1011u32 << 28) | (0x17 << 23) | (125 << 16)); // s_waitcnt_vscnt null, 0
    w.extend_from_slice(&[sopc(10, 8, 132), sopp(4, 1), sopp(10, 0)]); // group-uniform barrier
    w.push(vop2(0x1d, 5, 192, 0)); // partner lane = lane ^ 64
    w.extend_from_slice(&global_id(5, 5));
    w.push(vop2(0x1a, 5, 130, 5));
    let mut load_partner = mubuf(0x0c, 0, 5, 6, 3);
    load_partner[0] |= 1 << 14; // GLC=1: bypass L0 and fetch the producer's data from L2.
    w.extend_from_slice(&load_partner);
    w.push(sopp(0x0c, 0x3f70)); // s_waitcnt vmcnt(0)
    w.extend_from_slice(&mubuf(0x1c, 0, 7, 6, 1)); // store to separate output
    w.push(sopp(1, 0));
    let bytes: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let decoded = decode_program(&bytes);
    assert_eq!(
        decoded
            .iter()
            .filter(|i| i.format_text() == "s_waitcnt vmcnt(0)")
            .count(),
        51
    );
    assert_eq!(
        decoded
            .iter()
            .filter(|i| i.format_text() == "s_waitcnt_vscnt null, 0x0000")
            .count(),
        1
    );
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [128, 1, 1],
            workgroup_id_sgpr_base: Some(8),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.naga_validated);
    assert_eq!(out.bindings.len(), 3);
    for (binding, expected) in out.bindings.iter().zip([3, 4, 5]) {
        assert_eq!(binding.binding, expected);
    }
    print!("{}", out.wgsl);
}

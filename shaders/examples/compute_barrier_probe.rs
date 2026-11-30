//! Original synthetic RDNA2 program for `check_rdna2_barrier.cjs`.
//! Each invocation writes its lane index plus one to LDS, synchronizes, then
//! reads the lane 64 positions away and stores that value for GPU readback.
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
fn ds(op: u32, a: u32, data: u32, d: u32) -> [u32; 2] {
    [(0b110110 << 26) | (op << 18), (d << 24) | (data << 8) | a]
}
fn main() {
    // Delay lanes 64..127 with dependent reads of a zero-filled input buffer.
    // This makes the missing cross-wave barrier observable on tested hardware;
    // all lanes still write the same values as the independent oracle.
    let mut w = vec![
        vop2(0x1a, 3, 130, 0),
        vop2(0x25, 4, 129, 0),
        vop1(1, 6, 128),
        (0b0111_110u32 << 25) | (0xC1 << 17) | 191,
        sopp(6, 150),
    ];
    for _ in 0..50 {
        w.extend_from_slice(&[
            (0b111000u32 << 26) | (0x0c << 18) | (1 << 12),
            (128 << 24) | (2 << 16) | (6 << 8) | 6,
            sopp(0x0c, 0x3f70), // wait for the dependent buffer load
        ]);
    }
    w.push(vop2(0x25, 4, 262, 4));
    w.extend_from_slice(&ds(0x0d, 3, 4, 0)); // lds[local_id] = local_id + 1
    w.push(sopp(0x0c, 0xc07fu16 as i16)); // wait for LDS writes before the barrier
    w.extend_from_slice(&[sopc(10, 8, 132), sopp(4, 1), sopp(10, 0)]); // if wg_id.x < 4: barrier
    w.push(vop2(0x1d, 5, 192, 0)); // lane XOR 64
    w.push(vop2(0x1a, 5, 130, 5));
    w.extend_from_slice(&ds(0x36, 5, 0, 6)); // v6 = lds[lane xor 64]
    w.push(sopp(0x0c, 0xc07fu16 as i16)); // wait for LDS read before v6 is consumed
    // v7 = wg_id * 128 + lane, then byte offset
    w.extend_from_slice(&[
        (0b110101u32 << 26) | (0x346 << 16) | 7,
        ((256 + 0) << 18) | ((128 + 7) << 9) | 8,
    ]);
    w.push(vop2(0x1a, 7, 130, 7));
    w.extend_from_slice(&[
        (0b111000u32 << 26) | (0x1c << 18) | (1 << 12),
        (128 << 24) | (1 << 16) | (6 << 8) | 7,
        sopp(1, 0),
    ]);
    let bytes: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let decoded = decode_program(&bytes);
    assert_eq!(
        decoded
            .iter()
            .filter(|i| i.format_text() == "s_waitcnt vmcnt(0)")
            .count(),
        50
    );
    assert_eq!(
        decoded
            .iter()
            .filter(|i| i.format_text() == "s_waitcnt lgkmcnt(0)")
            .count(),
        2
    );
    let o = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [128, 1, 1],
            workgroup_id_sgpr_base: Some(8),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(o.unsupported_op_count, 0);
    assert!(o.naga_validated);
    assert_eq!(o.bindings.len(), 2);
    assert_eq!(o.bindings[0].binding, 3);
    assert_eq!(o.bindings[1].binding, 4);
    print!("{}", o.wgsl);
}

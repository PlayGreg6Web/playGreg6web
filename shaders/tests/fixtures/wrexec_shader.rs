//! Synthetic single-lane EXEC-mask shader used by unit and WebGPU readback tests.
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    (0b0111_111 << 25) | (dst << 17) | (op << 9) | src
}
fn sopp(op: u32, simm: u32) -> u32 {
    (0b1011_1111_1 << 23) | (op << 16) | simm
}
fn store(offset: u32) -> [u32; 2] {
    [
        (0b111000 << 26) | (0x1c << 18) | offset,
        (128 << 24) | (2 << 16) | (1 << 8),
    ]
}
/// Compare v0 with 0.5, then attempt a store under s_andn2_wrexec_b32.
/// A second store after restoring EXEC proves execution completed.
pub fn words(input_one: bool) -> Vec<u32> {
    let mut w = vec![
        vop1(1, 0, if input_one { 242 } else { 128 }), // v0 = 1.0 or 0.0
        (0b0111_110 << 25) | (0x01 << 17) | 240,       // v_cmp_lt_f32 vcc, 0.5, v0
        (0b1011_1110_1 << 23) | (3 << 16) | (0x47 << 8) | 106, // s_andn2_wrexec_b32 s3, vcc_lo
        sopp(0x08, 3),                                 // s_cbranch_execz restore
        vop1(1, 1, 244),                               // v1 = 2.0
    ];
    w.extend_from_slice(&store(0));
    w.extend_from_slice(&[
        (0b1011_1110_1 << 23) | (126 << 16) | (0x03 << 8) | 193, // restore exec_lo
        vop1(1, 1, 246),                                         // v1 = 4.0
    ]);
    w.extend_from_slice(&store(4));
    w.push(sopp(1, 0));
    w
}

//! Synthetic dynamic inputs for the `v_cvt_rpi_i32_f32` WebGPU readback test.
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
fn vop1(op: u32, d: u32, s: u32) -> u32 {
    (0b0111_111 << 25) | (d << 17) | (op << 9) | s
}
fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    (op << 25) | (d << 17) | (b << 9) | a
}
fn sopp(op: u32, i: u16) -> u32 {
    (0b1011_1111_1 << 23) | (op << 16) | u32::from(i)
}
fn mubuf(op: u32, addr: u32, data: u32) -> [u32; 2] {
    [
        (0b111000u32 << 26) | (op << 18) | (1 << 12),
        (128 << 24) | (1 << 16) | (data << 8) | addr,
    ]
}
fn main() {
    // Each workgroup loads, converts and replaces its own word in the same UAV.
    let mut words = vec![vop1(1, 3, 8), vop2(0x1a, 3, 130, 3)];
    words.extend_from_slice(&mubuf(0x0c, 3, 0));
    words.push(sopp(0x0c, 0x3f70)); // wait for buffer load before conversion
    let mode = std::env::args().nth(1).unwrap_or_else(|| "vop1".into());
    match mode.as_str() {
        "vop1" => words.push(vop1(0x0c, 4, 256)),
        // Observe the prior floor(f32(x + 0.5)) conversion on the same adapter.
        "original" => {
            words.push(vop1(1, 5, 240)); // v_mov_b32 v5, 0.5
            words.push(vop2(0x03, 4, 256, 5)); // v_add_f32 v4, v0, v5
            words.push(vop1(0x24, 4, 260)); // v_floor_f32 v4, v4
            words.push(vop1(0x08, 4, 260)); // v_cvt_i32_f32 v4, v4
        }
        "vop3" | "abs" | "neg" | "absneg" => {
            let abs = u32::from(mode == "abs" || mode == "absneg");
            let neg = u32::from(mode == "neg" || mode == "absneg");
            words.extend_from_slice(&[
                (0b110101 << 26) | (0x18c << 16) | (abs << 8) | 4,
                (neg << 29) | 256,
            ]);
        }
        _ => panic!("expected vop1, original, vop3, abs, neg or absneg"),
    }
    words.extend_from_slice(&mubuf(0x1c, 3, 4));
    words.push(sopp(1, 0));
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [1, 1, 1],
            workgroup_id_sgpr_base: Some(8),
            ..Default::default()
        },
    )
    .expect("translate");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.naga_validated);
    assert_eq!(out.bindings.len(), 1);
    assert_eq!(out.bindings[0].binding, 3);
    print!("{}", out.wgsl);
}

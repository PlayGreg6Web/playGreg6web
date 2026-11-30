//! Synthetic EXEC-mask shader used by check_rdna2_wrexec.cjs.
#[path = "../tests/fixtures/wrexec_shader.rs"]
mod fixture;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
fn main() {
    let input_one = match std::env::args().nth(1).as_deref() {
        Some("zero") => false,
        Some("one") => true,
        _ => panic!("expected zero or one"),
    };
    let bytes: Vec<u8> = fixture::words(input_one)
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [1, 1, 1],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.naga_validated);
    print!("{}", out.wgsl);
}

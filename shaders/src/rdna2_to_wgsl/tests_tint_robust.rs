//! `Rdna2TranslateOptions::tint_robust_indexing` (browser packs, #2419): runtime-array index clamps
//! that only repeat Tint's robustness transform are dropped; zero-OOB guards stay.

use super::*;
use crate::rdna2_to_wgsl::tests::{
    assert_naga_wgsl_valid, enc_mubuf_full, enc_sopp, enc_vop2, words_to_bytes,
};

/// `buffer_load_dword v1, v0, s[4:7]` + `v2` from `s[8:11]`, `v1 += v2`,
/// `buffer_store_dword v1, v0, s[12:15]`, `s_endpgm` (all `offen`).
fn load_add_store() -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 1, 1, 128));
    w.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 2, 2, 128));
    w.push(enc_vop2(0x25, 1, 256 + 1, 2));
    w.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 1, 3, 128));
    w.push(enc_sopp(0x01, 0));
    words_to_bytes(&w)
}

fn translate(bytes: &[u8], tint_robust_indexing: bool) -> Rdna2WgslOutput {
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        tint_robust_indexing,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(bytes, &opts).expect("synthetic shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
    out
}

/// Browser output: no `min(` clamps or their `arrayLength` temporaries, the zero-OOB `select`s
/// and the store's `if (i < arrayLength)` guard stay exactly as on native.
const BROWSER_BODY: &str = "let _a = (local_id.x >> 2u);
let _b = sbuf0_[_a];
let _c = sbuf1_[_a];
if (_a < arrayLength((&uav_buf0_))) {
uav_buf0_[_a] = (select(0u, _b, (_a < arrayLength((&sbuf0_)))) + select(0u, _c, (_a < arrayLength((&sbuf1_)))));
}
return;
";

#[test]
fn browser_drops_runtime_array_clamps_and_keeps_zero_oob_guards() {
    let bytes = load_add_store();
    let native = translate(&bytes, false).wgsl;
    assert_eq!(
        native.matches("[min(").count(),
        2,
        "native keeps its clamps:
{native}"
    );
    let browser = translate(&bytes, true).wgsl;
    assert!(
        browser.contains(BROWSER_BODY),
        "browser WGSL:
{browser}"
    );
    assert!(!browser.contains("min("), "{browser}");
    assert_eq!(
        browser.matches("select(0u, ").count(),
        native.matches("select(0u, ").count(),
        "zero-OOB guards are semantic and must survive"
    );
    assert!(browser.len() < native.len());
}

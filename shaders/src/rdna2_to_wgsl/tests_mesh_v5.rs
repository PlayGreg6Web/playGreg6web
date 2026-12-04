use super::tests::{enc_exp, enc_sop1, enc_sopp, enc_vop1, enc_vop2, words_to_bytes};
use super::{Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl};
use crate::rdna2::{SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE};
use crate::wave_emul::interp::{Memory, Val, run_compute};

fn parse_and_validate_wgsl(wgsl: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(wgsl).expect("WGSL parse failed");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator.validate(&module).expect("Naga validation failed");
    module
}

#[test]
fn mesh_v5_seeded_with_packed_linear_workgroup_id_and_exp_prim_strips_edge_flags() {
    // GFX10.3 NGG fast-launch Mesh shader:
    //   - Reads `v5` before write: `v_lshrrev_b32 v6, 7, v5` -> `SV_GroupID` linear index!
    //   - Exports `v6` (the unpacked linear workgroup ID) in `pos0.x` and `(v5 & 0x7F)` in `pos0.y`.
    //   - Emits `exp prim` with all 3 edge flags set (bit 9, bit 19, bit 29 = 1) alongside
    //     vertex indices (1, 2, 3), verifying `0x1FF` strips the edge flags so indices stay
    //     within `0..255` instead of becoming `513..515` and getting clipped by `mesh_draw_vertex_wgsl`.
    let mut words = Vec::new();
    // m0 = (1 << 12) | 2 -> 2 vertices, 1 primitive (record_words = 15; 4 groups = 60 <= RUNTIME_ARRAY_LEN=64)
    words.push(enc_sop1(0x03, 124, 0xFF));
    words.push((1u32 << 12) | 2u32);
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));

    // v6 = v5 >> 7 (VOP2 0x16 = v_lshrrev_b32; src0 = inline imm 7 = 128 + 7, vsrc1 = 5)
    words.push(enc_vop2(0x16, 6, 128 + 7, 5));
    // v7 = v5 & 0x7F (VOP2 0x1B = v_and_b32; src0 = literal 0xFF, vsrc1 = 5)
    words.push(enc_vop2(0x1B, 7, 0xFF, 5));
    words.push(0x7Fu32);
    words.push(enc_vop1(0x01, 2, 128)); // v2 = 0
    words.push(enc_vop1(0x01, 3, 242)); // v3 = 1.0
    // exp pos0 v6, v7, v2, v3
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [6, 7, 2, 3]));

    // prim_word = (edge2|3)<<20 | (edge1|2)<<10 | (edge0|1) = (0x203<<20) | (0x202<<10) | 0x201
    let prim_with_edge_flags = ((0x200u32 | 3u32) << 20) | ((0x200u32 | 2u32) << 10) | (0x200u32 | 1u32);
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push(prim_with_edge_flags);
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [2, 1, 1],
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("mesh shader reading v5 must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);

    let layout = out.mesh_output.expect("mesh_output layout");
    let record_words = layout.group_record_words() as usize;
    let index_base = layout.index_base_words() as usize;

    let module = parse_and_validate_wgsl(&out.wgsl);
    let ms_name = module
        .global_variables
        .iter()
        .find_map(|(_, g)| {
            g.binding
                .as_ref()
                .is_some_and(|b| b.group == 3 && b.binding == 0)
                .then(|| g.name.clone())
                .flatten()
        })
        .expect("ms_out global");

    let num_groups = [2u32, 2u32, 1u32];
    let mem = Memory::new(&module);
    mem.set(
        &module,
        &ms_name,
        Val::C(vec![Val::U(0xDEAD_BEEF); crate::wave_emul::interp::RUNTIME_ARRAY_LEN]),
    );
    run_compute(&module, &mem, "cs_main", num_groups);
    let buf = mem.get(&module, &ms_name);
    let words_out = buf.comps();

    for gy in 0..num_groups[1] {
        for gx in 0..num_groups[0] {
            let wg_linear = gx + num_groups[0] * gy;
            let rec = (wg_linear as usize) * record_words;
            assert_eq!(words_out[rec].u(), 2, "vertex count for group {wg_linear}");
            assert_eq!(words_out[rec + 1].u(), 1, "prim count for group {wg_linear}");
            for lane in 0..2usize {
                let vbase = rec + 4 + lane * (layout.vertex_words as usize);
                assert_eq!(
                    words_out[vbase].u(),
                    wg_linear,
                    "v5 >> 7 must equal wg_linear for group ({gx},{gy}) lane {lane}"
                );
                assert_eq!(
                    words_out[vbase + 1].u(),
                    lane as u32,
                    "v5 & 0x7F must equal local_invocation_index for group ({gx},{gy}) lane {lane}"
                );
            }
            assert_eq!(
                [
                    words_out[rec + index_base].u(),
                    words_out[rec + index_base + 1].u(),
                    words_out[rec + index_base + 2].u(),
                ],
                [1, 2, 3],
                "exp prim must strip edge-flag bits 9/19/29 for group {wg_linear}"
            );
        }
    }
}

//! Compute stages take `COMPUTE_PGM_RSRC2` / `COMPUTE_NUM_THREAD_*` from the `FSSM` metadata of
//! their DXIL container's own native stage (`compute_pipelines[].cs.embedded_code_identity`).

use std::fs;

use crate::convert::{fnv1a_64, format_shader_hash};
use crate::pack::read_pack;

use super::super::*;
use super::{build_minimal_compute_rdna2, enc_sopp, enc_vop1, make_temp_dir, words_to_bytes};

/// `FSSM` v0x101 blob with only a compute record (`ext + 0x24` RSRC2, `ext + 0x28..` NUM_THREAD).
fn cs_fssm_blob(rsrc2: u32, num_threads: [u32; 3]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    let mut pl = vec![0u8; 0x200];
    pl[0..8].copy_from_slice(&6u64.to_le_bytes());
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        pl[slot_off..slot_off + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    pl[0x60..0x68].copy_from_slice(&0xb0u64.to_le_bytes());
    let ext = 0xb0 + 0x54;
    pl[ext + 0x24..ext + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
    for (i, t) in num_threads.iter().enumerate() {
        pl[ext + 0x28 + 4 * i..ext + 0x2c + 4 * i].copy_from_slice(&t.to_le_bytes());
    }
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(pl.len() as u64).to_le_bytes());
    out.extend_from_slice(&pl);
    out
}

fn pack_with_twin(link: bool) -> String {
    let root = make_temp_dir("playgta6_rdna2_pack_cs_registers");
    let native = root.join("native");
    fs::create_dir_all(&native).unwrap();
    let cs = build_minimal_compute_rdna2();
    let twin = words_to_bytes(&[enc_vop1(0x01, 2, 242), enc_sopp(0x0A, 0), enc_sopp(0x01, 0)]);
    let (cs_id, twin_id) = (
        format_shader_hash(fnv1a_64(&cs)),
        format_shader_hash(fnv1a_64(&twin)),
    );
    fs::write(native.join(format!("{cs_id}.bin")), &cs).unwrap();
    fs::write(
        native.join(format!("{cs_id}.meta")),
        [3u8, 4, 0, 0, 4, 1, 0, 0],
    )
    .unwrap();
    fs::write(native.join(format!("{twin_id}.bin")), &twin).unwrap();
    // USER_SGPR 4, TGID_X/Y_EN, TIDIG_COMP_CNT 1; 8x8x1 threads.
    fs::write(
        native.join(format!("{twin_id}.meta")),
        cs_fssm_blob(0x0988, [8, 8, 1]),
    )
    .unwrap();
    let embedded = if link {
        format!(r#", "embedded_code_identity": "{twin_id}""#)
    } else {
        String::new()
    };
    let manifest = format!(
        r#"{{"schema": "playgta6-pipeline-dump", "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{cs_id}", "stage": "compute", "code_file": "native/{cs_id}.bin", "metadata_file": "native/{cs_id}.meta"}},
    {{"code_identity": "{twin_id}", "stage": "compute", "code_file": "native/{twin_id}.bin", "metadata_file": "native/{twin_id}.meta"}}
  ],
  "dxil": [], "root_signatures": [], "pipelines": [],
  "compute_pipelines": [{{"index": 0, "cs": {{"dxil_identity": "0x01", "native_code_identity": "{cs_id}"{embedded}}}, "root_signature": -1}}]
}}"#
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, manifest).unwrap();
    let result = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default()).expect("pack");
    let decoded = read_pack(&result.pack_bytes).expect("pack decodes");
    let _ = fs::remove_dir_all(&root);
    decoded
        .entries
        .into_iter()
        .find(|e| e.hash == fnv1a_64(&cs))
        .expect("compute entry")
        .wgsl
}

#[test]
fn compute_stage_uses_embedded_twin_registers() {
    assert!(pack_with_twin(true).contains("@workgroup_size(8, 8, 1)"));
    assert!(pack_with_twin(false).contains("@workgroup_size(64, 1, 1)"));
}

#[test]
fn manifest_links_compute_twin_metadata() {
    let json = r#"{"schema": "playgta6-pipeline-dump", "schema_version": 1,
      "native_stages": [
        {"code_identity": "0x0a", "stage": "compute", "code_file": "native/0x0a.bin", "metadata_file": "native/0x0a.meta"},
        {"code_identity": "0x0b", "stage": "compute", "code_file": "native/0x0b.bin", "metadata_file": "native/0x0b.meta"},
        {"code_identity": "0x0c", "stage": "pixel", "code_file": "native/0x0c.bin", "metadata_file": "native/0x0c.meta"}
      ],
      "compute_pipelines": [
        {"cs": {"native_code_identity": "0x0a", "embedded_code_identity": "0x0b"}},
        {"cs": {"native_code_identity": "0x0b", "embedded_code_identity": "0x0b"}},
        {"cs": {"native_code_identity": "0x0c", "embedded_code_identity": ""}}
      ]}"#;
    let m = parse_pipeline_dump_manifest(json).expect("manifest parses");
    assert_eq!(
        m.native_stages[0].register_metadata_file.as_deref(),
        Some("native/0x0b.meta")
    );
    assert_eq!(m.native_stages[1].register_metadata_file, None);
    assert_eq!(m.native_stages[2].register_metadata_file, None);
}

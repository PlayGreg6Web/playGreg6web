use std::fs;

use crate::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use crate::pack::{PACK_ENTRY_BYTES, PACK_HEADER_BYTES, read_pack};
use crate::rdna2_to_wgsl::Rdna2StageOverride;

use super::super::*;
use super::{
    assert_naga_wgsl_valid, build_fullscreen_triangle_vs_rdna2, build_minimal_compute_rdna2,
    build_textured_splash_ps_rdna2, enc_exp, enc_sopp, enc_vintrp, enc_vop1, enc_vop2,
    make_temp_dir, words_to_bytes,
};

#[test]
fn effective_jobs_resolves_default_and_clamps_zero() {
    assert!(Rdna2PackOptions::default().effective_jobs() >= 1);
    assert_eq!(
        Rdna2PackOptions {
            jobs: Some(0),
            ..Rdna2PackOptions::default()
        }
        .effective_jobs(),
        1
    );
    assert_eq!(
        Rdna2PackOptions {
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        }
        .effective_jobs(),
        1
    );
    assert_eq!(
        Rdna2PackOptions {
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        }
        .effective_jobs(),
        4
    );
}

#[test]
fn pack_rdna2_blobs_parallel_jobs_4_matches_jobs_1_bit_for_bit() {
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let cs_bytes = build_minimal_compute_rdna2();

    // Build several distinct valid shaders of varying sizes plus one oversize shader.
    let make_alu_ps = |iters: usize, dst_reg: u8| -> Vec<u8> {
        let mut words = Vec::with_capacity(iters * 2 + 6);
        words.push(enc_vintrp(0, dst_reg, 0, 0, 0));
        words.push(enc_vintrp(0, dst_reg + 1, 0, 1, 0));
        for _ in 0..iters {
            words.push(enc_vop2(0x03, dst_reg, 256 + u16::from(dst_reg), dst_reg + 1));
            words.push(enc_vop2(0x08, dst_reg + 1, 256 + u16::from(dst_reg + 1), dst_reg));
        }
        words.extend_from_slice(&enc_exp(
            0,
            0xF,
            false,
            true,
            true,
            [dst_reg, dst_reg + 1, dst_reg, dst_reg + 1],
        ));
        words.push(enc_sopp(0x01, 0));
        words_to_bytes(&words)
    };

    let med_ps_a = make_alu_ps(6, 1);
    let med_ps_b = make_alu_ps(12, 2);
    let med_ps_c = make_alu_ps(18, 3);
    let oversize_ps = make_alu_ps(90, 4);

    let blobs = vec![
        Rdna2BlobInput::new("a_vs_0000000000004001.rdna2", vs_bytes.clone()),
        Rdna2BlobInput::new("b_ps_0000000000004002.rdna2", ps_bytes.clone()),
        Rdna2BlobInput::new("c_cs_0000000000004003.rdna2", cs_bytes.clone()),
        // Duplicate hash with identical bytes (exercises dedup + duplicate-hash skip)
        Rdna2BlobInput::new("d_vs_dup_0000000000004001.rdna2", vs_bytes.clone()),
        // Identical bytes under a distinct hash (exercises dedup reuse under new hash)
        Rdna2BlobInput::new("e_cs_alias_0000000000004004.rdna2", cs_bytes.clone()),
        Rdna2BlobInput::new("f_ps_0000000000004005.rdna2", med_ps_a),
        Rdna2BlobInput::new("g_ps_0000000000004006.rdna2", med_ps_b),
        Rdna2BlobInput::new("h_ps_0000000000004007.rdna2", med_ps_c),
        // Oversize stage
        Rdna2BlobInput::new("i_ps_0000000000004008.rdna2", oversize_ps),
        // Invalid / too-short blobs (best-effort failures)
        Rdna2BlobInput::new("j_empty.bin", vec![]),
        Rdna2BlobInput::new("k_short_0000000000004009.rdna2", vec![0xDE, 0xAD]),
    ];

    // Measure the oversize threshold from a baseline pass.
    let baseline = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("baseline blobs pack should succeed");
    let oversize_len = baseline
        .entries
        .iter()
        .find(|e| e.hash == 0x4008)
        .unwrap()
        .wgsl
        .len();
    let max_other_len = baseline
        .entries
        .iter()
        .filter(|e| e.hash != 0x4008)
        .map(|e| e.wgsl.len())
        .max()
        .unwrap();
    assert!(oversize_len > max_other_len);

    let opts_j1 = Rdna2PackOptions {
        best_effort: true,
        max_wgsl_bytes: Some(max_other_len),
        jobs: Some(1),
        ..Rdna2PackOptions::default()
    };
    let opts_j4 = Rdna2PackOptions {
        jobs: Some(4),
        ..opts_j1.clone()
    };

    let res_j1 = pack_rdna2_blobs(&blobs, &opts_j1).expect("jobs=1 pack should succeed");
    let res_j4 = pack_rdna2_blobs(&blobs, &opts_j4).expect("jobs=4 pack should succeed");

    assert_eq!(res_j1.pack_bytes, res_j4.pack_bytes);
    assert_eq!(res_j1.summary.to_json(), res_j4.summary.to_json());
    assert_eq!(res_j1.summary.to_text(), res_j4.summary.to_text());
    assert_eq!(res_j1.summary, res_j4.summary);
    assert_eq!(res_j4.summary.total_blobs, blobs.len());
    assert_eq!(res_j4.summary.translated_ok, 7);
    assert_eq!(res_j4.summary.skipped_oversize, 1);
    assert_eq!(res_j4.summary.failed, 2);
    assert_eq!(res_j4.summary.skipped_or_failed, 4); // 1 dup + 1 oversize + 2 short

    // Also verify reversed input order + tight max_pack_bytes budget match bit-for-bit.
    let mut blobs_rev = blobs.clone();
    blobs_rev.reverse();
    let tight_budget = (res_j1.pack_bytes.len() as u64).saturating_sub(1);
    let budget_j1 = Rdna2PackOptions {
        max_pack_bytes: Some(tight_budget),
        ..opts_j1
    };
    let budget_j4 = Rdna2PackOptions {
        jobs: Some(4),
        ..budget_j1.clone()
    };
    let res_b1 = pack_rdna2_blobs(&blobs, &budget_j1).unwrap();
    let res_b4 = pack_rdna2_blobs(&blobs_rev, &budget_j4).unwrap();
    assert_eq!(res_b1.pack_bytes, res_b4.pack_bytes);
    assert_eq!(res_b1.summary.to_json(), res_b4.summary.to_json());
    assert_eq!(res_b1.summary.to_text(), res_b4.summary.to_text());
    assert!(res_b4.summary.skipped_budget >= 1);
}

#[test]
fn pack_rdna2_manifest_parallel_jobs_4_matches_jobs_1_bit_for_bit() {
    let root = make_temp_dir("playgta6_rdna2_manifest_parallel");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let cs_bytes = build_minimal_compute_rdna2();

    let make_alu_ps = |iters: usize, dst_reg: u8| -> Vec<u8> {
        let mut words = Vec::with_capacity(iters * 2 + 6);
        words.push(enc_vintrp(0, dst_reg, 0, 0, 0));
        words.push(enc_vintrp(0, dst_reg + 1, 0, 1, 0));
        for _ in 0..iters {
            words.push(enc_vop2(0x03, dst_reg, 256 + u16::from(dst_reg), dst_reg + 1));
            words.push(enc_vop2(0x08, dst_reg + 1, 256 + u16::from(dst_reg + 1), dst_reg));
        }
        words.extend_from_slice(&enc_exp(
            0,
            0xF,
            false,
            true,
            true,
            [dst_reg, dst_reg + 1, dst_reg, dst_reg + 1],
        ));
        words.push(enc_sopp(0x01, 0));
        words_to_bytes(&words)
    };

    let med_a = make_alu_ps(5, 1);
    let med_b = make_alu_ps(10, 2);
    let med_c = make_alu_ps(15, 3);
    let oversize = make_alu_ps(90, 4);

    let valid_blobs: Vec<(&str, Vec<u8>)> = vec![
        ("vertex", vs_bytes),
        ("pixel", ps_bytes),
        ("compute", cs_bytes),
        ("pixel", med_a),
        ("pixel", med_b),
        ("pixel", med_c),
        ("pixel", oversize.clone()),
    ];

    let mut stage_entries = Vec::new();
    let mut first_valid_entry = String::new();
    for (idx, (stage, bytes)) in valid_blobs.iter().enumerate() {
        let hash = fnv1a_64(bytes);
        let id = format_shader_hash(hash);
        fs::write(native_dir.join(format!("{id}.bin")), bytes).unwrap();
        let item = format!(
            r#"{{"code_identity": "{id}", "stage": "{stage}", "code_file": "native/{id}.bin"}}"#
        );
        if idx == 0 {
            first_valid_entry = item.clone();
        }
        stage_entries.push(item);
    }
    // Add duplicate manifest entry referencing the same `code_identity`.
    stage_entries.push(first_valid_entry);

    // Add invalid entries: hash mismatch, truncated blob, and missing file.
    let bad_hash_id = "0xdeadbeef00001111";
    fs::write(
        native_dir.join(format!("{bad_hash_id}.bin")),
        build_minimal_compute_rdna2(),
    )
    .unwrap();
    stage_entries.push(format!(
        r#"{{"code_identity": "{bad_hash_id}", "stage": "compute", "code_file": "native/{bad_hash_id}.bin"}}"#
    ));

    let short_bytes = [0xAAu8, 0xBBu8];
    let short_id = format_shader_hash(fnv1a_64(&short_bytes));
    fs::write(native_dir.join(format!("{short_id}.bin")), short_bytes).unwrap();
    stage_entries.push(format!(
        r#"{{"code_identity": "{short_id}", "stage": "pixel", "code_file": "native/{short_id}.bin"}}"#
    ));

    let missing_id = "0xdeadbeef00002222";
    stage_entries.push(format!(
        r#"{{"code_identity": "{missing_id}", "stage": "vertex", "code_file": "native/{missing_id}.bin"}}"#
    ));

    let manifest_path = root.join("manifest.json");
    let manifest_json = format!(
        "{{\n  \"schema\": \"playgta6-pipeline-dump\",\n  \"schema_version\": 1,\n  \"native_stages\": [\n    {}\n  ]\n}}\n",
        stage_entries.join(",\n    ")
    );
    fs::write(&manifest_path, &manifest_json).unwrap();

    let oversize_hash = fnv1a_64(&oversize);
    let baseline = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: true,
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("baseline best-effort manifest pack should succeed");
    let max_non_oversize = baseline
        .entries
        .iter()
        .filter(|e| e.hash != oversize_hash)
        .map(|e| e.wgsl.len())
        .max()
        .unwrap();

    let opts_j1 = Rdna2PackOptions {
        best_effort: true,
        max_wgsl_bytes: Some(max_non_oversize),
        jobs: Some(1),
        ..Rdna2PackOptions::default()
    };
    let opts_j4 = Rdna2PackOptions {
        jobs: Some(4),
        ..opts_j1.clone()
    };

    let res_j1 =
        pack_rdna2_manifest(&manifest_path, &opts_j1).expect("manifest jobs=1 pack should succeed");
    let res_j4 =
        pack_rdna2_manifest(&manifest_path, &opts_j4).expect("manifest jobs=4 pack should succeed");

    assert_eq!(res_j1.pack_bytes, res_j4.pack_bytes);
    assert_eq!(res_j1.summary.to_json(), res_j4.summary.to_json());
    assert_eq!(res_j1.summary.to_text(), res_j4.summary.to_text());
    assert_eq!(res_j1.summary, res_j4.summary);
    assert_eq!(res_j4.summary.translated_ok, 6);
    assert_eq!(res_j4.summary.manifest_duplicates_skipped, 1);
    assert_eq!(res_j4.summary.skipped_oversize, 1);
    assert_eq!(res_j4.summary.failed, 3);
    assert_eq!(res_j4.summary.failures.len(), 3);

    let decoded = read_pack(&res_j4.pack_bytes).expect("WGPK round-trip must succeed");
    assert_eq!(decoded.entries.len(), 6);
    for entry in &decoded.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    // Strict mode must return the exact same deterministic earliest error under jobs=1 and jobs=4.
    let strict_err_j1 = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: false,
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        },
    )
    .expect_err("strict manifest pack must fail on bad entries");
    let strict_err_j4 = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: false,
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect_err("strict manifest pack must fail on bad entries");
    assert_eq!(strict_err_j1, strict_err_j4);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn parse_priority_hashes_accepts_prefixes_case_comments_dedup_and_rejects_invalid_lines() {
    let text = "\u{feff}\
# Live-observed hot boot & menu shaders\r\n\
\r\n\
  0x0011223344556677   # Start Screen VS\n\
FEDCBA9876543210\n\
0X0011223344556677  # duplicate with uppercase prefix -> ignored\n\
00000000000000aa # inline comment\n\
   # indented comment\n\
fedcba9876543210\n";

    let parsed = parse_priority_hashes(text).expect("valid priority hash list should parse");
    assert_eq!(
        parsed,
        vec![
            0x0011_2233_4455_6677,
            0xfedc_ba98_7654_3210,
            0x0000_0000_0000_00aa,
        ]
    );

    // Empty / comments-only input produces an empty priority list.
    assert_eq!(
        parse_priority_hashes("\n  # just a comment\r\n\t\n").unwrap(),
        Vec::<u64>::new()
    );

    // Invalid hex lines must return a clean `InvalidPriorityHashes` error with line number.
    let short_err = parse_priority_hashes("0x0011223344556677\n0x1234\n")
        .expect_err("short hex hash must be rejected");
    match &short_err {
        Rdna2PackError::InvalidPriorityHashes(msg) => {
            assert!(msg.contains("line 2"), "msg: {msg}");
            assert!(msg.contains("0x1234"), "msg: {msg}");
        }
        other => panic!("expected InvalidPriorityHashes, got {other:?}"),
    }

    let too_long_err = parse_priority_hashes("0x00112233445566778\n")
        .expect_err("17-digit hex hash must be rejected");
    assert!(matches!(
        too_long_err,
        Rdna2PackError::InvalidPriorityHashes(_)
    ));

    let non_hex_err = parse_priority_hashes("0x001122334455667g\n")
        .expect_err("non-hex char must be rejected");
    assert!(matches!(
        non_hex_err,
        Rdna2PackError::InvalidPriorityHashes(_)
    ));

    let two_tokens_err = parse_priority_hashes("0x0011223344556677 0x8899aabbccddeeff\n")
        .expect_err("two tokens on one line must be rejected");
    assert!(matches!(
        two_tokens_err,
        Rdna2PackError::InvalidPriorityHashes(_)
    ));

    // File loader round-trip & sanitized error checks.
    let root = make_temp_dir("playgta6_rdna2_priority_hashes_file");
    let file_path = root.join("priority.txt");
    fs::write(&file_path, text).unwrap();
    assert_eq!(load_priority_hashes_file(&file_path).unwrap(), parsed);

    let missing = root.join("does_not_exist.txt");
    let missing_err = load_priority_hashes_file(&missing)
        .expect_err("missing priority file must error")
        .to_string();
    let root_str = root.to_string_lossy().replace('\\', "/");
    assert!(
        !missing_err.contains(&root_str),
        "err leaked host path: {missing_err}"
    );

    let dir_err = load_priority_hashes_file(&root)
        .expect_err("directory path must error")
        .to_string();
    assert!(
        !dir_err.contains(&root_str),
        "err leaked host path: {dir_err}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pack_rdna2_priority_hashes_packs_larger_priority_shader_ahead_of_smaller_non_priority_under_tight_budget() {
    // Build one large high-hash shader (`0xf000...0001`) and three compact lower-hash shaders.
    let mut large_words = vec![
        enc_vintrp(0, 1, 0, 0, 0),
        enc_vintrp(0, 2, 0, 1, 0),
    ];
    // Keep the data-dependent shader larger than all three small fixtures,
    // including when synchronization adds code to the compute fixture.
    for _ in 0..160 {
        large_words.push(enc_vop2(0x03, 1, 256 + 1, 2)); // v_add_f32 v1, v1, v2
        large_words.push(enc_vop2(0x08, 2, 256 + 2, 1)); // v_mul_f32 v2, v2, v1
    }
    large_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 2, 1, 2]));
    large_words.push(enc_sopp(0x01, 0));
    let large_ps_bytes = words_to_bytes(&large_words);

    let small_vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let small_ps_bytes = build_textured_splash_ps_rdna2();
    let small_cs_bytes = build_minimal_compute_rdna2();

    let priority_hash = 0xf000_0000_0000_0001u64;
    let small_a = 0x0000_0000_0000_0010u64;
    let small_b = 0x0000_0000_0000_0020u64;
    let small_c = 0x0000_0000_0000_0030u64;

    let blobs = vec![
        Rdna2BlobInput::new("ps_f000000000000001.rdna2", large_ps_bytes),
        Rdna2BlobInput::new("cs_0000000000000010.rdna2", small_cs_bytes),
        Rdna2BlobInput::new("ps_0000000000000020.rdna2", small_ps_bytes),
        Rdna2BlobInput::new("vs_0000000000000030.rdna2", small_vs_bytes),
    ];

    let full = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).unwrap();
    let cost_of = |hash: u64| -> u64 {
        PACK_ENTRY_BYTES as u64
            + full
                .entries
                .iter()
                .find(|e| e.hash == hash)
                .unwrap()
                .wgsl
                .len() as u64
    };

    let large_cost = cost_of(priority_hash);
    let cost_a = cost_of(small_a);
    let cost_b = cost_of(small_b);
    let cost_c = cost_of(small_c);
    let mut small_costs = [(small_a, cost_a), (small_b, cost_b), (small_c, cost_c)];
    small_costs.sort_by_key(|&(_, c)| c);
    let smallest_non_priority_hash = small_costs[0].0;
    let smallest_non_priority_cost = small_costs[0].1;
    assert!(
        large_cost > cost_a + cost_b + cost_c,
        "large priority shader must exceed sum of all three small shaders: large={large_cost} small={cost_a}+{cost_b}+{cost_c}"
    );

    // Tight budget that fits `large + smallest_non_priority`, OR all 3 small shaders without `large`.
    let tight_budget = PACK_HEADER_BYTES as u64 + large_cost + smallest_non_priority_cost;

    // Without priority hashes under `smallest-first`: packs all 3 small shaders and omits `large`.
    let without_priority = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(tight_budget),
            budget_order: BudgetOrder::SmallestFirst,
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    assert_eq!(without_priority.summary.translated_ok, 3);
    assert_eq!(without_priority.summary.omitted_by_budget, 1);
    assert_eq!(without_priority.summary.priority_hashes_requested, 0);
    assert_eq!(without_priority.summary.priority_hashes_packed, 0);
    assert!(
        without_priority
            .entries
            .iter()
            .all(|e| e.hash != priority_hash),
        "without --priority-hashes, smallest-first should omit the large shader"
    );

    // With priority hashes listing `priority_hash` (plus an absent hash to verify requested vs packed):
    let absent_hash = 0xdead_beef_cafe_babeu64;
    let with_priority_j1 = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(tight_budget),
            budget_order: BudgetOrder::SmallestFirst,
            priority_hashes: vec![priority_hash, absent_hash],
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();

    let mut blobs_rev = blobs.clone();
    blobs_rev.reverse();
    let with_priority_j4 = pack_rdna2_blobs(
        &blobs_rev,
        &Rdna2PackOptions {
            max_pack_bytes: Some(tight_budget),
            budget_order: BudgetOrder::SmallestFirst,
            priority_hashes: vec![priority_hash, absent_hash, priority_hash],
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();

    assert_eq!(with_priority_j1.pack_bytes, with_priority_j4.pack_bytes);
    assert_eq!(with_priority_j1.summary, with_priority_j4.summary);
    assert_eq!(
        with_priority_j1.summary.to_json(),
        with_priority_j4.summary.to_json()
    );
    assert_eq!(with_priority_j1.summary.priority_hashes_requested, 2);
    assert_eq!(with_priority_j1.summary.priority_hashes_packed, 1);
    assert_eq!(with_priority_j1.summary.translated_ok, 2);
    assert_eq!(with_priority_j1.summary.omitted_by_budget, 2);
    assert_eq!(with_priority_j1.pack_bytes.len() as u64, tight_budget);

    // Packed entries must be `{smallest_non_priority_hash, priority_hash}` in canonical ascending hash order.
    let decoded = read_pack(&with_priority_j1.pack_bytes).expect("WGPK decode must succeed");
    let packed_hashes: Vec<u64> = decoded.entries.iter().map(|e| e.hash).collect();
    assert_eq!(
        packed_hashes,
        vec![smallest_non_priority_hash, priority_hash]
    );
    for entry in &decoded.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    let json = with_priority_j1.summary.to_json();
    let text = with_priority_j1.summary.to_text();
    assert!(
        json.contains("\"priority_hashes_requested\": 2"),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"priority_hashes_packed\": 1"),
        "JSON:\n{json}"
    );
    assert!(
        text.contains("priority_hashes_requested: 2"),
        "text:\n{text}"
    );
    assert!(
        text.contains("priority_hashes_packed:    1"),
        "text:\n{text}"
    );
}

#[test]
fn pack_rdna2_priority_hashes_respects_priority_order_and_skips_oversize_priority_cleanly() {
    let make_alu_ps = |iters: usize, dst_reg: u8| -> Vec<u8> {
        let mut words = Vec::with_capacity(iters * 2 + 6);
        words.push(enc_vintrp(0, dst_reg, 0, 0, 0));
        words.push(enc_vintrp(0, dst_reg + 1, 0, 1, 0));
        for _ in 0..iters {
            words.push(enc_vop2(0x03, dst_reg, 256 + u16::from(dst_reg), dst_reg + 1));
            words.push(enc_vop2(0x08, dst_reg + 1, 256 + u16::from(dst_reg + 1), dst_reg));
        }
        words.extend_from_slice(&enc_exp(
            0,
            0xF,
            false,
            true,
            true,
            [dst_reg, dst_reg + 1, dst_reg, dst_reg + 1],
        ));
        words.push(enc_sopp(0x01, 0));
        words_to_bytes(&words)
    };

    // Three same-size priority candidates with distinct hashes, plus one huge priority shader
    // and one compact non-priority shader.
    let p_first = 0xc000_0000_0000_0003u64;
    let p_second = 0x8000_0000_0000_0002u64;
    let p_third = 0x1000_0000_0000_0001u64;
    let p_huge = 0xd000_0000_0000_0004u64;
    let non_prio = 0x0000_0000_0000_0005u64;

    let same_size_a = make_alu_ps(6, 1);
    let same_size_b = make_alu_ps(6, 2);
    let same_size_c = make_alu_ps(6, 3);
    let huge_ps = make_alu_ps(160, 4);
    let tiny_cs = build_minimal_compute_rdna2();

    let blobs = vec![
        Rdna2BlobInput::new("ps_c000000000000003.rdna2", same_size_a),
        Rdna2BlobInput::new("ps_8000000000000002.rdna2", same_size_b),
        Rdna2BlobInput::new("ps_1000000000000001.rdna2", same_size_c),
        Rdna2BlobInput::new("ps_d000000000000004.rdna2", huge_ps),
        Rdna2BlobInput::new("cs_0000000000000005.rdna2", tiny_cs),
    ];

    let full = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).unwrap();
    let cost_of = |hash: u64| -> u64 {
        PACK_ENTRY_BYTES as u64
            + full
                .entries
                .iter()
                .find(|e| e.hash == hash)
                .unwrap()
                .wgsl
                .len() as u64
    };

    // 1) Budget fits only `p_first + p_second` (strictly less than adding `p_third` or `non_prio`?
    // Actually exact fit for `p_first + p_second` leaves 0 bytes remaining).
    let order_budget = PACK_HEADER_BYTES as u64 + cost_of(p_first) + cost_of(p_second);
    let order_res = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(order_budget),
            budget_order: BudgetOrder::HashOrder,
            priority_hashes: vec![p_first, p_second, p_third],
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    let packed_hashes: Vec<u64> = order_res.entries.iter().map(|e| e.hash).collect();
    // Priority order picks `p_first` (0xc000...) and `p_second` (0x8000...), NOT `p_third` (0x1000...)!
    assert_eq!(packed_hashes, vec![p_second, p_first]);
    assert_eq!(order_res.summary.priority_hashes_requested, 3);
    assert_eq!(order_res.summary.priority_hashes_packed, 2);
    assert_eq!(order_res.summary.omitted_by_budget, 3);

    // 2) If the first priority shader (`p_huge`) exceeds the total budget, it must be skipped
    // cleanly WITHOUT blocking the second priority shader (`p_first`) or smaller non-priority (`non_prio`).
    let skip_huge_budget = PACK_HEADER_BYTES as u64 + cost_of(p_first) + cost_of(non_prio);
    assert!(cost_of(p_huge) > skip_huge_budget);
    let skip_res = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(skip_huge_budget),
            budget_order: BudgetOrder::SmallestFirst,
            priority_hashes: vec![p_huge, p_first],
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    let skip_packed: Vec<u64> = skip_res.entries.iter().map(|e| e.hash).collect();
    assert_eq!(skip_packed, vec![non_prio, p_first]);
    assert_eq!(skip_res.summary.priority_hashes_requested, 2);
    assert_eq!(skip_res.summary.priority_hashes_packed, 1);
    assert_eq!(skip_res.summary.omitted_by_budget, 3);

    // 3) Unbounded pack (no `--max-pack-bytes`) still reports priority metrics accurately.
    let unbounded = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            priority_hashes: vec![p_first, p_second, 0x9999_9999_9999_9999],
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    assert_eq!(unbounded.entries.len(), 5);
    assert_eq!(unbounded.summary.priority_hashes_requested, 3);
    assert_eq!(unbounded.summary.priority_hashes_packed, 2);
}

#[test]
fn parses_mesh_filename_hints_and_packs_mesh_blobs_and_manifest_with_salted_key() {
    assert_eq!(
        parse_filename_hint("ms_0123456789abcdef.rdna2"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Mesh,
            hash: Some(0x0123_4567_89ab_cdef),
        }
    );
    assert_eq!(
        parse_filename_hint("0123456789abcdef.ms.bin"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Mesh,
            hash: Some(0x0123_4567_89ab_cdef),
        }
    );
    assert_eq!(
        parse_filename_hint("meshlet.ms.bin"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Mesh,
            hash: None,
        }
    );
    assert_eq!(
        parse_filename_hint("mesh_fedcba9876543210.bin"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Mesh,
            hash: Some(0xfedc_ba98_7654_3210),
        }
    );

    // Synthetic GFX10.3 mesh shader (3 verts, 1 prim, pos0 + param0 + prim).
    let enc_sop1 = |op: u8, sdst: u8, ssrc0: u8| -> u32 {
        (0b1011_1110_1u32 << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    };
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 0xFF)); // s_mov_b32 m0, (1 << 12) | 3
    words.push((1u32 << 12) | 3u32);
    words.push(enc_sopp(0x10, 9)); // s_sendmsg MSG_GS_ALLOC_REQ
    words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
    words.push(enc_vop1(0x01, 2, 242));
    words.push(enc_vop1(0x01, 3, 242));
    words.push(enc_vop1(0x01, 4, 242));
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3]));
    words.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [4, 4, 4, 4]));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    words.push(enc_sopp(0x10, 3)); // s_sendmsg MSG_GS_DONE
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    let ms_bytes = words_to_bytes(&words);
    let raw_hash = fnv1a_64(&ms_bytes);
    let expected_pack_key = raw_hash ^ MESH_COMPUTE_KEY_SALT;

    // 1) Blob packing via `.ms.bin` filename hint
    let blob_res = pack_rdna2_blobs(
        &[Rdna2BlobInput::new(
            format!("{raw_hash:016x}.ms.bin"),
            ms_bytes.clone(),
        )],
        &Rdna2PackOptions::default(),
    )
    .expect("packing .ms.bin blob must succeed");

    assert_eq!(blob_res.entries.len(), 1);
    assert_eq!(blob_res.entries[0].hash, expected_pack_key);
    assert_eq!(blob_res.entries[0].stage, ShaderStage::Compute);
    assert_eq!(blob_res.entries[0].stage.to_u8(), 3);
    let decoded = read_pack(&blob_res.pack_bytes).expect("valid WGPK v1");
    assert_eq!(decoded.entries.len(), 1);
    assert_eq!(decoded.entries[0].hash, expected_pack_key);
    assert_eq!(decoded.entries[0].stage, ShaderStage::Compute);
    assert!(decoded.entries[0].wgsl.contains("@group(3) @binding(0)"));

    let json = blob_res.summary.to_json();
    assert!(
        json.contains(&format!("\"hash_fnv1a64\": \"0x{expected_pack_key:016x}\"")),
        "JSON:\n{json}"
    );
    assert!(json.contains("\"stage\": \"compute\""), "JSON:\n{json}");
    assert!(
        json.contains(
            "\"mesh_output\": {\"max_vertices\": 3, \"max_primitives\": 1, \"vertex_words\": 8}"
        ),
        "JSON:\n{json}"
    );

    // 2) Manifest packing with `"stage": "mesh"` and `"stage": "ms"`
    let root = make_temp_dir("playgta6_mesh_manifest");
    let ms_file = root.join("mesh_stage.bin");
    fs::write(&ms_file, &ms_bytes).unwrap();

    for stage_str in ["mesh", "ms"] {
        let manifest_path = root.join(format!("manifest_{stage_str}.json"));
        let manifest_json = format!(
            "{{\"schema\": \"playgta6-pipeline-dump\", \"schema_version\": 1, \"native_stages\": [{{\"code_identity\": \"0x{raw_hash:016x}\", \"stage\": \"{stage_str}\", \"code_file\": \"mesh_stage.bin\"}}]}}"
        );
        fs::write(&manifest_path, manifest_json).unwrap();

        let res = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
            .expect("manifest mesh packing must succeed");
        assert_eq!(res.entries.len(), 1);
        assert_eq!(res.entries[0].hash, expected_pack_key);
        assert_eq!(res.entries[0].stage, ShaderStage::Compute);
        assert_eq!(
            res.summary.entries[0].mesh_output,
            Some(MeshOutputLayout {
                max_vertices: 3,
                max_primitives: 1,
                vertex_words: 8,
                root_len_phase: false,
            })
        );
    }

    let _ = fs::remove_dir_all(&root);
}

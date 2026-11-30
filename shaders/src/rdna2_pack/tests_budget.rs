use std::fs;

use crate::convert::{fnv1a_64, format_shader_hash};
use crate::pack::{
    PACK_ENTRY_BYTES, PACK_ENTRY_BYTES_V2, PACK_HEADER_BYTES, PACK_VERSION_V1, PACK_VERSION_V2,
    PackVersion, read_pack,
};

use super::super::batch::{validate_wgpk_size, validate_wgpk_v1_size};
use super::super::*;
use super::{
    assert_naga_wgsl_valid, build_fullscreen_triangle_vs_rdna2, build_minimal_compute_rdna2,
    build_textured_splash_ps_rdna2, enc_exp, enc_sopp, enc_vintrp, enc_vop1, enc_vop2,
    make_temp_dir, words_to_bytes,
};

#[test]
fn pack_rdna2_blobs_max_wgsl_bytes_skips_oversize_and_packs_smaller_stages() {
    let cs_bytes = build_minimal_compute_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    // Build a larger synthetic shader with a live dependent float ALU chain before EXP + s_endpgm.
    let mut large_words = vec![
        enc_vintrp(0, 1, 0, 0, 0),
        enc_vintrp(0, 2, 0, 1, 0),
    ];
    for _ in 0..80 {
        large_words.push(enc_vop2(0x03, 1, 256 + 1, 2)); // v_add_f32 v1, v1, v2
        large_words.push(enc_vop2(0x08, 2, 256 + 2, 1)); // v_mul_f32 v2, v2, v1
    }
    large_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 2, 1, 2]));
    large_words.push(enc_sopp(0x01, 0));
    let large_ps_bytes = words_to_bytes(&large_words);

    let blobs = vec![
        Rdna2BlobInput::new("cs_0000000000001001.rdna2", cs_bytes),
        Rdna2BlobInput::new("ps_0000000000001002.rdna2", ps_bytes),
        Rdna2BlobInput::new("ps_0000000000001003.rdna2", large_ps_bytes),
    ];

    // Baseline pack without limits to obtain exact translated WGSL byte lengths.
    let full =
        pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).expect("baseline pack should succeed");
    assert_eq!(full.summary.translated_ok, 3);
    assert_eq!(full.summary.skipped_oversize, 0);
    assert_eq!(full.summary.skipped_budget, 0);

    let len_cs = full
        .entries
        .iter()
        .find(|e| e.hash == 0x1001)
        .unwrap()
        .wgsl
        .len();
    let len_ps = full
        .entries
        .iter()
        .find(|e| e.hash == 0x1002)
        .unwrap()
        .wgsl
        .len();
    let len_large = full
        .entries
        .iter()
        .find(|e| e.hash == 0x1003)
        .unwrap()
        .wgsl
        .len();
    assert!(len_large > len_ps && len_large > len_cs);
    assert_eq!(full.summary.largest_wgsl_bytes, len_large);
    assert_eq!(
        full.summary.total_wgsl_bytes,
        (len_cs + len_ps + len_large) as u64
    );

    let limit = len_cs.max(len_ps);
    assert!(limit < len_large);

    let limited = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_wgsl_bytes: Some(limit),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("max_wgsl_bytes pack should succeed cleanly");

    assert_eq!(limited.summary.total_blobs, 3);
    assert_eq!(limited.summary.translated_ok, 2);
    assert_eq!(limited.summary.skipped_oversize, 1);
    assert_eq!(limited.summary.skipped_budget, 0);
    assert_eq!(limited.summary.skipped_or_failed, 1);
    assert_eq!(limited.summary.failed, 0);
    assert!(limited.summary.failures.is_empty());
    assert_eq!(limited.summary.largest_wgsl_bytes, limit);
    assert_eq!(limited.summary.total_wgsl_bytes, (len_cs + len_ps) as u64);
    assert_eq!(limited.summary.entries.len(), 2);
    assert!(
        limited
            .summary
            .entries
            .iter()
            .all(|e| e.hash_fnv1a64 != 0x1003)
    );

    let decoded = read_pack(&limited.pack_bytes).expect("WGPK pack must decode cleanly");
    assert_eq!(decoded.entries.len(), 2);
    assert!(decoded.entries.iter().any(|e| e.hash == 0x1001));
    assert!(decoded.entries.iter().any(|e| e.hash == 0x1002));
    assert!(decoded.entries.iter().all(|e| e.hash != 0x1003));
    for entry in &decoded.entries {
        assert!(entry.wgsl.len() <= limit);
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    let json = limited.summary.to_json();
    let text = limited.summary.to_text();
    assert!(json.contains("\"skipped_oversize\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"skipped_budget\": 0"), "JSON:\n{json}");
    assert!(
        json.contains(&format!("\"largest_wgsl_bytes\": {limit}")),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(&format!(
            "\"total_wgsl_bytes\": {}",
            (len_cs + len_ps) as u64
        )),
        "JSON:\n{json}"
    );
    assert!(
        !json.contains("0x0000000000001003"),
        "skipped stage must be excluded from JSON entries:\n{json}"
    );
    assert!(text.contains("skipped_oversize:  1"), "text:\n{text}");
    assert!(text.contains("skipped_budget:    0"), "text:\n{text}");
}

#[test]
fn pack_rdna2_blobs_and_manifest_max_pack_bytes_enforces_exact_budget() {
    let cs_bytes = build_minimal_compute_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();

    // Names chosen so sorted order is a (cs), b (ps), c (vs).
    let blobs = vec![
        Rdna2BlobInput::new("a_cs_0000000000002001.rdna2", cs_bytes.clone()),
        Rdna2BlobInput::new("b_ps_0000000000002002.rdna2", ps_bytes.clone()),
        Rdna2BlobInput::new("c_vs_0000000000002003.rdna2", vs_bytes.clone()),
    ];

    let full = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).unwrap();
    let len_a = full
        .entries
        .iter()
        .find(|e| e.hash == 0x2001)
        .unwrap()
        .wgsl
        .len() as u64;
    let len_b = full
        .entries
        .iter()
        .find(|e| e.hash == 0x2002)
        .unwrap()
        .wgsl
        .len() as u64;
    let entry_cost_a = PACK_ENTRY_BYTES as u64 + len_a;
    let entry_cost_b = PACK_ENTRY_BYTES as u64 + len_b;

    // Exact budget for header + a + b: packs 2 stages, skips 3rd.
    let exact_two_budget = PACK_HEADER_BYTES as u64 + entry_cost_a + entry_cost_b;
    let two_opts = Rdna2PackOptions {
        max_pack_bytes: Some(exact_two_budget),
        ..Rdna2PackOptions::default()
    };
    let res_two = pack_rdna2_blobs(&blobs, &two_opts).expect("budgeted pack should succeed");
    assert_eq!(res_two.pack_bytes.len() as u64, exact_two_budget);
    assert_eq!(res_two.summary.translated_ok, 2);
    assert_eq!(res_two.summary.skipped_budget, 1);
    assert_eq!(res_two.summary.skipped_oversize, 0);
    assert_eq!(res_two.summary.skipped_or_failed, 1);
    assert_eq!(res_two.summary.failed, 0);
    assert_eq!(res_two.summary.total_wgsl_bytes, len_a + len_b);
    assert_eq!(
        res_two.summary.largest_wgsl_bytes,
        (len_a.max(len_b)) as usize
    );
    assert_eq!(res_two.summary.entries.len(), 2);
    let decoded_two = read_pack(&res_two.pack_bytes).unwrap();
    assert_eq!(decoded_two.entries.len(), 2);
    assert!(decoded_two.entries.iter().all(|e| e.hash != 0x2003));

    // Determinism check: reversed input slice produces byte-identical pack & summary.
    let mut blobs_rev = blobs.clone();
    blobs_rev.reverse();
    let res_two_rev = pack_rdna2_blobs(&blobs_rev, &two_opts).unwrap();
    assert_eq!(res_two.pack_bytes, res_two_rev.pack_bytes);
    assert_eq!(res_two.summary, res_two_rev.summary);

    // One byte shy of fitting stage b -> only stage a fits, 2 skipped_budget.
    let tight_budget = exact_two_budget - 1;
    let res_one = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(tight_budget),
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    assert!(res_one.pack_bytes.len() as u64 <= tight_budget);
    assert_eq!(
        res_one.pack_bytes.len() as u64,
        PACK_HEADER_BYTES as u64 + entry_cost_a
    );
    assert_eq!(res_one.summary.translated_ok, 1);
    assert_eq!(res_one.summary.skipped_budget, 2);
    assert_eq!(res_one.summary.entries.len(), 1);
    assert_eq!(res_one.summary.total_wgsl_bytes, len_a);
    assert_eq!(res_one.summary.largest_wgsl_bytes, len_a as usize);

    // Budget larger than u32::MAX clamps safely to u32::MAX and packs all small shaders.
    let clamped = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(u64::MAX),
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    assert_eq!(clamped.summary.translated_ok, 3);
    assert_eq!(clamped.summary.skipped_budget, 0);

    // Also verify strict --manifest mode respects max_pack_bytes without erroring.
    let root = make_temp_dir("playgta6_rdna2_manifest_budget");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();
    let cs_hash = fnv1a_64(&cs_bytes);
    let ps_hash = fnv1a_64(&ps_bytes);
    let vs_hash = fnv1a_64(&vs_bytes);
    let cs_id = format_shader_hash(cs_hash);
    let ps_id = format_shader_hash(ps_hash);
    let vs_id = format_shader_hash(vs_hash);
    fs::write(native_dir.join(format!("{cs_id}.bin")), &cs_bytes).unwrap();
    fs::write(native_dir.join(format!("{ps_id}.bin")), &ps_bytes).unwrap();
    fs::write(native_dir.join(format!("{vs_id}.bin")), &vs_bytes).unwrap();

    let manifest_path = root.join("manifest.json");
    fs::write(
        &manifest_path,
        format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{cs_id}", "stage": "compute", "code_file": "native/{cs_id}.bin"}},
    {{"code_identity": "{ps_id}", "stage": "pixel", "code_file": "native/{ps_id}.bin"}},
    {{"code_identity": "{vs_id}", "stage": "vertex", "code_file": "native/{vs_id}.bin"}}
  ]
}}"#
        ),
    )
    .unwrap();

    let full_manifest = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default()).unwrap();
    assert_eq!(full_manifest.entries.len(), 3);
    let first_entry_len = full_manifest.entries[0].wgsl.len() as u64;
    let first_budget = PACK_HEADER_BYTES as u64 + PACK_ENTRY_BYTES as u64 + first_entry_len;

    let budgeted_manifest = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: false,
            max_pack_bytes: Some(first_budget),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("strict manifest mode with max_pack_bytes should succeed");
    assert_eq!(budgeted_manifest.pack_bytes.len() as u64, first_budget);
    assert_eq!(budgeted_manifest.summary.translated_ok, 1);
    assert_eq!(budgeted_manifest.summary.skipped_budget, 2);
    assert_eq!(budgeted_manifest.summary.failed, 0);
    assert_eq!(budgeted_manifest.summary.entries.len(), 1);
    assert_eq!(
        budgeted_manifest.entries[0].hash,
        full_manifest.entries[0].hash
    );
    let decoded_manifest = read_pack(&budgeted_manifest.pack_bytes).unwrap();
    assert_eq!(decoded_manifest.entries.len(), 1);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn validate_wgpk_v1_size_returns_actionable_overflow_error_above_u32_max() {
    let max_single_payload =
        u64::from(u32::MAX) - PACK_HEADER_BYTES as u64 - PACK_ENTRY_BYTES as u64;
    assert_eq!(
        validate_wgpk_v1_size(1, max_single_payload, 1024).unwrap(),
        u64::from(u32::MAX)
    );

    let err = validate_wgpk_v1_size(1, max_single_payload + 1, 2_097_152)
        .expect_err("total size exceeding u32::MAX must fail");
    let msg = err.to_string();
    assert!(msg.contains("--pack-version 2"), "err: {msg}");
    assert!(msg.contains("--max-wgsl-bytes"), "err: {msg}");
    assert!(msg.contains("--max-pack-bytes"), "err: {msg}");
    assert!(
        msg.contains(&format!("total_wgsl_bytes={}", max_single_payload + 1)),
        "err: {msg}"
    );
    assert!(msg.contains("largest_wgsl_bytes=2097152"), "err: {msg}");

    // Auto & V2 seamlessly accept >4 GiB projected totals using 24-byte v2 TOC entries,
    // while forced V1 rejects them cleanly.
    assert!(validate_wgpk_size(PackVersion::V1, 1, max_single_payload + 1, 2_097_152).is_err());
    let auto_v2_total =
        validate_wgpk_size(PackVersion::Auto, 1, max_single_payload + 1, 2_097_152)
            .expect("Auto upgrades >4 GiB pack to WGPK v2");
    assert_eq!(
        auto_v2_total,
        PACK_HEADER_BYTES as u64 + PACK_ENTRY_BYTES_V2 as u64 + max_single_payload + 1
    );
    let explicit_v2_total =
        validate_wgpk_size(PackVersion::V2, 1, max_single_payload + 1, 2_097_152)
            .expect("V2 accepts >4 GiB pack");
    assert_eq!(explicit_v2_total, auto_v2_total);
}

#[test]
fn pack_rdna2_blobs_explicit_wgpk_v2_round_trip_and_budget() {
    let cs_bytes = build_minimal_compute_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();

    let blobs = vec![
        Rdna2BlobInput::new("a_cs_0000000000009001.rdna2", cs_bytes),
        Rdna2BlobInput::new("b_ps_0000000000009002.rdna2", ps_bytes),
        Rdna2BlobInput::new("c_vs_0000000000009003.rdna2", vs_bytes),
    ];

    let v1_res = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).unwrap();
    assert_eq!(v1_res.summary.pack_version, PACK_VERSION_V1);
    assert!(v1_res.summary.to_json().contains("\"format\": \"wgpk_v1\""));
    assert!(v1_res.summary.to_text().starts_with("WGPK v1 "));

    let v2_opts = Rdna2PackOptions {
        pack_version: PackVersion::V2,
        ..Rdna2PackOptions::default()
    };
    let v2_res = pack_rdna2_blobs(&blobs, &v2_opts).expect("v2 rdna2 pack should succeed");
    assert_eq!(v2_res.summary.pack_version, PACK_VERSION_V2);
    assert_eq!(v2_res.pack_bytes.len() - v1_res.pack_bytes.len(), 4 * 3);
    assert!(v2_res.summary.to_json().contains("\"format\": \"wgpk_v2\""));
    assert!(v2_res.summary.to_text().starts_with("WGPK v2 "));

    let decoded_v2 = read_pack(&v2_res.pack_bytes).expect("v2 pack must decode");
    assert_eq!(decoded_v2.version, PACK_VERSION_V2);
    assert_eq!(decoded_v2.entries.len(), 3);
    let decoded_v1 = read_pack(&v1_res.pack_bytes).unwrap();
    for (e1, e2) in decoded_v1.entries.iter().zip(decoded_v2.entries.iter()) {
        assert_eq!(e1.hash, e2.hash);
        assert_eq!(e1.stage, e2.stage);
        assert_eq!(e1.wgsl, e2.wgsl);
        assert_eq!(e2.offset, e1.offset + 12); // 3 entries * +4 bytes in TOC
    }

    // Exact v2 budget uses 24-byte TOC records per entry.
    let len_a = v2_res.entries[0].wgsl.len() as u64;
    let one_v2_budget = PACK_HEADER_BYTES as u64 + PACK_ENTRY_BYTES_V2 as u64 + len_a;
    let budgeted_v2 = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            pack_version: PackVersion::V2,
            max_pack_bytes: Some(one_v2_budget),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("v2 budgeted pack should succeed");
    assert_eq!(budgeted_v2.summary.pack_version, PACK_VERSION_V2);
    assert_eq!(budgeted_v2.summary.translated_ok, 1);
    assert_eq!(budgeted_v2.summary.skipped_budget, 2);
    assert_eq!(budgeted_v2.pack_bytes.len() as u64, one_v2_budget);
}

#[test]
fn budget_order_parse_and_display_round_trip() {
    assert_eq!(BudgetOrder::default(), BudgetOrder::HashOrder);
    for (order, expected) in [
        (BudgetOrder::HashOrder, "hash-order"),
        (BudgetOrder::SmallestFirst, "smallest-first"),
        (BudgetOrder::ManifestOrder, "manifest-order"),
    ] {
        assert_eq!(order.as_str(), expected);
        assert_eq!(order.to_string(), expected);
        assert_eq!(BudgetOrder::parse_str(expected).unwrap(), order);
        assert_eq!(
            BudgetOrder::parse_str(&expected.to_ascii_uppercase()).unwrap(),
            order
        );
    }

    let err = BudgetOrder::parse_str("largest-first").unwrap_err();
    assert!(err.contains("--budget-order"), "err: {err}");
    assert!(err.contains("smallest-first"), "err: {err}");
    assert!(err.contains("manifest-order"), "err: {err}");
    assert!(err.contains("hash-order"), "err: {err}");
}

#[test]
fn pack_rdna2_budget_order_smallest_first_keeps_high_hash_small_shaders_over_low_hash_huge_shader() {
    // Build one low-hash huge shader (`0x0000...0001`) and three compact high-hash shaders
    // (`0x9000...`, `0xa000...`, `0xf000...`).
    let mut huge_words = vec![
        enc_vintrp(0, 1, 0, 0, 0),
        enc_vintrp(0, 2, 0, 1, 0),
    ];
    for _ in 0..160 {
        huge_words.push(enc_vop2(0x03, 1, 256 + 1, 2)); // v_add_f32 v1, v1, v2
        huge_words.push(enc_vop2(0x08, 2, 256 + 2, 1)); // v_mul_f32 v2, v2, v1
    }
    huge_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 2, 1, 2]));
    huge_words.push(enc_sopp(0x01, 0));
    let huge_ps_bytes = words_to_bytes(&huge_words);

    let small_vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let small_ps_bytes = build_textured_splash_ps_rdna2();
    let small_cs_bytes = build_minimal_compute_rdna2();

    let blobs = vec![
        Rdna2BlobInput::new("ps_0000000000000001.rdna2", huge_ps_bytes),
        Rdna2BlobInput::new("vs_9000000000000001.rdna2", small_vs_bytes),
        Rdna2BlobInput::new("ps_a000000000000002.rdna2", small_ps_bytes),
        Rdna2BlobInput::new("cs_f000000000000003.rdna2", small_cs_bytes),
    ];

    // Baseline unbounded pack to measure exact entry costs.
    let full = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).unwrap();
    assert_eq!(full.entries.len(), 4);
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
    let huge_cost = cost_of(0x0000_0000_0000_0001);
    let small_vs_cost = cost_of(0x9000_0000_0000_0001);
    let small_ps_cost = cost_of(0xa000_0000_0000_0002);
    let small_cs_cost = cost_of(0xf000_0000_0000_0003);
    let all_smalls_cost = small_vs_cost + small_ps_cost + small_cs_cost;
    assert!(
        huge_cost > all_smalls_cost,
        "huge shader ({huge_cost}) must exceed sum of 3 compact shaders ({all_smalls_cost})"
    );

    // Tight budget that fits all 3 high-hash compact shaders (but NOT the low-hash huge shader).
    let tight_budget = PACK_HEADER_BYTES as u64 + all_smalls_cost;

    let hash_res = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(tight_budget),
            budget_order: BudgetOrder::HashOrder,
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hash-order pack should succeed");

    let smallest_res_j1 = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(tight_budget),
            budget_order: BudgetOrder::SmallestFirst,
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("smallest-first pack (jobs=1) should succeed");

    let mut blobs_rev = blobs.clone();
    blobs_rev.reverse();
    let smallest_res_j4 = pack_rdna2_blobs(
        &blobs_rev,
        &Rdna2PackOptions {
            max_pack_bytes: Some(tight_budget),
            budget_order: BudgetOrder::SmallestFirst,
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("smallest-first pack (jobs=4, reversed) should succeed");

    // `hash-order` stalls on the low-hash huge shader (0 packed), while `smallest-first`
    // packs all 3 high-hash small shaders!
    assert_eq!(hash_res.summary.translated_ok, 0);
    assert_eq!(hash_res.summary.skipped_budget, 4);
    assert_eq!(hash_res.summary.omitted_by_budget, 4);
    assert_eq!(hash_res.summary.budget_order, BudgetOrder::HashOrder);

    assert!(smallest_res_j1.summary.translated_ok > hash_res.summary.translated_ok);
    assert_eq!(smallest_res_j1.summary.translated_ok, 3);
    assert_eq!(smallest_res_j1.summary.skipped_budget, 1);
    assert_eq!(smallest_res_j1.summary.omitted_by_budget, 1);
    assert_eq!(
        smallest_res_j1.summary.budget_order,
        BudgetOrder::SmallestFirst
    );
    assert_eq!(smallest_res_j1.pack_bytes.len() as u64, tight_budget);

    // Bit-for-bit determinism across jobs=1 vs jobs=4 and reversed input order.
    assert_eq!(smallest_res_j1.pack_bytes, smallest_res_j4.pack_bytes);
    assert_eq!(smallest_res_j1.summary, smallest_res_j4.summary);
    assert_eq!(
        smallest_res_j1.summary.to_json(),
        smallest_res_j4.summary.to_json()
    );

    // Verify WGPK entries are canonically sorted by ascending hash and pass Naga validation.
    let decoded = read_pack(&smallest_res_j1.pack_bytes).expect("WGPK decode must succeed");
    let packed_hashes: Vec<u64> = decoded.entries.iter().map(|e| e.hash).collect();
    assert_eq!(
        packed_hashes,
        vec![
            0x9000_0000_0000_0001,
            0xa000_0000_0000_0002,
            0xf000_0000_0000_0003,
        ]
    );
    for entry in &decoded.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    // Verify sanitized JSON and text fields.
    let json = smallest_res_j1.summary.to_json();
    let text = smallest_res_j1.summary.to_text();
    assert!(
        json.contains("\"budget_order\": \"smallest-first\""),
        "JSON:\n{json}"
    );
    assert!(json.contains("\"omitted_by_budget\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"skipped_budget\": 1"), "JSON:\n{json}");
    assert!(
        text.contains("budget_order:      smallest-first"),
        "text:\n{text}"
    );
    assert!(text.contains("omitted_by_budget: 1"), "text:\n{text}");

    // Also test a budget where `hash-order` packs the 1 huge shader (plus 0 smalls), while
    // `smallest-first` still packs all 3 high-hash small shaders (3 > 1).
    let medium_budget = PACK_HEADER_BYTES as u64 + huge_cost;
    let hash_med = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(medium_budget),
            budget_order: BudgetOrder::HashOrder,
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    let small_med = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(medium_budget),
            budget_order: BudgetOrder::SmallestFirst,
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    assert_eq!(hash_med.summary.translated_ok, 1);
    assert_eq!(hash_med.entries[0].hash, 0x0000_0000_0000_0001);
    assert_eq!(hash_med.summary.omitted_by_budget, 3);
    assert_eq!(small_med.summary.translated_ok, 3);
    assert_eq!(small_med.summary.omitted_by_budget, 1);
    assert!(
        small_med
            .entries
            .iter()
            .all(|e| e.hash >= 0x9000_0000_0000_0001)
    );
}

#[test]
fn pack_rdna2_budget_order_manifest_order_prioritizes_early_stages_regardless_of_hash() {
    let root = make_temp_dir("playgta6_rdna2_budget_manifest_order");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    let make_alu_ps = |iters: usize, dst_reg: u8| -> Vec<u8> {
        let mut words = Vec::with_capacity(iters * 2 + 4);
        for _ in 0..iters {
            words.push(enc_vop1(0x01, dst_reg, 242));
            words.push(enc_vop2(0x18, dst_reg + 1, 128 + 1, dst_reg));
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

    // Four distinct compact shaders sorted by DESCENDING FNV-1a hash when written to
    // `manifest.json` so early manifest stages strictly have higher hashes than late stages!
    let mut stages: Vec<(u64, &str, Vec<u8>)> = vec![
        ("vertex", build_fullscreen_triangle_vs_rdna2()),
        ("pixel", build_textured_splash_ps_rdna2()),
        ("compute", build_minimal_compute_rdna2()),
        ("pixel", make_alu_ps(3, 1)),
    ]
    .into_iter()
    .map(|(st, bytes)| (fnv1a_64(&bytes), st, bytes))
    .collect();
    stages.sort_by(|a, b| b.0.cmp(&a.0)); // descending hash order in manifest.json

    let mut manifest_items = Vec::new();
    for (hash, stage, bytes) in &stages {
        let id = format_shader_hash(*hash);
        fs::write(native_dir.join(format!("{id}.bin")), bytes).unwrap();
        manifest_items.push(format!(
            r#"{{"code_identity": "{id}", "stage": "{stage}", "code_file": "native/{id}.bin"}}"#
        ));
    }

    let manifest_path = root.join("manifest.json");
    fs::write(
        &manifest_path,
        format!(
            "{{\n  \"schema\": \"playgta6-pipeline-dump\",\n  \"schema_version\": 1,\n  \"native_stages\": [\n    {}\n  ]\n}}\n",
            manifest_items.join(",\n    ")
        ),
    )
    .unwrap();

    let full = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default()).unwrap();
    assert_eq!(full.entries.len(), 4);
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

    let early_0 = stages[0].0; // highest hash, first in manifest
    let early_1 = stages[1].0; // second-highest hash, second in manifest
    let late_2 = stages[2].0;
    let late_3 = stages[3].0; // lowest hash, last in manifest
    assert!(early_0 > early_1 && early_1 > late_2 && late_2 > late_3);

    // Budget that fits exactly the first two manifest stages (early_0 + early_1).
    let two_early_budget = PACK_HEADER_BYTES as u64 + cost_of(early_0) + cost_of(early_1);

    let manifest_j1 = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            max_pack_bytes: Some(two_early_budget),
            budget_order: BudgetOrder::ManifestOrder,
            jobs: Some(1),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("manifest-order pack (jobs=1) should succeed");

    let manifest_j4 = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            max_pack_bytes: Some(two_early_budget),
            budget_order: BudgetOrder::ManifestOrder,
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("manifest-order pack (jobs=4) should succeed");

    assert_eq!(manifest_j1.pack_bytes, manifest_j4.pack_bytes);
    assert_eq!(manifest_j1.summary, manifest_j4.summary);
    assert_eq!(manifest_j1.summary.translated_ok, 2);
    assert_eq!(manifest_j1.summary.skipped_budget, 2);
    assert_eq!(manifest_j1.summary.omitted_by_budget, 2);
    assert_eq!(
        manifest_j1.summary.budget_order,
        BudgetOrder::ManifestOrder
    );
    assert_eq!(manifest_j1.pack_bytes.len() as u64, two_early_budget);

    // Packed entries must be `{early_1, early_0}` in canonical ascending hash order inside WGPK!
    let decoded = read_pack(&manifest_j1.pack_bytes).expect("WGPK decode must succeed");
    let packed_hashes: Vec<u64> = decoded.entries.iter().map(|e| e.hash).collect();
    assert_eq!(packed_hashes, vec![early_1, early_0]);
    for entry in &decoded.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    let json = manifest_j1.summary.to_json();
    assert!(
        json.contains("\"budget_order\": \"manifest-order\""),
        "JSON:\n{json}"
    );
    assert!(json.contains("\"omitted_by_budget\": 2"), "JSON:\n{json}");
    assert!(json.contains("\"skipped_budget\": 2"), "JSON:\n{json}");

    // Under default `hash-order` with the exact same manifest and budget, lowest hash `late_3`
    // is selected instead of `early_0`!
    let hash_res = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            max_pack_bytes: Some(two_early_budget),
            budget_order: BudgetOrder::HashOrder,
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    assert!(
        hash_res.entries.iter().any(|e| e.hash == late_3),
        "hash-order should select lowest-hash late manifest stage"
    );
    assert!(
        hash_res.entries.iter().all(|e| e.hash != early_0),
        "hash-order should omit highest-hash early manifest stage under tight budget"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pack_rdna2_budget_order_hash_order_matches_default_behavior() {
    let cs_bytes = build_minimal_compute_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();

    let blobs = vec![
        Rdna2BlobInput::new("z_vs_0000000000000030.rdna2", vs_bytes),
        Rdna2BlobInput::new("a_cs_0000000000000010.rdna2", cs_bytes),
        Rdna2BlobInput::new("m_ps_0000000000000020.rdna2", ps_bytes),
    ];

    let full = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).unwrap();
    let budget =
        PACK_HEADER_BYTES as u64 + PACK_ENTRY_BYTES as u64 + full.entries[0].wgsl.len() as u64;

    let default_res = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(budget),
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();
    let explicit_hash_res = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            max_pack_bytes: Some(budget),
            budget_order: BudgetOrder::HashOrder,
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();

    assert_eq!(default_res.pack_bytes, explicit_hash_res.pack_bytes);
    assert_eq!(default_res.entries, explicit_hash_res.entries);
    assert_eq!(default_res.summary, explicit_hash_res.summary);
    assert_eq!(
        default_res.summary.to_json(),
        explicit_hash_res.summary.to_json()
    );
    assert_eq!(
        default_res.summary.to_text(),
        explicit_hash_res.summary.to_text()
    );
    assert_eq!(default_res.summary.budget_order, BudgetOrder::HashOrder);
    assert_eq!(default_res.summary.translated_ok, 1);
    assert_eq!(default_res.entries[0].hash, 0x10);
    assert_eq!(default_res.summary.skipped_budget, 2);
    assert_eq!(default_res.summary.omitted_by_budget, 2);
    assert!(
        default_res
            .summary
            .to_json()
            .contains("\"budget_order\": \"hash-order\"")
    );
    assert!(
        default_res
            .summary
            .to_json()
            .contains("\"omitted_by_budget\": 2")
    );
    assert_eq!(default_res.summary.priority_hashes_requested, 0);
    assert_eq!(default_res.summary.priority_hashes_packed, 0);
    assert!(
        default_res
            .summary
            .to_json()
            .contains("\"priority_hashes_requested\": 0")
    );
    assert!(
        default_res
            .summary
            .to_json()
            .contains("\"priority_hashes_packed\": 0")
    );
}

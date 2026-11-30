use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_playgta6-manifest")
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!(
        "playgta6_tools_cli_{label}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn synthetic_rpf9_classic(entry_count: u32, names_size: u32) -> Vec<u8> {
    let min_size = 24 + (entry_count as usize) * 16 + (names_size as usize);
    let mut buf = vec![0u8; min_size.max(64)];
    buf[0..4].copy_from_slice(b"9FPR");
    buf[4..8].copy_from_slice(&entry_count.to_le_bytes());
    buf[8..12].copy_from_slice(&names_size.to_le_bytes());
    buf[12..16].copy_from_slice(&0x4E45_504Fu32.to_le_bytes()); // OPEN
    buf[16..20].copy_from_slice(&0u32.to_le_bytes());
    buf[20..24].copy_from_slice(&0x0000_0001u32.to_le_bytes());
    buf
}

fn synthetic_pe64() -> Vec<u8> {
    let mut buf = vec![0u8; 0x120];
    buf[0..2].copy_from_slice(b"MZ");
    buf[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    buf[0x80..0x84].copy_from_slice(b"PE\0\0");
    buf[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
    buf[0x94..0x96].copy_from_slice(&0x00F0u16.to_le_bytes());
    buf[0x98..0x9A].copy_from_slice(&0x020Bu16.to_le_bytes());
    buf
}

fn synthetic_xvd(drive_size: u64) -> Vec<u8> {
    let mut buf = vec![0u8; 0xC00];
    let base = 0x200;
    buf[base..base + 8].copy_from_slice(b"msft-xvd");
    buf[base + 0x08..base + 0x0C].copy_from_slice(&0x0000_0003u32.to_le_bytes()); // ReadOnly | EncryptionDisabled
    buf[base + 0x0C..base + 0x10].copy_from_slice(&3u32.to_le_bytes());
    buf[base + 0x18..base + 0x20].copy_from_slice(&drive_size.to_le_bytes());
    buf[base + 0x80..base + 0x84].copy_from_slice(&0u32.to_le_bytes()); // Fixed
    buf[base + 0x84..base + 0x88].copy_from_slice(&1u32.to_le_bytes()); // Title
    buf[base + 0x98..base + 0x9C].copy_from_slice(&4096u32.to_le_bytes());
    buf
}

fn synthetic_awc_le() -> Vec<u8> {
    let mut out = Vec::new();
    // Header: magic="ADAT", version=1, flags=0, stream_count=1, data_offset=36
    out.extend_from_slice(b"ADAT");
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&36u32.to_le_bytes());
    // Stream ID table: id=0x42, chunks=2
    out.extend_from_slice(&(0x42u32 | (2u32 << 29)).to_le_bytes());
    // Format chunk at offset 36, size 20; Data chunk at offset 56, size 32
    let d_fmt: u64 = 0xFAu64 | (20u64 << 8) | (36u64 << 36);
    let d_data: u64 = 0x55u64 | (32u64 << 8) | (56u64 << 36);
    out.extend_from_slice(&d_fmt.to_le_bytes());
    out.extend_from_slice(&d_data.to_le_bytes());
    assert_eq!(out.len(), 36);
    // Format chunk (20 bytes): 48000 samples, loop=-1, rate=24000, codec=0 (PCM16-LE)
    out.extend_from_slice(&48_000u32.to_le_bytes());
    out.extend_from_slice(&(-1i32 as u32).to_le_bytes());
    out.extend_from_slice(&24_000u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(0);
    out.push(0);
    // Data chunk (32 bytes)
    out.extend_from_slice(&[0xEE; 32]);
    out
}

fn run_cli(args: &[&str]) -> std::process::Output {
    Command::new(bin_path()).args(args).output().unwrap()
}

fn path_str(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn cli_manifest_and_bootset_are_deterministic_and_byte_exact() {
    let dir = unique_temp_dir("manifest_bootset");
    let game = dir.join("game");
    let sub = game.join("x64").join("levels");
    fs::create_dir_all(&sub).unwrap();

    fs::write(game.join("GTA6.exe"), synthetic_pe64()).unwrap();
    fs::write(game.join("MicrosoftGame.Config"), b"<Game/>").unwrap();
    fs::write(sub.join("world.rpf"), synthetic_rpf9_classic(2, 16)).unwrap();
    fs::write(sub.join("partial.rpf.!qB"), b"incomplete").unwrap();
    fs::write(sub.join("zero.rpf"), vec![0u8; 128]).unwrap();

    let m1 = dir.join("out/manifest1.json");
    let m2 = dir.join("out/manifest2.json");
    let out1 = run_cli(&[
        "manifest",
        "--game",
        path_str(&game),
        "--out",
        path_str(&m1),
        "--skip-incomplete",
    ]);
    assert!(out1.status.success(), "stderr: {}", String::from_utf8_lossy(&out1.stderr));
    let out2 = run_cli(&[
        "manifest",
        "--game",
        path_str(&game),
        "--out",
        path_str(&m2),
        "--skip-incomplete",
    ]);
    assert!(out2.status.success());

    let j1 = fs::read_to_string(&m1).unwrap();
    let j2 = fs::read_to_string(&m2).unwrap();
    assert_eq!(j1, j2);
    let expected_manifest = format!(
        "{{\n  \"abi_version\": 1,\n  \"file_count\": 3,\n  \"total_bytes\": {},\n  \"files\": [\n    {{\"path\": \"GTA6.exe\", \"size\": 288}},\n    {{\"path\": \"MicrosoftGame.Config\", \"size\": 7}},\n    {{\"path\": \"x64/levels/world.rpf\", \"size\": 72}}\n  ]\n}}\n",
        288 + 7 + 72
    );
    assert_eq!(j1, expected_manifest);

    let b1 = dir.join("out/bootset1.json");
    let boot_out = run_cli(&[
        "bootset",
        "--game",
        path_str(&game),
        "--out",
        path_str(&b1),
        "--head-bytes",
        "32",
        "--skip-incomplete",
    ]);
    assert!(boot_out.status.success());
    let boot_json = fs::read_to_string(&b1).unwrap();
    let expected_bootset = "[\n  {\"path\": \"MicrosoftGame.Config\", \"offset\": 0, \"length\": 7},\n  {\"path\": \"x64/levels/world.rpf\", \"offset\": 0, \"length\": 32}\n]\n";
    assert_eq!(boot_json, expected_bootset);

    // Non-directory target must fail cleanly.
    let bad = run_cli(&[
        "manifest",
        "--game",
        path_str(&game.join("GTA6.exe")),
        "--out",
        path_str(&dir.join("out/bad.json")),
    ]);
    assert!(!bad.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_scan_inspect_rpf_xvd_and_awc_end_to_end() {
    let dir = unique_temp_dir("subcommands");
    let game = dir.join("secret_host_folder").join("game");
    let audio = game.join("audio");
    fs::create_dir_all(&audio).unwrap();

    let rpf_path = game.join("common.rpf");
    let xvd_path = game.join("package.xvc");
    let awc_path = audio.join("sfx.awc");
    fs::write(&rpf_path, synthetic_rpf9_classic(1, 8)).unwrap();
    fs::write(&xvd_path, synthetic_xvd(0xC00)).unwrap();
    fs::write(&awc_path, synthetic_awc_le()).unwrap();

    // 1. scan --json is deterministic and never leaks host path segments
    let s1 = run_cli(&["scan", "--dir", path_str(&game), "--json"]);
    let s2 = run_cli(&["scan", "--dir", path_str(&game), "--json"]);
    assert!(s1.status.success());
    assert_eq!(s1.stdout, s2.stdout);
    let scan_json = String::from_utf8(s1.stdout).unwrap();
    assert!(!scan_json.contains("secret_host_folder"));
    assert!(scan_json.contains("\"completed_files\": 3"));

    // 2. inspect-rpf succeeds on RPF9 and fails on invalid magic
    let rpf_ok = run_cli(&["inspect-rpf", path_str(&rpf_path)]);
    assert!(rpf_ok.status.success());
    let rpf_text = String::from_utf8(rpf_ok.stdout).unwrap();
    assert!(rpf_text.contains("RPF9 Archive Header"));
    assert!(rpf_text.contains("0x4E45504F (open)"));

    let bad_rpf = game.join("bad.rpf");
    fs::write(&bad_rpf, b"RPF8\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
    let rpf_err = run_cli(&["inspect-rpf", path_str(&bad_rpf)]);
    assert!(!rpf_err.status.success());

    // 3. xvd --json succeeds and never leaks host directory
    let xvd_ok = run_cli(&["xvd", path_str(&xvd_path), "--json"]);
    assert!(xvd_ok.status.success());
    let xvd_json = String::from_utf8(xvd_ok.stdout).unwrap();
    assert!(!xvd_json.contains("secret_host_folder"));
    assert!(xvd_json.contains("\"file_name\": \"package.xvc\""));
    assert!(xvd_json.contains("\"size_status\": \"complete\""));

    // 4. awc single-file and directory mode --json are deterministic
    let awc_single = run_cli(&["awc", path_str(&awc_path), "--json"]);
    assert!(awc_single.status.success());
    let awc_single_json = String::from_utf8(awc_single.stdout).unwrap();
    assert!(awc_single_json.contains("\"file_name\": \"sfx.awc\""));
    assert!(awc_single_json.contains("\"duration_ms\": 2000"));
    assert!(!awc_single_json.contains("secret_host_folder"));

    let awc_dir1 = run_cli(&["awc", "--dir", path_str(&game), "--json"]);
    let awc_dir2 = run_cli(&["awc", "--dir", path_str(&game), "--json"]);
    assert!(awc_dir1.status.success());
    assert_eq!(awc_dir1.stdout, awc_dir2.stdout);
    let awc_dir_json = String::from_utf8(awc_dir1.stdout).unwrap();
    assert!(awc_dir_json.contains("\"file_count\": 1"));
    assert!(awc_dir_json.contains("\"file_name\": \"audio/sfx.awc\""));

    let _ = fs::remove_dir_all(&dir);
}

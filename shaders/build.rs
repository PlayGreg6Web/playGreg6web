//! Translator fingerprint for the per-shader disk cache (`pack-rdna2 --shader-cache`, ROADMAP B1).
//!
//! Hashes every file under `src/`, this crate's `Cargo.toml` and the workspace `Cargo.lock` (the naga
//! version) into `PG6_TRANSLATOR_FINGERPRINT`. Any translator source change gives a new fingerprint, so
//! every cached translation from an older translator is ignored. Line endings are normalized so a CRLF
//! and an LF checkout of the same commit share one cache.

use std::fs;
use std::path::{Path, PathBuf};

const FNV128_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

fn fnv(mut h: u128, bytes: &[u8]) -> u128 {
    for &b in bytes {
        h ^= u128::from(b);
        h = h.wrapping_mul(FNV128_PRIME);
    }
    h
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    collect(&root.join("src"), &mut files);
    files.push(root.join("Cargo.toml"));
    files.push(root.join("..").join("Cargo.lock"));
    let mut rel: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|p| {
            let name = p.strip_prefix(&root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
            (name, p)
        })
        .collect();
    rel.sort();

    let mut h = FNV128_OFFSET;
    for (name, path) in &rel {
        let Ok(bytes) = fs::read(path) else { continue };
        let text: Vec<u8> = bytes.iter().copied().filter(|&b| b != b'\r').collect();
        h = fnv(h, name.as_bytes());
        h = fnv(h, &(text.len() as u64).to_le_bytes());
        h = fnv(h, &text);
    }
    println!("cargo:rustc-env=PG6_TRANSLATOR_FINGERPRINT={h:032x}");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=../Cargo.lock");
    println!("cargo:rerun-if-changed=build.rs");
}

"""Write original synthetic RDNA2/FSSM input for check_param15_interstage.cjs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct


def fnv(data: bytes) -> str:
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    return f"0x{value:016x}"


def exp(target: int, reg: int, done: bool = False) -> list[int]:
    return [(0x3E << 26) | (int(done) << 11) | (target << 4) | 15,
            reg * 0x01010101]


def write_fixture(root: Path, variant: str, mode: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    words = []
    for reg, value in enumerate([0, 0, 0, 0x3F800000, 0x3E800000, 0x3F400000]):
        words.extend([(0x3F << 25) | (reg << 17) | (1 << 9) | 255, value])
    words.extend(exp(12, 0)[:1] + [0x03020100])
    locations = list(range(14)) + [15] if variant == "budget" else [0, 15]
    if variant == "reverse":
        locations.reverse()
    for index, location in enumerate(locations):
        words.extend(exp(32 + location, 5 if location == 15 else 4, index == len(locations) - 1))
    words.append(0xBF810000)
    vs = struct.pack(f"<{len(words)}I", *words)
    ps_words = [(0x32 << 26) | (4 << 18),
                (0x32 << 26) | (4 << 18) | (1 << 16) | 1]
    for reg, value in [(5, 0), (6, 0), (7, 0x3F800000)]:
        ps_words.extend([(0x3F << 25) | (reg << 17) | (1 << 9) | 255, value])
    ps_words.extend([(0x3E << 26) | (1 << 11) | 15, 0x07060504, 0xBF810000])
    ps = struct.pack(f"<{len(ps_words)}I", *ps_words)
    (root / "vs.bin").write_bytes(vs)
    (root / "ps.bin").write_bytes(ps)

    payload = bytearray(0x500)
    for offset, value in [(0, 6), (0x28, 0x80), (0x30, 0x280)]:
        struct.pack_into("<Q", payload, offset, value)
    ext = 0x80 + 0x54
    struct.pack_into("<I", payload, ext + 0x188, len(locations))
    for index, location in enumerate(sorted(locations)):
        offset = ext + 0xC8 + index * 6
        payload[offset:offset + 6] = bytes([1, location + 1, location, 0, 0, 0])
    ext = 0x280 + 0x54
    struct.pack_into("<I", payload, ext + 0x124, 1)
    payload[ext + 0x24:ext + 0x2C] = bytes([1, 1 if mode == "identity" else 16, 15, 0, 0, 0, 0, 0])
    (root / "stage.meta").write_bytes(b"FSSM" + struct.pack("<IQ", 0x101, len(payload)) + payload)
    manifest = {"schema": "playgta6-pipeline-dump", "schema_version": 1,
                "native_stages": [
                    {"stage": stage, "code_identity": fnv(code), "code_file": name,
                     "metadata_file": "stage.meta"}
                    for stage, code, name in [("vertex", vs, "vs.bin"), ("pixel", ps, "ps.bin")]],
                "pipelines": [{"vs": {"native_code_identity": fnv(vs)},
                               "ps": {"native_code_identity": fnv(ps)}, "rtv_formats": [28]}]}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for variant in ["default", "reverse", "budget"]:
        for mode in ["normal", "identity"]:
            write_fixture(args.output / variant / mode, variant, mode)

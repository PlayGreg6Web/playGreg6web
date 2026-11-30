#!/usr/bin/env python3
"""Check the layout of a BCPack table file you supplied (docs/BCPACK.md), without booting.

Reads only the header, the section directory and the section sizes: magic, version, directory bounds,
required sections, per-section sizes, and which BC formats the sections would enable. It never prints,
copies or derives table contents, and it does not replace the harness's full validation at load time
(model tiling, lane widths, dictionary modes).

  python tools/check_bcpack_tables.py <file>      exit 0: layout ok; 1: problem found; 2: unreadable
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

MAGIC = b"PG6BCPAK"
HEADER_BYTES = 16
DIR_ENTRY_BYTES = 16
MAX_SECTIONS = 4096

# Fixed payload sizes (docs/BCPACK.md). LANE is 4 + 20 x count, checked separately.
SECTION_SIZES = {
    "MODL": 128 * 9 * 2,
    "RANK": 256 + 64 + 256 + 64 + 64,
    "BC7C": 512 * 2,
    "DIC1": 255 * 22,
    "DIC3": 255 * 40,
    "DIC4": 255 * 18,
    "DIC5": 255 * 36,
    "DIC6": 255 * 58,
    "DIC7": 255 * 116,
}
REQUIRED = ("MODL", "LANE")
# BC format -> sections it needs besides LANE (BC6H: no RANK; BC7: no RANK).
FORMAT_SECTIONS = {
    "BC1": ("RANK", "DIC1"),
    "BC3": ("RANK", "DIC3"),
    "BC4": ("RANK", "DIC4"),
    "BC5": ("RANK", "DIC5"),
    "BC6H": ("DIC6",),
    "BC7": ("BC7C", "DIC7"),
}


def check(data: bytes) -> tuple[list[str], list[str]]:
    """(problems, notes): problems make the file unusable, notes say what it would enable."""
    problems: list[str] = []
    if len(data) < HEADER_BYTES or data[:8] != MAGIC:
        return ['not a BCPack table file (magic "PG6BCPAK" missing)'], []
    version, count = struct.unpack_from("<II", data, 8)
    if version != 1:
        return [f"file version {version} is not supported (expected 1)"], []
    if count > MAX_SECTIONS or HEADER_BYTES + DIR_ENTRY_BYTES * count > len(data):
        return ["section directory runs past the end of the file"], []
    sections: dict[str, tuple[int, int]] = {}
    for k in range(count):
        raw_tag, sec_version, offset, size = struct.unpack_from("<4sIII", data, HEADER_BYTES + DIR_ENTRY_BYTES * k)
        tag = raw_tag.decode("latin-1")
        if tag not in SECTION_SIZES and tag != "LANE":
            continue  # unknown tags are ignored, like the loader does
        if tag in sections:
            problems.append(f"section {tag} appears twice")
            continue
        if sec_version != 1:
            problems.append(f"section {tag} version {sec_version} is not supported (expected 1)")
        if offset + size > len(data):
            problems.append(f"section {tag} runs past the end of the file")
        sections[tag] = (offset, size)
    for tag in REQUIRED:
        if tag not in sections:
            problems.append(f"required section {tag} is missing")
    for tag, expected in SECTION_SIZES.items():
        if tag in sections and sections[tag][1] != expected:
            problems.append(f"section {tag} is {sections[tag][1]} bytes, expected {expected}")
    if "LANE" in sections:
        offset, size = sections["LANE"]
        entries = struct.unpack_from("<I", data, offset)[0] if size >= 4 and offset + 4 <= len(data) else -1
        if entries < 0 or size != 4 + 20 * entries:
            problems.append(f"section LANE is {size} bytes, expected 4 + 20 x entry count")
    notes = []
    if not problems:
        enabled = [f for f, needs in FORMAT_SECTIONS.items() if "LANE" in sections and all(n in sections for n in needs)]
        notes.append("formats the sections cover (LANE entries per format are checked at load): "
                     + (", ".join(enabled) if enabled else "none"))
    return problems, notes


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    path = Path(argv[0])
    try:
        data = path.read_bytes()
    except OSError as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
        return 2
    problems, notes = check(data)
    print(f"{path}: {len(data)} bytes")
    for line in problems:
        print(f"  problem: {line}")
    for line in notes:
        print(f"  {line}")
    if problems:
        return 1
    print("  layout ok. Boot with --bcpack-tables / -BcpackTables for the full check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

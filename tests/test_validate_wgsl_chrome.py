"""Unit tests for tools/validate_wgsl_chrome.py (no Chrome or game files required)."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import validate_wgsl_chrome as vwc  # noqa: E402


def _write_pack(path: Path, version: int, items: list[tuple[int, int, bytes]]) -> None:
    entry_size = 20 if version == 1 else 24
    offset = 16 + len(items) * entry_size
    toc = bytearray()
    body = bytearray()
    for h, stage, payload in items:
        if version == 1:
            toc.extend(struct.pack("<QIII", h, stage, offset, len(payload)))
        else:
            toc.extend(struct.pack("<QIQI", h, stage, offset, len(payload)))
        body.extend(payload)
        offset += len(payload)
    header = struct.pack("<4sIII", b"WGPK", version, len(items), 0)
    path.write_bytes(header + bytes(toc) + bytes(body))


class TestValidateWgslChrome(unittest.TestCase):
    def test_read_wgpk_v1_and_v2_toc(self) -> None:
        items = [
            (0x1111, 1, b"@vertex fn vs_main() {}"),
            (0x2222, 2, b"@fragment fn fs_main() {}"),
            (0x3333, 3, b"@compute @workgroup_size(64) fn cs_main() {}"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for ver in (1, 2):
                p = Path(tmp) / f"sample_v{ver}.wgsl.pack"
                _write_pack(p, ver, items)
                entries = vwc.read_wgpk_toc(p)
                self.assertEqual(len(entries), 3)
                self.assertEqual([e["stage"] for e in entries], ["vertex", "fragment", "compute"])
                self.assertEqual(entries[2]["hash"], "0x0000000000003333")
                self.assertEqual(entries[2]["length"], len(items[2][2]))

    def test_filter_entries_by_stage_hashes_and_limit(self) -> None:
        entries = [
            {"hash": "0x0000000000000001", "stage": "vertex", "offset": 16, "length": 10},
            {"hash": "0x0000000000000002", "stage": "compute", "offset": 26, "length": 10},
            {"hash": "0x0000000000000003", "stage": "compute", "offset": 36, "length": 10},
        ]
        cs = vwc.filter_entries(entries, stage="cs")
        self.assertEqual([e["hash"] for e in cs], ["0x0000000000000002", "0x0000000000000003"])
        limited = vwc.filter_entries(entries, stage="compute", limit=1)
        self.assertEqual(len(limited), 1)
        by_hash = vwc.filter_entries(entries, hashes=["0000000000000003", "# comment"])
        self.assertEqual([e["hash"] for e in by_hash], ["0x0000000000000003"])

    def test_rejects_invalid_magic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.pack"
            p.write_bytes(b"NOPE" + b"\x00" * 16)
            with self.assertRaises(ValueError):
                vwc.read_wgpk_toc(p)


if __name__ == "__main__":
    unittest.main()

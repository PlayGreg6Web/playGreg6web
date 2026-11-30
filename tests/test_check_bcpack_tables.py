import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import check_bcpack_tables as cbt  # noqa: E402


def synthetic(sections: dict[str, bytes], version: int = 1, magic: bytes = b"PG6BCPAK") -> bytes:
    """A container with the given payloads (all-zero test data, never real tables)."""
    offset = 16 + 16 * len(sections)
    directory, body = b"", b""
    for tag, payload in sections.items():
        directory += struct.pack("<4sIII", tag.encode(), 1, offset + len(body), len(payload))
        body += payload
    return magic + struct.pack("<II", version, len(sections)) + directory + body


def lane(count: int = 6) -> bytes:
    return struct.pack("<I", count) + bytes(20 * count)


def full() -> dict[str, bytes]:
    out = {tag: bytes(size) for tag, size in cbt.SECTION_SIZES.items()}
    out["LANE"] = lane()
    return out


class CheckBcpackTablesTests(unittest.TestCase):
    def test_complete_layout_is_ok_and_covers_every_format(self):
        problems, notes = cbt.check(synthetic(full()))
        self.assertEqual(problems, [])
        self.assertIn("BC1, BC3, BC4, BC5, BC6H, BC7", notes[0])

    def test_optional_sections_limit_the_formats(self):
        sections = full()
        for tag in ("DIC7", "BC7C", "ZZZZ"):
            sections.pop(tag, None)
        sections["ZZZZ"] = b"\x01\x02"  # unknown tags are ignored
        problems, notes = cbt.check(synthetic(sections))
        self.assertEqual(problems, [])
        self.assertIn("BC1, BC3, BC4, BC5, BC6H", notes[0])
        self.assertNotIn("BC7", notes[0])

    def test_header_problems(self):
        self.assertIn("magic", cbt.check(b"short")[0][0])
        self.assertIn("magic", cbt.check(synthetic(full(), magic=b"XXXXXXXX"))[0][0])
        self.assertIn("version 2", cbt.check(synthetic(full(), version=2))[0][0])
        data = synthetic(full())
        self.assertIn("directory", cbt.check(data[:20])[0][0])
        self.assertTrue(any("past the end" in p for p in cbt.check(data[:-1])[0]))

    def test_section_problems(self):
        sections = full()
        del sections["LANE"]
        self.assertIn("required section LANE is missing", cbt.check(synthetic(sections))[0])
        sections = full()
        sections["MODL"] = sections["MODL"][:-1]
        self.assertTrue(any("MODL is 2303 bytes, expected 2304" in p for p in cbt.check(synthetic(sections))[0]))
        sections = full()
        sections["LANE"] = lane()[:-1]
        self.assertTrue(any("LANE" in p for p in cbt.check(synthetic(sections))[0]))
        dup = synthetic(full())
        # Rename the second directory entry (LANE, in insertion order MODL first) to MODL: a duplicate tag.
        names = list(full())
        entry = 16 + 16 * names.index("LANE")
        dup = dup[:entry] + b"MODL" + dup[entry + 4:]
        self.assertTrue(any("MODL appears twice" in p for p in cbt.check(dup)[0]))

    def test_cli_exit_codes_and_no_table_bytes_printed(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "good.pg6bcpak"
            good.write_bytes(synthetic(full()))
            bad = Path(d) / "bad.pg6bcpak"
            bad.write_bytes(b"nope")
            for path, code in ((good, 0), (bad, 1), (Path(d) / "missing", 2)):
                out, err = StringIO(), StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    self.assertEqual(cbt.main([str(path)]), code, out.getvalue() + err.getvalue())
        out = StringIO()  # no argument: usage text, exit 2
        with redirect_stdout(out):
            self.assertEqual(cbt.main([]), 2)


if __name__ == "__main__":
    unittest.main()

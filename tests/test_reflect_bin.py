"""Tests for tools/reflect_bin.py (ranged binary stage reflection, ROADMAP B3) and its staging."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import reflect_bin  # noqa: E402
import run_browser_boot  # noqa: E402

DOC = {
    "schema": "playgta6-stage-reflection",
    "version": 1,
    "stages": {
        "0x00000000000000b2": {
            "stage": "fragment",
            "bindings": [
                {
                    "group": 0,
                    "binding": 1,
                    "kind": "uniform",
                    "min_binding_size_bytes": 16,
                    "source": {"user_sgpr": 9, "root_constants": True},
                }
            ],
        },
        "0x00000000000000a1": {
            "stage": "vertex",
            "vertex_inputs": [
                {"location": 0, "vb_slot": 0, "byte_offset": 8, "components": 2, "component_type": "f32"}
            ],
            "bindings": [
                {
                    "group": 0,
                    "binding": 0,
                    "kind": "read_only_storage",
                    "min_binding_size_bytes": 64,
                    "source": {"user_sgpr": 8, "table_byte_offset": 0},
                }
            ],
        },
        "0x4d535343000000d7": {
            "stage": "compute",
            "mesh_output": {"max_vertices": 64, "max_primitives": 126, "vertex_words": 12},
        },
    },
}

# The bytes tests/test_stage_reflection_bin.cpp reads (kFixtureHex): keeps the writer and the
# runtime reader on one layout.
CPP_FIXTURE_SHA256 = "624ea63ea02d22f372c6a6060c9c5bdebc339e9551622614575149423375863d"


class ReflectBinTest(unittest.TestCase):
    def test_cpp_fixture_bytes(self) -> None:
        import hashlib

        data = reflect_bin.encode(DOC, source_json_bytes=1234, source_sha256_prefix=bytes(range(1, 9)))
        self.assertEqual(hashlib.sha256(data).hexdigest(), CPP_FIXTURE_SHA256)

    def test_round_trip_sorted_index_and_flags(self) -> None:
        data = reflect_bin.encode(DOC)
        header = reflect_bin.parse_header(data)
        self.assertEqual((header.schema_version, header.stage_count), (1, 3))
        keys = [reflect_bin.INDEX_ENTRY.unpack_from(data, 64 + i * 24) for i in range(3)]
        self.assertEqual([k[0] for k in keys], [0xA1, 0xB2, 0x4D535343000000D7])
        self.assertEqual([k[3] for k in keys], [0, 0, reflect_bin.FLAG_MESH_OUTPUT])
        decoded = reflect_bin.decode(data)
        self.assertEqual(decoded["version"], 1)
        self.assertEqual(decoded["stages"], DOC["stages"])

    def test_read_stage_by_range(self) -> None:
        fh = io.BytesIO(reflect_bin.encode(DOC))
        self.assertEqual(reflect_bin.read_stage(fh, 0xB2), DOC["stages"]["0x00000000000000b2"])
        self.assertIsNone(reflect_bin.read_stage(fh, 0xB3))

    def test_rejects_bad_input(self) -> None:
        for bad in (
            {"schema": "x", "version": 1, "stages": {}},
            {**DOC, "version": 9},
            {**DOC, "stages": []},
            {**DOC, "stages": {"a1": {}}},
            {**DOC, "stages": {"0x1": []}},
        ):
            with self.assertRaises(reflect_bin.ReflectBinError):
                reflect_bin.encode(bad)
        with self.assertRaises(reflect_bin.ReflectBinError):
            reflect_bin.parse_header(b"NOPE" + bytes(60))
        data = bytearray(reflect_bin.encode(DOC))
        with self.assertRaises(reflect_bin.ReflectBinError):
            reflect_bin.decode(bytes(data[:-1]))

    def test_ensure_rewrites_only_when_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "p.wgsl.pack.reflect.json"
            src.write_text(json.dumps(DOC, indent=1), encoding="utf-8")
            out, rewritten = reflect_bin.ensure(src)
            self.assertEqual(out.name, "p.wgsl.pack.reflect.bin")
            self.assertTrue(rewritten)
            self.assertEqual(reflect_bin.decode(out.read_bytes())["stages"], DOC["stages"])
            with out.open("rb") as fh:
                self.assertEqual(reflect_bin.read_header(fh).source_json_bytes, src.stat().st_size)
            self.assertFalse(reflect_bin.ensure(src)[1])
            changed = json.loads(src.read_text(encoding="utf-8"))
            del changed["stages"]["0x00000000000000b2"]
            src.write_text(json.dumps(changed, indent=1), encoding="utf-8")
            self.assertFalse(reflect_bin.is_current(out, src))
            self.assertTrue(reflect_bin.ensure(src)[1])
            self.assertEqual(reflect_bin.decode(out.read_bytes())["stages"].keys(), changed["stages"].keys())

    def test_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "p.reflect.json"
            src.write_text(json.dumps(DOC), encoding="utf-8")
            self.assertEqual(reflect_bin.main([str(src)]), 0)
            self.assertTrue((Path(tmp) / "p.reflect.bin").is_file())
            src.write_text("{", encoding="utf-8")
            self.assertEqual(reflect_bin.main([str(src), "--force"]), 1)


class StagingTest(unittest.TestCase):
    def test_staging_writes_the_bin_beside_the_staged_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "pack"
            pack_dir.mkdir()
            pack = pack_dir / "std.wgsl.pack"
            pack.write_bytes(b"WGPK" + bytes(12))
            (pack_dir / "std.wgsl.pack.reflect.json").write_text(json.dumps(DOC), encoding="utf-8")
            stage = Path(tmp) / "stage"
            served, staged = run_browser_boot.prepare_shader_serving_dir(pack, stage)
            self.assertEqual(served, stage)
            kinds = {item["kind"]: item for item in staged}
            self.assertEqual(kinds["stage_reflection_bin"]["method"], "generated")
            bin_path = stage / (staged[0]["name"] + ".reflect.bin")
            self.assertEqual(reflect_bin.decode(bin_path.read_bytes())["stages"], DOC["stages"])
            self.assertFalse((pack_dir / "std.wgsl.pack.reflect.bin").exists())  # the pack folder is untouched
            _, again = run_browser_boot.prepare_shader_serving_dir(pack, stage)
            self.assertEqual({i["kind"]: i for i in again}["stage_reflection_bin"]["method"], "unchanged")
            # --no-reflect-bin (A/B runs): the staged bin is pruned, the browser reads the JSON.
            _, without = run_browser_boot.prepare_shader_serving_dir(pack, stage, reflect_bin=False)
            self.assertNotIn("stage_reflection_bin", {i["kind"] for i in without})
            self.assertFalse(bin_path.exists())


if __name__ == "__main__":
    unittest.main()

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inspect_wgsl_pack as wgpk  # noqa: E402
import merge_wgsl_packs as mp  # noqa: E402
import subset_wgsl_pack as sp  # noqa: E402

SALT = mp.MESH_COMPUTE_KEY_SALT
MESH = {"max_vertices": 64, "max_primitives": 64, "vertex_words": 8}


def _write(d: Path, name: str, entries, stages) -> Path:
    p = d / name
    p.write_bytes(wgpk.build_wgpk(entries, version=1))
    doc = {"schema": "playgta6-stage-reflection", "version": 3, "stages": stages}
    (d / (name + ".reflect.json")).write_text(json.dumps(doc))
    return p


def _vs():
    return {"stage": "vertex", "bindings": []}


def _ms():
    return {"stage": "compute", "bindings": [], "mesh_output": dict(MESH)}


class OrphanVertexStageTest(unittest.TestCase):
    def test_find_orphans_needs_vertex_twin_of_a_mesh_compute_hash(self):
        stages = {0x10: 1, 0x10 ^ SALT: 3, 0x20: 3, 0x30: 1, 0x40: 2, 0x40 ^ SALT: 3}
        mesh = {0x10 ^ SALT, 0x40 ^ SALT}
        # 0x40 has a mesh twin but is a fragment stage; 0x20 is plain compute; 0x30 has no twin.
        self.assertEqual(mp.find_orphan_vertex_stages(stages, mesh), [0x10])

    def test_mesh_compute_hashes_requires_compute_stage_and_mesh_output(self):
        stages = {1: 3, 2: 3, 3: 1}
        entries = {1: _ms(), 2: {"stage": "compute", "bindings": []}, 3: _ms()}
        self.assertEqual(mp.mesh_compute_hashes(stages, entries), {1})

    def _old_and_new(self, d: Path):
        old = _write(
            d,
            "old.wgsl.pack",
            [(0x10, "vertex", "// old vs"), (0x50, "vertex", "// keep vs"), (0x60, "fragment", "// ps")],
            {"0x0000000000000010": _vs(), "0x0000000000000050": _vs(), "0x0000000000000060": {"stage": "fragment", "bindings": []}},
        )
        new = _write(
            d,
            "new.wgsl.pack",
            [(0x10 ^ SALT, "compute", "// mesh cs")],
            {f"0x{0x10 ^ SALT:016x}": _ms()},
        )
        return new, old

    def test_merge_drops_orphan_vertex_stage_from_older_pack_and_verifies(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            new, old = self._old_and_new(d)
            out = d / "m.wgsl.pack"
            s = mp.merge([new, old], out, verify=True)
            self.assertEqual(s["orphan_vs_dropped"], 1)
            self.assertEqual(s["orphan_vs_bytes_dropped"], len("// old vs"))
            self.assertEqual(s["merged_entries"], 3)
            self.assertEqual(s["duplicates_dropped"], 0)
            hashes = {e[0] for e in mp.read_toc(out)}
            self.assertEqual(hashes, {0x10 ^ SALT, 0x50, 0x60})
            side = json.loads((d / "m.wgsl.pack.reflect.json").read_text())["stages"]
            self.assertEqual(set(side), {f"0x{h:016x}" for h in hashes})

    def test_keep_orphan_vs_flag_keeps_everything(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            new, old = self._old_and_new(d)
            out = d / "m.wgsl.pack"
            s = mp.merge([new, old], out, drop_orphan_vs=False)
            self.assertEqual(s["orphan_vs_dropped"], 0)
            self.assertIn(0x10, {e[0] for e in mp.read_toc(out)})
            out2 = d / "m2.wgsl.pack"
            self.assertEqual(mp.main([str(new), str(old), "--out", str(out2), "--keep-orphan-vs"]), 0)
            self.assertIn(0x10, {e[0] for e in mp.read_toc(out2)})

    def test_merge_without_sidecar_drops_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            a = d / "a.wgsl.pack"
            a.write_bytes(wgpk.build_wgpk([(0x10, "vertex", "// vs"), (0x10 ^ SALT, "compute", "// cs")], version=1))
            s = mp.merge([a], d / "m.wgsl.pack")
            self.assertEqual(s["orphan_vs_dropped"], 0)
            self.assertEqual(s["merged_entries"], 2)

    def test_subset_drops_orphans_and_filters_sidecar(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            new, old = self._old_and_new(d)
            merged = d / "m.wgsl.pack"
            mp.merge([new, old], merged, drop_orphan_vs=False)
            out = d / "o.wgsl.pack"
            self.assertEqual(sp.main([str(merged), "--out", str(out)]), 0)
            self.assertEqual({e[0] for e in sp.read_toc(out)}, {0x10 ^ SALT, 0x50, 0x60})
            side = json.loads((d / "o.wgsl.pack.reflect.json").read_text())["stages"]
            self.assertNotIn(f"0x{0x10:016x}", side)
            keep = d / "k.wgsl.pack"
            self.assertEqual(sp.main([str(merged), "--out", str(keep), "--keep-orphan-vs"]), 0)
            self.assertIn(0x10, {e[0] for e in sp.read_toc(keep)})


if __name__ == "__main__":
    unittest.main()

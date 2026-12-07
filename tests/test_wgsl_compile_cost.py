"""Unit tests for tools/wgsl_compile_cost.py (synthetic WGSL only)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import inspect_wgsl_pack as wgpk  # noqa: E402
from tools import wgsl_compile_cost as cost  # noqa: E402

DISPATCH_WGSL = """\
@group(0) @binding(0) var<storage> sbuf0_: array<u32>;
var<workgroup> lds: array<u32, 4096>;
fn pg6_ro_pack_len(slot: u32) -> u32 {
return slot;
}
@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(local_invocation_index) local_idx: u32) {
var v_0_: u32;
var regs: array<u32, 16>;
var _pg6_pc0_: u32;
var _pg6_iter1_: u32;
let _k = arrayLength((&sbuf0_));
v_0_ = 0u;
regs[local_idx & 15u] = 1u;
regs[2u] = 3u;
_pg6_pc0_ = 3u;
_pg6_iter1_ = 0u;
loop {
let _i = _pg6_iter1_;
if (_i >= 65536u) {
break;
}
_pg6_iter1_ = (_i + 1u);
switch _pg6_pc0_ {
case 3u: {
let _a = sbuf0_[min(v_0_, _k)];
let _b = select(0u, _a, (v_0_ < _k));
lds[_b] = _b;
_pg6_pc0_ = 4294967295u;
}
default: {
_pg6_pc0_ = 4294967295u;
}
}
if (_pg6_pc0_ == 4294967295u) {
break;
}
}
}
"""

PLAIN_WGSL = """\
@fragment
fn fs_main() -> @location(0) vec4<f32> {
return vec4<f32>(1f);
}
"""


class ModuleStatsTests(unittest.TestCase):
    def test_dispatch_module_shape(self) -> None:
        s = cost.module_stats(DISPATCH_WGSL)
        self.assertEqual(s["fns"], 2)
        self.assertEqual(s["helper_fns"], 1)
        self.assertEqual(s["loops"], 1)
        self.assertEqual(s["switches"], 1)
        self.assertEqual(s["cases"], 1)
        self.assertEqual(s["dispatchers"], 1)
        self.assertGreater(s["dispatch_bytes"], 200)
        self.assertLess(s["dispatch_bytes"], s["bytes"])
        self.assertEqual(s["bindings"], 1)
        self.assertEqual(s["workgroup_array_max"], 4096)
        self.assertEqual(s["local_array_max"], 16)
        self.assertEqual(s["local_array_dyn_index"], 1)
        self.assertEqual(s["index_clamps"], 1)
        self.assertEqual(s["select_zero_guards"], 1)
        self.assertGreaterEqual(s["max_depth"], 4)
        self.assertGreater(s["boiler_decl"], 0)
        self.assertGreater(s["boiler_zero_init"], 0)
        self.assertGreater(s["boiler_bounds"], 0)
        self.assertGreater(s["boiler_dispatch"], 0)

    def test_plain_module_has_no_boilerplate(self) -> None:
        s = cost.module_stats(PLAIN_WGSL)
        self.assertEqual(s["dispatchers"], 0)
        self.assertEqual(s["dispatch_bytes"], 0)
        self.assertEqual(s["boiler_bounds"] + s["boiler_decl"] + s["boiler_dispatch"], 0)

    def test_dispatch_graph_and_reducibility(self) -> None:
        s = cost.module_stats(DISPATCH_WGSL)
        self.assertEqual(s["dispatch_cases"], 1)
        self.assertEqual((s["dispatch_cyclic"], s["dispatch_irreducible"]), (0, 0))
        # Natural loop 1 <-> 2 entered only through 1: reducible.
        self.assertTrue(cost.is_reducible({0: {1}, 1: {2}, 2: {1, 3}, 3: set()}, 0))
        # Cycle 1 <-> 2 entered from 0 at both nodes: irreducible.
        self.assertFalse(cost.is_reducible({0: {1, 2}, 1: {2}, 2: {1}}, 0))
        two_way = DISPATCH_WGSL.replace(
            "_pg6_pc0_ = 4294967295u;\n}\ndefault",
            "_pg6_pc0_ = select(4u, 3u, (_b == 0u));\n}\ncase 4u: {\n_pg6_pc0_ = 3u;\n}\ndefault",
        )
        s = cost.module_stats(two_way)
        self.assertEqual((s["dispatch_cases"], s["dispatch_cyclic"], s["dispatch_irreducible"]), (2, 1, 0))

    def test_quantiles_and_sample(self) -> None:
        q = cost.quantiles([float(v) for v in range(1, 101)])
        self.assertEqual((q["min"], q["max"], q["n"]), (1.0, 100.0, 100))
        self.assertIn(q["p50"], (50.0, 51.0))
        rows = [{"bytes": b} for b in (5, 1, 9, 3, 7)]
        picks = cost.stratified_sample(rows, 3)
        self.assertEqual([rows[i]["bytes"] for i in picks], [1, 5, 9])


class StatsCliTests(unittest.TestCase):
    def test_stats_cli_is_aggregate_only(self) -> None:
        raw = wgpk.build_wgpk(
            [
                (0x1111111111111111, "compute", DISPATCH_WGSL),
                (0x2222222222222222, "fragment", PLAIN_WGSL),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp) / "t.wgsl.pack"
            pack.write_bytes(raw)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cost.main(["stats", str(pack), "--json"]), 0)
        text = out.getvalue()
        report = json.loads(text)
        self.assertEqual(report["modules"], 2)
        self.assertEqual(report["modules_with_dispatcher"], 1)
        self.assertEqual(set(report["by_stage"]), {"compute", "fragment"})
        self.assertNotIn("1111111111111111", text)
        self.assertNotIn("cs_main", text)
        self.assertNotIn("sbuf0_", text)


if __name__ == "__main__":
    unittest.main()

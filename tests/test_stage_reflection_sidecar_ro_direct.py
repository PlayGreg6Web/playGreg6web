"""`ro_pack.direct` (direct alternates @group(3) @binding(40 + j), #2419) survives sidecar normalization."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import stage_reflection_sidecar as sidecar  # noqa: E402


def _stage(direct):
    ro_pack = {
        "group": 3,
        "binding": 5,
        "entries": [
            {"slot": k, "kind": "read_only_storage", "min_binding_size_bytes": 0,
             "source": {"user_sgpr": 4, "table_byte_offset": 32 * k}}
            for k in range(3)
        ],
    }
    if direct is not None:
        ro_pack["direct"] = direct
    return {
        "hash_fnv1a64": "0x000000000000ab01",
        "stage": "compute",
        "bindings": [{"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": True}}],
        "ro_pack": ro_pack,
    }


class RoPackDirectSidecarTests(unittest.TestCase):
    def test_direct_list_is_kept(self):
        doc, skipped = sidecar.build([_stage([40, 41])])
        self.assertEqual(skipped, {})
        self.assertEqual(doc["stages"]["0x000000000000ab01"]["ro_pack"]["direct"], [40, 41])

    def test_absent_or_empty_direct_is_omitted(self):
        for direct in (None, []):
            doc, skipped = sidecar.build([_stage(direct)])
            self.assertEqual(skipped, {})
            self.assertNotIn("direct", doc["stages"]["0x000000000000ab01"]["ro_pack"])

    def test_malformed_direct_skips_the_stage(self):
        for direct in ([41], [40, 42], [40, 41, 42, 43], "40"):
            doc, skipped = sidecar.build([_stage(direct)])
            self.assertNotIn("0x000000000000ab01", doc["stages"], direct)
            self.assertTrue(skipped, direct)


if __name__ == "__main__":
    unittest.main()

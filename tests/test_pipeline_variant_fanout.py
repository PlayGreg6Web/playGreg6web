import gzip
import json
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import pipeline_variant_fanout as fanout  # noqa: E402


def native_key(color_format=22, depth_bias=0) -> bytes:
    key = bytearray(fanout.GRAPHICS_KEY_BYTES)
    struct.pack_into("<I", key, 20, 1)  # color_target_count
    key[24] = color_format
    key[24 + 2] = 0xF  # write mask
    struct.pack_into("<i", key, 24 + 96 + 20, depth_bias)
    return bytes(key)


def native_desc(key0, key1, key: bytes, layout_id=7) -> bytes:
    return (struct.pack("<IIQQI", 1, fanout.KIND_GRAPHICS, key0, key1, len(key)) + key +
            struct.pack("<IQI", 1, layout_id, 0))


def warm_list(version, entries) -> bytes:
    out = bytearray(fanout.MAGIC + struct.pack("<III", version, len(entries), 0))
    for kind, key0, key1, detail in entries:
        out += struct.pack("<BxxxIQQ", kind, len(detail), key0, key1) + detail
    return bytes(out)


class PipelineVariantFanoutTest(unittest.TestCase):
    def test_native_list_fanout_and_levers(self):
        entries = [
            (0, 1, 2, native_desc(1, 2, native_key())),
            (0, 1, 2, native_desc(1, 2, native_key(color_format=23))),  # sRGB sibling
            (0, 1, 2, native_desc(1, 2, native_key(depth_bias=4))),
            (0, 3, 4, native_desc(3, 4, native_key())),
            (0, 3, 4, native_desc(3, 4, native_key())),  # duplicate
            (0, 5, 0, b""),  # module-only
        ]
        r = fanout.analyse(*fanout.read_warm_list(warm_list(2, entries)))
        self.assertEqual(r["counts"]["graphics_distinct"], 4)
        self.assertEqual(r["counts"]["module_only"], 1)
        self.assertEqual(r["module_pairs"], 2)
        self.assertEqual(r["differ_pairs"], {"color target formats": 1, "depth bias": 1})
        self.assertEqual(r["removed_alone"], {"color target formats": 1, "depth bias": 1})
        self.assertEqual(r["levers_remaining"]["fold sRGB color formats (sRGB in shader)"], 3)
        self.assertEqual(r["levers_remaining"]["every fixed-function state dynamic (floor)"], 2)

    def test_gzipped_browser_list(self):
        def render(fmt, cull):
            return json.dumps({
                "layout": {"$l": "a"},
                "vertex": {"module": {"$m": "v"}, "entryPoint": "main"},
                "fragment": {"module": {"$m": "f"}, "entryPoint": "main", "targets": [{"format": fmt}]},
                "primitive": {"topology": "triangle-list", "cullMode": cull},
            }).encode()

        entries = [
            (fanout.BROWSER_KIND_MODULE, 1, 0, b"wgsl"),
            (fanout.BROWSER_KIND_RENDER, 2, 0, render("rgba8unorm", "back")),
            (fanout.BROWSER_KIND_RENDER, 3, 0, render("rgba8unorm", "none")),
            (fanout.BROWSER_KIND_COMPUTE, 4, 0, json.dumps({"layout": "auto", "compute": {"module": {"$m": "c"}}}).encode()),
        ]
        data = gzip.compress(warm_list(fanout.BROWSER_LIST_VERSION, entries))
        r = fanout.analyse(*fanout.read_warm_list(data))
        self.assertEqual(r["list"], "browser")
        self.assertEqual(r["counts"]["graphics_distinct"], 2)
        self.assertEqual(r["counts"]["layout_auto"], 1)
        self.assertEqual(r["compute_modules"], 1)
        self.assertEqual(r["removed_alone"], {"cull / front face / unclipped": 1})

    def test_rejects_other_files(self):
        with self.assertRaises(ValueError):
            fanout.read_warm_list(b"not a list at all")


if __name__ == "__main__":
    unittest.main()

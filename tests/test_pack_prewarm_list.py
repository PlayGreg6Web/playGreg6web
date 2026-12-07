import gzip
import re
import struct
import tempfile
import unittest
from pathlib import Path

from tools import pack_prewarm_list as ppl

RENDER, COMPUTE, MODULE, BGL, LAYOUT = range(5)


def synthetic_list(kinds, version=ppl.VERSION):
    """PG6W browser list with synthetic keys / details (layout of web/workers/pipeline_warm_list.js)."""
    body = b""
    for i, kind in enumerate(kinds):
        detail = f'{{"synthetic":{i}}}'.encode()
        body += struct.pack("<BBxxIQQ", kind, 0, len(detail), 0x1000 + i, 0) + detail
    return struct.pack("<4sIII", b"PG6W", version, len(kinds), 0) + body


def ref(letter, key):
    return f'{{"${letter}":"{key:016x}"}}'


def warm_list(entries):
    """Entries as (kind, key, detail text, age) in file order."""
    body = b""
    for kind, key, detail, age in entries:
        raw = detail.encode()
        body += struct.pack("<BBxxIQQ", kind, age, len(raw), key, 0) + raw
    return struct.pack("<4sIII", b"PG6W", ppl.VERSION, len(entries), 0) + body


def pipeline(key, module=None, age=0):
    detail = f'{{"p":{key},"m":{ref("m", module)}}}' if module is not None else f'{{"p":{key}}}'
    return (RENDER, key, detail, age)


def module(key, size=10):
    return (MODULE, key, "x" * size, 0)


def pipeline_keys(data):
    return [e.key0 for e in ppl.parse_warm_list(data) if e.kind in ppl.PIPELINE_KINDS]


def union(lists, **caps):
    entries, stats = ppl.union_warm_lists([ppl.parse_warm_list(warm_list(entries)) for entries in lists], **caps)
    return [e.key0 for e in entries if e.kind in ppl.PIPELINE_KINDS], entries, stats


class PackPrewarmListTests(unittest.TestCase):
    def test_writes_gzipped_sidecar_next_to_pack_in_list_order(self):
        raw = warm_list(
            [
                (MODULE, 0xA, "wgsl a", 0),
                (BGL, 0xB, "{}", 0),
                (LAYOUT, 0xC, f'{{"bgls":[{ref("b", 0xB)}]}}', 0),
                (RENDER, 0x1, f'{{"m":{ref("m", 0xA)},"l":{ref("l", 0xC)}}}', 0),
                (COMPUTE, 0x2, f'{{"m":{ref("m", 0xA)}}}', 1),
                (RENDER, 0x3, f'{{"m":{ref("m", 0xA)}}}', 2),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "saved.pg6w"
            src.write_bytes(raw)
            pack = Path(tmp) / "merged.wgsl.pack"
            pack.write_bytes(b"WGPK")
            self.assertEqual(ppl.main([str(src), "--pack", str(pack)]), 0)
            out = Path(str(pack) + ".prewarm.pg6w")
            data = out.read_bytes()
            self.assertEqual(data[:2], b"\x1f\x8b")
            self.assertEqual(gzip.decompress(data), raw)
            counts = ppl.summarize_warm_list(data)
            self.assertEqual((counts["pipelines"], counts["render"], counts["module"]), (3, 2, 1))

    def test_unreferenced_modules_are_not_written(self):
        keys, entries, _ = union([[module(0xA), module(0xB), pipeline(1, module=0xB)]])
        self.assertEqual(keys, [1])
        self.assertEqual([(e.kind, e.key0) for e in entries], [(MODULE, 0xB), (RENDER, 1)])

    def test_rejects_native_lists_truncation_and_empty_lists(self):
        with self.assertRaisesRegex(ppl.PrewarmListError, "unsupported version"):
            ppl.summarize_warm_list(synthetic_list([0], version=2))
        with self.assertRaisesRegex(ppl.PrewarmListError, "truncated|bad entry"):
            ppl.summarize_warm_list(synthetic_list([0, 1])[:-5])
        with self.assertRaisesRegex(ppl.PrewarmListError, "bad entry"):
            ppl.summarize_warm_list(synthetic_list([9]))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "modules_only.pg6w"
            src.write_bytes(synthetic_list([2, 3]))
            self.assertEqual(ppl.main([str(src), "--out", str(Path(tmp) / "x.pg6w")]), 1)

    def test_refuses_tracked_repository_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "saved.pg6w"
            src.write_bytes(synthetic_list([0]))
            out = ppl.REPO_ROOT / "tools" / "never_written.prewarm.pg6w"
            self.assertEqual(ppl.main([str(src), "--out", str(out)]), 1)
            self.assertFalse(out.exists())

    def test_union_dedups_by_key_and_keeps_the_lowest_age(self):
        a = [pipeline(1, age=3), pipeline(2), pipeline(3)]
        b = [pipeline(4), pipeline(2, age=1), pipeline(1, age=0), pipeline(5)]
        keys, entries, stats = union([a, b])
        self.assertEqual(sorted(keys), [1, 2, 3, 4, 5])
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(stats, {"duplicates": 2, "dropped": 0})
        ages = {e.key0: e.age for e in entries}
        self.assertEqual((ages[1], ages[2]), (0, 0))

    def test_union_orders_by_earliest_rank_then_argument_order(self):
        a = [pipeline(1), pipeline(2), pipeline(3)]
        b = [pipeline(4), pipeline(2), pipeline(5), pipeline(6)]
        self.assertEqual(union([a, b])[0], [1, 4, 2, 3, 5, 6])
        self.assertEqual(union([b, a])[0], [4, 1, 2, 5, 3, 6])
        # A pipeline one list reaches first stays early, however late the other list has it.
        late_first = [pipeline(7), pipeline(8), pipeline(9)]
        early_second = [pipeline(9), pipeline(7)]
        self.assertEqual(union([late_first, early_second])[0], [7, 9, 8])

    def test_rank_counts_pipelines_only(self):
        a = [module(0xA), module(0xB), pipeline(1, module=0xA), pipeline(2, module=0xB)]
        b = [pipeline(3), pipeline(4)]
        self.assertEqual(union([a, b])[0], [1, 3, 2, 4])

    def test_union_keeps_the_earliest_used_pipelines_at_the_pipeline_cap(self):
        a = [pipeline(k) for k in (1, 2, 3, 4)]
        b = [pipeline(k) for k in (5, 6, 7, 8)]
        keys, _, stats = union([a, b], max_pipelines=5)
        self.assertEqual(keys, [1, 5, 2, 6, 3])
        self.assertEqual(stats["dropped"], 3)
        keys, _, _ = union([a, b], max_pipelines=3)
        self.assertEqual(keys, [1, 5, 2])

    def test_union_respects_the_module_byte_cap_with_shared_modules_counted_once(self):
        mods = [module(0xA, 10), module(0xB, 10), module(0xC, 10)]
        a = mods + [pipeline(1, module=0xA), pipeline(2, module=0xA), pipeline(3, module=0xB), pipeline(4, module=0xC)]
        keys, entries, stats = union([a], max_module_bytes=20)
        self.assertEqual(keys, [1, 2, 3])  # 4 would need a third module; pipelines 1 and 2 share one
        self.assertEqual(stats["dropped"], 1)
        self.assertEqual(sum(len(e.detail) for e in entries if e.kind == MODULE), 20)
        # A cap hit ends the list: later pipelines that would still fit are not kept.
        b = mods + [pipeline(1, module=0xA), pipeline(2, module=0xB), pipeline(3, module=0xC), pipeline(4, module=0xA)]
        self.assertEqual(union([b], max_module_bytes=20)[0], [1, 2])

    def test_union_caps_match_the_workers_prewarm_defaults(self):
        source = (ppl.REPO_ROOT / "web" / "workers" / "pipeline_warm_list.js").read_text(encoding="utf-8")
        self.assertEqual(int(re.search(r"maxPipelines: (\d+)", source).group(1)), ppl.MAX_PIPELINES)
        mib = int(re.search(r"maxModuleBytes: (\d+) \* 1024 \* 1024", source).group(1))
        self.assertEqual(mib * 1024 * 1024, ppl.MAX_MODULE_BYTES)

    def test_cli_unites_several_lists_and_merge_existing_folds_in_the_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "run1.pg6w", Path(tmp) / "run2.pg6w"
            first.write_bytes(warm_list([pipeline(1), pipeline(2)]))
            second.write_bytes(warm_list([pipeline(3), pipeline(2), pipeline(4)]))
            out = Path(tmp) / "pack.prewarm.pg6w"
            self.assertEqual(ppl.main([str(first), str(second), "--out", str(out)]), 0)
            self.assertEqual(pipeline_keys(out.read_bytes()), [1, 3, 2, 4])

            third = Path(tmp) / "run3.pg6w"
            third.write_bytes(warm_list([pipeline(5), pipeline(1)]))
            self.assertEqual(ppl.main([str(third), "--out", str(out), "--merge-existing"]), 0)
            self.assertEqual(pipeline_keys(out.read_bytes()), [5, 1, 3, 2, 4])

            # Without the flag the existing sidecar is replaced.
            self.assertEqual(ppl.main([str(third), "--out", str(out)]), 0)
            self.assertEqual(pipeline_keys(out.read_bytes()), [5, 1])

    def test_merge_existing_without_a_sidecar_just_writes_the_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "run.pg6w"
            src.write_bytes(warm_list([pipeline(1), pipeline(2)]))
            out = Path(tmp) / "pack.prewarm.pg6w"
            self.assertEqual(ppl.main([str(src), "--out", str(out), "--merge-existing"]), 0)
            self.assertEqual(pipeline_keys(out.read_bytes()), [1, 2])


if __name__ == "__main__":
    unittest.main()

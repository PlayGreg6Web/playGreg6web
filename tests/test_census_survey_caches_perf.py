"""Focused perf, streaming, caching, safety, and sanitization tests for:
tools/program_census.py, tools/surface_survey.py, tools/saves.py, tools/trim_caches.py,
tools/run_history.py, tools/disk_report.py, tools/boot_compare.py, tools/lift_cache.py,
and tools/fault_report.py.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import boot_compare as bc  # noqa: E402
import boot_summary as bs  # noqa: E402
import disk_report as dr  # noqa: E402
import fault_report as fr  # noqa: E402
import guest_symbols as gs  # noqa: E402
import lift_cache as lc  # noqa: E402
import program_census as pc  # noqa: E402
import run_history as rh  # noqa: E402
import saves  # noqa: E402
import surface_survey as ss  # noqa: E402
import trim_caches as tc  # noqa: E402


class ProgramCensusPerfTests(unittest.TestCase):
    def test_build_impact_parses_each_report_once_and_accepts_generator(self):
        h1 = "0x0000000000000001"
        reflect = {"stages": {h1: {"stage": "fragment", "bindings": [{"kind": "texture", "source": {"unresolved": True}}]}}}
        reports = [
            {
                "gpu_work": {"draws_issued": 100},
                "screen_timeline": [{"presents": 5}],
                "gpu_drop_table": {
                    "entries": [{"hash": h1, "draws": 4, "dispatches": 0, "reasons": {"bridge": 4}}],
                    "phases": [{"name": "draws_100_999", "draws": 4, "dispatches": 0,
                                "entries": [{"hash": h1, "draws": 4, "dispatches": 0}]}],
                },
                "binding_fallbacks": {
                    "entries": [{"hash": h1, "draws": 2, "dispatches": 1, "reasons": {"empty": 3}}],
                    "other": {"draws": 1, "dispatches": 0},
                    "phases": [{"name": "draws_100_999", "draws": 2, "dispatches": 1,
                                "entries": [{"hash": h1, "draws": 2, "dispatches": 1}]}],
                },
            }
            for _ in range(3)
        ]
        with mock.patch.object(pc, "read_boot_report", wraps=pc.read_boot_report) as spy:
            imp = pc.build_impact({"reflect": reflect}, (r for r in reports), top=5)
        self.assertEqual(spy.call_count, 3)
        self.assertEqual(imp["reports"], 3)
        self.assertEqual(imp["draws_lost"], 12)
        self.assertEqual(imp["binding_fallbacks"]["draws"], 9)
        self.assertEqual(imp["unresolved_kind_weighted_by_draws"], [{"kind": "texture", "draws": 12}])

    def test_boot_log_streaming_crlf_and_path_sanitization(self):
        def line_gen():
            yield "unrelated startup noise\r\n"
            yield "d3d12_xs: reflection join failed (vertex 0x00000000000000AA, pixel 0x00000000000000BB):\r\n"
            yield r"g0 b1 (texture): failed at C:\Users\alice\work\shader.hlsl line 42 for s7" + "\r\n"
            yield "g0 b2 (sampler): failed at /home/bob/private/file.wgsl offset 0x1234\r\n"
            yield "g0 b3 (uniform): failed at /Users/carol/dev/x.wgsl\r\n"
            yield "d3d12_xs: no shader module for DXIL identity 0x00000000000000CC (compute shader, ok)\r\n"

        parsed = pc.parse_boot_log(line_gen())
        self.assertEqual(parsed["join_failure_events"], {"reflection_join": 1, "mesh_layout_join": 0})
        self.assertEqual(parsed["no_shader_module_programs"], {"compute": 1})
        joined = json.dumps(parsed)
        for leak in ("alice", "bob", "carol", "C:\\Users", "/home/", "/Users/"):
            self.assertNotIn(leak, joined)
        self.assertIn("<path>", joined)

    def test_read_pack_toc_short_header_sanitizes_path(self):
        with tempfile.TemporaryDirectory() as d:
            sub = Path(d) / "secret_user_dir"
            sub.mkdir()
            short = sub / "tiny.pack"
            short.write_bytes(b"WGPK")
            with self.assertRaises(ValueError) as ctx:
                pc.read_pack_toc(short)
            self.assertIn("tiny.pack", str(ctx.exception))
            self.assertNotIn("secret_user_dir", str(ctx.exception))


class SurfaceSurveyPerfTests(unittest.TestCase):
    def test_ancestor_depths_parity_and_no_reverse_needed(self):
        # Graph with diamond, cycle, and unreachable branch
        g = ss.Graph([
            {"entry": "0x1000", "callees": ["0x2000", "0x3000"], "tail_calls": []},
            {"entry": "0x2000", "callees": ["0x4000"], "tail_calls": ["0x5000"]},
            {"entry": "0x3000", "callees": ["0x5000"], "tail_calls": []},
            {"entry": "0x4000", "callees": ["0x6000"], "tail_calls": []},
            {"entry": "0x5000", "callees": ["0x2000", "0x7000"], "tail_calls": []},
            {"entry": "0x6000", "callees": [], "tail_calls": []},
            {"entry": "0x7000", "callees": [], "tail_calls": []},
            {"entry": "0x9000", "callees": ["0x9100"], "tail_calls": []},
            {"entry": "0x9100", "callees": [], "tail_calls": []},
        ])
        g.executed.update({0x1000, 0x3000})
        for limit in (0, 1, 2, 3, 6):
            depths = g.ancestor_depths(limit)
            self.assertIsNone(g._rev)  # multi-source forward BFS does not construct reverse()
            for fn_entry in g.entries:
                self.assertEqual(depths.get(fn_entry), g.ancestor_hops(fn_entry, limit))
                g._rev = None

    def test_find_iat_sites_chunk_boundary_straddling(self):
        # Place FF 15 and FF 25 instructions right across small chunk boundaries
        code = bytearray(32)
        # Instruction 1 at offset 6 (straddles 8-byte chunk boundary: bytes 6..11)
        code[6:8] = b"\xff\x15"
        code[8:12] = struct.pack("<i", 0x5000 - (0x1000 + 6 + 6))
        # Instruction 2 at offset 15 (FF at byte 15, 25 at byte 16 -> straddles 16-byte boundary!)
        code[15:17] = b"\xff\x25"
        code[17:21] = struct.pack("<i", 0x5008 - (0x1000 + 15 + 6))
        # Instruction 3 at offset 26 (exact end of section: bytes 26..31)
        code[26:28] = b"\xff\x15"
        code[28:32] = struct.pack("<i", 0x5000 - (0x1000 + 26 + 6))
        layout = {
            "image_base": 0x140000000,
            "sections": [{"name": ".text", "va": 0x1000, "vsize": 32, "raw": 0, "rsize": 32, "exec": True}],
        }
        slot_rvas = {0x5000: "a.dll!F1", 0x5008: "b.dll!F2"}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pe.bin"
            p.write_bytes(bytes(code))
            expected = {"a.dll!F1": [0x140001006, 0x14000101A], "b.dll!F2": [0x14000100F]}
            for chunk_sz in (3, 6, 7, 8, 16, 64):
                with mock.patch.object(ss, "_IAT_SCAN_CHUNK", chunk_sz):
                    got = ss.find_iat_sites(p, layout, slot_rvas)
                    self.assertEqual(dict(got), expected, f"failed for chunk_sz={chunk_sz}")

    def test_main_computes_forward_depths_once_with_manifest(self):
        provider_src = (
            'constexpr Guid kP = com::make_guid("e349bd1a-fc20-4e40-b99c-4178cc6b409f");\n'
            'constexpr Guid kI = com::make_guid("1861cf2e-e18b-4834-a9f5-b4a4e6efb4cf");\n'
            'constexpr auto kT = slot_table<4>({{3, S::stub("Foo")}});\n'
            'constexpr auto kIF = com::declare_interface<S>("xgameruntime.XNet", kI, kT.slots, {.slot_count = 8});\n'
            'const ApiEntry kApis[] = {{kP, kI, &kIF.info, nullptr}};\n'
        )
        survey = {"sources": [{"name": "qapi", "keys": [{
            "key": ["{e349bd1a-fc20-4e40-b99c-4178cc6b409f}", "{1861cf2e-e18b-4834-a9f5-b4a4e6efb4cf}"],
            "slots": [{"slot": 3, "sites": 1, "functions": 1, "caller_sites": 2, "min_args": 1, "examples": ["0x140001010"]}],
        }]}]}
        discover = {"functions": [{"entry": "0x140001000", "callees": [], "tail_calls": []}]}
        manifest = {"modules": [{"file": "t.exe", "role": "exe"}], "imports": [
            {"importer": "t.exe", "dll": "k.dll", "name": "Bar", "ordinal": None,
             "slot_rva": "0x3000", "binding": "unresolved", "reason": "no_shim"}
        ]}
        # Minimal PE header
        pe = bytearray(0x1000)
        pe[0:2] = b"MZ"
        struct.pack_into("<I", pe, 0x3C, 0x40)
        struct.pack_into("<H", pe, 0x46, 1)
        struct.pack_into("<H", pe, 0x54, 0xF0)
        struct.pack_into("<I", pe, 0x58 + 16, 0x1000)
        struct.pack_into("<Q", pe, 0x58 + 24, 0x140000000)
        sec = 0x58 + 0xF0
        struct.pack_into("<8sIIIIIIHHI", pe, sec, b".text", 0x20, 0x1000, 0x20, 0x200, 0, 0, 0, 0, 0x20000000)
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / "prov.cpp").write_text(provider_src, encoding="utf-8")
            (dp / "sv.json").write_text(json.dumps(survey), encoding="utf-8")
            (dp / "disc.json").write_text(json.dumps(discover), encoding="utf-8")
            (dp / "man.json").write_text(json.dumps(manifest), encoding="utf-8")
            (dp / "tgt.txt").write_text("0x140001005 0x140001000\n", encoding="utf-8")
            (dp / "t.exe").write_bytes(bytes(pe))
            out_json = dp / "out.json"
            with mock.patch.object(ss.Graph, "forward_depths", wraps=ss.Graph.forward_depths, autospec=True) as spy:
                rc = ss.main([
                    "--pe", str(dp / "t.exe"),
                    "--provider-src", str(dp / "prov.cpp"),
                    "--survey-json", str(dp / "sv.json"),
                    "--discover-json", str(dp / "disc.json"),
                    "--targets", str(dp / "tgt.txt"),
                    "--program-manifest", str(dp / "man.json"),
                    "--json-out", str(out_json),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(spy.call_count, 1)
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["ranked"][0]["tier"], "A")
            self.assertEqual(doc["imports"]["unresolved_in_main_module"][0]["import"], "k.dll!Bar")

    def test_sanitize_text_strips_host_paths(self):
        raw = r"failed reading C:\Users\alice\game\foo.exe and /home/bob/work/bar"
        cleaned = ss._sanitize_text(raw)
        self.assertNotIn("alice", cleaned)
        self.assertNotIn("bob", cleaned)
        self.assertEqual(cleaned.count("<path>"), 2)


class SavesPerfTests(unittest.TestCase):
    def test_streaming_export_and_migrate_multi_chunk_and_cleanup_on_error(self):
        payload = bytes(range(256)) * 5  # 1280 bytes (> small _IO_CHUNK)
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src")
            dst = os.path.join(d, "dst")
            mig = os.path.join(d, "mig")
            zpath = os.path.join(d, "saves.zip")
            cdir = os.path.join(src, saves.encode("CfgA"), "local", "c-" + saves.encode("SlotOne"))
            os.makedirs(cdir)
            with open(os.path.join(cdir, "b-" + saves.encode("BigBlob")), "wb") as f:
                f.write(payload)
            with open(os.path.join(cdir, ".display-name"), "wb") as f:
                f.write(b"Slot One")

            with mock.patch.object(saves, "_IO_CHUNK", 64):
                self.assertEqual(saves.main(["export", zpath, "--root", src]), 0)
                self.assertEqual(saves.main(["import", zpath, "--root", dst]), 0)
                # Dry-run migrate must not read blob files
                with mock.patch.object(saves, "_stream_copy_and_hash") as copy_spy:
                    self.assertEqual(saves.main(["migrate", "--from", src, "--to", mig, "--dry-run"]), 0)
                    self.assertEqual(copy_spy.call_count, 0)
                self.assertFalse(os.path.exists(mig))
                # Real migrate streams and verifies
                self.assertEqual(saves.main(["migrate", "--from", src, "--to", mig]), 0)

            got_import = saves.scan(dst)[0]["containers"][0]
            got_mig = saves.scan(mig)[0]["containers"][0]
            with open(got_import["blobs"][0]["path"], "rb") as f:
                self.assertEqual(f.read(), payload)
            with open(got_mig["blobs"][0]["path"], "rb") as f:
                self.assertEqual(f.read(), payload)

            # Export failure mid-stream must clean up temp zip
            bad_zip = os.path.join(d, "fail.zip")
            with mock.patch.object(saves, "MAX_BLOB_BYTES", 100):
                self.assertEqual(saves.main(["export", bad_zip, "--root", src]), 1)
            self.assertFalse(os.path.exists(bad_zip))
            self.assertEqual([n for n in os.listdir(d) if ".tmp-" in n], [])

    def test_read_zip_bounded_rejects_oversized_stream(self):
        with tempfile.TemporaryDirectory() as d:
            zpath = os.path.join(d, "bomb.zip")
            arc = "saves/cfg/c-slot/b-blob"
            body = b"A" * 100
            man = {
                "format": saves.FORMAT,
                "format_version": saves.FORMAT_VERSION,
                "titles": [{"config_id": "cfg", "containers": [{
                    "name": "slot",
                    "blobs": [{"name": "blob", "file": arc, "size": 100, "sha256": hashlib.sha256(body).hexdigest()}],
                }]}],
            }
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(saves.MANIFEST, json.dumps(man))
                z.writestr(arc, body)
            with mock.patch.object(saves, "MAX_BLOB_BYTES", 50):
                with self.assertRaises(saves.SaveError):
                    saves.read_zip(zpath)


class TrimAndLiftCachePerfTests(unittest.TestCase):
    def test_lift_cache_digest_atomic_stamp_and_exdev_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = b"0123456789abcdef" * 128
            sample = root / "sample.bin"
            sample.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            self.assertEqual(lc.file_digest(sample), expected)

            # Test lift_cache_store + lift_cache_restore + atomic stamp
            prog = root / "program"
            prog.mkdir()
            (prog / "shard0.ll").write_bytes(data)
            (prog / "sub").mkdir()
            (prog / "sub" / "nested.ll").write_bytes(b"nested")
            (prog / "native").mkdir()
            (prog / "native" / "keep.txt").write_text("stay", encoding="utf-8")
            cache = root / "cache"
            cache.mkdir()

            lc.lift_cache_store(cache, "k1", prog, keep=1)
            self.assertEqual(lc.read_stamp(prog), "k1")
            self.assertEqual([p.name for p in prog.iterdir() if ".tmp-" in p.name], [])

            # Simulate EXDEV on restore so _link_tree switches to copy2 after first EXDEV
            prog2 = root / "program2"
            prog2.mkdir()
            exdev = OSError(errno.EXDEV, "Invalid cross-device link")
            with mock.patch.object(os, "link", side_effect=exdev) as link_spy:
                lc.lift_cache_restore(cache, "k1", prog2)
            # Only 1 failed os.link call for the whole 2-file tree!
            self.assertEqual(link_spy.call_count, 1)
            self.assertEqual((prog2 / "shard0.ll").read_bytes(), data)
            self.assertEqual((prog2 / "sub" / "nested.ll").read_bytes(), b"nested")
            self.assertEqual(lc.read_stamp(prog2), "k1")

    def test_lift_cache_recomp_sources_and_shim_inputs_scandir(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["recomp"]\n', encoding="utf-8")
            (repo / "Cargo.lock").write_text("lock", encoding="utf-8")
            (repo / "recomp" / "src" / "sub").mkdir(parents=True)
            (repo / "recomp" / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
            (repo / "recomp" / "src" / "lib.rs").write_text("fn a(){}", encoding="utf-8")
            (repo / "recomp" / "src" / "sub" / "m.rs").write_text("fn b(){}", encoding="utf-8")
            (repo / "runtime" / "os").mkdir(parents=True)
            (repo / "runtime" / "gpu").mkdir(parents=True)
            (repo / "runtime" / "guest").mkdir(parents=True)
            (repo / "runtime" / "abi").mkdir(parents=True)
            (repo / "runtime" / "os" / "b.h").write_text("//h", encoding="utf-8")
            (repo / "runtime" / "os" / "a.cpp").write_text("//cpp", encoding="utf-8")
            (repo / "runtime" / "gpu" / "d3d12_xs.h").write_text("//d3d", encoding="utf-8")
            (repo / "runtime" / "gpu" / "d3d12_xs_exports.cpp").write_text("//exp", encoding="utf-8")
            (repo / "runtime" / "abi" / "playgta6_abi.h").write_text("//abi", encoding="utf-8")
            exe = repo / "game.exe"
            exe.write_bytes(b"MZ")
            game_dir = repo / "game"
            game_dir.mkdir()
            (game_dir / "foo.DLL").write_bytes(b"dll")
            (game_dir / "readme.txt").write_text("ignore", encoding="utf-8")

            srcs = [p.relative_to(repo).as_posix() for p in lc.recomp_source_files(repo)]
            self.assertEqual(srcs, ["Cargo.toml", "Cargo.lock", "recomp/Cargo.toml", "recomp/src/lib.rs", "recomp/src/sub/m.rs"])
            shims = [p.relative_to(repo).as_posix() for p in lc.shim_inputs(repo)]
            self.assertEqual(shims, [
                "runtime/os/b.h", "runtime/os/a.cpp",
                "runtime/gpu/d3d12_xs.h", "runtime/guest/guest_callbacks.h",
                "runtime/gpu/d3d12_xs_exports.cpp",
            ])
            k1 = lc.lift_inputs_key(repo, exe, game_dir, ["--target", "wasm64"])
            k2 = lc.lift_inputs_key(repo, exe, game_dir, ["--target", "native"])
            self.assertEqual(len(k1), 32)
            self.assertNotEqual(k1, k2)

    def test_trim_caches_obj_filters_non_obj_and_nested_dawn(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            obj = root / "objcache"
            obj.mkdir()
            (obj / "keep.txt").write_bytes(b"hello")
            (obj / "a.obj").write_bytes(b"x" * 64)
            (obj / "b.tmp").write_bytes(b"y" * 32)
            entries = tc.scan(tc.CacheRoot("obj", obj))
            names = sorted(e.paths[0].name for e in entries)
            self.assertEqual(names, ["a.obj", "b.tmp"])

            dawn = root / "dawn"
            (dawn / "sub" / "deep").mkdir(parents=True)
            (dawn / "sub" / "deep" / "blob.bin").write_bytes(b"z" * 128)
            d_entries = tc.scan(tc.CacheRoot("dawn", dawn))
            self.assertEqual(len(d_entries), 1)
            self.assertEqual(d_entries[0].size, 128)


class DiskReportPerfTests(unittest.TestCase):
    def test_classify_git_clone_save_copy_and_auto_pick(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "pg6clone" / ".git").mkdir(parents=True)
            (root / "pg6saves").mkdir()
            (root / "pg6saves" / "slot_save.bin").write_bytes(b"123")
            work = root / "work"
            (work / "pg6pack").mkdir(parents=True)
            pack = work / "pg6pack" / "main.wgsl.pack"
            pack.write_bytes(b"WGPK" + b"\0" * 32)

            self.assertEqual(dr.classify(str(root / "pg6clone")), "git clone")
            self.assertEqual(dr.classify(str(root / "pg6saves")), "save copy")
            cands = [str(root / "pg6clone"), str(root / "pg6saves"), str(work / "pg6pack")]
            rows = dr.build_report(cands, [], {}, workers=2, work_dir=str(work))
            by = {os.path.basename(r["path"]): r for r in rows}
            self.assertIn("auto-pick", by["pg6pack"]["refs"])
            self.assertEqual(by["pg6pack"]["safe"], "NO (in use)")
            self.assertEqual(by["pg6clone"]["safe"], "NO (git clone)")


class RunHistoryBootCompareFaultReportTests(unittest.TestCase):
    def test_run_history_since_skips_old_json_and_caches_prebuilt_and_sanitizes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            b = root / "pg6build"
            b.mkdir()
            (b / "prebuilt.json").write_text(json.dumps({"commit": "1234567890abcdef"}), encoding="utf-8")
            # Old run with invalid JSON: must be skipped by mtime BEFORE bs.load() is called
            old_dir = b / "runs" / "old_bad"
            old_dir.mkdir(parents=True)
            old_rep = old_dir / "boot-report.json"
            old_rep.write_text("{corrupt json", encoding="utf-8")
            os.utime(old_rep, (100, 100))

            # Three fresh runs sharing the same build dir: prebuilt.json should be read only once
            for idx in range(3):
                rdir = b / "runs" / f"r{idx}"
                rdir.mkdir(parents=True)
                rep = {
                    "run": {"preset": "smoke"},
                    "status": r"error at C:\Users\alice\secret\game.exe",
                    "elapsed_ms": 1000,
                    "milestones": [{"milestone": "FIRST_PRESENT"}],
                }
                rp = rdir / "boot-report.json"
                rp.write_text(json.dumps(rep), encoding="utf-8")
                os.utime(rp, (2000 + idx * 10, 2000 + idx * 10))

            pairs = rh.discover([root], "pg6*", None)
            with mock.patch.object(rh, "_read_json", wraps=rh._read_json) as read_spy, \
                 mock.patch.object(bs, "load", wraps=bs.load) as load_spy:
                rows = rh.collect(pairs, since=1500)
            self.assertEqual(len(rows), 3)
            self.assertEqual(load_spy.call_count, 3)  # old_bad was never parsed!
            self.assertEqual(read_spy.call_count, 1)  # prebuilt.json read once, command.json skipped!
            self.assertEqual([r["commit"] for r in rows], ["1234567890"] * 3)
            for r in rows:
                self.assertNotIn("alice", r["ended"])
                self.assertIn("<path>", r["ended"])

    def test_run_history_group_by_commit_interleaved_presets(self):
        rows = [
            {"time": "t1", "_t": 1, "preset": "a", "commit": "c1", "_fault": False, "_draws": 100,
             "fps_p50": 60.0, "fps_p5": 50.0, "gpu_errors": 0, "pack_misses": 0, "underruns": 0, "private_peak_mib": 100.0},
            {"time": "t2", "_t": 2, "preset": "b", "commit": "c1", "_fault": False, "_draws": 50,
             "fps_p50": 30.0, "fps_p5": 25.0, "gpu_errors": 0, "pack_misses": 0, "underruns": 0, "private_peak_mib": 100.0},
            {"time": "t3", "_t": 3, "preset": "a", "commit": "c2", "_fault": False, "_draws": 100,
             "fps_p50": 40.0, "fps_p5": 35.0, "gpu_errors": 0, "pack_misses": 0, "underruns": 0, "private_peak_mib": 100.0},
            {"time": "t4", "_t": 4, "preset": "b", "commit": "c2", "_fault": False, "_draws": 50,
             "fps_p50": 45.0, "fps_p5": 40.0, "gpu_errors": 0, "pack_misses": 0, "underruns": 0, "private_peak_mib": 100.0},
        ]
        groups = rh.group_by_commit(rows)
        by_key = {(g["preset"], g["commit"]): g["change"] for g in groups}
        self.assertTrue(by_key[("a", "c2")].startswith("REGRESSION"))
        self.assertTrue(by_key[("b", "c2")].startswith("improved"))
        self.assertEqual([(g["preset"], g["commit"]) for g in rh.regressions(groups)], [("a", "c2")])

    def test_boot_compare_single_pass_parity_and_sanitized_stderr(self):
        samples = [
            {"wall_ms": 100, "draws": 0},
            {"wall_ms": 120, "draws": 200},
            {"wall_ms": 150, "draws": 200},
            {"wall_ms": 200, "draws": 200},
            {"wall_ms": 300, "draws": 200},
        ]
        rep = {"present_samples": samples, "present_samples_total": len(samples)}
        fms = bc.frame_ms(rep, 100, 999, None)
        self.assertEqual(fms, [20.0, 30.0, 50.0, 100.0])
        # Verify _percentile_sorted matches bs.percentile bit-for-bit
        sv = sorted(fms)
        self.assertEqual(bc._percentile_sorted(sv, 0.5), bs.percentile(fms, 0.5))
        self.assertEqual(bc._percentile_sorted(sv, 0.9), bs.percentile(fms, 0.9))
        # Malformed sample after cutoff still returns None
        bad = {"present_samples": samples + [{"wall_ms": 999}], "present_samples_total": 6}
        self.assertIsNone(bc.frame_ms(bad, 100, 999, 250))

        # Verify stderr error redacts local paths / usernames
        with tempfile.TemporaryDirectory() as d:
            secret_missing = Path(d) / "Users" / "alice" / "nope.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = bc.main([str(secret_missing), str(secret_missing)])
            self.assertEqual(rc, 2)
            self.assertNotIn("alice", err.getvalue())

    def test_fault_report_reentrant_streaming_log_and_sanitization(self):
        rep = {
            "status": "Fault",
            "phase": "entry",
            "message": r"failed loading C:\Users\alice\game\x.exe from /home/bob/data",
            "fault_record": {
                "kind": "trap",
                "code_miss": False,
                "thread": 1,
                "elapsed_ms": 500,
                "rip": "0x140001020",
                "target": "0x140001020",
                "detail": "0x0",
                "call_stack": {"method": "none", "frames": []},
                "recent_entries": [],
            },
        }
        # Re-entrancy: passing syms on call 1 must NOT leak into call 2 with syms=None
        from tests.test_fault_report import synthetic_pe
        syms = gs.PeSymbols(synthetic_pe(), "game.exe")
        out_with = fr.render(rep, 4, syms)
        out_without = fr.render(rep, 4, None)
        self.assertIn("export Exported", out_with)
        self.assertNotIn("export Exported", out_without)
        # Path sanitization in message
        self.assertNotIn("alice", out_without)
        self.assertNotIn("bob", out_without)
        self.assertEqual(out_without.count("<path>"), 2)

        # CLI streaming --log finds unimplemented slot line amidst noise, and unreadable --log keeps HARD_STOPS
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            rep_path = dp / "rep.json"
            rep_path.write_text(json.dumps(rep), encoding="utf-8")
            log_path = dp / "boot.log"
            with log_path.open("w", encoding="utf-8") as lf:
                for i in range(500):
                    lf.write(f"info line {i}\n")
                lf.write("com bridge: unimplemented XSystem {12345678-1234-1234-1234-123456789ABC} slot 5 (XSystemGetAppSpecificDeviceId) called\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = fr.main([str(rep_path), "--log", str(log_path)])
            self.assertEqual(rc, 0)
            self.assertIn("XSystem {12345678-1234-1234-1234-123456789ABC} slot 5", out.getvalue())

            # Missing report error must sanitize host path on stderr
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = fr.main([str(dp / "missing.json")])
            self.assertEqual(rc, 2)
            self.assertNotIn(str(dp), err.getvalue())


if __name__ == "__main__":
    unittest.main()

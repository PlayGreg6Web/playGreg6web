import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import prebuilt_dawn as pd  # noqa: E402

POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def fake_sdk(root: Path, version: str = "10.0.26100.0", libs: bool = True) -> Path:
    (root / "Include" / version / "um").mkdir(parents=True)
    (root / "Include" / version / "um" / "d3d12.h").write_text("//", encoding="utf-8")
    if libs:
        (root / "ucrt" / "x64").mkdir(parents=True)
        (root / "um" / "x64").mkdir(parents=True)
    return root


class ResolveTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.repo = self.tmp / "repo"
        (self.repo / "third_party" / "dawn").mkdir(parents=True)
        for n in ("0001-a.patch", "0002-b.patch"):
            (self.repo / "third_party" / "dawn" / n).write_text("x", encoding="utf-8")
        (self.repo / "runtime").mkdir()
        (self.repo / "runtime" / "CMakeLists.txt").write_text('set(_pg6_dawn_commit "%s")\n' % ("ab" * 20), encoding="utf-8")
        self.local = self.tmp / "local"
        self.env = {"LOCALAPPDATA": str(self.local), "ProgramFiles(x86)": str(self.tmp / "pf86"), "ProgramFiles": str(self.tmp / "pf")}

    def resolve(self, **kw):
        return pd.resolve(self.repo, kw.pop("env", self.env), windows=kw.pop("windows", True), **kw)

    def test_stock_flag_wins_even_with_sdk(self) -> None:
        fake_sdk(self.tmp / "pf86" / "Windows Kits" / "10")
        r = self.resolve(stock=True)
        self.assertEqual((r["mode"], r["reason"], r["cmake_args_add"], r["patches"]), ("stock", "-StockDawn", [], []))

    def test_system_sdk_selects_patched(self) -> None:
        fake_sdk(self.tmp / "pf86" / "Windows Kits" / "10", libs=False)
        r = self.resolve()
        self.assertEqual(r["mode"], "patched")
        self.assertEqual(r["cmake_args_add"], ["-DPLAYGTA6_DAWN_PATCHED=ON"])
        self.assertIsNone(r["winsdk_dir"])
        self.assertEqual(r["patches"], ["0001-a.patch", "0002-b.patch"])
        self.assertEqual(r["dawn_commit"], "ab" * 20)
        self.assertIn("system install", r["reason"])

    def test_old_system_sdk_is_not_enough(self) -> None:
        fake_sdk(self.tmp / "pf86" / "Windows Kits" / "10", "10.0.22621.0")
        r = self.resolve()
        self.assertEqual((r["mode"], r["fetch_needed"]), ("stock", True))
        self.assertIn("no Windows SDK >= 10.0.26100", r["reason"])
        self.assertEqual(r["cmake_args_add"], [])

    def test_env_dir_accepts_fetch_folder_layouts(self) -> None:
        for sub in ("", "sdk", "sdk/c"):
            d = self.tmp / ("e" + sub.replace("/", "_"))
            fake_sdk(d / sub if sub else d)
            r = self.resolve(env=dict(self.env, PLAYGTA6_WINSDK_DIR=str(d)))
            self.assertEqual(r["mode"], "patched", sub)
            self.assertTrue(r["winsdk_dir"], sub)
            self.assertIn("PLAYGTA6_WINSDK_DIR", r["sdk_source"])

    def test_bad_env_dir_is_reported_then_falls_back(self) -> None:
        bad = self.tmp / "bad"
        fake_sdk(bad, "10.0.22621.0")
        r = self.resolve(env=dict(self.env, PLAYGTA6_WINSDK_DIR=str(bad)))
        self.assertEqual(r["mode"], "stock")
        self.assertIn("PLAYGTA6_WINSDK_DIR=", r["reason"])
        fake_sdk(self.tmp / "pf" / "Windows Kits" / "10")  # a system SDK rescues it
        self.assertEqual(self.resolve(env=dict(self.env, PLAYGTA6_WINSDK_DIR=str(bad)))["mode"], "patched")

    def test_default_fetch_folder_is_found(self) -> None:
        fake_sdk(pd.default_fetch_dir(self.env) / "sdk")
        r = self.resolve()
        self.assertEqual(r["mode"], "patched")
        self.assertEqual(Path(r["winsdk_dir"]), pd.default_fetch_dir(self.env) / "sdk")

    def test_missing_sdk_means_stock_with_fetch_offer(self) -> None:
        r = self.resolve()
        self.assertEqual((r["mode"], r["fetch_needed"]), ("stock", True))
        self.assertEqual(Path(r["fetch_dir"]), self.local / "playgta6" / "winsdk-26100")

    def test_not_windows_and_no_patches_are_stock(self) -> None:
        self.assertEqual(self.resolve(windows=False)["mode"], "stock")
        for p in (self.repo / "third_party" / "dawn").glob("*.patch"):
            p.unlink()
        fake_sdk(self.tmp / "pf86" / "Windows Kits" / "10")
        r = self.resolve()
        self.assertEqual((r["mode"], r["fetch_needed"]), ("stock", False))

    def test_explicit_cmake_args(self) -> None:
        on = dict(self.env, PLAYGTA6_CMAKE_ARGS="-DFOO=1 -DPLAYGTA6_DAWN_PATCHED=ON")
        r = self.resolve(env=on)  # no SDK: respected, not silently downgraded
        self.assertEqual((r["mode"], r["cmake_args_add"]), ("patched", []))
        self.assertEqual(self.resolve(env=on, stock=True)["cmake_args_add"], ["-DPLAYGTA6_DAWN_PATCHED=OFF"])
        fake_sdk(self.tmp / "pf86" / "Windows Kits" / "10")
        off = dict(self.env, PLAYGTA6_CMAKE_ARGS="-DPLAYGTA6_DAWN_PATCHED=OFF")
        r = self.resolve(env=off)
        self.assertEqual((r["mode"], r["cmake_args_add"]), ("stock", []))
        self.assertIn("PLAYGTA6_DAWN_PATCHED=OFF", r["reason"])


class StampTests(unittest.TestCase):
    def test_stamp_records_patched_and_stock(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "program" / "native" / "bin").mkdir(parents=True)
            (d / "prebuilt.json").write_text(json.dumps({"commit": "c"}), encoding="utf-8")
            bi = d / "program" / "native" / "bin" / "build-info.json"
            bi.write_text(json.dumps({"executor": True}), encoding="utf-8")
            res = {"mode": "patched", "patches": ["0001-a.patch"], "dawn_commit": "ab" * 20, "sdk_version": "10.0.26100.0",
                   "sdk_source": "system install", "reason": "Windows SDK 10.0.26100.0 (system install)"}
            self.assertEqual(len(pd.stamp(res, d)), 2)
            for f in (d / "prebuilt.json", bi):
                dawn = json.loads(f.read_text(encoding="utf-8"))["dawn"]
                self.assertTrue(dawn["patched"])
                self.assertEqual(dawn["patches"], ["0001-a.patch"])
            self.assertEqual(json.loads(bi.read_text(encoding="utf-8"))["executor"], True)
            pd.stamp({"mode": "stock", "patches": [], "reason": "-StockDawn"}, d)
            dawn = json.loads(bi.read_text(encoding="utf-8"))["dawn"]
            self.assertFalse(dawn["patched"])
            self.assertEqual(pd.describe(dawn), "stock (-StockDawn)")


@unittest.skipUnless(POWERSHELL and os.name == "nt", "needs Windows PowerShell")
class UpdatePrebuiltDryRunTests(unittest.TestCase):
    def run_script(self, *args: str, with_sdk: bool = False) -> str:
        with tempfile.TemporaryDirectory() as t:
            e = {k: v for k, v in os.environ.items() if k not in ("PLAYGTA6_WINSDK_DIR", "PLAYGTA6_CMAKE_ARGS")}
            e.update({"PLAYGTA6_EXE": "C:\\fake\\game.exe", "GTA6_GAME_DIR": "C:\\fake\\pkg", "LOCALAPPDATA": str(Path(t) / "la"),
                      "ProgramFiles(x86)": str(Path(t) / "none"), "ProgramFiles": str(Path(t) / "none")})
            if with_sdk:
                e["PLAYGTA6_WINSDK_DIR"] = str(fake_sdk(Path(t) / "sdk"))
            r = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                                str(REPO_ROOT / "tools" / "update_prebuilt.ps1"), "-DryRun", "-Dir", str(Path(t) / "pb"), *args],
                               capture_output=True, text=True, env=e, timeout=90, cwd=t)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            return r.stdout

    def test_default_without_sdk_logs_stock_fallback(self) -> None:
        out = self.run_script()
        self.assertIn("WARNING: building STOCK Dawn", out)
        self.assertIn("fetch_winsdk_nuget.py", out)
        self.assertIn("[dry-run] dawn: stock", out)

    def test_default_with_sdk_is_patched(self) -> None:
        out = self.run_script(with_sdk=True)
        self.assertIn("Dawn: PATCHED", out)
        self.assertIn("adds to PLAYGTA6_CMAKE_ARGS: -DPLAYGTA6_DAWN_PATCHED=ON", out)
        self.assertIn("PLAYGTA6_WINSDK_DIR=", out)
        self.assertNotIn("WARNING", out)

    def test_stock_dawn_switch(self) -> None:
        out = self.run_script("-StockDawn", with_sdk=True)
        self.assertIn("Dawn: stock (-StockDawn)", out)
        self.assertNotIn("PATCHED", out)
        self.assertNotIn("WARNING", out)


if __name__ == "__main__":
    unittest.main()

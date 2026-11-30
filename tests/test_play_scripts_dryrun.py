import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


@unittest.skipUnless(POWERSHELL and os.name == "nt", "needs Windows PowerShell")
class PlayScriptsDryRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        (self.tmp / "prebuilt.json").write_text(json.dumps({"commit": "0" * 40, "built_at": "x"}), encoding="utf-8")
        self.pack = self.tmp / "x.wgsl.pack"
        self.pack.write_bytes(b"x")
        staged = self.tmp / "build" / "staged-shaders"
        staged.mkdir(parents=True)
        (staged / "s.pack").write_bytes(b"x")

    def run_script(self, name: str, *args: str, **env: str) -> str:
        e = dict(os.environ, PLAYGTA6_EXE="C:\fake\game.exe", GTA6_GAME_DIR="C:\fake\pkg", **env)
        r = subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
             str(REPO_ROOT / "tools" / name), "-DryRun", *args],
            capture_output=True, text=True, env=e, timeout=180, cwd=str(self.tmp),
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def test_play_native_prebuilt(self) -> None:
        out = self.run_script("play_native.ps1", "-Prebuilt", "-Name", "dry1", "-ShaderPack", str(self.pack),
                              "-InputScript", "menu-flow", PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("prebuilt_stale.py --prebuilt", out)
        self.assertIn("python tools/run_native_boot.py --preset menu-flow --name dry1 --play", out)
        self.assertIn("--trust-build", out)
        self.assertIn(f"--build-dir {self.tmp}", out)
        self.assertIn(f"--shader-pack {self.pack}", out)

    def test_play_native_input_script_then_host_input(self) -> None:
        base = ("-Prebuilt", "-Name", "dry4", "-ShaderPack", str(self.pack))
        out = self.run_script("play_native.ps1", *base, "-InputScript", "menu-to-ingame",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("--preset menu-to-ingame", out)
        self.assertIn("script menu-to-ingame first, then host input (keyboard/pad) takes over", out)
        out = self.run_script("play_native.ps1", *base, PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("--preset long", out)
        self.assertIn("host input (keyboard/pad) only", out)

    def test_play_native_extra_args_single_string(self) -> None:
        # `powershell -File ... -ExtraArgs 'a','b'` delivers one string "a,b"; it must still become two args.
        base = ("-Prebuilt", "-Name", "dry3", "-ShaderPack", str(self.pack))
        for raw in ("--screenshot-at,600,1200", "--screenshot-at 600,1200", "--screenshot-at '600,1200'"):
            out = self.run_script("play_native.ps1", *base, "-ExtraArgs", raw, PLAYGTA6_PREBUILT_DIR=str(self.tmp))
            self.assertIn("-- --screenshot-at 600,1200", out, raw)
        out = self.run_script("play_native.ps1", *base, "-ExtraArgs", "--overlay,--show-target",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertIn("-- --overlay --show-target", out)
        out = self.run_script("play_native.ps1", *base, "-ExtraArgs", "--overlay", PLAYGTA6_PREBUILT_DIR=str(self.tmp))
        self.assertTrue(out.rstrip().endswith("-- --overlay"), out)

    def test_play_native_prebuilt_run_dir_and_input_script(self) -> None:
        la = self.tmp / "la"
        out = self.run_script("play_native.ps1", "-Prebuilt", "-Name", "dry3", "-ShaderPack", str(self.pack),
                              "-InputScript", "menu-to-ingame", "-SafeSkips", "-ExtraArgs", "--overlay",
                              PLAYGTA6_PREBUILT_DIR=str(self.tmp), LOCALAPPDATA=str(la))
        self.assertIn(f"[dry-run] run dir: {la / 'playgta6' / 'runs' / self.tmp.name / 'dry3'}", out)
        self.assertIn("--preset menu-to-ingame --name dry3 --play", out)
        self.assertIn("-- --skip-shader 0x694fe11e60e62233", out)
        self.assertIn("--overlay", out)

    def test_play_local_prebuilt(self) -> None:
        out = self.run_script("play_local.ps1", "-Prebuilt", "-Name", "dry2", "-PrebuiltDir", str(self.tmp))
        self.assertIn("prebuilt_stale.py --prebuilt", out)
        self.assertIn("--web", out)
        self.assertIn("python tools/run_browser_boot.py --preset long --name dry2 --headed", out)
        self.assertIn("--trust-build", out)
        self.assertIn("--input-script calibration-skip", out)
        self.assertIn("s.pack", out)


    def test_update_prebuilt_smoke_plan(self) -> None:
        out = self.run_script("update_prebuilt.ps1", "-Dir", str(self.tmp / "pb"))
        self.assertIn("prebuilt_smoke.py", out)
        self.assertIn("--live-executor", out)
        self.assertIn("--name prebuilt-smoke-<yyyyMMdd-HHmmss>-<commit>", out)
        self.assertIn("--expect-name", out)
        out = self.run_script("update_prebuilt.ps1", "-Dir", str(self.tmp / "pb"), "-SkipSmoke")
        self.assertIn("skipped (-SkipSmoke)", out)

if __name__ == "__main__":
    unittest.main()

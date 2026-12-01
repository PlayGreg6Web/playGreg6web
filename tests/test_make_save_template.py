import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import make_save_template as mst  # noqa: E402


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def make_save(root: Path) -> Path:
    save = root / "save"
    write(save / "cfg" / "local" / "c-main" / "b-data", b"payload-1")
    write(save / "cfg" / "local" / "c-main" / ".display-name", b"Main")
    write(save / "cfg" / "local" / "c-opts" / "b-settings", b"payload-2")
    return save


class MakeSaveTemplateTests(unittest.TestCase):
    def run_main(self, *argv, env=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = mst.main(list(argv), env=env or {})
        return code, out.getvalue(), err.getvalue()

    def test_snapshot_is_a_verbatim_copy_and_leaves_the_source_alone(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save = make_save(root)
            before = mst.summarize(save)
            code, out, err = self.run_main("--from", str(save), "--out", str(root / "tpl"))
            self.assertEqual(code, 0, err)
            info = json.loads(out)
            self.assertEqual((info["files"], info["containers"]), (3, 2))
            self.assertEqual(mst.summarize(root / "tpl"), before)
            self.assertEqual(mst.summarize(save), before)
            self.assertEqual((root / "tpl" / "cfg" / "local" / "c-opts" / "b-settings").read_bytes(), b"payload-2")
            self.assertEqual([p.name for p in root.iterdir() if ".tmp-" in p.name], [])

    def test_skips_crash_recovery_temporaries(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save = make_save(root)
            write(save / "cfg" / "local" / ".new-c-main-1" / "b-data", b"half")
            write(save / "cfg" / "local" / "c-main" / ".new-b-data", b"half")
            self.assertEqual(self.run_main("--from", str(save), "--out", str(root / "tpl"))[0], 0)
            names = sorted(p.relative_to(root / "tpl").as_posix() for p in (root / "tpl").rglob("*") if p.is_file())
            self.assertEqual(names, ["cfg/local/c-main/.display-name", "cfg/local/c-main/b-data",
                                     "cfg/local/c-opts/b-settings"])

    def test_refuses_a_source_without_a_container_blob(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write(root / "save" / "cfg" / "readme.txt", b"x")
            code, _out, err = self.run_main("--from", str(root / "save"), "--out", str(root / "tpl"))
            self.assertEqual(code, 2)
            self.assertIn("no container blob", err)
            self.assertFalse((root / "tpl").exists())
            code, _out, err = self.run_main("--from", str(root / "missing"), "--out", str(root / "tpl"))
            self.assertEqual((code, "not found" in err), (2, True))

    def test_existing_template_needs_force(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save = make_save(root)
            self.assertEqual(self.run_main("--from", str(save), "--out", str(root / "tpl"))[0], 0)
            code, _out, err = self.run_main("--from", str(save), "--out", str(root / "tpl"))
            self.assertEqual((code, "--force" in err), (2, True))
            write(save / "cfg" / "local" / "c-main" / "b-data", b"newer")
            self.assertEqual(self.run_main("--from", str(save), "--out", str(root / "tpl"), "--force")[0], 0)
            self.assertEqual((root / "tpl" / "cfg" / "local" / "c-main" / "b-data").read_bytes(), b"newer")

    def test_source_and_template_must_be_separate(self):
        with tempfile.TemporaryDirectory() as d:
            save = make_save(Path(d))
            self.assertEqual(self.run_main("--from", str(save), "--out", str(save / "tpl"))[0], 2)
            self.assertEqual(self.run_main("--from", str(save), "--out", str(save))[0], 2)

    def test_run_directory_and_env_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save = make_save(root)
            run = root / "run"
            write(run / "command.json",
                  json.dumps({"command": ["h.exe", "--save-dir", str(save), "--max-ms", "5"]}).encode())
            code, out, err = self.run_main("--run", str(run), env={mst.SAVE_TEMPLATE_ENV: str(root / "tpl")})
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["source"], str(save))
            # a run without --save-dir names no source
            write(run / "command.json", json.dumps({"command": ["h.exe"]}).encode())
            code, _out, err = self.run_main("--run", str(run), "--out", str(root / "tpl2"))
            self.assertEqual((code, "--from" in err), (2, True))
            # without --out and the env variable there is no destination
            code, _out, err = self.run_main("--from", str(save))
            self.assertEqual((code, "no destination" in err), (2, True))

    def test_default_source_is_the_persistent_play_save_dir(self):
        self.assertEqual(mst.default_save_root({mst.SAVE_DIR_ENV: "S"}), Path("S"))
        self.assertEqual(mst.default_save_root({"LOCALAPPDATA": "L"}), Path("L") / "playgta6" / "saves")

    def test_validate_template(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(mst.TemplateError):
                mst.validate_template(root / "none")
            self.assertEqual(mst.validate_template(make_save(root))["containers"], 2)


if __name__ == "__main__":
    unittest.main()

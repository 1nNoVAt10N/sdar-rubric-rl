"""Run with python3 -B -m unittest discover -s tests. No GPU, network or downloaded data."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "training")]
from assets import install, sha, unpack
from pack import pack
from worker import assignment, process


class Offline(unittest.TestCase):
    def test_examples(self):
        for task in ("cnk12", "countdown", "kodcode"):
            with self.subTest(task=task):
                result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/score.py"), task, "--explain"],
                                        capture_output=True, text=True, check=True, timeout=30)
                expected = json.loads((ROOT / "rubrics" / task / "example/results.json").read_bytes())
                self.assertEqual(json.loads(result.stdout), expected)
                self.assertIn("api attempts 0", result.stderr)

    def test_mix_endpoints(self):
        rules = assignment("math_mix")
        for c, p, s in ((0, 0, -0.15), (0, 1, 0.55), (1, 0, 0.45), (1, 1, 1)):
            self.assertAlmostEqual(rules.mixed_reward(c, p)["score"], s)
        ratings = dict.fromkeys(rules.JUDGE_KEYS)
        ratings["D02"] = 3
        self.assertAlmostEqual(rules.process_score(ratings, rules.package()["weights"]), 0.75)
        with self.assertRaises(ValueError):
            rules.process_score(dict(ratings, D01=4), rules.package()["weights"])

    def test_worker_rejects_gold(self):
        for name in ("gsm8k_r004", "math_r004", "math_mix"):
            rules = assignment(name)
            job = dict(step=1, version=rules.VERSION, items=[dict(question="1+1?", answer="2", gold="2")])
            with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "public"):
                process(rules, job, Path(tmp))

    def test_download_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "src"
            src.mkdir()
            (src / "example.json").write_text("{}")
            archive = folder / "demo.zip"
            meta = pack(src, archive)
            manifest = dict(packages=dict(demo=meta))
            install(manifest, "demo", folder / "dest", folder)
            install(manifest, "demo", folder / "dest", folder)
            (folder / "dest/demo/example.json").write_text("changed")
            with self.assertRaises(ValueError):
                install(manifest, "demo", folder / "dest", folder)
            archive.write_bytes(archive.read_bytes() + b"extra")
            with self.assertRaises(ValueError):
                install(manifest, "demo", folder / "other", folder)
            self.assertFalse((folder / "other/demo").exists())

    def test_unsafe_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("../x", "/absolute", "a/../x", "C:/x", "a\\b", "symlink"):
                archive = folder / "test.zip"
                item = zipfile.ZipInfo(name)
                if name == "symlink":
                    item.external_attr = (stat.S_IFLNK | 0o777) << 16
                with zipfile.ZipFile(archive, "w") as z:
                    z.writestr(item, b"a")
                meta = dict(bytes=archive.stat().st_size, sha256=sha(archive), files=1, unpacked=1)
                with self.assertRaisesRegex(ValueError, "Unsafe member"):
                    unpack(archive, folder / "out", meta)


if __name__ == "__main__":
    unittest.main()

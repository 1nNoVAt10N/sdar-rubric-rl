"""Rebuild a single-task rubric from a released panel, with sealed replay or explicit live mode."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("cnk12", "countdown", "kodcode")


def read(path):
    return json.loads(path.read_bytes())


def invoke(folder, script, flags):
    env = dict(os.environ)
    if "--live" not in flags:
        env.pop("MISTRAL_API_KEY", None)
    subprocess.run([sys.executable, "-B", script + ".py", *flags], cwd=folder, check=True, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--assets", type=Path, default=ROOT/"assets")
    ap.add_argument("--out", type=Path, help="New run directory. Outputs appear under its task subdirectory.")
    ap.add_argument("--live", action="store_true", help="Regenerate candidates using external API calls, with no recorded scores")
    ap.add_argument("--workers", type=int, choices=range(1,17), default=8)
    ap.add_argument("--resume", action="store_true", help="Continue an interrupted run with its original inputs")
    ap.add_argument("--selection-only", action="store_true", help="Skip post-selection validation")
    args = ap.parse_args()
    task = args.task
    mode = "live" if args.live else "replay"
    samples = args.assets.resolve() / (task+"-samples")
    cache = args.assets.resolve() / (task+"-replay")
    job = args.out.resolve() if args.out else ROOT/"work"/(task+"-"+mode)
    home = job/task
    info = {"task":task,"mode":mode}
    if args.live and not os.getenv("MISTRAL_API_KEY"):
        ap.error("Set MISTRAL_API_KEY in the process environment for --live. Do not put keys in code.")
    if args.resume:
        if not (job/"job.json").is_file() or read(job/"job.json") != info:
            ap.error("Resume requires the original task and mode")
    else:
        if job.exists():
            ap.error(f"{job} already exists. Choose --out or use --resume.")
        needed = [task+"-samples"] + ([] if args.live else [task+"-replay"])
        if not (samples/"inputs/manifest.json").exists() or not args.live and not (cache/"runs").is_dir():
            ap.error("Fetch the panels first: python scripts/assets.py " + " ".join(needed))
        job.mkdir(parents=True, exist_ok=False)
        shutil.copytree(ROOT/"workflows"/task, home, ignore=shutil.ignore_patterns("__pycache__","*.pyc","runs","reports","artifacts","inputs"))
        shutil.copytree(samples/"inputs", home/"inputs")
        if task=="countdown":
            shutil.copytree(samples/"source", job/"sdar4_b4_formal_20261224/sets/countdown")
        if not args.live:
            shutil.copytree(cache/"runs", home/"runs")
        (job/"job.json").write_text(json.dumps(info),encoding="utf-8")
    flags = ["--workers",str(args.workers)] + (["--live"] if args.live else [])
    invoke(home, "experiment", flags)
    invoke(home, "transcript", [])
    if not args.selection_only:
        invoke(home, "validate", flags)
    result = read(home/"reports/selection.json")
    if not args.live:
        for key in ["selection"] + ([] if args.selection_only else ["validation"]):
            if read(home/f"reports/{key}.json") != read(cache/f"expected/{key}.json"):
                raise RuntimeError(f"Replayed {key} differs from the archived run")
        if read(home/"artifacts/rubric.json") != read(ROOT/"rubrics"/task/"artifacts/rubric.json"):
            raise RuntimeError("Replayed rubric differs from the published rubric")
    print(f"{task} {mode} selected {result['selected']}: {home/'artifacts/rubric.json'}")


if __name__ == "__main__":
    main()

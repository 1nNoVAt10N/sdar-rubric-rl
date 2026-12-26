"""Score complete answers with a frozen, task-specific judge. Offline by default."""
import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("cnk12", "countdown", "kodcode"))
    cli.add_argument("input", nargs="?", help="JSON object/array or - to read stdin. Omit for offline examples.")
    cli.add_argument("--live", action="store_true", help="Send uncached submissions to the configured API")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--explain", action="store_true")
    opts = cli.parse_args()
    task = opts.task
    sys.path.insert(0, str(ROOT / "workflows" / task))
    from common import read, lock, digest, require
    from judge import infer, check_package
    from transport import Service
    base = ROOT / "rubrics" / task
    pkg = read(base / "artifacts/rubric.json")
    check_package(pkg)
    require(digest(pkg) == read(ROOT / "rubrics/index.json")[task]["sha256"], "Unexpected rubric")
    example = opts.input is None
    if example and (opts.live or opts.cache):
        cli.error("For live scoring or a custom cache, provide an input file explicitly.")
    values = json.load(sys.stdin) if opts.input == "-" else read(Path(opts.input) if not example else base / "example/answers.json")
    one = isinstance(values, dict)
    with contextlib.ExitStack() as stack:
        if example:
            import shutil
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            cache = tmp / "cache"
            shutil.copytree(base / "example/cache", cache)
        else:
            cache = opts.cache or ROOT / "work/score" / task
        with lock(cache), contextlib.redirect_stdout(sys.stderr):
            api = Service(opts.live, 6, timeout=70, attempts=1)
            result = infer(api, pkg, cache, [values] if one else values, explain=example or opts.explain)
        if example:
            require(result == read(base / "example/results.json") and api.calls == 0, "Offline example mismatch")
            if not opts.explain:
                result = [{k: v for k,v in row.items() if k in {"version","ratings","score"}} for row in result]
        print(json.dumps(result[0] if one else result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

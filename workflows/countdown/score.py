"""Score a single response (object) or several independent responses (array). Local cache by default."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

from common import ROOT, digest, lock, read, require, sha
from judge import check_package, infer
from transport import Service


def load_selected():
    model = read(ROOT / "artifacts/rubric.json")
    if (ROOT / "MANIFEST.json").exists():
        m = read(ROOT / "MANIFEST.json")
        for k, v in m["files"].items():
            require(sha(ROOT / k) == v, "Package file changed: " + k)
        approved = m["version"]
    else:
        approved = read(ROOT / "reports/selection.json")["package"]
    check_package(model)
    require(approved == digest(model), "Version mismatch")
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="JSON path or - for stdin")
    ap.add_argument("--cache", type=Path, default=Path("score_cache"))
    ap.add_argument(
        "--live", action="store_true", help="Request one judge result for each uncached item"
    )
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    data = read(Path(args.input)) if args.input != "-" else json.load(sys.stdin)
    one = isinstance(data, dict)
    pkg = load_selected()
    with lock(args.cache), contextlib.redirect_stdout(sys.stderr):
        api = Service(args.live, args.workers, timeout=70, attempts=1)
        results = infer(api, pkg, args.cache, [data] if one else data, explain=args.explain)
    print(json.dumps(results[0] if one else results, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

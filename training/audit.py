"""Verify the final four-rank d1 audit, rolling state and exported LoRA adapters. Read-only."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

from prepare import check, read, verify_files


def audit(home):
    from safetensors import safe_open
    job = read(home / "job.json")
    run = home / "runs/train"
    target = job["updates"]
    recovery = (run / "recovery/latest").read_text().strip()
    match = re.fullmatch(r"rollout-(\d+)-u(\d+)-\d+", recovery)
    check(match and int(match.group(2)) == target, "Committed state is not at the requested update")
    saved = run / "recovery" / recovery
    files = read(saved / "manifest.json")
    check(set(files) == {"actor.pt", "driver.pt", *(f"rng-{i}.pt" for i in range(4))},
          "Incomplete recovery")
    verify_files(saved, files)
    records = [[json.loads(line) for line in (run / f"audit/optimizer-rank{i}.jsonl").read_text().splitlines()]
               for i in range(4)]
    check(all(a == records[0] for a in records), "Optimizer ranks disagree")
    check([r["update"] for r in records[0]] == list(range(1, target + 1)), "Non-contiguous optimizer updates")
    check(any(r["actor/d1_probe_changed"] > 0 for r in records[0]), "Adapter probe never changed")
    views = defaultdict(list)
    for r in records[0]:
        check(math.isfinite(r["grad_norm"]) and math.isfinite(r["actor/d1_probe_max_delta"]), "Nonfinite audit")
        views[r["rollout"]].append(r["view"])
    check(all(v == sorted(set(v)) and min(v) >= 1 and max(v) <= 4 for v in views.values()), "Bad mask view")
    steps = sorted({*range(500, target + 1, 500), target})
    for n in steps:
        folder = run / f"adapters/checkpoint-{n}"
        cfg = read(folder / "adapter_config.json")
        check(cfg["r"] == 128 and cfg["lora_alpha"] == 64, "Wrong LoRA config")
        with safe_open(str(folder / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
            check(len(f.keys()) == 504, "Incomplete adapter")
    return dict(recipe=job["recipe"], updates=target, ranks=4, rollouts=int(match.group(1)), adapters=steps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    print(json.dumps(audit(ap.parse_args().work.resolve()), indent=2))

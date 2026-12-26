"""Recompute the first 96 terminal rewards per recipe from real completions, with zero API calls."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from prepare import HERE, ROOT, RECIPES, check, read, verify_files
import worker

sys.path.insert(0, str(HERE / "shared/d1"))
from math_reward import compute_score


def samples(recipe, assets):
    dataset = recipe.split("_")[0]
    data = assets / ("train-" + dataset)
    verify_files(data, read(HERE / "checksums" / (dataset + ".json")))
    labels = {v["prompt_sha"]: v for v in read(data / "inputs/train_gold.json")}
    contract = read(data / "inputs/data.json")["task_contract"]
    src = assets / "training-samples" / (recipe + ".jsonl")
    records = []
    for line in src.read_text().splitlines():
        row = json.loads(line)
        prompt = row["input"].removeprefix("user\n").removesuffix("\nassistant\n")
        check(prompt.startswith(contract + "\n\n"), "Wrong prompt template")
        label = labels[hashlib.sha256(prompt.encode()).hexdigest()]
        item = dict(question=prompt.removeprefix(contract + "\n\n"), answer=row["output"])
        records.append((row, prompt, label, item))
    counts = Counter(r[1] for r in records)
    check(len(counts) == 16 and set(counts.values()) == {6}, "Expected 16 groups of 6")
    return records


def replay(recipe, assets, reverify):
    records = samples(recipe, assets)
    dataset = recipe.split("_")[0]
    if recipe.endswith("_d1"):
        results = [compute_score(dataset, item["answer"], label["gold"]) for _, _, label, item in records]
        for (row, *_), actual in zip(records, results, strict=True):
            check((actual["acc"], actual["format"]) == (row["acc"], row["format"]), "d1 components differ")
        mode = "local correctness + format"
    else:
        rules = worker.assignment(recipe)
        job = dict(version=rules.VERSION, step=1, items=[r[3] for r in records])
        reply = worker.process(rules, job, assets / "training-samples/cache")
        check(reply["calls"] == 0, "Live call during replay")
        mode = f"{reply['cache']} cached judgements"
        if dataset == "math":
            checks = []
            if reverify:
                sys.path.insert(0, str(HERE / "shared/verify"))
                import math_verify_client as verifier
            for row, _, label, item in records:
                if reverify:
                    outcome = verifier.check(item["answer"], label["gold"])
                else:
                    outcome = {"verdict": "yes" if row["D01"] == 4 else "no"}
                checks.append(dict(outcome, item_sha256=rules.digest(item)))
            results = rules.combine(job, reply, checks)["rows"]
            mode += " + " + ("Math-Verify" if reverify else "recorded D01")
        else:
            results = reply["rows"]
        for (row, *_), result in zip(records, results, strict=True):
            check(result["ratings"] == {k: row[k] for k in rules.package()["weights"]}, "Rating mismatch")
            if recipe == "math_mix":
                for field in ("correct", "process", "penalty"):
                    check(math.isclose(row[field], result[field], abs_tol=1e-10), f"{field} mismatch")
    errors = [abs(row["score"] - actual["score"]) for (row, *_), actual in zip(records, results, strict=True)]
    check(max(errors) <= 1e-7, f"{recipe} terminal score mismatch: {max(errors)}")
    print(f"{recipe}: {len(errors)}/96 match, max error {max(errors):.3g}, {mode}, API calls 0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipes", nargs="*", help="Default: all five recipes")
    ap.add_argument("--assets", type=Path, default=ROOT / "assets")
    ap.add_argument("--reverify", action="store_true", help="Recompute MATH D01 with MATH_VERIFY_PYTHON")
    args = ap.parse_args()
    for recipe in args.recipes or RECIPES:
        check(recipe in RECIPES, f"Unknown recipe {recipe}")
        replay(recipe, args.assets.resolve(), args.reverify)

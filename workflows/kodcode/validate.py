"""One blind validation pass for the initial and selected versions, with shared ratings for overlapping diagnostics."""

import argparse
import math
import random
from collections import Counter
from statistics import mean

from common import ROOT, digest, lock, put, read, require, sha
from discovery import RUN
from evaluate import batch, panel, scalar, stats
from experiment import DEST, REPORT, bundle, protocol
from metrics import cw_pairs, h
from transport import Service

SEAL = REPORT / "validation_lock.json"
HOLD = RUN / "assessment"


def lock_plan():
    selection = read(REPORT / "selection.json")
    require(
        selection["protocol"] == digest(protocol()) and read(RUN / "protocol.json") == protocol(),
        "Experiment drift",
    )
    versions = {k: digest(bundle(RUN / k)) for k in dict.fromkeys(["r001", selection["selected"]])}
    require(
        all(selection["versions"][tag] == v for tag,v in versions.items())
        and selection["package"]
        == digest(read(DEST / "rubric.json"))
        == versions[selection["selected"]],
        "Release drift",
    )
    for p in ("validation", "strict"):
        panel(p)
    config = dict(
        selected=selection["selected"],
        selection=digest(selection),
        versions=versions,
        eval_code=sha(ROOT / "validate.py"),
        seed=20261224,
        draws=20000,
    )
    put(SEAL, config)
    return config


def generate(api, tag):
    version = bundle(RUN / tag)
    root = HOLD / tag
    inputs = panel("validation", True)
    ratings = batch(api, root / "all", inputs, version["dimensions"])
    put(root / "seal.json", dict(panel=digest(inputs), rubric=digest(version), ratings=digest(ratings)))
    return ratings


def comparison(rows, old, new, n=20000, seed=20261224):
    def outcome(s, a, b):
        if s[a] is None or s[b] is None:
            return "M"
        return {0: "L", 0.5: "T", 1: "W"}[h(s[a] - s[b])]

    transitions = Counter()
    points = dict(W=1, T=0.5, L=0, M=0)
    delta = []
    for q in rows:
        changes = []
        for a, b in cw_pairs(q):
            u, v = outcome(old, a, b), outcome(new, a, b)
            transitions[u + v] += 1
            changes.append(points[v] - points[u])
        delta.append(mean(changes))
    require(
        abs(mean(delta) - stats(rows, new)["R"] + stats(rows, old)["R"]) < 1e-10,
        "Question weighting mismatch",
    )
    ci = None
    if n:
        rng = random.Random(seed)
        z = sorted(sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(n))
        ci = [z[int(n * 0.025)], z[math.ceil(n * 0.975) - 1]]
    return dict(
        delta=mean(delta),
        ci95=ci,
        transitions=dict(transitions),
        gained=sum(x > 0 for x in delta),
        lost=sum(x < 0 for x in delta),
        unchanged=delta.count(0),
        halves=[mean(s) for s in (delta[: len(delta) // 2], delta[len(delta) // 2 :]) if s],
    )


def inspect(config, records):
    names = list(config["versions"])
    maps = {k: scalar(records[k], bundle(RUN / k)["weights"]) for k in names}
    equal = {
        k: scalar(
            records[k], {i: 1 / len(bundle(RUN / k)["weights"]) for i in bundle(RUN / k)["weights"]}
        )
        for k in names
    }
    results = {}
    panels = {k: panel(k) for k in ("validation", "strict")}
    for k, qs in panels.items():
        result = {}
        for j, tag in enumerate(names):
            row = stats(qs, maps[tag])
            row["equal_R"] = stats(qs, equal[tag])["R"]
            if j:
                row["versus_previous"] = comparison(qs, maps[names[j - 1]], maps[tag], 0)
            row["versus_initial"] = comparison(
                qs,
                maps[names[0]],
                maps[tag],
                config["draws"] if j and k in ("validation", "strict") else 0,
            )
            result[tag] = row
        results[k] = result
        print(
            k,
            [
                (tag, round(v["R"] * 100, 3), v["wins"], v["ties"], v["reversals"])
                for tag, v in result.items()
            ],
            flush=True,
        )
    put(REPORT / "validation.json", dict(plan=digest(config), results=results))
    for tag in names:
        put(HOLD / tag / "scores.json", maps[tag])
    return results


def run(api):
    with lock(HOLD):
        cfg = lock_plan()
        records = {tag: generate(api, tag) for tag in cfg["versions"]}
        require(lock_plan() == cfg, "Protocol drift")
        ids = set()
        for tag, values in records.items():
            for rid in values:
                x = read(HOLD / tag / "all/judge" / (rid + ".json"))
                r = x["request_id"]
                require(
                    r
                    and r not in ids
                    and x["role"] == "pointwise"
                    and x["result_sha256"] == digest(x["result"]),
                    "Reused or altered outcome",
                )
                ids.add(r)
        print("Distinct successful validation requests", len(ids))
        inspect(cfg, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    run(Service(args.live, args.workers, timeout=85, attempts=7))

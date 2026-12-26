"""Single-judge induction through version selection. Choices operate on whole rubrics only."""

import argparse

from common import ROOT, digest, lock, put, read, require, sha
from discovery import RUN
from evaluate import INPUT, MANIFEST, evaluate, panel
from generator import initialize, revise
from judge import JUDGE, check_package, limit_for
from transport import CFG, Service

DEST = ROOT / "artifacts"
REPORT = ROOT / "reports"


def protocol():
    names = "PROTOCOL.md validate.py common.py config.json metrics.py transport.py citations.py judge.py generator.py discovery.py evaluate.py prepare.py experiment.py inputs/manifest.json".split()
    return {k: sha(ROOT / k) for k in names}


def diagnostic(folder, attempts):
    qmap = {q["question_id"]: q for q in panel("feedback")}
    notes = read(INPUT / "evidence.json")
    require(digest(notes) == read(MANIFEST)["notes"], "Changed direction evidence")
    scores = read(folder / "scores.json")
    byq = {}
    for c in notes:
        k, a, b = c["qid"], c["a"], c["b"]
        require(any(p["a"] == a and p["b"] == b for p in qmap[k]["pairs"]), "Invalid feedback pair")
        gap = scores[a] - scores[b] if scores[a] is not None and scores[b] is not None else -2
        if k not in byq or gap < byq[k][0]:
            byq[k] = gap, c
    ranked = sorted(byq.values(), key=lambda t: (t[0], digest(t[1])))
    errors = [r for r in ranked if r[0] <= 1e-12][:11]
    wins = [r for r in ranked if r[0] > 1e-12][: 16 - len(errors)]

    def view(key):
        x = read(folder / f"m100/judge/{key}.json")["result"]
        return dict(audit=x["audit"], ratings={k: v[0] for k, v in x["ratings"].items()})

    log = []
    cases = []
    for j, (gap, c) in enumerate(errors + wins, 1):
        row = qmap[c["qid"]]
        indexed = {r["response_id"]: r["response_text"] for r in row["responses"]}
        a, b = c["a"], c["b"]
        key = f"C{j:02d}"
        log.append(dict(id=key, **c))
        cases.append(
            dict(
                id=key,
                task=row["request"],
                contract=row["task_contract"],
                audit_reference=c["solution"],
                preferred_score=scores[a],
                other_score=scores[b],
                margin=gap if gap != -2 else None,
                preferred=dict(text=indexed[a], basis=c["positive"], evaluation=view(a)),
                other=dict(text=indexed[b], basis=c["negative"], evaluation=view(b)),
            )
        )
    context = dict(
        current=read(folder / "rubric.json"),
        weights=read(folder / "fit.json")["weights"],
        feedback_metrics=read(folder / "metrics.json")["feedback"],
        cases=cases,
        prior_attempts=attempts,
    )
    return context, log


def gate(parent, candidate):
    old, new = parent["m100"], candidate["m100"]
    diff = new["R"] - old["R"]
    checks = dict(
        gain=diff >= 0.01 - 1e-12,
        wins=new["wins"] >= old["wins"],
        pairs=new["valid"] >= old["valid"],
        coverage=new["coverage"] >= old["coverage"],
        strict=candidate["feedback"]["R"] >= parent["feedback"]["R"] - 1e-12,
    )
    return dict(gain=diff, checks=checks, accepted=all(checks.values()))


def bundle(folder):
    dims = read(folder / "rubric.json")
    w = read(folder / "fit.json")["weights"]
    pkg = dict(
        name="kodcode_easy_pointwise_" + folder.name,
        dimensions=dims,
        weights=w,
        instruction_hash=digest(JUDGE),
        budget=limit_for(dims),
        api=CFG["api"],
    )
    check_package(pkg)
    return pkg


def run(api):
    with lock(RUN):
        pinned = protocol()
        put(RUN / "protocol.json", pinned)
        dims = initialize(api)
        parent = RUN / "r001"
        score = evaluate(api, parent, dims)
        accepted = [parent.name]
        history = []
        stale = 0
        trajectory = [dict(tag=parent.name, dimension_count=len(dims), accepted=True, metrics=score)]
        seen = {digest(dims)}
        stop = "budget"
        for j in range(2, 8):
            folder = RUN / f"r{j:03d}"
            payload, log = diagnostic(parent, history)
            put(folder / "cases.json", log)
            if not log:
                stop = "empty_feedback"
                break
            print("Feedback", folder.name, "from", parent.name, flush=True)
            current, reason = revise(api, folder, payload)
            if current is None:
                stop = reason
                break
            if digest(current) in seen:
                stop = "unchanged_or_previously_tried"
                break
            seen.add(digest(current))
            print("Edited", len(current), "dimensions", flush=True)
            report = evaluate(api, folder, current)
            op = gate(score, report)
            trace = dict(
                tag=folder.name, parent=parent.name, dimension_count=len(current), metrics=report, **op
            )
            put(folder / "decision.json", trace)
            trajectory.append(trace)
            history.append(
                dict(
                    tag=folder.name,
                    parent=parent.name,
                    summary=read(folder / "edit.json")["result"]["rationale"],
                    decision=op,
                )
            )
            print(folder.name, "decision", op, flush=True)
            if op["accepted"]:
                accepted.append(folder.name)
                parent = folder
                score = report
                stale = 0
            else:
                stale += 1
            if stale >= 3:
                stop = "patience"
                break
        require(protocol() == pinned, "In-run protocol drift")
        elected = bundle(parent)
        put(DEST / "rubric.json", elected)
        result = dict(
            protocol=digest(protocol()),
            accepted=accepted,
            selected=parent.name,
            trajectory=trajectory,
            stop=stop,
            versions={t: digest(bundle(RUN / t)) for t in accepted},
            package=digest(elected),
        )
        put(REPORT / "selection.json", result)
        print("Sealed", accepted, parent.name, stop, digest(elected), flush=True)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    run(Service(a.live, a.workers, timeout=85, attempts=7))

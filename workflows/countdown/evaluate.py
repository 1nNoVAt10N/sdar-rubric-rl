"""All grading is pointwise. Every scored solution has exactly one stored judgment per rubric."""

from common import ROOT, digest, put, read, require
from judge import assemble, grade, project, verify_dims
from metrics import (
    calibration_weights,
    cw_pairs,
    dimension_metrics,
    rankings,
    weighted_result,
)

INPUT = ROOT / "inputs"
MANIFEST = INPUT / "manifest.json"


def panel(part, blind=False):
    require(part in {"cal", "m100", "feedback", "validation", "fixed", "ww", "ww6"}, "Only audited comparisons")
    path = (INPUT / "blind" if blind else INPUT) / f"{part}.json"
    rows = read(path)
    meta = read(MANIFEST)[part]
    require(digest(rows) == meta["blind" if blind else "digest"], "Invalid panel")
    return rows


def batch(api, root, rows, dims):
    verify_dims(dims)
    local = {q["question_id"]: assemble(q, dims) for q in rows}
    put(
        root / "assembly.json",
        dict(
            criteria=digest(dims), public=digest(rows), tasks={k: digest(x) for k, x in local.items()}
        ),
    )
    jobs = [(q["question_id"], r) for q in rows for r in q["responses"]]
    require(len(jobs) == len({r["response_id"] for k, r in jobs}), "Duplicate response")
    require(all(set(r) == {"response_text", "response_id"} for k, r in jobs), "Input must be blind")

    def work(job):
        k, r = job
        rid = r["response_id"]
        out = grade(api, root / "judge" / (rid + ".json"), local[k], r["response_text"])
        return rid, project(out)

    rating = dict(api.batch(root.parent.name + " " + root.name, jobs, work))
    put(root / "ratings.json", rating)
    return rating


def fit(dims, values):
    rubric = dict(dimensions=[dict(dimension_id=d["id"]) for d in dims])
    raw = dimension_metrics(rubric, panel("cal"), values, {})
    # Offline single-score calibration. Empty repeat list gives a neutral multiplier, never a measured S.
    res = calibration_weights(rubric, raw, 30, 4)
    require(
        res["pooled_S"] is None
        and all(t["S_source"] == "neutral" and t["S_used"] == 1 for t in res["evidence"].values()),
        "Unexpected repeated scores",
    )
    return dict(weights=res["weights"], neutral_stability=True, shrinkage=30, evidence=res["evidence"])


def scalar(values, w):
    return {r: weighted_result(x, w)[0] for r, x in values.items()}


def stats(rows, scores):
    report = rankings(rows, scores)
    ids = {rid for q in rows for p in cw_pairs(q) for rid in p}
    require(ids <= set(scores), "Missing score record")
    return dict(
        R=report["R_effective"],
        questions=report["cw_questions"],
        pairs=report["planned_pairs"],
        answers=len(ids),
        valid=report["valid_pairs"],
        wins=report["wins"],
        ties=report["ties"],
        reversals=report["reversals"],
        coverage=sum(scores[r] is not None for r in ids) / len(ids),
        pair_coverage=report["pair_coverage"],
    )


def evaluate(api, folder, dims):
    require(read(folder / "rubric.json") == dims, "Rubric drift")
    raw = batch(api, folder / "cal", panel("cal", True), dims)
    fitdata = fit(dims, raw)
    put(folder / "fit.json", fitdata)
    w = fitdata["weights"]
    mon = batch(api, folder / "m100", panel("m100", True), dims)
    scores = scalar(mon, w)
    put(folder / "scores.json", scores)
    result = {k: stats(panel(k), scores) for k in ("m100", "feedback")}
    result["cal"] = stats(panel("cal"), scalar(raw, w))
    result["equal"] = stats(panel("m100"), scalar(mon, {k: 1 / len(w) for k in w}))
    put(folder / "metrics.json", result)
    print(
        folder.name,
        [(k, round(t["R"] * 100, 3), t["wins"], t["ties"], t["reversals"]) for k, t in result.items()],
        flush=True,
    )
    return result


if __name__ == "__main__":
    import argparse

    from generator import initialize
    from transport import Service

    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    api = Service(p.parse_args().live, 16, timeout=50, attempts=7)
    evaluate(api, ROOT / "runs/r001", initialize(api))

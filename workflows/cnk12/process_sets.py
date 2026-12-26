"""Freeze diagnostic pairs before computing the final validation results. Never import the original monitor."""

from common import ROOT, digest, public, put, read, require
from evaluate import INPUT, panel
from prepare import AUDIT, SOURCE, structure

HERE = INPUT / "diagnostics"


def build():
    source = ROOT.parent / "cnk12_single_20261223" / "adaptive" / "inputs" / "challenge"
    checks = read(source / "manifest.json")
    groups = {}
    for k in ("natural_ww", "twins", "ww_notes", "right_box", "wrong_box"):
        rows = read(source / (k + ".json"))
        require(digest(rows) == checks[k], "Process records changed")
        groups[k] = rows
    for k in ("same_box_V", "same_box_VM"):
        rows = read(AUDIT / "extra" / (k + ".json"))
        require(
            digest(rows) == read(AUDIT / "extra/sensitivity_plan.json")["slices"][k]["digest"],
            "Process records changed",
        )
        groups[k] = rows
    val = panel("validation", True)
    have = {r["response_id"] for q in val for r in q["responses"]}
    needed = {
        rid
        for name in ("same_box_VM", "same_box_V", "natural_ww")
        for _, a, b in structure(groups[name])
        for rid in (a, b)
    }
    missing = needed - have
    add = []
    for q in read(SOURCE / "data/blind/test.json"):
        keep = [r for r in q["responses"] if r["response_id"] in missing]
        if keep:
            add.append(dict(public(q), question_id=q["question_id"], responses=keep))
    require(
        {r["response_id"] for q in add for r in q["responses"]} == missing, "Process input mismatch"
    )
    groups["extra_answers"] = add
    require(
        not {q["question_id"] for q in val + add}
        & {q["question_id"] for p in ("m100", "cal") for q in panel(p)},
        "Diagnosis/monitor overlap",
    )
    hashes = {}
    for k, rows in groups.items():
        put(HERE / (k + ".json"), rows)
        hashes[k] = digest(rows)
    put(HERE / "manifest.json", hashes)
    print("Additional replies", len(missing), "diagnostics", [(k, len(v)) for k, v in groups.items()])


if __name__ == "__main__":
    build()

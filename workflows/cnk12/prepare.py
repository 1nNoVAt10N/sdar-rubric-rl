"""Snapshot exactly the offline reviewed sets. The original 100-question monitoring panel is not imported."""

import itertools
import re

from common import ROOT, digest, public, put, read, require
from metrics import cw_pairs

SOURCE = ROOT.parent / "cnk12_stable_20261222"
AUDIT = SOURCE / "audit"
TARGET = ROOT / "inputs"


def blind(rows):
    return [
        dict(
            public(q),
            question_id=q["question_id"],
            responses=sorted(
                [
                    dict(response_id=r["response_id"], response_text=r["response_text"])
                    for r in q["responses"]
                ],
                key=lambda r: r["response_id"],
            ),
        )
        for q in rows
    ]


def structure(rows):
    return {(q["question_id"], a, b) for q in rows for a, b in cw_pairs(q)}


def build():
    pins = read(SOURCE / "frozen/adjudicated.json")

    def checked(k):
        return read(AUDIT / "panels" / (k + ".json"))

    m = checked("monitor100")
    f = checked("monitor100_strict")
    c = checked("calibration_reviewed")
    v = checked("test_resolved")
    s = checked("test_strict")
    require(digest(m) == read(AUDIT / "monitor100_manifest.json")["sha256"], "M100 drift")
    require(
        digest(c) == read(AUDIT / "calibration_summary.json")["reviewed"]["sha256"], "Calibration drift"
    )
    require(
        digest(v) == pins["panels"]["resolved"]["sha256"]
        and digest(s) == pins["panels"]["strict"]["sha256"],
        "Test drift",
    )
    require(
        structure(f) <= structure(m) and structure(s) <= structure(v) and len(structure(f)) == 180,
        "Inconsistent comparison",
    )
    bank = {}
    approvals = set()
    for part, n in (("monitor", 100), ("transfer", 99)):
        for path in (AUDIT / "decisions" / part).glob("*.json"):
            row = read(path)
            bank[row["question_id"]] = row
        for r in read(AUDIT / f"crosscheck/{part}/summary_{n}.json")["rows"]:
            if r["votes"] == 2:
                approvals.add((r["qid"], r["normal"]["preferred"], r["normal"]["other"]))
    notes = []
    for q in f:
        k = q["question_id"]
        d = bank[k]
        t = d["responses"]
        for a, b in cw_pairs(q):
            require(
                (k, a, b) in approvals and t[a]["status"] == "V" and t[b]["status"] == "W",
                "Ineligible feedback",
            )
            notes.append(
                dict(
                    qid=k,
                    a=a,
                    b=b,
                    solution=d["verification"],
                    positive=t[a]["evidence"],
                    negative=t[b]["evidence"],
                )
            )
    put(TARGET / "evidence.json", notes)
    discovery = read(TARGET / "discovery.json")
    require(
        digest(discovery) == digest(read(SOURCE / "data/panels.json")["discovery"][:60]),
        "Discovery mismatch",
    )
    base = dict(discovery=discovery, cal=c, m100=m, feedback=f, validation=v, strict=s)
    keys = ["discovery", "cal", "m100", "validation"]
    for i, j in itertools.combinations(keys, 2):
        for col in ("question_id", "request", "responses"):

            def values(part):
                if col == "responses":
                    return {r["response_id"] for q in base[part] for r in q[col]}
                return {re.sub(r"\s+", "", q[col].casefold()) for q in base[part]}

            require(not (values(i) & values(j)), "Overlapping splits")
    meta = {}
    for k, rows in base.items():
        put(TARGET / (k + ".json"), rows)
        meta[k] = dict(
            questions=len(rows),
            pairs=len(structure(rows)),
            responses=sum(len(q["responses"]) for q in rows),
            digest=digest(rows),
            blind=digest(blind(rows)),
        )
        if k in ("cal", "m100", "validation"):
            put(TARGET / "blind" / (k + ".json"), blind(rows))
    meta["notes"] = digest(notes)
    put(TARGET / "manifest.json", meta)
    print([(k, r["questions"], r["pairs"], r["responses"]) for k, r in meta.items() if k != "notes"])


if __name__ == "__main__":
    build()

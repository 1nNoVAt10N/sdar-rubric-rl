"""Public record of every version and its source fields, including rejected drafts. No mutation."""

from common import ROOT, digest, put, read, require
from discovery import FIRST, RUN
from experiment import DEST, REPORT, bundle
from judge import check_package


def transcript():
    sel = read(REPORT / "selection.json")
    log = []
    for r in sel["trajectory"]:
        k = r["tag"]
        folder = RUN / k
        model = bundle(folder)
        check_package(model)
        source = FIRST / "organize.json" if k == "r001" else folder / "edit.json"
        proposed = read(source)["result"]
        anchors = {z["id"]: z["anchors"] for z in read(folder / "compile.json")["result"]["entries"]}
        content = []
        dims = model["dimensions"]
        for d, z in zip(dims, proposed["dimensions"], strict=True):
            require(
                all(d[f] == z[f] for f in ("name", "definition", "criterion", "verification"))
                and d["anchors"] == anchors[d["id"]],
                "Mismatch with model",
            )
            content.append(dict(id=d["id"], source=z.get("sources", z.get("parents")), name=d["name"]))
        row = dict(
            tag=k,
            accepted=r["accepted"],
            parent=r.get("parent"),
            count=len(dims),
            version=digest(model),
            source=source.relative_to(ROOT).as_posix(),
            reason=proposed["rationale"],
            lineage=content,
        )
        log.append(row)
        put(DEST / "versions" / (k + ".json"), model)
    require(
        read(DEST / "versions" / (sel["selected"] + ".json")) == read(DEST / "rubric.json"),
        "Release changed",
    )
    put(REPORT / "decisions.json", log)
    print(
        "Direct text and anchor trace verified for", sum(l["count"] for l in log), "dimension records"
    )
    return log


if __name__ == "__main__":
    transcript()

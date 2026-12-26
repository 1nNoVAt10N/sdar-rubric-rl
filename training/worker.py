"""R004 pointwise judge for SDAR. Serve a local run or a trusted SSH peer. Offline unless --live."""
import argparse
import getpass
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "workflows/cnk12"))
from common import digest, lock, read, require
from judge import assemble, check_package, grade, project
from metrics import weighted_result
from transport import Service

RECIPES = ("gsm8k_r004", "math_r004", "math_mix")


def assignment(name):
    require(name in RECIPES, "Unknown recipe")
    spec = importlib.util.spec_from_file_location("rules_" + name, HERE / "recipes" / name / "assignment.py")
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    rules.PACKAGE_FILE = ROOT / "rubrics/cnk12/artifacts/rubric.json"
    check_package(rules.package())
    return rules


def process(rules, job, cache, key=None, workers=16):
    pkg = rules.package()
    math_task = hasattr(rules, "JUDGE_KEYS")
    require(set(job) == {"step", "items", "version"} and job["version"] == rules.VERSION
            and type(job["step"]) is int and 0 <= job["step"] <= 950
            and isinstance(job["items"], list) and 0 < len(job["items"]) <= 96, "Invalid batch")
    api = Service(False, workers=workers, timeout=95, attempts=6)
    if key:
        api.key = key
        api.live = True
    jobs = {}
    for item in job["items"]:
        require(set(item) == {"question", "answer"} and isinstance(item["question"], str)
                and isinstance(item["answer"], str) and 1 <= len(item["question"]) <= 4096
                and len(item["answer"]) <= 10000, "Only public questions and responses are allowed")
        jobs[digest(item)] = item
    dims = [d for d in pkg["dimensions"] if not math_task or d["id"] != "D01"]

    def one(k):
        item = jobs[k]
        text = item["answer"]
        if not text.strip():
            return dict(item_sha256=k, reason="empty", **({} if math_task else {"score": None}))
        task = dict(dataset="math" if math_task else "gsm8k", context="",
                    request=item["question"], task_contract=rules.CONTRACT)
        packet = assemble(task, dims)
        h = digest([packet, text])
        # Only D02-D06 evidence may be shared by the two MATH variants.
        dest = cache / getattr(rules, "JUDGE_VERSION", rules.VERSION) / h[:2] / (h + ".json")
        x = grade(api, dest, packet, text)
        record = read(dest)
        require(record["model"].startswith(pkg["api"]["model"]), "Wrong judge model")
        result = dict(item_sha256=k, ratings={i: v[0] for i, v in x["ratings"].items()},
                      evidence=x["ratings"], audit=x["audit"], model=record["model"], usage=record["usage"],
                      key=h, attempts=record["attempts"], input_sha256=record["input_sha256"],
                      actual_request_sha256=record["actual_request_sha256"])
        if not math_task:
            result["score"], _ = weighted_result(project(x), pkg["weights"])
        return result

    values = dict(zip(jobs, api.batch("R004 step " + str(job["step"]), jobs, one), strict=True))
    reply = dict(version=rules.VERSION, input_sha256=digest(job), rows=[values[digest(x)] for x in job["items"]],
                 calls=api.calls, cache=api.cache_hits, unique=len(jobs), tokens=api.usage)
    (rules.check_judge if math_task else rules.check)(job, reply)
    return reply


def serve(args):
    rules = assignment(args.recipe)
    work = args.work or ROOT / "work" / args.recipe
    if args.ssh:
        require(args.work and work.is_absolute(), "Use --work /absolute/path on the SSH host")
        require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_@.-]*", args.ssh), "Bad SSH alias")
        command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
                   "-o", "ServerAliveInterval=15", args.ssh,
                   "cd " + shlex.quote(str(work)) + " && umask 077 && exec python3 -Bu assignment.py serve"]
    else:
        require(read(work / "job.json")["recipe"] == args.recipe, "Wrong local job")
        command = [sys.executable, "-Bu", str(work.resolve() / "assignment.py"), "serve"]
    key = None
    secret = os.environ.pop("MISTRAL_API_KEY", "")
    if args.live:
        key = secret or getpass.getpass("MISTRAL_API_KEY (hidden) ")
        require(key and key.strip() == key, "Missing key")
    with lock(args.cache), subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            text=True, encoding="utf-8") as client:
        try:
            online = False
            for line in client.stdout:
                job = json.loads(line)
                if job == {"ping": rules.VERSION}:
                    if not online:
                        print("Connected", args.recipe, "live" if args.live else "cache only", flush=True)
                        online = True
                    result = rules.VERSION
                else:
                    require(online, "Wrong recipe or missing worker handshake")
                    reply = process(rules, job, args.cache, key, args.workers)
                    result = json.dumps(reply, ensure_ascii=False, allow_nan=False)
                    print("step", job["step"], "calls", reply["calls"], "cache", reply["cache"], flush=True)
                client.stdin.write(result + "\n")
                client.stdin.flush()
            if client.wait():
                raise RuntimeError("Training peer disconnected. Restart this worker to reconnect.")
        finally:
            if client.poll() is None:
                client.terminate()


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipe", choices=RECIPES)
    ap.add_argument("--work", type=Path, help="Prepared training directory")
    ap.add_argument("--ssh", help="Optional SSH config alias of the training host")
    ap.add_argument("--cache", type=Path, default=ROOT / "work/judge_cache")
    ap.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    ap.add_argument("--live", action="store_true", help="Send new public responses to the configured API")
    serve(ap.parse_args())

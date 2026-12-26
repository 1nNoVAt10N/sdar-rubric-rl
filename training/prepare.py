"""Prepare a self-contained experiment directory. No CUDA imports, network or API calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECIPES = ("gsm8k_d1", "gsm8k_r004", "math_d1", "math_r004", "math_mix")
MODEL = "SDAR-4B-Chat-b32"


def read(p):
    return json.loads(p.read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(valid, msg):
    if not valid:
        raise ValueError(msg)


def verify_files(folder, mapping):
    for name, expected in mapping.items():
        path = folder / name
        check(path.is_file(), f"File missing: {path}")
        check(sha(path) == expected, f"SHA-256 mismatch: {path}")


def check_data(dataset, base):
    import pyarrow.parquet as pq
    verify_files(base, read(HERE / "checksums" / (dataset + ".json")))
    meta = read(base / "inputs/data.json")
    labels = read(base / "inputs/train_gold.json")
    check(meta["model_sha256"] == list(read(HERE / "checksums/model.json")["sha256"].values()),
          "Data and model revisions differ")
    check(len(labels) == meta["train"]["rows"], "Incorrect label count")
    check(meta["overlap"] == 0, "Nonzero train-test overlap in original manifest")
    prompts = {}
    for split in ("train", "test"):
        table = pq.read_table(base / f"data/{split}.parquet")
        check(len(table) == meta[split]["rows"], f"Unexpected {split} size")
        prompts[split] = set()
        for i, row in enumerate(table.to_pylist()):
            msg = row["prompt"]
            check(len(msg) == 1 and msg[0]["role"] == "user", f"Bad prompt at {split}/{i}")
            text = msg[0]["content"]
            check(text.startswith(meta["task_contract"] + "\n\n"), f"Wrong contract at {split}/{i}")
            prompts[split].add("".join(text.split()))
            if split == "train":
                check(row["data_source"] == dataset and row["extra_info"]["split"] == split
                      and row["extra_info"]["index"] == i and row["reward_model"]["ground_truth"] == "",
                      f"Bad training row {i}")
                label = labels[i]
                check(label["index"] == i and label["gold"] != ""
                      and hashlib.sha256(text.encode()).hexdigest() == label["prompt_sha"],
                      f"Gold/prompt mismatch at {i}")
    check(prompts["train"].isdisjoint(prompts["test"]), "Train/test prompts overlap")
    print(f"{dataset}: {len(labels)} aligned train labels, {meta['test']['rows']} test prompts, no overlap")


def render(recipe, home, updates):
    from omegaconf import OmegaConf
    check(recipe in RECIPES, "Unknown recipe")
    check(4 <= updates <= 1668 and updates % 4 == 0, "Use a multiple of 4 in [4, 1668]")
    check("\n" not in str(home) and "$" not in str(home) and ":" not in str(home),
          "Use a path without newline, colon or dollar sign")
    run = home / "runs/train"
    cfg = OmegaConf.load(HERE / "configs" / (recipe + ".yaml"))
    def expand(value):
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, str):
            return value.replace("EXPERIMENT_ROOT", str(home)).replace("RUN_ROOT", str(run))
        return value
    cfg = OmegaConf.create(expand(OmegaConf.to_container(cfg, resolve=False)))
    cfg.trainer.total_training_steps = updates // 4
    cfg.trainer.max_optimizer_updates = updates
    cfg.actor_rollout_ref.actor.final_adapter_step = updates
    check(cfg.trainer.d1_updates_per_batch == 4 and cfg.algorithm.name == "d1"
          and cfg.data.train_batch_size == 16 and cfg.actor_rollout_ref.rollout.n == 6
          and cfg.trainer.test_freq == -1 and not cfg.trainer.val_before_train
          and cfg.reward_model.reward_manager == ("d1_original" if recipe.endswith("_d1") else "rubric"),
          "Unexpected training configuration")
    check(cfg.actor_rollout_ref.model.path == str(home / "models" / MODEL)
          and cfg.data.train_files == [str(home / "data/train.parquet")]
          and cfg.data.val_files == [str(home / "data/test.parquet")]
          and cfg.trainer.default_local_dir == str(run / "checkpoints"), "Incorrect paths")
    return OmegaConf.to_yaml(cfg, resolve=False)


def sources(recipe):
    d1 = recipe.endswith("_d1")
    shared = HERE / "shared"
    files = {p.name: p for p in shared.glob("*.py")}
    parts = [shared / ("d1" if d1 else "rubric"), HERE / "recipes" / recipe]
    if recipe in ("math_r004", "math_mix"):
        parts.append(shared / "verify")
    for folder in parts:
        for p in folder.rglob("*.py"):
            files[str(p.relative_to(folder))] = p
    if not d1:
        files["r004.json"] = ROOT / "rubrics/cnk12/artifacts/rubric.json"
    files["decoder_b32.yaml"] = HERE / "configs/decoder_b32.yaml"
    return files


def validate(home):
    job = read(home / "job.json")
    recipe = job["recipe"]
    expected = render(recipe, home, job["updates"])
    check((home / "config.yaml").read_text() == expected,
          "Config or location changed. Prepare a fresh run.")
    verify_files(home, {name: sha(p) for name, p in sources(recipe).items()})
    check_data(recipe.split("_")[0], home)
    verify_files(home / "models" / MODEL, read(HERE / "checksums/model.json")["support"])
    return job


def prepare(recipe, assets, home, updates):
    home = home.resolve()
    cfg = render(recipe, home, updates)
    dataset = recipe.split("_")[0]
    data = assets / ("train-" + dataset)
    support = assets / "model-support"
    check(not home.exists(), f"Won't overwrite {home}. Use --check or choose a new --work.")
    check(data.is_dir() and support.is_dir(),
          f"First run: python scripts/assets.py train-{dataset} model-support")
    home.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=home.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        for name in ("runs/train", "logs", "inputs", "data", "models/" + MODEL):
            (stage / name).mkdir(parents=True)
        for name, src in sources(recipe).items():
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, stage / name)
        for name in read(HERE / "checksums" / (dataset + ".json")):
            shutil.copyfile(data / name, stage / name)
        check_data(dataset, stage)
        model = stage / "models" / MODEL
        info = read(HERE / "checksums/model.json")
        for name in info["support"]:
            local = HERE / "model" / name
            shutil.copyfile(local if local.is_file() else support / name, model / name)
        verify_files(model, info["support"])
        (stage / "config.yaml").write_text(cfg)
        (stage / "job.json").write_text(json.dumps({"recipe": recipe, "updates": updates}) + "\n")
        stage.rename(home)
    print(f"Prepared {recipe} in {home} for {updates} updates. No weights or GPU required for this step.")


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipe", choices=RECIPES)
    ap.add_argument("--assets", type=Path, default=ROOT / "assets")
    ap.add_argument("--work", type=Path, help="New experiment directory. Default: work/<recipe>.")
    ap.add_argument("--updates", type=int, default=1668, help="Use 4 for a short GPU smoke run")
    ap.add_argument("--check", action="store_true", help="Verify an existing experiment without changing it")
    args = ap.parse_args()
    home = args.work.resolve() if args.work else ROOT / "work" / args.recipe
    if args.check:
        check(validate(home)["recipe"] == args.recipe, "Different recipe")
        print(f"Verified {home}")
    else:
        prepare(args.recipe, args.assets.resolve(), home, args.updates)

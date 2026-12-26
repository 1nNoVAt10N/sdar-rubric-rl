"""CPU integration check. No model weights, Ray cluster, CUDA or live judge requests."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "training"
sys.path.insert(0, str(TRAIN))
from prepare import RECIPES, prepare, check, validate


def run(recipe, assets, home):
    import torch
    from omegaconf import OmegaConf
    from transformers import AutoConfig, AutoTokenizer
    from replay import samples
    prepare(recipe, assets, home, 4)
    validate(home)
    sys.path[:0] = [str(home), str(TRAIN / "DARE")]
    from verl import DataProto
    cfg = OmegaConf.load(home / "config.yaml")
    OmegaConf.resolve(cfg)
    path = cfg.actor_rollout_ref.model.path
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    model = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    check((model.block_size, model.mask_token_id, tok.pad_token_id) == (32, 151669, 151643), "Bad tokenizer")
    records = samples(recipe, assets)
    prompts = tok([r[1] for r in records], add_special_tokens=False, padding=True, return_tensors="pt")
    tok.padding_side = "right"
    outputs = tok([r[0]["output"] for r in records], add_special_tokens=False, padding=True, return_tensors="pt")
    decoded = tok.batch_decode(outputs.input_ids, skip_special_tokens=True)
    check(decoded == [r[0]["output"] for r in records], "Tokenizer failed round trip")
    tensors = dict(prompts=prompts.input_ids, responses=outputs.input_ids,
                   attention_mask=torch.cat((prompts.attention_mask, outputs.attention_mask), dim=1))
    meta = defaultdict(list)
    for row_id, (_, prompt, label, _) in enumerate(records):
        meta["source_row"].append(row_id)
        idx = label["index"]
        meta["uid"].append(str(idx))
        meta["extra_info"].append(dict(index=idx, split="train"))
        meta["reward_prompt"].append(prompt)
        meta["data_source"].append(recipe.split("_")[0])
        meta["reward_model"].append(dict(ground_truth="", style="rubric"))
    data = DataProto.from_dict(tensors, dict(meta))
    proc = None
    try:
        if recipe.endswith("_d1"):
            from d1_rewards import OriginalD1RewardManager as Manager
        else:
            from sdar_rewards import RubricRewardManager as Manager
            cache = home / "cache"
            shutil.copytree(assets / "training-samples/cache", cache)
            proc = subprocess.Popen([sys.executable, "-B", str(TRAIN / "worker.py"), recipe, "--work",
                                     str(home), "--cache", str(cache)], cwd=home)
            for _ in range(200):
                if (home / "logs/judge-online.json").exists():
                    break
                check(proc.poll() is None, "Judge stopped unexpectedly")
                time.sleep(0.1)
            else:
                raise TimeoutError("Judge did not connect")
        manager = Manager(cfg, tok, False)
        result = manager(data, return_dict=True, rollout_step=1)
        reward = result["reward_tensor"]
        expected = torch.tensor([r[0]["score"] for r in records], dtype=torch.float32)
        # Saved rollouts have been length-balanced. Backfill regroups them by question.
        scored = result["scored_batch"]
        order = [int(v) for v in scored.non_tensor_batch["source_row"]]
        check(sorted(order) == list(range(96)), "Dropped or duplicated response")
        check(torch.equal(scored.batch["responses"], outputs.input_ids[order]), "Reordered text mismatch")
        expected = expected[order]
        positions = outputs.attention_mask[order].sum(-1) - 1
        target = torch.zeros_like(reward)
        target[torch.arange(96), positions] = expected
        torch.testing.assert_close(reward, target, rtol=0, atol=1e-7)
        check(len(result["scored_batch"]) == 96, "Expected 96 scored answers")
        print(f"PASS {recipe}: all 96 terminal rewards and masks agree", flush=True)
    finally:
        if proc:
            (home / "done.json").write_text("{}")
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipes", nargs="*")
    ap.add_argument("--assets", type=Path, default=ROOT / "assets")
    ap.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        run(args.recipes[0], args.assets.resolve(), args.child.resolve())
    else:
        for recipe in args.recipes or RECIPES:
            check(recipe in RECIPES, "Unknown recipe")
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, HF_HOME=str(Path(tmp) / "hf"), HF_HUB_OFFLINE="1",
                           CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
                env.pop("MISTRAL_API_KEY", None)
                subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), recipe, "--assets",
                                str(args.assets.resolve()), "--child", str(Path(tmp) / "run")],
                               check=True, timeout=180, env=env)

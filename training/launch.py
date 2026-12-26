"""Run one prepared SDAR job on four Linux CUDA devices. Requires explicit --run or --preflight."""
import argparse
import fcntl
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from prepare import HERE, ROOT, MODEL, check, read, sha, validate, verify_files
from audit import audit


def overlay(source, dest):
    """Copy the wheel and overlay only our five custom modules. Never change site-packages."""
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    overrides = HERE / "sglang_overrides"
    expected = {str(p.relative_to(overrides)): sha(p) for p in overrides.rglob("*.py")}
    check(len(expected) == 5, "Missing SGLang overrides")
    check((source / "srt/dllm/algorithm/low_confidence.py").is_file(), "Expected a full SGLang package")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "sglang"
            shutil.copytree(source, stage, ignore=ignore)
            shutil.copytree(overrides, stage, dirs_exist_ok=True, ignore=ignore)
            verify_files(stage, expected)
            stage.rename(dest)
    verify_files(dest, expected)


def runtime(home, weights):
    check(metadata.version("sglang") == "0.5.9", "Install sglang==0.5.9")
    spec = importlib.util.find_spec("sglang")
    check(spec and spec.origin, "SGLang not installed")
    overlay(Path(spec.origin).parent, home / "runtime/sglang")
    info = read(HERE / "checksums/model.json")
    verify_files(weights, info["sha256"])
    model = home / "models" / MODEL
    for name in info["sha256"]:
        link = model / name
        src = weights / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(src)
        check(link.resolve() == src.resolve(), f"Conflicting weight file: {link}")


def environment(home, devices, scratch):
    ids = devices.split(",")
    check(len(set(ids)) == len(ids) == 4 and all(re.fullmatch(r"\d+", n) for n in ids),
          "Give four unique GPU indices, e.g. 0,1,2,3")
    env = dict(os.environ)
    for name in ("MISTRAL_API_KEY", "WANDB_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
                 "OPENAI_API_KEY", "GITHUB_TOKEN", "GH_TOKEN", "RAY_ADDRESS", "SDAR_RECOVERY_DRILL",
                 "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF",
                 "PYTORCH_ALLOC_CONF", "PYTHONOPTIMIZE"):
        env.pop(name, None)
    cuda = Path(env.get("CUDA_HOME", "/usr/local/cuda-12.8"))
    nvidia = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages/nvidia/cuda_runtime/lib"
    env.update(
        CUDA_HOME=str(cuda), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=devices, SDAR_GPU_IDS=devices,
        PATH=f"{Path(sys.executable).parent}:{cuda}/bin:" + env["PATH"],
        PYTHONPATH=os.pathsep.join(map(str, [home, HERE / "DARE", home / "runtime"])),
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(nvidia), str(cuda / "lib64"), env.get("LD_LIBRARY_PATH")])),
        PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
        NCCL_CUMEM_HOST_ENABLE="0", NCCL_CUMEM_ENABLE="0", NCCL_P2P_DISABLE="1", NCCL_IB_DISABLE="1",
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MAX_JOBS="3",
        TORCHINDUCTOR_COMPILE_THREADS="2", HF_HUB_OFFLINE="1", WANDB_MODE="offline",
        TOKENIZERS_PARALLELISM="false", HYDRA_FULL_ERROR="1", DARE_SGLANG_WEIGHT_BUCKET_BYTES="134217728",
        RAY_DEDUP_LOGS="0", RAY_USAGE_STATS_ENABLED="0")
    dirs = dict(TMPDIR="tmp", RAY_TMPDIR="ray", XDG_CACHE_HOME="cache", HF_HOME="hf",
                TORCHINDUCTOR_CACHE_DIR="inductor", TRITON_CACHE_DIR="triton",
                FLASHINFER_WORKSPACE_BASE="flashinfer", TORCH_EXTENSIONS_DIR="extensions")
    check(len(str(scratch / "ray").encode()) < 46, "Ray needs a short --scratch path")
    for key, name in dirs.items():
        folder = scratch / name
        folder.mkdir(exist_ok=True, parents=True)
        env[key] = str(folder)
    return env


def gpu_preflight(home, job, env):
    check(sys.platform.startswith("linux") and sys.version_info[:2] == (3, 10),
          "Use the Linux Python 3.10 training environment")
    for name, version in {"torch": "2.9.1", "transformers": "4.57.1", "flash-attn": "2.8.3",
                          "peft": "0.14.0", "ray": "2.51.0", "sgl-kernel": "0.3.21"}.items():
        check(metadata.version(name).split("+")[0] == version, f"Expected {name}=={version}")
    if job["recipe"] in ("math_r004", "math_mix"):
        subprocess.run([sys.executable, "-B", "-c",
                        "import math_verify_client as m; m.start_worker(); m.close_worker()"],
                       cwd=home, env=env, check=True)
    probe = """import torch, sys
from pathlib import Path
from omegaconf import OmegaConf
from transformers import AutoTokenizer, AutoConfig
import flash_attn, sglang, verl
from verl.trainer.dllm_main_ppo import run_ppo
from sglang.srt.dllm.algorithm.sampling import sample_block_tokens
assert Path(sglang.__file__).resolve().is_relative_to(Path.cwd() / 'runtime')
assert Path(verl.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
cfg = OmegaConf.load('config.yaml')
OmegaConf.resolve(cfg)
assert torch.cuda.device_count() == 4 and torch.version.cuda == '12.8'
for i in range(4):
    with torch.cuda.device(i):
        assert torch.cuda.is_bf16_supported(), 'Need BF16'
        assert torch.cuda.mem_get_info()[0] >= 21 * (1 << 30), 'Need >=21 GiB free on each device'
        print(i, torch.cuda.get_device_name(i))
path = cfg.actor_rollout_ref.model.path
model = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
assert model.block_size == 32 and model.mask_token_id == 151669 and tok.pad_token_id == 151643
print('Model, tokenizer, rollout overrides, CUDA and training imports OK')
"""
    subprocess.run([sys.executable, "-B", "-c", probe, str(HERE / "DARE")], cwd=home, env=env, check=True)


def train(home, job, env, resume):
    run = home / "runs/train"
    last = run / "recovery/latest"
    check(not (home / "done.json").exists() and not (home / "stop.request").exists(),
          "Job already finished or stopped")
    check(last.exists() == resume, "Use --resume only for a run with committed recovery/latest")
    if not resume:
        check(not any(run.iterdir()), "Non-empty run without recovery. Prepare a new directory.")
    if not job["recipe"].endswith("_d1"):
        ping = home / "logs/judge-online.json"
        check(ping.exists(), "Start training/worker.py first")
        from worker import assignment
        heartbeat = read(ping)
        check(heartbeat["version"] == assignment(job["recipe"]).VERSION
              and 0 <= time.time() - heartbeat["at"] < 75, "Start the matching judge worker")
    script = """from omegaconf import OmegaConf
from verl.trainer.dllm_main_ppo import run_ppo
config = OmegaConf.load('config.yaml')
OmegaConf.set_struct(config, True)
run_ppo(config)
"""
    subprocess.run([sys.executable, "-Bu", "-c", script], cwd=home, env=env, check=True)
    summary = audit(home)
    (home / "done.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path, help="Directory created by training/prepare.py")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="Verify GPU stack and weights without training")
    mode.add_argument("--run", action="store_true", help="Start training after preflight")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    ap.add_argument("--scratch", type=Path, help="A short, private path for Ray sockets and caches")
    ap.add_argument("--weights", type=Path, default=ROOT / "models" / MODEL)
    args = ap.parse_args()
    home = args.work.resolve()
    check(__debug__ and not sys.flags.optimize, "Do not disable validation with -O")
    check(not args.resume or args.run, "--resume requires --run")
    check((home / "job.json").is_file(), "First run training/prepare.py")
    with (home / "training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = validate(home)
        if args.scratch:
            scratch = args.scratch.resolve()
            scratch.mkdir(exist_ok=True, parents=True)
        else:
            uid = hashlib.sha256(str(home).encode()).hexdigest()[:10]
            scratch = Path(f"/tmp/sdar-{os.getuid()}-{uid}")
            scratch.mkdir(exist_ok=True)
        check(not scratch.is_symlink() and scratch.stat().st_uid == os.getuid()
              and not (scratch.stat().st_mode & 0o077), "Use a private scratch directory (mode 700)")
        env = environment(home, args.devices, scratch)
        runtime(home, args.weights.resolve())
        gpu_preflight(home, job, env)
        if args.run:
            train(home, job, env, args.resume)


if __name__ == "__main__":
    main()

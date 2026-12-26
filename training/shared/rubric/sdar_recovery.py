"""Commit a self-contained rolling state at a completed, admitted rollout."""
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def rng_state(gpu):
    state = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state())
    if gpu:
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def set_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])


def load_file(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def file_sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def worker_state(worker, path, restore):
    from replica_training import verify_replicas
    path = Path(path)
    actor = worker.actor
    params = {k:p for k,p in actor.actor_module.named_parameters() if p.requires_grad}
    rank = dist.get_rank()
    rng_file = path / f"rng-{rank}.pt"
    shared = path / "actor.pt"
    manager = worker.rollout_sharding_manager
    if restore:
        data = load_file(shared)
        assert params.keys() == data["weights"].keys()
        with torch.no_grad():
            for k, p in params.items():
                assert data["weights"][k].dtype == p.dtype and data["weights"][k].shape == p.shape
                p.copy_(data["weights"][k])
        actor.actor_optimizer.load_state_dict(data["optimizer"])
        worker.actor_lr_scheduler.load_state_dict(data["scheduler"])
        actor._d1_updates, actor._guard_skips, actor._guard_streak = data["counters"]
        state = load_file(rng_file)
        for k,v in state["rollout"].items():
            setattr(manager,k,v)
        set_rng(state["rng"])
        verify_replicas(actor.actor_module,actor._d1_updates)
        return actor._d1_updates
    verify_replicas(actor.actor_module,actor._d1_updates)
    if rank == 0:
        weights = {k:p.detach().cpu() for k,p in params.items()}
        if not all(torch.isfinite(p).all() for p in weights.values()):
            raise FloatingPointError("Nonfinite weights; previous recovery point retained")
        for group in actor.actor_optimizer.state.values():
            if not all(torch.isfinite(x).all() for x in group.values() if isinstance(x,torch.Tensor)):
                raise FloatingPointError("Nonfinite optimizer state; previous recovery point retained")
        torch.save(dict(weights=weights,optimizer=actor.actor_optimizer.state_dict(),
                        scheduler=worker.actor_lr_scheduler.state_dict(),
                        counters=(actor._d1_updates,actor._guard_skips,actor._guard_streak)),shared)
    rollout = {k:getattr(manager,k) for k in ("gen_random_states","torch_random_states") if hasattr(manager,k)}
    torch.save(dict(rng=rng_state(True),rollout=rollout),rng_file)
    return actor._d1_updates


def root_for(trainer):
    return Path(trainer.config.trainer.default_local_dir).parent


def save(trainer, epoch, updates):
    run = root_for(trainer)
    recovery = run / "recovery"
    recovery.mkdir(exist_ok=True)
    pointer = recovery / "latest"
    previous = recovery/pointer.read_text().strip() if pointer.exists() else None
    stage = Path(tempfile.mkdtemp(prefix=".stage-",dir=recovery))
    assert not trainer.reward_fn.backfill.groups
    ranks = trainer.actor_rollout_wg.guarded_worker_state(str(stage),False)
    assert len(ranks)==trainer.actor_rollout_wg.world_size==4 and all(x==updates for x in ranks), ranks
    audit_sizes={p.name:p.stat().st_size for p in (run/"audit").glob("optimizer-rank*.jsonl")}
    assert len(audit_sizes)==len(ranks)
    state=dict(updates=updates,rollout=trainer.global_steps,epoch=epoch,
               loader=trainer.train_dataloader.state_dict(),carry=trainer.reward_fn.backfill.carry,
               rng=rng_state(False),audit_sizes=audit_sizes,draw=trainer.reward_fn.next_batch-1)
    torch.save(state,stage/"driver.pt")
    manifest={f.name:file_sha(f) for f in stage.glob("*.pt")}
    assert set(manifest)=={"actor.pt","driver.pt",*(f"rng-{i}.pt" for i in range(len(ranks)))}
    (stage/"manifest.json").write_text(json.dumps(manifest))
    dst=recovery/f"rollout-{trainer.global_steps}-u{updates}-{time.time_ns()}"
    stage.rename(dst)
    temp=recovery/".latest.tmp"
    temp.write_text(dst.name+"\n")
    os.replace(temp,pointer)
    if previous is not None and previous!=dst:
        shutil.rmtree(previous)
    print(f"Committed rolling recovery at rollout {trainer.global_steps}, update {updates}",flush=True)


def restore(trainer):
    run=root_for(trainer)
    pointer=run/"recovery/latest"
    if not pointer.exists():
        if any((run/"audit").glob("optimizer-rank*.jsonl")):
            raise RuntimeError("Existing audit without committed recovery; use a new run directory")
        return 0,0
    path=pointer.parent/pointer.read_text().strip()
    for name,digest in json.loads((path/"manifest.json").read_text()).items():
        if file_sha(path/name)!=digest:
            raise RuntimeError(f"Recovery digest mismatch: {name}")
    state=load_file(path/"driver.pt")
    ranks=trainer.actor_rollout_wg.guarded_worker_state(str(path),True)
    assert len(ranks)==trainer.actor_rollout_wg.world_size==4 and all(x==state["updates"] for x in ranks)
    # Preserve any evidence beyond the committed boundary before replaying.
    archive=run/"interrupted_attempts"/str(time.time_ns())
    def move(p,sub):
        target=archive/sub/p.name
        target.parent.mkdir(parents=True,exist_ok=True)
        p.rename(target)
    for name,limit in state["audit_sizes"].items():
        p=run/"audit"/name
        assert p.stat().st_size>=limit
        if p.stat().st_size>limit:
            archive.mkdir(parents=True,exist_ok=True)
            with p.open("rb+") as f:
                f.seek(limit);(archive/name).write_bytes(f.read());f.truncate(limit)
    for parent,pattern,limit in (("adapters","checkpoint-*",state["updates"]),("rollouts","*.jsonl",state["rollout"]),
                                 ("rubric/train","[0-9]*",state["draw"])):
        for p in (run/parent).glob(pattern):
            if int(p.stem.split("-")[-1])>limit:move(p,parent)
    # Preserve the shared judge ledger and never reuse a draw ID, even after a rollback.
    attempts=(run/"rubric/train/reward/group_attempts").glob("step_*_task_*")
    high=max((int(p.name.split("_")[1]) for p in attempts),default=0)
    trainer.reward_fn.next_batch=max(trainer.reward_fn.next_batch,high+1)
    trainer.train_dataloader.load_state_dict(state["loader"])
    trainer.reward_fn.backfill.carry=state["carry"]
    trainer.global_steps=state["rollout"]
    set_rng(state["rng"])
    print(f"Restored rolling recovery at rollout {trainer.global_steps}, update {state['updates']} on {len(ranks)} ranks",flush=True)
    return state["updates"],state["epoch"]

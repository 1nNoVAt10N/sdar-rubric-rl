"""Numerical checks for the replicated SDAR LoRA actor."""
from pathlib import Path

import torch
import torch.distributed as dist


def checked_clip(parameters, max_norm, valid_loss):
    """The gradients are DDP replicas. Compare ranks, never sum replica norms."""
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        raise RuntimeError("No LoRA gradients after backward")
    norms = torch.stack(torch._foreach_norm(grads, 2, dtype=torch.float64))
    norm = torch.linalg.vector_norm(norms)
    invalid = (~torch.isfinite(norm) | ~valid_loss).to(torch.float64)
    pair = torch.stack((invalid, norm.nan_to_num(nan=0.0, posinf=0.0)))
    dist.all_reduce(pair, op=dist.ReduceOp.MAX)
    bad, largest = pair.tolist()
    if not bad and largest > max_norm:
        torch._foreach_mul_(grads, max_norm / (largest + 1e-6))
    return not bool(bad), largest, norms


def capture_microbatch(actor, data, loss, mask, policy_delta, reference_delta):
    valid = mask.bool()
    def bounds(tensor):
        values = tensor.detach()[valid]
        if not values.numel():
            return torch.zeros(2, device=loss.device, dtype=torch.float64)
        return torch.stack((values.amin(), values.amax())).double()
    actor._guard_samples.append((
        torch.cat((bounds(policy_delta), bounds(reference_delta), loss.detach().double().reshape(1))),
        {k: data[k].detach() for k in ("input_ids", "perturbed_seq", "mask_indices")},
    ))


def step(actor):
    named = [(k, p) for k, p in actor.actor_module.named_parameters() if p.requires_grad]
    metrics = torch.stack([stats for stats, _ in actor._guard_samples])
    ok, norm, norms = checked_clip((p for _, p in named), actor.config.grad_clip,
                                   torch.isfinite(metrics).all())
    grad_names = [k for k,p in named if p.grad is not None] if not ok else None
    if ok:
        actor.actor_optimizer.step()
        actor._guard_streak = 0
    else:
        actor.actor_optimizer.zero_grad(set_to_none=True)
        actor._guard_streak += 1
        actor._guard_skips += 1
        folder = Path(actor.config.d1_audit_dir).parent / "skipped_views"
        folder.mkdir(exist_ok=True)
        name = f"rollout-{actor._guard_rollout}-view-{actor._guard_view}-rank-{dist.get_rank()}.pt"
        torch.save({"last_good_update": actor._d1_updates, "streak": actor._guard_streak,
                    "columns": ["min_policy_delta","max_policy_delta","min_ref_delta","max_ref_delta","loss"],
                    "stats": metrics.cpu(), "gradient_names": grad_names, "gradient_norms_before_clip": norms.cpu(),
                    "inputs": [{k:t.cpu() for k,t in tensors.items()} for _,tensors in actor._guard_samples]},
                   folder/name)
        if dist.get_rank() == 0:
            print(f"Skipped nonfinite view {actor._guard_rollout}/{actor._guard_view} after update {actor._d1_updates}",flush=True)
    actor._guard_samples.clear()
    if actor._guard_streak >= 3:
        raise FloatingPointError("Three consecutive nonfinite views; inspect skipped_views and the rolling checkpoint")
    return ok, norm

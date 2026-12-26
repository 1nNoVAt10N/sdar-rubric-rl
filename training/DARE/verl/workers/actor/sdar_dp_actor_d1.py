# SDAR-Rubric-RL: local experiment changes to the upstream DARE file.
"""Block-conditional d1 adapter for SDAR (mask-to-token rollout).

Use DARE's original d1 prompt corruption and token-wise clipped objective.
The SDAR block diffusion forward scores each fully masked response block with clean
previous response blocks as history. Prompt corruption is applied to BOTH
streams, preventing the clean history from exposing the original prompt.
There is no random response-noise timestep or ELBO importance weighting.
"""

import json
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor

from verl.workers.actor.block_diffusion_utils import scatter_compact_values_to_response
from verl.workers.actor.sdar_dp_actor_bgpo import DLLMDataParallelPPOActor as BlockActor
from verl.workers.actor.llada_dp_actor_d1 import DLLMDataParallelPPOActor as OriginalD1Actor


class DLLMDataParallelPPOActor(BlockActor):
    compute_log_prob = OriginalD1Actor.compute_log_prob

    def __init__(self, config, actor_module, actor_optimizer=None):
        super().__init__(config, actor_module, actor_optimizer)
        if self.mc_num != 1 or self.n_l != 1 or self.cfg_scale != 0:
            raise ValueError("SDAR d1 requires mc_num=n_l=1 and cfg_scale=0")
        self._d1_updates = 0
        self._guard_skips = self._guard_streak = 0
        self._guard_samples = []

    def _forward_micro_batch(self, micro_batch, temperature, n_l, mc_num,
                             calculate_entropy=False, call_fn_name=""):
        del temperature, call_fn_name
        if n_l != 1 or mc_num != 1 or micro_batch["perturbed_seq"].size(1) != 1:
            raise ValueError("d1 uses a single prompt corruption per response")
        response_length = micro_batch["responses"].size(-1)
        prompt_length = micro_batch["input_ids"].size(-1) - response_length
        noisy = micro_batch["perturbed_seq"][:, 0]
        targets = micro_batch["mask_indices"][:, 0].clone().bool()
        targets[:, :prompt_length] = False
        valid_response = micro_batch["attention_mask"][:, -response_length:].bool()
        if not torch.equal(targets[:, -response_length:], valid_response):
            raise ValueError("d1 must mask every valid response token")

        history = micro_batch["input_ids"].clone()
        history[:, :prompt_length] = noisy[:, :prompt_length]
        artifacts = self._build_block_diffusion_artifacts(
            micro_batch={**micro_batch, "input_ids": history},
            noisy_input_ids=noisy,
            target_mask=targets,
            p_mask=torch.ones_like(noisy, dtype=torch.float32),
        )
        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            token_nll = self._compute_block_diffusion_token_losses(artifacts)
            log_probs = scatter_compact_values_to_response(
                -token_nll, artifacts, response_length=response_length,
            ).unsqueeze(1)
        count = valid_response.sum(-1).clamp_min(1)
        score = (log_probs.sum(-1) / count[:, None]).unsqueeze(-1)
        score = score.expand_as(log_probs) * valid_response[:, None, :]
        entropy = -log_probs.exp() * log_probs if calculate_entropy else None
        return entropy, log_probs, score

    def _manual_clip_grad_norm_(self, parameters, max_norm, norm_type=2.0):
        if norm_type != 2.0:
            raise NotImplementedError("SDAR d1 supports L2 gradient clipping")
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if not gradients:
            return torch.zeros((), device=self.device_name)
        local_gradients = [grad.to_local() if isinstance(grad, DTensor) else grad
                           for grad in gradients]
        squared = torch.zeros((), device=local_gradients[0].device, dtype=torch.float32)
        for grad, local in zip(gradients, local_gradients):
            # Sum actual local shards; summing DTensors first already reduces
            # them globally and would double-count in the following all_reduce.
            replicas = 1
            if isinstance(grad, DTensor):
                for dimension, placement in enumerate(grad.placements):
                    if placement.is_replicate():
                        replicas *= grad.device_mesh.size(dimension)
            squared += local.float().square().sum() / replicas
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(squared)
        norm = squared.sqrt()
        if float(max_norm) > 0:
            coefficient = min(float(max_norm) / (norm.item() + 1e-6), 1.0)
            if coefficient < 1.0:
                for grad in local_gradients:
                    grad.mul_(coefficient)
        return norm

    def _optimizer_step(self):
        # A small local parameter probe distinguishes an actual update from
        # successful execution with zero GRPO advantages or rounded BF16 steps.
        name, parameter = next(
            (name, parameter) for name, parameter in self.actor_module.named_parameters()
            if name.endswith("self_attn.q_proj.lora_B.default.weight") and parameter.requires_grad
        )
        local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        before = local.detach().flatten()[:8192].clone()
        if hasattr(self,"train_ddp"):
            from sdar_guard import step
            ok, magnitude = step(self)
            norm = torch.tensor(magnitude,device=local.device,dtype=torch.float64)
            if not ok:
                self._d1_probe = {"actor/d1_probe_changed": 0, "actor/d1_probe_max_delta": 0.0}
                return norm
        else:
            norm = super()._optimizer_step()
        delta = local.detach().flatten()[:8192].float() - before.float()
        if not torch.isfinite(norm).item():
            raise FloatingPointError("Nonfinite LoRA gradient norm")
        self._d1_updates += 1
        save_now = (self._d1_updates % self.config.adapter_save_steps == 0 or
                    self._d1_updates == self.config.final_adapter_step)
        if self._d1_updates == 1 or save_now:
            from replica_training import verify_replicas
            verify_replicas(self.actor_module, self._d1_updates)
        self._d1_probe = {
            "actor/d1_probe_changed": int(torch.count_nonzero(delta).item()),
            "actor/d1_probe_max_delta": float(delta.abs().max().item()),
        }
        audit_dir = self.config.get("d1_audit_dir")
        if audit_dir:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            path = Path(audit_dir)
            path.mkdir(parents=True, exist_ok=True)
            with (path / f"optimizer-rank{rank}.jsonl").open("a") as handle:
                handle.write(json.dumps({"update": self._d1_updates, "rollout": self._guard_rollout, "view": self._guard_view, "parameter": name,
                                         "grad_norm": float(norm.item()),
                                         **self._d1_probe}) + "\n")
        if save_now:
            self._export_adapter(Path(audit_dir).parent, self._d1_updates)
        return norm

    def _export_adapter(self, run_dir, step):
        from safetensors.torch import save_file, load
        import os, tempfile
        import torch.distributed as dist
        rank = dist.get_rank()
        state = {}
        for name, parameter in self.actor_module.named_parameters():
            if not parameter.requires_grad:
                continue
            if ".lora_" not in name:
                raise ValueError(f"Trainable base weight: {name}")
            value = parameter.detach()
            if isinstance(value, DTensor):
                value = value.full_tensor()
            if rank == 0:
                state[name.replace(".default.", ".")] = value.cpu().contiguous()
        if rank == 0:
            if len(state) != 504 or not all(t.isfinite().all() for t in state.values()):
                raise RuntimeError("Incomplete or nonfinite SDAR-4B adapter")
            folder = run_dir / "adapters"
            folder.mkdir(exist_ok=True)
            cfg = self.actor_module.peft_config["default"]
            from copy import deepcopy
            export_cfg = deepcopy(cfg)
            export_cfg.inference_mode = True
            with tempfile.TemporaryDirectory(prefix=".stage-", dir=folder) as temp:
                p = Path(temp) / "adapter"
                p.mkdir()
                export_cfg.save_pretrained(str(p))
                save_file(state,str(p/"adapter_model.safetensors"),metadata={"format":"pt"})
                check = load((p/"adapter_model.safetensors").read_bytes())
                assert check.keys() == state.keys() and all(torch.equal(check[k],state[k]) for k in state)
                config_json = json.loads((p/"adapter_config.json").read_text())
                assert config_json["r"] == 128 and config_json["lora_alpha"] == 64
                p.rename(folder / f"checkpoint-{step}")
            print(f"Validated PEFT adapter at optimizer step {step}: {len(state)} tensors",flush=True)
        dist.barrier()

    def update_policy(self, data):
        self._guard_rollout = data.meta_info.get("guard_rollout",0)
        self._guard_view = data.meta_info.get("guard_view",0)
        metrics = OriginalD1Actor.update_policy(self, data)
        if hasattr(self,"train_ddp"):
            bounds = torch.tensor([self._d1_updates,-self._d1_updates], device=self.device_name)
            torch.distributed.all_reduce(bounds,op=torch.distributed.ReduceOp.MAX)
            high, neg_low = bounds.tolist()
            if high != -neg_low:
                raise RuntimeError("Ranks disagree on successful optimizer updates")
        metrics["actor/guard_updates"] = [self._d1_updates]
        metrics["actor/guard_skips"] = [self._guard_skips]
        for key, value in self._d1_probe.items():
            metrics[key] = [value]
        return metrics

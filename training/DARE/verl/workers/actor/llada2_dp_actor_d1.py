# SDAR-Rubric-RL: local experiment changes to the upstream DARE file.
"""Block-conditional d1 adapter for LLaDA2.x (M2T rollout).

Use DARE's original d1 prompt corruption and token-wise clipped objective.
The LLaDA2 BD3LM forward scores each fully masked response block with clean
previous response blocks as history. Prompt corruption is applied to BOTH
streams, preventing the clean history from exposing the original prompt.
There is no random response-noise timestep or ELBO importance weighting.
"""

import json
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor

from verl.workers.actor.block_diffusion_utils import scatter_compact_values_to_response
from verl.workers.actor.llada2_dp_actor_bgpo import DLLMDataParallelPPOActor as BlockActor
from verl.workers.actor.llada_dp_actor_d1 import DLLMDataParallelPPOActor as OriginalD1Actor


class DLLMDataParallelPPOActor(BlockActor):
    compute_log_prob = OriginalD1Actor.compute_log_prob

    def __init__(self, config, actor_module, actor_optimizer=None):
        super().__init__(config, actor_module, actor_optimizer)
        if self.mc_num != 1 or self.n_l != 1 or self.cfg_scale != 0:
            raise ValueError("LLaDA2 d1 requires mc_num=n_l=1 and cfg_scale=0")
        self._d1_updates = 0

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
            raise NotImplementedError("LLaDA2 d1 supports L2 gradient clipping")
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
            if name.endswith("query_key_value.weight")
        )
        local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        before = local.detach().flatten()[:8192].clone()
        norm = super()._optimizer_step()
        delta = local.detach().flatten()[:8192].float() - before.float()
        self._d1_updates += 1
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
                handle.write(json.dumps({"update": self._d1_updates, "parameter": name,
                                         "grad_norm": float(norm.item()),
                                         "moe_backend": getattr(self.actor_module.config, "dare_moe_backend", "original"),
                                         "grouped_moe_calls": sum(getattr(m, "_dare_grouped_calls", 0) for m in self.actor_module.modules()),
                                         **self._d1_probe}) + "\n")
        return norm

    def update_policy(self, data):
        metrics = OriginalD1Actor.update_policy(self, data)
        for key, value in self._d1_probe.items():
            metrics[key] = [value]
        return metrics

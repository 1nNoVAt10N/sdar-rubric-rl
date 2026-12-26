# SDAR-Rubric-RL: local experiment changes to the upstream DARE file.
"""Opt-in, differentiable grouped GEMM for the existing LLaDA2 expert parameters.

The sorting/temporary-stack/local-checkpoint design follows the Apache-2.0 ORL
LLaDA2 overlay: https://github.com/Introspective-Diffusion/ORL/blob/main/
training/overlays/llada2/modeling_llada2_moe.py . No parameters are replaced or
cached across optimizer steps. The original router and shared expert are reused.
"""

from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint


def _expert_gemms(block, tokens, offsets):
    # Stack is differentiable: gradients return to the original nn.Parameters,
    # retaining per-expert optimizer state and the existing checkpoint names.
    gate = torch.stack([expert.gate_proj.weight for expert in block.experts])
    up = torch.stack([expert.up_proj.weight for expert in block.experts])
    down = torch.stack([expert.down_proj.weight for expert in block.experts])
    gate_out = torch._grouped_mm(tokens, gate.transpose(1, 2), offs=offsets)
    up_out = torch._grouped_mm(tokens, up.transpose(1, 2), offs=offsets)
    activated = block.experts[0].act_fn(gate_out) * up_out
    return torch._grouped_mm(activated, down.transpose(1, 2), offs=offsets)


def grouped_moe_forward(self, hidden_states):
    if hidden_states.device.type != "cuda" or hidden_states.dtype != torch.bfloat16:
        raise RuntimeError("DARE grouped MoE requires CUDA BF16; no silent fallback")
    identity = hidden_states
    batch, length, hidden = hidden_states.shape
    indices, weights, router_logits = self.gate(hidden_states)
    tokens = hidden_states.reshape(-1, hidden)
    expert_ids = indices.reshape(-1)
    order = torch.argsort(expert_ids, stable=True)
    counts = torch.bincount(expert_ids, minlength=len(self.experts))
    offsets = counts.cumsum(0, dtype=torch.int32)
    sorted_tokens = tokens.index_select(0, order // self.num_experts_per_tok)

    def compute(value, ends):
        return _expert_gemms(self, value, ends)

    if self.training and torch.is_grad_enabled():
        # Avoid keeping another ~1.5 GiB of packed weights per decoder layer.
        sorted_output = checkpoint(compute, sorted_tokens, offsets, use_reentrant=False)
    else:
        sorted_output = compute(sorted_tokens, offsets)
    restored = torch.empty_like(sorted_output)
    restored[order] = sorted_output
    output = (restored.view(*weights.shape, hidden) * weights.unsqueeze(-1)).sum(1)
    output = output.to(tokens.dtype).view(batch, length, hidden)
    if self.config.num_shared_experts is not None:
        output = output + self.shared_experts(identity)
    self._dare_grouped_calls += 1
    return output, (router_logits.view(batch, length, -1), indices.view(batch, length, -1))


def apply_llada2_grouped_moe(model, backend=None):
    backend = backend or getattr(model.config, "dare_moe_backend", "original")
    if backend == "original":
        return 0
    if backend != "grouped":
        raise ValueError(f"Unknown LLaDA2 MoE backend: {backend}")
    if not hasattr(torch, "_grouped_mm"):
        raise RuntimeError("Installed PyTorch does not expose torch._grouped_mm")
    blocks = [module for module in model.modules()
              if module.__class__.__name__ == "LLaDA2MoeSparseMoeBlock"]
    if not blocks:
        raise RuntimeError("No LLaDA2 expert blocks found; grouped backend was not applied")
    for block in blocks:
        if not hasattr(block, "_dare_original_moe_forward"):
            block._dare_original_moe_forward = block.forward
        block._dare_grouped_calls = 0
        block.forward = MethodType(grouped_moe_forward, block)
    print(f"[DARE grouped MoE] enabled {len(blocks)} blocks; original expert parameters retained", flush=True)
    return len(blocks)

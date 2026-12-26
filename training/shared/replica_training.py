"""Full model replicas; DDP reduces trainable gradients after accumulation."""
import hashlib

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def lora_digest(model):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            digest.update(name.encode())
            digest.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def verify_replicas(model, update):
    own = lora_digest(model)
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, own)
    if len(set(values)) != 1:
        raise RuntimeError(f"LoRA replicas disagree after update {update}")
    if dist.get_rank() == 0:
        print(f"Verified {len(values)} identical full LoRA replicas at update {update}: {own}", flush=True)
    return own


def wrap_fresh(worker):
    model, opt = worker.actor.actor_module, worker.actor.actor_optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 504 and all(p.is_cuda for p in model.parameters())
    assert not opt.state and worker.actor._d1_updates == 0
    device = torch.cuda.current_device()
    worker.actor.train_ddp = DistributedDataParallel(model, device_ids=[device], output_device=device,
                          broadcast_buffers=False, gradient_as_bucket_view=True, init_sync=True)
    verify_replicas(model, 0)
    if dist.get_rank() == 0:
        print(f"Fresh SDAR-4B DDP: {sum(p.numel() for p in model.parameters())} parameters per GPU, "
              f"{sum(p.numel() for p in params)} trainable; empty AdamW, lr={opt.param_groups[0]['lr']}",flush=True)

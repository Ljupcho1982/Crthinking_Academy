"""Модул 13: DDP или FSDP2 со torchrun, токени во секунда, меморија по GPU, distributed checkpoint.
Пуштање на 2 GPU (на пример Kaggle T4 x2):
    torchrun --nproc_per_node 2 m13.py --mode ddp
    torchrun --nproc_per_node 2 m13.py --mode fsdp
Slurm (train.sbatch):
    #!/bin/bash
    #SBATCH --job-name=lora
    #SBATCH --nodes=1
    #SBATCH --gres=gpu:2
    #SBATCH --time=02:00:00
    #SBATCH --output=logs/%x-%j.out
    srun torchrun --nproc_per_node 2 m13.py --mode fsdp
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["ddp", "fsdp"], default="ddp")
p.add_argument("--steps", type=int, default=50)
args = p.parse_args()

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
torch.manual_seed(0)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n, self.f = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        return x + self.f(self.n(x))


class Model(nn.Module):
    def __init__(self, V=32000, d=1024, L=12):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.layers = nn.ModuleList(Block(d) for _ in range(L))
        self.head = nn.Linear(d, V, bias=False)

    def forward(self, x):
        h = self.emb(x)
        for l in self.layers:
            h = l(h)
        return self.head(h)


model = Model().cuda()
if args.mode == "ddp":
    from torch.nn.parallel import DistributedDataParallel as DDP
    model = DDP(model, device_ids=[local])
else:
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    mp = MixedPrecisionPolicy(param_dtype=torch.float16, reduce_dtype=torch.float32)  # T4 нема bf16
    for layer in model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
B, T = 4, 512
torch.cuda.reset_peak_memory_stats()
dist.barrier(); t0 = time.perf_counter()
for step in range(args.steps):
    x = torch.randint(0, 32000, (B, T), device="cuda")  # секој rank добива различни податоци
    with torch.autocast("cuda", dtype=torch.float16, enabled=(args.mode == "ddp")):
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1).float(), x[:, 1:].flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
torch.cuda.synchronize(); dist.barrier()
dt = time.perf_counter() - t0
tok_s = args.steps * B * (T - 1) * world / dt
mem = torch.cuda.max_memory_allocated() / 2**30
if rank == 0:  # печати само главниот процес
    print(f"{args.mode}: {world} GPU, {tok_s:,.0f} токени/с вкупно, {mem:.2f} GB максимум на GPU 0")

if args.mode == "fsdp":
    import torch.distributed.checkpoint as dcp
    dcp.save({"model": model.state_dict()}, checkpoint_id="runs/m13_ckpt")  # секој rank го пишува својот дел
    if rank == 0:
        print("distributed checkpoint зачуван во runs/m13_ckpt")
dist.destroy_process_group()

"""Модул 4: тренинг петља со AdamW, warmup + cosine, accumulation, clipping,
autocast и атомски checkpoint со продолжување.
Пуштање: uv run python m04.py          (нов тренинг)
         uv run python m04.py --resume (продолжува од runs/m04/ckpt.pt)
"""
import argparse
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--resume", action="store_true")
p.add_argument("--steps", type=int, default=1000)
args = p.parse_args()

CFG = dict(lr=3e-4, warmup=50, steps=args.steps, batch=16, accum=4, clip=1.0, wd=0.1, seed=0, out="runs/m04")
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
torch.manual_seed(CFG["seed"]); random.seed(CFG["seed"])

# Мал char-level модел на синтетички текст, за петљата да е во центар
text = ("метар " * 2000 + "ветер видливост облаци ") * 20
vocab = sorted(set(text)); stoi = {c: i for i, c in enumerate(vocab)}
data = torch.tensor([stoi[c] for c in text])
T, V = 64, len(vocab)


def get_batch(g):
    ix = torch.randint(len(data) - T - 1, (CFG["batch"],), generator=g)
    x = torch.stack([data[i:i + T] for i in ix]); y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x.to(dev), y.to(dev)


model = nn.Sequential(nn.Embedding(V, 128), nn.Linear(128, 256), nn.GELU(), nn.Linear(256, V)).to(dev)

decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]  # bias и норми без weight decay
opt = torch.optim.AdamW([{"params": decay, "weight_decay": CFG["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=CFG["lr"], betas=(0.9, 0.95))


def lr_lambda(step):
    if step < CFG["warmup"]:
        return (step + 1) / CFG["warmup"]
    prog = (step - CFG["warmup"]) / max(1, CFG["steps"] - CFG["warmup"])
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))  # cosine до 10%


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
scaler = torch.amp.GradScaler(enabled=(amp_dtype == torch.float16 and dev == "cuda"))
gen = torch.Generator().manual_seed(CFG["seed"])
step = 0
os.makedirs(CFG["out"], exist_ok=True)
ck = os.path.join(CFG["out"], "ckpt.pt")

if args.resume and os.path.exists(ck):
    s = torch.load(ck, map_location=dev, weights_only=False)
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
    scaler.load_state_dict(s["scaler"]); gen.set_state(s["gen"]); step = s["step"]
    print("продолжувам од чекор", step)


def save():
    tmp = ck + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "gen": gen.get_state(), "step": step, "cfg": CFG}, tmp)
    os.replace(tmp, ck)  # атомски: стариот checkpoint останува ако процесот падне


model.train()
while step < CFG["steps"]:
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(CFG["accum"]):
        x, y = get_batch(gen)
        with torch.autocast(dev, dtype=amp_dtype, enabled=(dev == "cuda")):
            loss = F.cross_entropy(model(x).view(-1, V), y.view(-1)) / CFG["accum"]
        scaler.scale(loss).backward()
        total += loss.item()
    scaler.unscale_(opt)
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"])
    scaler.step(opt); scaler.update(); sched.step(); step += 1
    if step % 50 == 0:
        print(f"чекор {step:5d}  loss {total:.4f}  grad_norm {gnorm:.3f}  lr {sched.get_last_lr()[0]:.2e}")
    if step % 200 == 0:
        save()
save()

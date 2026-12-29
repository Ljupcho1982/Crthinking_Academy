"""Модул 3: stride и view, сопствена autograd функција, gradcheck, меморија и torch.compile.
Пуштање: uv add torch  и  uv run python m03.py
"""
import time

import torch
import torch.nn as nn
import torch.utils.checkpoint

dev = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Тензорот е поглед врз меморија
x = torch.arange(24).reshape(4, 6)
t = x.transpose(0, 1)
print("shape", t.shape, "stride", t.stride(), "contiguous?", t.is_contiguous())
try:
    t.view(-1)
except RuntimeError as e:
    print("view не успеа:", str(e)[:60], "... затоа .contiguous().view(-1)")
print(t.contiguous().view(-1)[:6])


# 2) Сопствена autograd функција
class SiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        s = torch.sigmoid(x)
        ctx.save_for_backward(x, s)
        return x * s

    @staticmethod
    def backward(ctx, g):
        x, s = ctx.saved_tensors
        return g * (s * (1 + x * (1 - s)))


inp = torch.randn(8, 5, dtype=torch.float64, requires_grad=True)
print("gradcheck SiLU:", torch.autograd.gradcheck(SiLU.apply, (inp,)))


# 3) Меморија: autocast и gradient checkpointing
class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        return x + self.f(x)


class Net(nn.Module):
    def __init__(self, d=1024, n=8, ckpt=False):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d) for _ in range(n))
        self.ckpt = ckpt

    def forward(self, x):
        for b in self.blocks:
            x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False) if self.ckpt else b(x)
        return x


def measure(ckpt, amp):
    if dev != "cuda":
        return None
    torch.cuda.reset_peak_memory_stats()
    net = Net(ckpt=ckpt).to(dev)
    x = torch.randn(32, 512, 1024, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        loss = net(x).float().pow(2).mean()
    loss.backward()
    return torch.cuda.max_memory_allocated() / 2**20


for ckpt in (False, True):
    for amp in (False, True):
        mb = measure(ckpt, amp)
        print(f"checkpointing={ckpt} autocast={amp}:", f"{mb:.0f} MB" if mb else "(нема CUDA)")

# 4) torch.compile: спореди време
net = Net(d=512, n=4).to(dev)
x = torch.randn(16, 256, 512, device=dev)
fast = torch.compile(net)
for name, m in [("eager", net), ("compiled", fast)]:
    for _ in range(3):
        m(x).sum().backward()  # загревање, compile се случува тука
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        m(x).sum().backward()
    if dev == "cuda":
        torch.cuda.synchronize()
    print(name, f"{(time.perf_counter() - t0) / 10 * 1000:.1f} ms по чекор")

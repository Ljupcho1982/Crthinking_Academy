"""Модул 6: современ decoder-only трансформер: RMSNorm, RoPE, GQA со KV cache, SwiGLU, tied embeddings.
Пуштање: uv add torch  и  uv run python m06.py
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.g = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).type_as(x) * self.g


def rope_cache(T, d_head, base=10000.0, device=None):
    inv = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    ang = torch.outer(torch.arange(T, device=device).float(), inv)  # (T, d_head/2)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):  # x: (B, H, T, D)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, n_head, n_kv):
        super().__init__()
        self.h, self.kv, self.dh = n_head, n_kv, d // n_head
        self.q = nn.Linear(d, n_head * self.dh, bias=False)
        self.k = nn.Linear(d, n_kv * self.dh, bias=False)
        self.v = nn.Linear(d, n_kv * self.dh, bias=False)
        self.o = nn.Linear(n_head * self.dh, d, bias=False)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)  # QK-norm како Qwen3

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.qn(self.q(x).view(B, T, self.h, self.dh)).transpose(1, 2)
        k = self.kn(self.k(x).view(B, T, self.kv, self.dh)).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.dh).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        rep = self.h // self.kv  # GQA: секоја KV глава служи rep query глави
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(cache is None or T > 1))
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.gate, self.up, self.down = (nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False),
                                         nn.Linear(hidden, d, bias=False))

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, d, n_head, n_kv):
        super().__init__()
        self.n1, self.attn = RMSNorm(d), Attention(d, n_head, n_kv)
        self.n2, self.mlp = RMSNorm(d), SwiGLU(d, int(8 * d / 3 // 64 * 64))

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache)  # pre-norm резидуал
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, V=8000, d=384, L=6, n_head=6, n_kv=2, T_max=1024):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(Block(d, n_head, n_kv) for _ in range(L))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight  # tied embeddings
        cos, sin = rope_cache(T_max, d // n_head)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)

    def forward(self, idx, caches=None, pos=0):
        T = idx.shape[1]
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        x = self.emb(idx)
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, None if caches is None else caches[i])
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, idx, n, use_cache=True):
        caches = [dict() for _ in self.blocks] if use_cache else None
        logits = self(idx, caches)
        for _ in range(n):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], 1)
            logits = self(nxt, caches, pos=idx.shape[1] - 1) if use_cache else self(idx)
        return idx


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = GPT().to(dev).eval()
    print("параметри:", sum(p.numel() for p in m.parameters()) / 1e6, "M")

    # RoPE: q_m · k_n зависи само од m - n
    cos, sin = rope_cache(64, 32)
    q, k = torch.randn(1, 1, 1, 32), torch.randn(1, 1, 1, 32)
    dot = lambda a, b: (apply_rope(q, cos[a:a+1], sin[a:a+1]) * apply_rope(k, cos[b:b+1], sin[b:b+1])).sum()
    print("RoPE (5,2) vs (40,37):", float(dot(5, 2)), float(dot(40, 37)))

    x = torch.randint(0, 8000, (1, 16), device=dev)
    a, b = m.generate(x, 64, True), m.generate(x, 64, False)
    print("cache и без cache даваат исто:", torch.equal(a, b))
    for uc in (False, True):
        t0 = time.perf_counter(); m.generate(x, 256, uc); dt = time.perf_counter() - t0
        print(f"KV cache={uc}: {256 / dt:.0f} токени/с")

    L, kv, dh, Tctx = 36, 8, 128, 32768  # Qwen3-4B
    print(f"KV cache Qwen3-4B, bf16, {Tctx} токени: {2 * L * kv * dh * Tctx * 2 / 2**30:.2f} GiB")

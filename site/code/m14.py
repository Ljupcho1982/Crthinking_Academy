"""Модул 14: инференција на LLM. Roofline, големина на KV cache, мал декодер со и без KV cache, методи на семплирање,
speculative decoding (проверка дека распределбата не се менува), static наспроти continuous batching,
мерење TTFT и токени во секунда на вистински модел, и клиент за vLLM со повеќе адаптери.
Пуштање: uv add numpy                        и  uv run python m14.py lab     (работи на CPU, без преземање)
         uv add torch transformers           и  uv run python m14.py bench   (вистински модел, најдобро на GPU)
         uv add openai                       и  uv run python m14.py client  (бара vLLM сервер, види подолу)
Сервер:  vllm serve Qwen/Qwen3-4B --enable-lora --max-lora-rank 64 \
           --lora-modules occurrence=runs/qlora_r32 metar=runs/metar_round3
"""
import sys
import time

import numpy as np

rng = np.random.default_rng(0)
GB = 1024 ** 3


# ---------- 1. Roofline: колку брзо може да биде декодирањето ----------
def roofline(params_b, bytes_per_w, bw_gbs, tflops, kv_bytes_per_tok=0, ctx=0, batch=1):
    """Груба граница за decode: секој чекор ги чита сите тежини еднаш (за целиот batch) и KV cache на секое барање."""
    w = params_b * 1e9 * bytes_per_w
    kv = kv_bytes_per_tok * ctx * batch
    t_mem = (w + kv) / (bw_gbs * 1e9)                     # секунди по чекор, ако сме ограничени од меморијата
    t_cmp = 2 * params_b * 1e9 * batch / (tflops * 1e12)  # околу 2 FLOP по параметар по токен
    t = max(t_mem, t_cmp)
    return batch / t, ("меморија" if t_mem >= t_cmp else "пресметка")


# ---------- 2. Големина на KV cache ----------
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * bytes_per  # K и V, за секој слој


QWEN3_4B = dict(layers=36, heads=32, kv_heads=8, head_dim=128)  # од config.json на Qwen/Qwen3-4B


# ---------- 3. Мал декодер: зошто KV cache е задолжителен ----------
class TinyDecoder:
    def __init__(self, vocab=512, d=256, layers=4, heads=4):
        s = 0.02
        self.d, self.h, self.L = d, heads, layers
        self.emb = rng.normal(0, s, (vocab, d)).astype(np.float32)
        self.W = [dict(qkv=rng.normal(0, s, (d, 3 * d)).astype(np.float32), o=rng.normal(0, s, (d, d)).astype(np.float32),
                       up=rng.normal(0, s, (d, 4 * d)).astype(np.float32), down=rng.normal(0, s, (4 * d, d)).astype(np.float32))
                  for _ in range(layers)]

    def _attn(self, q, k, v):  # q: (h, t, dh), k,v: (h, T, dh), каузално само ако t > 1
        a = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])
        t, T = q.shape[1], k.shape[1]
        if t > 1:
            a = a + np.triu(np.full((t, T), -1e9, np.float32), k=T - t + 1)
        a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
        return a @ v

    def forward(self, ids, cache=None):
        x = self.emb[ids]  # (t, d)
        t, dh = len(ids), self.d // self.h
        new_cache = []
        for i, w in enumerate(self.W):
            q, k, v = np.split(x @ w["qkv"], 3, -1)
            q, k, v = (z.reshape(t, self.h, dh).transpose(1, 0, 2) for z in (q, k, v))
            if cache is not None:
                k = np.concatenate([cache[i][0], k], 1); v = np.concatenate([cache[i][1], v], 1)
            new_cache.append((k, v))
            y = self._attn(q, k, v).transpose(1, 0, 2).reshape(t, self.d)
            x = x + y @ w["o"]
            x = x + np.maximum(x @ w["up"], 0) @ w["down"]
        return x @ self.emb.T, new_cache

    def generate(self, prompt, n, use_cache=True):
        ids = list(prompt)
        logits, cache = self.forward(np.array(ids))
        for _ in range(n):
            nxt = int(logits[-1].argmax()); ids.append(nxt)
            if use_cache:
                logits, cache = self.forward(np.array([nxt]), cache)  # само новиот токен
            else:
                logits, _ = self.forward(np.array(ids))  # пак целата секвенца
        return ids


# ---------- 4. Семплирање ----------
def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


def sample_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0):
    """Ја враќа распределбата од која се семплира по сите филтри (за да се види што прават)."""
    if temperature == 0:
        p = np.zeros_like(logits); p[logits.argmax()] = 1; return p
    p = softmax(logits / temperature)
    if top_k:
        p[np.argsort(p)[:-top_k]] = 0
    if top_p < 1.0:
        order = np.argsort(-p); c = np.cumsum(p[order])
        keep = order[: np.searchsorted(c, top_p) + 1]; mask = np.zeros_like(p); mask[keep] = 1; p = p * mask
    if min_p > 0:
        p[p < min_p * p.max()] = 0
    return p / p.sum()


# ---------- 5. Speculative decoding: правилото за прифаќање ----------
def speculative_step(p, q, rng):
    """Еден токен: draft q предлага x, целниот модел p го прифаќа со веројатност min(1, p/q),
    инаку се семплира од остатокот max(0, p - q). Резултатот е точно распределен по p."""
    x = rng.choice(len(q), p=q)
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    r = np.maximum(p - q, 0); r /= r.sum()
    return rng.choice(len(p), p=r), False


def expected_tokens(alpha, k):
    """Очекуван број токени по еден forward на големиот модел, со k предлози и стапка на прифаќање alpha."""
    return (1 - alpha ** (k + 1)) / (1 - alpha)


# ---------- 6. Static наспроти continuous batching ----------
def simulate_batching(lengths, slots, continuous):
    """Секој чекор генерира по еден токен за секое активно барање. Враќа број чекори и искористеност на местата."""
    queue, active, steps, useful = list(lengths), [], 0, 0
    while queue or active:
        if continuous or not active:
            while queue and len(active) < slots:
                active.append(queue.pop(0))
        steps += 1
        useful += sum(1 for r in active if r > 0)  # место што навистина генерира токен
        active = [r - 1 for r in active]
        if continuous:
            active = [r for r in active if r > 0]
        elif all(r <= 0 for r in active):
            active = []  # static: новиот batch почнува дури кога ќе заврши најдолгото барање
    return steps, useful / (steps * slots)


def lab():
    print("== 1. Roofline за decode (еден корисник) ==")
    for name, bpw in [("bf16", 2), ("int8", 1), ("int4 (Q4)", 0.56)]:
        tps, lim = roofline(4.0, bpw, bw_gbs=256, tflops=60)
        print(f"  4B модел, {name:9s} на 256 GB/s: до {tps:5.0f} токени/с, ограничено од {lim}")
    for b in (1, 8, 32, 128):
        tps, lim = roofline(4.0, 0.56, 256, 60, kv_bytes_per_tok=kv_bytes_per_token(36, 8, 128), ctx=2048, batch=b)
        print(f"  batch {b:3d}, контекст 2048: вкупно {tps:7.0f} токени/с, ограничено од {lim}")

    print("\n== 2. KV cache за Qwen3-4B ==")
    c = QWEN3_4B
    per = kv_bytes_per_token(c["layers"], c["kv_heads"], c["head_dim"])
    mha = kv_bytes_per_token(c["layers"], c["heads"], c["head_dim"])
    print(f"  по токен: {per / 1024:.0f} KiB со GQA (8 KV глави), би било {mha / 1024:.0f} KiB со 32 глави (MHA)")
    for ctx in (2048, 8192, 32768):
        print(f"  {ctx:6d} токени: {per * ctx / GB:5.2f} GiB во bf16, {per * ctx / 2 / GB:5.2f} GiB во fp8")

    print("\n== 3. Генерирање со и без KV cache (мал декодер, CPU) ==")
    m = TinyDecoder()
    prompt = rng.integers(0, 512, 128)
    t0 = time.perf_counter(); a = m.generate(prompt, 64, use_cache=True); t1 = time.perf_counter()
    b = m.generate(prompt, 64, use_cache=False); t2 = time.perf_counter()
    print(f"  со cache {(t1 - t0) * 1000:6.0f} ms, без cache {(t2 - t1) * 1000:6.0f} ms, ист излез: {a == b}")

    print("\n== 4. Семплирање: што останува по филтрите ==")
    logits = np.array([5.0, 4.6, 4.0, 3.0, 2.0, 1.0, 0.5, 0.0, -1.0, -2.0])
    for kw in [dict(temperature=0), dict(temperature=1.0), dict(temperature=0.5), dict(top_k=3),
               dict(top_p=0.9), dict(min_p=0.1), dict(temperature=1.5, min_p=0.1)]:
        p = sample_probs(logits, **kw)
        print(f"  {str(kw):34s} кандидати {int((p > 0).sum()):2d}, најверојатен {p.max():.2f}")

    print("\n== 5. Speculative decoding ==")
    V = 8
    p = softmax(rng.normal(0, 1.5, V)); q = softmax(np.log(p) + rng.normal(0, 0.7, V))
    r = np.random.default_rng(1)
    outs, acc = zip(*(speculative_step(p, q, r) for _ in range(200_000)))
    emp = np.bincount(outs, minlength=V) / len(outs)
    print(f"  најголема разлика меѓу добиената распределба и p: {np.abs(emp - p).max():.4f} (шум од семплирање)")
    alpha = float(np.mean(acc))
    print(f"  стапка на прифаќање {alpha:.2f}; теорија: сума од min(p, q) = {np.minimum(p, q).sum():.2f}")
    for k in (2, 4, 8):
        print(f"  k={k}: во просек {expected_tokens(alpha, k):.2f} токени по чекор на големиот модел")

    print("\n== 6. Static наспроти continuous batching ==")
    lengths = list(rng.integers(20, 400, 64))
    for cont in (False, True):
        steps, util = simulate_batching(lengths, slots=8, continuous=cont)
        print(f"  {'continuous' if cont else 'static    '}: {steps:5d} чекори, искористеност {util:.0%}")


def bench(name, prompt_tokens=100, new=128, assistant=None):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="auto")
    ids = torch.randint(100, 20000, (1, prompt_tokens), device=m.device)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    m.generate(ids, max_new_tokens=2, do_sample=False)  # загревање
    sync(); t0 = time.perf_counter()
    m.generate(ids, max_new_tokens=1, do_sample=False)
    sync(); ttft = time.perf_counter() - t0
    kw = dict(assistant_model=assistant) if assistant is not None else {}
    t0 = time.perf_counter()
    m.generate(ids, max_new_tokens=new, min_new_tokens=new, do_sample=False, **kw)
    sync(); dt = time.perf_counter() - t0
    tpot = (dt - ttft) / (new - 1)
    print(f"{name:20s} prompt {prompt_tokens:5d}  TTFT {ttft * 1000:7.1f} ms  TPOT {tpot * 1000:6.1f} ms  "
          f"{new / dt:6.1f} токени/с" + ("  (assisted)" if assistant is not None else ""))
    if torch.cuda.is_available():
        print(f"{'':20s} VRAM максимум {torch.cuda.max_memory_allocated() / GB:.2f} GiB")
    return m


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "lab"
    if mode == "lab":
        lab()
    elif mode == "bench":
        import torch
        from transformers import AutoModelForCausalLM
        for n in (100, 2000):
            bench("Qwen/Qwen3-0.6B", n)
        draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.bfloat16, device_map="auto")
        bench("Qwen/Qwen3-4B", 100)
        bench("Qwen/Qwen3-4B", 100, assistant=draft)  # ист излез како greedy, побрзо ако draft погодува
    else:
        from openai import OpenAI
        client = OpenAI(base_url="http://localhost:8000/v1", api_key="local")
        for adapter, text in [("occurrence", "During climb the crew received a TCAS RA..."),
                              ("metar", "LWSK 291200Z 27010KT 9999 FEW030 05/M02 Q1021")]:
            t0 = time.perf_counter()
            r = client.chat.completions.create(model=adapter, messages=[{"role": "user", "content": text}],
                                               max_tokens=200, temperature=0)
            print(adapter, f"{time.perf_counter() - t0:.2f}s", r.choices[0].message.content[:120])

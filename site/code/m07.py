"""Модул 7: читање config.json, сметка на параметри, KV cache и VRAM за QLoRA, табела за избор на модел.
Пуштање: uv add huggingface_hub  и  uv run python m07.py
Ги презема само config.json фајловите, не тежините.
"""
import json

from huggingface_hub import hf_hub_download

MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B", "HuggingFaceTB/SmolLM3-3B"]


def params_from_config(c):
    d, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    h, kv = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
    dh = c.get("head_dim", d // h)
    ff = c["intermediate_size"]
    attn = d * h * dh + 2 * d * kv * dh + h * dh * d
    mlp = 3 * d * ff  # SwiGLU: gate, up, down
    emb = V * d * (1 if c.get("tie_word_embeddings") else 2)
    return L * (attn + mlp) + emb, (L, kv, dh)


def lora_params(c, r):
    d, L = c["hidden_size"], c["num_hidden_layers"]
    h, kv = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
    dh, ff = c.get("head_dim", d // h), c["intermediate_size"]
    shapes = [(d, h * dh), (d, kv * dh), (d, kv * dh), (h * dh, d), (d, ff), (d, ff), (ff, d)]  # all-linear
    return L * sum(r * (i + o) for i, o in shapes)


print(f"{'модел':30s} {'парам.':>8s} {'KV/токен':>9s} {'4-bit':>7s} {'LoRA r16':>9s} {'QLoRA VRAM':>11s}")
for name in MODELS:
    c = json.load(open(hf_hub_download(name, "config.json")))
    N, (L, kv, dh) = params_from_config(c)
    kv_tok = 2 * L * kv * dh * 2  # bf16 бајти по токен
    w4 = N * 0.5 / 2**30 * 1.07  # NF4 + скали
    lp = lora_params(c, 16)
    # груба проценка: тежини + адаптер со Adam (bf16 + 2 fp32) + активации со checkpointing за 2048 токени
    act = 2048 * c["hidden_size"] * c["num_hidden_layers"] * 2 * 4 / 2**30
    vram = w4 + lp * (2 + 8) / 2**30 + act + 0.8
    print(f"{name:30s} {N/1e9:7.2f}B {kv_tok/1024:7.0f}KB {w4:6.1f}G {lp/1e6:8.1f}M {vram:9.1f} GB")

print("\nЛиценцата и отвореноста не се во config.json: прочитај ја model card за секој модел.")

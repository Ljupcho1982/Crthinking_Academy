"""Модул 15: скелет за експеримент за проект 7: мрежа од конфигурации, seed-ови, CSV, графици,
и ранг за attention-only со ист број параметри како all-linear.
Пуштање: uv add pyyaml matplotlib  и  uv run python m15.py plan | plot
"""
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import yaml

# Qwen3-0.6B: d=1024, 28 слоја, 16 Q и 8 KV глави, head_dim 128, intermediate 3072
d, L, hq, hkv, dh, ff = 1024, 28, 16, 8, 128, 3072
attn = [(d, hq * dh), (d, hkv * dh), (d, hkv * dh), (hq * dh, d)]
mlp = [(d, ff), (d, ff), (ff, d)]
per_r = lambda shapes: L * sum(i + o for i, o in shapes)  # параметри по единица ранг


def matched_rank(r_all):
    target = r_all * per_r(attn + mlp)
    return round(target / per_r(attn)), target


GRID = {
    "h1": [dict(target="all-linear", r=16), dict(target="attention", r=matched_rank(16)[0])],
    "h2_lora": [dict(method="lora", lr=lr) for lr in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)],
    "h2_full": [dict(method="full", lr=lr) for lr in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4)],
}
SEEDS = (0, 1, 2)
STEPS = 1000


def plan():
    runs = []
    for exp, cfgs in GRID.items():
        for cfg, seed in itertools.product(cfgs, SEEDS):
            runs.append({"exp": exp, "seed": seed, "steps": STEPS, "model": "Qwen/Qwen3-0.6B", **cfg})
    Path("configs").mkdir(exist_ok=True)
    Path("configs/all.yaml").write_text(yaml.safe_dump(runs, allow_unicode=True), encoding="utf-8")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"{len(runs)} runs, commit {commit or 'нема git'}; attention-only ранг за ист буџет: {matched_rank(16)}")
    # run_all.sh: for i in $(seq 0 N); do python train.py --config configs/all.yaml --index $i; done
    # train.py на крајот: append во results.csv: exp, method, target, r, lr, seed, eval_loss, commit


def plot():
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open("results.csv", encoding="utf-8")))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for method in ("lora", "full"):
        pts = [r for r in rows if r["exp"].startswith("h2") and r["method"] == method]
        lrs = sorted({float(r["lr"]) for r in pts})
        vals = [[float(r["eval_loss"]) for r in pts if float(r["lr"]) == lr] for lr in lrs]
        m = [sum(v) / len(v) for v in vals]
        ax[1].errorbar(lrs, m, yerr=[[a - min(v) for a, v in zip(m, vals)], [max(v) - a for a, v in zip(m, vals)]],
                       marker="o", label=method, capsize=3)
    ax[1].set_xscale("log"); ax[1].set_xlabel("learning rate"); ax[1].set_ylabel("eval loss"); ax[1].legend()
    h1 = {}
    for r in rows:
        if r["exp"] == "h1":
            h1.setdefault(r["target"], []).append(float(r["eval_loss"]))
    names = list(h1)
    ax[0].bar(names, [sum(v) / len(v) for v in h1.values()],
              yerr=[[sum(v) / len(v) - min(v) for v in h1.values()], [max(v) - sum(v) / len(v) for v in h1.values()]],
              capsize=4)
    ax[0].set_ylabel("eval loss"); ax[0].set_title("Х1: ист број параметри")
    fig.tight_layout(); fig.savefig("results.png", dpi=150)
    print("results.png зачуван")


if __name__ == "__main__":
    {"plan": plan, "plot": plot}[sys.argv[1] if len(sys.argv) > 1 else "plan"]()

"""Модул 1: конфигурација, seed, тајмер и генератор за JSONL.
Пуштање: uv add pyyaml numpy  (torch е опционален)
         uv run python m01.py
"""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml


@dataclass(frozen=True)
class TrainConfig:
    model: str = "Qwen/Qwen3-0.6B"
    lr: float = 2e-4
    r: int = 16
    alpha: int = 16
    epochs: int = 2
    batch: int = 8
    seed: int = 42
    out_dir: str = "runs/exp1"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:  # грешка во име на поле не смее да помине тивко
            raise ValueError(f"Непознати полиња: {sorted(unknown)}")
        return cls(**data)

    def save(self, out: str | Path) -> None:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "config.yaml").write_text(yaml.safe_dump(asdict(self)), encoding="utf-8")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


@contextmanager
def timer(name: str) -> Iterator[None]:
    try:
        import torch
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    except ImportError:
        sync = lambda: None  # noqa: E731
    sync()
    t0 = time.perf_counter()
    yield
    sync()  # без ова мериш само праќање на кернелите
    print(f"{name}: {time.perf_counter() - t0:.4f} s")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    bad = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                bad += 1
    if bad:
        print(f"Прескокнати неважечки редови: {bad}")


if __name__ == "__main__":
    cfg = TrainConfig(lr=1e-4)
    cfg.save("runs/demo")
    print(TrainConfig.from_yaml("runs/demo/config.yaml"))
    seed_everything(cfg.seed)

    Path("runs/demo/data.jsonl").write_text('{"a": 1}\nnot json\n{"a": 2}\n', encoding="utf-8")
    print(list(read_jsonl("runs/demo/data.jsonl")))

    lengths = np.random.randint(5, 60, size=1_000_000)
    with timer("Python процентил"):
        s = sorted(lengths.tolist()); _ = s[int(0.95 * len(s))]
    with timer("NumPy процентил"):
        _ = np.percentile(lengths, 95)

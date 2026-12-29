"""Модул 12: детектор за нестабилност од логови, избор на checkpoint, bootstrap интервали и спарена споредба.
Пуштање: uv add numpy  и  uv run python m12.py
Логовите се листа од dict како што ги дава trainer.state.log_history.
"""
import numpy as np

rng = np.random.default_rng(0)


def find_spikes(log, key="grad_norm", window=20, z=4.0):
    """Чекори каде вредноста е z стандардни отстапувања над подвижниот медијан."""
    xs = [(r["step"], r[key]) for r in log if key in r]
    out = []
    for i in range(window, len(xs)):
        past = np.array([v for _, v in xs[i - window:i]])
        med, mad = np.median(past), np.median(np.abs(past - np.median(past))) + 1e-8
        if (xs[i][1] - med) / (1.4826 * mad) > z:
            out.append(xs[i][0])
    return out


def best_checkpoint(log, metric="eval_accuracy", higher=True):
    ev = [r for r in log if metric in r]
    return (max if higher else min)(ev, key=lambda r: r[metric])["step"]


def bootstrap_ci(correct, n_boot=2000, alpha=0.05):
    correct = np.asarray(correct, float)
    idx = rng.integers(0, len(correct), (n_boot, len(correct)))
    means = correct[idx].mean(1)
    return correct.mean(), np.quantile(means, alpha / 2), np.quantile(means, 1 - alpha / 2)


def paired_bootstrap(a, b, n_boot=2000):
    """a, b: 0/1 по пример за истиот тест-сет. Враќа разлика и интервал."""
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(1)
    return d.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


if __name__ == "__main__":
    log = []
    for s in range(1, 400):
        g = 1.0 + 0.1 * rng.standard_normal() + (8.0 if s in (250, 251) else 0.0)
        log.append({"step": s, "loss": 2.0 * np.exp(-s / 150) + 0.3, "grad_norm": g})
        if s % 50 == 0:
            log.append({"step": s, "eval_accuracy": 0.6 + 0.2 * (1 - np.exp(-s / 120)) - 0.0004 * max(0, s - 250)})
    print("скокови во grad_norm на чекори:", find_spikes(log))
    print("најдобар checkpoint:", best_checkpoint(log))

    n = 150
    base = rng.random(n) < 0.74
    adapter = base | (rng.random(n) < 0.08)  # адаптерот поправа дел од грешките
    for name, c in [("baseline", base), ("адаптер", adapter)]:
        m, lo, hi = bootstrap_ci(c)
        print(f"{name:9s} {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    d, lo, hi = paired_bootstrap(adapter, base)
    print(f"спарена разлика {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    print("SE за p=0,8 на n=150:", np.sqrt(0.8 * 0.2 / 150))

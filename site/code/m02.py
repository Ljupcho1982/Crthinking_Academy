"""Модул 2: SVD апроксимација, стабилен softmax и cross-entropy, проверка на градиент.
Пуштање: uv add numpy  и  uv run python m02.py
"""
import numpy as np

rng = np.random.default_rng(0)


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)  # стабилност: exp никогаш не прелева
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z, axis=-1):
    m = z.max(axis=axis, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=axis, keepdims=True))


def cross_entropy(logits, y):
    return -log_softmax(logits)[np.arange(len(y)), y].mean()


def grad_cross_entropy(logits, y):
    g = softmax(logits)
    g[np.arange(len(y)), y] -= 1.0
    return g / len(y)  # softmax(z) - onehot(y), поделено со batch


def numerical_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + h; fp = f(x)
        x[idx] = old - h; fm = f(x)
        x[idx] = old
        g[idx] = (fp - fm) / (2 * h)
    return g


def low_rank_error(W, ranks):
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    out = {}
    for r in ranks:
        Wr = (U[:, :r] * S[:r]) @ Vt[:r]
        out[r] = np.linalg.norm(W - Wr) / np.linalg.norm(W)
    return out


if __name__ == "__main__":
    logits = rng.normal(size=(4, 7)); y = np.array([0, 3, 6, 2])
    a = grad_cross_entropy(logits.copy(), y)
    n = numerical_grad(lambda z: cross_entropy(z, y), logits.copy())
    print("макс. разлика аналитички vs нумерички:", np.abs(a - n).max())

    print("ln(V) за V=50.000:", np.log(50_000))
    big = np.array([[1000.0, 1001.0, 999.0]])
    print("стабилен softmax на големи logits:", softmax(big))

    d = 512
    W_rand = rng.normal(size=(d, d))
    # матрица со брзо опаѓачки сингуларни вредности, како ΔW по fine-tuning
    U, _ = np.linalg.qr(rng.normal(size=(d, d)))
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    W_low = (U * (0.8 ** np.arange(d))) @ V.T
    for name, W in [("случајна", W_rand), ("опаѓачки спектар", W_low)]:
        errs = low_rank_error(W, [1, 4, 16, 64])
        print(name, {r: round(e, 4) for r, e in errs.items()})

    d_in, d_out, r = 4096, 4096, 16
    print("LoRA параметри:", r * (d_in + d_out), "наспроти", d_in * d_out)

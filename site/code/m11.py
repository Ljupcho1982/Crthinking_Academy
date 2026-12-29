"""Модул 11: нормализација, точна и MinHash дедупликација, проверка за контаминација,
и STaR јамка со проверувач (скелет за проект 4).
Пуштање: uv run python m11.py   (само стандардна библиотека)
"""
import hashlib
import random
import re
import unicodedata
from collections import defaultdict


def normalize(t):
    t = unicodedata.normalize("NFC", t)
    return re.sub(r"\s+", " ", t).strip().upper()


def exact_dedup(rows):
    seen, out = set(), []
    for r in rows:
        h = hashlib.sha1(normalize(r).encode()).hexdigest()
        if h not in seen:
            seen.add(h); out.append(r)
    return out


def shingles(t, n=3):
    w = normalize(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def minhash(sh, k=64, seed=1):
    rnd = random.Random(seed)
    salts = [rnd.getrandbits(32) for _ in range(k)]
    return [min(int(hashlib.md5(f"{s}{x}".encode()).hexdigest()[:8], 16) for x in sh) for s in salts]


def near_dups(rows, k=64, bands=16, thr=0.8):
    sigs = [minhash(shingles(r), k) for r in rows]
    rows_per = k // bands
    buckets = defaultdict(list)
    for i, s in enumerate(sigs):
        for b in range(bands):
            buckets[(b, tuple(s[b * rows_per:(b + 1) * rows_per]))].append(i)
    pairs = set()
    for ids in buckets.values():
        for a in ids:
            for b in ids:
                if a < b:
                    j = len(shingles(rows[a]) & shingles(rows[b])) / len(shingles(rows[a]) | shingles(rows[b]))
                    if j >= thr:
                        pairs.add((a, b, round(j, 2)))
    return sorted(pairs)


def contamination(train, test, n=13):
    grams = set()
    for t in train:
        w = normalize(t).split()
        grams |= {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    hit = [t for t in test if any(" ".join(normalize(t).split()[i:i + n]) in grams
                                  for i in range(len(normalize(t).split()) - n + 1))]
    return len(hit) / max(1, len(test))


def star_round(model_generate, verifier, prompts, originals, k=2, cap_per_class=None):
    """Еден круг: генерирај k одговори по prompt, задржи само точните, измешај со оригиналите."""
    kept = []
    for p in prompts:
        for out in model_generate(p, k):
            if verifier(p, out):
                kept.append({"prompt": p, "answer": out})
    kept = exact_dedup_dicts(kept)
    if cap_per_class:
        kept = cap(kept, cap_per_class)
    return originals + kept  # оригиналните секогаш остануваат: заштита од колапс


def exact_dedup_dicts(rows):
    seen, out = set(), []
    for r in rows:
        key = normalize(r["prompt"] + "||" + r["answer"])
        if key not in seen:
            seen.add(key); out.append(r)
    return out


def cap(rows, n, key=lambda r: r["prompt"][:4]):  # на пример по аеродром (ICAO код)
    c, out = defaultdict(int), []
    for r in rows:
        if c[key(r)] < n:
            c[key(r)] += 1; out.append(r)
    return out


if __name__ == "__main__":
    data = ["LWSK 291200Z 27010KT 9999 FEW030 05/M02 Q1021",
            "LWSK 291200Z 27010KT 9999 FEW030 05/M02 Q1021",
            "lwsk  291200Z 27010KT 9999 FEW030 05/M02   Q1021",
            "LWSK 291230Z 27011KT 9999 FEW030 05/M02 Q1021",
            "LWOH 291200Z 00000KT 0300 FG VV001 M01/M01 Q1030"]
    print("по точна дедупликација:", len(exact_dedup(data)), "од", len(data))
    print("речиси-дупликати (Jaccard >= 0,2 на 3-грами):", near_dups(data, thr=0.2))
    print("контаминација:", contamination(data[:3], data[3:], n=5))

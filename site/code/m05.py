"""Модул 5: fertility по модели, BPE од нула и top-p / min-p семплирање.
Пуштање: uv add torch transformers  и  uv run python m05.py
"""
from collections import Counter

import torch
from transformers import AutoTokenizer

MK = ["Авионот слета на писта два-четири во Скопје.", "Видливоста е намалена поради магла.",
      "Пилотот пријави турбуленција на ниво на лет три-пет-нула.", "Ветерот дува од запад со дваесет јазли.",
      "Контролата му одобри на екипажот директен лет."]
EN = ["The aircraft landed on runway two-four in Skopje.", "Visibility is reduced due to fog.",
      "The pilot reported turbulence at flight level three-five-zero.", "Wind from the west at twenty knots.",
      "Control cleared the crew for a direct route."]

MODELS = ["Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolLM3-3B"]  # додај и други што ги имаш


def fertility(tok, sents):
    toks = sum(len(tok(s, add_special_tokens=False).input_ids) for s in sents)
    words = sum(len(s.split()) for s in sents)
    return toks / words


for name in MODELS:
    tok = AutoTokenizer.from_pretrained(name)
    print(f"{name:32s} МК {fertility(tok, MK):.2f}  EN {fertility(tok, EN):.2f}  токени/збор")
    print("   пример:", tok.convert_ids_to_tokens(tok(MK[0], add_special_tokens=False).input_ids)[:12])


# BPE од нула на бајти (по minbpe), за учење
def train_bpe(text, n_merges):
    ids = list(text.encode("utf-8"))
    merges = {}
    for k in range(n_merges):
        pairs = Counter(zip(ids, ids[1:]))
        if not pairs:
            break
        pair = pairs.most_common(1)[0][0]
        new = 256 + k
        merges[pair] = new
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return merges


def encode(text, merges):
    ids = list(text.encode("utf-8"))
    for pair, new in merges.items():  # редоследот на спојувања е важен
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return ids


corpus = " ".join(MK) * 50  # замени со 1 до 5 MB твој македонски текст
merges = train_bpe(corpus, 300)
mine = sum(len(encode(s, merges)) for s in MK) / sum(len(s.split()) for s in MK)
print(f"твој BPE (300 спојувања): {mine:.2f} токени/збор, суви бајти: {sum(len(s.encode()) for s in MK) / sum(len(s.split()) for s in MK):.2f}")


# Семплирање
def sample(logits, temperature=1.0, top_p=None, min_p=None):
    if temperature == 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, dim=-1)
    if min_p is not None:
        probs = torch.where(probs >= min_p * probs.max(), probs, torch.zeros_like(probs))
    if top_p is not None:
        sp, si = probs.sort(descending=True)
        keep = sp.cumsum(0) - sp < top_p  # најмалиот сет со збир >= top_p
        probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1))


logits = torch.tensor([3.0, 2.5, 1.0, 0.2, -1.0, -2.0])
for kw in [dict(temperature=0), dict(temperature=0.7, top_p=0.9), dict(temperature=1.0, min_p=0.1)]:
    picks = Counter(sample(logits, **kw) for _ in range(2000))
    print(kw, dict(sorted(picks.items())))

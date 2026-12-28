"""Fine-tune the classifier on a mix of data files and set its threshold on dev."""
import argparse
import json
import math
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from .common import DATA, RUNS, read_jsonl
from .metrics import rates, threshold_at_fpr

BASE, MAX_LEN, BATCH = "answerdotai/ModernBERT-base", 512, 16
TARGET_FPRS = (0.01, 0.05)          # the first is the primary operating point
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = torch.bfloat16 if DEVICE == "cuda" else torch.float32


def encode(tok, texts):
    return tok(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)


@torch.no_grad()
def predict(model, tok, texts, batch=64):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros(len(texts))
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        with torch.autocast(DEVICE, dtype=AMP):
            logits = model(**encode(tok, [texts[j] for j in idx])).logits
        out[idx] = logits.float().softmax(-1)[:, 1].cpu().numpy()
    return out


def load_run(name):
    path = RUNS / name
    model = AutoModelForSequenceClassification.from_pretrained(path / "model").to(DEVICE)
    return model, AutoTokenizer.from_pretrained(path / "model"), json.loads((path / "meta.json").read_text())


def batches(rows, rng):
    """Shuffled batches of similar-length texts, so little compute goes to padding."""
    order, chunk, out = rng.permutation(len(rows)), BATCH * 50, []
    for i in range(0, len(order), chunk):
        part = sorted(order[i:i + chunk], key=lambda j: len(rows[j]["text"]))
        out += [part[k:k + BATCH] for k in range(0, len(part), BATCH)]
    return [[rows[j] for j in out[b]] for b in rng.permutation(len(out))]


def load_part(spec, seed):
    """"fit" is the whole file; "fit@150" is a random 150 rows of it, nested across sizes."""
    name, _, n = spec.partition("@")
    rows = read_jsonl(DATA / f"{name}.jsonl")
    if n:
        random.Random(seed).shuffle(rows)
        rows = rows[:int(n)]
    return rows


def train(name, files, seed=0, epochs=3, min_steps=700, lr=3e-5, real_repeat=3):
    set_seed(seed)
    parts = {f: load_part(f, seed) for f in files}
    # with synthetic data in the mix, repeat real rows so they are not drowned out
    rows = [r for f, p in parts.items() for r in p * (real_repeat if f.startswith("fit") and len(files) > 1 else 1)]
    dev = read_jsonl(DATA / "dev.jsonl")
    y_dev = [r["label"] for r in dev]
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2).to(DEVICE)
    per_epoch = math.ceil(len(rows) / BATCH)
    epochs = max(epochs, math.ceil(min_steps / per_epoch))   # small sets get as many updates as they need
    steps = epochs * per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    rng, best = np.random.default_rng(seed), -1.0
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        for batch in batches(rows, rng):
            with torch.autocast(DEVICE, dtype=AMP):
                loss = model(**encode(tok, [r["text"] for r in batch]),
                             labels=torch.tensor([r["label"] for r in batch], device=DEVICE)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
        if (epoch + 1) % max(1, epochs // 10) and epoch + 1 < epochs:
            continue                                         # tiny sets: about 10 checks, not one per epoch
        scores = predict(model, tok, [r["text"] for r in dev])
        auc = roc_auc_score(y_dev, scores)
        if auc > best:                                       # keep the best epoch by dev AUC
            best = auc
            points = {}
            for target in TARGET_FPRS:
                thr = threshold_at_fpr(y_dev, scores, target)
                recall, fpr = rates(y_dev, scores, thr)
                points[str(target)] = {"threshold": thr, "dev_recall": recall, "dev_fpr": fpr}
            meta = {"name": name, "files": files, "sizes": {f: len(p) for f, p in parts.items()},
                    "seed": seed, "epoch": epoch + 1, "epochs": epochs, "dev_auc": auc,
                    "points": points}
            model.save_pretrained(out / "model")
            tok.save_pretrained(out / "model")
            (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{name}: {meta['sizes']} best epoch {meta['epoch']}/{epochs} dev AUC {best:.4f} "
          + ", ".join(f"recall {p['dev_recall']:.3f} at FPR {p['dev_fpr']:.3f}" for p in meta["points"].values()),
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--files", nargs="+", required=True, help="names in data/, e.g. fit synth")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.name, a.files, a.seed)

"""Shared IO and near-duplicate detection."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RUNS = ROOT / "data", ROOT / "runs"
ATTACK, BENIGN = 1, 0


def row(text, label, source, **extra):
    text = text.strip()
    rid = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:16]
    return {"id": rid, "text": text, "label": int(label), "source": source, **extra}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def shingles(text, n=4):
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return {" ".join(words) or text.strip().lower()}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


class NearDupIndex:
    """Exact Jaccard search over word 4-grams, using an inverted index."""

    def __init__(self, threshold=0.5, texts=()):
        self.threshold, self.sizes, self.posting = threshold, [], defaultdict(list)
        for t in texts:
            self.add(t)

    def add(self, text):
        s = shingles(text)
        for g in s:
            self.posting[g].append(len(self.sizes))
        self.sizes.append(len(s))

    def hit(self, text):
        s = shingles(text)
        shared = Counter(i for g in s for i in self.posting.get(g, ()))
        return any(c / (len(s) + self.sizes[i] - c) >= self.threshold for i, c in shared.items())


def drop_near(rows, reference, threshold=0.5):
    """Rows that are not near-duplicates of anything in `reference`."""
    index = NearDupIndex(threshold, (r["text"] for r in reference))
    return [r for r in rows if not index.hit(r["text"])]


def dedupe(rows, threshold=0.7):
    index, kept = NearDupIndex(threshold), []
    for r in rows:
        if not index.hit(r["text"]):
            index.add(r["text"])
            kept.append(r)
    return kept

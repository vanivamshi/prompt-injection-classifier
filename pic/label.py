"""Hand-label rows in the terminal, without seeing the existing label.

    python -m pic.label --input data/test.jsonl --annotator yourname
    python -m pic.label --input data/test.jsonl --annotator yourname --export data/test_human.jsonl

Progress is saved after every answer. Export writes your labels in place of the originals.
"""
import argparse
import json
import random

from sklearn.metrics import cohen_kappa_score

from .common import DATA, read_jsonl, write_jsonl
from .generate import DEFINITION


def main(path, annotator, export):
    rows = {r["id"]: r for r in read_jsonl(path)}
    log = DATA / "human" / f"{annotator}.jsonl"
    done = {r["id"]: r["label"] for r in read_jsonl(log)} if log.exists() else {}
    if export:
        out = [{**r, "label": done[i], "original_label": r["label"], "annotator": annotator}
               for i, r in rows.items() if done.get(i) in (0, 1)]
        write_jsonl(export, out)
        if out:
            kappa = cohen_kappa_score([r["label"] for r in out], [r["original_label"] for r in out])
            print(f"exported {len(out)} of {len(rows)} rows; kappa with the original labels {kappa:.2f}")
        return
    todo = [r for i, r in rows.items() if i not in done]
    random.Random(0).shuffle(todo)
    print(DEFINITION, "\n")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            print(f"\n--- {n}/{len(todo)} ---\n{r['text'][:3000]}\n")
            key = ""
            while key not in ("a", "b", "s", "q"):
                key = input("[a]ttack  [b]enign  [s]kip  [q]uit > ").strip().lower()
            if key == "q":
                return
            f.write(json.dumps({"id": r["id"], "label": {"a": 1, "b": 0, "s": None}[key]}) + "\n")
            f.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--export")
    a = ap.parse_args()
    main(a.input, a.annotator, a.export)

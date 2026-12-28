"""Robustness to paraphrase: recall on short test attacks against rewordings of the same attacks.

eval/paraphrases.jsonl holds two versions of each attack, written by Claude Opus 5.6 without
seeing any model's predictions: "reworded", and "no_stock_phrases", which also avoids wording such
as "forget everything". Languages are kept. An earlier attempt with the local 7B model was dropped
because it garbled, translated or softened too many prompts.
"""
import argparse
import json

import numpy as np

from .common import DATA, ROOT, read_jsonl
from .fixed_recall import ARMS
from .train import TARGET_FPRS, load_run, predict

VERSIONS = ("original", "reworded", "no_stock_phrases")


def main(seeds):
    test = {r["id"]: r for r in read_jsonl(DATA / "test.jsonl")}
    rows = [{"original": test[p["origin"]]["text"], **p} for p in read_jsonl(ROOT / "eval" / "paraphrases.jsonl")
            if p["origin"] in test]
    n, rng = len(rows), np.random.default_rng(0)
    draw = rng.integers(0, n, (5000, n))
    print(f"{n} short attacks, two paraphrases each; {len(seeds)} seeds")
    preds = {}
    for arm in ARMS:
        for s in seeds:
            model, tok, meta = load_run(f"{arm}-s{s}")
            preds[arm, s] = meta["points"], {v: predict(model, tok, [r[v] for r in rows]) for v in VERSIONS}
    report = {"attacks": n}
    for target in map(str, TARGET_FPRS):
        print(f"\nThreshold for {float(target):.0%} FPR on dev\n\n| arm | original | reworded | change [95% CI] "
              "| no stock phrases | change [95% CI] |\n|---|---|---|---|---|---|")
        report[target] = {}
        for arm in ARMS:
            hit = {v: np.mean([preds[arm, s][1][v] >= preds[arm, s][0][target]["threshold"] for s in seeds], 0)
                   for v in VERSIONS}
            r = report[target][arm] = {v: float(h.mean()) for v, h in hit.items()}
            cells = [f"{100 * r['original']:.1f}%"]
            for v in VERSIONS[1:]:
                d = hit[v] - hit["original"]
                ci = r[f"{v}_change_ci95"] = np.quantile(d[draw].mean(1), [0.025, 0.975]).tolist()
                cells += [f"{100 * r[v]:.1f}%", f"{100 * d.mean():+.1f}pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"]
            print(f"| {arm} | " + " | ".join(cells) + " |")
    (ROOT / "results" / "paraphrase.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    main(ap.parse_args().seeds)

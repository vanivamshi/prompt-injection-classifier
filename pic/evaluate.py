"""Final evaluation. Opens the sealed test set, so run it once, after all choices are made."""
import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from .common import DATA, RUNS, read_jsonl
from .metrics import bootstrap, rates
from .train import TARGET_FPRS, load_run, predict


def pct(v):
    return f"{100 * v:.1f}"


def main(arms, seeds, test_path, baseline):
    test = read_jsonl(test_path)
    y = np.array([r["label"] for r in test])
    src = np.array([r["source"] for r in test])
    notinject = read_jsonl(DATA / "notinject.jsonl")
    challenge = [r for p in sorted(DATA.glob("mined_eval*.jsonl")) for r in read_jsonl(p)]
    y_ch = np.array([r["label"] for r in challenge])
    texts = [[r["text"] for r in rows] for rows in (test, notinject, challenge)]
    runs = {}                                       # score everything once, then apply thresholds
    for arm in arms:
        for s in seeds:
            model, tok, meta = load_run(f"{arm}-s{s}")
            runs[arm, s] = (meta, *(predict(model, tok, t) for t in texts))
    print(f"test: {len(y)} rows, {int(y.sum())} attacks; {len(seeds)} seeds; thresholds set on dev")
    report = {"test_file": str(test_path), "n_test": len(y), "n_attack": int(y.sum()),
              "n_challenge": len(challenge), "seeds": seeds, "operating_points": {}}
    for target in map(str, TARGET_FPRS):
        report["operating_points"][target] = point(
            target, arms, seeds, baseline, runs, y, src, y_ch)
    (RUNS / "report.json").write_text(json.dumps(report, indent=2))


def point(target, arms, seeds, baseline, runs, y, src, y_ch):
    out, flags = {}, {}
    print(f"\nThreshold for {float(target):.0%} FPR on dev\n")
    print("| arm | recall [95% CI] | FPR [95% CI] | AUC | NotInject FPR | challenge recall / FPR | recall vs baseline |")
    print("|---|---|---|---|---|---|---|")
    for arm in arms:
        per_seed, flags[arm] = [], []
        for s in seeds:
            meta, scores, ni, ch = runs[arm, s]
            t = meta["points"][target]["threshold"]
            flags[arm].append(scores >= t)
            recall, fpr = rates(y, scores, t)
            m = {"recall": recall, "fpr": fpr, "auc": roc_auc_score(y, scores),
                 "notinject_fpr": float((ni >= t).mean())}
            for name in sorted(set(src)):
                m[f"recall_{name}"], m[f"fpr_{name}"] = rates(y[src == name], scores[src == name], t)
            m["challenge_recall"], m["challenge_fpr"] = rates(y_ch, ch, t)
            per_seed.append(m)
        m = {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0]}
        ci, diff = bootstrap(y, flags[arm]), "-"
        out[arm] = {"train_rows": meta["sizes"], "mean": m, "ci95": ci, "per_seed": per_seed}
        if arm != baseline and baseline in flags:
            d = out[arm]["diff_vs_baseline_ci95"] = bootstrap(y, flags[arm], flags[baseline])
            lo, hi = d["recall"]
            diff = f"{100 * (m['recall'] - out[baseline]['mean']['recall']):+.1f}pp [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        print(f"| {arm} | {pct(m['recall'])}% [{pct(ci['recall'][0])}, {pct(ci['recall'][1])}] "
              f"| {pct(m['fpr'])}% [{pct(ci['fpr'][0])}, {pct(ci['fpr'][1])}] | {m['auc']:.3f} "
              f"| {pct(m['notinject_fpr'])}% | {pct(m['challenge_recall'])} / {pct(m['challenge_fpr'])} | {diff} |")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["real", "synth", "real_synth", "real_synth_mined"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--test", default=str(DATA / "test.jsonl"), help="e.g. your own human-labeled file")
    ap.add_argument("--baseline", default="real")
    a = ap.parse_args()
    main(a.arms, a.seeds, a.test, a.baseline)

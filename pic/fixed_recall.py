"""False positive rate at fixed recall, on the test set and on NotInject.

Two views: the threshold chosen on dev (what a deployment would get, so test recall drifts), and
the threshold that gives exactly the target recall on test (fair for comparing arms).
"""
import argparse
import json

import numpy as np

from .common import DATA, ROOT, read_jsonl
from .metrics import threshold_at_recall
from .train import load_run, predict

TARGETS = (0.90, 0.95, 0.99)
ARMS = ["real", "synth", "real_synth", "real_synth_mined"]


def fixed_test_recall(y, seeds, ni, target, base=None, n=2000):
    """Mean FPRs at the target test recall, with bootstrap CIs (of the difference if base given)."""
    pos, neg, rng = np.flatnonzero(y == 1), np.flatnonzero(y == 0), np.random.default_rng(0)

    def fprs(runs, p, q, r):
        out = []
        for s, s_ni in runs:
            t = threshold_at_recall(np.ones(len(p)), s[p], target)
            out.append(((s[q] >= t).mean(), (s_ni[r] >= t).mean()))
        return np.mean(out, 0)

    every = np.arange(ni)
    point, draws = fprs(seeds, pos, neg, every), []
    for _ in range(n):
        d = rng.choice(pos, len(pos)), rng.choice(neg, len(neg)), rng.choice(every, ni)
        draws.append(fprs(seeds, *d) - (fprs(base, *d) if base else 0))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    return {name: {"value": float(point[i]), "ci95": [float(lo[i]), float(hi[i])]}
            for i, name in enumerate(("fpr", "notinject_fpr"))}


def main(seeds):
    dev, test, ni = (read_jsonl(DATA / f"{n}.jsonl") for n in ("dev", "test", "notinject"))
    yd, y = (np.array([r["label"] for r in rows]) for rows in (dev, test))
    runs = {}
    for arm in ARMS:
        runs[arm] = []
        for s in seeds:
            model, tok, _ = load_run(f"{arm}-s{s}")
            runs[arm].append([predict(model, tok, [r["text"] for r in rows]) for rows in (dev, test, ni)])
    report = {}
    for target in TARGETS:
        print(f"\nTarget recall {target:.0%}\n\n| arm | dev threshold: test recall / FPR / NotInject FPR "
              "| exact test recall: FPR [95% CI] | NotInject FPR [95% CI] | NotInject change vs real |")
        print("|---|---|---|---|---|")
        report[str(target)] = {}
        for arm in ARMS:
            deployed = []
            for d, t, n in runs[arm]:
                thr = threshold_at_recall(yd, d, target)
                deployed.append([(t[y == 1] >= thr).mean(), (t[y == 0] >= thr).mean(), (n >= thr).mean()])
            dep = np.mean(deployed, 0)
            pairs = [(t, n) for _, t, n in runs[arm]]
            r = {"dev_threshold": dict(zip(("recall", "fpr", "notinject_fpr"), map(float, dep))),
                 "exact": fixed_test_recall(y, pairs, len(ni), target)}
            diff = "-"
            if arm != "real":
                base = [(t, n) for _, t, n in runs["real"]]
                ci = {k: v["ci95"] for k, v in fixed_test_recall(y, pairs, len(ni), target, base).items()}
                r["diff_vs_real_ci95"] = ci
                diff = "[{:+.1f}, {:+.1f}]pp".format(*(100 * v for v in ci["notinject_fpr"]))
            report[str(target)][arm] = r
            show = lambda v: "{:.1f}% [{:.1f}, {:.1f}]".format(100 * v["value"], *(100 * c for c in v["ci95"]))
            print(f"| {arm} | {' / '.join(f'{100 * v:.1f}%' for v in dep)} | {show(r['exact']['fpr'])} "
                  f"| {show(r['exact']['notinject_fpr'])} | {diff} |")
    (ROOT / "results" / "fixed_recall.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    main(ap.parse_args().seeds)

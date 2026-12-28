"""How much does synthetic data help, by amount of real and synthetic training data?

Trains each mix, scores test and NotInject, then deletes the weights. Finished runs are skipped,
so it can be stopped and restarted. Every run uses the same 353-row real dev set for its threshold
and best epoch, so even the smallest mixes rely on that much real data.
"""
import argparse
import json
import shutil

import numpy as np
from sklearn.metrics import roc_auc_score

from .common import DATA, ROOT, RUNS, read_jsonl
from .metrics import bootstrap, rates, threshold_at_recall
from .train import TARGET_FPRS, load_run, predict, train

MIXES = [(50, 0), (50, "all"), (150, 0), (150, "all"), (400, 0), (400, "all"),
         ("all", 0), ("all", 500), ("all", 2000), ("all", "all")]


def files(real, synth):
    return [n if k == "all" else f"{n}@{k}" for n, k in (("fit", real), ("synth", synth)) if k]


def scores(real, synth, seed, texts):
    out = RUNS / "curve" / f"{real}-{synth}-s{seed}"
    if not (out / "scores.npz").exists():
        full = {("all", 0): "real", ("all", "all"): "real_synth"}.get((real, synth))
        name = f"{full}-s{seed}" if full else f"curve/{out.name}"
        if not full:
            train(name, files(real, synth), seed)
        model, tok, meta = load_run(name)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "scores.npz", threshold=meta["points"][str(TARGET_FPRS[0])]["threshold"],
                 **{k: predict(model, tok, t) for k, t in texts.items()})
        if not full:
            shutil.rmtree(out / "model")
    return np.load(out / "scores.npz")


def main(seeds):
    test, ni = read_jsonl(DATA / "test.jsonl"), read_jsonl(DATA / "notinject.jsonl")
    y, texts = np.array([r["label"] for r in test]), {"test": [r["text"] for r in test], "ni": [r["text"] for r in ni]}
    runs = {}
    for s in seeds:
        for mix in MIXES:
            runs[mix, s] = scores(*mix, s, texts)
    report, flags = {}, {}
    print("| real rows | synthetic rows | recall | FPR | AUC | NotInject FPR | FPR at 95% recall "
          "| recall gain from synthetic [95% CI] |\n|---|---|---|---|---|---|---|---|")
    for mix in MIXES:
        rs = [runs[mix, s] for s in seeds]
        flags[mix] = [r["test"] >= r["threshold"] for r in rs]
        m = np.mean([[*rates(y, r["test"], r["threshold"]), roc_auc_score(y, r["test"]),
                      (r["ni"] >= r["threshold"]).mean(),
                      rates(y, r["test"], threshold_at_recall(y, r["test"], 0.95))[1]] for r in rs], 0)
        row = dict(zip(("recall", "fpr", "auc", "notinject_fpr", "fpr_at_95_recall"), map(float, m)))
        diff = "-"
        if mix[1]:
            row["diff_vs_no_synth_ci95"] = bootstrap(y, flags[mix], flags[mix[0], 0])
            gain = m[0] - report[f"{mix[0]}+0"]["recall"]
            diff = "{:+.1f}pp [{:+.1f}, {:+.1f}]".format(100 * gain, *(100 * c for c in row["diff_vs_no_synth_ci95"]["recall"]))
        report[f"{mix[0]}+{mix[1]}"] = row
        print(f"| {mix[0]} | {mix[1]} | {100 * m[0]:.1f}% | {100 * m[1]:.1f}% | {m[2]:.3f} | {100 * m[3]:.1f}% "
              f"| {100 * m[4]:.1f}% | {diff} |")
    (ROOT / "results" / "curve.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    main(ap.parse_args().seeds)

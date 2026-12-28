"""Build real-data splits: fit (training), dev (thresholds, model selection), test (sealed).

Two public datasets are pooled. NotInject (benign prompts full of trigger words) is kept
apart as an over-blocking check and is never trained on.
"""
import random
from collections import Counter

from datasets import load_dataset

from .common import DATA, dedupe, drop_near, row, write_jsonl


def load_real():
    train, test = [], []
    ds = load_dataset("deepset/prompt-injections")
    jb = load_dataset("jackhhao/jailbreak-classification", data_files={
        "train": "balanced/jailbreak_dataset_train_balanced.csv",
        "test": "balanced/jailbreak_dataset_test_balanced.csv"})
    for split, out in (("train", train), ("test", test)):
        out += [row(r["text"], r["label"], "deepset") for r in ds[split]]
        out += [row(r["prompt"], r["type"] == "jailbreak", "jackhhao") for r in jb[split]]
    return train, test


def main(dev_frac=0.25, seed=0):
    train, test = load_real()
    n_raw = len(train), len(test)
    test = dedupe(test)
    train = drop_near(dedupe(train), test)          # nothing resembling test survives
    random.Random(seed).shuffle(train)
    cut = int(len(train) * dev_frac)
    dev = train[:cut]
    fit = drop_near(train[cut:], dev)
    notinject = [row(r["prompt"], 0, "notinject")
                 for part in load_dataset("leolee99/NotInject").values() if "prompt" in part.column_names
                 for r in part]
    notinject = dedupe(notinject)
    print(f"raw train/test: {n_raw}")
    for name, rows in (("fit", fit), ("dev", dev), ("test", test), ("notinject", notinject)):
        write_jsonl(DATA / f"{name}.jsonl", rows)
        print(f"{name:10} {len(rows):5}", dict(Counter((r["source"], r["label"]) for r in rows)))


if __name__ == "__main__":
    main()

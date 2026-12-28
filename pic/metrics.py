"""Operating-point metrics and bootstrap intervals."""
import numpy as np


def threshold_at_fpr(labels, scores, target):
    """Lowest threshold whose false positive rate on these rows is <= target."""
    neg = np.sort(np.asarray(scores)[np.asarray(labels) == 0])[::-1]
    allowed = int(np.floor(target * len(neg) + 1e-9))
    return float(np.nextafter(neg[allowed], np.inf)) if allowed < len(neg) else float(neg[-1])


def rates(labels, scores, threshold):
    y, flagged = np.asarray(labels), np.asarray(scores) >= threshold
    recall = float(flagged[y == 1].mean()) if (y == 1).any() else float("nan")
    fpr = float(flagged[y == 0].mean()) if (y == 0).any() else float("nan")
    return recall, fpr


def bootstrap(labels, flags_a, flags_b=None, n=5000, seed=0):
    """95% CIs over test examples. flags_* are [seeds, examples] 0/1 decisions, averaged over
    seeds. With flags_b, intervals are for the paired difference a - b."""
    y, rng = np.asarray(labels), np.random.default_rng(seed)
    per = np.asarray(flags_a, float).mean(0)
    if flags_b is not None:
        per = per - np.asarray(flags_b, float).mean(0)
    out = {}
    for name, cls in (("recall", 1), ("fpr", 0)):
        v = per[y == cls]
        means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
        out[name] = [float(np.quantile(means, q)) for q in (0.025, 0.975)]
    return out


def threshold_at_recall(labels, scores, target):
    """Highest threshold whose recall on these rows is >= target."""
    pos = np.sort(np.asarray(scores)[np.asarray(labels) == 1])[::-1]
    return float(pos[int(np.ceil(target * len(pos) - 1e-9)) - 1])

"""Evaluate image-level scores.json at the fixed 0.5 tumor threshold."""
import argparse
from bisect import bisect_left, bisect_right
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import NormalDist


def wilson_95(hits, n):
    """Two-sided Wilson interval assuming independent images, not patients."""
    z = NormalDist().inv_cdf(0.975)
    center = hits + z**2 / 2
    margin = z * sqrt(hits * (n - hits) / n + z**2 / 4)
    return [max(0, (center - margin) / (n + z**2)),
            min(1, (center + margin) / (n + z**2))]


def analyze(rows):
    """Consume the ordered test records emitted by content.src.splits.save_scores."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of test scores")
    negative, positive = [], []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != i:
            raise ValueError(f"Expected consecutive zero-based index at row {i}")
        label, score = row.get("label"), row.get("score")
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"Expected label 0 or 1 at row {i}")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"Expected a probability in [0, 1] at row {i}")
        (positive if label else negative).append(score)
    if not positive or not negative:
        raise ValueError("Both classes are required for ROC AUC")

    # Each positive wins against lower negatives and gets half credit for ties.
    negative.sort()
    twice_wins = sum(bisect_left(negative, p) + bisect_right(negative, p)
                     for p in positive)
    threshold = 0.5
    tn = bisect_left(negative, threshold)
    tp = sum(p >= threshold for p in positive)
    n = len(rows)
    return {
        "n": n, "threshold": threshold,
        "tn": tn, "fp": len(negative) - tn, "fn": len(positive) - tp, "tp": tp,
        "accuracy": (tn + tp) / n,
        "accuracy_wilson_95": wilson_95(tn + tp, n),
        "sensitivity": tp / len(positive),
        "specificity": tn / len(negative),
        "roc_auc": twice_wins / (2 * len(positive) * len(negative)),
        "brier_score": fsum((r["score"] - r["label"])**2 for r in rows) / n,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="scores.json from evaluation")
    args = parser.parse_args()
    try:
        report = analyze(json.loads(args.scores.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))

"""Isolate EfficientNetB0 input scaling on the grouped image set."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from .efficiency import SEEDS, SIDE, dataset, fit_head, folds


def run(root):
    import tensorflow as tf
    x, y, groups, audit = dataset(root)
    encoder = tf.keras.applications.EfficientNetB0(
        weights="imagenet", include_top=False, pooling="avg", input_shape=(SIDE, SIDE, 3))
    report = {"dataset": audit}
    for name, divisor in [("unit", 255.), ("native", 1.)]:
        batches = np.array_split(x, (len(x)+7)//8)
        z = np.concatenate([encoder(np.repeat(b[..., None], 3, axis=3)/divisor,
                                    training=False).numpy() for b in batches])
        report[name] = []
        for seed in SEEDS:
            logits = np.zeros(len(y))
            for train, _, test in folds(y, groups, seed):
                w, intercept = fit_head(z[train], y[train])
                logits[test] = z[test] @ w + intercept
            row = dict(seed=seed, correct=int(((logits >= 0) == y).sum()),
                       predicted_positive=int((logits >= 0).sum()), auc=float(roc_auc_score(y, logits)))
            report[name].append(row)
            print(name, row, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/brain_tumor_dataset")
    parser.add_argument("--out", type=Path, default=Path("runs/scaling.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(run(args.root), indent=2)+"\n", encoding="utf8")

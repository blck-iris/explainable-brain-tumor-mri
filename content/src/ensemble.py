"""Probability-averaging ensemble across trained models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings
import numpy as np
import tensorflow as tf

from . import preprocess, splits, utils
from .config import RunConfig
from .evaluate import _plot_roc_pr, _plot_confusion
from sklearn.metrics import roc_auc_score, classification_report

def ensemble_predict(cfg: RunConfig, model_names: list[str], *, legacy_split=False):
    utils.set_global_seed(cfg.data.seed)
    manifests = [Path(cfg.output_dir) / name / "split.json" for name in model_names]
    if all(path.is_file() for path in manifests):
        te_p, te_l = splits.shared_test(manifests, cfg.data.root, preprocess.collect_samples(cfg.data))
    elif any(path.exists() for path in manifests):
        raise ValueError("Cannot combine runs with and without split manifests")
    else:
        if not legacy_split:
            raise FileNotFoundError("Missing split manifests. For older runs only, use --legacy-split.")
        warnings.warn("No split manifests. Reconstructed test membership may differ from training.")
        te_p, te_l = preprocess.make_splits(cfg.data, legacy=True)[-2:]
    test_ds = preprocess.build_dataset(te_p, te_l, cfg.data, train=False)
    y_true = np.asarray(te_l)

    probs_sum = None
    for name in model_names:
        cfg.experiment_name = name
        model = tf.keras.models.load_model(str(cfg.out_path("final_model.keras")))
        probs = model.predict(test_ds)[:, 1]
        probs_sum = probs if probs_sum is None else probs_sum + probs
    return y_true, probs_sum / len(model_names)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        default=["mobilenetv2", "xception", "efficientnetb0"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--legacy-split", action="store_true",
                        help="Allow approximate reconstruction when split manifests are missing")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--out", default="ensemble")
    args = parser.parse_args()

    cfg = utils.apply_overrides(utils.load_config(args.config), args.set)
    y_true, y_prob = ensemble_predict(cfg, args.models, legacy_split=args.legacy_split)
    y_pred = (y_prob >= 0.5).astype(int)

    out = (cfg.out_path() if cfg.out_path("split.json").exists()
           else Path("runs", "legacy", cfg.experiment_name)) / args.out
    out.mkdir(parents=True, exist_ok=True)
    splits.save_scores(out / "scores.json", y_true, y_prob)
    _plot_roc_pr(y_true, y_prob, out)
    _plot_confusion(y_true, y_pred, out)

    report = classification_report(y_true, y_pred, output_dict=True)
    metrics = {
        "models": args.models,
        "accuracy": float(report["accuracy"]),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "report": report,
    }
    out.joinpath("metrics.json").write_text(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

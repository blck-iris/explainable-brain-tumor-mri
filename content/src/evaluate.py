"""Comprehensive evaluation: all metrics, ROC, PR curves, confusion matrix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (auc, classification_report, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

from . import preprocess, splits, utils
from .config import RunConfig


def _plot_roc_pr(y_true, y_prob, out) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec, prec)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, color="#d62728", lw=2, label=f"PR (AUC = {pr_auc:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out / "roc_pr_curves.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

def _plot_confusion(y_true, y_pred, out) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No tumor", "Tumor"],
                yticklabels=["No tumor", "Tumor"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(str(out / "confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

def evaluate(cfg: RunConfig, *, legacy_split=False) -> dict:
    utils.set_global_seed(cfg.data.seed)
    log = utils.get_logger("evaluate")
    model_path = cfg.out_path("final_model.keras")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    report_dir = cfg.out_path()
    manifest = cfg.out_path("split.json")
    if manifest.exists():
        te_p, te_l = splits.load_test(manifest, cfg.data.root, preprocess.collect_samples(cfg.data))
    else:
        if not legacy_split:
            raise FileNotFoundError(f"Missing {manifest}. For older runs only, use --legacy-split.")
        report_dir = Path("runs", "legacy", cfg.experiment_name)
        log.warning("No split.json for this run. Rebuilding the legacy split from the "
                    "current file order and seed. Test membership may differ from training.")
        te_p, te_l = preprocess.make_splits(cfg.data, legacy=True)[-2:]
    test_ds = preprocess.build_dataset(te_p, te_l, cfg.data, train=False)

    model = tf.keras.models.load_model(str(model_path))

    import time
    probs = model.predict(test_ds)
    t0 = time.time()
    _ = model.predict(test_ds)
    infer_time = (time.time() - t0) / len(te_p)

    y_true = np.asarray(te_l)
    y_prob = probs[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    out = report_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    splits.save_scores(report_dir / "scores.json", y_true, y_prob)

    report = classification_report(y_true, y_pred, target_names=["no_tumor", "tumor"], output_dict=True)
    roc_auc = roc_auc_score(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec, prec)

    metrics = {
        "accuracy": float(report["accuracy"]),
        "precision": float(report["tumor"]["precision"]),
        "recall": float(report["tumor"]["recall"]),
        "f1": float(report["tumor"]["f1-score"]),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "params": int(model.count_params()),
        "inference_time_ms": float(infer_time * 1000),
        "report": report,
    }
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _plot_roc_pr(y_true, y_prob, out)
    _plot_confusion(y_true, y_pred, out)

    log.info("Accuracy=%.4f  P=%.4f  R=%.4f  F1=%.4f  ROC-AUC=%.4f  PR-AUC=%.4f",
             metrics["accuracy"], metrics["precision"], metrics["recall"],
             metrics["f1"], metrics["roc_auc"], metrics["pr_auc"])
    return metrics

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--legacy-split", action="store_true",
                        help="Allow approximate reconstruction when split.json is missing")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    cfg = utils.load_config(args.config)
    cfg = utils.apply_overrides(cfg, args.set)
    if cfg.experiment_name == "run":
        cfg.experiment_name = cfg.model.name
    evaluate(cfg, legacy_split=args.legacy_split)

if __name__ == "__main__":
    main()

"""Generate the LaTeX comparison table + figures from outputs/*/metrics.json.

Usage:
    python paper/generate_results_table.py --outputs runs/trial01 --paper runs/trial01/report

Outputs:
    paper/tables/results_table.tex
    paper/figures/model_comparison.pdf
    paper/figures/params_vs_accuracy.pdf

If no metrics.json files are found, writes a placeholder table (XX values)
so the LaTeX project compiles cleanly before experiments run.
"""
import argparse
import json
from pathlib import Path


MODEL_DISPLAY = {
    "cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "xception": "Xception",
    "efficientnetb0": "EfficientNetB0",
    "efficientnetv2s": "EfficientNetV2-S",
    "resnet50": "ResNet50",
    "densenet121": "DenseNet121",
    "convnext_tiny": "ConvNeXt-Tiny",
    "vit": "ViT-B/16",
    "swin_tiny": "Swin-Tiny",
}

COLS = ["Model", "Params", r"Acc. (\%)", "Prec.", "Recall", "F1", "ROC-AUC", "Time (ms)"]


def load_metrics(outputs: Path) -> list[dict]:
    rows = []
    if not outputs.exists():
        return rows
    for d in sorted(outputs.iterdir()):
        mp = d / "metrics.json"
        if mp.exists():
            with open(mp) as f:
                rows.append({"model": d.name, **json.load(f)})
    return rows


def fmt(v, nd=2):
    if v is None:
        return "XX"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "XX"


def fmt_params(v):
    if v is None:
        return "XX"
    try:
        v = int(v)
        return f"{v/1e6:.1f}M" if v >= 1e6 else (f"{v/1e3:.1f}K" if v >= 1e3 else str(v))
    except (TypeError, ValueError):
        return "XX"


def build_table(rows: list[dict]) -> str:
    """Build LaTeX table body; falls back to placeholders if rows empty."""
    if not rows:
        rows = [{"model": k} for k in MODEL_DISPLAY]

    # find best for bolding (only if we have real data)
    has_data = any("roc_auc" in r for r in rows)
    best = {}
    if has_data:
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            best[k] = max((r[k] for r in rows if r.get(k) is not None), default=None)

    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Held-out results. Bold indicates the best classification score in each column. Params counts all parameters. Time is latency per image.}",
        r"\label{tab:comparison}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        " & ".join(f"\\textbf{{{c}}}" for c in COLS) + r" \\",
        r"\midrule",
    ]

    for r in rows:
        name = MODEL_DISPLAY.get(r.get("model", "?"), r.get("model", "?"))
        def cell(key, val):
            display = fmt(100 * val if key == "accuracy" and val is not None else val)
            if has_data and val is not None and val == best[key]:
                return f"\\textbf{{{display}}}"
            return display
        row = [
            name,
            fmt_params(r.get("params")),
            cell("accuracy", r.get("accuracy")),
            cell("precision", r.get("precision")),
            cell("recall", r.get("recall")),
            cell("f1", r.get("f1")),
            cell("roc_auc", r.get("roc_auc")),
            fmt(r.get("inference_time_ms"), 1),
        ]
        lines.append(" & ".join(row) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build_figures(rows: list[dict], figdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    if not any("roc_auc" in r for r in rows):
        print("No real metrics found; skipping figures.")
        return
    figdir.mkdir(parents=True, exist_ok=True)

    names = [MODEL_DISPLAY.get(r["model"], r["model"]) for r in rows]
    metrics = {
        "Accuracy": [r.get("accuracy") or 0 for r in rows],
        "F1": [r.get("f1") or 0 for r in rows],
        "ROC-AUC": [r.get("roc_auc") or 0 for r in rows],
    }

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (label, vals) in enumerate(metrics.items()):
        ax.bar(x + (i - 1) * w, vals, w, label=label)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "model_comparison.pdf")
    plt.close(fig)

    # params vs accuracy scatter
    fig, ax = plt.subplots(figsize=(7, 5))
    for r, n in zip(rows, names):
        if r.get("params"):
            ax.scatter(r["params"] / 1e6, 100 * (r.get("accuracy") or 0), s=70)
            ax.annotate(n, (r["params"] / 1e6, 100 * (r.get("accuracy") or 0)),
                        fontsize=8, textcoords="offset points", xytext=(4, 4))
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs. model size")
    fig.tight_layout()
    fig.savefig(figdir / "params_vs_accuracy.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--paper", default="runs/report")
    args = ap.parse_args()

    paper = Path(args.paper)
    (paper / "tables").mkdir(parents=True, exist_ok=True)
    (paper / "figures").mkdir(parents=True, exist_ok=True)

    rows = load_metrics(Path(args.outputs))
    (paper / "tables" / "results_table.tex").write_text(build_table(rows))
    build_figures(rows, paper / "figures")
    print(f"Wrote {paper}/tables/results_table.tex ({len(rows)} models).")


if __name__ == "__main__":
    main()

"""Check the archived classification reports and render the README figure."""
import argparse
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURE = ROOT / "docs" / "benchmark.svg"
# Display name, output directory, correct images and ROC AUC in Table I (v1).
MODELS = [
    ("MobileNetV2", "mobilenetv2", 36, .994),
    ("Ensemble", "efficientnetb0/ensemble", 31, .994),
    ("Xception", "xception", 28, .890),
    ("Custom CNN", "cnn", 23, .713),
    ("EfficientNetB0", "efficientnetb0", 23, .212),
]


def check(metrics):
    report = metrics["report"]
    neg, pos = ("0", "1") if "0" in report else ("no_tumor", "tumor")
    correct = []
    for key, total in [(neg, 15), (pos, 23)]:
        row = report[key]
        hits = round(row["recall"] * total)
        if (row["support"] != total or not 0 <= hits <= total
                or not isclose(hits / total, row["recall"])):
            raise ValueError(f"Inconsistent support or recall for {key}")
        correct.append(hits)
    tn, tp = correct
    fp, fn = 15 - tn, 23 - tp
    for key, hits, extra in [(neg, tn, fn), (pos, tp, fp)]:
        if not isclose(report[key]["precision"], hits / max(1, hits + extra)):
            raise ValueError(f"Inconsistent precision for {key}")
    for source in (report, metrics):
        if not isclose(source["accuracy"], (tn + tp) / 38):
            raise ValueError("Accuracy disagrees with class recalls")
    if not 0 <= metrics["roc_auc"] <= 1:
        raise ValueError("ROC AUC out of range")
    return tn, fp, fn, tp


def results():
    for name, folder, count, auc in MODELS:
        path = ROOT / "content" / "outputs" / folder / "metrics.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            tn, fp, fn, tp = check(data)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        yield name, count, auc, tn + tp, data["roc_auc"], fp, fn


def render(rows):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 470" '
             'font-family="Arial, sans-serif" fill="#eff6ff">',
             '<title>Correct classifications out of 38 and ROC AUC by source</title>',
             '<rect width="1040" height="470" rx="16" fill="#101c2c"/>']

    def label(x, y, value, size=20, color="#eff6ff"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{value}</text>')

    label(32, 47, "Brain MRI   /   38 test images", 29)
    label(32, 80, "Each square represents one correct classification. Counts are grouped by total.", 18, "#bdd0e0")
    for x, title, color in [(246, "PREPRINT", "#50e2c0"), (648, "SAVED RUN", "#92bcff")]:
        label(x, 130, title, 17, color)
        label(x + 274, 130, "ROC AUC", 16, "#bdd0e0")
    for i, (name, paper, auc, saved, score, fp, fn) in enumerate(rows):
        y = 178 + i * 58
        label(32, y, name, 22)
        for x, hits, value, color in [(246, paper, auc, "#50e2c0"), (648, saved, score, "#92bcff")]:
            for j in range(38):
                fill = color if j < hits else "#41536a"
                parts.append(f'<rect x="{x+j%19*11}" y="{y-19+j//19*13}" width="9" height="10" rx="2" fill="{fill}"/>')
            label(x + 218, y, hits, 22, color)
            label(x + 282, y, f"{value:.3f}")
    label(32, 450, "Image-level evaluation   /   23 positive, 15 negative   /   Split membership across runs is unverified", 17, "#bdd0e0")
    return "\n".join(parts + ["</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the chart")
    args = parser.parse_args()
    records = list(results())
    print("Saved reports     Correct   FP   FN   ROC AUC")
    for model, _, _, hits, score, fp, fn in records:
        print(f"{model:17} {hits}/38    {fp:2}   {fn:2}   {score:.3f}")
    svg = render(records)
    if args.write:
        FIGURE.parent.mkdir(exist_ok=True)
        FIGURE.write_text(svg, encoding="utf-8")
    elif FIGURE.read_text(encoding="utf-8") != svg:
        raise SystemExit("Figure differs from metrics. Review changes before running with --write.")

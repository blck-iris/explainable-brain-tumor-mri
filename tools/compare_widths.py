"""Compare the three out-of-fold MRI experiments and render the README chart."""
import argparse
from pathlib import Path
import json
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "results"
FIGURE = ROOT / "docs" / "efficiency.svg"
NAMES = ("Full width", "Small", "Small + augmentation")
FILES = ("width-1.0.json", "width-0.35.json", "width-0.35-aug.json")
TASKS = ("clean", "contrast", "blur", "noise", "magnitude")
LABELS = ("Clean", "Low contrast", "Blur", "Gaussian noise", "Magnitude noise")


def compare(folder):
    reports = [json.loads((folder / file).read_text()) for file in FILES]
    output = []
    for report, width, augmented in zip(reports, (1., .35, .35), (False, False, True)):
        if report["dataset"] != reports[0]["dataset"] or report["width"] != width or report["augmented"] != augmented:
            raise ValueError("Unpaired inputs or unexpected model configuration")
        n = report["dataset"]["unique"]
        runs = report["runs"]
        if [r["seed"] for r in runs] != [17, 42, 73]:
            raise ValueError("Missing or unexpected partition seed")
        scores = []
        for task in TASKS:
            for r in runs:
                item = r[task]
                pos = report["dataset"]["positives"]
                tp = item["sensitivity"] * pos
                tn = item["specificity"] * (n - pos)
                if abs(tp + tn - item["correct"]) > 1e-6 or not 0 <= item["correct"] <= n:
                    raise ValueError(f"Inconsistent counts for {task}")
            scores.append(mean(r[task]["correct"] for r in runs)/n)
        output.append((report["parameters"], scores))
    return output


def render(rows):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1030 415" '
             'font-family="Arial, sans-serif" fill="#f2f6ff">',
             '<title>Mean accuracy by model and synthetic stress condition</title>',
             '<rect width="1030" height="415" rx="15" fill="#101c2c"/>']

    def text(x, y, value, size=19, color="#f2f6ff", anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{value}</text>')

    text(32, 47, "How much accuracy survives image degradation?", 28)
    text(32, 81, "Mean test accuracy across three partition seeds   /   228 distinct files   /   206 image groups", 18, "#b2c5d9")
    for col, label in enumerate(LABELS):
        text(351+col*150, 132, label, 17, "#b2c5d9", "middle")
    for i, (name, (params, values)) in enumerate(zip(NAMES, rows)):
        y = 178 + 76*i
        text(32, y, name, 19)
        text(32, y+23, f"{params:,} parameters", 16, "#b2c5d9")
        for j, value in enumerate(values):
            x = 351 + 150*j
            shade = round(45 + 100 * max(0, min(1, (value-.45)/.4)))
            parts.append(f'<rect x="{x-70}" y="{y-27}" width="140" height="62" rx="6" fill="rgb(17,{shade//2+18},{shade})"/>')
            text(x, y+12, f"{value:.1%}", 23, "#ffffff", "middle")
    text(32, 394, "Controlled perturbations on public images. No independent hospital cohort or patient identifiers.", 17, "#b2c5d9")
    return "\n".join(parts + ["</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = compare(args.input)
    print("Model / parameters / " + " / ".join(TASKS))
    for label, (params, scores) in zip(NAMES, rows):
        print(label, params, *(f"{s:.2%}" for s in scores))
    if args.write:
        FIGURE.write_text(render(rows), encoding="utf-8")
    elif args.input == DATA and FIGURE.read_text(encoding="utf-8") != render(rows):
        raise SystemExit("Figure does not match the stored results")

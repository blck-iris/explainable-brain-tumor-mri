"""Summarize the four-model rerun without sharing individual image records."""
import argparse
import json
from pathlib import Path
from collections import Counter


def summarize(folder):
    names = ["mobilenetv2", "xception", "efficientnetb0", "cnn"]
    def load(name, file):
        return json.loads((folder / name / (file + ".json")).read_text(encoding="utf8"))
    split = load(names[0], "split")
    for name in names[1:]:
        if load(name, "split") != split:
            raise ValueError(f"Split differs for {name}")
    train = {r["sha256"] for r in split["train"]}
    valid = {r["sha256"] for r in split["val"]}
    test = [r["sha256"] for r in split["test"]]
    clean = [i for i, h in enumerate(test) if h not in (train | valid)]
    repeated = Counter(test[i] for i in clean)
    results = {}
    for name in names + ["efficientnetb0/ensemble"]:
        rows = load(name, "scores")
        if len(rows) != len(test) or any(row["index"] != i or row["label"] != split["test"][i]["label"]
                                         for i, row in enumerate(rows)):
            raise ValueError(f"Score alignment differs for {name}")
        correct = [int((row["score"] >= .5) == row["label"]) for row in rows]
        metrics = load(name, "metrics")
        if abs(sum(correct) / len(rows) - metrics["accuracy"]) > 1e-7:
            raise ValueError("Reported accuracy does not match predictions")
        results[name] = dict(correct=sum(correct), roc_auc=metrics["roc_auc"],
                             unseen_correct=sum(correct[i] for i in clean))
        if name in names:
            results[name]["epochs"] = load(name, "meta")["epochs_run"]
    return dict(test=len(test), in_training=sum(h in train for h in test),
                in_validation=sum(h in valid for h in test), unseen=len(clean),
                distinct_unseen=len(repeated), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.folder), indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf8")
    print(report)

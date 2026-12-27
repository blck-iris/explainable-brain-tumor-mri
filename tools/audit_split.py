"""Find byte-identical images shared across partitions without reading any scans."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def audit(manifest):
    partitions = ("train", "val", "test")
    if not isinstance(manifest, dict) or set(manifest) != set(partitions):
        raise ValueError("Expected train, val and test partitions")
    groups = defaultdict(list)
    counts = {}
    for name in partitions:
        rows = manifest[name]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing records for {name}")
        counts[name] = len(rows)
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Invalid record in {name} at {i}")
            digest, label = row.get("sha256"), row.get("label")
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid file digest in {name} at {i}")
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"Invalid label in {name} at {i}")
            groups[digest].append((name, i, label))
    issues = []
    for records in groups.values():
        if len(records) < 2:
            continue
        issues.append({
            "locations": [f"{name}[{i}]" for name, i, _ in records],
            "cross_partition": len({row[0] for row in records}) > 1,
            "conflicting_labels": len({row[2] for row in records}) > 1,
        })
    return {"counts": counts, "unique_files": len(groups), "duplicate_groups": issues}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        report = audit(json.loads(args.manifest.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if any(g["cross_partition"] or g["conflicting_labels"] for g in report["duplicate_groups"]):
        raise SystemExit(1)

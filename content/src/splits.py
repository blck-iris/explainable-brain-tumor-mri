"""Record image-level partitions and detect dataset changes before evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PARTITIONS = ("train", "val", "test")


def collect_samples(cfg, *, legacy=False) -> tuple[list[str], list[int]]:
    """Sort filenames for fresh runs. Only legacy replay uses filesystem order."""
    root = Path(cfg.root)
    folders = []
    for aliases in (("yes", "tumor", "positive"), ("no", "healthy", "negative")):
        folder = next((root / name for name in aliases if (root / name).is_dir()), None)
        if folder is None:
            raise FileNotFoundError(f"Expected one of {aliases} under {root}")
        folders.append(folder)
    if legacy:
        samples = {}
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
            for folder, label in zip(folders, (1, 0)):
                for path in folder.glob(pattern):
                    samples[str(path)] = label
    else:
        samples = {
            str(path): label
            for folder, label in zip(folders, (1, 0))
            for path in sorted(folder.iterdir(), key=lambda p: p.name)
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")
        }
    if set(samples.values()) != {0, 1}:
        raise ValueError("Expected images in both class folders")
    if not legacy and cfg.deduplicate:
        unique = {}
        for path, label in samples.items():
            digest = hashlib.sha256(Path(path).read_bytes()).digest()
            if digest in unique and unique[digest][1] != label:
                raise ValueError("Identical file content has conflicting labels")
            unique.setdefault(digest, (path, label))
        samples = dict(unique.values())
    return list(samples), list(samples.values())


def shared_test(manifests, root, samples):
    """Reject ensembles whose members saw different test images."""
    first = load_test(manifests[0], root, samples)
    for manifest in manifests[1:]:
        other = load_test(manifest, root, samples)
        if set(zip(*first)) != set(zip(*other)):
            raise ValueError(f"Test membership differs in {manifest}")
    return first


def save_scores(destination, labels, scores):
    """Row indices correspond to the test partition order."""
    if len(labels) != len(scores):
        raise ValueError("Prediction count differs from test size")
    rows = [{"index": i, "label": int(label), "score": float(score)}
            for i, (label, score) in enumerate(zip(labels, scores))]
    destination.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _records(root: Path, paths: list, labels: list):
    if len(paths) != len(labels) or not paths:
        raise ValueError("Expected one label per image in a nonempty partition")
    for path, label in zip(paths, labels):
        image = Path(path).resolve(strict=True)
        relative = image.relative_to(root).as_posix()
        if label not in (0, 1):
            raise ValueError(f"Invalid binary label for {relative}")
        yield {"path": relative, "label": int(label),
               "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}


def build_manifest(root: str, partitions: tuple) -> dict:
    """Use the six lists returned by preprocess.make_splits, preserving order."""
    base = Path(root).resolve(strict=True)
    result = {}
    seen = set()
    for i, name in enumerate(PARTITIONS):
        rows = list(_records(base, *partitions[2*i:2*i+2]))
        for row in rows:
            if row["path"] in seen:
                raise ValueError(f"Repeated image path: {row['path']}")
            seen.add(row["path"])
        result[name] = rows
    return result


def load_test(manifest: Path, root: str, samples: tuple) -> tuple[list[str], list[int]]:
    """Validate every record against discovered files before using saved test order."""
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or set(saved) != set(PARTITIONS):
        raise ValueError("Expected train, val and test in split.json")
    base = Path(root).resolve(strict=True)
    current = {row["path"]: row for row in _records(base, *samples)}
    for name in PARTITIONS:
        if not isinstance(saved[name], list) or not saved[name]:
            raise ValueError(f"Invalid {name} partition in split.json")
        for row in saved[name]:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str):
                raise ValueError(f"Invalid {name} record in split.json")
            if current.pop(row["path"], None) != row:
                raise ValueError(f"Missing, repeated or changed image/label: {row['path']}")
    if current:
        raise ValueError(f"Dataset contains {len(current)} extra images absent from split.json")
    return ([str(base / row["path"]) for row in saved["test"]],
            [row["label"] for row in saved["test"]])

"""Duplicate-aware paired MRI experiment. See docs/efficiency.md for protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .config import DataConfig
from .splits import collect_samples

SEEDS = (17, 42, 73)
SIDE = 160


def families(hashes, radius=4):
    # Connected components keep transitive near-matches on the same side.
    labels = np.arange(len(hashes))
    for i, h in enumerate(hashes):
        for j in range(i):
            if (h ^ hashes[j]).bit_count() <= radius:
                labels[labels == labels[i]] = labels[j]
    return labels


def dataset(root):
    paths, labels = collect_samples(DataConfig(root=str(root)))
    seen = {}
    images, hashes = [], []
    for path, label in zip(paths, labels):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest in seen:
            if seen[digest] != label:
                raise ValueError("Contradictory labels on identical files")
            continue
        seen[digest] = label
        im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError("Unreadable input")
        tiny = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
        low = cv2.dct(tiny.astype(np.float32))[:8, :8].flatten()[1:]
        hashes.append(int.from_bytes(np.packbits(low > np.median(low)), "big"))
        images.append(cv2.resize(im, (SIDE, SIDE), interpolation=cv2.INTER_AREA))
    groups = families(hashes)
    y = np.array(list(seen.values()))
    audit = dict(files=len(paths), unique=len(y), positives=int(y.sum()),
                 groups={str(r): len(set(families(hashes, r))) for r in (0, 2, 4, 6)},
                 mixed_groups=sum(len(set(y[groups == g])) > 1 for g in set(groups)),
                 ordered_digest=hashlib.sha256("".join(seen).encode()).hexdigest())
    return np.array(images, np.float32), y, groups, audit


def folds(y, groups, seed):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    parts = [test for _, test in cv.split(y, y, groups)]
    for i, test in enumerate(parts):
        valid = parts[(i+1) % 5]
        train = np.concatenate([parts[(i+j) % 5] for j in (2, 3, 4)])
        if set(groups[train]) & set(groups[test]) or set(groups[valid]) & set(groups[test]):
            raise ValueError("A test group crossed partitions")
        yield train, valid, test


def variants(x):
    yield "clean", x
    yield "contrast", 127.5 + (x - 127.5) * .65
    yield "blur", np.array([cv2.GaussianBlur(im, (9, 9), 2) for im in x])
    noise = np.random.default_rng(123).normal(0, 12, x.shape).astype(np.float32)
    yield "noise", np.clip(x + noise, 0, 255)
    # Follow-up stress condition. Approximation on rendered magnitude images only.
    rng = np.random.default_rng(91027)
    real, imag = rng.normal(0, 12, (2, *x.shape)).astype(np.float32)
    yield "magnitude", np.clip(np.hypot(x + real, imag), 0, 255)


def features(net, x):
    return np.concatenate([net(np.repeat(batch[..., None], 3, axis=-1) / 127.5 - 1,
                               training=False).numpy()
                           for batch in np.array_split(x, (len(x)+15)//16)])


def temperature(logits, y):
    candidates = np.array([.5, 1., 2., 4., 8.])
    scaled = logits[None, :] / candidates[:, None]
    loss = (np.logaddexp(0, scaled) - y * scaled).mean(axis=1)
    return float(candidates[loss.argmin()])


def attribution(net, x, maps, weights, bias, logits):
    # Global average pooling + linear classifier gives an exact class activation map.
    sign = np.where(logits >= 0, 1., -1.)
    cam = (maps @ weights) * sign[:, None, None]
    np.testing.assert_allclose(cam.mean((1, 2)) + sign*bias, sign*logits, atol=1e-4)
    flat = cam.reshape(len(x), -1)
    rng = np.random.default_rng(840 + len(x))
    drops = []
    for priorities in (flat, rng.random(flat.shape)):
        cells = np.argsort(priorities, axis=1)[:, -5:]
        mask = np.zeros(flat.shape, bool)
        np.put_along_axis(mask, cells, True, axis=1)
        mask = mask.reshape(cam.shape).repeat(SIDE//cam.shape[1], 1).repeat(SIDE//cam.shape[2], 2)
        changed = np.where(mask, x.mean((1, 2), keepdims=True), x)
        scores = features(net, changed).mean((1, 2)) @ weights + bias
        drops.append(expit(sign*logits) - expit(sign*scores))
    return np.stack(drops, axis=1)


def fit_head(fit_x, fit_y, copies=1):
    """Fold train-only standardization into the binary head for inference."""
    scale = StandardScaler().fit(fit_x)
    # Equal total weight per source image with or without augmentation.
    regularization = {"alpha": 100.} if "alpha" in LogisticRegression().get_params() else {"C": .01}
    clf = LogisticRegression(**regularization, max_iter=2000).fit(
        scale.transform(fit_x), fit_y, sample_weight=np.full(len(fit_y), 1/copies))
    if clf.n_iter_[0] >= 2000:
        raise RuntimeError("Linear head did not converge")
    w = clf.coef_[0] / scale.scale_
    return w, clf.intercept_[0] - scale.mean_ @ w


def evaluate(net, x, y, groups, augment=False, predictions=None):
    maps = features(net, x)
    pooled = {"clean": maps.mean((1, 2))}
    for name, variant in variants(x):
        if name != "clean":
            pooled[name] = features(net, variant).mean((1, 2))
    clean = pooled["clean"]
    training = [clean]
    if augment:
        mild_noise = np.random.default_rng(789).normal(0, 6, x.shape).astype(np.float32)
        for mild in (np.clip(x+mild_noise, 0, 255), 127.5+.82*(x-127.5),
                     np.array([cv2.GaussianBlur(im, (5, 5), 1) for im in x])):
            training.append(features(net, mild).mean((1, 2)))
    runs = []
    for seed in SEEDS:
        raw = np.zeros(len(y))
        scores = {k: np.zeros(len(y)) for k in pooled}
        drops, temperatures = [], []
        for train, val, test in folds(y, groups, seed):
            fit_x = np.concatenate([v[train] for v in training])
            fit_y = np.tile(y[train], len(training))
            w, b = fit_head(fit_x, fit_y, len(training))
            t = temperature(clean[val] @ w + b, y[val])
            temperatures.append(t)
            logits = clean[test] @ w + b
            raw[test] = expit(logits)
            for name, data in pooled.items():
                scores[name][test] = expit((data[test] @ w + b) / t)
            if seed == SEEDS[0]:
                drops.append(attribution(net, x[test], maps[test], w, b, logits))
        result = dict(seed=seed, temperatures=temperatures, raw_brier=float(np.mean((raw-y)**2)))
        for name, p in scores.items():
            result[name] = dict(correct=int(((p >= .5) == y).sum()),
                                sensitivity=float((p[y == 1] >= .5).mean()),
                                specificity=float((p[y == 0] < .5).mean()),
                                brier=float(np.mean((p-y)**2)), auc=float(roc_auc_score(y, p)))
        if drops:
            d = np.concatenate(drops)
            result["deletion"] = dict(top=float(d[:, 0].mean()), random=float(d[:, 1].mean()),
                                      top_larger=int((d[:, 0] > d[:, 1]).sum()))
        print(seed, result["clean"], flush=True)
        if predictions is not None:
            predictions[seed] = scores
        runs.append(result)
    return dict(parameters=net.count_params()+clean.shape[1]+1, head=clean.shape[1]+1, runs=runs)


def paired_delta(reference, candidate, y, groups):
    """Paired accuracy differences, resampling whole image families."""
    index = np.unique(groups, return_inverse=True)[1]
    sizes = np.bincount(index)
    rng = np.random.default_rng(910)
    draws = rng.integers(0, len(sizes), (2000, len(sizes)))
    result = {}
    for name in reference[SEEDS[0]]:
        def accuracy(scores):
            return np.mean([(scores[s][name] >= .5) == y for s in SEEDS], axis=0)
        diff = accuracy(candidate) - accuracy(reference)
        sums = np.bincount(index, weights=diff)
        boot = sums[draws].sum(1) / sizes[draws].sum(1)
        result[name] = dict(delta=float(diff.mean()), interval=np.quantile(boot, [.025, .975]).tolist())
    return result


def benchmark_latency(net, x):
    """Single-image encoder only. Synchronize every call and exclude five warmups."""
    import time
    import tensorflow as tf
    encode = tf.function(lambda batch: tf.reduce_mean(net(batch, training=False), axis=(1, 2)))
    times = []
    for im in x[:55]:
        tensor = tf.constant(np.repeat(im[None, :, :, None], 3, axis=3)/127.5-1)
        start = time.perf_counter()
        encode(tensor).numpy()
        times.append((time.perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(times[5:])), p95_ms=float(np.percentile(times[5:],95)))


def main():
    import tensorflow as tf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/brain_tumor_dataset")
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/efficiency"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    x, y, groups, audit = dataset(args.root)
    print(audit, flush=True)
    if args.timing_only:
        timing = {}
        for width in (.35, 1.):
            net = tf.keras.applications.MobileNetV2(input_shape=(SIDE, SIDE, 3), weights="imagenet",
                                                    alpha=width, include_top=False)
            timing[str(width)] = benchmark_latency(net, x)
        (args.out / "timing.json").write_text(json.dumps(timing, indent=2)+"\n")
        return
    reference = {}
    for width, augment in ((.35, False), (.35, True), (1., False)):
        net = tf.keras.applications.MobileNetV2(input_shape=(SIDE, SIDE, 3), weights="imagenet",
                                                alpha=width, include_top=False)
        current = {}
        report = dict(dataset=audit, width=width, augmented=augment,
                      **evaluate(net, x, y, groups, augment, current))
        if reference:
            report["vs_small"] = paired_delta(reference, current, y, groups)
        else:
            reference = current
        suffix = "-aug" if augment else ""
        (args.out / f"width-{width}{suffix}.json").write_text(json.dumps(report, indent=2)+"\n")
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()

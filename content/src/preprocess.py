"""Configurable MRI preprocessing + tf.data pipelines."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import DataConfig

log = logging.getLogger(__name__)

CLASS_NAMES = ["no_tumor", "tumor"]

def apply_clahe(image: np.ndarray, clip: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

def sharpen(image: np.ndarray, amount: float = 0.5) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def preprocess_image(image: np.ndarray, cfg: DataConfig) -> np.ndarray:
    image = cv2.resize(image, (cfg.image_size, cfg.image_size), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if cfg.use_clahe:
        image = apply_clahe(image, cfg.clahe_clip)
    if cfg.use_sharpen:
        image = sharpen(image, cfg.sharpen_amount)
    return (image.astype(np.float32) / 255.0)

def collect_samples(cfg: DataConfig) -> tuple[list[str], list[int]]:
    root = Path(cfg.root)
    pos_dirs = [d for d in ("yes", "tumor", "positive") if (root / d).is_dir()]
    neg_dirs = [d for d in ("no", "healthy", "negative") if (root / d).is_dir()]
    if not pos_dirs or not neg_dirs:
        raise FileNotFoundError(f"Expected subfolders under {root}")

    paths: list[str] = []
    labels: list[int] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        paths += [str(p) for p in (root / pos_dirs[0]).glob(ext)]
        labels += [1] * len(list((root / pos_dirs[0]).glob(ext)))
        paths += [str(p) for p in (root / neg_dirs[0]).glob(ext)]
        labels += [0] * len(list((root / neg_dirs[0]).glob(ext)))
    
    seen: set[str] = set()
    uniq_paths, uniq_labels = [], []
    for p, l in zip(paths, labels):
        if p not in seen:
            seen.add(p)
            uniq_paths.append(p)
            uniq_labels.append(l)
    return uniq_paths, uniq_labels

def make_splits(cfg: DataConfig) -> tuple[list, list, list, list, list, list]:
    paths, labels = collect_samples(cfg)
    train_p, tmp_p, train_l, tmp_l = train_test_split(
        paths, labels, test_size=cfg.val_frac + cfg.test_frac,
        stratify=labels, random_state=cfg.seed)
    rel_test = cfg.test_frac / (cfg.val_frac + cfg.test_frac)
    val_p, test_p, val_l, test_l = train_test_split(
        tmp_p, tmp_l, test_size=rel_test, stratify=tmp_l,
        random_state=cfg.seed)
    return train_p, train_l, val_p, val_l, test_p, test_l

def _load_and_preprocess(path: str, label: int, cfg: DataConfig):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.numpy_function(lambda x: preprocess_image(x, cfg), [img], tf.float32)
    img.set_shape((cfg.image_size, cfg.image_size, 3))
    label = tf.one_hot(label, 2) # Fixed: explicitly using 2 classes for binary classification
    return img, label

def _augment(img: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.1)
    return img, label

def build_dataset(paths, labels, cfg: DataConfig, *, train: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if train and cfg.augment_train:
        ds = ds.shuffle(len(paths), seed=cfg.seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, l: _load_and_preprocess(p, l, cfg), num_parallel_calls=tf.data.AUTOTUNE)
    if train and cfg.augment_train:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def compute_class_weight(labels: list[int]) -> dict[int, float]:
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2).astype(float)
    weights = counts.sum() / (len(counts) * counts)
    return {int(i): float(w) for i, w in enumerate(weights)}

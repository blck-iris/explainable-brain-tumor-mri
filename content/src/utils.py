"""Shared utilities: seeding, logging, config loading."""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
import yaml

from .config import DataConfig, ModelConfig, RunConfig, TrainConfig


def set_global_seed(seed: int = 42) -> None:
    """Fix every RNG for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Return a configured logger writing to console and optionally a file."""
    logger = logging.getLogger(name)
    if logger.handlers:                      # avoid duplicate handlers
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s",
                            datefmt="%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file is not None:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def load_config(path: str | Path = "config.yaml") -> RunConfig:
    """Load a RunConfig from YAML, falling back to defaults."""
    defaults = {
        "data": DataConfig().__dict__,
        "model": ModelConfig().__dict__,
        "training": TrainConfig().__dict__,
    }
    user_cfg = {}
    if Path(path).exists():
        with open(path, "r") as f:
            user_cfg = yaml.safe_load(f) or {}
        for section, values in user_cfg.items():
            if section in defaults:
                defaults[section].update(values)
    return RunConfig(
        data=DataConfig(**defaults["data"]),
        model=ModelConfig(**defaults["model"]),
        training=TrainConfig(**defaults["training"]),
        **{key: user_cfg[key] for key in ("output_dir", "experiment_name") if key in user_cfg},
    )


def apply_overrides(cfg: RunConfig, overrides: list[str]) -> RunConfig:
    """Apply --set key=value overrides using dot-paths."""
    for item in overrides:
        key, _, raw = item.partition("=")
        if key in ("output_dir", "experiment_name"):
            if not raw.strip():
                raise ValueError(f"Expected a value for {key}")
            setattr(cfg, key, raw)
            continue
        section, _, attr = key.partition(".")
        section_obj = getattr(cfg, section)
        current = getattr(section_obj, attr)
        value: Any
        if isinstance(current, bool):
            value = raw.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            value = int(raw)
        elif isinstance(current, float):
            value = float(raw)
        else:
            value = raw
        setattr(section_obj, attr, value)
    return cfg

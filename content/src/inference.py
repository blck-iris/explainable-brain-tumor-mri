"""Single-image inference for deployment demonstration."""
from __future__ import annotations

import argparse
import time
import cv2
import tensorflow as tf

from . import preprocess, utils
from .config import RunConfig

def predict(cfg: RunConfig, image_path: str) -> dict:
    utils.set_global_seed(cfg.data.seed)
    raw = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    processed = preprocess.preprocess_image(raw, cfg.data)

    model = tf.keras.models.load_model(str(cfg.out_path("final_model.keras")))
    x = tf.expand_dims(processed, axis=0)

    t0 = time.perf_counter()
    probs = model.predict(x, verbose=0)[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    label = "tumor" if probs[1] >= 0.5 else "no_tumor"
    return {
        "prediction": label,
        "probability_tumor": float(probs[1]),
        "latency_ms": latency_ms,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    cfg = utils.load_config(args.config)
    cfg = utils.apply_overrides(cfg, args.set)
    if cfg.experiment_name == "run":
        cfg.experiment_name = cfg.model.name
    print(predict(cfg, args.image))

if __name__ == "__main__":
    main()

"""Training entry point."""
from __future__ import annotations

import argparse
import json
import tensorflow as tf

from . import preprocess, splits, utils
from .config import RunConfig
from .models import build_model, unfreeze_backbone

def build_callbacks(cfg: RunConfig) -> list[tf.keras.callbacks.Callback]:
    out = cfg.out_path("checkpoints")
    out.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.training.early_stopping_patience,
            restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=cfg.training.reduce_lr_factor,
            patience=cfg.training.reduce_lr_patience, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(
            str(out / "best.keras"), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(cfg.out_path("history.csv"))),
    ]

class UnfreezeCallback(tf.keras.callbacks.Callback):
    def __init__(self, epoch: int, lr: float):
        super().__init__()
        self.epoch = epoch
        self.lr = lr

    def on_epoch_begin(self, epoch, logs=None):
        if self.epoch > 0 and epoch == self.epoch:
            unfreeze_backbone(self.model)
            self.model.optimizer.learning_rate.assign(self.lr * 0.1)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    cfg: RunConfig = utils.load_config(args.config)
    cfg = utils.apply_overrides(cfg, args.set)
    if cfg.experiment_name == "run":
        cfg.experiment_name = cfg.model.name

    utils.set_global_seed(cfg.data.seed)
    partitions = preprocess.make_splits(cfg.data)
    manifest = splits.build_manifest(cfg.data.root, partitions)
    cfg.start_run()
    cfg.out_path("split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log_path = cfg.out_path("train.log")
    log = utils.get_logger("train", log_path)

    tr_p, tr_l, va_p, va_l, _, _ = partitions
    train_ds = preprocess.build_dataset(tr_p, tr_l, cfg.data, train=True)
    val_ds = preprocess.build_dataset(va_p, va_l, cfg.data, train=False)

    class_weight = preprocess.compute_class_weight(tr_l) if cfg.training.class_weight else None

    shape = (cfg.data.image_size, cfg.data.image_size, cfg.data.channels)
    model = build_model(cfg.model, shape)
    
    # Use standard Adam for better compatibility across TF versions
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.training.learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=cfg.training.label_smoothing),
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc", num_thresholds=200),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    callbacks = build_callbacks(cfg)
    if cfg.model.unfreeze_after_epoch > 0 and cfg.model.freeze_backbone:
        callbacks.append(UnfreezeCallback(cfg.model.unfreeze_after_epoch, cfg.training.learning_rate))

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.training.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    model.save(str(cfg.out_path("final_model.keras")))
    best = max(history.history["val_auc"]) if "val_auc" in history.history else None
    meta = {
        "model": cfg.model.name,
        "params": model.count_params(),
        "best_val_auc": best,
        "epochs_run": len(history.history["loss"]),
    }
    cfg.out_path("meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Done. %s", json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()

"""Central configuration for the brain tumor classification experiments.

Every hyperparameter lives here so experiments are fully reproducible.
Override any field from the CLI via dot-path, e.g.
    python -m src.train --set model.name=efficientnetb0 training.epochs=60
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    root: str = "data/brain_tumor_dataset"
    image_size: int = 256
    channels: int = 3
    test_frac: float = 0.15
    val_frac: float = 0.15
    batch_size: int = 32
    seed: int = 42
    # preprocessing switches (configurable pipeline)
    use_clahe: bool = True
    clahe_clip: float = 2.0
    use_sharpen: bool = True
    sharpen_amount: float = 0.5
    augment_train: bool = True


@dataclass
class ModelConfig:
    # one of: cnn | mobilenetv2 | xception | efficientnetb0 |
    #         efficientnetv2s | resnet50 | densenet121 | convnext_tiny |
    #         vit | swin_tiny
    name: str = "xception"
    freeze_backbone: bool = True
    unfreeze_after_epoch: int = 20       # gradual unfreezing; <=0 disables
    head_dropout: float = 0.4
    num_classes: int = 2                 # binary as 2-way softmax for AUC


@dataclass
class TrainConfig:
    epochs: int = 60
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 12
    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.5
    mixed_precision: bool = True
    class_weight: bool = True            # handle class imbalance
    label_smoothing: float = 0.05


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    output_dir: str = "outputs"
    experiment_name: str = "run"

    def out_path(self, *parts: str) -> Path:
        p = Path(self.output_dir) / self.experiment_name
        p.mkdir(parents=True, exist_ok=True)
        for part in parts:
            p = p / part
        return p

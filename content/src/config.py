"""Central configuration for the brain tumor classification experiments.

Override any field from the CLI via dot-path, e.g.
    python -m src.train --set model.name=efficientnetb0 --set training.epochs=60
"""
from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from importlib import metadata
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
    # Old saved configs include all files. The new project YAML enables deduplication.
    deduplicate: bool = False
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
    native_input: bool = False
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
    output_dir: str = "runs"
    experiment_name: str = "run"

    def out_path(self, *parts: str) -> Path:
        name = self.experiment_name
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("Use a single folder name for experiment_name")
        return Path(self.output_dir, name, *parts)

    def start_run(self) -> None:
        """Reserve a new directory before opening logs or writing checkpoints."""
        folder = self.out_path()
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Run directory already exists: {folder}. Choose a fresh --set output_dir=..."
            ) from exc
        versions = {"python": platform.python_version()}
        for package in ("tensorflow", "keras", "numpy", "scikit-learn",
                        "scipy", "opencv-python", "PyYAML", "matplotlib", "seaborn"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        for filename, values in (("config.json", asdict(self)), ("versions.json", versions)):
            self.out_path(filename).write_text(
                json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

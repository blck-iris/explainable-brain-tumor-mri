"""Grad-CAM explainability for trained classifiers.

Supports flat CNNs and nested backbone architectures (e.g., MobileNetV2, Xception).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from . import preprocess, utils
from .config import RunConfig


def find_conv_and_container(model: tf.keras.Model) -> tuple[tf.keras.Model, str]:
    """Find the last Conv2D layer and its parent container/sub-model."""
    for layer in reversed(model.layers):
        if hasattr(layer, "layers") and not isinstance(layer, tf.keras.layers.BatchNormalization):
            for sublayer in reversed(layer.layers):
                if isinstance(sublayer, tf.keras.layers.Conv2D):
                    return layer, sublayer.name
        elif isinstance(layer, tf.keras.layers.Conv2D):
            return model, layer.name
    raise ValueError("Could not auto-detect a Conv2D layer in the model.")


def make_gradcam(
    model: tf.keras.Model,
    image: np.ndarray,
    pred_index: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Grad-CAM heatmap for a single preprocessed RGB image."""
    submodel, last_conv_name = find_conv_and_container(model)

    # Build intermediate model for the container/submodel
    conv_output = submodel.get_layer(last_conv_name).output
    sub_grad_model = tf.keras.Model(submodel.inputs, [conv_output, submodel.output])

    img_tensor = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:
        # Frozen backbones have no trainable variables for the tape to watch.
        tape.watch(img_tensor)
        source = img_tensor
        if submodel != model:
            for layer in model.layers[1:model.layers.index(submodel)]:
                source = layer(source, training=False)
        conv_out, backbone_out = sub_grad_model(source, training=False)
        
        # Pass backbone output through remaining top-level head layers if submodel is nested
        x = backbone_out
        if submodel != model:
            sub_idx = model.layers.index(submodel)
            for layer in model.layers[sub_idx + 1:]:
                x = layer(x, training=False)
        preds = x

        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_output = preds[:, pred_index]

    # Compute gradients of target class w.r.t. last conv feature map
    grads = tape.gradient(class_output, conv_out)
    
    # Global average pooling over spatial dimensions
    weights = tf.reduce_mean(grads, axis=(1, 2))
    
    # Weighted combination of feature maps
    heatmap = tf.reduce_sum(conv_out[0] * weights[0], axis=-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap))
    
    return heatmap.numpy(), preds[0].numpy()


def overlay(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend normalized heatmap onto the preprocessed image."""
    hm = cv2.resize(heatmap, (image_rgb.shape[1], image_rgb.shape[0]))
    hm = np.uint8(255 * hm)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb, 1 - alpha, hm, alpha, 0)


def run(cfg: RunConfig, image_path: str) -> None:
    utils.set_global_seed(cfg.data.seed)
    log = utils.get_logger("gradcam")
    out = cfg.out_path("gradcam")
    out.mkdir(parents=True, exist_ok=True)

    raw = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    processed = preprocess.preprocess_image(raw, cfg.data)

    model_path = cfg.out_path("final_model.keras")
    model = tf.keras.models.load_model(str(model_path))

    heatmap, probs = make_gradcam(model, processed)
    result = overlay((processed * 255).astype(np.uint8), heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, title in zip(
        axes,
        [processed, heatmap, result],
        ["Input (preprocessed)", "Grad-CAM", f"Overlay P(tumor)={probs[1]:.3f}"]
    ):
        ax.imshow(img, cmap="jet" if "Grad" in title else None)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    stem = Path(image_path).stem
    save_path = out / f"{stem}_gradcam.png"
    fig.savefig(str(save_path), dpi=300, bbox_inches="tight")
    plt.close(fig)

    log.info("Saved Grad-CAM to %s (P(tumor)=%.3f)", save_path, probs[1])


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

    run(cfg, args.image)


if __name__ == "__main__":
    main()

"""Unified model factory."""
from __future__ import annotations
import logging
import tensorflow as tf
from tensorflow.keras import layers, models
from .config import ModelConfig

log = logging.getLogger(__name__)

def _build_custom_cnn(input_shape: tuple[int, int, int]) -> tf.keras.Model:
    x = inputs = layers.Input(shape=input_shape)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    return models.Model(inputs, x, name="cnn_backbone")

def build_model(cfg: ModelConfig, input_shape: tuple[int, int, int]) -> tf.keras.Model:
    name = cfg.name.lower()
    base_kwargs = dict(include_top=False, input_shape=input_shape, weights="imagenet", pooling="avg")

    if name == "cnn":
        backbone = _build_custom_cnn(input_shape)
        backbone.trainable = True
    elif name == "mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(**base_kwargs)
    elif name == "xception":
        backbone = tf.keras.applications.Xception(**base_kwargs)
    elif name == "efficientnetb0":
        backbone = tf.keras.applications.EfficientNetB0(**base_kwargs)
    elif name == "resnet50":
        backbone = tf.keras.applications.ResNet50(**base_kwargs)
    else:
        raise ValueError(f"Unknown model name: {name}")

    if cfg.freeze_backbone and name != "cnn":
        backbone.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = inputs
    if cfg.native_input:
        if name == "efficientnetb0":
            x = layers.Rescaling(255., name="to_pixel_range")(x)
        elif name in ("mobilenetv2", "xception"):
            x = layers.Rescaling(2., offset=-1., name="to_signed_range")(x)
    x = backbone(x, training=False)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(cfg.head_dropout)(x)
    outputs = layers.Dense(2, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=name)
    return model

def unfreeze_backbone(model: tf.keras.Model, from_layer: str | None = None) -> None:
    backbone = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model)), None)
    if backbone is None:
        return
    backbone.trainable = True
    if from_layer is not None:
        freeze = True
        for layer in backbone.layers:
            if layer.name == from_layer:
                freeze = False
            layer.trainable = not freeze

# Run a single-model experiment

[Benchmark overview](../README.md) · [Training](../content/src/train.py) · [Evaluation](../content/src/evaluate.py)

Use this workflow to collect a new result. Neither the historical split manifests nor an exact environment lock accompanied the archived checkpoints.

## Prepare the data

Use a Python 3.11 virtual environment. From the repository root, run

```sh
cd content
python -m pip install -r requirements.txt
```

Place the 253-image [brain MRI dataset](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) under `content/data/brain_tumor_dataset/`, with positive images in `yes/` and negatives in `no/`. Keep the original files unchanged. The first run may download ImageNet weights.

## Train and evaluate

Run both commands from `content/`. Pick a fresh output directory for each experiment. Omitting the output override can overwrite archived artifacts.

```sh
python -m src.train --set data.root=data/brain_tumor_dataset --set model.name=mobilenetv2 --set training.epochs=15 --set output_dir=runs/trial01
python -m src.evaluate --set data.root=data/brain_tumor_dataset --set model.name=mobilenetv2 --set output_dir=runs/trial01
```

Inspect `runs/trial01/mobilenetv2/` for the Keras model, training history, split manifest, metrics and figures. Choose `cnn`, `xception` or `efficientnetb0` in both commands to compare backbones. Compare split manifests before comparing scores.

The pipeline resizes images to 256 × 256, applies local contrast enhancement and sharpening, and scales inputs to [0, 1]. All backbones receive this common scaling. Backbone-specific preprocessing is a useful control for future work, particularly for EfficientNetB0 with its built-in rescaling.

## What can be checked

New training runs save relative paths, labels and SHA-256 digests in `split.json`. Evaluation checks the dataset against this manifest and restores the original test order. Legacy runs without a manifest warn and reconstruct the split. File discovery order can change membership even with a fixed random seed.

After training all three transfer models in the same trial directory, run

```sh
python -m src.ensemble --set data.root=data/brain_tumor_dataset --set output_dir=runs/trial01
```

The ensemble checks that its members share the same test images. It writes to `runs/trial01/efficientnetb0/ensemble/` with the default model order. Both evaluators save labels and positive-class scores in `scores.json`. Indices follow the first model's test manifest for ensembles.

For a new study, save per-image scores, select the threshold on validation data, and evaluate it once on held-out images. Patient-level generalization needs data with patient identifiers.

From the repository root, verify the archived reports and run the standard-library tests with

```sh
python benchmark.py
python -m unittest discover -s tests
```

The preprint values in [benchmark.py](../benchmark.py) are transcribed from Table I. The saved values are read from [outputs](../content/outputs). After reviewing any intentional changes to those sources, regenerate the chart with `python benchmark.py --write`.

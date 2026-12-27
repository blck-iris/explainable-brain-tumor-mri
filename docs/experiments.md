# Run a single-model experiment

[Benchmark overview](../README.md) · [Training](../content/src/train.py) · [Evaluation](../content/src/evaluate.py)

Use this workflow to collect a new result. The four archived models record Keras 3.13.2 in their metadata. The current requirements match that version. Neither the historical split manifests nor an exact environment lock accompanied the checkpoints.

## Prepare the data

Use a Python 3.11 virtual environment. From the repository root, run

```sh
cd content
python -m pip install -r requirements.txt
```

Place the 253-image [brain MRI dataset](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) under `content/data/brain_tumor_dataset/`, with positive images in `yes/` and negatives in `no/`. Keep the original files unchanged. The first run may download ImageNet weights.

## Train and evaluate

The included YAML keeps the first file for each SHA-256 digest and stops on contradictory labels. This removes 25 redundant copies from the public dataset. Visually similar scans can still cross the standard image split. Prefer the [grouped evaluation](efficiency.md) for measuring generalization within this collection. Historical JSON configurations without the deduplication field retain their original file-level behavior.

Run both commands from `content/`. New runs default to `runs/<model>/`. Training refuses to reuse an existing run folder, even after an interrupted run. Choose a fresh trial name each time.

```sh
python -m src.train --set data.root=data/brain_tumor_dataset --set model.name=mobilenetv2 --set training.epochs=15 --set output_dir=runs/trial01
python -m src.evaluate --config runs/trial01/mobilenetv2/config.json
```

Inspect `runs/trial01/mobilenetv2/` for the Keras model, training history, split manifest, metrics and figures. Training records the resolved settings in `config.json` and Python and package versions in `versions.json`. You can also run `python -m src.evaluate --config runs/trial01/mobilenetv2/config.json` to reuse the training settings. For a new training run with that config, override `output_dir`.

Choose `cnn`, `xception` or `efficientnetb0` in both commands to compare models. Compare split manifests before comparing scores.

The pipeline resizes images to 256 × 256, applies local contrast enhancement and sharpening, and scales inputs to [0, 1]. For new models the YAML enables an internal conversion to [0, 255] for EfficientNetB0 and [−1, 1] for MobileNetV2 and Xception. The custom CNN receives [0, 1]. These conversions travel with the saved model so the same input pipeline can be used for evaluation, Grad-CAM and ensembles. Archived checkpoints keep their original behavior.

## What can be checked

Training sorts filenames within each class before the seeded split and saves relative paths, labels and SHA-256 digests in `split.json`. Evaluation checks the dataset against this manifest and restores the original test order. Hardware and package differences can still affect training.

After training all three transfer models in the same trial directory, run

```sh
python -m src.ensemble --set data.root=data/brain_tumor_dataset --set output_dir=runs/trial01
```

The ensemble checks that its members share the same test images. It writes to `runs/trial01/efficientnetb0/ensemble/` with the default model order. Both evaluators save labels and positive-class scores in `scores.json`. Indices follow the first model's test manifest for ensembles.

For a new study, select the threshold on validation data and evaluate it once on held-out images. Patient-level generalization needs data with patient identifiers.

## Check a new result

From the repository root, run

```sh
python tools/audit_split.py content/runs/trial01/mobilenetv2/split.json
python tools/analyze_scores.py content/runs/trial01/mobilenetv2/scores.json
```

Investigate exact duplicate images across partitions before comparing scores. See the [analysis guide](../tools/CONTEXT.md) for limits of this check and interpretation of uncertainty.

## Inspect an archived checkpoint

For older runs without a split manifest, evaluation requires explicit opt-in. From `content/`, run

```sh
python -m src.evaluate --set output_dir=outputs --set model.name=mobilenetv2 --legacy-split
```

This uses the original file discovery procedure, whose order can vary by filesystem. The reconstructed test set may overlap the original training set. Use the resulting reports only to inspect behavior. They go to `runs/legacy/mobilenetv2/` and replace previous legacy evaluations there. The same flag works with `src.ensemble` when all members lack manifests.

## Verify the repository

From the repository root, verify the archived reports and run the standard-library tests with

```sh
python benchmark.py
python -m unittest discover -s tests
```

The preprint values in [benchmark.py](../benchmark.py) are transcribed from Table I. The saved values are read from [outputs](../content/outputs). After reviewing any intentional changes to those sources, regenerate the chart with `python benchmark.py --write`.

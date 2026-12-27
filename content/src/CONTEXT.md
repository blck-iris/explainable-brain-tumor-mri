# Model pipeline

## Inputs
[config.py](config.py) defines defaults. [utils.py](utils.py) parses YAML and repeated CLI overrides. [preprocess.py](preprocess.py) maps files to labels and builds TensorFlow datasets.

## Process
For the duplicate-aware study use [efficiency.py](efficiency.py) and the [grouped protocol](../../docs/efficiency.md). This path uses separate frozen features and linear heads.

1. [train.py](train.py) uses [models.py](models.py) to fit the classifier. [splits.py](splits.py) binds the partition order to relative paths, labels and file hashes.
2. [evaluate.py](evaluate.py) scores one run. [ensemble.py](ensemble.py) averages positive-class probabilities over a common test set.
3. [inference.py](inference.py) predicts one research image. [gradcam.py](gradcam.py) traces class gradients through the backbone and head.

## Outputs
A trial contains a model, split, training history and evaluation records. Keep score indices aligned with test order. Label 1 means tumor.

## Check
Run [tests](../../tests/CONTEXT.md). Changes to preprocessing must reach training, evaluation, single-image prediction and attribution consistently. Never choose a decision threshold by optimizing test performance.

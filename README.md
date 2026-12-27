# Brain tumor classification on MRI

**Can two classifiers rank images equally well and still make different numbers of mistakes?** In our [medRxiv preprint](https://www.medrxiv.org/content/10.64898/2026.08.06.26359900v1), MobileNetV2 and a three-model ensemble both reached **0.994 ROC AUC** to three decimals. At the decision threshold, MobileNetV2 missed two classifications and the ensemble missed seven.

[Inspect results](#what-the-models-got-wrong) · [Run an experiment](docs/experiments.md) · [Analyze predictions](tools/CONTEXT.md) · [Contributor guide](AGENTS.md) · [Citation](#citation)

![Correct predictions and ROC AUC for all five models in the preprint and the saved run](docs/benchmark.svg)

> **Two sources of results.** Table I reports 36/38 correct for MobileNetV2. The [archived metrics](content/outputs/mobilenetv2/metrics.json) record 34/38. The original image lists are unavailable, so we cannot establish that the runs used identical test images or explain the difference. Use the preprint for paper claims and the saved reports for inspecting this repository.

## Verify the saved results

From the repository root with Python 3.9 or later, run

```sh
python benchmark.py
```

This reads five JSON reports, reconstructs error counts from class support and recall, checks precision and accuracy, and verifies the chart. It requires no downloads beyond the source and reports. ROC AUC comes from the reports because per-image scores are unavailable.

## What the models got wrong

The **saved run** contains 23 tumor images and 15 images labeled no tumor. A false positive is a negative image flagged as positive. A false negative is a missed positive.

| Saved report | Correct | False positives | False negatives | ROC AUC |
|:---|---:|---:|---:|---:|
| [MobileNetV2](content/outputs/mobilenetv2/metrics.json) | 34/38 | 1 | 3 | 0.919 |
| [Ensemble](content/outputs/efficientnetb0/ensemble/metrics.json) | 34/38 | 2 | 2 | 0.951 |
| [Xception](content/outputs/xception/metrics.json) | 32/38 | 5 | 1 | 0.965 |
| [Custom CNN](content/outputs/cnn/metrics.json) | 23/38 | 15 | 0 | 0.684 |
| [EfficientNetB0](content/outputs/efficientnetb0/metrics.json) | 23/38 | 15 | 0 | 0.496 |

**Accuracy hides the error mix.** The ensemble and MobileNetV2 each made four mistakes. The ensemble missed one fewer positive and flagged one more negative. The custom CNN and EfficientNetB0 caught every positive by calling every image positive.

**Ranking and classification answer different questions.** ROC AUC measures how well scores separate positive and negative images across thresholds. The [single-model evaluator](content/src/evaluate.py) makes a decision at 0.5. Xception had the highest saved ROC AUC but made six mistakes at that cutoff.

<details>
<summary><strong>Inspect a MobileNetV2 Grad-CAM example</strong></summary>

![Grad-CAM overlay on the saved Y1 example](content/outputs/mobilenetv2/gradcam/Y1_gradcam.png)

The overlay highlights regions associated with the model score. There is no reference segmentation here to establish whether the highlighted region matches a tumor.

[Confusion matrix](content/outputs/mobilenetv2/figures/confusion_matrix.png) · [ROC and precision–recall curves](content/outputs/mobilenetv2/figures/roc_pr_curves.png) · [Training history](content/outputs/mobilenetv2/history.csv)
</details>

## Study design and limits

The study compares a custom CNN with three frozen ImageNet backbones in TensorFlow/Keras over 15 epochs. We split 253 public MRI images into 177 training, 38 validation and 38 test images.

- One test image changes accuracy by **2.63 percentage points**.
- Without patient identifiers, we cannot rule out images of the same patient appearing in different partitions.
- The preprint describes one split and one seed. Performance at other hospitals remains unknown.

**Research use only.** This benchmark has no external clinical validation. Do not use it for diagnosis.

## Citation

Samuel Raju Bethala and Vanshika (2026). [An Explainable and Comparative Transfer Learning Framework for Brain Tumor Classification from MRI Images](https://doi.org/10.64898/2026.08.06.26359900). *medRxiv*, preprint.

```bibtex
@article{bethala2026explainable,
  title = {An Explainable and Comparative Transfer Learning Framework for Brain Tumor Classification from MRI Images},
  author = {Bethala, Samuel Raju and Vanshika},
  journal = {medRxiv},
  year = {2026},
  doi = {10.64898/2026.08.06.26359900}
}
```

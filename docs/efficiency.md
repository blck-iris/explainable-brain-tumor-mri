# Can a smaller MRI classifier tolerate image degradation?

**Exploratory follow-up · 27 December 2026** · [Source](../content/src/efficiency.py) · [Aggregate results](results/) · [Original study](https://doi.org/10.64898/2026.08.06.26359900)

The small classifier used **411,489 parameters**, 81.8% fewer than the full-width linear probe (2,259,265). Training the small head with mild perturbations raised accuracy on the stronger Gaussian noise test from 58.3% to 80.6%. Clean-image differences were small and uncertain. The augmented model gave up specificity and remained sensitive to blur.

![Accuracy under five image conditions](efficiency.svg)

## What changed

**Runtime.** In a [batch-one CPU check](results/timing.json), the small encoder took 7.00 ms median (10.58 ms p95) versus 10.59 ms (14.31 ms p95) for full width. We used an Intel Core i7-9700F, three intra-op threads, one inter-op thread, five warmups and 50 timed calls per encoder. Timings include global pooling and a synchronized output read. They exclude image preparation and the classifier. Recheck on the target hardware with `python -m src.efficiency --timing-only` from `content/`.

The [dataset](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) contains 253 files. Removing 25 repeated copies left 141 positive and 87 negative images. Two 2026 studies motivated the follow-up.

- [Vangala et al., Scores That Hold, Benchmarks That Leak](https://arxiv.org/abs/2610.00421) examines contamination across public brain MRI datasets. This experiment audits a single collection. It cannot verify patient identity or independence across hospitals.
- [Validation Is Not Enough](https://doi.org/10.3390/info17111175) uses perceptual similarity and frozen features on BRISC. We adapted the grouping idea and compared two widths of MobileNetV2 on a different, smaller dataset.

After exact deduplication, we resized grayscale images to 32 × 32, computed a discrete cosine transform and compared the 63 non-DC coefficients of the upper 8 × 8 block to their median. Connected components join hashes at Hamming distance ≤4. This produced **206 groups** with no conflicting labels. Thresholds of 0, 2 and 6 produced 213, 208 and 202 groups. The groups are similarity heuristics. Distinct patients may be grouped together and multiple views of one patient may still be separated.

## Paired evaluation

Each seed (17, 42, 73) creates five stratified group folds. Each fold serves as test once, the next fold supplies validation data, and the other three supply training data. This gives one held-out prediction per image per seed. We fit **45 linear heads** across the three configurations. The 684 predictions per configuration reuse 228 images.

Both frozen ImageNet encoders take 160 × 160 grayscale images repeated across three channels and scaled to [−1, 1]. A logistic head operates on standardized, globally averaged features. Training-only centering and scaling can be folded into its 1,280 coefficients and bias. We used L2 regularization (C = 0.01), the same 0.5 decision threshold throughout, and no test-time tuning.

The 0.35-width augmented head sees each training image plus three mild variants, each with one quarter of the original sample weight. The test transforms are applied separately to the held-out images.

| Condition | Extra training view | Test view |
|---|---|---|
| Contrast about midgray | factor 0.82 | factor 0.65 |
| Gaussian blur | σ 1 pixel | σ 2 pixels |
| Additive Gaussian noise | σ 6, seed 789 | σ 12, seed 123 |
| Magnitude noise | None | √((image + n₁)² + n₂²), independent Gaussian draws with σ 12, seed 91027 |

Noise units refer to the 0–255 intensity scale. We selected augmentation after seeing the initial Gaussian noise result. The magnitude perturbation was added after fixing those settings, using the same images. These synthetic changes on rendered images cannot reproduce scanner acquisition or validate clinical robustness.

## The trade-off on clean images

| Configuration | Correct per seed, out of 228 | Mean accuracy | Sensitivity | Specificity | Mean ROC AUC |
|---|---|---:|---:|---:|---:|
| [Full width](results/width-1.0.json) | 186 / 187 / 182 | 81.1% | 87.9% | 70.1% | 0.867 |
| [Small](results/width-0.35.json) | 185 / 184 / 180 | 80.3% | 84.9% | 72.8% | 0.843 |
| [Small with augmentation](results/width-0.35-aug.json) | 183 / 191 / 184 | 81.6% | 89.1% | 69.3% | 0.851 |

ROC AUC is calculated across pooled out-of-fold probabilities within each seed, then averaged. The full-width probe ranked clean images best. Under blur, the augmented model's specificity fell to **37.9%**. That error mix would be easy to miss by looking only at its 71.8% accuracy.

### How uncertain are the differences?

For each image we averaged paired differences in correctness over seeds. We then drew 2,000 bootstrap samples of entire similarity groups with replacement (seed 910). Intervals use the 2.5th and 97.5th percentiles, conditional on the fitted models. They exclude retraining variation and have no multiple-comparison adjustment.

| Augmented small minus small | Mean accuracy change | 95% paired interval in percentage points |
|---|---:|---:|
| Clean | +1.3 pp | −1.3 to +4.0 |
| Low contrast | +3.8 pp | +0.6 to +7.0 |
| Blur | +1.5 pp | −3.4 to +6.1 |
| Gaussian noise | +22.2 pp | +15.5 to +28.8 |
| Magnitude noise | +21.9 pp | +15.8 to +28.3 |

Full width minus small on clean images was +0.9 pp (−3.6 to +5.1). This does not establish equivalence. Comparing these numbers directly with the paper's 36/38 would confound data selection, input size, preprocessing and training.

## Two checks that temper the findings

**Calibration.** Validation negative log likelihood selected a temperature from {0.5, 1, 2, 4, 8} independently for every head. Mean clean Brier score worsened for all three configurations (lower is better). Full width went from 0.134 to 0.141, small from 0.146 to 0.158, and augmented small from 0.140 to 0.154. Temperature scaling preserves the 0.5 decisions. Keep the unscaled scores as a baseline in future studies.

**Explanation faithfulness.** For seed 17 the linear head yields an exact signed class activation map. The code verifies that its spatial mean plus the signed bias recovers the predicted-class logit. We replaced the five highest-ranked of 25 spatial cells with the image mean, then compared the uncalibrated predicted-class probability drop with masking five random cells.

| Model | Top cells | Random cells | Top drop larger |
|---|---:|---:|---:|
| Full width | 0.129 | 0.125 | 108/228 |
| Small | 0.207 | 0.174 | 126/228 |
| Small with augmentation | 0.161 | 0.131 | 127/228 |

The random control also moved predictions substantially. This single-mask comparison gives weak evidence about spatial faithfulness. There are no reference tumor masks here. This tests the new linear heads and cannot validate the original Grad-CAM overlays.

## EfficientNetB0 input range control

The original pipeline sent unit-scaled pixels into a network with its own rescaling layer. [TensorFlow documents the expected range as 0–255](https://www.tensorflow.org/api_docs/python/tf/keras/applications/EfficientNetB0). We changed only the range for a separate grouped linear probe using the same three partition seeds, 160-pixel inputs and a frozen ImageNet EfficientNetB0. This control uses uncalibrated logits.

| Input | Correct out of 228 by seed | Mean accuracy | Mean ROC AUC |
|---|---|---:|---:|
| 0–1 | 179 / 176 / 172 | 77.0% | 0.794 |
| 0–255 | 190 / 186 / 184 | 81.9% | 0.899 |

[Inspect the control](results/scaling.json) or run `python -m src.scale_control` from `content/`. The lift supports using native input ranges for future training. Both probes predicted both classes, so this control alone cannot explain the historical all-positive classifier.

## Why the original results remain separate

We retrained all four original models for 15 epochs each and averaged the three transfer models on a new 177/38/38 split. This diagnostic used sorted filenames, seed 42 and the [previous training pipeline](https://github.com/blck-iris/explainable-brain-tumor-mri/tree/84a9873/content/src). It preserved the original unit scaling. Of the 38 test entries, five matched training files byte for byte and two matched validation files, with one in both categories. There were only 32 distinct test files unseen in either partition.

| [Diagnostic rerun](results/diagnostic.json) | Correct out of 38 | Correct on the 32 unseen files |
|---|---:|---:|
| MobileNetV2 | 33 | 27 |
| Xception | 30 | 25 |
| EfficientNetB0 | 23 | 21 |
| Custom CNN | 23 | 21 |
| Ensemble | 30 | 25 |

Removing overlaps after training cannot undo any leakage during model selection. This exercise shows that the file-level protocol can produce overlap. The historical image lists are unavailable, so we cannot attribute the difference between the archived 34/38 and the paper's 36/38 to duplicates or any other single cause. The [summary script](../tools/diagnostic.py) checks that all runs used the same partitions and aligns predictions by index.

The new [default configuration](../content/config.yaml) removes exact copies and enables model-specific input ranges. The grouped comparison above goes further by keeping perceptual matches in the same fold.

## Reproduce the study

From the repository root, inspect the committed aggregates without installing the ML dependencies.

```sh
python tools/compare_widths.py
```

For the full experiment use [the data layout](experiments.md). The recorded run used Python 3.12.4, TensorFlow 2.20.0, Keras 3.13.2, NumPy 2.2.6, SciPy 1.18.1, scikit-learn 1.10.0 and OpenCV 4.12.0.88 on Windows CPU. Split assignments may change across library versions.

```sh
cd content
python -m pip install -r requirements.txt
python -m src.efficiency --out runs/my-study
python ../tools/compare_widths.py --input runs/my-study
```

The first run downloads ImageNet weights. Each JSON report stores a digest of the ordered unique image hashes. Check it before comparing results. No raw scans or per-image paths are required to read the published summary.

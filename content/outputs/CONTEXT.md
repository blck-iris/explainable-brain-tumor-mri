# Archived evidence

## Inputs
These are historical training artifacts. The source for published numbers is [Table I of the preprint](https://doi.org/10.64898/2026.08.06.26359900). The source for saved numbers is each model's metrics.json.

## Process
Inspect the relevant JSON first. [MobileNetV2](mobilenetv2/metrics.json) and the [ensemble](efficientnetb0/ensemble/metrics.json) have different error mixes. The nested ensemble path reflects the final model in the historical command.

## Outputs
[benchmark.py](../../benchmark.py) checks these reports and renders the comparison. Generate new reports outside this directory.

## Check
No historical split manifests or per-image scores are included. Equal test sizes cannot establish equal membership. Keep the two sources labeled and avoid attributing the gap to a particular cause without new evidence.

# Analyze evaluation scores

## Inputs
Use a new run's scores.json with one index, binary label and positive-class probability per test image.

## Process
Use [compare_widths.py](compare_widths.py) for the grouped experiment. [diagnostic.py](diagnostic.py) separately summarizes four retrained models and their ensemble from a shared trial directory.

First run `python tools/audit_split.py content/runs/trial01/mobilenetv2/split.json`. [The audit](audit_split.py) reports byte-identical copies by partition and row number. It exits with status 1 for cross-partition duplicates or contradictory labels. Investigate these before interpreting test performance. Re-encoded images and different slices from one patient can escape this check.

From the repository root run `python tools/analyze_scores.py content/runs/trial01/mobilenetv2/scores.json`. [The analyzer](analyze_scores.py) uses only the Python standard library.

## Outputs
Read the confusion counts, ROC AUC, Brier score and accuracy interval together. A lower Brier score means smaller mean squared probability error.

## Check
Compare accuracy and ROC AUC with the run's metrics.json. Preserve the threshold selected before testing. A Wilson interval assumes independent observations and cannot address patient overlap or variation between training seeds.

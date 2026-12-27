# Aggregate follow-up results

## Inputs
Use the [evaluation protocol](../efficiency.md) with the public dataset. The run directory remains local.

## Process
Compare paired inputs with [compare_widths.py](../../tools/compare_widths.py). Check that all dataset digests and partition seeds match before interpreting differences.

## Outputs
Per-width JSON contains counts and metrics per partition seed. Only the augmented and full-width reports carry paired differences from the small baseline. Keep new experiments separate from these snapshots.

## Check
Run `python tools/compare_widths.py` at the root. The check verifies counts against sensitivity and specificity and compares the generated chart with the committed file.

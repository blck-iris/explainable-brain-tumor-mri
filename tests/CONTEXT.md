# Verification

## Inputs
Run from the repository root. The fast checks need Python 3.9 or later, the archived JSON reports and the chart. No weights or scans are needed.

## Process
```sh
python benchmark.py
python tools/compare_widths.py
python -m unittest discover -s tests
```

## Outputs
The benchmark prints saved error counts and checks the figure. The test runner reports failures for malformed metrics, inconsistent partitions or scoring errors. [CI](../.github/workflows/verify.yml) runs the same checks.

## Check
With experiment dependencies installed, run `python tests/efficiency_checks.py` for grouping, held-out coverage, head scaling and paired bootstrap checks.

Run the [synthetic smoke test](smoke.py) with `python tests/smoke.py` after installing the [experiment dependencies](../content/requirements.txt) for pipeline changes. Synthetic images exercise the code only. They provide no evidence about MRI accuracy.

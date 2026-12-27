# Research tables and figures

## Inputs
[generate_results_table.py](generate_results_table.py) reads one metrics.json per immediate model directory. Nested ensemble results are excluded.

## Process
From `content/`, use `python paper/generate_results_table.py --outputs runs/trial01 --paper runs/trial01/report` after evaluating all models.

## Outputs
Inspect the generated LaTeX table and PDF plots under the trial report directory. Existing tables and figures here describe historical runs.

## Check
Verify rows against the selected JSON files. Parameter counts are total counts. Check labels and units before using any figure in a manuscript.

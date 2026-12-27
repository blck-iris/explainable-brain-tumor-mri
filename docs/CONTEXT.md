# Documentation and chart

## Inputs
Use the [evidence guide](../content/outputs/CONTEXT.md) for the two sources of benchmark values. [Experiments](experiments.md) documents the CLI.

## Process
The [efficiency experiment](efficiency.md) has its own [result records](results/CONTEXT.md). Rebuild its chart with `python tools/compare_widths.py --write` after checking the paired reports.

Update the root [README](../README.md) for reader-facing changes. Change [benchmark.py](../benchmark.py) to modify the figure, then run `python benchmark.py --write` from the root.

## Outputs
Commit [benchmark.svg](benchmark.svg) with its generator changes.

## Check
Run `python benchmark.py` and verify that README counts agree with the reports. See [tests](../tests/CONTEXT.md).

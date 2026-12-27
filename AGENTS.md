# Working on the MRI benchmark

Start with one row. Open only the linked guide and the files needed for the task.

| Task | Start here |
|---|---|
| Compare model widths, perturbations or calibration | [Follow-up study](docs/efficiency.md) and [aggregate evidence](docs/results/CONTEXT.md) |
| Understand the research question or cite results | [README](README.md) and [evidence guide](content/outputs/CONTEXT.md) |
| Train, evaluate or explain a model | [Experiment guide](content/CONTEXT.md) |
| Change preprocessing, models or split handling | [Source guide](content/src/CONTEXT.md) |
| Analyze new predictions | [Analysis guide](tools/CONTEXT.md) |
| Generate a table from saved metrics | [Paper guide](content/paper/CONTEXT.md) |
| Update the chart or documentation | [Documentation guide](docs/CONTEXT.md) |
| Verify a change | [Test guide](tests/CONTEXT.md) |

Keep public data, checkpoints and reported numbers separate from new runs. Do not commit raw images, patient identifiers, credentials, local paths or new run directories. Existing paths under `content/` are retained for compatibility with historical scripts.

Before handing off, run `python benchmark.py` and `python -m unittest discover -s tests` from the root. Report the commands run, any skipped checks, the result source and the next unresolved question. Keep clinical claims within the [study limits](README.md#study-design-and-limits).

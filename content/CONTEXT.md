# Experiments

## Inputs
Use the [training recipe](../docs/experiments.md), [configuration](src/config.py) and a local copy of the two-class dataset. Run the Python modules from this directory.

## Process
Choose a fresh trial directory. Train each model with the same dataset and partition settings. Evaluate before generating a figure. The [source guide](src/CONTEXT.md) lists the entry points.

## Outputs
New runs belong in `runs/<trial>/<model>/`. Keep paths and labels local. [Archived outputs](outputs/CONTEXT.md) belong to the historical study.

## Check
Review test membership before comparing models. Validate each scores file using the [analysis guide](../tools/CONTEXT.md). Record the commit, seed, input settings and limitations alongside new claims.

# Pocket Analysis Validation Panel

The FcRn/FncR result is now a positive control, not proof of generality.

To promote the pipeline, each new target must provide:

- a `spiral-md.pocket-analysis.v1` JSON config
- GROMACS topology usable by `make_gromacs_index.py`
- TPR/trajectory usable by `run_gromacs_metrics.py`
- no target-specific code changes

## Required panel

| target class | purpose | status |
|---|---|---|
| FcRn/FncR UCB cavity | positive control with known current evidence | available as `fcrn_ucb_cavity.json` |
| soluble enzyme pocket | ordinary protein pocket | missing input system |
| ligand-bound kinase or GPCR-like pocket | ligand-facing druggable cavity | missing input system |
| small protein-water box | stability sanity check | missing input system |
| altered PME/grid system | runtime boundary check | missing input system |

## Gate

The panel passes only if every target runs through the same scripts:

1. `make_gromacs_index.py`
2. `write_gromacs_selections.py`
3. `run_gromacs_metrics.py`
4. `summarize_gromacs_metrics.py`

Changing JSON is allowed. Changing Python for a target is not.

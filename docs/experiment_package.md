# Experiment Package

The experiment package is deterministic and local. The main runner is `scripts/run_experiment_suite.py`; figure rendering is handled by `scripts/make_cikm_figures.py`.

Primary output roots:

- Tables: `results/tables/`
- Experiment CSV/JSON/Markdown files: `results/experiments/`
- SVG plots: `results/plots/`
- Paper-ready PDF figures: `paper/2026CIKM/figures/` (or any directory passed with `--output-dir`)
- Manifest: `results/experiments/experiment_manifest.json`

The package reports mechanism simulations, held-out transformations, artifact controls, cost-latency simulation, human diagnostics, and real-LLM diagnostics. The human and LLM diagnostics are intentionally separated from the deterministic simulation tables.

# Anonymous Reproducibility Package

This repository contains the experiment code, processed benchmark artifacts, and result summaries for an anonymous CIKM 2026 submission. It is prepared for double-blind review: no author names, affiliations, emails, local absolute paths, or API credentials should be committed.

## Repository Layout

- `configs/`: dataset lock and experiment configuration.
- `scripts/`: dataset construction, deterministic experiments, figure generation, validation summaries, and optional live LLM validator pilots.
- `data/processed/`: frozen processed samples and annotation packets used by the experiments.
- `data/derived/`: lightweight template data.
- `results/`: deterministic tables, plots, audits, and selected final validator outputs.
- `docs/`: protocol notes, result summaries, and anonymization guidance.
- `tests/`: unit tests for dataset construction, validators, summaries, and figure generation.

## What Is Not Committed

The raw public datasets under `data/raw/` are intentionally excluded because they are large and one HotpotQA file exceeds GitHub's normal per-file size limit. Recreate them locally with:

```bash
python scripts/download_min_datasets.py
```

The local `.env` file is also excluded. Use `.env.example` as a template for optional live LLM runs.

High-noise live API probe/smoke outputs are ignored because they can contain gateway HTML, request ids, transient error payloads, or local path metadata. The final summarized artifacts remain available under `results/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, use `source .venv/bin/activate` instead of the Windows activation command.

## Reproduce Core Artifacts

Download raw datasets first if `data/raw/` is absent:

```bash
python scripts/download_min_datasets.py
```

Build the frozen processed dataset:

```bash
python scripts/build_decivclaim450.py
```

Run the deterministic experiment suite:

```bash
python scripts/run_experiment_suite.py
```

Generate paper-ready PDF figures inside this repository:

```bash
python scripts/make_cikm_figures.py --output-dir paper/2026CIKM/figures
```

Optional live LLM validator runs require API keys in `.env`:

```bash
python scripts/run_deepseek_validator_pilot.py --limit 10
python scripts/run_multi_model_validator_pilot.py --limit 10
```

## Real-world Robustness & Edge Deployment

The deterministic suite and frozen processed records make the released protocol inspectable. Optional live validators are a different execution path: they contact external model providers, need user-supplied credentials and can incur charges. They are not required for a first inspection of the retained results.

Relevant robustness tests concern evidence changes, retrieval errors, model/version changes and validator disagreement. Image lighting and occlusion tests do not apply directly to this text-based artifact. No edge-LLM throughput, latency, memory, power or quantization results are reported here. Re-running an offline summary does not reproduce historical API outputs.

Keep this package anonymous while review status is unresolved. A hosted demo should serve only approved processed examples and aggregate results, never raw credentials, private annotations or a browsable copy of the entire working directory.

## Tests

```bash
python -m pytest
```

Some submission-package audit checks are intended for a local paper build and may be skipped when the paper PDF package is not present.

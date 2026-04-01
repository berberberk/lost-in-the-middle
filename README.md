# Focused Reproduction of *Lost in the Middle* (Key-Value Retrieval)

This repository contains a focused reproduction of the synthetic key-value retrieval experiment from Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://aclanthology.org/2024.tacl-1.9/). The project targets the paper's central positional-robustness claim: retrieval quality depends on where the relevant information appears in context, with performance often degrading when the target key-value pair is placed in the middle.

The repository is designed as a research-grade reproduction package rather than a loose collection of notebooks. It includes canonicalized data preparation, deterministic positional subsets, manifest-driven inference, scoring, aggregation, plotting, run reports, qualitative review exports, and paper-ready figure generation.

![Main reproduction figure](outputs/curated/figures/eeml_abstract_main_figure.png)

## At a Glance

- Reproduction target: the key-value retrieval track from *Lost in the Middle*
- Primary setting: API-based inference with Gemini 2.0 Flash-Lite via OpenRouter
- Additional analysis: query-aware prompting, 1200-key length extension, and a 300-key Llama 3.3 70B comparison
- Outputs: predictions, scored files, metrics tables, plots, Markdown run reports, review sets, and LaTeX manuscript assets
- Current manuscript source: [paper/main.tex](paper/main.tex)

## Reproduction Scope

### In Scope

- Positional sweeps at 140 and 300 keys
- Edge-vs-middle gap computation from aggregated metrics
- Artifact-complete run reporting
- Query-aware mitigation experiments on matched positional subsets
- Harder-length extension at 1200 keys

### Out of Scope

- Full replication of every experiment in the original paper
- Exact numerical reproduction on the original model family
- Multi-document QA reproduction
- Strong breakpoint claims across a fully controlled 140/300/600/1200 model-matched sweep

This is therefore a **focused reproduction** of the paper's key-value positional effect, not a claim of full-paper replication.

## Main Findings

The central qualitative effect reproduces in our Gemini-based setup and becomes much stronger at longer context length.

| Setting | Model | Prompt | Examples | Exact match | Edge-minus-middle gap |
| --- | --- | --- | ---: | ---: | ---: |
| 140 keys | Gemini 2.0 Flash-Lite | baseline | 500 | 98.2% | 3.0 pp |
| 300 keys | Gemini 2.0 Flash-Lite | baseline | 500 | 96.2% | 3.8 pp |
| 300 keys | Gemini 2.0 Flash-Lite | query-aware | 500 | 100.0% | 0.0 pp |
| 300 keys | Llama 3.3 70B | baseline | 500 | 99.2% | 0.5 pp |
| 1200 keys | Gemini 2.0 Flash-Lite | baseline | 250 | 90.0% | 16.7 pp |
| 1200 keys | Gemini 2.0 Flash-Lite | query-aware | 250 | 100.0% | 0.0 pp |

Interpretation:

- The classic middle-drop pattern is visible at 140 and 300 keys.
- The effect becomes pronounced at 1200 keys.
- Query-aware prompting removes the positional gap entirely in our 300-key and 1200-key Gemini runs.
- The 300-key Llama run suggests that the size of the effect is model-dependent rather than uniform across modern long-context systems.

The cleanest long-context evidence comes from the 1200-key runs, both of which completed with zero provider failures and zero parse failures.

## Key Artifacts

### Paper-Facing Assets

- Main figure: [outputs/curated/figures/eeml_abstract_main_figure.pdf](outputs/curated/figures/eeml_abstract_main_figure.pdf)
- Supporting model-comparison figure: [outputs/curated/figures/eeml_abstract_model_comparison_300.pdf](outputs/curated/figures/eeml_abstract_model_comparison_300.pdf)
- Extended abstract source: [paper/main.tex](paper/main.tex)
- Bibliography: [paper/references.bib](paper/references.bib)

### Representative Run Reports

- 140-key Gemini baseline: [outputs/curated/reports/kv_140_baseline_gemini.md](outputs/curated/reports/kv_140_baseline_gemini.md)
- 300-key Gemini baseline: [outputs/curated/reports/kv_300_baseline_gemini.md](outputs/curated/reports/kv_300_baseline_gemini.md)
- 300-key Gemini query-aware: [outputs/curated/reports/kv_300_query_aware_gemini.md](outputs/curated/reports/kv_300_query_aware_gemini.md)
- 300-key Llama baseline: [outputs/curated/reports/kv_300_baseline_llama33.md](outputs/curated/reports/kv_300_baseline_llama33.md)
- 1200-key Gemini baseline: [outputs/curated/reports/kv_1200_baseline_gemini_5x50.md](outputs/curated/reports/kv_1200_baseline_gemini_5x50.md)
- 1200-key Gemini query-aware: [outputs/curated/reports/kv_1200_query_aware_gemini_5x50.md](outputs/curated/reports/kv_1200_query_aware_gemini_5x50.md)

## Repository Structure

```text
configs/         experiment manifests, prompt configs, model configs
data/            raw assets, generated canonical data, subsets, manifests
outputs/         curated reviewer-facing artifacts plus raw run outputs
paper/           EEML-facing LaTeX manuscript and bibliography
scripts/         end-to-end CLI pipeline from data acquisition to paper figures
src/             reusable package code
tests/           smoke, golden, and pipeline tests
```

## Reproducibility Design

The repository is organized around explicit artifact contracts.

- Data acquisition writes manifests and normalized canonical data.
- Inference is manifest-driven and records run metadata.
- Scoring produces structured JSONL with exact and normalized exact match.
- Aggregation produces position curves, breakpoint summaries, and prompt-comparison tables.
- Plotting exports `png`, `pdf`, plot CSVs, and metadata sidecars.
- Reporting writes Markdown summaries with artifact inventories and config hashes.
- Review export creates qualitative slices for manual inspection.

This design is intended to make reproduction claims auditable rather than presentation-only.

## Environment Setup

### Requirements

- Python 3.11+
- `uv` recommended for environment management
- OpenRouter API key for inference runs

### Install

```bash
uv sync --extra dev
```

Alternative:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Configure

```bash
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`.

### Bootstrap

```bash
uv run python scripts/bootstrap.py
```

Strict mode:

```bash
uv run python scripts/bootstrap.py --require-api-key
```

## Minimal End-to-End Reproduction Path

### 1. Fetch official assets

```bash
uv run python scripts/fetch_assets.py
```

### 2. Inspect and export canonicalized data

```bash
uv run python scripts/inspect_data.py --export-canonical
```

### 3. Build a smoke subset

```bash
uv run python scripts/prepare_eval_splits.py --subset-name smoke_140_5x20
```

### 4. Run smoke inference

```bash
uv run python scripts/run_kv_inference.py \
  --config configs/experiments/kv_140_baseline_gemini.yaml \
  --max-examples 25
```

### 5. Score, aggregate, plot, and report

```bash
RUN_ID=<RUN_ID_FROM_PREVIOUS_STEP>

uv run python scripts/score_kv_predictions.py --run-id "$RUN_ID"
uv run python scripts/aggregate_metrics.py --run-id "$RUN_ID"
uv run python scripts/plot_position_curves.py --run-id "$RUN_ID"
uv run python scripts/plot_breakpoint_curve.py --run-id "$RUN_ID"
uv run python scripts/plot_error_slices.py --run-id "$RUN_ID"
uv run python scripts/build_run_report.py --run-id "$RUN_ID"
uv run python scripts/export_review_sets.py --run-id "$RUN_ID"
```

## Main Experiment Manifests

| Manifest | Purpose |
| --- | --- |
| `configs/experiments/kv_140_baseline_gemini.yaml` | 140-key baseline positional sweep |
| `configs/experiments/kv_300_baseline_gemini.yaml` | 300-key baseline positional sweep |
| `configs/experiments/kv_300_query_aware_gemini.yaml` | 300-key query-aware mitigation |
| `configs/experiments/kv_300_baseline_llama33.yaml` | 300-key cross-model comparison |
| `configs/experiments/kv_1200_baseline_gemini_5x50.yaml` | 1200-key harder-length baseline |
| `configs/experiments/kv_1200_query_aware_gemini_5x50.yaml` | 1200-key harder-length mitigation |
| `configs/experiments/kv_breakpoint_baseline_qwen.yaml` | edge-vs-middle breakpoint workflow |

## Example Commands for the Main Runs

### 140-key baseline

```bash
uv run python scripts/prepare_eval_splits.py --subset-name main_140_5x100
uv run python scripts/run_kv_inference.py --config configs/experiments/kv_140_baseline_gemini.yaml
```

### 300-key baseline

```bash
uv run python scripts/prepare_eval_splits.py --subset-name main_300_5x100
uv run python scripts/run_kv_inference.py --config configs/experiments/kv_300_baseline_gemini.yaml
```

### 1200-key baseline (Gemini, 5x50)

```bash
uv run python scripts/prepare_eval_splits.py \
  --subset-name main_1200_5x50 \
  --num-keys 1200 \
  --positions 0,299,599,899,1199 \
  --n-per-position 50 \
  --input-path data/generated/kv/generated_1200_keys_300_seed42.jsonl

uv run python scripts/run_kv_inference.py \
  --config configs/experiments/kv_1200_baseline_gemini_5x50.yaml \
  --require-successful-coverage \
  --max-provider-requeues-per-example 2
```

### 1200-key query-aware comparison

```bash
uv run python scripts/run_kv_inference.py \
  --config configs/experiments/kv_1200_query_aware_gemini_5x50.yaml \
  --require-successful-coverage \
  --max-provider-requeues-per-example 2
```

## Paper-Ready Figure Generation

The repository includes a dedicated abstract-style plotting path that does not overwrite report plots.

```bash
uv run python scripts/plot_abstract_figures.py \
  --breakpoint-table outputs/kv140_rerun_20260331/metrics/20260331T090637844712Z_kv_140_baseline_breakpoint_curve.csv \
  --breakpoint-table outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_breakpoint_curve.csv \
  --breakpoint-table outputs/metrics/20260331T223337549931Z_kv_1200_baseline_gemini_5x50_breakpoint_curve.csv \
  --prompt-comparison-table outputs/metrics/kv1200_gemini_baseline_vs_query_aware_prompt_comparison_curve.csv \
  --model-position-table outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_position_curve.csv \
  --model-position-table outputs/kv300_run_20260331/metrics/20260331T144414966160Z_kv_300_baseline_llama33_position_curve.csv \
  --output-dir outputs/curated/figures \
  --stem-prefix eeml_abstract
```

Generated files:

- `outputs/curated/figures/eeml_abstract_main_figure.pdf`
- `outputs/curated/figures/eeml_abstract_prompt_comparison_1200.pdf`
- `outputs/curated/figures/eeml_abstract_model_comparison_300.pdf`
- `outputs/curated/figures/eeml_abstract_gap_scaling.pdf`

## Manuscript Source

The `paper/` directory contains a two-column 11pt LaTeX manuscript prepared for an EEML-style extended abstract:

- [paper/main.tex](paper/main.tex)
- [paper/references.bib](paper/references.bib)
- [paper/README.md](paper/README.md)

Compile from `paper/`:

```bash
latexmk -pdf main.tex
```

## Testing

```bash
uv run pytest -q
```

## Limitations

- The repository reproduces the phenomenon, not exact original model numbers.
- Primary runs use contemporary API-served models rather than the paper's original systems.
- The current long-context extension is strongest at 1200 keys, but does not yet establish a definitive breakpoint across a fully matched 140/300/600/1200 sweep.
- API inference introduces provider-side variance that is absent in fully local inference.

These limitations are discussed directly in the manuscript rather than hidden.

## Citation

If you use this repository, please cite the original paper:

```bibtex
@article{liu2024lost,
  title = {Lost in the Middle: How Language Models Use Long Contexts},
  author = {Liu, Nelson F. and Lin, Kevin and Hewitt, John and Paranjape, Ashwin and Bevilacqua, Michele and Petroni, Fabio and Liang, Percy},
  journal = {Transactions of the Association for Computational Linguistics},
  volume = {12},
  pages = {157--173},
  year = {2024},
  doi = {10.1162/tacl_a_00638},
  url = {https://aclanthology.org/2024.tacl-1.9/}
}
```

## License

[MIT](LICENSE)

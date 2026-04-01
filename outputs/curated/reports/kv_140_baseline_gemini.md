# Run Report: 20260331T090637844712Z_kv_140_baseline

Generated at: 2026-03-31T10:03:02Z

## Run Metadata
- run_id: `20260331T090637844712Z_kv_140_baseline`
- experiment_name: `kv_140_baseline`
- provider: `openrouter`
- model_name: `google/gemini-2.0-flash-lite-001`
- prompt_mode: `baseline`
- started_at_utc: `2026-03-31T09:06:37Z`
- completed_at_utc: `2026-03-31T09:17:17Z`
- duration_sec: `639.185416`

## Dataset Summary
- subset_path: `/Users/berk/Dev/projects/lost-in-the-middle/data/subsets/kv/main_140_5x100.jsonl`
- n_examples_planned: `500`
- n_examples_processed: `500`
- n_successful: `498`
- n_provider_failures: `2`
- n_parse_failures: `0`

## Key Metrics
- accuracy_em: `0.982000`
- accuracy_normalized_em: `0.982000`
- error_rate: `0.004000`
- edge_minus_middle_gap: `0.030000`
- best_minus_worst_gap: `0.040000`
- worst_position: `index=34 accuracy=0.960000`

## Latency and Cost Summary
- mean_latency_ms: `1155.570201`
- total_estimated_cost_usd: `0.382588`
- sum_total_tokens: `5056713.000000`

## Failure Slices
| failure_category | count |
| --- | ---: |
| none | 491 |
| wrong_value | 7 |
| provider_error | 2 |

## Artifact Inventory
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/logs/errors/20260331T090637844712Z_kv_140_baseline.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/logs/run_metadata/20260331T090637844712Z_kv_140_baseline.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/metrics/20260331T090637844712Z_kv_140_baseline_breakpoint_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/metrics/20260331T090637844712Z_kv_140_baseline_breakpoint_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/metrics/20260331T090637844712Z_kv_140_baseline_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/metrics/20260331T090637844712Z_kv_140_baseline_position_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/metrics/20260331T090637844712Z_kv_140_baseline_prompt_comparison.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/metrics/20260331T090637844712Z_kv_140_baseline_prompt_comparison.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_error_slices.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_error_slices.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_error_slices.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_error_slices.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_position_curve.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_position_curve.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/plots/20260331T090637844712Z_kv_140_baseline_position_curve.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/predictions/20260331T090637844712Z_kv_140_baseline.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv140_rerun_20260331/scored/20260331T090637844712Z_kv_140_baseline.jsonl`

## Reproducibility
- manifest_path: `/Users/berk/Dev/projects/lost-in-the-middle/configs/experiments/kv_140_baseline_gemini.yaml`
- manifest_sha256: `57eb25f245623a15b9dea2ff14e79ebec80019a9c17f2f94603e154cbc481f6a`
- subset_sha256: `9a78190a80c19d532b5ee214c693bc016eac31da9f8944355eece5521e9b23f0`
- prompt_config_sha256: `21c2823aedfe79d74d0ec9b3d425887e6be875f9d739a8a1041bad59310e1e8d`
- model_config_sha256: `273fb32ec3156b25c7d5cc57689b8042f5d9a140ae4ff193c13420e516a7f46d`
- git_commit: `a7dcd549fcb53090262df028b762a24c0d93f123`
- python_version: `3.13.5`
- platform: `macOS-15.6.1-arm64-arm-64bit-Mach-O`

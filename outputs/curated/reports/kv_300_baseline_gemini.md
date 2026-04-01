# Run Report: 20260331T115933120124Z_kv_300_baseline

Generated at: 2026-03-31T12:18:49Z

## Run Metadata
- run_id: `20260331T115933120124Z_kv_300_baseline`
- experiment_name: `kv_300_baseline`
- provider: `openrouter`
- model_name: `google/gemini-2.0-flash-lite-001`
- prompt_mode: `baseline`
- started_at_utc: `2026-03-31T11:59:33Z`
- completed_at_utc: `2026-03-31T12:17:53Z`
- duration_sec: `1099.513697`

## Dataset Summary
- subset_path: `/Users/berk/Dev/projects/lost-in-the-middle/data/subsets/kv/main_300_5x100.jsonl`
- n_examples_planned: `500`
- n_examples_processed: `500`
- n_successful: `494`
- n_provider_failures: `6`
- n_parse_failures: `0`

## Key Metrics
- accuracy_em: `0.962000`
- accuracy_normalized_em: `0.962000`
- error_rate: `0.012000`
- edge_minus_middle_gap: `0.038333`
- best_minus_worst_gap: `0.070000`
- worst_position: `index=224 accuracy=0.920000`

## Latency and Cost Summary
- mean_latency_ms: `2076.411050`
- total_estimated_cost_usd: `0.804370`
- sum_total_tokens: `10711944.000000`

## Failure Slices
| failure_category | count |
| --- | ---: |
| none | 481 |
| wrong_value | 13 |
| provider_error | 6 |

## Artifact Inventory
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/logs/errors/20260331T115933120124Z_kv_300_baseline.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/logs/run_metadata/20260331T115933120124Z_kv_300_baseline.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_breakpoint_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_breakpoint_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_position_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_prompt_comparison.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T115933120124Z_kv_300_baseline_prompt_comparison.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_error_slices_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T115933120124Z_kv_300_baseline_position_curve_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/predictions/20260331T115933120124Z_kv_300_baseline.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/scored/20260331T115933120124Z_kv_300_baseline.jsonl`

## Reproducibility
- manifest_path: `/Users/berk/Dev/projects/lost-in-the-middle/configs/experiments/kv_300_baseline_gemini.yaml`
- manifest_sha256: `8355dd298a88e84c771ac93f27a007c5d0157feba63c5d99122979669a8c1663`
- subset_sha256: `0b63d6dbf127a47ad6e97ec2eecfa53f674fedbf763f3d1ab316f8b1cd93fee4`
- prompt_config_sha256: `21c2823aedfe79d74d0ec9b3d425887e6be875f9d739a8a1041bad59310e1e8d`
- model_config_sha256: `273fb32ec3156b25c7d5cc57689b8042f5d9a140ae4ff193c13420e516a7f46d`
- git_commit: `a7dcd549fcb53090262df028b762a24c0d93f123`
- python_version: `3.13.5`
- platform: `macOS-15.6.1-arm64-arm-64bit-Mach-O`

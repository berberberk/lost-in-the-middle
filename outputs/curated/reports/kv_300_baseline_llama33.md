# Run Report: 20260331T144414966160Z_kv_300_baseline_llama33

Generated at: 2026-03-31T15:15:57Z

## Run Metadata
- run_id: `20260331T144414966160Z_kv_300_baseline_llama33`
- experiment_name: `kv_300_baseline_llama33`
- provider: `openrouter`
- model_name: `meta-llama/llama-3.3-70b-instruct:nitro`
- prompt_mode: `baseline`
- started_at_utc: `2026-03-31T14:44:15Z`
- completed_at_utc: `2026-03-31T15:02:22Z`
- duration_sec: `1087.490714`

## Dataset Summary
- subset_path: `/Users/berk/Dev/projects/lost-in-the-middle/data/subsets/kv/main_300_5x100.jsonl`
- n_examples_planned: `500`
- n_examples_processed: `500`
- n_successful: `498`
- n_provider_failures: `0`
- n_parse_failures: `2`

## Key Metrics
- accuracy_em_provider_success_only: `0.992000`
- accuracy_normalized_em_provider_success_only: `0.992000`
- provider_success_rate: `1.000000`
- accuracy_em_all_examples: `0.992000`
- system_error_rate_all_examples: `0.004000`
- edge_minus_middle_gap: `0.005000`
- best_minus_worst_gap: `0.020000`
- worst_position: `index=149 accuracy=0.980000`

## Latency and Cost Summary
- mean_latency_ms: `1863.822243`
- total_estimated_cost_usd: `4.584557`
- sum_total_tokens: `7636293.000000`

## Failure Slices
| failure_category | count |
| --- | ---: |
| none | 496 |
| truncated_response | 2 |
| wrong_value | 2 |

## Artifact Inventory
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/logs/errors/20260331T144414966160Z_kv_300_baseline_llama33.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/logs/run_metadata/20260331T144414966160Z_kv_300_baseline_llama33.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T144414966160Z_kv_300_baseline_llama33_breakpoint_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T144414966160Z_kv_300_baseline_llama33_breakpoint_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T144414966160Z_kv_300_baseline_llama33_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T144414966160Z_kv_300_baseline_llama33_position_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T144414966160Z_kv_300_baseline_llama33_prompt_comparison.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T144414966160Z_kv_300_baseline_llama33_prompt_comparison.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_error_slices_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T144414966160Z_kv_300_baseline_llama33_position_curve_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/predictions/20260331T144414966160Z_kv_300_baseline_llama33.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/scored/20260331T144414966160Z_kv_300_baseline_llama33.jsonl`

## Reproducibility
- manifest_path: `/Users/berk/Dev/projects/lost-in-the-middle/configs/experiments/kv_300_baseline_llama33.yaml`
- manifest_sha256: `58c923176b358c67ec667e03de96da73961663abbd3093c6a3007ce018b03526`
- subset_sha256: `0b63d6dbf127a47ad6e97ec2eecfa53f674fedbf763f3d1ab316f8b1cd93fee4`
- prompt_config_sha256: `21c2823aedfe79d74d0ec9b3d425887e6be875f9d739a8a1041bad59310e1e8d`
- model_config_sha256: `19347c5e535a9432d59517cee859839d43ea0c077521128e18233604c71a5acb`
- git_commit: `a7dcd549fcb53090262df028b762a24c0d93f123`
- python_version: `3.13.5`
- platform: `macOS-15.6.1-arm64-arm-64bit-Mach-O`

# Run Report: 20260331T153758372742Z_kv_300_query_aware_gemini

Generated at: 2026-03-31T16:06:37Z

## Run Metadata
- run_id: `20260331T153758372742Z_kv_300_query_aware_gemini`
- experiment_name: `kv_300_query_aware_gemini`
- provider: `openrouter`
- model_name: `google/gemini-2.0-flash-lite-001`
- prompt_mode: `query_aware`
- started_at_utc: `2026-03-31T15:37:58Z`
- completed_at_utc: `2026-03-31T15:50:16Z`
- duration_sec: `737.812521`

## Dataset Summary
- subset_path: `/Users/berk/Dev/projects/lost-in-the-middle/data/subsets/kv/main_300_5x100.jsonl`
- n_examples_planned: `500`
- n_examples_processed: `500`
- n_successful: `500`
- n_provider_failures: `0`
- n_parse_failures: `0`

## Key Metrics
- accuracy_em_provider_success_only: `1.000000`
- accuracy_normalized_em_provider_success_only: `1.000000`
- provider_success_rate: `1.000000`
- accuracy_em_all_examples: `1.000000`
- system_error_rate_all_examples: `0.000000`
- edge_minus_middle_gap: `0.000000`
- best_minus_worst_gap: `0.000000`
- worst_position: `index=0 accuracy=1.000000`

## Latency and Cost Summary
- mean_latency_ms: `1472.909404`
- total_estimated_cost_usd: `0.815110`
- sum_total_tokens: `10817295.000000`

## Failure Slices
| failure_category | count |
| --- | ---: |
| none | 500 |

## Artifact Inventory
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/logs/errors/20260331T153758372742Z_kv_300_query_aware_gemini.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/logs/run_metadata/20260331T153758372742Z_kv_300_query_aware_gemini.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T153758372742Z_kv_300_query_aware_gemini_breakpoint_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T153758372742Z_kv_300_query_aware_gemini_breakpoint_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T153758372742Z_kv_300_query_aware_gemini_prompt_comparison.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/metrics/20260331T153758372742Z_kv_300_query_aware_gemini_prompt_comparison.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_error_slices_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/plots/20260331T153758372742Z_kv_300_query_aware_gemini_position_curve_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/predictions/20260331T153758372742Z_kv_300_query_aware_gemini.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/kv300_run_20260331/scored/20260331T153758372742Z_kv_300_query_aware_gemini.jsonl`

## Reproducibility
- manifest_path: `/Users/berk/Dev/projects/lost-in-the-middle/configs/experiments/kv_300_query_aware_gemini.yaml`
- manifest_sha256: `68a9433a3f43d84f3bbc1a348346a940cbcd400e4c5f51834f5e486af2e0095c`
- subset_sha256: `0b63d6dbf127a47ad6e97ec2eecfa53f674fedbf763f3d1ab316f8b1cd93fee4`
- prompt_config_sha256: `5341241e5978f2d549fdb7809bc3f9a2d66eada3380a862240a87d6a89b8f665`
- model_config_sha256: `273fb32ec3156b25c7d5cc57689b8042f5d9a140ae4ff193c13420e516a7f46d`
- git_commit: `a7dcd549fcb53090262df028b762a24c0d93f123`
- python_version: `3.13.5`
- platform: `macOS-15.6.1-arm64-arm-64bit-Mach-O`

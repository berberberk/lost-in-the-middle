# Run Report: 20260331T233834764853Z_kv_1200_query_aware_gemini_5x50

Generated at: 2026-03-31T23:51:22Z

## Run Metadata
- run_id: `20260331T233834764853Z_kv_1200_query_aware_gemini_5x50`
- experiment_name: `kv_1200_query_aware_gemini_5x50`
- provider: `openrouter`
- model_name: `google/gemini-2.0-flash-lite-001`
- prompt_mode: `query_aware`
- started_at_utc: `2026-03-31T23:38:35Z`
- completed_at_utc: `2026-03-31T23:49:55Z`
- duration_sec: `680.169959`

## Dataset Summary
- subset_path: `/Users/berk/Dev/projects/lost-in-the-middle/data/subsets/kv/main_1200_5x50.jsonl`
- n_examples_planned: `250`
- n_examples_processed: `250`
- n_successful: `250`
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
- mean_latency_ms: `2717.505666`
- total_estimated_cost_usd: `1.616690`
- sum_total_tokens: `21530482.000000`

## Failure Slices
| failure_category | count |
| --- | ---: |
| none | 250 |

## Artifact Inventory
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/logs/errors/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/logs/run_metadata/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/metrics/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_breakpoint_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/metrics/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_breakpoint_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/metrics/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/metrics/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/metrics/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_prompt_comparison.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/metrics/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_prompt_comparison.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_breakpoint_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_breakpoint_curve.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_breakpoint_curve.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_breakpoint_curve.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_error_slices_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve_zoomed.csv`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve_zoomed.meta.json`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve_zoomed.pdf`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/plots/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50_position_curve_zoomed.png`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/predictions/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50.jsonl`
- `/Users/berk/Dev/projects/lost-in-the-middle/outputs/scored/20260331T233834764853Z_kv_1200_query_aware_gemini_5x50.jsonl`

## Reproducibility
- manifest_path: `/Users/berk/Dev/projects/lost-in-the-middle/configs/experiments/kv_1200_query_aware_gemini_5x50.yaml`
- manifest_sha256: `9c78b0c16f0f884f63d4d9256fd652385f66313fcc638148b0f980602b41c2e1`
- subset_sha256: `0f0bdebc8a52e3ef91250ca1bc5422e63d5609bbb74ea3dccefb9b92e96e764f`
- prompt_config_sha256: `5341241e5978f2d549fdb7809bc3f9a2d66eada3380a862240a87d6a89b8f665`
- model_config_sha256: `273fb32ec3156b25c7d5cc57689b8042f5d9a140ae4ff193c13420e516a7f46d`
- git_commit: `a7dcd549fcb53090262df028b762a24c0d93f123`
- python_version: `3.13.5`
- platform: `macOS-15.6.1-arm64-arm-64bit-Mach-O`

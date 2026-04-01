"""Analysis helpers for scoring and aggregation stages."""

from litm_repro.analysis.aggregate import (
    AggregationTables,
    aggregate_all,
    aggregate_position_slices,
    aggregate_prompt_slices,
    aggregate_run_summaries,
    compute_edge_middle_metrics,
)
from litm_repro.analysis.prompt_comparison import (
    PromptComparisonTables,
    build_prompt_comparison_tables,
)
from litm_repro.analysis.report_builder import (
    build_batch_report_markdown,
    build_run_report_markdown,
    write_report_markdown,
)
from litm_repro.analysis.scoring import ScoreSummary, score_prediction_record, score_prediction_records
from litm_repro.analysis.slices import build_manual_review_sets, write_manual_review_artifacts

__all__ = [
    "AggregationTables",
    "PromptComparisonTables",
    "ScoreSummary",
    "aggregate_all",
    "aggregate_position_slices",
    "aggregate_prompt_slices",
    "aggregate_run_summaries",
    "build_prompt_comparison_tables",
    "build_batch_report_markdown",
    "build_manual_review_sets",
    "build_run_report_markdown",
    "compute_edge_middle_metrics",
    "score_prediction_record",
    "score_prediction_records",
    "write_manual_review_artifacts",
    "write_report_markdown",
]

"""Contract tests for experiment/model/prompt config scaffolding."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs"

MODEL_CONFIGS = (
    "models/gemini_flash_lite_openrouter.yaml",
    "models/llama33_70b_nitro_openrouter.yaml",
    "models/qwen_72b_openrouter.yaml",
    "models/qwen_3b_local.yaml",
)

PROMPT_CONFIGS = (
    "prompts/baseline.yaml",
    "prompts/query_aware.yaml",
)

EXPERIMENT_CONFIGS = (
    "experiments/kv_140_baseline_gemini.yaml",
    "experiments/kv_300_baseline_gemini.yaml",
    "experiments/kv_300_query_aware_gemini.yaml",
    "experiments/kv_300_baseline_llama33.yaml",
    "experiments/kv_300_baseline_qwen.yaml",
    "experiments/kv_1200_baseline_qwen.yaml",
    "experiments/kv_breakpoint_baseline_qwen.yaml",
    "experiments/kv_1200_query_aware_qwen.yaml",
)


def _read_yaml_object(path: Path) -> dict[str, Any]:
    """Read YAML payload and enforce dictionary top-level contract."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict), f"{path} must contain a YAML object."
    return payload


def test_required_config_files_exist() -> None:
    expected = [*MODEL_CONFIGS, *PROMPT_CONFIGS, *EXPERIMENT_CONFIGS]
    missing = [relative_path for relative_path in expected if not (CONFIG_ROOT / relative_path).exists()]
    assert not missing, f"Missing required config files: {missing}"


def test_model_configs_follow_minimum_contract() -> None:
    for relative_path in MODEL_CONFIGS:
        config = _read_yaml_object(CONFIG_ROOT / relative_path)
        assert int(config["config_version"]) >= 1
        assert isinstance(config["model_name"], str) and config["model_name"]

        provider = config["provider"]
        assert isinstance(provider, dict)
        assert provider["type"] in {"openrouter", "local"}
        assert isinstance(provider["model"], str) and provider["model"]

        request = config["request"]
        assert isinstance(request, dict)
        assert int(request["max_output_tokens"]) > 0
        assert float(request["temperature"]) >= 0.0
        assert 0.0 < float(request["top_p"]) <= 1.0
        assert int(request["timeout_seconds"]) > 0


def test_openrouter_retrieval_models_allow_enough_output_tokens_for_uuid_answers() -> None:
    for relative_path in (
        "models/gemini_flash_lite_openrouter.yaml",
        "models/llama33_70b_nitro_openrouter.yaml",
        "models/qwen_72b_openrouter.yaml",
    ):
        config = _read_yaml_object(CONFIG_ROOT / relative_path)
        request = config["request"]
        assert int(request["max_output_tokens"]) >= 48


def test_prompt_configs_follow_minimum_contract() -> None:
    for relative_path in PROMPT_CONFIGS:
        config = _read_yaml_object(CONFIG_ROOT / relative_path)
        assert int(config["config_version"]) >= 1
        assert isinstance(config["prompt_name"], str) and config["prompt_name"]
        assert config["mode"] in {"baseline", "query_aware"}
        assert isinstance(config["template_name"], str) and config["template_name"]
        assert isinstance(config["template_version"], str) and config["template_version"]

        instructions = config["instructions"]
        assert isinstance(instructions, dict)
        assert isinstance(instructions["task"], str) and instructions["task"]
        assert isinstance(instructions["format"], str) and instructions["format"]

        constraints = config["output_constraints"]
        assert isinstance(constraints, dict)
        assert isinstance(constraints["return_only_value"], bool)
        assert isinstance(constraints["forbid_explanations"], bool)


def test_experiment_configs_follow_minimum_contract() -> None:
    for relative_path in EXPERIMENT_CONFIGS:
        config = _read_yaml_object(CONFIG_ROOT / relative_path)

        assert isinstance(config["experiment_name"], str) and config["experiment_name"]
        assert isinstance(config["run_group"], str) and config["run_group"]
        assert int(config["seed"]) >= 0

        model_config_path = PROJECT_ROOT / str(config["model_config"])
        prompt_config_path = PROJECT_ROOT / str(config["prompt_config"])
        assert model_config_path.exists(), f"Model config reference not found: {model_config_path}"
        assert prompt_config_path.exists(), f"Prompt config reference not found: {prompt_config_path}"

        subset = config["subset"]
        assert isinstance(subset, dict)
        assert isinstance(subset["name"], str) and subset["name"]
        assert subset["kind"] in {"single", "breakpoint"}
        if subset["kind"] == "single":
            assert int(subset["num_keys"]) > 1
            assert int(subset["n_per_position"]) > 0
            positions = subset.get("positions")
            if positions is not None:
                assert isinstance(positions, list) and positions
        else:
            lengths = subset.get("lengths")
            assert isinstance(lengths, list) and len(lengths) >= 2
            assert all(int(value) > 1 for value in lengths)
            assert int(subset["n_per_position"]) > 0

        input_config = config["input"]
        assert isinstance(input_config, dict)
        assert isinstance(input_config["path"], str) and input_config["path"]

        evaluation = config["evaluation"]
        assert isinstance(evaluation, dict)
        assert isinstance(evaluation["metric_primary"], str) and evaluation["metric_primary"]
        assert isinstance(evaluation["metric_secondary"], str) and evaluation["metric_secondary"]

        logging = config["logging"]
        assert isinstance(logging, dict)
        assert isinstance(logging["save_prompts"], bool)
        assert isinstance(logging["save_raw_responses"], bool)
        assert isinstance(logging["save_usage"], bool)
        assert int(logging["sample_debug_examples"]) >= 0

        cost_control = config["cost_control"]
        assert isinstance(cost_control, dict)
        assert float(cost_control["max_total_cost_usd"]) >= 0.0
        assert 0.0 <= float(cost_control["stop_on_error_rate"]) <= 1.0

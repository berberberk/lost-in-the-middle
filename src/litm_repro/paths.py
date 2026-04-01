"""Project path helpers and directory bootstrap logic."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"

DATA_SUBDIRS = (
    "raw/litm",
    "generated/kv",
    "subsets",
    "manifests",
)

OUTPUT_SUBDIRS = (
    "predictions",
    "scored",
    "metrics",
    "plots",
    "reports",
    "logs",
)


def ensure_output_dirs(output_root: Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Path]:
    """Create the required output directory tree and return created paths."""
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    created: dict[str, Path] = {"root": output_root}
    for subdir in OUTPUT_SUBDIRS:
        path = output_root / subdir
        path.mkdir(parents=True, exist_ok=True)
        created[subdir] = path
    return created


def ensure_data_dirs(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, Path]:
    """Create the required data directory tree and return created paths."""
    data_root = data_root.resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    created: dict[str, Path] = {"root": data_root}
    for subdir in DATA_SUBDIRS:
        path = data_root / subdir
        path.mkdir(parents=True, exist_ok=True)
        created[subdir] = path
    return created


def build_data_paths(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, Path]:
    """Return commonly used data paths for scripts."""
    root = data_root.resolve()
    return {
        "root": root,
        "raw_litm": root / "raw" / "litm",
        "generated_kv": root / "generated" / "kv",
        "subsets": root / "subsets",
        "manifests": root / "manifests",
    }

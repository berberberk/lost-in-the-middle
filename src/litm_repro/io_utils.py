"""I/O helpers for JSON and JSONL artifacts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def ensure_parent_dir(path: Path) -> None:
    """Create parent directory for a file path if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)


def open_text(path: Path, mode: str = "rt"):
    """Open text file with transparent gzip support."""
    if "b" in mode:
        raise ValueError("open_text only supports text modes.")
    if path.suffix == ".gz":
        return gzip.open(path, mode=mode, encoding="utf-8")
    return path.open(mode=mode, encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk."""
    with open_text(path, "rt") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected top-level JSON object in {path}, got {type(payload).__name__}.")
    return payload


def write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Write JSON payload with deterministic formatting."""
    ensure_parent_dir(path)
    with open_text(path, "wt") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=indent, sort_keys=True)
        handle.write("\n")


def iter_jsonl(path: Path, *, strict: bool = True) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL or JSONL.GZ file."""
    with open_text(path, "rt") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
                continue
            if not isinstance(payload, dict):
                if strict:
                    raise ValueError(
                        f"Expected JSON object at {path}:{line_no}, got {type(payload).__name__}."
                    )
                continue
            yield payload


def iter_jsonl_with_line_numbers(path: Path, *, strict: bool = True) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield line number and JSON object pairs from JSONL/JSONL.GZ file."""
    with open_text(path, "rt") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
                continue
            if not isinstance(payload, dict):
                if strict:
                    raise ValueError(
                        f"Expected JSON object at {path}:{line_no}, got {type(payload).__name__}."
                    )
                continue
            yield line_no, payload


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    """Write JSONL records and return count."""
    ensure_parent_dir(path)
    count = 0
    with open_text(path, "wt") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True))
            handle.write("\n")
            count += 1
    return count

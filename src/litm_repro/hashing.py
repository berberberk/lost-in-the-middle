"""Hashing helpers used for reproducibility and manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path, *, chunk_size: int = 1_048_576) -> str:
    """Compute SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    """Compute SHA-256 hash of a text value."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_hash_json(payload: Any) -> str:
    """Compute deterministic hash for JSON-serializable payload."""
    dumped = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return sha256_text(dumped)

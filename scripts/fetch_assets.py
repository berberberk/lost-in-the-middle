#!/usr/bin/env python3
"""Acquire official Lost-in-the-Middle KV assets and write acquisition manifest."""

from __future__ import annotations

import argparse
import shutil
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from litm_repro.config import get_settings
from litm_repro.hashing import sha256_file
from litm_repro.io_utils import iter_jsonl, write_json
from litm_repro.logging_utils import configure_logging, get_logger, utc_now_iso
from litm_repro.paths import build_data_paths, ensure_data_dirs

DEFAULT_ASSET_FILENAMES = (
    "kv-retrieval-75_keys.jsonl.gz",
    "kv-retrieval-140_keys.jsonl.gz",
    "kv-retrieval-300_keys.jsonl.gz",
)
REMOTE_KV_DIR = "kv_retrieval_data"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch official KV retrieval assets.")
    parser.add_argument(
        "--source-mode",
        choices=("remote", "local"),
        default="remote",
        help="Fetch mode: download from official repository or copy from local directory.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Directory with source assets when --source-mode=local.",
    )
    parser.add_argument(
        "--raw-base-url",
        type=str,
        default=None,
        help="Base URL for remote mode. Defaults to config LITM_OFFICIAL_REPO_RAW_BASE_URL.",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=None,
        help="Destination directory for raw official assets (default: data/raw/litm/official).",
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        default=list(DEFAULT_ASSET_FILENAMES),
        help="Asset filenames to acquire.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing destination files.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="HTTP timeout in seconds for remote downloads.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Python logging level.",
    )
    return parser.parse_args()


def timestamp_slug() -> str:
    """Build filesystem-friendly UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_remote_url(base_url: str, filename: str) -> str:
    """Build raw GitHub URL for a KV asset."""
    return f"{base_url.rstrip('/')}/{REMOTE_KV_DIR}/{filename}"


def download_file(url: str, destination: Path, timeout_seconds: int) -> None:
    """Download file to destination path."""
    request = urllib.request.Request(url, headers={"User-Agent": "litm-repro-stage1/0.1"})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} while downloading {url}.")
        with destination.open("wb") as output_handle:
            shutil.copyfileobj(response, output_handle)


def validate_asset_file(path: Path) -> dict[str, Any]:
    """Validate that asset file is readable JSONL and matches KV schema shape."""
    first_record = None
    example_count = 0
    for payload in iter_jsonl(path, strict=True):
        if first_record is None:
            first_record = payload
        example_count += 1

    if first_record is None:
        raise ValueError(f"Asset file is empty: {path}")

    required_keys = {"ordered_kv_records", "key", "value"}
    missing = required_keys - set(first_record.keys())
    if missing:
        raise ValueError(f"Asset file {path} is missing required keys: {sorted(missing)}")

    return {
        "example_count": example_count,
        "first_record_keys": sorted(first_record.keys()),
    }


def acquire_one_asset(
    *,
    filename: str,
    source_mode: str,
    source_dir: Path | None,
    remote_base_url: str,
    destination_dir: Path,
    force: bool,
    timeout_seconds: int,
    logger_name: str,
) -> dict[str, Any]:
    """Acquire one file and return manifest metadata for it."""
    logger = get_logger(logger_name)
    destination = destination_dir / filename
    was_downloaded = False
    source_ref: str

    if source_mode == "local":
        if source_dir is None:
            raise ValueError("--source-dir is required when --source-mode=local.")
        source_path = source_dir / filename
        source_ref = str(source_path.resolve())
        if not source_path.exists():
            raise FileNotFoundError(f"Local source file does not exist: {source_path}")
        if destination.exists() and not force:
            logger.info("Using existing file without overwrite: %s", destination)
        else:
            shutil.copy2(source_path, destination)
            was_downloaded = True
            logger.info("Copied asset from local source: %s -> %s", source_path, destination)
    else:
        source_ref = build_remote_url(remote_base_url, filename)
        if destination.exists() and not force:
            logger.info("Using existing file without overwrite: %s", destination)
        else:
            logger.info("Downloading asset: %s", source_ref)
            download_file(source_ref, destination, timeout_seconds=timeout_seconds)
            was_downloaded = True

    if not destination.exists():
        raise FileNotFoundError(f"Asset destination file does not exist after acquisition: {destination}")

    validation = validate_asset_file(destination)
    file_hash = sha256_file(destination)
    stat = destination.stat()
    logger.info(
        "Validated %s | examples=%s | size_bytes=%s",
        destination.name,
        validation["example_count"],
        stat.st_size,
    )

    return {
        "filename": filename,
        "source": source_ref,
        "destination_path": str(destination.resolve()),
        "size_bytes": stat.st_size,
        "sha256": file_hash,
        "example_count": validation["example_count"],
        "first_record_keys": validation["first_record_keys"],
        "status": "downloaded_or_copied" if was_downloaded else "existing",
    }


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    logger = get_logger("fetch_assets")
    settings = get_settings()

    data_paths = build_data_paths(settings.data_root)
    ensure_data_dirs(settings.data_root)
    destination_dir = (args.dest_dir or (data_paths["raw_litm"] / "official")).resolve()
    destination_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = data_paths["manifests"]
    manifests_dir.mkdir(parents=True, exist_ok=True)

    source_mode = args.source_mode
    remote_base_url = args.raw_base_url or str(settings.litm_official_repo_raw_base_url)

    logger.info(
        "Starting asset acquisition | mode=%s | dest=%s | assets=%s",
        source_mode,
        destination_dir,
        ",".join(args.assets),
    )

    file_entries: list[dict[str, Any]] = []
    for filename in args.assets:
        try:
            entry = acquire_one_asset(
                filename=filename,
                source_mode=source_mode,
                source_dir=args.source_dir,
                remote_base_url=remote_base_url,
                destination_dir=destination_dir,
                force=args.force,
                timeout_seconds=args.timeout_seconds,
                logger_name="fetch_assets",
            )
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            logger.exception("Failed to download %s: %s", filename, exc)
            return 1
        except ValueError as exc:
            logger.exception("Validation failed for %s: %s", filename, exc)
            return 2
        except Exception:
            logger.exception("Failed to acquire %s", filename)
            return 1
        file_entries.append(entry)

    manifest = {
        "manifest_version": "1.0",
        "schema_version": "assets_manifest_v1",
        "stage": "stage_1_fetch_assets",
        "created_at_utc": utc_now_iso(),
        "source_mode": source_mode,
        "source_dir": str(args.source_dir.resolve()) if args.source_dir else None,
        "raw_base_url": remote_base_url if source_mode == "remote" else None,
        "destination_dir": str(destination_dir),
        "files": file_entries,
    }

    slug = timestamp_slug()
    manifest_path = manifests_dir / f"assets_{slug}.json"
    latest_manifest_path = manifests_dir / "assets_latest.json"
    write_json(manifest_path, manifest)
    write_json(latest_manifest_path, manifest)
    logger.info("Wrote manifest: %s", manifest_path)
    logger.info("Updated latest manifest: %s", latest_manifest_path)
    logger.info("Stage 1 asset acquisition completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 0 bootstrap utilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from litm_repro.config import get_settings
from litm_repro.paths import ensure_data_dirs, ensure_output_dirs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bootstrap environment for LITM reproduction.")
    parser.add_argument(
        "--require-api-key",
        action="store_true",
        help="Fail if OPENROUTER_API_KEY is not configured.",
    )
    return parser


def bootstrap(require_api_key: bool = False) -> int:
    settings = get_settings()
    created_data = ensure_data_dirs(Path(settings.data_root))
    created = ensure_output_dirs(Path(settings.output_root))
    has_api_key = bool(settings.openrouter_api_key)
    if require_api_key and not has_api_key:
        print(
            "ERROR: OPENROUTER_API_KEY is missing. Configure it in .env or environment.",
            file=sys.stderr,
        )
        return 1

    payload = {
        "litm_env": settings.litm_env,
        "data_root": str(created_data["root"]),
        "openrouter_base_url": str(settings.openrouter_base_url),
        "openrouter_api_key_configured": has_api_key,
        "output_root": str(created["root"]),
        "output_dirs": {name: str(path) for name, path in created.items() if name != "root"},
    }
    print(json.dumps(payload, indent=2))
    return 0


def main() -> int:
    args = build_arg_parser().parse_args()
    return bootstrap(require_api_key=args.require_api_key)


if __name__ == "__main__":
    raise SystemExit(main())

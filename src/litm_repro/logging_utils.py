"""Logging helpers for scripts and pipeline modules."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

_CONSOLE: Console | None = None


def get_console() -> Console:
    """Return shared Rich console writing to stderr."""
    global _CONSOLE
    if _CONSOLE is None:
        _CONSOLE = Console(stderr=True, soft_wrap=True)
    return _CONSOLE


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger once with Rich console formatting."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    if root.handlers and all(
        isinstance(handler, RichHandler) and getattr(handler, "_litm_rich_handler", False)
        for handler in root.handlers
    ):
        for handler in root.handlers:
            handler.setLevel(level.upper())
        return

    root.handlers.clear()
    handler = RichHandler(
        console=get_console(),
        show_time=True,
        show_level=True,
        show_path=False,
        markup=False,
        rich_tracebacks=True,
    )
    handler.setLevel(level.upper())
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler._litm_rich_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    return


def build_progress() -> Progress:
    """Build a shared Rich progress-bar layout for CLI scripts."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TextColumn("{task.fields[status]}", justify="left"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=get_console(),
        transient=False,
    )


@contextmanager
def console_status(message: str) -> Iterator[None]:
    """Render a Rich status spinner for short CLI phases."""
    with get_console().status(message):
        yield


def format_log_fields(**fields: object) -> str:
    """Format structured key-value fields for human-readable log messages."""
    parts = [f"{key}={value}" for key, value in fields.items() if value is not None]
    return " | ".join(parts)


def log_event(logger: logging.Logger, message: str, **fields: object) -> None:
    """Emit a consistently formatted structured log event."""
    details = format_log_fields(**fields)
    if details:
        logger.info("%s | %s", message, details)
        return
    logger.info("%s", message)


def get_logger(name: str) -> logging.Logger:
    """Return logger by name."""
    return logging.getLogger(name)

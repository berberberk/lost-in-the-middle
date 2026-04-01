"""Tests for console logging helpers."""

from __future__ import annotations

import logging

from litm_repro.logging_utils import configure_logging


def test_configure_logging_installs_rich_handler() -> None:
    root = logging.getLogger()
    previous_handlers = list(root.handlers)
    previous_level = root.level
    try:
        root.handlers.clear()
        configure_logging("DEBUG")
        assert root.handlers
        assert root.handlers[0].__class__.__name__ == "RichHandler"
        assert root.level == logging.DEBUG
    finally:
        root.handlers.clear()
        for handler in previous_handlers:
            root.addHandler(handler)
        root.setLevel(previous_level)

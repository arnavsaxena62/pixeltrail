"""Shared logging configuration with Rich formatting."""

from __future__ import annotations

import logging
import sys
from datetime import datetime

from rich.console import Console


_console = Console(
    stderr=True,
    legacy_windows=False,
    width=120,
)


class _RichLogHandler(logging.Handler):
    """Custom handler producing colored: [LEVEL] - module - HH:MM:SS : message"""

    def __init__(self, console: Console | None = None):
        super().__init__()
        self.console = console or _console

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            level = record.levelname
            name = record.name
            time_str = datetime.now().strftime("%H:%M:%S")
            payload = f"[{level}] - {name} - {time_str} : {record.getMessage()}"

            style = {
                "DEBUG": "dim white",
                "INFO": "bold green",
                "WARNING": "bold yellow",
                "ERROR": "bold red",
                "CRITICAL": "bold red on white",
            }.get(level, "white")

            self.console.print(payload, style=style, overflow="ignore")
        except Exception:
            self.handleError(record)


def get_logger(name: str) -> logging.Logger:
    """Return a logger named ``name`` (typically ``__name__``)."""
    return logging.getLogger(name)


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure console logging with Rich-level colors.

    Output format: [LEVEL] - module - HH:MM:SS : message

    Args:
        level: Threshold logging level (default: logging.INFO).

    Returns:
        None
    """
    root = logging.getLogger()
    root.setLevel(level)

    if any(isinstance(h, _RichLogHandler) for h in root.handlers):
        return

    handler = _RichLogHandler()
    root.addHandler(handler)

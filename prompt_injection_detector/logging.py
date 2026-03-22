"""
Logging configuration for the prompt injection detector.

Provides two formatters out of the box:
    - Human-readable (for development / console output)
    - JSON (for production / log aggregation / SIEM ingestion)

And a convenience function to wire them up:

    from prompt_injection_detector.logging import setup_logging
    setup_logging()              # human-readable to stderr, INFO level
    setup_logging(json=True)     # JSON to stderr
    setup_logging(log_file="./logs/detector.log")           # also write to file
    setup_logging(log_file="./logs/detector.jsonl", json=True)  # JSON log file

Library consumers who already have their own logging config can ignore
this entirely — the detector uses standard `logging.getLogger(__name__)`
throughout, so it respects whatever handlers the caller has configured.

This module ONLY configures the "prompt_injection_detector" logger
namespace. It does not touch the root logger or any other library's
logging.
"""

from __future__ import annotations

import json as json_lib
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# The top-level logger for the entire package
LOGGER_NAME = "prompt_injection_detector"


class HumanFormatter(logging.Formatter):
    """
    Readable log format for development and console output.

    Output looks like:
        2026-03-22 14:30:05 [INFO ] pipeline  — Scan complete: BLOCKED (0.2ms)
        2026-03-22 14:30:05 [WARN ] classifier — Model not available, skipping
    """

    LEVEL_TAGS = {
        "DEBUG": "[DEBUG]",
        "INFO": "[INFO ]",
        "WARNING": "[WARN ]",
        "ERROR": "[ERROR]",
        "CRITICAL": "[CRIT ]",
    }

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        level = self.LEVEL_TAGS.get(record.levelname, f"[{record.levelname:5s}]")

        # Extract the short module name from the full logger name
        # "prompt_injection_detector.layers.heuristic" -> "heuristic"
        module = record.name.rsplit(".", 1)[-1]

        msg = record.getMessage()

        base = f"{ts} {level} {module:12s} — {msg}"

        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            base = f"{base}\n{record.exc_text}"

        return base


class JSONFormatter(logging.Formatter):
    """
    Structured JSON log format for production use.

    Each line is a valid JSON object, suitable for:
        - Log aggregation (ELK, Datadog, Splunk)
        - Automated analysis
        - Audit trails
        - SIEM ingestion

    Output:
        {"timestamp":"2026-03-22T14:30:05.123Z","level":"INFO","module":"pipeline","message":"Scan complete","verdict":"blocked",...}
    """

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "module": record.name.rsplit(".", 1)[-1],
            "message": record.getMessage(),
        }

        # Merge any extra fields that were passed via the `extra` kwarg
        # This is how the pipeline attaches structured scan data to log records
        if hasattr(record, "scan_data"):
            entry.update(record.scan_data)

        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)

        return json_lib.dumps(entry, default=str, ensure_ascii=False)


class ScanLogAdapter(logging.LoggerAdapter):
    """
    Logger adapter that attaches scan result data to log records.

    Used internally by the pipeline to emit structured log events
    with verdict, severity, timing, and layer details included
    as fields (not just baked into the message string).

    Usage:
        adapter = ScanLogAdapter(logger)
        adapter.scan_event("Scan complete", scan_result)
    """

    def process(self, msg, kwargs):
        # Merge any extra dict from the caller with our adapter's extra
        extra = kwargs.get("extra", {})
        extra.update(self.extra or {})
        kwargs["extra"] = extra
        return msg, kwargs

    def scan_event(self, msg: str, scan_data: dict):
        """Log a scan event with structured data attached."""
        self.info(msg, extra={"scan_data": scan_data})

    def layer_event(self, msg: str, layer_data: dict):
        """Log a layer-level event with structured data attached."""
        self.debug(msg, extra={"scan_data": layer_data})


def setup_logging(
    level: int = logging.INFO,
    json: bool = False,
    log_file: Optional[str] = None,
    log_file_level: Optional[int] = None,
) -> logging.Logger:
    """
    Configure logging for the prompt injection detector.

    This only touches the 'prompt_injection_detector' logger namespace.
    It will NOT interfere with your application's logging or the root logger.

    Args:
        level: Console log level (default: INFO).
        json: Use JSON formatter instead of human-readable (default: False).
        log_file: Optional path to a log file. Creates parent directories
            if they don't exist.
        log_file_level: Log level for the file handler. Defaults to the
            same as `level`. Set to DEBUG to capture everything to file
            while only showing INFO+ on console.

    Returns:
        The configured logger instance.

    Examples:
        # Development: human-readable to console
        setup_logging()

        # Development: verbose
        setup_logging(level=logging.DEBUG)

        # Production: JSON to console + JSON log file
        setup_logging(json=True, log_file="./logs/detector.jsonl")

        # Hybrid: human console, detailed JSON file
        setup_logging(
            level=logging.INFO,
            log_file="./logs/detector.jsonl",
            log_file_level=logging.DEBUG,
        )
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # Clear any existing handlers (allows re-calling setup_logging)
    logger.handlers.clear()

    # Don't propagate to root logger — we handle our own output
    logger.propagate = False

    # --- Console handler ---
    formatter = JSONFormatter() if json else HumanFormatter()
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # --- File handler (optional) ---
    if log_file:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(str(file_path), encoding="utf-8")
        file_handler.setLevel(log_file_level or level)

        # File always uses JSON formatter for machine parseability
        file_handler.setFormatter(JSONFormatter())
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a child logger under the detector namespace.

    Internal use — each module calls this instead of logging.getLogger(__name__)
    to ensure all logs are under the 'prompt_injection_detector' namespace.

    Args:
        name: The module name (typically __name__).

    Returns:
        A logger instance.
    """
    # If the name already starts with our namespace, use it directly
    if name.startswith(LOGGER_NAME):
        return logging.getLogger(name)
    # Otherwise, make it a child of our namespace
    short_name = name.rsplit(".", 1)[-1]
    return logging.getLogger(f"{LOGGER_NAME}.{short_name}")

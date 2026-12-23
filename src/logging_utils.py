"""Shared logging setup so every pipeline stage logs consistently."""
from __future__ import annotations

import logging
import os
from pathlib import Path

DEFAULT_LOG_DIR = "logs"


def get_logger(name: str, log_dir: str | Path | None = None) -> logging.Logger:
    """Return a logger that writes to console and to <log_dir>/<name>.log.

    Safe to call repeatedly with the same name — handlers are only attached once.

    When `log_dir` is not given it is resolved (at call time, not import time)
    from the PIPELINE_LOG_DIR environment variable, falling back to "logs".
    The test suite sets PIPELINE_LOG_DIR to a temporary directory before any
    module is imported, so test runs never write into the real audit-trail
    directory that production runs use.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)

    if log_dir is None:
        log_dir = os.environ.get("PIPELINE_LOG_DIR", DEFAULT_LOG_DIR)
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger

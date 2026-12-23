"""Repo-root pytest configuration.

Every ingestion module calls `get_logger(__name__)` at module level, i.e. as an
import side effect. Without this hook, importing them from a test would create
real files under the project's `logs/` directory and interleave pytest's
synthetic failures (e.g. the deliberate RuntimeErrors used to exercise retry
logic) with the audit trail of real pipeline runs.

`pytest_configure` fires before test modules — and therefore before the `src`
modules they import — are loaded, so redirecting PIPELINE_LOG_DIR here reliably
covers every module-level `get_logger()` call. This file lives at the repo root
rather than in tests/ so it is loaded before any collection begins.
"""
from __future__ import annotations

import os
import shutil
import tempfile

_LOG_DIR_ENV = "PIPELINE_LOG_DIR"
_tmp_log_dir: str | None = None

# Stage 2 (regime detection) requires hmmlearn, which is only installed in the
# .venv312 environment. Without this guard, running plain `pytest` from an
# environment lacking hmmlearn aborts collection with "Interrupted: N errors
# during collection", which takes Stage 1's ingestion tests down with it.
collect_ignore_glob: list[str] = []
try:
    import hmmlearn  # noqa: F401
except ImportError:
    collect_ignore_glob.append("tests/regime/*")


def pytest_configure(config):
    global _tmp_log_dir
    _tmp_log_dir = tempfile.mkdtemp(prefix="pytest-pipeline-logs-")
    os.environ[_LOG_DIR_ENV] = _tmp_log_dir


def pytest_unconfigure(config):
    global _tmp_log_dir
    os.environ.pop(_LOG_DIR_ENV, None)
    if _tmp_log_dir is not None:
        # Log file handles may still be open on Windows; best effort only.
        shutil.rmtree(_tmp_log_dir, ignore_errors=True)
        _tmp_log_dir = None

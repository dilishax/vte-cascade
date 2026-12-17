"""Structured terminal logging for the ``vte`` CLI (stderr-only, zero extra dependencies)."""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from typing import Iterator

FORMAT = "[%(asctime)s] [%(levelname)s] %(name)s | %(message)s"
DATEFMT = "%H:%M:%S"


def configure_logging(*, verbose: bool = False, quiet: bool = False) -> None:
    """Configure the ``vte`` logger hierarchy on ``stderr`` without touching ``stdout``."""
    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    logger = logging.getLogger("vte")
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(FORMAT, datefmt=DATEFMT))
    logger.addHandler(handler)


def get_logger(stage: str) -> logging.Logger:
    """Return a stage-scoped logger named ``vte.<stage>``."""
    clean = stage.strip(".") or "cli"
    return logging.getLogger(f"vte.{clean}")


@contextmanager
def stage_timer(stage: str, summary: str = "", **fields: object) -> Iterator[logging.Logger]:
    """Log stage start, key inputs/outputs, and wall-clock elapsed time on ``stderr``."""
    log = get_logger(stage)
    details = ", ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
    prefix = f"{summary} ({details})" if summary and details else (summary or details or stage)
    log.info("START %s", prefix)
    t0 = time.perf_counter()
    try:
        yield log
    except SystemExit as exc:
        elapsed = time.perf_counter() - t0
        if exc.code in (0, None):
            log.info("DONE %s in %.2fs", stage, elapsed)
        else:
            log.error("FAILED %s after %.2fs (exit=%s)", stage, elapsed, exc.code)
        raise
    except BaseException as exc:
        elapsed = time.perf_counter() - t0
        log.error("FAILED %s after %.2fs (%s: %s)", stage, elapsed, type(exc).__name__, exc)
        raise
    else:
        elapsed = time.perf_counter() - t0
        log.info("DONE %s in %.2fs", stage, elapsed)

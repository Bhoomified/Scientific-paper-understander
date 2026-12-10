"""Consistent logging across scripts and the API."""

from __future__ import annotations

import logging as _logging
import os
import sys

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> _logging.Logger:
    """Return a module logger that writes to stderr once, at PAPERTRACE_LOG_LEVEL."""
    logger = _logging.getLogger(name)
    if not logger.handlers:
        handler = _logging.StreamHandler(sys.stderr)
        handler.setFormatter(_logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(os.environ.get("PAPERTRACE_LOG_LEVEL", "INFO").upper())
    return logger

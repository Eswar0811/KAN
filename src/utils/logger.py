"""Run logging (console + optional file), for scripts that want structured,
timestamped progress output instead of bare `print()` (which is what
`src/training/trainer.py` uses today -- this stub was previously empty and
unused by anything in the repo).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(name: str, log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Console logger (stdout) with an optional mirrored log file. Safe to
    call more than once for the same `name` -- clears any handlers a prior
    call attached, so repeated calls (e.g. re-running a script in the same
    process) don't duplicate log lines.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger

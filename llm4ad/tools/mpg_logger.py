"""
mpg_logger.py
=============
Centralised, structured logging for the MPaGE framework.

Four named loggers are created, each writing to its own dedicated file AND
to a combined ``mpg_all.log``.  Every log entry includes the thread name
and thread ID so that concurrent evaluation is easy to trace.

Logger hierarchy
----------------
MPaGE.Evolution  →  evolution.log   (evolutionary loop, operators, population)
MPaGE.LLM        →  llm_io.log      (LLM prompts, responses, extracted code)
MPaGE.Evaluator  →  evaluator.log   (per-heuristic eval: instances, HV)
MPaGE.SEMO       →  semo.log        (per-instance SEMO: archive, iteration checkpoints)

All four also write to mpg_all.log for a single combined view.
Console output shows INFO+ from all four loggers.

Usage
-----
    from llm4ad.tools.mpg_logger import setup_logging, get_logger

    setup_logging(log_dir="logs_motsp_tw")

    evo_log  = get_logger("MPaGE.Evolution")
    llm_log  = get_logger("MPaGE.LLM")
    eval_log = get_logger("MPaGE.Evaluator")
    semo_log = get_logger("MPaGE.SEMO")

    evo_log.info("[GEN=1] [OP=E1] Starting crossover ...")
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

# --------------------------------------------------------------------------- #
# Constants                                                                     #
# --------------------------------------------------------------------------- #

# Format includes: timestamp, logger name, thread name, thread id, level, message
_LOG_FMT = (
    "%(asctime)s.%(msecs)03d "
    "[%(name)-18s] "
    "[Thread %(threadName)s/%(thread)d] "
    "[%(levelname)-8s] "
    "%(message)s"
)
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_LOGGER_NAMES = [
    "MPaGE.Evolution",
    "MPaGE.LLM",
    "MPaGE.Evaluator",
    "MPaGE.SEMO",
]

_DEDICATED_FILES: dict[str, str] = {
    "MPaGE.Evolution": "evolution.log",
    "MPaGE.LLM":       "llm_io.log",
    "MPaGE.Evaluator": "evaluator.log",
    "MPaGE.SEMO":      "semo.log",
}

_COMBINED_FILE = "mpg_all.log"

_initialized: bool = False
_log_dir: Optional[str] = None


# --------------------------------------------------------------------------- #
# Public API                                                                    #
# --------------------------------------------------------------------------- #

def setup_logging(
    log_dir: str,
    file_level: int = logging.DEBUG,
    console_level: int = logging.INFO,
) -> None:
    """Initialise all MPaGE loggers.

    Call this **once** at the start of a run (e.g., in ``main()``).
    Subsequent calls are no-ops to avoid duplicate handlers.

    Parameters
    ----------
    log_dir:
        Directory where log files will be written.  Created if absent.
    file_level:
        Minimum level written to log files (default DEBUG — everything).
    console_level:
        Minimum level printed to stdout (default INFO).
    """
    global _initialized, _log_dir
    if _initialized:
        return

    _log_dir = log_dir
    os.makedirs(log_dir, exist_ok=True)

    formatter = logging.Formatter(_LOG_FMT, datefmt=_DATE_FMT)

    # ── Combined handler (all loggers share this FileHandler) ──────────────
    combined_path   = os.path.join(log_dir, _COMBINED_FILE)
    combined_handler = logging.FileHandler(combined_path, mode="a", encoding="utf-8")
    combined_handler.setLevel(file_level)
    combined_handler.setFormatter(formatter)

    # ── Console handler ─────────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)

    # ── Per-logger setup ───────────────────────────────────────────────────
    for name in _LOGGER_NAMES:
        logger = logging.getLogger(name)
        logger.setLevel(file_level)          # capture everything at logger level
        logger.propagate = False             # do not bubble up to root logger

        # Avoid adding duplicate handlers if the process is forked
        if logger.handlers:
            continue

        # Dedicated file
        ded_path    = os.path.join(log_dir, _DEDICATED_FILES[name])
        ded_handler = logging.FileHandler(ded_path, mode="a", encoding="utf-8")
        ded_handler.setLevel(file_level)
        ded_handler.setFormatter(formatter)

        logger.addHandler(ded_handler)
        logger.addHandler(combined_handler)
        logger.addHandler(console_handler)

    _initialized = True
    logging.getLogger("MPaGE.Evolution").info(
        "MPaGE logging initialised. "
        f"log_dir={log_dir!r}  "
        f"file_level={logging.getLevelName(file_level)}  "
        f"console_level={logging.getLevelName(console_level)}"
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named MPaGE logger.

    If ``setup_logging`` has not been called yet, the logger is returned as-is
    (Python's logging module provides a default no-op configuration).

    Parameters
    ----------
    name:
        One of ``"MPaGE.Evolution"``, ``"MPaGE.LLM"``,
        ``"MPaGE.Evaluator"``, ``"MPaGE.SEMO"``.
    """
    return logging.getLogger(name)


def is_initialized() -> bool:
    """Return True if ``setup_logging`` has been called."""
    return _initialized

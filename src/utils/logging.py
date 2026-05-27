from __future__ import annotations

import logging
import sys
from functools import lru_cache


@lru_cache(maxsize=None)
def get_logger(name: str = "vecm_arb", level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted application logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)

    return logger


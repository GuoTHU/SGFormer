"""Log to the console and optionally a file without duplicating handlers on repeated calls."""

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(name: str = "vesselseg", log_dir: str | Path | None = None) -> logging.Logger:
    """Get a named logger and attach console and optional file handlers on first use.

    Args:
        name: Logger name and log filename prefix.
        log_dir: If set, also write to <log_dir>/<name>.log.
    """
    logger = logging.getLogger(name)
    # Keep logs in separate directories for multiple runs in the same process.
    destination = Path(log_dir).resolve() if log_dir is not None else None
    if logger.handlers and getattr(logger, "_experiment_dir", None) == destination:
        return logger
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger._experiment_dir = destination
    logger.propagate = False

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT)

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

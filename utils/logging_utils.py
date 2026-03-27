"""
GEOSTOCKS — Logging Utilities
Configures loguru for consistent structured logging across all modules.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logging(log_dir: Path | None = None, level: str = "INFO") -> None:
    """
    Configure loguru logger for the project.

    Args:
        log_dir: Directory to write log files. If None, logs to stderr only.
        level: Minimum log level (DEBUG, INFO, WARNING, ERROR).
    """
    logger.remove()  # Remove default handler

    # Console handler — clean format
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
        level=level,
        colorize=True,
    )

    # File handler — full details
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_dir / "geostocks_{time:YYYY-MM-DD}.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} — {message}",
            level="DEBUG",
            rotation="1 day",
            retention="30 days",
            compression="zip",
        )

    logger.info("Logging configured. Level: {}", level)

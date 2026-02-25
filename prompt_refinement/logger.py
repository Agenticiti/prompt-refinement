"""
Structured logging for the prompt refinement package.

Copied from `dia/prompt_handler/refinement/logger.py` with minimal changes so
that the package is self-contained.
"""

import logging
import sys
from typing import Optional


class RefinementFormatter(logging.Formatter):
    """Custom formatter with simple colored output."""

    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
        "RESET": "\033[0m",
    }

    def format(self, record: logging.LogRecord) -> str:  # type: ignore[override]
        color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
        reset = self.COLORS["RESET"]
        formatted = f"{color}[{record.levelname}]{reset} {record.name}: {record.getMessage()}"
        if record.exc_info:
            formatted += f"\n{self.formatException(record.exc_info)}"
        return formatted


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Get or create a logger with the refinement formatter attached."""

    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level or logging.DEBUG)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level or logging.DEBUG)
        handler.setFormatter(RefinementFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def log_conversation_turn(
    logger: logging.Logger,
    turn: int,
    role: str,
    content: str,
    truncate_at: int = 200,
) -> None:
    """Log a single conversation turn."""

    preview = content[:truncate_at] + "..." if len(content) > truncate_at else content
    logger.info(f"Turn {turn} [{role.upper()}]: {preview}")


def log_agent_action(
    logger: logging.Logger,
    agent_name: str,
    action: str,
    details: Optional[str] = None,
) -> None:
    """Log a higher-level agent action."""

    msg = f"[{agent_name}] {action}"
    if details:
        msg += f" - {details}"
    logger.info(msg)


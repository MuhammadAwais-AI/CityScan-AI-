"""Logging configuration with automatic RTSP credential redaction."""

from __future__ import annotations

import logging
import sys

from app.security import redact_credentials


class CredentialMaskingFilter(logging.Filter):
    """Logging filter that strips passwords from RTSP/HTTP URLs before output."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_credentials(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_credentials(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    key: redact_credentials(val) if isinstance(val, str) else val
                    for key, val in record.args.items()
                }
        return True


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logging with credential masking."""
    root_logger = logging.getLogger("cityscan")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%SZ",
            )
        )
        handler.addFilter(CredentialMaskingFilter())
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            if not any(isinstance(f, CredentialMaskingFilter) for f in handler.filters):
                handler.addFilter(CredentialMaskingFilter())

    return root_logger

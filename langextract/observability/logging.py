# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Structured logging for LangExtract observability."""

from __future__ import annotations

import logging
import sys
from typing import Any, Literal

import structlog

from langextract.observability import config as obs_config


def configure_logging(
    level: str = "INFO",
    log_format: Literal["json", "console"] = "json",
    log_file: str | None = None,
) -> None:
  """Configure structured logging for LangExtract.

  Sets up structlog with appropriate processors for the chosen output format.

  Args:
    level: The logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    log_format: Output format - 'json' for structured logs, 'console' for
        human-readable output.
    log_file: Optional file path to write logs to in addition to stdout.
  """
  # Configure standard library logging
  logging.basicConfig(
      format="%(message)s",
      stream=sys.stdout,
      level=getattr(logging, level.upper(), logging.INFO),
  )

  # Common processors for all formats
  shared_processors = [
      structlog.contextvars.merge_contextvars,
      structlog.stdlib.add_log_level,
      structlog.stdlib.add_logger_name,
      structlog.stdlib.PositionalArgumentsFormatter(),
      structlog.processors.TimeStamper(fmt="iso"),
      structlog.processors.StackInfoRenderer(),
      structlog.processors.format_exc_info,
      structlog.processors.UnicodeDecoder(),
  ]

  # Format-specific processors
  if log_format == "console":
    renderer = structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
  else:
    renderer = structlog.processors.JSONRenderer()

  structlog.configure(
      processors=shared_processors + [renderer],
      wrapper_class=structlog.stdlib.BoundLogger,
      context_class=dict,
      logger_factory=structlog.stdlib.LoggerFactory(),
      cache_logger_on_first_use=True,
  )

  # Set up file handler if specified
  if log_file:
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
    logging.getLogger().addHandler(file_handler)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
  """Get a structured logger.

  Args:
    name: The logger name, typically __name__ of the calling module.

  Returns:
    A structured logger instance.
  """
  return structlog.get_logger(name)


def configure_from_config(config: obs_config.ObservabilityConfig) -> None:
  """Configure logging from an ObservabilityConfig instance.

  Args:
    config: The observability configuration to apply.
  """
  configure_logging(
      level=config.log_level,
      log_format=config.log_format,
      log_file=config.log_file,
  )


def bind_context(**kwargs: Any) -> None:
  """Bind context variables to all subsequent log messages.

  This adds context that will be included in all log messages from
  this point forward within the same context (thread/async task).

  Args:
    **kwargs: Key-value pairs to bind to the logging context.

  Example:
    >>> bind_context(request_id="abc123", user_id="user1")
    >>> logger.info("Processing request")  # includes request_id, user_id
  """
  structlog.contextvars.bind_contextvars(**kwargs)


def unbind_context(*keys: str) -> None:
  """Remove context variables from subsequent log messages.

  Args:
    *keys: Keys to remove from the logging context.
  """
  structlog.contextvars.unbind_contextvars(*keys)


def clear_context() -> None:
  """Clear all bound context variables."""
  structlog.contextvars.clear_contextvars()


class LogContext:
  """Context manager for scoped logging context.

  Binds context variables for the duration of the context and
  automatically clears them on exit.

  Example:
    >>> with LogContext(document_id="doc123"):
    ...     logger.info("Processing document")  # includes document_id
    >>> logger.info("Done")  # document_id is no longer bound
  """

  def __init__(self, **kwargs: Any):
    """Initialize with context variables to bind.

    Args:
      **kwargs: Key-value pairs to bind to the logging context.
    """
    self._context = kwargs
    self._token = None

  def __enter__(self) -> LogContext:
    """Bind context variables on entry."""
    self._token = structlog.contextvars.bind_contextvars(**self._context)
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    """Restore previous context on exit."""
    if self._token is not None:
      structlog.contextvars.reset_contextvars(self._token)

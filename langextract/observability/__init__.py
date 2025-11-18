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

"""Observability framework for LangExtract.

This module provides comprehensive observability features including:
- Structured logging with JSON/console output
- Prometheus metrics collection
- OpenTelemetry distributed tracing

Example:
  >>> from langextract.observability import (
  ...     ObservabilityConfig,
  ...     configure_observability,
  ...     get_logger,
  ... )
  >>> config = ObservabilityConfig(
  ...     log_format="json",
  ...     metrics_enabled=True,
  ...     tracing_enabled=True,
  ... )
  >>> configure_observability(config)
  >>> logger = get_logger(__name__)
  >>> logger.info("extraction_started", document_count=5)
"""

from langextract.observability.config import ObservabilityConfig
from langextract.observability.logging import (
    LogContext,
    bind_context,
    clear_context,
    configure_from_config as configure_logging_from_config,
    configure_logging,
    get_logger,
    unbind_context,
)
from langextract.observability.metrics import (
    MetricsContext,
    MetricsRecorder,
    active_extractions,
    api_calls_total,
    chunk_duration,
    chunks_processed_total,
    cost_per_extraction,
    extraction_duration,
    extraction_total,
    start_metrics_server,
    token_count,
)
from langextract.observability.tracing import (
    TracingSpan,
    add_span_attribute,
    add_span_event,
    create_span,
    get_tracer,
    set_span_error,
    set_span_ok,
    setup_tracing,
)


def configure_observability(config: ObservabilityConfig) -> None:
  """Configure all observability features from a config object.

  This is the main entry point for setting up observability. It configures
  logging, metrics, and tracing based on the provided configuration.

  Args:
    config: The observability configuration to apply.

  Example:
    >>> config = ObservabilityConfig(
    ...     log_level="DEBUG",
    ...     metrics_enabled=True,
    ...     tracing_enabled=True,
    ...     service_name="my-service",
    ... )
    >>> configure_observability(config)
  """
  # Configure logging
  configure_logging(
      level=config.log_level,
      log_format=config.log_format,
      log_file=config.log_file,
  )

  # Start metrics server if enabled
  if config.metrics_enabled:
    start_metrics_server(config.metrics_port, config.metrics_path)

  # Configure tracing if enabled
  if config.tracing_enabled:
    setup_tracing(
        service_name=config.service_name,
        otlp_endpoint=config.otlp_endpoint,
        sample_rate=config.sample_rate,
    )


__all__ = [
    # Configuration
    "ObservabilityConfig",
    "configure_observability",
    # Logging
    "configure_logging",
    "get_logger",
    "bind_context",
    "unbind_context",
    "clear_context",
    "LogContext",
    # Metrics
    "start_metrics_server",
    "MetricsRecorder",
    "MetricsContext",
    "extraction_total",
    "api_calls_total",
    "chunks_processed_total",
    "extraction_duration",
    "chunk_duration",
    "token_count",
    "cost_per_extraction",
    "active_extractions",
    # Tracing
    "setup_tracing",
    "get_tracer",
    "create_span",
    "add_span_attribute",
    "add_span_event",
    "set_span_error",
    "set_span_ok",
    "TracingSpan",
]

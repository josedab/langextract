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

"""OpenTelemetry distributed tracing for LangExtract observability."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Generator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBasedTraceIdRatio
from opentelemetry.trace import SpanKind, Status, StatusCode

# Module-level tracer - will be None until setup_tracing is called
_tracer: trace.Tracer | None = None


def setup_tracing(
    service_name: str = "langextract",
    otlp_endpoint: str = "localhost:4317",
    sample_rate: float = 1.0,
) -> None:
  """Configure OpenTelemetry tracing.

  Sets up the tracer provider with OTLP exporter for sending traces
  to a collector.

  Args:
    service_name: Name of the service for trace identification.
    otlp_endpoint: Endpoint of the OpenTelemetry collector.
    sample_rate: Fraction of traces to sample (0.0 to 1.0).
  """
  global _tracer

  # Import exporter here to avoid import errors when tracing is not used
  from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
      OTLPSpanExporter,
  )

  # Create resource with service name
  resource = Resource.create({"service.name": service_name})

  # Create sampler
  sampler = ParentBasedTraceIdRatio(sample_rate)

  # Create and configure provider
  provider = TracerProvider(resource=resource, sampler=sampler)

  # Export to OTLP collector
  exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
  processor = BatchSpanProcessor(exporter)
  provider.add_span_processor(processor)

  # Set as global provider
  trace.set_tracer_provider(provider)

  # Get tracer
  _tracer = trace.get_tracer("langextract", "1.1.0")


def get_tracer() -> trace.Tracer:
  """Get the configured tracer.

  If tracing has not been set up, returns a no-op tracer.

  Returns:
    The configured tracer or a no-op tracer.
  """
  if _tracer is not None:
    return _tracer
  return trace.get_tracer("langextract")


@contextmanager
def create_span(
    name: str,
    kind: SpanKind = SpanKind.INTERNAL,
    attributes: dict[str, Any] | None = None,
) -> Generator[trace.Span, None, None]:
  """Create a tracing span as a context manager.

  Args:
    name: Name of the span.
    kind: Kind of span (INTERNAL, CLIENT, SERVER, etc.).
    attributes: Optional attributes to set on the span.

  Yields:
    The created span.

  Example:
    >>> with create_span("process_document", attributes={"doc_id": "123"}):
    ...     process_document()
  """
  tracer = get_tracer()
  with tracer.start_as_current_span(name, kind=kind) as span:
    if attributes:
      for key, value in attributes.items():
        span.set_attribute(key, value)
    yield span


def add_span_attribute(key: str, value: Any) -> None:
  """Add an attribute to the current span.

  Args:
    key: The attribute key.
    value: The attribute value (must be OTEL-compatible type).
  """
  current_span = trace.get_current_span()
  if current_span:
    current_span.set_attribute(key, value)


def add_span_event(
    name: str, attributes: dict[str, Any] | None = None
) -> None:
  """Add an event to the current span.

  Args:
    name: Name of the event.
    attributes: Optional attributes for the event.
  """
  current_span = trace.get_current_span()
  if current_span:
    current_span.add_event(name, attributes=attributes or {})


def set_span_error(exception: Exception) -> None:
  """Mark the current span as an error.

  Args:
    exception: The exception that occurred.
  """
  current_span = trace.get_current_span()
  if current_span:
    current_span.set_status(Status(StatusCode.ERROR, str(exception)))
    current_span.record_exception(exception)


def set_span_ok() -> None:
  """Mark the current span as successful."""
  current_span = trace.get_current_span()
  if current_span:
    current_span.set_status(Status(StatusCode.OK))


class TracingSpan:
  """Wrapper class for creating and managing tracing spans.

  Provides a more object-oriented interface for tracing with automatic
  error handling and status management.

  Example:
    >>> with TracingSpan("extract", model_id="gemini") as span:
    ...     span.set_attribute("chunk_count", 10)
    ...     result = do_extraction()
    ...     span.add_event("extraction_complete", {"count": len(result)})
  """

  def __init__(
      self,
      name: str,
      kind: SpanKind = SpanKind.INTERNAL,
      **attributes: Any,
  ):
    """Initialize the tracing span.

    Args:
      name: Name of the span.
      kind: Kind of span.
      **attributes: Initial attributes to set on the span.
    """
    self._name = name
    self._kind = kind
    self._initial_attributes = attributes
    self._span: trace.Span | None = None

  def __enter__(self) -> TracingSpan:
    """Start the span."""
    tracer = get_tracer()
    self._span = tracer.start_span(self._name, kind=self._kind)
    self._span.__enter__()

    for key, value in self._initial_attributes.items():
      self._span.set_attribute(key, value)

    return self

  def __exit__(
      self, exc_type: Any, exc_val: Any, exc_tb: Any
  ) -> None:
    """End the span with appropriate status."""
    if self._span:
      if exc_type is not None:
        self._span.set_status(
            Status(StatusCode.ERROR, str(exc_val) if exc_val else "Error")
        )
        if exc_val:
          self._span.record_exception(exc_val)
      else:
        self._span.set_status(Status(StatusCode.OK))
      self._span.__exit__(exc_type, exc_val, exc_tb)

  def set_attribute(self, key: str, value: Any) -> None:
    """Set an attribute on the span.

    Args:
      key: The attribute key.
      value: The attribute value.
    """
    if self._span:
      self._span.set_attribute(key, value)

  def add_event(
      self, name: str, attributes: dict[str, Any] | None = None
  ) -> None:
    """Add an event to the span.

    Args:
      name: Name of the event.
      attributes: Optional attributes for the event.
    """
    if self._span:
      self._span.add_event(name, attributes=attributes or {})

  def set_error(self, exception: Exception) -> None:
    """Mark the span as an error.

    Args:
      exception: The exception that occurred.
    """
    if self._span:
      self._span.set_status(Status(StatusCode.ERROR, str(exception)))
      self._span.record_exception(exception)

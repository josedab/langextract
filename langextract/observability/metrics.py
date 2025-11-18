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

"""Prometheus metrics collection for LangExtract observability."""

from __future__ import annotations

import threading
from typing import Any

from prometheus_client import Counter, Gauge, Histogram, start_http_server


# Counters
extraction_total = Counter(
    "langextract_extractions_total",
    "Total number of extractions performed",
    ["model_id", "status"],
)

api_calls_total = Counter(
    "langextract_api_calls_total",
    "Total API calls to LLM providers",
    ["provider", "model_id"],
)

chunks_processed_total = Counter(
    "langextract_chunks_processed_total",
    "Total number of chunks processed",
    ["model_id"],
)

# Histograms
extraction_duration = Histogram(
    "langextract_extraction_duration_seconds",
    "Extraction duration in seconds",
    ["model_id"],
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300],
)

chunk_duration = Histogram(
    "langextract_chunk_duration_seconds",
    "Per-chunk inference duration",
    ["provider"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10],
)

token_count = Histogram(
    "langextract_tokens_total",
    "Tokens per extraction",
    ["model_id", "direction"],  # direction: input/output
    buckets=[100, 500, 1000, 2000, 5000, 10000, 20000, 50000],
)

cost_per_extraction = Histogram(
    "langextract_cost_usd",
    "Cost per extraction in USD",
    ["model_id"],
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10],
)

# Gauges
active_extractions = Gauge(
    "langextract_active_extractions",
    "Currently running extractions",
)

# Server state
_metrics_server_started = False
_metrics_server_lock = threading.Lock()


def start_metrics_server(port: int = 8000, path: str = "/metrics") -> bool:
  """Start the Prometheus metrics HTTP server.

  The server will expose metrics at the specified path on the given port.
  This function is idempotent - calling it multiple times will only start
  one server.

  Args:
    port: Port to expose metrics endpoint on.
    path: Path for the metrics endpoint (not used directly by prometheus_client
        which always uses /metrics, but kept for documentation).

  Returns:
    True if server was started, False if already running.
  """
  global _metrics_server_started

  with _metrics_server_lock:
    if _metrics_server_started:
      return False
    start_http_server(port)
    _metrics_server_started = True
    return True


class MetricsRecorder:
  """Helper class for recording metrics during extraction.

  Provides a convenient interface for recording various metrics
  throughout the extraction pipeline.
  """

  def __init__(self, model_id: str | None = None):
    """Initialize the metrics recorder.

    Args:
      model_id: The model ID to use as a label for metrics.
    """
    self._model_id = model_id or "unknown"

  def set_model_id(self, model_id: str) -> None:
    """Set the model ID for metrics recording.

    Args:
      model_id: The model ID to use as a label.
    """
    self._model_id = model_id

  def record_extraction_start(self) -> None:
    """Record that an extraction has started."""
    active_extractions.inc()

  def record_extraction_end(self) -> None:
    """Record that an extraction has ended."""
    active_extractions.dec()

  def record_extraction(
      self,
      status: str,
      duration: float,
      input_tokens: int = 0,
      output_tokens: int = 0,
      cost_usd: float = 0.0,
  ) -> None:
    """Record metrics for a completed extraction.

    Args:
      status: The extraction status (success, error, etc.).
      duration: Duration of the extraction in seconds.
      input_tokens: Number of input tokens used.
      output_tokens: Number of output tokens generated.
      cost_usd: Estimated cost in USD.
    """
    extraction_total.labels(model_id=self._model_id, status=status).inc()
    extraction_duration.labels(model_id=self._model_id).observe(duration)

    if input_tokens > 0:
      token_count.labels(
          model_id=self._model_id, direction="input"
      ).observe(input_tokens)

    if output_tokens > 0:
      token_count.labels(
          model_id=self._model_id, direction="output"
      ).observe(output_tokens)

    if cost_usd > 0:
      cost_per_extraction.labels(model_id=self._model_id).observe(cost_usd)

  def record_api_call(self, provider: str) -> None:
    """Record an API call to an LLM provider.

    Args:
      provider: The provider name (gemini, openai, etc.).
    """
    api_calls_total.labels(
        provider=provider, model_id=self._model_id
    ).inc()

  def record_chunk_processed(self, duration: float, provider: str) -> None:
    """Record metrics for a processed chunk.

    Args:
      duration: Duration to process the chunk in seconds.
      provider: The provider name.
    """
    chunks_processed_total.labels(model_id=self._model_id).inc()
    chunk_duration.labels(provider=provider).observe(duration)


class MetricsContext:
  """Context manager for tracking extraction metrics.

  Automatically records extraction start/end and duration.

  Example:
    >>> recorder = MetricsRecorder("gemini-2.5-flash")
    >>> with MetricsContext(recorder) as ctx:
    ...     result = perform_extraction()
    ...     ctx.record_tokens(1000, 500)
    ...     ctx.set_cost(0.005)
  """

  def __init__(self, recorder: MetricsRecorder):
    """Initialize the metrics context.

    Args:
      recorder: The metrics recorder to use.
    """
    self._recorder = recorder
    self._start_time: float | None = None
    self._input_tokens = 0
    self._output_tokens = 0
    self._cost_usd = 0.0
    self._status = "success"

  def __enter__(self) -> MetricsContext:
    """Start tracking metrics."""
    import time

    self._start_time = time.time()
    self._recorder.record_extraction_start()
    return self

  def __exit__(
      self, exc_type: Any, exc_val: Any, exc_tb: Any
  ) -> None:
    """Record final metrics on exit."""
    import time

    self._recorder.record_extraction_end()

    if exc_type is not None:
      self._status = "error"

    if self._start_time is not None:
      duration = time.time() - self._start_time
      self._recorder.record_extraction(
          status=self._status,
          duration=duration,
          input_tokens=self._input_tokens,
          output_tokens=self._output_tokens,
          cost_usd=self._cost_usd,
      )

  def record_tokens(self, input_tokens: int, output_tokens: int) -> None:
    """Record token counts for this extraction.

    Args:
      input_tokens: Number of input tokens.
      output_tokens: Number of output tokens.
    """
    self._input_tokens = input_tokens
    self._output_tokens = output_tokens

  def set_cost(self, cost_usd: float) -> None:
    """Set the estimated cost for this extraction.

    Args:
      cost_usd: Cost in USD.
    """
    self._cost_usd = cost_usd

  def set_status(self, status: str) -> None:
    """Set the status for this extraction.

    Args:
      status: The status string (success, error, partial, etc.).
    """
    self._status = status

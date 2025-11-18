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

"""Configuration for observability features."""

from __future__ import annotations

import dataclasses
import os
from typing import Literal


@dataclasses.dataclass
class ObservabilityConfig:
  """Configuration for observability features.

  Attributes:
    log_level: The logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    log_format: Output format - 'json' for structured logs, 'console' for
        human-readable output.
    log_file: Optional file path to write logs to.
    metrics_enabled: Whether to enable Prometheus metrics collection.
    metrics_port: Port to expose metrics endpoint.
    metrics_path: Path for the metrics endpoint.
    tracing_enabled: Whether to enable OpenTelemetry tracing.
    otlp_endpoint: OpenTelemetry collector endpoint.
    service_name: Service name for tracing spans.
    sample_rate: Trace sampling rate (0.0 to 1.0).
    track_costs: Whether to track API costs.
    cost_alert_threshold: Optional threshold in USD for cost alerts.
  """

  # Logging configuration
  log_level: str = "INFO"
  log_format: Literal["json", "console"] = "json"
  log_file: str | None = None

  # Metrics configuration
  metrics_enabled: bool = True
  metrics_port: int = 8000
  metrics_path: str = "/metrics"

  # Tracing configuration
  tracing_enabled: bool = False
  otlp_endpoint: str = "localhost:4317"
  service_name: str = "langextract"
  sample_rate: float = 1.0

  # Cost tracking
  track_costs: bool = True
  cost_alert_threshold: float | None = None  # USD

  @classmethod
  def from_env(cls) -> ObservabilityConfig:
    """Create configuration from environment variables.

    Environment variables:
      LANGEXTRACT_LOG_LEVEL: Logging level.
      LANGEXTRACT_LOG_FORMAT: Log format (json/console).
      LANGEXTRACT_LOG_FILE: Optional log file path.
      LANGEXTRACT_METRICS_ENABLED: Enable metrics (true/false).
      LANGEXTRACT_METRICS_PORT: Metrics server port.
      LANGEXTRACT_METRICS_PATH: Metrics endpoint path.
      LANGEXTRACT_TRACING_ENABLED: Enable tracing (true/false).
      LANGEXTRACT_OTLP_ENDPOINT: OTLP collector endpoint.
      LANGEXTRACT_SERVICE_NAME: Service name for tracing.
      LANGEXTRACT_SAMPLE_RATE: Trace sampling rate.
      LANGEXTRACT_TRACK_COSTS: Enable cost tracking (true/false).
      LANGEXTRACT_COST_ALERT_THRESHOLD: Cost alert threshold in USD.

    Returns:
      ObservabilityConfig instance populated from environment.
    """

    def _get_bool(key: str, default: bool) -> bool:
      val = os.environ.get(key, "").lower()
      if val in ("true", "1", "yes"):
        return True
      elif val in ("false", "0", "no"):
        return False
      return default

    def _get_float(key: str, default: float) -> float:
      val = os.environ.get(key)
      if val:
        try:
          return float(val)
        except ValueError:
          pass
      return default

    def _get_int(key: str, default: int) -> int:
      val = os.environ.get(key)
      if val:
        try:
          return int(val)
        except ValueError:
          pass
      return default

    cost_threshold_str = os.environ.get("LANGEXTRACT_COST_ALERT_THRESHOLD")
    cost_threshold = None
    if cost_threshold_str:
      try:
        cost_threshold = float(cost_threshold_str)
      except ValueError:
        pass

    log_format_val = os.environ.get("LANGEXTRACT_LOG_FORMAT", "json")
    if log_format_val not in ("json", "console"):
      log_format_val = "json"

    return cls(
        log_level=os.environ.get("LANGEXTRACT_LOG_LEVEL", "INFO"),
        log_format=log_format_val,  # type: ignore[arg-type]
        log_file=os.environ.get("LANGEXTRACT_LOG_FILE"),
        metrics_enabled=_get_bool("LANGEXTRACT_METRICS_ENABLED", True),
        metrics_port=_get_int("LANGEXTRACT_METRICS_PORT", 8000),
        metrics_path=os.environ.get("LANGEXTRACT_METRICS_PATH", "/metrics"),
        tracing_enabled=_get_bool("LANGEXTRACT_TRACING_ENABLED", False),
        otlp_endpoint=os.environ.get(
            "LANGEXTRACT_OTLP_ENDPOINT", "localhost:4317"
        ),
        service_name=os.environ.get("LANGEXTRACT_SERVICE_NAME", "langextract"),
        sample_rate=_get_float("LANGEXTRACT_SAMPLE_RATE", 1.0),
        track_costs=_get_bool("LANGEXTRACT_TRACK_COSTS", True),
        cost_alert_threshold=cost_threshold,
    )

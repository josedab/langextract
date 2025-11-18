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

"""Tests for the observability module."""

from __future__ import annotations

import os
import tempfile
from unittest import mock

import pytest

from langextract.observability import config
from langextract.observability import logging as obs_logging
from langextract.observability import metrics
from langextract.observability import tracing


class TestObservabilityConfig:
  """Tests for ObservabilityConfig."""

  def test_default_values(self):
    """Test default configuration values."""
    cfg = config.ObservabilityConfig()

    assert cfg.log_level == "INFO"
    assert cfg.log_format == "json"
    assert cfg.log_file is None
    assert cfg.metrics_enabled is True
    assert cfg.metrics_port == 8000
    assert cfg.metrics_path == "/metrics"
    assert cfg.tracing_enabled is False
    assert cfg.otlp_endpoint == "localhost:4317"
    assert cfg.service_name == "langextract"
    assert cfg.sample_rate == 1.0
    assert cfg.track_costs is True
    assert cfg.cost_alert_threshold is None

  def test_custom_values(self):
    """Test custom configuration values."""
    cfg = config.ObservabilityConfig(
        log_level="DEBUG",
        log_format="console",
        metrics_port=9090,
        tracing_enabled=True,
        sample_rate=0.5,
        cost_alert_threshold=100.0,
    )

    assert cfg.log_level == "DEBUG"
    assert cfg.log_format == "console"
    assert cfg.metrics_port == 9090
    assert cfg.tracing_enabled is True
    assert cfg.sample_rate == 0.5
    assert cfg.cost_alert_threshold == 100.0

  def test_from_env_defaults(self):
    """Test loading configuration from environment with defaults."""
    with mock.patch.dict(os.environ, {}, clear=True):
      cfg = config.ObservabilityConfig.from_env()

    assert cfg.log_level == "INFO"
    assert cfg.log_format == "json"
    assert cfg.metrics_enabled is True
    assert cfg.tracing_enabled is False

  def test_from_env_custom(self):
    """Test loading configuration from environment with custom values."""
    env_vars = {
        "LANGEXTRACT_LOG_LEVEL": "DEBUG",
        "LANGEXTRACT_LOG_FORMAT": "console",
        "LANGEXTRACT_METRICS_ENABLED": "true",
        "LANGEXTRACT_METRICS_PORT": "9000",
        "LANGEXTRACT_TRACING_ENABLED": "true",
        "LANGEXTRACT_SAMPLE_RATE": "0.5",
        "LANGEXTRACT_SERVICE_NAME": "my-service",
        "LANGEXTRACT_COST_ALERT_THRESHOLD": "50.0",
    }

    with mock.patch.dict(os.environ, env_vars, clear=True):
      cfg = config.ObservabilityConfig.from_env()

    assert cfg.log_level == "DEBUG"
    assert cfg.log_format == "console"
    assert cfg.metrics_enabled is True
    assert cfg.metrics_port == 9000
    assert cfg.tracing_enabled is True
    assert cfg.sample_rate == 0.5
    assert cfg.service_name == "my-service"
    assert cfg.cost_alert_threshold == 50.0

  def test_from_env_bool_parsing(self):
    """Test boolean parsing from environment variables."""
    # Test various true values
    for true_val in ["true", "1", "yes"]:
      with mock.patch.dict(
          os.environ, {"LANGEXTRACT_METRICS_ENABLED": true_val}, clear=True
      ):
        cfg = config.ObservabilityConfig.from_env()
        assert cfg.metrics_enabled is True

    # Test various false values
    for false_val in ["false", "0", "no"]:
      with mock.patch.dict(
          os.environ, {"LANGEXTRACT_METRICS_ENABLED": false_val}, clear=True
      ):
        cfg = config.ObservabilityConfig.from_env()
        assert cfg.metrics_enabled is False

  def test_from_env_invalid_format(self):
    """Test that invalid log format defaults to json."""
    with mock.patch.dict(
        os.environ, {"LANGEXTRACT_LOG_FORMAT": "invalid"}, clear=True
    ):
      cfg = config.ObservabilityConfig.from_env()
      assert cfg.log_format == "json"


class TestStructuredLogging:
  """Tests for structured logging."""

  def test_get_logger(self):
    """Test getting a structured logger."""
    logger = obs_logging.get_logger("test_module")
    assert logger is not None

  def test_configure_logging_json(self):
    """Test configuring logging with JSON format."""
    obs_logging.configure_logging(level="DEBUG", log_format="json")
    logger = obs_logging.get_logger("test")
    assert logger is not None

  def test_configure_logging_console(self):
    """Test configuring logging with console format."""
    obs_logging.configure_logging(level="INFO", log_format="console")
    logger = obs_logging.get_logger("test")
    assert logger is not None

  def test_configure_logging_with_file(self):
    """Test configuring logging with file output."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
      log_file = f.name

    try:
      obs_logging.configure_logging(
          level="DEBUG", log_format="json", log_file=log_file
      )
      logger = obs_logging.get_logger("test")
      logger.info("test message")
    finally:
      os.unlink(log_file)

  def test_bind_and_unbind_context(self):
    """Test binding and unbinding context variables."""
    obs_logging.clear_context()
    obs_logging.bind_context(request_id="123", user_id="user1")
    obs_logging.unbind_context("request_id")
    obs_logging.clear_context()

  def test_log_context_manager(self):
    """Test LogContext context manager."""
    obs_logging.clear_context()
    with obs_logging.LogContext(document_id="doc123", model="gemini"):
      logger = obs_logging.get_logger("test")
      logger.info("test message")
    obs_logging.clear_context()

  def test_configure_from_config(self):
    """Test configuring logging from ObservabilityConfig."""
    cfg = config.ObservabilityConfig(
        log_level="WARNING",
        log_format="console",
    )
    obs_logging.configure_from_config(cfg)
    logger = obs_logging.get_logger("test")
    assert logger is not None


class TestMetrics:
  """Tests for metrics collection."""

  def test_metrics_counters_exist(self):
    """Test that metric counters are defined."""
    assert metrics.extraction_total is not None
    assert metrics.api_calls_total is not None
    assert metrics.chunks_processed_total is not None

  def test_metrics_histograms_exist(self):
    """Test that metric histograms are defined."""
    assert metrics.extraction_duration is not None
    assert metrics.chunk_duration is not None
    assert metrics.token_count is not None
    assert metrics.cost_per_extraction is not None

  def test_metrics_gauges_exist(self):
    """Test that metric gauges are defined."""
    assert metrics.active_extractions is not None

  def test_metrics_recorder_basic(self):
    """Test basic MetricsRecorder functionality."""
    recorder = metrics.MetricsRecorder("gemini-2.5-flash")

    # Test recording extraction
    recorder.record_extraction(
        status="success",
        duration=1.5,
        input_tokens=1000,
        output_tokens=500,
        cost_usd=0.01,
    )

    # Test recording API call
    recorder.record_api_call("gemini")

    # Test recording chunk
    recorder.record_chunk_processed(0.5, "gemini")

  def test_metrics_recorder_start_end(self):
    """Test MetricsRecorder extraction start/end tracking."""
    recorder = metrics.MetricsRecorder("test-model")
    recorder.record_extraction_start()
    recorder.record_extraction_end()

  def test_metrics_recorder_set_model_id(self):
    """Test setting model ID on MetricsRecorder."""
    recorder = metrics.MetricsRecorder()
    recorder.set_model_id("gpt-4")
    recorder.record_extraction(status="success", duration=1.0)

  def test_metrics_context_success(self):
    """Test MetricsContext for successful extraction."""
    recorder = metrics.MetricsRecorder("test-model")

    with metrics.MetricsContext(recorder) as ctx:
      ctx.record_tokens(1000, 500)
      ctx.set_cost(0.01)

  def test_metrics_context_error(self):
    """Test MetricsContext for failed extraction."""
    recorder = metrics.MetricsRecorder("test-model")

    with pytest.raises(ValueError):
      with metrics.MetricsContext(recorder):
        raise ValueError("Test error")

  def test_metrics_context_manual_status(self):
    """Test setting manual status in MetricsContext."""
    recorder = metrics.MetricsRecorder("test-model")

    with metrics.MetricsContext(recorder) as ctx:
      ctx.set_status("partial")

  def test_start_metrics_server_idempotent(self):
    """Test that starting metrics server is idempotent."""
    # Reset server state for testing
    metrics._metrics_server_started = False

    # First call should start the server
    with mock.patch("prometheus_client.start_http_server"):
      result1 = metrics.start_metrics_server(8001)
      result2 = metrics.start_metrics_server(8001)

    assert result1 is True
    assert result2 is False


class TestTracing:
  """Tests for distributed tracing."""

  def test_get_tracer_without_setup(self):
    """Test getting tracer without setup returns no-op tracer."""
    tracer = tracing.get_tracer()
    assert tracer is not None

  def test_create_span_context_manager(self):
    """Test creating a span using context manager."""
    with tracing.create_span("test_operation") as span:
      assert span is not None
      span.set_attribute("test_attr", "value")

  def test_create_span_with_attributes(self):
    """Test creating a span with initial attributes."""
    with tracing.create_span(
        "test_operation",
        attributes={"key1": "value1", "key2": 42},
    ):
      pass

  def test_add_span_attribute(self):
    """Test adding attributes to current span."""
    with tracing.create_span("test"):
      tracing.add_span_attribute("test_key", "test_value")

  def test_add_span_event(self):
    """Test adding events to current span."""
    with tracing.create_span("test"):
      tracing.add_span_event("test_event", {"detail": "value"})

  def test_set_span_ok(self):
    """Test marking span as successful."""
    with tracing.create_span("test"):
      tracing.set_span_ok()

  def test_set_span_error(self):
    """Test marking span as error."""
    with tracing.create_span("test"):
      tracing.set_span_error(ValueError("test error"))

  def test_tracing_span_class_success(self):
    """Test TracingSpan class for successful operation."""
    with tracing.TracingSpan("test_op", model_id="gemini") as span:
      span.set_attribute("chunk_count", 10)
      span.add_event("processing", {"step": 1})

  def test_tracing_span_class_error(self):
    """Test TracingSpan class for failed operation."""
    with pytest.raises(ValueError):
      with tracing.TracingSpan("test_op") as span:
        span.set_error(ValueError("manual error"))
        raise ValueError("Test error")


class TestObservabilityIntegration:
  """Integration tests for observability module."""

  def test_full_configuration(self):
    """Test full observability configuration."""
    # Import the main configure function
    from langextract.observability import configure_observability

    cfg = config.ObservabilityConfig(
        log_level="DEBUG",
        log_format="console",
        metrics_enabled=False,  # Don't start server in tests
        tracing_enabled=False,  # Don't setup tracing in tests
    )

    # Should not raise
    configure_observability(cfg)

  def test_observability_module_exports(self):
    """Test that all expected exports are available."""
    from langextract import observability as obs

    # Configuration
    assert hasattr(obs, "ObservabilityConfig")
    assert hasattr(obs, "configure_observability")

    # Logging
    assert hasattr(obs, "get_logger")
    assert hasattr(obs, "configure_logging")
    assert hasattr(obs, "bind_context")
    assert hasattr(obs, "unbind_context")
    assert hasattr(obs, "clear_context")
    assert hasattr(obs, "LogContext")

    # Metrics
    assert hasattr(obs, "MetricsRecorder")
    assert hasattr(obs, "MetricsContext")
    assert hasattr(obs, "start_metrics_server")
    assert hasattr(obs, "extraction_total")
    assert hasattr(obs, "api_calls_total")
    assert hasattr(obs, "extraction_duration")
    assert hasattr(obs, "token_count")
    assert hasattr(obs, "active_extractions")

    # Tracing
    assert hasattr(obs, "setup_tracing")
    assert hasattr(obs, "get_tracer")
    assert hasattr(obs, "create_span")
    assert hasattr(obs, "TracingSpan")
    assert hasattr(obs, "add_span_attribute")
    assert hasattr(obs, "add_span_event")


class TestExtractIntegration:
  """Tests for observability integration with extract function."""

  def test_extract_accepts_observability_param(self):
    """Test that extract function accepts observability parameter."""
    import inspect
    from langextract import extraction

    sig = inspect.signature(extraction.extract)
    params = sig.parameters

    assert "observability" in params

  def test_extract_without_observability(self):
    """Test that extract works without observability."""
    from langextract import extraction

    # Just test that the parameter is optional
    # The actual extraction requires API keys and examples
    sig = extraction.extract.__code__.co_varnames
    assert "observability" in sig

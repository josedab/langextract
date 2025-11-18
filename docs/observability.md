# Observability Guide

LangExtract includes a comprehensive observability framework for production monitoring and debugging. This guide covers structured logging, metrics collection, and distributed tracing.

## Installation

Install LangExtract with observability dependencies:

```bash
pip install langextract[observability]
```

This installs:
- `structlog` for structured logging
- `prometheus_client` for metrics
- `opentelemetry-*` packages for distributed tracing

## Quick Start

```python
import langextract as lx
from langextract.observability import ObservabilityConfig

# Configure observability
config = ObservabilityConfig(
    log_format="json",
    metrics_enabled=True,
    tracing_enabled=False,  # Enable if using OTLP collector
    track_costs=True,
)

result = lx.extract(
    text,
    prompt_description="Extract entities from text",
    examples=[...],
    observability=config,
)
```

## Configuration

### ObservabilityConfig

The `ObservabilityConfig` dataclass controls all observability features:

```python
from langextract.observability import ObservabilityConfig

config = ObservabilityConfig(
    # Logging
    log_level="INFO",              # DEBUG, INFO, WARNING, ERROR, CRITICAL
    log_format="json",             # json or console
    log_file=None,                 # Optional file path

    # Metrics
    metrics_enabled=True,          # Enable Prometheus metrics
    metrics_port=8000,             # Metrics server port
    metrics_path="/metrics",       # Metrics endpoint path

    # Tracing
    tracing_enabled=False,         # Enable OpenTelemetry tracing
    otlp_endpoint="localhost:4317",  # OTLP collector endpoint
    service_name="langextract",    # Service name for traces
    sample_rate=1.0,               # Trace sampling rate (0.0-1.0)

    # Cost tracking
    track_costs=True,              # Track API costs
    cost_alert_threshold=None,     # Optional USD threshold
)
```

### Environment Variables

Configuration can be loaded from environment variables:

```python
from langextract.observability import ObservabilityConfig

# Load from environment
config = ObservabilityConfig.from_env()
```

Supported environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `LANGEXTRACT_LOG_LEVEL` | Logging level | INFO |
| `LANGEXTRACT_LOG_FORMAT` | Log format (json/console) | json |
| `LANGEXTRACT_LOG_FILE` | Log file path | None |
| `LANGEXTRACT_METRICS_ENABLED` | Enable metrics | true |
| `LANGEXTRACT_METRICS_PORT` | Metrics port | 8000 |
| `LANGEXTRACT_METRICS_PATH` | Metrics path | /metrics |
| `LANGEXTRACT_TRACING_ENABLED` | Enable tracing | false |
| `LANGEXTRACT_OTLP_ENDPOINT` | OTLP endpoint | localhost:4317 |
| `LANGEXTRACT_SERVICE_NAME` | Service name | langextract |
| `LANGEXTRACT_SAMPLE_RATE` | Sample rate | 1.0 |
| `LANGEXTRACT_TRACK_COSTS` | Track costs | true |
| `LANGEXTRACT_COST_ALERT_THRESHOLD` | Cost threshold | None |

## Structured Logging

### Basic Usage

```python
from langextract.observability import get_logger, configure_logging

# Configure logging (usually done via ObservabilityConfig)
configure_logging(level="INFO", log_format="json")

# Get a logger
logger = get_logger(__name__)

# Log structured events
logger.info(
    "extraction_started",
    document_id="doc123",
    model_id="gemini-2.5-flash",
    chunk_count=10,
)

logger.info(
    "extraction_completed",
    document_id="doc123",
    extraction_count=25,
    duration_ms=1234,
    cost_usd=0.005,
)
```

### Context Management

Bind context that applies to all subsequent log messages:

```python
from langextract.observability import bind_context, unbind_context, clear_context

# Bind context
bind_context(request_id="req123", user_id="user1")

# All logs now include request_id and user_id
logger.info("processing")  # Includes request_id and user_id

# Unbind specific keys
unbind_context("request_id")

# Clear all context
clear_context()
```

### Scoped Context

Use `LogContext` for automatic cleanup:

```python
from langextract.observability import LogContext, get_logger

logger = get_logger(__name__)

with LogContext(document_id="doc123", model="gemini"):
    logger.info("processing")  # Includes document_id and model

# Context automatically cleared
logger.info("done")  # No longer includes document_id or model
```

## Metrics Collection

### Available Metrics

LangExtract exposes the following Prometheus metrics:

#### Counters
- `langextract_extractions_total{model_id, status}` - Total extractions
- `langextract_api_calls_total{provider, model_id}` - Total API calls
- `langextract_chunks_processed_total{model_id}` - Chunks processed

#### Histograms
- `langextract_extraction_duration_seconds{model_id}` - Extraction duration
- `langextract_chunk_duration_seconds{provider}` - Per-chunk duration
- `langextract_tokens_total{model_id, direction}` - Token counts
- `langextract_cost_usd{model_id}` - Cost per extraction

#### Gauges
- `langextract_active_extractions` - Currently running extractions

### Manual Metrics Recording

```python
from langextract.observability import MetricsRecorder, MetricsContext

# Create recorder
recorder = MetricsRecorder("gemini-2.5-flash")

# Record individual metrics
recorder.record_extraction(
    status="success",
    duration=1.5,
    input_tokens=1000,
    output_tokens=500,
    cost_usd=0.01,
)

# Use context manager for automatic timing
with MetricsContext(recorder) as ctx:
    result = do_extraction()
    ctx.record_tokens(1000, 500)
    ctx.set_cost(0.01)
```

### Prometheus Scraping

Configure Prometheus to scrape metrics:

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'langextract'
    static_configs:
      - targets: ['localhost:8000']
```

### Example Queries

```promql
# Extraction rate
rate(langextract_extractions_total[5m])

# P99 latency
histogram_quantile(0.99, langextract_extraction_duration_seconds_bucket)

# Error rate
rate(langextract_extractions_total{status="error"}[5m]) /
rate(langextract_extractions_total[5m])

# Average tokens per extraction
rate(langextract_tokens_total_sum[5m]) /
rate(langextract_tokens_total_count[5m])
```

## Distributed Tracing

### Setup

Enable tracing in your configuration:

```python
from langextract.observability import ObservabilityConfig

config = ObservabilityConfig(
    tracing_enabled=True,
    otlp_endpoint="localhost:4317",  # Your OTLP collector
    service_name="my-extraction-service",
    sample_rate=1.0,  # Sample 100% of traces
)
```

### Manual Spans

Create custom spans in your code:

```python
from langextract.observability import (
    create_span,
    TracingSpan,
    add_span_attribute,
    add_span_event,
)

# Using context manager
with create_span("process_document", attributes={"doc_id": "123"}):
    process_document()

# Using TracingSpan class
with TracingSpan("extract", model_id="gemini") as span:
    span.set_attribute("chunk_count", 10)
    result = do_extraction()
    span.add_event("extraction_complete", {"count": len(result)})
```

### OTLP Collector Setup

Example docker-compose for running a local collector:

```yaml
version: '3'
services:
  otel-collector:
    image: otel/opentelemetry-collector:latest
    command: ["--config=/etc/otel-config.yaml"]
    volumes:
      - ./otel-config.yaml:/etc/otel-config.yaml
    ports:
      - "4317:4317"
```

## Grafana Dashboard

Example Grafana dashboard configuration:

```json
{
  "panels": [
    {
      "title": "Extraction Rate",
      "targets": [
        {"expr": "rate(langextract_extractions_total[5m])"}
      ]
    },
    {
      "title": "P99 Latency",
      "targets": [
        {"expr": "histogram_quantile(0.99, langextract_extraction_duration_seconds_bucket)"}
      ]
    },
    {
      "title": "Error Rate",
      "targets": [
        {"expr": "rate(langextract_extractions_total{status='error'}[5m])"}
      ]
    },
    {
      "title": "Token Usage",
      "targets": [
        {"expr": "sum(rate(langextract_tokens_total[5m])) by (direction)"}
      ]
    }
  ]
}
```

## Alerting Examples

Example Prometheus alerting rules:

```yaml
groups:
  - name: langextract
    rules:
      - alert: HighErrorRate
        expr: rate(langextract_extractions_total{status="error"}[5m]) > 0.1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High extraction error rate"

      - alert: HighLatency
        expr: histogram_quantile(0.99, langextract_extraction_duration_seconds_bucket) > 30
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "P99 latency exceeds 30 seconds"

      - alert: NoExtractions
        expr: rate(langextract_extractions_total[5m]) == 0
        for: 10m
        labels:
          severity: critical
        annotations:
          summary: "No extractions in last 10 minutes"
```

## Best Practices

### Production Configuration

```python
# Production setup
config = ObservabilityConfig(
    log_level="INFO",
    log_format="json",
    metrics_enabled=True,
    metrics_port=8000,
    tracing_enabled=True,
    sample_rate=0.1,  # Sample 10% of traces in production
    track_costs=True,
    cost_alert_threshold=100.0,  # Alert if costs exceed $100
)
```

### Development Configuration

```python
# Development setup
config = ObservabilityConfig(
    log_level="DEBUG",
    log_format="console",
    metrics_enabled=False,
    tracing_enabled=False,
)
```

### Performance Considerations

1. **Sampling**: Use `sample_rate < 1.0` in production to reduce tracing overhead
2. **Log Level**: Use `INFO` or higher in production
3. **Metrics**: Keep cardinality low - avoid using high-cardinality labels like document_id
4. **Async Export**: Tracing uses batch export by default for minimal performance impact

### Privacy Considerations

- Avoid logging sensitive content (PII, credentials)
- Use structured logging to control what gets logged
- Consider data retention policies for logs and traces
- Review what gets included in span attributes

## Troubleshooting

### Metrics Not Appearing

1. Check that `metrics_enabled=True`
2. Verify the metrics port is not in use
3. Check Prometheus scrape configuration
4. Ensure firewall allows access to metrics port

### Traces Not Appearing

1. Verify `tracing_enabled=True`
2. Check OTLP endpoint is reachable
3. Confirm collector is running and accepting gRPC connections
4. Check sample_rate is not 0.0

### Logging Issues

1. Verify log_level is not too restrictive
2. Check log_file path is writable
3. Ensure structlog is installed

## API Reference

See the module docstrings for complete API documentation:

```python
from langextract import observability
help(observability)
```

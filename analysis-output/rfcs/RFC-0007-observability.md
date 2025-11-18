# RFC-0007: Native Observability Framework

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Commit Reference:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

---

## Summary

Add a comprehensive observability framework to LangExtract including structured logging, metrics collection, and distributed tracing support for production monitoring and debugging.

## Motivation

### Problem Statement

LangExtract currently has minimal observability:

- Basic `absl.logging` for debug output
- No structured logging
- No metrics collection
- No tracing support
- No visibility into production behavior

This makes it difficult to:
- Debug production issues
- Monitor extraction quality
- Track API costs
- Identify performance bottlenecks
- Set up alerts

### Expected Benefit

With observability:
- Real-time production monitoring
- Cost tracking and budgeting
- Performance profiling
- Faster incident resolution
- Data-driven optimization

## Detailed Design

### Observability Components

```
┌─────────────────────────────────────────────┐
│              Observability Layer            │
├─────────────┬─────────────┬─────────────────┤
│   Logging   │   Metrics   │    Tracing      │
│             │             │                 │
│ Structured  │ Prometheus  │ OpenTelemetry   │
│ JSON output │ format      │ spans           │
└─────────────┴─────────────┴─────────────────┘
```

### Structured Logging

```python
# langextract/observability/logging.py

import structlog
from typing import Any

# Configure structlog
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer()
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
)


def get_logger(name: str) -> structlog.BoundLogger:
    """Get a structured logger."""
    return structlog.get_logger(name)


# Usage in code
logger = get_logger(__name__)

logger.info(
    "extraction_started",
    document_id=doc.id,
    model_id="gemini-2.5-flash",
    chunk_count=10
)

logger.info(
    "extraction_completed",
    document_id=doc.id,
    extraction_count=25,
    duration_ms=1234,
    cost_usd=0.005
)
```

### Metrics Collection

```python
# langextract/observability/metrics.py

from prometheus_client import Counter, Histogram, Gauge


# Counters
extraction_total = Counter(
    'langextract_extractions_total',
    'Total number of extractions performed',
    ['model_id', 'status']
)

api_calls_total = Counter(
    'langextract_api_calls_total',
    'Total API calls to LLM providers',
    ['provider', 'model_id']
)


# Histograms
extraction_duration = Histogram(
    'langextract_extraction_duration_seconds',
    'Extraction duration in seconds',
    ['model_id'],
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30, 60]
)

chunk_duration = Histogram(
    'langextract_chunk_duration_seconds',
    'Per-chunk inference duration',
    ['provider']
)

token_count = Histogram(
    'langextract_tokens_total',
    'Tokens per extraction',
    ['model_id', 'direction'],  # direction: input/output
    buckets=[100, 500, 1000, 2000, 5000, 10000]
)


# Gauges
active_extractions = Gauge(
    'langextract_active_extractions',
    'Currently running extractions'
)


# Usage
class MetricsWrapper:
    def record_extraction(
        self,
        model_id: str,
        status: str,
        duration: float,
        input_tokens: int,
        output_tokens: int
    ):
        extraction_total.labels(model_id=model_id, status=status).inc()
        extraction_duration.labels(model_id=model_id).observe(duration)
        token_count.labels(model_id=model_id, direction='input').observe(input_tokens)
        token_count.labels(model_id=model_id, direction='output').observe(output_tokens)
```

### Distributed Tracing

```python
# langextract/observability/tracing.py

from opentelemetry import trace
from opentelemetry.trace import SpanKind
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter


def setup_tracing(service_name: str = "langextract"):
    """Configure OpenTelemetry tracing."""
    provider = TracerProvider()

    # Export to OTLP collector
    exporter = OTLPSpanExporter()
    processor = BatchSpanProcessor(exporter)
    provider.add_span_processor(processor)

    trace.set_tracer_provider(provider)


tracer = trace.get_tracer("langextract")


# Usage in code
class Annotator:
    def annotate_documents(self, documents, **kwargs):
        with tracer.start_as_current_span(
            "annotate_documents",
            kind=SpanKind.INTERNAL
        ) as span:
            span.set_attribute("document_count", len(documents))
            span.set_attribute("model_id", self.model_id)

            for doc in documents:
                with tracer.start_as_current_span("process_document") as doc_span:
                    doc_span.set_attribute("document_id", doc.id)
                    doc_span.set_attribute("text_length", len(doc.text))

                    result = self._process_single(doc)

                    doc_span.set_attribute("extraction_count", len(result.extractions))
```

### Configuration

```python
# langextract/observability/config.py

from dataclasses import dataclass
from typing import Literal


@dataclass
class ObservabilityConfig:
    """Configuration for observability features."""

    # Logging
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    log_file: str | None = None

    # Metrics
    metrics_enabled: bool = True
    metrics_port: int = 8000
    metrics_path: str = "/metrics"

    # Tracing
    tracing_enabled: bool = False
    otlp_endpoint: str = "localhost:4317"
    service_name: str = "langextract"
    sample_rate: float = 1.0

    # Cost tracking
    track_costs: bool = True
    cost_alert_threshold: float | None = None  # USD


def configure_observability(config: ObservabilityConfig):
    """Apply observability configuration."""
    if config.metrics_enabled:
        start_metrics_server(config.metrics_port, config.metrics_path)

    if config.tracing_enabled:
        setup_tracing(config.service_name)

    configure_logging(config.log_level, config.log_format)
```

### Integration with Extract

```python
# langextract/extraction.py (updated)

def extract(
    text_or_documents,
    observability: ObservabilityConfig | None = None,
    **kwargs
):
    """Extract with observability support."""

    if observability:
        configure_observability(observability)

    logger = get_logger(__name__)
    metrics = MetricsWrapper()

    with tracer.start_as_current_span("extract") as span:
        start_time = time.time()
        active_extractions.inc()

        try:
            logger.info("extraction_started", ...)

            result = _do_extraction(...)

            duration = time.time() - start_time
            metrics.record_extraction(
                model_id=model_id,
                status="success",
                duration=duration,
                ...
            )

            logger.info("extraction_completed", duration_ms=duration * 1000)
            return result

        except Exception as e:
            metrics.record_extraction(model_id=model_id, status="error", ...)
            logger.error("extraction_failed", error=str(e))
            raise

        finally:
            active_extractions.dec()
```

## Example Usage

### Basic Setup

```python
import langextract as lx
from langextract.observability import ObservabilityConfig

# Configure observability
config = ObservabilityConfig(
    log_format="json",
    metrics_enabled=True,
    tracing_enabled=True,
    track_costs=True
)

result = lx.extract(
    text,
    prompt_description="...",
    observability=config
)
```

### Prometheus Scraping

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'langextract'
    static_configs:
      - targets: ['localhost:8000']
```

### Grafana Dashboard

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
      "title": "Estimated Cost",
      "targets": [
        {"expr": "sum(langextract_tokens_total) * $cost_per_token"}
      ]
    }
  ]
}
```

### Alerting

```yaml
# alertmanager rules
groups:
  - name: langextract
    rules:
      - alert: HighErrorRate
        expr: rate(langextract_extractions_total{status="error"}[5m]) > 0.1
        for: 5m

      - alert: HighLatency
        expr: histogram_quantile(0.99, langextract_extraction_duration_seconds_bucket) > 30
        for: 5m

      - alert: CostThresholdExceeded
        expr: sum(langextract_cost_usd_total) > 100
        for: 1h
```

## Implementation Plan

### Phase 1: Structured Logging (5 days)
1. Integrate structlog
2. Add logging to all major functions
3. JSON and console formatters
4. Log levels configuration

### Phase 2: Metrics (7 days)
1. Define metric types
2. Instrument extraction pipeline
3. Cost tracking
4. Prometheus exporter
5. Grafana dashboard template

### Phase 3: Tracing (7 days)
1. OpenTelemetry integration
2. Span instrumentation
3. Context propagation
4. OTLP exporter

### Phase 4: Configuration (3 days)
1. Config dataclass
2. Environment variable support
3. Per-request configuration

### Phase 5: Documentation (3 days)
1. Setup guide
2. Metrics reference
3. Dashboard templates
4. Alerting examples

### Total Effort: 25 dev-days

## Backwards Compatibility

**Fully backwards compatible.** Observability is opt-in.

```python
# Old code works unchanged
result = lx.extract(text, ...)

# New observability features are optional
result = lx.extract(text, ..., observability=config)
```

## Alternatives Considered

### 1. Built-in Dashboard

**Rejected.** Better to integrate with existing tools (Grafana, Datadog).

### 2. Proprietary Metrics Format

**Rejected.** Prometheus/OpenMetrics is industry standard.

### 3. Application-Level Only

**Rejected.** Provider-level metrics (API calls, tokens) are valuable.

## Open Questions

1. **Cost tracking accuracy?**
   - Different models have different pricing
   - Need to track tokens accurately
   - May need provider-specific cost models

2. **Cardinality concerns for metrics?**
   - document_id as label would be too high cardinality
   - Need to balance granularity and cardinality

3. **Sampling strategy for tracing?**
   - 100% tracing in production is expensive
   - Tail-based sampling vs head-based

4. **Privacy considerations?**
   - Should extraction content be logged?
   - PII in logs/traces

## Success Criteria

- [ ] Structured logging in JSON format
- [ ] Prometheus metrics endpoint
- [ ] OpenTelemetry tracing integration
- [ ] Cost tracking for all providers
- [ ] Grafana dashboard template
- [ ] <1% performance overhead
- [ ] Documentation and examples

## Stakeholder Approvals

- [ ] Core maintainers
- [ ] Security review (logging PII)
- [ ] SRE review (operational aspects)
- [ ] Documentation team

---

*RFC-0007 | Long-term | ~25 dev-days*

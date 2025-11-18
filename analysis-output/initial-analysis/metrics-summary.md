# LangExtract Code Metrics Summary

**Commit SHA:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`
**Analysis Date:** 2025-11-18

## Code Volume Metrics

### Lines of Code by Component

| Component | Lines | Files | Description |
|-----------|-------|-------|-------------|
| **langextract** (total) | 9,584 | 34 | Main package |
| ├─ Core modules | 1,810 | 9 | Core abstractions |
| ├─ Providers | 2,453 | 10 | LLM provider implementations |
| └─ High-level | 5,321 | 15 | Orchestration & utilities |
| **tests** | 12,657 | 24 | Test suite |
| **Total** | 22,241 | 58 | All Python code |

### Top 10 Largest Files

| File | Lines | Purpose |
|------|-------|---------|
| `resolver.py` | 933 | LLM output parsing & alignment |
| `providers/gemini_batch.py` | 870 | Vertex AI Batch API |
| `visualization.py` | 608 | Interactive HTML output |
| `annotation.py` | 581 | Document annotation pipeline |
| `chunking.py` | 494 | Text segmentation |
| `core/format_handler.py` | 460 | JSON/YAML handling |
| `providers/ollama.py` | 454 | Ollama provider |
| `core/tokenizer.py` | 371 | Token utilities |
| `io.py` | 347 | I/O operations |
| `providers/gemini.py` | 340 | Gemini provider |

## Test Metrics

### Test Coverage Overview

| Metric | Value |
|--------|-------|
| Test Files | 24 |
| Test Functions | ~267 |
| Test Lines of Code | 12,657 |
| Test-to-Code Ratio | 1.32:1 |
| Test Frameworks | pytest, absltest |

### Test Types Distribution

| Type | Count | Examples |
|------|-------|----------|
| Unit Tests | ~200 | `chunking_test.py`, `factory_test.py` |
| Integration Tests | ~50 | `test_ollama_integration.py` |
| Live API Tests | ~17 | `test_live_api.py` |
| End-to-End Tests | ~10 | `extract_schema_integration_test.py` |

### Test Markers

- `live_api` - Tests requiring cloud API access
- `requires_pip` - Tests with pip operations
- `integration` - Integration tests

## Dependency Metrics

### Production Dependencies

| Category | Count | Examples |
|----------|-------|----------|
| Heavy (>1MB) | 5 | google-genai, pandas, numpy |
| Medium | 3 | pydantic, requests, aiohttp |
| Light | 9 | tqdm, PyYAML, typing-extensions |
| **Total** | 17 | |

### Optional Dependencies

| Extra | Count | Purpose |
|-------|-------|---------|
| `openai` | 1 | OpenAI provider support |
| `dev` | 7 | Development tools |
| `test` | 2 | Testing tools |
| `notebook` | 2 | Jupyter support |

## Code Quality Metrics

### Linting Configuration

- **Style Guide:** Google Python Style
- **Line Length:** 80 characters
- **Indentation:** 2 spaces

### Tools Configured

| Tool | Version | Purpose |
|------|---------|---------|
| pyink | 24.3.0 | Code formatting |
| isort | 5.13.0+ | Import sorting |
| pylint | 3.0+ | Static analysis |
| pytype | 2024.10.11+ | Type checking |
| import-linter | 2.0+ | Architecture enforcement |

### Pre-commit Hooks

- End-of-file fixer
- Trailing whitespace
- YAML validation
- Large file detection
- Merge conflict detection
- Case conflict detection
- Line ending normalization

## Architecture Metrics

### Package Coupling

| Constraint | Source | Forbidden |
|------------|--------|-----------|
| Core independence | `langextract.core` | providers, annotation, chunking, prompting, resolver |
| Provider isolation | `langextract.providers` | inference |

### Design Patterns

| Pattern | Count | Locations |
|---------|-------|-----------|
| Factory | 1 | `factory.py` |
| Strategy | 3 | `gemini.py`, `openai.py`, `ollama.py` |
| Registry | 1 | `router.py` |
| Plugin | 1 | `providers/__init__.py` |
| Template Method | 1 | `annotation.py` |
| Lazy Loading | 1 | `__init__.py` |

## CI/CD Metrics

### Workflow Jobs

| Job | Purpose | Frequency |
|-----|---------|-----------|
| format-check | Code style validation | Every PR |
| test | Unit tests (3.10, 3.11, 3.12) | Every PR |
| live-api-tests | Cloud API tests | Main branch only |
| plugin-integration | Plugin system E2E | Provider changes |
| ollama-integration | Local LLM tests | Ollama changes |

### Test Matrix

- Python 3.10, 3.11, 3.12
- Ubuntu-latest runners
- Conditional execution based on file changes

## Performance Characteristics

### Complexity Hotspots

Based on lines of code and logical complexity:

1. **resolver.py** (933 lines) - Highest complexity
   - Fuzzy matching algorithm
   - Multiple alignment strategies
   - Format parsing with error recovery

2. **providers/gemini_batch.py** (870 lines)
   - Async batch job management
   - GCS integration
   - Polling and retry logic

3. **visualization.py** (608 lines)
   - HTML generation
   - Animation controls
   - Multi-document rendering

### Optimization Opportunities

| Area | Current State | Improvement Potential |
|------|--------------|----------------------|
| Caching | None | Response caching for repeated queries |
| Async | Partial | Full async/await support |
| Streaming | Batch only | Real-time extraction streaming |
| Schema | Gemini only | Multi-provider schema constraints |

## Documentation Metrics

### Documentation Types

| Type | Coverage | Notes |
|------|----------|-------|
| README | Complete | 459 lines |
| Docstrings | High | Most public functions |
| Type Hints | Complete | `py.typed` marker |
| Examples | Good | notebooks, docs/examples |
| API Reference | Low | No generated docs |

### Missing Documentation

- No Sphinx/MkDocs generated API documentation
- Limited inline code comments in complex functions
- No architecture decision records (ADRs)

## Summary Statistics

```
┌─────────────────────────────────┐
│ Total Lines: 22,241             │
│ Production Code: 9,584 (43%)    │
│ Test Code: 12,657 (57%)         │
│ Test Ratio: 1.32 tests per LOC  │
│ Packages: 5                     │
│ Dependencies: 17 production     │
│ Python: 3.10+                   │
│ License: Apache-2.0             │
└─────────────────────────────────┘
```

---

*Generated from commit `5c780e4` on 2025-11-18*

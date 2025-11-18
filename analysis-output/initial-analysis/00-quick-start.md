# LangExtract Quick Start Analysis

**Analysis Date:** 2025-11-18
**Commit SHA:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`
**Version:** 1.1.0

## Executive Summary

LangExtract is a Python library for extracting structured information from unstructured text documents using Large Language Models (LLMs). It provides precise source grounding with character-level position tracking, making it ideal for applications requiring auditability like clinical documentation, legal analysis, and research.

## Key Metrics at a Glance

| Metric | Value |
|--------|-------|
| Total Lines of Code | 9,584 |
| Test Lines of Code | 12,657 |
| Number of Test Files | 24 |
| Test Functions | ~267 |
| Python Packages | 5 |
| Dependencies (Production) | 17 |
| Supported Python Versions | 3.10, 3.11, 3.12 |

## Architecture Overview

**Pattern:** Plugin-based Layered Architecture

```
API Layer (extract, visualize)
       ↓
Orchestration Layer (Annotator)
       ↓
┌──────┴───────┬─────────────┐
Prompting  ←→  Inference  ←→  Resolution
                   ↓
         Provider Plugins
    (Gemini, OpenAI, Ollama)
```

## Primary Use Cases

1. **Medical/Clinical Text Extraction** - Extract medications, dosages, conditions from clinical notes
2. **Legal Document Analysis** - Identify clauses, parties, dates from contracts
3. **Research Paper Analysis** - Extract methods, results, citations
4. **General Entity Extraction** - Any domain with structured output requirements

## Getting Started (5 minutes)

```bash
pip install langextract
```

```python
import langextract as lx

text = "Patient John Doe was prescribed Aspirin 100mg daily for headaches."

result = lx.extract(
    text,
    prompt_description="Extract all medications with dosage and indication",
    examples=[
        {
            "input": "She takes Metformin 500mg for diabetes.",
            "output": [
                {"medication": "Metformin", "dosage": "500mg", "indication": "diabetes"}
            ]
        }
    ]
)

# Visualize results
lx.visualize(result)
```

## Key Strengths

- **Source Grounding:** Character-level position tracking for all extractions
- **Multi-Provider Support:** Gemini (default), OpenAI, Ollama (local)
- **Schema Constraints:** Provider-specific structured output enforcement
- **Multi-Pass Extraction:** Improved recall through multiple extraction passes
- **Batch API Support:** Cost-optimized processing for large document sets
- **Interactive Visualization:** Built-in HTML visualization for result exploration

## Architecture Highlights

### Design Patterns Used
- **Factory Pattern** - Model instantiation from configuration
- **Strategy Pattern** - Interchangeable LLM providers
- **Plugin Architecture** - Extensible provider system via entry points
- **Registry Pattern** - Pattern-based provider resolution
- **Template Method** - Standardized extraction workflow

### Code Quality Standards
- Google Python Style Guide
- Pre-commit hooks (pyink, isort, pylint)
- Import architecture constraints via import-linter
- Comprehensive test suite with live API testing

## Top 5 Improvement Opportunities

1. **Add Coverage Tracking** - No coverage.py integration currently
2. **Implement Response Caching** - Reduce API costs for repeated queries
3. **Add Streaming Output** - Real-time extraction for long documents
4. **OpenAI Schema Constraints** - Currently only Gemini supports schema constraints
5. **Async API** - Add native async/await support for better concurrency

## Files to Read First

1. `langextract/extraction.py` - Main `extract()` function entry point
2. `langextract/core/data.py` - Core data structures
3. `langextract/providers/router.py` - Provider resolution system
4. `langextract/resolver.py` - Output parsing and alignment
5. `README.md` - User documentation

## Quick Navigation

- **Main API:** `langextract/extraction.py:67` (extract function)
- **Core Types:** `langextract/core/data.py:31` (Extraction class)
- **Provider Base:** `langextract/core/base_model.py:31` (BaseLanguageModel)
- **Gemini Provider:** `langextract/providers/gemini.py:56` (GeminiLanguageModel)
- **Configuration:** `pyproject.toml` (dependencies and settings)

## Next Steps

1. Read `01-architecture-overview.md` in the blog series for detailed architecture analysis
2. Review `repository-structure.md` for full directory mapping
3. Explore `metrics-summary.md` for code quality metrics
4. Check individual RFCs for improvement proposals

---

*This analysis was generated from commit `5c780e4` on 2025-11-18*

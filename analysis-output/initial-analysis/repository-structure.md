# LangExtract Repository Structure

**Commit SHA:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

## Directory Tree

```
langextract/
├── langextract/                    # Main Python package (9,584 LOC)
│   ├── __init__.py                 # Public API, lazy loading (102 lines)
│   ├── extraction.py               # Main extract() entry point (256 lines)
│   ├── annotation.py               # Document annotation pipeline (581 lines)
│   ├── chunking.py                 # Text segmentation for long docs (494 lines)
│   ├── resolver.py                 # LLM output parsing & alignment (933 lines)
│   ├── prompting.py                # Prompt construction (137 lines)
│   ├── prompt_validation.py        # Prompt quality validation (260 lines)
│   ├── factory.py                  # Model factory pattern (250 lines)
│   ├── io.py                       # I/O operations (347 lines)
│   ├── visualization.py            # Interactive HTML output (608 lines)
│   ├── plugins.py                  # Provider plugin discovery (214 lines)
│   ├── progress.py                 # Progress tracking (303 lines)
│   ├── inference.py                # Inference utilities (51 lines)
│   ├── exceptions.py               # Top-level exceptions (15 lines)
│   ├── data.py                     # Backward compat shim (25 lines)
│   ├── data_lib.py                 # Data utilities (124 lines)
│   ├── schema.py                   # Schema compat shim (13 lines)
│   ├── tokenizer.py                # Tokenizer compat shim (21 lines)
│   ├── registry.py                 # Registry compat shim (36 lines)
│   ├── py.typed                    # PEP 561 marker
│   │
│   ├── core/                       # Core abstractions (1,810 LOC)
│   │   ├── __init__.py             # Core exports (24 lines)
│   │   ├── base_model.py           # Abstract base for LLMs (182 lines)
│   │   ├── data.py                 # Core data structures (248 lines)
│   │   ├── schema.py               # Schema abstractions (139 lines)
│   │   ├── tokenizer.py            # Token utilities (371 lines)
│   │   ├── format_handler.py       # JSON/YAML handling (460 lines)
│   │   ├── exceptions.py           # Core exceptions (128 lines)
│   │   ├── types.py                # Type definitions (66 lines)
│   │   └── debug_utils.py          # Debug utilities (185 lines)
│   │
│   ├── providers/                  # LLM provider implementations (2,453 LOC)
│   │   ├── __init__.py             # Provider loading (162 lines)
│   │   ├── router.py               # Provider registry/routing (244 lines)
│   │   ├── patterns.py             # Model ID patterns (64 lines)
│   │   ├── builtin_registry.py     # Built-in provider list (51 lines)
│   │   ├── gemini.py               # Google Gemini provider (340 lines)
│   │   ├── gemini_batch.py         # Vertex AI Batch API (870 lines)
│   │   ├── openai.py               # OpenAI provider (268 lines)
│   │   ├── ollama.py               # Ollama local provider (454 lines)
│   │   └── schemas/                # Provider-specific schemas
│   │       ├── __init__.py         # Schema exports (22 lines)
│   │       └── gemini.py           # Gemini schema (173 lines)
│   │
│   └── _compat/                    # Backward compatibility layer
│       ├── __init__.py
│       ├── exceptions.py
│       ├── inference.py
│       ├── registry.py
│       └── schema.py
│
├── tests/                          # Test suite (12,657 LOC)
│   ├── annotation_test.py          # Annotation pipeline tests
│   ├── chunking_test.py            # Chunking tests (494 lines)
│   ├── data_lib_test.py            # Data library tests
│   ├── extract_precedence_test.py  # Parameter precedence tests
│   ├── extract_schema_integration_test.py  # Schema integration
│   ├── factory_schema_test.py      # Factory schema tests (244 lines)
│   ├── factory_test.py             # Model factory tests (425 lines)
│   ├── format_handler_test.py      # Format handler tests (258 lines)
│   ├── inference_test.py           # Inference tests
│   ├── init_test.py                # Package init tests (696 lines)
│   ├── progress_test.py            # Progress tracking tests
│   ├── prompt_validation_test.py   # Prompt validation tests (426 lines)
│   ├── prompting_test.py           # Prompting tests (403 lines)
│   ├── provider_plugin_test.py     # Plugin system tests
│   ├── provider_schema_test.py     # Provider schema tests
│   ├── registry_test.py            # Registry tests (238 lines)
│   ├── resolver_test.py            # Resolver tests (~2,800 lines)
│   ├── test_gemini_batch_api.py    # Batch API tests
│   ├── test_live_api.py            # Live API tests (942 lines)
│   ├── test_ollama_integration.py  # Ollama integration tests
│   └── .pylintrc                   # Test-specific linting rules
│
├── examples/                       # Usage examples
│   ├── custom_provider_plugin/     # Custom provider example
│   │   └── langextract_provider_example/
│   ├── notebooks/                  # Jupyter notebooks
│   └── ollama/                     # Ollama examples
│
├── benchmarks/                     # Performance benchmarks
│   ├── benchmark.py                # Main benchmark script
│   ├── config.py                   # Benchmark configuration
│   ├── plotting.py                 # Result visualization
│   └── utils.py                    # Benchmark utilities
│
├── docs/                           # Documentation
│   ├── _static/                    # Static assets
│   └── examples/                   # Example documentation
│       ├── batch_api_example.md    # Batch API usage
│       ├── longer_text_example.md  # Long document example
│       └── medication_examples.md  # Medical extraction examples
│
├── .github/                        # GitHub configuration
│   ├── workflows/                  # CI/CD workflows
│   │   ├── ci.yaml                 # Main CI pipeline
│   │   ├── publish.yml             # PyPI publishing
│   │   └── ...                     # Other workflows
│   ├── scripts/                    # Helper scripts
│   ├── ISSUE_TEMPLATE/             # Issue templates
│   └── PULL_REQUEST_TEMPLATE/      # PR template
│
├── scripts/                        # Utility scripts
│
├── pyproject.toml                  # Project configuration (160 lines)
├── tox.ini                         # Test automation (95 lines)
├── .pre-commit-config.yaml         # Pre-commit hooks
├── .pylintrc                       # Linting configuration
├── autoformat.sh                   # Code formatting script
├── Dockerfile                      # Container build
├── README.md                       # Main documentation (459 lines)
├── CONTRIBUTING.md                 # Contribution guide
├── COMMUNITY_PROVIDERS.md          # Community providers
├── CITATION.cff                    # Citation metadata
├── LICENSE                         # Apache 2.0
└── .gitignore                      # Git ignore patterns
```

## Package Descriptions

### `langextract` (Main Package)

The top-level package containing all extraction functionality. Implements lazy loading for fast imports.

**Key Files:**
- `extraction.py` - The main `extract()` function that users call
- `annotation.py` - Orchestrates multi-pass extraction pipeline
- `resolver.py` - Parses LLM output and aligns to source text
- `visualization.py` - Generates interactive HTML visualizations

### `langextract.core`

Core abstractions with minimal dependencies. This package should not import from other langextract subpackages (enforced by import-linter).

**Key Files:**
- `base_model.py` - Abstract base class for all LLM providers
- `data.py` - Core data structures (Extraction, Document, AnnotatedDocument)
- `schema.py` - Schema abstraction for structured output
- `format_handler.py` - JSON/YAML parsing and serialization

### `langextract.providers`

LLM provider implementations. Each provider inherits from `BaseLanguageModel`.

**Key Files:**
- `router.py` - Pattern-based provider resolution
- `gemini.py` - Google Gemini API provider
- `openai.py` - OpenAI API provider
- `ollama.py` - Local Ollama inference provider
- `gemini_batch.py` - Vertex AI Batch API for cost-optimized processing

### `langextract._compat`

Backward compatibility shims for deprecated import paths. Allows old code to continue working while emitting deprecation warnings.

## Configuration Files

| File | Purpose |
|------|---------|
| `pyproject.toml` | Project metadata, dependencies, build config, tool settings |
| `tox.ini` | Test automation with multiple Python versions |
| `.pre-commit-config.yaml` | Automated code quality checks on commit |
| `.pylintrc` | Pylint configuration following Google style |
| `autoformat.sh` | Script to run all formatters |
| `Dockerfile` | Container build for deployment |

## Import Architecture Constraints

The project enforces clean architectural boundaries:

```
Core → Cannot import from Providers or High-Level Modules
Providers → Cannot import from Inference module
```

This is enforced via `import-linter` contracts in `pyproject.toml`.

---

*Generated from commit `5c780e4` on 2025-11-18*

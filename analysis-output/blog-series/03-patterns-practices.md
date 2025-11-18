# Patterns and Practices in LangExtract

**Part 3 of the LangExtract Technical Deep Dive Series**

*Analysis based on commit [5c780e4](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf)*

---

## What You'll Learn

- Design patterns that make LangExtract maintainable
- Error handling and exception hierarchy
- Configuration management strategies
- Testing approaches and code quality tools

---

## Introduction

In Parts 1 and 2, we explored LangExtract's architecture and the extraction pipeline. Now let's examine the design patterns and engineering practices that make it maintainable and extensible. These patterns aren't just academic—they solve real problems in the codebase.

## Design Patterns

### Factory Pattern

The [`factory.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/factory.py) module demonstrates a clean factory implementation:

```python
@dataclasses.dataclass(slots=True, frozen=True)
class ModelConfig:
    """Immutable configuration for model creation."""
    model_id: str | None = None
    provider: str | None = None
    provider_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


def create_model(
    config: ModelConfig,
    examples: list[ExampleData] | None = None,
    use_schema_constraints: bool = False
) -> BaseLanguageModel:
    """Create a language model from configuration."""

    # Resolve provider
    if config.provider:
        provider_class = router.resolve_provider(config.provider)
    else:
        provider_class = router.resolve(config.model_id)

    # Inject environment defaults
    kwargs = _kwargs_with_environment_defaults(config.model_id, config.provider_kwargs)

    # Create instance
    model = provider_class(model_id=config.model_id, **kwargs)

    # Apply schema if requested
    if use_schema_constraints and examples:
        schema_class = model.get_schema_class()
        if schema_class:
            schema = schema_class.from_examples(examples)
            model.apply_schema(schema)

    return model
```

**Why Factory Pattern?**

1. **Decouples creation from usage** - Callers don't need to know which provider class to instantiate
2. **Centralizes configuration logic** - Environment variable resolution happens in one place
3. **Enables schema injection** - Schema application is a creation-time concern

### Registry Pattern with Pattern Matching

The provider router in [`providers/router.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/router.py) uses a registry with pattern-based lookup:

```python
_entries: list[RegistryEntry] = []

@dataclasses.dataclass
class RegistryEntry:
    patterns: list[re.Pattern]
    loader: Callable[[], type[BaseLanguageModel]]
    priority: int


def register(
    *patterns: str | re.Pattern,
    priority: int = 10
) -> Callable[[type], type]:
    """Decorator to register a provider with patterns."""
    def decorator(cls: type) -> type:
        compiled = [
            p if isinstance(p, re.Pattern) else re.compile(p)
            for p in patterns
        ]
        _entries.append(RegistryEntry(
            patterns=compiled,
            loader=lambda c=cls: c,  # Capture class
            priority=priority
        ))
        return cls
    return decorator


@functools.lru_cache(maxsize=128)
def resolve(model_id: str) -> type[BaseLanguageModel]:
    """Resolve model ID to provider class."""
    # Sort by priority (highest first)
    sorted_entries = sorted(_entries, key=lambda e: e.priority, reverse=True)

    for entry in sorted_entries:
        if any(pattern.search(model_id) for pattern in entry.patterns):
            return entry.loader()

    raise ValueError(f"No provider for: {model_id}")
```

**Why this pattern?**

- **Flexibility** - Multiple patterns can map to one provider
- **Priority** - Specific patterns can override general ones
- **Performance** - LRU cache avoids repeated lookups
- **Extensibility** - New providers just register themselves

### Strategy Pattern

Each provider is a strategy for LLM inference:

```python
# Base interface
class BaseLanguageModel(abc.ABC):
    @abc.abstractmethod
    def infer(self, batch_prompts: Sequence[str]) -> Iterator[Sequence[ScoredOutput]]:
        ...


# Gemini strategy
class GeminiLanguageModel(BaseLanguageModel):
    def infer(self, batch_prompts):
        return self._gemini_specific_inference(batch_prompts)


# OpenAI strategy
class OpenAILanguageModel(BaseLanguageModel):
    def infer(self, batch_prompts):
        return self._openai_specific_inference(batch_prompts)


# Ollama strategy
class OllamaLanguageModel(BaseLanguageModel):
    def infer(self, batch_prompts):
        return self._ollama_specific_inference(batch_prompts)
```

The `Annotator` uses whatever strategy it's given:

```python
class Annotator:
    def __init__(self, language_model: BaseLanguageModel, ...):
        self.language_model = language_model  # Any provider works

    def annotate_documents(self, documents):
        # Doesn't care which provider
        results = self.language_model.infer(prompts)
```

### Lazy Loading Pattern (PEP 562)

The main [`__init__.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/__init__.py) uses Python's `__getattr__` for lazy imports:

```python
_LAZY_MODULES = {
    "annotation": "langextract.annotation",
    "chunking": "langextract.chunking",
    "factory": "langextract.factory",
    "providers": "langextract.providers",
    "resolver": "langextract.resolver",
    # ... more modules
}


def __getattr__(name: str) -> Any:
    """Lazy load modules on first access."""
    if name in _LAZY_MODULES:
        module = importlib.import_module(_LAZY_MODULES[name])
        sys.modules[f"{__name__}.{name}"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

**Benefits:**

- `import langextract` is fast (doesn't load all submodules)
- Modules load only when accessed
- Reduces memory for users who only need part of the API

## Error Handling

LangExtract has a well-designed exception hierarchy in [`langextract/core/exceptions.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/exceptions.py):

```python
class LangExtractError(Exception):
    """Base exception for all LangExtract errors."""
    pass


class InferenceError(LangExtractError):
    """Base for inference-related errors."""
    pass


class InferenceConfigError(InferenceError):
    """Configuration errors (missing API keys, invalid model IDs)."""
    pass


class InferenceRuntimeError(InferenceError):
    """Runtime errors (API failures, network errors)."""
    pass


class InferenceOutputError(InferenceError):
    """Output errors (empty results, invalid format)."""
    pass


class FormatError(LangExtractError):
    """Format-related errors."""
    pass


class FormatParseError(FormatError):
    """Failed to parse LLM output."""
    pass
```

### Error Hierarchy Design

```mermaid
graph TB
    A[LangExtractError] --> B[InferenceError]
    A --> C[FormatError]
    A --> D[InvalidDocumentError]
    A --> E[SchemaError]
    B --> F[InferenceConfigError]
    B --> G[InferenceRuntimeError]
    B --> H[InferenceOutputError]
    C --> I[FormatParseError]
```

**Why this hierarchy?**

1. **Catch-all available** - `except LangExtractError` catches everything
2. **Granular handling** - `except InferenceConfigError` for config issues
3. **Clear semantics** - Error type tells you what went wrong

### Error Propagation Pattern

Providers wrap SDK errors with context:

```python
# From gemini.py
async def _infer_single(self, prompt: str) -> ScoredOutput:
    try:
        response = await self.client.generate_content(prompt)
        return ScoredOutput(text=response.text, score=1.0)
    except google.api_core.exceptions.GoogleAPIError as e:
        raise InferenceRuntimeError(
            f"Gemini API error for model {self.model_id}: {e}"
        ) from e
```

The `from e` preserves the original traceback for debugging.

## Configuration Management

LangExtract uses multiple configuration layers:

### Layer 1: Defaults

```python
# From extraction.py
def extract(
    text_or_documents,
    model_id: str = "gemini-2.5-flash",  # Default model
    max_char_buffer: int = 1000,          # Default chunk size
    batch_length: int = 10,               # Default batch size
    ...
):
```

### Layer 2: Environment Variables

```python
# From factory.py
def _kwargs_with_environment_defaults(model_id: str, kwargs: dict) -> dict:
    result = kwargs.copy()

    if "api_key" not in result:
        # Check provider-specific, then generic
        if "gemini" in model_id.lower():
            result["api_key"] = (
                os.getenv("GEMINI_API_KEY") or
                os.getenv("LANGEXTRACT_API_KEY")
            )

    return result
```

### Layer 3: Explicit Parameters

```python
# User overrides everything
result = lx.extract(
    text,
    model_id="gpt-4o",
    api_key="sk-explicit-key",
    max_char_buffer=2000
)
```

**Precedence:** Explicit > Environment > Default

### Immutable Configuration

Configuration objects are frozen dataclasses:

```python
@dataclasses.dataclass(slots=True, frozen=True)
class ModelConfig:
    model_id: str | None = None
    provider: str | None = None
    provider_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
```

The `frozen=True` prevents accidental modification after creation.

## Testing Approaches

LangExtract has a comprehensive test suite. Let's explore the patterns.

### Test Organization

```
tests/
├── unit tests
│   ├── chunking_test.py
│   ├── factory_test.py
│   ├── format_handler_test.py
│   └── ...
├── integration tests
│   ├── test_ollama_integration.py
│   └── provider_plugin_test.py
└── live API tests
    └── test_live_api.py
```

### Test Markers

From [`pyproject.toml`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/pyproject.toml):

```toml
[tool.pytest.ini_options]
markers = [
    "live_api: marks tests as requiring live API access",
    "requires_pip: marks tests that perform pip install/uninstall",
    "integration: marks integration tests"
]
```

This allows selective test execution:

```bash
# Run only unit tests
pytest -m "not live_api and not integration"

# Run live API tests
pytest -m live_api
```

### Mocking Pattern

Tests use context managers for mocks:

```python
# From factory_test.py
class TestFactoryEnvVars(absltest.TestCase):
    def test_gemini_api_key_from_env(self):
        with self.enter_context(
            unittest.mock.patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "test-key"}
            )
        ):
            kwargs = _kwargs_with_environment_defaults(
                "gemini-2.5-flash", {}
            )
            self.assertEqual(kwargs["api_key"], "test-key")
```

The `self.enter_context()` ensures cleanup even if tests fail.

### Parameterized Testing

```python
# From resolver_test.py
class TestResolver(parameterized.TestCase):
    @parameterized.named_parameters(
        ("exact_match", "Aspirin", "Patient takes Aspirin daily", AlignmentStatus.EXACT),
        ("fuzzy_match", "aspirin", "Patient takes Aspirin daily", AlignmentStatus.FUZZY),
        ("not_found", "Tylenol", "Patient takes Aspirin daily", AlignmentStatus.NOT_FOUND),
    )
    def test_alignment_status(self, text, source, expected_status):
        resolver = Resolver()
        extraction = Extraction(extraction_text=text, ...)
        aligned = resolver._align_single(extraction, source)
        self.assertEqual(aligned.alignment_status, expected_status)
```

This reduces test code duplication.

## Code Quality Tools

### Linting with Pylint

[`.pylintrc`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/.pylintrc) configures Google Python style:

```ini
[MESSAGES CONTROL]
disable=
    missing-module-docstring,
    too-few-public-methods,
    too-many-arguments

[FORMAT]
max-line-length=80
indent-string='  '
```

### Formatting with Pyink

From [`autoformat.sh`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/autoformat.sh):

```bash
#!/bin/bash
# Run all formatters

# Sort imports
isort langextract tests --profile google

# Format code (Google's Black fork)
pyink langextract tests --line-length 80
```

### Import Architecture Enforcement

From `pyproject.toml`:

```toml
[[tool.importlinter.contracts]]
name = "Core must not import providers"
type = "forbidden"
source_modules = ["langextract.core"]
forbidden_modules = ["langextract.providers"]
```

This enforces the layered architecture—core can't depend on providers.

### Pre-commit Hooks

From [`.pre-commit-config.yaml`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/.pre-commit-config.yaml):

```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-added-large-files

  - repo: https://github.com/pycqa/isort
    hooks:
      - id: isort
        args: ["--profile", "google"]

  - repo: https://github.com/google/pyink
    hooks:
      - id: pyink
```

Every commit gets formatted and checked automatically.

## Code Organization Strategies

### Shim Pattern for Backward Compatibility

When the API changes, shims maintain compatibility:

```python
# langextract/data.py (shim)
"""Backward compatibility shim - import from langextract.core.data."""

from langextract.core.data import *  # noqa: F401, F403

import warnings
warnings.warn(
    "langextract.data is deprecated. Use langextract.core.data instead.",
    DeprecationWarning,
    stacklevel=2
)
```

Old code keeps working while users migrate.

### Type Hints Throughout

The codebase uses comprehensive type hints:

```python
def extract(
    text_or_documents: str | Document | Sequence[Document],
    prompt_description: str | None = None,
    examples: Sequence[dict | ExampleData] | None = None,
    model_id: str = "gemini-2.5-flash",
    **kwargs: Any
) -> AnnotatedDocument | list[AnnotatedDocument]:
    ...
```

Benefits:
- IDE autocomplete
- Static type checking with pytype
- Self-documenting API

### PEP 561 Type Marker

The `py.typed` file marks the package as typed:

```
langextract/py.typed
```

This tells type checkers to use the inline annotations.

## Key Takeaways

1. **Factory Pattern centralizes creation** - One place for model instantiation, environment resolution, and schema application

2. **Registry with pattern matching** enables flexible provider resolution with priorities and caching

3. **Exception hierarchy** allows both broad and granular error handling

4. **Layered configuration** with clear precedence: Explicit > Environment > Default

5. **Immutable config objects** prevent accidental state mutations

6. **Architecture enforcement** via import-linter ensures clean dependencies

7. **Comprehensive testing** with markers for different test types and parameterized tests for coverage

8. **Automated code quality** through pre-commit hooks, linting, and formatting

## Code to Explore

To understand these patterns better:

1. [`factory.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/factory.py) - Factory pattern in action
2. [`providers/router.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/router.py) - Registry pattern
3. [`core/exceptions.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/exceptions.py) - Exception hierarchy
4. [`tests/factory_test.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/tests/factory_test.py) - Testing patterns

---

*Next: [Part 4 - Extending and Integrating LangExtract](04-extending-integrating.md)*

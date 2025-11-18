# Understanding LangExtract: Architecture and Core Concepts

**Part 1 of the LangExtract Technical Deep Dive Series**

*Analysis based on commit [5c780e4](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf)*

---

## What You'll Learn

- What LangExtract does and why it exists
- The plugin-based layered architecture and its trade-offs
- Core data structures that power the extraction pipeline
- How the provider system enables multi-LLM support

---

## Introduction

If you've ever tried to extract structured information from unstructured text using Large Language Models, you've probably encountered a frustrating problem: the LLM gives you the right information, but you can't trace it back to where it came from in the source document. You get "Patient is taking aspirin 100mg" but not *where* that information appears in the clinical note.

LangExtract solves this with **source grounding**—every extraction includes the exact character positions in the source text. This isn't just a nice-to-have; it's essential for applications requiring auditability, like healthcare documentation or legal analysis.

Let's explore how it achieves this.

## Project Overview

LangExtract is a ~10,000 line Python library that:

1. Takes unstructured text documents
2. Uses LLMs to extract structured entities
3. Aligns those extractions back to exact source positions
4. Supports multiple LLM providers (Gemini, OpenAI, Ollama)
5. Generates interactive visualizations

Here's the simplest possible example:

```python
import langextract as lx

text = "Dr. Smith prescribed Metformin 500mg twice daily for diabetes."

result = lx.extract(
    text,
    prompt_description="Extract medications with dosage and frequency",
    examples=[
        {
            "input": "Take Aspirin 100mg once daily.",
            "output": [{"medication": "Aspirin", "dosage": "100mg", "frequency": "once daily"}]
        }
    ]
)

# Each extraction has character positions
for extraction in result.extractions:
    print(f"{extraction.extraction_class}: {extraction.extraction_text}")
    print(f"  Position: {extraction.char_interval}")
```

## Architectural Pattern: Plugin-Based Layered Architecture

LangExtract uses what we might call a **plugin-based layered architecture**. Let's break down what that means and why it was chosen.

### The Layers

```mermaid
graph TB
    subgraph "API Layer"
        A1["extract()"]
        A2["visualize()"]
    end

    subgraph "Orchestration Layer"
        B1["Annotator"]
    end

    subgraph "Processing Layer"
        C1["Prompting"]
        C2["Chunking"]
        C3["Resolution"]
    end

    subgraph "Provider Layer"
        D1["BaseLanguageModel"]
        D2["Gemini"]
        D3["OpenAI"]
        D4["Ollama"]
    end

    A1 --> B1
    B1 --> C1
    B1 --> C2
    B1 --> C3
    C1 --> D1
    D1 --> D2
    D1 --> D3
    D1 --> D4
```

**Why this architecture?**

The key insight is that extraction workflows and LLM providers are **independent concerns**. You want to:

- Swap providers without changing extraction logic
- Add new providers without modifying core code
- Test providers independently

This is where the "plugin-based" part comes in. Providers register themselves via Python entry points, and the router resolves model IDs to provider classes at runtime.

### Trade-offs

Let's be explicit about what we're trading:

| We Gain | We Trade |
|---------|----------|
| Provider independence | Indirection complexity |
| Easy extensibility | Runtime discovery overhead |
| Clean separation | Multiple abstractions to understand |
| Testability | More surface area for integration bugs |

For a library focused on multi-provider support, these trade-offs make sense. If you only ever needed one provider, this would be over-engineered.

## Core Data Structures

Let's look at the key data structures in [`langextract/core/data.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/data.py):

### Extraction

The heart of LangExtract—a single extracted entity:

```python
@dataclasses.dataclass
class Extraction:
    """A single extracted entity with source grounding."""

    extraction_class: str          # Category (e.g., "medication")
    extraction_text: str           # The actual extracted text
    char_interval: CharInterval    # Source position
    alignment_status: AlignmentStatus  # How it was aligned
    attributes: dict[str, Any]     # Additional key-value pairs
```

The `char_interval` is what makes LangExtract special. It's not just "we found a medication"—it's "we found a medication at characters 45-67".

### CharInterval

A simple but crucial structure:

```python
@dataclasses.dataclass(frozen=True)
class CharInterval:
    """Character position range in source text."""
    start_pos: int  # Inclusive
    end_pos: int    # Exclusive
```

This follows Python's slice convention, so `text[start_pos:end_pos]` gives you the extracted text.

### AlignmentStatus

How did we find the text position?

```python
class AlignmentStatus(enum.Enum):
    EXACT = "exact"           # Perfect match
    FUZZY = "fuzzy"           # Similar text found
    NOT_FOUND = "not_found"   # Couldn't locate in source
    DUPLICATE = "duplicate"   # Multiple matches
    OVERLAPPING = "overlapping"  # Merged with another
```

This is important for auditing. If an extraction has `FUZZY` status, you know the LLM might have paraphrased the source.

### AnnotatedDocument

The top-level output:

```python
@dataclasses.dataclass
class AnnotatedDocument:
    """Document with its extractions."""
    document: Document
    extractions: list[Extraction]
    metadata: dict[str, Any]
```

## The Provider System

One of LangExtract's most elegant subsystems is how it handles multiple LLM providers. Let's trace through how a model ID becomes a working provider.

### Provider Registration

Providers register themselves in [`langextract/providers/router.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/router.py):

```python
@functools.lru_cache(maxsize=128)
def resolve(model_id: str) -> type[BaseLanguageModel]:
    """Resolve a model ID to its provider class."""
    sorted_entries = sorted(_entries, key=lambda e: e.priority, reverse=True)
    for entry in sorted_entries:
        if any(pattern.search(model_id) for pattern in entry.patterns):
            return entry.loader()
    raise ValueError(f"No provider found for model: {model_id}")
```

The patterns are regex-based. From [`langextract/providers/patterns.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/patterns.py):

```python
GEMINI_PATTERNS = [re.compile(r'^gemini')]
OPENAI_PATTERNS = [re.compile(r'^gpt-4'), re.compile(r'^gpt-5')]
```

So `gemini-2.5-flash` matches the Gemini pattern and routes to `GeminiLanguageModel`.

### BaseLanguageModel

All providers inherit from this abstract base class in [`langextract/core/base_model.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/base_model.py):

```python
class BaseLanguageModel(abc.ABC):
    """Abstract base for language model providers."""

    @abc.abstractmethod
    def infer(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> Iterator[Sequence[ScoredOutput]]:
        """Perform inference on a batch of prompts."""
        ...

    def parse_output(self, output: str) -> Any:
        """Parse raw output into structured data."""
        ...

    def apply_schema(self, schema: BaseSchema) -> None:
        """Apply structured output constraints."""
        self._schema = schema
```

This contract ensures all providers can be used interchangeably.

### Why Plugin Architecture?

The alternative would be hardcoding providers:

```python
# Not how LangExtract does it
if model_id.startswith("gemini"):
    return GeminiProvider(...)
elif model_id.startswith("gpt"):
    return OpenAIProvider(...)
```

The plugin approach via entry points means you can:

1. Install a third-party provider: `pip install langextract-anthropic`
2. Use it immediately: `lx.extract(text, model_id="claude-3-opus")`

No code changes to LangExtract core.

## Configuration Management

LangExtract uses a layered configuration approach:

### Environment Variables

API keys are resolved in order:
1. Explicit `api_key` parameter
2. Provider-specific env var (`GEMINI_API_KEY`)
3. Generic env var (`LANGEXTRACT_API_KEY`)

This happens in [`langextract/factory.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/factory.py):

```python
def _kwargs_with_environment_defaults(model_id: str, kwargs: dict) -> dict:
    """Inject environment variable defaults into kwargs."""
    result = kwargs.copy()

    if "api_key" not in result:
        if "gemini" in model_id.lower():
            result["api_key"] = os.getenv("GEMINI_API_KEY") or os.getenv("LANGEXTRACT_API_KEY")
        elif any(p in model_id.lower() for p in ["gpt", "openai"]):
            result["api_key"] = os.getenv("OPENAI_API_KEY") or os.getenv("LANGEXTRACT_API_KEY")

    return result
```

### ModelConfig

A frozen dataclass for model configuration:

```python
@dataclasses.dataclass(slots=True, frozen=True)
class ModelConfig:
    model_id: str | None = None
    provider: str | None = None
    provider_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
```

The `frozen=True` is intentional—configuration should be immutable once created.

## Architectural Constraints

LangExtract enforces clean boundaries using `import-linter`. From [`pyproject.toml`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/pyproject.toml):

```toml
[[tool.importlinter.contracts]]
name = "Core must not import providers"
source_modules = ["langextract.core"]
forbidden_modules = ["langextract.providers"]

[[tool.importlinter.contracts]]
name = "Core must not import high-level modules"
source_modules = ["langextract.core"]
forbidden_modules = [
    "langextract.annotation",
    "langextract.chunking",
    "langextract.prompting",
    "langextract.resolver"
]
```

This prevents circular dependencies and ensures the core package remains foundational.

## Does the Architecture Fit the Problem?

Let's evaluate:

**Problem Domain:** Multi-provider LLM extraction with source grounding

**Architecture Fit:**

✅ **Multiple providers** - Plugin system handles this elegantly
✅ **Source grounding** - CharInterval flows through all layers
✅ **Extensibility** - New providers don't touch core code
✅ **Testability** - Each layer can be tested independently

⚠️ **Complexity** - Multiple abstractions to understand
⚠️ **Indirection** - Debugging requires tracing through layers

For the problem it solves, the architecture is well-suited. The complexity is justified by the extensibility requirements.

## Key Takeaways

1. **LangExtract's superpower is source grounding**—every extraction maps back to exact character positions in the source text.

2. **The plugin-based architecture** trades complexity for extensibility, enabling third-party providers without core changes.

3. **Core data structures are simple and immutable**—Extraction, CharInterval, and AnnotatedDocument are easy to understand and use.

4. **Provider resolution is pattern-based**—regex patterns match model IDs to provider classes.

5. **Architectural constraints are enforced**—import-linter prevents the kind of circular dependencies that plague many projects.

## Next Steps

In Part 2, we'll follow data through the complete extraction pipeline, understanding how text becomes grounded extractions through chunking, prompting, inference, and resolution.

---

## Code References

- Main API: [`langextract/extraction.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/extraction.py)
- Core data structures: [`langextract/core/data.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/data.py)
- Provider router: [`langextract/providers/router.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/router.py)
- Base model: [`langextract/core/base_model.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/base_model.py)
- Factory: [`langextract/factory.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/factory.py)

---

*Next: [Part 2 - Deep Dive into the Extraction Pipeline](02-deep-dive-extraction-pipeline.md)*

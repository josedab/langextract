# Extending and Integrating LangExtract

**Part 4 of the LangExtract Technical Deep Dive Series**

*Analysis based on commit [5c780e4](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf)*

---

## What You'll Learn

- How to create custom LLM providers
- The plugin architecture for third-party providers
- Schema customization for specific use cases
- Real-world integration patterns

---

## Introduction

LangExtract's architecture is designed for extension. Whether you need a custom LLM provider, specialized schemas, or integration with existing systems, the library provides clear extension points. Let's explore how to use them.

## Creating Custom Providers

### The Provider Contract

Every provider must implement [`BaseLanguageModel`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/base_model.py):

```python
from abc import ABC, abstractmethod
from typing import Iterator, Sequence
from langextract.core.types import ScoredOutput

class BaseLanguageModel(ABC):
    """Abstract base class for language model providers."""

    def __init__(self, constraint=None, **kwargs):
        self._schema = None
        self._fence_output = None

    @abstractmethod
    def infer(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> Iterator[Sequence[ScoredOutput]]:
        """Perform inference on a batch of prompts."""
        ...

    def parse_output(self, output: str) -> Any:
        """Parse raw output into structured data."""
        return output

    def apply_schema(self, schema) -> None:
        """Apply structured output constraints."""
        self._schema = schema

    def get_schema_class(self):
        """Return the schema class for this provider."""
        return None

    @property
    def requires_fence_output(self) -> bool:
        """Whether output should be in code fences."""
        if self._fence_output is not None:
            return self._fence_output
        if self._schema:
            return self._schema.requires_raw_output
        return True
```

### Example: Custom Provider for Anthropic

Let's create a provider for Anthropic's Claude:

```python
# my_provider.py
import os
from typing import Iterator, Sequence

from anthropic import Anthropic

from langextract.core.base_model import BaseLanguageModel
from langextract.core.types import ScoredOutput


class AnthropicLanguageModel(BaseLanguageModel):
    """Anthropic Claude provider for LangExtract."""

    def __init__(
        self,
        model_id: str = "claude-3-opus-20240229",
        api_key: str | None = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = Anthropic(api_key=self.api_key)

    def infer(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> Iterator[Sequence[ScoredOutput]]:
        """Perform inference on prompts."""
        for prompt in batch_prompts:
            response = self.client.messages.create(
                model=self.model_id,
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}]
            )
            text = response.content[0].text
            yield [ScoredOutput(text=text, score=1.0)]

    def get_schema_class(self):
        """Claude doesn't have native schema support yet."""
        return None

    @property
    def requires_fence_output(self) -> bool:
        """Claude should use fenced output."""
        return True
```

### Using the Custom Provider

You can use it directly:

```python
from my_provider import AnthropicLanguageModel

model = AnthropicLanguageModel(
    model_id="claude-3-opus-20240229",
    api_key="sk-ant-..."
)

# Pass to extract via the model parameter
result = lx.extract(
    text,
    prompt_description="Extract entities",
    model=model
)
```

## The Plugin Architecture

For distributable providers, use Python entry points.

### Creating a Plugin Package

Structure your package:

```
langextract-anthropic/
├── pyproject.toml
├── langextract_anthropic/
│   ├── __init__.py
│   └── provider.py
```

### Entry Point Configuration

In `pyproject.toml`:

```toml
[project]
name = "langextract-anthropic"
version = "1.0.0"
dependencies = [
    "langextract>=1.1.0",
    "anthropic>=0.21.0"
]

[project.entry-points."langextract.providers"]
anthropic = "langextract_anthropic.provider:AnthropicLanguageModel"
```

### Plugin Registration

Add pattern registration in your provider:

```python
# langextract_anthropic/provider.py
from langextract.providers.router import register

@register(r'^claude', priority=10)
class AnthropicLanguageModel(BaseLanguageModel):
    ...
```

Now after `pip install langextract-anthropic`:

```python
# Just works!
result = lx.extract(text, model_id="claude-3-opus-20240229")
```

### How Plugin Discovery Works

From [`langextract/providers/__init__.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/__init__.py):

```python
def load_plugins_once() -> None:
    """Load provider plugins from installed packages."""
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True

    # Discover entry points
    eps = importlib.metadata.entry_points()
    provider_eps = eps.select(group="langextract.providers")

    for entry_point in provider_eps:
        try:
            # Load the provider class
            provider_class = entry_point.load()
            logging.info(f"Loaded provider: {entry_point.name}")
        except Exception as e:
            logging.warning(f"Failed to load {entry_point.name}: {e}")
```

Plugins are discovered automatically on first provider resolution.

## Schema Customization

Schemas enforce structured output from LLMs that support it.

### Creating Custom Schemas

Inherit from [`BaseSchema`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/schema.py):

```python
from langextract.core.schema import BaseSchema
from langextract.core.data import ExampleData


class CustomSchema(BaseSchema):
    """Custom schema for specific extraction format."""

    def __init__(self, fields: list[str]):
        self.fields = fields

    @classmethod
    def from_examples(
        cls,
        examples_data: Sequence[ExampleData]
    ) -> "CustomSchema":
        """Build schema from example outputs."""
        if not examples_data:
            return cls(fields=[])

        # Infer fields from first example
        first_output = examples_data[0].output
        if isinstance(first_output, list) and first_output:
            fields = list(first_output[0].keys())
        else:
            fields = []

        return cls(fields=fields)

    def to_provider_config(self) -> dict:
        """Convert to provider-specific configuration."""
        # For Gemini-like providers
        return {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    field: {"type": "string"}
                    for field in self.fields
                },
                "required": self.fields
            }
        }

    @property
    def requires_raw_output(self) -> bool:
        """Whether to use fenced output."""
        return False  # Schema constraint handles structure
```

### Using Custom Schemas

```python
# Create provider with custom schema
class MyProvider(BaseLanguageModel):
    def get_schema_class(self):
        return CustomSchema
```

## Integration Patterns

### Pattern 1: Batch Processing Pipeline

For large document sets:

```python
import langextract as lx
from pathlib import Path


def process_document_batch(
    input_dir: Path,
    output_dir: Path,
    batch_size: int = 100
):
    """Process documents in batches for efficiency."""

    # Collect documents
    docs = []
    for file_path in input_dir.glob("*.txt"):
        docs.append(lx.Document(
            id=file_path.stem,
            text=file_path.read_text(),
            source=str(file_path)
        ))

    # Process in batches
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]

        results = lx.extract(
            batch,
            prompt_description="Extract medical entities",
            examples=[...],
            batch_length=10,
            max_workers=10
        )

        # Save results
        for result in results:
            output_path = output_dir / f"{result.document.id}.json"
            lx.io.save_annotated_documents([result], output_path)
```

### Pattern 2: Streaming Results

For real-time feedback:

```python
def stream_extractions(documents, **kwargs):
    """Yield extractions as they complete."""
    for doc in documents:
        result = lx.extract(doc, **kwargs)
        yield result  # Process immediately

        # Could also: publish to queue, write to DB, etc.


# Usage
for result in stream_extractions(docs, prompt_description="..."):
    print(f"Completed: {result.document.id}")
    process_result(result)
```

### Pattern 3: Multi-Model Ensemble

Combine results from multiple models:

```python
def ensemble_extract(text, prompt_description, examples):
    """Extract using multiple models and merge results."""

    models = ["gemini-2.5-flash", "gpt-4o"]
    all_extractions = []

    for model_id in models:
        result = lx.extract(
            text,
            prompt_description=prompt_description,
            examples=examples,
            model_id=model_id
        )
        all_extractions.extend(result.extractions)

    # Deduplicate by character position
    unique = deduplicate_extractions(all_extractions)

    return lx.AnnotatedDocument(
        document=result.document,
        extractions=unique
    )


def deduplicate_extractions(extractions):
    """Remove duplicates based on position overlap."""
    seen = set()
    unique = []

    for ext in extractions:
        key = (ext.char_interval.start_pos, ext.char_interval.end_pos)
        if key not in seen:
            seen.add(key)
            unique.append(ext)

    return unique
```

### Pattern 4: Caching for Development

Avoid repeated API calls during development:

```python
import hashlib
import json
from pathlib import Path


class CachingProvider(BaseLanguageModel):
    """Wrapper that caches inference results."""

    def __init__(self, provider: BaseLanguageModel, cache_dir: Path):
        self.provider = provider
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(exist_ok=True)

    def infer(self, batch_prompts, **kwargs):
        results = []

        for prompt in batch_prompts:
            # Check cache
            cache_key = hashlib.md5(prompt.encode()).hexdigest()
            cache_path = self.cache_dir / f"{cache_key}.json"

            if cache_path.exists():
                cached = json.loads(cache_path.read_text())
                results.append([ScoredOutput(**cached)])
            else:
                # Call actual provider
                result = list(self.provider.infer([prompt], **kwargs))[0]
                # Cache result
                cache_path.write_text(json.dumps({
                    "text": result[0].text,
                    "score": result[0].score
                }))
                results.append(result)

        yield from [[r] for r in results]
```

### Pattern 5: Vertex AI Batch API

For cost-optimized bulk processing:

```python
# Use Vertex AI Batch API for 50% cost savings
result = lx.extract(
    documents,
    prompt_description="Extract entities",
    model_id="gemini-2.5-flash",
    language_model_params={
        "vertexai": True,
        "project": "my-project",
        "location": "us-central1",
        "batch": {
            "enabled": True,
            "gcs_bucket": "my-bucket"
        }
    }
)
```

The batch API processes asynchronously with results stored in GCS.

## API Design for Integrations

### RESTful API Wrapper

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import langextract as lx

app = FastAPI()


class ExtractionRequest(BaseModel):
    text: str
    prompt_description: str
    examples: list[dict]


class ExtractionResponse(BaseModel):
    document_id: str
    extractions: list[dict]


@app.post("/extract", response_model=ExtractionResponse)
async def extract(request: ExtractionRequest):
    try:
        result = lx.extract(
            request.text,
            prompt_description=request.prompt_description,
            examples=request.examples
        )
        return ExtractionResponse(
            document_id=result.document.id,
            extractions=[
                {
                    "class": e.extraction_class,
                    "text": e.extraction_text,
                    "start": e.char_interval.start_pos,
                    "end": e.char_interval.end_pos
                }
                for e in result.extractions
            ]
        )
    except lx.LangExtractError as e:
        raise HTTPException(status_code=400, detail=str(e))
```

### Queue-Based Processing

```python
import redis
from rq import Queue

redis_conn = redis.Redis()
queue = Queue(connection=redis_conn)


def extract_job(text, prompt_description, examples):
    """Job function for queue workers."""
    return lx.extract(text, prompt_description=prompt_description, examples=examples)


# Enqueue job
job = queue.enqueue(
    extract_job,
    text,
    prompt_description="Extract medications",
    examples=[...]
)

# Get result
result = job.result
```

## Common Use Cases

### Healthcare: Clinical Note Extraction

```python
result = lx.extract(
    clinical_note,
    prompt_description="""
    Extract all medications mentioned, including:
    - Drug name
    - Dosage (e.g., 500mg)
    - Frequency (e.g., twice daily)
    - Route (e.g., oral, IV)
    - Indication (condition being treated)
    """,
    examples=[
        {
            "input": "Patient prescribed Metformin 500mg PO BID for diabetes.",
            "output": [{
                "drug_name": "Metformin",
                "dosage": "500mg",
                "frequency": "BID",
                "route": "PO",
                "indication": "diabetes"
            }]
        }
    ]
)
```

### Legal: Contract Clause Extraction

```python
result = lx.extract(
    contract_text,
    prompt_description="""
    Extract key contract clauses, including:
    - Clause type (termination, liability, etc.)
    - Parties involved
    - Key terms or conditions
    - Dates or deadlines
    """,
    examples=[
        {
            "input": "Either party may terminate this agreement with 30 days written notice.",
            "output": [{
                "clause_type": "termination",
                "parties": "either party",
                "key_terms": "30 days written notice"
            }]
        }
    ]
)
```

### Research: Paper Analysis

```python
result = lx.extract(
    paper_abstract,
    prompt_description="""
    Extract research methodology details:
    - Study type (RCT, cohort, etc.)
    - Sample size
    - Primary outcome measures
    - Statistical methods used
    """,
    examples=[...]
)
```

## Key Takeaways

1. **Custom providers** implement `BaseLanguageModel` with `infer()` as the core method

2. **Plugin architecture** uses Python entry points for discoverable third-party providers

3. **Schema customization** enables provider-specific structured output constraints

4. **Integration patterns** include batching, streaming, ensemble, and caching approaches

5. **API wrappers** can expose LangExtract via REST, queues, or other interfaces

6. **Domain-specific examples** are crucial for few-shot learning effectiveness

## Code to Explore

- [`examples/custom_provider_plugin/`](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf/examples/custom_provider_plugin) - Complete plugin example
- [`providers/gemini.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/gemini.py) - Reference provider implementation
- [`providers/schemas/gemini.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/schemas/gemini.py) - Schema implementation
- [`docs/examples/`](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf/docs/examples) - Real-world usage examples

---

*Next: [Part 5 - Performance Analysis and Optimization](05-performance-analysis.md)*

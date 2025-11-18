# Async API Example

LangExtract provides native async/await support for efficient concurrent processing and better integration with async frameworks like FastAPI and aiohttp.

## Basic Async Usage

```python
import asyncio
import langextract as lx
from langextract.data import ExampleData, Extraction

# Define example for few-shot learning
example = ExampleData(
    text="Marie Curie was a pioneering physicist and chemist.",
    extractions=[
        Extraction(
            extraction_class="person",
            extraction_text="Marie Curie",
            attributes={"name": "Marie Curie", "field": "physics and chemistry"}
        )
    ]
)

async def main():
    # Use async extraction
    result = await lx.extract_async(
        text_or_documents="Isaac Asimov was a prolific science fiction writer.",
        prompt_description="Extract the person's name and field",
        examples=[example],
        api_key="your-api-key",
    )

    for extraction in result.extractions:
        print(f"Found: {extraction.extraction_text}")

# Run the async function
asyncio.run(main())
```

## FastAPI Integration

```python
from fastapi import FastAPI
from pydantic import BaseModel
import langextract as lx
from langextract.data import ExampleData, Extraction

app = FastAPI()

# Pre-define example
example = ExampleData(
    text="Marie Curie was a pioneering physicist and chemist.",
    extractions=[
        Extraction(
            extraction_class="person",
            extraction_text="Marie Curie",
        )
    ]
)

class ExtractionRequest(BaseModel):
    text: str
    prompt: str

@app.post("/extract")
async def extract_endpoint(request: ExtractionRequest):
    result = await lx.extract_async(
        request.text,
        prompt_description=request.prompt,
        examples=[example],
    )
    return {"extractions": [e.to_dict() for e in result.extractions]}
```

## Concurrent Processing

Process multiple documents concurrently for better throughput:

```python
import asyncio
import langextract as lx
from langextract.data import Document

async def process_documents(documents: list[str], examples, prompt):
    """Process multiple documents concurrently."""

    tasks = [
        lx.extract_async(
            doc,
            prompt_description=prompt,
            examples=examples,
        )
        for doc in documents
    ]

    # Wait for all to complete
    results = await asyncio.gather(*tasks)
    return results


async def process_as_completed(documents: list[str], examples, prompt):
    """Process documents and handle results as they complete."""

    tasks = [
        lx.extract_async(
            doc,
            prompt_description=prompt,
            examples=examples,
        )
        for doc in documents
    ]

    results = []
    for coro in asyncio.as_completed(tasks):
        result = await coro
        results.append(result)
        print(f"Completed extraction with {len(result.extractions)} extractions")

    return results
```

## Timeout and Cancellation

The async API supports native cancellation and timeout:

```python
import asyncio
import langextract as lx

async def extract_with_timeout(text, examples, timeout_seconds=30):
    """Extract with timeout support."""
    try:
        async with asyncio.timeout(timeout_seconds):
            return await lx.extract_async(
                text,
                prompt_description="Extract entities",
                examples=examples,
            )
    except asyncio.TimeoutError:
        print(f"Extraction timed out after {timeout_seconds}s")
        return None


async def cancellable_extraction(text, examples):
    """Extraction that can be cancelled."""
    task = asyncio.create_task(
        lx.extract_async(
            text,
            prompt_description="Extract entities",
            examples=examples,
        )
    )

    # Can cancel the task if needed
    # task.cancel()

    try:
        return await task
    except asyncio.CancelledError:
        print("Extraction was cancelled")
        return None
```

## Provider-Specific Async

All built-in providers support native async:

### Gemini (Native Async)

```python
from langextract.providers.gemini import GeminiLanguageModel

model = GeminiLanguageModel(
    model_id="gemini-2.5-flash",
    api_key="your-api-key",
)

async def use_gemini_async():
    async for output in model.infer_async(["Your prompt here"]):
        print(output[0].output)
```

### OpenAI (Native Async)

```python
from langextract.providers.openai import OpenAILanguageModel

model = OpenAILanguageModel(
    model_id="gpt-4o-mini",
    api_key="your-api-key",
)

async def use_openai_async():
    async for output in model.infer_async(["Your prompt here"]):
        print(output[0].output)
```

### Ollama (aiohttp-based Async)

```python
from langextract.providers.ollama import OllamaLanguageModel

model = OllamaLanguageModel(
    model_id="gemma2:2b",
)

async def use_ollama_async():
    async for output in model.infer_async(["Your prompt here"]):
        print(output[0].output)
```

## Performance Comparison

The async API provides significant throughput improvements for concurrent extractions:

```python
import asyncio
import time
import langextract as lx

documents = ["doc1", "doc2", "doc3", "doc4", "doc5"]
examples = [...]  # Your examples

# Sync approach (sequential)
def sync_extract():
    start = time.time()
    results = [
        lx.extract(doc, examples=examples, prompt_description="Extract")
        for doc in documents
    ]
    print(f"Sync: {time.time() - start:.2f}s")
    return results

# Async approach (concurrent)
async def async_extract():
    start = time.time()
    tasks = [
        lx.extract_async(doc, examples=examples, prompt_description="Extract")
        for doc in documents
    ]
    results = await asyncio.gather(*tasks)
    print(f"Async: {time.time() - start:.2f}s")
    return results

# Expected: Async is significantly faster for multiple documents
```

## Backwards Compatibility

The sync API remains fully supported and unchanged:

```python
# Old code still works exactly the same
result = lx.extract(text, examples=examples, prompt_description="Extract")

# New async code for new use cases
result = await lx.extract_async(text, examples=examples, prompt_description="Extract")
```

## Migration Guide

To migrate existing code to async:

1. Change `lx.extract()` to `await lx.extract_async()`
2. Wrap in `async def` function
3. Run with `asyncio.run()` or within an async context

```python
# Before
result = lx.extract(text, ...)

# After
async def main():
    result = await lx.extract_async(text, ...)
    return result

result = asyncio.run(main())
```

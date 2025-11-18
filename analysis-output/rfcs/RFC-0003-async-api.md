# RFC-0003: Native Async API Support

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Commit Reference:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

---

## Summary

Add native async/await support to LangExtract's API, enabling efficient concurrent processing and better integration with async Python frameworks like FastAPI and aiohttp.

## Motivation

### Problem Statement

The current API is synchronous, which means:
1. Blocking calls waste resources while waiting for LLM responses
2. Integration with async frameworks requires thread pools
3. No way to cancel in-flight requests
4. Can't use async context managers for resource management

### Current State

```python
# Current sync API
result = lx.extract(text, ...)  # Blocks until complete

# Workaround for async
async def extract_async(text):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lx.extract, text)
```

### Expected Benefit

Native async API:
- Better resource utilization (no blocking threads)
- Native cancellation support
- Cleaner integration with async frameworks
- Foundation for streaming responses

## Detailed Design

### Async API Surface

```python
# New async API
import langextract as lx

async def main():
    # Async extraction
    result = await lx.extract_async(
        text,
        prompt_description="...",
        examples=[...]
    )

    # Async context manager for resources
    async with lx.create_model_async("gemini-2.5-flash") as model:
        result = await model.extract(text, ...)

    # Concurrent extractions
    tasks = [
        lx.extract_async(doc, ...)
        for doc in documents
    ]
    results = await asyncio.gather(*tasks)
```

### BaseLanguageModel Async Methods

```python
# langextract/core/base_model.py

class BaseLanguageModel(ABC):
    # Existing sync method
    @abstractmethod
    def infer(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> Iterator[Sequence[ScoredOutput]]:
        ...

    # New async method
    @abstractmethod
    async def infer_async(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> AsyncIterator[Sequence[ScoredOutput]]:
        ...

    # Default implementation using sync
    async def infer_async(self, batch_prompts, **kwargs):
        """Default async implementation wrapping sync."""
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: list(self.infer(batch_prompts, **kwargs))
        )
        for item in result:
            yield item
```

### Gemini Provider Async Implementation

```python
# langextract/providers/gemini.py

class GeminiLanguageModel(BaseLanguageModel):
    async def infer_async(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> AsyncIterator[Sequence[ScoredOutput]]:
        """Native async inference using google-genai."""

        async with aiohttp.ClientSession() as session:
            tasks = [
                self._infer_single_async(prompt, session, **kwargs)
                for prompt in batch_prompts
            ]

            # Process as completed for better responsiveness
            for coro in asyncio.as_completed(tasks):
                result = await coro
                yield [result]

    async def _infer_single_async(
        self,
        prompt: str,
        session: aiohttp.ClientSession,
        **kwargs
    ) -> ScoredOutput:
        """Single prompt async inference."""
        try:
            response = await self.client.generate_content_async(
                prompt,
                generation_config=self._get_generation_config(**kwargs)
            )
            return ScoredOutput(text=response.text, score=1.0)
        except Exception as e:
            raise InferenceRuntimeError(f"Async inference failed: {e}") from e
```

### Async Extract Function

```python
# langextract/extraction.py

async def extract_async(
    text_or_documents: str | Document | Sequence[Document],
    prompt_description: str | None = None,
    examples: Sequence[dict | ExampleData] | None = None,
    model_id: str = "gemini-2.5-flash",
    **kwargs
) -> AnnotatedDocument | list[AnnotatedDocument]:
    """Async version of extract()."""

    # Same setup as sync
    documents = _normalize_input(text_or_documents)
    model = create_model_from_id(model_id, **kwargs)

    # Use async annotator
    annotator = Annotator(model, ...)
    results = await annotator.annotate_documents_async(documents)

    return results[0] if len(results) == 1 else results


# Keep sync version for backwards compatibility
def extract(
    text_or_documents,
    **kwargs
) -> AnnotatedDocument | list[AnnotatedDocument]:
    """Sync version of extract()."""
    return asyncio.run(extract_async(text_or_documents, **kwargs))
```

### Async Annotator

```python
# langextract/annotation.py

class Annotator:
    async def annotate_documents_async(
        self,
        documents: list[Document],
        **kwargs
    ) -> list[AnnotatedDocument]:
        """Async document annotation."""

        # Create chunks
        all_chunks = []
        for doc in documents:
            chunks = list(ChunkIterator(doc, **kwargs))
            all_chunks.extend(chunks)

        # Build prompts
        prompts = [self.prompt_template.render(chunk.text) for chunk in all_chunks]

        # Async inference
        results = []
        async for batch_result in self.language_model.infer_async(prompts):
            results.extend(batch_result)

        # Process results (can also be async if needed)
        return self._process_results(all_chunks, results)
```

### Cancellation Support

```python
async def extract_with_timeout(text, timeout_seconds=30):
    """Extract with timeout/cancellation support."""
    try:
        async with asyncio.timeout(timeout_seconds):
            return await lx.extract_async(text, ...)
    except asyncio.TimeoutError:
        logging.warning(f"Extraction timed out after {timeout_seconds}s")
        return None
```

## Example Usage

### FastAPI Integration

```python
from fastapi import FastAPI
import langextract as lx

app = FastAPI()

@app.post("/extract")
async def extract_endpoint(request: ExtractionRequest):
    result = await lx.extract_async(
        request.text,
        prompt_description=request.prompt,
        examples=request.examples
    )
    return {"extractions": [e.to_dict() for e in result.extractions]}
```

### Concurrent Processing

```python
async def process_batch(documents: list[Document]):
    """Process documents concurrently."""
    tasks = [
        lx.extract_async(doc, prompt_description="...")
        for doc in documents
    ]

    results = []
    for coro in asyncio.as_completed(tasks):
        result = await coro
        results.append(result)
        print(f"Completed {result.document.id}")

    return results
```

### Async Context Manager

```python
async def with_resource_management():
    """Use async context manager for cleanup."""
    async with lx.create_model_async("gemini-2.5-flash") as model:
        for doc in documents:
            result = await model.extract(doc, ...)
            yield result
    # Model resources cleaned up
```

## Implementation Plan

### Phase 1: Core Async Infrastructure (5 days)
1. Add `infer_async` to `BaseLanguageModel`
2. Implement async methods in Gemini provider
3. Create `extract_async` function
4. Add async annotator methods

### Phase 2: Provider Updates (3 days)
1. Async implementation for OpenAI provider
2. Async implementation for Ollama provider
3. Async batch API support

### Phase 3: Testing (4 days)
1. Unit tests for async methods
2. Integration tests with async frameworks
3. Cancellation tests
4. Performance benchmarks

### Phase 4: Documentation (3 days)
1. API documentation for async methods
2. Migration guide
3. Examples with FastAPI, aiohttp
4. Performance comparison guide

### Total Effort: 15 dev-days

## Backwards Compatibility

**Fully backwards compatible.** The sync API remains unchanged.

```python
# Old code still works
result = lx.extract(text, ...)

# New async code
result = await lx.extract_async(text, ...)
```

### Migration Path

1. Continue using sync API (no changes needed)
2. Optionally adopt async API for new code
3. Gradual migration as needed

## Alternatives Considered

### 1. Async-Only API

**Rejected.** Would break all existing code. Sync API is simpler for scripts.

### 2. Async via Threads Only

**Rejected.** True async is more efficient and enables cancellation.

### 3. Separate Async Package

**Rejected.** Maintenance burden of two packages.

## Open Questions

1. **Should sync API internally use async?**
   - Pro: Single implementation
   - Con: Async overhead for simple cases

2. **How to handle providers without async support?**
   - Option 1: Wrap in run_in_executor
   - Option 2: Require async implementation

3. **Should we add async streaming?**
   - Would enable real-time extraction output
   - Adds complexity

4. **Async caching integration?**
   - Need async cache backends (aioredis)

## Success Criteria

- [ ] `extract_async` function available
- [ ] All built-in providers have async implementations
- [ ] <5% performance overhead vs sync for single extractions
- [ ] >50% throughput improvement for concurrent extractions
- [ ] Cancellation works correctly
- [ ] No breaking changes to sync API
- [ ] Examples for FastAPI, aiohttp integration

## Stakeholder Approvals

- [ ] Core maintainers
- [ ] Provider maintainers (async impl)
- [ ] Documentation team
- [ ] Performance review

## Rollback Strategy

If issues arise:
1. Mark async methods as experimental
2. Document limitations
3. Revert to sync-only in next release if needed

Async API is additive, so rollback doesn't break existing users.

---

*RFC-0003 | Strategic | ~15 dev-days*

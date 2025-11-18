# RFC-0005: Streaming Extraction Output

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Commit Reference:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

---

## Summary

Add streaming output support to LangExtract, enabling real-time extraction results as chunks complete processing, improving user experience for long documents.

## Motivation

### Problem Statement

Current extraction is batch-only:

```python
# Blocks until ALL chunks complete
result = lx.extract(long_document, ...)  # May take 30+ seconds
```

For long documents:
- No feedback during processing
- All-or-nothing completion
- Poor UX in interactive applications
- Can't process partial results

### Expected Benefit

With streaming:
- Real-time progress feedback
- Process results as they arrive
- Better UX in web applications
- Reduced perceived latency

## Detailed Design

### Streaming API

```python
# langextract/extraction.py

def extract_stream(
    text_or_documents: str | Document | Sequence[Document],
    prompt_description: str | None = None,
    examples: Sequence[dict | ExampleData] | None = None,
    model_id: str = "gemini-2.5-flash",
    **kwargs
) -> Iterator[ExtractionEvent]:
    """Stream extraction results as they complete."""
    ...


async def extract_stream_async(
    text_or_documents: str | Document | Sequence[Document],
    **kwargs
) -> AsyncIterator[ExtractionEvent]:
    """Async streaming extraction."""
    ...
```

### Event Types

```python
# langextract/core/events.py

from dataclasses import dataclass
from typing import Literal

@dataclass
class ExtractionEvent:
    """Base event for streaming extraction."""
    event_type: str
    timestamp: float


@dataclass
class StartEvent(ExtractionEvent):
    """Extraction started."""
    event_type: Literal["start"] = "start"
    total_chunks: int
    document_id: str


@dataclass
class ChunkCompleteEvent(ExtractionEvent):
    """Single chunk completed."""
    event_type: Literal["chunk_complete"] = "chunk_complete"
    chunk_index: int
    total_chunks: int
    extractions: list[Extraction]
    document_id: str


@dataclass
class ProgressEvent(ExtractionEvent):
    """Progress update."""
    event_type: Literal["progress"] = "progress"
    completed: int
    total: int
    percent: float


@dataclass
class CompleteEvent(ExtractionEvent):
    """Extraction completed."""
    event_type: Literal["complete"] = "complete"
    document: AnnotatedDocument


@dataclass
class ErrorEvent(ExtractionEvent):
    """Error occurred."""
    event_type: Literal["error"] = "error"
    error: str
    chunk_index: int | None = None
```

### Streaming Implementation

```python
# langextract/annotation.py

class Annotator:
    def annotate_documents_stream(
        self,
        documents: list[Document],
        **kwargs
    ) -> Iterator[ExtractionEvent]:
        """Stream extraction events."""

        for doc in documents:
            chunks = list(ChunkIterator(doc, **kwargs))
            total_chunks = len(chunks)

            yield StartEvent(
                timestamp=time.time(),
                total_chunks=total_chunks,
                document_id=doc.id
            )

            all_extractions = []

            for i, chunk in enumerate(chunks):
                prompt = self.prompt_template.render(chunk.text)

                # Inference
                result = next(self.language_model.infer([prompt]))
                extractions = self._resolve_chunk(chunk, result[0])
                all_extractions.extend(extractions)

                yield ChunkCompleteEvent(
                    timestamp=time.time(),
                    chunk_index=i,
                    total_chunks=total_chunks,
                    extractions=extractions,
                    document_id=doc.id
                )

                yield ProgressEvent(
                    timestamp=time.time(),
                    completed=i + 1,
                    total=total_chunks,
                    percent=(i + 1) / total_chunks * 100
                )

            # Final document
            annotated_doc = AnnotatedDocument(
                document=doc,
                extractions=all_extractions
            )

            yield CompleteEvent(
                timestamp=time.time(),
                document=annotated_doc
            )
```

## Example Usage

### Basic Streaming

```python
import langextract as lx

for event in lx.extract_stream(long_document, prompt_description="..."):
    match event.event_type:
        case "start":
            print(f"Starting: {event.total_chunks} chunks")
        case "chunk_complete":
            print(f"Chunk {event.chunk_index}: {len(event.extractions)} extractions")
        case "progress":
            print(f"Progress: {event.percent:.1f}%")
        case "complete":
            print(f"Done! {len(event.document.extractions)} total")
```

### FastAPI Server-Sent Events

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import langextract as lx
import json

app = FastAPI()

@app.post("/extract/stream")
async def stream_extract(request: ExtractionRequest):
    async def event_generator():
        async for event in lx.extract_stream_async(
            request.text,
            prompt_description=request.prompt
        ):
            data = json.dumps(event.to_dict())
            yield f"data: {data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )
```

### Progressive UI Update

```python
# Streamlit example
import streamlit as st
import langextract as lx

progress_bar = st.progress(0)
results_container = st.container()

for event in lx.extract_stream(document, ...):
    if event.event_type == "progress":
        progress_bar.progress(event.percent / 100)

    elif event.event_type == "chunk_complete":
        with results_container:
            for ext in event.extractions:
                st.write(f"Found: {ext.extraction_text}")

    elif event.event_type == "complete":
        st.success(f"Complete! {len(event.document.extractions)} extractions")
```

### Collecting All Results

```python
# Helper function
def extract_with_progress(text, **kwargs):
    """Extract with progress callback."""
    result = None

    for event in lx.extract_stream(text, **kwargs):
        if event.event_type == "progress":
            print(f"\rProgress: {event.percent:.0f}%", end="")
        elif event.event_type == "complete":
            result = event.document

    print()  # Newline
    return result
```

## Implementation Plan

### Phase 1: Event System (2 days)
1. Define event dataclasses
2. Implement event serialization
3. Add to core module

### Phase 2: Streaming Annotator (3 days)
1. Implement `annotate_documents_stream`
2. Add `extract_stream` function
3. Handle errors gracefully

### Phase 3: Async Streaming (2 days)
1. Implement `extract_stream_async`
2. Integrate with async providers
3. Add cancellation support

### Phase 4: Testing (2 days)
1. Unit tests for events
2. Integration tests
3. UI integration examples

### Phase 5: Documentation (1 day)
1. API documentation
2. Examples for web frameworks
3. Migration guide

### Total Effort: 10 dev-days

## Backwards Compatibility

**Fully backwards compatible.** New streaming API alongside existing batch API.

```python
# Old batch API (unchanged)
result = lx.extract(text, ...)

# New streaming API (additional)
for event in lx.extract_stream(text, ...):
    ...
```

## Alternatives Considered

### 1. Callback-Based API

```python
lx.extract(text, on_chunk=handle_chunk, on_complete=handle_complete)
```

**Rejected.** Iterator/generator pattern is more Pythonic.

### 2. WebSocket-Only Streaming

**Rejected.** Iterator pattern works for CLI, scripts, and servers.

### 3. Token-Level Streaming

**Rejected.** Too granular for extraction. Chunk-level is more useful.

## Open Questions

1. **Should streaming be the default?**
   - Could make `extract()` return a stream
   - Breaking change concerns

2. **Event ordering guarantees?**
   - Chunks may complete out of order with async
   - Need to document behavior

3. **Memory management for long streams?**
   - Events hold extraction objects
   - May need memory limits

4. **How to handle multi-pass extraction?**
   - Current streaming is single-pass
   - Multi-pass would delay some results

## Success Criteria

- [ ] `extract_stream` function available
- [ ] All event types implemented
- [ ] Works with all providers
- [ ] Async streaming works
- [ ] <5% overhead vs batch extraction
- [ ] Examples for FastAPI, Streamlit
- [ ] Documentation complete

## Stakeholder Approvals

- [ ] Core maintainers
- [ ] UX review (event design)
- [ ] Documentation team

---

*RFC-0005 | Strategic | ~10 dev-days*

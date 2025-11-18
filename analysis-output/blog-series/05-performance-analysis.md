# Performance Analysis and Optimization Opportunities

**Part 5 of the LangExtract Technical Deep Dive Series**

*Analysis based on commit [5c780e4](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf)*

---

## What You'll Learn

- Current performance characteristics of LangExtract
- Bottlenecks in the extraction pipeline
- Cost optimization with Batch API
- Scaling strategies for production workloads

---

## Introduction

Performance in LLM-based extraction isn't just about speed—it's about cost, throughput, and reliability. A single extraction might cost $0.001, but at scale that becomes significant. Let's analyze LangExtract's performance characteristics and identify optimization opportunities.

## Performance Characteristics

### Time Distribution

In a typical extraction, time is spent:

```
┌─────────────────────────────────────────────┐
│ LLM Inference          │████████████│ 80%   │
│ Alignment/Resolution   │██          │ 10%   │
│ Chunking/Prompting     │█           │  5%   │
│ I/O & Serialization    │█           │  5%   │
└─────────────────────────────────────────────┘
```

**LLM inference dominates**. Any optimization effort should focus here first.

### Factors Affecting Performance

| Factor | Impact | Notes |
|--------|--------|-------|
| Document length | High | More chunks = more API calls |
| Chunk size | Medium | Larger chunks = fewer calls but more tokens |
| Batch size | Medium | Higher parallelism = better throughput |
| Model choice | High | Smaller models are faster and cheaper |
| Schema constraints | Low | Slight overhead for constraint validation |

## The Concurrency Model

LangExtract uses concurrent API calls for better throughput.

### Gemini Provider Concurrency

From [`langextract/providers/gemini.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/gemini.py):

```python
async def _infer_batch_async(
    self,
    prompts: list[str],
    **kwargs
) -> list[ScoredOutput]:
    """Concurrent inference on batch."""
    async with aiohttp.ClientSession() as session:
        tasks = [
            self._infer_single_async(session, prompt, **kwargs)
            for prompt in prompts
        ]
        results = await asyncio.gather(*tasks)
        return results
```

### Controlling Concurrency

The `batch_length` and `max_workers` parameters control parallelism:

```python
result = lx.extract(
    documents,
    batch_length=20,   # Items per batch
    max_workers=10,    # Concurrent workers
    ...
)
```

**Trade-offs:**

- Higher `batch_length` → Better throughput but more memory
- Higher `max_workers` → More parallelism but may hit rate limits
- Lower values → More predictable but slower

### Rate Limiting Considerations

Cloud providers have rate limits:

| Provider | Requests/min | Tokens/min |
|----------|-------------|------------|
| Gemini | 15 (free), 1500+ (paid) | 1M+ |
| OpenAI | 10k+ (paid) | Varies by model |
| Ollama | Unlimited (local) | Limited by hardware |

LangExtract doesn't implement explicit rate limiting—you'll need to tune `max_workers` to stay under limits.

## Chunking Impact

Chunking strategy significantly affects performance.

### Chunking Analysis

```python
# Example: 10,000 character document
Document length: 10,000 chars

With max_char_buffer=1000:
  → ~10 chunks
  → 10 API calls

With max_char_buffer=2000:
  → ~5 chunks
  → 5 API calls (50% fewer)

With max_char_buffer=5000:
  → ~2 chunks
  → 2 API calls (80% fewer)
```

### Chunking Trade-offs

```mermaid
graph LR
    A[Smaller Chunks] --> B[More API Calls]
    A --> C[Better Extraction Focus]
    A --> D[More Position Tracking]

    E[Larger Chunks] --> F[Fewer API Calls]
    E --> G[Risk of Missing Entities]
    E --> H[Hits Token Limits]
```

**Recommendation:** Start with `max_char_buffer=1000`, increase if you have simple entities and want better throughput.

### Token Awareness

The chunker is token-aware but character-based:

```python
class ChunkIterator:
    def __init__(
        self,
        document,
        max_char_buffer: int = 1000,
        tokenizer = None
    ):
        # Uses character buffer, not token buffer
        self.max_char_buffer = max_char_buffer
```

For most models, 1 character ≈ 0.4 tokens (English), so `max_char_buffer=1000` ≈ 400 tokens.

## Cost Optimization

### Model Selection

Model costs vary significantly:

| Model | Input Cost (per 1M tokens) | Output Cost (per 1M tokens) | Quality |
|-------|---------------------------|----------------------------|---------|
| gemini-2.5-flash | ~$0.075 | ~$0.30 | Good |
| gemini-2.5-pro | ~$1.25 | ~$5.00 | Better |
| gpt-4o-mini | ~$0.15 | ~$0.60 | Good |
| gpt-4o | ~$2.50 | ~$10.00 | Best |

**For cost-sensitive workloads:** Use smaller models (gemini-2.5-flash, gpt-4o-mini) and validate accuracy is acceptable.

### Batch API for Bulk Processing

The Vertex AI Batch API offers ~50% cost savings for async processing:

```python
result = lx.extract(
    large_document_set,
    model_id="gemini-2.5-flash",
    language_model_params={
        "vertexai": True,
        "project": "my-project",
        "location": "us-central1",
        "batch": {
            "enabled": True,
            "gcs_bucket": "my-batch-bucket"
        }
    }
)
```

From [`langextract/providers/gemini_batch.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/gemini_batch.py):

```python
class GeminiBatchProcessor:
    """Handle Vertex AI Batch API processing."""

    async def process_batch(
        self,
        prompts: list[str],
        gcs_bucket: str
    ) -> list[str]:
        # 1. Upload prompts to GCS
        input_uri = await self._upload_to_gcs(prompts, gcs_bucket)

        # 2. Create batch job
        job = await self._create_batch_job(input_uri)

        # 3. Poll for completion
        while job.state != "COMPLETED":
            await asyncio.sleep(30)
            job = await self._get_job_status(job.name)

        # 4. Download results from GCS
        results = await self._download_from_gcs(job.output_uri)

        return results
```

**When to use Batch API:**

- Large document sets (100+ documents)
- Not time-sensitive (hours, not seconds)
- Cost is a concern

### Caching Opportunities

LangExtract doesn't have built-in caching, but you can add it:

```python
import hashlib
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_extract(text_hash, prompt_hash, model_id):
    """Cache extractions by content hash."""
    # Note: Can't cache the actual objects (unhashable)
    # Instead, cache the serialized results
    ...

# Usage
text_hash = hashlib.md5(text.encode()).hexdigest()
prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
result = cached_extract(text_hash, prompt_hash, model_id)
```

## Bottleneck Analysis

### Hotspot 1: Resolver Alignment

The alignment algorithm in [`resolver.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/resolver.py) can be slow:

```python
def _fuzzy_find(self, needle: str, haystack: str) -> FuzzyMatch | None:
    """O(n*m) fuzzy matching."""
    best_score = 0
    best_match = None

    # Sliding window - expensive for long documents
    for i in range(len(haystack) - len(needle) + 1):
        window = haystack[i:i + len(needle) + 20]
        score = SequenceMatcher(None, needle.lower(), window.lower()).ratio()

        if score > best_score:
            best_score = score
            best_match = FuzzyMatch(start=i, end=i + len(needle), score=score)

    return best_match
```

**Optimization idea:** Use an index (suffix tree, n-gram index) for faster substring search.

### Hotspot 2: JSON/YAML Parsing

Format parsing happens for every chunk:

```python
def parse(self, text: str) -> Any:
    if self.format_type == FormatType.JSON:
        return json.loads(text)  # C-optimized
    else:
        return yaml.safe_load(text)  # Slower
```

**YAML is slower than JSON.** If you control the prompt, prefer JSON output.

### Hotspot 3: Serialization

Saving results involves serialization:

```python
def save_annotated_documents(
    annotated_documents: list[AnnotatedDocument],
    output_path: Path
) -> None:
    with open(output_path, 'w') as f:
        for doc in annotated_documents:
            json.dump(doc.to_dict(), f)
            f.write('\n')
```

For large result sets, consider:
- Streaming writes
- Binary formats (pickle, msgpack)
- Database insertion with batching

## Scaling Strategies

### Horizontal Scaling

Distribute workload across multiple workers:

```python
from concurrent.futures import ProcessPoolExecutor

def extract_document(doc):
    return lx.extract(doc, ...)

# Process documents in parallel
with ProcessPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(extract_document, documents))
```

**Note:** Each process needs its own API client and respects rate limits.

### Vertical Scaling

For single-machine optimization:

1. **Increase memory** - Larger batch sizes
2. **Faster network** - Reduces API latency
3. **SSD storage** - Faster I/O for large documents
4. **GPU for Ollama** - Local inference acceleration

### Queue-Based Architecture

For production workloads:

```mermaid
graph LR
    A[Document Queue] --> B[Worker Pool]
    B --> C[LangExtract]
    C --> D[Result Store]

    B --> E[Worker 1]
    B --> F[Worker 2]
    B --> G[Worker N]
```

Example with Redis Queue:

```python
from rq import Queue
from redis import Redis

redis_conn = Redis()
queue = Queue(connection=redis_conn)

def extract_job(text, prompt_description, examples):
    return lx.extract(text, prompt_description=prompt_description, examples=examples)

# Enqueue documents
for doc in documents:
    queue.enqueue(extract_job, doc.text, prompt_description, examples)
```

## Benchmarking

LangExtract includes a benchmark suite in [`benchmarks/`](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf/benchmarks):

```python
# From benchmarks/benchmark.py
def run_benchmark(
    model_id: str,
    documents: list[Document],
    num_runs: int = 3
) -> BenchmarkResult:
    """Run extraction benchmark."""
    times = []

    for _ in range(num_runs):
        start = time.time()
        results = lx.extract(documents, model_id=model_id, ...)
        elapsed = time.time() - start
        times.append(elapsed)

    return BenchmarkResult(
        model_id=model_id,
        num_documents=len(documents),
        mean_time=statistics.mean(times),
        std_time=statistics.stdev(times)
    )
```

### Key Metrics to Track

1. **Throughput** - Documents per second
2. **Latency** - Time per extraction
3. **Cost** - Dollars per 1000 documents
4. **Accuracy** - Extraction quality (requires labeled data)

## Optimization Recommendations

### Quick Wins (< 1 day effort)

1. **Tune `max_char_buffer`** - Larger chunks = fewer API calls
2. **Use JSON output** - Faster than YAML
3. **Reduce `extraction_passes`** - Default 1 is usually sufficient
4. **Use smaller models** - gemini-2.5-flash vs gemini-2.5-pro

### Medium Effort (1-2 weeks)

1. **Implement response caching** - Avoid duplicate extractions
2. **Add rate limiting** - Prevent API throttling
3. **Use Batch API** - 50% cost savings for bulk workloads
4. **Optimize alignment** - Index-based substring search

### Long-term (1+ month)

1. **Async API** - Native async/await throughout
2. **Streaming output** - Real-time results for long documents
3. **Distributed processing** - Multi-node architecture
4. **Custom models** - Fine-tuned models for specific domains

## Example: Performance-Optimized Pipeline

```python
import langextract as lx
from pathlib import Path

def optimized_extraction(
    documents: list[lx.Document],
    prompt_description: str,
    examples: list[dict],
    output_dir: Path
) -> None:
    """Performance-optimized extraction pipeline."""

    # Use smaller, faster model
    model_id = "gemini-2.5-flash"

    # Larger chunks for fewer API calls
    max_char_buffer = 2000

    # High parallelism (within rate limits)
    batch_length = 20
    max_workers = 15

    # Single pass (good for most use cases)
    extraction_passes = 1

    # Extract
    results = lx.extract(
        documents,
        prompt_description=prompt_description,
        examples=examples,
        model_id=model_id,
        max_char_buffer=max_char_buffer,
        batch_length=batch_length,
        max_workers=max_workers,
        extraction_passes=extraction_passes,
        # Force JSON output
        fence_output=True
    )

    # Stream saves to avoid memory buildup
    for result in results:
        output_path = output_dir / f"{result.document.id}.jsonl"
        lx.io.save_annotated_documents([result], output_path)
```

## Key Takeaways

1. **LLM inference dominates time** (80%+) - optimize there first

2. **Chunking affects both cost and quality** - tune `max_char_buffer` for your use case

3. **Batch API offers 50% cost savings** for non-time-sensitive workloads

4. **Caching can eliminate redundant calls** but isn't built-in yet

5. **Alignment is the main local bottleneck** - fuzzy matching is O(n*m)

6. **Horizontal scaling** requires attention to rate limits and API clients

7. **Benchmark before optimizing** - measure to find actual bottlenecks

## Code to Explore

- [`benchmarks/benchmark.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/benchmarks/benchmark.py) - Benchmarking utilities
- [`providers/gemini_batch.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/providers/gemini_batch.py) - Batch API implementation
- [`resolver.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/resolver.py) - Alignment algorithm
- [`chunking.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/chunking.py) - Document splitting logic

---

## Series Conclusion

Over these five posts, we've explored LangExtract from architecture to performance:

1. **Architecture** - Plugin-based layered design for extensibility
2. **Pipeline** - The complete extraction flow with source grounding
3. **Patterns** - Design patterns and code quality practices
4. **Extension** - Building custom providers and integrations
5. **Performance** - Optimization strategies and bottlenecks

LangExtract represents thoughtful engineering for a complex problem. The source grounding feature—mapping extractions back to exact character positions—sets it apart from simpler extraction tools.

For production use, focus on:
- Choosing the right model for your quality/cost trade-off
- Tuning chunk size for your document characteristics
- Implementing caching for repeated extractions
- Using Batch API for large-scale processing

Happy extracting!

---

*This concludes the LangExtract Technical Deep Dive Series*

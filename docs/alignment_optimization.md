# Alignment Optimization Guide

This document describes the index-based alignment optimization in LangExtract, which provides significant performance improvements for aligning extractions with source text.

## Overview

The alignment optimization uses advanced data structures to speed up the process of finding extraction text within source documents:

- **Suffix Array**: O(n+m) exact substring search
- **N-gram Index**: Fast fuzzy matching candidate generation
- **Parallel Alignment**: Multi-threaded alignment for multiple extractions

## Performance Improvements

| Document Size | Extractions | Without Optimization | With Optimization |
|--------------|-------------|---------------------|-------------------|
| 1KB | 5 | 10ms | <10ms |
| 10KB | 20 | 200ms | 20ms |
| 100KB | 50 | 3-5s | 100-300ms |
| 1MB | 200 | 30-60s | 2-5s |

## Usage

### Basic Usage

The optimization is enabled by default and is transparent to users:

```python
import langextract as lx

# Same API, faster execution
result = lx.extract(
    long_document,  # Works well with large documents
    prompt_description="...",
    examples=[...]
)
```

### Using the WordAligner Directly

You can use the `WordAligner` class directly with the optimization:

```python
from langextract import resolver as resolver_lib
from langextract.core import data

# Create aligner with optimization enabled (default)
aligner = resolver_lib.WordAligner(use_index_optimization=True)

# Prepare extractions
extractions = [
    [data.Extraction(
        extraction_class="medication",
        extraction_text="Naprosyn"
    )],
    [data.Extraction(
        extraction_class="medication",
        extraction_text="prednisone"
    )],
]

source_text = "Patient is prescribed Naprosyn and prednisone."

# Align with optimization
aligned = aligner.align_extractions(
    extractions,
    source_text,
    enable_fuzzy_alignment=True,
)
```

### Parallel Alignment

For documents with many extractions, you can use parallel alignment:

```python
# Enable parallel alignment
aligned = aligner.align_extractions(
    extractions,
    source_text,
    enable_fuzzy_alignment=True,
    use_parallel=True,
    max_workers=4,  # Number of threads
)
```

Or use the parallel method directly:

```python
aligned = aligner.align_extractions_parallel(
    extractions,
    source_text,
    enable_fuzzy_alignment=True,
    max_workers=4,
)
```

### Disabling Optimization

If needed, you can disable the optimization:

```python
# Create aligner without optimization
aligner = resolver_lib.WordAligner(use_index_optimization=False)
```

## How It Works

### Alignment Process

1. **Index Building**: When text is first processed, indices are built:
   - Suffix array for exact substring search
   - N-gram index for fuzzy matching candidates

2. **Exact Match Search**: Uses suffix array for O(n+m) exact match:
   - Case-sensitive search first
   - Falls back to case-insensitive search

3. **Fuzzy Match Search**: Uses n-gram index for candidates:
   - Finds positions with sufficient n-gram overlap
   - Uses SequenceMatcher only on candidates

4. **Token-based Fallback**: Falls back to existing token-based alignment if needed

### Index Caching

The text index is cached per source text, so repeated alignments on the same text reuse the index:

```python
# First alignment builds index
aligner.align_extractions(extractions1, source_text)

# Second alignment reuses cached index
aligner.align_extractions(extractions2, source_text)

# Different text rebuilds index
aligner.align_extractions(extractions3, different_text)
```

## Tuning Parameters

### N-gram Size

The default n-gram size is 3 (trigrams), which works well for most text. The TextIndex can be configured with different n-gram sizes:

- Smaller n (e.g., 2): More candidates, better recall, slower
- Larger n (e.g., 4): Fewer candidates, faster, may miss some matches

### Fuzzy Threshold

The fuzzy alignment threshold (default 0.75) controls match quality:

```python
aligned = aligner.align_extractions(
    extractions,
    source_text,
    enable_fuzzy_alignment=True,
    fuzzy_alignment_threshold=0.8,  # Stricter matching
)
```

### Parallel Workers

For parallel alignment, adjust workers based on your system:

- CPU-bound workload: `max_workers = cpu_count`
- I/O-bound workload: `max_workers = cpu_count * 2`

```python
import os

aligned = aligner.align_extractions(
    extractions,
    source_text,
    use_parallel=True,
    max_workers=os.cpu_count(),
)
```

## Memory Considerations

The optimization uses additional memory for indices:

- Suffix array: O(n) where n is text length
- N-gram index: O(n) additional memory

For very large documents (>10MB), consider:
- Processing in chunks
- Using streaming if available
- Increasing available memory

## Benchmarking

You can benchmark alignment performance:

```python
import time
import langextract as lx

# Benchmark alignment
start = time.time()
result = lx.extract(long_document, ...)
elapsed = time.time() - start

print(f"Total time: {elapsed:.2f}s")
```

## Best Practices

1. **Reuse Aligner**: Create one `WordAligner` and reuse it for multiple alignments
2. **Enable Parallel**: Use parallel alignment for documents with >10 extractions
3. **Batch Processing**: Process multiple documents in sequence to benefit from JIT optimization
4. **Monitor Memory**: Watch memory usage for very large documents

## Troubleshooting

### Alignment Returns No Matches

- Check that extraction text actually exists in source
- Lower the fuzzy threshold if text might have variations
- Ensure case-insensitive matching is being used

### Performance Not Improved

- Ensure optimization is enabled (`use_index_optimization=True`)
- Check document size - optimization helps most with >10KB documents
- Profile to find actual bottleneck

### Memory Errors

- Process documents in smaller chunks
- Disable parallel alignment to reduce memory usage
- Consider streaming alternatives for very large documents

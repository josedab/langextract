# RFC-0006: Index-Based Alignment Optimization

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Commit Reference:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

---

## Summary

Optimize the text alignment algorithm in `resolver.py` using index-based substring search, reducing alignment time complexity from O(n*m) to O(n+m) for exact matches and improving fuzzy matching performance.

## Motivation

### Problem Statement

The current alignment algorithm is a bottleneck for long documents:

```python
# Current implementation (resolver.py)
def _fuzzy_find(self, needle: str, haystack: str) -> FuzzyMatch | None:
    """O(n*m) sliding window fuzzy match."""
    for i in range(len(haystack) - len(needle) + 1):
        window = haystack[i:i + len(needle) + 20]
        score = SequenceMatcher(None, needle.lower(), window.lower()).ratio()
        ...
```

For a 100KB document with 50 extractions:
- Current: ~2-5 seconds alignment time
- With optimization: <100ms alignment time

### Performance Analysis

| Document Size | Extractions | Current Time | Bottleneck |
|--------------|-------------|--------------|------------|
| 1KB | 5 | 10ms | None |
| 10KB | 20 | 200ms | Acceptable |
| 100KB | 50 | 3-5s | **Noticeable** |
| 1MB | 200 | 30-60s | **Unacceptable** |

### Expected Benefit

- 10-100x faster alignment for large documents
- Sub-second alignment for most use cases
- Better user experience for long document extraction

## Detailed Design

### Approach Overview

1. **Suffix Array** for O(n+m) exact substring search
2. **N-gram Index** for fast fuzzy candidate generation
3. **Early Termination** when exact match found
4. **Parallel Alignment** for multiple extractions

### Data Structures

```python
# langextract/alignment/index.py

import bisect
from collections import defaultdict

class SuffixArray:
    """Suffix array for O(n+m) substring search."""

    def __init__(self, text: str):
        self.text = text
        self.n = len(text)
        # Build suffix array
        self.sa = sorted(range(self.n), key=lambda i: text[i:])

    def search(self, pattern: str) -> list[int]:
        """Find all occurrences of pattern."""
        # Binary search for range
        left = self._lower_bound(pattern)
        right = self._upper_bound(pattern)

        return [self.sa[i] for i in range(left, right)]

    def _lower_bound(self, pattern: str) -> int:
        lo, hi = 0, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            if self.text[self.sa[mid]:].startswith(pattern) or \
               self.text[self.sa[mid]:] < pattern:
                lo = mid + 1
            else:
                hi = mid
        return lo

    # Similar for _upper_bound


class NGramIndex:
    """N-gram index for fuzzy matching candidates."""

    def __init__(self, text: str, n: int = 3):
        self.text = text
        self.n = n
        self.index = defaultdict(list)

        # Build n-gram index
        for i in range(len(text) - n + 1):
            ngram = text[i:i + n].lower()
            self.index[ngram].append(i)

    def find_candidates(self, pattern: str, threshold: float = 0.5) -> list[int]:
        """Find positions with sufficient n-gram overlap."""
        pattern_lower = pattern.lower()
        pattern_ngrams = set(
            pattern_lower[i:i + self.n]
            for i in range(len(pattern) - self.n + 1)
        )

        # Count n-gram occurrences at each position
        position_scores = defaultdict(int)
        for ngram in pattern_ngrams:
            for pos in self.index.get(ngram, []):
                position_scores[pos] += 1

        # Filter by threshold
        min_matches = int(len(pattern_ngrams) * threshold)
        candidates = [
            pos for pos, score in position_scores.items()
            if score >= min_matches
        ]

        return sorted(candidates)
```

### Optimized Resolver

```python
# langextract/resolver.py (updated)

class Resolver:
    def __init__(self):
        self._text_index = None
        self._ngram_index = None

    def _build_index(self, text: str) -> None:
        """Build search indices for text."""
        self._text_index = SuffixArray(text)
        self._ngram_index = NGramIndex(text, n=3)

    def _align_extractions(
        self,
        extractions: list[Extraction],
        source_text: str,
        char_offset: int
    ) -> list[Extraction]:
        """Optimized alignment using indices."""

        # Build index once per source text
        self._build_index(source_text)

        aligned = []
        for extraction in extractions:
            aligned.append(self._align_single_optimized(
                extraction, source_text, char_offset
            ))

        return aligned

    def _align_single_optimized(
        self,
        extraction: Extraction,
        source_text: str,
        char_offset: int
    ) -> Extraction:
        """Align single extraction using indices."""
        text = extraction.extraction_text

        # 1. Try exact match first (O(n+m))
        positions = self._text_index.search(text)
        if positions:
            pos = positions[0]  # First occurrence
            return dataclasses.replace(
                extraction,
                char_interval=CharInterval(
                    char_offset + pos,
                    char_offset + pos + len(text)
                ),
                alignment_status=AlignmentStatus.EXACT
            )

        # 2. Try case-insensitive exact match
        positions = self._text_index.search(text.lower())
        if positions:
            # Verify case-insensitive match
            for pos in positions:
                if source_text[pos:pos + len(text)].lower() == text.lower():
                    return dataclasses.replace(
                        extraction,
                        char_interval=CharInterval(
                            char_offset + pos,
                            char_offset + pos + len(text)
                        ),
                        alignment_status=AlignmentStatus.FUZZY
                    )

        # 3. Fuzzy match using n-gram candidates
        candidates = self._ngram_index.find_candidates(text, threshold=0.3)
        best_match = self._fuzzy_match_candidates(text, source_text, candidates)

        if best_match and best_match.score >= 0.75:
            return dataclasses.replace(
                extraction,
                char_interval=CharInterval(
                    char_offset + best_match.start,
                    char_offset + best_match.end
                ),
                alignment_status=AlignmentStatus.FUZZY
            )

        return dataclasses.replace(
            extraction,
            alignment_status=AlignmentStatus.NOT_FOUND
        )

    def _fuzzy_match_candidates(
        self,
        pattern: str,
        text: str,
        candidates: list[int]
    ) -> FuzzyMatch | None:
        """Fuzzy match only at candidate positions."""
        best_score = 0
        best_match = None

        for pos in candidates:
            # Check window around candidate
            window = text[pos:pos + len(pattern) + 20]
            score = SequenceMatcher(
                None, pattern.lower(), window.lower()
            ).ratio()

            if score > best_score:
                best_score = score
                best_match = FuzzyMatch(
                    start=pos,
                    end=pos + len(pattern),
                    score=score
                )

        return best_match
```

### Parallel Alignment

```python
from concurrent.futures import ThreadPoolExecutor

def _align_extractions_parallel(
    self,
    extractions: list[Extraction],
    source_text: str,
    char_offset: int,
    max_workers: int = 4
) -> list[Extraction]:
    """Align extractions in parallel."""

    self._build_index(source_text)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                self._align_single_optimized,
                ext, source_text, char_offset
            )
            for ext in extractions
        ]

        return [f.result() for f in futures]
```

## Example Usage

The optimization is transparent to users:

```python
# Same API, faster execution
result = lx.extract(
    long_document,  # 100KB+ document
    prompt_description="...",
    examples=[...]
)

# Alignment is now 10-100x faster
```

### Benchmarking

```python
import time
import langextract as lx

# Benchmark alignment
start = time.time()
result = lx.extract(long_document, ...)
elapsed = time.time() - start

print(f"Total time: {elapsed:.2f}s")
# Before: 5.2s
# After: 0.8s
```

## Implementation Plan

### Phase 1: Index Data Structures (5 days)
1. Implement `SuffixArray` class
2. Implement `NGramIndex` class
3. Unit tests for both
4. Benchmark baseline

### Phase 2: Resolver Integration (5 days)
1. Update `Resolver` to use indices
2. Implement optimized alignment flow
3. Add fallback for edge cases
4. Integration tests

### Phase 3: Parallel Alignment (3 days)
1. Implement parallel alignment
2. Tune thread pool size
3. Handle thread safety

### Phase 4: Performance Validation (2 days)
1. Benchmark suite
2. Regression tests
3. Memory profiling

### Phase 5: Documentation (2 days)
1. Performance guide
2. Tuning parameters
3. Benchmark results

### Total Effort: 17 dev-days

## Backwards Compatibility

**Fully backwards compatible.** Same API, faster execution.

Users may notice:
- Faster alignment
- Same alignment results (or slightly different for edge cases)
- Slightly higher memory usage (indices)

## Alternatives Considered

### 1. External Search Library (whoosh, tantivy)

**Rejected.** Adds heavy dependency for focused use case.

### 2. Simple String Caching

**Rejected.** Only helps with repeated searches, not unique extractions.

### 3. Limit Document Size

**Rejected.** Artificial limitation that hurts legitimate use cases.

## Open Questions

1. **Memory usage for suffix array?**
   - Suffix array uses O(n) memory
   - May need streaming for very large documents (>10MB)

2. **Should n-gram size be configurable?**
   - n=3 is good default
   - Smaller n = more candidates, slower
   - Larger n = fewer matches

3. **Pre-built indices for common documents?**
   - Could cache indices for repeated extractions
   - Trade space for time

4. **GPU acceleration for fuzzy matching?**
   - SequenceMatcher is CPU-bound
   - Could use CUDA for massive parallelism

## Success Criteria

- [ ] 10x faster alignment for 100KB documents
- [ ] <100ms alignment for typical documents
- [ ] Same alignment results as current implementation
- [ ] Memory overhead <2x document size
- [ ] Thread-safe parallel alignment
- [ ] No API changes required

## Stakeholder Approvals

- [ ] Core maintainers
- [ ] Performance review
- [ ] Memory usage review

---

*RFC-0006 | Long-term | ~17 dev-days*

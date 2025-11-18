# RFC-0001: Response Caching System

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Commit Reference:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

---

## Summary

Add an optional response caching layer to LangExtract that caches LLM responses based on input hash, reducing API costs and latency for repeated extractions.

## Motivation

### Problem Statement

LangExtract users frequently extract from the same documents multiple times during:
- Development and debugging
- A/B testing different prompts
- Reprocessing after application restarts
- Running tests that need deterministic outputs

Each extraction incurs full API costs, even for identical inputs.

### Current Impact

Without caching:
- Development workflow: ~$10-50/day in API costs for active development
- Tests requiring live API: No way to avoid costs
- Production retries: Full cost on each retry

### Expected Benefit

With caching:
- Development: 80-90% cost reduction
- Deterministic testing: Zero API cost after first run
- Production: Automatic deduplication

## Detailed Design

### Cache Interface

```python
# langextract/cache.py

from abc import ABC, abstractmethod
from typing import Optional
import hashlib
import json

class CacheBackend(ABC):
    """Abstract interface for cache backends."""

    @abstractmethod
    def get(self, key: str) -> Optional[str]:
        """Retrieve cached response."""
        ...

    @abstractmethod
    def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """Store response in cache."""
        ...

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove entry from cache."""
        ...


class InMemoryCache(CacheBackend):
    """Simple in-memory cache for development."""

    def __init__(self, max_size: int = 1000):
        self._cache = {}
        self._max_size = max_size

    def get(self, key: str) -> Optional[str]:
        return self._cache.get(key)

    def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        if len(self._cache) >= self._max_size:
            # Simple LRU: remove oldest
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[key] = value

    def delete(self, key: str) -> None:
        self._cache.pop(key, None)


class DiskCache(CacheBackend):
    """File-based cache for persistence across runs."""

    def __init__(self, cache_dir: str = ".langextract_cache"):
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(exist_ok=True)

    def get(self, key: str) -> Optional[str]:
        path = self._cache_dir / f"{key}.json"
        if path.exists():
            return path.read_text()
        return None

    def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        path = self._cache_dir / f"{key}.json"
        path.write_text(value)

    def delete(self, key: str) -> None:
        path = self._cache_dir / f"{key}.json"
        path.unlink(missing_ok=True)
```

### Cache Key Generation

```python
def generate_cache_key(
    prompt: str,
    model_id: str,
    temperature: float,
    schema_hash: Optional[str] = None
) -> str:
    """Generate deterministic cache key from inputs."""
    components = {
        "prompt": prompt,
        "model_id": model_id,
        "temperature": temperature,
        "schema_hash": schema_hash
    }
    serialized = json.dumps(components, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()
```

### Integration with BaseLanguageModel

```python
# langextract/core/base_model.py

class BaseLanguageModel(ABC):
    def __init__(
        self,
        constraint=None,
        cache: Optional[CacheBackend] = None,
        **kwargs
    ):
        self._schema = None
        self._fence_output = None
        self._cache = cache

    def infer(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> Iterator[Sequence[ScoredOutput]]:
        """Perform inference with optional caching."""
        results = []

        for prompt in batch_prompts:
            if self._cache:
                key = generate_cache_key(
                    prompt,
                    self.model_id,
                    kwargs.get("temperature", 0)
                )
                cached = self._cache.get(key)
                if cached:
                    results.append([ScoredOutput(text=cached, score=1.0)])
                    continue

            # Call actual inference
            result = self._infer_single(prompt, **kwargs)

            # Cache the result
            if self._cache:
                self._cache.set(key, result.text)

            results.append([result])

        yield from results
```

### API Surface

```python
# Usage in extract()
import langextract as lx
from langextract.cache import DiskCache

# Enable caching
cache = DiskCache(".my_cache")

result = lx.extract(
    text,
    prompt_description="...",
    examples=[...],
    cache=cache  # New parameter
)

# Clear cache
cache.clear()
```

### Configuration Options

```python
@dataclasses.dataclass
class CacheConfig:
    """Configuration for caching behavior."""

    enabled: bool = True
    backend: Literal["memory", "disk", "redis"] = "disk"
    cache_dir: str = ".langextract_cache"
    max_size: int = 10000  # Max entries
    ttl: Optional[int] = None  # Time-to-live in seconds
    include_temperature: bool = True  # Whether temperature affects cache key
```

## Example Usage

### Development Workflow

```python
import langextract as lx
from langextract.cache import DiskCache

# Cache persists across runs
cache = DiskCache()

# First run: hits API
result1 = lx.extract(text, ..., cache=cache)

# Second run: instant, from cache
result2 = lx.extract(text, ..., cache=cache)

assert result1.extractions == result2.extractions
```

### Testing with Cache

```python
import pytest
from langextract.cache import InMemoryCache

@pytest.fixture
def extraction_cache():
    """Shared cache for test session."""
    return InMemoryCache()

def test_extraction_consistency(extraction_cache):
    result1 = lx.extract(text, ..., cache=extraction_cache)
    result2 = lx.extract(text, ..., cache=extraction_cache)
    assert result1 == result2
```

### Production with TTL

```python
from langextract.cache import RedisCache  # Future addition

cache = RedisCache(
    host="localhost",
    ttl=3600  # Expire after 1 hour
)

result = lx.extract(text, ..., cache=cache)
```

## Implementation Plan

### Phase 1: Core Implementation (3 days)
1. Implement `CacheBackend` interface
2. Implement `InMemoryCache` and `DiskCache`
3. Integrate caching into `BaseLanguageModel`
4. Add `cache` parameter to `extract()`

### Phase 2: Testing (1 day)
1. Unit tests for cache backends
2. Integration tests with mock providers
3. Performance benchmarks

### Phase 3: Documentation (1 day)
1. API documentation
2. Usage examples in README
3. Migration guide

### Total Effort: 5 dev-days

## Backwards Compatibility

**No breaking changes.** Caching is opt-in via the `cache` parameter.

Existing code:
```python
result = lx.extract(text, ...)  # Works unchanged
```

New code with caching:
```python
result = lx.extract(text, ..., cache=DiskCache())  # Opt-in
```

## Alternatives Considered

### 1. Automatic Caching (Always On)

**Rejected.** Users may want fresh results for some extractions. Opt-in is safer.

### 2. Provider-Level Caching Only

**Rejected.** Caching should work across providers and be centrally managed.

### 3. External Cache Libraries (dogpile.cache, cachetools)

**Rejected.** Adds dependencies for a simple feature. Can add adapters later for Redis, etc.

## Open Questions

1. **Should temperature=0 results be cached indefinitely?**
   - Argument for: Temperature=0 is deterministic
   - Argument against: Model updates could change output

2. **Should we provide cache invalidation hooks?**
   - Example: Invalidate when model version changes

3. **Should we support compressed storage?**
   - LLM outputs can be large; compression saves disk space

4. **Redis/Memcached backend in core or separate package?**
   - Separate package avoids dependency for users who don't need it

## Success Criteria

- [ ] 80%+ cost reduction in development workflows
- [ ] <1ms cache hit latency for in-memory cache
- [ ] <10ms cache hit latency for disk cache
- [ ] Zero API calls for repeated identical extractions
- [ ] No increase in memory usage when cache disabled
- [ ] Cache miss doesn't affect extraction quality

## Stakeholder Approvals

- [ ] Core maintainers
- [ ] Security review (cache key collision risk)
- [ ] Documentation team

---

*RFC-0001 | Quick Win | ~5 dev-days*

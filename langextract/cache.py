# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Response caching system for LangExtract.

This module provides an optional caching layer to cache LLM responses
based on input hash, reducing API costs and latency for repeated extractions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Optional


__all__ = [
    "CacheBackend",
    "InMemoryCache",
    "DiskCache",
    "generate_cache_key",
]


def generate_cache_key(
    prompt: str,
    model_id: str,
    temperature: float,
    schema_hash: Optional[str] = None,
) -> str:
    """Generate deterministic cache key from inputs.

    Args:
        prompt: The prompt text to be sent to the model.
        model_id: The identifier of the model being used.
        temperature: The temperature parameter for generation.
        schema_hash: Optional hash of the schema constraints.

    Returns:
        A SHA-256 hash string that uniquely identifies this combination of inputs.
    """
    components = {
        "prompt": prompt,
        "model_id": model_id,
        "temperature": temperature,
        "schema_hash": schema_hash,
    }
    serialized = json.dumps(components, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


class CacheBackend(ABC):
    """Abstract interface for cache backends.

    All cache implementations must inherit from this class and implement
    the get, set, and delete methods.
    """

    @abstractmethod
    def get(self, key: str) -> Optional[str]:
        """Retrieve cached response.

        Args:
            key: The cache key to look up.

        Returns:
            The cached value as a string, or None if not found.
        """
        ...

    @abstractmethod
    def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """Store response in cache.

        Args:
            key: The cache key to store under.
            value: The value to cache.
            ttl: Optional time-to-live in seconds (may be ignored by some backends).
        """
        ...

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove entry from cache.

        Args:
            key: The cache key to delete.
        """
        ...

    def clear(self) -> None:
        """Clear all entries from cache.

        Default implementation does nothing. Subclasses should override
        if they support clearing all entries.
        """
        pass

    def __contains__(self, key: str) -> bool:
        """Check if key exists in cache.

        Args:
            key: The cache key to check.

        Returns:
            True if the key exists, False otherwise.
        """
        return self.get(key) is not None


class InMemoryCache(CacheBackend):
    """Simple in-memory cache for development and testing.

    This cache stores entries in an ordered dictionary with LRU eviction.
    Thread-safe for concurrent access.

    Attributes:
        max_size: Maximum number of entries to store.
    """

    def __init__(self, max_size: int = 1000):
        """Initialize the in-memory cache.

        Args:
            max_size: Maximum number of entries to store before eviction.
        """
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._max_size = max_size
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        """Retrieve cached response.

        Args:
            key: The cache key to look up.

        Returns:
            The cached value as a string, or None if not found.
        """
        with self._lock:
            if key in self._cache:
                # Move to end (most recently used)
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """Store response in cache.

        Args:
            key: The cache key to store under.
            value: The value to cache.
            ttl: Time-to-live (ignored for in-memory cache).
        """
        del ttl  # Unused in in-memory cache
        with self._lock:
            if key in self._cache:
                # Update existing and move to end
                self._cache.move_to_end(key)
                self._cache[key] = value
            else:
                # Evict oldest if at capacity
                if len(self._cache) >= self._max_size:
                    self._cache.popitem(last=False)
                self._cache[key] = value

    def delete(self, key: str) -> None:
        """Remove entry from cache.

        Args:
            key: The cache key to delete.
        """
        with self._lock:
            self._cache.pop(key, None)

    def clear(self) -> None:
        """Clear all entries from cache."""
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        """Return the number of entries in cache."""
        with self._lock:
            return len(self._cache)


class DiskCache(CacheBackend):
    """File-based cache for persistence across runs.

    Each cache entry is stored as a separate JSON file in the cache directory.
    Thread-safe for concurrent access.

    Attributes:
        cache_dir: Path to the directory where cache files are stored.
    """

    def __init__(self, cache_dir: str = ".langextract_cache"):
        """Initialize the disk cache.

        Args:
            cache_dir: Directory path to store cache files.
        """
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def cache_dir(self) -> Path:
        """Return the cache directory path."""
        return self._cache_dir

    def _get_path(self, key: str) -> Path:
        """Get the file path for a cache key.

        Args:
            key: The cache key.

        Returns:
            Path to the cache file.
        """
        return self._cache_dir / f"{key}.json"

    def get(self, key: str) -> Optional[str]:
        """Retrieve cached response.

        Args:
            key: The cache key to look up.

        Returns:
            The cached value as a string, or None if not found.
        """
        path = self._get_path(key)
        with self._lock:
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    return data.get("value")
                except (json.JSONDecodeError, IOError):
                    # Corrupted cache file, treat as miss
                    return None
            return None

    def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """Store response in cache.

        Args:
            key: The cache key to store under.
            value: The value to cache.
            ttl: Time-to-live in seconds (stored but not enforced on read).
        """
        path = self._get_path(key)
        data: dict[str, Any] = {"value": value}
        if ttl is not None:
            data["ttl"] = ttl
        with self._lock:
            path.write_text(json.dumps(data), encoding="utf-8")

    def delete(self, key: str) -> None:
        """Remove entry from cache.

        Args:
            key: The cache key to delete.
        """
        path = self._get_path(key)
        with self._lock:
            if path.exists():
                path.unlink()

    def clear(self) -> None:
        """Clear all entries from cache."""
        with self._lock:
            for cache_file in self._cache_dir.glob("*.json"):
                try:
                    cache_file.unlink()
                except IOError:
                    pass

    def __len__(self) -> int:
        """Return the number of entries in cache."""
        with self._lock:
            return len(list(self._cache_dir.glob("*.json")))

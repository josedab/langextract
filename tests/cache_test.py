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

"""Tests for the response caching system."""

import os
import tempfile
import textwrap
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from langextract import annotation
from langextract import cache as cache_lib
from langextract import prompting
from langextract.core import data
from langextract.core import types
from langextract.providers import gemini


class GenerateCacheKeyTest(absltest.TestCase):
    """Tests for generate_cache_key function."""

    def test_basic_key_generation(self):
        """Test basic cache key generation."""
        key = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
        )
        self.assertIsInstance(key, str)
        self.assertEqual(len(key), 64)  # SHA-256 hex digest

    def test_deterministic_key(self):
        """Test that same inputs produce same key."""
        key1 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
        )
        key2 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
        )
        self.assertEqual(key1, key2)

    def test_different_prompts_different_keys(self):
        """Test that different prompts produce different keys."""
        key1 = cache_lib.generate_cache_key(
            prompt="test prompt 1",
            model_id="gemini-2.5-flash",
            temperature=0.0,
        )
        key2 = cache_lib.generate_cache_key(
            prompt="test prompt 2",
            model_id="gemini-2.5-flash",
            temperature=0.0,
        )
        self.assertNotEqual(key1, key2)

    def test_different_models_different_keys(self):
        """Test that different models produce different keys."""
        key1 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
        )
        key2 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gpt-4o",
            temperature=0.0,
        )
        self.assertNotEqual(key1, key2)

    def test_different_temperatures_different_keys(self):
        """Test that different temperatures produce different keys."""
        key1 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
        )
        key2 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.7,
        )
        self.assertNotEqual(key1, key2)

    def test_schema_hash_affects_key(self):
        """Test that schema hash affects the key."""
        key1 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
            schema_hash="abc123",
        )
        key2 = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
            schema_hash="def456",
        )
        self.assertNotEqual(key1, key2)

    def test_none_schema_hash(self):
        """Test that None schema hash is handled."""
        key = cache_lib.generate_cache_key(
            prompt="test prompt",
            model_id="gemini-2.5-flash",
            temperature=0.0,
            schema_hash=None,
        )
        self.assertIsInstance(key, str)


class InMemoryCacheTest(absltest.TestCase):
    """Tests for InMemoryCache."""

    def test_basic_get_set(self):
        """Test basic get and set operations."""
        cache = cache_lib.InMemoryCache()
        cache.set("key1", "value1")
        self.assertEqual(cache.get("key1"), "value1")

    def test_get_nonexistent_key(self):
        """Test getting a nonexistent key returns None."""
        cache = cache_lib.InMemoryCache()
        self.assertIsNone(cache.get("nonexistent"))

    def test_delete(self):
        """Test delete operation."""
        cache = cache_lib.InMemoryCache()
        cache.set("key1", "value1")
        cache.delete("key1")
        self.assertIsNone(cache.get("key1"))

    def test_delete_nonexistent_key(self):
        """Test deleting a nonexistent key doesn't raise."""
        cache = cache_lib.InMemoryCache()
        cache.delete("nonexistent")  # Should not raise

    def test_clear(self):
        """Test clear operation."""
        cache = cache_lib.InMemoryCache()
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.clear()
        self.assertIsNone(cache.get("key1"))
        self.assertIsNone(cache.get("key2"))
        self.assertEqual(len(cache), 0)

    def test_contains(self):
        """Test __contains__ method."""
        cache = cache_lib.InMemoryCache()
        cache.set("key1", "value1")
        self.assertIn("key1", cache)
        self.assertNotIn("key2", cache)

    def test_len(self):
        """Test __len__ method."""
        cache = cache_lib.InMemoryCache()
        self.assertEqual(len(cache), 0)
        cache.set("key1", "value1")
        self.assertEqual(len(cache), 1)
        cache.set("key2", "value2")
        self.assertEqual(len(cache), 2)

    def test_lru_eviction(self):
        """Test LRU eviction when max_size is reached."""
        cache = cache_lib.InMemoryCache(max_size=2)
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")  # Should evict key1
        self.assertIsNone(cache.get("key1"))
        self.assertEqual(cache.get("key2"), "value2")
        self.assertEqual(cache.get("key3"), "value3")

    def test_lru_access_updates_order(self):
        """Test that accessing an item updates its LRU position."""
        cache = cache_lib.InMemoryCache(max_size=2)
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        # Access key1 to make it most recently used
        cache.get("key1")
        # Add key3, should evict key2 (least recently used)
        cache.set("key3", "value3")
        self.assertEqual(cache.get("key1"), "value1")
        self.assertIsNone(cache.get("key2"))
        self.assertEqual(cache.get("key3"), "value3")

    def test_update_existing_key(self):
        """Test updating an existing key."""
        cache = cache_lib.InMemoryCache()
        cache.set("key1", "value1")
        cache.set("key1", "value2")
        self.assertEqual(cache.get("key1"), "value2")
        self.assertEqual(len(cache), 1)

    def test_thread_safety(self):
        """Test thread safety of cache operations."""
        cache = cache_lib.InMemoryCache(max_size=1000)
        errors = []

        def writer(n):
            try:
                for i in range(100):
                    cache.set(f"key_{n}_{i}", f"value_{n}_{i}")
            except Exception as e:
                errors.append(e)

        def reader(n):
            try:
                for i in range(100):
                    cache.get(f"key_{n}_{i}")
            except Exception as e:
                errors.append(e)

        threads = []
        for n in range(5):
            threads.append(threading.Thread(target=writer, args=(n,)))
            threads.append(threading.Thread(target=reader, args=(n,)))

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])


class DiskCacheTest(absltest.TestCase):
    """Tests for DiskCache."""

    def setUp(self):
        super().setUp()
        self.temp_dir = tempfile.mkdtemp()
        self.cache = cache_lib.DiskCache(cache_dir=self.temp_dir)

    def tearDown(self):
        # Clean up temp directory
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        super().tearDown()

    def test_basic_get_set(self):
        """Test basic get and set operations."""
        self.cache.set("key1", "value1")
        self.assertEqual(self.cache.get("key1"), "value1")

    def test_get_nonexistent_key(self):
        """Test getting a nonexistent key returns None."""
        self.assertIsNone(self.cache.get("nonexistent"))

    def test_delete(self):
        """Test delete operation."""
        self.cache.set("key1", "value1")
        self.cache.delete("key1")
        self.assertIsNone(self.cache.get("key1"))

    def test_delete_nonexistent_key(self):
        """Test deleting a nonexistent key doesn't raise."""
        self.cache.delete("nonexistent")  # Should not raise

    def test_clear(self):
        """Test clear operation."""
        self.cache.set("key1", "value1")
        self.cache.set("key2", "value2")
        self.cache.clear()
        self.assertIsNone(self.cache.get("key1"))
        self.assertIsNone(self.cache.get("key2"))
        self.assertEqual(len(self.cache), 0)

    def test_contains(self):
        """Test __contains__ method."""
        self.cache.set("key1", "value1")
        self.assertIn("key1", self.cache)
        self.assertNotIn("key2", self.cache)

    def test_len(self):
        """Test __len__ method."""
        self.assertEqual(len(self.cache), 0)
        self.cache.set("key1", "value1")
        self.assertEqual(len(self.cache), 1)
        self.cache.set("key2", "value2")
        self.assertEqual(len(self.cache), 2)

    def test_persistence(self):
        """Test that cache persists across instances."""
        self.cache.set("key1", "value1")

        # Create new cache instance with same directory
        new_cache = cache_lib.DiskCache(cache_dir=self.temp_dir)
        self.assertEqual(new_cache.get("key1"), "value1")

    def test_cache_dir_property(self):
        """Test cache_dir property."""
        from pathlib import Path
        self.assertEqual(self.cache.cache_dir, Path(self.temp_dir))

    def test_creates_directory_if_not_exists(self):
        """Test that cache creates directory if it doesn't exist."""
        new_dir = os.path.join(self.temp_dir, "new_cache_dir")
        cache = cache_lib.DiskCache(cache_dir=new_dir)
        cache.set("key1", "value1")
        self.assertTrue(os.path.exists(new_dir))

    def test_handles_corrupted_cache_file(self):
        """Test that corrupted cache files are handled gracefully."""
        # Create a corrupted cache file
        from pathlib import Path
        cache_file = Path(self.temp_dir) / "corrupted.json"
        cache_file.write_text("not valid json")

        # Should return None for corrupted file
        self.assertIsNone(self.cache.get("corrupted"))

    def test_ttl_stored(self):
        """Test that TTL is stored (even if not enforced on read)."""
        self.cache.set("key1", "value1", ttl=3600)
        # Value should still be retrievable
        self.assertEqual(self.cache.get("key1"), "value1")


class AnnotatorCacheIntegrationTest(absltest.TestCase):
    """Integration tests for caching with Annotator."""

    def setUp(self):
        super().setUp()
        self.mock_language_model = mock.MagicMock(spec=gemini.GeminiLanguageModel)
        self.mock_language_model.model_id = "gemini-2.5-flash"
        self.mock_language_model.schema = None
        self.mock_language_model.requires_fence_output = True

    def _create_annotator(self, cache=None):
        """Create an annotator with optional cache."""
        return annotation.Annotator(
            language_model=self.mock_language_model,
            prompt_template=prompting.PromptTemplateStructured(description="Extract entities"),
            cache=cache,
        )

    def test_cache_hit_skips_inference(self):
        """Test that cache hits skip inference calls."""
        cache = cache_lib.InMemoryCache()
        annotator = self._create_annotator(cache=cache)

        # Set up mock response
        mock_output = textwrap.dedent(f"""\
            ```yaml
            {data.EXTRACTIONS_KEY}:
            - entity: "test"
              entity_index: 1
            ```
        """)
        self.mock_language_model.infer.return_value = [
            [types.ScoredOutput(score=1.0, output=mock_output)]
        ]

        # First call should hit the API
        result1 = annotator.annotate_text(
            text="test text",
            max_char_buffer=1000,
            temperature=0.0,
        )
        self.assertEqual(self.mock_language_model.infer.call_count, 1)

        # Second call with same inputs should use cache
        result2 = annotator.annotate_text(
            text="test text",
            max_char_buffer=1000,
            temperature=0.0,
        )
        # Should still be 1 call (not 2)
        self.assertEqual(self.mock_language_model.infer.call_count, 1)

    def test_cache_miss_calls_inference(self):
        """Test that cache misses result in inference calls."""
        cache = cache_lib.InMemoryCache()
        annotator = self._create_annotator(cache=cache)

        mock_output = textwrap.dedent(f"""\
            ```yaml
            {data.EXTRACTIONS_KEY}:
            - entity: "test"
              entity_index: 1
            ```
        """)
        self.mock_language_model.infer.return_value = [
            [types.ScoredOutput(score=1.0, output=mock_output)]
        ]

        # First call
        annotator.annotate_text(
            text="text 1",
            max_char_buffer=1000,
            temperature=0.0,
        )
        self.assertEqual(self.mock_language_model.infer.call_count, 1)

        # Second call with different text
        annotator.annotate_text(
            text="text 2",
            max_char_buffer=1000,
            temperature=0.0,
        )
        self.assertEqual(self.mock_language_model.infer.call_count, 2)

    def test_no_cache_always_calls_inference(self):
        """Test that without cache, all calls go to inference."""
        annotator = self._create_annotator(cache=None)

        mock_output = textwrap.dedent(f"""\
            ```yaml
            {data.EXTRACTIONS_KEY}:
            - entity: "test"
              entity_index: 1
            ```
        """)
        self.mock_language_model.infer.return_value = [
            [types.ScoredOutput(score=1.0, output=mock_output)]
        ]

        # Multiple calls should all hit API
        for _ in range(3):
            annotator.annotate_text(
                text="test text",
                max_char_buffer=1000,
                temperature=0.0,
            )
        self.assertEqual(self.mock_language_model.infer.call_count, 3)

    def test_different_temperature_cache_miss(self):
        """Test that different temperatures result in cache misses."""
        cache = cache_lib.InMemoryCache()
        annotator = self._create_annotator(cache=cache)

        mock_output = textwrap.dedent(f"""\
            ```yaml
            {data.EXTRACTIONS_KEY}:
            - entity: "test"
              entity_index: 1
            ```
        """)
        self.mock_language_model.infer.return_value = [
            [types.ScoredOutput(score=1.0, output=mock_output)]
        ]

        # First call with temperature=0.0
        annotator.annotate_text(
            text="test text",
            max_char_buffer=1000,
            temperature=0.0,
        )

        # Second call with temperature=0.7 should miss cache
        annotator.annotate_text(
            text="test text",
            max_char_buffer=1000,
            temperature=0.7,
        )
        self.assertEqual(self.mock_language_model.infer.call_count, 2)

    def test_disk_cache_persistence(self):
        """Test that disk cache persists across annotator instances."""
        temp_dir = tempfile.mkdtemp()
        try:
            cache = cache_lib.DiskCache(cache_dir=temp_dir)
            annotator = self._create_annotator(cache=cache)

            mock_output = textwrap.dedent(f"""\
                ```yaml
                {data.EXTRACTIONS_KEY}:
                - entity: "test"
                  entity_index: 1
                ```
            """)
            self.mock_language_model.infer.return_value = [
                [types.ScoredOutput(score=1.0, output=mock_output)]
            ]

            # First call
            annotator.annotate_text(
                text="test text",
                max_char_buffer=1000,
                temperature=0.0,
            )
            self.assertEqual(self.mock_language_model.infer.call_count, 1)

            # Create new annotator with new cache instance but same directory
            new_cache = cache_lib.DiskCache(cache_dir=temp_dir)
            new_annotator = self._create_annotator(cache=new_cache)

            # Should hit cache (same directory)
            new_annotator.annotate_text(
                text="test text",
                max_char_buffer=1000,
                temperature=0.0,
            )
            # Still just 1 call
            self.assertEqual(self.mock_language_model.infer.call_count, 1)
        finally:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    absltest.main()

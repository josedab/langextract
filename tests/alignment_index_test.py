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

"""Tests for alignment index data structures."""

from absl.testing import absltest
from absl.testing import parameterized

from langextract.alignment import index as alignment_index


class SuffixArrayTest(parameterized.TestCase):
  """Tests for SuffixArray class."""

  def test_basic_search(self):
    """Test basic substring search."""
    text = "banana"
    sa = alignment_index.SuffixArray(text)

    # "ana" appears at positions 1 and 3
    positions = sa.search("ana")
    self.assertEqual(sorted(positions), [1, 3])

  def test_single_occurrence(self):
    """Test pattern with single occurrence."""
    text = "The quick brown fox jumps over the lazy dog"
    sa = alignment_index.SuffixArray(text)

    positions = sa.search("quick")
    self.assertEqual(positions, [4])

  def test_no_match(self):
    """Test pattern that doesn't exist."""
    text = "hello world"
    sa = alignment_index.SuffixArray(text)

    positions = sa.search("xyz")
    self.assertEqual(positions, [])

  def test_empty_pattern(self):
    """Test with empty pattern."""
    text = "hello"
    sa = alignment_index.SuffixArray(text)

    positions = sa.search("")
    self.assertEqual(positions, [])

  def test_empty_text(self):
    """Test with empty text."""
    sa = alignment_index.SuffixArray("")

    positions = sa.search("test")
    self.assertEqual(positions, [])

  def test_full_text_match(self):
    """Test pattern that matches entire text."""
    text = "exact"
    sa = alignment_index.SuffixArray(text)

    positions = sa.search("exact")
    self.assertEqual(positions, [0])

  def test_pattern_longer_than_text(self):
    """Test pattern longer than text."""
    text = "short"
    sa = alignment_index.SuffixArray(text)

    positions = sa.search("this is a very long pattern")
    self.assertEqual(positions, [])

  def test_multiple_adjacent_occurrences(self):
    """Test pattern with adjacent occurrences."""
    text = "aaa"
    sa = alignment_index.SuffixArray(text)

    positions = sa.search("a")
    self.assertEqual(sorted(positions), [0, 1, 2])

  def test_case_sensitive(self):
    """Test that search is case-sensitive."""
    text = "Hello World"
    sa = alignment_index.SuffixArray(text)

    # Should not find lowercase
    positions = sa.search("hello")
    self.assertEqual(positions, [])

    # Should find exact case
    positions = sa.search("Hello")
    self.assertEqual(positions, [0])

  @parameterized.named_parameters(
      dict(
          testcase_name="medical_text",
          text="Patient is prescribed Naprosyn and prednisone for treatment.",
          pattern="Naprosyn",
          expected=[22],
      ),
      dict(
          testcase_name="repeated_word",
          text="the cat sat on the mat",
          pattern="the",
          expected=[0, 15],
      ),
      dict(
          testcase_name="special_characters",
          text="test-case_with.special@chars",
          pattern="-case",
          expected=[4],
      ),
  )
  def test_various_patterns(self, text, pattern, expected):
    """Test various text and pattern combinations."""
    sa = alignment_index.SuffixArray(text)
    positions = sa.search(pattern)
    self.assertEqual(sorted(positions), sorted(expected))


class NGramIndexTest(parameterized.TestCase):
  """Tests for NGramIndex class."""

  def test_basic_candidate_finding(self):
    """Test basic candidate position finding."""
    text = "The quick brown fox"
    ngram_idx = alignment_index.NGramIndex(text, n=3)

    # "quick" should find position near index 4
    candidates = ngram_idx.find_candidates("quick", threshold=0.5)
    # Candidates should include positions around "quick"
    self.assertTrue(any(c <= 4 <= c + 5 for c in candidates))

  def test_empty_text(self):
    """Test with empty text."""
    ngram_idx = alignment_index.NGramIndex("", n=3)
    candidates = ngram_idx.find_candidates("test", threshold=0.5)
    self.assertEqual(candidates, [])

  def test_short_pattern(self):
    """Test with pattern shorter than n-gram size."""
    text = "hello world"
    ngram_idx = alignment_index.NGramIndex(text, n=3)

    # Pattern "hi" is shorter than n=3
    candidates = ngram_idx.find_candidates("hi", threshold=0.5)
    # Should return all positions as fallback
    self.assertTrue(len(candidates) > 0)

  def test_case_insensitive(self):
    """Test that n-gram matching is case-insensitive."""
    text = "Hello World"
    ngram_idx = alignment_index.NGramIndex(text, n=3)

    # Should find candidates for lowercase pattern
    candidates = ngram_idx.find_candidates("hello", threshold=0.5)
    self.assertTrue(len(candidates) > 0)

  def test_different_ngram_sizes(self):
    """Test with different n-gram sizes."""
    text = "abcdefghij"

    # With n=2, should have more n-grams
    ngram_idx_2 = alignment_index.NGramIndex(text, n=2)
    candidates_2 = ngram_idx_2.find_candidates("cdef", threshold=0.5)

    # With n=4, should have fewer n-grams
    ngram_idx_4 = alignment_index.NGramIndex(text, n=4)
    candidates_4 = ngram_idx_4.find_candidates("cdef", threshold=0.5)

    # Both should find some candidates
    self.assertTrue(len(candidates_2) > 0)
    self.assertTrue(len(candidates_4) > 0)

  def test_threshold_filtering(self):
    """Test that threshold filters candidates properly."""
    text = "The quick brown fox jumps over the lazy dog"
    ngram_idx = alignment_index.NGramIndex(text, n=3)

    # High threshold should return fewer candidates
    candidates_high = ngram_idx.find_candidates("brown", threshold=0.8)
    candidates_low = ngram_idx.find_candidates("brown", threshold=0.2)

    self.assertTrue(len(candidates_low) >= len(candidates_high))

  def test_no_matching_ngrams(self):
    """Test pattern with no matching n-grams."""
    text = "abcdef"
    ngram_idx = alignment_index.NGramIndex(text, n=3)

    # "xyz" has no n-grams in "abcdef"
    candidates = ngram_idx.find_candidates("xyz123", threshold=0.5)
    self.assertEqual(candidates, [])

  @parameterized.named_parameters(
      dict(
          testcase_name="medical_fuzzy",
          text="Patient has severe heart problems today",
          pattern="heart problem",
          threshold=0.5,
      ),
      dict(
          testcase_name="partial_overlap",
          text="degenerative disc disease at L5-S1",
          pattern="mild degenerative disc disease",
          threshold=0.3,
      ),
  )
  def test_fuzzy_patterns(self, text, pattern, threshold):
    """Test fuzzy pattern matching scenarios."""
    ngram_idx = alignment_index.NGramIndex(text, n=3)
    candidates = ngram_idx.find_candidates(pattern, threshold=threshold)

    # Should find at least some candidates
    self.assertTrue(len(candidates) > 0)


class TextIndexTest(parameterized.TestCase):
  """Tests for TextIndex class."""

  def test_exact_match(self):
    """Test exact substring matching."""
    text = "The quick brown fox"
    text_idx = alignment_index.TextIndex(text)

    positions = text_idx.find_exact("quick")
    self.assertEqual(positions, [4])

  def test_case_insensitive_match(self):
    """Test case-insensitive matching."""
    text = "Hello World"
    text_idx = alignment_index.TextIndex(text)

    positions = text_idx.find_exact_case_insensitive("hello")
    self.assertEqual(positions, [0])

    positions = text_idx.find_exact_case_insensitive("WORLD")
    self.assertEqual(positions, [6])

  def test_fuzzy_candidates(self):
    """Test fuzzy candidate finding."""
    text = "Patient has severe heart problems today"
    text_idx = alignment_index.TextIndex(text)

    candidates = text_idx.find_fuzzy_candidates("heart problem", threshold=0.3)
    self.assertTrue(len(candidates) > 0)

  def test_combined_functionality(self):
    """Test using both exact and fuzzy matching."""
    text = "The medication Naprosyn is prescribed for pain."
    text_idx = alignment_index.TextIndex(text)

    # Exact match
    exact = text_idx.find_exact("Naprosyn")
    self.assertEqual(exact, [15])

    # Case-insensitive
    case_insensitive = text_idx.find_exact_case_insensitive("naprosyn")
    self.assertEqual(case_insensitive, [15])

    # Fuzzy candidates
    fuzzy = text_idx.find_fuzzy_candidates("Napro", threshold=0.3)
    self.assertTrue(len(fuzzy) > 0)

  def test_empty_text(self):
    """Test with empty text."""
    text_idx = alignment_index.TextIndex("")

    self.assertEqual(text_idx.find_exact("test"), [])
    self.assertEqual(text_idx.find_exact_case_insensitive("test"), [])
    self.assertEqual(text_idx.find_fuzzy_candidates("test"), [])


class PerformanceTest(absltest.TestCase):
  """Performance-oriented tests for alignment indices."""

  def test_large_text_suffix_array(self):
    """Test suffix array with larger text."""
    # Create a larger text (about 10KB)
    text = "The quick brown fox jumps over the lazy dog. " * 250
    sa = alignment_index.SuffixArray(text)

    # Should still find patterns efficiently
    positions = sa.search("quick brown")
    self.assertEqual(len(positions), 250)

  def test_large_text_ngram_index(self):
    """Test n-gram index with larger text."""
    # Create a larger text
    text = "Patient has severe heart problems. " * 100
    ngram_idx = alignment_index.NGramIndex(text, n=3)

    # Should find candidates efficiently
    candidates = ngram_idx.find_candidates("heart problem", threshold=0.5)
    self.assertTrue(len(candidates) > 0)

  def test_many_patterns(self):
    """Test searching for many patterns."""
    text = "The quick brown fox jumps over the lazy dog"
    text_idx = alignment_index.TextIndex(text)

    patterns = ["quick", "brown", "fox", "jumps", "lazy", "dog"]
    for pattern in patterns:
      positions = text_idx.find_exact(pattern)
      self.assertTrue(len(positions) > 0, f"Pattern '{pattern}' not found")


if __name__ == "__main__":
  absltest.main()

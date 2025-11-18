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

"""Index data structures for optimized text alignment.

This module provides suffix arrays for O(n+m) exact substring search
and n-gram indices for fast fuzzy matching candidate generation.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from typing import NamedTuple

__all__ = [
    "SuffixArray",
    "NGramIndex",
    "TextIndex",
]


class SuffixArray:
  """Suffix array for O(n+m) substring search.

  A suffix array is a sorted array of all suffixes of a string. This allows
  for efficient O(n+m) substring search where n is the text length and m is
  the pattern length.

  Attributes:
    text: The original text used to build the suffix array.
    n: Length of the text.
    sa: The sorted suffix array (list of starting indices).
  """

  def __init__(self, text: str):
    """Initialize the suffix array with the given text.

    Args:
      text: The text to index for substring search.
    """
    self.text = text
    self.n = len(text)
    # Build suffix array by sorting all suffix start positions
    # by their corresponding suffix strings
    if self.n > 0:
      self.sa = sorted(range(self.n), key=lambda i: text[i:])
    else:
      self.sa = []

  def search(self, pattern: str) -> list[int]:
    """Find all occurrences of pattern in the text.

    Uses binary search on the suffix array to find the range of
    suffixes that start with the pattern.

    Args:
      pattern: The pattern to search for.

    Returns:
      List of starting positions where pattern occurs in text.
    """
    if not pattern or self.n == 0:
      return []

    # Binary search for the range of matching suffixes
    left = self._lower_bound(pattern)
    right = self._upper_bound(pattern)

    return [self.sa[i] for i in range(left, right)]

  def _lower_bound(self, pattern: str) -> int:
    """Find the leftmost position where pattern could be inserted.

    Args:
      pattern: The pattern to search for.

    Returns:
      The lower bound index in the suffix array.
    """
    lo, hi = 0, self.n
    m = len(pattern)

    while lo < hi:
      mid = (lo + hi) // 2
      # Compare suffix starting at sa[mid] with pattern
      suffix = self.text[self.sa[mid]:self.sa[mid] + m]
      if suffix < pattern:
        lo = mid + 1
      else:
        hi = mid

    return lo

  def _upper_bound(self, pattern: str) -> int:
    """Find the rightmost position where pattern could be inserted.

    Args:
      pattern: The pattern to search for.

    Returns:
      The upper bound index in the suffix array.
    """
    lo, hi = 0, self.n
    m = len(pattern)

    while lo < hi:
      mid = (lo + hi) // 2
      # Compare suffix starting at sa[mid] with pattern
      suffix = self.text[self.sa[mid]:self.sa[mid] + m]
      if suffix <= pattern:
        lo = mid + 1
      else:
        hi = mid

    return lo


class NGramIndex:
  """N-gram index for fuzzy matching candidates.

  Builds an index of all n-grams in the text, allowing for quick
  identification of positions that have sufficient n-gram overlap
  with a search pattern.

  Attributes:
    text: The original text used to build the index.
    n: The n-gram size (default: 3 for trigrams).
    index: Dictionary mapping n-grams to their positions in text.
  """

  def __init__(self, text: str, n: int = 3):
    """Initialize the n-gram index with the given text.

    Args:
      text: The text to index.
      n: The size of n-grams to use (default: 3 for trigrams).
    """
    self.text = text
    self.n = n
    self.index: dict[str, list[int]] = defaultdict(list)

    # Build n-gram index
    text_lower = text.lower()
    for i in range(len(text) - n + 1):
      ngram = text_lower[i:i + n]
      self.index[ngram].append(i)

  def find_candidates(
      self, pattern: str, threshold: float = 0.5
  ) -> list[int]:
    """Find positions with sufficient n-gram overlap with pattern.

    Args:
      pattern: The pattern to find candidate matches for.
      threshold: Minimum fraction of pattern n-grams that must match
        at a position (0-1). Default is 0.5.

    Returns:
      Sorted list of candidate positions in the text.
    """
    if len(pattern) < self.n:
      # Pattern is too short for n-gram matching
      return list(range(len(self.text)))

    pattern_lower = pattern.lower()
    pattern_ngrams = set(
        pattern_lower[i:i + self.n]
        for i in range(len(pattern) - self.n + 1)
    )

    if not pattern_ngrams:
      return []

    # Count n-gram occurrences at each position
    position_scores: dict[int, int] = defaultdict(int)
    for ngram in pattern_ngrams:
      for pos in self.index.get(ngram, []):
        # Score all positions within a window around this n-gram position
        # This helps catch multi-word patterns where n-grams are spread out
        for offset in range(-len(pattern), 1):
          adjusted_pos = max(0, pos + offset)
          position_scores[adjusted_pos] += 1

    # Filter by threshold
    min_matches = max(1, int(len(pattern_ngrams) * threshold))
    candidates = [
        pos for pos, score in position_scores.items()
        if score >= min_matches
    ]

    return sorted(set(candidates))


class FuzzyMatch(NamedTuple):
  """Result of a fuzzy match operation.

  Attributes:
    start: Starting position of the match in the text.
    end: Ending position of the match in the text.
    score: Match score (0-1), where 1 is a perfect match.
  """

  start: int
  end: int
  score: float


class TextIndex:
  """Combined text index for optimized alignment.

  Combines a suffix array for exact matching and an n-gram index
  for fuzzy matching to provide fast alignment capabilities.

  Attributes:
    text: The indexed text.
    suffix_array: SuffixArray for exact substring search.
    ngram_index: NGramIndex for fuzzy matching candidates.
  """

  def __init__(self, text: str, ngram_size: int = 3):
    """Initialize the text index with both exact and fuzzy indices.

    Args:
      text: The text to index.
      ngram_size: The n-gram size for fuzzy matching (default: 3).
    """
    self.text = text
    self.suffix_array = SuffixArray(text)
    self.ngram_index = NGramIndex(text, n=ngram_size)
    # Also build lowercase indices for case-insensitive matching
    self._text_lower = text.lower()
    self._suffix_array_lower = SuffixArray(self._text_lower)

  def find_exact(self, pattern: str) -> list[int]:
    """Find all exact occurrences of pattern in text.

    Args:
      pattern: The pattern to search for (case-sensitive).

    Returns:
      List of starting positions where pattern occurs.
    """
    return self.suffix_array.search(pattern)

  def find_exact_case_insensitive(self, pattern: str) -> list[int]:
    """Find all case-insensitive exact occurrences of pattern.

    Args:
      pattern: The pattern to search for (case-insensitive).

    Returns:
      List of starting positions where pattern occurs.
    """
    return self._suffix_array_lower.search(pattern.lower())

  def find_fuzzy_candidates(
      self, pattern: str, threshold: float = 0.3
  ) -> list[int]:
    """Find candidate positions for fuzzy matching.

    Args:
      pattern: The pattern to find candidates for.
      threshold: Minimum n-gram overlap fraction.

    Returns:
      List of candidate positions to check for fuzzy matches.
    """
    return self.ngram_index.find_candidates(pattern, threshold)

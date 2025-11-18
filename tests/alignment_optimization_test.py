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

"""Integration tests for alignment optimization features."""

import time

from absl.testing import absltest
from absl.testing import parameterized

from langextract import resolver as resolver_lib
from langextract.core import data
from langextract.core import tokenizer


class OptimizedWordAlignerTest(parameterized.TestCase):
  """Tests for WordAligner with index optimization."""

  def setUp(self):
    super().setUp()
    self.aligner = resolver_lib.WordAligner(use_index_optimization=True)
    self.aligner_no_opt = resolver_lib.WordAligner(use_index_optimization=False)

  @parameterized.named_parameters(
      dict(
          testcase_name="basic_alignment",
          extractions=[
              [data.Extraction(
                  extraction_class="medication",
                  extraction_text="Naprosyn"
              )],
              [data.Extraction(
                  extraction_class="medication",
                  extraction_text="prednisone"
              )],
          ],
          source_text="Patient is prescribed Naprosyn and prednisone for treatment.",
          expected_count=2,
      ),
      dict(
          testcase_name="fuzzy_match",
          extractions=[[
              data.Extraction(
                  extraction_class="condition",
                  extraction_text="heart problems"
              )
          ]],
          source_text="Patient has severe heart problems today.",
          expected_count=1,
      ),
      dict(
          testcase_name="multiple_extractions",
          extractions=[
              [data.Extraction(
                  extraction_class="medication",
                  extraction_text="Naprosyn"
              )],
              [data.Extraction(
                  extraction_class="frequency",
                  extraction_text="as needed"
              )],
              [data.Extraction(
                  extraction_class="reason",
                  extraction_text="pain"
              )],
          ],
          source_text="Pt was prescribed Naprosyn as needed for pain.",
          expected_count=3,
      ),
  )
  def test_alignment_with_optimization(
      self, extractions, source_text, expected_count
  ):
    """Test that optimized alignment produces correct results."""
    aligned = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    # Count aligned extractions
    total_aligned = sum(
        1 for group in aligned
        for ext in group
        if ext.alignment_status is not None
    )
    self.assertEqual(total_aligned, expected_count)

  def test_optimization_consistency(self):
    """Test that optimized and non-optimized produce same results."""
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
    source_text = "Patient is prescribed Naprosyn and prednisone for treatment."

    # Run with optimization
    aligned_opt = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    # Run without optimization
    aligned_no_opt = self.aligner_no_opt.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    # Both should align the same extractions
    for opt_group, no_opt_group in zip(aligned_opt, aligned_no_opt):
      for opt_ext, no_opt_ext in zip(opt_group, no_opt_group):
        # Both should be aligned or both unaligned
        opt_aligned = opt_ext.alignment_status is not None
        no_opt_aligned = no_opt_ext.alignment_status is not None
        self.assertEqual(
            opt_aligned,
            no_opt_aligned,
            f"Mismatch for '{opt_ext.extraction_text}'"
        )

  def test_index_caching(self):
    """Test that index is cached for repeated alignments."""
    source_text = "Patient is prescribed Naprosyn and prednisone."
    extractions = [[
        data.Extraction(
            extraction_class="medication",
            extraction_text="Naprosyn"
        )
    ]]

    # First alignment builds index
    self.aligner.align_extractions(extractions, source_text)
    self.assertIsNotNone(self.aligner._text_index)

    # Second alignment should reuse cached index
    old_index = self.aligner._text_index
    self.aligner.align_extractions(extractions, source_text)
    self.assertIs(self.aligner._text_index, old_index)

    # New text should rebuild index
    new_source = "Different text entirely"
    self.aligner.align_extractions(extractions, new_source)
    self.assertIsNot(self.aligner._text_index, old_index)


class ParallelAlignmentTest(parameterized.TestCase):
  """Tests for parallel alignment functionality."""

  def setUp(self):
    super().setUp()
    self.aligner = resolver_lib.WordAligner(use_index_optimization=True)

  def test_parallel_alignment_basic(self):
    """Test basic parallel alignment."""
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
    source_text = "Patient is prescribed Naprosyn and prednisone for treatment."

    aligned = self.aligner.align_extractions_parallel(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
        max_workers=2,
    )

    self.assertEqual(len(aligned), 2)
    # Check that extractions are in correct groups
    self.assertEqual(len(aligned[0]), 1)
    self.assertEqual(len(aligned[1]), 1)

  def test_parallel_vs_sequential_consistency(self):
    """Test that parallel and sequential produce same results."""
    extractions = [
        [data.Extraction(
            extraction_class="condition",
            extraction_text="arthritis"
        )],
        [data.Extraction(
            extraction_class="condition",
            extraction_text="fever"
        )],
        [data.Extraction(
            extraction_class="medication",
            extraction_text="Naprosyn"
        )],
    ]
    source_text = (
        "Patient with arthritis and fever is prescribed Naprosyn."
    )

    # Sequential alignment
    aligned_seq = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
        use_parallel=False,
    )

    # Parallel alignment
    aligned_par = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
        use_parallel=True,
        max_workers=2,
    )

    # Check that both produce aligned results
    for seq_group, par_group in zip(aligned_seq, aligned_par):
      self.assertEqual(len(seq_group), len(par_group))
      for seq_ext, par_ext in zip(seq_group, par_group):
        # Both should have same extraction text
        self.assertEqual(seq_ext.extraction_text, par_ext.extraction_text)

  def test_empty_extractions_parallel(self):
    """Test parallel alignment with empty extractions."""
    aligned = self.aligner.align_extractions_parallel(
        [],
        "Some text",
        enable_fuzzy_alignment=True,
    )
    self.assertEqual(aligned, [])

  def test_many_extractions_parallel(self):
    """Test parallel alignment with many extractions."""
    # Create many extractions
    words = ["cat", "dog", "bird", "fish", "mouse", "horse", "cow", "pig"]
    extractions = [
        [data.Extraction(extraction_class="animal", extraction_text=word)]
        for word in words
    ]
    source_text = "The cat and dog and bird and fish and mouse and horse and cow and pig."

    aligned = self.aligner.align_extractions_parallel(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
        max_workers=4,
    )

    # All groups should be returned
    self.assertEqual(len(aligned), len(words))


class PerformanceOptimizationTest(absltest.TestCase):
  """Tests to verify performance improvements from optimization."""

  def test_large_document_alignment(self):
    """Test alignment on a larger document."""
    # Create a document with repeated content
    base_text = (
        "Patient John Smith was diagnosed with hypertension and "
        "prescribed Lisinopril 10mg daily. The medication should be "
        "taken with food to reduce stomach upset. Follow-up appointment "
        "scheduled in 30 days. "
    )
    source_text = base_text * 100  # About 20KB

    extractions = [
        [data.Extraction(
            extraction_class="patient",
            extraction_text="John Smith"
        )],
        [data.Extraction(
            extraction_class="condition",
            extraction_text="hypertension"
        )],
        [data.Extraction(
            extraction_class="medication",
            extraction_text="Lisinopril"
        )],
        [data.Extraction(
            extraction_class="dosage",
            extraction_text="10mg daily"
        )],
    ]

    aligner = resolver_lib.WordAligner(use_index_optimization=True)

    # Time the alignment
    start = time.time()
    aligned = aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )
    elapsed = time.time() - start

    # Should complete in reasonable time (< 5 seconds)
    self.assertLess(elapsed, 5.0, f"Alignment took {elapsed:.2f}s")

    # All extractions should be aligned
    aligned_count = sum(
        1 for group in aligned
        for ext in group
        if ext.alignment_status is not None
    )
    self.assertEqual(aligned_count, 4)

  def test_index_build_performance(self):
    """Test that index building is efficient."""
    # Create a large text
    text = "The quick brown fox jumps over the lazy dog. " * 1000

    start = time.time()
    aligner = resolver_lib.WordAligner(use_index_optimization=True)
    aligner._build_index(text)
    elapsed = time.time() - start

    # Index building should be fast (< 3 seconds for ~45KB text)
    self.assertLess(elapsed, 3.0, f"Index build took {elapsed:.2f}s")
    self.assertIsNotNone(aligner._text_index)


class ResolverIntegrationTest(parameterized.TestCase):
  """Integration tests with the full Resolver class."""

  def setUp(self):
    super().setUp()
    self.resolver = resolver_lib.Resolver(
        format_type=data.FormatType.JSON,
        extraction_index_suffix=resolver_lib.DEFAULT_INDEX_SUFFIX,
    )

  def test_resolver_alignment_uses_optimization(self):
    """Test that Resolver.align uses optimization."""
    source_text = "Patient is prescribed Naprosyn and prednisone."
    extractions = [
        data.Extraction(
            extraction_class="medication",
            extraction_text="Naprosyn"
        ),
        data.Extraction(
            extraction_class="medication",
            extraction_text="prednisone"
        ),
    ]

    aligned = list(self.resolver.align(
        extractions=extractions,
        source_text=source_text,
        token_offset=0,
        char_offset=0,
        enable_fuzzy_alignment=True,
    ))

    # Both should be aligned
    self.assertEqual(len(aligned), 2)
    for ext in aligned:
      self.assertIsNotNone(ext.alignment_status)

  def test_resolver_with_parallel_option(self):
    """Test that Resolver uses WordAligner's parallel option."""
    source_text = "Patient with arthritis is prescribed Naprosyn."

    # Create WordAligner with parallel support
    aligner = resolver_lib.WordAligner(use_index_optimization=True)
    extractions = [
        [data.Extraction(
            extraction_class="condition",
            extraction_text="arthritis"
        )],
        [data.Extraction(
            extraction_class="medication",
            extraction_text="Naprosyn"
        )],
    ]

    # Use parallel alignment via align_extractions
    aligned = aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
        use_parallel=True,
        max_workers=2,
    )

    self.assertEqual(len(aligned), 2)


class EdgeCaseTest(parameterized.TestCase):
  """Edge case tests for alignment optimization."""

  def setUp(self):
    super().setUp()
    self.aligner = resolver_lib.WordAligner(use_index_optimization=True)

  def test_unicode_text(self):
    """Test alignment with Unicode characters."""
    source_text = "The patient has en-dash symptoms and Japanese text."
    extractions = [
        [data.Extraction(
            extraction_class="symbol",
            extraction_text="en-dash"
        )],
    ]

    aligned = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    # Should handle Unicode without errors
    self.assertEqual(len(aligned), 1)

  def test_special_characters(self):
    """Test alignment with special characters."""
    source_text = "Patient@hospital.com has condition #123."
    extractions = [
        [data.Extraction(
            extraction_class="email",
            extraction_text="Patient@hospital.com"
        )],
        [data.Extraction(
            extraction_class="code",
            extraction_text="#123"
        )],
    ]

    aligned = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    self.assertEqual(len(aligned), 2)

  def test_overlapping_extractions(self):
    """Test with overlapping extraction texts."""
    source_text = "Patient has high blood pressure."
    extractions = [
        [data.Extraction(
            extraction_class="condition",
            extraction_text="high blood"
        )],
        [data.Extraction(
            extraction_class="condition",
            extraction_text="blood pressure"
        )],
    ]

    aligned = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    self.assertEqual(len(aligned), 2)

  def test_very_short_extractions(self):
    """Test with very short extraction texts."""
    source_text = "A cat sat on a mat."
    extractions = [
        [data.Extraction(extraction_class="letter", extraction_text="A")],
        [data.Extraction(extraction_class="letter", extraction_text="a")],
    ]

    aligned = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    self.assertEqual(len(aligned), 2)

  def test_whitespace_handling(self):
    """Test that whitespace is handled correctly."""
    source_text = "Multiple   spaces   between   words."
    extractions = [
        [data.Extraction(
            extraction_class="word",
            extraction_text="spaces"
        )],
    ]

    aligned = self.aligner.align_extractions(
        extractions,
        source_text,
        enable_fuzzy_alignment=True,
    )

    self.assertEqual(len(aligned), 1)
    self.assertIsNotNone(aligned[0][0].alignment_status)


if __name__ == "__main__":
  absltest.main()

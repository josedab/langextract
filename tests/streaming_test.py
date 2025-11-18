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

"""Tests for streaming extraction functionality."""

import asyncio
from unittest import mock

from absl.testing import absltest

from langextract import annotation
from langextract import extraction
from langextract import prompting
from langextract import resolver
from langextract.core import base_model
from langextract.core import data
from langextract.core import events
from langextract.core import format_handler as fh
from langextract.core import types


class AnnotatorStreamTest(absltest.TestCase):
  """Tests for the Annotator.annotate_documents_stream method."""

  def setUp(self):
    """Set up test fixtures."""
    self.mock_language_model = mock.create_autospec(
        base_model.BaseLanguageModel, instance=True
    )
    self.mock_language_model.requires_fence_output = False

    self.prompt_template = prompting.PromptTemplateStructured(
        description="Extract entities"
    )
    self.prompt_template.examples = [
        data.ExampleData(
            text="Hello world",
            extractions=[
                data.Extraction(
                    extraction_class="greeting",
                    extraction_text="Hello",
                )
            ],
        )
    ]

    self.format_handler = fh.FormatHandler(
        format_type=data.FormatType.YAML,
        use_wrapper=True,
        wrapper_key=data.EXTRACTIONS_KEY,
        use_fences=False,
    )

    self.annotator = annotation.Annotator(
        language_model=self.mock_language_model,
        prompt_template=self.prompt_template,
        format_handler=self.format_handler,
    )

    self.resolver = resolver.Resolver(
        format_handler=self.format_handler,
    )

  def test_stream_yields_start_event(self):
    """Test that streaming yields a StartEvent first."""
    self.mock_language_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output="extractions:\n  - greeting: Hello")]
    ]

    document = data.Document(text="Hello world")
    event_stream = self.annotator.annotate_documents_stream(
        documents=[document],
        resolver=self.resolver,
        max_char_buffer=1000,
    )

    first_event = next(event_stream)
    self.assertIsInstance(first_event, events.StartEvent)
    self.assertEqual(first_event.event_type, "start")
    self.assertGreater(first_event.total_chunks, 0)

  def test_stream_yields_chunk_complete_events(self):
    """Test that streaming yields ChunkCompleteEvent for each chunk."""
    self.mock_language_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output="extractions:\n  - greeting: Hello")]
    ]

    document = data.Document(text="Hello world")
    event_stream = list(
        self.annotator.annotate_documents_stream(
            documents=[document],
            resolver=self.resolver,
            max_char_buffer=1000,
        )
    )

    chunk_events = [
        e for e in event_stream if isinstance(e, events.ChunkCompleteEvent)
    ]
    self.assertGreater(len(chunk_events), 0)

  def test_stream_yields_progress_events(self):
    """Test that streaming yields ProgressEvent after each chunk."""
    self.mock_language_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output="extractions:\n  - greeting: Hello")]
    ]

    document = data.Document(text="Hello world")
    event_stream = list(
        self.annotator.annotate_documents_stream(
            documents=[document],
            resolver=self.resolver,
            max_char_buffer=1000,
        )
    )

    progress_events = [
        e for e in event_stream if isinstance(e, events.ProgressEvent)
    ]
    self.assertGreater(len(progress_events), 0)

    # Last progress should be 100%
    last_progress = progress_events[-1]
    self.assertEqual(last_progress.percent, 100.0)

  def test_stream_yields_complete_event(self):
    """Test that streaming yields a CompleteEvent at the end."""
    self.mock_language_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output="extractions:\n  - greeting: Hello")]
    ]

    document = data.Document(text="Hello world")
    event_stream = list(
        self.annotator.annotate_documents_stream(
            documents=[document],
            resolver=self.resolver,
            max_char_buffer=1000,
        )
    )

    complete_events = [
        e for e in event_stream if isinstance(e, events.CompleteEvent)
    ]
    self.assertEqual(len(complete_events), 1)

    complete_event = complete_events[0]
    self.assertIsNotNone(complete_event.document)
    self.assertIsNotNone(complete_event.document.text)

  def test_stream_event_order(self):
    """Test that events are emitted in the correct order."""
    self.mock_language_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output="extractions:\n  - greeting: Hello")]
    ]

    document = data.Document(text="Hello world")
    event_stream = list(
        self.annotator.annotate_documents_stream(
            documents=[document],
            resolver=self.resolver,
            max_char_buffer=1000,
        )
    )

    # First event should be StartEvent
    self.assertIsInstance(event_stream[0], events.StartEvent)

    # Last event should be CompleteEvent
    self.assertIsInstance(event_stream[-1], events.CompleteEvent)

    # Progress events should follow chunk events
    for i, event in enumerate(event_stream):
      if isinstance(event, events.ChunkCompleteEvent):
        # Next event should be ProgressEvent
        if i + 1 < len(event_stream):
          self.assertIsInstance(event_stream[i + 1], events.ProgressEvent)

  def test_stream_multiple_documents(self):
    """Test streaming with multiple documents."""
    self.mock_language_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output="extractions:\n  - greeting: Hello")]
    ]

    documents = [
        data.Document(text="Hello world", document_id="doc1"),
        data.Document(text="Goodbye world", document_id="doc2"),
    ]

    event_stream = list(
        self.annotator.annotate_documents_stream(
            documents=documents,
            resolver=self.resolver,
            max_char_buffer=1000,
        )
    )

    # Should have 2 start events
    start_events = [e for e in event_stream if isinstance(e, events.StartEvent)]
    self.assertEqual(len(start_events), 2)

    # Should have 2 complete events
    complete_events = [
        e for e in event_stream if isinstance(e, events.CompleteEvent)
    ]
    self.assertEqual(len(complete_events), 2)

  def test_stream_with_multiple_chunks(self):
    """Test streaming with a document that requires multiple chunks."""
    # Create a document that will be split into multiple chunks
    long_text = "This is a test sentence. " * 100  # Long enough for multiple chunks

    self.mock_language_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output="extractions:\n  - entity: test")]
    ]

    document = data.Document(text=long_text)
    event_stream = list(
        self.annotator.annotate_documents_stream(
            documents=[document],
            resolver=self.resolver,
            max_char_buffer=100,  # Small buffer to force chunking
        )
    )

    # Should have multiple chunk events
    chunk_events = [
        e for e in event_stream if isinstance(e, events.ChunkCompleteEvent)
    ]
    self.assertGreater(len(chunk_events), 1)

    # Check progress values increase
    progress_events = [
        e for e in event_stream if isinstance(e, events.ProgressEvent)
    ]
    percentages = [e.percent for e in progress_events]
    self.assertEqual(percentages, sorted(percentages))  # Should be increasing
    self.assertEqual(percentages[-1], 100.0)  # Should end at 100%


class ExtractStreamTest(absltest.TestCase):
  """Tests for the extract_stream function."""

  def test_extract_stream_requires_examples(self):
    """Test that extract_stream raises error without examples."""
    with self.assertRaises(ValueError) as context:
      list(extraction.extract_stream("test text", examples=None))

    self.assertIn("Examples are required", str(context.exception))

  @mock.patch("langextract.factory.create_model")
  def test_extract_stream_yields_events(self, mock_create_model):
    """Test that extract_stream yields events."""
    mock_model = mock.create_autospec(
        base_model.BaseLanguageModel, instance=True
    )
    mock_model.requires_fence_output = False
    mock_model.schema = None
    mock_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output='{"extractions": [{"greeting": "Hello"}]}')]
    ]
    mock_create_model.return_value = mock_model

    examples = [
        data.ExampleData(
            text="Hello",
            extractions=[
                data.Extraction(extraction_class="greeting", extraction_text="Hello")
            ],
        )
    ]

    event_stream = list(
        extraction.extract_stream(
            "Hello world",
            prompt_description="Extract greetings",
            examples=examples,
        )
    )

    # Should have events
    self.assertGreater(len(event_stream), 0)

    # Should include start, progress, and complete events
    event_types = {e.event_type for e in event_stream}
    self.assertIn("start", event_types)
    self.assertIn("progress", event_types)
    self.assertIn("complete", event_types)


class ExtractStreamAsyncTest(absltest.TestCase):
  """Tests for the extract_stream_async function."""

  def test_extract_stream_async_requires_examples(self):
    """Test that extract_stream_async raises error without examples."""

    async def run_test():
      events_list = []
      async for event in extraction.extract_stream_async("test", examples=None):
        events_list.append(event)
      return events_list

    with self.assertRaises(ValueError):
      asyncio.run(run_test())

  @mock.patch("langextract.factory.create_model")
  def test_extract_stream_async_yields_events(self, mock_create_model):
    """Test that extract_stream_async yields events asynchronously."""
    mock_model = mock.create_autospec(
        base_model.BaseLanguageModel, instance=True
    )
    mock_model.requires_fence_output = False
    mock_model.schema = None
    mock_model.infer.return_value = [
        [types.ScoredOutput(score=1.0, output='{"extractions": [{"greeting": "Hello"}]}')]
    ]
    mock_create_model.return_value = mock_model

    examples = [
        data.ExampleData(
            text="Hello",
            extractions=[
                data.Extraction(extraction_class="greeting", extraction_text="Hello")
            ],
        )
    ]

    async def run_test():
      events_list = []
      async for event in extraction.extract_stream_async(
          "Hello world",
          prompt_description="Extract greetings",
          examples=examples,
      ):
        events_list.append(event)
      return events_list

    event_stream = asyncio.run(run_test())

    # Should have events
    self.assertGreater(len(event_stream), 0)

    # Should include start, progress, and complete events
    event_types = {e.event_type for e in event_stream}
    self.assertIn("start", event_types)
    self.assertIn("complete", event_types)


class PublicAPITest(absltest.TestCase):
  """Tests for public API exports."""

  def test_streaming_functions_exported(self):
    """Test that streaming functions are exported from langextract."""
    import langextract as lx

    self.assertTrue(hasattr(lx, "extract_stream"))
    self.assertTrue(hasattr(lx, "extract_stream_async"))

  def test_event_types_exported(self):
    """Test that event types are exported from langextract."""
    import langextract as lx

    self.assertTrue(hasattr(lx, "ExtractionEvent"))
    self.assertTrue(hasattr(lx, "StartEvent"))
    self.assertTrue(hasattr(lx, "ChunkCompleteEvent"))
    self.assertTrue(hasattr(lx, "ProgressEvent"))
    self.assertTrue(hasattr(lx, "CompleteEvent"))
    self.assertTrue(hasattr(lx, "ErrorEvent"))


if __name__ == "__main__":
  absltest.main()

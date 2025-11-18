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

"""Tests for streaming extraction events."""

import json
import time
from absl.testing import absltest

from langextract.core import data
from langextract.core import events


class ExtractionEventTest(absltest.TestCase):
  """Tests for the ExtractionEvent base class."""

  def test_event_has_timestamp(self):
    """Test that events are created with a timestamp."""
    event = events.ExtractionEvent(event_type="test")
    self.assertIsInstance(event.timestamp, float)
    self.assertGreater(event.timestamp, 0)

  def test_event_to_dict(self):
    """Test that events can be converted to dictionaries."""
    event = events.ExtractionEvent(event_type="test", timestamp=1234567890.0)
    result = event.to_dict()
    self.assertEqual(result["event_type"], "test")
    self.assertEqual(result["timestamp"], 1234567890.0)


class StartEventTest(absltest.TestCase):
  """Tests for the StartEvent class."""

  def test_start_event_creation(self):
    """Test creating a StartEvent."""
    event = events.StartEvent(
        timestamp=1234567890.0,
        total_chunks=5,
        document_id="doc_123",
    )
    self.assertEqual(event.event_type, "start")
    self.assertEqual(event.total_chunks, 5)
    self.assertEqual(event.document_id, "doc_123")

  def test_start_event_to_dict(self):
    """Test converting StartEvent to dictionary."""
    event = events.StartEvent(
        timestamp=1234567890.0,
        total_chunks=3,
        document_id="doc_abc",
    )
    result = event.to_dict()
    self.assertEqual(result["event_type"], "start")
    self.assertEqual(result["total_chunks"], 3)
    self.assertEqual(result["document_id"], "doc_abc")


class ChunkCompleteEventTest(absltest.TestCase):
  """Tests for the ChunkCompleteEvent class."""

  def test_chunk_complete_event_creation(self):
    """Test creating a ChunkCompleteEvent."""
    extractions = [
        data.Extraction(
            extraction_class="entity",
            extraction_text="test entity",
        )
    ]
    event = events.ChunkCompleteEvent(
        timestamp=1234567890.0,
        chunk_index=1,
        total_chunks=5,
        extractions=extractions,
        document_id="doc_123",
    )
    self.assertEqual(event.event_type, "chunk_complete")
    self.assertEqual(event.chunk_index, 1)
    self.assertEqual(event.total_chunks, 5)
    self.assertEqual(len(event.extractions), 1)
    self.assertEqual(event.document_id, "doc_123")

  def test_chunk_complete_event_to_dict(self):
    """Test converting ChunkCompleteEvent to dictionary."""
    extractions = [
        data.Extraction(
            extraction_class="entity",
            extraction_text="test entity",
            char_interval=data.CharInterval(start_pos=0, end_pos=11),
        )
    ]
    event = events.ChunkCompleteEvent(
        timestamp=1234567890.0,
        chunk_index=0,
        total_chunks=2,
        extractions=extractions,
        document_id="doc_xyz",
    )
    result = event.to_dict()
    self.assertEqual(result["event_type"], "chunk_complete")
    self.assertEqual(result["chunk_index"], 0)
    self.assertEqual(len(result["extractions"]), 1)
    self.assertEqual(result["extractions"][0]["extraction_class"], "entity")
    self.assertEqual(result["extractions"][0]["extraction_text"], "test entity")


class ProgressEventTest(absltest.TestCase):
  """Tests for the ProgressEvent class."""

  def test_progress_event_creation(self):
    """Test creating a ProgressEvent."""
    event = events.ProgressEvent(
        timestamp=1234567890.0,
        completed=3,
        total=10,
        percent=30.0,
    )
    self.assertEqual(event.event_type, "progress")
    self.assertEqual(event.completed, 3)
    self.assertEqual(event.total, 10)
    self.assertEqual(event.percent, 30.0)

  def test_progress_event_to_dict(self):
    """Test converting ProgressEvent to dictionary."""
    event = events.ProgressEvent(
        timestamp=1234567890.0,
        completed=5,
        total=5,
        percent=100.0,
    )
    result = event.to_dict()
    self.assertEqual(result["event_type"], "progress")
    self.assertEqual(result["percent"], 100.0)


class CompleteEventTest(absltest.TestCase):
  """Tests for the CompleteEvent class."""

  def test_complete_event_creation(self):
    """Test creating a CompleteEvent."""
    annotated_doc = data.AnnotatedDocument(
        document_id="doc_123",
        extractions=[
            data.Extraction(
                extraction_class="entity",
                extraction_text="test",
            )
        ],
        text="test text",
    )
    event = events.CompleteEvent(
        timestamp=1234567890.0,
        document=annotated_doc,
    )
    self.assertEqual(event.event_type, "complete")
    self.assertIsNotNone(event.document)
    self.assertEqual(len(event.document.extractions), 1)

  def test_complete_event_to_dict(self):
    """Test converting CompleteEvent to dictionary."""
    annotated_doc = data.AnnotatedDocument(
        document_id="doc_123",
        extractions=[
            data.Extraction(
                extraction_class="entity",
                extraction_text="test",
            )
        ],
        text="test text",
    )
    event = events.CompleteEvent(
        timestamp=1234567890.0,
        document=annotated_doc,
    )
    result = event.to_dict()
    self.assertEqual(result["event_type"], "complete")
    self.assertEqual(result["document"]["document_id"], "doc_123")
    self.assertEqual(result["document"]["text"], "test text")
    self.assertEqual(len(result["document"]["extractions"]), 1)


class ErrorEventTest(absltest.TestCase):
  """Tests for the ErrorEvent class."""

  def test_error_event_creation(self):
    """Test creating an ErrorEvent."""
    event = events.ErrorEvent(
        timestamp=1234567890.0,
        error="Something went wrong",
        chunk_index=2,
    )
    self.assertEqual(event.event_type, "error")
    self.assertEqual(event.error, "Something went wrong")
    self.assertEqual(event.chunk_index, 2)

  def test_error_event_without_chunk_index(self):
    """Test creating an ErrorEvent without chunk index."""
    event = events.ErrorEvent(
        timestamp=1234567890.0,
        error="General error",
    )
    self.assertEqual(event.event_type, "error")
    self.assertIsNone(event.chunk_index)

  def test_error_event_to_dict(self):
    """Test converting ErrorEvent to dictionary."""
    event = events.ErrorEvent(
        timestamp=1234567890.0,
        error="Test error",
        chunk_index=1,
    )
    result = event.to_dict()
    self.assertEqual(result["event_type"], "error")
    self.assertEqual(result["error"], "Test error")
    self.assertEqual(result["chunk_index"], 1)


class EventSerializationTest(absltest.TestCase):
  """Tests for event serialization to JSON."""

  def test_events_are_json_serializable(self):
    """Test that all event types can be serialized to JSON."""
    extraction = data.Extraction(
        extraction_class="test",
        extraction_text="value",
        char_interval=data.CharInterval(start_pos=0, end_pos=5),
        alignment_status=data.AlignmentStatus.MATCH_EXACT,
    )
    annotated_doc = data.AnnotatedDocument(
        document_id="doc_123",
        extractions=[extraction],
        text="value",
    )

    test_events = [
        events.StartEvent(
            timestamp=1234567890.0,
            total_chunks=5,
            document_id="doc_123",
        ),
        events.ChunkCompleteEvent(
            timestamp=1234567890.0,
            chunk_index=0,
            total_chunks=5,
            extractions=[extraction],
            document_id="doc_123",
        ),
        events.ProgressEvent(
            timestamp=1234567890.0,
            completed=1,
            total=5,
            percent=20.0,
        ),
        events.CompleteEvent(
            timestamp=1234567890.0,
            document=annotated_doc,
        ),
        events.ErrorEvent(
            timestamp=1234567890.0,
            error="Test error",
            chunk_index=0,
        ),
    ]

    for event in test_events:
      event_dict = event.to_dict()
      # Should not raise
      json_str = json.dumps(event_dict)
      self.assertIsInstance(json_str, str)

      # Should round-trip
      parsed = json.loads(json_str)
      self.assertEqual(parsed["event_type"], event.event_type)


if __name__ == "__main__":
  absltest.main()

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

"""Event types for streaming extraction output."""
from __future__ import annotations

import dataclasses
import time
from typing import Any, Literal

from langextract.core import data

__all__ = [
    "ExtractionEvent",
    "StartEvent",
    "ChunkCompleteEvent",
    "ProgressEvent",
    "CompleteEvent",
    "ErrorEvent",
]


@dataclasses.dataclass
class ExtractionEvent:
  """Base event for streaming extraction.

  Attributes:
    event_type: The type of the event.
    timestamp: Unix timestamp when the event was created.
  """

  event_type: str
  timestamp: float = dataclasses.field(default_factory=time.time)

  def to_dict(self) -> dict[str, Any]:
    """Convert the event to a dictionary for serialization."""
    # Build dict manually to handle special types before asdict conversion
    result: dict[str, Any] = {
        "event_type": self.event_type,
        "timestamp": self.timestamp,
    }

    # Add additional fields for subclasses
    for field in dataclasses.fields(self):
      if field.name in ("event_type", "timestamp"):
        continue
      value = getattr(self, field.name)
      result[field.name] = self._serialize_value(value)

    return result

  def _serialize_value(self, obj: Any) -> Any:
    """Serialize a value for JSON compatibility."""
    if obj is None:
      return None
    elif isinstance(obj, (str, int, float, bool)):
      return obj
    elif isinstance(obj, dict):
      return {k: self._serialize_value(v) for k, v in obj.items()}
    elif isinstance(obj, list):
      return [self._serialize_value(item) for item in obj]
    elif isinstance(obj, data.AnnotatedDocument):
      return {
          "document_id": obj.document_id,
          "text": obj.text,
          "extractions": [
              self._serialize_extraction(e) for e in (obj.extractions or [])
          ],
      }
    elif isinstance(obj, data.Extraction):
      return self._serialize_extraction(obj)
    elif isinstance(obj, data.CharInterval):
      return {"start_pos": obj.start_pos, "end_pos": obj.end_pos}
    elif hasattr(obj, "value"):  # Enum
      return obj.value
    else:
      return obj

  def _serialize_extraction(self, ext: data.Extraction) -> dict[str, Any]:
    """Serialize an Extraction object."""
    return {
        "extraction_class": ext.extraction_class,
        "extraction_text": ext.extraction_text,
        "char_interval": (
            {"start_pos": ext.char_interval.start_pos, "end_pos": ext.char_interval.end_pos}
            if ext.char_interval
            else None
        ),
        "alignment_status": ext.alignment_status.value if ext.alignment_status else None,
        "extraction_index": ext.extraction_index,
        "group_index": ext.group_index,
        "description": ext.description,
        "attributes": ext.attributes,
    }


@dataclasses.dataclass
class StartEvent(ExtractionEvent):
  """Event emitted when extraction starts.

  Attributes:
    total_chunks: Total number of chunks to process.
    document_id: ID of the document being processed.
  """

  event_type: Literal["start"] = "start"
  total_chunks: int = 0
  document_id: str = ""


@dataclasses.dataclass
class ChunkCompleteEvent(ExtractionEvent):
  """Event emitted when a single chunk completes processing.

  Attributes:
    chunk_index: Index of the completed chunk.
    total_chunks: Total number of chunks.
    extractions: Extractions found in this chunk.
    document_id: ID of the document being processed.
  """

  event_type: Literal["chunk_complete"] = "chunk_complete"
  chunk_index: int = 0
  total_chunks: int = 0
  extractions: list[data.Extraction] = dataclasses.field(default_factory=list)
  document_id: str = ""


@dataclasses.dataclass
class ProgressEvent(ExtractionEvent):
  """Event emitted to report progress.

  Attributes:
    completed: Number of chunks completed.
    total: Total number of chunks.
    percent: Completion percentage.
  """

  event_type: Literal["progress"] = "progress"
  completed: int = 0
  total: int = 0
  percent: float = 0.0


@dataclasses.dataclass
class CompleteEvent(ExtractionEvent):
  """Event emitted when extraction completes.

  Attributes:
    document: The fully annotated document.
  """

  event_type: Literal["complete"] = "complete"
  document: data.AnnotatedDocument | None = None


@dataclasses.dataclass
class ErrorEvent(ExtractionEvent):
  """Event emitted when an error occurs.

  Attributes:
    error: Description of the error.
    chunk_index: Index of the chunk where error occurred (if applicable).
  """

  event_type: Literal["error"] = "error"
  error: str = ""
  chunk_index: int | None = None

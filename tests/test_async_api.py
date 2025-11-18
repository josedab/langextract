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

"""Tests for async API methods."""

import asyncio
from unittest import mock

from absl.testing import absltest

from langextract.core import base_model
from langextract.core import types
from langextract.providers import gemini
from langextract.providers import openai as openai_provider
from langextract.providers import ollama


class TestBaseModelAsyncMethods(absltest.TestCase):
  """Tests for BaseLanguageModel async methods."""

  def test_infer_async_default_implementation(self):
    """Test default infer_async wraps sync infer."""

    class TestModel(base_model.BaseLanguageModel):

      def infer(self, batch_prompts, **kwargs):
        for prompt in batch_prompts:
          yield [types.ScoredOutput(score=1.0, output=f"response:{prompt}")]

    model = TestModel()

    async def run_test():
      results = []
      async for output in model.infer_async(["test1", "test2"]):
        results.append(output)
      return results

    results = asyncio.run(run_test())
    self.assertEqual(2, len(results))
    self.assertEqual("response:test1", results[0][0].output)
    self.assertEqual("response:test2", results[1][0].output)

  def test_infer_batch_async(self):
    """Test infer_batch_async convenience method."""

    class TestModel(base_model.BaseLanguageModel):

      def infer(self, batch_prompts, **kwargs):
        for prompt in batch_prompts:
          yield [types.ScoredOutput(score=1.0, output=f"response:{prompt}")]

    model = TestModel()

    async def run_test():
      return await model.infer_batch_async(["test1", "test2"])

    results = asyncio.run(run_test())
    self.assertEqual(2, len(results))
    self.assertEqual("response:test1", results[0][0].output)
    self.assertEqual("response:test2", results[1][0].output)


class TestGeminiAsyncMethods(absltest.TestCase):
  """Tests for Gemini provider async methods."""

  @mock.patch("google.genai.Client")
  def test_gemini_infer_async(self, mock_client_class):
    """Test Gemini async inference."""
    # Setup mock
    mock_client = mock.MagicMock()
    mock_client_class.return_value = mock_client

    # Create async response mock
    async def mock_generate_content_async(*args, **kwargs):
      response = mock.MagicMock()
      response.text = '{"extractions": []}'
      return response

    mock_client.aio.models.generate_content = mock_generate_content_async

    model = gemini.GeminiLanguageModel(
        model_id="gemini-2.5-flash",
        api_key="test-key",
    )

    async def run_test():
      results = []
      async for output in model.infer_async(["test prompt"]):
        results.append(output)
      return results

    results = asyncio.run(run_test())
    self.assertEqual(1, len(results))
    self.assertEqual('{"extractions": []}', results[0][0].output)


class TestOpenAIAsyncMethods(absltest.TestCase):
  """Tests for OpenAI provider async methods."""

  @mock.patch("openai.AsyncOpenAI")
  @mock.patch("openai.OpenAI")
  def test_openai_infer_async(self, mock_sync_client, mock_async_client):
    """Test OpenAI async inference."""
    # Setup mock
    mock_client_instance = mock.MagicMock()
    mock_async_client.return_value = mock_client_instance

    # Create async response mock
    async def mock_create(*args, **kwargs):
      response = mock.MagicMock()
      response.choices = [mock.MagicMock()]
      response.choices[0].message.content = '{"extractions": []}'
      return response

    mock_client_instance.chat.completions.create = mock_create

    model = openai_provider.OpenAILanguageModel(
        model_id="gpt-4o-mini",
        api_key="test-key",
    )

    async def run_test():
      results = []
      async for output in model.infer_async(["test prompt"]):
        results.append(output)
      return results

    results = asyncio.run(run_test())
    self.assertEqual(1, len(results))
    self.assertEqual('{"extractions": []}', results[0][0].output)


class TestOllamaAsyncMethods(absltest.TestCase):
  """Tests for Ollama provider async methods."""

  @mock.patch("aiohttp.ClientSession")
  def test_ollama_infer_async(self, mock_session_class):
    """Test Ollama async inference."""

    # Create async context manager mock
    async def mock_post(*args, **kwargs):
      response = mock.MagicMock()
      response.status = 200

      async def json_response():
        return {"response": '{"extractions": []}'}

      response.json = json_response
      return response

    mock_session = mock.MagicMock()
    mock_session.__aenter__ = mock.AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = mock.AsyncMock()

    mock_post_context = mock.MagicMock()
    mock_post_context.__aenter__ = mock.AsyncMock(
        return_value=mock.MagicMock(
            status=200, json=mock.AsyncMock(return_value={"response": '{"extractions": []}'})
        )
    )
    mock_post_context.__aexit__ = mock.AsyncMock()
    mock_session.post.return_value = mock_post_context

    mock_session_class.return_value = mock_session

    model = ollama.OllamaLanguageModel(
        model_id="gemma2:2b",
        model_url="http://localhost:11434",
    )

    async def run_test():
      results = []
      async for output in model.infer_async(["test prompt"]):
        results.append(output)
      return results

    results = asyncio.run(run_test())
    self.assertEqual(1, len(results))
    self.assertEqual('{"extractions": []}', results[0][0].output)


class TestAsyncConcurrency(absltest.TestCase):
  """Tests for async concurrency behavior."""

  def test_concurrent_async_requests(self):
    """Test that async requests can run concurrently."""

    class TestModel(base_model.BaseLanguageModel):

      def __init__(self):
        super().__init__()
        self.call_count = 0

      def infer(self, batch_prompts, **kwargs):
        for prompt in batch_prompts:
          self.call_count += 1
          yield [types.ScoredOutput(score=1.0, output=f"response:{prompt}")]

    model = TestModel()

    async def process_batch(prompts):
      results = []
      async for output in model.infer_async(prompts):
        results.append(output)
      return results

    async def run_concurrent():
      # Run two batches concurrently
      task1 = process_batch(["a", "b"])
      task2 = process_batch(["c", "d"])
      results = await asyncio.gather(task1, task2)
      return results

    results = asyncio.run(run_concurrent())
    self.assertEqual(2, len(results))
    self.assertEqual(2, len(results[0]))
    self.assertEqual(2, len(results[1]))


class TestAsyncTimeout(absltest.TestCase):
  """Tests for async timeout and cancellation."""

  def test_async_cancellation(self):
    """Test that async operations can be cancelled."""

    class SlowModel(base_model.BaseLanguageModel):

      def infer(self, batch_prompts, **kwargs):
        import time
        time.sleep(10)  # Simulate slow operation
        for prompt in batch_prompts:
          yield [types.ScoredOutput(score=1.0, output=f"response:{prompt}")]

    model = SlowModel()

    async def run_with_timeout():
      try:
        async with asyncio.timeout(0.1):
          async for output in model.infer_async(["test"]):
            pass
        return False  # Should not reach here
      except asyncio.TimeoutError:
        return True  # Expected

    result = asyncio.run(run_with_timeout())
    self.assertTrue(result, "Async operation should be cancellable with timeout")


if __name__ == "__main__":
  absltest.main()

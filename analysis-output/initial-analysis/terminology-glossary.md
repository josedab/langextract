# LangExtract Terminology Glossary

**Commit SHA:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

## Core Concepts

### Extraction

**Definition:** A single piece of structured information extracted from text, including its class, text content, and source position.

**Properties:**
- `extraction_class` - Category/type of the extraction (e.g., "medication", "date")
- `extraction_text` - The actual text extracted from the source
- `char_interval` - Start and end character positions in source
- `attributes` - Additional key-value pairs for the extraction
- `alignment_status` - How the extraction was aligned to source

**Code Location:** `langextract/core/data.py:31`

---

### AnnotatedDocument

**Definition:** A document with its extracted entities and metadata.

**Properties:**
- `document` - The source Document object
- `extractions` - List of Extraction objects
- `metadata` - Additional document-level metadata

**Code Location:** `langextract/core/data.py:116`

---

### Document

**Definition:** A source text document to be processed.

**Properties:**
- `id` - Unique identifier
- `text` - The full text content
- `source` - Origin metadata (file path, URL, etc.)

**Code Location:** `langextract/core/data.py:89`

---

### CharInterval

**Definition:** A character position range in the source text.

**Properties:**
- `start_pos` - Starting character index (inclusive)
- `end_pos` - Ending character index (exclusive)

**Usage:** Every Extraction includes a CharInterval for source grounding.

**Code Location:** `langextract/core/data.py:21`

---

### AlignmentStatus

**Definition:** How an extraction was aligned to the source text.

**Values:**
- `EXACT` - Exact text match found
- `FUZZY` - Similar text found via fuzzy matching
- `NOT_FOUND` - Text not found in source
- `DUPLICATE` - Multiple matches, first used
- `OVERLAPPING` - Merged with overlapping extraction

**Code Location:** `langextract/core/data.py:61`

---

## Provider System

### Provider

**Definition:** An LLM backend implementation that can perform inference.

**Examples:**
- `GeminiLanguageModel` - Google Gemini API
- `OpenAILanguageModel` - OpenAI API
- `OllamaLanguageModel` - Local Ollama models

**Base Class:** `langextract/core/base_model.py:31`

---

### BaseLanguageModel

**Definition:** Abstract base class that all providers must implement.

**Key Methods:**
- `infer(batch_prompts)` - Perform inference on batch of prompts
- `parse_output(output)` - Parse raw LLM output
- `apply_schema(schema)` - Apply structured output constraints
- `get_schema_class()` - Return provider's schema class

**Code Location:** `langextract/core/base_model.py:31`

---

### Provider Router

**Definition:** System for resolving model IDs to provider classes using pattern matching.

**How It Works:**
1. Model ID (e.g., "gemini-2.5-flash") is received
2. Router matches against registered patterns
3. Highest priority matching provider is returned

**Code Location:** `langextract/providers/router.py`

---

### Entry Point

**Definition:** Python packaging mechanism for plugin discovery.

**Usage:** Third-party providers register via entry points:
```toml
[project.entry-points."langextract.providers"]
custom = "my_package:MyLanguageModel"
```

---

## Schema System

### Schema Constraints

**Definition:** Structured output format enforcement by the LLM provider.

**Purpose:** Ensure LLM output matches expected structure (fields, types).

**Support:**
- Gemini: Full support via `response_schema`
- OpenAI: Planned support
- Ollama: No support (uses fenced output)

---

### BaseSchema

**Definition:** Abstract base class for provider-specific schemas.

**Key Methods:**
- `from_examples(examples)` - Build schema from example data
- `to_provider_config()` - Convert to provider-specific format
- `validate_format(format_handler)` - Check compatibility

**Code Location:** `langextract/core/schema.py:38`

---

### Fence Output

**Definition:** LLM output wrapped in code fences (```json ... ```).

**Why Used:**
- Clearer output boundaries
- Easier parsing
- Required when schema constraints unavailable

---

## Processing Pipeline

### Annotator

**Definition:** Main orchestrator for the extraction pipeline.

**Responsibilities:**
- Manage extraction passes
- Batch processing
- Progress tracking
- Result merging

**Code Location:** `langextract/annotation.py`

---

### Chunking

**Definition:** Breaking long documents into smaller pieces for processing.

**Why Needed:**
- LLMs have context limits
- Better extraction quality on focused segments
- Parallel processing capability

**Components:**
- `TextChunk` - A document segment with position info
- `ChunkIterator` - Generator for chunks
- `SentenceIterator` - Sentence-based splitting

**Code Location:** `langextract/chunking.py`

---

### Resolver

**Definition:** Component that parses LLM output and aligns extractions to source text.

**Key Tasks:**
1. Extract content from fences
2. Parse JSON/YAML
3. Create Extraction objects
4. Align text to source positions

**Code Location:** `langextract/resolver.py`

---

### Extraction Pass

**Definition:** A complete extraction cycle over a document.

**Multi-Pass Extraction:**
- Multiple passes can improve recall
- Results are merged (non-overlapping)
- Configurable via `extraction_passes` parameter

---

### Format Handler

**Definition:** Manages JSON/YAML format conversion and validation.

**Properties:**
- `format_type` - JSON or YAML
- `use_wrapper` - Wrap in {"extractions": [...]}
- `use_fences` - Use code fences

**Code Location:** `langextract/core/format_handler.py`

---

## Prompt System

### Prompt Template

**Definition:** Structure for building LLM prompts with instructions and examples.

**Components:**
- `description` - Task instructions
- `examples` - Few-shot examples

**Code Location:** `langextract/prompting.py:39`

---

### ExampleData

**Definition:** A few-shot learning example for prompt construction.

**Properties:**
- `input` - Example input text
- `output` - Expected extraction output

**Code Location:** `langextract/core/data.py:141`

---

### Prompt Validation

**Definition:** Pre-flight checks on prompts and examples.

**Levels:**
- `IGNORE` - No validation
- `WARNING` - Log warnings
- `ERROR` - Raise exceptions

**Checks:**
- Consistent example structure
- Non-empty descriptions
- Valid example outputs

**Code Location:** `langextract/prompt_validation.py`

---

## Configuration

### ModelConfig

**Definition:** Configuration dataclass for model instantiation.

**Properties:**
- `model_id` - Model identifier (e.g., "gemini-2.5-flash")
- `provider` - Explicit provider name (optional)
- `provider_kwargs` - Provider-specific settings

**Code Location:** `langextract/factory.py:35`

---

### API Key Resolution

**Definition:** How API keys are discovered.

**Priority Order:**
1. Explicit `api_key` parameter
2. Provider-specific env var (e.g., `GEMINI_API_KEY`)
3. Generic `LANGEXTRACT_API_KEY` env var

---

### Vertex AI Mode

**Definition:** Using Google Cloud Vertex AI instead of public Gemini API.

**Configuration:**
```python
model_id="gemini-2.5-flash",
language_model_params={"vertexai": True, "project": "...", "location": "..."}
```

**Benefits:**
- Enterprise security
- Batch API access
- VPC integration

---

## Batch Processing

### Batch API

**Definition:** Vertex AI's asynchronous batch processing for cost optimization.

**How It Works:**
1. Requests queued to GCS
2. Vertex processes asynchronously
3. Results retrieved from GCS
4. Cost: ~50% of standard API

**Code Location:** `langextract/providers/gemini_batch.py`

---

### Batch Length

**Definition:** Number of items to process in each inference batch.

**Default:** 10

**Trade-offs:**
- Higher = better throughput
- Lower = better error isolation

---

## Visualization

### Interactive Visualization

**Definition:** HTML output with animated entity highlighting.

**Features:**
- Playback controls
- Color-coded entities
- Hover details
- Multi-document support

**Code Location:** `langextract/visualization.py`

---

## Types

### Constraint

**Definition:** Output constraint passed to the model.

**Types:**
- Schema constraint (Gemini)
- Format constraint (fences)

**Code Location:** `langextract/core/types.py:43`

---

### ScoredOutput

**Definition:** Model output with confidence score.

**Properties:**
- `text` - Raw output text
- `score` - Confidence score (0-1)

**Code Location:** `langextract/core/types.py:54`

---

### FormatType

**Definition:** Enumeration of supported output formats.

**Values:**
- `JSON` - JSON format
- `YAML` - YAML format

**Code Location:** `langextract/core/types.py`

---

## Exceptions

### LangExtractError

**Definition:** Base exception for all LangExtract errors.

**Inheritance:**
```
LangExtractError
├── InferenceError
│   ├── InferenceConfigError
│   ├── InferenceRuntimeError
│   └── InferenceOutputError
├── InvalidDocumentError
├── InternalError
├── ProviderError
├── SchemaError
└── FormatError
    └── FormatParseError
```

**Code Location:** `langextract/core/exceptions.py`

---

## Abbreviations

| Abbreviation | Full Form |
|--------------|-----------|
| LLM | Large Language Model |
| API | Application Programming Interface |
| GCS | Google Cloud Storage |
| LX | LangExtract (import alias) |
| SDK | Software Development Kit |

---

*Generated from commit `5c780e4` on 2025-11-18*

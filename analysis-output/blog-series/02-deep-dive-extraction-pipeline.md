# Deep Dive: The LangExtract Extraction Pipeline

**Part 2 of the LangExtract Technical Deep Dive Series**

*Analysis based on commit [5c780e4](https://github.com/google/langextract/tree/5c780e429eb70970d9c093707d4fb439e96cdbbf)*

---

## What You'll Learn

- How text flows through the complete extraction pipeline
- The chunking strategy for long documents
- How prompts are constructed with few-shot examples
- The alignment algorithm that enables source grounding

---

## Introduction

In Part 1, we explored LangExtract's architecture and core data structures. Now we'll trace exactly how text becomes grounded extractions. This is where the magic happens—and where most of the complexity lives.

We'll follow a document through every stage: input → chunking → prompting → inference → resolution → alignment → output.

## The Extraction Entry Point

Everything starts with the [`extract()`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/extraction.py#L67) function:

```python
def extract(
    text_or_documents: str | Document | Sequence[Document],
    prompt_description: str | None = None,
    examples: Sequence[dict | ExampleData] | None = None,
    model_id: str = "gemini-2.5-flash",
    api_key: str | None = None,
    max_char_buffer: int = 1000,
    temperature: float | None = None,
    use_schema_constraints: bool = True,
    batch_length: int = 10,
    max_workers: int = 10,
    extraction_passes: int = 1,
    **kwargs
) -> AnnotatedDocument | list[AnnotatedDocument]:
```

Let's trace what happens when we call:

```python
result = lx.extract(
    "Patient takes Metformin 500mg and Aspirin 100mg daily.",
    prompt_description="Extract medications with dosage",
    examples=[{
        "input": "She takes Lisinopril 10mg.",
        "output": [{"medication": "Lisinopril", "dosage": "10mg"}]
    }],
    model_id="gemini-2.5-flash"
)
```

## Stage 1: Document Preparation

First, the input is normalized to `Document` objects:

```python
# From extraction.py
if isinstance(text_or_documents, str):
    documents = [Document(id="doc_0", text=text_or_documents)]
elif isinstance(text_or_documents, Document):
    documents = [text_or_documents]
else:
    documents = list(text_or_documents)
```

Each `Document` gets a unique ID for tracking through the pipeline.

## Stage 2: Model Creation

The factory creates the appropriate provider:

```python
# From factory.py
model = create_model_from_id(
    model_id=model_id,
    api_key=api_key,
    examples=examples,
    use_schema_constraints=use_schema_constraints,
    **kwargs
)
```

This involves:
1. Resolving `"gemini-2.5-flash"` to `GeminiLanguageModel`
2. Injecting API key from environment if not provided
3. Building a schema from examples if `use_schema_constraints=True`
4. Instantiating the provider with configuration

## Stage 3: Chunking

Long documents need to be split. The [`ChunkIterator`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/chunking.py) handles this:

```python
class ChunkIterator:
    """Iterate over document chunks with token-aware splitting."""

    def __init__(
        self,
        document: Document,
        max_char_buffer: int = 1000,
        tokenizer: Callable | None = None
    ):
        self.document = document
        self.max_char_buffer = max_char_buffer
```

### The Chunking Algorithm

The chunking strategy is sentence-aware:

```mermaid
graph LR
    A[Full Document] --> B[Split by Sentences]
    B --> C[Group Until Max Chars]
    C --> D[Create TextChunk]
    D --> E[Track Char Offsets]
```

Here's the key logic from [`chunking.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/chunking.py):

```python
def _create_chunks(self) -> Iterator[TextChunk]:
    """Create chunks from document text."""
    sentences = self._split_into_sentences(self.document.text)

    current_chunk = []
    current_length = 0
    chunk_start = 0

    for sentence, start, end in sentences:
        if current_length + len(sentence) > self.max_char_buffer:
            # Yield current chunk
            yield TextChunk(
                text="".join(current_chunk),
                char_interval=CharInterval(chunk_start, chunk_start + current_length),
                document_id=self.document.id
            )
            # Start new chunk
            current_chunk = [sentence]
            current_length = len(sentence)
            chunk_start = start
        else:
            current_chunk.append(sentence)
            current_length += len(sentence)
```

**Why sentence-aware?**

Breaking mid-sentence causes problems:
- "Patient takes Metformin 500" | "mg daily" → The dosage gets split
- Sentence boundaries are natural extraction boundaries

### TextChunk Structure

Each chunk tracks its position:

```python
@dataclasses.dataclass
class TextChunk:
    text: str                    # Chunk content
    char_interval: CharInterval  # Position in source
    document_id: str             # Parent document
    token_interval: TokenInterval | None = None  # Optional token positions
```

The `char_interval` is crucial—it lets us map extraction positions back to the original document.

## Stage 4: Prompt Construction

For each chunk, we build a prompt using [`PromptTemplateStructured`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/prompting.py):

```python
@dataclasses.dataclass
class PromptTemplateStructured:
    description: str
    examples: list[ExampleData] = dataclasses.field(default_factory=list)

    def render(self, input_text: str) -> str:
        """Render the full prompt with examples and input."""
        parts = []

        # Task description
        parts.append(f"Task: {self.description}\n")

        # Few-shot examples
        for i, example in enumerate(self.examples):
            parts.append(f"Example {i+1}:")
            parts.append(f"Input: {example.input}")
            parts.append(f"Output: {self._format_output(example.output)}\n")

        # Current input
        parts.append(f"Input: {input_text}")
        parts.append("Output:")

        return "\n".join(parts)
```

### The Generated Prompt

For our example, the prompt looks like:

```
Task: Extract medications with dosage

Example 1:
Input: She takes Lisinopril 10mg.
Output: [{"medication": "Lisinopril", "dosage": "10mg"}]

Input: Patient takes Metformin 500mg and Aspirin 100mg daily.
Output:
```

### Prompt Validation

Before inference, prompts are validated in [`prompt_validation.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/prompt_validation.py):

```python
def validate_prompt(
    description: str,
    examples: list[ExampleData],
    level: PromptValidationLevel = PromptValidationLevel.WARNING
) -> list[str]:
    """Validate prompt quality and consistency."""
    issues = []

    # Check for empty description
    if not description.strip():
        issues.append("Prompt description is empty")

    # Check example consistency
    if examples:
        keys = set(examples[0].output[0].keys())
        for example in examples[1:]:
            if set(example.output[0].keys()) != keys:
                issues.append("Inconsistent keys across examples")

    return issues
```

This catches common mistakes before wasting API calls.

## Stage 5: Inference

The [`Annotator`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/annotation.py) orchestrates batch inference:

```python
class Annotator:
    """Orchestrates the extraction pipeline."""

    def __init__(
        self,
        language_model: BaseLanguageModel,
        prompt_template: PromptTemplateStructured,
        format_handler: FormatHandler
    ):
        self.language_model = language_model
        self.prompt_template = prompt_template
        self.format_handler = format_handler

    def annotate_documents(
        self,
        documents: list[Document],
        batch_length: int = 10,
        max_workers: int = 10,
        extraction_passes: int = 1
    ) -> list[AnnotatedDocument]:
        """Annotate multiple documents."""
        all_chunks = []
        for doc in documents:
            chunks = list(ChunkIterator(doc))
            all_chunks.extend(chunks)

        # Batch inference
        prompts = [self.prompt_template.render(chunk.text) for chunk in all_chunks]
        results = list(self.language_model.infer(prompts))

        # Process results
        return self._process_results(all_chunks, results)
```

### Batch Processing

The provider handles batching internally. For Gemini, this means concurrent API calls:

```python
# From gemini.py
async def _infer_batch(self, prompts: list[str]) -> list[ScoredOutput]:
    """Run inference on a batch concurrently."""
    async with aiohttp.ClientSession() as session:
        tasks = [self._infer_single(session, p) for p in prompts]
        return await asyncio.gather(*tasks)
```

The `batch_length` and `max_workers` parameters control concurrency.

## Stage 6: Resolution

This is where the complexity lives. The [`Resolver`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/resolver.py) parses LLM output and creates extractions:

```python
class Resolver:
    """Parse LLM output into extractions."""

    def resolve(
        self,
        input_text: str,
        raw_output: str,
        char_offset: int = 0
    ) -> list[Extraction]:
        """Parse output and align to source."""

        # 1. Extract from fences if present
        content = self._extract_from_fences(raw_output)

        # 2. Parse JSON/YAML
        parsed = self._parse_format(content)

        # 3. Create extractions
        extractions = self._build_extractions(parsed)

        # 4. Align to source text
        aligned = self._align_extractions(extractions, input_text, char_offset)

        return aligned
```

### Fence Extraction

LLM output often comes wrapped in code fences:

```
```json
[{"medication": "Metformin", "dosage": "500mg"}]
```
```

The resolver strips these:

```python
def _extract_from_fences(self, text: str) -> str:
    """Extract content from code fences."""
    pattern = r'```(?:json|yaml)?\n?(.*?)\n?```'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text
```

### Format Parsing

The [`FormatHandler`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/core/format_handler.py) parses JSON or YAML:

```python
class FormatHandler:
    """Handle JSON/YAML parsing and serialization."""

    def parse(self, text: str) -> Any:
        """Parse text to structured data."""
        if self.format_type == FormatType.JSON:
            return json.loads(text)
        else:
            return yaml.safe_load(text)
```

## Stage 7: Alignment

Here's where source grounding happens. The alignment algorithm finds where extracted text appears in the source:

```python
def _align_extractions(
    self,
    extractions: list[Extraction],
    source_text: str,
    char_offset: int
) -> list[Extraction]:
    """Align extractions to source text positions."""
    aligned = []

    for extraction in extractions:
        text = extraction.extraction_text

        # Try exact match first
        pos = source_text.find(text)
        if pos != -1:
            aligned.append(dataclasses.replace(
                extraction,
                char_interval=CharInterval(
                    char_offset + pos,
                    char_offset + pos + len(text)
                ),
                alignment_status=AlignmentStatus.EXACT
            ))
            continue

        # Try fuzzy match
        best_match = self._fuzzy_find(text, source_text)
        if best_match and best_match.score >= 0.75:
            aligned.append(dataclasses.replace(
                extraction,
                char_interval=CharInterval(
                    char_offset + best_match.start,
                    char_offset + best_match.end
                ),
                alignment_status=AlignmentStatus.FUZZY
            ))
        else:
            # Not found
            aligned.append(dataclasses.replace(
                extraction,
                alignment_status=AlignmentStatus.NOT_FOUND
            ))

    return aligned
```

### Fuzzy Matching

When exact matches fail (LLM paraphrasing), fuzzy matching helps:

```python
def _fuzzy_find(self, needle: str, haystack: str) -> FuzzyMatch | None:
    """Find best fuzzy match using sequence matcher."""
    best_score = 0
    best_match = None

    # Sliding window over haystack
    for i in range(len(haystack) - len(needle) + 1):
        window = haystack[i:i + len(needle) + 20]  # Allow some slack
        score = SequenceMatcher(None, needle.lower(), window.lower()).ratio()

        if score > best_score:
            best_score = score
            best_match = FuzzyMatch(start=i, end=i + len(needle), score=score)

    return best_match
```

The 0.75 threshold balances precision (finding real matches) with recall (not missing paraphrased text).

## Multi-Pass Extraction

LangExtract supports multiple extraction passes for better recall:

```python
def annotate_documents(
    self,
    documents: list[Document],
    extraction_passes: int = 1
) -> list[AnnotatedDocument]:
    """Run multiple extraction passes and merge results."""

    all_extractions = []

    for pass_num in range(extraction_passes):
        results = self._single_pass(documents)
        all_extractions.append(results)

    # Merge non-overlapping extractions
    merged = self._merge_extractions(all_extractions)
    return merged
```

### Why Multiple Passes?

LLMs can miss things on the first pass. Running again with slight randomness (temperature > 0) can find additional entities. The merge keeps non-overlapping results.

## Complete Data Flow

Let's trace our example through the complete pipeline:

```mermaid
sequenceDiagram
    participant U as User
    participant E as extract()
    participant F as Factory
    participant C as Chunker
    participant P as Prompter
    participant M as Model
    participant R as Resolver
    participant A as Aligner

    U->>E: extract(text, examples)
    E->>F: create_model("gemini-2.5-flash")
    F-->>E: GeminiLanguageModel

    E->>C: ChunkIterator(document)
    C-->>E: [TextChunk]

    E->>P: render(chunk)
    P-->>E: prompt_string

    E->>M: infer([prompts])
    M-->>E: [ScoredOutput]

    E->>R: resolve(output)
    R-->>E: [Extraction]

    E->>A: align(extractions, source)
    A-->>E: [Extraction with positions]

    E-->>U: AnnotatedDocument
```

## Performance Considerations

### Chunking Overhead

Each chunk requires an API call. Too small chunks = many calls + context loss. Too large = hitting token limits.

**Rule of thumb:** `max_char_buffer=1000` is good for ~2 sentences per chunk.

### Batch Efficiency

The `batch_length` parameter controls how many prompts are sent concurrently:

```python
# Process 10 chunks at once
result = lx.extract(long_doc, batch_length=10, max_workers=10)
```

Higher values improve throughput but increase memory usage.

### Alignment Cost

Fuzzy matching is O(n*m) where n = extraction length, m = source length. For very long documents, this can be slow. The algorithm uses a sliding window to bound this.

## Error Handling

The pipeline handles failures gracefully:

```python
try:
    parsed = self.format_handler.parse(output)
except (json.JSONDecodeError, yaml.YAMLError) as e:
    if self.suppress_parse_errors:
        return []  # Skip this chunk
    raise FormatParseError(f"Failed to parse output: {e}")
```

Individual chunk failures don't crash the whole extraction—they're logged and skipped.

## Key Takeaways

1. **The pipeline has 7 stages**: Input → Chunking → Prompting → Inference → Parsing → Alignment → Output

2. **Chunking is sentence-aware** to avoid breaking semantic units

3. **Alignment uses exact then fuzzy matching** with a 0.75 similarity threshold

4. **Multi-pass extraction improves recall** by running multiple times and merging

5. **Each chunk tracks its character offset** so extractions map back to the original document

6. **Batch processing enables concurrency** for better throughput on large documents

## Code to Explore

To understand the pipeline better, read these files in order:

1. [`extraction.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/extraction.py) - Entry point and orchestration
2. [`chunking.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/chunking.py) - Document splitting
3. [`prompting.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/prompting.py) - Prompt construction
4. [`annotation.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/annotation.py) - Pipeline orchestration
5. [`resolver.py`](https://github.com/google/langextract/blob/5c780e429eb70970d9c093707d4fb439e96cdbbf/langextract/resolver.py) - Output parsing and alignment

---

*Next: [Part 3 - Patterns and Practices](03-patterns-practices.md)*

# RFC-0004: OpenAI Structured Output Support

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Commit Reference:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

---

## Summary

Add structured output (JSON mode and function calling) support to the OpenAI provider, achieving parity with Gemini's schema constraint capabilities.

## Motivation

### Problem Statement

Currently, only the Gemini provider supports schema constraints:

```python
# Gemini: Schema constraints work
result = lx.extract(text, model_id="gemini-2.5-flash", use_schema_constraints=True)

# OpenAI: Falls back to fenced output
result = lx.extract(text, model_id="gpt-4o", use_schema_constraints=True)
# Warning: Schema constraints not supported for OpenAI
```

This means:
- OpenAI users get less reliable structured output
- No type validation at the LLM level
- Higher parsing failure rates

### Current Implementation

From `langextract/providers/openai.py`:

```python
class OpenAILanguageModel(BaseLanguageModel):
    def get_schema_class(self):
        return None  # No schema support
```

### Expected Benefit

With schema support:
- Consistent behavior across providers
- Better output reliability for OpenAI users
- Reduced parsing errors
- Type-safe extractions

## Detailed Design

### OpenAI Schema Class

```python
# langextract/providers/schemas/openai.py

from langextract.core.schema import BaseSchema
from langextract.core.data import ExampleData


class OpenAISchema(BaseSchema):
    """Schema for OpenAI structured output."""

    def __init__(self, schema_dict: dict):
        self._schema_dict = schema_dict

    @classmethod
    def from_examples(cls, examples_data: list[ExampleData]) -> "OpenAISchema":
        """Build schema from example outputs."""
        if not examples_data:
            return cls({})

        # Infer schema from first example
        first_output = examples_data[0].output
        if isinstance(first_output, list) and first_output:
            properties = {}
            for key, value in first_output[0].items():
                properties[key] = cls._infer_type(value)

            schema = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties.keys()),
                    "additionalProperties": False
                }
            }
        else:
            schema = {}

        return cls(schema)

    @staticmethod
    def _infer_type(value):
        """Infer JSON schema type from Python value."""
        if isinstance(value, str):
            return {"type": "string"}
        elif isinstance(value, int):
            return {"type": "integer"}
        elif isinstance(value, float):
            return {"type": "number"}
        elif isinstance(value, bool):
            return {"type": "boolean"}
        elif isinstance(value, list):
            return {"type": "array", "items": {"type": "string"}}
        else:
            return {"type": "string"}

    def to_provider_config(self) -> dict:
        """Convert to OpenAI response_format."""
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "extraction_response",
                "schema": self._schema_dict,
                "strict": True
            }
        }

    @property
    def requires_raw_output(self) -> bool:
        """Schema handles structure, no fences needed."""
        return False
```

### Updated OpenAI Provider

```python
# langextract/providers/openai.py

from langextract.providers.schemas.openai import OpenAISchema


class OpenAILanguageModel(BaseLanguageModel):
    def __init__(
        self,
        model_id: str = "gpt-4o",
        api_key: str | None = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key)

    def get_schema_class(self):
        """Return OpenAI schema class."""
        return OpenAISchema

    def infer(
        self,
        batch_prompts: Sequence[str],
        **kwargs
    ) -> Iterator[Sequence[ScoredOutput]]:
        """Perform inference with optional structured output."""
        for prompt in batch_prompts:
            messages = [{"role": "user", "content": prompt}]

            # Build request parameters
            params = {
                "model": self.model_id,
                "messages": messages,
                "temperature": kwargs.get("temperature", 0)
            }

            # Add structured output if schema applied
            if self._schema:
                params["response_format"] = self._schema.to_provider_config()

            response = self.client.chat.completions.create(**params)
            text = response.choices[0].message.content

            yield [ScoredOutput(text=text, score=1.0)]

    @property
    def requires_fence_output(self) -> bool:
        """No fences needed with schema constraint."""
        if self._schema:
            return False
        return True
```

### Wrapper Mode Support

OpenAI's JSON mode requires a specific response structure:

```python
# In OpenAISchema
def to_provider_config(self) -> dict:
    """Support both JSON mode and JSON schema."""
    if self._use_json_schema:
        # New JSON Schema mode (GPT-4o and later)
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "extraction_response",
                "schema": self._schema_dict,
                "strict": True
            }
        }
    else:
        # Legacy JSON mode
        return {"type": "json_object"}
```

## Example Usage

### Basic Usage

```python
import langextract as lx

result = lx.extract(
    text,
    prompt_description="Extract medications",
    examples=[{
        "input": "Patient takes Aspirin 100mg.",
        "output": [{"medication": "Aspirin", "dosage": "100mg"}]
    }],
    model_id="gpt-4o",
    use_schema_constraints=True  # Now works!
)

# Output is guaranteed to match schema
for extraction in result.extractions:
    print(extraction.attributes["medication"])  # Always present
    print(extraction.attributes["dosage"])       # Always present
```

### Custom Schema

```python
from langextract.providers.schemas.openai import OpenAISchema

# Define custom schema
custom_schema = OpenAISchema({
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "entity": {"type": "string"},
            "confidence": {"type": "number"}
        },
        "required": ["entity", "confidence"]
    }
})

# Apply to model
model = lx.factory.create_model_from_id("gpt-4o")
model.apply_schema(custom_schema)

result = lx.extract(text, model=model, ...)
```

## Implementation Plan

### Phase 1: Schema Implementation (2 days)
1. Create `OpenAISchema` class
2. Implement `from_examples` with type inference
3. Implement `to_provider_config` for both modes

### Phase 2: Provider Update (2 days)
1. Add `get_schema_class` to OpenAI provider
2. Update `infer` to use response_format
3. Handle fence output correctly

### Phase 3: Testing (2 days)
1. Unit tests for schema generation
2. Integration tests with OpenAI API
3. Parity tests with Gemini

### Phase 4: Documentation (1 day)
1. Update provider documentation
2. Add examples
3. Document limitations

### Total Effort: 7 dev-days

## Backwards Compatibility

**Fully backwards compatible.** OpenAI provider works without changes.

Before:
```python
# Falls back to fenced output (works)
result = lx.extract(text, model_id="gpt-4o", use_schema_constraints=True)
```

After:
```python
# Uses structured output (better)
result = lx.extract(text, model_id="gpt-4o", use_schema_constraints=True)
```

## Alternatives Considered

### 1. Function Calling Instead of JSON Schema

**Considered but secondary.** JSON Schema is more aligned with extraction use case.

### 2. Pydantic Schema Definition

**Considered.** Could be added as additional option alongside examples-based inference.

### 3. No Schema, Better Prompting

**Rejected.** Schema constraints are more reliable than prompting alone.

## Open Questions

1. **Which models support JSON Schema mode?**
   - GPT-4o, GPT-4o-mini: Full support
   - GPT-4: JSON mode only
   - Need version detection

2. **How to handle schema validation errors?**
   - OpenAI may return errors for invalid schemas
   - Need clear error messages

3. **Support for nested objects?**
   - Current implementation is flat
   - May need recursive type inference

4. **Optional fields support?**
   - Current implementation makes all fields required
   - May want to mark some optional

## Success Criteria

- [ ] `use_schema_constraints=True` works with OpenAI
- [ ] Schema inferred correctly from examples
- [ ] Output matches schema structure
- [ ] <5% increase in API errors
- [ ] Parity with Gemini schema behavior
- [ ] Clear error messages for unsupported models

## Stakeholder Approvals

- [ ] Core maintainers
- [ ] OpenAI provider maintainer
- [ ] Documentation team

---

*RFC-0004 | Strategic | ~7 dev-days*

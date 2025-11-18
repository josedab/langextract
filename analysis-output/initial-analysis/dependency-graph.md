# LangExtract Dependency Graph

**Commit SHA:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

## Internal Module Dependencies

### High-Level Flow

```mermaid
graph TB
    subgraph "API Layer"
        extract["extraction.py<br/>extract()"]
        visualize["visualization.py<br/>visualize()"]
    end

    subgraph "Orchestration"
        annotator["annotation.py<br/>Annotator"]
    end

    subgraph "Processing"
        prompting["prompting.py"]
        resolver["resolver.py"]
        chunking["chunking.py"]
    end

    subgraph "Model Layer"
        factory["factory.py"]
        plugins["plugins.py"]
        router["providers/router.py"]
    end

    subgraph "Providers"
        gemini["gemini.py"]
        openai["openai.py"]
        ollama["ollama.py"]
        batch["gemini_batch.py"]
    end

    subgraph "Core"
        base_model["core/base_model.py"]
        data["core/data.py"]
        schema["core/schema.py"]
        format["core/format_handler.py"]
        tokenizer["core/tokenizer.py"]
    end

    extract --> factory
    extract --> annotator
    extract --> prompting
    visualize --> data

    annotator --> prompting
    annotator --> resolver
    annotator --> chunking

    factory --> router
    factory --> plugins
    router --> gemini
    router --> openai
    router --> ollama

    gemini --> base_model
    gemini --> batch
    openai --> base_model
    ollama --> base_model

    resolver --> format
    resolver --> tokenizer
    chunking --> tokenizer

    base_model --> data
    base_model --> schema
```

## External Dependencies

### Production Dependencies Graph

```mermaid
graph LR
    subgraph "LLM Providers"
        google_genai["google-genai<br/>>=1.39.0"]
        openai_lib["openai<br/>>=1.50.0"]
    end

    subgraph "Cloud Storage"
        gcs["google-cloud-storage<br/>>=2.14.0"]
    end

    subgraph "Data Processing"
        pandas["pandas<br/>>=1.3.0"]
        numpy["numpy<br/>>=1.20.0"]
        more_iter["more-itertools<br/>>=8.0.0"]
    end

    subgraph "HTTP/Async"
        aiohttp["aiohttp<br/>>=3.8.0"]
        requests["requests<br/>>=2.25.0"]
        async_timeout["async_timeout<br/>>=4.0.0"]
    end

    subgraph "Schema & Config"
        pydantic["pydantic<br/>>=1.8.0"]
        pyyaml["PyYAML<br/>>=6.0"]
        ml_collections["ml-collections<br/>>=0.1.0"]
        python_dotenv["python-dotenv<br/>>=0.19.0"]
    end

    subgraph "Infrastructure"
        absl["absl-py<br/>>=1.0.0"]
        tqdm["tqdm<br/>>=4.64.0"]
        typing_ext["typing-extensions<br/>>=4.0.0"]
        exceptiongroup["exceptiongroup<br/>>=1.1.0"]
    end

    langextract --> google_genai
    langextract --> openai_lib
    langextract --> gcs
    langextract --> pandas
    langextract --> pydantic
    langextract --> aiohttp

    pandas --> numpy
```

## Module-to-Dependency Mapping

| Module | Key Dependencies | Purpose |
|--------|-----------------|---------|
| `extraction.py` | pydantic, typing-extensions | Schema validation, type hints |
| `annotation.py` | tqdm, more-itertools | Progress tracking, batching |
| `chunking.py` | more-itertools | Smart iteration |
| `resolver.py` | PyYAML, pydantic | Format parsing, validation |
| `io.py` | pandas, requests | CSV loading, URL fetching |
| `providers/gemini.py` | google-genai, aiohttp | Gemini API, async requests |
| `providers/gemini_batch.py` | google-cloud-storage | GCS for batch results |
| `providers/openai.py` | openai | OpenAI API |
| `providers/ollama.py` | aiohttp, async_timeout | Ollama HTTP API |
| `visualization.py` | (none external) | Pure Python HTML generation |
| `core/format_handler.py` | PyYAML | YAML parsing |
| `core/tokenizer.py` | (none external) | Pure Python |
| `factory.py` | python-dotenv | Environment variables |

## Import Constraints

The project enforces architectural boundaries using import-linter:

### Constraint 1: Core Independence

```
langextract.core → CANNOT import → langextract.providers
                                   langextract.annotation
                                   langextract.chunking
                                   langextract.prompting
                                   langextract.resolver
```

### Constraint 2: Provider Isolation

```
langextract.providers → CANNOT import → langextract.inference
```

## Dependency Classification

### Heavy Dependencies (>10MB installed)

| Package | Size | Transitive Deps | Risk |
|---------|------|-----------------|------|
| google-genai | Large | Many Google libs | Breaking changes |
| pandas | ~50MB | numpy, pytz, etc. | Version conflicts |
| numpy | ~30MB | None | ABI compatibility |
| google-cloud-storage | Large | Auth chain | API changes |

### Light Dependencies (<1MB)

| Package | Size | Stability |
|---------|------|-----------|
| tqdm | ~300KB | Very stable |
| PyYAML | ~400KB | Very stable |
| more-itertools | ~200KB | Very stable |
| python-dotenv | ~100KB | Very stable |

## Version Pinning Strategy

**Current Approach:** Minimum version constraints (`>=`)

```toml
# Examples from pyproject.toml
google-genai>=1.39.0
pydantic>=1.8.0
pandas>=1.3.0
```

**Implications:**
- Users get latest compatible versions
- No reproducible builds without lock file
- Potential for version drift in production

**Recommendation:** Add `requirements.lock.txt` for reproducible deployments.

## Dependency Update Frequency

| Package | Last Major Update | Update Risk |
|---------|-------------------|-------------|
| google-genai | Active | Medium (Google API changes) |
| pydantic | v2.0 breaking | High (v1 vs v2) |
| pandas | 2.x series | Low (stable) |
| openai | 1.x series | Medium (API changes) |

## Security Considerations

### Known Vulnerability Vectors

1. **google-genai** - Auth credential handling
2. **requests** - SSL/TLS configuration
3. **PyYAML** - YAML deserialization (use safe_load)
4. **aiohttp** - Async HTTP security

### Recommendations

- Run `pip-audit` regularly
- Pin known-good versions in production
- Monitor GitHub security advisories

## Optional Dependency Groups

```mermaid
graph TB
    subgraph "Required"
        core["Core<br/>(17 deps)"]
    end

    subgraph "Optional"
        openai_extra["openai extra<br/>+1 dep"]
        dev_extra["dev extra<br/>+7 deps"]
        test_extra["test extra<br/>+2 deps"]
        notebook_extra["notebook extra<br/>+2 deps"]
    end

    langextract --> core
    langextract -.-> openai_extra
    langextract -.-> dev_extra
    langextract -.-> test_extra
    langextract -.-> notebook_extra
```

---

*Generated from commit `5c780e4` on 2025-11-18*

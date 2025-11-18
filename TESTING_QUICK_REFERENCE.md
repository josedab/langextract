# LangExtract Testing Quick Reference Guide

## Running Tests

### Basic Commands
```bash
# Run all tests
pytest tests

# Run specific test file
pytest tests/factory_test.py

# Run specific test class
pytest tests/factory_test.py::FactoryTest

# Run specific test method
pytest tests/factory_test.py::FactoryTest::test_create_model

# Run with verbose output
pytest -v tests

# Run with extra test summary
pytest -ra tests
```

### Run Tests by Type
```bash
# Unit and integration tests (default, excludes live APIs and pip operations)
pytest -m "not live_api and not requires_pip"

# Live API tests only (requires API keys)
pytest -m "live_api"

# Integration tests only
pytest -m "integration"

# Pip-required tests only
pytest -m "requires_pip"
```

### Using tox for Full Testing
```bash
# Test on all Python versions (3.10, 3.11, 3.12)
tox

# Test on specific Python version
tox -e py311

# Format check
tox -e format

# Lint source code
tox -e lint-src

# Lint test code
tox -e lint-tests

# Live API tests
tox -e live-api

# Ollama integration tests
tox -e ollama-integration

# Plugin tests
tox -e plugin-smoke
tox -e plugin-integration
```

## Code Quality

### Formatting
```bash
# Auto-format code (recommended)
./autoformat.sh

# Manual formatting with isort
isort langextract tests

# Manual formatting with pyink
pyink langextract tests --config pyproject.toml

# Check formatting without changes
pyink langextract tests --check --diff
isort langextract tests --check-only --diff
```

### Linting
```bash
# Lint source code
pylint --rcfile=.pylintrc langextract

# Lint test code
pylint --rcfile=tests/.pylintrc tests

# Check import structure
lint-imports --config pyproject.toml
```

### Pre-commit Hooks
```bash
# Install hooks
pre-commit install

# Run on all files
pre-commit run --all-files

# Run specific hook
pre-commit run isort --all-files
pre-commit run pyink --all-files
```

## Test File Organization

### Test Files by Category

**Core Extraction Tests**:
- annotation_test.py (14 tests)
- inference_test.py (29 tests)
- resolver_test.py (26 tests)

**Schema and Factory Tests**:
- factory_test.py (20 tests)
- schema_test.py (9 tests)
- provider_schema_test.py (20 tests)
- factory_schema_test.py (8 tests)

**Integration Tests**:
- extract_schema_integration_test.py (7 tests)
- provider_plugin_test.py (10 tests)
- test_gemini_batch_api.py (14 tests)

**Live API Tests**:
- test_live_api.py (9 tests - marked with @pytest.mark.live_api)
- test_ollama_integration.py (2 tests)

**Utilities and Configuration**:
- chunking_test.py (15 tests)
- registry_test.py (13 tests)
- init_test.py (13 tests)
- tokenizer_test.py (7 tests)
- prompt_validation_test.py (9 tests)
- progress_test.py (5 tests)
- data_lib_test.py (5 tests)
- extract_precedence_test.py (6 tests)
- format_handler_test.py (3 tests)
- prompting_test.py (2 tests)
- visualization_test.py (5 tests)
- test_kwargs_passthrough.py (17 tests)

## Key Files Reference

| File | Purpose |
|------|---------|
| `pyproject.toml` | pytest config, dependencies, tool configs |
| `tox.ini` | Test environments and commands |
| `.pylintrc` | Main pylint configuration |
| `tests/.pylintrc` | Test-specific pylint relaxations |
| `.pre-commit-config.yaml` | Pre-commit hooks |
| `CONTRIBUTING.md` | Development and testing guide |
| `.github/workflows/ci.yaml` | CI/CD pipeline configuration |

## Mock Patterns Used

### Basic Mock Setup
```python
from unittest import mock
from absl.testing import absltest

class MyTest(absltest.TestCase):
    def setUp(self):
        super().setUp()
        self.mock_obj = self.enter_context(
            mock.patch.object(module, "ClassName", autospec=True)
        )
    
    def test_something(self):
        self.mock_obj.method.return_value = expected_value
        # Test code here
        self.mock_obj.method.assert_called_once_with(arg)
```

### Common Mock Assertions
```python
# Called once with specific args
mock_obj.assert_called_once_with(arg1, arg2)

# Called with any args
mock_obj.assert_called()

# Not called
mock_obj.assert_not_called()

# Call count
self.assertEqual(mock_obj.call_count, 2)

# Multiple calls
mock_obj.assert_has_calls([
    mock.call(arg1),
    mock.call(arg2)
])
```

## Test Markers

### Using Test Markers
```python
import pytest

# Mark as live API test (requires real API)
@pytest.mark.live_api
def test_live_api_call():
    pass

# Mark as requiring pip operations
@pytest.mark.requires_pip
def test_pip_install():
    pass

# Mark as integration test
@pytest.mark.integration
def test_multiple_components():
    pass
```

## Parametrized Tests

### Using absltest.parameterized
```python
from absl.testing import absltest, parameterized

class MyTest(parameterized.TestCase):
    @parameterized.named_parameters(
        dict(testcase_name="case1", input_val=1, expected=2),
        dict(testcase_name="case2", input_val=2, expected=4),
    )
    def test_function(self, input_val, expected):
        result = function_under_test(input_val)
        self.assertEqual(result, expected)
```

## Development Workflow

### 1. Make Changes
```bash
# Edit code
vim langextract/module.py

# Format code
./autoformat.sh
```

### 2. Run Tests Locally
```bash
# Quick test on current Python
pytest tests

# Full test suite
tox
```

### 3. Check Linting
```bash
# Check formatting
pyink langextract tests --check --diff
isort langextract tests --check-only --diff

# Check linting
pylint --rcfile=.pylintrc langextract
pylint --rcfile=tests/.pylintrc tests

# Check imports
lint-imports --config pyproject.toml
```

### 4. Commit and Push
```bash
# Pre-commit hooks run automatically
git commit -m "Fix: description"
git push
```

## Environment Variables for Testing

### Live API Testing
```bash
export GEMINI_API_KEY="your-key"
export OPENAI_API_KEY="your-key"
export GOOGLE_APPLICATION_CREDENTIALS="path/to/credentials.json"
export GOOGLE_CLOUD_PROJECT="project-id"
```

### Batch API Testing
```bash
export VERTEX_PROJECT="project-id"
export GCS_BUCKET="gs://bucket-name"
```

## Troubleshooting

### Common Issues

**Import errors in tests**:
- Ensure you have `pip install -e ".[dev,test]"`
- Check PYTHONPATH includes project root

**Mock not working as expected**:
- Use `autospec=True` to catch method name errors
- Use `self.enter_context()` for proper cleanup
- Verify patch target path is absolute from module perspective

**Formatting conflicts**:
- Run `./autoformat.sh` to auto-fix
- Check `.pylintrc` for formatting-related settings
- pyink uses 2-space indentation, 80-char lines

**Tox environment issues**:
- `tox -r` to recreate environments
- `tox --showconfig` to verify configuration
- Check tox.ini for environment-specific commands

## Configuration Highlights

### Python Version Support
- Minimum: Python 3.10
- Tested: 3.10, 3.11, 3.12
- CI tests all versions

### Code Style (Google Style Guide)
- Line length: 80 characters
- Indentation: 2 spaces (pyink)
- Import order: Google profile (isort)
- Quotes: Majority-based (pyink)

### Testing Standards
- Framework: pytest + absltest
- Mock library: unittest.mock
- Parametrization: absltest.parameterized
- Test discovery: `*_test.py` files in `tests/` directory

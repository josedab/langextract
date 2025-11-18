# RFC-0002: Coverage Tracking Integration

**Status:** Draft
**Author:** Analysis Team
**Created:** 2025-11-18
**Commit Reference:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

---

## Summary

Add coverage.py integration to the test suite to track and report code coverage metrics, enabling data-driven decisions about test quality.

## Motivation

### Problem Statement

LangExtract has 267+ test functions across 24 test files, but there's no visibility into:
- Which code paths are actually tested
- Coverage by module/package
- Untested edge cases
- Coverage trends over time

### Current State

```
Tests:        267 functions
Test LOC:     12,657 lines
Prod LOC:     9,584 lines
Coverage:     Unknown
```

### Expected Benefit

With coverage tracking:
- Identify untested code paths
- Prevent coverage regression
- Guide testing priorities
- Increase confidence in releases

## Detailed Design

### Configuration

Add to `pyproject.toml`:

```toml
[tool.coverage.run]
source = ["langextract"]
branch = true
omit = [
    "langextract/_compat/*",
    "langextract/*/schemas/*",
]

[tool.coverage.report]
exclude_lines = [
    "pragma: no cover",
    "def __repr__",
    "raise NotImplementedError",
    "if TYPE_CHECKING:",
    "if __name__ == .__main__.:",
]
show_missing = true
skip_covered = false
fail_under = 80

[tool.coverage.html]
directory = "coverage_html"

[tool.coverage.xml]
output = "coverage.xml"
```

### Tox Integration

Update `tox.ini`:

```ini
[testenv]
deps =
    pytest>=7.4.0
    pytest-cov>=4.0.0
    coverage[toml]>=7.0.0

commands =
    pytest tests/ --cov=langextract --cov-report=term-missing --cov-report=xml {posargs}

[testenv:coverage-report]
skip_install = true
deps = coverage[toml]>=7.0.0
commands =
    coverage report
    coverage html
    coverage xml
```

### CI Integration

Update `.github/workflows/ci.yaml`:

```yaml
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ['3.10', '3.11', '3.12']

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Install dependencies
        run: |
          pip install -e ".[test]"
          pip install pytest-cov coverage[toml]

      - name: Run tests with coverage
        run: |
          pytest tests/ \
            --cov=langextract \
            --cov-report=xml \
            --cov-report=term-missing \
            -m "not live_api"

      - name: Upload coverage to Codecov
        uses: codecov/codecov-action@v4
        with:
          file: coverage.xml
          flags: unittests
          name: codecov-${{ matrix.python-version }}

  coverage-check:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - name: Check coverage threshold
        run: |
          coverage report --fail-under=80
```

### Coverage Badge

Add to `README.md`:

```markdown
[![codecov](https://codecov.io/gh/google/langextract/branch/main/graph/badge.svg)](https://codecov.io/gh/google/langextract)
```

### Local Development

Add to `autoformat.sh`:

```bash
# Run tests with coverage
echo "Running tests with coverage..."
pytest tests/ --cov=langextract --cov-report=term-missing -m "not live_api"

# Check coverage threshold
coverage report --fail-under=80
```

## Example Usage

### Running Coverage Locally

```bash
# Full coverage report
pytest tests/ --cov=langextract --cov-report=html

# Open HTML report
open coverage_html/index.html

# Check specific module
pytest tests/resolver_test.py --cov=langextract.resolver
```

### Coverage in Pre-commit

```yaml
# .pre-commit-config.yaml (optional)
repos:
  - repo: local
    hooks:
      - id: coverage-check
        name: coverage-check
        entry: pytest --cov=langextract --cov-fail-under=80
        language: system
        pass_filenames: false
        always_run: true
```

### Per-Module Coverage

Example coverage report:

```
Name                                Stmts   Miss  Cover   Missing
-----------------------------------------------------------------
langextract/__init__.py               102      5    95%   87-91
langextract/annotation.py             581     82    86%   123-145, 287-301
langextract/chunking.py               494     23    95%   412-434
langextract/extraction.py             256     12    95%   198-209
langextract/factory.py                250     18    93%   145-162
langextract/resolver.py               933    145    84%   567-612, 789-834
langextract/visualization.py          608    189    69%   ...
-----------------------------------------------------------------
TOTAL                                9584   1234    87%
```

## Implementation Plan

### Phase 1: Configuration (0.5 days)
1. Add coverage configuration to `pyproject.toml`
2. Update `tox.ini` with coverage commands
3. Add pytest-cov to test dependencies

### Phase 2: CI Integration (1 day)
1. Update GitHub Actions workflow
2. Set up Codecov integration
3. Add coverage badge to README

### Phase 3: Documentation (0.5 days)
1. Document coverage commands in CONTRIBUTING.md
2. Add coverage workflow to developer guide
3. Set coverage targets per module

### Total Effort: 2-3 dev-days

## Backwards Compatibility

**No breaking changes.** Coverage is additive to the test infrastructure.

## Alternatives Considered

### 1. Different Coverage Tools (pytest-cov vs coverage.py directly)

**Decision:** Use pytest-cov as it integrates seamlessly with existing pytest setup.

### 2. Coverage Service (Codecov vs Coveralls)

**Decision:** Codecov offers better PR comments and historical trends.

### 3. Strict Coverage Requirements from Day 1

**Rejected.** Start with reporting, then incrementally add thresholds.

## Open Questions

1. **What should the initial coverage threshold be?**
   - Suggestion: Start at 70%, increase to 80% after first improvements

2. **Should live_api tests contribute to coverage?**
   - They cover real integration but are expensive to run

3. **Coverage targets per module?**
   - Core modules: 90%+
   - Providers: 85%+
   - Visualization: 70%+ (UI-heavy)

4. **Should PR coverage changes be reported?**
   - Codecov can comment on PRs with coverage diff

## Success Criteria

- [ ] Coverage reporting in CI pipeline
- [ ] Coverage badge on README
- [ ] HTML coverage reports generated
- [ ] Coverage threshold check passing
- [ ] Coverage visible in PRs
- [ ] Initial baseline coverage established (target: >80%)

## Stakeholder Approvals

- [ ] Core maintainers
- [ ] CI/CD team (GitHub Actions)
- [ ] Documentation team

---

*RFC-0002 | Quick Win | ~2-3 dev-days*

# RFC Prioritization Matrix

**Commit SHA:** `5c780e429eb70970d9c093707d4fb439e96cdbbf`

## Overview

This document provides a prioritized list of improvement proposals for LangExtract, categorized by effort and impact.

## Impact vs Effort Grid

```
                         IMPACT
              Low         Medium        High
         ┌─────────────┬─────────────┬─────────────┐
   High  │             │             │ RFC-0006    │
         │             │             │ RFC-0007    │
         ├─────────────┼─────────────┼─────────────┤
EFFORT   │             │ RFC-0004    │ RFC-0003    │
 Medium  │             │ RFC-0005    │             │
         ├─────────────┼─────────────┼─────────────┤
   Low   │             │ RFC-0002    │ RFC-0001    │
         │             │             │             │
         └─────────────┴─────────────┴─────────────┘
```

## Categorized List

### Quick Wins (< 1 week effort)

| RFC | Title | Impact | Effort (dev-days) | Priority |
|-----|-------|--------|-------------------|----------|
| RFC-0001 | Response Caching System | High | 3-5 | P0 |
| RFC-0002 | Coverage Tracking Integration | Medium | 2-3 | P1 |

### Strategic (1-4 weeks effort)

| RFC | Title | Impact | Effort (dev-days) | Priority |
|-----|-------|--------|-------------------|----------|
| RFC-0003 | Native Async API Support | High | 10-15 | P0 |
| RFC-0004 | OpenAI Structured Output Support | Medium | 5-7 | P1 |
| RFC-0005 | Streaming Extraction Output | Medium | 7-10 | P2 |

### Long-term (> 1 month effort)

| RFC | Title | Impact | Effort (dev-days) | Priority |
|-----|-------|--------|-------------------|----------|
| RFC-0006 | Index-Based Alignment Optimization | High | 15-20 | P1 |
| RFC-0007 | Native Observability Framework | High | 20-30 | P2 |

## Priority Definitions

- **P0** - Critical: Address in next release
- **P1** - High: Address within next 2 releases
- **P2** - Medium: Address within next quarter

## Recommended Implementation Order

### Phase 1 (Month 1)
1. **RFC-0001**: Response Caching - Immediate cost savings for all users
2. **RFC-0002**: Coverage Tracking - Improve test infrastructure

### Phase 2 (Months 2-3)
3. **RFC-0003**: Async API - Foundation for performance improvements
4. **RFC-0004**: OpenAI Schema - Complete multi-provider parity

### Phase 3 (Months 4-6)
5. **RFC-0005**: Streaming Output - Better UX for long documents
6. **RFC-0006**: Alignment Optimization - Performance at scale

### Phase 4 (Months 6+)
7. **RFC-0007**: Observability Framework - Production readiness

## Success Metrics

Each RFC should be evaluated against these criteria:

- **User Adoption**: % of users utilizing the feature
- **Performance Gain**: Measurable improvement (latency, cost, throughput)
- **Code Quality**: No increase in technical debt
- **Test Coverage**: Maintain or improve current coverage

## Dependencies

```mermaid
graph LR
    RFC0001[RFC-0001 Caching] --> RFC0003[RFC-0003 Async]
    RFC0003 --> RFC0005[RFC-0005 Streaming]
    RFC0003 --> RFC0006[RFC-0006 Alignment]
    RFC0002[RFC-0002 Coverage] --> RFC0007[RFC-0007 Observability]
```

- RFC-0003 (Async) is foundational for RFC-0005 (Streaming)
- RFC-0003 (Async) enables better implementation of RFC-0006 (Alignment)
- RFC-0002 (Coverage) is prerequisite for measuring RFC-0007 (Observability)

---

*Generated on 2025-11-18*

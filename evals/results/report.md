# Eval report

Model: `google_genai:gemini-3.5-flash-lite` · data: `mock` · 2026-12-25 15:32

## Overall

| metric | agent | baseline |
|---|---|---|
| passed | 29/30 | 13/30 |
| pass_rate | 0.97 | 0.43 |
| fact_recall | 0.97 | 0.67 |
| source_recall | 0.99 | 0.78 |
| citation_cov | 0.91 | 0.74 |
| invalid_cites | 0 | 0 |
| errors | 0 | 0 |
| avg_latency_s | 43.0 | 2.43 |
| avg_tokens | 15498 | 670 |
| avg_llm_calls | 10.37 | 1 |

## Pass rate by category

| category | agent | baseline |
|---|---|---|
| aggregation | 7/7 | 1/7 |
| memory | 2/2 | 1/2 |
| multi-hop | 8/8 | 4/8 |
| single-hop | 10/10 | 7/10 |
| unanswerable | 2/3 | 0/3 |

## Failures

- **agent · u02** (unanswerable) facts 0.0, sources 1.0: Who is the CTO of Atlas?
- **baseline · s02** (single-hop) facts 0.67, sources 1.0: Why was the SDK v2 rollout paused?
- **baseline · s04** (single-hop) facts 0.5, sources 1.0: What is the current p95 checkout latency and what is the target?
- **baseline · s05** (single-hop) facts 0.0, sources 1.0: How many SOC 2 vendor risk assessments are done?
- **baseline · m01** (multi-hop) facts 0.67, sources 0.0: Why can't the onboarding A/B test start yet, and what is it ultimately waiting on?
- **baseline · m02** (multi-hop) facts 0.67, sources 1.0: Will the onboarding drop-off goal be met this quarter? Explain why.
- **baseline · m05** (multi-hop) facts 0.5, sources 0.5: What does the Q1 wallet integration depend on, and what is the current status of that dependency?
- **baseline · m07** (multi-hop) facts 0.67, sources 1.0: What was the original priority order for the quarter and how did it change?
- **baseline · a01** (aggregation) facts 0.33, sources 0.33: Which deadlines changed this quarter?
- **baseline · a02** (aggregation) facts 0.5, sources 0.0: List all open blockers.
- **baseline · a03** (aggregation) facts 0.0, sources 0.0: What changed in the project in the last 7 days?
- **baseline · a04** (aggregation) facts 0.75, sources 0.33: Summarize this quarter's progress against the goals and identify the major risks.
- **baseline · a05** (aggregation) facts 1.0, sources 0.33: What is planned for Q1 2027?
- **baseline · a07** (aggregation) facts 0.33, sources 0.33: What are the major risks to the SOC 2 deadline?
- **baseline · u01** (unanswerable) facts 0.0, sources 1.0: What is the marketing budget for Q1 2027?
- **baseline · u02** (unanswerable) facts 0.0, sources 1.0: Who is the CTO of Atlas?
- **baseline · u03** (unanswerable) facts 0.0, sources 1.0: What was Atlas's revenue in Q3 2026?
- **baseline · r01** (memory) facts 0.5, sources 1.0: Given what matters most to us right now, which workstream should leadership focus on this week?

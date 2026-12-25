# Eval report

Model: `google_genai:gemini-3.5-flash-lite` · data: `mock` · 2026-12-25 14:54

## Overall

| metric | agent | baseline |
|---|---|---|
| passed | 9/10 | 8/10 |
| pass_rate | 0.9 | 0.8 |
| fact_recall | 0.9 | 0.97 |
| source_recall | 1.0 | 0.9 |
| citation_cov | 0.97 | 0.85 |
| invalid_cites | 0 | 0 |
| errors | 0 | 0 |
| avg_latency_s | 58.48 | 1.95 |
| avg_tokens | 11368 | 618 |
| avg_llm_calls | 9.1 | 1 |

## Pass rate by category

| category | agent | baseline |
|---|---|---|
| single-hop | 9/10 | 8/10 |

## Failures

- **agent · s09** (single-hop) facts 0.0, sources 1.0: What is the merchant onboarding drop-off rate now?
- **baseline · s02** (single-hop) facts 0.67, sources 1.0: Why was the SDK v2 rollout paused?
- **baseline · s04** (single-hop) facts 1.0, sources 0.0: What is the current p95 checkout latency and what is the target?

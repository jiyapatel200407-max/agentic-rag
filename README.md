# 🧭 Agentic RAG over Live Project Data

An AI agent that answers questions like **"Summarize this quarter and identify the major risks"** from a project tracker that **keeps changing** (GitHub Issues). Instead of one vector search over a static PDF, it **plans** sub-questions, **calls tools through an MCP server**, collects **evidence**, writes an answer with **verified citations**, and **remembers** what matters across sessions. Every step is **traced**, both in the UI and in LangSmith, and the whole thing is measured by an **eval suite** against a basic-RAG baseline.

![CI](https://github.com/jiyapatel200407-max/agentic-rag/actions/workflows/ci.yml/badge.svg)

> 📹 Demo video: _add link_ · 📊 Eval report: [`evals/results/report.md`](evals/results/report.md)

---

## What it does

**Question:** _"Summarize what happened this quarter and identify the major risks."_

1. **Memory read**: loads the last few turns of the chat (short-term) plus relevant long-term memories, e.g. _"The user says SOC 2 is the top priority"_.
2. **Plan**: rewrites the question ("this quarter" → Q4 2026) and breaks it down:
   _What were the Q4 goals? · What got done? · Which deadlines moved? · What blockers were reported? · What risks are open?_
3. **Research**: for each sub-question, the agent picks MCP tools (`list_milestones`, `list_issues`, `get_issue`, `semantic_search`, `keyword_search`, `recent_activity`) over up to 3 rounds. Every result becomes evidence with an ID (`E1`, `E2`...) and a source URL.
4. **Synthesize**: writes the answer, citing evidence IDs, with emphasis set by memory.
5. **Verify citations**: removes citations to evidence that doesn't exist, flags claims with no citation, and flags citations with weak word overlap.
6. **Memory write**: an LLM proposes memories, and a **write policy** decides what is actually stored.

The UI shows all of this for every answer: *original question → plan → memory used → tool calls → evidence → citation check → cited answer → tokens/latency*.

## Architecture

```mermaid
flowchart LR
    U[User / Streamlit UI] --> G
    subgraph G[LangGraph agent]
      M1[load_memory] --> P[plan]
      P -->|needs research| R[research<br/>tool-calling loop]
      P -->|no research| D[respond_direct]
      R --> S[synthesize] --> V[verify_citations] --> M2[update_memory]
      D --> M2
    end
    R <-->|MCP over stdio| MCP[MCP server<br/>project-tracker]
    MCP --> SRC{Source}
    SRC -->|live| GH[GitHub Issues API]
    SRC -->|offline| MOCK[Mock JSON + simulated updates]
    MCP --> IDX[(Chroma index<br/>incremental sync)]
    M1 & M2 <--> MEM[(Memory<br/>SQLite + Chroma)]
    G -.traces.-> LS[LangSmith]
```

## Key design decisions (and why)

| Decision | Why |
|---|---|
| **Tools exposed through MCP**, not hard-coded functions | The same server works with any MCP client (this agent, Claude Desktop, Cursor). Swapping GitHub for Jira or Notion means changing only `app/sources.py`. |
| **Live API tools + a synced vector index** | Exact, fresh data comes from API tools (`get_issue`, `list_issues`). Fuzzy questions go to `semantic_search`, which first runs an **incremental sync** (GitHub `since=`), plus content hashes to skip unchanged documents. |
| **Planner → per-sub-question research** | Multi-hop questions ("why can't the A/B test start?") need chained lookups: #9 → #7 → #8. A single top-k search misses links like these. |
| **Evidence registry with stable IDs** | Each source URL gets exactly one ID, so citations can be checked mechanically and rendered as links. |
| **Citation verification step** | LLMs sometimes cite sources that don't exist. Those citations are stripped, and uncited or weakly supported claims are surfaced instead of hidden. |
| **Two memory types + a write policy** | Storing every sentence makes memory noisy and expensive. Only *priority / preference / fact / decision* items with importance ≥ 3 are stored. Near-duplicates (cosine ≥ 0.8) **update** an existing memory instead of adding a new one. High-importance priorities are pinned into every run. |
| **Separate tool-free "notes" call** | Each research loop ends with a plain LLM call that summarizes the evidence. This works the same on every provider, and it means synthesis reads short notes instead of raw tool output. |
| **Sequential sub-questions, low step limits** | Built to run on free-tier LLM APIs. Limits can be changed in `.env`. |
| **Fake LLM + hash embeddings for CI** | The whole graph, MCP layer, memory and eval harness are tested on every push without API keys. |

## Results

Run `python -m evals.run_evals`. The suite has 30 questions in 5 categories: single-hop, multi-hop, aggregation, unanswerable (should refuse) and memory (needs a remembered priority).

| metric | agent | basic RAG |
|---|---|---|
| pass rate (30 Qs) | **29/30 (97%)** | 13/30 (43%) |
| aggregation | 7/7 | 1/7 |
| multi-hop | 8/8 | 4/8 |
| single-hop | 10/10 | 7/10 |
| fact recall | 0.97 | 0.67 |
| source recall | 0.99 | 0.78 |
| citation coverage | 0.91 | 0.74 |
| hallucinated citations | 0 | 0 |
| avg latency | 43 s | 2.4 s |
| avg tokens / LLM calls | 15.5k / 10.4 | 670 / 1 |

The agent is far more accurate on multi-step questions at about 20x the cost; a router that skips planning for simple questions is the next optimization. Full report: [evals/results/report.md](evals/results/report.md)

## Run it

See **[SETUP.md](SETUP.md)**. In short:
```bash
pip install -r requirements.txt
cp .env.example .env          # add a free Gemini key
streamlit run ui/streamlit_app.py
```
Works immediately on mock data. Set `DATA_SOURCE=github` after `python -m scripts.seed_github` to use live GitHub Issues.

Other entry points:
```bash
python -m scripts.ask "Which deadlines changed this quarter?"   # CLI
python -m scripts.ask --baseline "..."                         # basic RAG for comparison
python -m scripts.simulate_update                              # mock mode: simulate a live change
python -m evals.run_evals --limit 10                           # evals
pytest -q                                                      # offline tests
```

### Use the MCP server from Claude Desktop
```json
{ "mcpServers": { "project-tracker": {
    "command": "/path/to/agentic-rag/.venv/bin/python",
    "args": ["/path/to/agentic-rag/mcp_server/server.py"] } } }
```

## Project structure
```
app/
  agent.py        LangGraph graph: memory → plan → research → synthesize → verify → memory
  mcp_client.py   stdio MCP client, tool schemas for bind_tools
  sources.py      GitHub + mock connectors (same normalized shapes)
  indexing.py     incremental sync into Chroma, semantic search
  memory.py       short-term window + long-term store with write policy
  citations.py    citation verification + linkify
  baseline.py     basic single-shot RAG for comparison
  prompts.py      all prompts
  llm.py          provider-agnostic model factory + token/latency metrics
  fake_llm.py     scripted model for offline tests
mcp_server/server.py   6 tools over the project tracker
ui/streamlit_app.py    chat + full trace view + baseline comparison + memory manager
evals/                 30-question dataset, runner, report
scripts/               seed GitHub, simulate updates, CLI
data/seed_project.json realistic Q4 project: goals, tasks, blockers, risks, moved deadlines
```

## Limitations and next steps
- Citation support check is lexical. Next: an LLM-as-judge entailment check per claim.
- Short-term memory is a sliding window. Next: summarize older turns.
- One source per deployment. Next: several MCP servers (GitHub + Notion + Gmail) at once.
- **Next project:** guardrails (prompt-injection detection on tool outputs, PII redaction) and running the real-LLM eval suite in CI.

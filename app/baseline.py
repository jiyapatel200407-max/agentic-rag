"""Basic RAG baseline: one vector search on the raw question, one LLM call.
Used to show (in the UI and in evals) what the agentic version adds."""
from __future__ import annotations

import time

from langchain_core.messages import HumanMessage, SystemMessage

from app import config, indexing
from app.citations import verify
from app.llm import RunMetrics, call_llm, get_llm, text_of
from app.prompts import BASELINE_SYSTEM


async def run_baseline(question: str, k: int = 6, llm=None) -> dict:
    t0 = time.perf_counter()
    metrics = RunMetrics()
    sync_stats = indexing.sync()
    hits = indexing.semantic_search(question, k=k)
    evidence = [{"id": f"E{i + 1}", "title": h["title"], "text": h["text"][:1500], "source_url": h["url"],
                 "kind": h["type"], "found_by": "semantic_search", "sub_question": question}
                for i, h in enumerate(hits)]
    docs = "\n\n".join(f"[{e['id']}] {e['text'][:900]}" for e in evidence)
    ai = await call_llm(llm or get_llm(), [SystemMessage(BASELINE_SYSTEM.format(today=config.today().date())),
                                           HumanMessage(f"Documents:\n{docs}\n\nQuestion: {question}")],
                        metrics, "baseline_answer")
    v = verify(text_of(ai), evidence)
    return {"system": "baseline", "question": question, "answer": v["answer"], "evidence": evidence,
            "verification": v, "tool_calls": [{"tool": "semantic_search", "args": {"query": question, "k": k},
                                               "results": len(hits)}],
            "sync": sync_stats, "metrics": {**metrics.as_dict(), "latency_s": round(time.perf_counter() - t0, 2)}}

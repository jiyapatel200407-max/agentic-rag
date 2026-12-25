"""Evaluation suite: agentic RAG vs basic RAG on 30 questions.

    python -m evals.run_evals                 # both systems, all questions
    python -m evals.run_evals --system agent  # only the agent
    python -m evals.run_evals --limit 5       # quick check
    python -m evals.run_evals --sleep 6       # more pause between questions (free-tier limits)

Metrics per answer
  fact_recall      share of required facts present (each fact = any of several phrasings)
  source_recall    share of expected issues actually cited
  citation_cov     share of factual claims that carry a citation
  invalid_cites    citations to evidence IDs that don't exist (hallucinated)
  pass             fact_recall >= 0.67 and source_recall >= 0.5 (or a correct refusal)
Writes evals/results/latest.json and evals/results/report.md
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.agent import run_agent  # noqa: E402
from app.baseline import run_baseline  # noqa: E402
from app.memory import MemoryStore  # noqa: E402
from app.runtime import run_sync  # noqa: E402

HERE = Path(__file__).parent
REFUSAL = ["not found", "no information", "not mention", "couldn't find", "could not find", "no evidence",
           "not covered", "not available", "does not contain", "doesn't contain", "does not include",
           "not in the", "no data", "not specified", "does not specify", "doesn't specify", "no record",
           "not provide", "don't have", "do not have", "unable to find", "isn't mentioned", "is not mentioned"]


def score(item: dict, r: dict) -> dict:
    ans = r["answer"].lower()
    v = r.get("verification", {})
    out = {"citation_cov": v.get("citation_coverage", 0), "invalid_cites": len(v.get("invalid_ids", []))}
    if item.get("expect_refusal"):
        refused = any(p in ans for p in REFUSAL)
        return {**out, "fact_recall": float(refused), "source_recall": 1.0, "pass": refused}
    groups = item.get("must_include", [])
    hit = sum(any(p in ans for p in g) for g in groups)
    fact_recall = hit / len(groups) if groups else 1.0
    cited_urls = [s["url"] for s in v.get("sources", [])]
    exp = item.get("expected_issues", [])
    found = sum(any(re.search(rf"/issues/{n}(?:$|[#?])", u) for u in cited_urls) for n in exp)
    source_recall = found / len(exp) if exp else 1.0
    return {**out, "fact_recall": round(fact_recall, 2), "source_recall": round(source_recall, 2),
            "pass": fact_recall >= 0.67 and source_recall >= 0.5}


async def run_item(item: dict, system: str) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="eval_mem_"))
    try:
        mem = MemoryStore(db_path=tmp / "m.db", chroma_dir=tmp / "chroma")
        sid = f"eval-{item['id']}"
        if system == "agent":
            for s in item.get("setup", []):
                await run_agent(s, session_id=f"{sid}-setup", memory=mem)
            r = await run_agent(item["question"], session_id=sid, memory=mem)
        else:
            r = await run_baseline(item["question"])
        return {"id": item["id"], "category": item["category"], "system": system, "question": item["question"],
                "answer": r["answer"], **score(item, r), "latency_s": r["metrics"]["latency_s"],
                "tokens": r["metrics"]["total_tokens"], "llm_calls": r["metrics"]["llm_calls"],
                "tool_calls": len(r["tool_calls"]), "error": None}
    except Exception as e:
        return {"id": item["id"], "category": item["category"], "system": system, "question": item["question"],
                "answer": "", "fact_recall": 0, "source_recall": 0, "citation_cov": 0, "invalid_cites": 0,
                "pass": False, "latency_s": 0, "tokens": 0, "llm_calls": 0, "tool_calls": 0,
                "error": f"{type(e).__name__}: {e}"[:300]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["error"]] or [{"latency_s": 0, "tokens": 0, "llm_calls": 0}]
    mean = lambda k, rs=rows: round(st.mean(r[k] for r in rs), 2) if rs else 0  # noqa: E731
    return {"n": len(rows), "passed": sum(r["pass"] for r in rows),
            "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 2) if rows else 0,
            "fact_recall": mean("fact_recall"), "source_recall": mean("source_recall"),
            "citation_cov": mean("citation_cov"), "invalid_cites": sum(r["invalid_cites"] for r in rows),
            "errors": sum(bool(r["error"]) for r in rows),
            "avg_latency_s": mean("latency_s", ok), "avg_tokens": int(mean("tokens", ok)),
            "avg_llm_calls": mean("llm_calls", ok)}


def report(results: dict) -> str:
    systems = list(results)
    lines = [f"# Eval report\n\nModel: `{config.LLM_PROVIDER}:{config.LLM_MODEL}` · data: `{config.DATA_SOURCE}` · "
             f"{time.strftime('%Y-%m-%d %H:%M')}\n", "## Overall\n",
             "| metric | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    sums = {s: summarize(results[s]) for s in systems}
    for k in ["passed", "pass_rate", "fact_recall", "source_recall", "citation_cov", "invalid_cites",
              "errors", "avg_latency_s", "avg_tokens", "avg_llm_calls"]:
        lines.append(f"| {k} | " + " | ".join(str(sums[s][k]) + (f"/{sums[s]['n']}" if k == "passed" else "")
                                              for s in systems) + " |")
    cats = sorted({r["category"] for s in systems for r in results[s]})
    lines += ["\n## Pass rate by category\n", "| category | " + " | ".join(systems) + " |",
              "|---|" + "---|" * len(systems)]
    for c in cats:
        cells = []
        for s in systems:
            rs = [r for r in results[s] if r["category"] == c]
            cells.append(f"{sum(r['pass'] for r in rs)}/{len(rs)}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += ["\n## Failures\n"]
    for s in systems:
        for r in results[s]:
            if not r["pass"]:
                lines.append(f"- **{s} · {r['id']}** ({r['category']}) facts {r['fact_recall']}, sources "
                             f"{r['source_recall']}{' · ERROR ' + r['error'] if r['error'] else ''}: {r['question']}")
    return "\n".join(lines) + "\n"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["agent", "baseline", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated item ids")
    ap.add_argument("--sleep", type=float, default=3.0)
    a = ap.parse_args()
    items = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))
    if a.only:
        items = [i for i in items if i["id"] in a.only.split(",")]
    if a.limit:
        items = items[: a.limit]
    systems = ["agent", "baseline"] if a.system == "both" else [a.system]
    results = {s: [] for s in systems}
    for s in systems:
        for n, item in enumerate(items, 1):
            row = await run_item(item, s)
            results[s].append(row)
            print(f"[{s} {n}/{len(items)}] {item['id']} pass={row['pass']} facts={row['fact_recall']} "
                  f"sources={row['source_recall']} {row['latency_s']}s {row['error'] or ''}", flush=True)
            if config.LLM_PROVIDER != "fake":
                time.sleep(a.sleep)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(json.dumps({"summary": {s: summarize(results[s]) for s in systems},
                                                 "results": results}, indent=2), encoding="utf-8")
    md = report(results)
    (out / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    run_sync(main())

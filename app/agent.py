"""The agentic RAG graph (LangGraph).

  load_memory -> plan --(needs research)--> research -> synthesize -> verify -> update_memory
                     \\--(no research)-----> respond_direct ----------------------^

Every step appends to `trace`, which the UI shows as the full path from question to
cited answer. With LANGSMITH_TRACING=true the same run also appears in LangSmith.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from pydantic import BaseModel, Field

from app import config as settings
from app.citations import verify
from app.llm import RunMetrics, call_llm, get_llm, text_of
from app.mcp_client import MCPTools, connect_mcp
from app.memory import MemoryStore
from app.runtime import root_cause
from app.prompts import (DIRECT_SYSTEM, MEMORY_SYSTEM, NOTES_PROMPT, PLANNER_SYSTEM,
                         RESEARCH_SYSTEM, SYNTH_SYSTEM, SYNTH_USER)


# ----------------------------- structured outputs ----------------------------- #
class Plan(BaseModel):
    rewritten_query: str = Field(description="Standalone, specific version of the question")
    needs_research: bool = Field(description="Whether the project tracker must be searched")
    sub_questions: list[str] = Field(description="Focused sub-questions; empty if no research needed")
    reasoning: str = Field(description="One or two sentences explaining the plan")


class MemoryItem(BaseModel):
    content: str
    kind: Literal["priority", "preference", "fact", "decision", "ephemeral"]
    importance: int = Field(ge=1, le=5)


class MemoryCandidates(BaseModel):
    items: list[MemoryItem] = Field(default_factory=list)


# ----------------------------- run context & state ---------------------------- #
@dataclass
class RunContext:
    llm: object
    tools: MCPTools
    memory: MemoryStore
    metrics: RunMetrics = field(default_factory=RunMetrics)
    evidence: list = field(default_factory=list)
    tool_log: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    _by_url: dict = field(default_factory=dict)

    def log(self, step: str, **data):
        self.trace.append({"step": step, "t": round(time.perf_counter(), 3), **data})

    def add_evidence(self, items: list[dict], tool: str, sub_question: str) -> list[dict]:
        """Register tool results as citable evidence; the same source keeps the same ID."""
        out = []
        for it in items:
            url = it.get("source_url")
            if not url:
                continue
            if url in self._by_url:
                ev = self._by_url[url]
                if len(it.get("text", "")) > len(ev["text"]):
                    ev["text"] = it["text"][:1500]
            else:
                ev = {"id": f"E{len(self.evidence) + 1}", "title": it.get("title", ""),
                      "text": it.get("text", "")[:1500], "source_url": url,
                      "kind": it.get("kind", ""), "found_by": tool, "sub_question": sub_question}
                self.evidence.append(ev)
                self._by_url[url] = ev
            out.append(ev)
        return out


class AgentState(TypedDict, total=False):
    question: str
    session_id: str
    history: list
    memories: list
    plan: dict
    notes: list
    draft: str
    answer: str
    verification: dict
    memory_writes: list


def _ctx(config) -> RunContext:
    return config["configurable"]["ctx"]


def _fmt_memory(mems: list[dict]) -> str:
    return "\n".join(f"- ({m['kind']}, importance {m['importance']}) {m['content']}" for m in mems) or "(none)"


def _fmt_history(history: list[dict]) -> str:
    return "\n".join(f"{h['role']}: {h['content'][:600]}" for h in history) or "(no previous turns)"


def _fmt_evidence(evs: list[dict], max_chars: int = 700) -> str:
    return "\n\n".join(f"[{e['id']}] {e['title']}\n{e['text'][:max_chars]}" for e in evs) or "(no evidence)"


# ------------------------------------ nodes ----------------------------------- #
async def load_memory(state: AgentState, config):
    ctx = _ctx(config)
    history = ctx.memory.recent_turns(state["session_id"])
    mems = ctx.memory.retrieve(state["question"])
    ctx.log("memory_read", short_term_turns=len(history),
            long_term=[{"content": m["content"], "why": m["why"]} for m in mems])
    return {"history": history, "memories": mems}


async def plan(state: AgentState, config):
    ctx = _ctx(config)
    planner = ctx.llm.with_structured_output(Plan, include_raw=True)
    msgs = [SystemMessage(PLANNER_SYSTEM.format(today=settings.today().date(), max_sub=settings.MAX_SUBQUESTIONS)),
            HumanMessage(f"Long-term memory:\n{_fmt_memory(state['memories'])}\n\n"
                         f"Recent conversation:\n{_fmt_history(state['history'])}\n\n"
                         f"User's latest message: {state['question']}")]
    out = await call_llm(planner, msgs, ctx.metrics, "plan", config)
    p: Plan = out["parsed"] or Plan(rewritten_query=state["question"], needs_research=True,
                                    sub_questions=[state["question"]], reasoning="fallback: planner output unparseable")
    p.sub_questions = p.sub_questions[: settings.MAX_SUBQUESTIONS]
    if p.needs_research and not p.sub_questions:
        p.sub_questions = [p.rewritten_query]
    ctx.log("plan", **p.model_dump())
    return {"plan": p.model_dump()}


@traceable(run_type="tool", name="mcp_tool_call")
async def _call_tool(tools: MCPTools, name: str, args: dict) -> dict:
    return await tools.call(name, args)


async def _research_one(ctx: RunContext, question: str, sq: str, idx: int, config) -> dict:
    llm_tools = ctx.llm.bind_tools(ctx.tools.as_openai_tools())
    msgs = [SystemMessage(RESEARCH_SYSTEM.format(today=settings.today().date(), steps=settings.MAX_TOOL_STEPS)),
            HumanMessage(f"Main question: {question}\nYour sub-question: {sq}")]
    collected: dict[str, dict] = {}
    for step in range(settings.MAX_TOOL_STEPS):
        ai = await call_llm(llm_tools, msgs, ctx.metrics, f"research[{idx}].step{step}", config)
        msgs.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            t0 = time.perf_counter()
            try:
                result = await _call_tool(ctx.tools, tc["name"], tc["args"])
            except Exception as e:  # tool failures must not crash the run
                result = {"items": [], "error": f"{type(e).__name__}: {e}"}
            evs = ctx.add_evidence(result.get("items", []), tc["name"], sq)
            for e in evs:
                collected[e["id"]] = e
            ctx.tool_log.append({"sub_question": idx, "tool": tc["name"], "args": tc["args"],
                                 "results": len(result.get("items", [])), "evidence_ids": [e["id"] for e in evs],
                                 "error": result.get("error"), "ms": int((time.perf_counter() - t0) * 1000)})
            body = result.get("error") or _fmt_evidence(evs, 500) or "No results."
            msgs.append(ToolMessage(content=body, tool_call_id=tc["id"]))
    # Separate, tool-free call to write notes (works the same on every provider).
    notes_msg = await call_llm(ctx.llm, [HumanMessage(NOTES_PROMPT.format(
        question=question, sub_question=sq, evidence=_fmt_evidence(list(collected.values()))))],
        ctx.metrics, f"research[{idx}].notes", config)
    return {"sub_question": sq, "notes": text_of(notes_msg), "evidence_ids": list(collected)}


async def research(state: AgentState, config):
    ctx = _ctx(config)
    q = state["plan"]["rewritten_query"]
    # Sequential on purpose: free-tier LLM APIs have low requests-per-minute limits.
    notes = [await _research_one(ctx, q, sq, i, config) for i, sq in enumerate(state["plan"]["sub_questions"])]
    ctx.log("research", tool_calls=len(ctx.tool_log), evidence=len(ctx.evidence))
    return {"notes": notes}


async def synthesize(state: AgentState, config):
    ctx = _ctx(config)
    notes = "\n\n".join(f"Sub-question {i + 1}: {n['sub_question']}\n{n['notes']}" for i, n in enumerate(state["notes"]))
    msgs = [SystemMessage(SYNTH_SYSTEM.format(today=settings.today().date())),
            HumanMessage(SYNTH_USER.format(question=state["question"], rewritten=state["plan"]["rewritten_query"],
                                           memory=_fmt_memory(state["memories"]), notes=notes,
                                           evidence=_fmt_evidence(ctx.evidence)))]
    ai = await call_llm(ctx.llm, msgs, ctx.metrics, "synthesize", config)
    return {"draft": text_of(ai)}


async def verify_citations(state: AgentState, config):
    ctx = _ctx(config)
    v = verify(state["draft"], ctx.evidence)
    ctx.log("verify", cited=len(v["cited_ids"]), invalid=v["invalid_ids"],
            coverage=v["citation_coverage"], weak=len(v["weakly_supported"]))
    return {"answer": v["answer"], "verification": v}


async def respond_direct(state: AgentState, config):
    ctx = _ctx(config)
    msgs = [SystemMessage(DIRECT_SYSTEM.format(memory=_fmt_memory(state["memories"]))),
            HumanMessage(f"Recent conversation:\n{_fmt_history(state['history'])}\n\nUser: {state['question']}")]
    ai = await call_llm(ctx.llm, msgs, ctx.metrics, "respond_direct", config)
    return {"answer": text_of(ai), "verification": verify("", [])}


async def update_memory(state: AgentState, config):
    ctx = _ctx(config)
    extractor = ctx.llm.with_structured_output(MemoryCandidates, include_raw=True)
    msgs = [SystemMessage(MEMORY_SYSTEM),
            HumanMessage(f"Existing long-term memory:\n{_fmt_memory(ctx.memory.all())}\n\n"
                         f"User's latest message: {state['question']}")]
    writes = []
    try:
        out = await call_llm(extractor, msgs, ctx.metrics, "memory_extract", config)
        for item in (out["parsed"].items if out["parsed"] else []):
            writes.append(ctx.memory.write(item.content, item.kind, item.importance, state["session_id"]))
    except Exception as e:  # memory must never break answering
        writes.append({"action": "error", "reason": str(e)[:200]})
    ctx.memory.add_turn(state["session_id"], "user", state["question"])
    ctx.memory.add_turn(state["session_id"], "assistant", state["answer"][:1500])
    ctx.log("memory_write", writes=writes)
    return {"memory_writes": writes}


def build_graph():
    g = StateGraph(AgentState)
    for name, fn in [("load_memory", load_memory), ("plan", plan), ("research", research),
                     ("synthesize", synthesize), ("verify", verify_citations),
                     ("respond_direct", respond_direct), ("update_memory", update_memory)]:
        g.add_node(name, fn)
    g.add_edge(START, "load_memory")
    g.add_edge("load_memory", "plan")
    g.add_conditional_edges("plan", lambda s: "research" if s["plan"]["needs_research"] else "respond_direct",
                            ["research", "respond_direct"])
    g.add_edge("research", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_edge("verify", "update_memory")
    g.add_edge("respond_direct", "update_memory")
    g.add_edge("update_memory", END)
    return g.compile()


GRAPH = build_graph()


async def run_agent(question: str, session_id: str | None = None, memory: MemoryStore | None = None,
                    llm=None) -> dict:
    """Run the full agent and return answer + everything needed to show the trace."""
    session_id = session_id or uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    try:
        async with connect_mcp() as tools:
            ctx = RunContext(llm=llm or get_llm(), tools=tools, memory=memory or MemoryStore())
            state = await GRAPH.ainvoke({"question": question, "session_id": session_id},
                                        config={"configurable": {"ctx": ctx}, "run_name": "agentic-rag",
                                                "metadata": {"session_id": session_id}})
    except BaseException as e:  # show the real error, not "ExceptionGroup: unhandled errors in a TaskGroup"
        cause = root_cause(e)
        if cause is e or not isinstance(cause, Exception):
            raise
        raise cause from None
    return {
        "system": "agent",
        "question": question,
        "session_id": session_id,
        "plan": state.get("plan"),
        "memories_used": state.get("memories", []),
        "short_term_turns": len(state.get("history", [])),
        "tool_calls": ctx.tool_log,
        "evidence": ctx.evidence,
        "notes": state.get("notes", []),
        "answer": state.get("answer", ""),
        "verification": state.get("verification", {}),
        "memory_writes": state.get("memory_writes", []),
        "metrics": {**ctx.metrics.as_dict(), "latency_s": round(time.perf_counter() - t0, 2)},
        "trace": ctx.trace,
    }

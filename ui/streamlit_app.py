"""Demo UI: chat + full trace of every step (plan, memory, tool calls, evidence, citations).
Run:  streamlit run ui/streamlit_app.py
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import config, indexing  # noqa: E402
from app.agent import run_agent  # noqa: E402
from app.baseline import run_baseline  # noqa: E402
from app.citations import linkify  # noqa: E402
from app.memory import MemoryStore  # noqa: E402
from app.runtime import run_sync  # noqa: E402

st.set_page_config(page_title="Agentic RAG over live project data", page_icon="🧭", layout="wide")


@st.cache_resource
def memory_store():
    return MemoryStore()


mem = memory_store()
ss = st.session_state
ss.setdefault("session_id", uuid.uuid4().hex[:8])
ss.setdefault("turns", [])

EXAMPLES = [
    "Summarize what happened this quarter and identify the major risks.",
    "Which deadlines changed this quarter, and why?",
    "What is blocking onboarding, and when could it be unblocked?",
    "Remember: SOC 2 readiness is our top priority right now.",
    "What's planned for next quarter, and what does it depend on?",
]

# --------------------------------- sidebar ---------------------------------- #
with st.sidebar:
    st.header("⚙️ Setup")
    src = f"GitHub · `{config.GITHUB_REPO}`" if config.DATA_SOURCE == "github" else "Mock data (local JSON)"
    st.markdown(f"**Data source:** {src}  \n**LLM:** `{config.LLM_PROVIDER}:{config.LLM_MODEL}`  \n"
                f"**Session:** `{ss.session_id}`")
    compare = st.toggle("Compare with basic RAG", value=False)
    c1, c2 = st.columns(2)
    if c1.button("🔄 Sync now", use_container_width=True):
        with st.spinner("Syncing..."):
            st.success(indexing.sync())
    if c2.button("🆕 New chat", use_container_width=True):
        ss.session_id, ss.turns = uuid.uuid4().hex[:8], []
        st.rerun()
    if config.DATA_SOURCE == "mock" and st.button("⚡ Simulate a live update", use_container_width=True):
        from scripts.simulate_update import simulate
        st.info(simulate())

    st.divider()
    st.subheader("🧠 Long-term memory")
    mems = mem.all()
    if not mems:
        st.caption("Empty. Tell the assistant something to remember, e.g. a priority.")
    for m in mems:
        col_a, col_b = st.columns([5, 1])
        col_a.markdown(f"**{m['kind']}** · imp {m['importance']} · used {m['times_used']}×  \n{m['content']}")
        if col_b.button("🗑", key=f"del-{m['id']}"):
            mem.delete(m["id"])
            st.rerun()
    if config.DATA_SOURCE == "github":
        st.divider()
        st.caption("Tip: with LANGSMITH_TRACING=true every run also appears in LangSmith.")


# ------------------------------- rendering ---------------------------------- #
def render_answer(r: dict):
    st.markdown(linkify(r["answer"], r["evidence"]) if r["evidence"] else r["answer"])
    m, v = r["metrics"], r.get("verification", {})
    st.caption(f"⏱ {m['latency_s']}s · 🤖 {m['llm_calls']} LLM calls · 🔢 {m['total_tokens']} tokens · "
               f"🛠 {len(r['tool_calls'])} tool calls · 📎 {len(v.get('cited_ids', []))} sources cited · "
               f"✅ citation coverage {int(v.get('citation_coverage', 1) * 100)}%")


def render_trace(r: dict):
    tabs = st.tabs(["1 · Plan", "2 · Memory", "3 · Tool calls", "4 · Evidence", "5 · Citation check", "6 · Metrics"])
    with tabs[0]:
        p = r.get("plan") or {}
        if r["system"] == "baseline":
            st.info("Basic RAG has no planner: one vector search on the raw question.")
        else:
            st.markdown(f"**Original:** {r['question']}  \n**Rewritten:** {p.get('rewritten_query')}  \n"
                        f"**Needs research:** {p.get('needs_research')}  \n**Why:** {p.get('reasoning')}")
            for i, sq in enumerate(p.get("sub_questions", []), 1):
                st.markdown(f"{i}. {sq}")
            for n in r.get("notes", []):
                with st.expander(f"Notes: {n['sub_question']}"):
                    st.markdown(n["notes"])
    with tabs[1]:
        if r["system"] == "baseline":
            st.info("Basic RAG has no memory.")
        else:
            st.markdown(f"**Short-term:** last {r['short_term_turns']} turns of this chat were used.")
            st.markdown("**Long-term memories used:**")
            for mm in r["memories_used"] or []:
                st.markdown(f"- {mm['content']} _({mm['why']})_")
            if not r["memories_used"]:
                st.caption("None relevant.")
            st.markdown("**Memory writes after this turn:**")
            st.json(r["memory_writes"] or [], expanded=False)
    with tabs[2]:
        st.dataframe(pd.DataFrame(r["tool_calls"]), use_container_width=True)
    with tabs[3]:
        for e in r["evidence"]:
            with st.expander(f"[{e['id']}] {e['title']}"):
                st.markdown(f"[Open source]({e['source_url']}) · found by `{e['found_by']}`")
                st.text(e["text"][:1200])
    with tabs[4]:
        v = r.get("verification", {})
        st.markdown(f"**Claims checked:** {v.get('claims', 0)} · **coverage:** {v.get('citation_coverage')}  \n"
                    f"**Invalid citation IDs removed:** {v.get('invalid_ids') or 'none'}")
        if v.get("uncited_claims"):
            st.warning("Claims without a citation:\n\n" + "\n".join(f"- {c}" for c in v["uncited_claims"]))
        if v.get("weakly_supported"):
            st.warning("Citations with weak word overlap (check these):")
            st.json(v["weakly_supported"], expanded=False)
    with tabs[5]:
        st.dataframe(pd.DataFrame(r["metrics"]["steps"]), use_container_width=True)


# ---------------------------------- main ------------------------------------ #
st.title("🧭 Agentic RAG over live project data")
st.caption("Plans → calls MCP tools on a live tracker → collects evidence → answers with verified citations → remembers what matters.")

for t in ss.turns:
    with st.chat_message("user"):
        st.markdown(t["question"])
    with st.chat_message("assistant"):
        if t.get("baseline"):
            ca, cb = st.columns(2)
            with ca:
                st.markdown("#### 🧭 Agentic RAG")
                render_answer(t["agent"])
                with st.expander("🔍 How I got this answer"):
                    render_trace(t["agent"])
            with cb:
                st.markdown("#### 📄 Basic RAG")
                render_answer(t["baseline"])
                with st.expander("🔍 Trace"):
                    render_trace(t["baseline"])
        else:
            render_answer(t["agent"])
            with st.expander("🔍 How I got this answer"):
                render_trace(t["agent"])

if not ss.turns:
    st.markdown("**Try one:**")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            ss.pending = ex
            st.rerun()

question = st.chat_input("Ask about the project...") or ss.pop("pending", None)
if question:
    with st.spinner("Planning, calling tools, collecting evidence..."):
        try:
            turn = {"question": question,
                    "agent": run_sync(run_agent(question, session_id=ss.session_id, memory=mem))}
            if compare:
                turn["baseline"] = run_sync(run_baseline(question))
            ss.turns.append(turn)
        except Exception as e:
            st.error(f"Run failed: {type(e).__name__}: {e}")
            st.stop()
    st.rerun()

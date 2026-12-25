"""Offline tests (fake LLM + hash embeddings). Run: pytest -q"""
import asyncio
import os
import tempfile

os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("EMBEDDINGS", "hash")
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="arag_test_"))
os.environ.setdefault("AS_OF", "2026-12-20")

from app.agent import run_agent  # noqa: E402
from app.baseline import run_baseline  # noqa: E402
from app.citations import verify  # noqa: E402
from app.memory import MemoryStore  # noqa: E402
from app.sources import MockSource  # noqa: E402


def test_mock_source():
    src = MockSource()
    assert len(src.list_issues()) == 25
    assert src.get_issue(4)["comments"]
    assert src.keyword_search("VeriFast")[0]["number"] in (7, 8)


def test_citation_verifier_flags_bad_ids():
    ev = [{"id": "E1", "title": "Issue #4: rollout paused", "text": "crash rate on Samsung devices is 2.1%",
           "source_url": "u"}]
    v = verify("Rollout paused due to Samsung crash rate [E1]. Revenue grew a lot this quarter overall [E9].", ev)
    assert v["invalid_ids"] == ["E9"] and "[E9]" not in v["answer"]
    assert v["cited_ids"] == ["E1"]


def test_memory_write_policy(tmp_path):
    m = MemoryStore(db_path=tmp_path / "m.db", chroma_dir=tmp_path / "c")
    assert m.write("User asked about latency", "ephemeral", 5)["action"] == "skipped"
    assert m.write("SOC 2 is the top priority", "priority", 2)["action"] == "skipped"
    assert m.write("SOC 2 is the top priority", "priority", 5)["action"] == "stored"
    assert m.write("SOC 2 is the top priority now", "priority", 5)["action"] == "updated"
    assert len(m.all()) == 1
    assert m.retrieve("anything")[0]["why"] == "pinned priority"


def test_agent_end_to_end(tmp_path):
    mem = MemoryStore(db_path=tmp_path / "m.db", chroma_dir=tmp_path / "c")
    r = asyncio.run(run_agent("What is blocking onboarding? See #8", session_id="t", memory=mem))
    assert r["tool_calls"] and r["evidence"]
    assert r["verification"]["cited_ids"] and not r["verification"]["invalid_ids"]
    assert any(t["tool"] == "get_issue" for t in r["tool_calls"])
    r2 = asyncio.run(run_agent("Remember that SOC 2 is the most important project", session_id="t", memory=mem))
    assert r2["plan"]["needs_research"] is False
    assert r2["memory_writes"][0]["action"] == "stored"
    r3 = asyncio.run(run_agent("and the risks?", session_id="t", memory=mem))
    assert r3["memories_used"] and r3["short_term_turns"] == 4


def test_baseline():
    r = asyncio.run(run_baseline("onboarding blockers"))
    assert r["evidence"] and r["answer"]

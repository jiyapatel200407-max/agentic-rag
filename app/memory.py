"""Two kinds of memory.

SHORT-TERM  = the last few turns of THIS conversation (a sliding window in SQLite).
              Lets follow-ups like "and what about its blockers?" work.

LONG-TERM   = durable facts that should survive across sessions, e.g. "Project X is our
              top priority". NOT every sentence: after each turn an LLM extracts
              candidates, and only those that pass the write policy are stored:
                * kind is durable (priority / preference / fact / decision)
                * importance >= 3 (1-5 scale)
                * near-duplicates UPDATE the existing memory instead of adding a new one
              Retrieval = semantic top-k for the current question + always-on "pinned"
              memories (priorities with importance >= 4).
"""
from __future__ import annotations

import hashlib
import sqlite3
import uuid
from datetime import datetime, timezone

import chromadb

from app import config
from app.embeddings import get_embedding_function

DURABLE_KINDS = {"priority", "preference", "fact", "decision"}
MIN_IMPORTANCE = 3
DUPLICATE_SIMILARITY = 0.80  # cosine similarity above which a memory counts as the same


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, db_path=None, chroma_dir=None):
        self.db_path = str(db_path or config.MEMORY_DB)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS long_term_memory (
                id TEXT PRIMARY KEY, content TEXT, kind TEXT, importance INTEGER,
                created_at TEXT, updated_at TEXT, source_session TEXT, times_used INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS chat_turns (
                session_id TEXT, role TEXT, content TEXT, ts TEXT);
        """)
        client = chromadb.PersistentClient(path=str(chroma_dir or (config.DATA_DIR / "memory_chroma")))
        self.vec = client.get_or_create_collection(
            f"memories_{config.EMBEDDINGS}_{hashlib.md5(self.db_path.encode()).hexdigest()[:8]}",
            embedding_function=get_embedding_function(), metadata={"hnsw:space": "cosine"})

    # ---------------- short-term ---------------- #
    def add_turn(self, session_id: str, role: str, content: str):
        self.db.execute("INSERT INTO chat_turns VALUES (?,?,?,?)", (session_id, role, content, _now()))
        self.db.commit()

    def recent_turns(self, session_id: str, n: int | None = None) -> list[dict]:
        n = n or config.SHORT_TERM_TURNS
        rows = self.db.execute(
            "SELECT role, content FROM chat_turns WHERE session_id=? ORDER BY rowid DESC LIMIT ?",
            (session_id, n)).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    # ---------------- long-term ----------------- #
    def all(self) -> list[dict]:
        rows = self.db.execute("SELECT id, content, kind, importance, updated_at, times_used "
                               "FROM long_term_memory ORDER BY importance DESC, updated_at DESC").fetchall()
        return [dict(zip(["id", "content", "kind", "importance", "updated_at", "times_used"], r)) for r in rows]

    def delete(self, mem_id: str):
        self.db.execute("DELETE FROM long_term_memory WHERE id=?", (mem_id,))
        self.db.commit()
        self.vec.delete(ids=[mem_id])

    def write(self, content: str, kind: str, importance: int, session_id: str = "") -> dict:
        """Apply the write policy. Returns what happened, for the trace."""
        if kind not in DURABLE_KINDS:
            return {"action": "skipped", "reason": f"kind '{kind}' is not durable", "content": content}
        if importance < MIN_IMPORTANCE:
            return {"action": "skipped", "reason": f"importance {importance} < {MIN_IMPORTANCE}", "content": content}
        if self.vec.count():
            res = self.vec.query(query_texts=[content], n_results=1)
            if res["ids"][0]:
                sim = 1 - res["distances"][0][0]
                if sim >= DUPLICATE_SIMILARITY:
                    mid = res["ids"][0][0]
                    self.db.execute("UPDATE long_term_memory SET content=?, kind=?, importance=?, updated_at=? "
                                    "WHERE id=?", (content, kind, importance, _now(), mid))
                    self.db.commit()
                    self.vec.upsert(ids=[mid], documents=[content])
                    return {"action": "updated", "id": mid, "similarity": round(sim, 2), "content": content}
        mid = uuid.uuid4().hex[:10]
        self.db.execute("INSERT INTO long_term_memory VALUES (?,?,?,?,?,?,?,0)",
                        (mid, content, kind, importance, _now(), _now(), session_id))
        self.db.commit()
        self.vec.add(ids=[mid], documents=[content])
        return {"action": "stored", "id": mid, "content": content, "kind": kind, "importance": importance}

    def retrieve(self, query: str, k: int = 4) -> list[dict]:
        by_id = {m["id"]: m for m in self.all()}
        chosen: dict[str, dict] = {}
        for m in by_id.values():  # pinned
            if m["kind"] == "priority" and m["importance"] >= 4:
                chosen[m["id"]] = {**m, "why": "pinned priority"}
        if self.vec.count():
            res = self.vec.query(query_texts=[query], n_results=min(k, self.vec.count()))
            for mid, dist in zip(res["ids"][0], res["distances"][0]):
                if mid in by_id and mid not in chosen and (1 - dist) > 0.25:
                    chosen[mid] = {**by_id[mid], "why": f"relevant (sim {1 - dist:.2f})"}
        for mid in chosen:
            self.db.execute("UPDATE long_term_memory SET times_used = times_used + 1 WHERE id=?", (mid,))
        self.db.commit()
        return list(chosen.values())

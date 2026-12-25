"""Keeps a vector index of the live project data in sync (incrementally).

Each issue, each comment and each milestone becomes one document. Every document keeps
its source URL so anything retrieved from it can be cited.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import chromadb

from app import config
from app.embeddings import get_embedding_function
from app.sources import get_source

_client = None


def _collection(name: str = "project_docs"):
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return _client.get_or_create_collection(
        name=f"{name}_{config.DATA_SOURCE}_{config.EMBEDDINGS}",
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def _load_state() -> dict:
    if config.SYNC_STATE_FILE.exists():
        return json.loads(config.SYNC_STATE_FILE.read_text())
    return {}


def _save_state(state: dict):
    config.SYNC_STATE_FILE.write_text(json.dumps(state, indent=2))


def _issue_doc(issue: dict) -> str:
    return (f"Issue #{issue['number']}: {issue['title']}\n"
            f"State: {issue['state']} | Labels: {', '.join(issue['labels']) or 'none'} | "
            f"Milestone: {issue['milestone'] or 'none'} | Created: {issue['created_at'][:10]}"
            f"{' | Closed: ' + issue['closed_at'][:10] if issue.get('closed_at') else ''}\n\n"
            f"{issue['body']}")


def sync(force: bool = False) -> dict:
    """Pull changes from the source and upsert them into the vector index.

    Incremental: only issues updated since the last sync are re-fetched (GitHub `since`).
    Returns stats so the UI and traces can show what changed.
    """
    src = get_source()
    if force:  # full rebuild: also drops documents that no longer exist at the source
        _collection().delete(where={"type": {"$in": ["issue", "comment", "milestone"]}})
    col = _collection()
    state_key = f"{config.DATA_SOURCE}:{config.GITHUB_REPO}"
    state = _load_state()
    since = None if force or col.count() == 0 else state.get(state_key)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    changed = src.list_issues(since=since)
    ids, docs, metas = [], [], []
    for issue in changed:
        ids.append(f"issue-{issue['number']}")
        docs.append(_issue_doc(issue))
        metas.append({"type": "issue", "issue_number": issue["number"], "title": issue["title"],
                      "url": issue["url"], "state": issue["state"],
                      "labels": ",".join(issue["labels"]), "date": issue["created_at"][:10]})
        comments = (src.get_comments(issue["number"], issue["updated_at"])
                    if src.name == "github" else src.get_comments(issue["number"]))
        for c in comments:
            ids.append(f"comment-{c['id']}")
            docs.append(f"Comment on issue #{issue['number']} ({issue['title']}) by {c['author']} "
                        f"on {c['created_at'][:10]}:\n{c['body']}")
            metas.append({"type": "comment", "issue_number": issue["number"], "title": issue["title"],
                          "url": c["url"], "state": issue["state"], "labels": ",".join(issue["labels"]),
                          "date": c["created_at"][:10]})
    for m in src.list_milestones():
        ids.append(f"milestone-{m['number']}")
        docs.append(f"Milestone: {m['title']}\nDue: {m['due_on']} | State: {m['state']} | "
                    f"Open issues: {m['open_issues']} | Closed issues: {m['closed_issues']}\n"
                    f"{m['description']}")
        metas.append({"type": "milestone", "issue_number": -1, "title": m["title"], "url": m["url"],
                      "state": m["state"], "labels": "", "date": m["due_on"]})

    # Skip documents whose content has not changed (saves embedding time).
    if ids:
        existing = col.get(ids=ids, include=["metadatas"])
        old_hash = {i: (m or {}).get("hash") for i, m in zip(existing["ids"], existing["metadatas"])}
        keep = []
        for k, (i, d, m) in enumerate(zip(ids, docs, metas)):
            h = hashlib.md5(d.encode()).hexdigest()
            m["hash"] = h
            if old_hash.get(i) != h:
                keep.append(k)
        if keep:
            col.upsert(ids=[ids[k] for k in keep], documents=[docs[k] for k in keep],
                       metadatas=[metas[k] for k in keep])
        upserted = len(keep)
    else:
        upserted = 0

    state[state_key] = started
    _save_state(state)
    return {"changed_issues": len(changed), "docs_upserted": upserted,
            "total_docs": col.count(), "since": since}


def semantic_search(query: str, k: int = 6, where: dict | None = None) -> list[dict]:
    col = _collection()
    if col.count() == 0:
        sync()
    res = col.query(query_texts=[query], n_results=min(k, col.count()), where=where or None)
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({"text": doc, "url": meta["url"], "title": meta["title"], "type": meta["type"],
                    "issue_number": meta["issue_number"], "date": meta["date"],
                    "score": round(1 - dist, 3)})
    return out

"""MCP server exposing the live project tracker (GitHub Issues or mock) as tools.

Any MCP client can use it: our agent, Claude Desktop, Cursor, etc.
Run standalone:  python -m mcp_server.server

Every tool returns {"items": [...]} where each item has a `source_url`, `title` and
`text`. The agent turns each item into a citable piece of evidence.
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from app import config, indexing  # noqa: E402
from app.sources import get_source  # noqa: E402

mcp = FastMCP("project-tracker", log_level="WARNING")


def _issue_item(issue: dict) -> dict:
    meta = (f"state={issue['state']}; labels={','.join(issue['labels']) or 'none'}; "
            f"milestone={issue['milestone'] or 'none'}; created={issue['created_at'][:10]}"
            + (f"; closed={issue['closed_at'][:10]}" if issue.get("closed_at") else ""))
    return {"kind": "issue", "source_url": issue["url"],
            "title": f"Issue #{issue['number']}: {issue['title']}",
            "text": f"[{meta}]\n{issue['body']}"}


def _comment_item(issue: dict, c: dict) -> dict:
    return {"kind": "comment", "source_url": c["url"],
            "title": f"Comment on #{issue['number']} by {c['author']} ({c['created_at'][:10]})",
            "text": c["body"]}


@mcp.tool()
def list_milestones() -> dict:
    """List all milestones (quarter goals/deliverables) with due dates, state and how many
    issues are open vs closed. Use this to learn the original plan and deadlines."""
    items = [{"kind": "milestone", "source_url": m["url"], "title": f"Milestone: {m['title']}",
              "text": f"Due {m['due_on']}; state={m['state']}; open issues={m['open_issues']}; "
                      f"closed issues={m['closed_issues']}. {m['description']}"}
             for m in get_source().list_milestones()]
    return {"items": items}


@mcp.tool()
def list_issues(label: str = "", milestone: str = "", state: str = "all", limit: int = 30) -> dict:
    """List issues filtered by label (e.g. goal, task, blocker, risk, bug, decision,
    planning, status), by milestone title substring (e.g. 'SOC 2', 'Q1-2027') and/or by
    state ('open', 'closed', 'all'). Returns issue summaries, not comments."""
    out = []
    for i in get_source().list_issues():
        if label and label.lower() not in [l.lower() for l in i["labels"]]:
            continue
        if milestone and milestone.lower() not in (i["milestone"] or "").lower():
            continue
        if state != "all" and i["state"] != state:
            continue
        out.append(_issue_item(i))
    return {"items": out[:limit], "total": len(out)}


@mcp.tool()
def get_issue(number: int) -> dict:
    """Get one issue with its full description and ALL comments (where updates, deadline
    changes and blockers are usually reported)."""
    issue = get_source().get_issue(number)
    if not issue:
        return {"items": [], "error": f"Issue #{number} not found"}
    return {"items": [_issue_item(issue)] + [_comment_item(issue, c) for c in issue["comments"]]}


@mcp.tool()
def keyword_search(query: str, limit: int = 8) -> dict:
    """Exact keyword search over issue titles, descriptions and comments. Best for names,
    IDs and specific terms (e.g. 'VeriFast', 'Redis', 'Samsung'). Use 1-3 keywords."""
    return {"items": [_issue_item(i) for i in get_source().keyword_search(query, limit)]}


@mcp.tool()
def semantic_search(query: str, k: int = 6) -> dict:
    """Meaning-based search over issues, comments and milestones (vector search on an index
    that is synced with the live source before searching). Best for fuzzy questions like
    'what is slowing down onboarding'."""
    indexing.sync()
    hits = indexing.semantic_search(query, k=k)
    return {"items": [{"kind": h["type"], "source_url": h["url"], "title": h["title"],
                       "text": h["text"], "score": h["score"]} for h in hits]}


@mcp.tool()
def recent_activity(days: int = 14) -> dict:
    """Comments and issue changes from the last N days (relative to today). Use this to
    find what changed recently: new blockers, moved deadlines, status updates."""
    src = get_source()
    cutoff = (config.today() - timedelta(days=days)).isoformat()[:10]
    items = []
    for i in src.list_issues():
        if i["created_at"][:10] >= cutoff:
            items.append({**_issue_item(i), "date": i["created_at"][:10]})
        if i["updated_at"][:10] < cutoff:
            continue
        for c in src.get_comments(i["number"]):
            if c["created_at"][:10] >= cutoff:
                items.append({**_comment_item(i, c), "date": c["created_at"][:10]})
    items.sort(key=lambda x: x["date"], reverse=True)
    return {"items": items[:25], "since": cutoff}


if __name__ == "__main__":
    mcp.run()

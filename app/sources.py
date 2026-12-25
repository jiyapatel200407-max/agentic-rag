"""Data-source connectors.

Both sources return the SAME normalized shapes, so the rest of the system (MCP server,
indexer, agent) never knows whether data came from GitHub or the local mock.

issue   = {number, title, body, state, labels, milestone, created_at, updated_at,
           closed_at, url}
comment = {id, issue_number, author, created_at, body, url}
milestone = {number, title, description, due_on, state, open_issues, closed_issues, url}
"""
from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod

import requests

from app import config


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class Source(ABC):
    name = "base"

    @abstractmethod
    def list_milestones(self) -> list[dict]: ...

    @abstractmethod
    def list_issues(self, since: str | None = None) -> list[dict]:
        """All issues (open + closed). If `since` (ISO time) is given, only those updated after it."""

    @abstractmethod
    def get_comments(self, number: int) -> list[dict]: ...

    @abstractmethod
    def keyword_search(self, query: str, limit: int = 10) -> list[dict]:
        """Keyword search over issues (title, body and comments). Returns issues."""

    def get_issue(self, number: int) -> dict | None:
        for issue in self.list_issues():
            if issue["number"] == number:
                return {**issue, "comments": self.get_comments(number)}
        return None


# --------------------------------------------------------------------------- #
# Mock source: seed JSON + simulated live updates (see scripts/simulate_update.py)
# --------------------------------------------------------------------------- #
class MockSource(Source):
    name = "mock"

    def __init__(self):
        self.base_url = f"https://github.com/{config.GITHUB_REPO or 'demo/atlas-project'}"
        self._load()

    def _load(self):
        seed = json.loads(config.SEED_FILE.read_text(encoding="utf-8"))
        updates = {}
        if config.MOCK_UPDATES_FILE.exists():
            updates = json.loads(config.MOCK_UPDATES_FILE.read_text(encoding="utf-8"))
        self.project = seed["project"]
        ms_by_key = {}
        self.milestones = []
        for i, m in enumerate(seed["milestones"], start=1):
            ms = {"number": i, "title": m["title"], "description": m["description"],
                  "due_on": m["due_on"], "state": m["state"], "open_issues": 0,
                  "closed_issues": 0, "url": f"{self.base_url}/milestone/{i}"}
            ms_by_key[m["key"]] = ms
            self.milestones.append(ms)

        raw_issues = seed["issues"] + updates.get("issues", [])
        extra_comments = updates.get("comments", [])
        state_changes = {c["number"]: c for c in updates.get("state_changes", [])}
        self.issues, self.comments = [], {}
        for raw in raw_issues:
            n = raw["number"]
            url = f"{self.base_url}/issues/{n}"
            comments_raw = list(raw.get("comments", [])) + [c for c in extra_comments if c["issue"] == n]
            comments = []
            for idx, c in enumerate(comments_raw, start=1):
                comments.append({"id": f"{n}-{idx}", "issue_number": n, "author": c["author"],
                                 "created_at": c["created_at"], "body": c["body"],
                                 "url": f"{url}#issuecomment-{n}{idx:03d}"})
            state = raw["state"]
            closed_at = raw.get("closed_at")
            if n in state_changes:
                state = state_changes[n]["state"]
                closed_at = state_changes[n].get("at") if state == "closed" else None
            times = [raw["created_at"], closed_at or ""] + [c["created_at"] for c in comments]
            ms = ms_by_key.get(raw.get("milestone"))
            if ms:
                ms["open_issues" if state == "open" else "closed_issues"] += 1
            self.issues.append({
                "number": n, "title": raw["title"], "body": raw["body"], "state": state,
                "labels": raw.get("labels", []), "milestone": ms["title"] if ms else None,
                "created_at": raw["created_at"], "updated_at": max(times),
                "closed_at": closed_at, "url": url,
            })
            self.comments[n] = comments

    def list_milestones(self):
        return self.milestones

    def list_issues(self, since=None):
        self._load()  # re-read so simulated updates appear "live"
        if since:
            return [i for i in self.issues if i["updated_at"] > since]
        return self.issues

    def get_comments(self, number):
        return self.comments.get(number, [])

    def keyword_search(self, query, limit=10):
        q = _tokens(query)
        scored = []
        for issue in self.list_issues():
            text = issue["title"] + " " + issue["body"] + " " + " ".join(
                c["body"] for c in self.get_comments(issue["number"]))
            score = len(q & _tokens(text)) + 2 * len(q & _tokens(issue["title"]))
            if score:
                scored.append((score, issue))
        scored.sort(key=lambda x: -x[0])
        return [i for _, i in scored[:limit]]


# --------------------------------------------------------------------------- #
# GitHub source: live data through the GitHub REST API
# --------------------------------------------------------------------------- #
class GitHubSource(Source):
    name = "github"
    API = "https://api.github.com"

    def __init__(self, token: str | None = None, repo: str | None = None):
        self.token = token or config.GITHUB_TOKEN
        self.repo = repo or config.GITHUB_REPO
        if not self.token or not self.repo:
            raise RuntimeError("DATA_SOURCE=github needs GITHUB_TOKEN and GITHUB_REPO in .env")
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {self.token}",
                               "Accept": "application/vnd.github+json",
                               "X-GitHub-Api-Version": "2022-11-28"})
        self._comment_cache: dict[int, tuple[str, list[dict]]] = {}

    def _get(self, path: str, params: dict | None = None) -> list | dict:
        url, out = f"{self.API}{path}", None
        params = dict(params or {})
        while url:
            for attempt in range(3):
                r = self.s.get(url, params=params, timeout=30)
                if r.status_code in (403, 429) and "rate limit" in r.text.lower():
                    time.sleep(5 * (attempt + 1))
                    continue
                break
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, list):
                return data
            out = (out or []) + data
            url, params = r.links.get("next", {}).get("url"), None
        return out or []

    @staticmethod
    def _norm_issue(i: dict) -> dict:
        return {"number": i["number"], "title": i["title"], "body": i.get("body") or "",
                "state": i["state"], "labels": [l["name"] for l in i.get("labels", [])],
                "milestone": (i.get("milestone") or {}).get("title"),
                "created_at": i["created_at"], "updated_at": i["updated_at"],
                "closed_at": i.get("closed_at"), "url": i["html_url"]}

    def list_milestones(self):
        data = self._get(f"/repos/{self.repo}/milestones", {"state": "all", "per_page": 100})
        return [{"number": m["number"], "title": m["title"], "description": m.get("description") or "",
                 "due_on": (m.get("due_on") or "")[:10], "state": m["state"],
                 "open_issues": m["open_issues"], "closed_issues": m["closed_issues"],
                 "url": m["html_url"]} for m in data]

    def list_issues(self, since=None):
        params = {"state": "all", "per_page": 100}
        if since:
            params["since"] = since
        data = self._get(f"/repos/{self.repo}/issues", params)
        return [self._norm_issue(i) for i in data if "pull_request" not in i]

    def get_comments(self, number, updated_at: str | None = None):
        cached = self._comment_cache.get(number)
        if cached and updated_at and cached[0] == updated_at:
            return cached[1]
        data = self._get(f"/repos/{self.repo}/issues/{number}/comments", {"per_page": 100})
        comments = [{"id": str(c["id"]), "issue_number": number, "author": c["user"]["login"],
                     "created_at": c["created_at"], "body": c.get("body") or "",
                     "url": c["html_url"]} for c in data]
        if updated_at:
            self._comment_cache[number] = (updated_at, comments)
        return comments

    def get_issue(self, number):
        i = self._get(f"/repos/{self.repo}/issues/{number}")
        if not i or "pull_request" in i:
            return None
        issue = self._norm_issue(i)
        return {**issue, "comments": self.get_comments(number, issue["updated_at"])}

    def keyword_search(self, query, limit=10):
        data = self._get("/search/issues", {"q": f"repo:{self.repo} is:issue {query}",
                                            "per_page": limit})
        return [self._norm_issue(i) for i in data.get("items", [])]


_source: Source | None = None


def get_source() -> Source:
    global _source
    if _source is None:
        _source = GitHubSource() if config.DATA_SOURCE == "github" else MockSource()
    return _source

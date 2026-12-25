"""Create the demo project (labels, milestones, issues, comments) in YOUR GitHub repo.

    python -m scripts.seed_github

Needs GITHUB_TOKEN and GITHUB_REPO in .env. Use a new, empty repo. Takes ~3 minutes
(it pauses between writes to respect GitHub's limits on content creation).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

from app import config  # noqa: E402

API = "https://api.github.com"


def main():
    if not config.GITHUB_TOKEN or not config.GITHUB_REPO:
        sys.exit("Set GITHUB_TOKEN and GITHUB_REPO in .env first.")
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                      "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
    repo = config.GITHUB_REPO

    def call(method, path, **kw):
        for attempt in range(5):
            r = s.request(method, f"{API}{path}", timeout=30, **kw)
            if r.status_code in (403, 429) and ("rate limit" in r.text.lower() or "abuse" in r.text.lower()):
                wait = 30 * (attempt + 1)
                print(f"  rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            if r.status_code == 422 and "already_exists" in r.text:
                return None
            r.raise_for_status()
            time.sleep(1.0)
            return r.json()
        raise RuntimeError("Too many rate-limit retries")

    r = s.get(f"{API}/repos/{repo}/issues", params={"state": "all", "per_page": 1})
    r.raise_for_status()
    if r.json():
        sys.exit(f"{repo} already has issues. Use a new empty repo so issue numbers match the seed data.")

    seed = json.loads(config.SEED_FILE.read_text(encoding="utf-8"))
    print("Creating labels...")
    for lab in seed["labels"]:
        call("POST", f"/repos/{repo}/labels", json=lab)

    print("Creating milestones...")
    ms_numbers = {}
    for m in seed["milestones"]:
        res = call("POST", f"/repos/{repo}/milestones",
                   json={"title": m["title"], "description": m["description"],
                         "due_on": f"{m['due_on']}T23:59:59Z", "state": m["state"]})
        ms_numbers[m["key"]] = res["number"]

    print("Creating issues and comments (this is the slow part)...")
    for issue in sorted(seed["issues"], key=lambda i: i["number"]):
        body = f"{issue['body']}\n\n_Originally created: {issue['created_at'][:10]}_"
        payload = {"title": issue["title"], "body": body, "labels": issue["labels"]}
        if issue.get("milestone"):
            payload["milestone"] = ms_numbers[issue["milestone"]]
        res = call("POST", f"/repos/{repo}/issues", json=payload)
        if res["number"] != issue["number"]:
            print(f"  warning: created #{res['number']} for seed #{issue['number']}")
        for c in issue.get("comments", []):
            call("POST", f"/repos/{repo}/issues/{res['number']}/comments",
                 json={"body": f"**{c['author']}** ({c['created_at'][:10]}):\n\n{c['body']}"})
        if issue["state"] == "closed":
            call("PATCH", f"/repos/{repo}/issues/{res['number']}", json={"state": "closed"})
        print(f"  #{res['number']} {issue['title']}")
    print(f"\nDone: https://github.com/{repo}/issues\nNow set DATA_SOURCE=github in .env.")


if __name__ == "__main__":
    main()

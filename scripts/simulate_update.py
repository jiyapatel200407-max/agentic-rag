"""Simulate live changes in MOCK mode, to demo that the agent sees fresh data.

Each run applies the next update in the list (new comment, new blocker, closed issue).
In GitHub mode you don't need this: just edit issues on github.com.

    python -m scripts.simulate_update          # apply the next update
    python -m scripts.simulate_update --reset  # remove all simulated updates
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402

UPDATES = [
    ("comment", {"issue": 8, "author": "Anita (Legal)",
                 "body": "VeriFast contract is SIGNED as of today. Onboarding integration (#7) can go to production."}),
    ("issue", {"number": 26, "title": "Blocker: AWS Mumbai quota limit blocks SOC 2 backup encryption",
               "labels": ["blocker"], "milestone": "M3", "state": "open",
               "body": "Owner: Rahul\n\nAWS KMS request quota in ap-south-1 is too low to re-encrypt all backups. "
                       "Support ticket opened; until resolved, #12 cannot finish. Risk to the Dec 31 SOC 2 deadline.",
               "comments": []}),
    ("close", {"number": 17, "comment": {"author": "Dev",
               "body": "Redis cache shipped. p95 checkout latency is now 760 ms, below the 800 ms target."}}),
]


def simulate() -> str:
    path = config.MOCK_UPDATES_FILE
    data = json.loads(path.read_text()) if path.exists() else {"comments": [], "issues": [], "state_changes": [], "applied": 0}
    i = data.get("applied", 0)
    if i >= len(UPDATES):
        return "All simulated updates already applied. Use --reset to start over."
    now = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    kind, u = UPDATES[i]
    if kind == "comment":
        data["comments"].append({**u, "created_at": now})
        msg = f"New comment on #{u['issue']}: {u['body']}"
    elif kind == "issue":
        data["issues"].append({**u, "created_at": now})
        msg = f"New issue #{u['number']}: {u['title']}"
    else:
        data["comments"].append({"issue": u["number"], **u["comment"], "created_at": now})
        data["state_changes"].append({"number": u["number"], "state": "closed", "at": now})
        msg = f"Closed #{u['number']}: {u['comment']['body']}"
    data["applied"] = i + 1
    path.write_text(json.dumps(data, indent=2))
    return msg


if __name__ == "__main__":
    if "--reset" in sys.argv:
        config.MOCK_UPDATES_FILE.unlink(missing_ok=True)
        from app import indexing
        print("Simulated updates removed. Re-indexed:", indexing.sync(force=True))
    else:
        print(simulate())

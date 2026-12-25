"""Ask from the terminal.

    python -m scripts.ask "Summarize this quarter and the major risks"
    python -m scripts.ask --baseline "..."     # basic RAG instead
    python -m scripts.ask --trace "..."        # print the full trace as JSON
    python -m scripts.ask --session NAME "..." # continue a named chat (keeps history across runs)

Without --session every run is a fresh chat with no earlier conversation history.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import run_agent  # noqa: E402
from app.baseline import run_baseline  # noqa: E402
from app.runtime import run_sync  # noqa: E402


def main():
    argv = sys.argv[1:]
    session_id = None
    if "--session" in argv:
        i = argv.index("--session")
        if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
            sys.exit("--session needs a NAME\n" + __doc__)
        session_id = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    q = " ".join(args)
    r = run_sync(run_baseline(q) if "--baseline" in argv else run_agent(q, session_id=session_id))
    if "--trace" in argv:
        print(json.dumps({k: v for k, v in r.items() if k != "evidence"}, indent=2, default=str))
    if r.get("plan"):
        print("PLAN:", *[f"  - {s}" for s in r["plan"]["sub_questions"]], sep="\n")
    print("\nANSWER:\n" + r["answer"])
    print("\nSOURCES:")
    for s in r["verification"].get("sources", []):
        print(f"  [{s['id']}] {s['title']}  {s['url']}")
    m = r["metrics"]
    print(f"\n{m['latency_s']}s | {m['llm_calls']} LLM calls | {m['total_tokens']} tokens | "
          f"{len(r['tool_calls'])} tool calls | coverage {r['verification'].get('citation_coverage')}")


if __name__ == "__main__":
    main()

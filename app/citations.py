"""Citation verification: are the citations real, and do they plausibly support the claim?"""
from __future__ import annotations

import re

CITE_RE = re.compile(r"\[(E\d+)\]")
STOP = set("""a an the and or of to in on for with by is are was were be been it its this that
these those from as at has have had will would not no but if then than so we our their they he she
his her them which who what when where how all any can could should may might also into about over
after before up down out more most less new old""".split())


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1}


def _units(answer: str) -> list[str]:
    """Split an answer into claim-sized units (lines / bullets / sentences)."""
    units = []
    for line in answer.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or (line.endswith(":") and len(line) < 60):
            continue
        units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if s.strip())
    return units


def verify(answer: str, evidence: list[dict]) -> dict:
    by_id = {e["id"]: e for e in evidence}
    cited = CITE_RE.findall(answer)
    invalid = sorted({c for c in cited if c not in by_id}, key=lambda x: int(x[1:]))
    clean = answer
    for bad in invalid:  # strip hallucinated citations instead of showing broken links
        clean = clean.replace(f"[{bad}]", "")

    units = _units(clean)
    claim_units, uncited, weak = 0, [], []
    for u in units:
        ids = CITE_RE.findall(u)
        plain = CITE_RE.sub("", u).strip()
        if len(_content_tokens(plain)) < 4:  # too short to be a factual claim
            continue
        claim_units += 1
        if not ids:
            uncited.append(plain)
            continue
        claim = _content_tokens(plain)
        support = set().union(*(_content_tokens(by_id[i]["title"] + " " + by_id[i]["text"]) for i in ids))
        overlap = len(claim & support) / max(len(claim), 1)
        if overlap < 0.2:
            weak.append({"claim": plain, "cited": ids, "overlap": round(overlap, 2)})

    cited_valid = sorted({c for c in cited if c in by_id}, key=lambda x: int(x[1:]))
    return {
        "answer": clean,
        "cited_ids": cited_valid,
        "invalid_ids": invalid,
        "claims": claim_units,
        "uncited_claims": uncited,
        "weakly_supported": weak,
        "citation_coverage": round(1 - len(uncited) / claim_units, 2) if claim_units else 1.0,
        "sources": [{"id": i, "title": by_id[i]["title"], "url": by_id[i]["source_url"]} for i in cited_valid],
    }


def linkify(answer: str, evidence: list[dict]) -> str:
    """Turn [E3] into a clickable markdown link [3](url)."""
    urls = {e["id"]: e["source_url"] for e in evidence}
    return CITE_RE.sub(lambda m: f"[[{m.group(1)[1:]}]]({urls[m.group(1)]})" if m.group(1) in urls else "",
                       answer)

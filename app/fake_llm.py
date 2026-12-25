"""A scripted stand-in for a chat model, so the whole pipeline (graph, MCP tools, memory,
citations, evals) can be tested offline and in CI without an API key.
Set LLM_PROVIDER=fake. Its answers are mechanical; it only exercises the plumbing."""
from __future__ import annotations

import re
import uuid

from langchain_core.messages import AIMessage, ToolMessage


def _last_human(messages) -> str:
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


class _Structured:
    def __init__(self, schema):
        self.schema = schema

    async def ainvoke(self, messages, config=None):
        name = self.schema.__name__
        text = _last_human(messages)
        msg = text.split("User's latest message:")[-1].strip()
        if name == "Plan":
            is_memory = msg.lower().startswith(("remember", "note that"))
            parsed = self.schema(rewritten_query=msg, needs_research=not is_memory,
                                 sub_questions=[] if is_memory else [msg],
                                 reasoning="fake planner: one sub-question")
        elif name == "MemoryCandidates":
            items = []
            if re.search(r"\b(remember|priority|most important)\b", msg, re.I):
                items = [{"content": f"The user said: {msg}", "kind": "priority", "importance": 5}]
            parsed = self.schema(items=items)
        else:
            raise ValueError(name)
        return {"raw": AIMessage(content="", usage_metadata={"input_tokens": 100, "output_tokens": 20,
                                                             "total_tokens": 120}),
                "parsed": parsed, "parsing_error": None}


class _WithTools:
    async def ainvoke(self, messages, config=None):
        usage = {"input_tokens": 150, "output_tokens": 15, "total_tokens": 165}
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="Enough evidence.", usage_metadata=usage)
        q = _last_human(messages).split("Your sub-question:")[-1].strip()
        nums = re.findall(r"#(\d+)", q)
        calls = [{"name": "semantic_search", "args": {"query": q, "k": 4}, "id": uuid.uuid4().hex}]
        if nums:
            calls.append({"name": "get_issue", "args": {"number": int(nums[0])}, "id": uuid.uuid4().hex})
        return AIMessage(content="", tool_calls=calls, usage_metadata=usage)


class FakeLLM:
    def with_structured_output(self, schema, include_raw=False):
        return _Structured(schema)

    def bind_tools(self, tools):
        return _WithTools()

    async def ainvoke(self, messages, config=None):
        text = _last_human(messages)
        blocks = re.findall(r"\[(E\d+)\] ([^\n]+)", text)
        seen, lines = set(), []
        for eid, title in blocks:
            if eid not in seen and len(lines) < 4:
                seen.add(eid)
                lines.append(f"- Relevant source: {title} [{eid}]")
        body = "\n".join(lines) or "I could not find information about this in the tracker."
        return AIMessage(content=f"Summary based on the tracker.\n{body}",
                         usage_metadata={"input_tokens": 300, "output_tokens": 60, "total_tokens": 360})

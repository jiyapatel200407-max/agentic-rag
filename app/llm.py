"""LLM factory + per-run metrics (LLM calls, tokens, latency per step)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app import config


def get_llm():
    if config.LLM_PROVIDER == "fake":  # offline tests / CI
        from app.fake_llm import FakeLLM
        return FakeLLM()
    from langchain.chat_models import init_chat_model
    kwargs = {"max_retries": 6}
    if config.LLM_TEMPERATURE is not None:
        kwargs["temperature"] = config.LLM_TEMPERATURE
    return init_chat_model(config.LLM_MODEL, model_provider=config.LLM_PROVIDER, **kwargs)


def text_of(msg) -> str:
    t = getattr(msg, "text", msg)
    if isinstance(t, str):  # langchain-core 1.x: property (str subclass)
        return str(t)
    return t() if callable(t) else str(t)


@dataclass
class RunMetrics:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    steps: list = field(default_factory=list)

    def record(self, step: str, msg, seconds: float):
        usage = getattr(msg, "usage_metadata", None) or {}
        self.llm_calls += 1
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        self.steps.append({"step": step, "seconds": round(seconds, 2),
                           "input_tokens": usage.get("input_tokens", 0),
                           "output_tokens": usage.get("output_tokens", 0)})

    def as_dict(self):
        return {"llm_calls": self.llm_calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens, "steps": self.steps}


async def call_llm(runnable, messages, metrics: RunMetrics, step: str, config_=None):
    """Invoke a chat model (or structured-output runnable with include_raw=True) and record usage."""
    t0 = time.perf_counter()
    out = await runnable.ainvoke(messages, config=config_)
    raw = out["raw"] if isinstance(out, dict) and "raw" in out else out
    metrics.record(step, raw, time.perf_counter() - t0)
    return out

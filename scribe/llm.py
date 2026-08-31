"""Thin LLM client.

Deliberately thin. The interesting engineering in this project is the eval
harness, not the client, and a fat abstraction over one API is a smell. What
this does buy us:

  * one place to record latency and token cost, so every eval row carries them
  * one place to hang tracing (Langfuse / OTel) when you add it
  * a provider seam so the whole harness runs offline in CI with no API key
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    # Rough public pricing, per million tokens. Kept here so cost shows up in
    # the eval table -- "accurate but 40x the cost" is a real result.
    PRICES: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {"default": (3.0, 15.0)}, repr=False
    )

    @property
    def cost_usd(self) -> float:
        inp, out = self.PRICES.get(self.model, self.PRICES["default"])
        return (self.input_tokens * inp + self.output_tokens * out) / 1_000_000


class Provider(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> LLMResponse: ...


class AnthropicProvider:
    """Real provider. Requires ANTHROPIC_API_KEY and the `anthropic` package."""

    def __init__(self, model: str = "claude-sonnet-4-5", api_key: Optional[str] = None):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install anthropic") from e
        import anthropic

        self.name = model
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ["ANTHROPIC_API_KEY"]
        )

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> LLMResponse:
        t0 = time.perf_counter()
        msg = self._client.messages.create(
            model=self.name,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        dt = (time.perf_counter() - t0) * 1000
        text = "".join(b.text for b in msg.content if b.type == "text")
        return LLMResponse(
            text=text,
            model=self.name,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            latency_ms=dt,
        )


class OfflineProvider:
    """No-op provider so the harness is runnable and testable with no key.

    Returns an empty claim list. Pair it with `scribe.baseline` when you want
    a non-trivial offline system to score.
    """

    name = "offline"

    def complete(self, system: str, user: str, max_tokens: int = 4096) -> LLMResponse:
        return LLMResponse(text='{"claims": []}', model=self.name)


def get_provider(name: Optional[str] = None) -> Provider:
    name = name or os.environ.get("SCRIBE_PROVIDER", "auto")
    if name == "offline":
        return OfflineProvider()
    if name in ("auto", "anthropic"):
        if os.environ.get("ANTHROPIC_API_KEY"):
            model = os.environ.get("SCRIBE_MODEL", "claude-sonnet-4-5")
            return AnthropicProvider(model=model)
        if name == "anthropic":
            raise RuntimeError("ANTHROPIC_API_KEY not set")
    return OfflineProvider()


# ---------------------------------------------------------------------------
# JSON extraction. Models wrap JSON in prose and fences more often than the
# docs suggest; a lenient parser here saves a lot of spurious eval failures.
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text: str) -> Any:
    m = _FENCE.search(text)
    candidate = m.group(1) if m else text
    candidate = candidate.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            return json.loads(candidate[start : end + 1])
        raise

"""Steps 1, 4 and 5 - calling the foundation model.

* Step 1: model chosen via LLM_MODEL (default: a small, fast, cheap model).
* Step 4: conservative sampling (low temperature, capped output length).
* Step 5: structured output - the model is *forced* to call a tool whose input
  schema is generated from the `LLMAnswer` Pydantic model, and the result is
  re-validated with Pydantic.
"""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import ValidationError

from .config import Settings
from .embeddings import tokenize
from .ingestion import RetrievedChunk
from .prompts import TOOL_NAME, build_system_prompt, build_user_prompt
from .schemas import Citation, LLMAnswer


class LLMError(RuntimeError):
    """Model call failed or returned something unusable -> escalate to a human."""


class LLMClient(Protocol):
    name: str

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> LLMAnswer: ...


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, settings: Settings, client=None) -> None:
        self.settings = settings
        if client is None:
            import anthropic

            client = anthropic.Anthropic(
                api_key=settings.anthropic_api_key,
                timeout=settings.request_timeout_s,
                max_retries=2,
            )
        self.client = client
        self.tool = {
            "name": TOOL_NAME,
            "description": "Submit the final answer to the customer's question, with citations.",
            "input_schema": LLMAnswer.model_json_schema(),
        }

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> LLMAnswer:
        s = self.settings
        params: dict = {
            "model": s.llm_model,
            "max_tokens": s.max_output_tokens,
            "temperature": s.temperature,  # Step 4: low = consistent, factual
            "system": build_system_prompt(s.company_name),
            "messages": [{"role": "user", "content": build_user_prompt(question, chunks)}],
            "tools": [self.tool],
            "tool_choice": {"type": "tool", "name": TOOL_NAME},  # Step 5: force structured output
        }
        if s.top_p is not None:
            params["top_p"] = s.top_p

        try:
            response = self.client.messages.create(**params)
        except Exception as exc:  # network, auth, rate-limit, overload ...
            raise LLMError(f"model call failed: {type(exc).__name__}: {exc}") from exc

        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == TOOL_NAME:
                try:
                    return LLMAnswer.model_validate(block.input)
                except ValidationError as exc:
                    raise LLMError(f"model output failed schema validation: {exc}") from exc
        raise LLMError("model did not return the structured tool call")


class MockLLM:
    """Offline stand-in so the whole pipeline runs with no API key.

    It is *extractive*: it copies the most relevant sentences from the top
    retrieved policy and cites them. It cannot reason, paraphrase or detect
    trick questions the way a real model can - use it for demos and tests only."""

    name = "mock"

    _SENT = re.compile(r"(?<=[.!?])\s+|\n+")

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> LLMAnswer:
        q = set(tokenize(question))
        if not chunks or not q:
            return LLMAnswer(answerable=False, answer="", confidence=0.0, reason_if_unanswerable="no context")

        # Score every sentence of every excerpt by word overlap with the question,
        # pick the excerpt holding the best sentence (ties -> better retrieval rank)
        # and answer with its two best sentences.
        best_chunk, best_units, best_overlap = None, [], 0
        for chunk in chunks:  # already ordered by retrieval score
            body = chunk.text.split("\n", 1)[1] if "\n" in chunk.text else chunk.text
            units = [u.strip() for u in self._SENT.split(body) if len(u.strip()) > 20]
            scored = sorted(
                ((len(q & set(tokenize(u))), i, u) for i, u in enumerate(units)),
                key=lambda t: (-t[0], t[1]),
            )[:2]
            if scored and scored[0][0] > best_overlap:
                best_chunk, best_units, best_overlap = chunk, scored, scored[0][0]

        if best_chunk is None or best_overlap / len(q) < 0.5:
            return LLMAnswer(
                answerable=False,
                answer="",
                confidence=0.2,
                reason_if_unanswerable="Mock model found no sentence that matches the question.",
            )

        picked = [u for ov, _, u in sorted(best_units, key=lambda t: t[1]) if ov > 0]
        return LLMAnswer(
            answerable=True,
            answer=" ".join(picked),
            citations=[Citation(chunk_id=best_chunk.chunk_id, quote=u) for u in picked],
            confidence=round(0.5 + 0.5 * min(1.0, best_overlap / len(q)), 2),
        )


def make_llm(settings: Settings) -> LLMClient:
    provider = settings.effective_llm_provider
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set")
        return AnthropicLLM(settings)
    if provider == "mock":
        return MockLLM()
    raise ValueError(f"Unknown LLM_PROVIDER '{settings.llm_provider}' (use auto, anthropic or mock)")

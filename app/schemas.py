"""Pydantic models.

* `LLMAnswer`   - Step 5: the structured output the model is forced to produce.
* `AskRequest` / `AskResponse` - the public API contract.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str = Field(description="id of the policy excerpt that supports the claim, e.g. 'returns_refunds#2'")
    quote: str = Field(
        description="Short passage copied EXACTLY (verbatim) from that excerpt that supports the answer"
    )


class LLMAnswer(BaseModel):
    """What the model must return (via a forced tool call)."""

    answerable: bool = Field(
        description="True only if the provided policy excerpts fully answer the customer's question"
    )
    answer: str = Field(
        description="Customer-facing answer, max ~120 words. Empty string if answerable is false."
    )
    citations: list[Citation] = Field(
        default_factory=list, description="At least one citation when answerable is true"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="0-1 self-assessed confidence that the answer is fully supported"
    )
    reason_if_unanswerable: str | None = Field(
        default=None, description="Why the excerpts are insufficient (internal note for the human agent)"
    )


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    customer_id: str | None = Field(default=None, max_length=100)


class SourceRef(BaseModel):
    chunk_id: str
    source: str
    title: str
    quote: str


class ValidationReport(BaseModel):
    passed: bool
    checks: dict[str, bool]
    failures: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    status: Literal["answered", "escalated"]
    answer: str
    sources: list[SourceRef] = Field(default_factory=list)
    confidence: float | None = None
    ticket_id: int | None = None
    interaction_id: int
    validation: ValidationReport | None = None
    latency_ms: int


class EscalationOut(BaseModel):
    ticket_id: int
    created_at: str
    status: str
    reason: str
    question: str
    draft_answer: str | None
    customer_id: str | None

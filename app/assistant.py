"""The pipeline that ties every step together:

    question -> retrieve policies -> LLM (structured) -> validate -> answer
                      |                  |                 |
                      +------ anything uncertain or failing -+--> escalate to a human (Step 7)
"""

from __future__ import annotations

import time

from .config import Settings
from .db import Database, Escalation, Interaction
from .llm import LLMClient, LLMError
from .retriever import Retriever
from .schemas import AskResponse, LLMAnswer, SourceRef, ValidationReport
from .validator import validate_answer

ESCALATION_MESSAGE = (
    "I'm not able to answer that reliably from our policies, so I've passed your question to a human "
    "support agent. Your ticket number is #{ticket}. You'll hear back by email within 24 hours "
    "(Monday to Saturday)."
)


class SupportAssistant:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLMClient, db: Database) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.db = db

    def ask(self, question: str, customer_id: str | None = None) -> AskResponse:
        t0 = time.perf_counter()
        question = question.strip()
        retrieved = self.retriever.search(question, self.settings.top_k)
        retrieved_ids = [c.chunk_id for c in retrieved]

        # Nothing in the policies is even close -> don't spend an LLM call.
        if not retrieved or retrieved[0].score < self.settings.effective_min_retrieval_score:
            top = retrieved[0].score if retrieved else 0.0
            return self._escalate(
                t0, question, customer_id, retrieved_ids,
                reason=f"No relevant policy found (best retrieval score {top:.2f}).",
            )

        try:
            llm_answer = self.llm.generate(question, retrieved)
        except LLMError as exc:
            return self._escalate(t0, question, customer_id, retrieved_ids, reason=f"LLM error: {exc}")

        report = validate_answer(llm_answer, retrieved, self.settings.min_confidence)
        if not report.passed:
            return self._escalate(
                t0, question, customer_id, retrieved_ids,
                reason="Validation failed: " + "; ".join(report.failures),
                draft=llm_answer, report=report,
            )

        by_id = {c.chunk_id: c for c in retrieved}
        sources = [
            SourceRef(chunk_id=c.chunk_id, source=by_id[c.chunk_id].source,
                      title=by_id[c.chunk_id].title, quote=c.quote)
            for c in llm_answer.citations
        ]
        latency = self._ms(t0)
        with self.db.session() as s:
            row = Interaction(
                customer_id=customer_id, question=question, status="answered",
                answer=llm_answer.answer, confidence=llm_answer.confidence,
                retrieved_ids=retrieved_ids, validation=report.model_dump(),
                model=self.llm.name, latency_ms=latency,
            )
            s.add(row)
            s.flush()
            interaction_id = row.id

        return AskResponse(
            status="answered", answer=llm_answer.answer, sources=sources,
            confidence=llm_answer.confidence, interaction_id=interaction_id,
            validation=report, latency_ms=latency,
        )

    # ---- Step 7: handle uncertainty ------------------------------------
    def _escalate(
        self, t0: float, question: str, customer_id: str | None, retrieved_ids: list[str],
        reason: str, draft: LLMAnswer | None = None, report: ValidationReport | None = None,
    ) -> AskResponse:
        latency = self._ms(t0)
        with self.db.session() as s:
            row = Interaction(
                customer_id=customer_id, question=question, status="escalated",
                answer=None, confidence=draft.confidence if draft else None,
                retrieved_ids=retrieved_ids, validation=report.model_dump() if report else None,
                model=self.llm.name, latency_ms=latency,
            )
            s.add(row)
            s.flush()
            ticket = Escalation(
                interaction_id=row.id, reason=reason,
                draft_answer=draft.answer if draft and draft.answer else None,
            )
            s.add(ticket)
            s.flush()
            interaction_id, ticket_id = row.id, ticket.id

        return AskResponse(
            status="escalated", answer=ESCALATION_MESSAGE.format(ticket=ticket_id),
            ticket_id=ticket_id, interaction_id=interaction_id,
            confidence=draft.confidence if draft else None, validation=report, latency_ms=latency,
        )

    @staticmethod
    def _ms(t0: float) -> int:
        return int((time.perf_counter() - t0) * 1000)

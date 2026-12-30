"""Step 6 - validate that the answer is supported by the company policies.

The model is asked to cite policy excerpts with verbatim quotes. We then check,
in plain code (no second LLM call):

1. the model says it could answer,
2. at least one citation is given,
3. every cited excerpt id was really retrieved,
4. every quote really appears in the cited excerpt (so it cannot be invented),
5. every number in the answer appears in the cited excerpts (no made-up figures),
6. the model's confidence is above the threshold.

Any failed check -> the question is escalated to a human."""

from __future__ import annotations

import re

from .ingestion import RetrievedChunk
from .schemas import LLMAnswer, ValidationReport

_MD_CHARS = re.compile(r"[*_`#>]")
_SPACES = re.compile(r"\s+")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
MIN_QUOTE_CHARS = 8

_TRANSLATE = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "})


def normalize(text: str) -> str:
    text = text.translate(_TRANSLATE)
    text = _MD_CHARS.sub("", text)
    return _SPACES.sub(" ", text).strip().casefold()


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def validate_answer(
    answer: LLMAnswer, retrieved: list[RetrievedChunk], min_confidence: float
) -> ValidationReport:
    by_id = {c.chunk_id: c for c in retrieved}
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def record(name: str, ok: bool, message: str) -> None:
        checks[name] = ok
        if not ok:
            failures.append(message)

    record("model_says_answerable", answer.answerable, answer.reason_if_unanswerable or "model said it cannot answer")
    record("has_answer_text", bool(answer.answer.strip()), "answer text is empty")
    record("has_citations", bool(answer.citations), "no citations given")

    unknown = [c.chunk_id for c in answer.citations if c.chunk_id not in by_id]
    record("citations_exist", not unknown, f"cited excerpts that were not retrieved: {unknown}")

    bad_quotes = []
    for c in answer.citations:
        chunk = by_id.get(c.chunk_id)
        q = normalize(c.quote)
        if chunk is None or len(q) < MIN_QUOTE_CHARS or q not in normalize(chunk.text):
            bad_quotes.append(c.chunk_id)
    record("quotes_are_verbatim", not bad_quotes, f"quotes not found verbatim in the policy: {bad_quotes}")

    cited_text = " ".join(by_id[c.chunk_id].text for c in answer.citations if c.chunk_id in by_id)
    unsupported = sorted(_numbers(answer.answer) - _numbers(cited_text))
    record("numbers_are_supported", not unsupported, f"numbers in the answer not found in cited policy: {unsupported}")

    record(
        "confidence_ok",
        answer.confidence >= min_confidence,
        f"confidence {answer.confidence:.2f} below threshold {min_confidence:.2f}",
    )

    return ValidationReport(passed=all(checks.values()), checks=checks, failures=failures)

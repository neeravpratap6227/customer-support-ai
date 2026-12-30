"""Load the markdown policy files and split them into retrievable chunks.

Convention for policy files:  `# Document title` once at the top, then one
`## Section heading` per topic. Each section becomes one chunk (long sections
are split on paragraph boundaries)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str  # e.g. "returns_refunds#2"
    source: str  # file name, e.g. "returns_refunds.md"
    title: str  # document title
    heading: str  # section heading
    text: str  # what the LLM sees (and what citations must quote verbatim)

    @property
    def embed_text(self) -> str:
        return f"{self.title}. {self.heading}. {self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetrievedChunk(Chunk):
    score: float = 0.0


_H1 = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_SECTION_SPLIT = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", text):
        if current and len(current) + len(para) + 2 > max_chars:
            parts.append(current.strip())
            current = ""
        current += para + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def load_chunks(policies_dir: Path, max_chunk_chars: int = 900) -> list[Chunk]:
    files = sorted(Path(policies_dir).glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md policy files found in {policies_dir}")

    chunks: list[Chunk] = []
    for path in files:
        raw = path.read_text(encoding="utf-8")
        h1 = _H1.search(raw)
        title = h1.group(1).strip() if h1 else path.stem.replace("_", " ").title()

        # re.split with a capture group -> [preamble, heading1, body1, heading2, body2, ...]
        pieces = _SECTION_SPLIT.split(raw)
        sections = list(zip(pieces[1::2], pieces[2::2]))
        n = 0
        for heading, body in sections:
            body = body.strip()
            if not body:
                continue
            for part in _split_long(body, max_chunk_chars):
                n += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{path.stem}#{n}",
                        source=path.name,
                        title=title,
                        heading=heading.strip(),
                        text=f"{heading.strip()}\n{part}",
                    )
                )
    return chunks


def policies_fingerprint(policies_dir: Path) -> str:
    """Hash of all policy contents - used to know when the index is stale."""
    h = hashlib.sha256()
    for path in sorted(Path(policies_dir).glob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()

"""FAISS vector index over the policy chunks, persisted to disk."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from .config import Settings
from .embeddings import Embedder, make_embedder
from .ingestion import Chunk, RetrievedChunk, load_chunks, policies_fingerprint


class Retriever:
    def __init__(self, embedder: Embedder, index: faiss.Index, chunks: list[Chunk]) -> None:
        self.embedder = embedder
        self.index = index
        self.chunks = chunks

    # ---- build / persist ------------------------------------------------
    @classmethod
    def build(cls, settings: Settings) -> "Retriever":
        chunks = load_chunks(settings.policies_dir, settings.max_chunk_chars)
        embedder = make_embedder(settings.embedder, settings.embedding_model)
        texts = [c.embed_text for c in chunks]
        embedder.fit(texts)
        vectors = embedder.encode(texts)
        index = faiss.IndexFlatIP(vectors.shape[1])  # inner product == cosine (vectors are L2-normalised)
        index.add(vectors)
        return cls(embedder, index, chunks)

    def save(self, index_dir: Path, fingerprint: str, settings: Settings) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "policies.faiss"))
        (index_dir / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2), encoding="utf-8"
        )
        state = self.embedder.get_state()
        if state:
            np.savez(index_dir / "embedder_state.npz", **state)
        (index_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "embedder": settings.embedder,
                    "embedding_model": settings.embedding_model,
                    "max_chunk_chars": settings.max_chunk_chars,
                    "num_chunks": len(self.chunks),
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, settings: Settings) -> "Retriever":
        d = settings.index_dir
        chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        embedder = make_embedder(settings.embedder, settings.embedding_model)
        state_file = d / "embedder_state.npz"
        if state_file.exists():
            with np.load(state_file) as z:
                embedder.set_state({k: z[k] for k in z.files})
        index = faiss.read_index(str(d / "policies.faiss"))
        return cls(embedder, index, chunks)

    @classmethod
    def load_or_build(cls, settings: Settings, force: bool = False) -> "Retriever":
        """Reuse the saved index if the policies/embedder haven't changed."""
        fingerprint = policies_fingerprint(settings.policies_dir)
        manifest_path = settings.index_dir / "manifest.json"
        if not force and manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                m.get("fingerprint") == fingerprint
                and m.get("embedder") == settings.embedder
                and m.get("embedding_model") == settings.embedding_model
                and m.get("max_chunk_chars") == settings.max_chunk_chars
            ):
                return cls.load(settings)
        retriever = cls.build(settings)
        retriever.save(settings.index_dir, fingerprint, settings)
        return retriever

    # ---- query ----------------------------------------------------------
    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        qvec = self.embedder.encode_query([query])
        scores, ids = self.index.search(qvec, min(k, len(self.chunks)))
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            c = self.chunks[idx]
            results.append(RetrievedChunk(**c.to_dict(), score=float(score)))
        return results

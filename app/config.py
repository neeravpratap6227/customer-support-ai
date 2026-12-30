"""Central configuration. Every value can be overridden with an environment
variable or a line in `.env` (see `.env.example`)."""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    company_name: str = "NovaCart"

    # Step 1 - foundation model
    llm_provider: str = "auto"  # auto | anthropic | mock
    anthropic_api_key: str | None = None
    llm_model: str = "claude-haiku-5-5"
    request_timeout_s: float = 30.0

    # Step 4 - sampling: conservative, because support answers must be factual
    temperature: float = 0.1
    max_output_tokens: int = 700
    top_p: float | None = None

    # Retrieval
    policies_dir: Path = BASE_DIR / "data" / "policies"
    index_dir: Path = BASE_DIR / "data" / "index"
    embedder: str = "hash"  # hash | fastembed
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 4
    min_retrieval_score: float | None = None
    max_chunk_chars: int = 900

    # Step 6 - validation
    min_confidence: float = 0.6

    # Storage
    database_url: str = "sqlite:///./support.db"

    # Optional protection for staff-only endpoints
    admin_token: str | None = None

    @field_validator("min_retrieval_score", "top_p", "anthropic_api_key", "admin_token", mode="before")
    @classmethod
    def _blank_is_none(cls, v):
        # `FOO=` in a .env file arrives as "" - treat that as "not set".
        return None if isinstance(v, str) and not v.strip() else v

    @property
    def effective_min_retrieval_score(self) -> float:
        if self.min_retrieval_score is not None:
            return self.min_retrieval_score
        # hash: keyword scores can't separate on/off-topic reliably, so this gate only
        #       catches questions with (almost) no word overlap; the LLM + validator do the rest.
        # fastembed: a starting point only - calibrate with scripts/inspect_retrieval.py.
        return 0.03 if self.embedder == "hash" else 0.5

    @property
    def effective_llm_provider(self) -> str:
        if self.llm_provider == "auto":
            return "anthropic" if self.anthropic_api_key else "mock"
        return self.llm_provider


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""FastAPI backend.

Run:  uvicorn app.main:app --reload      then open http://127.0.0.1:8000
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import select

from .assistant import SupportAssistant
from .config import Settings, get_settings
from .db import Database, Escalation
from .llm import LLMClient, make_llm
from .retriever import Retriever
from .schemas import AskRequest, AskResponse, EscalationOut

STATIC_DIR = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings.database_url)
        db.init()
        retriever = Retriever.load_or_build(settings)
        app.state.settings = settings
        app.state.db = db
        app.state.retriever = retriever
        app.state.assistant = SupportAssistant(settings, retriever, llm or make_llm(settings), db)
        yield

    app = FastAPI(title=f"{settings.company_name} Support Assistant", version="1.0.0", lifespan=lifespan)

    def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
        if settings.admin_token and x_admin_token != settings.admin_token:
            raise HTTPException(status_code=401, detail="Missing or invalid X-Admin-Token")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        a: SupportAssistant = app.state.assistant
        return {
            "status": "ok",
            "company": settings.company_name,
            "llm_provider": a.llm.name,
            "llm_model": settings.llm_model if a.llm.name == "anthropic" else None,
            "embedder": settings.embedder,
            "policy_chunks": len(app.state.retriever.chunks),
            "database": settings.database_url.split(":", 1)[0].split("+")[0],
        }

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        # The pipeline does blocking I/O (LLM + DB), so keep it off the event loop.
        return await run_in_threadpool(app.state.assistant.ask, req.question, req.customer_id)

    @app.get("/escalations", response_model=list[EscalationOut], dependencies=[Depends(require_admin)])
    def list_escalations(status: str = Query("open", pattern="^(open|resolved|all)$"), limit: int = 50):
        """The queue a human support agent works from."""
        with app.state.db.session() as s:
            stmt = select(Escalation).order_by(Escalation.id.desc()).limit(min(limit, 200))
            if status != "all":
                stmt = stmt.where(Escalation.status == status)
            rows = s.scalars(stmt).all()
            return [
                EscalationOut(
                    ticket_id=e.id, created_at=e.created_at.isoformat(), status=e.status,
                    reason=e.reason, question=e.interaction.question,
                    draft_answer=e.draft_answer, customer_id=e.interaction.customer_id,
                )
                for e in rows
            ]

    @app.post("/escalations/{ticket_id}/resolve", dependencies=[Depends(require_admin)])
    def resolve_escalation(ticket_id: int):
        with app.state.db.session() as s:
            e = s.get(Escalation, ticket_id)
            if e is None:
                raise HTTPException(status_code=404, detail="Ticket not found")
            e.status = "resolved"
        return {"ticket_id": ticket_id, "status": "resolved"}

    @app.post("/reindex", dependencies=[Depends(require_admin)])
    def reindex():
        """Re-read the policy files and rebuild the FAISS index (after editing data/policies)."""
        retriever = Retriever.load_or_build(settings, force=True)
        app.state.retriever = retriever
        app.state.assistant.retriever = retriever
        return {"status": "reindexed", "policy_chunks": len(retriever.chunks)}

    return app


app = create_app()

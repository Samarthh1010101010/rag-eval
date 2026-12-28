"""
uvicorn app.api:create_app --factory

Answers flagged for review are withheld from the asker until a reviewer approves them.
"""
from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1)
    note: str = ""


def create_app(agent=None, audit=None, reviewer_key: str | None = None) -> FastAPI:
    if agent is None:
        from app.bootstrap import default_index
        from src.agent import Agent
        from src.llm import ExtractiveLLM, GeminiLLM

        llm = ExtractiveLLM() if os.getenv("LLM") == "demo" else GeminiLLM()
        agent = Agent(llm, default_index())
    if audit is None:
        from src.audit import AuditLog

        audit = AuditLog(os.getenv("AUDIT_DB", "audit.db"))
    key = reviewer_key or os.getenv("REVIEWER_KEY")
    app = FastAPI(title="Cited literature assistant")

    def reviewer_only(x_reviewer_key: str = Header(default="")):
        if not key or not hmac.compare_digest(x_reviewer_key.encode(), key.encode()):
            raise HTTPException(401, "reviewer key required")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.post("/ask")
    def ask(q: Question):
        try:
            result = agent.ask(q.question)
        except Exception as exc:
            audit.append("error", {"question": q.question, "error": type(exc).__name__})
            raise HTTPException(502, "model or retrieval failed") from exc
        rid = audit.append("answer", result.to_dict())
        held = result.status == "needs_review"
        return {"request_id": rid, "status": result.status,
                "answer": None if held else result.answer,
                "citations": [] if held else result.citations}

    @app.get("/answers/{request_id}")
    def get_answer(request_id: str):
        events = {e["kind"]: e["data"] for e in audit.events() if e["request_id"] == request_id}
        if "answer" not in events:
            raise HTTPException(404, "not found")
        a, review = events["answer"], events.get("review")
        released = a["status"] != "needs_review" or (review or {}).get("decision") == "approve"
        status = a["status"] if not review else f"review_{review['decision']}"
        return {"status": status, "answer": a["answer"] if released else None,
                "citations": a["citations"] if released else []}

    @app.get("/reviews", dependencies=[Depends(reviewer_only)])
    def reviews():
        return audit.pending_reviews()

    @app.post("/reviews/{request_id}", dependencies=[Depends(reviewer_only)])
    def decide(request_id: str, d: Decision):
        if request_id not in {e["request_id"] for e in audit.pending_reviews()}:
            raise HTTPException(404, "no pending review with that id")
        audit.append("review", d.model_dump(), request_id)
        return {"ok": True}

    @app.get("/metrics")
    def metrics():
        data = [e["data"] for e in audit.events("answer")]
        lat = sorted(d["latency_seconds"] for d in data)
        return {
            "requests": len(data),
            "errors": len(audit.events("error")),
            "abstained": sum(d["status"] == "abstained" for d in data),
            "needs_review": sum(d["status"] == "needs_review" for d in data),
            "p50_latency_seconds": lat[len(lat) // 2] if lat else None,
            "input_tokens": sum(d["input_tokens"] for d in data),
            "output_tokens": sum(d["output_tokens"] for d in data),
            "audit_chain_ok": audit.verify(),
        }

    return app

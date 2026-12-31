"""
uvicorn app.api:create_app --factory

Every question needs a session: a guest one, or an account made with app.users.
Answers flagged for review are withheld from the asker until a reviewer approves them.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import Cookie, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.auth import DAY, SESSION_SECONDS, AuthStore, Session

HOUR = 3600
STATIC = Path(__file__).parent / "static"            # built from web/ by "npm run build"
COOKIE = "session"


class Login(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=2000)


def create_app(agent=None, audit=None, auth: AuthStore | None = None) -> FastAPI:
    if agent is None:
        from app.bootstrap import default_index
        from src.agent import Agent
        from src.llm import ExtractiveLLM, GeminiLLM

        llm = ExtractiveLLM() if os.getenv("LLM") == "demo" else GeminiLLM(retries=2)
        agent = Agent(llm, default_index())
    if audit is None:
        from src.audit import AuditLog

        audit = AuditLog(os.getenv("AUDIT_DB", "audit.db"))
    if auth is None:
        auth = AuthStore(os.getenv("AUTH_DB", "auth.db"))
        if os.getenv("REVIEWER_PASSWORD"):            # for hosts without a disk or a shell
            auth.add_user(os.getenv("REVIEWER_NAME", "reviewer"), os.environ["REVIEWER_PASSWORD"], "reviewer")
    guest_hourly = int(os.getenv("GUEST_HOURLY", "5"))
    user_hourly = int(os.getenv("USER_HOURLY", "30"))
    daily = int(os.getenv("DAILY_LIMIT", "200"))      # all users together: caps model spend
    secure = os.getenv("COOKIE_SECURE", "1") != "0"   # set 0 only for plain http on localhost
    app = FastAPI(title="Cited literature assistant")

    def signed_in(session: str = Cookie(default="")) -> Session:
        who = auth.session(session)
        if who is None:
            raise HTTPException(401, "sign in or continue as a guest")
        return who

    def reviewer_only(who: Session = Depends(signed_in)) -> Session:
        if who.role != "reviewer":
            raise HTTPException(403, "reviewers only")
        return who

    def address(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def start(response: Response, token: str) -> dict:
        # SameSite=strict keeps other sites from sending this cookie, which covers CSRF
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=secure, samesite="strict")
        who = auth.session(token)
        return {"name": who.name, "role": who.role}

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/login")
    def login(body: Login, request: Request, response: Response):
        if not auth.allow((f"login:{address(request)}", 10, 15 * 60)):
            raise HTTPException(429, "too many sign-in attempts, try again later")
        token = auth.login(body.name, body.password)
        if token is None:
            raise HTTPException(401, "wrong name or password")
        return start(response, token)

    @app.post("/guest")
    def guest(request: Request, response: Response):
        if not auth.allow((f"guest:{address(request)}", 20, HOUR)):
            raise HTTPException(429, "too many guest sessions, try again later")
        return start(response, auth.guest())

    @app.post("/logout")
    def logout(response: Response, session: str = Cookie(default="")):
        auth.logout(session)
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/me")
    def me(who: Session = Depends(signed_in)):
        return {"name": who.name, "role": who.role}

    @app.get("/", include_in_schema=False)
    def home():
        page = STATIC / "index.html"
        if not page.exists():
            return PlainTextResponse("The web page is not built. Run: cd web && npm ci && npm run build", 503)
        return FileResponse(page, headers={
            "Cache-Control": "no-cache",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; font-src 'self' data:; "
                                       "frame-ancestors 'none'; base-uri 'none'"})

    app.mount("/assets", StaticFiles(directory=STATIC / "assets", check_dir=False))

    @app.get("/documents/{doc_id}", dependencies=[Depends(signed_in)])
    def document(doc_id: str):
        doc = agent.index.corpus.get(doc_id)
        if doc is None:
            raise HTTPException(404, "document not found")
        return {"doc_id": doc_id, "title": doc.get("title", ""), "text": doc.get("text", "")}

    @app.post("/ask")
    def ask(q: Question, request: Request, who: Session = Depends(signed_in)):
        # guests are counted by address, so a new guest session does not reset the limit
        mine = ((f"ask:{address(request)}", guest_hourly, HOUR) if who.role == "guest"
                else (f"ask:user:{who.name}", user_hourly, HOUR))
        if not auth.allow(mine, ("ask:everyone", daily, DAY)):
            raise HTTPException(429, "question limit reached, try again later")
        try:
            result = agent.ask(q.question)
        except Exception as exc:
            audit.append("error", {"question": q.question, "asked_by": who.name, "error": type(exc).__name__})
            raise HTTPException(502, "model or retrieval failed") from exc
        rid = audit.append("answer", {**result.to_dict(), "asked_by": who.name})
        held = result.status == "needs_review"
        return {"request_id": rid, "status": result.status,
                "answer": None if held else result.answer,
                "citations": [] if held else result.citations}

    @app.get("/answers/{request_id}")
    def get_answer(request_id: str, who: Session = Depends(signed_in)):
        events = {e["kind"]: e["data"] for e in audit.events() if e["request_id"] == request_id}
        mine = events.get("answer", {}).get("asked_by") == who.name
        if "answer" not in events or not (mine or who.role == "reviewer"):
            raise HTTPException(404, "not found")
        a, review = events["answer"], events.get("review")
        released = a["status"] != "needs_review" or (review or {}).get("decision") == "approve"
        status = a["status"] if not review else f"review_{review['decision']}"
        return {"status": status, "answer": a["answer"] if released else None,
                "citations": a["citations"] if released else []}

    @app.get("/reviews", dependencies=[Depends(reviewer_only)])
    def reviews():
        return audit.pending_reviews()

    @app.post("/reviews/{request_id}")
    def decide(request_id: str, d: Decision, who: Session = Depends(reviewer_only)):
        if request_id not in {e["request_id"] for e in audit.pending_reviews()}:
            raise HTTPException(404, "no pending review with that id")
        audit.append("review", {**d.model_dump(), "reviewer": who.name}, request_id)
        return {"ok": True}

    @app.get("/metrics", dependencies=[Depends(reviewer_only)])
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

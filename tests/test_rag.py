import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from app.api import create_app                    # noqa: E402
from app.bootstrap import build_index             # noqa: E402
from run_rag_eval import score                    # noqa: E402
from src.agent import Agent                       # noqa: E402
from src.audit import AuditLog                    # noqa: E402
from src.guardrails import check_citations, review_reasons  # noqa: E402
from src.llm import Reply, parse_reply            # noqa: E402

CORPUS = {
    "1": {"title": "Aspirin", "text": "Aspirin inhibits platelet aggregation."},
    "2": {"title": "Metformin", "text": "Metformin lowers hepatic glucose production."},
    "3": {"title": "Statins", "text": "Statins reduce LDL cholesterol."},
}


class Scripted:
    model = "scripted"

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def generate(self, system, contents, tools=None):
        self.seen.append([*contents])
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return Reply({"role": "model", "parts": [{"text": turn}]}, turn, [], 10, 5)
        return Reply({"role": "model", "parts": [{"functionCall": turn}]}, "", [turn], 10, 5)


def agent(*turns):
    llm = Scripted(*turns)
    return Agent(llm, build_index(CORPUS, "bm25"), k=1), llm


def test_cited_answer_is_released():
    a, _ = agent("Aspirin inhibits platelet aggregation [1].")
    r = a.ask("Does aspirin affect platelet aggregation?")
    assert (r.status, r.citations, r.input_tokens) == ("answered", ["1"], 10)


def test_tool_call_round_trip():
    call = {"name": "search_literature", "args": {"query": "metformin glucose"}, "id": "c1"}
    a, llm = agent(call, "Metformin lowers glucose production [2].")
    r = a.ask("What does aspirin do to platelets?")
    assert r.status == "answered" and "2" in r.retrieved
    assert llm.seen[-1][-1]["parts"][0]["functionResponse"]["id"] == "c1"


def test_invented_citation_is_repaired():
    a, _ = agent("Aspirin helps [999].", "Aspirin inhibits platelet aggregation [1].")
    assert a.ask("aspirin platelet").status == "answered"


def test_unrepaired_citation_goes_to_review():
    a, _ = agent("Aspirin helps [999].", "Aspirin still helps.")
    r = a.ask("aspirin platelet")
    assert r.status == "needs_review" and "failed_citation_check" in r.review_reasons


def test_abstains():
    a, _ = agent("INSUFFICIENT_EVIDENCE")
    assert a.ask("aspirin platelet").status == "abstained"


def test_review_rules():
    assert "patient_specific" in review_reasons("Should I stop aspirin?")
    assert "dosing" in review_reasons("What dose of metformin is used?")
    assert review_reasons("Statins reduce LDL cholesterol.") == []


def test_citation_after_full_stop():
    assert check_citations("Statins reduce LDL. [3]", ["3"])["ok"]


def test_parse_reply_skips_thoughts():
    data = {"candidates": [{"content": {"parts": [{"text": "hm", "thought": True}, {"text": "yes"}]}}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "thoughtsTokenCount": 4}}
    r = parse_reply(data)
    assert (r.text, r.input_tokens, r.output_tokens) == ("yes", 3, 6)


def test_audit_chain_detects_edits(tmp_path):
    log = AuditLog(str(tmp_path / "a.db"))
    log.append("answer", {"status": "answered"})
    log.append("answer", {"status": "abstained"})
    assert log.verify()
    log.db.execute("UPDATE events SET payload='{}' WHERE seq=1")
    assert not log.verify()


def test_held_answer_needs_approval(tmp_path):
    a, _ = agent("Aspirin inhibits platelet aggregation [1].")
    client = TestClient(create_app(a, AuditLog(str(tmp_path / "a.db")), reviewer_key="k"))
    body = client.post("/ask", json={"question": "Should I take aspirin?"}).json()
    rid = body["request_id"]
    assert body["status"] == "needs_review" and body["answer"] is None
    assert client.get("/reviews").status_code == 401
    assert client.get(f"/answers/{rid}").json()["answer"] is None
    ok = client.post(f"/reviews/{rid}", headers={"x-reviewer-key": "k"},
                     json={"decision": "approve", "reviewer": "sam"})
    assert ok.status_code == 200
    assert client.get(f"/answers/{rid}").json()["answer"].startswith("Aspirin")
    assert client.get("/metrics").json()["audit_chain_ok"]


def test_eval_scoring():
    row = dict(status="answered", citations=["1", "2"], retrieved=["1", "2"], relevant=["1"],
               latency_seconds=1.0, input_tokens=10, output_tokens=5, supported=[True, False])
    s = score([row])
    assert (s["citation_precision"], s["citation_recall"], s["faithfulness"]) == (0.5, 1.0, 0.5)


def test_endless_tool_calls_abstain():
    call = {"name": "search_literature", "args": {"query": "aspirin"}}
    a, _ = agent(*[call] * 5)
    assert a.ask("aspirin platelet").status == "abstained"


def test_mcp_exposes_tools():
    import asyncio

    from mcp_server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {"search_literature", "get_document"}


def test_demo_mode_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM", "demo")
    monkeypatch.setenv("DATASET", "sample")
    client = TestClient(create_app(audit=AuditLog(str(tmp_path / "a.db")), reviewer_key="k"))
    good = client.post("/ask", json={"question": "Do statins reduce LDL cholesterol?"}).json()
    assert good["status"] == "answered" and good["citations"] == ["s3"]
    bad = client.post("/ask", json={"question": "Who won the football match?"}).json()
    assert bad["status"] == "abstained"
    assert "Reviewer queue" in client.get("/").text


def test_gemini_retries_timeouts(monkeypatch):
    import requests

    from src import llm

    class OK:
        ok = True

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}

    outcomes = [requests.Timeout(), OK()]

    def post(*args, **kwargs):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.GeminiLLM(api_key="x", min_interval=0).generate("s", []).text == "hi"


def test_grouped_citations():
    check = check_citations("Statins inhibit synthesis [1, 3].", ["1", "3"])
    assert check["ok"] and check["cited"] == ["1", "3"]
    assert not check_citations("Statins inhibit synthesis [1, 999].", ["1"])["ok"]


def test_abstention_with_punctuation():
    a, _ = agent("INSUFFICIENT_EVIDENCE.")
    assert a.ask("aspirin platelet").status == "abstained"

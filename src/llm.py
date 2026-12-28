"""Minimal Gemini client with function calling. Uses the REST API so the request is visible."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import requests

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


@dataclass
class Reply:
    content: dict[str, Any]          # raw model turn, echoed back unchanged in tool loops
    text: str
    calls: list[dict[str, Any]]
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    model: str

    def generate(self, system: str, contents: list[dict], tools: list[dict] | None = None) -> Reply: ...


class GeminiLLM:
    def __init__(self, model: str | None = None, api_key: str | None = None, retries: int = 5,
                 min_interval: float | None = None):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set GEMINI_API_KEY")
        self.retries = retries
        # seconds between requests, to stay under a per-minute quota
        self.min_interval = float(os.getenv("GEMINI_MIN_INTERVAL", "0")) if min_interval is None else min_interval
        self._last = 0.0

    def generate(self, system, contents, tools=None) -> Reply:
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
        }
        if tools:
            body["tools"] = [{"functionDeclarations": tools}]

        return parse_reply(self._post(body))

    def _post(self, body: dict) -> dict:
        failure = ""
        for attempt in range(self.retries):
            time.sleep(max(0.0, self._last + self.min_interval - time.monotonic()))
            self._last = time.monotonic()
            try:
                r = requests.post(URL.format(model=self.model), json=body, timeout=90,
                                  headers={"x-goog-api-key": self.api_key})
            except (requests.Timeout, requests.ConnectionError) as exc:
                failure, wait = type(exc).__name__, 2 ** (attempt + 1)
            else:
                if r.ok:
                    return r.json()
                failure = f"HTTP {r.status_code}: {r.text[:600]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
                # a per-minute quota needs a much longer pause than a brief outage
                wait = 30 * (attempt + 1) if r.status_code == 429 else 2 ** (attempt + 1)
            if attempt < self.retries - 1:
                time.sleep(wait)
        raise RuntimeError(f"Gemini request failed ({self.model}): {failure}")


def parse_reply(data: dict) -> Reply:
    candidates = data.get("candidates") or [{}]
    content = candidates[0].get("content") or {"role": "model", "parts": []}
    parts = content.get("parts") or []
    usage = data.get("usageMetadata", {})
    return Reply(
        content=content,
        text="".join(p.get("text", "") for p in parts if not p.get("thought")).strip(),
        calls=[p["functionCall"] for p in parts if "functionCall" in p],
        input_tokens=usage.get("promptTokenCount", 0),
        output_tokens=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
    )


class ExtractiveLLM:
    """
    Demo stand-in that needs no API key. It is not a language model: it quotes the
    retrieved sentence sharing the most words with the question, or abstains.
    """

    model = "extractive-demo"

    def generate(self, system, contents, tools=None) -> Reply:
        prompt = contents[0]["parts"][0]["text"]
        question, _, docs = prompt.partition("\n\nRetrieved documents:\n")
        words = lambda t: {w for w in re.findall(r"[a-z]{4,}", t.lower())} - {"does", "what", "which", "question"}
        wanted = words(question)
        best, answer = 1, "INSUFFICIENT_EVIDENCE"
        for doc in json.loads(docs)["results"]:
            for sentence in re.split(r"(?<=[.!?])\s+", doc["text"].strip()):
                overlap = len(wanted & words(sentence))
                if overlap > best:
                    best, answer = overlap, f"{sentence.rstrip('.!?')} [{doc['doc_id']}]."
        return Reply({"role": "model", "parts": [{"text": answer}]}, answer, [])

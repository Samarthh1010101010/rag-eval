"""Print which Gemini models answer on this key, how fast, and why any request is refused."""
import os
import time

import requests

BASE = "https://generativelanguage.googleapis.com/v1beta"
H = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}

names = [m["name"].split("/")[1] for m in
         requests.get(f"{BASE}/models?pageSize=200", headers=H, timeout=60).json().get("models", [])
         if "generateContent" in m.get("supportedGenerationMethods", [])]
print("available:", names)
for name in [n for n in names if "flash" in n and not any(x in n for x in ("image", "tts", "audio", "live"))]:
    start = time.time()
    try:
        r = requests.post(f"{BASE}/models/{name}:generateContent", headers=H, timeout=120,
                          json={"contents": [{"parts": [{"text": "Reply with OK"}]}]})
        note = "" if r.ok else r.text[:900].replace("\n", " ")
        print(f"{name}: {r.status_code} in {time.time() - start:.1f}s {note}")
    except requests.RequestException as exc:
        print(f"{name}: {type(exc).__name__} after {time.time() - start:.1f}s")

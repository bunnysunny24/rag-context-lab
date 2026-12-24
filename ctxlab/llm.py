"""LLM clients behind one small interface: `chat(messages) -> str`.

- ExtractiveLLM: an offline, deterministic baseline. It picks the source sentence
  that best matches the question and cites it, or abstains. It needs no API key, so
  the full pipeline and its tests run anywhere, including CI.
- GeminiClient: Google Gemini over its REST API (key in GEMINI_API_KEY).
- OpenAICompatibleClient: any /chat/completions endpoint (OpenAI, Groq, Together,
  a local Ollama or vLLM server...).

The HTTP clients use only urllib, so the project has no runtime dependencies.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request

from .text import split_sentences, tokenize

_SOURCE_RE = re.compile(r"\[S(\d+)\] \(from [^)]*\) (.*?)(?=\n\n\[S\d+\] |\s*\Z)", re.DOTALL)
_QUESTION_RE = re.compile(r"Question:\s*(.*?)\s*Answer:", re.DOTALL)

IDK = "I don't know."


class LLM:
    name = "base"

    def chat(self, messages: list[dict]) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class ExtractiveLLM(LLM):
    """Answers with the single best-matching source sentence, cited, or abstains."""

    def __init__(self, min_overlap: float = 0.35):
        self.min_overlap = min_overlap
        self.name = "extractive-baseline"

    def chat(self, messages: list[dict]) -> str:
        user = messages[-1]["content"]
        q_match = _QUESTION_RE.search(user)
        question = q_match.group(1) if q_match else user
        # Only search the sources block, never the question itself.
        sources_block = user[: q_match.start()] if q_match else user
        user = sources_block.rstrip() + "\n\n"
        q_terms = set(tokenize(question))
        if not q_terms:
            return IDK
        candidates = [
            (label, sent, set(tokenize(sent)))
            for label, body in _SOURCE_RE.findall(user)
            for sent in split_sentences(body)
        ]
        candidates = [c for c in candidates if c[2]]
        if not candidates:
            return IDK
        # IDF over the candidate sentences: words that appear everywhere ("freight")
        # count for little, and a question word found in no sentence ("CEO") counts
        # for the most, which is what makes the baseline abstain.
        n = len(candidates)
        df: dict[str, int] = {}
        for _, _, terms in candidates:
            for t in terms:
                df[t] = df.get(t, 0) + 1
        idf = {t: math.log(1 + n / df.get(t, 0.5)) for t in q_terms}
        total = sum(idf.values())
        best = (0.0, None, None)
        for label, sent, terms in candidates:
            score = sum(idf[t] for t in q_terms & terms) / total
            if score > best[0]:
                best = (score, sent, label)
        score, sentence, label = best
        if sentence is None or score < self.min_overlap:
            return IDK
        return f"{sentence} [S{label}]"


def _post_json(url: str, payload: dict, headers: dict, retries: int = 3, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
        except urllib.error.URLError as e:
            last_error = e
        time.sleep(2**attempt)
    raise RuntimeError(f"Request failed after {retries} attempts: {last_error}")


class GeminiClient(LLM):
    def __init__(self, model: str | None = None, api_key: str | None = None, temperature: float = 0.0):
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use the Gemini client.")
        self.temperature = temperature
        self.name = f"gemini:{self.model}"

    def chat(self, messages: list[dict]) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        payload = {"contents": contents, "generationConfig": {"temperature": self.temperature}}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        out = _post_json(url, payload, {"x-goog-api-key": self.api_key})
        try:
            return "".join(p.get("text", "") for p in out["candidates"][0]["content"]["parts"]).strip()
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected Gemini response: {str(out)[:300]}") from e


class OpenAICompatibleClient(LLM):
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None, temperature: float = 0.0):
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.temperature = temperature
        self.name = f"openai-compatible:{self.model}"

    def chat(self, messages: list[dict]) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
        out = _post_json(f"{self.base_url}/chat/completions", payload, headers)
        try:
            return out["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected response: {str(out)[:300]}") from e


def make_llm(name: str) -> LLM:
    if name in ("extractive", "offline"):
        return ExtractiveLLM()
    if name == "gemini":
        return GeminiClient()
    if name in ("openai", "openai-compatible"):
        return OpenAICompatibleClient()
    raise ValueError(f"Unknown LLM: {name}")

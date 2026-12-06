"""LLM providers behind a single `generate(prompt, system)` call.

- gemini : Google Gemini API (free tier works). Needs GEMINI_API_KEY.
- ollama : local models such as mistral / llama3.1 via http://localhost:11434.
- groq   : hosted Llama/Mistral via Groq's OpenAI-compatible API. Needs GROQ_API_KEY.
- mock   : deterministic offline stub used by tests.
"""
from __future__ import annotations

import json
import os
import re
import time

import requests

from .config import DEFAULT_LLM_MODELS


class LLM:
    def __init__(self, provider: str, model: str = "", temperature: float = 0.1):
        self.provider = provider
        self.model = model or DEFAULT_LLM_MODELS[provider]
        self.temperature = temperature
        if provider == "gemini":
            from google import genai

            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("Set GEMINI_API_KEY in your environment or .env file.")
            self._client = genai.Client(api_key=key)
        elif provider == "groq":
            if not os.getenv("GROQ_API_KEY"):
                raise RuntimeError("Set GROQ_API_KEY in your environment or .env file.")
        elif provider not in ("ollama", "mock"):
            raise ValueError(f"Unknown LLM provider: {provider}")

    def generate(self, prompt: str, system: str = "", retries: int = 3) -> str:
        last = None
        for attempt in range(retries):
            try:
                return getattr(self, f"_gen_{self.provider}")(prompt, system)
            except Exception as e:  # rate limits / transient errors
                last = e
                time.sleep(2 ** attempt * 2)
        raise RuntimeError(f"LLM call failed after {retries} attempts: {last}")

    def _gen_gemini(self, prompt, system):
        from google.genai import types

        resp = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system or None, temperature=self.temperature
            ),
        )
        return resp.text or ""

    def _gen_ollama(self, prompt, system):
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        r = requests.post(
            f"{host}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": self.temperature, "num_ctx": 8192},
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]

    def _gen_groq(self, prompt, system):
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": self.temperature,
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _gen_mock(self, prompt, system):
        """Echo back the first sentence of each source with its citation tag, in the requested format."""
        sources = re.findall(r"\[(S\d+)\][^\n]*\n(.+?)(?=\n\[S\d+\]|\n*</sources>)", prompt, re.S)
        if "Return ONLY a JSON object" in prompt:
            keys = re.search(r"keys: (.+)", prompt).group(1).split(", ")
            first = sources[0] if sources else ("S1", "Not stated in the retrieved text.")
            return json.dumps({k.strip(): f"{first[1].strip()[:120]} [{first[0]}]" for k in keys})
        lines = [f"{txt.strip().split('. ')[0][:200]} [{tag}]" for tag, txt in sources[:3]]
        return "\n".join(lines) or "The retrieved context does not contain this information."


def extract_json(text: str) -> dict:
    """Parse the first JSON object in an LLM response (handles ```json fences)."""
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise

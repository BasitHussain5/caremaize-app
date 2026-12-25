"""Local free LLM client for CareMaize (docs/LOCAL_LLM.md).

Ollama HTTP client for Qwen2.5-1.5B-Instruct (``qwen2.5:1.5b``,
Apache-2.0). Localhost only by default; no API keys, no cloud calls.

Graceful degradation is explicit: if Ollama is not installed/running or
the model is not pulled, :meth:`OllamaClient.health_check` reports
``available=False`` with a reason, and :meth:`OllamaClient.generate`
raises :class:`LLMUnavailable`. Callers must then fall back to the
extractive/deterministic mode and label outputs as such — never pretend
the LLM ran.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"


class LLMUnavailable(RuntimeError):
    """Raised when the local LLM cannot be used; caller must degrade."""


@dataclass
class LLMHealth:
    available: bool
    model: str
    base_url: str
    reason: str
    installed_models: list[str]


@dataclass
class LLMResult:
    text: str
    model: str
    mode: str = "llm"  # explicit provenance flag for outputs
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class OllamaClient:
    """Minimal Ollama client (stdlib urllib only)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        timeout_s: float = 120.0,
        health_timeout_s: float = 2.0,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_BASE_URL).rstrip("/")
        if not self.base_url.startswith(("http://127.0.0.1", "http://localhost")):
            # Binding decision: local free model only. Refuse non-local hosts
            # so a stray env var cannot silently turn this into a cloud call.
            raise ValueError(
                f"Refusing non-local Ollama host {self.base_url!r}: "
                "CareMaize uses a local free model only (docs/LOCAL_LLM.md)."
            )
        self.timeout_s = timeout_s
        self.health_timeout_s = health_timeout_s
        self._health: LLMHealth | None = None

    def _get_json(self, path: str, timeout: float) -> dict:
        req = urllib.request.Request(self.base_url + path, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (localhost only, enforced above)
            return json.loads(resp.read().decode("utf-8"))

    def health_check(self, *, refresh: bool = False) -> LLMHealth:
        if self._health is not None and not refresh:
            return self._health
        try:
            data = self._get_json("/api/tags", self.health_timeout_s)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self._health = LLMHealth(
                available=False,
                model=self.model,
                base_url=self.base_url,
                reason=f"Ollama not reachable at {self.base_url} ({exc.__class__.__name__}); "
                "is Ollama installed and running?",
                installed_models=[],
            )
            return self._health
        installed = [m.get("name", "") for m in data.get("models", [])]
        # Accept exact tag or same model family tag (e.g. qwen2.5:1.5b-instruct).
        present = any(
            name == self.model or name.startswith(self.model.split(":")[0] + ":1.5b")
            for name in installed
        )
        self._health = LLMHealth(
            available=present,
            model=self.model,
            base_url=self.base_url,
            reason=(
                "Ollama running and model present."
                if present
                else f"Ollama running but model {self.model!r} not pulled "
                f"(installed: {installed or 'none'}). Run: ollama pull {self.model}"
            ),
            installed_models=installed,
        )
        return self._health

    def generate(
        self, prompt: str, *, temperature: float = 0.0, seed: int | None = None
    ) -> LLMResult:
        health = self.health_check()
        if not health.available:
            raise LLMUnavailable(health.reason)
        # num_predict cap added 2026-12-23 with Basit's approval: without it
        # qwen2.5:1.5b sometimes generates thousands of tokens without
        # stopping, stalling TEST chunks. S1-S3 ran uncapped; disclose in paper.
        options: dict = {"temperature": temperature, "num_predict": 512}
        if seed is not None:
            # Ollama honours options.seed; with temperature 0 this makes
            # comparative runs as deterministic as the runtime allows.
            options["seed"] = int(seed)
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": options,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 (localhost only)
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise LLMUnavailable(f"Ollama generate failed: {exc}") from exc
        text = (data.get("response") or "").strip()
        if not text:
            raise LLMUnavailable("Ollama returned an empty response.")
        return LLMResult(
            text=text, model=self.model,
            prompt_eval_count=data.get("prompt_eval_count"),
            eval_count=data.get("eval_count"),
        )

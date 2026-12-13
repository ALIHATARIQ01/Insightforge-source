"""Provider-agnostic LLM adapter.

- OpenAI-compatible backends (Google AI Studio, Groq, OpenRouter, Ollama, ...) via plain HTTPS (`requests`).
- Optional Anthropic backend via the official `anthropic` SDK (install `anthropic`, see requirements-optional.txt).
- Provider chain with fallback on 429 / 5xx / timeouts, exponential backoff with jitter.
- Token-bucket rate limiting, disk cache keyed by (provider, model, prompt hash, temperature),
  per-run call and token budgets, strict JSON validation with up to 2 repair retries.
Nothing here hard-codes a provider, model or key: everything comes from core.config (environment).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import requests
from pydantic import BaseModel, ValidationError

from core.config import ProviderConfig, Settings, get_settings

TEMPERATURE = 0.0
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class RetryableError(LLMError):
    pass


class BudgetExceeded(LLMError):
    pass


class ProvidersFailed(LLMError):
    """Every configured provider failed (details in the message)."""


class InvalidJSON(LLMError):
    """The model kept returning text that is not valid JSON for the schema."""


class ConnectError(LLMError):
    """Server unreachable (e.g. Ollama not running): not worth retrying the same provider."""


def _detail(r: Any) -> str:
    """Short, key-free error detail from an HTTP error response."""
    try:
        data = r.json()
        msg = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(msg, dict):
            msg = msg.get("message", msg)
        text = str(msg)
    except Exception:
        text = str(getattr(r, "text", ""))
    text = re.sub(r"\s+", " ", text).strip()[:160]
    return f" ({text})" if text else ""


class HttpSession(Protocol):
    def post(self, url: str, **kwargs: Any) -> Any: ...


class TokenBucket:
    """Simple token bucket: `rate_per_min` requests per minute, burst of the same size."""

    def __init__(self, rate_per_min: int, clock: Any = time.monotonic, sleep: Any = time.sleep) -> None:
        self.capacity = max(1, rate_per_min)
        self.tokens = float(self.capacity)
        self.rate = self.capacity / 60.0
        self.clock, self.sleep = clock, sleep
        self.last = clock()
        self.lock = threading.Lock()

    def acquire(self) -> float:
        """Take one token, sleeping if needed; returns seconds waited."""
        with self.lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= 1:
                self.tokens -= 1
                return 0.0
            wait = (1 - self.tokens) / self.rate
            self.sleep(wait)
            self.tokens = 0.0
            self.last = self.clock()
            return wait


class DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def key(provider: str, model: str, prompt: str, temperature: float) -> str:
        ph = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return hashlib.sha256(f"{provider}|{model}|{ph}|{temperature}".encode()).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        p = self.root / f"{key}.json"
        if p.exists():
            try:
                return dict(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def extract_json(text: str) -> Any:
    """Parse JSON from model output, tolerating ```json fences and leading prose."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models (e.g. via Ollama)
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
        end = max(t.rfind("}"), t.rfind("]"))
        if start >= 0 and end > start:
            return json.loads(t[start : end + 1])
        raise


class LLMClient:
    def __init__(
        self,
        providers: list[ProviderConfig],
        settings: Settings | None = None,
        session: HttpSession | None = None,
        sleep: Any = time.sleep,
        anthropic_factory: Any = None,
    ) -> None:
        if not providers:
            raise LLMError("No LLM provider configured")
        self.providers = providers
        self.s = settings or get_settings()
        self.session: Any = session or requests.Session()
        self.sleep = sleep
        self.bucket = TokenBucket(self.s.llm_requests_per_minute, sleep=sleep)
        self.cache = DiskCache(self.s.llm_cache_dir)
        self.anthropic_factory = anthropic_factory
        self.reset_budget()

    # ---- budget ---------------------------------------------------------------
    def reset_budget(self) -> None:
        self.calls = 0
        self.tokens = 0
        self.log: list[dict[str, Any]] = []

    def _check_budget(self) -> None:
        if self.calls >= self.s.llm_max_calls_per_run:
            raise BudgetExceeded(f"LLM call budget reached ({self.s.llm_max_calls_per_run} calls per run)")
        if self.tokens >= self.s.llm_max_tokens_per_run:
            raise BudgetExceeded(f"LLM token budget reached ({self.s.llm_max_tokens_per_run} tokens per run)")

    # ---- backends -------------------------------------------------------------
    def _openai_chat(self, p: ProviderConfig, system: str, user: str) -> tuple[str, int]:
        url = p.base_url.rstrip("/") + "/chat/completions"
        body: dict[str, Any] = {
            "model": p.model,
            "temperature": TEMPERATURE,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if p.json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            r = self.session.post(
                url,
                json=body,
                headers={"Authorization": f"Bearer {p.api_key}", "Content-Type": "application/json"},
                timeout=p.timeout or self.s.llm_timeout_seconds,
            )
        except requests.Timeout as e:
            raise RetryableError(
                f"{p.label}: timeout after {p.timeout or self.s.llm_timeout_seconds}s"
            ) from e
        except requests.ConnectionError as e:
            raise ConnectError(f"{p.label}: cannot connect to {p.base_url}") from e
        if r.status_code in RETRYABLE:
            raise RetryableError(f"{p.label}: HTTP {r.status_code}{_detail(r)}")
        if r.status_code >= 400:
            raise LLMError(f"{p.label}: HTTP {r.status_code}{_detail(r)}")
        try:
            data = r.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise RetryableError(f"{p.label}: malformed response") from e
        usage = data.get("usage") or {}
        tokens = int(usage.get("total_tokens") or (len(system) + len(user) + len(text)) // 4)
        return text, tokens

    def _anthropic_chat(self, p: ProviderConfig, system: str, user: str) -> tuple[str, int]:
        """Anthropic Messages API via the official SDK. Sampling params are not sent (current models reject them)."""
        if self.anthropic_factory is not None:
            client = self.anthropic_factory(p)
        else:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError(
                    "Anthropic backend configured but the 'anthropic' package is not installed"
                ) from e
            client = anthropic.Anthropic(
                api_key=p.api_key,
                base_url=p.base_url or None,
                timeout=float(self.s.llm_timeout_seconds),
                max_retries=0,
            )
        try:
            resp = client.beta.messages.create(
                model=p.model,
                max_tokens=4000,
                system=system,
                messages=[{"role": "user", "content": user}],
                betas=["server-side-fallback-2026-07-01"],
                extra_body={"fallbacks": "default"},
            )
        except Exception as e:
            status = getattr(e, "status_code", None)
            name = type(e).__name__
            if status in RETRYABLE or name in (
                "APITimeoutError",
                "APIConnectionError",
                "RateLimitError",
                "InternalServerError",
            ):
                raise RetryableError(f"{p.name}: {name}") from e
            raise LLMError(f"{p.name}: {name}") from e
        if getattr(resp, "stop_reason", None) == "refusal":
            raise LLMError(f"{p.name}: request declined by the model")
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        u = getattr(resp, "usage", None)
        tokens = int(getattr(u, "input_tokens", 0) + getattr(u, "output_tokens", 0)) if u else len(text) // 4
        return text, tokens

    # ---- public API -----------------------------------------------------------
    def complete_text(self, system: str, user: str) -> tuple[str, dict[str, Any]]:
        errors: list[str] = []
        prompt = system + "\n\n" + user
        for p in self.providers:
            key = self.cache.key(p.name + ":" + p.base_url, p.model, prompt, TEMPERATURE)
            hit = self.cache.get(key)
            if hit is not None:
                meta = {"provider": p.name, "model": p.model, "cached": True, "tokens": 0}
                self.log.append(meta)
                return str(hit["text"]), meta
            for attempt in range(3):
                self._check_budget()
                self.bucket.acquire()
                self.calls += 1
                try:
                    text, tokens = (self._anthropic_chat if p.kind == "anthropic" else self._openai_chat)(
                        p, system, user
                    )
                except RetryableError as e:
                    errors.append(str(e))
                    if attempt < 2:
                        self.sleep(min(30.0, (2**attempt) + random.uniform(0, 1)))
                    continue
                except LLMError as e:  # auth/model errors, unreachable server: try the next provider
                    errors.append(str(e))
                    break
                self.tokens += tokens
                self.cache.put(key, {"text": text, "provider": p.name, "model": p.model})
                meta = {"provider": p.name, "model": p.model, "cached": False, "tokens": tokens}
                self.log.append(meta)
                return text, meta
        raise ProvidersFailed("All LLM providers failed: " + "; ".join(errors[-6:]))

    def complete_json(
        self, system: str, user: str, model_cls: type[BaseModel]
    ) -> tuple[BaseModel, dict[str, Any]]:
        """Ask for JSON and validate it against `model_cls`; up to 2 repair retries."""
        msg = user
        last_err = ""
        for _ in range(3):
            text, meta = self.complete_text(system, msg)
            try:
                return model_cls.model_validate(extract_json(text)), meta
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:400]
                msg = (
                    user
                    + "\n\nYour previous reply was not valid JSON for the required schema. Error: "
                    + last_err
                    + "\nReply again with ONLY the corrected JSON object."
                )
        raise InvalidJSON("Invalid JSON after 2 repair attempts: " + last_err)


def build_llm(settings: Settings | None = None) -> LLMClient | None:
    s = settings or get_settings()
    if not s.llm_enabled:
        return None
    return LLMClient(s.providers, s)

"""Application configuration, read from environment variables (optionally a .env file)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(override=False)
except Exception:  # noqa: S110  # pragma: no cover
    pass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


class ProviderConfig(BaseModel):
    """One LLM backend. `kind` is 'openai' (any OpenAI-compatible API) or 'anthropic'."""

    name: str
    kind: str = "openai"
    base_url: str = ""
    model: str = ""
    api_key: str = Field(default="", repr=False)
    timeout: int | None = None  # seconds; None -> LLM_TIMEOUT_SECONDS
    json_mode: bool = False  # send response_format={"type": "json_object"}

    @property
    def label(self) -> str:
        return f"{self.name} ({self.model})"


class Settings(BaseModel):
    data_dir: Path
    max_upload_mb: int = 50
    max_analysis_rows: int = 200_000
    max_xlsx_uncompressed_mb: int = 200
    max_xlsx_ratio: int = 200
    wide_column_warning: int = 500
    random_seed: int = 42
    demo_mode: bool = False
    public_data: bool = True
    llm_max_calls_per_run: int = 8
    llm_max_tokens_per_run: int = 40_000
    llm_requests_per_minute: int = 10
    llm_timeout_seconds: int = 60
    providers: list[ProviderConfig] = Field(default_factory=list)

    @property
    def public_data_enabled(self) -> bool:
        return self.public_data and not self.demo_mode

    @property
    def db_path(self) -> Path:
        return self.data_dir / "insightforge.sqlite3"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def llm_cache_dir(self) -> Path:
        return self.data_dir / "llm_cache"

    @property
    def llm_enabled(self) -> bool:
        return (not self.demo_mode) and bool(self.providers)


def _providers_from_env() -> list[ProviderConfig]:
    """Build the provider chain. LLM_PROVIDERS (e.g. "ollama" or "primary,ollama") selects and orders
    providers; by default every configured provider is used in the order primary, secondary, ollama, anthropic."""
    found: dict[str, ProviderConfig] = {}
    json_mode = _env_bool("LLM_JSON_MODE", False)
    for prefix, name in (("LLM", "primary"), ("LLM2", "secondary")):
        url, model, key = _env(f"{prefix}_BASE_URL"), _env(f"{prefix}_MODEL"), _env(f"{prefix}_API_KEY")
        if url and model and key:
            found[name] = ProviderConfig(
                name=name, base_url=url, model=model, api_key=key, json_mode=json_mode
            )
    if _env("OLLAMA_MODEL"):
        found["ollama"] = ProviderConfig(
            name="ollama",
            base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            model=_env("OLLAMA_MODEL"),
            api_key=_env("OLLAMA_API_KEY", "ollama"),  # a local Ollama server ignores the key
            timeout=_env_int("OLLAMA_TIMEOUT_SECONDS", 300),  # small local models on CPU are slow
            json_mode=_env_bool("OLLAMA_JSON_MODE", True),
        )
    if _env("ANTHROPIC_API_KEY") and _env("ANTHROPIC_MODEL"):
        found["anthropic"] = ProviderConfig(
            name="anthropic",
            kind="anthropic",
            base_url=_env("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            model=_env("ANTHROPIC_MODEL"),
            api_key=_env("ANTHROPIC_API_KEY"),
        )
    order = [x.strip().lower() for x in _env("LLM_PROVIDERS").split(",") if x.strip()]
    if order:
        return [found[n] for n in order if n in found]
    return list(found.values())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        data_dir=Path(_env("INSIGHTFORGE_DATA_DIR", "./data")).resolve(),
        max_upload_mb=_env_int("INSIGHTFORGE_MAX_UPLOAD_MB", 50),
        max_analysis_rows=_env_int("INSIGHTFORGE_MAX_ANALYSIS_ROWS", 200_000),
        random_seed=_env_int("INSIGHTFORGE_RANDOM_SEED", 42),
        demo_mode=_env_bool("INSIGHTFORGE_DEMO_MODE", False),
        public_data=_env_bool("INSIGHTFORGE_PUBLIC_DATA", True),
        llm_max_calls_per_run=_env_int("LLM_MAX_CALLS_PER_RUN", 8),
        llm_max_tokens_per_run=_env_int("LLM_MAX_TOKENS_PER_RUN", 40_000),
        llm_requests_per_minute=_env_int("LLM_REQUESTS_PER_MINUTE", 10),
        llm_timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 60),
        providers=_providers_from_env(),
    )

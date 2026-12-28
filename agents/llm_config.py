"""Centralized Groq LLM and LangSmith tracing configuration for Shramii Voice AI."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from agents.config import get_app_config

# Preferred Groq models supporting strict JSON Schema structured outputs.
DEFAULT_GROQ_MODEL = get_app_config().groq_model
ALTERNATIVE_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_TEMPERATURE = get_app_config().llm_temperature
DEFAULT_GROQ_TIMEOUT_SECONDS = get_app_config().groq_timeout_seconds
DEFAULT_GROQ_MAX_RETRIES = get_app_config().groq_max_retries
DEFAULT_LANGSMITH_PROJECT = "shramii-voice-ai"

STRICT_JSON_SCHEMA_MODELS: frozenset[str] = frozenset(
    {
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    }
)


class GroqConfigurationError(RuntimeError):
    """Raised when required Groq credentials or model configuration are missing."""


class GroqSettings(BaseSettings):
    """Environment-backed Groq LLM configuration with secret masking."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model: str | None = Field(default=None, alias="GROQ_MODEL")
    groq_timeout_seconds: float = Field(
        default=DEFAULT_GROQ_TIMEOUT_SECONDS,
        gt=0.0,
        alias="GROQ_TIMEOUT_SECONDS",
    )
    groq_max_retries: int = Field(
        default=DEFAULT_GROQ_MAX_RETRIES,
        ge=0,
        le=5,
        alias="GROQ_MAX_RETRIES",
    )

    def resolve_api_key(self) -> str:
        """Return the configured Groq API key or raise an actionable error."""
        if self.groq_api_key is None or not self.groq_api_key.get_secret_value().strip():
            raise GroqConfigurationError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY (and optionally "
                f"GROQ_MODEL, default '{DEFAULT_GROQ_MODEL}') in your environment or .env "
                "file before running live Groq inference."
            )
        return self.groq_api_key.get_secret_value().strip()

    def resolve_model(self) -> str:
        """Return GROQ_MODEL override if configured, otherwise DEFAULT_GROQ_MODEL."""
        if self.groq_model and self.groq_model.strip():
            return self.groq_model.strip()
        return DEFAULT_GROQ_MODEL

    def supports_strict_json_schema(self, model_name: str | None = None) -> bool:
        """Return True when the target Groq model supports strict `json_schema` output."""
        target = (model_name or self.resolve_model()).strip().lower()
        return target in STRICT_JSON_SCHEMA_MODELS or "gpt-oss" in target


@lru_cache(maxsize=1)
def get_groq_settings() -> GroqSettings:
    """Return cached Groq LLM settings loaded from `.env`."""
    return GroqSettings()


@lru_cache(maxsize=4)
def _get_cached_default_chat_groq(
    model_name: str,
    temperature: float,
    timeout_seconds: float,
    max_retries: int,
) -> ChatGroq:
    """Reuse a shared `ChatGroq` client across DetailAgent and RAGService."""
    api_key = get_groq_settings().resolve_api_key()
    return ChatGroq(
        api_key=SecretStr(api_key),
        model=model_name,
        temperature=temperature,
        request_timeout=timeout_seconds,
        max_retries=max_retries,
    )


def is_groq_configured(settings: GroqSettings | None = None) -> bool:
    """Return True when a non-empty GROQ_API_KEY is configured."""
    cfg = settings or get_groq_settings()
    return bool(cfg.groq_api_key and cfg.groq_api_key.get_secret_value().strip())


def build_chat_groq(
    *,
    settings: GroqSettings | None = None,
    temperature: float | None = None,
) -> ChatGroq:
    """Return a configured `ChatGroq` client with sensible timeout and retry limits."""
    resolved_temp = (
        DEFAULT_GROQ_TEMPERATURE if temperature is None else float(temperature)
    )
    if settings is None:
        cfg = get_groq_settings()
        return _get_cached_default_chat_groq(
            cfg.resolve_model(),
            resolved_temp,
            cfg.groq_timeout_seconds,
            cfg.groq_max_retries,
        )

    api_key = settings.resolve_api_key()
    model_name = settings.resolve_model()
    return ChatGroq(
        api_key=SecretStr(api_key),
        model=model_name,
        temperature=resolved_temp,
        request_timeout=settings.groq_timeout_seconds,
        max_retries=settings.groq_max_retries,
    )


def build_structured_groq_runnable(
    schema: type[BaseModel],
    *,
    settings: GroqSettings | None = None,
    temperature: float | None = None,
) -> Any:
    """Bind `ChatGroq` to a Pydantic schema using strict json_schema where supported."""
    cfg = settings or get_groq_settings()
    model_name = cfg.resolve_model()
    llm = build_chat_groq(settings=settings, temperature=temperature)
    if cfg.supports_strict_json_schema(model_name):
        return llm.with_structured_output(schema, method="json_schema", strict=True)
    return llm.with_structured_output(schema, method="function_calling")


# ---------------------------------------------------------------------------
# Centralized LangSmith Observability Configuration
# ---------------------------------------------------------------------------


class LangSmithSettings(BaseSettings):
    """Environment-backed LangSmith tracing configuration with secret masking."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_api_key: SecretStr | None = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(
        default=DEFAULT_LANGSMITH_PROJECT,
        alias="LANGSMITH_PROJECT",
    )
    langsmith_endpoint: str | None = Field(default=None, alias="LANGSMITH_ENDPOINT")
    langsmith_workspace_id: str | None = Field(
        default=None,
        alias="LANGSMITH_WORKSPACE_ID",
    )

    def has_api_key(self) -> bool:
        """Return True when a non-empty LangSmith API key is configured."""
        return bool(
            self.langsmith_api_key and self.langsmith_api_key.get_secret_value().strip()
        )

    def is_enabled(self) -> bool:
        """Return True only when tracing is explicitly enabled AND an API key exists."""
        return bool(self.langsmith_tracing and self.has_api_key())

    def resolve_api_key(self) -> str:
        """Return the configured LangSmith API key or raise a safe error."""
        if not self.has_api_key():
            raise RuntimeError(
                "LANGSMITH_API_KEY is not configured. Set LANGSMITH_TRACING=true and "
                "LANGSMITH_API_KEY in .env to enable LangSmith tracing."
            )
        assert self.langsmith_api_key is not None
        return self.langsmith_api_key.get_secret_value().strip()

    def resolve_project(self) -> str:
        """Return the configured LangSmith project name, defaulting to shramii-voice-ai."""
        cleaned = (self.langsmith_project or "").strip()
        return cleaned or DEFAULT_LANGSMITH_PROJECT

    def resolve_endpoint(self) -> str:
        """Return the configured LangSmith API endpoint URL (or default US endpoint)."""
        cleaned = (self.langsmith_endpoint or "").strip().rstrip("/")
        return cleaned or "https://api.smith.langchain.com"

    def key_type(self) -> str:
        """Classify the configured LangSmith key type without revealing secret material."""
        if not self.has_api_key():
            return "none"
        raw = self.resolve_api_key()
        if raw.startswith("lsv2_tr_"):
            return "tracing_only"
        if raw.startswith("lsv2_pt_"):
            return "personal_access_token"
        if raw.startswith("lsv2_sk_"):
            return "service_key"
        return "other"


@lru_cache(maxsize=1)
def get_langsmith_settings() -> LangSmithSettings:
    """Return cached LangSmith settings loaded from `.env`."""
    return LangSmithSettings()


def configure_langsmith_tracing(
    settings: LangSmithSettings | None = None,
    *,
    force: bool = False,
) -> bool:
    """Export LangSmith environment variables when tracing is enabled.

    - Skips auto-configuration during pytest execution unless `force=True`,
      so normal automated tests never require LangSmith or upload noisy traces.
    - Remains safely disabled (returns False) when `LANGSMITH_TRACING` is false
      or `LANGSMITH_API_KEY` is absent.
    - Never prints or logs API keys.
    """
    if not force and (
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("SHRAMII_DISABLE_LANGSMITH") == "1"
    ):
        return False

    cfg = settings or get_langsmith_settings()
    if not cfg.is_enabled():
        return False

    api_key = cfg.resolve_api_key()
    project = cfg.resolve_project()

    if force:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = project
        if cfg.langsmith_endpoint and cfg.langsmith_endpoint.strip():
            os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint.strip()
        if cfg.langsmith_workspace_id and cfg.langsmith_workspace_id.strip():
            os.environ["LANGSMITH_WORKSPACE_ID"] = cfg.langsmith_workspace_id.strip()
    else:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_API_KEY", api_key)
        os.environ.setdefault("LANGSMITH_PROJECT", project)
        if cfg.langsmith_endpoint and cfg.langsmith_endpoint.strip():
            os.environ.setdefault("LANGSMITH_ENDPOINT", cfg.langsmith_endpoint.strip())
        if cfg.langsmith_workspace_id and cfg.langsmith_workspace_id.strip():
            os.environ.setdefault(
                "LANGSMITH_WORKSPACE_ID", cfg.langsmith_workspace_id.strip()
            )

    return True

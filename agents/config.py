"""Centralized runtime policy and configuration for Shramii Voice AI.

Single source of truth for non-secret model parameters, intent/DNC/safety
confidence thresholds, safety escalation policy, supported languages,
scheduling preferences, and RAG retrieval thresholds. Every setting can be
overridden cleanly via environment variables without duplicating constants
across agents or services.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SafetyPolicyConfig(BaseModel):
    """Centralized safety hazard policy shared across Calling, Detail, RAG, and Decision."""

    critical_hazard_types: tuple[str, ...] = (
        "burning_smell",
        "smoke",
        "sparks",
        "electric_shock",
        "gas_leak",
        "fire_risk",
    )
    high_hazard_types: tuple[str, ...] = (
        "abnormal_overheating",
        "electrical_hazard",
        "water_electrical_contact",
    )
    forbid_diy_repair_instructions: bool = True
    escalate_on_safety_at_any_stage: bool = True
    fallback_safety_escalation_on_model_error: bool = True


class LanguageConfig(BaseModel):
    """Supported conversational languages and normalization defaults."""

    default_language: str = "en"
    supported_languages: tuple[str, ...] = ("en", "hi", "hinglish")


class ShramiiAppConfig(BaseSettings):
    """Centralized, environment-backed non-secret application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM behavior
    groq_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0, alias="LLM_TEMPERATURE")
    groq_timeout_seconds: float = Field(default=30.0, gt=0.0, alias="GROQ_TIMEOUT_SECONDS")
    groq_max_retries: int = Field(default=2, ge=0, le=5, alias="GROQ_MAX_RETRIES")

    # Confidence thresholds
    intent_min_confidence: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        alias="INTENT_MIN_CONFIDENCE",
    )
    dnc_min_confidence: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        alias="DNC_MIN_CONFIDENCE",
    )
    safety_min_confidence: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        alias="SAFETY_MIN_CONFIDENCE",
    )

    # Scheduling preferences & thresholds
    business_timezone: str = Field(default="Asia/Kolkata", alias="BUSINESS_TIMEZONE")
    morning_end_hour: int = Field(default=12, ge=6, le=14, alias="SCHEDULE_MORNING_END_HOUR")
    afternoon_end_hour: int = Field(default=17, ge=13, le=19, alias="SCHEDULE_AFTERNOON_END_HOUR")
    evening_start_hour: int = Field(default=17, ge=15, le=21, alias="SCHEDULE_EVENING_START_HOUR")
    max_alternative_slots_to_present: int = Field(
        default=3,
        ge=1,
        le=10,
        alias="MAX_ALTERNATIVE_SLOTS_TO_PRESENT",
    )
    max_invalid_attempts_before_escalation: int = Field(
        default=3,
        ge=1,
        le=10,
        alias="MAX_INVALID_ATTEMPTS_BEFORE_ESCALATION",
    )
    max_clarification_attempts_before_escalation: int = Field(
        default=2,
        ge=1,
        le=10,
        alias="MAX_CLARIFICATION_ATTEMPTS_BEFORE_ESCALATION",
    )

    # RAG retrieval configuration
    rag_min_relevance_threshold: float = Field(
        default=0.42,
        ge=0.0,
        le=1.0,
        alias="RAG_MIN_RELEVANCE_THRESHOLD",
    )
    rag_top_k: int = Field(default=4, ge=1, le=20, alias="RAG_TOP_K")

    # Language & safety policies
    default_language: str = Field(default="en", alias="DEFAULT_LANGUAGE")
    safety_policy: SafetyPolicyConfig = Field(default_factory=SafetyPolicyConfig)
    language_policy: LanguageConfig = Field(default_factory=LanguageConfig)


@lru_cache(maxsize=1)
def get_app_config() -> ShramiiAppConfig:
    """Return the cached singleton `ShramiiAppConfig`."""
    return ShramiiAppConfig()

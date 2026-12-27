"""Pydantic v2 schemas for the Shramii Voice AI Detail Agent."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from database.connection import now_ist
from database.enums import PreferredLanguage, SpeakerRole, UrgencyLevel

_PLACEHOLDER_STRINGS: frozenset[str] = frozenset(
    {
        "",
        "none",
        "null",
        "n/a",
        "na",
        "unknown",
        "not provided",
        "not specified",
        "not mentioned",
        "unspecified",
    }
)


def _clean_optional_text(value: str | None) -> str | None:
    """Strip whitespace and coerce placeholder/empty strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned.lower() in _PLACEHOLDER_STRINGS:
        return None
    return cleaned


class DetailInputSource(StrEnum):
    """Origin of a customer message fed into the Detail Agent."""

    TYPED_TEXT = "typed_text"
    SPEECH_TRANSCRIPT = "speech_transcript"


class DetailNextAction(StrEnum):
    """Downstream workflow routing action produced by the Detail Agent."""

    ASK_FOR_MISSING_DETAILS = "ask_for_missing_details"
    ASK_FOR_CLARIFICATION = "ask_for_clarification"
    HANDOFF_TO_DECISION_AGENT = "handoff_to_decision_agent"
    ESCALATE_URGENT_SAFETY = "escalate_urgent_safety"


class DetailExtraction(BaseModel):
    """Structured repair visit details extracted from customer conversation.

    All customer-supplied fields default to `None` so missing information is
    never represented by fabricated placeholder values.
    """

    model_config = ConfigDict(use_enum_values=False)

    appliance_problem: str | None = Field(
        default=None,
        description="Customer's description of the appliance malfunction or issue.",
    )
    service_address: str | None = Field(
        default=None,
        description="Full or partial service address when explicitly supplied by the customer.",
    )
    address_landmark: str | None = Field(
        default=None,
        description="Nearby landmark or location reference provided by the customer.",
    )
    preferred_time_text: str | None = Field(
        default=None,
        description="Customer's preferred date/time wording preserved verbatim.",
    )
    preferred_time_is_clear: bool = Field(
        default=False,
        description="True when preferred_time_text is specific enough without clarification.",
    )
    language: str = Field(
        default=PreferredLanguage.ENGLISH.value,
        description="Normalized language code of the customer's response (en, hi, hinglish).",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Extraction confidence score between 0.0 and 1.0.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Required detail fields still missing from the conversation.",
    )
    requires_clarification: bool = Field(
        default=False,
        description="True when extracted information (such as preferred time) is ambiguous.",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Focused follow-up question when clarification is required.",
    )
    urgency_level: UrgencyLevel = Field(
        default=UrgencyLevel.LOW,
        description="Urgency classification based on issue severity and safety signals.",
    )
    safety_flags: list[str] = Field(
        default_factory=list,
        description="Detected safety hazard identifiers (e.g. burning_smell, smoke, sparks).",
    )

    @field_validator(
        "appliance_problem",
        "service_address",
        "address_landmark",
        "preferred_time_text",
        "clarification_question",
        mode="before",
    )
    @classmethod
    def _normalize_optional_strings(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _clean_optional_text(str(value))

    @field_validator("language", mode="before")
    @classmethod
    def _normalize_language_code(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            return PreferredLanguage.ENGLISH.value
        lowered = str(value).strip().lower()
        if lowered in {"hi", "hi-in", "hindi"}:
            return PreferredLanguage.HINDI.value
        if lowered in {"hinglish", "hi-en"}:
            return PreferredLanguage.HINGLISH.value
        return PreferredLanguage.ENGLISH.value

    @field_validator("safety_flags", mode="before")
    @classmethod
    def _normalize_safety_flags(cls, value: Any) -> list[str]:
        if not value:
            return []
        seen: list[str] = []
        for item in value:
            cleaned = str(item).strip().lower().replace(" ", "_")
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return seen


class DetailConversationTurn(BaseModel):
    """Single message turn stored in Detail Agent conversation history."""

    model_config = ConfigDict(use_enum_values=True)

    speaker: SpeakerRole
    message_content: str = Field(min_length=1)
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    input_source: DetailInputSource = Field(default=DetailInputSource.TYPED_TEXT)
    timestamp: datetime = Field(default_factory=now_ist)


class DetailConversationState(BaseModel):
    """Accumulated multi-turn state for Detail Agent collection (LangGraph-compatible)."""

    model_config = ConfigDict(use_enum_values=False)

    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    customer_id: int
    visit_id: int
    preferred_language: str = Field(default=PreferredLanguage.ENGLISH.value)
    extracted: DetailExtraction = Field(default_factory=DetailExtraction)
    history: list[DetailConversationTurn] = Field(default_factory=list)
    turn_count: int = Field(default=0, ge=0)
    clarification_attempts: int = Field(default=0, ge=0)
    is_complete: bool = False
    requires_human: bool = False
    extraction_document_id: str | None = None
    langsmith_trace_id: str | None = None
    updated_at: datetime = Field(default_factory=now_ist)


class DetailAgentInput(BaseModel):
    """Validated input contract accepted by the Detail Agent."""

    model_config = ConfigDict(use_enum_values=False)

    customer_id: int
    visit_id: int
    customer_message: str = Field(min_length=1)
    conversation_history: list[DetailConversationTurn] = Field(default_factory=list)
    existing_extraction: DetailExtraction | None = None
    input_source: DetailInputSource = Field(default=DetailInputSource.TYPED_TEXT)
    preferred_language: str = Field(default=PreferredLanguage.ENGLISH.value)
    clarification_attempts: int = Field(default=0, ge=0)
    langsmith_trace_id: str | None = None

    @field_validator("customer_message")
    @classmethod
    def _reject_blank_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_message must not be empty or whitespace.")
        return cleaned


class DetailAgentResult(BaseModel):
    """Structured output returned by the Detail Agent for a single conversation turn."""

    model_config = ConfigDict(use_enum_values=False)

    customer_response: str = Field(min_length=1)
    extraction: DetailExtraction
    is_complete: bool
    missing_fields: list[str] = Field(default_factory=list)
    requires_clarification: bool = False
    requires_human: bool = False
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.LOW)
    next_action: DetailNextAction
    metadata: dict[str, Any] = Field(default_factory=dict)


class DetailCollectionOutcome(BaseModel):
    """Service-level outcome combining DetailAgentResult with PG/Mongo persistence status."""

    model_config = ConfigDict(use_enum_values=False)

    state: DetailConversationState
    agent_result: DetailAgentResult | None = None
    customer_response: str = Field(min_length=1)
    is_complete: bool = False
    missing_fields: list[str] = Field(default_factory=list)
    requires_clarification: bool = False
    requires_human: bool = False
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.LOW)
    next_action: DetailNextAction
    postgres_updated_fields: list[str] = Field(default_factory=list)
    postgres_persisted: bool = True
    mongodb_persisted: bool = True
    extraction_document_id: str | None = None
    persistence_warning: str | None = None

"""Pydantic v2 schemas for the Shramii Voice AI Calling Agent."""

from __future__ import annotations

import uuid
from datetime import date, datetime, time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from database.connection import now_ist
from database.enums import (
    CallResponseType,
    CommunicationChannel,
    PreferredLanguage,
    SpeakerRole,
    UrgencyLevel,
    VisitStatus,
    normalize_language,
)
from database.mongodb import TranscriptMessage


class CallStage(StrEnum):
    """Conversation stages managed by the Calling Agent state machine."""

    GREETING = "greeting"
    AWAITING_MENU_CHOICE = "awaiting_menu_choice"
    DETAIL_COLLECTION = "detail_collection"
    AWAITING_RESCHEDULE_TIME = "awaiting_reschedule_time"
    RAG_QUESTION_ROUTED = "rag_question_routed"
    ESCALATED = "escalated"
    CANCELLED = "cancelled"
    DO_NOT_CALL = "do_not_call"
    NO_ANSWER = "no_answer"
    COMPLETED = "completed"


class CallNextAction(StrEnum):
    """Downstream workflow action emitted by the Calling Agent."""

    WAIT_FOR_CUSTOMER = "wait_for_customer"
    PROCEED_TO_DETAIL_COLLECTION = "proceed_to_detail_collection"
    TRIGGER_WAITING_LIST_ALLOCATION = "trigger_waiting_list_allocation"
    COLLECT_RESCHEDULE_PREFERENCE = "collect_reschedule_preference"
    ROUTE_TO_RAG_QA = "route_to_rag_qa"
    ESCALATE_URGENT_SAFETY = "escalate_urgent_safety"
    END_CALL_DO_NOT_CALL = "end_call_do_not_call"
    END_CALL_NO_ANSWER = "end_call_no_answer"
    END_CALL_CANCELLED = "end_call_cancelled"


class CustomerIntent(StrEnum):
    """Dynamic semantic intent categories understood by the Calling Agent."""

    CONFIRMATION = "confirmation"
    CANCELLATION = "cancellation"
    RESCHEDULING = "rescheduling"
    CHANGE_OF_MIND = "change_of_mind"
    DO_NOT_CALL = "do_not_call"
    QUESTION = "question"
    SAFETY_CONCERN = "safety_concern"
    AMBIGUOUS = "ambiguous"
    OTHER = "other"


class IntentPolarity(StrEnum):
    """Semantic polarity of a customer's utterance."""

    AFFIRMATIVE = "affirmative"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    UNCERTAIN = "uncertain"


class SlotPreferenceEntities(BaseModel):
    """Structured date/time slot preference extracted from natural language.

    Contains only customer-expressed constraints — never hardcoded slot IDs or
    fabricated technician availability.
    """

    model_config = ConfigDict(use_enum_values=False)

    relative_date: str | None = Field(
        default=None,
        description="Normalized relative date cue: 'today', 'tomorrow', 'day_after_tomorrow', etc.",
    )
    explicit_date_iso: str | None = Field(
        default=None,
        description="Explicit YYYY-MM-DD date if named by the customer, else None.",
    )
    time_of_day: str | None = Field(
        default=None,
        description="Normalized time-of-day window: 'morning', 'afternoon', 'evening', or None.",
    )
    exact_time_24h: str | None = Field(
        default=None,
        description="Requested clock time in 24-hour 'HH:MM' format if stated, else None.",
    )
    after_time_24h: str | None = Field(
        default=None,
        description=(
            "Lower-bound clock time in 24-hour 'HH:MM' format (e.g. 'after 3 PM' -> '15:00')."
        ),
    )
    before_time_24h: str | None = Field(
        default=None,
        description=(
            "Upper-bound clock time in 24-hour 'HH:MM' format (e.g. 'before noon' -> '12:00')."
        ),
    )
    raw_time_expression: str | None = Field(
        default=None,
        description="Customer's original date/time wording preserved verbatim.",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True when the date/time wording is hedged or too vague to match a slot.",
    )

    def has_any_constraint(self) -> bool:
        """Return True if at least one concrete date or time preference was captured."""
        return bool(
            self.relative_date
            or self.explicit_date_iso
            or self.time_of_day
            or self.exact_time_24h
            or self.after_time_24h
            or self.before_time_24h
        )


class SafetyAssessment(BaseModel):
    """Context-aware appliance safety hazard evaluation."""

    model_config = ConfigDict(use_enum_values=False)

    is_safety_hazard: bool = False
    hazard_types: list[str] = Field(default_factory=list)
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.LOW)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str | None = None

    @field_validator("hazard_types", mode="before")
    @classmethod
    def _normalize_hazard_types(cls, value: Any) -> list[str]:
        if not value:
            return []
        seen: list[str] = []
        for item in value:
            cleaned = str(item).strip().lower().replace(" ", "_")
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return seen


class CustomerIntentClassification(BaseModel):
    """Validated structured intent classification for natural-language customer turns."""

    model_config = ConfigDict(use_enum_values=False)

    intent: CustomerIntent
    polarity: IntentPolarity = Field(default=IntentPolarity.NEUTRAL)
    has_negation: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    slot_preference: SlotPreferenceEntities | None = None
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    safety: SafetyAssessment = Field(default_factory=SafetyAssessment)
    reason: str = Field(min_length=1)
    requires_clarification: bool = False
    clarification_question: str | None = None
    requires_urgent_human: bool = False
    classifier_source: str = Field(default="groq_llm")

    @field_validator("language", mode="before")
    @classmethod
    def _norm_lang(cls, value: Any) -> str:
        return normalize_language(str(value) if value is not None else None)


class CallMessage(BaseModel):
    """Single chronological turn in a simulated customer call transcript."""

    model_config = ConfigDict(use_enum_values=True)

    speaker: SpeakerRole
    message_content: str = Field(min_length=1)
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    timestamp: datetime = Field(default_factory=now_ist)

    def to_transcript_message(self) -> TranscriptMessage:
        """Convert to the MongoDB `TranscriptMessage` document sub-model."""
        return TranscriptMessage(
            speaker=SpeakerRole(self.speaker),
            message_content=self.message_content,
            language=self.language,
            timestamp=self.timestamp,
        )


class CallSession(BaseModel):
    """Stateful session snapshot for an ongoing or finished simulated call."""

    model_config = ConfigDict(use_enum_values=False)

    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    customer_id: int
    customer_name: str
    visit_id: int
    slot_id: int | None = None
    appliance_type: str
    appointment_date: date | None = None
    start_time: time | None = None
    end_time: time | None = None
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    channel: CommunicationChannel = Field(default=CommunicationChannel.STREAMLIT_SIMULATOR)
    stage: CallStage = Field(default=CallStage.AWAITING_MENU_CHOICE)
    visit_status: VisitStatus = Field(default=VisitStatus.PENDING_CONFIRMATION)
    invalid_attempts: int = Field(default=0, ge=0)
    transcript_document_id: str | None = None
    langsmith_trace_id: str | None = None
    messages: list[CallMessage] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=now_ist)
    updated_at: datetime = Field(default_factory=now_ist)


class CallingAgentInput(BaseModel):
    """Validated input contract accepted by the Calling Agent."""

    model_config = ConfigDict(use_enum_values=False)

    customer_id: int
    visit_id: int
    current_stage: CallStage = Field(default=CallStage.AWAITING_MENU_CHOICE)
    current_visit_status: VisitStatus = Field(default=VisitStatus.PENDING_CONFIRMATION)
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    channel: CommunicationChannel = Field(default=CommunicationChannel.STREAMLIT_SIMULATOR)
    raw_input: str | None = None
    pressed_key: str | None = None
    no_answer: bool = False
    invalid_attempts: int = Field(default=0, ge=0)
    appliance_type: str | None = None
    customer_name: str | None = None
    conversation_context: list[str] = Field(default_factory=list)
    precomputed_classification: CustomerIntentClassification | None = None
    langsmith_trace_id: str | None = None


class CallingAgentResult(BaseModel):
    """Structured decision and reply produced by the Calling Agent."""

    model_config = ConfigDict(use_enum_values=False)

    response_type: CallResponseType
    reply_message: str = Field(min_length=1)
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    pressed_key: str | None = None
    raw_input: str | None = None
    previous_stage: CallStage
    next_stage: CallStage
    next_action: CallNextAction
    target_visit_status: VisitStatus | None = None
    should_release_slot: bool = False
    should_mark_do_not_call: bool = False
    requires_rag: bool = False
    requires_reconsideration: bool = False
    requires_human: bool = False
    requires_clarification: bool = False
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.LOW)
    safety_flags: list[str] = Field(default_factory=list)
    slot_preference: SlotPreferenceEntities | None = None
    intent_classification: CustomerIntentClassification | None = None
    reason: str = Field(min_length=1)


class CallOutcome(BaseModel):
    """End-to-end outcome returned by CallService after persistence."""

    model_config = ConfigDict(use_enum_values=False)

    session: CallSession
    agent_result: CallingAgentResult | None = None
    call_response_id: int | None = None
    visit_status: VisitStatus
    slot_id: int | None = None
    released_slot_id: int | None = None
    do_not_call: bool = False
    postgres_persisted: bool = True
    mongodb_persisted: bool = True
    transcript_document_id: str | None = None
    persistence_warning: str | None = None
    reply_message: str = Field(min_length=1)
    next_stage: CallStage
    next_action: CallNextAction

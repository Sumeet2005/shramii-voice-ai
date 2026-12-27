"""Domain enumerations for the Shramii Voice AI database layer."""

from __future__ import annotations

from enum import StrEnum


class PreferredLanguage(StrEnum):
    """Supported customer communication languages."""

    ENGLISH = "en"
    HINDI = "hi"
    HINGLISH = "hinglish"
    MARATHI = "mr"
    TAMIL = "ta"
    TELUGU = "te"
    KANNADA = "kn"
    BENGALI = "bn"
    GUJARATI = "gu"


def normalize_language(language: str | None) -> str:
    """Normalize language tags to supported prompt keys ('en', 'hi', or 'hinglish')."""
    if not language or not language.strip():
        return PreferredLanguage.ENGLISH.value
    lowered = language.strip().lower()
    if lowered in {"hi", "hi-in", "hindi"}:
        return PreferredLanguage.HINDI.value
    if lowered in {"hinglish", "hi-en"}:
        return PreferredLanguage.HINGLISH.value
    return PreferredLanguage.ENGLISH.value


class VisitStatus(StrEnum):
    """Lifecycle states for an appliance repair visit."""

    PENDING_CONFIRMATION = "pending_confirmation"
    CONFIRMED = "confirmed"
    RESCHEDULE_REQUESTED = "reschedule_requested"
    RESCHEDULED = "rescheduled"
    CANCELLED = "cancelled"
    WAITING_LIST = "waiting_list"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    NO_SHOW = "no_show"
    ESCALATED = "escalated"


class WaitingListPriority(StrEnum):
    """Priority tiers for customers waiting for an open technician slot."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class WaitingListStatus(StrEnum):
    """Lifecycle states for a waiting list request."""

    WAITING = "waiting"
    OFFERED = "offered"
    ASSIGNED = "assigned"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class CallResponseType(StrEnum):
    """Categorized customer response types captured during outreach."""

    CONFIRMATION = "confirmation"
    CANCELLATION = "cancellation"
    RESCHEDULING = "rescheduling"
    INVALID_KEY = "invalid_key"
    NO_ANSWER = "no_answer"
    DO_NOT_CALL = "do_not_call"
    CUSTOMER_QUESTION = "customer_question"
    OTHER = "other"


class CommunicationChannel(StrEnum):
    """Channels through which Shramii communicates with customers."""

    IVR_VOICE = "ivr_voice"
    VOICE_CALL = "voice_call"
    WHATSAPP = "whatsapp"
    SMS = "sms"
    WEB_CHAT = "web_chat"
    STREAMLIT_SIMULATOR = "streamlit_simulator"


class SpeakerRole(StrEnum):
    """Participant roles recorded in conversation transcripts."""

    CUSTOMER = "customer"
    AGENT = "agent"
    SYSTEM = "system"
    HUMAN_OPERATOR = "human_operator"


class UrgencyLevel(StrEnum):
    """Urgency classification for AI decisions and human escalations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

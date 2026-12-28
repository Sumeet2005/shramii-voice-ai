"""Dynamic multilingual intent, safety, DNC, and slot-preference classifier.

Primary path uses LangChain + ChatGroq with strict Pydantic JSON Schema output
(`GroqIntentClassifier`) so customer utterances in English, Hindi, and Hinglish
are understood contextually (including negation, unseen phrasings, safety
hazards at any stage, Do-Not-Call opt-outs, and natural-language slot requests).

When Groq is unavailable, raises an error, or returns invalid structured output
(or during offline tests without an injected classifier), `SafeFallbackIntentClassifier`
provides a safe, non-destructive fallback that always prioritizes safety escalation
without DIY instructions, respects explicit opt-outs, handles negation accurately,
and asks for clarification instead of guessing on uncertain inputs.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable
from pydantic import BaseModel, Field, field_validator

from agents.config import ShramiiAppConfig, get_app_config
from agents.llm_config import (
    GroqConfigurationError,
    GroqSettings,
    build_structured_groq_runnable,
    is_groq_configured,
)
from agents.schemas.calling import (
    CallStage,
    CustomerIntent,
    CustomerIntentClassification,
    IntentPolarity,
    SafetyAssessment,
    SlotPreferenceEntities,
)
from database.enums import PreferredLanguage, UrgencyLevel, VisitStatus, normalize_language

logger = logging.getLogger(__name__)


class IntentClassificationError(RuntimeError):
    """Raised when an LLM intent classifier cannot produce valid structured output."""


# ---------------------------------------------------------------------------
# Strict JSON-Schema Pydantic Models for ChatGroq (`strict=True` compatible)
# ---------------------------------------------------------------------------


class RawSlotPreferenceOutput(BaseModel):
    """Strict JSON-Schema slot preference sub-model bound to ChatGroq."""

    relative_date: str | None = Field(
        default=None,
        description=(
            "Relative day mentioned by customer: 'today', 'tomorrow', 'day_after_tomorrow', "
            "or null if none."
        ),
    )
    explicit_date_iso: str | None = Field(
        default=None,
        description="Explicit YYYY-MM-DD date if the customer named one, else null.",
    )
    time_of_day: str | None = Field(
        default=None,
        description="Time-of-day bucket: 'morning', 'afternoon', 'evening', or null.",
    )
    exact_time_24h: str | None = Field(
        default=None,
        description="Specific requested time in 24-hour 'HH:MM' format (e.g. '11:00'), or null.",
    )
    after_time_24h: str | None = Field(
        default=None,
        description="Lower-bound time in 'HH:MM' format (e.g. 'after 3 PM' -> '15:00'), or null.",
    )
    before_time_24h: str | None = Field(
        default=None,
        description="Upper-bound time in 'HH:MM' format (e.g. 'before 12 PM' -> '12:00'), or null.",
    )
    raw_time_expression: str | None = Field(
        default=None,
        description="Verbatim date/time phrase spoken by the customer, or null.",
    )
    is_ambiguous: bool = Field(
        default=False,
        description="True if the requested time is vague/hedged (e.g. 'sometime after lunch').",
    )


class RawIntentLLMOutput(BaseModel):
    """Strict JSON-Schema output bound to `ChatGroq.with_structured_output`."""

    intent: CustomerIntent = Field(
        description=(
            "Primary semantic intent: confirmation, cancellation, rescheduling, "
            "change_of_mind, do_not_call, question, safety_concern, ambiguous, or other."
        )
    )
    polarity: IntentPolarity = Field(
        default=IntentPolarity.NEUTRAL,
        description="Semantic polarity: affirmative, negative, neutral, or uncertain.",
    )
    has_negation: bool = Field(
        default=False,
        description=(
            "True if the customer's core statement contains negation (e.g. 'not home', "
            "'won't be available', 'do not call', 'nahi rahunga', 'न करें')."
        ),
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Classification confidence from 0.0 to 1.0.",
    )
    language: str = Field(
        default=PreferredLanguage.ENGLISH.value,
        description="Detected language of the customer message: 'en', 'hi', or 'hinglish'.",
    )
    is_safety_hazard: bool = Field(
        default=False,
        description=(
            "True whenever the message indicates ANY appliance safety hazard: burning smell, "
            "smoke, sparks, electric shock, melting wires, gas smell, fire risk, or abnormal "
            "overheating — regardless of call stage or phrasing."
        ),
    )
    safety_hazard_types: list[str] = Field(
        default_factory=list,
        description=(
            "Normalized hazard tags when is_safety_hazard=true: burning_smell, smoke, sparks, "
            "electric_shock, abnormal_overheating, gas_leak, electrical_hazard."
        ),
    )
    safety_urgency: UrgencyLevel = Field(
        default=UrgencyLevel.LOW,
        description=(
            "Safety urgency: critical (fire/smoke/sparks/shock/burning), high, medium, low."
        ),
    )
    safety_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in safety hazard assessment from 0.0 to 1.0.",
    )
    dnc_explicit: bool = Field(
        default=False,
        description=(
            "True only if the customer explicitly requests to stop receiving calls or "
            "automated outreach; false if the opt-out wording is hedged or uncertain."
        ),
    )
    appliance_mentioned: str | None = Field(
        default=None,
        description="Appliance explicitly mentioned by the customer, or null.",
    )
    question_topic: str | None = Field(
        default=None,
        description=(
            "Short topic label if the customer asked a service/pricing question, else null."
        ),
    )
    slot_preference: RawSlotPreferenceOutput | None = Field(
        default=None,
        description=(
            "Structured date/time preference if the customer requested or mentioned a slot."
        ),
    )
    reason: str = Field(
        min_length=1,
        description="Concise one-line explanation for the intent classification.",
    )
    requires_clarification: bool = Field(
        default=False,
        description="True when intent, opt-out, or timing is uncertain and needs clarification.",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Polite, concise clarification question in the customer's language, or null.",
    )
    requires_urgent_human: bool = Field(
        default=False,
        description="True when immediate human intervention is required (e.g., safety hazard).",
    )

    @field_validator("language", mode="before")
    @classmethod
    def _clean_lang(cls, value: Any) -> str:
        return normalize_language(str(value) if value is not None else None)


# ---------------------------------------------------------------------------
# General Multilingual Intent & Safety System Prompt
# ---------------------------------------------------------------------------

INTENT_CLASSIFICATION_SYSTEM_PROMPT = """\
You are a precise, multilingual intent and safety classifier for Shramii Voice AI, \
an Indian home-appliance repair confirmation and scheduling system.

Understand English, Hindi (Devanagari), and Hinglish (Hindi in Latin script) natively, \
including colloquial, indirect, polite, frustrated, or unseen phrasings.

Follow these strict classification principles:
1. SAFETY FIRST (ANY CALL STAGE):
   - Always evaluate appliance safety hazards regardless of the current call stage.
   - Detect burning smell, smoke, sparks, electric shock, crackling/short circuit, \
melting plastic/wires, gas odor, or abnormal overheating in any language or phrasing.
   - If a safety hazard is present, set `intent="safety_concern"`, `is_safety_hazard=true`, \
`requires_urgent_human=true`, populate `safety_hazard_types`, and set `safety_urgency` to \
`critical` (burning smell, smoke, sparks, electric shock, fire/gas risk) or `high` \
(abnormal overheating). Never provide DIY electrical or repair advice.
2. NEGATION & POLARITY PRECISION:
   - Carefully inspect negation words in English ("not", "won't", "don't", "can't", "no longer"), \
Hindi ("नहीं", "न", "मत"), and Hinglish ("nahi", "mat", "na").
   - Positive availability (e.g., "I will be home tomorrow", "Yes, I'm available", \
"कल मैं घर पर रहूँगा", "Haan kal ghar par rahunga") MUST be classified as `confirmation` \
with `polarity="affirmative"` and `has_negation=false`.
   - Negated availability (e.g., "I will not be home tomorrow", "I won't be around", \
"कल घर पर नहीं रहूँगा") MUST NOT be classified as confirmation; classify as `change_of_mind` \
(if visit is already confirmed / in detail collection) or `rescheduling` (if pending) with \
`polarity="negative"` and `has_negation=true`.
   - Expressions of reconsidering (e.g., "Actually, I changed my mind", "Hold on, let's move it") \
classify as `change_of_mind` when already confirmed, or `rescheduling`/`ambiguous` otherwise.
3. DO NOT CALL (OPT-OUT):
   - Detect any explicit request to stop calls/contact/outreach in any language or wording \
(e.g., "Please stop contacting me", "Don't call my number again", "मुझे दोबारा कॉल न करें", \
"Aage se call mat karna", "Remove me from your call list").
   - Set `intent="do_not_call"`, `has_negation=true`, `polarity="negative"`, `dnc_explicit=true`.
   - If an opt-out request is hesitant or ambiguous (e.g., "Maybe don't call during work hours?"), \
set `dnc_explicit=false`, lower `confidence` (< 0.65), and set `requires_clarification=true` \
with a polite clarification question asking whether they want to stop all automated calls.
4. NATURAL-LANGUAGE SLOT REQUESTS & DETAIL COLLECTION CONTEXT:
   - When `current_stage` is `detail_collection`, the customer is normally answering questions \
about their appliance problem, address landmark, and preferred time (e.g., "Near City Mall, \
tomorrow at 10 AM"). Do NOT classify a normal detail-collection time answer as `rescheduling` \
or `change_of_mind` unless the customer explicitly says they changed their mind, won't be home, \
or want to move/reschedule/cancel the appointment; otherwise classify as `other`.
   - Outside `detail_collection` (or when explicitly asking to move/reschedule), when the customer \
asks for a specific date/time or time window (e.g., "Can you come tomorrow at 11 AM?", "I prefer \
tomorrow afternoon", "Do you have any slot after 3 PM?", "कल 3 बजे के बाद"), classify as \
`rescheduling` and populate `slot_preference` accurately using 24-hour `HH:MM` strings without \
inventing slot IDs or claiming availability.
   - Questions specifically asking about available appointment times ("Can you come tomorrow \
at 11 AM?", "Do you have any slot after 3 PM?") are `rescheduling` slot requests, NOT `question`.
5. SERVICE / PRICING / POLICY QUESTIONS:
   - Questions about repair costs, spare parts, visiting fees, warranty, or policies \
classify as `question` so the grounded RAG service handles them.
6. UNCERTAINTY & CLARIFICATION:
   - Never guess a confirmation, cancellation, or opt-out when the customer's meaning is unclear.
   - When unsure, set `intent="ambiguous"`, low `confidence`, `requires_clarification=true`, \
and provide a concise `clarification_question` in the customer's language.
7. NEVER modify database records, assign slot IDs, or quote prices. Return ONLY structured data.
"""


# ---------------------------------------------------------------------------
# Classifier Protocol & Groq Implementation
# ---------------------------------------------------------------------------


class IntentClassifier(Protocol):
    """Protocol for pluggable LLM or safe-fallback intent classifiers."""

    @property
    def classifier_name(self) -> str:
        """Identifier recorded in classification telemetry."""
        ...

    def classify(
        self,
        message: str,
        *,
        current_stage: CallStage,
        current_visit_status: VisitStatus,
        preferred_language: str,
        appliance_type: str | None = None,
        conversation_context: list[str] | None = None,
    ) -> CustomerIntentClassification:
        """Classify a natural-language customer message into a validated schema."""
        ...


class GroqIntentClassifier:
    """LangChain + ChatGroq structured intent, safety, DNC, and slot classifier."""

    def __init__(
        self,
        *,
        settings: GroqSettings | None = None,
        config: ShramiiAppConfig | None = None,
        temperature: float | None = None,
        runnable: Any | None = None,
    ) -> None:
        self._config = config or get_app_config()
        self._settings = settings or GroqSettings()
        self._temperature = (
            self._config.llm_temperature if temperature is None else float(temperature)
        )
        self._model_name = self._settings.resolve_model()
        self._runnable = runnable

    @property
    def classifier_name(self) -> str:
        return f"groq:{self._model_name}"

    def _get_runnable(self) -> Any:
        if self._runnable is None:
            self._runnable = build_structured_groq_runnable(
                RawIntentLLMOutput,
                settings=self._settings,
                temperature=self._temperature,
            )
        return self._runnable

    @traceable(name="calling_classify_intent", run_type="llm")
    def classify(
        self,
        message: str,
        *,
        current_stage: CallStage,
        current_visit_status: VisitStatus,
        preferred_language: str,
        appliance_type: str | None = None,
        conversation_context: list[str] | None = None,
    ) -> CustomerIntentClassification:
        """Invoke ChatGroq structured output and map into `CustomerIntentClassification`."""
        runnable = self._get_runnable()
        context_block = (
            "\n".join(conversation_context[-6:]) if conversation_context else "(none)"
        )
        user_prompt = (
            f"Current call stage: {current_stage.value}\n"
            f"Current visit status: {current_visit_status.value}\n"
            f"Customer preferred language: {preferred_language}\n"
            f"Scheduled appliance: {appliance_type or 'unknown'}\n"
            f"Recent conversation context:\n{context_block}\n\n"
            f"Latest customer message:\n{message}"
        )

        try:
            raw_result = runnable.invoke(
                [
                    SystemMessage(content=INTENT_CLASSIFICATION_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
        except GroqConfigurationError:
            raise
        except Exception as exc:
            logger.warning("Groq intent classification failed: %s", type(exc).__name__)
            raise IntentClassificationError(
                f"Groq intent classification failed ({type(exc).__name__})."
            ) from exc

        try:
            if isinstance(raw_result, RawIntentLLMOutput):
                parsed = raw_result
            elif isinstance(raw_result, dict):
                parsed = RawIntentLLMOutput.model_validate(raw_result)
            else:
                raise IntentClassificationError(
                    "Groq returned an unexpected intent classification output type."
                )
        except IntentClassificationError:
            raise
        except Exception as exc:
            logger.warning("Groq intent output validation failed: %s", type(exc).__name__)
            raise IntentClassificationError(
                f"Groq intent output validation failed ({type(exc).__name__})."
            ) from exc

        slot_pref: SlotPreferenceEntities | None = None
        if parsed.slot_preference is not None:
            candidate = SlotPreferenceEntities.model_validate(
                parsed.slot_preference.model_dump()
            )
            if candidate.has_any_constraint() or candidate.raw_time_expression:
                slot_pref = candidate

        entities: dict[str, Any] = {}
        if parsed.appliance_mentioned:
            entities["appliance_mentioned"] = parsed.appliance_mentioned
        if parsed.question_topic:
            entities["question_topic"] = parsed.question_topic
        if parsed.dnc_explicit:
            entities["dnc_explicit"] = True
        if slot_pref is not None and slot_pref.raw_time_expression:
            entities["preferred_time_text"] = slot_pref.raw_time_expression

        safety = SafetyAssessment(
            is_safety_hazard=parsed.is_safety_hazard
            or parsed.intent == CustomerIntent.SAFETY_CONCERN
            or bool(parsed.safety_hazard_types),
            hazard_types=list(parsed.safety_hazard_types),
            urgency_level=parsed.safety_urgency,
            confidence=(
                parsed.safety_confidence
                if parsed.safety_confidence > 0.0
                else (parsed.confidence if parsed.is_safety_hazard else 0.0)
            ),
            reason=parsed.reason if parsed.is_safety_hazard else None,
        )

        return CustomerIntentClassification(
            intent=parsed.intent,
            polarity=parsed.polarity,
            has_negation=parsed.has_negation,
            confidence=parsed.confidence,
            language=parsed.language,
            slot_preference=slot_pref,
            extracted_entities=entities,
            safety=safety,
            reason=parsed.reason,
            requires_clarification=parsed.requires_clarification,
            clarification_question=parsed.clarification_question,
            requires_urgent_human=parsed.requires_urgent_human or safety.is_safety_hazard,
            classifier_source=self.classifier_name,
        )


# ---------------------------------------------------------------------------
# Structural Language / Time / Safety Helpers (Shared Fallback Utilities)
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_MARKERS = frozenset(
    {
        "kal",
        "aaj",
        "subah",
        "dopahar",
        "shaam",
        "baje",
        "ghar",
        "nahi",
        "mat",
        "kripya",
        "haan",
        "theek",
        "kitna",
        "kharcha",
        "karna",
        "karo",
        "kijiye",
        "dobara",
        "dhua",
        "dhuan",
        "jalne",
        "garam",
        "chingari",
        "radd",
        "shayad",
        "kabhi",
    }
)

_SAFETY_HAZARD_PATTERNS: dict[str, tuple[UrgencyLevel, tuple[re.Pattern[str], ...]]] = {
    "burning_smell": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\bburn(?:ing|t)\s+(?:smell|odor|odour|plastic|wire|wires)\b", re.I),
            re.compile(r"\bsmell(?:s|ing)?\s+(?:of\s+|like\s+)?burn(?:ing|t)\b", re.I),
            re.compile(r"\bmelting\s+(?:plastic|wire|wires|plug|cord)\b", re.I),
            re.compile(r"\bjalne\s+ki\s+(?:boo|badboo|gandh|smell)\b", re.I),
            re.compile(r"जलने\s+की\s+(?:बदबू|गंध|बू)|जल\s+रहा|पिघल"),
        ),
    ),
    "smoke": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\bsmok(?:e|ing)\b", re.I),
            re.compile(r"\bfumes\b", re.I),
            re.compile(r"\bdhua[an]?\b", re.I),
            re.compile(r"धुआ[ँं]|धुएँ"),
        ),
    ),
    "sparks": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\bspark(?:s|ing)?\b", re.I),
            re.compile(r"\bshort\s*circuit\b", re.I),
            re.compile(r"\bchingari\b", re.I),
            re.compile(r"चिंगारी|शॉर्ट\s*सर्किट"),
        ),
    ),
    "electric_shock": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\belectric(?:al)?\s+shock\b", re.I),
            re.compile(r"\b(?:giving|got|getting|felt)\s+(?:a\s+)?(?:mild\s+)?shock\b", re.I),
            re.compile(r"\bcurrent\s+(?:lag|aa\s+raha|shock)\b", re.I),
            re.compile(r"\bbijli\s+ka\s+jhatka\b", re.I),
            re.compile(r"करंट|बिजली\s+का\s+झटका"),
        ),
    ),
    "abnormal_overheating": (
        UrgencyLevel.HIGH,
        (
            re.compile(r"\boverheat(?:ing|ed)?\b", re.I),
            re.compile(r"\b(?:extremely|dangerously|abnormally|very)\s+hot\b", re.I),
            re.compile(r"\btoo\s+hot\s+to\s+touch\b", re.I),
            re.compile(r"\bbahut\s+(?:zyada\s+)?garam\b", re.I),
            re.compile(r"बहुत\s+(?:ज्यादा\s+)?गर्म|अत्यधिक\s+गर्म|ओवरहीट"),
        ),
    ),
}

_URGENCY_PRIORITY: dict[UrgencyLevel, int] = {
    UrgencyLevel.LOW: 0,
    UrgencyLevel.MEDIUM: 1,
    UrgencyLevel.HIGH: 2,
    UrgencyLevel.CRITICAL: 3,
}


def detect_message_language(text: str, fallback: str = PreferredLanguage.ENGLISH.value) -> str:
    """Detect whether a customer utterance is Hindi (Devanagari), Hinglish, or English."""
    if _DEVANAGARI_RE.search(text):
        return PreferredLanguage.HINDI.value
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    if len(tokens & _HINGLISH_MARKERS) >= 2:
        return PreferredLanguage.HINGLISH.value
    return normalize_language(fallback)


def assess_safety_fallback(
    text: str,
    *,
    config: ShramiiAppConfig | None = None,
) -> SafetyAssessment:
    """Deterministic safety net detecting urgent appliance hazards in EN/HI/Hinglish."""
    policy = (config or get_app_config()).safety_policy
    flags: list[str] = []
    highest = UrgencyLevel.LOW

    for flag_name, (severity, patterns) in _SAFETY_HAZARD_PATTERNS.items():
        if any(p.search(text) for p in patterns):
            flags.append(flag_name)
            if _URGENCY_PRIORITY[severity] > _URGENCY_PRIORITY[highest]:
                highest = severity

    if any(f in policy.critical_hazard_types for f in flags):
        highest = UrgencyLevel.CRITICAL
    elif any(f in policy.high_hazard_types for f in flags) and highest == UrgencyLevel.LOW:
        highest = UrgencyLevel.HIGH

    if not flags:
        return SafetyAssessment()

    return SafetyAssessment(
        is_safety_hazard=True,
        hazard_types=flags,
        urgency_level=highest,
        confidence=0.95,
        reason=f"Safety hazard signal(s) detected: {', '.join(flags)}.",
    )


def assess_safety_with_classifier(
    message: str,
    *,
    classifier: IntentClassifier | None = None,
    config: ShramiiAppConfig | None = None,
    current_stage: CallStage = CallStage.RAG_QUESTION_ROUTED,
    current_visit_status: VisitStatus = VisitStatus.PENDING_CONFIRMATION,
    preferred_language: str = PreferredLanguage.ENGLISH.value,
    appliance_type: str | None = None,
    conversation_context: list[str] | None = None,
) -> SafetyAssessment:
    """Evaluate safety hazards using structured classifier first + deterministic fallback.

    Designed to be shared cleanly by both `CallingAgent` and `RAGService` so both
    `CUSTOMER_MESSAGE` and direct `CUSTOMER_QUESTION` entry points detect recognized
    and unfamiliar hazard phrasings consistently, while degrading safely on model errors.
    """
    cfg = config or get_app_config()
    policy = cfg.safety_policy
    fallback_safety = assess_safety_fallback(message, config=cfg)

    active_classifier = classifier
    if active_classifier is None:
        in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
        if (not in_pytest) and is_groq_configured():
            active_classifier = GroqIntentClassifier(config=cfg)

    if active_classifier is None:
        return fallback_safety

    try:
        classification = CustomerIntentClassification.model_validate(
            active_classifier.classify(
                message,
                current_stage=current_stage,
                current_visit_status=current_visit_status,
                preferred_language=preferred_language,
                appliance_type=appliance_type,
                conversation_context=conversation_context,
            )
        )
    except Exception as exc:
        logger.warning(
            "Safety classifier '%s' failed (%s); falling back to deterministic safety net.",
            getattr(active_classifier, "classifier_name", type(active_classifier).__name__),
            type(exc).__name__,
        )
        return fallback_safety

    llm_safety = classification.safety
    merged_flags: list[str] = []
    for flag in (*llm_safety.hazard_types, *fallback_safety.hazard_types):
        if flag and flag not in merged_flags:
            merged_flags.append(flag)

    is_hazard = bool(
        fallback_safety.is_safety_hazard
        or (
            (
                llm_safety.is_safety_hazard
                or classification.intent == CustomerIntent.SAFETY_CONCERN
                or classification.requires_urgent_human
            )
            and max(llm_safety.confidence, classification.confidence)
            >= cfg.safety_min_confidence
        )
    )
    if not is_hazard:
        return SafetyAssessment()

    urgency = llm_safety.urgency_level
    if _URGENCY_PRIORITY[fallback_safety.urgency_level] > _URGENCY_PRIORITY[urgency]:
        urgency = fallback_safety.urgency_level
    if any(f in policy.critical_hazard_types for f in merged_flags):
        urgency = UrgencyLevel.CRITICAL
    elif urgency == UrgencyLevel.LOW:
        urgency = UrgencyLevel.HIGH

    if not merged_flags:
        merged_flags = ["urgent_safety"]

    return SafetyAssessment(
        is_safety_hazard=True,
        hazard_types=merged_flags,
        urgency_level=urgency,
        confidence=max(
            llm_safety.confidence,
            fallback_safety.confidence,
            classification.confidence,
        ),
        reason=llm_safety.reason or fallback_safety.reason or classification.reason,
    )


def _to_24h_str(hour: int, minute: int, meridiem: str | None) -> str | None:
    """Normalize a 12h or 24h time token into 'HH:MM', returning None if out of bounds."""
    if minute < 0 or minute > 59:
        return None
    if meridiem:
        m = meridiem.lower().replace(".", "")
        if hour < 1 or hour > 12:
            return None
        if m == "am":
            h24 = 0 if hour == 12 else hour
        else:
            h24 = 12 if hour == 12 else hour + 12
    else:
        if hour < 0 or hour > 23:
            return None
        h24 = hour
    return f"{h24:02d}:{minute:02d}"


def extract_slot_preference_from_text(text: str) -> SlotPreferenceEntities | None:
    """Extract structured date/time constraints from EN/HI/Hinglish natural language."""
    cleaned = text.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()

    # Relative or explicit date
    relative_date: str | None = None
    explicit_date_iso: str | None = None

    iso_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", cleaned)
    if iso_match:
        explicit_date_iso = iso_match.group(1)
        relative_date = "specific_date"
    elif re.search(r"\bday\s+after\s+tomorrow\b|\bparso\b|परसों", lowered):
        relative_date = "day_after_tomorrow"
    elif re.search(r"\btomorrow\b|\bkal\b|कल", lowered):
        relative_date = "tomorrow"
    elif re.search(r"\btoday\b|\baaj\b|आज", lowered):
        relative_date = "today"

    # Time of day buckets (EN / HI / Hinglish)
    time_of_day: str | None = None
    if re.search(r"\bmorning\b|\bsubah\b|सुबह", lowered):
        time_of_day = "morning"
    elif re.search(r"\bafternoon\b|\bdopahar\b|दोपहर", lowered):
        time_of_day = "afternoon"
    elif re.search(r"\bevening\b|\bshaam\b|शाम", lowered):
        time_of_day = "evening"

    # After / Before / Exact clock times
    after_time_24h: str | None = None
    before_time_24h: str | None = None
    exact_time_24h: str | None = None

    after_en = re.search(r"\bafter\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lowered)
    after_hi = re.search(
        r"(\d{1,2})(?::(\d{2}))?\s*(?:baje|बजे)\s*(?:ke\s+baad|के\s+बाद)",
        lowered,
    )
    if after_en:
        after_time_24h = _to_24h_str(
            int(after_en.group(1)), int(after_en.group(2) or 0), after_en.group(3)
        )
    elif after_hi:
        raw_h = int(after_hi.group(1))
        inferred_meridiem = (
            "pm" if (time_of_day in {"afternoon", "evening"} or raw_h <= 7) else "am"
        )
        after_time_24h = _to_24h_str(raw_h, int(after_hi.group(2) or 0), inferred_meridiem)

    before_en = re.search(r"\bbefore\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lowered)
    before_hi = re.search(
        r"(\d{1,2})(?::(\d{2}))?\s*(?:baje|बजे)\s*(?:se\s+pehle|से\s+पहले)",
        lowered,
    )
    if before_en:
        before_time_24h = _to_24h_str(
            int(before_en.group(1)), int(before_en.group(2) or 0), before_en.group(3)
        )
    elif before_hi:
        raw_h = int(before_hi.group(1))
        inferred_meridiem = (
            "pm" if (time_of_day in {"afternoon", "evening"} or raw_h <= 7) else "am"
        )
        before_time_24h = _to_24h_str(raw_h, int(before_hi.group(2) or 0), inferred_meridiem)

    if after_time_24h is None and before_time_24h is None:
        exact_en = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lowered)
        exact_hi = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(?:baje|बजे)", lowered)
        if exact_en:
            exact_time_24h = _to_24h_str(
                int(exact_en.group(1)), int(exact_en.group(2) or 0), exact_en.group(3)
            )
        elif exact_hi:
            raw_h = int(exact_hi.group(1))
            inferred_meridiem = (
                "pm" if (time_of_day in {"afternoon", "evening"} or raw_h <= 7) else "am"
            )
            exact_time_24h = _to_24h_str(
                raw_h, int(exact_hi.group(2) or 0), inferred_meridiem
            )

    # Ambiguity hedging detection
    is_ambiguous = bool(
        re.search(
            r"\b(?:maybe|sometime|whenever|after\s+lunch|not\s+sure|probably|perhaps|"
            r"shayad|kabhi\s+bhi)\b|शायद|लंच\s+के\s+बाद|कभी\s+भी",
            lowered,
        )
        and exact_time_24h is None
        and after_time_24h is None
        and before_time_24h is None
    )

    pref = SlotPreferenceEntities(
        relative_date=relative_date,
        explicit_date_iso=explicit_date_iso,
        time_of_day=time_of_day,
        exact_time_24h=exact_time_24h,
        after_time_24h=after_time_24h,
        before_time_24h=before_time_24h,
        raw_time_expression=cleaned if any(
            (
                relative_date,
                explicit_date_iso,
                time_of_day,
                exact_time_24h,
                after_time_24h,
                before_time_24h,
                is_ambiguous,
            )
        ) else None,
        is_ambiguous=is_ambiguous,
    )
    if pref.has_any_constraint() or pref.is_ambiguous:
        return pref
    return None


# ---------------------------------------------------------------------------
# Safe Structural Fallback Classifier (Offline / LLM Error Resilience)
# ---------------------------------------------------------------------------

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|don'?t|dont|won'?t|wont|can'?t|cant|cannot|stop|quit|cease|"
    r"nahi|nahin|mat|na)\b|नहीं|न\s+करें|मत",
    re.IGNORECASE,
)

_CONTACT_VERB_RE = re.compile(
    r"\b(?:call(?:ing|s)?|contact(?:ing|s)?|reach(?:ing)?\s+out|phone|dial|ring)\b|"
    r"कॉल|फोन|संपर्क",
    re.IGNORECASE,
)

_EXPLICIT_OPTOUT_RE = re.compile(
    r"\b(?:opt\s*out|unsubscribe|dnd|do\s+not\s+disturb|remove\s+(?:my\s+)?number|"
    r"delete\s+(?:my\s+)?number|take\s+me\s+off)\b",
    re.IGNORECASE,
)

_UNCERTAIN_HEDGE_RE = re.compile(
    r"\b(?:maybe|perhaps|might|not\s+sure|unsure|i\s+guess|probably|so\s+often|"
    r"during\s+work|too\s+early|shayad)\b|शायद",
    re.IGNORECASE,
)

_AVAILABILITY_RE = re.compile(
    r"\b(?:be\s+(?:at\s+)?home|at\s+home|available|around|make\s+it|free|ready)\b|"
    r"\bghar\s+(?:par|pe)\b|घर\s*पर",
    re.IGNORECASE,
)

_CHANGE_OF_MIND_RE = re.compile(
    r"\b(?:change(?:d)?\s+my\s+mind|reconsider|out\s+of\s+town|busy\s+tomorrow|"
    r"plans?\s+changed|won'?t\s+work|something\s+came\s+up)\b",
    re.IGNORECASE,
)

_PRICING_OR_POLICY_QUESTION_RE = re.compile(
    r"\b(?:how\s+much|cost|price|pricing|charges?|fee|fees|estimate|quote|warranty|"
    r"guarantee|spare\s+parts?|visiting\s+charge|policy|refund|kitna|kharcha|paisa|rate)\b|"
    r"कितना|खर्च|चार्ज|कीमत|वारंटी",
    re.IGNORECASE,
)

_SLOT_REQUEST_CUE_RE = re.compile(
    r"\b(?:slot|slots|reschedule|postpone|shift|move|prefer|another\s+(?:day|time|slot)|"
    r"different\s+(?:day|time|slot)|can\s+you\s+come|could\s+you\s+come|come\s+at|"
    r"available\s+(?:at|after|before|in\s+the))\b|"
    r"रीशेड्यूल|समय\s*बदल|स्लॉट",
    re.IGNORECASE,
)

_CANCEL_CUE_RE = re.compile(
    r"\b(?:cancel|cancellation|don'?t\s+need\s+(?:the\s+)?(?:visit|repair|service)|"
    r"no\s+longer\s+need|radd)\b|रद्द",
    re.IGNORECASE,
)

_CONFIRM_CUE_RE = re.compile(
    r"\b(?:confirm(?:ed|ing)?|works\s+for\s+me|see\s+you|go\s+ahead)\b|"
    r"^(?:yes|yeah|yep|ok|okay|sure|haan|ha|theek\s+hai)\b|पुष्टि|हाँ",
    re.IGNORECASE,
)


class SafeFallbackIntentClassifier:
    """Safe, negation-aware fallback classifier used when Groq is offline or fails."""

    def __init__(
        self,
        *,
        config: ShramiiAppConfig | None = None,
        conservative_on_model_error: bool = False,
    ) -> None:
        self._config = config or get_app_config()
        self._conservative_on_model_error = conservative_on_model_error

    @property
    def classifier_name(self) -> str:
        return (
            "safe_fallback:model_error"
            if self._conservative_on_model_error
            else "safe_fallback:offline"
        )

    def classify(
        self,
        message: str,
        *,
        current_stage: CallStage,
        current_visit_status: VisitStatus,
        preferred_language: str,
        appliance_type: str | None = None,
        conversation_context: list[str] | None = None,
    ) -> CustomerIntentClassification:
        """Classify conservatively with safety-first, negation-aware structural rules."""
        cleaned = message.strip()
        lang = detect_message_language(cleaned, fallback=preferred_language)
        has_negation = bool(_NEGATION_RE.search(cleaned))
        has_hedge = bool(_UNCERTAIN_HEDGE_RE.search(cleaned))

        # 1. Safety ALWAYS has absolute highest priority at every call stage.
        safety = assess_safety_fallback(cleaned, config=self._config)
        if safety.is_safety_hazard:
            return CustomerIntentClassification(
                intent=CustomerIntent.SAFETY_CONCERN,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=has_negation,
                confidence=safety.confidence,
                language=lang,
                extracted_entities={"safety_flags": list(safety.hazard_types)},
                safety=safety,
                reason=safety.reason or "Urgent appliance safety hazard detected.",
                requires_clarification=False,
                requires_urgent_human=True,
                classifier_source=self.classifier_name,
            )

        # 2. Do Not Call detection (explicit vs uncertain opt-out).
        is_contact_negation = has_negation and bool(_CONTACT_VERB_RE.search(cleaned))
        is_explicit_optout = bool(_EXPLICIT_OPTOUT_RE.search(cleaned))
        if is_contact_negation or is_explicit_optout:
            if has_hedge and not is_explicit_optout:
                return CustomerIntentClassification(
                    intent=CustomerIntent.DO_NOT_CALL,
                    polarity=IntentPolarity.UNCERTAIN,
                    has_negation=True,
                    confidence=0.52,
                    language=lang,
                    extracted_entities={"dnc_explicit": False},
                    reason=(
                        "Customer hinted at reducing or stopping calls, but phrasing is "
                        "uncertain; requesting explicit opt-out confirmation."
                    ),
                    requires_clarification=True,
                    clarification_question=self._dnc_clarification_prompt(lang),
                    requires_urgent_human=False,
                    classifier_source=self.classifier_name,
                )
            return CustomerIntentClassification(
                intent=CustomerIntent.DO_NOT_CALL,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=True,
                confidence=0.92,
                language=lang,
                extracted_entities={"dnc_explicit": True},
                reason="Customer explicitly opted out of future automated calls.",
                requires_clarification=False,
                requires_urgent_human=False,
                classifier_source=self.classifier_name,
            )

        # If triggered because the LLM failed/crashed, do not guess scheduling mutations:
        # ask for safe clarification instead of making assumptions.
        if self._conservative_on_model_error:
            return CustomerIntentClassification(
                intent=CustomerIntent.AMBIGUOUS,
                polarity=IntentPolarity.UNCERTAIN,
                has_negation=has_negation,
                confidence=0.30,
                language=lang,
                reason=(
                    "Primary intent model unavailable; requesting safe clarification "
                    "without altering the appointment."
                ),
                requires_clarification=True,
                clarification_question=self._general_clarification_prompt(lang),
                requires_urgent_human=False,
                classifier_source=self.classifier_name,
            )

        post_confirmation = (
            current_visit_status == VisitStatus.CONFIRMED
            or current_stage == CallStage.DETAIL_COLLECTION
        )
        slot_pref = extract_slot_preference_from_text(cleaned)
        has_time_constraint = bool(
            slot_pref
            and (
                slot_pref.time_of_day
                or slot_pref.exact_time_24h
                or slot_pref.after_time_24h
                or slot_pref.before_time_24h
            )
        )

        # 3. Cancellation (explicit cancel intent).
        if _CANCEL_CUE_RE.search(cleaned):
            return CustomerIntentClassification(
                intent=CustomerIntent.CANCELLATION,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=has_negation,
                confidence=0.88,
                language=lang,
                reason="Customer requested appointment cancellation.",
                classifier_source=self.classifier_name,
            )

        # 4. Pricing / policy / general service questions (excluding slot availability requests).
        in_detail_stage = current_stage == CallStage.DETAIL_COLLECTION
        explicit_slot_cue = bool(_SLOT_REQUEST_CUE_RE.search(cleaned))
        is_slot_request = (
            explicit_slot_cue
            if in_detail_stage
            else (
                explicit_slot_cue
                or (has_time_constraint and not _CONFIRM_CUE_RE.search(cleaned))
            )
        )
        if _PRICING_OR_POLICY_QUESTION_RE.search(cleaned) or (
            "?" in cleaned and not is_slot_request
        ):
            return CustomerIntentClassification(
                intent=CustomerIntent.QUESTION,
                polarity=IntentPolarity.NEUTRAL,
                has_negation=has_negation,
                confidence=0.86,
                language=lang,
                extracted_entities={"question_topic": "service_or_pricing"},
                reason="Customer asked a service, policy, or pricing question.",
                classifier_source=self.classifier_name,
            )

        # 5. Negated availability / change of mind (polarity-aware!).
        if _CHANGE_OF_MIND_RE.search(cleaned) or (
            _AVAILABILITY_RE.search(cleaned) and has_negation
        ):
            intent = (
                CustomerIntent.CHANGE_OF_MIND
                if post_confirmation
                else CustomerIntent.RESCHEDULING
            )
            return CustomerIntentClassification(
                intent=intent,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=True,
                confidence=0.86,
                language=lang,
                slot_preference=slot_pref,
                reason=(
                    "Customer indicated unavailability or changed mind after confirmation."
                    if post_confirmation
                    else "Customer indicated unavailability for the scheduled time."
                ),
                classifier_source=self.classifier_name,
            )

        # 6. Rescheduling / natural-language slot request.
        if is_slot_request or current_stage == CallStage.AWAITING_RESCHEDULE_TIME:
            if slot_pref and slot_pref.is_ambiguous:
                return CustomerIntentClassification(
                    intent=CustomerIntent.RESCHEDULING,
                    polarity=IntentPolarity.UNCERTAIN,
                    has_negation=has_negation,
                    confidence=0.72,
                    language=lang,
                    slot_preference=slot_pref,
                    extracted_entities={
                        "preferred_time_text": slot_pref.raw_time_expression or cleaned
                    },
                    reason="Customer requested rescheduling with an ambiguous time expression.",
                    requires_clarification=True,
                    clarification_question=self._time_clarification_prompt(lang),
                    classifier_source=self.classifier_name,
                )
            return CustomerIntentClassification(
                intent=CustomerIntent.RESCHEDULING,
                polarity=IntentPolarity.NEUTRAL,
                has_negation=has_negation,
                confidence=0.85,
                language=lang,
                slot_preference=slot_pref,
                extracted_entities=(
                    {"preferred_time_text": slot_pref.raw_time_expression}
                    if slot_pref and slot_pref.raw_time_expression
                    else {}
                ),
                reason="Customer requested rescheduling or a specific appointment slot.",
                classifier_source=self.classifier_name,
            )

        # 7. Affirmative confirmation (only when NOT negated and NOT hedged!).
        if (_CONFIRM_CUE_RE.search(cleaned) or _AVAILABILITY_RE.search(cleaned)) and (
            not has_negation
        ):
            if has_hedge:
                return CustomerIntentClassification(
                    intent=CustomerIntent.AMBIGUOUS,
                    polarity=IntentPolarity.UNCERTAIN,
                    has_negation=False,
                    confidence=0.45,
                    language=lang,
                    reason="Customer response is hedged; requesting confirmation clarity.",
                    requires_clarification=True,
                    clarification_question=self._general_clarification_prompt(lang),
                    classifier_source=self.classifier_name,
                )
            return CustomerIntentClassification(
                intent=CustomerIntent.CONFIRMATION,
                polarity=IntentPolarity.AFFIRMATIVE,
                has_negation=False,
                confidence=0.88,
                language=lang,
                reason="Customer affirmatively confirmed availability for the visit.",
                classifier_source=self.classifier_name,
            )

        # 8. Ambiguous / unrecognized fallback -> ask for clarification rather than guessing.
        return CustomerIntentClassification(
            intent=CustomerIntent.AMBIGUOUS,
            polarity=IntentPolarity.UNCERTAIN,
            has_negation=has_negation,
            confidence=0.35,
            language=lang,
            reason="Customer intent is unclear; asking for clarification instead of guessing.",
            requires_clarification=True,
            clarification_question=self._general_clarification_prompt(lang),
            classifier_source=self.classifier_name,
        )

    @staticmethod
    def _dnc_clarification_prompt(lang: str) -> str:
        if lang == PreferredLanguage.HINDI.value:
            return (
                "क्या आप चाहते हैं कि हम आपके नंबर को 'कॉल न करें' (Do Not Call) सूची में "
                "जोड़ें ताकि भविष्य में कोई स्वचालित कॉल न आए? कृपया 'हाँ, कॉल बंद करें' कहें "
                "या अपनी विज़िट के लिए 1 (पुष्टि), 2 (रद्द), या 3 (रीशेड्यूल) चुनें।"
            )
        if lang == PreferredLanguage.HINGLISH.value:
            return (
                "Kya aap chahte hain ki hum aapka number Do Not Call list mein daal dein taaki "
                "aage se automated calls na aayein? Kripya 'Haan, stop calling' batayein ya "
                "visit ke liye 1 (confirm), 2 (cancel), ya 3 (reschedule) chunein."
            )
        return (
            "Just to be certain, would you like us to add your number to our Do Not Call list "
            "and stop all future automated calls? Please confirm explicitly, or press 1 to "
            "confirm, 2 to cancel, or 3 to reschedule your visit."
        )

    @staticmethod
    def _time_clarification_prompt(lang: str) -> str:
        if lang == PreferredLanguage.HINDI.value:
            return (
                "कृपया एक स्पष्ट तारीख या समय बताएं, जैसे सुबह (9–12 बजे), "
                "दोपहर (1–5 बजे), या कोई निश्चित समय (जैसे 3 बजे के बाद)।"
            )
        if lang == PreferredLanguage.HINGLISH.value:
            return (
                "Kripya ek specific date ya time window batayein, jaise subah (9–12), "
                "dopahar (1–5), ya exact time (jaise 3 PM ke baad)."
            )
        return (
            "Could you please share a clearer date or time preference, such as morning "
            "(9 AM–12 PM), afternoon (12 PM–5 PM), evening, or a specific time?"
        )

    @staticmethod
    def _general_clarification_prompt(lang: str) -> str:
        if lang == PreferredLanguage.HINDI.value:
            return (
                "मैं पूरी तरह सुनिश्चित होना चाहता हूँ ताकि आपकी अपॉइंटमेंट में कोई गलत बदलाव "
                "न हो। कृपया स्पष्ट करें कि आप अपनी विज़िट की पुष्टि (1), रद्द (2), या "
                "रीशेड्यूल (3) करना चाहते हैं।"
            )
        if lang == PreferredLanguage.HINGLISH.value:
            return (
                "Main confirm karna chahta hoon taaki aapki appointment mein koi galti na ho. "
                "Kripya batayein kya aap visit confirm (1), cancel (2), ya reschedule (3) "
                "karna chahte hain?"
            )
        return (
            "I want to make sure I understand correctly before making any change to your "
            "appointment. Would you like to confirm (press 1), cancel (press 2), or "
            "reschedule (press 3) your visit?"
        )

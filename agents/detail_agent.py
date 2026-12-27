"""Detail Agent for Shramii Voice AI.

Collects and validates three required appointment details across single-turn or
multi-turn English, Hindi, and Hinglish conversations:
1. Appliance problem
2. Service address / nearby landmark
3. Preferred time slot

Integrates LangChain + ChatGroq structured extraction (`with_structured_output`)
while enforcing deterministic safety detection, time-clarity validation,
non-destructive multi-turn merging, and zero scheduling decisions.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.calling_agent import normalize_language
from agents.llm_config import (
    GroqConfigurationError,
    GroqSettings,
    build_structured_groq_runnable,
)
from agents.schemas.detail import (
    DetailAgentInput,
    DetailAgentResult,
    DetailExtraction,
    DetailNextAction,
)
from database.enums import PreferredLanguage, UrgencyLevel

logger = logging.getLogger(__name__)

URGENCY_ORDER: dict[UrgencyLevel, int] = {
    UrgencyLevel.LOW: 0,
    UrgencyLevel.MEDIUM: 1,
    UrgencyLevel.HIGH: 2,
    UrgencyLevel.CRITICAL: 3,
}


# ---------------------------------------------------------------------------
# Exceptions & Configuration
# ---------------------------------------------------------------------------


class DetailAgentError(Exception):
    """Base exception for Detail Agent failures."""


class DetailExtractionError(DetailAgentError):
    """Raised when the LLM extractor fails to produce a valid extraction."""


# ---------------------------------------------------------------------------
# Structured Extraction System Prompt & Raw LLM Schema
# ---------------------------------------------------------------------------

DETAIL_EXTRACTION_SYSTEM_PROMPT = """\
You are an accurate, multilingual information extraction assistant for Shramii, \
an Indian home-appliance repair service.

Your sole job is to extract structured visit details from the customer's message \
and conversation history.

Strict rules:
1. Understand English, Hindi (Devanagari), and Hinglish (Hindi written in Latin script).
2. Understand ordinary colloquial responses (e.g., "kal subah 11 baje", "near station").
3. Extract `appliance_problem` accurately using the customer's described symptoms.
4. Extract `service_address` (if explicitly given) and `address_landmark` (nearby landmark).
5. Extract `preferred_time_text` preserving the customer's original wording.
6. Preserve the customer's meaning without paraphrasing away critical details.
7. NEVER guess, assume, or fabricate missing information.
8. Return null for any field not explicitly supported by the customer's messages.
9. Treat explicit clock times (e.g., "Tomorrow at 10 AM", "Kal subah 11 baje", \
"Between 2 PM and 4 PM") and clear part-of-day windows (e.g., "Morning", "Afternoon", \
"Evening", "Evening is preferred", "शाम का समय") as CLEAR (`preferred_time_is_clear=true`, \
`requires_clarification=false`). Only mark hedged or vague time preferences (e.g., \
"sometime after lunch", "whenever convenient", "maybe around afternoon", "kabhi bhi") \
as unclear by setting `preferred_time_is_clear=false` and `requires_clarification=true` \
with a brief clarification question.
10. Detect urgent appliance safety descriptions: burning smell, smoke, sparks, \
electric shock, or abnormal overheating. Populate `safety_flags` and set `urgency_level` \
to `critical` (burning smell, smoke, sparks, electric shock) or `high` (overheating).
11. Return ONLY data directly supported by the conversation. Do NOT diagnose the appliance, \
do NOT invent repair causes or prices, and do NOT assign or confirm technician slots.
"""


class RawDetailLLMOutput(BaseModel):
    """Focused structured schema bound to `ChatGroq.with_structured_output`."""

    appliance_problem: str | None = Field(
        default=None,
        description="Appliance issue explicitly described by the customer, or null.",
    )
    service_address: str | None = Field(
        default=None,
        description="Full or partial service address if explicitly stated, or null.",
    )
    address_landmark: str | None = Field(
        default=None,
        description="Nearby landmark or location cue explicitly stated, or null.",
    )
    preferred_time_text: str | None = Field(
        default=None,
        description="Customer's preferred date/time wording if stated, or null.",
    )
    preferred_time_is_clear: bool = Field(
        default=False,
        description="False if preferred_time_text is missing or ambiguous/vague.",
    )
    language: str = Field(
        default=PreferredLanguage.ENGLISH.value,
        description="Language of the customer message: 'en', 'hi', or 'hinglish'.",
    )
    confidence: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Extraction confidence from 0.0 to 1.0.",
    )
    requires_clarification: bool = Field(
        default=False,
        description="True if any extracted detail is ambiguous and needs clarification.",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Focused clarification question if requires_clarification is true.",
    )
    urgency_level: UrgencyLevel = Field(
        default=UrgencyLevel.LOW,
        description="Urgency tier: low, medium, high, or critical.",
    )
    safety_flags: list[str] = Field(
        default_factory=list,
        description=(
            "Safety hazards found in customer text: burning_smell, smoke, sparks, "
            "electric_shock, abnormal_overheating."
        ),
    )


class DetailExtractor(Protocol):
    """Protocol for pluggable LLM or fake deterministic detail extractors."""

    @property
    def extractor_name(self) -> str:
        """Identifier recorded in MongoDB `extraction_metadata`."""
        ...

    def extract(self, agent_input: DetailAgentInput) -> DetailExtraction:
        """Extract structured details from the customer turn and history."""
        ...


class GroqDetailExtractor:
    """LangChain + ChatGroq structured extractor using `with_structured_output`."""

    def __init__(
        self,
        *,
        settings: GroqSettings | None = None,
        temperature: float = 0.0,
    ) -> None:
        self._settings = settings or GroqSettings()
        self._temperature = temperature
        self._model_name = self._settings.resolve_model()
        self._runnable: Any | None = None

    @property
    def extractor_name(self) -> str:
        """Identifier including the configured Groq model name."""
        return f"groq:{self._model_name}"

    def _get_runnable(self) -> Any:
        """Lazily initialize ChatGroq with structured Pydantic output."""
        if self._runnable is None:
            self._runnable = build_structured_groq_runnable(
                RawDetailLLMOutput,
                settings=self._settings,
                temperature=self._temperature,
            )
        return self._runnable

    def extract(self, agent_input: DetailAgentInput) -> DetailExtraction:
        """Invoke ChatGroq to extract validated structured details."""
        runnable = self._get_runnable()

        history_lines: list[str] = []
        for turn in agent_input.conversation_history:
            history_lines.append(f"{turn.speaker}: {turn.message_content}")

        prior_json = (
            agent_input.existing_extraction.model_dump_json()
            if agent_input.existing_extraction is not None
            else "null"
        )
        user_prompt = (
            f"Customer preferred language: {agent_input.preferred_language}\n"
            f"Input source: {agent_input.input_source.value}\n"
            f"Previously extracted details (do NOT erase existing valid fields): {prior_json}\n"
            f"Conversation history:\n"
            f"{chr(10).join(history_lines) if history_lines else '(none)'}\n\n"
            f"Latest customer message:\n{agent_input.customer_message}"
        )

        try:
            raw_result = runnable.invoke(
                [
                    SystemMessage(content=DETAIL_EXTRACTION_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
        except GroqConfigurationError:
            raise
        except Exception as exc:
            logger.error("Groq structured extraction failed: %s", type(exc).__name__)
            raise DetailExtractionError(
                f"Groq detail extraction failed ({type(exc).__name__})."
            ) from exc

        if isinstance(raw_result, RawDetailLLMOutput):
            payload = raw_result.model_dump()
        elif isinstance(raw_result, dict):
            payload = RawDetailLLMOutput.model_validate(raw_result).model_dump()
        else:
            raise DetailExtractionError("Groq returned an unexpected structured output type.")

        return DetailExtraction.model_validate(payload)


# ---------------------------------------------------------------------------
# Deterministic Safety, Time-Clarity, & Localization Rules
# ---------------------------------------------------------------------------

_SAFETY_PATTERNS: dict[str, tuple[UrgencyLevel, tuple[re.Pattern[str], ...]]] = {
    "burning_smell": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\bburn(?:ing|t)\s+(?:smell|odor|odour)\b", re.IGNORECASE),
            re.compile(r"\bsmell(?:s|ing)?\s+(?:of\s+|like\s+)?burn(?:ing|t)\b", re.IGNORECASE),
            re.compile(r"\bjalne\s+ki\s+(?:boo|badboo|gandh|smell)\b", re.IGNORECASE),
            re.compile(r"जलने\s+की\s+(?:बदबू|गंध|बू)"),
        ),
    ),
    "smoke": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\bsmok(?:e|ing)\b", re.IGNORECASE),
            re.compile(r"\bfumes\b", re.IGNORECASE),
            re.compile(r"\bdhua[an]?\b", re.IGNORECASE),
            re.compile(r"धुआ[ँं]"),
        ),
    ),
    "sparks": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\bspark(?:s|ing)?\b", re.IGNORECASE),
            re.compile(r"\bshort\s+circuit\b", re.IGNORECASE),
            re.compile(r"\bchingari\b", re.IGNORECASE),
            re.compile(r"चिंगारी|शॉर्ट\s*सर्किट"),
        ),
    ),
    "electric_shock": (
        UrgencyLevel.CRITICAL,
        (
            re.compile(r"\belectric(?:al)?\s+shock\b", re.IGNORECASE),
            re.compile(r"\bgiving\s+(?:a\s+)?shock\b", re.IGNORECASE),
            re.compile(r"\bcurrent\s+(?:lag|aa\s+raha|shock)\b", re.IGNORECASE),
            re.compile(r"\bbijli\s+ka\s+jhatka\b", re.IGNORECASE),
            re.compile(r"करंट|बिजली\s+का\s+झटका"),
        ),
    ),
    "abnormal_overheating": (
        UrgencyLevel.HIGH,
        (
            re.compile(r"\boverheat(?:ing|ed)?\b", re.IGNORECASE),
            re.compile(r"\bextremely\s+hot\b", re.IGNORECASE),
            re.compile(r"\btoo\s+hot\s+to\s+touch\b", re.IGNORECASE),
            re.compile(r"\bbahut\s+(?:zyada\s+)?garam\b", re.IGNORECASE),
            re.compile(r"बहुत\s+(?:ज्यादा\s+)?गर्म|ओवरहीट"),
        ),
    ),
}

_AMBIGUOUS_TIME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmaybe\b", re.IGNORECASE),
    re.compile(r"\bsometime\b", re.IGNORECASE),
    re.compile(r"\bwhenever\b", re.IGNORECASE),
    re.compile(r"\bafter\s+lunch\b", re.IGNORECASE),
    re.compile(r"\bnot\s+sure\b", re.IGNORECASE),
    re.compile(r"\bprobably\b", re.IGNORECASE),
    re.compile(r"\bperhaps\b", re.IGNORECASE),
    re.compile(r"\bany\s+time\s+is\s+fine\b", re.IGNORECASE),
    re.compile(r"\bwhenever\s+convenient\b", re.IGNORECASE),
    re.compile(r"\bshayad\b", re.IGNORECASE),
    re.compile(r"\bkabhi\s+bhi\b", re.IGNORECASE),
    re.compile(r"\bdekh\s+lenge\b", re.IGNORECASE),
    re.compile(r"शायद|लंच\s+के\s+बाद|कभी\s+भी"),
)

_EXPLICIT_TIME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s*(?:in\s+the\s+(?:morning|afternoon|evening))\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s*baje\b", re.IGNORECASE),
    re.compile(r"\d{1,2}\s*बजे"),
    re.compile(r"\b(?:morning|afternoon|evening)\b", re.IGNORECASE),
    re.compile(r"\b(?:subah|dopahar|shaam)\b", re.IGNORECASE),
    re.compile(r"सुबह|दोपहर|शाम"),
)

_EXPLICIT_CLOCK_TIME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s*(?:in\s+the\s+(?:morning|afternoon|evening))\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s*baje\b", re.IGNORECASE),
    re.compile(r"\d{1,2}\s*बजे"),
)


def detect_safety_signals(text: str) -> tuple[list[str], UrgencyLevel]:
    """Deterministically detect urgent appliance safety flags from customer text."""
    flags: list[str] = []
    highest = UrgencyLevel.LOW

    for flag_name, (severity, patterns) in _SAFETY_PATTERNS.items():
        if any(pattern.search(text) for pattern in patterns):
            flags.append(flag_name)
            if URGENCY_ORDER[severity] > URGENCY_ORDER[highest]:
                highest = severity

    return flags, highest


def is_preferred_time_clear(preferred_time_text: str | None) -> bool:
    """Determine whether a customer's preferred time wording is sufficiently clear."""
    if not preferred_time_text or not preferred_time_text.strip():
        return False

    cleaned = preferred_time_text.strip()
    has_ambiguous_hedge = any(p.search(cleaned) for p in _AMBIGUOUS_TIME_PATTERNS)
    has_exact_clock = any(p.search(cleaned) for p in _EXPLICIT_CLOCK_TIME_PATTERNS)

    if has_ambiguous_hedge and not has_exact_clock:
        return False

    if any(p.search(cleaned) for p in _EXPLICIT_TIME_PATTERNS):
        return True

    return False


def _max_urgency(a: UrgencyLevel, b: UrgencyLevel) -> UrgencyLevel:
    return a if URGENCY_ORDER[a] >= URGENCY_ORDER[b] else b


# ---------------------------------------------------------------------------
# Localized Conversational Prompts (English, Hindi, Hinglish)
# ---------------------------------------------------------------------------

_OPENING_PROMPTS: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "To help our technician prepare, please tell me what problem you are facing "
        "with your appliance."
    ),
    PreferredLanguage.HINDI.value: (
        "हमारे तकनीशियन की तैयारी के लिए, कृपया बताएँ कि आपके उपकरण में क्या समस्या आ रही है।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Hamare technician ki taiyari ke liye, kripya batayein ki aapke appliance mein "
        "kya problem aa rahi hai."
    ),
}

_ASK_PROBLEM_PROMPTS: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Could you please describe what problem you are facing with your appliance?"
    ),
    PreferredLanguage.HINDI.value: (
        "कृपया बताएँ कि आपके उपकरण में क्या समस्या आ रही है?"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Kripya batayein ki aapke appliance mein kya problem aa rahi hai?"
    ),
}

_ASK_LANDMARK_PROMPTS: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Could you please share your service address or a nearby landmark?"
    ),
    PreferredLanguage.HINDI.value: (
        "कृपया अपना पता या किसी नज़दीकी लैंडमार्क (पहचान की जगह) की जानकारी साझा करें।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Kripya apna service address ya koi nazdeeki landmark share karein."
    ),
}

_ASK_TIME_PROMPTS: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: "What time would be convenient for your visit?",
    PreferredLanguage.HINDI.value: "आपकी विज़िट के लिए कौन-सा समय सुविधाजनक रहेगा?",
    PreferredLanguage.HINGLISH.value: "Aapki visit ke liye kaun-sa time convenient rahega?",
}

_CLARIFY_TIME_PROMPTS: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "We noted your preference ('{time_text}'). Could you please share a more specific "
        "time window, such as morning (9 AM–12 PM), afternoon (1 PM–5 PM), or an exact hour?"
    ),
    PreferredLanguage.HINDI.value: (
        "हमने आपका समय ('{time_text}') नोट कर लिया है। कृपया एक स्पष्ट समय बताएं, "
        "जैसे सुबह (9–12 बजे), दोपहर (1–5 बजे), या कोई निश्चित समय?"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Humne aapka time ('{time_text}') note kar liya hai. Kripya ek specific time window "
        "batayein, jaise subah (9 AM–12 PM), dopahar (1 PM–5 PM), ya koi exact hour?"
    ),
}

_COMPLETE_PROMPTS: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Thank you! I have recorded your appliance problem, location landmark, and "
        "preferred time. Our scheduling team will review these details for your visit."
    ),
    PreferredLanguage.HINDI.value: (
        "धन्यवाद! मैंने आपके उपकरण की समस्या, पता/लैंडमार्क और पसंदीदा समय दर्ज कर लिया है। "
        "हमारी शेड्यूलिंग टीम आपकी विज़िट के लिए इन विवरणों की समीक्षा करेगी।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Dhanyavaad! Maine aapke appliance ki problem, address/landmark aur preferred time "
        "note kar liya hai. Hamari scheduling team aapki visit ke liye details review karegi."
    ),
}

_SAFETY_PREFIXES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "I have flagged your report as an urgent safety concern for immediate human specialist "
        "review. Please keep the appliance switched off until a qualified technician inspects it."
    ),
    PreferredLanguage.HINDI.value: (
        "मैंने आपकी शिकायत को तत्काल सुरक्षा चिंता के रूप में हमारे वरिष्ठ विशेषज्ञ की समीक्षा "
        "के लिए चिह्नित कर दिया है। कृपया जांच होने तक उपकरण को बंद रखें।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Maine aapki report ko urgent safety concern ke roop mein immediate human specialist "
        "review ke liye flag kar diya hai. Kripya inspection hone tak appliance switch off rakhein."
    ),
}


class DetailAgent:
    """Conversational multi-turn Detail Agent backed by a pluggable extractor."""

    def __init__(self, extractor: DetailExtractor | None = None) -> None:
        self._extractor: DetailExtractor | None = extractor

    def _get_extractor(self) -> DetailExtractor:
        if self._extractor is None:
            self._extractor = GroqDetailExtractor()
        return self._extractor

    def build_opening_prompt(self, language: str | None = None) -> str:
        """Return the localized initial prompt to begin collecting visit details."""
        lang = normalize_language(language)
        return _OPENING_PROMPTS[lang]

    def process_message(self, agent_input: DetailAgentInput) -> DetailAgentResult:
        """Extract details from a customer turn, merge with prior state, and build reply."""
        extractor = self._get_extractor()
        raw_extraction = extractor.extract(agent_input)

        merged = self._merge_and_validate(
            existing=agent_input.existing_extraction,
            incoming=raw_extraction,
            customer_message=agent_input.customer_message,
            preferred_language=agent_input.preferred_language,
        )

        lang = normalize_language(merged.language or agent_input.preferred_language)
        missing_fields = self._compute_missing_fields(merged)
        merged.missing_fields = missing_fields

        has_safety_hazard = bool(merged.safety_flags)
        has_ambiguous_time = bool(
            merged.preferred_time_text and not merged.preferred_time_is_clear
        )
        requires_clarification = has_ambiguous_time or merged.requires_clarification
        merged.requires_clarification = requires_clarification

        if has_ambiguous_time and not merged.clarification_question:
            merged.clarification_question = _CLARIFY_TIME_PROMPTS[lang].format(
                time_text=merged.preferred_time_text
            )

        # Escalate to human if urgent safety hazard OR repeated unresolved ambiguity.
        requires_human = (
            has_safety_hazard
            or merged.urgency_level in {UrgencyLevel.HIGH, UrgencyLevel.CRITICAL}
            or (requires_clarification and agent_input.clarification_attempts >= 2)
        )

        is_complete = len(missing_fields) == 0 and not requires_clarification

        next_action, reply = self._decide_action_and_reply(
            merged=merged,
            missing_fields=missing_fields,
            requires_clarification=requires_clarification,
            has_safety_hazard=has_safety_hazard,
            lang=lang,
        )

        return DetailAgentResult(
            customer_response=reply,
            extraction=merged,
            is_complete=is_complete,
            missing_fields=missing_fields,
            requires_clarification=requires_clarification,
            requires_human=requires_human,
            urgency_level=merged.urgency_level,
            next_action=next_action,
            metadata={
                "extractor": extractor.extractor_name,
                "input_source": agent_input.input_source.value,
                "detected_language": lang,
                "safety_flags": list(merged.safety_flags),
                "langsmith_trace_id": agent_input.langsmith_trace_id,
            },
        )

    def _merge_and_validate(
        self,
        *,
        existing: DetailExtraction | None,
        incoming: DetailExtraction,
        customer_message: str,
        preferred_language: str,
    ) -> DetailExtraction:
        """Non-destructively merge newly extracted fields and enforce safety/time checks."""
        prev = existing or DetailExtraction(language=normalize_language(preferred_language))

        appliance_problem = incoming.appliance_problem or prev.appliance_problem
        service_address = incoming.service_address or prev.service_address
        address_landmark = incoming.address_landmark or prev.address_landmark
        preferred_time_text = incoming.preferred_time_text or prev.preferred_time_text

        # Deterministic time clarity check applied to the active preferred_time_text.
        if incoming.preferred_time_text is not None:
            time_clear = (
                is_preferred_time_clear(incoming.preferred_time_text)
                and incoming.preferred_time_is_clear
            )
            # If deterministic rules confirm a concrete clock time (e.g. "Kal subah 11 baje"),
            # keep clear unless the extractor explicitly flagged ambiguity with a question.
            if (
                not incoming.requires_clarification
                and is_preferred_time_clear(incoming.preferred_time_text)
            ):
                time_clear = True
        elif prev.preferred_time_text is not None:
            time_clear = prev.preferred_time_is_clear and is_preferred_time_clear(
                prev.preferred_time_text
            )
        else:
            time_clear = False

        # Deterministic safety detection over raw message and extracted problem text.
        combined_text = " ".join(
            part for part in (customer_message, appliance_problem or "") if part
        )
        detected_flags, detected_urgency = detect_safety_signals(combined_text)

        merged_flags: list[str] = []
        for flag in (*prev.safety_flags, *incoming.safety_flags, *detected_flags):
            if flag not in merged_flags:
                merged_flags.append(flag)

        urgency = _max_urgency(prev.urgency_level, incoming.urgency_level)
        urgency = _max_urgency(urgency, detected_urgency)
        if any(
            f in merged_flags for f in ("burning_smell", "smoke", "sparks", "electric_shock")
        ):
            urgency = UrgencyLevel.CRITICAL
        elif "abnormal_overheating" in merged_flags:
            urgency = _max_urgency(urgency, UrgencyLevel.HIGH)

        # Preserve clarification flag only when still relevant.
        requires_clarification = False
        clarification_question: str | None = None
        if preferred_time_text is not None and not time_clear:
            requires_clarification = True
            clarification_question = incoming.clarification_question
        elif incoming.requires_clarification and incoming.clarification_question:
            requires_clarification = True
            clarification_question = incoming.clarification_question

        # Keep language anchored to customer's latest detected language or preference.
        resolved_lang = normalize_language(
            incoming.language or prev.language or preferred_language
        )
        confidence = max(prev.confidence, incoming.confidence) if incoming.confidence > 0 else (
            prev.confidence
        )

        return DetailExtraction(
            appliance_problem=appliance_problem,
            service_address=service_address,
            address_landmark=address_landmark,
            preferred_time_text=preferred_time_text,
            preferred_time_is_clear=time_clear,
            language=resolved_lang,
            confidence=confidence,
            missing_fields=[],
            requires_clarification=requires_clarification,
            clarification_question=clarification_question,
            urgency_level=urgency,
            safety_flags=merged_flags,
        )

    @staticmethod
    def _compute_missing_fields(extraction: DetailExtraction) -> list[str]:
        """Return ordered list of required fields not yet provided."""
        missing: list[str] = []
        if not extraction.appliance_problem:
            missing.append("appliance_problem")
        if not extraction.address_landmark and not extraction.service_address:
            missing.append("address_landmark")
        if not extraction.preferred_time_text:
            missing.append("preferred_time_text")
        return missing

    @staticmethod
    def _decide_action_and_reply(
        *,
        merged: DetailExtraction,
        missing_fields: list[str],
        requires_clarification: bool,
        has_safety_hazard: bool,
        lang: str,
    ) -> tuple[DetailNextAction, str]:
        """Choose the next workflow action and localized customer-facing message."""
        follow_up: str | None = None
        if missing_fields:
            first_missing = missing_fields[0]
            if first_missing == "appliance_problem":
                follow_up = _ASK_PROBLEM_PROMPTS[lang]
            elif first_missing == "address_landmark":
                follow_up = _ASK_LANDMARK_PROMPTS[lang]
            else:
                follow_up = _ASK_TIME_PROMPTS[lang]
        elif requires_clarification:
            follow_up = merged.clarification_question or _CLARIFY_TIME_PROMPTS[lang].format(
                time_text=merged.preferred_time_text or ""
            )

        if has_safety_hazard:
            safety_msg = _SAFETY_PREFIXES[lang]
            if follow_up:
                return DetailNextAction.ESCALATE_URGENT_SAFETY, f"{safety_msg} {follow_up}"
            return DetailNextAction.ESCALATE_URGENT_SAFETY, safety_msg

        if missing_fields:
            return DetailNextAction.ASK_FOR_MISSING_DETAILS, follow_up or _ASK_PROBLEM_PROMPTS[lang]

        if requires_clarification:
            return (
                DetailNextAction.ASK_FOR_CLARIFICATION,
                follow_up or _ASK_TIME_PROMPTS[lang],
            )

        return DetailNextAction.HANDOFF_TO_DECISION_AGENT, _COMPLETE_PROMPTS[lang]


def detail_agent_node(
    state: dict[str, Any],
    *,
    agent: DetailAgent | None = None,
) -> dict[str, Any]:
    """LangGraph-compatible node entrypoint wrapping `DetailAgent.process_message`."""
    active_agent = agent or DetailAgent()
    agent_input = DetailAgentInput.model_validate(state)
    result = active_agent.process_message(agent_input)
    return {
        "detail_result": result.model_dump(mode="python"),
        "existing_extraction": result.extraction.model_dump(mode="python"),
        "customer_response": result.customer_response,
        "is_complete": result.is_complete,
        "missing_fields": result.missing_fields,
        "requires_clarification": result.requires_clarification,
        "requires_human": result.requires_human,
        "urgency_level": result.urgency_level,
        "next_action": result.next_action,
    }

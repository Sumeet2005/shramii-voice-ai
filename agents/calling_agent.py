"""Calling Agent for Shramii Voice AI.

Handles deterministic IVR keypad menus, no-answer events, and dynamic
multilingual natural-language understanding via LangChain + ChatGroq structured
intent classification (`GroqIntentClassifier`) with a safety-first fallback
(`SafeFallbackIntentClassifier`).

Deterministic business rules always govern stage transitions, safety escalation,
Do-Not-Call enforcement, and appointment state changes — the LLM never directly
modifies appointments or database records.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import date
from typing import Any

from agents.config import ShramiiAppConfig, get_app_config
from agents.intent_classifier import (
    GroqIntentClassifier,
    IntentClassifier,
    SafeFallbackIntentClassifier,
    assess_safety_fallback,
    extract_slot_preference_from_text,
    is_negated_cancellation,
)
from agents.llm_config import is_groq_configured
from agents.schemas.calling import (
    CallingAgentInput,
    CallingAgentResult,
    CallNextAction,
    CallStage,
    CustomerIntent,
    CustomerIntentClassification,
    IntentPolarity,
    SafetyAssessment,
)
from database.enums import (
    CallResponseType,
    PreferredLanguage,
    UrgencyLevel,
    VisitStatus,
    normalize_language,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Multilingual Prompt Templates (UI/Voice Interaction Templates, Not Business Data)
# ---------------------------------------------------------------------------

_GREETING_TEMPLATES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Hello! This is the Shramii appliance repair service. "
        "You have a repair visit scheduled for tomorrow. Please choose an option:\n\n"
        "Press 1 to confirm tomorrow's visit.\n"
        "Press 2 to cancel your visit.\n"
        "Press 3 to reschedule your visit."
    ),
    PreferredLanguage.HINDI.value: (
        "नमस्ते! यह श्रमी उपकरण मरम्मत सेवा (Shramii appliance repair service) से कॉल है। "
        "आपकी कल की रिपेयर विज़िट निर्धारित है। कृपया एक विकल्प चुनें:\n\n"
        "कल की विज़िट की पुष्टि करने के लिए 1 दबाएँ।\n"
        "अपनी विज़िट रद्द करने के लिए 2 दबाएँ।\n"
        "अपनी विज़िट का समय बदलने (रीशेड्यूल) के लिए 3 दबाएँ।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Namaste! Yeh Shramii appliance repair service se call hai. "
        "Aapki kal ki repair visit scheduled hai. Kripya ek option chunein:\n\n"
        "Kal ki visit confirm karne ke liye 1 dabayein.\n"
        "Apni visit cancel karne ke liye 2 dabayein.\n"
        "Apni visit reschedule karne ke liye 3 dabayein."
    ),
}

_MENU_OPTIONS_ONLY: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Press 1 to confirm tomorrow's visit.\n"
        "Press 2 to cancel your visit.\n"
        "Press 3 to reschedule your visit."
    ),
    PreferredLanguage.HINDI.value: (
        "कल की विज़िट की पुष्टि करने के लिए 1 दबाएँ।\n"
        "अपनी विज़िट रद्द करने के लिए 2 दबाएँ।\n"
        "अपनी विज़िट का समय बदलने (रीशेड्यूल) के लिए 3 दबाएँ।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Kal ki visit confirm karne ke liye 1 dabayein.\n"
        "Apni visit cancel karne ke liye 2 dabayein.\n"
        "Apni visit reschedule karne ke liye 3 dabayein."
    ),
}

_CONFIRM_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: "Thank you! Your appointment is confirmed.",
    PreferredLanguage.HINDI.value: "धन्यवाद! आपकी अपॉइंटमेंट की पुष्टि हो गई है।",
    PreferredLanguage.HINGLISH.value: "Dhanyavaad! Aapki appointment confirm ho gayi hai.",
}

_CANCEL_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Your appointment has been cancelled. Thank you for informing us."
    ),
    PreferredLanguage.HINDI.value: (
        "आपकी अपॉइंटमेंट रद्द कर दी गई है। हमें सूचित करने के लिए धन्यवाद।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Aapki appointment cancel kar di gayi hai. Humein batane ke liye dhanyavaad."
    ),
}

_RESCHEDULE_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Certainly! We can help reschedule your visit. "
        "Please tell us your preferred date and time."
    ),
    PreferredLanguage.HINDI.value: (
        "बिल्कुल! हम आपकी विज़िट को रीशेड्यूल करने में मदद कर सकते हैं। "
        "कृपया अपनी पसंदीदा तारीख और समय बताएँ।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Zaroor! Hum aapki visit reschedule karne mein madad kar sakte hain. "
        "Kripya apni pasandida date aur time batayein."
    ),
}

_RECONSIDER_RESCHEDULE_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "No problem at all — we have noted that you may not be available and placed "
        "your confirmation under review for rescheduling. "
        "Please tell us your preferred new date and time."
    ),
    PreferredLanguage.HINDI.value: (
        "कोई बात नहीं — हमने नोट कर लिया है कि आप उपलब्ध नहीं हो पाएंगे और आपकी "
        "अपॉइंटमेंट को रीशेड्यूल के लिए चिह्नित कर दिया है। "
        "कृपया अपनी नई पसंदीदा तारीख और समय बताएँ।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Koi baat nahi — humne note kar liya hai ki aap available nahi rahenge aur "
        "aapki visit ko reschedule ke liye mark kar diya hai. "
        "Kripya apni nayi preferred date aur time batayein."
    ),
}

_DO_NOT_CALL_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "We understand and respect your preference. We have updated your account "
        "to Do Not Call and will not contact you automatically again."
    ),
    PreferredLanguage.HINDI.value: (
        "हम आपकी प्राथमिकता का सम्मान करते हैं। हमने आपके खाते को 'कॉल न करें' (Do Not Call) "
        "के रूप में अपडेट कर दिया है और आपको दोबारा स्वचालित कॉल नहीं की जाएगी।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Hum aapki preference ka samman karte hain. Aapka account Do Not Call par "
        "update kar diya gaya hai aur aapko dobara automated call nahi aayegi."
    ),
}

_SAFETY_ESCALATION_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "I have immediately flagged your report as an urgent appliance safety concern "
        "for a human specialist. For your safety, please keep the appliance switched off "
        "and avoid touching or inspecting it until a qualified specialist contacts you."
    ),
    PreferredLanguage.HINDI.value: (
        "मैंने आपकी शिकायत को तत्काल सुरक्षा चिंता के रूप में हमारे मानव विशेषज्ञ के लिए "
        "चिह्नित कर दिया है। अपनी सुरक्षा के लिए कृपया उपकरण को बंद रखें और विशेषज्ञ से "
        "संपर्क होने तक इसे न छुएँ।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Maine aapki report ko turant urgent safety concern ke roop mein human specialist "
        "ke liye flag kar diya hai. Apni safety ke liye kripya appliance switch off rakhein "
        "aur specialist ke contact karne tak ise na chhuein."
    ),
}

_UNKNOWN_QUESTION_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Thank you for your question. I cannot quote repair pricing or service estimates "
        "directly right now, so I have logged your question for our service information "
        "assistant to answer accurately. Meanwhile, you can press 1 to confirm, "
        "2 to cancel, or 3 to reschedule tomorrow's visit."
    ),
    PreferredLanguage.HINDI.value: (
        "आपके प्रश्न के लिए धन्यवाद। मैं अभी मरम्मत का शुल्क सीधे नहीं बता सकता, इसलिए मैंने "
        "आपका प्रश्न हमारी सेवा जानकारी टीम के लिए दर्ज कर दिया है। इस बीच, कृपया कल की विज़िट "
        "की पुष्टि के लिए 1, रद्द करने के लिए 2, या रीशेड्यूल के लिए 3 दबाएँ।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Aapke sawal ke liye dhanyavaad. Main abhi repair cost directly quote nahi kar sakta, "
        "isliye maine aapka sawal hamare service info specialist ke liye log kar diya hai. "
        "Is beech, visit confirm karne ke liye 1, cancel ke liye 2, "
        "ya reschedule ke liye 3 dabayein."
    ),
}

_NO_ANSWER_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "No answer was received from the customer. "
        "The appointment status remains unchanged for follow-up."
    ),
    PreferredLanguage.HINDI.value: (
        "ग्राहक से कोई उत्तर नहीं मिला। अपॉइंटमेंट की स्थिति अपरिवर्तित रखी गई है।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Customer se koi jawab nahi mila. Appointment status unchanged rakha gaya hai."
    ),
}

_RESCHEDULE_TIME_ACK_REPLIES: dict[str, str] = {
    PreferredLanguage.ENGLISH.value: (
        "Thank you! We have noted your preferred date and time and will check "
        "available technician slots for your reschedule request."
    ),
    PreferredLanguage.HINDI.value: (
        "धन्यवाद! हमने आपकी पसंदीदा तारीख और समय नोट कर लिया है और "
        "उपलब्ध तकनीशियन स्लॉट की जाँच करेंगे।"
    ),
    PreferredLanguage.HINGLISH.value: (
        "Dhanyavaad! Humne aapki preferred date aur time note kar liya hai aur "
        "available technician slots check karenge."
    ),
}

_KEYPAD_ONLY_PATTERN = re.compile(
    r"^(?:press\s+|option\s+|key\s+|number\s+)?([0-9*#])$",
    re.IGNORECASE,
)

_URGENCY_RANK: dict[UrgencyLevel, int] = {
    UrgencyLevel.LOW: 0,
    UrgencyLevel.MEDIUM: 1,
    UrgencyLevel.HIGH: 2,
    UrgencyLevel.CRITICAL: 3,
}


def _extract_keypad_key(pressed_key: str | None, raw_input: str | None) -> str | None:
    """Extract a single keypad token if the input is a keypad press."""
    if pressed_key is not None and pressed_key.strip():
        return pressed_key.strip()
    if raw_input is not None:
        match = _KEYPAD_ONLY_PATTERN.match(raw_input.strip())
        if match:
            return match.group(1)
    return None


class CallingAgent:
    """Calling Agent combining deterministic IVR rules with dynamic intent classification."""

    def __init__(
        self,
        *,
        classifier: IntentClassifier | None = None,
        config: ShramiiAppConfig | None = None,
        use_llm: bool | None = None,
        reference_date: date | None = None,
    ) -> None:
        self._config = config or get_app_config()
        self._classifier = classifier
        self._use_llm = use_llm
        self._reference_date = reference_date
        self._fallback_offline = SafeFallbackIntentClassifier(
            config=self._config,
            conservative_on_model_error=False,
            reference_date=self._reference_date,
        )
        self._fallback_on_error = SafeFallbackIntentClassifier(
            config=self._config,
            conservative_on_model_error=True,
            reference_date=self._reference_date,
        )

    def resolve_classifier(self) -> IntentClassifier:
        """Select injected classifier, live GroqIntentClassifier, or safe offline fallback."""
        if self._classifier is not None:
            return self._classifier

        should_use_llm = self._use_llm
        if should_use_llm is None:
            in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
            should_use_llm = (not in_pytest) and is_groq_configured()

        if should_use_llm:
            self._classifier = GroqIntentClassifier(
                config=self._config,
                reference_date=self._reference_date,
            )
            return self._classifier

        return self._fallback_offline

    def _resolve_classifier(self) -> IntentClassifier:
        """Backward-compatible internal alias for `resolve_classifier`."""
        return self.resolve_classifier()

    def build_greeting(self, language: str | None = None) -> str:
        """Return the localized initial appointment confirmation greeting and menu."""
        lang = normalize_language(language)
        return _GREETING_TEMPLATES[lang]

    def build_invalid_key_reply(
        self,
        pressed_key: str,
        language: str | None = None,
    ) -> str:
        """Return a localized invalid-key reply repeating all three menu options."""
        lang = normalize_language(language)
        menu = _MENU_OPTIONS_ONLY[lang]
        if lang == PreferredLanguage.HINDI.value:
            return f"क्षमा करें, विकल्प '{pressed_key}' अमान्य है। कृपया फिर से चुनें:\n\n{menu}"
        if lang == PreferredLanguage.HINGLISH.value:
            return (
                f"Maaf kijiye, option '{pressed_key}' invalid hai. "
                f"Kripya dobara chunein:\n\n{menu}"
            )
        return f"Sorry, '{pressed_key}' is not a valid option. Please choose from:\n\n{menu}"

    def build_other_reply(self, language: str | None = None) -> str:
        """Return a localized fallback reply repeating the three menu options."""
        lang = normalize_language(language)
        menu = _MENU_OPTIONS_ONLY[lang]
        if lang == PreferredLanguage.HINDI.value:
            return (
                "हमने आपका संदेश दर्ज कर लिया है। कृपया नीचे दिए गए विकल्पों में से चुनें:\n\n"
                f"{menu}"
            )
        if lang == PreferredLanguage.HINGLISH.value:
            return (
                "Humne aapka message note kar liya hai. "
                f"Kripya neeche diye gaye options chunein:\n\n{menu}"
            )
        return (
            "We have recorded your message. Please choose one of the options below:\n\n"
            f"{menu}"
        )

    def handle_input(self, agent_input: CallingAgentInput) -> CallingAgentResult:
        """Interpret keypad, no-answer, or natural-language input safely."""
        lang = normalize_language(agent_input.language)
        stage = agent_input.current_stage
        raw_text = (agent_input.raw_input or "").strip()

        # 1. No-answer event (deterministic)
        if agent_input.no_answer:
            return CallingAgentResult(
                response_type=CallResponseType.NO_ANSWER,
                reply_message=_NO_ANSWER_REPLIES[lang],
                language=lang,
                pressed_key=None,
                raw_input=raw_text or "No answer from customer.",
                previous_stage=stage,
                next_stage=CallStage.NO_ANSWER,
                next_action=CallNextAction.END_CALL_NO_ANSWER,
                target_visit_status=None,
                reason="Simulated call received no answer; appointment left unchanged.",
            )

        # 2. Deterministic keypad menu handling (zero LLM call)
        keypad_key = _extract_keypad_key(agent_input.pressed_key, raw_text)
        if keypad_key is not None:
            return self._handle_keypad(
                keypad_key=keypad_key,
                raw_text=raw_text or keypad_key,
                stage=stage,
                lang=lang,
            )

        # 3. Empty input
        if not raw_text:
            return CallingAgentResult(
                response_type=CallResponseType.INVALID_KEY,
                reply_message=self.build_invalid_key_reply("", lang),
                language=lang,
                pressed_key="",
                raw_input="",
                previous_stage=stage,
                next_stage=stage,
                next_action=CallNextAction.WAIT_FOR_CUSTOMER,
                target_visit_status=None,
                reason="Empty response received; repeating menu options.",
            )

        # 4. Dynamic natural-language classification + deterministic business policy
        return self._handle_natural_language(
            raw_text=raw_text,
            agent_input=agent_input,
            lang=lang,
        )

    def _handle_keypad(
        self,
        *,
        keypad_key: str,
        raw_text: str,
        stage: CallStage,
        lang: str,
    ) -> CallingAgentResult:
        """Process numeric/keypad IVR choices 1, 2, 3, or invalid keys."""
        if keypad_key == "1":
            return CallingAgentResult(
                response_type=CallResponseType.CONFIRMATION,
                reply_message=_CONFIRM_REPLIES[lang],
                language=lang,
                pressed_key="1",
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.DETAIL_COLLECTION,
                next_action=CallNextAction.PROCEED_TO_DETAIL_COLLECTION,
                target_visit_status=VisitStatus.CONFIRMED,
                should_release_slot=False,
                reason="Customer pressed 1 to confirm tomorrow's repair visit.",
            )

        if keypad_key == "2":
            return CallingAgentResult(
                response_type=CallResponseType.CANCELLATION,
                reply_message=_CANCEL_REPLIES[lang],
                language=lang,
                pressed_key="2",
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.CANCELLED,
                next_action=CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION,
                target_visit_status=VisitStatus.CANCELLED,
                should_release_slot=True,
                reason="Customer pressed 2 to cancel visit; releasing slot via scheduler.",
            )

        if keypad_key == "3":
            return CallingAgentResult(
                response_type=CallResponseType.RESCHEDULING,
                reply_message=_RESCHEDULE_REPLIES[lang],
                language=lang,
                pressed_key="3",
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.AWAITING_RESCHEDULE_TIME,
                next_action=CallNextAction.COLLECT_RESCHEDULE_PREFERENCE,
                target_visit_status=VisitStatus.RESCHEDULE_REQUESTED,
                should_release_slot=False,
                reason="Customer pressed 3 to reschedule; preserving current slot until rebooked.",
            )

        return CallingAgentResult(
            response_type=CallResponseType.INVALID_KEY,
            reply_message=self.build_invalid_key_reply(keypad_key, lang),
            language=lang,
            pressed_key=keypad_key,
            raw_input=raw_text,
            previous_stage=stage,
            next_stage=stage,
            next_action=CallNextAction.WAIT_FOR_CUSTOMER,
            target_visit_status=None,
            should_release_slot=False,
            reason=f"Invalid keypad selection '{keypad_key}'; appointment status unchanged.",
        )

    def _classify_message(
        self,
        raw_text: str,
        agent_input: CallingAgentInput,
        lang: str,
    ) -> CustomerIntentClassification:
        """Run the active IntentClassifier (or reuse a validated precomputed result)."""
        if agent_input.precomputed_classification is not None:
            return CustomerIntentClassification.model_validate(
                agent_input.precomputed_classification
            )

        classifier = self.resolve_classifier()
        try:
            classification = classifier.classify(
                raw_text,
                current_stage=agent_input.current_stage,
                current_visit_status=agent_input.current_visit_status,
                preferred_language=lang,
                appliance_type=agent_input.appliance_type,
                conversation_context=agent_input.conversation_context,
            )
            return CustomerIntentClassification.model_validate(classification)
        except Exception as exc:
            logger.warning(
                "Primary intent classifier '%s' failed (%s); engaging safe fallback.",
                getattr(classifier, "classifier_name", type(classifier).__name__),
                type(exc).__name__,
            )
            return self._fallback_on_error.classify(
                raw_text,
                current_stage=agent_input.current_stage,
                current_visit_status=agent_input.current_visit_status,
                preferred_language=lang,
                appliance_type=agent_input.appliance_type,
                conversation_context=agent_input.conversation_context,
            )

    def _merge_safety_assessment(
        self,
        raw_text: str,
        classification: CustomerIntentClassification,
    ) -> SafetyAssessment:
        """Cross-validate LLM safety output with deterministic safety-net checks."""
        fallback_safety = assess_safety_fallback(raw_text, config=self._config)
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
                >= self._config.safety_min_confidence
            )
        )
        if not is_hazard:
            return SafetyAssessment()

        policy = self._config.safety_policy
        urgency = llm_safety.urgency_level
        if _URGENCY_RANK[fallback_safety.urgency_level] > _URGENCY_RANK[urgency]:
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

    def _handle_natural_language(
        self,
        *,
        raw_text: str,
        agent_input: CallingAgentInput,
        lang: str,
    ) -> CallingAgentResult:
        """Apply deterministic business policy over validated dynamic intent output."""
        stage = agent_input.current_stage
        visit_status = agent_input.current_visit_status
        classification = self._classify_message(raw_text, agent_input, lang)
        reply_lang = normalize_language(classification.language or lang)

        # ------------------------------------------------------------------
        # Policy 1: Urgent Safety Hazard (bypasses confirmation at ANY stage)
        # ------------------------------------------------------------------
        safety = self._merge_safety_assessment(raw_text, classification)
        if safety.is_safety_hazard:
            classification = classification.model_copy(
                update={
                    "safety": safety,
                    "requires_urgent_human": True,
                }
            )
            return CallingAgentResult(
                response_type=CallResponseType.OTHER,
                reply_message=_SAFETY_ESCALATION_REPLIES[reply_lang],
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.ESCALATED,
                next_action=CallNextAction.ESCALATE_URGENT_SAFETY,
                target_visit_status=None,
                should_release_slot=False,
                requires_human=True,
                urgency_level=safety.urgency_level,
                safety_flags=list(safety.hazard_types),
                intent_classification=classification,
                reason=(
                    f"Urgent appliance safety concern detected ({', '.join(safety.hazard_types)}); "
                    "bypassing confirmation flow for immediate human specialist review."
                ),
            )

        # ------------------------------------------------------------------
        # Policy 2: Do Not Call (explicit opt-out vs uncertain clarification)
        # ------------------------------------------------------------------
        if classification.intent == CustomerIntent.DO_NOT_CALL:
            dnc_explicit = bool(classification.extracted_entities.get("dnc_explicit", True))
            if (
                dnc_explicit
                and not classification.requires_clarification
                and classification.confidence >= self._config.dnc_min_confidence
            ):
                return CallingAgentResult(
                    response_type=CallResponseType.DO_NOT_CALL,
                    reply_message=_DO_NOT_CALL_REPLIES[reply_lang],
                    language=reply_lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=CallStage.DO_NOT_CALL,
                    next_action=CallNextAction.END_CALL_DO_NOT_CALL,
                    target_visit_status=None,
                    should_mark_do_not_call=True,
                    intent_classification=classification,
                    reason=(
                        "Customer explicitly opted out of automated calls "
                        f"(confidence={classification.confidence:.2f}, do_not_call=True)."
                    ),
                )

            clarify_msg = (
                classification.clarification_question
                or SafeFallbackIntentClassifier._dnc_clarification_prompt(reply_lang)
            )
            return CallingAgentResult(
                response_type=CallResponseType.OTHER,
                reply_message=clarify_msg,
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=stage,
                next_action=CallNextAction.WAIT_FOR_CUSTOMER,
                target_visit_status=None,
                requires_clarification=True,
                intent_classification=classification,
                reason=(
                    "Uncertain Do-Not-Call phrasing; requesting explicit opt-out "
                    "confirmation without silently ignoring or guessing."
                ),
            )

        # ------------------------------------------------------------------
        # Policy 3: Insufficient Confidence / Ambiguous Intent -> Clarify
        # ------------------------------------------------------------------
        is_low_confidence = classification.confidence < self._config.intent_min_confidence
        if classification.intent == CustomerIntent.AMBIGUOUS or is_low_confidence:
            clarify_msg = (
                classification.clarification_question
                or SafeFallbackIntentClassifier._general_clarification_prompt(reply_lang)
            )
            return CallingAgentResult(
                response_type=CallResponseType.OTHER,
                reply_message=clarify_msg,
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=stage,
                next_action=CallNextAction.WAIT_FOR_CUSTOMER,
                target_visit_status=None,
                requires_clarification=True,
                intent_classification=classification,
                reason=(
                    f"Intent confidence insufficient ({classification.confidence:.2f} < "
                    f"{self._config.intent_min_confidence:.2f}) or ambiguous; "
                    "requesting clarification without changing appointment."
                ),
            )

        # ------------------------------------------------------------------
        # Policy 4: Service / Pricing Question -> Grounded RAG
        # ------------------------------------------------------------------
        if classification.intent == CustomerIntent.QUESTION:
            return CallingAgentResult(
                response_type=CallResponseType.CUSTOMER_QUESTION,
                reply_message=_UNKNOWN_QUESTION_REPLIES[reply_lang],
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.RAG_QUESTION_ROUTED,
                next_action=CallNextAction.ROUTE_TO_RAG_QA,
                target_visit_status=None,
                requires_rag=True,
                intent_classification=classification,
                reason="Customer asked a service/pricing question; routed to grounded RAG.",
            )

        # Extract any structured slot preference (LLM-provided or fallback parser).
        slot_pref = classification.slot_preference or extract_slot_preference_from_text(
            raw_text,
            reference_date=self._reference_date,
        )
        post_confirmation = (
            visit_status == VisitStatus.CONFIRMED or stage == CallStage.DETAIL_COLLECTION
        )

        # ------------------------------------------------------------------
        # Defensive Negated-Cancellation Guard (Both Pending & Confirmed)
        # ------------------------------------------------------------------
        if classification.intent == CustomerIntent.CANCELLATION and is_negated_cancellation(
            raw_text
        ):
            clarify_msg = (
                classification.clarification_question
                or SafeFallbackIntentClassifier._negated_cancel_clarification_prompt(reply_lang)
            )
            return CallingAgentResult(
                response_type=CallResponseType.OTHER,
                reply_message=clarify_msg,
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=stage,
                next_action=CallNextAction.WAIT_FOR_CUSTOMER,
                target_visit_status=None,
                should_release_slot=False,
                requires_clarification=True,
                intent_classification=classification,
                reason=(
                    "Refused to cancel because customer negated cancellation; "
                    "preserving appointment and requesting clarification."
                ),
            )

        # ------------------------------------------------------------------
        # Policy 5: Post-Confirmation Change of Mind / Cancellation / Reschedule
        # ------------------------------------------------------------------
        if post_confirmation:
            if classification.intent == CustomerIntent.CANCELLATION:
                return CallingAgentResult(
                    response_type=CallResponseType.CANCELLATION,
                    reply_message=_CANCEL_REPLIES[reply_lang],
                    language=reply_lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=CallStage.CANCELLED,
                    next_action=CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION,
                    target_visit_status=VisitStatus.CANCELLED,
                    should_release_slot=True,
                    requires_reconsideration=True,
                    intent_classification=classification,
                    reason=(
                        "Customer cancelled after prior confirmation; preserving audit trail "
                        "and releasing slot."
                    ),
                )
            if classification.intent in {
                CustomerIntent.CHANGE_OF_MIND,
                CustomerIntent.RESCHEDULING,
            }:
                return CallingAgentResult(
                    response_type=CallResponseType.RESCHEDULING,
                    reply_message=_RECONSIDER_RESCHEDULE_REPLIES[reply_lang],
                    language=reply_lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=CallStage.AWAITING_RESCHEDULE_TIME,
                    next_action=CallNextAction.COLLECT_RESCHEDULE_PREFERENCE,
                    target_visit_status=VisitStatus.RESCHEDULE_REQUESTED,
                    should_release_slot=False,
                    requires_reconsideration=True,
                    slot_preference=slot_pref,
                    intent_classification=classification,
                    reason=(
                        "Customer changed mind or became unavailable after confirmation; "
                        "flagged for reconsideration and routed to rescheduling while "
                        "preserving original slot."
                    ),
                )

        # ------------------------------------------------------------------
        # Policy 6: Cancellation
        # ------------------------------------------------------------------
        if classification.intent == CustomerIntent.CANCELLATION:
            return CallingAgentResult(
                response_type=CallResponseType.CANCELLATION,
                reply_message=_CANCEL_REPLIES[reply_lang],
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.CANCELLED,
                next_action=CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION,
                target_visit_status=VisitStatus.CANCELLED,
                should_release_slot=True,
                intent_classification=classification,
                reason="Customer requested cancellation in natural language.",
            )

        # ------------------------------------------------------------------
        # Policy 7: Rescheduling / Natural-Language Slot Requests / Change of Mind
        # ------------------------------------------------------------------
        if classification.intent in {
            CustomerIntent.RESCHEDULING,
            CustomerIntent.CHANGE_OF_MIND,
        }:
            has_unrecognized_date = bool(
                slot_pref is not None and slot_pref.relative_date == "unrecognized_date"
            )
            if (
                slot_pref is not None
                and (slot_pref.is_ambiguous or has_unrecognized_date)
                and (classification.requires_clarification or has_unrecognized_date)
            ):
                clarify_msg = (
                    classification.clarification_question
                    or SafeFallbackIntentClassifier._time_clarification_prompt(reply_lang)
                )
                return CallingAgentResult(
                    response_type=CallResponseType.RESCHEDULING,
                    reply_message=clarify_msg,
                    language=reply_lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=CallStage.AWAITING_RESCHEDULE_TIME,
                    next_action=CallNextAction.WAIT_FOR_CUSTOMER,
                    target_visit_status=(
                        None
                        if stage == CallStage.AWAITING_RESCHEDULE_TIME
                        else VisitStatus.RESCHEDULE_REQUESTED
                    ),
                    should_release_slot=False,
                    requires_clarification=True,
                    slot_preference=slot_pref,
                    intent_classification=classification,
                    reason=(
                        "Customer requested rescheduling with an ambiguous or unrecognized "
                        "date/time preference; asking for a clearer date/time before "
                        "changing any slot."
                    ),
                )

            in_reschedule_followup = stage == CallStage.AWAITING_RESCHEDULE_TIME
            has_slot_pref = slot_pref is not None and slot_pref.has_any_constraint()
            reply = (
                _RESCHEDULE_TIME_ACK_REPLIES[reply_lang]
                if (in_reschedule_followup or has_slot_pref)
                else _RESCHEDULE_REPLIES[reply_lang]
            )
            return CallingAgentResult(
                response_type=CallResponseType.RESCHEDULING,
                reply_message=reply,
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.AWAITING_RESCHEDULE_TIME,
                next_action=CallNextAction.COLLECT_RESCHEDULE_PREFERENCE,
                target_visit_status=(
                    None if in_reschedule_followup else VisitStatus.RESCHEDULE_REQUESTED
                ),
                should_release_slot=False,
                slot_preference=slot_pref,
                intent_classification=classification,
                reason=(
                    "Captured customer's natural-language reschedule slot preference "
                    "for database availability matching."
                    if has_slot_pref
                    else "Customer requested rescheduling in natural language."
                ),
            )

        # ------------------------------------------------------------------
        # Policy 8: Affirmative Confirmation (Negation Guard Enforced!)
        # ------------------------------------------------------------------
        if classification.intent == CustomerIntent.CONFIRMATION:
            if classification.has_negation or classification.polarity == IntentPolarity.NEGATIVE:
                clarify_msg = (
                    classification.clarification_question
                    or SafeFallbackIntentClassifier._general_clarification_prompt(reply_lang)
                )
                return CallingAgentResult(
                    response_type=CallResponseType.OTHER,
                    reply_message=clarify_msg,
                    language=reply_lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=stage,
                    next_action=CallNextAction.WAIT_FOR_CUSTOMER,
                    target_visit_status=None,
                    requires_clarification=True,
                    intent_classification=classification,
                    reason=(
                        "Refused to confirm because negation/negative polarity was detected; "
                        "requesting explicit clarification."
                    ),
                )
            return CallingAgentResult(
                response_type=CallResponseType.CONFIRMATION,
                reply_message=_CONFIRM_REPLIES[reply_lang],
                language=reply_lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.DETAIL_COLLECTION,
                next_action=CallNextAction.PROCEED_TO_DETAIL_COLLECTION,
                target_visit_status=VisitStatus.CONFIRMED,
                should_release_slot=False,
                intent_classification=classification,
                reason="Customer confirmed visit in natural language.",
            )

        # ------------------------------------------------------------------
        # Policy 9: Fallback OTHER -> Repeat menu options safely
        # ------------------------------------------------------------------
        return CallingAgentResult(
            response_type=CallResponseType.OTHER,
            reply_message=self.build_other_reply(reply_lang),
            language=reply_lang,
            pressed_key=None,
            raw_input=raw_text,
            previous_stage=stage,
            next_stage=stage,
            next_action=CallNextAction.WAIT_FOR_CUSTOMER,
            target_visit_status=None,
            intent_classification=classification,
            reason="Recorded unrecognized natural-language input and repeated menu choices.",
        )


def calling_agent_node(
    state: dict[str, Any],
    *,
    agent: CallingAgent | None = None,
) -> dict[str, Any]:
    """LangGraph-compatible node entrypoint wrapping `CallingAgent.handle_input`."""
    active_agent = agent or CallingAgent()
    agent_input = CallingAgentInput.model_validate(state)
    result = active_agent.handle_input(agent_input)
    return {
        "calling_result": result.model_dump(mode="python"),
        "current_stage": result.next_stage,
        "next_action": result.next_action,
        "reply_message": result.reply_message,
        "requires_rag": result.requires_rag,
        "requires_reconsideration": result.requires_reconsideration,
        "requires_human": result.requires_human,
        "safety_flags": result.safety_flags,
        "should_release_slot": result.should_release_slot,
        "should_mark_do_not_call": result.should_mark_do_not_call,
    }

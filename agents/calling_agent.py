"""Calling Agent for Shramii Voice AI.

Handles deterministic IVR keypad menus, natural-language customer intent
classification (do-not-call, unknown questions, post-confirmation change of
mind), multilingual replies (English, Hindi, Hinglish), and conversation-stage
transitions. Designed to be stateless and callable as an independent LangGraph
node in Phase 7.
"""

from __future__ import annotations

import re
from typing import Any

from agents.schemas.calling import (
    CallingAgentInput,
    CallingAgentResult,
    CallNextAction,
    CallStage,
)
from database.enums import CallResponseType, PreferredLanguage, VisitStatus, normalize_language

# ---------------------------------------------------------------------------
# Multilingual Prompt Templates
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


# ---------------------------------------------------------------------------
# Natural-Language Detection Patterns (Deterministic, No LLM Hallucination)
# ---------------------------------------------------------------------------

_KEYPAD_ONLY_PATTERN = re.compile(
    r"^(?:press\s+|option\s+|key\s+|number\s+)?([0-9*#])$",
    re.IGNORECASE,
)

_DO_NOT_CALL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdo\s+not\s+call\b", re.IGNORECASE),
    re.compile(r"\bdon'?t\s+call\b", re.IGNORECASE),
    re.compile(r"\bdont\s+call\b", re.IGNORECASE),
    re.compile(r"\bstop\s+calling\b", re.IGNORECASE),
    re.compile(r"\bnever\s+call\b", re.IGNORECASE),
    re.compile(r"\bno\s+more\s+calls?\b", re.IGNORECASE),
    re.compile(r"\bremove\s+my\s+number\b", re.IGNORECASE),
    re.compile(r"\bopt\s*out\b", re.IGNORECASE),
    re.compile(r"\bunsubscribe\b", re.IGNORECASE),
    re.compile(r"\bdnd\b", re.IGNORECASE),
    re.compile(r"\bcall\s+mat\b", re.IGNORECASE),
    re.compile(r"\bmat\s+call\b", re.IGNORECASE),
    re.compile(r"कॉल\s*मत|फोन\s*मत"),
)

_RECONSIDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:will|won'?t|wont|not)\s+be\s+(?:at\s+)?home\b", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:at\s+)?home\b", re.IGNORECASE),
    re.compile(r"\b(?:won'?t|wont|not)\s+be\s+available\b", re.IGNORECASE),
    re.compile(r"\bchange(?:d)?\s+my\s+mind\b", re.IGNORECASE),
    re.compile(r"\bcan(?:'?t|not)\s+make\s+it\b", re.IGNORECASE),
    re.compile(r"\bbusy\s+tomorrow\b", re.IGNORECASE),
    re.compile(r"\bout\s+of\s+town\b", re.IGNORECASE),
    re.compile(r"\bactually\b.*\b(?:not|no|can'?t|won'?t|busy|leave|away)\b", re.IGNORECASE),
    re.compile(r"\bghar\s+(?:par|pe)\s+nahi\b", re.IGNORECASE),
    re.compile(r"घर\s*पर\s*नहीं"),
)

_QUESTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\?"),
    re.compile(r"\bhow\s+much\b", re.IGNORECASE),
    re.compile(r"\b(?:cost|price|pricing|charges?|fee|fees|estimate|quote)\b", re.IGNORECASE),
    re.compile(r"\b(?:warranty|guarantee|spare\s+parts?|visiting\s+charge)\b", re.IGNORECASE),
    re.compile(r"\b(?:kitna|kharcha|paisa|rate)\b", re.IGNORECASE),
    re.compile(r"कितना|खर्च|चार्ज"),
)

_CANCEL_NL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcancel\b", re.IGNORECASE),
    re.compile(r"\bdon'?t\s+need\s+(?:the\s+)?(?:visit|repair|service)\b", re.IGNORECASE),
    re.compile(r"\bradd\b", re.IGNORECASE),
    re.compile(r"रद्द"),
)

_RESCHEDULE_NL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\breschedule\b", re.IGNORECASE),
    re.compile(r"\bpostpone\b", re.IGNORECASE),
    re.compile(r"\banother\s+(?:day|time|slot)\b", re.IGNORECASE),
    re.compile(r"\bdifferent\s+(?:day|time|slot)\b", re.IGNORECASE),
    re.compile(r"\bchange\s+(?:the\s+)?(?:date|time|slot|appointment)\b", re.IGNORECASE),
    re.compile(r"\bshift\s+(?:the\s+)?(?:visit|appointment|time)\b", re.IGNORECASE),
    re.compile(r"रीशेड्यूल|समय\s*बदल"),
)

_CONFIRM_NL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bconfirm(?:ed)?\b", re.IGNORECASE),
    re.compile(r"^(?:yes|yeah|yep|ok|okay|sure|haan|ha|theek\s+hai)\b", re.IGNORECASE),
    re.compile(r"पुष्टि|हाँ"),
)


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    """Return True if any regex pattern matches `text`."""
    return any(pattern.search(text) for pattern in patterns)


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
    """Stateless, deterministic Calling Agent for appointment confirmation calls."""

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
        """Interpret keypad, no-answer, or natural-language input deterministically."""
        lang = normalize_language(agent_input.language)
        stage = agent_input.current_stage
        raw_text = (agent_input.raw_input or "").strip()

        # 1. No-answer event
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

        # 2. Deterministic keypad menu handling (no LLM call)
        keypad_key = _extract_keypad_key(agent_input.pressed_key, raw_text)
        if keypad_key is not None:
            return self._handle_keypad(
                keypad_key=keypad_key,
                raw_text=raw_text or keypad_key,
                stage=stage,
                lang=lang,
            )

        # 3. Natural-language handling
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

        return self._handle_natural_language(
            raw_text=raw_text,
            stage=stage,
            visit_status=agent_input.current_visit_status,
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

    def _handle_natural_language(
        self,
        *,
        raw_text: str,
        stage: CallStage,
        visit_status: VisitStatus,
        lang: str,
    ) -> CallingAgentResult:
        """Classify natural-language responses deterministically without fabricating prices."""
        # Priority 1: Do-not-call request (always respected regardless of stage)
        if _matches_any(raw_text, _DO_NOT_CALL_PATTERNS):
            return CallingAgentResult(
                response_type=CallResponseType.DO_NOT_CALL,
                reply_message=_DO_NOT_CALL_REPLIES[lang],
                language=lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.DO_NOT_CALL,
                next_action=CallNextAction.END_CALL_DO_NOT_CALL,
                target_visit_status=None,
                should_mark_do_not_call=True,
                reason="Customer opted out of future automated calls (do_not_call=True).",
            )

        # Priority 2: Post-confirmation change of mind
        post_confirmation = (
            visit_status == VisitStatus.CONFIRMED or stage == CallStage.DETAIL_COLLECTION
        )
        if post_confirmation:
            if _matches_any(raw_text, _CANCEL_NL_PATTERNS):
                return CallingAgentResult(
                    response_type=CallResponseType.CANCELLATION,
                    reply_message=_CANCEL_REPLIES[lang],
                    language=lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=CallStage.CANCELLED,
                    next_action=CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION,
                    target_visit_status=VisitStatus.CANCELLED,
                    should_release_slot=True,
                    requires_reconsideration=True,
                    reason=(
                        "Customer cancelled after prior confirmation; preserving audit trail "
                        "and releasing slot."
                    ),
                )
            if _matches_any(raw_text, _RECONSIDER_PATTERNS) or _matches_any(
                raw_text, _RESCHEDULE_NL_PATTERNS
            ):
                return CallingAgentResult(
                    response_type=CallResponseType.RESCHEDULING,
                    reply_message=_RECONSIDER_RESCHEDULE_REPLIES[lang],
                    language=lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=CallStage.AWAITING_RESCHEDULE_TIME,
                    next_action=CallNextAction.COLLECT_RESCHEDULE_PREFERENCE,
                    target_visit_status=VisitStatus.RESCHEDULE_REQUESTED,
                    should_release_slot=False,
                    requires_reconsideration=True,
                    reason=(
                        "Customer changed mind after confirmation; flagged for reconsideration "
                        "and routed to rescheduling while preserving original slot."
                    ),
                )

        # Priority 3: Unknown customer question (e.g., repair cost/pricing -> RAG workflow)
        if _matches_any(raw_text, _QUESTION_PATTERNS):
            return CallingAgentResult(
                response_type=CallResponseType.CUSTOMER_QUESTION,
                reply_message=_UNKNOWN_QUESTION_REPLIES[lang],
                language=lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.RAG_QUESTION_ROUTED,
                next_action=CallNextAction.ROUTE_TO_RAG_QA,
                target_visit_status=None,
                requires_rag=True,
                reason="Customer asked an external service/pricing question; routed to RAG.",
            )

        # Priority 4: Preferred reschedule time follow-up
        if stage == CallStage.AWAITING_RESCHEDULE_TIME:
            if _matches_any(raw_text, _CANCEL_NL_PATTERNS):
                return CallingAgentResult(
                    response_type=CallResponseType.CANCELLATION,
                    reply_message=_CANCEL_REPLIES[lang],
                    language=lang,
                    pressed_key=None,
                    raw_input=raw_text,
                    previous_stage=stage,
                    next_stage=CallStage.CANCELLED,
                    next_action=CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION,
                    target_visit_status=VisitStatus.CANCELLED,
                    should_release_slot=True,
                    reason="Customer chose to cancel during rescheduling.",
                )
            return CallingAgentResult(
                response_type=CallResponseType.RESCHEDULING,
                reply_message=_RESCHEDULE_TIME_ACK_REPLIES[lang],
                language=lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.AWAITING_RESCHEDULE_TIME,
                next_action=CallNextAction.COLLECT_RESCHEDULE_PREFERENCE,
                target_visit_status=None,
                should_release_slot=False,
                reason="Captured customer's preferred reschedule date/time text.",
            )

        # Priority 5: Direct natural-language cancel / reschedule / confirm intents
        if _matches_any(raw_text, _CANCEL_NL_PATTERNS):
            return CallingAgentResult(
                response_type=CallResponseType.CANCELLATION,
                reply_message=_CANCEL_REPLIES[lang],
                language=lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.CANCELLED,
                next_action=CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION,
                target_visit_status=VisitStatus.CANCELLED,
                should_release_slot=True,
                reason="Customer requested cancellation in natural language.",
            )

        if _matches_any(raw_text, _RESCHEDULE_NL_PATTERNS) or _matches_any(
            raw_text, _RECONSIDER_PATTERNS
        ):
            return CallingAgentResult(
                response_type=CallResponseType.RESCHEDULING,
                reply_message=_RESCHEDULE_REPLIES[lang],
                language=lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.AWAITING_RESCHEDULE_TIME,
                next_action=CallNextAction.COLLECT_RESCHEDULE_PREFERENCE,
                target_visit_status=VisitStatus.RESCHEDULE_REQUESTED,
                should_release_slot=False,
                reason="Customer requested rescheduling in natural language.",
            )

        if _matches_any(raw_text, _CONFIRM_NL_PATTERNS):
            return CallingAgentResult(
                response_type=CallResponseType.CONFIRMATION,
                reply_message=_CONFIRM_REPLIES[lang],
                language=lang,
                pressed_key=None,
                raw_input=raw_text,
                previous_stage=stage,
                next_stage=CallStage.DETAIL_COLLECTION,
                next_action=CallNextAction.PROCEED_TO_DETAIL_COLLECTION,
                target_visit_status=VisitStatus.CONFIRMED,
                should_release_slot=False,
                reason="Customer confirmed visit in natural language.",
            )

        # Fallback: record as OTHER and repeat menu choices
        return CallingAgentResult(
            response_type=CallResponseType.OTHER,
            reply_message=self.build_other_reply(lang),
            language=lang,
            pressed_key=None,
            raw_input=raw_text,
            previous_stage=stage,
            next_stage=stage,
            next_action=CallNextAction.WAIT_FOR_CUSTOMER,
            target_visit_status=None,
            reason="Recorded unrecognized natural-language input and repeated menu choices.",
        )


def calling_agent_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph-compatible node entrypoint wrapping `CallingAgent.handle_input`."""
    agent = CallingAgent()
    agent_input = CallingAgentInput.model_validate(state)
    result = agent.handle_input(agent_input)
    return {
        "calling_result": result.model_dump(mode="python"),
        "current_stage": result.next_stage,
        "next_action": result.next_action,
        "reply_message": result.reply_message,
        "requires_rag": result.requires_rag,
        "requires_reconsideration": result.requires_reconsideration,
        "should_release_slot": result.should_release_slot,
        "should_mark_do_not_call": result.should_mark_do_not_call,
    }

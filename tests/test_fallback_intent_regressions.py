"""Targeted regression tests for offline SafeFallbackIntentClassifier and LLM date injection.

Covers all critical defect fixes without requiring live Groq credentials:
1. False Do-Not-Call prevention on ordinary negated statements containing "call",
   while preserving explicit DNC opt-outs in English, Hindi, and Hinglish.
2. Negated cancellation prevention across both pending and confirmed visits,
   guaranteeing zero accidental cancellations or slot releases, while preserving
   explicit cancellations.
3. Dynamic current-date and weekday injection in `GroqIntentClassifier.classify()`
   using the configured business timezone (`Asia/Kolkata`), plus offline weekday,
   explicit-date, and unrecognized-date handling (never silently mapping an
   unrecognized date back to the original appointment date).
4. Expanded conservative safety fallback ("Something is burning.", "The wire is
   melting.", "The plug is melting.") with local denial handling ("There is no
   smoke and no burning smell.") and preserved protection for mixed/ambiguous
   hazard descriptions, plus Groq-failure resilience.

All PostgreSQL mutations run inside rolled-back savepoint transactions and all
MongoDB documents created for synthetic test customers are cleaned up on teardown.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from typing import Any
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session

from agents.calling_agent import CallingAgent
from agents.intent_classifier import (
    GroqIntentClassifier,
    RawIntentLLMOutput,
    RawSlotPreferenceOutput,
    SafeFallbackIntentClassifier,
    assess_safety_fallback,
    extract_slot_preference_from_text,
)
from agents.schemas.calling import (
    CallingAgentInput,
    CallNextAction,
    CallStage,
    CustomerIntent,
    CustomerIntentClassification,
    IntentPolarity,
    SlotPreferenceEntities,
)
from agents.schemas.decision import DecisionNextAction, EscalationCategory
from database.connection import get_engine
from database.enums import (
    CallResponseType,
    PreferredLanguage,
    UrgencyLevel,
    VisitStatus,
)
from database.init_db import initialize_databases
from database.models import Customer, Technician, TechnicianSlot, Visit
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
)
from graph.checkpointer import create_in_memory_checkpointer
from graph.runner import WorkflowRunner
from graph.state import HumanReviewStatus, InteractionStatus
from services import call_service as call_service_module
from services.call_service import CallService, CustomerDoNotCallError
from services.decision_service import DecisionService
from services.detail_service import DetailService
from services.scheduler import (
    UnrecognizedDateError,
    create_technician_slot,
    match_available_slots_for_preference,
    reserve_slot,
    resolve_requested_date,
)
from tests.test_detail_agent import FakeDetailExtractor

REG_TEST_DATE = date(2029, 11, 20)


def _unique_phone(prefix: str = "+9193") -> str:
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


class _StubRunnable:
    """Offline LangChain runnable capturing prompts and returning controlled outputs."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self.invocations: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> Any:
        self.invocations.append(messages)
        if isinstance(self._response, Exception):
            raise self._response
        if callable(self._response):
            return self._response(messages)
        return self._response


class _StaticClassifier:
    """Stub classifier returning a fixed classification to test CallingAgent guards."""

    def __init__(self, output: CustomerIntentClassification) -> None:
        self._output = output

    @property
    def classifier_name(self) -> str:
        return "stub:static"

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
        return self._output


@pytest.fixture(scope="module", autouse=True)
def ensure_databases_ready() -> None:
    initialize_databases()


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    engine = get_engine()
    connection = engine.connect()
    outer_tx = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        outer_tx.rollback()
        connection.close()


@pytest.fixture()
def tracked_mongo_cids() -> Generator[set[int], None, None]:
    cids: set[int] = set()
    try:
        yield cids
    finally:
        if cids:
            id_list = list(cids)
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": id_list}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": id_list}})
            get_agent_decision_logs_collection().delete_many({"customer_id": {"$in": id_list}})


def _make_visit(
    session: Session,
    mongo_cids: set[int],
    *,
    customer_name: str = "Regression Test Customer",
    language: str = PreferredLanguage.ENGLISH.value,
    slot_date: date = REG_TEST_DATE,
    start_t: time = time(9, 0),
    end_t: time = time(10, 30),
    status: VisitStatus = VisitStatus.PENDING_CONFIRMATION,
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    cust = Customer(
        full_name=customer_name,
        phone=_unique_phone(),
        preferred_language=language,
        do_not_call=False,
    )
    tech = Technician(
        full_name="Regression Tech",
        phone=_unique_phone(),
        specialization="Refrigerators and Washing Machines",
        is_active=True,
    )
    session.add_all([cust, tech])
    session.commit()
    mongo_cids.add(cust.id)

    slot = create_technician_slot(tech.id, slot_date, start_t, end_t, session=session)
    visit = Visit(
        customer_id=cust.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        problem_description="Initial issue report",
        service_address="42 Indiranagar, Bengaluru",
        address_landmark="Near Metro Station",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    if status != VisitStatus.PENDING_CONFIRMATION:
        visit.status = status
        session.commit()
    session.refresh(visit)
    session.refresh(slot)
    return cust, tech, slot, visit


# ---------------------------------------------------------------------------
# 1. CRITICAL: False Do-Not-Call Prevention & Explicit DNC Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "I did not get your call.",
        "I can't hear you on this call.",
        "I didn't receive your call.",
        "Please don't cancel my visit.",
        "Your call did not connect earlier.",
    ],
)
def test_fallback_does_not_falsely_trigger_dnc_on_ordinary_negated_call_messages(
    message: str,
) -> None:
    """Ordinary negation + 'call' must never trigger DO_NOT_CALL in offline or error fallback."""
    for conservative in (False, True):
        clf = SafeFallbackIntentClassifier(conservative_on_model_error=conservative)
        result = clf.classify(
            message,
            current_stage=CallStage.AWAITING_MENU_CHOICE,
            current_visit_status=VisitStatus.PENDING_CONFIRMATION,
            preferred_language="en",
        )
        assert result.intent != CustomerIntent.DO_NOT_CALL, (
            f"False DNC triggered for '{message}' (conservative={conservative})"
        )
        assert result.extracted_entities.get("dnc_explicit") is not True


@pytest.mark.parametrize(
    ("message", "preferred_lang"),
    [
        ("Please don't call me again.", "en"),
        ("Stop contacting me.", "en"),
        ("मुझे दोबारा कॉल न करें।", "hi"),
        ("Aage se call mat karna.", "hinglish"),
        ("Please remove my number from your calling list.", "en"),
    ],
)
def test_fallback_preserves_explicit_dnc_in_english_hindi_and_hinglish(
    message: str,
    preferred_lang: str,
) -> None:
    """Explicit opt-out phrases must still trigger DO_NOT_CALL with dnc_explicit=True."""
    for conservative in (False, True):
        clf = SafeFallbackIntentClassifier(conservative_on_model_error=conservative)
        result = clf.classify(
            message,
            current_stage=CallStage.AWAITING_MENU_CHOICE,
            current_visit_status=VisitStatus.PENDING_CONFIRMATION,
            preferred_language=preferred_lang,
        )
        assert result.intent == CustomerIntent.DO_NOT_CALL
        assert result.extracted_entities.get("dnc_explicit") is True
        assert result.requires_clarification is False


def test_false_dnc_messages_never_persist_dnc_or_block_future_calls_in_workflow(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """End-to-end: negated ordinary 'call' statements never persist do_not_call in PostgreSQL."""
    false_dnc_messages = (
        "I did not get your call.",
        "I can't hear you on this call.",
        "I didn't receive your call.",
    )
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    for idx, msg in enumerate(false_dnc_messages):
        cust, _, slot, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"No False DNC {idx}",
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        started = runner.start_workflow(cust.id, visit.id, service_date=REG_TEST_DATE)
        out = runner.submit_customer_message(started.thread_id, msg)

        assert out.interaction_status == InteractionStatus.AWAITING_CUSTOMER
        assert out.next_action != DecisionNextAction.STOP_AUTOMATED_OUTREACH.value
        db_session.refresh(cust)
        db_session.refresh(visit)
        db_session.refresh(slot)
        assert cust.do_not_call is False
        assert visit.status == VisitStatus.PENDING_CONFIRMATION
        assert visit.slot_id == slot.id
        assert slot.is_available is False

        # Customer must still be callable afterward.
        call_outcome = CallService().start_call(cust.id, visit.id, session=db_session)
        assert call_outcome.do_not_call is False


def test_explicit_dnc_still_persists_and_blocks_future_calls_en_and_hi(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """End-to-end: explicit EN & HI opt-outs still persist do_not_call=True and block calls."""
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    for idx, (msg, lang) in enumerate(
        (
            ("Please don't call me again.", PreferredLanguage.ENGLISH.value),
            ("Stop contacting me.", PreferredLanguage.ENGLISH.value),
            ("मुझे दोबारा कॉल न करें।", PreferredLanguage.HINDI.value),
        )
    ):
        cust, _, slot, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"Explicit DNC {idx}",
            language=lang,
            slot_date=date(2029, 11, 21),
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        started = runner.start_workflow(
            cust.id, visit.id, service_date=date(2029, 11, 21)
        )
        out = runner.submit_customer_message(started.thread_id, msg)

        assert out.interaction_status == InteractionStatus.COMPLETED
        assert out.next_action == DecisionNextAction.STOP_AUTOMATED_OUTREACH.value
        assert out.requires_human is False
        assert out.human_review_status == HumanReviewStatus.NOT_REQUIRED

        db_session.refresh(cust)
        db_session.refresh(visit)
        assert cust.do_not_call is True
        assert visit.slot_id == slot.id

        with pytest.raises(CustomerDoNotCallError):
            CallService().start_call(cust.id, visit.id, session=db_session)


# ---------------------------------------------------------------------------
# 2. CRITICAL: Negated Cancellation Prevention (Pending & Confirmed States)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "preferred_lang"),
    [
        ("Please don't cancel my visit.", "en"),
        ("Don't cancel the appointment.", "en"),
        ("Cancel mat karo.", "hinglish"),
        ("मुझे मेरी बुकिंग रद्द नहीं करनी है।", "hi"),
    ],
)
def test_fallback_never_classifies_negated_cancellation_as_cancellation(
    message: str,
    preferred_lang: str,
) -> None:
    """Negated cancellation in EN/HI/Hinglish must NOT produce CANCELLATION."""
    clf = SafeFallbackIntentClassifier()
    for stage, visit_status in (
        (CallStage.AWAITING_MENU_CHOICE, VisitStatus.PENDING_CONFIRMATION),
        (CallStage.DETAIL_COLLECTION, VisitStatus.CONFIRMED),
    ):
        res = clf.classify(
            message,
            current_stage=stage,
            current_visit_status=visit_status,
            preferred_language=preferred_lang,
        )
        assert res.intent != CustomerIntent.CANCELLATION, (
            f"Negated cancel '{message}' falsely classified as CANCELLATION in {stage}"
        )
        assert res.intent != CustomerIntent.DO_NOT_CALL
        assert res.requires_clarification is True
        assert res.clarification_question is not None


@pytest.mark.parametrize(
    ("message", "preferred_lang"),
    [
        ("Please cancel my visit.", "en"),
        ("I want to cancel the appointment.", "en"),
        ("मेरी बुकिंग रद्द करें।", "hi"),
    ],
)
def test_fallback_preserves_explicit_cancellation(
    message: str,
    preferred_lang: str,
) -> None:
    """Explicit cancellation statements continue to classify as CANCELLATION."""
    clf = SafeFallbackIntentClassifier()
    res = clf.classify(
        message,
        current_stage=CallStage.AWAITING_MENU_CHOICE,
        current_visit_status=VisitStatus.PENDING_CONFIRMATION,
        preferred_language=preferred_lang,
    )
    assert res.intent == CustomerIntent.CANCELLATION


def test_calling_agent_defensive_guard_blocks_misclassified_negated_cancellation() -> None:
    """Even if an LLM erroneously emits CANCELLATION on 'don't cancel', CallingAgent blocks it."""
    bad_llm = _StaticClassifier(
        CustomerIntentClassification(
            intent=CustomerIntent.CANCELLATION,
            polarity=IntentPolarity.NEGATIVE,
            has_negation=True,
            confidence=0.95,
            language="en",
            reason="Erroneous LLM cancellation test output.",
        )
    )
    agent = CallingAgent(classifier=bad_llm)
    for stage, visit_status in (
        (CallStage.AWAITING_MENU_CHOICE, VisitStatus.PENDING_CONFIRMATION),
        (CallStage.DETAIL_COLLECTION, VisitStatus.CONFIRMED),
    ):
        out = agent.handle_input(
            CallingAgentInput(
                customer_id=1,
                visit_id=1,
                current_stage=stage,
                current_visit_status=visit_status,
                raw_input="Please don't cancel my visit.",
            )
        )
        assert out.response_type == CallResponseType.OTHER
        assert out.target_visit_status is None
        assert out.should_release_slot is False
        assert out.requires_clarification is True
        assert out.next_action == CallNextAction.WAIT_FOR_CUSTOMER


def test_negated_cancellation_preserves_pending_and_confirmed_visits_without_slot_release(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """End-to-end: negated cancellation never cancels or releases slots in pending OR confirmed."""
    phrases = (
        ("Please don't cancel my visit.", PreferredLanguage.ENGLISH.value),
        ("Don't cancel the appointment.", PreferredLanguage.ENGLISH.value),
        ("Cancel mat karo.", PreferredLanguage.HINGLISH.value),
        ("मुझे मेरी बुकिंग रद्द नहीं करनी है।", PreferredLanguage.HINDI.value),
    )

    # A. Pending confirmation state via WorkflowRunner
    runner = WorkflowRunner(
        detail_service=DetailService(extractor=FakeDetailExtractor({})),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    for idx, (msg, lang) in enumerate(phrases):
        cust, _, slot, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"Pending NegCancel {idx}",
            language=lang,
            slot_date=date(2029, 11, 22),
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        t = runner.start_workflow(cust.id, visit.id, service_date=date(2029, 11, 22))
        with patch.object(
            call_service_module, "release_slot", wraps=call_service_module.release_slot
        ) as spy_release:
            out = runner.submit_customer_message(t.thread_id, msg)
            assert spy_release.call_count == 0

        assert out.interaction_status == InteractionStatus.AWAITING_CUSTOMER
        db_session.refresh(visit)
        db_session.refresh(slot)
        assert visit.status == VisitStatus.PENDING_CONFIRMATION
        assert visit.slot_id == slot.id
        assert slot.is_available is False

    # B. Confirmed state (after pressing 1 -> DETAIL_COLLECTION) via BOTH CallService & Workflow
    for idx, (msg, lang) in enumerate(phrases):
        cust, _, slot, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"Confirmed NegCancel {idx}",
            language=lang,
            slot_date=date(2029, 11, 23),
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        # Direct CallService check in confirmed DETAIL_COLLECTION stage
        svc = CallService()
        s_init = svc.start_call(cust.id, visit.id, session=db_session)
        s_conf = svc.submit_keypad_response(s_init.session, "1", session=db_session)
        assert s_conf.visit_status == VisitStatus.CONFIRMED

        with patch.object(
            call_service_module, "release_slot", wraps=call_service_module.release_slot
        ) as spy_release:
            res = svc.submit_customer_message(s_conf.session, msg, session=db_session)
            assert spy_release.call_count == 0

        assert res.released_slot_id is None
        assert res.visit_status == VisitStatus.CONFIRMED
        assert res.slot_id == slot.id
        db_session.refresh(visit)
        db_session.refresh(slot)
        assert visit.status == VisitStatus.CONFIRMED
        assert visit.slot_id == slot.id
        assert slot.is_available is False

    # Also test confirmed state via WorkflowRunner (press 1 then "Please don't cancel my visit.")
    cust_wf, _, slot_wf, visit_wf = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Confirmed Workflow NegCancel",
        slot_date=date(2029, 11, 24),
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    t_wf = runner.start_workflow(cust_wf.id, visit_wf.id, service_date=date(2029, 11, 24))
    runner.submit_menu_response(t_wf.thread_id, "1")
    with patch.object(
        call_service_module, "release_slot", wraps=call_service_module.release_slot
    ) as spy_release:
        out_wf = runner.submit_customer_message(
            t_wf.thread_id, "Please don't cancel my visit."
        )
        assert spy_release.call_count == 0

    assert out_wf.visit_status == VisitStatus.CONFIRMED.value
    db_session.refresh(visit_wf)
    db_session.refresh(slot_wf)
    assert visit_wf.status == VisitStatus.CONFIRMED
    assert visit_wf.slot_id == slot_wf.id
    assert slot_wf.is_available is False


def test_explicit_natural_language_cancellation_still_cancels_and_releases_slot(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Explicit cancellation in natural language still cancels visit and frees slot."""
    # A. Direct CallService check verifies slot is released cleanly (`is_available=True`)
    cust_cs, _, slot_cs, visit_cs = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Explicit Cancel CallService",
        slot_date=date(2029, 11, 25),
        start_t=time(15, 0),
        end_t=time(16, 30),
    )
    svc = CallService()
    started_cs = svc.start_call(cust_cs.id, visit_cs.id, session=db_session)
    res_cs = svc.submit_customer_message(
        started_cs.session, "Please cancel my visit.", session=db_session
    )
    assert res_cs.visit_status == VisitStatus.CANCELLED
    assert res_cs.released_slot_id == slot_cs.id
    db_session.refresh(visit_cs)
    db_session.refresh(slot_cs)
    assert visit_cs.status == VisitStatus.CANCELLED
    assert visit_cs.slot_id is None
    assert slot_cs.is_available is True

    # B. Full WorkflowRunner check verifies cancellation + release (and optional waitlist promo)
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    for idx, msg in enumerate(
        ("Please cancel my visit.", "I want to cancel the appointment.")
    ):
        cust, _, slot, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"Explicit Cancel {idx}",
            slot_date=date(2029, 11, 25),
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        t = runner.start_workflow(cust.id, visit.id, service_date=date(2029, 11, 25))
        with patch.object(
            call_service_module, "release_slot", wraps=call_service_module.release_slot
        ) as spy_release:
            out = runner.submit_customer_message(t.thread_id, msg)
            assert spy_release.call_count == 1
        assert out.interaction_status == InteractionStatus.COMPLETED
        db_session.refresh(visit)
        db_session.refresh(slot)
        assert visit.status == VisitStatus.CANCELLED
        assert visit.slot_id is None
        # Slot is either open or immediately reallocated to a compatible waiting-list customer
        assert slot.is_available is True or out.replacement_visit_id is not None


# ---------------------------------------------------------------------------
# 3. Dynamic Current Date Injection & Offline Weekday / Explicit / Unrecognized Dates
# ---------------------------------------------------------------------------


def test_groq_intent_classifier_injects_dynamic_business_date_and_weekday() -> None:
    """GroqIntentClassifier.classify() dynamically injects Asia/Kolkata date + weekday."""
    stub = _StubRunnable(
        RawIntentLLMOutput(
            intent=CustomerIntent.RESCHEDULING,
            polarity=IntentPolarity.NEUTRAL,
            confidence=0.92,
            language="en",
            slot_preference=RawSlotPreferenceOutput(
                relative_date="specific_date",
                explicit_date_iso="2026-12-30",
                exact_time_24h="11:00",
                raw_time_expression="next Wednesday at 11 AM",
            ),
            reason="Customer asked for Wednesday at 11 AM.",
        )
    )
    clf = GroqIntentClassifier(runnable=stub, reference_date=date(2026, 12, 28))

    res1 = clf.classify(
        "Can you come on Wednesday at 11 AM?",
        current_stage=CallStage.AWAITING_MENU_CHOICE,
        current_visit_status=VisitStatus.PENDING_CONFIRMATION,
        preferred_language="en",
    )
    assert res1.slot_preference is not None
    assert res1.slot_preference.explicit_date_iso == "2026-12-30"
    assert len(stub.invocations) == 1
    sys_msg, human_msg = stub.invocations[0]
    assert "explicit_date_iso" in sys_msg.content
    assert "Current date (Asia/Kolkata): 2026-12-28 (Monday)" in human_msg.content

    # Passing a different reference_date proves the date is never hardcoded.
    clf.classify(
        "Can you come on 20 January?",
        current_stage=CallStage.AWAITING_MENU_CHOICE,
        current_visit_status=VisitStatus.PENDING_CONFIRMATION,
        preferred_language="en",
        reference_date=date(2027, 1, 15),
    )
    assert len(stub.invocations) == 2
    _, human_msg_2 = stub.invocations[1]
    assert "Current date (Asia/Kolkata): 2027-01-15 (Friday)" in human_msg_2.content


def test_offline_fallback_extracts_weekdays_and_explicit_dates_with_injected_reference() -> None:
    """Offline extractor resolves weekdays and explicit dates deterministically."""
    ref_monday = date(2026, 12, 28)  # Monday

    # Relative weekday in same week
    p_wed = extract_slot_preference_from_text(
        "Can you come on Wednesday at 11 AM?", reference_date=ref_monday
    )
    assert p_wed is not None
    assert p_wed.explicit_date_iso == "2026-12-30"
    assert p_wed.exact_time_24h == "11:00"
    assert p_wed.is_ambiguous is False

    # Same weekday wraps to next week (+7 days)
    p_mon = extract_slot_preference_from_text(
        "Can you come next Monday afternoon?", reference_date=ref_monday
    )
    assert p_mon is not None
    assert p_mon.explicit_date_iso == "2027-01-04"
    assert p_mon.time_of_day == "afternoon"
    assert p_mon.is_ambiguous is False

    # Hindi weekday
    p_hi_fri = extract_slot_preference_from_text(
        "क्या आप शुक्रवार शाम को आ सकते हैं?", reference_date=ref_monday
    )
    assert p_hi_fri is not None
    assert p_hi_fri.explicit_date_iso == "2027-01-01"
    assert p_hi_fri.time_of_day == "evening"

    # Explicit calendar date without year rolls across year boundary cleanly
    p_jan = extract_slot_preference_from_text(
        "Can you come on 5 January at 11 AM?", reference_date=ref_monday
    )
    assert p_jan is not None
    assert p_jan.explicit_date_iso == "2027-01-05"
    assert p_jan.exact_time_24h == "11:00"

    # Explicit Month-Day with year
    p_md = extract_slot_preference_from_text(
        "Move it to Jan 12, 2027 afternoon", reference_date=ref_monday
    )
    assert p_md is not None
    assert p_md.explicit_date_iso == "2027-01-12"
    assert p_md.time_of_day == "afternoon"

    # Explicit DD/MM/YYYY
    p_dmy = extract_slot_preference_from_text(
        "Please reschedule to 15/01/2027 after 3 PM", reference_date=ref_monday
    )
    assert p_dmy is not None
    assert p_dmy.explicit_date_iso == "2027-01-15"
    assert p_dmy.after_time_24h == "15:00"


def test_unrecognized_date_never_silently_maps_to_original_appointment_date(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Unrecognized/invalid dates clarify or fail closed — never match original visit date."""
    ref_date = date(2029, 11, 26)  # Monday
    orig_visit_date = date(2029, 11, 27)  # Tuesday

    cust, tech, orig_slot, visit = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Unrecognized Date Customer",
        slot_date=orig_visit_date,
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    # Create an open slot on the ORIGINAL appointment date at 11:00 AM!
    # An unrecognized date request MUST NEVER silently return this slot.
    create_technician_slot(
        tech.id, orig_visit_date, time(11, 0), time(12, 30), session=db_session
    )

    unrecognized_inputs = (
        "Can you come next week at 11 AM?",
        "Can you come on 31 February at 11 AM?",
        "Can you come on 2029-02-30 at 11 AM?",
    )

    for text in unrecognized_inputs:
        pref = extract_slot_preference_from_text(text, reference_date=ref_date)
        assert pref is not None
        assert pref.relative_date == "unrecognized_date"
        assert pref.explicit_date_iso is None
        assert pref.is_ambiguous is True

        with pytest.raises(UnrecognizedDateError):
            resolve_requested_date(
                pref, fallback_date=orig_visit_date, reference_date=ref_date
            )

        match = match_available_slots_for_preference(
            service_date=orig_visit_date,
            appliance_type=visit.appliance_type,
            slot_preference=pref,
            exclude_slot_id=orig_slot.id,
            reference_date=ref_date,
            session=db_session,
        )
        assert match.date_unresolved is True
        assert match.requested_date is None
        assert match.requested_slot_available is False
        assert match.matched_slots == []
        assert match.alternative_slots == []

    # Direct invalid explicit_date_iso or unknown relative_date also raises UnrecognizedDateError
    with pytest.raises(UnrecognizedDateError):
        resolve_requested_date(
            SlotPreferenceEntities(explicit_date_iso="2029-02-30"),
            fallback_date=orig_visit_date,
            reference_date=ref_date,
        )
    with pytest.raises(UnrecognizedDateError):
        resolve_requested_date(
            SlotPreferenceEntities(relative_date="next_month"),
            fallback_date=orig_visit_date,
            reference_date=ref_date,
        )

    # CallingAgent asks clarification instead of booking/searching the original visit date
    agent = CallingAgent(reference_date=ref_date)
    calling_res = agent.handle_input(
        CallingAgentInput(
            customer_id=cust.id,
            visit_id=visit.id,
            raw_input="Can you come on 31 February at 11 AM?",
        )
    )
    assert calling_res.requires_clarification is True
    assert calling_res.next_action == CallNextAction.WAIT_FOR_CUSTOMER
    assert calling_res.should_release_slot is False

    # And weekday slot lookup genuinely checks scheduler availability on the resolved weekday
    wed_date = date(2029, 11, 28)  # Wednesday
    wed_slot = create_technician_slot(
        tech.id, wed_date, time(11, 0), time(12, 30), session=db_session
    )
    runner = WorkflowRunner(
        call_service=CallService(agent=CallingAgent(reference_date=ref_date)),
        decision_service=DecisionService(reference_date=ref_date),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t = runner.start_workflow(cust.id, visit.id, service_date=orig_visit_date)
    out = runner.submit_customer_message(t.thread_id, "Can you come on Wednesday at 11 AM?")
    assert out.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert [s["slot_id"] for s in out.alternative_slots] == [wed_slot.id]
    assert out.alternative_slots[0]["slot_date"] == wed_date.isoformat()


# ---------------------------------------------------------------------------
# 4. Safety Fallback Coverage, Negative Safety Statements & Groq-Outage Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hazard_message",
    [
        "Something is burning.",
        "The wire is melting.",
        "The plug is melting.",
        "There is smoke coming from my washing machine.",
        "जलने की बदबू आ रही है।",
        "Bhaiya current lag raha hai.",
    ],
)
def test_safety_fallback_detects_new_and_existing_hazards_and_escalates_without_diy(
    hazard_message: str,
) -> None:
    """Burning/melting phrases and existing EN/HI/Hinglish hazards trigger CRITICAL escalation."""
    safety = assess_safety_fallback(hazard_message)
    assert safety.is_safety_hazard is True
    assert safety.urgency_level == UrgencyLevel.CRITICAL
    assert len(safety.hazard_types) >= 1

    agent = CallingAgent()
    res = agent.handle_input(
        CallingAgentInput(
            customer_id=1,
            visit_id=1,
            raw_input=hazard_message,
        )
    )
    assert res.next_action == CallNextAction.ESCALATE_URGENT_SAFETY
    assert res.requires_human is True
    assert res.urgency_level == UrgencyLevel.CRITICAL
    lowered = res.reply_message.lower()
    assert "open the panel" not in lowered
    assert "unscrew" not in lowered
    assert "repair it yourself" not in lowered


@pytest.mark.parametrize(
    "hazard_message",
    [
        "Something is burning.",
        "The wire is melting.",
        "The plug is melting.",
    ],
)
def test_new_safety_hazards_reach_urgent_human_review_interrupt_in_workflow(
    db_session: Session,
    tracked_mongo_cids: set[int],
    hazard_message: str,
) -> None:
    """End-to-end: burning/melting messages reach LangGraph urgent HITL without DIY advice."""
    cust, _, slot, visit = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Safety Melt Customer",
        slot_date=date(2029, 11, 29),
    )
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t = runner.start_workflow(cust.id, visit.id, service_date=date(2029, 11, 29))
    out = runner.submit_customer_message(t.thread_id, hazard_message)

    assert out.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert out.requires_human is True
    assert out.escalation_category == EscalationCategory.URGENT_SAFETY.value
    assert out.urgency_level == UrgencyLevel.CRITICAL.value
    assert out.interrupt_payload is not None
    assert "repair it yourself" not in out.final_response.lower()
    db_session.refresh(visit)
    assert visit.status == VisitStatus.ESCALATED
    assert visit.slot_id == slot.id


@pytest.mark.parametrize(
    "safe_denial_message",
    [
        "There is no smoke and no burning smell.",
        "There is no smoke or burning smell, just not cooling.",
        "No sparks, no overheating.",
        "Nothing is burning and the plug is not melting.",
        "Koi dhua ya jalne ki boo nahi hai.",
        "कोई धुआँ नहीं है।",
    ],
)
def test_negative_safety_denials_do_not_trigger_unnecessary_escalation(
    safe_denial_message: str,
) -> None:
    """Clear explicit denials of safety hazards avoid unnecessary urgent escalation."""
    safety = assess_safety_fallback(safe_denial_message)
    assert safety.is_safety_hazard is False
    assert safety.hazard_types == []

    agent = CallingAgent()
    res = agent.handle_input(
        CallingAgentInput(
            customer_id=1,
            visit_id=1,
            raw_input=safe_denial_message,
        )
    )
    assert res.next_action != CallNextAction.ESCALATE_URGENT_SAFETY
    assert res.requires_human is False


@pytest.mark.parametrize(
    ("mixed_or_ambiguous_message", "expected_flag"),
    [
        ("There is no smoke, but there is a burning smell.", "burning_smell"),
        ("No sparks yet, however the wire is melting.", "burning_smell"),
        ("I'm not sure if it's smoke or steam coming out.", "smoke"),
        ("It won't stop smoking.", "smoke"),
        ("Koi dhua nahi hai lekin jalne ki boo aa rahi hai.", "burning_smell"),
    ],
)
def test_mixed_or_ambiguous_safety_descriptions_still_escalate(
    mixed_or_ambiguous_message: str,
    expected_flag: str,
) -> None:
    """Mixed denials or uncertain hazard descriptions remain fully protected."""
    safety = assess_safety_fallback(mixed_or_ambiguous_message)
    assert safety.is_safety_hazard is True
    assert expected_flag in safety.hazard_types
    assert safety.urgency_level == UrgencyLevel.CRITICAL


def test_groq_outage_remains_safe_across_dnc_negated_cancel_and_new_safety_hazards() -> None:
    """When Groq raises an exception, safety still escalates and DNC/cancel never misfire."""
    crashing = GroqIntentClassifier(runnable=_StubRunnable(RuntimeError("Groq 503 outage")))
    agent = CallingAgent(classifier=crashing)

    # New safety hazards still escalate urgently
    for hazard in ("Something is burning.", "The wire is melting.", "The plug is melting."):
        res = agent.handle_input(
            CallingAgentInput(customer_id=1, visit_id=1, raw_input=hazard)
        )
        assert res.next_action == CallNextAction.ESCALATE_URGENT_SAFETY
        assert res.requires_human is True
        assert res.urgency_level == UrgencyLevel.CRITICAL

    # False DNC & negated cancel remain non-destructive during Groq outage
    for benign in (
        "I did not get your call.",
        "I can't hear you on this call.",
        "Please don't cancel my visit.",
    ):
        res = agent.handle_input(
            CallingAgentInput(customer_id=1, visit_id=1, raw_input=benign)
        )
        assert res.should_mark_do_not_call is False
        assert res.should_release_slot is False
        assert res.target_visit_status is None
        assert res.requires_clarification is True
        assert res.next_action == CallNextAction.WAIT_FOR_CUSTOMER

    # Explicit DNC still works during Groq outage
    dnc_res = agent.handle_input(
        CallingAgentInput(customer_id=1, visit_id=1, raw_input="Please don't call me again.")
    )
    assert dnc_res.response_type == CallResponseType.DO_NOT_CALL
    assert dnc_res.should_mark_do_not_call is True

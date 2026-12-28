"""Generalization and resilience tests for Shramii Voice AI dynamic intelligence.

Covers:
1. Positive vs. negated customer intent, polarity, and unseen natural phrasings
   (English, Hindi, Hinglish) via mocked LangChain/Groq structured output and
   safe fallback paths.
2. Context-aware safety hazard detection at EVERY call stage (pre-confirmation
   menu, detail collection, reschedule follow-up, and RAG Q&A), bypassing
   confirmation and reaching actual LangGraph HITL `interrupt()` + `resume()`.
3. Model failure and malformed structured-output resilience (safe clarification,
   zero DIY repair instructions on safety messages, explicit DNC preservation).
4. Explicit vs. uncertain Do Not Call requests across languages.
5. Dynamic Asia/Kolkata date resolution and natural-language slot requests
   ("tomorrow at 11 AM", "tomorrow afternoon", "after 3 PM") resolved against
   live isolated PostgreSQL availability, specialization compatibility, and
   concurrent booking conflicts.
6. Centralized configuration policy enforcement.

All PostgreSQL mutations run inside rolled-back savepoint transactions and all
MongoDB documents created for synthetic test customers are cleaned up on teardown.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from agents.calling_agent import CallingAgent
from agents.config import ShramiiAppConfig, get_app_config
from agents.detail_agent import DetailAgent
from agents.intent_classifier import (
    GroqIntentClassifier,
    RawIntentLLMOutput,
    RawSlotPreferenceOutput,
    extract_slot_preference_from_text,
)
from agents.schemas.calling import (
    CallingAgentInput,
    CallNextAction,
    CallStage,
    CustomerIntent,
    CustomerIntentClassification,
    IntentPolarity,
    SafetyAssessment,
    SlotPreferenceEntities,
)
from agents.schemas.decision import DecisionNextAction, EscalationCategory
from agents.schemas.detail import DetailAgentInput, DetailExtraction, DetailNextAction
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
from graph.state import HumanResolutionInput, HumanReviewStatus, InteractionStatus
from rag.ingestion import ingest_knowledge_base
from rag.knowledge_base import DEFAULT_DOCUMENTS_DIR
from rag.qa_service import RAGService
from rag.retriever import KnowledgeRetriever
from rag.schemas import RawRAGAnswerOutput
from services.call_service import CallService, CustomerDoNotCallError
from services.decision_service import DecisionService
from services.detail_service import DetailService
from services.scheduler import (
    SlotAlreadyBooked,
    create_technician_slot,
    match_available_slots_for_preference,
    reschedule_visit,
    reserve_slot,
    resolve_requested_date,
)
from tests.test_detail_agent import FakeDetailExtractor
from tests.test_rag import DeterministicMultilingualEmbeddings, FakeRAGGenerator

DYN_TEST_DATE = date(2029, 9, 18)


def _unique_phone(prefix: str = "+9194") -> str:
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


class MockRunnable:
    """Deterministic LangChain-compatible runnable stub for offline Groq tests."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if isinstance(self._handler, Exception):
            raise self._handler
        if callable(self._handler):
            return self._handler(messages)
        return self._handler


class FakeIntentClassifier:
    """Controllable IntentClassifier stub for end-to-end LangGraph tests."""

    def __init__(self, mapping: dict[str, CustomerIntentClassification] | Any) -> None:
        self._mapping = mapping

    @property
    def classifier_name(self) -> str:
        return "fake:intent_classifier"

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
        if isinstance(self._mapping, Exception):
            raise self._mapping
        if callable(self._mapping):
            return self._mapping(
                message,
                current_stage=current_stage,
                current_visit_status=current_visit_status,
                preferred_language=preferred_language,
            )
        if message in self._mapping:
            return self._mapping[message]
        return CustomerIntentClassification(
            intent=CustomerIntent.OTHER,
            confidence=0.80,
            language=preferred_language,
            reason="Default stub classification.",
            classifier_source=self.classifier_name,
        )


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
    customer_name: str = "Dynamic Test Customer",
    language: str = PreferredLanguage.ENGLISH.value,
    tech_name: str = "Dynamic Tech",
    specialization: str = "Refrigerators and Washing Machines",
    appliance_type: str = "Front-Load Washing Machine",
    slot_date: date = DYN_TEST_DATE,
    start_t: time = time(9, 0),
    end_t: time = time(10, 30),
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    cust = Customer(
        full_name=customer_name,
        phone=_unique_phone(),
        preferred_language=language,
        do_not_call=False,
    )
    tech = Technician(
        full_name=tech_name,
        phone=_unique_phone(),
        specialization=specialization,
        is_active=True,
    )
    session.add_all([cust, tech])
    session.commit()
    mongo_cids.add(cust.id)

    slot = create_technician_slot(tech.id, slot_date, start_t, end_t, session=session)
    visit = Visit(
        customer_id=cust.id,
        slot_id=None,
        appliance_type=appliance_type,
        problem_description="Initial repair request",
        service_address="24 Koramangala, Bengaluru",
        address_landmark="Near BDA Complex",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    session.refresh(visit)
    return cust, tech, slot, visit


# ---------------------------------------------------------------------------
# 1. Negation, Polarity & Unseen Natural-Language Intent Variations
# ---------------------------------------------------------------------------


def test_negation_and_polarity_distinguish_positive_vs_negative_availability() -> None:
    """'I will be home tomorrow' confirms; 'I will not be home tomorrow' never confirms."""
    agent = CallingAgent()

    pos = agent.handle_input(
        CallingAgentInput(
            customer_id=1,
            visit_id=1,
            raw_input="I will be home tomorrow.",
        )
    )
    assert pos.response_type == CallResponseType.CONFIRMATION
    assert pos.target_visit_status == VisitStatus.CONFIRMED
    assert pos.next_action == CallNextAction.PROCEED_TO_DETAIL_COLLECTION
    assert pos.intent_classification is not None
    assert pos.intent_classification.intent == CustomerIntent.CONFIRMATION
    assert pos.intent_classification.polarity == IntentPolarity.AFFIRMATIVE
    assert pos.intent_classification.has_negation is False

    neg = agent.handle_input(
        CallingAgentInput(
            customer_id=1,
            visit_id=1,
            raw_input="I will not be home tomorrow.",
        )
    )
    assert neg.response_type == CallResponseType.RESCHEDULING
    assert neg.target_visit_status == VisitStatus.RESCHEDULE_REQUESTED
    assert neg.intent_classification is not None
    assert neg.intent_classification.polarity == IntentPolarity.NEGATIVE
    assert neg.intent_classification.has_negation is True

    # Post-confirmation change of mind
    changed = agent.handle_input(
        CallingAgentInput(
            customer_id=1,
            visit_id=1,
            current_stage=CallStage.DETAIL_COLLECTION,
            current_visit_status=VisitStatus.CONFIRMED,
            raw_input="Actually, I changed my mind.",
        )
    )
    assert changed.response_type == CallResponseType.RESCHEDULING
    assert changed.requires_reconsideration is True
    assert changed.target_visit_status == VisitStatus.RESCHEDULE_REQUESTED
    assert changed.intent_classification is not None
    assert changed.intent_classification.intent == CustomerIntent.CHANGE_OF_MIND


def test_groq_intent_classifier_structured_output_for_unseen_variations() -> None:
    """Mocked LangChain/Groq runnable classifies unseen EN/HI/Hinglish phrasings cleanly."""
    unseen_map = {
        "My schedule cleared up, go ahead and send the technician.": RawIntentLLMOutput(
            intent=CustomerIntent.CONFIRMATION,
            polarity=IntentPolarity.AFFIRMATIVE,
            has_negation=False,
            confidence=0.94,
            language="en",
            reason="Customer explicitly approved technician dispatch.",
        ),
        "कल मेरा ऑफिस का काम बढ़ गया है, शाम को शिफ्ट कर सकते हैं?": RawIntentLLMOutput(
            intent=CustomerIntent.RESCHEDULING,
            polarity=IntentPolarity.NEGATIVE,
            has_negation=False,
            confidence=0.91,
            language="hi",
            slot_preference=RawSlotPreferenceOutput(
                relative_date="tomorrow",
                time_of_day="evening",
                raw_time_expression="कल शाम",
            ),
            reason="Customer requested moving tomorrow's visit to evening in Hindi.",
        ),
        (
            "Bhaiya panel pe haath lagate hi halka jhatka laga "
            "aur rubber jalne jaisi boo aa rahi hai"
        ): (
            RawIntentLLMOutput(
                intent=CustomerIntent.SAFETY_CONCERN,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=False,
                confidence=0.97,
                language="hinglish",
                is_safety_hazard=True,
                safety_hazard_types=["electric_shock", "burning_smell"],
                safety_urgency=UrgencyLevel.CRITICAL,
                safety_confidence=0.98,
                requires_urgent_human=True,
                reason="Customer reported electrical shock and burning rubber odor in Hinglish.",
            )
        ),
    }

    def _stub_invoke(messages: list[Any]) -> RawIntentLLMOutput:
        human_text = messages[-1].content
        for phrase, output in unseen_map.items():
            if phrase in human_text:
                return output
        raise AssertionError(f"Unexpected prompt text: {human_text}")

    classifier = GroqIntentClassifier(runnable=MockRunnable(_stub_invoke))
    agent = CallingAgent(classifier=classifier)

    r_en = agent.handle_input(
        CallingAgentInput(
            customer_id=10,
            visit_id=20,
            raw_input="My schedule cleared up, go ahead and send the technician.",
        )
    )
    assert r_en.response_type == CallResponseType.CONFIRMATION
    assert r_en.intent_classification is not None
    assert r_en.intent_classification.classifier_source.startswith("groq:")

    r_hi = agent.handle_input(
        CallingAgentInput(
            customer_id=10,
            visit_id=20,
            language="hi",
            raw_input="कल मेरा ऑफिस का काम बढ़ गया है, शाम को शिफ्ट कर सकते हैं?",
        )
    )
    assert r_hi.response_type == CallResponseType.RESCHEDULING
    assert r_hi.slot_preference is not None
    assert r_hi.slot_preference.relative_date == "tomorrow"
    assert r_hi.slot_preference.time_of_day == "evening"
    assert r_hi.language == PreferredLanguage.HINDI.value

    r_hg = agent.handle_input(
        CallingAgentInput(
            customer_id=10,
            visit_id=20,
            language="hinglish",
            raw_input=(
                "Bhaiya panel pe haath lagate hi halka jhatka laga "
                "aur rubber jalne jaisi boo aa rahi hai"
            ),
        )
    )
    assert r_hg.next_action == CallNextAction.ESCALATE_URGENT_SAFETY
    assert r_hg.requires_human is True
    assert r_hg.urgency_level == UrgencyLevel.CRITICAL
    assert "electric_shock" in r_hg.safety_flags


def test_defensive_negation_guard_blocks_contradictory_llm_confirmation() -> None:
    """Even if an LLM erroneously returns CONFIRMATION with negation, CallingAgent clarifies."""
    bad_llm = FakeIntentClassifier(
        {
            "I definitely won't confirm tomorrow": CustomerIntentClassification(
                intent=CustomerIntent.CONFIRMATION,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=True,
                confidence=0.92,
                language="en",
                reason="Contradictory LLM test output.",
            )
        }
    )
    agent = CallingAgent(classifier=bad_llm)
    res = agent.handle_input(
        CallingAgentInput(
            customer_id=1,
            visit_id=1,
            raw_input="I definitely won't confirm tomorrow",
        )
    )
    assert res.response_type == CallResponseType.OTHER
    assert res.target_visit_status is None
    assert res.requires_clarification is True
    assert res.next_action == CallNextAction.WAIT_FOR_CUSTOMER


# ---------------------------------------------------------------------------
# 2. Low-Confidence, Ambiguous Intent & Model Failure Fallbacks
# ---------------------------------------------------------------------------


def test_insufficient_confidence_and_custom_config_threshold_trigger_clarification() -> None:
    """When confidence is below centralized `intent_min_confidence`, agent asks clarification."""
    strict_cfg = ShramiiAppConfig(intent_min_confidence=0.90)
    classifier = FakeIntentClassifier(
        {
            "Hmm yeah maybe": CustomerIntentClassification(
                intent=CustomerIntent.CONFIRMATION,
                polarity=IntentPolarity.AFFIRMATIVE,
                confidence=0.72,
                language="en",
                reason="Uncertain conversational reply.",
            )
        }
    )
    agent = CallingAgent(classifier=classifier, config=strict_cfg)
    res = agent.handle_input(
        CallingAgentInput(customer_id=1, visit_id=1, raw_input="Hmm yeah maybe")
    )
    assert res.response_type == CallResponseType.OTHER
    assert res.target_visit_status is None
    assert res.requires_clarification is True
    assert res.next_action == CallNextAction.WAIT_FOR_CUSTOMER


def test_model_failure_and_invalid_structured_output_engage_safe_fallback() -> None:
    """LLM crashes / invalid outputs never guess mutations and still escalate safety hazards."""
    crashing_classifier = GroqIntentClassifier(
        runnable=MockRunnable(RuntimeError("Simulated Groq 503 outage"))
    )
    malformed_classifier = GroqIntentClassifier(
        runnable=MockRunnable({"unexpected_key": "not_valid_schema"})
    )

    for clf in (crashing_classifier, malformed_classifier):
        agent = CallingAgent(classifier=clf)

        # Unseen benign message during model failure -> asks clarification without mutating status
        benign = agent.handle_input(
            CallingAgentInput(
                customer_id=1,
                visit_id=1,
                raw_input="Let me check with my spouse first.",
            )
        )
        assert benign.response_type == CallResponseType.OTHER
        assert benign.target_visit_status is None
        assert benign.requires_clarification is True
        assert benign.next_action == CallNextAction.WAIT_FOR_CUSTOMER

        # Safety hazard during model failure -> STILL escalates with ZERO DIY instructions
        safety = agent.handle_input(
            CallingAgentInput(
                customer_id=1,
                visit_id=1,
                raw_input="There is smoke coming from my washing machine.",
            )
        )
        assert safety.next_action == CallNextAction.ESCALATE_URGENT_SAFETY
        assert safety.requires_human is True
        assert safety.urgency_level == UrgencyLevel.CRITICAL
        assert "smoke" in safety.safety_flags
        assert "open the panel" not in safety.reply_message.lower()
        assert "repair it yourself" not in safety.reply_message.lower()

        # Explicit opt-out during model failure -> STILL honors Do Not Call
        dnc = agent.handle_input(
            CallingAgentInput(
                customer_id=1,
                visit_id=1,
                raw_input="Please stop contacting me.",
            )
        )
        assert dnc.response_type == CallResponseType.DO_NOT_CALL
        assert dnc.should_mark_do_not_call is True


def test_detail_agent_model_failure_on_safety_message_still_escalates_safely() -> None:
    """If DetailAgent's LLM fails on a safety hazard message, it escalates without DIY advice."""

    class _CrashingExtractor:
        @property
        def extractor_name(self) -> str:
            return "crashing_extractor"

        def extract(self, agent_input: DetailAgentInput) -> DetailExtraction:
            raise RuntimeError("Simulated Groq timeout")

    detail_agent = DetailAgent(extractor=_CrashingExtractor())
    res = detail_agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=1,
            customer_message="There is smoke and burning smell coming from the fridge!",
        )
    )
    assert res.next_action == DetailNextAction.ESCALATE_URGENT_SAFETY
    assert res.requires_human is True
    assert res.urgency_level == UrgencyLevel.CRITICAL
    assert "smoke" in res.extraction.safety_flags
    assert "switched off" in res.customer_response.lower()


# ---------------------------------------------------------------------------
# 3. Dynamic Do Not Call (Hindi, English, Explicit vs. Uncertain)
# ---------------------------------------------------------------------------


def test_multilingual_dnc_explicit_persists_and_uncertain_clarifies(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Explicit Hindi/English DNC persists & blocks; uncertain DNC asks clarification."""
    # Case A: Hindi explicit opt-out ("मुझे दोबारा कॉल न करें।")
    cust_hi, _, _, visit_hi = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Hindi DNC Customer",
        language=PreferredLanguage.HINDI.value,
    )
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t_hi = runner.start_workflow(cust_hi.id, visit_hi.id, service_date=DYN_TEST_DATE)
    out_hi = runner.submit_customer_message(t_hi.thread_id, "मुझे दोबारा कॉल न करें।")

    assert out_hi.interaction_status == InteractionStatus.COMPLETED
    assert out_hi.next_action == DecisionNextAction.STOP_AUTOMATED_OUTREACH.value
    assert out_hi.requires_human is False
    assert out_hi.human_review_status == HumanReviewStatus.NOT_REQUIRED
    db_session.refresh(cust_hi)
    assert cust_hi.do_not_call is True
    with pytest.raises(CustomerDoNotCallError):
        CallService().start_call(cust_hi.id, visit_hi.id, session=db_session)

    # Case B: English explicit opt-out ("Please stop contacting me.")
    cust_en, _, _, visit_en = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="English DNC Customer",
        start_t=time(11, 0),
        end_t=time(12, 30),
    )
    t_en = runner.start_workflow(cust_en.id, visit_en.id, service_date=DYN_TEST_DATE)
    out_en = runner.submit_customer_message(t_en.thread_id, "Please stop contacting me.")
    assert out_en.interaction_status == InteractionStatus.COMPLETED
    assert out_en.next_action == DecisionNextAction.STOP_AUTOMATED_OUTREACH.value
    db_session.refresh(cust_en)
    assert cust_en.do_not_call is True

    # Case C: Uncertain DNC phrasing -> asks clarification, does NOT mutate do_not_call yet
    cust_unc, _, _, visit_unc = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Uncertain DNC Customer",
        start_t=time(13, 30),
        end_t=time(15, 0),
    )
    t_unc = runner.start_workflow(cust_unc.id, visit_unc.id, service_date=DYN_TEST_DATE)
    out_unc = runner.submit_customer_message(
        t_unc.thread_id, "Maybe don't call me so often during work hours?"
    )
    assert out_unc.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    db_session.refresh(cust_unc)
    assert cust_unc.do_not_call is False


# ---------------------------------------------------------------------------
# 4. Safety Detection at EVERY Call Stage + Genuine HITL Interrupt & Resume
# ---------------------------------------------------------------------------


def test_safety_hazard_bypasses_pre_confirmation_and_reschedule_stages_into_hitl_resume(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Safety hazards bypass menu & reschedule stages directly into LangGraph HITL + resume."""
    # Stage 1: AWAITING_MENU_CHOICE (before pressing 1!)
    cust1, _, slot1, visit1 = _make_visit(
        db_session, tracked_mongo_cids, customer_name="Pre-Confirm Safety Customer"
    )
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t1 = runner.start_workflow(cust1.id, visit1.id, service_date=DYN_TEST_DATE)
    esc1 = runner.submit_customer_message(
        t1.thread_id, "There is smoke coming from my washing machine."
    )

    assert esc1.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert esc1.requires_human is True
    assert esc1.escalation_category == EscalationCategory.URGENT_SAFETY.value
    assert esc1.urgency_level == UrgencyLevel.CRITICAL.value
    assert esc1.interrupt_payload is not None
    assert "calling_agent" in esc1.agent_execution_history
    assert "decision_agent" in esc1.agent_execution_history
    assert "detail_agent" not in esc1.agent_execution_history
    db_session.refresh(visit1)
    assert visit1.status == VisitStatus.ESCALATED
    assert visit1.slot_id == slot1.id  # Slot preserved cleanly

    # Resume paused thread via Command(resume=...)
    resumed = runner.resume_human_review(
        t1.thread_id,
        HumanResolutionInput(
            status=HumanReviewStatus.RESOLVED,
            reviewer_note="Called customer immediately; dispatched senior electrical technician.",
            resolution_category="safety_specialist_dispatched",
            resolved_by="safety_lead",
        ),
    )
    assert resumed.interaction_status == InteractionStatus.COMPLETED
    assert resumed.human_review_status == HumanReviewStatus.RESOLVED
    assert resumed.requires_human is False

    # Stage 2: AWAITING_RESCHEDULE_TIME (after pressing 3!)
    cust2, _, _, visit2 = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Reschedule Stage Safety Customer",
        start_t=time(11, 0),
        end_t=time(12, 30),
    )
    # Use a classifier simulating an unseen safety description that only LLM semantics catch
    unseen_safety_msg = "The drum casing gave me a sharp static zap and smells scorched."
    unseen_clf = FakeIntentClassifier(
        {
            unseen_safety_msg: CustomerIntentClassification(
                intent=CustomerIntent.SAFETY_CONCERN,
                polarity=IntentPolarity.NEGATIVE,
                confidence=0.95,
                language="en",
                safety=SafetyAssessment(
                    is_safety_hazard=True,
                    hazard_types=["electric_shock", "burning_smell"],
                    urgency_level=UrgencyLevel.CRITICAL,
                    confidence=0.95,
                    reason="Unseen phrasing indicating electric shock and scorching.",
                ),
                reason="Detected unseen safety hazard contextually.",
                requires_urgent_human=True,
            )
        }
    )
    runner_unseen = WorkflowRunner(
        call_service=CallService(agent=CallingAgent(classifier=unseen_clf)),
        detail_service=DetailService(extractor=FakeDetailExtractor({})),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t2 = runner_unseen.start_workflow(cust2.id, visit2.id, service_date=DYN_TEST_DATE)
    runner_unseen.submit_menu_response(t2.thread_id, "3")
    esc2 = runner_unseen.submit_customer_message(t2.thread_id, unseen_safety_msg)
    assert esc2.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert esc2.escalation_category == EscalationCategory.URGENT_SAFETY.value
    assert esc2.urgency_level == UrgencyLevel.CRITICAL.value


# ---------------------------------------------------------------------------
# 5. Dynamic Dates, Natural-Language Slot Requests & Concurrency Safety
# ---------------------------------------------------------------------------


def test_dynamic_date_resolution_and_natural_language_slot_parsing() -> None:
    """Relative dates resolve dynamically in IST; EN/HI slot preferences parse cleanly."""
    ref = date(2029, 10, 10)
    assert (
        resolve_requested_date(
            SlotPreferenceEntities(relative_date="today"), reference_date=ref
        )
        == date(2029, 10, 10)
    )
    assert (
        resolve_requested_date(
            SlotPreferenceEntities(relative_date="tomorrow"), reference_date=ref
        )
        == date(2029, 10, 11)
    )
    assert (
        resolve_requested_date(
            SlotPreferenceEntities(relative_date="day_after_tomorrow"), reference_date=ref
        )
        == date(2029, 10, 12)
    )
    assert (
        resolve_requested_date(
            SlotPreferenceEntities(explicit_date_iso="2029-11-05"), reference_date=ref
        )
        == date(2029, 11, 5)
    )

    p1 = extract_slot_preference_from_text("Can you come tomorrow at 11 AM?")
    assert p1 is not None
    assert p1.relative_date == "tomorrow"
    assert p1.exact_time_24h == "11:00"

    p2 = extract_slot_preference_from_text("I prefer tomorrow afternoon.")
    assert p2 is not None
    assert p2.relative_date == "tomorrow"
    assert p2.time_of_day == "afternoon"

    p3 = extract_slot_preference_from_text("Do you have any slot after 3 PM?")
    assert p3 is not None
    assert p3.after_time_24h == "15:00"

    p4 = extract_slot_preference_from_text("कल 3 बजे के बाद कोई स्लॉट है?")
    assert p4 is not None
    assert p4.relative_date == "tomorrow"
    assert p4.after_time_24h == "15:00"


def test_natural_language_slot_requests_against_live_postgres_availability_and_alternatives(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Resolve '11 AM', 'afternoon', and 'after 3 PM' against real DB slots & compatibility."""
    cust, wm_tech, orig_slot, visit = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Slot Pref Customer",
        appliance_type="Front-Load Washing Machine",
        specialization="Refrigerators and Washing Machines",
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    # Create compatible open slots for the washing machine technician on DYN_TEST_DATE:
    # - 11:00-12:30 (exact start-time match for "11 AM")
    # - 15:30-17:00 (matches "after 3 PM")
    # Plus an INCOMPATIBLE AC technician open slot at 13:00-14:30.
    slot_11am = create_technician_slot(
        wm_tech.id, DYN_TEST_DATE, time(11, 0), time(12, 30), session=db_session
    )
    slot_after_3pm = create_technician_slot(
        wm_tech.id, DYN_TEST_DATE, time(15, 30), time(17, 0), session=db_session
    )
    ac_tech = Technician(
        full_name="Incompatible AC Tech",
        phone=_unique_phone(),
        specialization="Air Conditioners",
        is_active=True,
    )
    db_session.add(ac_tech)
    db_session.commit()
    ac_slot = create_technician_slot(
        ac_tech.id, DYN_TEST_DATE, time(13, 0), time(14, 30), session=db_session
    )

    # Inject reference_date = DYN_TEST_DATE - 1 day so "tomorrow" resolves to DYN_TEST_DATE.
    runner = WorkflowRunner(
        decision_service=DecisionService(reference_date=DYN_TEST_DATE - timedelta(days=1)),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    # 1. "Can you come tomorrow at 11 AM?" -> matches slot_11am strictly (never ac_slot!)
    t1 = runner.start_workflow(cust.id, visit.id, service_date=DYN_TEST_DATE)
    res_11am = runner.submit_customer_message(t1.thread_id, "Can you come tomorrow at 11 AM?")
    assert res_11am.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert res_11am.next_action == DecisionNextAction.PRESENT_ALTERNATIVE_SLOTS.value
    offered_ids_11 = [s["slot_id"] for s in res_11am.alternative_slots]
    assert offered_ids_11 == [slot_11am.id]
    assert ac_slot.id not in offered_ids_11

    # 2. "Do you have any slot after 3 PM?" -> matches slot_after_3pm strictly
    res_3pm = runner.submit_customer_message(t1.thread_id, "Do you have any slot after 3 PM?")
    offered_ids_3pm = [s["slot_id"] for s in res_3pm.alternative_slots]
    assert offered_ids_3pm == [slot_after_3pm.id]

    # 3. "I prefer tomorrow evening." -> evening unavailable for wm_tech -> offers compatible open
    #    alternatives (slot_11am + slot_after_3pm), never double-books or offers AC tech!
    res_eve = runner.submit_customer_message(t1.thread_id, "I prefer tomorrow evening.")
    assert res_eve.next_action == DecisionNextAction.PRESENT_ALTERNATIVE_SLOTS.value
    assert "unavailable" in (res_eve.decision_reason or "").lower()
    offered_ids_eve = [s["slot_id"] for s in res_eve.alternative_slots]
    assert set(offered_ids_eve) == {slot_11am.id, slot_after_3pm.id}
    assert ac_slot.id not in offered_ids_eve

    # 4. Customer accepts slot_after_3pm -> transactional reschedule frees orig_slot cleanly!
    final_res = runner.accept_reschedule_slot(t1.thread_id, slot_after_3pm.id)
    assert final_res.interaction_status == InteractionStatus.COMPLETED
    assert final_res.assigned_slot_id == slot_after_3pm.id
    assert final_res.visit_status == VisitStatus.RESCHEDULED.value
    db_session.refresh(orig_slot)
    db_session.refresh(slot_after_3pm)
    assert orig_slot.is_available is True
    assert slot_after_3pm.is_available is False


def test_unavailable_slot_with_zero_compatible_alternatives_escalates_and_blocks_double_book(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """When zero compatible slots exist, escalate cleanly; booked slot cannot be double-booked."""
    cust, wm_tech, orig_slot, visit = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="No Compat Slot Customer",
        appliance_type="Front-Load Washing Machine",
        specialization="Refrigerators and Washing Machines",
        slot_date=date(2029, 9, 22),
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    # Book a competing visit into an 11:00 slot on the same technician
    comp_cust = Customer(
        full_name="Competing Customer",
        phone=_unique_phone(),
        preferred_language="en",
    )
    db_session.add(comp_cust)
    db_session.commit()
    tracked_mongo_cids.add(comp_cust.id)
    full_slot = create_technician_slot(
        wm_tech.id, date(2029, 9, 22), time(10, 30), time(12, 0), session=db_session
    )
    comp_visit = Visit(
        customer_id=comp_cust.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        problem_description="Spin issue",
        service_address="99 HSR Layout, Bengaluru",
        status=VisitStatus.CONFIRMED,
    )
    db_session.add(comp_visit)
    db_session.commit()
    reserve_slot(comp_visit.id, full_slot.id, session=db_session)

    # Confirm direct scheduler rejects double-booking full_slot on reschedule
    with pytest.raises(SlotAlreadyBooked):
        reschedule_visit(visit.id, full_slot.id, session=db_session)

    # Confirm matcher sees zero compatible open slots for "tomorrow at 11 AM"
    target_day = date(2029, 9, 22)
    match = match_available_slots_for_preference(
        service_date=target_day,
        appliance_type="Front-Load Washing Machine",
        slot_preference=extract_slot_preference_from_text("Can you come tomorrow at 11 AM?"),
        exclude_slot_id=orig_slot.id,
        reference_date=target_day - timedelta(days=1),
        session=db_session,
    )
    assert match.requested_slot_available is False
    assert match.matched_slots == []
    assert match.alternative_slots == []

    # Workflow escalates cleanly to NO_AVAILABLE_SLOT while preserving original slot
    runner = WorkflowRunner(
        decision_service=DecisionService(reference_date=target_day - timedelta(days=1)),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t = runner.start_workflow(cust.id, visit.id, service_date=target_day)
    esc = runner.submit_customer_message(t.thread_id, "Can you come tomorrow at 11 AM?")
    assert esc.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert esc.escalation_category == EscalationCategory.NO_AVAILABLE_SLOT.value
    db_session.refresh(visit)
    assert visit.slot_id == orig_slot.id


# ---------------------------------------------------------------------------
# 6. Targeted Audit Regression Tests (Fixes 1, 2, 3 & Exact-Time Matching)
# ---------------------------------------------------------------------------


def test_fix1_requested_date_correctness_all_five_scenarios_and_exact_time_matching(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Fix 1: Verify strict requested-date lookup (never silent fallback) & exact-time match."""
    visit_date = date(2029, 10, 10)
    today_ref = date(2029, 10, 10)
    tomorrow_date = date(2029, 10, 11)
    other_date = date(2029, 10, 15)

    cust, wm_tech, orig_slot, visit = _make_visit(
        db_session,
        tracked_mongo_cids,
        customer_name="Date Strict Customer",
        appliance_type="Front-Load Washing Machine",
        specialization="Refrigerators and Washing Machines",
        slot_date=visit_date,
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    # Create an open compatible slot on the ORIGINAL visit_date AND on other_date,
    # while leaving tomorrow_date initially EMPTY.
    orig_day_alt = create_technician_slot(
        wm_tech.id, visit_date, time(14, 0), time(15, 30), session=db_session
    )
    other_day_slot = create_technician_slot(
        wm_tech.id, other_date, time(11, 0), time(12, 30), session=db_session
    )

    # Scenario 2: Tomorrow has ZERO slots -> MUST NOT fall back to visit_date or other_date!
    res_tomorrow_empty = match_available_slots_for_preference(
        service_date=visit_date,
        appliance_type=visit.appliance_type,
        slot_preference=extract_slot_preference_from_text("Can you come tomorrow at 11 AM?"),
        exclude_slot_id=orig_slot.id,
        reference_date=today_ref,
        session=db_session,
    )
    assert res_tomorrow_empty.requested_date == tomorrow_date
    assert res_tomorrow_empty.requested_slot_available is False
    assert res_tomorrow_empty.matched_slots == []
    assert res_tomorrow_empty.alternative_slots == []

    # End-to-end check: workflow preserves original booking & names tomorrow_date explicitly
    runner = WorkflowRunner(
        decision_service=DecisionService(reference_date=today_ref),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t_empty = runner.start_workflow(cust.id, visit.id, service_date=visit_date)
    out_empty = runner.submit_customer_message(
        t_empty.thread_id, "Can you come tomorrow at 11 AM?"
    )
    assert out_empty.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert out_empty.escalation_category == EscalationCategory.NO_AVAILABLE_SLOT.value
    assert tomorrow_date.isoformat() in (out_empty.decision_reason or "")
    assert out_empty.alternative_slots == []
    db_session.refresh(visit)
    assert visit.slot_id == orig_slot.id

    # Scenario 3: Tomorrow has ONLY an incompatible AC slot while other_date has compatible slots
    ac_tech = Technician(
        full_name="Tomorrow AC Only Tech",
        phone=_unique_phone(),
        specialization="Air Conditioners",
        is_active=True,
    )
    db_session.add(ac_tech)
    db_session.commit()
    create_technician_slot(
        ac_tech.id, tomorrow_date, time(11, 0), time(12, 30), session=db_session
    )
    res_incompat = match_available_slots_for_preference(
        service_date=visit_date,
        appliance_type=visit.appliance_type,
        slot_preference=extract_slot_preference_from_text("I prefer tomorrow afternoon."),
        exclude_slot_id=orig_slot.id,
        reference_date=today_ref,
        session=db_session,
    )
    assert res_incompat.requested_date == tomorrow_date
    assert res_incompat.requested_slot_available is False
    assert res_incompat.matched_slots == []
    assert res_incompat.alternative_slots == []

    # Scenario 4: Explicit date (2029-10-15) differs from visit_date -> searches ONLY 2029-10-15
    res_explicit = match_available_slots_for_preference(
        service_date=visit_date,
        appliance_type=visit.appliance_type,
        slot_preference=extract_slot_preference_from_text("Can you come on 2029-10-15 at 11 AM?"),
        exclude_slot_id=orig_slot.id,
        reference_date=today_ref,
        session=db_session,
    )
    assert res_explicit.requested_date == other_date
    assert res_explicit.requested_slot_available is True
    assert [s.slot_id for s in res_explicit.matched_slots] == [other_day_slot.id]

    # Scenario 5: No date preference supplied -> searches visit's scheduled service_date
    res_no_date = match_available_slots_for_preference(
        service_date=visit_date,
        appliance_type=visit.appliance_type,
        slot_preference=extract_slot_preference_from_text("Do you have an afternoon slot?"),
        exclude_slot_id=orig_slot.id,
        reference_date=today_ref,
        session=db_session,
    )
    assert res_no_date.requested_date == visit_date
    assert res_no_date.requested_slot_available is True
    assert [s.slot_id for s in res_no_date.matched_slots] == [orig_day_alt.id]

    # Exact-time check + Scenario 1:
    # First add a 10:30-12:00 slot on tomorrow_date -> MUST NOT match an exact 11:00 AM request!
    slot_1030 = create_technician_slot(
        wm_tech.id, tomorrow_date, time(10, 30), time(12, 0), session=db_session
    )
    res_1030_only = match_available_slots_for_preference(
        service_date=visit_date,
        appliance_type=visit.appliance_type,
        slot_preference=extract_slot_preference_from_text("Can you come tomorrow at 11 AM?"),
        exclude_slot_id=orig_slot.id,
        reference_date=today_ref,
        session=db_session,
    )
    assert res_1030_only.requested_date == tomorrow_date
    assert res_1030_only.requested_slot_available is False
    assert res_1030_only.matched_slots == []
    assert [s.slot_id for s in res_1030_only.alternative_slots] == [slot_1030.id]

    # Now add a true 11:00-12:30 slot on tomorrow_date (with another compatible tech so no overlap)
    wm_tech_2 = Technician(
        full_name="Second WM Tech",
        phone=_unique_phone(),
        specialization="Washing Machines",
        is_active=True,
    )
    db_session.add(wm_tech_2)
    db_session.commit()
    slot_exact_11 = create_technician_slot(
        wm_tech_2.id, tomorrow_date, time(11, 0), time(12, 30), session=db_session
    )
    res_tomorrow_ok = match_available_slots_for_preference(
        service_date=visit_date,
        appliance_type=visit.appliance_type,
        slot_preference=extract_slot_preference_from_text("Can you come tomorrow at 11 AM?"),
        exclude_slot_id=orig_slot.id,
        reference_date=today_ref,
        session=db_session,
    )
    assert res_tomorrow_ok.requested_date == tomorrow_date
    assert res_tomorrow_ok.requested_slot_available is True
    assert [s.slot_id for s in res_tomorrow_ok.matched_slots] == [slot_exact_11.id]
    assert [s.slot_id for s in res_tomorrow_ok.alternative_slots] == [slot_1030.id]


def test_fix2_safety_classification_consistent_on_customer_message_and_customer_question(
    db_session: Session,
    tracked_mongo_cids: set[int],
    tmp_path: Path,
) -> None:
    """Fix 2: Recognized, unfamiliar, and model-failure safety hazards escalate via both paths."""
    persist_dir = tmp_path / "fix2_chroma"
    embeddings = DeterministicMultilingualEmbeddings()
    coll_name = f"fix2_kb_{uuid.uuid4().hex[:8]}"
    ingest_knowledge_base(
        documents_dir=DEFAULT_DOCUMENTS_DIR,
        persist_directory=persist_dir,
        collection_name=coll_name,
        embeddings=embeddings,
    )
    retriever = KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=coll_name,
        min_relevance_threshold=0.45,
    )

    class _FailIfCalledGenerator(FakeRAGGenerator):
        def generate(self, **kwargs: Any) -> RawRAGAnswerOutput:
            raise AssertionError("RAG generator must NOT be called for safety hazards!")

    rag_svc = RAGService(
        retriever=retriever,
        generator=_FailIfCalledGenerator(),
        log_handoffs_to_mongo=False,
    )

    unfamiliar_hazard = "The control board made a loud pop and smells like melted varnish."
    unfamiliar_clf = FakeIntentClassifier(
        {
            unfamiliar_hazard: CustomerIntentClassification(
                intent=CustomerIntent.SAFETY_CONCERN,
                polarity=IntentPolarity.NEGATIVE,
                confidence=0.96,
                language="en",
                safety=SafetyAssessment(
                    is_safety_hazard=True,
                    hazard_types=["electrical_hazard", "burning_smell"],
                    urgency_level=UrgencyLevel.CRITICAL,
                    confidence=0.96,
                    reason="Unfamiliar phrasing indicating electrical board failure and scorching.",
                ),
                reason="Detected unfamiliar safety hazard contextually.",
                requires_urgent_human=True,
            )
        }
    )

    # A. Unfamiliar hazard via BOTH CUSTOMER_MESSAGE and direct CUSTOMER_QUESTION
    for idx, mode in enumerate(("customer_message", "customer_question")):
        cust, _, slot, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"Unfamiliar Safety {idx}",
            slot_date=date(2029, 10, 18),
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        runner = WorkflowRunner(
            call_service=CallService(agent=CallingAgent(classifier=unfamiliar_clf)),
            rag_service=rag_svc,
            session_getter=lambda: db_session,
            checkpointer=create_in_memory_checkpointer(),
        )
        started = runner.start_workflow(cust.id, visit.id, service_date=date(2029, 10, 18))
        if mode == "customer_message":
            out = runner.submit_customer_message(started.thread_id, unfamiliar_hazard)
        else:
            out = runner.submit_customer_question(started.thread_id, unfamiliar_hazard)

        assert out.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
        assert out.requires_human is True
        assert out.escalation_category == EscalationCategory.URGENT_SAFETY.value
        assert out.urgency_level == UrgencyLevel.CRITICAL.value
        assert out.retrieved_sources == []
        assert "diy" not in out.final_response.lower()
        assert "open the panel" not in out.final_response.lower()
        db_session.refresh(visit)
        assert visit.status == VisitStatus.ESCALATED
        assert visit.slot_id == slot.id

    # B. Recognized hazard under model failure via BOTH CUSTOMER_MESSAGE and CUSTOMER_QUESTION
    crashing_clf = FakeIntentClassifier(RuntimeError("Simulated Groq 503 outage"))
    recognized_hazard = "There is smoke coming from my AC."
    for idx, mode in enumerate(("customer_message", "customer_question")):
        cust, _, slot, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"Model Failure Safety {idx}",
            slot_date=date(2029, 10, 19),
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        runner = WorkflowRunner(
            call_service=CallService(agent=CallingAgent(classifier=crashing_clf)),
            rag_service=rag_svc,
            session_getter=lambda: db_session,
            checkpointer=create_in_memory_checkpointer(),
        )
        started = runner.start_workflow(cust.id, visit.id, service_date=date(2029, 10, 19))
        if mode == "customer_message":
            out = runner.submit_customer_message(started.thread_id, recognized_hazard)
        else:
            out = runner.submit_customer_question(started.thread_id, recognized_hazard)

        assert out.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
        assert out.requires_human is True
        assert out.escalation_category == EscalationCategory.URGENT_SAFETY.value
        assert out.urgency_level == UrgencyLevel.CRITICAL.value
        assert out.retrieved_sources == []
        db_session.refresh(visit)
        assert visit.status == VisitStatus.ESCALATED
        assert visit.slot_id == slot.id


def test_fix3_no_duplicate_classifier_call_during_detail_collection_interruptions(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Fix 3: Detail-stage interruptions invoke IntentClassifier strictly ONCE per message."""

    class _CountingClassifier:
        def __init__(self, responses: dict[str, CustomerIntentClassification]) -> None:
            self._responses = responses
            self.calls: list[dict[str, Any]] = []

        @property
        def classifier_name(self) -> str:
            return "counting:intent_classifier"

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
            self.calls.append(
                {
                    "message": message,
                    "stage": current_stage,
                    "context_len": len(conversation_context or []),
                }
            )
            return self._responses[message]

    scenarios = (
        (
            "Actually, I changed my mind.",
            CustomerIntentClassification(
                intent=CustomerIntent.CHANGE_OF_MIND,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=False,
                confidence=0.94,
                language="en",
                reason="Customer changed mind after confirming.",
            ),
            InteractionStatus.AWAITING_CUSTOMER,  # Rule F asks preferred date/time
        ),
        (
            "Please stop contacting me.",
            CustomerIntentClassification(
                intent=CustomerIntent.DO_NOT_CALL,
                polarity=IntentPolarity.NEGATIVE,
                has_negation=True,
                confidence=0.96,
                language="en",
                extracted_entities={"dnc_explicit": True},
                reason="Explicit opt-out during detail collection.",
            ),
            InteractionStatus.COMPLETED,
        ),
        (
            "The motor housing zapped my fingers and smells scorched.",
            CustomerIntentClassification(
                intent=CustomerIntent.SAFETY_CONCERN,
                polarity=IntentPolarity.NEGATIVE,
                confidence=0.98,
                language="en",
                safety=SafetyAssessment(
                    is_safety_hazard=True,
                    hazard_types=["electric_shock", "burning_smell"],
                    urgency_level=UrgencyLevel.CRITICAL,
                    confidence=0.98,
                    reason="Safety hazard during detail collection.",
                ),
                reason="Urgent electrical safety concern.",
                requires_urgent_human=True,
            ),
            InteractionStatus.AWAITING_HUMAN_REVIEW,
        ),
    )

    for idx, (msg, clf_output, expected_status) in enumerate(scenarios):
        cust, _, _, visit = _make_visit(
            db_session,
            tracked_mongo_cids,
            customer_name=f"Single Call Customer {idx}",
            slot_date=date(2029, 10, 22),
            start_t=time(9 + idx * 2, 0),
            end_t=time(10 + idx * 2, 30),
        )
        counter = _CountingClassifier({msg: clf_output})
        runner = WorkflowRunner(
            call_service=CallService(agent=CallingAgent(classifier=counter)),
            detail_service=DetailService(extractor=FakeDetailExtractor({})),
            session_getter=lambda: db_session,
            checkpointer=create_in_memory_checkpointer(),
        )
        t = runner.start_workflow(cust.id, visit.id, service_date=date(2029, 10, 22))
        runner.submit_menu_response(t.thread_id, "1")  # Enter DETAIL_COLLECTION (keypad = 0 calls)
        assert len(counter.calls) == 0

        out = runner.submit_customer_message(t.thread_id, msg)
        assert out.interaction_status == expected_status
        assert len(counter.calls) == 1, (
            f"Expected 1 classifier call for '{msg}', got {len(counter.calls)}"
        )
        assert counter.calls[0]["context_len"] >= 1
        # Verify precomputed_intent_classification is cleared after consumption
        state_after = runner.get_thread_state(t.thread_id)
        assert state_after.get("precomputed_intent_classification") is None


def test_centralized_app_config_is_single_source_of_truth() -> None:
    """Verify centralized ShramiiAppConfig exposes all required non-secret policies."""
    cfg = get_app_config()
    assert cfg.groq_model
    assert 0.0 <= cfg.llm_temperature <= 2.0
    assert 0.0 < cfg.intent_min_confidence <= 1.0
    assert 0.0 < cfg.dnc_min_confidence <= 1.0
    assert 0.0 < cfg.safety_min_confidence <= 1.0
    assert cfg.safety_policy.forbid_diy_repair_instructions is True
    assert cfg.safety_policy.escalate_on_safety_at_any_stage is True
    assert cfg.business_timezone == "Asia/Kolkata"
    assert cfg.rag_min_relevance_threshold == 0.42
    assert set(cfg.language_policy.supported_languages) == {"en", "hi", "hinglish"}

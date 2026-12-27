"""Comprehensive tests for the Decision Agent, DecisionService, and 8 assignment scenarios.

Covers all 26 required test scenarios plus explicit verification of the 8 core
Shramii assignment cases, including real multi-session PostgreSQL concurrency,
duplicate decision/escalation prevention, rollback safety, schedule statistics,
and LangGraph node compatibility — leaving the seeded demo database untouched.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, time
from unittest.mock import patch

import pytest
from bson import ObjectId
from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from agents.decision_agent import decision_agent_node
from agents.schemas.calling import CallingAgentResult, CallNextAction, CallStage
from agents.schemas.decision import (
    DecisionInput,
    DecisionNextAction,
    DecisionType,
    EscalationCategory,
)
from agents.schemas.detail import DetailAgentResult, DetailExtraction, DetailNextAction
from database.connection import get_db_session, get_engine
from database.enums import (
    CallResponseType,
    PreferredLanguage,
    UrgencyLevel,
    VisitStatus,
    WaitingListPriority,
    WaitingListStatus,
)
from database.init_db import initialize_databases
from database.models import (
    CallResponse,
    Customer,
    Technician,
    TechnicianSlot,
    Visit,
    WaitingList,
)
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
)
from rag.schemas import RAGAnswerResult
from services.call_service import (
    CustomerDoNotCallError,
    start_call,
    submit_customer_message,
    submit_keypad_response,
)
from services.decision_service import DecisionPersistenceError, DecisionService
from services.scheduler import create_technician_slot, reserve_slot

DECISION_TEST_DATE = date(2028, 11, 20)
DECISION_CONC_DATE = date(2028, 11, 21)


def _unique_phone(prefix: str = "+9194") -> str:
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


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
def tracked_mongo() -> Generator[dict[str, list[str]], None, None]:
    registry: dict[str, list[str]] = {"decisions": [], "transcripts": []}
    try:
        yield registry
    finally:
        if registry["decisions"]:
            oids = [ObjectId(i) for i in registry["decisions"] if i]
            if oids:
                get_agent_decision_logs_collection().delete_many({"_id": {"$in": oids}})
        if registry["transcripts"]:
            oids = [ObjectId(i) for i in registry["transcripts"] if i]
            if oids:
                get_call_transcripts_collection().delete_many({"_id": {"$in": oids}})


def _make_booked_visit(
    session: Session,
    *,
    customer_name: str = "Decision Test Customer",
    tech_name: str = "Decision Test Tech",
    specialization: str = "Refrigerators and Washing Machines",
    appliance_type: str = "Double-Door Refrigerator",
    slot_date: date = DECISION_TEST_DATE,
    start_t: time = time(10, 0),
    end_t: time = time(11, 30),
    tech_active: bool = True,
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    customer = Customer(
        full_name=customer_name,
        phone=_unique_phone(),
        preferred_language=PreferredLanguage.ENGLISH.value,
        do_not_call=False,
    )
    tech = Technician(
        full_name=tech_name,
        phone=_unique_phone(),
        specialization=specialization,
        is_active=True,
    )
    session.add_all([customer, tech])
    session.commit()

    slot = create_technician_slot(tech.id, slot_date, start_t, end_t, session=session)
    visit = Visit(
        customer_id=customer.id,
        slot_id=None,
        appliance_type=appliance_type,
        problem_description="Appliance issue",
        service_address="24 Koramangala, Bengaluru",
        address_landmark="Near Forum Mall",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)

    if not tech_active:
        tech.is_active = False
        session.commit()

    session.refresh(customer)
    session.refresh(tech)
    session.refresh(slot)
    session.refresh(visit)
    return customer, tech, slot, visit


# ---------------------------------------------------------------------------
# Assignment Case 1 (#1, #23, #24): Confirmed appointment
# ---------------------------------------------------------------------------


def test_case_1_confirmed_appointment_retains_slot_and_logs_decision(
    db_session: Session,
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Pressing 1 confirms visit, retains slot, emits exact one-line reason, and logs to Mongo."""
    customer, tech, slot, visit = _make_booked_visit(db_session)
    service = DecisionService()
    trace_id = f"dec-confirm-{uuid.uuid4().hex[:8]}"

    result = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            calling_agent_result=CallingAgentResult(
                response_type=CallResponseType.CONFIRMATION,
                reply_message="Confirmed",
                pressed_key="1",
                raw_input="1",
                previous_stage=CallStage.AWAITING_MENU_CHOICE,
                next_stage=CallStage.DETAIL_COLLECTION,
                next_action=CallNextAction.PROCEED_TO_DETAIL_COLLECTION,
                target_visit_status=VisitStatus.CONFIRMED,
                reason="Pressed 1",
            ),
            trace_id=trace_id,
        ),
        session=db_session,
    )
    if result.decision_log_id:
        tracked_mongo["decisions"].append(result.decision_log_id)

    assert result.decision == DecisionType.CONFIRM_APPOINTMENT
    assert result.decision_reason == "Customer confirmed availability for the scheduled visit."
    assert result.assigned_slot_id == slot.id
    assert result.assigned_technician_id == tech.id
    assert result.requires_human is False
    assert result.next_action == DecisionNextAction.COMPLETE_CONFIRMED_BOOKING

    db_session.refresh(visit)
    assert visit.status == VisitStatus.CONFIRMED
    assert visit.slot_id == slot.id


# ---------------------------------------------------------------------------
# Assignment Case 2 (#2, #3, #4, #5, #19): Cancel + Waiting-List Reassignment
# ---------------------------------------------------------------------------


def test_case_2_cancellation_reallocates_slot_to_waiting_list_as_pending_and_prevents_duplicates(
    db_session: Session,
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Option 2 frees slot, allocates top waiting customer as PENDING, keeps cancelled history."""
    orig_cust, tech, slot, orig_visit = _make_booked_visit(
        db_session, customer_name="Original Cancelling Customer"
    )
    waiter_cust = Customer(
        full_name="Urgent Waiter Customer",
        phone=_unique_phone(),
        preferred_language="en",
        do_not_call=False,
    )
    db_session.add(waiter_cust)
    db_session.commit()

    wl_entry = WaitingList(
        customer_id=waiter_cust.id,
        requested_date=DECISION_TEST_DATE,
        appliance_type="Double-Door Refrigerator",
        issue_description="Fridge completely warm",
        preferred_time_text="Morning",
        priority=WaitingListPriority.URGENT,
        status=WaitingListStatus.WAITING,
    )
    db_session.add(wl_entry)
    db_session.commit()

    # Step 1: CallService handles Option 2 (releasing slot through scheduler.py).
    init_call = start_call(orig_cust.id, orig_visit.id, session=db_session)
    if init_call.transcript_document_id:
        tracked_mongo["transcripts"].append(init_call.transcript_document_id)
    cancel_call = submit_keypad_response(init_call.session, "2", session=db_session)
    assert cancel_call.released_slot_id == slot.id

    # Step 2: DecisionService allocates the freed slot to waiting-list customer.
    service = DecisionService()
    result = service.execute_decision(
        DecisionInput(
            customer_id=orig_cust.id,
            visit_id=orig_visit.id,
            calling_agent_result=cancel_call.agent_result,
            released_slot_id=cancel_call.released_slot_id,
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if result.decision_log_id:
        tracked_mongo["decisions"].append(result.decision_log_id)

    assert result.decision == DecisionType.CANCEL_AND_REASSIGN_SLOT
    assert result.replacement_visit_id is not None
    assert result.replacement_visit_id != orig_visit.id
    assert result.replacement_customer_id == waiter_cust.id
    assert result.replacement_visit_status == VisitStatus.PENDING_CONFIRMATION
    assert result.assigned_slot_id == slot.id
    assert result.assigned_technician_id == tech.id

    db_session.refresh(orig_visit)
    db_session.refresh(wl_entry)
    db_session.refresh(slot)
    replacement_visit = db_session.get(Visit, result.replacement_visit_id)

    # Original cancelled visit is preserved untouched; replacement is PENDING (not CONFIRMED!).
    assert orig_visit.status == VisitStatus.CANCELLED
    assert orig_visit.slot_id is None
    assert replacement_visit is not None
    assert replacement_visit.status == VisitStatus.PENDING_CONFIRMATION
    assert replacement_visit.slot_id == slot.id
    assert wl_entry.status == WaitingListStatus.ASSIGNED
    assert slot.is_available is False

    # Retrying the same cancellation decision must NOT double-allocate the slot!
    retry = service.execute_decision(
        DecisionInput(
            customer_id=orig_cust.id,
            visit_id=orig_visit.id,
            calling_agent_result=cancel_call.agent_result,
            released_slot_id=cancel_call.released_slot_id,
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if retry.decision_log_id:
        tracked_mongo["decisions"].append(retry.decision_log_id)
    assert retry.execution_metadata.get("duplicate_allocation_prevented") is True


# ---------------------------------------------------------------------------
# Assignment Case 3 (#6, #7, #17, #18): Reschedule Available, Unavailable, No Slot, Inactive Tech
# ---------------------------------------------------------------------------


def test_case_3_reschedule_to_available_and_reject_unavailable_or_inactive(
    db_session: Session,
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Reschedule offers open slots, moves atomically on acceptance, and escalates conflicts."""
    customer, tech, slot_1, visit = _make_booked_visit(
        db_session,
        specialization="Air Conditioners",
        appliance_type="Split Air Conditioner",
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    slot_open = create_technician_slot(
        tech.id, DECISION_TEST_DATE, time(14, 0), time(15, 30), session=db_session
    )
    other_cust, _, slot_taken, _ = _make_booked_visit(
        db_session,
        customer_name="Other AC Customer",
        tech_name="Other AC Tech",
        specialization="Air Conditioners",
        appliance_type="Window Air Conditioner",
        start_t=time(11, 0),
        end_t=time(12, 30),
    )
    assert other_cust.id != customer.id

    service = DecisionService()

    # Step A: Offer alternatives without releasing original slot_1 yet.
    offer_res = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            customer_outcome="reschedule_requested",
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if offer_res.decision_log_id:
        tracked_mongo["decisions"].append(offer_res.decision_log_id)

    assert offer_res.decision == DecisionType.OFFER_RESCHEDULE_SLOTS
    assert any(s.slot_id == slot_open.id for s in offer_res.alternative_slots)
    assert offer_res.assigned_slot_id == slot_1.id
    db_session.refresh(visit)
    assert visit.slot_id == slot_1.id
    assert visit.status == VisitStatus.RESCHEDULE_REQUESTED

    # Step B: Attempt rescheduling to unavailable booked slot_taken -> SCHEDULING_CONFLICT.
    conflict_res = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            customer_outcome="reschedule_requested",
            accepted_target_slot_id=slot_taken.id,
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if conflict_res.decision_log_id:
        tracked_mongo["decisions"].append(conflict_res.decision_log_id)

    assert conflict_res.decision == DecisionType.ESCALATE_TO_HUMAN
    assert conflict_res.escalation_category == EscalationCategory.SCHEDULING_CONFLICT
    assert conflict_res.requires_human is True
    db_session.refresh(visit)
    assert visit.slot_id == slot_1.id

    # Step C: Accept open slot_open -> succeeds atomically via scheduler.py!
    moved_res = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            customer_outcome="reschedule_requested",
            accepted_target_slot_id=slot_open.id,
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if moved_res.decision_log_id:
        tracked_mongo["decisions"].append(moved_res.decision_log_id)

    assert moved_res.decision == DecisionType.RESCHEDULE_APPOINTMENT
    assert moved_res.assigned_slot_id == slot_open.id
    db_session.refresh(visit)
    db_session.refresh(slot_1)
    db_session.refresh(slot_open)
    assert visit.slot_id == slot_open.id
    assert visit.status == VisitStatus.RESCHEDULED
    assert slot_1.is_available is True
    assert slot_open.is_available is False

    # Step D: No compatible available technician on an isolated date -> NO_AVAILABLE_SLOT.
    iso_date = date(2028, 12, 5)
    c_no_slot, _, _, v_no_slot = _make_booked_visit(
        db_session,
        customer_name="No Slot Customer",
        tech_name="Busy Microwave Tech",
        specialization="Microwave Ovens and General Appliances",
        appliance_type="Convection Microwave Oven",
        slot_date=iso_date,
    )
    no_slot_res = service.execute_decision(
        DecisionInput(
            customer_id=c_no_slot.id,
            visit_id=v_no_slot.id,
            customer_outcome="reschedule_requested",
            service_date=iso_date,
        ),
        session=db_session,
    )
    if no_slot_res.decision_log_id:
        tracked_mongo["decisions"].append(no_slot_res.decision_log_id)

    assert no_slot_res.decision == DecisionType.ESCALATE_TO_HUMAN
    assert no_slot_res.escalation_category == EscalationCategory.NO_AVAILABLE_SLOT
    assert no_slot_res.requires_human is True

    # Step E: Inactive technician on target slot -> SCHEDULING_CONFLICT.
    inactive_tech = Technician(
        full_name="Inactive AC Tech",
        phone=_unique_phone(),
        specialization="Air Conditioners",
        is_active=True,
    )
    db_session.add(inactive_tech)
    db_session.commit()
    inactive_slot = create_technician_slot(
        inactive_tech.id, DECISION_TEST_DATE, time(16, 0), time(17, 30), session=db_session
    )
    inactive_tech.is_active = False
    db_session.commit()

    inactive_res = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            customer_outcome="reschedule_requested",
            accepted_target_slot_id=inactive_slot.id,
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if inactive_res.decision_log_id:
        tracked_mongo["decisions"].append(inactive_res.decision_log_id)
    assert inactive_res.decision == DecisionType.ESCALATE_TO_HUMAN
    assert inactive_res.escalation_category == EscalationCategory.SCHEDULING_CONFLICT


# ---------------------------------------------------------------------------
# Assignment Cases 4 & 5 (#9, #10): No-Answer & Invalid-Key Handling
# ---------------------------------------------------------------------------


def test_cases_4_and_5_no_answer_and_invalid_key_handling(
    db_session: Session,
    tracked_mongo: dict[str, list[str]],
) -> None:
    """No-answer leaves visit pending; single invalid key retries, >=3 invalid keys escalate."""
    customer, _, slot, visit = _make_booked_visit(db_session)
    service = DecisionService()

    no_ans = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            customer_outcome="no_answer",
        ),
        session=db_session,
    )
    if no_ans.decision_log_id:
        tracked_mongo["decisions"].append(no_ans.decision_log_id)

    assert no_ans.decision == DecisionType.HOLD_PENDING_NO_ANSWER
    assert (
        no_ans.decision_reason
        == "Customer did not respond; appointment remains pending confirmation."
    )
    assert no_ans.assigned_slot_id == slot.id
    assert no_ans.requires_human is False
    db_session.refresh(visit)
    assert visit.status == VisitStatus.PENDING_CONFIRMATION

    invalid_once = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            customer_outcome="invalid_key",
            invalid_attempts=1,
        ),
        session=db_session,
    )
    if invalid_once.decision_log_id:
        tracked_mongo["decisions"].append(invalid_once.decision_log_id)
    assert invalid_once.decision == DecisionType.RETRY_INVALID_MENU
    assert invalid_once.requires_human is False
    assert invalid_once.next_action == DecisionNextAction.REPEAT_MENU_OPTIONS

    invalid_many = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            customer_outcome="invalid_key",
            invalid_attempts=3,
        ),
        session=db_session,
    )
    if invalid_many.decision_log_id:
        tracked_mongo["decisions"].append(invalid_many.decision_log_id)
    assert invalid_many.decision == DecisionType.ESCALATE_TO_HUMAN
    assert invalid_many.escalation_category == EscalationCategory.UNCLEAR_CUSTOMER_RESPONSE
    assert invalid_many.requires_human is True


# ---------------------------------------------------------------------------
# Assignment Case 6 (#11): Customer Changes Mind After Confirmation
# ---------------------------------------------------------------------------


def test_case_6_customer_changes_mind_after_confirmation(
    db_session: Session,
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Press 1 then 'Actually, I will not be home.' preserves confirmation and reschedules."""
    customer, _, slot, visit = _make_booked_visit(db_session)
    init_call = start_call(customer.id, visit.id, session=db_session)
    if init_call.transcript_document_id:
        tracked_mongo["transcripts"].append(init_call.transcript_document_id)

    confirmed = submit_keypad_response(init_call.session, "1", session=db_session)
    reconsidered = submit_customer_message(
        confirmed.session, "Actually, I will not be home.", session=db_session
    )

    service = DecisionService()
    result = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            calling_agent_result=reconsidered.agent_result,
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if result.decision_log_id:
        tracked_mongo["decisions"].append(result.decision_log_id)

    assert result.decision == DecisionType.RECONSIDER_CONFIRMED_VISIT
    assert result.assigned_slot_id == slot.id
    db_session.refresh(visit)
    assert visit.status == VisitStatus.RESCHEDULE_REQUESTED
    assert visit.slot_id == slot.id

    call_rows = db_session.execute(
        select(CallResponse)
        .where(CallResponse.visit_id == visit.id)
        .order_by(CallResponse.id.asc())
    ).scalars().all()
    assert [r.response_type for r in call_rows] == [
        CallResponseType.CONFIRMATION,
        CallResponseType.RESCHEDULING,
    ]


# ---------------------------------------------------------------------------
# Assignment Case 7 (#12, #13, #19, #25): Burning Smell / Smoke / Electric Danger
# ---------------------------------------------------------------------------


def test_case_7_urgent_safety_burning_smell_and_smoke_escalation_deduped(
    db_session: Session,
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Burning smell and smoke/sparks escalate as CRITICAL URGENT_SAFETY without duplicates."""
    customer, _, slot, visit = _make_booked_visit(db_session)
    service = DecisionService()
    trace_id = f"safety-{uuid.uuid4().hex[:8]}"

    detail_burning = DetailAgentResult(
        customer_response="Flagged urgent safety concern.",
        extraction=DetailExtraction(
            appliance_problem="Strong burning smell and smoke from motor",
            urgency_level=UrgencyLevel.CRITICAL,
            safety_flags=["burning_smell", "smoke"],
        ),
        is_complete=False,
        requires_human=True,
        urgency_level=UrgencyLevel.CRITICAL,
        next_action=DetailNextAction.ESCALATE_URGENT_SAFETY,
    )

    first = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            detail_agent_result=detail_burning,
            trace_id=trace_id,
        ),
        session=db_session,
    )
    if first.decision_log_id:
        tracked_mongo["decisions"].append(first.decision_log_id)

    assert first.decision == DecisionType.ESCALATE_TO_HUMAN
    assert first.requires_human is True
    assert first.urgency_level == UrgencyLevel.CRITICAL
    assert first.escalation_category == EscalationCategory.URGENT_SAFETY
    assert first.assigned_slot_id == slot.id
    assert first.decision_log_id is not None

    db_session.refresh(visit)
    assert visit.status == VisitStatus.ESCALATED
    assert visit.slot_id == slot.id

    # Re-evaluating the exact same escalation must NOT create a duplicate MongoDB record!
    duplicate = service.execute_decision(
        DecisionInput(
            customer_id=customer.id,
            visit_id=visit.id,
            detail_agent_result=detail_burning,
            trace_id=trace_id,
        ),
        session=db_session,
    )
    assert duplicate.decision_log_id == first.decision_log_id
    assert duplicate.execution_metadata.get("duplicate_log_prevented") is True

    count = get_agent_decision_logs_collection().count_documents(
        {
            "agent_name": "decision_agent",
            "customer_id": customer.id,
            "visit_id": visit.id,
        }
    )
    assert count == 1


# ---------------------------------------------------------------------------
# Assignment Case 8 (#8, #14, #15, #16): Unclear Time, Unsupported RAG, Do-Not-Call, No Waiter
# ---------------------------------------------------------------------------


def test_case_8_unclear_time_unsupported_rag_do_not_call_and_no_waitlist(
    db_session: Session,
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Covers unclear preferred time, unsupported RAG question, DNC enforcement, and empty WL."""
    service = DecisionService()

    # 8a. Unclear preferred time ("Come sometime after lunch, maybe.")
    c1, _, slot1, v1 = _make_booked_visit(db_session, start_t=time(9, 0), end_t=time(10, 30))
    unclear_detail = DetailAgentResult(
        customer_response="Please clarify your time window.",
        extraction=DetailExtraction(
            appliance_problem="Fridge not cooling",
            address_landmark="Near Station",
            preferred_time_text="Come sometime after lunch, maybe.",
            preferred_time_is_clear=False,
            requires_clarification=True,
        ),
        is_complete=False,
        requires_clarification=True,
        requires_human=False,
        next_action=DetailNextAction.ASK_FOR_CLARIFICATION,
    )
    clarify_res = service.execute_decision(
        DecisionInput(
            customer_id=c1.id,
            visit_id=v1.id,
            detail_agent_result=unclear_detail,
            clarification_attempts=0,
        ),
        session=db_session,
    )
    if clarify_res.decision_log_id:
        tracked_mongo["decisions"].append(clarify_res.decision_log_id)
    assert clarify_res.decision == DecisionType.REQUEST_CLARIFICATION
    assert clarify_res.assigned_slot_id == slot1.id

    escalate_unclear = service.execute_decision(
        DecisionInput(
            customer_id=c1.id,
            visit_id=v1.id,
            detail_agent_result=unclear_detail,
            clarification_attempts=2,
        ),
        session=db_session,
    )
    if escalate_unclear.decision_log_id:
        tracked_mongo["decisions"].append(escalate_unclear.decision_log_id)
    assert escalate_unclear.decision == DecisionType.ESCALATE_TO_HUMAN
    assert escalate_unclear.escalation_category == EscalationCategory.UNCLEAR_CUSTOMER_RESPONSE

    # 8b. Unsupported RAG repair question (compressor replacement cost)
    rag_res = service.execute_decision(
        DecisionInput(
            customer_id=c1.id,
            visit_id=v1.id,
            rag_result=RAGAnswerResult(
                answer="I don't have reliable pricing information.",
                is_supported=False,
                requires_human=True,
                handoff_reason="Refrigerator compressor replacement is not in price_list.md.",
                urgency_level=UrgencyLevel.MEDIUM,
                top_relevance_score=0.37,
                relevance_threshold=0.42,
            ),
            conversation_context=["How much does refrigerator compressor replacement cost?"],
        ),
        session=db_session,
    )
    if rag_res.decision_log_id:
        tracked_mongo["decisions"].append(rag_res.decision_log_id)
    assert rag_res.decision == DecisionType.ESCALATE_TO_HUMAN
    assert rag_res.escalation_category == EscalationCategory.UNSUPPORTED_RAG_QUESTION
    assert rag_res.requires_human is True

    # 8c. Do-not-call enforcement persists flag and blocks future calls
    c2, _, _, v2 = _make_booked_visit(
        db_session, customer_name="DNC Customer", start_t=time(11, 0), end_t=time(12, 30)
    )
    dnc_res = service.execute_decision(
        DecisionInput(
            customer_id=c2.id,
            visit_id=v2.id,
            customer_outcome="do_not_call",
        ),
        session=db_session,
    )
    if dnc_res.decision_log_id:
        tracked_mongo["decisions"].append(dnc_res.decision_log_id)
    assert dnc_res.decision == DecisionType.RESPECT_DO_NOT_CALL
    assert dnc_res.next_action == DecisionNextAction.STOP_AUTOMATED_OUTREACH
    db_session.refresh(c2)
    assert c2.do_not_call is True
    with pytest.raises(CustomerDoNotCallError):
        start_call(c2.id, v2.id, session=db_session)

    # 8d. Cancellation with NO suitable waiting-list candidate leaves slot open cleanly
    c3, _, slot3, v3 = _make_booked_visit(
        db_session,
        customer_name="No Waiter Customer",
        tech_name="Specialized Chimney Tech",
        specialization="Kitchen Chimneys",
        appliance_type="Kitchen Chimney",
        start_t=time(15, 0),
        end_t=time(16, 30),
    )
    no_wl_res = service.execute_decision(
        DecisionInput(
            customer_id=c3.id,
            visit_id=v3.id,
            customer_outcome="cancelled",
            service_date=DECISION_TEST_DATE,
        ),
        session=db_session,
    )
    if no_wl_res.decision_log_id:
        tracked_mongo["decisions"].append(no_wl_res.decision_log_id)
    assert no_wl_res.decision == DecisionType.CANCEL_SLOT_RELEASED_NO_WAITLIST
    assert no_wl_res.next_action == DecisionNextAction.LEAVE_SLOT_OPEN
    db_session.refresh(slot3)
    assert slot3.is_available is True


# ---------------------------------------------------------------------------
# #20 & #21: Real PostgreSQL Concurrency Safety & Transaction Rollback
# ---------------------------------------------------------------------------


def test_concurrent_freed_slot_reallocation_creates_exactly_one_replacement() -> None:
    """Two threads racing to reallocate the same freed slot produce exactly 1 replacement visit."""
    created_customer_ids: list[int] = []
    created_tech_ids: list[int] = []
    created_slot_ids: list[int] = []
    created_visit_ids: list[int] = []
    created_wl_ids: list[int] = []
    created_mongo_ids: list[str] = []

    try:
        with get_db_session() as setup:
            tech = Technician(
                full_name="Concurrent Realloc Tech",
                phone=_unique_phone(),
                specialization="Air Conditioners",
                is_active=True,
            )
            orig_cust = Customer(full_name="Cancelling Racer", phone=_unique_phone())
            waiter_a = Customer(full_name="Waiter A", phone=_unique_phone())
            waiter_b = Customer(full_name="Waiter B", phone=_unique_phone())
            setup.add_all([tech, orig_cust, waiter_a, waiter_b])
            setup.commit()

            slot = create_technician_slot(
                tech.id, DECISION_CONC_DATE, time(10, 0), time(11, 30), session=setup
            )
            orig_visit = Visit(
                customer_id=orig_cust.id,
                slot_id=None,
                appliance_type="Split AC",
                service_address="10 MG Road, Bengaluru",
                status=VisitStatus.CANCELLED,
            )
            wl_a = WaitingList(
                customer_id=waiter_a.id,
                requested_date=DECISION_CONC_DATE,
                appliance_type="Split AC",
                issue_description="AC not cooling",
                preferred_time_text="Morning",
                priority=WaitingListPriority.URGENT,
                status=WaitingListStatus.WAITING,
            )
            wl_b = WaitingList(
                customer_id=waiter_b.id,
                requested_date=DECISION_CONC_DATE,
                appliance_type="Split AC",
                issue_description="AC leaking",
                preferred_time_text="Morning",
                priority=WaitingListPriority.URGENT,
                status=WaitingListStatus.WAITING,
            )
            setup.add_all([orig_visit, wl_a, wl_b])
            setup.commit()

            created_tech_ids.append(tech.id)
            created_slot_ids.append(slot.id)
            created_customer_ids.extend([orig_cust.id, waiter_a.id, waiter_b.id])
            created_visit_ids.append(orig_visit.id)
            created_wl_ids.extend([wl_a.id, wl_b.id])
            freed_slot_id = slot.id
            orig_cust_id, orig_visit_id = orig_cust.id, orig_visit.id

        barrier = threading.Barrier(2)
        service = DecisionService(log_decisions_to_mongo=False)

        def _race() -> DecisionType:
            barrier.wait(timeout=5)
            res = service.execute_decision(
                DecisionInput(
                    customer_id=orig_cust_id,
                    visit_id=orig_visit_id,
                    customer_outcome="cancelled",
                    released_slot_id=freed_slot_id,
                    service_date=DECISION_CONC_DATE,
                )
            )
            if res.replacement_visit_id is not None:
                created_visit_ids.append(res.replacement_visit_id)
            return res.decision

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_race)
            f2 = pool.submit(_race)
            outcomes = [f1.result(timeout=15), f2.result(timeout=15)]

        assert outcomes.count(DecisionType.CANCEL_AND_REASSIGN_SLOT) == 1
        assert outcomes.count(DecisionType.CANCEL_SLOT_RELEASED_NO_WAITLIST) == 1

        with get_db_session() as verify:
            holders = verify.execute(
                select(Visit).where(Visit.slot_id == freed_slot_id)
            ).scalars().all()
            assert len(holders) == 1
            assert holders[0].status == VisitStatus.PENDING_CONFIRMATION
    finally:
        if created_mongo_ids:
            get_agent_decision_logs_collection().delete_many(
                {"_id": {"$in": [ObjectId(i) for i in created_mongo_ids]}}
            )
        with get_db_session() as cleanup:
            if created_visit_ids:
                cleanup.execute(
                    delete(CallResponse).where(CallResponse.visit_id.in_(created_visit_ids))
                )
                cleanup.execute(delete(Visit).where(Visit.id.in_(created_visit_ids)))
            if created_wl_ids:
                cleanup.execute(delete(WaitingList).where(WaitingList.id.in_(created_wl_ids)))
            if created_slot_ids:
                cleanup.execute(
                    delete(TechnicianSlot).where(TechnicianSlot.id.in_(created_slot_ids))
                )
            if created_tech_ids:
                cleanup.execute(delete(Technician).where(Technician.id.in_(created_tech_ids)))
            if created_customer_ids:
                cleanup.execute(delete(Customer).where(Customer.id.in_(created_customer_ids)))
            cleanup.commit()


def test_transaction_rollback_on_confirm_commit_failure() -> None:
    """Simulated PostgreSQL commit error rolls back cleanly with zero partial mutation."""
    created_ids: dict[str, list[int]] = {"cust": [], "tech": [], "slot": [], "visit": []}
    try:
        with get_db_session() as setup:
            c, t, s, v = _make_booked_visit(setup, slot_date=DECISION_CONC_DATE)
            created_ids["cust"].append(c.id)
            created_ids["tech"].append(t.id)
            created_ids["slot"].append(s.id)
            created_ids["visit"].append(v.id)
            cust_id, visit_id = c.id, v.id

        service = DecisionService(log_decisions_to_mongo=False)
        with patch.object(
            Session,
            "commit",
            side_effect=OperationalError("COMMIT", {}, Exception("Simulated PG failure")),
        ):
            with pytest.raises(DecisionPersistenceError):
                service.execute_decision(
                    DecisionInput(
                        customer_id=cust_id,
                        visit_id=visit_id,
                        customer_outcome="confirmed",
                    )
                )

        with get_db_session() as verify:
            v_after = verify.get(Visit, visit_id)
            assert v_after is not None
            assert v_after.status == VisitStatus.PENDING_CONFIRMATION
    finally:
        with get_db_session() as cleanup:
            cleanup.execute(delete(Visit).where(Visit.id.in_(created_ids["visit"])))
            cleanup.execute(delete(TechnicianSlot).where(TechnicianSlot.id.in_(created_ids["slot"])))
            cleanup.execute(delete(Technician).where(Technician.id.in_(created_ids["tech"])))
            cleanup.execute(delete(Customer).where(Customer.id.in_(created_ids["cust"])))
            cleanup.commit()


# ---------------------------------------------------------------------------
# #22 & #26: Technician Schedule Generation & LangGraph Node Compatibility
# ---------------------------------------------------------------------------


def test_build_tomorrow_schedule_statistics_never_count_unassigned_as_confirmed(
    db_session: Session,
) -> None:
    """Schedule builder aggregates technician groups and accurate operational summary counts."""
    schedule_date = date(2028, 12, 12)
    c1, tech, _, v_confirmed = _make_booked_visit(
        db_session, slot_date=schedule_date, start_t=time(9, 0), end_t=time(10, 30)
    )
    v_confirmed.status = VisitStatus.CONFIRMED
    create_technician_slot(
        tech.id, schedule_date, time(11, 0), time(12, 30), session=db_session
    )
    unassigned_cancelled = Visit(
        customer_id=c1.id,
        slot_id=None,
        appliance_type="Microwave",
        service_address="24 Koramangala, Bengaluru",
        status=VisitStatus.CANCELLED,
    )
    unassigned_escalated = Visit(
        customer_id=c1.id,
        slot_id=None,
        appliance_type="Split AC",
        service_address="24 Koramangala, Bengaluru",
        status=VisitStatus.ESCALATED,
    )
    db_session.add_all([unassigned_cancelled, unassigned_escalated])
    db_session.commit()

    service = DecisionService()
    schedule = service.build_tomorrow_schedule(
        service_date=schedule_date, include_mongo_escalations=False, session=db_session
    )

    assert schedule.service_date == schedule_date
    assert schedule.summary.total_booked_visits == 1
    assert schedule.summary.confirmed_visits == 1
    assert schedule.summary.pending_confirmations == 0
    assert schedule.summary.total_available_slots == 1
    assert schedule.summary.cancelled_visits >= 1
    assert schedule.summary.visits_requiring_human >= 1


def test_decision_agent_langgraph_node_compatibility() -> None:
    """`decision_agent_node` accepts structured dict state and emits deterministic updates."""
    output = decision_agent_node(
        {
            "customer_id": 1,
            "visit_id": 10,
            "customer_outcome": "no_answer",
            "current_slot_id": 5,
        }
    )
    assert output["decision"] == DecisionType.HOLD_PENDING_NO_ANSWER
    assert (
        output["decision_reason"]
        == "Customer did not respond; appointment remains pending confirmation."
    )
    assert output["requires_human"] is False
    assert output["next_action"] == DecisionNextAction.WAIT_FOR_RETRY_OR_FOLLOWUP

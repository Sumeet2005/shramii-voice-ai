"""Comprehensive integration tests for the Shramii Voice AI Calling Agent.

All PostgreSQL mutations run inside rolled-back test transactions and all
MongoDB transcript documents created during tests are explicitly tracked and
deleted in teardown, leaving existing seeded demonstration data intact.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Generator
from datetime import date, time
from unittest.mock import patch

import pytest
from bson import ObjectId
from pymongo.errors import PyMongoError
from sqlalchemy.orm import Session

from agents.calling_agent import calling_agent_node
from agents.schemas.calling import CallNextAction, CallStage
from database.connection import get_engine
from database.enums import (
    CallResponseType,
    CommunicationChannel,
    PreferredLanguage,
    SpeakerRole,
    VisitStatus,
)
from database.init_db import initialize_databases
from database.models import Customer, Technician, TechnicianSlot, Visit
from database.mongodb import get_call_transcripts_collection
from services import call_service as call_service_module
from services.call_service import (
    CustomerDoNotCallError,
    CustomerNotFound,
    InvalidCallStateError,
    get_call_transcript,
    list_customer_call_responses,
    simulate_no_answer,
    start_call,
    submit_customer_message,
    submit_keypad_response,
)
from services.scheduler import VisitNotFound, create_technician_slot, reserve_slot

CALL_TEST_DATE = date(2028, 8, 12)


def _unique_phone(prefix: str = "+9197") -> str:
    """Generate a unique synthetic phone number for isolated test records."""
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


@pytest.fixture(scope="module", autouse=True)
def ensure_databases_ready() -> None:
    """Ensure PostgreSQL tables, migrations, and MongoDB collections exist."""
    initialize_databases()


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Yield an isolated SQLAlchemy session rolled back completely after each test."""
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
def tracked_transcripts() -> Generator[list[str], None, None]:
    """Track MongoDB transcript IDs created in a test and delete only those on teardown."""
    created_ids: list[str] = []
    try:
        yield created_ids
    finally:
        if created_ids:
            coll = get_call_transcripts_collection()
            valid_oids = [ObjectId(doc_id) for doc_id in created_ids if doc_id]
            if valid_oids:
                coll.delete_many({"_id": {"$in": valid_oids}})


def _setup_booked_visit(
    session: Session,
    *,
    customer_name: str = "Test Caller",
    language: str = PreferredLanguage.ENGLISH.value,
    do_not_call: bool = False,
    appliance_type: str = "Front-Load Washing Machine",
    specialization: str = "Refrigerators and Washing Machines",
    visit_status: VisitStatus = VisitStatus.PENDING_CONFIRMATION,
    slot_start: time = time(10, 0),
    slot_end: time = time(11, 30),
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    """Create an isolated customer, technician, slot, and booked visit."""
    customer = Customer(
        full_name=customer_name,
        phone=_unique_phone(),
        email=f"{uuid.uuid4().hex[:8]}@example.com",
        preferred_language=language,
        do_not_call=do_not_call,
    )
    technician = Technician(
        full_name="Test Technician",
        phone=_unique_phone(),
        specialization=specialization,
        is_active=True,
    )
    session.add_all([customer, technician])
    session.commit()

    slot = create_technician_slot(
        technician.id, CALL_TEST_DATE, slot_start, slot_end, session=session
    )
    visit = Visit(
        customer_id=customer.id,
        slot_id=None,
        appliance_type=appliance_type,
        problem_description="Test appliance malfunction",
        service_address="101 Indiranagar, Bengaluru",
        address_landmark="Near Metro Station",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()

    reserve_slot(visit.id, slot.id, session=session)
    if visit_status != VisitStatus.PENDING_CONFIRMATION:
        visit.status = visit_status
        session.commit()

    session.refresh(customer)
    session.refresh(slot)
    session.refresh(visit)
    return customer, technician, slot, visit


# ---------------------------------------------------------------------------
# 1. Successful call initialization & greeting
# ---------------------------------------------------------------------------


def test_start_call_initialization_and_greeting(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Starting a call loads the upcoming visit, emits the required menu, and logs to MongoDB."""
    customer, _, slot, visit = _setup_booked_visit(db_session, customer_name="Ananya Test")
    trace_id = f"trace-{uuid.uuid4().hex[:10]}"

    outcome = start_call(
        customer.id,
        channel=CommunicationChannel.STREAMLIT_SIMULATOR,
        langsmith_trace_id=trace_id,
        session=db_session,
    )
    if outcome.transcript_document_id:
        tracked_transcripts.append(outcome.transcript_document_id)

    assert outcome.postgres_persisted is True
    assert outcome.mongodb_persisted is True
    assert outcome.persistence_warning is None
    assert outcome.session.visit_id == visit.id
    assert outcome.session.slot_id == slot.id
    assert outcome.next_stage == CallStage.AWAITING_MENU_CHOICE
    assert outcome.next_action == CallNextAction.WAIT_FOR_CUSTOMER
    assert "Shramii appliance repair service" in outcome.reply_message
    assert "Press 1 to confirm tomorrow's visit." in outcome.reply_message
    assert "Press 2 to cancel your visit." in outcome.reply_message
    assert "Press 3 to reschedule your visit." in outcome.reply_message

    transcript = get_call_transcript(outcome.transcript_document_id)
    assert transcript is not None
    assert transcript["customer_id"] == customer.id
    assert transcript["visit_id"] == visit.id
    assert transcript["langsmith_trace_id"] == trace_id
    assert len(transcript["messages"]) == 1
    assert transcript["messages"][0]["speaker"] == SpeakerRole.AGENT.value


# ---------------------------------------------------------------------------
# 2. Customer presses 1 (Confirm)
# ---------------------------------------------------------------------------


def test_option_1_confirm_preserves_slot_and_moves_to_detail_collection(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Pressing 1 confirms the visit, keeps the slot, persists PG + Mongo, and routes to details."""
    customer, _, slot, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    outcome = submit_keypad_response(init_outcome.session, "1", session=db_session)

    assert outcome.visit_status == VisitStatus.CONFIRMED
    assert outcome.slot_id == slot.id
    assert outcome.released_slot_id is None
    assert outcome.next_stage == CallStage.DETAIL_COLLECTION
    assert outcome.next_action == CallNextAction.PROCEED_TO_DETAIL_COLLECTION
    assert "confirmed" in outcome.reply_message.lower()
    assert outcome.call_response_id is not None

    db_session.refresh(visit)
    db_session.refresh(slot)
    assert visit.status == VisitStatus.CONFIRMED
    assert visit.slot_id == slot.id
    assert slot.is_available is False

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 1
    assert responses[0].response_type == CallResponseType.CONFIRMATION
    assert responses[0].pressed_key == "1"

    transcript = get_call_transcript(outcome.transcript_document_id)
    assert transcript is not None
    assert [m["speaker"] for m in transcript["messages"]] == [
        SpeakerRole.AGENT.value,
        SpeakerRole.CUSTOMER.value,
        SpeakerRole.AGENT.value,
    ]


# ---------------------------------------------------------------------------
# 3 & 12. Customer presses 2 (Cancel via scheduler.py)
# ---------------------------------------------------------------------------


def test_option_2_cancel_releases_slot_via_scheduler_and_preserves_history(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Pressing 2 records cancellation, invokes scheduler.release_slot, and preserves history."""
    customer, _, slot, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    with patch.object(
        call_service_module, "release_slot", wraps=call_service_module.release_slot
    ) as spy_release:
        outcome = submit_keypad_response(init_outcome.session, "2", session=db_session)
        assert spy_release.call_count == 1
        assert spy_release.call_args.args[0] == visit.id

    assert outcome.visit_status == VisitStatus.CANCELLED
    assert outcome.slot_id is None
    assert outcome.released_slot_id == slot.id
    assert outcome.next_stage == CallStage.CANCELLED
    assert outcome.next_action == CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION
    assert "cancelled" in outcome.reply_message.lower()

    db_session.refresh(visit)
    db_session.refresh(slot)
    assert visit.status == VisitStatus.CANCELLED
    assert visit.slot_id is None
    assert slot.is_available is True

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 1
    assert responses[0].response_type == CallResponseType.CANCELLATION
    assert responses[0].pressed_key == "2"


# ---------------------------------------------------------------------------
# 4 & 13. Customer presses 3 (Reschedule preserves existing slot)
# ---------------------------------------------------------------------------


def test_option_3_reschedule_preserves_slot_and_requests_preferred_time(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Pressing 3 marks reschedule_requested while preserving the assigned slot until rebooked."""
    customer, _, slot, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    outcome = submit_keypad_response(init_outcome.session, "3", session=db_session)

    assert outcome.visit_status == VisitStatus.RESCHEDULE_REQUESTED
    assert outcome.slot_id == slot.id
    assert outcome.released_slot_id is None
    assert outcome.next_stage == CallStage.AWAITING_RESCHEDULE_TIME
    assert outcome.next_action == CallNextAction.COLLECT_RESCHEDULE_PREFERENCE
    assert "preferred date and time" in outcome.reply_message.lower()

    db_session.refresh(visit)
    db_session.refresh(slot)
    assert visit.status == VisitStatus.RESCHEDULE_REQUESTED
    assert visit.slot_id == slot.id
    assert slot.is_available is False

    # Customer then provides preferred new time text; slot still remains preserved.
    followup = submit_customer_message(
        outcome.session, "Next Wednesday afternoon around 3 PM", session=db_session
    )
    assert followup.slot_id == slot.id
    db_session.refresh(visit)
    assert visit.preferred_time_text == "Next Wednesday afternoon around 3 PM"

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 2
    assert all(r.response_type == CallResponseType.RESCHEDULING for r in responses)


# ---------------------------------------------------------------------------
# 5 & 6. Invalid key 7 & multiple invalid attempts
# ---------------------------------------------------------------------------


def test_invalid_key_7_and_multiple_invalid_attempts_all_saved(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Every invalid key is saved in PG, keeps visit status unchanged, and repeats choices."""
    customer, _, slot, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    first_invalid = submit_keypad_response(init_outcome.session, "7", session=db_session)
    assert first_invalid.visit_status == VisitStatus.PENDING_CONFIRMATION
    assert first_invalid.slot_id == slot.id
    assert first_invalid.session.invalid_attempts == 1
    assert first_invalid.next_stage == CallStage.AWAITING_MENU_CHOICE
    assert "not a valid option" in first_invalid.reply_message.lower()
    assert "Press 1" in first_invalid.reply_message

    second_invalid = submit_keypad_response(first_invalid.session, "9", session=db_session)
    assert second_invalid.visit_status == VisitStatus.PENDING_CONFIRMATION
    assert second_invalid.session.invalid_attempts == 2

    # Customer can still choose a valid option afterward.
    confirmed = submit_keypad_response(second_invalid.session, "1", session=db_session)
    assert confirmed.visit_status == VisitStatus.CONFIRMED

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert [r.response_type for r in responses] == [
        CallResponseType.INVALID_KEY,
        CallResponseType.INVALID_KEY,
        CallResponseType.CONFIRMATION,
    ]
    assert [r.pressed_key for r in responses] == ["7", "9", "1"]


# ---------------------------------------------------------------------------
# 7. No-answer handling
# ---------------------------------------------------------------------------


def test_no_answer_saved_and_keeps_appointment_unchanged(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Simulated no-answer records NO_ANSWER in PG + Mongo and does not confirm or alter visit."""
    customer, _, slot, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    outcome = simulate_no_answer(init_outcome.session, session=db_session)

    assert outcome.visit_status == VisitStatus.PENDING_CONFIRMATION
    assert outcome.slot_id == slot.id
    assert outcome.next_stage == CallStage.NO_ANSWER
    assert outcome.next_action == CallNextAction.END_CALL_NO_ANSWER

    db_session.refresh(visit)
    assert visit.status == VisitStatus.PENDING_CONFIRMATION
    assert visit.slot_id == slot.id

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 1
    assert responses[0].response_type == CallResponseType.NO_ANSWER


# ---------------------------------------------------------------------------
# 8 & 9. Do-not-call request persists & blocks future automated calls
# ---------------------------------------------------------------------------


def test_do_not_call_request_persists_and_blocks_future_calls(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Saying 'Do not call me again.' sets customers.do_not_call=True and blocks future calls."""
    customer, _, _, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    outcome = submit_customer_message(
        init_outcome.session, "Do not call me again.", session=db_session
    )

    assert outcome.do_not_call is True
    assert outcome.next_stage == CallStage.DO_NOT_CALL
    assert outcome.next_action == CallNextAction.END_CALL_DO_NOT_CALL
    assert "do not call" in outcome.reply_message.lower()

    db_session.refresh(customer)
    assert customer.do_not_call is True

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 1
    assert responses[0].response_type == CallResponseType.DO_NOT_CALL

    # Any future automated calling attempt MUST be blocked.
    with pytest.raises(CustomerDoNotCallError):
        start_call(customer.id, visit.id, session=db_session)


# ---------------------------------------------------------------------------
# 10. Unknown customer price question -> RAG routing without invented price
# ---------------------------------------------------------------------------


def test_unknown_price_question_routes_to_rag_without_inventing_price(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Pricing questions are logged, flagged for RAG, and never receive fabricated quotes."""
    customer, _, slot, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    question = "How much will my washing machine repair cost?"
    outcome = submit_customer_message(init_outcome.session, question, session=db_session)

    assert outcome.agent_result is not None
    assert outcome.agent_result.response_type == CallResponseType.CUSTOMER_QUESTION
    assert outcome.agent_result.requires_rag is True
    assert outcome.next_stage == CallStage.RAG_QUESTION_ROUTED
    assert outcome.next_action == CallNextAction.ROUTE_TO_RAG_QA
    assert outcome.visit_status == VisitStatus.PENDING_CONFIRMATION
    assert outcome.slot_id == slot.id

    # Reply must NOT invent any rupee/currency amount.
    assert not re.search(r"(?:₹|rs\.?|inr|\$)\s*\d+", outcome.reply_message, re.IGNORECASE)

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 1
    assert responses[0].response_type == CallResponseType.CUSTOMER_QUESTION
    assert responses[0].raw_input == question

    transcript = get_call_transcript(outcome.transcript_document_id)
    assert transcript is not None
    assert any(m["message_content"] == question for m in transcript["messages"])


# ---------------------------------------------------------------------------
# 11. Change of mind after confirmation
# ---------------------------------------------------------------------------


def test_change_of_mind_after_confirmation_preserves_audit_and_routes_reschedule(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """After pressing 1, saying 'Actually, I will not be home.' flags reconsideration."""
    customer, _, slot, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    confirm_outcome = submit_keypad_response(init_outcome.session, "1", session=db_session)
    assert confirm_outcome.visit_status == VisitStatus.CONFIRMED

    reconsider_outcome = submit_customer_message(
        confirm_outcome.session,
        "Actually, I will not be home.",
        session=db_session,
    )

    assert reconsider_outcome.agent_result is not None
    assert reconsider_outcome.agent_result.requires_reconsideration is True
    assert reconsider_outcome.visit_status == VisitStatus.RESCHEDULE_REQUESTED
    assert reconsider_outcome.slot_id == slot.id
    assert reconsider_outcome.next_stage == CallStage.AWAITING_RESCHEDULE_TIME
    assert reconsider_outcome.next_action == CallNextAction.COLLECT_RESCHEDULE_PREFERENCE

    # Original confirmation response MUST remain preserved alongside the new message.
    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 2
    assert responses[0].response_type == CallResponseType.CONFIRMATION
    assert responses[0].pressed_key == "1"
    assert responses[1].response_type == CallResponseType.RESCHEDULING
    assert responses[1].raw_input == "Actually, I will not be home."


# ---------------------------------------------------------------------------
# 16 & 17. Missing customer and missing visit
# ---------------------------------------------------------------------------


def test_missing_customer_and_missing_visit_errors(db_session: Session) -> None:
    """Invalid customer IDs and missing visits raise explicit domain exceptions."""
    with pytest.raises(CustomerNotFound):
        start_call(999_999_999, session=db_session)

    customer_without_visit = Customer(
        full_name="No Visit Customer",
        phone=_unique_phone(),
        do_not_call=False,
    )
    db_session.add(customer_without_visit)
    db_session.commit()

    with pytest.raises(VisitNotFound):
        start_call(customer_without_visit.id, session=db_session)

    with pytest.raises(VisitNotFound):
        start_call(customer_without_visit.id, visit_id=999_999_999, session=db_session)


# ---------------------------------------------------------------------------
# 18. Repeated or invalid state transitions
# ---------------------------------------------------------------------------


def test_repeated_and_invalid_state_transitions_rejected(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Cannot call/confirm cancelled visits, submit on ended calls, or double-confirm."""
    customer, _, _, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    # Cancel visit -> session ends.
    cancel_outcome = submit_keypad_response(init_outcome.session, "2", session=db_session)
    assert cancel_outcome.visit_status == VisitStatus.CANCELLED

    # Submitting option 1 on the ended cancelled session must be rejected.
    with pytest.raises(InvalidCallStateError):
        submit_keypad_response(cancel_outcome.session, "1", session=db_session)

    # Starting a new call for a cancelled visit must also be rejected.
    with pytest.raises(InvalidCallStateError):
        start_call(customer.id, visit.id, session=db_session)

    # Starting a call for a completed visit must be rejected.
    completed_cust, _, _, completed_visit = _setup_booked_visit(
        db_session,
        visit_status=VisitStatus.COMPLETED,
        slot_start=time(13, 0),
        slot_end=time(14, 30),
    )
    with pytest.raises(InvalidCallStateError):
        start_call(completed_cust.id, completed_visit.id, session=db_session)

    # Pressing 1 twice on an already-confirmed call session must be rejected.
    c2, _, _, v2 = _setup_booked_visit(
        db_session, slot_start=time(15, 0), slot_end=time(16, 30)
    )
    s2 = start_call(c2.id, v2.id, session=db_session)
    if s2.transcript_document_id:
        tracked_transcripts.append(s2.transcript_document_id)
    c2_confirmed = submit_keypad_response(s2.session, "1", session=db_session)
    with pytest.raises(InvalidCallStateError):
        submit_keypad_response(c2_confirmed.session, "1", session=db_session)


# ---------------------------------------------------------------------------
# 19. MongoDB persistence failure after PostgreSQL success
# ---------------------------------------------------------------------------


def test_mongodb_failure_after_postgres_success_returns_warning_and_keeps_pg_record(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """When MongoDB fails after PG commit, return explicit warning and preserve PG record."""
    customer, _, _, visit = _setup_booked_visit(db_session)
    init_outcome = start_call(customer.id, visit.id, session=db_session)
    if init_outcome.transcript_document_id:
        tracked_transcripts.append(init_outcome.transcript_document_id)

    with patch.object(
        call_service_module,
        "get_call_transcripts_collection",
        side_effect=PyMongoError("Simulated MongoDB outage"),
    ):
        outcome = submit_keypad_response(init_outcome.session, "1", session=db_session)

    assert outcome.postgres_persisted is True
    assert outcome.mongodb_persisted is False
    assert outcome.persistence_warning is not None
    assert "mongodb" in outcome.persistence_warning.lower()
    assert "retry" in outcome.persistence_warning.lower()
    assert "password" not in outcome.persistence_warning.lower()
    assert outcome.visit_status == VisitStatus.CONFIRMED

    # PostgreSQL CallResponse and Visit status MUST remain persisted.
    db_session.refresh(visit)
    assert visit.status == VisitStatus.CONFIRMED
    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 1
    assert responses[0].response_type == CallResponseType.CONFIRMATION


# ---------------------------------------------------------------------------
# 20. Customer language preference respected (Hindi & Hinglish)
# ---------------------------------------------------------------------------


def test_customer_language_preference_hindi_and_hinglish_respected(
    db_session: Session,
    tracked_transcripts: list[str],
) -> None:
    """Greeting, replies, and stored MongoDB transcripts honor customer's preferred_language."""
    hindi_cust, _, _, hindi_visit = _setup_booked_visit(
        db_session,
        customer_name="Rohit Hindi",
        language=PreferredLanguage.HINDI.value,
        slot_start=time(9, 0),
        slot_end=time(10, 30),
    )
    init_hi = start_call(hindi_cust.id, hindi_visit.id, session=db_session)
    if init_hi.transcript_document_id:
        tracked_transcripts.append(init_hi.transcript_document_id)

    assert init_hi.session.language == PreferredLanguage.HINDI.value
    assert "नमस्ते" in init_hi.reply_message
    assert "1" in init_hi.reply_message and "2" in init_hi.reply_message

    confirm_hi = submit_keypad_response(init_hi.session, "1", session=db_session)
    assert "धन्यवाद" in confirm_hi.reply_message

    hi_transcript = get_call_transcript(confirm_hi.transcript_document_id)
    assert hi_transcript is not None
    assert hi_transcript["language"] == PreferredLanguage.HINDI.value

    hinglish_cust, _, _, hinglish_visit = _setup_booked_visit(
        db_session,
        customer_name="Meera Hinglish",
        language=PreferredLanguage.HINGLISH.value,
        slot_start=time(11, 0),
        slot_end=time(12, 30),
    )
    init_hg = start_call(hinglish_cust.id, hinglish_visit.id, session=db_session)
    if init_hg.transcript_document_id:
        tracked_transcripts.append(init_hg.transcript_document_id)

    assert init_hg.session.language == PreferredLanguage.HINGLISH.value
    assert "Namaste!" in init_hg.reply_message


# ---------------------------------------------------------------------------
# LangGraph Node Readiness Check
# ---------------------------------------------------------------------------


def test_calling_agent_langgraph_node_entrypoint() -> None:
    """Verify `calling_agent_node` operates cleanly as a standalone dict-state node."""
    output = calling_agent_node(
        {
            "customer_id": 1,
            "visit_id": 10,
            "current_stage": CallStage.AWAITING_MENU_CHOICE,
            "current_visit_status": VisitStatus.PENDING_CONFIRMATION,
            "language": PreferredLanguage.ENGLISH.value,
            "pressed_key": "3",
            "raw_input": "3",
        }
    )
    assert output["current_stage"] == CallStage.AWAITING_RESCHEDULE_TIME
    assert output["next_action"] == CallNextAction.COLLECT_RESCHEDULE_PREFERENCE
    assert output["should_release_slot"] is False
    assert output["calling_result"]["response_type"] == CallResponseType.RESCHEDULING

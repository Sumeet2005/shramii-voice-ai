"""Regression tests for Issue 1 (No Answer decision reason) and Issue 2 (Human Review context).

Uses strictly isolated PostgreSQL savepoint transactions and tracked MongoDB
document cleanup so seeded and historical audit records remain untouched.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from unittest.mock import patch

import pytest
from bson import ObjectId
from pydantic import ValidationError
from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

from agents.decision_agent import DecisionAgent
from agents.schemas.decision import (
    DecisionInput,
    DecisionNextAction,
    DecisionType,
    EscalationCategory,
    HumanEscalation,
)
from database.connection import get_db_session, get_engine
from database.enums import (
    PreferredLanguage,
    UrgencyLevel,
    VisitStatus,
    WaitingListPriority,
    WaitingListStatus,
)
from database.init_db import initialize_databases
from database.models import CallResponse, Customer, Technician, TechnicianSlot, Visit, WaitingList
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
)
from graph.checkpointer import create_in_memory_checkpointer, postgres_checkpointer_scope
from graph.runner import WorkflowRunner
from graph.state import HumanResolutionInput, HumanReviewStatus, InteractionStatus
from rag.schemas import RAGAnswerResult
from services.decision_service import DecisionService
from services.scheduler import create_technician_slot, reserve_slot
from ui.data_access import get_human_review_queue

FIX_TEST_DATE = date(2029, 7, 18)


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
def tracked_mongo_cleanup() -> Generator[dict[str, list[object]], None, None]:
    tracked: dict[str, list[object]] = {"cids": [], "log_ids": []}
    try:
        yield tracked
    finally:
        cids = [int(c) for c in tracked["cids"]]
        if cids:
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": cids}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": cids}})
            get_agent_decision_logs_collection().delete_many({"customer_id": {"$in": cids}})
        log_oids = [ObjectId(str(lid)) for lid in tracked["log_ids"] if lid]
        if log_oids:
            get_agent_decision_logs_collection().delete_many({"_id": {"$in": log_oids}})


def _make_visit(
    session: Session,
    tracked: dict[str, list[object]],
    *,
    customer_name: str = "Regression Customer",
    appliance_type: str = "Solo Microwave Oven",
    status: VisitStatus = VisitStatus.PENDING_CONFIRMATION,
    start_t: time = time(10, 0),
    end_t: time = time(11, 30),
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    cust = Customer(
        full_name=customer_name,
        phone=_unique_phone(),
        preferred_language=PreferredLanguage.ENGLISH.value,
        do_not_call=False,
    )
    tech = Technician(
        full_name="Regression Dispatch Tech",
        phone=_unique_phone(),
        specialization="Air Conditioners, Refrigerators, and Microwaves",
        is_active=True,
    )
    session.add_all([cust, tech])
    session.commit()
    tracked["cids"].append(cust.id)

    slot = create_technician_slot(tech.id, FIX_TEST_DATE, start_t, end_t, session=session)
    visit = Visit(
        customer_id=cust.id,
        slot_id=None,
        appliance_type=appliance_type,
        problem_description="Initial reported issue",
        service_address="42 Indiranagar, Bengaluru",
        address_landmark="Near Metro",
        status=status,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    if visit.status != status:
        visit.status = status
        session.commit()
    session.refresh(visit)
    session.refresh(slot)
    return cust, tech, slot, visit


class _FakeUnsupportedRAGService:
    """Minimal deterministic RAG service returning an unsupported question result."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def answer_question(self, query_input, *, log_handoff=None) -> RAGAnswerResult:  # type: ignore[no-untyped-def]
        return RAGAnswerResult(
            customer_question=query_input.customer_question,
            answer=(
                "That pricing is not in our verified knowledge base; "
                "escalating to a human specialist."
            ),
            response_language="en",
            is_supported=False,
            confidence=0.2,
            requires_human=True,
            urgency_level=UrgencyLevel.MEDIUM,
            handoff_reason=self._reason,
            top_relevance_score=0.39,
            source_references=[],
        )


# ===========================================================================
# ISSUE 1 — Status-Aware No Answer Decision Reason & Non-Mutating Semantics
# ===========================================================================


def test_issue1_no_answer_on_pending_visit_preserves_pending_status_and_reason(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[object]],
) -> None:
    """A & E & F: No Answer on pending_confirmation preserves status and logs exact reason."""
    cust, _, slot, visit = _make_visit(
        db_session,
        tracked_mongo_cleanup,
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(cust.id, visit.id, service_date=FIX_TEST_DATE)
    res = runner.simulate_no_answer(started.thread_id)

    assert res.interaction_status == InteractionStatus.COMPLETED
    assert res.visit_status == VisitStatus.PENDING_CONFIRMATION.value
    assert res.assigned_slot_id == slot.id
    assert res.requires_human is False
    assert (
        res.decision_reason
        == "Customer did not respond; appointment remains pending confirmation."
    )

    db_session.refresh(visit)
    db_session.refresh(slot)
    assert visit.status == VisitStatus.PENDING_CONFIRMATION
    assert visit.slot_id == slot.id
    assert slot.is_available is False

    mongo_doc = get_agent_decision_logs_collection().find_one(
        {"customer_id": cust.id, "visit_id": visit.id, "decision": "hold_pending_no_answer"}
    )
    assert mongo_doc is not None
    assert mongo_doc["reason"] == (
        "Customer did not respond; appointment remains pending confirmation."
    )
    assert mongo_doc["requires_human"] is False
    assert mongo_doc["decision_metadata"]["human_review_status"] == "not_required"
    assert mongo_doc["decision_metadata"]["next_action"] == (
        DecisionNextAction.WAIT_FOR_RETRY_OR_FOLLOWUP.value
    )
    assert (
        mongo_doc["decision_metadata"]["preserved_visit_status"]
        == VisitStatus.PENDING_CONFIRMATION.value
    )


def test_issue1_no_answer_on_confirmed_visit_preserves_confirmed_slot_and_waitlist(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[object]],
) -> None:
    """B, C, D, E, F: No Answer on confirmed visit preserves confirmed status, slot & waitlist."""
    cust, _, slot, visit = _make_visit(
        db_session,
        tracked_mongo_cleanup,
        customer_name="Arjun Confirmed Test",
        appliance_type="Solo Microwave Oven",
        status=VisitStatus.CONFIRMED,
        start_t=time(12, 0),
        end_t=time(13, 30),
    )

    # Create an eligible waiting-list customer for the same date and appliance.
    wait_cust = Customer(
        full_name="Waiting Customer Untouched",
        phone=_unique_phone(),
        preferred_language=PreferredLanguage.ENGLISH.value,
        do_not_call=False,
    )
    db_session.add(wait_cust)
    db_session.commit()
    tracked_mongo_cleanup["cids"].append(wait_cust.id)

    wl_entry = WaitingList(
        customer_id=wait_cust.id,
        appliance_type="Solo Microwave Oven",
        issue_description="Microwave not heating",
        preferred_time_text="Afternoon",
        requested_date=FIX_TEST_DATE,
        priority=WaitingListPriority.URGENT,
        status=WaitingListStatus.WAITING,
    )
    db_session.add(wl_entry)
    db_session.commit()

    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    started = runner.start_workflow(cust.id, visit.id, service_date=FIX_TEST_DATE)
    res = runner.simulate_no_answer(started.thread_id)

    expected_reason = (
        "Customer did not respond; previously confirmed appointment status is "
        "preserved pending follow-up."
    )
    assert res.interaction_status == InteractionStatus.COMPLETED
    assert res.visit_status == VisitStatus.CONFIRMED.value
    assert res.assigned_slot_id == slot.id
    assert res.replacement_visit_id is None
    assert res.replacement_customer_id is None
    assert res.requires_human is False
    assert res.decision_reason == expected_reason
    assert "remains pending confirmation" not in res.decision_reason.lower()

    # Verify PostgreSQL slot, visit status, and waiting list are untouched.
    db_session.refresh(visit)
    db_session.refresh(slot)
    db_session.refresh(wl_entry)
    assert visit.status == VisitStatus.CONFIRMED
    assert visit.slot_id == slot.id
    assert slot.is_available is False
    assert wl_entry.status == WaitingListStatus.WAITING
    replacement_visits = db_session.execute(
        select(Visit).where(Visit.customer_id == wait_cust.id)
    ).scalars().all()
    assert replacement_visits == []

    # Verify MongoDB decision log matches confirmed status accurately.
    mongo_doc = get_agent_decision_logs_collection().find_one(
        {"customer_id": cust.id, "visit_id": visit.id, "decision": "hold_pending_no_answer"}
    )
    assert mongo_doc is not None
    assert mongo_doc["reason"] == expected_reason
    assert mongo_doc["requires_human"] is False
    assert mongo_doc["decision_metadata"]["human_review_status"] == "not_required"
    assert mongo_doc["decision_metadata"]["next_action"] == (
        DecisionNextAction.WAIT_FOR_RETRY_OR_FOLLOWUP.value
    )
    assert (
        mongo_doc["decision_metadata"]["preserved_visit_status"] == VisitStatus.CONFIRMED.value
    )
    assert (
        mongo_doc["decision_metadata"]["dedup_key"]
        == f"{cust.id}:{visit.id}:hold_pending_no_answer:confirmed:{slot.id}:None"
    )


def test_issue1_live_postgres_saver_no_answer_path_on_confirmed_visit() -> None:
    """End-to-end live-stack test (real PostgresSaver + WorkflowRunner + PG + MongoDB).

    Mirrors the exact Call Simulator runtime path (separate PostgreSQL sessions and
    persistent PostgresSaver checkpoints, zero mocks) on an isolated confirmed visit.
    """
    created: dict[str, list[int]] = {"cust": [], "tech": [], "slot": [], "visit": []}
    mongo_cids: list[int] = []
    thread_id = f"test-noans-pg-{uuid.uuid4().hex[:10]}"

    try:
        with get_db_session() as db:
            cust = Customer(
                full_name="Meera Live Stack Confirmed Test",
                phone=_unique_phone(),
                preferred_language=PreferredLanguage.ENGLISH.value,
                do_not_call=False,
            )
            tech = Technician(
                full_name="Live Stack Tech",
                phone=_unique_phone(),
                specialization="Refrigerators and Washing Machines",
                is_active=True,
            )
            db.add_all([cust, tech])
            db.commit()

            slot = create_technician_slot(
                tech.id, FIX_TEST_DATE, time(13, 30), time(15, 0), session=db
            )
            visit = Visit(
                customer_id=cust.id,
                slot_id=None,
                appliance_type="Double-Door Refrigerator",
                problem_description="Freezer frost buildup",
                service_address="15 Baner, Pune",
                address_landmark="Near High Street",
                status=VisitStatus.CONFIRMED,
            )
            db.add(visit)
            db.commit()
            reserve_slot(visit.id, slot.id, session=db)
            visit.status = VisitStatus.CONFIRMED
            db.commit()

            cust_id, tech_id, slot_id, visit_id = cust.id, tech.id, slot.id, visit.id
            created["cust"].append(cust_id)
            created["tech"].append(tech_id)
            created["slot"].append(slot_id)
            created["visit"].append(visit_id)
            mongo_cids.append(cust_id)

        expected_reason = (
            "Customer did not respond; previously confirmed appointment status is "
            "preserved pending follow-up."
        )
        expected_dedup = (
            f"{cust_id}:{visit_id}:hold_pending_no_answer:confirmed:{slot_id}:None"
        )

        with postgres_checkpointer_scope() as checkpointer:
            runner = WorkflowRunner(checkpointer=checkpointer)
            started = runner.start_workflow(
                customer_id=cust_id,
                visit_id=visit_id,
                thread_id=thread_id,
                service_date=FIX_TEST_DATE,
            )
            assert started.visit_status == VisitStatus.CONFIRMED.value

            res = runner.simulate_no_answer(thread_id)
            state = runner.get_thread_state(thread_id)

        # 1. WorkflowRunResult & LangGraph checkpoint state carry exact confirmed-status reason.
        assert res.interaction_status == InteractionStatus.COMPLETED
        assert res.visit_status == VisitStatus.CONFIRMED.value
        assert res.assigned_slot_id == slot_id
        assert res.assigned_technician_id == tech_id
        assert res.requires_human is False
        assert res.next_action == DecisionNextAction.WAIT_FOR_RETRY_OR_FOLLOWUP.value
        assert res.decision_reason == expected_reason
        assert state["decision_reason"] == expected_reason
        assert state["visit_status"] == VisitStatus.CONFIRMED.value
        assert (
            state["decision_result"]["execution_metadata"]["preserved_visit_status"]
            == VisitStatus.CONFIRMED.value
        )

        # 2. PostgreSQL visit, slot, and technician remain completely unchanged.
        with get_db_session() as verify_db:
            v_after = verify_db.get(Visit, visit_id)
            s_after = verify_db.get(TechnicianSlot, slot_id)
            assert v_after is not None and s_after is not None
            assert v_after.status == VisitStatus.CONFIRMED
            assert v_after.slot_id == slot_id
            assert s_after.is_available is False
            assert s_after.technician_id == tech_id

        # 3. MongoDB agent_decision_logs matches expected status-aware metadata & dedup_key.
        mongo_doc = get_agent_decision_logs_collection().find_one(
            {
                "customer_id": cust_id,
                "visit_id": visit_id,
                "decision": DecisionType.HOLD_PENDING_NO_ANSWER.value,
            }
        )
        assert mongo_doc is not None
        assert mongo_doc["reason"] == expected_reason
        assert mongo_doc["requires_human"] is False
        meta = mongo_doc["decision_metadata"]
        assert meta["preserved_visit_status"] == VisitStatus.CONFIRMED.value
        assert meta["dedup_key"] == expected_dedup
        assert meta["human_review_status"] == "not_required"
        assert meta["next_action"] == DecisionNextAction.WAIT_FOR_RETRY_OR_FOLLOWUP.value
        assert meta["assigned_slot_id"] == slot_id
        assert meta["assigned_technician_id"] == tech_id
    finally:
        with get_engine().begin() as conn:
            for cp_table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                conn.execute(
                    text(f"DELETE FROM {cp_table} WHERE thread_id = :tid"),
                    {"tid": thread_id},
                )
        if mongo_cids:
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": mongo_cids}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": mongo_cids}})
            get_agent_decision_logs_collection().delete_many(
                {"customer_id": {"$in": mongo_cids}}
            )
        with get_db_session() as cleanup:
            if created["visit"]:
                cleanup.execute(
                    delete(CallResponse).where(CallResponse.visit_id.in_(created["visit"]))
                )
                cleanup.execute(delete(Visit).where(Visit.id.in_(created["visit"])))
            if created["slot"]:
                cleanup.execute(
                    delete(TechnicianSlot).where(TechnicianSlot.id.in_(created["slot"]))
                )
            if created["tech"]:
                cleanup.execute(delete(Technician).where(Technician.id.in_(created["tech"])))
            if created["cust"]:
                cleanup.execute(delete(Customer).where(Customer.id.in_(created["cust"])))
            cleanup.commit()


def test_issue1_no_answer_handles_all_valid_visit_statuses_and_idempotency(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[object]],
) -> None:
    """E & G: Reason adapts to all valid statuses; repeated No Answer stays idempotent."""
    # Unit-verify status-specific reasoning across all VisitStatus values.
    for status in VisitStatus:
        reason = DecisionAgent.build_no_answer_reason(status)
        assert reason.startswith("Customer did not respond;")
        if status != VisitStatus.PENDING_CONFIRMATION:
            assert "remains pending confirmation" not in reason.lower()

    assert "rescheduled" in DecisionAgent.build_no_answer_reason(VisitStatus.RESCHEDULED).lower()
    assert (
        "reschedule request"
        in DecisionAgent.build_no_answer_reason(VisitStatus.RESCHEDULE_REQUESTED).lower()
    )
    assert "escalated" in DecisionAgent.build_no_answer_reason(VisitStatus.ESCALATED).lower()

    # Integration-verify idempotency on repeated No Answer in confirmed state
    # and clean transition from pending_confirmation -> confirmed.
    cust, _, slot, visit = _make_visit(
        db_session,
        tracked_mongo_cleanup,
        status=VisitStatus.PENDING_CONFIRMATION,
        start_t=time(14, 0),
        end_t=time(15, 30),
    )
    service = DecisionService()

    first_pending = service.execute_decision(
        DecisionInput(customer_id=cust.id, visit_id=visit.id, customer_outcome="no_answer"),
        session=db_session,
    )
    repeat_pending = service.execute_decision(
        DecisionInput(customer_id=cust.id, visit_id=visit.id, customer_outcome="no_answer"),
        session=db_session,
    )
    assert repeat_pending.decision_log_id == first_pending.decision_log_id
    assert repeat_pending.execution_metadata.get("duplicate_log_prevented") is True

    # Transition visit to CONFIRMED and re-run No Answer -> logs accurate confirmed reason.
    visit.status = VisitStatus.CONFIRMED
    db_session.commit()

    first_confirmed = service.execute_decision(
        DecisionInput(customer_id=cust.id, visit_id=visit.id, customer_outcome="no_answer"),
        session=db_session,
    )
    repeat_confirmed = service.execute_decision(
        DecisionInput(customer_id=cust.id, visit_id=visit.id, customer_outcome="no_answer"),
        session=db_session,
    )
    assert first_confirmed.decision == DecisionType.HOLD_PENDING_NO_ANSWER
    assert "previously confirmed appointment status is preserved" in first_confirmed.decision_reason
    assert first_confirmed.decision_log_id != first_pending.decision_log_id
    assert repeat_confirmed.decision_log_id == first_confirmed.decision_log_id
    assert repeat_confirmed.execution_metadata.get("duplicate_log_prevented") is True

    # Confirm slot and visit status were never altered.
    db_session.refresh(visit)
    db_session.refresh(slot)
    assert visit.status == VisitStatus.CONFIRMED
    assert visit.slot_id == slot.id
    assert slot.is_available is False


# ===========================================================================
# ISSUE 2 — Human Review Context Preservation & Mandatory Explicit Notes
# ===========================================================================


def test_issue2_window_ac_and_refrigerator_escalations_preserve_context_and_exact_notes(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[object]],
) -> None:
    """A, B, C, D: Window AC & Refrigerator escalations retain accurate context & verbatim notes."""
    # Case 1: Window Air Conditioner unsupported RAG escalation via WorkflowRunner.
    ac_cust, _, _, ac_visit = _make_visit(
        db_session,
        tracked_mongo_cleanup,
        customer_name="Window AC Test Customer",
        appliance_type="Window Air Conditioner",
        status=VisitStatus.CONFIRMED,
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    ac_question = "What is the exact cost to replace my window AC compressor?"
    ac_reason = "No knowledge-base chunk met relevance threshold 0.42 (top score: 0.39)."
    ac_runner = WorkflowRunner(
        rag_service=_FakeUnsupportedRAGService(ac_reason),  # type: ignore[arg-type]
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    ac_started = ac_runner.start_workflow(ac_cust.id, ac_visit.id, service_date=FIX_TEST_DATE)
    ac_paused = ac_runner.submit_customer_message(ac_started.thread_id, ac_question)
    assert ac_paused.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert ac_paused.interrupt_payload is not None
    assert ac_paused.interrupt_payload["appliance_type"] == "Window Air Conditioner"
    assert ac_paused.interrupt_payload["original_customer_message"] == ac_question
    assert ac_paused.human_escalation_log_id is not None

    ac_note = (
        "Reviewed unsupported window AC compressor pricing request; advised customer that "
        "a technician inspection is required for an exact quote."
    )
    ac_resumed = ac_runner.resume_human_review(
        ac_started.thread_id,
        HumanResolutionInput(
            status=HumanReviewStatus.RESOLVED,
            reviewer_note=f"  {ac_note}  ",
            resolution_category="manual_specialist_response",
            resolved_by="ops_lead_ac",
        ),
    )
    assert ac_resumed.interaction_status == InteractionStatus.COMPLETED

    ac_doc = get_agent_decision_logs_collection().find_one(
        {"_id": ObjectId(ac_paused.human_escalation_log_id)}
    )
    assert ac_doc is not None
    assert ac_doc["reason"] == ac_reason
    assert ac_doc["decision_metadata"]["original_customer_message"] == ac_question
    assert ac_doc["decision_metadata"]["appliance_type"] == "Window Air Conditioner"
    saved_note = ac_doc["decision_metadata"]["human_resolution"]["reviewer_note"]
    assert saved_note == ac_note
    assert ac_doc["decision_metadata"]["human_resolution"]["resolved_by"] == "ops_lead_ac"
    assert "refrigerator" not in saved_note.lower()

    # Case 2: Double-Door Refrigerator escalation retains refrigerator context.
    fridge_cust, _, _, fridge_visit = _make_visit(
        db_session,
        tracked_mongo_cleanup,
        customer_name="Fridge Test Customer",
        appliance_type="Double-Door Refrigerator",
        status=VisitStatus.CONFIRMED,
        start_t=time(11, 0),
        end_t=time(12, 30),
    )
    fridge_question = "How much does a refrigerator compressor replacement cost?"
    dec_service = DecisionService()
    fridge_log_id, _ = dec_service.record_human_escalation(
        HumanEscalation(
            customer_id=fridge_cust.id,
            visit_id=fridge_visit.id,
            escalation_category=EscalationCategory.UNSUPPORTED_RAG_QUESTION,
            urgency_level=UrgencyLevel.MEDIUM,
            reason="Refrigerator compressor replacement pricing is not listed.",
            recommended_human_action="Provide verified specialist guidance.",
            original_customer_message=fridge_question,
        ),
        metadata={"appliance_type": fridge_visit.appliance_type},
    )
    assert fridge_log_id is not None
    tracked_mongo_cleanup["log_ids"].append(fridge_log_id)

    fridge_note = "Confirmed refrigerator compressor quote requires on-site inspection."
    res_outcome = dec_service.resolve_human_escalation(
        log_id=fridge_log_id,
        visit_id=fridge_visit.id,
        review_status=HumanReviewStatus.RESOLVED.value,
        reviewer_note=fridge_note,
        resolution_category="manual_specialist_response",
        resolved_by="ops_lead_fridge",
        session=db_session,
    )
    assert res_outcome["ok"] is True

    fridge_doc = get_agent_decision_logs_collection().find_one({"_id": ObjectId(fridge_log_id)})
    assert fridge_doc is not None
    assert fridge_doc["decision_metadata"]["appliance_type"] == "Double-Door Refrigerator"
    assert fridge_doc["decision_metadata"]["original_customer_message"] == fridge_question
    assert fridge_doc["decision_metadata"]["human_resolution"]["reviewer_note"] == fridge_note


def test_issue2_blank_or_whitespace_reviewer_note_rejected_without_mutation(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[object]],
) -> None:
    """E: Missing or whitespace-only notes cannot resolve a case or write misleading text."""
    with pytest.raises(ValidationError):
        HumanResolutionInput(
            status=HumanReviewStatus.RESOLVED,
            reviewer_note="    ",
            resolution_category="manual_specialist_response",
            resolved_by="ops_supervisor",
        )

    cust, _, _, visit = _make_visit(
        db_session,
        tracked_mongo_cleanup,
        appliance_type="Window Air Conditioner",
        status=VisitStatus.ESCALATED,
    )
    dec_service = DecisionService()
    log_id, _ = dec_service.record_human_escalation(
        HumanEscalation(
            customer_id=cust.id,
            visit_id=visit.id,
            escalation_category=EscalationCategory.UNSUPPORTED_RAG_QUESTION,
            urgency_level=UrgencyLevel.MEDIUM,
            reason="No KB chunk met threshold.",
            recommended_human_action="Follow up manually.",
            original_customer_message="What is the cost to replace my window AC compressor?",
        ),
        metadata={"appliance_type": visit.appliance_type},
    )
    assert log_id is not None
    tracked_mongo_cleanup["log_ids"].append(log_id)

    rejected = dec_service.resolve_human_escalation(
        log_id=log_id,
        visit_id=visit.id,
        review_status=HumanReviewStatus.RESOLVED.value,
        reviewer_note="   \n\t  ",
        resolution_category="manual_specialist_response",
        resolved_by="ops_supervisor",
        session=db_session,
    )
    assert rejected["ok"] is False
    assert rejected["mongo_updated"] is False
    assert rejected["postgres_updated"] is False
    assert "required" in rejected["message"].lower()

    # Confirm both MongoDB and PostgreSQL remained untouched.
    doc = get_agent_decision_logs_collection().find_one({"_id": ObjectId(log_id)})
    assert doc is not None
    assert doc["decision_metadata"]["human_review_status"] == "pending"
    assert "human_resolution" not in doc["decision_metadata"]
    db_session.refresh(visit)
    assert visit.status == VisitStatus.ESCALATED


def test_issue2_human_review_ui_displays_appliance_context_no_fridge_default_and_resolved_note(
) -> None:
    """A, E, F: Human Review UI shows appliance + question, empty note, and exact resolved note."""
    pending_ac_case = {
        "log_id": "6b31aaaa0000000000000001",
        "customer_id": 901,
        "customer_name": "Pending AC Customer",
        "visit_id": 901,
        "appliance_type": "Window Air Conditioner",
        "problem_description": "Low cooling",
        "visit_status": "confirmed",
        "agent_name": "decision_agent",
        "escalation_category": "UNSUPPORTED_RAG_QUESTION",
        "urgency_level": "medium",
        "reason": "No knowledge-base chunk met relevance threshold 0.42.",
        "original_customer_message": "What is the exact cost to replace my window AC compressor?",
        "extracted_details": None,
        "recommended_action": "Provide verified specialist guidance.",
        "thread_id": None,
        "workflow_id": None,
        "trace_id": None,
        "review_status": "pending",
        "human_resolution": None,
        "can_resume": False,
        "timestamp": None,
    }
    resolved_ac_case = {
        **pending_ac_case,
        "log_id": "6b31aaaa0000000000000002",
        "customer_name": "Resolved AC Customer",
        "review_status": "resolved",
        "human_resolution": {
            "status": "resolved",
            "reviewer_note": "Confirmed window AC compressor pricing requires on-site inspection.",
            "resolution_category": "manual_specialist_response",
            "resolved_by": "ops_supervisor",
        },
    }

    with (
        patch(
            "ui.pages.human_review.get_human_review_queue",
            return_value=([pending_ac_case, resolved_ac_case], None),
        ),
        patch("ui.pages.human_review.mark_manual_escalation_resolved") as mock_resolve,
    ):
        at = AppTest.from_string(
            "from ui.styles import apply_theme_styles\n"
            "from ui.pages.human_review import render_human_review_page\n"
            "apply_theme_styles()\n"
            "render_human_review_page()\n",
            default_timeout=15,
        )
        at.run()
        assert not at.exception

        rendered = "\n".join(m.value for m in at.markdown)
        assert "Window Air Conditioner" in rendered
        assert "What is the exact cost to replace my window AC compressor?" in rendered
        assert (
            "Confirmed window AC compressor pricing requires on-site inspection." in rendered
        )
        assert "refrigerator" not in rendered.lower()

        # Reviewer note textarea starts empty (no hardcoded appliance template).
        note_area = at.text_area(key="res_note_6b31aaaa0000000000000001")
        assert note_area.value == ""

        # Submitting without entering a note displays an error and does NOT resolve the case.
        submit_btn = next(b for b in at.button if b.label == "Record Manual Resolution")
        submit_btn.click().run()
        assert not at.exception
        assert any("required" in err.value.lower() for err in at.error)
        mock_resolve.assert_not_called()


def test_issue2_historical_resolved_records_are_not_rewritten(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[object]],
) -> None:
    """G: Loading Human Review queue & resolving new cases never rewrites historical records."""
    # Capture snapshot of pre-existing resolved MongoDB records (including Visit #13 if present).
    coll = get_agent_decision_logs_collection()
    historical_before = {
        str(doc["_id"]): doc.get("decision_metadata", {}).get("human_resolution")
        for doc in coll.find({"decision_metadata.human_review_status": "resolved"})
    }

    # Loading queue + resolving a brand-new isolated escalation must not alter prior records.
    queue, err = get_human_review_queue()
    assert err is None
    assert isinstance(queue, list)

    cust, _, _, visit = _make_visit(
        db_session,
        tracked_mongo_cleanup,
        appliance_type="Window Air Conditioner",
        status=VisitStatus.CONFIRMED,
        start_t=time(16, 0),
        end_t=time(17, 30),
    )
    dec_service = DecisionService()
    new_log_id, _ = dec_service.record_human_escalation(
        HumanEscalation(
            customer_id=cust.id,
            visit_id=visit.id,
            escalation_category=EscalationCategory.UNSUPPORTED_RAG_QUESTION,
            urgency_level=UrgencyLevel.MEDIUM,
            reason="Threshold not met.",
            recommended_human_action="Handle manually.",
            original_customer_message="Window AC gas refill charges?",
        ),
        metadata={"appliance_type": visit.appliance_type},
    )
    assert new_log_id is not None
    tracked_mongo_cleanup["log_ids"].append(new_log_id)

    dec_service.resolve_human_escalation(
        log_id=new_log_id,
        visit_id=visit.id,
        review_status=HumanReviewStatus.RESOLVED.value,
        reviewer_note="Shared verified window AC gas inspection process with customer.",
        resolution_category="manual_specialist_response",
        resolved_by="ops_audit",
        session=db_session,
    )

    for hist_id, before_res in historical_before.items():
        after_doc = coll.find_one({"_id": ObjectId(hist_id)})
        assert after_doc is not None
        assert after_doc.get("decision_metadata", {}).get("human_resolution") == before_res

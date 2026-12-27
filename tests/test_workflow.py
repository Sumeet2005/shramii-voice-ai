"""End-to-end LangGraph multi-agent workflow, HITL interrupt/resume, and 8-scenario tests.

Tests the actual compiled `StateGraph` across:
- All 8 exact Shramii internship assignment scenarios
- Multi-turn confirmation + detail extraction + scheduling decision
- Cancellation + waiting-list replacement allocation (`pending_confirmation`)
- Supported RAG Q&A inside a call thread
- Genuine LangGraph `interrupt()` + `Command(resume=...)` persisted in live PostgreSQL
  (`PostgresSaver`) across separate `WorkflowRunner` instances

Uses injected fake extractors/generators so no live Groq API key is required.
All test records (PostgreSQL rows, PostgresSaver checkpoints, and MongoDB docs)
are strictly isolated and cleaned up on teardown without touching seeded data.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from pathlib import Path

import pytest
from bson import ObjectId
from sqlalchemy import delete, text
from sqlalchemy.orm import Session

from agents.schemas.decision import DecisionNextAction, EscalationCategory
from agents.schemas.detail import DetailExtraction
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
    get_extracted_details_collection,
)
from graph.checkpointer import create_in_memory_checkpointer, postgres_checkpointer_scope
from graph.runner import WorkflowRunner
from graph.state import HumanResolutionInput, HumanReviewStatus, InteractionStatus
from graph.workflow import DEFAULT_MERMAID_PATH, export_workflow_mermaid
from rag.ingestion import ingest_knowledge_base
from rag.knowledge_base import DEFAULT_DOCUMENTS_DIR
from rag.qa_service import RAGService
from rag.retriever import KnowledgeRetriever
from rag.schemas import RawRAGAnswerOutput
from services.call_service import list_customer_call_responses
from services.detail_service import DetailService
from services.scheduler import create_technician_slot, reserve_slot
from tests.test_detail_agent import FakeDetailExtractor
from tests.test_rag import DeterministicMultilingualEmbeddings, FakeRAGGenerator

WF_TEST_DATE = date(2028, 12, 18)
WF_PG_CP_DATE = date(2028, 12, 19)


def _unique_phone(prefix: str = "+9193") -> str:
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
def tracked_mongo_cleanup() -> Generator[dict[str, set[int]], None, None]:
    """Delete MongoDB test documents scoped strictly to synthetic test customer IDs."""
    tracked: dict[str, set[int]] = {"customer_ids": set()}
    try:
        yield tracked
    finally:
        cids = list(tracked["customer_ids"])
        if cids:
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": cids}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": cids}})
            get_agent_decision_logs_collection().delete_many({"customer_id": {"$in": cids}})


@pytest.fixture()
def offline_rag_kb(tmp_path: Path) -> KnowledgeRetriever:
    persist_dir = tmp_path / "wf_chroma"
    embeddings = DeterministicMultilingualEmbeddings()
    coll_name = f"wf_kb_{uuid.uuid4().hex[:8]}"
    ingest_knowledge_base(
        documents_dir=DEFAULT_DOCUMENTS_DIR,
        persist_directory=persist_dir,
        collection_name=coll_name,
        embeddings=embeddings,
    )
    return KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=coll_name,
        min_relevance_threshold=0.45,
    )


def _make_booked_visit(
    session: Session,
    tracked_mongo: dict[str, set[int]],
    *,
    customer_name: str = "Workflow Customer",
    tech_name: str = "Workflow Tech",
    specialization: str = "Refrigerators and Washing Machines",
    appliance_type: str = "Front-Load Washing Machine",
    slot_date: date = WF_TEST_DATE,
    start_t: time = time(10, 0),
    end_t: time = time(11, 30),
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
    tracked_mongo["customer_ids"].add(customer.id)

    slot = create_technician_slot(tech.id, slot_date, start_t, end_t, session=session)
    visit = Visit(
        customer_id=customer.id,
        slot_id=None,
        appliance_type=appliance_type,
        problem_description="Initial booking issue",
        service_address="15 Indiranagar, Bengaluru",
        address_landmark="Near Metro Pillar 40",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    session.refresh(customer)
    session.refresh(slot)
    session.refresh(visit)
    return customer, tech, slot, visit


def _build_runner(
    *,
    session: Session,
    detail_responses: dict[str, DetailExtraction] | None = None,
    rag_retriever: KnowledgeRetriever | None = None,
    rag_output: RawRAGAnswerOutput | None = None,
) -> WorkflowRunner:
    detail_service = DetailService(extractor=FakeDetailExtractor(detail_responses or {}))
    rag_service = (
        RAGService(
            retriever=rag_retriever,
            generator=FakeRAGGenerator(fixed_output=rag_output),
            log_handoffs_to_mongo=True,
        )
        if rag_retriever is not None
        else None
    )
    return WorkflowRunner(
        detail_service=detail_service,
        rag_service=rag_service,
        session_getter=lambda: session,
        checkpointer=create_in_memory_checkpointer(),
    )


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 1: Customer presses 7
# ---------------------------------------------------------------------------


def test_assignment_scenario_1_invalid_key_7(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Scenario 1: Pressing 7 records INVALID_KEY, repeats menu, and leaves booking unchanged."""
    customer, _, slot, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    runner = _build_runner(session=db_session)

    started = runner.start_workflow(customer.id, visit.id)
    assert started.interaction_status == InteractionStatus.AWAITING_CUSTOMER

    res = runner.submit_menu_response(started.thread_id, "7")

    assert res.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert res.visit_status == VisitStatus.PENDING_CONFIRMATION.value
    assert res.assigned_slot_id == slot.id
    assert "not a valid option" in res.final_response.lower()
    assert "Press 1" in res.final_response

    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(responses) == 1
    assert responses[0].response_type == CallResponseType.INVALID_KEY
    assert responses[0].pressed_key == "7"


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 2: Customer does not answer
# ---------------------------------------------------------------------------


def test_assignment_scenario_2_no_answer(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Scenario 2: No-answer saves NO_ANSWER and keeps appointment pending confirmation."""
    customer, _, slot, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    runner = _build_runner(session=db_session)

    started = runner.start_workflow(customer.id, visit.id)
    res = runner.simulate_no_answer(started.thread_id)

    assert res.interaction_status == InteractionStatus.COMPLETED
    assert res.visit_status == VisitStatus.PENDING_CONFIRMATION.value
    assert res.assigned_slot_id == slot.id
    assert res.requires_human is False
    assert (
        res.decision_reason
        == "Customer did not respond; appointment remains pending confirmation."
    )
    assert "decision_agent" in res.agent_execution_history

    db_session.refresh(visit)
    assert visit.status == VisitStatus.PENDING_CONFIRMATION
    assert visit.slot_id == slot.id


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 3: Press 1, then "Actually, I will not be home."
# ---------------------------------------------------------------------------


def test_assignment_scenario_3_change_of_mind_after_confirmation(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Scenario 3: Confirmation audit preserved; visit reconsidered and routed to reschedule."""
    customer, tech, slot, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    alt_slot = create_technician_slot(
        tech.id, WF_TEST_DATE, time(15, 0), time(16, 30), session=db_session
    )
    runner = _build_runner(session=db_session)

    started = runner.start_workflow(customer.id, visit.id)
    confirmed = runner.submit_menu_response(started.thread_id, "1")
    assert confirmed.visit_status == VisitStatus.CONFIRMED.value
    assert confirmed.interaction_status == InteractionStatus.AWAITING_CUSTOMER

    reconsidered = runner.submit_customer_message(
        started.thread_id, "Actually, I will not be home."
    )

    assert reconsidered.visit_status == VisitStatus.RESCHEDULE_REQUESTED.value
    assert reconsidered.assigned_slot_id == slot.id
    assert reconsidered.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert any(s["slot_id"] == alt_slot.id for s in reconsidered.alternative_slots)

    # Confirm original CONFIRMATION response is preserved alongside RESCHEDULING!
    responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert [r.response_type for r in responses] == [
        CallResponseType.CONFIRMATION,
        CallResponseType.RESCHEDULING,
    ]


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 4: "Come sometime after lunch, maybe."
# ---------------------------------------------------------------------------


def test_assignment_scenario_4_unclear_time_after_lunch_maybe(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Scenario 4: Ambiguous preferred time flags clarification without guessing a slot."""
    customer, _, slot, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    msg = "Washing machine leaking near Panvel station. Come sometime after lunch, maybe."
    runner = _build_runner(
        session=db_session,
        detail_responses={
            msg: DetailExtraction(
                appliance_problem="Washing machine leaking",
                address_landmark="Near Panvel station",
                preferred_time_text="Come sometime after lunch, maybe.",
                preferred_time_is_clear=False,
                requires_clarification=True,
                confidence=0.90,
            )
        },
    )

    started = runner.start_workflow(customer.id, visit.id)
    runner.submit_menu_response(started.thread_id, "1")
    clarify = runner.submit_detail_response(started.thread_id, msg)

    assert clarify.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert clarify.clarification_required is True
    assert clarify.assigned_slot_id == slot.id
    assert clarify.extracted_details is not None
    assert (
        clarify.extracted_details["preferred_time_text"]
        == "Come sometime after lunch, maybe."
    )
    assert "Come sometime after lunch, maybe." in clarify.final_response


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 5: Customer asks for a time slot that is ALREADY FULL
# ---------------------------------------------------------------------------


def test_assignment_scenario_5_requested_slot_already_full(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Scenario 5: Requesting an occupied slot preserves existing booking & pauses for human."""
    customer_a, _, slot_a, visit_a = _make_booked_visit(
        db_session,
        tracked_mongo_cleanup,
        customer_name="Rescheduling Customer A",
        tech_name="Washer Tech A",
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    _, _, full_slot_b, visit_b = _make_booked_visit(
        db_session,
        tracked_mongo_cleanup,
        customer_name="Existing Customer B",
        tech_name="Washer Tech B",
        start_t=time(11, 0),
        end_t=time(12, 30),
    )
    runner = _build_runner(session=db_session)

    started = runner.start_workflow(customer_a.id, visit_a.id)
    runner.submit_menu_response(started.thread_id, "3")

    # Explicitly attempt to take `full_slot_b`, which is ALREADY OCCUPIED by `visit_b`!
    conflict = runner.accept_reschedule_slot(started.thread_id, full_slot_b.id)

    assert conflict.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert conflict.requires_human is True
    assert conflict.escalation_category == EscalationCategory.SCHEDULING_CONFLICT.value
    assert conflict.interrupt_payload is not None

    # Verify NEITHER visit_a's original slot NOR visit_b's occupied slot was disturbed!
    db_session.refresh(visit_a)
    db_session.refresh(visit_b)
    assert visit_a.slot_id == slot_a.id
    assert visit_b.slot_id == full_slot_b.id


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 6: Customer reports a burning smell
# ---------------------------------------------------------------------------


def test_assignment_scenario_6_burning_smell_urgent_handoff(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Scenario 6: Burning smell pauses at human_handoff with CRITICAL URGENT_SAFETY."""
    customer, _, slot, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    burning_msg = "There is a burning smell coming from the washing machine."
    runner = _build_runner(
        session=db_session,
        detail_responses={
            burning_msg: DetailExtraction(
                appliance_problem="Burning smell coming from washing machine",
                urgency_level=UrgencyLevel.CRITICAL,
                safety_flags=["burning_smell"],
                confidence=0.96,
            )
        },
    )

    started = runner.start_workflow(customer.id, visit.id)
    runner.submit_menu_response(started.thread_id, "1")
    paused = runner.submit_detail_response(started.thread_id, burning_msg)

    assert paused.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused.requires_human is True
    assert paused.urgency_level == UrgencyLevel.CRITICAL.value
    assert paused.escalation_category == EscalationCategory.URGENT_SAFETY.value
    assert paused.interrupt_payload is not None
    assert paused.interrupt_payload["customer_id"] == customer.id
    assert paused.interrupt_payload["visit_id"] == visit.id
    assert paused.assigned_slot_id == slot.id

    db_session.refresh(visit)
    assert visit.status == VisitStatus.ESCALATED
    assert visit.slot_id == slot.id


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 7: Customer asks for unknown repair cost
# ---------------------------------------------------------------------------


def test_assignment_scenario_7_unknown_repair_cost_rag_handoff(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
    offline_rag_kb: KnowledgeRetriever,
) -> None:
    """Scenario 7: Unsupported compressor cost routes RAG -> Decision -> human interrupt."""
    customer, _, _, visit = _make_booked_visit(
        db_session,
        tracked_mongo_cleanup,
        appliance_type="Double-Door Refrigerator",
    )
    runner = _build_runner(
        session=db_session,
        rag_retriever=offline_rag_kb,
        rag_output=RawRAGAnswerOutput(
            answer="Not available in knowledge base.",
            is_supported=False,
            cited_chunk_ids=[],
            confidence=0.1,
            requires_human=True,
            handoff_reason="Refrigerator compressor replacement price is not listed.",
        ),
    )

    started = runner.start_workflow(customer.id, visit.id)
    paused = runner.submit_customer_message(
        started.thread_id,
        "How much does a refrigerator compressor replacement cost?",
    )

    assert paused.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused.requires_human is True
    assert paused.escalation_category == EscalationCategory.UNSUPPORTED_RAG_QUESTION.value
    assert paused.interrupt_payload is not None
    assert "rag_agent" in paused.agent_execution_history
    assert "decision_agent" in paused.agent_execution_history


# ---------------------------------------------------------------------------
# Exact Assignment Scenario 8: Customer says "Do not call me again."
# ---------------------------------------------------------------------------


def test_assignment_scenario_8_do_not_call_persists_and_blocks_future_workflow(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Scenario 8: DNC persists in PG, terminates safely, and blocks future workflow starts."""
    customer, _, _, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    runner = _build_runner(session=db_session)

    started = runner.start_workflow(customer.id, visit.id)
    dnc_out = runner.submit_customer_message(started.thread_id, "Do not call me again.")

    assert dnc_out.interaction_status == InteractionStatus.COMPLETED
    assert dnc_out.next_action == DecisionNextAction.STOP_AUTOMATED_OUTREACH.value

    db_session.refresh(customer)
    assert customer.do_not_call is True

    # Starting a brand-new workflow for this customer MUST be blocked!
    blocked = runner.start_workflow(customer.id, visit.id)
    assert blocked.interaction_status == InteractionStatus.BLOCKED
    assert "do not call" in blocked.final_response.lower()


# ---------------------------------------------------------------------------
# Successful End-to-End Multi-Turn Confirmation, Cancellation+Waitlist, & Supported RAG
# ---------------------------------------------------------------------------


def test_end_to_end_multi_turn_confirmation_and_detail_collection(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """5-turn workflow: start -> press 1 -> problem -> landmark -> time -> confirmed decision."""
    customer, tech, slot, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    runner = _build_runner(
        session=db_session,
        detail_responses={
            "My washing machine is leaking water.": DetailExtraction(
                appliance_problem="Washing machine is leaking water",
                confidence=0.94,
            ),
            "Near Panvel railway station.": DetailExtraction(
                address_landmark="Near Panvel railway station",
                confidence=0.95,
            ),
            "Tomorrow at 10 AM.": DetailExtraction(
                preferred_time_text="Tomorrow at 10 AM",
                preferred_time_is_clear=True,
                confidence=0.96,
            ),
        },
    )

    t1 = runner.start_workflow(customer.id, visit.id)
    t2 = runner.submit_menu_response(t1.thread_id, "1")
    assert t2.visit_status == VisitStatus.CONFIRMED.value
    t3 = runner.submit_detail_response(t1.thread_id, "My washing machine is leaking water.")
    assert t3.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert t3.missing_fields == ["address_landmark", "preferred_time_text"]

    t4 = runner.submit_detail_response(t1.thread_id, "Near Panvel railway station.")
    assert t4.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert t4.missing_fields == ["preferred_time_text"]

    t5 = runner.submit_detail_response(t1.thread_id, "Tomorrow at 10 AM.")
    assert t5.interaction_status == InteractionStatus.COMPLETED
    assert t5.visit_status == VisitStatus.CONFIRMED.value
    assert t5.assigned_slot_id == slot.id
    assert t5.assigned_technician_id == tech.id
    assert t5.decision_reason == "Customer confirmed availability for the scheduled visit."
    assert len(t5.event_history) == 5
    assert "calling_agent" in t5.agent_execution_history
    assert "detail_agent" in t5.agent_execution_history
    assert "decision_agent" in t5.agent_execution_history

    db_session.refresh(visit)
    assert visit.problem_description == "Washing machine is leaking water"
    assert visit.address_landmark == "Near Panvel railway station"
    assert visit.preferred_time_text == "Tomorrow at 10 AM"


def test_end_to_end_cancellation_reallocates_waiting_list_with_notification_pending(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
) -> None:
    """Pressing 2 releases slot, allocates top waiting customer as PENDING, exposes notify."""
    orig_cust, _, slot, orig_visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    waiter = Customer(full_name="Waitlist Promotion Customer", phone=_unique_phone())
    db_session.add(waiter)
    db_session.commit()
    tracked_mongo_cleanup["customer_ids"].add(waiter.id)

    wl = WaitingList(
        customer_id=waiter.id,
        requested_date=WF_TEST_DATE,
        appliance_type="Front-Load Washing Machine",
        issue_description="Spin cycle stuck",
        preferred_time_text="Morning",
        priority=WaitingListPriority.URGENT,
        status=WaitingListStatus.WAITING,
    )
    db_session.add(wl)
    db_session.commit()

    runner = _build_runner(session=db_session)
    started = runner.start_workflow(orig_cust.id, orig_visit.id)
    cancelled = runner.submit_menu_response(started.thread_id, "2")

    assert cancelled.interaction_status == InteractionStatus.COMPLETED
    assert cancelled.next_action == DecisionNextAction.NOTIFY_REPLACEMENT_CUSTOMER.value
    assert cancelled.replacement_visit_id is not None
    assert cancelled.replacement_customer_id == waiter.id

    rep_visit = db_session.get(Visit, cancelled.replacement_visit_id)
    db_session.refresh(orig_visit)
    assert orig_visit.status == VisitStatus.CANCELLED
    assert orig_visit.slot_id is None
    assert rep_visit is not None
    assert rep_visit.status == VisitStatus.PENDING_CONFIRMATION
    assert rep_visit.slot_id == slot.id


def test_supported_rag_question_inside_workflow_returns_sources(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, set[int]],
    offline_rag_kb: KnowledgeRetriever,
) -> None:
    """Supported washing-machine drainage cost question returns grounded answer & sources."""
    customer, _, _, visit = _make_booked_visit(db_session, tracked_mongo_cleanup)
    runner = _build_runner(
        session=db_session,
        rag_retriever=offline_rag_kb,
        rag_output=RawRAGAnswerOutput(
            answer=(
                "For washing machine drainage repair, the demonstration estimate is ₹499–₹899 "
                "(actual cost depends on technician inspection and spare parts)."
            ),
            is_supported=True,
            cited_chunk_ids=["price_list::1_washing_machine_drainage_repair::0"],
            confidence=0.95,
            requires_human=False,
            handoff_reason=None,
        ),
    )

    started = runner.start_workflow(customer.id, visit.id)
    ans = runner.submit_customer_message(
        started.thread_id,
        "How much does washing machine drainage repair cost?",
    )

    assert ans.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert ans.requires_human is False
    assert "₹499–₹899" in ans.final_response
    assert len(ans.retrieved_sources) >= 1
    assert any(src["source_file"] == "price_list.md" for src in ans.retrieved_sources)


# ---------------------------------------------------------------------------
# Persistent PostgreSQL Checkpointer (`PostgresSaver`) + Human Interrupt & Resume
# ---------------------------------------------------------------------------


def test_postgres_checkpointer_human_interrupt_and_resume_across_runners() -> None:
    """Graph pauses at human_handoff in PostgresSaver and resumes cleanly on a new runner."""
    thread_id = f"pg-hitl-{uuid.uuid4().hex[:12]}"
    created_ids: dict[str, list[int]] = {"cust": [], "tech": [], "slot": [], "visit": []}
    mongo_cust_ids: list[int] = []

    try:
        with get_db_session() as setup:
            cust = Customer(
                full_name="HITL Postgres Customer",
                phone=_unique_phone(),
                preferred_language="en",
                do_not_call=False,
            )
            tech = Technician(
                full_name="HITL Postgres Tech",
                phone=_unique_phone(),
                specialization="Refrigerators and Washing Machines",
                is_active=True,
            )
            setup.add_all([cust, tech])
            setup.commit()

            slot = create_technician_slot(
                tech.id, WF_PG_CP_DATE, time(10, 0), time(11, 30), session=setup
            )
            visit = Visit(
                customer_id=cust.id,
                slot_id=None,
                appliance_type="Front-Load Washing Machine",
                problem_description="Initial report",
                service_address="55 HSR Layout, Bengaluru",
                status=VisitStatus.PENDING_CONFIRMATION,
            )
            setup.add(visit)
            setup.commit()
            reserve_slot(visit.id, slot.id, session=setup)

            created_ids["cust"].append(cust.id)
            created_ids["tech"].append(tech.id)
            created_ids["slot"].append(slot.id)
            created_ids["visit"].append(visit.id)
            mongo_cust_ids.append(cust.id)
            cust_id, visit_id, slot_id = cust.id, visit.id, slot.id

        burning_msg = "Smoke and burning smell coming from the drum."
        fake_detail = DetailService(
            extractor=FakeDetailExtractor(
                {
                    burning_msg: DetailExtraction(
                        appliance_problem="Smoke and burning smell from drum",
                        urgency_level=UrgencyLevel.CRITICAL,
                        safety_flags=["smoke", "burning_smell"],
                        confidence=0.98,
                    )
                }
            )
        )

        # Runner 1: Start -> Press 1 -> Report burning smell -> PAUSE at interrupt()!
        with postgres_checkpointer_scope() as saver_1:
            runner_1 = WorkflowRunner(detail_service=fake_detail, checkpointer=saver_1)
            runner_1.start_workflow(cust_id, visit_id, thread_id=thread_id)
            runner_1.submit_menu_response(thread_id, "1")
            paused = runner_1.submit_detail_response(thread_id, burning_msg)

            assert paused.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
            assert paused.human_review_status == HumanReviewStatus.PENDING
            assert paused.interrupt_payload is not None
            assert paused.interrupt_payload["customer_id"] == cust_id
            assert paused.interrupt_payload["visit_id"] == visit_id
            assert paused.interrupt_payload["escalation_category"] == "URGENT_SAFETY"
            log_id_before = paused.human_escalation_log_id
            assert log_id_before is not None

        # Runner 2 (fresh instance, new PostgresSaver pool!): Resume SAME thread_id!
        with postgres_checkpointer_scope() as saver_2:
            runner_2 = WorkflowRunner(detail_service=fake_detail, checkpointer=saver_2)
            resumed = runner_2.resume_human_review(
                thread_id,
                HumanResolutionInput(
                    status=HumanReviewStatus.RESOLVED,
                    reviewer_note=(
                        "Senior safety technician called customer and advised unplugging."
                    ),
                    resolution_category="safety_triaged",
                    next_action="senior_technician_dispatch",
                    resolved_by="ops_lead_1",
                ),
            )

            assert resumed.interaction_status == InteractionStatus.COMPLETED
            assert resumed.human_review_status == HumanReviewStatus.RESOLVED
            assert resumed.requires_human is False
            assert resumed.interrupt_payload is None
            assert "safety_triaged" in resumed.final_response
            assert resumed.human_escalation_log_id == log_id_before

        # Verify ZERO duplicate MongoDB escalation logs were inserted on resume!
        log_coll = get_agent_decision_logs_collection()
        log_count = log_coll.count_documents(
            {
                "agent_name": "decision_agent",
                "customer_id": cust_id,
                "visit_id": visit_id,
            }
        )
        assert log_count == 1
        stored_log = log_coll.find_one({"_id": ObjectId(log_id_before)})
        assert stored_log is not None
        assert stored_log["decision_metadata"]["human_review_status"] == "resolved"

        # Historical log is preserved while PostgreSQL visit transitions out of ESCALATED
        # consistently with the operator resolution, keeping the original slot intact.
        assert stored_log["requires_human"] is True
        with get_db_session() as verify:
            v_row = verify.get(Visit, visit_id)
            assert v_row is not None
            assert v_row.slot_id == slot_id
            assert v_row.status == VisitStatus.CONFIRMED
    finally:
        # Clean up ONLY this test's checkpoints, MongoDB docs, and PostgreSQL rows.
        with get_engine().begin() as conn:
            for cp_table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                conn.execute(
                    text(f"DELETE FROM {cp_table} WHERE thread_id = :tid"),
                    {"tid": thread_id},
                )
        if mongo_cust_ids:
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": mongo_cust_ids}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": mongo_cust_ids}})
            get_agent_decision_logs_collection().delete_many(
                {"customer_id": {"$in": mongo_cust_ids}}
            )
        with get_db_session() as cleanup:
            if created_ids["visit"]:
                cleanup.execute(
                    delete(CallResponse).where(CallResponse.visit_id.in_(created_ids["visit"]))
                )
                cleanup.execute(delete(Visit).where(Visit.id.in_(created_ids["visit"])))
            if created_ids["slot"]:
                cleanup.execute(
                    delete(TechnicianSlot).where(TechnicianSlot.id.in_(created_ids["slot"]))
                )
            if created_ids["tech"]:
                cleanup.execute(delete(Technician).where(Technician.id.in_(created_ids["tech"])))
            if created_ids["cust"]:
                cleanup.execute(delete(Customer).where(Customer.id.in_(created_ids["cust"])))
            cleanup.commit()


def test_exported_mermaid_diagram_matches_compiled_graph(tmp_path: Path) -> None:
    """`export_workflow_mermaid` generates valid Mermaid matching all implemented graph nodes."""
    mermaid_text = export_workflow_mermaid(tmp_path / "workflow_check.mmd")
    for node_name in (
        "dispatcher",
        "calling_agent",
        "detail_agent",
        "rag_agent",
        "decision_agent",
        "human_handoff",
        "end_node",
    ):
        assert node_name in mermaid_text
    assert DEFAULT_MERMAID_PATH.exists()
    assert "human_handoff" in DEFAULT_MERMAID_PATH.read_text(encoding="utf-8")

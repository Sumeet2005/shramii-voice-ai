"""Regression tests for consistent Do Not Call (DNC) workflow & escalation handling.

Verifies:
- DNC produces a non-human-review decision (`decision="respect_do_not_call"`,
  `requires_human=False`, `decision_metadata.human_review_status="not_required"`,
  `next_action="stop_automated_outreach"`).
- DNC completes normally without pausing LangGraph (`snap.next == ()`) and does NOT
  create a Human Review queue entry.
- `customers.do_not_call = True` persists in PostgreSQL and blocks subsequent calls.
- Genuine human escalations (`URGENT_SAFETY` burning smell/smoke and
  `UNSUPPORTED_RAG_QUESTION`) still require human review, pause at `human_handoff`,
  and resume cleanly via `resume_human_review()`.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from agents.schemas.decision import DecisionNextAction, EscalationCategory
from agents.schemas.detail import DetailExtraction
from database.connection import get_engine
from database.enums import PreferredLanguage, UrgencyLevel, VisitStatus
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
from services.call_service import CustomerDoNotCallError, start_call
from services.detail_service import DetailService
from services.scheduler import create_technician_slot, reserve_slot
from tests.test_detail_agent import FakeDetailExtractor
from tests.test_rag import DeterministicMultilingualEmbeddings, FakeRAGGenerator
from ui.data_access import get_human_review_queue

DNC_TEST_DATE = date(2029, 7, 14)


def _unique_phone(prefix: str = "+9190") -> str:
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
    start_t: time = time(10, 0),
    end_t: time = time(11, 30),
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    cust = Customer(
        full_name="DNC Consistency Customer",
        phone=_unique_phone(),
        preferred_language=PreferredLanguage.HINDI.value,
        do_not_call=False,
    )
    tech = Technician(
        full_name="DNC Consistency Tech",
        phone=_unique_phone(),
        specialization="Refrigerators and Washing Machines",
        is_active=True,
    )
    session.add_all([cust, tech])
    session.commit()
    mongo_cids.add(cust.id)

    slot = create_technician_slot(tech.id, DNC_TEST_DATE, start_t, end_t, session=session)
    visit = Visit(
        customer_id=cust.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        problem_description="Drainage issue",
        service_address="18 Koramangala, Bengaluru",
        address_landmark="Near Sony World Signal",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    session.refresh(visit)
    return cust, tech, slot, visit


def test_dnc_creates_non_human_review_decision_completes_and_blocks_future_calls(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """DNC sets PG do_not_call=True, logs requires_human=False, skips HITL, and blocks calls."""
    cust, _, slot, visit = _make_visit(db_session, tracked_mongo_cids)
    runner = WorkflowRunner(
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    tid = f"sim-{visit.id}-{uuid.uuid4().hex[:8]}"
    runner.start_workflow(cust.id, visit.id, thread_id=tid, service_date=DNC_TEST_DATE)
    dnc_out = runner.submit_customer_message(
        tid,
        "Please do not call me again. Remove my number from your calling list.",
    )

    # 1. LangGraph workflow completes normally without pausing at human_handoff.
    assert dnc_out.interaction_status == InteractionStatus.COMPLETED
    assert dnc_out.current_stage == "decision_completed"
    assert dnc_out.next_action == DecisionNextAction.STOP_AUTOMATED_OUTREACH.value
    assert dnc_out.requires_human is False
    assert dnc_out.human_review_status == HumanReviewStatus.NOT_REQUIRED
    assert dnc_out.escalation_category is None
    assert dnc_out.human_escalation_log_id is None
    assert dnc_out.interrupt_payload is None
    assert "human_handoff" not in dnc_out.agent_execution_history

    snap = runner.graph.get_state({"configurable": {"thread_id": tid}})
    assert snap is not None
    assert list(snap.next) == []

    # 2. MongoDB decision log matches LangGraph state with requires_human=False & not_required.
    coll = get_agent_decision_logs_collection()
    docs = list(coll.find({"customer_id": cust.id, "visit_id": visit.id}))
    assert len(docs) == 1
    doc = docs[0]
    assert doc["decision"] == "respect_do_not_call"
    assert doc["requires_human"] is False
    assert doc["decision_metadata"]["human_review_status"] == "not_required"
    assert doc["decision_metadata"]["do_not_call"] is True
    assert doc["decision_metadata"]["next_action"] == "stop_automated_outreach"

    # 3. No entry appears in the Human Review Queue.
    queue, err = get_human_review_queue()
    assert err is None
    assert not any(c["customer_id"] == cust.id and c["visit_id"] == visit.id for c in queue)

    # 4. PostgreSQL persists do_not_call=True and blocks all subsequent outbound calls.
    db_session.refresh(cust)
    db_session.refresh(visit)
    assert cust.do_not_call is True
    assert visit.slot_id == slot.id

    with pytest.raises(CustomerDoNotCallError):
        start_call(cust.id, visit.id, session=db_session)

    blocked = runner.start_workflow(cust.id, visit.id, service_date=DNC_TEST_DATE)
    assert blocked.interaction_status == InteractionStatus.BLOCKED
    assert "do not call" in blocked.final_response.lower()


def test_genuine_safety_and_unsupported_rag_escalations_remain_resumable(
    db_session: Session,
    tracked_mongo_cids: set[int],
    tmp_path: Path,
) -> None:
    """Burning smell/smoke and unsupported RAG still require human review and resume cleanly."""
    # A. Burning smell & smoke -> CRITICAL URGENT_SAFETY -> paused -> resumable
    c_safe, _, _, v_safe = _make_visit(
        db_session, tracked_mongo_cids, start_t=time(9, 0), end_t=time(10, 30)
    )
    msg_safe = "Smoke and burning smell coming from the washing machine."
    runner_safe = WorkflowRunner(
        detail_service=DetailService(
            extractor=FakeDetailExtractor(
                {
                    msg_safe: DetailExtraction(
                        appliance_problem="Smoke and burning smell from washing machine",
                        urgency_level=UrgencyLevel.CRITICAL,
                        safety_flags=["smoke", "burning_smell"],
                        confidence=0.98,
                    )
                }
            )
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    tid_safe = f"sim-{v_safe.id}-{uuid.uuid4().hex[:8]}"
    runner_safe.start_workflow(c_safe.id, v_safe.id, thread_id=tid_safe, service_date=DNC_TEST_DATE)
    runner_safe.submit_menu_response(tid_safe, "1")
    paused_safe = runner_safe.submit_detail_response(tid_safe, msg_safe)

    assert paused_safe.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused_safe.requires_human is True
    assert paused_safe.escalation_category == EscalationCategory.URGENT_SAFETY.value
    assert paused_safe.human_review_status == HumanReviewStatus.PENDING

    snap_safe = runner_safe.graph.get_state({"configurable": {"thread_id": tid_safe}})
    assert list(snap_safe.next) == ["human_handoff"]

    resumed_safe = runner_safe.resume_human_review(
        tid_safe,
        HumanResolutionInput(
            status=HumanReviewStatus.RESOLVED,
            reviewer_note="Senior safety technician dispatched.",
            resolution_category="safety_triaged",
            resolved_by="ops_lead",
        ),
    )
    assert resumed_safe.interaction_status == InteractionStatus.COMPLETED
    assert resumed_safe.human_review_status == HumanReviewStatus.RESOLVED

    # B. Unsupported RAG question -> UNSUPPORTED_RAG_QUESTION -> paused -> resumable
    persist_dir = tmp_path / "dnc_rag_chroma"
    embeddings = DeterministicMultilingualEmbeddings()
    coll_name = f"dnc_rag_{uuid.uuid4().hex[:8]}"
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
        min_relevance_threshold=0.95,
    )
    c_rag, _, _, v_rag = _make_visit(
        db_session, tracked_mongo_cids, start_t=time(13, 0), end_t=time(14, 30)
    )
    runner_rag = WorkflowRunner(
        rag_service=RAGService(
            retriever=retriever,
            generator=FakeRAGGenerator(
                fixed_output=RawRAGAnswerOutput(
                    answer="Not available.",
                    is_supported=False,
                    cited_chunk_ids=[],
                    confidence=0.1,
                    requires_human=True,
                    handoff_reason="Compressor cost is unavailable.",
                )
            ),
            log_handoffs_to_mongo=True,
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    tid_rag = f"sim-{v_rag.id}-{uuid.uuid4().hex[:8]}"
    runner_rag.start_workflow(c_rag.id, v_rag.id, thread_id=tid_rag, service_date=DNC_TEST_DATE)
    paused_rag = runner_rag.submit_customer_message(
        tid_rag, "How much will it cost to replace my refrigerator compressor?"
    )

    assert paused_rag.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused_rag.requires_human is True
    assert paused_rag.escalation_category == EscalationCategory.UNSUPPORTED_RAG_QUESTION.value
    assert paused_rag.human_review_status == HumanReviewStatus.PENDING

    snap_rag = runner_rag.graph.get_state({"configurable": {"thread_id": tid_rag}})
    assert list(snap_rag.next) == ["human_handoff"]

    resumed_rag = runner_rag.resume_human_review(
        tid_rag,
        HumanResolutionInput(
            status=HumanReviewStatus.RESOLVED,
            reviewer_note="Human specialist provided inspection quote.",
            resolution_category="manual_specialist_response",
            resolved_by="ops_lead",
        ),
    )
    assert resumed_rag.interaction_status == InteractionStatus.COMPLETED
    assert resumed_rag.human_review_status == HumanReviewStatus.RESOLVED

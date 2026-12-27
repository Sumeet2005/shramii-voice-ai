"""Regression tests preventing duplicate Human Review records for unsupported RAG questions.

Verifies:
- One unsupported RAG question inside the LangGraph workflow creates strictly ONE
  authoritative MongoDB `agent_decision_logs` record (`agent_name="decision_agent"`,
  `escalation_category="UNSUPPORTED_RAG_QUESTION"`, linked to the exact `thread_id`),
  with zero duplicate unlinked `rag_qa_service` records.
- Repeated processing of the same unsupported RAG question does not create another
  pending record.
- Existing `URGENT_SAFETY` escalation behaviour remains intact and deduplicated.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from agents.schemas.decision import EscalationCategory
from agents.schemas.detail import DetailExtraction
from database.connection import get_engine
from database.enums import PreferredLanguage, UrgencyLevel, VisitStatus
from database.init_db import initialize_databases
from database.models import Customer, Technician, TechnicianSlot, Visit
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
    unresolved_human_escalation_filter,
)
from graph.checkpointer import create_in_memory_checkpointer
from graph.runner import WorkflowRunner
from graph.state import HumanResolutionInput, HumanReviewStatus, InteractionStatus
from rag.ingestion import ingest_knowledge_base
from rag.knowledge_base import DEFAULT_DOCUMENTS_DIR
from rag.qa_service import RAGService
from rag.retriever import KnowledgeRetriever
from rag.schemas import RawRAGAnswerOutput
from services.detail_service import DetailService
from services.scheduler import create_technician_slot, reserve_slot
from tests.test_detail_agent import FakeDetailExtractor
from tests.test_rag import DeterministicMultilingualEmbeddings, FakeRAGGenerator
from ui.data_access import get_human_review_queue

RAG_DEDUP_DATE = date(2029, 6, 12)


def _unique_phone(prefix: str = "+9191") -> str:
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


@pytest.fixture()
def offline_rag_retriever(tmp_path: Path) -> KnowledgeRetriever:
    persist_dir = tmp_path / "rag_dedup_chroma"
    embeddings = DeterministicMultilingualEmbeddings()
    coll_name = f"rag_dedup_kb_{uuid.uuid4().hex[:8]}"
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
        min_relevance_threshold=0.95,  # Ensures unsupported compressor question fails threshold
    )


def _make_visit(
    session: Session,
    mongo_cids: set[int],
    *,
    start_t: time = time(10, 0),
    end_t: time = time(11, 30),
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    cust = Customer(
        full_name="RAG Dedup Customer",
        phone=_unique_phone(),
        preferred_language=PreferredLanguage.HINDI.value,
        do_not_call=False,
    )
    tech = Technician(
        full_name="RAG Dedup Tech",
        phone=_unique_phone(),
        specialization="Refrigerators and Washing Machines",
        is_active=True,
    )
    session.add_all([cust, tech])
    session.commit()
    mongo_cids.add(cust.id)

    slot = create_technician_slot(tech.id, RAG_DEDUP_DATE, start_t, end_t, session=session)
    visit = Visit(
        customer_id=cust.id,
        slot_id=None,
        appliance_type="Single-Door Refrigerator",
        problem_description="Compressor clicking",
        service_address="42 Jayanagar, Bengaluru",
        address_landmark="Near Cool Joint Bakery",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    session.refresh(visit)
    return cust, tech, slot, visit


def test_unsupported_rag_question_creates_single_authoritative_thread_linked_escalation(
    db_session: Session,
    tracked_mongo_cids: set[int],
    offline_rag_retriever: KnowledgeRetriever,
) -> None:
    """One unsupported RAG question creates strictly 1 escalation doc with the exact thread_id."""
    cust, _, _, visit = _make_visit(db_session, tracked_mongo_cids)

    # Even with log_handoffs_to_mongo=True on RAGService (default), the LangGraph workflow
    # must delegate escalation persistence solely to DecisionService + human_handoff_node.
    rag_service = RAGService(
        retriever=offline_rag_retriever,
        generator=FakeRAGGenerator(
            fixed_output=RawRAGAnswerOutput(
                answer="Not available.",
                is_supported=False,
                cited_chunk_ids=[],
                confidence=0.1,
                requires_human=True,
                handoff_reason="Compressor replacement pricing is unavailable.",
            )
        ),
        log_handoffs_to_mongo=True,
    )
    runner = WorkflowRunner(
        rag_service=rag_service,
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    tid_1 = f"sim-{visit.id}-{uuid.uuid4().hex[:8]}"
    runner.start_workflow(cust.id, visit.id, thread_id=tid_1, service_date=RAG_DEDUP_DATE)
    paused = runner.submit_customer_message(
        tid_1,
        "How much will it cost to replace my refrigerator compressor?",
    )

    assert paused.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused.requires_human is True
    assert paused.escalation_category == EscalationCategory.UNSUPPORTED_RAG_QUESTION.value
    assert paused.human_escalation_log_id is not None

    coll = get_agent_decision_logs_collection()
    all_docs = list(coll.find({"customer_id": cust.id, "visit_id": visit.id}))
    assert len(all_docs) == 1
    doc = all_docs[0]
    assert str(doc["_id"]) == paused.human_escalation_log_id
    assert doc["agent_name"] == "decision_agent"
    assert doc["decision"] == "escalate_to_human"
    assert doc["requires_human"] is True
    assert doc["decision_metadata"]["escalation_category"] == "UNSUPPORTED_RAG_QUESTION"
    assert doc["decision_metadata"]["thread_id"] == tid_1
    assert doc["decision_metadata"]["workflow_id"] == paused.workflow_id

    # Zero unlinked rag_qa_service duplicates in MongoDB or Human Review queue.
    assert coll.count_documents({"customer_id": cust.id, "agent_name": "rag_qa_service"}) == 0
    queue, err = get_human_review_queue()
    assert err is None
    matching = [c for c in queue if c["customer_id"] == cust.id and c["visit_id"] == visit.id]
    assert len(matching) == 1
    assert matching[0]["escalation_category"] == "UNSUPPORTED_RAG_QUESTION"
    assert matching[0]["thread_id"] == tid_1

    # Repeated processing of the same unsupported RAG question on a second thread must NOT
    # create another pending escalation record.
    tid_2 = f"sim-{visit.id}-{uuid.uuid4().hex[:8]}"
    runner.start_workflow(cust.id, visit.id, thread_id=tid_2, service_date=RAG_DEDUP_DATE)
    paused_2 = runner.submit_customer_message(
        tid_2,
        "How much will it cost to replace my refrigerator compressor?",
    )
    assert paused_2.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused_2.human_escalation_log_id == paused.human_escalation_log_id

    pending_docs = list(
        coll.find(
            unresolved_human_escalation_filter({"customer_id": cust.id, "visit_id": visit.id})
        )
    )
    assert len(pending_docs) == 1
    assert pending_docs[0]["decision_metadata"]["thread_id"] == tid_2

    # Resuming tid_2 resolves that single record cleanly.
    resumed = runner.resume_human_review(
        tid_2,
        HumanResolutionInput(
            status=HumanReviewStatus.RESOLVED,
            reviewer_note="Quoted compressor inspection via specialist callback.",
            resolution_category="manual_specialist_response",
            resolved_by="ops_lead",
        ),
    )
    assert resumed.interaction_status == InteractionStatus.COMPLETED
    assert (
        coll.count_documents(
            unresolved_human_escalation_filter({"customer_id": cust.id, "visit_id": visit.id})
        )
        == 0
    )


def test_urgent_safety_escalation_via_detail_and_rag_creates_single_record(
    db_session: Session,
    tracked_mongo_cids: set[int],
    offline_rag_retriever: KnowledgeRetriever,
) -> None:
    """Urgent safety escalations remain intact and create strictly 1 URGENT_SAFETY record."""
    # Case A: Safety escalation via Detail Agent
    c1, _, s1, v1 = _make_visit(
        db_session, tracked_mongo_cids, start_t=time(10, 0), end_t=time(11, 30)
    )
    burning_msg = "Burning smell coming from refrigerator."
    runner_1 = WorkflowRunner(
        detail_service=DetailService(
            extractor=FakeDetailExtractor(
                {
                    burning_msg: DetailExtraction(
                        appliance_problem="Burning smell from refrigerator",
                        urgency_level=UrgencyLevel.CRITICAL,
                        safety_flags=["burning_smell"],
                        confidence=0.98,
                    )
                }
            )
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t1 = f"sim-{v1.id}-{uuid.uuid4().hex[:8]}"
    runner_1.start_workflow(c1.id, v1.id, thread_id=t1, service_date=RAG_DEDUP_DATE)
    runner_1.submit_menu_response(t1, "1")
    paused_1 = runner_1.submit_detail_response(t1, burning_msg)

    assert paused_1.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused_1.escalation_category == EscalationCategory.URGENT_SAFETY.value
    assert paused_1.urgency_level == UrgencyLevel.CRITICAL.value
    db_session.refresh(v1)
    assert v1.status == VisitStatus.ESCALATED
    assert v1.slot_id == s1.id

    coll = get_agent_decision_logs_collection()
    docs_1 = list(coll.find({"customer_id": c1.id, "visit_id": v1.id}))
    assert len(docs_1) == 1
    assert docs_1[0]["decision_metadata"]["escalation_category"] == "URGENT_SAFETY"
    assert docs_1[0]["decision_metadata"]["thread_id"] == t1

    # Case B: Safety escalation via RAG question ("How much to fix burning smell?")
    c2, _, s2, v2 = _make_visit(
        db_session, tracked_mongo_cids, start_t=time(13, 0), end_t=time(14, 30)
    )
    runner_2 = WorkflowRunner(
        rag_service=RAGService(
            retriever=offline_rag_retriever,
            generator=FakeRAGGenerator(),
            log_handoffs_to_mongo=True,
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    t2 = f"sim-{v2.id}-{uuid.uuid4().hex[:8]}"
    runner_2.start_workflow(c2.id, v2.id, thread_id=t2, service_date=RAG_DEDUP_DATE)
    paused_2 = runner_2.submit_customer_message(
        t2, "How much to fix a burning smell from my fridge?"
    )

    assert paused_2.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
    assert paused_2.escalation_category == EscalationCategory.URGENT_SAFETY.value
    assert paused_2.urgency_level == UrgencyLevel.CRITICAL.value
    db_session.refresh(v2)
    assert v2.status == VisitStatus.ESCALATED
    assert v2.slot_id == s2.id

    docs_2 = list(coll.find({"customer_id": c2.id, "visit_id": v2.id}))
    assert len(docs_2) == 1
    assert docs_2[0]["agent_name"] == "decision_agent"
    assert docs_2[0]["decision_metadata"]["escalation_category"] == "URGENT_SAFETY"
    assert docs_2[0]["decision_metadata"]["thread_id"] == t2

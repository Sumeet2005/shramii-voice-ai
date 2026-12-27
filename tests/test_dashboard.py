"""Automated Streamlit dashboard, AppTest, and UI data-access tests.

Covers all 20 dashboard verification requirements without modifying the seeded
PostgreSQL dataset or requiring live Groq/LangSmith API credentials.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

from agents.schemas.detail import DetailExtraction
from database.connection import get_db_session, get_engine, now_ist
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
from rag.schemas import RAGQueryInput, RawRAGAnswerOutput
from services.detail_service import DetailService
from services.scheduler import create_technician_slot, reserve_slot
from tests.test_detail_agent import FakeDetailExtractor
from tests.test_rag import DeterministicMultilingualEmbeddings, FakeRAGGenerator
from ui.components import render_execution_strip, status_badge_html, urgency_badge_html
from ui.data_access import (
    default_tomorrow_ist,
    get_appointments_table,
    get_callable_customers,
    get_human_review_queue,
    get_knowledge_base_documents,
    get_observability_records,
    get_overview_metrics,
    get_system_status,
    get_technician_schedule,
    mask_phone,
)
from ui.styles import safe_html

UI_TEST_DATE = date(2028, 12, 22)


def _unique_phone(prefix: str = "+9192") -> str:
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


def _resolve_seeded_service_date() -> date:
    """Read-only lookup of the seeded demonstration `slot_date` in PostgreSQL.

    Keeps seeded-data tests deterministic across midnight rollovers without
    hardcoding a fixed calendar date or altering production `default_tomorrow_ist()`.
    """
    with get_db_session() as db:
        seeded_date = db.execute(
            select(TechnicianSlot.slot_date)
            .group_by(TechnicianSlot.slot_date)
            .order_by(func.count(TechnicianSlot.id).desc(), TechnicianSlot.slot_date.desc())
            .limit(1)
        ).scalar_one_or_none()
    return seeded_date if isinstance(seeded_date, date) else default_tomorrow_ist()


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
def tracked_mongo_cleanup() -> Generator[set[int], None, None]:
    cids: set[int] = set()
    try:
        yield cids
    finally:
        if cids:
            id_list = list(cids)
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": id_list}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": id_list}})
            get_agent_decision_logs_collection().delete_many({"customer_id": {"$in": id_list}})


def _make_isolated_visit(
    session: Session,
    mongo_cids: set[int],
    *,
    start_t: time = time(10, 0),
    end_t: time = time(11, 30),
) -> tuple[Customer, Technician, Visit]:
    cust = Customer(
        full_name="UI Simulator Customer",
        phone=_unique_phone(),
        preferred_language=PreferredLanguage.ENGLISH.value,
        do_not_call=False,
    )
    tech = Technician(
        full_name="UI Simulator Tech",
        phone=_unique_phone(),
        specialization="Refrigerators and Washing Machines",
        is_active=True,
    )
    session.add_all([cust, tech])
    session.commit()
    mongo_cids.add(cust.id)

    slot = create_technician_slot(tech.id, UI_TEST_DATE, start_t, end_t, session=session)
    visit = Visit(
        customer_id=cust.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        problem_description="Initial issue",
        service_address="22 Indiranagar, Bengaluru",
        address_landmark="Near Metro",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    session.refresh(visit)
    return cust, tech, visit


# ---------------------------------------------------------------------------
# 1, 2, 18 & 19: Streamlit App Startup, Overview Rendering & Missing Config
# ---------------------------------------------------------------------------


def test_streamlit_app_starts_and_overview_loads_cleanly() -> None:
    """`app.py` boots via Streamlit AppTest and renders Overview with zero exceptions."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()

    assert not at.exception
    rendered_markdown = "\n".join(m.value for m in at.markdown)
    assert "Operations Overview" in rendered_markdown
    assert "Shramii Voice AI" in rendered_markdown


def test_overview_page_and_missing_groq_and_langsmith_notices() -> None:
    """Overview and Observability report missing Groq/LangSmith cleanly without crashing."""
    from agents.llm_config import (
        GroqSettings,
        LangSmithSettings,
        configure_langsmith_tracing,
    )

    empty_groq = GroqSettings(_env_file=None, GROQ_API_KEY=None, GROQ_MODEL=None)
    empty_ls = LangSmithSettings(
        _env_file=None,
        LANGSMITH_TRACING=False,
        LANGSMITH_API_KEY=None,
        LANGSMITH_PROJECT="shramii-voice-ai",
    )
    # Normal pytest execution must never require or auto-enable LangSmith.
    assert configure_langsmith_tracing(empty_ls) is False
    assert configure_langsmith_tracing() is False

    with (
        patch("ui.data_access.get_groq_settings", return_value=empty_groq),
        patch("ui.data_access.get_langsmith_settings", return_value=empty_ls),
    ):
        status = get_system_status()
        assert status["postgres"]["connected"] is True
        assert status["mongodb"]["authenticated"] is True
        assert status["env"]["groq_configured"] is False
        assert status["env"]["langsmith_active"] is False

        # Render Observability page in isolation via AppTest to verify LangSmith notice.
        at_obs = AppTest.from_string(
            "from ui.styles import apply_theme_styles\n"
            "from ui.pages.observability import render_observability_page\n"
            "apply_theme_styles()\n"
            "render_observability_page()\n",
            default_timeout=15,
        )
        at_obs.run()
        assert not at_obs.exception
        info_msgs = "\n".join(i.value for i in at_obs.info)
        assert "LangSmith" in info_msgs


# ---------------------------------------------------------------------------
# 3, 4 & 5: Real Database KPIs, No Fabricated Metrics, Masked Phone Selection
# ---------------------------------------------------------------------------


def test_real_seeded_metrics_no_fabricated_kpis_and_phone_masking() -> None:
    """KPI metrics match exact seeded DB counts; empty date returns 0; phones are masked."""
    # Verify production default service date remains tomorrow in Asia/Kolkata (not hardcoded).
    assert default_tomorrow_ist() == (now_ist() + timedelta(days=1)).date()

    service_date = _resolve_seeded_service_date()
    metrics = get_overview_metrics(service_date)
    assert metrics["ok"] is True
    assert metrics["total_appointments"] == 10
    assert metrics["total_technicians"] == 3
    assert metrics["waiting_list_count"] == 4
    assert metrics["available_slots"] == 5
    assert metrics["total_customers"] == 14

    # Far future date with no bookings must return 0 (never fabricated).
    empty_metrics = get_overview_metrics(date(2035, 1, 1))
    assert empty_metrics["ok"] is True
    assert empty_metrics["total_appointments"] == 0
    assert empty_metrics["available_slots"] == 0

    # Callable customers & appointments table must mask full phone numbers.
    callable_list = get_callable_customers(service_date)
    assert len(callable_list) == 10
    for item in callable_list:
        assert "••••••" in item["masked_phone"]
        assert "+919000" not in item["masked_phone"]

    rows, techs, _, err = get_appointments_table(service_date=service_date)
    assert err is None
    assert len(rows) == 10
    assert len(techs) == 3
    assert mask_phone("+919000200001") == "+91 •••••• 0001"
    assert "&lt;script&gt;" in safe_html("<script>alert(1)</script>")
    assert "Confirmed" in status_badge_html("confirmed")


# ---------------------------------------------------------------------------
# 6, 7, 8, 9, 10, 11 & 12: Call Simulator Flows via WorkflowRunner
# ---------------------------------------------------------------------------


def test_call_simulator_flows_confirm_cancel_reschedule_invalid_no_answer_and_multiturn(
    db_session: Session,
    tracked_mongo_cleanup: set[int],
) -> None:
    """Verify all Call Simulator interactions backed by the real LangGraph WorkflowRunner."""
    # Flow A: Start -> Invalid Key 7 -> Confirm 1 -> Multi-turn Details -> Completed
    c1, _, v1 = _make_isolated_visit(
        db_session, tracked_mongo_cleanup, start_t=time(9, 0), end_t=time(10, 30)
    )
    runner = WorkflowRunner(
        detail_service=DetailService(
            extractor=FakeDetailExtractor(
                {
                    "Washing machine leaking water": DetailExtraction(
                        appliance_problem="Washing machine leaking water",
                        confidence=0.95,
                    ),
                    "Near Indiranagar Metro, tomorrow 10 AM": DetailExtraction(
                        address_landmark="Near Indiranagar Metro",
                        preferred_time_text="Tomorrow 10 AM",
                        preferred_time_is_clear=True,
                        confidence=0.96,
                    ),
                }
            )
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(c1.id, v1.id)
    assert started.interaction_status == InteractionStatus.AWAITING_CUSTOMER

    inv = runner.submit_menu_response(started.thread_id, "7")
    assert inv.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert inv.visit_status == VisitStatus.PENDING_CONFIRMATION.value

    conf = runner.submit_menu_response(started.thread_id, "1")
    assert conf.visit_status == VisitStatus.CONFIRMED.value

    d1 = runner.submit_customer_message(started.thread_id, "Washing machine leaking water")
    assert d1.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert d1.missing_fields == ["address_landmark", "preferred_time_text"]

    d2 = runner.submit_customer_message(
        started.thread_id, "Near Indiranagar Metro, tomorrow 10 AM"
    )
    assert d2.interaction_status == InteractionStatus.COMPLETED
    assert d2.visit_status == VisitStatus.CONFIRMED.value

    # Flow B: Cancellation (2)
    c2, _, v2 = _make_isolated_visit(
        db_session, tracked_mongo_cleanup, start_t=time(11, 0), end_t=time(12, 30)
    )
    s2 = runner.start_workflow(c2.id, v2.id)
    canc = runner.submit_menu_response(s2.thread_id, "2")
    assert canc.interaction_status == InteractionStatus.COMPLETED
    assert canc.visit_status == VisitStatus.CANCELLED.value

    # Flow C: Rescheduling (3)
    c3, _, v3 = _make_isolated_visit(
        db_session, tracked_mongo_cleanup, start_t=time(13, 0), end_t=time(14, 30)
    )
    s3 = runner.start_workflow(c3.id, v3.id)
    resch = runner.submit_menu_response(s3.thread_id, "3")
    assert resch.visit_status == VisitStatus.RESCHEDULE_REQUESTED.value

    # Flow D: No Answer
    c4, _, v4 = _make_isolated_visit(
        db_session, tracked_mongo_cleanup, start_t=time(15, 0), end_t=time(16, 30)
    )
    s4 = runner.start_workflow(c4.id, v4.id)
    no_ans = runner.simulate_no_answer(s4.thread_id)
    assert no_ans.interaction_status == InteractionStatus.COMPLETED
    assert no_ans.visit_status == VisitStatus.PENDING_CONFIRMATION.value


# ---------------------------------------------------------------------------
# 13: Technician Schedule Rendering
# ---------------------------------------------------------------------------


def test_technician_schedule_data_and_page_rendering() -> None:
    """Technician Schedule uses real DecisionService schedule and renders cleanly in AppTest."""
    service_date = _resolve_seeded_service_date()
    schedule, err = get_technician_schedule(service_date)
    assert err is None
    assert schedule is not None
    assert schedule.summary.total_technicians == 3
    assert schedule.summary.total_booked_visits == 10
    assert schedule.summary.total_available_slots == 5

    with patch(
        "ui.pages.technician_schedule.default_tomorrow_ist",
        return_value=service_date,
    ):
        at_sched = AppTest.from_string(
            "from ui.styles import apply_theme_styles\n"
            "from ui.pages.technician_schedule import render_technician_schedule_page\n"
            "apply_theme_styles()\n"
            "render_technician_schedule_page()\n",
            default_timeout=15,
        )
        at_sched.run()
        assert not at_sched.exception
        md = "\n".join(m.value for m in at_sched.markdown)
        assert "Technician Schedule" in md
        assert "Rajesh Kumar Verma" in md
        assert service_date.isoformat() in md


# ---------------------------------------------------------------------------
# 14 & 15: Human Review Queue & Interrupted Workflow Resume
# ---------------------------------------------------------------------------


def test_human_review_queue_and_workflow_resume(
    db_session: Session,
    tracked_mongo_cleanup: set[int],
) -> None:
    """Urgent escalation appears in Human Review queue and resumes cleanly via WorkflowRunner."""
    cust, _, visit = _make_isolated_visit(db_session, tracked_mongo_cleanup)
    msg = "Burning smell coming from washing machine."
    runner = WorkflowRunner(
        detail_service=DetailService(
            extractor=FakeDetailExtractor(
                {
                    msg: DetailExtraction(
                        appliance_problem="Burning smell from washing machine",
                        urgency_level=UrgencyLevel.CRITICAL,
                        safety_flags=["burning_smell"],
                        confidence=0.97,
                    )
                }
            )
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(cust.id, visit.id)
    runner.submit_menu_response(started.thread_id, "1")
    paused = runner.submit_detail_response(started.thread_id, msg)
    assert paused.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW

    queue, err = get_human_review_queue()
    assert err is None
    matching = [c for c in queue if c["customer_id"] == cust.id and c["visit_id"] == visit.id]
    assert len(matching) == 1
    assert matching[0]["escalation_category"] == "URGENT_SAFETY"
    assert matching[0]["thread_id"] == started.thread_id

    resumed = runner.resume_human_review(
        started.thread_id,
        HumanResolutionInput(
            status=HumanReviewStatus.RESOLVED,
            reviewer_note="Senior safety technician dispatched.",
            resolution_category="safety_triaged",
            resolved_by="ops_lead",
        ),
    )
    assert resumed.interaction_status == InteractionStatus.COMPLETED
    assert resumed.human_review_status == HumanReviewStatus.RESOLVED


# ---------------------------------------------------------------------------
# 16 & 17: RAG Supported & Unsupported Questions + Knowledge Base Page
# ---------------------------------------------------------------------------


def test_rag_supported_and_unsupported_questions_and_kb_page(tmp_path: Path) -> None:
    """Knowledge Base displays documents and RAG handles supported vs unsupported queries."""
    kb = get_knowledge_base_documents()
    assert "Shramii Voice AI" in kb["faq_markdown"]
    assert "₹499–₹899" in kb["price_list_markdown"]
    assert kb["chroma"]["document_count"] == 29

    persist_dir = tmp_path / "ui_rag_chroma"
    embeddings = DeterministicMultilingualEmbeddings()
    coll_name = f"ui_kb_{uuid.uuid4().hex[:8]}"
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

    supported_service = RAGService(
        retriever=retriever,
        generator=FakeRAGGenerator(
            fixed_output=RawRAGAnswerOutput(
                answer="Demo estimate for washing machine drainage is ₹499–₹899.",
                is_supported=True,
                cited_chunk_ids=["price_list::1_washing_machine_drainage_repair::0"],
                confidence=0.95,
                requires_human=False,
                handoff_reason=None,
            )
        ),
        log_handoffs_to_mongo=False,
    )
    sup_ans = supported_service.answer_question(
        RAGQueryInput(customer_question="How much does washing machine drainage repair cost?")
    )
    assert sup_ans.is_supported is True
    assert "₹499–₹899" in sup_ans.answer

    unsupported_service = RAGService(
        retriever=retriever,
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
        log_handoffs_to_mongo=False,
    )
    unsup_ans = unsupported_service.answer_question(
        RAGQueryInput(
            customer_question="How much does a refrigerator compressor replacement cost?"
        )
    )
    assert unsup_ans.is_supported is False
    assert unsup_ans.requires_human is True

    at_kb = AppTest.from_string(
        "from ui.styles import apply_theme_styles\n"
        "from ui.pages.knowledge_base import render_knowledge_base_page\n"
        "apply_theme_styles()\n"
        "render_knowledge_base_page()\n",
        default_timeout=15,
    )
    at_kb.run()
    assert not at_kb.exception


# ---------------------------------------------------------------------------
# 20: Database Unavailable Graceful Behaviour
# ---------------------------------------------------------------------------


def test_database_unavailable_returns_clean_error_without_fake_data() -> None:
    """When PostgreSQL fails, data_access and Overview display an error and zero fake KPIs."""
    with patch(
        "ui.data_access.get_db_session",
        side_effect=OperationalError("CONNECT", {}, Exception("Simulated DB outage")),
    ):
        metrics = get_overview_metrics(default_tomorrow_ist())
        assert metrics["ok"] is False
        assert "PostgreSQL" in (metrics["error"] or "")

    with patch(
        "ui.data_access.verify_postgres_connection",
        side_effect=RuntimeError("PostgreSQL offline"),
    ):
        status = get_system_status()
        assert status["postgres"]["connected"] is False
        assert status["postgres"]["error"] is not None

    obs = get_observability_records(limit=5)
    assert "mongo" in obs and "checkpoint_threads" in obs


def test_phase11_ui_components_and_stable_call_simulator_selection() -> None:
    """Verify new design-system helpers escape HTML and Call Simulator keeps visit_id stable."""
    assert "Critical" in urgency_badge_html("critical")
    assert "badge-red" in urgency_badge_html("critical")
    strip = render_execution_strip(["dispatcher", "<script>x</script>"])
    assert "dispatcher" in strip
    assert "&lt;script&gt;x&lt;/script&gt;" in strip
    assert "<script>" not in strip

    # Confirm Call Simulator selectbox preserves visit_id when visit_status changes on rerun.
    visit_a = {
        "customer_id": 101,
        "customer_name": "Alpha Customer",
        "masked_phone": "+91 •••••• 1111",
        "preferred_language": "en",
        "do_not_call": False,
        "visit_id": 501,
        "appliance_type": "Refrigerator",
        "problem_description": "Low cooling",
        "service_address": "Bengaluru",
        "address_landmark": "Near Park",
        "preferred_time_text": "Morning",
        "visit_status": "pending_confirmation",
        "slot_id": 901,
        "slot_date": UI_TEST_DATE.isoformat(),
        "slot_window": "09:00–10:30 IST",
        "technician_name": "Tech A",
    }
    visit_b_pending = {
        **visit_a,
        "customer_id": 102,
        "customer_name": "Beta Customer",
        "visit_id": 502,
    }
    visit_b_confirmed = {**visit_b_pending, "visit_status": "confirmed"}

    with patch(
        "ui.pages.call_simulator.get_callable_customers",
        side_effect=[[visit_a, visit_b_pending], [visit_a, visit_b_confirmed]],
    ):
        at = AppTest.from_string(
            "from ui.styles import apply_theme_styles\n"
            "from ui.pages.call_simulator import render_call_simulator_page\n"
            "apply_theme_styles()\n"
            "render_call_simulator_page()\n",
            default_timeout=15,
        )
        at.run()
        assert not at.exception
        at.selectbox(key="call_sim_customer_selector").select(502).run()
        assert not at.exception
        assert at.selectbox(key="call_sim_customer_selector").value == 502
        rendered = "\n".join(m.value for m in at.markdown)
        assert "Beta Customer" in rendered
        assert "Confirmed" in rendered

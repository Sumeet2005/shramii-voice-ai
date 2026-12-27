"""Targeted regression & integration tests for all verified dynamic-data audit fixes.

Covers Fixes 1–6 using strictly isolated synthetic PostgreSQL/MongoDB records
(cleaned up on teardown) so seeded demonstration records remain untouched.
"""

from __future__ import annotations

import uuid
from datetime import date, time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from bson import ObjectId
from pydantic import SecretStr
from sqlalchemy import delete, text
from streamlit.testing.v1 import AppTest

from agents.llm_config import GroqSettings, LangSmithSettings
from agents.schemas.decision import EscalationCategory, HumanEscalation
from agents.schemas.detail import DetailExtraction
from database.connection import get_db_session, get_engine
from database.enums import PreferredLanguage, UrgencyLevel, VisitStatus
from database.init_db import initialize_databases
from database.models import CallResponse, Customer, Technician, TechnicianSlot, Visit
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
)
from graph.checkpointer import create_in_memory_checkpointer
from graph.runner import WorkflowRunner
from graph.state import HumanResolutionInput, HumanReviewStatus, InteractionStatus
from services.decision_service import DecisionService
from services.detail_service import DetailService
from services.scheduler import create_technician_slot, reserve_slot
from tests.test_detail_agent import FakeDetailExtractor
from ui.data_access import (
    default_tomorrow_ist,
    get_appointments_table,
    get_env_config_status,
    get_human_review_queue,
    get_observability_records,
    get_overview_metrics,
    get_system_status,
    get_technician_schedule,
    mark_manual_escalation_resolved,
)
from ui.pages.call_simulator import resolve_visit_service_date
from ui.pages.knowledge_base import format_embedding_model_label

AUDIT_TEST_DATE = date(2029, 3, 15)


def _unique_phone(prefix: str = "+9197") -> str:
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


@pytest.fixture(scope="module", autouse=True)
def ensure_databases_ready() -> None:
    initialize_databases()


# ---------------------------------------------------------------------------
# FIX 1 — Connection Status Accuracy (No "Connected" for Config-Only Services)
# ---------------------------------------------------------------------------


def test_fix1_groq_and_langsmith_status_labels_never_report_connected() -> None:
    """Configured credentials map to 'configured'/'disabled'/'unavailable', never 'connected'."""
    configured_groq = GroqSettings(
        _env_file=None,
        GROQ_API_KEY=SecretStr("gsk_synthetic_test_value_not_real"),
        GROQ_MODEL="openai/gpt-oss-120b",
    )
    tracing_only_ls = LangSmithSettings(
        _env_file=None,
        LANGSMITH_TRACING=True,
        LANGSMITH_API_KEY=SecretStr("lsv2_tr_synthetic_test_value"),
        LANGSMITH_PROJECT="shramii-voice-ai",
    )
    with (
        patch("ui.data_access.get_groq_settings", return_value=configured_groq),
        patch("ui.data_access.get_langsmith_settings", return_value=tracing_only_ls),
    ):
        env = get_env_config_status()
        assert env["groq_status"] == "configured"
        assert env["langsmith_status"] == "configured"
        assert env["langsmith_key_type"] == "tracing_only"

    # Tracing enabled but API key absent -> unavailable
    missing_key_ls = LangSmithSettings(
        _env_file=None,
        LANGSMITH_TRACING=True,
        LANGSMITH_API_KEY=None,
        LANGSMITH_PROJECT="shramii-voice-ai",
    )
    disabled_groq = GroqSettings(_env_file=None, GROQ_API_KEY=None)
    with (
        patch("ui.data_access.get_groq_settings", return_value=disabled_groq),
        patch("ui.data_access.get_langsmith_settings", return_value=missing_key_ls),
    ):
        env_missing = get_env_config_status()
        assert env_missing["groq_status"] == "disabled"
        assert env_missing["langsmith_status"] == "unavailable"

    # Tracing explicitly disabled -> disabled
    disabled_ls = LangSmithSettings(
        _env_file=None,
        LANGSMITH_TRACING=False,
        LANGSMITH_API_KEY=SecretStr("lsv2_tr_synthetic_test_value"),
    )
    with (
        patch("ui.data_access.get_groq_settings", return_value=disabled_groq),
        patch("ui.data_access.get_langsmith_settings", return_value=disabled_ls),
    ):
        env_disabled = get_env_config_status()
        assert env_disabled["langsmith_status"] == "disabled"


def test_fix1_sidebar_and_observability_render_accurate_status_badges() -> None:
    """Sidebar & Observability render 'Connection Verified' for DBs and 'Configured' for APIs."""
    configured_groq = GroqSettings(
        _env_file=None,
        GROQ_API_KEY=SecretStr("gsk_synthetic_test_value_not_real"),
        GROQ_MODEL="openai/gpt-oss-120b",
    )
    tracing_only_ls = LangSmithSettings(
        _env_file=None,
        LANGSMITH_TRACING=True,
        LANGSMITH_API_KEY=SecretStr("lsv2_tr_synthetic_test_value"),
        LANGSMITH_PROJECT="shramii-voice-ai",
    )
    with (
        patch("ui.data_access.get_groq_settings", return_value=configured_groq),
        patch("ui.data_access.get_langsmith_settings", return_value=tracing_only_ls),
    ):
        at_obs = AppTest.from_string(
            "from ui.styles import apply_theme_styles\n"
            "from ui.pages.observability import render_observability_page\n"
            "apply_theme_styles()\n"
            "render_observability_page()\n",
            default_timeout=20,
        )
        at_obs.run()
        assert not at_obs.exception
        rendered = "\n".join(m.value for m in at_obs.markdown)
        assert "Connection Verified" in rendered
        assert "Configured" in rendered
        assert "Groq LLM" in rendered
        assert "tracing_only" in rendered
        assert "badge-teal\">Connected<" not in rendered


# ---------------------------------------------------------------------------
# FIX 2 — Human Escalation Counting & MongoDB/PostgreSQL Resolution Consistency
# ---------------------------------------------------------------------------


def test_fix2_isolated_unresolved_and_resolved_escalations_consistency() -> None:
    """Unresolved vs resolved counts stay accurate across Overview, Schedule, Review, and DBs."""
    created: dict[str, list[int]] = {"cust": [], "tech": [], "slot": [], "visit": []}
    mongo_cids: list[int] = []
    manual_log_ids: list[str] = []

    baseline_metrics = get_overview_metrics(AUDIT_TEST_DATE)
    baseline_unresolved = baseline_metrics["unresolved_human_escalations"]
    baseline_resolved = baseline_metrics["resolved_human_escalations"]

    try:
        with get_db_session() as db:
            tech = Technician(
                full_name="Escalation Audit Tech",
                phone=_unique_phone(),
                specialization="Refrigerators and Washing Machines",
                is_active=True,
            )
            cust_1 = Customer(
                full_name="Escalation Resolvable Customer",
                phone=_unique_phone(),
                preferred_language=PreferredLanguage.ENGLISH.value,
                do_not_call=False,
            )
            cust_2 = Customer(
                full_name="Escalation Still Pending Customer",
                phone=_unique_phone(),
                preferred_language=PreferredLanguage.ENGLISH.value,
                do_not_call=False,
            )
            db.add_all([tech, cust_1, cust_2])
            db.commit()

            slot_1 = create_technician_slot(
                tech.id, AUDIT_TEST_DATE, time(9, 0), time(10, 30), session=db
            )
            slot_2 = create_technician_slot(
                tech.id, AUDIT_TEST_DATE, time(11, 0), time(12, 30), session=db
            )
            visit_1 = Visit(
                customer_id=cust_1.id,
                slot_id=None,
                appliance_type="Front-Load Washing Machine",
                problem_description="Initial spin noise",
                service_address="10 Indiranagar, Bengaluru",
                status=VisitStatus.PENDING_CONFIRMATION,
            )
            visit_2 = Visit(
                customer_id=cust_2.id,
                slot_id=None,
                appliance_type="Double-Door Refrigerator",
                problem_description="Initial cooling issue",
                service_address="20 Koramangala, Bengaluru",
                status=VisitStatus.ESCALATED,
            )
            db.add_all([visit_1, visit_2])
            db.commit()

            reserve_slot(visit_1.id, slot_1.id, session=db)
            reserve_slot(visit_2.id, slot_2.id, session=db)

            created["tech"].append(tech.id)
            created["cust"].extend([cust_1.id, cust_2.id])
            created["slot"].extend([slot_1.id, slot_2.id])
            created["visit"].extend([visit_1.id, visit_2.id])
            mongo_cids.extend([cust_1.id, cust_2.id])
            c1_id, v1_id, s1_id = cust_1.id, visit_1.id, slot_1.id
            c2_id, v2_id = cust_2.id, visit_2.id

        # Case A: Trigger real LangGraph interrupt escalation on visit_1 (burning smell).
        burning_msg = "Burning smell coming from motor!"
        runner = WorkflowRunner(
            detail_service=DetailService(
                extractor=FakeDetailExtractor(
                    {
                        burning_msg: DetailExtraction(
                            appliance_problem="Burning smell from motor",
                            urgency_level=UrgencyLevel.CRITICAL,
                            safety_flags=["burning_smell"],
                            confidence=0.97,
                        )
                    }
                )
            ),
            checkpointer=create_in_memory_checkpointer(),
        )
        started = runner.start_workflow(c1_id, v1_id, service_date=AUDIT_TEST_DATE)
        runner.submit_menu_response(started.thread_id, "1")
        paused = runner.submit_detail_response(started.thread_id, burning_msg)
        assert paused.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
        assert paused.human_escalation_log_id is not None

        # Case B: Create a second standalone unresolved escalation on visit_2.
        dec_service = DecisionService()
        log_2_id, _ = dec_service.record_human_escalation(
            HumanEscalation(
                customer_id=c2_id,
                visit_id=v2_id,
                escalation_category=EscalationCategory.URGENT_SAFETY,
                urgency_level=UrgencyLevel.CRITICAL,
                reason="Sparks observed near power cord.",
                recommended_human_action="Immediate safety callback.",
            )
        )
        assert log_2_id is not None
        manual_log_ids.append(log_2_id)

        # BEFORE RESOLUTION: Both cases are unresolved and visible everywhere.
        mid_metrics = get_overview_metrics(AUDIT_TEST_DATE)
        assert mid_metrics["unresolved_human_escalations"] == baseline_unresolved + 2
        assert mid_metrics["resolved_human_escalations"] == baseline_resolved

        mid_sched, err_sched = get_technician_schedule(AUDIT_TEST_DATE)
        assert err_sched is None and mid_sched is not None
        mid_esc_visits = {e.visit_id for e in mid_sched.human_escalations}
        assert v1_id in mid_esc_visits and v2_id in mid_esc_visits

        # RESOLVE Case A via LangGraph resume_human_review().
        resumed = runner.resume_human_review(
            started.thread_id,
            HumanResolutionInput(
                status=HumanReviewStatus.RESOLVED,
                reviewer_note="Safety technician dispatched and customer instructed to unplug.",
                resolution_category="safety_triaged",
                resolved_by="audit_ops_lead",
            ),
        )
        assert resumed.interaction_status == InteractionStatus.COMPLETED
        assert resumed.visit_status == VisitStatus.CONFIRMED.value

        # Verify PostgreSQL + MongoDB consistency for Case A:
        # - Visit #1 transitioned out of ESCALATED back to CONFIRMED with slot intact.
        # - Historical MongoDB log is preserved (requires_human=True) with status='resolved'.
        with get_db_session() as verify_db:
            v1_after = verify_db.get(Visit, v1_id)
            assert v1_after is not None
            assert v1_after.status == VisitStatus.CONFIRMED
            assert v1_after.slot_id == s1_id

        log_1_doc = get_agent_decision_logs_collection().find_one(
            {"_id": ObjectId(paused.human_escalation_log_id)}
        )
        assert log_1_doc is not None
        assert log_1_doc["requires_human"] is True
        assert log_1_doc["decision_metadata"]["human_review_status"] == "resolved"

        # AFTER RESOLVING Case A ONLY:
        # - Unresolved drops by 1 (only Case B remains), resolved increases by 1!
        after_a_metrics = get_overview_metrics(AUDIT_TEST_DATE)
        assert after_a_metrics["unresolved_human_escalations"] == baseline_unresolved + 1
        assert after_a_metrics["resolved_human_escalations"] == baseline_resolved + 1

        after_a_sched, _ = get_technician_schedule(AUDIT_TEST_DATE)
        assert after_a_sched is not None
        after_a_esc_visits = {e.visit_id for e in after_a_sched.human_escalations}
        assert v1_id not in after_a_esc_visits
        assert v2_id in after_a_esc_visits

        queue, q_err = get_human_review_queue()
        assert q_err is None
        case_a_row = next(c for c in queue if c["log_id"] == paused.human_escalation_log_id)
        case_b_row = next(c for c in queue if c["log_id"] == log_2_id)
        assert case_a_row["review_status"] == "resolved"
        assert case_b_row["review_status"] == "pending"

        # RESOLVE Case B via manual resolution path (releasing slot via explicit CANCELLED).
        ok_b, _ = mark_manual_escalation_resolved(
            log_2_id,
            status=HumanReviewStatus.RESOLVED.value,
            reviewer_note="Customer cancelled after safety triage.",
            resolution_category="safety_cancelled",
            resolved_by="audit_ops_lead",
            visit_id=v2_id,
            target_visit_status=VisitStatus.CANCELLED,
        )
        assert ok_b is True

        with get_db_session() as verify_db:
            v2_after = verify_db.get(Visit, v2_id)
            assert v2_after is not None
            assert v2_after.status == VisitStatus.CANCELLED
            assert v2_after.slot_id is None

        # AFTER RESOLVING BOTH: Unresolved returns to baseline; resolved increases by 2.
        after_both_metrics = get_overview_metrics(AUDIT_TEST_DATE)
        assert after_both_metrics["unresolved_human_escalations"] == baseline_unresolved
        assert after_both_metrics["resolved_human_escalations"] == baseline_resolved + 2
    finally:
        if mongo_cids:
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": mongo_cids}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": mongo_cids}})
            get_agent_decision_logs_collection().delete_many({"customer_id": {"$in": mongo_cids}})
        if manual_log_ids:
            get_agent_decision_logs_collection().delete_many(
                {"_id": {"$in": [ObjectId(i) for i in manual_log_ids]}}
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


# ---------------------------------------------------------------------------
# FIX 3 — Dynamic Service Date in Call Simulator
# ---------------------------------------------------------------------------


def test_fix3_call_simulator_resolves_selected_visit_slot_date() -> None:
    """`resolve_visit_service_date` uses the selected visit's slot_date, falling back safely."""
    custom_date = date(2029, 4, 10)
    assert resolve_visit_service_date({"slot_date": "2029-04-10"}) == custom_date
    assert resolve_visit_service_date({"slot_date": custom_date}) == custom_date
    assert (
        resolve_visit_service_date({"slot_date": default_tomorrow_ist().isoformat()})
        == default_tomorrow_ist()
    )
    assert resolve_visit_service_date({"slot_date": None}) == default_tomorrow_ist()
    assert resolve_visit_service_date({}) == default_tomorrow_ist()


def test_fix3_start_call_button_passes_selected_visit_slot_date_to_workflow() -> None:
    """Starting a simulated call sends the selected visit's slot_date, not hardcoded tomorrow."""
    custom_visit = {
        "customer_id": 9999,
        "customer_name": "Custom Date Customer",
        "masked_phone": "+91 •••••• 1234",
        "preferred_language": "en",
        "do_not_call": False,
        "visit_id": 8888,
        "appliance_type": "Split Air Conditioner",
        "problem_description": "Low cooling",
        "service_address": "Bengaluru",
        "address_landmark": "Near Park",
        "preferred_time_text": "Morning",
        "visit_status": "pending_confirmation",
        "slot_id": 7777,
        "slot_date": "2029-04-10",
        "slot_window": "09:00–10:30 IST",
        "technician_name": "Suresh Babu Nair",
    }
    mock_runner = MagicMock()
    mock_runner.get_thread_state.return_value = {}
    mock_runner.graph.get_state.return_value = None
    fake_result = MagicMock()
    fake_result.thread_id = "sim-8888-test"
    fake_result.model_dump.return_value = {"thread_id": "sim-8888-test"}
    mock_runner.start_workflow.return_value = fake_result

    with (
        patch("ui.pages.call_simulator.get_callable_customers", return_value=[custom_visit]),
        patch("ui.pages.call_simulator.get_workflow_runner", return_value=mock_runner),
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
        start_btn = next(b for b in at.button if b.label == "Start Simulated Call")
        start_btn.click().run()
        assert not at.exception

        mock_runner.start_workflow.assert_called_once()
        _, kwargs = mock_runner.start_workflow.call_args
        assert kwargs["service_date"] == date(2029, 4, 10)
        assert kwargs["customer_id"] == 9999
        assert kwargs["visit_id"] == 8888


# ---------------------------------------------------------------------------
# FIX 4 — Dynamic Configuration Display (Embedding Model & Active Technicians)
# ---------------------------------------------------------------------------


def test_fix4_dynamic_embedding_label_active_technicians_and_overview_sublabel() -> None:
    """Embedding label derives from config; active techs filter `is_active`; no 'synthetic'."""
    assert (
        format_embedding_model_label(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        == "paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert format_embedding_model_label("BAAI/bge-m3") == "bge-m3"
    assert format_embedding_model_label("") == "Unavailable"

    # Verify active_technicians excludes inactive technicians using an isolated inactive row.
    inactive_tech_id: int | None = None
    try:
        baseline = get_overview_metrics(default_tomorrow_ist())
        with get_db_session() as db:
            inactive = Technician(
                full_name="Inactive Audit Tech",
                phone=_unique_phone(),
                specialization="Air Conditioners",
                is_active=False,
            )
            db.add(inactive)
            db.commit()
            inactive_tech_id = inactive.id

        after = get_overview_metrics(default_tomorrow_ist())
        assert after["total_technicians"] == baseline["total_technicians"] + 1
        assert after["active_technicians"] == baseline["active_technicians"]
    finally:
        if inactive_tech_id is not None:
            with get_db_session() as cleanup:
                cleanup.execute(delete(Technician).where(Technician.id == inactive_tech_id))
                cleanup.commit()

    # Overview UI must not contain hardcoded "synthetic" customer sublabel.
    at_ov = AppTest.from_string(
        "from ui.styles import apply_theme_styles\n"
        "from ui.pages.overview import render_overview_page\n"
        "apply_theme_styles()\n"
        "render_overview_page()\n",
        default_timeout=20,
    )
    at_ov.run()
    assert not at_ov.exception
    rendered = "\n".join(m.value for m in at_ov.markdown)
    assert "synthetic" not in rendered.lower()
    assert "registered customers" in rendered.lower()


# ---------------------------------------------------------------------------
# FIX 5 — Observability Exact Totals & Chronological Checkpoint Ordering
# ---------------------------------------------------------------------------


def test_fix5_observability_exact_totals_and_chronological_checkpoints() -> None:
    """Observability reports true DB totals independently of `limit` and sorts chronologically."""
    obs_small = get_observability_records(limit=1)
    obs_all = get_observability_records(limit=50)

    assert obs_small["limit"] == 1
    assert len(obs_small["mongo"]["transcripts"]) <= 1
    assert len(obs_small["checkpoint_threads"]) <= 1

    # Exact totals must match real DB counts even when limit=1.
    assert obs_small["totals"]["transcripts"] == get_call_transcripts_collection().count_documents(
        {}
    )
    assert obs_small["totals"]["decision_logs"] == (
        get_agent_decision_logs_collection().count_documents({})
    )
    with get_engine().connect() as conn:
        distinct_threads = int(
            conn.execute(text("SELECT COUNT(DISTINCT thread_id) FROM checkpoints")).scalar_one()
        )
    assert obs_small["totals"]["checkpoint_threads"] == distinct_threads

    # Chronological ordering check: timestamps strictly non-increasing.
    timestamps = [
        item["last_updated_at"]
        for item in obs_all["checkpoint_threads"]
        if item.get("last_updated_at")
    ]
    assert timestamps == sorted(timestamps, reverse=True)


# ---------------------------------------------------------------------------
# FIX 6 — Query Efficiency (No Redundant Double Queries)
# ---------------------------------------------------------------------------


def test_fix6_appointments_single_query_and_app_single_system_status_per_render() -> None:
    """Appointments queries PostgreSQL once per render; app.py checks system status once."""
    with patch(
        "ui.pages.appointments.get_appointments_table",
        wraps=get_appointments_table,
    ) as spy_appt:
        at_appt = AppTest.from_string(
            "from ui.styles import apply_theme_styles\n"
            "from ui.pages.appointments import render_appointments_page\n"
            "apply_theme_styles()\n"
            "render_appointments_page()\n",
            default_timeout=15,
        )
        at_appt.run()
        assert not at_appt.exception
        assert spy_appt.call_count == 1

    # `app.py` calls `get_system_status()` once per rerun and reuses it across sidebar & page.
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch("ui.data_access.get_system_status", wraps=get_system_status) as spy_status:
        with patch("app.get_system_status", side_effect=spy_status):
            at_app = AppTest.from_file(app_path, default_timeout=20)
            at_app.run()
            assert not at_app.exception
            assert spy_status.call_count == 1

            # A second rerun must execute a fresh live check (never stale across reruns).
            at_app.run()
            assert not at_app.exception
            assert spy_status.call_count == 2


# ---------------------------------------------------------------------------
# FIX 7 — AppTest Smoke Verification for ALL 8 Dashboard Pages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("module_path", "func_name", "expected_heading"),
    [
        ("ui.pages.overview", "render_overview_page", "Operations Overview"),
        ("ui.pages.call_simulator", "render_call_simulator_page", "Call Simulator"),
        ("ui.pages.agent_workflow", "render_agent_workflow_page", "Agent Workflow"),
        ("ui.pages.appointments", "render_appointments_page", "Appointments"),
        ("ui.pages.technician_schedule", "render_technician_schedule_page", "Technician Schedule"),
        ("ui.pages.human_review", "render_human_review_page", "Human Review Queue"),
        ("ui.pages.knowledge_base", "render_knowledge_base_page", "Knowledge Base"),
        ("ui.pages.observability", "render_observability_page", "Observability"),
    ],
)
def test_all_8_dashboard_pages_render_cleanly(
    module_path: str,
    func_name: str,
    expected_heading: str,
) -> None:
    """Every single one of the 8 Streamlit dashboard pages renders cleanly via AppTest."""
    script = (
        "from ui.styles import apply_theme_styles\n"
        f"from {module_path} import {func_name}\n"
        "apply_theme_styles()\n"
        f"{func_name}()\n"
    )
    at = AppTest.from_string(script, default_timeout=25)
    at.run()
    assert not at.exception
    rendered = "\n".join(m.value for m in at.markdown)
    assert expected_heading in rendered

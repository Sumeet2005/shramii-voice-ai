"""Backend data-access layer and cached resource providers for the Streamlit UI.

All database reads, workflow runner instances, health checks, and schedule
queries live here so page modules remain clean, thin, and testable without
duplicating backend business logic or storing live DB clients in session_state.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import dotenv_values
from pymongo.errors import PyMongoError
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import selectinload

from agents.llm_config import get_groq_settings, get_langsmith_settings
from agents.schemas.decision import TechnicianSchedule
from database.connection import (
    get_db_session,
    get_engine,
    now_ist,
    to_business_tz,
    verify_mongo_connection,
    verify_postgres_connection,
)
from database.enums import VisitStatus, WaitingListStatus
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
    resolved_human_escalation_filter,
    unresolved_human_escalation_filter,
)
from graph.checkpointer import get_postgres_checkpointer
from graph.runner import WorkflowRunner
from rag.embeddings import get_embedding_settings
from rag.knowledge_base import DEFAULT_DOCUMENTS_DIR, get_chroma_settings
from rag.qa_service import RAGService
from rag.retriever import KnowledgeRetriever
from services.decision_service import DecisionService

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Privacy & Date Utilities
# ---------------------------------------------------------------------------


def mask_phone(phone: str | None) -> str:
    """Mask customer/technician phone numbers so full numbers are hidden by default."""
    if not phone:
        return "N/A"
    cleaned = phone.strip()
    if len(cleaned) <= 4:
        return "••••"
    prefix = cleaned[:3] if cleaned.startswith("+") else ""
    last4 = cleaned[-4:]
    return f"{prefix} •••••• {last4}".strip()


def default_tomorrow_ist() -> date:
    """Return tomorrow's date in Asia/Kolkata."""
    return (now_ist() + timedelta(days=1)).date()


# ---------------------------------------------------------------------------
# Cached Reusable Backend Services (Not Mutable Data!)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_knowledge_retriever() -> KnowledgeRetriever:
    """Return a cached `KnowledgeRetriever` using persistent ChromaDB."""
    return KnowledgeRetriever()


@st.cache_resource(show_spinner=False)
def get_rag_service() -> RAGService:
    """Return a cached `RAGService` sharing the cached `KnowledgeRetriever`."""
    return RAGService(retriever=get_knowledge_retriever())


@st.cache_resource(show_spinner=False)
def get_workflow_runner() -> WorkflowRunner:
    """Return a cached `WorkflowRunner` sharing the cached `RAGService` and PostgresSaver."""
    checkpointer = get_postgres_checkpointer(setup=True)
    return WorkflowRunner(
        rag_service=get_rag_service(),
        checkpointer=checkpointer,
    )


@st.cache_resource(show_spinner=False)
def get_decision_service() -> DecisionService:
    """Return a cached `DecisionService` instance."""
    return DecisionService()


@st.cache_resource(show_spinner=False)
def start_background_rag_warmup() -> dict[str, Any]:
    """Kick off a one-time non-blocking RAG warm-up thread per Streamlit server process.

    - Cached via `@st.cache_resource`, so it runs at most once and never blocks
      page rendering or reruns.
    - Skipped automatically during `pytest` runs so tests stay lightweight.
    - Any initialization error is captured cleanly without crashing Streamlit;
      foreground calls to `KnowledgeRetriever.ensure_initialized()` will still
      surface actionable errors.
    """
    status: dict[str, Any] = {"started": False, "ready": False, "error": None}
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return status

    retriever = get_knowledge_retriever()
    if retriever.is_initialized:
        status["ready"] = True
        return status

    def _warm() -> None:
        try:
            retriever.ensure_initialized()
            status["ready"] = True
        except Exception as exc:
            status["error"] = f"{type(exc).__name__}: {exc}"
            logger.warning("Background RAG warm-up failed (%s).", type(exc).__name__)

    worker = threading.Thread(target=_warm, name="shramii-rag-warmup", daemon=True)
    worker.start()
    status["started"] = True
    return status


# ---------------------------------------------------------------------------
# Safe System Connectivity & Configuration Checks (No Secret Exposure)
# ---------------------------------------------------------------------------


def get_env_config_status() -> dict[str, Any]:
    """Read non-sensitive configuration flags from environment and `.env`."""
    env_file = dotenv_values(".env")

    def _val(key: str, default: str = "") -> str:
        return (os.environ.get(key) or env_file.get(key) or default).strip()

    groq_settings = get_groq_settings()
    groq_configured = bool(
        groq_settings.groq_api_key and groq_settings.groq_api_key.get_secret_value().strip()
    )
    groq_status = "configured" if groq_configured else "disabled"

    ls_settings = get_langsmith_settings()
    langsmith_tracing = ls_settings.langsmith_tracing
    langsmith_key_set = ls_settings.has_api_key()
    langsmith_key_type = ls_settings.key_type()
    langsmith_project = ls_settings.resolve_project()
    langsmith_active = ls_settings.is_enabled()
    if langsmith_active:
        langsmith_status = "configured"
    elif langsmith_tracing and not langsmith_key_set:
        langsmith_status = "unavailable"
    else:
        langsmith_status = "disabled"

    app_env = _val("APP_ENV", "development")

    return {
        "app_env": app_env,
        "groq_configured": groq_configured,
        "groq_status": groq_status,
        "groq_model": groq_settings.resolve_model(),
        "langsmith_tracing": langsmith_tracing,
        "langsmith_key_set": langsmith_key_set,
        "langsmith_key_type": langsmith_key_type,
        "langsmith_active": langsmith_active,
        "langsmith_status": langsmith_status,
        "langsmith_project": langsmith_project,
    }


def get_chroma_health() -> dict[str, Any]:
    """Check ChromaDB collection status safely without downloading embedding weights."""
    chroma_settings = get_chroma_settings()
    emb_settings = get_embedding_settings()
    persist_dir = Path(chroma_settings.chroma_persist_directory).resolve()
    try:
        import chromadb

        if not persist_dir.exists():
            return {
                "connected": False,
                "collection_name": chroma_settings.chroma_collection_name,
                "persist_directory": str(persist_dir),
                "document_count": 0,
                "embedding_model": emb_settings.embedding_model_name,
                "error": "Chroma persistence directory not initialized yet. Run rag.ingestion.",
            }
        client = chromadb.PersistentClient(path=str(persist_dir))
        existing_names = [c.name for c in client.list_collections()]
        if chroma_settings.chroma_collection_name not in existing_names:
            return {
                "connected": True,
                "collection_name": chroma_settings.chroma_collection_name,
                "persist_directory": str(persist_dir),
                "document_count": 0,
                "embedding_model": emb_settings.embedding_model_name,
                "error": "Collection not found; run python -m rag.ingestion.",
            }
        coll = client.get_collection(chroma_settings.chroma_collection_name)
        return {
            "connected": True,
            "collection_name": chroma_settings.chroma_collection_name,
            "persist_directory": str(persist_dir),
            "document_count": int(coll.count()),
            "embedding_model": emb_settings.embedding_model_name,
            "error": None,
        }
    except Exception as exc:
        return {
            "connected": False,
            "collection_name": chroma_settings.chroma_collection_name,
            "persist_directory": str(persist_dir),
            "document_count": 0,
            "embedding_model": emb_settings.embedding_model_name,
            "error": f"ChromaDB unavailable ({type(exc).__name__}).",
        }


def get_system_status() -> dict[str, Any]:
    """Run live, secret-free connectivity checks across PostgreSQL, MongoDB, Chroma, and env."""
    env_cfg = get_env_config_status()

    pg_status: dict[str, Any] = {
        "connected": False,
        "database": None,
        "timezone": None,
        "error": None,
    }
    try:
        info = verify_postgres_connection()
        pg_status.update(info)
    except Exception as exc:
        pg_status["error"] = f"PostgreSQL unavailable ({type(exc).__name__})."

    mongo_status: dict[str, Any] = {
        "connected": False,
        "authenticated": False,
        "database": None,
        "error": None,
    }
    try:
        info = verify_mongo_connection()
        mongo_status.update(info)
    except Exception as exc:
        mongo_status["error"] = f"MongoDB unavailable ({type(exc).__name__})."

    chroma_status = get_chroma_health()

    return {
        "postgres": pg_status,
        "mongodb": mongo_status,
        "chroma": chroma_status,
        "env": env_cfg,
    }


_RENDER_SYSTEM_STATUS_KEY = "_shramii_render_system_status"


def set_render_system_status(status: dict[str, Any]) -> None:
    """Store a single-use system status snapshot for the active Streamlit render cycle."""
    st.session_state[_RENDER_SYSTEM_STATUS_KEY] = status


def get_current_system_status() -> dict[str, Any]:
    """Reuse the current render's system status once when available; otherwise run live checks.

    Popping the per-render snapshot guarantees operational health checks are never
    cached across reruns while eliminating duplicate probes between sidebar and page.
    """
    cached = st.session_state.pop(_RENDER_SYSTEM_STATUS_KEY, None)
    if isinstance(cached, dict):
        return cached
    return get_system_status()


# ---------------------------------------------------------------------------
# Real PostgreSQL & MongoDB Operational Queries
# ---------------------------------------------------------------------------


def get_overview_metrics(service_date: date) -> dict[str, Any]:
    """Compute real operational KPIs and chart datasets directly from PostgreSQL and MongoDB."""
    try:
        with get_db_session() as db:
            # Booked appointments for the target service date
            booked_visits = db.execute(
                select(Visit)
                .join(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
                .options(selectinload(Visit.slot).selectinload(TechnicianSlot.technician))
                .where(TechnicianSlot.slot_date == service_date)
            ).scalars().all()

            # All unassigned visits (cancelled, escalated, waiting)
            unassigned_visits = db.execute(
                select(Visit).where(Visit.slot_id.is_(None))
            ).scalars().all()

            slots = db.execute(
                select(TechnicianSlot)
                .options(
                    selectinload(TechnicianSlot.technician),
                    selectinload(TechnicianSlot.visit),
                )
                .where(TechnicianSlot.slot_date == service_date)
            ).scalars().all()

            technicians = db.execute(
                select(Technician).order_by(Technician.id.asc())
            ).scalars().all()

            waiting_count = db.execute(
                select(func.count(WaitingList.id)).where(
                    WaitingList.requested_date == service_date,
                    WaitingList.status == WaitingListStatus.WAITING,
                )
            ).scalar_one()

            total_customers = db.execute(select(func.count(Customer.id))).scalar_one()

            response_rows = db.execute(
                select(CallResponse.response_type, func.count(CallResponse.id))
                .group_by(CallResponse.response_type)
            ).all()

        status_counts: dict[str, int] = {}
        for v in booked_visits:
            key = v.status.value
            status_counts[key] = status_counts.get(key, 0) + 1
        for v in unassigned_visits:
            key = v.status.value
            status_counts[key] = status_counts.get(key, 0) + 1

        available_slots = sum(
            1 for s in slots if s.is_available and s.visit is None and s.technician.is_active
        )
        booked_slots = sum(1 for s in slots if s.visit is not None)

        tech_workload: list[dict[str, Any]] = []
        for tech in technicians:
            t_slots = [s for s in slots if s.technician_id == tech.id]
            t_booked = sum(1 for s in t_slots if s.visit is not None)
            t_open = sum(
                1 for s in t_slots if s.is_available and s.visit is None and tech.is_active
            )
            tech_workload.append(
                {
                    "technician": tech.full_name,
                    "specialization": tech.specialization,
                    "booked_slots": t_booked,
                    "available_slots": t_open,
                    "total_slots": len(t_slots),
                }
            )

        response_distribution = [
            {"response_type": rtype.value, "count": int(cnt)} for rtype, cnt in response_rows
        ]

        # Count unresolved and resolved human escalations separately from MongoDB
        # while preserving all historical decision logs.
        unresolved_mongo_escalations = 0
        resolved_mongo_escalations = 0
        mongo_warning: str | None = None
        try:
            decision_coll = get_agent_decision_logs_collection()
            unresolved_mongo_escalations = int(
                decision_coll.count_documents(unresolved_human_escalation_filter())
            )
            resolved_mongo_escalations = int(
                decision_coll.count_documents(resolved_human_escalation_filter())
            )
        except PyMongoError as exc:
            mongo_warning = f"MongoDB escalation count unavailable ({type(exc).__name__})."

        pg_escalated = status_counts.get(VisitStatus.ESCALATED.value, 0)
        unresolved_escalations = max(unresolved_mongo_escalations, pg_escalated)
        active_technicians = sum(1 for tech in technicians if tech.is_active)

        return {
            "ok": True,
            "error": None,
            "mongo_warning": mongo_warning,
            "service_date": service_date,
            "total_customers": int(total_customers),
            "total_technicians": len(technicians),
            "active_technicians": active_technicians,
            "total_appointments": len(booked_visits),
            "confirmed_visits": sum(
                1 for v in booked_visits if v.status == VisitStatus.CONFIRMED
            ),
            "pending_confirmations": sum(
                1 for v in booked_visits if v.status == VisitStatus.PENDING_CONFIRMATION
            ),
            "cancelled_visits": status_counts.get(VisitStatus.CANCELLED.value, 0),
            "rescheduled_visits": status_counts.get(VisitStatus.RESCHEDULED.value, 0)
            + status_counts.get(VisitStatus.RESCHEDULE_REQUESTED.value, 0),
            "available_slots": available_slots,
            "booked_slots": booked_slots,
            "waiting_list_count": int(waiting_count),
            "human_escalations": unresolved_escalations,
            "unresolved_human_escalations": unresolved_escalations,
            "resolved_human_escalations": resolved_mongo_escalations,
            "status_distribution": [
                {"status": k, "count": v} for k, v in sorted(status_counts.items())
            ],
            "technician_workload": tech_workload,
            "slot_breakdown": [
                {"slot_state": "Booked", "count": booked_slots},
                {"slot_state": "Available", "count": available_slots},
            ],
            "response_distribution": response_distribution,
        }
    except SQLAlchemyError as exc:
        return {
            "ok": False,
            "error": f"Failed to load overview metrics from PostgreSQL ({type(exc).__name__}).",
            "service_date": service_date,
        }


def get_callable_customers(service_date: date | None = None) -> list[dict[str, Any]]:
    """Return customers with upcoming visits for the Call Simulator selector."""
    try:
        with get_db_session() as db:
            stmt = (
                select(Visit, Customer, TechnicianSlot, Technician)
                .join(Customer, Visit.customer_id == Customer.id)
                .outerjoin(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
                .outerjoin(Technician, TechnicianSlot.technician_id == Technician.id)
                .order_by(
                    TechnicianSlot.slot_date.asc().nullslast(),
                    TechnicianSlot.start_time.asc().nullslast(),
                    Visit.id.asc(),
                )
            )
            if service_date is not None:
                stmt = stmt.where(
                    (TechnicianSlot.slot_date == service_date) | (Visit.slot_id.is_(None))
                )
            rows = db.execute(stmt).all()

        items: list[dict[str, Any]] = []
        for visit, customer, slot, tech in rows:
            slot_window = (
                f"{slot.start_time.strftime('%H:%M')}–{slot.end_time.strftime('%H:%M')} IST"
                if slot is not None
                else "Unassigned"
            )
            items.append(
                {
                    "customer_id": customer.id,
                    "customer_name": customer.full_name,
                    "masked_phone": mask_phone(customer.phone),
                    "preferred_language": customer.preferred_language,
                    "do_not_call": customer.do_not_call,
                    "visit_id": visit.id,
                    "appliance_type": visit.appliance_type,
                    "problem_description": visit.problem_description or "",
                    "service_address": visit.service_address,
                    "address_landmark": visit.address_landmark or "",
                    "preferred_time_text": visit.preferred_time_text or "",
                    "visit_status": visit.status.value,
                    "slot_id": slot.id if slot is not None else None,
                    "slot_date": slot.slot_date.isoformat() if slot is not None else None,
                    "slot_window": slot_window,
                    "technician_name": tech.full_name if tech is not None else "Unassigned",
                }
            )
        return items
    except SQLAlchemyError:
        return []


def filter_appointments_rows(
    rows: list[dict[str, Any]],
    *,
    status_filter: str = "All",
    technician_filter: str = "All",
    appliance_filter: str = "All",
    search_query: str = "",
) -> list[dict[str, Any]]:
    """Filter already-fetched PostgreSQL appointment rows in memory without re-querying."""
    q = search_query.strip().lower()
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if status_filter != "All" and row["status"] != status_filter:
            continue
        if technician_filter != "All" and row["technician"] != technician_filter:
            continue
        if appliance_filter != "All" and row["appliance"] != appliance_filter:
            continue
        if q and (
            q not in str(row["customer"]).lower()
            and q not in str(row["appliance"]).lower()
            and q not in str(row.get("_raw_problem", row["problem"])).lower()
            and q not in str(row.get("_raw_landmark", row["landmark"])).lower()
        ):
            continue
        filtered.append(row)
    return filtered


def get_appointments_table(
    *,
    service_date: date | None = None,
    status_filter: str = "All",
    technician_filter: str = "All",
    appliance_filter: str = "All",
    search_query: str = "",
) -> tuple[list[dict[str, Any]], list[str], list[str], str | None]:
    """Query PostgreSQL appointments with filters and masked customer phone numbers."""
    try:
        with get_db_session() as db:
            stmt = (
                select(Visit, Customer, TechnicianSlot, Technician)
                .join(Customer, Visit.customer_id == Customer.id)
                .outerjoin(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
                .outerjoin(Technician, TechnicianSlot.technician_id == Technician.id)
                .order_by(
                    TechnicianSlot.slot_date.asc().nullslast(),
                    TechnicianSlot.start_time.asc().nullslast(),
                    Visit.id.asc(),
                )
            )
            if service_date is not None:
                stmt = stmt.where(
                    (TechnicianSlot.slot_date == service_date) | (Visit.slot_id.is_(None))
                )
            rows = db.execute(stmt).all()

            tech_names = [
                t.full_name
                for t in db.execute(select(Technician).order_by(Technician.full_name.asc()))
                .scalars()
                .all()
            ]

        appliances = sorted({visit.appliance_type for visit, _, _, _ in rows})

        all_items: list[dict[str, Any]] = []
        for visit, customer, slot, tech in rows:
            tech_name = tech.full_name if tech is not None else "Unassigned"
            all_items.append(
                {
                    "visit_id": visit.id,
                    "customer_id": customer.id,
                    "customer": customer.full_name,
                    "phone": mask_phone(customer.phone),
                    "language": customer.preferred_language,
                    "do_not_call": customer.do_not_call,
                    "appliance": visit.appliance_type,
                    "problem": visit.problem_description or "—",
                    "landmark": visit.address_landmark or "—",
                    "_raw_problem": visit.problem_description or "",
                    "_raw_landmark": visit.address_landmark or "",
                    "appointment_date": slot.slot_date.isoformat() if slot else "Unassigned",
                    "time_slot": (
                        f"{slot.start_time.strftime('%H:%M')}–{slot.end_time.strftime('%H:%M')} IST"
                        if slot
                        else "Released / Unassigned"
                    ),
                    "technician": tech_name,
                    "status": visit.status.value,
                    "confirmation_state": (
                        "Confirmed"
                        if visit.status == VisitStatus.CONFIRMED
                        else "Pending"
                        if visit.status == VisitStatus.PENDING_CONFIRMATION
                        else visit.status.value.replace("_", " ").title()
                    ),
                }
            )

        filtered = filter_appointments_rows(
            all_items,
            status_filter=status_filter,
            technician_filter=technician_filter,
            appliance_filter=appliance_filter,
            search_query=search_query,
        )
        return filtered, tech_names, appliances, None
    except SQLAlchemyError as exc:
        return [], [], [], f"Failed to query appointments ({type(exc).__name__})."


def get_technician_schedule(service_date: date) -> tuple[TechnicianSchedule | None, str | None]:
    """Load real technician schedule via `DecisionService.build_tomorrow_schedule`."""
    try:
        schedule = get_decision_service().build_tomorrow_schedule(
            service_date=service_date,
            include_mongo_escalations=True,
        )
        return schedule, None
    except Exception as exc:
        return None, f"Could not load technician schedule ({type(exc).__name__})."


def get_human_review_queue() -> tuple[list[dict[str, Any]], str | None]:
    """Fetch human escalation cases from MongoDB `agent_decision_logs` with thread resumability."""
    try:
        coll = get_agent_decision_logs_collection()
        docs = list(coll.find({"requires_human": True}).sort("timestamp", -1).limit(100))
    except PyMongoError as exc:
        return [], f"MongoDB human review queue unavailable ({type(exc).__name__})."

    # Check which thread_ids currently have a live paused LangGraph checkpoint.
    runner: WorkflowRunner | None = None
    try:
        runner = get_workflow_runner()
    except Exception:
        runner = None

    # Preload customer names and visit appliance context from PostgreSQL best-effort.
    customer_names: dict[int, str] = {}
    visit_context: dict[int, dict[str, Any]] = {}
    try:
        cids = list({int(d["customer_id"]) for d in docs if d.get("customer_id") is not None})
        vids = list({int(d["visit_id"]) for d in docs if d.get("visit_id") is not None})
        if cids or vids:
            with get_db_session() as db:
                if cids:
                    for cust in db.execute(
                        select(Customer).where(Customer.id.in_(cids))
                    ).scalars():
                        customer_names[cust.id] = cust.full_name
                if vids:
                    for visit in db.execute(select(Visit).where(Visit.id.in_(vids))).scalars():
                        visit_context[visit.id] = {
                            "appliance_type": visit.appliance_type,
                            "problem_description": visit.problem_description or "",
                            "visit_status": visit.status.value,
                        }
    except SQLAlchemyError:
        pass

    cases: list[dict[str, Any]] = []
    for doc in docs:
        meta = doc.get("decision_metadata") or {}
        thread_id = meta.get("thread_id")
        review_status = meta.get("human_review_status", "pending")
        can_resume = False

        if thread_id and runner is not None and review_status == "pending":
            try:
                snap = runner.graph.get_state({"configurable": {"thread_id": str(thread_id)}})
                can_resume = bool(snap and snap.next)
            except Exception:
                can_resume = False

        cust_id = int(doc["customer_id"])
        raw_visit_id = doc.get("visit_id")
        v_info = visit_context.get(int(raw_visit_id), {}) if raw_visit_id is not None else {}
        appliance_type = (
            v_info.get("appliance_type")
            or meta.get("appliance_type")
            or "Unspecified Appliance"
        )
        cases.append(
            {
                "log_id": str(doc["_id"]),
                "customer_id": cust_id,
                "customer_name": customer_names.get(cust_id, f"Customer #{cust_id}"),
                "visit_id": raw_visit_id,
                "appliance_type": str(appliance_type),
                "problem_description": str(v_info.get("problem_description") or ""),
                "visit_status": v_info.get("visit_status"),
                "agent_name": doc.get("agent_name", "decision_agent"),
                "escalation_category": meta.get("escalation_category", "MANUAL_REVIEW"),
                "urgency_level": str(doc.get("urgency_level", "medium")),
                "reason": str(doc.get("reason", "")),
                "original_customer_message": meta.get("original_customer_message")
                or meta.get("customer_question")
                or "—",
                "extracted_details": meta.get("extracted_details"),
                "recommended_action": meta.get(
                    "recommended_human_action",
                    "Review customer context and follow up manually.",
                ),
                "thread_id": thread_id,
                "workflow_id": meta.get("workflow_id"),
                "trace_id": doc.get("langsmith_trace_id"),
                "review_status": review_status,
                "human_resolution": meta.get("human_resolution"),
                "can_resume": can_resume,
                "timestamp": doc.get("timestamp"),
            }
        )
    return cases, None


def mark_manual_escalation_resolved(
    log_id: str,
    *,
    status: str,
    reviewer_note: str,
    resolution_category: str,
    resolved_by: str = "human_operator",
    visit_id: int | None = None,
    target_visit_status: VisitStatus | None = None,
) -> tuple[bool, str]:
    """Resolve a standalone MongoDB escalation and keep PostgreSQL visit state consistent."""
    outcome = get_decision_service().resolve_human_escalation(
        log_id=log_id,
        visit_id=visit_id,
        review_status=status,
        reviewer_note=reviewer_note,
        resolution_category=resolution_category,
        resolved_by=resolved_by,
        target_visit_status=target_visit_status,
    )
    return bool(outcome["ok"]), str(outcome["message"])


def get_knowledge_base_documents() -> dict[str, Any]:
    """Read authoritative FAQ and demo price-list Markdown files plus ChromaDB metadata."""
    faq_path = DEFAULT_DOCUMENTS_DIR / "faq.md"
    price_path = DEFAULT_DOCUMENTS_DIR / "price_list.md"

    faq_text = faq_path.read_text(encoding="utf-8") if faq_path.exists() else ""
    price_text = price_path.read_text(encoding="utf-8") if price_path.exists() else ""

    return {
        "faq_markdown": faq_text,
        "price_list_markdown": price_text,
        "chroma": get_chroma_health(),
    }


def _format_checkpoint_timestamp_ist(raw_ts: str | None) -> str:
    """Format a LangGraph ISO checkpoint timestamp into Asia/Kolkata display format."""
    if not raw_ts or not raw_ts.strip():
        return "—"
    try:
        parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        return to_business_tz(parsed).strftime("%Y-%m-%d %H:%M:%S IST")
    except ValueError:
        return raw_ts[:19]


def get_observability_records(limit: int = 30) -> dict[str, Any]:
    """Load real MongoDB logs, exact totals, and chronologically ordered checkpoints."""
    mongo_data: dict[str, Any] = {
        "transcripts": [],
        "extracted_details": [],
        "decision_logs": [],
        "error": None,
    }
    totals: dict[str, int] = {
        "transcripts": 0,
        "extracted_details": 0,
        "decision_logs": 0,
        "checkpoint_threads": 0,
    }
    try:
        transcripts_coll = get_call_transcripts_collection()
        extracted_coll = get_extracted_details_collection()
        decisions_coll = get_agent_decision_logs_collection()

        totals["transcripts"] = int(transcripts_coll.count_documents({}))
        totals["extracted_details"] = int(extracted_coll.count_documents({}))
        totals["decision_logs"] = int(decisions_coll.count_documents({}))

        mongo_data["transcripts"] = list(
            transcripts_coll.find({}).sort("timestamp", -1).limit(limit)
        )
        mongo_data["extracted_details"] = list(
            extracted_coll.find({}).sort("timestamp", -1).limit(limit)
        )
        mongo_data["decision_logs"] = list(
            decisions_coll.find({}).sort("timestamp", -1).limit(limit)
        )
    except PyMongoError as exc:
        mongo_data["error"] = f"MongoDB records unavailable ({type(exc).__name__})."

    checkpoint_threads: list[dict[str, Any]] = []
    checkpoint_error: str | None = None
    try:
        engine = get_engine()
        if "checkpoints" in inspect(engine).get_table_names():
            with engine.connect() as conn:
                totals["checkpoint_threads"] = int(
                    conn.execute(
                        text("SELECT COUNT(DISTINCT thread_id) FROM checkpoints")
                    ).scalar_one()
                )
                rows = conn.execute(
                    text(
                        """
                        SELECT
                            thread_id,
                            COUNT(*) AS checkpoint_count,
                            MAX(checkpoint->>'ts') AS last_updated_at
                        FROM checkpoints
                        GROUP BY thread_id
                        ORDER BY MAX(checkpoint->>'ts') DESC NULLS LAST, thread_id DESC
                        LIMIT :lim
                        """
                    ),
                    {"lim": limit},
                ).mappings().all()
            checkpoint_threads = [
                {
                    "thread_id": r["thread_id"],
                    "checkpoint_count": int(r["checkpoint_count"]),
                    "last_updated_at": r["last_updated_at"],
                    "last_updated_ist": _format_checkpoint_timestamp_ist(r["last_updated_at"]),
                }
                for r in rows
            ]
    except SQLAlchemyError as exc:
        checkpoint_error = f"Checkpoint metadata unavailable ({type(exc).__name__})."

    return {
        "limit": limit,
        "totals": totals,
        "mongo": mongo_data,
        "checkpoint_threads": checkpoint_threads,
        "checkpoint_error": checkpoint_error,
    }

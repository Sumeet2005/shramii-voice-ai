"""Manual live Groq API integration verification for Shramii Voice AI.

Kept strictly outside `tests/` so the normal pytest suite never depends on a
live `GROQ_API_KEY`. Never prints or logs API keys, request headers, or `.env`
secrets.

Usage:
    python -m evaluation.verify_groq_live
"""

from __future__ import annotations

import json
import uuid
from datetime import date, time
from typing import Any

from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    RateLimitError,
)
from langchain_core.messages import HumanMessage
from sqlalchemy.orm import Session

from agents.detail_agent import DetailAgent
from agents.intent_classifier import GroqIntentClassifier
from agents.llm_config import (
    GroqConfigurationError,
    build_chat_groq,
    get_groq_settings,
)
from agents.schemas.calling import CallStage, CustomerIntent
from agents.schemas.detail import DetailAgentInput
from database.connection import close_all_connections, get_engine
from database.enums import PreferredLanguage, VisitStatus
from database.models import Customer, Technician, Visit
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
)
from graph.checkpointer import create_in_memory_checkpointer
from graph.runner import WorkflowRunner
from graph.state import InteractionStatus
from rag.qa_service import RAGService
from rag.retriever import KnowledgeRetriever
from rag.schemas import RAGQueryInput
from services.scheduler import create_technician_slot, reserve_slot


def _describe_groq_error(exc: Exception) -> str:
    """Return a clean, secret-free diagnostic message for Groq API exceptions."""
    if isinstance(exc, GroqConfigurationError):
        return f"Configuration error: {exc}"
    if isinstance(exc, AuthenticationError):
        return "AuthenticationError: GROQ_API_KEY was rejected by Groq (invalid or revoked key)."
    if isinstance(exc, RateLimitError):
        return "RateLimitError: Groq API rate limit or quota exceeded; retry later."
    if isinstance(exc, (NotFoundError, BadRequestError)):
        return f"{type(exc).__name__}: Requested model or schema parameter rejected by Groq."
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return f"{type(exc).__name__}: Network or timeout error communicating with Groq API."
    return f"{type(exc).__name__}: Live Groq call failed."


def verify_connection() -> tuple[bool, dict[str, Any]]:
    """Task 2: Verify basic ChatGroq connectivity using centralized settings."""
    settings = get_groq_settings()
    has_key = bool(settings.groq_api_key and settings.groq_api_key.get_secret_value().strip())
    model_name = settings.resolve_model()

    if not has_key:
        return False, {"error": "GROQ_API_KEY is not configured in .env.", "model": model_name}

    try:
        llm = build_chat_groq()
        response = llm.invoke(
            [
                HumanMessage(
                    content=(
                        "Reply with one short sentence confirming Shramii Voice AI "
                        "Groq connectivity."
                    )
                )
            ]
        )
        text_content = str(response.content).strip()
        return True, {
            "model": model_name,
            "timeout_seconds": settings.groq_timeout_seconds,
            "max_retries": settings.groq_max_retries,
            "strict_json_schema": settings.supports_strict_json_schema(),
            "response": text_content,
        }
    except Exception as exc:
        return False, {"model": model_name, "error": _describe_groq_error(exc)}


def verify_detail_agent_structured_output() -> tuple[bool, dict[str, Any]]:
    """Task 3: Verify live English, Hindi, and missing-field extraction via DetailAgent."""
    agent = DetailAgent()  # Uses default GroqDetailExtractor + centralized llm_config

    english_msg = (
        "My washing machine is not draining water. "
        "My address is near City Mall. Evening is preferred."
    )
    hindi_msg = (
        "मेरी वॉशिंग मशीन में पानी बाहर नहीं निकल रहा है। "
        "मेरा घर सिटी मॉल के पास है। मुझे शाम का समय चाहिए।"
    )
    partial_msg = "My AC is not cooling."

    results: dict[str, Any] = {}
    all_ok = True

    for label, lang, msg, expect_complete in (
        ("english", PreferredLanguage.ENGLISH.value, english_msg, True),
        ("hindi", PreferredLanguage.HINDI.value, hindi_msg, True),
        ("partial_missing_fields", PreferredLanguage.ENGLISH.value, partial_msg, False),
    ):
        try:
            res = agent.process_message(
                DetailAgentInput(
                    customer_id=999001,
                    visit_id=999001,
                    customer_message=msg,
                    preferred_language=lang,
                )
            )
            ext = res.extraction
            passed = res.is_complete is expect_complete
            if expect_complete:
                passed = passed and bool(
                    ext.appliance_problem
                    and (ext.address_landmark or ext.service_address)
                    and ext.preferred_time_text
                )
            else:
                passed = (
                    passed
                    and ext.appliance_problem is not None
                    and ext.address_landmark is None
                    and ext.preferred_time_text is None
                    and set(res.missing_fields) == {"address_landmark", "preferred_time_text"}
                )
            if not passed:
                all_ok = False
            results[label] = {
                "passed": passed,
                "is_complete": res.is_complete,
                "missing_fields": res.missing_fields,
                "extraction": ext.model_dump(mode="json"),
                "reply": res.customer_response,
            }
        except Exception as exc:
            all_ok = False
            results[label] = {"passed": False, "error": _describe_groq_error(exc)}

    return all_ok, results


def verify_rag_with_groq() -> tuple[bool, dict[str, Any]]:
    """Task 4: Verify supported FAQ, supported demo price, and unsupported price via RAGService."""
    retriever = KnowledgeRetriever()
    service = RAGService(retriever=retriever, log_handoffs_to_mongo=False)

    cases = (
        ("supported_faq", "en", "How can I cancel my scheduled repair appointment?", True, False),
        (
            "supported_demo_price",
            "en",
            "How much does washing machine drainage repair cost?",
            True,
            False,
        ),
        (
            "unsupported_price",
            "en",
            "How much does a refrigerator compressor replacement cost?",
            False,
            True,
        ),
    )

    results: dict[str, Any] = {}
    all_ok = True

    for label, lang, question, expect_supported, expect_human in cases:
        try:
            ans = service.answer_question(
                RAGQueryInput(
                    customer_question=question,
                    preferred_language=lang,
                )
            )
            passed = (
                ans.is_supported is expect_supported
                and ans.requires_human is expect_human
            )
            if expect_supported:
                passed = passed and len(ans.source_references) >= 1
            if not passed:
                all_ok = False
            results[label] = {
                "passed": passed,
                "is_supported": ans.is_supported,
                "requires_human": ans.requires_human,
                "top_relevance_score": ans.top_relevance_score,
                "threshold": ans.relevance_threshold,
                "sources": [r.chunk_id for r in ans.source_references],
                "handoff_reason": ans.handoff_reason,
                "answer": ans.answer,
            }
        except Exception as exc:
            all_ok = False
            results[label] = {"passed": False, "error": _describe_groq_error(exc)}

    return all_ok, results


def verify_end_to_end_langgraph() -> tuple[bool, dict[str, Any]]:
    """Task 5: Verify LangGraph WorkflowRunner -> live DetailAgent -> DecisionAgent (isolated)."""
    engine = get_engine()
    connection = engine.connect()
    outer_tx = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    created_cust_id: int | None = None

    try:
        phone_a = f"+9191{str(uuid.uuid4().int % 10**8).zfill(8)}"
        phone_b = f"+9191{str(uuid.uuid4().int % 10**8).zfill(8)}"
        cust = Customer(
            full_name="Live Groq E2E Customer",
            phone=phone_a,
            preferred_language="en",
            do_not_call=False,
        )
        tech = Technician(
            full_name="Live Groq E2E Tech",
            phone=phone_b,
            specialization="Refrigerators and Washing Machines",
            is_active=True,
        )
        session.add_all([cust, tech])
        session.commit()
        created_cust_id = cust.id

        slot = create_technician_slot(
            tech.id, date(2028, 12, 26), time(10, 0), time(11, 30), session=session
        )
        visit = Visit(
            customer_id=cust.id,
            slot_id=None,
            appliance_type="Front-Load Washing Machine",
            problem_description="Initial booking",
            service_address="12 MG Road, Bengaluru",
            status=VisitStatus.PENDING_CONFIRMATION,
        )
        session.add(visit)
        session.commit()
        reserve_slot(visit.id, slot.id, session=session)

        # Use REAL DetailService (GroqDetailExtractor) and REAL RAGService (GroqRAGAnswerGenerator)
        runner = WorkflowRunner(
            session_getter=lambda: session,
            checkpointer=create_in_memory_checkpointer(),
        )
        t1 = runner.start_workflow(cust.id, visit.id)
        t2 = runner.submit_menu_response(t1.thread_id, "1")
        t3 = runner.submit_detail_response(
            t1.thread_id,
            "My washing machine is not draining water. My address is near City Mall. "
            "Evening is preferred.",
        )

        # Also test unsupported price -> human handoff pause on a second thread.
        t_q1 = runner.start_workflow(cust.id, visit.id)
        t_q2 = runner.submit_customer_question(
            t_q1.thread_id,
            "How much does a refrigerator compressor replacement cost?",
        )

        passed = (
            t2.visit_status == VisitStatus.CONFIRMED.value
            and t3.interaction_status == InteractionStatus.COMPLETED
            and t3.decision_reason == "Customer confirmed availability for the scheduled visit."
            and "detail_agent" in t3.agent_execution_history
            and "decision_agent" in t3.agent_execution_history
            and t_q2.interaction_status == InteractionStatus.AWAITING_HUMAN_REVIEW
            and t_q2.requires_human is True
        )
        return passed, {
            "passed": passed,
            "confirm_flow_status": t3.interaction_status.value,
            "confirm_flow_agents": t3.agent_execution_history,
            "extracted_details": t3.extracted_details,
            "unsupported_rag_status": t_q2.interaction_status.value,
            "unsupported_rag_requires_human": t_q2.requires_human,
            "unsupported_rag_category": t_q2.escalation_category,
        }
    except Exception as exc:
        return False, {"passed": False, "error": _describe_groq_error(exc)}
    finally:
        session.close()
        outer_tx.rollback()
        connection.close()
        if created_cust_id is not None:
            get_call_transcripts_collection().delete_many({"customer_id": created_cust_id})
            get_extracted_details_collection().delete_many({"customer_id": created_cust_id})
            get_agent_decision_logs_collection().delete_many({"customer_id": created_cust_id})


def verify_dynamic_intent_classifier() -> tuple[bool, dict[str, Any]]:
    """Verify live Groq structured intent, negation, Hindi DNC, safety, and slot classification."""
    classifier = GroqIntentClassifier()
    cases = (
        (
            "positive_home",
            "I will be home tomorrow.",
            CallStage.AWAITING_MENU_CHOICE,
            VisitStatus.PENDING_CONFIRMATION,
            "en",
            {CustomerIntent.CONFIRMATION},
        ),
        (
            "negated_home",
            "I will not be home tomorrow.",
            CallStage.AWAITING_MENU_CHOICE,
            VisitStatus.PENDING_CONFIRMATION,
            "en",
            {CustomerIntent.RESCHEDULING, CustomerIntent.CHANGE_OF_MIND},
        ),
        (
            "hindi_dnc",
            "मुझे दोबारा कॉल न करें।",
            CallStage.AWAITING_MENU_CHOICE,
            VisitStatus.PENDING_CONFIRMATION,
            "hi",
            {CustomerIntent.DO_NOT_CALL},
        ),
        (
            "safety_smoke",
            "There is smoke coming from my washing machine.",
            CallStage.AWAITING_MENU_CHOICE,
            VisitStatus.PENDING_CONFIRMATION,
            "en",
            {CustomerIntent.SAFETY_CONCERN},
        ),
        (
            "slot_request",
            "Do you have any slot after 3 PM?",
            CallStage.AWAITING_MENU_CHOICE,
            VisitStatus.PENDING_CONFIRMATION,
            "en",
            {CustomerIntent.RESCHEDULING},
        ),
    )

    results: dict[str, Any] = {}
    all_ok = True
    for label, msg, stage, status, lang, expected_intents in cases:
        try:
            out = classifier.classify(
                msg,
                current_stage=stage,
                current_visit_status=status,
                preferred_language=lang,
            )
            passed = out.intent in expected_intents
            if label == "safety_smoke":
                passed = passed and out.safety.is_safety_hazard and out.requires_urgent_human
            if label == "slot_request":
                passed = passed and (
                    out.slot_preference is not None
                    and out.slot_preference.after_time_24h == "15:00"
                )
            if not passed:
                all_ok = False
            results[label] = {
                "passed": passed,
                "intent": out.intent.value,
                "polarity": out.polarity.value,
                "has_negation": out.has_negation,
                "confidence": out.confidence,
                "language": out.language,
                "requires_urgent_human": out.requires_urgent_human,
                "slot_preference": (
                    out.slot_preference.model_dump(mode="json")
                    if out.slot_preference is not None
                    else None
                ),
                "reason": out.reason,
            }
        except Exception as exc:
            all_ok = False
            results[label] = {"passed": False, "error": _describe_groq_error(exc)}

    return all_ok, results


def main() -> int:
    """Execute all live Groq verification checks and print a structured report."""
    try:
        print("=== 1. LIVE GROQ CONNECTION CHECK ===")
        conn_ok, conn_data = verify_connection()
        print(json.dumps({"ok": conn_ok, **conn_data}, indent=2, ensure_ascii=False))

        print("\n=== 2. LIVE DYNAMIC INTENT & SAFETY CLASSIFIER CHECK ===")
        intent_ok, intent_data = verify_dynamic_intent_classifier()
        print(json.dumps({"ok": intent_ok, **intent_data}, indent=2, ensure_ascii=False))

        print("\n=== 3. LIVE DETAIL AGENT STRUCTURED OUTPUT CHECK ===")
        detail_ok, detail_data = verify_detail_agent_structured_output()
        print(json.dumps({"ok": detail_ok, **detail_data}, indent=2, ensure_ascii=False))

        print("\n=== 4. LIVE RAG WITH GROQ CHECK ===")
        rag_ok, rag_data = verify_rag_with_groq()
        print(json.dumps({"ok": rag_ok, **rag_data}, indent=2, ensure_ascii=False))

        print("\n=== 5. LIVE END-TO-END LANGGRAPH INTEGRATION CHECK ===")
        e2e_ok, e2e_data = verify_end_to_end_langgraph()
        print(json.dumps({"ok": e2e_ok, **e2e_data}, indent=2, ensure_ascii=False))

        overall = conn_ok and intent_ok and detail_ok and rag_ok and e2e_ok
        print(f"\nOVERALL LIVE VERIFICATION: {'PASSED' if overall else 'FAILED'}")
        return 0 if overall else 1
    finally:
        close_all_connections()


if __name__ == "__main__":
    raise SystemExit(main())

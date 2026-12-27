"""Standalone live LangSmith trace ingestion verification for Shramii Voice AI.

Kept strictly outside `tests/` so normal `pytest` never requires a LangSmith
API key or uploads noisy test runs.

Supports AWS US (`https://aws.api.smith.langchain.com`), US, and EU endpoints
configured via `LANGSMITH_ENDPOINT` in `.env`, and properly distinguishes
Tracing-Only keys (`lsv2_tr_*`, which accept trace ingestion but return 403 on
read-back API endpoints) from full-access keys (`lsv2_pt_*` / `lsv2_sk_*`).

Usage:
    python -m evaluation.verify_langsmith_live
"""

from __future__ import annotations

import gzip
import json
import logging
import time as time_module
import uuid
from dataclasses import dataclass, field
from datetime import date, time
from typing import Any

import langsmith
import requests
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import Client, traceable
from langsmith.utils import LangSmithError
from sqlalchemy.orm import Session

from agents.llm_config import (
    DEFAULT_LANGSMITH_PROJECT,
    configure_langsmith_tracing,
    get_groq_settings,
    get_langsmith_settings,
)
from database.connection import close_all_connections, get_engine
from database.enums import VisitStatus
from database.models import Customer, Technician, Visit
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
)
from graph.checkpointer import create_in_memory_checkpointer
from graph.runner import WorkflowRunner
from graph.state import InteractionStatus
from services.scheduler import create_technician_slot, reserve_slot


class IntentionalLangSmithVerificationError(RuntimeError):
    """Test-only exception raised deliberately to verify LangSmith error tracing."""


@traceable(name="shramii_controlled_failure_step", run_type="chain")
def _controlled_failure_step(scenario: str) -> None:
    """Deliberately raise a labeled test exception for observability verification."""
    raise IntentionalLangSmithVerificationError(
        f"Intentional LangSmith verification test failure ({scenario}): "
        "controlled synthetic error to verify errored trace ingestion."
    )


@dataclass
class _IngestionHTTPMonitor:
    """Observes real HTTP responses returned by LangSmith without exposing secrets."""

    forbidden_values: list[str]
    events: list[dict[str, Any]] = field(default_factory=list)
    privacy_leaks: list[str] = field(default_factory=list)

    def on_response(self, response: requests.Response, *args: Any, **kwargs: Any) -> None:
        """Requests response hook recording HTTP status and auditing outgoing payloads."""
        req = response.request
        method = str(getattr(req, "method", "") or "").upper()
        url = str(response.url)
        body_snippet = (response.text or "").strip()[:160]

        # Audit outgoing request body in memory without logging headers or secrets.
        raw_body = getattr(req, "body", None)
        if raw_body:
            decoded_body = self._decode_body_safely(
                raw_body,
                content_encoding=str(req.headers.get("Content-Encoding", "")),
            )
            for idx, secret_or_pii in enumerate(self.forbidden_values):
                if secret_or_pii and secret_or_pii in decoded_body:
                    self.privacy_leaks.append(
                        f"forbidden_item_{idx}_detected_in_{method}_{url}"
                    )

        self.events.append(
            {
                "method": method,
                "url": url,
                "status_code": response.status_code,
                "accepted": 200 <= response.status_code < 300,
                "response_snippet": body_snippet,
            }
        )

    @staticmethod
    def _decode_body_safely(raw_body: Any, *, content_encoding: str) -> str:
        """Decode plain or gzip-compressed request payloads for in-memory privacy checks."""
        if isinstance(raw_body, str):
            return raw_body
        if isinstance(raw_body, (bytes, bytearray)):
            data = bytes(raw_body)
            if "gzip" in content_encoding.lower() or data[:2] == b"\x1f\x8b":
                try:
                    data = gzip.decompress(data)
                except OSError:
                    pass
            return data.decode("utf-8", errors="ignore")
        return ""

    def reset_events(self) -> list[dict[str, Any]]:
        """Return and clear accumulated HTTP events for per-phase accounting."""
        captured = list(self.events)
        self.events.clear()
        return captured


class _LangSmithLogCapture(logging.Handler):
    """Captures warning/error records emitted by the `langsmith` logger."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())

    def pop_messages(self) -> list[str]:
        items = list(self.messages)
        self.messages.clear()
        return items


def _summarize_ingestion_phase(
    events: list[dict[str, Any]],
    log_errors: list[str],
    *,
    expected_endpoint: str,
) -> dict[str, Any]:
    """Evaluate whether LangSmith actually accepted trace ingestion over HTTP."""
    ingest_posts = [
        ev
        for ev in events
        if ev["method"] == "POST"
        and ev["url"].startswith(expected_endpoint)
        and ("/runs" in ev["url"])
    ]
    http_errors = [ev for ev in events if not ev["accepted"]]
    ingest_accepted = (
        len(ingest_posts) >= 1
        and all(ev["accepted"] for ev in ingest_posts)
        and len(http_errors) == 0
        and not any("Failed to" in msg for msg in log_errors)
    )
    return {
        "ingestion_accepted": ingest_accepted,
        "ingest_post_count": len(ingest_posts),
        "http_events": ingest_posts,
        "http_errors": http_errors,
        "sdk_warning_or_error_logs": log_errors,
    }


def _run_successful_synthetic_workflow(
    client: Client,
    *,
    project_name: str,
    groq_model: str,
) -> tuple[str, dict[str, Any], list[str]]:
    """Run an isolated synthetic Shramii workflow with real Groq under LangSmith."""
    engine = get_engine()
    connection = engine.connect()
    outer_tx = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    created_cust_id: int | None = None
    synthetic_phones: list[str] = []

    try:
        phone_cust = f"+9191{str(uuid.uuid4().int % 10**8).zfill(8)}"
        phone_tech = f"+9191{str(uuid.uuid4().int % 10**8).zfill(8)}"
        synthetic_phones = [phone_cust, phone_tech]

        cust = Customer(
            full_name="Synthetic Trace Customer",
            phone=phone_cust,
            preferred_language="en",
            do_not_call=False,
        )
        tech = Technician(
            full_name="Synthetic Trace Technician",
            phone=phone_tech,
            specialization="Refrigerators and Washing Machines",
            is_active=True,
        )
        session.add_all([cust, tech])
        session.commit()
        created_cust_id = cust.id

        slot = create_technician_slot(
            tech.id, date(2028, 12, 27), time(10, 0), time(11, 30), session=session
        )
        visit = Visit(
            customer_id=cust.id,
            slot_id=None,
            appliance_type="Front-Load Washing Machine",
            problem_description="Synthetic demo booking",
            service_address="100 Synthetic Demo Lane, Demo City",
            address_landmark="Near Demo Plaza",
            status=VisitStatus.PENDING_CONFIRMATION,
        )
        session.add(visit)
        session.commit()
        reserve_slot(visit.id, slot.id, session=session)

        runner = WorkflowRunner(
            session_getter=lambda: session,
            checkpointer=create_in_memory_checkpointer(),
        )
        detail_msg = (
            "My washing machine is not draining water. "
            "My landmark is near Demo Mall. Evening is preferred."
        )

        with langsmith.tracing_context(
            enabled=True,
            project_name=project_name,
            client=client,
        ):
            with langsmith.trace(
                name="shramii_voice_ai_verification_success",
                run_type="chain",
                project_name=project_name,
                inputs={
                    "verification_type": "successful_synthetic_workflow",
                    "synthetic": True,
                    "appliance_type": "Front-Load Washing Machine",
                    "customer_message": detail_msg,
                },
                tags=["shramii-voice-ai", "langsmith-verification", "synthetic-success"],
                metadata={
                    "synthetic": True,
                    "groq_model": groq_model,
                    "scenario": "confirm_and_extract_details",
                },
                client=client,
            ) as root_run:
                trace_id = str(root_run.id)
                t1 = runner.start_workflow(cust.id, visit.id, trace_id=trace_id)
                t2 = runner.submit_menu_response(t1.thread_id, "1")
                t3 = runner.submit_detail_response(t1.thread_id, detail_msg)

                outputs = {
                    "interaction_status": t3.interaction_status.value,
                    "visit_status": t3.visit_status,
                    "agent_execution_history": t3.agent_execution_history,
                    "extracted_details": t3.extracted_details,
                    "decision_reason": t3.decision_reason,
                    "groq_model": groq_model,
                }
                root_run.end(outputs=outputs)

        local_ok = (
            t2.visit_status == VisitStatus.CONFIRMED.value
            and t3.interaction_status == InteractionStatus.COMPLETED
            and "detail_agent" in t3.agent_execution_history
            and "decision_agent" in t3.agent_execution_history
        )
        return trace_id, {"local_workflow_ok": local_ok, **outputs}, synthetic_phones
    finally:
        session.close()
        outer_tx.rollback()
        connection.close()
        if created_cust_id is not None:
            get_call_transcripts_collection().delete_many({"customer_id": created_cust_id})
            get_extracted_details_collection().delete_many({"customer_id": created_cust_id})
            get_agent_decision_logs_collection().delete_many({"customer_id": created_cust_id})


def _run_controlled_failure_trace(
    client: Client,
    *,
    project_name: str,
) -> tuple[str, str]:
    """Emit a clearly labeled, test-only errored trace without touching any DB."""
    run_id = ""
    captured_error = ""
    with langsmith.tracing_context(
        enabled=True,
        project_name=project_name,
        client=client,
    ):
        try:
            with langsmith.trace(
                name="shramii_voice_ai_verification_controlled_failure",
                run_type="chain",
                project_name=project_name,
                inputs={
                    "verification_type": "controlled_failure",
                    "synthetic": True,
                    "intentional_test": True,
                    "scenario": "deliberate_exception_observability_check",
                },
                tags=["shramii-voice-ai", "langsmith-verification", "controlled-failure"],
                metadata={
                    "synthetic": True,
                    "intentional_failure": True,
                    "affects_production_or_db": False,
                },
                client=client,
            ) as fail_run:
                run_id = str(fail_run.id)
                _controlled_failure_step("deliberate_observability_check")
        except IntentionalLangSmithVerificationError as exc:
            captured_error = str(exc)

    return run_id, captured_error


def _attempt_optional_read_back(
    client: Client,
    *,
    key_type: str,
    project_name: str,
    success_run_id: str,
    failed_run_id: str,
) -> dict[str, Any]:
    """Handle read-back verification according to key permissions.

    Tracing-only keys (`lsv2_tr_*`) are intentionally write-only for trace
    ingestion and return 403 on read endpoints (`GET /sessions`, `GET /runs`).
    """
    if key_type == "tracing_only":
        return {
            "read_back_supported_by_key": False,
            "read_back_verified": False,
            "dashboard_visibility_verified_via_api": False,
            "note": (
                "Configured key is a Tracing-Only key (lsv2_tr_*). Read endpoints "
                "(GET /sessions, GET /runs, list_projects) are intentionally forbidden "
                "(HTTP 403) for this key type; trace ingestion was verified directly "
                "from HTTP 2xx responses on POST /runs/multipart. Inspect project "
                f"'{project_name}' at https://aws.smith.langchain.com to verify "
                "dashboard UI visibility."
            ),
        }

    # Full-access keys (lsv2_pt_* / lsv2_sk_*) can verify read-back via SDK.
    try:
        for _ in range(10):
            try:
                s_run = client.read_run(success_run_id)
                f_run = client.read_run(failed_run_id)
                if s_run.status == "success" and f_run.status == "error":
                    return {
                        "read_back_supported_by_key": True,
                        "read_back_verified": True,
                        "dashboard_visibility_verified_via_api": True,
                        "success_url": client.get_run_url(
                            run=s_run, project_name=project_name
                        ),
                        "failed_url": client.get_run_url(
                            run=f_run, project_name=project_name
                        ),
                    }
            except LangSmithError:
                pass
            time_module.sleep(2.0)
        return {
            "read_back_supported_by_key": True,
            "read_back_verified": False,
            "dashboard_visibility_verified_via_api": False,
            "note": "Runs did not reach terminal status during read-back polling window.",
        }
    except LangSmithError as exc:
        return {
            "read_back_supported_by_key": False,
            "read_back_verified": False,
            "dashboard_visibility_verified_via_api": False,
            "note": f"Read-back API unavailable: {exc}",
        }


def main() -> int:
    """Execute live LangSmith trace ingestion verification and print report."""
    ls_logger = logging.getLogger("langsmith")
    log_capture = _LangSmithLogCapture()
    ls_logger.addHandler(log_capture)

    try:
        ls_settings = get_langsmith_settings()
        groq_settings = get_groq_settings()
        project_name = ls_settings.resolve_project()
        endpoint = ls_settings.resolve_endpoint()
        key_type = ls_settings.key_type()
        groq_model = groq_settings.resolve_model()

        print("=== 1. LANGSMITH CONFIGURATION & KEY TYPE AUDIT ===")
        tracing_activated = configure_langsmith_tracing(ls_settings, force=True)
        config_ok = (
            ls_settings.has_api_key()
            and ls_settings.langsmith_tracing is True
            and project_name == DEFAULT_LANGSMITH_PROJECT
            and tracing_activated
            and bool(
                groq_settings.groq_api_key
                and groq_settings.groq_api_key.get_secret_value().strip()
            )
        )
        print(
            json.dumps(
                {
                    "ok": config_ok,
                    "langsmith_api_key_set": ls_settings.has_api_key(),
                    "langsmith_key_type": key_type,
                    "langsmith_tracing": ls_settings.langsmith_tracing,
                    "langsmith_project": project_name,
                    "langsmith_endpoint": endpoint,
                    "tracing_activated": tracing_activated,
                    "groq_model": groq_model,
                },
                indent=2,
            )
        )
        if not config_ok:
            print("OVERALL LANGSMITH INGESTION VERIFICATION: FAILED")
            return 1

        ls_api_key = ls_settings.resolve_api_key()
        groq_api_key = groq_settings.resolve_api_key()

        # Construct Client using exported LANGSMITH_ENDPOINT / LANGSMITH_API_KEY
        client = Client(api_url=endpoint, api_key=ls_api_key)
        monitor = _IngestionHTTPMonitor(forbidden_values=[ls_api_key, groq_api_key])
        client.session.hooks["response"].append(monitor.on_response)

        # Flush any startup/info calls before Phase 2 accounting.
        monitor.reset_events()
        log_capture.pop_messages()

        print("\n=== 2. SUCCESSFUL SYNTHETIC WORKFLOW TRACE INGESTION ===")
        success_run_id, success_summary, synthetic_phones = _run_successful_synthetic_workflow(
            client,
            project_name=project_name,
            groq_model=groq_model,
        )
        monitor.forbidden_values.extend(synthetic_phones)
        wait_for_all_tracers()
        client.flush()
        success_ingest = _summarize_ingestion_phase(
            monitor.reset_events(),
            log_capture.pop_messages(),
            expected_endpoint=endpoint,
        )
        print(
            json.dumps(
                {
                    "local_trace_id": success_run_id,
                    "client_api_url": client.api_url,
                    **success_summary,
                    "ingestion": success_ingest,
                },
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\n=== 3. CONTROLLED FAILURE TRACE INGESTION ===")
        failed_run_id, captured_error = _run_controlled_failure_trace(
            client,
            project_name=project_name,
        )
        wait_for_all_tracers()
        client.flush()
        failed_ingest = _summarize_ingestion_phase(
            monitor.reset_events(),
            log_capture.pop_messages(),
            expected_endpoint=endpoint,
        )
        print(
            json.dumps(
                {
                    "local_trace_id": failed_run_id,
                    "exception_type": "IntentionalLangSmithVerificationError",
                    "captured_message": captured_error,
                    "ingestion": failed_ingest,
                },
                indent=2,
            )
        )

        print("\n=== 4. READ-BACK API PERMISSION STATUS ===")
        read_back = _attempt_optional_read_back(
            client,
            key_type=key_type,
            project_name=project_name,
            success_run_id=success_run_id,
            failed_run_id=failed_run_id,
        )
        print(json.dumps(read_back, indent=2))

        print("\n=== 5. PRIVACY AUDIT ===")
        privacy_ok = len(monitor.privacy_leaks) == 0
        print(
            json.dumps(
                {
                    "privacy_passed": privacy_ok,
                    "leaks_found": len(monitor.privacy_leaks),
                },
                indent=2,
            )
        )

        overall = (
            bool(success_summary.get("local_workflow_ok"))
            and success_ingest["ingestion_accepted"]
            and failed_ingest["ingestion_accepted"]
            and privacy_ok
        )
        print(
            f"\nOVERALL LANGSMITH INGESTION VERIFICATION: {'PASSED' if overall else 'FAILED'}"
        )
        return 0 if overall else 1
    finally:
        ls_logger.removeHandler(log_capture)
        close_all_connections()


if __name__ == "__main__":
    raise SystemExit(main())

"""Public multi-turn LangGraph workflow runner interface for Shramii Voice AI.

Designed to be called cleanly from future Streamlit UI components, tests, or
CLI demonstrations while preserving persistent thread checkpoints and optional
LangSmith observability.

Usage:
    python -m graph.runner --export-mermaid
"""

from __future__ import annotations

import argparse
import uuid
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from sqlalchemy.orm import Session

from agents.schemas.detail import DetailInputSource
from database.enums import CommunicationChannel, UrgencyLevel
from graph.state import (
    HumanResolutionInput,
    HumanReviewStatus,
    InteractionStatus,
    WorkflowEventType,
    WorkflowRunResult,
)
from graph.workflow import DEFAULT_MERMAID_PATH, build_workflow_graph, export_workflow_mermaid
from rag.qa_service import RAGService
from services.call_service import CallService
from services.decision_service import DecisionService
from services.detail_service import DetailService


def _extract_interrupt_payload(raw_result: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the first LangGraph `interrupt()` payload from an invoke result, if paused."""
    interrupts = raw_result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return value
    return {"payload": value}


class WorkflowRunner:
    """High-level multi-turn runner wrapping the compiled Shramii LangGraph workflow."""

    def __init__(
        self,
        *,
        call_service: CallService | None = None,
        detail_service: DetailService | None = None,
        rag_service: RAGService | None = None,
        decision_service: DecisionService | None = None,
        session_getter: Callable[[], Session | None] | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        use_postgres_checkpointer: bool = True,
    ) -> None:
        self.graph = build_workflow_graph(
            call_service=call_service,
            detail_service=detail_service,
            rag_service=rag_service,
            decision_service=decision_service,
            session_getter=session_getter,
            checkpointer=checkpointer,
            use_postgres_checkpointer=use_postgres_checkpointer,
        )

    def _run_config(
        self,
        *,
        thread_id: str,
        workflow_id: str | None = None,
        customer_id: int | None = None,
        visit_id: int | None = None,
    ) -> dict[str, Any]:
        """Build LangGraph RunnableConfig with safe LangSmith metadata (no secrets)."""
        metadata: dict[str, Any] = {"thread_id": thread_id}
        if workflow_id is not None:
            metadata["workflow_id"] = workflow_id
        if customer_id is not None:
            metadata["customer_id"] = customer_id
        if visit_id is not None:
            metadata["visit_id"] = visit_id
        return {
            "configurable": {"thread_id": thread_id},
            "metadata": metadata,
            "tags": ["shramii-voice-ai", "langgraph-workflow"],
        }

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        """Return the latest checkpointed state values for `thread_id`."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return dict(snapshot.values) if snapshot and snapshot.values else {}

    def start_workflow(
        self,
        customer_id: int,
        visit_id: int | None = None,
        *,
        thread_id: str | None = None,
        service_date: date | None = None,
        channel: CommunicationChannel = CommunicationChannel.STREAMLIT_SIMULATOR,
        trace_id: str | None = None,
    ) -> WorkflowRunResult:
        """Start a new simulated call workflow thread for a customer and visit."""
        resolved_thread_id = thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        workflow_id = f"wf-{uuid.uuid4().hex[:12]}"

        initial_input: dict[str, Any] = {
            "workflow_id": workflow_id,
            "thread_id": resolved_thread_id,
            "customer_id": customer_id,
            "visit_id": visit_id,
            "service_date": service_date.isoformat() if service_date is not None else None,
            "channel": channel.value,
            "event_type": WorkflowEventType.START_CALL.value,
            "customer_message": None,
            "pressed_key": None,
            "accepted_target_slot_id": None,
            "input_source": DetailInputSource.TYPED_TEXT.value,
            "requires_human": False,
            "urgency_level": UrgencyLevel.LOW.value,
            "human_review_status": HumanReviewStatus.NOT_REQUIRED.value,
            "current_stage": "init",
            "next_action": "start_call",
            "interaction_status": InteractionStatus.IN_PROGRESS.value,
            "missing_fields": [],
            "clarification_required": False,
            "retrieved_sources": [],
            "alternative_slots": [],
            "trace_id": trace_id,
        }

        config = self._run_config(
            thread_id=resolved_thread_id,
            workflow_id=workflow_id,
            customer_id=customer_id,
            visit_id=visit_id,
        )
        raw_out = self.graph.invoke(initial_input, config=config)
        return self._to_run_result(resolved_thread_id, raw_out)

    def submit_menu_response(
        self,
        thread_id: str,
        pressed_key: str,
    ) -> WorkflowRunResult:
        """Submit a numeric keypad menu choice (`1`, `2`, `3`, `7`, etc.) on an existing thread."""
        return self._continue_thread(
            thread_id=thread_id,
            payload={
                "event_type": WorkflowEventType.MENU_RESPONSE.value,
                "pressed_key": pressed_key.strip(),
                "customer_message": pressed_key.strip(),
                "accepted_target_slot_id": None,
            },
        )

    def submit_customer_message(
        self,
        thread_id: str,
        message: str,
        *,
        input_source: DetailInputSource = DetailInputSource.TYPED_TEXT,
    ) -> WorkflowRunResult:
        """Submit a natural-language customer message on an existing thread."""
        return self._continue_thread(
            thread_id=thread_id,
            payload={
                "event_type": WorkflowEventType.CUSTOMER_MESSAGE.value,
                "customer_message": message.strip(),
                "pressed_key": None,
                "input_source": input_source.value,
                "accepted_target_slot_id": None,
            },
        )

    def submit_detail_response(
        self,
        thread_id: str,
        message: str,
        *,
        input_source: DetailInputSource = DetailInputSource.TYPED_TEXT,
    ) -> WorkflowRunResult:
        """Submit a customer response specifically to the Detail Agent on an existing thread."""
        return self._continue_thread(
            thread_id=thread_id,
            payload={
                "event_type": WorkflowEventType.DETAIL_RESPONSE.value,
                "customer_message": message.strip(),
                "pressed_key": None,
                "input_source": input_source.value,
                "accepted_target_slot_id": None,
            },
        )

    def submit_customer_question(
        self,
        thread_id: str,
        question: str,
    ) -> WorkflowRunResult:
        """Submit a direct FAQ/pricing question routed through RAG on an existing thread."""
        return self._continue_thread(
            thread_id=thread_id,
            payload={
                "event_type": WorkflowEventType.CUSTOMER_QUESTION.value,
                "customer_message": question.strip(),
                "pressed_key": None,
                "accepted_target_slot_id": None,
            },
        )

    def accept_reschedule_slot(
        self,
        thread_id: str,
        target_slot_id: int,
    ) -> WorkflowRunResult:
        """Submit the customer's chosen target slot ID for transactional rescheduling."""
        return self._continue_thread(
            thread_id=thread_id,
            payload={
                "event_type": WorkflowEventType.RESCHEDULE_ACCEPTANCE.value,
                "accepted_target_slot_id": target_slot_id,
                "customer_message": f"Requested reschedule to slot #{target_slot_id}",
                "pressed_key": None,
            },
        )

    def simulate_no_answer(
        self,
        thread_id: str,
        *,
        note: str = "Call rang without customer answer.",
    ) -> WorkflowRunResult:
        """Simulate a no-answer outcome on an existing workflow thread."""
        return self._continue_thread(
            thread_id=thread_id,
            payload={
                "event_type": WorkflowEventType.NO_ANSWER.value,
                "customer_message": note,
                "pressed_key": None,
                "accepted_target_slot_id": None,
            },
        )

    def resume_human_review(
        self,
        thread_id: str,
        resolution: HumanResolutionInput | dict[str, Any],
    ) -> WorkflowRunResult:
        """Resume a thread paused at `human_handoff` using `Command(resume=...)`."""
        validated = (
            resolution
            if isinstance(resolution, HumanResolutionInput)
            else HumanResolutionInput.model_validate(resolution)
        )
        prior = self.get_thread_state(thread_id)
        config = self._run_config(
            thread_id=thread_id,
            workflow_id=prior.get("workflow_id"),
            customer_id=prior.get("customer_id"),
            visit_id=prior.get("visit_id"),
        )
        raw_out = self.graph.invoke(
            Command(resume=validated.model_dump(mode="json")),
            config=config,
        )
        return self._to_run_result(thread_id, raw_out)

    # -----------------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------------

    def _continue_thread(
        self,
        *,
        thread_id: str,
        payload: dict[str, Any],
    ) -> WorkflowRunResult:
        prior = self.get_thread_state(thread_id)
        config = self._run_config(
            thread_id=thread_id,
            workflow_id=prior.get("workflow_id"),
            customer_id=prior.get("customer_id"),
            visit_id=prior.get("visit_id"),
        )
        raw_out = self.graph.invoke(payload, config=config)
        return self._to_run_result(thread_id, raw_out)

    def _to_run_result(
        self,
        thread_id: str,
        raw_out: dict[str, Any],
    ) -> WorkflowRunResult:
        interrupt_payload = _extract_interrupt_payload(raw_out)
        # Merge latest checkpoint values so paused threads still expose complete state.
        state = self.get_thread_state(thread_id)
        merged = {**state, **{k: v for k, v in raw_out.items() if k != "__interrupt__"}}

        if interrupt_payload is not None:
            interaction_status = InteractionStatus.AWAITING_HUMAN_REVIEW
            review_status = HumanReviewStatus.PENDING
            current_stage = "human_handoff"
        else:
            interaction_status = InteractionStatus(
                merged.get("interaction_status", InteractionStatus.COMPLETED.value)
            )
            review_status = HumanReviewStatus(
                merged.get("human_review_status", HumanReviewStatus.NOT_REQUIRED.value)
            )
            current_stage = str(merged.get("current_stage", "unknown"))

        return WorkflowRunResult(
            workflow_id=str(merged.get("workflow_id", "")),
            thread_id=thread_id,
            customer_id=int(merged.get("customer_id", 0)),
            visit_id=merged.get("visit_id"),
            interaction_status=interaction_status,
            current_stage=current_stage,
            next_action=str(merged.get("next_action", "")),
            final_response=str(merged.get("final_response", "")),
            visit_status=merged.get("visit_status"),
            assigned_slot_id=merged.get("assigned_slot_id"),
            assigned_technician_id=merged.get("assigned_technician_id"),
            replacement_visit_id=merged.get("replacement_visit_id"),
            replacement_customer_id=merged.get("replacement_customer_id"),
            requires_human=bool(merged.get("requires_human", False)),
            urgency_level=str(merged.get("urgency_level", UrgencyLevel.LOW.value)),
            escalation_category=merged.get("escalation_category"),
            handoff_reason=merged.get("handoff_reason"),
            human_review_status=review_status,
            human_escalation_log_id=merged.get("human_escalation_log_id"),
            interrupt_payload=interrupt_payload,
            alternative_slots=list(merged.get("alternative_slots") or []),
            retrieved_sources=list(merged.get("retrieved_sources") or []),
            extracted_details=merged.get("extracted_details"),
            missing_fields=list(merged.get("missing_fields") or []),
            clarification_required=bool(merged.get("clarification_required", False)),
            decision_reason=merged.get("decision_reason"),
            agent_execution_history=list(merged.get("agent_execution_history") or []),
            event_history=list(merged.get("event_history") or []),
            trace_id=merged.get("trace_id"),
            error_details=merged.get("error_details"),
        )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI utility for exporting the compiled Mermaid diagram."""
    parser = argparse.ArgumentParser(prog="python -m graph.runner")
    parser.add_argument(
        "--export-mermaid",
        action="store_true",
        help="Export the actual compiled StateGraph Mermaid diagram to docs/agent_workflow.mmd.",
    )
    args = parser.parse_args(argv)

    if args.export_mermaid:
        export_workflow_mermaid(DEFAULT_MERMAID_PATH)
        print(f"Exported compiled LangGraph Mermaid diagram to {DEFAULT_MERMAID_PATH}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""LangGraph node implementations wrapping existing Shramii services."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from typing import Any

from langgraph.types import interrupt
from langsmith import traceable
from sqlalchemy.orm import Session

from agents.calling_agent import CallingAgent
from agents.config import get_app_config
from agents.schemas.calling import (
    CallingAgentInput,
    CallingAgentResult,
    CallNextAction,
    CallOutcome,
    CallSession,
    CallStage,
    CustomerIntentClassification,
)
from agents.schemas.decision import (
    DecisionInput,
    DecisionNextAction,
    DecisionResult,
    EscalationCategory,
    HumanEscalation,
)
from agents.schemas.detail import (
    DetailAgentResult,
    DetailConversationState,
    DetailInputSource,
    DetailNextAction,
)
from database.connection import now_ist
from database.enums import CallResponseType, CommunicationChannel, UrgencyLevel, VisitStatus
from graph.routing import (
    NODE_CALLING,
    NODE_DECISION,
    NODE_DETAIL,
    NODE_END,
    NODE_RAG,
)
from graph.state import (
    HumanResolutionInput,
    HumanReviewStatus,
    InteractionStatus,
    ShramiiWorkflowState,
    WorkflowEventType,
)
from rag.qa_service import RAGService
from rag.schemas import RAGAnswerResult, RAGQueryInput
from services.call_service import (
    CallService,
    CallServiceError,
    CustomerDoNotCallError,
    InvalidCallStateError,
)
from services.decision_service import DecisionService, DecisionServiceError
from services.detail_service import DetailService, DetailServiceError
from services.scheduler import SchedulingError, VisitNotFound

logger = logging.getLogger(__name__)

def _parse_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    return date.fromisoformat(raw)


def _probe_call_level_interruption(
    probe_agent: CallingAgent,
    state: ShramiiWorkflowState,
    message: str,
) -> tuple[bool, CustomerIntentClassification | None]:
    """Detect safety hazards, DNC, change of mind, or pricing questions during detail stage.

    Returns `(is_interruption, validated_classification)` so when routing to
    `calling_agent`, the validated classification is reused without making a
    duplicate LLM/classifier call for the same customer message.
    """
    call_session_dict = state.get("call_session") or {}
    recent_msgs = call_session_dict.get("messages") or []
    recent_context = [
        f"{m.get('speaker', 'unknown')}: {m.get('message_content', '')}"
        for m in recent_msgs[-6:]
        if isinstance(m, dict)
    ]
    probe_input = CallingAgentInput(
        customer_id=state["customer_id"],
        visit_id=state.get("visit_id") or 0,
        current_stage=CallStage.DETAIL_COLLECTION,
        current_visit_status=call_session_dict.get("visit_status", "confirmed"),
        language=call_session_dict.get("language", "en"),
        raw_input=message,
        appliance_type=call_session_dict.get("appliance_type"),
        conversation_context=recent_context,
    )
    probe_res = probe_agent.handle_input(probe_input)
    if probe_res.next_action == CallNextAction.ESCALATE_URGENT_SAFETY:
        return True, probe_res.intent_classification
    is_interrupt = bool(
        probe_res.should_mark_do_not_call
        or probe_res.requires_reconsideration
        or probe_res.requires_rag
        or probe_res.response_type
        in {
            CallResponseType.DO_NOT_CALL,
            CallResponseType.CUSTOMER_QUESTION,
            CallResponseType.CANCELLATION,
        }
    )
    return is_interrupt, (probe_res.intent_classification if is_interrupt else None)


class WorkflowNodeFactory:
    """Builds closure-bound LangGraph nodes reusing existing Shramii services."""

    def __init__(
        self,
        *,
        call_service: CallService | None = None,
        detail_service: DetailService | None = None,
        rag_service: RAGService | None = None,
        decision_service: DecisionService | None = None,
        session_getter: Callable[[], Session | None] | None = None,
    ) -> None:
        self.call_service = call_service or CallService()
        self.detail_service = detail_service or DetailService()
        self.rag_service = rag_service or RAGService()
        self.decision_service = decision_service or DecisionService()
        self._session_getter = session_getter

    def _active_session(self) -> Session | None:
        return self._session_getter() if self._session_getter is not None else None

    # -----------------------------------------------------------------------
    # A. Dispatcher Node
    # -----------------------------------------------------------------------

    @traceable(name="graph_dispatcher_node", run_type="chain")
    def dispatcher_node(self, state: ShramiiWorkflowState) -> dict[str, Any]:
        """Classify the incoming event and route to the proper specialized agent node."""
        event_raw = state.get("event_type", WorkflowEventType.START_CALL.value)
        try:
            event_type = WorkflowEventType(event_raw)
        except ValueError:
            return {
                "route_target": NODE_END,
                "interaction_status": InteractionStatus.FAILED.value,
                "error_details": f"Unsupported workflow event_type: '{event_raw}'.",
                "final_response": "Unable to process unsupported interaction event.",
                "agent_execution_history": ["dispatcher"],
                "event_history": [
                    {
                        "event_type": str(event_raw),
                        "timestamp": now_ist().isoformat(),
                        "routed_to": NODE_END,
                    }
                ],
            }

        current_stage = state.get("current_stage", "init")
        route_target = NODE_END
        precomputed_clf_json: dict[str, Any] | None = None

        if event_type == WorkflowEventType.START_CALL:
            # Guard against starting duplicate calls on an already-initialized thread.
            if state.get("call_session") is not None:
                route_target = NODE_END
            else:
                route_target = NODE_CALLING
        elif event_type in {WorkflowEventType.MENU_RESPONSE, WorkflowEventType.NO_ANSWER}:
            route_target = NODE_CALLING
        elif event_type == WorkflowEventType.CUSTOMER_QUESTION:
            route_target = NODE_RAG
        elif event_type == WorkflowEventType.DETAIL_RESPONSE:
            route_target = NODE_DETAIL
        elif event_type == WorkflowEventType.RESCHEDULE_ACCEPTANCE:
            route_target = NODE_DECISION
        elif event_type == WorkflowEventType.CUSTOMER_MESSAGE:
            message = (state.get("customer_message") or "").strip()
            if current_stage == CallStage.DETAIL_COLLECTION.value and message:
                is_interrupt, precomputed_clf = _probe_call_level_interruption(
                    self.call_service.agent, state, message
                )
                if is_interrupt:
                    route_target = NODE_CALLING
                    if precomputed_clf is not None:
                        precomputed_clf_json = precomputed_clf.model_dump(mode="json")
                else:
                    route_target = NODE_DETAIL
            else:
                route_target = NODE_CALLING

        audit_entry: dict[str, Any] = {
            "event_type": event_type.value,
            "pressed_key": state.get("pressed_key"),
            "customer_message": state.get("customer_message"),
            "accepted_target_slot_id": state.get("accepted_target_slot_id"),
            "routed_to": route_target,
            "timestamp": now_ist().isoformat(),
        }

        updates: dict[str, Any] = {
            "route_target": route_target,
            "precomputed_intent_classification": precomputed_clf_json,
            "error_details": None,
            "interaction_status": InteractionStatus.IN_PROGRESS.value,
            "agent_execution_history": ["dispatcher"],
            "event_history": [audit_entry],
        }
        # Clear single-turn agent outputs before processing the next turn.
        if event_type != WorkflowEventType.START_CALL:
            updates["call_result"] = None
            updates["detail_result"] = None
            updates["rag_result"] = None
            updates["decision_result"] = None
            updates["rag_supported"] = None
        return updates

    # -----------------------------------------------------------------------
    # B. Calling Agent Node
    # -----------------------------------------------------------------------

    @traceable(name="graph_calling_agent_node", run_type="chain")
    def calling_agent_node(self, state: ShramiiWorkflowState) -> dict[str, Any]:
        """Invoke existing `CallService` to start a call or handle customer responses."""
        event_type = WorkflowEventType(state["event_type"])
        db = self._active_session()

        try:
            if event_type == WorkflowEventType.START_CALL:
                channel = CommunicationChannel(
                    state.get("channel", CommunicationChannel.STREAMLIT_SIMULATOR.value)
                )
                outcome = self.call_service.start_call(
                    customer_id=state["customer_id"],
                    visit_id=state.get("visit_id"),
                    channel=channel,
                    langsmith_trace_id=state.get("trace_id"),
                    session=db,
                )
            else:
                raw_session = state.get("call_session")
                if raw_session is None:
                    raise InvalidCallStateError(
                        "Cannot process customer response before starting a call."
                    )
                call_session = CallSession.model_validate(raw_session)

                if event_type == WorkflowEventType.MENU_RESPONSE:
                    outcome = self.call_service.submit_keypad_response(
                        call_session,
                        str(state.get("pressed_key") or ""),
                        session=db,
                    )
                elif event_type == WorkflowEventType.NO_ANSWER:
                    outcome = self.call_service.simulate_no_answer(
                        call_session,
                        note=state.get("customer_message") or "Call rang without customer answer.",
                        session=db,
                    )
                else:
                    raw_precomputed = state.get("precomputed_intent_classification")
                    precomputed_clf = (
                        CustomerIntentClassification.model_validate(raw_precomputed)
                        if raw_precomputed is not None
                        else None
                    )
                    outcome = self.call_service.submit_customer_message(
                        call_session,
                        str(state.get("customer_message") or ""),
                        precomputed_classification=precomputed_clf,
                        session=db,
                    )
        except CustomerDoNotCallError as exc:
            return {
                "interaction_status": InteractionStatus.BLOCKED.value,
                "error_details": str(exc),
                "final_response": (
                    "Automated outreach is blocked because this customer has Do Not Call enabled."
                ),
                "next_action": DecisionNextAction.STOP_AUTOMATED_OUTREACH.value,
                "agent_execution_history": ["calling_agent"],
            }
        except (CallServiceError, VisitNotFound, SchedulingError) as exc:
            return {
                "interaction_status": InteractionStatus.FAILED.value,
                "error_details": str(exc),
                "final_response": f"Call could not be processed: {exc}",
                "next_action": "error",
                "agent_execution_history": ["calling_agent"],
            }

        service_date_str = state.get("service_date")
        if service_date_str is None and outcome.session.appointment_date is not None:
            service_date_str = outcome.session.appointment_date.isoformat()

        return {
            "call_session_id": outcome.session.session_id,
            "visit_id": outcome.session.visit_id,
            "service_date": service_date_str,
            "call_session": outcome.session.model_dump(mode="json"),
            "call_result": (
                outcome.agent_result.model_dump(mode="json")
                if outcome.agent_result is not None
                else None
            ),
            "call_stage": outcome.next_stage.value,
            "call_outcome": outcome.model_dump(mode="json"),
            "precomputed_intent_classification": None,
            "current_stage": outcome.next_stage.value,
            "next_action": outcome.next_action.value,
            "visit_status": outcome.visit_status.value,
            "assigned_slot_id": outcome.slot_id,
            "final_response": outcome.reply_message,
            "agent_execution_history": ["calling_agent"],
        }

    # -----------------------------------------------------------------------
    # C. Detail Agent Node
    # -----------------------------------------------------------------------

    @traceable(name="graph_detail_agent_node", run_type="chain")
    def detail_agent_node(self, state: ShramiiWorkflowState) -> dict[str, Any]:
        """Invoke existing `DetailService` for multi-turn structured detail collection."""
        db = self._active_session()

        try:
            raw_detail_state = state.get("detail_state")

            # Case 1: Entered from Calling Agent (Option 1 or Option 3) -> open detail session.
            if raw_detail_state is None and state.get("call_outcome") is not None and (
                state.get("event_type")
                in {WorkflowEventType.MENU_RESPONSE.value, WorkflowEventType.CUSTOMER_MESSAGE.value}
            ):
                call_outcome = CallOutcome.model_validate(state["call_outcome"])
                detail_out = self.detail_service.start_detail_collection_from_call(
                    call_outcome,
                    session=db,
                )
                return {
                    "detail_state": detail_out.state.model_dump(mode="json"),
                    "detail_result": None,
                    "extracted_details": detail_out.state.extracted.model_dump(mode="json"),
                    "missing_fields": detail_out.missing_fields,
                    "clarification_required": False,
                    "current_stage": CallStage.DETAIL_COLLECTION.value,
                    "next_action": detail_out.next_action.value,
                    "final_response": detail_out.customer_response,
                    "agent_execution_history": ["detail_agent"],
                }

            # Case 2: Process customer detail message (initialize detail state if invoked directly).
            if raw_detail_state is None:
                init_out = self.detail_service.start_detail_collection(
                    customer_id=state["customer_id"],
                    visit_id=int(state["visit_id"]),  # type: ignore[arg-type]
                    langsmith_trace_id=state.get("trace_id"),
                    session=db,
                )
                detail_state = init_out.state
            else:
                detail_state = DetailConversationState.model_validate(raw_detail_state)

            input_source = DetailInputSource(
                state.get("input_source", DetailInputSource.TYPED_TEXT.value)
            )
            message = (state.get("customer_message") or "").strip()
            outcome = self.detail_service.submit_detail_message(
                detail_state,
                message,
                input_source=input_source,
                session=db,
            )
        except (DetailServiceError, CallServiceError, VisitNotFound, ValueError) as exc:
            return {
                "interaction_status": InteractionStatus.FAILED.value,
                "error_details": str(exc),
                "final_response": f"Detail collection error: {exc}",
                "next_action": "error",
                "agent_execution_history": ["detail_agent"],
            }

        return {
            "detail_state": outcome.state.model_dump(mode="json"),
            "detail_result": (
                outcome.agent_result.model_dump(mode="json")
                if outcome.agent_result is not None
                else None
            ),
            "extracted_details": outcome.state.extracted.model_dump(mode="json"),
            "missing_fields": outcome.missing_fields,
            "clarification_required": outcome.requires_clarification,
            "requires_human": outcome.requires_human,
            "urgency_level": outcome.urgency_level.value,
            "current_stage": CallStage.DETAIL_COLLECTION.value,
            "next_action": outcome.next_action.value,
            "final_response": outcome.customer_response,
            "agent_execution_history": ["detail_agent"],
        }

    # -----------------------------------------------------------------------
    # D. RAG Node
    # -----------------------------------------------------------------------

    @traceable(name="graph_rag_agent_node", run_type="chain")
    def rag_agent_node(self, state: ShramiiWorkflowState) -> dict[str, Any]:
        """Answer customer questions via existing `RAGService` / `CallService` integration."""
        question = (state.get("customer_message") or "").strip()
        if not question and state.get("call_result"):
            question = str(state["call_result"].get("raw_input") or "").strip()

        # Reuse the workflow's structured safety classifier on direct CUSTOMER_QUESTION
        # turns (when calling_agent did not already classify this message), unless
        # RAGService already has an explicit safety_classifier override.
        direct_rag_turn = (
            state.get("event_type") == WorkflowEventType.CUSTOMER_QUESTION.value
            or state.get("call_result") is None
        )
        shared_safety_classifier = (
            self.call_service.agent.resolve_classifier()
            if (
                direct_rag_turn
                and getattr(self.rag_service, "_safety_classifier", None) is None
            )
            else None
        )

        # Inside the LangGraph workflow, unsupported RAG answers always route through
        # `decision_agent_node` -> `human_handoff_node`, which persists the single
        # authoritative, deduplicated, thread-linked escalation record. Pass
        # `log_handoff=False` here so `RAGService` never creates an unlinked duplicate.
        raw_call_session = state.get("call_session")
        if raw_call_session is not None:
            call_session = CallSession.model_validate(raw_call_session)
            rag_result, updated_call_out = self.call_service.answer_customer_question_via_rag(
                call_session,
                question,
                rag_service=self.rag_service,
                log_handoff=False,
                safety_classifier=shared_safety_classifier,
            )
            updated_session_json = updated_call_out.session.model_dump(mode="json")
        else:
            rag_payload = RAGQueryInput(
                customer_id=state["customer_id"],
                visit_id=state.get("visit_id"),
                customer_question=question,
                preferred_language="en",
                trace_id=state.get("trace_id"),
            )
            if shared_safety_classifier is not None:
                rag_result = self.rag_service.answer_question(
                    rag_payload,
                    log_handoff=False,
                    safety_classifier=shared_safety_classifier,
                )
            else:
                rag_result = self.rag_service.answer_question(
                    rag_payload,
                    log_handoff=False,
                )
            updated_session_json = None

        sources_json = [ref.model_dump(mode="json") for ref in rag_result.source_references]
        updates: dict[str, Any] = {
            "rag_result": rag_result.model_dump(mode="json"),
            "retrieved_sources": sources_json,
            "rag_supported": rag_result.is_supported,
            "requires_human": rag_result.requires_human,
            "urgency_level": rag_result.urgency_level.value,
            "handoff_reason": rag_result.handoff_reason,
            "final_response": rag_result.answer,
            "next_action": (
                CallNextAction.WAIT_FOR_CUSTOMER.value
                if rag_result.is_supported and not rag_result.requires_human
                else DecisionNextAction.ROUTE_TO_HUMAN_QUEUE.value
            ),
            "current_stage": (
                CallStage.AWAITING_MENU_CHOICE.value
                if rag_result.is_supported
                else "human_handoff_pending"
            ),
            "agent_execution_history": ["rag_agent"],
        }
        if updated_session_json is not None:
            updates["call_session"] = updated_session_json
        return updates

    # -----------------------------------------------------------------------
    # E. Decision Agent Node
    # -----------------------------------------------------------------------

    @traceable(name="graph_decision_agent_node", run_type="chain")
    def decision_agent_node(self, state: ShramiiWorkflowState) -> dict[str, Any]:
        """Run deterministic `DecisionService` to execute scheduling and escalation rules."""
        db = self._active_session()

        calling_res = (
            CallingAgentResult.model_validate(state["call_result"])
            if state.get("call_result") is not None
            else None
        )
        detail_res = (
            DetailAgentResult.model_validate(state["detail_result"])
            if state.get("detail_result") is not None
            else None
        )
        rag_res = (
            RAGAnswerResult.model_validate(state["rag_result"])
            if state.get("rag_result") is not None
            else None
        )

        call_outcome_dict = state.get("call_outcome") or {}
        call_session_dict = state.get("call_session") or {}
        detail_state_dict = state.get("detail_state") or {}

        context_lines: list[str] = []
        if state.get("customer_message"):
            context_lines.append(str(state["customer_message"]))

        outcome_hint: str | None = None
        if state.get("event_type") == WorkflowEventType.RESCHEDULE_ACCEPTANCE.value:
            outcome_hint = "reschedule_requested"
        elif (
            calling_res is None
            and detail_res is not None
            and detail_res.is_complete
            and call_session_dict.get("visit_status") == "reschedule_requested"
        ):
            outcome_hint = "reschedule_requested"

        raw_visit_status = state.get("visit_status") or call_session_dict.get("visit_status")
        parsed_visit_status: VisitStatus | None = None
        if raw_visit_status:
            try:
                parsed_visit_status = VisitStatus(str(raw_visit_status))
            except ValueError:
                parsed_visit_status = None

        decision_input = DecisionInput(
            customer_id=state["customer_id"],
            visit_id=int(state["visit_id"]),  # type: ignore[arg-type]
            customer_outcome=outcome_hint,
            calling_agent_result=calling_res,
            detail_agent_result=detail_res,
            rag_result=rag_res,
            service_date=_parse_iso_date(state.get("service_date")),
            current_visit_status=parsed_visit_status,
            current_slot_id=state.get("assigned_slot_id"),
            released_slot_id=call_outcome_dict.get("released_slot_id"),
            accepted_target_slot_id=state.get("accepted_target_slot_id"),
            requested_slot_preference=(
                calling_res.slot_preference if calling_res is not None else None
            ),
            invalid_attempts=int(call_session_dict.get("invalid_attempts", 0)),
            clarification_attempts=int(detail_state_dict.get("clarification_attempts", 0)),
            conversation_context=context_lines,
            trace_id=state.get("trace_id"),
        )

        try:
            decision_result: DecisionResult = self.decision_service.execute_decision(
                decision_input,
                session=db,
            )
        except (DecisionServiceError, CallServiceError, VisitNotFound, SchedulingError) as exc:
            return {
                "interaction_status": InteractionStatus.FAILED.value,
                "error_details": str(exc),
                "final_response": f"Decision execution failed: {exc}",
                "next_action": "error",
                "agent_execution_history": ["decision_agent"],
            }

        alt_slots_json = [s.model_dump(mode="json") for s in decision_result.alternative_slots]

        # Build clear customer-facing message when decision adds new operational context.
        final_response = state.get("final_response") or decision_result.decision_reason
        if decision_result.next_action == DecisionNextAction.COMPLETE_RESCHEDULE:
            final_response = decision_result.decision_reason
        elif decision_result.next_action == DecisionNextAction.PRESENT_ALTERNATIVE_SLOTS:
            max_slots = get_app_config().max_alternative_slots_to_present
            slot_labels = ", ".join(
                f"Slot #{s.slot_id} ({s.slot_date} {s.start_time.strftime('%H:%M')}-"
                f"{s.end_time.strftime('%H:%M')} IST with {s.technician_name})"
                for s in decision_result.alternative_slots[:max_slots]
            )
            final_response = (
                f"{decision_result.decision_reason} Available options: {slot_labels}."
            )
        elif decision_result.next_action == DecisionNextAction.ROUTE_TO_HUMAN_QUEUE:
            if not state.get("rag_result"):
                final_response = decision_result.decision_reason

        # Reflect updated PostgreSQL visit status cleanly in state.
        visit_status = state.get("visit_status")
        if decision_result.decision.value == "confirm_appointment":
            visit_status = "confirmed"
        elif decision_result.decision.value in {
            "cancel_and_reassign_slot",
            "cancel_slot_released_no_waitlist",
        }:
            visit_status = "cancelled"
        elif decision_result.decision.value == "reschedule_appointment":
            visit_status = "rescheduled"
        elif decision_result.decision.value in {
            "offer_reschedule_slots",
            "reconsider_confirmed_visit",
        }:
            visit_status = "reschedule_requested"
        elif decision_result.escalation_category == EscalationCategory.URGENT_SAFETY:
            visit_status = "escalated"
        elif (
            decision_result.decision.value == "hold_pending_no_answer"
            and decision_result.execution_metadata.get("preserved_visit_status")
        ):
            visit_status = str(decision_result.execution_metadata["preserved_visit_status"])

        return {
            "decision_result": decision_result.model_dump(mode="json"),
            "decision_reason": decision_result.decision_reason,
            "assigned_slot_id": decision_result.assigned_slot_id,
            "assigned_technician_id": decision_result.assigned_technician_id,
            "alternative_slots": alt_slots_json,
            "replacement_visit_id": decision_result.replacement_visit_id,
            "replacement_customer_id": decision_result.replacement_customer_id,
            "requires_human": decision_result.requires_human,
            "urgency_level": decision_result.urgency_level.value,
            "escalation_category": (
                decision_result.escalation_category.value
                if decision_result.escalation_category is not None
                else None
            ),
            "handoff_reason": decision_result.human_handoff_reason,
            "human_escalation_log_id": (
                decision_result.decision_log_id if decision_result.requires_human else None
            ),
            "human_review_status": (
                HumanReviewStatus.PENDING.value
                if decision_result.next_action == DecisionNextAction.ROUTE_TO_HUMAN_QUEUE
                else HumanReviewStatus.NOT_REQUIRED.value
            ),
            "next_action": decision_result.next_action.value,
            "visit_status": visit_status,
            "current_stage": (
                "human_handoff"
                if decision_result.next_action == DecisionNextAction.ROUTE_TO_HUMAN_QUEUE
                else "decision_completed"
            ),
            "final_response": final_response,
            "agent_execution_history": ["decision_agent"],
        }

    # -----------------------------------------------------------------------
    # F. Human Handoff Node (Genuine LangGraph interrupt + resume)
    # -----------------------------------------------------------------------

    def human_handoff_node(self, state: ShramiiWorkflowState) -> dict[str, Any]:
        """Pause graph execution via LangGraph `interrupt()` and resume safely with validation.

        Rules enforced:
        - Idempotent escalation persistence before `interrupt()` prevents duplicates on resume.
        - `interrupt()` is NEVER wrapped in a generic try/except block.
        - Human resolution is strictly validated with Pydantic v2 (`HumanResolutionInput`).
        """
        category_raw = state.get("escalation_category") or EscalationCategory.MANUAL_REVIEW.value
        try:
            category = EscalationCategory(category_raw)
        except ValueError:
            category = EscalationCategory.MANUAL_REVIEW

        urgency_raw = state.get("urgency_level") or UrgencyLevel.MEDIUM.value
        try:
            urgency = UrgencyLevel(urgency_raw)
        except ValueError:
            urgency = UrgencyLevel.MEDIUM

        reason = (
            state.get("handoff_reason")
            or state.get("decision_reason")
            or "Escalated for human operator review."
        )
        decision_dict = state.get("decision_result") or {}
        escalation_dict = decision_dict.get("human_escalation") or {}
        proposed_action = escalation_dict.get(
            "recommended_human_action",
            "Review customer conversation and coordinate resolution manually.",
        )

        call_session_dict = state.get("call_session") or {}
        decision_meta = decision_dict.get("execution_metadata") or {}
        appliance_type = (
            decision_meta.get("appliance_type") or call_session_dict.get("appliance_type")
        )

        # Idempotent escalation logging BEFORE interrupt() so restarts never create duplicates.
        escalation = HumanEscalation(
            customer_id=state["customer_id"],
            visit_id=state.get("visit_id"),
            escalation_category=category,
            urgency_level=urgency,
            reason=reason,
            recommended_human_action=proposed_action,
            original_customer_message=state.get("customer_message"),
            trace_id=state.get("trace_id"),
        )
        log_id, _ = self.decision_service.record_human_escalation(
            escalation,
            metadata={
                "thread_id": state.get("thread_id"),
                "workflow_id": state.get("workflow_id"),
                "appliance_type": appliance_type,
                "extracted_details": state.get("extracted_details"),
            },
        )

        review_payload: dict[str, Any] = {
            "customer_id": state["customer_id"],
            "visit_id": state.get("visit_id"),
            "appliance_type": appliance_type,
            "escalation_category": category.value,
            "urgency_level": urgency.value,
            "original_customer_message": state.get("customer_message"),
            "reason": reason,
            "extracted_details": state.get("extracted_details"),
            "proposed_action": proposed_action,
            "decision_log_id": log_id or state.get("human_escalation_log_id"),
        }

        # Genuine LangGraph pause: raises GraphInterrupt until resumed via Command(resume=...).
        raw_resolution = interrupt(review_payload)

        resolution = HumanResolutionInput.model_validate(raw_resolution)

        # Update existing MongoDB escalation record and PostgreSQL visit status consistently
        # without deleting or duplicating historical logs.
        resolved_log_id = log_id or state.get("human_escalation_log_id")
        resolution_outcome = self.decision_service.resolve_human_escalation(
            log_id=resolved_log_id,
            visit_id=state.get("visit_id"),
            review_status=resolution.status.value,
            reviewer_note=resolution.reviewer_note,
            resolution_category=resolution.resolution_category,
            resolved_by=resolution.resolved_by,
            next_action=resolution.next_action,
            target_visit_status=resolution.target_visit_status,
            session=self._active_session(),
        )
        updated_visit_status = (
            resolution_outcome.get("updated_visit_status") or state.get("visit_status")
        )

        return {
            "human_review_status": resolution.status.value,
            "human_resolution": resolution.model_dump(mode="json"),
            "human_escalation_log_id": resolved_log_id,
            "requires_human": False,
            "visit_status": updated_visit_status,
            "current_stage": "human_resolved",
            "next_action": resolution.next_action or "human_review_completed",
            "final_response": (
                f"Human review {resolution.status.value} ({resolution.resolution_category}): "
                f"{resolution.reviewer_note}"
            ),
            "agent_execution_history": ["human_handoff"],
        }

    # -----------------------------------------------------------------------
    # G. End Node
    # -----------------------------------------------------------------------

    @traceable(name="graph_end_node", run_type="chain")
    def end_node(self, state: ShramiiWorkflowState) -> dict[str, Any]:
        """Finalize workflow interaction status and return structured end state."""
        existing_status = state.get("interaction_status")
        if existing_status in {
            InteractionStatus.BLOCKED.value,
            InteractionStatus.FAILED.value,
        }:
            return {"agent_execution_history": ["end_node"]}

        next_action = state.get("next_action", "")
        waiting_actions = {
            CallNextAction.WAIT_FOR_CUSTOMER.value,
            DetailNextAction.ASK_FOR_MISSING_DETAILS.value,
            DetailNextAction.ASK_FOR_CLARIFICATION.value,
            DecisionNextAction.PRESENT_ALTERNATIVE_SLOTS.value,
            DecisionNextAction.ASK_CUSTOMER_CLARIFICATION.value,
            DecisionNextAction.REPEAT_MENU_OPTIONS.value,
            DecisionNextAction.CONTINUE_CALL_AFTER_RAG.value,
        }

        if next_action in waiting_actions:
            final_status = InteractionStatus.AWAITING_CUSTOMER.value
        else:
            final_status = InteractionStatus.COMPLETED.value

        return {
            "interaction_status": final_status,
            "agent_execution_history": ["end_node"],
        }

"""Deterministic Decision Agent for Shramii Voice AI.

Evaluates structured outputs from the Calling Agent, Detail Agent, and RAG
service using strict business rules (never delegating slot allocation or
database constraints to an LLM). Designed to be stateless and callable as a
LangGraph node (`decision_agent_node`) in Phase 7.
"""

from __future__ import annotations

from typing import Any

from agents.config import get_app_config
from agents.detail_agent import detect_safety_signals
from agents.schemas.calling import CallNextAction
from agents.schemas.decision import (
    DecisionInput,
    DecisionNextAction,
    DecisionResult,
    DecisionType,
    EscalationCategory,
    HumanEscalation,
)
from agents.schemas.detail import DetailNextAction
from database.enums import CallResponseType, UrgencyLevel, VisitStatus

MAX_INVALID_ATTEMPTS_BEFORE_ESCALATION = (
    get_app_config().max_invalid_attempts_before_escalation
)
MAX_CLARIFICATION_ATTEMPTS_BEFORE_ESCALATION = (
    get_app_config().max_clarification_attempts_before_escalation
)


class DecisionAgent:
    """Stateless, deterministic business decision engine for appliance repair visits."""

    def evaluate(self, decision_input: DecisionInput) -> DecisionResult:
        """Evaluate customer interaction outcomes and emit a validated `DecisionResult`."""
        calling = decision_input.calling_agent_result
        detail = decision_input.detail_agent_result
        rag = decision_input.rag_result
        outcome_label = (decision_input.customer_outcome or "").strip().lower()
        original_message = self._extract_original_message(decision_input)

        # ------------------------------------------------------------------
        # Rule H: Urgent Safety Hazard (burning smell, smoke, sparks, shock)
        # ------------------------------------------------------------------
        safety_flags, safety_urgency = self._detect_any_safety(decision_input, original_message)
        if safety_flags:
            reason = (
                f"Urgent appliance safety hazard detected ({', '.join(safety_flags)}); "
                "escalated for immediate human specialist review without automated scheduling."
            )
            escalation = HumanEscalation(
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                escalation_category=EscalationCategory.URGENT_SAFETY,
                urgency_level=safety_urgency,
                reason=reason,
                recommended_human_action=(
                    "Contact customer immediately for safety triage and senior technician dispatch."
                ),
                original_customer_message=original_message,
                trace_id=decision_input.trace_id,
            )
            return DecisionResult(
                decision=DecisionType.ESCALATE_TO_HUMAN,
                decision_reason=reason,
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=True,
                urgency_level=safety_urgency,
                escalation_category=EscalationCategory.URGENT_SAFETY,
                human_handoff_reason=reason,
                human_escalation=escalation,
                next_action=DecisionNextAction.ROUTE_TO_HUMAN_QUEUE,
                execution_metadata={"safety_flags": safety_flags},
            )

        # ------------------------------------------------------------------
        # Rule J: Do-Not-Call Request
        # ------------------------------------------------------------------
        if (
            (calling is not None and (
                calling.response_type == CallResponseType.DO_NOT_CALL
                or calling.should_mark_do_not_call
            ))
            or outcome_label == "do_not_call"
        ):
            reason = (
                "Customer opted out of automated calls (do_not_call=True); "
                "automated outreach permanently stopped."
            )
            return DecisionResult(
                decision=DecisionType.RESPECT_DO_NOT_CALL,
                decision_reason=reason,
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                escalation_category=None,
                human_handoff_reason=None,
                human_escalation=None,
                next_action=DecisionNextAction.STOP_AUTOMATED_OUTREACH,
                execution_metadata={"do_not_call": True},
            )

        # ------------------------------------------------------------------
        # Rule I: RAG Customer Question Result (Unsupported -> Human Handoff)
        # ------------------------------------------------------------------
        if rag is not None:
            if not rag.is_supported or rag.requires_human:
                handoff_reason = (
                    rag.handoff_reason
                    or "Customer question is not supported by the current knowledge base."
                )
                escalation = HumanEscalation(
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    escalation_category=EscalationCategory.UNSUPPORTED_RAG_QUESTION,
                    urgency_level=rag.urgency_level,
                    reason=handoff_reason,
                    recommended_human_action=(
                        "Provide verified human answer to customer's unsupported pricing/policy "
                        "question."
                    ),
                    original_customer_message=original_message,
                    trace_id=rag.trace_id or decision_input.trace_id,
                )
                return DecisionResult(
                    decision=DecisionType.ESCALATE_TO_HUMAN,
                    decision_reason=handoff_reason,
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    assigned_slot_id=decision_input.current_slot_id,
                    requires_human=True,
                    urgency_level=rag.urgency_level,
                    escalation_category=EscalationCategory.UNSUPPORTED_RAG_QUESTION,
                    human_handoff_reason=handoff_reason,
                    human_escalation=escalation,
                    next_action=DecisionNextAction.ROUTE_TO_HUMAN_QUEUE,
                    execution_metadata={
                        "rag_top_score": rag.top_relevance_score,
                        "rag_sources": [
                            ref.model_dump(mode="json") for ref in rag.source_references
                        ],
                    },
                )
            return DecisionResult(
                decision=DecisionType.ANSWER_GROUNDED_QUESTION,
                decision_reason=(
                    "Customer question answered from verified knowledge base with source citations."
                ),
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.CONTINUE_CALL_AFTER_RAG,
                execution_metadata={
                    "rag_sources": [ref.chunk_id for ref in rag.source_references],
                },
            )

        # ------------------------------------------------------------------
        # Rule F: Customer Changes Mind After Confirmation
        # ------------------------------------------------------------------
        if calling is not None and calling.requires_reconsideration:
            if calling.response_type == CallResponseType.CANCELLATION:
                return DecisionResult(
                    decision=DecisionType.CANCEL_AND_REASSIGN_SLOT,
                    decision_reason=(
                        "Customer cancelled after prior confirmation; preserving history and "
                        "evaluating waiting list for freed slot."
                    ),
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    assigned_slot_id=None,
                    requires_human=False,
                    urgency_level=UrgencyLevel.LOW,
                    next_action=DecisionNextAction.NOTIFY_REPLACEMENT_CUSTOMER,
                    execution_metadata={
                        "requires_reconsideration": True,
                        "released_slot_id": (
                            decision_input.released_slot_id or decision_input.current_slot_id
                        ),
                    },
                )

            alternatives = list(decision_input.available_alternative_slots)
            reason = (
                "Customer changed mind after confirmation; original confirmation preserved in "
                "audit trail and visit moved to rescheduling while keeping current slot reserved."
            )
            return DecisionResult(
                decision=DecisionType.RECONSIDER_CONFIRMED_VISIT,
                decision_reason=reason,
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                alternative_slots=alternatives,
                next_action=(
                    DecisionNextAction.PRESENT_ALTERNATIVE_SLOTS
                    if alternatives
                    else DecisionNextAction.ASK_CUSTOMER_CLARIFICATION
                ),
                execution_metadata={"requires_reconsideration": True},
            )

        # ------------------------------------------------------------------
        # Rule G: Unclear Preferred Time / Detail Clarification Needed
        # ------------------------------------------------------------------
        if detail is not None and detail.requires_clarification:
            time_note = detail.extraction.preferred_time_text or "unspecified preference"
            if (
                detail.requires_human
                or decision_input.clarification_attempts
                >= MAX_CLARIFICATION_ATTEMPTS_BEFORE_ESCALATION
            ):
                reason = (
                    f"Customer time preference ('{time_note}') remained unclear after "
                    "clarification attempts; escalated to human coordinator."
                )
                escalation = HumanEscalation(
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    escalation_category=EscalationCategory.UNCLEAR_CUSTOMER_RESPONSE,
                    urgency_level=UrgencyLevel.MEDIUM,
                    reason=reason,
                    recommended_human_action=(
                        "Call or message customer to agree on an explicit appointment window."
                    ),
                    original_customer_message=original_message or time_note,
                    trace_id=decision_input.trace_id,
                )
                return DecisionResult(
                    decision=DecisionType.ESCALATE_TO_HUMAN,
                    decision_reason=reason,
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    assigned_slot_id=decision_input.current_slot_id,
                    requires_human=True,
                    urgency_level=UrgencyLevel.MEDIUM,
                    escalation_category=EscalationCategory.UNCLEAR_CUSTOMER_RESPONSE,
                    human_handoff_reason=reason,
                    human_escalation=escalation,
                    next_action=DecisionNextAction.ROUTE_TO_HUMAN_QUEUE,
                    execution_metadata={"preferred_time_text": time_note},
                )

            return DecisionResult(
                decision=DecisionType.REQUEST_CLARIFICATION,
                decision_reason=(
                    f"Preferred time ('{time_note}') is ambiguous; requesting a clearer window "
                    "before modifying any technician slot."
                ),
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.ASK_CUSTOMER_CLARIFICATION,
                execution_metadata={"preferred_time_text": time_note},
            )

        # ------------------------------------------------------------------
        # Rule B: Customer Cancels (Option 2)
        # ------------------------------------------------------------------
        if (
            (calling is not None and calling.response_type == CallResponseType.CANCELLATION)
            or outcome_label in {"cancel", "cancelled", "cancellation"}
        ):
            return DecisionResult(
                decision=DecisionType.CANCEL_AND_REASSIGN_SLOT,
                decision_reason=(
                    "Customer cancelled visit; releasing slot and evaluating waiting list "
                    "for replacement allocation."
                ),
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=None,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.NOTIFY_REPLACEMENT_CUSTOMER,
                execution_metadata={
                    "released_slot_id": (
                        decision_input.released_slot_id or decision_input.current_slot_id
                    )
                },
            )

        # ------------------------------------------------------------------
        # Rule C: Customer Requests Rescheduling (Option 3)
        # ------------------------------------------------------------------
        if (
            (calling is not None and calling.response_type == CallResponseType.RESCHEDULING)
            or outcome_label in {"reschedule", "reschedule_requested", "rescheduling"}
            or decision_input.accepted_target_slot_id is not None
        ):
            if decision_input.accepted_target_slot_id is not None:
                target_id = decision_input.accepted_target_slot_id
                return DecisionResult(
                    decision=DecisionType.RESCHEDULE_APPOINTMENT,
                    decision_reason=(
                        f"Customer accepted replacement slot #{target_id}; "
                        "executing transactional reschedule via scheduler."
                    ),
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    assigned_slot_id=decision_input.accepted_target_slot_id,
                    requires_human=False,
                    urgency_level=UrgencyLevel.LOW,
                    next_action=DecisionNextAction.COMPLETE_RESCHEDULE,
                    execution_metadata={
                        "target_slot_id": decision_input.accepted_target_slot_id,
                    },
                )

            alternatives = list(decision_input.available_alternative_slots)
            pref = decision_input.requested_slot_preference or (
                calling.slot_preference if calling is not None else None
            )
            pref_label = (
                pref.raw_time_expression
                if pref is not None and pref.raw_time_expression
                else None
            )
            if alternatives:
                if decision_input.requested_slot_unavailable:
                    reason_text = (
                        f"Requested slot preference ({pref_label or 'selected window'}) "
                        f"is unavailable; offering {len(alternatives)} compatible open "
                        "alternative slot(s) while preserving original slot."
                    )
                elif pref is not None and pref.has_any_constraint():
                    reason_text = (
                        f"Found {len(alternatives)} compatible open slot(s) matching "
                        f"requested preference ({pref_label or 'specified window'}); "
                        "preserving original slot until replacement is accepted."
                    )
                else:
                    reason_text = (
                        f"Found {len(alternatives)} compatible open slot(s) for rescheduling; "
                        "preserving original slot until replacement is accepted."
                    )
                meta: dict[str, Any] = {
                    "requested_slot_unavailable": decision_input.requested_slot_unavailable,
                }
                if pref is not None:
                    meta["requested_slot_preference"] = pref.model_dump(mode="json")
                return DecisionResult(
                    decision=DecisionType.OFFER_RESCHEDULE_SLOTS,
                    decision_reason=reason_text,
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    assigned_slot_id=decision_input.current_slot_id,
                    requires_human=False,
                    urgency_level=UrgencyLevel.LOW,
                    alternative_slots=alternatives,
                    next_action=DecisionNextAction.PRESENT_ALTERNATIVE_SLOTS,
                    execution_metadata=meta,
                )

            date_label = (
                f" on {decision_input.service_date.isoformat()}"
                if decision_input.service_date is not None
                else ""
            )
            reason = (
                f"No compatible available technician slot exists{date_label} for the customer's "
                "reschedule request; preserving original booking and asking for another "
                "preferred date or human coordination."
            )
            escalation = HumanEscalation(
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                escalation_category=EscalationCategory.NO_AVAILABLE_SLOT,
                urgency_level=UrgencyLevel.MEDIUM,
                reason=reason,
                recommended_human_action=(
                    "Confirm with the customer which alternate date they prefer before "
                    "offering or reserving slots on another date."
                ),
                original_customer_message=original_message,
                trace_id=decision_input.trace_id,
            )
            no_slot_meta: dict[str, Any] = {
                "requested_slot_unavailable": True,
            }
            if decision_input.service_date is not None:
                no_slot_meta["requested_date"] = decision_input.service_date.isoformat()
            if pref is not None:
                no_slot_meta["requested_slot_preference"] = pref.model_dump(mode="json")
            return DecisionResult(
                decision=DecisionType.ESCALATE_TO_HUMAN,
                decision_reason=reason,
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=True,
                urgency_level=UrgencyLevel.MEDIUM,
                escalation_category=EscalationCategory.NO_AVAILABLE_SLOT,
                human_handoff_reason=reason,
                human_escalation=escalation,
                next_action=DecisionNextAction.ROUTE_TO_HUMAN_QUEUE,
                execution_metadata=no_slot_meta,
            )

        # ------------------------------------------------------------------
        # Rule A: Customer Confirms (Option 1)
        # ------------------------------------------------------------------
        if (
            (calling is not None and calling.response_type == CallResponseType.CONFIRMATION)
            or outcome_label in {"confirm", "confirmed", "confirmation"}
            or (detail is not None and detail.is_complete)
        ):
            return DecisionResult(
                decision=DecisionType.CONFIRM_APPOINTMENT,
                decision_reason="Customer confirmed availability for the scheduled visit.",
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.COMPLETE_CONFIRMED_BOOKING,
            )

        # ------------------------------------------------------------------
        # Rule D: No Answer
        # ------------------------------------------------------------------
        if (
            (calling is not None and calling.response_type == CallResponseType.NO_ANSWER)
            or outcome_label == "no_answer"
        ):
            preserved_status = decision_input.current_visit_status
            reason = self.build_no_answer_reason(preserved_status)
            metadata: dict[str, Any] = {}
            if preserved_status is not None:
                metadata["preserved_visit_status"] = preserved_status.value
            return DecisionResult(
                decision=DecisionType.HOLD_PENDING_NO_ANSWER,
                decision_reason=reason,
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.WAIT_FOR_RETRY_OR_FOLLOWUP,
                execution_metadata=metadata,
            )

        # ------------------------------------------------------------------
        # Rule E: Invalid Key
        # ------------------------------------------------------------------
        if (
            (calling is not None and calling.response_type == CallResponseType.INVALID_KEY)
            or outcome_label == "invalid_key"
        ):
            if decision_input.invalid_attempts >= MAX_INVALID_ATTEMPTS_BEFORE_ESCALATION:
                reason = (
                    f"Customer entered {decision_input.invalid_attempts} repeated invalid "
                    "menu selections; escalating for human assistance."
                )
                escalation = HumanEscalation(
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    escalation_category=EscalationCategory.UNCLEAR_CUSTOMER_RESPONSE,
                    urgency_level=UrgencyLevel.MEDIUM,
                    reason=reason,
                    recommended_human_action=(
                        "Reach out directly to confirm or reschedule the customer's visit."
                    ),
                    original_customer_message=original_message,
                    trace_id=decision_input.trace_id,
                )
                return DecisionResult(
                    decision=DecisionType.ESCALATE_TO_HUMAN,
                    decision_reason=reason,
                    customer_id=decision_input.customer_id,
                    visit_id=decision_input.visit_id,
                    assigned_slot_id=decision_input.current_slot_id,
                    requires_human=True,
                    urgency_level=UrgencyLevel.MEDIUM,
                    escalation_category=EscalationCategory.UNCLEAR_CUSTOMER_RESPONSE,
                    human_handoff_reason=reason,
                    human_escalation=escalation,
                    next_action=DecisionNextAction.ROUTE_TO_HUMAN_QUEUE,
                    execution_metadata={"invalid_attempts": decision_input.invalid_attempts},
                )

            return DecisionResult(
                decision=DecisionType.RETRY_INVALID_MENU,
                decision_reason=(
                    "Invalid keypad input recorded; appointment unchanged while repeating menu."
                ),
                customer_id=decision_input.customer_id,
                visit_id=decision_input.visit_id,
                assigned_slot_id=decision_input.current_slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.REPEAT_MENU_OPTIONS,
                execution_metadata={"invalid_attempts": decision_input.invalid_attempts},
            )

        # ------------------------------------------------------------------
        # Default fallback -> Manual human review (never silently guess)
        # ------------------------------------------------------------------
        reason = "Customer outcome requires manual human review before changing schedule."
        escalation = HumanEscalation(
            customer_id=decision_input.customer_id,
            visit_id=decision_input.visit_id,
            escalation_category=EscalationCategory.MANUAL_REVIEW,
            urgency_level=UrgencyLevel.LOW,
            reason=reason,
            recommended_human_action="Review conversation history and coordinate next steps.",
            original_customer_message=original_message,
            trace_id=decision_input.trace_id,
        )
        return DecisionResult(
            decision=DecisionType.ESCALATE_TO_HUMAN,
            decision_reason=reason,
            customer_id=decision_input.customer_id,
            visit_id=decision_input.visit_id,
            assigned_slot_id=decision_input.current_slot_id,
            requires_human=True,
            urgency_level=UrgencyLevel.LOW,
            escalation_category=EscalationCategory.MANUAL_REVIEW,
            human_handoff_reason=reason,
            human_escalation=escalation,
            next_action=DecisionNextAction.ROUTE_TO_HUMAN_QUEUE,
        )

    @staticmethod
    def build_no_answer_reason(visit_status: VisitStatus | None) -> str:
        """Build an accurate No Answer decision reason matching the persisted visit status."""
        if visit_status is None or visit_status == VisitStatus.PENDING_CONFIRMATION:
            return "Customer did not respond; appointment remains pending confirmation."
        if visit_status == VisitStatus.CONFIRMED:
            return (
                "Customer did not respond; previously confirmed appointment status is "
                "preserved pending follow-up."
            )
        if visit_status == VisitStatus.RESCHEDULED:
            return (
                "Customer did not respond; existing rescheduled appointment status is "
                "preserved pending follow-up."
            )
        if visit_status == VisitStatus.RESCHEDULE_REQUESTED:
            return (
                "Customer did not respond; existing reschedule request status is "
                "preserved pending follow-up."
            )
        if visit_status == VisitStatus.ESCALATED:
            return (
                "Customer did not respond; existing escalated appointment status is "
                "preserved pending follow-up."
            )
        if visit_status == VisitStatus.WAITING_LIST:
            return (
                "Customer did not respond; existing waiting-list status is "
                "preserved pending follow-up."
            )
        if visit_status == VisitStatus.IN_PROGRESS:
            return (
                "Customer did not respond; existing in-progress appointment status is "
                "preserved pending follow-up."
            )
        readable = visit_status.value.replace("_", " ")
        return (
            f"Customer did not respond; existing '{readable}' appointment status is "
            "preserved pending follow-up."
        )

    @staticmethod
    def _extract_original_message(decision_input: DecisionInput) -> str | None:
        if decision_input.calling_agent_result and decision_input.calling_agent_result.raw_input:
            return decision_input.calling_agent_result.raw_input
        if (
            decision_input.detail_agent_result
            and decision_input.detail_agent_result.extraction.appliance_problem
        ):
            return decision_input.detail_agent_result.extraction.appliance_problem
        if decision_input.conversation_context:
            return decision_input.conversation_context[-1]
        return None

    @staticmethod
    def _detect_any_safety(
        decision_input: DecisionInput,
        original_message: str | None,
    ) -> tuple[list[str], UrgencyLevel]:
        flags: list[str] = []
        urgency = UrgencyLevel.LOW

        calling = decision_input.calling_agent_result
        if calling is not None:
            for flag in calling.safety_flags:
                if flag not in flags:
                    flags.append(flag)
            if (
                calling.next_action == CallNextAction.ESCALATE_URGENT_SAFETY
                and not flags
            ):
                flags.append("urgent_safety")
            if flags:
                urgency = (
                    UrgencyLevel.CRITICAL
                    if calling.urgency_level == UrgencyLevel.CRITICAL
                    else UrgencyLevel.HIGH
                )

        detail = decision_input.detail_agent_result
        if detail is not None:
            for flag in detail.extraction.safety_flags:
                if flag not in flags:
                    flags.append(flag)
            if (
                detail.next_action == DetailNextAction.ESCALATE_URGENT_SAFETY
                and not flags
            ):
                flags.append("urgent_safety")
            if flags:
                urgency = (
                    UrgencyLevel.CRITICAL
                    if detail.urgency_level == UrgencyLevel.CRITICAL
                    else UrgencyLevel.HIGH
                )

        rag = decision_input.rag_result
        if (
            rag is not None
            and rag.requires_human
            and rag.urgency_level in {UrgencyLevel.HIGH, UrgencyLevel.CRITICAL}
            and "safety" in (rag.handoff_reason or "").lower()
        ):
            if "urgent_safety" not in flags:
                flags.append("urgent_safety")
            if rag.urgency_level == UrgencyLevel.CRITICAL or urgency == UrgencyLevel.CRITICAL:
                urgency = UrgencyLevel.CRITICAL
            else:
                urgency = UrgencyLevel.HIGH

        text_parts = [original_message or "", *decision_input.conversation_context]
        detected_flags, detected_urgency = detect_safety_signals(" ".join(text_parts))
        for flag in detected_flags:
            if flag not in flags:
                flags.append(flag)
        if detected_flags:
            if detected_urgency == UrgencyLevel.CRITICAL or urgency == UrgencyLevel.CRITICAL:
                urgency = UrgencyLevel.CRITICAL
            else:
                urgency = UrgencyLevel.HIGH

        return flags, urgency


def decision_agent_node(
    state: dict[str, Any],
    *,
    agent: DecisionAgent | None = None,
) -> dict[str, Any]:
    """LangGraph-compatible node entrypoint wrapping `DecisionAgent.evaluate`."""
    active_agent = agent or DecisionAgent()
    decision_input = DecisionInput.model_validate(state)
    result = active_agent.evaluate(decision_input)
    return {
        "decision_result": result.model_dump(mode="python"),
        "decision": result.decision,
        "decision_reason": result.decision_reason,
        "requires_human": result.requires_human,
        "urgency_level": result.urgency_level,
        "escalation_category": result.escalation_category,
        "next_action": result.next_action,
    }

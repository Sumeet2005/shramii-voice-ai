"""Enum-driven conditional routing functions for the Shramii LangGraph workflow."""

from __future__ import annotations

from agents.decision_agent import MAX_INVALID_ATTEMPTS_BEFORE_ESCALATION
from agents.schemas.calling import CallNextAction
from agents.schemas.decision import DecisionNextAction, DecisionType
from agents.schemas.detail import DetailNextAction
from database.enums import CallResponseType
from graph.state import ShramiiWorkflowState

NODE_CALLING = "calling_agent"
NODE_DETAIL = "detail_agent"
NODE_RAG = "rag_agent"
NODE_DECISION = "decision_agent"
NODE_HUMAN_HANDOFF = "human_handoff"
NODE_END = "end_node"


def route_from_dispatcher(state: ShramiiWorkflowState) -> str:
    """Route incoming event from `dispatcher` to the responsible specialized node."""
    target = state.get("route_target", NODE_END)
    if target in {NODE_CALLING, NODE_DETAIL, NODE_RAG, NODE_DECISION, NODE_END}:
        return target
    return NODE_END


def route_from_calling_agent(state: ShramiiWorkflowState) -> str:
    """Route after `calling_agent` strictly using `CallNextAction` & `CallResponseType`."""
    if state.get("error_details"):
        return NODE_END

    call_result = state.get("call_result")
    next_action_raw = state.get("next_action")

    # Initial greeting turn has no `call_result` yet -> wait for customer input.
    if call_result is None:
        return NODE_END

    try:
        next_action = CallNextAction(next_action_raw)
    except ValueError:
        return NODE_END

    if next_action == CallNextAction.PROCEED_TO_DETAIL_COLLECTION:
        return NODE_DETAIL

    if next_action == CallNextAction.COLLECT_RESCHEDULE_PREFERENCE:
        if call_result.get("requires_reconsideration"):
            return NODE_DECISION
        # First reschedule menu choice opens detail/time collection; follow-up text routes
        # to Decision Agent so compatible alternative slots are evaluated immediately.
        if call_result.get("pressed_key") == "3" and state.get("detail_state") is None:
            return NODE_DETAIL
        return NODE_DECISION

    if next_action == CallNextAction.TRIGGER_WAITING_LIST_ALLOCATION:
        return NODE_DECISION

    if next_action == CallNextAction.ROUTE_TO_RAG_QA:
        return NODE_RAG

    if next_action == CallNextAction.ESCALATE_URGENT_SAFETY:
        return NODE_DECISION

    if next_action in {
        CallNextAction.END_CALL_DO_NOT_CALL,
        CallNextAction.END_CALL_NO_ANSWER,
        CallNextAction.END_CALL_CANCELLED,
    }:
        return NODE_DECISION

    if next_action == CallNextAction.WAIT_FOR_CUSTOMER:
        resp_type = call_result.get("response_type")
        invalid_attempts = (state.get("call_session") or {}).get("invalid_attempts", 0)
        if (
            resp_type == CallResponseType.INVALID_KEY.value
            and invalid_attempts >= MAX_INVALID_ATTEMPTS_BEFORE_ESCALATION
        ):
            return NODE_DECISION
        return NODE_END

    return NODE_END


def route_from_detail_agent(state: ShramiiWorkflowState) -> str:
    """Route after `detail_agent` strictly using `DetailNextAction`."""
    if state.get("error_details"):
        return NODE_END

    detail_result = state.get("detail_result")
    if detail_result is None:
        # Opening detail prompt sent -> wait for customer's answer.
        return NODE_END

    try:
        next_action = DetailNextAction(state.get("next_action"))
    except ValueError:
        return NODE_END

    if next_action == DetailNextAction.ESCALATE_URGENT_SAFETY:
        return NODE_DECISION

    if next_action == DetailNextAction.HANDOFF_TO_DECISION_AGENT:
        return NODE_DECISION

    if next_action == DetailNextAction.ASK_FOR_CLARIFICATION:
        if state.get("requires_human"):
            return NODE_DECISION
        return NODE_END

    if next_action == DetailNextAction.ASK_FOR_MISSING_DETAILS:
        return NODE_END

    return NODE_END


def route_from_rag_agent(state: ShramiiWorkflowState) -> str:
    """Route after `rag_agent` based on grounded support and human-handoff flags."""
    if state.get("error_details"):
        return NODE_END

    if state.get("rag_supported") is True and not state.get("requires_human"):
        return NODE_END

    return NODE_DECISION


def route_from_decision_agent(state: ShramiiWorkflowState) -> str:
    """Route after `decision_agent` strictly using `DecisionNextAction` & `DecisionType`."""
    if state.get("error_details"):
        return NODE_END

    decision_result = state.get("decision_result") or {}
    decision_val = decision_result.get("decision")
    next_action_raw = state.get("next_action")

    try:
        next_action = DecisionNextAction(next_action_raw)
    except ValueError:
        return NODE_END

    if (
        next_action == DecisionNextAction.ROUTE_TO_HUMAN_QUEUE
        or decision_val == DecisionType.ESCALATE_TO_HUMAN.value
    ):
        return NODE_HUMAN_HANDOFF

    return NODE_END

"""Shared serializable LangGraph state schema and workflow result models."""

from __future__ import annotations

import operator
from enum import StrEnum
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator

from database.enums import UrgencyLevel, VisitStatus


class WorkflowEventType(StrEnum):
    """Supported incoming events dispatched by the unified LangGraph workflow."""

    START_CALL = "start_call"
    MENU_RESPONSE = "menu_response"
    CUSTOMER_MESSAGE = "customer_message"
    DETAIL_RESPONSE = "detail_response"
    NO_ANSWER = "no_answer"
    CUSTOMER_QUESTION = "customer_question"
    RESCHEDULE_ACCEPTANCE = "reschedule_acceptance"
    HUMAN_RESOLUTION = "human_resolution"


class InteractionStatus(StrEnum):
    """High-level execution status of a workflow thread."""

    IN_PROGRESS = "in_progress"
    AWAITING_CUSTOMER = "awaiting_customer"
    AWAITING_HUMAN_REVIEW = "awaiting_human_review"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"


class HumanReviewStatus(StrEnum):
    """Status of human-in-the-loop review on an escalated thread."""

    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    RESOLVED = "resolved"


class HumanResolutionInput(BaseModel):
    """Validated payload supplied by a human operator to resume an interrupted graph."""

    model_config = ConfigDict(use_enum_values=False)

    status: HumanReviewStatus = Field(
        description="Resolution status: approved, rejected, or resolved."
    )
    reviewer_note: str = Field(
        min_length=1,
        description="Operator note explaining how the escalation was resolved.",
    )
    resolution_category: str = Field(
        min_length=1,
        description="Category of human action taken (e.g. safety_dispatched, quoted_manually).",
    )
    next_action: str | None = Field(
        default=None,
        description="Optional follow-up action for operations.",
    )
    resolved_by: str = Field(
        default="human_operator",
        min_length=1,
        description="Operator identifier.",
    )
    target_visit_status: VisitStatus | None = Field(
        default=None,
        description=(
            "Optional existing VisitStatus to apply in PostgreSQL when resolving an "
            "escalated visit; when omitted, an escalated visit is transitioned safely "
            "using its prior confirmation state."
        ),
    )

    @field_validator("reviewer_note", "resolution_category", "resolved_by", mode="before")
    @classmethod
    def _strip_required_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value


class ShramiiWorkflowState(TypedDict, total=False):
    """JSON-serializable shared LangGraph state across all Shramii Voice AI nodes.

    Never stores SQLAlchemy sessions, PyMongo clients, live LLM objects, or DB
    connections. Append-only audit fields use `operator.add` reducers so updates
    from different nodes accumulate cleanly across multi-turn invocations.
    """

    # Identity
    workflow_id: str
    thread_id: str
    call_session_id: str | None
    customer_id: int
    visit_id: int | None
    service_date: str | None
    channel: str

    # Per-turn input
    event_type: str
    customer_message: str | None
    pressed_key: str | None
    input_source: str
    accepted_target_slot_id: int | None
    human_resolution: dict[str, Any] | None

    # Calling Agent outputs (JSON-serialized dicts)
    call_session: dict[str, Any] | None
    call_result: dict[str, Any] | None
    call_stage: str | None
    call_outcome: dict[str, Any] | None
    precomputed_intent_classification: dict[str, Any] | None

    # Detail Agent outputs (JSON-serialized dicts)
    detail_state: dict[str, Any] | None
    detail_result: dict[str, Any] | None
    extracted_details: dict[str, Any] | None
    missing_fields: list[str]
    clarification_required: bool

    # RAG outputs (JSON-serialized dicts)
    rag_result: dict[str, Any] | None
    retrieved_sources: list[dict[str, Any]]
    rag_supported: bool | None

    # Decision Agent outputs (JSON-serialized dicts)
    decision_result: dict[str, Any] | None
    decision_reason: str | None
    assigned_slot_id: int | None
    assigned_technician_id: int | None
    alternative_slots: list[dict[str, Any]]
    replacement_visit_id: int | None
    replacement_customer_id: int | None

    # Human handoff state
    requires_human: bool
    urgency_level: str
    escalation_category: str | None
    handoff_reason: str | None
    human_review_status: str
    human_escalation_log_id: str | None

    # Workflow control
    current_stage: str
    next_action: str
    interaction_status: str
    visit_status: str | None
    error_details: str | None
    final_response: str
    route_target: str

    # Append-only audit trails
    event_history: Annotated[list[dict[str, Any]], operator.add]
    agent_execution_history: Annotated[list[str], operator.add]
    trace_id: str | None


class WorkflowRunResult(BaseModel):
    """Structured JSON-safe snapshot returned by `WorkflowRunner` after each invocation."""

    model_config = ConfigDict(use_enum_values=False)

    workflow_id: str
    thread_id: str
    customer_id: int
    visit_id: int | None = None
    interaction_status: InteractionStatus
    current_stage: str
    next_action: str
    final_response: str
    visit_status: str | None = None
    assigned_slot_id: int | None = None
    assigned_technician_id: int | None = None
    replacement_visit_id: int | None = None
    replacement_customer_id: int | None = None
    requires_human: bool = False
    urgency_level: str = UrgencyLevel.LOW.value
    escalation_category: str | None = None
    handoff_reason: str | None = None
    human_review_status: HumanReviewStatus = HumanReviewStatus.NOT_REQUIRED
    human_escalation_log_id: str | None = None
    interrupt_payload: dict[str, Any] | None = None
    alternative_slots: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_sources: list[dict[str, Any]] = Field(default_factory=list)
    extracted_details: dict[str, Any] | None = None
    missing_fields: list[str] = Field(default_factory=list)
    clarification_required: bool = False
    decision_reason: str | None = None
    agent_execution_history: list[str] = Field(default_factory=list)
    event_history: list[dict[str, Any]] = Field(default_factory=list)
    trace_id: str | None = None
    error_details: str | None = None

"""Pydantic v2 schemas for the Shramii Voice AI Decision Agent."""

from __future__ import annotations

from datetime import date, datetime, time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agents.schemas.calling import CallingAgentResult, SlotPreferenceEntities
from agents.schemas.detail import DetailAgentResult
from database.connection import now_ist
from database.enums import UrgencyLevel, VisitStatus
from rag.schemas import RAGAnswerResult


class AvailableSlotInfo(BaseModel):
    """Available technician slot with technician metadata."""

    model_config = ConfigDict(from_attributes=True)

    slot_id: int
    technician_id: int
    technician_name: str
    specialization: str
    slot_date: date
    start_time: time
    end_time: time
    is_available: bool = True


class ScheduleVisitEntry(BaseModel):
    """Single scheduled appointment entry inside a technician's daily schedule."""

    model_config = ConfigDict(use_enum_values=True)

    technician_id: int
    technician_name: str
    specialization: str
    customer_id: int
    customer_name: str
    visit_id: int
    slot_id: int
    appliance_type: str
    problem_description: str | None = None
    service_address: str
    address_landmark: str | None = None
    appointment_date: date
    start_time: time
    end_time: time
    visit_status: VisitStatus
    reason: str


class UnassignedVisitEntry(BaseModel):
    """Visit without an active slot (cancelled, waiting, or pending reschedule)."""

    model_config = ConfigDict(use_enum_values=True)

    visit_id: int
    customer_id: int
    customer_name: str
    appliance_type: str
    problem_description: str | None = None
    service_address: str
    address_landmark: str | None = None
    preferred_time_text: str | None = None
    visit_status: VisitStatus
    reason: str


class HumanEscalationEntry(BaseModel):
    """Human-escalation case sourced from PostgreSQL or MongoDB decision logs."""

    source: str
    customer_id: int
    visit_id: int | None = None
    agent_name: str | None = None
    decision: str
    reason: str
    urgency_level: str
    timestamp: datetime | None = None


class TechnicianScheduleGroup(BaseModel):
    """Technician-grouped schedule containing booked visits and open slots."""

    technician_id: int
    technician_name: str
    specialization: str
    is_active: bool
    booked_visits: list[ScheduleVisitEntry] = Field(default_factory=list)
    available_slots: list[AvailableSlotInfo] = Field(default_factory=list)


class DecisionType(StrEnum):
    """Canonical business decisions emitted by the Decision Agent."""

    CONFIRM_APPOINTMENT = "confirm_appointment"
    CANCEL_AND_REASSIGN_SLOT = "cancel_and_reassign_slot"
    CANCEL_SLOT_RELEASED_NO_WAITLIST = "cancel_slot_released_no_waitlist"
    OFFER_RESCHEDULE_SLOTS = "offer_reschedule_slots"
    RESCHEDULE_APPOINTMENT = "reschedule_appointment"
    HOLD_PENDING_NO_ANSWER = "hold_pending_no_answer"
    RETRY_INVALID_MENU = "retry_invalid_menu"
    REQUEST_CLARIFICATION = "request_clarification"
    RECONSIDER_CONFIRMED_VISIT = "reconsider_confirmed_visit"
    RESPECT_DO_NOT_CALL = "respect_do_not_call"
    ANSWER_GROUNDED_QUESTION = "answer_grounded_question"
    ESCALATE_TO_HUMAN = "escalate_to_human"


class DecisionNextAction(StrEnum):
    """Operational next action following a Decision Agent evaluation."""

    COMPLETE_CONFIRMED_BOOKING = "complete_confirmed_booking"
    NOTIFY_REPLACEMENT_CUSTOMER = "notify_replacement_customer"
    LEAVE_SLOT_OPEN = "leave_slot_open"
    PRESENT_ALTERNATIVE_SLOTS = "present_alternative_slots"
    COMPLETE_RESCHEDULE = "complete_reschedule"
    WAIT_FOR_RETRY_OR_FOLLOWUP = "wait_for_retry_or_followup"
    REPEAT_MENU_OPTIONS = "repeat_menu_options"
    ASK_CUSTOMER_CLARIFICATION = "ask_customer_clarification"
    ROUTE_TO_HUMAN_QUEUE = "route_to_human_queue"
    STOP_AUTOMATED_OUTREACH = "stop_automated_outreach"
    CONTINUE_CALL_AFTER_RAG = "continue_call_after_rag"


class EscalationCategory(StrEnum):
    """Structured categories for human-escalation cases."""

    URGENT_SAFETY = "URGENT_SAFETY"
    UNCLEAR_CUSTOMER_RESPONSE = "UNCLEAR_CUSTOMER_RESPONSE"
    UNSUPPORTED_RAG_QUESTION = "UNSUPPORTED_RAG_QUESTION"
    SCHEDULING_CONFLICT = "SCHEDULING_CONFLICT"
    NO_AVAILABLE_SLOT = "NO_AVAILABLE_SLOT"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class HumanEscalation(BaseModel):
    """Structured escalation record persisted to MongoDB `agent_decision_logs`."""

    model_config = ConfigDict(use_enum_values=False)

    customer_id: int
    visit_id: int | None = None
    escalation_category: EscalationCategory
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.MEDIUM)
    reason: str = Field(min_length=1)
    recommended_human_action: str = Field(min_length=1)
    original_customer_message: str | None = None
    timestamp: datetime = Field(default_factory=now_ist)
    decision_log_id: str | None = None
    trace_id: str | None = None


class DecisionInput(BaseModel):
    """Validated input contract accepted by the Decision Agent and Decision Service."""

    model_config = ConfigDict(use_enum_values=False)

    customer_id: int
    visit_id: int
    customer_outcome: str | None = None
    calling_agent_result: CallingAgentResult | None = None
    detail_agent_result: DetailAgentResult | None = None
    rag_result: RAGAnswerResult | None = None
    service_date: date | None = None
    current_visit_status: VisitStatus | None = None
    current_slot_id: int | None = None
    released_slot_id: int | None = None
    accepted_target_slot_id: int | None = None
    requested_slot_preference: SlotPreferenceEntities | None = None
    requested_slot_unavailable: bool = False
    available_alternative_slots: list[AvailableSlotInfo] = Field(default_factory=list)
    invalid_attempts: int = Field(default=0, ge=0)
    clarification_attempts: int = Field(default=0, ge=0)
    conversation_context: list[str] = Field(default_factory=list)
    trace_id: str | None = None


class DecisionResult(BaseModel):
    """Deterministic business decision output with one-line explanation."""

    model_config = ConfigDict(use_enum_values=False)

    decision: DecisionType
    decision_reason: str = Field(min_length=1)
    customer_id: int
    visit_id: int
    assigned_technician_id: int | None = None
    assigned_slot_id: int | None = None
    replacement_visit_id: int | None = None
    replacement_customer_id: int | None = None
    replacement_visit_status: VisitStatus | None = None
    requires_human: bool = False
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.LOW)
    escalation_category: EscalationCategory | None = None
    human_handoff_reason: str | None = None
    human_escalation: HumanEscalation | None = None
    alternative_slots: list[AvailableSlotInfo] = Field(default_factory=list)
    next_action: DecisionNextAction
    decision_log_id: str | None = None
    execution_metadata: dict[str, Any] = Field(default_factory=dict)


class TechnicianScheduleSummary(BaseModel):
    """Aggregate operational counts for a service date schedule."""

    total_technicians: int = 0
    total_available_slots: int = 0
    total_booked_visits: int = 0
    confirmed_visits: int = 0
    pending_confirmations: int = 0
    cancelled_visits: int = 0
    visits_requiring_human: int = 0


class TechnicianSchedule(BaseModel):
    """Tomorrow's technician-grouped schedule with summary statistics and escalations."""

    model_config = ConfigDict(use_enum_values=False)

    service_date: date
    technicians: list[TechnicianScheduleGroup] = Field(default_factory=list)
    booked_appointments: list[ScheduleVisitEntry] = Field(default_factory=list)
    available_slots: list[AvailableSlotInfo] = Field(default_factory=list)
    unassigned_visits: list[UnassignedVisitEntry] = Field(default_factory=list)
    human_escalations: list[HumanEscalationEntry] = Field(default_factory=list)
    summary: TechnicianScheduleSummary
    summary_notes: list[str] = Field(default_factory=list)

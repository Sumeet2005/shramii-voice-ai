"""Decision orchestration service integrating DecisionAgent, Scheduler, and MongoDB.

Reuses `services.scheduler` for all slot reservations, releases, rescheduling,
waiting-list allocations, and schedule building without duplicating scheduling
rules. Persists human escalations and audit decisions idempotently to MongoDB
`agent_decision_logs`.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo.errors import PyMongoError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from agents.decision_agent import DecisionAgent
from agents.intent_classifier import extract_slot_preference_from_text
from agents.schemas.decision import (
    DecisionInput,
    DecisionNextAction,
    DecisionResult,
    DecisionType,
    EscalationCategory,
    HumanEscalation,
    TechnicianSchedule,
    TechnicianScheduleSummary,
)
from database.connection import get_db_session, now_ist
from database.enums import CallResponseType, UrgencyLevel, VisitStatus
from database.models import CallResponse, Customer, TechnicianSlot, Visit
from database.mongodb import (
    AgentDecisionLogDocument,
    get_agent_decision_logs_collection,
    unresolved_human_escalation_filter,
)
from services.call_service import CustomerNotFound
from services.scheduler import (
    SchedulingConflict,
    SchedulingError,
    SlotAlreadyBooked,
    SlotNotAvailable,
    TechnicianUnavailable,
    VisitNotFound,
    allocate_best_waiting_list_customer,
    build_technician_schedule,
    find_available_slots,
    match_available_slots_for_preference,
    release_slot,
    reschedule_visit,
)

logger = logging.getLogger(__name__)


class DecisionServiceError(Exception):
    """Base exception for DecisionService failures."""


class DecisionPersistenceError(DecisionServiceError):
    """Raised when PostgreSQL persistence fails during decision execution."""


@contextmanager
def _session_scope(session: Session | None) -> Generator[Session, None, None]:
    """Use caller-provided session or manage a fresh PostgreSQL session."""
    if session is not None:
        yield session
        return
    with get_db_session() as managed:
        yield managed


class DecisionService:
    """Orchestrates deterministic DecisionAgent outcomes with PostgreSQL and MongoDB."""

    def __init__(
        self,
        agent: DecisionAgent | None = None,
        *,
        log_decisions_to_mongo: bool = True,
        reference_date: date | None = None,
    ) -> None:
        self._agent = agent or DecisionAgent()
        self._log_decisions_to_mongo = log_decisions_to_mongo
        self._reference_date = reference_date

    def execute_decision(
        self,
        decision_input: DecisionInput,
        *,
        session: Session | None = None,
    ) -> DecisionResult:
        """Validate live PostgreSQL state, evaluate rules, execute scheduling, and log."""
        with _session_scope(session) as db:
            customer = db.get(Customer, decision_input.customer_id)
            if customer is None:
                raise CustomerNotFound(f"Customer {decision_input.customer_id} was not found.")

            visit = db.execute(
                select(Visit)
                .options(selectinload(Visit.slot))
                .where(Visit.id == decision_input.visit_id, Visit.customer_id == customer.id)
            ).scalar_one_or_none()
            if visit is None:
                raise VisitNotFound(
                    f"Visit {decision_input.visit_id} was not found for customer {customer.id}."
                )

            service_date = self._resolve_service_date(decision_input, visit)
            enriched_input = decision_input.model_copy(deep=True)
            enriched_input.service_date = service_date
            enriched_input.current_visit_status = visit.status
            if enriched_input.current_slot_id is None:
                enriched_input.current_slot_id = visit.slot_id

            # Populate compatible open slots automatically for rescheduling evaluation,
            # honoring any natural-language slot preference against live DB availability.
            if self._needs_reschedule_alternatives(enriched_input) and (
                not enriched_input.available_alternative_slots
            ):
                slot_pref = enriched_input.requested_slot_preference
                if slot_pref is None and enriched_input.calling_agent_result is not None:
                    slot_pref = enriched_input.calling_agent_result.slot_preference
                if slot_pref is None and visit.preferred_time_text:
                    slot_pref = extract_slot_preference_from_text(
                        visit.preferred_time_text,
                        reference_date=self._reference_date,
                    )
                enriched_input.requested_slot_preference = slot_pref

                if slot_pref is not None and slot_pref.has_any_constraint():
                    match_res = match_available_slots_for_preference(
                        service_date=service_date,
                        appliance_type=visit.appliance_type,
                        slot_preference=slot_pref,
                        exclude_slot_id=visit.slot_id,
                        reference_date=self._reference_date,
                        session=db,
                    )
                    if match_res.date_unresolved:
                        enriched_input.available_alternative_slots = []
                        enriched_input.requested_slot_unavailable = True
                    else:
                        if match_res.requested_date is not None:
                            enriched_input.service_date = match_res.requested_date
                        if match_res.matched_slots:
                            enriched_input.available_alternative_slots = match_res.matched_slots
                            enriched_input.requested_slot_unavailable = False
                        else:
                            enriched_input.available_alternative_slots = match_res.alternative_slots
                            enriched_input.requested_slot_unavailable = True
                else:
                    enriched_input.available_alternative_slots = find_available_slots(
                        service_date,
                        appliance_type=visit.appliance_type,
                        session=db,
                    )

            preliminary = self._agent.evaluate(enriched_input)
            final_result = self._apply_business_action(
                db=db,
                customer=customer,
                visit=visit,
                decision_input=enriched_input,
                preliminary=preliminary,
            )
            if final_result.requires_human and visit.appliance_type:
                final_result.execution_metadata.setdefault(
                    "appliance_type", visit.appliance_type
                )

            # Persist decision / human escalation idempotently to MongoDB.
            log_id, dup_prevented = self._persist_decision_log(
                result=final_result,
                decision_input=enriched_input,
            )
            final_result.decision_log_id = log_id
            if final_result.human_escalation is not None and log_id is not None:
                final_result.human_escalation.decision_log_id = log_id
            if dup_prevented:
                final_result.execution_metadata["duplicate_log_prevented"] = True

            return final_result

    def record_human_escalation(
        self,
        escalation: HumanEscalation,
        *,
        decision: DecisionType = DecisionType.ESCALATE_TO_HUMAN,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str | None, bool]:
        """Idempotently persist a `HumanEscalation` record to MongoDB `agent_decision_logs`."""
        dedup_key = (
            f"{escalation.customer_id}:{escalation.visit_id}:"
            f"{decision.value}:{escalation.escalation_category.value}"
        )
        try:
            coll = get_agent_decision_logs_collection()
            existing = coll.find_one(
                unresolved_human_escalation_filter(
                    {
                        "agent_name": "decision_agent",
                        "customer_id": escalation.customer_id,
                        "visit_id": escalation.visit_id,
                        "decision_metadata.dedup_key": dedup_key,
                    }
                ),
                {"_id": 1},
            )
            if existing is not None:
                if metadata:
                    patch_fields = {
                        f"decision_metadata.{k}": v
                        for k, v in metadata.items()
                        if v is not None
                    }
                    if patch_fields:
                        coll.update_one({"_id": existing["_id"]}, {"$set": patch_fields})
                return str(existing["_id"]), True

            doc_metadata: dict[str, Any] = {
                "dedup_key": dedup_key,
                "escalation_category": escalation.escalation_category.value,
                "human_review_status": "pending",
                "recommended_human_action": escalation.recommended_human_action,
                "original_customer_message": escalation.original_customer_message,
            }
            if metadata:
                doc_metadata.update(metadata)

            doc = AgentDecisionLogDocument(
                customer_id=escalation.customer_id,
                visit_id=escalation.visit_id,
                agent_name="decision_agent",
                decision=decision.value,
                reason=escalation.reason,
                requires_human=True,
                urgency_level=escalation.urgency_level,
                decision_metadata=doc_metadata,
                langsmith_trace_id=escalation.trace_id,
                timestamp=escalation.timestamp,
            )
            inserted = coll.insert_one(doc.to_mongo_dict())
            return str(inserted.inserted_id), False
        except PyMongoError as exc:
            logger.warning(
                "MongoDB human escalation persistence failed (%s).",
                type(exc).__name__,
            )
            return None, False

    def resolve_human_escalation(
        self,
        *,
        log_id: str | None = None,
        visit_id: int | None = None,
        review_status: str,
        reviewer_note: str,
        resolution_category: str,
        resolved_by: str = "human_operator",
        next_action: str | None = None,
        target_visit_status: VisitStatus | None = None,
        session: Session | None = None,
    ) -> dict[str, Any]:
        """Persist human-review resolution consistently across PostgreSQL and MongoDB.

        Preserves the historical MongoDB escalation log (`requires_human` stays `True`
        as an audit record of the original AI escalation) while recording resolution
        state in `decision_metadata.human_review_status` and transitioning any
        `VisitStatus.ESCALATED` PostgreSQL visit back into an active operational state.
        """
        normalized_status = review_status.strip().lower()
        cleaned_note = reviewer_note.strip()
        cleaned_category = resolution_category.strip()
        cleaned_reviewer = resolved_by.strip() or "human_operator"
        if not cleaned_note:
            return {
                "ok": False,
                "message": "Reviewer note is required before resolving an escalation.",
                "updated_visit_status": None,
                "mongo_updated": False,
                "postgres_updated": False,
            }
        if not cleaned_category:
            return {
                "ok": False,
                "message": "Resolution category is required before resolving an escalation.",
                "updated_visit_status": None,
                "mongo_updated": False,
                "postgres_updated": False,
            }

        resolved_visit_id = visit_id
        mongo_oid: ObjectId | None = None

        if log_id:
            try:
                mongo_oid = ObjectId(log_id)
            except InvalidId:
                return {
                    "ok": False,
                    "message": "Invalid escalation record identifier.",
                    "updated_visit_status": None,
                    "mongo_updated": False,
                    "postgres_updated": False,
                }
            if resolved_visit_id is None:
                try:
                    existing_doc = get_agent_decision_logs_collection().find_one(
                        {"_id": mongo_oid},
                        {"visit_id": 1},
                    )
                    if existing_doc is not None and existing_doc.get("visit_id") is not None:
                        resolved_visit_id = int(existing_doc["visit_id"])
                except PyMongoError:
                    pass

        updated_visit_status: str | None = None
        visit_appliance_type: str | None = None
        postgres_updated = False

        if resolved_visit_id is not None:
            try:
                with _session_scope(session) as db:
                    visit = db.get(Visit, resolved_visit_id)
                    if visit is not None:
                        visit_appliance_type = visit.appliance_type
                        desired = self._determine_post_review_visit_status(
                            db=db,
                            visit=visit,
                            review_status=normalized_status,
                            explicit_target=target_visit_status,
                        )
                        if desired is not None and desired != visit.status:
                            if desired == VisitStatus.CANCELLED:
                                release_slot(
                                    visit.id,
                                    final_status=VisitStatus.CANCELLED,
                                    session=db,
                                )
                                db.refresh(visit)
                            else:
                                visit.status = desired
                                db.commit()
                                db.refresh(visit)
                            postgres_updated = True
                        updated_visit_status = visit.status.value
            except (SQLAlchemyError, SchedulingError) as exc:
                logger.warning(
                    "PostgreSQL visit update during human-review resolution failed (%s).",
                    type(exc).__name__,
                )
                return {
                    "ok": False,
                    "message": f"Failed to update visit in PostgreSQL ({type(exc).__name__}).",
                    "updated_visit_status": updated_visit_status,
                    "mongo_updated": False,
                    "postgres_updated": False,
                }

        mongo_updated = False
        if mongo_oid is not None:
            resolution_payload: dict[str, Any] = {
                "status": normalized_status,
                "reviewer_note": cleaned_note,
                "resolution_category": cleaned_category,
                "resolved_by": cleaned_reviewer,
            }
            if next_action:
                resolution_payload["next_action"] = next_action
            if updated_visit_status is not None:
                resolution_payload["updated_visit_status"] = updated_visit_status

            update_fields: dict[str, Any] = {
                "decision_metadata.human_review_status": normalized_status,
                "decision_metadata.human_resolution": resolution_payload,
                "decision_metadata.resolved_at": now_ist(),
            }
            if visit_appliance_type:
                update_fields["decision_metadata.appliance_type"] = visit_appliance_type

            try:
                res = get_agent_decision_logs_collection().update_one(
                    {"_id": mongo_oid},
                    {"$set": update_fields},
                )
                if res.matched_count == 0:
                    return {
                        "ok": False,
                        "message": "Escalation record was not found.",
                        "updated_visit_status": updated_visit_status,
                        "mongo_updated": False,
                        "postgres_updated": postgres_updated,
                    }
                mongo_updated = True
            except PyMongoError as exc:
                logger.warning(
                    "Could not update MongoDB escalation log on resolution (%s).",
                    type(exc).__name__,
                )
                return {
                    "ok": False,
                    "message": f"Failed to update escalation in MongoDB ({type(exc).__name__}).",
                    "updated_visit_status": updated_visit_status,
                    "mongo_updated": False,
                    "postgres_updated": postgres_updated,
                }

        return {
            "ok": True,
            "message": (
                "Escalation resolved in MongoDB and visit status updated in PostgreSQL."
                if postgres_updated
                else "Escalation resolution recorded in MongoDB."
            ),
            "updated_visit_status": updated_visit_status,
            "mongo_updated": mongo_updated,
            "postgres_updated": postgres_updated,
        }

    @staticmethod
    def _determine_post_review_visit_status(
        *,
        db: Session,
        visit: Visit,
        review_status: str,
        explicit_target: VisitStatus | None,
    ) -> VisitStatus | None:
        """Select a valid existing VisitStatus when resolving a human-review escalation."""
        terminal_statuses = {
            VisitStatus.CANCELLED,
            VisitStatus.COMPLETED,
            VisitStatus.NO_SHOW,
        }
        if visit.status in terminal_statuses:
            return None

        if explicit_target is not None:
            if explicit_target == VisitStatus.ESCALATED:
                return None
            return explicit_target

        if visit.status != VisitStatus.ESCALATED:
            return None

        if review_status == "rejected":
            return VisitStatus.PENDING_CONFIRMATION

        if visit.slot_id is None:
            return VisitStatus.PENDING_CONFIRMATION

        if review_status == "approved":
            return VisitStatus.CONFIRMED

        had_confirmation = (
            db.execute(
                select(CallResponse.id)
                .where(
                    CallResponse.visit_id == visit.id,
                    CallResponse.response_type == CallResponseType.CONFIRMATION,
                )
                .limit(1)
            ).scalar_one_or_none()
            is not None
        )
        return VisitStatus.CONFIRMED if had_confirmation else VisitStatus.PENDING_CONFIRMATION

    def build_tomorrow_schedule(
        self,
        service_date: date | None = None,
        *,
        include_mongo_escalations: bool = True,
        session: Session | None = None,
    ) -> TechnicianSchedule:
        """Build a technician-grouped schedule with accurate summary counts via scheduler.py."""
        report = build_technician_schedule(
            service_date=service_date,
            include_mongo_escalations=include_mongo_escalations,
            session=session,
        )

        booked_appointments = [
            entry
            for group in report.technicians
            for entry in group.booked_visits
        ]
        confirmed_count = sum(
            1 for entry in booked_appointments if entry.visit_status == VisitStatus.CONFIRMED
        )
        pending_count = sum(
            1
            for entry in booked_appointments
            if entry.visit_status == VisitStatus.PENDING_CONFIRMATION
        )
        cancelled_count = sum(
            1
            for unassigned in report.unassigned_visits
            if unassigned.visit_status == VisitStatus.CANCELLED
        )

        escalated_keys = {
            (e.customer_id, e.visit_id) for e in report.human_escalations
        }

        summary = TechnicianScheduleSummary(
            total_technicians=len(report.technicians),
            total_available_slots=len(report.available_slots),
            total_booked_visits=len(booked_appointments),
            confirmed_visits=confirmed_count,
            pending_confirmations=pending_count,
            cancelled_visits=cancelled_count,
            visits_requiring_human=len(escalated_keys),
        )

        return TechnicianSchedule(
            service_date=report.service_date,
            technicians=report.technicians,
            booked_appointments=booked_appointments,
            available_slots=report.available_slots,
            unassigned_visits=report.unassigned_visits,
            human_escalations=report.human_escalations,
            summary=summary,
            summary_notes=report.summary_notes,
        )

    # -----------------------------------------------------------------------
    # Business Action Execution Helpers
    # -----------------------------------------------------------------------

    def _apply_business_action(
        self,
        *,
        db: Session,
        customer: Customer,
        visit: Visit,
        decision_input: DecisionInput,
        preliminary: DecisionResult,
    ) -> DecisionResult:
        """Execute transactional PostgreSQL / scheduler actions matching the decision."""
        decision = preliminary.decision

        # 1. Confirm appointment (preserve slot, never confirm a cancelled visit)
        if decision == DecisionType.CONFIRM_APPOINTMENT:
            return self._execute_confirm(db, visit, preliminary)

        # 2. Cancel & allocate freed slot to waiting list via scheduler.py
        if decision == DecisionType.CANCEL_AND_REASSIGN_SLOT:
            return self._execute_cancel_and_reassign(db, visit, decision_input, preliminary)

        # 3. Execute accepted reschedule via scheduler.py
        if decision == DecisionType.RESCHEDULE_APPOINTMENT:
            return self._execute_reschedule(db, visit, decision_input, preliminary)

        # 4. Offer alternatives or reconsider confirmed visit (keep current slot reserved)
        if decision in {
            DecisionType.OFFER_RESCHEDULE_SLOTS,
            DecisionType.RECONSIDER_CONFIRMED_VISIT,
        }:
            return self._execute_mark_reschedule_requested(db, visit, preliminary)

        # 5. Do-not-call enforcement
        if decision == DecisionType.RESPECT_DO_NOT_CALL:
            return self._execute_do_not_call(db, customer, visit, preliminary)

        # 6. Escalations (mark visit ESCALATED for urgent safety while preserving slot info)
        if decision == DecisionType.ESCALATE_TO_HUMAN:
            return self._execute_escalation(db, visit, preliminary)

        # 7. Non-mutating decisions (NO_ANSWER, RETRY_INVALID_MENU, CLARIFICATION, GROUNDED RAG)
        preliminary.assigned_slot_id = visit.slot_id
        preliminary.assigned_technician_id = (
            visit.slot.technician_id if visit.slot is not None else None
        )
        return preliminary

    def _execute_confirm(
        self,
        db: Session,
        visit: Visit,
        preliminary: DecisionResult,
    ) -> DecisionResult:
        if visit.status in {VisitStatus.CANCELLED, VisitStatus.COMPLETED, VisitStatus.NO_SHOW}:
            return self._conflict_escalation(
                visit=visit,
                category=EscalationCategory.SCHEDULING_CONFLICT,
                reason=(
                    f"Cannot confirm visit #{visit.id} because its current status is "
                    f"'{visit.status.value}'."
                ),
                trace_id=preliminary.human_escalation.trace_id
                if preliminary.human_escalation
                else None,
            )

        try:
            if visit.status != VisitStatus.CONFIRMED:
                visit.status = VisitStatus.CONFIRMED
                db.commit()
                db.refresh(visit)
        except SQLAlchemyError as exc:
            db.rollback()
            raise DecisionPersistenceError(
                f"Failed to confirm visit in PostgreSQL ({type(exc).__name__})."
            ) from exc

        preliminary.assigned_slot_id = visit.slot_id
        preliminary.assigned_technician_id = (
            visit.slot.technician_id if visit.slot is not None else None
        )
        return preliminary

    def _execute_cancel_and_reassign(
        self,
        db: Session,
        visit: Visit,
        decision_input: DecisionInput,
        preliminary: DecisionResult,
    ) -> DecisionResult:
        freed_slot_id: int | None = decision_input.released_slot_id

        # Step 1: Ensure original visit is cancelled & its slot released via scheduler.py
        if visit.slot_id is not None:
            release_res = release_slot(visit.id, final_status=VisitStatus.CANCELLED, session=db)
            freed_slot_id = release_res.previous_slot_id
        elif visit.status != VisitStatus.CANCELLED:
            try:
                visit.status = VisitStatus.CANCELLED
                db.commit()
                db.refresh(visit)
            except SQLAlchemyError as exc:
                db.rollback()
                raise DecisionPersistenceError(
                    f"Failed to mark visit cancelled ({type(exc).__name__})."
                ) from exc

        if freed_slot_id is None:
            return DecisionResult(
                decision=DecisionType.CANCEL_SLOT_RELEASED_NO_WAITLIST,
                decision_reason=(
                    f"Visit #{visit.id} is cancelled; no assigned technician slot was available "
                    "to reallocate."
                ),
                customer_id=visit.customer_id,
                visit_id=visit.id,
                assigned_slot_id=None,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.LEAVE_SLOT_OPEN,
                execution_metadata={"already_released": True},
            )

        # Verify slot is still open (prevent double allocation on retried decisions).
        slot_row = db.get(TechnicianSlot, freed_slot_id)
        if slot_row is None or not slot_row.is_available:
            return DecisionResult(
                decision=DecisionType.CANCEL_SLOT_RELEASED_NO_WAITLIST,
                decision_reason=(
                    f"Visit #{visit.id} cancelled; freed slot #{freed_slot_id} is already "
                    "reassigned or unavailable, so duplicate allocation was skipped."
                ),
                customer_id=visit.customer_id,
                visit_id=visit.id,
                assigned_slot_id=None,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.LEAVE_SLOT_OPEN,
                execution_metadata={
                    "freed_slot_id": freed_slot_id,
                    "duplicate_allocation_prevented": True,
                },
            )

        # Step 2: Deterministically allocate freed slot to top waiting-list customer
        # as a NEW visit in PENDING_CONFIRMATION status via services/scheduler.py.
        try:
            alloc = allocate_best_waiting_list_customer(
                freed_slot_id,
                visit_status=VisitStatus.PENDING_CONFIRMATION,
                session=db,
            )
        except (SlotAlreadyBooked, SlotNotAvailable, SchedulingConflict) as exc:
            return DecisionResult(
                decision=DecisionType.CANCEL_SLOT_RELEASED_NO_WAITLIST,
                decision_reason=(
                    f"Visit #{visit.id} cancelled; slot #{freed_slot_id} was already claimed "
                    f"concurrently ({exc})."
                ),
                customer_id=visit.customer_id,
                visit_id=visit.id,
                assigned_slot_id=None,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.LEAVE_SLOT_OPEN,
                execution_metadata={"freed_slot_id": freed_slot_id, "concurrent_claim": True},
            )
        except TechnicianUnavailable as exc:
            return self._conflict_escalation(
                visit=visit,
                category=EscalationCategory.SCHEDULING_CONFLICT,
                reason=(
                    f"Visit #{visit.id} cancelled, but freed slot #{freed_slot_id} could not "
                    f"be reassigned because technician is inactive ({exc})."
                ),
                trace_id=decision_input.trace_id,
            )

        if alloc is None:
            return DecisionResult(
                decision=DecisionType.CANCEL_SLOT_RELEASED_NO_WAITLIST,
                decision_reason=(
                    f"Visit #{visit.id} cancelled and slot #{freed_slot_id} released; "
                    "no compatible waiting-list customer is currently waiting."
                ),
                customer_id=visit.customer_id,
                visit_id=visit.id,
                assigned_slot_id=None,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.LEAVE_SLOT_OPEN,
                execution_metadata={"freed_slot_id": freed_slot_id, "waiting_list_match": False},
            )

        return DecisionResult(
            decision=DecisionType.CANCEL_AND_REASSIGN_SLOT,
            decision_reason=(
                f"Cancelled visit #{visit.id} and reassigned freed slot #{freed_slot_id} to "
                f"waiting-list customer {alloc.customer_name} as new pending-confirmation "
                f"visit #{alloc.visit_id}."
            ),
            customer_id=visit.customer_id,
            visit_id=visit.id,
            assigned_technician_id=alloc.technician_id,
            assigned_slot_id=alloc.slot_id,
            replacement_visit_id=alloc.visit_id,
            replacement_customer_id=alloc.customer_id,
            replacement_visit_status=VisitStatus.PENDING_CONFIRMATION,
            requires_human=False,
            urgency_level=UrgencyLevel.LOW,
            next_action=DecisionNextAction.NOTIFY_REPLACEMENT_CUSTOMER,
            execution_metadata={
                "freed_slot_id": freed_slot_id,
                "waiting_list_id": alloc.waiting_list_id,
                "allocation_reason": alloc.reason,
            },
        )

    def _execute_reschedule(
        self,
        db: Session,
        visit: Visit,
        decision_input: DecisionInput,
        preliminary: DecisionResult,
    ) -> DecisionResult:
        target_slot_id = decision_input.accepted_target_slot_id
        assert target_slot_id is not None

        try:
            res = reschedule_visit(
                visit.id,
                target_slot_id,
                new_status=VisitStatus.RESCHEDULED,
                session=db,
            )
            return DecisionResult(
                decision=DecisionType.RESCHEDULE_APPOINTMENT,
                decision_reason=res.reason,
                customer_id=visit.customer_id,
                visit_id=visit.id,
                assigned_technician_id=res.technician_id,
                assigned_slot_id=res.slot_id,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DecisionNextAction.COMPLETE_RESCHEDULE,
                execution_metadata={
                    "previous_slot_id": res.previous_slot_id,
                    "new_slot_id": res.slot_id,
                },
            )
        except SchedulingError as exc:
            return self._conflict_escalation(
                visit=visit,
                category=EscalationCategory.SCHEDULING_CONFLICT,
                reason=f"Rescheduling visit #{visit.id} to slot #{target_slot_id} failed: {exc}",
                trace_id=decision_input.trace_id,
            )

    def _execute_mark_reschedule_requested(
        self,
        db: Session,
        visit: Visit,
        preliminary: DecisionResult,
    ) -> DecisionResult:
        try:
            if visit.status not in {
                VisitStatus.CANCELLED,
                VisitStatus.COMPLETED,
                VisitStatus.RESCHEDULE_REQUESTED,
            }:
                visit.status = VisitStatus.RESCHEDULE_REQUESTED
                db.commit()
                db.refresh(visit)
        except SQLAlchemyError as exc:
            db.rollback()
            raise DecisionPersistenceError(
                f"Failed to update reschedule status ({type(exc).__name__})."
            ) from exc

        preliminary.assigned_slot_id = visit.slot_id
        preliminary.assigned_technician_id = (
            visit.slot.technician_id if visit.slot is not None else None
        )
        return preliminary

    def _execute_do_not_call(
        self,
        db: Session,
        customer: Customer,
        visit: Visit,
        preliminary: DecisionResult,
    ) -> DecisionResult:
        try:
            if not customer.do_not_call:
                customer.do_not_call = True
                db.commit()
                db.refresh(customer)
        except SQLAlchemyError as exc:
            db.rollback()
            raise DecisionPersistenceError(
                f"Failed to persist do_not_call flag ({type(exc).__name__})."
            ) from exc

        preliminary.assigned_slot_id = visit.slot_id
        preliminary.assigned_technician_id = (
            visit.slot.technician_id if visit.slot is not None else None
        )
        return preliminary

    def _execute_escalation(
        self,
        db: Session,
        visit: Visit,
        preliminary: DecisionResult,
    ) -> DecisionResult:
        # Mark visit ESCALATED for urgent safety hazards while keeping existing slot intact.
        if (
            preliminary.escalation_category == EscalationCategory.URGENT_SAFETY
            and visit.status not in {VisitStatus.CANCELLED, VisitStatus.COMPLETED}
        ):
            try:
                visit.status = VisitStatus.ESCALATED
                db.commit()
                db.refresh(visit)
            except SQLAlchemyError as exc:
                db.rollback()
                raise DecisionPersistenceError(
                    f"Failed to mark visit escalated ({type(exc).__name__})."
                ) from exc

        preliminary.assigned_slot_id = visit.slot_id
        preliminary.assigned_technician_id = (
            visit.slot.technician_id if visit.slot is not None else None
        )
        return preliminary

    def _conflict_escalation(
        self,
        *,
        visit: Visit,
        category: EscalationCategory,
        reason: str,
        trace_id: str | None,
    ) -> DecisionResult:
        escalation = HumanEscalation(
            customer_id=visit.customer_id,
            visit_id=visit.id,
            escalation_category=category,
            urgency_level=UrgencyLevel.MEDIUM,
            reason=reason,
            recommended_human_action=(
                "Resolve scheduling conflict manually and update customer with an available slot."
            ),
            trace_id=trace_id,
        )
        return DecisionResult(
            decision=DecisionType.ESCALATE_TO_HUMAN,
            decision_reason=reason,
            customer_id=visit.customer_id,
            visit_id=visit.id,
            assigned_slot_id=visit.slot_id,
            assigned_technician_id=(
                visit.slot.technician_id if visit.slot is not None else None
            ),
            requires_human=True,
            urgency_level=UrgencyLevel.MEDIUM,
            escalation_category=category,
            human_handoff_reason=reason,
            human_escalation=escalation,
            next_action=DecisionNextAction.ROUTE_TO_HUMAN_QUEUE,
        )

    def _persist_decision_log(
        self,
        *,
        result: DecisionResult,
        decision_input: DecisionInput,
    ) -> tuple[str | None, bool]:
        if not self._log_decisions_to_mongo:
            return None, False

        if result.requires_human and result.human_escalation is not None:
            return self.record_human_escalation(
                result.human_escalation,
                decision=result.decision,
                metadata=result.execution_metadata,
            )

        if result.decision == DecisionType.HOLD_PENDING_NO_ANSWER:
            preserved_status = (
                result.execution_metadata.get("preserved_visit_status")
                or (
                    decision_input.current_visit_status.value
                    if decision_input.current_visit_status is not None
                    else "unknown"
                )
            )
            dedup_key = (
                f"{result.customer_id}:{result.visit_id}:{result.decision.value}:"
                f"{preserved_status}:{result.assigned_slot_id}:{result.replacement_visit_id}"
            )
        else:
            dedup_key = (
                f"{result.customer_id}:{result.visit_id}:{result.decision.value}:"
                f"{result.assigned_slot_id}:{result.replacement_visit_id}"
            )
        try:
            coll = get_agent_decision_logs_collection()
            existing = coll.find_one(
                {
                    "agent_name": "decision_agent",
                    "customer_id": result.customer_id,
                    "visit_id": result.visit_id,
                    "decision_metadata.dedup_key": dedup_key,
                },
                {"_id": 1},
            )
            if existing is not None:
                return str(existing["_id"]), True

            doc = AgentDecisionLogDocument(
                customer_id=result.customer_id,
                visit_id=result.visit_id,
                agent_name="decision_agent",
                decision=result.decision.value,
                reason=result.decision_reason,
                requires_human=result.requires_human,
                urgency_level=result.urgency_level,
                decision_metadata={
                    "dedup_key": dedup_key,
                    "human_review_status": "not_required",
                    "assigned_slot_id": result.assigned_slot_id,
                    "assigned_technician_id": result.assigned_technician_id,
                    "replacement_visit_id": result.replacement_visit_id,
                    "replacement_customer_id": result.replacement_customer_id,
                    "next_action": result.next_action.value,
                    **result.execution_metadata,
                },
                langsmith_trace_id=decision_input.trace_id,
            )
            inserted = coll.insert_one(doc.to_mongo_dict())
            return str(inserted.inserted_id), False
        except PyMongoError as exc:
            logger.warning(
                "MongoDB decision log persistence failed (%s).",
                type(exc).__name__,
            )
            return None, False

    @staticmethod
    def _resolve_service_date(decision_input: DecisionInput, visit: Visit) -> date:
        if decision_input.service_date is not None:
            return decision_input.service_date
        if visit.slot is not None:
            return visit.slot.slot_date
        return (now_ist() + timedelta(days=1)).date()

    @staticmethod
    def _needs_reschedule_alternatives(decision_input: DecisionInput) -> bool:
        if decision_input.accepted_target_slot_id is not None:
            return False
        calling = decision_input.calling_agent_result
        if calling is not None and (
            calling.response_type.value == "rescheduling"
            or calling.requires_reconsideration
        ):
            return True
        label = (decision_input.customer_outcome or "").strip().lower()
        return label in {"reschedule", "reschedule_requested", "rescheduling"}

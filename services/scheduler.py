"""Deterministic, transaction-safe scheduling engine for Shramii Voice AI.

Provides concurrency-safe PostgreSQL slot reservation, release, rescheduling,
waiting-list priority matching/allocation, overlap protection, and structured
daily technician schedule generation in the Asia/Kolkata timezone.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from datetime import date, time, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pymongo.errors import PyMongoError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from agents.config import ShramiiAppConfig, get_app_config
from agents.intent_classifier import (
    current_business_date,
    extract_slot_preference_from_text,
    resolve_weekday_date,
)
from agents.schemas.calling import SlotPreferenceEntities
from agents.schemas.decision import (
    AvailableSlotInfo,
    HumanEscalationEntry,
    ScheduleVisitEntry,
    TechnicianScheduleGroup,
    UnassignedVisitEntry,
)
from database.connection import get_db_session, now_ist
from database.enums import UrgencyLevel, VisitStatus, WaitingListPriority, WaitingListStatus
from database.models import (
    Customer,
    Technician,
    TechnicianSlot,
    Visit,
    WaitingList,
)
from database.mongodb import (
    get_agent_decision_logs_collection,
    unresolved_human_escalation_filter,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain Exceptions
# ---------------------------------------------------------------------------


class SchedulingError(Exception):
    """Base exception for all scheduling engine failures."""


class SlotNotAvailable(SchedulingError):
    """Raised when a target technician slot does not exist or is unavailable."""


class SlotAlreadyBooked(SchedulingError):
    """Raised when a target technician slot is already assigned to a visit."""


class TechnicianUnavailable(SchedulingError):
    """Raised when a technician does not exist or is inactive."""


class VisitNotFound(SchedulingError):
    """Raised when a referenced visit record cannot be found."""


class WaitingListEntryNotFound(SchedulingError):
    """Raised when a referenced waiting-list entry cannot be found."""


class ApplianceMismatch(SchedulingError):
    """Raised when an appliance type does not match technician specialization."""


class SchedulingConflict(SchedulingError):
    """Raised on overlapping slots, invalid transitions, or constraint conflicts."""


class UnrecognizedDateError(SchedulingError, ValueError):
    """Raised when a customer-supplied date expression cannot be validly resolved."""


# ---------------------------------------------------------------------------
# Structured Output Schemas (Pydantic v2)
# ---------------------------------------------------------------------------


class SchedulingResult(BaseModel):
    """Structured outcome of a transactional scheduling operation."""

    model_config = ConfigDict(use_enum_values=True)

    success: bool = True
    action: str
    visit_id: int | None = None
    slot_id: int | None = None
    previous_slot_id: int | None = None
    waiting_list_id: int | None = None
    technician_id: int | None = None
    technician_name: str | None = None
    customer_id: int | None = None
    customer_name: str | None = None
    slot_date: date | None = None
    start_time: time | None = None
    end_time: time | None = None
    visit_status: VisitStatus | None = None
    reason: str


class WaitingListMatchCandidate(BaseModel):
    """Deterministically ranked waiting-list candidate for an open slot."""

    model_config = ConfigDict(use_enum_values=True)

    waiting_list_id: int
    customer_id: int
    customer_name: str
    appliance_type: str
    requested_date: date
    preferred_time_text: str | None = None
    priority: WaitingListPriority
    exact_date_match: bool
    preferred_time_match: bool
    reason: str


class DailyScheduleReport(BaseModel):
    """Complete operational schedule report for a given Asia/Kolkata service date."""

    service_date: date
    technicians: list[TechnicianScheduleGroup] = Field(default_factory=list)
    available_slots: list[AvailableSlotInfo] = Field(default_factory=list)
    unassigned_visits: list[UnassignedVisitEntry] = Field(default_factory=list)
    human_escalations: list[HumanEscalationEntry] = Field(default_factory=list)
    summary_notes: list[str] = Field(default_factory=list)


class SlotPreferenceMatchResult(BaseModel):
    """Result of resolving a natural-language slot preference against PostgreSQL."""

    requested_date: date | None = None
    date_unresolved: bool = False
    has_preference_filter: bool = False
    requested_slot_available: bool = False
    matched_slots: list[AvailableSlotInfo] = Field(default_factory=list)
    alternative_slots: list[AvailableSlotInfo] = Field(default_factory=list)
    preference_summary: str = ""


# ---------------------------------------------------------------------------
# Deterministic Matching Rules & Helpers
# ---------------------------------------------------------------------------

PRIORITY_RANK: dict[WaitingListPriority, int] = {
    WaitingListPriority.URGENT: 0,
    WaitingListPriority.HIGH: 1,
    WaitingListPriority.NORMAL: 2,
    WaitingListPriority.LOW: 3,
}

URGENCY_RANK: dict[str, int] = {
    UrgencyLevel.CRITICAL.value: 0,
    UrgencyLevel.HIGH.value: 1,
    UrgencyLevel.MEDIUM.value: 2,
    UrgencyLevel.LOW.value: 3,
}

RELEASABLE_FINAL_STATUSES: frozenset[VisitStatus] = frozenset(
    {
        VisitStatus.CANCELLED,
        VisitStatus.RESCHEDULE_REQUESTED,
        VisitStatus.WAITING_LIST,
        VisitStatus.ESCALATED,
        VisitStatus.NO_SHOW,
    }
)

INELIGIBLE_RESERVATION_STATUSES: frozenset[VisitStatus] = frozenset(
    {
        VisitStatus.CANCELLED,
        VisitStatus.COMPLETED,
        VisitStatus.NO_SHOW,
    }
)

_APPLIANCE_CATEGORY_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "refrigerator": (
        re.compile(r"\brefrigerators?\b"),
        re.compile(r"\bfridges?\b"),
        re.compile(r"\bfreezers?\b"),
    ),
    "washing_machine": (
        re.compile(r"\bwashing\s+machines?\b"),
        re.compile(r"\bwashers?\b"),
        re.compile(r"\bdryers?\b"),
        re.compile(r"\blaundry\b"),
    ),
    "air_conditioner": (
        re.compile(r"\bair\s+conditioners?\b"),
        re.compile(r"\bair\s+conditioning\b"),
        re.compile(r"\bsplit\s+ac\b"),
        re.compile(r"\bwindow\s+ac\b"),
        re.compile(r"\binverter\s+ac\b"),
        re.compile(r"\bhvac\b"),
        re.compile(r"\bac\b"),
    ),
    "microwave": (
        re.compile(r"\bmicrowaves?\b"),
        re.compile(r"\bovens?\b"),
        re.compile(r"\botg\b"),
    ),
    "general_appliance": (
        re.compile(r"\bgeneral\s+appliances?\b"),
        re.compile(r"\bgeneral\b"),
        re.compile(r"\bwater\s+purifiers?\b"),
        re.compile(r"\bro\s+water\b"),
        re.compile(r"\bro\b"),
        re.compile(r"\bgeysers?\b"),
        re.compile(r"\bwater\s+heaters?\b"),
        re.compile(r"\bchimneys?\b"),
        re.compile(r"\bdishwashers?\b"),
        re.compile(r"\binduction\b"),
        re.compile(r"\bmixers?\b"),
    ),
}

_SPECIFIC_CATEGORIES: frozenset[str] = frozenset(
    {"refrigerator", "washing_machine", "air_conditioner", "microwave"}
)


def _extract_appliance_categories(text_value: str) -> set[str]:
    """Classify an appliance or specialization string into canonical categories."""
    normalized = text_value.strip().lower()
    if not normalized:
        return set()
    matched: set[str] = set()
    for category, patterns in _APPLIANCE_CATEGORY_PATTERNS.items():
        if any(pattern.search(normalized) for pattern in patterns):
            matched.add(category)
    return matched


def is_appliance_compatible(appliance_type: str, specialization: str) -> bool:
    """Deterministically verify whether a technician specialization covers an appliance."""
    appliance_cats = _extract_appliance_categories(appliance_type)
    spec_cats = _extract_appliance_categories(specialization)

    specific_appliance_cats = appliance_cats & _SPECIFIC_CATEGORIES
    if specific_appliance_cats:
        return bool(specific_appliance_cats & spec_cats)

    if appliance_cats:
        return bool(appliance_cats & spec_cats)

    # Fallback for uncategorized appliances: match general technicians or direct word overlap.
    if "general_appliance" in spec_cats:
        return True
    appliance_tokens = set(re.findall(r"[a-z]{3,}", appliance_type.lower()))
    spec_tokens = set(re.findall(r"[a-z]{3,}", specialization.lower()))
    return bool(appliance_tokens & spec_tokens)


def _parse_hhmm(raw: str | None) -> time | None:
    """Parse a 24-hour 'HH:MM' string into a `datetime.time` safely."""
    if not raw or not raw.strip():
        return None
    match = re.match(r"^(\d{1,2}):(\d{2})$", raw.strip())
    if not match:
        return None
    hour, minute = int(match.group(1)), int(match.group(2))
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return time(hour, minute)
    return None


def resolve_requested_date(
    slot_preference: SlotPreferenceEntities | None,
    *,
    fallback_date: date | None = None,
    reference_date: date | None = None,
) -> date:
    """Resolve a customer's relative/weekday/explicit date preference in business timezone.

    Raises `UnrecognizedDateError` when the customer supplied an explicit or relative
    date cue that cannot be parsed into a valid calendar date, rather than silently
    mapping an unrecognized date back onto `fallback_date`.
    """
    today_ist = current_business_date(get_app_config(), reference_date=reference_date)
    default_date = fallback_date if fallback_date is not None else (today_ist + timedelta(days=1))

    if slot_preference is None:
        return default_date

    if slot_preference.explicit_date_iso:
        raw_iso = slot_preference.explicit_date_iso.strip()
        try:
            return date.fromisoformat(raw_iso)
        except ValueError as exc:
            raise UnrecognizedDateError(
                f"Invalid explicit_date_iso '{raw_iso}'; cannot resolve requested date."
            ) from exc

    rel = (slot_preference.relative_date or "").strip().lower()
    if not rel:
        return default_date
    if rel == "today":
        return today_ist
    if rel == "tomorrow":
        return today_ist + timedelta(days=1)
    if rel == "day_after_tomorrow":
        return today_ist + timedelta(days=2)

    resolved_weekday = resolve_weekday_date(rel, today_ist)
    if resolved_weekday is not None:
        return resolved_weekday

    raise UnrecognizedDateError(
        f"Unrecognized date preference '{slot_preference.relative_date}'; "
        "refusing to map to the original appointment date."
    )


def slot_matches_preference(
    slot_start: time,
    slot_end: time,
    slot_preference: SlotPreferenceEntities | None,
    *,
    config: ShramiiAppConfig | None = None,
) -> bool:
    """Evaluate whether a concrete `[slot_start, slot_end)` window satisfies `slot_preference`."""
    if slot_preference is None:
        return True

    cfg = config or get_app_config()
    morning_end = time(cfg.morning_end_hour, 0)
    afternoon_end = time(cfg.afternoon_end_hour, 0)
    evening_start = time(cfg.evening_start_hour, 0)

    exact_t = _parse_hhmm(slot_preference.exact_time_24h)
    if exact_t is not None:
        # Exact clock-time requests must match the appointment start time so a
        # different start time (e.g. 10:30) is never misrepresented as 11:00.
        if slot_start != exact_t:
            return False

    after_t = _parse_hhmm(slot_preference.after_time_24h)
    if after_t is not None:
        if slot_start < after_t:
            return False

    before_t = _parse_hhmm(slot_preference.before_time_24h)
    if before_t is not None:
        if slot_end > before_t:
            return False

    bucket = (slot_preference.time_of_day or "").strip().lower()
    has_clock_constraint = any(t is not None for t in (exact_t, after_t, before_t))
    if not has_clock_constraint:
        if bucket == "morning" and not (slot_start < morning_end):
            return False
        if bucket == "afternoon" and not (morning_end <= slot_start < afternoon_end):
            return False
        if bucket == "evening" and not (slot_start >= evening_start):
            return False

    return True


def _preferred_time_matches_slot(preferred_time_text: str | None, slot: TechnicianSlot) -> bool:
    """Deterministically evaluate whether a slot matches a customer's preferred time text."""
    if not preferred_time_text or not preferred_time_text.strip():
        return True

    text_lower = preferred_time_text.lower()
    if any(token in text_lower for token in ("flexible", "any time", "anytime", "any slot")):
        return True

    parsed = extract_slot_preference_from_text(preferred_time_text)
    if parsed is not None and (
        parsed.exact_time_24h
        or parsed.after_time_24h
        or parsed.before_time_24h
        or parsed.time_of_day
    ):
        return slot_matches_preference(slot.start_time, slot.end_time, parsed)

    return True


def _format_window(start_t: time, end_t: time) -> str:
    """Format a slot window cleanly as HH:MM-HH:MM IST."""
    return f"{start_t.strftime('%H:%M')}-{end_t.strftime('%H:%M')} IST"


@contextmanager
def _session_scope(session: Session | None) -> Generator[Session, None, None]:
    """Use caller-provided session or manage a fresh PostgreSQL session."""
    if session is not None:
        yield session
        return
    with get_db_session() as managed:
        yield managed


def _translate_integrity_error(exc: IntegrityError) -> SchedulingError:
    """Translate PostgreSQL IntegrityError into a clear domain exception."""
    sqlstate = getattr(exc.orig, "sqlstate", None)
    diag = getattr(exc.orig, "diag", None)
    constraint_name = getattr(diag, "constraint_name", None) or ""
    message = f"{constraint_name} {exc}".lower()

    if "uq_visits_slot_id" in message:
        return SlotAlreadyBooked(
            "Slot is already assigned to another visit (enforced by uq_visits_slot_id)."
        )
    if sqlstate == "23P01" or "excl_technician_slots_no_overlap" in message:
        return SchedulingConflict(
            "Technician already has an overlapping time slot on this date "
            "(enforced by excl_technician_slots_no_overlap)."
        )
    if "uq_technician_slots_tech_date_start" in message:
        return SchedulingConflict(
            "Technician already has a slot starting at this exact date and time."
        )
    if "ck_technician_slots_end_after_start" in message:
        return SchedulingConflict("Slot end_time must be strictly later than start_time.")
    return SchedulingConflict(
        f"Database scheduling constraint violation: {constraint_name or sqlstate}"
    )


def _check_slot_overlap_in_tx(
    session: Session,
    *,
    technician_id: int,
    slot_date: date,
    start_time: time,
    end_time: time,
    exclude_slot_id: int | None = None,
    booked_only: bool = False,
) -> TechnicianSlot | None:
    """Check half-open [start_time, end_time) overlap for a technician on slot_date."""
    stmt = select(TechnicianSlot).where(
        TechnicianSlot.technician_id == technician_id,
        TechnicianSlot.slot_date == slot_date,
        TechnicianSlot.start_time < end_time,
        TechnicianSlot.end_time > start_time,
    )
    if exclude_slot_id is not None:
        stmt = stmt.where(TechnicianSlot.id != exclude_slot_id)
    if booked_only:
        stmt = stmt.join(Visit, Visit.slot_id == TechnicianSlot.id)
    return session.execute(stmt.limit(1)).scalar_one_or_none()


def _visit_status_reason(visit: Visit) -> str:
    """Generate a concise one-line status explanation for schedule reports."""
    status_messages: dict[VisitStatus, str] = {
        VisitStatus.PENDING_CONFIRMATION: "Booked slot awaiting customer confirmation.",
        VisitStatus.CONFIRMED: "Customer confirmed scheduled visit.",
        VisitStatus.RESCHEDULE_REQUESTED: "Customer requested rescheduling; awaiting new slot.",
        VisitStatus.RESCHEDULED: "Visit rescheduled to updated technician slot.",
        VisitStatus.CANCELLED: "Visit cancelled and slot released; historical record preserved.",
        VisitStatus.WAITING_LIST: "Customer on waiting list pending open technician slot.",
        VisitStatus.IN_PROGRESS: "Technician visit currently in progress.",
        VisitStatus.COMPLETED: "Repair visit completed.",
        VisitStatus.NO_SHOW: "Customer unavailable during scheduled window; slot released.",
        VisitStatus.ESCALATED: "Escalated for human operator review.",
    }
    return status_messages.get(visit.status, f"Visit status: {visit.status.value}.")


# ---------------------------------------------------------------------------
# A. Find Available Slots
# ---------------------------------------------------------------------------


def find_available_slots(
    service_date: date,
    appliance_type: str | None = None,
    *,
    session: Session | None = None,
) -> list[AvailableSlotInfo]:
    """Find available slots for active technicians on `service_date` in chronological order."""
    with _session_scope(session) as db:
        stmt = (
            select(TechnicianSlot, Technician)
            .join(Technician, TechnicianSlot.technician_id == Technician.id)
            .outerjoin(Visit, Visit.slot_id == TechnicianSlot.id)
            .where(
                TechnicianSlot.slot_date == service_date,
                TechnicianSlot.is_available.is_(True),
                Technician.is_active.is_(True),
                Visit.id.is_(None),
            )
            .order_by(
                TechnicianSlot.slot_date.asc(),
                TechnicianSlot.start_time.asc(),
                TechnicianSlot.end_time.asc(),
                TechnicianSlot.id.asc(),
            )
        )
        rows = db.execute(stmt).all()

        results: list[AvailableSlotInfo] = []
        for slot, technician in rows:
            if appliance_type and not is_appliance_compatible(
                appliance_type, technician.specialization
            ):
                continue
            results.append(
                AvailableSlotInfo(
                    slot_id=slot.id,
                    technician_id=technician.id,
                    technician_name=technician.full_name,
                    specialization=technician.specialization,
                    slot_date=slot.slot_date,
                    start_time=slot.start_time,
                    end_time=slot.end_time,
                    is_available=slot.is_available,
                )
            )
        return results


def match_available_slots_for_preference(
    service_date: date,
    appliance_type: str | None,
    slot_preference: SlotPreferenceEntities | None,
    *,
    exclude_slot_id: int | None = None,
    reference_date: date | None = None,
    session: Session | None = None,
) -> SlotPreferenceMatchResult:
    """Resolve a customer's slot preference against live PostgreSQL availability.

    Strictly searches the resolved requested date — never falls back silently to
    the original visit date when an explicitly requested date (such as 'tomorrow'
    or an ISO date) has zero compatible available slots.
    """
    try:
        target_date = resolve_requested_date(
            slot_preference,
            fallback_date=service_date,
            reference_date=reference_date,
        )
    except UnrecognizedDateError:
        return SlotPreferenceMatchResult(
            requested_date=None,
            date_unresolved=True,
            has_preference_filter=True,
            requested_slot_available=False,
            matched_slots=[],
            alternative_slots=[],
            preference_summary=(
                slot_preference.raw_time_expression
                if slot_preference and slot_preference.raw_time_expression
                else "unrecognized date"
            ),
        )

    all_open = [
        slot
        for slot in find_available_slots(
            target_date,
            appliance_type=appliance_type,
            session=session,
        )
        if exclude_slot_id is None or slot.slot_id != exclude_slot_id
    ]

    has_time_filter = bool(
        slot_preference is not None
        and (
            slot_preference.exact_time_24h
            or slot_preference.after_time_24h
            or slot_preference.before_time_24h
            or slot_preference.time_of_day
        )
    )

    if not has_time_filter:
        return SlotPreferenceMatchResult(
            requested_date=target_date,
            has_preference_filter=False,
            requested_slot_available=bool(all_open),
            matched_slots=all_open,
            alternative_slots=[],
            preference_summary=(
                slot_preference.raw_time_expression
                if slot_preference and slot_preference.raw_time_expression
                else str(target_date)
            ),
        )

    matched = [
        slot
        for slot in all_open
        if slot_matches_preference(slot.start_time, slot.end_time, slot_preference)
    ]
    alternatives = [slot for slot in all_open if slot not in matched]

    return SlotPreferenceMatchResult(
        requested_date=target_date,
        has_preference_filter=True,
        requested_slot_available=bool(matched),
        matched_slots=matched,
        alternative_slots=alternatives,
        preference_summary=(
            slot_preference.raw_time_expression
            if slot_preference and slot_preference.raw_time_expression
            else str(target_date)
        ),
    )


# ---------------------------------------------------------------------------
# Concurrency-Safe Slot Creation (with GiST + Row-Lock Overlap Protection)
# ---------------------------------------------------------------------------


def create_technician_slot(
    technician_id: int,
    slot_date: date,
    start_time: time,
    end_time: time,
    *,
    is_available: bool = True,
    session: Session | None = None,
) -> TechnicianSlot:
    """Create a technician slot safely, rejecting invalid or overlapping intervals."""
    if end_time <= start_time:
        raise SchedulingConflict("Slot end_time must be strictly later than start_time.")

    with _session_scope(session) as db:
        try:
            technician = db.execute(
                select(Technician)
                .where(Technician.id == technician_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if technician is None:
                raise TechnicianUnavailable(f"Technician {technician_id} does not exist.")
            if not technician.is_active:
                raise TechnicianUnavailable(
                    f"Technician {technician.full_name} (id={technician.id}) is inactive."
                )

            overlapping = _check_slot_overlap_in_tx(
                db,
                technician_id=technician.id,
                slot_date=slot_date,
                start_time=start_time,
                end_time=end_time,
            )
            if overlapping is not None:
                raise SchedulingConflict(
                    f"Requested window {_format_window(start_time, end_time)} overlaps "
                    f"existing slot #{overlapping.id} "
                    f"({_format_window(overlapping.start_time, overlapping.end_time)}) "
                    f"for technician {technician.full_name}."
                )

            slot = TechnicianSlot(
                technician_id=technician.id,
                slot_date=slot_date,
                start_time=start_time,
                end_time=end_time,
                is_available=is_available,
            )
            db.add(slot)
            db.commit()
            db.refresh(slot)
            return slot
        except IntegrityError as exc:
            db.rollback()
            raise _translate_integrity_error(exc) from exc
        except SchedulingError:
            db.rollback()
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Unexpected database error during slot creation: %s", type(exc).__name__)
            raise SchedulingConflict(f"Failed to create slot: {type(exc).__name__}") from exc


# ---------------------------------------------------------------------------
# B. Reserve a Technician Slot
# ---------------------------------------------------------------------------


def reserve_slot(
    visit_id: int,
    slot_id: int,
    *,
    new_status: VisitStatus | None = None,
    check_appliance_compatibility: bool = True,
    allow_past_slots: bool = False,
    session: Session | None = None,
) -> SchedulingResult:
    """Atomically reserve an available technician slot for a visit using SELECT FOR UPDATE."""
    with _session_scope(session) as db:
        try:
            # Canonical lock order: Visit -> TechnicianSlot -> Technician
            visit = db.execute(
                select(Visit)
                .where(Visit.id == visit_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if visit is None:
                raise VisitNotFound(f"Visit {visit_id} was not found.")

            if visit.status in INELIGIBLE_RESERVATION_STATUSES:
                raise SchedulingConflict(
                    f"Visit {visit.id} with status '{visit.status.value}' is not eligible "
                    "for slot reservation."
                )
            if visit.slot_id is not None and visit.slot_id != slot_id:
                raise SchedulingConflict(
                    f"Visit {visit.id} is already assigned to slot {visit.slot_id}; "
                    "use reschedule_visit to change slots."
                )

            slot = db.execute(
                select(TechnicianSlot)
                .where(TechnicianSlot.id == slot_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if slot is None:
                raise SlotNotAvailable(f"Slot {slot_id} does not exist.")

            technician = db.execute(
                select(Technician)
                .where(Technician.id == slot.technician_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if technician is None or not technician.is_active:
                raise TechnicianUnavailable(
                    f"Technician for slot {slot.id} is inactive or unavailable."
                )

            existing_holder = db.execute(
                select(Visit).where(Visit.slot_id == slot.id)
            ).scalar_one_or_none()
            if existing_holder is not None:
                raise SlotAlreadyBooked(
                    f"Slot {slot.id} is already booked by visit {existing_holder.id}."
                )

            if not slot.is_available:
                raise SlotNotAvailable(f"Slot {slot.id} is marked unavailable.")

            if not allow_past_slots and slot.end_datetime_ist <= now_ist():
                raise SchedulingConflict(
                    f"Slot {slot.id} ({slot.slot_date} "
                    f"{_format_window(slot.start_time, slot.end_time)}) is in the past."
                )

            if check_appliance_compatibility and not is_appliance_compatible(
                visit.appliance_type, technician.specialization
            ):
                raise ApplianceMismatch(
                    f"Technician {technician.full_name} ({technician.specialization}) "
                    f"cannot service '{visit.appliance_type}'."
                )

            overlapping = _check_slot_overlap_in_tx(
                db,
                technician_id=technician.id,
                slot_date=slot.slot_date,
                start_time=slot.start_time,
                end_time=slot.end_time,
                exclude_slot_id=slot.id,
                booked_only=True,
            )
            if overlapping is not None:
                raise SchedulingConflict(
                    f"Slot {slot.id} overlaps an already booked slot #{overlapping.id} "
                    f"for technician {technician.full_name}."
                )

            customer = db.get(Customer, visit.customer_id)
            visit.slot_id = slot.id
            slot.is_available = False
            if new_status is not None:
                visit.status = new_status
            elif visit.status == VisitStatus.WAITING_LIST:
                visit.status = VisitStatus.PENDING_CONFIRMATION

            db.commit()

            reason = (
                f"Reserved {_format_window(slot.start_time, slot.end_time)} on {slot.slot_date} "
                f"with {technician.full_name} for visit #{visit.id}."
            )
            return SchedulingResult(
                action="reserve_slot",
                visit_id=visit.id,
                slot_id=slot.id,
                technician_id=technician.id,
                technician_name=technician.full_name,
                customer_id=visit.customer_id,
                customer_name=customer.full_name if customer else None,
                slot_date=slot.slot_date,
                start_time=slot.start_time,
                end_time=slot.end_time,
                visit_status=visit.status,
                reason=reason,
            )
        except IntegrityError as exc:
            db.rollback()
            raise _translate_integrity_error(exc) from exc
        except SchedulingError:
            db.rollback()
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Unexpected database error during reserve_slot: %s", type(exc).__name__)
            raise SchedulingConflict(f"Slot reservation failed: {type(exc).__name__}") from exc


# ---------------------------------------------------------------------------
# C. Release a Technician Slot
# ---------------------------------------------------------------------------


def release_slot(
    visit_id: int,
    final_status: VisitStatus = VisitStatus.CANCELLED,
    *,
    session: Session | None = None,
) -> SchedulingResult:
    """Atomically release a visit's slot while preserving visit and call history."""
    if final_status not in RELEASABLE_FINAL_STATUSES:
        raise SchedulingConflict(
            f"Status '{final_status.value}' is not a valid final status when releasing a slot."
        )

    with _session_scope(session) as db:
        try:
            visit = db.execute(
                select(Visit)
                .where(Visit.id == visit_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if visit is None:
                raise VisitNotFound(f"Visit {visit_id} was not found.")

            previous_slot_id = visit.slot_id
            released_slot: TechnicianSlot | None = None
            technician: Technician | None = None

            if previous_slot_id is not None:
                released_slot = db.execute(
                    select(TechnicianSlot)
                    .where(TechnicianSlot.id == previous_slot_id)
                    .with_for_update()
                    .execution_options(populate_existing=True)
                ).scalar_one_or_none()

                visit.slot_id = None
                if released_slot is not None:
                    released_slot.is_available = True
                    technician = db.get(Technician, released_slot.technician_id)

            visit.status = final_status
            customer = db.get(Customer, visit.customer_id)
            db.commit()

            if released_slot is not None:
                reason = (
                    f"Released slot #{released_slot.id} "
                    f"({_format_window(released_slot.start_time, released_slot.end_time)} on "
                    f"{released_slot.slot_date}) from visit #{visit.id} "
                    f"and marked visit '{final_status.value}'."
                )
            else:
                reason = (
                    f"Visit #{visit.id} had no assigned slot; "
                    f"updated status to '{final_status.value}'."
                )

            return SchedulingResult(
                action="release_slot",
                visit_id=visit.id,
                slot_id=None,
                previous_slot_id=previous_slot_id,
                technician_id=technician.id if technician else None,
                technician_name=technician.full_name if technician else None,
                customer_id=visit.customer_id,
                customer_name=customer.full_name if customer else None,
                slot_date=released_slot.slot_date if released_slot else None,
                start_time=released_slot.start_time if released_slot else None,
                end_time=released_slot.end_time if released_slot else None,
                visit_status=visit.status,
                reason=reason,
            )
        except IntegrityError as exc:
            db.rollback()
            raise _translate_integrity_error(exc) from exc
        except SchedulingError:
            db.rollback()
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Unexpected database error during release_slot: %s", type(exc).__name__)
            raise SchedulingConflict(f"Slot release failed: {type(exc).__name__}") from exc


# ---------------------------------------------------------------------------
# D. Reschedule a Visit
# ---------------------------------------------------------------------------


def reschedule_visit(
    visit_id: int,
    target_slot_id: int,
    *,
    new_status: VisitStatus = VisitStatus.RESCHEDULED,
    check_appliance_compatibility: bool = True,
    allow_past_slots: bool = False,
    session: Session | None = None,
) -> SchedulingResult:
    """Atomically move a visit from its current slot to a new slot with deadlock-safe locks."""
    with _session_scope(session) as db:
        try:
            # Step 1: Lock visit first (canonical hierarchy).
            visit = db.execute(
                select(Visit)
                .where(Visit.id == visit_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if visit is None:
                raise VisitNotFound(f"Visit {visit_id} was not found.")

            if visit.status in INELIGIBLE_RESERVATION_STATUSES:
                raise SchedulingConflict(
                    f"Visit {visit.id} with status '{visit.status.value}' cannot be rescheduled."
                )

            previous_slot_id = visit.slot_id
            if previous_slot_id == target_slot_id:
                raise SchedulingConflict(
                    f"Visit {visit.id} is already scheduled in slot {target_slot_id}."
                )

            # Step 2: Lock old and new slots together in deterministic ascending ID order.
            slot_ids_to_lock = sorted(
                sid for sid in (previous_slot_id, target_slot_id) if sid is not None
            )
            locked_slots_list = db.execute(
                select(TechnicianSlot)
                .where(TechnicianSlot.id.in_(slot_ids_to_lock))
                .order_by(TechnicianSlot.id.asc())
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalars().all()
            locked_slots = {slot.id: slot for slot in locked_slots_list}

            target_slot = locked_slots.get(target_slot_id)
            if target_slot is None:
                raise SlotNotAvailable(f"Target slot {target_slot_id} does not exist.")

            old_slot = locked_slots.get(previous_slot_id) if previous_slot_id is not None else None

            # Step 3: Lock involved technicians in deterministic ascending ID order.
            tech_ids_to_lock = sorted(
                {s.technician_id for s in (old_slot, target_slot) if s is not None}
            )
            locked_techs_list = db.execute(
                select(Technician)
                .where(Technician.id.in_(tech_ids_to_lock))
                .order_by(Technician.id.asc())
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalars().all()
            locked_techs = {tech.id: tech for tech in locked_techs_list}

            target_tech = locked_techs.get(target_slot.technician_id)
            if target_tech is None or not target_tech.is_active:
                raise TechnicianUnavailable(
                    f"Technician for target slot {target_slot.id} is inactive or unavailable."
                )

            existing_holder = db.execute(
                select(Visit).where(Visit.slot_id == target_slot.id)
            ).scalar_one_or_none()
            if existing_holder is not None:
                raise SlotAlreadyBooked(
                    f"Target slot {target_slot.id} is already booked by visit {existing_holder.id}."
                )

            if not target_slot.is_available:
                raise SlotNotAvailable(f"Target slot {target_slot.id} is marked unavailable.")

            if target_slot.end_time <= target_slot.start_time:
                raise SchedulingConflict(
                    f"Target slot {target_slot.id} has invalid time range."
                )

            if not allow_past_slots and target_slot.end_datetime_ist <= now_ist():
                raise SchedulingConflict(
                    f"Target slot {target_slot.id} on {target_slot.slot_date} is in the past."
                )

            if check_appliance_compatibility and not is_appliance_compatible(
                visit.appliance_type, target_tech.specialization
            ):
                raise ApplianceMismatch(
                    f"Technician {target_tech.full_name} ({target_tech.specialization}) "
                    f"cannot service '{visit.appliance_type}'."
                )

            overlapping = _check_slot_overlap_in_tx(
                db,
                technician_id=target_tech.id,
                slot_date=target_slot.slot_date,
                start_time=target_slot.start_time,
                end_time=target_slot.end_time,
                exclude_slot_id=target_slot.id,
                booked_only=True,
            )
            if overlapping is not None:
                raise SchedulingConflict(
                    f"Target slot {target_slot.id} overlaps booked slot #{overlapping.id}."
                )

            # Step 4: Release old slot and assign new slot atomically.
            if old_slot is not None:
                visit.slot_id = None
                old_slot.is_available = True
                db.flush()

            visit.slot_id = target_slot.id
            target_slot.is_available = False
            visit.status = new_status
            customer = db.get(Customer, visit.customer_id)
            db.commit()

            reason = (
                f"Rescheduled visit #{visit.id} from slot #{previous_slot_id} to "
                f"slot #{target_slot.id} ({target_slot.slot_date} "
                f"{_format_window(target_slot.start_time, target_slot.end_time)}) "
                f"with {target_tech.full_name}."
            )
            return SchedulingResult(
                action="reschedule_visit",
                visit_id=visit.id,
                slot_id=target_slot.id,
                previous_slot_id=previous_slot_id,
                technician_id=target_tech.id,
                technician_name=target_tech.full_name,
                customer_id=visit.customer_id,
                customer_name=customer.full_name if customer else None,
                slot_date=target_slot.slot_date,
                start_time=target_slot.start_time,
                end_time=target_slot.end_time,
                visit_status=visit.status,
                reason=reason,
            )
        except IntegrityError as exc:
            db.rollback()
            raise _translate_integrity_error(exc) from exc
        except SchedulingError:
            db.rollback()
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error(
                "Unexpected database error during reschedule_visit: %s",
                type(exc).__name__,
            )
            raise SchedulingConflict(f"Rescheduling failed: {type(exc).__name__}") from exc


# ---------------------------------------------------------------------------
# E. Waiting-List Priority Matching & Allocation
# ---------------------------------------------------------------------------


def find_matching_waiting_list_candidates(
    slot_id: int,
    *,
    same_date_only: bool = False,
    session: Session | None = None,
) -> list[WaitingListMatchCandidate]:
    """Return waiting-list entries deterministically ranked for an available slot.

    Ranking order:
    1. Priority tier (`urgent` > `high` > `normal` > `low`)
    2. Exact requested date match (`requested_date == slot.slot_date`)
    3. Preferred time window match
    4. Earlier requested date, then earlier creation timestamp (FIFO), then ID
    """
    with _session_scope(session) as db:
        slot = db.get(TechnicianSlot, slot_id)
        if slot is None:
            raise SlotNotAvailable(f"Slot {slot_id} does not exist.")

        technician = db.get(Technician, slot.technician_id)
        if technician is None or not technician.is_active:
            raise TechnicianUnavailable(
                f"Technician for slot {slot.id} is inactive or unavailable."
            )

        stmt = (
            select(WaitingList, Customer)
            .join(Customer, WaitingList.customer_id == Customer.id)
            .where(
                WaitingList.status == WaitingListStatus.WAITING,
                Customer.do_not_call.is_(False),
            )
        )
        if same_date_only:
            stmt = stmt.where(WaitingList.requested_date == slot.slot_date)
        rows = db.execute(stmt).all()

        eligible: list[tuple[tuple[Any, ...], WaitingListMatchCandidate]] = []
        for entry, customer in rows:
            if not is_appliance_compatible(entry.appliance_type, technician.specialization):
                continue

            exact_date = entry.requested_date == slot.slot_date
            date_distance = abs((entry.requested_date - slot.slot_date).days)
            time_match = _preferred_time_matches_slot(entry.preferred_time_text, slot)
            priority_rank = PRIORITY_RANK.get(entry.priority, 99)

            sort_key = (
                priority_rank,
                0 if exact_date else 1,
                date_distance,
                0 if time_match else 1,
                entry.requested_date,
                entry.created_at,
                entry.id,
            )

            match_notes = [
                f"priority={entry.priority.value}",
                f"appliance='{entry.appliance_type}' matches '{technician.specialization}'",
                "exact date match" if exact_date else f"requested {entry.requested_date}",
                "preferred time matched" if time_match else "alternate time window",
            ]
            candidate = WaitingListMatchCandidate(
                waiting_list_id=entry.id,
                customer_id=customer.id,
                customer_name=customer.full_name,
                appliance_type=entry.appliance_type,
                requested_date=entry.requested_date,
                preferred_time_text=entry.preferred_time_text,
                priority=entry.priority,
                exact_date_match=exact_date,
                preferred_time_match=time_match,
                reason=f"Eligible waiting-list match ({', '.join(match_notes)}).",
            )
            eligible.append((sort_key, candidate))

        eligible.sort(key=lambda item: item[0])
        return [candidate for _, candidate in eligible]


def allocate_waiting_list_slot(
    waiting_list_id: int,
    slot_id: int,
    *,
    service_address: str | None = None,
    address_landmark: str | None = None,
    visit_status: VisitStatus = VisitStatus.PENDING_CONFIRMATION,
    session: Session | None = None,
) -> SchedulingResult:
    """Atomically allocate an available slot to a waiting-list entry as a NEW visit.

    Preserves any previously cancelled customer's historical visit untouched.
    Marks the waiting-list entry as `WaitingListStatus.ASSIGNED`.
    """
    with _session_scope(session) as db:
        try:
            # Canonical lock order: WaitingList -> TechnicianSlot -> Technician
            entry = db.execute(
                select(WaitingList)
                .where(WaitingList.id == waiting_list_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if entry is None:
                raise WaitingListEntryNotFound(
                    f"Waiting-list entry {waiting_list_id} was not found."
                )

            if entry.status != WaitingListStatus.WAITING:
                raise SchedulingConflict(
                    f"Waiting-list entry {entry.id} has status '{entry.status.value}' "
                    "and is no longer waiting."
                )

            slot = db.execute(
                select(TechnicianSlot)
                .where(TechnicianSlot.id == slot_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if slot is None:
                raise SlotNotAvailable(f"Slot {slot_id} does not exist.")

            technician = db.execute(
                select(Technician)
                .where(Technician.id == slot.technician_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if technician is None or not technician.is_active:
                raise TechnicianUnavailable(
                    f"Technician for slot {slot.id} is inactive or unavailable."
                )

            existing_holder = db.execute(
                select(Visit).where(Visit.slot_id == slot.id)
            ).scalar_one_or_none()
            if existing_holder is not None:
                raise SlotAlreadyBooked(
                    f"Slot {slot.id} is already booked by visit {existing_holder.id}."
                )

            if not slot.is_available:
                raise SlotNotAvailable(f"Slot {slot.id} is marked unavailable.")

            if not is_appliance_compatible(entry.appliance_type, technician.specialization):
                raise ApplianceMismatch(
                    f"Technician {technician.full_name} ({technician.specialization}) "
                    f"is not specialized for '{entry.appliance_type}'."
                )

            customer = db.get(Customer, entry.customer_id)
            resolved_address = service_address
            resolved_landmark = address_landmark
            if not resolved_address:
                prior_visit = db.execute(
                    select(Visit)
                    .where(Visit.customer_id == entry.customer_id)
                    .order_by(Visit.created_at.desc())
                    .limit(1)
                ).scalar_one_or_none()
                if prior_visit is not None:
                    resolved_address = prior_visit.service_address
                    if resolved_landmark is None:
                        resolved_landmark = prior_visit.address_landmark
                else:
                    resolved_address = "Service address pending confirmation with customer"

            new_visit = Visit(
                customer_id=entry.customer_id,
                slot_id=slot.id,
                appliance_type=entry.appliance_type,
                problem_description=entry.issue_description,
                service_address=resolved_address,
                address_landmark=resolved_landmark,
                preferred_time_text=entry.preferred_time_text,
                status=visit_status,
            )
            db.add(new_visit)
            slot.is_available = False
            entry.status = WaitingListStatus.ASSIGNED
            db.commit()
            db.refresh(new_visit)

            customer_name = customer.full_name if customer else f"Customer #{entry.customer_id}"
            reason = (
                f"Allocated slot #{slot.id} ({slot.slot_date} "
                f"{_format_window(slot.start_time, slot.end_time)}) with {technician.full_name} "
                f"to {entry.priority.value}-priority waiting-list customer {customer_name} "
                f"as new visit #{new_visit.id}."
            )
            return SchedulingResult(
                action="allocate_waiting_list",
                visit_id=new_visit.id,
                slot_id=slot.id,
                waiting_list_id=entry.id,
                technician_id=technician.id,
                technician_name=technician.full_name,
                customer_id=entry.customer_id,
                customer_name=customer_name,
                slot_date=slot.slot_date,
                start_time=slot.start_time,
                end_time=slot.end_time,
                visit_status=new_visit.status,
                reason=reason,
            )
        except IntegrityError as exc:
            db.rollback()
            raise _translate_integrity_error(exc) from exc
        except SchedulingError:
            db.rollback()
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error(
                "Unexpected database error during allocate_waiting_list_slot: %s",
                type(exc).__name__,
            )
            raise SchedulingConflict(
                f"Waiting-list slot allocation failed: {type(exc).__name__}"
            ) from exc


def allocate_best_waiting_list_customer(
    slot_id: int,
    *,
    service_address: str | None = None,
    address_landmark: str | None = None,
    visit_status: VisitStatus = VisitStatus.PENDING_CONFIRMATION,
    session: Session | None = None,
) -> SchedulingResult | None:
    """Deterministically select the highest-priority compatible waiting-list entry and book it."""
    candidates = find_matching_waiting_list_candidates(slot_id, session=session)
    if not candidates:
        return None

    top_candidate = candidates[0]
    return allocate_waiting_list_slot(
        waiting_list_id=top_candidate.waiting_list_id,
        slot_id=slot_id,
        service_address=service_address,
        address_landmark=address_landmark,
        visit_status=visit_status,
        session=session,
    )


# ---------------------------------------------------------------------------
# Build Technician Schedule
# ---------------------------------------------------------------------------


def _fetch_mongo_escalations(visit_ids: set[int]) -> list[HumanEscalationEntry]:
    """Fetch unresolved human-escalation decision logs from MongoDB safely."""
    try:
        coll = get_agent_decision_logs_collection()
        extra: dict[str, Any] | None = None
        if visit_ids:
            extra = {
                "$or": [
                    {"visit_id": {"$in": list(visit_ids)}},
                    {"visit_id": None},
                ],
            }
        query = unresolved_human_escalation_filter(extra)
        docs = list(coll.find(query).sort("timestamp", -1).limit(50))
        entries: list[HumanEscalationEntry] = []
        for doc in docs:
            entries.append(
                HumanEscalationEntry(
                    source="mongodb_decision_log",
                    customer_id=int(doc["customer_id"]),
                    visit_id=doc.get("visit_id"),
                    agent_name=doc.get("agent_name"),
                    decision=str(doc.get("decision", "escalate")),
                    reason=str(doc.get("reason", "Flagged for human intervention.")),
                    urgency_level=str(doc.get("urgency_level", UrgencyLevel.MEDIUM.value)),
                    timestamp=doc.get("timestamp"),
                )
            )
        return entries
    except PyMongoError as exc:
        logger.warning("Could not query MongoDB escalations: %s", type(exc).__name__)
        return []


def build_technician_schedule(
    service_date: date | None = None,
    *,
    include_mongo_escalations: bool = True,
    session: Session | None = None,
) -> DailyScheduleReport:
    """Build a structured technician-grouped schedule for `service_date` (default: tomorrow IST)."""
    target_date = (
        service_date if service_date is not None else (now_ist() + timedelta(days=1)).date()
    )

    with _session_scope(session) as db:
        technicians = db.execute(
            select(Technician).order_by(Technician.id.asc())
        ).scalars().all()

        slots = db.execute(
            select(TechnicianSlot)
            .options(
                selectinload(TechnicianSlot.visit).selectinload(Visit.customer),
                selectinload(TechnicianSlot.technician),
            )
            .where(TechnicianSlot.slot_date == target_date)
            .order_by(
                TechnicianSlot.technician_id.asc(),
                TechnicianSlot.start_time.asc(),
                TechnicianSlot.id.asc(),
            )
        ).scalars().all()

        slots_by_tech: dict[int, list[TechnicianSlot]] = {tech.id: [] for tech in technicians}
        for slot in slots:
            slots_by_tech.setdefault(slot.technician_id, []).append(slot)

        tech_groups: list[TechnicianScheduleGroup] = []
        all_available_slots: list[AvailableSlotInfo] = []
        relevant_visit_ids: set[int] = set()
        escalations: list[HumanEscalationEntry] = []
        total_booked = 0

        for tech in technicians:
            booked_entries: list[ScheduleVisitEntry] = []
            open_slots: list[AvailableSlotInfo] = []

            for slot in slots_by_tech.get(tech.id, []):
                if slot.visit is not None:
                    visit = slot.visit
                    relevant_visit_ids.add(visit.id)
                    total_booked += 1
                    customer_name = (
                        visit.customer.full_name
                        if visit.customer is not None
                        else f"Customer #{visit.customer_id}"
                    )
                    booked_entries.append(
                        ScheduleVisitEntry(
                            technician_id=tech.id,
                            technician_name=tech.full_name,
                            specialization=tech.specialization,
                            customer_id=visit.customer_id,
                            customer_name=customer_name,
                            visit_id=visit.id,
                            slot_id=slot.id,
                            appliance_type=visit.appliance_type,
                            problem_description=visit.problem_description,
                            service_address=visit.service_address,
                            address_landmark=visit.address_landmark,
                            appointment_date=slot.slot_date,
                            start_time=slot.start_time,
                            end_time=slot.end_time,
                            visit_status=visit.status,
                            reason=_visit_status_reason(visit),
                        )
                    )
                    if visit.status == VisitStatus.ESCALATED:
                        escalations.append(
                            HumanEscalationEntry(
                                source="postgres_visit",
                                customer_id=visit.customer_id,
                                visit_id=visit.id,
                                decision="visit_escalated",
                                reason=(
                                    f"Visit #{visit.id} ({visit.appliance_type}) "
                                    "requires human operator attention."
                                ),
                                urgency_level=UrgencyLevel.HIGH.value,
                                timestamp=visit.updated_at,
                            )
                        )
                elif slot.is_available and tech.is_active:
                    slot_info = AvailableSlotInfo(
                        slot_id=slot.id,
                        technician_id=tech.id,
                        technician_name=tech.full_name,
                        specialization=tech.specialization,
                        slot_date=slot.slot_date,
                        start_time=slot.start_time,
                        end_time=slot.end_time,
                        is_available=True,
                    )
                    open_slots.append(slot_info)
                    all_available_slots.append(slot_info)

            tech_groups.append(
                TechnicianScheduleGroup(
                    technician_id=tech.id,
                    technician_name=tech.full_name,
                    specialization=tech.specialization,
                    is_active=tech.is_active,
                    booked_visits=booked_entries,
                    available_slots=open_slots,
                )
            )

        all_available_slots.sort(
            key=lambda s: (s.slot_date, s.start_time, s.end_time, s.slot_id)
        )

        # Unassigned visits (slot_id IS NULL)
        unassigned_rows = db.execute(
            select(Visit)
            .options(selectinload(Visit.customer))
            .where(Visit.slot_id.is_(None))
            .order_by(Visit.updated_at.desc(), Visit.id.asc())
        ).scalars().all()

        unassigned_entries: list[UnassignedVisitEntry] = []
        for visit in unassigned_rows:
            relevant_visit_ids.add(visit.id)
            customer_name = (
                visit.customer.full_name
                if visit.customer is not None
                else f"Customer #{visit.customer_id}"
            )
            unassigned_entries.append(
                UnassignedVisitEntry(
                    visit_id=visit.id,
                    customer_id=visit.customer_id,
                    customer_name=customer_name,
                    appliance_type=visit.appliance_type,
                    problem_description=visit.problem_description,
                    service_address=visit.service_address,
                    address_landmark=visit.address_landmark,
                    preferred_time_text=visit.preferred_time_text,
                    visit_status=visit.status,
                    reason=_visit_status_reason(visit),
                )
            )
            if visit.status == VisitStatus.ESCALATED:
                escalations.append(
                    HumanEscalationEntry(
                        source="postgres_visit",
                        customer_id=visit.customer_id,
                        visit_id=visit.id,
                        decision="visit_escalated",
                        reason=(
                            f"Unassigned visit #{visit.id} ({visit.appliance_type}) "
                            "is escalated for human review."
                        ),
                        urgency_level=UrgencyLevel.HIGH.value,
                        timestamp=visit.updated_at,
                    )
                )

        if include_mongo_escalations:
            escalations.extend(_fetch_mongo_escalations(relevant_visit_ids))

        escalations.sort(key=lambda e: URGENCY_RANK.get(e.urgency_level, 99))

        summary_notes = [
            f"Scheduled {total_booked} booked visit(s) across {len(tech_groups)} technician(s) "
            f"for {target_date.isoformat()} (Asia/Kolkata).",
            f"{len(all_available_slots)} available slot(s) open for booking or rescheduling.",
            f"{len(unassigned_entries)} unassigned historical/pending visit(s) tracked.",
            f"{len(escalations)} human-escalation case(s) flagged.",
        ]

        return DailyScheduleReport(
            service_date=target_date,
            technicians=tech_groups,
            available_slots=all_available_slots,
            unassigned_visits=unassigned_entries,
            human_escalations=escalations,
            summary_notes=summary_notes,
        )

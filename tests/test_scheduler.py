"""Comprehensive PostgreSQL integration and concurrency tests for services/scheduler.py.

Covers all scheduling workflows, deterministic priority matching, GiST overlap
protection, rollback safety, and multi-session PostgreSQL concurrency without
modifying or wiping existing seeded demonstration data.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from database.connection import BUSINESS_TIMEZONE, get_db_session, get_engine
from database.enums import (
    CallResponseType,
    CommunicationChannel,
    UrgencyLevel,
    VisitStatus,
    WaitingListPriority,
    WaitingListStatus,
)
from database.init_db import initialize_databases
from database.models import (
    CallResponse,
    Customer,
    Technician,
    TechnicianSlot,
    Visit,
    WaitingList,
)
from database.mongodb import AgentDecisionLogDocument, get_agent_decision_logs_collection
from services.scheduler import (
    ApplianceMismatch,
    SchedulingConflict,
    SchedulingResult,
    SlotAlreadyBooked,
    SlotNotAvailable,
    TechnicianUnavailable,
    allocate_best_waiting_list_customer,
    allocate_waiting_list_slot,
    build_technician_schedule,
    create_technician_slot,
    find_available_slots,
    find_matching_waiting_list_candidates,
    release_slot,
    reschedule_visit,
    reserve_slot,
)

# Isolated far-future test dates that never collide with tomorrow's seeded demo schedule.
SCHED_TEST_DATE = date(2028, 7, 10)
SCHED_TEST_DATE_ALT = date(2028, 7, 11)


def _unique_phone(prefix: str = "+9198") -> str:
    """Return a unique synthetic phone number for isolated test records."""
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


@pytest.fixture(scope="module", autouse=True)
def ensure_databases_and_migrations() -> None:
    """Ensure PostgreSQL tables, GiST migration, and MongoDB collections are ready."""
    initialize_databases()


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Yield an isolated SQLAlchemy session backed by an outer rolled-back transaction."""
    engine = get_engine()
    connection = engine.connect()
    outer_tx = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        outer_tx.rollback()
        connection.close()


def _make_customer(session: Session, name: str, *, do_not_call: bool = False) -> Customer:
    customer = Customer(
        full_name=name,
        phone=_unique_phone(),
        email=f"{uuid.uuid4().hex[:8]}@example.com",
        do_not_call=do_not_call,
    )
    session.add(customer)
    session.flush()
    return customer


def _make_technician(
    session: Session,
    name: str,
    specialization: str,
    *,
    is_active: bool = True,
) -> Technician:
    tech = Technician(
        full_name=name,
        phone=_unique_phone(),
        specialization=specialization,
        is_active=is_active,
    )
    session.add(tech)
    session.flush()
    return tech


# ---------------------------------------------------------------------------
# 1. Listing available slots
# ---------------------------------------------------------------------------


def test_list_available_slots_filters_inactive_and_appliance(db_session: Session) -> None:
    """Available slots must be chronological, exclude inactive techs, and filter by appliance."""
    ac_tech = _make_technician(db_session, "AC Expert", "Air Conditioners", is_active=True)
    fridge_tech = _make_technician(
        db_session, "Fridge Expert", "Refrigerators and Washing Machines", is_active=True
    )
    inactive_tech = _make_technician(
        db_session, "Inactive AC Tech", "Air Conditioners", is_active=False
    )

    slot_late = TechnicianSlot(
        technician_id=ac_tech.id,
        slot_date=SCHED_TEST_DATE,
        start_time=time(14, 0),
        end_time=time(16, 0),
        is_available=True,
    )
    slot_early = TechnicianSlot(
        technician_id=fridge_tech.id,
        slot_date=SCHED_TEST_DATE,
        start_time=time(9, 0),
        end_time=time(11, 0),
        is_available=True,
    )
    slot_booked = TechnicianSlot(
        technician_id=ac_tech.id,
        slot_date=SCHED_TEST_DATE,
        start_time=time(11, 0),
        end_time=time(13, 0),
        is_available=False,
    )
    slot_inactive = TechnicianSlot(
        technician_id=inactive_tech.id,
        slot_date=SCHED_TEST_DATE,
        start_time=time(10, 0),
        end_time=time(12, 0),
        is_available=True,
    )
    db_session.add_all([slot_late, slot_early, slot_booked, slot_inactive])
    db_session.commit()

    all_open = find_available_slots(SCHED_TEST_DATE, session=db_session)
    assert [s.slot_id for s in all_open] == [slot_early.id, slot_late.id]
    assert all(s.technician_id != inactive_tech.id for s in all_open)

    ac_only = find_available_slots(
        SCHED_TEST_DATE, appliance_type="Split Air Conditioner", session=db_session
    )
    assert [s.slot_id for s in ac_only] == [slot_late.id]
    assert ac_only[0].technician_name == "AC Expert"


# ---------------------------------------------------------------------------
# 2 & 3. Reserving an available slot & rejecting an already-booked slot
# ---------------------------------------------------------------------------


def test_reserve_available_slot_and_reject_already_booked(db_session: Session) -> None:
    """Reserving an open slot succeeds atomically; a second visit on that slot is rejected."""
    cust_a = _make_customer(db_session, "Customer A")
    cust_b = _make_customer(db_session, "Customer B")
    tech = _make_technician(db_session, "AC Specialist", "Air Conditioners")
    slot = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(10, 0), time(12, 0), session=db_session
    )

    visit_a = Visit(
        customer_id=cust_a.id,
        slot_id=None,
        appliance_type="Split AC",
        service_address="10 Indiranagar, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    visit_b = Visit(
        customer_id=cust_b.id,
        slot_id=None,
        appliance_type="Window AC",
        service_address="20 Koramangala, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add_all([visit_a, visit_b])
    db_session.commit()

    result = reserve_slot(visit_a.id, slot.id, session=db_session)
    assert result.success is True
    assert result.slot_id == slot.id
    assert result.visit_id == visit_a.id
    assert "Reserved" in result.reason

    db_session.refresh(slot)
    db_session.refresh(visit_a)
    assert slot.is_available is False
    assert visit_a.slot_id == slot.id

    with pytest.raises(SlotAlreadyBooked):
        reserve_slot(visit_b.id, slot.id, session=db_session)

    db_session.refresh(visit_b)
    assert visit_b.slot_id is None


# ---------------------------------------------------------------------------
# 4 & 5. Releasing a cancelled slot & preserving visit + call history
# ---------------------------------------------------------------------------


def test_release_slot_preserves_cancelled_visit_and_call_history(db_session: Session) -> None:
    """Cancelling a visit frees its slot while preserving the Visit and CallResponse records."""
    customer = _make_customer(db_session, "History Customer")
    tech = _make_technician(db_session, "Washer Tech", "Refrigerators and Washing Machines")
    slot = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(9, 0), time(10, 30), session=db_session
    )
    visit = Visit(
        customer_id=customer.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        service_address="55 HSR Layout, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add(visit)
    db_session.commit()

    reserve_slot(visit.id, slot.id, session=db_session)

    call_log = CallResponse(
        customer_id=customer.id,
        visit_id=visit.id,
        response_type=CallResponseType.CANCELLATION,
        channel=CommunicationChannel.IVR_VOICE,
        raw_input="Customer pressed 2 to cancel",
        pressed_key="2",
    )
    db_session.add(call_log)
    db_session.commit()

    release_res = release_slot(visit.id, VisitStatus.CANCELLED, session=db_session)
    assert release_res.previous_slot_id == slot.id
    assert release_res.slot_id is None
    assert release_res.visit_status == VisitStatus.CANCELLED

    db_session.refresh(slot)
    db_session.refresh(visit)
    db_session.refresh(call_log)

    assert slot.is_available is True
    assert visit.slot_id is None
    assert visit.status == VisitStatus.CANCELLED
    assert call_log.visit_id == visit.id


# ---------------------------------------------------------------------------
# 6 & 7. Rescheduling to available slot & rejecting unavailable target slot
# ---------------------------------------------------------------------------


def test_reschedule_visit_success_and_reject_unavailable(db_session: Session) -> None:
    """Rescheduling moves a visit atomically and rejects booked or unavailable target slots."""
    cust_1 = _make_customer(db_session, "Reschedule Customer 1")
    cust_2 = _make_customer(db_session, "Reschedule Customer 2")
    tech = _make_technician(db_session, "Microwave Tech", "Microwave Ovens and General Appliances")

    slot_1 = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(9, 0), time(10, 30), session=db_session
    )
    slot_2 = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(11, 0), time(12, 30), session=db_session
    )
    slot_3 = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(13, 30), time(15, 0), session=db_session
    )

    visit_1 = Visit(
        customer_id=cust_1.id,
        slot_id=None,
        appliance_type="Convection Microwave Oven",
        service_address="12 JP Nagar, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    visit_2 = Visit(
        customer_id=cust_2.id,
        slot_id=None,
        appliance_type="Solo Microwave Oven",
        service_address="34 Jayanagar, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add_all([visit_1, visit_2])
    db_session.commit()

    reserve_slot(visit_1.id, slot_1.id, session=db_session)
    reserve_slot(visit_2.id, slot_3.id, session=db_session)

    # Reschedule visit_1 from slot_1 -> slot_2 succeeds.
    res = reschedule_visit(visit_1.id, slot_2.id, session=db_session)
    assert res.previous_slot_id == slot_1.id
    assert res.slot_id == slot_2.id
    assert res.visit_status == VisitStatus.RESCHEDULED

    db_session.refresh(slot_1)
    db_session.refresh(slot_2)
    db_session.refresh(visit_1)
    assert slot_1.is_available is True
    assert slot_2.is_available is False
    assert visit_1.slot_id == slot_2.id

    # Reschedule visit_1 -> slot_3 (booked by visit_2) must fail and keep slot_2 intact.
    with pytest.raises(SlotAlreadyBooked):
        reschedule_visit(visit_1.id, slot_3.id, session=db_session)

    db_session.refresh(slot_2)
    db_session.refresh(slot_3)
    db_session.refresh(visit_1)
    assert visit_1.slot_id == slot_2.id
    assert slot_2.is_available is False
    assert slot_3.is_available is False


# ---------------------------------------------------------------------------
# 8, 9 & 10. Waiting-list allocation, preserving cancelled visit, and priority order
# ---------------------------------------------------------------------------


def test_waiting_list_allocation_preserves_cancelled_visit_and_prioritizes_urgent(
    db_session: Session,
) -> None:
    """Urgent compatible waiting-list entry wins freed slot as a NEW visit without overwriting."""
    cancelled_cust = _make_customer(db_session, "Cancelled Original Customer")
    normal_wl_cust = _make_customer(db_session, "Normal Priority Waiter")
    high_wl_cust = _make_customer(db_session, "High Priority Waiter")
    urgent_wl_cust = _make_customer(db_session, "Urgent Priority Waiter")
    incompatible_urgent_cust = _make_customer(db_session, "Incompatible Urgent AC Waiter")

    fridge_tech = _make_technician(
        db_session, "Fridge Specialist", "Refrigerators and Washing Machines"
    )
    slot = create_technician_slot(
        fridge_tech.id, SCHED_TEST_DATE, time(9, 0), time(10, 30), session=db_session
    )

    original_visit = Visit(
        customer_id=cancelled_cust.id,
        slot_id=None,
        appliance_type="Double-Door Refrigerator",
        service_address="99 Whitefield, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add(original_visit)
    db_session.commit()

    reserve_slot(original_visit.id, slot.id, session=db_session)
    release_slot(original_visit.id, VisitStatus.CANCELLED, session=db_session)

    # Create waiting-list entries in reverse priority order with controlled timestamps.
    base_ts = datetime(2026, 12, 27, 9, 0, tzinfo=BUSINESS_TIMEZONE)
    wl_normal = WaitingList(
        customer_id=normal_wl_cust.id,
        requested_date=SCHED_TEST_DATE,
        appliance_type="Front-Load Washing Machine",
        issue_description="Drain pump error",
        preferred_time_text="Morning",
        priority=WaitingListPriority.NORMAL,
        status=WaitingListStatus.WAITING,
        created_at=base_ts,
    )
    wl_high = WaitingList(
        customer_id=high_wl_cust.id,
        requested_date=SCHED_TEST_DATE,
        appliance_type="Single-Door Refrigerator",
        issue_description="Compressor noisy",
        preferred_time_text="Morning",
        priority=WaitingListPriority.HIGH,
        status=WaitingListStatus.WAITING,
        created_at=base_ts + timedelta(minutes=5),
    )
    wl_urgent = WaitingList(
        customer_id=urgent_wl_cust.id,
        requested_date=SCHED_TEST_DATE,
        appliance_type="Double-Door Refrigerator",
        issue_description="Not cooling at all",
        preferred_time_text="Morning before 12:00 PM",
        priority=WaitingListPriority.URGENT,
        status=WaitingListStatus.WAITING,
        created_at=base_ts + timedelta(minutes=10),
    )
    wl_incompatible = WaitingList(
        customer_id=incompatible_urgent_cust.id,
        requested_date=SCHED_TEST_DATE,
        appliance_type="Split Air Conditioner",
        issue_description="AC leaking water",
        preferred_time_text="Morning",
        priority=WaitingListPriority.URGENT,
        status=WaitingListStatus.WAITING,
        created_at=base_ts,
    )
    db_session.add_all([wl_normal, wl_high, wl_urgent, wl_incompatible])
    db_session.commit()

    candidates = find_matching_waiting_list_candidates(slot.id, session=db_session)
    candidate_ids = [c.waiting_list_id for c in candidates]
    assert wl_incompatible.id not in candidate_ids
    assert candidate_ids[0] == wl_urgent.id
    test_ids = {wl_urgent.id, wl_high.id, wl_normal.id, wl_incompatible.id}
    assert [cid for cid in candidate_ids if cid in test_ids] == [
        wl_urgent.id,
        wl_high.id,
        wl_normal.id,
    ]

    same_date_candidates = find_matching_waiting_list_candidates(
        slot.id, same_date_only=True, session=db_session
    )
    assert [c.waiting_list_id for c in same_date_candidates] == [
        wl_urgent.id,
        wl_high.id,
        wl_normal.id,
    ]

    # Allocate the freed slot to the top waiting-list customer.
    alloc_result = allocate_best_waiting_list_customer(
        slot.id,
        service_address="77 Malleswaram, Bengaluru",
        address_landmark="Near Sampige Road",
        session=db_session,
    )
    assert alloc_result is not None
    assert alloc_result.waiting_list_id == wl_urgent.id
    assert alloc_result.customer_id == urgent_wl_cust.id
    assert alloc_result.visit_id != original_visit.id
    assert alloc_result.slot_id == slot.id

    db_session.refresh(original_visit)
    db_session.refresh(wl_urgent)
    db_session.refresh(slot)

    # Original cancelled visit remains completely intact and unmodified.
    assert original_visit.customer_id == cancelled_cust.id
    assert original_visit.slot_id is None
    assert original_visit.status == VisitStatus.CANCELLED
    assert wl_urgent.status == WaitingListStatus.ASSIGNED
    assert slot.is_available is False

    # Incompatible explicit allocation raises ApplianceMismatch.
    slot_open = create_technician_slot(
        fridge_tech.id, SCHED_TEST_DATE, time(17, 0), time(18, 30), session=db_session
    )
    with pytest.raises(ApplianceMismatch):
        allocate_waiting_list_slot(wl_incompatible.id, slot_open.id, session=db_session)


# ---------------------------------------------------------------------------
# 11. Rejecting inactive technicians
# ---------------------------------------------------------------------------


def test_reject_inactive_technician_on_scheduling_operations(db_session: Session) -> None:
    """Inactive technicians must be rejected when creating, reserving, or rescheduling slots."""
    customer = _make_customer(db_session, "Inactive Tech Customer")
    inactive_tech = _make_technician(
        db_session, "Inactive Specialist", "Air Conditioners", is_active=False
    )
    db_session.commit()

    with pytest.raises(TechnicianUnavailable):
        create_technician_slot(
            inactive_tech.id, SCHED_TEST_DATE, time(10, 0), time(12, 0), session=db_session
        )

    # Insert a pre-existing slot row directly and verify reserve_slot still rejects inactive tech.
    existing_slot = TechnicianSlot(
        technician_id=inactive_tech.id,
        slot_date=SCHED_TEST_DATE,
        start_time=time(10, 0),
        end_time=time(12, 0),
        is_available=True,
    )
    visit = Visit(
        customer_id=customer.id,
        slot_id=None,
        appliance_type="Split AC",
        service_address="15 BTM Layout, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add_all([existing_slot, visit])
    db_session.commit()

    with pytest.raises(TechnicianUnavailable):
        reserve_slot(visit.id, existing_slot.id, session=db_session)


# ---------------------------------------------------------------------------
# 12 & 13. Rejecting overlapping intervals & allowing adjacent intervals
# ---------------------------------------------------------------------------


def test_reject_overlapping_slots_and_allow_adjacent_slots(db_session: Session) -> None:
    """GiST exclusion and scheduler reject overlaps while allowing adjacent [start, end) slots."""
    tech = _make_technician(db_session, "Overlap Guard Tech", "Air Conditioners")
    cust_1 = _make_customer(db_session, "Adjacent Customer 1")
    cust_2 = _make_customer(db_session, "Adjacent Customer 2")

    slot_10_12 = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(10, 0), time(12, 0), session=db_session
    )

    # Overlapping interval 11:00-13:00 must be rejected by the scheduler.
    with pytest.raises(SchedulingConflict):
        create_technician_slot(
            tech.id, SCHED_TEST_DATE, time(11, 0), time(13, 0), session=db_session
        )

    # Even bypassing the scheduler via raw ORM insert must be rejected by PostgreSQL GiST!
    raw_overlap = TechnicianSlot(
        technician_id=tech.id,
        slot_date=SCHED_TEST_DATE,
        start_time=time(11, 30),
        end_time=time(12, 30),
        is_available=True,
    )
    db_session.add(raw_overlap)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Adjacent half-open interval 12:00-14:00 must succeed and both can be booked!
    slot_12_14 = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(12, 0), time(14, 0), session=db_session
    )
    assert slot_12_14.start_time == time(12, 0)

    visit_1 = Visit(
        customer_id=cust_1.id,
        slot_id=None,
        appliance_type="Split AC",
        service_address="1 MG Road, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    visit_2 = Visit(
        customer_id=cust_2.id,
        slot_id=None,
        appliance_type="Window AC",
        service_address="2 MG Road, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add_all([visit_1, visit_2])
    db_session.commit()

    res_1 = reserve_slot(visit_1.id, slot_10_12.id, session=db_session)
    res_2 = reserve_slot(visit_2.id, slot_12_14.id, session=db_session)
    assert res_1.slot_id == slot_10_12.id
    assert res_2.slot_id == slot_12_14.id


# ---------------------------------------------------------------------------
# 14. Real multi-session PostgreSQL concurrency test
# ---------------------------------------------------------------------------


def test_concurrent_slot_reservation_allows_only_one_winner() -> None:
    """Two separate PostgreSQL sessions racing for the same slot yield exactly one winner."""
    created_customer_ids: list[int] = []
    created_visit_ids: list[int] = []
    created_slot_ids: list[int] = []
    created_tech_ids: list[int] = []

    try:
        with get_db_session() as setup_session:
            tech = _make_technician(setup_session, "Concurrency Tech", "Air Conditioners")
            cust_1 = _make_customer(setup_session, "Racer Customer 1")
            cust_2 = _make_customer(setup_session, "Racer Customer 2")
            slot = TechnicianSlot(
                technician_id=tech.id,
                slot_date=SCHED_TEST_DATE_ALT,
                start_time=time(10, 0),
                end_time=time(12, 0),
                is_available=True,
            )
            setup_session.add(slot)
            setup_session.flush()

            visit_1 = Visit(
                customer_id=cust_1.id,
                slot_id=None,
                appliance_type="Split AC",
                service_address="100 Race Course Rd, Bengaluru",
                status=VisitStatus.PENDING_CONFIRMATION,
            )
            visit_2 = Visit(
                customer_id=cust_2.id,
                slot_id=None,
                appliance_type="Split AC",
                service_address="200 Race Course Rd, Bengaluru",
                status=VisitStatus.PENDING_CONFIRMATION,
            )
            setup_session.add_all([visit_1, visit_2])
            setup_session.commit()

            created_tech_ids.append(tech.id)
            created_slot_ids.append(slot.id)
            created_customer_ids.extend([cust_1.id, cust_2.id])
            created_visit_ids.extend([visit_1.id, visit_2.id])
            target_slot_id = slot.id
            v1_id, v2_id = visit_1.id, visit_2.id

        barrier = threading.Barrier(2)

        def _attempt_reserve(visit_id: int) -> tuple[str, Any]:
            barrier.wait(timeout=5)
            try:
                res = reserve_slot(visit_id, target_slot_id)
                return ("ok", res)
            except (SlotAlreadyBooked, SlotNotAvailable) as exc:
                return ("rejected", exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_attempt_reserve, v1_id)
            f2 = pool.submit(_attempt_reserve, v2_id)
            outcomes = [f1.result(timeout=15), f2.result(timeout=15)]

        winners = [payload for status, payload in outcomes if status == "ok"]
        rejections = [payload for status, payload in outcomes if status == "rejected"]

        assert len(winners) == 1
        assert len(rejections) == 1
        assert isinstance(winners[0], SchedulingResult)
        assert isinstance(rejections[0], (SlotAlreadyBooked, SlotNotAvailable))

        # Verify committed PostgreSQL state has exactly one visit holding target_slot_id.
        with get_db_session() as verify_session:
            slot_row = verify_session.get(TechnicianSlot, target_slot_id)
            assert slot_row is not None
            assert slot_row.is_available is False

            holders = verify_session.execute(
                select(Visit).where(Visit.slot_id == target_slot_id)
            ).scalars().all()
            assert len(holders) == 1
            assert holders[0].id == winners[0].visit_id
    finally:
        # Clean up ONLY records created by this test in reverse FK order.
        with get_db_session() as cleanup:
            if created_visit_ids:
                cleanup.execute(
                    delete(CallResponse).where(CallResponse.visit_id.in_(created_visit_ids))
                )
                cleanup.execute(delete(Visit).where(Visit.id.in_(created_visit_ids)))
            if created_slot_ids:
                cleanup.execute(
                    delete(TechnicianSlot).where(TechnicianSlot.id.in_(created_slot_ids))
                )
            if created_tech_ids:
                cleanup.execute(delete(Technician).where(Technician.id.in_(created_tech_ids)))
            if created_customer_ids:
                cleanup.execute(delete(Customer).where(Customer.id.in_(created_customer_ids)))
            cleanup.commit()


# ---------------------------------------------------------------------------
# 15. Rolling back failed operations without partial changes
# ---------------------------------------------------------------------------


def test_failed_reschedule_rolls_back_atomically_without_partial_changes() -> None:
    """A mid-transaction failure during reschedule leaves visit and both slots untouched."""
    created_customer_ids: list[int] = []
    created_visit_ids: list[int] = []
    created_slot_ids: list[int] = []
    created_tech_ids: list[int] = []

    try:
        with get_db_session() as setup_session:
            tech = _make_technician(setup_session, "Rollback Tech", "Air Conditioners")
            customer = _make_customer(setup_session, "Rollback Customer")
            old_slot = TechnicianSlot(
                technician_id=tech.id,
                slot_date=SCHED_TEST_DATE_ALT,
                start_time=time(14, 0),
                end_time=time(15, 30),
                is_available=True,
            )
            new_slot = TechnicianSlot(
                technician_id=tech.id,
                slot_date=SCHED_TEST_DATE_ALT,
                start_time=time(16, 0),
                end_time=time(17, 30),
                is_available=True,
            )
            setup_session.add_all([old_slot, new_slot])
            setup_session.flush()

            visit = Visit(
                customer_id=customer.id,
                slot_id=None,
                appliance_type="Split AC",
                service_address="88 Koramangala, Bengaluru",
                status=VisitStatus.CONFIRMED,
            )
            setup_session.add(visit)
            setup_session.commit()

            created_tech_ids.append(tech.id)
            created_slot_ids.extend([old_slot.id, new_slot.id])
            created_customer_ids.append(customer.id)
            created_visit_ids.append(visit.id)
            old_slot_id, new_slot_id, visit_id = old_slot.id, new_slot.id, visit.id

        reserve_slot(visit_id, old_slot_id)

        # Simulate a database commit failure right after old slot release + new slot assignment.
        with patch.object(
            Session,
            "commit",
            side_effect=OperationalError("COMMIT", {}, Exception("Simulated commit failure")),
        ):
            with pytest.raises(SchedulingConflict):
                reschedule_visit(visit_id, new_slot_id)

        # Verify zero partial state persisted in PostgreSQL.
        with get_db_session() as verify_session:
            v_after = verify_session.get(Visit, visit_id)
            old_after = verify_session.get(TechnicianSlot, old_slot_id)
            new_after = verify_session.get(TechnicianSlot, new_slot_id)

            assert v_after is not None
            assert old_after is not None
            assert new_after is not None
            assert v_after.slot_id == old_slot_id
            assert v_after.status == VisitStatus.CONFIRMED
            assert old_after.is_available is False
            assert new_after.is_available is True
    finally:
        with get_db_session() as cleanup:
            if created_visit_ids:
                cleanup.execute(delete(Visit).where(Visit.id.in_(created_visit_ids)))
            if created_slot_ids:
                cleanup.execute(
                    delete(TechnicianSlot).where(TechnicianSlot.id.in_(created_slot_ids))
                )
            if created_tech_ids:
                cleanup.execute(delete(Technician).where(Technician.id.in_(created_tech_ids)))
            if created_customer_ids:
                cleanup.execute(delete(Customer).where(Customer.id.in_(created_customer_ids)))
            cleanup.commit()


# ---------------------------------------------------------------------------
# 16. Building technician schedule
# ---------------------------------------------------------------------------


def test_build_technician_schedule_groups_visits_slots_unassigned_and_escalations(
    db_session: Session,
) -> None:
    """Schedule builder returns technician bookings, open slots, unassigned visits & escalations."""
    tech = _make_technician(db_session, "Schedule Tech", "Air Conditioners")
    cust_booked = _make_customer(db_session, "Booked Schedule Customer")
    cust_unassigned = _make_customer(db_session, "Escalated Unassigned Customer")

    slot_booked = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(9, 0), time(10, 30), session=db_session
    )
    slot_open = create_technician_slot(
        tech.id, SCHED_TEST_DATE, time(11, 0), time(12, 30), session=db_session
    )

    booked_visit = Visit(
        customer_id=cust_booked.id,
        slot_id=None,
        appliance_type="Split AC",
        problem_description="Gas refill required",
        service_address="42 Indiranagar, Bengaluru",
        address_landmark="Near CMH Road",
        status=VisitStatus.CONFIRMED,
    )
    escalated_visit = Visit(
        customer_id=cust_unassigned.id,
        slot_id=None,
        appliance_type="Split AC",
        problem_description="Exposed wiring sparking near outdoor unit",
        service_address="99 Whitefield, Bengaluru",
        address_landmark="Opposite ITPL Gate",
        status=VisitStatus.ESCALATED,
    )
    db_session.add_all([booked_visit, escalated_visit])
    db_session.commit()

    reserve_slot(booked_visit.id, slot_booked.id, session=db_session)

    # Add one isolated MongoDB escalation document and ensure it is deleted in finally.
    decision_coll = get_agent_decision_logs_collection()
    mongo_doc = AgentDecisionLogDocument(
        customer_id=cust_unassigned.id,
        visit_id=escalated_visit.id,
        agent_name="escalation_supervisor",
        decision="escalate_safety",
        reason="Electrical sparking requires senior human dispatcher",
        requires_human=True,
        urgency_level=UrgencyLevel.CRITICAL,
    )
    inserted_id = decision_coll.insert_one(mongo_doc.to_mongo_dict()).inserted_id
    try:
        report = build_technician_schedule(
            service_date=SCHED_TEST_DATE,
            include_mongo_escalations=True,
            session=db_session,
        )

        assert report.service_date == SCHED_TEST_DATE
        tech_group = next(g for g in report.technicians if g.technician_id == tech.id)
        assert tech_group.technician_name == "Schedule Tech"
        assert len(tech_group.booked_visits) == 1
        assert len(tech_group.available_slots) == 1

        entry = tech_group.booked_visits[0]
        assert entry.visit_id == booked_visit.id
        assert entry.customer_name == "Booked Schedule Customer"
        assert entry.appliance_type == "Split AC"
        assert entry.problem_description == "Gas refill required"
        assert entry.service_address == "42 Indiranagar, Bengaluru"
        assert entry.address_landmark == "Near CMH Road"
        assert entry.appointment_date == SCHED_TEST_DATE
        assert entry.start_time == time(9, 0)
        assert entry.end_time == time(10, 30)
        assert entry.visit_status == VisitStatus.CONFIRMED
        assert entry.reason

        assert any(s.slot_id == slot_open.id for s in report.available_slots)
        assert any(u.visit_id == escalated_visit.id for u in report.unassigned_visits)
        assert any(
            e.visit_id == escalated_visit.id and e.source == "mongodb_decision_log"
            for e in report.human_escalations
        )
        assert any(
            e.visit_id == escalated_visit.id and e.source == "postgres_visit"
            for e in report.human_escalations
        )
        assert len(report.summary_notes) >= 3
    finally:
        decision_coll.delete_one({"_id": inserted_id})

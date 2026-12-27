"""Automated tests for realistic synthetic demo data seeding (`database/seed.py`).

All database tests run inside an outer PostgreSQL transaction rolled back after
each test so existing project records are never modified or wiped.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator
from datetime import date, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from database.connection import get_engine, get_mongo_database, now_ist
from database.enums import VisitStatus, WaitingListStatus
from database.init_db import initialize_databases
from database.models import (
    Customer,
    Technician,
    TechnicianSlot,
    Visit,
    WaitingList,
)
from database.mongodb import REQUIRED_MONGO_COLLECTIONS
from database.seed import (
    ALL_SEED_CUSTOMER_PHONES,
    BOOKED_APPOINTMENT_SEEDS,
    SEED_BOOKED_CUSTOMER_PHONES,
    SEED_TECHNICIAN_PHONES,
    SEED_WAITING_CUSTOMER_PHONES,
    build_arg_parser,
    default_service_date,
    format_seed_summary,
    seed_demo_data,
)

# Dedicated future test dates isolated from real operational schedules.
TEST_SERVICE_DATE = date(2028, 5, 15)
ALT_SERVICE_DATE = date(2028, 6, 20)


@pytest.fixture(scope="module", autouse=True)
def ensure_schema_ready() -> None:
    """Ensure PostgreSQL tables and MongoDB collections exist before testing."""
    initialize_databases()


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Yield an isolated SQLAlchemy session rolled back completely after each test."""
    engine = get_engine()
    connection = engine.connect()
    outer_transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        outer_transaction.rollback()
        connection.close()


def test_seed_counts_and_unique_entities(db_session: Session) -> None:
    """Verify exact counts: 10 appointments, 3 technicians, 4 waiting-list, 14 unique customers."""
    summary = seed_demo_data(service_date=TEST_SERVICE_DATE, session=db_session)

    assert summary["service_date"] == TEST_SERVICE_DATE.isoformat()
    assert summary["customers"] == 14
    assert summary["technicians"] == 3
    assert summary["booked_appointments"] == 10
    assert summary["waiting_list_entries"] == 4
    assert summary["technician_slots"] == 15
    assert summary["available_slots"] == 5

    technicians = db_session.execute(
        select(Technician).where(Technician.phone.in_(SEED_TECHNICIAN_PHONES))
    ).scalars().all()
    assert len(technicians) == 3
    assert all(tech.is_active for tech in technicians)

    customers = db_session.execute(
        select(Customer).where(Customer.phone.in_(ALL_SEED_CUSTOMER_PHONES))
    ).scalars().all()
    assert len(customers) == 14
    assert len({c.phone for c in customers}) == 14
    assert all(c.do_not_call is False for c in customers)
    assert SEED_BOOKED_CUSTOMER_PHONES.isdisjoint(SEED_WAITING_CUSTOMER_PHONES)


def test_booked_visits_slots_and_status_consistency(db_session: Session) -> None:
    """Every booked visit must have a valid booked slot, technician, and pending status."""
    seed_demo_data(service_date=TEST_SERVICE_DATE, session=db_session)

    techs = db_session.execute(
        select(Technician).where(Technician.phone.in_(SEED_TECHNICIAN_PHONES))
    ).scalars().all()
    tech_ids = {tech.id for tech in techs}

    slots = db_session.execute(
        select(TechnicianSlot).where(
            TechnicianSlot.technician_id.in_(tech_ids),
            TechnicianSlot.slot_date == TEST_SERVICE_DATE,
        )
    ).scalars().all()
    assert len(slots) == 15
    assert all(slot.technician_id in tech_ids for slot in slots)
    assert all(slot.technician is not None for slot in slots)

    visits = db_session.execute(
        select(Visit)
        .join(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
        .where(
            TechnicianSlot.technician_id.in_(tech_ids),
            TechnicianSlot.slot_date == TEST_SERVICE_DATE,
        )
    ).scalars().all()
    assert len(visits) == 10

    assigned_slot_ids: set[int] = set()
    assigned_customer_ids: set[int] = set()
    for visit in visits:
        assert visit.slot_id is not None
        assert visit.slot is not None
        assert visit.slot.slot_date == TEST_SERVICE_DATE
        assert visit.slot.is_available is False
        assert visit.status == VisitStatus.PENDING_CONFIRMATION
        assert visit.customer is not None
        assert visit.customer.phone in SEED_BOOKED_CUSTOMER_PHONES
        assigned_slot_ids.add(visit.slot_id)
        assigned_customer_ids.add(visit.customer_id)

    assert len(assigned_slot_ids) == 10
    assert len(assigned_customer_ids) == 10

    available_slots = [slot for slot in slots if slot.is_available]
    booked_slots = [slot for slot in slots if not slot.is_available]
    assert len(available_slots) == 5
    assert len(booked_slots) == 10
    assert all(slot.visit is None for slot in available_slots)
    assert all(slot.visit is not None for slot in booked_slots)


def test_no_overlapping_technician_slots_and_distribution(db_session: Session) -> None:
    """No technician may have overlapping slots, and 10 visits are distributed across all 3."""
    seed_demo_data(service_date=TEST_SERVICE_DATE, session=db_session)

    techs = db_session.execute(
        select(Technician).where(Technician.phone.in_(SEED_TECHNICIAN_PHONES))
    ).scalars().all()
    tech_ids = [tech.id for tech in techs]

    slots = db_session.execute(
        select(TechnicianSlot)
        .where(
            TechnicianSlot.technician_id.in_(tech_ids),
            TechnicianSlot.slot_date == TEST_SERVICE_DATE,
        )
        .order_by(TechnicianSlot.technician_id, TechnicianSlot.start_time)
    ).scalars().all()

    slots_by_tech: dict[int, list[TechnicianSlot]] = defaultdict(list)
    for slot in slots:
        slots_by_tech[slot.technician_id].append(slot)

    booked_per_tech: list[int] = []
    for tech_id, tech_slots in slots_by_tech.items():
        assert len(tech_slots) >= 4
        booked_count = sum(1 for s in tech_slots if not s.is_available)
        booked_per_tech.append(booked_count)

        for prev_slot, next_slot in zip(tech_slots, tech_slots[1:], strict=False):
            assert prev_slot.end_time > prev_slot.start_time
            assert prev_slot.end_time <= next_slot.start_time, (
                f"Overlapping slots detected for technician_id={tech_id}: "
                f"{prev_slot.start_time}-{prev_slot.end_time} vs "
                f"{next_slot.start_time}-{next_slot.end_time}"
            )

    assert sorted(booked_per_tech) == [3, 3, 4]


def test_waiting_list_relationships_and_separation(db_session: Session) -> None:
    """Waiting-list entries must link to 4 separate customers with valid status and date."""
    seed_demo_data(service_date=TEST_SERVICE_DATE, session=db_session)

    entries = db_session.execute(
        select(WaitingList)
        .join(Customer, WaitingList.customer_id == Customer.id)
        .where(
            Customer.phone.in_(SEED_WAITING_CUSTOMER_PHONES),
            WaitingList.requested_date == TEST_SERVICE_DATE,
        )
    ).scalars().all()

    assert len(entries) == 4
    customer_phones = set()
    for entry in entries:
        assert entry.customer is not None
        assert entry.customer.phone in SEED_WAITING_CUSTOMER_PHONES
        assert entry.customer.phone not in SEED_BOOKED_CUSTOMER_PHONES
        assert entry.requested_date == TEST_SERVICE_DATE
        assert entry.status == WaitingListStatus.WAITING
        assert entry.appliance_type
        assert entry.issue_description
        customer_phones.add(entry.customer.phone)

    assert len(customer_phones) == 4


def test_seed_is_idempotent(db_session: Session) -> None:
    """Running seed_demo_data multiple times must not duplicate any records."""
    first_summary = seed_demo_data(service_date=TEST_SERVICE_DATE, session=db_session)

    tech_ids_first = set(
        db_session.execute(
            select(Technician.id).where(Technician.phone.in_(SEED_TECHNICIAN_PHONES))
        ).scalars().all()
    )
    customer_ids_first = set(
        db_session.execute(
            select(Customer.id).where(Customer.phone.in_(ALL_SEED_CUSTOMER_PHONES))
        ).scalars().all()
    )
    visit_ids_first = set(
        db_session.execute(
            select(Visit.id)
            .join(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
            .where(
                TechnicianSlot.technician_id.in_(tech_ids_first),
                TechnicianSlot.slot_date == TEST_SERVICE_DATE,
            )
        ).scalars().all()
    )
    waiting_ids_first = set(
        db_session.execute(
            select(WaitingList.id)
            .join(Customer, WaitingList.customer_id == Customer.id)
            .where(
                Customer.phone.in_(SEED_WAITING_CUSTOMER_PHONES),
                WaitingList.requested_date == TEST_SERVICE_DATE,
            )
        ).scalars().all()
    )

    second_summary = seed_demo_data(service_date=TEST_SERVICE_DATE, session=db_session)
    assert second_summary == first_summary

    tech_ids_second = set(
        db_session.execute(
            select(Technician.id).where(Technician.phone.in_(SEED_TECHNICIAN_PHONES))
        ).scalars().all()
    )
    customer_ids_second = set(
        db_session.execute(
            select(Customer.id).where(Customer.phone.in_(ALL_SEED_CUSTOMER_PHONES))
        ).scalars().all()
    )
    visit_ids_second = set(
        db_session.execute(
            select(Visit.id)
            .join(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
            .where(
                TechnicianSlot.technician_id.in_(tech_ids_second),
                TechnicianSlot.slot_date == TEST_SERVICE_DATE,
            )
        ).scalars().all()
    )
    waiting_ids_second = set(
        db_session.execute(
            select(WaitingList.id)
            .join(Customer, WaitingList.customer_id == Customer.id)
            .where(
                Customer.phone.in_(SEED_WAITING_CUSTOMER_PHONES),
                WaitingList.requested_date == TEST_SERVICE_DATE,
            )
        ).scalars().all()
    )

    assert tech_ids_second == tech_ids_first
    assert customer_ids_second == customer_ids_first
    assert visit_ids_second == visit_ids_first
    assert waiting_ids_second == waiting_ids_first


def test_specified_service_date_and_default_tomorrow(db_session: Session) -> None:
    """Custom --service-date must be respected and default must be tomorrow in Asia/Kolkata."""
    expected_tomorrow = (now_ist() + timedelta(days=1)).date()
    assert default_service_date() == expected_tomorrow

    parser = build_arg_parser()
    parsed = parser.parse_args(["--service-date", ALT_SERVICE_DATE.isoformat()])
    assert parsed.service_date == ALT_SERVICE_DATE

    summary = seed_demo_data(service_date=ALT_SERVICE_DATE, session=db_session)
    assert summary["service_date"] == ALT_SERVICE_DATE.isoformat()

    tech_ids = db_session.execute(
        select(Technician.id).where(Technician.phone.in_(SEED_TECHNICIAN_PHONES))
    ).scalars().all()

    slot_dates = set(
        db_session.execute(
            select(TechnicianSlot.slot_date).where(
                TechnicianSlot.technician_id.in_(tech_ids),
                TechnicianSlot.slot_date == ALT_SERVICE_DATE,
            )
        ).scalars().all()
    )
    assert slot_dates == {ALT_SERVICE_DATE}

    waiting_dates = set(
        db_session.execute(
            select(WaitingList.requested_date)
            .join(Customer, WaitingList.customer_id == Customer.id)
            .where(
                Customer.phone.in_(SEED_WAITING_CUSTOMER_PHONES),
                WaitingList.requested_date == ALT_SERVICE_DATE,
            )
        ).scalars().all()
    )
    assert waiting_dates == {ALT_SERVICE_DATE}


def test_seed_summary_omits_phone_numbers_and_mongodb_stays_untouched(
    db_session: Session,
) -> None:
    """Formatted seed output must not leak phone numbers and seeding must not write to MongoDB."""
    db = get_mongo_database()
    before_counts = {
        coll: db[coll].count_documents({}) for coll in REQUIRED_MONGO_COLLECTIONS
    }

    summary = seed_demo_data(service_date=TEST_SERVICE_DATE, session=db_session)
    rendered = format_seed_summary(summary)

    assert TEST_SERVICE_DATE.isoformat() in rendered
    assert "Customers" in rendered
    assert "Technicians" in rendered
    assert "Booked Appointments" in rendered
    assert "Waiting-List Entries" in rendered
    assert "Available Slots" in rendered

    for phone in ALL_SEED_CUSTOMER_PHONES | SEED_TECHNICIAN_PHONES:
        assert phone not in rendered

    assert len(BOOKED_APPOINTMENT_SEEDS) == 10

    after_counts = {
        coll: db[coll].count_documents({}) for coll in REQUIRED_MONGO_COLLECTIONS
    }
    assert after_counts == before_counts

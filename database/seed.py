"""Idempotent realistic synthetic demo data seeder for Shramii Voice AI.

Creates PostgreSQL demo data for the assignment scenario:
- 3 active appliance repair technicians
- 15 non-overlapping Asia/Kolkata technician slots (10 booked, 5 available)
- 10 booked appointments (pending confirmation) for 10 unique customers
- 4 waiting-list requests for 4 additional unique customers (14 customers total)

MongoDB is intentionally left untouched until simulated agent calls occur.

Usage:
    python -m database.seed
    python -m database.seed --service-date YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, time, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.connection import close_all_connections, get_db_session, now_ist
from database.enums import (
    PreferredLanguage,
    VisitStatus,
    WaitingListPriority,
    WaitingListStatus,
)
from database.init_db import init_postgres_schema
from database.models import (
    Customer,
    Technician,
    TechnicianSlot,
    Visit,
    WaitingList,
)


@dataclass(frozen=True)
class TechnicianSeedSpec:
    """Deterministic specification for a seeded technician."""

    key: str
    full_name: str
    phone: str
    specialization: str
    is_active: bool = True


@dataclass(frozen=True)
class SlotTemplate:
    """Deterministic time window specification in Asia/Kolkata."""

    start_time: time
    end_time: time


@dataclass(frozen=True)
class BookedAppointmentSeedSpec:
    """Deterministic specification for a booked customer and appointment."""

    customer_name: str
    customer_phone: str
    customer_email: str | None
    preferred_language: PreferredLanguage
    technician_key: str
    slot_start_time: time
    appliance_type: str
    problem_description: str
    service_address: str
    address_landmark: str
    preferred_time_text: str


@dataclass(frozen=True)
class WaitingListSeedSpec:
    """Deterministic specification for a waiting-list customer and entry."""

    customer_name: str
    customer_phone: str
    customer_email: str | None
    preferred_language: PreferredLanguage
    appliance_type: str
    issue_description: str
    preferred_time_text: str
    priority: WaitingListPriority


TECHNICIAN_SEEDS: tuple[TechnicianSeedSpec, ...] = (
    TechnicianSeedSpec(
        key="tech_fridge_washer",
        full_name="Rajesh Kumar Verma",
        phone="+919000100001",
        specialization="Refrigerators and Washing Machines",
    ),
    TechnicianSeedSpec(
        key="tech_ac",
        full_name="Suresh Babu Nair",
        phone="+919000100002",
        specialization="Air Conditioners",
    ),
    TechnicianSeedSpec(
        key="tech_microwave_general",
        full_name="Amitabh Joshi",
        phone="+919000100003",
        specialization="Microwave Ovens and General Appliances",
    ),
)

# Five non-overlapping 90-minute IST windows with 30-minute travel buffers
# and a midday lunch break (12:30-13:30).
DAILY_SLOT_TEMPLATES: tuple[SlotTemplate, ...] = (
    SlotTemplate(start_time=time(9, 0), end_time=time(10, 30)),
    SlotTemplate(start_time=time(11, 0), end_time=time(12, 30)),
    SlotTemplate(start_time=time(13, 30), end_time=time(15, 0)),
    SlotTemplate(start_time=time(15, 30), end_time=time(17, 0)),
    SlotTemplate(start_time=time(17, 30), end_time=time(19, 0)),
)

# Distribution across technicians:
# - tech_fridge_washer: 4 booked, 1 available (17:30-19:00)
# - tech_ac: 3 booked, 2 available (13:30-15:00, 17:30-19:00)
# - tech_microwave_general: 3 booked, 2 available (11:00-12:30, 15:30-17:00)
BOOKED_APPOINTMENT_SEEDS: tuple[BookedAppointmentSeedSpec, ...] = (
    BookedAppointmentSeedSpec(
        customer_name="Ananya Iyer",
        customer_phone="+919000200001",
        customer_email="ananya.iyer@example.com",
        preferred_language=PreferredLanguage.ENGLISH,
        technician_key="tech_fridge_washer",
        slot_start_time=time(9, 0),
        appliance_type="Double-Door Refrigerator",
        problem_description="Freezer is frosty while the lower cooling compartment stays warm.",
        service_address="Flat 304, Palm Meadows Apartments, 12th Main, Indiranagar, Bengaluru",
        address_landmark="Opposite ESI Hospital Bus Stop",
        preferred_time_text="Morning between 9:00 AM and 10:30 AM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Rohit Sharma",
        customer_phone="+919000200002",
        customer_email="rohit.sharma@example.com",
        preferred_language=PreferredLanguage.HINDI,
        technician_key="tech_fridge_washer",
        slot_start_time=time(11, 0),
        appliance_type="Front-Load Washing Machine",
        problem_description="Drum stops mid-spin and displays a drainage error code.",
        service_address="House 18, 4th Cross, Koramangala 4th Block, Bengaluru",
        address_landmark="Near Sony World Signal",
        preferred_time_text="Late morning around 11:00 AM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Meera Deshmukh",
        customer_phone="+919000200003",
        customer_email="meera.deshmukh@example.com",
        preferred_language=PreferredLanguage.ENGLISH,
        technician_key="tech_fridge_washer",
        slot_start_time=time(13, 30),
        appliance_type="Top-Load Washing Machine",
        problem_description="Loud rattling vibration during spin cycle and slow water inlet.",
        service_address="Flat B-602, Sobha Orchid, Sector 2, HSR Layout, Bengaluru",
        address_landmark="Behind BDA Complex",
        preferred_time_text="Early afternoon after 1:30 PM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Prakash Gupta",
        customer_phone="+919000200004",
        customer_email=None,
        preferred_language=PreferredLanguage.HINDI,
        technician_key="tech_fridge_washer",
        slot_start_time=time(15, 30),
        appliance_type="Single-Door Refrigerator",
        problem_description="Compressor clicks repeatedly every few minutes and does not cool.",
        service_address="No. 42, 7th Cross, Jayanagar 3rd Block, Bengaluru",
        address_landmark="Near Cool Joint Bakery",
        preferred_time_text="Afternoon 3:30 PM to 5:00 PM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Kavita Menon",
        customer_phone="+919000200005",
        customer_email="kavita.menon@example.com",
        preferred_language=PreferredLanguage.ENGLISH,
        technician_key="tech_ac",
        slot_start_time=time(9, 0),
        appliance_type="Split Air Conditioner",
        problem_description="Indoor unit blows room-temperature air and leaks water onto the wall.",
        service_address="Villa 14, Prestige Silver Oak, ECC Road, Whitefield, Bengaluru",
        address_landmark="Next to Forum Shantiniketan Mall",
        preferred_time_text="First morning slot 9:00 AM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Vikramaditya Singh",
        customer_phone="+919000200006",
        customer_email="vikram.singh@example.com",
        preferred_language=PreferredLanguage.HINDI,
        technician_key="tech_ac",
        slot_start_time=time(11, 0),
        appliance_type="Inverter Split AC",
        problem_description="Outdoor condenser fan does not start and trips the stabilizer.",
        service_address="Flat 1105, Purva Fountain Square, Marathahalli Bridge, Bengaluru",
        address_landmark="Beside Kalamandir Showroom",
        preferred_time_text="11:00 AM to 12:30 PM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Sneha Kulkarni",
        customer_phone="+919000200007",
        customer_email="sneha.kulkarni@example.com",
        preferred_language=PreferredLanguage.ENGLISH,
        technician_key="tech_ac",
        slot_start_time=time(15, 30),
        appliance_type="Window Air Conditioner",
        problem_description="Cooling drops after 20 minutes and emits a burning dust odor.",
        service_address="No. 88, 8th Main, Malleswaram, Bengaluru",
        address_landmark="Near Mantri Square Metro Station",
        preferred_time_text="Afternoon around 3:30 PM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Deepak Mishra",
        customer_phone="+919000200008",
        customer_email=None,
        preferred_language=PreferredLanguage.HINDI,
        technician_key="tech_microwave_general",
        slot_start_time=time(9, 0),
        appliance_type="Convection Microwave Oven",
        problem_description="Turntable rotates and light works, but food does not heat.",
        service_address="Flat 207, Brigade Gardenia, RBI Layout, JP Nagar 7th Phase, Bengaluru",
        address_landmark="Opposite Elita Promenade Gate 2",
        preferred_time_text="Morning 9:00 AM to 10:30 AM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Neha Chatterjee",
        customer_phone="+919000200009",
        customer_email="neha.chatterjee@example.com",
        preferred_language=PreferredLanguage.ENGLISH,
        technician_key="tech_microwave_general",
        slot_start_time=time(13, 30),
        appliance_type="RO Water Purifier",
        problem_description="Low filtered water output and persistent filter alert beep.",
        service_address="House 29, 16th Main, BTM Layout 2nd Stage, Bengaluru",
        address_landmark="Near Udupi Garden Signal",
        preferred_time_text="Afternoon 1:30 PM to 3:00 PM",
    ),
    BookedAppointmentSeedSpec(
        customer_name="Arjun Reddy",
        customer_phone="+919000200010",
        customer_email="arjun.reddy@example.com",
        preferred_language=PreferredLanguage.HINDI,
        technician_key="tech_microwave_general",
        slot_start_time=time(17, 30),
        appliance_type="Solo Microwave Oven",
        problem_description="Touch keypad buttons are unresponsive except the cancel key.",
        service_address="No. 15, 3rd Block, Dr. Rajkumar Road, Rajajinagar, Bengaluru",
        address_landmark="Near Orion Mall Entrance",
        preferred_time_text="Evening 5:30 PM to 7:00 PM",
    ),
)

WAITING_LIST_SEEDS: tuple[WaitingListSeedSpec, ...] = (
    WaitingListSeedSpec(
        customer_name="Sunita Agarwal",
        customer_phone="+919000300001",
        customer_email="sunita.agarwal@example.com",
        preferred_language=PreferredLanguage.HINDI,
        appliance_type="Double-Door Refrigerator",
        issue_description=(
            "Refrigerator stopped cooling completely overnight with groceries inside."
        ),
        preferred_time_text="Any morning slot before 1:00 PM",
        priority=WaitingListPriority.URGENT,
    ),
    WaitingListSeedSpec(
        customer_name="Karthik Subramanian",
        customer_phone="+919000300002",
        customer_email="karthik.subramanian@example.com",
        preferred_language=PreferredLanguage.ENGLISH,
        appliance_type="Split Air Conditioner",
        issue_description="Heavy water dripping from indoor AC unit in master bedroom.",
        preferred_time_text="Afternoon 2:00 PM to 5:00 PM",
        priority=WaitingListPriority.HIGH,
    ),
    WaitingListSeedSpec(
        customer_name="Pooja Tiwari",
        customer_phone="+919000300003",
        customer_email=None,
        preferred_language=PreferredLanguage.HINDI,
        appliance_type="Front-Load Washing Machine",
        issue_description="Door latch remains locked after wash cycle completes.",
        preferred_time_text="Flexible any time tomorrow",
        priority=WaitingListPriority.NORMAL,
    ),
    WaitingListSeedSpec(
        customer_name="Raghavendra Rao",
        customer_phone="+919000300004",
        customer_email="raghavendra.rao@example.com",
        preferred_language=PreferredLanguage.ENGLISH,
        appliance_type="Convection Microwave Oven",
        issue_description="Small spark observed near waveguide cover during reheating.",
        preferred_time_text="Evening after 5:00 PM",
        priority=WaitingListPriority.HIGH,
    ),
)

SEED_TECHNICIAN_PHONES: frozenset[str] = frozenset(spec.phone for spec in TECHNICIAN_SEEDS)
SEED_BOOKED_CUSTOMER_PHONES: frozenset[str] = frozenset(
    spec.customer_phone for spec in BOOKED_APPOINTMENT_SEEDS
)
SEED_WAITING_CUSTOMER_PHONES: frozenset[str] = frozenset(
    spec.customer_phone for spec in WAITING_LIST_SEEDS
)
ALL_SEED_CUSTOMER_PHONES: frozenset[str] = (
    SEED_BOOKED_CUSTOMER_PHONES | SEED_WAITING_CUSTOMER_PHONES
)


def default_service_date() -> date:
    """Return tomorrow's date in the Asia/Kolkata business timezone."""
    return (now_ist() + timedelta(days=1)).date()


def parse_service_date(raw_date: str) -> date:
    """Parse a YYYY-MM-DD CLI date string into a `date` object."""
    try:
        return date.fromisoformat(raw_date)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --service-date '{raw_date}'. Expected YYYY-MM-DD."
        ) from exc


def _upsert_technician(session: Session, spec: TechnicianSeedSpec) -> Technician:
    """Insert or update a technician identified deterministically by phone."""
    existing = session.execute(
        select(Technician).where(Technician.phone == spec.phone)
    ).scalar_one_or_none()

    if existing is None:
        tech = Technician(
            full_name=spec.full_name,
            phone=spec.phone,
            specialization=spec.specialization,
            is_active=spec.is_active,
        )
        session.add(tech)
        session.flush()
        return tech

    existing.full_name = spec.full_name
    existing.specialization = spec.specialization
    existing.is_active = spec.is_active
    return existing


def _upsert_customer(
    session: Session,
    *,
    full_name: str,
    phone: str,
    email: str | None,
    preferred_language: PreferredLanguage,
) -> Customer:
    """Insert or update a synthetic customer identified deterministically by phone."""
    existing = session.execute(
        select(Customer).where(Customer.phone == phone)
    ).scalar_one_or_none()

    if existing is None:
        customer = Customer(
            full_name=full_name,
            phone=phone,
            email=email,
            preferred_language=preferred_language.value,
            do_not_call=False,
        )
        session.add(customer)
        session.flush()
        return customer

    existing.full_name = full_name
    existing.email = email
    existing.preferred_language = preferred_language.value
    existing.do_not_call = False
    return existing


def _upsert_slot(
    session: Session,
    *,
    technician_id: int,
    slot_date: date,
    template: SlotTemplate,
    is_available: bool,
) -> TechnicianSlot:
    """Insert or update a technician slot keyed by (technician_id, slot_date, start_time)."""
    existing = session.execute(
        select(TechnicianSlot).where(
            TechnicianSlot.technician_id == technician_id,
            TechnicianSlot.slot_date == slot_date,
            TechnicianSlot.start_time == template.start_time,
        )
    ).scalar_one_or_none()

    if existing is None:
        slot = TechnicianSlot(
            technician_id=technician_id,
            slot_date=slot_date,
            start_time=template.start_time,
            end_time=template.end_time,
            is_available=is_available,
        )
        session.add(slot)
        session.flush()
        return slot

    existing.end_time = template.end_time
    existing.is_available = is_available
    return existing


def _upsert_visit(
    session: Session,
    *,
    customer: Customer,
    slot: TechnicianSlot,
    spec: BookedAppointmentSeedSpec,
) -> Visit:
    """Insert or update a booked visit bound to a deterministic slot."""
    existing = session.execute(
        select(Visit).where(Visit.slot_id == slot.id)
    ).scalar_one_or_none()

    if existing is None:
        visit = Visit(
            customer_id=customer.id,
            slot_id=slot.id,
            appliance_type=spec.appliance_type,
            problem_description=spec.problem_description,
            service_address=spec.service_address,
            address_landmark=spec.address_landmark,
            preferred_time_text=spec.preferred_time_text,
            status=VisitStatus.PENDING_CONFIRMATION,
        )
        session.add(visit)
        session.flush()
        return visit

    existing.customer_id = customer.id
    existing.appliance_type = spec.appliance_type
    existing.problem_description = spec.problem_description
    existing.service_address = spec.service_address
    existing.address_landmark = spec.address_landmark
    existing.preferred_time_text = spec.preferred_time_text
    existing.status = VisitStatus.PENDING_CONFIRMATION
    return existing


def _upsert_waiting_list(
    session: Session,
    *,
    customer: Customer,
    requested_date: date,
    spec: WaitingListSeedSpec,
) -> WaitingList:
    """Insert or update a waiting-list entry keyed by customer, date, and appliance."""
    existing = session.execute(
        select(WaitingList).where(
            WaitingList.customer_id == customer.id,
            WaitingList.requested_date == requested_date,
            WaitingList.appliance_type == spec.appliance_type,
        )
    ).scalar_one_or_none()

    if existing is None:
        entry = WaitingList(
            customer_id=customer.id,
            requested_date=requested_date,
            appliance_type=spec.appliance_type,
            issue_description=spec.issue_description,
            preferred_time_text=spec.preferred_time_text,
            priority=spec.priority,
            status=WaitingListStatus.WAITING,
        )
        session.add(entry)
        session.flush()
        return entry

    existing.issue_description = spec.issue_description
    existing.preferred_time_text = spec.preferred_time_text
    existing.priority = spec.priority
    existing.status = WaitingListStatus.WAITING
    return existing


def _seed_in_session(session: Session, target_date: date) -> dict[str, Any]:
    """Execute idempotent demo seeding within an active SQLAlchemy session."""
    # 1. Technicians
    technicians_by_key: dict[str, Technician] = {}
    for tech_spec in TECHNICIAN_SEEDS:
        technicians_by_key[tech_spec.key] = _upsert_technician(session, tech_spec)

    # Identify which (technician_key, start_time) pairs are reserved by the 10 visits.
    booked_slot_keys = {
        (spec.technician_key, spec.slot_start_time) for spec in BOOKED_APPOINTMENT_SEEDS
    }

    # 2. Technician slots (booked + available)
    slots_by_key: dict[tuple[str, time], TechnicianSlot] = {}
    for tech_key, technician in technicians_by_key.items():
        for template in DAILY_SLOT_TEMPLATES:
            is_booked = (tech_key, template.start_time) in booked_slot_keys
            slot = _upsert_slot(
                session,
                technician_id=technician.id,
                slot_date=target_date,
                template=template,
                is_available=not is_booked,
            )
            slots_by_key[(tech_key, template.start_time)] = slot

    # 3. Booked customers & pending-confirmation visits
    for appt_spec in BOOKED_APPOINTMENT_SEEDS:
        customer = _upsert_customer(
            session,
            full_name=appt_spec.customer_name,
            phone=appt_spec.customer_phone,
            email=appt_spec.customer_email,
            preferred_language=appt_spec.preferred_language,
        )
        slot = slots_by_key[(appt_spec.technician_key, appt_spec.slot_start_time)]
        _upsert_visit(session, customer=customer, slot=slot, spec=appt_spec)

    # 4. Separate waiting-list customers & waiting-list entries
    for wl_spec in WAITING_LIST_SEEDS:
        customer = _upsert_customer(
            session,
            full_name=wl_spec.customer_name,
            phone=wl_spec.customer_phone,
            email=wl_spec.customer_email,
            preferred_language=wl_spec.preferred_language,
        )
        _upsert_waiting_list(
            session,
            customer=customer,
            requested_date=target_date,
            spec=wl_spec,
        )

    session.commit()

    # Compute exact counts scoped to the seeded records and target service date.
    tech_ids = [tech.id for tech in technicians_by_key.values()]

    customers_count = session.execute(
        select(func.count(Customer.id)).where(Customer.phone.in_(ALL_SEED_CUSTOMER_PHONES))
    ).scalar_one()
    technicians_count = session.execute(
        select(func.count(Technician.id)).where(Technician.phone.in_(SEED_TECHNICIAN_PHONES))
    ).scalar_one()
    slots_count = session.execute(
        select(func.count(TechnicianSlot.id)).where(
            TechnicianSlot.technician_id.in_(tech_ids),
            TechnicianSlot.slot_date == target_date,
        )
    ).scalar_one()
    available_slots_count = session.execute(
        select(func.count(TechnicianSlot.id)).where(
            TechnicianSlot.technician_id.in_(tech_ids),
            TechnicianSlot.slot_date == target_date,
            TechnicianSlot.is_available.is_(True),
        )
    ).scalar_one()
    booked_visits_count = session.execute(
        select(func.count(Visit.id))
        .join(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
        .where(
            TechnicianSlot.technician_id.in_(tech_ids),
            TechnicianSlot.slot_date == target_date,
        )
    ).scalar_one()
    waiting_list_count = session.execute(
        select(func.count(WaitingList.id))
        .join(Customer, WaitingList.customer_id == Customer.id)
        .where(
            Customer.phone.in_(SEED_WAITING_CUSTOMER_PHONES),
            WaitingList.requested_date == target_date,
        )
    ).scalar_one()

    return {
        "service_date": target_date.isoformat(),
        "customers": int(customers_count),
        "technicians": int(technicians_count),
        "technician_slots": int(slots_count),
        "booked_appointments": int(booked_visits_count),
        "waiting_list_entries": int(waiting_list_count),
        "available_slots": int(available_slots_count),
    }


def seed_demo_data(
    service_date: date | None = None,
    session: Session | None = None,
) -> dict[str, Any]:
    """Idempotently seed PostgreSQL demo records for the specified service date.

    Args:
        service_date: Appointment date to seed. Defaults to tomorrow in Asia/Kolkata.
        session: Optional existing SQLAlchemy session (useful for transactional tests).

    Returns:
        Summary dictionary of seeded counts for the target service date.
    """
    target_date = service_date if service_date is not None else default_service_date()

    if session is not None:
        return _seed_in_session(session, target_date)

    init_postgres_schema()
    with get_db_session() as managed_session:
        return _seed_in_session(managed_session, target_date)


def format_seed_summary(summary: dict[str, Any]) -> str:
    """Format a concise, privacy-safe summary of seeded demo records."""
    lines = [
        "=== Shramii Voice AI — Demo Data Seed Summary ===",
        f"  Service Date        : {summary['service_date']} (Asia/Kolkata)",
        f"  Customers           : {summary['customers']}",
        f"  Technicians         : {summary['technicians']}",
        f"  Technician Slots    : {summary['technician_slots']}",
        f"  Booked Appointments : {summary['booked_appointments']}",
        f"  Waiting-List Entries: {summary['waiting_list_entries']}",
        f"  Available Slots     : {summary['available_slots']}",
        "  MongoDB Seeded      : 0 (kept empty until simulated calls run)",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `python -m database.seed`."""
    parser = argparse.ArgumentParser(
        prog="python -m database.seed",
        description="Idempotently seed synthetic PostgreSQL demo data for Shramii Voice AI.",
    )
    parser.add_argument(
        "--service-date",
        type=parse_service_date,
        default=None,
        help="Target service date in YYYY-MM-DD format (defaults to tomorrow in Asia/Kolkata).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m database.seed`."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = seed_demo_data(service_date=args.service_date)
        print(format_seed_summary(summary))
        return 0
    except Exception as exc:
        print(f"Database seeding failed: {exc}", file=sys.stderr)
        return 1
    finally:
        close_all_connections()


if __name__ == "__main__":
    raise SystemExit(main())

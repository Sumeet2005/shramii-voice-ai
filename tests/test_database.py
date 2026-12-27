"""Database integration tests for PostgreSQL and MongoDB layers.

All tests operate on isolated records and roll back or delete only their own
test documents, preserving existing database volumes and records.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from typing import Any

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database.connection import (
    BUSINESS_TIMEZONE_NAME,
    get_db,
    get_db_session,
    get_engine,
    get_mongo_database,
    verify_mongo_connection,
    verify_postgres_connection,
)
from database.enums import (
    CallResponseType,
    CommunicationChannel,
    PreferredLanguage,
    SpeakerRole,
    UrgencyLevel,
    VisitStatus,
    WaitingListPriority,
    WaitingListStatus,
)
from database.init_db import REQUIRED_POSTGRES_TABLES, initialize_databases
from database.models import (
    CallResponse,
    Customer,
    Technician,
    TechnicianSlot,
    Visit,
    WaitingList,
)
from database.mongodb import (
    MONGO_COLLECTION_INDEXES,
    REQUIRED_MONGO_COLLECTIONS,
    AgentDecisionLogDocument,
    CallTranscriptDocument,
    ExtractedDetailsDocument,
    TranscriptMessage,
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
    init_mongo_collections,
)


def _unique_phone(prefix: str = "+9199") -> str:
    """Generate a unique synthetic phone number for test isolation."""
    suffix = str(uuid.uuid4().int % 10**8).zfill(8)
    return f"{prefix}{suffix}"


@pytest.fixture(scope="module", autouse=True)
def ensure_initialized_databases() -> None:
    """Ensure tables, collections, and indexes exist without resetting data."""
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


# ---------------------------------------------------------------------------
# Connection & Initialization Tests
# ---------------------------------------------------------------------------


def test_postgres_connection_and_timezone() -> None:
    """PostgreSQL should connect cleanly with Asia/Kolkata session timezone."""
    info = verify_postgres_connection()
    assert info["connected"] is True
    assert info["database"] == "shramii_voice_ai"
    assert info["timezone"] == BUSINESS_TIMEZONE_NAME

    # Verify reusable session helpers close cleanly.
    with get_db_session() as session:
        assert session.execute(select(1)).scalar_one() == 1

    gen = get_db()
    dep_session = next(gen)
    try:
        assert dep_session.execute(select(1)).scalar_one() == 1
    finally:
        gen.close()


def test_mongodb_authentication() -> None:
    """MongoDB should connect and verify authenticated credentials."""
    info = verify_mongo_connection()
    assert info["connected"] is True
    assert info["authenticated"] is True
    assert info["database"] == "shramii_voice_ai"
    assert info["authenticated_user"]


def test_postgres_tables_and_constraints_exist() -> None:
    """All six PostgreSQL tables and critical constraints must exist."""
    inspector = inspect(get_engine())
    existing_tables = set(inspector.get_table_names())
    for table_name in REQUIRED_POSTGRES_TABLES:
        assert table_name in existing_tables

    visit_uqs = {uq["name"] for uq in inspector.get_unique_constraints("visits")}
    assert "uq_visits_slot_id" in visit_uqs

    slot_uqs = {uq["name"] for uq in inspector.get_unique_constraints("technician_slots")}
    assert "uq_technician_slots_tech_date_start" in slot_uqs

    slot_cks = {ck["name"] for ck in inspector.get_check_constraints("technician_slots")}
    assert "ck_technician_slots_end_after_start" in slot_cks

    customer_uqs = {uq["name"] for uq in inspector.get_unique_constraints("customers")}
    assert "uq_customers_phone" in customer_uqs


def test_initialize_databases_is_idempotent() -> None:
    """Running full initialization repeatedly must succeed cleanly."""
    report_one = initialize_databases()
    report_two = initialize_databases()

    assert set(report_one["postgres"]["tables"]) == set(REQUIRED_POSTGRES_TABLES)
    assert report_two["postgres"]["created_tables"] == []
    assert set(report_two["mongodb"]["collections"]) == set(REQUIRED_MONGO_COLLECTIONS)
    assert report_two["mongodb"]["created_collections"] == []


# ---------------------------------------------------------------------------
# PostgreSQL Model Creation & Relationship Tests
# ---------------------------------------------------------------------------


def test_model_creation_and_relationships(db_session: Session) -> None:
    """Create all six models and verify ORM relationships and IST timestamps."""
    customer = Customer(
        full_name="Aarav Sharma",
        phone=_unique_phone(),
        email="aarav.sharma@example.com",
        preferred_language=PreferredLanguage.HINGLISH.value,
        do_not_call=False,
    )
    technician = Technician(
        full_name="Rajesh Verma",
        phone=_unique_phone(),
        specialization="Air Conditioner",
        is_active=True,
    )
    db_session.add_all([customer, technician])
    db_session.flush()

    slot = TechnicianSlot(
        technician_id=technician.id,
        slot_date=date(2027, 1, 15),
        start_time=time(10, 0),
        end_time=time(12, 0),
        is_available=False,
    )
    db_session.add(slot)
    db_session.flush()

    visit = Visit(
        customer_id=customer.id,
        slot_id=slot.id,
        appliance_type="Split AC",
        problem_description="Cooling efficiency dropped significantly",
        service_address="Flat 402, Green Park Residency, Indiranagar, Bengaluru",
        address_landmark="Near Metro Pillar 42",
        preferred_time_text="Morning 10 AM to 12 PM",
        status=VisitStatus.CONFIRMED,
    )
    waiting = WaitingList(
        customer_id=customer.id,
        requested_date=date(2027, 1, 16),
        appliance_type="Washing Machine",
        issue_description="Spin cycle vibration",
        preferred_time_text="Afternoon",
        priority=WaitingListPriority.HIGH,
        status=WaitingListStatus.WAITING,
    )
    db_session.add_all([visit, waiting])
    db_session.flush()

    # Verify all required CallResponseType variants persist cleanly.
    responses = [
        CallResponse(
            customer_id=customer.id,
            visit_id=visit.id,
            response_type=response_type,
            channel=CommunicationChannel.IVR_VOICE,
            raw_input=f"Sample input for {response_type.value}",
            pressed_key="1" if response_type == CallResponseType.CONFIRMATION else None,
        )
        for response_type in CallResponseType
    ]
    db_session.add_all(responses)
    db_session.commit()

    db_session.refresh(customer)
    db_session.refresh(technician)
    db_session.refresh(slot)
    db_session.refresh(visit)

    assert len(customer.visits) == 1
    assert customer.visits[0].id == visit.id
    assert len(customer.waiting_list_entries) == 1
    assert customer.waiting_list_entries[0].id == waiting.id
    assert len(customer.call_responses) == len(CallResponseType)
    assert len(technician.slots) == 1
    assert technician.slots[0].id == slot.id
    assert slot.visit is not None and slot.visit.id == visit.id
    assert visit.slot is not None and visit.slot.technician.id == technician.id
    assert len(visit.call_responses) == len(CallResponseType)

    assert slot.start_datetime_ist.tzinfo is not None
    assert slot.start_datetime_ist.tzname() == "IST"
    assert slot.end_datetime_ist > slot.start_datetime_ist
    assert customer.created_at.tzinfo is not None


# ---------------------------------------------------------------------------
# PostgreSQL Constraint & Scheduling Integrity Tests
# ---------------------------------------------------------------------------


def test_customer_phone_uniqueness(db_session: Session) -> None:
    """Duplicate customer phone numbers must be rejected by PostgreSQL."""
    shared_phone = _unique_phone()
    db_session.add(Customer(full_name="Customer One", phone=shared_phone))
    db_session.commit()

    db_session.add(Customer(full_name="Customer Two", phone=shared_phone))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_technician_slot_uniqueness(db_session: Session) -> None:
    """Duplicate (technician_id, slot_date, start_time) slots must be rejected."""
    tech = Technician(
        full_name="Vikram Patel",
        phone=_unique_phone(),
        specialization="Refrigerator",
    )
    db_session.add(tech)
    db_session.flush()

    slot_date = date(2027, 2, 10)
    db_session.add(
        TechnicianSlot(
            technician_id=tech.id,
            slot_date=slot_date,
            start_time=time(14, 0),
            end_time=time(16, 0),
        )
    )
    db_session.commit()

    db_session.add(
        TechnicianSlot(
            technician_id=tech.id,
            slot_date=slot_date,
            start_time=time(14, 0),
            end_time=time(15, 30),
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_slot_time_validation_valid_and_invalid(db_session: Session) -> None:
    """Slot end_time must be strictly later than start_time at the DB level."""
    tech = Technician(
        full_name="Manoj Kumar",
        phone=_unique_phone(),
        specialization="Microwave",
    )
    db_session.add(tech)
    db_session.flush()

    valid_slot = TechnicianSlot(
        technician_id=tech.id,
        slot_date=date(2027, 2, 11),
        start_time=time(9, 0),
        end_time=time(11, 0),
    )
    db_session.add(valid_slot)
    db_session.commit()
    assert valid_slot.id is not None

    # Equal start_time and end_time must fail.
    db_session.add(
        TechnicianSlot(
            technician_id=tech.id,
            slot_date=date(2027, 2, 11),
            start_time=time(12, 0),
            end_time=time(12, 0),
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # end_time earlier than start_time must fail.
    db_session.add(
        TechnicianSlot(
            technician_id=tech.id,
            slot_date=date(2027, 2, 11),
            start_time=time(15, 0),
            end_time=time(14, 0),
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_visit_slot_uniqueness_and_release_history(db_session: Session) -> None:
    """Reject double-booked slots while allowing released visits to keep history."""
    customer_one = Customer(full_name="Priya Nair", phone=_unique_phone())
    customer_two = Customer(full_name="Rohan Mehta", phone=_unique_phone())
    tech = Technician(
        full_name="Sandeep Yadav",
        phone=_unique_phone(),
        specialization="Washing Machine",
    )
    db_session.add_all([customer_one, customer_two, tech])
    db_session.flush()

    slot = TechnicianSlot(
        technician_id=tech.id,
        slot_date=date(2027, 3, 5),
        start_time=time(11, 0),
        end_time=time(13, 0),
        is_available=False,
    )
    db_session.add(slot)
    db_session.flush()

    visit_one = Visit(
        customer_id=customer_one.id,
        slot_id=slot.id,
        appliance_type="Washing Machine",
        service_address="12 MG Road, Pune",
        status=VisitStatus.CONFIRMED,
    )
    db_session.add(visit_one)
    db_session.commit()

    # Attempting to assign the same slot_id to a second visit must fail at the DB level.
    visit_conflict = Visit(
        customer_id=customer_two.id,
        slot_id=slot.id,
        appliance_type="Washing Machine",
        service_address="45 FC Road, Pune",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add(visit_conflict)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Multiple unassigned visits (slot_id=None) must be allowed.
    unassigned_a = Visit(
        customer_id=customer_one.id,
        slot_id=None,
        appliance_type="Microwave",
        service_address="12 MG Road, Pune",
        status=VisitStatus.WAITING_LIST,
    )
    unassigned_b = Visit(
        customer_id=customer_two.id,
        slot_id=None,
        appliance_type="Refrigerator",
        service_address="45 FC Road, Pune",
        status=VisitStatus.WAITING_LIST,
    )
    db_session.add_all([unassigned_a, unassigned_b])
    db_session.commit()

    # Releasing visit_one via row lock preserves visit_one and allows reassignment of slot.
    locked_slot = db_session.execute(
        select(TechnicianSlot).where(TechnicianSlot.id == slot.id).with_for_update()
    ).scalar_one()
    visit_one.status = VisitStatus.CANCELLED
    visit_one.slot_id = None
    locked_slot.is_available = True
    db_session.flush()

    reassigned_visit = Visit(
        customer_id=customer_two.id,
        slot_id=locked_slot.id,
        appliance_type="Washing Machine",
        service_address="45 FC Road, Pune",
        status=VisitStatus.CONFIRMED,
    )
    locked_slot.is_available = False
    db_session.add(reassigned_visit)
    db_session.commit()

    assert visit_one.slot_id is None
    assert visit_one.status == VisitStatus.CANCELLED
    assert reassigned_visit.slot_id == slot.id


# ---------------------------------------------------------------------------
# MongoDB Collection, Index & Document Tests
# ---------------------------------------------------------------------------


def test_mongodb_collection_initialization_and_indexes() -> None:
    """MongoDB collections and required indexes must exist and init idempotently."""
    report = init_mongo_collections()
    assert set(report["collections"]) == set(REQUIRED_MONGO_COLLECTIONS)

    db = get_mongo_database()
    existing_collections = set(db.list_collection_names())
    for coll_name in REQUIRED_MONGO_COLLECTIONS:
        assert coll_name in existing_collections

        index_info = db[coll_name].index_information()
        expected_index_names = {
            model.document["name"] for model in MONGO_COLLECTION_INDEXES[coll_name]
        }
        assert expected_index_names.issubset(set(index_info.keys()))


def test_mongodb_document_roundtrip_isolated() -> None:
    """Validate Pydantic v2 MongoDB document storage and clean up only test records."""
    synthetic_customer_id = -int(uuid.uuid4().int % 1_000_000 + 1)
    synthetic_visit_id = -int(uuid.uuid4().int % 1_000_000 + 1)
    trace_id = f"test-trace-{uuid.uuid4().hex[:12]}"

    transcript_coll = get_call_transcripts_collection()
    extracted_coll = get_extracted_details_collection()
    decision_coll = get_agent_decision_logs_collection()

    inserted_refs: list[tuple[Any, Any]] = []
    try:
        transcript_doc = CallTranscriptDocument(
            customer_id=synthetic_customer_id,
            visit_id=synthetic_visit_id,
            messages=[
                TranscriptMessage(
                    speaker=SpeakerRole.AGENT,
                    message_content="Namaste! Confirming your AC repair visit tomorrow.",
                    language=PreferredLanguage.HINGLISH.value,
                ),
                TranscriptMessage(
                    speaker=SpeakerRole.CUSTOMER,
                    message_content="Haan, kal subah 10 baje theek rahega.",
                    language=PreferredLanguage.HINGLISH.value,
                ),
            ],
            language=PreferredLanguage.HINGLISH.value,
            channel=CommunicationChannel.STREAMLIT_SIMULATOR,
            langsmith_trace_id=trace_id,
        )
        t_res = transcript_coll.insert_one(transcript_doc.to_mongo_dict())
        inserted_refs.append((transcript_coll, t_res.inserted_id))

        extracted_doc = ExtractedDetailsDocument(
            customer_id=synthetic_customer_id,
            visit_id=synthetic_visit_id,
            appliance_problem="AC not cooling properly",
            address_landmark="Near City Mall Gate 2",
            preferred_time="Tomorrow 10 AM - 12 PM",
            extracted_json={"intent": "confirm", "confidence": 0.96},
            extraction_metadata={"model": "groq-llama", "extractor_version": "1.0"},
        )
        e_res = extracted_coll.insert_one(extracted_doc.to_mongo_dict())
        inserted_refs.append((extracted_coll, e_res.inserted_id))

        decision_doc = AgentDecisionLogDocument(
            customer_id=synthetic_customer_id,
            visit_id=synthetic_visit_id,
            agent_name="escalation_supervisor",
            decision="escalate_to_human",
            reason="Customer reported electrical sparking near outdoor unit",
            requires_human=True,
            urgency_level=UrgencyLevel.CRITICAL,
            decision_metadata={"rule_triggered": "safety_hazard"},
            langsmith_trace_id=trace_id,
        )
        d_res = decision_coll.insert_one(decision_doc.to_mongo_dict())
        inserted_refs.append((decision_coll, d_res.inserted_id))

        # Verify lookups work using the indexed query patterns.
        found_transcript = transcript_coll.find_one({"_id": t_res.inserted_id})
        assert found_transcript is not None
        assert found_transcript["customer_id"] == synthetic_customer_id
        assert len(found_transcript["messages"]) == 2
        assert found_transcript["langsmith_trace_id"] == trace_id
        assert found_transcript["timestamp"].tzinfo is not None

        found_extracted = extracted_coll.find_one({"visit_id": synthetic_visit_id})
        assert found_extracted is not None
        assert found_extracted["address_landmark"] == "Near City Mall Gate 2"

        found_escalation = decision_coll.find_one(
            {
                "_id": d_res.inserted_id,
                "requires_human": True,
                "urgency_level": UrgencyLevel.CRITICAL.value,
            }
        )
        assert found_escalation is not None
        assert found_escalation["agent_name"] == "escalation_supervisor"
    finally:
        for coll, doc_id in inserted_refs:
            coll.delete_one({"_id": doc_id})

    assert transcript_coll.count_documents({"customer_id": synthetic_customer_id}) == 0
    assert extracted_coll.count_documents({"customer_id": synthetic_customer_id}) == 0
    assert decision_coll.count_documents({"customer_id": synthetic_customer_id}) == 0

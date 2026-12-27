"""Automated tests for the Shramii Voice AI Detail Agent and Detail Service.

Uses an injected deterministic fake extractor so the suite never depends on
live external Groq API calls. All PostgreSQL writes roll back cleanly and all
MongoDB test documents are explicitly deleted in teardown.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from unittest.mock import patch

import pytest
from bson import ObjectId
from pymongo.errors import PyMongoError
from sqlalchemy.orm import Session

from agents.detail_agent import (
    DetailAgent,
    GroqConfigurationError,
    GroqDetailExtractor,
    GroqSettings,
    detail_agent_node,
)
from agents.schemas.detail import (
    DetailAgentInput,
    DetailExtraction,
    DetailInputSource,
    DetailNextAction,
)
from database.connection import get_engine
from database.enums import PreferredLanguage, UrgencyLevel, VisitStatus
from database.init_db import initialize_databases
from database.models import Customer, Technician, TechnicianSlot, Visit
from database.mongodb import (
    get_call_transcripts_collection,
    get_extracted_details_collection,
)
from services import detail_service as detail_service_module
from services.call_service import (
    simulate_no_answer,
    start_call,
    submit_customer_message,
    submit_keypad_response,
)
from services.detail_service import (
    DetailEligibilityError,
    DetailService,
    can_start_detail_collection,
)
from services.scheduler import create_technician_slot, reserve_slot

DETAIL_TEST_DATE = date(2028, 9, 14)


def _unique_phone(prefix: str = "+9196") -> str:
    """Return a unique synthetic phone number for isolated test records."""
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


class FakeDetailExtractor:
    """Deterministic fake LLM extractor keyed by customer message substrings."""

    def __init__(self, responses: dict[str, DetailExtraction]) -> None:
        self._responses = responses
        self.calls: list[DetailAgentInput] = []

    @property
    def extractor_name(self) -> str:
        return "fake:deterministic-detail-extractor"

    def extract(self, agent_input: DetailAgentInput) -> DetailExtraction:
        self.calls.append(agent_input)
        msg = agent_input.customer_message.strip()
        if msg in self._responses:
            return self._responses[msg].model_copy(deep=True)
        for key, extraction in self._responses.items():
            if key.lower() in msg.lower():
                return extraction.model_copy(deep=True)
        return DetailExtraction(language=agent_input.preferred_language, confidence=0.5)


@pytest.fixture(scope="module", autouse=True)
def ensure_databases_ready() -> None:
    """Ensure PostgreSQL tables, migrations, and MongoDB collections exist."""
    initialize_databases()


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Yield an isolated SQLAlchemy session rolled back completely after each test."""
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


@pytest.fixture()
def tracked_mongo_cleanup() -> Generator[dict[str, list[str]], None, None]:
    """Track and delete only MongoDB documents created by a test."""
    registry: dict[str, list[str]] = {"extracted": [], "transcripts": []}
    try:
        yield registry
    finally:
        if registry["extracted"]:
            ext_oids = [ObjectId(i) for i in registry["extracted"] if i]
            if ext_oids:
                get_extracted_details_collection().delete_many({"_id": {"$in": ext_oids}})
        if registry["transcripts"]:
            tr_oids = [ObjectId(i) for i in registry["transcripts"] if i]
            if tr_oids:
                get_call_transcripts_collection().delete_many({"_id": {"$in": tr_oids}})


def _setup_visit(
    session: Session,
    *,
    language: str = PreferredLanguage.ENGLISH.value,
    visit_status: VisitStatus = VisitStatus.CONFIRMED,
    slot_start: time = time(10, 0),
    slot_end: time = time(11, 30),
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    """Create an isolated customer, technician, slot, and booked visit."""
    customer = Customer(
        full_name="Detail Test Customer",
        phone=_unique_phone(),
        email=f"{uuid.uuid4().hex[:8]}@example.com",
        preferred_language=language,
        do_not_call=False,
    )
    tech = Technician(
        full_name="Detail Test Tech",
        phone=_unique_phone(),
        specialization="Refrigerators and Washing Machines",
        is_active=True,
    )
    session.add_all([customer, tech])
    session.commit()

    slot = create_technician_slot(
        tech.id, DETAIL_TEST_DATE, slot_start, slot_end, session=session
    )
    visit = Visit(
        customer_id=customer.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        problem_description="Initial booking note",
        service_address="Flat 12, Sector 4, Bengaluru",
        address_landmark=None,
        preferred_time_text=None,
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)

    if visit_status != VisitStatus.PENDING_CONFIRMATION:
        visit.status = visit_status
        session.commit()

    session.refresh(customer)
    session.refresh(slot)
    session.refresh(visit)
    return customer, tech, slot, visit


# ---------------------------------------------------------------------------
# 1, 2, 3, 4 & 12. English, Hindi, Hinglish, Single-Turn All-3 & Hindi Time
# ---------------------------------------------------------------------------


def test_single_turn_english_all_three_details() -> None:
    """All three details in one English message complete collection immediately."""
    msg = (
        "My washing machine is leaking water. "
        "My landmark is near Panvel station. Tomorrow at 10 AM is suitable."
    )
    extractor = FakeDetailExtractor(
        {
            msg: DetailExtraction(
                appliance_problem="Washing machine is leaking water",
                address_landmark="Near Panvel station",
                preferred_time_text="Tomorrow at 10 AM",
                preferred_time_is_clear=True,
                language=PreferredLanguage.ENGLISH.value,
                confidence=0.96,
            )
        }
    )
    agent = DetailAgent(extractor=extractor)
    result = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=10,
            customer_message=msg,
            input_source=DetailInputSource.SPEECH_TRANSCRIPT,
            preferred_language=PreferredLanguage.ENGLISH.value,
        )
    )

    assert result.is_complete is True
    assert result.missing_fields == []
    assert result.requires_clarification is False
    assert result.requires_human is False
    assert result.next_action == DetailNextAction.HANDOFF_TO_DECISION_AGENT
    assert result.extraction.appliance_problem == "Washing machine is leaking water"
    assert result.extraction.address_landmark == "Near Panvel station"
    assert result.extraction.preferred_time_text == "Tomorrow at 10 AM"
    assert result.metadata["input_source"] == DetailInputSource.SPEECH_TRANSCRIPT.value


def test_hindi_and_hinglish_extraction_including_hindi_time() -> None:
    """Hindi (Devanagari) and Hinglish messages extract accurately with localized replies."""
    hindi_msg = "मेरा फ्रिज ठंडा नहीं कर रहा है, पनवेल स्टेशन के पास, कल सुबह 11 बजे आना ठीक रहेगा।"
    hinglish_msg = "Mera AC cool nahi kar raha, near Panvel station, kal subah 11 baje theek hai."

    extractor = FakeDetailExtractor(
        {
            hindi_msg: DetailExtraction(
                appliance_problem="फ्रिज ठंडा नहीं कर रहा है",
                address_landmark="पनवेल स्टेशन के पास",
                preferred_time_text="कल सुबह 11 बजे",
                preferred_time_is_clear=True,
                language=PreferredLanguage.HINDI.value,
                confidence=0.95,
            ),
            hinglish_msg: DetailExtraction(
                appliance_problem="AC cool nahi kar raha",
                address_landmark="Near Panvel station",
                preferred_time_text="Kal subah 11 baje",
                preferred_time_is_clear=True,
                language=PreferredLanguage.HINGLISH.value,
                confidence=0.93,
            ),
        }
    )
    agent = DetailAgent(extractor=extractor)

    hi_res = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=11,
            customer_message=hindi_msg,
            preferred_language=PreferredLanguage.HINDI.value,
        )
    )
    assert hi_res.is_complete is True
    assert hi_res.extraction.preferred_time_text == "कल सुबह 11 बजे"
    assert hi_res.extraction.preferred_time_is_clear is True
    assert "धन्यवाद" in hi_res.customer_response

    hg_res = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=12,
            customer_message=hinglish_msg,
            preferred_language=PreferredLanguage.HINGLISH.value,
        )
    )
    assert hg_res.is_complete is True
    assert hg_res.extraction.preferred_time_text == "Kal subah 11 baje"
    assert hg_res.extraction.preferred_time_is_clear is True
    assert "Dhanyavaad" in hg_res.customer_response


# ---------------------------------------------------------------------------
# 5, 6, 7, 8, 9 & 16. Multi-turn merging, missing fields, and non-fabrication
# ---------------------------------------------------------------------------


def test_multi_turn_extraction_preserves_prior_fields_and_asks_only_missing() -> None:
    """Three sequential turns accumulate all fields without overwriting prior values with null."""
    extractor = FakeDetailExtractor(
        {
            "My AC is not cooling.": DetailExtraction(
                appliance_problem="AC is not cooling",
                address_landmark=None,
                preferred_time_text=None,
                language="en",
                confidence=0.92,
            ),
            "Near Panvel railway station.": DetailExtraction(
                appliance_problem=None,
                address_landmark="Near Panvel railway station",
                preferred_time_text=None,
                language="en",
                confidence=0.94,
            ),
            "Tomorrow around 11 in the morning.": DetailExtraction(
                appliance_problem=None,
                address_landmark=None,
                preferred_time_text="Tomorrow around 11 in the morning",
                preferred_time_is_clear=True,
                language="en",
                confidence=0.95,
            ),
        }
    )
    agent = DetailAgent(extractor=extractor)

    # Turn 1: Only problem given -> asks for landmark/address.
    r1 = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=20,
            customer_message="My AC is not cooling.",
        )
    )
    assert r1.is_complete is False
    assert r1.missing_fields == ["address_landmark", "preferred_time_text"]
    assert "landmark" in r1.customer_response.lower()

    # Turn 2: Only landmark given -> preserves problem, asks only for preferred time.
    r2 = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=20,
            customer_message="Near Panvel railway station.",
            existing_extraction=r1.extraction,
        )
    )
    assert r2.is_complete is False
    assert r2.missing_fields == ["preferred_time_text"]
    assert r2.extraction.appliance_problem == "AC is not cooling"
    assert r2.extraction.address_landmark == "Near Panvel railway station"
    assert "time" in r2.customer_response.lower()

    # Turn 3: Only time given -> preserves problem + landmark, completes!
    r3 = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=20,
            customer_message="Tomorrow around 11 in the morning.",
            existing_extraction=r2.extraction,
        )
    )
    assert r3.is_complete is True
    assert r3.missing_fields == []
    assert r3.extraction.appliance_problem == "AC is not cooling"
    assert r3.extraction.address_landmark == "Near Panvel railway station"
    assert r3.extraction.preferred_time_text == "Tomorrow around 11 in the morning"


def test_missing_appliance_problem_and_placeholder_non_fabrication() -> None:
    """Placeholder values like 'N/A' or 'unknown' are coerced to None; problem is requested."""
    extractor = FakeDetailExtractor(
        {
            "Near Metro Gate 2, tomorrow at 3 PM": DetailExtraction(
                appliance_problem="N/A",
                service_address="unknown",
                address_landmark="Near Metro Gate 2",
                preferred_time_text="Tomorrow at 3 PM",
                preferred_time_is_clear=True,
                confidence=0.85,
            )
        }
    )
    agent = DetailAgent(extractor=extractor)
    result = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=21,
            customer_message="Near Metro Gate 2, tomorrow at 3 PM",
        )
    )

    assert result.is_complete is False
    assert result.extraction.appliance_problem is None
    assert result.extraction.service_address is None
    assert result.missing_fields == ["appliance_problem"]
    assert "problem" in result.customer_response.lower()


# ---------------------------------------------------------------------------
# 10 & 11. Ambiguous time validation & "After lunch, maybe" clarification
# ---------------------------------------------------------------------------


def test_ambiguous_preferred_time_and_after_lunch_maybe_clarification() -> None:
    """Ambiguous preferences like 'After lunch, maybe' preserve wording and ask clarification."""
    msg = "After lunch, maybe"
    extractor = FakeDetailExtractor(
        {
            msg: DetailExtraction(
                appliance_problem="Fridge compressor clicking",
                address_landmark="Near City Mall",
                preferred_time_text="After lunch, maybe",
                preferred_time_is_clear=True,  # Even if LLM marks clear, guardrails catch it!
                confidence=0.88,
            )
        }
    )
    agent = DetailAgent(extractor=extractor)

    first = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=30,
            customer_message=msg,
            clarification_attempts=0,
        )
    )
    assert first.is_complete is False
    assert first.requires_clarification is True
    assert first.extraction.preferred_time_text == "After lunch, maybe"
    assert first.extraction.preferred_time_is_clear is False
    assert first.next_action == DetailNextAction.ASK_FOR_CLARIFICATION
    assert "After lunch, maybe" in first.customer_response
    assert first.requires_human is False

    # Repeated unresolved ambiguity escalates for human dispatcher follow-up.
    repeated = agent.process_message(
        DetailAgentInput(
            customer_id=1,
            visit_id=30,
            customer_message=msg,
            existing_extraction=first.extraction,
            clarification_attempts=2,
        )
    )
    assert repeated.requires_clarification is True
    assert repeated.requires_human is True


# ---------------------------------------------------------------------------
# 13, 14 & 15. Burning smell, smoke/sparks safety & human-review escalation
# ---------------------------------------------------------------------------


def test_burning_smell_smoke_sparks_flag_urgent_human_review() -> None:
    """Safety hazards trigger CRITICAL urgency, safety_flags, and requires_human=True."""
    burning_msg = "There is a strong burning smell coming from the microwave near MG Road, 10 AM."
    sparks_msg = "My washing machine motor produced smoke and sparks near Orion Mall, 2 PM."

    extractor = FakeDetailExtractor(
        {
            burning_msg: DetailExtraction(
                appliance_problem="Burning smell coming from microwave",
                address_landmark="Near MG Road",
                preferred_time_text="10 AM",
                preferred_time_is_clear=True,
                confidence=0.95,
            ),
            sparks_msg: DetailExtraction(
                appliance_problem="Motor produced smoke and sparks",
                address_landmark="Near Orion Mall",
                preferred_time_text="2 PM",
                preferred_time_is_clear=True,
                confidence=0.95,
            ),
        }
    )
    agent = DetailAgent(extractor=extractor)

    burning_res = agent.process_message(
        DetailAgentInput(customer_id=1, visit_id=40, customer_message=burning_msg)
    )
    assert "burning_smell" in burning_res.extraction.safety_flags
    assert burning_res.urgency_level == UrgencyLevel.CRITICAL
    assert burning_res.requires_human is True
    assert burning_res.next_action == DetailNextAction.ESCALATE_URGENT_SAFETY
    assert "safety" in burning_res.customer_response.lower()

    sparks_res = agent.process_message(
        DetailAgentInput(customer_id=1, visit_id=41, customer_message=sparks_msg)
    )
    assert "smoke" in sparks_res.extraction.safety_flags
    assert "sparks" in sparks_res.extraction.safety_flags
    assert sparks_res.urgency_level == UrgencyLevel.CRITICAL
    assert sparks_res.requires_human is True
    assert sparks_res.next_action == DetailNextAction.ESCALATE_URGENT_SAFETY


# ---------------------------------------------------------------------------
# 17, 18, 19 & 22. PostgreSQL updates, MongoDB upsert (no duplicates), slot safety
# ---------------------------------------------------------------------------


def test_postgres_visit_update_and_mongodb_upsert_no_duplicates(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[str]],
) -> None:
    """Multi-turn DetailService updates PG Visit safely and upserts 1 MongoDB document."""
    customer, _, slot, visit = _setup_visit(db_session)
    original_slot_id = visit.slot_id
    original_address = visit.service_address

    extractor = FakeDetailExtractor(
        {
            "Washing machine stops mid-cycle": DetailExtraction(
                appliance_problem="Washing machine stops mid-cycle",
                language="en",
                confidence=0.92,
            ),
            "Opposite Indiranagar Metro": DetailExtraction(
                address_landmark="Opposite Indiranagar Metro",
                language="en",
                confidence=0.94,
            ),
            "Tomorrow between 2 PM and 4 PM": DetailExtraction(
                preferred_time_text="Tomorrow between 2 PM and 4 PM",
                preferred_time_is_clear=True,
                language="en",
                confidence=0.96,
            ),
        }
    )
    service = DetailService(extractor=extractor)

    start_out = service.start_detail_collection(customer.id, visit.id, session=db_session)
    assert "what problem" in start_out.customer_response.lower()

    o1 = service.submit_detail_message(
        start_out.state, "Washing machine stops mid-cycle", session=db_session
    )
    if o1.extraction_document_id:
        tracked_mongo_cleanup["extracted"].append(o1.extraction_document_id)

    o2 = service.submit_detail_message(
        o1.state, "Opposite Indiranagar Metro", session=db_session
    )
    o3 = service.submit_detail_message(
        o2.state, "Tomorrow between 2 PM and 4 PM", session=db_session
    )

    assert o3.is_complete is True
    assert o3.postgres_persisted is True
    assert o3.mongodb_persisted is True
    assert o3.extraction_document_id == o1.extraction_document_id

    # Verify PostgreSQL updated ONLY supplied fields and NEVER touched slot assignment.
    db_session.refresh(visit)
    db_session.refresh(slot)
    assert visit.problem_description == "Washing machine stops mid-cycle"
    assert visit.address_landmark == "Opposite Indiranagar Metro"
    assert visit.preferred_time_text == "Tomorrow between 2 PM and 4 PM"
    assert visit.service_address == original_address
    assert visit.slot_id == original_slot_id
    assert slot.is_available is False

    # Verify MongoDB upserted EXACTLY ONE document (no duplicates across 3 turns).
    coll = get_extracted_details_collection()
    doc_count = coll.count_documents({"customer_id": customer.id, "visit_id": visit.id})
    assert doc_count == 1

    doc = service.get_extracted_details(customer.id, visit.id)
    assert doc is not None
    assert doc["appliance_problem"] == "Washing machine stops mid-cycle"
    assert doc["address_landmark"] == "Opposite Indiranagar Metro"
    assert doc["preferred_time"] == "Tomorrow between 2 PM and 4 PM"
    assert doc["extracted_json"]["is_complete"] is True
    assert doc["extraction_metadata"]["turn_count"] == 3
    assert doc["extraction_metadata"]["extractor"] == "fake:deterministic-detail-extractor"
    assert len(doc["extraction_metadata"]["conversation_history"]) >= 7


# ---------------------------------------------------------------------------
# 20. MongoDB persistence failure handled explicitly
# ---------------------------------------------------------------------------


def test_mongodb_failure_preserves_postgres_updates_and_emits_warning(
    db_session: Session,
) -> None:
    """If MongoDB upsert fails after PG commit, PG stays updated and warning is returned."""
    customer, _, _, visit = _setup_visit(db_session)
    extractor = FakeDetailExtractor(
        {
            "Fridge door seal broken, near HSR BDA, tomorrow 10 AM": DetailExtraction(
                appliance_problem="Fridge door seal broken",
                address_landmark="Near HSR BDA",
                preferred_time_text="Tomorrow 10 AM",
                preferred_time_is_clear=True,
                confidence=0.95,
            )
        }
    )
    service = DetailService(extractor=extractor)
    start_out = service.start_detail_collection(customer.id, visit.id, session=db_session)

    with patch.object(
        detail_service_module,
        "get_extracted_details_collection",
        side_effect=PyMongoError("Simulated MongoDB write failure"),
    ):
        outcome = service.submit_detail_message(
            start_out.state,
            "Fridge door seal broken, near HSR BDA, tomorrow 10 AM",
            session=db_session,
        )

    assert outcome.postgres_persisted is True
    assert outcome.mongodb_persisted is False
    assert outcome.persistence_warning is not None
    assert "mongodb" in outcome.persistence_warning.lower()
    assert "password" not in outcome.persistence_warning.lower()

    db_session.refresh(visit)
    assert visit.problem_description == "Fridge door seal broken"
    assert visit.address_landmark == "Near HSR BDA"


# ---------------------------------------------------------------------------
# 21. Missing Groq API key handled cleanly without fabricating results
# ---------------------------------------------------------------------------


def test_missing_groq_api_key_raises_actionable_config_error() -> None:
    """Missing GROQ_API_KEY raises GroqConfigurationError without fabricating extraction."""
    empty_settings = GroqSettings(_env_file=None, GROQ_API_KEY=None, GROQ_MODEL="llama-3.3-70b")
    extractor = GroqDetailExtractor(settings=empty_settings)

    with pytest.raises(GroqConfigurationError) as exc_info:
        extractor.extract(
            DetailAgentInput(
                customer_id=1,
                visit_id=50,
                customer_message="My AC is not cooling.",
            )
        )
    assert "GROQ_API_KEY" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 23 & 24. Calling Agent integration (eligible vs blocked outcomes)
# ---------------------------------------------------------------------------


def test_calling_agent_handoff_allows_confirm_and_reschedule_but_blocks_cancel_and_no_answer(
    db_session: Session,
    tracked_mongo_cleanup: dict[str, list[str]],
) -> None:
    """DetailService accepts confirmed/rescheduled call outcomes and rejects cancel/no-answer."""
    service = DetailService(extractor=FakeDetailExtractor({}))

    # Confirm (Option 1) -> eligible
    c1, _, _, v1 = _setup_visit(
        db_session,
        visit_status=VisitStatus.PENDING_CONFIRMATION,
        slot_start=time(9, 0),
        slot_end=time(10, 30),
    )
    call_1 = start_call(c1.id, v1.id, session=db_session)
    if call_1.transcript_document_id:
        tracked_mongo_cleanup["transcripts"].append(call_1.transcript_document_id)
    confirm_out = submit_keypad_response(call_1.session, "1", session=db_session)
    assert can_start_detail_collection(confirm_out) is True
    detail_from_confirm = service.start_detail_collection_from_call(
        confirm_out, session=db_session
    )
    assert detail_from_confirm.state.visit_id == v1.id

    # Reschedule (Option 3) -> eligible
    c2, _, _, v2 = _setup_visit(
        db_session,
        visit_status=VisitStatus.PENDING_CONFIRMATION,
        slot_start=time(11, 0),
        slot_end=time(12, 30),
    )
    call_2 = start_call(c2.id, v2.id, session=db_session)
    if call_2.transcript_document_id:
        tracked_mongo_cleanup["transcripts"].append(call_2.transcript_document_id)
    resched_out = submit_keypad_response(call_2.session, "3", session=db_session)
    assert can_start_detail_collection(resched_out) is True
    detail_from_resched = service.start_detail_collection_from_call(
        resched_out, session=db_session
    )
    assert detail_from_resched.state.visit_id == v2.id

    # Cancellation (Option 2) -> BLOCKED
    c3, _, _, v3 = _setup_visit(
        db_session,
        visit_status=VisitStatus.PENDING_CONFIRMATION,
        slot_start=time(13, 0),
        slot_end=time(14, 30),
    )
    call_3 = start_call(c3.id, v3.id, session=db_session)
    if call_3.transcript_document_id:
        tracked_mongo_cleanup["transcripts"].append(call_3.transcript_document_id)
    cancel_out = submit_keypad_response(call_3.session, "2", session=db_session)
    assert can_start_detail_collection(cancel_out) is False
    with pytest.raises(DetailEligibilityError):
        service.start_detail_collection_from_call(cancel_out, session=db_session)

    # No-answer -> BLOCKED
    c4, _, _, v4 = _setup_visit(
        db_session,
        visit_status=VisitStatus.PENDING_CONFIRMATION,
        slot_start=time(15, 0),
        slot_end=time(16, 30),
    )
    call_4 = start_call(c4.id, v4.id, session=db_session)
    if call_4.transcript_document_id:
        tracked_mongo_cleanup["transcripts"].append(call_4.transcript_document_id)
    no_ans_out = simulate_no_answer(call_4.session, session=db_session)
    assert can_start_detail_collection(no_ans_out) is False
    with pytest.raises(DetailEligibilityError):
        service.start_detail_collection_from_call(no_ans_out, session=db_session)

    # Invalid key -> BLOCKED, and Do-Not-Call -> BLOCKED
    c5, _, _, v5 = _setup_visit(
        db_session,
        visit_status=VisitStatus.PENDING_CONFIRMATION,
        slot_start=time(17, 0),
        slot_end=time(18, 30),
    )
    call_5 = start_call(c5.id, v5.id, session=db_session)
    if call_5.transcript_document_id:
        tracked_mongo_cleanup["transcripts"].append(call_5.transcript_document_id)
    invalid_out = submit_keypad_response(call_5.session, "7", session=db_session)
    assert can_start_detail_collection(invalid_out) is False
    dnc_out = submit_customer_message(
        invalid_out.session, "Do not call me again.", session=db_session
    )
    assert can_start_detail_collection(dnc_out) is False


# ---------------------------------------------------------------------------
# 25. LangGraph node compatibility
# ---------------------------------------------------------------------------


def test_detail_agent_langgraph_node_entrypoint() -> None:
    """`detail_agent_node` accepts dict state and emits structured LangGraph state updates."""
    fake_agent = DetailAgent(
        extractor=FakeDetailExtractor(
            {
                "AC leaking near Koramangala, tomorrow 10 AM": DetailExtraction(
                    appliance_problem="AC leaking water",
                    address_landmark="Near Koramangala",
                    preferred_time_text="Tomorrow 10 AM",
                    preferred_time_is_clear=True,
                    confidence=0.95,
                )
            }
        )
    )

    output = detail_agent_node(
        {
            "customer_id": 1,
            "visit_id": 99,
            "customer_message": "AC leaking near Koramangala, tomorrow 10 AM",
            "preferred_language": PreferredLanguage.ENGLISH.value,
        },
        agent=fake_agent,
    )

    assert output["is_complete"] is True
    assert output["missing_fields"] == []
    assert output["requires_human"] is False
    assert output["next_action"] == DetailNextAction.HANDOFF_TO_DECISION_AGENT
    assert output["existing_extraction"]["appliance_problem"] == "AC leaking water"

"""Regression tests verifying single, non-duplicate assistant prompts across LangGraph & UI.

Ensures:
- Pressing 1 emits one short Calling Agent confirmation acknowledgment (no appliance question)
  and one Detail Agent appliance-problem prompt (no duplicate confirmation thank-you).
- Missing-detail follow-ups ask only for missing fields without repeating prior questions.
- English, Hindi, and Hinglish behaviour all work cleanly without duplication.
- Change-of-mind after confirmation and rescheduling flows preserve chronological history.
- Streamlit Call Simulator AppTest does not duplicate transcript messages across reruns.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import date, time
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

from agents.schemas.detail import DetailExtraction
from database.connection import get_engine
from database.enums import CallResponseType, PreferredLanguage, VisitStatus
from database.init_db import initialize_databases
from database.models import Customer, Technician, TechnicianSlot, Visit
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
    get_extracted_details_collection,
)
from graph.checkpointer import create_in_memory_checkpointer
from graph.runner import WorkflowRunner
from graph.state import InteractionStatus
from services.call_service import get_call_transcript, list_customer_call_responses
from services.detail_service import DetailService
from services.scheduler import create_technician_slot, reserve_slot
from tests.test_detail_agent import FakeDetailExtractor
from ui.pages.call_simulator import _load_display_messages

DUP_TEST_DATE = date(2029, 5, 10)


def _unique_phone(prefix: str = "+9195") -> str:
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


@pytest.fixture(scope="module", autouse=True)
def ensure_databases_ready() -> None:
    initialize_databases()


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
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
def tracked_mongo_cids() -> Generator[set[int], None, None]:
    cids: set[int] = set()
    try:
        yield cids
    finally:
        if cids:
            id_list = list(cids)
            get_call_transcripts_collection().delete_many({"customer_id": {"$in": id_list}})
            get_extracted_details_collection().delete_many({"customer_id": {"$in": id_list}})
            get_agent_decision_logs_collection().delete_many({"customer_id": {"$in": id_list}})


def _make_visit(
    session: Session,
    mongo_cids: set[int],
    *,
    language: str = PreferredLanguage.ENGLISH.value,
    start_t: time = time(10, 0),
    end_t: time = time(11, 30),
) -> tuple[Customer, Technician, TechnicianSlot, Visit]:
    cust = Customer(
        full_name="Prompt Dedup Customer",
        phone=_unique_phone(),
        preferred_language=language,
        do_not_call=False,
    )
    tech = Technician(
        full_name="Prompt Dedup Tech",
        phone=_unique_phone(),
        specialization="Refrigerators and Washing Machines",
        is_active=True,
    )
    session.add_all([cust, tech])
    session.commit()
    mongo_cids.add(cust.id)

    slot = create_technician_slot(tech.id, DUP_TEST_DATE, start_t, end_t, session=session)
    visit = Visit(
        customer_id=cust.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        problem_description="Initial booking note",
        service_address="12 Indiranagar, Bengaluru",
        address_landmark=None,
        preferred_time_text=None,
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    session.add(visit)
    session.commit()
    reserve_slot(visit.id, slot.id, session=session)
    session.refresh(visit)
    return cust, tech, slot, visit


def test_press_1_produces_one_confirmation_ack_and_one_detail_question_english(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Pressing 1 emits 1 short confirmation ack + 1 appliance question without overlap."""
    cust, _, _, visit = _make_visit(
        db_session, tracked_mongo_cids, language=PreferredLanguage.ENGLISH.value
    )
    runner = WorkflowRunner(
        detail_service=DetailService(extractor=FakeDetailExtractor({})),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(cust.id, visit.id, service_date=DUP_TEST_DATE)
    confirmed = runner.submit_menu_response(started.thread_id, "1")

    assert confirmed.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    assert confirmed.visit_status == VisitStatus.CONFIRMED.value
    # Exact single pass through calling_agent and detail_agent on the confirmation turn.
    assert confirmed.agent_execution_history == [
        "dispatcher",
        "calling_agent",
        "end_node",
        "dispatcher",
        "calling_agent",
        "detail_agent",
        "end_node",
    ]

    state = runner.get_thread_state(started.thread_id)
    messages = _load_display_messages(state)
    agent_msgs = [m["message_content"] for m in messages if m["speaker"] == "agent"]

    # 3 distinct assistant turns: (1) Greeting, (2) Short confirmation ack, (3) Detail question.
    assert len(agent_msgs) == 3
    confirm_ack = agent_msgs[1]
    detail_q = agent_msgs[2]

    # Calling Agent confirms concisely and does NOT ask for appliance details.
    assert confirm_ack == "Thank you! Your appointment is confirmed."
    assert "problem" not in confirm_ack.lower()
    assert "details" not in confirm_ack.lower()

    # Detail Agent asks the initial appliance question ONCE and does NOT repeat confirmation.
    assert (
        detail_q
        == "To help our technician prepare, please tell me what problem you are facing "
        "with your appliance."
    )
    assert "confirm" not in detail_q.lower()
    assert sum("confirmed" in m.lower() for m in agent_msgs) == 1
    assert sum("problem" in m.lower() for m in agent_msgs) == 1

    # Verify MongoDB transcript persisted the confirmation acknowledgment strictly once.
    doc_id = (state.get("call_session") or {}).get("transcript_document_id")
    assert doc_id is not None
    mongo_doc = get_call_transcript(transcript_document_id=str(doc_id))
    assert mongo_doc is not None
    assert len(mongo_doc["messages"]) == 3
    assert mongo_doc["messages"][2]["message_content"] == confirm_ack
    assert len((state.get("detail_state") or {}).get("history") or []) == 1

    # Repeated calls (simulating Streamlit reruns) produce identical deduplicated history.
    assert _load_display_messages(state) == messages


def test_missing_detail_followup_asks_only_for_missing_fields_without_repeats(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Multi-turn detail collection asks only for missing fields and never repeats questions."""
    cust, _, _, visit = _make_visit(
        db_session, tracked_mongo_cids, language=PreferredLanguage.ENGLISH.value
    )
    runner = WorkflowRunner(
        detail_service=DetailService(
            extractor=FakeDetailExtractor(
                {
                    "My washing machine is leaking water.": DetailExtraction(
                        appliance_problem="Washing machine is leaking water",
                        confidence=0.95,
                    ),
                    "Near Indiranagar Metro Station.": DetailExtraction(
                        address_landmark="Near Indiranagar Metro Station",
                        confidence=0.95,
                    ),
                    "Tomorrow at 10 AM.": DetailExtraction(
                        preferred_time_text="Tomorrow at 10 AM",
                        preferred_time_is_clear=True,
                        confidence=0.96,
                    ),
                }
            )
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(cust.id, visit.id, service_date=DUP_TEST_DATE)
    runner.submit_menu_response(started.thread_id, "1")

    t1 = runner.submit_customer_message(
        started.thread_id, "My washing machine is leaking water."
    )
    assert t1.missing_fields == ["address_landmark", "preferred_time_text"]
    assert "landmark" in t1.final_response.lower()
    assert "what problem" not in t1.final_response.lower()

    t2 = runner.submit_customer_message(started.thread_id, "Near Indiranagar Metro Station.")
    assert t2.missing_fields == ["preferred_time_text"]
    assert "time" in t2.final_response.lower()
    assert "landmark" not in t2.final_response.lower()
    assert "what problem" not in t2.final_response.lower()

    t3 = runner.submit_customer_message(started.thread_id, "Tomorrow at 10 AM.")
    assert t3.interaction_status == InteractionStatus.COMPLETED
    assert t3.missing_fields == []

    state = runner.get_thread_state(started.thread_id)
    messages = _load_display_messages(state)
    agent_msgs = [m["message_content"] for m in messages if m["speaker"] == "agent"]

    # Every assistant prompt appears strictly once (no duplicates anywhere in history).
    assert len(agent_msgs) == len(set(agent_msgs))
    assert sum("what problem you are facing" in m.lower() for m in agent_msgs) == 1
    assert (
        sum("share your service address or a nearby landmark" in m.lower() for m in agent_msgs)
        == 1
    )
    assert sum("what time would be convenient" in m.lower() for m in agent_msgs) == 1


def test_hindi_confirmation_and_detail_collection_no_duplicate_prompts(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Hindi customers receive 1 short confirmation ack + 1 appliance problem prompt."""
    cust, _, _, visit = _make_visit(
        db_session, tracked_mongo_cids, language=PreferredLanguage.HINDI.value
    )
    hindi_detail = "वॉशिंग मशीन से पानी लीक हो रहा है, पनवेल स्टेशन के पास, कल सुबह 11 बजे।"
    runner = WorkflowRunner(
        detail_service=DetailService(
            extractor=FakeDetailExtractor(
                {
                    hindi_detail: DetailExtraction(
                        appliance_problem="वॉशिंग मशीन से पानी लीक हो रहा है",
                        address_landmark="पनवेल स्टेशन के पास",
                        preferred_time_text="कल सुबह 11 बजे",
                        preferred_time_is_clear=True,
                        language=PreferredLanguage.HINDI.value,
                        confidence=0.96,
                    )
                }
            )
        ),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(cust.id, visit.id, service_date=DUP_TEST_DATE)
    confirmed = runner.submit_menu_response(started.thread_id, "1")
    assert confirmed.visit_status == VisitStatus.CONFIRMED.value

    state_after_confirm = runner.get_thread_state(started.thread_id)
    messages_after_confirm = _load_display_messages(state_after_confirm)
    agent_msgs = [
        m["message_content"] for m in messages_after_confirm if m["speaker"] == "agent"
    ]
    assert len(agent_msgs) == 3

    hi_confirm = agent_msgs[1]
    hi_detail_q = agent_msgs[2]

    # Hindi Calling Agent confirms without asking about problem details.
    assert hi_confirm == "धन्यवाद! आपकी अपॉइंटमेंट की पुष्टि हो गई है।"
    assert "समस्या" not in hi_confirm

    # Hindi Detail Agent asks about the problem without repeating confirmation thank-you.
    assert (
        hi_detail_q
        == "हमारे तकनीशियन की तैयारी के लिए, कृपया बताएँ कि आपके उपकरण में क्या समस्या आ रही है।"
    )
    assert "पुष्टि" not in hi_detail_q

    # Verify MongoDB call_transcripts persisted Hindi confirmation strictly once.
    hi_doc_id = (state_after_confirm.get("call_session") or {}).get("transcript_document_id")
    hi_mongo_doc = get_call_transcript(transcript_document_id=str(hi_doc_id))
    assert hi_mongo_doc is not None
    assert len(hi_mongo_doc["messages"]) == 3
    assert hi_mongo_doc["messages"][2]["message_content"] == hi_confirm
    assert len((state_after_confirm.get("detail_state") or {}).get("history") or []) == 1

    done = runner.submit_customer_message(started.thread_id, hindi_detail)
    assert done.interaction_status == InteractionStatus.COMPLETED
    assert done.visit_status == VisitStatus.CONFIRMED.value


def test_hinglish_confirmation_and_detail_collection_no_duplicate_prompts(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Hinglish customers receive 1 short confirmation ack + 1 detail prompt persisted once."""
    cust, _, _, visit = _make_visit(
        db_session, tracked_mongo_cids, language=PreferredLanguage.HINGLISH.value
    )
    runner = WorkflowRunner(
        detail_service=DetailService(extractor=FakeDetailExtractor({})),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(cust.id, visit.id, service_date=DUP_TEST_DATE)
    confirmed = runner.submit_menu_response(started.thread_id, "1")
    assert confirmed.visit_status == VisitStatus.CONFIRMED.value

    state = runner.get_thread_state(started.thread_id)
    messages = _load_display_messages(state)
    agent_msgs = [m["message_content"] for m in messages if m["speaker"] == "agent"]
    assert len(agent_msgs) == 3

    hg_confirm = agent_msgs[1]
    hg_detail_q = agent_msgs[2]
    assert hg_confirm == "Dhanyavaad! Aapki appointment confirm ho gayi hai."
    assert "problem" not in hg_confirm.lower()
    assert (
        hg_detail_q
        == "Hamare technician ki taiyari ke liye, kripya batayein ki aapke appliance mein "
        "kya problem aa rahi hai."
    )
    assert "confirm" not in hg_detail_q.lower()

    hg_doc_id = (state.get("call_session") or {}).get("transcript_document_id")
    hg_mongo_doc = get_call_transcript(transcript_document_id=str(hg_doc_id))
    assert hg_mongo_doc is not None
    assert len(hg_mongo_doc["messages"]) == 3
    assert hg_mongo_doc["messages"][2]["message_content"] == hg_confirm
    assert len((state.get("detail_state") or {}).get("history") or []) == 1


def test_invalid_key_and_no_answer_remain_unaffected_without_duplicate_prompts(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Invalid key 7 and no-answer preserve visit status and emit single clean replies."""
    cust_inv, _, _, visit_inv = _make_visit(
        db_session,
        tracked_mongo_cids,
        language=PreferredLanguage.HINDI.value,
        start_t=time(13, 0),
        end_t=time(14, 30),
    )
    runner = WorkflowRunner(
        detail_service=DetailService(extractor=FakeDetailExtractor({})),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    s_inv = runner.start_workflow(cust_inv.id, visit_inv.id, service_date=DUP_TEST_DATE)
    inv_res = runner.submit_menu_response(s_inv.thread_id, "7")
    assert inv_res.visit_status == VisitStatus.PENDING_CONFIRMATION.value
    assert inv_res.interaction_status == InteractionStatus.AWAITING_CUSTOMER
    inv_msgs = _load_display_messages(runner.get_thread_state(s_inv.thread_id))
    assert len([m for m in inv_msgs if m["speaker"] == "agent"]) == 2

    cust_na, _, _, visit_na = _make_visit(
        db_session,
        tracked_mongo_cids,
        language=PreferredLanguage.HINDI.value,
        start_t=time(15, 0),
        end_t=time(16, 30),
    )
    s_na = runner.start_workflow(cust_na.id, visit_na.id, service_date=DUP_TEST_DATE)
    na_res = runner.simulate_no_answer(s_na.thread_id)
    assert na_res.visit_status == VisitStatus.PENDING_CONFIRMATION.value
    assert na_res.interaction_status == InteractionStatus.COMPLETED
    na_msgs = _load_display_messages(runner.get_thread_state(s_na.thread_id))
    assert len([m for m in na_msgs if m["speaker"] == "agent"]) == 2


def test_change_of_mind_and_rescheduling_still_work_with_clean_chronological_history(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Confirm -> 'Actually, I will not be home.' -> Reschedule preserves audit & clean order."""
    cust, tech, slot_orig, visit = _make_visit(
        db_session,
        tracked_mongo_cids,
        language=PreferredLanguage.ENGLISH.value,
        start_t=time(9, 0),
        end_t=time(10, 30),
    )
    slot_alt = create_technician_slot(
        tech.id, DUP_TEST_DATE, time(15, 0), time(16, 30), session=db_session
    )
    runner = WorkflowRunner(
        detail_service=DetailService(extractor=FakeDetailExtractor({})),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )

    started = runner.start_workflow(cust.id, visit.id, service_date=DUP_TEST_DATE)
    runner.submit_menu_response(started.thread_id, "1")

    reconsidered = runner.submit_customer_message(
        started.thread_id, "Actually, I will not be home."
    )
    assert reconsidered.visit_status == VisitStatus.RESCHEDULE_REQUESTED.value
    assert any(s["slot_id"] == slot_alt.id for s in reconsidered.alternative_slots)

    rescheduled = runner.accept_reschedule_slot(started.thread_id, slot_alt.id)
    assert rescheduled.interaction_status == InteractionStatus.COMPLETED
    assert rescheduled.visit_status == VisitStatus.RESCHEDULED.value
    assert rescheduled.assigned_slot_id == slot_alt.id

    db_session.refresh(visit)
    db_session.refresh(slot_orig)
    db_session.refresh(slot_alt)
    assert visit.slot_id == slot_alt.id
    assert slot_orig.is_available is True
    assert slot_alt.is_available is False

    responses = list_customer_call_responses(cust.id, visit.id, session=db_session)
    assert [r.response_type for r in responses] == [
        CallResponseType.CONFIRMATION,
        CallResponseType.RESCHEDULING,
    ]

    # Verify chronological ordering: Detail opening prompt appears BEFORE customer's
    # subsequent "Actually, I will not be home." interruption, with zero duplicates!
    state = runner.get_thread_state(started.thread_id)
    messages = _load_display_messages(state)
    contents = [m["message_content"] for m in messages]
    detail_idx = next(i for i, c in enumerate(contents) if "what problem you are facing" in c)
    interruption_idx = next(
        i for i, c in enumerate(contents) if "Actually, I will not be home." in c
    )
    assert detail_idx < interruption_idx
    assert len(contents) == len(set(contents))


def test_call_simulator_apptest_press_1_no_duplicate_messages_across_reruns(
    db_session: Session,
    tracked_mongo_cids: set[int],
) -> None:
    """Call Simulator UI via AppTest renders 1 ack + 1 problem prompt and stays deduped on rerun."""
    cust, tech, slot, visit = _make_visit(
        db_session, tracked_mongo_cids, language=PreferredLanguage.ENGLISH.value
    )
    runner = WorkflowRunner(
        detail_service=DetailService(extractor=FakeDetailExtractor({})),
        session_getter=lambda: db_session,
        checkpointer=create_in_memory_checkpointer(),
    )
    callable_item = {
        "customer_id": cust.id,
        "customer_name": cust.full_name,
        "masked_phone": "+91 •••••• 0000",
        "preferred_language": cust.preferred_language,
        "do_not_call": False,
        "visit_id": visit.id,
        "appliance_type": visit.appliance_type,
        "problem_description": visit.problem_description or "",
        "service_address": visit.service_address,
        "address_landmark": "",
        "preferred_time_text": "",
        "visit_status": visit.status.value,
        "slot_id": slot.id,
        "slot_date": DUP_TEST_DATE.isoformat(),
        "slot_window": "10:00–11:30 IST",
        "technician_name": tech.full_name,
    }

    with (
        patch("ui.pages.call_simulator.get_callable_customers", return_value=[callable_item]),
        patch("ui.pages.call_simulator.get_workflow_runner", return_value=runner),
    ):
        at = AppTest.from_string(
            "from ui.styles import apply_theme_styles\n"
            "from ui.pages.call_simulator import render_call_simulator_page\n"
            "apply_theme_styles()\n"
            "render_call_simulator_page()\n",
            default_timeout=20,
        )
        at.run()
        assert not at.exception

        start_btn = next(b for b in at.button if b.label == "Start Simulated Call")
        start_btn.click().run()
        assert not at.exception

        confirm_btn = next(b for b in at.button if b.label == "1 · Confirm")
        confirm_btn.click().run()
        assert not at.exception

        rendered_first = "\n".join(m.value for m in at.markdown)
        assert rendered_first.count("Thank you! Your appointment is confirmed.") == 1
        assert (
            rendered_first.count(
                "To help our technician prepare, please tell me what problem you are facing"
            )
            == 1
        )
        assert "Thank you for confirming your appointment." not in rendered_first
        assert "Let me collect a few details about your appliance problem." not in rendered_first

        # Trigger an additional Streamlit rerun and confirm zero duplication.
        at.run()
        assert not at.exception
        rendered_rerun = "\n".join(m.value for m in at.markdown)
        assert rendered_rerun.count("Thank you! Your appointment is confirmed.") == 1
        assert (
            rendered_rerun.count(
                "To help our technician prepare, please tell me what problem you are facing"
            )
            == 1
        )

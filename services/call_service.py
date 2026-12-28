"""Service layer orchestrating the Calling Agent with PostgreSQL and MongoDB.

Provides a Streamlit-independent simulation interface to start customer calls,
submit keypad or natural-language responses, simulate no-answer events, persist
audit records in PostgreSQL, delegate slot release to `services.scheduler`, and
store chronological transcripts in MongoDB.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo.errors import PyMongoError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from agents.calling_agent import CallingAgent, normalize_language
from agents.intent_classifier import IntentClassifier
from agents.schemas.calling import (
    CallingAgentInput,
    CallingAgentResult,
    CallMessage,
    CallNextAction,
    CallOutcome,
    CallSession,
    CallStage,
    CustomerIntentClassification,
)
from database.connection import get_db_session, now_ist
from database.enums import (
    CallResponseType,
    CommunicationChannel,
    SpeakerRole,
    VisitStatus,
)
from database.models import CallResponse, Customer, TechnicianSlot, Visit
from database.mongodb import CallTranscriptDocument, get_call_transcripts_collection
from rag.qa_service import RAGService
from rag.schemas import RAGAnswerResult, RAGQueryInput
from services.scheduler import SchedulingError, VisitNotFound, release_slot

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Service-Level Exceptions
# ---------------------------------------------------------------------------


class CallServiceError(Exception):
    """Base exception for Calling Agent service failures."""


class CustomerNotFound(CallServiceError):
    """Raised when a customer ID does not exist in PostgreSQL."""


class CustomerDoNotCallError(CallServiceError):
    """Raised when an automated call is attempted for a do-not-call customer."""


class InvalidCallStateError(CallServiceError):
    """Raised on invalid visit statuses or repeated/ended call state transitions."""


class CallPersistenceError(CallServiceError):
    """Raised when PostgreSQL persistence fails during call processing."""


# ---------------------------------------------------------------------------
# State Constants
# ---------------------------------------------------------------------------

NON_CALLABLE_VISIT_STATUSES: frozenset[VisitStatus] = frozenset(
    {
        VisitStatus.CANCELLED,
        VisitStatus.COMPLETED,
        VisitStatus.NO_SHOW,
    }
)

ENDED_CALL_STAGES: frozenset[CallStage] = frozenset(
    {
        CallStage.CANCELLED,
        CallStage.DO_NOT_CALL,
        CallStage.NO_ANSWER,
        CallStage.COMPLETED,
    }
)


@contextmanager
def _session_scope(session: Session | None) -> Generator[Session, None, None]:
    """Use caller-provided session or manage a fresh PostgreSQL session."""
    if session is not None:
        yield session
        return
    with get_db_session() as managed:
        yield managed


class CallService:
    """Orchestrates CallingAgent turns with PostgreSQL, Scheduler, and MongoDB."""

    def __init__(self, agent: CallingAgent | None = None) -> None:
        self._agent = agent or CallingAgent()

    @property
    def agent(self) -> CallingAgent:
        """Return the configured `CallingAgent` instance."""
        return self._agent

    def start_call(
        self,
        customer_id: int,
        visit_id: int | None = None,
        *,
        channel: CommunicationChannel = CommunicationChannel.STREAMLIT_SIMULATOR,
        langsmith_trace_id: str | None = None,
        session: Session | None = None,
    ) -> CallOutcome:
        """Initialize a simulated outbound call for a customer and upcoming visit."""
        with _session_scope(session) as db:
            customer = db.get(Customer, customer_id)
            if customer is None:
                raise CustomerNotFound(f"Customer {customer_id} was not found.")

            if customer.do_not_call:
                raise CustomerDoNotCallError(
                    f"Customer {customer.id} has do_not_call enabled and cannot be contacted."
                )

            visit = self._resolve_visit_for_call(db, customer_id=customer.id, visit_id=visit_id)

            if visit.status in NON_CALLABLE_VISIT_STATUSES:
                raise InvalidCallStateError(
                    f"Visit {visit.id} has status '{visit.status.value}' and cannot be called."
                )

            lang = normalize_language(customer.preferred_language)
            greeting = self._agent.build_greeting(language=lang)
            greeting_msg = CallMessage(
                speaker=SpeakerRole.AGENT,
                message_content=greeting,
                language=lang,
                timestamp=now_ist(),
            )

            slot = visit.slot
            call_session = CallSession(
                customer_id=customer.id,
                customer_name=customer.full_name,
                visit_id=visit.id,
                slot_id=visit.slot_id,
                appliance_type=visit.appliance_type,
                appointment_date=slot.slot_date if slot is not None else None,
                start_time=slot.start_time if slot is not None else None,
                end_time=slot.end_time if slot is not None else None,
                language=lang,
                channel=channel,
                stage=CallStage.AWAITING_MENU_CHOICE,
                visit_status=visit.status,
                invalid_attempts=0,
                langsmith_trace_id=langsmith_trace_id,
                messages=[greeting_msg],
                started_at=greeting_msg.timestamp,
                updated_at=greeting_msg.timestamp,
            )

            mongo_ok, doc_id, warning = self._persist_transcript_create(call_session)
            call_session.transcript_document_id = doc_id

            return CallOutcome(
                session=call_session,
                agent_result=None,
                call_response_id=None,
                visit_status=visit.status,
                slot_id=visit.slot_id,
                do_not_call=customer.do_not_call,
                postgres_persisted=True,
                mongodb_persisted=mongo_ok,
                transcript_document_id=doc_id,
                persistence_warning=warning,
                reply_message=greeting,
                next_stage=call_session.stage,
                next_action=CallNextAction.WAIT_FOR_CUSTOMER,
            )

    def submit_keypad_response(
        self,
        call_session: CallSession,
        pressed_key: str,
        *,
        session: Session | None = None,
    ) -> CallOutcome:
        """Process a customer keypad input (e.g., '1', '2', '3', '7')."""
        cleaned_key = pressed_key.strip()
        return self._process_interaction(
            call_session=call_session,
            pressed_key=cleaned_key,
            raw_input=cleaned_key,
            no_answer=False,
            session=session,
        )

    def submit_customer_message(
        self,
        call_session: CallSession,
        message: str,
        *,
        precomputed_classification: CustomerIntentClassification | None = None,
        session: Session | None = None,
    ) -> CallOutcome:
        """Process a natural-language customer response during an active call."""
        cleaned_message = message.strip()
        return self._process_interaction(
            call_session=call_session,
            pressed_key=None,
            raw_input=cleaned_message,
            no_answer=False,
            precomputed_classification=precomputed_classification,
            session=session,
        )

    def simulate_no_answer(
        self,
        call_session: CallSession,
        *,
        note: str = "Call rang without customer answer.",
        session: Session | None = None,
    ) -> CallOutcome:
        """Record a simulated no-answer event without altering appointment status."""
        return self._process_interaction(
            call_session=call_session,
            pressed_key=None,
            raw_input=note,
            no_answer=True,
            session=session,
        )

    def get_call_transcript(
        self,
        transcript_document_id: str | None = None,
        *,
        customer_id: int | None = None,
        visit_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Retrieve a persisted conversation transcript from MongoDB."""
        coll = get_call_transcripts_collection()
        if transcript_document_id is not None:
            try:
                object_id = ObjectId(transcript_document_id)
            except InvalidId:
                return None
            return coll.find_one({"_id": object_id})

        query: dict[str, Any] = {}
        if customer_id is not None:
            query["customer_id"] = customer_id
        if visit_id is not None:
            query["visit_id"] = visit_id
        if not query:
            return None
        return coll.find_one(query, sort=[("timestamp", -1)])

    def list_customer_call_responses(
        self,
        customer_id: int,
        visit_id: int | None = None,
        *,
        session: Session | None = None,
    ) -> list[CallResponse]:
        """Return persisted PostgreSQL `CallResponse` audit records chronologically."""
        with _session_scope(session) as db:
            stmt = select(CallResponse).where(CallResponse.customer_id == customer_id)
            if visit_id is not None:
                stmt = stmt.where(CallResponse.visit_id == visit_id)
            stmt = stmt.order_by(CallResponse.created_at.asc(), CallResponse.id.asc())
            return list(db.execute(stmt).scalars().all())

    def answer_customer_question_via_rag(
        self,
        call_session: CallSession,
        customer_question: str,
        *,
        rag_service: RAGService | None = None,
        log_handoff: bool | None = None,
        safety_classifier: IntentClassifier | None = None,
    ) -> tuple[RAGAnswerResult, CallOutcome]:
        """Answer a customer question raised during a call using grounded RAG.

        Preserves customer and visit identity, appends the assistant's grounded
        answer (with source note when supported) to the existing chronological
        MongoDB transcript, optionally logs standalone human handoffs to
        `agent_decision_logs`, and does NOT create duplicate PostgreSQL
        `CallResponse` records.
        """
        active_rag = rag_service or RAGService()
        conversation_context = [
            f"{m.speaker}: {m.message_content}" for m in call_session.messages[-6:]
        ]

        query_payload = RAGQueryInput(
            customer_id=call_session.customer_id,
            visit_id=call_session.visit_id,
            customer_question=customer_question,
            preferred_language=call_session.language,
            conversation_context=conversation_context,
            trace_id=call_session.langsmith_trace_id,
        )
        if safety_classifier is not None:
            rag_result = active_rag.answer_question(
                query_payload,
                log_handoff=log_handoff,
                safety_classifier=safety_classifier,
            )
        else:
            rag_result = active_rag.answer_question(
                query_payload,
                log_handoff=log_handoff,
            )

        # Build transcript message including source references when supported.
        transcript_text = rag_result.answer
        if rag_result.is_supported and rag_result.source_references:
            sources_str = ", ".join(
                f"{ref.source_file} ({ref.section})" for ref in rag_result.source_references
            )
            transcript_text = f"{rag_result.answer}\n[Sources: {sources_str}]"

        rag_reply_msg = CallMessage(
            speaker=SpeakerRole.AGENT,
            message_content=transcript_text,
            language=rag_result.response_language,
            timestamp=now_ist(),
        )
        call_session.messages.append(rag_reply_msg)
        call_session.stage = CallStage.AWAITING_MENU_CHOICE
        call_session.updated_at = rag_reply_msg.timestamp

        mongo_ok, doc_id, warning = self._persist_transcript_append(
            call_session=call_session,
            new_messages=[rag_reply_msg],
        )
        if doc_id is not None:
            call_session.transcript_document_id = doc_id

        outcome = CallOutcome(
            session=call_session,
            agent_result=None,
            call_response_id=None,
            visit_status=call_session.visit_status,
            slot_id=call_session.slot_id,
            do_not_call=False,
            postgres_persisted=True,
            mongodb_persisted=mongo_ok,
            transcript_document_id=call_session.transcript_document_id,
            persistence_warning=warning,
            reply_message=rag_result.answer,
            next_stage=call_session.stage,
            next_action=CallNextAction.WAIT_FOR_CUSTOMER,
        )
        return rag_result, outcome

    # -----------------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------------

    def _resolve_visit_for_call(
        self,
        db: Session,
        *,
        customer_id: int,
        visit_id: int | None,
    ) -> Visit:
        """Load the explicit visit or the customer's next upcoming active visit."""
        if visit_id is not None:
            visit = db.execute(
                select(Visit)
                .options(selectinload(Visit.slot))
                .where(Visit.id == visit_id, Visit.customer_id == customer_id)
            ).scalar_one_or_none()
            if visit is None:
                raise VisitNotFound(
                    f"Visit {visit_id} was not found for customer {customer_id}."
                )
            return visit

        upcoming_visit = db.execute(
            select(Visit)
            .options(selectinload(Visit.slot))
            .outerjoin(TechnicianSlot, Visit.slot_id == TechnicianSlot.id)
            .where(
                Visit.customer_id == customer_id,
                Visit.status.notin_(NON_CALLABLE_VISIT_STATUSES),
            )
            .order_by(
                TechnicianSlot.slot_date.asc().nullslast(),
                TechnicianSlot.start_time.asc().nullslast(),
                Visit.id.asc(),
            )
            .limit(1)
        ).scalar_one_or_none()

        if upcoming_visit is None:
            # Distinguish between having no visits vs only cancelled/completed visits.
            any_visit = db.execute(
                select(Visit)
                .where(Visit.customer_id == customer_id)
                .order_by(Visit.updated_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            if any_visit is not None and any_visit.status in NON_CALLABLE_VISIT_STATUSES:
                raise InvalidCallStateError(
                    f"Customer {customer_id} has no active callable visit "
                    f"(latest visit #{any_visit.id} is '{any_visit.status.value}')."
                )
            raise VisitNotFound(f"No upcoming visit found for customer {customer_id}.")

        return upcoming_visit

    def _process_interaction(
        self,
        *,
        call_session: CallSession,
        pressed_key: str | None,
        raw_input: str | None,
        no_answer: bool,
        precomputed_classification: CustomerIntentClassification | None = None,
        session: Session | None,
    ) -> CallOutcome:
        """Validate state, run CallingAgent, persist PostgreSQL then MongoDB."""
        if call_session.stage in ENDED_CALL_STAGES:
            raise InvalidCallStateError(
                f"Call session {call_session.session_id} has already ended "
                f"in stage '{call_session.stage.value}'."
            )

        with _session_scope(session) as db:
            customer = db.get(Customer, call_session.customer_id)
            if customer is None:
                raise CustomerNotFound(f"Customer {call_session.customer_id} was not found.")

            if customer.do_not_call:
                raise CustomerDoNotCallError(
                    f"Customer {customer.id} has do_not_call enabled and cannot be contacted."
                )

            visit = db.execute(
                select(Visit)
                .options(selectinload(Visit.slot))
                .where(Visit.id == call_session.visit_id, Visit.customer_id == customer.id)
            ).scalar_one_or_none()
            if visit is None:
                raise VisitNotFound(
                    f"Visit {call_session.visit_id} was not found for customer {customer.id}."
                )

            if visit.status in NON_CALLABLE_VISIT_STATUSES:
                raise InvalidCallStateError(
                    f"Visit {visit.id} is '{visit.status.value}' and cannot accept call updates."
                )

            recent_context = [
                f"{m.speaker}: {m.message_content}" for m in call_session.messages[-6:]
            ]
            agent_input = CallingAgentInput(
                customer_id=customer.id,
                visit_id=visit.id,
                current_stage=call_session.stage,
                current_visit_status=visit.status,
                language=call_session.language,
                channel=call_session.channel,
                raw_input=raw_input,
                pressed_key=pressed_key,
                no_answer=no_answer,
                invalid_attempts=call_session.invalid_attempts,
                appliance_type=visit.appliance_type,
                customer_name=customer.full_name,
                conversation_context=recent_context,
                precomputed_classification=precomputed_classification,
                langsmith_trace_id=call_session.langsmith_trace_id,
            )
            agent_result = self._agent.handle_input(agent_input)

            # Reject duplicate confirmation when already confirmed in detail collection.
            if (
                agent_result.response_type == CallResponseType.CONFIRMATION
                and visit.status == VisitStatus.CONFIRMED
                and call_session.stage == CallStage.DETAIL_COLLECTION
            ):
                raise InvalidCallStateError(
                    f"Visit {visit.id} is already confirmed; repeated confirmation is not allowed."
                )

            # Persist PostgreSQL changes atomically (reusing scheduler for cancellations).
            call_response_id, released_slot_id = self._persist_postgres_interaction(
                db=db,
                customer=customer,
                visit=visit,
                call_session=call_session,
                agent_result=agent_result,
            )

            # Refresh authoritative PostgreSQL state.
            db.refresh(customer)
            db.refresh(visit)

            # Build chronological transcript messages for this turn.
            turn_messages: list[CallMessage] = []
            if no_answer:
                turn_messages.append(
                    CallMessage(
                        speaker=SpeakerRole.SYSTEM,
                        message_content=agent_result.raw_input or "No answer from customer.",
                        language=agent_result.language,
                        timestamp=now_ist(),
                    )
                )
            else:
                customer_text = (raw_input or pressed_key or "").strip() or "(empty input)"
                turn_messages.append(
                    CallMessage(
                        speaker=SpeakerRole.CUSTOMER,
                        message_content=customer_text,
                        language=agent_result.language,
                        timestamp=now_ist(),
                    )
                )

            agent_reply_msg = CallMessage(
                speaker=SpeakerRole.AGENT,
                message_content=agent_result.reply_message,
                language=agent_result.language,
                timestamp=now_ist(),
            )
            turn_messages.append(agent_reply_msg)

            # Update in-memory session snapshot.
            call_session.messages.extend(turn_messages)
            call_session.stage = agent_result.next_stage
            call_session.visit_status = visit.status
            call_session.slot_id = visit.slot_id
            if agent_result.response_type == CallResponseType.INVALID_KEY:
                call_session.invalid_attempts += 1
            call_session.updated_at = agent_reply_msg.timestamp

            # Persist transcript to MongoDB without rolling back PostgreSQL on failure.
            mongo_ok, doc_id, warning = self._persist_transcript_append(
                call_session=call_session,
                new_messages=turn_messages,
            )
            if doc_id is not None:
                call_session.transcript_document_id = doc_id

            return CallOutcome(
                session=call_session,
                agent_result=agent_result,
                call_response_id=call_response_id,
                visit_status=visit.status,
                slot_id=visit.slot_id,
                released_slot_id=released_slot_id,
                do_not_call=customer.do_not_call,
                postgres_persisted=True,
                mongodb_persisted=mongo_ok,
                transcript_document_id=call_session.transcript_document_id,
                persistence_warning=warning,
                reply_message=agent_result.reply_message,
                next_stage=agent_result.next_stage,
                next_action=agent_result.next_action,
            )

    def _persist_postgres_interaction(
        self,
        *,
        db: Session,
        customer: Customer,
        visit: Visit,
        call_session: CallSession,
        agent_result: CallingAgentResult,
    ) -> tuple[int, int | None]:
        """Atomically persist CallResponse, customer flags, and visit/slot updates."""
        released_slot_id: int | None = None
        try:
            call_response = CallResponse(
                customer_id=customer.id,
                visit_id=visit.id,
                response_type=agent_result.response_type,
                channel=call_session.channel,
                raw_input=agent_result.raw_input,
                pressed_key=agent_result.pressed_key,
            )
            db.add(call_response)

            if agent_result.should_mark_do_not_call:
                customer.do_not_call = True

            if (
                agent_result.response_type == CallResponseType.RESCHEDULING
                and agent_result.pressed_key is None
                and (
                    call_session.stage == CallStage.AWAITING_RESCHEDULE_TIME
                    or (
                        agent_result.slot_preference is not None
                        and agent_result.slot_preference.has_any_constraint()
                    )
                )
            ):
                pref_text = (
                    agent_result.slot_preference.raw_time_expression
                    if (
                        agent_result.slot_preference is not None
                        and agent_result.slot_preference.raw_time_expression
                    )
                    else agent_result.raw_input
                )
                if pref_text:
                    visit.preferred_time_text = pref_text[:150]

            db.flush()
            call_response_id = call_response.id

            if agent_result.should_release_slot:
                # Delegate cancellation + slot release to the scheduling service so
                # slot locking, history preservation, and availability stay unified.
                sched_result = release_slot(
                    visit.id,
                    final_status=VisitStatus.CANCELLED,
                    session=db,
                )
                released_slot_id = sched_result.previous_slot_id
            else:
                if agent_result.target_visit_status is not None:
                    visit.status = agent_result.target_visit_status
                db.commit()

            return call_response_id, released_slot_id
        except SchedulingError:
            db.rollback()
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error(
                "PostgreSQL persistence failed during call interaction: %s",
                type(exc).__name__,
            )
            raise CallPersistenceError(
                f"Failed to persist call response in PostgreSQL ({type(exc).__name__})."
            ) from exc

    def _persist_transcript_create(
        self,
        call_session: CallSession,
    ) -> tuple[bool, str | None, str | None]:
        """Insert initial transcript document in MongoDB, warning cleanly on failure."""
        try:
            coll = get_call_transcripts_collection()
            doc = CallTranscriptDocument(
                customer_id=call_session.customer_id,
                visit_id=call_session.visit_id,
                messages=[m.to_transcript_message() for m in call_session.messages],
                language=call_session.language,
                channel=call_session.channel,
                langsmith_trace_id=call_session.langsmith_trace_id,
                timestamp=call_session.started_at,
            )
            inserted = coll.insert_one(doc.to_mongo_dict())
            return True, str(inserted.inserted_id), None
        except PyMongoError as exc:
            logger.warning(
                "MongoDB transcript creation failed (%s); continuing with warning.",
                type(exc).__name__,
            )
            return (
                False,
                None,
                (
                    "Call initialized, but MongoDB transcript persistence failed "
                    f"({type(exc).__name__}); transcript sync should be retried."
                ),
            )

    def _persist_transcript_append(
        self,
        *,
        call_session: CallSession,
        new_messages: list[CallMessage],
    ) -> tuple[bool, str | None, str | None]:
        """Append new chronological messages to MongoDB transcript or insert if missing."""
        try:
            coll = get_call_transcripts_collection()
            if call_session.transcript_document_id:
                serialized = [
                    m.to_transcript_message().model_dump(mode="python") for m in new_messages
                ]
                coll.update_one(
                    {"_id": ObjectId(call_session.transcript_document_id)},
                    {
                        "$push": {"messages": {"$each": serialized}},
                        "$set": {"timestamp": call_session.updated_at},
                    },
                )
                return True, call_session.transcript_document_id, None

            # Initial insert failed earlier or was omitted; write full session transcript now.
            doc = CallTranscriptDocument(
                customer_id=call_session.customer_id,
                visit_id=call_session.visit_id,
                messages=[m.to_transcript_message() for m in call_session.messages],
                language=call_session.language,
                channel=call_session.channel,
                langsmith_trace_id=call_session.langsmith_trace_id,
                timestamp=call_session.updated_at,
            )
            inserted = coll.insert_one(doc.to_mongo_dict())
            return True, str(inserted.inserted_id), None
        except (PyMongoError, InvalidId) as exc:
            logger.warning(
                "MongoDB transcript persistence failed after PostgreSQL commit (%s).",
                type(exc).__name__,
            )
            return (
                False,
                call_session.transcript_document_id,
                (
                    "PostgreSQL call response was persisted, but MongoDB transcript "
                    f"persistence failed ({type(exc).__name__}); retry transcript sync."
                ),
            )


# ---------------------------------------------------------------------------
# Module-Level Convenience Simulation Interface (for Streamlit & Future Graph)
# ---------------------------------------------------------------------------

_default_call_service = CallService()


def start_call(
    customer_id: int,
    visit_id: int | None = None,
    *,
    channel: CommunicationChannel = CommunicationChannel.STREAMLIT_SIMULATOR,
    langsmith_trace_id: str | None = None,
    session: Session | None = None,
) -> CallOutcome:
    """Start a simulated outbound call for a customer."""
    return _default_call_service.start_call(
        customer_id=customer_id,
        visit_id=visit_id,
        channel=channel,
        langsmith_trace_id=langsmith_trace_id,
        session=session,
    )


def submit_keypad_response(
    call_session: CallSession,
    pressed_key: str,
    *,
    session: Session | None = None,
) -> CallOutcome:
    """Submit a keypad selection during an active simulated call."""
    return _default_call_service.submit_keypad_response(
        call_session=call_session,
        pressed_key=pressed_key,
        session=session,
    )


def submit_customer_message(
    call_session: CallSession,
    message: str,
    *,
    session: Session | None = None,
) -> CallOutcome:
    """Submit a natural-language customer utterance during an active simulated call."""
    return _default_call_service.submit_customer_message(
        call_session=call_session,
        message=message,
        session=session,
    )


def simulate_no_answer(
    call_session: CallSession,
    *,
    note: str = "Call rang without customer answer.",
    session: Session | None = None,
) -> CallOutcome:
    """Simulate a no-answer outcome for an active call."""
    return _default_call_service.simulate_no_answer(
        call_session=call_session,
        note=note,
        session=session,
    )


def get_call_transcript(
    transcript_document_id: str | None = None,
    *,
    customer_id: int | None = None,
    visit_id: int | None = None,
) -> dict[str, Any] | None:
    """Retrieve a stored conversation transcript from MongoDB."""
    return _default_call_service.get_call_transcript(
        transcript_document_id=transcript_document_id,
        customer_id=customer_id,
        visit_id=visit_id,
    )


def list_customer_call_responses(
    customer_id: int,
    visit_id: int | None = None,
    *,
    session: Session | None = None,
) -> list[CallResponse]:
    """List PostgreSQL `CallResponse` audit rows for a customer/visit."""
    return _default_call_service.list_customer_call_responses(
        customer_id=customer_id,
        visit_id=visit_id,
        session=session,
    )


def answer_customer_question_via_rag(
    call_session: CallSession,
    customer_question: str,
    *,
    rag_service: RAGService | None = None,
    log_handoff: bool | None = None,
) -> tuple[RAGAnswerResult, CallOutcome]:
    """Answer a call-time customer question via grounded RAG and update MongoDB transcript."""
    return _default_call_service.answer_customer_question_via_rag(
        call_session=call_session,
        customer_question=customer_question,
        rag_service=rag_service,
        log_handoff=log_handoff,
    )

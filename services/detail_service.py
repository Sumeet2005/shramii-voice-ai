"""Service layer orchestrating the Detail Agent with PostgreSQL and MongoDB.

Validates customer and visit eligibility (including Calling Agent handoffs),
runs multi-turn structured extraction via `DetailAgent`, updates only supplied
visit detail columns in PostgreSQL without touching technician slot assignments,
and upserts one logical document per `(customer_id, visit_id)` in MongoDB's
`extracted_details` collection.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from pymongo.errors import PyMongoError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agents.calling_agent import normalize_language
from agents.detail_agent import DetailAgent, DetailExtractor
from agents.schemas.calling import CallNextAction, CallOutcome
from agents.schemas.detail import (
    DetailAgentInput,
    DetailCollectionOutcome,
    DetailConversationState,
    DetailConversationTurn,
    DetailExtraction,
    DetailInputSource,
    DetailNextAction,
)
from database.connection import get_db_session, now_ist
from database.enums import SpeakerRole, UrgencyLevel, VisitStatus
from database.models import Customer, Visit
from database.mongodb import ExtractedDetailsDocument, get_extracted_details_collection
from services.call_service import CustomerDoNotCallError, CustomerNotFound
from services.scheduler import VisitNotFound

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Service Exceptions & Eligibility Constants
# ---------------------------------------------------------------------------


class DetailServiceError(Exception):
    """Base exception for Detail Service failures."""


class DetailEligibilityError(DetailServiceError):
    """Raised when a call outcome or visit is not eligible for detail collection."""


class DetailPersistenceError(DetailServiceError):
    """Raised when PostgreSQL persistence fails while saving extracted details."""


ELIGIBLE_CALL_NEXT_ACTIONS: frozenset[CallNextAction] = frozenset(
    {
        CallNextAction.PROCEED_TO_DETAIL_COLLECTION,
        CallNextAction.COLLECT_RESCHEDULE_PREFERENCE,
    }
)

NON_ELIGIBLE_VISIT_STATUSES: frozenset[VisitStatus] = frozenset(
    {
        VisitStatus.CANCELLED,
        VisitStatus.COMPLETED,
        VisitStatus.NO_SHOW,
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


def can_start_detail_collection(call_outcome: CallOutcome) -> bool:
    """Return True only when a Calling Agent outcome permits detail collection."""
    if call_outcome.do_not_call:
        return False
    if call_outcome.visit_status in NON_ELIGIBLE_VISIT_STATUSES:
        return False
    return call_outcome.next_action in ELIGIBLE_CALL_NEXT_ACTIONS


class DetailService:
    """Orchestrates DetailAgent extraction with PostgreSQL and MongoDB persistence."""

    def __init__(
        self,
        agent: DetailAgent | None = None,
        *,
        extractor: DetailExtractor | None = None,
    ) -> None:
        if agent is not None:
            self._agent = agent
        else:
            self._agent = DetailAgent(extractor=extractor)

    def start_detail_collection(
        self,
        customer_id: int,
        visit_id: int,
        *,
        langsmith_trace_id: str | None = None,
        session: Session | None = None,
    ) -> DetailCollectionOutcome:
        """Initialize a multi-turn detail-collection session for an eligible visit."""
        with _session_scope(session) as db:
            customer, visit = self._load_and_validate_entities(
                db, customer_id=customer_id, visit_id=visit_id
            )

            lang = normalize_language(customer.preferred_language)
            opening_prompt = self._agent.build_opening_prompt(language=lang)
            now = now_ist()

            opening_turn = DetailConversationTurn(
                speaker=SpeakerRole.AGENT,
                message_content=opening_prompt,
                language=lang,
                input_source=DetailInputSource.TYPED_TEXT,
                timestamp=now,
            )

            state = DetailConversationState(
                customer_id=customer.id,
                visit_id=visit.id,
                preferred_language=lang,
                extracted=DetailExtraction(language=lang),
                history=[opening_turn],
                turn_count=0,
                clarification_attempts=0,
                is_complete=False,
                requires_human=False,
                langsmith_trace_id=langsmith_trace_id,
                updated_at=now,
            )

            return DetailCollectionOutcome(
                state=state,
                agent_result=None,
                customer_response=opening_prompt,
                is_complete=False,
                missing_fields=["appliance_problem", "address_landmark", "preferred_time_text"],
                requires_clarification=False,
                requires_human=False,
                urgency_level=UrgencyLevel.LOW,
                next_action=DetailNextAction.ASK_FOR_MISSING_DETAILS,
                postgres_updated_fields=[],
                postgres_persisted=True,
                mongodb_persisted=True,
                extraction_document_id=None,
                persistence_warning=None,
            )

    def start_detail_collection_from_call(
        self,
        call_outcome: CallOutcome,
        *,
        session: Session | None = None,
    ) -> DetailCollectionOutcome:
        """Begin detail collection strictly after confirmation or reschedule outcomes."""
        if not can_start_detail_collection(call_outcome):
            raise DetailEligibilityError(
                f"Detail collection is not permitted after next_action="
                f"'{call_outcome.next_action.value}' and visit_status="
                f"'{call_outcome.visit_status.value}'."
            )
        return self.start_detail_collection(
            customer_id=call_outcome.session.customer_id,
            visit_id=call_outcome.session.visit_id,
            langsmith_trace_id=call_outcome.session.langsmith_trace_id,
            session=session,
        )

    def submit_detail_message(
        self,
        state: DetailConversationState,
        customer_message: str,
        *,
        input_source: DetailInputSource = DetailInputSource.TYPED_TEXT,
        session: Session | None = None,
    ) -> DetailCollectionOutcome:
        """Extract details from a customer turn and persist to PostgreSQL and MongoDB."""
        with _session_scope(session) as db:
            customer, visit = self._load_and_validate_entities(
                db, customer_id=state.customer_id, visit_id=state.visit_id
            )

            agent_input = DetailAgentInput(
                customer_id=customer.id,
                visit_id=visit.id,
                customer_message=customer_message,
                conversation_history=list(state.history),
                existing_extraction=state.extracted,
                input_source=input_source,
                preferred_language=state.preferred_language,
                clarification_attempts=state.clarification_attempts,
                langsmith_trace_id=state.langsmith_trace_id,
            )

            result = self._agent.process_message(agent_input)

            # 1. Persist only newly supplied non-null fields to PostgreSQL Visit.
            updated_fields = self._update_postgres_visit_details(
                db=db,
                visit=visit,
                extraction=result.extraction,
            )

            # 2. Update multi-turn state history and counters.
            customer_turn = DetailConversationTurn(
                speaker=SpeakerRole.CUSTOMER,
                message_content=agent_input.customer_message,
                language=result.extraction.language,
                input_source=input_source,
                timestamp=now_ist(),
            )
            agent_turn = DetailConversationTurn(
                speaker=SpeakerRole.AGENT,
                message_content=result.customer_response,
                language=result.extraction.language,
                input_source=DetailInputSource.TYPED_TEXT,
                timestamp=now_ist(),
            )
            state.history.extend([customer_turn, agent_turn])
            state.extracted = result.extraction
            state.turn_count += 1
            if result.requires_clarification:
                state.clarification_attempts += 1
            state.is_complete = result.is_complete
            state.requires_human = result.requires_human
            state.updated_at = agent_turn.timestamp

            # 3. Upsert single logical extraction document in MongoDB.
            mongo_ok, doc_id, warning = self._upsert_mongo_extraction(
                state=state,
                result_metadata=result.metadata,
                is_complete=result.is_complete,
                requires_human=result.requires_human,
            )
            if doc_id is not None:
                state.extraction_document_id = doc_id

            return DetailCollectionOutcome(
                state=state,
                agent_result=result,
                customer_response=result.customer_response,
                is_complete=result.is_complete,
                missing_fields=result.missing_fields,
                requires_clarification=result.requires_clarification,
                requires_human=result.requires_human,
                urgency_level=result.urgency_level,
                next_action=result.next_action,
                postgres_updated_fields=updated_fields,
                postgres_persisted=True,
                mongodb_persisted=mongo_ok,
                extraction_document_id=state.extraction_document_id,
                persistence_warning=warning,
            )

    def get_extracted_details(
        self,
        customer_id: int,
        visit_id: int,
    ) -> dict[str, Any] | None:
        """Retrieve the persisted `extracted_details` document for a visit from MongoDB."""
        coll = get_extracted_details_collection()
        return coll.find_one({"customer_id": customer_id, "visit_id": visit_id})

    # -----------------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _load_and_validate_entities(
        db: Session,
        *,
        customer_id: int,
        visit_id: int,
    ) -> tuple[Customer, Visit]:
        """Load and verify Customer and Visit eligibility for detail collection."""
        customer = db.get(Customer, customer_id)
        if customer is None:
            raise CustomerNotFound(f"Customer {customer_id} was not found.")
        if customer.do_not_call:
            raise CustomerDoNotCallError(
                f"Customer {customer.id} has do_not_call enabled and cannot be contacted."
            )

        visit = db.execute(
            select(Visit).where(Visit.id == visit_id, Visit.customer_id == customer.id)
        ).scalar_one_or_none()
        if visit is None:
            raise VisitNotFound(
                f"Visit {visit_id} was not found for customer {customer.id}."
            )
        if visit.status in NON_ELIGIBLE_VISIT_STATUSES:
            raise DetailEligibilityError(
                f"Visit {visit.id} has status '{visit.status.value}' and is not eligible "
                "for detail collection."
            )
        return customer, visit

    @staticmethod
    def _update_postgres_visit_details(
        *,
        db: Session,
        visit: Visit,
        extraction: DetailExtraction,
    ) -> list[str]:
        """Update only non-null customer-supplied visit detail columns in PostgreSQL."""
        updated_fields: list[str] = []
        try:
            if extraction.appliance_problem is not None:
                visit.problem_description = extraction.appliance_problem
                updated_fields.append("problem_description")
            if extraction.service_address is not None:
                visit.service_address = extraction.service_address
                updated_fields.append("service_address")
            if extraction.address_landmark is not None:
                visit.address_landmark = extraction.address_landmark[:255]
                updated_fields.append("address_landmark")
            if extraction.preferred_time_text is not None:
                visit.preferred_time_text = extraction.preferred_time_text[:150]
                updated_fields.append("preferred_time_text")

            db.commit()
            db.refresh(visit)
            return updated_fields
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error(
                "PostgreSQL update failed during detail persistence: %s",
                type(exc).__name__,
            )
            raise DetailPersistenceError(
                f"Failed to update visit details in PostgreSQL ({type(exc).__name__})."
            ) from exc

    @staticmethod
    def _upsert_mongo_extraction(
        *,
        state: DetailConversationState,
        result_metadata: dict[str, Any],
        is_complete: bool,
        requires_human: bool,
    ) -> tuple[bool, str | None, str | None]:
        """Idempotently upsert one `extracted_details` document per (customer_id, visit_id)."""
        try:
            coll = get_extracted_details_collection()
            extraction = state.extracted

            extracted_payload = extraction.model_dump(mode="json")
            extracted_payload["is_complete"] = is_complete
            extracted_payload["requires_human"] = requires_human

            metadata_payload: dict[str, Any] = {
                "session_id": state.session_id,
                "turn_count": state.turn_count,
                "clarification_attempts": state.clarification_attempts,
                "extractor": result_metadata.get("extractor"),
                "input_source": result_metadata.get("input_source"),
                "langsmith_trace_id": state.langsmith_trace_id,
                "conversation_history": [
                    turn.model_dump(mode="json") for turn in state.history
                ],
            }

            doc = ExtractedDetailsDocument(
                customer_id=state.customer_id,
                visit_id=state.visit_id,
                appliance_problem=extraction.appliance_problem,
                address_landmark=extraction.address_landmark,
                preferred_time=extraction.preferred_time_text,
                extracted_json=extracted_payload,
                extraction_metadata=metadata_payload,
                timestamp=state.updated_at,
            )

            filter_query = {
                "customer_id": state.customer_id,
                "visit_id": state.visit_id,
            }
            upsert_res = coll.update_one(
                filter_query,
                {"$set": doc.to_mongo_dict()},
                upsert=True,
            )
            if upsert_res.upserted_id is not None:
                doc_id = str(upsert_res.upserted_id)
            else:
                existing = coll.find_one(filter_query, {"_id": 1})
                doc_id = (
                    str(existing["_id"])
                    if existing is not None
                    else state.extraction_document_id
                )
            return True, doc_id, None
        except PyMongoError as exc:
            logger.warning(
                "MongoDB extracted_details upsert failed after PostgreSQL commit (%s).",
                type(exc).__name__,
            )
            return (
                False,
                state.extraction_document_id,
                (
                    "PostgreSQL visit details were updated, but MongoDB extracted_details "
                    f"persistence failed ({type(exc).__name__}); retry extraction sync."
                ),
            )

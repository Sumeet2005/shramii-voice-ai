"""MongoDB collection schemas, index definitions, and initialization helpers."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pymongo import ASCENDING, DESCENDING, IndexModel
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import CollectionInvalid

from database.connection import get_mongo_database, now_ist
from database.enums import CommunicationChannel, PreferredLanguage, SpeakerRole, UrgencyLevel

CALL_TRANSCRIPTS_COLLECTION = "call_transcripts"
EXTRACTED_DETAILS_COLLECTION = "extracted_details"
AGENT_DECISION_LOGS_COLLECTION = "agent_decision_logs"

REQUIRED_MONGO_COLLECTIONS: tuple[str, ...] = (
    CALL_TRANSCRIPTS_COLLECTION,
    EXTRACTED_DETAILS_COLLECTION,
    AGENT_DECISION_LOGS_COLLECTION,
)

RESOLVED_HUMAN_REVIEW_STATUSES: tuple[str, ...] = (
    "resolved",
    "approved",
    "rejected",
)


def unresolved_human_escalation_filter(
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a MongoDB query matching historical escalations still awaiting review."""
    base: dict[str, Any] = {
        "requires_human": True,
        "$or": [
            {"decision_metadata.human_review_status": {"$exists": False}},
            {"decision_metadata.human_review_status": None},
            {"decision_metadata.human_review_status": "pending"},
        ],
    }
    if extra:
        return {"$and": [base, extra]}
    return base


def resolved_human_escalation_filter(
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a MongoDB query matching historical escalations already resolved."""
    base: dict[str, Any] = {
        "requires_human": True,
        "decision_metadata.human_review_status": {
            "$in": list(RESOLVED_HUMAN_REVIEW_STATUSES)
        },
    }
    if extra:
        return {"$and": [base, extra]}
    return base


class TranscriptMessage(BaseModel):
    """Single conversation turn inside a call transcript."""

    model_config = ConfigDict(use_enum_values=True)

    speaker: SpeakerRole
    message_content: str = Field(min_length=1)
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    timestamp: datetime = Field(default_factory=now_ist)


class CallTranscriptDocument(BaseModel):
    """MongoDB document schema for the `call_transcripts` collection."""

    model_config = ConfigDict(use_enum_values=True)

    customer_id: int
    visit_id: int | None = None
    messages: list[TranscriptMessage] = Field(default_factory=list)
    language: str = Field(default=PreferredLanguage.ENGLISH.value)
    channel: CommunicationChannel = Field(default=CommunicationChannel.IVR_VOICE)
    langsmith_trace_id: str | None = None
    timestamp: datetime = Field(default_factory=now_ist)

    def to_mongo_dict(self) -> dict[str, Any]:
        """Serialize into a PyMongo-ready document dictionary."""
        return self.model_dump(mode="python")


class ExtractedDetailsDocument(BaseModel):
    """MongoDB document schema for the `extracted_details` collection."""

    model_config = ConfigDict(use_enum_values=True)

    customer_id: int
    visit_id: int | None = None
    appliance_problem: str | None = None
    address_landmark: str | None = None
    preferred_time: str | None = None
    extracted_json: dict[str, Any] = Field(default_factory=dict)
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=now_ist)

    def to_mongo_dict(self) -> dict[str, Any]:
        """Serialize into a PyMongo-ready document dictionary."""
        return self.model_dump(mode="python")


class AgentDecisionLogDocument(BaseModel):
    """MongoDB document schema for the `agent_decision_logs` collection."""

    model_config = ConfigDict(use_enum_values=True)

    customer_id: int
    visit_id: int | None = None
    agent_name: str = Field(min_length=1)
    decision: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    requires_human: bool = False
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.LOW)
    decision_metadata: dict[str, Any] = Field(default_factory=dict)
    langsmith_trace_id: str | None = None
    timestamp: datetime = Field(default_factory=now_ist)

    def to_mongo_dict(self) -> dict[str, Any]:
        """Serialize into a PyMongo-ready document dictionary."""
        return self.model_dump(mode="python")


MONGO_COLLECTION_INDEXES: dict[str, list[IndexModel]] = {
    CALL_TRANSCRIPTS_COLLECTION: [
        IndexModel(
            [("customer_id", ASCENDING), ("timestamp", DESCENDING)],
            name="idx_call_transcripts_customer_ts",
        ),
        IndexModel(
            [("visit_id", ASCENDING), ("timestamp", DESCENDING)],
            name="idx_call_transcripts_visit_ts",
        ),
        IndexModel(
            [("langsmith_trace_id", ASCENDING)],
            name="idx_call_transcripts_trace_id",
            sparse=True,
        ),
    ],
    EXTRACTED_DETAILS_COLLECTION: [
        IndexModel(
            [("customer_id", ASCENDING), ("timestamp", DESCENDING)],
            name="idx_extracted_details_customer_ts",
        ),
        IndexModel(
            [("visit_id", ASCENDING), ("timestamp", DESCENDING)],
            name="idx_extracted_details_visit_ts",
        ),
    ],
    AGENT_DECISION_LOGS_COLLECTION: [
        IndexModel(
            [("customer_id", ASCENDING), ("timestamp", DESCENDING)],
            name="idx_agent_decision_logs_customer_ts",
        ),
        IndexModel(
            [("visit_id", ASCENDING), ("timestamp", DESCENDING)],
            name="idx_agent_decision_logs_visit_ts",
        ),
        IndexModel(
            [
                ("requires_human", ASCENDING),
                ("urgency_level", ASCENDING),
                ("timestamp", DESCENDING),
            ],
            name="idx_agent_decision_logs_human_escalation",
        ),
        IndexModel(
            [("agent_name", ASCENDING), ("timestamp", DESCENDING)],
            name="idx_agent_decision_logs_agent_ts",
        ),
        IndexModel(
            [("langsmith_trace_id", ASCENDING)],
            name="idx_agent_decision_logs_trace_id",
            sparse=True,
        ),
    ],
}


def get_call_transcripts_collection(
    db: Database[dict[str, Any]] | None = None,
) -> Collection[dict[str, Any]]:
    """Return the `call_transcripts` MongoDB collection."""
    target_db = db if db is not None else get_mongo_database()
    return target_db[CALL_TRANSCRIPTS_COLLECTION]


def get_extracted_details_collection(
    db: Database[dict[str, Any]] | None = None,
) -> Collection[dict[str, Any]]:
    """Return the `extracted_details` MongoDB collection."""
    target_db = db if db is not None else get_mongo_database()
    return target_db[EXTRACTED_DETAILS_COLLECTION]


def get_agent_decision_logs_collection(
    db: Database[dict[str, Any]] | None = None,
) -> Collection[dict[str, Any]]:
    """Return the `agent_decision_logs` MongoDB collection."""
    target_db = db if db is not None else get_mongo_database()
    return target_db[AGENT_DECISION_LOGS_COLLECTION]


def init_mongo_collections(
    db: Database[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Idempotently create required MongoDB collections and their indexes."""
    target_db = db if db is not None else get_mongo_database()
    existing_collections = set(target_db.list_collection_names())

    created_collections: list[str] = []
    existing_retained: list[str] = []
    ensured_indexes: dict[str, list[str]] = {}

    for collection_name in REQUIRED_MONGO_COLLECTIONS:
        if collection_name not in existing_collections:
            try:
                target_db.create_collection(collection_name)
                created_collections.append(collection_name)
            except CollectionInvalid:
                existing_retained.append(collection_name)
        else:
            existing_retained.append(collection_name)

        collection = target_db[collection_name]
        index_models = MONGO_COLLECTION_INDEXES.get(collection_name, [])
        if index_models:
            created_names = collection.create_indexes(index_models)
            ensured_indexes[collection_name] = sorted(created_names)
        else:
            ensured_indexes[collection_name] = []

    return {
        "database": target_db.name,
        "collections": list(REQUIRED_MONGO_COLLECTIONS),
        "created_collections": created_collections,
        "existing_collections": existing_retained,
        "indexes": ensured_indexes,
    }

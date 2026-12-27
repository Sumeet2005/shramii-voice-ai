"""Pydantic v2 schemas for the Shramii Voice AI grounded RAG system."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from database.enums import PreferredLanguage, UrgencyLevel


class SourceReference(BaseModel):
    """Citation metadata identifying a retrieved knowledge-base chunk."""

    chunk_id: str
    source_file: str
    document_type: str
    section: str
    language: str = "bilingual"
    relevance_score: float = Field(ge=0.0, le=1.0)


class RetrievedChunk(BaseModel):
    """Single retrieved knowledge-base passage with calibrated relevance score."""

    chunk_id: str
    content: str
    source_file: str
    document_type: str
    section: str
    language: str = "bilingual"
    document_version: str
    distance: float | None = None
    relevance_score: float = Field(ge=0.0, le=1.0)


class RetrievalResult(BaseModel):
    """Structured result returned by `KnowledgeRetriever.retrieve`."""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    rejected_chunks: list[RetrievedChunk] = Field(default_factory=list)
    is_supported: bool
    top_score: float = Field(default=0.0, ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    reason: str
    trace_id: str | None = None


class RAGQueryInput(BaseModel):
    """Validated customer question input accepted by `RAGService`."""

    model_config = ConfigDict(use_enum_values=False)

    customer_id: int | None = None
    visit_id: int | None = None
    customer_question: str = Field(min_length=1)
    preferred_language: str = Field(default=PreferredLanguage.ENGLISH.value)
    conversation_context: list[str] = Field(default_factory=list)
    trace_id: str | None = None

    @field_validator("customer_question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_question must not be empty.")
        return cleaned


class RawRAGAnswerOutput(BaseModel):
    """Strict JSON Schema output bound to `ChatGroq.with_structured_output`."""

    answer: str = Field(
        description="Grounded customer-facing response derived strictly from retrieved context."
    )
    is_supported: bool = Field(
        description="True ONLY when retrieved context directly answers the customer's question."
    )
    cited_chunk_ids: list[str] = Field(
        description="Exact chunk_id values from the provided context that support the answer."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score in [0.0, 1.0] based strictly on retrieved evidence.",
    )
    requires_human: bool = Field(
        description="True if the question is unsupported, unclear, or requires human assistance."
    )
    handoff_reason: str | None = Field(
        description="Clear explanation when requires_human is true, otherwise null."
    )


class RAGAnswerResult(BaseModel):
    """Validated end-to-end RAG answer or human-handoff response."""

    model_config = ConfigDict(use_enum_values=False)

    answer: str = Field(min_length=1)
    is_supported: bool
    source_references: list[SourceReference] = Field(default_factory=list)
    top_relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    response_language: str = Field(default=PreferredLanguage.ENGLISH.value)
    requires_human: bool = False
    handoff_reason: str | None = None
    urgency_level: UrgencyLevel = Field(default=UrgencyLevel.LOW)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    trace_id: str | None = None
    decision_log_id: str | None = None


class IngestionSummary(BaseModel):
    """Summary returned by `python -m rag.ingestion`."""

    collection_name: str
    persist_directory: str
    embedding_model: str
    files_processed: list[str] = Field(default_factory=list)
    chunks_upserted: int = 0
    stale_chunks_removed: int = 0
    total_collection_documents: int = 0
    document_versions: dict[str, str] = Field(default_factory=dict)

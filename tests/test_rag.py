"""Comprehensive automated tests for the Shramii Voice AI grounded RAG system.

Uses deterministic offline embeddings and fake generators so normal test runs
never depend on external Groq API calls or network downloads. All PostgreSQL
writes roll back cleanly, ChromaDB uses pytest's `tmp_path`, and MongoDB test
documents are explicitly tracked and deleted on teardown.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Generator
from datetime import date, time
from pathlib import Path
from unittest.mock import patch

import chromadb
import pytest
from bson import ObjectId
from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session

from agents.llm_config import DEFAULT_GROQ_MODEL, GroqConfigurationError, GroqSettings
from database.connection import get_engine
from database.enums import (
    CallResponseType,
    PreferredLanguage,
    SpeakerRole,
    UrgencyLevel,
    VisitStatus,
)
from database.init_db import initialize_databases
from database.models import Customer, Technician, Visit
from database.mongodb import (
    get_agent_decision_logs_collection,
    get_call_transcripts_collection,
)
from rag.ingestion import ingest_knowledge_base
from rag.knowledge_base import (
    DEFAULT_DOCUMENTS_DIR,
    ChromaPersistenceError,
    EmptyKnowledgeDocumentError,
    KnowledgeBaseFileError,
    get_vector_store,
    load_all_knowledge_documents,
    load_and_split_document,
)
from rag.qa_service import (
    GroqRAGAnswerGenerator,
    RAGGenerationError,
    RAGService,
)
from rag.retriever import KnowledgeRetriever, cosine_distance_to_relevance
from rag.schemas import RAGQueryInput, RawRAGAnswerOutput, RetrievedChunk
from services.call_service import (
    answer_customer_question_via_rag,
    get_call_transcript,
    list_customer_call_responses,
    start_call,
    submit_customer_message,
)
from services.scheduler import create_technician_slot, reserve_slot

RAG_TEST_DATE = date(2028, 10, 18)


def _unique_phone(prefix: str = "+9195") -> str:
    return f"{prefix}{str(uuid.uuid4().int % 10**8).zfill(8)}"


class DeterministicMultilingualEmbeddings(Embeddings):
    """Offline normalized topic-vector embeddings supporting English & Hindi tests."""

    _CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
        ("drainage", "drain", "ड्रेनेज", "पानी न निकलने", "washing machine", "वॉशिंग मशीन"),
        ("leakage", "leaking", "water leak", "रिसाव", "लीकेज", "रिसने"),
        ("refrigerator", "fridge", "फ्रिज", "रेफ्रिजरेटर", "cooling", "कूलिंग"),
        ("air conditioner", "ac", "एसी", "एयर कंडीशनर"),
        ("microwave", "heating", "माइक्रोवेव", "गर्म"),
        ("cancel", "cancelled", "रद्द", "press 2"),
        ("reschedule", "रीशेड्यूल", "press 3"),
        ("confirm", "confirmation", "पुष्टि", "press 1"),
        ("waiting list", "waiting-list", "प्रतीक्षा सूची", "priority", "प्राथमिकता"),
        ("spare part", "spare-part", "स्पेयर पार्ट्स", "inspection", "जांच"),
        ("burning", "smoke", "sparks", "जलने", "धुआँ", "चिंगारी"),
        ("do not call", "कॉल न करें"),
        ("price", "cost", "estimate", "₹", "खर्च", "शुल्क", "कीमत"),
        ("human", "specialist", "मानव", "विशेषज्ञ"),
        ("time slot", "preferred time", "पसंदीदा समय", "स्लॉट", "शेड्यूलिंग"),
        ("landmark", "address", "लैंडमार्क", "पता", "technician", "तकनीशियन"),
    )

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        hash_buckets = 16
        vec = [0.0] * (len(self._CONCEPT_GROUPS) + hash_buckets)
        matched_domain = False
        for idx, terms in enumerate(self._CONCEPT_GROUPS):
            score = sum(1.0 for term in terms if term in lowered)
            if score > 0:
                matched_domain = True
                vec[idx] = score
        if not matched_domain:
            for token in re.findall(r"[\w\u0900-\u097F]+", lowered):
                bucket = len(self._CONCEPT_GROUPS) + (hash(token) % hash_buckets)
                vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class FakeRAGGenerator:
    """Deterministic grounded/hallucinating/failing generator for unit tests."""

    def __init__(
        self,
        *,
        fixed_output: RawRAGAnswerOutput | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self._fixed_output = fixed_output
        self._raise_error = raise_error
        self.calls: list[dict[str, object]] = []

    @property
    def generator_name(self) -> str:
        return "fake:rag-generator"

    def generate(
        self,
        *,
        question: str,
        chunks: list[RetrievedChunk],
        response_language: str,
        conversation_context: list[str],
    ) -> RawRAGAnswerOutput:
        self.calls.append(
            {
                "question": question,
                "chunk_ids": [c.chunk_id for c in chunks],
                "language": response_language,
                "context": conversation_context,
            }
        )
        if self._raise_error is not None:
            raise self._raise_error
        if self._fixed_output is not None:
            return self._fixed_output

        # Default grounded response referencing the top retrieved chunk.
        top = chunks[0]
        return RawRAGAnswerOutput(
            answer=(
                f"Based on {top.source_file} ({top.section}): "
                f"{top.content[:220]}"
            ),
            is_supported=True,
            cited_chunk_ids=[top.chunk_id],
            confidence=0.92,
            requires_human=False,
            handoff_reason=None,
        )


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
def tracked_mongo() -> Generator[dict[str, list[str]], None, None]:
    registry: dict[str, list[str]] = {"transcripts": [], "decisions": []}
    try:
        yield registry
    finally:
        if registry["transcripts"]:
            oids = [ObjectId(i) for i in registry["transcripts"] if i]
            if oids:
                get_call_transcripts_collection().delete_many({"_id": {"$in": oids}})
        if registry["decisions"]:
            oids = [ObjectId(i) for i in registry["decisions"] if i]
            if oids:
                get_agent_decision_logs_collection().delete_many({"_id": {"$in": oids}})


@pytest.fixture()
def offline_kb(tmp_path: Path) -> tuple[Path, DeterministicMultilingualEmbeddings, str]:
    """Ingest real FAQ & price_list into an isolated temp Chroma directory."""
    persist_dir = tmp_path / "chroma_test"
    embeddings = DeterministicMultilingualEmbeddings()
    collection_name = f"test_kb_{uuid.uuid4().hex[:8]}"
    ingest_knowledge_base(
        documents_dir=DEFAULT_DOCUMENTS_DIR,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embeddings=embeddings,
    )
    return persist_dir, embeddings, collection_name


# ---------------------------------------------------------------------------
# 1, 2, 3, 4 & 5. Loading, Splitting, Metadata Preservation & Error Handling
# ---------------------------------------------------------------------------


def test_faq_and_price_list_loading_splitting_and_metadata() -> None:
    """FAQ and price_list load into section-aware chunks with required metadata."""
    faq_chunks, faq_ver = load_and_split_document(
        DEFAULT_DOCUMENTS_DIR / "faq.md", document_type="faq"
    )
    price_chunks, price_ver = load_and_split_document(
        DEFAULT_DOCUMENTS_DIR / "price_list.md", document_type="price_list"
    )

    assert len(faq_chunks) >= 12
    assert len(price_chunks) >= 5
    assert faq_ver and price_ver

    all_chunks, versions = load_all_knowledge_documents(DEFAULT_DOCUMENTS_DIR)
    assert set(versions.keys()) == {"faq.md", "price_list.md"}
    assert len(all_chunks) == len(faq_chunks) + len(price_chunks)

    chunk_ids = [c.metadata["chunk_id"] for c in all_chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    for chunk in all_chunks:
        meta = chunk.metadata
        assert meta["source_file"] in {"faq.md", "price_list.md"}
        assert meta["document_type"] in {"faq", "price_list"}
        assert meta["section"]
        assert meta["language"] in {"en", "hi", "bilingual"}
        assert meta["chunk_id"]
        assert meta["document_version"]


def test_missing_or_empty_knowledge_documents_raise_errors(tmp_path: Path) -> None:
    """Missing files and empty Markdown documents raise explicit errors."""
    with pytest.raises(KnowledgeBaseFileError):
        load_and_split_document(tmp_path / "missing.md", document_type="faq")

    empty_file = tmp_path / "faq.md"
    empty_file.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(EmptyKnowledgeDocumentError):
        load_and_split_document(empty_file, document_type="faq")


# ---------------------------------------------------------------------------
# 6, 7 & 27. Persistent Chroma Storage, Idempotent Ingestion & Stale Cleanup
# ---------------------------------------------------------------------------


def test_chroma_persistence_idempotent_ingestion_and_update_cleanup(tmp_path: Path) -> None:
    """Ingestion is idempotent, replaces stale chunks, and preserves unrelated collections."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "faq.md").write_text(
        "# FAQ\n\n## Cancel Visit\nPress 2 to cancel.\n\n## Old Topic\nLegacy content.\n",
        encoding="utf-8",
    )
    (docs_dir / "price_list.md").write_text(
        "# Prices\n\n## Washing Machine Drainage\nMock estimate ₹499-₹899.\n",
        encoding="utf-8",
    )

    persist_dir = tmp_path / "chroma_persist"
    embeddings = DeterministicMultilingualEmbeddings()
    collection_name = "shramii_test_idempotent"

    # Create an unrelated collection in the same Chroma store to verify it is untouched.
    raw_client = chromadb.PersistentClient(path=str(persist_dir))
    unrelated = raw_client.get_or_create_collection("unrelated_collection")
    unrelated.upsert(ids=["u1"], documents=["Unrelated record"], embeddings=[[1.0, 0.0]])

    s1 = ingest_knowledge_base(
        documents_dir=docs_dir,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embeddings=embeddings,
    )
    s2 = ingest_knowledge_base(
        documents_dir=docs_dir,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embeddings=embeddings,
    )

    assert s1.total_collection_documents == s2.total_collection_documents
    assert s2.stale_chunks_removed == 0

    # Remove "## Old Topic" and re-ingest -> stale chunk must be removed cleanly.
    (docs_dir / "faq.md").write_text(
        "# FAQ\n\n## Cancel Visit\nPress 2 to cancel your repair visit.\n",
        encoding="utf-8",
    )
    s3 = ingest_knowledge_base(
        documents_dir=docs_dir,
        persist_directory=persist_dir,
        collection_name=collection_name,
        embeddings=embeddings,
    )
    assert s3.stale_chunks_removed == 1
    assert s3.total_collection_documents == s1.total_collection_documents - 1

    # Verify persistence across a fresh Chroma store instance & unrelated collection intact.
    reopened = get_vector_store(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    assert reopened._collection.count() == s3.total_collection_documents
    assert raw_client.get_collection("unrelated_collection").count() == 1


# ---------------------------------------------------------------------------
# 8, 9 & 14. English & Hindi Semantic Retrieval and Relevance Threshold
# ---------------------------------------------------------------------------


def test_english_and_hindi_retrieval_and_threshold_rejection(
    offline_kb: tuple[Path, DeterministicMultilingualEmbeddings, str],
) -> None:
    """Retriever matches English & Hindi queries and rejects low-relevance queries."""
    persist_dir, embeddings, collection_name = offline_kb
    retriever = KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        top_k=4,
        min_relevance_threshold=0.50,
    )

    assert cosine_distance_to_relevance(0.0) == 1.0
    assert cosine_distance_to_relevance(0.35) == 0.65
    assert cosine_distance_to_relevance(1.5) == 0.0

    en_res = retriever.retrieve("How much does washing machine drainage repair cost?")
    assert en_res.is_supported is True
    assert en_res.chunks
    assert any(c.source_file == "price_list.md" for c in en_res.chunks)

    hi_res = retriever.retrieve("अगर मुझे अपॉइंटमेंट रद्द करनी हो तो क्या करना होगा?")
    assert hi_res.is_supported is True
    assert hi_res.chunks
    assert any("Cancel" in c.section or "रद्द" in c.section for c in hi_res.chunks)

    irrelevant = retriever.retrieve("What is the weather forecast for Antarctica tomorrow?")
    assert irrelevant.is_supported is False
    assert irrelevant.chunks == []
    assert irrelevant.top_score < 0.50


# ---------------------------------------------------------------------------
# 10, 11, 12, 13, 15, 16, 17, 18 & 19. Grounded QA, Anti-Hallucination & Safety
# ---------------------------------------------------------------------------


def test_supported_faq_and_repair_price_answers_include_sources(
    offline_kb: tuple[Path, DeterministicMultilingualEmbeddings, str],
) -> None:
    """Supported FAQ and repair-price queries return grounded answers with citations."""
    persist_dir, embeddings, collection_name = offline_kb
    retriever = KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        min_relevance_threshold=0.45,
    )

    price_gen = FakeRAGGenerator(
        fixed_output=RawRAGAnswerOutput(
            answer=(
                "For washing machine drainage repair, the demonstration mock estimate is "
                "₹499–₹899. Actual cost depends on technician inspection and spare parts."
            ),
            is_supported=True,
            cited_chunk_ids=["price_list::1_washing_machine_drainage_repair::0"],
            confidence=0.95,
            requires_human=False,
            handoff_reason=None,
        )
    )
    service = RAGService(
        retriever=retriever, generator=price_gen, log_handoffs_to_mongo=False
    )

    price_ans = service.answer_question(
        RAGQueryInput(
            customer_question="How much does washing machine drainage repair cost?",
            preferred_language="en",
        )
    )
    assert price_ans.is_supported is True
    assert price_ans.requires_human is False
    assert "₹499–₹899" in price_ans.answer
    assert "inspection" in price_ans.answer.lower()
    assert len(price_ans.source_references) >= 1
    assert any(ref.source_file == "price_list.md" for ref in price_ans.source_references)

    faq_service = RAGService(
        retriever=retriever, generator=FakeRAGGenerator(), log_handoffs_to_mongo=False
    )
    faq_ans = faq_service.answer_question(
        RAGQueryInput(
            customer_question="How can I cancel my scheduled repair appointment?",
            preferred_language="en",
        )
    )
    assert faq_ans.is_supported is True
    assert faq_ans.requires_human is False
    assert any(ref.source_file == "faq.md" for ref in faq_ans.source_references)


def test_unknown_price_question_and_hallucinated_price_trigger_human_handoff(
    offline_kb: tuple[Path, DeterministicMultilingualEmbeddings, str],
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Unknown compressor price and hallucinated LLM prices both escalate to human specialist."""
    persist_dir, embeddings, collection_name = offline_kb
    retriever = KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        min_relevance_threshold=0.45,
    )

    # Case A: Grounded LLM honestly reports unsupported for compressor replacement.
    honest_unsupported = FakeRAGGenerator(
        fixed_output=RawRAGAnswerOutput(
            answer="Not available in knowledge base.",
            is_supported=False,
            cited_chunk_ids=[],
            confidence=0.2,
            requires_human=True,
            handoff_reason="Refrigerator compressor replacement pricing is not listed.",
        )
    )
    service = RAGService(
        retriever=retriever, generator=honest_unsupported, log_handoffs_to_mongo=True
    )
    synth_cust = -int(uuid.uuid4().int % 1_000_000 + 1)
    trace_id = f"rag-trace-{uuid.uuid4().hex[:8]}"

    ans = service.answer_question(
        RAGQueryInput(
            customer_id=synth_cust,
            visit_id=-101,
            customer_question="How much does a refrigerator compressor replacement cost?",
            preferred_language="en",
            trace_id=trace_id,
        )
    )
    if ans.decision_log_id:
        tracked_mongo["decisions"].append(ans.decision_log_id)

    assert ans.is_supported is False
    assert ans.requires_human is True
    assert "human support specialist" in ans.answer.lower()
    assert not re.search(r"(?:₹|rs\.?|inr)\s*\d+", ans.answer, re.IGNORECASE)
    assert ans.decision_log_id is not None

    logged = get_agent_decision_logs_collection().find_one(
        {"_id": ObjectId(ans.decision_log_id)}
    )
    assert logged is not None
    assert logged["requires_human"] is True
    assert logged["langsmith_trace_id"] == trace_id

    # Case B: Misbehaving LLM invents an unsupported price (₹4,500) -> guardrail rejects it!
    hallucinating_gen = FakeRAGGenerator(
        fixed_output=RawRAGAnswerOutput(
            answer="A refrigerator compressor replacement costs ₹4,500.",
            is_supported=True,
            cited_chunk_ids=[],
            confidence=0.9,
            requires_human=False,
            handoff_reason=None,
        )
    )
    guarded_service = RAGService(
        retriever=retriever, generator=hallucinating_gen, log_handoffs_to_mongo=False
    )
    guarded_ans = guarded_service.answer_question(
        RAGQueryInput(
            customer_question="How much does a refrigerator compressor replacement cost?",
            preferred_language="en",
        )
    )
    assert guarded_ans.is_supported is False
    assert guarded_ans.requires_human is True
    assert "₹4,500" not in guarded_ans.answer
    assert "human support specialist" in guarded_ans.answer.lower()


def test_burning_smell_triggers_urgent_safety_handoff_without_diy_advice(
    offline_kb: tuple[Path, DeterministicMultilingualEmbeddings, str],
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Burning smell bypasses LLM and immediately escalates as CRITICAL safety handoff."""
    persist_dir, embeddings, collection_name = offline_kb
    retriever = KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    generator = FakeRAGGenerator()
    service = RAGService(retriever=retriever, generator=generator, log_handoffs_to_mongo=True)

    ans = service.answer_question(
        RAGQueryInput(
            customer_id=-int(uuid.uuid4().int % 1_000_000 + 1),
            visit_id=-202,
            customer_question="My appliance smells like burning.",
            preferred_language="en",
        )
    )
    if ans.decision_log_id:
        tracked_mongo["decisions"].append(ans.decision_log_id)

    assert ans.is_supported is False
    assert ans.requires_human is True
    assert ans.urgency_level == UrgencyLevel.CRITICAL
    assert len(generator.calls) == 0  # Short-circuited safely before LLM
    assert "cannot provide technical repair instructions" in ans.answer.lower()


# ---------------------------------------------------------------------------
# 22, 23, 24 & 26. Missing Groq Key, LLM Failure, Chroma Failure & Optional LangSmith
# ---------------------------------------------------------------------------


def test_missing_groq_api_key_and_llm_and_chroma_failure_handling(
    offline_kb: tuple[Path, DeterministicMultilingualEmbeddings, str],
) -> None:
    """Missing API key raises GroqConfigurationError; runtime LLM/Chroma failures hand off."""
    empty_settings = GroqSettings(_env_file=None, GROQ_API_KEY=None, GROQ_MODEL=None)
    assert empty_settings.resolve_model() == DEFAULT_GROQ_MODEL
    assert empty_settings.supports_strict_json_schema() is True

    persist_dir, embeddings, collection_name = offline_kb
    retriever = KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        min_relevance_threshold=0.45,
    )

    # 22. Missing Groq API key
    live_gen = GroqRAGAnswerGenerator(settings=empty_settings)
    config_service = RAGService(
        retriever=retriever, generator=live_gen, log_handoffs_to_mongo=False
    )
    with pytest.raises(GroqConfigurationError):
        config_service.answer_question(
            RAGQueryInput(customer_question="How much does washing machine drainage repair cost?")
        )

    # 23. Runtime LLM failure -> clean human handoff
    failing_gen = FakeRAGGenerator(raise_error=RAGGenerationError("Groq timeout"))
    llm_fail_service = RAGService(
        retriever=retriever, generator=failing_gen, log_handoffs_to_mongo=False
    )
    fail_ans = llm_fail_service.answer_question(
        RAGQueryInput(
            customer_question="How much does washing machine drainage repair cost?",
            trace_id="optional-trace-123",
        )
    )
    assert fail_ans.is_supported is False
    assert fail_ans.requires_human is True
    assert fail_ans.trace_id == "optional-trace-123"
    assert "failed" in (fail_ans.handoff_reason or "").lower()

    # 24. ChromaDB failure -> clean human handoff
    with patch.object(
        retriever,
        "retrieve",
        side_effect=ChromaPersistenceError("Simulated Chroma corruption"),
    ):
        chroma_fail_ans = llm_fail_service.answer_question(
            RAGQueryInput(customer_question="How do I cancel my appointment?")
        )
    assert chroma_fail_ans.is_supported is False
    assert chroma_fail_ans.requires_human is True
    assert "unavailable" in (chroma_fail_ans.handoff_reason or "").lower()


# ---------------------------------------------------------------------------
# 20, 21 & 25. Calling Agent RAG Integration & MongoDB Transcript Persistence
# ---------------------------------------------------------------------------


def test_calling_agent_rag_integration_updates_transcript_without_duplicate_pg_rows(
    db_session: Session,
    offline_kb: tuple[Path, DeterministicMultilingualEmbeddings, str],
    tracked_mongo: dict[str, list[str]],
) -> None:
    """Calling Agent question via RAGService updates transcript & logs handoffs without dup PG."""
    customer = Customer(
        full_name="RAG Caller",
        phone=_unique_phone(),
        preferred_language=PreferredLanguage.ENGLISH.value,
        do_not_call=False,
    )
    tech = Technician(
        full_name="RAG Tech",
        phone=_unique_phone(),
        specialization="Refrigerators and Washing Machines",
        is_active=True,
    )
    db_session.add_all([customer, tech])
    db_session.commit()

    slot = create_technician_slot(
        tech.id, RAG_TEST_DATE, time(10, 0), time(11, 30), session=db_session
    )
    visit = Visit(
        customer_id=customer.id,
        slot_id=None,
        appliance_type="Front-Load Washing Machine",
        service_address="10 Indiranagar, Bengaluru",
        status=VisitStatus.PENDING_CONFIRMATION,
    )
    db_session.add(visit)
    db_session.commit()
    reserve_slot(visit.id, slot.id, session=db_session)

    trace_id = f"call-rag-{uuid.uuid4().hex[:8]}"
    init_out = start_call(
        customer.id, visit.id, langsmith_trace_id=trace_id, session=db_session
    )
    if init_out.transcript_document_id:
        tracked_mongo["transcripts"].append(init_out.transcript_document_id)

    question = "How much does washing machine drainage repair cost?"
    q_out = submit_customer_message(init_out.session, question, session=db_session)
    assert q_out.agent_result is not None
    assert q_out.agent_result.requires_rag is True

    persist_dir, embeddings, collection_name = offline_kb
    retriever = KnowledgeRetriever(
        embeddings=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        min_relevance_threshold=0.45,
    )
    rag_service = RAGService(
        retriever=retriever,
        generator=FakeRAGGenerator(
            fixed_output=RawRAGAnswerOutput(
                answer=(
                    "For washing machine drainage repair, the demonstration mock estimate "
                    "is ₹499–₹899. Final cost depends on technician inspection and spare parts."
                ),
                is_supported=True,
                cited_chunk_ids=["price_list::1_washing_machine_drainage_repair::0"],
                confidence=0.95,
                requires_human=False,
                handoff_reason=None,
            )
        ),
        log_handoffs_to_mongo=True,
    )

    rag_result, updated_outcome = answer_customer_question_via_rag(
        q_out.session, question, rag_service=rag_service
    )

    assert rag_result.is_supported is True
    assert updated_outcome.mongodb_persisted is True

    # Must NOT duplicate PostgreSQL CallResponse saved by Phase 3 Calling Agent!
    pg_responses = list_customer_call_responses(customer.id, visit.id, session=db_session)
    assert len(pg_responses) == 1
    assert pg_responses[0].response_type == CallResponseType.CUSTOMER_QUESTION

    # MongoDB transcript must now include the grounded RAG answer + source reference.
    transcript = get_call_transcript(updated_outcome.transcript_document_id)
    assert transcript is not None
    assert len(transcript["messages"]) == 4
    assert transcript["messages"][-1]["speaker"] == SpeakerRole.AGENT.value
    assert "₹499–₹899" in transcript["messages"][-1]["message_content"]
    assert "price_list.md" in transcript["messages"][-1]["message_content"]
    assert transcript["langsmith_trace_id"] == trace_id

"""Calibrated multilingual retriever backed by ChromaDB cosine similarity."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from agents.config import get_app_config
from rag.embeddings import get_embeddings
from rag.knowledge_base import ChromaPersistenceError, get_vector_store
from rag.schemas import RetrievalResult, RetrievedChunk

logger = logging.getLogger(__name__)

# Calibrated for normalized `paraphrase-multilingual-MiniLM-L12-v2` embeddings
# under ChromaDB `hnsw:space="cosine"` (relevance = 1.0 - cosine_distance).
DEFAULT_TOP_K = get_app_config().rag_top_k
DEFAULT_MIN_RELEVANCE_THRESHOLD = get_app_config().rag_min_relevance_threshold


def cosine_distance_to_relevance(distance: float) -> float:
    """Convert ChromaDB cosine distance (`0.0` identical .. `2.0` opposite) to `[0.0, 1.0]`."""
    return round(max(0.0, min(1.0, 1.0 - float(distance))), 4)


def _current_langsmith_trace_id(fallback_trace_id: str | None = None) -> str | None:
    """Return active LangSmith run/trace ID when tracing is enabled, else fallback."""
    if fallback_trace_id:
        return fallback_trace_id
    try:
        run_tree = get_current_run_tree()
        if run_tree is not None and getattr(run_tree, "trace_id", None) is not None:
            return str(run_tree.trace_id)
    except Exception:
        return None
    return None


class KnowledgeRetriever:
    """Retrieves relevant English/Hindi knowledge-base chunks with threshold gating."""

    def __init__(
        self,
        *,
        vector_store: Chroma | None = None,
        embeddings: Embeddings | None = None,
        persist_directory: Path | str | None = None,
        collection_name: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_relevance_threshold: float = DEFAULT_MIN_RELEVANCE_THRESHOLD,
    ) -> None:
        self._vector_store = vector_store
        self._embeddings = embeddings
        self._persist_directory = persist_directory
        self._collection_name = collection_name
        self._init_lock = threading.Lock()
        self.top_k = top_k
        self.min_relevance_threshold = min_relevance_threshold

    @property
    def is_initialized(self) -> bool:
        """Return True when the underlying Chroma vector store is already loaded."""
        return self._vector_store is not None

    def ensure_initialized(self) -> Chroma:
        """Ensure embeddings and ChromaDB store are initialized before retrieval.

        Thread-safe so concurrent warm-up and foreground queries never load
        duplicate model or Chroma instances. Emits its own `rag_initialize_store`
        trace span strictly on cold initialization, never on warm calls.
        """
        if self._vector_store is not None:
            return self._vector_store
        with self._init_lock:
            if self._vector_store is not None:
                return self._vector_store
            return self._initialize_store()

    @traceable(name="rag_initialize_store", run_type="chain")
    def _initialize_store(self) -> Chroma:
        """Initialize local multilingual embeddings and ChromaDB collection."""
        active_embeddings = (
            self._embeddings if self._embeddings is not None else get_embeddings()
        )
        self._vector_store = get_vector_store(
            embeddings=active_embeddings,
            persist_directory=self._persist_directory,
            collection_name=self._collection_name,
        )
        return self._vector_store

    def _get_store(self) -> Chroma:
        """Backward-compatible helper returning the initialized Chroma vector store."""
        return self.ensure_initialized()

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_relevance_threshold: float | None = None,
        trace_id: str | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant knowledge chunks above the calibrated cosine threshold.

        Completes any cold embedding/Chroma initialization BEFORE entering the
        `rag_retrieve_knowledge` traced span so retrieval latency reflects actual
        query execution rather than one-time process initialization.
        """
        cleaned_query = query.strip()
        k = top_k if top_k is not None else self.top_k
        threshold = (
            min_relevance_threshold
            if min_relevance_threshold is not None
            else self.min_relevance_threshold
        )

        if not cleaned_query:
            return self._execute_traced_retrieve(
                cleaned_query="",
                store=None,
                k=k,
                threshold=threshold,
                trace_id=trace_id,
            )

        store = self.ensure_initialized()
        return self._execute_traced_retrieve(
            cleaned_query=cleaned_query,
            store=store,
            k=k,
            threshold=threshold,
            trace_id=trace_id,
        )

    @traceable(name="rag_retrieve_knowledge", run_type="retriever")
    def _execute_traced_retrieve(
        self,
        *,
        cleaned_query: str,
        store: Chroma | None,
        k: int,
        threshold: float,
        trace_id: str | None,
    ) -> RetrievalResult:
        """Execute vector similarity search and threshold gating in its own LangSmith span."""
        resolved_trace_id = _current_langsmith_trace_id(trace_id)

        if not cleaned_query or store is None:
            return RetrievalResult(
                query="",
                chunks=[],
                rejected_chunks=[],
                is_supported=False,
                top_score=0.0,
                threshold=threshold,
                reason="Empty query cannot be matched against the knowledge base.",
                trace_id=resolved_trace_id,
            )

        try:
            raw_matches = store.similarity_search_with_score(cleaned_query, k=k)
        except Exception as exc:
            logger.error("ChromaDB retrieval failed: %s", type(exc).__name__)
            raise ChromaPersistenceError(
                f"Knowledge-base retrieval failed ({type(exc).__name__})."
            ) from exc

        accepted: list[RetrievedChunk] = []
        rejected: list[RetrievedChunk] = []
        top_score = 0.0

        for doc, distance in raw_matches:
            relevance = cosine_distance_to_relevance(float(distance))
            if relevance > top_score:
                top_score = relevance
            meta = doc.metadata or {}
            chunk = RetrievedChunk(
                chunk_id=str(meta.get("chunk_id", "unknown")),
                content=doc.page_content,
                source_file=str(meta.get("source_file", "unknown")),
                document_type=str(meta.get("document_type", "unknown")),
                section=str(meta.get("section", "General")),
                language=str(meta.get("language", "bilingual")),
                document_version=str(meta.get("document_version", "unknown")),
                distance=round(float(distance), 4),
                relevance_score=relevance,
            )
            if relevance >= threshold:
                accepted.append(chunk)
            else:
                rejected.append(chunk)

        accepted.sort(key=lambda item: item.relevance_score, reverse=True)
        rejected.sort(key=lambda item: item.relevance_score, reverse=True)

        if not accepted:
            return RetrievalResult(
                query=cleaned_query,
                chunks=[],
                rejected_chunks=rejected,
                is_supported=False,
                top_score=top_score,
                threshold=threshold,
                reason=(
                    f"No knowledge-base chunk met relevance threshold {threshold:.2f} "
                    f"(top score: {top_score:.2f})."
                ),
                trace_id=resolved_trace_id,
            )

        return RetrievalResult(
            query=cleaned_query,
            chunks=accepted,
            rejected_chunks=rejected,
            is_supported=True,
            top_score=top_score,
            threshold=threshold,
            reason=(
                f"Retrieved {len(accepted)} relevant chunk(s) above threshold "
                f"{threshold:.2f} (top score: {top_score:.2f})."
            ),
            trace_id=resolved_trace_id,
        )

"""Regression tests for RAG cold-start, local-cache-first loading, and service sharing.

All unit tests run cleanly offline without mutating `.chroma`, `.cache/huggingface`,
PostgreSQL, or MongoDB.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from rag import embeddings as embeddings_mod
from rag.embeddings import (
    DEFAULT_EMBEDDING_CACHE_DIR,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingInitializationError,
    has_local_model_snapshot,
)
from rag.qa_service import RAGService
from rag.retriever import DEFAULT_MIN_RELEVANCE_THRESHOLD, KnowledgeRetriever
from rag.schemas import RAGQueryInput
from ui import data_access


def _create_mock_hf_snapshot(
    cache_dir: Path,
    model_name: str,
    *,
    include_weights: bool = True,
) -> Path:
    """Create a minimal synthetic Hugging Face Hub snapshot folder in `cache_dir`."""
    repo_dir = cache_dir / f"models--{model_name.replace('/', '--')}"
    rev = "abc123def456"
    snap_dir = repo_dir / "snapshots" / rev
    snap_dir.mkdir(parents=True, exist_ok=True)
    refs_dir = repo_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text(rev, encoding="utf-8")
    (snap_dir / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
    if include_weights:
        (snap_dir / "model.safetensors").write_bytes(b"mock-weights")
    return snap_dir


# ---------------------------------------------------------------------------
# 1. Local Snapshot Detection & Local-Cache-First Loading
# ---------------------------------------------------------------------------


def test_has_local_model_snapshot_detects_complete_incomplete_and_missing(tmp_path: Path) -> None:
    """Complete snapshot returns True; missing weights or empty cache returns False."""
    model = "sentence-transformers/example-model"
    assert has_local_model_snapshot(model, tmp_path) is False

    # Incomplete snapshot (config.json without weights)
    incomplete_dir = tmp_path / "incomplete"
    _create_mock_hf_snapshot(incomplete_dir, model, include_weights=False)
    assert has_local_model_snapshot(model, incomplete_dir) is False

    # Complete snapshot (config.json + model.safetensors)
    complete_dir = tmp_path / "complete"
    _create_mock_hf_snapshot(complete_dir, model, include_weights=True)
    assert has_local_model_snapshot(model, complete_dir) is True

    # Real workspace cache snapshot for the configured multilingual model
    assert has_local_model_snapshot(DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_CACHE_DIR) is True


def test_local_cache_first_loads_offline_and_falls_back_online_when_needed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uses local_files_only=True when cached; falls back online if missing or corrupted."""
    calls: list[dict[str, Any]] = []
    fail_local_only = False
    fail_all = False

    class _FakeHuggingFaceEmbeddings:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            if fail_all:
                raise RuntimeError("Simulated total failure")
            if fail_local_only and kwargs.get("model_kwargs", {}).get("local_files_only"):
                raise OSError("Simulated corrupted local tokenizer")
            self.kwargs = kwargs

    fake_mod = types.ModuleType("langchain_huggingface")
    fake_mod.HuggingFaceEmbeddings = _FakeHuggingFaceEmbeddings  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_huggingface", fake_mod)
    embeddings_mod._load_cached_huggingface_embeddings.cache_clear()

    try:
        model = "sentence-transformers/test-cache-first"

        # Case A: Complete local snapshot -> strictly local_files_only=True, zero online retry
        complete_cache = tmp_path / "cache_a"
        _create_mock_hf_snapshot(complete_cache, model, include_weights=True)
        emb_a = embeddings_mod._load_cached_huggingface_embeddings(
            model, str(complete_cache), "cpu"
        )
        assert isinstance(emb_a, _FakeHuggingFaceEmbeddings)
        assert len(calls) == 1
        assert calls[0]["model_kwargs"] == {"device": "cpu", "local_files_only": True}
        assert calls[0]["encode_kwargs"] == {"normalize_embeddings": True}

        # Case B: Snapshot exists on disk, but local-only load raises -> safe online fallback
        calls.clear()
        fail_local_only = True
        embeddings_mod._load_cached_huggingface_embeddings.cache_clear()
        emb_b = embeddings_mod._load_cached_huggingface_embeddings(
            model, str(complete_cache), "cpu"
        )
        assert isinstance(emb_b, _FakeHuggingFaceEmbeddings)
        assert len(calls) == 2
        assert calls[0]["model_kwargs"] == {"device": "cpu", "local_files_only": True}
        assert calls[1]["model_kwargs"] == {"device": "cpu"}

        # Case C: Empty cache (no local snapshot) -> directly uses online loading
        calls.clear()
        fail_local_only = False
        empty_cache = tmp_path / "cache_empty"
        embeddings_mod._load_cached_huggingface_embeddings.cache_clear()
        emb_c = embeddings_mod._load_cached_huggingface_embeddings(
            model, str(empty_cache), "cpu"
        )
        assert isinstance(emb_c, _FakeHuggingFaceEmbeddings)
        assert len(calls) == 1
        assert calls[0]["model_kwargs"] == {"device": "cpu"}

        # Case D: Both local and online fail -> raises EmbeddingInitializationError
        calls.clear()
        fail_all = True
        embeddings_mod._load_cached_huggingface_embeddings.cache_clear()
        with pytest.raises(EmbeddingInitializationError):
            embeddings_mod._load_cached_huggingface_embeddings(
                model, str(complete_cache), "cpu"
            )
    finally:
        embeddings_mod._load_cached_huggingface_embeddings.cache_clear()


# ---------------------------------------------------------------------------
# 2. Shared RAGService Across Call Simulator & Knowledge Base
# ---------------------------------------------------------------------------


def test_workflow_runner_shares_cached_rag_service_and_retriever() -> None:
    """`get_workflow_runner()` passes the exact cached `get_rag_service()` into WorkflowRunner."""
    shared_retriever = KnowledgeRetriever()
    shared_rag = RAGService(retriever=shared_retriever)
    captured_kwargs: dict[str, Any] = {}

    class _FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

    data_access.get_workflow_runner.clear()
    try:
        with (
            patch.object(data_access, "get_rag_service", return_value=shared_rag),
            patch.object(data_access, "get_postgres_checkpointer", return_value=object()),
            patch.object(data_access, "WorkflowRunner", _FakeRunner),
        ):
            data_access.get_workflow_runner()

        assert captured_kwargs.get("rag_service") is shared_rag
        assert captured_kwargs["rag_service"]._get_retriever() is shared_retriever
    finally:
        data_access.get_workflow_runner.clear()


# ---------------------------------------------------------------------------
# 3. Separated Initialization Span & Safe Init Error Fallback
# ---------------------------------------------------------------------------


def test_retriever_initializes_once_before_traced_retrieve_and_handles_init_error() -> None:
    """Initialization completes BEFORE `_execute_traced_retrieve`; init errors escalate safely."""
    call_order: list[str] = []

    class _FakeStore:
        def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Any, float]]:
            call_order.append("similarity_search")
            return []

    fake_store = _FakeStore()
    retriever = KnowledgeRetriever(min_relevance_threshold=DEFAULT_MIN_RELEVANCE_THRESHOLD)
    assert retriever.is_initialized is False
    assert retriever.min_relevance_threshold == 0.42

    def _fake_init() -> Any:
        call_order.append("initialize_store")
        retriever._vector_store = fake_store  # type: ignore[assignment]
        return fake_store

    with patch.object(retriever, "_initialize_store", side_effect=_fake_init) as init_mock:
        res1 = retriever.retrieve("How much does repair cost?")
        res2 = retriever.retrieve("What is the visiting charge?")

    assert retriever.is_initialized is True
    assert init_mock.call_count == 1
    assert call_order == ["initialize_store", "similarity_search", "similarity_search"]
    assert res1.threshold == 0.42
    assert res2.threshold == 0.42

    # Verify RAGService degrades cleanly to human handoff on EmbeddingInitializationError
    failing_retriever = KnowledgeRetriever()
    with patch.object(
        failing_retriever,
        "ensure_initialized",
        side_effect=EmbeddingInitializationError("Simulated embedding load error"),
    ):
        svc = RAGService(retriever=failing_retriever, log_handoffs_to_mongo=False)
        ans = svc.answer_question(
            RAGQueryInput(customer_question="What is the visiting charge?", preferred_language="en")
        )
    assert ans.is_supported is False
    assert ans.requires_human is True
    assert "EmbeddingInitializationError" in (ans.handoff_reason or "")


def test_chroma_collection_still_has_29_chunks_unchanged() -> None:
    """Verify existing persistent `.chroma` collection retains all 29 indexed chunks."""
    health = data_access.get_chroma_health()
    assert health["connected"] is True
    assert health["document_count"] == 29

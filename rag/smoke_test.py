"""Local multilingual retrieval calibration and optional live Groq RAG smoke test.

Usage:
    python -m rag.smoke_test
    python -m rag.smoke_test --live-llm
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from agents.llm_config import GroqConfigurationError, get_groq_settings
from rag.ingestion import ingest_knowledge_base
from rag.qa_service import RAGService
from rag.retriever import KnowledgeRetriever
from rag.schemas import RAGQueryInput

SAMPLE_QUERIES: tuple[tuple[str, str, str], ...] = (
    ("EN-Price", "en", "How much does washing machine drainage repair cost?"),
    ("EN-FAQ", "en", "How does a waiting-list customer get an open appointment slot?"),
    ("HI-Price", "hi", "वॉशिंग मशीन से पानी रिसने की मरम्मत में कितना खर्च आता है?"),
    ("HI-FAQ", "hi", "अगर मुझे अपॉइंटमेंट रद्द करनी हो तो क्या करना होगा?"),
    ("UNSUPPORTED-Price", "en", "How much does a refrigerator compressor replacement cost?"),
    ("IRRELEVANT", "en", "What is the weather forecast for Tokyo next month?"),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run local multilingual retrieval smoke checks and optional live Groq test."""
    parser = argparse.ArgumentParser(prog="python -m rag.smoke_test")
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Also run live Groq generation if GROQ_API_KEY is configured in .env.",
    )
    args = parser.parse_args(argv)

    summary = ingest_knowledge_base()
    print(
        f"Knowledge base ready: {summary.total_collection_documents} chunks in "
        f"'{summary.collection_name}' using '{summary.embedding_model}'."
    )
    print("")

    retriever = KnowledgeRetriever()
    print("=== Multilingual Retrieval Calibration Check ===")
    for label, lang, question in SAMPLE_QUERIES:
        res = retriever.retrieve(question)
        top_src = (
            f"{res.chunks[0].source_file} :: {res.chunks[0].section}"
            if res.chunks
            else (
                f"(rejected) {res.rejected_chunks[0].source_file} :: "
                f"{res.rejected_chunks[0].section}"
                if res.rejected_chunks
                else "none"
            )
        )
        print(
            f"[{label}] supported={res.is_supported} | top_score={res.top_score:.4f} "
            f"(threshold={res.threshold:.2f}) | top={top_src}"
        )

    if args.live_llm:
        print("\n=== Live Groq RAG Check ===")
        try:
            settings = get_groq_settings()
            settings.resolve_api_key()
            service = RAGService(retriever=retriever, log_handoffs_to_mongo=False)
            for label, lang, question in SAMPLE_QUERIES[:3] + SAMPLE_QUERIES[4:5]:
                ans = service.answer_question(
                    RAGQueryInput(customer_question=question, preferred_language=lang)
                )
                print(
                    f"[{label}] supported={ans.is_supported} | "
                    f"requires_human={ans.requires_human}\n"
                    f"  Answer: {ans.answer}\n"
                    f"  Sources: {[r.chunk_id for r in ans.source_references]}"
                )
        except GroqConfigurationError as exc:
            print(f"Live Groq check skipped: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

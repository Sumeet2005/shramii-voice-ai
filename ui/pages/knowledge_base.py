"""Knowledge Base inspector and live multilingual RAG tester page."""

from __future__ import annotations

import streamlit as st

from agents.llm_config import GroqConfigurationError
from rag.schemas import RAGQueryInput
from ui.components import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from ui.data_access import (
    get_current_system_status,
    get_knowledge_base_documents,
    get_knowledge_retriever,
    get_rag_service,
)
from ui.styles import safe_html


def format_embedding_model_label(model_name: str | None) -> str:
    """Derive a concise display name from the configured ChromaDB embedding model."""
    if not model_name or not model_name.strip():
        return "Unavailable"
    cleaned = model_name.strip()
    return cleaned.rsplit("/", 1)[-1]


def render_knowledge_base_page() -> None:
    """Render ChromaDB metadata, FAQ/demo price list, and bilingual RAG tester."""
    kb = get_knowledge_base_documents()
    chroma = kb["chroma"]
    status = get_current_system_status()
    env = status["env"]
    groq_status = env.get("groq_status", "configured" if env["groq_configured"] else "disabled")

    render_page_header(
        "Knowledge Base & Grounded RAG",
        "Inspect bilingual FAQ & demo price list and verify local multilingual ChromaDB retrieval.",
        breadcrumb="AI Operations / Knowledge Base",
        right_badges=[
            (
                f"ChromaDB: {chroma['document_count']} chunks"
                if chroma["connected"]
                else "ChromaDB: Unavailable",
                "badge-teal" if chroma["connected"] else "badge-red",
            ),
            ("Demo Pricing Only (Not Official Quotes)", "badge-amber"),
        ],
    )

    render_kpi_row(
        [
            {
                "label": "Collection",
                "value": chroma["collection_name"],
                "sub": "Local ChromaDB store",
                "accent": "blue",
            },
            {
                "label": "Indexed Chunks",
                "value": chroma["document_count"],
                "sub": "Connection Verified" if chroma["connected"] else "Unavailable",
                "accent": "teal" if chroma["connected"] else "red",
            },
            {
                "label": "Embedding Model",
                "value": format_embedding_model_label(chroma.get("embedding_model")),
                "sub": chroma["embedding_model"],
                "accent": "slate",
            },
            {
                "label": "Groq Generation",
                "value": "Configured" if groq_status == "configured" else "Disabled",
                "sub": env["groq_model"],
                "accent": "blue" if groq_status == "configured" else "slate",
            },
        ]
    )

    # Interactive RAG Tester
    render_section_header(
        "Multilingual RAG Retrieval & QA Tester",
        "Test English, Hindi, or Hinglish customer questions against calibrated cosine thresholds",
    )

    if not chroma["connected"] or chroma["document_count"] == 0:
        render_empty_state(
            "ChromaDB Knowledge Base Unavailable",
            chroma.get("error")
            or "No indexed chunks found in ChromaDB. Run python -m rag.ingestion to build "
            "the vector store.",
        )
    else:
        with st.form("rag_tester_form"):
            q_col1, q_col2 = st.columns([3.3, 1.0])
            with q_col1:
                question = st.text_input(
                    "Customer Question (English, Hindi, or Hinglish)",
                    placeholder=(
                        "e.g. 'How much does washing machine drainage repair cost?' "
                        "or 'अगर मुझे अपॉइंटमेंट रद्द करनी हो तो क्या करना होगा?'"
                    ),
                )
            with q_col2:
                lang_choice = st.selectbox("Response Language", options=["en", "hi", "hinglish"])

            run_test = st.form_submit_button("Test Retrieval & Grounded QA", type="primary")

        if run_test and question.strip():
            with st.spinner("Running local multilingual ChromaDB retrieval..."):
                retriever = get_knowledge_retriever()
                retrieval = retriever.retrieve(question.strip())

            ret_badge = status_badge_html(
                "supported" if retrieval.is_supported else "rejected",
                label="Supported" if retrieval.is_supported else "Unsupported (Escalates)",
            )
            score_pct = max(0.0, min(100.0, retrieval.top_score * 100.0))
            thresh_pct = max(0.0, min(100.0, retrieval.threshold * 100.0))
            bar_color = "#10B981" if retrieval.is_supported else "#EF4444"

            st.markdown(
                f"""
                <div class="shramii-card-elevated">
                    <div style="display:flex;justify-content:space-between;align-items:center;
                                flex-wrap:wrap;gap:0.5rem;">
                        <div class="shramii-card-title" style="margin-bottom:0;">
                            Retrieval Assessment
                        </div>
                        <div>{ret_badge}</div>
                    </div>
                    <div class="shramii-kv-grid" style="margin-top:0.65rem;">
                        <div class="shramii-kv-item">
                            <div class="shramii-kv-label">Top Relevance Score</div>
                            <div class="shramii-kv-val">
                                <code>{retrieval.top_score:.4f}</code>
                            </div>
                        </div>
                        <div class="shramii-kv-item">
                            <div class="shramii-kv-label">Calibrated Threshold</div>
                            <div class="shramii-kv-val">
                                <code>{retrieval.threshold:.2f}</code>
                            </div>
                        </div>
                    </div>
                    <div style="position:relative;height:8px;background:#0B1020;border-radius:999px;
                                margin:0.75rem 0 0.55rem 0;border:1px solid #283650;">
                        <div style="width:{score_pct:.1f}%;height:100%;background:{bar_color};
                                    border-radius:999px;"></div>
                        <div style="position:absolute;left:{thresh_pct:.1f}%;top:-3px;bottom:-3px;
                                    width:2px;background:#F59E0B;"
                             title="Threshold {retrieval.threshold:.2f}"></div>
                    </div>
                    <div class="shramii-card-meta">
                        <strong>Decision Basis:</strong> {safe_html(retrieval.reason)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Grounded LLM Answer (only if Groq configured; never fabricate)
            if env["groq_configured"]:
                try:
                    with st.spinner("Generating strictly grounded Groq answer..."):
                        rag_ans = get_rag_service().answer_question(
                            RAGQueryInput(
                                customer_question=question.strip(),
                                preferred_language=lang_choice,
                            )
                        )
                    ans_badge = status_badge_html(
                        "supported" if rag_ans.is_supported else "awaiting_human_review",
                        label="Grounded Answer" if rag_ans.is_supported else "Escalated to Human",
                    )
                    st.markdown(
                        f"""
                        <div class="shramii-card">
                            <div style="display:flex;justify-content:space-between;
                                        align-items:center;flex-wrap:wrap;gap:0.4rem;">
                                <div class="shramii-card-title" style="margin-bottom:0;">
                                    Grounded RAG Response
                                </div>
                                <div>{ans_badge}</div>
                            </div>
                            <div class="shramii-card-meta"
                                 style="color:#F1F5F9;margin-top:0.55rem;font-size:0.9rem;">
                                {safe_html(rag_ans.answer)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if rag_ans.requires_human and rag_ans.handoff_reason:
                        st.warning(f"Human Handoff Triggered: {rag_ans.handoff_reason}")
                except GroqConfigurationError as exc:
                    st.info(str(exc))
                except Exception as exc:
                    st.error(f"RAG generation error: {exc}")
            else:
                if not retrieval.is_supported:
                    st.warning(
                        "Unsupported by knowledge base (below calibrated threshold). "
                        "In production this escalates directly to a human support specialist "
                        "without calling the LLM."
                    )
                else:
                    st.info(
                        "Retrieval succeeded with relevant source chunks below. "
                        "Configure `GROQ_API_KEY` in `.env` to also synthesize a grounded "
                        f"natural-language answer using `{env['groq_model']}`."
                    )

            render_section_header(
                "Retrieved Knowledge Chunks",
                "Source passages returned by ChromaDB similarity search",
            )
            if retrieval.chunks:
                for chunk in retrieval.chunks:
                    st.markdown(
                        f"""
                        <div class="shramii-card">
                            <div style="display:flex;justify-content:space-between;
                                        align-items:center;flex-wrap:wrap;gap:0.4rem;">
                                <span style="font-weight:600;color:#F8FAFC;font-size:0.88rem;">
                                    <code>{safe_html(chunk.source_file)}</code> ·
                                    {safe_html(chunk.section)}
                                </span>
                                <span class="shramii-badge badge-teal">
                                    Relevance: {chunk.relevance_score:.4f}
                                </span>
                            </div>
                            <div class="shramii-card-meta"
                                 style="margin-top:0.5rem;white-space:pre-wrap;">
                                {safe_html(chunk.content)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            elif retrieval.rejected_chunks:
                st.caption("Top below-threshold candidates (rejected to prevent hallucination):")
                for chunk in retrieval.rejected_chunks[:2]:
                    st.markdown(
                        f"""
                        <div class="shramii-card" style="border-style:dashed;">
                            <div style="display:flex;justify-content:space-between;
                                        align-items:center;flex-wrap:wrap;gap:0.4rem;">
                                <span style="color:#CBD5E1;font-size:0.85rem;">
                                    <code>{safe_html(chunk.source_file)}</code> ·
                                    {safe_html(chunk.section)}
                                </span>
                                <span class="shramii-badge badge-red">
                                    Score: {chunk.relevance_score:.4f} &lt;
                                    {retrieval.threshold:.2f}
                                </span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Authoritative Knowledge Documents
    render_section_header(
        "Authoritative Knowledge Documents",
        "Indexed Markdown sources powering the ChromaDB vector store",
    )
    st.warning(
        "All repair estimates in `price_list.md` are **fictional demonstration-only mock prices** "
        "in INR, not official Shramii quotations. Final pricing requires technician inspection."
    )

    tab_faq, tab_price = st.tabs(["FAQ Document (faq.md)", "Demo Price List (price_list.md)"])
    with tab_faq:
        if kb["faq_markdown"]:
            st.markdown(kb["faq_markdown"])
        else:
            st.error("`rag/documents/faq.md` not found.")
    with tab_price:
        if kb["price_list_markdown"]:
            st.markdown(kb["price_list_markdown"])
        else:
            st.error("`rag/documents/price_list.md` not found.")

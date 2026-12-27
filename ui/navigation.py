"""Enterprise sidebar shell and grouped Streamlit 1.69 multipage navigation."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ui.components import status_badge_html
from ui.data_access import get_system_status
from ui.pages.agent_workflow import render_agent_workflow_page
from ui.pages.appointments import render_appointments_page
from ui.pages.call_simulator import render_call_simulator_page
from ui.pages.human_review import render_human_review_page
from ui.pages.knowledge_base import render_knowledge_base_page
from ui.pages.observability import render_observability_page
from ui.pages.overview import render_overview_page
from ui.pages.technician_schedule import render_technician_schedule_page
from ui.styles import safe_html

APP_VERSION = "v1.1.0 · Phase 11"

_BRAND_LOGO_FULL_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="226" height="38" viewBox="0 0 226 38" '
    'fill="none">'
    "<defs>"
    '<linearGradient id="shramiiGrad" x1="0" y1="2" x2="34" y2="36" '
    'gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#2563EB"/>'
    '<stop offset="100%" stop-color="#14B8A6"/>'
    "</linearGradient>"
    "</defs>"
    '<rect x="0" y="2" width="34" height="34" rx="8.5" fill="url(#shramiiGrad)"/>'
    '<path d="M7.5 19h3.1l2.3-6.4 3.6 12.8 3.2-9.2 2.4 2.8h4.4" stroke="#FFFFFF" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    '<text x="44" y="17.5" fill="#F8FAFC" '
    'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" '
    'font-size="14.5" font-weight="700" letter-spacing="-0.2">Shramii Voice AI</text>'
    '<text x="44" y="31.5" fill="#94A3B8" '
    'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" '
    'font-size="9.5" font-weight="500">Appliance Repair Operations Console</text>'
    "</svg>"
)

_BRAND_LOGO_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="34" height="34" viewBox="0 0 34 34" '
    'fill="none">'
    "<defs>"
    '<linearGradient id="shramiiIconGrad" x1="0" y1="0" x2="34" y2="34" '
    'gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#2563EB"/>'
    '<stop offset="100%" stop-color="#14B8A6"/>'
    "</linearGradient>"
    "</defs>"
    '<rect x="0" y="0" width="34" height="34" rx="8.5" fill="url(#shramiiIconGrad)"/>'
    '<path d="M7.5 17h3.1l2.3-6.4 3.6 12.8 3.2-9.2 2.4 2.8h4.4" stroke="#FFFFFF" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


def render_sidebar_chrome(*, status: dict[str, Any] | None = None) -> None:
    """Render top sidebar brand lockup, System Connectivity panel, and footer."""
    resolved_status = status if status is not None else get_system_status()
    env = resolved_status["env"]

    pg_ok = resolved_status["postgres"]["connected"]
    mongo_ok = (
        resolved_status["mongodb"]["connected"]
        and resolved_status["mongodb"]["authenticated"]
    )
    chroma_ok = resolved_status["chroma"]["connected"]
    groq_status = env.get("groq_status", "configured" if env["groq_configured"] else "disabled")
    langsmith_status = env.get(
        "langsmith_status",
        "configured" if env["langsmith_active"] else "disabled",
    )

    st.logo(
        _BRAND_LOGO_FULL_SVG,
        size="large",
        icon_image=_BRAND_LOGO_ICON_SVG,
    )

    with st.sidebar:
        st.markdown(
            f"""
            <div class="shramii-sidebar-panel">
                <div class="shramii-sidebar-section-label">System Connectivity</div>
                <div class="shramii-status-row">
                    <span>PostgreSQL</span>
                    {status_badge_html("connection_verified" if pg_ok else "unavailable")}
                </div>
                <div class="shramii-status-row">
                    <span>MongoDB</span>
                    {status_badge_html("connection_verified" if mongo_ok else "unavailable")}
                </div>
                <div class="shramii-status-row">
                    <span>ChromaDB</span>
                    {status_badge_html("connection_verified" if chroma_ok else "unavailable")}
                </div>
                <div class="shramii-status-row">
                    <span>Groq LLM</span>
                    {status_badge_html(groq_status)}
                </div>
                <div class="shramii-status-row">
                    <span>LangSmith</span>
                    {status_badge_html(langsmith_status)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="shramii-sidebar-footer" aria-label="Shramii Voice AI footer">
                <span>Env: <strong>{safe_html(env['app_env'])}</strong></span>
                <span>{safe_html(APP_VERSION)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_navigation() -> dict[str, list[st.Page]]:
    """Return grouped enterprise navigation sections across all 8 Streamlit pages."""
    return {
        "Workspace": [
            st.Page(
                render_overview_page,
                title="Overview",
                icon=":material/dashboard:",
                url_path="overview",
                default=True,
            ),
            st.Page(
                render_appointments_page,
                title="Appointments",
                icon=":material/calendar_month:",
                url_path="appointments",
            ),
            st.Page(
                render_technician_schedule_page,
                title="Technician Schedule",
                icon=":material/engineering:",
                url_path="technician-schedule",
            ),
        ],
        "AI Operations": [
            st.Page(
                render_call_simulator_page,
                title="Call Simulator",
                icon=":material/call:",
                url_path="call-simulator",
            ),
            st.Page(
                render_agent_workflow_page,
                title="Agent Workflow",
                icon=":material/account_tree:",
                url_path="agent-workflow",
            ),
            st.Page(
                render_knowledge_base_page,
                title="Knowledge Base",
                icon=":material/menu_book:",
                url_path="knowledge-base",
            ),
        ],
        "Supervision": [
            st.Page(
                render_human_review_page,
                title="Human Review",
                icon=":material/fact_check:",
                url_path="human-review",
            ),
            st.Page(
                render_observability_page,
                title="Observability",
                icon=":material/monitoring:",
                url_path="observability",
            ),
        ],
    }

"""Main Streamlit entry point for Shramii Voice AI Operations Platform.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from agents.llm_config import configure_langsmith_tracing
from ui.data_access import (
    get_system_status,
    set_render_system_status,
    start_background_rag_warmup,
)
from ui.navigation import build_navigation, render_sidebar_chrome
from ui.styles import apply_theme_styles


def main() -> None:
    """Configure the multipage Streamlit application and run the selected page."""
    configure_langsmith_tracing()
    start_background_rag_warmup()
    st.set_page_config(
        page_title="Shramii Voice AI — Operations Platform",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme_styles()
    pages = build_navigation()
    current_page = st.navigation(pages, position="sidebar", expanded=True)
    system_status = get_system_status()
    render_sidebar_chrome(status=system_status)
    set_render_system_status(system_status)
    current_page.run()


if __name__ == "__main__":
    main()

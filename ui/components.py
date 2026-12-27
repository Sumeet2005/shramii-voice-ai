"""Reusable enterprise UI components for the Shramii Voice AI operations console."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from ui.styles import TOKENS, safe_html

_ACCENT_COLOR_MAP: dict[str, str] = {
    "blue": TOKENS["accent_primary"],
    "teal": TOKENS["accent_teal"],
    "green": TOKENS["success"],
    "amber": TOKENS["warning"],
    "red": TOKENS["danger"],
    "slate": "#64748B",
}


def status_badge_html(status: str | None, *, label: str | None = None) -> str:
    """Return an HTML-escaped semantic status pill (color + dot + text)."""
    raw = (status or "unknown").strip()
    key = raw.lower()

    if key in {
        "confirmed",
        "resolved",
        "approved",
        "completed",
    }:
        cls = "badge-green"
    elif key in {
        "available",
        "connected",
        "connection_verified",
        "live_probe_passed",
        "supported",
    }:
        cls = "badge-teal"
    elif key in {
        "pending_confirmation",
        "pending",
        "awaiting_customer",
        "reschedule_requested",
        "medium",
        "high",
    }:
        cls = "badge-amber"
    elif key in {"rescheduled", "in_progress", "detail_collection", "configured"}:
        cls = "badge-blue"
    elif key in {
        "escalated",
        "critical",
        "urgent",
        "urgent_safety",
        "blocked",
        "failed",
        "rejected",
        "awaiting_human_review",
        "disconnected",
        "unavailable",
    }:
        cls = "badge-red"
    else:
        cls = "badge-slate"

    display_text = safe_html(label if label is not None else raw.replace("_", " ").title())
    return (
        f'<span class="shramii-badge {cls}">'
        f'<span class="shramii-badge-dot"></span>'
        f"{display_text}</span>"
    )


def urgency_badge_html(urgency: str | None) -> str:
    """Return a semantic urgency pill indicator."""
    raw = (urgency or "low").strip().lower()
    if raw == "critical":
        return status_badge_html("critical", label="Critical")
    if raw == "high":
        return status_badge_html("high", label="High")
    if raw == "medium":
        return status_badge_html("medium", label="Medium")
    return status_badge_html("low", label="Low")


def render_page_header(
    title: str,
    subtitle: str,
    *,
    breadcrumb: str | None = None,
    right_badges: list[tuple[str, str]] | None = None,
) -> None:
    """Render a consistent enterprise page header with breadcrumb and status pills."""
    crumb_html = ""
    if breadcrumb:
        parts = [p.strip() for p in breadcrumb.split("/") if p.strip()]
        if len(parts) > 1:
            prefix = " / ".join(safe_html(p) for p in parts[:-1])
            crumb_html = (
                f'<div class="shramii-breadcrumb">{prefix} / '
                f"<span>{safe_html(parts[-1])}</span></div>"
            )
        elif parts:
            crumb_html = f'<div class="shramii-breadcrumb"><span>{safe_html(parts[0])}</span></div>'

    badge_html = ""
    if right_badges:
        pills = " ".join(
            f'<span class="shramii-badge {safe_html(cls)}">{safe_html(text)}</span>'
            for text, cls in right_badges
        )
        badge_html = f'<div class="shramii-header-badges">{pills}</div>'

    st.markdown(
        f"""
        <div class="shramii-page-header">
            <div>
                {crumb_html}
                <h1 class="shramii-page-title">{safe_html(title)}</h1>
                <div class="shramii-page-subtitle">{safe_html(subtitle)}</div>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(
    title: str,
    subtitle: str | None = None,
    *,
    badge_html: str = "",
) -> None:
    """Render a consistent section heading with optional subtitle and right pill."""
    sub_html = f'<div class="shramii-section-sub">{safe_html(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="shramii-section-header">
            <div>
                <div class="shramii-section-title">{safe_html(title)}</div>
                {sub_html}
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: list[dict[str, Any]]) -> None:
    """Render an equal-height responsive horizontal grid of enterprise KPI cards."""
    if not items:
        return

    cols = max(1, min(len(items), 6))
    cards: list[str] = []
    for item in items:
        accent_key = str(item.get("accent", "blue")).lower()
        accent_hex = _ACCENT_COLOR_MAP.get(accent_key, TOKENS["accent_primary"])
        raw_val = item.get("value", 0)
        val_str = str(raw_val)
        val_cls = (
            "shramii-kpi-value shramii-kpi-value-sm"
            if len(val_str) > 14
            else "shramii-kpi-value"
        )
        sub = item.get("sub", "")
        sub_html = f'<div class="shramii-kpi-sub">{safe_html(sub)}</div>' if sub else ""
        cards.append(
            f'<div class="shramii-kpi-card" style="--kpi-accent:{accent_hex};">'
            f'  <div class="shramii-kpi-label">{safe_html(item.get("label", ""))}</div>'
            f'  <div class="{val_cls}">{safe_html(val_str)}</div>'
            f"  {sub_html}"
            f"</div>"
        )

    st.markdown(
        f'<div class="shramii-kpi-grid" style="--kpi-cols:{cols};">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str) -> None:
    """Render an intentional enterprise empty-state container."""
    st.markdown(
        f"""
        <div class="shramii-empty">
            <div class="shramii-empty-title">{safe_html(title)}</div>
            <div class="shramii-empty-desc">{safe_html(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_execution_strip(agents: list[str]) -> str:
    """Return HTML for a horizontal stepped execution pipeline of LangGraph node names."""
    if not agents:
        return '<span style="color:#64748B;font-size:0.78rem;">No nodes executed yet</span>'
    parts: list[str] = ['<div class="shramii-flow-strip">']
    for idx, node in enumerate(agents):
        if idx > 0:
            parts.append('<span class="shramii-flow-arrow">&rarr;</span>')
        parts.append(f'<span class="shramii-flow-chip">{safe_html(node)}</span>')
    parts.append("</div>")
    return "".join(parts)


def _format_timestamp(ts: Any) -> str:
    if ts is None:
        return ""
    if isinstance(ts, datetime):
        return ts.strftime("%H:%M:%S IST")
    raw = str(ts).strip()
    if "T" in raw and len(raw) >= 19:
        return f"{raw[11:19]} IST"
    return raw[:19]


def render_conversation_messages(messages: list[dict[str, Any]]) -> None:
    """Render chronological call transcript messages in an Intercom-style container."""
    if not messages:
        render_empty_state(
            "Conversation Ready",
            "Select a customer appointment above and click Start Simulated Call to initiate "
            "a live LangGraph workflow thread.",
        )
        return

    parts = ['<div class="shramii-chat-wrap">']
    for msg in messages:
        speaker_raw = str(msg.get("speaker", "system")).lower()
        content = safe_html(msg.get("message_content", ""))
        ts_str = safe_html(_format_timestamp(msg.get("timestamp")))
        lang_raw = str(msg.get("language") or "").strip().upper()
        lang_tag = (
            f'<span style="font-size:0.65rem;padding:0.06rem 0.34rem;border-radius:4px;'
            f'background:rgba(148,163,184,0.14);color:#CBD5E1;margin-left:0.35rem;">'
            f"{safe_html(lang_raw)}</span>"
            if lang_raw
            else ""
        )

        if speaker_raw == "agent":
            css_cls = "shramii-msg-agent"
            speaker_label = "Shramii Voice AI"
        elif speaker_raw == "customer":
            css_cls = "shramii-msg-customer"
            speaker_label = "Customer"
        elif speaker_raw == "human_operator":
            css_cls = "shramii-msg-human"
            speaker_label = "Human Operator"
        else:
            css_cls = "shramii-msg-system"
            speaker_label = "System"

        parts.append(
            f'<div class="shramii-msg {css_cls}">'
            f'  <div class="shramii-msg-header">'
            f'    <span>{safe_html(speaker_label)}{lang_tag}</span>'
            f'    <span class="shramii-msg-ts">{ts_str}</span>'
            f"  </div>"
            f"  <div>{content}</div>"
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _theme_mermaid_for_dark_ui(mermaid_source: str) -> str:
    """Replace light-mode LangGraph export classDefs with high-contrast dark theme styles."""
    lines: list[str] = []
    for line in mermaid_source.splitlines():
        stripped = line.strip()
        if stripped.startswith("classDef default"):
            lines.append(
                "\tclassDef default fill:#192640,stroke:#3B82F6,stroke-width:1.5px,"
                "color:#F8FAFC,line-height:1.2"
            )
        elif stripped.startswith("classDef first"):
            lines.append(
                "\tclassDef first fill:#0F2942,stroke:#14B8A6,stroke-width:1.5px,color:#F8FAFC"
            )
        elif stripped.startswith("classDef last"):
            lines.append(
                "\tclassDef last fill:#1E2D4A,stroke:#10B981,stroke-width:1.5px,color:#F8FAFC"
            )
        else:
            lines.append(line)
    return "\n".join(lines)


def render_mermaid_diagram(mermaid_source: str, *, height: int = 680) -> None:
    """Safely render a Mermaid diagram inside a dark enterprise iframe component."""
    themed_source = _theme_mermaid_for_dark_ui(mermaid_source)
    escaped_source = safe_html(themed_source)
    svg_max_h = max(360, height - 36)
    html_doc = f"""
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="utf-8" />
        <style>
          * {{ box-sizing: border-box; }}
          html, body {{
            background: #0D1424;
            color: #F1F5F9;
            margin: 0;
            padding: 14px;
            width: 100%;
            height: 100%;
            overflow: hidden;
            font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
          }}
          #diagram-root {{
            width: 100%;
            height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
          }}
          #diagram-root svg {{
            max-width: 100% !important;
            max-height: {svg_max_h}px !important;
            width: auto !important;
            height: auto !important;
          }}
          .nodeLabel, .label, svg text {{
            fill: #F8FAFC !important;
            color: #F8FAFC !important;
            font-weight: 600 !important;
            font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif !important;
          }}
          .edgePath .path {{
            stroke: #14B8A6 !important;
            stroke-width: 1.6px !important;
          }}
          marker path {{
            fill: #14B8A6 !important;
            stroke: #14B8A6 !important;
          }}
          .fallback-box {{
            font-family: ui-monospace, SFMono-Regular, monospace;
            font-size: 12px;
            color: #94A3B8;
            white-space: pre-wrap;
            text-align: left;
            padding: 12px;
            border: 1px dashed #283650;
            border-radius: 8px;
            background: #0B1020;
            max-height: 100%;
            overflow: auto;
          }}
        </style>
      </head>
      <body>
        <div id="diagram-root">
          <div class="fallback-box">Loading LangGraph diagram...</div>
        </div>
        <script type="module">
          const source = {escaped_source!r};
          const root = document.getElementById('diagram-root');
          function unescapeHtml(str) {{
            const el = document.createElement('textarea');
            el.innerHTML = str;
            return el.value;
          }}
          try {{
            const {{ default: mermaid }} = await import(
              'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs'
            );
            mermaid.initialize({{
              startOnLoad: false,
              theme: 'dark',
              securityLevel: 'loose',
              flowchart: {{
                useMaxWidth: true,
                htmlLabels: true,
                curve: 'basis',
                nodeSpacing: 44,
                rankSpacing: 48
              }},
              themeVariables: {{
                primaryColor: '#192640',
                primaryTextColor: '#F8FAFC',
                primaryBorderColor: '#3B82F6',
                lineColor: '#14B8A6',
                secondaryColor: '#141E32',
                tertiaryColor: '#0B1020',
                fontSize: '14px'
              }}
            }});
            const decoded = unescapeHtml(source);
            const {{ svg }} = await mermaid.render('shramiiGraphSvg', decoded);
            root.innerHTML = svg;
          }} catch (err) {{
            root.innerHTML = '<div class="fallback-box">' + source + '</div>';
          }}
        </script>
      </body>
    </html>
    """
    st.iframe(html_doc, height=height)

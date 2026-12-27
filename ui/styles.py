"""Centralized Aurora Glass — Midnight Minimal enterprise design system."""

from __future__ import annotations

import html

import streamlit as st

TOKENS: dict[str, str] = {
    "bg_app": "#070B16",
    "bg_sidebar": "#060A14",
    "surface_primary": "#0F172A",
    "surface_secondary": "#152036",
    "surface_elevated": "#1B2945",
    "border": "rgba(148, 163, 184, 0.16)",
    "border_subtle": "rgba(148, 163, 184, 0.10)",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent_primary": "#3B82F6",
    "accent_primary_hover": "#2563EB",
    "accent_violet": "#6366F1",
    "accent_teal": "#14B8A6",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "radius_sm": "6px",
    "radius_md": "11px",
    "radius_lg": "14px",
}

BRAND_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg-app: #070B16;
        --bg-sidebar: #060A14;
        --surface-1: rgba(15, 23, 42, 0.86);
        --surface-2: rgba(21, 32, 54, 0.90);
        --surface-3: rgba(28, 42, 70, 0.94);
        --surface-solid: rgba(13, 20, 36, 0.95);
        --border: rgba(148, 163, 184, 0.16);
        --border-subtle: rgba(148, 163, 184, 0.10);
        --border-hover: rgba(96, 165, 250, 0.34);
        --glass-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.05);
        --shadow-card: 0 8px 24px rgba(2, 6, 23, 0.38);
        --shadow-card-hover: 0 12px 30px rgba(2, 6, 23, 0.50);
        --text-1: #F1F5F9;
        --text-2: #94A3B8;
        --text-3: #64748B;
        --blue: #3B82F6;
        --blue-dark: #2563EB;
        --violet: #6366F1;
        --teal: #14B8A6;
        --green: #10B981;
        --amber: #F59E0B;
        --red: #EF4444;
        --radius-sm: 6px;
        --radius-md: 11px;
        --radius-lg: 14px;
        --ease-smooth: cubic-bezier(0.22, 1, 0.36, 1);
        --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        --font-mono: 'JetBrains Mono', 'Cascadia Code', ui-monospace, SFMono-Regular, monospace;
    }

    /* Slow atmospheric aurora keyframes (28s and 34s cycles, GPU-composited) */
    @keyframes shramiiAuroraDriftA {
        0% {
            transform: translate3d(-2.5%, -2%, 0) scale(1);
        }
        50% {
            transform: translate3d(2.5%, 2%, 0) scale(1.045);
        }
        100% {
            transform: translate3d(-1.5%, 3%, 0) scale(1.02);
        }
    }
    @keyframes shramiiAuroraDriftB {
        0% {
            transform: translate3d(2%, 1.5%, 0) scale(1.03);
        }
        50% {
            transform: translate3d(-2.5%, -1.5%, 0) scale(0.99);
        }
        100% {
            transform: translate3d(1.5%, -2.5%, 0) scale(1.04);
        }
    }
    @keyframes shramiiFadeRise {
        from {
            opacity: 0;
            transform: translateY(5px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Base Midnight Navy shell + Aurora Glass layered background */
    html, body, .stApp {
        background-color: var(--bg-app);
        color: var(--text-1);
        font-family: var(--font-sans);
    }

    div[data-testid="stAppViewContainer"] {
        background-color: var(--bg-app);
        position: relative;
        overflow-x: hidden;
    }
    div[data-testid="stAppViewContainer"]::before,
    div[data-testid="stAppViewContainer"]::after {
        content: "";
        position: fixed;
        inset: -14%;
        pointer-events: none;
        z-index: 0;
        will-change: transform;
    }
    div[data-testid="stAppViewContainer"]::before {
        background:
            radial-gradient(
                46% 42% at 22% 14%,
                rgba(30, 58, 138, 0.28) 0%,
                rgba(30, 58, 138, 0) 72%
            ),
            radial-gradient(
                42% 38% at 78% 16%,
                rgba(59, 130, 246, 0.17) 0%,
                rgba(59, 130, 246, 0) 70%
            ),
            radial-gradient(
                44% 40% at 54% 46%,
                rgba(99, 102, 241, 0.13) 0%,
                rgba(99, 102, 241, 0) 72%
            ),
            radial-gradient(
                44% 42% at 84% 84%,
                rgba(20, 184, 166, 0.13) 0%,
                rgba(20, 184, 166, 0) 70%
            );
        filter: blur(56px);
        animation: shramiiAuroraDriftA 28s ease-in-out infinite alternate;
    }
    div[data-testid="stAppViewContainer"]::after {
        background:
            radial-gradient(
                38% 36% at 26% 80%,
                rgba(109, 40, 217, 0.10) 0%,
                rgba(109, 40, 217, 0) 70%
            ),
            radial-gradient(
                36% 34% at 66% 24%,
                rgba(20, 184, 166, 0.11) 0%,
                rgba(20, 184, 166, 0) 70%
            ),
            radial-gradient(
                40% 34% at 40% 8%,
                rgba(37, 99, 235, 0.12) 0%,
                rgba(37, 99, 235, 0) 72%
            );
        filter: blur(72px);
        animation: shramiiAuroraDriftB 34s ease-in-out infinite alternate;
    }

    section[data-testid="stMain"],
    div[data-testid="stMain"] {
        background: transparent !important;
        position: relative;
        z-index: 1;
    }

    .block-container,
    div[data-testid="stMainBlockContainer"] {
        padding-top: 3.65rem !important;
        padding-bottom: 2.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1440px;
        position: relative;
        z-index: 1;
    }

    /* Translucent top glass bar while preserving sidebar expand/collapse */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(7, 11, 22, 0.76);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-bottom: 1px solid var(--border-subtle);
    }

    /* Darker, solid anchor sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border);
        box-shadow: 4px 0 24px rgba(2, 6, 23, 0.45);
        z-index: 2;
    }
    section[data-testid="stSidebar"] > div:first-child {
        background-color: var(--bg-sidebar) !important;
        padding-top: 0 !important;
    }

    /* Compact top brand header + collapse button alignment */
    div[data-testid="stSidebarHeader"] {
        padding: 0.72rem 0.65rem 0.65rem 0.85rem !important;
        margin-bottom: 0.25rem !important;
        height: auto !important;
        min-height: 0 !important;
        border-bottom: 1px solid var(--border-subtle);
        align-items: center !important;
        gap: 0.35rem;
    }
    section[data-testid="stSidebar"] img[data-testid="stLogo"] {
        height: 36px !important;
        width: auto !important;
        max-width: calc(100% - 2.35rem) !important;
        object-fit: contain;
        display: block;
    }
    header[data-testid="stHeader"] img[data-testid="stLogo"] {
        height: 28px !important;
        width: 28px !important;
        object-fit: contain;
    }
    div[data-testid="stSidebarCollapseButton"] {
        margin-left: auto;
        flex-shrink: 0;
    }

    /* Sidebar navigation groups & smooth transitions */
    div[data-testid="stSidebarNav"] {
        padding-top: 0.15rem !important;
        padding-bottom: 0.45rem !important;
        max-height: none !important;
        border-bottom: 1px solid var(--border-subtle);
    }
    div[data-testid="stSidebarNav"] ul {
        padding-top: 0.05rem !important;
        padding-bottom: 0.05rem !important;
    }
    div[data-testid="stSidebarNav"] [data-testid="stNavSectionHeader"] {
        font-size: 0.66rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-3);
        padding: 0.48rem 0.7rem 0.18rem 0.7rem;
        margin-top: 0.15rem;
    }
    div[data-testid="stSidebarNav"] > ul > li:not(:first-child) [data-testid="stNavSectionHeader"] {
        border-top: 1px solid rgba(148, 163, 184, 0.10);
        margin-top: 0.35rem;
        padding-top: 0.55rem;
    }
    div[data-testid="stSidebarNav"] a {
        border-radius: 8px;
        margin: 0.05rem 0.5rem;
        padding: 0.34rem 0.6rem;
        font-size: 0.84rem;
        font-weight: 500;
        color: var(--text-2);
        transition:
            background-color 0.18s var(--ease-smooth),
            color 0.18s var(--ease-smooth),
            transform 0.18s var(--ease-smooth),
            box-shadow 0.18s var(--ease-smooth);
    }
    div[data-testid="stSidebarNav"] a span[data-testid="stIconMaterial"] {
        font-size: 1.05rem !important;
        line-height: 1 !important;
    }
    div[data-testid="stSidebarNav"] a:hover {
        background-color: rgba(59, 130, 246, 0.11);
        color: var(--text-1);
        transform: translateX(2px);
    }
    div[data-testid="stSidebarNav"] a[aria-current="page"] {
        background: linear-gradient(
            90deg,
            rgba(59, 130, 246, 0.20) 0%,
            rgba(20, 184, 166, 0.08) 100%
        );
        color: #F8FAFC;
        font-weight: 600;
        box-shadow: inset 3px 0 0 var(--blue), 0 2px 10px rgba(37, 99, 235, 0.12);
    }
    div[data-testid="stSidebarNavSeparator"] {
        display: none;
    }

    /* Sidebar user content (connectivity + footer) */
    div[data-testid="stSidebarUserContent"] {
        padding: 0.6rem 0.85rem 0.75rem 0.85rem !important;
    }

    /* Sidebar connectivity card */
    .shramii-sidebar-panel {
        background-color: rgba(15, 23, 42, 0.78);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-md);
        padding: 0.6rem 0.75rem;
        margin: 0 0 0.55rem 0;
        box-shadow: var(--glass-highlight);
    }
    .shramii-sidebar-section-label {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-3);
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .shramii-status-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.76rem;
        padding: 0.2rem 0;
        color: #CBD5E1;
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    }
    .shramii-status-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .shramii-sidebar-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.72rem;
        color: var(--text-3);
        border-top: 1px solid var(--border-subtle);
        padding-top: 0.55rem;
        margin-top: 0.2rem;
    }

    /* Page header with restrained entrance */
    .shramii-page-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 0.75rem 1.25rem;
        margin-bottom: 1.15rem;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid var(--border);
        animation: shramiiFadeRise 0.28s var(--ease-smooth) both;
    }
    .shramii-breadcrumb {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-3);
        margin-bottom: 0.25rem;
    }
    .shramii-breadcrumb span {
        background: linear-gradient(90deg, #60A5FA 0%, #2DD4BF 100%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .shramii-page-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .shramii-page-subtitle {
        font-size: 0.88rem;
        color: var(--text-2);
        margin-top: 0.28rem;
        line-height: 1.4;
    }
    .shramii-header-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        align-items: center;
        padding-top: 0.2rem;
    }

    /* Section headers */
    .shramii-section-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 1.2rem 0 0.7rem 0;
    }
    .shramii-section-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #F8FAFC;
        letter-spacing: -0.01em;
    }
    .shramii-section-sub {
        font-size: 0.8rem;
        color: var(--text-2);
    }

    /* Equal-height responsive KPI grid — Aurora Dark Glass cards */
    .shramii-kpi-grid {
        display: grid;
        grid-template-columns: repeat(var(--kpi-cols, 4), minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 0.75rem;
        animation: shramiiFadeRise 0.32s var(--ease-smooth) both;
    }
    .shramii-kpi-card {
        position: relative;
        overflow: hidden;
        background:
            linear-gradient(180deg, rgba(255, 255, 255, 0.03) 0%, rgba(15, 23, 42, 0) 48%),
            var(--surface-1);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.92rem 1.05rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 92px;
        box-shadow: var(--shadow-card), var(--glass-highlight);
        transition:
            transform 0.2s var(--ease-smooth),
            border-color 0.2s var(--ease-smooth),
            background-color 0.2s var(--ease-smooth),
            box-shadow 0.2s var(--ease-smooth);
    }
    .shramii-kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(
            90deg,
            var(--kpi-accent, var(--blue)) 0%,
            rgba(20, 184, 166, 0.35) 65%,
            transparent 100%
        );
    }
    .shramii-kpi-card:hover {
        transform: translateY(-2px);
        border-color: var(--border-hover);
        background-color: var(--surface-2);
        box-shadow: var(--shadow-card-hover), var(--glass-highlight);
    }
    .shramii-kpi-label {
        font-size: 0.71rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-2);
        font-weight: 600;
        line-height: 1.3;
    }
    .shramii-kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.28rem;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
        word-break: break-word;
    }
    .shramii-kpi-value-sm {
        font-size: 1.08rem;
        font-weight: 600;
    }
    .shramii-kpi-sub {
        font-size: 0.75rem;
        color: var(--text-3);
        margin-top: 0.3rem;
        line-height: 1.35;
    }

    /* Dark glass surface cards */
    .shramii-card {
        background:
            linear-gradient(180deg, rgba(255, 255, 255, 0.025) 0%, rgba(15, 23, 42, 0) 45%),
            var(--surface-1);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
        box-shadow: var(--shadow-card), var(--glass-highlight);
        transition:
            transform 0.2s var(--ease-smooth),
            border-color 0.2s var(--ease-smooth),
            box-shadow 0.2s var(--ease-smooth);
    }
    .shramii-card:hover {
        border-color: rgba(148, 163, 184, 0.26);
        box-shadow: var(--shadow-card-hover), var(--glass-highlight);
    }
    .shramii-card-elevated {
        background:
            linear-gradient(135deg, rgba(59, 130, 246, 0.06) 0%, rgba(20, 184, 166, 0.03) 100%),
            var(--surface-2);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: var(--radius-md);
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: var(--shadow-card), var(--glass-highlight);
    }
    .shramii-card-critical {
        background:
            linear-gradient(135deg, rgba(239, 68, 68, 0.10) 0%, rgba(15, 23, 42, 0.92) 70%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(239, 68, 68, 0.42);
        border-left: 4px solid var(--red);
        border-radius: var(--radius-md);
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: var(--shadow-card);
    }
    .shramii-card-resolved {
        background:
            linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(15, 23, 42, 0.90) 70%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-left: 4px solid var(--green);
        border-radius: var(--radius-md);
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        box-shadow: var(--shadow-card);
    }
    .shramii-card-title {
        font-size: 0.94rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-bottom: 0.3rem;
    }
    .shramii-card-meta {
        font-size: 0.82rem;
        color: var(--text-2);
        line-height: 1.5;
    }
    .shramii-card-meta strong {
        color: #CBD5E1;
        font-weight: 600;
    }
    .shramii-card-meta code {
        font-family: var(--font-mono);
        font-size: 0.78rem;
        background: rgba(7, 11, 22, 0.78);
        color: #93C5FD;
        padding: 0.1rem 0.36rem;
        border-radius: 4px;
        border: 1px solid rgba(148, 163, 184, 0.18);
    }

    /* Chart frame */
    .shramii-chart-box {
        background-color: var(--surface-solid);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.85rem 1rem 0.4rem 1rem;
        margin-bottom: 0.75rem;
        box-shadow: var(--shadow-card), var(--glass-highlight);
    }
    .shramii-chart-title {
        font-size: 0.86rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-bottom: 0.12rem;
    }
    .shramii-chart-sub {
        font-size: 0.75rem;
        color: var(--text-3);
        margin-bottom: 0.5rem;
    }

    /* Key-Value structured telemetry grid */
    .shramii-kv-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.55rem 0.85rem;
        margin-top: 0.45rem;
    }
    .shramii-kv-item {
        background: rgba(7, 11, 22, 0.62);
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-sm);
        padding: 0.48rem 0.65rem;
    }
    .shramii-kv-label {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-3);
        font-weight: 600;
    }
    .shramii-kv-val {
        font-size: 0.84rem;
        color: var(--text-1);
        font-weight: 500;
        margin-top: 0.14rem;
        word-break: break-word;
    }

    /* Refined status & urgency pill badges */
    .shramii-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.34rem;
        padding: 0.17rem 0.56rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        letter-spacing: 0.015em;
        border: 1px solid transparent;
        white-space: nowrap;
        line-height: 1.35;
        transition: border-color 0.18s ease, background-color 0.18s ease;
    }
    .shramii-badge-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: currentColor;
        box-shadow: 0 0 6px currentColor;
        flex-shrink: 0;
    }
    .badge-teal {
        background: rgba(20, 184, 166, 0.13);
        color: #2DD4BF;
        border-color: rgba(20, 184, 166, 0.32);
    }
    .badge-green {
        background: rgba(16, 185, 129, 0.13);
        color: #34D399;
        border-color: rgba(16, 185, 129, 0.34);
    }
    .badge-blue {
        background: rgba(59, 130, 246, 0.14);
        color: #60A5FA;
        border-color: rgba(59, 130, 246, 0.34);
    }
    .badge-amber {
        background: rgba(245, 158, 11, 0.13);
        color: #FBBF24;
        border-color: rgba(245, 158, 11, 0.34);
    }
    .badge-red {
        background: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border-color: rgba(239, 68, 68, 0.38);
    }
    .badge-slate {
        background: rgba(148, 163, 184, 0.12);
        color: #CBD5E1;
        border-color: rgba(148, 163, 184, 0.26);
    }

    /* Agent execution timeline strip */
    .shramii-flow-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem;
        margin-top: 0.45rem;
    }
    .shramii-flow-chip {
        font-family: var(--font-mono);
        font-size: 0.72rem;
        font-weight: 500;
        padding: 0.2rem 0.52rem;
        border-radius: 6px;
        background: rgba(21, 32, 54, 0.92);
        border: 1px solid var(--border);
        color: #E2E8F0;
    }
    .shramii-flow-arrow {
        color: var(--text-3);
        font-size: 0.76rem;
        font-weight: 600;
    }

    /* High-contrast conversation workspace (solid dark glass for crisp reading) */
    .shramii-chat-wrap {
        background: var(--surface-solid);
        border: 1px solid var(--border);
        border-radius: var(--radius-lg);
        padding: 0.95rem 1rem;
        display: flex;
        flex-direction: column;
        gap: 0.7rem;
        margin-bottom: 0.9rem;
        box-shadow: var(--shadow-card), var(--glass-highlight);
    }
    .shramii-msg {
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        font-size: 0.88rem;
        line-height: 1.52;
        white-space: pre-wrap;
        max-width: 86%;
        word-break: break-word;
    }
    .shramii-msg-agent {
        align-self: flex-start;
        background: rgba(21, 32, 54, 0.95);
        border: 1px solid var(--border);
        border-left: 3px solid var(--teal);
        color: var(--text-1);
    }
    .shramii-msg-customer {
        align-self: flex-end;
        background: linear-gradient(
            135deg,
            rgba(37, 99, 235, 0.22) 0%,
            rgba(59, 130, 246, 0.14) 100%
        );
        border: 1px solid rgba(59, 130, 246, 0.38);
        border-right: 3px solid var(--blue);
        color: #F8FAFC;
    }
    .shramii-msg-system {
        align-self: center;
        max-width: 94%;
        background: rgba(15, 23, 42, 0.85);
        border: 1px dashed var(--border);
        color: var(--text-2);
        font-size: 0.81rem;
    }
    .shramii-msg-human {
        align-self: flex-start;
        max-width: 92%;
        background: rgba(16, 185, 129, 0.11);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-left: 3px solid var(--green);
        color: #ECFDF5;
    }
    .shramii-msg-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        font-size: 0.72rem;
        color: var(--text-2);
        margin-bottom: 0.32rem;
        font-weight: 600;
    }
    .shramii-msg-ts {
        font-family: var(--font-mono);
        font-size: 0.69rem;
        color: var(--text-3);
        font-weight: 500;
    }

    /* Dispatch timeline slot items */
    .shramii-slot-item {
        background: var(--surface-1);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid var(--border);
        border-left: 3px solid var(--slot-accent, var(--blue));
        border-radius: var(--radius-md);
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.5rem;
        margin-left: 0.65rem;
        display: grid;
        grid-template-columns: 128px minmax(0, 1fr) auto;
        gap: 0.45rem 0.9rem;
        align-items: center;
        box-shadow: 0 4px 14px rgba(2, 6, 23, 0.28), var(--glass-highlight);
        transition:
            transform 0.18s var(--ease-smooth),
            border-color 0.18s var(--ease-smooth);
    }
    .shramii-slot-item:hover {
        transform: translateY(-1px);
        border-color: var(--border-hover);
    }
    .shramii-slot-open {
        background: rgba(20, 184, 166, 0.06);
        border-style: dashed;
        border-color: rgba(20, 184, 166, 0.32);
        border-left: 3px solid var(--teal);
    }
    .shramii-slot-time {
        font-family: var(--font-mono);
        font-size: 0.8rem;
        font-weight: 600;
        color: #7DD3FC;
        font-variant-numeric: tabular-nums;
    }
    .shramii-slot-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #F8FAFC;
    }
    .shramii-slot-detail {
        font-size: 0.79rem;
        color: var(--text-2);
        margin-top: 0.16rem;
        line-height: 1.4;
    }

    /* Empty state card */
    .shramii-empty {
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px dashed var(--border);
        border-radius: var(--radius-md);
        padding: 1.35rem 1.25rem;
        text-align: center;
        margin: 0.5rem 0 0.85rem 0;
    }
    .shramii-empty-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #E2E8F0;
    }
    .shramii-empty-desc {
        font-size: 0.81rem;
        color: var(--text-2);
        margin-top: 0.25rem;
        line-height: 1.45;
    }

    /* Quote block for customer messages in Human Review */
    .shramii-quote {
        background: rgba(7, 11, 22, 0.72);
        border-left: 3px solid var(--blue);
        border-radius: 0 6px 6px 0;
        padding: 0.55rem 0.75rem;
        margin: 0.45rem 0;
        font-size: 0.84rem;
        color: #E2E8F0;
        font-style: italic;
    }

    /* Native Streamlit widget refinement with soft hover gradients */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.84rem;
        border: 1px solid var(--border);
        background: linear-gradient(180deg, rgba(28, 42, 70, 0.92) 0%, rgba(18, 28, 48, 0.95) 100%);
        color: var(--text-1);
        padding: 0.42rem 0.65rem;
        white-space: nowrap;
        box-shadow: var(--glass-highlight);
        transition:
            transform 0.18s var(--ease-smooth),
            border-color 0.18s var(--ease-smooth),
            background 0.18s var(--ease-smooth),
            box-shadow 0.18s var(--ease-smooth);
    }
    .stButton > button:hover:not(:disabled) {
        border-color: var(--border-hover);
        background: linear-gradient(
            135deg,
            rgba(37, 99, 235, 0.26) 0%,
            rgba(20, 184, 166, 0.16) 100%
        );
        color: #FFFFFF;
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(2, 6, 23, 0.42), var(--glass-highlight);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #3B82F6 62%, #0EA5E9 100%);
        border-color: rgba(96, 165, 250, 0.55);
        color: #FFFFFF;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.28), var(--glass-highlight);
    }
    .stButton > button[kind="primary"]:hover:not(:disabled) {
        background: linear-gradient(135deg, #3B82F6 0%, #2563EB 55%, #14B8A6 100%);
        border-color: rgba(147, 197, 253, 0.72);
        box-shadow: 0 8px 22px rgba(59, 130, 246, 0.36);
    }
    .stButton > button:focus-visible {
        outline: 2px solid #60A5FA;
        outline-offset: 2px;
    }
    .stButton > button:disabled {
        opacity: 0.45;
    }

    /* Tabs refinement */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 0.9rem;
        font-size: 0.84rem;
        font-weight: 600;
        color: var(--text-2);
        transition: background-color 0.18s ease, color 0.18s ease;
    }
    .stTabs [aria-selected="true"] {
        color: #F8FAFC !important;
        background: linear-gradient(
            180deg,
            rgba(59, 130, 246, 0.16) 0%,
            rgba(20, 184, 166, 0.06) 100%
        );
    }

    /* Solid dark-glass frames for tables, expanders, forms & chart containers */
    div[data-testid="stDataFrame"] {
        background-color: var(--surface-solid);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        overflow: hidden;
        box-shadow: var(--shadow-card);
    }
    div[data-testid="stExpander"] {
        background-color: var(--surface-solid);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-card);
    }
    div[data-testid="stForm"] {
        background-color: var(--surface-solid);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.9rem 1rem;
        box-shadow: var(--shadow-card), var(--glass-highlight);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--surface-solid);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
        padding: 0.25rem 0.4rem !important;
        box-shadow: var(--shadow-card), var(--glass-highlight);
    }

    /* Responsive layout guards (1366x768 & narrow viewports) */
    @media (max-width: 1440px) {
        .stButton > button {
            padding: 0.4rem 0.42rem;
            font-size: 0.79rem;
        }
        .stButton > button p {
            font-size: 0.79rem;
        }
    }
    @media (max-width: 1280px) {
        .block-container,
        div[data-testid="stMainBlockContainer"] {
            padding-left: 1.25rem;
            padding-right: 1.25rem;
        }
        .shramii-kpi-grid {
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        }
    }
    @media (max-width: 900px) {
        .shramii-slot-item {
            grid-template-columns: 1fr;
            margin-left: 0;
        }
        .shramii-kv-grid {
            grid-template-columns: 1fr;
        }
        .shramii-msg {
            max-width: 96%;
        }
    }

    /* Accessibility: respect prefers-reduced-motion */
    @media (prefers-reduced-motion: reduce) {
        div[data-testid="stAppViewContainer"]::before,
        div[data-testid="stAppViewContainer"]::after,
        .shramii-page-header,
        .shramii-kpi-grid {
            animation: none !important;
        }
        .shramii-kpi-card,
        .shramii-card,
        .shramii-slot-item,
        .stButton > button,
        div[data-testid="stSidebarNav"] a {
            transition: none !important;
            transform: none !important;
        }
    }
</style>
"""


def safe_html(value: object) -> str:
    """Escape any untrusted or database-sourced string before HTML interpolation."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def apply_theme_styles() -> None:
    """Inject the centralized Aurora Glass enterprise stylesheet once per render."""
    st.markdown(BRAND_CSS, unsafe_allow_html=True)

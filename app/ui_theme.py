"""Custom CSS styling for the DataLens AI Streamlit workspace."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    """Apply clean, modern styling and spacing across the Streamlit workspace."""
    st.markdown(
        """
        <style>
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 500;
            transition: all 0.15s ease;
        }
        div[data-testid="stMetric"] {
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.75rem 1rem;
        }
        div[data-testid="stChatMessage"] {
            background: rgba(17, 24, 39, 0.52);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .dl-hero {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(34, 211, 238, 0.08));
            border: 1px solid rgba(99, 102, 241, 0.28);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin: 0.75rem 0 1.25rem 0;
        }
        .dl-hero h3 {
            margin: 0 0 0.35rem 0;
            font-size: 1.25rem;
            color: #F8FAFC;
        }
        .dl-hero p {
            margin: 0;
            color: #CBD5E1;
            font-size: 0.95rem;
        }
        .dl-table-card {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            margin-bottom: 0.5rem;
        }
        .dl-table-name {
            font-weight: 600;
            font-size: 0.9rem;
            color: #F8FAFC;
            margin-bottom: 0.2rem;
            word-break: break-word;
        }
        .dl-table-meta {
            font-size: 0.78rem;
            color: #94A3B8;
        }
        .dl-pill {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .dl-pill-ok {
            background: rgba(16, 185, 129, 0.15);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .dl-pill-warn {
            background: rgba(245, 158, 11, 0.15);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .dl-pill-accent {
            background: rgba(99, 102, 241, 0.16);
            color: #A5B4FC;
            border: 1px solid rgba(99, 102, 241, 0.35);
        }
        .dl-insight-box {
            background: rgba(99, 102, 241, 0.08);
            border-left: 3px solid #6366F1;
            border-radius: 0 10px 10px 0;
            padding: 0.65rem 0.9rem;
            margin: 0.6rem 0 0.85rem 0;
        }
        .dl-prompt-tag {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #818CF8;
            margin-bottom: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


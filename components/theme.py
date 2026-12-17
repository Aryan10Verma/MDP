from __future__ import annotations

import html

import streamlit as st

from backend.solvers.registry import ROOT

STYLES = ROOT / "styles"


def inject_css():
    css = (STYLES / "theme.css").read_text(encoding="utf-8")
    if st.session_state.get("theme", "Dark") == "Light":
        css += "\n" + (STYLES / "light.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(kicker: str, title: str, subtitle: str = ""):
    st.markdown(f"<div class='pl-kicker'>{html.escape(kicker)}</div>"
                f"<div class='pl-page-title'>{html.escape(title)}</div>"
                + (f"<div class='pl-page-sub'>{html.escape(subtitle)}</div>" if subtitle else ""),
                unsafe_allow_html=True)


STATUS_TEXT = {
    "ready": "Ready", "validating": "Validating", "queued": "Queued", "running": "Running",
    "processing": "Processing results", "completed": "Completed", "failed": "Failed", "cancelled": "Cancelled",
}


def chip(status: str, text: str | None = None) -> str:
    return f"<span class='pl-chip {status}'>{html.escape(text or STATUS_TEXT.get(status, status))}</span>"


def backend_chip(is_stub: bool) -> str:
    return chip("stub", "STUB solver") if is_stub else chip("dealii", "deal.II")


def stub_banner(what: str = "This run"):
    st.markdown(
        f"<div class='pl-stub-banner'><b>Development stub.</b> {what} used the Python stub solver, not the "
        f"deal.II C++ backend. The numbers are genuinely computed, but by a simplified development solver; "
        f"do not report them as deal.II results.</div>", unsafe_allow_html=True)

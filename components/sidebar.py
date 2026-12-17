from __future__ import annotations

import uuid

import streamlit as st

from backend.orchestration import runs
from components.illustrations import logo
from components.theme import chip

VERSION = "0.1.0-dev"

NAV = [
    ("views/home.py", "Overview", ":material/space_dashboard:"),
    ("views/simulation.py", "New Simulation", ":material/add_circle:"),
    ("views/laplace.py", "Laplace / Poisson", ":material/grid_on:"),
    ("views/heat.py", "Heat Transfer", ":material/device_thermostat:"),
    ("views/navier_stokes.py", "Fluid Dynamics", ":material/air:"),
    ("views/results.py", "Results Viewer", ":material/insights:"),
    ("views/history.py", "Simulation History", ":material/history:"),
    ("views/documentation.py", "Documentation", ":material/menu_book:"),
    ("views/about.py", "About Project", ":material/info:"),
]


def session_id() -> str:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:8]
    return st.session_state["session_id"]


def render_sidebar():
    sid = session_id()
    with st.sidebar:
        st.markdown(f"<div class='pl-brand'>{logo(40)}<div><div class='pl-brand-name'>PDE LAB</div>"
                    f"<div class='pl-brand-sub'>Interactive PDE Solver</div>"
                    f"<div class='pl-brand-ver'>v{VERSION}</div></div></div>", unsafe_allow_html=True)
        st.markdown("<div class='pl-side-label'>Navigation</div>", unsafe_allow_html=True)
        for path, label, icon in NAV:
            st.page_link(path, label=label, icon=icon)

        st.markdown("<div class='pl-side-label'>Current simulation</div>", unsafe_allow_html=True)
        rid = st.session_state.get("current_run")
        rec = runs.refresh(rid) if rid else None
        if rec:
            st.markdown(f"<div class='pl-side-box'><b>{rec['name']}</b><br>{chip(rec['status'])}"
                        f"<br><span class='pl-mono' style='font-size:.7rem'>{rec['id']}</span></div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='pl-side-box'>{chip('ready', 'No run yet')}</div>", unsafe_allow_html=True)

        st.markdown("<div class='pl-side-label'>Session</div>", unsafe_allow_html=True)
        n = len(runs.list_runs(sid))
        st.markdown(f"<div class='pl-side-box'>ID <b class='pl-mono'>{sid}</b> · {n} run{'s' if n != 1 else ''}"
                    f"<br><span style='font-size:.72rem'>Single-node · one active simulation per session</span></div>",
                    unsafe_allow_html=True)

        st.markdown("<div class='pl-side-label'>Appearance</div>", unsafe_allow_html=True)
        st.session_state.setdefault("theme", "Dark")
        st.radio("Theme", ["Dark", "Light"], key="theme", horizontal=True, label_visibility="collapsed",
                 help="Light theme is a beta; plot viewports stay dark for colour-map contrast.")
        with st.popover("Help", icon=":material/help:", width="stretch"):
            st.markdown(
                "**Workflow** — pick an equation, load a preset or edit the fields, check the live preview "
                "and validation panel, then press **RUN SIMULATION**.\n\n"
                "**Expressions** — use `x`, `y` (metres) and, where allowed, `t` (seconds). Functions: "
                "sin, cos, tan, exp, log, sqrt, abs, sinh, cosh, tanh, asin, acos, atan. `pi` or `π`.\n\n"
                "**Units** — values are converted to SI before the solver sees them. °C ↔ K uses the "
                "273.15 offset.\n\n"
                "**Solvers** — when a deal.II executable is not built, runs use the labelled Python *stub* "
                "solver. Stub results are marked everywhere.")

"""PDE LAB — Interactive Finite Element Simulation Platform.  Run: streamlit run app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from components.sidebar import NAV, render_sidebar  # noqa: E402
from components.theme import inject_css  # noqa: E402

st.set_page_config(page_title="PDE LAB", page_icon=str(ROOT / "assets" / "logo.svg"), layout="wide",
                   initial_sidebar_state="expanded",
                   menu_items={"About": "PDE LAB — Configure. Simulate. Visualize. Understand."})

pages = [st.Page(path, title=label, icon=icon, default=(i == 0)) for i, (path, label, icon) in enumerate(NAV)]
nav = st.navigation(pages, position="hidden")
if st.session_state.pop("_goto_results", False):
    st.switch_page("views/results.py")
inject_css()
render_sidebar()
nav.run()

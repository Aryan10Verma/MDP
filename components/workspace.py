"""Unified three-panel simulation workspace used by every PDE page.

LEFT: configuration sections · CENTER: mathematical / domain / .prm previews · RIGHT: run panel.
"""
from __future__ import annotations

from typing import Callable

import streamlit as st

from backend.solvers.registry import backends
from backend.validation.validate import VALIDATORS
from components.parameter_forms import FormContext, apply_preset, load_presets
from components.run_panel import prm_preview, run_panel
from components.theme import page_header


def _load_preset_cb(ctx: FormContext, presets: dict, choice_key: str):
    name = st.session_state[choice_key]
    apply_preset(ctx, presets[name])
    st.session_state[ctx.k("_initialized")] = True
    st.session_state[ctx.k("_preset")] = name


def workspace(family: str, prefix: str, kicker: str, title: str, subtitle: str,
              form: Callable[[FormContext, object], dict],
              math_preview: Callable[[dict, object], None],
              domain_preview: Callable[[dict], None]):
    page_header(kicker, title, subtitle)
    ctx = FormContext(prefix)
    restore_state(prefix)
    presets = load_presets(family)
    names = list(presets)

    reopen = st.session_state.pop("reopen", None)
    if reopen and reopen[0] == family:
        apply_preset(ctx, reopen[1])
        st.session_state[ctx.k("_initialized")] = True
        st.toast("Configuration loaded from a previous run.", icon="↩️")
    if not st.session_state.get(ctx.k("_initialized")):
        apply_preset(ctx, presets[names[0]])
        st.session_state[ctx.k("_initialized")] = True
        st.session_state[ctx.k("_preset")] = names[0]

    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 1.4, 5.2], vertical_alignment="bottom")
        choice_key = f"{prefix}._preset_choice"
        st.session_state.setdefault(choice_key, st.session_state.get(ctx.k("_preset"), names[0]))
        with c1:
            st.selectbox("Example presets", names, key=choice_key,
                         help="Reproducible example configurations. Loading one replaces the current form.")
        with c2:
            st.button("Load preset", on_click=_load_preset_cb, args=(ctx, presets, choice_key),
                      icon=":material/download:", width="stretch")
        with c3:
            st.caption(presets[st.session_state[choice_key]].get("description", ""))

    bk = {b.kind: b for b in backends(family)}
    default_kind = "dealii" if bk["dealii"].available else "stub"
    ctx.default("backend", default_kind)

    left, center, right = st.columns([5, 4.4, 2.9], gap="medium")
    with left:
        with st.container(border=True):
            labels = {"dealii": f"deal.II C++ {'✓' if bk['dealii'].available else '— not built'}",
                      "stub": "Python stub (development)"}
            kind = st.radio("Solver backend", ["dealii", "stub"], key=ctx.k("backend"), horizontal=True,
                            format_func=labels.get,
                            help="The deal.II executables are the real backend. The stub is a simplified Python "
                                 "solver for developing the interface; its results are labelled everywhere.")
            ctx.slot("backend")
            backend = bk[kind]
            if not backend.available:
                st.caption(backend.reason)
        raw = form(ctx, backend)
        raw["backend"] = kind

    cfg, issues = VALIDATORS[family](raw, backend)
    unplaced = ctx.show(issues)

    with center:
        t1, t2, t3 = st.tabs(["Mathematical problem", "Domain & mesh", ".prm file"])
        with t1:
            math_preview(raw, cfg)
        with t2:
            domain_preview(raw)
        with t3:
            prm_preview(cfg)
    with right:
        run_panel(family, cfg, issues, unplaced, backend)
    save_state(prefix)


# Streamlit drops widget values when their page is not rendered. Keep a shadow
# copy under a non-widget key so a configuration survives navigation.
_TRANSIENT = (".ins.", ".ex.", ".reset")


def save_state(prefix: str):
    st.session_state[f"_store.{prefix}"] = {
        k: v for k, v in st.session_state.items()
        if isinstance(k, str) and k.startswith(prefix + ".") and not any(t in k for t in _TRANSIENT)
    }


def restore_state(prefix: str):
    for k, v in st.session_state.get(f"_store.{prefix}", {}).items():
        if k not in st.session_state:
            st.session_state[k] = v

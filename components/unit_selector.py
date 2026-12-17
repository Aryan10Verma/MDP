"""Value + unit input. Units are converted to SI before anything reaches a solver."""
from __future__ import annotations

import streamlit as st

from backend.validation import units as U
from components.parameter_forms import FormContext, field_label


def unit_input(ctx: FormContext, key: str, name: str, symbol: str, quantity: str, *,
               default_value: float, default_unit: str | None = None, description: str = "",
               help: str | None = None, show_si: bool = True, slot: bool = True, min_value=None) -> dict:
    q = U.QUANTITIES[quantity]
    ctx.default(f"{key}.value", float(default_value))
    ctx.default(f"{key}.unit", default_unit or q.si_symbol)
    if st.session_state[ctx.k(f"{key}.unit")] not in q.symbols:
        st.session_state[ctx.k(f"{key}.unit")] = q.symbols[0]
    field_label(name, symbol, q.dimension_label, description)
    c1, c2 = st.columns([3, 2])
    with c1:
        kw = {"min_value": float(min_value)} if min_value is not None else {}
        v = st.number_input(name, key=ctx.k(f"{key}.value"), format="%g", label_visibility="collapsed",
                            help=help, **kw)
    with c2:
        u = st.selectbox(f"{name} unit", q.symbols, key=ctx.k(f"{key}.unit"), label_visibility="collapsed",
                         disabled=len(q.symbols) == 1)
    if show_si and v is not None:
        try:
            si = U.to_si(v, quantity, u)
            if u != q.si_symbol:
                st.markdown(f"<div class='pl-si'>= {si:.6g} {q.si_symbol} (SI)</div>", unsafe_allow_html=True)
        except U.UnitError:
            pass
    if slot:
        ctx.slot(key)
    return {"value": v, "unit": u}

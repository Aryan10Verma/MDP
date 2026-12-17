"""Expression editor with live KaTeX preview, symbol palette, examples and reset."""
from __future__ import annotations

import streamlit as st

from backend.validation import expressions as ex
from backend.validation import units as U
from components.parameter_forms import FormContext, field_label

PALETTE = [("π", "π"), ("x", "x"), ("y", "y"), ("t", "t"), ("^", "^"), ("( )", "()"),
           ("sin", "sin()"), ("cos", "cos()"), ("exp", "exp()"), ("sqrt", "sqrt()"), ("log", "log()"),
           ("tanh", "tanh()"), ("abs", "abs()")]


def _append(state_key: str, text: str):
    cur = st.session_state.get(state_key, "") or ""
    st.session_state[state_key] = (cur + (" " if cur and text not in ("^", "()") else "") + text).strip()


def _set(state_key: str, text: str):
    st.session_state[state_key] = text


def expression_input(ctx: FormContext, key: str, name: str, lhs_latex: str, *, quantity: str,
                     variables: tuple[str, ...] = ("x", "y"), default_text: str = "0",
                     default_unit: str | None = None, examples: list[str] | None = None,
                     description: str = "", unit_choices: list[str] | None = None,
                     show_label: bool = True, slot: bool = True) -> dict:
    q = U.QUANTITIES[quantity]
    units = unit_choices or q.symbols
    vkey, ukey = f"{key}.value", f"{key}.unit"
    ctx.default(vkey, default_text)
    ctx.default(ukey, default_unit or units[0])
    if st.session_state[ctx.k(ukey)] not in units:
        st.session_state[ctx.k(ukey)] = units[0]
    if show_label:
        field_label(name, "", q.dimension_label, description)
    c1, c2, c3 = st.columns([5, 2.2, 0.9])
    with c1:
        text = st.text_input(name, key=ctx.k(vkey), label_visibility="collapsed",
                             placeholder="e.g. sin(pi*x)*sin(pi*y)",
                             help=f"Variables: {', '.join(variables)} (in metres{', t in seconds' if 't' in variables else ''}). "
                                  f"Functions: {ex.FUNCTION_HELP}. Constant: pi or π. Powers: ^ or **. "
                                  f"Implicit products like 2x or πx are allowed.")
    with c2:
        unit = st.selectbox(f"{name} unit", units, key=ctx.k(ukey), label_visibility="collapsed",
                            disabled=len(units) == 1)
    with c3:
        with st.popover("ƒ", help="Symbols, examples and reset"):
            st.markdown("**Insert**")
            cols = st.columns(5)
            items = [p for p in PALETTE if p[0] not in ("x", "y", "t") or p[0] in variables]
            for i, (lbl, ins) in enumerate(items):
                cols[i % 5].button(lbl, key=f"{ctx.k(key)}.ins.{lbl}", on_click=_append,
                                   args=(ctx.k(vkey), ins), width="stretch")
            st.markdown(f"**Allowed variables:** `{'`, `'.join(variables)}`  \n"
                        f"**Functions:** {ex.FUNCTION_HELP}")
            if examples:
                st.markdown("**Examples**")
                for e in examples:
                    st.button(e, key=f"{ctx.k(key)}.ex.{e}", on_click=_set, args=(ctx.k(vkey), e),
                              width="stretch")
            st.button("↺ Reset to default", key=f"{ctx.k(key)}.reset", on_click=_set,
                      args=(ctx.k(vkey), default_text), width="stretch")
    try:
        p = ex.parse(text, variables)
        unit_tex = unit.replace("·", r"\cdot ").replace("μ", r"\mu ").replace("°", r"^\circ ")
        unit_tex = "" if unit == "1" else rf"\;\;[\mathrm{{{unit_tex}}}]"
        st.latex(rf"{lhs_latex} = {p.latex}{unit_tex}")
    except ex.ExpressionError:
        pass
    if slot:
        ctx.slot(key)
    return {"value": text, "unit": unit}

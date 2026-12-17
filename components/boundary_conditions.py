"""Per-boundary editors."""
from __future__ import annotations

import streamlit as st

from backend.validation import expressions as ex
from components.equation_editor import expression_input
from components.parameter_forms import FormContext, select

SIDE_NAMES = {"left": "Left · Γ₀", "right": "Right · Γ₁", "bottom": "Bottom · Γ₂", "top": "Top · Γ₃"}
SIDES = ("left", "right", "bottom", "top")


def tex(text, variables=("x", "y")) -> str:
    try:
        return ex.parse(str(text), variables).latex
    except ex.ExpressionError:
        return r"\textcolor{#F2726B}{\text{invalid}}"


def unit_tex(unit: str) -> str:
    if not unit or unit == "1":
        return ""
    u = unit.replace("·", r"\cdot ").replace("μ", r"\mu ").replace("°", r"^{\circ}").replace("³", "^3").replace("²", "^2")
    return rf"\,\mathrm{{{u}}}"


def scalar_bc(ctx: FormContext, side: str, types: list[str], quantity_for: dict[str, str], *,
              variables=("x", "y"), default_type: str | None = None, lhs: dict[str, str],
              examples: list[str] | None = None) -> dict:
    """Generic scalar boundary editor (Laplace / heat Dirichlet & Neumann)."""
    key = f"bc.{side}"
    st.markdown(f"<span class='pl-side-tag'>{SIDE_NAMES[side]}</span>", unsafe_allow_html=True)
    t = select(ctx, f"{key}.type", f"{side} type", types, default=default_type or types[0], slot=False,
               label_visibility="collapsed")
    out = {"type": t}
    q = quantity_for.get(t)
    if q:
        val = expression_input(ctx, key, f"{side.capitalize()} value", lhs[t], quantity=q, variables=variables,
                               default_text="0", examples=examples, show_label=False, slot=False)
        out.update(val)
    ctx.slot(key)
    return out

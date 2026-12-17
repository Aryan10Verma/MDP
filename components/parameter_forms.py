"""Form plumbing shared by the three PDE pages.

FormContext gives every field a placeholder directly beneath it. The page renders
all widgets, builds the raw configuration, validates it, then calls
ctx.show(issues) so each message appears next to the field it concerns in the
same rerun.
"""
from __future__ import annotations

import json

import streamlit as st

from backend.solvers.registry import ROOT

PRESET_DIR = ROOT / "configurations" / "default"


class FormContext:
    def __init__(self, prefix: str):
        self.prefix = prefix
        self.slots: dict[str, list] = {}

    def k(self, key: str) -> str:
        return f"{self.prefix}.{key}"

    def slot(self, key: str):
        ph = st.empty()
        self.slots.setdefault(key, []).append(ph)
        return ph

    def show(self, issues) -> list:
        """Write issues into their slots; return the issues that had no slot."""
        unplaced = []
        grouped: dict[str, list] = {}
        for i in issues:
            if i.key in self.slots:
                grouped.setdefault(i.key, []).append(i)
            else:
                unplaced.append(i)
        for key, items in grouped.items():
            ph = self.slots[key][0]
            with ph.container():
                for i in items:
                    (st.error if i.level == "error" else st.warning)(i.message, icon="⛔" if i.level == "error" else "⚠️")
        return unplaced

    # --- state helpers
    def default(self, key: str, value):
        full = self.k(key)
        if full not in st.session_state:
            st.session_state[full] = value

    def get(self, key: str, fallback=None):
        return st.session_state.get(self.k(key), fallback)


def load_presets(family: str) -> dict:
    return json.loads((PRESET_DIR / f"{family}.json").read_text(encoding="utf-8"))


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def apply_preset(ctx: FormContext, raw: dict):
    """Write a raw configuration into widget state (used by presets and 'reopen run')."""
    for key in [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith(ctx.prefix + ".")]:
        del st.session_state[key]
    st.session_state[f"_store.{ctx.prefix}"] = {}
    for k, v in flatten(raw).items():
        if k == "description":
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            v = float(v) if k.split(".")[-1] not in ("nx", "ny", "refine", "degree", "max_iter",
                                                      "snapshot_every", "max_refinement") else int(v)
        st.session_state[ctx.k(k)] = v


def section_header(title: str, subtitle: str = ""):
    st.markdown(f"<div class='pl-section-title'>{title}</div>"
                + (f"<div class='pl-section-sub'>{subtitle}</div>" if subtitle else ""), unsafe_allow_html=True)


def field_label(name: str, symbol: str = "", dimension: str = "", help_text: str = ""):
    sym = f" <span class='pl-sym'>{symbol}</span>" if symbol else ""
    dim = f"<span class='pl-dim'>{dimension}</span>" if dimension else ""
    st.markdown(f"<div class='pl-field-label'>{name}{sym}{dim}</div>"
                + (f"<div class='pl-field-help'>{help_text}</div>" if help_text else ""), unsafe_allow_html=True)


def number(ctx: FormContext, key: str, label: str, *, default, step=None, fmt=None, min_value=None,
           max_value=None, help=None, integer=False):
    ctx.default(key, int(default) if integer else float(default))
    kwargs = dict(key=ctx.k(key), help=help, step=step, format=fmt)
    if min_value is not None:
        kwargs["min_value"] = int(min_value) if integer else float(min_value)
    if max_value is not None:
        kwargs["max_value"] = int(max_value) if integer else float(max_value)
    v = st.number_input(label, **{k: v for k, v in kwargs.items() if v is not None})
    ctx.slot(key)
    return v


def select(ctx: FormContext, key: str, label: str, options: list, *, default=None, help=None, slot=True, **kw):
    ctx.default(key, default if default is not None else options[0])
    if st.session_state[ctx.k(key)] not in options:
        st.session_state[ctx.k(key)] = options[0]
    v = st.selectbox(label, options, key=ctx.k(key), help=help, **kw)
    if slot:
        ctx.slot(key)
    return v


def linear_solver_section(ctx: FormContext, caps: dict, defaults: dict):
    """Linear solver choices limited to what the selected backend implements."""
    c1, c2 = st.columns(2)
    with c1:
        solver = select(ctx, "solver.solver", "Linear solver", caps.get("linear_solvers", ["Direct"]),
                        default=defaults.get("solver"),
                        help="CG: symmetric positive definite systems (Laplace, heat). GMRES: general. "
                             "Direct: sparse LU factorisation, robust for moderate sizes.")
    with c2:
        prec = select(ctx, "solver.preconditioner", "Preconditioner", caps.get("preconditioners", ["None"]),
                      default=defaults.get("preconditioner"),
                      help="Only preconditioners implemented by the selected backend are listed.")
    iterative = solver != "Direct"
    c3, c4, c5 = st.columns(3)
    with c3:
        it = number(ctx, "solver.max_iter", "Max iterations", default=defaults.get("max_iter", 2000),
                    integer=True, min_value=1, step=100)
    with c4:
        rtol = number(ctx, "solver.rtol", "Relative tol.", default=defaults.get("rtol", 1e-10), fmt="%.1e",
                      step=None, help="Stop when ‖b − Ax‖ ≤ rtol·‖b‖ (iterative solvers).")
    with c5:
        atol = number(ctx, "solver.atol", "Absolute tol.", default=defaults.get("atol", 1e-12), fmt="%.1e",
                      help="Stop when ‖b − Ax‖ ≤ atol (iterative solvers).")
    if not iterative:
        st.caption("Tolerances and iteration limits apply to iterative solvers only.")
    return {"solver": solver, "preconditioner": prec, "max_iter": it, "rtol": rtol, "atol": atol}

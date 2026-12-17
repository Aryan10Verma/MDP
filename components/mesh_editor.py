"""Domain geometry and mesh sections shared by all PDE pages."""
from __future__ import annotations

import streamlit as st

from backend.validation import units as U
from components.parameter_forms import FormContext, number, select


def domain_section(ctx: FormContext, defaults: dict, origin: bool = True) -> dict:
    unit = select(ctx, "domain.unit", "Length unit", U.QUANTITIES["length"].symbols,
                  default=defaults.get("unit", "m"),
                  help="Unit for the dimensions below. Expressions always use x, y in metres.")
    c1, c2 = st.columns(2)
    with c1:
        lx = number(ctx, "domain.lx", "Width Lx", default=defaults.get("lx", 1.0), fmt="%g", step=0.1)
    with c2:
        ly = number(ctx, "domain.ly", "Height Ly", default=defaults.get("ly", 1.0), fmt="%g", step=0.1)
    if origin:
        c3, c4 = st.columns(2)
        with c3:
            x0 = number(ctx, "domain.x0", "Origin x₀", default=defaults.get("x0", 0.0), fmt="%g", step=0.1)
        with c4:
            y0 = number(ctx, "domain.y0", "Origin y₀", default=defaults.get("y0", 0.0), fmt="%g", step=0.1)
    else:
        x0 = y0 = 0.0
    st.caption("Rectangular 2D domains only — arbitrary CAD geometry is out of scope.")
    return {"x0": x0, "y0": y0, "lx": lx, "ly": ly, "unit": unit}


def mesh_section(ctx: FormContext, caps: dict, defaults: dict, family: str, is_stub: bool = False) -> dict:
    c1, c2, c3 = st.columns(3)
    with c1:
        nx = number(ctx, "mesh.nx", "Subdivisions X", default=defaults.get("nx", 8), integer=True,
                    min_value=1, max_value=512, help="Initial number of cells along x before refinement.")
    with c2:
        ny = number(ctx, "mesh.ny", "Subdivisions Y", default=defaults.get("ny", 8), integer=True,
                    min_value=1, max_value=512)
    with c3:
        r = number(ctx, "mesh.refine", "Global refinement", default=defaults.get("refine", 3), integer=True,
                   min_value=0, max_value=10, help="Each level splits every cell into 4 (cells per side ×2).")
    out = {"nx": nx, "ny": ny, "refine": r}
    if family != "navier_stokes":
        degrees = caps.get("fe_degrees", [1])
        c4, c5 = st.columns(2)
        with c4:
            out["degree"] = select(ctx, "mesh.degree", "Element degree (FE_Q)", degrees,
                                   default=defaults.get("degree", degrees[0]),
                                   help="Polynomial degree of the continuous Lagrange elements.")
        with c5:
            if caps.get("adaptive_refinement"):
                ctx.default("mesh.adaptive", bool(defaults.get("adaptive", False)))
                out["adaptive"] = st.toggle("Adaptive refinement", key=ctx.k("mesh.adaptive"),
                                            help="Kelly error estimator, refine 30% / coarsen 3% per cycle.")
            else:
                out["adaptive"] = False
                st.markdown("<div class='pl-field-help' style='margin-top:1.9rem'>Adaptive refinement: "
                            "not implemented by this backend</div>", unsafe_allow_html=True)
        ctx.slot("mesh.adaptive")
        if out.get("adaptive"):
            out["max_refinement"] = number(ctx, "mesh.max_refinement", "Max refinement level",
                                           default=defaults.get("max_refinement", r + 3), integer=True,
                                           min_value=r, max_value=12)
        else:
            out["max_refinement"] = 0
    try:
        cx, cy = int(nx) * 2 ** int(r), int(ny) * 2 ** int(r)
        if family == "navier_stokes":
            if not is_stub:
                dofs = 2 * (2 * cx + 1) * (2 * cy + 1) + (cx + 1) * (cy + 1)
                note = "Taylor–Hood Q₂/Q₁ velocity + pressure dofs"
            else:
                dofs = 2 * (cx + 1) * (cy + 1)
                note = "stub ψ–ω grid unknowns"
        else:
            p = int(out.get("degree", 1))
            dofs = (p * cx + 1) * (p * cy + 1)
            note = f"Q{p} scalar dofs"
        st.markdown(f"<div class='pl-estimate'><span>{cx:,} × {cy:,} = <b>{cx * cy:,}</b> cells</span>"
                    f"<span>≈ <b>{dofs:,}</b> {note}</span></div>", unsafe_allow_html=True)
    except (TypeError, ValueError):
        pass
    return out

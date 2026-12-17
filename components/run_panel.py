"""Right-hand run panel: validation status, review, RUN button and live run status."""
from __future__ import annotations

import html
import time
from datetime import datetime

import streamlit as st

from backend.orchestration import runs
from backend.parameter_generator.prm import generate
from backend.solvers.registry import SolverBackend
from components.sidebar import session_id
from components.theme import backend_chip, chip

KEY_LABELS = {
    "name": "Simulation name", "model": "Physical model", "backend": "Solver backend", "coefficient": "Coefficient k",
    "source": "Source term", "initial": "Initial condition", "rho": "Density", "cp": "Specific heat",
    "k": "Conductivity", "mu": "Viscosity", "preset": "Preset", "cylinder": "Cylinder", "pressure": "Pressure",
}


def _label(key: str) -> str:
    if key in KEY_LABELS:
        return KEY_LABELS[key]
    head, _, tail = key.partition(".")
    if head == "bc":
        return f"{tail.capitalize()} boundary"
    return {"domain": "Domain", "mesh": "Mesh", "solver": "Linear solver", "time": "Time stepping",
            "nonlinear": "Nonlinear solver"}.get(head, head) + (f" · {tail}" if tail else "")


def validation_box(issues, unplaced):
    errs, warns = issues.errors, issues.warnings
    if errs:
        st.markdown(f"{chip('failed', f'{len(errs)} error' + ('s' if len(errs) != 1 else ''))} "
                    + (chip('validating', f'{len(warns)} warning' + ('s' if len(warns) != 1 else '')) if warns else ""),
                    unsafe_allow_html=True)
        items = "".join(f"<li><b>{html.escape(_label(i.key))}</b> — {html.escape(i.message)}</li>" for i in errs[:8])
        st.markdown(f"<ul style='font-size:.82rem;color:#F2B8B4;padding-left:1.1rem;margin:.5rem 0'>{items}</ul>",
                    unsafe_allow_html=True)
        if len(errs) > 8:
            st.caption(f"…and {len(errs) - 8} more. Each message is also shown next to its field.")
    else:
        st.markdown(chip("completed", "Configuration valid") + (" " + chip("validating", f"{len(warns)} warning"
                    + ("s" if len(warns) != 1 else "")) if warns else ""), unsafe_allow_html=True)
    for i in unplaced:
        (st.error if i.level == "error" else st.warning)(i.message)


def _elapsed(rec: dict) -> str:
    start = rec.get("started") or rec.get("created")
    try:
        t0 = datetime.fromisoformat(start).timestamp()
    except (TypeError, ValueError):
        return ""
    end = rec.get("finished")
    t1 = datetime.fromisoformat(end).timestamp() if end else time.time()
    return f"{t1 - t0:,.1f} s"


def _status_body(run_id: str, family: str):
    rec = runs.refresh(run_id)
    if not rec:
        st.info("Run record not found.")
        return None
    status = rec["status"]
    st.markdown(f"{chip(status)} {backend_chip(rec.get('is_stub', False))}<br>"
                f"<span class='pl-mono' style='font-size:.72rem;color:#A6B6C8'>{rec['id']}</span>",
                unsafe_allow_html=True)
    if status in runs.ACTIVE:
        prog = runs.latest_progress(run_id)
        if prog is not None and status == "running":
            st.progress(prog, text=f"Solver progress {prog * 100:.0f}% · {_elapsed(rec)}")
        else:
            st.caption(f"⏳ {'Processing results' if status == 'processing' else 'Running'} · {_elapsed(rec)} "
                       f"(solver reports no progress)" if prog is None else f"⏳ {_elapsed(rec)}")
        msgs = runs.log_messages(run_id, 8)
        if msgs:
            st.code(msgs, language="text")
        if st.button("Cancel run", key=f"cancel.{run_id}", icon=":material/stop_circle:", width="stretch"):
            runs.cancel(run_id)
            st.rerun()
    elif status == "completed":
        st.success(f"Completed in {rec.get('runtime_s', 0):.2f} s.")
        if st.button("Open results", key=f"open.{run_id}", type="primary", icon=":material/insights:",
                     width="stretch"):
            st.session_state["results_run"] = run_id
            st.switch_page("views/results.py")
    elif status in ("failed", "cancelled"):
        st.error(rec.get("error") or "The run failed.")
        with st.expander("Technical details"):
            st.markdown(f"Exit code: `{rec.get('exit_code', '—')}`")
            err = runs.read_text(run_id, "solver.err.log", tail=40)
            log = runs.log_messages(run_id, 30)
            if err.strip():
                st.markdown("**stderr**")
                st.code(err, language="text")
            if log.strip():
                st.markdown("**solver log**")
                st.code(log, language="text")
            if not err.strip() and not log.strip():
                st.caption("The solver produced no output.")
    return status


def run_status(run_id: str, family: str):
    rec = runs.refresh(run_id)
    if rec and rec["status"] in runs.ACTIVE:
        @st.fragment(run_every=1.0)
        def live():
            status = _status_body(run_id, family)
            if status not in runs.ACTIVE:
                if status == "completed" and st.session_state.get("auto_open") == run_id:
                    # st.switch_page must run in a full-app rerun, not inside a fragment
                    st.session_state["auto_open"] = None
                    st.session_state["results_run"] = run_id
                    st.session_state["_goto_results"] = True
                st.rerun(scope="app")
        live()
    else:
        _status_body(run_id, family)


def run_panel(family: str, cfg, issues, unplaced, backend: SolverBackend):
    with st.container(border=True):
        st.markdown("<div class='pl-section-title'>Run summary</div>", unsafe_allow_html=True)
        st.markdown(backend_chip(backend.is_stub), unsafe_allow_html=True)
        st.caption(backend.capabilities.get("method", ""))
        if cfg is not None:
            est = cfg.estimates
            c1, c2 = st.columns(2)
            c1.metric("Cells", f"{est.get('cells', 0):,}")
            c2.metric("DoFs", f"{est.get('dofs', 0):,}", help="Degrees of freedom (unknowns)")
            if "steps" in est:
                c3, c4 = st.columns(2)
                c3.metric("Time steps", f"{est['steps']:,}")
                c4.metric("Snapshots", f"{est['snapshots']:,}")
            if "reynolds" in est:
                st.metric("Reynolds number", f"{est['reynolds']:,.4g}")

        st.markdown("<div class='pl-section-title' style='margin-top:.8rem'>Validation</div>", unsafe_allow_html=True)
        validation_box(issues, unplaced)

        sid = session_id()
        active = runs.active_run(sid)
        if active:
            st.caption(f"A simulation is already running in this session ({active['name']}). "
                       f"Wait for it to finish or cancel it.")
        clicked = st.button("RUN SIMULATION", type="primary", width="stretch", icon=":material/play_arrow:",
                            disabled=cfg is None or active is not None, key=f"run.{family}")
        if clicked and cfg is not None:
            run_id = runs.create_run(cfg, backend, sid)
            runs.launch(run_id)
            st.session_state["current_run"] = run_id
            st.session_state[f"{family}.last_run"] = run_id
            st.session_state["auto_open"] = run_id
            st.rerun()

    last = st.session_state.get(f"{family}.last_run")
    if last:
        with st.container(border=True):
            st.markdown("<div class='pl-section-title'>Simulation status</div>", unsafe_allow_html=True)
            run_status(last, family)


def prm_preview(cfg):
    if cfg is None:
        st.markdown("<div class='pl-empty'>Fix the validation errors to generate the solver parameter file.</div>",
                    unsafe_allow_html=True)
        return
    st.caption("This is the exact file the solver will receive (deal.II ParameterHandler format, SI units).")
    st.code(generate(cfg, "preview"), language="ini")

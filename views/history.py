import streamlit as st

from backend.orchestration import runs
from components.illustrations import EMPTY
from components.simulation_viewer import FAMILY_NAMES
from components.sidebar import session_id
from components.theme import backend_chip, chip, page_header

page_header("Records", "Simulation History", "Every run keeps its own workspace: parameters, logs and result files.")

c1, c2 = st.columns([2, 3])
has_mine = bool(runs.list_runs(session_id()))
scope = c1.radio("Show", ["This session", "All runs on this server"], horizontal=True, index=0 if has_mine else 1,
                 help="A browser refresh starts a new session; earlier runs stay listed under 'All runs'.")
fam_filter = c2.multiselect("Equation", list(FAMILY_NAMES), format_func=FAMILY_NAMES.get, placeholder="All equations")
items = runs.list_runs(session_id() if scope == "This session" else None)
if fam_filter:
    items = [r for r in items if r["family"] in fam_filter]

if not items:
    st.markdown(f"<div class='pl-empty'>{EMPTY}<div>No runs to show.</div></div>", unsafe_allow_html=True)
    st.stop()

hdr = st.columns([3, 1.6, 1.5, 1.6, 1.1, 1.2, 0.6])
for col, t in zip(hdr, ["Simulation", "PDE", "Status", "Date", "Runtime", "", ""]):
    col.markdown(f"<span style='color:#A6B6C8;font-size:.78rem;text-transform:uppercase;letter-spacing:.08em'>{t}</span>",
                 unsafe_allow_html=True)
for r in items:
    with st.container(border=True):
        c = st.columns([3, 1.6, 1.5, 1.6, 1.1, 1.2, 0.6], vertical_alignment="center")
        c[0].markdown(f"**{r['name']}**<br><span class='pl-mono' style='font-size:.72rem;color:#A6B6C8'>{r['id']}</span>",
                      unsafe_allow_html=True)
        c[1].markdown(FAMILY_NAMES.get(r["family"], r["family"]))
        c[2].markdown(chip(r["status"]) + "<br>" + backend_chip(r.get("is_stub", False)), unsafe_allow_html=True)
        c[3].markdown(r.get("created", "").replace("T", " ")[:19])
        c[4].markdown(f"{r['runtime_s']:.2f} s" if r.get("runtime_s") is not None else "—")
        if c[5].button("Open", key=f"h.open.{r['id']}", icon=":material/insights:", width="stretch"):
            st.session_state["results_run"] = r["id"]
            st.switch_page("views/results.py")
        with c[6].popover("⋯"):
            st.markdown("Delete this run and all its files?")
            st.caption("This cannot be undone.")
            disabled = r["status"] in runs.ACTIVE
            if st.button("Delete permanently", key=f"h.del.{r['id']}", type="primary", disabled=disabled):
                runs.delete_run(r["id"])
                if st.session_state.get("results_run") == r["id"]:
                    st.session_state["results_run"] = None
                st.rerun()
            if disabled:
                st.caption("Active runs cannot be deleted.")

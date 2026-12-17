import streamlit as st

from backend.orchestration import runs
from components.illustrations import EMPTY
from components.sidebar import session_id
from components.simulation_viewer import render
from components.theme import page_header

all_runs = runs.list_runs(None)
mine = [r for r in all_runs if r.get("session") == session_id()]
target = st.session_state.get("results_run") or st.session_state.get("current_run")

if not all_runs:
    page_header("Results", "Results Viewer", "Interactive inspection of finite element results.")
    st.markdown(f"<div class='pl-empty'>{EMPTY}<div style='font-size:1.05rem;color:#F5F7FA'>No simulations yet</div>"
                f"<div>Configure a problem and press <b>RUN SIMULATION</b>; results open here automatically.</div></div>",
                unsafe_allow_html=True)
    if st.button("Start a new simulation", type="primary", icon=":material/add_circle:"):
        st.switch_page("views/simulation.py")
    st.stop()

pool = mine or all_runs
ids = [r["id"] for r in pool]
if target and target not in ids:
    extra = runs.read_run(target)
    if extra:
        pool = [extra] + pool
        ids = [extra["id"]] + ids
index = ids.index(target) if target in ids else 0
labels = {r["id"]: f"{r['name']} · {r['status']} · {r['id']}" for r in pool}
with st.container(border=True):
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        chosen = st.selectbox("Run" + (" (this session)" if mine else " (all sessions on this server)"), ids,
                              index=index, format_func=labels.get)
    with c2:
        if st.button("Simulation history", icon=":material/history:", width="stretch"):
            st.switch_page("views/history.py")
st.session_state["results_run"] = chosen
render(chosen)

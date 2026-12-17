"""Detached run supervisor: python -m backend.process_manager.runner <run_dir>

Starts the solver executable with the run directory as working directory,
captures stdout/stderr to files, enforces a timeout, then checks the exit code,
diagnostics and expected output files before marking the run completed or failed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from backend.orchestration.runs import now, read_run, update_run

TIMEOUT_S = float(os.environ.get("PDELAB_RUN_TIMEOUT", "1800"))


def _fail(run_id: str, msg: str, **extra):
    update_run(run_id, status="failed", finished=now(), error=msg, **extra)


def explain_exit(code: int) -> str:
    if code < 0:
        sig = -code
        names = {9: "SIGKILL — often the system ran out of memory", 11: "SIGSEGV — the solver crashed",
                 6: "SIGABRT — the solver aborted (deal.II assertion?)", 15: "SIGTERM — terminated"}
        return f"Solver was stopped by signal {sig} ({names.get(sig, 'unknown signal')})."
    return f"Solver exited with code {code}."


def main(argv: list[str]) -> int:
    d = Path(argv[1]).resolve()
    run_id = d.name
    rec = read_run(run_id)
    if rec is None:
        return 2
    if rec.get("status") == "cancelled":
        return 0
    cmd = rec["command"]
    exe = Path(cmd[0])
    if exe.is_absolute() and not exe.exists():
        _fail(run_id, f"Solver executable not found: {exe}")
        return 1
    start = time.time()
    update_run(run_id, status="running", started=now())
    try:
        with open(d / "solver.log", "wb") as out, open(d / "solver.err.log", "wb") as err:
            proc = subprocess.Popen(cmd, cwd=str(d), stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")})
            update_run(run_id, solver_pid=proc.pid)
            try:
                code = proc.wait(timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                _fail(run_id, f"The solver exceeded the {TIMEOUT_S:.0f} s time limit and was stopped. "
                              f"Use a coarser mesh or fewer time steps.", runtime_s=time.time() - start)
                return 1
    except OSError as e:
        _fail(run_id, f"Could not start the solver: {e}")
        return 1

    runtime = time.time() - start
    if (read_run(run_id) or {}).get("status") == "cancelled":
        return 0
    update_run(run_id, status="processing", exit_code=code, runtime_s=runtime)

    diag = {}
    try:
        diag = json.loads((d / "diagnostics.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    except json.JSONDecodeError:
        _fail(run_id, "diagnostics.json is not valid JSON (corrupted solver output).", runtime_s=runtime)
        return 1

    if code != 0:
        reason = diag.get("error") or explain_exit(code)
        if diag.get("converged") is False:
            reason = "Simulation did not converge. " + reason
        _fail(run_id, reason, exit_code=code, runtime_s=runtime)
        return 1
    if diag.get("converged") is False:
        _fail(run_id, "Simulation did not converge. " + diag.get("error", ""), runtime_s=runtime)
        return 1
    missing = [f for f in rec.get("expected_outputs", []) if not (d / f).is_file()]
    if missing:
        _fail(run_id, f"Solver finished but expected output is missing: {', '.join(missing)}.", runtime_s=runtime)
        return 1
    # sanity check every listed VTU can be opened
    try:
        import pyvista as pv
        for rel in diag.get("outputs", []):
            if rel.endswith(".vtu"):
                m = pv.read(str(d / rel))
                if m.n_points == 0:
                    raise ValueError(f"{rel} contains no points")
    except Exception as e:  # noqa: BLE001
        _fail(run_id, f"Result files could not be read: {e}", runtime_s=runtime)
        return 1
    update_run(run_id, status="completed", finished=now(), runtime_s=runtime)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

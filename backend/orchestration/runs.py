"""Run coordinator: one isolated workspace per simulation.

runs/<run_id>/
    run.json            status record (queued → running → processing → completed | failed | cancelled)
    config.json         typed configuration (SI) + the raw form inputs
    parameters.prm      the solver contract
    solver.log          solver stdout
    solver.err.log      solver stderr
    diagnostics.json    written by the solver
    output/             VTU / PVD files written by the solver

The solver runs in a detached runner process (backend.process_manager.runner),
so the Streamlit script never blocks and runs survive page reloads.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from backend.parameter_generator.prm import generate
from backend.solvers.registry import ROOT, SolverBackend
from backend.validation.config import RunConfig

RUNS_DIR = Path(os.environ.get("PDELAB_RUNS_DIR", ROOT / "runs"))
ACTIVE = {"queued", "running", "processing"}
EXPECTED_OUTPUTS = {
    "laplace": ["output/solution.vtu", "diagnostics.json"],
    "heat": ["output/solution.pvd", "diagnostics.json"],
    "navier_stokes": ["output/solution.vtu", "diagnostics.json"],
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json_atomic(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run_dir(run_id: str) -> Path:
    if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
        raise ValueError("invalid run id")
    return RUNS_DIR / run_id


def read_run(run_id: str) -> dict | None:
    try:
        return json.loads((run_dir(run_id) / "run.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def update_run(run_id: str, **fields) -> dict:
    rec = read_run(run_id) or {}
    rec.update(fields)
    write_json_atomic(run_dir(run_id) / "run.json", rec)
    return rec


def create_run(cfg: RunConfig, backend: SolverBackend, session_id: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{cfg.family}-{uuid.uuid4().hex[:6]}"
    d = run_dir(run_id)
    (d / "output").mkdir(parents=True)
    write_json_atomic(d / "config.json", cfg.to_dict())
    (d / "parameters.prm").write_text(generate(cfg, run_id), encoding="utf-8")
    write_json_atomic(d / "run.json", {
        "id": run_id,
        "name": cfg.name,
        "family": cfg.family,
        "backend": backend.kind,
        "backend_label": backend.label,
        "is_stub": backend.is_stub,
        "session": session_id,
        "status": "queued",
        "created": now(),
        "command": backend.command + ["parameters.prm"],
        "expected_outputs": EXPECTED_OUTPUTS[cfg.family],
        "estimates": cfg.estimates,
    })
    return run_id


def launch(run_id: str) -> None:
    """Start the detached runner; returns immediately."""
    d = run_dir(run_id)
    env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    with open(d / "runner.log", "ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "backend.process_manager.runner", str(d)],
            cwd=str(ROOT), env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    update_run(run_id, runner_pid=proc.pid)


def cancel(run_id: str) -> bool:
    rec = read_run(run_id)
    if not rec or rec.get("status") not in ACTIVE:
        return False
    for key in ("solver_pid", "runner_pid"):
        pid = rec.get(key)
        if pid:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM) if key == "runner_pid" else os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    update_run(run_id, status="cancelled", finished=now(), error="Cancelled by the user.")
    return True


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # reap zombies of our own children
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True


def refresh(run_id: str) -> dict | None:
    """Read status; mark runs whose runner vanished (e.g. server restart) as failed."""
    rec = read_run(run_id)
    if rec and rec.get("status") in ACTIVE and rec.get("runner_pid") and not _pid_alive(rec["runner_pid"]):
        rec = read_run(run_id)  # the runner may have just finished
        if rec and rec.get("status") in ACTIVE:
            rec = update_run(run_id, status="failed", finished=now(),
                             error="The run was interrupted (runner process exited unexpectedly).")
    return rec


def list_runs(session_id: str | None = None) -> list[dict]:
    if not RUNS_DIR.exists():
        return []
    out = []
    for d in RUNS_DIR.iterdir():
        if d.is_dir():
            rec = refresh(d.name)
            if rec and (session_id is None or rec.get("session") == session_id):
                out.append(rec)
    return sorted(out, key=lambda r: r.get("created", ""), reverse=True)


def active_run(session_id: str) -> dict | None:
    for r in list_runs(session_id):
        if r.get("status") in ACTIVE:
            return r
    return None


def read_text(run_id: str, name: str, tail: int | None = None) -> str:
    p = run_dir(run_id) / name
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if tail:
        lines = text.splitlines()
        return "\n".join(lines[-tail:])
    return text


def latest_progress(run_id: str) -> float | None:
    """Progress reported by the solver via 'PROGRESS <fraction>' lines, if any."""
    text = read_text(run_id, "solver.log")
    for line in reversed(text.splitlines()):
        if line.startswith("PROGRESS "):
            try:
                return float(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def log_messages(run_id: str, n: int = 12) -> str:
    lines = [l for l in read_text(run_id, "solver.log").splitlines() if not l.startswith("PROGRESS ")]
    return "\n".join(lines[-n:])


def diagnostics(run_id: str) -> dict:
    try:
        return json.loads((run_dir(run_id) / "diagnostics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def config(run_id: str) -> dict:
    try:
        return json.loads((run_dir(run_id) / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def artifacts(run_id: str) -> list[Path]:
    d = run_dir(run_id)
    return sorted(p for p in d.rglob("*") if p.is_file() and not p.name.endswith(".tmp"))


def zip_run(run_id: str) -> bytes:
    d = run_dir(run_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in artifacts(run_id):
            if p.name == "runner.log":
                continue
            z.write(p, f"{run_id}/{p.relative_to(d)}")
    return buf.getvalue()


def delete_run(run_id: str) -> None:
    rec = read_run(run_id)
    if rec and rec.get("status") in ACTIVE:
        raise RuntimeError("Cannot delete a run that is still active.")
    shutil.rmtree(run_dir(run_id), ignore_errors=True)

import copy
import json
import time

from backend.orchestration import runs
from backend.solvers.registry import ROOT, SolverBackend, get_backend
from backend.validation.validate import VALIDATORS

PRESET = json.loads((ROOT / "configurations/default/laplace.json").read_text(encoding="utf-8"))


def _wait(run_id, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        rec = runs.refresh(run_id)
        if rec["status"] not in runs.ACTIVE:
            return rec
        time.sleep(0.2)
    raise TimeoutError


def _cfg():
    raw = copy.deepcopy(PRESET["Poisson — manufactured solution"])
    b = get_backend("laplace", "stub")
    cfg, _ = VALIDATORS["laplace"](raw, b)
    return cfg, b


def test_run_completes_and_is_isolated():
    cfg, b = _cfg()
    rid = runs.create_run(cfg, b, "test-session")
    runs.launch(rid)
    rec = _wait(rid)
    assert rec["status"] == "completed", rec
    assert rec["is_stub"] is True
    d = runs.run_dir(rid)
    for f in ("parameters.prm", "config.json", "diagnostics.json", "solver.log", "output/solution.vtu"):
        assert (d / f).is_file(), f
    assert runs.diagnostics(rid)["backend"] == "stub"
    assert rid in [r["id"] for r in runs.list_runs("test-session")]
    assert len(runs.zip_run(rid)) > 1000


def test_missing_executable_fails_cleanly():
    cfg, _ = _cfg()
    fake = SolverBackend("laplace", "dealii", "deal.II", ["/nonexistent/laplace_solver"], {})
    rid = runs.create_run(cfg, fake, "test-session")
    runs.launch(rid)
    rec = _wait(rid)
    assert rec["status"] == "failed" and "not found" in rec["error"]


def test_solver_crash_reports_exit_code(tmp_path):
    cfg, _ = _cfg()
    script = tmp_path / "crash.sh"
    script.write_text("#!/bin/sh\necho 'about to fail'\nexit 7\n")
    script.chmod(0o755)
    rid = runs.create_run(cfg, SolverBackend("laplace", "dealii", "x", [str(script)], {}), "test-session")
    runs.launch(rid)
    rec = _wait(rid)
    assert rec["status"] == "failed" and "code 7" in rec["error"]
    assert "about to fail" in runs.log_messages(rid)


def test_missing_output_detected(tmp_path):
    cfg, _ = _cfg()
    script = tmp_path / "noop.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    rid = runs.create_run(cfg, SolverBackend("laplace", "dealii", "x", [str(script)], {}), "test-session")
    runs.launch(rid)
    rec = _wait(rid)
    assert rec["status"] == "failed" and "missing" in rec["error"]


def test_run_id_path_traversal_rejected():
    import pytest
    with pytest.raises(ValueError):
        runs.run_dir("../etc")

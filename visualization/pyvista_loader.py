"""Discover and load a run's result files with PyVista.

Only fields that actually exist in the VTU files are exposed. Nothing here
modifies the numerical data; derived quantities (magnitudes, gradients) are
computed on copies and labelled as post-processed.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyvista as pv

from backend.orchestration import runs

FIELD_LABELS = {
    "u": ("Solution u", None),
    "T": ("Temperature T", "K"),
    "velocity": ("Velocity u", "m/s"),
    "pressure": ("Pressure p", "Pa"),
    "vorticity": ("Vorticity ω", "1/s"),
    "stream_function": ("Stream function ψ", "m²/s"),
}


@dataclass
class FieldInfo:
    name: str
    label: str
    unit: str
    ncomp: int
    derived: bool = False


@dataclass
class ResultSet:
    run_id: str
    family: str
    is_stub: bool
    times: list[float]
    files: list[Path]
    fields: list[FieldInfo] = field(default_factory=list)

    @property
    def is_time_series(self) -> bool:
        return len(self.files) > 1


class ResultError(RuntimeError):
    pass


def _parse_pvd(path: Path) -> list[tuple[float, Path]]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise ResultError(f"{path.name} is corrupted: {e}") from e
    out = []
    for ds in root.iter("DataSet"):
        out.append((float(ds.get("timestep", "0")), path.parent / ds.get("file")))
    return sorted(out, key=lambda t: t[0])


def discover(run_id: str) -> ResultSet:
    rec = runs.read_run(run_id)
    if not rec:
        raise ResultError("Run not found.")
    d = runs.run_dir(run_id)
    out = d / "output"
    pvds = sorted(out.glob("*.pvd"))
    if pvds:
        entries = _parse_pvd(pvds[0])
    else:
        vtus = sorted(out.glob("*.vtu"), key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)])
        entries = [(0.0, p) for p in vtus]
    if not entries:
        raise ResultError("No VTU result files were found in this run's output folder.")
    missing = [p.name for _, p in entries if not p.is_file()]
    if missing:
        raise ResultError(f"Result files listed but missing: {', '.join(missing[:5])}")
    diag = runs.diagnostics(run_id)
    units = {f["name"]: f.get("unit", "") for f in diag.get("fields", [])}
    first = load_mesh(str(entries[0][1]))
    fields = []
    for name in first.point_data.keys():
        arr = first.point_data[name]
        ncomp = 1 if arr.ndim == 1 else arr.shape[1]
        label, default_unit = FIELD_LABELS.get(name, (name, ""))
        fields.append(FieldInfo(name, label, units.get(name) or default_unit or "", ncomp))
    return ResultSet(run_id, rec["family"], bool(rec.get("is_stub")), [t for t, _ in entries],
                     [p for _, p in entries], fields)


def load_mesh(path: str) -> pv.DataSet:
    try:
        m = pv.read(path)
    except Exception as e:  # noqa: BLE001
        raise ResultError(f"Could not read {Path(path).name}: {e}") from e
    if m.n_points == 0:
        raise ResultError(f"{Path(path).name} contains no data.")
    if isinstance(m, pv.UnstructuredGrid):
        # deal.II's DataOut writes every cell as its own patch, duplicating shared vertices.
        # Merge exact duplicates so cells are connected (needed for streamlines and edges);
        # the fields are continuous, so merged values are identical.
        try:
            merged = m.clean(tolerance=0.0, average_point_data=True)
            if merged.n_points < m.n_points:
                m = merged
        except Exception:  # noqa: BLE001
            pass
    return m


def scalar_values(mesh: pv.DataSet, name: str, component: str = "magnitude") -> np.ndarray:
    arr = np.asarray(mesh.point_data[name])
    if arr.ndim == 1:
        return arr
    if component == "magnitude":
        return np.linalg.norm(arr[:, :2], axis=1)
    return arr[:, {"x": 0, "y": 1}[component]]


def statistics(mesh: pv.DataSet, values: np.ndarray) -> dict:
    """min / max at nodes, mean = area-weighted integral / area."""
    m = mesh.copy(deep=False)
    m.point_data["_v"] = values
    integ = m.integrate_data()
    area = float(integ["Area"][0]) if "Area" in integ.array_names else float("nan")
    total = float(integ.point_data["_v"][0]) if "_v" in integ.point_data else float("nan")
    return {"min": float(np.min(values)), "max": float(np.max(values)),
            "mean": total / area if area else float("nan"), "area": area}


def gradient(mesh: pv.DataSet, values: np.ndarray) -> np.ndarray:
    m = mesh.copy(deep=False)
    m.point_data["_v"] = values
    g = m.compute_derivative(scalars="_v", gradient="grad")
    return np.asarray(g.point_data["grad"])[:, :2]


def bounds2d(mesh: pv.DataSet) -> tuple[float, float, float, float]:
    b = mesh.bounds
    return b[0], b[1], b[2], b[3]


def sample_grid(mesh: pv.DataSet, arrays: dict[str, np.ndarray], max_pts: int = 220):
    """Probe nodal fields on a uniform display grid. Returns xs, ys, {name: 2D array}, mask."""
    x0, x1, y0, y1 = bounds2d(mesh)
    lx, ly = x1 - x0, y1 - y0
    if lx >= ly:
        nx, ny = max_pts, max(int(max_pts * ly / lx), 20)
    else:
        ny, nx = max_pts, max(int(max_pts * lx / ly), 20)
    img = pv.ImageData(dimensions=(nx, ny, 1), spacing=(lx / (nx - 1), ly / (ny - 1), 1.0), origin=(x0, y0, 0.0))
    m = mesh.copy(deep=False)
    for k, v in arrays.items():
        m.point_data[k] = v
    s = img.sample(m)
    mask = np.asarray(s.point_data["vtkValidPointMask"]).reshape(ny, nx).astype(bool)
    out = {}
    for k in arrays:
        a = np.asarray(s.point_data[k])
        if a.ndim == 1:
            g = a.reshape(ny, nx).astype(float)
            g[~mask] = np.nan
        else:
            g = a.reshape(ny, nx, -1).astype(float)
            g[~mask] = np.nan
        out[k] = g
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    return xs, ys, out, mask


def edges_xy(mesh: pv.DataSet, max_edges: int = 30000):
    """Mesh edges as x/y arrays with None separators (for Plotly)."""
    e = mesh.extract_all_edges()
    lines = e.lines.reshape(-1, 3)[:, 1:]
    if len(lines) > max_edges:
        return None, None, len(lines)
    p = e.points
    xs = np.full(len(lines) * 3, np.nan)
    ys = np.full(len(lines) * 3, np.nan)
    xs[0::3], xs[1::3] = p[lines[:, 0], 0], p[lines[:, 1], 0]
    ys[0::3], ys[1::3] = p[lines[:, 0], 1], p[lines[:, 1], 1]
    return xs, ys, len(lines)


def line_profile(mesh: pv.DataSet, arrays: dict[str, np.ndarray], a, b, n: int = 200):
    m = mesh.copy(deep=False)
    for k, v in arrays.items():
        m.point_data[k] = v
    line = pv.Line((a[0], a[1], 0.0), (b[0], b[1], 0.0), resolution=n - 1)
    s = line.sample(m)
    dist = np.linalg.norm(np.asarray(s.points)[:, :2] - np.asarray(a)[None, :], axis=1)
    valid = np.asarray(s.point_data["vtkValidPointMask"]).astype(bool)
    return dist, {k: np.where(valid if np.asarray(s.point_data[k]).ndim == 1 else valid[:, None],
                              np.asarray(s.point_data[k]), np.nan) for k in arrays}, np.asarray(s.points)[:, :2]


def streamlines_xy(mesh: pv.DataSet, vector: str = "velocity", density: float = 1.0):
    """Evenly spaced streamlines integrated by VTK on the FE mesh itself (vtkEvenlySpacedStreamlines2D)."""
    m = mesh.copy(deep=False)
    m.set_active_vectors(vector)
    x0, x1, y0, y1 = bounds2d(m)
    cells_per_side = max(np.sqrt(m.n_cells), 4)
    sep = max(0.5, cells_per_side / (22.0 * density))
    sl = m.streamlines_evenly_spaced_2D(start_position=((x0 + x1) / 2, (y0 + y1) / 2, 0.0),
                                        separating_distance=sep, separating_distance_ratio=0.5,
                                        step_length=0.5, closed_loop_maximum_distance=0.3,
                                        compute_vorticity=False, progress_bar=False)
    if sl.n_points == 0:
        return None, None
    pts = np.asarray(sl.points)
    xs, ys = [], []
    lines = sl.lines
    i = 0
    while i < len(lines):
        n = lines[i]
        ids = lines[i + 1:i + 1 + n]
        xs.extend(pts[ids, 0].tolist() + [None])
        ys.extend(pts[ids, 1].tolist() + [None])
        i += n + 1
    return xs, ys

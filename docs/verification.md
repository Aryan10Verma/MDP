# Verification record

Reproduce with `python -m backend.verification dealii` and `python -m backend.verification stub`. The same checks run in `pytest` (`tests/test_verification.py`, `tests/test_dealii.py`). Each check writes a real `.prm` file and runs the executable exactly the way the app does.

Recorded on 2026-12-17: deal.II 9.5.1 (Ubuntu 24.04 package) and Python 3.13.

## Laplace / Poisson: manufactured solution

The test problem is u = sin(πx)sin(πy) on the unit square, f = 2π²sin(πx)sin(πy), u = 0 on ∂Ω, with Q1 elements. Errors are integrated with 3×3 Gauss points.

| cells | h | L² error | rate | H¹ error | rate |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.1250 | 7.5878e-03 | – | 2.5151e-01 | – |
| 256 | 0.0625 | 1.8997e-03 | 2.00 | 1.2587e-01 | 1.00 |
| 1024 | 0.03125 | 4.7511e-04 | 2.00 | 6.2952e-02 | 1.00 |
| 4096 | 0.015625 | 1.1879e-04 | 2.00 | 3.1478e-02 | 1.00 |

The deal.II and stub solvers give identical numbers, as expected, since both use the same Q1 discretisation. The observed rates match the theory: 2 in L² and 1 in H¹.

## Heat: decay of the fundamental mode, Crank–Nicolson

The test case is aluminium (α = 8.436×10⁻⁵ m²/s) on a 0.1 m square with a 64×64 Q1 mesh. The initial field is T = 300 + 100 sin(πx/L)sin(πy/L) K, and the walls are held at 300 K. The run goes to t = 10 s. The time error is measured against a Δt/16 reference on the same mesh.

| Δt [s] | time error [K] (deal.II) | rate | error vs analytical [K] |
|---:|---:|---:|---:|
| 1 | 7.294e-02 | – | 7.928e-02 |
| 0.5 | 1.819e-02 | 2.00 | 2.454e-02 |
| 0.25 | 4.517e-03 | 2.01 | 1.086e-02 |

The spatial error floor at this mesh is 6.35e-03 K. Crank–Nicolson shows the expected second order in time.

For the steel-section preset with a convective (Robin) edge, the deal.II and stub solvers agree on final min, max and mean temperature to better than 1e-9 relative.

## Navier–Stokes: lid-driven cavity vs Ghia, Ghia & Shin (1982)

**This uses the Python stub only.** The deal.II Navier–Stokes solver has not been written yet.

The check compares u along x = 0.5 at the 17 tabulated points:

| Re | grid | max \|Δu/U\| | mean \|Δu/U\| |
|---:|---:|---:|---:|
| 100 | 64² | 0.0028 | 0.0012 |
| 400 | 128² | 0.0053 | 0.0022 |

The primary vortex at Re = 100 has its centre at (0.609, 0.734), with ψ_min = −0.1027. Ghia reports (0.6172, 0.7344) and −0.1034.

The Ghia values in `visualization/plotting.py` were entered by hand. Check them against Tables I and II of the paper before quoting this comparison in the final report.

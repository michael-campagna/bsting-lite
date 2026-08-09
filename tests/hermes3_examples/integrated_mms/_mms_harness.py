"""Convergence-order harness for hermes-3's own ``tests/integrated/*-fci``
MMS tests, run through bsting_lite instead of real BSTING/hermes-3.

Mirrors each test's own ``runtest`` Python script (real hermes-3, copied
verbatim into each test's own directory here): loop over grid resolutions,
run to the test's own steady-state ``nout``/``timestep``, compute the L2/
L-infinity norm of ``E = state - solution`` at the final time over the same
interior region the real runtest itself uses, and check the log-log
convergence order between the two finest resolutions against the same
threshold (1.8, i.e. expecting order-2) every real ``runtest`` uses.

Deliberately calls bsting_lite's own config/loader.py + physics/rhs.py +
integrate/diffrax_backend.py directly rather than going through
``cli.run.run()`` -- avoids the CLI's NetCDF dump-write/read round trip
entirely (same style as ``tests/validation_runs/
vorticity_methods_trajectory_comparison``'s own MMS scripts), and lets the
harness reach directly into ``SpeciesConfig.<field>_solution`` (see
config/schema.py's docstring) rather than re-parsing ``solution=`` itself.

Interior masking matches the real runtest's own ``E[:, 2:-2, 2:-2, 0]``
slicing exactly: 2 guard cells trimmed off each end of x (matches this
project's own ``mxg``), 2 points trimmed off each end of y (the real
runtest's own convention for excluding y-boundary-adjacent points, even
though bsting_lite's y-axis carries no explicit guard-cell padding -- FCI
transport uses yup/ydown interpolation instead, see fci/transform.py), one
representative z index (0 -- every test this harness handles has no
z-variation in its solution=).
"""

from __future__ import annotations

from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from bsting_lite.config.loader import load_initial_state, load_run_config
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.integrate.diffrax_backend import integrate
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.rhs import build_rhs

_SOLUTION_ATTR = {"density": "density_solution", "pressure": "pressure_solution", "momentum": "momentum_solution"}


def run_to_steady_state(bout_inp_path: str | Path, grid_file: str | Path, nout: int, timestep: float):
    """Runs one resolution to its final time, returns
    ``(run_config, raw_grid, final_state)``."""
    raw_grid = load_raw_grid(grid_file)
    run_config = load_run_config(bout_inp_path, raw_grid)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(grid_file)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, run_config.normalization, grid_dagp_fv=grid_dagp_fv)
    state0 = load_initial_state(bout_inp_path, raw_grid, run_config, geometry)
    rhs = build_rhs(geometry, transform, fv_geometry, run_config, dagp_fv_factors=dagp_fv_factors)

    t_final = nout * timestep
    sol = integrate(
        rhs, state0, t0=0.0, t1=t_final, dt0=1e-6,
        solver_name=run_config.solver.solver,
        rtol=run_config.solver.rtol, atol=run_config.solver.atol,
        max_steps=run_config.solver.max_steps,
        saveat=diffrax.SaveAt(ts=[t_final]),
    )
    final_state = jax.tree_util.tree_map(lambda a: jnp.asarray(a)[-1], sol.ys)
    return run_config, raw_grid, final_state


def field_error(
    run_config, raw_grid, final_state, species_name: str, field: str = "density", axis: str = "y",
) -> tuple[float, float]:
    """(l2, linf) of ``E = state - solution`` over the same interior region
    the real runtest itself uses.

    ``axis`` selects which grid axis is the resolution axis being scanned,
    matching each real runtest's own error-array slicing exactly:
    - ``"y"`` (the 1D-*-fci tests, resolution axis = ny): ``E[:, 2:-2, 2:-2,
      0]`` -- x guard cells trimmed by ``mxg``, PLUS 2 extra points trimmed
      off each end of y (this project's y axis carries no explicit guard
      padding at all -- FCI transport uses yup/ydown interpolation instead,
      see fci/transform.py -- so this 2-point margin is the real runtest's
      own boundary-adjacent-point exclusion, not a guard-cell trim).
    - ``"x"`` (the 2D-*-anomalous-fci tests, resolution axis = nx): ``E[0,
      2:-2, 0, :]`` -- x trimmed by exactly ``mxg`` (no extra margin), a
      single representative y index (0 -- solution has no y-dependence on
      these grids), full z range.
    """
    sp = next(s for s in run_config.species_config if s.name == species_name)
    solution = getattr(sp, _SOLUTION_ATTR[field])
    if solution is None:
        raise ValueError(f"[{field[0].upper()}{species_name}] has no solution= -- not an MMS field")
    value = final_state["species"][species_name][field]

    mxg = run_config.mxg
    nx, ny = raw_grid.nx, raw_grid.ny
    interior_x = slice(mxg, nx - mxg)
    if axis == "y":
        interior_y = slice(2, ny - 2)
        E = np.asarray(value - solution)[interior_x, interior_y, 0]
    elif axis == "x":
        E = np.asarray(value - solution)[interior_x, 0, :]
    else:
        raise ValueError(f"axis must be 'y' or 'x', got {axis!r}")

    l2 = float(np.sqrt(np.mean(E ** 2)))
    linf = float(np.max(np.abs(E)))
    return l2, linf


def check_convergence(
    bout_inp_path: str | Path,
    grid_files_by_ny: dict[int, str | Path],
    nout: int,
    timestep: float,
    species_name: str,
    field: str = "density",
    order_threshold: float = 1.8,
    axis: str = "y",
) -> tuple[float, bool]:
    """Runs every resolution in ``grid_files_by_ny``, prints the l2/linf
    error norms, and returns ``(order, passed)`` from the two FINEST
    resolutions -- exactly what the real ``runtest`` script itself checks
    (``if order < 1.8: success = False``). ``grid_files_by_ny``'s keys are
    the resolution parameter being scanned -- ``ny`` for the 1D tests,
    ``nx`` for the 2D-*-anomalous-fci tests (see ``field_error``'s own
    ``axis`` docs)."""
    nylist = sorted(grid_files_by_ny)
    l2s = []
    for ny in nylist:
        run_config, raw_grid, final_state = run_to_steady_state(
            bout_inp_path, grid_files_by_ny[ny], nout, timestep,
        )
        l2, linf = field_error(run_config, raw_grid, final_state, species_name, field, axis=axis)
        l2s.append(l2)
        print(f"n={ny:5d}  l2={l2:.6e}  linf={linf:.6e}", flush=True)

    dy = 1.0 / np.array(nylist, dtype=float)
    order = float(np.log(l2s[-1] / l2s[-2]) / np.log(dy[-1] / dy[-2]))
    passed = order >= order_threshold
    print(f"Convergence order ({species_name}.{field}) = {order:.3f} "
          f"(threshold {order_threshold}) -- {'PASS' if passed else 'FAIL'}", flush=True)
    return order, passed


def check_convergence_multi(
    bout_inp_path: str | Path,
    grid_files_by_ny: dict[int, str | Path],
    nout: int,
    timestep: float,
    checks: list[tuple[str, str]],
    order_threshold: float = 1.8,
    axis: str = "y",
) -> dict[tuple[str, str], tuple[float, bool]]:
    """Like ``check_convergence``, but for tests where multiple fields
    evolve simultaneously and each has its own manufactured solution/order
    check (e.g. ``1D-fluid-fci``'s ``varnames = ["Nh+", "Ph+", "NVh+"]``,
    all three evolving together, not the density/pressure/momentum-fci
    pattern of one free field with the other two frozen via
    disable_ddt=true). Runs each resolution's integration exactly ONCE
    (not once per field) and evaluates every ``(species_name, field)`` in
    ``checks`` against that same trajectory -- avoids the wasted
    3x-redundant integration a naive per-field loop over
    ``check_convergence`` would do."""
    nylist = sorted(grid_files_by_ny)
    l2s: dict[tuple[str, str], list[float]] = {c: [] for c in checks}
    for ny in nylist:
        run_config, raw_grid, final_state = run_to_steady_state(
            bout_inp_path, grid_files_by_ny[ny], nout, timestep,
        )
        for species_name, field in checks:
            l2, linf = field_error(run_config, raw_grid, final_state, species_name, field, axis=axis)
            l2s[(species_name, field)].append(l2)
            print(f"n={ny:5d}  {species_name}.{field}  l2={l2:.6e}  linf={linf:.6e}", flush=True)

    dy = 1.0 / np.array(nylist, dtype=float)
    results: dict[tuple[str, str], tuple[float, bool]] = {}
    for c in checks:
        vals = l2s[c]
        order = float(np.log(vals[-1] / vals[-2]) / np.log(dy[-1] / dy[-2]))
        passed = order >= order_threshold
        results[c] = (order, passed)
        print(f"Convergence order ({c[0]}.{c[1]}) = {order:.3f} "
              f"(threshold {order_threshold}) -- {'PASS' if passed else 'FAIL'}", flush=True)
    return results

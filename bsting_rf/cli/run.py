"""End-to-end run driver: BOUT.inp in, xhermes-readable output out --
the same cold-start workflow as real hermes-3/BOUT++, not bespoke
test-script plumbing.

Usage, matching hermes-3's own invocation as closely as this project's
scope allows::

    python -m bsting_rf.cli.run -d <run_directory>
    python -m bsting_rf.cli.run -d <run_directory> nout=5 timestep=0.01

``<run_directory>/BOUT.inp`` is the same file you would hand to hermes-3
itself (``[mesh] file = ...`` points at the real grid; ``[hermes]
components = ...`` selects physics; ``nout``/``timestep`` at the top
level set the run length -- all read exactly the way
``config/loader.py`` already validates against real hermes-3 runs
throughout this project). Trailing ``key=value`` arguments override
``nout``/``timestep`` from the command line, mirroring hermes-3's own
command-line override convention (anything else is warned about and
ignored rather than silently mis-applied, since this project's loader
does not support the general case).

Output goes to ``<run_directory>/BOUT.dmp.0.nc`` (+ copied
``BOUT.inp``/``BOUT.settings``, side by side with the ``BOUT.inp`` already
read from that same directory), openable exactly like a real BSTING/
hermes-3 run::

    xhermes.open("<run_directory>")

This intentionally reuses ``diffrax``'s batch ``SaveAt`` (the same
pattern every validation run in this project already uses), not
hermes-3's own incremental per-step dump-to-disk -- the whole trajectory
is held in memory and written once at the end. Fine for this project's
validated grid sizes; a real limitation for very large ``nout`` at
production grid scale.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp

from bsting_rf.config.loader import load_bout_inp, load_initial_state, load_run_config
from bsting_rf.fci.transform import build_fci_transform
from bsting_rf.grid.geometry import build_geometry, normalize_geometry
from bsting_rf.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_rf.integrate.diffrax_backend import integrate
from bsting_rf.io.output import write_bout_dump
from bsting_rf.operators.finite_volume import build_fv_geometry
from bsting_rf.operators.perpendicular import resolve_dagp_fv_factors
from bsting_rf.physics.rhs import build_rhs
from bsting_rf.physics.state import seed_chebyshev_warm_start

_RECOGNIZED_OVERRIDES = {"nout", "timestep", "mesh:file"}


class CliError(Exception):
    pass


def _parse_key_value_overrides(tokens: list[str]) -> dict[str, str]:
    """Mirrors hermes-3's own trailing ``key=value`` command-line override
    convention. Only ``nout``/``timestep`` are actually applied -- anything
    else is warned about and ignored, since this loader doesn't support
    arbitrary BOUT.inp option overrides."""
    overrides: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            raise CliError(f"Unrecognized argument {token!r} (expected -d <dir> or key=value)")
        key, _, value = token.partition("=")
        key = key.strip()
        if key not in _RECOGNIZED_OVERRIDES:
            warnings.warn(
                f"Command-line override '{key}={value}' is not supported by this CLI "
                f"(only {sorted(_RECOGNIZED_OVERRIDES)} are) -- ignored",
                stacklevel=2,
            )
            continue
        overrides[key] = value.strip()
    return overrides


def _parse_args(argv: list[str]) -> tuple[Path, dict[str, str]]:
    if "-d" not in argv:
        raise CliError("Usage: python -m bsting_rf.cli.run -d <run_directory> [nout=N] [timestep=T]")
    idx = argv.index("-d")
    if idx + 1 >= len(argv):
        raise CliError("-d requires a directory argument")
    data_dir = Path(argv[idx + 1])
    rest = argv[:idx] + argv[idx + 2 :]
    overrides = _parse_key_value_overrides(rest)
    return data_dir, overrides


def _prepend_initial_state(state0, trajectory):
    """diffrax's SaveAt(ts=...) never includes t=0 (state0) -- concatenate
    it back in so the written dump has the same nout+1 snapshots (t=0
    included) a real hermes-3 dump has."""
    return jax.tree_util.tree_map(
        lambda a, b: jnp.concatenate([jnp.asarray(a)[None], jnp.asarray(b)], axis=0),
        state0, trajectory,
    )


def run(data_dir: Path, overrides: dict[str, str]) -> Path:
    bout_inp_path = data_dir / "BOUT.inp"
    if not bout_inp_path.exists():
        raise CliError(f"No BOUT.inp found at {bout_inp_path}")

    parsed = load_bout_inp(bout_inp_path)
    mesh_section = parsed.get("mesh", {})
    if "mesh:file" not in overrides and "file" not in mesh_section:
        raise CliError(f"{bout_inp_path}: [mesh] has no 'file' key -- can't find the grid")
    grid_file = Path(str(overrides.get("mesh:file", mesh_section.get("file"))))
    if not grid_file.is_absolute():
        grid_file = data_dir / grid_file

    nout = int(overrides.get("nout", parsed.get("nout", 1)))
    timestep = float(overrides.get("timestep", parsed.get("timestep", 1.0)))

    print(f"bsting_rf: reading {bout_inp_path}")
    print(f"bsting_rf: grid file {grid_file}")

    raw_grid = load_raw_grid(grid_file)
    print(f"\tnx = {raw_grid.nx}, ny = {raw_grid.ny}, nz = {raw_grid.nz}, mxg = {raw_grid.mxg}")

    run_config = load_run_config(bout_inp_path, raw_grid)
    print(f"\tspecies = {', '.join(run_config.species)}")

    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(grid_file)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, run_config.normalization, grid_dagp_fv=grid_dagp_fv)

    state0 = load_initial_state(bout_inp_path, raw_grid, run_config, geometry)
    if (
        run_config.include_vorticity
        and run_config.vorticity_laplacian_method == "chebyshev"
        and run_config.vorticity_chebyshev_warm_start
    ):
        state0 = seed_chebyshev_warm_start(state0, geometry, run_config)

    t_setup0 = time.time()
    rhs = build_rhs(geometry, transform, fv_geometry, run_config, dagp_fv_factors=dagp_fv_factors)
    jax.block_until_ready(rhs(0.0, state0, None))
    print(f"Initialising solver: {time.time() - t_setup0:.1f}s")

    print(f"Solver running for {nout} outputs with output timestep of {timestep:.6e}")

    t_targets = [timestep * i for i in range(1, nout + 1)]
    t_run0 = time.time()
    sol = integrate(
        rhs, state0, t0=0.0, t1=t_targets[-1], dt0=1e-6,
        solver_name=run_config.solver.solver,
        rtol=run_config.solver.rtol, atol=run_config.solver.atol,
        max_steps=run_config.solver.max_steps,
        saveat=diffrax.SaveAt(ts=t_targets),
    )
    jax.block_until_ready(sol.ys)
    wall_time = time.time() - t_run0
    print(f"Run finished at t = {t_targets[-1]:.6e}")
    print(f"Run time : {wall_time:.1f}s ({sol.stats['num_accepted_steps']} accepted, "
          f"{sol.stats['num_rejected_steps']} rejected steps)")

    ts = jnp.asarray([0.0] + t_targets)
    trajectory = _prepend_initial_state(state0, sol.ys)

    dmp_path = write_bout_dump(
        data_dir, run_config=run_config, raw_grid=raw_grid, geometry=geometry,
        bout_inp_path=bout_inp_path, ts=ts, trajectory=trajectory, transform=transform,
    )
    print(f"bsting_rf: wrote {dmp_path}")
    return dmp_path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        data_dir, overrides = _parse_args(argv)
        run(data_dir, overrides)
    except CliError as e:
        print(f"bsting_rf: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

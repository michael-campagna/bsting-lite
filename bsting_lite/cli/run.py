"""End-to-end run driver: BOUT.inp in, xhermes-readable output out --
the same cold-start workflow as real hermes-3/BOUT++, not bespoke
test-script plumbing.

Usage, matching hermes-3's own invocation as closely as this project's
scope allows::

    python -m bsting_lite.cli.run -d <run_directory>
    python -m bsting_lite.cli.run -d <run_directory> nout=5 timestep=0.01
    python -m bsting_lite.cli.run -d <run_directory> nout=5 restart=true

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

``restart=true`` resumes from this same ``<run_directory>``'s
own already-written ``BOUT.dmp.0.nc`` instead of evaluating ``BOUT.inp``'s
``function=`` initial conditions -- matching real hermes-3's own
command-line convention (``restart=true``), but resuming from this
project's regular dump directly rather than a separate
``BOUT.restart.<rank>.nc`` format (see ``io/output.py::
load_restart_trajectory``'s own docstring for why that's unnecessary
here). ``nout`` on a restart means "how many *more* outputs to write from
here", continuing at the same output ``timestep``, exactly like hermes-3's
own restart semantics -- not the original run's total.

Output goes to ``<run_directory>/BOUT.dmp.0.nc`` (+ copied
``BOUT.inp``/``BOUT.settings``, side by side with the ``BOUT.inp`` already
read from that same directory), openable exactly like a real BSTING/
hermes-3 run::

    xhermes.open("<run_directory>")

Matches real BOUT++/hermes-3's own per-``nout`` dump-write behavior: the
dump file is updated after *every* output, not only once the whole run
completes -- so a run that fails partway through (Newton divergence, a
CUDA crash, hitting max_steps) still leaves every output already reached
on disk, and the failure message says which one was last saved. See
``integrate/backward_euler.py``'s and ``integrate/diffrax_backend.py``'s
own ``on_output`` parameter docstrings for how each backend supports this
without losing its own step-size continuity between outputs.

Each output is appended directly onto the on-disk file
(``io/output.py::append_bout_dump_output``) in O(1) time/memory, rather
than rebuilding and atomically rewriting the entire trajectory-so-far on
every single output -- that approach costs O(n) per output (O(n^2)
total across a run) and its repeated large transient allocations can
exhaust host memory well before a production-scale run finishes. Neither
this process nor a restart of it needs to hold more than the current
state in memory (see ``io/output.py::load_restart_state``).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from bsting_lite.config.loader import load_bout_inp, load_initial_state, load_run_config
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.integrate import backward_euler as backward_euler_backend
from bsting_lite.integrate import diffrax_backend
from bsting_lite.io.output import append_bout_dump_output, load_restart_state, write_bout_dump
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.rhs import (
    RhsArgs,
    build_rhs,
    build_thermal_conduction_diagonal,
    build_thermal_conduction_tridiagonal,
)
from bsting_lite.physics.state import seed_chebyshev_warm_start

_RECOGNIZED_OVERRIDES = {
    "nout", "timestep", "mesh:file", "vorticity:laplacian_method", "solver:backend", "restart",
    "debug_steps", "use_rhs_args", "newton_max_steps", "float32_geometry", "float32_state",
}

# integrate/interface.py's swappable-backend contract -- see each backend
# module's own docstring. Only "diffrax" and "backward_euler" are wired in
# here: both support saving a full trajectory at t_targets (a diffrax.SaveAt
# for the former, a plain sequence for the latter -- see `run()` below),
# which write_bout_dump needs. integrate/custom_backend.py's fixed-step RK4
# only ever returns the final state (no saveat support at all) -- it exists
# to prove the swappable-backend contract isn't diffrax-shaped by accident,
# not as a third CLI-reachable option; wiring it in would need it to grow
# saveat support first, same as backward_euler needed here.
_BACKENDS = {
    "diffrax": diffrax_backend.integrate,
    "backward_euler": backward_euler_backend.integrate,
}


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
        raise CliError("Usage: python -m bsting_lite.cli.run -d <run_directory> [nout=N] [timestep=T]")
    idx = argv.index("-d")
    if idx + 1 >= len(argv):
        raise CliError("-d requires a directory argument")
    data_dir = Path(argv[idx + 1])
    rest = argv[:idx] + argv[idx + 2 :]
    overrides = _parse_key_value_overrides(rest)
    return data_dir, overrides




def _downcast_float64_to_float32(tree):
    """Cast every float64 leaf in a pytree (Geometry/FCITransform/FVGeometry/
    dagp_fv_factors) to float32, in place structurally (leaves replaced,
    containers preserved) via jax.tree_util.tree_map.

    At production scale, the combined geometry + forward/backward FCI
    interpolation weight tables + dagp_fv face factors are several GiB
    of read-only float64 arrays that must stay resident for the whole
    run -- a real contributor to exceeding a single GPU's memory
    capacity. None of these are the actual evolved physics state (N/NV/P
    stay float64, untouched) -- they are read-only geometric/
    interpolation coefficients, and the solver's own atol=1e-7/rtol=1e-5
    tolerances already sit well within float32's ~1.19e-7 relative
    precision, so halving their storage here should not measurably
    change solver behavior. Applied only to objects already fully
    constructed and normalized (after state0/load_initial_state, so the
    evolved state itself is never touched by this cast).
    """

    def _cast(x):
        # Geometry/FVGeometry fields are plain numpy.ndarray (built via
        # ordinary numpy arithmetic, not jnp ops) despite being registered
        # as jax pytrees -- register_dataclass only defines flatten/
        # unflatten structure, it doesn't convert leaf values. Only
        # FCITransform's weights (built via jnp.asarray in fci/
        # transform.py) are genuine jax arrays already. Handle both: the
        # array TYPE doesn't matter for the eventual GPU memory footprint
        # (whatever dtype a numpy/jax array has when it becomes a jit
        # argument is what gets uploaded), only the dtype does.
        if isinstance(x, (np.ndarray, jnp.ndarray)) and x.dtype == np.float64:
            return x.astype(np.float32)
        return x

    return jax.tree_util.tree_map(_cast, tree)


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

    print(f"bsting_lite: reading {bout_inp_path}")
    print(f"bsting_lite: grid file {grid_file}")

    raw_grid = load_raw_grid(grid_file)
    print(f"\tnx = {raw_grid.nx}, ny = {raw_grid.ny}, nz = {raw_grid.nz}, mxg = {raw_grid.mxg}")

    run_config = load_run_config(bout_inp_path, raw_grid)
    if "vorticity:laplacian_method" in overrides:
        import dataclasses

        run_config = dataclasses.replace(
            run_config, vorticity_laplacian_method=overrides["vorticity:laplacian_method"]
        )
        run_config.validate()
    if "solver:backend" in overrides:
        import dataclasses

        run_config = dataclasses.replace(
            run_config, solver=dataclasses.replace(run_config.solver, backend=overrides["solver:backend"])
        )
        run_config.validate()
    if run_config.solver.backend not in _BACKENDS:
        raise CliError(
            f"solver.backend={run_config.solver.backend!r} is not CLI-reachable "
            f"(only {sorted(_BACKENDS)} are -- see cli/run.py's _BACKENDS docstring)"
        )
    print(f"\tspecies = {', '.join(run_config.species)}")

    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    grid_dagp_fv = load_dagp_fv_fields(grid_file)
    dagp_fv_factors = resolve_dagp_fv_factors(geometry, run_config.normalization, grid_dagp_fv=grid_dagp_fv)

    state0 = load_initial_state(bout_inp_path, raw_grid, run_config, geometry)

    # restart=true: resume from this run directory's own existing
    # BOUT.dmp.0.nc instead of BOUT.inp's function= initial conditions.
    # No separate restart-file format needed -- see
    # load_restart_state's own docstring for why bsting_lite's existing
    # dump (unlike real BOUT++'s BOUT.restart.<rank>.nc) is already
    # sufficient. state0 here still supplies the correct field set per
    # species/fields (which quasineutral/zero_current/relax/etc. change)
    # for load_restart_state to overwrite the genuinely-evolved entries of,
    # so this must run *before* the restart branch, not after.
    restart = overrides.get("restart", "false").strip().lower() in ("true", "1", "yes")
    debug_steps = overrides.get("debug_steps", "false").strip().lower() in ("true", "1", "yes")
    # Default False -- see the RhsArgs construction below for why this
    # must stay opt-in rather than unconditional.
    use_rhs_args = overrides.get("use_rhs_args", "false").strip().lower() in ("true", "1", "yes")
    # Exposes backward_euler's own newton_max_steps default (50,
    # integrate()'s own kwarg default) as a CLI override, for tuning the
    # per-attempt Newton budget against a given grid's stiffness.
    newton_max_steps = int(overrides.get("newton_max_steps", "50"))
    t0 = 0.0
    n_pre_existing = 0
    restart_dt: float | None = None
    if restart:
        existing_dmp_path = data_dir / "BOUT.dmp.0.nc"
        if not existing_dmp_path.exists():
            raise CliError(f"restart=true but no existing dump found at {existing_dmp_path}")
        t0, state0, n_pre_existing, restart_dt = load_restart_state(existing_dmp_path, run_config, state0)
        dt_note = f", resuming dt={restart_dt:.6e}" if restart_dt is not None else ""
        print(
            f"bsting_lite: restarting from {existing_dmp_path} at t={t0:.6e} "
            f"({n_pre_existing - 1} outputs already saved{dt_note})"
        )

    if (
        run_config.include_vorticity
        and run_config.vorticity_laplacian_method == "chebyshev"
        and run_config.vorticity_chebyshev_warm_start
    ):
        state0 = seed_chebyshev_warm_start(state0, geometry, run_config)

    # Opt-in float32 downcast of the read-only geometry/FCI/dagp_fv
    # tables -- see _downcast_float64_to_float32's own docstring. Applied
    # here, after
    # state0 is fully finalized (function= IC or restart-loaded), so the
    # evolved physics state is never affected -- only these already-built,
    # already-normalized static objects are touched.
    float32_geometry = overrides.get("float32_geometry", "false").strip().lower() in ("true", "1", "yes")
    if float32_geometry:
        geometry = _downcast_float64_to_float32(geometry)
        transform = _downcast_float64_to_float32(transform)
        fv_geometry = _downcast_float64_to_float32(fv_geometry)
        dagp_fv_factors = _downcast_float64_to_float32(dagp_fv_factors)

    # Higher risk than float32_geometry above: downcasts the actual
    # evolved state (N/NV/P per species, vorticity/phi1/phi_guess) to
    # float32 too, not just read-only geometry/FCI tables -- a compile-
    # time buffer-assignment dump at production scale showed the
    # temp_size memory floor is dominated by many simultaneously-live
    # f64 arrays throughout the RHS pipeline (fluxes/sources/conduction
    # terms per species), so halving every one of those roughly halves
    # that footprint. Unlike float32_geometry (read-only coefficients
    # only), this changes the actual solve's numerics: with atol=1e-7
    # sitting right at float32's ~1.19e-7 relative-precision floor,
    # GMRES/Newton convergence behavior can plausibly change (not just
    # wall-clock/iteration counts) -- validate against a known-good
    # float64 trajectory before trusting output from a float32_state run.
    float32_state = overrides.get("float32_state", "false").strip().lower() in ("true", "1", "yes")
    if float32_state:
        state0 = _downcast_float64_to_float32(state0)

    t_setup0 = time.time()
    rhs = build_rhs(geometry, transform, fv_geometry, run_config, dagp_fv_factors=dagp_fv_factors)
    # Pass geometry/transform/fv_geometry/dagp_fv_factors through `args`
    # (RhsArgs) rather than relying on build_rhs's own closure -- see
    # RhsArgs's docstring in physics/rhs.py. Needed because
    # integrate/backward_euler.py's _integrate_segment must mark `rhs`
    # static in its jax.jit (a callable can't be a traced pytree leaf), so
    # anything rhs only reaches via closure gets embedded as a literal XLA
    # constant; at large enough grid resolution that can grow to gigabytes
    # and trigger GPU memory corruption. Passing them as `args` instead
    # makes them genuine traced inputs.
    #
    # Kept opt-in (use_rhs_args=true), not unconditional: the traced path
    # has a real per-rhs()-call cost (more work for XLA since geometry
    # isn't a compile-time literal) even though it compiles faster, so
    # smaller grids -- for which the embedded-constant budget was never a
    # problem -- keep the faster closure-only path (args=None) by default.
    rhs_args = None
    if use_rhs_args:
        rhs_args = RhsArgs(
            geometry=geometry, transform=transform, fv_geometry=fv_geometry, dagp_fv_factors=dagp_fv_factors,
        )
    jax.block_until_ready(rhs(t0, state0, rhs_args))
    # Exact, physics-informed diagonal for backward_euler's Jacobi
    # preconditioner -- targets specifically the parallel thermal-
    # conduction term (real production runs' identified stiffness
    # driver), not a generic whole-RHS estimate. See
    # build_thermal_conduction_diagonal's own docstring for why: a generic
    # Hutchinson stochastic estimate over the whole RHS can make
    # convergence worse than no preconditioning at all on a real
    # production-scale state.
    # precondition_mode="tridiagonal" instead solves the linearized
    # parallel-conduction Jacobian's y-neighbor coupling directly (a
    # per-(x,z)-pencil tridiagonal solve), rather than discarding it the
    # way the diagonal estimator above does -- see
    # build_thermal_conduction_tridiagonal's own docstring. Mutually
    # exclusive with precondition_diagonal_fn (both target the same
    # leaves); precondition_tridiagonal_fn takes priority in
    # backward_euler.py when both would otherwise apply.
    precondition_diagonal_fn = None
    precondition_tridiagonal_fn = None
    if run_config.solver.backend != "diffrax" and run_config.solver.precondition:
        if run_config.solver.precondition_mode == "tridiagonal":
            precondition_tridiagonal_fn = build_thermal_conduction_tridiagonal(
                geometry, transform, fv_geometry, run_config,
            )
        else:
            precondition_diagonal_fn = build_thermal_conduction_diagonal(
                geometry, transform, fv_geometry, run_config,
            )
    print(f"Initialising solver: {time.time() - t_setup0:.1f}s")

    print(
        f"Solver running for {nout} outputs with output timestep of {timestep:.6e}, "
        f"starting from t={t0:.6e}"
    )

    t_targets = [t0 + timestep * i for i in range(1, nout + 1)]
    backend = run_config.solver.backend
    integrate = _BACKENDS[backend]

    # Each output is appended directly onto the on-disk dump in O(1)
    # time/memory (io/output.py::append_bout_dump_output) instead of
    # rebuilding+rewriting the whole trajectory-so-far every call -- see
    # this module's own docstring above and that function's docstring for
    # why. A fresh (non-restart) run has nothing on disk yet, so the file
    # is created here with just the t=0 initial condition as its first
    # record (unlimited "t" dim, so append_bout_dump_output can grow it) --
    # a restart=true run already has that (and more) on disk, so no
    # creation step is needed, only continued appends.
    dmp_path = data_dir / "BOUT.dmp.0.nc"
    if not restart:
        dmp_path = write_bout_dump(
            data_dir, run_config=run_config, raw_grid=raw_grid, geometry=geometry,
            bout_inp_path=bout_inp_path, ts=jnp.asarray([t0]),
            trajectory=jax.tree_util.tree_map(lambda leaf: jnp.asarray(leaf)[None], state0),
            transform=transform, unlimited_dims=["t"], dagp_fv_factors=dagp_fv_factors,
        )
    dmp_path_holder: list[Path] = [dmp_path]
    last_written_t_holder: list[float] = [t0]

    n_written_holder = [0]

    def _on_output(t: float, y, dt: float | None = None) -> None:
        # `dt`: only backward_euler's own integrate() passes this
        # (diffrax's call site still uses the original 2-arg form, so
        # this stays None there, which append_bout_dump_output already
        # treats as "leave last_dt as whatever it already was").
        append_bout_dump_output(
            dmp_path_holder[0], run_config=run_config, geometry=geometry, t=t, state=y, dt=dt,
            dagp_fv_factors=dagp_fv_factors,
        )
        last_written_t_holder[0] = float(t)
        n_written_holder[0] += 1
        print(f"bsting_lite: output {n_written_holder[0]}/{nout} at t={t:.6e} written to {dmp_path_holder[0]}")

    # On a restart=true resume, prefer the dt backward_euler had actually
    # reached over SolverConfig.dt0 (typically 1e-4) -- see
    # load_restart_state's own `last_dt` docstring for why a
    # restart otherwise silently re-pays the entire ramp-up from scratch
    # every time, even after dt had already grown to order 1-10.
    effective_dt0 = restart_dt if restart_dt is not None else run_config.solver.dt0

    t_run0 = time.time()
    try:
        if backend == "diffrax":
            sol = integrate(
                rhs, state0, t0=t0, t1=t_targets[-1], dt0=effective_dt0,
                args=rhs_args,
                solver_name=run_config.solver.solver,
                rtol=run_config.solver.rtol, atol=run_config.solver.atol,
                max_steps=run_config.solver.max_steps,
                saveat=diffrax.SaveAt(ts=t_targets),
                on_output=_on_output,
                # This CLI already persists every output incrementally via
                # _on_output and never reads sol.ys/sol.ts below (only
                # sol.stats) -- retaining the full in-memory trajectory on
                # top of that accumulates real GPU memory linearly with
                # output count for no reason, see integrate()'s own
                # return_trajectory docstring.
                return_trajectory=False,
            )
        else:
            sol = integrate(
                rhs, state0, t0=t0, t1=t_targets[-1], dt0=effective_dt0,
                args=rhs_args,
                rtol=run_config.solver.rtol, atol=run_config.solver.atol,
                max_steps=run_config.solver.max_steps,
                newton_max_steps=newton_max_steps,
                saveat=t_targets,
                on_output=_on_output,
                precondition=run_config.solver.precondition,
                precondition_probes=run_config.solver.precondition_probes,
                precondition_diagonal_fn=precondition_diagonal_fn,
                precondition_tridiagonal_fn=precondition_tridiagonal_fn,
                debug=debug_steps,
                return_trajectory=False,
            )
    except Exception as exc:
        n_written = n_written_holder[0]
        last_t = last_written_t_holder[0]
        print(
            f"bsting_lite: run FAILED after {n_written}/{nout} outputs (last saved t={last_t:.6e}): "
            f"{exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )
        print(
            f"bsting_lite: partial output through t={last_t:.6e} is preserved at {dmp_path_holder[0]}",
            file=sys.stderr,
        )
        raise

    wall_time = time.time() - t_run0
    print(f"Run finished at t = {t_targets[-1]:.6e}")
    if backend == "diffrax":
        print(f"Run time : {wall_time:.1f}s ({sol.stats['num_accepted_steps']} accepted, "
              f"{sol.stats['num_rejected_steps']} rejected steps)")
    else:
        print(f"Run time : {wall_time:.1f}s ({sol.stats['num_accepted_steps']} accepted steps, "
              f"{sol.stats['num_shrinks']} step-size shrinks, final dt={sol.stats['final_dt']:.3e})")

    dmp_path = dmp_path_holder[0]
    print(f"bsting_lite: wrote {dmp_path}")
    return dmp_path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        data_dir, overrides = _parse_args(argv)
        run(data_dir, overrides)
    except CliError as e:
        print(f"bsting_lite: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

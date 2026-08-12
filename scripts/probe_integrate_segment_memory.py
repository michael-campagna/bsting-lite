"""One-off diagnostic: get XLA's own compile-time memory
breakdown for a single _integrate_segment call at a given
warm-start production config, without needing a full run+OOM
cycle. `jax.jit(...).lower(...).compile()` performs real AOT compilation
(needs a real GPU backend for accurate numbers) but does NOT execute the
kernel, so it's much cheaper than watching a full job crash.
"""

from pathlib import Path

import jax
import jax.numpy as jnp

from bsting_lite.cli.run import _downcast_float64_to_float32
from bsting_lite.config.loader import load_bout_inp, load_run_config, load_initial_state
from bsting_lite.grid.gridfile import load_raw_grid, load_dagp_fv_fields
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.rhs import build_rhs, RhsArgs
from bsting_lite.integrate.backward_euler import _integrate_segment
from bsting_lite.io.output import load_restart_state

data_dir = Path("<path to a warm-started production run directory>/data")
bout_inp_path = data_dir / "BOUT.inp"
sections = load_bout_inp(bout_inp_path)
grid_file = data_dir.parent / "data" / sections["mesh"]["file"].strip('"')
grid_file = Path(sections["mesh"]["file"].strip('"'))
if not grid_file.is_absolute():
    grid_file = data_dir / grid_file
raw_grid = load_raw_grid(grid_file)
run_config = load_run_config(bout_inp_path, raw_grid)

geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
transform = build_fci_transform(raw_grid)
fv_geometry = build_fv_geometry(geometry, transform)
grid_dagp_fv = load_dagp_fv_fields(grid_file)
dagp_fv_factors = resolve_dagp_fv_factors(geometry, run_config.normalization, grid_dagp_fv=grid_dagp_fv)

state0 = load_initial_state(bout_inp_path, raw_grid, run_config, geometry)
existing_dmp_path = data_dir / "BOUT.dmp.0.nc"
t0, state0, n_pre_existing, restart_dt = load_restart_state(existing_dmp_path, run_config, state0)

geometry = _downcast_float64_to_float32(geometry)
transform = _downcast_float64_to_float32(transform)
fv_geometry = _downcast_float64_to_float32(fv_geometry)
dagp_fv_factors = _downcast_float64_to_float32(dagp_fv_factors)
import os as _os
if _os.environ.get("PROBE_FLOAT32_STATE", "0") == "1":
    state0 = _downcast_float64_to_float32(state0)

rhs = build_rhs(geometry, transform, fv_geometry, run_config, dagp_fv_factors=dagp_fv_factors)
rhs_args = RhsArgs(geometry=geometry, transform=transform, fv_geometry=fv_geometry, dagp_fv_factors=dagp_fv_factors)

newton_max_steps = 2
dt0 = restart_dt if restart_dt is not None else 1.0
t1 = t0 + 250.0

print("Lowering+compiling _integrate_segment (no execution)...", flush=True)
import os
max_steps = int(os.environ.get("PROBE_MAX_STEPS", "10000"))
print(f"max_steps={max_steps}", flush=True)
lowered = _integrate_segment.lower(
    rhs, state0, t0, t1, dt0, rhs_args,
    1e-5, 1e-7, max_steps, newton_max_steps,
    2.0, 0.5, None, 1e-6, None,
    False, 0, None, None,
    None, False,
    True, 0.9, 25,
)
compiled = lowered.compile()
analysis = compiled.memory_analysis()
print("=== memory_analysis() ===", flush=True)
for field in (
    "generated_code_size_in_bytes",
    "argument_size_in_bytes",
    "output_size_in_bytes",
    "alias_size_in_bytes",
    "temp_size_in_bytes",
    "host_generated_code_size_in_bytes",
    "host_argument_size_in_bytes",
    "host_output_size_in_bytes",
    "host_alias_size_in_bytes",
    "host_temp_size_in_bytes",
):
    val = getattr(analysis, field, None)
    if val is not None:
        print(f"{field}: {val} bytes ({val / 1e9:.3f} GB)", flush=True)

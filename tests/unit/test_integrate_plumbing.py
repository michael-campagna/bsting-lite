"""Milestone-0 plumbing smoke test: Geometry + State + no-op RHS through both
integrator backends, end to end. No physics yet -- this exercises everything
else (state pytree shape, the RHS/integrator contract, backend swappability).
"""

from pathlib import Path

import jax.numpy as jnp
import jax.tree_util as jtu

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import DriftConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry
from bsting_lite.integrate import backward_euler, custom_backend, diffrax_backend
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.rhs import assert_structure_preserved, build_rhs
from bsting_lite.physics.state import zeros_like_shape
from tests.unit.test_geometry import _make_circular_grid


def _make_config() -> RunConfig:
    # No evolve_*/closure flags set on either species -- build_rhs must
    # still emit a zero ddt for every state entry (matching hermes-3's own
    # convention that a species with no active evolve_* component simply
    # doesn't change), which is exactly what this test checks.
    return RunConfig(
        grid_file=Path("unused_for_this_test.nc"),
        normalization=Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5),
        drift=DriftConfig(),
        solver=SolverConfig(t0=0.0, t1=1.0, dt0=0.1),
        species=("h+", "e"),
        species_config=(
            SpeciesConfig(name="h+", charge=1.0, AA=1.0),
            SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True),
        ),
    )


def test_noop_rhs_preserves_structure():
    grid = _make_circular_grid(nx=8, ny=4, nz=8)
    geometry = build_geometry(grid)
    transform = build_fci_transform(grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    config = _make_config()
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    state0 = zeros_like_shape((grid.nx, grid.ny, grid.nz), config.species)
    assert_structure_preserved(rhs, 0.0, state0, args=None)


def test_diffrax_backend_leaves_zero_state_unchanged():
    grid = _make_circular_grid(nx=8, ny=4, nz=8)
    geometry = build_geometry(grid)
    transform = build_fci_transform(grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    config = _make_config()
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    state0 = zeros_like_shape((grid.nx, grid.ny, grid.nz), config.species)
    state0["species"]["h+"]["density"] = state0["species"]["h+"]["density"] + 3.0

    result = diffrax_backend.integrate(
        rhs, state0, t0=config.solver.t0, t1=config.solver.t1, dt0=config.solver.dt0
    )
    y_final = jtu.tree_map(lambda x: x[-1] if x.ndim > 0 else x, result.ys)
    for leaf_a, leaf_b in zip(jtu.tree_leaves(state0), jtu.tree_leaves(y_final)):
        assert jnp.allclose(leaf_a, leaf_b)


def test_custom_backend_leaves_zero_state_unchanged():
    grid = _make_circular_grid(nx=8, ny=4, nz=8)
    geometry = build_geometry(grid)
    transform = build_fci_transform(grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    config = _make_config()
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    state0 = zeros_like_shape((grid.nx, grid.ny, grid.nz), config.species)
    state0["species"]["e"]["pressure"] = state0["species"]["e"]["pressure"] + 1.0

    result = custom_backend.integrate(
        rhs, state0, t0=config.solver.t0, t1=config.solver.t1, dt0=config.solver.dt0
    )
    for leaf_a, leaf_b in zip(jtu.tree_leaves(state0), jtu.tree_leaves(result.ys)):
        assert jnp.allclose(leaf_a, leaf_b)


def test_backward_euler_backend_leaves_zero_state_unchanged():
    grid = _make_circular_grid(nx=8, ny=4, nz=8)
    geometry = build_geometry(grid)
    transform = build_fci_transform(grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    config = _make_config()
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    state0 = zeros_like_shape((grid.nx, grid.ny, grid.nz), config.species)
    state0["species"]["h+"]["momentum"] = state0["species"]["h+"]["momentum"] + 2.0

    result = backward_euler.integrate(
        rhs, state0, t0=config.solver.t0, t1=config.solver.t1, dt0=config.solver.dt0
    )
    for leaf_a, leaf_b in zip(jtu.tree_leaves(state0), jtu.tree_leaves(result.ys)):
        assert jnp.allclose(leaf_a, leaf_b)


def test_both_backends_agree():
    grid = _make_circular_grid(nx=8, ny=4, nz=8)
    geometry = build_geometry(grid)
    transform = build_fci_transform(grid)
    fv_geometry = build_fv_geometry(geometry, transform)
    config = _make_config()
    rhs = build_rhs(geometry, transform, fv_geometry, config)
    state0 = zeros_like_shape((grid.nx, grid.ny, grid.nz), config.species)

    diffrax_result = diffrax_backend.integrate(
        rhs, state0, t0=0.0, t1=1.0, dt0=0.1
    )
    custom_result = custom_backend.integrate(rhs, state0, t0=0.0, t1=1.0, dt0=0.1)

    diffrax_final = jtu.tree_map(lambda x: x[-1] if x.ndim > 0 else x, diffrax_result.ys)
    for leaf_a, leaf_b in zip(jtu.tree_leaves(diffrax_final), jtu.tree_leaves(custom_result.ys)):
        assert jnp.allclose(leaf_a, leaf_b)

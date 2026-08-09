"""Wall/target particle recycling, ported from hermes-3's recycling_fci.cxx.

Scope: target (parallel/y-boundary) recycling only. Confirmed the only
branch worth porting two ways: (1) ``sol_recycle``/``pfr_recycle``/
``neutral_pump`` are declared and have their own diagnostic output in the
real C++, but ``RecyclingFCI::transform()`` never actually computes
``wall_recycle_*``/``pump_*`` anywhere -- only the ``target_recycle`` branch
has a working implementation; (2) no real FCI/stellarator example config
uses this component at all (confirmed by grepping every
``examples/{fci,stellarator}/*/BOUT.inp``) -- the only real FCI-mode
reference is ``tests/integrated/1D-sheathtest-recycling-fci``, which itself
only sets ``target_recycle = true``.

Key facts traced directly from source (not inferred):
- Recycling runs as a *separate top-level component*, listed after
  ``sheath_boundary_parallel`` in that test's ``[hermes] components =``
  list, specifically because it reads the sheath-consistent boundary
  density/velocity that component already wrote back via
  ``setBoundary(species["density"/"velocity"], ...)`` -- confirmed from
  ``sheath_boundary_parallel.cxx`` lines ~503-512. In bsting_lite's
  architecture this is exactly ``physics/rhs.py::_apply_sheath_boundary``'s
  ``ion_boundary_values`` output (``Nlim_up/down_bndry``,
  ``V_up/down_bndry``) -- so this module must be called with those, not a
  plain ``yup()``/``ydown()``, and must run after that call.
- The outward particle flux at a boundary point is a plain midpoint
  average of the ion's own value and its sheath-boundary value, ``dir``-
  signed so a positive result always means "leaving the domain", then
  clamped to >=0 (an *inflowing* ion at the sheath -- e.g. transiently
  during startup -- contributes no recycling source):
    flux = dir * 0.25*(N_this + N_next)*(V_this + V_next)
    flux = max(flux, 0)
  matching ``recycling_fci.cxx``'s ``pnt.dir``-branched calculation
  exactly (the commented-out ``interpolate_sheath_o1`` alternative in that
  source is dead code; what actually runs is this direct average).
- Converted to a volumetric density source via the same cell-face-area/
  cell-volume geometry (``cellarea_yup``/``ydown``, ``cellvolume``) every
  other finite-volume flux in this project already uses
  (``operators/finite_volume.py::FVGeometry``).
- The recycled energy source uses a *fixed* configured energy (eV,
  normalised by ``Tnorm``), not the ion's own temperature -- "thermal
  recycling" at a constant assumed energy, per ``recycling_fci.cxx``.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.operators.finite_volume import FVGeometry


def target_recycling_source(
    Ni: jnp.ndarray,
    Vi: jnp.ndarray,
    Ni_next_fwd: jnp.ndarray,
    Vi_next_fwd: jnp.ndarray,
    Ni_next_bwd: jnp.ndarray,
    Vi_next_bwd: jnp.ndarray,
    fv_geometry: FVGeometry,
    recycle_multiplier: float,
    recycle_energy_eV: float,
    Tnorm: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Returns ``(density_source, energy_source)`` for the recycled-into
    (neutral) species -- nonzero only at the ion's own parallel-boundary
    points. ``Ni``/``Vi`` are the ion's own density/velocity; ``*_next_fwd``/
    ``*_next_bwd`` are ``_apply_sheath_boundary``'s ``ion_boundary_values``
    output for that same ion species (forward/backward boundary)."""
    flux_fwd = jnp.maximum(0.25 * (Ni + Ni_next_fwd) * (Vi + Vi_next_fwd), 0.0)
    flux_bwd = jnp.maximum(-0.25 * (Ni + Ni_next_bwd) * (Vi + Vi_next_bwd), 0.0)

    flow_fwd = recycle_multiplier * flux_fwd * fv_geometry.cellarea_yup
    flow_bwd = recycle_multiplier * flux_bwd * fv_geometry.cellarea_ydown

    density_source = jnp.where(
        fv_geometry.has_bndry_yup,
        flow_fwd / fv_geometry.cellvolume,
        jnp.where(fv_geometry.has_bndry_ydown, flow_bwd / fv_geometry.cellvolume, 0.0),
    )
    energy_source = density_source * (recycle_energy_eV / Tnorm)
    return density_source, energy_source

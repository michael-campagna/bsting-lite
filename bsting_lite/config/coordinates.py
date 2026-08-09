"""x/y/z/t coordinate arrays for evaluating BOUT.inp FieldFactory
expressions (``config/expressions.py``) against a specific grid --
empirically verified against a real hermes-3 run on the actual W7-X FCI
grid this project uses, not just derived from reading source.

Confirmed formulas (``external/BOUT-dev/src/sys/generator_context.cxx``
:8-21, ``x = Mesh::GlobalX(ix)``, ``y = 2*pi*Mesh::GlobalY(iy)``,
``z = 2*pi*iz/LocalNz``; ``GlobalX``/``GlobalY`` themselves in
``external/BOUT-dev/src/mesh/impls/bout/boutmesh.cxx``):

    x = (ix - mxg + 0.5) / (nx - 2*mxg)                    # cell-centred
    y = 2*pi * (iy_full - myg + 0.5) / (ny_full - 2*myg)   # cell-centred
    z = 2*pi * iz / nz

``GlobalY``'s real implementation is topology-dependent (``jyseps1_1`` /
``jyseps2_1`` / ``jyseps1_2`` / ``jyseps2_2``, tokamak divertor
core/leg concepts) -- the simple formula above is *not* derived from that
directly, it's what was empirically confirmed to match on a real
single-region FCI/stellarator grid (where that topology machinery
collapses to the trivial case), not assumed to hold in general.

bsting_lite's own arrays never carry explicit y-guard cells (``RawGrid.ny``
is the interior-only count -- FCI's ``yup()``/``ydown()`` replace explicit
y-guard indexing; see ``grid/gridfile.py``), so the ``myg`` offset above
is moot for bsting_lite's own y-axis: ``y = 2*pi*(iy+0.5)/ny`` for
``iy=0..ny-1`` directly, no shift needed.

Verified empirically (BOUT.inp loader, stage 2, 2026-07-08): a real
hermes-3 run on fci-example-1's W7-X grid, with ``[Nh+]``/``[NVh+]``/
``[Ph+])`` set to ``function = x``/``y``/``z`` respectively, dumped and
compared against these formulas
(``tests/validation_runs/xyz_coordinates_curved``):

  - ``x``: exact match (0.0 abs diff) at every interior x point (indices
    2..33 of 36, ``mxg=2``). Guard cells (0,1,34,35) do *not* match --
    hermes-3 uses a reflected-about-the-boundary convention there
    (``BoutMesh``'s own guard-cell handling), not a linear extrapolation
    of the interior formula. This is exactly the region every existing
    parity test's mask already excludes (guard cells plus one extra
    layer, since FCI's stencil reaches into x guard cells -- see
    PARITY.md), so it never affects a validated comparison.
  - ``y``: exact match at every interior point. Guard cells wrap
    periodically (toroidal y) -- confirmed the *same* formula modulo
    ``2*pi`` reproduces hermes-3's guard values exactly too, so that
    wrap is implemented below (a real improvement, not just excused by
    masking).
  - ``z``: exact match everywhere (periodic, no guard cells in z at all).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from bsting_lite.grid.gridfile import RawGrid


def build_xyz_arrays(raw_grid: RawGrid) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Returns ``(x, y, z)``, each a full ``(nx, ny, nz)`` array on
    ``raw_grid``'s own shape -- matching hermes-3's FieldFactory
    coordinate convention exactly at every interior point (see module
    docstring for the guard-cell caveat, which never affects a masked
    comparison)."""
    nx, ny, nz = raw_grid.nx, raw_grid.ny, raw_grid.nz
    mxg = raw_grid.mxg

    ix = np.arange(nx)
    x_1d = (ix - mxg + 0.5) / (nx - 2 * mxg)

    iy = np.arange(ny)
    y_1d = np.mod(2.0 * np.pi * (iy + 0.5) / ny, 2.0 * np.pi)

    iz = np.arange(nz)
    z_1d = 2.0 * np.pi * iz / nz

    ones = jnp.ones((nx, ny, nz))
    x = jnp.asarray(x_1d)[:, None, None] * ones
    y = jnp.asarray(y_1d)[None, :, None] * ones
    z = jnp.asarray(z_1d)[None, None, :] * ones
    return x, y, z

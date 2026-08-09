"""FCI sheath boundary condition, ported from hermes-3's
sheath_boundary_parallel.cxx. Scope: the default (Ge=0, sin_alpha=1,
wall_potential=0, floor_potential=true, sheath_extrapolate=true) case
exercised by hermes-3's own tests/integrated/1D-sheathtest-fci, now
including BOTH the ``always_zero_current`` case (no vorticity/phi active)
AND the "phi already set" case (vorticity has solved phi earlier the same
rhs() call) -- found missing 2026-07-13 (task #128/#129): every prior
version of this module only implemented the ion side plus the zero-current-
only electron formulas (``electron_velocity``/``zero_current_phi``, both
correctly ported but never wired into ``physics/rhs.py``), and the electron
sheath heat-flux energy_source sink wasn't ported at all. See
``ion_sum_term``/``electron_sheath_heat_flux`` below and
``physics/rhs.py::_apply_sheath_boundary``'s own docstring for the full
phi-consistency branch selection this now implements.

Real C++ confirmed detail (``sheath_boundary_parallel.cxx:270-272,
278-280``), traced through carefully since an earlier draft of this
docstring got it wrong: the "free boundary potential" step
(``phiGradient = extrapolate_grad_o2(phi); neumann_o1(phi, phiGradient)``,
using ``neumann_o1``'s actual formula ``ynext_new = ythis + value*(i+1)``)
runs UNCONDITIONALLY (both the zero-current and "phi already set"
branches), and reduces to two genuinely different results:

- **Zero-current branch**: ``phi``'s own ``setAll`` a few lines earlier
  already pins ythis(phi) AND ynext(phi) to the identical value
  (``thisphi``, from ``zero_current_phi``) -- so ``phiGradient =
  ythis-ynext_old = 0`` and the subsequent neumann_o1 step really is a
  no-op here specifically. ``phisheath = zero_current_phi(...)`` directly.
- **"phi already set" branch (vorticity solved phi earlier this call)**:
  ``ynext_old(phi)`` is phi's own real, spatially-varying FCI-interpolated
  same-direction neighbor (``yup(phi)`` for a forward/+1 boundary,
  ``ydown(phi)`` for backward/-1) -- generally DIFFERENT from
  ``ythis(phi)``, so this is a genuine order-2 extrapolation, not a no-op:
  ``ynext_new = 2*ythis(phi) - ynext_old(phi)``, giving
  ``interpolate_sheath_o1(ythis, ynext_new) = 1.5*ythis - 0.5*ynext_old
  = extrapolate_sheath_o2(phi_this, phi_next_fci)`` -- i.e. this project's
  own already-existing ``extrapolate_sheath_o2`` helper, called with the
  FCI same-direction neighbor as its second argument (not the usual
  opposite-direction ``yprev`` convention every other field in this module
  uses ``extrapolate_grad_o2``/``extrapolate_sheath_o2`` with -- a
  genuinely different pairing, specific to phi here). See
  ``free_boundary_phisheath`` below.
- Both branches then get the SAME final floor step
  (``phisheath = floor_potential ? max(phisheath_raw, phi_wall) :
  phisheath_raw``), applied once regardless of branch -- see
  ``apply_phi_wall_floor``.

Key facts traced directly from source, not inferred:

- ``length()`` (the fractional distance from the last interior cell to the
  sheath crossing) is a CONSTANT 0.5 for single-step (+-1) parallel slices --
  confirmed from fci.cxx: ``std::abs(offset) - 0.5`` with offset = +-1. This
  collapses BOUT-dev's general fractional-position machinery
  (parallel_boundary_region.hxx) to simple fixed-weight formulas:
    interpolate_sheath_o1(f) = 0.5*ythis(f) + 0.5*ynext(f)
    extrapolate_sheath_o2(f) = 1.5*ythis(f) - 0.5*yprev(f)
    extrapolate_grad_o2(f)   = ythis(f) - ynext(f)   (needs ynext already set)
    dirichlet_o2(value)      = 2*value - ythis(f)     (solves for the guard
        value that makes interpolate_sheath_o1 equal `value` exactly)
  where, relative to a boundary-flagged point (x, y, z) with direction `dir`
  (+1 forward / -1 backward): ythis(f) = f itself at that point; yprev(f) is
  the *opposite*-direction interpolation at that same point (ydown(f) for a
  forward boundary, yup(f) for a backward one); ynext(f) is the value being
  solved for -- the replacement for yup(f)/ydown(f) at that point.
- ``limitFree(f)``: positivity-preserving extrapolation --
  ``ynext(f) = ythis(f) * scale``, where ``scale = yprev(f) < ythis(f) ? 1 :
  (yprev(f) < 1e-10 ? 1 : ythis(f)/yprev(f))`` (cap growth into the
  boundary; else continue the same decreasing ratio).
- The ion Bohm velocity (dominant physics, no ordering subtleties):
  ``V_sheath = dir * sqrt(clip((adiabatic*Ti_sh + Z*s_i*Te_sh*grad_ne/grad_ni)
  / A, 0, 100))``, with ``s_i = clip(Ni_sh/max(Ne_sh,1e-10), 0, 1)``.
- Simplification (documented, not a formula error): hermes-3 computes the
  zero-current sheath potential phi *before* calling limitFree on Ne/Te
  (i.e. using whatever pre-existing yup/ydown Ne/Te happened to hold from the
  previous call), which this port doesn't replicate -- phi/Ve here use the
  freshly-extrapolated Ne/Te instead. This has no effect on the ion Bohm
  velocity (phi doesn't enter that formula at all), only on the electron
  sheath velocity Ve.
"""

from __future__ import annotations

import jax.numpy as jnp


def limit_free(y_this: jnp.ndarray, y_prev: jnp.ndarray, valid: jnp.ndarray | bool = True) -> jnp.ndarray:
    """Positivity-preserving one-step extrapolation (limitFree, i=0 level).

    ``valid`` (task #179 follow-up, 2026-07-28): real hermes-3's own
    ``BoundaryRegionParIterBase::limitFree`` (`parallel_boundary_region.hxx`)
    computes ``fac = valid()>0 ? limitFreeScale(yprev,ythis) : 1`` -- i.e.
    wherever a point's forward AND backward FCI traces both exit through the
    OUTER wall at once (``valid()==0``, this project's own ``double_outer =
    forward.is_boundary_outer & backward.is_boundary_outer`` mask, already
    derived and validated for phi in task #136), the extrapolation collapses
    to a plain copy (``fac=1``, no scaling at all) rather than the O2-style
    scale-continuation below. This port previously always used the scaled
    form unconditionally here -- found investigating why `evolve_density`'s
    sheath-boundary override (task #179) made `ddt(Nh+)` WORSE, not better,
    concentrated entirely at the same double-outer points task #136 already
    identified for phi/momentum. `valid=True` (the default) preserves every
    existing caller's behaviour exactly.
    """
    scale = jnp.where(
        y_prev < y_this, 1.0, jnp.where(y_prev < 1e-10, 1.0, y_this / y_prev)
    )
    scale = jnp.where(valid, scale, 1.0)
    return y_this * scale


def interpolate_sheath_o1(y_this: jnp.ndarray, y_next: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * y_this + 0.5 * y_next


def extrapolate_sheath_o2(
    y_this: jnp.ndarray, y_prev: jnp.ndarray, valid: jnp.ndarray | bool = True
) -> jnp.ndarray:
    """``valid`` (task #180, scope corrected task #184): same
    ``double_outer``-class ``valid()==0`` fallback as ``limit_free``/
    ``extrapolate_grad_o2`` above -- real hermes-3's ``extrapolate_sheath_
    o2`` returns ``extrapolate_sheath_o1(f) = ythis(f)`` (i.e. just
    ``y_this``, no extrapolation at all) wherever ``valid()<1``, instead of
    the O2 ``1.5*ythis-0.5*yprev`` form (``parallel_boundary_region.hxx:
    85-92``, confirmed from source). This function is also consumed by
    ``neutral_mixed.py``'s wall boundary; task #180 originally assumed that
    wall BC applies at every ``is_boundary`` point (inner AND outer) and
    passed the general ``~(forward.is_boundary & backward.is_boundary)``
    here accordingly -- **wrong**, found via a ~1e9-scale ``ddt(NVh)``
    mismatch at the INNER boundary (task #184): real hermes-3's
    ``neutral_mixed.cxx:32`` uses the same ``YBoundary`` class as
    ``sheath_boundary_parallel.cxx``, whose ``inner_x`` option also
    defaults ``false`` and is never set by any real example, so this wall
    boundary is ALSO outer-only. Every caller here should pass
    ``double_outer`` (``forward.is_boundary_outer & backward.is_boundary_
    outer``), the same mask ``limit_free``/``extrapolate_grad_o2`` use."""
    result = 1.5 * y_this - 0.5 * y_prev
    return jnp.where(valid, result, y_this)


def extrapolate_grad_o2(y_this: jnp.ndarray, y_next: jnp.ndarray, valid: jnp.ndarray | bool = True) -> jnp.ndarray:
    """``valid`` (task #179 follow-up): same ``double_outer`` fallback as
    ``limit_free`` above -- real hermes-3's ``extrapolate_grad_o2`` returns
    ``extrapolate_grad_o1(f) = 0`` (no gradient at all) wherever
    ``valid()<1``, instead of the O2 ``ythis-ynext`` form."""
    grad = y_this - y_next
    return jnp.where(valid, grad, 0.0)


def dirichlet_o2(y_this: jnp.ndarray, value: jnp.ndarray) -> jnp.ndarray:
    """The guard (y_next) value making interpolate_sheath_o1 equal `value`."""
    return 2.0 * value - y_this


def ion_bohm_velocity(
    dir: float,
    Ni_this: jnp.ndarray,
    Ni_prev: jnp.ndarray,
    Ti_this: jnp.ndarray,
    Ti_prev: jnp.ndarray,
    Ne_this: jnp.ndarray,
    Ne_next: jnp.ndarray,
    Ni_next: jnp.ndarray,
    Te_this: jnp.ndarray,
    Te_next: jnp.ndarray,
    Z: float,
    A: float,
    adiabatic: float = 5.0 / 3.0,
    valid: jnp.ndarray | bool = True,
) -> jnp.ndarray:
    """Ion Bohm sheath velocity, per sheath_boundary_parallel.cxx's ion loop.

    `_this`/`_prev`/`_next` follow the module docstring's convention
    (`_next` is the already-limitFree'd guard value for Ni/Ne/Te). Ti's own
    guard (`limit_free(Ti_this, Ti_prev)`) is computed internally rather than
    taken as an argument, since the caller never needs it for anything else.

    ``valid`` (task #179 follow-up): threaded into ``limit_free``'s (Ti's
    own guard) and ``extrapolate_grad_o2``'s (grad_ne/grad_ni) double-outer
    O1 fallback -- see those functions' own docstrings.
    """
    Ni_sh = interpolate_sheath_o1(Ni_this, Ni_next)
    Ne_sh = interpolate_sheath_o1(Ne_this, Ne_next)
    Ti_sh = jnp.maximum(interpolate_sheath_o1(Ti_this, limit_free(Ti_this, Ti_prev, valid)), 1e-5)
    Te_sh = jnp.maximum(interpolate_sheath_o1(Te_this, Te_next), 1e-5)

    s_i = jnp.clip(Ni_sh / jnp.maximum(Ne_sh, 1e-10), 0.0, 1.0)

    grad_ne = extrapolate_grad_o2(Ne_this, Ne_next, valid)
    grad_ni = extrapolate_grad_o2(Ni_this, Ni_next, valid)
    small = jnp.abs(grad_ni) < 1e-3
    grad_ne = jnp.where(small, 1e-3, grad_ne)
    grad_ni = jnp.where(small, 1e-3, grad_ni)

    C_i_sq = jnp.clip((adiabatic * Ti_sh + Z * s_i * Te_sh * grad_ne / grad_ni) / A, 0.0, 100.0)
    return dir * jnp.sqrt(C_i_sq)


def ion_boundary_values(
    dir: float,
    Ni_this: jnp.ndarray,
    Ni_prev: jnp.ndarray,
    Ti_this: jnp.ndarray,
    Ti_prev: jnp.ndarray,
    Pi_this: jnp.ndarray,
    Pi_prev: jnp.ndarray,
    Vi_this: jnp.ndarray,
    Ne_this: jnp.ndarray,
    Ne_prev: jnp.ndarray,
    Te_this: jnp.ndarray,
    Te_prev: jnp.ndarray,
    Z: float,
    A: float,
    adiabatic: float = 5.0 / 3.0,
    valid: jnp.ndarray | bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """The three guard ("_next") values sheath_boundary_parallel.cxx's main
    ion loop actually writes back into the state (``setBoundary`` on
    density/pressure/velocity) -- i.e. what ``evolve_momentum``'s
    Div_par_fvv/Grad_par should use as ``f_up``/``f_down`` at a boundary
    point instead of the (invalid, field-line-left-the-domain) FCI
    interpolation. Density/pressure get the plain positivity-preserving
    ``limitFree`` continuation; velocity gets the actual Bohm-sheath
    condition via ``dirichlet_o2``. Returns ``(Ni_next, Pi_next, Vi_next)``.

    ``valid`` (task #179 follow-up, 2026-07-28): the double-outer
    (``valid()==0``) O1 fallback mask -- see ``limit_free``'s own docstring.
    Threaded into every ``limit_free``/``ion_bohm_velocity`` call here.
    Previously this function always used the O2/scaled forms unconditionally
    (matching the ALREADY-KNOWN gap real hermes-3's own ``extrapolate_grad_o2``
    et al. close via ``valid()`` -- task #136 only ever wired this fallback
    for phi, never for Ni/Vi/Pi here) -- found while investigating why
    ``evolve_density``'s new sheath-boundary override made ``ddt(Nh+))``
    WORSE, not better: the error was concentrated entirely at double-outer
    points, where the (until now) always-O2 ``Vi_next``/``grad_ni``/
    ``grad_ne`` evaluate to spurious, unphysically large values (~3, vs a
    natural ~0.01-0.08) that real hermes-3 never actually produces there.
    """
    Ni_next = limit_free(Ni_this, Ni_prev, valid)
    Pi_next = limit_free(Pi_this, Pi_prev, valid)
    Ne_next = limit_free(Ne_this, Ne_prev, valid)
    Te_next = limit_free(Te_this, Te_prev, valid)

    V_sheath = ion_bohm_velocity(
        dir, Ni_this, Ni_prev, Ti_this, Ti_prev,
        Ne_this, Ne_next, Ni_next, Te_this, Te_next, Z, A, adiabatic, valid,
    )
    Vi_next = dirichlet_o2(Vi_this, V_sheath)
    return Ni_next, Pi_next, Vi_next


def apply_phi_wall_floor(
    phisheath_raw: jnp.ndarray, wall_potential: jnp.ndarray | float = 0.0, floor_potential: bool = True,
) -> jnp.ndarray:
    """The shared final step both phi branches go through (see module
    docstring): ``floor_potential ? max(phisheath_raw, wall_potential) :
    phisheath_raw``. ``floor_potential`` is a plain Python bool (a real
    C++-style compile-time option, not a per-point field), so a bare `if`
    is fine here."""
    if floor_potential:
        return jnp.maximum(phisheath_raw, wall_potential)
    return phisheath_raw


def free_boundary_phisheath(phi_this: jnp.ndarray, phi_next_corrected: jnp.ndarray) -> jnp.ndarray:
    """The "phi already set" branch's raw (pre-floor) sheath-crossing phi
    value. ``sheath_boundary_parallel.cxx:274-280`` computes this via
    ``interpolate_sheath_o1(phi)`` -- a plain 0.5/0.5 average, using
    ``length()==0.5`` (single-level FCI, always) -- evaluated AFTER
    ``neumann_o1(phi, phiGradient)`` (see ``free_boundary_phi_guard``) has
    already mutated phi's own guard cell in place. So ``phi_next_corrected``
    here must be that ALREADY-corrected guard value (this module's
    ``free_boundary_phi_guard`` output, i.e. ``rhs.py``'s
    ``phi_up_corrected``/``phi_down_corrected``) -- NOT the raw, pre-
    correction FCI-interpolated ``yup``/``ydown`` value.

    Root-caused 2026-07-18 (task #135/#136), after the real fix (restricting
    the correction to ``is_boundary_outer`` points and adding the
    ``valid()==0`` "double-outer" O1 fallback -- see ``fci/transform.py``'s
    ``FCIMap.is_boundary_outer`` docstring for the full derivation) had
    already taken the boundary residual in ddt(NVe) from 0.214 to ~2e-4: this
    function was previously computing ``extrapolate_sheath_o2`` on the RAW
    (pre-correction) phi_up/phi_down, both the wrong formula and the wrong
    input. Fixing it made no further measurable difference to the validated
    test (electron heat-flux/velocity's contribution to ddt(NVe) is small
    relative to ``exb_parallel_force``'s), but it's the structurally correct
    formula per a direct reading of the C++ and is kept for consistency.
    Earlier dead ends (an "opposite-direction yprev" hypothesis derived from
    ``BoundaryRegionParIter::{ythis,yprev}``, tested and falsified) are
    recorded in PARITY.md's sheath_boundary_parallel.cxx entry, not here."""
    return interpolate_sheath_o1(phi_this, phi_next_corrected)


def free_boundary_phi_guard(phi_this: jnp.ndarray, phi_next_fci: jnp.ndarray) -> jnp.ndarray:
    """The actual GUARD/parallel-slice value real hermes-3's own
    ``neumann_o1(phi, phiGradient)`` writes back into phi's ``yup()``/
    ``ydown()`` (``sheath_boundary_parallel.cxx:270-271``:
    ``phiGradient = extrapolate_grad_o2(phi); neumann_o1(phi,
    phiGradient)``) -- NOT the face-averaged ``phisheath`` value
    (``free_boundary_phisheath``, which additionally averages this against
    ``phi_this``). Derivation: ``neumann_o1``'s own formula
    (``getAt(f,0) = ythis(f) + value*(0+1)``) gives ``ynext_new =
    phi_this + phiGradient = phi_this + (phi_this - phi_next_fci) =
    2*phi_this - phi_next_fci``.

    This matters because real hermes-3 then writes this corrected phi back
    into ``state["fields"]["phi"]`` (``sheath_boundary_parallel.cxx:
    341-345``, ``setBoundary(state["fields"]["phi"], phi)``) -- so ANY
    OTHER component reading ``phi.yup()``/``phi.ydown()`` afterward (real
    hermes-3's two-pass ``transform()``-then-``finally()`` scheduling
    guarantees this for ``evolve_momentum.cxx``'s own ExB parallel-force
    term, ``-Z*N*Grad_par(phi)``, computed in ``EvolveMomentum::
    finally()``, which always runs strictly after every component's
    ``transform()``, including ``sheath_boundary_parallel``'s) sees THIS
    corrected value, not a raw FCI same-direction interpolation across the
    invalid (field-line-left-domain) boundary. Found 2026-07-13 (task
    #135) as the actual root cause of the "phi already set" branch's
    ~18x/0.8-abs ``ddt(NVe)`` boundary discrepancy: it was never a bug in
    the electron sheath velocity/phi formulas at all -- ``physics/rhs.py::
    _apply_exb_drift`` was reading phi's raw, uncorrected FCI same-
    direction neighbor for its own ``Grad_par(phi)`` term, and (before this
    fix) ran *before* ``_apply_sheath_boundary`` in ``rhs()``'s call order,
    so even a correctly-computed correction wouldn't have been visible to
    it yet -- see ``rhs.py``'s own module docstring for the reordering.

    Investigated 2026-07-18 (task #135/#136): see ``free_boundary_
    phisheath``'s own docstring -- an "opposite-direction ``yprev``"
    variant of this formula was derived from a literal reading of real
    hermes-3's FCI-aware parallel boundary iterator, implemented, and
    tested end-to-end; it made the boundary discrepancy WORSE (0.570 vs
    0.214), so this same-direction formula was kept. The residual ~0.214
    discrepancy remains open -- see PARITY.md."""
    return 2.0 * phi_this - phi_next_fci


def electron_velocity(
    dir: float,
    Te_sh: jnp.ndarray,
    phisheath: jnp.ndarray,
    phi_wall: jnp.ndarray | float,
    Me: float,
    Ge: float = 0.0,
) -> jnp.ndarray:
    """Electron sheath velocity (< 0, into the sheath), per
    sheath_boundary_parallel.cxx's electron block (~lines 285-288).
    ``Te_sh`` is ``interpolate_sheath_o1(Te_this, Te_next)`` (same for both
    phi branches); ``phisheath`` is the already-floored value from either
    ``zero_current_phi`` or ``free_boundary_phisheath`` +
    ``apply_phi_wall_floor`` -- see module docstring for which branch to
    use when."""
    return jnp.where(
        Te_sh < 1e-10,
        0.0,
        dir * jnp.sqrt(jnp.maximum(Te_sh, 1e-10) / (2 * jnp.pi * Me)) * (1.0 - Ge)
        * jnp.exp(-(phisheath - phi_wall) / jnp.maximum(Te_sh, 1e-10)),
    )


def zero_current_phi(
    ion_sum: jnp.ndarray, Te_this: jnp.ndarray, Me: float, Ge: float = 0.0,
    wall_potential: jnp.ndarray | float = 0.0,
) -> jnp.ndarray:
    """Zero-current sheath potential (Tskhakaya 2005, eq. 22 with I=0),
    already including ``+ wall_potential`` (``thisphi += wall_potential[i]``
    in the real C++) -- this is the RAW (pre-floor) value; pass through
    ``apply_phi_wall_floor`` to get the final ``phisheath`` (see module
    docstring -- the zero-current branch's "free boundary" step is a
    genuine no-op, but the shared floor step still applies).
    `ion_sum` = sum over charged ion species of s_i * Z_i * sin_alpha * C_i
    (``ion_sum_term`` below, summed over species).

    **`ion_sum` floor (bsting_lite-only, not a hermes-3 port -- 2026-07-23,
    task diffusion-flow-evolveT diagnosis)**: real hermes-3's own
    ``sheath_boundary_parallel.cxx`` divides by ``ion_sum[i]`` here with no
    guard at all -- and ``ion_sum`` genuinely IS exactly 0.0 at real grid
    points (``ion_sum_term``'s own ``s_i = clip(..., 0.0, 1.0)`` legitimately
    clips to its lower bound whenever the extrapolated ``Ni/Ne`` ratio is
    <=0, confirmed empirically: an entire boundary x-slice reads
    ``ion_sum==0.0`` exactly on the real ``diffusion-flow-evolveT`` W7-X-grid
    example). PVODE/CVODE's finite-difference Jacobian estimate tolerates
    this (the ``+inf`` this produces is a rare, isolated forward value it
    doesn't need to differentiate through exactly) -- but bsting_lite's
    Newton/GMRES implicit solvers need a true autodiff JVP through every
    state, and ``log(x/0)=+inf`` there poisons the JVP into a NaN that no
    amount of step-size shrinking can recover from (confirmed: exactly the
    same failure signature -- "Newton solve failed to recover even after
    shrinking below dt_min" -- as the earlier ``sound_speed``
    ``temperature_floor`` fix's ``sqrt(T=0)`` bug, same root cause class,
    different call site). A tiny floor on ``ion_sum`` keeps the log's
    argument (and its JVP) finite without changing the physical value
    anywhere ``ion_sum`` isn't already vanishingly small.
    """
    ion_sum_safe = jnp.maximum(ion_sum, 1e-10)
    return jnp.where(
        Te_this <= 0.0,
        0.0,
        Te_this * jnp.log(jnp.sqrt(Te_this / (Me * 2 * jnp.pi)) * (1.0 - Ge) / ion_sum_safe),
    ) + wall_potential


def ion_sum_term(
    Ni_this: jnp.ndarray,
    Ni_prev: jnp.ndarray,
    Ti_this: jnp.ndarray,
    Ti_prev: jnp.ndarray,
    Ne_this: jnp.ndarray,
    Ne_prev: jnp.ndarray,
    Te_this: jnp.ndarray,
    Te_prev: jnp.ndarray,
    Z: float,
    A: float,
    adiabatic: float = 5.0 / 3.0,
    valid: jnp.ndarray | bool = True,
) -> jnp.ndarray:
    """This ion species' own contribution to ``ion_sum`` (``s_i * Z_i *
    sin_alpha * C_i``, ``sin_alpha=1`` -- this project's own established
    default, real hermes-3's own FCI default too), the sum over all charged
    ion species ``zero_current_phi`` needs -- see
    ``sheath_boundary_parallel.cxx``'s own dedicated ``ion_sum`` loop
    (~lines 168-217).

    This loop's ``s_i``/``C_i_sq`` are genuinely DIFFERENT formulas from
    the separate ion-boundary-value loop (``ion_boundary_values``/
    ``ion_bohm_velocity`` below) -- an earlier version of this function
    wrongly reused ``ion_bohm_velocity``, found 2026-07-13 via a ~1e-4
    absolute (~8e-5 relative) discrepancy against real hermes-3 on
    ``ddt(NVe)`` at boundary points (task #129):

    - ``s_i`` here is ``clip(extrapolate_sheath_o2(Ni/Ne ratio), 0, 1)``
      (C++: ``pnt.extrapolate_sheath_o2([](...){return Ni.ynext(off)[ind]/
      Ne.ynext(off)[ind];})``) -- i.e. ``1.5*(Ni_this/Ne_this) -
      0.5*(Ni_prev/Ne_prev)`` using RAW (non-limitFree'd) density ratios at
      each point, THEN extrapolated -- not
      ``interpolate_sheath_o1(Ni)/interpolate_sheath_o1(Ne)`` (ratio of
      already-limitFree'd, sheath-interpolated densities, which is what
      the separate boundary-value loop's ``s_i`` actually is).
    - ``C_i_sq`` here uses the RAW this-cell ``Ti[i]``/``Te[i]`` (i.e.
      ``Ti_this``/``Te_this`` directly, no sheath interpolation) rather
      than ``ion_bohm_velocity``'s sheath-interpolated ``Ti_sh``/``Te_sh``.

    ``grad_ne``/``grad_ni`` still use the freshly-``limit_free``'d
    ``Ni_next``/``Ne_next`` (an already-documented, deliberate
    simplification vs. the real C++'s stale pre-existing ynext values --
    see the module docstring's own "Simplification" note; unrelated to
    the ``s_i``/``C_i_sq`` bug fixed here).

    ``valid`` (task #179 follow-up): the double-outer O1 fallback -- see
    ``limit_free``'s own docstring. Real hermes-3's own ``s_i`` here is
    ``pnt.extrapolate_sheath_o2(ratio)``, whose own ``valid()<1`` fallback
    is ``extrapolate_sheath_o1(ratio) = ratio_this`` (the raw, unextrapolated
    ratio at this point) -- applied via ``jnp.where`` below, same pattern
    as ``extrapolate_grad_o2``'s own fallback.
    """
    Ni_next = limit_free(Ni_this, Ni_prev, valid)
    Ne_next = limit_free(Ne_this, Ne_prev, valid)

    ratio_this = Ni_this / jnp.where(Ne_this == 0.0, 1.0, Ne_this)
    ratio_prev = Ni_prev / jnp.where(Ne_prev == 0.0, 1.0, Ne_prev)
    s_i_o2 = 1.5 * ratio_this - 0.5 * ratio_prev
    s_i = jnp.clip(jnp.where(valid, s_i_o2, ratio_this), 0.0, 1.0)
    s_i = jnp.where((Ne_this == 0.0) | (Ne_prev == 0.0), 1.0, s_i)
    s_i = jnp.where(jnp.isfinite(s_i), s_i, 1.0)

    grad_ne = extrapolate_grad_o2(Ne_this, Ne_next, valid)
    grad_ni = extrapolate_grad_o2(Ni_this, Ni_next, valid)
    small = jnp.abs(grad_ni) < 1e-3
    grad_ne = jnp.where(small, 1e-3, grad_ne)
    grad_ni = jnp.where(small, 1e-3, grad_ni)

    C_i_sq = jnp.clip(
        (adiabatic * Ti_this + Z * s_i * Te_this * grad_ne / grad_ni) / A, 0.0, 100.0,
    )
    return s_i * Z * jnp.sqrt(C_i_sq)


def electron_sheath_heat_flux(
    dir: float,
    tesheath: jnp.ndarray,
    nesheath: jnp.ndarray,
    phisheath: jnp.ndarray,
    phi_wall: jnp.ndarray | float,
    vesheath: jnp.ndarray,
    Me: float,
    cellarea: jnp.ndarray,
    cellvolume: jnp.ndarray,
    Ge: float = 0.0,
    electron_adiabatic: float = 5.0 / 3.0,
) -> jnp.ndarray:
    """Electron sheath heat-flux energy_source contribution, per
    ``sheath_boundary_parallel.cxx``'s electron block (~lines 282-321).
    ``tesheath``/``nesheath``/``phisheath``/``vesheath`` are all already
    interpolated to the sheath crossing (``interpolate_sheath_o1``) by the
    caller. Returns the value to ADD to ``energy_source`` directly (matching
    the real C++'s own ``electron_energy_source[i] -= pnt.dir * power``).
    """
    tesheath_floor = jnp.maximum(tesheath, 1e-5)
    gamma_e = jnp.maximum(2.0 / (1.0 - Ge) + (phisheath - phi_wall) / tesheath_floor, 0.0)
    q = (
        (gamma_e - 1.0 - 1.0 / (electron_adiabatic - 1.0)) * tesheath - 0.5 * Me * vesheath**2
    ) * nesheath * vesheath
    flux = q * cellarea
    power = flux / cellvolume
    return -dir * power

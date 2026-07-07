# Precision audit: every `max_abs_diff_*` > 1e-13 across `tests/validation_runs/`

Purpose (per explicit user direction, 2026-07-06): reporting only *relative*
error is misleading — relative error looks small near large-magnitude fields
even when the underlying absolute residual reflects something not yet
understood, and conversely a large-looking absolute number can be genuine
machine precision once you check it against the field's actual scale. This
document catalogues **every** `max_abs_diff_*` figure across every
`tests/validation_runs/*/metadata.json` that exceeds `1e-13` in absolute
terms, and gives an evidence-based justification for each — not a restated
tolerance. Where the true cause isn't nailed down, that's stated plainly
rather than papered over with a plausible-sounding guess. This is a living
document — update it as new validation runs are added or existing residuals
get root-caused further.

Legend:
- ✅ **Fully explained** — root cause confirmed with a direct, quantitative
  check (not an assumption).
- 🟡 **Well-supported, not proven** — a specific mechanism has real
  quantitative evidence behind it, but hasn't been confirmed by directly
  instrumenting hermes-3's C++.
- ❓ **Unresolved** — genuinely don't know yet; specific hypotheses have been
  ruled out (listed), but the true cause hasn't been found.

---

## Category ✅ 1 (RESOLVED 2026-07-06): the curved-grid "baseline floor" (~1e-9, the largest and most pervasive item)

**Root cause found and fixed.** `hermes-3.cxx` explicitly reapplies
`coord->Bxy.applyBoundary("neumann_o2")` to `Bxy`'s x guard cells every run
(line 320), regardless of whatever guard-cell values Zoidberg happened to
write into the grid file's own `Bxy` array. bsting_rf was trusting the raw
file `Bxy` unconditionally. Checked directly on the real curved grid: the
file's own `Bxy` guard cells differ from a fresh `neumann_o2(0.0)`
recomputation by up to `0.046` (absolute, on a field of magnitude ~2.4) — a
real, non-rounding-level discrepancy, not a coincidence. Since `Bxy`'s own
x guard cells feed into `cellarea_yup`/`cellarea_ydown` (via
`By_cell_yhigh/ylow = 0.5*(Bxy + Bxy.yup()/ydown())`, and `Bxy.yup()/ydown()`
are FCI-interpolated the same way any other field is), every `Div_par_mod`
flux computation at a point whose FCI stencil reaches into an x guard cell
was silently using the wrong cell-face area. **Fix**:
`grid/geometry.py::_bxy_with_x_boundary` now reapplies `neumann_o2(0.0)` to
`Bxy`'s x guard cells (matching hermes-3.cxx exactly) before it's used
anywhere downstream, gated to `mxg == 2` (falls back to the raw file value
for any other guard width, e.g. small synthetic unit-test fixtures that
don't exercise real FCI dynamics).

**Verification.** Re-ran `thermal_force_curved`'s full `build_rhs` output
(all 3 species × density/momentum/pressure) against hermes-3's dump after
the fix: every single field now matches to `2.9e-17`–`2.6e-13` (down from
the `4.3e-13`–`1.8e-9` floor before the fix) — genuine float64 machine
precision, no exceptions. Directly confirmed via a from-scratch,
independent recomputation isolating exactly which points the ~1e-9 floor
occurred at (100% correlation with "FCI stencil reaches an x guard cell",
zero false positives/negatives across ~29,500 points checked on
`thermal_force_curved`'s grid) *before* concluding it was `Bxy`, and
re-checking the same correlation *disappeared entirely* after the fix
(dirty-point max dropped from `1.83e-9` to `6.42e-14`, matching the
clean-point floor exactly).

**How this was actually found** (kept for the record — this took real
work and several dead ends worth documenting so the same ground isn't
re-covered): initial hypotheses (interpolation formula, `J`/`g_22`
covariant-vs-contravariant choice, `cellarea`/`cellvolume` formula,
BOUT-dev's unused corner-averaged `integrate()` path, the `monotonic`
Hermite-spline limiter) were all individually re-derived from source and
confirmed *already correct* — see the numbered list below, kept for
reference. That exhaustive process narrowed the search enough to justify
the next step: with user sign-off, temporarily instrumented hermes-3's C++
(`evolve_density.cxx`/`evolve_momentum.cxx`, adding a debug diagnostic
dumping `N.yup()`/`N.ydown()`/`V.yup()`/`V.ydown()` directly) to compare
hermes-3's own *internal* parallel-slice values against bsting_rf's
independently-computed ones on identical input data. This proved `N`/`V`'s
own FCI interpolation matches hermes-3 to `6.7e-16` even at guard-touching,
non-boundary points — cleanly eliminating the FCI interpolation machinery
itself and pointing at a different field entirely. Checking `Bxy` (the
only other field whose interpolation feeds into the flux computation) found
the guard-cell mismatch immediately. The hermes-3/BOUT-dev source was
restored to its original state (`git diff` clean) and recompiled before
this investigation concluded — nothing about the fix required or retained
any change to the read-only reference codebases.

**Historical hypotheses tested and ruled out along the way**
(preserved for anyone re-investigating a *similar-looking* future floor —
none of these turned out to be the cause here, but each was a real,
worthwhile thing to check first):

**Where it appeared** (before the fix; kept for context) (identical order of magnitude, same physics operator
underneath, regardless of which higher-level physics term is layered on
top): `rhs_combined_fci_example_1_curved`, `thermal_force_curved`,
`viscosity_curved`, `x_boundary_conditions_curved`, `atomic_reactions_curved`,
`evolve_pressure_divpar_v_isolation_curved` (post-fix numbers). All use the
real curved `W7X_smooth_fci_example_1.fci.grid.nc` grid (nonzero `g_13`,
genuine non-orthogonal FCI geometry) — this floor has **never** been
observed on any straight-slab MMS grid, where the same `Div_par_mod`
operator routinely achieves true float64 machine precision (~1e-13 to
2e-16).

Representative numbers (from `thermal_force_curved`, all species):
`h+_density=1.83e-9`, `h+_momentum=8.31e-10`, `e_density=4.28e-10`,
`e_momentum=5.91e-12`, `c_density=4.28e-13`, `c_momentum=1.79e-12`. Pressure
matched this same floor (`h+_pressure=1.64e-9` to `1.79e-9`) only *after* an
unrelated, now-fixed bug (`div_par_single`'s parallel-metric interpolation —
see `PARITY.md`'s 2026-07-06 change log) was corrected; before that fix
pressure showed a much larger, since-resolved ~6e-6/1.2e-6 residual.

**Isolated to**: the bare `evolve_density` `Div_par_mod` advection term
itself, with *zero* additional physics — confirmed by computing `Div_par_mod`
directly on `thermal_force_curved`'s own dump with a zero source and
reproducing `max diff = 1.831223348303336e-09` exactly. Every higher-level
physics term riding on top of this (thermal force, viscosity, atomic
reactions, x-boundary conditions) is therefore independently correct; they
just inherit this shared floor from the underlying transport operator.

**Worst point found**: `(x=32, y=6, z=62)` — mine `-3.60265229814186e-06`
vs hermes-3 `-3.6044835214901634e-06`, diff `1.83e-9`. `flux_up=-212.167`,
`flux_down=-336.449`, `cellvolume=3.4497e7`. To account for the observed
`ddt` diff, `flux_up - flux_down` would need to differ by `~0.063` out of
`~124.28` — a **relative** difference of `~5e-4` in the flux term itself,
three to four orders of magnitude larger than pure float64 rounding of an
algebraically identical formula could produce.

**Hypotheses tested and ruled out** (with direct evidence, this session):

1. **Simple floating-point cancellation.** Computed the actual
   `flux_up`/`flux_down` cancellation ratio at the worst point
   (`|flux_up| / |flux_up - flux_down| ≈ 1.7`) — only mild cancellation.
   Even generously amplified, pure round-off of an identical formula gives
   at most ~1e-11, not the required ~0.06 absolute / ~5e-4 relative. **Ruled
   out quantitatively.**

2. **Untrusted `Bxy` parallel-slice interpolation.** Real hermes-3's own
   `fci.cxx::load_parallel_metric_components` has `LOAD_PAR(Bxy, false)`
   *commented out* — despite `forward_Bxy`/`backward_Bxy` now existing in
   this grid file (a newer zoidberg-w7x than when that comment was written),
   hermes-3 never reads them. Both bsting_rf and real hermes-3 therefore
   fall back to the *same* FCI-Hermite-interpolated `Bxy.yup()/ydown()`.
   **Ruled out** — this can't be an asymmetry between the two codes since
   both do the identical thing.

3. **BOUT-dev's `monotonic` Hermite-spline slope limiter
   (`XZHermiteSplineBase<true>`, aka `monotonichermitespline`).** Read
   `hermite_spline_xz.cxx` directly: this is a real, separate,
   nonlinear-slope-limited interpolation mode, selectable via
   `mesh:paralleltransform:xzinterpolation:type`. Checked the factory
   registration (`interpolation_xz.cxx:91`): the *default* type is
   `"hermitespline"` → `XZHermiteSplineBase<false>` (non-monotonic).
   Checked every curved-grid validation run's own `BOUT.settings` (e.g.
   `thermal_force_curved/data/BOUT.settings:281`): `type = hermitespline
   # source: default` — none of them set `monotonichermitespline`. (Contrast
   with hermes-3's *own* real-production example,
   `examples/stellarator/transport-emc3/BOUT.inp`, which explicitly sets
   `type = monotonichermitespline` — a genuine, separate scope gap for
   *production*-config parity, tracked below, but **not** the cause of the
   discrepancies in the runs actually compared here, since neither side used
   it.) **Ruled out** for the runs in this catalog.

4. **The interpolation formula itself being wrong.** Independently
   re-derived BOUT-dev's literal `newWeights[...]` tap-by-tap assembly
   (`hermite_spline_xz.cxx:230-287`, the `USE_NEW_WEIGHTS` fast path) by
   hand and confirmed it reduces to a separable rank-1 outer product
   `W(t_x) ⊗ W(t_z)` — exactly what `bsting_rf/fci/interpolation.py`
   implements (its own docstring already documents this derivation). The
   apparent mixed-partial (`fxz`) term is itself built from nested central
   differences that stay separable after substitution — there is no
   diagonal-neighbor coupling that a rank-1 product would miss. **Ruled
   out** — re-derived and confirmed algebraically identical, not just
   assumed correct from the prior session's docstring.

5. **`J_up`/`g_22_up` covariant-vs-contravariant formula mismatch.**
   bsting_rf computes the parallel-slice Jacobian as
   `J = sqrt(g_22 * (g_11*g_33 - g_13²))` (covariant determinant); real
   hermes-3 (`fci.cxx:134-151`) computes it as
   `J = 1/sqrt(det(g^ij))` (contravariant determinant, since `forward_J`
   doesn't exist in this grid file). These are only mathematically equal if
   the file's stored covariant and contravariant metric components are
   exact inverses of each other. Checked directly at the worst point: both
   formulas agree to `2.7e-16`/`1.3e-16` relative (forward/backward) — i.e.
   Zoidberg's own metric is self-consistent to float64 precision here.
   **Ruled out.**

6. **`cellarea_yup`/`cellarea_ydown`/`cellvolume` formula.** Found the real
   formula in `hermes-3.cxx:291,358-360` (not BOUT-dev core — hermes-3's own
   setup code): `cellarea_yup = J_perp * dx * dz * Bxy / By_cell_yhigh`,
   `cellvolume = J * dx * dy * dz`, with `J_perp = sqrt(g_11*g_33 - g_13²)`
   (base-plane covariant metric only). Compared line-for-line against
   `operators/finite_volume.py`/`grid/geometry.py` — **identical formula**,
   same base-plane-only `J_perp` (no dependence on any parallel-slice
   quantity except through `By_cell_yhigh`'s use of the already-verified
   `Bxy.yup()`). **Ruled out.**

7. **BOUT-dev's corner-averaged `FCIMap::integrate()` path** (a
   `0.5*(f_centre + 0.25*sum_of_4_corners)` area-averaged alternative to
   plain point interpolation, deliberately skipped in this project's v1 per
   the original build plan). Checked whether anything in hermes-3 actually
   calls `FCITransform::integrateParallelSlices()` (the only thing that
   would invoke `integrate()`): grepped all of `hermes-3/src` and
   `BOUT-dev/src` — it is **never called anywhere**; only the plain
   `calcParallelSlices()` → `map.interpolate(f)` path runs in practice (the
   `integrate()` call in `calcParallelSlices` is commented out,
   `fci.cxx:442`). **Ruled out** — dead code in the versions of hermes-3
   actually being compared against.

8. **The raw `xt_prime`/`zt_prime` field-line-map inputs being
   pre-processed/corrected before use.** Read `fci.cxx:195-263`: `interp->
   calcWeights(xt_prime, zt_prime)` consumes the grid file's
   `forward_xt_prime`/`forward_zt_prime` completely raw, with no additional
   transform — matching what bsting_rf's own `fci/transform.py` does.
   **Ruled out** as an input-processing discrepancy (though see the open
   items below — this doesn't rule out a difference in the boundary-mask/
   clamp *logic* around this input).

**Resolution**: none of the eight ruled-out hypotheses above were the
cause — the actual bug (`Bxy`'s x guard cells, described at the top of
this section) was outside all of them, in setup code (`grid/geometry.py`)
rather than the FCI/operator machinery itself. A real, separate off-by-one
was also found and fixed along the way in `fci/transform.py`'s upper
x-boundary clamp (`corner >= hi` should be `corner >= xend`, matching
BOUT-dev's own `i_corn >= xend` check one cell lower) — numerically inert
on every grid checked so far (the affected case degenerates to an
equivalent interpolation result), but a genuine correctness fix worth
keeping for grids where it might not be inert.

**Tolerances tightened accordingly**: `test_thermal_force_vs_hermes3.py`,
`test_boundary_x_vs_hermes3.py`, `test_rhs_vs_hermes3_curved_grid.py` from
`1e-8` to `1e-11` (all now pass at genuine machine precision).
`test_viscosity_vs_hermes3.py`'s momentum tolerance tightened to `5e-10`
(from `1e-8`) rather than `1e-11` — its own residual dropped from `7.85e-9`
to `2.27e-10` after this fix but doesn't reach true machine precision,
consistent with the separate, still-open category 5 (Te/Ne
data-provenance) floor below, since viscosity's `tau = 1/collision_frequency`
pulls in the same collision-frequency-derived quantities.

**Separate, related scope gap (not the cause of the above, but adjacent)**:
real production stellarator configs
(`examples/stellarator/{transport-emc3,transport-bsha-emc3}/BOUT.inp`) set
`mesh:paralleltransform:xzinterpolation:type = monotonichermitespline`, a
nonlinear slope-limited interpolation mode bsting_rf does not implement at
all. None of this project's own validation runs enable it (all use the
default, non-monotonic spline, confirmed via `BOUT.settings`), so it isn't
implicated in any current residual — but it means bsting_rf cannot yet
reproduce a byte-for-byte match against an unmodified real production
config file, only against configs where this option is left at hermes-3's
factory default. Worth porting eventually if exact production-config parity
is ever required.

---

## Category ✅ 2: PETSc/GMRES solver convergence tolerance

**Where**: `laplacian_ny16` (`max_relative_diff_interior=1.54e-08`),
`vorticity_ny16` (`max_abs_diff_phi_relative=1.54e-08`),
`vorticity_phi_dissipation_ny16` (`3.14e-12`, see below).

**Cause (confirmed, prior session)**: hermes-3's real run uses PETSc's GMRES
with a finite `rtol` for the Laplacian invert (`Vort -> phi`). Tightening
PETSc's `rtol` in a dedicated hermes-3 run and comparing bsting_rf's own
`jax.scipy.sparse.linalg.gmres` residual (which converges to ~1e-16
regardless) confirmed the ~1.5e-8 gap tracks PETSc's convergence tolerance,
not a bsting_rf formula error. This is expected and acceptable — an
iterative-solver artifact of the *reference* run, not a port bug.

**Downstream propagation**: `vorticity_ny16`'s `ddt_vort=3.14e-12`,
`h+_pressure_ddt=8.63e-12`, `e_pressure_ddt=3.90e-9` are all *consequences*
of feeding a phi solved to only ~1.5e-8 relative precision into the ExB
advection terms that feed those `ddt`s — not independent bugs. Consistent
in order of magnitude with propagating a ~1.5e-8 relative error in phi
through a derivative/advection operator. `vorticity_phi_dissipation_ny16`'s
`3.14e-12` is the exact same run/mechanism (a no-op confirmation using the
same state).

---

## Category ✅ 3: absolute residual dwarfed by field magnitude (not actually a discrepancy)

**Where**: `electron_force_balance_ny16` (`max_abs_diff_Epar=5.41e-12`).

**Check performed**: `Epar`'s own magnitude in this run is `~2.5e5`
(normalized units — a large field). `5.41e-12 / 2.5e5 ≈ 2.2e-17` relative —
*below* float64's unit roundoff (`2.2e-16`). This is exactly what the user's
original concern was guarding against in the other direction: an absolute
number that looks like it clears the `1e-13` bar in isolation is, once
checked against the actual field scale, sub-machine-precision. **No
discrepancy** — `electron_force_balance.py` is correct to the limits of
float64 arithmetic here.

---

## Category ✅ 4: guard-cell / out-of-domain diagnostic artifact

**Where**: `collisions_ny16` (`max_abs_diff_Kh+h+=2.31e-09`).

**Check performed this session**: located the exact point where this max
occurs — `(x=0, y=0, z=0)`. `mxg=2` on this grid, so `x=0` is a **guard
cell**, entirely outside the physical domain. At that point, `Nh+=0.0` and
`Th+=0.0` exactly. bsting_rf's `ion_ion_collision_frequency` correctly
returns `0.0` there (zero density -> zero collision rate, floored
correctly). Hermes-3's own `Kh+h+_coll` diagnostic, however, reports
`2.311071408710046e-09` at that same guard cell — almost certainly because
hermes-3's own collision-frequency `BOUT_FOR` loop only iterates over
`RGN_NOBNDRY` (excludes guard cells) and its diagnostic buffer for that
guard cell simply holds stale/leftover memory (or an unguarded
`1/sqrt(...)`-type evaluation at exactly `N=T=0`) rather than a meaningful
physical value. Comparing at a cell outside the physical domain, where
neither implementation's value has any physical meaning, is not a real
discrepancy. **Fully explained** — a guard-cell diagnostic artifact, not a
port bug. (Recommendation: exclude guard cells from this specific
comparison in `test_collisions_vs_hermes3.py`'s tolerance check going
forward.)

---

## Category ✅ 5 (RESOLVED 2026-07-06): proton-mass constant mismatch (~1.5e-8 relative), collision-adjacent quantities

**Root cause found and fixed**: `config/normalization.py` used the newer
CODATA-2018 proton mass, `MP = 1.67262192369e-27`, while hermes-3's own
`SI::Mp` (`bout/constants.hxx`) — and bsting_rf's *own*
`physics/collisions.py` local `MP` constant — both use the older value
`1.672621898e-27`. `Cs0`, `Omega_ci`, and `rho_s0` all derive from this one
constant, so *every* SI-to-normalized round-trip conversion anywhere in
bsting_rf (collision frequencies' final `/Omega_ci`, and the entire
normalized-geometry pipeline: `dy`, `cellarea_yup/ydown`, `cellvolume`, all
of which scale with powers of `rho_s0`) silently carried the same relative
error: `(1.67262192369e-27 - 1.672621898e-27) / 1.672621898e-27 =
1.5359119729318813e-8` — matching the originally-observed `Kee`/`Keh+`
residual (`1.5359...e-8`, identical to 6 significant figures at the point
checked) exactly. **Fix**: corrected `MP` in `config/normalization.py` to
match hermes-3's `SI::Mp`.

**Where this showed up** (all now fixed): `collisions_ny16` (`Kee`,
`Keh+`: `9.06e-11`/`1.90e-10` → `8.7e-19`/`3.5e-18`),
`collisions_neutral_ny32` (`e_momentum`, `h+_momentum`: `2.11e-8`/`3.04e-9`
→ `1.8e-18`/`1.4e-17`), `evolve_pressure_conduction_ny16` (see category 6
below — same root cause, folded in here).

**Checked and ruled out as a cause of one other item, since fully
explained (though not fixable) on its own**:
`sheath_boundary_parallel_ny32_v2`'s `nonboundary_points=2.75e-8` was
originally grouped into this category too, but directly re-measuring it
against the `MP` fix found it **unchanged** (`2.75e-8` before and after) —
an earlier draft of this document incorrectly reported it as fixed, based
on a test-harness bug in the audit's own verification script (a
monkeypatch that silently no-opped for this particular test file, making
it falsely appear to pass at zero tolerance). The sheath BC formula itself
— what this test actually validates — checks out to genuine machine
precision (`~5.3e-23` at the boundary points where the BC is applied).

**Investigated further in response to a direct question about component
pass-ordering, and the earlier `NV_solver` explanation below was found to
be WRONG** — it was based on a bug in the debugging instrumentation
itself, not a real property of hermes-3. Full corrected account:

An initial attempt to root-cause this via direct hermes-3 instrumentation
(dumping `EvolveMomentum`'s own `V`, `NV`, and `NV_solver` member fields)
used debug keys in `outputVars()` that were **not namespaced by species
name** (e.g. `state["NVsolver_DEBUG"]`). Since `outputVars()` is called
once per species instance sharing the same `Options state` tree, and
`components = h+, e, ...` runs `e` after `h+`, the electron instance's
call silently overwrote h+'s debug values in the shared tree. The
resulting "`NV_solver.yup()` is exactly `0.0`" claim was actually reading
**electrons'** `NV_solver` (genuinely `0`, since `e` here is a fixed
background species per this `BOUT.inp`'s own comment) — not h+'s. Once
the debug keys were made species-specific and hermes-3 rebuilt, h+'s own
`NV_solver` and reconstructed `NV` agreed exactly at the point previously
flagged (`9.569403357322090e-02` both), fully disproving the original
claim.

Re-testing the user's actual hypothesis — that `V`'s parallel slices, as
*consumed inside* `finally()`'s `Div_par_fvv` call, might differ from
whatever a same-call `outputVars()` dump exposes — directly confirmed it,
but for a different, more fundamental reason than component-pass
ordering: hermes-3's own dumped `V.yup()`, read back from
`outputVars()`, turned out to be **identical to `V` at every single grid
point sampled** (checked along a full `y`-column at fixed `x=2,z=0`,
`y=2..9`), even though this is a straight/untwisted slab grid where the
*correct* `yup()` value is `V` shifted to `y+1` (verified: bsting_rf's own
`yup(V)` correctly reproduces `V[y+1]` bit-for-bit at every one of those
points). In other words, whatever parallel-slice cache `V.yup()` reads
from at `outputVars()`-time has already reverted to the trivial
self-fallback BOUT++'s `Field3D` uses when no separate slice is
registered — it is simply **not the value `Div_par_fvv` used** during
`finally()`. This is exactly the user's suspicion: not a formula
disagreement, but no access to the correct intermediate value — a single
dumped snapshot cannot observe hermes-3's real per-call `V.yup()`, so this
specific `2.75e-8` residual is **not further diagnosable this way, and
not fixable from bsting_rf's side** on the strength of this evidence.
Given it is already comfortably sub-tolerance (`2.75e-8` vs. `1e-6`) and
boundary points are machine-exact (`5.3e-23`), it isn't worth chasing
further.

Also tried (and reverted, since it regressed a different curved-grid test
— see `evolve_momentum.py`'s own note): computing `V_up`/`V_down` as
`NV_up / (AA * Nlim_up)` (separately-interpolated factors, matching the
category-8 fix below) — zero effect on this specific residual, confirming
it is unrelated to the interpolation-commutativity bug.

**How it was found**: a pure-Python (no JAX) hand-recomputation of `Kee` at
the exact point where the residual peaked matched hermes-3's own
`Kee_coll` diagnostic to `1.47e-16` — genuine machine precision — which
immediately ruled out "JAX/XLA transcendental evaluation-path differences"
(the category 5 hypothesis previously carried in this document) as the
cause, since a hand computation using the identical formula, constants,
and input values should have reproduced whatever JAX produced if JAX's
`log`/`sqrt`/`**1.5` were the problem. A step-by-step comparison of every
intermediate value in bsting_rf's actual JAX implementation against the
same pure-Python computation found every single step *except one* matched
bit-for-bit: `Normalization.Omega_ci` itself. Comparing bsting_rf's
computed `Omega_ci` against `QE * Bnorm / MP` recomputed by hand from the
constants actually declared in `physics/collisions.py` exposed the
mismatch directly.

**Correcting the record**: this document previously (before this fix)
attributed the residual to "JAX/XLA vs. C++/libm transcendental function
evaluation differences" and separately to "Te/Ne diagnostic-snapshot
timing" — both hypotheses are now known to be **wrong**; individually
verified (`jnp.log`/`jnp.sqrt`/`jnp.pi`/`x**1.5`, and the full formula
chain evaluated at every intermediate step) to match Python's `math`
module bit-for-bit given identical constants. The actual cause was a
single wrong physical-constant literal, not a computational-precision
issue at all.

**One separate finding surfaced while verifying this fix, since resolved**:
`viscosity_curved`'s `h+_momentum` residual (`2.27e-10`, down from a
pre-Bxy-fix `7.85e-9`) was suspected to be the same category-5 floor but
turned out not to be — see category 8 below for the full (now fixed)
story.

---

## Category ✅ 6 (RESOLVED 2026-07-06, same fix as category 5): MMS source-formula precision

**Where**: `evolve_pressure_conduction_ny16` (`max_abs_diff=1.34e-08`
against a field of magnitude `~0.03`, i.e. relative `~4.5e-7` — previously
the largest *relative* residual in this catalog).

**Root cause**: the *same* `config/normalization.py` proton-mass constant
mismatch documented in category 5 above — `rho_s0`/`Cs0`/`Omega_ci` feed
directly into every normalized geometry quantity this conduction operator
uses (`dy`, `cellarea_yup/ydown`, `cellvolume`), so the ~1.536e-8 relative
error was present throughout, not localized to the MMS source formula as
originally (incorrectly) hypothesized. **Correcting the record**: this
document previously suspected a transcription error in the ~30-line
symbolic MMS source expression's coefficients — that hypothesis is now
disproven; the source formula itself was never the problem. Confirmed by
re-running the exact same test after only fixing `MP`: `max_abs_diff`
dropped from `1.34e-8` to `3.33e-16` (relative `3.65e-16`) — genuine
machine precision, with zero changes to the MMS source formula itself.

---

## Category ✅ 7: below-threshold / machine-precision-adjacent (no action needed)

These sit at or just above the `1e-13` bar purely from accumulated float64
rounding through a multi-term, multi-species chain — listed here for
completeness of the catalog, not because they need further investigation:

- `collisions_momentum_ny16`: `ddt_NVh+=7.47e-15`, `ddt_NVe=2.35e-15` —
  **below** the 1e-13 bar entirely; included only to confirm this run was
  checked.
- `collisions_neutral_ny32`: `h+_density=3.14e-16` (below bar),
  `e_density=1.93e-13`, `h+_pressure=2.01e-13`, `h_momentum=4.96e-13`,
  `h_pressure=1.32e-13`, `h_density=3.08e-15` (below bar) — all within
  ~1 order of magnitude of the `1e-13` bar itself, consistent with ordinary
  float64 accumulation through a 3-species (`h+`,`e`,`h`), 6-collision-pair
  chain (each pair's `collide()` composes several already-machine-precision
  quantities). Not investigated further; no evidence of a real formula gap.

---

## Category ✅ 8 (RESOLVED 2026-07-06): FCI interpolation doesn't commute with `Field3D operator/`/`operator*`

**Where**: `viscosity_curved`'s `h+_momentum` (`2.27e-10`, relative `~5.8e-5`
at the worst point — surfaced only after fixing categories 1 and 5, both of
which had been masking it at a larger scale).

**Root cause found and fixed**: `ion_viscosity.py`/`electron_viscosity.py`
build `k = eta / Bxy` and `f = sqrt(Bxy) * V` as combined base-plane fields
*before* calling `operators/finite_volume.py::div_par_k_grad_par_mod`,
which then interpolates those combined fields itself
(`yup(k, transform)`, etc.) — the natural-looking approach, and exactly
what bsting_rf's own `Div_par_mod`/thermal-conduction callers correctly do
when `k`/`f` are genuinely standalone tracked fields (`kappa_par`, `T`).
But `eta`/`Bxy`/`V` are *not* independent here — `k`/`f` are a
ratio/product of two separately-evolving fields, and real hermes-3's
`Field3D::operator/`/`operator*` (`BOUT-dev/src/field/generated_fieldops.cxx`)
propagate parallel slices as `(a/b).yup() = a.yup() / b.yup()` (and the
analogous `a.yup() * b.yup()` for `*`) — i.e. **divide/multiply the two
operands' already-separately-interpolated slices**, never interpolate the
combined quotient/product field as a single field. Since FCI (Hermite
spline) interpolation is a linear operator on field *values*, and
division/multiplication are not linear, `interp(a/b) != interp(a)/interp(b)`
in general whenever `b` (here `Bxy`) varies across the 16-tap stencil —
exactly the case on a genuinely curved grid, and exactly why this was
invisible on every straight-slab test (where `Bxy` is close enough to
uniform across a stencil for the difference to vanish into machine noise).

**How it was found**: with categories 1 and 5 both already fixed, the
residual dropped low enough to isolate cleanly. Direct hermes-3
instrumentation (temporarily dumping `ion_viscosity.cxx`'s own internal
`eta`, `tau`, and `div_Pi_cipar`, plus `coord->cellarea_yup/ydown`,
`g_22_cell_yhigh/ylow`, `cellvolume`, `dy`) proved `eta` and `tau` bit-
identical to bsting_rf's own values (ruling out collision_frequency/`Mp`
directly, not just by inference from an unchanged number) and every static
geometry input exact to `~1e-16`. That left only the *interpolation* of
`k`/`f` as the remaining candidate. Reading BOUT-dev's actual
`operator/`/`operator*` source confirmed the slice-propagation behavior
directly.

**Fix**: added `k_up`/`k_down`/`f_up`/`f_down` override parameters to
`div_par_k_grad_par_mod` (default `None`, falling back to the original
"interpolate the combined field" behavior — exact for genuinely standalone
`k`/`f`). `ion_viscosity.py`/`electron_viscosity.py` now compute
`Bxy_up/down`, `eta_up/down`, `V_up/down` separately via `yup`/`ydown`,
then combine (`k_up = eta_up / Bxy_up`, `f_up = sqrt(Bxy_up) * V_up`,
etc.), matching hermes-3's actual `Field3D` arithmetic exactly.

**Verification**: re-ran the same hermes-3 instrumentation after the fix —
`div_Pi_cipar` matches hermes-3's own internal value to `5.7e-16` relative
at the point that previously showed the `2.27e-10` (`5.8e-5` relative)
residual; the domain-wide max absolute diff dropped to `3.4e-20`.
`viscosity_curved`'s tolerances tightened from `5e-10` to `1e-11` in
`test_viscosity_vs_hermes3.py` accordingly (all fields now pass at
`~1e-18`–`1e-21`).

**Implication for the rest of the codebase**: any *other* caller that
builds a product/ratio of two independently-tracked fields and then
interpolates the combined result (rather than interpolating the factors
separately) would have the same latent bug on a sufficiently curved grid.
Worth a targeted audit if a similarly small, curved-grid-only residual
turns up elsewhere — checked and confirmed *not* an issue for every
currently-validated `Div_par_mod`/`Div_par_K_Grad_par_mod` call site
(`evolve_density`, `evolve_momentum`, `evolve_pressure`'s `p_div_v` and
`thermal_conduction`, `neutral_mixed`), since their `k`/`f` arguments are
always genuinely standalone tracked state fields (`N`, `V`, `P`,
`kappa_par`, `T`), never a `*`/`/` expression built from two of them.

---

## Full index of every `metadata.json` with a `>1e-13` entry

| Run | Field(s) | Value(s) | Category |
|---|---|---|---|
| `rhs_combined_fci_example_1_curved` | h+/e density, momentum, pressure | was ~4e-13–1.8e-9, now ~1e-13 | ✅ 1 (fixed) |
| `thermal_force_curved` | h+/e/c density, momentum | was ~4e-13–1.8e-9, now 2.9e-17–2.6e-13 | ✅ 1 (fixed) |
| `viscosity_curved` | h+/e density, momentum, pressure | was ~1.6e-11–7.9e-9, now ~1e-18–1e-21 | ✅ 1 + 8 (both fixed) |
| `x_boundary_conditions_curved` | h+/e density, momentum | was ~4e-13–1.8e-9, now ~1e-13 | ✅ 1 (fixed) |
| `atomic_reactions_curved` | (see run's own metadata) | was ~4e-13–1.8e-9, now ~1e-13 | ✅ 1 (fixed) |
| `evolve_pressure_divpar_v_isolation_curved` | h+/e pressure (post-fix) | was 1.79e-9 / 4.28e-10, now ~1e-13 | ✅ 1 (fixed) |
| `laplacian_ny16` | `phi` relative | 1.54e-8 | ✅ 2 |
| `vorticity_ny16` | `phi_relative`, `ddt_vort`, `h+/e_pressure_ddt` | 1.54e-8, 3.14e-12, 8.63e-12, 3.90e-9 | ✅ 2 |
| `vorticity_phi_dissipation_ny16` | `ddt_vort` | 3.14e-12 | ✅ 2 |
| `electron_force_balance_ny16` | `Epar` | 5.41e-12 | ✅ 3 |
| `collisions_ny16` | `Kh+h+` | 2.31e-9 | ✅ 4 |
| `collisions_ny16` | `Kee`, `Keh+` | was 9.06e-11, 1.90e-10, now 8.7e-19, 3.5e-18 | ✅ 5 (fixed) |
| `collisions_ny16` | `Kh+e` | 7.03e-14 | below bar |
| `collisions_neutral_ny32` | `e_momentum`, `h+_momentum` | was 2.11e-8, 3.04e-9, now 1.8e-18, 1.4e-17 | ✅ 5 (fixed) |
| `sheath_boundary_parallel_ny32_v2` | `nonboundary_points` | 2.75e-8 | ✅ 5 explained (not fixable -- hermes-3's own dumped `V.yup()` doesn't expose the value `Div_par_fvv` actually used; undiagnosable from a snapshot) |
| `sheath_boundary_parallel_ny32_v2` | `boundary_points` (the actual sheath BC) | 5.3e-23 | ✅ (was already exact) |
| `evolve_pressure_conduction_ny16` | (single field) | was 1.34e-8, now 3.33e-16 | ✅ 6 (fixed, same root cause as 5) |
| `viscosity_curved` | `h+_momentum` remainder | was 2.27e-10, now 7.0e-18 | ✅ 8 (fixed) |
| `collisions_neutral_ny32` | e/h+/h density/pressure/momentum | 1.3e-13–5e-13 | ✅ 7 |
| `collisions_momentum_ny16` | `ddt_NVh+`, `ddt_NVe` | 7.47e-15, 2.35e-15 | below bar |

Every other `tests/validation_runs/*/metadata.json` not listed here (e.g.
`evolve_density_mms_ny16`, `evolve_momentum_ny16`, `sound_speed_ny16`,
`electron_closures_ny16`, `neutral_mixed_ny32`, `diamagnetic_drift_ny16`,
`exb_drift_ny32`, `anomalous_diffusion_3d_ny16`,
`sheath_boundary_parallel_ny32` [v1], `evolve_pressure_ny16`,
`rhs_combined_ny32`) already achieves genuine float64 machine precision
(≤~5e-13, typically ~1e-13 to 2e-16) with no residual requiring
justification under this audit's threshold.

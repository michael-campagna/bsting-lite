# bsting_rf vs hermes-3 (BSTING) physics parity

**Numerical precision**: this file tracks physics *coverage* (what's ported).
For a catalog of every validation run's residual exceeding `1e-13` and its
root-cause justification, see `PRECISION_AUDIT.md`.

Running inventory of every physics component in hermes-3's `src/`, checked
against what bsting_rf actually ports and validates against a real hermes-3
run. Updated as components are added or investigated. This is the
authoritative "what's left" tracker — update it whenever a component's
status changes, don't let it drift out of sync with the code.

Status legend:
- ✅ **Ported** — implemented in bsting_rf and validated against a real
  hermes-3 run (see `tests/validation_runs/<name>/` for the exact
  config/precision achieved).
- 🟡 **Partial** — some of the component's scope is ported/validated;
  specifics noted.
- ❌ **Not ported** — no bsting_rf equivalent exists yet.
- ⏸️ **Deprioritized** — explicitly deferred by user decision (2026-07-05):
  alternative boundary-condition variants and alternative anomalous-
  diffusion variants are not worth porting unless something specific comes
  up that needs them; the FCI-relevant/default choice already has a real
  port.

## Core fluid equations

| hermes-3 component | Status | Notes |
|---|---|---|
| `evolve_density.cxx` | ✅ | `physics/evolve_density.py` |
| `evolve_momentum.cxx` | ✅ | `physics/evolve_momentum.py` |
| `evolve_pressure.cxx` | ✅ | `physics/evolve_pressure.py`; `thermal_conduction` accepted but not wired to a self-consistent `kappa_par` (see Collisions row) |
| `sound_speed.cxx` | ✅ | `physics/sound_speed.py` |
| `quasineutral.cxx` | ✅ | `physics/quasineutral.py` |
| `zero_current.cxx` | ✅ | `physics/zero_current.py` |
| `thermal_force.cxx` | ✅ | `physics/thermal_force.py`, wired into `physics/rhs.py` via `config.include_thermal_force`. Both pieces ported: electron-ion (`0.71 Z^2 n Grad_par(Te)`) and ion-ion (light/heavy trace-impurity pairs, `AA<4`/`AA>10`). Not used by any real FCI/stellarator example (its own header calls it "a quite crude approximation ... intended for initial development and testing", valid only for trace heavy ions) — ported anyway per the project's "include all the same physics" scope. Validated on the real curved `fci-example-1` grid, including a fake AA=12/Z=6 "carbon" species to exercise the ion-ion branch (`tests/validation_runs/thermal_force_curved`), momentum to ~1e-9–1e-12. |
| `evolve_energy.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative conservative variable* to evolve_pressure — evolves total energy `E = P + ½mnv²` instead of `P` directly (same physics, different integrated quantity, plus an `evolve_log` option to evolve `log(E)`). Only used in non-FCI 1D shock-tube validation tests (`tests/integrated/{sod-shock,toro-N}-energy`) — never in any FCI/stellarator example. Redundant with the already-ported `evolve_pressure.cxx` for this project's scope; deprioritize pending a specific need (e.g. if a future scenario is numerically stiffer in P than in E). |
| `evolve_tracedensity.cxx` | ⏸️ | Investigated (2026-07-06): density-only evolution for a trace/tracer species (own `Div_par_mod`-based transport + low-density diffusion options, structurally close to `evolve_density.cxx`, no momentum/pressure of its own — presumably paired with another species' velocity). Not used by any real FCI/stellarator example; deprioritize pending a specific need (e.g. adding a real trace impurity species). |
| `full_velocity.cxx` | ⏸️ | Investigated (2026-07-06): a 2D neutral-gas velocity model (`NeutralFullVelocity`, viscosity/bulk-viscosity/conduction on 2D `Nn2D`/`Pn2D`/`Vn2D` fields) — explicitly guarded by `#if not BOUT_USE_METRIC_3D` in its own source, i.e. **compiled out entirely** for any build with a 3D metric, which every real FCI mesh requires (nonzero `g13` etc.). Structurally incompatible with FCI, not just unused by examples — permanently out of scope for this project, not merely deprioritized. |
| `isothermal.cxx` | ⏸️ | Investigated (2026-07-06): trivial algebraic closure — sets a species' temperature to a fixed constant (`T = const`, `P = N*T`), structurally like `quasineutral.cxx`/`zero_current.cxx`. Only used in non-FCI tokamak/linear examples (`tokamak/isothermal`, `linear/annulus-isothermal-*`). Not used by any FCI/stellarator example, but cheap to port if ever needed (a handful of lines); deprioritize pending a specific need. |

## Transport (perpendicular/cross-field)

| hermes-3 component | Status | Notes |
|---|---|---|
| `anomalous_diffusion_3d.cxx` | ✅ | `physics/anomalous_diffusion_3d.py`, the real non-orthogonal (dagp_fv) FCI operator |
| `anomalous_diffusion.cxx` | ⏸️ | Older z-averaged variant; anomalous_diffusion_3d is the one every real FCI example uses |
| `anomalous_diffusion_nonorthog.cxx` | ⏸️ | Alternate variant |
| `classical_diffusion.cxx` | ❌ | Classical (not anomalous) cross-field transport, not investigated |
| `neutral_parallel_diffusion.cxx` | ❌ | Alternate/simpler neutral transport, not investigated |
| `solkit_neutral_parallel_diffusion.cxx` | ❌ | SOLKiT-style variant, not investigated |

## Neutrals

| hermes-3 component | Status | Notes |
|---|---|---|
| `neutral_mixed.cxx` | 🟡 | `physics/neutral_mixed.py` — "group-2 minimal": `neutral_conduction`, `neutral_viscosity`, `isMMS`-specific paths, `flux_limit`/`diffusion_limit`, `freeze_low_density`, low-density/low-T source terms, preconditioning all **not** ported. Core density+momentum+pressure+perp-diffusion+wall-BC physics validated to ~1e-14 (`tests/validation_runs/neutral_mixed_ny32`). |
| `neutral_boundary.cxx` | ⏸️ | Alternate neutral boundary condition |
| `recycling.cxx`, `recycling_fci.cxx` | 🟡 | `physics/recycling.py`, wired via `SpeciesConfig.recycle_multiplier`/`recycle_energy_eV` + `config.include_target_recycling` (needs `include_sheath_boundary_parallel=True`). **Target-recycling branch only**: `RecyclingFCI::transform()` in the real C++ never actually computes `sol_recycle`/`pfr_recycle`/`neutral_pump` (declared, diagnosed, but dead code) — and no real FCI/stellarator example uses this component at all (confirmed by grepping every `examples/{fci,stellarator}/*/BOUT.inp`); the only real FCI-mode reference, `tests/integrated/1D-sheathtest-recycling-fci`, itself only sets `target_recycle`. Validated exactly (`~0.0`) against hermes-3's own `S{to}_target_recycle`/`E{to}_target_recycle` diagnostic channels (`tests/validation_runs/recycling_target_ny32`), plus a combined check that it composes correctly with `sheath_boundary_parallel` in the same `rhs()` call. |

## Collisions & viscosity

| hermes-3 component | Status | Notes |
|---|---|---|
| `collisions.cxx` | ✅ | `physics/collisions.py` — all 6 pairs (e-e, e-i, i-i, e-n, i-n, n-n) ported and validated (`tests/validation_runs/collisions_ny16`, `collisions_neutral_ny32`). **Updated 2026-07-06**: `physics/rhs.py::_apply_collisions` now accumulates each species' `collision_frequency` (self-collisions for e-e/ion-ion/neutral-neutral, plus every cross pair's asymmetric `nu2_contribution` — `collide()` already computed this but it was previously discarded) — needed by `ion_viscosity`/`electron_viscosity` below. Still not fed into `evolve_pressure`'s `thermal_conduction` self-consistently. |
| `ion_viscosity.cxx` | 🟡 | `physics/ion_viscosity.py`, wired via `config.include_ion_viscosity`. Parallel-only scope (`perpendicular=false`, the real default) — the perpendicular stress-tensor piece needs a curvature vector (`bxcv`, a tokamak-equilibrium-grid field no real FCI/stellarator grid provides) plus a `DivJextra`/vorticity coupling and z-averaged (`DC()`) quantities that don't make sense for a genuinely 3D stellarator field; not ported. `eta_limit_alpha` flux limiter (default off) also not ported. Not used by any real FCI/stellarator example — ported anyway per "include all the same physics". Validated on the real curved `fci-example-1` grid (`tests/validation_runs/viscosity_curved`) to ~8e-9. |
| `electron_viscosity.cxx` | ✅ | `physics/electron_viscosity.py`, wired via `config.include_electron_viscosity`. Parallel-only (the whole component only has a parallel piece); `eta_limit_alpha` flux limiter (default off) not ported. Not used by any real FCI/stellarator example — ported anyway. Validated alongside `ion_viscosity.cxx` above, momentum to ~1.6e-11. |

## Drifts & potential — **current focus**

| hermes-3 component | Status | Notes |
|---|---|---|
| `diamagnetic_drift_fci.cxx` | ✅ | `physics/drifts.py::diamagnetic_drift_sources`, validated to machine precision (`tests/validation_runs/diamagnetic_drift_ny16`) |
| `diamagnetic_drift.cxx` (non-FCI) | ⏸️ | Tokamak-only variant, not relevant |
| ExB drift (built into evolve_density/momentum/pressure) | ✅ | `physics/drifts.py::exb_advection_term`/`exb_parallel_force`, validated both with a prescribed Phi (`tests/validation_runs/exb_drift_ny32`, via hermes-3's `adhoc_potential`) and self-consistently via vorticity (`tests/validation_runs/vorticity_ny16`) |
| `vorticity.cxx` — Laplacian invert (Vort → phi) | ✅ | `operators/laplacian.py`, validated to ~1.5e-8 relative (`tests/validation_runs/laplacian_ny16`) — the numerical engine |
| `vorticity.cxx` — own `ddt(Vort)` equation | ✅ | `physics/vorticity.py`, wired into `physics/rhs.py` via `config.include_vorticity`. Real defaults ported: diamagnetic (Arakawa-bracket form) + its species energy_source correction, ExB advection of Vort itself, parallel current from species momentum. Validated end-to-end through `build_rhs` to ~1e-9–1e-12 (`tests/validation_runs/vorticity_ny16`). `phi_dissipation` (default true) confirmed a genuine no-op for FCI meshes (`tests/validation_runs/vorticity_phi_dissipation_ny16`) — not implemented since it can't contribute. **Not ported** (real default-*off* numerical terms): viscosity, viscosity_par, hyper-viscosity, collisional_friction, vort_dissipation, phi_sheath_dissipation, damp_core_vorticity, split_n0, phi_boundary_relax, sheath_boundary (radial). Apar/Apar_flutter electromagnetic corrections also not ported — see `electromagnetic.cxx` row. |
| `polarisation_drift.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative*, non-Boussinesq polarisation-current treatment (its own `phi_pol` Laplacian solve, using real per-point mass density instead of vorticity's constant `average_atomic_mass` approximation). Only used in hermes-3's own tokamak examples (`blob2d-vpol`, `tcv-x21`, `tokamak/turbulence`) — all non-FCI (`type = identity`/`shifted`). Never used in any FCI/stellarator example. Recommend deprioritizing pending a specific need. |
| `relax_potential.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative numerical method* for the same Phi physics vorticity.cxx already solves directly — relaxes Phi via pseudo-time-stepping instead of a direct Laplacian invert each step (same `exb_advection`/`diamagnetic`/`diamagnetic_polarisation` options as vorticity.cxx, not new physics). Only used in one tokamak example (`tokamak/recycling-dthe-drifts`, non-FCI, `type = shifted`). Recommend deprioritizing — redundant with the already-validated direct invert unless that proves too stiff/expensive in practice (a performance concern, not a missing-physics one). |
| `electromagnetic.cxx` | ⏸️ | Investigated (2026-07-06): the Apar solve (magnetic flutter/induction) — genuinely new physics (a Helmholtz-type elliptic equation via BOUT-dev's "naulin" iterative solver, plus new Apar/Apar_flutter terms in evolve_density/momentum/vorticity, all already structurally gated behind `state["fields"].isSet("Apar")` in this port so they're inert until this lands). Only used in one tokamak example (`linear/annulus-isothermal-he-emag`, non-FCI, `type = identity`) — never in any FCI/stellarator example. Correcting an earlier mischaracterization ("permanently out of scope") to: real remaining work, but not evidenced as needed for the stellarator scope specifically, so recommend deprioritizing alongside the other two above pending a concrete need. |

**Real hermes-3 bug found**: `[vorticity] diagnose = true` crashes when `diamagnetic_bracketform = true` (the FCI default) — `outputVars()` unconditionally writes the `DivJdia` diagnostic whenever `diamagnetic = true`, but `DivJdia` is only ever allocated in the non-bracket-form (curvature-vector) branch. Worked around with `output_ddt = true` alone.
| `adhoc_potential.cxx` | N/A | Used only as a validation aid to get a real, non-solved Phi for testing ExB drift — not a real physics option users would choose |

## Boundary conditions

| hermes-3 component | Status | Notes |
|---|---|---|
| `sheath_boundary_parallel.cxx` | ✅ | `physics/sheath_boundary_parallel.py` — the FCI-native sheath BC (the **parallel**/y boundary) |
| `electron_force_balance.cxx` | ✅ | `physics/electron_force_balance.py` |
| `sheath_boundary.cxx`, `sheath_boundary_insulating.cxx`, `sheath_boundary_simple.cxx`, `sheath_closure.cxx` | ⏸️ | Non-FCI / alternate sheath models |
| `noflow_boundary.cxx` | ⏸️ | Alternate boundary condition |
| X-direction (radial/plasma-edge) boundary conditions — `dirichlet`/`dirichlet_o2`, `neumann`/`neumann_o2`, `bndry_core`/`bndry_all` on `Nh+`/`Ph+`/`NVh+` etc. | ✅ | **Found missing 2026-07-06** testing on a real curved grid, **ported same day**: `physics/boundary_x.py`, wired into `physics/rhs.py` via `SpeciesConfig.{density,momentum,pressure}_bc` (applied once per `rhs()` call, before any component reads N/NV/P — matching where BOUT++'s own Solver applies these, before the physics model runs). Scope: only `dirichlet`/`dirichlet_o2` (literal synonyms for `BoundaryDirichlet` in hermes-3's own `boundary_factory.cxx`) and `neumann`/`neumann_o2`/`neumann_O2` (synonyms for `BoundaryNeumann`) — confirmed by grepping every real `examples/{fci,stellarator}/*/BOUT.inp` that no real FCI/stellarator config ever uses anything else. Only `mxg=2` implemented. Validated directly against hermes-3's own guard-cell values (`tests/validation_runs/x_boundary_conditions_curved`, ~2e-16) and end-to-end through `build_rhs` (~1e-6–1e-9) on the real curved `fci-example-1` grid, using dirichlet_o2(1.0)-core / neumann-all — the actual `transport-emc3` boundary condition choice, not a workaround. |

## Atomic/molecular physics

| hermes-3 component | Status | Notes |
|---|---|---|
| `amjuel_hyd_ionisation.cxx` | ✅ | `physics/amjuel_hyd_ionisation.py` (+ shared machinery in `physics/amjuel_reaction.py`), wired via `config.include_ionisation`. Applies to every (neutral, ion) `SpeciesConfig` pair with matching `AA` (this project's "same isotope" proxy). Validated two ways on the real curved `fci-example-1` grid (`tests/validation_runs/atomic_reactions_curved`): each of the 4 output channels (particle/momentum/energy exchange, radiation loss) checked separately against hermes-3's own per-channel diagnostics (~1.5e-8 relative each), then the full assembled `ddt(N)/ddt(NV)/ddt(P)` checked end-to-end. |
| `amjuel_hyd_recombination.cxx` | ✅ | `physics/amjuel_hyd_recombination.py`, wired via `config.include_recombination`. Shares `electron_reaction` with ionisation (ion/atom roles swapped, `electron_heating=13.6` eV). Same validation approach and precision as ionisation above. |
| `hydrogen_charge_exchange.cxx` | 🟡 | `physics/hydrogen_charge_exchange.py`, wired via `config.include_charge_exchange`. **Same-isotope case only** (`h + h+ -> h+ + h`) — the cross-isotope case (`h + d+ -> h+ + d`) needs a second real ion/neutral species pair of a different isotope, which this project doesn't have. Validated against hermes-3's own `F`/`E`/`K` diagnostics (the same-isotope diagnostics don't separately expose the frictional-heating term, isolated by hand for the comparison) plus the full assembled ddt(). |
| `ionisation.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative*, older ionisation rate model (`UpdatedRadiatedPower`/H.Willett atomic rates) — redundant with the now-ported AMJUEL-based `amjuel_hyd_ionisation.cxx`. Deprioritize. |
| `solkit_hydrogen_charge_exchange.cxx` | ⏸️ | Investigated (2026-07-06): an alternative (SOL-KiT-style) charge-exchange rate coefficient — redundant with the now-ported AMJUEL-based `hydrogen_charge_exchange.cxx`. Deprioritize. |
| `adas_reaction.cxx`, `amjuel_helium.cxx` (+ `adas_carbon`/`adas_lithium`/`adas_neon`, not separately listed) | ❌ | ADAS/AMJUEL reaction-rate databases for **impurity** species (carbon, lithium, neon, helium) — not relevant to this project's pure-hydrogen (h/h+/e) scope; would only matter if impurity seeding/radiation is ever added. |
| `radiation.cxx` | ❌ | Base class for impurity radiated-power models (consumed by the ADAS components above) — hydrogen's own radiative losses are already included via `amjuel_hyd_ionisation`/`recombination`'s radiation coefficient tables. Not relevant without impurities. |
| `snb_conduction.cxx` | ❌ | Schurtz-Nicolai-Busquet nonlocal electron heat conduction — an alternative to `evolve_pressure`'s standard (Spitzer) `thermal_conduction`, which itself isn't self-consistently wired yet (needs `collision_frequency`, now available — see Collisions & viscosity row). Not investigated further; a more advanced feature than the standard conduction path. |

Core hydrogen ionisation/recombination/charge-exchange physics (the part
relevant to a pure hydrogen plasma) is now ported. What remains
(alternative rate models, impurity-species reaction/radiation physics,
nonlocal heat conduction) depends on whether impurity seeding or
edge/divertor-detachment-style physics is ever brought into scope.

## Controllers / misc — not core physics

| hermes-3 component | Status | Notes |
|---|---|---|
| `detachment_controller.cxx`, `temperature_feedback.cxx`, `upstream_density_feedback.cxx` | ❌ | Feedback controllers for specific experiment scenarios, not fundamental physics |
| `fixed_fraction_ions.cxx` | ❌ | Simplified multi-ion-species model |
| `kmodel.cxx`, `binormal_stpm.cxx` | ❌ | Not yet investigated, purpose unclear |

## Infrastructure (not physics, no port needed as separate items)

`component.cxx`, `component_scheduler.cxx` — logic replicated directly in
`physics/rhs.py`'s fixed two-pass composition (see its module docstring).
`recalculate_metric.cxx`, `transform.cxx`, `yboundary_regions.cxx`,
`fci_gridcheck.cxx` — superseded by bsting_rf's own from-scratch
`grid/geometry.py` and `fci/transform.py`.

## Current priority order (per user direction, 2026-07-05; updated 2026-07-06)

**"Drifts and potential" is now closed out**: vorticity's `ddt(Vort)`
equation is done; `polarisation_drift.cxx`/`relax_potential.cxx`/
`electromagnetic.cxx` investigated and explicitly deprioritized (⏸️) per
user decision (2026-07-06) — none are exercised by any real FCI/stellarator
example in hermes-3, only tokamak ones.

**X-direction boundary conditions are now closed out** (found missing and
ported same day, 2026-07-06): `physics/boundary_x.py`
(`dirichlet`/`dirichlet_o2`, `neumann`/`neumann_o2`), wired into
`physics/rhs.py` via `SpeciesConfig.{density,momentum,pressure}_bc`,
validated against hermes-3's own guard-cell values and end-to-end through
`build_rhs` on the real curved `fci-example-1` grid
(`tests/validation_runs/x_boundary_conditions_curved`). Only the two
operators any real FCI/stellarator example actually uses are ported (see
the Boundary conditions table) — other BOUT-dev boundary operators
(`robin`, `constgradient`, `zerolaplace`, `free_o3`, ...) remain ⏸️
deprioritized alongside the other alternative-boundary-condition variants.

**Core fluid equations category is now fully investigated/closed out**
(2026-07-06): `thermal_force.cxx` ported and validated (see table above and
Change log); `evolve_energy.cxx`/`evolve_tracedensity.cxx`/
`full_velocity.cxx`/`isothermal.cxx` investigated and deprioritized (⏸️) —
none used by any real FCI/stellarator example, and `full_velocity.cxx` is
structurally incompatible with FCI (compiled out under `BOUT_USE_METRIC_3D`).

**Braginskii viscosity is now closed out** (2026-07-06): `ion_viscosity.cxx`
(🟡, parallel-only — `perpendicular=true` needs a curvature vector no real
FCI/stellarator grid provides plus a vorticity/`DivJextra` coupling, not
ported) and `electron_viscosity.cxx` (✅, whole component is parallel-only)
both ported and validated on the real curved grid
(`tests/validation_runs/viscosity_curved`). This also completed
`collisions.cxx`'s `collision_frequency` accumulation (self-collisions +
asymmetric cross-pair contributions), previously computed but discarded.

**Core hydrogen atomic physics is now ported** (2026-07-06):
`amjuel_hyd_ionisation.cxx` (✅), `amjuel_hyd_recombination.cxx` (✅), and
`hydrogen_charge_exchange.cxx` (🟡, same-isotope only) — see the Atomic/
molecular physics table above.

**Target recycling is now ported** (2026-07-06): `recycling_fci.cxx`'s
target-recycling branch (🟡 — see the Neutrals table above for what's out
of scope and why: `sol_recycle`/`pfr_recycle`/`neutral_pump` are dead code
in the real C++, and no real FCI/stellarator example uses this component
at all).

**Next up (not yet started, pick up here)**: choose the next tier from the
remaining ❌ rows above. Candidates:
1. Impurity-species reaction/radiation physics (`adas_reaction`,
   `amjuel_helium`, `radiation`, the `adas_{carbon,lithium,neon}`
   components) — only relevant if impurity seeding is ever brought into
   scope.
2. `classical_diffusion.cxx`, `neutral_parallel_diffusion.cxx`,
   `solkit_neutral_parallel_diffusion.cxx` — alternate/simpler transport
   variants, not yet investigated.

**Testing methodology, going forward (per user direction, 2026-07-05 and
2026-07-06)**: (1) prefer a real non-orthogonal grid (e.g. `fci-example-1`'s
W7-X grid) over a flat straight-slab MMS grid for new validation runs where
practical — straight slabs still have a role for isolating one term in
isolation, but should not be the sole evidence for a component's
correctness (see Change log entries above for what this already caught);
(2) for components with multiple internal channels/terms (e.g. the atomic
reactions' particle/momentum/energy/radiation channels), validate each
channel SEPARATELY against hermes-3's own per-channel diagnostics before
checking the full assembled `ddt()` — this isolates a bug in one channel or
in the shared evolve_* baseline from masquerading as a bug somewhere else
(see the atomic-reactions Change log entry for a concrete case where a
degenerate test profile made two channels spuriously validate as "correct"
by both being near-zero).

Alternative boundary conditions and alternative anomalous-diffusion
variants remain explicitly deprioritized (⏸️) until a specific need arises.

## Change log

- **2026-07-06 (target recycling)**: per user direction, ported
  `recycling_fci.cxx`'s target-recycling branch only -- see the Neutrals
  table above for why the `sol_recycle`/`pfr_recycle`/`neutral_pump`
  branches are out of scope (dead code in the real C++; also unused by any
  real FCI/stellarator example). `physics/recycling.py::
  target_recycling_source` directly reuses `_apply_sheath_boundary`'s
  `ion_boundary_values` output (`Nlim_up/down_bndry`, `V_up/down_bndry`)
  as the sheath-consistent "next" density/velocity recycling needs at each
  ion's own parallel-boundary points -- confirmed from source that this is
  exactly what real hermes-3 does too (`sheath_boundary_parallel.cxx`
  calls `setBoundary(species["density"/"velocity"], ...)`, and
  `recycling_fci.cxx` runs after it in the same `rhs()` call's `transform()`
  pass, reading those same values back via `pnt.ynext()`). Wired into
  `physics/rhs.py` via `SpeciesConfig.recycle_multiplier`/
  `recycle_energy_eV` (set on the ion) + `config.include_target_recycling`,
  applied to every (neutral, ion) pair with matching AA (same convention
  as ionisation/recombination/charge_exchange). Validated exactly
  (`~0.0`) against hermes-3's own `S{to}_target_recycle`/
  `E{to}_target_recycle` diagnostic channels on a new run extending
  `sheath_boundary_parallel_ny32_v2` with a third, `disable_ddt`-pinned
  neutral species (`tests/validation_runs/recycling_target_ny32`), plus a
  combined check that adding recycling doesn't disturb the already-exact
  sheath momentum equation. Deliberately does not compare hermes-3's own
  `ddt(Nh)`/`ddt(Ph)` -- confirmed from source
  (`evolve_density.cxx`/`evolve_pressure.cxx`) that a `disable_ddt`
  species has its `ddt()` forced to exactly `0.0` *after* the real physics
  computation, so the dump reflects a solver-level override, not the
  actual recycling-inclusive derivative bsting_rf (no `disable_ddt`
  concept) correctly returns -- the per-channel diagnostic comparison is
  unaffected by this and is the primary validation.

- **2026-07-06 (sheath_boundary_parallel_ny32_v2's non-boundary floor
  explained, not fixable)**: per user direction, root-caused the last
  open item from `PRECISION_AUDIT.md`: `2.75e-8` at non-boundary points
  (the sheath BC formula itself is exact, `~5.3e-23`). An initial
  instrumentation attempt (dumping `EvolveMomentum`'s own
  `V`/`NV`/`NV_solver` members) wrongly concluded hermes-3's real
  `V.yup()` is built from a pre-reconstruction `NV_solver` that's `0.0`
  for h+ — this was a bug in the debugging itself (unnamespaced debug
  keys in `outputVars()` let the electron species instance overwrite h+'s
  values in the shared `Options state` tree). After fixing the
  instrumentation to be species-namespaced, h+'s own `NV_solver` and
  reconstructed `NV` agreed exactly at that point, disproving the
  original claim. Re-testing directly against the user's question ("is
  the problem that you don't have access to the correct thing to pass
  into your function?") found the real explanation: hermes-3's own
  dumped `V.yup()` was identical to `V` at *every* point sampled along a
  y-column, even on this straight/untwisted slab grid where the correct
  `yup()` value is `V` shifted to `y+1` (bsting_rf's own `yup(V)`
  correctly reproduces that shift bit-for-bit at every point checked).
  So whatever parallel-slice cache `V.yup()` reads from at
  `outputVars()`-time has already reverted to BOUT++'s `Field3D` trivial
  self-fallback — it simply isn't the value `Div_par_fvv` used inside
  `finally()`. Confirmed: not a formula disagreement, but no access to
  the correct intermediate value from a single dumped snapshot — **not
  further diagnosable this way, and not a bsting_rf-fixable
  discrepancy**. A separate fix attempt (interpolating `NV`/`Nlim`
  separately before dividing, matching the `ion_viscosity` fix below) had
  zero effect on this residual and regressed `x_boundary_conditions_curved`
  (`~1e-13` → `~5.8e-8`), so it was reverted — see `evolve_momentum.py`'s
  own note and `PRECISION_AUDIT.md` category 5.

- **2026-07-06 (ion/electron viscosity's curved-grid residual root-caused
  and fixed)**: per user direction, found and fixed a third precision
  bug, surfaced only after the two below it were fixed:
  `viscosity_curved`'s `h+_momentum` residual (`2.27e-10`). Root cause:
  BOUT-dev's `Field3D::operator/`/`operator*` propagate parallel slices as
  `(a/b).yup() = a.yup() / b.yup()` (dividing/multiplying the operands'
  *separately interpolated* slices), not by interpolating the combined
  quotient/product field — but `ion_viscosity.py`/`electron_viscosity.py`
  were doing the latter (`k = eta/Bxy`, `f = sqrt(Bxy)*V`, interpolated as
  single combined fields). FCI interpolation doesn't commute with
  division/multiplication on a curved grid, so this is a real, if small,
  formula mismatch. Found via direct hermes-3 instrumentation (dumping
  `eta`/`tau`/`div_Pi_cipar` plus the operator's own geometry inputs),
  which proved `eta`/`tau`/geometry all bit-identical, isolating the bug
  to the interpolation step itself. Fixed by adding
  `k_up`/`k_down`/`f_up`/`f_down` override parameters to
  `operators/finite_volume.py::div_par_k_grad_par_mod` and computing them
  as separately-interpolated factors in both viscosity modules — see
  `PRECISION_AUDIT.md` category 8. Result: genuine machine precision
  (`~1e-18`–`1e-21`, down from `2.27e-10`); `test_viscosity_vs_hermes3.py`
  tolerances tightened from `5e-10` to `1e-11`.

- **2026-07-06 (curved-grid ~1e-9 floor root-caused and fixed)**: per user
  direction, found and fixed the root cause of the pervasive ~1e-9 `ddt()`
  floor seen across every real curved-grid validation run (previously
  tracked as an open item in `PRECISION_AUDIT.md`). `hermes-3.cxx`
  explicitly reapplies `coord->Bxy.applyBoundary("neumann_o2")` to `Bxy`'s
  x guard cells every run, but bsting_rf was trusting the grid file's own
  (Zoidberg-written) `Bxy` guard cells unconditionally — confirmed these
  differ by up to `0.046` (not a rounding-level difference) on the real
  curved grid. Since `Bxy`'s x guard cells feed `cellarea_yup/ydown` (via
  `By_cell_yhigh/ylow`, which uses `Bxy.yup()/ydown()`), every flux
  computation whose FCI stencil reached an x guard cell silently used a
  wrong cell-face area. Found by, with explicit user sign-off, temporarily
  instrumenting hermes-3's C++ (`evolve_density.cxx`/`evolve_momentum.cxx`)
  to dump `N.yup()`/`ydown()`/`V.yup()`/`ydown()` directly and compare
  against bsting_rf's own computation on identical input — this proved
  `N`/`V`'s interpolation matches to `6.7e-16` even at guard-touching
  points, isolating the bug to `Bxy` specifically once N/V were cleared.
  hermes-3/BOUT-dev sources were restored to their original state
  (`git diff` clean) and recompiled afterward — see
  `PRECISION_AUDIT.md`'s category 1 for the full investigation, including
  eight other hypotheses individually re-derived from source and ruled out
  first. **Fix**: `grid/geometry.py::_bxy_with_x_boundary` reapplies
  `neumann_o2(0.0)` to `Bxy` (gated to `mxg == 2`, this project's only real
  guard width). **Result**: every affected curved-grid run now matches
  hermes-3 to genuine machine precision (`2.9e-17`–`2.6e-13`, down from the
  `4.3e-13`–`1.8e-9` floor) — tolerances tightened from `1e-8` to `1e-11`
  in `test_thermal_force_vs_hermes3.py`, `test_boundary_x_vs_hermes3.py`,
  `test_rhs_vs_hermes3_curved_grid.py` accordingly.
  Also found and fixed, along the way, a genuine (if numerically inert on
  every grid checked so far) off-by-one in `fci/transform.py`'s upper
  x-boundary clamp (`corner >= hi` should be `corner >= xend`, one cell
  lower, matching BOUT-dev's own `hermite_spline_xz.cxx` check exactly).

- **2026-07-06 (atomic/molecular physics: hydrogen ionisation,
  recombination, charge exchange)**: per user direction, ported the core
  hydrogen atomic-reaction physics: `physics/amjuel_reaction.py` (shared
  double log-polynomial rate-fit evaluation + electron-driven reaction
  bookkeeping, `AmjuelReaction::{evaluate,electron_reaction}`),
  `physics/amjuel_hyd_ionisation.py`, `physics/amjuel_hyd_recombination.py`
  (both thin wrappers over the shared machinery plus their own AMJUEL
  coefficient tables), and `physics/hydrogen_charge_exchange.py`
  (same-isotope case only — a genuinely separate, non-electron-driven rate
  law). Wired into `physics/rhs.py` via `config.include_{ionisation,
  recombination,charge_exchange}`, applied to every `(neutral, ion)`
  `SpeciesConfig` pair with matching `AA`. None of these components are
  used by any real FCI/stellarator example in hermes-3 — ported anyway per
  the project's "include all the same physics" scope.

  Followed an explicit user methodology directive: validate each
  component's individual output channels separately against hermes-3's own
  per-channel diagnostics (every one of these components already exposes
  `S`/`F`/`E`/`R`- or `F`/`E`/`K`-style diagnostics precisely because
  hermes-3 itself decomposes them this way) *before* checking the full
  assembled `ddt()`, so a bug in one channel or in the pre-existing
  evolve_* baseline precision floor can't be conflated with a bug
  elsewhere. This caught a real methodological trap during development,
  not a port bug: the first charge-exchange test config gave "h" the same
  profile shape as "h+" just rescaled by a constant, making their
  velocities and temperatures nearly degenerate — this made the momentum/
  energy transfer channels (which depend on the *difference* between the
  two species) spuriously validate near-zero (~1e-22, pure floating noise)
  against an equally near-zero hermes-3 reference, while the rate-
  coefficient channel (depends on the *sum*) validated fine regardless,
  masking that the difference-dependent channels weren't actually being
  tested at all. Fixed by using genuinely independent profile shapes.
  Final precision: every isolated channel ~1.5e-8 relative; the full
  combined `ddt(N)/ddt(NV)/ddt(P)` for h/h+/e together matches the same
  pre-existing baseline floor seen throughout this grid's other validation
  runs (`tests/validation_runs/atomic_reactions_curved`).

- **2026-07-06 (Braginskii viscosity)**: per user direction,
  `physics/electron_viscosity.py` and `physics/ion_viscosity.py` ported
  (parallel-only scope — see the Collisions & viscosity table above for
  what's excluded and why) and wired into `physics/rhs.py` via
  `config.include_{electron,ion}_viscosity`. Required first completing a
  real gap: `_apply_collisions` computed each collision pair's frequency
  but never accumulated it into a per-species `collision_frequency` (both
  viscosity components need `tau = 1/collision_frequency`) — added
  self-collision terms (e-e, ion-ion, neutral-neutral, previously entirely
  absent) and wired up `collide()`'s already-computed but previously
  discarded `nu2_contribution` (the asymmetric `m_a n_a nu_ab = m_b n_b
  nu_ba` cross-pair term) for every pair type. Validated together on the
  real curved `fci-example-1` grid
  (`tests/validation_runs/viscosity_curved`): momentum (what viscosity
  contributes to) matches to ~1.6e-11–7.8e-9, density/pressure to ~1e-9.

- **2026-07-06 (parallel-metric root cause fixed)**: per user direction,
  root-caused the ~6e-6/1.2e-6 `ddt(P)` residual left open by the
  thermal_force entry below. Isolated it (via a `p_div_v=false` hermes-3
  run, whose alternate formula avoids the single-argument `Div_par(V)`
  entirely and matched to ~3e-9/7e-10) to
  `operators/parallel.py::div_par_single`: it computed `g_22`/`J` *at the
  field-line landing point* by FCI-interpolating the base-plane `g_22`/`J`
  fields, but real hermes-3 never does this — confirmed from BOUT-dev's
  `fci.cxx::load_parallel_metric_components`, whose own comment states
  parallel metric slices "must NOT be calculated by interpolation ...
  Instead, these yup/ydown fields are calculated by mapping coordinate
  points, and calculating metrics on the mapped points" — i.e. read
  directly from the grid file's own `forward_`/`backward_
  {g11,g13,g22,g33,g_11,g_13,g_22,g_33}` fields (the metric Zoidberg itself
  computed at the landing point), not interpolated from the base plane.
  On a shear-free straight slab `g_22` barely varies along `y`, so the two
  methods coincidentally agreed; on a real curved grid they diverge
  measurably. Fixed: `grid/gridfile.py::load_parallel_metric_fields` reads
  the forward/backward metric fields (all-or-nothing); `grid/geometry.py`
  exposes them as `Geometry.g_22_up/down`/`J_up/down`; `evolve_pressure.py`
  and `finite_volume.py::build_fv_geometry` now prefer these over
  FCI-interpolating the base-plane fields themselves, falling back to that
  interpolation only when a grid file lacks the forward/backward metric
  (see `tests/validation_runs/evolve_pressure_divpar_v_isolation_curved`).
  Result: pressure now matches to machine precision (~1.8e-9/~4.3e-10) on
  every affected curved-grid run; tolerances tightened from 1e-5 to 1e-8
  throughout. (Also fixed an unrelated segfault surfaced while adding this:
  `grid/gridfile.py::load_raw_grid` was opening 2-3 concurrent nested
  `xr.open_dataset` handles onto the same file; now sequential.)
  **Follow-up same day**: trusting the forward/backward metric
  unconditionally regressed several straight-slab parity tests (this
  project's own synthetic MMS test grids, generated via
  `scripts/gen_test_grid.py`'s Zoidberg wrapper, not zoidberg-w7x, turn out
  to carry `forward_g_11`/etc. values that don't reproduce previously
  machine-precision results when trusted — one grid's `forward_g_11` is
  *exactly* 4x its own base `g_11` everywhere, clean but wrong; another's
  is off by ~44x with no clean pattern; root cause in that grid-generation
  path not pinned down). Rather than a fragile numeric tolerance on the
  metric values, `load_parallel_metric_fields` now gates on a physically
  meaningful property instead: every straight-slab grid checked has
  `g_13 == 0` exactly (purely orthogonal, no real shear for a landing-point
  metric to meaningfully differ over), while the one real curved grid
  checked has `g_13` nonzero everywhere — only trust the forward/backward
  metric when the grid is genuinely non-orthogonal. Also applied the same
  `g_22_up`/`J_up` fix to `physics/vorticity.py::parallel_current_vort_source`,
  which had the identical pattern. All 54 tests pass with this refinement.

- **2026-07-06 (thermal_force + core fluid equations investigated)**: per
  user direction, investigated every remaining "not investigated" row in
  the Core fluid equations category and ported `thermal_force.cxx`.
  `physics/thermal_force.py` implements both pieces (electron-ion:
  `0.71 Z^2 n Grad_par(Te)`; ion-ion: Stangeby's light/heavy trace-impurity
  coefficient, `AA<4`/`AA>10`), wired into `physics/rhs.py` via
  `config.include_thermal_force`. Validated on the real curved
  `fci-example-1` grid using a fake AA=12/Z=6 "carbon" species (not
  otherwise used anywhere in this project) specifically to exercise the
  ion-ion branch alongside h+/e's electron-ion branch in the same run
  (`tests/validation_runs/thermal_force_curved`) — momentum (the field
  thermal_force actually contributes to) matches to ~1e-9–1e-12 for all
  three species. `evolve_energy.cxx`, `evolve_tracedensity.cxx`,
  `full_velocity.cxx`, `isothermal.cxx` investigated and deprioritized (⏸️)
  — none used by any real FCI/stellarator example; `full_velocity.cxx` is
  structurally incompatible with FCI (compiled out under
  `BOUT_USE_METRIC_3D`, which every real FCI mesh needs for its 3D metric).
  **Correction to `rhs_combined_fci_example_1_curved`'s metadata**: its
  "remaining_residual" note wrongly attributed a ~6e-6/1.2e-6 pressure
  residual to collisions' transcendental-function evaluation differences —
  `thermal_force_curved` (no collisions component at all) shows the
  identical residual, so that explanation is wrong and retracted; the real
  cause is somewhere in `evolve_pressure`'s `p_div_v`/`Div_par(V)`
  work-done term on this specific curved grid (not yet further
  root-caused; non-uniform `dy` was ruled out). Harmless — well within
  tolerance, doesn't affect momentum/density.

- **2026-07-06 (x-direction boundary conditions)**: per user direction,
  ported the gap found earlier the same day (see the validation-methodology
  entry below): `physics/boundary_x.py` implements `BoundaryDirichlet`/
  `BoundaryNeumann`'s `CELL_CENTRE` formulas from BOUT-dev's
  `boundary_standard.cxx` (transcribed directly, not re-derived), wired
  into `physics/rhs.py::build_rhs` via new `SpeciesConfig.{density,
  momentum,pressure}_bc` fields (each `(inner, outer)` or `None` to leave
  that field's x guard cells untouched — every existing test defaults to
  `None`, so this is fully additive, no regressions). Applied once per
  `rhs()` call before any component reads N/NV/P, matching where BOUT++'s
  own `Solver` sets these on its state fields (before the physics model
  ever runs), not inside `evolve_density`/etc. themselves. Validated two
  ways on the real curved `fci-example-1` grid, using the actual
  `transport-emc3` boundary choice (`dirichlet_o2(1.0)` core /
  `neumann` all) rather than the earlier `neumann`-everywhere workaround:
  (1) `apply_x_boundary`'s guard-cell output matches hermes-3's own dumped
  guard cells to ~2e-16 (float64 machine precision), and (2) the full
  `build_rhs` pipeline matches hermes-3's real `ddt()` to ~1e-6–1e-9 using
  the *full* interior mask (previously needed one extra excluded layer near
  the x edge as a workaround). Scope: only `dirichlet`/`dirichlet_o2` and
  `neumann`/`neumann_o2`/`neumann_O2` — confirmed the only two boundary
  operators any real FCI/stellarator example uses; both pairs are literal
  synonyms for the same two classes in hermes-3's own
  `boundary_factory.cxx`. Only `mxg == 2` implemented (this project's only
  guard width so far).

- **2026-07-06 (validation methodology overhaul)**: User correctly rejected
  the earlier "chord-approximated g_22" and "geometry-precision floor"
  explanations for every non-machine-precision parity result — investigated
  each from scratch instead of assuming the prior write-up was right. Two
  real, previously-misdiagnosed bugs found and fixed:
  1. **`physics/rhs.py::_finally_pass`**: whenever a run has no
     `sound_speed` component, hermes-3's `evolve_{density,momentum,
     pressure}.cxx` all fall back to a **per-species** `fastest_wave =
     sqrt(T / AA)` (own temperature/mass), not zero. bsting_rf was passing
     `wave_speed=0` in that case, silently dropping `Div_par_fvv`/
     `Div_par_mod`'s numerical-dissipation term. This — not geometry — was
     the entire source of `evolve_momentum_ny16`'s long-standing ~5.2e-6
     residual; fixed, now 4.0e-13 (machine precision). Every other
     no-sound-speed parity test tightened to ~1e-9 accordingly
     (`test_rhs_vs_hermes3.py`, `test_exb_drift_vs_hermes3.py`,
     `test_collisions_neutral_vs_hermes3.py`, `test_vorticity_vs_hermes3.py`).
  2. **`tests/parity/test_evolve_density_vs_hermes3.py`**: this test read
     hermes-3's own `SNh+` diagnostic as the density source, but `SNh+` is
     *exactly zero* in that dump (only populated when `tracking` is
     enabled) — exactly the same pitfall `SNVh+` already had in the
     momentum MMS test, just never revisited here. The test was silently
     comparing against a run missing its entire manufactured source term.
     Found by decomposing the ~2.24e-5 residual: it was *exactly*
     `-2.2847e-5 * cos(y_cell)` at every point — the literal, un-added
     `[Nh+] source` term from the BOUT.inp, not a numerical-precision
     effect at all. Fixed the same way as momentum's MMS source (evaluate
     the literal formula at cell-centre y); now 1.7e-13.

  Also acted on the user's second directive — stop validating exclusively
  on flat/orthogonal straight-slab MMS grids — by running `build_rhs`
  end-to-end against hermes-3's own `tests/integrated/fci-example-1`
  (zoidberg-w7x `W7-X_smooth.nc`, real curved geometry, nonzero `g13`) for
  the first time (`rhs_combined_fci_example_1_curved`). This surfaced one
  more real, previously-invisible port bug and one real coverage gap:
  3. **`fci/transform.py::_corner_and_fraction`**: the x-domain-boundary
     flag was computed from the *floored* corner index
     (`floor(t_prime) >= hi`) rather than the raw `t_prime` value, unlike
     hermes-3's own `fci.cxx` (`xt_prime[i] < xstart or xt_prime[i] >
     xend`, checked on the unfloored value). Every straight-slab grid used
     until now never had a field line leave the domain in x at all, so
     this was invisible; on the curved grid, ~5% of interior points were
     wrongly treated as ordinary FCI-interpolation points instead of real
     sheath/wall boundary crossings. Fixed.
  4. **New gap found, not yet ported**: x-direction (radial/plasma-edge)
     boundary conditions on evolved fields — see the new row in the
     Boundary conditions table. On a real curved grid, FCI's stencil for
     interior points can reach into x guard cells (field lines shear
     across x); with BOUT++'s `dirichlet(0)` default there, N=0 in a guard
     cell propagated NaN/huge values into interior `ddt()` through that
     stencil (an initial, alarming ~40-unit-scale mismatch that turned out
     to be this, not a physics bug). Worked around for validation purposes
     with `bndry_all = neumann` (matching `transport-emc3`'s own real
     config); the underlying feature itself remains unported.

  With both real fixes applied and boundary conditions set sensibly,
  `build_rhs` (density/momentum/pressure + collisions +
  sheath_boundary_parallel + electron_force_balance) matches hermes-3 on
  this real non-orthogonal grid to ~1e-6–1e-9
  (`tests/validation_runs/rhs_combined_fci_example_1_curved/metadata.json`)
  — also newly confirming the metric-trust policy (below) gives the exact
  same answer as hermes-3's own `calcCovariant()` fallback on a real grid,
  not just synthetic ones. Every future validation run should prefer a
  non-orthogonal grid over a straight slab where practical; straight slabs
  remain useful for isolating single terms (e.g. turning off curvature
  cross-terms deliberately) but must not be the *only* evidence for a
  component's correctness.

- **2026-07-06 (later)**: `grid/geometry.py::build_geometry` now trusts a
  grid file's own metric tensor (`g11/g13/g22/g33/g_11/g_13/g_22/g_33`)
  directly whenever all eight are present (`grid/gridfile.py::
  load_grid_metric_fields`), falling back to the from-scratch R/Z-embedding
  recomputation only when they're not — matching how `Bxy`/`dagp_fv_*` are
  already trusted. Applies automatically everywhere (`RawGrid` carries the
  loaded metric; no call-site changes needed). **Correction to an earlier
  claim**: on every grid this project's test suite actually uses (straight
  slabs), the self-computed metric turned out to already be bit-identical
  to Zoidberg's own — confirmed by direct diffing, not assumed — so this
  change measurably improves *nothing* in the existing validated precision
  numbers; the earlier explanation attributing evolve_momentum's ~5e-6
  floor to chord-approximated `g_22` was wrong. (**Further correction,
  same day**: the follow-up guess in this same entry — that the floor came
  from the MMS test's hand-derived analytic source formula — was *also*
  wrong; the real cause, found by actually testing it rather than guessing
  again, was the missing per-species `fastest_wave` fallback documented in
  the entry above this one.) The real justification for this metric-trust
  change: on a genuine curved production grid (`helios_test_4`), the
  self-computed metric disagreed with Zoidberg's own by up to ~4% in
  `g_22` and >100% in `g_11` — a real, substantial liability invisible on
  flat test grids. (Later cross-checked directly on `fci-example-1`'s real
  W7-X grid too: file-trusted and calcCovariant-inverted values agree to
  ~1e-13 relative there as well.)
- **2026-07-06**: vorticity's own `ddt(Vort)` equation ported and validated
  (diamagnetic bracket term + species energy_source correction, ExB
  advection of Vort, parallel current); ExB drift upgraded from
  prescribed-Phi-only to self-consistent. `polarisation_drift.cxx`,
  `relax_potential.cxx`, `electromagnetic.cxx` remain to investigate.
- **2026-07-05**: initial inventory created; collisions' neutral branches
  (electron-neutral/ion-neutral/neutral-neutral) completed; Laplacian
  invert (`operators/laplacian.py`) implemented and validated, unblocking
  vorticity work.

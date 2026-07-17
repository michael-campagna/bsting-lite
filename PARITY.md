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
| `evolve_density.cxx` | 🟡 | `physics/evolve_density.py`. `[N{name}] source=` (prescribed particle source, evolve_density.cxx:126-132) wired task #137 (2026-07-16) — `config/loader.py::_build_species_config` reads it, normalizes by `Nnorm*Omega_ci`, stores on `SpeciesConfig.density_source`; `physics/rhs.py::_build_working_species` seeds `working[name]["density_source"]` from it instead of a bare `0.0` (every other physics term's own contribution still adds on top). Previously silently dropped (`UnusedOptionWarning`, not a documented simplification) — real bug, not a design choice, found while diagnosing why a real Helios G1600 run's density/pressure sources had no effect. `low_n_diffuse_perp` (evolve_density.cxx:50,319 — cross-field diffusion at low density) remains genuinely unported, still silently ignored by the loader; a real, if usually minor at typical densities, gap. |
| `evolve_momentum.cxx` | 🟡 | `physics/evolve_momentum.py`. No `source=` option in the real C++ (confirmed from source) so nothing to wire there. `low_n_diffuse_perp` (evolve_momentum.cxx:35,219,274) unported, same as the density/pressure rows. |
| `evolve_pressure.cxx` | 🟡 | `physics/evolve_pressure.py`; `thermal_conduction` now self-consistently wired to `collision_frequency` (task #37, 2026-07-08) via `physics/rhs.py::_apply_thermal_conduction` — see Collisions & viscosity row. `[P{name}] source=` (prescribed pressure source, evolve_pressure.cxx:135-142) wired task #137 (2026-07-16), same mechanism as the density row above, normalized by `QE*Nnorm*Tnorm*Omega_ci` (real C++'s own `source_normalisation`). `low_n_diffuse_perp` (evolve_pressure.cxx:32,381) unported, same as the density row. |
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
| `anomalous_diffusion.cxx` | 🟡 | Ported (`physics/anomalous_diffusion.py`) and wired into `physics/rhs.py` via `SpeciesConfig.anomalous_diffusion_z_averaged` (task #118, 2026-07-13) — the older 2D z-averaged, tokamak-style alternative to `anomalous_diffusion_3d.py` (density/momentum/energy sources driven by user-specified D/chi/nu diffusion coefficients). **Cannot be validated against real hermes-3 on any grid this project can build (confirmed task #119, 2026-07-13, two independent crashes, not merely assumed)**: real hermes-3's own `AnomalousDiffusion::transform()` is structurally incompatible with the FCI paralleltransform this whole project uses — its default Y-boundary handling throws `"FCI should never use this iterator"`, and even bypassing that (`anomalous_sheath_flux=true`) its own `Div_a_Grad_perp_upwind_flows` operator asserts `f.hasParallelSlices()`, which FCI fields never satisfy. Same permanently-out-of-validation-scope class as `classical_diffusion.cxx` below — not a bsting_rf bug, a real hermes-3/FCI incompatibility. The port is kept (correct, self-contained, matches the C++ formula) but its status is "ported, cannot be validated here", not "validated" — see `physics/anomalous_diffusion.py`'s own docstring for the full finding. |
| `anomalous_diffusion_nonorthog.cxx` | ⏸️ | Alternate variant |
| `classical_diffusion.cxx` | ⏸️ | Investigated (2026-07-08): calls BOUT-dev's plain `FV::Div_a_Grad_perp` (`external/BOUT-dev/src/mesh/fv_ops.cxx:26-68`), which throws `"FCI does not work with FV methods in y direction"` (line 66-68) whenever called on an FCI mesh — confirmed directly from source, not assumed. hermes-3 itself cannot run this component on any of this project's real stellarator/FCI grids, so there is no way to generate a real hermes-3 reference to validate a port against. Structurally incompatible with FCI, not just unused by examples — same permanently-out-of-scope treatment as `full_velocity.cxx` above, for the same class of reason (compiled/runtime-incompatible with a 3D FCI metric). |
| `neutral_parallel_diffusion.cxx` | ❌ | Alternate/simpler neutral transport, not investigated |
| `solkit_neutral_parallel_diffusion.cxx` | ❌ | SOLKiT-style variant, not investigated |

## Neutrals

| hermes-3 component | Status | Notes |
|---|---|---|
| `neutral_mixed.cxx` | 🟡 | `physics/neutral_mixed.py` — "group-2 minimal": `isMMS`-specific paths, `flux_limit`/`diffusion_limit`, `freeze_low_density`, low-density/low-T source terms, preconditioning still **not** ported. **`neutral_conduction`/`neutral_viscosity` ported and validated 2026-07-13 (task #122/#123)**: `kappa_n = (5/2)*Dnn*Nlim`, `eta_n = AA*(2/5)*kappa_n` (reusing the same `Dnn`/`Nlim` already computed for the core transport), parallel piece via the same `div_par_k_grad_par_mod` operator `evolve_pressure`'s `thermal_conduction`/`ion_viscosity`/`electron_viscosity` already use, perpendicular piece via the same `dagp_fv` operator this module's own density/momentum/pressure terms already use; viscosity also adds the real C++'s own `-(2/3)*V*viscosity_source` `ddt(Pn)` correction (explicitly *not* a true viscous-heating term per the C++'s own comment). Wired via `SpeciesConfig.neutral_mixed_{conduction,viscosity}` (both real-C++-default off). Validated on the real curved grid (`tests/validation_runs/neutral_mixed_conduction_viscosity_curved`) to ~2.1e-12 absolute — matching, not exceeding, the pre-existing curved-grid floor below (same `Dnn`-driven cancellation mechanism, confirmed not a new bug). Core density+momentum+pressure+perp-diffusion+wall-BC physics validated to genuine machine precision (~1e-14) **on a flat straight-slab grid** (`tests/validation_runs/neutral_mixed_ny32`). **On a curved grid** (`neutral_mixed_curved`), root-caused 2026-07-09 (task #52): actual precision is ~1e-12 absolute (1.85e-12 worst case) — three orders of magnitude better than the previously-accepted, never-actually-measured `< 1e-8` bound, but not the same genuine machine precision the flat grid reaches. **Closed out 2026-07-09 (task #53)**: a direct source comparison against hermes-3's own `FCI::dagp_fv` found an exact formula match (ruling out a porting bug), so the residual is ordinary float64 non-associativity between two independent implementations, amplified by a locally large diffusion coefficient (`Dnn~558`, uniform across the domain) and, likely, this grid's own metric factors varying near the edge — not a formula/ordering mismatch like every other curved-grid bug this project has found and fixed (see `neutral_mixed_curved/metadata.json`'s `task_53_follow_up_2026_07_09`). Test tolerance tightened from `1e-8` to `5e-12` accordingly. **Wired into `physics/rhs.py::build_rhs` 2026-07-09** via `SpeciesConfig.neutral_mixed` (dispatched in `_finally_pass`, replacing evolve_density/momentum/pressure for that species) — previously only ever called standalone in its own parity tests. Validated end-to-end composed with collisions/vorticity/sheath/diamagnetic-drift/reactions/recycling (`tests/validation_runs/combined_edge_physics_curved`); that combined run's own larger ~1e-10/0.25%-relative floor is a *different*, inherited effect (compounding with collisions/reactions' own less-precise inputs), not this same intrinsic stencil floor. |
| `neutral_boundary.cxx` | ⏸️ | Alternate neutral boundary condition |
| `recycling.cxx`, `recycling_fci.cxx` | 🟡 | `physics/recycling.py`, wired via `SpeciesConfig.recycle_multiplier`/`recycle_energy_eV` + `config.include_target_recycling` (needs `include_sheath_boundary_parallel=True`). **Target-recycling branch only**: `RecyclingFCI::transform()` in the real C++ never actually computes `sol_recycle`/`pfr_recycle`/`neutral_pump` (declared, diagnosed, but dead code) — and no real FCI/stellarator example uses this component at all (confirmed by grepping every `examples/{fci,stellarator}/*/BOUT.inp`); the only real FCI-mode reference, `tests/integrated/1D-sheathtest-recycling-fci`, itself only sets `target_recycle`. Validated exactly (`~0.0`) against hermes-3's own `S{to}_target_recycle`/`E{to}_target_recycle` diagnostic channels (`tests/validation_runs/recycling_target_ny32`), plus a combined check that it composes correctly with `sheath_boundary_parallel` in the same `rhs()` call. |

## Collisions & viscosity

| hermes-3 component | Status | Notes |
|---|---|---|
| `collisions.cxx` | ✅ | `physics/collisions.py` — all 6 pairs (e-e, e-i, i-i, e-n, i-n, n-n) ported and validated (`tests/validation_runs/collisions_ny16`, `collisions_neutral_ny32`). **Updated 2026-07-06**: `physics/rhs.py::_apply_collisions` now accumulates each species' `collision_frequency` (self-collisions for e-e/ion-ion/neutral-neutral, plus every cross pair's asymmetric `nu2_contribution` — `collide()` already computed this but it was previously discarded) — needed by `ion_viscosity`/`electron_viscosity` below. **Updated 2026-07-08 (task #37)**: now also feeds `evolve_pressure`'s `thermal_conduction` self-consistently, via `physics/rhs.py::_apply_thermal_conduction` — validated to machine precision on a real curved grid (`tests/validation_runs/thermal_conduction_curved`). |
| `ion_viscosity.cxx` | 🟡 | `physics/ion_viscosity.py`, wired via `config.include_ion_viscosity`. Parallel-only scope (`perpendicular=false`, the real default) — the perpendicular stress-tensor piece needs a curvature vector (`bxcv`, a tokamak-equilibrium-grid field no real FCI/stellarator grid provides) plus a `DivJextra`/vorticity coupling and z-averaged (`DC()`) quantities that don't make sense for a genuinely 3D stellarator field; not ported. `eta_limit_alpha` flux limiter (default off) also not ported. Not used by any real FCI/stellarator example — ported anyway per "include all the same physics". Validated on the real curved `fci-example-1` grid (`tests/validation_runs/viscosity_curved`) to ~8e-9. |
| `electron_viscosity.cxx` | ✅ | `physics/electron_viscosity.py`, wired via `config.include_electron_viscosity`. Parallel-only (the whole component only has a parallel piece); `eta_limit_alpha` flux limiter (default off) not ported. Not used by any real FCI/stellarator example — ported anyway. Validated alongside `ion_viscosity.cxx` above, momentum to ~1.6e-11. |

## Drifts & potential — **current focus**

| hermes-3 component | Status | Notes |
|---|---|---|
| `diamagnetic_drift_fci.cxx` | ✅ | `physics/drifts.py::diamagnetic_drift_sources`, validated to machine precision (`tests/validation_runs/diamagnetic_drift_ny16`) |
| `diamagnetic_drift.cxx` (non-FCI) | ⏸️ | Tokamak-only variant, not relevant |
| ExB drift (built into evolve_density/momentum/pressure) | ✅ | `physics/drifts.py::exb_advection_term`/`exb_parallel_force`, validated both with a prescribed Phi (`tests/validation_runs/exb_drift_ny32`, via hermes-3's `adhoc_potential`) and self-consistently via vorticity (`tests/validation_runs/vorticity_ny16`) |
| `vorticity.cxx` — Laplacian invert (Vort → phi) | ✅ | `operators/laplacian.py`, validated to ~1.5e-8 relative (`tests/validation_runs/laplacian_ny16`) — the numerical engine. **Two swappable methods** (2026-07-09, task #55/#56): `method="dense"` (default) is this BOUT-dev-ported, non-symmetric discretization above, kept exactly as-is for hermes-3 validation; `method="variational"` is a new energy-functional/matrix-free-CG alternative (`energy_functional`/`solve_laplacian_variational`), symmetric by construction, with no large closed-over dense factorization — selected via `RunConfig.vorticity_laplacian_method`/`physics/vorticity.py::solve_phi(method=...)`. See changelog entry below for validation/benchmark results. **Radial (X) boundary condition, generalized** (task #130-#134, 2026-07-13): `RunConfig.vorticity_phi_boundary_inner`/`_outer` (`config/schema.py::PhiBoundaryCondition`), independently configurable per side (a genuine extension beyond real hermes-3, which applies these symmetrically) with three modes, threaded into `solve_phi`'s `dirichlet_value_inner`/`_outer` params and wired into all 4 solve-based production methods (`dense`, `banded`, `chebyshev`, `dense_fixed_krylov` — `relax` is architecturally incompatible, see its own row): `"zero"` (default, matches this project's own pre-existing behavior), `"sheath"` (`sheath_boundary=true`'s Te-dependent `sheathmult*z_average(Te)` value, `physics/vorticity.py::sheath_phi_boundary_value`, validated against real hermes-3 to <1e-6 relative — `tests/validation_runs/vorticity_sheath_boundary_x_curved`, `tests/parity/test_vorticity_sheath_boundary_x_vs_hermes3.py`), and `"relax"` (`phi_boundary_relax=true`'s reinterpretation, see below). **Real hermes-3 finding** (validating `"sheath"` mode): `vorticity.cxx:194-195` only calls `phiSolver->setInnerBoundaryFlags(INVERT_SET)` *inside* `if (phi_boundary_relax)` — with `phi_boundary_relax=false` (`sheath_boundary=true` alone), the PETSc boundary flags stay at their default (0), and the sheath value `vorticity.cxx:404-460` computes is silently discarded by the solve (confirmed: no real hermes-3 example in the repo ever sets `sheath_boundary=true` without also setting `phi_boundary_relax=true` or explicit `inner_boundary_flags=16`/`outer_boundary_flags=16`). bsting_rf's own `dirichlet_value_inner`/`_outer` has no such flag-gating — it always applies unconditionally, a deliberate, documented divergence (bsting_rf has no PETSc-flag equivalent to replicate). `"relax"` mode (`physics/vorticity.py::relax_phi_boundary_ddt`, `physics/state.py::add_phi_boundary_relax`): real hermes-3's actual target (`vorticity.cxx:313-403`, confirmed by reading — `sheath_boundary` is NOT read inside this branch at all) is a *self-referential* Neumann-consistent relaxation toward the just-solved phi's own z-averaged boundary-adjacent value, using a discrete per-rhs()-call exponential weight based on real elapsed simulation time — this has no continuous-time ODE equivalent under diffrax's adaptive sub-stepping (an intermediate RK/implicit stage isn't a "real" time-advancing call), so it's ported as a genuine reinterpretation: `d(phi_boundary)/dt = (target - phi_boundary) / timescale`, an auxiliary State field (caller-added via `add_phi_boundary_relax`, same contract as `relax_potential.py`'s own `phi1`), staggered the same way `phi1` already is (old value solves `phi` this call, the just-solved `phi` computes the new target for the next call). Structurally smoke-tested (no crash, correct pytree structure, sane finite ddt values) — **not validated bit-for-bit against real hermes-3** since it's an explicit reinterpretation, not a port, so hermes-3 parity isn't the right bar; that leaves the underlying `"sheath"` value and per-side Dirichlet plumbing (both independently validated above) as the actual correctness guarantee. |
| `vorticity.cxx` — own `ddt(Vort)` equation | ✅ | `physics/vorticity.py`, wired into `physics/rhs.py` via `config.include_vorticity`. Real defaults ported: diamagnetic (Arakawa-bracket form) + its species energy_source correction, ExB advection of Vort itself, parallel current from species momentum. Validated end-to-end through `build_rhs` to ~1e-9–1e-12 (`tests/validation_runs/vorticity_ny16`). `phi_dissipation` (default true) confirmed a genuine no-op for FCI meshes (`tests/validation_runs/vorticity_phi_dissipation_ny16`) — not implemented since it can't contribute. **Not ported** (real default-*off* numerical terms): viscosity, viscosity_par, hyper-viscosity, collisional_friction, vort_dissipation, phi_sheath_dissipation, damp_core_vorticity, split_n0. Apar/Apar_flutter electromagnetic corrections also not ported — see `electromagnetic.cxx` row. (`phi_boundary_relax`/`sheath_boundary` are ported — see the Laplacian invert row above; they set phi's own boundary condition, not a `ddt(Vort)` source term.) |
| `polarisation_drift.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative*, non-Boussinesq polarisation-current treatment (its own `phi_pol` Laplacian solve, using real per-point mass density instead of vorticity's constant `average_atomic_mass` approximation). Only used in hermes-3's own tokamak examples (`blob2d-vpol`, `tcv-x21`, `tokamak/turbulence`) — all non-FCI (`type = identity`/`shifted`). Never used in any FCI/stellarator example. Recommend deprioritizing pending a specific need. |
| `relax_potential.cxx` | ✅ | **Corrected 2026-07-13** (row had gone stale — this was actually ported and validated task #71-79, 2026-07-10/11): `physics/relax_potential.py`, selected via `RunConfig.vorticity_laplacian_method="relax"` (one of the 5 production `solve_phi` methods, `physics/rhs.py`). Relaxes Phi via pseudo-time-stepping (`ddt(phi1)`) instead of a direct Laplacian invert each step, avoiding a GMRES/Chebyshev solve entirely. Validated against a real hermes-3 reference; own precision floor characterized (see `VORTICITY_SCALING_COMPARISON.md` and the task #71-79 change-log entries). **`PhiBoundaryCondition` (`"sheath"`/`"relax"` modes) not supported here** (task #133, 2026-07-13, investigated): `phi1`'s own X boundary is hardcoded Neumann(0) in `physics/rhs.py` (`apply_x_boundary(state["fields"]["phi1"], ..., _NEUMANN_0, _NEUMANN_0)`) — a real, deliberate architectural incompatibility, not an oversight, since `relax` has no elliptic solve at all for phi1 to attach a Dirichlet value to (phi1 is a genuinely time-integrated pseudo-relaxation State field, not a per-call solve output); documented, not implemented. |
| `electromagnetic.cxx` | ⏸️ | Investigated (2026-07-06): the Apar solve (magnetic flutter/induction) — genuinely new physics (a Helmholtz-type elliptic equation via BOUT-dev's "naulin" iterative solver, plus new Apar/Apar_flutter terms in evolve_density/momentum/vorticity, all already structurally gated behind `state["fields"].isSet("Apar")` in this port so they're inert until this lands). Only used in one tokamak example (`linear/annulus-isothermal-he-emag`, non-FCI, `type = identity`) — never in any FCI/stellarator example. Correcting an earlier mischaracterization ("permanently out of scope") to: real remaining work, but not evidenced as needed for the stellarator scope specifically, so recommend deprioritizing alongside the other two above pending a concrete need. |

**Real hermes-3 bug found**: `[vorticity] diagnose = true` crashes when `diamagnetic_bracketform = true` (the FCI default) — `outputVars()` unconditionally writes the `DivJdia` diagnostic whenever `diamagnetic = true`, but `DivJdia` is only ever allocated in the non-bracket-form (curvature-vector) branch. Worked around with `output_ddt = true` alone.
| `adhoc_potential.cxx` | N/A | Used only as a validation aid to get a real, non-solved Phi for testing ExB drift — not a real physics option users would choose |

## Boundary conditions

| hermes-3 component | Status | Notes |
|---|---|---|
| `sheath_boundary_parallel.cxx` | ✅⚠️ | `physics/sheath_boundary_parallel.py` — the FCI-native sheath BC (the **parallel**/y boundary). Ion side (Bohm velocity, density/pressure/momentum boundary overrides, `ion_sum_term`) fully validated. **Electron side ported task #128, 2026-07-13** (previously missing entirely — `physics/rhs.py::_apply_sheath_boundary` skipped electrons, and the heat-flux `energy_source` sink wasn't ported at all): `electron_velocity`, `zero_current_phi`, `electron_sheath_heat_flux`, `free_boundary_phisheath`, all wired into `_apply_sheath_boundary`. Dispatches on whether `phi` was already solved this `rhs()` call (vorticity active) — **two branches, asymmetric validation status**: (1) **zero-current branch** (no vorticity, or vorticity not yet run) — validated against real hermes-3 to `momentum` 2e-4 abs (~8e-5 relative to domain scale) / `pressure` ~1.5e-6 relative (`tests/validation_runs/sheath_boundary_electron_zero_current_curved`, `tests/parity/test_sheath_boundary_electron_vs_hermes3.py::test_electron_matches_hermes3_at_boundary_zero_current`) — residual root-caused to a real, already-documented simplification (`ion_sum_term`'s `grad_ne`/`grad_ni` use freshly-`limit_free`'d values instead of hermes-3's own pre-limitFree FCI-transform value, see `sheath_boundary_parallel.py`'s "Simplification" docstring note). A genuine separate formula bug in the same function (`ion_sum_term`'s `s_i`/`C_i_sq` wrongly reused `ion_bohm_velocity`'s sheath-interpolated formula instead of the real `ion_sum` loop's own `extrapolate_sheath_o2`-ratio/raw-Ti/Te formula) was found and fixed in the same investigation. (2) **"phi already set" branch** (vorticity solved phi earlier the same call) — **KNOWN, UNRESOLVED BUG, deliberately deferred per explicit user instruction** ("pause this thread, move to other tasks first"): `test_electron_matches_hermes3_at_boundary_with_vorticity` fails with momentum off by up to 0.8 abs (~18x) at some boundary points; root cause not found (candidates: the `free_boundary_phisheath` derivation, or the FCI same-direction-neighbor retrieval) — would need C++ instrumentation of the real hermes-3 build to resolve with confidence, which is blocked pending explicit user authorization to modify/rebuild the read-only reference repo. Do not treat this branch as validated. |
| `electron_force_balance.cxx` | ✅ | `physics/electron_force_balance.py` |
| `sheath_boundary.cxx`, `sheath_boundary_insulating.cxx`, `sheath_boundary_simple.cxx`, `sheath_closure.cxx` | ⏸️ | Non-FCI / alternate sheath models |
| `noflow_boundary.cxx` | ⏸️ | Alternate boundary condition |
| X-direction (radial/plasma-edge) boundary conditions — `dirichlet`/`dirichlet_o2`, `neumann`/`neumann_o2`, `bndry_core`/`bndry_all` on `Nh+`/`Ph+`/`NVh+` etc. | ✅ | **Found missing 2026-07-06** testing on a real curved grid, **ported same day**: `physics/boundary_x.py`, wired into `physics/rhs.py` via `SpeciesConfig.{density,momentum,pressure}_bc` (applied once per `rhs()` call, before any component reads N/NV/P — matching where BOUT++'s own Solver applies these, before the physics model runs). Scope: only `dirichlet`/`dirichlet_o2` (literal synonyms for `BoundaryDirichlet` in hermes-3's own `boundary_factory.cxx`) and `neumann`/`neumann_o2`/`neumann_O2` (synonyms for `BoundaryNeumann`) — confirmed by grepping every real `examples/{fci,stellarator}/*/BOUT.inp` that no real FCI/stellarator config ever uses anything else. Only `mxg=2` implemented. Validated directly against hermes-3's own guard-cell values (`tests/validation_runs/x_boundary_conditions_curved`, ~2e-16) and end-to-end through `build_rhs` (~1e-6–1e-9) on the real curved `fci-example-1` grid, using dirichlet_o2(1.0)-core / neumann-all — the actual `transport-emc3` boundary condition choice, not a workaround. **Two more gaps found and closed task #142-#143 (2026-07-16)**, both from a user's own plot comparison against real BSTING: (1) `config/loader.py::load_initial_state` never applied this boundary condition to the freshly-evaluated `function=` initial condition — its guard cells were a raw analytic continuation instead, now fixed (`apply_x_boundary` applied at init, matching real hermes-3's own `init()`). (2) bsting_rf's diffrax-integrated state (unlike real BOUT++, which excludes guard cells from the solver's state vector entirely and recomputes them fresh from the interior via `applyBoundary()` on every unpack) let guard cells drift under whatever raw `ddt` the transport formulas happened to produce there — fixed via `physics/boundary_x.py::apply_x_boundary_to_ddt`, which differentiates the (linear, time-invariant-value) boundary formulas w.r.t. time and overrides the guard-cell rows of each species' `ddt` with the result, keeping the integrated state exactly boundary-condition-consistent for all `t`, not merely at `t=0`. See change log entry for the full verification (two independent real hermes-3 references, an exact invariant-preservation check, and why this doesn't touch interior physics at all). |

## Atomic/molecular physics

| hermes-3 component | Status | Notes |
|---|---|---|
| `amjuel_hyd_ionisation.cxx` | ✅ | `physics/amjuel_hyd_ionisation.py` (+ shared machinery in `physics/amjuel_reaction.py`), wired via `config.include_ionisation`. Applies to every (neutral, ion) `SpeciesConfig` pair with matching `AA` (this project's "same isotope" proxy). Validated two ways on the real curved `fci-example-1` grid (`tests/validation_runs/atomic_reactions_curved`): each of the 4 output channels (particle/momentum/energy exchange, radiation loss) checked separately against hermes-3's own per-channel diagnostics (~1.5e-8 relative each), then the full assembled `ddt(N)/ddt(NV)/ddt(P)` checked end-to-end. |
| `amjuel_hyd_recombination.cxx` | ✅ | `physics/amjuel_hyd_recombination.py`, wired via `config.include_recombination`. Shares `electron_reaction` with ionisation (ion/atom roles swapped, `electron_heating=13.6` eV). Same validation approach and precision as ionisation above. |
| `hydrogen_charge_exchange.cxx` | ✅ | `physics/hydrogen_charge_exchange.py`. **Same-isotope case** (`h + h+ -> h+ + h`, `config.include_charge_exchange`) validated against hermes-3's own `F`/`E`/`K` diagnostics (the same-isotope diagnostics don't separately expose the frictional-heating term, isolated by hand for the comparison) plus the full assembled ddt(). **Cross-isotope case** (`h + d+ -> h+ + d` and its reverse `d + h+ -> d+ + h`, added task #120/#121, 2026-07-13): `hydrogen_charge_exchange_cross_isotope`, wired via `config.include_charge_exchange_cross_isotope` (applies both directions automatically — `physics/rhs.py::_apply_charge_exchange_cross_isotope` visits every ordered pair of distinct-AA species groups). Uses a synthetic "d"/"d+" AA=2.0 pair on the real curved grid (this project has no genuine deuterium physics elsewhere) — `tests/validation_runs/hydrogen_charge_exchange_cross_isotope_curved`. Validated two ways: the six per-reaction diagnostic channels hermes-3 separately exposes when Isotope1≠Isotope2 (`S`/`F`/`E`/`K`/`F2`/`E2`) matched directly (rtol 1e-6), then the full assembled ddt(N/NV/P) for all four species matched to ~1e-11 abs. Two real findings along the way: (1) the reference BOUT.inp must enable BOTH reaction directions to match `rhs.py`'s automatic both-directions behavior — an initial one-direction-only reference produced an ~8e-5 abs discrepancy on every species; (2) this project's momentum convention is mass-weighted (`V = NV/(AA*N)`, confirmed at `rhs.py::_build_working_species`) — irrelevant for every prior AA=1.0-only parity test, but a real factor-of-`AA` bug trap for AA≠1 species like this synthetic deuterium pair. |
| `ionisation.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative*, older ionisation rate model (`UpdatedRadiatedPower`/H.Willett atomic rates) — redundant with the now-ported AMJUEL-based `amjuel_hyd_ionisation.cxx`. Deprioritize. |
| `solkit_hydrogen_charge_exchange.cxx` | ⏸️ | Investigated (2026-07-06): an alternative (SOL-KiT-style) charge-exchange rate coefficient — redundant with the now-ported AMJUEL-based `hydrogen_charge_exchange.cxx`. Deprioritize. |
| `adas_reaction.cxx` (+ `adas_carbon.hxx`/`adas_lithium.hxx`/`adas_neon.hxx`) | ❌ | The **full multi-charge-state** ADAS impurity model — each impurity element becomes Z+1 separate evolved species (e.g. carbon = 7 species) with 2D bilinear ADAS rate-coefficient interpolation from JSON files. Investigated 2026-07-13 (task #124-#127): the real ADAS JSON data IS present in this environment (`hermes-3/json_database/`), so this is buildable, but needs genuinely new species/config machinery this project doesn't have (`SpeciesConfig` currently models one scalar-charge species, not a linked charge-state chain). Explicitly deferred per user decision in favor of the fixed-fraction model below, which real hermes-3 detachment/radiation studies commonly use instead. |
| `amjuel_helium.cxx` | ❌ | AMJUEL helium reaction rates — not relevant to this project's pure-hydrogen scope; would only matter for a helium-fueling scenario. |
| `fixed_fraction_radiation.hxx` (11 cooling curves: carbon/nitrogen/neon/argon+3 simplified/krypton/xenon/tungsten/hutchinson_carbon) | ✅ | **Ported and validated 2026-07-13 (task #124-#127)**, per explicit user decision to take the fixed-fraction impurity model over the full multi-charge-state ADAS tree above. `physics/fixed_fraction_radiation.py` — self-contained closed-form log-log polynomial fits (no external ADAS files read at runtime, unlike `adas_reaction.cxx`), each coefficient verified against the C++ source programmatically (exact match, not eyeballed). Radiated power = `Ne*Ni*curve(Te)` (`Ni=fraction*Ne`), subtracted from electron `energy_source`, wired via `RunConfig.fixed_fraction_radiation` (a tuple of `FixedFractionRadiationConfig`, supporting multiple curves at once — real hermes-3 lets you combine several impurities this way). Uses a genuinely new operator, `operators/cell_average.py` (hermes-3's `integrate.hxx::cellAverage` + the MC/Van-Leer slope limiter, `hermes::Limiter`), for Simpson's-rule Y-sub-cell integration — confirmed this is a *plain index-neighbor* stencil, not FCI field-line-following, so it doesn't need `fci/transform.py` at all. Validated on the real curved `fci-example-1` grid (`tests/validation_runs/fixed_fraction_radiation_curved`): each curve's own radiated-power channel matched hermes-3's own `R<name>` diagnostic to ~2e-12 relative (essentially machine precision — the C++'s own polynomial coefficients are only given to ~9 significant figures), then the full assembled `ddt(Ne/NVe/Pe)` to ~1e-11 absolute. **Real finding**: `no_core_radiation=true` (the real default, zeroes radiation wherever `mesh->periodicY(x)` is true) zeroes radiated power **everywhere** on this project's only available curved grid — confirmed empirically (hermes-3's own diagnostic came back exactly zero), meaning this grid has no open-field-line SOL region at all (a purely confined-region illustrative mesh). Validated with `no_core_radiation=false` instead to get a non-degenerate comparison; the masking logic itself is not ported, since this project has no grid where it would do anything other than zero everything or nothing. |
| `radiation.cxx` | ⏸️ | The *older* (pre-`fixed_fraction_radiation.hxx`) radiated-power base class (`RadiatedPower`/`InterpRadiatedPower`/`HydrogenRadiatedPower`/`UpdatedRadiatedPower`) — superseded by `fixed_fraction_radiation.hxx` above for this project's chosen fixed-fraction-impurity scope (its own `HutchinsonCarbon` curve is in fact ported, as `fixed_fraction_radiation.py::hutchinson_carbon`). The remaining classes here (`InterpRadiatedPower`'s file-based lookup, `HydrogenRadiatedPower`/`UpdatedRadiatedPower`'s older non-AMJUEL hydrogen rate fits) aren't wrapped in a real registered `Component` at all in the C++ (confirmed via grep — no `RegisterComponent` for any of them), so there's no real BOUT.inp `components=` entry that would ever use them; not relevant. |
| `snb_conduction.cxx` | ❌ | Schurtz-Nicolai-Busquet nonlocal electron heat conduction — an alternative to `evolve_pressure`'s standard (Spitzer) `thermal_conduction`, now self-consistently wired (task #37, 2026-07-08 — see Collisions & viscosity row). Not investigated further; a more advanced feature than the standard conduction path. |

Core hydrogen ionisation/recombination/charge-exchange physics (the part
relevant to a pure hydrogen plasma) is now ported, including the cross-
isotope charge-exchange case (task #120/#121). Fixed-fraction impurity
radiated power is now ported too (task #124-#127, per explicit user
decision over the full multi-charge-state ADAS tree). What remains
(alternative rate models, the full ADAS species tree, nonlocal heat
conduction) depends on whether impurity *transport* (not just a radiated-
power sink) or edge/divertor-detachment-style physics is ever brought into
scope.

## Controllers / misc — not core physics

| hermes-3 component | Status | Notes |
|---|---|---|
| `detachment_controller.cxx`, `temperature_feedback.cxx`, `upstream_density_feedback.cxx` | ❌ | Feedback controllers for specific experiment scenarios, not fundamental physics |
| `fixed_fraction_ions.cxx` | ✅ | **Ported 2026-07-13 (task #124-#127)**: `physics/fixed_fraction_ions.py`, wired via `SpeciesConfig.fixed_fraction` (an algebraic closure, structurally identical to `quasineutral.py`'s own density override — `Ni = fraction*Ne`, no transport equation, no ddt of its own). No dump field to compare a formula this trivial against; exercised directly in the real hermes-3 validation run alongside `fixed_fraction_radiation.hxx` (see the Atomic/molecular physics table) without error. |
| `kmodel.cxx`, `binormal_stpm.cxx` | ❌ | Not yet investigated, purpose unclear |

## Infrastructure (not physics, no port needed as separate items)

`component.cxx`, `component_scheduler.cxx` — logic replicated directly in
`physics/rhs.py`'s fixed two-pass composition (see its module docstring).
`recalculate_metric.cxx`, `transform.cxx`, `yboundary_regions.cxx`,
`fci_gridcheck.cxx` — superseded by bsting_rf's own from-scratch
`grid/geometry.py` and `fci/transform.py`. `io/output.py` writes
hermes-3-style `BOUT.dmp.0.nc` + `BOUT.inp`/`BOUT.settings` output so a
bsting_rf run directory is directly readable by `xhermes`/`xbout` (see
2026-07-08 change log entry), including `phi` (re-solved from the saved
Vort/pressure trajectory, since it isn't part of the integrated State --
see the 2026-07-09 task #50 change log entry). `cli/run.py` (task #51)
is the end-to-end driver tying `config/loader.py` + `physics/rhs.py` +
`integrate/diffrax_backend.py` + `io/output.py` together into a single
command, `python -m bsting_rf.cli.run -d <dir>` (or `bsting-rf -d <dir>`
once installed), matching hermes-3's own `-d`/command-line-override
invocation as closely as this project's scope allows.

## Current priority order (per user direction, 2026-07-05; updated 2026-07-06)

**"Drifts and potential" is now closed out**: vorticity's `ddt(Vort)`
equation is done; `polarisation_drift.cxx`/`electromagnetic.cxx`
investigated and explicitly deprioritized (⏸️) per user decision
(2026-07-06) — neither is exercised by any real FCI/stellarator example in
hermes-3, only tokamak ones. `relax_potential.cxx` was initially
deprioritized alongside them for the same reason, but was subsequently
ported anyway (task #71-79, 2026-07-10/11) as an alternative `solve_phi`
numerical method (not a deprioritization reversal on physics grounds — see
the Drifts & potential table above, now ✅).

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
2. `neutral_parallel_diffusion.cxx`, `solkit_neutral_parallel_diffusion.cxx`
   — alternate/simpler neutral transport variants, not yet investigated.
   (`classical_diffusion.cxx` investigated 2026-07-08 and found permanently
   out of scope — see the Transport table above.)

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

- **2026-07-16 (latest, task #145-#149): began running hermes-3's own
  `tests/integrated/*-fci` test suite through bsting_rf, not just its
  example configs.** User's explicit framing: "the important thing is the
  tests. bsting_rf should be able to 'pass' all of BSTING's tests." New
  `tests/hermes3_examples/` archive: 4 example configs + 17 of hermes-3's
  own `tests/integrated/*-fci` MMS tests copied verbatim. First one made to
  actually pass end-to-end: **`1D-density-fci`, convergence order 1.985
  against the real test's own 1.8 threshold** (`tests/hermes3_examples/
  integrated_mms/1D-density-fci/run_mms_convergence.py`, reusable harness
  at `_mms_harness.py`). Along the way, found and fixed four independent
  real bugs, none previously exercised by any prior validation run:
  1. **`cli/run.py`**: `[mesh] file=` was resolved relative to the
     process's CWD, not the `-d <run_directory>` argument — broke any
     invocation not already `cd`'d into the run directory (every GPU
     `sbatch` job happened to `cd` first, masking this). Also added
     `mesh:file=` as a recognized CLI override (needed for the MMS
     harness's own multi-resolution loop, mirroring real hermes-3's own
     `runtest` convention of overriding `mesh:file=` on the command line).
  2. **`config/expressions.py`'s number lexer**: a real bug in the number
     tokenizer, not a missing feature — `2.2847e-5`-style *signed*-exponent
     literals inside an expression silently truncated to `"2.2847e"` and
     crashed (`ValueError`), because a stray `continue` skipped appending
     the sign character BOUT-dev's own `expressionparser.cxx:641-654` falls
     through and appends unconditionally. Only manifests for a *signed*
     exponent — unsigned ones (`Nnorm = 5e18`, used throughout this
     project already) take a different path through the same loop and were
     never affected, which is why this went uncaught until an MMS test's
     `source=2.2847e-5*cos(y)` was the first real expression in this
     project to use one. Fixed by removing the `continue`.
  3. **`config/loader.py`/`config/schema.py`: real MMS mechanics for
     `[solver] mms`/`mms_initialise`, per-field `solution=`/`disable_ddt=`,
     and `[NV{name}] isMMS=`.** Researched BOUT-dev's `Solver` class in
     full (`solver.cxx`): `mms_initialise` replaces the normal
     `function=`-driven initial condition with `solution=` evaluated once
     at t=0 (`Solver::add`, not layered on top); `disable_ddt=true` simply
     zeros that field's own component-computed `ddt` right before
     `finally()` returns (`evolve_{density,pressure,momentum}.cxx`, all
     three identical) — the field stays a real, fully-integrated part of
     the state, just driven by nothing but `source=` afterward.
     `evolve_momentum.cxx`'s `[NV{name}] isMMS=true` is a genuinely
     different mechanism from the density/pressure `mms=` flag below: it
     swaps the momentum advection discretization from the flux-limited/
     dissipative `FV::Div_par_fvv` to the plain analytic single-argument
     `Div_par(NV·V)` (already available as `operators/parallel.py::
     div_par_single`, previously only used by `evolve_pressure.py`'s
     `p_div_v` term) — the limiter/dissipation terms aren't smooth enough
     for clean MMS convergence order on a genuinely nonlinear (v²) flux.
     Wired into `physics/evolve_momentum.py` and `physics/rhs.py::
     _apply_disable_ddt_to_entry` (new helper, called alongside the
     existing `_apply_x_boundary_to_entry`).
  4. **The real bug that actually broke the first attempt (`config/
     loader.py`'s `_SOURCE_NORM` division applied unconditionally to every
     `source=`, including MMS ones)**: real hermes-3's `evolve_density.cxx`/
     `evolve_pressure.cxx` divide `source=` by `Nnorm*Omega_ci`/
     `QE*Nnorm*Tnorm*Omega_ci` (physical → normalized units) as part of
     their own `final_source` construction — but `Solver::
     add_mms_sources` (`solver.cxx:1562-1579`) adds the *same* `source=`
     string a second time, completely RAW, no normalization at all. Real
     hermes-3's species-level `mms=true` flag (`[h+] mms=true`) exists to
     zero the component's own normalized copy so *only* the solver's raw
     addition survives. First pass at this port wrongly reasoned that
     bsting_rf's single-add architecture (source seeded once into
     `density_source`/`pressure_source`, nothing re-adds it) made this
     flag a structural no-op safe to ignore — **wrong**: the
     raw-vs-normalized distinction is physically real regardless of
     add-count. Dividing `1D-density-fci`'s real
     `source=2.2847e-5*cos(y)` by `Nnorm*Omega_ci≈9.6e25` silently produced
     a ~1e-31 phantom source (confirmed numerically), which manifested as
     a totally flat, non-decreasing convergence order (essentially -0.03)
     on the very first harness run — density just drifted linearly under
     the (effectively absent) source with no restoring advection response,
     until this was root-caused by comparing the RHS's advection term
     against its source term directly at t=0 and finding the "source"
     already ~1e-31 before any integration even started. Fixed: an MMS
     species' (`section.get("mms", False)`) `source=` is now stored raw,
     unnormalized.
  5. **`[NV{name}] source=` was never read at all (task #150)**, found
     immediately after fix 4 while extending the harness to
     `1D-momentum-fci`: `SpeciesConfig` had no `momentum_source` field, and
     `config/loader.py`'s per-field `source=` loop only fires for
     `prefix in _SOURCE_NORM` — deliberately `{"N", "P"}` only, since real
     `evolve_momentum.cxx` has no `source=` concept in normal physics mode
     at all. But under MMS, `[NVh+] source=` *is* meaningful (applied by
     the same raw `Solver::add_mms_sources` mechanism as N/P, fix 4), and
     the loader silently dropped it — manifesting as a flat, non-converging
     l2 error (~0.34 at every resolution, order -0.05) on the very first
     `1D-momentum-fci` harness run, i.e. the *identical failure signature*
     as fix 4's bug, but a different root cause (missing wiring, not wrong
     normalization). Fixed: new `SpeciesConfig.momentum_source`, read raw
     (no normalization exists for NV to undo) whenever the species has
     `mms=true`, seeded into `working[name]["momentum_source"]` in
     `physics/rhs.py::_build_working_species` (previously hardcoded `0.0`).
  - **Confirmed passing (all four, against the real test's own 1.8-order
    threshold)**: `1D-density-fci` (1.985), `1D-pressure-fci` (2.002),
    `1D-momentum-fci` (2.014, exercising the `isMMS` discretization swap
    end-to-end for the first time), `1D-conduction-fci` (1.991, single
    electron species + `collisions`(`electron_electron` self-term only,
    no ions needed) + `thermal_conduction=true` — confirms
    `physics/collisions.py::electron_electron_collision_frequency` and the
    thermal-conduction wiring both work standalone with no ion species
    present, not just as previously validated in multi-species configs).
  - **Operational lesson (not a bug)**: `1D-conduction-fci`'s `ny=128` case
    alone takes ~7.5 minutes (long nonlinear symbolic conductivity
    `source=` expression → much more expensive JIT compile than the
    density/pressure/momentum tests' short trig expressions) — a bundled
    4-resolution harness run under a 900s wrapper timeout gets silently
    cut off mid-`ny=128` with no traceback (killed cleanly enough that
    "exit code 0" was reported, worth remembering: a clean-looking exit
    code is not proof of completion, check the actual last printed line).
    Confirmed by rerunning `ny=128` in isolation with `/usr/bin/time -v`
    (completed successfully, 449s) and computing the convergence order by
    hand from the 4 individually-collected l2 values. Longer timeouts
    (1800s+) needed for any test with `collisions`/`thermal_conduction`'s
    longer manufactured-source expressions.
  - User's explicit `/goal` (2026-07-16): "Port and successfully validate
    the remaining tests on bsting_rf." Continued through the rest of the 17
    `integrated_mms/*-fci` tests. **Final count this session: 8 passing**
    (`1D-density-fci` 1.985, `1D-pressure-fci` 2.002, `1D-momentum-fci`
    2.014, `1D-conduction-fci` 1.991, `1D-fluid-fci` 1.988/1.967/2.121,
    `1D-electron-viscosity-fci` 2.016, `1D-ion-viscosity-fci`
    2.009/1.991/2.012, `2D-vorticity-inversion-fci` — see below), plus
    2 more real bugs/gaps found and fixed:
    6. **`[NV*] source=` was never read at all (task #150)**, found
       extending to `1D-momentum-fci`: `SpeciesConfig` had no
       `momentum_source` field, and `config/loader.py`'s per-field
       `source=` loop only fires for `prefix in _SOURCE_NORM` (deliberately
       `{"N","P"}` only, since real `evolve_momentum.cxx` has no `source=`
       concept in normal physics). Under MMS, `[NVh+] source=` IS
       meaningful (same raw `add_mms_sources` mechanism as N/P) and was
       silently dropped — same flat-non-converging-error failure signature
       as fix 4 above, different root cause. Fixed: new
       `SpeciesConfig.momentum_source`, read raw whenever the species has
       `mms=true`, seeded in `_build_working_species` (previously hardcoded
       `0.0`).
    7. **`free_o2` boundary condition unsupported** (`config/
       boundary_parser.py`/`physics/boundary_x.py`), found porting
       `2D-vorticity-inversion-fci`: BOUT-dev's `BoundaryFree_O2` — pure
       2nd-order extrapolation from the interior, no boundary value at all
       (`f[guard] = 2*f[interior_1] - f[interior_2]`, applied sequentially
       outward). Ported and validated against the real formula
       (`boundary_standard.cxx`'s `CELL_CENTRE` branch) — previously this
       project only had `dirichlet`/`neumann` (every real FCI/stellarator
       *example* only uses those; this MMS *test* is the first thing in
       the project to need `free_o2`).
  - **`2D-vorticity-inversion-fci` is structurally different from every
    other test here**: real `runtest` override is `nout=1
    timestep=1e-12` — effectively a pure STATIC Laplacian-invert accuracy
    check, no real time integration. Compares `phi` (solved once from the
    prescribed initial `Vort`/pressures) against `NVh+`'s own `function=`
    value directly — the real test's own trick: `[Vort] function=` was
    constructed offline so the exact phi solution equals `[NVh+]
    function=`, used as a convenient known-answer placeholder instead of a
    separate `solution=` field. Bespoke one-off script (not the shared
    `_mms_harness.py` convergence path), calling `physics/rhs.py::
    compute_phi_trajectory` directly on a length-1 "trajectory" wrapping
    the initial state. **PASSED: nx=36,68,132 gave l2 5.496e-2/1.369e-2/
    3.426e-3, order = 2.088** (threshold 1.8) — clean 2nd-order convergence
    confirmed with all three of the real test's own resolutions, not just
    the rough 2-point estimate. **Known caveat, doesn't appear to matter in
    practice**: `[Vort] bndry_all='free_o2'` is currently silently ignored
    (`config/loader.py::load_initial_state` has no x-BC application path
    for `[Vort]` at all — see the "Boundary conditions" table row's own
    note that `Vort` has no per-field BC concept in this codebase), so
    `Vort`'s own guard cells are the raw analytic `function=` continuation,
    not free_o2-extrapolated — a real, still-open gap, but the clean
    order-2 convergence through nx=132 shows it isn't dominating this
    test's own error budget (interior points far outnumber boundary-
    adjacent ones in the L2 norm as resolution increases).
  - **Genuinely blocked on new physics, not just wiring** (characterized in
    detail, not yet ported):
    - **`1D-sheathtest-fci`/`1D-sheathtest-recycling-fci`**: not MMS tests
      at all — check steady-state values against hardcoded literals (e.g.
      `Ni[0] == 8.05756855 ± 1e-3`). Both need `adapt_source=` (a
      PID-controller-style runtime source-magnitude feedback mechanism,
      confirmed absent from this port — `density_source`/`pressure_source`
      are static loader-evaluated fields, no feedback state at all). Grid
      file (`MMS_straight_slab_8_128_4_True.fci.grid.nc`) IS available
      (`/home/mc9352/hermes-3/grids/mms_slab_fci_y_BC/`, initially thought
      missing — was just in a different directory than the copied
      `runtest`'s relative path suggested at a glance).
    - **`1D-neutral-fci`, `2D-neutral-perpdiffusion-fci`,
      `2D-neutral-perpdiffusion-conduction-fci`,
      `2D-neutral-perpdiffusion-precon-fci`**: need `neutral_mixed.cxx`'s
      own `isMMS` (species-level, `[h] isMMS=true`) — a substantially more
      invasive mechanism than `evolve_momentum`'s `[NV*] isMMS` swap
      (already ported): skips ALL default boundary-condition setting
      (BCs supplied explicitly instead, e.g. `bndry_par_all =
      parallel_dirichlet_o2(`Nh:solution`)`), zeroes the Lax-flux numerical
      dissipation term, swaps flux-limited advection for plain analytic
      `Div_par(...)` products, and skips the physical density/energy
      source terms — 11+ call sites in the real `neutral_mixed.cxx`, not a
      single formula swap. Not started.
    - **`2D-circular-anomalous-fci`, `2D-density-anomalous-fci`,
      `2D-fluid-anomalous-fci`**: all set `use_finite_difference = true`
      on `anomalous_diffusion_3d` — an alternate discretization
      `physics/anomalous_diffusion_3d.py`'s own module docstring explicitly
      documents as NOT ported (only the finite-volume/`dagp_fv` variant
      is). A real, previously-known, explicitly-scoped-out gap, not a new
      discovery — but blocking for these 3 tests specifically. Grid files
      ARE available (`mms_slab_fci_xz`/`mms_circle_fci_xz`, same
      "actually present, just in `hermes-3/grids/` not
      `hermes-3/tests/integrated/grids/`" situation as the sheathtest
      grid) — `2D-circular-anomalous-fci` additionally uses a nonstandard
      `.fci.grid.nc.coordinates`-suffixed grid file naming convention not
      yet investigated.
  - **Harness generalized for the 2D tests' different resolution axis**
    (`_mms_harness.py::field_error`'s new `axis` parameter): the 1D tests
    scan `ny` (mask: x trimmed by `mxg`, y trimmed by 2 extra points each
    end — matches the real runtest's own `E[:,2:-2,2:-2,0]`); the 2D tests
    scan `nx` with a fixed small `ny` (mask: x trimmed by exactly `mxg`,
    single y-index, full z — matches `E[0,2:-2,0,:]`). Same log-log order
    formula either way.
  - **Operational note**: `run_in_background` pipelines that filter output
    through `grep -v "Traceback\|File ..."` can silently hide a real Python
    crash's traceback along with the intended noise — confirmed this
    happened once this session (the first `1D-conduction-fci` bundled run
    genuinely looked like a clean `exit code 0` completion with only 3/4
    resolutions printed; the real cause was a `timeout` wrapper cutting off
    mid-`ny=128`, invisible until rerun with unfiltered output). Prefer
    redirecting to a file and `tail`ing it unfiltered when a run's
    completion status matters, not just its content.

- **2026-07-16 (task #142-#144): X boundary conditions were never
  actually applied to bsting_rf's own integrated state — only used
  transiently inside `rhs()` to compute physics correctly. Found from a
  user's own plot comparison** ("BSTING seems to have Neumann boundary
  conditions in x... bsting_rf output is just a line").
  1. **Root cause, part 1 (`config/loader.py::load_initial_state`)**:
     `FieldFactory`-style evaluation of a `function=` expression covers
     the *whole* grid including guard cells, just continuing the analytic
     expression there (e.g. a straight line for a linear `function=`) —
     but real hermes-3 immediately applies the field's own declared
     boundary condition on top of that at `init()`, before the model ever
     sees it. `load_initial_state` never did this at all, so guard cells
     in bsting_rf's own initial condition were a raw straight-line
     continuation, not the real BSTING boundary-condition value.
  2. **Root cause, part 2 (`physics/rhs.py::_finally_pass`)**: even where
     `apply_x_boundary` *was* already being called (transiently, once per
     `rhs()`, purely to give interior points correct neighbor values for
     their own stencils — this part was already correct and unaffected),
     that corrected value was never fed back into what diffrax actually
     integrates and saves. Real BOUT++ doesn't have this problem at all:
     its `Solver` excludes guard cells from its own state vector entirely
     and recomputes them fresh from the current interior via
     `applyBoundary()` on every single unpack. bsting_rf's design instead
     makes the whole `(nx,ny,nz)` array — guard cells included — part of
     the integrated ODE state, so without a fix, a guard cell's *saved*
     value just drifts under whatever raw `ddt` the transport operators
     happen to produce there (not the boundary value, not physically
     meaningful either).
  3. **Confirmed this was the actual mechanism, not guessed** — an
     existing test (`test_bout_inp_loader_end_to_end.py`) had previously
     excluded guard cells from its own comparison with a comment
     attributing the mismatch to "hermes-3 uses a reflected-about-the-
     boundary convention" for coordinate evaluation. Checking two
     independent real hermes-3 dumps directly settled it: applying
     `apply_x_boundary` (with each species' *declared* boundary condition,
     not a coordinate-reflection trick) to the raw evaluated
     `function=` reproduces real hermes-3's own dumped guard-cell values
     to machine precision (`2.2e-16`–`4.4e-16`) on **both** a mixed
     dirichlet_o2(1.0)-core/neumann-all case (a real Helios G1600 run,
     `bsting_runs/helios_lowres_beuler_short`) and a pure-neumann-all case
     (`thermal_conduction_curved`, this project's own archived reference)
     — full array, guard cells included, not just the interior. The
     earlier "reflected coordinate" theory was an incomplete diagnosis of
     the same underlying gap, not a separate, real effect.
  4. **Fix**: (a) `load_initial_state` now applies `apply_x_boundary` (using
     each species' `density_bc`/`momentum_bc`/`pressure_bc`) to the freshly
     evaluated field, right after evaluating `function=` — matching real
     hermes-3's own `init()`-time behavior. Required threading a new
     `geometry` parameter through (for `dx`, needed by the Neumann
     formula) — updated its one real caller (`cli/run.py::run`) and the
     two test files that call it directly. (b) New `physics/boundary_x.py::
     apply_x_boundary_to_ddt`: differentiates `apply_x_boundary`'s own
     guard-cell formulas with respect to time — every one is a *linear,
     time-invariant-value* function of the interior (the boundary value is
     a BOUT.inp constant, `dx` is static geometry), so e.g. dirichlet's
     `f[mxg-1] = 2*val - f[mxg]` differentiates to `ddt[mxg-1] =
     -ddt[mxg]`; this is exactly `apply_x_boundary` itself called on the
     `ddt` array with the boundary value forced to zero. `physics/rhs.py::
     _finally_pass` now overrides each species' `density`/`momentum`/
     `pressure` `ddt` guard-cell rows with this, for any field with a
     declared boundary condition (`None` leaves existing behavior
     unchanged, and a non-evolved field is already all-zero everywhere,
     trivially compatible). Given a state that starts boundary-condition-
     consistent (fix (a) above) and a `ddt` that satisfies the
     differentiated constraint everywhere, integrating it keeps the state
     exactly consistent for all `t` — the standard index-reduction
     technique for a linear algebraic constraint on part of an ODE state,
     confirmed empirically to hold *exactly* (not approximately): took one
     tiny explicit-Euler step from a real curved-grid initial condition
     and found `|state_after_step − apply_x_boundary(state_after_step)| =
     0.0` for every evolved field with a declared boundary condition.
  5. **Why this can't have touched any interior physics result, in any
     existing validated test, anywhere in this project**: `_apply_x_
     boundary_conditions` (the *already-existing*, already-correct
     transient application inside `rhs()`) unconditionally *overwrites*
     guard cells fresh from the current interior *before* any component
     ever reads them — meaning no interior stencil, in any component, ever
     reads the "official" integrated state's own guard-cell entries
     directly. This fix only changes what value ends up in those
     never-otherwise-read guard-cell slots of the *saved* trajectory —
     every existing parity test's own comparison mask already excludes
     guard cells from its interior-focused checks (the established,
     consistent convention across this whole project), so nothing about
     this change could have altered any already-passing assertion's
     result.
  6. Updated `test_bout_inp_loader_end_to_end{,_full_physics}.py` to widen
     their own guard-cell-excluding comparisons back to the full array now
     that it's proven to match — both still pass, at the same machine-
     precision tolerances as before.

- **2026-07-16 (task #140-#141): fixed a double-nested output
  directory and a genuinely wrong dumped electron density/momentum,
  both found by the user directly inspecting the task #139 GPU run's own
  output.**
  1. **Double-nested `data/data/BOUT.dmp.0.nc` (minor, IO-only)**:
     `io/output.py::write_bout_dump(out_dir, ...)` always created and wrote
     into its own `out_dir / "data"` subfolder. `cli/run.py::run()` already
     reads `BOUT.inp` directly from the `data_dir` the user passed via `-d`
     (matching real BOUT++'s own `-d` semantics, where BOUT.inp and
     BOUT.dmp.*.nc live side by side in the same directory — confirmed
     directly against a real run's own layout), then handed that *same*
     `data_dir` to `write_bout_dump` as `out_dir`, producing the observed
     spurious nesting. Fixed: `write_bout_dump` now writes directly into
     `out_dir` — no more nested nesting. Updated the two other places that
     depended on the old nesting: `tests/parity/test_output_writer_
     xhermes_roundtrip.py` and `tests/parity/test_cli_run.py`'s own
     `xhermes.open(str(out_dir / "data"))` calls -> `xhermes.open(str(out_dir))`.
  2. **`Ne`/`NVe` (any quasineutral/zero_current/fixed_fraction species'
     non-evolved field) dumped as frozen-at-initial-condition — in this
     case identically zero at every single saved timestep, not the real,
     evolving physics (major, correctness not just IO).** Root cause: a
     non-evolved field never gets a `ddt`, so `physics/rhs.py::
     _build_working_species`'s "State always carries real (if unevolved,
     just pinned/placeholder)" density/momentum for these species is never
     written back — the derived value only ever exists transiently inside
     `_resolve_closures`'s `working` dict during a single `rhs()` call, then
     discarded. `io/output.py::_species_fields` wrote straight from the raw
     `trajectory["species"][name]["density"/"momentum"]` arrays, which are
     therefore frozen at whatever `load_initial_state` gave them (task #138's
     fix made that default 0 for a missing section, which is exactly what a
     quasineutral/zero_current electron has — surfacing this bug much more
     visibly than before, though the underlying bug — the dump never
     reflecting the true derived value — already existed). Real hermes-3
     doesn't have this problem: its `state` is rebuilt and the closure
     re-derived every `rhs()` call, so its own dump always reflects the
     current derived value. This is the *same* situation `phi` is already
     in (also never part of the integrated `State`, see `physics/state.py`'s
     module docstring) — and this project already had the right fix pattern
     for that case (`physics/rhs.py::compute_phi_trajectory`, recomputes phi
     at every saved snapshot instead of trusting a nonexistent saved value).
     Fixed by applying the same pattern to species closures: new
     `physics/rhs.py::compute_closure_species_trajectory` mirrors
     `_resolve_closures`'s exact formulas (`quasineutral_density`/
     `zero_current_velocity`/`fixed_fraction_density`), vmapped over the
     saved-snapshot axis; `io/output.py::_species_fields` now calls it
     (only when at least one species actually has one of these flags) and
     overrides `density` for the affected species before writing, leaving
     genuinely-evolved species/fields byte-for-byte untouched.

     **Correction found by direct review (same day)**: an earlier version of
     this fix also synthesized `NV{name} = V_derived * AA * N_derived` for a
     zero_current species. Checking the real `bsting_runs/helios_lowres_
     beuler_short/data/BOUT.dmp.0.nc` dump directly (not just reading the
     C++) showed this was wrong: it has `Ne`/`Ve` but genuinely no `NVe` at
     all. Root cause: `EvolveMomentum` (the component that registers
     `NV{name}` as a solver-integrated variable via `solver->add(NV,
     "NV"+name)`, `evolve_momentum.cxx:29`) is only instantiated for a
     species with `evolve_momentum` in its type list; `zero_current.cxx`'s
     own `outputVars()` writes only `V{name}`, never `NV{name}`; and
     `hermes-3.hxx`'s own `outputVars()` doc confirms it only ever calls
     each active component's own `outputVars()` — no generic "derive
     momentum from density+velocity" fallback exists anywhere in the C++.
     So `NV{name}` for a zero_current species isn't a value real hermes-3
     computes differently — it's a variable real hermes-3 never writes at
     all. Corrected: `_species_fields` now skips `NV{name}` entirely for a
     zero_current species (matching the real dump's variable set exactly)
     and writes `V{name}` directly from the closure's own velocity value,
     rather than round-tripping it through a synthesized momentum (which
     would have also introduced a spurious floor mismatch: zero_current's
     real formula floors N at a hardcoded `1e-5`, not this species'
     possibly-different `density_floor`).

     Verified directly (not just by reading the diff), against real ground
     truth: (1) real hermes-3's own dump satisfies quasineutrality exactly
     (`max|Ne - Nh+| = 2.22e-16` at t=0, `bsting_runs/helios_lowres_beuler_
     short`, single-ion-species case where `Ne` should equal `Nh+`
     identically) — confirming the *formula*, not just its Python
     transcription, is what real hermes-3 itself produces. (2) A synthetic
     two-snapshot trajectory with `Nh+`'s density perturbed between
     snapshots confirms the recomputed `Ne` tracks `Nh+` via the real
     quasineutral charge-balance formula exactly and changes between
     snapshots (proving it isn't frozen). (3) A second synthetic trajectory
     with `Nh+`'s momentum perturbed confirms the recomputed `Ve` matches
     the real zero-current formula to `0.0` absolute difference, changes
     over time, and that `NVe` is correctly absent from the written file
     while `NVh+` (h+ genuinely evolves momentum) is correctly present.
     All three round-trip correctly through `write_bout_dump` into the
     written NetCDF. `tests/validation_runs/
     trajectory_all_physics_curved_with_sheath` (the config `test_cli_run.py`
     exercises) never hit this bug in the first place — that reference uses
     `[e] type = evolve_density, evolve_momentum, evolve_pressure` (no
     closures at all), so this was a real, previously-unexercised gap: no
     existing validation run in this project's whole archive used
     `quasineutral`/`zero_current` on a species whose trajectory was then
     written out via `io/output.py` — the CLI end-to-end path onto a Helios-
     style config (task #139) was the first time this combination was ever
     actually run through the writer.

- **2026-07-16 (task #137-#139): real-run audit of a Helios G1600
  BOUT.inp found and fixed two real config-loader bugs, one of them a
  genuine dropped-physics bug, not just friction.** Prompted by the user
  running a real BOUT.inp (`$SCRATCH/bsting_runs/helios_lowres_beuler_short`,
  a real hermes-3 example with `[e] type = quasineutral, zero_current,
  evolve_pressure, anomalous_diffusion_3d`) through bsting_rf's own CLI and
  needing to fabricate `[Ne]`/`[NVe]`/`[Ve]` sections and add `function = 0`
  to `[Vh+]`/`[NVh+]` just to get it to load — sections/keys that don't
  exist anywhere in the real input hermes-3 itself consumes.
  1. **`[N{name}] source=`/`[P{name}] source=` (the real particle-fueling/
     heating source term, `evolve_density.cxx:126-132`/`evolve_pressure.cxx:
     135-142`) was being silently dropped** — `config/loader.py`'s
     `_FIELD_KNOWN_KEYS` never included `"source"`, so it just tripped
     `UnusedOptionWarning` and vanished; `physics/rhs.py` had no mechanism
     anywhere to inject a user-prescribed spatial source into
     `density_source`/`pressure_source` (only physics terms like
     collisions/anomalous diffusion ever wrote to those). This is not one
     of this project's documented "solver isn't PETSc, some knobs are
     inert" simplifications — it's a real missing feature that silently
     ran the user's Helios job with **zero particle/heat source** for its
     full 1000-timestep trajectory. Fixed: `SpeciesConfig.density_source`/
     `pressure_source` (new fields) hold the loader-evaluated, normalized
     (`Nnorm*Omega_ci` / `QE*Nnorm*Tnorm*Omega_ci` — the real C++'s own
     `source_normalisation`) source field; `_build_working_species` seeds
     `working[name]["density_source"]`/`["pressure_source"]` from them
     instead of a bare `0.0`, so every other physics term's own
     contribution still adds on top exactly as before. `evolve_density`/
     `evolve_pressure` already had a `source=` parameter wired to `ddt(N)`/
     `ddt(P)` — confirmed from their own docstrings, which already called
     out `[Ph+] source=` by name — so the only gap was the loader never
     actually reading and passing it through.
  2. **`load_initial_state` unconditionally required a `[N{name}]`/
     `[NV{name}]`/`[P{name}]` section with `function=` for every species,
     even electrons under `quasineutral`+`zero_current`** (density/
     momentum algebraically overwritten from the ion species every
     `rhs()` call — `physics/rhs.py::_resolve_closures` — so the initial
     value is a meaningless placeholder that real hermes-3 never even
     asks for; no such `[Ne]`/`[NVe]` section exists in the real input).
     Separately, a genuinely-evolved field with no explicit `function=`
     (real `[Vh+]`/`[NVh+]` have none) raised `LoaderError` instead of
     defaulting to zero, unlike real hermes-3's own `FieldFactory` (missing
     `function=` -> 0). Fixed: both cases (missing section, missing
     `function=` key) now default to an all-zero field instead of raising
     — same treatment applied to `[Vort]`'s own initial condition for
     consistency. Verified directly against the real, *unmodified*
     `bsting_runs/helios_lowres_beuler_short/data/BOUT.inp` (no fabricated
     sections, no added `function=0`): loads cleanly, `h+` picks up both
     `density_source`/`pressure_source`, `e` picks up `pressure_source`
     (via `` `Ph+`:source ``) with `density_source=None` (correctly, since
     `[Ne]` doesn't exist and isn't evolved), `h+` momentum and `e` density
     correctly come back all-zero instead of erroring. Existing loader
     end-to-end tests (`test_bout_inp_loader_end_to_end{,_full_physics}.py`,
     6 tests) still pass — no regression.
  3. **Noted but not fixed**: `low_n_diffuse_perp=true` (present on both
     `[h+]`/`[e]` in the Helios input) has no port anywhere in
     `physics/evolve_{density,momentum,pressure}.py` and wasn't previously
     documented as a gap in this file — added to the Core fluid equations
     table above. Likely small at the densities this project's grids
     operate at, but a real, currently-silent gap.
  All the *other* ignored options in the Helios job's warnings (`[solver]
  type=beuler`/`snes_type`/`ksp_type`/`pc_type`/`pc_hypre_type`/
  `lag_jacobian`/`use_coloring`/`max_nonlinear_iterations`, `[hermes]
  show_timesteps`, `bndry_par_all=parallel_neumann_o1`) were re-confirmed
  as intentional, already-documented simplifications (diffrax/Kvaerno5
  always replaces the PETSc beuler backend; Y-parallel boundaries always
  go through `physics/sheath_boundary_parallel.py`'s fixed formula rather
  than respecting the BOUT.inp string) — not bugs, left as-is.

- **2026-07-13 (latest, task #113-#118): widest-physics-combo validation
  found and fixed a real `collision_frequency` pipeline-ordering bug in
  `physics/rhs.py`.** Task #113 built the widest physics combination this
  project has run (task #112's `run_max_combo.py`: `combined_edge_physics_
  curved`'s neutral_mixed/reactions/recycling/collisions/vorticity/sheath
  combo, extended with `thermal_force`, `ion_viscosity`, `electron_
  viscosity`, `sound_speed`, and per-species `thermal_conduction` on
  `h+`/`e` -- never combined together before) and confirmed it ran clean
  (finite, stable) across all 5 `solve_phi` methods. Task #115 then built
  a real hermes-3 reference for this exact combo (`tests/validation_runs/
  full_physics_max_combo_curved/hermes3_reference/`) to get an actual
  accuracy number, not just a stability check -- this surfaced a genuine
  fast component-ordering exception in real hermes-3 itself
  (`thermal_force.cxx` finalizes `temperature` in its own `transform()`,
  so `sheath_boundary_parallel`'s later `setBoundary()` on that field
  fails unless `thermal_force`/`electron_viscosity`/`ion_viscosity` are
  listed *after* `sheath_boundary_parallel` in `components =`, not before
  as bsting_rf's own internal `rhs.py` pass ordering would naively
  suggest -- fixed in two iterations, see the BOUT.inp's own comments).

  **The comparison (task #117) found `e.*`, `h+.density`, `h.*`
  (neutral_mixed, matching its already-known ~1e-13→1e-10 floor), and
  `vorticity` all at machine precision -- but `h+.momentum` (2.670e-06
  abs) and especially `h+.pressure` (3.761e-05 abs, `4.065%` relative)
  were 5-6 orders of magnitude worse than `thermal_force`/`ion_viscosity`/
  `thermal_conduction`'s own isolated-parity tolerances (~1e-11 to
  1e-12 absolute each) -- a genuinely new discrepancy, flagged rather
  than silently accepted.**

  **Root-caused (task #118) by a chain of bsting_rf-vs-bsting_rf
  ablation, not guessing:** (1) an ablation of `thermal_force`/`ion_
  viscosity`/`electron_viscosity`/`sound_speed`/per-species `thermal_
  conduction` (each flipped off against the all-on baseline's own
  `rhs()`) found only `h+`'s own `thermal_conduction` produces a
  same-order-of-magnitude change in `h+.pressure`; (2) spatially
  locating the diff showed it spread almost uniformly across the *entire*
  domain (27927/29133 masked points, every y-plane comparable) rather
  than concentrated near the sheath boundary -- ruling out an initial
  hypothesis that `evolve_pressure()` was missing a sheath-consistent
  boundary override (a real, separate, pre-existing gap that turned out
  to be a red herring here, since `evolve_pressure`'s conduction flux
  already zeroes the boundary face via `bndry_flux=False` and the
  comparison mask already excludes boundary-adjacent cells); (3)
  comparing bsting_rf's own internal `kappa_par_h+` directly against real
  hermes-3's own dumped `kappa_par_h+` diagnostic (`[h+] diagnose = true`)
  found a **near-constant `~1.264x` ratio** (mean `1.264`, std `0.013`)
  with `P`/`N`/`T` matching exactly -- pinning the discrepancy entirely
  on `collision_frequency_h+` being `~21%` too small; (4) decomposing
  `collision_frequency_h+` into its three channels
  (`nu_ii` self, `nu_ei`-derived, `nu_in`-derived) at the single worst
  grid point and comparing the *exact* deficit against `hydrogen_charge_
  exchange_same_isotope`'s own `ion_rate` at that same point matched to
  **10 significant figures** (`4.645542720909933e-05` vs `4.64554272e-05`).

  **Root cause: `physics/rhs.py` computed `kappa_par`/`ion_viscosity`/
  `electron_viscosity` from `collision_frequency` *before*
  `_apply_charge_exchange` ran** -- and `hydrogen_charge_exchange.cxx`'s
  own port (`_apply_charge_exchange`) *also* adds to both species'
  `collision_frequency` (`add(ion1["collision_frequency"], ion_rate)`,
  ported faithfully), so `collision_frequency_h+` was read mid-
  accumulation, missing the charge-exchange contribution entirely. Real
  hermes-3 doesn't have this failure mode: `EvolvePressure`'s `kappa_par`
  is built in `ComponentScheduler`'s second ("finally") pass, which
  always runs after *every* component's first ("transform") pass
  regardless of listed component order (confirmed directly from
  `component_scheduler.cxx`) -- it never sees a partially-accumulated
  `collision_frequency`. bsting_rf's `rhs()` is a single fixed-order pass
  (per this project's own RHS design choice, see the project plan), so it
  has to get this ordering right explicitly instead. **Fix:** moved
  `_apply_ion_viscosity`/`_apply_electron_viscosity`/`_apply_thermal_
  conduction` to run *after* `_apply_ionisation`/`_apply_recombination`/
  `_apply_charge_exchange` in `physics/rhs.py`'s pipeline (matching real
  hermes-3's own validated component order too: `reactions` is listed
  before `thermal_force, electron_viscosity, ion_viscosity` in every
  combined-physics BOUT.inp this project has built). `thermal_force`
  itself doesn't read `collision_frequency`, so its position is
  unaffected.

  **Result:** `h+.momentum`/`h+.pressure` both dropped to machine
  precision (`1.45e-14`/`1.00e-17` abs at t0, `1.37e-14`/`1.03e-17` abs at
  t1 -- from `2.67e-06`/`3.76e-05`), matching every other field in the
  combo. The 8 directly-related isolated parity tests (`thermal_force`,
  `viscosity`, `thermal_conduction`, `collisions` x2) and the *full*
  `tests/parity/` suite (74 tests) all still pass -- zero regressions.
  Full diagnostic trail, per-channel numbers, and the fix writeup:
  `tests/validation_runs/full_physics_max_combo_curved/metadata.json`
  (`ablation_diagnostic`, `fix_implemented` keys).

- **2026-07-12 (task #108/#109/#110/#112): cross-validated
  warm-starting on two more grids, then consolidated the whole
  `solve_phi` method surface and resolved warm-starting's default.**
  Direct follow-up to task #104-#107 (below), per an explicit instruction
  to cross-validate before generalizing a large-grid-only result.
  (Task #112 note: the final hardcoded epsilon below did end up being
  `100` -- but that's a different claim than the pre-cross-validation
  "just pick `epsilon=100` as a universal default for every grid" plan
  this section's data below argues against. Post-cross-validation,
  `epsilon=100` only ever applies when `vorticity_chebyshev_warm_start`
  is on, which task #108's own data says should be off by default on
  small/cheap grids -- `epsilon` was re-picked afterward purely for
  margin from the `~0.3` stiffness edge on the grids where warm-starting
  *is* on.)

  **Cross-validation (task #108) reversed the naive "just pick
  `epsilon=100`-for-everyone" plan.** Small MMS grid
  (`diag_chebyshev_warm_start_
  sweep_small.py`, job 2868243): warm-starting is **consistently 47-53%
  SLOWER than baseline at every epsilon from `0.3` to `1e6`** -- the
  entire range that formed the large grid's safe plateau. Accepted step
  counts are identical to baseline at every epsilon (zero rejected steps
  anywhere), ruling out stiffness -- this is a fixed per-call bookkeeping
  overhead (the extra `phi_guess` field, its `ddt`, `chebyshev`'s own
  compute-graph shape changing with a nonzero `x0`) that a cheap/small
  solve can't amortize. Helios (`diag_chebyshev_warm_start_helios.py`,
  job 2868249, standalone-solve test since no real trajectory reference
  exists for that grid): mean cold/warm ratio `0.674` -- an even bigger
  win than the large W7-X grid's own `15-23%`. Coherent picture: the
  benefit scales with how expensive `chebyshev`'s own solve already is --
  net loss on cheap grids, growing net win on expensive ones. No single
  hardcoded `epsilon`, or even a single on/off default, is safe across
  every grid size tested.

  **Resolved (task #109/#110) by simplifying, not by picking one grid's
  answer as universal.** Two decisions, made together: (1) production
  interest is in the large/expensive grids this helps, so `chebyshev`
  warm-starting is now **default ON**, with a one-line cold-start
  override (`vorticity_chebyshev_warm_start: bool = True`) for small-grid
  users who measure a regression -- replacing the old `float | None`
  `vorticity_chebyshev_warm_start_epsilon` knob entirely; (2) `epsilon`
  is no longer user-tunable at all, hardcoded to `100`
  (`physics/rhs.py::_CHEBYSHEV_WARM_START_EPSILON`, revised task #112:
  `1.0` was the single best point measured, but it sits close to the
  `~0.3` edge where stiffness sets in; `100` gives two more orders of
  magnitude of margin from that edge for effectively the same speedup,
  still well within task #106/#107's confirmed-safe plateau -- zero
  rejected steps across a 1000x `dt0` range and a 5x trajectory-length
  range) -- since exposing a numerically-sensitive knob with only one
  validated value was config surface with no real optionality.
  `physics/state.py::seed_chebyshev_warm_start` now seeds `phi_guess`
  with a real `t=0` solve automatically (previously only done by hand in
  diagnostic scripts), wired into `cli/run.py` so real production runs
  get it for free.

  **Same pass also consolidated `solve_phi`'s production method surface
  from 8 choices to 5** (`dense`, `banded`, `chebyshev`,
  `dense_fixed_krylov`, `relax`), at the user's explicit request to
  reduce the number of options and reduce code clutter. Dropped from
  `RunConfig.vorticity_laplacian_method`/`physics/rhs.py`'s dispatch:
  `variational` (the same discretization `banded` already matches to
  machine precision, faster and exact -- no reason to expose both),
  `chebyshev_cg` (dominated by plain `chebyshev` -- nests a low-degree
  Chebyshev apply inside CG's own outer loop for no benefit over
  Chebyshev semi-iteration alone), `dense_preconditioned` (documented
  since task #98 as hanging under real `diffrax` trajectories, and
  superseded for its one legitimate standalone use case by
  `dense_fixed_krylov` at ~1/60th the time). Also collapsed the
  `chebyshev`/`chebyshev_adaptive` alias to just `chebyshev` (nothing but
  its own declaration used the alias name). The three dropped methods
  remain directly callable on `physics/vorticity.py::solve_phi` itself as
  validated numerical primitives -- `tests/parity/
  test_laplacian_variational_vs_dense.py` still exercises them directly
  -- only the production `RunConfig`/`rhs.py` wiring was trimmed.
  `RunConfig.validate()` now raises a clear error for any
  `vorticity_laplacian_method` outside the five, instead of silently
  falling through to the plain `dense` GMRES fallback (the previous
  `else` branch's behavior for an unrecognized string).

  Full detail, tables, and both cross-validation tables:
  `VORTICITY_SCALING_COMPARISON.md`'s task #108 section.

- **2026-07-12 (task #104): a real `chebyshev` efficiency win
  (tolerance tuning) plus two informative negative results
  (warm-starting, tried two different ways).** Direct follow-up to task
  #103's diagnosis (below): once the ~2x-more-iterations cost of task
  #97's always-adaptive tolerance was understood, the natural next
  question was whether that tolerance (`tol=1e-8`/`atol=1e-12`) was
  actually buying real accuracy, and whether `chebyshev` could be sped up
  further by warm-starting instead of solving from zero every call.

  **Tolerance tuning -- adopted.** A direct sweep on the real large grid
  (`diag_chebyshev_tolerance_sweep.py`) confirmed `chebyshev`'s accuracy
  vs `dense` is completely dominated by the `~0.94%` "variational"
  discretization floor (face-averaging bias, established earlier in this
  file), not by residual precision -- tightening past `~1e-4` buys
  nothing (`9.473e-03` at `tol=1e-4` vs `9.482e-03` at the old `tol=1e-8`,
  a 4th-significant-figure difference) while costing real time. New
  production defaults: `vorticity_chebyshev_tol=1e-4`/`vorticity_
  chebyshev_atol=1e-8` (own config fields, not shared with `vorticity_
  cg_tol`/`atol`, since CG's own tolerance/accuracy tradeoff wasn't
  independently verified to behave the same way). Confirmed in the full
  `diffrax` pipeline, not just the isolated solve: large-grid `chebyshev`
  `integrate()` dropped from `46.28s` to `~39s`, accuracy unchanged to 3
  significant figures -- and unexpectedly also sped up `dense_fixed_
  krylov`'s small-grid trajectory (its own `x0` seed uses the same
  `chebyshev` solve), `140.35s`/7 accepted steps -> `100.39s`/5 accepted
  steps.

  **Warm-starting, attempt 1 (fast-relaxation auxiliary State field) --
  decisive negative result.** Since `chebyshev` always starts from
  `x0=zeros`, warm-starting from the previous call's solved `phi` seemed
  like a natural further speedup. First implementation added a new
  auxiliary `State` field (`physics/state.py::add_phi_guess`) tracking
  the exact solve via fast relaxation (`ddt(phi_guess) = (phi_exact -
  phi_guess) / epsilon`), used as `x0` each call. Sweeping `epsilon` from
  `1e-8` to `1e-4` on the real large grid: **all 5 values timed out** at
  a 180-second per-config bound (vs the disabled baseline's `~39s`) --
  `diag_chebyshev_warm_start_sweep.py`, job 2868199. Root cause,
  correctly diagnosed by the user mid-investigation before the data even
  fully confirmed it: `phi` has no real physical `ddt` (it's an algebraic
  function of `Vort`, recomputed exactly every call) -- `diffrax`
  offers exactly one channel for carrying information between `rhs()`
  calls (the differentiated state `y`, updated only via literal
  integration), so making `phi_guess` part of `y` subjects it to the same
  step-size-accuracy machinery `diffrax` applies to real physics. A small
  `epsilon` (needed for genuinely useful tracking) reads to the
  integrator as a stiff fast mode, forcing pathologically tiny steps or
  failed Newton convergence to resolve a "dynamics" that was never
  physically real.

  **Follow-up (task #105) reversed this conclusion for the *frozen* case.**
  A second sweep (`1e-3` to `1e6`) found the stiffness threshold is set by
  the *smallest* step `diffrax` takes during its ramp-up from `dt0=1e-6`,
  not the trajectory's average step size -- `1e-3`/`1e-2` (both larger
  than the average `~2e-3` step) *still* timed out, and `1e-1` avoided a
  hard timeout but showed real stress (7 rejected steps, net slower than
  baseline). But `epsilon=1.0` and a **frozen** limiting case (`epsilon=
  1e6`, effectively `ddt=0`, seeded with a real `t=0` solve instead of
  zero) both completed cleanly (zero rejected steps) and were genuinely
  `12-15%` *faster* than the disabled baseline (`32.80s`/`33.86s` vs
  `38.70s`), accuracy unchanged. The frozen case nearly matches the
  actively-relaxing one, meaning almost all the benefit comes from having
  *any* decent non-zero starting guess, not from ongoing tracking -- a
  frozen `phi_guess` is mathematically a true constant (`ddt` exactly
  zero), carrying zero stiffness risk by construction. This is precisely
  the "carry the value forward without inventing fake dynamics" approach
  the user proposed.

  **Task #106 (finer sweep) found this is a wide plateau, not a single
  lucky point.** `epsilon=1.0` through `1e4` all land within `~1%` of
  each other (`32.5`-`32.9s`); `1.0` is the single best point but the
  safe region spans four orders of magnitude, with `0.3` sitting right at
  the edge (works, but with 2 rejected steps -- clearly more stressed).

  **Task #107 (two robustness checks, both `epsilon=1.0`) both came back
  positive.** Longer trajectories (no real hermes-3 reference exists past
  `t=0.01`, so timing/step-count only): the speedup persists out to 5x
  the original window (`17.3%` at `1x`, `17.7%` at `2x`, `10.2%` at `5x`)
  -- real erosion as `phi_guess` grows staler relative to the evolving
  state, but not a short-window artifact. Different `dt0` (the sharper
  fragility test -- is `epsilon=1.0` only safe because it exceeds the
  *specific* `dt0=1e-6` it was tuned against?): stayed completely safe
  (zero rejected steps) across a full `1000x` range (`1e-6` to `1e-9`),
  with the speedup *improving*, not degrading, at smaller `dt0` (`15.5%`
  -> `21.7%` -> `22.7%`) -- the opposite of the feared failure mode.

  Not yet cross-validated on other grids or adopted as the default --
  `epsilon=100` (centered in the confirmed-safe plateau) is the natural
  candidate if/when that happens -- see `VORTICITY_SCALING_COMPARISON.md`'s
  own TODO list for the full numbers and remaining open items.

  **Warm-starting, attempt 2 (`args`-based chunked integration) --
  avoids attempt 1's failure mode, hits a different one.** Following the
  user's own proposed fix -- don't put the hint inside the differentiated
  state at all -- `physics/rhs.py`'s `chebyshev` branch was extended to
  read a plain `phi` hint from `args` (diffrax's otherwise-unused
  per-call auxiliary channel), requiring the trajectory to be split into
  several separate `diffeqsolve()` calls (a genuine memory channel
  entirely outside `diffrax`'s own adaptive-stepping machinery, so it
  structurally cannot introduce stiffness). It doesn't -- but chunking has
  its own cost, and that cost dominates: sweeping `num_chunks` on the
  real large grid (`diag_chebyshev_chunked_warm_start.py`, job 2868204)
  showed accepted-step count scaling almost exactly linearly with
  `num_chunks` (`1`->`5` steps/`44.18s`, `2`->`10`/`78.38s`,
  `5`->`25`/`194.27s`, `10`->`40`/`368.11s`) -- `diffrax`'s adaptive
  step-size controller has to redo its own step-size ramp-up at the start
  of every chunk rather than amortizing across the whole interval, a
  structural cost that completely overwhelms any per-call Chebyshev-
  iteration savings the warm start itself provides. Accuracy stayed
  essentially unchanged across every chunk count, confirming the warm
  start doesn't change the converged answer -- it just fails, for a
  different reason than attempt 1, to speed up reaching it.

  **Bottom line**: the tolerance tuning is a genuine, adopted win
  (already the default). `args`-based chunked warm-starting is not
  recommended -- avoids stiffness structurally but its own step-size-
  rediscovery cost dominates. **Fast-relaxation warm-starting (tasks
  #105-#107) is a real, confirmed, robustness-tested win on this grid**,
  once `epsilon` clears a threshold (`~0.3`-`1.0`) -- not just in the
  fully frozen limit, but across a wide plateau (`epsilon=1` to `1e4`,
  `15-23%` faster on the large grid), confirmed to persist across longer
  trajectories and to stay safe across a `1000x` range of `dt0`.
  **UPDATE (task #108/#110/#112, above): cross-validation on the small
  grid found a consistent 47-53% slowdown across that same epsilon
  range -- the benefit is grid-dependent, not universal. Resolved as
  default ON with a cold-start override and a hardcoded `epsilon=100`
  (revised from an initial `1.0`, for more margin from the `~0.3`
  stiffness edge), not a user-tunable knob** -- see the task
  #108/#109/#110/#112 entry above this one for the final resolution. Full
  detail, tables, and the
  `VORTICITY_SCALING_COMPARISON.md`'s own dedicated section.

- **2026-07-12 (task #103): explained (not fixed -- nothing was
  broken) a ~42% `chebyshev` large-grid `integrate()` slowdown noticed
  between the task #101 rerun (46.28s) and the original benchmark
  (32.6s).** User asked to clear it up since an unexplained regression
  could plausibly worsen on larger grids. Direct, controlled, same-node
  comparison (`diag_chebyshev_timing_regression.py`, job 2868158) of the
  pre-task-#97 fixed-`degree=200` solve against the post-task-#97
  adaptive solve (task #97 made `"chebyshev"` always residual-check
  against `tol=1e-8`/`atol=1e-12` instead of trusting a fixed constant)
  found the adaptive version needs `degree_used=381` on this grid --
  essentially 2x the old fixed degree -- and the per-call timing ratio
  (8.88ms vs 4.44ms, both rock-stable across 5 repeats) matches that
  step-count ratio almost exactly. Both converge to the same answer
  (`rel_diff=7.3e-05`), confirming `degree=200` was already accurate
  enough -- the adaptive version is doing genuinely more work to
  formally satisfy a tolerance that was already effectively met, not
  fixing a real accuracy gap. **Correctly attributed to task #97's own
  intended safety tradeoff, not a bug or GPU noise** -- but a real cost
  that scales with a grid's condition number, so it's not safe to assume
  `chebyshev`'s measured speed on these grids generalizes to a harder
  one without checking. Documented in `VORTICITY_SCALING_COMPARISON.md`'s
  own Results section so it isn't mistaken for a mystery regression later.

- **2026-07-12 (task #101/#102): full 4-method (`dense`/
  `chebyshev`/`relax`/`dense_fixed_krylov`) re-comparison across 3 grids
  (small, W7-X "large", and a new third grid, Helios), plus a new
  matrix-free eigenvalue-bounds method needed to make that possible.**

  Methods updated: `banded` dropped (already dominated by `chebyshev`
  per the previous entry's own standing recommendation), `dense_fixed_
  krylov` added (just validated as diffrax-compatible). Small/large grid
  numbers (`run_scaling_comparison.py`, job 2868099) confirm `dense_
  fixed_krylov`'s accuracy advantage over `chebyshev` (~17x tighter than
  `dense` on the large grid, `5.48e-04` vs `9.38e-03`) comes at a real,
  now-measured cost in full `diffrax` trajectories: 2.5-4.6x slower
  `integrate()` time, sometimes more accepted steps too.

  Helios (nx=128/ny=60/nz=512, no real hermes-3 vorticity dump to
  validate against, per user decision evaluated via speed and accuracy-
  vs-`dense` only) surfaced two real findings beyond the headline
  comparison table (see `VORTICITY_SCALING_COMPARISON.md`'s own
  "Task #101/#102" section for full detail):

  1. `compute_laplacian_eigenvalue_bounds`'s exact dense-matrix-probe
     method (needed by `chebyshev`/`dense_fixed_krylov`) OOM'd on this
     grid's much larger per-plane size (32GB allocation attempt for a
     63488x63488 float64 matrix). Fixed with a new, genuinely matrix-free
     alternative, `compute_laplacian_eigenvalue_bounds_lanczos`
     (`operators/laplacian.py`) -- `num_iters` steps of the Lanczos
     algorithm (matvecs and `O(n)` vector arithmetic only), diagonalizing
     the resulting small tridiagonal matrix for Ritz-value estimates.
     Validated against the *exact* dense bounds on the W7-X grid first
     (`diag_lanczos_eigenvalue_bounds.py`) before ever being trusted on a
     grid too large to check directly -- a sweep found `lambda_min`
     converges much more slowly than `lambda_max` and needs `num_iters>=
     80` to safely contain the true value even with the `0.8`/`1.2`
     safety margins (the function's own default is `num_iters=100`,
     chosen from that data, not a guess -- and essentially free, since
     timing is dominated by one-time JIT compile, not iteration count).
  2. Even at `num_iters=100`, one specific Helios y-plane (`y=45`)
     produced a mathematically-impossible *negative* Ritz value for a
     confirmed-SPD operator, crashing downstream with a math domain
     error. Root-caused to loss of orthogonality in the plain Lanczos
     recurrence -- fixed with full (double) reorthogonalization against
     every previously-built Lanczos vector each step (still `O(n)`-per-
     step cost, utterly negligible next to the `O(n^2)` memory this
     function exists to avoid). Re-validated on W7-X first (unchanged
     results, no regression). **But `y=45` still failed even
     reorthogonalized** -- and *deterministically* so (escalating
     `num_iters` from 100 to 150 to 250 gave the exact same negative
     value each time, meaning the smallest Ritz value had already fully
     converged -- more iterations genuinely don't help). This points to
     a real structural/precision limit on this specific plane (Helios is
     separately documented, in `VORTICITY_SCALING_COMPARISON.md`'s "dense
     vs variational gap" section, as having `g11` drop several orders of
     magnitude right at the last interior x-point on every plane -- an
     extreme conditioning feature the W7-X validation grid doesn't
     have), not a fixable implementation bug. Handled with an explicit,
     loudly-logged skip (`chebyshev`/`dense_fixed_krylov` excluded for
     that plane only, `dense` unaffected) rather than crashing the whole
     run or silently continuing with an unsafe bound -- documented as a
     genuinely open limitation, not resolved here.

  Separately, an attempt to check `relax`'s own accuracy against `dense`
  on Helios (no real hermes-3 relax reference exists there either) gave
  an implausible `rel_vs_dense=1.0000` identically on every plane --
  traced to a real methodological mismatch, not a numerical bug:
  `relax`'s equation uses a *Neumann*-BC boundary treatment
  (`relax_potential_ddt_phi1`'s own real convention) while `dense`/
  `chebyshev`/`dense_fixed_krylov` solve the *Dirichlet*-BC problem --
  genuinely different boundary value problems for the same PDE, not
  expected to agree. `relax`'s own accuracy is validated elsewhere (the
  small/large grid tables, against a real hermes-3 `[relax_potential]`
  reference using the same Neumann convention on both sides) -- this
  grid just can't offer that same check without its own real hermes-3
  relax reference, a known, documented gap.

- **2026-07-12 (task #99/#100): found a diffrax-compatible
  high-accuracy method after all -- `dense_fixed_krylov`, a hand-rolled
  fixed-size Arnoldi/GMRES.** Direct follow-up to `dense_preconditioned`'s
  diffrax-incompatibility (previous entry below): rather than stop at
  "no GMRES-flavored method survives `diffrax`", two narrower hypotheses
  were tested. First, a plain fixed-depth defect-correction loop (``x_{k+1}
  = x_k + chebyshev_apply(b - apply_laplacian(x_k))``, no Krylov subspace
  at all, motivated purely by wanting a *static* iteration count) --
  standalone testing showed this **stalls**, shrinking the residual only
  ~0.4% over 10 steps (implied iteration-matrix spectral radius ~0.9996),
  because `apply_laplacian`'s operator is provably non-symmetric/non-normal
  and plain stationary (Richardson-style) iteration has no mechanism to
  compensate for that -- confirming GMRES's real *acceleration* (Krylov-
  subspace optimization), not just its preconditioner, is what made
  `dense_preconditioned` accurate.

  Second, instead of dropping Krylov-subspace optimization, a *real*
  Arnoldi process with the subspace dimension fixed in advance (static
  Python loop, no residual-based stopping --
  `operators/laplacian.py::solve_laplacian_dense_fixed_krylov`). This
  **worked**: standalone on the real curved grid, sweeping the Krylov
  dimension `m` from 5 to 30 gave smooth, real convergence -- `rel_vs_dense`
  `9.2e-3` (`m=5`) -> `2.8e-3` (`10`) -> `7.7e-4` (`20`) -> `1.2e-4`
  (`30`, `precond_degree=20`) -- closing `chebyshev`'s own ~0.94% gap by
  ~77x, for ~35ms/call (vs `dense_preconditioned`'s ~2.2-2.4s).

  Wired in as a real `"dense_fixed_krylov"` method (`solve_phi`,
  `build_rhs`, `compute_phi_trajectory`, `RunConfig`, mirroring
  `dense_preconditioned`'s own wiring) and tested end-to-end via the exact
  same cautious bounded-diagnostic methodology that caught
  `dense_preconditioned`'s hang: a plain forward `jax.jit(rhs)` warmup
  completed fast (job 2868035: build_rhs 3.82s, eager call 12.97s, jit
  warmup 10.98s, second call 0.018s) -- the same pattern
  `dense_preconditioned` showed right before it hung. But unlike
  `dense_preconditioned`, a real single `diffrax.integrate()` step
  **completed normally** (job 2868043: 92.60s, 4 accepted steps, 0
  rejected -- an entirely ordinary result), followed by
  `compute_phi_trajectory` also completing fine (15.93s).

  **This refines, rather than overturns, task #98's conclusion**: it isn't
  "any iterative correction on `dense`'s operator breaks `diffrax`" (the
  Richardson-iteration attempt also failed, but for a purely numerical
  reason unrelated to autodiff) -- it's specifically the *dynamic,
  residual-checked* control flow in `jax.scipy.sparse.linalg.gmres`'s
  `while_loop` that doesn't survive `diffrax`'s per-Newton-step autodiff.
  A statically-shaped Krylov correction (fixed dimension, fully unrolled)
  gets both real Krylov acceleration and `diffrax` compatibility.
  `"dense_fixed_krylov"` is now the best available accuracy/diffrax-
  usability tradeoff among the GMRES-flavored methods -- still newer and
  less battle-tested than `chebyshev`/`banded`/`relax` (only the small
  grid's single-step `diffrax` compatibility confirmed so far, not a full
  multi-step trajectory or the large grid). Full detail, including a
  parallel (currently inconclusive, needs redo) check of `relax`'s own
  accuracy against `dense`, in `VORTICITY_SCALING_COMPARISON.md`'s
  matching section.

- **2026-07-12 (task #96/#97/#98): built `dense_preconditioned`
  as a real `solve_phi` method (GMRES on `dense`'s own equation,
  Chebyshev-preconditioned), made `chebyshev`/`chebyshev_adaptive` true
  aliases (always residual-checked, no more silent fixed-degree
  under-convergence risk), and found `dense_preconditioned` does not
  work inside real `diffrax` trajectory integration.**

  Following the accuracy verdict below (`dense` beats `variational`/
  `chebyshev`/`banded` by 4-9x against the true continuum solution,
  growing with resolution, and no energy-functional-based method can
  ever exactly reproduce `dense`'s non-symmetric operator): rather than
  continuing to chase `energy_functional`'s own discretization accuracy
  (two rigorous attempts already failed on real grids, see below), solve
  `dense`'s own equation directly via matrix-free GMRES
  (`apply_laplacian`), preconditioned by Chebyshev semi-iteration on
  `energy_functional`'s cheap SPD structure -- never solving the
  energy-functional equation itself, only using it to accelerate GMRES's
  convergence on the harder, non-normal `dense` operator.

  Standalone, this is a clean win: matches `dense` to ~9e-5 relative on
  the real curved production grid (`diag_gmres_monolithic_precond.py`),
  three to four orders of magnitude tighter than `variational`/
  `chebyshev`/`banded`'s own ~1% gap, since there's no discretization
  difference at all -- just a better-preconditioned solver for the
  identical equation. First implementation (`solve_laplacian_dense_
  preconditioned`, `operators/laplacian.py`) split the solve per-y-plane
  in a Python loop (mirroring `solve_laplacian_per_plane`); this passed
  correctness tests but was severely slow (parity suite 364s vs a
  178s baseline) because `jax.scipy.sparse.linalg.gmres`'s callable
  `matvec`/`M` arguments are JIT-cache-keyed by closure *identity*, and a
  fresh closure got built every loop iteration, forcing one recompile per
  plane. Since `apply_laplacian`/`energy_functional` have no y-coupling
  at all, refactored to a **monolithic** single GMRES call over the whole
  `(nx,ny,nz)` block -- compiles once regardless of `ny`, dropped the
  parity suite to 235s, same ~9e-5 accuracy confirmed via the two new
  tests in `tests/parity/test_laplacian_variational_vs_dense.py`.

  **Then, re-evaluating it inside the real speed/accuracy scaling
  comparison (task #98) surfaced a critical negative result**: a bare
  `jax.jit(rhs)` warmup call (no differentiation) with `dense_
  preconditioned` completes in seconds
  (`diag_dense_preconditioned_in_rhs.py`: build_rhs 3.83s, eager call
  6.56s, jit warmup 5.78s, second call 0.047s) -- but a single
  `diffrax.integrate()` step did not return after 20+ minutes
  (`diag_dense_preconditioned_integrate.py`, job 2867907, cancelled at
  its 20-minute bound with zero further output), matching the original
  symptom that first surfaced this (`run_scaling_comparison.py` job
  2867485 killed by its 2-hour SLURM time limit, stuck on exactly this
  method on the small grid, having never completed even one trajectory
  step, while `dense`/`chebyshev`/`banded`/`relax` each finished their
  full 10-step trajectory in 27-31s). Root cause: `diffrax`'s implicit
  `Kvaerno5` solver differentiates through the entire `rhs()` every
  Newton iteration, and `dense_preconditioned` nests one iterative solve
  (GMRES) inside another (the Chebyshev preconditioner) -- autodiff
  through that structure does not scale, unlike `chebyshev`'s
  single-level iteration or `banded`'s direct solve. This is the same
  *class* of failure already seen with `chebyshev_cg` (task #83, stalled
  25+ minutes inside `diffrax`) -- nesting an iterative solve inside
  `diffrax`'s per-Newton-step autodiff defeats a clean per-call speed win
  measured in isolation.

  **Verdict, reflected in both docs and code**: `dense_preconditioned` is
  real and useful for a direct/standalone `solve_phi` call (a one-off
  high-precision phi solve, or a trusted reference), documented as such
  in `solve_phi`'s own docstring and `RunConfig.vorticity_dense_
  preconditioned_degree`'s comment in `config/schema.py` -- but is
  explicitly warned against for `config.vorticity_laplacian_method` in a
  real `diffrax`-driven run. `run_scaling_comparison.py`'s `METHODS` list
  excludes it from the diffrax-trajectory comparison for this reason (a
  comment there explains why). Full detail in
  `tests/validation_runs/vorticity_methods_trajectory_comparison/
  VORTICITY_SCALING_COMPARISON.md`'s dedicated section.

  Separately, made `"chebyshev"`/`"chebyshev_adaptive"` true aliases
  (task #97): both now always run the residual-checked adaptive solve,
  never a bare fixed `degree=200` with no convergence check -- previously
  shown safe on the two grids tested here, but a silent
  under-convergence risk on any future, untested grid. A pure safety
  change: rerunning the small-grid comparison post-change gives
  `chebyshev` phi max rel `3.570e-07`, matching the pre-change
  `3.532e-07` to within ordinary solver noise.

- **2026-07-12: tried and reverted a SECOND accuracy fix --
  higher-order (4-point) face reconstruction, a genuinely mixed result
  (not uniformly bad like the harmonic-mean attempt, but a net negative
  for realistic/production scenarios), also kept here for the record.**
  Motivated by the harmonic-mean revert's own conclusion (the problem is
  a smooth-coefficient face-averaging error, needing a fix appropriate
  for *smooth*, not discontinuous, coefficients). Implemented a purely
  linear, Taylor-based 4-point (cubic Lagrange) face reconstruction --
  ``D_face = (9*D[i]+9*D[i+1]-D[i-1]-D[i+2])/16``, exactly eliminating
  the ``O(h^2)`` truncation term (unlike the 2-point average) with no
  nonlinear bias of the kind that sank harmonic averaging -- for the
  ``C*g11``/``C*g33`` diagonal terms, with the existing exact boundary-
  adjacent-face treatment preserved unchanged (bug #2's fix).

  Tested the same rigorous way (sharp near-boundary MMS study, the
  combined-realistic accuracy verdict, and the real Helios grid):

  - Sharp boundary-layer MMS test: **improved** at coarse resolution
    (`n_free_x=16`: `4.65e-2` vs baseline `5.43e-2`; `n_free_x=32`:
    `1.11e-2` vs `2.00e-2`, ~45% reduction) but **got worse** at finer
    resolution (`n_free_x=128`: `1.82e-3` vs `1.14e-3`, ~60% larger;
    `n_free_x=256`: `5.96e-4` vs `4.73e-4`, ~26% larger).
  - `mms_accuracy_verdict.py`: `dense`/`variational` error ratio improved
    at `n_free_x=16,32` (`3.32x`/`4.24x` vs baseline `4.09x`/`5.10x`) but
    worsened at `n_free_x=64,128,256` (`6.76x`/`8.53x`/`9.44x` vs baseline
    `5.71x`/`7.01x`/`8.56x`).
  - **Real Helios grid (the deciding evidence)**: mean dense-vs-
    variational gap across 5 y-planes rose from `1.34%` to `2.26%` --
    three of five planes markedly worse (`y=15`: `2.56%` vs `0.62%`;
    `y=30`: `3.62%` vs `1.11%`; `y=45`: `2.29%` vs `0.66%`), only the
    already-best plane (`y=0`) staying roughly flat.

  **Conclusion**: a real, non-uniform tradeoff, not simply wrong like
  harmonic mean -- but a net negative for the resolutions this project's
  actual production grids run at. Likely explanation: the wider 4-point
  stencil samples the coefficient `1.5*dx` from the face (vs `0.5*dx` for
  the 2-point average) -- trading a smaller leading-order truncation
  term for greater exposure to the coefficient's own local curvature,
  which only pays off once `dx` is small enough that this wider sampling
  region is itself well inside a locally-smooth regime. This project's
  real grids operate in a pre-asymptotic regime (already established via
  self-convergence-rate measurements earlier in this file), not deep
  enough into that asymptotic limit for the 4-point fix's benefit to
  outweigh its cost. **Reverted** to plain 2-point arithmetic averaging;
  full test suite (10/10) re-confirmed passing. Diagnostics archived as
  `mms_boundary_layer_slurm-2867419_4point_REVERTED.out`,
  `mms_accuracy_verdict_slurm-2867420_4point_REVERTED.out`,
  `diag_helios_slurm-2867421_4point_REVERTED.out`.

  **Where this leaves the investigation**: two different, rigorously-
  derived, empirically-tested attempts at improving `variational`'s
  accuracy toward the true solution (harmonic mean, then higher-order
  linear reconstruction) have now both failed on real production-scale
  grids, for two different reasons. This suggests the gap may be more
  fundamental to choosing a face-averaged/finite-volume-style
  discretization at all (any single scalar face value, however cleverly
  constructed, discards information a pointwise method like `dense`
  never needs to throw away) than either attempt anticipated -- a
  genuinely harder problem than "pick a better averaging formula."

- **2026-07-11: tried and reverted a harmonic-mean face-
  averaging fix for `energy_functional`'s accuracy gap -- a real,
  rigorous attempt that turned out to make things worse, kept here for
  the record.** Motivated by the accuracy-verdict/chebyshev-tolerance
  findings just above (the gap is a genuine discretization property, not
  a solver-tolerance issue) and the user's explicit request to look into
  improving `energy_functional`'s discretization itself. Derived from
  first principles: for two adjacent cells with piecewise-constant
  diffusivity `D1`, `D2` (`D=C*g11`) sharing a face, with a free
  interface value, minimizing the resulting two-piece energy gives the
  *exact* minimum with a harmonic-mean face coefficient
  (`D_h=2*D1*D2/(D1+D2)`), not the arithmetic mean this project's code
  used -- this is the standard, textbook-correct choice for finite-
  volume schemes with a genuinely discontinuous diffusivity (Patankar's
  classic control-volume heat-conduction result). Implemented for both
  diagonal terms (`g11`, `g33`) and tested directly on the sharp
  near-boundary `g11`-drop MMS scenario
  (`mms_convergence_study_boundary_layer.py`, motivated by the real
  Helios grid's own behavior there).

  **Result: made accuracy *worse* at every resolution tested** (`~1.5-2x`
  larger `variational` error than plain arithmetic averaging throughout,
  e.g. `7.95e-2` vs `5.43e-2` at `n_free_x=16`, `6.99e-4` vs `4.73e-4` at
  `n_free_x=256`). Root cause, found via Taylor expansion: harmonic
  averaging is only the *correct* face coefficient when the underlying
  coefficient is genuinely piecewise-constant/discontinuous across the
  face. This project's metric coefficients are smooth (even where
  locally steep) -- for a smooth `D(x)`, the harmonic mean of
  `D(x0-h)`/`D(x0+h)` carries an extra bias term
  `-h^2*(D'/D)^2` relative to the true midpoint value that plain
  arithmetic averaging does not have (arithmetic mean is the unbiased
  `O(h^2)` Taylor approximation of `D` at the midpoint for any smooth
  `D`); that extra bias is largest exactly where `D` varies steeply
  (large log-derivative) -- precisely the boundary-layer scenario this
  was meant to fix. **Reverted** to plain arithmetic averaging (matching
  the already-validated four-bug-fixed state); full test suite (10/10)
  re-confirmed passing after the revert. Diagnostic output kept as
  `mms_boundary_layer_slurm-2867369_harmonic_attempt_REVERTED.out` for
  the record -- a genuine, rigorously-tested negative result, not a
  discarded guess.

- **2026-07-11: checked whether chebyshev's preset degree/
  tolerance is limiting its accuracy (user's direct question, following
  the accuracy-verdict finding below) -- answer: no, empirically and
  decisively.** `solve_phi(method="chebyshev")` uses a hardcoded fixed
  `degree=200` with no convergence check at all (`chebyshev_adaptive` is
  the tolerance-checked variant, but isn't the default). The exact
  eigenvalue-based formula (`required_chebyshev_degree`) initially looked
  concerning: the large production grid's condition number
  (`kappa~1555`, vs only `~14` on the small grid) needs 286-559 Chebyshev
  iterations to reach `tol=1e-6..1e-12` by the classical worst-case error
  bound -- more than the fixed 200 default, suggesting real, fixable
  under-convergence.

  Direct empirical measurement on the real large grid
  (`diag_chebyshev_degree_sweep.py`) tells a different story: sweeping
  `degree` from 50 to 1500, `chebyshev`'s answer vs a tightly-converged
  `variational`(CG, `tol=1e-13`) reference is **already flat at 0.0072%
  by degree=50** and does not improve *at all* through degree=1500 --
  chebyshev's own iterative convergence is essentially instantaneous for
  this actual right-hand side, nowhere near the pessimistic worst-case
  bound (a well-known property of Chebyshev/Krylov worst-case bounds --
  conservative for a generic, non-adversarially-aligned right-hand side).
  `chebyshev`'s gap vs `dense` (0.9383%) is nearly identical to CG's own
  gap vs `dense` (0.9392%, `mms_accuracy_verdict.py`'s already-established
  discretization-level floor) -- confirming the entire gap is the
  `energy_functional` discretization's own face-averaging sensitivity to
  sharp/curved coefficients (already root-caused above), not a
  solver-tolerance issue. **No code change made** -- raising the default
  degree, or switching to the adaptive tolerance-checked variant, would
  not move this number at all, confirmed by direct measurement rather
  than assumed. Diagnostics archived as `diag_chebyshev_required_degree.py`
  /`diag_chebyshev_degree_sweep.py` and their `*_slurm-*.out` outputs.

- **2026-07-11: answered a different question than the residual-
  gap investigation below -- not "why do dense and variational disagree"
  but "which one is more accurate to the TRUE physical phi" (user's
  explicit reframing).** Every MMS study in this investigation already
  computed each method's own error against the exactly-known `phi_exact`
  (not just mutual disagreement); a dedicated, consolidated test
  (`mms_accuracy_verdict.py`, combining every realistic effect validated
  individually elsewhere -- 2D x/z-varying g11/g33/g13/J/C at real-grid-
  matched amplitudes, plus a sharp near-boundary g11 drop) makes this
  explicit: **`dense` is more accurate than `variational` at every
  resolution tested, by a margin growing from 4.1x to 8.6x as resolution
  increases (16 to 256 free x-points)**. `dense`'s own convergence rate
  stays cleanly pinned at 2nd order throughout (2.43/2.04/2.01/1.98)
  while `variational`'s degrades below 2nd order (2.11/1.88/1.71/1.69) on
  this realistic geometry -- a direct, quantified consequence of the
  face-averaging sensitivity root-caused in the entry immediately below.
  Full results and interpretation in `VORTICITY_SCALING_COMPARISON.md`'s
  new "Accuracy verdict" section; raw output archived as
  `mms_accuracy_verdict_slurm-2867329.out` alongside
  `mms_accuracy_verdict.py`.

- **2026-07-11: pushed further on the residual ~0.94% W7-X-grid
  dense-vs-variational gap, at the user's explicit request ("I am
  convinced we're missing something here") -- root-caused it as an
  inherent finite-volume-vs-finite-difference property, not a fifth bug.**
  Three further checks, in order:

  1. **A much larger, independent real grid** (`helios_test_4`,
     `/scratch/gpfs/mc9352/bsting_runs/helios_test_4/helios_jul1_fixed.nc`,
     nx=128/ny=60/nz=512, 124 free x-points -- ~4x finer than the W7-X
     example grid, a genuinely different stellarator equilibrium). Direct
     `solve_phi(dense)` vs `solve_phi(variational)` on 5 y-planes (a
     synthetic `Omega` since this run's own dump has no `Vort` field --
     the real geometry is what's under test, not physics validation):
     gaps of 0.11%/0.62%/1.11%/0.66%/4.20% (mean 1.34%) -- same order of
     magnitude as the smaller grid despite far finer resolution, with the
     largest gaps correlating with a genuine feature of this grid: `g11`
     drops several orders of magnitude specifically at the very last
     interior x-point before the outer boundary, on every y-plane tested.
  2. **A targeted synthetic MMS test reproducing that exact mechanism**
     (`mms_convergence_study_boundary_layer.py`): `g11` dropping several
     orders of magnitude in a *sharp* (tanh, width 0.03*Lx) transition
     right at the boundary showed a genuinely noisy, non-monotonic
     convergence rate for `variational` (1.07 -> 2.19 -> 1.94 -> **1.27**
     -> 1.62, dipping then recovering) even out to 512 free x-points --
     initially alarming, since a real bug could look like this.
  3. **The same test with a gentler (width 0.10*Lx) transition** -- same
     order-of-magnitude coefficient drop, just spread over a wider,
     better-resolved region -- converged **completely cleanly**: rates
     climbing monotonically 1.56 -> 1.69 -> 1.82 -> 1.91 toward 2.0, zero
     noise or dips, at every resolution tested.

  **Conclusion**: the noisy rate in check 2 was an ordinary artifact of
  under-resolving a *sharp* coefficient feature relative to the grid
  spacing at that resolution -- not a structural bug. This is an
  inherent, well-known property of `energy_functional`'s finite-volume/
  energy formulation specifically: it needs face-*averaged* coefficient
  values (`g11_face = 0.5*(g11[i]+g11[i+1])`, etc.), which are a poor
  approximation of the true face value wherever the coefficient has high
  local curvature relative to the grid spacing. `apply_laplacian`
  ("dense") never averages at all -- it's a pure pointwise finite-
  difference method, reading each coefficient at a single index -- so it
  isn't sensitive to this in the same way, which is exactly why `dense`
  stayed clean (or even super-convergent) throughout while `variational`
  alone showed the transient noise. This fully explains both why the
  Helios grid (much more extreme coefficient curvature, especially near
  its own outer boundary) shows a larger and more variable gap than the
  W7-X grid, and why that gap is still resolution-limited, not a coding
  defect: refining the grid (or, if ever needed, switching `variational`
  to a less face-average-sensitive scheme) would shrink it further; nothing
  in `energy_functional` itself needs to change.

  All diagnostic scripts and raw SLURM output archived under
  `tests/validation_runs/vorticity_methods_trajectory_comparison/`
  (`diag_dense_vs_variational_helios.py`, `diag_helios_slurm-2867280.out`,
  `mms_convergence_study_boundary_layer.py`, and the three
  `mms_boundary_layer_slurm-*.out` files for the sharp/finer/gentle
  variants).

- **2026-07-11 (task #91/#92/#93/#94): found and fixed four real
  structural bugs in `energy_functional`, superseding the "48.1%/7.9% is
  a legitimate discretization-choice floor" conclusion below.** The
  previous entry's self-correction fixed a *metric* bug (pointwise vs
  global relative-error normalization) and, after that fix, concluded the
  remaining `48.1%`/`7.9%` dense-vs-variational gap was itself legitimate
  -- a real, converging, but sizeable discretization-difference floor.
  The user pushed back again, on sound mathematical grounds: two methods
  solving the same continuum equation should have mutual disagreement
  bounded by the sum of each one's own discretization error against the
  true solution, and a multi-percent gap at moderate resolution is
  implausible for two genuinely convergent, consistent discretizations --
  this time warranting method-of-manufactured-solutions (MMS)
  convergence-*rate* studies, not just a magnitude check.

  This found four real bugs in `energy_functional`
  (`operators/laplacian.py` -- see that function's own docstring for full
  detail of each):

  1. **g33/cross-column contamination**: the `g33` energy term squared an
     x-averaged z-derivative (needed for the separate cross/`g13` term),
     introducing spurious diagonal coupling with no physical basis --
     present even at `g13=0`, confirmed via numerical stencil probing
     (extracting the exact discrete operator via `jax.grad` at unit basis
     vectors, compared against a known-correct textbook central-
     difference stencil).
  2. **Boundary half-cell error**: the Dirichlet BC was placed a
     half-cell too far into the domain relative to `apply_laplacian`'s
     own validated ghost-point-reflection convention -- verified via
     sympy symbolic differentiation of the correct boundary stencil
     coefficient.
  3. **Cross-term z-offset**: the `g13` cross term multiplied two
     derivative estimates centered at different z-locations (a z-face vs
     a z-cell-center) -- invisible for constant coefficients (cancels
     under periodic summation) but a real, non-canceling bias once
     coefficients vary in z, exactly the case on any real curved grid.
  4. **g33 coefficient z-offset**: the same location-mismatch pattern as
     bug 3, in the `g33` term's own coefficient (`g33`/`C`/`J` read at the
     z-cell-center instead of the z-face its paired derivative lives at)
     -- only exposed once coefficients were tested varying in *both* x
     and z simultaneously, matching the real curved grid's actual metric
     variation (no earlier test, including the fix for bug 3, varied
     coefficients in more than one direction at once).

  Each bug was found via a consistent, rigorous methodology (numerical
  stencil probing to extract exact discrete operators, MMS convergence
  studies to verify 2nd-order convergence empirically, sympy symbolic
  differentiation to verify hand-derived coefficient corrections before
  implementing them) -- see `tests/validation_runs/
  vorticity_methods_trajectory_comparison/mms_convergence_study*.py` and
  `probe_energy_functional_stencil.py`.

  **Result**: flat/uniform-coefficient grids now agree with `dense` to
  machine/solver-tolerance precision (`~1e-9` to `7e-12` relative, was
  `45-48%`); the real curved W7-X grid's gap dropped from `7.9%` to
  `0.94%`, confirmed both via a direct single-solve diagnostic and a full
  production trajectory rerun (`phi` max-rel `9.37e-03`, job 2867226,
  full numbers in `VORTICITY_SCALING_COMPARISON.md`).

  **The residual ~0.94% curved-grid gap, investigated further and
  confirmed legitimate, not a fifth bug**: every synthetic mechanism test
  (metric varying in x, in z, in both simultaneously, with/without a
  varying Jacobian, with/without a varying physical coefficient `C`) now
  converges cleanly at 2nd order. Two independent lines of evidence
  explain the residual's magnitude without invoking a further bug: (a) a
  symbolic MMS test with amplitudes matched to the real grid's own
  measured coefficient variation (g11 ~2.5x range, g33 ~3.8x, C ~75%,
  varying in both x and z) reproduces a matching ~1% gap at the real
  grid's own resolution while still converging cleanly; (b) an
  assumption-free self-convergence (Richardson-style) study using *only*
  real grid/Vort data at subsampled resolutions (no manufactured
  solution, no differentiation of real data) shows the mutual gap's own
  convergence rate climbing smoothly toward 2.0 (`0.48 -> 1.53` across
  two halvings) -- the signature of a pre-asymptotic, not-yet-fully-
  resolved regime, not what a remaining structural bug would look like
  (flat/negative/erratic rate). Shrinking this further requires refining
  the real production grid's own radial resolution, not a further code
  change.

  **Consolidation done alongside this fix**: `test_laplacian_variational_
  vs_dense.py`'s tolerances tightened from `0.65`/`0.12` (and a separate
  `chebyshev_cg` check's `0.6`) to `1e-6`/`0.02`/`1e-6`, matching the
  actually-measured post-fix numbers with reasonable margin -- these
  loose tolerances would not have caught any of the four bugs above if
  they regressed. Full existing test suite (10/10) passes throughout.
  `VORTICITY_SCALING_COMPARISON.md` updated in place with the corrected
  numbers and full bug-fix history.

- **2026-07-11 (task #89/#90): boundary-condition survey +
  two-grid speed/accuracy/scaling comparison, with a self-correction
  worth recording in its own right.** Full methodology, current numbers,
  and future grid-size entries now live in a dedicated living document,
  `tests/validation_runs/vorticity_methods_trajectory_comparison/
  VORTICITY_SCALING_COMPARISON.md` -- this entry summarizes the headline findings
  and the correction.

  **BC survey**: bsting_rf implements hermes-3's *default* PETSc x-
  boundary convention for phi (fixed zero-Dirichlet on `phi_plus_pi`),
  correct for every config actually validated here, and compatible with
  `dense`'s static-factorization assumption even under a time-varying
  `Pi_hat` (only the boundary RHS value changes, never the matrix).
  `blob2d-te-ti` (one of hermes-3's three canonical examples) uses a
  different flag (`INVERT_SET`) giving a different effective Dirichlet
  target -- a real, currently-unimplemented gap, though a structurally
  easy one (still just a different `dirichlet_value`). A genuinely
  nonzero-flux Neumann condition is the one BC type that would force
  `dense` to rebuild its factorization or need `chebyshev`/`banded`'s
  energy functional extended -- unused by any current example.

  **Self-correction (important)**: the first pass through this
  comparison reported `phi`'s relative error for `chebyshev`/`banded`
  vs `dense` at up to 481% (small grid) / 4660% (large grid), and
  concluded this was primarily a curvature (`g13`) effect. The user
  pushed back with a sound mathematical objection: `dense` and
  `chebyshev`/`banded` ("variational") both claim to solve the same
  continuum equation, so their mutual disagreement should be bounded by
  the sum of each method's own discretization error against the true
  solution -- a multi-hundred-percent gap at modest resolution is
  implausible for two convergent, consistent discretizations, and
  warranted checking `energy_functional`'s actual math rather than
  accepting the number. That check found the real bug: not in
  `energy_functional`, but in this comparison's own relative-error
  metric, which normalized *pointwise* (dividing by the local hermes-3
  reference value at each point before taking the max) -- unstable
  wherever the reference field crosses zero (`phi`'s initial condition
  is oscillatory), inflating the ratio explosively at one
  unrepresentative near-zero-crossing point while the real, uniform
  absolute error stayed ordinary. Confirmed via a direct, single-
  evaluation `solve_phi(dense)` vs `solve_phi(variational)` comparison
  (`diag_dense_vs_variational_direct.py`), using this project's own
  already-*trusted* `tests/parity/test_laplacian_variational_vs_dense.py`
  methodology (global max-normalized relative error) and this
  trajectory's own `Vort`/pressure snapshots: the real gap is **48.1%**
  (small grid) / **7.9%** (large grid) -- matching that pre-existing
  unit test's own independently-measured numbers on these same two grids
  almost exactly. `energy_functional`'s math is correct; the metric was
  the bug. `run_scaling_comparison.py` fixed to use the same global
  max-normalized convention throughout.

  **Corrected headline numbers** (full table in `VORTICITY_SCALING_COMPARISON.md`):
  `dense` remains the most accurate match to real hermes-3 (`phi` rel
  error `6.1e-09`/`9.0e-05` on small/large grids); `chebyshev`/`banded`
  agree with *each other* to ~7-8 significant figures at both sizes
  (both correctly solving their own equation) but differ from `dense`'s
  answer by the `48.1%`/`7.9%` discretization-choice gap above; `relax`
  is the most accurate against its own separate real hermes-3 reference
  at both sizes (`phi` rel error `1.7e-10`/`2.0e-08`). `banded` scales
  far worse than every other method (build `14.6x`, per-call `71.6x` for
  a 144x grid-size increase, vs `dense`/`chebyshev` both under `6x`) --
  consistent with its forward/back-substitution being a genuinely serial
  `jax.lax.scan`, a poor GPU workload, and confirms (independently of
  the metric bug above) that `banded` should not be used.

  **Also corrected**: the "curvature effect" explanation for the
  dense-vs-variational gap does not survive the corrected numbers --
  the *flatter*, zero-curvature small grid actually shows the *larger*
  gap (48.1% vs 7.9%), the opposite of what a pure-curvature story
  predicts. The small grid is also much coarser in x (4 free x-points
  vs 32), and resolution is the more likely dominant factor (matching
  `test_laplacian_variational_vs_dense.py`'s own original docstring,
  which already attributed gap size to resolution, not curvature). The
  two grids tested don't cleanly separate resolution from curvature --
  flagged as an open question for a future grid pair in
  `VORTICITY_SCALING_COMPARISON.md`, not asserted as settled.

  **Recommendation, unchanged in substance**: `dense` for accuracy when
  its `O(n^2)` memory fits; `chebyshev` as the scalable fallback (its
  gap from `dense` is a real discretization-choice floor, not a
  chebyshev-specific error -- confirmed by `banded` landing on identical
  numbers via a completely different, non-iterative solve); `relax` for
  maximum speed/robustness with its own equation and precision floor;
  `banded` and `chebyshev_cg` not recommended.

- **2026-07-11 (task #85/#86/#87/#88): first real end-to-end
  diffrax time-integration comparison across vorticity/phi solve
  methods, post-task-#82 fix -- validated across every evolved state
  variable, not just `phi`.** Direct follow-up to task #82: now that the
  real large-grid-hang cause is fixed, actually run bsting_rf's own
  `diffrax` trajectories (curved W7-X grid, `Kvaerno5`, 10 steps,
  `t=0..0.01`, `trajectory_all_physics_curved_longer`'s full physics
  package: h+/e density+momentum+pressure, collisions,
  diamagnetic_drift_fci, h+ anomalous_diffusion_3d, vorticity) starting
  from hermes-3's own `t=0` state, and diff every saved step against the
  real hermes-3 dump for every field (`Nh+/NVh+/Ph+/Ne/NVe/Pe/Vort`, plus
  `phi` recomputed via `compute_phi_trajectory`). A new matched real
  hermes-3 `relax_potential` reference (`relax_potential_all_physics_
  curved`, task #84 -- identical physics package, `[vorticity]` swapped
  for `[relax_potential]`) was built since `relax` solves a genuinely
  different equation and needs its own ground truth.

  **Methods tried**: `dense`, `chebyshev_cg` (task #62/#83, newly wired
  this session), `relax` (task #71), `banded` (task #59), standalone
  `chebyshev` (task #65/#68). Results (`tests/validation_runs/
  vorticity_methods_trajectory_comparison/`):

  | method | build | integrate (10 steps) | species/vorticity accuracy | phi accuracy |
  |---|---|---|---|---|
  | `dense` | 1.72s | 43.65s | excellent, ~1e-9 to 1e-12 abs | diverges to O(1) by t=0.01 |
  | `relax` | 0.00s | 28.88s | excellent, ~1e-9 to 1e-14 abs | excellent, ~1e-14 abs |
  | `chebyshev` | ~~51.16s~~ **4.63s** (fixed, see below) | 33.29s | moderate, ~1e-6 to 1e-7 abs | diverges to O(1000) |
  | `banded` | 33.22s | 136.14s | same as `chebyshev` (see below) | same as `chebyshev` |
  | `chebyshev_cg` | -- | **stalled 25+ min, zero output**, killed by 30-min job limit | -- | -- |

  **`chebyshev_cg` dropped.** CG's own outer loop has a data-dependent,
  in-practice-unbounded iteration count (`vorticity_cg_maxiter` defaults
  to `None`), and every evaluation gets differentiated via `jax.jvp`
  inside `diffrax`'s nested Newton/GMRES -- a slow-converging CG solve
  multiplies badly under that structure. This is the *first* time
  `chebyshev_cg` was ever run inside real `diffrax` integration (task
  #83 only wired the config option; its own validation was a standalone,
  non-differentiated flat-grid unit test). An initial diagnostic
  (`diag_chebyshev_cg.py`) appeared to show zero CG progress at all after
  200 iterations, but that diagnostic had its own bug (compared
  `matvec(x)` against `c` instead of the true target `b=-c`, so
  `relative=1.000` was actually consistent with *convergence*, not
  failure) -- retracted; the real explanation is the nested-jvp-count
  argument above, already established in this file's own 2026-07-10
  task #69/#71 entries for the same solve family.

  **The `phi` finding (task #87): not a bug.** `dense`'s `phi` (and
  `chebyshev`/`banded`'s) diverges from the hermes-3 reference by up to
  O(1)-O(1000) by the last step, even though `Vort` (the actual
  integrated state) stays accurate to ~1e-9 throughout. Isolated via
  `diag_phi_t0.py`: feeding hermes-3's own *exact* `t=5`/`t=10` `Vort`/
  pressures directly into bsting_rf's `dense` `solve_phi` (no
  integration at all) reproduces hermes-3's own `phi` to ~7e-11 absolute
  / ~1e-10 relative -- essentially exact. (`t=0` looked like a huge
  mismatch at first but is a red herring: hermes-3's own `phi` output at
  `t=0` is the literal uninitialized `0.0` placeholder, `vorticity.cxx`
  writes `phi = 0.0` at init and only overwrites it once `rhs()` first
  runs -- not a solved value at all.) So `solve_phi` is correct; the
  divergence is the `dense` discretization's own well-documented
  non-normal/ill-conditioned nature (`operators/laplacian.py`'s own
  docstring: eigenvalues dominated by a large imaginary component vs a
  much smaller real part) amplifying the tiny (~1e-9 absolute, ~2e-7
  relative) floating-point-level differences between bsting_rf's
  integrated `Vort` and hermes-3's own -- into an O(1) absolute `phi`
  difference, while leaving `phi`'s *gradient* (what actually drives
  `Vort`'s own dynamics via `exb_advection_vort`) accurate, which is
  exactly why `Vort` itself stays correct throughout despite `phi`'s raw
  value being wrong. Not fixable by changing `solve_phi` -- a genuine
  numerical property of this specific discretization, not a
  correctness defect.

  **`chebyshev` and `banded` land on the same (different-from-`dense`)
  answer.** Both solve the *same* "variational" energy-functional
  discretization (task #56) -- `chebyshev` via fixed-degree polynomial
  iteration, `banded` via a direct banded-Cholesky factorization -- and
  their per-field error numbers against the hermes-3/`dense`-based
  reference are nearly identical (e.g. `h+.momentum` max abs
  `1.224e-03` for both, `phi` max abs `~952` for both), confirming this
  is a genuine, already-documented (task #57: up to 48% disagreement
  with `dense` depending on resolution) discretization gap between
  "variational" and "dense" -- not solver/iteration error. Since both
  land on the same answer, `chebyshev` dominates `banded` outright here:
  ~4x faster to integrate (33.29s vs 136.14s) for the same accuracy, and
  (unlike a CG-wrapped method) has a fixed, bounded, data-independent
  per-call iteration count -- no risk of `chebyshev_cg`'s stall.

  **Recommendation going forward**: `dense` remains the most accurate
  match to real hermes-3/BSTING and should stay the default for any grid
  small enough for its `O((nx*nz)^2)`-per-plane factorization to fit
  (every grid used in this project so far). For a grid where that
  factorization becomes impractical, `chebyshev` (not `banded`,
  `variational`, or `chebyshev_cg`) is the right "still solves the
  actual equation, provably scales" fallback -- fastest and hang-free
  among that family, though its absolute answer will differ
  meaningfully from `dense`'s at the same accuracy `variational` has
  always disagreed with `dense`. `relax` remains the fastest and most
  robust option overall (fastest per-call, only method whose `phi` also
  matches its own reference closely, no discretization-gap surprise),
  at the cost of solving a genuinely different (pseudo-time relaxation)
  equation with its own documented approximation floor rather than the
  literal instantaneous Laplacian invert. `chebyshev_cg` is not
  recommended inside real `diffrax` integration at this grid's scale.

  **Follow-up (same day, per user questions): `chebyshev`'s build time
  fixed; `dense`'s slow integrate time is real per-call cost, not
  compile time.** Two things the user flagged as surprising, both
  chased down:

  1. **`chebyshev`'s 51.16s build time was a CPU/GPU device-placement
     bug, not an inherent cost of exact eigenvalue bounds.**
     `_plane_eigenvalue_bounds`'s docstring claimed it used
     `jnp.linalg.eigvalsh`, but the code actually called
     `np.linalg.eigvalsh` -- forcing the O(n^3) dense eigendecomposition
     (once per y-plane) onto CPU regardless of JAX's configured device.
     Fixed to genuinely use `jnp.linalg.eigvalsh` (cuSOLVER on GPU),
     with the free-subspace selection kept as a static numpy boolean
     mask indexing the JAX array in place (no extra host round-trip).
     Same exact computation -- deliberately *not* switched to an
     approximate/power-iteration bound, which the module's own note
     already documents as unsafe (causes exponential blow-up at high
     Chebyshev degree if the true spectrum lands outside an
     underestimated bound). Verified no accuracy change (local unit
     suite: `test_laplacian_variational_vs_dense.py -k chebyshev`, 3/3
     pass) then measured on the production grid: **51.16s -> 4.63s**
     (~11x), with per-field error numbers unchanged from the original
     run to within ordinary GPU-vs-CPU LAPACK floating-point noise.

  2. **`dense`'s 43.65s integrate time is genuine repeated per-call
     cost, not a one-time `diffeqsolve` compile cost.** The initial
     hypothesis (task #54's already-documented "large closed-over
     dense-factorization array makes diffrax's tracing/compile blow up"
     concern) predicts a fast second call once XLA's compilation cache
     is warm. Tested directly (`diag_dense_repeat.py`, same process,
     same `rhs` closure, `integrate()` called 3x): **44.01s / 43.19s /
     42.26s -- essentially identical**, not a second-call speedup.
     Hypothesis refuted: the cost is real, repeated computation, not
     compilation. Most likely explanation, not yet directly measured:
     `dense`'s per-*jvp* cost (needed for every Newton/GMRES evaluation
     inside `diffrax`, since applying the large batched per-plane
     factorization gets differentiated via `jax.jvp` just like every
     other method) was never actually benchmarked -- only
     `relax`/`chebyshev`/`variational`'s jvp costs are in this file's
     existing benchmark tables (task #69's jvp-cost entry), and it's
     plausible `dense` has the same "jvp cost >> forward-solve cost"
     gap already documented for the other methods, just larger in
     absolute terms given how much bigger a single dense per-plane
     matmul is than a matrix-free iteration step. Confirming this
     precisely would need a `jax.profiler.trace` of a real `diffrax`
     step -- not done here, flagged as a real follow-up if `dense`'s
     speed at production scale becomes a priority (it is not currently
     the accuracy bottleneck, and 43s for a 10-step trajectory on this
     grid size is not itself a problem -- the concern is only whether
     it stays proportionate at much larger grids, which is also where
     `dense`'s `O((nx*nz)^2)`-memory limit bites first anyway).

- **2026-07-11 (task #82): found and fixed the REAL cause of the
  large-grid diffrax hang -- it was never about Laplacian solve method or
  speed at all.** Task #79/#80 already showed `relax` and adaptive
  Chebyshev (near-zero and eigenvalue-sized-fast per-call cost
  respectively) both still hung for their full wall-clock budgets with
  zero progress, which didn't fit a solve-*cost* story. Two hypotheses
  investigated in order:
  1. **Newton root-finding iteration cap (refuted).** Source inspection
     found `_implicit_solver` in `integrate/diffrax_backend.py` never
     overrides `diffrax.Kvaerno5`'s own `root_find_max_steps` dataclass
     field, which defaults to 10 (confirmed:
     `diffrax/_solver/kvaerno5.py:122`) -- the `newton_max_steps` param
     threaded through `integrate()` only sets `lineax.GMRES(max_steps=...)`,
     i.e. the *linear* solve budget per Newton iteration, not Newton's own
     cap. `diffrax/_solver/runge_kutta.py` calls `optx.root_find(...,
     throw=False, max_steps=self.root_find_max_steps)`, so a Newton
     failure doesn't raise -- it's folded into `result`, which the
     `PIDController` uses to reject the step and shrink `dt`. Plausible
     mechanism: GMRES under-resolving on this large unpreconditioned
     system -> Newton fails within its 10-step cap -> steps get rejected
     forever. Tested directly (`tests/validation_runs/production_scale_
     profiling/diag_step_rejection.py`, large grid, `relax` method,
     `max_steps=200` capped, `throw=False`): **root_find_max_steps=10 vs
     =50 gave byte-identical results** (0/200 accepted, `t1_reached=0.0`,
     ~44s either way). A 5x larger Newton budget changing nothing refutes
     "Newton doesn't converge in time" as the bottleneck.
  2. **NaN/Inf in the RHS itself from t=0 (confirmed root cause).** Every
     prior profiling script (`run_profile_relax.py` etc.) only checked
     `jnp.isfinite` on the *final* trajectory `sol.ys` -- never reached,
     since integration hung first -- so the very first derivative
     evaluation was never actually checked. Wrote
     `diag_rhs_finite.py`: `state0` is fully finite, but
     `dstate0 = rhs(0.0, state0, None)` has NaN/Inf in exactly
     `species.h+.{density,momentum,pressure}` (~5222/130560 points each,
     identical count across all three -- one shared upstream cause), while
     `species.e.*` and `fields.*` (vorticity, phi1) are clean. The only
     asymmetry between the two species in this profiling config: h+ has
     `anomalous_D=1.0, anomalous_chi=0.5, anomalous_nu=0.3`, e has none.
     Root cause: `physics/anomalous_diffusion_3d.py::anomalous_diffusion_3d`
     calls `operators/perpendicular.py::div_a_grad_perp_fv` with no
     boundary masking, and that operator's own outermost x guard rows have
     `volume` (and other geometric factors) exactly zero -- the *same* bug
     already found and fixed once for `relax_potential_ddt_phi1` (task
     #71), but never propagated to this other caller of the same
     unprotected operator. Fixed the same way: `anomalous_diffusion_3d`
     now takes `mxg` and masks all three returned sources
     (`density_source`/`momentum_source`/`energy_source`) to 0 at the
     `mxg-1, mxg-2, nx-mxg, nx-mxg+1` guard rows, matching
     `relax_potential_ddt_phi1`'s existing convention exactly. Call site
     (`physics/rhs.py::_apply_anomalous_diffusion`) and the one direct
     test caller (`tests/parity/test_anomalous_diffusion_3d_vs_hermes3.py`)
     updated to pass `mxg` through.
  **Confirmed fixed empirically, not just by inspection**: re-ran
  `diag_rhs_finite.py` -- `dstate0` now fully finite everywhere. Re-ran
  `diag_step_rejection.py` -- **99/200 steps now accepted** (was 0/200),
  reaching `t=0.32` of `t1=1.0` in the same 200-step budget that
  previously made zero progress in 44s (both `root_find_max_steps=10` and
  `=50` again gave identical results, further confirming Newton's cap was
  never the issue -- the ~50% accept/reject split here is ordinary
  adaptive-step behavior, not a solver failure). The large-grid "hang"
  investigated across tasks #55/#65/#69/#71/#78-81 was this NaN the whole
  time: every Laplacian solve method (`dense`/`chebyshev`/`relax`/
  `chebyshev_adaptive`) was equally poisoned regardless of its own speed
  or architecture, which is exactly why none of them fixed it. **This
  reopens `dense` as a real option**: its own separate, already-diagnosed
  problem (task #54: closure-size/compile-time blowup from `lineax.
  AutoLinearSolver`'s dense materialize-and-factorize path at this grid's
  neq) is unrelated to this bug and still needs its own fix, but the
  execution-time hang that made `dense` unable to even be tested is gone.
  Full unit+parity regression suite reran clean after the fix (targeted
  `test_anomalous_diffusion_3d_vs_hermes3.py`: 2 passed, ~2.7e-19 max abs
  diff unchanged from before the fix, confirming no accuracy regression in
  the already-validated interior).
  **Also found and fixed, while debugging why the first two diagnostic
  jobs produced no output at all, three infra bugs in
  `bsting_rf/cluster/run_gpu.sbatch` affecting every past and future
  cluster job**: (1) `cd "$(dirname "$0")/../.."` silently resolved to
  the wrong directory because SLURM copies the batch script to a spool
  dir before executing it (`$0` is not the original checkout path) --
  fixed via `cd "$SLURM_SUBMIT_DIR"`. (2) `bsting_rf` is not pip-installed
  in the `bsting` conda env, and `python <script>.py` puts the *script's*
  directory on `sys.path`, not cwd, so any script under `tests/` failed
  `import bsting_rf` -- fixed by exporting
  `PYTHONPATH="$SLURM_SUBMIT_DIR:$PYTHONPATH"`. (3) `module load
  cudatoolkit/12.4` was shadowing `jax[cuda12]`'s own bundled CUDA 12.9
  runtime on `LD_LIBRARY_PATH`, causing `cusparseGetProperty` to fail and
  JAX to silently fall back to CPU even though the library was present in
  the env (confirmed via a direct interactive `srun` A/B test: GPU detected
  cleanly with the module load removed, failed identically with it
  present) -- fixed by removing the module load entirely (not needed;
  see the existing GPU-setup memory). All three fixes are in the shared
  template now, not a one-off workaround.

- **2026-07-10 (task #55/#78/#80/#81): adaptive Chebyshev --
  even with eigenvalue-derived smart iteration sizing and a 3-hour
  budget (2x `relax`'s own 90 minutes) -- ALSO does not fix the large-
  grid diffrax hang. Task #55 remains genuinely open.** Built two real
  improvements to task #65's standalone Chebyshev solver first: (1)
  `_chebyshev_apply_adaptive`/`solve_laplacian_variational_chebyshev_
  adaptive` (task #78) -- runs in chunks of `chunk_degree` steps (a
  `jax.lax.scan` inside a `jax.lax.while_loop`), checking the residual
  once per chunk instead of either a fixed `degree` regardless of actual
  convergence (task #65's original, flagged risk: silently under- or
  over-converges) or every single step (which would reintroduce the
  per-iteration reduction task #65 was built to avoid) -- correctness
  relies on the recurrence's `(x_prev, x_curr, c_prev, c_curr)` state
  being genuinely Markov, confirmed by inspection and by an exact bit-
  for-bit match against the fixed-degree version at the same degree.
  (2) `required_chebyshev_degree` promoted to a real, importable function
  (task #81, previously ad hoc in a benchmark script) and used to
  *auto-derive* `chunk_degree`/`max_degree` from the exact eigenvalue
  bounds instead of fixed constants -- `chunk_degree = ideal_degree *
  0.1`, `max_degree = ideal_degree * 3` by default. Validated on the
  small test grid: `ideal_degree=31` (exact eigenvalue-based estimate)
  -> auto `chunk_degree=3`/`max_degree=93`, converged to
  `degree_used=31` (exactly matching the theoretical estimate) with the
  same accuracy (`8.542e-9` relative to Jacobi-CG) as the original
  fixed-chunk pass. Both changes are regression-tested clean (72/72).

  **Large-grid result**: reran the same `eos_fci_close_34_60_64.nc`
  case (130,560 unknowns) with `vorticity_laplacian_method=
  "chebyshev_adaptive"` and its new auto-derived sizing, 3-hour budget.
  Setup/compile stayed fast and clean (`build_rhs`: 22.8s -- the
  eigenvalue-bounds computation, not a closure-size problem; first/
  second `rhs()`: 6.4s/3.7s), but `integrate()` itself hit the job's own
  3-hour time limit without completing the first of 3 requested output
  steps -- confirmed a genuine own-time-limit kill (`DUE TO TIME LIMIT`),
  not an external interruption.

  **Bottom line for task #55, after this whole investigation (tasks
  #56-#81)**: every method tried -- `dense` (task #54's original
  closure-size crash), `variational`/fixed-degree `chebyshev` (task #69,
  timed out despite fixing the closure problem), `relax_potential`
  (task #79, timed out despite removing the inner solve architecture
  entirely and being ~90x/~53-76x cheaper per `rhs()`/`jvp` call), and
  now adaptive `chebyshev` with smart sizing and 2x the time budget --
  fails to complete this large-grid trajectory. What's been *ruled out*
  as the sole cause: closure size (fixed by task #56 onward, confirmed
  fast compile in every subsequent attempt), and per-call/per-`jvp`
  solve cost specifically (both `relax` and adaptive `chebyshev` are
  dramatically cheaper there than the methods that established the
  original hang, and neither fixed it). What remains genuinely
  *unknown*: whether the real bottleneck at this grid size is Newton/
  GMRES's own iteration count for the *whole* coupled system (not just
  the vorticity sub-block), some other physics term's cost at 130,560
  unknowns (anomalous diffusion, FCI interpolation, collisions),
  `relax`'s own `lambda_1`-induced stiffness change, or something not
  yet considered. **Recommended next diagnostic** (not yet run, a real
  time investment given this investigation already consumed several
  hours of wall-clock time): a compile-vs-execute split at this exact
  grid size, matching task #48's own `run_profile_compile_vs_execute.py`
  methodology, to at least confirm whether the 90 minutes to 3 hours is
  being spent compiling an enormous traced program or genuinely
  executing a correctly-compiled one slowly -- that distinction alone
  would meaningfully narrow where to look next.

- **2026-07-10 (task #55/#79): `relax_potential` alone does NOT
  fix the large-grid diffrax hang within a 90-minute budget -- a real,
  honest negative result, not a full resolution of task #55**. Reran
  task #54/#69's exact large-grid case (`eos_fci_close_34_60_64.nc`,
  130,560 unknowns, the same one that hung with `dense`/`variational`/
  fixed-degree `chebyshev`) with `vorticity_laplacian_method="relax"`,
  90-minute budget (generous relative to the per-call/`jvp` cost
  advantage measured in task #75 -- `relax` is ~90x cheaper per `rhs()`
  call and ~53-76x cheaper per `jax.jvp` call than `chebyshev` on the
  curved grid). Setup and compile were fast and clean (`build_rhs: 0.0s`,
  first/second `rhs()`: 1.5s/0.3s), confirming no closure-size or
  compile-time problem (matching every other method tried) -- but the
  actual `integrate()` call itself hit the job's own 90-minute time
  limit without completing even the first of 3 requested output steps
  (confirmed a genuine own-time-limit kill, not the external-signal
  interruption that affected two earlier attempts at this same test --
  those were disregarded).

  **Why this is a real, if less satisfying, finding, not a dead end**:
  task #75's own "ways to speed this up" analysis already flagged the
  relevant risk -- `relax`'s own per-call cost is already near-minimal,
  so the actual lever for *total* wall-clock time was always whether its
  different stiffness profile lets `diffrax`'s `Kvaerno5` take larger
  steps / need fewer Newton iterations than the solve-based methods, not
  per-call speed alone. This test answers that: at this grid size, with
  the real hermes-3 default `lambda_1=100.0`, it apparently doesn't (or
  not within 90 minutes) -- plausible mechanisms, not yet isolated:
  (1) `lambda_1=100` introduces a new fast timescale (relaxation time
  ``1/lambda_1=0.01``) that `Kvaerno5`'s own implicit solver must resolve
  accurately alongside the species equations' own timescales, potentially
  *increasing* the coupled system's stiffness ratio even though each
  individual `rhs()` call got much cheaper; (2) at 130,560 unknowns, cost
  centers *other* than the vorticity solve (anomalous diffusion, FCI
  interpolation, collisions, or GMRES's own iteration count for the full
  coupled linear system, not just the vorticity sub-block) may now
  dominate regardless of which vorticity method is used -- something no
  test in this project has yet isolated at this grid size.

  **Not yet tried**: tuning `vorticity_lambda_1` down (per task #75's own
  flagged tradeoff -- less stiff, at the cost of `phi` tracking `Vort`
  less tightly) to see whether that specifically unblocks this case; a
  longer time budget than 90 minutes; or directly profiling *where* the
  90 minutes actually went (compile vs execute, matching task #48's own
  `run_profile_compile_vs_execute.py` methodology) to distinguish "still
  compiling" from "genuinely executing slowly." Task #55 (the original
  diffrax integrator scaling problem) remains open.

- **2026-07-10 (task #55/#72/#73/#74/#75): validated
  `relax_potential` against real BSTING run with the same method (not
  just against this project's own other methods), and profiled its
  speed against every previously-built vorticity/potential method**.

  **Real-BSTING validation setup**: a real hermes-3 run
  (`tests/validation_runs/relax_potential_curved/`) with
  `components = h+, e, relax_potential` (swapped in for `vorticity`),
  otherwise identical to `vorticity_curved`'s own already-validated
  config (same grid, species ICs, normalization) -- a clean single-
  variable comparison. Found `RelaxPotential` doesn't wire up
  `output_ddt` the way `Vorticity` does (confirmed: `ddt(Vort)` is
  present in `vorticity_curved`'s own dump, absent here even with
  `output_ddt=true` set) -- worked around with a second real hermes-3
  run using a tiny timestep (`1e-8`) to get a finite-difference estimate
  of the instantaneous derivative at `t=0`, solver-independent (unlike
  comparing a full multi-step trajectory, which would additionally need
  matching CVODE's own adaptive stepping). Cross-checked with a third run
  at `dt=1e-10` (100x smaller) to rule out finite-difference truncation
  error before trusting any discrepancy as real.

  **Result**: `ddt(phi1)` matched to ~7e-10 relative at `dt=1e-8`,
  improving to ~6.3e-12 at `dt=1e-10`; `ddt(Vort)` (reusing already-
  validated diamagnetic/ExB/parallel-current terms from `physics/
  vorticity.py`) initially looked bad (`max_rel=95%`, `rms_rel=12%`), but
  investigation found this was **100% concentrated at FCI parallel-
  boundary (field-line-endpoint) points** -- 3206 of 3211 boundary-
  flagged cells (via `transform.forward`/`backward.is_boundary`) showed
  the discrepancy, and *zero* non-boundary cells did. Confirmed this is a
  known, shared limitation, not a new bug: neither this test config nor
  the original `vorticity_curved` validation includes
  `sheath_boundary_parallel`, so field-line-endpoint `NV` values are
  genuinely undefined/arbitrary in *both* real hermes-3 and bsting_rf
  there. Excluding these known-boundary cells: `max_rel=4.3e-7,
  rms_rel=6.2e-8, median_rel=2.3e-8` at `dt=1e-8`.

  **Correction (same day, in response to direct user pushback that these
  numbers aren't genuine machine precision -- correctly so)**: the ~1e-8
  to ~1e-10 figures above are not the true implementation-level agreement
  at all -- they're an artifact of the finite-difference *methodology*,
  not the code. Mapped the full error-vs-`dt` curve
  (`tests/validation_runs/relax_potential_curved/compare_dt_scaling.py`)
  across seven timesteps (`1e-3` to `1e-10`) and found textbook forward-
  difference V-curves for both fields: truncation error shrinks cleanly
  as `O(dt)` (~10x per decade) until floating-point cancellation noise
  takes over, `(f(dt)-f(0))/dt` subtracting two nearly-equal float64
  numbers and dividing by a shrinking `dt`.
  - `ddt(Vort)`: median relative error goes `1.33e-6, 1.33e-7, 1.34e-8`
    (dt = `1e-3, 1e-4, 1e-5`) -- clean `O(dt)` scaling -- down to a
    genuine minimum of **1.21e-9 at dt=1e-6**, then *increases* again for
    smaller `dt` (`2.33e-8` at `1e-8`, up to `1.87e-6` at `1e-10`) as
    rounding noise dominates. `dt=1e-6` (not `1e-8`, used in the original
    pass) is this field's actual sweet spot, since `Vort` evolves slowly
    (a real physical timescale) -- tiny `dt` means a tiny, noise-prone
    absolute change.
  - `ddt(phi1)`: median relative error keeps improving down to
    `dt=1e-12` (`1.74e-5, 1.74e-6, 1.76e-7, 1.91e-8, 2.68e-10, 4.29e-11,
    6.30e-12, 3.96e-13, **9.05e-14**` for `dt = 1e-3` through `1e-12`) --
    the improvement rate slows near the bottom (from ~10x/decade to
    ~4.4x/decade between `1e-11` and `1e-12`), suggesting this is close
    to, but not conclusively past, its own rounding floor -- `phi1`'s
    dynamics (the whole point of `lambda_1=100`'s fast relaxation)
    produce a much larger absolute change per unit `dt` than `Vort`'s
    slower evolution, keeping the forward difference well clear of
    cancellation noise far longer.

  **Corrected bottom line**: the true agreement between bsting_rf's
  `relax_potential` port and real hermes-3 is at least `~1.2e-9`
  (`Vort`, at its optimal `dt`) and at least `~9.1e-14` (`phi1`, at
  `dt=1e-12`) -- the latter now squarely in "ordinary float64 non-
  associativity between two independent implementations" territory (the
  same floor already documented elsewhere in this project, e.g.
  `neutral_mixed`'s own ~1e-12 curved-grid floor), not a real
  implementation discrepancy. Both numbers are far tighter than the
  original single-`dt` pass showed, and consistent with genuine
  correctness limited only by this validation methodology's own
  precision, not a code discrepancy. A cleaner validation (centered
  differences, or comparing against `output_ddt` directly once that gap
  in `RelaxPotential` is fixed upstream) would likely show even tighter
  agreement still.

  **Speed profiling** (`bsting_rf/cluster/bench_relax_vs_solve_methods.py`,
  real A100, curved grid, full `rhs()` call -- the fair unit for `relax`
  since it has no separate "solve" step to isolate):

  | method | one-time setup | per-call `rhs()` |
  |---|---|---|
  | dense | 1.66s | 1.07ms |
  | variational | 1.54s | 13.66ms |
  | banded | 32.88s | 92.98ms |
  | chebyshev | 47.94s | 10.87ms |
  | **relax** | **0.00s** | **0.12ms** |

  `relax` is now the fastest method by a wide margin at the per-call
  level too, not just architecturally -- ~9x faster than dense, ~90x
  faster than chebyshev, ~113x faster than variational, ~771x faster
  than banded, with zero one-time setup cost (no factorization, no
  eigenvalue-bounds computation). Since every method shares the exact
  same rest-of-pipeline (species equations, diamagnetic drift, etc.),
  the ~0.95ms gap between `relax` (0.12ms) and `dense` (1.07ms) is
  attributable almost entirely to dense's own batched-matmul solve step
  -- `relax`'s own incremental cost (one `apply_x_boundary` call, one
  `dagp` matvec) is small enough to be within the noise of the shared
  baseline. There isn't much headroom to speed this up further at the
  per-call level; it's already close to as cheap as an elliptic residual
  computation can be.

  **`jax.jvp` cost** (`bsting_rf/cluster/bench_relax_jvp_cost.py`, same
  grid) -- the metric that actually matters for diffrax's nested Newton/
  GMRES evaluations (task #69): `relax` costs **0.28ms** per `jvp` call,
  vs `chebyshev`'s 14.8ms and `variational`'s 21.3ms -- ~53-76x cheaper,
  an even wider margin than the forward-cost comparison alone. Directly
  supports task #71's original motivation: this isn't just a faster
  solve, it removes the *iteration count* that made even Chebyshev's
  already-fast forward solve expensive under repeated differentiation.

  **Ways to speed this up further** -- limited headroom found: (1) a
  minor, likely-immeasurable redundancy -- `relax_potential_ddt_phi1`
  re-applies `apply_x_boundary` to `phi` even though `rhs.py`'s own
  `relax` branch already boundary-corrects `phi1` immediately before
  deriving `phi` from it; not fixed, since it's a defensive redundancy
  (protects direct/standalone callers of `relax_potential_ddt_phi1` too)
  and the cost is negligible next to the rest of the pipeline. (2) The
  real lever for *total* wall-clock time isn't per-call cost (already
  near-minimal) but whether `relax`'s different stiffness profile lets
  `diffrax`'s `Kvaerno5` accept larger steps / need fewer Newton
  iterations than the solve-based methods -- only confirmable with an
  actual end-to-end large-grid trajectory (still not run). (3)
  `vorticity_lambda_1` (currently real hermes-3's own default, 100.0) is
  a genuine tuning knob: a smaller value makes the coupled `Vort`+`phi1`
  system less stiff (potentially fewer Newton iterations, larger
  accepted steps), at the cost of `phi` tracking `Vort`'s own dynamics
  less tightly -- a real physics-accuracy-vs-performance tradeoff, not a
  free lunch, worth knowing about but not changed unilaterally here.

  All validation here used the small, already-trusted `vorticity_curved`
  grid, not Eos/Helios, per the user's own reliability note this
  session.

- **2026-07-10 (task #55/#71): pseudo-time relaxation method for
  the potential -- ported from hermes-3's own ``relax_potential.cxx`` --
  a genuinely different architecture from every method tried so far, not
  another discretization of the same instantaneous solve**. Motivated by
  task #69's finding: even the fastest per-solve method (standalone
  Chebyshev) didn't fix the large-grid diffrax hang, because the
  bottleneck is nested-solve *count* (every one of potentially thousands
  of GMRES/Newton/Kvaerno5-stage/adaptive-step evaluations differentiates
  the whole `rhs` via `jax.jvp`), not per-solve *speed* -- no amount of
  faster solving removes that multiplicative structure. `relax_potential`
  sidesteps it: instead of inverting `Div_perp(C*Grad_perp(phi)) = Vort`
  every call, `phi` (via a rescaled `phi1 = lambda_2*phi`) becomes a
  genuinely time-integrated `State` field (`physics/state.py::add_phi1`),
  driven by `ddt(phi1) = lambda_1*(Div_a_Grad_perp(C, phi) - Vort)` --
  just the equation's own *residual*, one matvec, no inner solve of any
  kind. New `vorticity_laplacian_method="relax"` (`vorticity_lambda_1`/
  `vorticity_lambda_2` config fields, real hermes-3 defaults 100.0/
  10000.0), wired through `physics/rhs.py::build_rhs`/
  `compute_phi_trajectory` alongside dense/variational/banded/chebyshev.

  The one genuinely new piece (`physics/relax_potential.py::
  relax_potential_ddt_phi1`) reuses the *already-validated*
  `operators/perpendicular.py::div_a_grad_perp_fv` operator -- confirmed
  from source this is the exact same `FCI::dagp_fv` class real hermes-3's
  own `(*dagp)(...)` call uses here (not a new discretization, and not
  the same discretization as "dense"'s `Laplacian::create` or
  "variational"'s energy-functional either -- a genuine third one). Every
  `ddt(Vort)` term this method needs (diamagnetic, ExB advection,
  parallel current) was already ported for the direct-invert methods and
  is reused unchanged.

  **Real bug found and fixed**: `div_a_grad_perp_fv`'s own outermost-
  guard-row geometric factors (`fac_XX`/`XZ`/`ZX`/`ZZ`/`volume`) are
  exactly zero there (confirmed directly), making its output
  *structurally* NaN at those two rows regardless of what `phi`'s value
  is. Harmless for `anomalous_diffusion_3d`'s N/T/V inputs (reset every
  call by `_apply_x_boundary_conditions` before any physics reads them,
  and the stencil never reads that far a guard row for any interior
  cell anyway) -- but `phi1` has no other reset, being a genuinely
  integrated field, so left alone this NaN would flow into `dstate` and
  poison every subsequent diffrax adaptive-step error-norm reduction
  (which sums over the *whole* state array including guard cells) --
  exactly the kind of failure that looks like a hang, not a crash. Fixed
  two ways, matching real hermes-3's own `phi1.applyBoundary("neumann")`
  (called before anything reads `phi1`): (1) `phi1`'s own *stored value*
  is reset to Neumann(0) at the top of every `rhs()` call (same
  protective role `_apply_x_boundary_conditions` already plays for
  N/NV/P), and (2) the *returned* `ddt(phi1)` is explicitly zeroed at
  the same guard rows (same `jnp.where(boundary_rows, 0.0, ...)`
  convention `operators/laplacian.py` already uses) -- needed because
  fixing the input alone doesn't fix the output, which is NaN there
  independent of `phi`.

  **Validation** (`tests/parity/test_relax_potential.py`), two tests:
  1. `test_relax_potential_wired_into_rhs_no_nan` -- smoke test through
     the real `build_rhs` pipeline, no NaN anywhere including guard
     cells.
  2. `test_relax_potential_residual_vanishes_at_the_dense_solution` --
     since this method only reaches `solve_phi`'s answer at pseudo-time
     steady state (not instantaneously, a real documented property, not
     a bug), the right cheap check is a fixed-point/residual test:
     confirmed `dagp(C, phi) - Vort ~= 0` when `phi` is `"dense"`'s own,
     real-hermes-3-matching solution. Took two false starts to land on
     the right comparison, both instructive: (a) using `"variational"`'s
     own solution instead of `"dense"`'s gave ~189% RMS residual --
     explained by `"variational"` being *this project's own*
     independently-invented energy-functional discretization, already
     known to disagree with `"dense"` by up to 48%/7.9% depending on
     grid resolution, so a third operator disagreeing with it broadly
     isn't surprising; (b) checking `"dense"`'s solution *through*
     `relax_potential_ddt_phi1`'s own wrapper also spuriously gave
     ~189% -- turned out to be the wrapper's own Neumann(0) guard-cell
     override (needed for `phi1`'s self-consistent dynamics) corrupting
     boundary-adjacent stencil values when applied to `phi_dense`, which
     was solved under a *different* boundary convention (Dirichlet(0))
     -- fixed by calling the raw operator directly for this specific
     comparison. The real, representative number: **RMS ~5.6% relative,
     median ~0.16%** -- a raw max-based metric is dominated by a single
     boundary-adjacent outlier at the very last interior x-index, the
     same "different discretizations place boundary conditions at
     different sub-grid locations" effect already documented for
     dense-vs-variational, not a new bug.

  **Stability check** (explicit-Euler pseudo-time-stepping, ad hoc
  script, not part of the routine suite): no NaN/Inf/divergence over
  200,000 steps at `dt=1e-4` and separately 5,000 steps at `dt=10`;
  `phi1` grows monotonically toward the target with no oscillation. Did
  *not* reach full convergence in either run -- expected, not a bug: at
  this test problem's normalization (`phi` ends up ~2e6x `Vort`'s own
  scale), this equation's natural relaxation timescale is far longer
  than a quick explicit-Euler test can afford to integrate through,
  which is exactly why real hermes-3 needs an implicit, L-stable stiff
  solver for this (`diffrax`'s `Kvaerno5`, already used for every real
  trajectory in this project) rather than explicit stepping.

  **What's not yet validated**: unlike dense/variational/banded/
  chebyshev (all validated by direct instantaneous comparison), this
  method's full end-to-end behavior through a real `diffrax` trajectory
  -- does it actually converge to sane physics, and does it resolve
  task #69's large-grid hang -- has not been tested. All validation here
  deliberately used the small, already-trusted `vorticity_ny16`/
  `vorticity_curved` grids, not Eos/Helios (flagged by the user this
  session as currently unreliable) -- the natural next step is testing
  this method on a large grid to see whether eliminating nested solves
  entirely (rather than just capping their cost, as task #65's
  Chebyshev did) actually makes the hang tractable.

- **2026-07-10 (task #55/#65/#66/#67): standalone (CG-free)
  Chebyshev semi-iteration -- now the fastest CG-based method -- plus
  profiling and a real-BSTING alternate-backend investigation**. User's
  own observation, correct: CG's outer loop does two ``vdot``-based
  global reductions (for ``alpha``/``beta``) *every* iteration,
  regardless of which preconditioner runs inside it -- a genuine
  "wait for the whole domain before proceeding" step task #62's
  Chebyshev-*preconditioned*-CG never removed, since it only replaced
  Jacobi's diagonal scaling with a fancier ``M(r)``, leaving CG's own
  reductions untouched.

  **Built** (`operators/laplacian.py::solve_laplacian_variational_
  chebyshev`, task #65): exposes the *same* `_chebyshev_apply` machinery
  task #62 already built and numerically stabilized, but as the entire
  solve -- no CG wrapper at all. `_chebyshev_apply` gained an `x0`
  parameter (warm-starting support) while staying exactly
  backward-compatible with its preconditioner use (`x0=None` still
  defaults to zero, unchanged behavior for task #62's `M(r)`). The
  eigenvalue-bounds computation was factored out of
  `build_chebyshev_preconditioner` into a shared
  `compute_laplacian_eigenvalue_bounds` so both call sites use identical,
  once-validated logic. `degree` for the standalone solver is chosen from
  the *exact* condition number via the classical Chebyshev semi-iteration
  error bound (`||e_k|| <= 2*rho^k*||e_0||`, `rho =
  (sqrt(kappa)-1)/(sqrt(kappa)+1)`) -- necessary because, unlike CG, this
  recurrence has zero adaptive/residual-driven correction: a fixed number
  of steps runs unconditionally, so `degree` must be picked generously
  enough up front rather than tuned by watching convergence.

  **Validated** (`tests/parity/test_laplacian_variational_vs_dense.py::
  test_standalone_chebyshev_solver_matches_jacobi_on_flat_grid`): agrees
  with Jacobi-CG to <1e-6 relative on the flat grid (curved grid excluded
  from the routine suite for the same reason as task #62's own test --
  ~48s eigenvalue-bounds setup).

  **Benchmarked** (`bsting_rf/cluster/bench_standalone_chebyshev.py`, real
  A100): the theoretical-degree formula itself checks out empirically
  (curved grid: predicted degree 384 for `tol=1e-8`, measured relative
  error at that degree 5.9e-9 -- right at target). More importantly,
  *warm-starting lets the degree be halved* -- the multiplicative error
  contraction `rho^k * ||e_0||` means a smaller `||e_0||` (from a good
  `x0`) needs fewer steps `k` for the same final error, exactly like
  warm-starting cuts CG's iteration count (task #63):

  | grid | method (warm-started) | time | vs warm Jacobi-CG | vs warm Chebyshev-precond-CG |
  |---|---|---|---|---|
  | flat 8x32x4 | standalone Chebyshev, degree=15 (half theoretical) | 0.363ms | ~1.6x faster (0.594ms) | ~3.1x faster (1.118ms) |
  | curved 36x8x128 | standalone Chebyshev, degree=192 (half theoretical) | 2.904ms | ~2.4x faster (7.064ms) | ~1.8x faster (5.366ms) |

  At the half-degree, cold-started accuracy isn't there yet (curved grid,
  degree=192, cold: `rel_err=1.04e-4`, well short of the `1e-8` target) --
  the halving only works *combined* with a warm `x0`, direct empirical
  confirmation that the two techniques compound rather than being
  redundant. **Standalone Chebyshev + warm-starting is now the fastest
  CG-based Laplacian solve found this project** (dense remains faster in
  absolute terms, ~1.05ms, but can't be used at production grid sizes at
  all -- see task #54's closure-size finding).

  **Profiling** (`bsting_rf/cluster/profile_chebyshev.py`, task #66),
  three questions:
  1. *Is the autodiff-based matvec (`jax.grad(energy_functional)`) leaving
     real speed on the table vs a hand-coded stencil?* Measured: a single
     matvec costs ~0.042ms in isolation (Python-dispatch-dominated,
     nearly identical on both grids despite the curved grid having 36x
     more unknowns per plane -- confirms this problem size is
     latency-, not throughput-bound). Inside a real `degree=200`
     `jax.lax.scan`, though, the *actual* per-matvec cost drops to
     ~0.025-0.028ms (scan fuses the whole loop into one XLA dispatch, so
     the 200-separate-Python-calls overhead the isolated measurement pays
     never happens in a real solve). Concrete evidence there isn't much
     overhead left for a hand-coded stencil to strip -- XLA's own fusion
     already captures most of the achievable efficiency here, so this is
     deprioritized relative to iteration-count reduction (warm-starting,
     already proven to matter far more).
  2. *Does the ~48s curved-grid eigenvalue-bounds setup become a problem
     at scale, the way dense's ~2.45GB inverse did (task #54)?* No --
     confirmed it stores only two floats (`lambda_min`/`lambda_max`), the
     same negligible-closure-size pattern as `diagonal`/`preconditioner`
     already used safely elsewhere in this module. The ~48s is a one-time
     wall-clock cost (already paid once, outside any diffrax trace), not
     a per-step or closure-size concern.
  3. *Is float32 numerically viable here, given task #62's own scare about
     this operator's wide eigenvalue range?* Real risk, not just a hoped-
     for speedup: explicit float32 casts (independent of the
     `BSTING_RF_X64` global switch) gave `rel_err_vs_float64_ref` of
     7.1e-8 (flat) / 3.1e-7 (curved) -- superficially fine-looking -- but
     the CG loop's own *internal* absolute residual at the point it
     stopped was 135 (flat) / 326 (curved), meaning float32's own
     convergence *detection* is unreliable at this operator's scale, not
     just its final accuracy. Not pursued further -- consistent with
     `bsting_rf/__init__.py`'s own existing float64-by-default rationale,
     now with a concrete data point behind it rather than just caution.

  **Real-BSTING alternate-backend investigation** (task #67, no build):
  per the user's suggestion that hermes-3/BOUT-dev might have another
  Laplacian solve worth porting, enumerated every backend under
  `BOUT-dev/src/invert/laplace/impls/` (`cyclic`, `hypre3d`,
  `iterative_parallel_tri`, `multigrid`, `naulin`, `pcr`, `pcr_thomas`,
  `petsc`, `petsc3damg`, `serial_band`, `serial_tri`, `spt`). Most
  (`cyclic`/`iterative_parallel_tri`/`pcr`/`pcr_thomas`/`serial_band`/
  `serial_tri`/`spt`) are FFT-based, requiring z-constant coefficients --
  already ruled out project-wide by FCI's nonzero `g13` (confirmed at
  project start, why PETSc's general solve is used at all). Two real
  candidates checked directly against source:
  - **`multigrid`** (BOUT++'s own C++ geometric multigrid, structurally
    different from this project's hand-rolled JAX version): found to be
    **compile-time disabled whenever BOUT++ is configured with 3D
    metrics** (`multigrid_laplace.hxx`: `RegisterUnavailableLaplace
    registerlaplacemultigrid(LAPLACE_MULTIGRID, "BOUT++ was configured
    with 3D metrics")`) -- unusable for this project's actual FCI/
    stellarator grids regardless of merit (confirmed real curved-grid
    runs report `Metrics mode is 3D`). Also, incidentally, uses the exact
    piecewise-constant restriction/prolongation
    (`multigrid_alg.cxx::projection`/`prolongation`, plain 2x2-block
    averaging/copying) this project's own multigrid attempt (task #60)
    already found causes catastrophic high-frequency aliasing on this
    operator -- a second, independent confirmation of that finding, not
    just a dead end.
  - **`naulin`** (splits the operator into a z-constant "DC" part, solved
    directly via FFT, plus a z-varying "AC" part handled by Picard
    iteration on top): its core convergence assumption is that the AC
    part is a *small correction* to the DC part. Measured directly on the
    real curved grid (the actual grid this project cares about): `g13`'s
    AC/DC ratio is **~10.9** -- the z-varying part is over 10x *larger*
    than its own z-mean, the opposite of "small correction." This is,
    incidentally, direct quantitative confirmation of *why* FCI's `g13`
    term forces a general solve in the first place (already known
    qualitatively; now measured). Building Naulin's method for this grid
    would very likely mean the Picard iteration converges poorly or not
    at all -- declined with concrete evidence rather than by assumption.

  Neither `petsc3damg` nor `hypre3d` (PETSc-linked algebraic multigrid
  variants) represent a fundamentally different algorithmic idea from
  what's already been investigated in spirit (task #60's geometric
  multigrid) -- reimplementing real algebraic multigrid (strength-of-
  connection coarsening, etc.) from scratch in JAX is the same "reinvent
  a sparse-solver library" scope problem already flagged as impractical
  when this came up for sparse direct solves.

  **Updated bottom line for task #55**: standalone warm-started Chebyshev
  semi-iteration is now the best available swappable, matrix-free
  alternative to dense -- faster than every other CG-based method tried
  this project, with a small (two-float) closure, no CG-reduction
  overhead, and no sequential-scan bottleneck. No other real BSTING
  backend was found to be both usable on this project's actual grids and
  structurally promising, so none was built.

- **2026-07-10 (task #55/#63/#64): warm-starting benchmark for
  the CG-based methods, plus the first real speed comparison against
  hermes-3/BSTING's own compiled PETSc solve**. Two related asks: (a)
  does carrying a previous solve's `phi` forward as the next solve's CG
  `x0` (instead of always starting cold at `x0=0`) reduce iteration
  count/wall time for Jacobi-CG (task #56), multigrid-CG (task #60), and
  Chebyshev-CG (task #62)? (b) how do all these methods compare in speed
  to the real, compiled hermes-3 binary's own Laplacian solve?

  **Warm-starting benchmark** (`bsting_rf/cluster/bench_warm_start.py`):
  simulates the realistic case of solving for a Vort field perturbed by a
  small (1e-4 relative) amount from a previously-solved Vort -- the scale
  of change expected between nearby Newton/GMRES trial-state evaluations
  -- comparing `x0=0` (cold) against `x0=`the previous solve's `phi`
  (warm), same tolerance (`rtol=1e-8`) both ways, on a real A100:

  | grid | method | cold iters/time | warm iters/time | speedup |
  |---|---|---|---|---|
  | flat 8x32x4 | Jacobi | 9 / 0.53ms | 8 / 0.47ms | 1.12x |
  | flat 8x32x4 | multigrid | 1 / 2.66ms | 1 / 2.65ms | 1.00x |
  | flat 8x32x4 | Chebyshev | 2 / 1.23ms | 1 / 0.84ms | 1.47x |
  | curved 36x8x128 | Jacobi | 211 / 11.27ms | 104 / 5.52ms | **2.04x** |
  | curved 36x8x128 | multigrid | 8000 / 19,108ms (not converged) | 8000 / 19,109ms (not converged) | 1.00x |
  | curved 36x8x128 | Chebyshev | 19 / 7.08ms | 11 / 4.27ms | **1.66x** |

  On the curved grid (the representative case), warm-starting roughly
  halves Jacobi-CG's iteration count and wall time, and gives Chebyshev-CG
  a solid ~1.7x, exactly the kind of win expected: a better `x0` genuinely
  reduces the number of CG iterations needed to reach the same tolerance.
  **Multigrid gets essentially nothing** -- not because warm-starting
  doesn't help it numerically (the final residual *is* ~300x smaller with
  a warm start, 8.50e-6 vs 2.56e-3 relative), but because on the curved
  grid it doesn't converge within the `maxiter=8000` budget either way, so
  wall time is pinned to "run the full iteration cap," regardless of `x0`.
  This is consistent with multigrid's already-documented root problem
  (previous entry): its per-iteration cost is dominated by a
  `jax.lax.scan`-based sequential coarsest-level solve, so more iterations
  of a cheap-in-FLOPs-but-GPU-hostile method don't get cheaper just
  because fewer of them are numerically necessary. Warm-starting is a
  genuine, orthogonal win for Jacobi-CG and Chebyshev-CG but does not
  rescue multigrid as a competitive method on this hardware.

  With warm-starting, **Chebyshev-CG (4.27ms) is now clearly the fastest
  CG-based method** on the curved grid, ahead of warm Jacobi-CG (5.52ms)
  by a similar margin to the cold-start comparison in the previous entry.

  **Comparison against real hermes-3/BSTING** (task #64): ran the actual
  compiled `hermes-3` binary (`/home/mc9352/hermes-3/build/hermes-3`) on
  the same curved W7-X grid (`vorticity_curved`'s own real `BOUT.inp`,
  which genuinely uses `type = petsc, ksptype = gmres, pctype = ilu` --
  an iterative solve, not a direct one, confirmed before trusting this as
  a fair comparison) via `srun --partition=serial`, with PETSc's own
  `-log_view` profiling flag enabled (`tests/validation_runs/
  hermes3_petsc_timing/`). Two practical fixes needed to get real output:
  `-d .` must point at the directory *containing* `BOUT.inp` (i.e. `-d
  data`, not `-d .` from one level up); and BOUT++'s own "unused option"
  check treats `-log_view` as unrecognized (it's consumed independently
  by PETSc's own argv scan inside `PetscInitialize`, not by BOUT's option
  tree), fatally aborting unless `error_on_unused_options = false` is set
  under `[input]` in `BOUT.inp` -- setting this same override via a
  colon-bearing command-line argument instead (`input:error_on_unused_
  options=false`) crashes PETSc's own log-viewer option parser at
  finalize, so it must go in the input file.

  Result: `KSPSolve` was called exactly 360 times over 45 RHS
  evaluations across 2 output timesteps -- exactly 8 calls per
  evaluation, matching this grid's `ny=8` (BOUT++'s `Laplacian` class
  solves plane-by-plane, confirmed by this exact count match, not just
  assumed). Total `KSPSolve` time 1.1676s, single CPU core (`srun
  --ntasks=1`) -> **1.1676s / 45 = 25.9ms per full 3D solve** (all 8
  y-planes), the real BSTING number to compare against.

  | method (curved grid, per full 3D solve) | time | vs real BSTING (25.9ms, 1 CPU core) |
  |---|---|---|
  | dense (GPU) | 1.05ms | ~24.7x faster |
  | Chebyshev-CG, warm (GPU) | 4.27ms | ~6.1x faster |
  | Jacobi-CG, warm (GPU) | 5.52ms | ~4.7x faster |
  | Chebyshev-CG, cold (GPU) | 7.08-10.28ms | ~2.5-3.7x faster |
  | Jacobi-CG, cold (GPU) | 11.27-14.35ms | ~1.8-2.3x faster |
  | banded Cholesky (GPU) | 94-95ms | ~3.6x **slower** |
  | multigrid-CG (GPU) | 19,108-19,474ms | ~740x **slower** (and doesn't even converge at this grid size) |

  **Caveat worth stating plainly**: this is one GPU vs one CPU core, not
  a fair HPC-scale comparison -- real production BSTING runs use MPI
  domain decomposition across many cores, which this single-core number
  doesn't reflect. It's a genuine, real measurement of "one solve on one
  device" for each side, useful as a directional sanity check (every
  competitive method here comfortably beats a single PETSc core; banded
  and multigrid don't), not a rigorous multi-node benchmark claim.

  **Bottom line**: warm-starting is now a validated, real win for the two
  methods worth using (Jacobi-CG, Chebyshev-CG), and even without it,
  every method except banded Cholesky and multigrid already beats real
  BSTING's single-core PETSc solve by a healthy margin. Chebyshev-CG with
  warm-starting is the strongest swappable CG-based alternative to dense
  found so far. Warm-starting here is demonstrated at the solver level
  (`x0=` on `solve_laplacian_variational`, already confirmed to thread
  through correctly regardless of which preconditioner is used) using a
  synthetic nearby-Vort perturbation as the stand-in for successive
  Newton/GMRES trial states -- the full architectural integration (`phi`
  carried through `State` with a fast-relaxation `ddt(phi)` term so
  warm-starting happens automatically across real trajectory steps) is
  designed but not yet built.

- **2026-07-10 (task #55/#62): Chebyshev-polynomial
  preconditioning -- the first alternative that actually beats task
  #56's Jacobi-preconditioned CG**. Motivated directly by why banded
  Cholesky and multigrid (previous entry) both lost to plain Jacobi-CG:
  both bottleneck on a `jax.lax.scan`-based sequential dependency chain
  (banded's substitution; multigrid's coarsest-level solve). Chebyshev
  polynomial preconditioning sidesteps that failure mode entirely --
  applying a fixed-degree polynomial `p_k(A)` needs only repeated
  matvecs and elementwise vector arithmetic, the same operation the
  matrix-free matvec already does efficiently, with no dense/banded
  solve or per-plane Python loop anywhere (runs on the whole
  `(nx,ny,nz)` domain in one call, unlike multigrid).

  **Result** (real A100, `degree=20`, warm per-call solve):

  | grid | dense | Jacobi-CG | banded | multigrid | **Chebyshev** |
  |---|---|---|---|---|---|
  | flat 8x32x4 | 0.09ms | 0.75ms | 1.11ms | 3.74ms | 1.71ms |
  | curved 36x8x128 | 1.08ms | 14.35ms | 95.33ms | 19,474ms | **10.28ms** |

  On the curved grid -- the more representative case -- Chebyshev is
  ~1.4x faster than Jacobi-CG (10.28ms vs 14.35ms), the only one of the
  three new methods to actually improve on task #56's own baseline.
  Validated to near machine precision against the Jacobi-CG solution on
  both grids (`operators/laplacian.py::build_chebyshev_preconditioner`,
  used via `solve_laplacian_variational`'s existing `preconditioner=`
  argument): flat grid ~1.3e-9 relative, curved grid ~8.3e-9 relative.

  Getting a numerically *stable* implementation took real care,
  validated on synthetic SPD systems (several condition numbers, up to
  1e7) before use on the real operator:
  1. **The textbook "recursive alpha/beta" form of Chebyshev iteration is
     numerically unstable** for the wide eigenvalue ranges this operator
     has (confirmed empirically: relative error growing unboundedly,
     e.g. to 1e12, at high polynomial degree, even for a modest
     condition number of 1000). Fixed by switching to the form that
     tracks the actual Chebyshev polynomial values `c_k = T_k(sigma)`
     via their own bounded 3-term recurrence, deriving each step's
     coefficient from a ratio of consecutive `c_k` values instead of
     recursively updating a step-size ratio directly (the latter
     accumulates rounding error over many iterations).
  2. **Naive lambda_min/lambda_max estimation is dangerous, in both
     directions.** Shifted power iteration for `lambda_min` converges
     very slowly (and *overestimates* `lambda_min`) whenever eigenvalues
     are densely clustered near the low end of the spectrum -- confirmed
     directly on synthetic tests (true `lambda_min=1.0`, estimated
     21.7-1682 depending on conditioning) -- an overestimate leaves
     modes near the true minimum eigenvalue permanently undamped. Using
     an artificially tiny, "safely conservative" `lambda_min` instead
     doesn't fix this: it causes the *other* numerical failure mode
     (any true eigenvalue landing just outside the assumed range from
     ordinary floating-point slop gets amplified *exponentially* by the
     Chebyshev polynomial at high degree -- confirmed: with a
     deliberately tiny `lambda_min`, relative error still blows up to
     1e6-1e13 at degree>=100, even with the numerically stable recurrence
     from fix (1)). Fixed by computing *exact* eigenvalue bounds via
     `jnp.linalg.eigvalsh` on a dense per-plane assembly (reusing the
     same basis-probe pattern banded Cholesky already uses for its own
     setup -- same `O(n^3)` cost order, not a new expense), excluding
     the Dirichlet-derived identity-fix eigenvalue via an exact
     free-subspace submatrix rather than a numerical threshold, plus a
     small (1.05x) safety margin on `lambda_max` for floating-point
     robustness. The full spectrum is exact per plane and combined
     globally (`min` of per-plane minimums, `max` of per-plane maximums,
     scaled) since the operator is exactly block-diagonal in y.

  One real cost worth flagging honestly: the exact-eigenvalue setup is
  the most expensive of any method's one-time cost on the curved grid
  (~48s, vs banded's ~33s, multigrid's ~19s, dense's ~2s) -- eigenvalue
  decomposition costs somewhat more than Cholesky factorization at the
  same matrix size. Still a one-time, amortized cost, and the per-call
  solve speed is what actually matters for a long-running integration.

  **Updated bottom line for task #55**: Chebyshev-preconditioned CG is
  now the best available swappable alternative to the dense method for
  avoiding the large-closure diffrax-tracing problem -- faster per-call
  than task #56's own Jacobi-CG baseline, with no closure-size concern
  (only a small eigenvalue-bounds scalar pair and the same geometry
  already closed over elsewhere) and no sequential-scan bottleneck.
  Recommended next step: confirm this actually resolves task #54/#55's
  original large-grid diffrax hang, the way task #56's Jacobi-CG
  partially did (avoided the crash, but was still impractically slow at
  production scale) -- not yet tested.

- **2026-07-10 (task #55/#59/#60/#61): banded Cholesky and
  multigrid-preconditioned CG, benchmarked directly against each other
  and against task #56's Jacobi-preconditioned CG**. Motivation: task
  #58's benchmark showed Jacobi-CG's iteration count (and hence wall
  time) growing much faster than linearly with grid size (7 iterations
  at 1,024 unknowns, 378 at 36,864, 15,139 at 130,560 unpreconditioned) --
  both new methods exploit the operator's confirmed SPD structure to try
  to beat that scaling. Both are real, working, validated additions to
  the codebase now (`RunConfig.vorticity_laplacian_method` accepts
  `"banded"` in addition to `"dense"`/`"variational"`; multigrid is
  available as `build_multigrid_preconditioner(...)`, passed to
  `solve_laplacian_variational`'s new `preconditioner=` argument) -- but
  neither beats plain Jacobi-CG in practice, for a genuinely instructive,
  shared reason: **GPUs punish sequential dependency chains**, and both
  methods' coarsest/exact solve step is a `jax.lax.scan`-based sequential
  substitution.

  **Banded Cholesky** (`operators/laplacian.py::factorize_laplacian_
  variational_banded`/`solve_laplacian_variational_banded`, task #59):
  ordering unknowns x-major makes the (confirmed SPD) operator genuinely
  banded (half-bandwidth ~nz, using ``2*nz`` for safety margin to cover
  periodic-z corner couplings) -- factor once via a banded Cholesky
  (packed lower-triangular storage, `O(n*bandwidth)` per solve instead of
  the dense method's `O(n^2)` storage/`O(n^3)` factorization), validated
  to machine precision against the CG solution (~1e-11 to ~1e-14
  relative, both grids -- `tests/parity/test_laplacian_variational_vs_
  dense.py`). The forward/back-substitution routines were validated
  standalone against a dense reference on synthetic banded matrices
  before use (machine precision at every size tested). **But**: measured
  on a real A100, banded's per-call solve is *slower* than Jacobi-CG at
  both grid sizes tested (flat 8x32x4: 0.79ms vs 0.60ms; curved
  36x8x128: **94.1ms vs 13.7ms**, ~7x slower) -- the `lax.scan`-based
  substitution has a sequential dependency chain of length `O(n)`
  (~2,000-4,600 steps for these grids), and GPUs are latency-bound, not
  throughput-bound, on long chains of small sequential steps, regardless
  of how few total FLOPs the algorithm needs. This is exactly the risk
  flagged before building it (see the estimate given to the user before
  implementation) -- confirmed, not just theorized.

  **Multigrid-preconditioned CG** (`operators/laplacian.py::
  build_multigrid_preconditioner`, task #60): a real, working geometric
  V-cycle (2x coarsening in both x/z, weighted-Jacobi smoothing, Galerkin
  coarse-operator construction via `restrict . matvec . prolong` -- never
  assembling a matrix at the fine level), used as `jax.scipy.sparse.
  linalg.cg`'s own `M` argument rather than replacing CG. Getting this
  *correct* took real debugging (see below); once correct, it *does*
  converge, but at max_level=1 needs comparable-to-worse iteration counts
  than plain Jacobi on the curved grid, and each iteration's coarse-level
  solve pays the same `lax.scan` sequential-chain penalty as banded
  Cholesky -- net result, per-call solve on the curved grid: **18.9
  *seconds*** (vs Jacobi's 13.7ms) at `maxiter=8000`. Two real bugs found
  and fixed along the way:
  1. **Broken null-space handling at the coarsest level.** The
     Dirichlet-derived null space of the (confirmed PSD, not PD) coarse
     operator is spread across combinations of coordinates, not aligned
     with individual zero-diagonal rows (confirmed directly: a
     1152x1152 coarse operator had a genuine 10-dimensional null space).
     An earlier fix that only patched exactly-zero-diagonal rows left
     the coarsest-level dense solve singular, and a separate earlier
     attempt at coarse-level Dirichlet masking (restricting the fine
     mask via a crude "any child is Dirichlet" OR, then clamping
     residuals/corrections against it) silently zeroed out coarse cells
     that were only *partially* Dirichlet-influenced, breaking the
     Galerkin coarsening's own symmetry (confirmed: ~2% `<x,My>` vs
     `<y,Mx>` mismatch) and making CG diverge outright. Fixed by (a)
     removing all ad-hoc coarse-level masking entirely -- the natural
     structural zero at Dirichlet positions, inherited automatically
     through the Galerkin construction, already handles it correctly --
     and (b) a small *uniform* trace-scaled regularization at the
     coarsest level instead of trying to identify individual null
     directions.
  2. **Piecewise-constant prolongation caused high-frequency aliasing.**
     The original transfer operators (each coarse value copied to its
     whole 2x2 fine block, restriction as the exact block-sum transpose)
     are mathematically valid Galerkin operators (confirmed: exact
     adjointness, `A_c` confirmed symmetric PSD by direct eigenvalue
     check) but were catastrophic in practice: sharp block edges are
     rich in high-frequency content, and this operator's eigenvalues
     span ~0 to ~2.4e6 (confirmed directly) -- even a small
     high-frequency component introduced by the crude interpolation gets
     amplified by orders of magnitude when the fine matvec is next
     applied. Diagnosed by testing `omega in [2/3, 1e-4]` and finding the
     preconditioner's output barely changed (ruling out the smoother) while
     the residual after *one* preconditioner application stayed ~1000x
     *larger* than the input at every omega (the actual smoking gun).
     Fixed by switching to smooth bilinear prolongation
     (`jax.image.resize`, `method="bilinear"`) with restriction derived
     as prolongation's *exact* transpose via `jax.vjp` (not a separately
     hand-derived formula -- eliminates any risk of an adjoint-mismatch
     bug). This alone took the residual-after-one-application from
     4.6e9-7.1e9 (*worse* than not preconditioning) down to ~4.8e8 (a
     genuine ~34% reduction) -- confirming the mechanism.
  A third, smaller fix: the coarse-level hierarchy (matvec/diagonal/
  Cholesky factor at every level) was originally rebuilt from scratch
  inside every single `M(r)` call (i.e. every CG iteration) -- correct
  but wasteful, since none of it depends on the residual being
  preconditioned. Precomputing the whole hierarchy once
  (`_build_mg_levels`) cut one full CG solve from 381s to 36s (10.6x) --
  still far slower than Jacobi's 3s, but a real fix nonetheless, and
  this also surfaced a genuine boundary-condition bug (a grid small
  enough to already be "coarsest" at level 0 was being treated as an
  intermediate level, appending a mismatched second "coarsest" entry) --
  fixed by restructuring the level-building loop to check the
  stopping condition *before* deciding how to classify each level, not
  after.

  **Bottom line for task #55**: neither new method improves on task
  #56's plain Jacobi-preconditioned CG for actual wall-clock solve speed
  on this GPU hardware -- the already-built `"variational"` method
  remains the best available swappable alternative to the dense method
  for avoiding the large-closure diffrax-tracing problem. The value of
  this work is the now-confirmed, generalizable finding that genuinely
  sequential per-element algorithms (banded substitution, and any
  V-cycle whose coarsest solve uses one) are a poor fit for this
  hardware regardless of their FLOP-count advantage -- worth remembering
  before reaching for either approach again in this codebase.

- **2026-07-09 (task #55/#56/#57/#58): swappable energy-functional/
  matrix-free-CG Laplacian solve**. User's own proposal: minimize the
  discrete energy `H(phi) = sum sqrt(g) dx dz [ (C/2) g^ij d_i(phi)
  d_j(phi) + Omega*phi ]` via `jax.grad`, solve the zero-gradient point
  with matrix-free CG. Built as a genuinely swappable *alternative* to the
  existing dense-factorization solve (kept exactly as-is, unchanged, as
  the hermes-3 validation baseline) rather than a replacement --
  `operators/laplacian.py::energy_functional`/`solve_laplacian_
  variational`, selected via `RunConfig.vorticity_laplacian_method`
  (`"dense"` default / `"variational"`) and `physics/vorticity.py::
  solve_phi(method=...)`, threaded through `physics/rhs.py::build_rhs`/
  `compute_phi_trajectory`.

  Two real implementation issues found and fixed along the way, both
  confirmed empirically, not assumed: (1) a naive centered-difference
  (stride-2) discretization of the gradient-squared energy has an *exact*
  checkerboard null mode on z (periodic, even nz on every grid used so
  far) -- fixed by building the energy density from adjacent-cell
  (stride-1, face-centered) differences instead, the standard fix for this
  class of problem. (2) guard-cell geometry can be numerically extreme
  (confirmed: `J` ~1e10 in a guard cell vs O(1) at every interior point on
  a real test grid) -- naively averaging it onto a boundary-adjacent
  face's weight made the energy sum catastrophically ill-conditioned in a
  compilation-dependent way (same inputs, sometimes converged, sometimes
  didn't, depending on unrelated code nearby in the same script -- a real
  scare during debugging before the root cause was found). Fixed by never
  reading raw geometry at a guard-cell x-index: clamp to the nearest
  interior index first.

  **Validated against this project's own existing dense solve** (not raw
  hermes-3 -- these are two different discretizations of the same PDE, not
  expected to agree to machine precision), on two real grids
  (`tests/parity/test_laplacian_variational_vs_dense.py`): ~48% max
  relative disagreement on `vorticity_ny16`'s flat MMS grid (only 4 free
  x-points after `mxg=2` guard cells -- a very coarse grid in x), ~7.9% on
  `vorticity_curved`'s real curved W7-X grid (32 free x-points). Agreement
  improving ~6x as the grid refines (measured, not assumed) is itself
  evidence this is a genuine, shrinking discretization-difference floor,
  not a bug -- corroborated by checking the disagreement is smoothly
  spread across the whole interior-x range on the curved grid (not
  concentrated at the boundary, which would suggest the two methods'
  differing sub-grid-cell Dirichlet-boundary placement dominates the
  result -- it doesn't).

  **Benchmarked on a real A100 GPU** (`bsting_rf/cluster/
  bench_laplacian_variational.py`, via `srun -p gpu`) at the same two
  resolutions, warm/jitted per-call timing after any one-time setup:

  | grid | dense: one-time factorize | dense: per-call solve | variational: per-call solve (CG) |
  |---|---|---|---|
  | flat 8x32x4 | 1.71s | 0.088ms | 0.543ms (~6x slower) |
  | curved 36x8x128 | 1.91s | 1.04ms | 19.5ms (~19x slower) |

  **Honest finding, not the hoped-for result**: the variational method is
  *not* faster in raw per-call solve throughput -- it's slower, and the
  slowdown factor *grows* with grid size (~6x at the small grid, ~19x at
  the real curved grid), since CG needs multiple iterations per solve
  while the dense method's precomputed inverse reduces every later solve
  to a single batched matmul. Its actual value is structural, not raw
  speed: it has no large closed-over dense factorization at all (the
  dense method's one-time factorize step *is* exactly the ~2.45GB closure
  task #54 found breaks `diffrax.diffeqsolve`'s tracing at scale) --
  expected to let `diffrax` actually complete tracing/compilation on a
  production-scale grid where the dense method currently hangs/crashes,
  at the cost of a slower per-step vorticity solve during integration.
  This direct fix has not yet been confirmed by actually re-running task
  #54/#55's own failing large-grid diffrax case with `method="variational"`
  -- recommended next step before closing task #55.

- **2026-07-09 (task #51): end-to-end CLI run driver**.
  `bsting_rf/cli/run.py` -- the first genuine cold-start path in this
  project: `BOUT.inp` in, `xhermes`-readable output out, via bsting_rf's
  own `config/loader.py` + `physics/rhs.py::build_rhs` +
  `integrate/diffrax_backend.py` + `io/output.py::write_bout_dump`, no
  synthetic shortcuts. Invocation matches hermes-3's own as closely as
  this project's scope allows: `python -m bsting_rf.cli.run -d <dir>`
  (`<dir>/BOUT.inp` is the same file you'd hand to hermes-3;
  `nout=N`/`timestep=T` trailing arguments override the file the same
  way hermes-3's own command line does). A `bsting-rf` console-script
  entry point was also registered in `pyproject.toml` for after an
  editable install. Output goes to `<dir>/data/BOUT.dmp.0.nc` (a
  deliberate, minor deviation from hermes-3's fully flat `-d` layout, to
  reuse `io/output.py`'s already-validated `out_dir/data/...` convention
  unchanged rather than risk it for directory-layout purity).

  Closed a real, previously-unnoticed gap found while building this:
  `config/loader.py::load_run_config` always used `SolverConfig()`
  defaults and silently ignored `[solver]`'s `rtol`/`atol`/`mxstep`
  entirely, for every caller, not just the CLI. Fixed: these three keys
  now populate a real `SolverConfig`, with `UnusedOptionWarning` on the
  rest (`type`, `debug_on_failure`, `use_precon`, ...) matching the
  established pattern for real hermes-3 options this port doesn't
  individually respect.

  Validated as a true end-to-end run (`tests/validation_runs/
  cli_end_to_end_curved`, `tests/parity/test_cli_run.py`): fed the
  CLI `trajectory_all_physics_curved_with_sheath`'s own archived
  BOUT.inp unmodified (`nout` overridden to 2 for speed), and compared
  the written output against that run's real hermes-3 reference dump.
  First comparison attempt showed alarming ~1e-3 to 1e-1 differences --
  turned out to be a bug in the *verification script*, not the CLI: it
  compared the full array including x guard cells, when this project's
  own established convention (every other parity test) is that only
  `interior_x = slice(mxg, nx-mxg)` is meaningful there. With that mask
  applied: machine precision at t=0 (separately confirmed both the
  loaded initial condition and the loaded `anomalous_D`/`chi`/`nu`
  fields match hermes-3's own dump exactly for this file, ruling out a
  loader bug), and ~1e-6 to 1e-3 at t=0.001/0.002 -- looser than the
  original hand-tuned test's ~1e-8 to 1e-11 at the same times, because
  the CLI now genuinely uses this file's own `[solver]` tolerances
  (tighter, but different) rather than the original test's hand-picked
  settings -- the same "two valid numerical trajectories of the same
  correct RHS, different adaptive-stepping settings, expected to diverge
  somewhat" category this project's own multi-step trajectory checks
  already documented, not a new bug.

- **2026-07-09 (latest, task #54): source of the integrator scaling
  problem found**. Per user direction to find the source of task #48's
  hang/crash, bisected systematically on the same 34x60x64 grid (ny=60):
  (1) `Tsit5` (fully explicit, no Newton, no GMRES) hangs identically to
  `Kvaerno5` -- rules out Newton/GMRES specifically; (2) the same
  vorticity-enabled config on a tiny grid (8x32x4, ny=32) integrates in
  36s -- rules out vorticity alone; (3) the same large 34x60x64 grid
  **without** vorticity integrates in 28s -- rules out large-grid-size
  alone. The combination is the source: vorticity's dense per-y-plane
  Laplacian factorization (`operators/laplacian.py::
  factorize_laplacian_per_plane`'s output, the ~2.45GB of "captured
  constants" JAX warns about on every vorticity-enabled compile), closed
  over by `rhs`, causes `diffrax.diffeqsolve`'s internal loop/stepping
  machinery to blow up at this grid size -- even though a bare `rhs()`
  call with the identical closure runs in under a second. Leading
  hypothesis, not yet confirmed: `integrate/diffrax_backend.py` never
  passes an explicit `adjoint=`, so it uses diffrax's default
  `RecursiveCheckpointAdjoint` (binomial gradient-checkpointing support
  this project never actually uses, since nothing here needs gradients
  through a trajectory) -- checkpointing machinery deciding what to
  save/recompute at each step may be mishandling the large closed-over
  constant. Full bisection table and next-step candidates (thread
  geometry via diffrax's `args` instead of a closure; try
  `adjoint=diffrax.ForwardMode()`) in
  `tests/validation_runs/production_scale_profiling/
  task54_integrator_scaling_source.md`. Not fixed in this pass -- this is
  a real, currently-unresolved blocker for running vorticity at any grid
  larger than what's already validated (ny<=10), independent of physics
  correctness (unaffected).

- **2026-07-09 (latest, task #48, reduced scope): production-scale grid
  attempt found a real integrator scaling problem, not the RHS**. Per user
  direction (a minimal, few-timestep pass rather than the plan's full M4
  scope), ran bsting_rf's combined physics (h+, e, collisions, vorticity,
  sheath_boundary_parallel, diamagnetic_drift_fci) on a real 34x60x64 FCI
  grid (`eos_g2000/eos_fci_close_34_60_64.nc`, Eos equilibrium, found
  already-generated under zoidberg's own equilibria directory) -- ny=60
  is 6x the largest ny (10) this project has validated against anywhere
  before. A genuine ~260x64x256 grid appeared to already be generating in
  a separate, long-running SLURM job at the time (consistent with the
  user having `generate_grid.py` open) -- not duplicated here.

  **Finding**: the RHS pipeline itself scales cleanly -- `build_rhs`
  (including the dense per-y-plane Laplacian factorization) took 2.8s,
  and a single `rhs()` evaluation 0.3s steady-state, both unremarkable.
  The real problem is specifically in `integrate/diffrax_backend.py`'s
  Kvaerno5+GMRES implicit path: `diffrax.diffeqsolve` for even a single
  step either took 30+ minutes to compile without finishing (a second
  attempt, unbuffered and without `jax.profiler.trace`, was manually
  cancelled at that point) or crashed with `CUDA_ERROR_ILLEGAL_ADDRESS`
  during `jit_diffeqsolve` (a first attempt, wrapped in
  `jax.profiler.trace`, crashed after ~14 minutes with no timing data
  surviving since Python's default stdout buffering lost everything not
  yet flushed). Not confirmed whether these are the same underlying issue
  or two different ones (profiler-induced instability vs. a genuine
  compile/runtime blowup) -- filed as task #54 rather than chased further
  in this pass, per the user's own "minimal" scope request having already
  been substantially exceeded by the investigation itself.

  Consequences for other tasks: the M4 milestone's full scope (a real
  `jax.profiler` trace, a documented steps/second figure, a measured
  optimization) was not reached. `io/output.py`'s `phi`-writing code
  (task #50) could not be exercised at this larger scale either, since no
  trajectory was ever produced -- it remains validated only at the grids
  already used throughout this project. Full details in
  `tests/validation_runs/production_scale_profiling/metadata.json`.

- **2026-07-09 (yet later still, task #53): neutral_mixed's ~1e-12
  curved-grid floor closed out, without the planned C++ rebuild**. Per
  user direction to investigate while a production-scale grid run was in
  progress: task #52 left this flagged as a plausible-but-unproven
  floating-point-cancellation hypothesis, with the standing plan to
  confirm it via direct hermes-3 C++ instrumentation (this project's
  usual bar for calling something a real bug vs. an accepted floor). That
  turned out to be unnecessary -- a direct, line-by-line comparison of
  `operators/perpendicular.py::div_a_grad_perp_fv` against hermes-3's own
  `div_ops.cxx::FCI::dagp_fv` (`xflux`/`zflux`/the flux-divergence
  scatter-assembly) found every term matches exactly, and both
  implementations read the identical `fac_XX`/`XZ`/`ZX`/`ZZ`/`volume`
  values from the same grid file (neither side recomputes them
  independently) -- ruling out a formula/porting bug with high
  confidence, no rebuild needed.

  This also **corrected** part of task #52's own hypothesis: the residual's
  spatial pattern (flat ~2.2e-13 for x=3..23, growing to ~1e-12 for
  x=24..32) was attributed to `Dnn`'s large magnitude (~558 at the worst
  point) -- checked directly and `Dnn` is actually essentially **flat**
  across the whole domain (561.8 at x=3 to 560.4 at x=32, no jump at
  x=24). The large-`Dnn` explanation still accounts for why the *overall*
  floor is ~1e-12 rather than ~1e-16 (a large coefficient inflates flux
  magnitudes everywhere, amplifying ordinary rounding noise in the much
  smaller divergence), but not the specific x=24..32 growth -- more
  likely tied to this grid's own metric factors varying near the edge,
  consistent with the project's own earlier, independent finding
  (2026-07-06 metric-trust entry) that this class of curved production
  grid has metric terms varying by up to 100%+ near the boundary. Not
  chased further (would need `fac_XX`/`XZ`'s own x-profile directly) --
  an exact formula match plus a well-understood large-coefficient/
  large-metric-variation mechanism is a sufficient, honest explanation
  for a floor that isn't blocking anything. Full details in
  `neutral_mixed_curved/metadata.json`'s `task_53_follow_up_2026_07_09`.
  Task #53 closed; no code changes needed (the 5e-12 tolerance set in
  task #52 stands).

- **2026-07-09 (still later, task #50): `phi` added to the output
  writer**. `phi` was deliberately deferred when `io/output.py` was first
  built -- it isn't part of the integrated `State` pytree at all (see
  `physics/state.py`'s module docstring: it's recomputed inside
  `build_rhs`'s `rhs()` every call, never returned), so a saved trajectory
  never carries it. Added `physics/rhs.py::compute_phi_trajectory`, which
  recovers it after the fact by re-running the exact same `pi_hat` +
  `solve_phi` calls the RHS uses internally (same Laplacian factorization,
  just built once and applied per saved snapshot instead of per RHS call)
  -- not a re-derivation. `io/output.py::_species_fields` now writes it
  with explicit attrs matching a real hermes-3 dump's own `phi` variable
  exactly (confirmed directly: `conversion == Tnorm`, `units "V"`,
  `source "vorticity"`), the same approach already used for `Vort`.

  Extended `test_output_writer_xhermes_roundtrip.py` to check `phi`, which
  surfaced a real, previously-unknown quirk (not a bsting_rf bug): real
  hermes-3 dumps `phi` as **exactly 0.0 everywhere at t_index=0** --
  confirmed directly, the same class of "t=0 in the dump isn't the true
  initial-condition value" issue this project has already run into with
  `ddt()` (`phi` is an `outputVars()`-only diagnostic, never solved for
  the actual t=0 state, only computed starting from the first real RHS
  evaluation onward). bsting_rf's own `compute_phi_trajectory` *does*
  solve it at t=0 (there's no reason not to, and no reason to replicate
  hermes-3's placeholder), so the test now compares only at t_index>=1 --
  confirmed separately that bsting_rf's own t=0 phi is within ~0.1% of
  hermes-3's own t=1 phi (computed from the barely-evolved t=1 state),
  good independent evidence the solve itself is correct. Passes at
  1e-6 relative (this project's established Laplacian/vorticity precision
  bar -- see `laplacian_ny16`/`vorticity_ny16` -- not machine precision,
  since this is a genuine re-solve, not a pass-through value like N/NV/P/
  Vort). Full regression suite: 123 passed, 0 failed.

- **2026-07-09 (yet later, task #47): long-run trajectory stability
  check** (`trajectory_all_physics_curved_with_sheath_long`) -- task list
  item from the "what are we missing" review: the longest integrated
  trajectory checked anywhere in this project until now was 10 steps
  (t=0..0.01). Extended bsting_rf's own Kvaerno5+GMRES integration of the
  exact same `trajectory_all_physics_curved_with_sheath` config (h+, e,
  collisions, vorticity, sheath_boundary_parallel, diamagnetic_drift_fci
  on the real curved fci-example-1 grid) 1000x further, to t=10.0. This is
  deliberately **not** a hermes-3 comparison that far out -- two
  independent adaptive integrators are expected to diverge from each
  other at long times regardless of RHS correctness (already established
  in `trajectory_all_physics_curved_longer`), and running hermes-3 itself
  this many steps would cost hours given prior combined-run timings.
  Instead checked the one thing that actually matters for "does this
  blow up": boundedness and finiteness of bsting_rf's own trajectory.

  Result: no NaN/Inf at any of 100 saved snapshots. `h+`'s density and
  pressure stay essentially constant throughout (~1e-4 relative
  variation). `Vort`'s magnitude grows smoothly from ~0.042 (the original
  t=0.01 endpoint) to a peak of ~0.1995 at t~5.1, then **decreases** and
  settles into a quasi-steady oscillation around 0.14-0.16 by t=10 -- a
  physically sensible growth-then-saturation pattern (consistent with
  this run's own vorticity/diamagnetic-drift physics), not runaway
  numerical instability. The adaptive stepper needed noticeably more
  resolution during the growth/peak phase (t~2..6, most of 122 total
  steps) than during the initial near-flat period or the later settled
  oscillation -- itself a sanity-check that the step controller is
  behaving sensibly, not silently skipping real dynamics. Not pushed
  further (e.g. t1=50/100) since the growth-saturate-oscillate pattern
  already answers the actual question; a future task could extend
  further if a specific concern arises.

- **2026-07-09 (later still, task #52): neutral_mixed's curved-grid
  precision floor investigated and characterized**: per user direction to
  resolve this before moving to the next task list item, dug into why
  `combined_edge_physics_curved`'s `h` (neutral_mixed) species didn't
  reach the same machine precision as `h+`/`e`. First checked whether the
  *isolated* `neutral_mixed_curved` validation (which the combined run's
  gap traces back to) was itself at machine precision or just accepted
  under a loose, never-actually-measured `< 1e-8` bound -- it was the
  latter: actual achieved precision is ~1e-12 (1.85e-12 worst case),
  three orders of magnitude better than the bound but not the genuine
  ~1e-14 the same component reaches on a flat grid.

  Investigated properly rather than just re-recording the number:
  - Per-x-slice breakdown of the residual shows it's flat ~2.2e-13 for
    x=3..23, then grows smoothly across x=24..32 (the outer third of the
    domain) -- a smooth trend, not a spike concentrated at guard-cell-
    adjacent points the way every previously-fixed x-boundary-
    interpolation bug in this project has looked.
  - Decomposed `ddt(N)` into its two additive terms
    (`density_advection`, `density_perp`) at the worst point: both are
    comparable in magnitude to the final answer (no top-level
    catastrophic cancellation between them), but the relative error
    against hermes-3's own value is ~1.1e-7 -- only ~7 significant digits
    retained, not float64's usual ~15-16.
  - At that same point, `Dnn` (the local perpendicular diffusion
    coefficient neutral_mixed computes internally) is ~558 -- much larger
    than the O(1) `anomalous_D`/`chi`/`nu` coefficients the *same* shared
    finite-volume operator (`div_a_grad_perp_fv`, also used by
    `anomalous_diffusion_3d`) has been validated against everywhere else
    in this project.

  Leading hypothesis, evidence-based but **not proven** via the direct
  hermes-3 C++ side-by-side instrumentation every other confirmed bug in
  this project was held to before being called a formula bug: floating-
  point cancellation intrinsic to the finite-volume flux-difference
  stencil when the diffusion coefficient is large -- two mathematically-
  equivalent but differently-grouped implementations (bsting_rf's vs
  hermes-3's C++) of a divergence computed as the difference of much-
  larger face fluxes will disagree at roughly float64-epsilon scaled by
  the flux/divergence magnitude ratio, regardless of whether either
  formula is "wrong." Deliberately not chased into a full C++-rebuild-
  and-instrument cycle -- 1.85e-12 isn't blocking anything, and the
  ablation done alongside `combined_edge_physics_curved` already ruled out
  collisions/reactions/recycling as the cause of *that* run's larger
  ~1e-10/0.25%-relative floor (a different, inherited-precision effect,
  not this same intrinsic stencil floor).

  Fixed the record-keeping, not just the number: `neutral_mixed_curved/
  metadata.json` now records the actual achieved values and this
  investigation (`follow_up_2026_07_09`) instead of just the original
  loose bound; `test_neutral_mixed_curved_vs_hermes3.py`'s tolerance
  tightened from `1e-8` to `5e-12` (~5x the real worst case). This is the
  same standard every other validation run in this project is held to --
  the gap was that this one specific test had drifted from it.

- **2026-07-09 (later): first combined "edge/divertor-style" physics
  validation** (`combined_edge_physics_curved`) -- task list item #1 from
  the "what are we missing" review, the highest-value untested combination
  since no real hermes-3 FCI/stellarator example exercises it either. Built
  and ran a real hermes-3 reference combining, for the first time in this
  project, a genuine `neutral_mixed` species with `reactions` (ionisation/
  recombination/charge_exchange), `recycling_fci` (target recycling),
  `collisions`, `vorticity`, `sheath_boundary_parallel`, and
  `diamagnetic_drift_fci` all in one run, on the real curved fci-example-1
  grid. Component order (`h+, e, h, collisions, vorticity,
  sheath_boundary_parallel, diamagnetic_drift_fci, recycling_fci,
  reactions`) chosen per the same-day systematic incompatibility audit
  below and confirmed to run cleanly with no `ComponentScheduler`
  conflicts.

  Getting a real, comparable bsting_rf side required closing a genuine gap,
  not just writing a test: `physics/neutral_mixed.py::neutral_mixed()`
  existed and was validated in isolation (`neutral_mixed_ny32`,
  `neutral_mixed_curved`) but was never wired into
  `physics/rhs.py::build_rhs` -- every earlier neutral-species validation
  called it standalone, and `atomic_reactions_curved`'s own combined test
  deliberately avoided this by treating its neutral species as an ordinary
  evolved fluid instead. Wired in via a new `SpeciesConfig.neutral_mixed`
  flag (`config/schema.py`, mutually exclusive with evolve_density/
  momentum/pressure on the same species) and a dispatch branch in
  `rhs.py::_finally_pass` that calls `neutral_mixed()` instead of the ion/
  electron evolve_* trio for such a species, plus a `SPECIES_TYPE_FLAGS`
  entry (`config/components.py`) so a real `[name] type = neutral_mixed`
  BOUT.inp line resolves correctly too. `_finally_pass` now also takes
  `dagp_fv_factors` (threaded from `build_rhs`'s existing closure) since
  `neutral_mixed()` needs it for its own perpendicular-diffusion term.
  `temperature_floor_eV_normalized`/`neutral_lmax` are computed from
  `config.normalization.{Tnorm,rho_s0}` at call time (hermes-3's real
  0.1 eV / 0.1 m defaults, non-dimensionalized per-run), matching
  `test_neutral_mixed_curved_vs_hermes3.py`'s already-validated convention
  rather than the function's own Python-default values (which are
  pre-computed for a *different*, now-stale reference normalization and
  would silently be wrong for this run's Tnorm=20/Bnorm=2.5).

  One real cross-check caught during setup: bsting_rf's
  `config.include_collisions` is a single bundled flag with no per-pair
  on/off (see `_apply_collisions`'s own docstring), so matching the
  reference exactly required enabling `electron_neutral`/`ion_neutral`/
  `neutral_neutral` in the hermes-3 BOUT.inp's `[collisions]` block too --
  every earlier curved-grid combined run left these off since it had no
  real neutral species for them to apply to. Caught by reasoning about the
  mismatch *before* running the comparison (not by a failing test), and
  fixed by editing the reference's BOUT.inp and rederiving it, rather than
  weakening the check.

  `tests/parity/test_combined_edge_physics_curved.py`: full `build_rhs`
  pipeline (neutral_mixed + collisions + vorticity + sheath +
  diamagnetic-drift + ionisation + recombination + charge_exchange +
  target_recycling all active in one `rhs()` call) checked against real
  hermes-3 `ddt(N)/ddt(NV)/ddt(P)` per species and `ddt(Vort)`, at both
  real dumped snapshots (t=0 and t=0.001, the one CVODE step hermes-3
  itself took). Original changelog draft here loosely described this as
  "passes at 1e-9, within the expected combined-check range" -- **corrected
  after direct user pushback that this warranted checking, not asserting**.
  The real per-field numbers: `h+`/`e` (evolve_density/momentum/pressure)
  reach genuine machine precision, same as every other combined check on
  this grid (~1e-14 to 1e-18 absolute; ~1e-9 to 1e-13 relative) -- tightened
  to a 1e-11 tolerance accordingly. `h` (neutral_mixed) does not: ~1e-13
  absolute at t=0, growing to ~1e-10 (density/momentum) and 0.25%
  *relative* momentum error at t=0.001 -- kept at a separate, explicit 1e-9
  tolerance for this species only (not a shared, unexplained bound).

  Root-caused, not left as "acceptable combined-check noise": ablation
  (collisions off, reactions off, recycling off, one at a time, same
  dumped state) showed removing collisions or reactions makes `h`'s
  residual *much worse* (3.7e-7 to 4e-5) -- confirming both are correctly
  wired and genuinely load-bearing, not the source of the small residual.
  The real explanation is older: `neutral_mixed_curved`
  (`tests/validation_runs/neutral_mixed_curved/metadata.json`), the
  standalone validation of `physics/neutral_mixed.py` on this same curved
  grid, only ever recorded `"max_abs_diff_*": "< 1e-8"` -- the *tolerance*,
  not an actual achieved number -- and was never root-caused/tightened the
  way every other component's curved-grid floor was (see the Bxy-guard-cell
  fix entry below, which took every *other* component from a ~1e-9 floor
  to ~1e-13). `neutral_mixed` **does** reach genuine machine precision on a
  flat straight-slab grid (`neutral_mixed_ny32`: 3.3e-15, after the real
  `dissipative`/`fixflux` positional-argument fix documented there) -- so
  this is specifically a curved-grid gap, previously invisible because
  `neutral_mixed_curved`'s own test never reported (or was tightened
  against) its actual achieved number. This combined run is simply the
  first place that pre-existing gap shows up with real evidence. Filed as
  a follow-up (not chased further in this pass, to stay within this
  session's scope): root-cause `neutral_mixed`'s curved-grid floor the same
  way the Bxy fix did for evolve_density/momentum/pressure.

  Full regression suite: 123 passed, 0 failed (up from a 118-passed
  baseline -- +2 new tests here, +3 previously-deselected xhermes tests now
  counted since a prior session's work), confirming no regressions from the
  `_finally_pass` signature change or the new `SpeciesConfig` field.

  Aside, confirmed empirically while building the reference: this combined
  physics set is substantially stiffer than any earlier curved-grid
  combined run -- hermes-3's own single CVODE step (t=0 -> 0.001) took
  ~43 minutes wall time on one CPU core (995 RHS evals, vs.
  single-digit-to-low-hundreds for every earlier combined reference on the
  same grid) -- consistent with genuinely new physics interactions
  (neutral transport + reactions + recycling, now coupled to vorticity/
  drifts for the first time) rather than a run misconfiguration.

- **2026-07-09: systematic component-incompatibility audit**: per user
  direction to address every gap identified in the "what are we missing"
  review (task list, this session), rather than continue growing
  `config/components.py::INCOMPATIBLE_FLAG_PAIRS` reactively (it had
  exactly one entry, found only because a real combined run crashed).
  Grepped every ported component's real hermes-3 `.cxx`/`.hxx` source for
  `include/component.hxx`'s write-once accessors (`get<>()`/`IS_SET` mark
  a state key `final` + `final-domain`, blocking any later `set()` or
  `setBoundary()`; `getNoBoundary<>()`/`IS_SET_NOBOUNDARY` mark only
  `final-domain`, blocking a later `set()` but not `setBoundary()`) against
  every shared `state["fields"]`/`state["species"][name]` key, cross-
  referenced against `ComponentScheduler`'s two-pass transform-then-finally
  structure. Full findings recorded in `config/components.py`'s own
  comment block (kept next to the table it documents, not duplicated
  here). Headline results: no new mutually-exclusive pair was found --
  `recycling_fci`'s full-finalizing read of the recycle-source species'
  density/velocity/temperature (an ordering constraint, not a conflict)
  is already satisfied by `physics/rhs.py`'s existing fixed component
  order; `amjuel_reaction.hxx` (ionisation/recombination/charge_exchange)
  creates no write-once constraint at all; `quasineutral`/`zero_current`
  (the electron closure real hermes-3 stellarator/edge examples actually
  use, as opposed to this project's fully-evolved-electron workaround)
  touch neither `phi` nor anything electron_force_balance-adjacent, so
  there's no structural reason to expect a vorticity conflict there --
  flagged as a real coverage gap (untested, not unsafe) rather than a new
  incompatibility.

  Verified empirically alongside the audit, not just re-derived from
  source: built and ran the first-ever combined reference exercising
  `neutral_mixed` + `reactions` (ionisation/recombination/charge_exchange)
  + `recycling_fci` (target recycling) together with `collisions` +
  `vorticity` + `sheath_boundary_parallel` + `diamagnetic_drift_fci` on
  the real curved fci-example-1 grid -- see the
  `combined_edge_physics_curved` entry below for the full result. The
  component order chosen for that run (`h+, e, h, collisions, vorticity,
  sheath_boundary_parallel, diamagnetic_drift_fci, recycling_fci,
  reactions`) is exactly what this audit predicts is safe, and no real
  hermes-3 FCI/stellarator example combines this set to check against --
  confirmed directly by grepping every `examples/{fci,stellarator}/*/
  BOUT.inp` in this hermes-3 checkout (`transport-emc3` is the closest,
  but is only `h+, e, collisions, sheath_boundary_parallel,
  electron_force_balance` -- no neutrals, no reactions, no recycling, no
  vorticity).

- **2026-07-08 (yet later still): `io/output.py`, a hermes-3-compatible
  output writer** so bsting_rf run directories can be read by the same
  `xhermes`/`xbout` tooling used for real BSTING/hermes-3 runs (e.g.
  `$HOME/process_outputs/read_hermes.py`). Two things confirmed by direct
  testing against a real hermes-3 dump before writing any code: (1)
  `xhermes.open()` always parses `data/BOUT.settings` via
  `boutdata.data.BoutOptionsFile` — the *same* parser class used for
  BOUT.inp (identical `[section]`/`key = value` grammar) — so a plain copy
  of the run's own BOUT.inp at `data/BOUT.settings` works fine; there is no
  need to reproduce BOUT++'s full resolved-option-tree dump with its
  `# type: ..., doc: ..., source: ...` comments. (2) `xhermes.load.
  open_hermesdataset` auto-annotates `units`/`conversion` attrs on any 4D
  field it doesn't already recognize, purely from name prefix
  ("N"/"NV"/"T"/"V"/"P"/"phi") and on a fixed set of static geometry names
  ("dx", "g11", "J", ...) — without needing `ds.attrs["geometry"]` set to
  "fci" (a real curved-grid FCI dump has `geometry == ""` and still loads
  and unnormalises correctly). So the writer only sets `units`/`conversion`
  explicitly where that name-prefix heuristic would misfire — just `Vort`
  (its own name starts with "V", the velocity prefix) — everything else is
  left unset and filled in by xhermes itself. Also found and fixed one real
  gap this way: without an explicit `use_metric_3d=1` mesh scalar, xbout
  falls back to a strict `nz*dz == 2*pi*(ZMAX-ZMIN)` toroidal-domain-size
  check that FCI's non-uniform-in-y `dz` legitimately fails, producing a
  spurious warning on every load (confirmed absent on a real hermes-3 FCI
  dump, which sets `use_metric_3d=1` explicitly for exactly this reason).
  Validated three ways: (a) a full round-trip test
  (`tests/parity/test_output_writer_xhermes_roundtrip.py`) that writes 3
  timesteps taken directly from a real hermes-3 dump, reopens via
  `xhermes.open()`, and confirms both the raw (normalized) and unnormalised
  (physical-unit) values match to machine/near-machine precision; (b) the
  real `$HOME/process_outputs/read_hermes.py` script run as a subprocess
  against a writer-produced directory — confirmed it opens and prints
  coordinates correctly; (c) a separate direct check with `xhermes.
  open(..., chunks=None)` (eager loading) confirming full plotting-style
  field access (`.isel(t=...).sel(y=...,z=...)`) works end-to-end.
  **Not a bug in this writer**: `read_hermes.py`'s own plotting functions
  raise `FileNotFoundError` under pytest's default *lazy* dask+h5py loading
  because the script's own `os.chdir()` into `processed_outputs/` happens
  before the lazy arrays are computed, invalidating their relative dump
  path — reproduced identically against the *real*, unmodified hermes-3
  validation-run dump, so this is a pre-existing quirk of the script/xbout's
  lazy backend, not something introduced here. Per explicit user
  instruction, `read_hermes.py` itself was not modified or touched.
  Deliberately out of scope for this pass: `phi` (would require re-running
  the Laplacian solve, not just writing already-computed trajectory data)
  and hermes-3's cvode/PETSc/build-flag diagnostic scalars (`cvode_*`,
  `has_*`, `wtime*`) — meaningless for a diffrax-based integrator, so not
  fabricated.
- **2026-07-08 (correction): the "confirmed FieldFactory product bug" was
  a misdiagnosis, not a real hermes-3 bug**: several archived BOUT.inp
  files (`diamagnetic_drift_ny16`, `anomalous_diffusion_3d_ny16`,
  `exb_drift_ny32`, others) carry a comment claiming a "confirmed
  FieldFactory bug where a product of x/z-varying trig terms evaluates to
  exactly 0 everywhere," and work around it by using sums instead.
  Investigated while scoping the BOUT.inp loader's expression parser
  (which needs to know whether this is real hermes-3 behavior to
  replicate). It is not: reproduced the exact failing expression
  (`sin(0.9*x)*sin(2.0*z)`-style) on the exact archived grid file those
  tests used (`diamagnetic_drift_ny16`'s
  `MMS_straight_slab_8_32_4_True.fci.grid.nc`, `nz=4`) via a real
  hermes-3 run, and found the real cause: on that specific 4-point
  z-grid, `z = 2*pi*k/4 = k*pi/2` for `k=0..3`, so
  `sin(2.0*z) = sin(k*pi) = 0` (to floating-point epsilon) at *every*
  grid point, for any integer `k` -- a numerical aliasing artifact of
  that one coefficient choice (`2.0`) on that one coarse grid, unrelated
  to multiplication vs addition. Confirmed the same coefficient behaves
  completely normally at `nz=8/16/128`, and that a genuine product
  expression (`sin(0.9*x)*cos(z)`) evaluates correctly (nonzero, properly
  varying) on the real curved production grid (`fci-example-1`,
  `nz=128`). The archived BOUT.inp files themselves are left unmodified
  (permanent historical record, per the record-keeping convention --
  their sum-form workaround is harmless, just unnecessary), but
  `config/expressions.py` (the new BOUT.inp loader's expression parser)
  does *not* special-case products in any way, since there is nothing to
  replicate.

- **2026-07-08 (later still): real BOUT.inp → RunConfig loader, full
  FieldFactory fidelity**: per user direction that as more (potentially
  mutually incompatible) physics is ported, bsting_rf's input should be
  "the same BOUT.inp that is fed to BSTING," not a hand-transcribed Python
  `RunConfig` -- every validation run in this project until now used the
  latter. Investigating found `config/parser.py::parse_bout_inp` (already
  existing, structural `[section]`/`key=value` parsing) was never actually
  wired to `RunConfig` construction anywhere, and `RunConfig.from_dict`
  was stale/dead code (unused, missing most of `RunConfig`'s own fields) --
  removed. Per user decision, built full FieldFactory expression fidelity
  (not just component/species selection), staged as:

  1. **`config/expressions.py`** -- a mechanical (token-by-token, not
     precedence-table-derived) port of BOUT-dev's `ExpressionParser`
     (`external/BOUT-dev/src/sys/expressionparser.cxx`) + built-in
     generator registry (`field_factory.cxx`). Grammar confirmed from
     source, not guessed: binary op precedence table, reserved-character
     set, number/identifier lexing (including backtick-quoted identifiers
     and implicit multiplication, e.g. `2x` = `2*x`), and every confirmed-
     used function (`sin cos tan acos asin atan sinh cosh tanh exp log
     sqrt abs erf gauss H fmod min max clamp power round where`).
     Deliberately reproduces BOUT-dev's own unary-minus quirk (`2*-3`
     parses as `(2*0)-3 = -3`, not the "obvious" `-6`) rather than a
     tidier reimplementation, since full fidelity means matching BOUT.inp's
     actual behaviour. `sum()`, `[context=value]` blocks, `{param}`
     syntax, `ballooning()`/`mixmode()`/`tanhhat()` explicitly out of
     scope (tokamak-topology/PRNG/profile functions, unused by any real
     FCI/stellarator example) -- raise a clear error rather than silently
     mis-parsing.
  2. **`config/coordinates.py`** -- the `x`/`y`/`z`/`t` binding every
     expression needs, **empirically verified** (not just derived from
     reading `generator_context.cxx`/`boutmesh.cxx` source) against a real
     hermes-3 run on the actual W7-X grid this project uses
     (`tests/validation_runs/xyz_coordinates_curved`): `[Nh+]`/`[NVh+]`/
     `[Ph+]` set to `function = x`/`y`/`z`, dumped, and compared directly.
     `x`/`y` match hermes-3 exactly at every interior point; `z` matches
     everywhere. Guard cells: `x` does not match a linear extrapolation
     (hermes-3 reflects about the boundary instead) -- already the exact
     region every parity test's mask excludes, so harmless; `y`'s guard
     cells wrap periodically, and the *same* interior formula taken modulo
     `2*pi` was confirmed to reproduce them exactly too (implemented, a
     real improvement).
  3. **`config/resolve.py`** -- cross-reference resolution (`section:key`,
     backtick-quoted, and bare same-or-ancestor-section lookups), mirroring
     `ExpressionParser::resolve()`/`FieldFactory::findOption()` exactly
     (`field_factory.cxx`:314-410) including `findOption`'s own
     parent-chain walk-up for bare names (not just "current section").
     `units:*` (from `Normalization`) and `mesh:*` (any grid-file
     variable) resolve too. Found and fixed a real bug in this project's
     own new code during unit testing: the infinite-recursion guard
     originally keyed on the *caller's* section + raw name string, which
     never actually caught a cycle spanning multiple sections (each hop
     produces a different key); fixed to key on the *resolved location*
     instead (where the value physically lives), matching how hermes-3's
     own cache/lookup-stack is keyed.
  4. **`config/boundary_parser.py`** -- `dirichlet`/`dirichlet_o2`/
     `neumann`/`neumann_o2`/`neumann_O2` + optional `(value)` (itself a
     full expression) into `physics/boundary_x.py::XBoundaryCondition`,
     matching that module's own already-established scope exactly (same
     two operators, scalar-only value -- a genuinely spatially-varying
     boundary value is out of scope and raises a clear error, since
     `apply_x_boundary` has no code path to receive one).
  5. **`config/components.py`** -- a plain lookup table (not a dynamic-
     dispatch mechanism) from hermes-3 component/species-type names to
     `RunConfig`/`SpeciesConfig` fields, including a regex classifier for
     the AMJUEL/hydrogen reaction-equation component names (e.g.
     `"h + e -> h+ + 2e"` -> ionisation), confirmed against this project's
     own real `atomic_reactions_curved` BOUT.inp. Also
     `RunConfig.validate()` (`INCOMPATIBLE_FLAG_PAIRS`): a small,
     data-driven table of known-incompatible component pairs, seeded with
     `electron_force_balance`+`vorticity` -- this is what directly serves
     "make sure the RHS composition adjusts correctly as more physics is
     added": a newly-discovered incompatibility is a one-line table entry
     from now on, not a new mechanism.
  6. **`config/loader.py`** -- `load_run_config`/`load_initial_state`
     assemble stages 1-5 into a real, working `RunConfig` + initial
     `State` from a BOUT.inp path. Species are discovered from
     `[hermes] components=` by checking which entries name their own
     section with a `type=` key -- no hardcoded species-name list needed.

  **Capstone end-to-end validation**
  (`tests/parity/test_bout_inp_loader_end_to_end.py`,
  `tests/validation_runs/thermal_conduction_curved/
  bout_inp_loader_metadata.json`): loaded task #37's own real archived
  BOUT.inp (unmodified, the same file already fed to hermes-3) through
  the new loader with **zero hand-written Python `RunConfig`** --
  species discovery, `type=`/`charge`/`AA` (including `AA = 1.0 / 1836.0`
  as a genuine expression, not a plain float) parsing, `thermal_conduction`,
  and `include_collisions` all came from the BOUT.inp text alone. Two
  checks both pass: (1) the loader's evaluated `function=` initial
  conditions match hermes-3's own t=0 dump exactly at every interior
  point (x guard cells differ, per the already-documented coordinates.py
  limitation -- masked, same as every other test); (2) feeding that state
  through `build_rhs` (built from the *loaded* `RunConfig`) reproduces
  hermes-3's own `ddt()` diagnostics to the same genuine machine precision
  every hand-configured parity test in this project already achieves.

  **Follow-up, not yet done**: this end-to-end check exercises species
  discovery + collisions + thermal_conduction; `anomalous_D`/`chi`/`nu`
  field evaluation, boundary-condition parsing, `[Vort]` initial
  conditions, and `diamagnetic_drift_fci`/`sheath_boundary_parallel`
  component mapping are each unit-tested individually (stages 1-5) but not
  yet combined in one real end-to-end BOUT.inp run -- a natural next step
  is rerunning this same pair of checks against
  `trajectory_all_physics_curved_with_sheath`'s real BOUT.inp, which
  exercises all of them at once.

- **2026-07-08 (later still, task #37): thermal_conduction self-consistently
  wired to collision_frequency**: per user direction to start on the
  remaining physics gaps, `evolve_pressure.cxx`'s parallel heat conduction
  term (`kappa_par = kappa_coefficient * Pfloor * tau / AA`,
  `tau = 1/collision_frequency`) is now computed from real
  collision physics (`physics/rhs.py::_apply_thermal_conduction`, run
  after `_apply_collisions`) instead of only accepting a precomputed
  `kappa_par` from an external source. `kappa_coefficient` defaults per
  species type (`is_electron` -> `3.16/sqrt(2)`, `charge==0.0` -> `2.5`
  (neutral), else -> `3.9` (ion) — the equivalent of hermes-3's own
  name-string-based `identifySpeciesType` dispatch, adapted to this
  project's existing charge/`is_electron` partition) with an optional
  per-species override (`SpeciesConfig.kappa_coefficient`).
  `evolve_pressure.py` itself needed no change to its core formula —
  `kappa_par` support already existed there from when the component was
  first ported, gated on a value that was, until now, always supplied
  externally (e.g. read from a hermes-3 dump for validation).

  First attempt naively applied `ion_viscosity.py`'s separately-
  interpolated-factors fix (needed there because `eta/Bxy` combines a
  fresh temporary with `Bxy`, a geometry field carrying real precomputed
  parallel slices) to `kappa_par`'s `Pfloor`/`tau` factors too, on the
  assumption it would generalize. It didn't: a small (~8.7e-11 to ~1.1e-8),
  not-boundary-localized residual remained. Root-caused via direct
  hermes-3 C++ instrumentation of `EvolvePressure::finally()` (reverted
  after, `git diff` confirmed clean): `collision_frequency` (and hence
  `tau`) is itself a fresh temporary built the same `rhs()` call, with no
  precomputed parallel slices of its own — hermes-3's own
  `kappa_par.yup()`/`.ydown()` are a plain, on-demand FCI interpolation of
  the whole *combined* `kappa_par` field, confirmed by comparing three
  candidate interpolation strategies against hermes-3's own printed
  slice values at a real curved-grid point: the naive combined-field
  interpolation matched to the last printed digit; the separately-
  interpolated-factors version did not. Reverted to the naive approach —
  genuine machine precision on the first re-test.

  Along the way, caught and fixed a bug in the *debugging harness itself*
  (not a physics bug): `io/hermes3_dump.py::get_field()` strips the
  y-guard row from a dumped array (returns `ny=8`, not the mesh's full
  `LocalNy=10`), so a raw C++ `Field3D` index and a `get_field()`-derived
  array index differ by one in `y` — an early debug comparison used
  mismatched indices between the two and produced a spurious ~2% apparent
  `collision_frequency` discrepancy that was actually just two different
  grid points being compared. Worth remembering for any future direct-
  C++-instrumentation debugging session that picks a grid index from a
  Python-side `get_field()` array.

  Validated on the real curved `fci-example-1` grid, both species
  (exercising the electron and ion `kappa_coefficient` branches in one
  run), `ddt(P)` to genuine machine precision at 3 real snapshots
  (`tests/validation_runs/thermal_conduction_curved`).

- **2026-07-08 (first multi-step trajectory check, task #36)**: per user
  direction ("let's move on to the multi-step trajectory... it should be
  possible to do both" RHS-per-snapshot and integrated-trajectory checks
  simultaneously), built `tests/validation_runs/trajectory_all_physics_curved`
  (fci-example-1's W7-X grid, `components = h+, e, collisions,
  diamagnetic_drift_fci, vorticity`, h+'s anomalous_diffusion_3d,
  `nout=2` -> t=0, 0.001, 0.002) and its parity test
  (`tests/parity/test_trajectory_all_physics_curved.py`), the first
  validation run in this project combining collisions, diamagnetic drift,
  anomalous diffusion, and vorticity simultaneously on a real curved grid.

  Getting the BOUT.inp to even *run* surfaced two hermes-3
  component-compatibility constraints never exercised by any earlier
  validation run in this project (every prior test used vorticity XOR
  {electron_force_balance, sheath_boundary_parallel}, never both):
  1. `electron_force_balance` and `vorticity` are genuinely mutually
     exclusive in real hermes-3 -- `electron_force_balance.cxx` throws if
     `state["fields"]["phi"]` is already set, since it's an *alternative*
     closure for the parallel electric field, not a supplement to
     vorticity's self-consistent phi solve. Not a bug to fix -- electrons
     here fully evolve their own N/NV/P instead, so no closure component
     is needed.
  2. `sheath_boundary_parallel` and `vorticity` hit a real
     `ComponentScheduler` "already used" write-once conflict over
     `state["fields"]["phi"]` (`sheath_boundary_parallel.cxx` ~line 341)
     with this run's component order. Left out of this first combined run
     rather than chased down further at the time. **Correction (2026-07-08,
     later entry below)**: this was NOT "regardless of listed order" as
     first assumed -- it was purely a component-list-order bug (sheath
     listed before vorticity); listing vorticity first resolves it
     completely, with no architectural conflict at all. See the later
     entry for the full mechanism and
     `trajectory_all_physics_curved_with_sheath` for the corrected,
     working combined run.
  3. `diamagnetic_drift_fci` was originally ordered before
     `electron_force_balance`/`sheath_boundary_parallel` and hit two more
     "already used"/"already set" `ComponentScheduler` errors (reading
     density's boundary value before `sheath_boundary_parallel` sets it;
     writing `momentum_source` after `electron_force_balance` already
     consumed it) -- resolved by reordering, moot once (1)/(2) removed
     those components from this run's final component list.

  With a working reference run in hand, two checks were built, per the
  user's request to do both simultaneously:
  - **`test_rhs_matches_hermes3_at_each_snapshot`**: feeds hermes-3's own
    real evolved state at each of t_index=0,1,2 into bsting_rf's rhs() and
    compares ddt(N/NV/P/Vort) against hermes-3's own ddt() diagnostics at
    that same snapshot -- isolates RHS correctness from integrator
    differences, so (unlike a real trajectory comparison) this CAN be held
    to genuine machine precision. **Passes at the same ~1e-12 to 1e-18 bars
    as `test_vorticity_curved_vs_hermes3.py` at every one of the three
    snapshots** -- confirms the RHS stays correct as the state evolves
    away from the initial condition, not just at t=0.
  - **`test_integrated_trajectory_tracks_hermes3`**: starts from hermes-3's
    t=0 state, integrates forward with bsting_rf's own diffrax integrator
    to real times t=0.001/0.002, and compares against hermes-3's dumped
    state there. Two real findings:
    - `Kvaerno5` (this project's default implicit solver, matching
      hermes-3's own BDF/Newton CVODE) tries a *dense* Newton linear solve
      by default at this problem's real size (`neq=229376`) -- confirmed
      (not assumed) infeasible: a single step attempted a ~22TB
      allocation. Worked around by using `Tsit5` (explicit, adaptive) for
      this first short trajectory instead. A matrix-free/Krylov linear
      solver for the implicit path is real follow-up work for
      `integrate/diffrax_backend.py`, needed before Kvaerno5 is usable at
      production grid sizes.
    - Result with Tsit5 (rtol=1e-8, atol=1e-12, dt0 down to 1e-6):
      density/pressure/vorticity max abs diff ~1e-9 to 1e-12 at both
      t=0.001 and t=0.002; momentum ~6.5e-9 to 2.7e-8 (h+) and similar for
      e (e's *relative* error looks larger, ~1e-3, only because electron
      momentum's absolute scale is tiny -- AA_e = 1/1836). This is
      substantially closer than the "qualitative only" bar the project
      plan sets for integrator-vs-integrator comparisons (Kvaerno5-vs-
      CVODE was flagged as expected to diverge more) -- a good sign for
      RHS correctness, though only two short steps have been checked so
      far.
    - **GPU vs CPU, unprompted but decisive**: this same test took over
      25 minutes on a CPU-only node without finishing (JIT-tracing/
      compiling the full adaptive-step loop, no GPU), and 44.7 seconds on
      a real GPU node (`srun -p gpu --gres=gpu:1`, confirmed `CudaDevice`)
      -- the CPU run was left running per user direction ("no need to
      kill this job... might as well keep it running, since we're on a
      cluster") but the GPU path is what actually produced the numbers
      above. This is the first real GPU exercise of `build_rhs` combined
      with an actual multi-step `diffrax.diffeqsolve` (not just a single
      RHS evaluation) -- confirms the existing GPU pipeline
      (`bsting_rf_gpu_setup` memory, `cluster/run_gpu.sbatch`) extends
      cleanly to genuine trajectory integration, which will matter a lot
      once GPU speed optimization (the plan's M4 milestone) starts.

- **2026-07-08 (later): Kvaerno5 fixed at production grid size; trajectory
  check extended to 10 steps**: per user direction to explain and fix the
  Kvaerno5 dense-solve limitation flagged above while also testing longer
  trajectories. Root cause confirmed precisely: `Kvaerno5`'s Newton
  iteration goes through diffrax's default `root_finder`, `VeryChord`,
  which uses `lineax.AutoLinearSolver` for the per-iteration linear solve
  -- that picks a *dense* direct solve, materializing and factorizing the
  full `neq x neq` Jacobian (`neq=258048` here), which is what actually
  attempted the ~22TB allocation. Not a bsting_rf physics bug -- purely
  the wrong linear-algebra strategy for a state this large (hermes-3's own
  SUNDIALS CVODE never forms a dense Jacobian either, for the same
  reason). Fixed in `integrate/diffrax_backend.py`: `Kvaerno5` is now
  built with `root_finder=optimistix.Newton(..., linear_solver=
  lineax.GMRES(...))` -- GMRES only ever needs Jacobian-vector products,
  available matrix-free via autodiff, so the Jacobian is never
  materialized. One real wrinkle along the way: `VeryChord` (diffrax's
  default root_finder) caches the Jacobian/linear-solver state across
  Newton iterations as a "chord" optimization, but that cached state isn't
  a valid pytree when the linear solver is GMRES in this diffrax 0.7.2 /
  lineax 0.1.1 pairing -- raised a `TypeError` on a tiny 8x4x8 test grid
  (`tests/unit/test_integrate_plumbing.py`), caught before it ever reached
  the real grid. Switched to `optimistix.Newton` as the root finder
  instead, which recomputes the matrix-free Jacobian-vector product each
  iteration rather than caching it -- passes on both the small grid and
  the real production grid.

  Verified at full problem size on a GPU node (`neq=258048`): a second,
  unrelated OOM appeared after the GMRES fix -- a SLURM `srun` host-memory
  cgroup limit (default 7.5GB) hit at ~7.6GB actual usage. A mundane
  resource request, not an algorithmic wall (unlike the dense-solve
  ~22TB attempt, which is infeasible on any hardware) -- fixed with
  `--mem=32G`.

  With Kvaerno5 now usable, extended the multi-step trajectory check from
  2 to 10 real hermes-3 output steps (`tests/validation_runs/
  trajectory_all_physics_curved_longer`, t=0..0.01, otherwise identical
  BOUT.inp) and its parity test
  (`tests/parity/test_trajectory_all_physics_curved_longer.py`):
  - **RHS-only check, all 11 snapshots**: still genuine machine precision
    (same ~1e-13/1e-12 bars), confirming RHS correctness doesn't decay
    running 5x further from the initial condition.
  - **Integrated-trajectory check, now via the fixed Kvaerno5+GMRES
    instead of the short run's Tsit5 workaround**: max abs diff grows
    smoothly and monotonically from ~1e-9 (t=0.001) to ~1e-7 (t=0.01) for
    density/pressure/vorticity, and ~1e-8 to ~1e-6 for momentum --
    consistent with the expected slow divergence of two independent
    adaptive integrators (bsting_rf's GMRES-Newton Kvaerno5 vs hermes-3's
    BDF-Newton CVODE), not a blowup or a growing-error red flag.
    `e.momentum`'s *relative* error spikes as high as ~44% at some steps
    purely because `e.momentum` itself crosses near-zero at those times;
    its absolute error stays ~1e-7, negligible next to every other field.
    Whole 10-step trajectory: 81s wall time on GPU (JIT compile + all 10
    steps).

  This closes out the Kvaerno5/matrix-free-linear-solver follow-up noted
  in the entry above. Remaining follow-up, unrelated to this fix: add
  `sheath_boundary_parallel` back into the combined run once its
  `vorticity`-ordering conflict is resolved.

- **2026-07-08 (even later): sheath_boundary_parallel/vorticity "conflict"
  was a component-order bug, not an incompatibility**: per user direction
  to investigate the ordering conflict left open above, rather than assume
  it's architectural. Read `include/component.hxx` (hermes-3's write-once
  Options tracking: `set()`/`setBoundary()`/`setCheck()`, which mark/check
  `"final"` and `"final-domain"` attributes on an `Options` node) alongside
  `vorticity.cxx` and `sheath_boundary_parallel.cxx` line by line:
  - `Vorticity::transform()` (vorticity.cxx:713) calls plain `set()` on
    `fields["phi"]` -- `set()` only *checks* prior finality via
    `setCheck()`; it doesn't mark anything final itself.
  - `SheathBoundaryParallel::transform()` reads phi via
    `IS_SET_NOBOUNDARY`/`getNoBoundary` (sheath_boundary_parallel.cxx:132,
    341), which marks only `"final-domain"`, then calls `setBoundary(phi)`
    (line 345), which only checks `"final"` (not `"final-domain"`) --
    unaffected by that marking.
  - `Vorticity::finally()` (vorticity.cxx:720) is the *only* call that
    marks BOTH attributes, via a plain `get<Field3D>()` -- but
    `ComponentScheduler::transform()` runs every component's `transform()`
    before any `finally()` (confirmed in `component_scheduler.cxx`), so
    this always happens strictly after sheath's `setBoundary()` call, no
    matter the listed order between the two components.
  - Conclusion: listing `vorticity` **before** `sheath_boundary_parallel`
    should avoid the conflict entirely. The original failure ("Setting
    value of phi but it has already been used in
    sheath_boundary_parallel.cxx:341") makes sense as the *reverse* order:
    sheath's `IS_SET_NOBOUNDARY` read marks `"final-domain"` first, then
    vorticity's plain `set()` throws, since `setCheck()` checks BOTH
    attributes.

  Verified empirically, not just re-derived from source: reordered to
  `h+, e, collisions, vorticity, sheath_boundary_parallel,
  diamagnetic_drift_fci` (`diamagnetic_drift_fci` still needs to come
  *after* sheath -- already established separately: it reads species
  density via `IS_SET`/`GET_VALUE`, marking both attributes, which would
  block sheath's later `setBoundary(density)` if reversed) and reran the
  full combined-physics reference on
  `tests/validation_runs/trajectory_all_physics_curved_with_sheath`
  (10 steps, t=0..0.01). Runs cleanly, no `ComponentScheduler` errors.

  A first pass at checking the dump showed an alarming `ddt(Vort)` value
  of ~9e11 at an x=0 guard cell, at t=0 only. Initially characterized
  (wrongly, hand-wavily) as "the same kind of guard-cell artifact" as a
  ~6.5e11 value in the sheath-free `trajectory_all_physics_curved_longer`
  run -- **the user correctly pushed back**: "if it isn't present in
  hermes-3, it shouldn't show up here" -- prompting an actual
  investigation instead of an assumption.

  Root cause, found by instrumenting hermes-3's own `Vorticity::transform`/
  `finally` directly (printing `ddt(Vort)` after each additive term, at the
  exact blown-up grid index, gated to the first RHS call; reverted after,
  `git diff` confirmed clean) -- **confirmed genuinely uninitialized
  memory, not a computed value of any kind**:
  - The blow-up traced to exactly one term: the diamagnetic bracket,
    `bracket(logB, P, BRACKET_ARAKAWA)` (vorticity.cxx:670). The parallel
    current term (`Div_par(jpar)`), also instrumented, was confirmed
    well-behaved at the same points (`J`/`g_22` there are themselves huge,
    ~1e11, but cancel cleanly in `Div_par`'s `sqrt(g_22)*Grad_par(f*J/
    sqrt(g_22))/J` form).
  - `bracket(..., BRACKET_ARAKAWA)`'s result field is allocated via
    `emptyFrom()` (BOUT-dev `include/bout/field.hxx:186`), documented
    verbatim as "a data array that is allocated but not initialised".
  - Its Arakawa-scheme kernel (BOUT-dev `src/mesh/difops.cxx:1012`,
    `BOUT_FOR(j2D, result.getRegion2D("RGN_NOBNDRY"))`) only ever writes
    the non-boundary region -- guard cells are never touched.
  - `vorticity.cxx` adds this straight into `ddt(Vort)` with no masking,
    so whatever bit pattern was already sitting in that memory slot is
    what gets dumped. Only visible at t=0 because that's the first time
    in the process's lifetime this exact `Field3D` shape is allocated
    (a "cold" memory page); later RHS calls reuse a recycled buffer
    holding smaller, smoothly-varying leftovers from other legitimate
    computations, not because anything becomes more "correct".

  This *is* genuinely present in hermes-3 -- confirmed by reading
  `ddt(Vort)` out of hermes-3's own C++ object directly, not via the
  dumped NetCDF -- but it is uninitialized memory, not a computed
  diagnostic value in any physical sense. hermes-3 itself defines no
  answer for `ddt(Vort)` at these guard cells (its own kernel explicitly
  skips them), so there is nothing there for bsting_rf to reproduce, and
  excluding them via `mask` is the only correct comparison, not a
  convenient dodge. At the masked interior, `ddt(Vort)` at t=0 is
  bit-identical between the sheath and no-sheath runs (same initial
  condition, unaffected by a component that only touches boundaries),
  confirming `sheath_boundary_parallel`'s real physical effect stays
  confined to the boundary-adjacent region, exactly as expected -- never
  a real physics conflict with vorticity.

  Both trajectory checks pass on this new run
  (`tests/parity/test_trajectory_all_physics_curved_with_sheath.py`):
  - RHS-only, all 11 snapshots: genuine machine precision, same bars as
    every other snapshot check.
  - Integrated trajectory (Kvaerno5+GMRES), 10 steps: max abs diff grows
    smoothly from ~1e-8/1e-11 (t=0.001) to ~1e-5/1e-9 (t=0.01) -- somewhat
    larger than the sheath-free run's ~1e-9 to ~1e-7 (sheath boundary
    conditions add extra numerical stiffness the two independent
    integrators handle slightly differently near the boundary) but still
    far below the sanity bound and tiny relative to field magnitudes.
    84.89s wall time on GPU.

  This closes out the sheath_boundary_parallel follow-up. This combined
  run (collisions + diamagnetic drift + anomalous diffusion + vorticity +
  sheath boundary) is now the most complete real-hermes-3 reference this
  project has validated against.

- **2026-07-07 (vorticity verified on a real curved grid; two genuine bugs
  found and fixed)**: per user direction ("we have no comprehensive tests
  that include vorticity on a curved geometry... let's verify"), built
  `tests/validation_runs/vorticity_curved` (fci-example-1's W7-X grid,
  `components = h+, e, vorticity`, every real default vorticity term on)
  and its parity test. Found and fixed the G1/G3 Christoffel-term
  normalization bug (documented in `grid/geometry.py::normalize_geometry`)
  and replaced the GMRES-per-call Laplacian solve with a one-time dense
  per-y-plane factorization (`operators/laplacian.py::
  factorize_laplacian_per_plane`) — both already reflected in this file's
  earlier entries and `grid/geometry.py`'s own docstring. The remaining,
  much harder problem: pressure's `ddt(P)` disagreed with hermes-3 by
  ~2.5e-3 absolute (dominant relative to its own ~8e-4 scale), worst near
  the x-boundaries, present but nonzero even at the domain center. Two
  independent, genuine bugs were compounding here, both invisible on every
  flat-grid test in this project used until now:
  1. **`operators/perpendicular.py::bracket_std`**: this project's port of
     BOUT-dev's `bracket()` default case (`BRACKET_STD`) used a plain
     central difference to combine the metric-derived velocity with the
     second field's gradient. Reading BOUT-dev source
     (`deriv_store.hxx`/`index_derivs.cxx`) directly found this is wrong:
     `b0xGrad_dot_Grad`'s `VDDX`/`VDDZ` calls default to method `"U1"` --
     first-order upwind (`vc>=0 ? vc*(f.c-f.m) : vc*(f.p-f.c)`), a
     direction-dependent *one-sided* difference, not a central one. Fixed
     `bracket_std` to replicate this exactly (the upwind branch selection
     depends only on the sign of the first field's own derivative, which
     is still a plain central difference via `DDX`/`DDZ`'s own default
     `"C2"` method -- only the *combination* step was wrong). Verified
     directly against hermes-3's own internal `bracket(logB,phi)` value
     via C++ instrumentation at multiple points on multiple y-planes,
     including a large-magnitude (~1.775e-3) near-x-boundary one: matches
     to ~1e-5 relative. On a flat/straight-slab grid `logB` is ~constant,
     making this whole term (and thus this bug) negligible regardless of
     which difference scheme is used -- why it was invisible until now.
  2. **`physics/vorticity.py::diamagnetic_energy_source`** (the deeper,
     more interesting bug): even with (1) fixed, the array-wide pressure
     residual barely changed. An initial diagnosis wrongly blamed
     `ComponentScheduler` ordering (theorizing that `Vorticity::finally()`,
     listed last in `components = h+, e, vorticity`, writes
     `species["energy_source"]` too late for `EvolvePressure::finally()`
     to read it) -- **this was wrong**, caught by direct user challenge
     ("did you not replicate hermes-3 two pass method for updating
     quantities?"). Verified the real mechanism instead, via a
     `DEBUG_CALL_COUNT` probe in `hermes-3.cxx::Hermes::rhs()` plus
     write/read prints in `vorticity.cxx`/`evolve_pressure.cxx`:
     `ComponentScheduler::transform()` runs two fully separate loops --
     *every* component's `transform()`, then *every* component's
     `finally()` -- and the diamagnetic `energy_source` write lives inside
     `Vorticity::transform()`, not `finally()`, so it is always visible to
     species' `finally()` reads within the same `rhs()` call, regardless
     of listed order. The real bug: BOUT-dev's `bracket(f, g)` (default
     `BRACKET_STD` case) already returns `bracket_factor * bracket_std(f,
     g)` internally, but hermes-3's own source line is `P * 2.0 *
     bracket(logB, phi) * bracket_factor` -- an *explicit* second
     multiplication -- so the real total scaling is `bracket_factor**2`,
     not `bracket_factor`. This project's Python only applied
     `bracket_factor` once, making the term ~1/bracket_factor (~1e7x, at
     the grid point checked) too large. Fixed by squaring it; verified the
     resulting `energy_source` value against hermes-3's own internal value
     to 5 significant figures.
  With both fixes, `h+`/`e` pressure's max abs diff dropped from ~2.5e-3
  to genuine machine precision (~1e-15 to 1e-18 relative) -- density and
  momentum were already there. Test tolerances tightened accordingly
  (`tests/parity/test_vorticity_curved_vs_hermes3.py`).

  A **third, independent bug**, in `physics/vorticity.py::
  parallel_current_vort_source`, was found afterward: `ddt(Vort)` itself
  still disagreed with hermes-3 at ~1.2e-6 relative (2.2e-9 absolute,
  525/29133 masked points over 1e-6 relative) even with density, momentum,
  and pressure all at machine precision -- per the user's explicit
  standard ("1e-9 is not machine precision... verified they give the same
  output to machine precision"), this was not acceptable and was tracked
  down by direct, systematic cross-checking of every relevant C++ function
  (`fci.cxx`, `hermite_spline_xz.cxx`, `evolve_density.cxx`,
  `evolve_momentum.cxx`) rather than assumption. Root cause: hermes-3's
  real `species["momentum"]` (what `Vorticity::finally()` actually reads
  to build `jpar = sum (Z/A)*NV`) is *not* the solver's raw evolved NV --
  `EvolveMomentum::transform()` reconstructs `NV = AA * N * V` (line
  ~140), where `N` is the *already density-floored* state density
  (`evolve_density.cxx`: `set(species["density"], floor(N, 0.0))`) and `V
  = NV_solver / (AA*Nlim)`. Crucially, BOUT-dev's `floor(f, 0.0)`
  (`field.hxx`) floors a field's *own already-FCI-interpolated parallel
  slices* directly (`result.ydown(i)[d] < f -> f`) -- it does not
  re-interpolate an already-floored centre field, and interpolation does
  not commute with flooring/multiplication in general. Confirmed by
  instrumenting `evolve_density.cxx`/`evolve_momentum.cxx` at the worst
  grid point: the *raw* FCI-interpolated `N.ydown()` was `-1.012...` (an
  ordinary Hermite-spline undershoot near low density, nothing pathological),
  clipped to exactly `0.0` by `floor()`, then propagated through `NV =
  AA*N*V`'s parallel-slice product (BOUT-dev's `Field3D operator*`
  computes `result.ydown(i) = lhs.ydown(i) * rhs.ydown(i)` whenever both
  operands have slices) to give `NV.ydown()` *exactly* `0.0` -- which the
  previous implementation (FCI-interpolating the raw solver NV directly)
  did not reproduce. Fixed by reconstructing `jpar`'s parallel slices the
  same way hermes-3 does: `floor(interpolate(N), 0.0) * interpolate(V)`
  per species, rather than `interpolate(N*V)` directly. `ddt(Vort)` now
  matches at ~1.4e-17 absolute / ~1.7e-11 relative (0 of 29133 masked
  points exceeding 1e-10 relative) -- genuine machine precision. All four
  tolerances in `test_vorticity_curved_vs_hermes3.py` tightened to
  1e-12/1e-13 accordingly (from the earlier 1e-7/1e-8, which had been
  masking this ~1e-6 residual).

  Both wrong-then-right diagnoses above share a lesson worth remembering:
  a discrepancy that looks like a **cross-component ordering** issue (data
  "computed but not read") is more likely, in this codebase's real
  component set, to be a **parallel-slice reconstruction** issue --
  hermes-3 frequently rebuilds a state field as an arithmetic expression
  of *other* already-communicated fields (`NV = AA*N*V`, `Sp`'s pressure
  terms, etc.), and BOUT-dev's Field3D arithmetic operators only propagate
  parallel slices when *every* operand already has them, computed
  elementwise per-slice -- which does not commute with flooring or with
  interpolating the reconstructed field directly. Check
  `component_scheduler.cxx`'s actual two-pass order with a call-counter
  probe before assuming an ordering bug; check whether a state field is a
  raw solver variable vs. a `transform()`-reconstructed expression before
  assuming a formula bug.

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

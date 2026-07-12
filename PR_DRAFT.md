# [DRAFT — do not submit yet] Accelerated ZPF likelihoods via pycalphad backends

**Target:** `PhasesResearchLab/ESPEI` `master` ← `Zhyrek/espei` `accelerated-backends`
**Depends on:** the companion pycalphad accelerated-backends PR.

## Summary

One optional module + two packaging extras. The module owns ALL of the
ESPEI-specific logic (zpf_data interpretation, driving-force semantics, the
likelihood); the device/batching machinery it runs on is pycalphad's
generic `pycalphad.gpu.ensemble.EnsemblePointBatcher` +
`pycalphad.gpu.point_solver` public surface, so ESPEI binds to stable
names only. With an accelerated pycalphad
installed, an ESPEI run opts in with a single call:

```python
from espei.error_functions.batched_zpf_error import enable_accelerated_backend
enable_accelerated_backend('c++')   # or 'gpu'
```

which (a) sets the global pycalphad backend, so every equilibrium/calculate
call in every residual accelerates, and (b) swaps the stock ZPFResidual for
`BatchedZPFResidual` in the pluggable residual registry, so ZPF likelihoods
evaluate all tie-line vertex equilibria in a few batched solver launches
instead of one Workspace solve per vertex. Everything else — input YAML,
run_espei, dask parallelism — is unchanged.

## Measured (Cu-Mg, all 7 ESPEI-datasets ZPF sets, 238 regions / 476 driving forces)

- Single likelihood call: **1.94 s → 0.13–0.16 s (≈12.6x)** on pycalphad's
  single-core C++ backend.
- Real emcee run (16 walkers × 30 steps, emcee 2.x pool hook): **837 s →
  20.7 s wall (40x)** with matching acceptance fractions (0.61 vs 0.63) and
  statistically consistent posteriors.
- Whole-ensemble evaluation (`log_prob_ensemble`, one call per proposal
  half-batch): **~10 ms per walker per step, flat from 8 to 1024 walkers**
  on CUDA (165–200x over the serial reference) — a 1024-chain ensemble step
  costs ~12 s on a laptop GPU.

## Fidelity

Driving-force and weight assembly reproduce `calculate_zpf_driving_forces`
semantics exactly (vertex ordering, NaN-hyperplane → zero driving force,
underdetermined-vertex exclusion). On Cu-Mg the total log-likelihood differs
from the stock residual by ~0.08 out of −3934 (sampling-estimate vertices use
the shared grid sample; `sample_df='reference'` reproduces the stock
per-vertex sampling at +0.015). Both are orders of magnitude below MCMC
noise.

## Scope / limitations

- Binary systems fully supported; ternary+ ZPF vertices currently fall back
  to the stock serial path per vertex (batched ternary support is a
  follow-up in pycalphad's `espei_batch`).
- Vertices the batch path cannot serve exactly (missing composition
  conditions → sampling estimates, disordered configurations, near-pure
  compositions) automatically use ESPEI's own code paths.
- `espei[cpp]` / `espei[gpu]` extras pull the matching pycalphad extras;
  system requirements (C++17 compiler; NVIDIA driver + nvcc) are documented
  in pycalphad's BACKENDS.md.

## Checklist before un-drafting

- [ ] Companion pycalphad PR merged/released
- [ ] Decide: YAML input option (e.g. `system.accelerated_backend: c++`)
      vs the explicit enable call
- [ ] CI coverage with the c++ backend

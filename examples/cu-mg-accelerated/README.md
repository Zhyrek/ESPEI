# Cu-Mg MCMC with the accelerated pycalphad backends

`CuMg_MCMC_Accelerated.ipynb` runs ESPEI's Cu-Mg demo single-threaded on the
reference pycalphad solver and on the accelerated `c++` backend
(`mcmc.backend: c++` — one key in the input), compares one likelihood
evaluation and a full sample-sized MCMC run on both, then uses the cheap
accelerated chain for a longer run and pushes the posterior back through
pycalphad into a phase diagram with uncertainty.

Requires a pycalphad build with the accelerated backends
(`pip install pycalphad[cpp]`). Inputs: `cu-mg.tdb` (two liquid-mixing fit
parameters), `phase_models.json`, and seven ZPF datasets under `datasets/`.
Run outputs are written to `run-artifacts/` (gitignored).

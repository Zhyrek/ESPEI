"""
Walker-ensemble likelihood pool for emcee.

emcee's EnsembleSampler evaluates each proposal half-batch through
``pool.map(lnprob, positions)``. This pool ignores the passed callable and
computes the same lnprob = lnprior + sum(residual likelihoods) itself, so
residuals that support whole-ensemble evaluation (``log_prob_ensemble``,
e.g. the batched ZPF residual) are evaluated for ALL walkers in one batched
launch set instead of once per walker; remaining residuals evaluate
per-walker as usual. The math mirrors ``EmceeOptimizer.predict`` exactly
(including the skip-likelihood-on--inf-prior shortcut).

Installed by ``EmceeOptimizer._fit`` when an accelerated pycalphad backend
is active, at least one residual is ensemble-capable, and no user scheduler
(dask) is configured.
"""
import logging

import numpy as np

_log = logging.getLogger(__name__)


class EnsembleLikelihoodPool:
    """emcee-compatible pool that vectorizes ensemble-capable residuals."""

    def __init__(self, prior_rvs, residual_objs):
        self.prior_rvs = list(prior_rvs)
        self.residual_objs = list(residual_objs)
        self._ensemble = [r for r in self.residual_objs
                          if hasattr(r, 'log_prob_ensemble')]
        self._per_walker = [r for r in self.residual_objs
                            if not hasattr(r, 'log_prob_ensemble')]

    def map(self, _func, positions):
        params_matrix = np.asarray(list(positions), dtype=np.float64)
        if params_matrix.ndim == 1:
            params_matrix = params_matrix[None, :]
        W = params_matrix.shape[0]
        lnprior = np.array([
            np.sum([rv.logpdf(theta) for rv, theta in zip(self.prior_rvs, p)])
            for p in params_matrix])
        lnprob = np.where(np.isfinite(lnprior), lnprior, -np.inf)
        active = np.flatnonzero(np.isfinite(lnprior))
        if active.size:
            sub = params_matrix[active]
            lnlike = np.zeros(active.size)
            for res in self._ensemble:
                lnlike += np.asarray(res.log_prob_ensemble(sub), dtype=np.float64)
            for res in self._per_walker:
                lnlike += np.array([res.get_likelihood(p) for p in sub])
            lnprob[active] = lnprior[active] + lnlike
        return lnprob.tolist()

    def close(self):
        pass


def maybe_ensemble_pool(scheduler, ctx):
    """The ensemble pool if it applies, else None.

    Applies when: no user scheduler is configured (a dask pool means the
    user chose process-parallel evaluation), an accelerated pycalphad
    backend is active, and at least one residual can evaluate whole
    ensembles.
    """
    if scheduler is not None:
        return None
    try:
        import pycalphad
        backend = pycalphad.get_backend()
        name = backend[0] if isinstance(backend, tuple) else str(backend)
    except (ImportError, AttributeError):
        return None
    if name in ('default', '', 'None'):
        return None
    residual_objs = ctx.get('residual_objs', [])
    if not any(hasattr(r, 'log_prob_ensemble') for r in residual_objs):
        return None
    prior_rvs = ctx.get('prior_rvs', [])
    _log.info("Using EnsembleLikelihoodPool: whole-ensemble likelihood "
              "evaluation on the %s backend (%d/%d residuals ensemble-capable)",
              name, sum(hasattr(r, 'log_prob_ensemble') for r in residual_objs),
              len(residual_objs))
    return EnsembleLikelihoodPool(prior_rvs, residual_objs)

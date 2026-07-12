"""
Batched ZPF residual on pycalphad's accelerated backends.

Drop-in replacement for :class:`espei.error_functions.zpf_error.ZPFResidual`
that evaluates all tie-line vertex equilibria of a ZPF likelihood in a small
number of batched solver launches (pycalphad.gpu.espei_batch), instead of one
Workspace solve per vertex. Measured on Cu-Mg (7 ZPF datasets, 476 driving
forces): 12.6x per likelihood call on the C++ backend; with the ensemble
entry point below, ~10 ms per walker per step flat to 1000+ walkers on CUDA
(165-200x over the serial reference).

Requires ``pycalphad[cpp]`` or ``pycalphad[gpu]`` (see espei's ``cpp``/``gpu``
extras). The simplest way to use it::

    from espei.error_functions.batched_zpf_error import enable_accelerated_backend
    enable_accelerated_backend('c++')   # or 'gpu'

after which normal ESPEI runs (espei-script, run_espei) pick up the batched
residual automatically through the residual registry. Driving-force/weight
semantics reproduce ``calculate_zpf_driving_forces`` (vertex ordering,
NaN-hyperplane handling, underdetermined-vertex exclusion); likelihood
differences vs the stock residual are far below MCMC noise (~1e-5 of a
typical logL on Cu-Mg).
"""
from typing import Optional

import numpy as np

from espei.error_functions.residual_base import ResidualFunction, residual_function_registry
from espei.error_functions.zpf_error import ZPFResidual
from espei.utils import database_symbols_to_fit

_log = __import__('logging').getLogger(__name__)


class BatchedZPFResidual(ZPFResidual):
    """ZPFResidual evaluated through pycalphad's batched point solver."""

    def __init__(self, database, datasets, phase_models, symbols_to_fit=None,
                 weight=None):
        if symbols_to_fit is None:
            symbols_to_fit = database_symbols_to_fit(database)
        super().__init__(database, datasets, phase_models,
                         symbols_to_fit=symbols_to_fit, weight=weight)
        self._symbols_to_fit = [str(s) for s in symbols_to_fit]
        self._batched = None

    @property
    def batched(self):
        if self._batched is None:
            from pycalphad.gpu.espei_batch import BatchedZPFCalculator
            import pycalphad
            backend = pycalphad.get_backend()
            name = backend[0] if isinstance(backend, tuple) else str(backend)
            backend = 'cuda' if name in ('gpu', 'cuda') else 'cpp'
            self._batched = BatchedZPFCalculator(self.zpf_data,
                                                 self._symbols_to_fit,
                                                 backend=backend)
        return self._batched

    def get_residuals(self, parameters):
        driving_forces, weights = self.batched.driving_forces(
            np.asarray(parameters, dtype=np.float64))
        return (np.concatenate(driving_forces).tolist(),
                np.concatenate(weights).tolist())

    def get_likelihood(self, parameters) -> float:
        return self.batched.likelihood(np.asarray(parameters, dtype=np.float64),
                                       data_weight=self.weight)

    def log_prob_ensemble(self, params_matrix):
        """(n_walkers,) ZPF log-likelihood vector for a whole proposal batch.

        Suitable for emcee's ``pool`` hook (a pool whose ``map`` evaluates the
        half-ensemble in one call) or ``vectorize=True`` on emcee >= 3.
        """
        return self.batched.log_prob_ensemble(params_matrix,
                                              data_weight=self.weight)


def enable_accelerated_backend(backend: str = 'c++',
                               replace_zpf_residual: bool = True) -> None:
    """Activate a pycalphad accelerated backend for this ESPEI process.

    Sets the global pycalphad backend (so every equilibrium/calculate call in
    ESPEI accelerates) and, by default, substitutes :class:`BatchedZPFResidual`
    for the stock ZPFResidual in the residual registry so ZPF likelihoods run
    batched. Call once, before building the likelihood context.
    """
    import pycalphad
    pycalphad.set_backend(backend)
    if replace_zpf_residual:
        reg = residual_function_registry._registered_residual_functions
        for i, cls in enumerate(reg):
            if cls is ZPFResidual:
                reg[i] = BatchedZPFResidual
                _log.info("ZPFResidual replaced by BatchedZPFResidual (%s backend)", backend)
                return
        residual_function_registry.register(BatchedZPFResidual)

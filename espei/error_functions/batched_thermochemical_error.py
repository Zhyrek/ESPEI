"""
Batched non-equilibrium (fixed-configuration) thermochemical residual.

The stock ``FixedConfigurationPropertyResidual`` builds a Workspace with a
NoSolveSolver for every data sample on every likelihood call, only to evaluate
a single model property expression at fixed site fractions. This drop-in
subclass precomputes the (statevars + site fraction) dof row for every sample
once, then evaluates the property over all samples of a data group in one call
to pycalphad's accelerated property evaluator (generated C, fit parameters in
trailing dof slots read live from the PhaseRecordFactory).

Semantics are unchanged: the same ``thermochemical_data`` groups (built by
``get_thermochemical_data``, including reference-state shifts and excluded
model contributions), the same weights, and the same normal log-pdf. Any group
whose evaluator cannot be built (e.g. custom Model subclasses) falls back to
the stock per-sample path for that group only.
"""
import logging

import numpy as np
from scipy.stats import norm

from espei.error_functions.non_equilibrium_thermochemical_error import (
    FixedConfigurationPropertyResidual,
    compute_fixed_configuration_property_differences,
)

try:
    from pycalphad.gpu.gpu_calculate import get_grid_evaluator
    _ACCELERATED_PYCALPHAD = True
except ImportError:
    _ACCELERATED_PYCALPHAD = False

_log = logging.getLogger(__name__)


class BatchedFixedConfigurationPropertyResidual(FixedConfigurationPropertyResidual):
    """FixedConfigurationPropertyResidual with batched property evaluation.

    The property evaluation always uses the single-threaded C++ evaluator
    (sample counts per group are far below where the CUDA path wins, and the
    C++ toolchain is a prerequisite of both accelerated backends).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._groups = None  # built lazily (and rebuilt per worker process)

    def __getstate__(self):
        # dask/multiprocessing pickle residuals to workers; compiled evaluators
        # hold ctypes handles that cannot cross process boundaries.
        state = self.__dict__.copy()
        state['_groups'] = None
        return state

    def _build_groups(self):
        """Per data group: (dof rows, evaluator, param index map) or None."""
        groups = []
        for data in self.thermochemical_data:
            entry = None
            if _ACCELERATED_PYCALPHAD:
                try:
                    entry = self._build_group(data)
                except Exception as e:
                    _log.debug("Batched thermochemical evaluator unavailable for "
                               "%s(%s), using stock path: %r",
                               data['prop'], data['phase_name'], e)
            groups.append(entry)
        n_batched = sum(e is not None for e in groups)
        _log.info("BatchedFixedConfigurationPropertyResidual: %d/%d data groups batched",
                  n_batched, len(groups))
        return groups

    def _build_group(self, data):
        phase_name = data['phase_name']
        prf = data['phase_record_factory']
        models = data['model']
        output = data['output']
        points = np.atleast_2d(np.asarray(data['calculate_dict']['points'], dtype=np.float64))
        # The stock path iterates range(len(values)), indexing points and each
        # state-variable array by sample index; ESPEI's assembled arrays can be
        # OVER-length (e.g. N repeated per concatenation), so slice rather than
        # require equal lengths — exactly the entries the stock path reads.
        n_samples = len(np.asarray(data['calculate_dict']['values']).reshape(-1))
        if points.shape[0] < n_samples:
            raise ValueError(f"{points.shape[0]} point rows for {n_samples} samples")
        points = points[:n_samples]
        statevar_names = [str(sv) for sv in prf.state_variables]
        sv_cols = []
        for name in statevar_names:
            vals = np.asarray(data['str_statevar_dict'][name], dtype=np.float64).reshape(-1)
            if vals.size == 1:
                vals = np.repeat(vals, n_samples)
            if vals.size < n_samples:
                raise ValueError(f"state variable {name} has {vals.size} values "
                                 f"for {n_samples} samples")
            sv_cols.append(vals[:n_samples])
        dof = np.ascontiguousarray(np.column_stack(sv_cols + [points]))
        evaluate = get_grid_evaluator('cpp', prf.comps, [phase_name], models,
                                      prf, output=output)
        # Map the factory's (name-sorted) fit-parameter order onto the
        # caller's symbols_to_fit order so param_values can be poked in place.
        fit_order = {str(s): i for i, s in enumerate(self._symbols_to_fit)}
        param_idx = np.array([fit_order[str(s)] for s in prf.param_symbols], dtype=np.intp)
        return (dof, evaluate, param_idx, prf, phase_name)

    def _group_differences(self, data, entry, parameters_array):
        """Differences (predicted - observed) for one data group."""
        dof, evaluate, param_idx, prf, phase_name = entry
        if len(param_idx):
            prf.param_values[:] = np.asarray(parameters_array, dtype=np.float64)[param_idx]
        out = np.zeros(dof.shape[0])
        evaluate(phase_name, dof, out)
        return out - np.asarray(data['calculate_dict']['values'], dtype=np.float64).reshape(-1)

    def _all_differences(self, parameters_array):
        """Per-group difference arrays, batched where possible."""
        if self._groups is None:
            self._groups = self._build_groups()
        parameters_array = np.asarray(parameters_array, dtype=np.float64)
        results = []
        for data, entry in zip(self.thermochemical_data, self._groups):
            if entry is not None:
                diffs = self._group_differences(data, entry, parameters_array)
            else:
                params = dict(zip([str(s) for s in self._symbols_to_fit],
                                  parameters_array.tolist()))
                diffs = np.array(compute_fixed_configuration_property_differences(
                    self.dbf, data, params)).reshape(-1)
            results.append(diffs)
        return results

    def get_residuals(self, parameters):
        residuals = []
        weights = []
        for data, diffs in zip(self.thermochemical_data,
                               self._all_differences(parameters)):
            dataset_residuals = list(diffs)
            residuals.extend(dataset_residuals)
            dataset_weights = np.asarray(data["weights"], dtype=float).flatten().tolist()
            if len(dataset_weights) != len(dataset_residuals):
                assert len(dataset_weights) == 1
                dataset_weights = [float(dataset_weights[0]) for _ in range(len(dataset_residuals))]
            weights.extend(dataset_weights)
        return residuals, weights

    def get_likelihood(self, parameters) -> float:
        prob_error = 0.0
        for data, diffs in zip(self.thermochemical_data,
                               self._all_differences(parameters)):
            probabilities = norm.logpdf(diffs, loc=0, scale=data['weights'])
            prob_error += np.sum(probabilities)
        return prob_error

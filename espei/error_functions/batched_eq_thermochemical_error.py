"""
Batched equilibrium thermochemical residual.

The stock ``EquilibriumPropertyResidual`` runs one Workspace equilibrium per
(composition point x potential grid) per likelihood call and evaluates the
property through the property framework. This drop-in subclass solves all of
a dataset's equilibrium points in one batched point-solver launch and
evaluates the property at the converged states with the generated property
functions (NP-weighted over stable composition sets — the same semantics as
``ModelComputedProperty.compute_property``), including reference-shifted
outputs like ``HMR`` (the shifted models from ``build_eqpropdata`` are used
directly).

Datasets the batch path cannot serve (non-symbolic outputs, custom Model
classes, multiple pressures) fall back whole; individual points at
composition boundaries or failed solves fall back to a per-point Workspace.
NaN/inf differences short-circuit the likelihood to -inf, as stock.
"""
import itertools
import logging
from collections import OrderedDict

import numpy as np
from scipy.stats import norm

from pycalphad import Model, Workspace, as_property, variables as v

from espei.error_functions.equilibrium_thermochemical_error import (
    EquilibriumPropertyResidual, calc_prop_differences)
from espei.shadow_functions import update_phase_record_parameters

try:
    from pycalphad.gpu.ensemble import EnsemblePointBatcher
    from pycalphad.gpu.point_solver import PointList, point_hull
    from pycalphad.gpu.gpu_calculate import get_grid_evaluator
    _ACCELERATED_PYCALPHAD = True
except ImportError:
    _ACCELERATED_PYCALPHAD = False

_log = logging.getLogger(__name__)

_X_BOUND = 1e-9


class BatchedEquilibriumPropertyResidual(EquilibriumPropertyResidual):
    """EquilibriumPropertyResidual with batched equilibrium+property evaluation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._entries = None  # built lazily; rebuilt per worker process

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_entries'] = None
        return state

    # ------------------------------------------------------------- setup
    def _build_entries(self):
        entries = []
        for data in self.property_data:
            entry = None
            if _ACCELERATED_PYCALPHAD:
                try:
                    entry = self._build_entry(data)
                except Exception as e:
                    _log.debug("Batched eq-thermochemical machinery unavailable "
                               "for %s (%s), using stock path: %r",
                               data.reference, data.output, e)
            entries.append((data, entry))
        n_batched = sum(e is not None for _, e in entries)
        _log.info("BatchedEquilibriumPropertyResidual: %d/%d datasets batched",
                  n_batched, len(entries))
        return entries

    def _build_entry(self, data):
        output = data.output
        if not (isinstance(output, str) and output.isidentifier()):
            raise ValueError(f"output {output!r} is not a plain Model property")
        models = data.models
        for ph in data.phases:
            if type(models[ph]) is not Model:
                raise RuntimeError("plain Model instances only")
        prf = data.phase_record_factory

        # enumerate points in the stock evaluation order: composition-conds
        # major, potential grid (sorted key order) minor
        pot_keys = list(data.potential_conds.keys())
        pot_vals = [np.atleast_1d(np.asarray(data.potential_conds[k], dtype=np.float64))
                    for k in pot_keys]
        pot_grid = list(itertools.product(*pot_vals))
        rows = []
        for comp_conds in data.composition_conds:
            for pot_pt in pot_grid:
                cond = dict(zip(pot_keys, pot_pt))
                rows.append((cond, comp_conds))
        n = len(rows)
        T = np.array([float(c[0].get(v.T)) for c in rows])
        P = np.array([float(c[0].get(v.P, 101325.0)) for c in rows])
        N = np.array([float(c[0].get(v.N, 1.0)) for c in rows])
        if np.unique(P).size != 1 or not np.allclose(N, 1.0):
            raise ValueError("batched path requires a single pressure and N=1")

        batcher = EnsemblePointBatcher(data.dbf, data.species, data.phases,
                                       models, prf,
                                       [str(s) for s in data.params_keys],
                                       backend='cpp')
        nonvacant = batcher.nonvacant
        X_mat = np.zeros((n, len(nonvacant)))
        mask = np.zeros((n, len(nonvacant)), dtype=bool)
        for i, (_, comp_conds) in enumerate(rows):
            s = 0.0
            for xkey, xval in comp_conds.items():
                ci = nonvacant.index(str(xkey)[2:])
                X_mat[i, ci] = float(xval)
                mask[i, ci] = True
                s += float(xval)
            rest = np.flatnonzero(~mask[i])
            X_mat[i, rest] = (1.0 - s) / max(len(rest), 1)
        fixed_ok = np.array([
            np.all((X_mat[i, mask[i]] > _X_BOUND) & (X_mat[i, mask[i]] < 1 - _X_BOUND))
            and _X_BOUND < 1.0 - X_mat[i, mask[i]].sum() < 1 - _X_BOUND
            for i in range(n)])
        if not fixed_ok.any():
            raise ValueError("no batchable points")
        batcher.finalize_domain(np.unique(T[fixed_ok]), P=float(P[0]))
        i0 = int(np.flatnonzero(fixed_ok)[0])
        xdict0 = {nonvacant[ci]: float(X_mat[i0, ci])
                  for ci in np.flatnonzero(mask[i0])}
        spec_row0 = batcher.solver.build_spec_row0(
            {'N': 1.0, 'P': float(P[i0]), 'T': float(T[i0])}, x_conditions=xdict0)
        # per-phase site-fraction counts for property dof rows
        pdof = {ph: len(models[ph].site_fractions) for ph in data.phases}
        name_by_idx = {idx: name for name, idx in batcher.solver.name_to_idx.items()}
        return {
            'batcher': batcher, 'spec_row0': spec_row0,
            'T': T, 'P': P, 'X': X_mat, 'mask': mask, 'batchable': fixed_ok,
            'rows': rows, 'pdof': pdof, 'name_by_idx': name_by_idx,
        }

    # -------------------------------------------------------- evaluation
    def _property_at_points(self, data, entry, res, idx, parameters):
        """NP-weighted property at converged batch results (reference
        ModelComputedProperty semantics); NaN where the solve failed."""
        batcher = entry['batcher']
        prf = data.phase_record_factory
        evaluate = get_grid_evaluator('cpp', prf.comps, list(data.phases),
                                      data.models, prf, output=data.output)
        n = len(idx)
        NP = res['NP']; Y = res['Y']; pids = res['phase_ids']
        vals = np.where(res['converged'], 0.0, np.nan)
        statevars = np.column_stack([np.ones(n), entry['P'][idx], entry['T'][idx]])
        for model_idx, ph in entry['name_by_idx'].items():
            pd = entry['pdof'][ph]
            with np.errstate(invalid='ignore'):
                ri, ci = np.nonzero((pids == model_idx) & (np.nan_to_num(NP) > 0.0))
            if ri.size == 0:
                continue
            dof = np.concatenate([statevars[ri], Y[ri, ci, :pd]], axis=1)
            out = np.zeros(ri.size)
            evaluate(ph, np.ascontiguousarray(dof), out)
            np.add.at(vals, ri, NP[ri, ci] * out)
        return vals

    def _stock_point_value(self, data, cond_dict, params_dict):
        wks = Workspace(database=data.dbf, components=data.species,
                        phases=data.phases, models=data.models,
                        phase_record_factory=data.phase_record_factory,
                        parameters=params_dict)
        wks.conditions = cond_dict
        wks.parameters = params_dict
        wks.models = data.models
        wks.phase_record_factory = data.phase_record_factory
        return float(np.atleast_1d(wks.get(as_property(data.output)))[0])

    def _dataset_differences(self, data, entry, parameters):
        update_phase_record_parameters(data.phase_record_factory, parameters)
        params_dict = OrderedDict(zip(map(str, data.params_keys), parameters))
        batcher = entry['batcher']
        T, P, X_mat, mask = entry['T'], entry['P'], entry['X'], entry['mask']
        batchable = entry['batchable']
        n = len(T)
        calculated = np.full(n, np.nan)
        bidx = np.flatnonzero(batchable)
        if bidx.size:
            grid = batcher._make_grid(dict(params_dict))
            prow = np.tile(np.asarray(parameters, dtype=np.float64),
                           (bidx.size, 1)) if len(parameters) else None
            pts = PointList(T=T[bidx], P=P[bidx], N=1.0, X=X_mat[bidx],
                            x_cond_mask=mask[bidx], params=prow)
            hull = point_hull(pts, grid, batcher.nonvacant,
                              grid_T=batcher._unique_T)
            res = batcher.solver.solve(pts, hull, grid, entry['spec_row0'],
                                       batcher.state_variables,
                                       batcher.nonvacant,
                                       grid_T=batcher._unique_T)
            calculated[bidx] = self._property_at_points(data, entry, res,
                                                        bidx, parameters)
        for i in range(n):
            if np.isfinite(calculated[i]):
                continue
            cond, comp_conds = entry['rows'][i]
            cond_dict = OrderedDict({**cond, **comp_conds})
            try:
                calculated[i] = self._stock_point_value(data, cond_dict, params_dict)
            except Exception:
                calculated[i] = np.nan
        samples = np.asarray(data.samples, dtype=np.float64)
        return calculated - samples, np.asarray(data.weight, dtype=np.float64)

    def _all_differences(self, parameters):
        if self._entries is None:
            self._entries = self._build_entries()
        parameters = np.asarray(parameters, dtype=np.float64)
        out = []
        for data, entry in zip(self.property_data, (e for _, e in self._entries)):
            if entry is not None:
                out.append(self._dataset_differences(data, entry, parameters))
            else:
                out.append(calc_prop_differences(data, parameters))
        return out

    def get_residuals(self, parameters):
        residuals, weights = [], []
        for diffs, wts in self._all_differences(parameters):
            residuals.extend(np.asarray(diffs).tolist())
            weights.extend(np.asarray(wts).tolist())
        return residuals, weights

    def get_likelihood(self, parameters) -> float:
        prob = 0.0
        for diffs, wts in self._all_differences(parameters):
            diffs = np.asarray(diffs, dtype=np.float64)
            if np.any(np.isinf(diffs) | np.isnan(diffs)):
                return -np.inf
            prob += np.sum(norm(loc=0.0, scale=wts).logpdf(diffs))
        return float(prob)

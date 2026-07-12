"""
Batched activity residual.

The stock ``ActivityResidual`` builds one Workspace per data point per
likelihood call (each rebuilds models and phase records before solving a
single fully-determined equilibrium). This drop-in subclass builds the
per-dataset subsystem (models, phase records, point-batch solver) once and
evaluates all of a dataset's sample equilibria in one batched launch through
pycalphad's accelerated point solver, reading the component's chemical
potential from the batch results.

Semantics follow ``calculate_activity_residuals`` exactly: the same
reference-state equilibrium (still a Workspace: it is one solve per dataset
and often sits at a pure-component boundary the batch path excludes), the
same target chemical potentials, weights, and NaN -> -inf likelihood
handling. Sample points the batch path cannot serve (compositions at or
beyond the dilute clamp, multiple pressures, solver failures) fall back to
the stock per-point Workspace path; datasets whose machinery cannot be
built at all fall back entirely.
"""
import logging

import numpy as np
import tinydb
from scipy.stats import norm

from pycalphad import Database, Model, Workspace, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.utils import filter_phases, unpack_species

from espei.error_functions.activity_error import (
    ActivityResidual, target_chempots_from_activity, _map_coord_to_variable)
from espei.core_utils import ravel_conditions

try:
    from pycalphad.gpu.ensemble import EnsemblePointBatcher
    from pycalphad.gpu.point_solver import PointList, point_hull
    _ACCELERATED_PYCALPHAD = True
except ImportError:
    _ACCELERATED_PYCALPHAD = False

_log = logging.getLogger(__name__)

# match the accelerated equilibrium gate's dilute bound: outside this range the
# reference path applies its own clamping semantics, so those points fall back
_X_BOUND = 1e-9


class BatchedActivityResidual(ActivityResidual):
    """ActivityResidual with batched sample-point equilibria."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._entries = None  # built lazily; rebuilt per worker process

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_entries'] = None
        return state

    # ------------------------------------------------------------- setup
    def _build_entries(self):
        kw = self._activity_likelihood_kwargs
        dbf, comps, phases = kw['dbf'], kw['comps'], kw['phases']
        datasets = kw['datasets']
        activity_datasets = datasets.search(
            (tinydb.where('output').test(lambda x: 'ACR' in x)) &
            (tinydb.where('components').test(lambda x: set(x).issubset(comps))))
        entries = []
        for ds in activity_datasets:
            entry = None
            if _ACCELERATED_PYCALPHAD:
                try:
                    entry = self._build_entry(dbf, phases, ds)
                except Exception as e:
                    _log.debug("Batched activity machinery unavailable for %s "
                               "(%s), using stock path: %r",
                               ds.get('reference', ''), ds['output'], e)
            entries.append((ds, entry))
        n_batched = sum(e is not None for _, e in entries)
        _log.info("BatchedActivityResidual: %d/%d activity datasets batched",
                  n_batched, len(entries))
        return entries

    def _build_entry(self, dbf, phases, ds):
        acr_component = ds['output'].split('_')[1]
        data_comps = ds['components']
        data_phases = filter_phases(dbf, unpack_species(dbf, data_comps),
                                    candidate_phases=phases)
        # condition points, exactly as the stock loop assembles them
        conds_list = [(cond, value) for cond, value in ds['conditions'].items()
                      if cond not in ('P', 'T')]
        cond_arrays = {}
        P = T = None
        for comp_name, comp_x in conds_list:
            P, T, X = ravel_conditions(ds['values'], ds['conditions']['P'],
                                       ds['conditions']['T'], comp_x)
            cond_arrays[str(_map_coord_to_variable(comp_name))] = X
        if P is None or np.unique(P).size != 1:
            raise ValueError("batched activity requires a single pressure per dataset")

        species = sorted(unpack_species(dbf, data_comps), key=str)
        models = {ph: Model(dbf, data_comps, ph, parameters=self._symbols_to_fit)
                  for ph in data_phases}
        for ph in data_phases:
            if type(models[ph]) is not Model:
                raise RuntimeError("plain Model instances only")
        prf = PhaseRecordFactory(dbf, species, {v.N, v.P, v.T}, models,
                                 parameters={s: 0 for s in self._symbols_to_fit})
        batcher = EnsemblePointBatcher(dbf, species, data_phases, models, prf,
                                       self._symbols_to_fit, backend='cpp')
        nonvacant = batcher.nonvacant
        n = len(T)
        X_mat = np.zeros((n, len(nonvacant)), dtype=np.float64)
        mask = np.zeros(len(nonvacant), dtype=bool)
        for key, vals in cond_arrays.items():
            comp_idx = nonvacant.index(key[2:])  # 'X_CU' -> 'CU'
            X_mat[:, comp_idx] = vals
            mask[comp_idx] = True
        # batchable = every fixed composition safely inside the dilute clamp
        fixed = X_mat[:, mask]
        batchable = np.all((fixed > _X_BOUND) & (fixed < 1.0 - _X_BOUND), axis=1)
        if not batchable.any():
            raise ValueError("no batchable sample points")
        batcher.finalize_domain(np.unique(T[batchable]), P=float(P[0]))
        i0 = int(np.flatnonzero(batchable)[0])
        fixed_keys = [k for k in cond_arrays]
        spec_row0 = batcher.solver.build_spec_row0(
            {'N': 1.0, 'P': float(P[i0]), 'T': float(T[i0]),
             fixed_keys[0]: float(cond_arrays[fixed_keys[0]][i0])},
            nonvacant[int(np.flatnonzero(mask)[0])])
        return {
            'acr': acr_component,
            'acr_idx': nonvacant.index(acr_component),
            'data_comps': data_comps,
            'data_phases': data_phases,
            'batcher': batcher,
            'spec_row0': spec_row0,
            'P': P, 'T': T, 'X': X_mat, 'mask': mask,
            'batchable': batchable,
            'cond_arrays': cond_arrays,
        }

    # -------------------------------------------------------- evaluation
    def _stock_point_mu(self, dbf, entry_or_ds, params_dict, conds, acr, phases, comps):
        wks = Workspace(database=dbf, components=comps, phases=phases,
                        conditions=conds, parameters=params_dict)
        return float(wks.get(v.MU(acr)))

    def _dataset_residuals(self, dbf, ds, entry, params_dict, parameters, data_weight):
        std_dev = 500  # J/mol, as the stock path
        acr = entry['acr']
        batcher = entry['batcher']
        P, T, X_mat, mask = entry['P'], entry['T'], entry['X'], entry['mask']
        batchable = entry['batchable']
        n = len(T)

        # reference-state chemical potential (one Workspace solve; often at a
        # pure-component boundary, which the batch path excludes by design)
        ref = ds['reference_state']
        ref_conditions = {_map_coord_to_variable(coord): val
                          for coord, val in ref['conditions'].items()}
        wks_ref = Workspace(database=dbf, components=entry['data_comps'],
                            phases=ref['phases'], conditions=ref_conditions,
                            parameters=params_dict)

        computed_mu = np.full(n, np.nan)
        try:
            from espei.shadow_functions import update_phase_record_parameters
            update_phase_record_parameters(batcher.prf, parameters)
        except Exception:
            pass
        bidx = np.flatnonzero(batchable)
        if bidx.size:
            grid = batcher._make_grid(params_dict)
            prow = np.tile(parameters, (bidx.size, 1)) if len(parameters) else None
            pts = PointList(T=T[bidx], P=P[bidx], N=1.0, X=X_mat[bidx],
                            x_cond_mask=np.tile(mask, (bidx.size, 1)),
                            params=prow)
            hull = point_hull(pts, grid, batcher.nonvacant,
                              grid_T=batcher._unique_T)
            res = batcher.solver.solve(pts, hull, grid, entry['spec_row0'],
                                       batcher.state_variables,
                                       batcher.nonvacant,
                                       grid_T=batcher._unique_T)
            computed_mu[bidx] = res['MU'][:, entry['acr_idx']]
            # a batch point that failed to converge falls back per-point below
            computed_mu[bidx[~np.isfinite(res['GM'])]] = np.nan

        for i in range(n):
            if np.isfinite(computed_mu[i]):
                continue
            conds = {v.P: P[i], v.T: T[i]}
            for key, vals in entry['cond_arrays'].items():
                conds[_map_coord_to_variable(key)] = vals[i]
            computed_mu[i] = self._stock_point_mu(
                dbf, ds, params_dict, conds, acr,
                entry['data_phases'], entry['data_comps'])

        activities = np.array(ds['values']).flatten()
        target_mu = target_chempots_from_activity(acr, activities, T, wks_ref)
        residuals = (computed_mu - np.asarray(target_mu, dtype=float)).tolist()
        weight = std_dev / data_weight / ds.get('weight', 1.0)
        return residuals, [weight] * n

    def _all_residuals(self, parameters):
        if self._entries is None:
            self._entries = self._build_entries()
        parameters = np.asarray(parameters, dtype=np.float64)
        params_dict = {name: val for name, val in
                       zip(self._symbols_to_fit, parameters.tolist())}
        kw = self._activity_likelihood_kwargs
        residuals, weights = [], []
        for ds, entry in self._entries:
            if entry is not None:
                r, w = self._dataset_residuals(kw['dbf'], ds, entry, params_dict,
                                               parameters, kw['data_weight'])
            else:
                from espei.error_functions.activity_error import calculate_activity_residuals
                single_db = _SingleDatasetView(ds)
                r, w = calculate_activity_residuals(
                    kw['dbf'], kw['comps'], kw['phases'], single_db,
                    parameters=params_dict, phase_models=kw['phase_models'],
                    callables=kw['callables'], data_weight=kw['data_weight'])
            residuals.extend(r)
            weights.extend(w)
        return residuals, weights

    def get_residuals(self, parameters):
        return self._all_residuals(parameters)

    def get_likelihood(self, parameters) -> float:
        residuals, weights = self._all_residuals(parameters)
        likelihood = np.sum(norm(0, scale=weights).logpdf(residuals))
        if np.isnan(likelihood):
            return -np.inf
        return likelihood


class _SingleDatasetView:
    """Minimal TinyDB-like view exposing one dataset to the stock functions."""

    def __init__(self, ds):
        self._ds = ds

    def search(self, _query):
        return [self._ds]

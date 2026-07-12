"""
Batched ZPF likelihoods on pycalphad's accelerated backends.

``BatchedZPFCalculator`` evaluates every tie-line vertex equilibrium of a
ZPF likelihood in a few batched point-solver launches; walker ensembles
(whole emcee proposal batches) evaluate in one launch set per step. All
device machinery is pycalphad's generic
:class:`pycalphad.gpu.ensemble.EnsemblePointBatcher`; everything in this
module is ESPEI domain logic (zpf_data interpretation,
``calculate_zpf_driving_forces`` semantics, the likelihood).

Measured on Cu-Mg (7 ZPF datasets, 476 driving forces): 12.6x per
likelihood on the C++ backend; ~10 ms per walker per step flat to 1000+
walkers on CUDA. ``sample_df='reference'`` reproduces the stock residual's
log-likelihood exactly.

Opt in with one call::

    from espei.error_functions.batched_zpf_error import enable_accelerated_backend
    enable_accelerated_backend('c++')   # or 'gpu'
"""
import logging

import numpy as np

# The accelerated machinery ships with pycalphad's optional backends
# (pip install pycalphad[cpp] / pycalphad[gpu]). This module must import
# cleanly against stock pycalphad (ESPEI's CI and default installs), so the
# classes degrade to a clear error at instantiation instead of breaking
# collection/imports.
try:
    from pycalphad.gpu.ensemble import EnsemblePointBatcher
    from pycalphad.gpu.point_solver import PointList, point_hull, device_point_hull
    _ACCELERATED_PYCALPHAD = True
except ImportError:  # stock pycalphad without the accelerated backends
    _ACCELERATED_PYCALPHAD = False
    EnsemblePointBatcher = object
    PointList = point_hull = device_point_hull = None

from espei.error_functions.residual_base import ResidualFunction, residual_function_registry
from espei.error_functions.zpf_error import ZPFResidual
from espei.utils import database_symbols_to_fit

_log = logging.getLogger(__name__)

_X_MIN = 1e-6
_X_MAX = 1.0 - 1e-6


def _vertex_x_conditions(vertex):
    """All independent (X(comp), value) pairs of a vertex, sorted by name."""
    items = sorted(vertex.comp_conds.items(), key=lambda kv: str(kv[0]))
    return items or None


def _batchable(vertex):
    if vertex.has_missing_comp_cond or vertex.is_disordered:
        return False
    items = _vertex_x_conditions(vertex)
    if not items:
        return False
    vals = [float(x) for _, x in items]
    # every prescribed composition AND the dependent remainder in bounds
    return (all(_X_MIN <= x <= _X_MAX for x in vals)
            and _X_MIN <= 1.0 - sum(vals) <= _X_MAX)



class BatchedZPFCalculator(EnsemblePointBatcher):
    """Batched drop-in for ``calculate_zpf_driving_forces``.

    Parameters
    ----------
    zpf_data : output of ``espei.error_functions.zpf_error.get_zpf_data``
    param_names : sorted fit-parameter symbol names (str order must match
        ``extract_parameters``)
    backend : 'cpp'/'c++' or 'cuda'/'gpu'
    sample_df : 'grid' (vectorized estimate on the shared grid sample) or
        'reference' (ESPEI's serial per-vertex sampling; exact stock logL)
    """

    def __init__(self, zpf_data, param_names, pdens=60, verbose=False,
                 backend='cpp', walker_chunk=64, sample_df='grid'):
        if not _ACCELERATED_PYCALPHAD:
            raise ImportError(
                "BatchedZPFCalculator requires a pycalphad build with the "
                "accelerated backends (pip install pycalphad[cpp] or "
                "pycalphad[gpu]); the installed pycalphad has no "
                "pycalphad.gpu package")
        self.zpf_data = zpf_data
        self.sample_df = sample_df
        region0 = zpf_data[0]['phase_regions'][0]
        vtx0 = (region0.hyperplane_vertices or region0.vertices)[0]
        super().__init__(zpf_data[0]['dbf'], region0.species,
                         list(region0.phases), dict(region0.models),
                         vtx0.phase_record_factory, param_names,
                         backend=backend, walker_chunk=walker_chunk,
                         pdens=pdens, verbose=verbose)
        self._plan()   # sets self._unique_T / self._P from the vertex domain
        # one spec template per prescribed-X count (build_spec_rows requires a
        # count-uniform batch; binary vertices have 1, ternary 2, ...)
        self.spec_row0 = {}
        for nc, rows in self._hyp_groups.items():
            self.spec_row0[nc] = self._spec_row_for(rows[0])
        for (_ph, nc), rows in self._iso_groups.items():
            if nc not in self.spec_row0:
                self.spec_row0[nc] = self._spec_row_for(rows[0])

    def _spec_row_for(self, row):
        T, P, xconds = row[3], row[4], row[5]
        xdict = {self.nonvacant[ci]: xv for ci, xv in xconds}
        return self.solver.build_spec_row0({'N': 1.0, 'P': P, 'T': T},
                                           x_conditions=xdict)

    def _plan(self):
        """Enumerate vertex solves into point-list rows (parameter-free)."""
        # job maps: (dg, pr, hv/vi) -> ('hyp', nc, row) | ('iso', phase, nc, row) | ('serial',)
        # rows are grouped by prescribed-X count nc (build_spec_rows requires
        # count-uniform batches; binary vertices nc=1, ternary nc=2, ...)
        self.hyp_jobs = {}
        self.df_jobs = {}
        self._hyp_groups = {}               # nc -> [(dg, pr, hv, T, P, xconds)]
        self._iso_groups = {}               # (phase, nc) -> rows

        def _xconds(vtx):
            return tuple(sorted(
                (self.nonvacant.index(str(k)[2:]), float(val))
                for k, val in _vertex_x_conditions(vtx)))

        _batch_species = {str(sp) for sp in self.species}
        for dg, data in enumerate(self.zpf_data):
            for pr, region in enumerate(data['phase_regions']):
                pot = {str(k): float(vv) for k, vv in region.potential_conds.items()}
                T, P = pot['T'], pot.get('P', 101325.0)
                # subsystem datasets (fewer components than the batcher's
                # system) solve in THEIR OWN system on the reference path;
                # batching them here would smear the dependent remainder over
                # components the data excludes.
                same_system = {str(sp) for sp in region.species} == _batch_species
                for hv, vtx in enumerate(region.hyperplane_vertices):
                    if vtx.has_missing_comp_cond:
                        continue  # contributes nothing to the hyperplane
                    if same_system and _batchable(vtx):
                        xc = _xconds(vtx)
                        rows = self._hyp_groups.setdefault(len(xc), [])
                        self.hyp_jobs[(dg, pr, hv)] = ('hyp', len(xc), len(rows))
                        rows.append((dg, pr, hv, T, P, xc))
                    else:
                        self.hyp_jobs[(dg, pr, hv)] = ('serial',)
                for vi, vtx in enumerate(region.vertices):
                    if same_system and _batchable(vtx):
                        xc = _xconds(vtx)
                        rows = self._iso_groups.setdefault((vtx.phase_name, len(xc)), [])
                        self.df_jobs[(dg, pr, vi)] = ('iso', vtx.phase_name, len(xc), len(rows))
                        rows.append((dg, pr, vi, T, P, xc))
                    elif same_system and vtx.has_missing_comp_cond and not vtx.is_disordered:
                        # driving force is a sampling ESTIMATE (reference:
                        # max over a fresh pdens=50 sample of mu.X - GM);
                        # evaluated vectorized on the shared grid sample.
                        self.df_jobs[(dg, pr, vi)] = ('sample', vtx.phase_name, T)
                    else:
                        self.df_jobs[(dg, pr, vi)] = ('serial',)

        def _mk_points(rows):
            n = len(rows)
            T = np.array([r[3] for r in rows])
            P = np.array([r[4] for r in rows])
            X = np.zeros((n, self.ncomp))
            mask = np.zeros((n, self.ncomp), dtype=bool)
            for i, r in enumerate(rows):
                s = 0.0
                for ci, xv in r[5]:
                    X[i, ci] = xv
                    mask[i, ci] = True
                    s += xv
                # dependent components split the remainder (binary: 1-x)
                rest = np.flatnonzero(~mask[i])
                X[i, rest] = (1.0 - s) / len(rest)
            return T, P, X, mask

        self._hyp_pts_raw = {nc: _mk_points(rows)
                             for nc, rows in self._hyp_groups.items()}
        self._iso_pts_raw = {key: _mk_points(rows)
                             for key, rows in self._iso_groups.items()}
        self._nc_set = set(self._hyp_groups) | {nc for _, nc in self._iso_groups}
        allT, allP = [], []
        for rows in self._hyp_groups.values():
            allT += [r[3] for r in rows]
            allP += [r[4] for r in rows]
        for rows in self._iso_groups.values():
            allT += [r[3] for r in rows]
            allP += [r[4] for r in rows]
        self._unique_T = np.unique(np.asarray(allT)) if allT else np.array([300.0])
        self._plan_vectorized()
        assert len(np.unique(allP)) <= 1, "mixed pressures not supported yet"
        self._P = float(allP[0]) if allP else 101325.0
        self._grid_phase_masks = None  # built after first grid

    def _plan_vectorized(self):
        """Index arrays for the vectorized ensemble assembly. Only valid when
        NO vertex needs the serial fallback (checked; else the per-walker
        loop assembly runs)."""
        self._vec_ok = all(j[0] != 'serial' for j in self.hyp_jobs.values()) \
            and all(j[0] != 'serial' for j in self.df_jobs.values()) \
            and len(self._nc_set) <= 1
        regions = []           # (dg, weight, hyp_start, hyp_stop, vertex specs)
        hyp_starts, hyp_stops = [], []
        vtx = []               # per vertex: (dg, region_idx, kind, ...)
        hyp_cursor = 0
        for dg, data in enumerate(self.zpf_data):
            for pr, region in enumerate(data['phase_regions']):
                r_id = len(hyp_starts)
                n_h = sum(1 for hv in range(len(region.hyperplane_vertices))
                          if (dg, pr, hv) in self.hyp_jobs
                          and self.hyp_jobs[(dg, pr, hv)][0] == 'hyp')
                hyp_starts.append(hyp_cursor)
                hyp_stops.append(hyp_cursor + n_h)
                hyp_cursor += n_h
                for vi, v in enumerate(region.vertices):
                    job = self.df_jobs[(dg, pr, vi)]
                    if job[0] == 'iso':
                        vtx.append((dg, r_id, 0, job[1], job[3],
                                    np.asarray(v.composition, dtype=np.float64), 0.0))
                    elif job[0] == 'sample':
                        vtx.append((dg, r_id, 1, job[1], -1, None, job[2]))
                    else:
                        vtx.append((dg, r_id, 2, None, -1, None, 0.0))
                regions.append((dg, data['weight']))
        self._v_hyp_starts = np.asarray(hyp_starts, dtype=np.intp)
        self._v_hyp_stops = np.asarray(hyp_stops, dtype=np.intp)
        self._v_region_dg = np.asarray([r[0] for r in regions], dtype=np.intp)
        self._v_region_wt = np.asarray([r[1] for r in regions], dtype=np.float64)
        self._v_vtx = vtx
        self._v_vtx_region = np.asarray([t[1] for t in vtx], dtype=np.intp)
        self._v_vtx_dg = np.asarray([t[0] for t in vtx], dtype=np.intp)
        self._v_vtx_wt = self._v_region_wt[self._v_vtx_region]

    def _assemble_all(self, hyp_res, iso_res, params_matrix, grid_GM):
        """Vectorized _assemble across the whole ensemble (no serial jobs)."""
        W = len(params_matrix)
        nT = len(self._unique_T)
        ncomp = self.ncomp
        n_hyp = hyp_res['MU'].shape[0] // W if hyp_res is not None else 0
        n_reg = len(self._v_hyp_starts)
        MP = int(self.solver.dynamic_sizes['MAX_PHASES'])

        # per-row MU with the underdetermined rule, vectorized
        if n_hyp:
            MU = hyp_res['MU'][:, :ncomp].reshape(W, n_hyp, ncomp).copy()
            NPh = hyp_res['NP'].reshape(W, n_hyp, MP)
            ids = hyp_res['phase_ids'].reshape(W, n_hyp, MP)
            Yh = hyp_res['Y'].reshape(W, n_hyp, MP, -1)
            nst = hyp_res['num_stable_phases'].reshape(W, n_hyp)
            stable = NPh > 1e-9
            scount = stable.sum(-1)
            single = (nst == 1) | (scount == 1)
            if 'converged' in hyp_res:
                conv = hyp_res['converged'].reshape(W, n_hyp)
                MU[~conv] = np.nan
            k = np.argmax(stable, axis=-1)          # first stable; 0 if none
            model_k = np.take_along_axis(ids, k[..., None], -1)[..., 0]
            max_model = max(self.dof_of_model) if self.dof_of_model else 0
            dof_lut = np.zeros(max_model + 1, dtype=np.intp)
            for mi, pd in self.dof_of_model.items():
                dof_lut[mi] = pd
            pdof = dof_lut[np.clip(model_k, 0, max_model)]
            Yk = np.take_along_axis(Yh, k[..., None, None], 2)[..., 0, :]
            in_dof = np.arange(Yh.shape[-1])[None, None, :] < pdof[..., None]
            ok = np.isclose(Yk, 1.0) | np.isnan(Yk) | ~in_dof
            undet = single & (ok.all(-1) | (pdof == 0))
            MU[undet] = np.nan

            # region targets: segment nanmean over contiguous hyp rows
            zed = np.zeros((W, 1, ncomp))
            csum = np.concatenate([zed, np.cumsum(np.nan_to_num(MU), axis=1)], 1)
            ccnt = np.concatenate([zed, np.cumsum(~np.isnan(MU), axis=1)], 1)
            sums = csum[:, self._v_hyp_stops] - csum[:, self._v_hyp_starts]
            cnts = ccnt[:, self._v_hyp_stops] - ccnt[:, self._v_hyp_starts]
            with np.errstate(invalid='ignore', divide='ignore'):
                target = np.where(cnts > 0, sums / cnts, np.nan)   # (W, n_reg, ncomp)
        else:
            target = np.full((W, n_reg, ncomp), np.nan)
        bad_region = np.isnan(target).any(-1)                       # (W, n_reg)

        # per-vertex driving forces
        n_v = len(self._v_vtx)
        dfs = np.zeros((W, n_v))
        t = self._grid_tmpl
        # iso vertices grouped by phase
        by_phase_iso = {}
        by_phase_sample = {}
        for gvi, spec in enumerate(self._v_vtx):
            if spec[2] == 0:
                by_phase_iso.setdefault(spec[3], []).append(gvi)
            elif spec[2] == 1:
                by_phase_sample.setdefault(spec[3], []).append(gvi)
        for ph, gvis in by_phase_iso.items():
            gvis = np.asarray(gvis, dtype=np.intp)
            rows = np.asarray([self._v_vtx[g][4] for g in gvis], dtype=np.intp)
            comp = np.stack([self._v_vtx[g][5] for g in gvis])       # (nv, ncomp)
            reg = self._v_vtx_region[gvis]
            n_ph = iso_res[ph]['GM'].shape[0] // W
            gm = iso_res[ph]['GM'].reshape(W, n_ph)[:, rows]         # (W, nv)
            if 'converged' in iso_res[ph]:
                conv = iso_res[ph]['converged'].reshape(W, n_ph)[:, rows]
                gm = np.where(conv, gm, np.nan)
            tv = target[:, reg, :]                                   # (W, nv, ncomp)
            dfs[:, gvis] = np.einsum('wvc,vc->wv', tv, comp) - gm
        for ph, gvis in by_phase_sample.items():
            gvis = np.asarray(gvis, dtype=np.intp)
            cols = t.phase_cols.get(ph)
            reg = self._v_vtx_region[gvis]
            if cols is None or cols.size == 0:
                dfs[:, gvis] = 0.0
                continue
            t_idx = np.searchsorted(
                self._unique_T, np.asarray([self._v_vtx[g][6] for g in gvis]))
            x_cols = t.X[0][cols, :ncomp]                            # (m, ncomp)
            combo = (np.arange(W)[:, None] * nT) + t_idx[None, :]    # (W, nv)
            gm = grid_GM[combo][:, :, cols]                          # (W, nv, m)
            proj = np.einsum('mc,wvc->wvm', x_cols, target[:, reg, :])
            with np.errstate(invalid='ignore'):
                dfs[:, gvis] = np.nanmax(proj - gm, axis=-1) \
                    if np.isnan(proj).any() else np.max(proj - gm, axis=-1)

        # NaN-target regions: zero driving force (reference semantics)
        dfs = np.where(bad_region[:, self._v_vtx_region], 0.0, dfs)

        # ragged per-data-group lists in original vertex order
        out = []
        n_dg = len(self.zpf_data)
        dg_slices = [np.flatnonzero(self._v_vtx_dg == dg) for dg in range(n_dg)]
        for w in range(W):
            d = [dfs[w, sl].tolist() for sl in dg_slices]
            v = [self._v_vtx_wt[sl].tolist() for sl in dg_slices]
            out.append((d, v))
        return out

    # ------------------------------------------------------------ grid + run

    def _mu_with_underdetermined_rule(self, res, row):
        """Per-vertex MU; NaN row if single stable phase with no internal dof
        (reference rule in estimate_hyperplane) or the solve failed (the
        reference Workspace yields NaN MU for failed equilibria)."""
        if 'converged' in res and not bool(res['converged'][row]):
            return np.full(self.ncomp, np.nan)
        mu = res['MU'][row, :self.ncomp].copy()
        stable = np.flatnonzero(res['NP'][row] > 1e-9)
        if res['num_stable_phases'][row] == 1 or stable.size == 1:
            k = stable[0] if stable.size else 0
            model_idx = int(res['phase_ids'][row, k])
            pdof = self.dof_of_model.get(model_idx, 0)
            y = res['Y'][row, k, :pdof]
            if pdof == 0 or np.all(np.isclose(y, 1.0) | np.isnan(y)):
                return np.full_like(mu, np.nan)
        return mu

    # --------------------------------------------------------- serial pieces

    def _serial_hyperplane_mu(self, region, vertex, params_dict):
        """Reference per-vertex MU (Workspace), for non-batchable vertices."""
        from pycalphad import Workspace, variables as v
        cond_dict = {**vertex.comp_conds, **region.potential_conds}
        wks = Workspace(database=self.dbf, components=region.species,
                        phases=list(region.phases), models=dict(region.models),
                        phase_record_factory=vertex.phase_record_factory,
                        conditions=cond_dict, parameters=params_dict)
        # MU in the REGION's component space: subsystem regions are entirely
        # serial, so their hyperplane target and vertex compositions (and
        # driving_force_to_hyperplane) all live in region space; same-system
        # regions give exactly self.nonvacant.
        region_els = sorted({el.upper() for sp in region.species
                             for el in sp.constituents} - {'VA'})
        mu = np.array([float(wks.get(v.MU(el))) for el in region_els])
        num_phases = int(np.sum(wks.eq.Phase.squeeze() != ''))
        Y_values = wks.eq.Y.squeeze()
        no_internal_dof = np.all(np.isclose(Y_values, 1.0) | np.isnan(Y_values))
        if num_phases == 1 and no_internal_dof:
            return np.full_like(mu, np.nan)
        return mu

    def _serial_driving_force(self, data, region, vertex, target, parameters):
        from espei.error_functions.zpf_error import driving_force_to_hyperplane
        return driving_force_to_hyperplane(
            target, region, data['dbf'], data['parameter_dict'], vertex,
            parameters)

    # ------------------------------------------------------------------ main

    def _assemble(self, hyp_res, iso_res, parameters, params_dict,
                  row_off_hyp=None, row_off_iso=None, grid_GM=None, combo_off=0):
        """Driving-force/weight assembly (reference semantics). hyp_res is a
        dict keyed by prescribed-X count; iso_res by (phase, count). Row
        offsets (same keys) select a walker's slice out of walker-major
        batched results."""
        row_off_hyp = row_off_hyp or {}
        row_off_iso = row_off_iso or {}
        driving_forces, weights = [], []
        for dg, data in enumerate(self.zpf_data):
            data_dfs, data_wts = [], []
            weight = data['weight']
            for pr, region in enumerate(data['phase_regions']):
                rows = []
                for hv, vtx in enumerate(region.hyperplane_vertices):
                    job = self.hyp_jobs.get((dg, pr, hv))
                    if job is None:
                        continue
                    if job[0] == 'hyp':
                        rows.append(self._mu_with_underdetermined_rule(
                            hyp_res[job[1]], row_off_hyp.get(job[1], 0) + job[2]))
                    else:
                        rows.append(self._serial_hyperplane_mu(region, vtx, params_dict))
                if rows:
                    with np.errstate(invalid='ignore'):
                        target = np.nanmean(np.asarray(rows), axis=0)
                else:
                    target = np.full(self.ncomp, np.nan)

                if np.any(np.isnan(target)):
                    data_dfs.extend([0] * len(region.vertices))
                    data_wts.extend([weight] * len(region.vertices))
                    continue

                for vi, vtx in enumerate(region.vertices):
                    job = self.df_jobs[(dg, pr, vi)]
                    if job[0] == 'iso':
                        key = (job[1], job[2])
                        r = row_off_iso.get(key, 0) + job[3]
                        gm = float(iso_res[key]['GM'][r])
                        if 'converged' in iso_res[key] and not bool(iso_res[key]['converged'][r]):
                            gm = np.nan  # reference: failed solve -> NaN df
                        df = float(np.dot(target, vtx.composition) - gm)
                    elif (job[0] == 'sample' and grid_GM is not None
                          and self.sample_df == 'grid'):
                        df = self._sample_df(grid_GM, combo_off, job[1], job[2], target)
                    else:
                        df = self._serial_driving_force(data, region, vtx,
                                                        target, parameters)
                    data_dfs.append(df)
                    data_wts.append(weight)
            driving_forces.append(data_dfs)
            weights.append(data_wts)
        return driving_forces, weights

    # ----------------------------------------------------- walker batching

    def driving_forces(self, parameters):
        """Batched equivalent of ``calculate_zpf_driving_forces``."""
        parameters = np.asarray(parameters, dtype=np.float64)
        params_dict = dict(zip(self.param_names, parameters))
        try:
            from espei.shadow_functions import update_phase_record_parameters
            update_phase_record_parameters(self.prf, parameters)
        except Exception:
            pass

        grid = self._make_grid(params_dict)

        hyp_res = {}
        for nc, (T, P, X, mask) in self._hyp_pts_raw.items():
            prow = np.tile(parameters, (len(T), 1))
            pts = PointList(T=T, P=P, N=1.0, X=X, x_cond_mask=mask, params=prow)
            hull = point_hull(pts, grid, self.nonvacant, grid_T=self._unique_T)
            hyp_res[nc] = self.solver.solve(pts, hull, grid, self.spec_row0[nc],
                                            self.state_variables, self.nonvacant,
                                            grid_T=self._unique_T)

        iso_res = {}
        for (ph, nc), (T, P, X, mask) in self._iso_pts_raw.items():
            prow = np.tile(parameters, (len(T), 1))
            pts = PointList(T=T, P=P, N=1.0, X=X, x_cond_mask=mask,
                            phase_restrict=np.array([ph] * len(T), dtype=object),
                            params=prow)
            hull = point_hull(pts, grid, self.nonvacant, grid_T=self._unique_T)
            gfilt = self._filtered_grid(grid, ph)
            iso_res[(ph, nc)] = self.solver.solve(pts, hull, grid, self.spec_row0[nc],
                                                  self.state_variables, self.nonvacant,
                                                  restrict_grid_views=gfilt,
                                                  grid_T=self._unique_T)

        self._ensure_grid_template()
        return self._assemble(hyp_res, iso_res, parameters, params_dict,
                              grid_GM=np.asarray(grid.GM).reshape(-1, np.asarray(grid.GM).shape[-1]))

    def driving_forces_ensemble(self, params_matrix):
        """Batched driving forces for an ENSEMBLE of parameter vectors.

        One all-phase launch + one launch per restricted phase covers every
        (walker, vertex) pair. Returns a list of (driving_forces, weights)
        pairs, one per walker, each identical in structure to
        ``driving_forces(params_matrix[w])``.
        """
        params_matrix = np.atleast_2d(np.asarray(params_matrix, dtype=np.float64))
        if len(self._nc_set) > 1:
            # mixed prescribed-X counts (binary + ternary datasets in one
            # fit): the walker-major fast path assumes one uniform batch
            # shape, so evaluate per walker (still batched per launch).
            return [self.driving_forces(p) for p in params_matrix]
        if len(params_matrix) > self.walker_chunk:
            out = []
            for cs in range(0, len(params_matrix), self.walker_chunk):
                out.extend(self.driving_forces_ensemble(
                    params_matrix[cs:cs + self.walker_chunk]))
            return out
        W = len(params_matrix)
        nc0 = next(iter(self._nc_set)) if self._nc_set else 1
        if self.backend == 'cuda':
            self._ensure_grid_template()
            # device path: walker energies computed on device; ONE D2H of the
            # GM buffer serves the hull/sample-df host code; ext blocks carry
            # device pointers with zero per-step block re-upload.
            from types import SimpleNamespace
            d_gm, gm_host = self._walker_gm_device(params_matrix)
            t = self._grid_tmpl
            grid = SimpleNamespace(
                GM=gm_host,
                X=np.broadcast_to(t.X[0], (W * t.nT,) + t.X.shape[1:]),
                Y=np.broadcast_to(t.Y[0], (W * t.nT,) + t.Y.shape[1:]),
                Phase=np.broadcast_to(t.Phase[0], (W * t.nT, t.M)), attrs={})
            self._d_gm_current = d_gm
        else:
            grid = self._stacked_grids_fast(params_matrix)
            self._d_gm_current = None
            self._ensure_grid_template()

        def _blocks_for(key, gfilt_gm_host):
            buf = self._group_buffers(key)
            if self.backend == 'cuda':
                cp = self.solver._cp
                if key == 'all':
                    d_g = self._d_gm_current
                else:
                    d_g = self._dev_gmf_cache[key]  # built just above in the iso loop
                return self._ext_blocks(key, W, int(buf['dY'].data.ptr),
                                        int(buf['dX'].data.ptr),
                                        int(buf['dPID'].data.ptr),
                                        int(d_g.data.ptr), buf['M'],
                                        self._legacy_tmpl_block(key))
            # cpp: host pointers; GM host buffer must stay referenced
            self._host_gm_keepalive = getattr(self, '_host_gm_keepalive', {})
            self._host_gm_keepalive[key] = gfilt_gm_host
            return self._ext_blocks(key, W, buf['Y'].ctypes.data,
                                    buf['X'].ctypes.data, buf['PID'].ctypes.data,
                                    gfilt_gm_host.ctypes.data, buf['M'],
                                    self._legacy_tmpl_block(key))

        cuda = self.backend == 'cuda'
        hyp_res, n_hyp = None, 0
        if self._hyp_pts_raw.get(nc0) is not None:
            pts, combo, n_hyp = self._walker_major(self._hyp_pts_raw[nc0], params_matrix, key='hyp')
            t = self._grid_tmpl
            buf = self._group_buffers('all')
            hull_X = buf['dX'] if cuda else t.X[0]
            hull_GM = self._d_gm_current if cuda else grid.GM
            hull = device_point_hull(pts, self.solver, hull_X, hull_GM, combo,
                                     t.Phase[0], t.Y[0], self.nonvacant)
            gm_all = grid.GM  # host copy (contiguous) for cpp block pointers
            blocks = _blocks_for('all', gm_all)
            hyp_res = self.solver.solve(pts, hull, grid, self.spec_row0[nc0],
                                        self.state_variables, self.nonvacant,
                                        combo_idx=combo, grid_blocks=blocks)

        iso_res, n_iso = {}, {}
        for (ph, _nc), raw in self._iso_pts_raw.items():
            pts, combo, n_ph = self._walker_major(raw, params_matrix, key=ph)
            pts.phase_restrict[:] = ph
            t = self._grid_tmpl
            sel = self._grid_phase_masks.get(ph) if self._grid_phase_masks else None
            if sel is None:
                self._filtered_grid(grid, ph)  # builds the mask cache
                sel = self._grid_phase_masks[ph]
            buf = self._group_buffers(ph)
            if cuda:
                cp = self.solver._cp
                dcache = getattr(self, '_dev_gmf_cache', None)
                if dcache is None:
                    self._dev_gmf_cache = dcache = {}
                dsel = dcache.get((ph, 'sel'))
                if dsel is None:
                    dcache[(ph, 'sel')] = dsel = cp.asarray(sel)
                # persistent per (phase, W) buffer: the ext blocks bake in its
                # pointer, so it must be updated IN PLACE each step
                W_here = len(params_matrix)
                d_gm_f = dcache.get((ph, W_here))
                if d_gm_f is None or d_gm_f.shape[0] != self._d_gm_current.shape[0]:
                    d_gm_f = cp.empty((self._d_gm_current.shape[0], sel.size))
                    dcache[(ph, W_here)] = d_gm_f
                cp.take(self._d_gm_current, dsel, axis=1, out=d_gm_f)
                dcache[ph] = d_gm_f
                hull = device_point_hull(pts, self.solver, buf['dX'], d_gm_f,
                                         combo, t.Phase[0][sel],
                                         np.ascontiguousarray(t.Y[0][sel]),
                                         self.nonvacant)
                gm_f = None
                gfilt = None
            else:
                gfilt = self._filtered_grid(grid, ph)
                gm_f = np.ascontiguousarray(np.asarray(gfilt.GM))
                hull = device_point_hull(pts, self.solver, buf['X'], gm_f,
                                         combo, t.Phase[0][sel],
                                         np.ascontiguousarray(t.Y[0][sel]),
                                         self.nonvacant)
            blocks = _blocks_for(ph, gm_f)
            iso_res[ph] = self.solver.solve(pts, hull, grid, self.spec_row0[nc0],
                                            self.state_variables, self.nonvacant,
                                            restrict_grid_views=gfilt,
                                            combo_idx=combo, grid_blocks=blocks)
            n_iso[ph] = n_ph

        if self._vec_ok:
            return self._assemble_all(hyp_res, iso_res, params_matrix, grid.GM)
        out = []
        for w, pvec in enumerate(params_matrix):
            params_dict = dict(zip(self.param_names, pvec))
            try:
                from espei.shadow_functions import update_phase_record_parameters
                update_phase_record_parameters(self.prf, pvec)
            except Exception:
                pass
            out.append(self._assemble(
                {nc0: hyp_res} if hyp_res is not None else {}, 
                {(ph, nc0): r for ph, r in iso_res.items()}, pvec, params_dict,
                row_off_hyp={nc0: w * n_hyp},
                row_off_iso={(ph, nc0): w * n for ph, n in n_iso.items()},
                grid_GM=grid.GM, combo_off=w * len(self._unique_T)))
        return out

    def likelihood(self, parameters, data_weight=1.0):
        """Batched equivalent of ``calculate_zpf_error``."""
        from scipy.stats import norm
        dfs, wts = self.driving_forces(parameters)
        dfs = np.concatenate([np.asarray(d, dtype=np.float64) for d in dfs])
        wts = np.concatenate([np.asarray(w, dtype=np.float64) for w in wts])
        if np.any(np.isinf(dfs) | np.isnan(dfs)):
            return -np.inf
        return float(np.sum(norm.logpdf(dfs, loc=0, scale=1000 / data_weight / wts)))

    def log_prob_ensemble(self, params_matrix, data_weight=1.0):
        """(n_walkers,) ZPF log-likelihood vector for emcee vectorize=True."""
        from scipy.stats import norm
        results = self.driving_forces_ensemble(params_matrix)
        lps = np.empty(len(results))
        for w, (dfs, wts) in enumerate(results):
            d = np.concatenate([np.asarray(x, dtype=np.float64) for x in dfs])
            v = np.concatenate([np.asarray(x, dtype=np.float64) for x in wts])
            if np.any(np.isinf(d) | np.isnan(d)):
                lps[w] = -np.inf
            else:
                lps[w] = float(np.sum(norm.logpdf(d, loc=0, scale=1000 / data_weight / v)))
        return lps


class BatchedZPFResidual(ZPFResidual):
    """Registry-pluggable ZPFResidual running on BatchedZPFCalculator."""

    def __init__(self, database, datasets, phase_models, symbols_to_fit=None,
                 weight=None):
        if symbols_to_fit is None:
            symbols_to_fit = database_symbols_to_fit(database)
        super().__init__(database, datasets, phase_models,
                         symbols_to_fit=symbols_to_fit, weight=weight)
        self._symbols_to_fit = [str(s) for s in symbols_to_fit]
        self._batched = None

    def __getstate__(self):
        # Dask/multiprocessing pickle residual objects to workers; the built
        # calculator holds ctypes/CUDA handles that cannot cross process
        # boundaries. Drop it — each worker rebuilds lazily from the
        # disk-cached compiled kernels (cheap after the first build).
        state = self.__dict__.copy()
        state['_batched'] = None
        return state

    @property
    def batched(self):
        if self._batched is None:
            import pycalphad
            backend = pycalphad.get_backend()
            name = backend[0] if isinstance(backend, tuple) else str(backend)
            self._batched = BatchedZPFCalculator(
                self.zpf_data, self._symbols_to_fit,
                backend='cuda' if name in ('gpu', 'cuda') else 'cpp')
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
        """(n_walkers,) likelihood vector for a whole emcee proposal batch."""
        return self.batched.log_prob_ensemble(params_matrix,
                                              data_weight=self.weight)


def _swap_residual(stock_cls, batched_cls, backend):
    reg = residual_function_registry._registered_residual_functions
    for i, cls in enumerate(reg):
        if cls is stock_cls:
            reg[i] = batched_cls
            _log.info("%s replaced by %s (%s backend)",
                      stock_cls.__name__, batched_cls.__name__, backend)
            return
    residual_function_registry.register(batched_cls)


def enable_accelerated_backend(backend: str = 'c++',
                               replace_zpf_residual: bool = True,
                               replace_thermochemical_residual: bool = True,
                               replace_activity_residual: bool = True,
                               replace_eq_thermochemical_residual: bool = True) -> None:
    """Activate a pycalphad accelerated backend for this ESPEI process."""
    if not _ACCELERATED_PYCALPHAD:
        raise ImportError(
            "enable_accelerated_backend requires a pycalphad build with the "
            "accelerated backends (pip install pycalphad[cpp] or pycalphad[gpu])")
    import os
    import pycalphad
    pycalphad.set_backend(backend)
    # also export for child processes (dask workers inherit the environment,
    # and pycalphad.get_backend falls back to PYCALPHAD_BACKEND)
    os.environ['PYCALPHAD_BACKEND'] = backend
    if replace_zpf_residual:
        _swap_residual(ZPFResidual, BatchedZPFResidual, backend)
    if replace_thermochemical_residual:
        from espei.error_functions.non_equilibrium_thermochemical_error import (
            FixedConfigurationPropertyResidual)
        from espei.error_functions.batched_thermochemical_error import (
            BatchedFixedConfigurationPropertyResidual)
        _swap_residual(FixedConfigurationPropertyResidual,
                       BatchedFixedConfigurationPropertyResidual, backend)
    if replace_activity_residual:
        from espei.error_functions.activity_error import ActivityResidual
        from espei.error_functions.batched_activity_error import BatchedActivityResidual
        _swap_residual(ActivityResidual, BatchedActivityResidual, backend)
    if replace_eq_thermochemical_residual:
        from espei.error_functions.equilibrium_thermochemical_error import (
            EquilibriumPropertyResidual)
        from espei.error_functions.batched_eq_thermochemical_error import (
            BatchedEquilibriumPropertyResidual)
        _swap_residual(EquilibriumPropertyResidual,
                       BatchedEquilibriumPropertyResidual, backend)

"""
Hyperparameter sweeps: fit every subject at every cell of a grid and report.

A grid key is either a fitting setting (a field of FitSettings, e.g. eps_fc)
or a model parameter. For model parameters pass a model *factory*, called
with the model parameters of each cell:

    run_sweep(targets, lambda a: LinearHopf(freqs, a=a),
              grid={"a": [-0.02, -0.05], "eps_fc": [1e-4, 1e-3]})

The factory may return a model or a function Targets -> model (per-subject
models). The cells x subjects fits run in one parallel pool.

On a cluster, one array task per cell:

    cells = make_grid(...)
    fits = run_cell(targets, model, cells[TASK_ID], ...)
    save_fits(fits, f"fits/cell-{TASK_ID}")
    # later: SweepResult(cells, [load_fits(f"fits/cell-{i}") ...])
"""

import itertools
import warnings
from dataclasses import fields

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from .fit import FitSettings, _per_subject, _settings, fit_subject

SETTING_KEYS = tuple(f.name for f in fields(FitSettings))
# Columns of the table besides the cell parameters and fit metrics
FIT_COLUMNS = ("n_iter", "stop", "n_success")


def make_grid(**axes):
    """All combinations of the axes, as a list of dicts (cells), e.g.
    make_grid(eps_fc=[1e-4, 1e-3], eps_fs=[1e-4, 1e-3])."""
    keys = list(axes)
    return [
        dict(zip(keys, values))
        for values in itertools.product(*(axes[k] for k in keys))
    ]


def split_cell(cell):
    """(fitting settings, model parameters) of a cell."""
    return (
        {k: v for k, v in cell.items() if k in SETTING_KEYS},
        {k: v for k, v in cell.items() if k not in SETTING_KEYS},
    )


def cell_model(model, model_params):
    """The model of a cell: the model itself, or factory(**model_params)."""
    if not model_params:
        return model
    if hasattr(model, "observables"):
        raise TypeError(
            f"the grid has model parameters "
            f"{sorted(model_params)}: pass a model factory "
            f"(e.g. lambda a: LinearHopf(freqs, a=a)), not a "
            f"model"
        )
    return model(**model_params)


def run_cell(targets, model, cell, sc=None, settings=None, n_jobs=1):
    """Fits of every subject at one cell (a list aligned with targets)."""
    from .fit import fit_subjects

    setting_changes, model_params = split_cell(cell)
    return fit_subjects(
        targets,
        cell_model(model, model_params),
        sc,
        _settings(settings, setting_changes),
        n_jobs,
    )


class SweepResult:
    """Fits of a sweep: ``cells`` (list of dicts) and ``fits`` (per cell, a
    list of FitResult or None). Rows are labelled with each fit's own
    subject name; ``subjects`` (aligned with the lists) is only needed for
    unnamed fits. The lists may differ in length, e.g. reloaded with
    load_fits, which has no file for a failed fit.

    table      one row per cell x subject: the cell's parameters, fit
               metrics (r_* / mse_* of FC, FS, FS_S, FS_A), n_iter, stop
    summary()  one row per cell, aggregated over the fitted subjects
    best()     the best cell for a metric
    pivot()    a metric over two grid axes (for plotting.plot_sweep)"""

    def __init__(self, cells, fits, subjects=None):
        self.cells = list(cells)
        self.fits = [list(f) for f in fits]
        if len(self.fits) != len(self.cells):
            raise ValueError(f"{len(self.fits)} fit lists for {len(self.cells)} cells")
        self._given = None if subjects is None else list(subjects)
        self.table = self._table()
        self.subjects = (
            list(dict.fromkeys(self.table["subject"])) if len(self.table) else []
        )

    def __repr__(self):
        return (
            f"SweepResult({len(self.cells)} cells x "
            f"{len(self.subjects)} subjects, axes {self.axes})"
        )

    @property
    def axes(self):
        """The swept parameters."""
        return list(dict.fromkeys(k for c in self.cells for k in c))

    def _table(self):
        rows = []
        for i, (cell, fits) in enumerate(zip(self.cells, self.fits)):
            for s, fit in enumerate(fits):
                if fit is not None and fit.subject:
                    subject = fit.subject
                elif self._given is not None and s < len(self._given):
                    subject = self._given[s]
                else:
                    subject = s
                row = {"cell": i, **cell, "subject": subject, "fitted": fit is not None}
                if fit is not None:
                    row.update(fit.metrics)
                    row.update({k: getattr(fit, k) for k in FIT_COLUMNS})
                rows.append(row)
        return pd.DataFrame(rows)

    def summary(self, agg="mean"):
        """One row per cell: n_fitted and the metrics aggregated (mean,
        median, ...) over the fitted subjects."""
        metrics = [c for c in self.table if c.startswith(("r_", "mse_"))]
        metrics += ["n_iter"] if "n_iter" in self.table else []
        fitted = self.table[self.table["fitted"]]
        out = fitted.groupby("cell")[metrics].agg(agg)
        out.insert(0, "n_fitted", fitted.groupby("cell").size())
        cells = pd.DataFrame(self.cells).rename_axis("cell")
        return cells.join(out, how="left").fillna({"n_fitted": 0})

    def best(self, metric="r_fs_a", minimize=None, agg="mean", min_fitted=None):
        """The cell (dict) with the best aggregated ``metric``. minimize:
        default True for mse_*. min_fitted: only cells with at least this
        many fitted subjects (default: the most fitted of any cell)."""
        table = self.summary(agg)
        if minimize is None:
            minimize = metric.startswith("mse")
        if min_fitted is None:
            min_fitted = table["n_fitted"].max()
        table = table[(table["n_fitted"] >= min_fitted) & table[metric].notna()]
        if table.empty:
            raise ValueError(
                f"no cell with {min_fitted} fitted subjects and a value of {metric}"
            )
        i = table[metric].idxmin() if minimize else table[metric].idxmax()
        return dict(self.cells[i])

    def pivot(self, metric, x="eps_fs", y="eps_fc", agg="mean", **fixed):
        """``metric`` aggregated over subjects on the y x x grid (rows y,
        columns x). Other swept axes must be fixed: pivot(..., a=-0.02)."""
        table = self.summary(agg)
        for k, v in fixed.items():
            table = table[np.isclose(table[k], v)]
        others = [
            k for k in self.axes if k not in (x, y, *fixed) and table[k].nunique() > 1
        ]
        if others:
            raise ValueError(
                f"fix the other swept axes {others}, e.g. pivot(..., {others[0]}=...)"
            )
        return table.pivot_table(index=y, columns=x, values=metric)

    def save(self, path):
        """Write the table (one row per cell x subject) as CSV."""
        self.table.to_csv(path, index=False)
        return path


def run_sweep(targets, model, grid, sc=None, settings=None, n_jobs=1, verbose=0):
    """Fit every subject at every cell of ``grid``.

    grid: dict axis -> values (all combinations) or a list of cells (dicts,
    e.g. from make_grid); model: a model (grid of fitting settings only) or
    a factory called with each cell's model parameters. Returns a
    SweepResult."""
    targets = list(targets)
    cells = make_grid(**grid) if isinstance(grid, dict) else list(grid)
    base = _settings(settings, {})
    scs = _per_subject(sc, len(targets), "SC matrices")
    jobs, index = [], []
    for i, cell in enumerate(cells):
        setting_changes, model_params = split_cell(cell)
        cell_settings = base.replace(**setting_changes)
        models = _per_subject(cell_model(model, model_params), len(targets), "models")
        for s, (t, mm, c) in enumerate(zip(targets, models, scs)):
            jobs.append(delayed(fit_subject)(t, mm, c, cell_settings))
            index.append((i, s))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if n_jobs == 1:
            results = [fn(*a, **kw) for fn, a, kw in jobs]
        else:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                results = Parallel(n_jobs=n_jobs, verbose=verbose)(jobs)
    fits = [[None] * len(targets) for _ in cells]
    for (i, s), fit in zip(index, results):
        fits[i][s] = fit
    n_failed = sum(f is None for fl in fits for f in fl)
    if n_failed:
        warnings.warn(
            f"{n_failed} of {len(results)} fits failed", RuntimeWarning, stacklevel=2
        )
    subjects = [t.subject if t.subject else s for s, t in enumerate(targets)]
    return SweepResult(cells, fits, subjects)

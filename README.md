# gec-tools

Generative effective connectivity (GEC) from functional signals: empirical
targets, fitting (individual and group, any model), hyperparameter sweeps,
reliability checks and figures.

```python
import gectools as gt
```

The GEC is fitted so that a model reproduces two targets: the functional
connectivity **FC** and the lagged covariance **FS** at lag tau. FS splits into a
symmetric part `FS_S = (FS + FS')/2` and an antisymmetric part
`FS_A = (FS - FS')/2`; only FS_A carries the direction of time, so every fit
and check reports FC, FS, FS_S and FS_A separately.

## Install

Releases are git tags `vX.Y.Z` (see the
[tags](https://github.com/davidaquilue/gec-tools/tags)). For analyses, pin a
release so that results are reproducible:

```bash
pip install "gec-tools @ git+https://github.com/davidaquilue/gec-tools.git@v0.1.0"
```

The same line goes in a `requirements.txt` or under `pip:` in a conda
`environment.yml`; to upgrade, change the tag. Without a tag, pip installs the
current `main` (the latest development state, not the latest release):

```bash
pip install "gec-tools @ git+https://github.com/davidaquilue/gec-tools.git"
```

To develop:

```bash
git clone https://github.com/davidaquilue/gec-tools.git
pip install -e "gec-tools[dev]"
```

`gectools.__version__` is the installed release (e.g. `0.1.0`), or, between
releases, the next version and the commit (e.g. `0.1.1.dev3+g5b028d9`).

Python >= 3.10; numpy, scipy, pandas, joblib, matplotlib.

Releasing (maintainers): commit to `main`, then
`git tag -a vX.Y.Z -m "summary" && git push origin vX.Y.Z`. Before 1.0.0,
minor versions (0.X.0) may change the API.

## Conventions

* Signals are **(n_regions, n_times)**, or (n_epochs, n_regions, n_times) for
  epoched M/EEG. A warning is raised when an array looks transposed.
* `tr` is the sampling interval in seconds (the TR for fMRI, 1 / sfreq for
  M/EEG). tau is in samples; `Targets.tau_s` is the lag in seconds.
* FS is in the model orientation (row = later region), the same as the
  simulated `expm(tau A) S`.

## Quick start

```python
import gectools as gt
from gectools import checks

# 1. Targets. ts: list of (n_regions, n_times) arrays, one per subject
targets = gt.compute_cohort_targets(
    ts, tr=0.72, tau="auto", band=(0.008, 0.08), order=2
)

# 2. Are they reliable? (FS_A is the one to worry about)
checks.target_reliability(targets)  # DataFrame: target x metric

# 3. Individual and group GECs
freqs = gt.peak_frequencies(ts, tr=0.72, fmin=0.008, fmax=0.08)
model = gt.LinearHopf(freqs, a=-0.02)
fits = gt.fit_subjects(
    targets, model, sc=SC, settings=gt.FitSettings.fs_a_focused(), n_jobs=8
)
group = gt.fit_group(targets, model, sc=SC)
checks.fit_quality(targets, fits)  # corr / mse of FC, FS, FS_S, FS_A

# 4. Learning rates (and model parameters) sweep
sweep = gt.run_sweep(
    targets,
    model,
    grid={"eps_fc": [1e-4, 1e-3], "eps_fs": [1e-4, 1e-3, 1e-2]},
    sc=SC,
    n_jobs=8,
)
sweep.best("r_fs_a")

# 5. Figures
gt.plotting.plot_fit(targets[0], fits[0])
gt.plotting.plot_sweep(sweep, "r_fs_a")
```

`examples/quickstart.py` runs the whole workflow on a simulated cohort whose
true GEC is known.

## Modules

| Module | Main functions |
|---|---|
| `preprocessing` | `preprocess` (band-pass, detrend, orthogonalise, z-score, envelope), `bandpass`, `symmetric_orthogonalize` |
| `targets` | `compute_targets`, `compute_cohort_targets` (shared tau), `average_targets`, `Targets`, `fc`, `fs`, `acf`, `estimate_tau`, `estimate_theta`, `peak_frequencies`, `split_halves` |
| `models` | `Langevin`, `NetworkMOU`, `LinearHopf`, `CallableModel`, `SimulatorModel`, `get_model`, `simulate_linear` |
| `fit` | `FitSettings` (`.original()`, `.fs_a_focused()`), `fit_gec`, `fit_subject`, `fit_subjects`, `fit_group`, `FitResult` |
| `sweep` | `run_sweep`, `make_grid`, `run_cell`, `SweepResult` (`.table`, `.summary()`, `.best()`, `.pivot()`) |
| `checks` | `target_reliability`, `tau_scan`, `split_half_reliability`, `between_subject`, `loo_group_corr`, `signflip_z`, `snr_split_half`, `snr_epochs`, `epoch_signflip`, `fit_metrics`, `fit_quality`, `convergence_diagnostics`, `gec_reliability`, `split_half_gec` |
| `plotting` | `plot_matrix`, `plot_targets`, `plot_fit`, `plot_history`, `plot_sweep`, `plot_split_half`, `plot_target_reliability`, `plot_tau_scan`, `plot_acf`, `plot_spectra`, `save` |
| `matrices` | `sym`, `asym`, `decompose`, `triu`, `offdiag`, `edge_vectors`, `corr` |

## Your own model

The fitter only needs `observables(C, tau_s) -> (FC, FS)`. Three ways to plug a
model in:

```python
# an analytic function
model = gt.CallableModel(my_fc_fs, normalize=lambda C: 0.2 * C / C.max())

# a simulator (e.g. a nonlinear Hopf model): FC / FS are computed from the
# simulated signals with the same estimators and preprocessing as the data
model = gt.SimulatorModel(
    lambda C, rng: simulate_hopf(C, rng),
    tr=0.72,
    n_runs=4,
    preprocess={"band": (0.008, 0.08)},
)

# or subclass gt.models.Model / gt.models.LinearSystem
```

Per-subject models (e.g. each subject's own node frequencies) are passed as a
function `targets -> model`.

## The fitting procedure

The lab's heuristic gradient descent
(`C += eps_fc (FC_emp - FC_sim) + eps_fs (FS_emp - FS_sim)` on the SC support,
then the model's normalisation), with a choice of stopping rule
(`convergence`) and step weighting (`step_norm`); see the docstring of
`gectools/fit.py`. `FitSettings.original()` is the lab's procedure;
`FitSettings.fs_a_focused()` weighs the FS_S and FS_A errors to the size of FC and
stops on FC + FS_A, which fits FS_A better.

The models' defaults reproduce the lab's fits: `Langevin` and `LinearHopf`
normalise FS by its own diagonal (`fs_norm="lagged"`, as the MATLAB code);
pass `fs_norm="zerolag"` to normalise it as the empirical FS.

## On a cluster

`run_sweep` and `fit_subjects` parallelise over processes on one node. For a
SLURM array, one task per cell:

```python
cells = gt.make_grid(eps_fc=[...], eps_fs=[...])
i = int(os.environ["SLURM_ARRAY_TASK_ID"])
gt.save_fits(
    gt.run_cell(targets, model, cells[i], sc=SC, n_jobs=n_cpus), f"fits/cell-{i}"
)
# afterwards
sweep = gt.SweepResult(
    cells, [gt.load_fits(f"fits/cell-{i}") for i in range(len(cells))]
)
```

## Tests

```bash
pytest
```

## Contributing

Issues and pull requests are welcome: bug reports, new models, checks or
figures. For larger changes, open an issue first to agree on the design. The
same guidelines apply to human and AI-agent contributors; agents should read
this section and the docstrings of the modules they change before editing.

* **Checks.** CI runs `ruff check .`, `ruff format --check .` and `pytest` on
  Python 3.10 and 3.12; run all three before opening a PR
  (`pip install -e ".[dev]"`).
* **Style.** Match the surrounding code: short functions, plain numpy, short
  docstrings that say what is returned and in what shape, comments only where
  the code is not self-explanatory. Follow the [conventions](#conventions)
  (signals `(n_regions, n_times)`, `tr` in seconds, tau in samples, FS in the
  model orientation) and keep reporting FC, FS, FS_S and FS_A separately.
* **API.** New public functions are exported in `gectools/__init__.py` and
  listed in the [modules](#modules) table. Plotting functions take an
  optional `ax` / `axes`, use the `@styled` decorator and return the figure.
* **Tests.** Every new feature or fixed bug comes with a test in `tests/`.
  Use the synthetic fixtures in `tests/conftest.py` (a cohort simulated from a
  known network): no data files, no network access, and fast (the whole
  suite runs in seconds). Test results against the known ground truth where
  possible, and test that invalid input raises a clear error.
* **Scope.** One change per PR, with a description of what changed and why.
  Results that change numerically (e.g. a fitting default) must say so.

## License

Copyright (c) 2026 David Aquilué-Llorens. All rights reserved. See `LICENSE`.

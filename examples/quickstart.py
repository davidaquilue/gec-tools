"""
gectools quick start, on synthetic data (no files needed).

A cohort is simulated from a known sparse, asymmetric network; then the
usual GEC workflow: targets -> checks -> fits -> sweep -> figures.

    python examples/quickstart.py        (figures in examples/output/)
"""

from pathlib import Path

import numpy as np

import gectools as gt
from gectools import checks
from gectools.matrices import corr
from gectools.models import simulate_linear

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)
TR = 0.72  # s, as HCP
rng = np.random.default_rng(0)

# --- A ground-truth network and 10 subjects' "BOLD" (regions x time) -------
n = 20
W = np.abs(rng.standard_normal((n, n))) * (rng.random((n, n)) < 0.3)
np.fill_diagonal(W, 0)
true_model = gt.NetworkMOU(theta=0.5, gamma=0.85)
C_true = true_model.normalize(W)
SC = ((W + W.T) > 0).astype(float)  # what dMRI would give
signals = [
    simulate_linear(true_model.jacobian(C_true), 0.05, TR, 1200, rng=s)
    for s in range(10)
]

# --- 1. Targets: one shared tau (1/e of the mean autocorrelation) ----------
tau = gt.estimate_tau(signals)
targets = gt.compute_cohort_targets(
    signals, tr=TR, tau=tau, subjects=[f"sub-{i:02d}" for i in range(10)]
)
print(targets[0])
gt.plotting.save(
    gt.plotting.plot_acf(gt.acf(signals[0]), TR, tau, max_lag=30), OUT / "acf.png"
)
gt.plotting.save(gt.plotting.plot_targets(targets[0]), OUT / "targets.png")

# --- 2. Are the targets reliable? (FS_A is the one to worry about) ---------
reliability = checks.target_reliability(targets, n_perm=200)
print(reliability.round(3))

# --- 3. Individual and group GECs ------------------------------------------
model = gt.NetworkMOU(theta=gt.estimate_theta(targets), gamma=0.85)
settings = gt.FitSettings.fs_a_focused(eps_fc=1e-2, eps_fs=1e-1)
fits = gt.fit_subjects(targets, model, sc=SC, settings=settings, n_jobs=4)
group = gt.fit_group(targets, model, sc=SC, settings=settings)
print(group)
print(checks.fit_quality(targets, fits).round(3))
print(
    "corr(group GEC, true C) on the SC support:",
    round(corr(group.C[group.mask], C_true[group.mask]), 3),
)
print("GEC reliability:", checks.gec_reliability(fits, sc=SC))
gt.plotting.save(gt.plotting.plot_fit(targets[0], fits[0]), OUT / "fit.png")
gt.plotting.save(gt.plotting.plot_history(fits), OUT / "history.png")
gt.save_fits(fits, OUT / "fits")

# --- 4. A learning-rate sweep ----------------------------------------------
sweep = gt.run_sweep(
    targets,
    model,
    grid={"eps_fc": [1e-3, 1e-2, 1e-1], "eps_fs": [1e-2, 1e-1, 1]},
    sc=SC,
    settings=gt.FitSettings.fs_a_focused(),
    n_jobs=4,
)
print(sweep.summary()[["eps_fc", "eps_fs", "n_fitted", "r_fc", "r_fs_a"]].round(3))
print("best cell for FS_A:", sweep.best("r_fs_a"))
gt.plotting.save(gt.plotting.plot_sweep(sweep, "r_fs_a"), OUT / "sweep.png")

"""
Checks of the targets and of the fits.

Generic (any edge vectors, X: (n_subjects, n_edges))
    split_half_reliability   within- vs between-subject similarity of two
                             halves, identifiability (Amico & Goni 2018)
    between_subject          similarity of every pair of subjects
    loo_group_corr           similarity of each subject with the others
    split_group_corr         similarity of the means of two random halves
                             of the subjects (reliability of the group mean)
    signflip_null / _z       group FS_A pattern against random sign flips
Signal to noise of a target
    snr_split_half, snr_epochs, epoch_tstats, fdr_fraction, epoch_signflip
Targets
    target_reliability       the metrics above for FC, FS, FS_S, FS_A
    tau_scan                 the same at several lags
Fits
    fit_metrics / fit_quality      corr and mse of empirical vs simulated FC,
                                   FS, FS_S, FS_A (optionally on some edges)
    convergence_diagnostics        had each part stopped improving when the
                                   fit stopped?
    gec_reliability                between-subject and split-half
                                   similarity of the GECs, against the SC
    split_half_gec                 fit both halves and compare them

Power (SNR) is the uncentred mean square over edges: for FS_A, 0 is the
reversible reference. Signal power = power of the estimate - its noise
power; it can be < 0 when there is no detectable signal.
"""

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from .matrices import (
    TARGETS,
    asym,
    corr,
    corr_matrix,
    edge_vectors,
    offdiag,
    sym,
    triu,
)


# ------------------------------------------------------------------ generic
def between_subject(X):
    """Correlations between every pair of subjects (upper triangle of the
    subject x subject correlation matrix)."""
    R = corr_matrix(X)
    return R[np.triu_indices(len(R), k=1)]


def split_half_reliability(X_a, X_b):
    """Split-half reliability and identifiability (Amico & Goni 2018).

    X_a, X_b: (n_subjects, n_edges) from two halves of the same recordings.
    within: corr(half a of s, half b of s); between: s != t.
    i_diff = mean(within) - mean(between); accuracy: fraction of subjects
    whose half a is most similar to their own half b (both directions)."""
    R = corr_matrix(X_a, X_b)
    n = len(R)
    within = np.diag(R)
    between = R[~np.eye(n, dtype=bool)]
    acc = (
        (R.argmax(axis=1) == np.arange(n)).mean()
        + (R.argmax(axis=0) == np.arange(n)).mean()
    ) / 2
    return {
        "within": within,
        "between": between,
        "i_self": float(within.mean()),
        "i_others": float(between.mean()),
        "i_diff": float(within.mean() - between.mean()),
        "accuracy": float(acc),
    }


def loo_group_corr(X, signs=None):
    """r_s = corr(x_s, mean of the other subjects): how much of each
    subject's pattern is shared with the group."""
    X = np.asarray(X, dtype=float)  # (n_subjects, n_edges)
    if signs is not None:  # flip whole subjects (signflip_null)
        X = X * signs[:, None]
    # Row s: mean of every subject but s (total minus own, over n - 1)
    loo = (X.sum(axis=0)[None] - X) / (len(X) - 1)
    # Pearson r of each row of X with the same row of loo, all at once
    Xc, Lc = X - X.mean(1, keepdims=True), loo - loo.mean(1, keepdims=True)
    return (Xc * Lc).sum(1) / np.sqrt((Xc**2).sum(1) * (Lc**2).sum(1))


def split_group_corr(X, n_perm=1000, seed=0):
    """corr(mean of one half of the subjects, mean of the other half) over
    ``n_perm`` random splits: the reliability of the group-average pattern.
    With an odd number of subjects the halves differ by one.

    Each r is that of a group of n/2 subjects; the Spearman-Brown correction
    2r / (1 + r) estimates it for the full group (equal halves assumed).
    Returns {"r": per split, "r_half": mean r, "r_full": corrected}."""
    X = np.asarray(X, dtype=float)  # (n_subjects, n_edges)
    if len(X) < 2:
        raise ValueError(f"split_group_corr needs >= 2 subjects, got {len(X)}")
    half = len(X) // 2
    rng = np.random.default_rng(seed)
    r = np.empty(n_perm)
    for i in range(n_perm):
        idx = rng.permutation(len(X))
        r[i] = corr(X[idx[:half]].mean(axis=0), X[idx[half:]].mean(axis=0))
    r_half = float(r.mean())
    return {"r": r, "r_half": r_half, "r_full": 2 * r_half / (1 + r_half)}


def signflip_null(X, n_perm=1000, seed=0):
    """Mean leave-one-out r under random sign flips of whole subjects.

    For FS_A: with no shared direction each subject's pattern is as likely
    as its time reverse (-FS_A), so flips keep the noise and remove the
    shared part. Not meaningful for FC / FS_S, whose sign is not
    arbitrary."""
    rng = np.random.default_rng(seed)
    return np.array(
        [
            loo_group_corr(X, rng.choice([-1.0, 1.0], len(X))).mean()
            for _ in range(n_perm)
        ]
    )


def signflip_z(X, n_perm=1000, seed=0):
    """Mean leave-one-out r against the sign-flip null, in null SDs."""
    null = signflip_null(X, n_perm, seed)
    return float((loo_group_corr(X).mean() - null.mean()) / null.std())


# --------------------------------------------------------- signal to noise
def _power_snr(estimate, noise):
    signal = np.mean(estimate**2, axis=-1) - noise
    return {"signal": signal, "noise": noise, "snr": signal / noise}


def snr_split_half(X_odd, X_even):
    """SNR of (odd + even) / 2, X_*: (..., n_edges).

    Each half = signal + independent noise of equal variance: odd - even is
    noise only, and the noise variance of the mean of the halves is
    mean((odd - even)^2) / 4."""
    noise = np.mean((X_odd - X_even) ** 2, axis=-1) / 4
    return _power_snr((X_odd + X_even) / 2, noise)


def snr_epochs(E):
    """SNR of the epoch mean, E: (n_epochs, n_edges), assuming independent
    epochs: the noise variance of the mean of edge k is var_e(E_k) / K."""
    noise = np.mean(E.var(axis=0, ddof=1) / len(E))
    return _power_snr(E.mean(axis=0), noise)


def epoch_tstats(E):
    """One-sample t and two-sided p of every edge's epoch mean against 0."""
    res = ttest_1samp(E, 0.0, axis=0)
    return res.statistic, res.pvalue


def fdr_fraction(p, q=0.05):
    """Fraction of the tests rejected by Benjamini-Hochberg at level q."""
    p = np.sort(p)
    passed = np.flatnonzero(p <= q * np.arange(1, len(p) + 1) / len(p))
    return (passed[-1] + 1) / len(p) if passed.size else 0.0


def epoch_signflip(E, n_perm=1000, seed=0):
    """p-value of the power of the epoch mean of FS_A under random sign
    flips of whole epochs.

    Time-reversing an epoch flips the sign of its FS_A exactly, so for a
    reversible process with independent epochs every sign pattern is
    equally likely. Not meaningful for FC / FS_S (unchanged by reversal)."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], (n_perm, len(E)))
    null = np.mean((signs @ E / len(E)) ** 2, axis=1)
    observed = np.mean(E.mean(axis=0) ** 2)
    return (1 + (null >= observed).sum()) / (n_perm + 1)


# ----------------------------------------------------------------- targets
RELIABILITY_METRICS = {
    "snr": "signal / noise power of each subject, split halves",
    "snr_epochs": "signal / noise power of each subject, epochs (multi-epoch data)",
    "fdr_edges": "fraction of edges with epoch mean != 0, BH 5 %, of each "
    "subject (FS_A; multi-epoch data)",
    "epoch_signflip": "fraction of subjects whose FS_A beats the epoch "
    "sign-flip null at p < 0.05 (multi-epoch data)",
    "within_r": "corr(odd half, even half) of each subject",
    "within_snr": "signal / noise variance (centred) of the full data "
    "implied by the mean split-half r: 2 r / (1 - r)",
    "between_r": "corr between every pair of subjects",
    "i_diff": "mean within r - mean between r (split halves)",
    "accuracy": "split-half identification accuracy",
    "loo_r": "corr(subject, mean of the others) of each subject",
    "signflip_z": "mean loo_r against the subject sign-flip null, in null "
    "SDs (FS_A only)",
    "group_r": "corr between the means of two random halves of the "
    "subjects, per split (reliability of a group of n/2)",
    "group_r_full": "group_r corrected to the full group (Spearman-Brown "
    "2 r / (1 + r)): reliability of the group average",
}
EPOCH_METRICS = ("snr_epochs", "fdr_edges", "epoch_signflip")
DEFAULT_METRICS = (
    "within_r",
    "between_r",
    "i_diff",
    "accuracy",
    "snr",
    "loo_r",
    "signflip_z",
    "group_r",
    "group_r_full",
)


def reliability_metric(name, X, X_odd, X_even, target, E=None, n_perm=1000):
    """Metric *name* of RELIABILITY_METRICS for one target.

    X, X_odd, X_even: (n_subjects, n_edges) from all the data and the two
    halves; E: per subject, (n_epochs, n_edges) or None (single epoch),
    needed by EPOCH_METRICS. Returns one value per subject (or subject
    pair) or a float; NaN where the metric does not apply.

    within_snr: with each half = signal + independent noise of equal size,
    r = var_s / (var_s + var_half_noise), and the noise of the full data
    has half the variance of a half's."""
    if name in EPOCH_METRICS:
        if E is None or (name != "snr_epochs" and target != "FS_A"):
            return np.nan
        if name == "snr_epochs":
            return np.array([np.nan if e is None else snr_epochs(e)["snr"] for e in E])
        if name == "fdr_edges":
            return np.array(
                [np.nan if e is None else fdr_fraction(epoch_tstats(e)[1]) for e in E]
            )
        p = np.array([epoch_signflip(e, n_perm) for e in E if e is not None])
        return float(np.mean(p < 0.05)) if p.size else np.nan
    if name == "snr":
        return snr_split_half(X_odd, X_even)["snr"]
    if name in ("within_r", "within_snr", "i_diff", "accuracy"):
        ident = split_half_reliability(X_odd, X_even)
        if name == "within_r":
            return ident["within"]
        if name == "within_snr":
            r = ident["i_self"]
            return 2 * r / (1 - r)
        return ident[name]
    if name == "between_r":
        return between_subject(X)
    if name == "loo_r":
        return loo_group_corr(X)
    if name == "signflip_z":
        return signflip_z(X, n_perm) if target == "FS_A" else np.nan
    if name in ("group_r", "group_r_full"):
        split = split_group_corr(X, n_perm)
        return split["r"] if name == "group_r" else split["r_full"]
    raise KeyError(f"Unknown metric '{name}'. Available: {list(RELIABILITY_METRICS)}")


def _summary(value):
    v = np.atleast_1d(np.asarray(value, dtype=float))
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else np.nan


def _epoch_edges(targets, key_fc="fc_epochs", key_fs="fs_epochs"):
    """dict target -> per-subject (n_epochs, n_edges) or None."""
    out = {k: [] for k in TARGETS}
    for t in targets:
        fc_e, fs_e = getattr(t, key_fc), getattr(t, key_fs)
        edges = None if fc_e is None else edge_vectors(fc_e, fs_e)
        for k in TARGETS:
            out[k].append(None if edges is None else edges[k])
    return {k: (None if all(e is None for e in v) else v) for k, v in out.items()}


def target_reliability(targets, metrics=DEFAULT_METRICS, n_perm=1000, summarize=True):
    """Reliability metrics (RELIABILITY_METRICS) of FC, FS, FS_S and FS_A
    over a cohort of Targets (with halves; epoch metrics need targets
    computed with keep_epochs).

    Returns a DataFrame (rows: target, columns: metric) of the mean over
    subjects / pairs, or with ``summarize=False`` a nested dict target ->
    metric -> raw values."""
    targets = list(targets)
    if not all(t.has_halves for t in targets):
        raise ValueError("target_reliability needs targets with halves")
    stack = lambda key: np.stack([getattr(t, key) for t in targets])
    X = edge_vectors(stack("fc"), stack("fs"))
    X_odd = edge_vectors(stack("fc_odd"), stack("fs_odd"))
    X_even = edge_vectors(stack("fc_even"), stack("fs_even"))
    E = _epoch_edges(targets)
    raw = {
        k: {
            m: reliability_metric(m, X[k], X_odd[k], X_even[k], k, E[k], n_perm)
            for m in metrics
        }
        for k in TARGETS
    }
    if not summarize:
        return raw
    return pd.DataFrame(
        {k: {m: _summary(v) for m, v in raw[k].items()} for k in TARGETS}
    ).T.rename_axis("target")


def tau_scan(xs, taus, tr=None, metrics=DEFAULT_METRICS, n_perm=1000, n_jobs=1):
    """Reliability of FS, FS_S and FS_A at several lags.

    xs: list of preprocessed signals, one per subject; taus: lags in
    samples. Returns a tidy DataFrame (tau, [tau_s], target, metric,
    value). FC does not depend on tau and is left out."""
    from joblib import Parallel, delayed

    from .targets import compute_targets

    rows = []
    for tau in taus:
        targets = Parallel(n_jobs=n_jobs)(
            delayed(compute_targets)(
                x, tr or 1.0, int(tau), halves=True, keep_epochs=True
            )
            for x in xs
        )
        table = target_reliability(targets, metrics, n_perm)
        for target in ("FS", "FS_S", "FS_A"):
            for metric, value in table.loc[target].items():
                row = {
                    "tau": int(tau),
                    "target": target,
                    "metric": metric,
                    "value": value,
                }
                if tr is not None:
                    row["tau_s"] = int(tau) * tr
                rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- fits
def fit_metrics(fc_emp, fs_emp, fc_sim, fs_sim, edges=None, min_edges=1):
    """Correlation and mse of empirical vs simulated FC, FS, FS_S and FS_A
    (upper triangle, or all off-diagonal entries for FS).

    edges: optional (N, N) boolean mask to restrict the comparison (e.g.
    ``fc_emp < 0``, the edges a linear model cannot reproduce); NaN where
    fewer than ``min_edges`` edges are selected."""
    n = len(fc_emp)
    if edges is None:
        pairs = {
            "fc": (triu(fc_emp), triu(fc_sim)),
            "fs": (offdiag(fs_emp), offdiag(fs_sim)),
            "fs_s": (triu(sym(fs_emp)), triu(sym(fs_sim))),
            "fs_a": (triu(asym(fs_emp)), triu(asym(fs_sim))),
        }
    else:
        edges = np.asarray(edges, dtype=bool)
        up = edges & np.triu(np.ones((n, n), dtype=bool), k=1)
        off = edges & ~np.eye(n, dtype=bool)
        pairs = {
            "fc": (fc_emp[up], fc_sim[up]),
            "fs": (fs_emp[off], fs_sim[off]),
            "fs_s": (sym(fs_emp)[up], sym(fs_sim)[up]),
            "fs_a": (asym(fs_emp)[up], asym(fs_sim)[up]),
        }
    out = {}
    for name, (e, s) in pairs.items():
        ok = e.size >= max(min_edges, 1)
        out[f"r_{name}"] = corr(e, s) if ok else np.nan
        out[f"mse_{name}"] = float(np.mean((e - s) ** 2)) if ok else np.nan
    return out


def fit_quality(targets, fits, edges=None, min_edges=10):
    """fit_metrics of every fit against its targets, as a DataFrame (one row
    per subject). targets, fits: a Targets and a FitResult, or aligned
    lists of them (failed fits, None, are skipped). edges: mask, or a
    function Targets -> mask, e.g. ``lambda t: t.fc < 0``."""
    from .targets import Targets

    if isinstance(targets, Targets):
        targets, fits = [targets], [fits]
    rows = []
    for i, (t, f) in enumerate(zip(targets, fits)):
        if f is None:
            continue
        mask = edges(t) if callable(edges) else edges
        rows.append(
            {
                "subject": t.subject or i,
                **fit_metrics(t.fc, t.fs, f.fc_sim, f.fs_sim, mask, min_edges),
            }
        )
    return pd.DataFrame(rows)


def _improvement(iters, values, stop, window):
    """(v_before - v_now) / v_now from stop - window to stop; NaN if
    either iteration was not logged."""
    now = np.flatnonzero(iters == stop)
    before = np.flatnonzero(iters == stop - window)
    if not (len(now) and len(before)) or not values[now[0]] > 0:
        return np.nan
    return (values[before[0]] - values[now[0]]) / values[now[0]]


def legacy_stop(iters, errors, tol, start_error=1e5):
    """Iteration where the default stopping rule would have stopped a run
    logged with convergence "none"."""
    old = start_error
    for it, err in zip(iters, errors):
        if np.isnan(err):
            continue
        if (old - err) / err < tol:
            return it
        old = err
    return iters[-1]


def convergence_diagnostics(fit):
    """Had each part of the fit stopped improving when the fit stopped?

    For the rule's error ("rule") and the mse of FC, FS, FS_S and FS_A:
    the relative improvement over the last ``check_every`` iterations
    before the stop, in units of ``tol``. <= 1: settled as much as the rule
    asks; >> 1: still improving; < 0: getting worse. Fits run with
    convergence "none" are read where the default rule would have stopped.
    Needs check_every to be a multiple of log_every."""
    s = fit.settings
    h = fit.history
    iters = np.asarray(h["iter"], dtype=float)
    if s["convergence"] == "none":
        stop = legacy_stop(iters, np.asarray(h["error"], float), s["tol"])
    else:
        stop = float(fit.n_iter)
    parts = {
        "rule": "error",
        "fc": "mse_fc",
        "fs": "mse_fs",
        "fs_s": "mse_fs_s",
        "fs_a": "mse_fs_a",
    }
    out = {"stop_iter": stop}
    for part, key in parts.items():
        out[part] = (
            _improvement(iters, np.asarray(h[key], float), stop, s["check_every"])
            / s["tol"]
        )
    return out


def gec_edges(C, mask):
    """Couplings on the support of the initial matrix (off-diagonal).
    Entries outside the SC support are 0 in every subject and would inflate
    any similarity, so they are left out."""
    return np.asarray(C)[..., mask]


def _paired(a, b):
    keep = [i for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    return [a[i] for i in keep], [b[i] for i in keep]


def gec_reliability(fits, sc=None, fits_odd=None, fits_even=None, key="C"):
    """Similarity of the fitted couplings on the support of the initial
    matrix (lists of FitResult; failed fits, None, are skipped).

    between_r : mean correlation between subjects
    r_to_sc   : mean correlation of each subject with the SC it started
                from. Shared SC weights make every subject alike, so
                between_r must be read against it (NaN for a binary SC,
                which has no weights to share)
    i_self, i_others, i_diff, accuracy : split-half identifiability (odd vs
                even fits, aligned by position), which cancels what all
                subjects share, SC included"""
    fits = [f for f in fits if f is not None]
    mask = fits[0].mask
    X = gec_edges(np.stack([getattr(f, key) for f in fits]), mask)
    out = {"between_r": float(between_subject(X).mean())}
    if sc is not None:
        sc = np.abs(np.asarray(sc, dtype=float))
        sc_edges = gec_edges((sc + sc.T) / 2, mask)
        out["r_to_sc"] = float(np.mean([corr(x, sc_edges) for x in X]))
    if fits_odd is not None and fits_even is not None:
        odd, even = _paired(list(fits_odd), list(fits_even))
        pick = lambda fs: gec_edges(np.stack([getattr(f, key) for f in fs]), mask)
        ident = split_half_reliability(pick(odd), pick(even))
        out.update({k: ident[k] for k in ("i_self", "i_others", "i_diff", "accuracy")})
    return out


def split_half_gec(targets, model, sc=None, settings=None, n_jobs=1, **overrides):
    """Fit the odd and the even half of every subject and compare the GECs
    (gec_reliability). between_r and r_to_sc are the means over the two
    halves. Returns dict with "fits_odd", "fits_even" and "reliability"."""
    from .fit import fit_subjects

    targets = list(targets)
    fits = {
        h: fit_subjects(
            [t.half(h) for t in targets], model, sc, settings, n_jobs, **overrides
        )
        for h in ("odd", "even")
    }
    halves = [gec_reliability(fits[h], sc) for h in ("odd", "even")]
    reliability = {k: float(np.mean([r[k] for r in halves])) for k in halves[0]}
    ident = gec_reliability(fits["odd"], None, fits["odd"], fits["even"])
    reliability.update({k: v for k, v in ident.items() if k != "between_r"})
    return {
        "fits_odd": fits["odd"],
        "fits_even": fits["even"],
        "reliability": reliability,
    }

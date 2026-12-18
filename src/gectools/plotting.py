"""
Plotting helpers. Every function draws into ``ax`` / ``axes`` when given and
returns the figure; the package style is applied only inside these functions
(matplotlib's global settings are left alone).

Colours: one fixed colour per target (TARGET_COLORS); correlations always on
-1 .. 1 so that figures compare by colour; red positive, blue negative.
"""

import functools
import gc

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from .matrices import TARGETS, asym, edge_vectors, target_matrices

COLORS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
]
TARGET_COLORS = dict(zip(TARGETS, COLORS))
GRAY = "#898781"
METRIC_TARGETS = {"r_fc": "FC", "r_fs": "FS", "r_fs_s": "FS_S", "r_fs_a": "FS_A"}

DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#104281", "#3987e5", "#f0efec", "#e66767", "#a32525"]
)
POSITIVE = LinearSegmentedColormap.from_list(
    "reds", ["#f8dcdc", "#f0a3a3", "#e66767", "#c44646", "#a32525"]
)
NEGATIVE = LinearSegmentedColormap.from_list(
    "blues_r", ["#104281", "#2563b3", "#3987e5", "#8cb9f0", "#dbe8fa"]
)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "grays", ["#e8e7e2", "#c3c2b7", "#898781", "#52514e", "#262523"]
)

STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "legend.frameon": False,
    "lines.linewidth": 2,
}


def styled(fn):
    """Run a plotting function with the package style."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return fn(*args, **kwargs)

    return wrapper


def _axes(ax, n_rows=1, n_cols=1, size=(3.2, 2.9)):
    """(fig, axes) from the given axes or a new figure."""
    if ax is not None:
        axes = np.asarray(ax, dtype=object)
        return axes.ravel()[0].figure, axes
    fig, axes = plt.subplots(
        n_rows, n_cols, squeeze=False, figsize=(size[0] * n_cols, size[1] * n_rows)
    )
    return fig, axes


def _matrix_pair(targets, fs):
    if fs is not None:
        return np.asarray(targets), np.asarray(fs)
    return targets.fc, targets.fs


def corr_norm(values):
    """Scale of signed values: diverging around 0 when both signs occur,
    else the panel's own range in the half of the diverging map of its
    sign."""
    lo = np.nanmin(values, initial=np.inf)
    hi = np.nanmax(values, initial=-np.inf)
    if not np.isfinite([lo, hi]).all():
        return Normalize(-1, 1), DIVERGING
    if lo < 0 < hi:
        vmax = max(-lo, hi)
        return Normalize(-vmax, vmax), DIVERGING
    return Normalize(lo, hi), NEGATIVE if hi <= 0 else POSITIVE


# ----------------------------------------------------------------- matrices
@styled
def plot_matrix(
    M, ax=None, title="", vmax=None, diverging=True, colorbar=True, mask_diagonal=True
):
    """Matrix image; the diagonal is masked and diverging scales are
    centred on 0."""
    fig, axes = _axes(ax)
    ax = axes.ravel()[0]
    M = np.array(M, dtype=float)
    if mask_diagonal and M.ndim == 2 and M.shape[0] == M.shape[1]:
        np.fill_diagonal(M, np.nan)
    if vmax is None:
        vmax = np.nanmax(np.abs(M)) if diverging else np.nanmax(M)
    kw = (
        {"cmap": DIVERGING, "vmin": -vmax, "vmax": vmax}
        if diverging
        else {"cmap": SEQUENTIAL, "vmin": np.nanmin(M), "vmax": vmax}
    )
    im = ax.imshow(M, interpolation="nearest", **kw)
    ax.set(title=title, xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if colorbar:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    return fig


def _offdiag_max(M):
    return np.nanmax(np.abs(M[~np.eye(len(M), dtype=bool)]))


@styled
def plot_targets(targets, fs=None, axes=None, title=None):
    """FC, FS, FS_S and FS_A of a Targets (or of fc, fs arrays). FS and
    FS_S share a scale; FS_A, much smaller, has its own."""
    fc, fs = _matrix_pair(targets, fs)
    fig, axes = _axes(axes, 1, 4)
    mats = target_matrices(fc, fs)
    vmax = {
        "FC": _offdiag_max(fc),
        "FS": _offdiag_max(fs),
        "FS_S": _offdiag_max(fs),
        "FS_A": _offdiag_max(asym(fs)),
    }
    for ax, k in zip(axes.ravel(), TARGETS):
        plot_matrix(mats[k], ax=ax, title=k, vmax=vmax[k])
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


@styled
def plot_fit(targets, fit, title=None):
    """Empirical (top) and simulated (middle) FC, FS, FS_S, FS_A on the same
    scale per column, and empirical vs simulated edges (bottom) with their
    correlation."""
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
    emp = target_matrices(targets.fc, targets.fs)
    sim = target_matrices(fit.fc_sim, fit.fs_sim)
    e_edges = edge_vectors(targets.fc, targets.fs)
    s_edges = edge_vectors(fit.fc_sim, fit.fs_sim)
    for col, k in enumerate(TARGETS):
        vmax = max(_offdiag_max(emp[k]), _offdiag_max(sim[k]))
        plot_matrix(emp[k], ax=axes[0, col], title=f"{k} empirical", vmax=vmax)
        plot_matrix(sim[k], ax=axes[1, col], title=f"{k} simulated", vmax=vmax)
        ax = axes[2, col]
        x, y = e_edges[k], s_edges[k]
        ax.scatter(x, y, s=4, alpha=0.4, color=TARGET_COLORS[k], linewidths=0)
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lim, lim, color=GRAY, linewidth=1, linestyle="--")
        r = fit.metrics.get(f"r_{k.lower()}", np.nan)
        ax.set(title=f"{k}: r = {r:.3f}", xlabel="empirical", ylabel="simulated")
    fig.suptitle(
        title
        or f"{fit.subject or ''} {fit.model or ''} "
        f"({fit.n_iter} iterations, {fit.stop})".strip(),
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------- training
def _history_matrix(fits, key):
    """(n_fits, n_logs), the last value carried forward."""
    hs = [np.asarray(f.history[key], float) for f in fits]
    n = max(len(h) for h in hs)
    return np.array([np.pad(h, (0, n - len(h)), mode="edge") for h in hs])


@styled
def plot_history(
    fits, keys=("r_fc", "r_fs", "r_fs_s", "r_fs_a"), ax=None, title="Training"
):
    """corr(empirical, simulated) during the fit: one FitResult, or the
    mean and interquartile range over a list of them; dashed line: median
    stopping iteration."""
    fits = (
        [fits]
        if not isinstance(fits, (list, tuple))
        else [f for f in fits if f is not None]
    )
    fig, axes = _axes(ax, size=(5, 3.5))
    ax = axes.ravel()[0]
    iters = _history_matrix(fits, "iter").max(axis=0)
    for key in keys:
        H = _history_matrix(fits, key)
        color = TARGET_COLORS.get(METRIC_TARGETS.get(key))
        if len(fits) > 1:
            ax.fill_between(
                iters,
                *np.nanpercentile(H, [25, 75], axis=0),
                color=color,
                alpha=0.2,
                linewidth=0,
            )
        ax.plot(
            iters,
            np.nanmean(H, axis=0),
            color=color,
            label=METRIC_TARGETS.get(key, key),
        )
    ax.axvline(
        np.median([f.n_iter for f in fits]), color=GRAY, linestyle="--", linewidth=1
    )
    ax.set(xlabel="iteration", ylabel="corr(emp, sim)", title=title)
    ax.legend()
    return fig


# ------------------------------------------------------------------- sweeps
def _heat_panel(ax, grid, title, norm, cmap, fmt=".2f", best=False):
    """grid: DataFrame (rows x columns, named) drawn as equal annotated
    cells; best: outline the largest cell ("min": the smallest)."""
    Z = np.ma.masked_invalid(grid.to_numpy(float))
    im = ax.pcolormesh(Z, cmap=cmap, norm=norm, edgecolors="#fcfcfb", linewidth=1.5)
    for (i, j), v in np.ndenumerate(Z.filled(np.nan)):
        if np.isfinite(v):
            r, g, b = np.ravel(cmap(norm(v)))[:3]
            ink = "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "#0b0b0b"
            ax.text(
                j + 0.5,
                i + 0.5,
                format(v, fmt),
                ha="center",
                va="center",
                fontsize=7,
                color=ink,
            )
    if best and Z.count():
        pick = np.ma.argmin if best == "min" else np.ma.argmax
        i, j = np.unravel_index(pick(Z), Z.shape)
        ax.add_patch(
            Rectangle(
                (j + 0.05, i + 0.05),
                0.9,
                0.9,
                fill=False,
                edgecolor="#0b0b0b",
                linewidth=1.5,
            )
        )
    ax.set(
        title=title,
        xlabel=grid.columns.name,
        ylabel=grid.index.name,
        xticks=np.arange(grid.shape[1]) + 0.5,
        yticks=np.arange(grid.shape[0]) + 0.5,
    )
    ax.set_xticklabels([f"{v:g}" for v in grid.columns], rotation=90)
    ax.set_yticklabels([f"{v:g}" for v in grid.index])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


@styled
def plot_sweep(
    result,
    metric="r_fs_a",
    x="eps_fs",
    y="eps_fc",
    agg="mean",
    best=True,
    ax=None,
    **fixed,
):
    """A metric of a SweepResult over two grid axes, best cell outlined.
    Other swept axes are fixed by keyword (plot_sweep(res, a=-0.02))."""
    grid = result.pivot(metric, x, y, agg, **fixed)
    fig, axes = _axes(ax, size=(4.5, 3.8))
    lower = metric.startswith("mse")
    norm, cmap = (
        (Normalize(np.nanmin(grid.values), np.nanmax(grid.values)), SEQUENTIAL)
        if lower
        else corr_norm(grid.values)
    )
    fixed_text = ", ".join(f"{k}={v:g}" for k, v in fixed.items())
    _heat_panel(
        axes.ravel()[0],
        grid,
        f"{agg} {metric}" + (f" ({fixed_text})" if fixed else ""),
        norm,
        cmap,
        fmt=".2g" if lower else ".2f",
        best=("min" if lower else True) if best else False,
    )
    return fig


# -------------------------------------------------------------- reliability
@styled
def plot_split_half(reliability, ax=None, title="Split-half reliability"):
    """Within- vs between-subject correlations of a split_half_reliability
    result."""
    fig, axes = _axes(ax, size=(4.5, 3.2))
    ax = axes.ravel()[0]
    both = np.concatenate([reliability["within"], reliability["between"]])
    bins = np.linspace(np.nanmin(both), np.nanmax(both), 30)
    ax.hist(
        reliability["between"],
        bins=bins,
        color=GRAY,
        alpha=0.6,
        density=True,
        label="between subjects",
    )
    ax.hist(
        reliability["within"],
        bins=bins,
        color=COLORS[0],
        alpha=0.7,
        density=True,
        label="within subject",
    )
    ax.set(
        xlabel="correlation",
        ylabel="density",
        title=f"{title}\ni_diff = {reliability['i_diff']:.3f}, "
        f"accuracy = {reliability['accuracy']:.2f}",
    )
    ax.legend()
    return fig


@styled
def plot_split_group(results, ax=None, title="Reliability of the group mean"):
    """corr between the means of two random halves of the subjects, over the
    splits: a checks.split_group_corr result or array of per-split r, or a
    dict target -> either (e.g. the "group_r" of target_reliability with
    summarize=False). Dashed: the full-group (Spearman-Brown) value."""
    if not isinstance(results, dict) or "r" in results:
        results = {None: results}
    fig, axes = _axes(ax, size=(4.5, 3.2))
    ax = axes.ravel()[0]
    for i, (name, res) in enumerate(results.items()):
        r = np.asarray(res["r"] if isinstance(res, dict) else res, dtype=float)
        r_full = 2 * r.mean() / (1 + r.mean())
        color = TARGET_COLORS.get(name, COLORS[i % len(COLORS)])
        label = f"{name}: " if name else ""
        ax.hist(
            r,
            bins=30,
            color=color,
            alpha=0.6,
            density=True,
            label=f"{label}full group {r_full:.2f}",
        )
        ax.axvline(r_full, color=color, linestyle="--", linewidth=1)
    ax.set(xlabel="corr(mean of half A, mean of half B)", ylabel="density", title=title)
    ax.legend()
    return fig


@styled
def plot_target_reliability(table, metrics=None, axes=None):
    """Bars per target for each metric of a target_reliability table, up to
    5 panels per row."""
    metrics = list(table.columns) if metrics is None else list(metrics)
    n_cols = min(len(metrics), 5)
    n_rows = -(-len(metrics) // n_cols)
    fig, axes = _axes(axes, n_rows, n_cols, size=(2.6, 2.8))
    for ax in axes.ravel()[len(metrics) :]:
        ax.set_visible(False)
    for ax, m in zip(axes.ravel(), metrics):
        values = table[m].reindex(TARGETS)
        ax.bar(range(len(TARGETS)), values, color=[TARGET_COLORS[k] for k in TARGETS])
        ax.axhline(0, color=GRAY, linewidth=0.8)
        ax.set_xticks(range(len(TARGETS)), TARGETS, rotation=45)
        ax.set_title(m)
    fig.tight_layout()
    return fig


@styled
def plot_tau_scan(table, metric="within_r", ax=None):
    """A metric of a checks.tau_scan table against the lag, per target."""
    fig, axes = _axes(ax, size=(4.5, 3.2))
    ax = axes.ravel()[0]
    lag = "tau_s" if "tau_s" in table else "tau"
    rows = table[table["metric"] == metric]
    for target, part in rows.groupby("target"):
        part = part.sort_values(lag)
        ax.plot(
            part[lag],
            part["value"],
            marker="o",
            markersize=3,
            color=TARGET_COLORS.get(target),
            label=target,
        )
    ax.set(xlabel="tau (s)" if lag == "tau_s" else "tau (samples)", ylabel=metric)
    ax.legend()
    return fig


# ------------------------------------------------------------------ signals
@styled
def plot_acf(acf, tr=1.0, tau=None, max_lag=None, ax=None):
    """Mean autocorrelation (targets.acf) with the 1/e threshold and the
    chosen tau."""
    acf = np.asarray(acf, dtype=float)
    n = len(acf) if max_lag is None else min(max_lag + 1, len(acf))
    fig, axes = _axes(ax, size=(4.5, 3.2))
    ax = axes.ravel()[0]
    lags = np.arange(n) * tr
    ax.plot(lags, acf[:n], color=COLORS[0])
    ax.axhline(1 / np.e, color=GRAY, linestyle="--", linewidth=1, label="1/e")
    if tau is not None:
        ax.axvline(
            tau * tr,
            color=COLORS[1],
            linewidth=1,
            label=f"tau = {tau} ({tau * tr:.3g} s)",
        )
    ax.set(xlabel="lag (s)" if tr != 1.0 else "lag (samples)", ylabel="autocorrelation")
    ax.legend()
    return fig


@styled
def plot_spectra(grid, psd, freqs=None, fmax=None, ax=None):
    """PSD of every region (targets.power_spectra) with its peak."""
    fig, axes = _axes(ax, size=(5, 3.5))
    ax = axes.ravel()[0]
    keep = grid <= (fmax if fmax is not None else grid[-1])
    for p in psd:
        ax.plot(grid[keep], p[keep], color=GRAY, alpha=0.3, linewidth=0.8)
    ax.plot(grid[keep], psd.mean(axis=0)[keep], color=COLORS[0], label="mean")
    if freqs is not None:
        peaks = [np.interp(f, grid, p) for f, p in zip(freqs, psd)]
        ax.scatter(freqs, peaks, s=8, color=COLORS[1], zorder=3, label="peaks")
    ax.set(xlabel="frequency (Hz)", ylabel="power")
    ax.legend()
    return fig


def save(fig, path):
    """Save and close a figure, at the package dpi and cropped to its
    contents (axis labels included)."""
    fig.savefig(path, dpi=STYLE["savefig.dpi"], bbox_inches=STYLE["savefig.bbox"])
    close(fig)
    return path


def close(fig):
    """Close a figure and free its GUI objects now, in this thread. With a
    GUI backend (TkAgg, the Windows default) they would otherwise be
    garbage-collected later in whatever thread runs (e.g. joblib's), which
    crashes Tk and hangs the parallel fits."""
    plt.close(fig)
    gc.collect()

"""
GEC fitting: the lab's heuristic gradient descent for any model (models.Model).

Learning rule, every iteration, on the entries that are non-zero in the
initial matrix (the SC support):

    C += eps_fc (FC_emp - FC_sim) + eps_fs (FS_emp - FS_sim)
    C  = max(C, 0), then the model's normalisation

With LinearHopf (coupling_norm "max") this is neuronumba's FitGEC with
NormMethod.MAX, except that neuronumba masks with the current matrix, so a
coupling clipped to 0 stays 0; here the mask is the initial support (as the
original MATLAB code) and clipped couplings can grow back.

``step_norm`` weighs the parts of the error in the step:
    "none"   as above (original)
    "rms"    C += eps_fc dFC + eps_fs (w_S dFS_S + w_A dFS_A), with
             w_k = rms(FC_emp) / rms(target_k) (off-diagonal, the subject's
             own targets): FS_S and FS_A pull as hard as FC, whatever their
             size, and eps_fc keeps its meaning.

Convergence is checked every ``check_every`` iterations on an error E:
    "legacy"      E = mse(FC) + mse(FS) over the full matrices (original);
                  stop when (E_old - E) / E < tol (includes E increasing)
    "normalized"  E = sum over FC, FS_S, FS_A of mse / mean square of the
                  target (off-diagonal), so the small antisymmetric part
                  weighs as much as the rest. Same stopping rule.
    "fc_fs_a"     as "normalized", over FC and FS_A only.
    "none"        run all ``max_iter`` iterations (to study the dynamics)
Since mse(FS) = mse(FS_S) + mse(FS_A), the legacy error already contains
FS_A, but with the weight of its (small) size.

Initial matrix: the SC, or without one (e.g. channel-space data) ``n_init``
seeded random |randn| matrices; C, FC_sim and FS_sim are then averaged over
the successful runs (as the MATLAB NSIMFIT), and the iteration count, stop
reason and history are those of the first run.
"""

import time
import warnings
import zlib
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np
from joblib import Parallel, delayed, parallel_config

from .checks import fit_metrics
from .io import from_json, load_npz, save_npz, to_json
from .matrices import asym, sym, triu
from .targets import Targets, average_targets

HISTORY_KEYS = (
    "iter",
    "error",
    "r_fc",
    "r_fs",
    "r_fs_s",
    "r_fs_a",
    "mse_fc",
    "mse_fs",
    "mse_fs_s",
    "mse_fs_a",
)
START_ERROR = 1e5  # SETOLDERROR in the MATLAB code
# Parts of the error E of the normalised rules
NORMALIZED_RULES = {"normalized": ("fc", "fs_s", "fs_a"), "fc_fs_a": ("fc", "fs_a")}
CONVERGENCE_RULES = ("legacy", "none", *NORMALIZED_RULES)
STEP_NORMS = ("none", "rms")
# Errors that make one fit (one subject, one initialisation) fail without
# stopping the others
FIT_ERRORS = (FloatingPointError, np.linalg.LinAlgError, ValueError)


# ----------------------------------------------------------------- settings
@dataclass(frozen=True)
class FitSettings:
    """Settings of the fitting loop (see the module docstring).

    Presets: ``FitSettings.original()`` (the lab's procedure) and
    ``FitSettings.fs_a_focused()`` (rms-weighted step, FC + FS_A stopping
    rule, which fits FS_A better). Change fields with
    ``settings.replace(...)``."""

    eps_fc: float = 1e-4
    eps_fs: float = 1e-4
    max_iter: int = 5000
    tol: float = 1e-5
    check_every: int = 100
    convergence: str = "legacy"
    step_norm: str = "none"
    log_every: int = 10
    n_init: int = 1
    seed: int = 0

    def __post_init__(self):
        if self.convergence not in CONVERGENCE_RULES:
            raise ValueError(
                f"convergence '{self.convergence}' is not one of {CONVERGENCE_RULES}"
            )
        if self.step_norm not in STEP_NORMS:
            raise ValueError(f"step_norm '{self.step_norm}' is not one of {STEP_NORMS}")

    @classmethod
    def original(cls, **changes):
        return cls(**changes)

    @classmethod
    def fs_a_focused(cls, **changes):
        return cls(**{"step_norm": "rms", "convergence": "fc_fs_a", **changes})

    def replace(self, **changes):
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)


def _settings(settings, overrides):
    settings = FitSettings() if settings is None else settings
    if isinstance(settings, dict):
        settings = FitSettings(**settings)
    return settings.replace(**overrides) if overrides else settings


# ------------------------------------------------------------------ results
@dataclass
class FitResult:
    """One fitted GEC.

    C          fitted coupling; ``gec`` the model's friction(C), the matrix
               reported as the GEC (C itself except for the network model)
    fc_sim, fs_sim   simulated targets of C
    mask       entries that were fitted (the support of the initial matrix)
    history    dict of arrays logged every log_every iterations (HISTORY_KEYS)
    metrics    corr / mse of empirical vs simulated FC, FS, FS_S, FS_A"""

    C: np.ndarray
    gec: np.ndarray
    fc_sim: np.ndarray
    fs_sim: np.ndarray
    mask: np.ndarray
    n_iter: int
    stop: str
    tau_s: float
    metrics: dict
    history: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    step_weights: np.ndarray | None = None
    jacobian: np.ndarray | None = None
    subject: str | None = None
    model: str | None = None
    model_params: dict = field(default_factory=dict)
    n_init: int = 1
    n_success: int = 1
    runtime_s: float = np.nan

    def __repr__(self):  # aesthetics when printing the class object
        name = f"{self.subject!r}, " if self.subject else ""
        r = ", ".join(
            f"{k}={self.metrics[k]:.3f}"
            for k in ("r_fc", "r_fs_s", "r_fs_a")
            if k in self.metrics
        )
        return (
            f"FitResult({name}{self.model}, {len(self.C)} regions, "
            f"{self.n_iter} iter ({self.stop}), {r})"
        )

    def save(self, path):
        arrays = {
            k: getattr(self, k)
            for k in (
                "C",
                "gec",
                "fc_sim",
                "fs_sim",
                "mask",
                "n_iter",
                "stop",
                "tau_s",
                "n_init",
                "n_success",
                "runtime_s",
            )
        }
        for k in ("step_weights", "jacobian", "subject", "model"):
            if getattr(self, k) is not None:
                arrays[k] = getattr(self, k)
        arrays.update(self.metrics)
        arrays.update({f"history_{k}": v for k, v in self.history.items()})
        arrays["settings"] = to_json(self.settings)
        arrays["model_params"] = to_json(self.model_params)
        return save_npz(path, **arrays)

    @classmethod
    def load(cls, path):
        """Load a FitResult saved with ``save``."""
        d = load_npz(path)
        metric_keys = [k for k in d if k.startswith(("r_", "mse_"))]
        history = {
            k[len("history_") :]: d.pop(k) for k in list(d) if k.startswith("history_")
        }
        metrics = {k: d.pop(k) for k in metric_keys}
        for k in ("settings", "model_params"):
            d[k] = from_json(d[k]) if k in d else {}
        known = {f.name for f in fields(cls)}
        return cls(
            history=history,
            metrics=metrics,
            **{k: v for k, v in d.items() if k in known},
        )


def stack_fits(fits, key="gec"):
    """(n_fits, ...) stack of one field (e.g. "gec", "fs_sim") or metric
    (e.g. "r_fs_a"); failed fits (None) are skipped."""
    fits = [f for f in fits if f is not None]
    if fits and key in fits[0].metrics:
        return np.array([f.metrics[key] for f in fits])
    return np.stack([getattr(f, key) for f in fits])


# ------------------------------------------------------------ fitting loop
def _edge_parts(fc, fs):
    return {"fc": triu(fc), "fs_s": triu(sym(fs)), "fs_a": triu(asym(fs))}


def rule_error(rule, fc_emp, fs_emp, fc_sim, fs_sim):
    """Error E of a convergence rule."""
    if rule in NORMALIZED_RULES:
        emp, sim = _edge_parts(fc_emp, fs_emp), _edge_parts(fc_sim, fs_sim)
        return float(
            sum(
                np.mean((emp[k] - sim[k]) ** 2) / np.mean(emp[k] ** 2)
                for k in NORMALIZED_RULES[rule]
            )
        )
    return float(np.mean((fc_emp - fc_sim) ** 2) + np.mean((fs_emp - fs_sim) ** 2))


def step_weights(step_norm, fc_emp, fs_emp):
    """Weights of the FC, FS_S and FS_A errors in the learning step."""
    if step_norm == "none":
        return np.ones(3)
    rms = {k: np.sqrt(np.mean(v**2)) for k, v in _edge_parts(fc_emp, fs_emp).items()}
    return np.array([1.0, rms["fc"] / rms["fs_s"], rms["fc"] / rms["fs_a"]])


def fit_gec(targets, model, C0, settings=None, **overrides):
    """Fit one GEC from one initial matrix C0. Raises on a failed fit
    (non-finite observables). Use fit_subject / fit_subjects for the
    initialisations, failures and parallelism."""
    s = _settings(settings, overrides)
    fc_emp, fs_emp, tau_s = targets.fc, targets.fs, targets.tau_s
    weights = step_weights(s.step_norm, fc_emp, fs_emp)
    C = model.prepare(C0)
    mask = (C > 0) & ~np.eye(len(C), dtype=bool)
    history = {k: [] for k in HISTORY_KEYS}
    old_error, stop = START_ERROR, "max_iter"
    start = time.time()

    for it in range(1, s.max_iter + 1):
        fc_sim, fs_sim = model.observables(C, tau_s)
        if not (np.all(np.isfinite(fc_sim)) and np.all(np.isfinite(fs_sim))):
            raise FloatingPointError(f"non-finite observables at iter {it}")
        error = None
        if it % s.check_every == 0:
            error = rule_error(s.convergence, fc_emp, fs_emp, fc_sim, fs_sim)
        if s.log_every and (it == 1 or it % s.log_every == 0):
            logged = {
                "iter": it,
                "error": np.nan if error is None else error,
                **fit_metrics(fc_emp, fs_emp, fc_sim, fs_sim),
            }
            for k, v in logged.items():
                history[k].append(v)
        if error is not None and s.convergence != "none":
            if (old_error - error) / error < s.tol:
                stop = "error_increase" if error > old_error else "tol"
                break
            old_error = error

        if s.step_norm == "none":  # as written, to keep the original fits
            step = s.eps_fc * (fc_emp - fc_sim) + s.eps_fs * (fs_emp - fs_sim)
        else:
            d_fs = fs_emp - fs_sim
            step = s.eps_fc * weights[0] * (fc_emp - fc_sim) + s.eps_fs * (
                weights[1] * sym(d_fs) + weights[2] * asym(d_fs)
            )
        C = C + np.where(mask, step, 0.0)
        C = model.normalize(np.where(mask & (C < 0), 0.0, C))

    # Observables of the returned C (the loop's last ones may lag one step)
    fc_sim, fs_sim = model.observables(C, tau_s)
    return FitResult(
        C=C,
        gec=model.friction(C),
        fc_sim=fc_sim,
        fs_sim=fs_sim,
        mask=mask,
        n_iter=it,
        stop=stop,
        tau_s=tau_s,
        step_weights=weights,
        metrics=fit_metrics(fc_emp, fs_emp, fc_sim, fs_sim),
        history={k: np.asarray(v) for k, v in history.items()},
        settings=s.to_dict(),
        jacobian=model.jacobian(C) if hasattr(model, "jacobian") else None,
        subject=targets.subject,
        model=_model_name(model),
        model_params=_model_params(model),
        runtime_s=time.time() - start,
    )


def _model_name(model):
    return getattr(model, "name", None) or type(model).__name__


def _model_params(model):
    return model.params() if hasattr(model, "params") else {}


def resolve_model(model, targets):
    """A model, or a function Targets -> model (e.g. per-subject node
    frequencies), as the model of these targets."""
    if hasattr(model, "observables"):
        return model
    if callable(model):
        return model(targets)
    raise TypeError(
        "model must have an observables(C, tau_s) method or be "
        "a function targets -> model"
    )


def initial_matrices(sc, n_regions, n_init=1, seed=0, subject=None):
    """The SC (one deterministic run) or ``n_init`` seeded random |randn|
    matrices (seed, subject name, initialisation index)."""
    if sc is not None:
        sc = np.asarray(sc, dtype=float)
        if sc.shape != (n_regions, n_regions):
            raise ValueError(f"SC is {sc.shape}, data have {n_regions} regions")
        return [sc]
    key = zlib.crc32((subject or "").encode())
    return [
        np.abs(
            np.random.default_rng([seed, key, k]).standard_normal(
                (n_regions, n_regions)
            )
        )
        for k in range(n_init)
    ]


def fit_subject(targets, model, sc=None, settings=None, **overrides):
    """The GEC of one subject: all initialisations (see initial_matrices),
    averaged. Returns None (with a warning) if every run failed."""
    s = _settings(settings, overrides)
    model = resolve_model(model, targets)
    start = time.time()
    inits = initial_matrices(sc, targets.n_regions, s.n_init, s.seed, targets.subject)
    runs = []
    for C0 in inits:
        try:
            runs.append(fit_gec(targets, model, C0, s))
        except FIT_ERRORS as err:
            warnings.warn(
                f"{targets.subject or 'fit'}: failed ({err})",
                RuntimeWarning,
                stacklevel=2,
            )
    if not runs:
        return None
    first = runs[0]
    if len(runs) > 1:
        C = np.mean([r.C for r in runs], axis=0)
        fc_sim = np.mean([r.fc_sim for r in runs], axis=0)
        fs_sim = np.mean([r.fs_sim for r in runs], axis=0)
        first = replace(
            first,
            C=C,
            gec=model.friction(C),
            fc_sim=fc_sim,
            fs_sim=fs_sim,
            jacobian=model.jacobian(C) if hasattr(model, "jacobian") else None,
            metrics=fit_metrics(targets.fc, targets.fs, fc_sim, fs_sim),
        )
    return replace(
        first, n_init=len(inits), n_success=len(runs), runtime_s=time.time() - start
    )


def _per_subject(value, n, name):
    """value for every subject: a list of n, or the same for all."""
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{len(value)} {name} for {n} subjects")
        return list(value)
    return [value] * n


def fit_subjects(
    targets, model, sc=None, settings=None, n_jobs=1, verbose=0, **overrides
):
    """GECs of every subject, in parallel (one process per subject, one BLAS
    thread each).

    model: a model, a function Targets -> model, or a list of either (one
    per subject); sc: None, one matrix for all, or a list. Returns a list of
    FitResult aligned with ``targets``, None where the fit failed."""
    targets = list(targets)
    s = _settings(settings, overrides)
    n = len(targets)
    models = _per_subject(model, n, "models")
    scs = _per_subject(sc, n, "SC matrices")
    jobs = (delayed(fit_subject)(t, m, c, s) for t, m, c in zip(targets, models, scs))
    if n_jobs == 1:
        fits = [fn(*a, **kw) for fn, a, kw in jobs]
    else:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            fits = Parallel(n_jobs=n_jobs, verbose=verbose)(jobs)
    failed = [
        t.subject or i for i, (t, f) in enumerate(zip(targets, fits)) if f is None
    ]
    if failed:
        warnings.warn(
            f"{len(failed)} of {n} fits failed: {failed}", RuntimeWarning, stacklevel=2
        )
    return fits


def fit_group(targets, model, sc=None, settings=None, **overrides):
    """One GEC fitted to the group-average targets (average_targets of a
    list, or a Targets already averaged)."""
    if not isinstance(targets, Targets):
        targets = average_targets(targets)
    return fit_subject(targets, model, sc, settings, **overrides)

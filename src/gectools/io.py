"""Saving and loading: one .npz per subject, written atomically."""

import json
import os
import zipfile
from pathlib import Path

import numpy as np


def save_npz(path, **arrays):
    """np.savez through a temporary file renamed at the end: a job killed
    while writing leaves no truncated .npz that would look finished."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
    return path


def load_npz(path):
    """dict of the arrays of a .npz; 0-d arrays come back as Python
    scalars."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files}


def is_complete(path):
    """The .npz exists and is readable (not truncated)."""
    path = Path(path)
    return path.exists() and zipfile.is_zipfile(path)


def _jsonable(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    return str(obj)


def to_json(obj):
    """JSON text of a dict, stored inside an .npz as a 0-d string array."""
    return np.array(json.dumps(obj, default=_jsonable))


def from_json(value):
    return json.loads(str(value))


def save_fits(fits, directory, names=None):
    """Save a list of FitResult, one ``<name>.npz`` each (name: the fit's
    subject, else its index). Failed fits (None) are skipped."""
    directory = Path(directory)
    paths = []
    for i, fit in enumerate(fits):
        if fit is None:
            continue
        name = names[i] if names is not None else (fit.subject or f"{i:04d}")
        paths.append(fit.save(directory / f"{name}.npz"))
    return paths


def load_fits(directory):
    """All FitResult .npz files of a folder, sorted by name."""
    from .fit import FitResult

    return [FitResult.load(p) for p in sorted(Path(directory).glob("*.npz"))]

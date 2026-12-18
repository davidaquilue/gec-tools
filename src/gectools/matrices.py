"""
Matrix vocabulary shared by every module: the decomposition of FS, edge
vectors and correlations.

FS is split into a symmetric and an antisymmetric part,

    FS_S = (FS + FS') / 2        FS_A = (FS - FS') / 2,

and only FS_A carries the direction of time. Edge vectors (what is compared
between two matrices):

    FC    upper triangle            (symmetric)
    FS    all off-diagonal entries  (asymmetric)
    FS_S  upper triangle of FS_S
    FS_A  upper triangle of FS_A    (antisymmetric: holds all of it)

Every function accepts a matrix (N, N) or a stack (..., N, N).
"""

import numpy as np

TARGETS = ("FC", "FS", "FS_S", "FS_A")


def sym(M):
    """Symmetric part (M + M') / 2."""
    return (M + np.swapaxes(M, -1, -2)) / 2


def asym(M):
    """Antisymmetric part (M - M') / 2."""
    return (M - np.swapaxes(M, -1, -2)) / 2


def decompose(fs):
    """(FS_S, FS_A) of a lagged covariance matrix (or stack)."""
    return sym(fs), asym(fs)


def triu(M):
    """Upper triangle without the diagonal, as a vector (..., N (N-1) / 2)."""
    i, j = np.triu_indices(M.shape[-1], k=1)
    return M[..., i, j]


def offdiag(M):
    """All off-diagonal entries, as a vector (..., N (N-1))."""
    return M[..., ~np.eye(M.shape[-1], dtype=bool)]


def cov2corr(S):
    """Correlation matrix of a covariance matrix."""
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def corr(a, b):
    """Pearson correlation of two vectors (NaN if one is constant)."""
    a = np.asarray(a, dtype=float) - np.mean(a)
    b = np.asarray(b, dtype=float) - np.mean(b)
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else np.nan


def corr_matrix(X, Y=None):
    """R[s, t] = corr(X_s, Y_t) between the rows of X and Y (default X)."""

    def unit(Z):
        Z = Z - Z.mean(axis=1, keepdims=True)
        return Z / np.linalg.norm(Z, axis=1, keepdims=True)

    Xu = unit(np.asarray(X, dtype=float))
    return Xu @ (Xu if Y is None else unit(np.asarray(Y, dtype=float))).T


def target_matrices(fc, fs):
    """dict target -> matrix (or stack): FC, FS, FS_S, FS_A."""
    return {"FC": fc, "FS": fs, "FS_S": sym(fs), "FS_A": asym(fs)}


def edge_vectors(fc, fs):
    """dict target -> edge vector (or stack of them): FC, FS, FS_S, FS_A."""
    return {
        "FC": triu(fc),
        "FS": offdiag(fs),
        "FS_S": triu(sym(fs)),
        "FS_A": triu(asym(fs)),
    }

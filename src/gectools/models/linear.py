"""
Linear GEC models, fitted through a coupling matrix C. Defaults correspond to typical
lab choices. FS is normalised by the zero-lag variances ("zerolag"), as the
empirical FS and neuronumba; fs_norm="lagged" (FS_ii = 1) reproduces the
original MATLAB GEC.

Langevin      dx/dt = -C x. C_ii = sum_j |C_ij| (row sum of the
              off-diagonal), C rescaled so that max(C) = max_c. |S| before
              the targets (use_abs), as the original MATLAB GEC.
NetworkMOU    dx/dt = -theta (I - gamma W) x. W >= 0, zero diagonal,
              spectral radius 1 (Nartallo-Kaluarachchi et al.). theta (1/s)
              is the mean decay rate over modes (targets.estimate_theta);
              any gamma < 1 is stable.
LinearHopf    Linearised Hopf (Stuart-Landau) oscillators, x and y per
              region: A = [[a I - L, -diag(w)], [diag(w), a I - L]], L the
              Laplacian of C, w = 2 pi f with one frequency per region
              (targets.peak_frequencies). Only x is observed.
              coupling_norm "max" (as neuronumba): zero diagonal,
              max(C) = max_c; "diag": normalised as Langevin, so max(C) is
              the largest row sum and the coupling is much weaker.
"""

import numpy as np

from .base import LinearSystem

COUPLING_NORMS = ("max", "diag")


class Langevin(LinearSystem):
    use_abs = True

    def __init__(self, max_c=0.2, sigma=0.05, use_abs=True, fs_norm=None):
        super().__init__(sigma, fs_norm)
        self.max_c = max_c
        self.use_abs = use_abs

    def normalize(self, C):
        """Only the off-diagonal couplings are fitted; the diagonal follows.

        Self-decay C_ii = sum_j |C_ij| makes C diagonally dominant, so by
        Gershgorin every eigenvalue of C has Re >= 0 and A = -C is stable
        whatever the signs or sizes of the fitted couplings. Dominance is
        only weak: an eigenvalue can reach 0 (e.g. two nodes coupled only to
        each other), leaving no stationary covariance.

        FC is unchanged by a global rescaling of C (only the time scale
        changes), so the scale is fixed: max(C) = max_c. That maximum is
        always a diagonal entry, so max_c is the self-decay rate (1/s) of
        the most coupled region, and it sets how fast FS decays with tau.
        """
        C = C * (1 - np.eye(len(C)))  # 0s in the diagonal
        C = C + np.diag(np.abs(C).sum(axis=1))
        return C / C.max() * self.max_c

    def jacobian(self, C):
        return -C


class NetworkMOU(LinearSystem):
    def __init__(self, theta=1.0, gamma=0.8, sigma=0.05, fs_norm=None):
        super().__init__(sigma, fs_norm)
        self.theta = theta
        self.gamma = gamma

    def normalize(self, C):
        """Only the shape of W is fitted; its scale is fixed to rho(W) = 1.

        The eigenvalues of A = -theta (I - gamma W) are -theta (1 - gamma l)
        with |l| <= 1, so every mode decays at a rate >= theta (1 - gamma):
        any gamma < 1 is stable, and gamma -> 1 takes the slowest mode to
        the edge of instability. As tr(W) = 0, theta is the mean decay rate.

        Fixing rho(W) is what makes gamma meaningful (otherwise it trades off
        with the scale of W). theta only sets the time scale: FC does not
        depend on it, FS does. A purely feedforward (acyclic) W has
        rho(W) = 0 and cannot be normalised.
        """
        C = C * (1 - np.eye(len(C)))
        return C / np.max(np.abs(np.linalg.eigvals(C)))

    def jacobian(self, C):
        return -self.friction(C)

    def friction(self, C):
        return self.theta * (np.eye(len(C)) - self.gamma * C)


class LinearHopf(LinearSystem):
    def __init__(
        self, freqs, a=-0.02, max_c=0.2, sigma=0.05, fs_norm=None, coupling_norm="max"
    ):
        super().__init__(sigma, fs_norm)
        if coupling_norm not in COUPLING_NORMS:
            raise ValueError(
                f"coupling_norm '{coupling_norm}' is not one of {COUPLING_NORMS}"
            )
        self.freqs = np.asarray(freqs, dtype=float).ravel()
        self.a = a
        self.max_c = max_c
        self.coupling_norm = coupling_norm

    @property
    def omega(self):
        return 2 * np.pi * self.freqs

    def normalize(self, C):
        """Only the off-diagonal couplings are fitted; this sets their scale.

        The diagonal does not matter: it cancels in the Laplacian L used by
        the jacobian, so damping comes from L and a < 0, not from here. With
        C >= 0 (the fitter clips negative couplings) every mode decays at
        rate >= -a if C is symmetric or all frequencies are equal, and in
        practice otherwise; negative couplings can make A unstable.

        Unlike Langevin, the scale is not redundant: a and the frequencies
        are in physical units, so max_c is the coupling strength relative to
        the distance to the bifurcation, and FC grows with it.
        "max" (as neuronumba's FitGEC, NormMethod.MAX): the largest single
        coupling is max_c, so the input per region grows with the network.
        "diag" (as Langevin): the largest row sum is max_c, a much weaker
        coupling.
        """
        if self.coupling_norm == "diag":
            return Langevin.normalize(self, C)
        C = C * (1 - np.eye(len(C)))
        return C / C.max() * self.max_c

    def jacobian(self, C):
        n = len(C)
        if self.freqs.size != n:
            raise ValueError(f"{self.freqs.size} frequencies for {n} regions")
        # Same as hopf_int.m: a I - diag(rowsum(C)) + C
        block = self.a * np.eye(n) - np.diag(C.sum(axis=1)) + C
        w = np.diag(self.omega)
        return np.block([[block, -w], [w, block]])

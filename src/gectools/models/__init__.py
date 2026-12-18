"""GEC models: the interface (base), the lab's linear models and wrappers
for your own models (see each module)."""

from .base import FS_NORMS, LinearSystem, Model, lagged_cov, stationary_cov
from .linear import COUPLING_NORMS, Langevin, LinearHopf, NetworkMOU
from .simulator import CallableModel, SimulatorModel, simulate_linear

MODELS = {"langevin": Langevin, "network_mou": NetworkMOU, "linear_hopf": LinearHopf}


def get_model(name, **params):
    """Model by name ("langevin", "network_mou", "linear_hopf"), e.g.
    from a config block."""
    if name not in MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    return MODELS[name](**params)


__all__ = [
    "COUPLING_NORMS",
    "FS_NORMS",
    "MODELS",
    "CallableModel",
    "Langevin",
    "LinearHopf",
    "LinearSystem",
    "Model",
    "NetworkMOU",
    "SimulatorModel",
    "get_model",
    "lagged_cov",
    "simulate_linear",
    "stationary_cov",
]

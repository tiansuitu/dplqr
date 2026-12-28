"""Case 6 in original row order. No model or optimizer dependencies."""

import hashlib

import numpy as np
from scipy.stats import norm


def seeds_for(master, n, replication, candidate=None):
    """Namespaced streams. Deliberately independent of specification and worker."""
    def seed(stream):
        key = f"case6/{master}/{n}/{replication}/{candidate}/{stream}"
        raw = hashlib.sha256(key.encode("ascii")).digest()
        # gen_mask in dqAux.py uses the legacy 32-bit NumPy seed API.
        return int.from_bytes(raw[:4 if stream == "mask" else 8], "big")

    if candidate is None:
        names = ("covariates", "errors", "split", "test_covariates", "test_errors")
    else:
        names = ("initialization", "mask", "minibatch", "dropout")
    return {name: seed(name) for name in names}


def nonlinear_truth(z):
    return 0.61 * (
        np.exp(
            z[:, 0] * (1 + z[:, 1] - np.pi * z[:, 2] * z[:, 3]) / 2
        ) * (z[:, 4] + 0.2)
        + z[:, 4] * (z[:, 3] - 0.3) / (np.abs(2 * z[:, 3] - 1) + 1)
        + 2 * np.sin(z[:, 4]) * np.abs(z[:, 4] * z[:, 5] - 0.6)
        + np.log(z[:, 5] + z[:, 6] * z[:, 7])
    )


def conditional_scale(x, z, specification):
    z_term = norm.cdf(np.mean(z - 1.0, axis=1))
    x_sum = x[:, 0] + x[:, 1]
    if specification == "original":
        return x_sum / 10.0 + z_term
    if specification == "strong":
        return x_sum / 2.0 + z_term
    raise ValueError("Unknown specification")


def generate_shared(n, seeds, config):
    """Draw once per (n, replication), including an independent test sample."""
    theta = np.asarray(config["theta_true"], dtype=np.float64)
    order = np.random.default_rng(seeds["split"]).permutation(n)
    cut = int(n * config["train_fraction"])
    shared = {
        "theta_true": theta,
        "train_idx": order[:cut],
        "validation_idx": order[cut:],
    }
    correlation = np.full((10, 10), 0.5)
    np.fill_diagonal(correlation, 1.0)
    for prefix, size in (("", n), ("test_", config["n_test"])):
        rng = np.random.default_rng(seeds[prefix + "covariates"])
        latent = rng.multivariate_normal(np.zeros(10), correlation, size=size, method="cholesky")
        u = 2 * norm.cdf(latent)
        x = np.column_stack((u[:, 8] > 1, u[:, 9]))
        z = u[:, :8].copy()
        errors = np.random.default_rng(seeds[prefix + "errors"]).standard_t(df=3, size=size)
        m = nonlinear_truth(z)
        linear = x @ theta
        arrays = {
            "obs_id": np.arange(size, dtype=np.int64),
            "X": x, "Z": z, "T": errors, "m_true": m,
            "linear_true": linear, "median_true": linear + m,
        }
        shared.update({prefix + key: value for key, value in arrays.items()})
    return shared


def generate_responses(shared, specification):
    """The only arrays that vary between the two specifications."""
    result = {}
    for prefix in ("", "test_"):
        sigma = conditional_scale(shared[prefix + "X"], shared[prefix + "Z"], specification)
        error = sigma * shared[prefix + "T"]
        result[prefix + "sigma"] = sigma
        result[prefix + "error"] = error
        result[prefix + "Y"] = shared[prefix + "median_true"] + error
    return result

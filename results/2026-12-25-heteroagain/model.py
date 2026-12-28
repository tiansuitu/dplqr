"""Small adapter around the repository's unchanged dqAux implementation."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
try:
    # dqNetSparse itself uses gen_mask, CustomizedLinear and LinearFunction.
    from dqAux import check_loss, checkLoss, dqNetSparse
finally:
    sys.path.pop(0)


def architecture(hp, config):
    return {
        "class": "dqNetSparse",
        "dim_lin": 2, "dim_nonpar": 8, "dim_output": 1,
        "nominal_depth": hp["depth"],
        "hidden_layers": hp["depth"] + 1,
        "width": hp["width"],
        "activation": "ReLU",
        "dropout": config["dropout"],
        "sparsity_ratio": config["sparsity_ratio"],
        "linear_bias": False, "nonlinear_bias": True,
        "dtype": "float32",
    }


def build_model(arch, seeds):
    """Build on CPU. Keep loading a checkpoint from disturbing the caller's RNGs."""
    numpy_state = np.random.get_state()
    try:
        np.random.seed(seeds["mask"])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seeds["initialization"])
            net = dqNetSparse(
                arch["dim_lin"], arch["dim_nonpar"], torch.zeros(1, arch["dim_lin"]),
                [arch["nominal_depth"], arch["width"]],
                sparseRatio=arch["sparsity_ratio"], bias=arch["nonlinear_bias"],
                dropout=arch["dropout"], activation=nn.ReLU,
            )
            # Undo the constructor's mandatory copy of the placeholder.
            net.linLinear.reset_parameters()
    finally:
        np.random.set_state(numpy_state)
    if len(net.nonparLinearList) + 1 != arch["hidden_layers"]:
        raise ValueError("Hidden layer count disagrees with checkpoint architecture")
    return net


def theta(net):
    return net.linLinear.weight.detach().flatten().cpu().tolist()


@torch.no_grad()
def clip_neural_weights(net):
    """W_k in the paper includes the bias column. Never project theta or masks."""
    for layer in (net.nonparLinear1, *net.nonparLinearList, net.nonparLinearEnd):
        layer.weight.clamp_(-1.0, 1.0)
        layer.bias.clamp_(-1.0, 1.0)


def transform_inputs(x, z, preprocessing, device):
    standardized = (np.asarray(z, dtype=np.float64) - preprocessing["z_mean"]) / preprocessing["z_scale"]
    return (
        torch.as_tensor(x, dtype=torch.float32, device=device),
        torch.as_tensor(standardized, dtype=torch.float32, device=device),
    )


@torch.no_grad()
def predict_components(net, x, z, preprocessing):
    """Accept raw NumPy covariates. Return independent one-dimensional arrays."""
    net.eval()
    xt, zt = transform_inputs(x, z, preprocessing, net.linLinear.weight.device)
    # The linear component has no intercept. This calls the original forward
    # for m without cancellation from subtracting two almost equal values.
    m = net(torch.zeros_like(xt), zt)
    linear = net.linLinear(xt)
    values = {"m_hat": m, "linear_hat": linear, "Y_hat": linear + m}
    return {key: value.flatten().cpu().numpy() for key, value in values.items()}

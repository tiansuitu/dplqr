"""Standalone inference. No training module, configuration file or dataset needed."""

import torch

from model import build_model, predict_components, theta

__all__ = ["load_model", "predict_components"]


def load_model(path, device="cpu"):
    """Return (evaluation-mode dqNetSparse, checkpoint) for either clipping stage."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    # Preserve the training dtype even in a caller that defaults to float64.
    net = build_model(checkpoint["architecture"], checkpoint["seeds"]).float()
    # Frozen mask parameters are part of the state dict and overwrite every
    # constructor draw, just as weights and biases do.
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    if theta(net) != checkpoint["theta_hat"]:
        raise ValueError("Checkpoint coefficient metadata disagrees with state_dict")
    return net.to(device).eval(), checkpoint

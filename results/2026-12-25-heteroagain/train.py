"""A fresh joint Adam fit for one hyperparameter tuple."""

import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from model import architecture, build_model, check_loss, checkLoss, theta, transform_inputs


@dataclass
class Split:
    train: tuple
    validation: tuple
    preprocessing: dict


def prepare_split(x, z, y, train_idx, validation_idx, device):
    """Accept original-sample arrays only. Fit Z preprocessing on training rows."""
    train_z = z[train_idx]
    scale = train_z.std(axis=0, ddof=0)
    preprocessing = {
        "x_transform": "identity",
        "z_mean": train_z.mean(axis=0).tolist(),
        "z_scale": np.where(scale > 0, scale, 1.0).tolist(),
    }

    def tensors(idx):
        xt, zt = transform_inputs(x[idx], z[idx], preprocessing, device)
        yt = torch.as_tensor(y[idx, None], dtype=torch.float32, device=device)
        return xt, zt, yt

    return Split(tensors(train_idx), tensors(validation_idx), preprocessing)


@torch.no_grad()
def epoch_metrics(net, split, epoch):
    """Full-split means at the same weights, with no dropout or tail-batch bias."""
    net.eval()
    x, z, y = split.train
    xv, zv, yv = split.validation
    train = check_loss(net(x, z), y, tau=0.5)
    validation = check_loss(net(xv, zv), yv, tau=0.5)
    values = torch.cat((train.view(1), validation.view(1), net.linLinear.weight.view(-1)))
    train_loss, val_loss, b1, b2 = values.cpu().tolist()
    if not all(map(math.isfinite, (train_loss, val_loss, b1, b2))):
        raise FloatingPointError(f"Nonfinite metrics at epoch {epoch}")
    return {
        "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
        "theta_1": b1, "theta_2": b2,
    }


def fit_candidate(split, hp, config, seeds, history):
    """Append metrics to history so even a failed attempt can report progress."""
    x, z, y = split.train
    arch = architecture(hp, config)
    net = build_model(arch, seeds).to(x.device)
    torch.manual_seed(seeds["dropout"])
    generator = torch.Generator(device=x.device).manual_seed(seeds["minibatch"])
    loss_fn = checkLoss(tau=0.5)
    adam = config["adam"]
    optimizer = torch.optim.Adam(
        (p for p in net.parameters() if p.requires_grad),
        lr=hp["learning_rate"], betas=tuple(adam["betas"]),
        eps=adam["eps"], weight_decay=adam["weight_decay"],
    )

    best_loss = math.inf
    stale = 0
    for epoch in range(1, hp["epochs"] + 1):
        net.train()
        order = torch.randperm(len(y), generator=generator, device=x.device)
        for idx in order.split(hp["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[idx], z[idx]), y[idx])
            loss.backward()
            optimizer.step()

        metrics = epoch_metrics(net, split, epoch)
        history.append(metrics)
        val = metrics["validation_loss"]
        # torchtuples 0.2.2 checkpoints exact ties but resets patience only
        # for a strict improvement. Epoch numbers in every output are one-based.
        stale = 0 if val < best_loss else stale + 1
        if val <= best_loss:
            best_loss = val
            best_epoch = epoch
            best_state = deepcopy(net.state_dict())
            best_optimizer = deepcopy(optimizer.state_dict())
        if stale >= hp["patience"]:
            break

    net.load_state_dict(best_state)
    optimizer.load_state_dict(best_optimizer)
    net.eval()
    return {
        "format_version": 1, "stage": "before_clipping", "is_final": False,
        "architecture": arch, "hyperparameters": hp, "seeds": seeds,
        "preprocessing": split.preprocessing, "theta_hat": theta(net),
        "state_dict": net.state_dict(),
        "mask_keys": [name for name in net.state_dict() if name.endswith(".mask")],
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_stage": "before_clipping",
        "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "epochs_completed": len(history), "patience_used": stale,
        "stopped_early": len(history) < hp["epochs"],
        "stop_reason": "patience" if stale >= hp["patience"] else "epoch_limit",
        "history": history,
    }

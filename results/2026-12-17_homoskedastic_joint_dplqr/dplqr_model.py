"""Full-sample adaptations of Zhong and Wang's dqAux.py."""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import gaussian_kde
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dqAux import CustomizedLinear, checkLoss, covNet, dqNetSparse


class JointDPLQR(dqNetSparse):
    def __init__(self, nodes, weight_bound, theta_bound, output_bound):
        # dqNetSparse builds the first hidden layer separately from nodes[0].
        super().__init__(1, 2, torch.empty(1, 1).uniform_(-1, 1), nodes,
                         sparseRatio=0.0, dropout=0.0)
        self.dropout = nn.Identity()
        self.weight_bound = weight_bound
        self.theta_bound = theta_bound
        self.nonparLinearEnd = nn.Sequential(
            self.nonparLinearEnd, nn.Hardtanh(-output_bound, output_bound)
        )

        # CustomizedLinear stores a frozen [output, input] mask. Row i reads
        # inputs i and (i + 1) mod width, identically in every hidden transition.
        eye = torch.eye(self.width)
        mask = eye + eye.roll(1, dims=1)
        for layer in self.nonparLinearList:
            layer.mask.copy_(mask)
        self.project()

    @torch.no_grad()
    def project(self):
        self.linLinear.weight.clamp_(-self.theta_bound, self.theta_bound)
        for layer in (self.nonparLinear1, *self.nonparLinearList, self.nonparLinearEnd[0]):
            layer.weight.clamp_(-self.weight_bound, self.weight_bound)
            layer.bias.clamp_(-self.weight_bound, self.weight_bound)
            if isinstance(layer, CustomizedLinear):
                layer.weight.mul_(layer.mask)


def seed_fit(seed):
    # The upstream constructor calls NumPy's legacy RNG before we set the masks.
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(net, inputs, target, criterion, batch_size, epochs, schedule):
    params = (p for p in net.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(params, lr=schedule[0][1])
    net.train()
    for epoch in range(epochs):
        optimizer.param_groups[0]["lr"] = next(
            rate for end, rate in schedule if epoch < end * epochs
        )
        order = torch.randperm(len(target), device=target.device)
        for idx in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = net(*(v[idx] for v in inputs))
            loss = criterion(prediction, target[idx])
            loss.backward()
            optimizer.step()
            if isinstance(net, JointDPLQR):
                net.project()
    net.eval()


def fit_restart(x, z, y, tau, nodes, seed, bounds, training):
    seed_fit(seed)
    net = JointDPLQR(nodes, **bounds).to(x.device)
    criterion = checkLoss(tau)
    train(net, (x, z), y, criterion, **training)
    with torch.no_grad():
        loss = criterion(net(x, z), y).item()
        theta = net.linLinear.weight.item()
    return net, loss, theta


def getSESingle(x, z, residuals, tau, nodes, seed, training):
    """Fit E[X | Z] separately. Only the residual vector comes from DPLQR."""
    seed_fit(seed)
    net = covNet(z.shape[1], nodes, logic=True, dropout=0.0).to(x.device)
    net.dropout = nn.Identity()
    train(net, (z,), x, nn.MSELoss(), **training)
    n = len(x)
    with torch.no_grad():
        phi_hat = net(z).cpu().numpy().reshape(n)
    V = x.cpu().numpy().reshape(n).astype(float) - phi_hat
    omega_hat = np.var(V, ddof=1)
    f_hat = gaussian_kde(residuals.reshape(n))([0.0])[0]
    if not (np.isfinite([omega_hat, f_hat]).all() and omega_hat > 0 and f_hat > 0):
        raise FloatingPointError(f"Invalid omega_hat={omega_hat}, f_hat={f_hat}")
    asymp_var_hat = tau * (1 - tau) / (f_hat**2 * omega_hat)
    se_hat = np.sqrt(asymp_var_hat / n)
    if not np.isfinite(se_hat) or se_hat <= 0:
        raise FloatingPointError(f"Invalid se_hat={se_hat}")
    return se_hat, f_hat, omega_hat, asymp_var_hat

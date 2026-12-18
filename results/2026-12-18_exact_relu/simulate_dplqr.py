"""Run joint DPLQR and save one resumable PyTorch checkpoint per replication."""

from pathlib import Path
from time import perf_counter

import torch
from torch import nn


SIZES = (500, 2000)
Q, EPOCHS, BATCH_SIZE = 200, 500, 128
TAU, LR, BASE_SEED = 0.5, 0.001, 20261218
OUTPUT = Path(__file__).resolve().parent / "outputs"


def generate(n, seed):
    rng = torch.Generator().manual_seed(seed)
    Z = torch.rand(n, 8, generator=rng)
    U = torch.empty(n, 2).uniform_(-0.15, 0.15, generator=rng)
    epsilon = 0.1 * torch.randn(n, 1, generator=rng)
    h = torch.relu(Z[:, ::2] - Z[:, 1::2])
    g = torch.relu(h[:, ::2] - h[:, 1::2])
    m0 = g[:, :1] - g[:, 1:]
    X = 0.15 + 0.7 * g + U
    Y = X[:, :1] - X[:, 1:] + m0 + epsilon
    return dict(X=X, Z=Z, Y=Y, U=U, m0=m0, epsilon=epsilon)


class DPLQR(nn.Module):
    def __init__(self):
        super().__init__()
        # No LQR warm start from demo.ipynb. Keep nn.Linear's random initialization.
        self.linear = nn.Linear(2, 1, bias=False)
        # Dense, unequal widths without masks or dropout. The default uniform
        # initialization matches dqAux.py's unmasked layers (bound 1/sqrt(fan_in)).
        self.nuisance = nn.Sequential(
            nn.Linear(8, 4), nn.ReLU(),
            nn.Linear(4, 2), nn.ReLU(),
            nn.Linear(2, 1),
        )

    def forward(self, X, Z):
        return self.linear(X) + self.nuisance(Z)


def check_loss(pred, target):
    errors = target - pred
    return torch.max(TAU * errors, (TAU - 1) * errors).mean()


def fit(X, Z, Y, seed):
    torch.manual_seed(seed)
    # As in demo.ipynb, standardize only Z, here using the full training sample.
    scale, mean = torch.std_mean(Z, dim=0, unbiased=False)
    Z = (Z - mean) / scale
    model = DPLQR()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    theta = torch.empty(EPOCHS, 2)
    loss = torch.empty(EPOCHS)

    # Direct PyTorch loop replaces torchtuples validation and early stopping.
    for epoch in range(EPOCHS):
        for idx in torch.randperm(len(Y)).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            check_loss(model(X[idx], Z[idx]), Y[idx]).backward()
            optimizer.step()

        # Row 0 records the end of epoch 1, after the last minibatch update.
        with torch.no_grad():
            theta[epoch] = model.linear.weight[0]
            loss[epoch] = check_loss(model(X, Z), Y)

    return dict(theta=theta, check_loss=loss, Z_mean=mean, Z_scale=scale,
                model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict())


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=True)
    start = perf_counter()
    for i, n in enumerate(SIZES):
        for rep in range(1, Q + 1):
            run = i * Q + rep
            path = OUTPUT / f"n{n}_rep{rep:03d}.pt"
            if path.is_file():
                continue
            data_seed = BASE_SEED + 2 * (run - 1)
            train_seed = data_seed + 1
            config = dict(n=n, rep=rep, sample_sizes=SIZES, Q=Q, epochs=EPOCHS,
                          batch_size=BATCH_SIZE, tau=TAU, lr=LR, layers=(8, 4, 2, 1),
                          base_seed=BASE_SEED, data_seed=data_seed, train_seed=train_seed,
                          torch_version=str(torch.__version__))
            data = generate(n, data_seed)
            result = fit(data["X"], data["Z"], data["Y"], train_seed)
            # Only a fully written checkpoint marks a replication as complete.
            tmp = path.with_suffix(".tmp")
            torch.save(dict(config=config, data=data, **result), tmp)
            tmp.replace(path)
            print(f"[{run}/{len(SIZES) * Q}] n={n} rep={rep} "
                  f"elapsed={perf_counter() - start:.1f}s", flush=True)
    print(f"Done in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()

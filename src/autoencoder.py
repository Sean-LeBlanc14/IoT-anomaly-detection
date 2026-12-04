"""Deep autoencoder from Meidan et al. 2018, trained on benign rows only."""

import numpy as np
import torch
from torch import nn

LAYERS = [115, 86, 57, 38, 28]  # 75/50/33/25% of input width, as in the paper


def _stack(dims):
    mods = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        mods.append(nn.Linear(a, b))
        if i < len(dims) - 2:  # no activation on the final layer of each half
            mods.append(nn.Tanh())
    return nn.Sequential(*mods)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(_stack(LAYERS), nn.Tanh(), _stack(LAYERS[::-1]))

    def forward(self, x):
        return self.net(x)


def fit(x: np.ndarray, epochs: int = 20, batch: int = 256, seed: int = 0) -> Autoencoder:
    # Fixed epoch count rather than early stopping on val, so val stays reserved
    # for the threshold and never shapes the model.
    torch.manual_seed(seed)
    model = Autoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    data = torch.from_numpy(x)
    for _ in range(epochs):
        for idx in torch.randperm(len(data)).split(batch):
            xb = data[idx]
            loss = nn.functional.mse_loss(model(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def score(model: Autoencoder, x: np.ndarray) -> np.ndarray:
    xb = torch.from_numpy(x)
    return ((model(xb) - xb) ** 2).mean(1).numpy()
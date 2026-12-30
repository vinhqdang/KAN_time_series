"""Minimal SPADE example: recover a non-linear instantaneous DAG.

Uses the model and training settings behind the headline benchmark of the paper
(CausalKANInstant, 400 epochs, lr 5e-3, grid size 8, lambda_g = 0.01).
Run from the repository root:  python examples/quickstart.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.cdkan.causal_kan import SPADE          # alias of CausalKANInstant
from src.synthetic import generate_instantaneous_anm


def fit_spade(X, seed=0, epochs=400, lambda_g=0.01, lr=5e-3, grid_size=8):
    """X: [n_samples, d]. Returns (S, model), where S[cause, effect] is the edge score."""
    torch.manual_seed(seed)
    X = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)
    x = torch.tensor(X, dtype=torch.float32)
    model = SPADE(x.shape[1], grid_size=grid_size)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rho, alpha = 1.0, 0.0                        # augmented Lagrangian state
    for epoch in range(epochs):
        opt.zero_grad()
        h = model.h()                            # acyclicity residual
        loss = ((model(x) - x) ** 2).mean() + lambda_g * model.group_lasso() \
            + alpha * h + 0.5 * rho * h * h
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if (epoch + 1) % 50 == 0:
            with torch.no_grad():
                hv = model.h().item()
            if hv > 1e-8:
                alpha += rho * hv
                rho = min(2 * rho, 1e10)
    return model.importance(x).numpy().T, model  # importance() is [effect, cause]


if __name__ == "__main__":
    X, A = generate_instantaneous_anm(n_samples=1500, n_nodes=10, seed=0)
    S, _ = fit_spade(X)
    off = ~np.eye(len(A), dtype=bool)
    print("edge scores [cause, effect]:\n", S.round(2))
    print("AUROC:", round(roc_auc_score(A[off], S[off]), 3))

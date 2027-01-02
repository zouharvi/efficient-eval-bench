import numpy as np

from efficient_eval_bench.methods import Budgets, Data, ModelScoresAtBudget, subset_scores
from efficient_eval_bench.methods.tiny_benchmarks import _binarize


def _fit_psn_irt(
    Y: np.ndarray,  # (models,items)
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 0.003,
    hidden: int = 64,
    embed: int = 128,
    seed: int = 0,
):
    """Fit PSN-IRT as the original train.py: same modules in the same creation order (same init for a seed),
    reshuffled every epoch. Linear(n, hidden) on a one-hot input is applied as a column lookup of its weight,
    which gives the same forward pass, gradients and weight decay without building one-hot vectors.

    Returns arrays a, b, c, d (each shape (n_items,)) and scalar mean_theta.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    n_models, n_items = Y.shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class _PSN(nn.Module):
        def __init__(self):
            super().__init__()
            self.student_in = nn.Linear(n_models, hidden)
            self.student_net = nn.Sequential(nn.ReLU(), nn.Linear(hidden, embed))
            self.student_ability_out = nn.Linear(embed, 1)
            self.item_in = nn.Linear(n_items, hidden)
            self.item_net = nn.Sequential(nn.ReLU(), nn.Linear(hidden, embed))
            self.item_param_out = nn.Linear(embed, 4)  # b, a, c_raw, d_raw

        def theta(self, model_idx):
            return self.student_ability_out(self.student_net(self.student_in.weight[:, model_idx].T + self.student_in.bias))

        def raw(self, item_idx):
            return self.item_param_out(self.item_net(self.item_in.weight[:, item_idx].T + self.item_in.bias))

        def forward(self, model_idx, item_idx):
            theta = self.theta(model_idx)
            raw = self.raw(item_idx)
            b = raw[:, 0:1]
            a = raw[:, 1:2]
            c = torch.sigmoid(raw[:, 2:3])
            d = torch.sigmoid(raw[:, 3:4])
            return c + (d - c) * torch.sigmoid(a * (theta - b))

    psn = _PSN().to(device)
    optimizer = torch.optim.Adam(psn.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCELoss()

    # triplets in the original IRTDataset order (model-major, missing entries skipped)
    rows, cols = np.where(~np.isnan(Y))
    rows_t = torch.tensor(rows, dtype=torch.long, device=device)
    cols_t = torch.tensor(cols, dtype=torch.long, device=device)
    labels_t = torch.tensor(Y[rows, cols].astype(np.float32), device=device)
    # a shuffled DataLoader over indices draws the same per-epoch permutations as the original's
    loader = torch.utils.data.DataLoader(range(len(rows)), batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        psn.train()
        for idx in loader:
            idx = idx.to(device)
            prob = psn(rows_t[idx], cols_t[idx]).squeeze()
            loss = criterion(prob, labels_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    psn.eval()
    a_parts, b_parts, c_parts, d_parts = [], [], [], []
    with torch.no_grad():
        for start in range(0, n_items, batch_size):
            raw = psn.raw(torch.arange(start, min(start + batch_size, n_items), dtype=torch.long, device=device))
            b_parts.append(raw[:, 0].cpu().numpy())
            a_parts.append(raw[:, 1].cpu().numpy())
            c_parts.append(torch.sigmoid(raw[:, 2]).cpu().numpy())
            d_parts.append(torch.sigmoid(raw[:, 3]).cpu().numpy())
        thetas = psn.theta(torch.arange(n_models, dtype=torch.long, device=device)).squeeze().cpu().numpy()

    return (
        np.concatenate(a_parts),
        np.concatenate(b_parts),
        np.concatenate(c_parts),
        np.concatenate(d_parts),
        float(np.mean(thetas)),
    )


def _fit_4pl_irt(Y: np.ndarray) -> tuple:
    """Fit 4PL IRT via MLE on Y"""
    from scipy.optimize import minimize

    n_models, n_items = Y.shape
    eps = 1e-8

    mean_p = np.clip(Y.mean(axis=0), eps, 1 - eps)
    x0 = np.concatenate(
        [
            np.ones(n_items),  # a
            -np.log(mean_p / (1 - mean_p)),  # b
            np.full(n_items, -3.0),  # raw_c
            np.full(n_items, 3.0),  # raw_d
            np.zeros(n_models),  # theta
        ]
    )

    def nll(x):
        a = x[:n_items]
        b = x[n_items : 2 * n_items]
        c = 1 / (1 + np.exp(-x[2 * n_items : 3 * n_items]))
        d = 1 / (1 + np.exp(-x[3 * n_items : 4 * n_items]))
        theta = x[4 * n_items :]
        logits = a[None, :] * (theta[:, None] - b[None, :])
        sig = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        P = np.clip(c[None, :] + (d - c)[None, :] * sig, eps, 1 - eps)
        return -(Y * np.log(P) + (1 - Y) * np.log(1 - P)).sum()

    res = minimize(nll, x0, method="L-BFGS-B", options={"maxiter": 500})
    x = res.x
    a = x[:n_items]
    b = x[n_items : 2 * n_items]
    c = 1 / (1 + np.exp(-x[2 * n_items : 3 * n_items]))
    d = 1 / (1 + np.exp(-x[3 * n_items : 4 * n_items]))
    theta = x[4 * n_items :]
    return a, b, c, d, float(theta.mean())


def _fisher_select(
    data: Data,
    models: list,
    n_items: int,
    n_models: int,
    budgets: Budgets,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    mean_theta: float,
) -> ModelScoresAtBudget:
    """Rank items by 4PL Fisher information and return scores."""
    a, b, c, d = a.astype(np.float64), b.astype(np.float64), c.astype(np.float64), d.astype(np.float64)
    P = c + (d - c) / (1.0 + np.exp(np.clip(-a * (mean_theta - b), -500, 500)))
    P = np.clip(P, 1e-6, 1 - 1e-6)
    # Eq. 4; (d - c) only enters squared, so fits in the symmetric d < c solution rank like d > c
    fisher = (a**2 * (P - c) ** 2 * (d - P) ** 2) / (np.maximum((d - c) ** 2, 1e-12) * P * (1 - P))
    order = np.argsort(-fisher, kind="stable")

    results: ModelScoresAtBudget = []
    for budget in budgets:
        k = max(1, min(budget // n_models, n_items))
        if k >= n_items:
            results.append({m: [item["scores"][m] for item in data] for m in models})
            continue
        selected = order[:k].tolist()
        results.append({m: subset_scores(data, m, selected) for m in models})
    return results


def _prepare_training_matrix(data: Data, models: list) -> tuple:
    """Build binarized matrix from scores_metrics."""
    metric = next(iter(data[0]["scores_metrics"][models[0]]))
    S = np.array([[item["scores_metrics"][m][metric] for m in models] for item in data])
    n_items, n_models = S.shape
    Y = _binarize(S)  # (n_items, n_models)
    return Y.T, n_items, n_models


def lost_in_benchmarks_budgets(data: Data, budgets: Budgets, method: str, seed: int = 0, **kwargs) -> ModelScoresAtBudget:
    models = list(data[0]["scores"].keys())
    Y, n_items, n_models = _prepare_training_matrix(data, models)
    if method == "psn":
        a, b, c, d, mean_theta = _fit_psn_irt(Y, seed=seed)
    elif method == "4pl_baseline":
        a, b, c, d, mean_theta = _fit_4pl_irt(Y)
    else:
        raise ValueError(f"Unknown method: {method!r}")
    return _fisher_select(data, models, n_items, n_models, budgets, a, b, c, d, mean_theta)

import argparse
import functools
import math
import multiprocessing
import os
from pathlib import Path

import numpy as np
import scipy.stats
import toml
import tqdm

import efficient_eval_bench.methods
import efficient_eval_bench.utils
from efficient_eval_bench.data import _DATA, shuffle_items
from efficient_eval_bench.methods import Data

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

# Canonical 5-family taxonomy of all 48 non-random methods
METHOD_FAMILIES: dict[str, list[str]] = {
    "IRT & Adaptive Testing": [
        "IRT Chatbots",
        "ATLAS (CAT)",
        "Fluid Benchmarking (CAT)",
        "Confident Rankings (Continuous CAT)",
        "Lost in Benchmarks (PSN-IRT)",
        "Lost in Benchmarks (4PL Baseline)",
        "Cost-Efficient Estimation (OED)",
        "Scaling Law IRT Recovery",
        "IQ Test for LLMs (Factor Analysis)",
    ],
    "Proxy Regression": [
        "SparseEval",
        "mRMR",
        "100 Instances",
        "Tailored Benchmarks",
        "Optimal Eval Efficiency",
    ],
    "Heuristic Filtering": [
        "Metric Variance",
        "Metric Average (difficulty)",
        "Metric Consistency",
        "SMART Filtering",
        "DiffUse",
        "Efficient Benchmarking (Greedy)",
    ],
    "Reweighted Coresets": [
        "Scales++",
        "Tiny Benchmarks (IRT)",
        "Tiny Benchmarks (clustering)",
        "Anchor Points",
        "Bias Bounded (Submodular)",
        "Neyman Allocation (proxy)",
        "Neyman Allocation (oracle)",
        "Neyman Allocation (proportional)",
        "Active Testing (LURE)",
        "Select Label Evaluate",
        "Misses the Mark (AIPW)",
        "HASE",
        "CollabEval",
        "FAQ",
    ],
    "Bandits & Arenas": [
        "UCB",
        "Weighted Sampling",
        "Weighted Sampling w/ Priors",
        "Weighted Sampling w/ Priors Corrected",
        "Thompson Sampling (APIs)",
        "SySRs Bandit",
        "Cost-Aware Gittins",
        "LLM-Selector",
        "SELECT-LLM",
        "Just Enough Data (GST)",
        "Valid Best Model (PULSE)",
        "Arena-Lite",
        "Adaptive-Arena",
        "Active Evaluation (Beat-the-Mean)",
    ],
}

# 4 proxy-metric usage roles for Section 4.3
PROXY_ROLES: dict[str, list[str]] = {
    "Uncorrected proxy regression": [
        "SparseEval",
        "mRMR",
        "100 Instances",
        "Tailored Benchmarks",
        "Optimal Eval Efficiency",
    ],
    "Debiased / reweighted proxy": [
        "Misses the Mark (AIPW)",
        "HASE",
        "Active Testing (LURE)",
        "Select Label Evaluate",
        "Neyman Allocation (proxy)",
        "Neyman Allocation (proportional)",
        "Bias Bounded (Submodular)",
        "Anchor Points",
        "Tiny Benchmarks (IRT)",
        "Tiny Benchmarks (clustering)",
        "FAQ",
    ],
    "Proxy selection only (unweighted)": [
        "Metric Variance",
        "Metric Average (difficulty)",
        "Metric Consistency",
        "SMART Filtering",
        "DiffUse",
        "Efficient Benchmarking (Greedy)",
    ],
    "No proxy metric": [
        "UCB",
        "Weighted Sampling",
        "Thompson Sampling (APIs)",
        "SySRs Bandit",
        "Cost-Aware Gittins",
        "Just Enough Data (GST)",
        "Valid Best Model (PULSE)",
        "Arena-Lite",
        "Adaptive-Arena",
        "CollabEval",
        "Scaling Law IRT Recovery",
    ],
}


def generate_calibration_bank_data(seed: int, n_train: int, n_target: int = 4, items: int = 500, metric_noise: float = 0.05) -> Data:
    """Generate 4 fixed target models plus (n_train - 4) historical calibration models from the same population.

    Uses separate RNG streams for target models+items vs historical models so the 4 target models'
    ground-truth scores, proxy scores, and item difficulties are identical across all n_train values.
    """
    rng_base = np.random.RandomState(seed)
    rng_hist = np.random.RandomState(seed + 10_000)
    rng_emb = np.random.RandomState(seed + 3_000)

    target_latent = np.clip(rng_base.normal(loc=0.70, scale=0.25, size=n_target), 0, 1)
    items_latent = rng_base.normal(loc=0, scale=1, size=items)
    noise_sd = float(np.mean(target_latent))

    extra = max(0, n_train - n_target)
    hist_latent = np.clip(rng_hist.normal(loc=0.70, scale=0.25, size=extra), 0, 1) if extra > 0 else np.array([])
    all_latent = np.concatenate([target_latent, hist_latent])

    latent_emb_dim = 8
    item_features = rng_emb.normal(size=(items, latent_emb_dim))
    item_features[:, 0] = items_latent
    W_emb = rng_emb.normal(size=(latent_emb_dim, 64))
    item_embs = item_features @ W_emb + rng_emb.normal(scale=0.05, size=(items, 64))
    item_embs /= np.maximum(np.linalg.norm(item_embs, axis=1, keepdims=True), 1e-12)

    data_out: Data = []
    for item_i, d_x in enumerate(items_latent):
        scores_dict = {}
        scores_metric_dict = {}

        # Target models (identical across n_train)
        for m_i in range(n_target):
            err = rng_base.normal(loc=0, scale=noise_sd)
            s = float(np.clip(target_latent[m_i] + d_x + err, 0, 1))
            sm = float(np.clip(s + rng_base.normal(loc=0, scale=metric_noise), 0, 1))
            name = f"model_{m_i + 1}"
            scores_dict[name] = s
            scores_metric_dict[name] = {"metric": sm}

        # Historical models (appended when n_train > n_target)
        for m_i in range(n_target, n_train):
            err = rng_hist.normal(loc=0, scale=noise_sd)
            s = float(np.clip(all_latent[m_i] + d_x + err, 0, 1))
            sm = float(np.clip(s + rng_hist.normal(loc=0, scale=metric_noise), 0, 1))
            name = f"model_{m_i + 1}"
            scores_dict[name] = s
            scores_metric_dict[name] = {"metric": sm}

        emb = item_embs[item_i].tolist()

        data_out.append(
            {
                "scores": scores_dict,
                "scores_metrics": scores_metric_dict,
                "cost": 1.0,
                "embedding": emb,
            }
        )
    return data_out


def _eval_41b_task(args):
    method_name, is_bandit, n_train, data_seed = args
    method_fn = efficient_eval_bench.methods.METHODS_BUDGETS[method_name]
    target_models = [f"model_{i + 1}" for i in range(4)]
    budgets_frac = np.linspace(0.1, 0.5, 5)

    # Bandits & arenas allocate evaluation queries directly among the 4 competing candidate models;
    # item-calibrating methods fit item parameters/clusters/regressors across all n_train models.
    eff_n = 4 if is_bandit else n_train
    data = generate_calibration_bank_data(seed=data_seed, n_train=eff_n, n_target=4)

    if isinstance(method_fn, functools.partial):
        n_seeds = min(3, int(method_fn.keywords.get("seeds") or 1))
    else:
        n_seeds = 1

    budgets = [int(b * len(data) * eff_n) for b in budgets_frac]
    seed_metrics: list[dict[str, float]] = []

    for s in range(n_seeds):
        data_cur = shuffle_items(data, seed=data_seed * 1000 + s)
        true_target = {m: [item["scores"][m] for item in data_cur] for m in target_models}
        outs = method_fn(data_cur, budgets, seed=s)
        for out_at_b in outs:
            sub_target = {m: out_at_b[m] for m in target_models}
            seed_metrics.append(efficient_eval_bench.utils.meta_evaluate_scores_subset(sub_target, true_target))

    avg_m = {}
    for k in ("corr_tau", "corr_wtau", "mae_model", "mae_item"):
        vals = [d[k] for d in seed_metrics if not math.isnan(d[k])]
        avg_m[k] = float(np.mean(vals)) if vals else float("nan")
    return (method_name, n_train, avg_m)


def compute_metric_correlations(n_seeds: int = 5) -> dict[str, dict[str, float]]:
    scens = ["base", "Metric noise 0.5", "Metric noise 1.0", "Metric noise 2.0"]
    rs: dict[str, list[float]] = {s: [] for s in scens}
    for seed in range(n_seeds):
        for sc in scens:
            data = _DATA[sc](seed=seed)
            models = list(data[0]["scores"].keys())
            y_true = np.array([item["scores"][m] for item in data for m in models], dtype=float)
            y_met = np.array([item["scores_metrics"][m]["metric"] for item in data for m in models], dtype=float)
            rs[sc].append(float(scipy.stats.pearsonr(y_true, y_met).statistic))
    return {sc: {"r": float(np.mean(vals))} for sc, vals in rs.items()}


def avg_group(results: dict, methods: list[str], scenario: str, metric: str) -> float:
    vals = [
        float(results[m][scenario][metric])
        for m in methods
        if m in results and scenario in results[m] and not math.isnan(float(results[m][scenario][metric]))
    ]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--data-seeds", type=int, default=5)
    parser.add_argument("--reuse-41b", action="store_true", help="Reuse existing 4.1B calibration results if present")
    args = parser.parse_args()

    # Check that all 47 non-random methods are covered exactly once
    all_assigned = [m for ms in METHOD_FAMILIES.values() for m in ms]
    all_methods = [m for m in efficient_eval_bench.methods.METHODS_BUDGETS if not m.startswith("Random")]
    assert set(all_assigned) == set(all_methods) and len(all_assigned) == len(all_methods), (
        f"Mismatch: {set(all_methods) ^ set(all_assigned)}"
    )

    with open("computed/01-results_all.toml", "r") as f:
        results = toml.load(f)

    # 1. Run 4.1B calibration-bank experiment (reusing cached per-method entries when --reuse-41b is set)
    prev_out = toml.load("computed/06-family_analyses.toml") if (args.reuse_41b and os.path.exists("computed/06-family_analyses.toml")) else None
    per_method_41b: dict[str, dict[str, dict[str, float]]] = (
        {m: dict(v) for m, v in prev_out["calibration_41b_method"].items()}
        if (prev_out and "calibration_41b_method" in prev_out)
        else {}
    )
    bandit_set = set(METHOD_FAMILIES["Bandits & Arenas"])
    n_trains = [4, 16, 64, 256]
    tasks = []
    for m in list(all_methods) + ["Random (uniform)"]:
        is_b = (m in bandit_set) or m.startswith("Random")
        for nt in n_trains:
            if str(nt) in per_method_41b.get(m, {}):
                continue
            for ds in range(args.data_seeds):
                tasks.append((m, is_b, nt, ds))

    if tasks:
        if args.workers > 0:
            with multiprocessing.Pool(args.workers, maxtasksperchild=20) as pool:
                raw_41b = list(tqdm.tqdm(pool.imap_unordered(_eval_41b_task, tasks), total=len(tasks), desc="4.1B calibration"))
        else:
            raw_41b = [_eval_41b_task(t) for t in tqdm.tqdm(tasks, desc="4.1B calibration")]

        grouped_41b: dict[tuple[str, int], list[dict[str, float]]] = {}
        for m, nt, d in raw_41b:
            grouped_41b.setdefault((m, nt), []).append(d)

        for (m, nt), ds in grouped_41b.items():
            per_method_41b.setdefault(m, {})[str(nt)] = {
                k: float(np.nanmean([x[k] for x in ds])) for k in ("corr_tau", "corr_wtau", "mae_model", "mae_item")
            }

    family_41b = {}
    for fam, ms in list(METHOD_FAMILIES.items()) + [("Random (uniform)", ["Random (uniform)"])]:
        family_41b[fam] = {}
        for nt in map(str, n_trains):
            family_41b[fam][nt] = {
                k: float(np.nanmean([per_method_41b[m][nt][k] for m in ms]))
                for k in ("corr_tau", "corr_wtau", "mae_model", "mae_item")
            }

    # 2. Compute family tables across scenarios from 01-results_all.toml
    scenarios_of_interest = [
        "base",
        "4 models",
        "64 models",
        "256 models",
        "Item heteroscedasticity 1",
        "Item heteroscedasticity 2",
        "Item heteroscedasticity 3",
        "Model heteroscedasticity 1",
        "Model heteroscedasticity 2",
        "Model heteroscedasticity 3",
        "Metric noise 0.5",
        "Metric noise 1.0",
        "Metric noise 2.0",
        "Annotator strict 2",
        "Annotator inconsistency 2",
        "Annotator replacement 2",
        "Multitask 2",
        "Multitask 4",
        "Multitask 8",
        "Multitask 16",
    ]

    irt_subgroups = {
        "IRT 1D": [
            "IRT Chatbots",
            "ATLAS (CAT)",
            "Fluid Benchmarking (CAT)",
            "Confident Rankings (Continuous CAT)",
            "Lost in Benchmarks (PSN-IRT)",
            "Lost in Benchmarks (4PL Baseline)",
            "Scaling Law IRT Recovery",
        ],
        "IRT Multi-D": [
            "Cost-Efficient Estimation (OED)",
            "IQ Test for LLMs (Factor Analysis)",
        ],
    }

    family_scenarios: dict[str, dict[str, dict[str, float]]] = {}
    for fam, ms in list(METHOD_FAMILIES.items()) + list(irt_subgroups.items()) + [("Random (uniform)", ["Random (uniform)"])]:
        family_scenarios[fam] = {}
        for sc in scenarios_of_interest:
            family_scenarios[fam][sc] = {
                k: avg_group(results, ms, sc, k) for k in ("corr_tau", "corr_wtau", "mae_model", "mae_item")
            }

    proxy_role_scenarios: dict[str, dict[str, dict[str, float]]] = {}
    for role, ms in list(PROXY_ROLES.items()) + [("Random (uniform)", ["Random (uniform)"])]:
        proxy_role_scenarios[role] = {}
        for sc in ["base", "Metric noise 0.5", "Metric noise 1.0", "Metric noise 2.0"]:
            proxy_role_scenarios[role][sc] = {
                k: avg_group(results, ms, sc, k) for k in ("corr_tau", "corr_wtau", "mae_model", "mae_item")
            }

    metric_corr = compute_metric_correlations(n_seeds=args.data_seeds)

    out = {
        "families": {k: {"count": len(v), "methods": v} for k, v in METHOD_FAMILIES.items()},
        "calibration_41b_family": family_41b,
        "calibration_41b_method": per_method_41b,
        "family_scenarios": family_scenarios,
        "proxy_role_scenarios": proxy_role_scenarios,
        "metric_correlation": metric_corr,
    }

    with open("computed/06-family_analyses.toml", "w") as f:
        toml.dump(out, f)
    with open("typst/assets/06-family_analyses.toml", "w") as f:
        toml.dump(out, f)
    print("Saved computed/06-family_analyses.toml and typst/assets/06-family_analyses.toml")


if __name__ == "__main__":
    main()

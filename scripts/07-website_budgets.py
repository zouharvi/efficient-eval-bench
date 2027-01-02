"""Evaluate per-budget results for the website's visualizations."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import math
import multiprocessing
import shutil
import sys

import numpy as np
import toml
import tqdm

import efficient_eval_bench.methods
import efficient_eval_bench.utils
from efficient_eval_bench.data import _DATA, shuffle_items

BUDGETS_FRAC = np.linspace(0.1, 0.5, 5)
METRICS = ["mae_item", "mae_model", "corr_tau", "corr_wtau"]


def _my_compute_method_with_data(x):
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)

    method_name, data_name, data_seed = x
    method_fn = efficient_eval_bench.methods.METHODS_BUDGETS[method_name]
    data = _DATA[data_name](seed=data_seed)
    budgets = [int(b * len(data) * len(data[0]["scores"])) for b in BUDGETS_FRAC]

    if isinstance(method_fn, functools.partial):
        n_seeds = method_fn.keywords.get("seeds") or 1
        assert isinstance(n_seeds, int), f"{n_seeds} is type {type(n_seeds)} but should be int"
    else:
        n_seeds = 1

    all_seed_results = []
    for s in range(n_seeds):
        data_cur = shuffle_items(data, seed=data_seed * 1000 + s)
        # meta-evaluate against the ground truth, which differs from the observed scores e.g. under annotator drift
        model_scores_all = {
            model: [item.get("scores_true", item["scores"])[model] for item in data_cur]
            for model in data_cur[0]["scores"]
        }
        model_scores_subset_at_budgets = method_fn(data_cur, budgets, seed=s)
        res_seed = [
            efficient_eval_bench.utils.meta_evaluate_scores_subset(model_scores_subset_at_budget, model_scores_all)
            for model_scores_subset_at_budget in model_scores_subset_at_budgets
        ]
        all_seed_results.append(res_seed)

    # Average finite meta-eval metrics across internal seeds for each budget
    results_local = []
    for b_idx in range(len(budgets)):
        b_dict = {}
        for key in METRICS:
            vals = [all_seed_results[s][b_idx][key] for s in range(n_seeds)]
            valid_vals = [v for v in vals if np.isfinite(v)]
            b_dict[key] = float(np.mean(valid_vals)) if valid_vals else float("nan")
        results_local.append(b_dict)

    return (method_name, data_name, data_seed, results_local)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-reuse",
        action="store_true",
        help="Don't reuse results from computed/07-results_budgets.toml even if it exists",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of workers for parallelization. 0 turns off parallelization.",
    )
    parser.add_argument(
        "--data-seeds",
        type=int,
        default=5,
        help="Number of data seeds to generate and average across.",
    )
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../")
    os.makedirs("computed", exist_ok=True)

    budgets = [round(float(b), 6) for b in BUDGETS_FRAC]

    prev = {}
    if os.path.exists("computed/07-results_budgets.toml") and not args.no_reuse:
        with open("computed/07-results_budgets.toml", "r") as f:
            loaded = toml.load(f)
        if loaded.get("budgets") == budgets:
            prev = loaded

    out: dict[str, object] = {"budgets": budgets}
    parallelization_queue = []
    for method_name in efficient_eval_bench.methods.METHODS_BUDGETS:
        prev_method = prev.get(method_name, {})
        method_out: dict[str, dict[str, list[float]]] = {}
        for data_name in _DATA:
            existing = prev_method.get(data_name) if isinstance(prev_method, dict) else None
            if (
                not args.no_reuse
                and isinstance(existing, dict)
                and all(isinstance(existing.get(m), list) and len(existing[m]) == len(budgets) for m in METRICS)
            ):
                method_out[data_name] = {m: [float(v) for v in existing[m]] for m in METRICS}
            else:
                method_out[data_name] = {}
                for data_seed in range(args.data_seeds):
                    parallelization_queue.append((method_name, data_name, data_seed))
        out[method_name] = method_out

    if parallelization_queue:
        if args.workers > 0:
            with multiprocessing.Pool(args.workers, maxtasksperchild=20) as pool:
                results = list(
                    tqdm.tqdm(
                        pool.imap_unordered(_my_compute_method_with_data, parallelization_queue),
                        total=len(parallelization_queue),
                    )
                )
        else:
            results = [_my_compute_method_with_data(task) for task in tqdm.tqdm(parallelization_queue)]

        grouped_results: dict[tuple[str, str], list[tuple[int, list[dict[str, float]]]]] = {}
        for method_name, data_name, data_seed, results_local in results:
            grouped_results.setdefault((method_name, data_name), []).append((data_seed, results_local))

        for (method_name, data_name), seed_runs in grouped_results.items():
            seed_runs.sort(key=lambda item: item[0])
            entry: dict[str, list[float]] = {}
            for metric in METRICS:
                metric_vals = []
                for b_idx in range(len(BUDGETS_FRAC)):
                    valid_vals = [
                        results_local[b_idx][metric]
                        for _, results_local in seed_runs
                        if np.isfinite(results_local[b_idx][metric])
                    ]
                    metric_vals.append(round(float(np.mean(valid_vals)), 5) if valid_vals else float("nan"))
                entry[metric] = metric_vals
            out[method_name][data_name] = entry  # type: ignore[index]

    random_results = out["Random (uniform)"]  # type: ignore[assignment]
    for data_name in _DATA:
        assert data_name in random_results, f"missing Random (uniform) baseline for {data_name}"  # type: ignore[operator]
        for metric in METRICS:
            vals = random_results[data_name][metric]  # type: ignore[index]
            assert len(vals) == len(budgets) and all(math.isfinite(v) for v in vals), (
                f"non-finite Random (uniform) baseline for {data_name} / {metric}: {vals}"
            )

    tmp_path = "computed/07-results_budgets.toml.tmp"
    out_path = "computed/07-results_budgets.toml"
    with open(tmp_path, "w") as f:
        toml.dump(out, f)
    os.replace(tmp_path, out_path)

    os.makedirs("website/computed", exist_ok=True)
    for filename in ("07-results_budgets.toml", "01-results_all.toml"):
        src = os.path.join("computed", filename)
        if os.path.exists(src):
            dst = os.path.join("website/computed", filename)
            dst_tmp = dst + ".tmp"
            shutil.copyfile(src, dst_tmp)
            os.replace(dst_tmp, dst)


if __name__ == "__main__":
    main()

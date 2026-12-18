import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import multiprocessing
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.stats
import toml
import tqdm

import efficient_eval_bench.methods
import efficient_eval_bench.utils
from efficient_eval_bench.data import _DATA, shuffle_items

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

SCENARIO = "base"
RANDOM_METHOD = "Random (uniform)"
BUDGETS_FRAC = np.linspace(0.1, 0.5, 5)

OBJECTIVES: list[tuple[str, bool]] = [
    ("corr_tau", True),
    ("corr_wtau", True),
    ("mae_model", False),
    ("mae_item", False),
]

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
    "Random (uniform)": [
        "Random (uniform)",
        "Random (nonsquare)",
    ],
}


def _bh_adjust(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.asarray(pvals, dtype=float)[order]
    q = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(v) for v in out]


def _run_one(task: tuple[str, int]) -> tuple[str, int, dict[str, float]]:
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)
    method_name, seed_idx = task
    method_fn = efficient_eval_bench.methods.METHODS_BUDGETS[method_name]
    data = _DATA[SCENARIO](seed=seed_idx)
    budgets = [int(b * len(data) * len(data[0]["scores"])) for b in BUDGETS_FRAC]

    data_cur = shuffle_items(data, seed=seed_idx * 1000)
    model_scores_all = {
        m: [item.get("scores_true", item["scores"])[m] for item in data_cur]
        for m in data_cur[0]["scores"]
    }

    outs = method_fn(data_cur, budgets, seed=seed_idx)
    res_budgets = [
        efficient_eval_bench.utils.meta_evaluate_scores_subset(out, model_scores_all)
        for out in outs
    ]

    avg_metrics: dict[str, float] = {}
    for key, _ in OBJECTIVES:
        vals = [r[key] for r in res_budgets if not np.isnan(r[key])]
        avg_metrics[key] = float(np.mean(vals)) if vals else float("nan")

    return (method_name, seed_idx, avg_metrics)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--reuse", action="store_true", help="Reuse cached per-method results from computed/08-stochasticity.toml")
    args = parser.parse_args()

    out_path = Path("computed/08-stochasticity.toml")
    prev_methods: dict[str, dict[str, dict[str, object]]] = {}
    if args.reuse and out_path.exists():
        prev = toml.load(out_path)
        if prev.get("n_seeds") == args.seeds and prev.get("scenario") == SCENARIO:
            prev_methods = prev.get("methods", {})

    method_names = list(efficient_eval_bench.methods.METHODS_BUDGETS.keys())
    methods_to_run = [m for m in method_names if m not in prev_methods]
    if methods_to_run and RANDOM_METHOD not in methods_to_run:
        methods_to_run.append(RANDOM_METHOD)

    tasks = [(m, s) for m in methods_to_run for s in range(args.seeds)]

    raw: dict[str, dict[str, list[float]]] = {
        m: {k: [float("nan")] * args.seeds for k, _ in OBJECTIVES}
        for m in methods_to_run
    }

    if tasks:
        if args.workers > 0:
            with multiprocessing.Pool(args.workers, maxtasksperchild=25) as pool:
                for method_name, seed_idx, avg_metrics in tqdm.tqdm(
                    pool.imap_unordered(_run_one, tasks), total=len(tasks)
                ):
                    for k, v in avg_metrics.items():
                        raw[method_name][k][seed_idx] = v
        else:
            for task in tqdm.tqdm(tasks):
                method_name, seed_idx, avg_metrics = _run_one(task)
                for k, v in avg_metrics.items():
                    raw[method_name][k][seed_idx] = v

    # Sanity check for NaNs
    for m in methods_to_run:
        for k, _ in OBJECTIVES:
            if any(np.isnan(v) for v in raw[m][k]):
                raise RuntimeError(f"Unexpected NaN for {m} on {k}: {raw[m][k]}")

    non_random = [m for m in method_names if m != RANDOM_METHOD]

    out_methods: dict[str, dict[str, dict[str, object]]] = {m: {} for m in method_names}
    out_summary: dict[str, object] = {"n_methods_tested": len(non_random)}

    for key, higher_is_better in OBJECTIVES:
        if RANDOM_METHOD in raw:
            r = np.asarray(raw[RANDOM_METHOD][key], dtype=float)
            r_mean = float(np.mean(r))
            r_std = float(np.std(r, ddof=1))
            r_points = [round(float(v), 5) for v in r]
        else:
            r_prev = prev_methods[RANDOM_METHOD][key]
            r = np.asarray(r_prev["points"], dtype=float)
            r_mean = float(r_prev["mean"])
            r_std = float(r_prev["std"])
            r_points = list(r_prev["points"])  # type: ignore

        out_methods[RANDOM_METHOD][key] = {
            "points": r_points,
            "mean": round(r_mean, 5),
            "std": round(r_std, 5),
            "pval": 1.0,
            "qval": 1.0,
            "status": "ref",
            "win_rate": 0.0,
            "loss_rate": 0.0,
        }

        pvals: list[float] = []
        mean_deltas: list[float] = []
        win_rates: list[float] = []
        loss_rates: list[float] = []
        m_points_map: dict[str, list[float]] = {}
        m_mean_map: dict[str, float] = {}
        m_std_map: dict[str, float] = {}

        for m in non_random:
            if m in raw:
                x = np.asarray(raw[m][key], dtype=float)
                deltas = (x - r) if higher_is_better else (r - x)
                if np.allclose(deltas, 0.0):
                    p = 1.0
                else:
                    p = float(
                        scipy.stats.wilcoxon(
                            deltas, zero_method="zsplit", alternative="two-sided"
                        ).pvalue
                    )
                md = float(np.mean(deltas))
                wr = float(np.mean(deltas > 1e-12))
                lr = float(np.mean(deltas < -1e-12))
                m_points_map[m] = [round(float(v), 5) for v in x]
                m_mean_map[m] = round(float(np.mean(x)), 5)
                m_std_map[m] = round(float(np.std(x, ddof=1)), 5)
            else:
                mp = prev_methods[m][key]
                p = float(mp["pval"])  # type: ignore
                m_mean = float(mp["mean"])  # type: ignore
                md = (m_mean - r_mean) if higher_is_better else (r_mean - m_mean)
                wr = float(mp["win_rate"])  # type: ignore
                lr = float(mp["loss_rate"])  # type: ignore
                m_points_map[m] = list(mp["points"])  # type: ignore
                m_mean_map[m] = m_mean
                m_std_map[m] = float(mp["std"])  # type: ignore

            pvals.append(p)
            mean_deltas.append(md)
            win_rates.append(wr)
            loss_rates.append(lr)

        qvals = _bh_adjust(pvals)

        n_better = 0
        n_tie = 0
        n_worse = 0
        for m, p, q, md, wr, lr in zip(
            non_random, pvals, qvals, mean_deltas, win_rates, loss_rates
        ):
            if q < 0.05 and md > 0:
                status = "better"
                n_better += 1
            elif q < 0.05 and md < 0:
                status = "worse"
                n_worse += 1
            else:
                status = "tie"
                n_tie += 1

            out_methods[m][key] = {
                "points": m_points_map[m],
                "mean": m_mean_map[m],
                "std": m_std_map[m],
                "pval": round(float(p), 6),
                "qval": round(float(q), 6),
                "status": status,
                "win_rate": round(float(wr), 4),
                "loss_rate": round(float(lr), 4),
            }

        out_summary[key] = {
            "n_better": n_better,
            "n_tie": n_tie,
            "n_worse": n_worse,
            "rand_mean": round(r_mean, 5),
            "rand_std": round(r_std, 5),
        }

    # Cross-objective summary counts
    better_all4 = [
        m
        for m in non_random
        if all(out_methods[m][k]["status"] == "better" for k, _ in OBJECTIVES)
    ]
    better_3plus_no_worse = [
        m
        for m in non_random
        if sum(out_methods[m][k]["status"] == "better" for k, _ in OBJECTIVES) >= 3
        and not any(out_methods[m][k]["status"] == "worse" for k, _ in OBJECTIVES)
    ]
    never_worse = [
        m
        for m in non_random
        if not any(out_methods[m][k]["status"] == "worse" for k, _ in OBJECTIVES)
    ]
    out_summary["n_better_all4"] = len(better_all4)
    out_summary["better_all4"] = better_all4
    out_summary["n_better_3plus_no_worse"] = len(better_3plus_no_worse)
    out_summary["n_never_worse"] = len(never_worse)

    # Family median across-seed std per objective
    family_std: dict[str, dict[str, float]] = {}
    for fam, members in METHOD_FAMILIES.items():
        present = [m for m in members if m in out_methods]
        family_std[fam] = {
            k: round(float(np.median([out_methods[m][k]["std"] for m in present])), 5)
            for k, _ in OBJECTIVES
        }

    # Sort order for Appendix D table:
    # primary: (#better - #worse), secondary: avg standardized gain over Random (uniform)
    def _sort_key(m: str) -> tuple[int, float]:
        if m == RANDOM_METHOD:
            return (0, 0.0)
        net = sum(
            1 if out_methods[m][k]["status"] == "better" else (-1 if out_methods[m][k]["status"] == "worse" else 0)
            for k, _ in OBJECTIVES
        )
        z_gains = []
        for k, higher_is_better in OBJECTIVES:
            r_mean = out_summary[k]["rand_mean"]
            r_std = max(1e-6, out_summary[k]["rand_std"])
            m_mean = out_methods[m][k]["mean"]
            delta = (m_mean - r_mean) if higher_is_better else (r_mean - m_mean)
            z_gains.append(delta / r_std)
        return (net, float(np.mean(z_gains)))

    method_order = sorted(method_names, key=_sort_key, reverse=True)

    payload = {
        "scenario": SCENARIO,
        "n_seeds": args.seeds,
        "alpha_fdr": 0.05,
        "method_order": method_order,
        "summary": out_summary,
        "family_median_std": family_std,
        "methods": out_methods,
    }

    os.makedirs("computed", exist_ok=True)
    os.makedirs("typst/assets", exist_ok=True)
    out_path = Path("computed/08-stochasticity.toml")
    with open(out_path, "w") as f:
        toml.dump(payload, f)
    shutil.copyfile(out_path, Path("typst/assets/08-stochasticity.toml"))

    print("\n=== Stochasticity Summary (Base, N =", args.seeds, "seeds, BH-FDR q < 0.05) ===")
    for k, _ in OBJECTIVES:
        s = out_summary[k]
        print(
            f"  {k:10s}: better={s['n_better']:2d}  tie={s['n_tie']:2d}  worse={s['n_worse']:2d}  "
            f"(Random mean={s['rand_mean']:.4f}, std={s['rand_std']:.4f})"
        )
    print(f"  Better on all 4 objectives ({len(better_all4)}): {better_all4}")
    print(f"  Better on >=3 & never worse ({len(better_3plus_no_worse)}): {better_3plus_no_worse}")
    print(f"  Never significantly worse ({len(never_worse)} / {len(non_random)})")
    print("\n=== Family Median Across-Seed Std ===")
    for fam, d in family_std.items():
        print(
            f"  {fam:24s}: tau={d['corr_tau']:.4f}  wtau={d['corr_wtau']:.4f}  "
            f"mae_model={d['mae_model']:.4f}  mae_item={d['mae_item']:.4f}"
        )
    print("\n=== Top 10 Methods by Net Significance ===")
    for m in method_order[:10]:
        st = " ".join(f"{k}:{out_methods[m][k]['status'][0].upper()}" for k, _ in OBJECTIVES)
        print(f"  {m:38s}  {st}")
    print("\n=== Bottom 8 Methods by Net Significance ===")
    for m in method_order[-8:]:
        st = " ".join(f"{k}:{out_methods[m][k]['status'][0].upper()}" for k, _ in OBJECTIVES)
        print(f"  {m:38s}  {st}")


if __name__ == "__main__":
    main()

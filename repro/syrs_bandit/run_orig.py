# original SySRs (Smart-SR), SR and SyUS from orig/bai_algs.py on the released score matrices, protocol of run_bai_experiments.py
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

from common_syrs import DATASETS, HERE, K_RUNS, N_PAIRED, WORK, budgets_for, load_matrix

sys.path.insert(0, str(HERE / "orig"))
sys.path.insert(0, str(HERE.parent))
import bai_algs
from bai_algs import _reallocate_budget_across_rounds, naive_baseline
from bai_algs import smart_successive_rejects_wo_replacement_no_budget_limit as smart_sr
from bai_algs import successive_rejects_wo_replacement_no_budget_limit as sr
from common import env_snapshot, write_json

# bai_algs.py:812,819 divide with where= and no out=; the warning is harmless only while every active arm has counts > 0
warnings.filterwarnings("ignore", message="'where' used without 'out'")


def schedule(n_items, n_arms, n_tasks):
    # bai_algs.py:767-776
    logbar = 0.5 + (1 / np.arange(2, n_arms + 1)).sum()
    phases = np.arange(1, n_arms)
    nk = np.ceil((n_items - n_arms) / logbar / (n_arms + 1 - phases)).astype(int)
    nk = np.r_[0, np.maximum.accumulate(nk)]
    nk, info = _reallocate_budget_across_rounds(n_items, nk, n_tasks, n_arms, verbose=False)
    return nk, int(info["total_budget_final"])


def smart_sr_recording(budget):
    # the first k calls to np.random.choice inside smart_sr are the per-run task sequences (bai_algs.py:781-784)
    seqs, saved = [], np.random.choice

    def rec(*a, **k):
        out = saved(*a, **k)
        if len(seqs) < K_RUNS and k.get("replace") is False:
            seqs.append(np.asarray(out))
        return out

    np.random.choice = rec
    try:
        arms = smart_sr(budget, k=K_RUNS, verbose=False)
    finally:
        np.random.choice = saved
    return np.asarray(arms), seqs


def run_dataset(ds):
    t0 = time.perf_counter()
    acc = load_matrix(ds)
    bai_algs.model_accuracies = acc
    n_models, n_q = acc.shape
    means = acc.mean(axis=1)
    budgets = budgets_for(n_models, n_q)
    assert len(budgets) == 7, f"{ds}: budget percentages collapse"
    out, rows = {}, []
    for f, b in budgets:
        # every algorithm reseeds random/np.random with 42 on entry, so datasets can run in separate processes
        arms, seqs = smart_sr_recording(b)
        arms_sr = np.asarray(sr(b, k=K_RUNS, verbose=False))
        arms_syus = np.asarray(naive_baseline(n_items=b, k=K_RUNS))
        nk, spent = schedule(b, n_models, n_q)
        key = f"{int(round(f * 100))}"
        out[f"syrs_{key}"], out[f"sr_{key}"], out[f"syus_{key}"], out[f"nk_{key}"] = arms, arms_sr, arms_syus, nk
        out[f"seq_{key}"] = np.stack(seqs[:N_PAIRED])
        rows.append({"pct": key, "budget": b, "spent_schedule": spent,
                     "acc_syrs": float((arms == 0).mean()), "acc_sr": float((arms_sr == 0).mean()), "acc_syus": float((arms_syus == 0).mean())})
    np.savez_compressed(WORK / f"orig_{ds}.npz", **out)
    res = {"n_models": n_models, "n_questions": n_q, "true_best_arm": int(np.argmax(means)),
           "top2_gap": float(np.sort(means)[-1] - np.sort(means)[-2]), "rows": rows, "seconds": time.perf_counter() - t0}
    print(f"orig {ds}: {n_models}x{n_q} " + " ".join(f"{r['pct']}%={r['acc_syrs']:.3f}" for r in rows) + f" ({res['seconds']:.0f}s)", flush=True)
    return ds, res


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    size = {ds: int(np.prod(load_matrix(ds).shape)) for ds in DATASETS}
    with Pool(int(os.environ.get("SYRS_WORKERS", 8))) as pool:
        summary = dict(pool.imap_unordered(run_dataset, sorted(DATASETS, key=lambda d: -size[d])))
    summary = {ds: summary[ds] for ds in DATASETS}
    write_json(WORK / "orig.json", {"k_runs": K_RUNS, "datasets": summary, "env": env_snapshot(HERE)})

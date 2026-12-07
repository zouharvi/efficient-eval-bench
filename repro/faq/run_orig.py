# original FAQ (faq_final.py) and uniform baseline (baselines_all.py); their trial() functions are executed verbatim except the return line
import ast
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ORIG = HERE / "orig"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

cfg = json.loads((WORK / "config.json").read_text())
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("THREADS", "8")))


def load_trial(fname, old, new):
    src = (ORIG / fname).read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "trial")
    fn_src = ast.get_source_segment(src, fn)
    assert fn_src.count(old) == 1, (fname, old)
    ns = {"torch": torch, "np": np, "sys": sys, "ALPHA": 0.05, "tqdm": lambda it, **k: it}
    exec("from torch.nn.functional import sigmoid\nfrom scipy.stats import norm", ns)
    exec(fn_src.replace(old, new), ns)
    return ns["trial"]


faq_trial = load_trial(
    "faq_final.py", "outputs = [mean_width, coverage]",
    "outputs = [mean_width, coverage, thetahats_T.flatten().cpu().numpy(), lb.flatten().cpu().numpy(), ub.flatten().cpu().numpy()]")
unif_trial = load_trial(
    "baselines_all.py", "outputs_f1, outputs_f2 = [N_labels, mean_width_f1, coverage_f1], [N_labels, mean_width_f2, coverage_f2]",
    "outputs_f1, outputs_f2 = [N_labels, mean_width_f1, coverage_f1, thetahats_f1.flatten().cpu().numpy(), lb_f1.flatten().cpu().numpy(), ub_f1.flatten().cpu().numpy()], None")

best = pd.read_csv(ORIG / "logs" / "val" / "best_settings.csv")


def load_factor(path):
    # saved as cuda nn.Parameter (factor_models_final.py:63); detached, otherwise the in-place updates in trial() build an autograd graph
    return torch.load(path, map_location=device, weights_only=True).detach().float()


out = {"device": device, "datasets": {}}
for ds in ["mmlu-pro", "bbh+gpqa+ifeval+math+musr"]:
    z = np.load(WORK / f"{ds}.npz")
    items, test = z["items"], z["test"]
    # on a GPU every new model is run (as in the paper); on CPU only the test subset shared with our side
    rows = np.arange(z["M2"].shape[0]) if device == "cuda" and not cfg["smoke"] else test
    M2 = torch.tensor(z["M2"][rows][:, items], device=device)
    U = load_factor(ORIG / "factor_models" / "final" / ds / "U_nfobs=None_p=1.0.pt")
    V = load_factor(ORIG / "factor_models" / "final" / ds / "V_nfobs=None_p=1.0.pt")[items]
    MU0, SIGMA0 = U.mean(axis=0), torch.cov(U.T)
    PHATS = torch.tensor(z["M1"][:, items].mean(axis=0), device=device)
    N_NEW, N_Q = M2.shape
    res = {"rows": rows.tolist(), "test_in_rows": np.searchsorted(rows, test).tolist(), "budgets": {}}
    for bp in cfg["budget_props"]:
        N_B = int(N_Q * bp)
        hp = best.query(f"dataset == '{ds}' and mcar_obs_prob == 1.0 and prop_budget == {bp}")
        assert len(hp) == 1, (ds, bp)
        beta0, rho, gamma, tau = hp[["beta0", "rho", "gamma", "tau"]].values.flatten()
        r = {"N_B": N_B, "hparams": dict(beta0=beta0, rho=rho, gamma=gamma, tau=tau), "faq": [], "unif": []}
        for seed in cfg["seeds"]:
            t0 = time.perf_counter()
            w, c, th, lb, ub = faq_trial(M2, V, MU0, SIGMA0, N_NEW, N_Q, N_B, beta0, rho, gamma, tau, int(seed), device, 0)
            t1 = time.perf_counter()
            (n_lab, uw, uc, uth, ulb, uub), _ = unif_trial(M2, PHATS, N_NEW, N_Q, N_B, "unif", np.nan, int(seed), device, 0)
            r["faq"].append({"seed": int(seed), "mean_width": w, "coverage": c, "theta": th.tolist(), "lb": lb.tolist(), "ub": ub.tolist(), "seconds": t1 - t0})
            r["unif"].append({"seed": int(seed), "mean_width": uw, "coverage": uc, "n_labels": n_lab, "theta": uth.tolist()})
            print(f"orig {ds} budget={bp} seed={seed}: faq width={w:.5f} cov={c:.4f} ({t1 - t0:.0f}s), unif width={uw:.5f} cov={uc:.4f}", flush=True)
        res["budgets"][str(bp)] = r
    res["mu"] = M2.mean(dim=1).cpu().numpy().tolist()
    out["datasets"][ds] = res

out["env"] = env_snapshot(HERE)
write_json(WORK / "orig.json", out)

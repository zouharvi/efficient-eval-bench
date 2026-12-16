import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import json
import math
import multiprocessing
import pathlib
import shutil
import sys
import time
import warnings

import datasets
import numpy as np
import pandas as pd
import scipy.optimize
import scipy.special
import scipy.stats
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import subset2evaluate.utils as s2e_u
import toml

import efficient_eval_bench.methods
import efficient_eval_bench.utils
from efficient_eval_bench.data import _DATA, shuffle_items
from efficient_eval_bench.methods import Data

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.chdir(ROOT)

U_DIR = pathlib.Path("/home/vilda/eval-skipper/data/unified")
RAW_DIR = pathlib.Path("/home/vilda/eval-skipper/data/raw")

BUDGETS_FRAC = np.linspace(0.1, 0.5, 5)
OBJECTIVES = ("corr_tau", "corr_wtau", "mae_model", "mae_item")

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
        "Neyman Allocation (proportional)",
        "Active Testing (LURE)",
        "Select Label Evaluate",
        "Misses the Mark (AIPW)",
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

EVAL_METHODS = [
    m for m in efficient_eval_bench.methods.METHODS_BUDGETS.keys()
    if "oracle" not in m.lower() and m != "Random (nonsquare)"
]


# ---------------------------------------------------------------------------
# 1. Core Diagnostic Estimators
# ---------------------------------------------------------------------------

def _log_ndtr_and_mills(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lp = scipy.special.log_ndtr(u)
    log_phi = -0.5 * np.log(2.0 * np.pi) - 0.5 * (u**2)
    mills = np.exp(np.clip(log_phi - lp, -50.0, 50.0))
    return lp, mills


def fit_eq1_hetero(V: np.ndarray, is_binary: bool, max_items_mle: int = 1500) -> dict[str, float]:
    """Jointly fit Equation 1 latent scores and heteroscedasticity (gamma_model, gamma_item)."""
    M_raw, N_raw = V.shape
    if N_raw > max_items_mle:
        idx = np.linspace(0, N_raw - 1, max_items_mle, dtype=int)
        V_sub = V[:, idx]
    else:
        V_sub = V

    row_ok = np.sum(np.isfinite(V_sub), axis=1) >= 3
    col_ok = np.sum(np.isfinite(V_sub), axis=0) >= 3
    V_use = V_sub[np.ix_(row_ok, col_ok)]
    M, N = V_use.shape
    if M < 4 or N < 10:
        return {"gamma_model": 0.0, "gamma_item": 0.0}

    mask = np.isfinite(V_use)
    eps_b = 1e-4
    is_zero = mask & (V_use <= eps_b)
    is_one = mask & (V_use >= 1.0 - eps_b)
    is_mid = mask & (~is_zero) & (~is_one)
    Vc = np.where(mask, V_use, float(np.nanmean(V_use)))

    if is_binary:
        p_m = np.clip(np.nanmean(Vc, axis=1), 0.02, 0.98)
        p_x = np.clip(np.nanmean(Vc, axis=0), 0.02, 0.98)
        a0 = scipy.special.ndtri(p_m)
        b0 = scipy.special.ndtri(p_x) - np.mean(scipy.special.ndtri(p_x))

        def nll_bin(x):
            al = x[:M]
            be_raw = x[M : M + N]
            be = be_raw - np.mean(be_raw)
            gm = float(x[M + N])
            gi = float(x[M + N + 1])

            al_m = np.mean(al)
            al_sd = np.sqrt(np.mean((al - al_m) ** 2) + 1e-6)
            zm = (al - al_m) / al_sd
            be_sd = np.sqrt(np.mean(be**2) + 1e-6)
            zd = be / be_sd

            e_gm = np.exp(np.clip(gm * zm, -8.0, 8.0))
            mm = e_gm / np.mean(e_gm)
            e_gi = np.exp(np.clip(-gi * zd, -8.0, 8.0))
            im = e_gi / np.mean(e_gi)

            sig = np.maximum(1e-3, mm[:, None] * im[None, :])
            mu = al[:, None] + be[None, :]

            d_mu = np.zeros((M, N), dtype=float)
            d_lsig = np.zeros((M, N), dtype=float)
            ll = 0.0
            if np.any(is_one):
                u1 = mu[is_one] / sig[is_one]
                lp1, m1 = _log_ndtr_and_mills(u1)
                ll += lp1.sum()
                d_mu[is_one] = -m1 / sig[is_one]
                d_lsig[is_one] = m1 * u1
            if np.any(is_zero):
                u0 = -mu[is_zero] / sig[is_zero]
                lp0, m0 = _log_ndtr_and_mills(u0)
                ll += lp0.sum()
                d_mu[is_zero] = m0 / sig[is_zero]
                d_lsig[is_zero] = m0 * u0

            g_ls_m = d_lsig.sum(axis=1)
            g_ls_x = d_lsig.sum(axis=0)
            g_gm = float(np.sum(g_ls_m * (zm - float(np.sum(zm * mm) / M))))
            g_gi = float(np.sum(g_ls_x * (-zd + float(np.sum(zd * im) / N))))

            g_zm = gm * (g_ls_m - (g_ls_m.sum() / M) * mm)
            g_al_from_zm = (g_zm - np.mean(g_zm) - zm * np.mean(g_zm * zm)) / al_sd
            g_zd = -gi * (g_ls_x - (g_ls_x.sum() / N) * im)
            g_be_from_zd = (g_zd - np.mean(g_zd) - zd * np.mean(g_zd * zd)) / be_sd

            g_al = d_mu.sum(axis=1) + g_al_from_zm
            g_be_raw = d_mu.sum(axis=0) + g_be_from_zd
            g_be_raw -= np.mean(g_be_raw)

            reg_ab = 0.02
            reg_gm = max(0.5, 0.015 * N * (16.0 / max(4, M)))
            reg_gi = max(0.5, 0.01 * N)
            nll = -ll + 0.5 * reg_ab * (np.sum(al**2) + np.sum(be_raw**2)) + 0.5 * (reg_gm * gm**2 + reg_gi * gi**2)
            g_al += reg_ab * al
            g_be_raw += reg_ab * be_raw
            g_gm += reg_gm * gm
            g_gi += reg_gi * gi
            return float(nll), np.concatenate([g_al, g_be_raw, [g_gm, g_gi]])

        x0 = np.concatenate([a0, b0, [0.0, 0.0]])
        bounds = [(-5.0, 5.0)] * M + [(-5.0, 5.0)] * N + [(-4.0, 4.0), (-4.0, 4.0)]
        res = scipy.optimize.minimize(nll_bin, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
        return {"gamma_model": float(res.x[M + N]), "gamma_item": float(res.x[M + N + 1])}

    th0 = np.clip(np.nanmean(Vc, axis=1), 0.05, 0.95)
    dx0 = np.clip(np.nanmean(Vc, axis=0) - np.mean(th0), -1.5, 1.5)
    ls0 = np.log(max(0.06, float(np.nanstd(Vc - th0[:, None] - dx0[None, :]))))

    def nll_cont(x):
        th = x[:M]
        dx_raw = x[M : M + N]
        dx = dx_raw - np.mean(dx_raw)
        s0 = float(np.exp(x[M + N]))
        gm = float(x[M + N + 1])
        gi = float(x[M + N + 2])

        th_m = np.mean(th)
        th_sd = np.sqrt(np.mean((th - th_m) ** 2) + 1e-6)
        zm = (th - th_m) / th_sd
        dx_sd = np.sqrt(np.mean(dx**2) + 1e-6)
        zd = dx / dx_sd

        e_gm = np.exp(np.clip(gm * zm, -8.0, 8.0))
        mm = e_gm / np.mean(e_gm)
        e_gi = np.exp(np.clip(-gi * zd, -8.0, 8.0))
        im = e_gi / np.mean(e_gi)

        sig = np.maximum(1e-3, s0 * mm[:, None] * im[None, :])
        mu = th[:, None] + dx[None, :]

        d_mu = np.zeros((M, N), dtype=float)
        d_lsig = np.zeros((M, N), dtype=float)
        ll = 0.0
        if np.any(is_mid):
            r = (V_use[is_mid] - mu[is_mid]) / sig[is_mid]
            ll += (-0.5 * np.log(2.0 * np.pi) - np.log(sig[is_mid]) - 0.5 * (r**2)).sum()
            d_mu[is_mid] = -r / sig[is_mid]
            d_lsig[is_mid] = 1.0 - (r**2)
        if np.any(is_zero):
            uz = (0.0 - mu[is_zero]) / sig[is_zero]
            lpz, mz = _log_ndtr_and_mills(uz)
            ll += lpz.sum()
            d_mu[is_zero] = mz / sig[is_zero]
            d_lsig[is_zero] = mz * uz
        if np.any(is_one):
            uo = (mu[is_one] - 1.0) / sig[is_one]
            lpo, mo = _log_ndtr_and_mills(uo)
            ll += lpo.sum()
            d_mu[is_one] = -mo / sig[is_one]
            d_lsig[is_one] = mo * uo

        g_ls_m = d_lsig.sum(axis=1)
        g_ls_x = d_lsig.sum(axis=0)
        g_ls0 = float(d_lsig.sum())
        g_gm = float(np.sum(g_ls_m * (zm - float(np.sum(zm * mm) / M))))
        g_gi = float(np.sum(g_ls_x * (-zd + float(np.sum(zd * im) / N))))

        g_zm = gm * (g_ls_m - (g_ls_m.sum() / M) * mm)
        g_th_from_zm = (g_zm - np.mean(g_zm) - zm * np.mean(g_zm * zm)) / th_sd
        g_zd = -gi * (g_ls_x - (g_ls_x.sum() / N) * im)
        g_dx_from_zd = (g_zd - np.mean(g_zd) - zd * np.mean(g_zd * zd)) / dx_sd

        g_th = d_mu.sum(axis=1) + g_th_from_zm
        g_be_raw = d_mu.sum(axis=0) + g_dx_from_zd
        g_be_raw -= np.mean(g_be_raw)

        reg_dx = 0.05
        reg_gm = 0.5 * N if M < 6 else max(0.5, 0.015 * N * (16.0 / max(6, M)))
        reg_gi = max(0.5, 0.005 * N)
        nll = -ll + 0.5 * reg_dx * np.sum(dx_raw**2) + 0.5 * (reg_gm * gm**2 + reg_gi * gi**2)
        g_be_raw += reg_dx * dx_raw
        g_gm += reg_gm * gm
        g_gi += reg_gi * gi
        return float(nll), np.concatenate([g_th, g_be_raw, [g_ls0, g_gm, g_gi]])

    x0 = np.concatenate([th0, dx0, [ls0, 0.0, 0.0]])
    bounds = [(0.01, 0.99)] * M + [(-2.5, 2.5)] * N + [(-3.5, 0.5), (-4.0, 4.0), (-4.0, 4.0)]
    res = scipy.optimize.minimize(nll_cont, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
    return {"gamma_model": float(res.x[M + N + 1]), "gamma_item": float(res.x[M + N + 2])}


def compute_multidim_bcv(
    V: np.ndarray,
    max_items_bcv: int = 1500,
    k_row: int = 4,
    k_col: int = 4,
    max_rank: int = 12,
    n_rep: int = 6,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Owen & Perry (2009) Bi-Cross-Validation comparing 1D model skill vs K-dimensional skill."""
    if V.shape[1] > max_items_bcv:
        idx = np.linspace(0, V.shape[1] - 1, max_items_bcv, dtype=int)
        V = V[:, idx]

    row_ok = np.sum(np.isfinite(V), axis=1) >= 3
    col_ok = np.sum(np.isfinite(V), axis=0) >= 3
    V = V[np.ix_(row_ok, col_ok)]
    M, N = V.shape
    if M < 4 or N < 10:
        return 0.0, 0.0, 0.0

    mask = np.isfinite(V)
    if not np.all(mask):
        rm = np.nanmean(V, axis=1, keepdims=True)
        cm = np.nanmean(V, axis=0, keepdims=True)
        gm = float(np.nanmean(V))
        rm = np.where(np.isfinite(rm), rm, gm)
        cm = np.where(np.isfinite(cm), cm, gm)
        Vc = np.where(mask, V, np.clip(rm + cm - gm, 0.0, 1.0))
    else:
        Vc = V.copy()

    kr = min(k_row, M // 2) if M >= 6 else 2
    kc = min(k_col, N // 2)
    rmax = min(max_rank, M - M // kr - 1, N - N // kc - 1)
    if rmax < 1:
        return 0.0, 0.0, 0.0

    rng = np.random.default_rng(seed)
    sse_0 = 0.0
    sse_add = 0.0
    sse_2pl = 0.0
    sse_svd = np.zeros(rmax, dtype=float)
    sse_ext = np.zeros(rmax, dtype=float)

    for _ in range(n_rep):
        r_folds = np.array_split(rng.permutation(M), kr)
        c_folds = np.array_split(rng.permutation(N), kc)

        for rf in r_folds:
            r_tr = np.setdiff1d(np.arange(M), rf)
            for cf in c_folds:
                c_tr = np.setdiff1d(np.arange(N), cf)
                m22 = mask[np.ix_(rf, cf)]
                if not np.any(m22):
                    continue

                V11 = Vc[np.ix_(r_tr, c_tr)]
                V12 = Vc[np.ix_(r_tr, cf)]
                V21 = Vc[np.ix_(rf, c_tr)]
                V22 = Vc[np.ix_(rf, cf)]

                d_tr = np.mean(V11, axis=0, keepdims=True)
                d_te = np.mean(V12, axis=0, keepdims=True)
                C11 = V11 - d_tr
                C12 = V12 - d_te
                C21 = V21 - d_tr
                C22 = V22 - d_te
                y22 = C22[m22]
                sse_0 += float(np.sum(y22**2))

                th_tr = np.mean(C11, axis=1, keepdims=True)
                th_te = np.mean(C21, axis=1, keepdims=True)
                pred_add = np.broadcast_to(th_te, V22.shape)
                sse_add += float(np.sum((y22 - pred_add[m22]) ** 2))

                denom = float(np.sum(th_tr**2)) + 0.05
                a_tr = (th_tr.T @ C11) / denom
                a_te = (th_tr.T @ C12) / denom
                pred_2pl = th_te @ a_te
                sse_2pl += float(np.sum((y22 - pred_2pl[m22]) ** 2))

                U, s, Vt = np.linalg.svd(C11, full_matrices=False)
                R_use = min(rmax, len(s))
                inv_s = np.where(s[:R_use] > 1e-8, 1.0 / np.maximum(s[:R_use], 1e-8), 0.0)
                A = (C21 @ Vt[:R_use].T) * inv_s[None, :]
                B = U[:, :R_use].T @ C12
                cur = np.zeros_like(C22)
                for r_idx in range(R_use):
                    cur = cur + np.outer(A[:, r_idx], B[r_idx, :])
                    sse_svd[r_idx] += float(np.sum((y22 - cur[m22]) ** 2))
                for r_idx in range(R_use, rmax):
                    sse_svd[r_idx] += sse_svd[R_use - 1]

                R11 = C11 - (th_tr @ a_tr)
                R12 = C12 - (th_tr @ a_te)
                R21 = C21 - (th_te @ a_tr)
                Ur, sr, Vtr = np.linalg.svd(R11, full_matrices=False)
                Rr_use = min(rmax, len(sr))
                inv_sr = np.where(sr[:Rr_use] > 1e-8, 1.0 / np.maximum(sr[:Rr_use], 1e-8), 0.0)
                Ar = (R21 @ Vtr[:Rr_use].T) * inv_sr[None, :]
                Br = Ur[:, :Rr_use].T @ R12
                cur_r = pred_2pl.copy()
                for r_idx in range(Rr_use):
                    cur_r = cur_r + np.outer(Ar[:, r_idx], Br[r_idx, :])
                    sse_ext[r_idx] += float(np.sum((y22 - cur_r[m22]) ** 2))
                for r_idx in range(Rr_use, rmax):
                    sse_ext[r_idx] += sse_ext[Rr_use - 1]

    if sse_0 <= 1e-12:
        return 0.0, 0.0, 0.0

    r2_1d = max(
        0.0,
        1.0 - sse_add / sse_0,
        1.0 - sse_2pl / sse_0,
        1.0 - float(sse_svd[0]) / sse_0,
    )
    r2_best = max(
        r2_1d,
        float(np.max(1.0 - sse_svd / sse_0)),
        float(np.max(1.0 - sse_ext / sse_0)),
    )
    if r2_best <= 1e-4:
        return 0.0, 0.0, 0.0
    multidim_pct = 100.0 * max(0.0, r2_best - r2_1d) / r2_best
    return multidim_pct, r2_1d, r2_best


def _tobit_diff_sd(y_obs: np.ndarray, y_mu: np.ndarray) -> float:
    eps_b = 1e-4
    iz = y_obs <= eps_b
    io = y_obs >= 1.0 - eps_b
    im = (~iz) & (~io)
    if not np.any(im):
        p_flip = float(np.clip(np.mean(np.abs(y_obs - y_mu) >= 0.5), 1e-4, 0.495))
        return float(-0.5 / scipy.special.ndtri(p_flip))

    def nll_s(ls):
        s = float(np.exp(np.clip(ls[0], -4.0, 1.5)))
        ll = 0.0
        if np.any(im):
            r = (y_obs[im] - y_mu[im]) / s
            ll += (-np.log(s) - 0.5 * r**2).sum()
        if np.any(iz):
            ll += scipy.special.log_ndtr((0.0 - y_mu[iz]) / s).sum()
        if np.any(io):
            ll += scipy.special.log_ndtr((y_mu[io] - 1.0) / s).sum()
        return -ll

    init_sd = max(0.02, float(np.sqrt(np.mean((y_obs - y_mu) ** 2))))
    res = scipy.optimize.minimize(nll_s, [np.log(init_sd)], method="BFGS")
    return float(np.exp(np.clip(res.x[0], -4.0, 1.5)))


def fit_metric_profile(
    V_true: np.ndarray,
    V_met: np.ndarray,
    domains: list[str] | None = None,
    align_scale: bool = False,
) -> dict[str, float]:
    mask = np.isfinite(V_true) & np.isfinite(V_met)
    if int(np.sum(mask)) < 30:
        return {"metric_r": float("nan"), "sigma_metric": float("nan"), "group_skew_ratio": float("nan")}

    vt = V_true[mask]
    vm = V_met[mask]
    r_pearson = float(scipy.stats.pearsonr(vt, vm).statistic) if np.std(vm) > 1e-8 and np.std(vt) > 1e-8 else 0.0

    if align_scale and np.std(vm) > 1e-8:
        vm_use = np.clip(np.mean(vt) + (V_met - np.mean(vm)) * (np.std(vt) / np.std(vm)), 0.0, 1.0)
    else:
        vm_use = np.clip(V_met, 0.0, 1.0)

    sig_global = _tobit_diff_sd(vm_use[mask], vt)

    skew = 1.0
    if domains is not None and len(domains) == V_true.shape[1]:
        dom_arr = np.asarray(domains)
        uniq_d = [d for d in sorted(set(dom_arr)) if int(np.sum(dom_arr == d)) >= 15]
        group_sigmas = []
        for d in uniq_d:
            cols = np.where(dom_arr == d)[0]
            st = V_true[:, cols]
            sm = vm_use[:, cols]
            ms = np.isfinite(st) & np.isfinite(sm)
            if int(np.sum(ms)) >= 30:
                group_sigmas.append(_tobit_diff_sd(sm[ms], st[ms]))
        if len(group_sigmas) >= 2:
            skew = max(group_sigmas) / max(1e-4, min(group_sigmas))

    return {
        "metric_r": float(r_pearson),
        "sigma_metric": float(sig_global),
        "group_skew_ratio": float(skew),
    }


def profile_single_task(job: dict) -> dict:
    V: np.ndarray = job["V"]
    M, N = V.shape
    mask = np.isfinite(V)
    vals = V[mask]
    is_binary = bool(job.get("is_binary", np.all((vals <= 1e-4) | (vals >= 1.0 - 1e-4))))

    het = fit_eq1_hetero(V, is_binary=is_binary)
    md_pct, r2_1d, r2_best = compute_multidim_bcv(V, seed=job.get("seed", 0))

    out = {
        "suite": job["suite"],
        "task": job["task"],
        "n_models": int(M),
        "n_items": int(N),
        "is_binary": is_binary,
        "score_mean": round(float(np.mean(vals)), 3),
        "gamma_item": round(het["gamma_item"], 3),
        "gamma_model": round(het["gamma_model"], 3),
        "multidim_pct": round(md_pct, 1),
        "r2_1d": round(r2_1d, 3),
        "r2_best": round(r2_best, 3),
        "has_proxy": False,
    }

    if job.get("V_met") is not None:
        mp = fit_metric_profile(
            V,
            job["V_met"],
            domains=job.get("domains"),
            align_scale=bool(job.get("align_proxy_scale", False)),
        )
        if np.isfinite(mp["metric_r"]):
            out["has_proxy"] = True
            out["proxy_name"] = str(job.get("proxy_name", "proxy"))
            out["metric_r"] = round(mp["metric_r"], 3)
            out["sigma_metric"] = round(mp["sigma_metric"], 3)
            out["group_skew_ratio"] = round(mp["group_skew_ratio"], 2)

    return out


# ---------------------------------------------------------------------------
# 2. Human Annotator Drift Loaders (WMT26, MT-Bench, SummEval)
# ---------------------------------------------------------------------------

def analyze_wmt26_annotations() -> tuple[list[dict], dict[str, dict[str, float]]]:
    raw26 = json.loads((RAW_DIR / "wmt26" / "annotations.json").read_text())
    rows = []
    item_times_by_lp: dict[str, dict[str, float]] = {}
    for lp_key, lines in sorted(raw26.items()):
        by_user = collections.defaultdict(list)
        for line in lines:
            if line.get("annotation") == "__RESET__":
                by_user[line["user_id"]] = []
                continue
            items_list = line.get("item") or []
            if not items_list or "item_id" not in items_list[0]:
                continue
            iid0 = str(items_list[0]["item_id"])
            if iid0.startswith("attention_check_") or "_#_tutorial_#_" in iid0:
                continue
            by_user[line["user_id"]].append(line)

        recs = []
        lp_it_t: dict[str, list[float]] = collections.defaultdict(list)
        for uid, ulines in by_user.items():
            if len(ulines) < 5:
                continue
            for step_idx, line in enumerate(ulines):
                t_prog = step_idx / max(1, len(ulines) - 1)
                anns = line.get("annotation")
                if not isinstance(anns, list):
                    continue
                for item_ann, item in zip(anns, line["item"]):
                    iid = str(item.get("item_id", ""))
                    if not iid or not isinstance(item_ann, dict):
                        continue
                    lp_it_t[iid].append(t_prog)
                    for model, ann_obj in item_ann.items():
                        if isinstance(ann_obj, dict) and ann_obj.get("score") is not None:
                            recs.append((uid, t_prog, str(model), iid, float(ann_obj["score"]) / 100.0))
        lp_clean = lp_key.replace(" v3", "")
        item_times_by_lp[lp_clean] = {k: float(np.mean(v)) for k, v in lp_it_t.items()}
        if len(recs) < 500:
            continue
        df_r = pd.DataFrame(recs, columns=["uid", "t", "model", "iid", "score"])
        m_mean = df_r.groupby("model")["score"].transform("mean")
        i_mean = df_r.groupby("iid")["score"].transform("mean")
        df_r["resid"] = df_r["score"] - (m_mean + i_mean - df_r["score"].mean())
        ub = df_r.groupby("uid")["resid"].mean()
        df_r["rw"] = df_r["resid"] - df_r.groupby("uid")["resid"].transform("mean")
        sl_s, _, _, p_s, _ = scipy.stats.linregress(df_r["t"], df_r["rw"])
        sl_i, _, _, p_i, _ = scipy.stats.linregress(df_r["t"], np.abs(df_r["rw"]) * np.sqrt(np.pi / 2))
        rows.append({
            "lp": lp_clean,
            "n_obs": int(len(df_r)),
            "n_users": int(df_r["uid"].nunique()),
            "bias_sd": round(float(ub.std()) if len(ub) > 1 else 0.0, 3),
            "delta_strict": round(float(-sl_s), 3),
            "p_strict": float(p_s),
            "delta_incons": round(float(sl_i), 3),
            "p_incons": float(p_i),
        })
    return rows, item_times_by_lp


def analyze_mtbench_judges(mtb_human) -> dict[str, float]:
    m_wins = collections.defaultdict(list)
    for r in mtb_human:
        w = r["winner"]
        sa = 1.0 if w == "model_a" else (0.0 if w == "model_b" else 0.5)
        m_wins[r["model_a"]].append(sa)
        m_wins[r["model_b"]].append(1.0 - sa)
    m_strength = {m: float(np.mean(v)) for m, v in m_wins.items()}

    by_judge = collections.defaultdict(list)
    for r in mtb_human:
        by_judge[str(r["judge"])].append(r)

    recs = []
    for jid, rows in by_judge.items():
        if len(rows) < 10:
            continue
        for s_idx, r in enumerate(rows):
            t_prog = s_idx / max(1, len(rows) - 1)
            ma, mb = r["model_a"], r["model_b"]
            w = r["winner"]
            sa = 1.0 if w == "model_a" else (0.0 if w == "model_b" else 0.5)
            if m_strength[ma] >= m_strength[mb]:
                pair_key = f"{ma}_vs_{mb}"
                s_top = sa
            else:
                pair_key = f"{mb}_vs_{ma}"
                s_top = 1.0 - sa
            recs.append((jid, t_prog, pair_key, f"{r['question_id']}_{r['turn']}", s_top))

    df = pd.DataFrame(recs, columns=["jid", "t", "pair", "item", "s_top"])
    p_mean = df.groupby("pair")["s_top"].transform("mean")
    i_mean = df.groupby("item")["s_top"].transform("mean")
    df["resid"] = df["s_top"] - (p_mean + i_mean - df["s_top"].mean())
    jb = df.groupby("jid")["resid"].mean()
    df["rw"] = df["resid"] - df.groupby("jid")["resid"].transform("mean")
    sl_s, _, _, p_s, _ = scipy.stats.linregress(df["t"], df["rw"])
    return {
        "n_judges": int(df["jid"].nunique()),
        "bias_sd": round(float(jb.std()), 3),
        "delta_strict": round(float(-sl_s), 3),
        "p_strict": float(p_s),
    }


# ---------------------------------------------------------------------------
# 3. Rule-Based Family Prediction from Table 1 (Susceptibility)
# ---------------------------------------------------------------------------

def predict_best_family(row: dict) -> str:
    """Deterministic prediction of the top-performing family directly from Table 1 (susceptibility)."""
    n_m = int(row["n_models"])
    gm = float(row["gamma_model"])
    has_p = bool(row["has_proxy"])
    r = float(row.get("metric_r", 0.0)) if has_p else 0.0
    skew = float(row.get("group_skew_ratio", 1.0)) if has_p else 1.0
    drift = abs(float(row.get("delta_strict", 0.0))) if row.get("has_drift", False) else 0.0

    # 1. Reliable, balanced automated proxy (and moderate model pool) -> Proxy Regression
    if has_p and r >= 0.70 and skew < 2.0 and n_m < 100:
        return "Proxy Regression"

    # 2. Large model pool without strong positive model heteroscedasticity or session drift -> IRT & Adaptive Testing
    if n_m >= 30 and gm < 0.40 and drift < 0.04:
        return "IRT & Adaptive Testing"

    # 3. Otherwise (small model pool with faulty/skewed proxy, human drift, or strong positive model hetero) -> Reweighted Coresets
    return "Reweighted Coresets"


# ---------------------------------------------------------------------------
# 4. Build Diagnostic Jobs AND Empirical Evaluation Slices
# ---------------------------------------------------------------------------

def make_text_embeddings(texts: list[str], dim: int = 64, seed: int = 0) -> list[list[float]]:
    vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform([t if t.strip() else f"item_{i}" for i, t in enumerate(texts)])
    k = min(dim, X.shape[0] - 1, X.shape[1] - 1)
    if k >= 2:
        E = TruncatedSVD(n_components=k, random_state=seed).fit_transform(X)
    else:
        E = X.toarray()[:, :dim]
    if E.shape[1] < dim:
        rng = np.random.default_rng(seed)
        E = np.hstack([E, 0.01 * rng.standard_normal((E.shape[0], dim - E.shape[1]))])
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return E.astype(float).tolist()


def make_hist_item_embeddings(V_hist: np.ndarray, dim: int = 64, seed: int = 0) -> list[list[float]]:
    """Leak-free item embeddings projected strictly from disjoint historical models."""
    k = min(8, V_hist.shape[0] - 1, V_hist.shape[1] - 1)
    rng = np.random.default_rng(seed)
    if k >= 2:
        F = TruncatedSVD(n_components=k, random_state=seed).fit_transform(V_hist.T)
    else:
        F = V_hist.T[:, : max(1, k)]
    E = F @ rng.normal(size=(F.shape[1], dim)) + 0.05 * rng.normal(size=(V_hist.shape[1], dim))
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return E.astype(float).tolist()


def pack_eval_data(
    models: list[str],
    V_obs: np.ndarray,
    V_prior: np.ndarray,
    domains: list[str],
    embeddings: list[list[float]],
) -> Data:
    M, N = V_obs.shape
    out: Data = []
    for x in range(N):
        out.append({
            "scores": {models[m]: float(V_obs[m, x]) for m in range(M)},
            "scores_metrics": {models[m]: {"metric": float(V_prior[m, x])} for m in range(M)},
            "cost": 1.0,
            "embedding": embeddings[x],
            "domain": domains[x],
        })  # type: ignore
    return out


def split_historical_leaderboard(V: np.ndarray, max_target: int = 44, max_items: int = 360, seed: int = 0) -> Data:
    """Split a proxy-free leaderboard matrix into disjoint target models and historical calibration models."""
    if np.isnan(V).any():
        col_ok = np.where(np.mean(np.isfinite(V), axis=0) >= 0.90)[0]
        if len(col_ok) >= 30:
            V = V[:, col_ok]
        row_ok = np.where(np.all(np.isfinite(V), axis=1))[0]
        if len(row_ok) >= 12:
            V = V[row_ok]
        else:
            rm = np.nanmean(V, axis=1, keepdims=True)
            cm = np.nanmean(V, axis=0, keepdims=True)
            gm = float(np.nanmean(V))
            rm = np.where(np.isfinite(rm), rm, gm)
            cm = np.where(np.isfinite(cm), cm, gm)
            V = np.where(np.isfinite(V), V, np.clip(rm + cm - gm, 0.0, 1.0))
    M, N = V.shape
    if N > max_items:
        c_idx = np.linspace(0, N - 1, max_items, dtype=int)
        V = V[:, c_idx]
        N = max_items

    # Order models by mean capability and interleave target vs historical so both span the full spectrum,
    # then shuffle historical assignment randomly so no model-specific proxy pairing is leaked!
    order = np.argsort(np.mean(V, axis=1))
    n_targ = min(max_target, max(6, (2 * M) // 3))
    n_hist = min(M - n_targ, n_targ)
    if M >= 2 * n_targ:
        pick = order[np.linspace(0, M - 1, 2 * n_targ, dtype=int)]
        targ_idx = pick[0::2]
        hist_pool = pick[1::2]
    else:
        hist_pos = set(np.linspace(1, M - 2, max(2, M - n_targ), dtype=int).tolist())
        targ_idx = np.array([order[i] for i in range(M) if i not in hist_pos][:n_targ])
        hist_pool = np.array([order[i] for i in range(M) if i in hist_pos])

    rng = np.random.default_rng(seed)
    # Assign historical columns randomly (with replacement only if hist_pool < targ_idx)
    if len(hist_pool) >= len(targ_idx):
        paired_hist = rng.permutation(hist_pool)[: len(targ_idx)]
    else:
        paired_hist = hist_pool[rng.integers(0, len(hist_pool), size=len(targ_idx))]

    V_targ = V[targ_idx]
    V_hist_all = V[hist_pool]
    V_prior = V[paired_hist]
    embs = make_hist_item_embeddings(V_hist_all, seed=seed)
    models = [f"m_{i}" for i in range(len(targ_idx))]
    domains = ["bench"] * N
    return pack_eval_data(models, V_targ, V_prior, domains, embs)


def _minmax_01(A: np.ndarray) -> np.ndarray:
    lo, hi = float(np.nanmin(A)), float(np.nanmax(A))
    if hi - lo < 1e-8:
        return np.full_like(A, 0.5)
    return np.clip((A - lo) / (hi - lo), 0.0, 1.0)


def build_all_jobs_and_eval_slices(cached_w26_drift: list[dict] | None = None) -> tuple[list[dict], dict[str, list[Data]], dict]:
    jobs: list[dict] = []
    eval_slices: dict[str, list[Data]] = collections.defaultdict(list)
    annot_meta: dict = {}

    # 1. MT-Bench
    mtb = datasets.load_dataset("lmsys/mt_bench_human_judgments")

    def _mtb_mat(split_ds):
        wins = collections.defaultdict(list)
        prompts = {}
        for r in split_ds:
            item = (int(r["question_id"]), int(r["turn"]))
            if item not in prompts:
                prompts[item] = " ".join(t["content"] for t in r["conversation_a"] if t["role"] == "user")
            w = r["winner"]
            sa = 1.0 if w == "model_a" else (0.0 if w == "model_b" else 0.5)
            wins[(r["model_a"], item)].append(sa)
            wins[(r["model_b"], item)].append(1.0 - sa)
        ms = sorted({m for m, _ in wins})
        its = sorted({i for _, i in wins})
        mat = np.full((len(ms), len(its)), np.nan)
        for (m, i), vals in wins.items():
            mat[ms.index(m), its.index(i)] = float(np.mean(vals))
        if np.isnan(mat).any():
            rm = np.nanmean(mat, axis=1, keepdims=True)
            cm = np.nanmean(mat, axis=0, keepdims=True)
            gm = float(np.nanmean(mat))
            mat = np.where(np.isfinite(mat), mat, np.clip(rm + cm - gm, 0.0, 1.0))
        return ms, its, mat, [prompts[i] for i in its]

    m_mtb, i_mtb, V_mtb_h, txt_mtb = _mtb_mat(mtb["human"])
    _, _, V_mtb_g, _ = _mtb_mat(mtb["gpt4_pair"])
    mtb_cats = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]
    dom_mtb = [mtb_cats[(qid - 81) // 10] for qid, _ in i_mtb]
    annot_meta["MT-Bench"] = analyze_mtbench_judges(mtb["human"])
    jobs.append({
        "suite": "MT-Bench",
        "task": "mt_bench",
        "V": V_mtb_h,
        "V_met": V_mtb_g,
        "proxy_name": "GPT-4",
        "align_proxy_scale": False,
        "domains": dom_mtb,
        "is_binary": False,
    })
    eval_slices["MT-Bench"].append(
        pack_eval_data(m_mtb, V_mtb_h, np.clip(V_mtb_g, 0.0, 1.0), dom_mtb, make_text_embeddings(txt_mtb, seed=1))
    )

    # 2. SummEval
    raw_se = datasets.load_dataset("KnutJaegersberg/summeval_pairs")["train"]
    se_by_id = collections.defaultdict(dict)
    se_texts = {}
    for row in raw_se:
        exps = row["expert_annotations"] or []
        trks = row["turker_annotations"] or []
        if not exps:
            continue
        se_texts[row["id"]] = str(row["text"])
        exp_ov = float(np.mean([np.mean(list(a.values())) for a in exps]))
        trk_ov = float(np.mean([np.mean(list(a.values())) for a in trks])) if trks else exp_ov
        se_by_id[row["id"]][row["model_id"]] = {
            "exp": (exp_ov - 1.0) / 4.0,
            "trk": (trk_ov - 1.0) / 4.0,
            "bs": float(row["metric_scores_1"]["bert_score_f1"]),
        }
    se_items = sorted(se_by_id.keys())
    se_models = sorted(set.intersection(*(set(se_by_id[i].keys()) for i in se_items)))
    V_se_exp = np.array([[se_by_id[i][m]["exp"] for i in se_items] for m in se_models])
    V_se_trk = np.array([[se_by_id[i][m]["trk"] for i in se_items] for m in se_models])
    V_se_bs = np.array([[se_by_id[i][m]["bs"] for i in se_items] for m in se_models])
    crowd_diff = V_se_trk - V_se_exp
    tau_crowd_exp = float(scipy.stats.kendalltau(V_se_trk.mean(axis=1), V_se_exp.mean(axis=1)).statistic)
    annot_meta["SummEval"] = {
        "bias_sd": round(float(np.std(crowd_diff)), 3),
        "tau_crowd_vs_expert": round(tau_crowd_exp, 3),
    }
    jobs.append({
        "suite": "SummEval",
        "task": "summeval",
        "V": V_se_exp,
        "V_met": V_se_bs,
        "proxy_name": "BERTScore",
        "align_proxy_scale": True,
        "domains": None,
        "is_binary": False,
    })
    eval_slices["SummEval"].append(
        pack_eval_data(
            se_models,
            V_se_exp,
            _minmax_01(V_se_bs),
            ["news"] * len(se_items),
            make_text_embeddings([se_texts[i] for i in se_items], seed=2),
        )
    )

    def _safe_wmt_mat(dw, ms, k, scale=1.0):
        if not k:
            return None
        mat = np.array(
            [[float(it["scores"][m][k]) / scale if it["scores"][m].get(k) is not None else np.nan for it in dw] for m in ms],
            dtype=float,
        )
        return mat if int(np.sum(np.isfinite(mat))) >= 30 else None

    # 3. WMT22 (16 LPs with >= 5 models and >= 100 items)
    for lp in [
        "cs-en", "cs-uk", "de-en", "de-fr", "en-cs", "en-de", "en-hr", "en-ja",
        "en-liv", "en-ru", "en-uk", "en-zh", "fr-de", "ja-en", "liv-en", "ru-en",
        "ru-sah", "sah-ru", "uk-cs", "uk-en", "zh-en",
    ]:
        dw = s2e_u.load_data_wmt("wmt22", lp, normalize=False)
        if not dw or len(dw) < 100:
            continue
        ms = sorted(dw[0]["scores"].keys())
        if len(ms) < 5:
            continue
        m0_keys = set().union(*(it["scores"][m].keys() for it in dw[:5] for m in ms))
        mx_key = next((k for k in ("COMET-22", "COMET-20", "COMET-QE") if k in m0_keys), None)
        Vh = _safe_wmt_mat(dw, ms, "human", scale=100.0)
        if Vh is None:
            continue
        Vm = _safe_wmt_mat(dw, ms, mx_key, scale=1.0)
        doms = [str(it.get("domain", "news")) for it in dw]
        jobs.append({
            "suite": "WMT22",
            "task": lp,
            "V": Vh,
            "V_met": Vm,
            "proxy_name": "COMET-22",
            "align_proxy_scale": True,
            "domains": doms,
            "is_binary": False,
        })
        if lp in ("en-de", "en-cs", "en-zh") and Vm is not None and not np.isnan(Vh).any() and not np.isnan(Vm).any():
            idx = np.linspace(0, len(dw) - 1, min(400, len(dw)), dtype=int)
            Vm_01 = _minmax_01(Vm[:, idx])
            srcs = [str(dw[i].get("src", "")) for i in idx]
            eval_slices["WMT22"].append(
                pack_eval_data(ms, Vh[:, idx], Vm_01, [doms[i] for i in idx], make_text_embeddings(srcs, seed=13))
            )

    # 4. BioMQM (11 biomedical MT LPs with >= 5 models)
    bm_path = pathlib.Path("/home/vilda/subset2evaluate/data/biomqm/test.jsonl")
    if bm_path.exists():
        bm_by_lp: dict[str, dict[tuple[str, str], dict[str, float]]] = collections.defaultdict(lambda: collections.defaultdict(dict))
        for raw_line in open(bm_path):
            r = json.loads(raw_line)
            lp = f"{r['lang_src']}-{r['lang_tgt']}"
            sc = 100.0
            for e in r.get("errors_tgt") or []:
                sev = str(e.get("severity", "")).lower()
                sc -= 1.0 if sev == "minor" else (5.0 if sev == "major" else (25.0 if sev == "critical" else 0.0))
            bm_by_lp[lp][(str(r["src"]), str(r.get("doc_id", "")))][str(r["system"])] = max(0.0, sc) / 100.0

        for lp, by_item in sorted(bm_by_lp.items()):
            ms = sorted({m for d in by_item.values() for m in d})
            its = sorted(by_item.keys())
            if len(ms) < 5 or len(its) < 100:
                continue
            Vh_bm = np.full((len(ms), len(its)), np.nan, dtype=float)
            for xi, ik in enumerate(its):
                d = by_item[ik]
                for mi, m in enumerate(ms):
                    if m in d:
                        Vh_bm[mi, xi] = d[m]
            jobs.append({
                "suite": "BioMQM",
                "task": lp,
                "V": Vh_bm,
                "V_met": None,
                "domains": None,
                "is_binary": False,
            })
            if lp in ("en-zh", "de-en", "fr-en"):
                full_cols = np.where(np.all(np.isfinite(Vh_bm), axis=0))[0]
                if len(full_cols) >= 150:
                    eval_slices["BioMQM"].append(
                        split_historical_leaderboard(Vh_bm[:, full_cols], max_target=12, max_items=269, seed=14)
                    )

    # 5. WMT23 (9 LPs)
    for lp in ["cs-uk", "de-en", "en-cs", "en-de", "en-ja", "en-zh", "he-en", "ja-en", "zh-en"]:
        dw = s2e_u.load_data_wmt("wmt23", lp, normalize=False)
        if not dw:
            continue
        ms = sorted(dw[0]["scores"].keys())
        m0_keys = set().union(*(it["scores"][m].keys() for it in dw[:5] for m in ms))
        mx_key = next((k for k in ("MetricX-23", "XCOMET-Ensemble", "COMET", "MetricX-23-QE") if k in m0_keys), None)
        Vh = _safe_wmt_mat(dw, ms, "human", scale=100.0)
        if Vh is None:
            continue
        Vm = _safe_wmt_mat(dw, ms, mx_key, scale=1.0)
        doms = [str(it.get("domain", "news")) for it in dw]
        jobs.append({
            "suite": "WMT23",
            "task": lp,
            "V": Vh,
            "V_met": Vm,
            "proxy_name": "MetricX-23",
            "align_proxy_scale": True,
            "domains": doms,
            "is_binary": False,
        })
        if lp in ("en-de", "en-cs", "zh-en") and Vm is not None and not np.isnan(Vh).any() and not np.isnan(Vm).any():
            idx = np.linspace(0, len(dw) - 1, min(400, len(dw)), dtype=int)
            Vm_01 = np.clip(1.0 + Vm[:, idx] / 25.0, 0.0, 1.0) if float(np.min(Vm)) < 0 else _minmax_01(Vm[:, idx])
            srcs = [str(dw[i].get("src", "")) for i in idx]
            eval_slices["WMT23"].append(
                pack_eval_data(ms, Vh[:, idx], Vm_01, [doms[i] for i in idx], make_text_embeddings(srcs, seed=3))
            )

    # 4. WMT24 (11 LPs)
    for lp in ["cs-uk", "en-cs", "en-de", "en-es", "en-hi", "en-is", "en-ja", "en-ru", "en-uk", "en-zh", "ja-zh"]:
        dw = s2e_u.load_data_wmt("wmt24", lp, normalize=False)
        if not dw:
            continue
        ms = sorted(dw[0]["scores"].keys())
        m0_keys = set().union(*(it["scores"][m].keys() for it in dw[:5] for m in ms))
        mx_key = next((k for k in ("MetricX-24-Hybrid", "XCOMET-QE", "COMET-22", "MetricX-24-Hybrid-QE") if k in m0_keys), None)
        Vh = _safe_wmt_mat(dw, ms, "human", scale=100.0)
        if Vh is None:
            continue
        Vm = _safe_wmt_mat(dw, ms, mx_key, scale=1.0)
        doms = [str(it.get("domain", "news")) for it in dw]
        jobs.append({
            "suite": "WMT24",
            "task": lp,
            "V": Vh,
            "V_met": Vm,
            "proxy_name": "MetricX-24",
            "align_proxy_scale": True,
            "domains": doms,
            "is_binary": False,
        })
        if lp in ("en-de", "en-cs", "ja-zh") and Vm is not None and not np.isnan(Vh).any() and not np.isnan(Vm).any():
            idx = np.linspace(0, len(dw) - 1, min(400, len(dw)), dtype=int)
            Vm_01 = np.clip(1.0 + Vm[:, idx] / 25.0, 0.0, 1.0) if float(np.min(Vm)) < 0 else _minmax_01(Vm[:, idx])
            srcs = [str(dw[i].get("src", "")) for i in idx]
            eval_slices["WMT24"].append(
                pack_eval_data(ms, Vh[:, idx], Vm_01, [doms[i] for i in idx], make_text_embeddings(srcs, seed=4))
            )

    # 7. WMT25 (16 LPs)
    for lp in [
        "cs-de_DE", "cs-uk_UA", "en-ar_EG", "en-bho_IN", "en-cs_CZ", "en-et_EE",
        "en-is_IS", "en-it_IT", "en-ja_JP", "en-ko_KR", "en-mas_KE", "en-ru_RU",
        "en-sr_Cyrl_RS", "en-uk_UA", "en-zh_CN", "ja-zh_CN",
    ]:
        dw = s2e_u.load_data_wmt("wmt25", lp, normalize=False)
        if not dw or len(dw) < 50:
            continue
        ms = sorted(dw[0]["scores"].keys())
        m0_keys = set().union(*(it["scores"][m].keys() for it in dw[:5] for m in ms))
        mx_key = next((k for k in ("MetricX-25", "COMET22", "COMETKiwi22") if k in m0_keys), None)
        Vh = _safe_wmt_mat(dw, ms, "human", scale=100.0)
        if Vh is None:
            continue
        Vm = _safe_wmt_mat(dw, ms, mx_key, scale=100.0 if mx_key == "MetricX-25" else 1.0)
        doms = [str(it.get("domain", "news")) for it in dw]
        jobs.append({
            "suite": "WMT25",
            "task": lp,
            "V": Vh,
            "V_met": Vm,
            "proxy_name": "MetricX-25",
            "align_proxy_scale": True,
            "domains": doms,
            "is_binary": False,
        })
        if lp in ("en-cs_CZ", "cs-de_DE", "en-ja_JP") and Vm is not None and not np.isnan(Vh).any() and not np.isnan(Vm).any():
            idx = np.linspace(0, len(dw) - 1, min(400, len(dw)), dtype=int)
            Vm_01 = np.clip(Vm[:, idx], 0.0, 1.0) if mx_key == "MetricX-25" else _minmax_01(Vm[:, idx])
            srcs = [str(dw[i].get("src", "")) for i in idx]
            eval_slices["WMT25"].append(
                pack_eval_data(ms, Vh[:, idx], Vm_01, [doms[i] for i in idx], make_text_embeddings(srcs, seed=15))
            )

    # 8. WMT26 cESA (22 LPs + Gemini-2.5 + 260k timestamped annotations)
    if cached_w26_drift is not None:
        w26_rows, w26_item_times = cached_w26_drift, {}
    else:
        w26_rows, w26_item_times = analyze_wmt26_annotations()
    annot_meta["wmt26_drift_survey"] = w26_rows
    gem_files = {p.stem.replace("wmt26_gemini__", ""): p for p in sorted(U_DIR.glob("wmt26_gemini__*.npz"))}

    def _match_wmt26_gem(h_stem: str) -> pathlib.Path | None:
        s = h_stem.replace("wmt26_human__", "").replace("_v3", "")
        src_full, tgt_full = s.split("---")
        src3 = "zho" if "zho_Hans" in src_full else src_full.split("_")[0]
        if "zho_Hans" in tgt_full:
            tgt_code = "zho_CN"
        elif "zho_Hant_TW" in tgt_full:
            tgt_code = "zho_TW"
        else:
            tgt_code = tgt_full.split("_")[0]
        return gem_files.get(f"{src3}-{tgt_code}")

    for hp in sorted(U_DIR.glob("wmt26_human__*.npz")):
        dh = np.load(hp)
        Vh_full = dh["scores"].astype(float)
        if Vh_full.shape[0] < 10 or Vh_full.shape[1] < 100:
            continue
        raw_lp = hp.stem.replace("wmt26_human__", "").replace("_v3", "")
        lp_short = (
            raw_lp.replace("_Latn", "")
            .replace("_Cyrl", "")
            .replace("_Arab", "")
            .replace("_Armn", "")
            .replace("_Jpan", "")
            .replace("_Hang", "")
            .replace("_Thai", "")
            .replace("_Hans", "-CN")
            .replace("_Hant_TW", "-TW")
            .replace("---", "-")
        )
        h_items = [str(x) for x in dh["items"]]
        h_models = [str(m) for m in dh["models"]]
        doms = [i.split("_###_")[0] for i in h_items]

        Vm_aligned = None
        gp = _match_wmt26_gem(hp.stem)
        if gp is not None:
            dg = np.load(gp)
            if dg["scores"].shape[0] >= 10:
                g_map = {str(x).split("_###_", 3)[-1]: idx for idx, x in enumerate(dg["items"])}
                gm_map = {str(m): idx for idx, m in enumerate(dg["models"])}
                Vm_aligned = np.full_like(Vh_full, np.nan)
                for mi, mname in enumerate(h_models):
                    g_mi = gm_map.get(mname)
                    if g_mi is None:
                        continue
                    for xi, iname in enumerate(h_items):
                        g_xi = g_map.get(iname)
                        if g_xi is not None:
                            Vm_aligned[mi, xi] = float(dg["scores"][g_mi, g_xi])

        jobs.append({
            "suite": "WMT26 cESA",
            "task": lp_short,
            "V": Vh_full,
            "V_met": Vm_aligned,
            "proxy_name": "Gemini-2.5",
            "align_proxy_scale": False,
            "domains": doms,
            "is_binary": False,
        })

        if lp_short in ("eng-ind", "eng-arz", "eng-tha") and Vm_aligned is not None:
            # Keep items that are 100% observed in both human and Gemini, ordered by session time
            both_ok = np.all(np.isfinite(Vh_full) & np.isfinite(Vm_aligned), axis=0)
            valid_cols = np.where(both_ok)[0]
            valid_rows = np.where(np.all(np.isfinite(Vh_full[:, valid_cols]) & np.isfinite(Vm_aligned[:, valid_cols]), axis=1))[0]
            if len(valid_rows) >= 15 and len(valid_cols) >= 200:
                it_t = w26_item_times.get(raw_lp, {})
                valid_cols = sorted(valid_cols.tolist(), key=lambda c: (it_t.get(h_items[c], 0.5), h_items[c]))
                Vh_sub = Vh_full[np.ix_(valid_rows, valid_cols)]
                Vm_sub = np.clip(Vm_aligned[np.ix_(valid_rows, valid_cols)], 0.0, 1.0)
                ms_sub = [h_models[r] for r in valid_rows]
                dom_sub = [doms[c] for c in valid_cols]
                txts_sub = [h_items[c] for c in valid_cols]
                eval_slices["WMT26 cESA"].append(
                    pack_eval_data(ms_sub, Vh_sub, Vm_sub, dom_sub, make_text_embeddings(txts_sub, seed=5))
                )

    # 9. HELM Lite (28 tasks, 30 models)
    for p in sorted(U_DIR.glob("helm_lite__*.npz")):
        V = np.load(p)["scores"].astype(float)
        tname = p.stem.replace("helm_lite__", "")
        jobs.append({"suite": "HELM Lite", "task": tname, "V": V})
        if tname in ("med_qa", "natural_qa_mode_closedbook", "wmt_14_language_pair_de-en"):
            eval_slices["HELM Lite"].append(split_historical_leaderboard(V, max_target=20, max_items=360, seed=6))

    # 10. Desai et al. (47 tasks across ~52 models)
    for p in sorted(U_DIR.glob("madesai__*.npz")):
        V = np.load(p)["scores"].astype(float)
        if V.shape[0] < 10 or V.shape[1] < 30:
            continue
        tname = p.stem.replace("madesai__", "")
        jobs.append({"suite": "Desai et al.", "task": tname, "V": V})
        if tname in ("mmlu", "harm_bench", "truthful_qa"):
            col_ok = np.where(np.mean(np.isfinite(V), axis=0) >= 0.95)[0]
            row_ok = np.where(np.all(np.isfinite(V[:, col_ok]), axis=1))[0]
            if len(row_ok) >= 20 and len(col_ok) >= 150:
                eval_slices["Desai et al."].append(
                    split_historical_leaderboard(V[np.ix_(row_ok, col_ok)], max_target=34, max_items=360, seed=16)
                )

    # 11. OpenVLM (6 tasks, 60 models)
    for p in sorted(U_DIR.glob("openvlm__*.npz")):
        V = np.load(p)["scores"].astype(float)
        tname = p.stem.replace("openvlm__", "")
        jobs.append({"suite": "OpenVLM", "task": tname, "V": V})
        if tname in ("ai2d", "mmmu", "blink"):
            eval_slices["OpenVLM"].append(split_historical_leaderboard(V, max_target=40, max_items=360, seed=7))

    # 12. WILD (27 tasks, 65 models)
    for p in sorted(U_DIR.glob("wild__*.npz")):
        V = np.load(p)["scores"].astype(float)
        tname = p.stem.replace("wild__", "")
        jobs.append({"suite": "WILD", "task": tname, "V": V})
        if tname in ("bbh", "bigcodebench", "mmlu_pro"):
            eval_slices["WILD"].append(split_historical_leaderboard(V, max_target=42, max_items=360, seed=8))

    # 13. SWE-bench (3 splits: Verified, Lite, Full)
    for p in sorted(U_DIR.glob("swebench__*.npz")):
        V_swe = np.load(p)["scores"].astype(float)
        tname = p.stem.replace("swebench__", "")
        jobs.append({"suite": "SWE-bench", "task": tname, "V": V_swe})
        eval_slices["SWE-bench"].append(
            split_historical_leaderboard(V_swe, max_target=min(48, (2 * V_swe.shape[0]) // 3), max_items=400, seed=10)
        )

    # 14. AlpacaEval v2 (100 models x 805 items)
    V_alp = np.load(U_DIR / "alpaca_v2__alpaca_v2.npz")["scores"].astype(float)
    jobs.append({"suite": "AlpacaEval v2", "task": "alpaca_v2", "V": V_alp})
    eval_slices["AlpacaEval v2"].append(split_historical_leaderboard(V_alp, max_target=48, max_items=400, seed=9))

    # 15. LiveBench (195 models x 494 items; extract 152 x 218 100%-dense block for method runs)
    V_lb = np.load(U_DIR / "livebench__all.npz")["scores"].astype(float)
    jobs.append({"suite": "LiveBench", "task": "all_categories", "V": V_lb})
    lb_mask = np.isfinite(V_lb)
    ck_lb = np.where(np.mean(lb_mask, axis=0) >= 0.80)[0]
    rk_lb = np.where(np.all(lb_mask[:, ck_lb], axis=1))[0]
    V_lb_dense = V_lb[np.ix_(rk_lb, ck_lb)]
    eval_slices["LiveBench"].append(split_historical_leaderboard(V_lb_dense, max_target=48, max_items=218, seed=11))

    # 16. ICL Templates (240 models x 750 items)
    V_icl = np.load(U_DIR / "icl__templates.npz")["scores"].astype(float)
    jobs.append({"suite": "ICL Templates", "task": "anli_templates", "V": V_icl})
    eval_slices["ICL Templates"].append(split_historical_leaderboard(V_icl, max_target=48, max_items=375, seed=17))

    # 17. OpenLLM Leaderboard (6 tasks, 395 models)
    for p in sorted(U_DIR.glob("openllm__*.npz")):
        V = np.load(p)["scores"].astype(float)
        tname = p.stem.replace("openllm__", "")
        jobs.append({"suite": "OpenLLM", "task": tname, "V": V})
        if tname in ("gsm8k", "mmlu", "truthfulqa"):
            eval_slices["OpenLLM"].append(split_historical_leaderboard(V, max_target=48, max_items=360, seed=12))

    return jobs, eval_slices, annot_meta


# ---------------------------------------------------------------------------
# 5. Empirical Method Evaluation Pool
# ---------------------------------------------------------------------------

_SHARED_SLICES: dict[str, list[Data]] = {}


def _init_eval_pool(slices_map: dict[str, list[Data]]) -> None:
    global _SHARED_SLICES
    _SHARED_SLICES = slices_map


def _eval_worker(task: tuple[str, int, str, int]) -> tuple[str, str, dict[str, float]]:
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)

    suite_name, slice_idx, method_name, seed_idx = task
    base_data = _SHARED_SLICES[suite_name][slice_idx]
    # Keep temporal item ordering intact on WMT26 cESA; shuffle items per seed elsewhere
    if suite_name == "WMT26 cESA":
        data_cur = base_data
    else:
        data_cur = shuffle_items(base_data, seed=seed_idx * 1000 + 17)

    n_models = len(data_cur[0]["scores"])
    budgets = [max(n_models, int(b * len(data_cur) * n_models)) for b in BUDGETS_FRAC]
    model_scores_all = {
        m: [item.get("scores_true", item["scores"])[m] for item in data_cur]
        for m in data_cur[0]["scores"]
    }

    method_fn = efficient_eval_bench.methods.METHODS_BUDGETS[method_name]
    try:
        outs = method_fn(data_cur, budgets, seed=seed_idx)
        res_b = [efficient_eval_bench.utils.meta_evaluate_scores_subset(out, model_scores_all) for out in outs]
        avg_m = {
            k: (float(np.mean([r[k] for r in res_b if not np.isnan(r[k])])) if any(not np.isnan(r[k]) for r in res_b) else float("nan"))
            for k in OBJECTIVES
        }
    except Exception:
        avg_m = {k: float("nan") for k in OBJECTIVES}

    return (suite_name, method_name, avg_m)


def summarize_winner_from_scores(method_scores: dict[str, dict[str, float]]) -> dict:
    """Rank all evaluated methods across the 4 objectives (Borda mean rank) and identify top method & top family."""
    valid_methods = [
        m for m in EVAL_METHODS
        if m in method_scores and all(np.isfinite(method_scores[m].get(k, float("nan"))) for k in OBJECTIVES)
    ]
    ranks_per_m: dict[str, list[int]] = {m: [] for m in valid_methods}
    per_obj_winner: dict[str, str] = {}

    for obj in OBJECTIVES:
        higher = obj.startswith("corr_")
        ordered = sorted(valid_methods, key=lambda m: -method_scores[m][obj] if higher else method_scores[m][obj])
        if ordered:
            per_obj_winner[obj] = ordered[0]
        for rk, m in enumerate(ordered, 1):
            ranks_per_m[m].append(rk)

    avg_ranks = {m: float(np.mean(rks)) for m, rks in ranks_per_m.items()}
    top_methods = sorted(valid_methods, key=lambda m: avg_ranks[m])

    # Map each method to its family
    m_to_fam = {"Random (uniform)": "Random"}
    for fk, fms in METHOD_FAMILIES.items():
        for fm in fms:
            m_to_fam[fm] = fk

    # Family score: average Borda rank of top-3 methods in each of the 5 families
    fam_top3_rank: dict[str, float] = {}
    fam_best_method: dict[str, str] = {}
    for fk, fms in METHOD_FAMILIES.items():
        avail = sorted([m for m in fms if m in avg_ranks], key=lambda m: avg_ranks[m])
        if avail:
            fam_top3_rank[fk] = float(np.mean([avg_ranks[m] for m in avail[:3]]))
            fam_best_method[fk] = avail[0]

    fam_ordered = sorted(fam_top3_rank.keys(), key=lambda f: fam_top3_rank[f])
    best_m = top_methods[0]
    return {
        "best_method": best_m,
        "best_method_family": m_to_fam.get(best_m, "Other"),
        "best_method_avg_rank": round(avg_ranks[best_m], 2),
        "top3_methods": top_methods[:3],
        "best_family_top3": fam_ordered[0],
        "second_family_top3": fam_ordered[1] if len(fam_ordered) > 1 else fam_ordered[0],
        "family_top3_ranks": {f: round(fam_top3_rank[f], 2) for f in fam_ordered},
        "family_best_method": fam_best_method,
        "random_avg_rank": round(avg_ranks.get("Random (uniform)", float("nan")), 2),
        "per_obj_winner": per_obj_winner,
    }


# ---------------------------------------------------------------------------
# 6. Synthetic Scenarios Diagnostic Profiling (Top Block of Appendix Table)
# ---------------------------------------------------------------------------

SYNTH_SCENARIOS = [
    ("Base", "base"),
    ("4 models", "4 models"),
    ("256 models", "256 models"),
    ("Item hetero. 2", "Item heteroscedasticity 2"),
    ("Model hetero. 2", "Model heteroscedasticity 2"),
    ("Metric noise 1.0", "Metric noise 1.0"),
    ("Metric by group", "Metric by group"),
    ("Annot. strict 2", "Annotator strict 2"),
]

SUITE_ORDER = [
    "MT-Bench",
    "WMT22",
    "BioMQM",
    "WMT23",
    "WMT24",
    "SummEval",
    "WMT25",
    "WMT26 cESA",
    "HELM Lite",
    "Desai et al.",
    "OpenVLM",
    "WILD",
    "SWE-bench",
    "AlpacaEval v2",
    "LiveBench",
    "ICL Templates",
    "OpenLLM",
]


def profile_synthetic_scenarios() -> list[dict]:
    res_all = toml.load("computed/01-results_all.toml")
    rows = []
    for label, sc_key in SYNTH_SCENARIOS:
        gis, gms, mds, rs, skews, drifts = [], [], [], [], [], []
        M_val, N_val = 16, 500
        for s_idx in range(3):
            d = _DATA[sc_key](seed=s_idx)
            ms = list(d[0]["scores"].keys())
            M_val, N_val = len(ms), len(d)
            V_obs = np.array([[it["scores"][m] for it in d] for m in ms], dtype=float)
            Vm = np.array([[it["scores_metrics"][m]["metric"] for it in d] for m in ms], dtype=float)
            doms = [it.get("domain", "synth") for it in d]
            p = profile_single_task({
                "suite": "Synth",
                "task": sc_key,
                "V": V_obs,
                "V_met": Vm,
                "domains": doms,
                "is_binary": False,
                "seed": s_idx,
            })
            gis.append(p["gamma_item"])
            gms.append(p["gamma_model"])
            mds.append(p["multidim_pct"])
            rs.append(p.get("metric_r", 1.0))
            skews.append(p.get("group_skew_ratio", 1.0))
            # Estimate dataset-order temporal strictness drift on observed scores
            t_vec = np.linspace(0.0, 1.0, N_val)
            col_means = np.mean(V_obs, axis=0)
            sl, _, _, _, _ = scipy.stats.linregress(t_vec, col_means)
            drifts.append(float(-sl))

        m_scores = {
            m: {obj: float(res_all[m][sc_key][obj]) for obj in OBJECTIVES}
            for m in EVAL_METHODS
            if sc_key in res_all.get(m, {})
        }
        win = summarize_winner_from_scores(m_scores)
        rec = {
            "label": label,
            "scenario_key": sc_key,
            "is_real": False,
            "n_models": int(M_val),
            "n_items": int(N_val),
            "gamma_item": round(float(np.mean(gis)), 2),
            "gamma_model": round(float(np.mean(gms)), 2),
            "multidim_pct": round(float(np.mean(mds)), 1),
            "has_proxy": True,
            "metric_r": round(float(np.mean(rs)), 2),
            "group_skew_ratio": round(float(np.mean(skews)), 1),
            "has_drift": True,
            "delta_strict": round(float(np.mean(drifts)), 2),
            **win,
        }
        rec["predicted_family"] = predict_best_family(rec)
        rows.append(rec)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--reuse-unchanged", action="store_true", help="Reuse cached empirical winners for unchanged suites")
    args = parser.parse_args()

    out_path = pathlib.Path("computed/09-real_exploration.toml")
    prev_payload = toml.load(out_path) if (args.reuse_unchanged and out_path.exists()) else {}
    prev_suites = prev_payload.get("suites", {})
    changed_suites = {"WMT22", "BioMQM", "WMT25", "Desai et al.", "SWE-bench", "ICL Templates"}

    t0 = time.perf_counter()
    print("1. Profiling synthetic reference scenarios...")
    if prev_payload.get("synth_rows"):
        synth_rows = prev_payload["synth_rows"]
        for r in synth_rows:
            r["predicted_family"] = predict_best_family(r)
    else:
        synth_rows = profile_synthetic_scenarios()
    for r in synth_rows:
        print(
            f"  {r['label']:16s}: M={r['n_models']:3d}, gi={r['gamma_item']:+.2f}, gm={r['gamma_model']:+.2f}, "
            f"md={r['multidim_pct']:4.1f}%, r={r['metric_r']:.2f}, skew={r['group_skew_ratio']:4.1f}x, "
            f"drift={r['delta_strict']:+.2f} | Pred={r['predicted_family']:22s} | "
            f"EmpFam={r['best_family_top3']:22s} (#1={r['best_method']})"
        )

    print(f"\n2. Loading {len(SUITE_ORDER)} real suites...")
    jobs, eval_slices, annot_meta = build_all_jobs_and_eval_slices(
        cached_w26_drift=prev_payload.get("wmt26_drift_survey") if args.reuse_unchanged else None
    )
    n_slices = sum(len(v) for v in eval_slices.values())
    print(f"   Prepared {len(jobs)} diagnostic matrices and {n_slices} evaluation slices.")

    print(f"3. Running diagnostic profiling across {args.workers} workers...")
    with multiprocessing.Pool(args.workers) as pool:
        task_results = list(pool.map(profile_single_task, jobs))

    suites_to_eval = [
        sname for sname in SUITE_ORDER
        if (not args.reuse_unchanged) or (sname in changed_suites) or (sname not in prev_suites)
    ]
    eval_tasks = [
        (sname, s_i, m_name, seed_i)
        for sname in suites_to_eval
        for s_i in range(len(eval_slices[sname]))
        for m_name in EVAL_METHODS
        for seed_i in range(args.seeds)
    ]
    print(f"4. Running {len(eval_tasks)} empirical method evaluations across {len(suites_to_eval)} suites...")
    accum_eval: dict[str, dict[str, list[dict[str, float]]]] = {
        sname: {m: [] for m in EVAL_METHODS} for sname in suites_to_eval
    }
    if eval_tasks:
        with multiprocessing.Pool(
            args.workers,
            initializer=_init_eval_pool,
            initargs=(eval_slices,),
            maxtasksperchild=25,
        ) as pool:
            for sname, m_name, avg_m in pool.imap_unordered(_eval_worker, eval_tasks, chunksize=4):
                accum_eval[sname][m_name].append(avg_m)

    by_suite: dict[str, list[dict]] = collections.defaultdict(list)
    for r in task_results:
        by_suite[r["suite"]].append(r)

    w26_drift = annot_meta["wmt26_drift_survey"]
    suites_out: dict[str, dict] = {}
    win_keys = (
        "best_method",
        "best_method_family",
        "best_method_avg_rank",
        "top3_methods",
        "best_family_top3",
        "second_family_top3",
        "family_top3_ranks",
        "family_best_method",
        "random_avg_rank",
        "per_obj_winner",
    )
    print("\n5. Real Suite Profiles & Predicted vs. Empirical Winners:")
    for sname in SUITE_ORDER:
        tlist = by_suite[sname]
        prox_tasks = [t for t in tlist if t.get("has_proxy")]
        has_proxy = len(prox_tasks) > 0

        if sname in suites_to_eval:
            m_scores_suite: dict[str, dict[str, float]] = {}
            for m in EVAL_METHODS:
                m_scores_suite[m] = {}
                for obj in OBJECTIVES:
                    vals = [d[obj] for d in accum_eval[sname][m] if not math.isnan(d[obj])]
                    m_scores_suite[m][obj] = float(np.mean(vals)) if vals else float("nan")
            win = summarize_winner_from_scores(m_scores_suite)
        else:
            win = {k: prev_suites[sname][k] for k in win_keys}

        has_drift = sname in ("MT-Bench", "WMT26 cESA")
        if sname == "WMT26 cESA":
            d_strict = round(float(np.mean([r["delta_strict"] for r in w26_drift])), 2)
            d_strict_abs = round(float(np.mean([abs(r["delta_strict"]) for r in w26_drift])), 2)
            d_strict_max = round(float(np.max([r["delta_strict"] for r in w26_drift])), 2)
            bias_sd = round(float(np.mean([r["bias_sd"] for r in w26_drift])), 2)
        elif sname == "MT-Bench":
            d_strict = round(float(annot_meta["MT-Bench"]["delta_strict"]), 2)
            d_strict_abs = abs(d_strict)
            d_strict_max = d_strict
            bias_sd = round(float(annot_meta["MT-Bench"]["bias_sd"]), 2)
        else:
            d_strict = 0.0
            d_strict_abs = 0.0
            d_strict_max = 0.0
            bias_sd = round(float(annot_meta["SummEval"]["bias_sd"]), 2) if sname == "SummEval" else 0.0

        s_rec: dict = {
            "name": sname,
            "is_real": True,
            "n_tasks": int(len(tlist)),
            "n_models": int(round(float(np.mean([t["n_models"] for t in tlist])))),
            "n_items": int(round(float(np.mean([t["n_items"] for t in tlist])))),
            "gamma_item": round(float(np.mean([t["gamma_item"] for t in tlist])), 2),
            "gamma_item_abs": round(float(np.mean([abs(t["gamma_item"]) for t in tlist])), 2),
            "gamma_model": round(float(np.mean([t["gamma_model"] for t in tlist])), 2),
            "multidim_pct": round(float(np.mean([t["multidim_pct"] for t in tlist])), 1),
            "has_proxy": bool(has_proxy),
            "has_drift": bool(has_drift),
            "delta_strict": d_strict,
            "delta_strict_abs": d_strict_abs,
            "delta_strict_max": d_strict_max,
            "annot_bias_sd": bias_sd,
            **win,
        }
        if has_proxy:
            s_rec["proxy_name"] = str(prox_tasks[0]["proxy_name"])
            s_rec["metric_r"] = round(float(np.mean([t["metric_r"] for t in prox_tasks])), 2)
            s_rec["group_skew_ratio"] = round(float(np.mean([t["group_skew_ratio"] for t in prox_tasks])), 1)

        s_rec["predicted_family"] = predict_best_family(s_rec)
        suites_out[sname] = s_rec

        pr_s = f"r={s_rec['metric_r']:.2f}, sk={s_rec['group_skew_ratio']:.1f}x" if has_proxy else "proxy=--       "
        dr_s = f"{s_rec['delta_strict']:+.2f}" if has_drift else "  -- "
        print(
            f"  {sname:14s}: M={s_rec['n_models']:3d}, N={s_rec['n_items']:4d}, "
            f"gi={s_rec['gamma_item']:+.2f}, gm={s_rec['gamma_model']:+.2f}, md={s_rec['multidim_pct']:4.1f}%, "
            f"{pr_s}, dr={dr_s} | Pred={s_rec['predicted_family']:22s} | "
            f"EmpFam={s_rec['best_family_top3']:22s} (#1={s_rec['best_method']})"
        )

    payload = {
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "n_matrices_total": int(len(task_results)),
        "n_eval_seeds": int(args.seeds),
        "synth_rows": synth_rows,
        "suite_order": SUITE_ORDER,
        "suites": suites_out,
        "wmt26_drift_survey": w26_drift,
        "summeval_crowd": annot_meta["SummEval"],
        "mtbench_judges": annot_meta["MT-Bench"],
    }

    os.makedirs("computed", exist_ok=True)
    out_path = pathlib.Path("computed/09-real_exploration.toml")
    with open(out_path, "w") as f:
        toml.dump(payload, f)
    shutil.copyfile(out_path, "typst/assets/09-real_exploration.toml")
    print(f"\nSaved in {payload['runtime_sec']}s -> {out_path} & typst/assets/09-real_exploration.toml")


if __name__ == "__main__":
    main()

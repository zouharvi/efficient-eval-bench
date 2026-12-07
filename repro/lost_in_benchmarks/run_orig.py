# original PSN-IRT: orig/train.py (Section 5 fit, Table 4) and orig/models/PSN_IRT.py (Table 2), run with an index-based loader
# that feeds the same one-hot tensors in the same order; equivalence with the original main() is checked on a small slice
import copy
import importlib.util
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, pearsonr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, random_split

HERE = Path(__file__).resolve().parent
ORIG = HERE / "orig"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"
N_ITEMS = 1500 if SMOKE else None
EPOCHS = 2 if SMOKE else 30
T2_MAX_EPOCHS = 3 if SMOKE else 50
# 3407 is train.py's set_seed; PSN_IRT.py sets no seed
SEEDS_FULL = [3407, 0] if SMOKE else [3407, 0, 1]
SEEDS_T2 = [3407] if SMOKE else [3407, 0, 1]
PARAMS = ["difficulty", "discrimination", "guessing", "feasibility"]
SUBSETS = {"0.3": "percent_0.3.csv", "half": "half.csv", "0.7": "percent_0.7.csv"}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load("psn_train", ORIG / "train.py")
M = load("psn_models", ORIG / "models" / "PSN_IRT.py")
device = T.device


def read(name, cols=None):
    Y = pd.read_csv(ORIG / "data" / name, header=None).values.astype(np.float64)
    return Y if cols is None else Y[:, cols]


class Idx(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def onehot(ids, n):
    x = torch.zeros(len(ids), n, device=device)
    x[torch.arange(len(ids), device=device), ids.to(device)] = 1.0
    return x


def triplets(Y):
    # IRTDataset order: sid-major, NaN skipped, label int -> float32
    rows, cols = np.where(~np.isnan(Y))
    return torch.as_tensor(rows), torch.as_tensor(cols), torch.as_tensor(Y[rows, cols].astype(int), dtype=torch.float32)


def fit_train_py(Y, seed, epochs=EPOCHS):
    # train.py main() with lr 0.003, wd 1e-4, batch 512, hidden 64, embedding 128
    T.set_seed(seed)
    n_s, n_i = Y.shape
    rows, cols, labels = triplets(Y)
    loader = DataLoader(Idx(len(rows)), batch_size=512, shuffle=True)
    model = T.IRT(num_students=n_s, num_items=n_i, hidden_dim=64, embedding_dim=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.0001)
    crit = torch.nn.BCELoss()
    for _ in range(epochs):
        model.train()
        for idx in loader:
            opt.zero_grad()
            prob, *_ = model(onehot(rows[idx], n_s), onehot(cols[idx], n_i))
            loss = crit(prob.squeeze(), labels[idx].to(device))
            loss.backward()
            opt.step()
    # save_params() (train.py:161-196), row by row as in the original
    with torch.no_grad():
        theta = np.array([model.student_ability_out(model.student_net(onehot(torch.tensor([s]), n_s))).item() for s in range(n_s)])
        raw = np.vstack([model.item_param_out(model.item_net(onehot(torch.tensor([q]), n_i))).cpu().numpy() for q in range(n_i)])
    p = pd.DataFrame(raw, columns=PARAMS)
    p["guessing"] = 1 / (1 + np.exp(-p["guessing"]))
    p["feasibility"] = 1 / (1 + np.exp(-p["feasibility"]))
    return theta, p


def evaluate(model, rows, cols, labels, n_s, n_i, order):
    # models/PSN_IRT.py:103-138
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(order), 512):
            idx = order[start : start + 512]
            p = model(onehot(rows[idx], n_s), onehot(cols[idx], n_i))
            if p.dim() > 1:
                p = p.squeeze()
            if p.dim() == 0:
                p = p.unsqueeze(0)
            probs.append(p.cpu().numpy())
    probs = np.concatenate(probs)
    y = labels[order].numpy()
    preds = (probs > 0.5).astype(np.float32)
    try:
        auc = roc_auc_score(y, probs)
    except ValueError:
        auc = 0.5
    return {"acc": accuracy_score(y, preds), "auc": auc, "f1": f1_score(y, preds, average="binary", zero_division=0)}, probs


def fit_psn_irt_main(train, test, seed, max_epochs=T2_MAX_EPOCHS):
    # models/PSN_IRT.py main(): 80/20 random_split of train.csv, early stopping on val F1 (patience 4), 4PL, hidden 64.
    # The original reloads "best_model.pth" but saves "best_model_psn_irt.pth" (line 230 vs 238); the best state is kept in memory.
    torch.manual_seed(seed)
    n_s, n_i = train.shape
    rows, cols, labels = triplets(train)
    t_rows, t_cols, t_labels = triplets(test)
    n_train = int(0.8 * len(rows))
    tr, va = random_split(Idx(len(rows)), [n_train, len(rows) - n_train])
    tr_loader = DataLoader(tr, batch_size=512, shuffle=True)
    va_order = torch.as_tensor(va.indices)
    model = M.PSN_IRT(num_students=n_s, num_items=n_i, hidden_dim=64, model_type="4PL").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=0.0001)
    crit = torch.nn.BCELoss()
    best_f1, best_state, bad, history = 0.0, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        for idx in tr_loader:
            opt.zero_grad()
            probs = model(onehot(rows[idx], n_s), onehot(cols[idx], n_i))
            loss = crit(probs.squeeze(), labels[idx].to(device))
            loss.backward()
            opt.step()
        val, _ = evaluate(model, rows, cols, labels, n_s, n_i, va_order)
        history.append(val)
        if val["f1"] > best_f1:
            best_f1, best_state, bad = val["f1"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(best_state)
    test_metrics, probs = evaluate(model, t_rows, t_cols, t_labels, n_s, n_i, torch.arange(len(t_rows)))
    return {**{k: float(v) for k, v in test_metrics.items()}, "epochs": epoch + 1, "val_history": history}, probs


def canonical(p, X):
    # 4PL is invariant under (a, b, theta) -> -(a, b, theta) and under (a, c, d) -> (-a, d, c); map every fit to
    # harder items = lower accuracy and median a > 0. Returns the parameters and the sign applied to theta.
    q, s = p.copy(), 1.0
    if pearsonr(q["difficulty"], np.nanmean(X, axis=0))[0] > 0:
        q[["difficulty", "discrimination"]] *= -1
        s = -1.0
    if q["discrimination"].median() < 0:
        q["discrimination"] *= -1
        q[["guessing", "feasibility"]] = q[["feasibility", "guessing"]].values
    return q, s


def table4_corr(p, X, ref, ids):
    raw = {k: float(pearsonr(p[k], ref[k].values[ids])[0]) for k in PARAMS}
    po, ro = canonical(p, X)[0], canonical(ref, Y_FULL)[0]
    return {**{k: float(pearsonr(po[k], ro[k].values[ids])[0]) for k in PARAMS}, "raw": raw}


def equivalence_check():
    # run the original main() functions verbatim on a 12 x 300 slice and compare with the fast loader
    cols = list(range(300))
    out = {}
    cwd = WORK / "equiv"
    shutil.rmtree(cwd, ignore_errors=True)
    (cwd / "data").mkdir(parents=True)
    (cwd / "results").mkdir()
    Y = read("combine.csv", cols)
    tr, te = read("train.csv", cols), read("test.csv", cols)
    pd.DataFrame(Y).to_csv(cwd / "data" / "percent_0.7.csv", header=False, index=False)
    pd.DataFrame(tr).to_csv(cwd / "data" / "train.csv", header=False, index=False)
    pd.DataFrame(te).to_csv(cwd / "data" / "test.csv", header=False, index=False)
    (cwd / "best_model.pth").symlink_to("best_model_psn_irt.pth")
    here = os.getcwd()
    os.chdir(cwd)
    try:
        T.set_seed(3407)
        T.main(max_epochs=2)
        torch.manual_seed(3407)
        M.main()
    finally:
        os.chdir(here)
    theta, p = fit_train_py(Y, 3407, epochs=2)
    ref_p = pd.read_csv(cwd / "results" / "item_parameters_0.7.csv")
    ref_t = pd.read_csv(cwd / "results" / "student_abilities_0.7.csv")["ability"].values
    out["train_py_max_abs_diff"] = float(max(np.abs(p.values - ref_p.values).max(), np.abs(theta - ref_t).max()))
    m, probs = fit_psn_irt_main(tr, te, 3407, max_epochs=50)
    ref = pd.read_csv(cwd / "results" / "test_predictions_psn_irt.csv")
    out["psn_irt_py_max_abs_diff"] = float(np.abs(probs - ref["probability"].values).max())
    return out


def main():
    WORK.mkdir(exist_ok=True)
    res = {"smoke": SMOKE, "device": str(device), "epochs": EPOCHS}
    t0 = time.perf_counter()
    res["equivalence"] = equivalence_check()
    print("orig fast-loader equivalence:", res["equivalence"], flush=True)

    # released outputs: Table 2 row PSN-IRT from test_predictions_psn_irt.csv, Table 4 from item_parameters_*.csv
    pred = pd.read_csv(ORIG / "results" / "test_predictions_psn_irt.csv")
    res["released_table2"] = {
        "acc": float(accuracy_score(pred.ground_truth, pred.prediction)),
        "f1": float(f1_score(pred.ground_truth, pred.prediction)),
        "auc": float(roc_auc_score(pred.ground_truth, pred.probability)),
    }
    full_rel = pd.read_csv(ORIG / "results" / "item_parameters.csv")
    idx = {s: pd.read_csv(ORIG / "results" / f"selected_item_indices_{s}.csv")["selected_index"].values for s in SUBSETS}
    res["released_table4"] = {
        s: {k: float(pearsonr(pd.read_csv(ORIG / "results" / f"item_parameters_{s}.csv")[k], full_rel[k].values[idx[s]])[0]) for k in PARAMS}
        for s in SUBSETS
    }
    print("orig released table2:", res["released_table2"], flush=True)
    print("orig released table4:", res["released_table4"], flush=True)

    cols = None if N_ITEMS is None else np.arange(N_ITEMS)
    global Y_FULL
    Y = Y_FULL = read("combine.csv", cols)
    np.save(WORK / "combine.npy", Y)

    # Section 5 setting: train.py on the full matrix, several seeds
    full = {}
    for seed in SEEDS_FULL:
        t = time.perf_counter()
        theta, p = fit_train_py(Y, seed)
        p.to_csv(WORK / f"orig_full_params_{seed}.csv", index=False)
        np.save(WORK / f"orig_full_theta_{seed}.npy", theta)
        full[str(seed)] = {"seconds": time.perf_counter() - t, "theta": theta.tolist()}
        print(f"orig full fit seed={seed}: {full[str(seed)]['seconds']:.0f}s theta={np.round(theta, 3).tolist()}", flush=True)
    res["full"] = full
    ref_p = pd.read_csv(WORK / f"orig_full_params_{SEEDS_FULL[0]}.csv")

    # Table 4: train.py on the released item subsets, correlated with the full fit on the same items (seed 3407 for both)
    t4 = {}
    for s, f in SUBSETS.items():
        ids = idx[s] if N_ITEMS is None else idx[s][idx[s] < N_ITEMS]
        X = read(f) if N_ITEMS is None else Y[:, ids]
        if N_ITEMS is None:
            assert np.array_equal(X, Y[:, ids]), s
        t = time.perf_counter()
        _, p = fit_train_py(X, SEEDS_FULL[0])
        t4[s] = table4_corr(p, X, ref_p, ids)
        t4[s]["seconds"] = time.perf_counter() - t
        print(f"orig table4 {s}: {t4[s]}", flush=True)
    res["table4"] = t4
    np.savez(WORK / "subset_idx.npz", **{s: (v if N_ITEMS is None else v[v < N_ITEMS]) for s, v in idx.items()})

    # rank stability: abilities from separate fits on part1.csv and part2.csv (disjoint halves of all interactions)
    thetas = {}
    for part in ["part1", "part2"]:
        X = read(f"{part}.csv", cols)
        theta, _ = fit_train_py(X, SEEDS_FULL[0])
        thetas[part] = (theta, theta * np.sign(pearsonr(theta, np.nanmean(X, axis=1))[0]))
    res["rank_stability"] = {
        "kendall": float(kendalltau(thetas["part1"][1], thetas["part2"][1])[0]),
        "kendall_raw": float(kendalltau(thetas["part1"][0], thetas["part2"][0])[0]),
        **{k: v[0].tolist() for k, v in thetas.items()},
    }
    print(f"orig rank stability part1/part2 kendall={res['rank_stability']['kendall']:.4f}", flush=True)

    # Table 2: models/PSN_IRT.py on train.csv / test.csv
    train, test = read("train.csv", cols), read("test.csv", cols)
    t2 = {}
    for seed in SEEDS_T2:
        t = time.perf_counter()
        m, _ = fit_psn_irt_main(train, test, seed)
        m["seconds"] = time.perf_counter() - t
        t2[str(seed)] = m
        print(f"orig table2 seed={seed}: acc={m['acc']:.4f} f1={m['f1']:.4f} auc={m['auc']:.4f} epochs={m['epochs']} ({m['seconds']:.0f}s)", flush=True)
    res["table2"] = t2
    res["seconds"] = time.perf_counter() - t0
    res["env"] = env_snapshot(HERE)
    write_json(WORK / "orig.json", res)


if __name__ == "__main__":
    main()

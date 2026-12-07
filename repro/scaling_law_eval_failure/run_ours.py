import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods import model_estimate
from efficient_eval_bench.methods.scaling_law_eval_failure import scaling_law_eval_failure_budgets

orig = np.load(WORK / "orig.npz")
meta = __import__("json").loads((WORK / "orig.json").read_text())
theta = np.array(meta["theta_true"])
J, I = meta["J"], meta["I"]
models = [f"m{j}" for j in range(J)]


class MaskRng:
    # replays a given mask through our acquisition: one init item per model, then the rest of the mask
    def __init__(self, mask):
        self.mask = mask.astype(bool)
        self.obs = np.zeros_like(self.mask)
        self.m = 0

    def integers(self, n):
        if self.m < J:
            j = int(np.flatnonzero(self.mask[self.m])[0])
            self.obs[self.m, j] = True
            self.m += 1
            return j
        unobs = np.where(~self.obs)
        assert len(unobs[0]) == n
        k = int(np.flatnonzero(self.mask[unobs])[0])
        self.obs[unobs[0][k], unobs[1][k]] = True
        return k


@contextmanager
def replay(mask):
    saved = np.random.default_rng
    np.random.default_rng = lambda seed=None: MaskRng(mask)
    try:
        yield
    finally:
        np.random.default_rng = saved


def build_data(S):
    return [{"scores": dict(zip(models, S[:, i].tolist())), "scores_metrics": {m: {"metric": 0.0} for m in models}, "cost": 1.0}
            for i in range(I)]


def rho(out):
    r = spearmanr([model_estimate(out[m]) for m in models], theta)[0]
    return 0.0 if np.isnan(r) else float(r)


n_cells, n_seeds = orig["rho_irt_biased"].shape
res = {k: np.zeros((n_cells, n_seeds)) for k in ["patched_biased", "patched_mcar", "native"]}
for c in range(n_cells):
    for s in range(n_seeds):
        for arm in ["biased", "mcar"]:
            mask = orig[f"mask_{arm}"][c, s]
            # unobserved cells are never read by our method; fill them from the full matrix to avoid nan
            S = np.where(mask == 1, orig[f"resp_{arm}"][c, s], orig["resp_full"][c, s])
            with replay(mask):
                out = scaling_law_eval_failure_budgets(build_data(S), [int(mask.sum())], seed=s)[0]
            res[f"patched_{arm}"][c, s] = rho(out)
        # our own random acquisition on a fully simulated matrix, same number of observations as the MCAR arm
        budget = int(orig["mask_mcar"][c, s].sum())
        res["native"][c, s] = rho(scaling_law_eval_failure_budgets(build_data(orig["resp_full"][c, s]), [budget], seed=s)[0])
    S_, D_ = meta["cells"][c]
    print(f"ours [{c + 1:3d}/{n_cells}] S={S_:.2f} D={D_:.1f} " + " ".join(f"{k}={v[c].mean():.3f}" for k, v in res.items()), flush=True)

np.savez_compressed(WORK / "ours.npz", **res)
write_json(WORK / "ours.json", {"env": env_snapshot(HERE)})

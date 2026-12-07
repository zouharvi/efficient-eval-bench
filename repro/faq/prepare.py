import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
DATASETS = ["mmlu-pro", "bbh+gpqa+ifeval+math+musr"]
SMOKE = os.environ.get("SMOKE") == "1"

# full run: 2 of the 10 budget fractions of faq_final.py:20, 10 of its 100 seeds; the same 200 new models on both sides
cfg = {
    "smoke": SMOKE,
    "budget_props": [0.05] if SMOKE else [0.05, 0.15],
    "seeds": [0, 1] if SMOKE else list(range(10)),
    "n_test": 30 if SMOKE else 200,
    "n_hist": 50 if SMOKE else 100,
    "n_items": 1500 if SMOKE else None,
}

WORK.mkdir(exist_ok=True)
for ds in DATASETS:
    # columns 0-2 are model, created_date, sha (faq_final.py:206)
    M1 = pd.read_csv(HERE / "data" / ds / "M1.csv").iloc[:, 3:].to_numpy().astype(np.float32)
    M2 = pd.read_csv(HERE / "data" / ds / "M2.csv").iloc[:, 3:].to_numpy().astype(np.float32)
    assert not np.isnan(M1).any() and not np.isnan(M2).any()
    rng = np.random.default_rng(0)
    items = np.arange(M2.shape[1]) if cfg["n_items"] is None else np.sort(rng.choice(M2.shape[1], cfg["n_items"], replace=False))
    test = np.sort(rng.choice(M2.shape[0], cfg["n_test"], replace=False))
    hist = np.sort(rng.choice(M1.shape[0], cfg["n_hist"], replace=False))
    np.savez(WORK / f"{ds}.npz", M1=M1, M2=M2, items=items, test=test, hist=hist)
    print(f"{ds}: M1 {M1.shape}, M2 {M2.shape}, items used {len(items)}, test models {len(test)}, hist models for ours {len(hist)}", flush=True)

(WORK / "config.json").write_text(json.dumps(cfg, indent=2))

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
from common import env_snapshot, write_json
from efficient_eval_bench.methods.smart_filtering import smart_filtering_budgets

orig = json.loads((WORK / "orig.json").read_text())

# metric = probability the model puts on the gold answer, the signal the original's easy filter thresholds;
# embedding = the released sbert embeddings the original's similarity step is built on
VARIANTS = {
    "sbert_pgold": ("p_gold", True),
    "noemb_pgold": ("p_gold", False),
    "sbert_correct": ("correct", True),
}


def to_data(d, models, metric, with_emb):
    data = []
    for j in range(d["correct"].shape[1]):
        scores = {m: float(d["correct"][k, j]) for k, m in enumerate(models)}
        item = {"scores": scores, "scores_metrics": {m: {metric: float(d[metric][k, j])} for k, m in enumerate(models)}, "cost": 1.0}
        if with_emb:
            item["embedding"] = d["emb"][j].tolist()
        data.append(item)
    return data


# our dedup is O(n^3) (smart_filtering.py:54): ~2 min per variant on ARC, ~2 h on MMLU, so MMLU runs the headline variant only
MMLU_VARIANTS = VARIANTS if os.environ.get("SF_MMLU_ALL_VARIANTS") == "1" else ["sbert_pgold"]

results = {}
for ds, o in orig["datasets"].items():
    d = np.load(WORK / f"{ds}.npz")
    models = o["models"]
    k = len(o["released"])
    results[ds] = {}
    for name, (metric, with_emb) in VARIANTS.items():
        if ds == "mmlu" and name not in MMLU_VARIANTS:
            continue
        data = to_data(d, models, metric, with_emb)
        t0 = time.perf_counter()
        out = smart_filtering_budgets(data, [k * len(models)])[0]
        secs = time.perf_counter() - t0
        items = out[models[0]]["items"]
        assert all(out[m]["items"] == items for m in models)
        results[ds][name] = {"items": items, "seconds": secs}
        print(f"ours {ds} {name}: {len(items)} items, {secs:.1f}s", flush=True)

write_json(WORK / "ours.json", {"datasets": results, "env": env_snapshot(HERE)})

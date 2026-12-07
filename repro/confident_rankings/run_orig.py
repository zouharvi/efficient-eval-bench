# original Table 2 protocol (experiments/run_all.py main ranking part), per-run details saved for our side
import functools
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ORIG = HERE / "orig"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ORIG / "src"))
sys.path.insert(0, str(ORIG / "experiments"))
from common import env_snapshot, write_json

import data_loader
from config import DATASET_NAMES, ExperimentConfig
from experiment import run_dataset_experiment, summarize_results

# load_data() re-reads the 33 MB json on every call; the data is never mutated
data_loader.load_data = functools.lru_cache(maxsize=1)(data_loader.load_data)

SMOKE = os.environ.get("SMOKE") == "1"
datasets = ["truthfulqa_judge", "flores_bleu"] if SMOKE else DATASET_NAMES
config = ExperimentConfig(n_seeds=2, n_holdout_sets=2) if SMOKE else ExperimentConfig()

out = {"smoke": SMOKE, "config": vars(config), "datasets": {}}
for ds in datasets:
    t0 = time.perf_counter()
    results = run_dataset_experiment(ds, config)
    summary = summarize_results(results)
    runs = [{
        "holdout_set": r.holdout_set, "seed": r.seed,
        "models": sorted(r.adaptive_ranking),
        "adaptive_ranking": r.adaptive_ranking, "gt_ranking": r.gt_ranking,
        "adaptive_tau": r.adaptive_tau, "baseline_tau": r.baseline_tau, "fixed_tau": r.fixed_tau,
        "adaptive_items": r.adaptive_items, "adaptive_cost": r.adaptive_cost,
        "baseline_items": r.baseline_items,
        "n_adaptive_ties": len(r.adaptive_ties), "n_gt_ties": len(r.gt_ties),
    } for r in results]
    out["datasets"][ds] = {"summary": summary, "runs": runs, "seconds": time.perf_counter() - t0}
    print(f"orig {ds}: adaptive tau={summary['adaptive_tau_mean']:.3f} baseline tau={summary['baseline_tau_mean']:.3f} "
          f"items={summary['adaptive_items_mean']:.0f} a={summary['discrimination']:.2f} ({time.perf_counter() - t0:.0f}s)", flush=True)

out["env"] = env_snapshot(HERE)
write_json(WORK / "orig.json", out)

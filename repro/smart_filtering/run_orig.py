# original SMART filtering (orig/SMART-Filtering/filtering) on the released model outputs and sbert kNN files
import copy
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SF = HERE / "orig" / "SMART-Filtering"
RES = HERE / "data" / "results"
WORK = HERE / "work"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SF / "filtering"))
from common import env_snapshot, write_json
from meta import arena_elo, rank_metrics

from filtering_data_contamination import FilterDataContClass
from filtering_easy import FilterEasyClass
from filtering_similar_examples import FilterSimilarClass
from pre_filtering import PreFilteringClass
from utils import get_answer_prob, read_csv

SMOKE = os.environ.get("SMOKE") == "1"
DATASETS = {"arc": "ai2_arc", "commonsense_qa": "commonsense_qa", "mmlu": "mmlu"}
if SMOKE:
    DATASETS = {"commonsense_qa": "commonsense_qa", "arc": "ai2_arc"}
# 10 is what every filtering class seeds in __init__, so seed 10 is the released run; the others give seed variance
SEEDS = [10, 0, 1] if SMOKE else [10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def config(ds, res):
    c = copy.deepcopy(importlib.import_module(f"configs.config_{ds}").CONFIG)
    # config paths are relative to filtering/; same files, absolute paths
    c["DATA_DIR"] = str(SF / "datasets" / res / "test")
    c["MODEL_RESULTS_DIR"] = str(RES / res / "entire_dataset")
    c["NO_QUES_RESULTS_DIR"] = str(RES / res / "data_contamination")
    c["CLUSTER_DIR"] = str(RES / res / "embeddings" / "clusters")
    return c


def run_filter(c, seed):
    # main.py:31-106, with the global random state reseeded after the classes' own random.seed(10)
    fe, fd, pf, fs = FilterEasyClass(c), FilterDataContClass(c), PreFilteringClass(c), FilterSimilarClass(c)
    random.seed(seed)
    dm = {cat: list(range(len(read_csv(os.path.join(c["DATA_DIR"], cat))))) for cat in sorted(os.listdir(c["DATA_DIR"]))}
    steps = {
        "easy": fe.filter_easy(copy.deepcopy(dm)),
        "data_contamination": fd.filter_data_contamination(copy.deepcopy(dm)),
        "anomalous": pf.filter_anomolous(copy.deepcopy(dm)),
        "exact_matches": pf.find_exact_matches(copy.deepcopy(dm)),
        "cosine_similar": fs.find_cosine_based_similar(copy.deepcopy(dm)),
    }
    final = {k: sorted(set.intersection(*(set(s[k]) for s in steps.values()))) for k in dm}
    return dm, steps, final


def easy_flagged(c):
    # filter_easy keeps each flagged item with random.random() < 0.1 (filtering_easy.py:62); with random() == 1 it removes all of them
    fe, orig_random = FilterEasyClass(c), random.random
    dm = {cat: list(range(len(read_csv(os.path.join(c["DATA_DIR"], cat))))) for cat in sorted(os.listdir(c["DATA_DIR"]))}
    random.random = lambda: 1.0
    try:
        kept = fe.filter_easy(copy.deepcopy(dm))
    finally:
        random.random = orig_random
    return {k: sorted(set(dm[k]) - set(kept[k])) for k in dm}


def orig_accuracy_metrics(c, filtered, elo):
    # main.py:116-152 (reads the per-model csvs), then the ranking/correlation part shared with compare.py
    acc_org, acc_sub = {}, {}
    for model in c["MODEL_LIST_FOR_TESTING"]:
        gc = gcs = gn = gns = 0
        for category in os.listdir(c["DATA_DIR"]):
            rows = read_csv(os.path.join(c["MODEL_RESULTS_DIR"], model, category.replace("_test", "")))[1:]
            keep = set(filtered[category])
            for i, row in enumerate(rows):
                ok = row[c["TRUE_FALSE_BOOL_IDX_IN_RESULT"]].upper() == "TRUE"
                gn += 1
                gc += ok
                if i in keep:
                    gns += 1
                    gcs += ok
        acc_org[model] = float(round(gc / gn, 3))
        acc_sub[model] = float(round(gcs / gns, 3))
    return rank_metrics(acc_org, acc_sub, c["MODEL_LIST_FOR_TESTING"], elo)


def p_gold_of(row, c):
    # a few ARC answers are labelled 1-4 instead of A-D; get_answer_prob (utils.py:34-42) only knows letters
    ans = row[c["ANS_IDX"]]
    if ans.isdigit():
        row = list(row)
        row[c["ANS_IDX"]] = "ABCDE"[int(ans) - 1]
    return get_answer_prob(row, c)


def to_global(dm, subset):
    off, out = 0, []
    for cat in dm:
        out += [off + i for i in subset[cat]]
        off += len(dm[cat])
    return out


elo = arena_elo()
summary = {}
for ds, res in DATASETS.items():
    c = config(ds, res)
    t0 = time.perf_counter()
    runs = {}
    for seed in SEEDS:
        dm, steps, final = run_filter(c, seed)
        runs[seed] = (steps, final)
        print(f"orig {ds} seed={seed}: {sum(map(len, final.values()))} kept", flush=True)
    filter_seconds = (time.perf_counter() - t0) / len(SEEDS)
    steps10, final10 = runs[10]
    n = sum(map(len, dm.values()))
    removed = {k: n - sum(map(len, s.values())) for k, s in steps10.items()}
    removed_pct = {k: 100 * v / n for k, v in removed.items()}
    released = json.loads((SF / "results" / "smart_filtered" / f"{ds}.json").read_text())

    models = c["MODEL_LIST_FOR_TESTING"]
    correct, p_gold = [], []
    for model in models:
        crow, prow = [], []
        for cat in dm:
            rows = read_csv(os.path.join(c["MODEL_RESULTS_DIR"], model, cat.replace("_test", "")))[1:]
            assert len(rows) == len(dm[cat]), (model, cat, len(rows), len(dm[cat]))
            crow += [row[c["TRUE_FALSE_BOOL_IDX_IN_RESULT"]].upper() == "TRUE" for row in rows]
            prow += [p_gold_of(row, c) for row in rows]
        correct.append(crow)
        p_gold.append(prow)
    emb = np.concatenate([np.load(RES / res / "embeddings" / "sbert" / cat.replace("_test.csv", ".npy"), allow_pickle=False) for cat in dm])
    assert emb.shape[0] == n, emb.shape
    np.savez_compressed(WORK / f"{ds}.npz", correct=np.array(correct, dtype=np.int8), p_gold=np.array(p_gold, dtype=np.float32), emb=emb.astype(np.float32))

    summary[ds] = {
        "n_items": n,
        "n_kept": sum(map(len, final10.values())),
        "removed": removed,
        "removed_pct": removed_pct,
        "categories": {cat: len(v) for cat, v in dm.items()},
        "models": models,
        "subset_seed": {str(s): to_global(dm, f) for s, (_, f) in runs.items()},
        "steps_seed10": {k: to_global(dm, s) for k, s in steps10.items()},
        "easy_flagged": to_global(dm, easy_flagged(c)),
        "released": to_global(dm, {k: released.get(k, []) for k in dm}),
        "metrics_csv_released": orig_accuracy_metrics(c, {k: released.get(k, []) for k in dm}, elo),
        "metrics_csv_seed10": orig_accuracy_metrics(c, final10, elo),
        "filter_seconds": filter_seconds,
    }
    print(f"orig {ds}: {n} -> {summary[ds]['n_kept']} items, removed % {json.dumps({k: round(v, 2) for k, v in removed_pct.items()})}", flush=True)
    print(f"orig {ds}: released subset metrics {summary[ds]['metrics_csv_released']}", flush=True)

write_json(WORK / "orig.json", {"datasets": summary, "elo": elo, "seeds": SEEDS, "smoke": SMOKE, "env": env_snapshot(HERE)})

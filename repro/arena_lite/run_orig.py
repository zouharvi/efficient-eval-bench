# original Arena-Lite (orig/varco_arena/varco_arena_core: tournament.py, match.py, elo.py) with a score-based judge
import asyncio
import importlib.util
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
DATA = HERE / "data"
CORE = HERE / "orig" / "varco_arena" / "varco_arena_core"
sys.path.insert(0, str(HERE.parent))
from common import env_snapshot, write_json

SMOKE = os.environ.get("SMOKE") == "1"
N_TRIALS = 3 if SMOKE else 100
SIZES = [50, 100] if SMOKE else [50, 100, 250, 500]
N_MODELS = 8 if SMOKE else None

# arena-hard v0.1 game 1: A = baseline, B = model; game 2: A = model, B = baseline (show_result.py)
GAME1 = {"B>>A": 1.0, "B>A": 0.75, "A=B": 0.5, "A>B": 0.25, "A>>B": 0.0}
GAME2 = {"A>>B": 1.0, "A>B": 0.75, "A=B": 0.5, "B>A": 0.25, "B>>A": 0.0}


def load_scores():
    models = (HERE / "models.txt").read_text().split()[:N_MODELS]
    per_model, n_missing = {}, {}
    for m in models:
        rows = {}
        for line in (DATA / f"{m}.jsonl").read_text().splitlines():
            r = json.loads(line)
            g1, g2 = (g.get("score") for g in r["games"][:2])
            vals = [GAME1[g1]] if g1 in GAME1 else []
            vals += [GAME2[g2]] if g2 in GAME2 else []
            rows[r["uid"]] = float(np.mean(vals)) if vals else np.nan
        per_model[m] = rows
    uids = sorted(set.intersection(*(set(r) for r in per_model.values())))
    S = np.array([[per_model[m][u] for m in models] for u in uids])
    n_missing = int(np.isnan(S).sum())
    # judge errors in both games: treat as a tie with the baseline
    S = np.where(np.isnan(S), 0.5, S)
    return models, uids, S, n_missing


def load_core():
    pkg = types.ModuleType("varco_arena_core")
    pkg.__path__ = [str(CORE)]
    sys.modules["varco_arena_core"] = pkg
    # prompts/ and eval_utils.py pull in openai/transformers/openlimit; the score judge needs neither
    prompts = types.ModuleType("varco_arena_core.prompts")
    prompts.ComparisonPromptBase = object
    sys.modules["varco_arena_core.prompts"] = prompts
    eval_utils = types.ModuleType("varco_arena_core.eval_utils")
    eval_utils.async_eval_w_prompt = None
    sys.modules["varco_arena_core.eval_utils"] = eval_utils
    mods = {}
    for name in ["match", "tournament", "elo"]:
        spec = importlib.util.spec_from_file_location(f"varco_arena_core.{name}", CORE / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


models, uids, S, n_missing = load_scores()
n_items, n_models = S.shape
core = load_core()
Match, Tournament, compute_mle_elo = core["match"].Match, core["tournament"].Tournament, core["elo"].compute_mle_elo


async def score_judge(self, position_swap=False, comp_prompt=None):
    # stands in for the LLM call: prefer the response with the higher per-prompt score, 0.5/0.5 on ties
    sa, sb = S[self.A.item, self.A.midx], S[self.B.item, self.B.midx]
    pa = 1.0 if sa > sb else (0.0 if sa < sb else 0.5)
    self.match_result.append({"A": pa, "B": 1.0 - pa, "error": False, "api_call_kwargs": None, "actual_response_text": ""})
    self.aggregated_result = self.aggregate_match_result()
    self.winner = self.judge_winner()
    return self.winner, self.match_result


Match.async_comp_eval = score_judge


def participants(item):
    return [
        types.SimpleNamespace(model_id=m, task="arena-hard", instruction=uids[item], source="", generated="", tournament_idx=item, item=item, midx=j)
        for j, m in enumerate(models)
    ]


async def run_tournaments(items):
    sem = asyncio.Semaphore(1)
    out = []
    for it in items:
        out.extend(await Tournament(participants(it), "score_judge").async_run(prompt_obj=None, semaphore=sem))
    return out


def elo_vector(records):
    df = compute_mle_elo(records)
    elo = dict(zip(df["Model"], df["Elo rating"]))
    return np.array([elo.get(m, np.nan) for m in models])


def round_robin(items):
    # all-play-all on the same prompts, judged like Match.judge_winner (random winner on ties)
    recs = []
    for it in items:
        for a in range(n_models):
            for b in range(a + 1, n_models):
                sa, sb = S[it, a], S[it, b]
                w = "A" if sa > sb else ("B" if sa < sb else ("A" if random.random() > 0.5 else "B"))
                recs.append({"model_a": models[a], "model_b": models[b], "winner": w})
    return recs


t0 = time.perf_counter()
mi = {m: j for j, m in enumerate(models)}
trials, match_arrays = {}, {}
for seed in range(N_TRIALS):
    perm = np.random.default_rng(seed).permutation(n_items)
    for X in SIZES:
        items = perm[:X].tolist()
        random.seed(seed * 1000 + X)
        recs = asyncio.run(run_tournaments(items))
        elo = elo_vector(recs)
        random.seed(seed * 1000 + X + 500)
        elo_rr = elo_vector(round_robin(items))
        trials[f"{seed}_{X}"] = {
            "seed": seed, "X": X, "n_matches": len(recs), "elo": elo.tolist(), "elo_round_robin": elo_rr.tolist(),
            "baseline_mediated": S[items].mean(axis=0).tolist(),
        }
        match_arrays[f"{seed}_{X}"] = np.array(
            [[r["tournament_idx"], mi[r["model_a"]], mi[r["model_b"]], r["winner"] == "A", r["prob_a"] == r["prob_b"]] for r in recs], dtype=np.int16
        )
    print(f"orig seed {seed}: {time.perf_counter() - t0:.0f}s", flush=True)

WORK.mkdir(exist_ok=True)
np.savez(WORK / "scores.npz", S=S, models=np.array(models), uids=np.array(uids))
np.savez_compressed(WORK / "orig_matches.npz", **match_arrays)
write_json(WORK / "orig.json", {
    "models": models, "n_items": n_items, "n_missing_scores": n_missing, "sizes": SIZES, "n_trials": N_TRIALS, "smoke": SMOKE,
    "gt_full_mean": S.mean(axis=0).tolist(), "trials": trials, "seconds": time.perf_counter() - t0, "env": env_snapshot(HERE),
})
print(f"orig: {n_models} models x {n_items} prompts, {n_missing} missing scores, {time.perf_counter() - t0:.0f}s", flush=True)
